"""Single-request evaluator for a prepared block semantic map."""

from __future__ import annotations

from dataclasses import dataclass

from vllm.kalypso.blocks.config import BlockMapConfig
from vllm.kalypso.blocks.errors import BlockConfigurationError, BlockSizingError
from vllm.kalypso.blocks.map_protocol import map_output_regex, parse_map_response
from vllm.kalypso.blocks.preparation import prepare_prompt_tokens
from vllm.kalypso.blocks.protocol import BlockRuntime
from vllm.kalypso.blocks.types import (
    BlockBatch,
    BlockEnvelope,
    BlockRow,
    MapResult,
    MapValue,
    PreparedBlockCall,
    RowMessage,
    validate_batch,
)


@dataclass(frozen=True)
class MapBlockResult:
    block: BlockBatch
    values: tuple[MapValue, ...]
    request_id: str | None = None
    finish_reason: str | None = None
    usage: dict | None = None


def _map_task(instruction: str) -> str:
    return (
        "TASK:\n"
        "You  are presented with a context and a mapping instruction.\n"
        "Apply the instruction to the context and produce the mapped output.\n"
        "The output must strictly follow the instruction and contain no extra commentary.\n"
        f"Map Instruction:{instruction}\n\n\nANSWER:\n"
    )


def _map_messages(instruction: str, batch: BlockBatch) -> list[dict[str, str]]:
    row_sections = []
    for position in batch.active_positions:
        row = batch.envelope.rows[position]
        source_messages = (
            row.source_messages if row.source_messages is not None else row.messages
        )
        lines = [f"ROW {row.row_id}", "SOURCE:"]
        for message in source_messages:
            lines.extend((f"[{message.role}]", message.content))
        if row.map_results:
            lines.append("PRIOR MAP RESULTS:")
            for result in row.map_results:
                lines.extend(
                    (f"Instruction: {result.instruction}", f"Value: {result.value}")
                )
        else:
            lines.append("PRIOR MAP RESULTS: none")
        row_sections.append("\n".join(lines))

    row_sequence = "\n\n".join(row_sections)
    return [
        {
            "role": "system",
            "content": (
                "Map each row independently using its source and prior map results. "
                "Return only the requested output lines."
            ),
        },
        {
            "role": "user",
            "content": f"Mapping instruction: {instruction}",
        },
        {
            "role": "user",
            "content": (
                "ROWS IN INPUT ORDER:\n"
                f"{row_sequence}\n\n"
                "Return one line per row in the same order as `row-id: mapped value`. "
                "Do not use JSON or add commentary. Keep each mapped value on one line."
            ),
        },
    ]


class BlockMap:
    """Evaluate one block and append each validated value to its own row history."""

    def __init__(self, config: BlockMapConfig, position: int):
        self.config = config
        self.position = position

    def prepare(self, batch: BlockBatch, runtime: BlockRuntime) -> PreparedBlockCall:
        validate_batch(batch)
        output_limit = self.config.block.max_output_tokens
        row_ids = tuple(
            batch.envelope.rows[position].row_id for position in batch.active_positions
        )
        token_ids, estimated = prepare_prompt_tokens(
            batch,
            _map_messages(self.config.prompt, batch),
            runtime,
            position=self.position,
            max_rows=self.config.block.max_rows,
            max_prompt_tokens=self.config.block.max_prompt_tokens,
            max_output_tokens=output_limit,
        )
        return PreparedBlockCall(
            batch, token_ids, map_output_regex(row_ids), output_limit, estimated
        )

    def preflight(self, runtime: BlockRuntime) -> None:
        probe = BlockBatch(
            BlockEnvelope(
                "preflight", None, (BlockRow("r-preflight", (RowMessage("user", ""),)),)
            ),
            (0,),
        )
        try:
            self.prepare(probe, runtime)
        except BlockSizingError as exc:
            raise BlockConfigurationError(
                "map instruction and protocol exceed the configured request limits",
                self.position,
            ) from exc

    async def evaluate(
        self, call: PreparedBlockCall | BlockBatch, runtime: BlockRuntime
    ) -> MapBlockResult:
        batch = call.block if isinstance(call, PreparedBlockCall) else call
        validate_batch(batch)
        row_ids = tuple(
            batch.envelope.rows[position].row_id for position in batch.active_positions
        )
        if not row_ids:
            return MapBlockResult(batch, ())
        if not isinstance(call, PreparedBlockCall):
            raise TypeError("a nonempty block must be prepared before evaluation")
        completion = await runtime.executor.complete_tokens(
            raw_request=runtime.raw_request,
            prompt_token_ids=call.prompt_token_ids,
            output_regex=call.output_regex,
            max_tokens=call.max_output_tokens,
            priority=runtime.priority,
        )
        values = parse_map_response(
            completion.text,
            row_ids,
            finish_reason=completion.finish_reason,
            block_id=batch.envelope.block_id,
        )
        value_by_id = {value.row_id: value.value for value in values}
        task = _map_task(self.config.prompt)
        active = set(batch.active_positions)
        transformed = tuple(
            BlockRow(
                row.row_id,
                row.messages
                + (RowMessage("user", task), RowMessage("assistant", value_by_id[row.row_id]))
                if index in active
                else row.messages,
                row.source_messages
                if row.source_messages is not None
                else row.messages,
                row.map_results
                + (MapResult(self.config.prompt, value_by_id[row.row_id]),)
                if index in active
                else row.map_results,
                row.lineage,
                row.order_key,
                row.original_idx,
            )
            for index, row in enumerate(batch.envelope.rows)
        )
        output_batch = BlockBatch(
            BlockEnvelope(
                batch.envelope.block_id,
                batch.envelope.parent_block_id,
                transformed,
                batch.envelope.join_provenance,
            ),
            batch.active_positions,
        )
        return MapBlockResult(
            output_batch,
            values,
            completion.request_id,
            completion.finish_reason,
            getattr(completion, "usage", None),
        )
