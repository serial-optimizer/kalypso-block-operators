"""Single-request evaluator for a prepared block semantic filter."""

from __future__ import annotations

from vllm.kalypso.blocks.config import BlockFilterConfig
from vllm.kalypso.blocks.errors import BlockConfigurationError, BlockSizingError
from vllm.kalypso.blocks.filter_protocol import (
    block_filter_messages,
    decision_regex,
    parse_filter_response,
)
from vllm.kalypso.blocks.types import (
    BlockBatch,
    BlockEnvelope,
    BlockRow,
    FilterBlockResult,
    PreparedBlockCall,
    RowMessage,
    validate_batch,
)
from vllm.kalypso.blocks.protocol import BlockRuntime
from vllm.kalypso.blocks.preparation import prepare_prompt_tokens


class BlockFilter:
    """Evaluate one prepared block and publish only a complete selection."""

    def __init__(self, config: BlockFilterConfig, position: int):
        self.config = config
        self.position = position

    def prepare(self, batch: BlockBatch, runtime: BlockRuntime) -> PreparedBlockCall:
        """Render once with the serving template and budget the exact token IDs."""
        max_rows = self.config.block.max_rows
        max_prompt_tokens = self.config.block.max_prompt_tokens
        max_output_tokens = self.config.block.max_output_tokens
        validate_batch(batch)
        row_ids = tuple(
            batch.envelope.rows[position].row_id for position in batch.active_positions
        )
        messages = block_filter_messages(self.config.prompt, batch)
        token_ids, estimated_kv_bytes = prepare_prompt_tokens(
            batch,
            messages,
            runtime,
            position=self.position,
            max_rows=max_rows,
            max_prompt_tokens=max_prompt_tokens,
            max_output_tokens=max_output_tokens,
        )
        return PreparedBlockCall(
            block=batch,
            prompt_token_ids=token_ids,
            output_regex=decision_regex(row_ids),
            max_output_tokens=max_output_tokens,
            estimated_kv_bytes=estimated_kv_bytes,
        )

    def preflight(self, runtime: BlockRuntime) -> None:
        """Validate static prompt/template/context limits before reading input."""
        probe = BlockBatch(
            BlockEnvelope(
                block_id="preflight",
                parent_block_id=None,
                rows=(BlockRow("r-preflight", (RowMessage("user", ""),)),),
            ),
            active_positions=(0,),
        )
        try:
            self.prepare(probe, runtime)
        except BlockSizingError as exc:
            raise BlockConfigurationError(
                "filter instruction and protocol exceed the configured request limits",
                self.position,
            ) from exc

    async def evaluate(
        self, call: PreparedBlockCall | BlockBatch, runtime: BlockRuntime
    ) -> FilterBlockResult:
        batch = call.block if isinstance(call, PreparedBlockCall) else call
        validate_batch(batch)
        row_ids = tuple(
            batch.envelope.rows[position].row_id for position in batch.active_positions
        )
        if not row_ids:
            return FilterBlockResult(block=batch, decisions=())
        if not isinstance(call, PreparedBlockCall):
            raise TypeError("a nonempty block must be prepared before evaluation")

        completion = await runtime.executor.complete_tokens(
            raw_request=runtime.raw_request,
            prompt_token_ids=call.prompt_token_ids,
            output_regex=call.output_regex,
            max_tokens=call.max_output_tokens,
            priority=runtime.priority,
        )
        decisions = parse_filter_response(
            completion.text,
            row_ids,
            finish_reason=completion.finish_reason,
            negate=self.config.negate,
            block_id=batch.envelope.block_id,
        )
        surviving_positions = tuple(
            position
            for position, decision in zip(batch.active_positions, decisions, strict=True)
            if decision.passed
        )
        selected_batch = BlockBatch(batch.envelope, surviving_positions)
        return FilterBlockResult(
            block=selected_batch,
            decisions=decisions,
            request_id=completion.request_id,
            finish_reason=completion.finish_reason,
            usage=getattr(completion, "usage", None),
        )
