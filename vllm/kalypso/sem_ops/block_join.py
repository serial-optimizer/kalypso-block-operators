"""Single-tile evaluator for a block semantic inner join."""

from __future__ import annotations

from vllm.kalypso.blocks.config import BlockJoinConfig
from vllm.kalypso.blocks.errors import BlockConfigurationError, BlockSizingError
from vllm.kalypso.blocks.join_protocol import join_output_regex, parse_join_response
from vllm.kalypso.blocks.preparation import render_prompt_tokens
from vllm.kalypso.blocks.protocol import BlockRuntime
from vllm.kalypso.blocks.row_serialization import compact_row_section
from vllm.kalypso.blocks.types import (
    BlockRow,
    JoinTile,
    JoinTileResult,
    PreparedJoinCall,
)


def join_messages(instruction: str, tile: JoinTile) -> list[dict[str, str]]:
    """Serialize each participating row once, separated by relation role."""
    left = "\n\n".join(
        "\n".join(compact_row_section("LEFT", row)) for row in tile.left_rows
    )
    right = "\n\n".join(
        "\n".join(compact_row_section("RIGHT", row)) for row in tile.right_rows
    )
    right_ids = ", ".join(row.row_id for row in tile.right_rows)
    return [
        {
            "role": "system",
            "content": (
                "Evaluate the join predicate independently for every left/right pair. "
                "The right-side bit order is exactly the listed right row order. "
                "Return complete decision vectors only."
            ),
        },
        {"role": "user", "content": f"Join predicate: {instruction}"},
        {
            "role": "user",
            "content": (
                f"RIGHT ROW ORDER: [{right_ids}]\n\n"
                f"LEFT ROWS IN ORDER:\n{left}\n\n"
                f"RIGHT ROWS IN ORDER:\n{right}\n\n"
                "For each left row, return `left-id: bits`. Each bit is 1 when the "
                "predicate holds for the right row at that position, otherwise 0. "
                "Return one line per left row in the supplied order, with exactly "
                f"{len(tile.right_rows)} ASCII bits. Do not add commentary."
            ),
        },
    ]


class BlockJoin:
    """Prepare and evaluate one complete candidate tile without expanding pairs."""

    def __init__(self, config: BlockJoinConfig, position: int):
        self.config = config
        self.position = position

    def prepare(self, tile: JoinTile, runtime: BlockRuntime) -> PreparedJoinCall:
        self._validate_tile(tile)
        settings = self.config.block
        messages = join_messages(self.config.instruction, tile)
        prompt_token_ids, estimated_kv_bytes = render_prompt_tokens(
            messages,
            runtime,
            position=self.position,
            max_prompt_tokens=settings.max_prompt_tokens,
            max_output_tokens=settings.max_output_tokens,
        )
        return PreparedJoinCall(
            tile=tile,
            prompt_token_ids=prompt_token_ids,
            output_regex=join_output_regex(
                tuple(row.row_id for row in tile.left_rows), len(tile.right_rows)
            ),
            max_output_tokens=settings.max_output_tokens,
            estimated_kv_bytes=estimated_kv_bytes,
        )

    def _validate_tile(self, tile: JoinTile) -> None:
        if tile.operator_position != self.position:
            raise ValueError("join tile operator position does not match its evaluator")
        if not tile.left_rows or not tile.right_rows:
            raise BlockSizingError("join tiles require nonempty left and right sides")
        settings = self.config.block
        left_ids = tuple(row.row_id for row in tile.left_rows)
        right_ids = tuple(row.row_id for row in tile.right_rows)
        if any(
            not row_id or "\n" in row_id or "\r" in row_id
            for row_id in (*left_ids, *right_ids)
        ):
            raise ValueError("join row IDs must be nonempty and single-line")
        if len(set(left_ids)) != len(left_ids) or len(set(right_ids)) != len(right_ids):
            raise ValueError("join tile row IDs must be unique on each side")
        if set(left_ids) & set(right_ids):
            raise ValueError("left and right row ID namespaces must be disjoint")
        if len(left_ids) > settings.max_left_rows:
            raise BlockSizingError("join tile exceeds max_left_rows")
        if len(right_ids) > settings.max_right_rows:
            raise BlockSizingError("join tile exceeds max_right_rows")
        if len(left_ids) * len(right_ids) > settings.max_pairs:
            raise BlockSizingError("join tile exceeds max_pairs")

    def preflight(self, runtime: BlockRuntime) -> None:
        """Check static instruction/template/output settings before loading data."""
        tile = JoinTile(
            tile_id="preflight",
            operator_position=self.position,
            left_parent_block_id="preflight",
            right_slice_id="preflight",
            left_rows=(BlockRow("r-preflight", ()),),
            right_rows=(BlockRow("j-preflight-r0", ()),),
        )
        try:
            self.prepare(tile, runtime)
        except BlockSizingError as exc:
            raise BlockConfigurationError(
                "join instruction and protocol exceed configured request limits",
                self.position,
            ) from exc

    async def evaluate(
        self, call: PreparedJoinCall | JoinTile, runtime: BlockRuntime
    ) -> JoinTileResult:
        tile = call.tile if isinstance(call, PreparedJoinCall) else call
        if not tile.left_rows or not tile.right_rows:
            return JoinTileResult(tile, ())
        if not isinstance(call, PreparedJoinCall):
            raise TypeError("a nonempty join tile must be prepared before evaluation")
        completion = await runtime.executor.complete_tokens(
            raw_request=runtime.raw_request,
            prompt_token_ids=call.prompt_token_ids,
            output_regex=call.output_regex,
            max_tokens=call.max_output_tokens,
            priority=runtime.priority,
        )
        matches = parse_join_response(
            completion.text,
            tuple(row.row_id for row in tile.left_rows),
            tuple(row.row_id for row in tile.right_rows),
            finish_reason=completion.finish_reason,
            tile_id=tile.tile_id,
        )
        return JoinTileResult(
            tile=tile,
            matches=matches,
            request_id=completion.request_id,
            finish_reason=completion.finish_reason,
            usage=getattr(completion, "usage", None),
        )
