"""Stable right snapshots, fit-aware tile traversal, and matched-row construction."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

from vllm.kalypso.blocks.errors import BlockConfigurationError, BlockSizingError
from vllm.kalypso.blocks.protocol import BlockRuntime
from vllm.kalypso.blocks.row_serialization import compact_row_section
from vllm.kalypso.blocks.types import (
    BlockBatch,
    BlockEnvelope,
    BlockRow,
    JoinLineage,
    JoinTile,
    JoinTileProvenance,
    JoinTileResult,
    PreparedJoinCall,
    RowMessage,
    source_row,
)
from vllm.kalypso.sem_ops.block_join import BlockJoin


def _messages_from_context(context, row_id: str) -> tuple[RowMessage, ...]:
    messages = getattr(context.input, "data", None)
    if not isinstance(messages, list) or not messages:
        raise BlockConfigurationError(f"source row {row_id} must contain text messages")
    converted = []
    for message in messages:
        if not isinstance(message, dict) or message.get("type", "text") != "text":
            raise BlockConfigurationError(f"source row {row_id} contains unsupported content")
        converted.append(RowMessage(message.get("role"), message.get("content")))
    return tuple(converted)


def snapshot_right_contexts(contexts, join_position: int):
    """Give right rows a disjoint stable identity and retain API source contexts."""
    rows = []
    context_by_id = {}
    for ordinal, context in enumerate(contexts):
        row_id = f"j{join_position}r{ordinal}"
        messages = _messages_from_context(context, row_id)
        if getattr(context.input, "right_data", ()):
            raise BlockConfigurationError(
                f"right relation row {row_id} must be an unjoined source row"
            )
        row = source_row(row_id, messages)
        row = BlockRow(
            row.row_id,
            row.messages,
            row.source_messages,
            row.map_results,
            order_key=(ordinal,),
            original_idx=getattr(context.state, "idx", None),
        )
        rows.append(row)
        context_by_id[row_id] = context
    return tuple(rows), context_by_id


def _row_slice(values: Sequence[BlockRow], start: int, stop: int) -> tuple[BlockRow, ...]:
    return tuple(values[start:stop])


def pack_join_left_rows(
    rows: Sequence[BlockRow],
    operator: BlockJoin,
    new_block_id: Callable[[str | None], str],
) -> Iterator[BlockBatch]:
    """Form source envelopes using the join's left-side row cap only."""
    width = operator.config.block.max_left_rows
    for start in range(0, len(rows), width):
        chunk = tuple(rows[start : start + width])
        yield BlockBatch(
            BlockEnvelope(new_block_id(None), None, chunk),
            tuple(range(len(chunk))),
        )


def iter_join_calls(
    batch: BlockBatch,
    right_rows: Sequence[BlockRow],
    operator: BlockJoin,
    runtime: BlockRuntime,
    new_tile_id: Callable[[], str],
) -> Iterator[PreparedJoinCall]:
    """Yield fitting tiles lazily; recursive splits partition candidates exactly."""
    if not batch.active_positions or not right_rows:
        return
    settings = operator.config.block
    active_left = tuple(
        batch.envelope.rows[position] for position in batch.active_positions
    )
    right_width = settings.max_right_rows
    for left_start in range(0, len(active_left), settings.max_left_rows):
        left_nominal = _row_slice(
            active_left,
            left_start,
            min(left_start + settings.max_left_rows, len(active_left)),
        )
        for right_start in range(0, len(right_rows), right_width):
            right_nominal = _row_slice(
                right_rows,
                right_start,
                min(right_start + right_width, len(right_rows)),
            )
            right_slice_id = f"j{operator.position}s{right_start // right_width}"
            stack = [(left_nominal, right_nominal)]
            while stack:
                left_tile, right_tile = stack.pop()
                tile = JoinTile(
                    tile_id=new_tile_id(),
                    operator_position=operator.position,
                    left_parent_block_id=batch.envelope.block_id,
                    right_slice_id=right_slice_id,
                    left_rows=left_tile,
                    right_rows=right_tile,
                )
                try:
                    yield operator.prepare(tile, runtime)
                except BlockSizingError as exc:
                    if len(left_tile) > 1:
                        middle = len(left_tile) // 2
                        stack.append((left_tile[middle:], right_tile))
                        stack.append((left_tile[:middle], right_tile))
                        continue
                    if len(right_tile) > 1:
                        middle = len(right_tile) // 2
                        stack.append((left_tile, right_tile[middle:]))
                        stack.append((left_tile, right_tile[:middle]))
                        continue
                    raise BlockSizingError(
                        exc.reason,
                        row_id=f"{left_tile[0].row_id}, {right_tile[0].row_id}",
                    ) from exc


def _canonical_pair_message(left: BlockRow, right: BlockRow) -> str:
    return "\n\n".join(
        (
            "\n".join(compact_row_section("LEFT", left)),
            "\n".join(compact_row_section("RIGHT", right)),
        )
    )


def make_joined_row(
    left: BlockRow,
    right: BlockRow,
    *,
    join_position: int,
    left_ordinal: int,
    right_ordinal: int,
) -> BlockRow:
    """Build canonical downstream pair content only after a positive decision."""
    row_id = f"j{join_position}_{left.row_id}_{right.row_id}"
    left_idx = left.lineage.left_idx if left.lineage else left.original_idx
    right_idx = right.original_idx
    lineage = JoinLineage(
        join_position,
        left.row_id,
        right.row_id,
        left_ordinal,
        right_ordinal,
        left_idx,
        right_idx,
    )
    order_key = (
        *(left.order_key if left.order_key is not None else (left_ordinal,)),
        right_ordinal,
    )
    messages = (RowMessage("user", _canonical_pair_message(left, right)),)
    return BlockRow(
        row_id=row_id,
        messages=messages,
        source_messages=messages,
        lineage=lineage,
        order_key=order_key,
        original_idx=left_idx,
    )


def iter_join_output_batches(
    result: JoinTileResult,
    *,
    max_output_rows: int,
    new_block_id: Callable[[str | None], str],
) -> Iterator[BlockBatch]:
    """Materialize positive pairs in bounded chunks, preserving tile provenance."""
    tile = result.tile
    left_by_id = {row.row_id: row for row in tile.left_rows}
    right_by_id = {row.row_id: row for row in tile.right_rows}
    left_ordinals = {
        row.row_id: row.order_key[0] if row.order_key else index
        for index, row in enumerate(tile.left_rows)
    }
    right_ordinals = {
        row.row_id: row.order_key[0] if row.order_key else index
        for index, row in enumerate(tile.right_rows)
    }
    provenance = JoinTileProvenance(
        tile.tile_id,
        tile.operator_position,
        tile.left_parent_block_id,
        tile.right_slice_id,
        tuple(row.row_id for row in tile.left_rows),
        tuple(row.row_id for row in tile.right_rows),
    )
    pending: list[BlockRow] = []
    for match in result.matches:
        joined = make_joined_row(
            left_by_id[match.left_row_id],
            right_by_id[match.right_row_id],
            join_position=tile.operator_position,
            left_ordinal=left_ordinals[match.left_row_id],
            right_ordinal=right_ordinals[match.right_row_id],
        )
        pending.append(joined)
        if len(pending) == max_output_rows:
            yield _joined_batch(tuple(pending), tile, provenance, new_block_id)
            pending.clear()
    if pending:
        yield _joined_batch(tuple(pending), tile, provenance, new_block_id)


def _joined_batch(rows, tile, provenance, new_block_id) -> BlockBatch:
    envelope = BlockEnvelope(
        new_block_id(tile.left_parent_block_id),
        tile.left_parent_block_id,
        rows,
        provenance,
    )
    return BlockBatch(envelope, tuple(range(len(rows))))
