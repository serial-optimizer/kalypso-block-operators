"""Stable greedy packing and downstream splitting for block filters."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

from vllm.kalypso.blocks.errors import BlockSizingError
from vllm.kalypso.blocks.types import (
    BlockBatch,
    BlockEnvelope,
    BlockRow,
    PreparedBlockCall,
)
from vllm.kalypso.blocks.protocol import BlockRuntime, UnaryBlockOperator


BlockIdFactory = Callable[[str | None], str]


def _make_batch(
    rows: tuple[BlockRow, ...],
    block_id: str,
    parent_block_id: str | None,
    join_provenance=None,
) -> BlockBatch:
    return BlockBatch(
        BlockEnvelope(block_id, parent_block_id, rows, join_provenance),
        tuple(range(len(rows))),
    )


def _greedy_pack(
    rows: Iterable[BlockRow],
    operator: UnaryBlockOperator,
    runtime: BlockRuntime,
    new_block_id: BlockIdFactory,
    parent_block_id: str | None,
    join_provenance=None,
) -> Iterator[PreparedBlockCall]:
    pending: list[BlockRow] = []
    pending_id: str | None = None
    pending_call: PreparedBlockCall | None = None
    max_rows = operator.config.block.max_rows

    for row in rows:
        if len(pending) >= max_rows:
            assert pending_call is not None
            yield pending_call
            pending, pending_id, pending_call = [], None, None

        block_id = pending_id or new_block_id(parent_block_id)
        candidate = (*pending, row)
        try:
            candidate_call = operator.prepare(
                _make_batch(candidate, block_id, parent_block_id, join_provenance), runtime
            )
        except BlockSizingError:
            if not pending:
                raise
            assert pending_call is not None
            yield pending_call
            pending, pending_id, pending_call = [], None, None
            block_id = new_block_id(parent_block_id)
            try:
                pending_call = operator.prepare(
                    _make_batch((row,), block_id, parent_block_id, join_provenance), runtime
                )
            except BlockSizingError as exc:
                if exc.row_id is None:
                    exc.row_id = row.row_id
                raise
            pending = [row]
            pending_id = block_id
        else:
            pending.append(row)
            pending_id = block_id
            pending_call = candidate_call

    if pending_call is not None:
        yield pending_call


def pack_source_rows(
    rows: Iterable[BlockRow],
    operator: UnaryBlockOperator,
    runtime: BlockRuntime,
    new_block_id: BlockIdFactory,
) -> Iterator[PreparedBlockCall]:
    """Pack source rows in order, flushing a valid partial tail."""
    return _greedy_pack(rows, operator, runtime, new_block_id, None)


def split_selection(
    batch: BlockBatch,
    operator: UnaryBlockOperator,
    runtime: BlockRuntime,
    new_block_id: BlockIdFactory,
) -> Iterator[PreparedBlockCall]:
    """Split one incoming selection stably without merging envelopes."""
    active_rows = tuple(
        batch.envelope.rows[position] for position in batch.active_positions
    )
    if not active_rows:
        return
    if len(active_rows) <= operator.config.block.max_rows:
        try:
            yield operator.prepare(batch, runtime)
            return
        except BlockSizingError:
            if len(active_rows) == 1:
                raise
    yield from _greedy_pack(
        active_rows,
        operator,
        runtime,
        new_block_id,
        batch.envelope.block_id,
        batch.envelope.join_provenance,
    )
