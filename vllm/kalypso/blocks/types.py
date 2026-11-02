"""Immutable, engine-independent data contracts for block execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vllm.kalypso.blocks.errors import BlockConfigurationError


@dataclass(frozen=True)
class RowMessage:
    role: str
    content: str


@dataclass(frozen=True)
class MapResult:
    instruction: str
    value: str


@dataclass(frozen=True)
class JoinLineage:
    join_position: int
    left_row_id: str
    right_row_id: str
    left_ordinal: int
    right_ordinal: int
    left_idx: int | None = None
    right_idx: int | None = None


@dataclass(frozen=True)
class JoinTileProvenance:
    tile_id: str
    join_position: int
    left_parent_block_id: str
    right_slice_id: str
    left_row_ids: tuple[str, ...]
    right_row_ids: tuple[str, ...]


@dataclass(frozen=True)
class BlockRow:
    """Keep adapter history separate from the compact data sent to later maps."""

    row_id: str
    messages: tuple[RowMessage, ...]
    source_messages: tuple[RowMessage, ...] | None = None
    map_results: tuple[MapResult, ...] = ()
    lineage: JoinLineage | None = None
    order_key: tuple[int, ...] | None = None
    original_idx: int | None = None


@dataclass(frozen=True)
class BlockEnvelope:
    block_id: str
    parent_block_id: str | None
    rows: tuple[BlockRow, ...]
    join_provenance: JoinTileProvenance | None = None


@dataclass(frozen=True)
class BlockBatch:
    envelope: BlockEnvelope
    active_positions: tuple[int, ...]


@dataclass(frozen=True)
class PreparedBlockCall:
    block: BlockBatch
    prompt_token_ids: tuple[int, ...]
    output_regex: str
    max_output_tokens: int
    estimated_kv_bytes: int


@dataclass(frozen=True)
class FilterDecision:
    row_id: str
    passed: bool


@dataclass(frozen=True)
class FilterBlockResult:
    block: BlockBatch
    decisions: tuple[FilterDecision, ...]
    request_id: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None


@dataclass(frozen=True)
class MapValue:
    row_id: str
    value: str


@dataclass(frozen=True)
class JoinTile:
    """One rectangular candidate domain over immutable left and right rows."""

    tile_id: str
    operator_position: int
    left_parent_block_id: str
    right_slice_id: str
    left_rows: tuple[BlockRow, ...]
    right_rows: tuple[BlockRow, ...]


@dataclass(frozen=True)
class PreparedJoinCall:
    tile: JoinTile
    prompt_token_ids: tuple[int, ...]
    output_regex: str
    max_output_tokens: int
    estimated_kv_bytes: int


@dataclass(frozen=True)
class JoinMatch:
    left_row_id: str
    right_row_id: str


@dataclass(frozen=True)
class JoinTileResult:
    tile: JoinTile
    matches: tuple[JoinMatch, ...]
    request_id: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None


def source_row(row_id: str, messages: tuple[RowMessage, ...], *, right_data=()) -> BlockRow:
    """Validate and freeze one supported source snapshot."""
    if right_data:
        raise BlockConfigurationError("nonempty right_data is unsupported for block filters")
    if not messages:
        raise BlockConfigurationError("a source row must contain at least one message")
    for message in messages:
        if not isinstance(message, RowMessage):
            raise BlockConfigurationError("source messages must be RowMessage values")
        if message.role not in {"system", "user", "assistant"} or not isinstance(message.content, str):
            raise BlockConfigurationError("source messages require a supported role and text content")
    frozen_messages = tuple(messages)
    return BlockRow(
        row_id=row_id,
        messages=frozen_messages,
        source_messages=frozen_messages,
    )


def validate_batch(batch: BlockBatch) -> None:
    """Check the selection invariant before an operator consumes a batch."""
    positions = batch.active_positions
    if len(set(positions)) != len(positions) or any(
        type(position) is not int or position < 0 or position >= len(batch.envelope.rows)
        for position in positions
    ):
        raise ValueError("active_positions must be unique valid envelope positions")
