"""Strict, side-effect-free validation for block map responses."""

from __future__ import annotations

import re

from vllm.kalypso.blocks.errors import BlockOutputError
from vllm.kalypso.blocks.types import MapValue


# Keep each result on one physical line so row IDs remain unambiguous.
_MAP_VALUE = r"[^\x0A\x0D]*"


def map_output_regex(row_ids: tuple[str, ...]) -> str:
    """Build an ordered line protocol regex for these row IDs."""
    if not row_ids or any(
        not row_id or "\n" in row_id or "\r" in row_id for row_id in row_ids
    ):
        raise ValueError("a map regex requires nonempty single-line row IDs")
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("row IDs must be unique")
    lines = r"\n".join(
        rf"{re.escape(row_id)}: {_MAP_VALUE}" for row_id in row_ids
    )
    return lines + r"\n?"


def _contains_unpaired_surrogate(value: str) -> bool:
    index = 0
    while index < len(value):
        codepoint = ord(value[index])
        if 0xD800 <= codepoint <= 0xDBFF:
            if index + 1 >= len(value) or not 0xDC00 <= ord(value[index + 1]) <= 0xDFFF:
                return True
            index += 2
            continue
        if 0xDC00 <= codepoint <= 0xDFFF:
            return True
        index += 1
    return False


def parse_map_response(
    response: str,
    row_ids: tuple[str, ...],
    *,
    finish_reason: str,
    block_id: str | None = None,
) -> tuple[MapValue, ...]:
    """Validate all ordered single-line values atomically."""
    if finish_reason != "stop":
        raise BlockOutputError(
            f"expected finish_reason 'stop', got {finish_reason!r}", block_id
        )
    if (
        not row_ids
        or any(not row_id or "\n" in row_id or "\r" in row_id for row_id in row_ids)
        or len(set(row_ids)) != len(row_ids)
    ):
        raise BlockOutputError(
            "submitted row IDs must be nonempty, single-line, and unique", block_id
        )

    lines = response.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != len(row_ids):
        raise BlockOutputError(
            f"expected {len(row_ids)} map lines, got {len(lines)}", block_id
        )

    values = []
    for expected_id, line in zip(row_ids, lines, strict=True):
        match = re.fullmatch(rf"{re.escape(expected_id)}: ({_MAP_VALUE})", line)
        if match is None:
            raise BlockOutputError(f"expected a single-line value for row {expected_id}", block_id)
        value = match.group(1)
        if _contains_unpaired_surrogate(value):
            raise BlockOutputError(f"invalid Unicode string for row {expected_id}", block_id)
        values.append(MapValue(expected_id, value))
    return tuple(values)
