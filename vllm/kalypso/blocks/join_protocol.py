"""Ordered complete-vector protocol for block semantic inner joins."""

from __future__ import annotations

import re

from vllm.kalypso.blocks.errors import BlockOutputError
from vllm.kalypso.blocks.types import JoinMatch


def join_output_regex(left_ids: tuple[str, ...], right_count: int) -> str:
    """Require one fixed-width ASCII decision vector per left row."""
    if right_count <= 0:
        raise ValueError("a join tile requires at least one right row")
    if (
        not left_ids
        or any(not row_id or "\n" in row_id or "\r" in row_id for row_id in left_ids)
        or len(set(left_ids)) != len(left_ids)
    ):
        raise ValueError("left row IDs must be nonempty, single-line, and unique")
    lines = r"\n".join(
        rf"{re.escape(row_id)}: [01]{{{right_count}}}" for row_id in left_ids
    )
    return lines + r"\n?"


def parse_join_response(
    response: str,
    left_ids: tuple[str, ...],
    right_ids: tuple[str, ...],
    *,
    finish_reason: str,
    tile_id: str | None = None,
) -> tuple[JoinMatch, ...]:
    """Validate an entire rectangular response before returning positive pairs."""
    if finish_reason != "stop":
        raise BlockOutputError(
            f"join expected finish_reason 'stop', got {finish_reason!r}", tile_id
        )
    if (
        not left_ids
        or any(not row_id or "\n" in row_id or "\r" in row_id for row_id in left_ids)
        or len(set(left_ids)) != len(left_ids)
    ):
        raise BlockOutputError("submitted left IDs are invalid", tile_id)
    if (
        not right_ids
        or any(not row_id or "\n" in row_id or "\r" in row_id for row_id in right_ids)
        or len(set(right_ids)) != len(right_ids)
    ):
        raise BlockOutputError("submitted right IDs are invalid", tile_id)

    lines = response.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != len(left_ids):
        raise BlockOutputError(
            f"expected {len(left_ids)} join vectors, got {len(lines)}", tile_id
        )

    matches = []
    for left_id, line in zip(left_ids, lines, strict=True):
        match = re.fullmatch(rf"{re.escape(left_id)}: ([01]+)", line)
        if match is None or len(match.group(1)) != len(right_ids):
            raise BlockOutputError(
                f"expected a {len(right_ids)}-bit vector for left row {left_id}",
                tile_id,
            )
        for right_id, decision in zip(right_ids, match.group(1), strict=True):
            if decision == "1":
                matches.append(JoinMatch(left_id, right_id))
    return tuple(matches)
