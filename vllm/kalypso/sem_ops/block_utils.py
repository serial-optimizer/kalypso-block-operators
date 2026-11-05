"""Shared utilities for block semantic operators."""

import json
from itertools import count


def block_context_text(ctx) -> str:
    """Serialize context data consistently for BlockFilter and BlockMap."""
    chunks = []
    input_obj = getattr(ctx, "input", None)

    for attribute in ("data", "right_data"):
        messages = getattr(input_obj, attribute, None) or []

        if not isinstance(messages, list):
            messages = [messages]

        for message in messages:
            if not isinstance(message, dict):
                chunks.append(str(message))
                continue

            if str(message.get("role", "")).lower() == "system":
                continue

            content = message.get("content", "")
            if content is None:
                continue

            if isinstance(content, str):
                if content.strip():
                    chunks.append(content.strip())
            else:
                chunks.append(
                    json.dumps(content, ensure_ascii=False, default=str)
                )

    return "\n\n".join(chunks).strip()


# Process-local counter ensures IDs remain unique for duplicate source indices.
_ROW_ID_COUNTER = count()


def get_or_assign_row_id(ctx) -> str:
    """Return a stable unique row ID shared across block operators."""
    state = getattr(ctx, "state", None)
    existing = getattr(state, "block_row_id", None)

    if existing is not None:
        return str(existing)

    source_idx = getattr(state, "idx", -1)
    row_id = f"R{source_idx}:{next(_ROW_ID_COUNTER)}"

    if state is not None:
        state.block_row_id = row_id

    return row_id
