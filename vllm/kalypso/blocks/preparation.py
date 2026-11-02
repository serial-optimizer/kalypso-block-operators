"""Shared exact-token rendering and fit checks for unary block operators."""

from __future__ import annotations

from vllm.kalypso.blocks.errors import BlockConfigurationError, BlockSizingError
from vllm.kalypso.blocks.protocol import BlockRuntime
from vllm.kalypso.blocks.types import BlockBatch, validate_batch


def prepare_prompt_tokens(
    batch: BlockBatch,
    messages: list[dict[str, str]],
    runtime: BlockRuntime,
    *,
    position: int,
    max_rows: int,
    max_prompt_tokens: int,
    max_output_tokens: int,
) -> tuple[tuple[int, ...], int]:
    """Render exact serving-template IDs and enforce the shared request budget."""
    validate_batch(batch)
    if not batch.active_positions:
        raise BlockConfigurationError("empty selections do not need preparation")
    if len(batch.active_positions) > max_rows:
        raise BlockSizingError(
            f"block has {len(batch.active_positions)} active rows; limit is {max_rows}"
        )
    row_ids = tuple(
        batch.envelope.rows[index].row_id for index in batch.active_positions
    )
    return render_prompt_tokens(
        messages,
        runtime,
        position=position,
        max_prompt_tokens=max_prompt_tokens,
        max_output_tokens=max_output_tokens,
        error_identity=row_ids[0] if len(row_ids) == 1 else None,
    )


def render_prompt_tokens(
    messages: list[dict[str, str]],
    runtime: BlockRuntime,
    *,
    position: int,
    max_prompt_tokens: int,
    max_output_tokens: int,
    error_identity: str | None = None,
) -> tuple[tuple[int, ...], int]:
    """Render arbitrary operator messages and enforce shared exact token/KV limits."""
    if runtime.tokenizer is None:
        raise BlockConfigurationError("serving tokenizer is unavailable", position)
    if runtime.max_model_len is None or runtime.max_model_len <= 0:
        raise BlockConfigurationError("served max_model_len is unavailable", position)
    if runtime.bytes_per_token is None or runtime.bytes_per_token <= 0:
        raise BlockConfigurationError("KV bytes-per-token estimate is unavailable", position)

    prompt_limit = min(
        max_prompt_tokens,
        runtime.max_model_len - max_output_tokens,
    )
    if prompt_limit <= 0:
        raise BlockConfigurationError(
            "max_output_tokens leaves no room for an input prompt", position
        )
    try:
        rendered = runtime.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            chat_template=runtime.chat_template,
        )
        token_ids = tuple(rendered)
    except Exception as exc:
        raise BlockConfigurationError(
            "could not render block prompt with the serving chat template", position
        ) from exc
    if not token_ids or any(type(token_id) is not int for token_id in token_ids):
        raise BlockConfigurationError(
            "serving tokenizer did not return a nonempty token-ID sequence", position
        )
    if len(token_ids) > prompt_limit:
        raise BlockSizingError(
            f"rendered prompt has {len(token_ids)} tokens; effective limit is "
            f"{prompt_limit} (configured={max_prompt_tokens}, "
            f"served_context={runtime.max_model_len}, output_reserved={max_output_tokens})",
            error_identity,
        )

    estimated_kv_bytes = (len(token_ids) + max_output_tokens) * runtime.bytes_per_token
    if (
        runtime.kv_capacity_bytes is not None
        and estimated_kv_bytes > runtime.kv_capacity_bytes
    ):
        raise BlockSizingError(
            f"request reserves {estimated_kv_bytes} KV bytes; total capacity is "
            f"{runtime.kv_capacity_bytes}",
            error_identity,
        )
    return token_ids, estimated_kv_bytes
