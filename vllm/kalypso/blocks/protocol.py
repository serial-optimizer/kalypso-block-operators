"""Shared runtime contract for block semantic operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from vllm.kalypso.blocks.config import BlockFilterConfig, BlockMapConfig
from vllm.kalypso.blocks.types import BlockBatch, PreparedBlockCall


class TokenCompletion(Protocol):
    """Executor capability needed by a block operator."""

    async def complete_tokens(
        self,
        *,
        raw_request,
        prompt_token_ids: tuple[int, ...],
        output_regex: str,
        max_tokens: int,
        priority: int = 0,
    ):
        """Complete exact prepared token IDs with constrained output."""


@dataclass(frozen=True)
class BlockRuntime:
    executor: TokenCompletion
    raw_request: object
    priority: int = 0
    tokenizer: Any = None
    chat_template: str | None = None
    max_model_len: int | None = None
    bytes_per_token: int | None = None
    kv_capacity_bytes: int | None = None
    memory_manager: Any = None


class UnaryBlockOperator(Protocol):
    """One-input, one-output semantic stage used by packing and execution."""

    position: int
    config: BlockFilterConfig | BlockMapConfig

    def preflight(self, runtime: BlockRuntime) -> None: ...

    def prepare(self, batch: BlockBatch, runtime: BlockRuntime) -> PreparedBlockCall: ...

    async def evaluate(self, call, runtime: BlockRuntime): ...
