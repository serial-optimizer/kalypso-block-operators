# execution/executor.py
from abc import ABC, abstractmethod
from typing import Optional


class CompletionResult:
    def __init__(
        self,
        text: str,
        request_id: str,
        finish_reason,
        prompt_tokens: Optional[int] = None,
        cached_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
    ):
        self.text = text
        self.request_id = request_id
        self.finish_reason = finish_reason
        # Token counts from the reply's `usage` (BLOCK_OPERATORS.md
        #  §9). None when the reply didn't
        # report them: cached_tokens needs the server flag
        # --enable-prompt-tokens-details. Optional keyword arguments, so
        # existing callers and test stubs that build a CompletionResult with
        # three arguments keep working.
        self.prompt_tokens = prompt_tokens
        self.cached_tokens = cached_tokens
        self.completion_tokens = completion_tokens


class LLMExecutor(ABC):
    @abstractmethod
    async def complete(
        self,
        raw_request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0
    ) -> CompletionResult:
        pass

    async def chatcomplete(
        self,
        raw_request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
        structured_outputs: Optional[dict] = None,
        sampling_overrides: Optional[dict] = None,
    ) -> CompletionResult:
        """structured_outputs: vLLM structured-output spec, e.g. {"json": schema}.
        sampling_overrides: request fields to replace the executor's sampling
        defaults with, e.g. {"frequency_penalty": 0.0}."""
        pass

    @abstractmethod
    async def unpin(self, request_id: str):
        pass

    @abstractmethod
    async def abort(self, request_id: str):
        pass
