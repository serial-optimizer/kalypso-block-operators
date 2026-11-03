# execution/vllm_executor.py
import json
import time
from fastapi import Request
from vllm.entrypoints.openai.protocol import CompletionRequest, ChatCompletionRequest
from vllm.entrypoints.openai.api_server import create_completion, create_chat_completion
from vllm.kalypso.pin_registry import PinnedRequestRegistry

from . import query_stats
from .executor import LLMExecutor, CompletionResult


def _usage_fields(data):
    """Token counts from an OpenAI-style reply's `usage`, as CompletionResult
    keyword arguments (BLOCK_OPERATORS.md §9).

    `prompt_tokens_details.cached_tokens` is the part of the prompt vLLM's
    prefix cache served. vLLM only fills `prompt_tokens_details` when the
    server runs with --enable-prompt-tokens-details; otherwise it is null and
    cached_tokens stays None (unknown), not 0.
    """
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


class VLLMExecutor(LLMExecutor):

    UNPIN_FUNCTION = 'unpin_request'
    LOG = False

    @classmethod
    def _log(cls, message: str):
        if cls.LOG:
            print(message)

    @staticmethod
    def _owner_key(raw_request: Request) -> str:
        return str(id(raw_request))
    
    def __init__(self, model: str):
        self.model = model

    def _build_chat_request(
        self,
        message,
        max_tokens,
        pin,
        priority,
        structured_outputs=None,
        sampling_overrides=None,
    ):
        # The arguments are collected in a dict so a caller can replace the
        # sampling defaults (sampling_overrides, e.g. the block filter turns
        # the penalties off) and constrain the output (structured_outputs,
        # e.g. {"json": schema}; pydantic turns the dict into vLLM's
        # StructuredOutputsParams, as it does for the same field over HTTP).
        # Keep the vllm_xargs line below exactly as written:
        # docker/kalypso/prepare.py rewrites it by string match for vLLM 0.29.
        request_args = dict(
            model=self.model,
            messages=message,
            max_tokens=min(max_tokens, 16384),
            temperature=0.0,
            seed=42,
            top_p=1.0,
            frequency_penalty=0.5,
            repetition_penalty=1.3,
            priority=priority,
            vllm_xargs={"pinned": pin},
            chat_template_kwargs={"enable_thinking": False},
        )
        if structured_outputs is not None:
            request_args["structured_outputs"] = structured_outputs
        request_args.update(sampling_overrides or {})
        return ChatCompletionRequest(**request_args)


    def _build_request(self, prompt, max_tokens, pin, priority):
        return CompletionRequest(
            model=self.model,
            prompt=prompt,
            max_tokens=min(max_tokens, 16384),
            temperature=0.0,
            seed=42,
            top_p=1.0,
            frequency_penalty=0.5,
            repetition_penalty=1.3,
            priority=priority,
            vllm_xargs={"pinned": pin},
        )

    async def execute(
        self,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
        structured_outputs: dict | None = None,
        sampling_overrides: dict | None = None,
    ) -> CompletionResult:
        llm_func = self.complete if type(prompt) is str else self.chatcomplete
        # structured_outputs / sampling_overrides are only implemented for
        # chat prompts; they're passed only when set, so existing callers
        # (and string prompts) go through exactly as before.
        extra = {}
        if structured_outputs is not None:
            extra["structured_outputs"] = structured_outputs
        if sampling_overrides:
            extra["sampling_overrides"] = sampling_overrides
        # Every operator's LLM calls go through here, so this is where each
        # call is measured: its duration and token counts, recorded under the
        # operator and query running in this asyncio task
        # (execution/query_stats.py; BLOCK_OPERATORS.md
        #  §9). Outside a query (no
        # QueryStats in the context) nothing is recorded. A call that raises
        # isn't recorded; the error fails the query anyway.
        started = time.monotonic()
        result = await llm_func(
            raw_request=raw_request,
            prompt=prompt,
            max_tokens=max_tokens,
            pin=pin,
            priority=priority,
            **extra,
        )
        stats = query_stats.current_query()
        if stats is not None:
            stats.record_call(
                query_stats.current_op_label(), started, time.monotonic(), result
            )
        return result


    async def chatcomplete(
        self,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
        structured_outputs: dict | None = None,
        sampling_overrides: dict | None = None,
    ) -> CompletionResult:
        req = self._build_chat_request(
            prompt,
            max_tokens,
            pin,
            priority,
            structured_outputs=structured_outputs,
            sampling_overrides=sampling_overrides,
        )
        prompt_items = len(prompt) if isinstance(prompt, list) else 1
        self._log(
            "[vllm-exec] "
            f"submit kind=chat "
            f"max_tokens={max_tokens} "
            f"pin={pin} "
            f"priority={priority} "
            f"prompt_items={prompt_items}"
        )

        gen = await create_chat_completion(
            request=req,
            raw_request=raw_request,
        )
        self._log(
            "[vllm-exec] "
            f"returned kind=chat "
            f"response_type={type(gen).__name__}"
        )

        raw = gen.body.decode("utf-8")
        data = json.loads(raw)
        request_id = data["id"]
        self._log(
            "[vllm-exec] "
            f"decoded kind=chat "
            f"request_id={request_id} "
            f"finish_reason={data['choices'][0].get('finish_reason', '')}"
        )
        if pin:
            PinnedRequestRegistry.instance().add(
                request_id,
                kind="chat",
                max_tokens=max_tokens,
                owner_key=self._owner_key(raw_request),
            )

        return CompletionResult(
            text=data['choices'][0]['message']['content'],
            request_id=request_id,
            finish_reason=data["choices"][0].get("finish_reason", ""),
            **_usage_fields(data),
        )


    async def complete(
        self,
        *,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0
    ) -> CompletionResult:
        req = self._build_request(prompt, max_tokens, pin, priority)
        prompt_len = len(prompt) if isinstance(prompt, str) else 1
        self._log(
            "[vllm-exec] "
            f"submit kind=completion "
            f"max_tokens={max_tokens} "
            f"pin={pin} "
            f"priority={priority} "
            f"prompt_len={prompt_len}"
        )

        gen = await create_completion(
            request=req,
            raw_request=raw_request,
        )
        self._log(
            "[vllm-exec] "
            f"returned kind=completion "
            f"response_type={type(gen).__name__}"
        )

        raw = gen.body.decode("utf-8")
        data = json.loads(raw)
        request_id = data["id"]
        self._log(
            "[vllm-exec] "
            f"decoded kind=completion "
            f"request_id={request_id} "
            f"finish_reason={data['choices'][0].get('finish_reason', '')}"
        )
        if pin:
            PinnedRequestRegistry.instance().add(
                request_id,
                kind="completion",
                max_tokens=max_tokens,
                owner_key=self._owner_key(raw_request),
            )

        return CompletionResult(
            text=data["choices"][0]["text"],
            request_id=request_id,
            finish_reason=data["choices"][0].get("finish_reason", ""),
            **_usage_fields(data),
        )

    async def unpin(self, raw_request: Request, request_id: str):
        engine = raw_request.app.state.engine_client
        self._log(f"[vllm-exec] unpin submit request_id={request_id}")
        await engine.engine_core.call_utility_async(
            VLLMExecutor.UNPIN_FUNCTION,
            request_id,
        )
        self._log(f"[vllm-exec] unpin done request_id={request_id}")
        PinnedRequestRegistry.instance().remove(request_id)

    async def abort(self, raw_request: Request, request_id: str):
        engine = raw_request.app.state.engine_client
        await engine.abort(request_id)
