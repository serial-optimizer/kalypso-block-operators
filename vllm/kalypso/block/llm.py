"""LLM clients used by block operators.

``InProcessClient`` calls vLLM's chat-completion handler inside the Kalypso
server (the same path Kalypso's per-row operators use), with greedy decoding,
no repetition penalties (they corrupt structured lists), and an optional JSON
schema for guided decoding.  ``HTTPClient`` does the same over HTTP and is used
for out-of-engine checks.  ``FakeClient`` is a deterministic stub for tests.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class LLMReply:
    text: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0


def _usage(data: dict) -> tuple[int, int, int]:
    u = data.get("usage") or {}
    details = u.get("prompt_tokens_details") or {}
    return (int(u.get("prompt_tokens") or 0), int(details.get("cached_tokens") or 0),
            int(u.get("completion_tokens") or 0))


def _response_format(schema):
    if schema is None:
        return None
    return {"type": "json_schema",
            "json_schema": {"name": "block_answer", "schema": schema, "strict": True}}


class LLMClient:
    async def chat(self, messages: list[dict], max_tokens: int, schema: dict | None = None,
                   priority: int = 0) -> LLMReply:
        raise NotImplementedError

    def count_tokens(self, text_or_messages) -> int:
        if isinstance(text_or_messages, str):
            return max(1, len(text_or_messages) // 4)
        return sum(max(1, len(m.get("content", "")) // 4) + 4 for m in text_or_messages)


class InProcessClient(LLMClient):
    def __init__(self, raw_request, model: str, use_priority: bool = True):
        self.raw_request = raw_request
        self.model = model
        self.use_priority = use_priority
        try:
            from vllm.kalypso.budget import KVMemoryManager
            self._mgr = KVMemoryManager.get_instance()
        except Exception:  # pragma: no cover - outside the server
            self._mgr = None

    def count_tokens(self, text_or_messages) -> int:
        if self._mgr is None:
            return super().count_tokens(text_or_messages)
        return self._mgr.token_length(text_or_messages)

    async def chat(self, messages, max_tokens, schema=None, priority=0) -> LLMReply:
        try:  # vLLM 0.29 layout (container port)
            from vllm.entrypoints.openai.chat_completion.api_router import create_chat_completion
            from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        except ImportError:  # the historical fork
            from vllm.entrypoints.openai.api_server import create_chat_completion
            from vllm.entrypoints.openai.protocol import ChatCompletionRequest
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            max_tokens=int(max_tokens),
            temperature=0.0,
            top_p=1.0,
            seed=42,
            chat_template_kwargs={"enable_thinking": False},
        )
        if self.use_priority:
            kwargs["priority"] = int(priority)
        rf = _response_format(schema)
        if rf is not None:
            kwargs["response_format"] = rf
        req = ChatCompletionRequest(**kwargs)
        gen = await create_chat_completion(request=req, raw_request=self.raw_request)
        data = json.loads(gen.body.decode("utf-8"))
        if getattr(gen, "status_code", 200) >= 400:
            raise RuntimeError(f"LLM call failed: {data}")
        choice = data["choices"][0]
        p, c, g = _usage(data)
        return LLMReply(text=choice["message"].get("content") or "",
                        finish_reason=choice.get("finish_reason") or "",
                        prompt_tokens=p, cached_tokens=c, completion_tokens=g)


class HTTPClient(LLMClient):
    def __init__(self, base_url: str, model: str, tokenizer=None, use_priority=False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.tokenizer = tokenizer
        self.use_priority = use_priority
        self._session = None

    def count_tokens(self, text_or_messages) -> int:
        if self.tokenizer is None:
            return super().count_tokens(text_or_messages)
        if isinstance(text_or_messages, str):
            return len(self.tokenizer.encode(text_or_messages, add_special_tokens=False))
        s = self.tokenizer.apply_chat_template(text_or_messages, tokenize=False)
        return len(self.tokenizer.encode(s, add_special_tokens=False))

    async def chat(self, messages, max_tokens, schema=None, priority=0) -> LLMReply:
        import aiohttp
        if self._session is None:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800))
        body: dict[str, Any] = dict(model=self.model, messages=messages, max_tokens=int(max_tokens),
                                    temperature=0.0, top_p=1.0, seed=42,
                                    chat_template_kwargs={"enable_thinking": False})
        if self.use_priority:
            body["priority"] = int(priority)
        rf = _response_format(schema)
        if rf is not None:
            body["response_format"] = rf
        async with self._session.post(f"{self.base_url}/v1/chat/completions", json=body) as r:
            data = await r.json()
            if r.status >= 400:
                raise RuntimeError(f"LLM call failed: {data}")
        choice = data["choices"][0]
        p, c, g = _usage(data)
        return LLMReply(text=choice["message"].get("content") or "",
                        finish_reason=choice.get("finish_reason") or "",
                        prompt_tokens=p, cached_tokens=c, completion_tokens=g)

    async def close(self):
        if self._session is not None:
            await self._session.close()


class FakeClient(LLMClient):
    """Deterministic stub: ``responder(messages, max_tokens, schema) -> str or
    (str, finish_reason)``.  Records every call; can add latency."""

    def __init__(self, responder: Callable, delay: float = 0.0):
        self.responder = responder
        self.delay = delay
        self.calls: list[dict] = []

    async def chat(self, messages, max_tokens, schema=None, priority=0) -> LLMReply:
        self.calls.append({"messages": messages, "max_tokens": max_tokens,
                           "schema": schema, "priority": priority})
        if self.delay:
            await asyncio.sleep(self.delay)
        out = self.responder(messages, max_tokens, schema)
        text, finish = (out if isinstance(out, tuple) else (out, "stop"))
        pt = self.count_tokens(messages)
        return LLMReply(text=text, finish_reason=finish, prompt_tokens=pt,
                        cached_tokens=0, completion_tokens=self.count_tokens(text))
