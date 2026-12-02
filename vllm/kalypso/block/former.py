"""Block formation: batch.size, linger.ms and a token cap.

Rows are buffered per stage.  A block is flushed when whichever comes first:
  * the buffer holds ``size`` rows (batch.size),
  * adding the next row would exceed ``max_tokens`` prompt tokens,
  * ``linger_ms`` has passed since the first row entered the (empty) buffer
    (Kafka's linger.ms semantics), or
  * the input ends (``close``).
An underfilled block trades request amortisation for bounded pipeline latency.
"""

from __future__ import annotations

import asyncio
import math
from typing import Awaitable, Callable


class BlockFormer:
    def __init__(self, size: int, linger_ms: float | None,
                 emit: Callable[[list, str], Awaitable[None]],
                 max_tokens: int | None = None,
                 row_tokens: Callable = lambda r: r.tokens,
                 base_tokens: int = 0,
                 group_key: Callable | None = None):
        self.size = max(1, int(size))
        self.linger = (None if linger_ms is None or (isinstance(linger_ms, float) and math.isinf(linger_ms))
                       else max(0.0, float(linger_ms)) / 1000.0)
        self.emit = emit
        self.max_tokens = max_tokens
        self.row_tokens = row_tokens
        self.base_tokens = base_tokens
        self.group_key = group_key
        self.buf: list = []
        self.buf_tokens = 0
        self._timer: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self.flushes = {"size": 0, "tokens": 0, "linger": 0, "eof": 0}
        self.closed = False

    async def add(self, row):
        async with self._lock:
            t = self.row_tokens(row) or 0
            if (self.max_tokens is not None and self.buf
                    and self.base_tokens + self.buf_tokens + t > self.max_tokens):
                await self._flush_locked("tokens")
            self.buf.append(row)
            self.buf_tokens += t
            if len(self.buf) >= self.size:
                await self._flush_locked("size")
            elif self.linger is not None and self._timer is None:
                self._timer = asyncio.create_task(self._linger_flush())

    async def add_many(self, rows):
        for r in rows:
            await self.add(r)

    async def _linger_flush(self):
        try:
            await asyncio.sleep(self.linger)
        except asyncio.CancelledError:
            return
        async with self._lock:
            self._timer = None
            if self.buf:
                await self._flush_locked("linger")

    async def _flush_locked(self, reason: str):
        if self._timer is not None and asyncio.current_task() is not self._timer:
            self._timer.cancel()
        self._timer = None
        rows, self.buf, self.buf_tokens = self.buf, [], 0
        if not rows:
            return
        self.flushes[reason] += 1
        await self.emit(rows, reason)

    async def close(self):
        async with self._lock:
            self.closed = True
            if self.buf:
                await self._flush_locked("eof")
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
