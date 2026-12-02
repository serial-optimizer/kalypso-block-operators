"""Rows, blocks and the execution trace."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any

_BLOCK_IDS = itertools.count()


@dataclass
class Row:
    """One tuple flowing through the pipeline.

    ``rid`` is stable for the life of the query.  A pair produced by a join has
    ``parent`` set to the left row's id and ``shared`` to the left row's text;
    ``text`` is then the right row's text.  ``outputs`` maps an operator label
    to that operator's answer for this row.
    """

    rid: str
    text: str
    shared: str | None = None
    parent: str | None = None
    right_id: str | None = None
    tokens: int = 0
    shared_tokens: int = 0
    outputs: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    # Survival estimate for the next filter (BM25 ordering), in (0, 1].
    p_survive: float = 1.0

    def derive_pair(self, right: "Row") -> "Row":
        return Row(
            rid=f"{self.rid}|{right.rid}",
            text=right.text,
            shared=self.text,
            parent=self.rid,
            right_id=right.rid,
            tokens=right.tokens,
            shared_tokens=self.tokens,
            outputs=dict(self.outputs),
            meta={**self.meta, "right_meta": right.meta},
        )


@dataclass
class Block:
    """An ordered list of rows evaluated together.

    ``live`` holds the indices (into ``rows``) still alive.  ``history`` is the
    chat history of the block's previous calls, so a block kept with fixed
    boundaries can continue its conversation and hit the prefix cache.
    """

    rows: list[Row]
    live: list[int] | None = None
    history: list[dict] | None = None
    # Position -> local label shown to the model ("1".."k"), fixed for life.
    bid: int = field(default_factory=lambda: next(_BLOCK_IDS))
    created_at: float = field(default_factory=time.monotonic)
    origin: str = "formed"  # formed | kept | reformed | recovery
    ops_run: int = 0

    def __post_init__(self):
        if self.live is None:
            self.live = list(range(len(self.rows)))

    @property
    def size(self) -> int:
        return len(self.rows)

    @property
    def live_rows(self) -> list[Row]:
        return [self.rows[i] for i in self.live]

    @property
    def occupancy(self) -> float:
        return len(self.live) / len(self.rows) if self.rows else 0.0

    def label(self, idx: int) -> str:
        return str(idx + 1)


@dataclass
class CallRecord:
    op: str
    stage: int
    block_id: int
    block_rows: int
    live_rows: int
    start: float
    end: float
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    kind: str = "block"  # block | recovery_split | recovery_single
    problems: dict[str, int] = field(default_factory=dict)
    origin: str = "formed"


class Trace:
    """Per-query trace: every LLM call, stage activity and block decisions."""

    def __init__(self):
        self.t0 = time.monotonic()
        self.calls: list[CallRecord] = []
        self.events: list[dict] = []
        self.first_output: dict[int, float] = {}
        self.first_input: dict[int, float] = {}
        self.last_output: dict[int, float] = {}
        self.counters: dict[str, int] = {}

    def now(self) -> float:
        return time.monotonic() - self.t0

    def add_call(self, rec: CallRecord):
        self.calls.append(rec)

    def event(self, kind: str, **kw):
        self.events.append({"t": round(self.now(), 4), "kind": kind, **kw})

    def count(self, key: str, n: int = 1):
        self.counters[key] = self.counters.get(key, 0) + n

    def mark_input(self, stage: int):
        self.first_input.setdefault(stage, self.now())

    def mark_output(self, stage: int):
        t = self.now()
        self.first_output.setdefault(stage, t)
        self.last_output[stage] = t

    def summary(self) -> dict:
        by_op: dict[str, dict] = {}
        for c in self.calls:
            d = by_op.setdefault(c.op, {
                "calls": 0, "recovery_calls": 0, "prompt_tokens": 0,
                "cached_tokens": 0, "completion_tokens": 0, "rows": 0,
                "live_rows": 0, "problems": {},
            })
            d["calls"] += 1
            if c.kind != "block":
                d["recovery_calls"] += 1
            d["prompt_tokens"] += c.prompt_tokens
            d["cached_tokens"] += c.cached_tokens
            d["completion_tokens"] += c.completion_tokens
            d["rows"] += c.block_rows
            d["live_rows"] += c.live_rows
            for k, v in c.problems.items():
                d["problems"][k] = d["problems"].get(k, 0) + v
        for d in by_op.values():
            d["mean_occupancy"] = (d["live_rows"] / d["rows"]) if d["rows"] else None
        return {
            "llm_calls": len(self.calls),
            "recovery_calls": sum(1 for c in self.calls if c.kind != "block"),
            "prompt_tokens": sum(c.prompt_tokens for c in self.calls),
            "cached_tokens": sum(c.cached_tokens for c in self.calls),
            "completion_tokens": sum(c.completion_tokens for c in self.calls),
            "by_op": by_op,
            "first_input": self.first_input,
            "first_output": self.first_output,
            "last_output": self.last_output,
            "counters": self.counters,
        }

    def to_json(self) -> dict:
        return {
            "summary": self.summary(),
            "calls": [
                {
                    "op": c.op, "stage": c.stage, "block": c.block_id,
                    "rows": c.block_rows, "live": c.live_rows,
                    "start": round(c.start, 4), "end": round(c.end, 4),
                    "prompt_tokens": c.prompt_tokens,
                    "cached_tokens": c.cached_tokens,
                    "completion_tokens": c.completion_tokens,
                    "finish": c.finish_reason, "kind": c.kind,
                    "problems": c.problems, "origin": c.origin,
                }
                for c in self.calls
            ],
            "events": self.events,
        }
