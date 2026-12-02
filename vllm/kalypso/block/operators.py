"""Block filter, block map and block join, with validation and recovery.

One call evaluates one operator over one block.  Rows whose answer is missing
or untrustworthy are recovered: the block is split in half and re-asked, down
to single rows; a single row that still fails gets one plain per-tuple call,
and if that fails too a default answer (filter: false, map: "") is recorded and
counted as ``unrecovered``.  Every recovery call is a normal traced call, so all
cost metrics include it.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from . import prompts as P
from .config import FILTER, JOIN, MAP, BlockConfig, OpSpec
from .core import Block, CallRecord, Row, Trace
from .llm import LLMClient, LLMReply
from .validate import (parse_join_1xj, parse_join_kxj, parse_rows,
                       parse_single_bool)


# --------------------------------------------------------------- admission

class Gate:
    """Admission control for block calls.  The default caps concurrent calls;
    ``KalypsoGate`` reserves KV memory through Kalypso's manager."""

    def __init__(self, max_inflight: int = 64):
        self.sem: dict[int, asyncio.Semaphore] = {}
        self.max_inflight = max_inflight
        self.peak_reserved_tokens = 0
        self.reserved_tokens = 0

    def _sem(self, stage):
        if stage not in self.sem:
            self.sem[stage] = asyncio.Semaphore(self.max_inflight)
        return self.sem[stage]

    async def acquire(self, stage: int, tokens: int):
        await self._sem(stage).acquire()
        self.reserved_tokens += tokens
        self.peak_reserved_tokens = max(self.peak_reserved_tokens, self.reserved_tokens)

    async def release(self, stage: int, tokens: int):
        self.reserved_tokens -= tokens
        self._sem(stage).release()


class KalypsoGate(Gate):
    """Each block call reserves (prompt + max output) tokens of KV memory in
    its stage's budget in Kalypso's KVMemoryManager, as one combined
    reservation.  Stage budgets are registered by the engine.  A block larger
    than the whole stage budget is force-admitted when its stage is idle."""

    STAGE_BASE = 10_000

    def __init__(self, n_stages: int, max_inflight: int = 64):
        super().__init__(max_inflight)
        from vllm.kalypso.budget import KVMemoryManager
        self.mgr = KVMemoryManager.get_instance()
        self.bpt = self.mgr.bytes_per_token
        # Downstream stages get a larger share: they drain the pipeline.
        weights = [1.0 + i for i in range(n_stages)]
        total = sum(weights)
        for i in range(n_stages):
            f = weights[i] / total
            self.mgr.register_stage(self.STAGE_BASE + i, f, min_fraction=f, max_fraction=f)

    async def acquire(self, stage: int, tokens: int):
        await self._sem(stage).acquire()
        sid = self.STAGE_BASE + stage
        need = tokens * self.bpt
        _, cap = self.mgr.stage_usage(sid)
        if need > cap:
            while self.mgr.stage_inflight(sid) > 0:
                await asyncio.sleep(0.01)
            await self.mgr.force_allocate_stage(sid, need)
        else:
            await self.mgr.allocate_stage(sid, need)
        self.reserved_tokens += tokens
        self.peak_reserved_tokens = max(self.peak_reserved_tokens, self.reserved_tokens)

    async def release(self, stage: int, tokens: int):
        await self.mgr.release_stage(self.STAGE_BASE + stage, tokens * self.bpt)
        await super().release(stage, tokens)


# ------------------------------------------------------------------ results

@dataclass
class RowsResult:
    """Answers by row index for a filter/map block."""
    answers: dict[int, object] = field(default_factory=dict)
    history: list | None = None       # set when the block may continue its conversation
    unrecovered: int = 0


@dataclass
class JoinResult:
    pairs: list[tuple[int, int]] = field(default_factory=list)   # (left idx, right idx)
    history: list | None = None
    unrecovered: int = 0


class BlockOperator:
    MAX_RECOVERY_DEPTH = 8

    def __init__(self, spec: OpSpec, stage: int, cfg: BlockConfig, client: LLMClient,
                 trace: Trace, gate: Gate):
        self.spec = spec
        self.stage = stage
        self.cfg = cfg
        self.client = client
        self.trace = trace
        self.gate = gate
        self.label = spec.label or f"{spec.kind}{stage}"
        self.priority = -stage  # downstream first (vLLM: lower value runs earlier)

    # ---- one traced, admitted LLM call
    async def _call(self, messages, max_tokens, schema, block: Block | None, rows: int,
                    live: int, kind: str) -> LLMReply:
        est = self.client.count_tokens(messages) + max_tokens
        await self.gate.acquire(self.stage, est)
        t0 = self.trace.now()
        try:
            reply = await self.client.chat(
                messages, max_tokens=max_tokens,
                schema=schema if self.cfg.output_mode == "guided" else None,
                priority=self.priority)
        finally:
            await self.gate.release(self.stage, est)
        rec = CallRecord(op=self.label, stage=self.stage,
                         block_id=block.bid if block is not None else -1,
                         block_rows=rows, live_rows=live, start=t0, end=self.trace.now(),
                         prompt_tokens=reply.prompt_tokens, cached_tokens=reply.cached_tokens,
                         completion_tokens=reply.completion_tokens,
                         finish_reason=reply.finish_reason, kind=kind,
                         origin=block.origin if block is not None else "")
        self.trace.add_call(rec)
        return reply, rec


class BlockRowsOperator(BlockOperator):
    """Block filter and block map."""

    def _max_tokens(self, n: int) -> int:
        if self.spec.kind == FILTER:
            per = 9 if self.cfg.output_mode == "guided" else 7
            return 16 + per * n
        return 16 + (self.spec.answer_tokens_per_row + 8) * n

    def _task(self, labels):
        fn = P.filter_task if self.spec.kind == FILTER else P.map_task
        return {"role": "user", "content": fn(self.spec.instruction, labels, self.cfg.output_mode)}

    def _schema(self, labels):
        if self.spec.kind == FILTER:
            return P.filter_schema(labels)
        return P.map_schema(labels)

    async def run(self, block: Block, continue_history: bool) -> RowsResult:
        idxs = list(block.live)
        labels = [block.label(i) for i in idxs]
        if continue_history and block.history:
            messages = block.history + [self._task(labels)]
        else:
            messages = [P.system_msg(), *P.rows_messages(block, idxs), self._task(labels)]
        reply, rec = await self._call(messages, self._max_tokens(len(idxs)), self._schema(labels),
                                      block, block.size, len(idxs), "block")
        parsed = parse_rows(reply.text, labels, self.spec.kind, self.cfg.output_mode,
                            reply.finish_reason)
        rec.problems = dict(parsed.problems)
        res = RowsResult()
        lab2idx = {block.label(i): i for i in idxs}
        for lab, v in parsed.answers.items():
            res.answers[lab2idx[lab]] = v
        if parsed.ok:
            res.history = messages + [{"role": "assistant", "content": reply.text}]
        missing = [i for i in idxs if i not in res.answers]
        if missing:
            self.trace.count(f"{self.label}.rows_recovered", len(missing))
            sub = await self._recover([block.rows[i] for i in missing], depth=1)
            for i, row in zip(missing, [block.rows[i] for i in missing]):
                if row.rid in sub.answers:
                    res.answers[i] = sub.answers[row.rid]
            res.unrecovered += sub.unrecovered
        return res

    async def _recover(self, rows: list[Row], depth: int):
        """Answers keyed by row id."""
        out = RowsResult()
        if not self.cfg.recovery:
            for r in rows:
                out.answers[r.rid] = self._default()
                out.unrecovered += 1
            self.trace.count(f"{self.label}.unrecovered", len(rows))
            return out
        if len(rows) == 1:
            return await self._single(rows[0])
        halves = [rows[: len(rows) // 2], rows[len(rows) // 2:]]
        for half in halves:
            b = Block(rows=half, origin="recovery")
            labels = [b.label(i) for i in range(b.size)]
            messages = [P.system_msg(), *P.rows_messages(b), self._task(labels)]
            reply, rec = await self._call(messages, self._max_tokens(b.size), self._schema(labels),
                                          b, b.size, b.size, "recovery_split")
            parsed = parse_rows(reply.text, labels, self.spec.kind, self.cfg.output_mode,
                                reply.finish_reason)
            rec.problems = dict(parsed.problems)
            left = []
            for i, r in enumerate(half):
                lab = b.label(i)
                if lab in parsed.answers:
                    out.answers[r.rid] = parsed.answers[lab]
                else:
                    left.append(r)
            if left:
                if depth >= self.MAX_RECOVERY_DEPTH:
                    for r in left:
                        out.answers[r.rid] = self._default()
                        out.unrecovered += 1
                else:
                    sub = await self._recover(left, depth + 1)
                    out.answers.update(sub.answers)
                    out.unrecovered += sub.unrecovered
        return out

    def _default(self):
        return False if self.spec.kind == FILTER else ""

    async def _single(self, row: Row) -> RowsResult:
        """Per-tuple fallback: one row, one call, the block format first, then
        a plain TRUE/FALSE (or free text) question."""
        out = RowsResult()
        b = Block(rows=[row], origin="recovery")
        labels = ["1"]
        messages = [P.system_msg(), *P.rows_messages(b), self._task(labels)]
        reply, rec = await self._call(messages, self._max_tokens(1), self._schema(labels), b, 1, 1,
                                      "recovery_single")
        parsed = parse_rows(reply.text, labels, self.spec.kind, self.cfg.output_mode,
                            reply.finish_reason)
        rec.problems = dict(parsed.problems)
        if "1" in parsed.answers:
            out.answers[row.rid] = parsed.answers["1"]
            return out
        if self.spec.kind == FILTER:
            q = (f"Condition: {self.spec.instruction}\nDoes the row satisfy the condition? "
                 "Answer TRUE or FALSE only.")
        else:
            q = f"Instruction: {self.spec.instruction}\nAnswer on one line with no explanation."
        messages = [P.system_msg(), *P.rows_messages(b), {"role": "user", "content": q}]
        reply, rec = await self._call(messages, self._max_tokens(1), None, b, 1, 1, "recovery_single")
        if self.spec.kind == FILTER:
            v = parse_single_bool(reply.text)
        else:
            v = (reply.text or "").strip().splitlines()[0].strip() if (reply.text or "").strip() else None
        if v is None:
            out.answers[row.rid] = self._default()
            out.unrecovered += 1
            self.trace.count(f"{self.label}.unrecovered")
        else:
            out.answers[row.rid] = v
        return out


class BlockJoinOperator(BlockOperator):
    """1 x j: one left row against j candidates -> matching candidate numbers.
    k x j: k left rows against j right rows -> matching pairs."""

    def _max_tokens_1xj(self, j):
        return 24 + 4 * j

    def _max_tokens_kxj(self, k, j):
        return 24 + 9 * k * j

    async def run_1xj(self, left: Row, cands: list[Row], depth: int = 0,
                      kind: str = "block") -> JoinResult:
        j = len(cands)
        messages = P.join_1xj_messages(left.text, [c.text for c in cands], self.spec.instruction,
                                       self.cfg.output_mode)
        reply, rec = await self._call(messages, self._max_tokens_1xj(j), P.join_1xj_schema(j),
                                      None, j, j, kind)
        parsed = parse_join_1xj(reply.text, j, self.cfg.output_mode, reply.finish_reason)
        rec.problems = dict(parsed.problems)
        res = JoinResult()
        if parsed.complete and not parsed.problems.get("malformed"):
            res.pairs = [(0, m - 1) for m in parsed.answers["matches"]]
            if parsed.ok:
                res.history = messages + [{"role": "assistant", "content": reply.text}]
            return res
        # Incomplete or malformed: the unlisted candidates are unknown.
        self.trace.count(f"{self.label}.blocks_recovered")
        if not self.cfg.recovery or depth >= self.MAX_RECOVERY_DEPTH:
            res.unrecovered = j
            self.trace.count(f"{self.label}.unrecovered", j)
            return res
        if j == 1:
            return await self._single_pair(left, cands[0])
        h = j // 2
        a = await self.run_1xj(left, cands[:h], depth + 1, "recovery_split")
        b = await self.run_1xj(left, cands[h:], depth + 1, "recovery_split")
        res.pairs = a.pairs + [(0, r + h) for _, r in b.pairs]
        res.unrecovered = a.unrecovered + b.unrecovered
        return res

    async def _single_pair(self, left: Row, cand: Row) -> JoinResult:
        q = (f"Condition: {self.spec.instruction}\nDo the LEFT record and the CANDIDATE together "
             "satisfy the condition? Answer TRUE or FALSE only.")
        messages = [P.system_msg(), {"role": "user", "content": "LEFT RECORD:\n" + left.text},
                    {"role": "user", "content": "CANDIDATE:\n" + cand.text},
                    {"role": "user", "content": q}]
        reply, rec = await self._call(messages, 8, None, None, 1, 1, "recovery_single")
        v = parse_single_bool(reply.text)
        res = JoinResult()
        if v is None:
            res.unrecovered = 1
            self.trace.count(f"{self.label}.unrecovered")
        elif v:
            res.pairs = [(0, 0)]
        return res

    async def run_kxj(self, lefts: list[Row], rights: list[Row], depth: int = 0,
                      kind: str = "block") -> JoinResult:
        k, j = len(lefts), len(rights)
        if k == 1:
            return await self.run_1xj(lefts[0], rights, depth, kind)
        messages = P.join_kxj_messages([r.text for r in lefts], [r.text for r in rights],
                                       self.spec.instruction, self.cfg.output_mode)
        reply, rec = await self._call(messages, self._max_tokens_kxj(k, j), P.join_kxj_schema(k, j),
                                      None, k * j, k * j, kind)
        parsed = parse_join_kxj(reply.text, k, j, self.cfg.output_mode, reply.finish_reason)
        rec.problems = dict(parsed.problems)
        res = JoinResult()
        if parsed.complete and not parsed.problems.get("malformed"):
            res.pairs = [(li - 1, ri - 1) for li, ri in parsed.answers["pairs"]]
            return res
        self.trace.count(f"{self.label}.blocks_recovered")
        if not self.cfg.recovery or depth >= self.MAX_RECOVERY_DEPTH:
            res.unrecovered = k * j
            return res
        h = k // 2
        a = await self.run_kxj(lefts[:h], rights, depth + 1, "recovery_split")
        b = await self.run_kxj(lefts[h:], rights, depth + 1, "recovery_split")
        res.pairs = a.pairs + [(li + h, ri) for li, ri in b.pairs]
        res.unrecovered = a.unrecovered + b.unrecovered
        return res


def make_operator(spec, stage, cfg, client, trace, gate):
    if spec.kind == JOIN:
        return BlockJoinOperator(spec, stage, cfg, client, trace, gate)
    return BlockRowsOperator(spec, stage, cfg, client, trace, gate)
