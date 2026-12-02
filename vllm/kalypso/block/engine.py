"""Streaming block pipeline.

Each operator is a stage.  Rows reach a stage either as loose rows, which a
``BlockFormer`` packs into blocks (batch.size / linger.ms / token cap), or as a
whole block kept from the previous operator (fixed boundaries).  Every block
call runs as its own asyncio task, so all stages are active at once and a
downstream stage starts as soon as its first block is ready ("pipelined").
In "materialized" mode a stage's outputs are held until the stage has
finished, then released to the next stage (operator-at-a-time).

Block management after a filter/map/join whose next operator is a filter/map:
  fixed      keep the block (its live rows) and continue its conversation;
  always     re-form: hand the live rows to the next stage's former;
  threshold  keep while live/size >= theta, else re-form.
Rows entering a join are always handed over as rows (the join forms its own
1 x j or k x j blocks).  Pairs from a join are re-formed per left row, so a
re-formed pair block never mixes two contracts.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .config import FILTER, JOIN, MAP, BlockConfig, OpSpec
from .core import Block, Row, Trace
from .former import BlockFormer
from .llm import LLMClient
from .operators import Gate, make_operator
from .ordering import BM25, assign_survival, order_block, survival_probabilities


class _Stage:
    def __init__(self, idx: int, spec: OpSpec, op):
        self.idx = idx
        self.spec = spec
        self.op = op
        self.formers: dict[Any, BlockFormer] = {}
        self.inflight: set[asyncio.Task] = set()
        self.held: list[tuple[str, Any]] = []   # materialized mode
        self.done = asyncio.Event()
        self.closed = False


class BlockPipeline:
    def __init__(self, specs: list[OpSpec], cfg: BlockConfig, client: LLMClient,
                 gate: Gate | None = None, trace: Trace | None = None):
        if not specs:
            raise ValueError("empty plan")
        self.specs = specs
        self.cfg = cfg
        self.client = client
        self.trace = trace or Trace()
        self.gate = gate or Gate(cfg.max_inflight)
        self.stages = [_Stage(i, s, make_operator(s, i, cfg, client, self.trace, self.gate))
                       for i, s in enumerate(specs)]
        self.outputs: list[Row] = []
        # answers[op_label][row id] = answer; joins: [left id] = list of matched right ids
        self.answers: dict[str, dict[str, Any]] = {s.op.label: {} for s in self.stages}
        self.evaluated_pairs: dict[str, set] = {}
        self._errors: list[BaseException] = []
        self._right_bm25: dict[int, Any] = {}
        self._pair_p: dict[int, dict[str, float]] = {}

    # ------------------------------------------------------------ helpers
    def _policy(self, spec: OpSpec):
        return (spec.policy or self.cfg.policy,
                self.cfg.theta if spec.theta is None else spec.theta)

    def _linger(self, spec: OpSpec):
        return self.cfg.linger_ms if spec.linger_ms is None else spec.linger_ms

    def _tokens(self, text: str) -> int:
        return self.client.count_tokens(text)

    def _spawn(self, st: _Stage, coro):
        task = asyncio.create_task(self._guard(coro))
        st.inflight.add(task)
        task.add_done_callback(st.inflight.discard)

    async def _guard(self, coro):
        try:
            await coro
        except BaseException as e:  # surface errors to run()
            self._errors.append(e)
            raise

    # ------------------------------------------------------------ routing
    async def _deliver_rows(self, s: int, rows: list[Row]):
        if not rows:
            return
        if s >= len(self.stages):
            self.outputs.extend(rows)
            return
        st = self.stages[s]
        if self.cfg.mode == "materialized" and s > 0 and not self.stages[s - 1].done.is_set():
            st.held.append(("rows", rows))
            return
        if st.spec.kind == JOIN:
            await self._join_rows(st, rows)
            return
        for r in rows:
            key = r.parent if r.parent is not None else None
            former = st.formers.get(key)
            if former is None:
                former = self._make_former(st, key)
                st.formers[key] = former
            await former.add(r)

    async def _deliver_block(self, s: int, block: Block):
        if s >= len(self.stages):
            self.outputs.extend(block.live_rows)
            return
        st = self.stages[s]
        if self.cfg.mode == "materialized" and s > 0 and not self.stages[s - 1].done.is_set():
            st.held.append(("block", block))
            return
        self._spawn(st, self._run_rows_block(st, block))

    def _make_former(self, st: _Stage, key):
        fresh_input = st.idx == 0 or self.specs[st.idx - 1].kind == JOIN

        async def emit(rows, reason):
            self.trace.event("flush", stage=st.idx, rows=len(rows), reason=reason)
            self.trace.count(f"flush.{st.idx}.{reason}")
            if fresh_input and st.spec.kind == FILTER and self.cfg.ordering != "none":
                rows = order_block(rows, self.cfg.ordering, seed=self.cfg.seed)
            origin = "formed" if fresh_input else "reformed"
            self._spawn(st, self._run_rows_block(st, Block(rows=rows, origin=origin)))

        size = st.spec.block_size
        if st.spec.kind == JOIN and st.spec.join_shape == "kxj":
            size = st.spec.k
        return BlockFormer(size=size, linger_ms=self._linger(st.spec), emit=emit,
                           max_tokens=self.cfg.max_block_tokens,
                           row_tokens=lambda r: r.tokens + 8, base_tokens=400)

    # ------------------------------------------------------------ filter / map
    async def _run_rows_block(self, st: _Stage, block: Block):
        self.trace.mark_input(st.idx)
        cont = block.origin == "kept" and block.history is not None
        res = await st.op.run(block, continue_history=cont)
        label = st.op.label
        survivors = []
        for i in block.live:
            v = res.answers.get(i)
            row = block.rows[i]
            row.outputs[label] = v
            self.answers[label][row.rid] = v
            if st.spec.kind == MAP or v is True:
                survivors.append(i)
        self.trace.event("block_done", stage=st.idx, block=block.bid, size=block.size,
                         live_in=len(block.live), live_out=len(survivors), origin=block.origin)
        if survivors:
            self.trace.mark_output(st.idx)
        await self._route_after(st, block, survivors, res.history)

    async def _route_after(self, st: _Stage, block: Block, survivors: list[int], history):
        if not survivors:
            return
        nxt = st.idx + 1
        if nxt >= len(self.stages):
            self.outputs.extend(block.rows[i] for i in survivors)
            return
        if self.specs[nxt].kind == JOIN:
            await self._deliver_rows(nxt, [block.rows[i] for i in survivors])
            return
        policy, theta = self._policy(st.spec)
        occ = len(survivors) / block.size
        keep = policy == "fixed" or (policy == "threshold" and occ >= theta)
        self.trace.count(f"decision.{st.idx}.{'keep' if keep else 'reform'}")
        self.trace.event("decision", stage=st.idx, block=block.bid, occupancy=round(occ, 3),
                         keep=keep, policy=policy)
        if keep:
            kept = Block(rows=block.rows, live=list(survivors), history=history, bid=block.bid,
                         origin="kept", ops_run=block.ops_run + 1)
            await self._deliver_block(nxt, kept)
        else:
            await self._deliver_rows(nxt, [block.rows[i] for i in survivors])

    # ------------------------------------------------------------ join
    def _candidates(self, st: _Stage, left: Row) -> list[Row]:
        right = st.spec.right or []
        if not st.spec.top_k or st.spec.top_k >= len(right):
            return list(right)
        bm = self._right_bm25.get(st.idx)
        if bm is None:
            bm = BM25([r.text for r in right])
            self._right_bm25[st.idx] = bm
        scores = bm.score(left.text)
        idx = sorted(range(len(right)), key=lambda i: -scores[i])[: st.spec.top_k]
        return [right[i] for i in sorted(idx)]

    async def _join_rows(self, st: _Stage, rows: list[Row]):
        if st.spec.join_shape == "kxj":
            former = st.formers.get(None)
            if former is None:
                async def emit(lefts, reason):
                    self.trace.count(f"flush.{st.idx}.{reason}")
                    right = list(st.spec.right or [])
                    j = st.spec.block_size
                    for c in range(0, len(right), j):
                        self._spawn(st, self._run_kxj(st, lefts, right[c:c + j]))
                former = BlockFormer(size=st.spec.k, linger_ms=self._linger(st.spec), emit=emit,
                                     max_tokens=self.cfg.max_block_tokens,
                                     row_tokens=lambda r: r.tokens + 8, base_tokens=400)
                st.formers[None] = former
            for r in rows:
                await former.add(r)
            return
        j = st.spec.block_size
        for left in rows:
            cands = self._candidates(st, left)
            for c in range(0, len(cands), j):
                self._spawn(st, self._run_1xj(st, left, cands[c:c + j]))

    async def _run_1xj(self, st: _Stage, left: Row, cands: list[Row]):
        self.trace.mark_input(st.idx)
        res = await st.op.run_1xj(left, cands)
        matched = sorted({ri for _, ri in res.pairs})
        await self._join_emit(st, left, cands, matched, res.history)

    async def _run_kxj(self, st: _Stage, lefts: list[Row], rights: list[Row]):
        self.trace.mark_input(st.idx)
        res = await st.op.run_kxj(lefts, rights)
        by_left: dict[int, list[int]] = {}
        for li, ri in res.pairs:
            by_left.setdefault(li, []).append(ri)
        for li, left in enumerate(lefts):
            await self._join_emit(st, left, rights, sorted(set(by_left.get(li, []))), None)

    async def _join_emit(self, st: _Stage, left: Row, cands: list[Row], matched: list[int], history):
        label = st.op.label
        ev = self.evaluated_pairs.setdefault(label, set())
        for c in cands:
            ev.add((left.rid, c.rid))
        got = self.answers[label].setdefault(left.rid, [])
        got.extend(cands[i].rid for i in matched)
        pairs = [left.derive_pair(c) for c in cands]
        table = self._pair_p.get(st.idx + 1)
        if table:
            for p in pairs:
                p.p_survive = table.get(p.right_id, 1.0)
        for i in matched:
            pairs[i].outputs[label] = True
        self.trace.event("block_done", stage=st.idx, size=len(cands), live_in=len(cands),
                         live_out=len(matched), origin="join")
        if matched:
            self.trace.mark_output(st.idx)
        block = Block(rows=pairs, live=list(range(len(pairs))), origin="join")
        await self._route_after(st, block, matched, history)

    # ------------------------------------------------------------ lifecycle
    async def _close_stage(self, s: int):
        st = self.stages[s]
        if self.cfg.mode == "materialized" and st.held:
            held, st.held = st.held, []
            # The previous stage is done, so these go straight through now.
            for kind, item in held:
                if kind == "rows":
                    await self._deliver_rows(s, item)
                else:
                    await self._deliver_block(s, item)
        # Formers may be created while flushing others (never across stages),
        # so loop until no buffered rows and no running calls remain.
        while True:
            for former in list(st.formers.values()):
                await former.close()
            if st.inflight:
                await asyncio.wait(set(st.inflight))
                if self._errors:
                    raise self._errors[0]
                continue
            if any(f.buf for f in st.formers.values()):
                continue
            break
        st.done.set()
        self.trace.event("stage_done", stage=s)

    def _prepare(self, rows: list[Row]):
        for r in rows:
            if not r.tokens:
                r.tokens = self._tokens(r.text)
        for spec in self.specs:
            if spec.kind == JOIN:
                for r in spec.right or []:
                    if not r.tokens:
                        r.tokens = self._tokens(r.text)
        if self.cfg.ordering in ("survival", "survival_proposal"):
            first = self.specs[0]
            if first.kind == FILTER:
                assign_survival(rows, first.instruction)
            # Pairs entering a filter after a join: P from BM25 over the right table.
            for i, spec in enumerate(self.specs[1:], 1):
                if spec.kind == FILTER and self.specs[i - 1].kind == JOIN:
                    right = self.specs[i - 1].right or []
                    probs = survival_probabilities([r.text for r in right], spec.instruction)
                    self._pair_p[i] = {r.rid: p for r, p in zip(right, probs)}

    async def run(self, rows: list[Row]) -> list[Row]:
        self._prepare(rows)
        self.trace.event("start", rows=len(rows))
        await self._deliver_rows(0, rows)
        for s in range(len(self.stages)):
            await self._close_stage(s)
        if self._errors:
            raise self._errors[0]
        self.trace.event("end", outputs=len(self.outputs))
        return self.outputs

    def result(self) -> dict:
        return {
            "outputs": [
                {"rid": r.rid, "parent": r.parent, "right_id": r.right_id,
                 "outputs": r.outputs}
                for r in self.outputs
            ],
            "answers": self.answers,
            "evaluated_pairs": {k: sorted(map(list, v)) for k, v in self.evaluated_pairs.items()},
            "trace": self.trace.to_json(),
            "peak_reserved_tokens": self.gate.peak_reserved_tokens,
        }
