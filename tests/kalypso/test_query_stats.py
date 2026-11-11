"""Unit tests for the per-query measurements (step 0 of
BLOCK_OPERATORS.md, §9: execution/query_stats.py).

No model or server. The executor under test is the real
`VLLMExecutor.execute` (where every call is measured), with only its
`chatcomplete` replaced by the stub from test_block_filter.py, so the tests
exercise the code path the server uses. Token counts are made up by the stub:
prompt = words in the prompt, cached = half of them, output = words in the
reply.

Run (unittest, not pytest; see test_block_filter.py):

    python tests/kalypso/test_query_stats.py
"""
import asyncio
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_block_filter as base  # noqa: E402  (loads Kalypso from this repo)

from vllm.kalypso.controller import plan as plan_module  # noqa: E402
from vllm.kalypso.controller.plan import SemanticPlan  # noqa: E402
from vllm.kalypso.execution import query_stats  # noqa: E402
from vllm.kalypso.execution.executor import CompletionResult  # noqa: E402
from vllm.kalypso.execution.vllm_executor import VLLMExecutor  # noqa: E402
from vllm.kalypso.query import Query  # noqa: E402


class MeteredExecutor(VLLMExecutor):
    """VLLMExecutor whose model call is the stub's, with token counts added.

    `delay(call)` gives a call's duration in seconds, so a test can control
    when operators are active.
    """

    def __init__(self, cached=True, delay=None, block_reply=None):
        super().__init__(model="stub-model")
        self.stub = base.StubExecutor(block_reply=block_reply)
        self.cached = cached
        self.delay = delay

    async def chatcomplete(self, raw_request, prompt, max_tokens, pin=False, priority=0,
                           structured_outputs=None, sampling_overrides=None):
        # The stub appends this call's record before its first await, so its
        # index is the current length. (Reading calls[-1] after the await
        # would see whichever concurrent call appended last.)
        index = len(self.stub.calls)
        result = await self.stub.execute(raw_request, prompt, max_tokens, pin, priority,
                                         structured_outputs, sampling_overrides)
        call = self.stub.calls[index]
        if self.delay is not None:
            await asyncio.sleep(self.delay(call))
        prompt_tokens = sum(len(str(m["content"]).split()) for m in prompt)
        return CompletionResult(
            text=result.text,
            request_id=result.request_id,
            finish_reason=result.finish_reason,
            prompt_tokens=prompt_tokens,
            cached_tokens=prompt_tokens // 2 if self.cached else None,
            completion_tokens=len(result.text.split()),
        )


def execute_query(executor, logical_ops, n_rows=16, errors=range(0, 16, 2)):
    """Run SemanticPlan.execute end to end on stub rows. Returns
    (output ctxs, the stats the plan handed to the request)."""
    rows = base.make_rows(n_rows, set(errors), executor)
    raw_request = SimpleNamespace(state=SimpleNamespace())
    for row in rows:
        row.state.raw_request = raw_request
    plan = SemanticPlan(executor)
    original = plan_module.data._data_source
    plan_module.data._data_source = lambda raw, path, ex: iter(rows)
    try:
        out = asyncio.run(plan.execute(raw_request, Query(logical_ops, "stub")))
    finally:
        plan_module.data._data_source = original
    return out, raw_request.state.kalypso_stats


class QueryStatsUnitTests(unittest.TestCase):

    def result(self, prompt=10, cached=4, output=3, finish="stop"):
        return CompletionResult("x", "r", finish, prompt_tokens=prompt,
                                cached_tokens=cached, completion_tokens=output)

    def test_totals_and_computed_tokens(self):
        stats = query_stats.QueryStats()
        t0 = stats.started
        stats.record_call("0:SemFilter", t0 + 1.0, t0 + 2.0, self.result())
        stats.record_call("0:SemFilter", t0 + 0.5, t0 + 3.0, self.result(finish="length"))
        op = stats.to_dict()["ops"]["0:SemFilter"]
        self.assertEqual(op["requests"], 2)
        self.assertEqual(op["prompt_tokens"], 20)
        self.assertEqual(op["cached_tokens"], 8)
        self.assertEqual(op["computed_tokens"], 12)
        self.assertEqual(op["completion_tokens"], 6)
        self.assertEqual(op["truncated"], 1)
        self.assertAlmostEqual(op["llm_seconds"], 3.5)
        self.assertAlmostEqual(op["first_start"], 0.5)
        self.assertAlmostEqual(op["last_end"], 3.0)

    def test_missing_cached_tokens_are_unknown_not_zero(self):
        # Without --enable-prompt-tokens-details vLLM doesn't report cached
        # tokens; "computed" must then be unknown, not equal to the prompt.
        stats = query_stats.QueryStats()
        stats.record_call("1:SemMap", stats.started, stats.started, self.result(cached=None))
        op = stats.to_dict()["ops"]["1:SemMap"]
        self.assertIsNone(op["cached_tokens"])
        self.assertIsNone(op["computed_tokens"])
        self.assertEqual(op["prompt_tokens"], 10)

    def test_no_per_call_trace_by_default(self):
        stats = query_stats.QueryStats(trace=False)
        stats.record_call("0:SemFilter", stats.started, stats.started + 1, self.result())
        self.assertNotIn("calls", stats.to_dict())

    def test_per_call_trace_keeps_every_call(self):
        stats = query_stats.QueryStats(trace=True)
        t0 = stats.started
        stats.record_call("0:SemFilter", t0 + 1.0, t0 + 2.0, self.result())
        stats.record_call("1:SemMap", t0 + 1.5, t0 + 4.0, self.result(cached=None, finish="length"))
        calls = stats.to_dict()["calls"]
        self.assertEqual([c["op"] for c in calls], ["0:SemFilter", "1:SemMap"])
        self.assertAlmostEqual(calls[1]["start"], 1.5)
        self.assertAlmostEqual(calls[1]["end"], 4.0)
        self.assertIsNone(calls[1]["cached_tokens"])
        self.assertEqual(calls[1]["finish_reason"], "length")
        # The trace and the per-operator totals describe the same calls.
        self.assertEqual(len(calls), stats.to_dict()["total"]["requests"])

    def test_trace_follows_the_environment_variable(self):
        old = os.environ.get(query_stats.TRACE_ENV)
        try:
            os.environ[query_stats.TRACE_ENV] = "1"
            self.assertIsNotNone(query_stats.QueryStats().calls)
            os.environ[query_stats.TRACE_ENV] = "0"
            self.assertIsNone(query_stats.QueryStats().calls)
        finally:
            if old is None:
                os.environ.pop(query_stats.TRACE_ENV, None)
            else:
                os.environ[query_stats.TRACE_ENV] = old

    def test_calls_outside_a_query_are_not_recorded(self):
        executor = MeteredExecutor()
        self.assertIsNone(query_stats.current_query())
        asyncio.run(executor.execute(None, [{"role": "user", "content": "hi"}], 4))

    def test_call_outside_a_stage_is_unlabeled(self):
        async def run():
            stats, token = query_stats.start_query()
            try:
                await MeteredExecutor().execute(None, [{"role": "user", "content": "hi"}], 4)
            finally:
                query_stats.end_query(token)
            return stats
        stats = asyncio.run(run())
        self.assertEqual(list(stats.ops), [query_stats.UNLABELED])


class QueryStatsEndToEndTests(unittest.TestCase):

    def setUp(self):
        base.init_kv(capacity_tokens=100_000)

    def test_per_row_query_counts_every_call_under_its_operator(self):
        executor = MeteredExecutor()
        out, stats = execute_query(executor, base.medec_like_query())
        ops_stats = stats["ops"]
        self.assertEqual(list(ops_stats), ["0:SemFilter", "1:SemMap", "2:SemMap"])
        self.assertEqual(ops_stats["0:SemFilter"]["requests"], 16)
        # 8 of 16 rows pass the filter and run both maps.
        self.assertEqual(len(out), 8)
        self.assertEqual(ops_stats["1:SemMap"]["requests"], 8)
        self.assertEqual(ops_stats["2:SemMap"]["requests"], 8)
        self.assertEqual(stats["total"]["requests"], len(executor.stub.calls))
        self.assertEqual(stats["counters"], {})

    def test_block_query_labels_block_calls_and_keeps_the_m1_counters(self):
        executor = MeteredExecutor()
        out, stats = execute_query(executor, base.medec_like_query(block_size=4))
        ops_stats = stats["ops"]
        self.assertEqual(ops_stats["0:BlockSemFilter"]["requests"], 4)
        self.assertEqual(ops_stats["1:SemMap"]["requests"], 8)
        self.assertEqual(stats["counters"]["BlockSemFilter"]["requests"], 4)
        total = stats["total"]
        self.assertEqual(total["prompt_tokens"],
                         sum(op["prompt_tokens"] for op in ops_stats.values()))
        self.assertEqual(total["computed_tokens"],
                         total["prompt_tokens"] - total["cached_tokens"])

    def test_activity_windows_show_the_map_starting_before_the_filter_ends(self):
        # Block calls take 0.05 s more for each later block, so the first
        # block's survivors start map 1 while later blocks are still running:
        # the overlap the report uses as evidence of pipelining.
        def delay(call):
            if call["kind"] != "block":
                return 0.01
            first_row = int(call["rows"][0].split("-")[1])
            return 0.05 * (first_row // 4 + 1)
        _, stats = execute_query(MeteredExecutor(delay=delay),
                                 base.medec_like_query(block_size=4))
        filter_op, map_op = stats["ops"]["0:BlockSemFilter"], stats["ops"]["1:SemMap"]
        self.assertLess(map_op["first_start"], filter_op["last_end"])
        self.assertLessEqual(filter_op["first_start"], map_op["first_start"])

    def test_concurrent_queries_keep_separate_stats(self):
        # Two queries in one event loop, as two HTTP requests would run. The
        # M1 class counters would mix them; the per-query stats must not.
        async def both():
            first, second = MeteredExecutor(), MeteredExecutor()

            async def one(executor, n_rows):
                rows = base.make_rows(n_rows, set(range(n_rows)), executor)
                raw_request = SimpleNamespace(state=SimpleNamespace())
                plan = SemanticPlan(executor)
                stages = plan.build(rows, plan.parse_ops(base.medec_like_query(maps=1)))
                stats, token = query_stats.start_query()
                try:
                    await plan.plan_executor.execute(rows, stages)
                finally:
                    query_stats.end_query(token)
                return stats.to_dict()

            return await asyncio.gather(one(first, 4), one(second, 12))
        small, large = asyncio.run(both())
        self.assertEqual(small["ops"]["0:SemFilter"]["requests"], 4)
        self.assertEqual(large["ops"]["0:SemFilter"]["requests"], 12)
        self.assertEqual(small["total"]["requests"], 8)
        self.assertEqual(large["total"]["requests"], 24)


if __name__ == "__main__":
    unittest.main(verbosity=2)
