"""Tests for block_size "auto" (vllm/kalypso/controller/autobatch.py).

Token counts come from a stub (one token per whitespace word), so the tests
check the decision rules and the cost formulas, not the tokenizer. The last
test runs resolved ops through the scheduler with the stub model of
test_block_pipeline.py. No server.

Run (unittest, not pytest; see test_block_filter.py):

    python tests/kalypso/test_autobatch.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_block_filter as base  # noqa: E402  (loads Kalypso from this repo)
import test_block_pipeline as pipe  # noqa: E402

from vllm.kalypso.context import ExecutionState, SemanticInput, SemContext  # noqa: E402
from vllm.kalypso.controller import autobatch  # noqa: E402
from vllm.kalypso.controller.plan import SemanticPlan  # noqa: E402
from vllm.kalypso.sem_ops import ops  # noqa: E402


def words(text):
    return len(str(text).split())


def ctx(n_words):
    return SemContext(input=SemanticInput(data=" ".join(["w"] * n_words)), state=ExecutionState())


def rows(n, n_words):
    return [ctx(n_words) for _ in range(n)]


def resolve(logical_ops, left, right=(), cap=14745):
    return autobatch.resolve(logical_ops, left, words, cap, system_tokens=30,
                             right_rows=lambda path: list(right))


LONG_INSTRUCTION = " ".join(["x"] * 220)


class CostFormulas(unittest.TestCase):
    def test_cached_instruction_block_never_saves_prefill(self):
        # Report Sec. 4.3: with the instruction cached, the block's extra prefill
        # is R [p1 I / k + p2 (I^2 / k + (k - 1) s^2)] > 0 for every k.
        for instruction, row, k in [(220, 424, 8), (20, 30, 4), (1000, 10, 16)]:
            per_row = autobatch.predict_per_row(64, instruction, row, reply=0)
            block = autobatch.predict_block(64, instruction - autobatch.FORMAT_TOKENS, row, k, reply=0)
            self.assertGreater(block, per_row, (instruction, row, k))

    def test_medec_numbers_match_the_report(self):
        # Report Sec. 4.3, instruction cached for per row and blocks alike:
        # block - per row = R p2 (k - 1) s^2. I = 220, s = 424, R = 64,
        # k = 8: 8.5 s more prefill for the block.
        p1, p2 = autobatch.P1, autobatch.P2
        I, s, R, k = 220, 424, 64, 8
        per_row = R * (p1 * s + p2 * ((I + s) ** 2 - I ** 2))
        block = (R / k) * (p1 * k * s + p2 * ((I + k * s) ** 2 - I ** 2))
        self.assertAlmostEqual(block - per_row, R * p2 * (k - 1) * s ** 2, places=9)
        self.assertAlmostEqual(block - per_row, 8.5, delta=0.05)
        # Row-first layout: blocks save prefill iff k < 1 + (p1 I + p2 I^2) / (p2 s^2).
        self.assertAlmostEqual(1 + (p1 * I + p2 * I ** 2) / (p2 * s ** 2), 11.5, delta=0.05)

    def test_cached_prefix_still_costs_attention(self):
        self.assertGreater(autobatch.prefill_seconds(3000, 2900),
                           autobatch.prefill_seconds(100, 0))


class Decisions(unittest.TestCase):
    def setUp(self):
        base.init_kv(1_000_000)   # parse_ops builds a PlanExecutor

    def test_untouched_without_auto(self):
        logical = [pipe.filter_op(4), pipe.map_op()]
        out, decisions = resolve(logical, rows(8, 50))
        self.assertEqual(out, logical)
        self.assertEqual(decisions, [])

    def test_filter_and_map_alone_go_per_row_with_the_cached_layout(self):
        logical = [{"op": "sem_filter", "args": {"prompt": LONG_INSTRUCTION, "block_size": "auto"}},
                   {"op": "sem_map", "args": {"prompt": LONG_INSTRUCTION, "block_size": "auto"}}]
        out, decisions = resolve(logical, rows(64, 424))
        self.assertNotIn("block_size", out[0]["args"])
        self.assertEqual(out[0]["args"]["layout"], "condition_first")
        self.assertTrue(out[0]["args"]["strict_parse"])
        self.assertNotIn("block_size", out[1]["args"])
        self.assertEqual(out[1]["args"]["layout"], "condition_first")
        self.assertEqual([d["reason"] for d in decisions], ["cost_model", "cost_model"])
        self.assertEqual(set(decisions[0]["predicted_s"]), {"1", "4", "8", "16"})

    def test_filter_join_map(self):
        logical = [{"op": "sem_filter", "args": {"prompt": "valid?", "block_size": "auto"}},
                   {"op": "join", "args": {"instruction": "entails?", "right_table": "h",
                                           "block_size": "auto"}},
                   {"op": "sem_map", "args": {"prompt": "explain", "block_size": "auto"}}]
        out, decisions = resolve(logical, rows(10, 2400), right=rows(17, 37))
        self.assertNotIn("block_size", out[0]["args"])
        self.assertNotIn("layout", out[0]["args"])          # row first: cached for the join
        self.assertEqual(out[1]["args"]["block_size"], 10)  # AUTO_JOIN_J
        self.assertEqual(out[2]["args"]["block_size"], 10)  # continues the join's blocks
        self.assertEqual([d["reason"] for d in decisions],
                         ["per_row_before_join", "join_1xj", "continue_block"])

    def test_join_j_capped_by_right_table_and_token_cap(self):
        join = {"op": "join", "args": {"instruction": "entails?", "right_table": "h",
                                       "block_size": "auto"}}
        out, _ = resolve([join], rows(3, 100), right=rows(4, 37))
        self.assertEqual(out[0]["args"]["block_size"], 4)
        # 14,000-word left rows leave room for only a few 300-word right rows.
        out, decisions = resolve([join], rows(3, 14000), right=rows(17, 300))
        self.assertLessEqual(out[0]["args"]["block_size"], 2)
        out, decisions = resolve([join], rows(3, 14500), right=rows(17, 300))
        self.assertNotIn("block_size", out[0]["args"])
        self.assertEqual(decisions[0]["reason"], "join_per_pair")

    def test_auto_max_k_and_explicit_join_j(self):
        logical = [{"op": "join", "args": {"instruction": "e", "right_table": "h",
                                           "block_size": "auto", "auto_join_j": 5}}]
        out, _ = resolve(logical, rows(3, 100), right=rows(17, 37))
        self.assertEqual(out[0]["args"]["block_size"], 5)
        logical = [{"op": "sem_filter", "args": {"prompt": "q", "block_size": "auto",
                                                 "auto_max_k": 1}}]
        _, decisions = resolve(logical, rows(64, 5))
        self.assertEqual(set(decisions[0]["predicted_s"]), {"1"})

    def test_unsupported_op(self):
        with self.assertRaises(ValueError):
            resolve([{"op": "sem_classify", "args": {"classes": ["a"], "block_size": "auto"}}],
                    rows(2, 5))

    def test_resolved_ops_parse_into_the_expected_operators(self):
        logical = [{"op": "sem_filter", "args": {"prompt": "valid?", "block_size": "auto"}},
                   {"op": "join", "args": {"instruction": "entails?", "right_table": "h",
                                           "block_size": "auto"}},
                   {"op": "sem_map", "args": {"prompt": "explain", "block_size": "auto"}}]
        out, _ = resolve(logical, rows(10, 2400), right=rows(17, 37))
        out[1]["args"].pop("right_table", None)
        physical = SemanticPlan(executor=None).parse_ops(out)
        kinds = [type(op).__name__ for op in physical]
        self.assertEqual(kinds[0], "SemFilter")
        self.assertIn("BlockSemJoin", kinds)
        self.assertEqual(kinds[-1], "BlockSemMap")


class EndToEnd(unittest.TestCase):
    def setUp(self):
        base.init_kv(1_000_000)

    def test_auto_filter_map_runs_per_row(self):
        stub = pipe.M2Stub()
        left = pipe.make_rows(8, {1, 4}, stub)
        logical = [{"op": "sem_filter", "args": {"prompt": base.CONDITION, "block_size": "auto"}},
                   {"op": "sem_map", "args": {"prompt": "map instruction", "block_size": "auto"}}]
        resolved, decisions = autobatch.resolve(logical, left, words, 14745, system_tokens=30)
        pipe.run(resolved, left)
        self.assertTrue(all(d["k"] == 1 for d in decisions))
        # Per row, condition first: one filter call per row, no block calls,
        # the condition before the row (the stub can't judge this layout's
        # answers, so the test checks the requests, as in
        # test_block_pipeline.BaselineOptionTests).
        filters = stub.of("row_filter")
        self.assertEqual(len(filters), 8)
        self.assertEqual(stub.of("block_filter") + stub.of("block_map"), [])
        self.assertIn(base.CONDITION, filters[0]["prompt"][1]["content"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
