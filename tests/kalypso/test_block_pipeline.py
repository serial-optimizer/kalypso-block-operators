"""End-to-end scheduler tests for M2 blocks (steps 3-5 of
BLOCK_OPERATORS.md): fixed blocks across operators,
re-forming, the strategy policies, recovery inside a span, the block join,
the token cap, and the planner's stage minimum.

The stub model answers from the row text: a note is "ERROR" or "clean" (the
filter passes ERROR notes), and every map answer is "3". It understands the
M2 formats (first turn with numbered rows, continuation turns naming the
live rows, the 1 x j join turn) and Kalypso's per-row prompts. No server.

Run (unittest, not pytest; see test_block_filter.py):

    python tests/kalypso/test_block_pipeline.py
"""
import asyncio
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_block_filter as base  # noqa: E402  (loads Kalypso from this repo)

from vllm.kalypso.context import ExecutionState, SemanticInput, SemContext  # noqa: E402
from vllm.kalypso.controller.map_estimator import MapRatioEstimator  # noqa: E402
from vllm.kalypso.controller.plan import SemanticPlan  # noqa: E402
from vllm.kalypso.controller import strategy  # noqa: E402
from vllm.kalypso.controller.stage import BlockTask, Task  # noqa: E402
from vllm.kalypso.execution import query_stats  # noqa: E402
from vllm.kalypso.execution.executor import CompletionResult  # noqa: E402
from vllm.kalypso.sem_ops import ops  # noqa: E402

ROW_RE = re.compile(r"\[(?:Row|Candidate) (\d+)\]\n(.*?)(?=\n\n\[|\n\nANSWER:)", re.S)
LIVE_RE = re.compile(r"for (?:rows|candidates) ([\d, and]+) above only")


class M2Stub:
    """Answers M2 block prompts and Kalypso per-row prompts from row text.

    `drop_map_rows`: note names whose map answer is left out of a block map
    reply (to make them unanswered); `fail_recovery`: also leave them out
    when asked alone.
    """

    def __init__(self, drop_map_rows=(), fail_recovery=False):
        self.calls = []
        self.drop_map_rows = set(drop_map_rows)
        self.fail_recovery = fail_recovery

    @staticmethod
    def block_rows(prompt):
        """{position: text} of the block's numbered rows (first turn)."""
        for message in prompt:
            if message["role"] == "user" and ("ROWS:" in message["content"]
                                               or "CANDIDATES:" in message["content"]):
                return {int(n): text for n, text in ROW_RE.findall(message["content"])}
        return None

    async def execute(self, raw_request, prompt, max_tokens, pin=False, priority=0,
                      structured_outputs=None, sampling_overrides=None):
        last = prompt[-1]["content"]
        rows = self.block_rows(prompt)
        call = dict(prompt=prompt, max_tokens=max_tokens)
        if rows is None:
            # Kalypso's per-row prompts.
            history = " ".join(str(m["content"]) for m in prompt[:-1])
            if "Map Instruction:" in last:
                call["kind"], text = "row_map", "3"
            else:
                call["kind"] = "row_filter"
                text = "TRUE" if "ERROR" in history else "FALSE"
        else:
            live = LIVE_RE.search(last)
            positions = ([int(n) for n in re.findall(r"\d+", live.group(1))]
                         if live else sorted(rows))
            is_map = "Map Instruction:" in last
            call.update(kind=("block_map" if is_map else "block_filter"),
                        continued=live is not None, positions=positions,
                        rows=[re.search(r"note-\d+", rows[p]).group() if "note-" in rows[p]
                              else rows[p] for p in positions])
            if is_map:
                lines = []
                for p in positions:
                    name = re.search(r"note-\d+", rows[p])
                    name = name.group() if name else ""
                    single = len(positions) == 1
                    if name in self.drop_map_rows and (not single or self.fail_recovery):
                        continue
                    lines.append(f"Row {p}: 3")
                text = "\n".join(lines + ["DONE"])
            else:
                passing = [p for p in positions
                           if "ERROR" in rows[p] or "MATCH" in rows[p]]
                text = (", ".join(map(str, passing)) or "NONE") + "\nDONE"
        self.calls.append(call)
        await asyncio.sleep(0)
        return CompletionResult(text=text, request_id=f"r{len(self.calls)}",
                                finish_reason="stop")

    async def unpin(self, raw_request, request_id):
        pass

    def of(self, kind):
        return [c for c in self.calls if c["kind"] == kind]


def make_rows(n, errors, executor):
    return base.make_rows(n, set(errors), executor)


def run(logical_ops, rows):
    plan = SemanticPlan(executor=None)
    stages = plan.build(rows, plan.parse_ops(logical_ops))
    MapRatioEstimator.instance().reset()

    async def go():
        stats, token = query_stats.start_query()
        try:
            out, stage_stat = await plan.plan_executor.execute(rows, stages)
        finally:
            query_stats.end_query(token)
        return out, stage_stat, stats.to_dict()
    return asyncio.run(go())


def filter_op(k=None, **extra):
    args = {"prompt": base.CONDITION}
    if k is not None:
        args["block_size"] = k
    args.update(extra)
    return {"op": "sem_filter", "args": args}


def map_op(k=None, **extra):
    args = {"prompt": "map instruction"}
    if k is not None:
        args["block_size"] = k
    args.update(extra)
    return {"op": "sem_map", "args": args}


ERRORS = set(range(0, 16, 2))   # 8 of 16 notes pass the filter


class FixedBlockTests(unittest.TestCase):

    def setUp(self):
        base.init_kv(capacity_tokens=1_000_000)

    def test_fixed_block_continues_into_the_map(self):
        stub = M2Stub()
        out, stage_stat, stats = run([filter_op(4, reform="never"), map_op(4)],
                                     make_rows(16, ERRORS, stub))
        filters, maps = stub.of("block_filter"), stub.of("block_map")
        self.assertEqual(len(filters), 4)
        self.assertEqual(len(maps), 4)           # one continuation per block
        self.assertTrue(all(m["continued"] for m in maps))
        # Every map call's prompt starts with one filter call's whole prompt:
        # the prefix the cache serves (§3).
        for m in maps:
            self.assertTrue(any(m["prompt"][: len(f["prompt"])] == f["prompt"]
                                for f in filters))
        # The map was asked only about the live rows (2 of 4 per block).
        self.assertEqual([len(m["positions"]) for m in maps], [2, 2, 2, 2])
        self.assertEqual(sorted(c.state.idx for c in out), sorted(ERRORS))
        for ctx in out:
            self.assertEqual([list(o.values())[0] for o in ctx.output], ["true", "3"])
        # Each row is a stage input once (no double count for survivors).
        # stage_stat is one dict per pipeline segment, keyed by stage id.
        self.assertEqual(stage_stat[0][1]["input"], 16)
        # (Request counts per operator are recorded by VLLMExecutor, which the
        # stub replaces; the operators' own counters are checked instead.)
        self.assertEqual(stats["counters"]["0:BlockSemFilter"]["calls"], 4)
        self.assertEqual(stats["counters"]["1:BlockSemMap"]["calls"], 4)

    def test_always_reform_repacks_survivors_into_full_blocks(self):
        stub = M2Stub()
        out, _, _ = run([filter_op(4, reform="always"), map_op(4)],
                        make_rows(16, ERRORS, stub))
        maps = stub.of("block_map")
        self.assertFalse(any(m["continued"] for m in maps))
        self.assertEqual(sum(len(m["positions"]) for m in maps), 8)
        self.assertLess(len(maps), 4)            # fewer, fuller blocks
        self.assertEqual(len(out), 8)

    def test_threshold_keeps_full_blocks_and_splits_thin_ones(self):
        # Rows 0-3 all pass (occupancy 1.0: kept); the other blocks keep
        # half (0.5 < 0.75: split and re-formed).
        errors = {0, 1, 2, 3} | {4, 6, 8, 10, 12, 14}
        stub = M2Stub()
        out, _, _ = run([filter_op(4, reform=0.75), map_op(4)],
                        make_rows(16, errors, stub))
        maps = stub.of("block_map")
        continued = [m for m in maps if m["continued"]]
        self.assertEqual(len(continued), 1)
        self.assertEqual(continued[0]["rows"], ["note-0", "note-1", "note-2", "note-3"])
        self.assertEqual(sum(len(m["positions"]) for m in maps), 10)
        self.assertEqual(len(out), 10)

    def test_block_with_no_survivors_ends_at_the_filter(self):
        stub = M2Stub()
        out, _, _ = run([filter_op(4, reform="never"), map_op(4)],
                        make_rows(8, set(), stub))
        self.assertEqual(out, [])
        self.assertEqual(stub.of("block_map"), [])

    def test_block_then_per_row_map_splits_at_the_per_row_operator(self):
        stub = M2Stub()
        out, _, _ = run([filter_op(4), map_op(), map_op()], make_rows(16, ERRORS, stub))
        self.assertEqual(len(stub.of("block_filter")), 4)
        self.assertEqual(len(stub.of("row_map")), 16)
        self.assertEqual(len(out), 8)

    def test_per_row_query_is_unchanged(self):
        stub = M2Stub()
        out, _, _ = run([filter_op(), map_op()], make_rows(8, {0, 1}, stub))
        self.assertEqual([c["kind"] for c in stub.calls].count("row_filter"), 8)
        self.assertEqual(len(stub.of("row_map")), 2)
        self.assertEqual(len(out), 2)


class RecoveryAndCapTests(unittest.TestCase):

    def setUp(self):
        base.init_kv(capacity_tokens=1_000_000)

    def test_unanswered_row_in_a_continued_map_is_recovered_alone(self):
        stub = M2Stub(drop_map_rows={"note-2"})
        out, _, stats = run([filter_op(4, reform="never"), map_op(4)],
                            make_rows(4, {0, 2}, stub))
        maps = stub.of("block_map")
        self.assertEqual([m["positions"] for m in maps], [[1, 3], [1]])
        self.assertEqual(maps[1]["rows"], ["note-2"])     # re-asked alone
        self.assertEqual(sorted(c.state.idx for c in out), [0, 2])
        self.assertEqual(stats["counters"]["1:BlockSemMap"]["recovery_calls"], 1)

    def test_row_unanswered_twice_is_dropped_and_counted(self):
        stub = M2Stub(drop_map_rows={"note-2"}, fail_recovery=True)
        out, _, stats = run([filter_op(4, reform="never"), map_op(4)],
                            make_rows(4, {0, 2}, stub))
        self.assertEqual([c.state.idx for c in out], [0])
        self.assertEqual(stats["counters"]["1:BlockSemMap"]["dropped_unanswered"], 1)

    def test_token_cap_cuts_blocks(self):
        stub = M2Stub()
        run([filter_op(8, max_block_tokens=150)], make_rows(8, ERRORS, stub))
        sizes = [len(c["positions"]) for c in stub.of("block_filter")]
        self.assertEqual(sum(sizes), 8)
        self.assertGreater(len(sizes), 1)
        self.assertLess(max(sizes), 8)

    def test_planner_minimum_covers_a_whole_block(self):
        stub = M2Stub()
        rows = make_rows(16, ERRORS, stub)
        plan = SemanticPlan(executor=None)
        stage = plan.build(rows, plan.parse_ops([filter_op(8), map_op(8)]))[0][0]
        one_row = stage.estimate_budget(Task(ctx=rows[0], stage_index=0))
        block_budgets = stage.sample_block_budgets(rows)
        self.assertEqual(len(block_budgets), 1)
        # A block of 8 needs clearly more than one row's budget. (Not 8x: with
        # the stub tokenizer the shared template is a large part of a prompt.)
        self.assertGreater(block_budgets[0], 2 * one_row)

    def test_block_size_with_a_cascade_is_refused(self):
        plan = SemanticPlan(executor=None)
        with self.assertRaises(ValueError):
            plan.parse_ops([filter_op(4, cascade=True)])


class BlockJoinTests(unittest.TestCase):

    def setUp(self):
        base.init_kv(capacity_tokens=1_000_000)

    def test_one_block_per_left_row_then_a_continued_map(self):
        stub = M2Stub()
        left = make_rows(3, {0, 1, 2}, stub)         # every left row passes
        right = [SemContext(input=SemanticInput(data=f"hyp-{j} {'MATCH' if j % 2 else 'no'}"),
                            state=ExecutionState()) for j in range(4)]
        plan = SemanticPlan(executor=None)
        physical = plan.parse_ops([
            filter_op(),
            {"op": "join", "args": {"instruction": "entails", "block_size": 4,
                                    "reform": "never"}},
            map_op(4),
        ])
        # The join's right table comes from a file in real queries; set it here.
        physical[1].right_table = right
        stages = plan.build(left, physical)
        MapRatioEstimator.instance().reset()

        async def go():
            stats, token = query_stats.start_query()
            try:
                out, _ = await plan.plan_executor.execute(left, stages)
            finally:
                query_stats.end_query(token)
            return out, stats.to_dict()
        out, stats = asyncio.run(go())

        joins = [c for c in stub.of("block_filter") if "CANDIDATES:" in c["prompt"][-1]["content"]]
        self.assertEqual(len(joins), 3)              # one call per left row
        self.assertTrue(all(len(c["positions"]) == 4 for c in joins))
        maps = stub.of("block_map")
        self.assertEqual(len(maps), 3)
        self.assertTrue(all(m["continued"] and m["positions"] == [2, 4] for m in maps))
        # 3 left rows x 2 matching hypotheses, each with its parent kept.
        self.assertEqual(len(out), 6)
        self.assertEqual(sorted(c.state.parent_idx for c in out), [0, 0, 1, 1, 2, 2])
        self.assertEqual(stats["counters"]["1:BlockSemJoin"]["calls"], 3)


class ChattyFilterStub(M2Stub):
    """Per-row filter replies that answer TRUE and then use the word "false"
    in the explanation: Kalypso's default parse drops them, the strict parse keeps them."""

    async def execute(self, raw_request, prompt, max_tokens, **kwargs):
        result = await super().execute(raw_request, prompt, max_tokens, **kwargs)
        if self.calls[-1]["kind"] == "row_filter" and result.text == "TRUE":
            result.text = "TRUE. The claim that the dose is fine is false."
        return result


class StrategyTests(unittest.TestCase):
    """controller/strategy.py, with the numbers of BLOCK_OPERATORS.md §4 / §4b."""

    def setUp(self):
        base.init_kv(capacity_tokens=1_000_000)

    @staticmethod
    def info(live=1, dead_tokens=15 * 475, reform_tokens=725, steps=20,
             blocked=False, reserved=16 * 475 + 2000):
        # MEDEC-sized: k = 16 rows of ~475 tokens; one survivor; re-forming
        # sends its row with the next operator's template (~725 tokens).
        return strategy.BlockInfo(k=16, live=live, dead_tokens=dead_tokens,
                                  reform_tokens=reform_tokens, reserved_tokens=reserved,
                                  output_steps_ahead=steps, admission_blocked=blocked)

    def test_cost_rule_keeps_short_answers_and_reforms_before_long_ones(self):
        rule = strategy.CostRulePolicy()
        # 15 dead rows (~7.1K tokens) cost ~14 ms per decode step; re-forming
        # costs prefill(725) ~ 0.77 s.
        self.assertEqual(rule.explain(self.info(steps=20))["reason"], "keep_cost")       # a filter
        self.assertEqual(rule.explain(self.info(steps=148))["reason"], "split_cost")     # a rewrite map
        self.assertTrue(rule.keep_block(self.info(live=16, dead_tokens=0, steps=10_000)))

    def test_dead_join_candidates_cost_little(self):
        # §4b finding 1: a join block's dead rows are short candidates, not
        # the shared contract: 4 dead hypotheses of ~35 tokens.
        rule = strategy.CostRulePolicy()
        self.assertTrue(rule.keep_block(self.info(live=6, dead_tokens=140,
                                                  reform_tokens=3500, steps=424)))

    def test_pressure_splits_only_a_mostly_dead_block_when_work_is_waiting(self):
        rule = strategy.CostRulePolicy()
        mostly_dead = dict(dead_tokens=6000, reserved=8000, steps=1)
        self.assertEqual(rule.explain(self.info(blocked=True, **mostly_dead))["reason"],
                         "split_pressure")
        # Nothing waiting: no pressure split (the cost rule decides).
        self.assertEqual(rule.explain(self.info(blocked=False, **mostly_dead))["reason"],
                         "keep_cost")
        # Work waiting but the block is mostly alive: releasing it frees little dead KV.
        self.assertEqual(rule.explain(self.info(blocked=True, dead_tokens=500, reserved=8000,
                                                steps=1))["reason"], "keep_cost")

    def test_static_policies(self):
        self.assertTrue(strategy.make_policy("never").keep_block(self.info(steps=10**6)))
        self.assertFalse(strategy.make_policy("always").keep_block(self.info(live=16)))
        half = strategy.make_policy(0.5)
        self.assertTrue(half.keep_block(self.info(live=8)))
        self.assertFalse(half.keep_block(self.info(live=7)))
        self.assertEqual(strategy.decide(half, self.info(live=7))["reason"], "split_theta=0.5")
        self.assertIsInstance(strategy.make_policy(None), strategy.CostRulePolicy)
        with self.assertRaises(ValueError):
            strategy.make_policy("sometimes")

    def test_own_tokens_survive_the_estimate_cache(self):
        # admission_unit builds a new BlockTask each scheduler loop; a cached
        # estimate must still give it the per-row tokens, or the cost rule
        # would see no dead tokens.
        stub = M2Stub()
        rows = make_rows(4, ERRORS, stub)
        plan = SemanticPlan(executor=None)
        stage = plan.build(rows, plan.parse_ops([filter_op(4), map_op(4)]))[0][0]
        tasks = [Task(ctx=ctx, stage_index=0) for ctx in rows]
        first = BlockTask(rows=tasks, positions=[1, 2, 3, 4], stage_index=0, op_index=0)
        again = BlockTask(rows=list(tasks), positions=[1, 2, 3, 4], stage_index=0, op_index=0)
        self.assertEqual(stage.block_tokens(first), stage.block_tokens(again))
        self.assertEqual(sorted(again.own_tokens), [1, 2, 3, 4])
        self.assertEqual(again.own_tokens, first.own_tokens)
        self.assertTrue(all(tokens > 0 for tokens in again.own_tokens.values()))

    def test_the_policy_decides_and_every_decision_is_logged(self):
        # The same thin block (1 survivor of 4) kept or split depending on the
        # rule's constants: the plumbing from Stage.run_block to the policy.
        for step_cost, continued, reason in ((1.0, False, "split_cost"),
                                             (1e-12, True, "keep_cost")):
            stub = M2Stub()
            rule = strategy.CostRulePolicy(step_seconds_per_kv_token=step_cost)
            _, _, stats = run([filter_op(4, reform=rule), map_op(4)],
                              make_rows(4, {3}, stub))
            maps = stub.of("block_map")
            self.assertEqual([m["continued"] for m in maps], [continued])
            self.assertEqual(stats["counters"]["0:BlockSemFilter"]["decisions"], {reason: 1})
            entry = [e for e in stats["counters"]["block_decisions"]
                     if e["op"] == "0:BlockSemFilter"][0]
            self.assertEqual((entry["k"], entry["live"], entry["reason"]), (4, 1, reason))
            for key in ("dead_tokens", "reform_tokens", "keep_cost_s", "reform_cost_s"):
                self.assertIn(key, entry)
            self.assertEqual(stats["counters"]["1:BlockSemMap"]["decisions"],
                             {"end_of_span": 1})


class ParentLayoutTests(unittest.TestCase):
    """Design note §4b, finding 4: blocks of join children send their shared
    parent once, and re-formed blocks after a join stay within one parent."""

    def setUp(self):
        base.init_kv(capacity_tokens=1_000_000)

    def join_query(self, stub, reform):
        left = make_rows(3, {0, 1, 2}, stub)
        right = [SemContext(input=SemanticInput(data=f"hyp-{j} {'MATCH' if j % 2 else 'no'}"),
                            state=ExecutionState()) for j in range(4)]
        plan = SemanticPlan(executor=None)
        physical = plan.parse_ops([
            {"op": "join", "args": {"instruction": "entails", "block_size": 4,
                                    "reform": reform}},
            map_op(4),
        ])
        physical[0].right_table = right
        stages = plan.build(left, physical)
        MapRatioEstimator.instance().reset()

        async def go():
            stats, token = query_stats.start_query()
            try:
                out, _ = await plan.plan_executor.execute(left, stages)
            finally:
                query_stats.end_query(token)
            return out, stats.to_dict()
        return asyncio.run(go())

    def test_reformed_map_after_a_join_stays_within_one_parent_and_sends_it_once(self):
        stub = M2Stub()
        out, stats = self.join_query(stub, reform="always")
        maps = stub.of("block_map")
        self.assertEqual(len(maps), 3)                       # one per left row
        for m in maps:
            self.assertFalse(m["continued"])
            notes = {re.search(r"note-\d+", msg["content"]).group()
                     for msg in m["prompt"] if "note-" in str(msg["content"])}
            self.assertEqual(len(notes), 1)                  # one parent per block
            # The parent appears once, before the block's turn, not in the rows.
            last = m["prompt"][-1]["content"]
            self.assertNotIn("note-", last)
            self.assertIn("hyp-", last)
        self.assertEqual(len(out), 6)

    def test_reformed_map_starts_with_the_join_calls_prefix(self):
        stub = M2Stub()
        self.join_query(stub, reform="always")
        joins = [c for c in stub.of("block_filter") if "CANDIDATES:" in c["prompt"][-1]["content"]]
        for m in stub.of("block_map"):
            self.assertTrue(any(m["prompt"][:-1] == j["prompt"][:-1] for j in joins))

    def test_ordinary_rows_keep_the_flat_layout(self):
        # No join: the block's first call is system prompt + one turn, as before.
        stub = M2Stub()
        run([filter_op(4, reform="always"), map_op(4)], make_rows(4, {0, 1}, stub))
        for call in stub.of("block_filter") + stub.of("block_map"):
            self.assertEqual([msg["role"] for msg in call["prompt"]], ["system", "user"])


class ChattyFilterStub(M2Stub):
    """Per-row filter replies that answer TRUE and then use the word "false"
    in the explanation: Kalypso's default parse drops them, the strict parse keeps them."""

    async def execute(self, raw_request, prompt, max_tokens, **kwargs):
        result = await super().execute(raw_request, prompt, max_tokens, **kwargs)
        if self.calls[-1]["kind"] == "row_filter" and result.text == "TRUE":
            result.text = "TRUE. The claim that the dose is fine is false."
        return result


class BaselineOptionTests(unittest.TestCase):
    """BLOCK_OPERATORS.md §11: opt-in options next to Kalypso's per-row filter."""

    def setUp(self):
        base.init_kv(capacity_tokens=1_000_000)

    def test_default_parse_drops_a_true_reply_that_says_false(self):
        out, _, _ = run([filter_op()], make_rows(4, {0, 1}, ChattyFilterStub()))
        self.assertEqual(out, [])

    def test_strict_parse_reads_the_first_word(self):
        out, _, _ = run([filter_op(strict_parse=True)], make_rows(4, {0, 1}, ChattyFilterStub()))
        self.assertEqual(sorted(c.state.idx for c in out), [0, 1])

    def test_condition_first_puts_the_task_before_the_row_and_keeps_the_turn(self):
        stub = M2Stub()
        run([filter_op(layout="condition_first"), map_op(layout="condition_first")],
            make_rows(2, {0, 1}, stub))
        filters, maps = stub.of("row_filter"), stub.of("row_map")
        roles = [m["role"] for m in filters[0]["prompt"]]
        self.assertEqual(roles, ["system", "user", "user", "user"])
        self.assertIn(base.CONDITION, filters[0]["prompt"][1]["content"])
        self.assertIn("note-", filters[0]["prompt"][2]["content"])
        # The two rows' filter prompts share everything up to the row.
        self.assertEqual(filters[0]["prompt"][:2], filters[1]["prompt"][:2])
        # The map continues the filter's conversation: its prompt starts with
        # the filter prompt and the filter's answer.
        for m in maps:
            self.assertTrue(any(m["prompt"][: len(f["prompt"])] == f["prompt"]
                                and m["prompt"][len(f["prompt"])]["role"] == "assistant"
                                for f in filters))

    def test_default_layout_is_unchanged(self):
        stub = M2Stub()
        run([filter_op(), map_op()], make_rows(2, {0, 1}, stub))
        filter_prompt = stub.of("row_filter")[0]["prompt"]
        self.assertIn("note-", filter_prompt[1]["content"])    # row first
        self.assertIn(base.CONDITION, filter_prompt[-1]["content"])
        map_prompt = stub.of("row_map")[0]["prompt"]
        self.assertFalse(any(m["role"] == "assistant" for m in map_prompt))


if __name__ == "__main__":
    unittest.main(verbosity=2)
