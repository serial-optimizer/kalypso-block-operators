"""Unit tests for the M2 block operators (step 2 of
BLOCK_OPERATORS.md: BlockSemFilter, BlockSemMap, BlockSemJoin
through BlockOpMixin.run_block_call, sem_ops/block_base.py).

Each test drives one operator call directly, as the scheduler will in step 3:
positions, ctxs and the previous BlockConversation. A scripted executor
returns the reply. No scheduler, model or server.

Run (unittest, not pytest; see test_block_filter.py):

    python tests/kalypso/test_block_operators.py
"""
import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_block_filter as base  # noqa: E402  (loads Kalypso from this repo)

from vllm.kalypso.context import ExecutionState, SemanticInput, SemContext  # noqa: E402
from vllm.kalypso.execution import query_stats  # noqa: E402
from vllm.kalypso.execution.executor import CompletionResult  # noqa: E402
from vllm.kalypso.sem_ops import block_prompt as bp, ops  # noqa: E402
from vllm.kalypso.sem_ops.prompt_utils import SYSTEM_PROMPT  # noqa: E402

COND = "The note contains a medical error."
MAP_INSTR = "Identify the numbered sentence that contains the medical error."


class ScriptedExecutor:
    """Returns the scripted replies in order; records every call."""

    def __init__(self, *replies):
        self.replies = list(replies)    # (text, finish_reason)
        self.calls = []

    async def execute(self, raw_request, prompt, max_tokens, pin=False, priority=0,
                      structured_outputs=None, sampling_overrides=None):
        self.calls.append(dict(prompt=prompt, max_tokens=max_tokens, pin=pin,
                               structured_outputs=structured_outputs,
                               sampling_overrides=sampling_overrides))
        text, finish = self.replies.pop(0)
        return CompletionResult(text=text, request_id=f"r{len(self.calls)}",
                                finish_reason=finish)

    async def unpin(self, raw_request, request_id):
        pass


def rows(n, executor):
    return [
        SemContext(input=SemanticInput(data=f"note-{i} text"),
                   state=ExecutionState(raw_request=None, executor=executor, idx=i))
        for i in range(n)
    ]


def call(op, positions, ctxs, previous=None):
    return asyncio.run(op.run_block_call(positions, ctxs, previous))


class BlockSemFilterTests(unittest.TestCase):

    def setUp(self):
        base.init_kv(capacity_tokens=100_000)

    def test_first_call_condition_first_no_schema_no_penalties(self):
        ex = ScriptedExecutor(("2, 4\nDONE", "stop"))
        ctxs = rows(4, ex)
        out = call(ops.BlockSemFilter(COND, block_size=4), [1, 2, 3, 4], ctxs)
        sent = ex.calls[0]
        self.assertEqual(sent["prompt"][0]["content"], SYSTEM_PROMPT)
        user = sent["prompt"][1]["content"]
        self.assertLess(user.index(COND), user.index("[Row 1]\nCONTEXT"))
        self.assertIsNone(sent["structured_outputs"])
        self.assertEqual(sent["sampling_overrides"],
                         {"frequency_penalty": 0.0, "repetition_penalty": 1.0})
        self.assertFalse(sent["pin"])
        self.assertEqual(sent["max_tokens"], bp.select_max_tokens(4))
        self.assertEqual(out.answers, {1: False, 2: True, 3: False, 4: True})
        self.assertEqual(out.conversation.prompt, sent["prompt"])
        self.assertEqual(out.conversation.reply, "2, 4\nDONE")

    def test_answered_rows_leave_like_the_per_row_filter(self):
        ex = ScriptedExecutor(("2\nDONE", "stop"))
        ctxs = rows(2, ex)
        call(ops.BlockSemFilter(COND, block_size=2), [1, 2], ctxs)
        for ctx, verdict in zip(ctxs, ("false", "true")):
            self.assertEqual(ctx.output, [{str(ops.BlockSemFilter): verdict}])
            self.assertEqual(ctx.input.data[0]["role"], "system")
            self.assertEqual(len(ctx.input.data), 2)   # system + the row only

    def test_unanswered_rows_are_left_untouched(self):
        ex = ScriptedExecutor(("2", "stop"))    # no DONE
        ctxs = rows(2, ex)
        before = [list(c.input.data) for c in ctxs]
        out = call(ops.BlockSemFilter(COND, block_size=2), [1, 2], ctxs)
        self.assertEqual(out.answers, {1: None, 2: None})
        self.assertEqual([c.input.data for c in ctxs], before)
        self.assertEqual([c.output for c in ctxs], [[], []])

    def test_continuation_extends_the_previous_prompt_and_asks_live_rows_only(self):
        ex = ScriptedExecutor(("2, 4\nDONE", "stop"), ("4\nDONE", "stop"))
        ctxs = rows(4, ex)
        first = call(ops.BlockSemFilter(COND, block_size=4), [1, 2, 3, 4], ctxs)
        live = [ctxs[1], ctxs[3]]
        second = call(ops.BlockSemFilter("The note mentions a drug.", block_size=4),
                      [2, 4], live, previous=first.conversation)
        prompt = ex.calls[1]["prompt"]
        self.assertEqual(prompt[: len(first.conversation.prompt)], first.conversation.prompt)
        self.assertEqual(prompt[len(first.conversation.prompt)],
                         {"role": "assistant", "content": "2, 4\nDONE"})
        self.assertIn("rows 2 and 4 above only", prompt[-1]["content"])
        self.assertEqual(second.answers, {2: False, 4: True})
        self.assertEqual(ex.calls[1]["max_tokens"], bp.select_max_tokens(2))

    def test_keys_format_reproduces_m1_on_the_first_call(self):
        ex = ScriptedExecutor(('{"1":true,"2":false}', "stop"))
        ctxs = rows(2, ex)
        out = call(ops.BlockSemFilter(COND, block_size=2, answer_format="keys"), [1, 2], ctxs)
        self.assertEqual(ex.calls[0]["structured_outputs"],
                         {"json": bp.block_answer_schema(2)})
        self.assertEqual(out.answers, {1: True, 2: False})
        with self.assertRaises(ValueError):
            asyncio.run(ops.BlockSemFilter(COND, 2, answer_format="keys")
                        .run_block_call([1], ctxs[:1], previous=out.conversation))

    def test_unsupported_settings_are_refused(self):
        with self.assertRaises(ValueError):
            ops.BlockSemFilter(COND, block_size=4, predicate=False)
        with self.assertRaises(ValueError):
            ops.BlockSemFilter(COND, block_size=0)
        with self.assertRaises(ValueError):
            ops.BlockSemFilter(COND, block_size=4, answer_format="list")

    def test_counters_go_to_the_query_stats(self):
        ex = ScriptedExecutor(("2\nDONE", "stop"), ("", "length"))
        ctxs = rows(3, ex)
        op = ops.BlockSemFilter(COND, block_size=3, position=0)

        async def run():
            stats, token = query_stats.start_query()
            try:
                await op.run_block_call([1, 2, 3], ctxs)
                await op.run_block_call([1], ctxs[:1], recovery=True)
            finally:
                query_stats.end_query(token)
            return stats
        counters = asyncio.run(run()).counters["0:BlockSemFilter"]
        self.assertEqual(counters["calls"], 2)
        self.assertEqual(counters["rows"], 4)
        self.assertEqual(counters["passed"], 1)
        self.assertEqual(counters["failed"], 2)
        self.assertEqual(counters["unanswered"], 1)
        self.assertEqual(counters["truncated_calls"], 1)
        self.assertEqual(counters["recovery_calls"], 1)
        self.assertEqual(counters["block_sizes"], {3: 1, 1: 1})


class BlockSemMapTests(unittest.TestCase):

    def setUp(self):
        base.init_kv(capacity_tokens=100_000)

    def test_map_after_filter_continues_and_keeps_per_row_history(self):
        ex = ScriptedExecutor(("1, 3\nDONE", "stop"), ("Row 1: 4\nRow 3: 2\nDONE", "stop"))
        ctxs = rows(3, ex)
        first = call(ops.BlockSemFilter(COND, block_size=3), [1, 2, 3], ctxs)
        live = [ctxs[0], ctxs[2]]
        op = ops.BlockSemMap(MAP_INSTR, block_size=3, answer_tokens_per_row=12)
        out = call(op, [1, 3], live, previous=first.conversation)
        self.assertEqual(out.answers, {1: True, 3: True})
        prompt = ex.calls[1]["prompt"]
        self.assertEqual(prompt[: len(first.conversation.prompt)], first.conversation.prompt)
        self.assertIn("'Row <row number>: <answer>'", prompt[-1]["content"])
        self.assertEqual(ex.calls[1]["max_tokens"], bp.map_max_tokens(2, 12))
        # Each row's own history now ends with this map's task and answer, as
        # a per-row SemMap would leave it, so a later per-row map sees it.
        self.assertEqual(ctxs[0].input.data[-1], {"role": "assistant", "content": "4"})
        self.assertIn(MAP_INSTR, ctxs[0].input.data[-2]["content"])
        self.assertEqual(ctxs[2].output[-1], {str(ops.BlockSemMap): "2"})

    def test_cut_off_map_leaves_the_last_row_unanswered(self):
        ex = ScriptedExecutor(("Row 1: 4\nRow 2: The pat", "length"))
        ctxs = rows(2, ex)
        out = call(ops.BlockSemMap(MAP_INSTR, block_size=2), [1, 2], ctxs)
        self.assertEqual(out.answers, {1: True, 2: None})
        self.assertTrue(out.truncated)
        self.assertEqual(ctxs[1].output, [])

    def test_single_row_call_fails_loudly(self):
        with self.assertRaises(RuntimeError):
            asyncio.run(ops.BlockSemMap(MAP_INSTR, block_size=2)(rows(1, None)[0]))


class BlockSemJoinTests(unittest.TestCase):

    def setUp(self):
        base.init_kv(capacity_tokens=100_000)

    def pairs(self, executor, n_right=3):
        left = rows(1, executor)[0]
        right = [SemContext(input=SemanticInput(data=f"hyp-{j}"), state=ExecutionState())
                 for j in range(n_right)]
        return ops.CartesianProduct(right_table=right)(left), left

    def test_fanout_children_share_a_parent_id_and_keep_the_parent_idx(self):
        children, left = self.pairs(None)
        self.assertEqual(len({c.state.parent_id for c in children}), 1)
        self.assertIsNotNone(children[0].state.parent_id)
        self.assertEqual({c.state.parent_idx for c in children}, {left.state.idx})
        other, _ = self.pairs(None)
        self.assertNotEqual(other[0].state.parent_id, children[0].state.parent_id)

    def test_one_left_row_with_numbered_candidates(self):
        ex = ScriptedExecutor(("1, 3\nDONE", "stop"))
        children, _ = self.pairs(ex)
        op = ops.BlockSemJoin("The contract entails the hypothesis.", block_size=3)
        self.assertEqual(op.group_key(children[0]), children[0].state.parent_id)
        out = call(op, [1, 2, 3], children)
        prompt = ex.calls[0]["prompt"]
        # Left row's history first (system + its CONTEXT), then one turn.
        self.assertEqual(prompt[0]["content"], SYSTEM_PROMPT)
        self.assertIn("note-0 text", prompt[1]["content"])
        self.assertIn("[Candidate 3]", prompt[-1]["content"])
        self.assertIn("hyp-2", prompt[-1]["content"])
        self.assertEqual(out.answers, {1: True, 2: False, 3: True})
        self.assertEqual(out.conversation.noun, "candidate")
        # A matching pair leaves as the per-pair filter leaves it: left and
        # right joined in its history.
        history = " ".join(m["content"] for m in children[0].input.data)
        self.assertIn("note-0 text", history)
        self.assertIn("hyp-0", history)
        self.assertEqual(children[0].input.right_data, [])

    def test_pairs_of_different_left_rows_are_refused(self):
        a, _ = self.pairs(None)
        b, _ = self.pairs(None)
        op = ops.BlockSemJoin("entails", block_size=2)
        with self.assertRaises(ValueError):
            op.first_turn([a[0], b[0]])

    def test_continuation_after_the_join_calls_them_candidates(self):
        ex = ScriptedExecutor(("1, 3\nDONE", "stop"), ("Candidate 3: clause 4\nDONE", "stop"))
        children, _ = self.pairs(ex)
        first = call(ops.BlockSemJoin("entails", block_size=3), [1, 2, 3], children)
        out = call(ops.BlockSemMap("Cite the clause.", block_size=3), [3],
                   [children[2]], previous=first.conversation)
        self.assertIn("candidates 3 above only", ex.calls[1]["prompt"][-1]["content"])
        self.assertIn("'Candidate <candidate number>: <answer>'",
                      ex.calls[1]["prompt"][-1]["content"])
        self.assertEqual(out.answers, {3: True})


if __name__ == "__main__":
    unittest.main(verbosity=2)
