"""Unit tests for the M1 block filter (the keys format, BLOCK_OPERATORS.md).

No model or server: a stub executor stands in for vLLM and answers from the
row text, and a stub tokenizer counts words. Kalypso is imported from the
installed vllm package, so install this repo first (`pip install -e .`).

Run from anywhere (unittest, not pytest: these tests don't need vLLM's
tests/conftest.py fixtures):

    python tests/kalypso/test_block_filter.py

The first run takes a minute or two while vLLM imports.
"""
import asyncio
import json
import math
import re
import unittest

from vllm.kalypso import budget  # noqa: E402
from vllm.kalypso.budget import KVMemoryManager  # noqa: E402
from vllm.kalypso.context import ExecutionState, SemanticInput, SemContext  # noqa: E402
from vllm.kalypso.controller.map_estimator import MapRatioEstimator  # noqa: E402
from vllm.kalypso.controller.plan import SemanticPlan  # noqa: E402
from vllm.kalypso.execution.executor import CompletionResult  # noqa: E402
from vllm.kalypso.execution.pipeline_execution import AsyncPipelineExecutor  # noqa: E402
from vllm.kalypso.sem_ops import ops  # noqa: E402
from vllm.kalypso.sem_ops.block_prompt import (  # noqa: E402
    block_answer_schema,
    block_filter_prompt,
    block_max_tokens,
    parse_block_answer,
)
from vllm.kalypso.sem_ops.prompt_utils import SYSTEM_PROMPT, get_prompt  # noqa: E402
from vllm.kalypso.sem_ops.base import OpName  # noqa: E402

CONDITION = "The note contains an ERROR."
BYTES_PER_TOKEN = 1000


# ----- Stubs -----

class StubTokenizer:
    """Counts whitespace-separated words as tokens; renders chats as text."""

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return "\n".join(f"<{m['role']}> {m['content']}" for m in messages)


def init_kv(capacity_tokens):
    """A fresh KVMemoryManager with the stub tokenizer.

    Fresh per test: its asyncio.Condition binds to the first event loop that
    uses it, and every test runs in its own loop (asyncio.run).
    """
    budget.AutoTokenizer = type("StubAutoTokenizer", (), {
        "from_pretrained": staticmethod(lambda name: StubTokenizer())})
    budget.compute_bytes_per_token = lambda model, dtype=None: BYTES_PER_TOKEN
    KVMemoryManager._instance = None
    KVMemoryManager.init("stub-model", capacity_tokens * BYTES_PER_TOKEN)


ROW = re.compile(r"(note-\d+) (ERROR|clean)")


def correct_answers(rows):
    """The right reply for a block: true exactly for the ERROR rows."""
    return json.dumps(
        {str(position): label == "ERROR" for position, (_, label) in enumerate(rows, 1)},
        separators=(",", ":"),
    )


class StubExecutor:
    """Stands in for VLLMExecutor. Records every call and answers correctly
    from the row text, unless `block_reply(rows)` returns (text, finish_reason)
    for a block call."""

    def __init__(self, block_reply=None):
        self.calls = []
        self.block_reply = block_reply

    async def execute(self, raw_request, prompt, max_tokens, pin=False, priority=0,
                      structured_outputs=None, sampling_overrides=None):
        call = dict(prompt=prompt, max_tokens=max_tokens, pin=pin, priority=priority,
                    structured_outputs=structured_outputs,
                    sampling_overrides=sampling_overrides)
        task = prompt[-1]["content"]
        finish_reason = "stop"
        if structured_outputs is not None:
            rows = ROW.findall(task)
            call.update(kind="block", rows=[name for name, _ in rows])
            reply = self.block_reply(rows) if self.block_reply else None
            text, finish_reason = reply or (correct_answers(rows), "stop")
        elif "Map Instruction:" in task:
            call["kind"] = "map"
            text = "3"
        else:
            call["kind"] = "filter"
            history = " ".join(m["content"] for m in prompt[:-1])
            text = "TRUE" if "ERROR" in history else "FALSE"
        self.calls.append(call)
        await asyncio.sleep(0)  # let other tasks run, as a real call would
        return CompletionResult(text=text, request_id=f"req-{len(self.calls)}",
                                finish_reason=finish_reason)

    async def unpin(self, raw_request, request_id):
        pass

    def of_kind(self, kind):
        return [call for call in self.calls if call["kind"] == kind]


def make_rows(n, errors, executor):
    return [
        SemContext(
            input=SemanticInput(data=f"note-{i} {'ERROR' if i in errors else 'clean'}"),
            state=ExecutionState(raw_request=None, executor=executor, idx=i),
        )
        for i in range(n)
    ]


def medec_like_query(block_size=None, maps=2):
    """filter -> map -> map, as the client builds it."""
    filter_args = {"prompt": CONDITION, "max_tokens": 128}
    if block_size is not None:
        filter_args["block_size"] = block_size
        # These tests reproduce M1, so they pin M1's keys format; the M2
        # default ("select") is covered in test_block_operators.py and
        # test_block_pipeline.py.
        filter_args["answer_format"] = "keys"
    return [{"op": "sem_filter", "args": filter_args}] + [
        {"op": "sem_map", "args": {"prompt": f"map {m}"}} for m in range(maps)
    ]


def run_query(logical_ops, rows):
    """Plan and execute a query the way SemanticPlan.execute does."""
    plan = SemanticPlan(executor=None)
    stages = plan.build(rows, plan.parse_ops(logical_ops))
    ops.BlockSemFilter.reset_stats()
    MapRatioEstimator.instance().reset()
    out, _ = asyncio.run(plan.plan_executor.execute(rows, stages))
    return out


# ----- Plain functions: prompt, schema, parser -----

class BlockPromptTests(unittest.TestCase):

    def test_layout_condition_first_rows_numbered_in_order(self):
        prompt = block_filter_prompt(CONDITION, ["first row", "second row", "third row"])
        self.assertEqual([m["role"] for m in prompt], ["system", "user"])
        self.assertEqual(prompt[0]["content"], SYSTEM_PROMPT)
        content = prompt[1]["content"]
        self.assertEqual(content.count(CONDITION), 1)
        positions = [content.index(s) for s in
                     (CONDITION, "ROW 1:\nfirst row", "ROW 2:\nsecond row",
                      "ROW 3:\nthird row", "ANSWER:")]
        self.assertEqual(positions, sorted(positions))
        self.assertIn('"1" to "3"', content)

    def test_blocks_share_a_prefix_up_to_the_rows(self):
        # The condition-first layout lets the prefix cache reuse everything
        # before the rows across all blocks of a query, whatever their size.
        a = block_filter_prompt(CONDITION, ["x"] * 4)[1]["content"]
        b = block_filter_prompt(CONDITION, ["y"] * 16)[1]["content"]
        shared = a[: a.index("ROW 1:")]
        self.assertTrue(b.startswith(shared))

    def test_schema_requires_exactly_keys_1_to_k(self):
        schema = block_answer_schema(3)
        self.assertEqual(schema["required"], ["1", "2", "3"])
        self.assertEqual(set(schema["properties"]), {"1", "2", "3"})
        self.assertTrue(all(p == {"type": "boolean"} for p in schema["properties"].values()))
        self.assertIs(schema["additionalProperties"], False)

    def test_max_tokens(self):
        self.assertEqual(block_max_tokens(1), 24)
        self.assertEqual(block_max_tokens(16), 144)

    def test_parse_valid(self):
        self.assertEqual(parse_block_answer('{"1":true,"2":false,"3":true}', 3),
                         [True, False, True])

    def test_parse_missing_id(self):
        self.assertEqual(parse_block_answer('{"1":true,"3":false}', 3), [True, None, False])

    def test_parse_ignores_ids_outside_the_block(self):
        self.assertEqual(parse_block_answer('{"0":true,"1":false,"2":true,"4":true}', 2),
                         [False, True])

    def test_parse_non_boolean_is_no_answer(self):
        self.assertEqual(parse_block_answer('{"1":"true","2":1,"3":null,"4":false}', 4),
                         [None, None, None, False])

    def test_parse_duplicate_id_is_no_answer(self):
        self.assertEqual(parse_block_answer('{"1":true,"2":false,"1":false}', 2), [None, False])

    def test_parse_invalid_json_without_cutoff_is_all_unanswered(self):
        # Not cut off, yet not valid: nothing in it is trusted.
        self.assertEqual(parse_block_answer('{"1":true,"2":fals', 2, truncated=False),
                         [None, None])
        self.assertEqual(parse_block_answer("TRUE", 2), [None, None])
        self.assertEqual(parse_block_answer("", 2), [None, None])
        self.assertEqual(parse_block_answer(None, 2), [None, None])

    def test_parse_cut_off_keeps_completed_pairs(self):
        self.assertEqual(
            parse_block_answer('{"1":true,"2":false,"3":tr', 4, truncated=True),
            [True, False, None, None],
        )

    def test_parse_non_object_is_all_unanswered(self):
        self.assertEqual(parse_block_answer("[true, false]", 2), [None, None])
        self.assertEqual(parse_block_answer("true", 1), [None])
        self.assertEqual(parse_block_answer("{}", 1), [None])


# ----- The operator on its own -----

class BlockSemFilterTests(unittest.TestCase):

    def setUp(self):
        init_kv(capacity_tokens=100_000)

    def test_one_call_per_block_with_schema_and_no_penalties(self):
        executor = StubExecutor()
        rows = make_rows(3, errors={1}, executor=executor)
        op = ops.BlockSemFilter(CONDITION, block_size=3, position=0)

        results = asyncio.run(op.run_block(rows, priority=-7))

        self.assertEqual(results, [False, True, False])
        [call] = executor.calls
        self.assertEqual(call["rows"], ["note-0", "note-1", "note-2"])
        self.assertEqual(call["structured_outputs"], {"json": block_answer_schema(3)})
        self.assertEqual(call["sampling_overrides"],
                         {"frequency_penalty": 0.0, "repetition_penalty": 1.0})
        self.assertEqual(call["max_tokens"], block_max_tokens(3))
        self.assertIs(call["pin"], False)
        self.assertEqual(call["priority"], -7)

    def test_answered_rows_leave_like_the_per_row_filter(self):
        # History: what SemFilter leaves (its prompt[:-1]), i.e. the system
        # prompt and the row's own CONTEXT message; one output entry per row.
        executor = StubExecutor()
        rows = make_rows(2, errors={0}, executor=executor)
        expected_history = [get_prompt(CONDITION, row.input.data, op=OpName.SEM_FILTER)[:-1]
                            for row in rows]
        op = ops.BlockSemFilter(CONDITION, block_size=2, position=0)

        asyncio.run(op.run_block(rows))

        for row, history, verdict in zip(rows, expected_history, ["true", "false"]):
            self.assertEqual(row.input.data, history)
            self.assertEqual(row.output, [{str(ops.BlockSemFilter): verdict}])
        self.assertEqual([r.state.idx for r in rows], [0, 1])

    def test_unanswered_rows_are_left_untouched(self):
        executor = StubExecutor(block_reply=lambda rows: ('{"1":true,"2":fa', "length"))
        rows = make_rows(3, errors={0}, executor=executor)
        before = [list(row.input.data) for row in rows]
        op = ops.BlockSemFilter(CONDITION, block_size=3, position=0)

        results = asyncio.run(op.run_block(rows))

        self.assertEqual(results, [True, None, None])
        for row, data in zip(rows[1:], before[1:]):
            self.assertEqual(row.input.data, data)
            self.assertEqual(row.output, [])

    def test_calling_it_on_one_row_fails_loudly(self):
        executor = StubExecutor()
        [row] = make_rows(1, errors=set(), executor=executor)
        op = ops.BlockSemFilter(CONDITION, block_size=4, position=0)
        with self.assertRaises(RuntimeError):
            asyncio.run(op(row))

    def test_block_size_must_be_positive(self):
        with self.assertRaises(ValueError):
            ops.BlockSemFilter(CONDITION, block_size=0)


class ParseOpsTests(unittest.TestCase):

    def setUp(self):
        init_kv(capacity_tokens=100_000)

    def test_block_size_selects_the_block_filter(self):
        physical = SemanticPlan(executor=None).parse_ops(medec_like_query(block_size=4))
        self.assertIs(type(physical[0]), ops.BlockSemFilter)
        self.assertEqual(physical[0].block_size, 4)

    def test_no_block_size_keeps_todays_filter(self):
        physical = SemanticPlan(executor=None).parse_ops(medec_like_query())
        self.assertIs(type(physical[0]), ops.SemFilter)
        self.assertEqual(physical[0].max_tokens, 128)

    def test_block_filter_is_fused_into_the_maps_stage(self):
        plan = SemanticPlan(executor=None)
        rows = make_rows(3, errors=set(), executor=StubExecutor())
        [segment] = plan.build(rows, plan.parse_ops(medec_like_query(block_size=4)))
        [stage] = segment
        self.assertEqual([type(op) for op in stage.operators],
                         [ops.BlockSemFilter, ops.SemMap, ops.SemMap])


# ----- End to end through the scheduler -----

class SchedulerTests(unittest.TestCase):
    N_ROWS = 10
    ERRORS = {0, 3, 4, 8}

    def setUp(self):
        AsyncPipelineExecutor.LOG_SCHEDULER = False
        init_kv(capacity_tokens=100_000)

    def check_outcome(self, out, executor, expected_passed):
        # Every passing row is output exactly once, with idx unchanged and
        # exactly one filter entry followed by one entry per map; no failing
        # row is output.
        self.assertEqual(sorted(ctx.state.idx for ctx in out), sorted(expected_passed))
        for ctx in out:
            self.assertIn("ERROR", ctx.input.data[1]["content"])
            self.assertEqual(len(ctx.output), 3)
            self.assertEqual(next(iter(ctx.output[0].values())), "true")
        self.assertEqual(len(executor.of_kind("map")), 2 * len(expected_passed))

    def test_block_sizes_1_4_16(self):
        for block_size in (1, 4, 16):
            with self.subTest(block_size=block_size):
                init_kv(capacity_tokens=100_000)
                executor = StubExecutor()
                rows = make_rows(self.N_ROWS, self.ERRORS, executor)

                out = run_query(medec_like_query(block_size), rows)

                self.check_outcome(out, executor, self.ERRORS)
                blocks = executor.of_kind("block")
                self.assertEqual(len(blocks), math.ceil(self.N_ROWS / block_size))
                # Blocks are the oldest waiting rows, in queue order; only
                # the last one can be partial.
                sent = [name for call in blocks for name in call["rows"]]
                self.assertEqual(sent, [f"note-{i}" for i in range(self.N_ROWS)])
                sizes = [len(call["rows"]) for call in blocks]
                self.assertTrue(all(size == block_size for size in sizes[:-1]))
                self.assertEqual(executor.of_kind("filter"), [])
                stats = ops.BlockSemFilter.get_stats()
                self.assertEqual(stats["requests"], len(blocks))
                self.assertEqual(stats["passed"], len(self.ERRORS))
                self.assertEqual(stats["recovery_requests"], 0)

    def test_no_block_size_sends_todays_requests(self):
        executor = StubExecutor()
        rows = make_rows(self.N_ROWS, self.ERRORS, executor)
        expected_prompts = [get_prompt(CONDITION, row.input.data, op=OpName.SEM_FILTER)
                            for row in rows]

        out = run_query(medec_like_query(), rows)

        self.check_outcome(out, executor, self.ERRORS)
        filters = executor.of_kind("filter")
        self.assertEqual(executor.of_kind("block"), [])
        self.assertCountEqual([call["prompt"] for call in filters], expected_prompts)
        for call in filters:
            self.assertEqual(call["max_tokens"], 128)
            self.assertIsNone(call["structured_outputs"])
            self.assertIsNone(call["sampling_overrides"])

    def test_cut_off_block_recovers_the_rest_one_by_one(self):
        # The first block's reply is cut off after two rows; the other rows
        # of that block are each re-asked alone, then continue normally.
        state = {"first": True}

        def reply(rows):
            if state.pop("first", False):
                return correct_answers(rows)[:-1].rsplit(",", len(rows) - 2)[0], "length"
            return None

        executor = StubExecutor(block_reply=reply)
        rows = make_rows(self.N_ROWS, self.ERRORS, executor)

        out = run_query(medec_like_query(block_size=4), rows)

        self.check_outcome(out, executor, self.ERRORS)
        blocks = executor.of_kind("block")
        self.assertEqual(blocks[0]["rows"], ["note-0", "note-1", "note-2", "note-3"])
        retried = [call["rows"] for call in blocks if len(call["rows"]) == 1]
        self.assertCountEqual(retried, [["note-2"], ["note-3"]])
        stats = ops.BlockSemFilter.get_stats()
        self.assertEqual(stats["truncated_requests"], 1)
        self.assertEqual(stats["recovery_requests"], 2)
        self.assertEqual(stats["dropped_unanswered"], 0)

    def test_row_unanswered_twice_is_dropped_and_counted(self):
        # note-3 never gets a usable answer, alone or in a block. It must be
        # dropped after one retry (no loop), counted, and not stop the others.
        def reply(rows):
            names = [name for name, _ in rows]
            if names == ["note-3"]:
                return "not json", "stop"
            if "note-3" in names:
                answers = json.loads(correct_answers(rows))
                del answers[str(names.index("note-3") + 1)]
                return json.dumps(answers), "stop"
            return None

        executor = StubExecutor(block_reply=reply)
        rows = make_rows(self.N_ROWS, self.ERRORS, executor)

        out = run_query(medec_like_query(block_size=4), rows)

        self.check_outcome(out, executor, self.ERRORS - {3})
        retries = [call for call in executor.of_kind("block") if call["rows"] == ["note-3"]]
        self.assertEqual(len(retries), 1)
        stats = ops.BlockSemFilter.get_stats()
        self.assertEqual(stats["recovery_requests"], 1)
        self.assertEqual(stats["dropped_unanswered"], 1)

    def test_block_filter_as_the_stages_last_operator(self):
        # Filter-only query: survivors leave through the normal stage exit.
        executor = StubExecutor()
        rows = make_rows(self.N_ROWS, self.ERRORS, executor)

        out = run_query(medec_like_query(block_size=4, maps=0), rows)

        self.assertEqual(sorted(ctx.state.idx for ctx in out), sorted(self.ERRORS))
        self.assertTrue(all(len(ctx.output) == 1 for ctx in out))

    def test_block_larger_than_the_budget_is_force_launched(self):
        # Memory for about one row: blocks never fit, so they only run
        # through force_launch_blocked_tasks, still as whole blocks.
        init_kv(capacity_tokens=60)
        executor = StubExecutor()
        rows = make_rows(self.N_ROWS, self.ERRORS, executor)

        out = run_query(medec_like_query(block_size=4), rows)

        self.check_outcome(out, executor, self.ERRORS)
        self.assertEqual([len(call["rows"]) for call in executor.of_kind("block")], [4, 4, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
