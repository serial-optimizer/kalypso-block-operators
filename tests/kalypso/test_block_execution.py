import asyncio
from itertools import count
import json
from types import SimpleNamespace

import pytest

from vllm.kalypso.controller.block_plan import compile_block_filter_plan, compile_block_plan
from vllm.kalypso.execution.block_execution import execute_block_chain, execute_filter_chain
from vllm.kalypso.sem_ops.block_filter import BlockRuntime


def regex_row_ids(regex):
    ids = [line.split(": ", 1)[0] for line in regex.split(r"\n")]
    return ids[:-1] if ids[-1] == "?" else ids


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        serialized = json.dumps(messages, ensure_ascii=False)
        return list(range(1, len(serialized) // 20 + 2))


class FakeExecutor:
    def __init__(self, rules):
        self.rules = rules
        self.calls = []

    async def complete_tokens(self, **kwargs):
        ids = regex_row_ids(kwargs["output_regex"])
        prompt = self.rules[len(self.calls)]
        self.calls.append(kwargs)
        return SimpleNamespace(
            text="\n".join(f"{row_id}: {'TRUE' if row_id in prompt else 'FALSE'}" for row_id in ids),
            request_id=f"req-{len(self.calls)}",
            finish_reason="stop",
            usage={
                "prompt_tokens": len(kwargs["prompt_token_ids"]),
                "completion_tokens": 2,
            },
        )


def make_context(text, idx):
    return SimpleNamespace(
        input=SimpleNamespace(
            data=[{"role": "user", "type": "text", "content": text}],
            right_data=[],
        ),
        output=[],
        state=SimpleNamespace(idx=idx, raw_request=object()),
    )


def runtime(executor, memory_manager=None):
    return BlockRuntime(
        executor=executor,
        raw_request=object(),
        tokenizer=FakeTokenizer(),
        max_model_len=4096,
        bytes_per_token=4,
        kv_capacity_bytes=100_000,
        memory_manager=memory_manager,
    )


def test_source_rows_pack_tails_filter_and_preserve_original_contexts():
    contexts = [make_context(f"same row {i}", idx=7) for i in range(3)]
    executor = FakeExecutor([{"r0"}, {"r2"}, set(), {"r2"}])
    plan = compile_block_filter_plan(
        [
            {
                "op": "sem_filter",
                "args": {
                    "prompt": "first", "execution": "block",
                    "block": {"max_rows": 2},
                },
            },
            {
                "op": "sem_filter",
                "args": {
                    "prompt": "second", "execution": "block",
                    "block": {"max_rows": 2},
                },
            },
        ],
        blocking=False,
    )
    next_block = 0

    def new_block_id(parent_id):
        nonlocal next_block
        block_id = f"b{next_block}"
        next_block += 1
        return block_id

    result = asyncio.run(
        execute_filter_chain(
            plan, contexts, runtime(executor), new_block_id, query_id="query-test"
        )
    )
    outputs = result.contexts

    assert len(executor.calls) == 4  # Boundaries are preserved across the chain.
    assert [ctx.state.idx for ctx in outputs] == [7]
    assert outputs[0].input.data == contexts[2].input.data
    assert [item["SemFilter"]["operator_position"] for item in outputs[0].output] == [0, 1]
    assert contexts[2].output == []
    assert result.stats.calls_completed == 4
    assert result.stats.actual_output_tokens == 8
    assert result.stats.query_id == "query-test"
    assert result.stats.input_rows == 3
    assert result.stats.output_rows == 1
    assert result.stats.final_tails == 1
    assert result.stats.prompt_tokens > 0
    assert result.stats.queue_peak["0"] <= 2


def test_duplicate_values_and_duplicate_idx_remain_distinct_rows():
    contexts = [make_context("duplicate", idx=4), make_context("duplicate", idx=4)]
    executor = FakeExecutor([{"r0", "r1"}])
    plan = compile_block_filter_plan(
        [{"op": "sem_filter", "args": {"prompt": "all", "execution": "block"}}],
        blocking=False,
    )
    result = asyncio.run(
        execute_filter_chain(plan, contexts, runtime(executor), lambda _parent: "b0")
    )
    outputs = result.contexts

    assert len(executor.calls) == 1
    assert len(outputs) == 2
    assert [ctx.state.idx for ctx in outputs] == [4, 4]


def test_two_filter_stages_overlap_across_distinct_source_blocks():
    class MarkingTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            marker = 1 if "Predicate: slow" in messages[1]["content"] else 2
            return [marker, 42]

    class OverlapExecutor:
        def __init__(self):
            self.slow_started = asyncio.Event()
            self.release_slow = asyncio.Event()
            self.downstream_started = asyncio.Event()

        async def complete_tokens(self, **kwargs):
            marker = kwargs["prompt_token_ids"][0]
            row_ids = regex_row_ids(kwargs["output_regex"])
            if marker == 1 and row_ids[0] == "r0":
                self.slow_started.set()
                await self.release_slow.wait()
            if marker == 2 and row_ids[0] == "r2":
                self.downstream_started.set()
            return SimpleNamespace(
                text="\n".join(f"{row_id}: TRUE" for row_id in row_ids),
                request_id=f"req-{marker}-{row_ids[0]}",
                finish_reason="stop",
            )

    contexts = [make_context(f"row {index}", index) for index in range(4)]
    stage_config = {
        "max_rows": 2,
        "concurrency": 2,
        "queue_capacity": 1,
    }
    plan = compile_block_filter_plan(
        [
            {"op": "sem_filter", "args": {"prompt": "slow", "execution": "block", "block": stage_config}},
            {"op": "sem_filter", "args": {"prompt": "downstream", "execution": "block", "block": stage_config}},
        ],
        blocking=False,
    )
    executor = OverlapExecutor()
    block_runtime = BlockRuntime(
        executor=executor,
        raw_request=object(),
        tokenizer=MarkingTokenizer(),
        max_model_len=4096,
        bytes_per_token=4,
        kv_capacity_bytes=100_000,
    )

    async def run_and_observe():
        run_task = asyncio.create_task(
            execute_filter_chain(plan, contexts, block_runtime, lambda parent: f"b-{parent or 'source'}")
        )
        await asyncio.wait_for(executor.slow_started.wait(), timeout=2)
        await asyncio.wait_for(executor.downstream_started.wait(), timeout=2)
        assert not executor.release_slow.is_set()
        executor.release_slow.set()
        return await run_task

    outputs = asyncio.run(run_and_observe()).contexts
    assert len(outputs) == 4


def test_slow_requests_keep_queues_bounded_and_release_every_memory_lease():
    class TrackingManager:
        def __init__(self):
            self.active = 0
            self.peak = 0
            self.allocations = 0
            self.releases = 0

        async def allocate(self, amount):
            self.active += amount
            self.allocations += 1
            self.peak = max(self.peak, self.active)

        async def release(self, amount):
            self.active -= amount
            self.releases += 1

    class SlowExecutor:
        def __init__(self):
            self.active = 0
            self.peak = 0
            self.release_requests = asyncio.Event()
            self.started = asyncio.Event()

        async def complete_tokens(self, **kwargs):
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.started.set()
            try:
                await self.release_requests.wait()
                ids = regex_row_ids(kwargs["output_regex"])
                return SimpleNamespace(
                    text="\n".join(f"{row_id}: TRUE" for row_id in ids),
                    request_id="slow",
                    finish_reason="stop",
                )
            finally:
                self.active -= 1

    contexts = [make_context(f"row {index}", index) for index in range(8)]
    plan = compile_block_filter_plan(
        [
            {
                "op": "sem_filter",
                "args": {
                    "prompt": "all", "execution": "block",
                    "block": {"max_rows": 1, "concurrency": 2, "queue_capacity": 1},
                },
            }
        ],
        blocking=False,
    )
    executor = SlowExecutor()
    memory = TrackingManager()
    block_runtime = runtime(executor, memory)
    ids = count()

    async def run_and_release():
        task = asyncio.create_task(
            execute_filter_chain(plan, contexts, block_runtime, lambda _parent: f"b{next(ids)}")
        )
        await asyncio.wait_for(executor.started.wait(), timeout=2)
        executor.release_requests.set()
        return await task

    result = asyncio.run(run_and_release())

    assert len(result.contexts) == 8
    assert executor.peak <= 2
    assert memory.allocations == memory.releases == 8
    assert memory.active == 0
    assert all(size <= 1 for size in result.stats.queue_peak.values())


def test_failed_stage_cancels_workers_and_releases_acquired_leases():
    class TrackingManager:
        def __init__(self):
            self.active = 0
            self.allocations = 0
            self.releases = 0

        async def allocate(self, amount):
            self.active += 1
            self.allocations += 1

        async def release(self, amount):
            self.active -= 1
            self.releases += 1

    class FailingExecutor:
        async def complete_tokens(self, **kwargs):
            raise RuntimeError("engine failed")

    contexts = [make_context("row", index) for index in range(4)]
    plan = compile_block_filter_plan(
        [
            {
                "op": "sem_filter",
                "args": {
                    "prompt": "all", "execution": "block",
                    "block": {"max_rows": 1, "concurrency": 2, "queue_capacity": 1},
                },
            }
        ],
        blocking=False,
    )
    memory = TrackingManager()
    block_runtime = runtime(FailingExecutor(), memory)

    with pytest.raises(RuntimeError, match="engine failed"):
        asyncio.run(
            execute_filter_chain(plan, contexts, block_runtime, lambda _parent: "b")
        )

    assert memory.active == 0
    assert memory.allocations == memory.releases


def test_filter_map_map_keeps_map_results_row_local_and_returns_transformed_rows():
    class RecordingTokenizer(FakeTokenizer):
        def __init__(self):
            self.messages = []

        def apply_chat_template(self, messages, **kwargs):
            self.messages.append(messages)
            return super().apply_chat_template(messages, **kwargs)

    class MapExecutor:
        def __init__(self):
            self.calls = []

        async def complete_tokens(self, **kwargs):
            ids = regex_row_ids(kwargs["output_regex"])
            call_number = len(self.calls)
            self.calls.append(kwargs)
            if call_number == 0:
                response = "\n".join(f"{row_id}: TRUE" for row_id in ids)
            elif call_number == 1:
                response = "\n".join(
                    f"{row_id}: Sentence for {row_id}" for row_id in ids
                )
            else:
                response = "\n".join(
                    f"{row_id}: Correction for {row_id}" for row_id in ids
                )
            return SimpleNamespace(
                text=response,
                request_id=f"request-{call_number}",
                finish_reason="stop",
                usage={"prompt_tokens": len(kwargs["prompt_token_ids"]), "completion_tokens": 4},
            )

    contexts = [make_context(f"report {index}", index) for index in range(2)]

    def map_op(prompt):
        return {"op": "sem_map", "args": {"prompt": prompt, "execution": "block"}}

    plan = compile_block_plan(
        [
            {"op": "sem_filter", "args": {"prompt": "keep", "execution": "block"}},
            map_op("sentence ID"),
            map_op("corrected sentence"),
        ],
        blocking=False,
    )
    executor = MapExecutor()
    tokenizer = RecordingTokenizer()
    block_runtime = BlockRuntime(
        executor,
        object(),
        tokenizer=tokenizer,
        max_model_len=4096,
        bytes_per_token=4,
        kv_capacity_bytes=100_000,
    )
    result = asyncio.run(
        execute_block_chain(
            plan,
            contexts,
            block_runtime,
            lambda parent: f"b-{parent or 'source'}",
        )
    )

    assert result.stats.calls_submitted == 3
    assert result.stats.operator_stats["0:BlockFilter"]["calls_completed"] == 1
    assert result.stats.operator_stats["1:BlockMap"]["output_rows"] == 2
    assert result.stats.operator_stats["2:BlockMap"]["calls_completed"] == 1
    map_stage_stats = result.stats.operator_stats["1:BlockMap"]
    assert map_stage_stats["blocks_evaluated"] == 1
    assert map_stage_stats["occupancy_rows"] == 2
    assert map_stage_stats["occupancy_histogram"] == {"2": 1}
    assert map_stage_stats["finish_reasons"] == {"stop": 1}
    assert map_stage_stats["first_start_seconds"] is not None
    assert map_stage_stats["last_finish_seconds"] is not None
    assert result.stats.first_final_row_seconds is not None
    assert (
        result.stats.first_final_survivor_seconds
        == result.stats.first_final_row_seconds
    )
    assert [context.input.data[-1]["content"] for context in result.contexts] == [
        "Correction for r0",
        "Correction for r1",
    ]
    assert all(len(context.output) == 3 for context in result.contexts)
    second_map_payload = json.dumps(tokenizer.messages[-1])
    for row_id in ("r0", "r1"):
        assert f"report {int(row_id[1:])}" in second_map_payload
        assert f"Sentence for {row_id}" in second_map_payload
        assert f"Correction for {row_id}" not in second_map_payload
    assert "PRIOR MAP RESULTS:" in tokenizer.messages[-1][2]["content"]
    assert "Instruction: sentence ID" in tokenizer.messages[-1][2]["content"]
    assert "keep" not in second_map_payload
    assert "Return only TRUE or FALSE" not in second_map_payload


def test_cancellation_releases_active_memory_reservations():
    class TrackingManager:
        def __init__(self):
            self.active = 0
            self.allocations = 0
            self.releases = 0

        async def allocate(self, amount):
            self.active += amount
            self.allocations += 1

        async def release(self, amount):
            self.active -= amount
            self.releases += 1

    class WaitingExecutor:
        def __init__(self):
            self.started = asyncio.Event()

        async def complete_tokens(self, **kwargs):
            self.started.set()
            await asyncio.Event().wait()

    contexts = [make_context("row", index) for index in range(2)]
    plan = compile_block_filter_plan(
        [
            {
                "op": "sem_filter",
                "args": {
                    "prompt": "all", "execution": "block",
                    "block": {"max_rows": 1, "concurrency": 2, "queue_capacity": 1},
                },
            }
        ],
        blocking=False,
    )
    executor = WaitingExecutor()
    memory = TrackingManager()
    block_runtime = runtime(executor, memory)

    async def cancel_run():
        task = asyncio.create_task(
            execute_filter_chain(plan, contexts, block_runtime, lambda _parent: "b")
        )
        await asyncio.wait_for(executor.started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_run())
    assert memory.active == 0
    assert memory.allocations == memory.releases
