import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from vllm.kalypso.blocks.config import BlockJoinConfig
from vllm.kalypso.blocks.config import BlockFilterConfig, BlockMapConfig
from vllm.kalypso.blocks.errors import BlockOutputError
from vllm.kalypso.blocks.join_rows import snapshot_right_contexts
from vllm.kalypso.blocks.protocol import BlockRuntime
from vllm.kalypso.controller.block_plan import BlockPlan
from vllm.kalypso.execution.block_execution import execute_block_chain
from vllm.kalypso.sem_ops.block_join import BlockJoin
from vllm.kalypso.sem_ops.block_filter import BlockFilter
from vllm.kalypso.sem_ops.block_map import BlockMap


class RecordingTokenizer:
    def __init__(self):
        self.history = []

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.history.append(messages)
        return list(range(1, len(json.dumps(messages)) // 20 + 2))


class AllMatchExecutor:
    def __init__(self):
        self.calls = []

    async def complete_tokens(self, **kwargs):
        self.calls.append(kwargs)
        left_ids = [line.split(":", 1)[0] for line in kwargs["output_regex"].split(r"\n")]
        if left_ids[-1] == "?":
            left_ids.pop()
        width = int(re.search(r"\[01\]\{(\d+)\}", kwargs["output_regex"]).group(1))
        return SimpleNamespace(
            text="\n".join(f"{row_id}: {'1' * width}" for row_id in left_ids),
            request_id=f"join-{len(self.calls)}",
            finish_reason="stop",
            usage={"prompt_tokens": len(kwargs["prompt_token_ids"]), "completion_tokens": width},
        )


class CompositionExecutor:
    def __init__(self):
        self.calls = []
        self.prompts = []

    async def complete_tokens(self, **kwargs):
        self.calls.append(kwargs)
        regex = kwargs["output_regex"]
        self.prompts.append(json.dumps(kwargs["prompt_token_ids"]))
        if "[01]{" in regex:
            left_ids = [line.split(":", 1)[0] for line in regex.split(r"\n")]
            if left_ids[-1] == "?":
                left_ids.pop()
            width = int(re.search(r"\[01\]\{(\d+)\}", regex).group(1))
            text = "\n".join(f"{row_id}: {'1' * width}" for row_id in left_ids)
        elif "[^" in regex:
            row_ids = [line.split(": ", 1)[0] for line in regex.split(r"\n")]
            if row_ids[-1] == "?":
                row_ids.pop()
            text = "\n".join(f"{row_id}: explanation for {row_id}" for row_id in row_ids)
        else:
            row_ids = [line.split(": ", 1)[0] for line in regex.split(r"\n")]
            if row_ids[-1] == "?":
                row_ids.pop()
            text = "\n".join(f"{row_id}: TRUE" for row_id in row_ids)
        return SimpleNamespace(
            text=text,
            request_id=f"composition-{len(self.calls)}",
            finish_reason="stop",
            usage={"prompt_tokens": len(kwargs["prompt_token_ids"]), "completion_tokens": 4},
        )


def context(text, idx):
    return SimpleNamespace(
        input=SimpleNamespace(
            data=[{"role": "user", "type": "text", "content": text}],
            right_data=[],
        ),
        output=[],
        state=SimpleNamespace(idx=idx, raw_request=object()),
    )


def test_join_stage_tiles_concurrently_and_returns_stably_ordered_pairs():
    config = BlockJoinConfig.model_validate(
        {
            "instruction": "left matches right",
            "right_table": "right.csv",
            "execution": "block",
            "block": {
                "max_left_rows": 2,
                "max_right_rows": 2,
                "max_pairs": 4,
                "max_output_rows": 2,
                "concurrency": 2,
                "queue_capacity": 1,
                "tile_queue_capacity": 1,
            },
        }
    )
    join = BlockJoin(config, 0)
    contexts = [context(f"left {index}", 5) for index in range(3)]
    right_contexts = [context(f"right {index}", index) for index in range(3)]
    right_rows, right_context_map = snapshot_right_contexts(right_contexts, 0)
    executor = AllMatchExecutor()
    runtime = BlockRuntime(
        executor,
        object(),
        tokenizer=RecordingTokenizer(),
        chat_template="server-template",
        max_model_len=4096,
        bytes_per_token=4,
        kv_capacity_bytes=100_000,
    )
    next_id = 0

    def new_block_id(_parent):
        nonlocal next_id
        value = f"b{next_id}"
        next_id += 1
        return value

    result = asyncio.run(
        execute_block_chain(
            BlockPlan((join,)),
            contexts,
            runtime,
            new_block_id,
            right_rows_by_position={0: right_rows},
            right_contexts_by_id=right_context_map,
            right_load_seconds_by_position={0: 0.125},
        )
    )

    assert len(executor.calls) == 4
    assert len(result.contexts) == 9
    assert [row.output[-1]["SemJoin"]["right_row_id"] for row in result.contexts] == [
        f"j0r{right_index}"
        for _left_index in range(3)
        for right_index in range(3)
    ]
    assert [row.state.idx for row in result.contexts] == [5] * 9
    assert [row.block_metadata.row_id for row in result.contexts] == [
        f"j0_r{left_index}_j0r{right_index}"
        for left_index in range(3)
        for right_index in range(3)
    ]
    assert result.contexts[0].block_metadata.lineage["right_idx"] == 0
    assert result.contexts[0].block_metadata.right_input_context[0]["content"] == "right 0"
    assert all("LEFT ROW" in row.input.data[0]["content"] for row in result.contexts)
    assert result.stats.operator_stats["0:BlockJoin"]["candidate_pairs"] == 9
    assert result.stats.operator_stats["0:BlockJoin"]["matched_pairs"] == 9
    assert result.stats.operator_stats["0:BlockJoin"]["negative_pairs"] == 0
    assert result.stats.operator_stats["0:BlockJoin"]["fanout_histogram"] == {"3": 3}
    assert result.stats.operator_stats["0:BlockJoin"]["emitted_blocks"] == 5
    assert result.stats.operator_stats["0:BlockJoin"]["tile_queue_peak"] <= 1
    assert result.stats.operator_stats["0:BlockJoin"]["right_load_seconds"] == 0.125
    assert result.stats.right_rows_loaded == 3
    assert result.stats.right_load_seconds == 0.125
    assert len({event["tile_id"] for event in result.stats.join_tile_events}) == 4
    assert all(event["status"] == "completed" for event in result.stats.join_tile_events)
    assert sum(event["candidate_pairs"] for event in result.stats.join_tile_events) == 9


def test_filter_join_map_filter_keeps_row_history_and_lineage_composed():
    first_filter = BlockFilter(
        BlockFilterConfig.model_validate(
            {"prompt": "first filter", "execution": "block"}
        ),
        0,
    )
    join = BlockJoin(
        BlockJoinConfig.model_validate(
            {
                "instruction": "join predicate",
                "right_table": "right.csv",
                "execution": "block",
                "block": {"max_left_rows": 2, "max_right_rows": 2},
            }
        ),
        1,
    )
    map_op = BlockMap(
        BlockMapConfig.model_validate(
            {"prompt": "explain the match", "execution": "block"}
        ),
        2,
    )
    last_filter = BlockFilter(
        BlockFilterConfig.model_validate(
            {"prompt": "final filter", "execution": "block"}
        ),
        3,
    )
    contexts = [context("left A", 12), context("left B", 12)]
    right_contexts = [context("right X", 30), context("right Y", 31)]
    right_rows, _ = snapshot_right_contexts(right_contexts, 1)
    executor = CompositionExecutor()
    tokenizer = RecordingTokenizer()
    result = asyncio.run(
        execute_block_chain(
            BlockPlan((first_filter, join, map_op, last_filter)),
            contexts,
            BlockRuntime(
                executor,
                object(),
                tokenizer=tokenizer,
                max_model_len=8192,
                bytes_per_token=4,
                kv_capacity_bytes=100_000,
            ),
            lambda parent: f"block-{parent or 'source'}-{len(executor.calls)}",
            right_rows_by_position={1: right_rows},
        )
    )

    assert len(result.contexts) == 4
    assert all(
        [next(iter(entry)) for entry in row.output] == [
            "SemFilter",
            "SemJoin",
            "SemMap",
            "SemFilter",
        ]
        for row in result.contexts
    )
    assert [row.state.idx for row in result.contexts] == [12] * 4
    assert all("RIGHT ROW" in row.input.data[0]["content"] for row in result.contexts)
    assert all(row.input.data[-1]["content"].startswith("explanation for ") for row in result.contexts)
    assert result.stats.operator_stats["1:BlockJoin"]["matched_pairs"] == 4
    map_prompt = json.dumps(tokenizer.history[2])
    assert "LEFT ROW r0" in map_prompt or "LEFT ROW r1" in map_prompt
    assert "RIGHT ROW j1r0" in map_prompt


def test_three_stage_pipeline_overlaps_using_event_controlled_requests():
    class EventTokenizer:
        def __init__(self):
            self.history = []

        def apply_chat_template(self, messages, **kwargs):
            self.history.append(messages)
            if "Join predicate:" in messages[1]["content"]:
                marker = 2
            elif "Predicate: first stage" in messages[1]["content"]:
                marker = 1
            else:
                marker = 3
            return [marker, len(json.dumps(messages))]

    class OverlapExecutor:
        def __init__(self):
            self.first_r0_started = asyncio.Event()
            self.first_r0_finished = asyncio.Event()
            self.join_r1_started = asyncio.Event()
            self.slow_join_started = asyncio.Event()
            self.slow_join_finished = asyncio.Event()
            self.final_filter_started = asyncio.Event()
            self.release_first_r0 = asyncio.Event()
            self.release_slow_join = asyncio.Event()

        async def complete_tokens(self, **kwargs):
            regex = kwargs["output_regex"]
            stage = kwargs["prompt_token_ids"][0]
            if stage == 2:
                left_id = regex.split(":", 1)[0]
                if left_id == "r2":
                    self.slow_join_started.set()
                    await self.release_slow_join.wait()
                    self.slow_join_finished.set()
                elif left_id == "r1":
                    self.join_r1_started.set()
                return SimpleNamespace(
                    text=f"{left_id}: 1",
                    request_id=f"join-{left_id}",
                    finish_reason="stop",
                    usage={},
                )

            row_id = regex.split(": ", 1)[0]
            if stage == 1:
                if row_id == "r0":
                    self.first_r0_started.set()
                    await self.release_first_r0.wait()
                    self.first_r0_finished.set()
                return SimpleNamespace(
                    text=f"{row_id}: TRUE",
                    request_id=f"first-{row_id}",
                    finish_reason="stop",
                    usage={},
                )

            self.final_filter_started.set()
            return SimpleNamespace(
                text=f"{row_id}: TRUE",
                request_id=f"last-{row_id}",
                finish_reason="stop",
                usage={},
            )

    first = BlockFilter(
        BlockFilterConfig.model_validate(
            {
                "prompt": "first stage",
                "execution": "block",
                "block": {"max_rows": 1, "concurrency": 3, "queue_capacity": 1},
            }
        ),
        0,
    )
    join = BlockJoin(
        BlockJoinConfig.model_validate(
            {
                "instruction": "join",
                "right_table": "right.csv",
                "execution": "block",
                "block": {"max_left_rows": 1, "max_right_rows": 1, "concurrency": 2},
            }
        ),
        1,
    )
    final = BlockFilter(
        BlockFilterConfig.model_validate(
            {"prompt": "last stage", "execution": "block", "block": {"max_rows": 1}}
        ),
        2,
    )
    contexts = [context(f"left {index}", index) for index in range(3)]
    right_rows, _ = snapshot_right_contexts([context("right", 99)], 1)
    tokenizer = EventTokenizer()
    executor = OverlapExecutor()

    async def run_and_check():
        task = asyncio.create_task(
            execute_block_chain(
                BlockPlan((first, join, final)),
                contexts,
                BlockRuntime(
                    executor,
                    object(),
                    tokenizer=tokenizer,
                    max_model_len=4096,
                    bytes_per_token=4,
                    kv_capacity_bytes=100_000,
                ),
                lambda parent: f"overlap-{parent}-{len(tokenizer.history)}",
                right_rows_by_position={1: right_rows},
            )
        )
        await asyncio.wait_for(executor.first_r0_started.wait(), timeout=2)
        await asyncio.wait_for(executor.join_r1_started.wait(), timeout=2)
        assert not executor.first_r0_finished.is_set()
        await asyncio.wait_for(executor.slow_join_started.wait(), timeout=2)
        await asyncio.wait_for(executor.final_filter_started.wait(), timeout=2)
        assert not executor.slow_join_finished.is_set()
        executor.release_first_r0.set()
        executor.release_slow_join.set()
        return await asyncio.wait_for(task, timeout=2)

    result = asyncio.run(run_and_check())
    assert len(result.contexts) == 3
    assert executor.first_r0_finished.is_set()
    assert executor.slow_join_finished.is_set()


def test_zero_match_and_empty_right_relation_drain_without_output_rows():
    class ZeroMatchExecutor(AllMatchExecutor):
        async def complete_tokens(self, **kwargs):
            self.calls.append(kwargs)
            ids = [line.split(":", 1)[0] for line in kwargs["output_regex"].split(r"\n")]
            if ids[-1] == "?":
                ids.pop()
            width = int(re.search(r"\[01\]\{(\d+)\}", kwargs["output_regex"]).group(1))
            return SimpleNamespace(
                text="\n".join(f"{row_id}: {'0' * width}" for row_id in ids),
                request_id="zero-match",
                finish_reason="stop",
                usage={},
            )

    config = BlockJoinConfig.model_validate(
        {
            "instruction": "join",
            "right_table": "right.csv",
            "execution": "block",
            "block": {"max_left_rows": 1, "max_right_rows": 2, "concurrency": 2},
        }
    )
    join = BlockJoin(config, 0)
    contexts = [context("left 0", 0), context("left 1", 1)]
    right_rows, _ = snapshot_right_contexts([context("right 0", 0)], 0)
    executor = ZeroMatchExecutor()

    def run(right_rows):
        return asyncio.run(
            execute_block_chain(
                BlockPlan((join,)),
                contexts,
                BlockRuntime(
                    executor,
                    object(),
                    tokenizer=RecordingTokenizer(),
                    max_model_len=4096,
                    bytes_per_token=4,
                ),
                lambda parent: f"empty-{parent}",
                right_rows_by_position={0: right_rows},
            )
        )

    zero_result = run(right_rows)
    assert zero_result.contexts == []
    assert len(executor.calls) == 2
    assert zero_result.stats.operator_stats["0:BlockJoin"]["candidate_pairs"] == 2
    assert zero_result.stats.operator_stats["0:BlockJoin"]["matched_pairs"] == 0
    assert zero_result.stats.operator_stats["0:BlockJoin"]["fanout_histogram"] == {"0": 2}

    executor.calls.clear()
    empty_result = run(())
    assert empty_result.contexts == []
    assert executor.calls == []
    assert empty_result.stats.operator_stats["0:BlockJoin"]["empty_side_bypasses"] == 2


def test_join_failure_cancels_sibling_tile_and_releases_each_reservation():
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

    class FailingSiblingExecutor:
        def __init__(self):
            self.started = 0
            self.both_started = asyncio.Event()
            self.cancelled_sibling = asyncio.Event()

        async def complete_tokens(self, **kwargs):
            left_id = kwargs["output_regex"].split(":", 1)[0]
            self.started += 1
            if self.started == 2:
                self.both_started.set()
            await self.both_started.wait()
            if left_id == "r0":
                return SimpleNamespace(
                    text="malformed",
                    request_id="bad",
                    finish_reason="stop",
                    usage={},
                )
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled_sibling.set()
                raise

    join = BlockJoin(
        BlockJoinConfig.model_validate(
            {
                "instruction": "join",
                "right_table": "right.csv",
                "execution": "block",
                "block": {
                    "max_left_rows": 1,
                    "max_right_rows": 1,
                    "concurrency": 2,
                    "tile_queue_capacity": 2,
                },
            }
        ),
        0,
    )
    right_rows, _ = snapshot_right_contexts([context("right", 1)], 0)
    manager = TrackingManager()
    executor = FailingSiblingExecutor()
    with pytest.raises(BlockOutputError, match="Invalid block output"):
        asyncio.run(
            execute_block_chain(
                BlockPlan((join,)),
                [context("left 0", 0), context("left 1", 1)],
                BlockRuntime(
                    executor,
                    object(),
                    tokenizer=RecordingTokenizer(),
                    max_model_len=4096,
                    bytes_per_token=4,
                    memory_manager=manager,
                ),
                lambda parent: f"failure-{parent}",
                right_rows_by_position={0: right_rows},
            )
        )
    assert executor.cancelled_sibling.is_set()
    assert manager.allocations == manager.releases == 2
    assert manager.active == 0
