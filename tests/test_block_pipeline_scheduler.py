"""Integration tests for streaming block-stage scheduling."""

import asyncio

import pytest

from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.context import (
    ExecutionState,
    SemContext,
    SemanticInput,
)
from vllm.kalypso.controller.stage import (
    BlockStage,
    BlockStageResult,
)
from vllm.kalypso.execution.pipeline_execution import (
    AsyncPipelineExecutor,
)
from vllm.kalypso.sem_ops.block import BlockFilter


class FakeBudgetManager:
    """Small in-memory implementation of the stage-budget API."""

    bytes_per_token = 1

    def __init__(self):
        self._stage_capacity = {
            1: 1_000_000,
            2: 1_000_000,
        }
        self._stage_min_capacity = {
            1: 1,
            2: 1,
        }
        self._stage_used = {1: 0, 2: 0}
        self._stage_inflight = {1: 0, 2: 0}

    def stage_usage(self, stage_id):
        return (
            self._stage_used[stage_id],
            self._stage_capacity[stage_id],
        )

    async def try_allocate_stage(self, stage_id, budget):
        if (
            self._stage_used[stage_id] + budget
            > self._stage_capacity[stage_id]
        ):
            return False

        self._stage_used[stage_id] += budget
        self._stage_inflight[stage_id] += 1
        return True

    async def force_allocate_stage(self, stage_id, budget):
        self._stage_used[stage_id] += budget
        self._stage_inflight[stage_id] += 1

    async def release_stage(self, stage_id, budget):
        self._stage_used[stage_id] -= budget
        self._stage_inflight[stage_id] -= 1

        assert self._stage_used[stage_id] >= 0
        assert self._stage_inflight[stage_id] >= 0

    async def rebalance_stage_capacity(
        self, receiver_id, donor_hint=None
    ):
        return False

    async def return_stage_capacity(
        self, stage_id, force_return=False
    ):
        return False


class FakeExecutor:
    def __init__(self):
        self.unpins = []

    async def unpin(self, raw_request, pin_req_id):
        self.unpins.append(pin_req_id)


def make_context(idx, executor=None, pin_req_id=None):
    return SemContext(
        input=SemanticInput(data=[{
            "role": "user",
            "type": "text",
            "content": f"row {idx}",
        }]),
        state=ExecutionState(
            raw_request=None,
            pin_req_id=pin_req_id,
            executor=executor,
            idx=idx,
        ),
    )


def prepare_scheduler(monkeypatch):
    manager = FakeBudgetManager()

    monkeypatch.setattr(
        KVMemoryManager,
        "get_instance",
        staticmethod(lambda: manager),
    )

    scheduler = AsyncPipelineExecutor()
    scheduler.LOG_SCHEDULER = False

    return manager, scheduler


def test_downstream_block_starts_before_upstream_finishes(monkeypatch):
    """A full downstream block should run while one upstream task is active."""

    async def run():
        manager, scheduler = prepare_scheduler(monkeypatch)

        third_started = asyncio.Event()
        third_finished = asyncio.Event()
        release_third = asyncio.Event()
        downstream_started = asyncio.Event()

        source_op = BlockFilter("source filter", block_size=1)
        downstream_op = BlockFilter("downstream filter", block_size=2)

        source_stage = BlockStage(1, source_op)
        downstream_stage = BlockStage(2, downstream_op)

        # Keep this test focused on the scheduler rather than tokenization.
        source_stage.estimate_budget = lambda task: 10
        downstream_stage.estimate_budget = lambda task: 10

        async def execute_source_block(block):
            contexts = [row.ctx for row in block.rows]

            if contexts[0].state.idx == 2:
                third_started.set()
                await release_third.wait()
                third_finished.set()

            return contexts

        async def execute_downstream_block(block):
            downstream_started.set()
            return [row.ctx for row in block.rows]

        source_op.execute_block = execute_source_block
        downstream_op.execute_block = execute_downstream_block

        contexts = [make_context(i) for i in range(3)]

        runner = asyncio.create_task(
            scheduler.execute_tasks(
                contexts,
                [source_stage, downstream_stage],
            )
        )

        wait_error = None
        overlap_observed = False

        try:
            await asyncio.wait_for(
                downstream_started.wait(),
                timeout=3,
            )

            overlap_observed = (
                third_started.is_set()
                and not third_finished.is_set()
            )
        except Exception as exc:
            wait_error = exc
        finally:
            # Always release the final upstream task so the scheduler exits.
            release_third.set()

        try:
            output, stats = await asyncio.wait_for(
                runner,
                timeout=5,
            )
        except Exception:
            if wait_error is not None:
                raise AssertionError(
                    "Downstream stage did not start while upstream was active"
                ) from wait_error
            raise

        if wait_error is not None:
            raise AssertionError(
                "Timed out waiting for downstream block execution"
            ) from wait_error

        assert overlap_observed, (
            "Downstream block did not overlap with the final upstream task"
        )

        assert len(output) == 3
        assert stats[1]["input"] == 3
        assert stats[2]["input"] == 3

        # Every accepted stage reservation must have been released.
        assert manager._stage_used == {1: 0, 2: 0}
        assert manager._stage_inflight == {1: 0, 2: 0}

    asyncio.run(run())


def test_join_fanout_parent_is_finalized_after_all_descendants(monkeypatch):
    """A parent with two join outputs must be finalized exactly once."""

    async def run():
        manager, scheduler = prepare_scheduler(monkeypatch)

        fake_executor = FakeExecutor()
        parent = make_context(
            1,
            executor=fake_executor,
            pin_req_id="parent-pin",
        )

        child0 = make_context(100)
        child1 = make_context(101)

        source_op = BlockFilter("placeholder source", block_size=1)
        downstream_op = BlockFilter(
            "placeholder downstream",
            block_size=2,
        )

        source_stage = BlockStage(1, source_op)
        downstream_stage = BlockStage(2, downstream_op)

        source_stage.estimate_budget = lambda task: 10
        downstream_stage.estimate_budget = lambda task: 10

        async def produce_join_outputs(task):
            parent_task = task.items[0]

            return BlockStageResult(
                outputs=[
                    (parent_task, [child0, child1])
                ]
            )

        async def execute_downstream_block(block):
            return [row.ctx for row in block.rows]

        # Simulate the output contract of a join without an LLM request.
        source_stage.run_task = produce_join_outputs
        downstream_op.execute_block = execute_downstream_block

        output, _stats = await scheduler.execute_tasks(
            [parent],
            [source_stage, downstream_stage],
        )

        assert len(output) == 2
        assert fake_executor.unpins == ["parent-pin"]
        assert parent.state.pin_req_id is None

        assert manager._stage_used == {1: 0, 2: 0}
        assert manager._stage_inflight == {1: 0, 2: 0}

    asyncio.run(run())

def test_linger_flushes_downstream_while_upstream_is_active(monkeypatch):
    """A partial downstream block must flush while upstream inference runs."""

    async def run():
        manager, scheduler = prepare_scheduler(monkeypatch)

        second_started = asyncio.Event()
        second_finished = asyncio.Event()
        release_second = asyncio.Event()
        downstream_started = asyncio.Event()

        source_op = BlockFilter("source filter", block_size=1)
        downstream_op = BlockFilter("downstream filter", block_size=2)

        source_stage = BlockStage(1, source_op)
        downstream_stage = BlockStage(
            2,
            downstream_op,
            boundary_policy="always_reform",
            linger_ms=50,
        )

        source_stage.estimate_budget = lambda task: 10
        downstream_stage.estimate_budget = lambda task: 10

        async def execute_source_block(block):
            contexts = [row.ctx for row in block.rows]

            if contexts[0].state.idx == 1:
                second_started.set()
                await release_second.wait()
                second_finished.set()

            return contexts

        async def execute_downstream_block(block):
            downstream_started.set()
            return [row.ctx for row in block.rows]

        source_op.execute_block = execute_source_block
        downstream_op.execute_block = execute_downstream_block

        contexts = [make_context(0), make_context(1)]

        runner = asyncio.create_task(
            scheduler.execute_tasks(
                contexts,
                [source_stage, downstream_stage],
            )
        )

        try:
            await asyncio.wait_for(
                downstream_started.wait(),
                timeout=3,
            )

            # The downstream block contains only one row, despite a
            # configured block size of two. Therefore, the linger timer
            # must have triggered its dispatch.
            assert second_started.is_set()
            assert not second_finished.is_set()

        finally:
            release_second.set()

        output, stats = await asyncio.wait_for(runner, timeout=5)

        assert len(output) == 2
        assert stats[1]["input"] == 2
        assert stats[2]["input"] == 2

        assert manager._stage_used == {1: 0, 2: 0}
        assert manager._stage_inflight == {1: 0, 2: 0}

    asyncio.run(run())
