import pytest
from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.context import (
    ExecutionState,
    SemContext,
    SemanticInput,
)
from vllm.kalypso.controller.plan import SemanticPlan
from vllm.kalypso.controller.stage import BlockStage
from vllm.kalypso.sem_ops import OpBehavior, OpName


class FakeBudgetManager:
    bytes_per_token = 1

    def __init__(self):
        self.registered = {}

    def capacity(self):
        return 1_000_000

    def apply_chat_template(self, prompt):
        return str(prompt)

    def token_length(self, text):
        return 64

    def register_stage(
        self,
        stage_id,
        fraction,
        min_fraction=0.0,
        max_fraction=1.0,
        min_capacity_bytes=0,
    ):
        self.registered[stage_id] = {
            "fraction": fraction,
            "min_fraction": min_fraction,
            "max_fraction": max_fraction,
            "min_capacity_bytes": min_capacity_bytes,
        }


def make_context():
    return SemContext(
        input=SemanticInput(data=[{
            "role": "user",
            "type": "text",
            "content": "A sample input row.",
        }]),
        state=ExecutionState(idx=7),
    )


def make_plan_builder():
    # parse_ops() and build() do not need the constructor's executor.
    builder = object.__new__(SemanticPlan)
    builder.virtual_pinning = True
    return builder


def test_block_operators_remain_materialized_by_default():
    builder = make_plan_builder()

    physical = builder.parse_ops([
        {
            "op": OpName.BLOCK_FILTER,
            "args": {
                "prompt": "Check this condition",
                "block_size": 4,
            },
        },
        {
            "op": OpName.BLOCK_MAP,
            "args": {
                "prompt": "Summarize this row",
                "block_size": 4,
            },
        },
    ])

    assert len(physical) == 2
    assert all(
        op.behavior == OpBehavior.BLOCKING
        for op in physical
    )


def test_streaming_flag_changes_block_operator_behavior():
    builder = make_plan_builder()

    physical = builder.parse_ops([
        {
            "op": OpName.BLOCK_FILTER,
            "args": {
                "prompt": "Check this condition",
                "block_size": 4,
                "streaming": True,
            },
        },
        {
            "op": OpName.BLOCK_MAP,
            "args": {
                "prompt": "Summarize this row",
                "block_size": 4,
                "streaming": True,
            },
        },
    ])

    assert len(physical) == 2
    assert all(
        op.behavior == OpBehavior.BLOCK_STREAMING
        for op in physical
    )


def test_streaming_operators_are_placed_in_one_async_pipeline(monkeypatch):
    manager = FakeBudgetManager()

    monkeypatch.setattr(
        KVMemoryManager,
        "get_instance",
        staticmethod(lambda: manager),
    )

    builder = make_plan_builder()

    physical = builder.parse_ops([
        {
            "op": OpName.BLOCK_FILTER,
            "args": {
                "prompt": "Check this condition",
                "block_size": 2,
                "streaming": True,
            },
        },
        {
            "op": OpName.BLOCK_MAP,
            "args": {
                "prompt": "Summarize this row",
                "block_size": 2,
                "streaming": True,
            },
        },
    ])

    plan = builder.build(
        [make_context(), make_context()],
        physical,
    )

    assert len(plan) == 1
    assert isinstance(plan[0], list)
    assert len(plan[0]) == 2

    assert all(isinstance(stage, BlockStage) for stage in plan[0])

    assert plan[0][0].stage_id == 1
    assert plan[0][1].stage_id == 2

    assert plan[0][0].operator is physical[0]
    assert plan[0][1].operator is physical[1]

    assert set(manager.registered) == {1, 2}


def test_streaming_filter_map_end_to_end(monkeypatch):
    """Exercise planner, block stages, scheduler, and operator execution."""
    import asyncio
    import json
    import re
    from types import SimpleNamespace

    from vllm.kalypso.budget import KVMemoryManager
    from vllm.kalypso.context import (
        ExecutionState,
        SemContext,
        SemanticInput,
    )
    from vllm.kalypso.controller.plan import SemanticPlan
    from vllm.kalypso.controller.stage import BlockStage
    from vllm.kalypso.sem_ops import OpName

    class RuntimeBudgetManager:
        bytes_per_token = 1

        def __init__(self):
            self._capacity = 1_000_000
            self._stage_capacity = {}
            self._stage_min_capacity = {}
            self._stage_max_capacity = {}
            self._stage_used = {}
            self._stage_inflight = {}

        def capacity(self):
            return self._capacity

        def token_length(self, text):
            return max(1, len(str(text)) // 4)

        def apply_chat_template(self, prompt):
            return str(prompt)

        def register_stage(
            self,
            stage_id,
            fraction,
            min_fraction=0.0,
            max_fraction=1.0,
            min_capacity_bytes=0,
        ):
            self._stage_capacity[stage_id] = int(
                self._capacity * fraction
            )
            self._stage_min_capacity[stage_id] = min_capacity_bytes
            self._stage_max_capacity[stage_id] = int(
                self._capacity * max_fraction
            )
            self._stage_used[stage_id] = 0
            self._stage_inflight[stage_id] = 0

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

    class FakeLLMExecutor:
        def __init__(self):
            self.calls = []

        async def execute(
            self,
            raw_request,
            prompt,
            max_tokens,
            pin=False,
            priority=0,
            structured_outputs=None,
        ):
            content = prompt[-1]["content"]
            self.calls.append(content)
            """
            if "FILTER CONDITION:" in content:
                match = re.search(
                    r"Allowed Keys: \[(.*?)\]",
                    content,
                    re.DOTALL,
                )
                assert match, "Could not find BlockFilter allowed IDs"

                row_ids = re.findall(
                    r"'([^']+)'",
                    match.group(1),
                )

                result = {
                    row_id: True for row_id in row_ids
                }

            else:
                marker = "INPUT RECORDS (JSON):\n"
                start = content.index(marker) + len(marker)
                end = content.index("\n\nOPERATION:", start)

                records = json.loads(content[start:end])

                result = {
                    row["row_id"]: f"mapped:{row['row_id']}"
                    for row in records
                }
            """

            marker = "INPUT RECORDS (JSON):\n"
            start = content.index(marker) + len(marker)
            end = content.index("\n\nOPERATION:", start)

            records = json.loads(content[start:end])

            if "OPERATION: BLOCK SEMANTIC FILTER" in content:
                result = {
                    row["row_id"]: True
                    for row in records
                }
            else:
                result = {
                    row["row_id"]: f"mapped:{row['row_id']}"
                    for row in records
                }

            return SimpleNamespace(
                text=json.dumps(result),
                finish_reason="stop",
                request_id=f"fake-{len(self.calls)}",
            )

    async def run():
        manager = RuntimeBudgetManager()

        monkeypatch.setattr(
            KVMemoryManager,
            "get_instance",
            staticmethod(lambda: manager),
        )

        llm_executor = FakeLLMExecutor()

        contexts = [
            SemContext(
                input=SemanticInput(data=[{
                    "role": "user",
                    "type": "text",
                    "content": f"document {idx}",
                }]),
                state=ExecutionState(
                    raw_request=None,
                    executor=llm_executor,
                    idx=idx,
                ),
            )
            for idx in range(3)
        ]

        builder = SemanticPlan(executor=None)
        builder.plan_executor.pipeline_executor.LOG_SCHEDULER = False

        physical = builder.parse_ops([
            {
                "op": OpName.BLOCK_FILTER,
                "args": {
                    "prompt": "Does this document satisfy the condition?",
                    "block_size": 2,
                    "streaming": True,
                },
            },
            {
                "op": OpName.BLOCK_MAP,
                "args": {
                    "prompt": "Summarize this document.",
                    "block_size": 2,
                    "max_tokens": 128,
                    "max_retries": 0,
                    "streaming": True,
                },
            },
        ])

        plan = builder.build(contexts, physical)

        assert len(plan) == 1
        assert len(plan[0]) == 2
        assert all(isinstance(stage, BlockStage) for stage in plan[0])

        output, stage_stats = await builder.plan_executor.execute(
            contexts,
            plan,
        )

        assert len(output) == 3

        for ctx in output:
            assert ctx.input.data[-1]["content"].startswith("mapped:")
            assert ctx.output[-1][
                str(physical[1].__class__)
            ].startswith("mapped:")

        # Two LLM requests per operator: one block of 2 and one of 1.
        assert physical[0].stats["llm_calls"] == 2
        assert physical[0].stats["validated_rows"] == 3
        assert physical[1].stats["blocks_processed"] == 2
        assert physical[1].stats["rows_processed"] == 3

        assert len(llm_executor.calls) == 4

        # Stage reservations should all be released at completion.
        assert manager._stage_used == {1: 0, 2: 0}
        assert manager._stage_inflight == {1: 0, 2: 0}

        assert len(stage_stats) == 1
        assert stage_stats[0][1]["input"] == 3
        assert stage_stats[0][2]["input"] == 3

    asyncio.run(run())


def test_streaming_filter_join_filter_end_to_end(monkeypatch):
    """Exercise a three-stage streaming filter-join-filter pipeline."""
    import asyncio
    import json
    import re
    from types import SimpleNamespace

    from vllm.kalypso.budget import KVMemoryManager
    from vllm.kalypso.context import (
        ExecutionState,
        SemContext,
        SemanticInput,
    )
    from vllm.kalypso.controller.plan import SemanticPlan
    from vllm.kalypso.controller.stage import BlockStage
    from vllm.kalypso.sem_ops import OpBehavior
    from vllm.kalypso.sem_ops.block import BlockFilter
    from vllm.kalypso.sem_ops.block_join_map import BlockJoin

    class RuntimeBudgetManager:
        bytes_per_token = 1

        def __init__(self):
            self._capacity = 1_000_000
            self._stage_capacity = {}
            self._stage_min_capacity = {}
            self._stage_max_capacity = {}
            self._stage_used = {}
            self._stage_inflight = {}

        def capacity(self):
            return self._capacity

        def token_length(self, text):
            return max(1, len(str(text)) // 4)

        def apply_chat_template(self, prompt):
            return str(prompt)

        def register_stage(
            self,
            stage_id,
            fraction,
            min_fraction=0.0,
            max_fraction=1.0,
            min_capacity_bytes=0,
        ):
            self._stage_capacity[stage_id] = int(
                self._capacity * fraction
            )
            self._stage_min_capacity[stage_id] = min_capacity_bytes
            self._stage_max_capacity[stage_id] = int(
                self._capacity * max_fraction
            )
            self._stage_used[stage_id] = 0
            self._stage_inflight[stage_id] = 0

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

    class FakeLLMExecutor:
        def __init__(self):
            self.calls = []

        async def execute(
            self,
            raw_request,
            prompt,
            max_tokens,
            pin=False,
            priority=0,
            structured_outputs=None,
        ):
            content = prompt[-1]["content"]
            self.calls.append({
                "content": content,
                "structured_outputs": structured_outputs,
            })

            if structured_outputs is not None:
                schema = structured_outputs["json"]
                row_ids = list(schema["properties"])
                result = {
                    row_id: True for row_id in row_ids
                }

            else:
                match = re.search(
                    r"Allowed Keys: \[(.*?)\]",
                    content,
                    re.DOTALL,
                )
                assert match, "BlockFilter allowed IDs missing"

                row_ids = re.findall(
                    r"'([^']+)'",
                    match.group(1),
                )
                result = {
                    row_id: True for row_id in row_ids
                }

            return SimpleNamespace(
                text=json.dumps(result),
                finish_reason="stop",
                request_id=f"fake-{len(self.calls)}",
            )

    async def run():
        manager = RuntimeBudgetManager()

        monkeypatch.setattr(
            KVMemoryManager,
            "get_instance",
            staticmethod(lambda: manager),
        )

        llm_executor = FakeLLMExecutor()

        def make_context(text, idx):
            return SemContext(
                input=SemanticInput(data=[{
                    "role": "user",
                    "type": "text",
                    "content": text,
                }]),
                state=ExecutionState(
                    raw_request=None,
                    executor=llm_executor,
                    idx=idx,
                ),
            )

        left_contexts = [
            make_context(f"left document {i}", i)
            for i in range(3)
        ]

        right_contexts = [
            make_context(f"right document {i}", 100 + i)
            for i in range(3)
        ]

        filter_before = BlockFilter(
            "Keep records satisfying the filter",
            block_size=2,
        )

        semantic_join = BlockJoin(
            "Determine whether the left and right records match",
            right_table=right_contexts,
            left_block_size=2,
            right_block_size=2,
            max_tokens=128,
            max_retries=0,
        )

        filter_after = BlockFilter(
            "Keep records satisfying the final filter",
            block_size=2,
        )

        for operator in (
            filter_before,
            semantic_join,
            filter_after,
        ):
            operator.behavior = OpBehavior.BLOCK_STREAMING

        builder = SemanticPlan(executor=None)
        builder.plan_executor.pipeline_executor.LOG_SCHEDULER = False

        physical_ops = [
            filter_before,
            semantic_join,
            filter_after,
        ]

        plan = builder.build(left_contexts, physical_ops)

        assert len(plan) == 1
        assert len(plan[0]) == 3
        assert all(
            isinstance(stage, BlockStage)
            for stage in plan[0]
        )

        output, stage_stats = await builder.plan_executor.execute(
            left_contexts,
            plan,
        )

        # All 3 x 3 candidate pairs match in the fake executor.
        assert len(output) == 9

        # Validate each result is a joined context.
        for ctx in output:
            assert len(ctx.input.data) >= 2
            assert ctx.output[-1] == {
                str(BlockFilter): "true"
            }

        # First filter: two left-side input blocks.
        assert filter_before.stats["llm_calls"] == 2
        assert filter_before.stats["validated_rows"] == 3

        # Join: two left blocks, each evaluated against two right blocks.
        assert semantic_join.stats["blocks_processed"] == 4
        assert semantic_join.stats["rows_processed"] == 9

        # Final filter: ceil(9 / 2) requests.
        assert filter_after.stats["llm_calls"] == 5
        assert filter_after.stats["validated_rows"] == 9

        # Total LLM calls: 2 + 4 + 5.
        assert len(llm_executor.calls) == 11

        # Check the scheduler's row counts.
        assert len(stage_stats) == 1
        assert stage_stats[0][1]["input"] == 3
        assert stage_stats[0][1]["output"] == 3
        assert stage_stats[0][2]["input"] == 3
        assert stage_stats[0][2]["output"] == 9
        assert stage_stats[0][3]["input"] == 9
        assert stage_stats[0][3]["output"] == 9

        # No stage reservations should remain after completion.
        assert manager._stage_used == {
            1: 0,
            2: 0,
            3: 0,
        }
        assert manager._stage_inflight == {
            1: 0,
            2: 0,
            3: 0,
        }

    asyncio.run(run())


def test_fixed_policy_preserves_underfilled_parent_groups(monkeypatch):
    from vllm.kalypso.budget import KVMemoryManager
    from vllm.kalypso.controller.stage import BlockStage, Task
    from vllm.kalypso.sem_ops.block import BlockFilter

    monkeypatch.setattr(
        KVMemoryManager,
        "get_instance",
        staticmethod(lambda: FakeBudgetManager()),
    )

    stage = BlockStage(
        1,
        BlockFilter("filter", block_size=4),
        boundary_policy="fixed",
    )

    first_group = [
        Task(ctx=make_context(), stage_index=0)
        for _ in range(3)
    ]
    second_group = [
        Task(ctx=make_context(), stage_index=0)
        for _ in range(2)
    ]

    stage.enqueue_group(first_group)
    stage.enqueue_group(second_group)

    assert stage.ready_count() == 2
    assert [
        len(task.items) for task in stage.waiting_tasks
    ] == [3, 2]

    assert stage.stats["preserved_groups"] == 2
    assert stage.stats["reformed_groups"] == 0
    assert stage.stats["underfilled_blocks"] == 2


def test_always_reform_combines_survivors_across_parent_groups(monkeypatch):
    from vllm.kalypso.budget import KVMemoryManager
    from vllm.kalypso.controller.stage import BlockStage, Task
    from vllm.kalypso.sem_ops.block import BlockFilter

    monkeypatch.setattr(
        KVMemoryManager,
        "get_instance",
        staticmethod(lambda: FakeBudgetManager()),
    )

    stage = BlockStage(
        1,
        BlockFilter("filter", block_size=4),
        boundary_policy="always_reform",
    )

    first_group = [
        Task(ctx=make_context(), stage_index=0)
        for _ in range(2)
    ]
    second_group = [
        Task(ctx=make_context(), stage_index=0)
        for _ in range(2)
    ]

    stage.enqueue_group(first_group)
    assert stage.ready_count() == 0
    assert len(stage.pending_inputs) == 2

    stage.enqueue_group(second_group)

    assert stage.ready_count() == 1
    assert len(stage.peek_task().items) == 4
    assert stage.stats["reformed_groups"] == 2
    assert stage.stats["preserved_groups"] == 0

    stage.enqueue_group([
        Task(ctx=make_context(), stage_index=0)
    ])
    assert stage.flush_pending()

    assert [
        len(task.items) for task in stage.waiting_tasks
    ] == [4, 1]


def test_threshold_reform_preserves_dense_and_reforms_sparse_groups(
    monkeypatch,
):
    from vllm.kalypso.budget import KVMemoryManager
    from vllm.kalypso.controller.stage import BlockStage, Task
    from vllm.kalypso.sem_ops.block import BlockFilter

    monkeypatch.setattr(
        KVMemoryManager,
        "get_instance",
        staticmethod(lambda: FakeBudgetManager()),
    )

    stage = BlockStage(
        1,
        BlockFilter("filter", block_size=4),
        boundary_policy="threshold_reform",
        reform_threshold=0.75,
    )

    sparse_group = [
        Task(ctx=make_context(), stage_index=0)
        for _ in range(2)
    ]
    dense_group = [
        Task(ctx=make_context(), stage_index=0)
        for _ in range(3)
    ]

    stage.enqueue_group(sparse_group)

    # Occupancy 2/4 is below 0.75; hold it for re-forming.
    assert stage.ready_count() == 0
    assert len(stage.pending_inputs) == 2

    stage.enqueue_group(dense_group)

    # The sparse group is flushed separately; the dense group preserves
    # its own parent boundary.
    assert stage.ready_count() == 2
    assert [
        len(task.items) for task in stage.waiting_tasks
    ] == [2, 3]

    assert stage.stats["reformed_groups"] == 1
    assert stage.stats["preserved_groups"] == 1


def test_boundary_policies_under_filter_selectivity(monkeypatch):
    """Compare block regrouping after four upstream filter outputs."""
    from types import SimpleNamespace

    from vllm.kalypso.budget import KVMemoryManager
    from vllm.kalypso.controller.stage import BlockStage, Task
    from vllm.kalypso.sem_ops.block import BlockFilter

    class FakeStageBudgetManager:
        bytes_per_token = 1

    monkeypatch.setattr(
        KVMemoryManager,
        "get_instance",
        staticmethod(lambda: FakeStageBudgetManager()),
    )

    survivor_counts = [2, 2, 8, 8]

    expected = {
        "fixed": [2, 2, 8, 8],
        "always_reform": [10, 10],
        "threshold_reform": [4, 8, 8],
    }

    expected_occupancy = {
        "fixed": 0.50,
        "always_reform": 1.00,
        "threshold_reform": 20 / 30,
    }

    for policy in (
        "fixed",
        "always_reform",
        "threshold_reform",
    ):
        stage = BlockStage(
            stage_id=1,
            operator=BlockFilter("filter", block_size=10),
            boundary_policy=policy,
            reform_threshold=0.75,
        )

        for group_index, survivor_count in enumerate(survivor_counts):
            group = [
                Task(
                    ctx=SimpleNamespace(
                        state=SimpleNamespace(
                            idx=group_index * 100 + row_index
                        )
                    ),
                    stage_index=0,
                )
                for row_index in range(survivor_count)
            ]
            stage.enqueue_group(group)

        stage.flush_pending()

        observed_sizes = [
            len(block_task.items)
            for block_task in stage.waiting_tasks
        ]

        diagnostics = stage.diagnostics()

        assert observed_sizes == expected[policy]
        assert diagnostics["block_sizes"] == expected[policy]
        assert diagnostics["input_rows"] == 20
        assert diagnostics["blocks_emitted"] == len(expected[policy])
        assert diagnostics["average_occupancy"] == pytest.approx(
            expected_occupancy[policy]
        )

    # Group-level accounting differs according to policy.
    assert stage.stats["reformed_groups"] == 2
