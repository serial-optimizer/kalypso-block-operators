"""Contract tests for block join/map output parsing.

Run inside the Kalypso repository/virtualenv after copying the module:
    pytest -q tests/test_block_join_map_contract.py
"""

import pytest

from vllm.kalypso.sem_ops.block_join_map import (
    BlockValidationError,
    parse_json_object,
    validate_result_map,
)


def test_parser_accepts_fence_trailing_comma_and_explanation():
    raw = '''```json
    {"R00000000": "mapped text", "R00000001": "another value",}
    ```
    Explanation: both rows were processed.
    '''
    assert parse_json_object(raw) == {
        "R00000000": "mapped text",
        "R00000001": "another value",
    }


def test_join_requires_boolean_result_for_every_pair():
    raw = '{"L00000000_R00000000": true, "L00000000_R00000001": "FALSE",}'
    assert validate_result_map(
        raw,
        ["L00000000_R00000000", "L00000000_R00000001"],
        "boolean",
    ) == {
        "L00000000_R00000000": True,
        "L00000000_R00000001": False,
    }


def test_map_requires_string_result_for_every_row():
    assert validate_result_map(
        '{"R00000000": "A concise summary."}',
        ["R00000000"],
        "text",
    ) == {"R00000000": "A concise summary."}


@pytest.mark.parametrize(
    "raw,expected,kind",
    [
        ('{"R0": "x"}', ["R0", "R1"], "text"),  # missing ID
        ('{"R0": "x", "R1": "y", "R2": "z"}', ["R0", "R1"], "text"),  # invented ID
        ('{"R0": "x", "R0": "y"}', ["R0"], "text"),  # duplicate key
        ('{"R0": 17}', ["R0"], "text"),  # wrong type
        ('{"R0": "yes"}', ["R0"], "boolean"),  # non-Boolean verdict
        ('{"R0": true', ["R0"], "boolean"),  # truncated JSON
    ],
)
def test_invalid_outputs_are_rejected(raw, expected, kind):
    with pytest.raises(BlockValidationError):
        validate_result_map(raw, expected, kind)


def test_block_map_recovers_by_splitting_an_incomplete_block():
    import asyncio
    import json
    from types import SimpleNamespace

    from vllm.kalypso.context import ExecutionState, SemContext, SemanticInput
    from vllm.kalypso.sem_ops.block_join_map import BlockMap, _BlockRow

    class FakeExecutor:
        def __init__(self):
            self.calls = 0

        async def execute(self, raw_request, prompt, max_tokens, pin=False, priority=0, structured_outputs=None):
            self.calls += 1
            content = prompt[-1]["content"]
            marker = "INPUT RECORDS (JSON):\n"
            start = content.index(marker) + len(marker)
            end = content.index("\n\nOPERATION:", start)
            records = json.loads(content[start:end])
            # Simulate an incomplete response for a multi-row block, then valid
            # complete responses once recovery has split it into singleton rows.
            if len(records) > 1:
                text = json.dumps({records[0]["row_id"]: "only first row"})
            else:
                text = json.dumps({records[0]["row_id"]: f"mapped {records[0]['row_id']}"})
            return SimpleNamespace(text=text, finish_reason="stop", request_id="fake")

    async def run():
        executor = FakeExecutor()
        def context(text):
            return SemContext(
                input=SemanticInput(data=[{"role": "user", "type": "text", "content": text}]),
                state=ExecutionState(raw_request=None, executor=executor),
            )

        rows = [
            _BlockRow("R0", "first", 0, ctx=context("first")),
            _BlockRow("R1", "second", 1, ctx=context("second")),
        ]
        op = BlockMap("map each row", max_retries=0, max_tokens=128)
        result = await op._execute_with_recovery(rows)
        assert result == {"R0": "mapped R0", "R1": "mapped R1"}
        assert executor.calls == 3
        assert op.stats["block_splits"] == 1
        assert op.stats["validation_failures"] == 1

    asyncio.run(run())


def test_run_batches_splits_over_budget_blocks_before_scheduling(monkeypatch):
    """Oversized batches should split before entering the scheduler."""
    import asyncio

    from vllm.kalypso.budget import KVMemoryManager
    from vllm.kalypso.sem_ops.block_join_map import (
        BlockMap,
        _BlockBatch,
        _BlockRow,
    )

    class FakeBudgetManager:
        def capacity(self):
            return 100

    manager = FakeBudgetManager()
    monkeypatch.setattr(
        KVMemoryManager, "get_instance", staticmethod(lambda: manager)
    )

    op = BlockMap("map each row", max_retries=0)
    op._estimate_budget = lambda rows: 60 * len(rows)

    captured = {}

    async def fake_execute_tasks(seeds, task_builder, concurrency=100):
        captured["seeds"] = seeds
        return [
            (
                batch.batch_index,
                {row.row_id: f"ok:{row.row_id}" for row in batch.rows},
                None,
            )
            for batch in seeds
        ]

    import sys
    from types import ModuleType

    fake_pipeline_module = ModuleType(
        "vllm.kalypso.execution.pipeline_execution"
    )
    fake_pipeline_module.BlockingExecutor = type(
        "FakeBlockingExecutor",
        (),
        {"execute_tasks": staticmethod(fake_execute_tasks)},
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.kalypso.execution.pipeline_execution",
        fake_pipeline_module,
    )

    rows = [
        _BlockRow("R0", "first", 0),
        _BlockRow("R1", "second", 1),
    ]

    result = asyncio.run(
        op._run_batches([_BlockBatch(batch_index=42, rows=rows)])
    )

    prepared = captured["seeds"]
    assert [len(batch.rows) for batch in prepared] == [1, 1]
    assert [[row.row_id for row in batch.rows] for batch in prepared] == [
        ["R0"],
        ["R1"],
    ]
    assert op.stats["block_splits"] == 1
    assert result == [
        (0, {"R0": "ok:R0"}),
        (1, {"R1": "ok:R1"}),
    ]


def test_run_batches_rejects_single_row_over_budget(monkeypatch):
    """An unschedulable singleton must fail clearly instead of waiting forever."""
    import asyncio

    from vllm.kalypso.budget import KVMemoryManager
    from vllm.kalypso.sem_ops.block_join_map import (
        BlockMap,
        _BlockBatch,
        _BlockRow,
    )

    class FakeBudgetManager:
        def capacity(self):
            return 100

    manager = FakeBudgetManager()
    monkeypatch.setattr(
        KVMemoryManager, "get_instance", staticmethod(lambda: manager)
    )

    op = BlockMap("map each row", max_retries=0)
    op._estimate_budget = lambda rows: 101
    scheduler_called = False

    async def fake_execute_tasks(seeds, task_builder, concurrency=100):
        nonlocal scheduler_called
        scheduler_called = True
        return []

    import sys
    from types import ModuleType

    fake_pipeline_module = ModuleType(
        "vllm.kalypso.execution.pipeline_execution"
    )
    fake_pipeline_module.BlockingExecutor = type(
        "FakeBlockingExecutor",
        (),
        {"execute_tasks": staticmethod(fake_execute_tasks)},
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.kalypso.execution.pipeline_execution",
        fake_pipeline_module,
    )

    batch = _BlockBatch(
        batch_index=0,
        rows=[_BlockRow("R0", "large input", 0)],
    )

    with pytest.raises(MemoryError, match="exceeding manager capacity"):
        asyncio.run(op._run_batches([batch]))

    assert not scheduler_called
    assert op.stats["block_splits"] == 0

def test_block_filter_generates_unique_ids_for_duplicate_source_indices():
    from types import SimpleNamespace

    from vllm.kalypso.sem_ops.block import Block

    contexts = [
        SimpleNamespace(state=SimpleNamespace(idx=7)),
        SimpleNamespace(state=SimpleNamespace(idx=7)),
        SimpleNamespace(state=SimpleNamespace(idx=12)),
    ]

    block = Block.from_contexts(block_id=0, contexts=contexts)

    assert len(set(block.row_ids)) == 3
    assert all(row_id.startswith("R") for row_id in block.row_ids)

    for row, ctx in zip(block.rows, contexts):
        assert row.row_id == ctx.state.block_row_id

    #assert block.row_ids == ("7:0", "7:1", "12:2")


def test_block_filter_prompt_uses_actual_row_ids():
    from types import SimpleNamespace

    from vllm.kalypso.sem_ops.block import Block, BlockFilter

    contexts = [
    SimpleNamespace(
        input=SimpleNamespace(
            data=[{"role": "user", "content": "first row"}]
        ),
        state=SimpleNamespace(idx=7),
    ),
    SimpleNamespace(
        input=SimpleNamespace(
            data=[{"role": "user", "content": "second row"}]
        ),
        state=SimpleNamespace(idx=7),
    ),
]

    block = Block.from_contexts(block_id=0, contexts=contexts)
    op = BlockFilter("Evaluate the condition", block_size=2)

    prompt = op._build_block_prompt(block)
    content = prompt[-1]["content"]

    for row_id in block.row_ids:
        assert row_id in content

    assert '"row_id"' in content
    assert '"context"' in content
    assert content.index("INPUT RECORDS (JSON):") < content.index("OPERATION:")

    """
    assert "'7:0'" in content
    assert "'7:1'" in content
    assert '{"7:0": true, "7:1": true}' in content
    """


def test_block_filter_execute_block_returns_passing_contexts():
    import asyncio
    import json
    from types import SimpleNamespace

    from vllm.kalypso.context import (
        ExecutionState,
        SemContext,
        SemanticInput,
    )
    from vllm.kalypso.sem_ops.block import Block, BlockFilter

    class FakeExecutor:
        async def execute(
            self, raw_request, prompt, max_tokens,
            pin=False, priority=0, structured_outputs=None
        ):
            content = prompt[-1]["content"]
            marker = "INPUT RECORDS (JSON):\n"
            start = content.index(marker) + len(marker)
            end = content.index("\n\nOPERATION:", start)
            records = json.loads(content[start:end])

            return SimpleNamespace(
                text=json.dumps({
                    records[0]["row_id"]: True,
                    records[1]["row_id"]: False,
                }),
                finish_reason="stop",
                request_id="fake",
            )
            """
            return SimpleNamespace(
                text=json.dumps({
                    "7:0": True,
                    "7:1": False,
                }),
                finish_reason="stop",
                request_id="fake",
            )
            """

    async def run():
        executor = FakeExecutor()

        contexts = [
            SemContext(
                input=SemanticInput(
                    data=[{
                        "role": "user",
                        "type": "text",
                        "content": f"row {i}",
                    }]
                ),
                state=ExecutionState(
                    raw_request=None,
                    executor=executor,
                    idx=7,
                ),
            )
            for i in range(2)
        ]

        op = BlockFilter("Evaluate the condition", block_size=2)
        block = Block.from_contexts(0, contexts)

        result = await op.execute_block(block)

        assert result == [contexts[0]]
        assert contexts[0].output[-1] == {
            str(BlockFilter): "true"
        }
        assert contexts[1].output[-1] == {
            str(BlockFilter): "false"
        }
        assert op.stats["validated_rows"] == 2
        assert op.stats["passed_rows"] == 1

    asyncio.run(run())

def test_block_map_can_execute_one_batch_without_blocking_executor():
    import asyncio

    from vllm.kalypso.sem_ops.block_join_map import (
        BlockMap,
        _BlockBatch,
        _BlockRow,
    )

    async def run():
        op = BlockMap("map each row", max_retries=0)

        batch = _BlockBatch(
            batch_index=5,
            rows=[
                _BlockRow("R0", "first", 0),
                _BlockRow("R1", "second", 1),
            ],
        )

        op._estimate_budget = lambda rows: 1234

        assert op.estimate_batch_budget(batch) == 1234

        async def fake_recovery(rows):
            return {
                row.row_id: f"mapped:{row.row_id}"
                for row in rows
            }

        op._execute_with_recovery = fake_recovery

        result = await op.execute_batch(batch)

        assert result == {
            "R0": "mapped:R0",
            "R1": "mapped:R1",
        }
        assert op.stats["blocks_processed"] == 1

    asyncio.run(run())


def test_block_join_builds_and_executes_one_candidate_batch():
    import asyncio

    from vllm.kalypso.context import (
        ExecutionState,
        SemContext,
        SemanticInput,
    )
    from vllm.kalypso.sem_ops.block_join_map import BlockJoin

    def context(text, idx):
        return SemContext(
            input=SemanticInput(data=[{
                "role": "user",
                "type": "text",
                "content": text,
            }]),
            state=ExecutionState(idx=idx),
        )

    async def run():
        left = context("left document", 10)
        right0 = context("candidate zero", 20)
        right1 = context("candidate one", 21)

        op = BlockJoin(
            "Match the left and right records",
            right_table=[right0, right1],
            left_block_size=1,
            right_block_size=2,
            max_retries=0,
        )

        specs = op.build_join_batches([left])

        assert len(specs) == 1
        batch, pair_rows = specs[0]
        assert len(batch.rows) == 2
        assert set(pair_rows) == {
            "L00000000_R00000000",
            "L00000000_R00000001",
        }

        async def fake_execute_batch(batch):
            return {
                "L00000000_R00000000": True,
                "L00000000_R00000001": False,
            }

        op.execute_batch = fake_execute_batch

        joined = await op.execute_join_batch(batch, pair_rows)

        assert len(joined) == 1
        assert joined[0].input.data[-1]["content"] == "candidate zero"
        assert joined[0].output[-1] == {
            str(BlockJoin): {
                "left_row_id": 0,
                "right_row_id": 0,
                "matched": True,
            }
        }
        assert op.stats["rows_processed"] == 2

    asyncio.run(run())

def test_block_stage_accumulates_full_blocks_and_flushes_partial_block(
    monkeypatch,
):
    from types import SimpleNamespace

    from vllm.kalypso.budget import KVMemoryManager

    class FakeBudgetManager:
        bytes_per_token = 16

    monkeypatch.setattr(
        KVMemoryManager,
        "get_instance",
        staticmethod(lambda: FakeBudgetManager()),
    )

    from vllm.kalypso.controller.stage import BlockStage, Task
    from vllm.kalypso.sem_ops.block import BlockFilter

    op = BlockFilter(
        "Evaluate the condition",
        block_size=3,
    )

    stage = BlockStage(
        stage_id=99,
        operator=op,
    )

    contexts = [
        SimpleNamespace(state=SimpleNamespace(idx=i))
        for i in range(4)
    ]

    for ctx in contexts:
        stage.enqueue(Task(ctx=ctx, stage_index=0))

    assert stage.ready_count() == 1
    assert len(stage.peek_task().items) == 3

    assert stage.has_pending_inputs()
    assert len(stage.pending_inputs) == 1

    assert stage.flush_pending()

    assert stage.ready_count() == 2
    assert [
        len(task.items) for task in stage.waiting_tasks
    ] == [3, 1]

    assert not stage.has_pending_inputs()


def test_block_map_assigns_or_reuses_shared_row_ids():
    import asyncio

    from vllm.kalypso.context import ExecutionState, SemContext, SemanticInput
    from vllm.kalypso.sem_ops.block_join_map import BlockMap

    async def run():
        contexts = [
            SemContext(
                input=SemanticInput(data=[{
                    "role": "user",
                    "type": "text",
                    "content": "first clinical note",
                }]),
                state=ExecutionState(idx=10),
            ),
            SemContext(
                input=SemanticInput(data=[{
                    "role": "user",
                    "type": "text",
                    "content": "second clinical note",
                }]),
                state=ExecutionState(idx=11),
            ),
        ]

        # Simulate an ID assigned by an upstream BlockFilter.
        contexts[0].state.block_row_id = "R-filter-10"

        operator = BlockMap(
            "Map each record",
            block_size=2,
            max_retries=0,
        )
        captured = {}

        async def fake_run_batches(batches):
            captured["ids"] = [
                row.row_id
                for batch in batches
                for row in batch.rows
            ]
            return [
                (
                    batch.batch_index,
                    {
                        row.row_id: f"mapped:{row.row_id}"
                        for row in batch.rows
                    },
                )
                for batch in batches
            ]

        operator._run_batches = fake_run_batches
        result = await operator(contexts)

        assert captured["ids"][0] == "R-filter-10"
        assert captured["ids"][1] == contexts[1].state.block_row_id
        assert captured["ids"][1].startswith("R11:")
        assert len(set(captured["ids"])) == 2

        # Map must preserve the incoming context order.
        assert result == contexts
        assert [ctx.state.idx for ctx in result] == [10, 11]

    asyncio.run(run())


def test_filter_and_map_serialize_identical_input_records():
    import json

    from vllm.kalypso.context import ExecutionState, SemContext, SemanticInput
    from vllm.kalypso.sem_ops.block import Block, BlockFilter
    from vllm.kalypso.sem_ops.block_join_map import BlockMap, _BlockRow

    contexts = [
        SemContext(
            input=SemanticInput(data=[{
                "role": "user",
                "type": "text",
                "content": "clinical note A",
            }]),
            state=ExecutionState(idx=10),
        ),
        SemContext(
            input=SemanticInput(data=[{
                "role": "user",
                "type": "text",
                "content": "clinical note B",
            }]),
            state=ExecutionState(idx=11),
        ),
    ]

    filter_block = Block.from_contexts(0, contexts)
    filter_op = BlockFilter("Filter instruction", block_size=2)
    map_op = BlockMap("Map instruction", block_size=2)

    map_rows = [
        _BlockRow(
            row_id=row.row_id,
            payload=map_op._context_text(row.ctx),
            order=index,
            ctx=row.ctx,
        )
        for index, row in enumerate(filter_block.rows)
    ]

    filter_content = filter_op._build_block_prompt(
        filter_block
    )[-1]["content"]

    map_content = map_op._build_prompt(map_rows)[-1]["content"]

    def extract_records(content):
        marker = "INPUT RECORDS (JSON):\n"
        start = content.index(marker) + len(marker)
        end = content.index("\n\nOPERATION:", start)
        return json.loads(content[start:end])

    filter_records = extract_records(filter_content)
    map_records = extract_records(map_content)

    assert filter_records == map_records
    assert [record["row_id"] for record in filter_records] == list(
        filter_block.row_ids
    )
    assert [record["context"] for record in filter_records] == [
        map_op._context_text(ctx) for ctx in contexts
    ]
