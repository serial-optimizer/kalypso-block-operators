import asyncio
from types import SimpleNamespace

import pytest

from vllm.kalypso.blocks.config import BlockJoinConfig
from vllm.kalypso.blocks.errors import BlockOutputError, BlockSizingError
from vllm.kalypso.blocks.protocol import BlockRuntime
from vllm.kalypso.blocks.types import BlockBatch, BlockEnvelope, BlockRow, JoinTile, RowMessage
from vllm.kalypso.blocks.join_rows import (
    iter_join_calls,
    iter_join_output_batches,
    make_joined_row,
    snapshot_right_contexts,
)
from vllm.kalypso.blocks.types import JoinMatch, JoinTileResult
from vllm.kalypso.sem_ops.block_join import BlockJoin


class FakeExecutor:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def complete_tokens(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            text=self.response,
            request_id="join-request",
            finish_reason="stop",
            usage={"prompt_tokens": 7, "completion_tokens": 4},
        )


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return [1, 2, 3, 4]


def make_tile():
    return JoinTile(
        tile_id="j1-t0",
        operator_position=1,
        left_parent_block_id="b0",
        right_slice_id="j1-s0",
        left_rows=(
            BlockRow(
                "r0",
                (RowMessage("user", "left report"),),
                (RowMessage("user", "left report"),),
            ),
        ),
        right_rows=(
            BlockRow(
                "j1r0",
                (RowMessage("user", "right hypothesis"),),
                (RowMessage("user", "right hypothesis"),),
            ),
            BlockRow(
                "j1r1",
                (RowMessage("user", "second hypothesis"),),
                (RowMessage("user", "second hypothesis"),),
            ),
        ),
    )


def make_join(executor, tokenizer=None):
    config = BlockJoinConfig.model_validate(
        {
            "instruction": "Does left entail right?",
            "right_table": "hypotheses.csv",
            "execution": "block",
        }
    )
    runtime = BlockRuntime(
        executor,
        object(),
        tokenizer=tokenizer or FakeTokenizer(),
        chat_template="served-template",
        max_model_len=8192,
        bytes_per_token=8,
    )
    return BlockJoin(config, 1), runtime


def test_prepare_serializes_both_sides_once_and_reserves_whole_tile_output():
    join, runtime = make_join(FakeExecutor(""))
    call = join.prepare(make_tile(), runtime)
    assert call.prompt_token_ids == (1, 2, 3, 4)
    assert call.max_output_tokens == 256
    assert call.estimated_kv_bytes == (4 + 256) * 8
    assert call.output_regex == r"r0: [01]{2}\n?"
    messages = runtime.tokenizer.messages
    prompt = messages[2]["content"]
    assert "Join predicate: Does left entail right?" in messages[1]["content"]
    assert prompt.count("left report") == 1
    assert prompt.count("right hypothesis") == 1
    assert "LEFT ROW r0" in prompt
    assert "RIGHT ROW j1r1" in prompt
    assert "RIGHT ROW ORDER: [j1r0, j1r1]" in prompt


def test_evaluate_submits_one_call_and_returns_only_positive_pair_ids():
    executor = FakeExecutor("r0: 01")
    join, runtime = make_join(executor)
    call = join.prepare(make_tile(), runtime)
    result = asyncio.run(join.evaluate(call, runtime))
    assert len(executor.calls) == 1
    assert result.matches[0].left_row_id == "r0"
    assert result.matches[0].right_row_id == "j1r1"
    assert result.finish_reason == "stop"
    assert result.usage["completion_tokens"] == 4


def test_malformed_response_returns_no_matches():
    join, runtime = make_join(FakeExecutor("r0: 1"))
    call = join.prepare(make_tile(), runtime)
    with pytest.raises(BlockOutputError):
        asyncio.run(join.evaluate(call, runtime))


def test_tile_pair_cap_and_empty_side_are_handled_before_model_call():
    executor = FakeExecutor("unused")
    join, runtime = make_join(executor)
    tile = make_tile()
    tiny_config = BlockJoinConfig.model_validate(
        {
            "instruction": "join",
            "right_table": "right.csv",
            "execution": "block",
            "block": {"max_pairs": 1},
        }
    )
    with pytest.raises(BlockSizingError, match="max_pairs"):
        BlockJoin(tiny_config, 1).prepare(tile, runtime)

    empty = JoinTile("empty", 1, "b0", "slice", (), tile.right_rows)
    result = asyncio.run(join.evaluate(empty, runtime))
    assert result.matches == ()
    assert executor.calls == []


def test_right_snapshots_get_disjoint_ids_and_keep_duplicate_rows_distinct():
    def context(text, idx):
        return SimpleNamespace(
            input=SimpleNamespace(
                data=[{"role": "user", "content": text}], right_data=[]
            ),
            state=SimpleNamespace(idx=idx),
        )

    rows, context_by_id = snapshot_right_contexts(
        [context("same", 11), context("same", 11)], 2
    )
    assert [row.row_id for row in rows] == ["j2r0", "j2r1"]
    assert rows[0].messages == rows[1].messages
    assert rows[0].original_idx == rows[1].original_idx == 11
    assert context_by_id["j2r0"] is not context_by_id["j2r1"]


def test_lazy_fit_tiling_covers_a_ragged_candidate_domain_once():
    config = BlockJoinConfig.model_validate(
        {
            "instruction": "join",
            "right_table": "right.csv",
            "execution": "block",
            "block": {
                "max_left_rows": 3,
                "max_right_rows": 8,
                "max_pairs": 4,
            },
        }
    )
    join = BlockJoin(config, 1)
    runtime = BlockRuntime(
        FakeExecutor(""),
        object(),
        tokenizer=FakeTokenizer(),
        max_model_len=8192,
        bytes_per_token=8,
    )
    left = tuple(BlockRow(f"r{i}", (RowMessage("user", f"L{i}"),)) for i in range(3))
    right = tuple(
        BlockRow(f"j1r{i}", (RowMessage("user", f"R{i}"),)) for i in range(5)
    )
    batch = BlockBatch(BlockEnvelope("b-left", None, left), (0, 1, 2))
    ids = iter(f"tile-{i}" for i in range(100))
    calls = list(iter_join_calls(batch, right, join, runtime, lambda: next(ids)))
    pairs = [
        (left_row.row_id, right_row.row_id)
        for call in calls
        for left_row in call.tile.left_rows
        for right_row in call.tile.right_rows
    ]
    assert len(pairs) == 15
    assert len(set(pairs)) == 15
    assert set(pairs) == {
        (f"r{left_index}", f"j1r{right_index}")
        for left_index in range(3)
        for right_index in range(5)
    }
    assert all(
        len(call.tile.left_rows) * len(call.tile.right_rows) <= 4
        for call in calls
    )


def test_unfittable_singleton_reports_both_candidate_ids():
    class OversizedTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return list(range(10))

    config = BlockJoinConfig.model_validate(
        {
            "instruction": "join",
            "right_table": "right.csv",
            "execution": "block",
            "block": {"max_prompt_tokens": 1},
        }
    )
    join = BlockJoin(config, 1)
    runtime = BlockRuntime(
        FakeExecutor(""),
        object(),
        tokenizer=OversizedTokenizer(),
        max_model_len=8192,
        bytes_per_token=8,
    )
    tile = make_tile()
    batch = BlockBatch(
        BlockEnvelope("b0", None, tile.left_rows),
        (0,),
    )
    with pytest.raises(BlockSizingError) as error:
        list(iter_join_calls(batch, tile.right_rows, join, runtime, lambda: "tile"))
    assert "r0, j1r0" in str(error.value)


def test_join_output_chunks_preserve_pair_identity_and_canonical_sides():
    source_tile = make_tile()
    tile = JoinTile(
        source_tile.tile_id,
        source_tile.operator_position,
        source_tile.left_parent_block_id,
        source_tile.right_slice_id,
        source_tile.left_rows
        + (BlockRow("r1", (RowMessage("user", "second left"),)),),
        source_tile.right_rows,
    )
    all_matches = tuple(
        JoinMatch(left.row_id, right.row_id)
        for left in tile.left_rows
        for right in tile.right_rows
    )
    output_ids = iter(f"out-{i}" for i in range(10))
    batches = list(
        iter_join_output_batches(
            JoinTileResult(tile, all_matches),
            max_output_rows=3,
            new_block_id=lambda parent: next(output_ids),
        )
    )
    assert [len(batch.active_positions) for batch in batches] == [3, 1]
    joined = [
        row
        for batch in batches
        for row in batch.envelope.rows
    ]
    assert len({row.row_id for row in joined}) == 4
    assert [row.order_key for row in joined] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert all(row.lineage is not None for row in joined)
    assert "LEFT ROW r0" in joined[0].messages[0].content
    assert "RIGHT ROW j1r0" in joined[0].messages[0].content
    assert all(batch.envelope.join_provenance.tile_id == tile.tile_id for batch in batches)
