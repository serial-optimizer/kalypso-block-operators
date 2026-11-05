import asyncio
from types import SimpleNamespace

import pytest

from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.controller.stage import BlockStage, Task
from vllm.kalypso.sem_ops.block import Block, BlockFilter
from vllm.kalypso.sem_ops.block_ordering import BM25Index


class FakeTokenizerManager:
    bytes_per_token = 1

    def token_length(self, text):
        return len(str(text))


def make_context(idx, text, probability=None):
    return SimpleNamespace(
        input=SimpleNamespace(
            data=[{"role": "user", "content": text}],
            right_data=[],
        ),
        output=[],
        state=SimpleNamespace(
            idx=idx,
            survival_probability=probability,
            stage_id=-1,
        ),
    )


def prepare_manager(monkeypatch):
    manager = FakeTokenizerManager()
    monkeypatch.setattr(
        KVMemoryManager,
        "get_instance",
        staticmethod(lambda: manager),
    )
    return manager


def make_block(contexts):
    return Block.from_contexts(0, contexts)


def test_survival_probability_descending(monkeypatch):
    prepare_manager(monkeypatch)

    contexts = [
        make_context(1, "first", 0.5),
        make_context(2, "second", 0.1),
        make_context(3, "third", 0.9),
    ]

    operator = BlockFilter(
        "Filter",
        block_size=3,
        ordering_strategy="survival_probability",
    )

    ordered = operator._order_block(make_block(contexts))

    assert [row.ctx.state.idx for row in ordered.rows] == [3, 1, 2]


def test_expected_prefix_strategy(monkeypatch):
    prepare_manager(monkeypatch)

    contexts = [
        make_context(1, "A" * 20, 0.5),  # 20
        make_context(2, "B" * 10, 0.1),  # 1.11
        make_context(3, "C" * 30, 1.0),  # infinity
    ]

    operator = BlockFilter(
        "Filter",
        block_size=3,
        ordering_strategy="expected_prefix",
    )

    ordered = operator._order_block(make_block(contexts))

    assert [row.ctx.state.idx for row in ordered.rows] == [3, 1, 2]
    assert operator.stats["ordering_changed_blocks"] == 1


def test_expected_prefix_zero_and_missing_probability(monkeypatch):
    prepare_manager(monkeypatch)

    contexts = [
        make_context(1, "zero", 0.0),
        make_context(2, "fallback!", None),
        make_context(3, "certain!", 1.0),
    ]

    operator = BlockFilter(
        "Filter",
        block_size=3,
        ordering_strategy="expected_prefix",
        ordering_fallback_probability=0.5,
    )

    ordered = operator._order_block(make_block(contexts))

    assert [row.ctx.state.idx for row in ordered.rows] == [3, 2, 1]
    assert operator.stats["ordering_fallback_probabilities"] == 1
    assert operator.stats["ordering_zero_probability_rows"] == 1


def test_equal_scores_preserve_original_order(monkeypatch):
    prepare_manager(monkeypatch)

    contexts = [
        make_context(1, "same", 0.5),
        make_context(2, "same", 0.5),
        make_context(3, "same", 0.5),
    ]

    operator = BlockFilter(
        "Filter",
        block_size=3,
        ordering_strategy="expected_prefix",
    )

    ordered = operator._order_block(make_block(contexts))

    assert [row.ctx.state.idx for row in ordered.rows] == [1, 2, 3]


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_probability_is_rejected(monkeypatch, probability):
    prepare_manager(monkeypatch)

    operator = BlockFilter(
        "Filter",
        block_size=1,
        ordering_strategy="expected_prefix",
    )

    block = make_block([
        make_context(1, "document", probability)
    ])

    with pytest.raises(ValueError, match="survival_probability"):
        operator._order_block(block)


def test_none_strategy_preserves_original_order(monkeypatch):
    prepare_manager(monkeypatch)

    contexts = [
        make_context(1, "short", 0.1),
        make_context(2, "much longer document", 0.9),
    ]

    operator = BlockFilter(
        "Filter",
        block_size=2,
        ordering_strategy="none",
    )

    block = make_block(contexts)
    ordered = operator._order_block(block)

    assert ordered is block
    assert [row.ctx.state.idx for row in ordered.rows] == [1, 2]


def test_legacy_boolean_maps_to_expected_prefix(monkeypatch):
    prepare_manager(monkeypatch)

    operator = BlockFilter(
        "Filter",
        block_size=2,
        survival_aware_ordering=True,
    )

    assert operator.ordering_strategy == "expected_prefix"


def test_block_stage_preserves_filter_survivor_order(monkeypatch):
    prepare_manager(monkeypatch)

    async def run():
        contexts = [
            make_context(1, "first", 0.5),
            make_context(2, "second", 0.1),
            make_context(3, "third", 0.9),
        ]

        operator = BlockFilter(
            "Filter",
            block_size=3,
            ordering_strategy="survival_probability",
        )

        stage = BlockStage(
            stage_id=1,
            operator=operator,
        )

        async def fake_execute_block(block):
            return [contexts[2], contexts[0]]

        operator.execute_block = fake_execute_block

        task = SimpleNamespace(
            items=tuple(
                Task(ctx=ctx, stage_index=0)
                for ctx in contexts
            ),
            block_id=0,
        )

        result = await stage.run_task(task)

        forwarded = [
            parent_task.ctx
            for parent_task, child_contexts in result.outputs
            if child_contexts
        ]

        assert forwarded == [contexts[2], contexts[0]]

    asyncio.run(run())


def attach_bm25_score(ctx, position, score):
    scores = getattr(ctx.state, "bm25_scores", None)
    if scores is None:
        scores = {}
        ctx.state.bm25_scores = scores
    scores[position] = score


def test_bm25_orders_by_filter_specific_score(monkeypatch):
    contexts = [
        make_context(1, "first"),
        make_context(2, "second"),
        make_context(3, "third"),
    ]

    # Scores for operator position 8 must not influence operator 4.
    attach_bm25_score(contexts[0], 4, 0.5)
    attach_bm25_score(contexts[0], 8, 100.0)
    attach_bm25_score(contexts[1], 4, 1.5)
    attach_bm25_score(contexts[1], 8, 0.0)
    attach_bm25_score(contexts[2], 4, 1.5)
    attach_bm25_score(contexts[2], 8, 200.0)

    operator = BlockFilter(
        "Filter",
        block_size=3,
        position=4,
        ordering_strategy="bm25",
    )

    ordered = operator._order_block(make_block(contexts))

    # Equal scores retain their original relative order.
    assert [row.ctx.state.idx for row in ordered.rows] == [2, 3, 1]
    assert operator.stats["ordering_bm25_missing_scores"] == 0
    assert operator.stats["ordering_bm25_zero_scores"] == 0
    assert operator.stats["ordering_changed_blocks"] == 1


def test_length_weighted_bm25_can_change_plain_bm25_order(monkeypatch):
    manager = prepare_manager(monkeypatch)

    short = make_context(1, "x")
    long = make_context(2, "y" * 500)

    attach_bm25_score(short, 4, 2.0)
    attach_bm25_score(long, 4, 1.0)

    plain_operator = BlockFilter(
        "Filter",
        block_size=2,
        position=4,
        ordering_strategy="bm25",
    )
    weighted_operator = BlockFilter(
        "Filter",
        block_size=2,
        position=4,
        ordering_strategy="length_weighted_bm25",
    )

    contexts = [short, long]
    plain_order = plain_operator._order_block(make_block(contexts))
    weighted_order = weighted_operator._order_block(make_block(contexts))

    assert [row.ctx.state.idx for row in plain_order.rows] == [1, 2]

    short_length = manager.token_length(
        weighted_operator._context_text(short)
    )
    long_length = manager.token_length(
        weighted_operator._context_text(long)
    )
    assert long_length > 2 * short_length

    assert [row.ctx.state.idx for row in weighted_order.rows] == [2, 1]


def test_bm25_missing_and_zero_scores_are_counted(monkeypatch):
    contexts = [
        make_context(1, "missing score"),
        make_context(2, "zero score"),
        make_context(3, "positive score"),
    ]

    attach_bm25_score(contexts[1], 4, 0.0)
    attach_bm25_score(contexts[2], 4, 1.0)

    operator = BlockFilter(
        "Filter",
        block_size=3,
        position=4,
        ordering_strategy="bm25",
    )

    ordered = operator._order_block(make_block(contexts))

    assert [row.ctx.state.idx for row in ordered.rows] == [3, 1, 2]
    assert operator.stats["ordering_bm25_missing_scores"] == 1
    # The missing score defaults to zero and is counted as zero too.
    assert operator.stats["ordering_bm25_zero_scores"] == 2


@pytest.mark.parametrize(
    "score",
    [-0.1, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_bm25_score_is_rejected(monkeypatch, score):
    context = make_context(1, "document")
    attach_bm25_score(context, 4, score)

    operator = BlockFilter(
        "Filter",
        block_size=1,
        position=4,
        ordering_strategy="bm25",
    )

    with pytest.raises(ValueError, match="BM25 score"):
        operator._order_block(make_block([context]))


def test_bm25_index_scores_relevant_documents():
    documents = [
        "The patient was treated with antibiotics for a bacterial infection.",
        "The patient underwent surgery for a fractured femur.",
        "The patient received antibiotics for a respiratory infection.",
    ]

    index = BM25Index(documents)
    scores = index.score_all("antibiotics bacterial infection")

    assert len(scores) == 3
    assert scores[0] > scores[2] > scores[1]
    assert index.score("antibiotics bacterial infection", 0) == scores[0]


def test_bm25_index_handles_empty_query_and_corpus():
    index = BM25Index(["first document", "second document"])

    assert index.score_all("") == [0.0, 0.0]
    assert BM25Index([]).score_all("anything") == []
