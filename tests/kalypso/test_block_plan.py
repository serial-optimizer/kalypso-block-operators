import pytest

from vllm.kalypso.blocks.errors import BlockConfigurationError
from vllm.kalypso.controller.block_plan import compile_block_plan, compile_block_filter_plan
from vllm.kalypso.controller.plan import SemanticPlan


def block_filter(prompt="keep the row"):
    return {"op": "sem_filter", "args": {"prompt": prompt, "execution": "block"}}


def test_tuple_plan_is_left_for_existing_planner():
    assert compile_block_filter_plan(
        [{"op": "sem_filter", "args": {"prompt": "keep the row"}}],
        blocking=False,
    ) is None


def test_tuple_join_without_block_opt_in_remains_on_legacy_path():
    assert compile_block_filter_plan(
        [{"op": "join", "args": {"instruction": "join", "right_table": "r.csv"}}],
        blocking=False,
    ) is None


def test_block_filters_compile_as_a_separate_plan_before_tuple_lowering():
    plan = compile_block_filter_plan(
        [block_filter(), block_filter("keep only recent rows")],
        blocking=False,
    )

    assert plan is not None
    assert [operator.position for operator in plan.operators] == [0, 1]


def test_map_only_and_filter_map_plans_compile_in_logical_order():
    map_op = {"op": "sem_map", "args": {"prompt": "map row", "execution": "block"}}
    filter_op = block_filter()
    map_plan = compile_block_plan([map_op], blocking=False)
    chain = compile_block_plan([filter_op, map_op, map_op], blocking=False)
    assert [type(operator).__name__ for operator in map_plan.operators] == ["BlockMap"]
    assert [type(operator).__name__ for operator in chain.operators] == [
        "BlockFilter",
        "BlockMap",
        "BlockMap",
    ]


def test_join_only_and_unary_neighbors_compile_as_one_block_plan():
    join = {
        "op": "join",
        "args": {
            "instruction": "does the left entail the right?",
            "right_table": "hypotheses.csv",
            "execution": "block",
        },
    }
    map_op = {"op": "sem_map", "args": {"prompt": "explain", "execution": "block"}}
    join_only = compile_block_plan([join], blocking=False)
    chain = compile_block_plan([block_filter(), join, map_op], blocking=False)
    assert [type(operator).__name__ for operator in join_only.operators] == ["BlockJoin"]
    assert [type(operator).__name__ for operator in chain.operators] == [
        "BlockFilter",
        "BlockJoin",
        "BlockMap",
    ]


@pytest.mark.parametrize(
    "ops,blocking",
    [
        ([{"op": "join", "args": {"instruction": "join", "right_table": "r.csv", "execution": "block"}}] * 2, False),
        ([{"op": "join", "args": {"instruction": "join", "right_table": "r.csv", "execution": "block", "icp": False}}], False),
        ([{"op": "join", "args": {"instruction": "join", "right_table": "r.csv", "execution": "block"}}], True),
        ([block_filter(), {"op": "join", "args": {"instruction": "join", "right_table": "r.csv"}}], False),
    ],
)
def test_invalid_block_join_shapes_fail_before_lowering(ops, blocking):
    with pytest.raises(BlockConfigurationError):
        compile_block_plan(ops, blocking=blocking)


def test_block_join_relation_path_validation_is_explicit(tmp_path):
    csv_path = tmp_path / "right.csv"
    csv_path.write_text("data\nright\n", encoding="utf-8")
    wrong_path = tmp_path / "wrong.txt"
    wrong_path.write_text("right", encoding="utf-8")
    SemanticPlan._validate_block_relation_path(csv_path, 2)
    SemanticPlan._validate_block_relation_path(tmp_path, 2)
    with pytest.raises(BlockConfigurationError, match="CSV, JSON"):
        SemanticPlan._validate_block_relation_path(wrong_path, 2)
    with pytest.raises(BlockConfigurationError, match="does not exist"):
        SemanticPlan._validate_block_relation_path(tmp_path / "missing.csv", 2)


@pytest.mark.parametrize(
    "logical_ops,blocking",
    [
        ([block_filter(), {"op": "sem_filter", "args": {"prompt": "tuple"}}], False),
        ([block_filter(), {"op": "sem_map", "args": {"prompt": "map"}}], False),
        ([block_filter()], True),
        ([{"op": "sem_filter", "args": {"prompt": "p", "execution": "block", "cascade": True}}], False),
        ([block_filter(), {"op": "join", "args": {"execution": "block"}}], False),
    ],
)
def test_unsupported_block_plan_shapes_fail_during_preflight(logical_ops, blocking):
    with pytest.raises(BlockConfigurationError):
        compile_block_filter_plan(logical_ops, blocking=blocking)
