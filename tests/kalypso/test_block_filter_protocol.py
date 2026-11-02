import pytest

from vllm.kalypso.blocks.errors import BlockOutputError
from vllm.kalypso.blocks.filter_protocol import decision_regex, parse_filter_response


def test_regex_requires_each_id_in_input_order():
    assert decision_regex(("r0", "r1")) == r"r0: (TRUE|FALSE)\nr1: (TRUE|FALSE)\n?"


def test_response_preserves_input_order_and_negates_once():
    result = parse_filter_response(
        "r0: TRUE\nr1: FALSE",
        ("r0", "r1"),
        finish_reason="stop",
        negate=True,
    )
    assert [(decision.row_id, decision.passed) for decision in result] == [
        ("r0", False),
        ("r1", True),
    ]


@pytest.mark.parametrize(
    "response",
    [
        "r0: TRUE",
        "r0: TRUE\nr0: FALSE",
        "r0: TRUE\nr1: true",
        "r0: TRUE\nr1: invalid",
        "r1: TRUE\nr0: FALSE",
        "r0: TRUE\nr1: FALSE\nextra",
        "r0: TRUE\nr1: FALSE trailing",
        "```text\nr0: TRUE\nr1: FALSE\n```",
    ],
)
def test_invalid_responses_are_rejected_without_partial_results(response):
    with pytest.raises(BlockOutputError):
        parse_filter_response(response, ("r0", "r1"), finish_reason="stop")


def test_unknown_ids_and_non_stop_finish_reason_are_rejected():
    with pytest.raises(BlockOutputError, match="expected"):
        parse_filter_response(
            "r2: TRUE",
            ("r0",),
            finish_reason="stop",
        )
    with pytest.raises(BlockOutputError, match="finish_reason"):
        parse_filter_response(
            "r0: TRUE",
            ("r0",),
            finish_reason="length",
        )
