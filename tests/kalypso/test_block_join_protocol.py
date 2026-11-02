import pytest

from vllm.kalypso.blocks.config import BlockJoinConfig
from vllm.kalypso.blocks.errors import BlockConfigurationError, BlockOutputError
from vllm.kalypso.blocks.join_protocol import join_output_regex, parse_join_response
from vllm.kalypso.blocks.types import JoinMatch


def test_join_config_has_strict_dedicated_tile_limits():
    config = BlockJoinConfig.from_operator_args(
        {"instruction": "entails?", "right_table": "hypotheses.csv", "execution": "block"}
    )
    assert config is not None
    assert config.block.max_left_rows == 1
    assert config.block.max_right_rows == 8
    assert config.block.max_pairs == 64
    assert config.block.tile_queue_capacity == 2
    assert BlockJoinConfig.from_operator_args(
        {"instruction": "legacy", "right_table": "hypotheses.csv"}
    ) is None


@pytest.mark.parametrize(
    "args",
    [
        {"instruction": "", "right_table": "r.csv", "execution": "block"},
        {"instruction": "join", "right_table": " ", "execution": "block"},
        {"instruction": "join", "right_table": "r.csv", "execution": "block", "max_rows": 4},
        {"instruction": "join", "right_table": "r.csv", "execution": "block", "block": {"max_left_rows": True}},
    ],
)
def test_join_config_rejects_invalid_or_unary_options(args):
    with pytest.raises(BlockConfigurationError):
        BlockJoinConfig.from_operator_args(args, 3)


def test_join_regex_escapes_ids_and_fixes_vector_width():
    assert join_output_regex(("r.0", "r1"), 3) == (
        r"r\.0: [01]{3}\nr1: [01]{3}\n?"
    )


def test_parser_maps_bits_to_ordered_pair_identities():
    assert parse_join_response(
        "r0: 101\nr1: 010\n",
        ("r0", "r1"),
        ("j1r0", "j1r1", "j1r2"),
        finish_reason="stop",
    ) == (
        JoinMatch("r0", "j1r0"),
        JoinMatch("r0", "j1r2"),
        JoinMatch("r1", "j1r1"),
    )


@pytest.mark.parametrize(
    "response",
    [
        "",
        "r0: 10",
        "r0: 101\nr0: 000",
        "r1: 101\nr0: 000",
        "r0: 102",
        "r0: 101\nextra",
        "r0: 101\r",
        "r0: 101\n\n",
        "```text\nr0: 101\n```",
    ],
)
def test_parser_rejects_incomplete_or_noncanonical_vectors(response):
    with pytest.raises(BlockOutputError):
        parse_join_response(
            response,
            ("r0",),
            ("j1r0", "j1r1", "j1r2"),
            finish_reason="stop",
        )


def test_all_zero_vector_is_valid_and_length_finish_is_not():
    assert parse_join_response(
        "r0: 000", ("r0",), ("j1r0", "j1r1", "j1r2"), finish_reason="stop"
    ) == ()
    with pytest.raises(BlockOutputError, match="finish_reason"):
        parse_join_response(
            "r0: 000", ("r0",), ("j1r0", "j1r1", "j1r2"), finish_reason="length"
        )


def test_xgrammar_accepts_exact_one_by_n_and_k_by_j_vectors():
    xgrammar = pytest.importorskip("xgrammar")
    tokenizer_info = xgrammar.TokenizerInfo(
        [bytes([token_id]) for token_id in range(128)], stop_token_ids=[0]
    )
    compiler = xgrammar.GrammarCompiler(tokenizer_info)
    cases = [
        (("r.0",), 3, "r.0: 101"),
        (("r0", "r1"), 2, "r0: 10\nr1: 01\n"),
    ]
    for left_ids, right_count, response in cases:
        matcher = xgrammar.GrammarMatcher(
            compiler.compile_regex(join_output_regex(left_ids, right_count))
        )
        assert matcher.accept_string(response)
        assert matcher.accept_token(0)
        assert matcher.is_terminated()
