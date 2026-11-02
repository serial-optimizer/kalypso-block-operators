import pytest

from vllm.kalypso.blocks.errors import BlockConfigurationError, BlockOutputError
from vllm.kalypso.blocks.config import BlockMapConfig
from vllm.kalypso.blocks.map_protocol import map_output_regex, parse_map_response


def test_map_config_uses_separate_defaults_and_rejects_tuple_options():
    config = BlockMapConfig.from_operator_args({"prompt": "map", "execution": "block"})
    assert config is not None
    assert config.block.max_rows == 4
    assert config.block.max_output_tokens == 2048
    assert config.block.concurrency == 2
    assert BlockMapConfig.from_operator_args({"prompt": "legacy"}) is None
    with pytest.raises(BlockConfigurationError, match="max_tokens"):
        BlockMapConfig.from_operator_args(
            {"prompt": "map", "execution": "block", "max_tokens": 10}
        )


def test_regex_tracks_exact_ids_in_order_and_json_strings():
    pattern = map_output_regex(("r0", "r-1"))
    assert pattern.startswith(r"r0: ")
    assert r"\nr\-1: " in pattern
    assert pattern.endswith(r"\n?")


def test_parser_decodes_values_without_normalizing_content():
    result = parse_map_response(
        'r0: "Sentence 3"\nr1: "quote: \\"normal\\";\\nnext"\nr2: ""\n',
        ("r0", "r1", "r2"),
        finish_reason="stop",
    )
    assert [(item.row_id, item.value) for item in result] == [
        ("r0", "Sentence 3"),
        ("r1", 'quote: "normal";\nnext'),
        ("r2", ""),
    ]


@pytest.mark.parametrize(
    "response",
    [
        'r0: "ok"\nr0: "duplicate"',
        'r1: "wrong order"\nr0: "ok"',
        'r0: "ok" extra',
        'r0: 3',
        'r0: "raw\nnewline"',
        'r0: "\\q"',
        'r0: "\\ud800"',
        'r0: "ok"\nextra',
    ],
)
def test_parser_rejects_malformed_or_incomplete_output(response):
    with pytest.raises(BlockOutputError):
        parse_map_response(response, ("r0",), finish_reason="stop")


def test_parser_accepts_surrogate_pairs_and_rejects_length_finish():
    assert parse_map_response(
        r'r0: "\ud83d\ude00"', ("r0",), finish_reason="stop"
    )[0].value == "😀"
    with pytest.raises(BlockOutputError, match="finish_reason"):
        parse_map_response('r0: "complete"', ("r0",), finish_reason="length")
