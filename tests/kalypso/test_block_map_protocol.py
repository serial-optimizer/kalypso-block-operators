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


def test_regex_tracks_exact_ids_in_order_and_single_line_values():
    assert map_output_regex(("r0", "r-1")) == (
        r"r0: [^\x0A\x0D]*\nr\-1: [^\x0A\x0D]*\n?"
    )


def test_parser_preserves_plain_text_values_without_normalizing_content():
    result = parse_map_response(
        'r0: Sentence 3\nr1: quote: "normal"; next\nr2: \n',
        ("r0", "r1", "r2"),
        finish_reason="stop",
    )
    assert [(item.row_id, item.value) for item in result] == [
        ("r0", "Sentence 3"),
        ("r1", 'quote: "normal"; next'),
        ("r2", ""),
    ]


@pytest.mark.parametrize(
    "response",
    [
        "r0: ok\nr0: duplicate",
        "r1: wrong order\nr0: ok",
        "wrong-id: value",
        "r0: raw\nnewline",
        "r0: raw\rvalue",
        "r0: ok\nextra",
        "r0 value",
    ],
)
def test_parser_rejects_malformed_or_incomplete_output(response):
    with pytest.raises(BlockOutputError):
        parse_map_response(response, ("r0",), finish_reason="stop")


def test_parser_rejects_unpaired_surrogates_and_length_finish():
    with pytest.raises(BlockOutputError, match="Unicode"):
        parse_map_response("r0: \ud800", ("r0",), finish_reason="stop")
    with pytest.raises(BlockOutputError, match="finish_reason"):
        parse_map_response("r0: complete", ("r0",), finish_reason="length")
