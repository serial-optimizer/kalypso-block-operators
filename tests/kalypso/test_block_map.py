import asyncio
from types import SimpleNamespace

import pytest

from vllm.kalypso.blocks.config import BlockMapConfig
from vllm.kalypso.blocks.errors import BlockSizingError
from vllm.kalypso.blocks.protocol import BlockRuntime
from vllm.kalypso.blocks.types import (
    BlockBatch,
    BlockEnvelope,
    BlockRow,
    MapValue,
    RowMessage,
)
from vllm.kalypso.sem_ops.block_map import BlockMap


class FakeExecutor:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def complete_tokens(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            text=self.response,
            request_id="map-request",
            finish_reason="stop",
            usage={"prompt_tokens": 3, "completion_tokens": 5},
        )


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.kwargs = kwargs
        return [10, 11, 12]


def make_batch(active_positions=(0, 1)):
    rows = (
        BlockRow("r0", (RowMessage("user", "report zero"),)),
        BlockRow("r1", (RowMessage("user", "report one"),)),
    )
    return BlockBatch(BlockEnvelope("b0", None, rows), active_positions)


def make_operator():
    config = BlockMapConfig.model_validate(
        {"prompt": "Return a short summary", "execution": "block"}
    )
    return BlockMap(config, 2)


def make_runtime(executor):
    return BlockRuntime(
        executor,
        object(),
        tokenizer=FakeTokenizer(),
        chat_template="server-template",
        max_model_len=8192,
        bytes_per_token=8,
    )


def test_prepare_uses_exact_tokens_whole_block_output_cap_and_map_protocol():
    operator = make_operator()
    runtime = make_runtime(FakeExecutor(""))
    call = operator.prepare(make_batch(), runtime)
    assert call.prompt_token_ids == (10, 11, 12)
    assert call.max_output_tokens == 2048
    assert call.estimated_kv_bytes == (3 + 2048) * 8
    assert call.output_regex.startswith(r"r0: ")
    messages = runtime.tokenizer.messages
    assert [message["role"] for message in messages] == ["system", "user", "user"]
    prompt = messages[2]["content"]
    assert "ROW r0" in prompt
    assert "ROW r1" in prompt
    assert "SOURCE:\n[user]\nreport zero" in prompt
    assert "PRIOR MAP RESULTS: none" in prompt
    assert '"id"' not in prompt


def test_evaluate_makes_one_call_and_appends_only_each_rows_own_value():
    executor = FakeExecutor("r0: first\nr1: second")
    runtime = make_runtime(executor)
    original = make_batch()
    call = make_operator().prepare(original, runtime)
    result = asyncio.run(make_operator().evaluate(call, runtime))

    assert len(executor.calls) == 1
    assert result.block.envelope.block_id == "b0"
    assert [row.row_id for row in result.block.envelope.rows] == ["r0", "r1"]
    assert [row.messages[-1].content for row in result.block.envelope.rows] == [
        "first",
        "second",
    ]
    assert original.envelope.rows[0].messages == (RowMessage("user", "report zero"),)
    assert result.values == (MapValue("r0", "first"), MapValue("r1", "second"))


def test_empty_selection_does_not_call_model_or_change_rows():
    executor = FakeExecutor("unused")
    batch = make_batch(())
    result = asyncio.run(make_operator().evaluate(batch, make_runtime(executor)))
    assert executor.calls == []
    assert result.block == batch
    assert result.values == ()


def test_oversized_map_prompt_is_rejected():
    class LargeTokenizer(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return list(range(7000))

    runtime = make_runtime(FakeExecutor(""))
    runtime = BlockRuntime(
        runtime.executor,
        runtime.raw_request,
        tokenizer=LargeTokenizer(),
        max_model_len=8192,
        bytes_per_token=8,
    )
    with pytest.raises(BlockSizingError, match="effective limit"):
        make_operator().prepare(make_batch(), runtime)
