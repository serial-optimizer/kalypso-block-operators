import asyncio
import json
import re
from types import SimpleNamespace

from vllm.kalypso.blocks.config import BlockJoinConfig
from vllm.kalypso.blocks.join_rows import snapshot_right_contexts
from vllm.kalypso.blocks.protocol import BlockRuntime
from vllm.kalypso.controller.block_plan import BlockPlan
from vllm.kalypso.execution.block_execution import execute_block_chain
from vllm.kalypso.sem_ops.block_join import BlockJoin


class RecordingTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return list(range(1, len(json.dumps(messages)) // 20 + 2))


class AllMatchExecutor:
    def __init__(self):
        self.calls = []

    async def complete_tokens(self, **kwargs):
        self.calls.append(kwargs)
        left_ids = [line.split(":", 1)[0] for line in kwargs["output_regex"].split(r"\n")]
        if left_ids[-1] == "?":
            left_ids.pop()
        width = int(re.search(r"\[01\]\{(\d+)\}", kwargs["output_regex"]).group(1))
        return SimpleNamespace(
            text="\n".join(f"{row_id}: {'1' * width}" for row_id in left_ids),
            request_id=f"join-{len(self.calls)}",
            finish_reason="stop",
            usage={"prompt_tokens": len(kwargs["prompt_token_ids"]), "completion_tokens": width},
        )


def context(text, idx):
    return SimpleNamespace(
        input=SimpleNamespace(
            data=[{"role": "user", "type": "text", "content": text}],
            right_data=[],
        ),
        output=[],
        state=SimpleNamespace(idx=idx, raw_request=object()),
    )


def test_join_stage_tiles_concurrently_and_returns_stably_ordered_pairs():
    config = BlockJoinConfig.model_validate(
        {
            "instruction": "left matches right",
            "right_table": "right.csv",
            "execution": "block",
            "block": {
                "max_left_rows": 2,
                "max_right_rows": 2,
                "max_pairs": 4,
                "max_output_rows": 2,
                "concurrency": 2,
                "queue_capacity": 1,
                "tile_queue_capacity": 1,
            },
        }
    )
    join = BlockJoin(config, 0)
    contexts = [context(f"left {index}", 5) for index in range(3)]
    right_contexts = [context(f"right {index}", index) for index in range(3)]
    right_rows, _ = snapshot_right_contexts(right_contexts, 0)
    executor = AllMatchExecutor()
    runtime = BlockRuntime(
        executor,
        object(),
        tokenizer=RecordingTokenizer(),
        chat_template="server-template",
        max_model_len=4096,
        bytes_per_token=4,
        kv_capacity_bytes=100_000,
    )
    next_id = 0

    def new_block_id(_parent):
        nonlocal next_id
        value = f"b{next_id}"
        next_id += 1
        return value

    result = asyncio.run(
        execute_block_chain(
            BlockPlan((join,)),
            contexts,
            runtime,
            new_block_id,
            right_rows_by_position={0: right_rows},
        )
    )

    assert len(executor.calls) == 4
    assert len(result.contexts) == 9
    assert [row.output[-1]["SemJoin"]["right_row_id"] for row in result.contexts] == [
        f"j0r{right_index}"
        for _left_index in range(3)
        for right_index in range(3)
    ]
    assert [row.state.idx for row in result.contexts] == [5] * 9
    assert all("LEFT ROW" in row.input.data[0]["content"] for row in result.contexts)
    assert result.stats.operator_stats["0:BlockJoin"]["candidate_pairs"] == 9
    assert result.stats.operator_stats["0:BlockJoin"]["matched_pairs"] == 9
    assert result.stats.operator_stats["0:BlockJoin"]["emitted_blocks"] == 5
    assert result.stats.operator_stats["0:BlockJoin"]["tile_queue_peak"] <= 1
