from vllm.kalypso.sem_ops.block import Block, BlockRow, BlockFilter


def test_structured_output_schema_uses_exact_block_row_ids():
    block = Block(
        block_id=7,
        rows=(
            BlockRow(row_id="R1:10", ctx=None),
            BlockRow(row_id="R4:13", ctx=None),
            BlockRow(row_id="R8:17", ctx=None),
        ),
    )

    schema = BlockFilter._structured_outputs_for_block(block)

    assert schema == {
        "json": {
            "type": "object",
            "properties": {
                "R1:10": {"type": "boolean"},
                "R4:13": {"type": "boolean"},
                "R8:17": {"type": "boolean"},
            },
            "required": ["R1:10", "R4:13", "R8:17"],
            "additionalProperties": False,
        }
    }


def test_structured_output_schema_handles_single_row():
    block = Block(
        block_id=0,
        rows=(BlockRow(row_id="R5:20", ctx=None),),
    )

    schema = BlockFilter._structured_outputs_for_block(block)["json"]

    assert schema["required"] == ["R5:20"]
    assert schema["properties"] == {
        "R5:20": {"type": "boolean"}
    }


def test_structured_output_schema_is_block_specific():
    first = Block(
        block_id=0,
        rows=(BlockRow(row_id="R1", ctx=None),),
    )
    second = Block(
        block_id=1,
        rows=(BlockRow(row_id="R2", ctx=None),),
    )

    first_schema = BlockFilter._structured_outputs_for_block(first)
    second_schema = BlockFilter._structured_outputs_for_block(second)

    assert "R1" in first_schema["json"]["properties"]
    assert "R2" not in first_schema["json"]["properties"]
    assert "R2" in second_schema["json"]["properties"]
    assert "R1" not in second_schema["json"]["properties"]
