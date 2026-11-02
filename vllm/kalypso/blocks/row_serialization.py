"""Pure compact serialization for one row's source and prior map values."""

from vllm.kalypso.blocks.types import BlockRow


def compact_row_section(label: str, row: BlockRow) -> list[str]:
    source = row.source_messages if row.source_messages is not None else row.messages
    lines = [f"{label} ROW {row.row_id}", "SOURCE:"]
    for message in source:
        lines.extend((f"[{message.role}]", message.content))
    if row.map_results:
        lines.append("PRIOR MAP RESULTS:")
        for result in row.map_results:
            lines.extend((f"Instruction: {result.instruction}", f"Value: {result.value}"))
    else:
        lines.append("PRIOR MAP RESULTS: none")
    return lines
