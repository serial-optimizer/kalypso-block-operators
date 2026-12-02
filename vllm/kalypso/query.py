from typing import Any

class Query:
    def __init__(self, ops: list[dict[str, Any]], data_path: str, block: dict | None = None):
        self.ops = ops
        self.data_path = data_path
        self.block = block
