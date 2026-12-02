"""Run a Kalypso semantic query on the block pipeline.

A query uses the block pipeline when its request carries a ``block`` object
(query-level settings, see ``config.BlockConfig``).  Operators keep Kalypso's
names and arguments; block settings are per operator in ``args``:

    sem_filter: prompt, block_size, policy, theta, linger_ms
    sem_map:    prompt, block_size, answer_tokens_per_row, policy, theta, linger_ms
    join:       instruction, right_table, block_size (= j), join_shape ("1xj"|"kxj"),
                k, top_k, policy, theta, linger_ms
"""

from __future__ import annotations

import csv
from pathlib import Path

from .config import FILTER, JOIN, MAP, BlockConfig, OpSpec
from .core import Row


def _csv_text(row: dict) -> str:
    # Same text selection as Kalypso's CSV reader (data/data.py).
    if "data" in row:
        return str(row["data"]).strip()
    if "Text" in row and "Sentences" in row:
        return (f"Text ID: {str(row.get('Text ID', '')).strip()}\n\n"
                f"Clinical note:\n{str(row['Text']).strip()}\n\n"
                f"Numbered sentences:\n{str(row['Sentences']).strip()}")
    if "Text" in row:
        return str(row["Text"]).strip()
    return " ".join(str(v).strip() for v in row.values())


def load_rows(path: str, prefix: str = "") -> list[Row]:
    p = Path(path)
    rows: list[Row] = []
    if p.is_dir():
        for f in sorted(p.glob("*.txt"), key=lambda q: int(q.stem) if q.stem.isdigit() else q.stem):
            rows.append(Row(rid=f"{prefix}{f.stem}", text=f.read_text(encoding="utf-8").strip(),
                            meta={"idx": f.stem}))
    elif p.suffix.lower() == ".csv":
        with p.open(encoding="utf-8") as fh:
            for i, r in enumerate(csv.DictReader(fh)):
                rows.append(Row(rid=f"{prefix}{i}", text=_csv_text(r), meta={"idx": i}))
    elif p.suffix.lower() in (".txt", ".json"):
        rows.append(Row(rid=f"{prefix}{p.stem}", text=p.read_text(encoding="utf-8").strip()))
    else:
        raise ValueError(f"unsupported data path {path}")
    return rows


def specs_from_ops(ops: list[dict]) -> list[OpSpec]:
    specs = []
    for i, node in enumerate(ops):
        name, a = node["op"], dict(node.get("args", {}))
        common = dict(block_size=a.get("block_size", 1), policy=a.get("policy"),
                      theta=a.get("theta"), linger_ms=a.get("linger_ms"),
                      label=a.get("label") or f"{i}:{name}")
        if name == "sem_filter":
            specs.append(OpSpec(FILTER, a["prompt"], **common))
        elif name == "sem_map":
            specs.append(OpSpec(MAP, a["prompt"], answer_tokens_per_row=a.get("answer_tokens_per_row", 48),
                                **common))
        elif name == "join":
            right = load_rows(a["right_table"], prefix="")
            specs.append(OpSpec(JOIN, a["instruction"], right=right,
                                join_shape=a.get("join_shape", "1xj"), k=a.get("k", 1),
                                top_k=a.get("top_k"), **common))
        else:
            raise ValueError(f"operator {name!r} has no block implementation")
    return specs


async def execute_block_query(raw_request, query, model_name: str) -> dict:
    from .engine import BlockPipeline
    from .llm import InProcessClient
    from .operators import KalypsoGate

    cfg = BlockConfig.from_dict(query.block)
    specs = specs_from_ops(query.ops)
    rows = load_rows(query.data_path)
    if cfg.extra.get("limit"):
        rows = rows[: int(cfg.extra["limit"])]
    client = InProcessClient(raw_request, model_name,
                             use_priority=bool(cfg.extra.get("priority", True)))
    gate = KalypsoGate(len(specs), max_inflight=cfg.max_inflight)
    pipe = BlockPipeline(specs, cfg, client, gate=gate)
    await pipe.run(rows)
    return pipe.result()
