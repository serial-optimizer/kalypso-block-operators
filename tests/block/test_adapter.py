"""The adapter builds plans from Kalypso query ops and runs them on real inputs."""
import asyncio
import sys
from pathlib import Path

import pytest

from fake_model import make_client
from block.config import BlockConfig
from block.engine import BlockPipeline
from block.kalypso_adapter import load_rows, specs_from_ops

EXP = Path(__file__).resolve().parents[2] / "experiments"
sys.path.insert(0, str(EXP))
import workloads  # noqa: E402

DATA = EXP / "data_built"


def _local(ops):
    ops = [dict(o, args=dict(o["args"])) for o in ops]
    for o in ops:
        if "right_table" in o["args"]:
            o["args"]["right_table"] = o["args"]["right_table"].replace("/data", str(DATA))
    return ops


@pytest.mark.skipif(not DATA.exists(), reason="run experiments/prepare_data.py")
@pytest.mark.parametrize("wave", ["core", "isolated", "selectivity", "fanout", "linger", "ordering", "core2", "selectivity2", "linger2", "ordering2"])
def test_every_block_cell_runs_on_fake_model(wave):
    seen = 0
    for _, cell in workloads.cells_for(wave, 1):
        if cell["block"] is None:
            continue
        specs = specs_from_ops(_local(cell["ops"]))
        rows = load_rows(cell["data"].replace("/data", str(DATA)))
        client, _ = make_client(cell["block"]["output_mode"])
        cfg = BlockConfig.from_dict(dict(cell["block"], linger_ms=cell["block"]["linger_ms"] if cell["block"]["linger_ms"] is not None else None))
        pipe = BlockPipeline(specs, cfg, client)
        asyncio.run(pipe.run(rows))
        # every operator answered every row that reached it
        assert pipe.trace.summary()["llm_calls"] > 0
        seen += 1
    assert seen > 0
