"""Launch experiment waves on Modal, in parallel containers.

  .venv/bin/python experiments/run.py --smoke
  .venv/bin/python experiments/run.py --wave core --repeats 3
  .venv/bin/python experiments/run.py --wave isolated selectivity fanout linger ordering --repeats 2

Cells are grouped by (sweep, repeat) so a sweep's cells share one server and
GPU; groups run in parallel containers.  Large groups are split into chunks so
no container runs for more than ~MAX_CELLS cells.  Results stream into
experiments/results_l4/<wave>/runs.jsonl as containers finish.
"""

import os
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal  # noqa: E402

import workloads  # noqa: E402
from modal_app import app, run_cells, smoke  # noqa: E402

RES = Path(__file__).resolve().parent / os.environ.get("KALYPSO_RESULTS", "results_l4")


def shards(cells, max_cells):
    groups = defaultdict(list)
    for g, c in cells:
        groups[g].append(c)
    out = []
    for g, cs in groups.items():
        for i in range(0, len(cs), max_cells):
            out.append(cs[i:i + max_cells])
    # longest first so the critical path starts early
    out.sort(key=len, reverse=True)
    return out


def _done(wave):
    f = RES / wave / "runs.jsonl"
    if not f.exists():
        return set()
    return {r["cell_id"] for r in map(json.loads, f.open()) if r.get("ok")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", nargs="*", default=[])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-cells", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on cell ids")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="skip cells already saved as ok in the results folder")
    ap.add_argument("--core-repeats", type=int, default=3)
    a = ap.parse_args()

    with modal.enable_output():
        with app.run():
            if a.smoke:
                res = smoke.remote()
                RES.mkdir(parents=True, exist_ok=True)
                (RES / "smoke.json").write_text(json.dumps(res, indent=1, default=str))
                print(json.dumps({k: v for k, v in res.items() if k != "log_tail"}, indent=1, default=str)[:6000])
                return
            sh = []
            total = defaultdict(int)
            for wave in a.wave:
                reps = a.repeats if not wave.startswith("core") else max(a.repeats, a.core_repeats)
                cells = workloads.cells_for(wave, reps)
                if a.only:
                    cells = [(g, c) for g, c in cells if a.only in c["cell_id"]]
                if a.resume:
                    done = _done(wave)
                    cells = [(g, c) for g, c in cells if c["cell_id"] not in done]
                for c in [c for _, c in cells]:
                    c["wave"] = wave
                total.update({wave: len(cells)})
                sh += shards(cells, a.max_cells)
            sh.sort(key=len, reverse=True)
            print(f"{dict(total)} -> {len(sh)} containers", flush=True)
            if a.dry:
                return
            t0 = time.time()
            n = 0
            files = {}
            for batch in run_cells.map(sh, order_outputs=False, return_exceptions=True):
                if isinstance(batch, BaseException):
                    print(f"container failed: {batch!r}", flush=True)
                    continue
                for rec in batch:
                    w = rec["cell"]["wave"]
                    if w not in files:
                        (RES / w).mkdir(parents=True, exist_ok=True)
                        files[w] = (RES / w / "runs.jsonl").open("a")
                    files[w].write(json.dumps(rec, default=str) + "\n")
                    files[w].flush()
                    n += 1
                print(f"{n}/{sum(total.values())} cells done, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
