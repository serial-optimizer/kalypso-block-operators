"""Summaries of the re-form and peak-memory sweeps (results/2026-12-01_reform,
results/2026-12-01_memory): keep against re-form after the join in
filter -> join -> filter, and peak KV per setting.

Medians over repeats of latency, computed prompt tokens, peak KV (share of
the KV cache) and, for pipelines, the second operator's calls, rows and
block decisions.

Usage:
    python experiments/sweep_m3/analyze_reform_memory.py RESULTS_DIR [RESULTS_DIR ...]
"""
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(dirs):
    by = defaultdict(list)
    for d in dirs:
        for line in open(Path(d) / "runs.jsonl"):
            r = json.loads(line)
            if "error" in r:
                print(f"ERROR {r['setting']} r{r.get('repeat')}: {r['error'][:300]}")
                continue
            by[r["setting"]].append(r)
    return by


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def main():
    by = load(sys.argv[1:])
    print(f"{'setting':22} {'n':>2} {'lat_s':>7} {'range':>13} {'computed':>9} "
          f"{'peak_kv':>7} {'kv_tok':>7} {'rows':>5}  downstream")
    for name, rs in by.items():
        lats = [r["latency_s"] for r in rs]
        kv = med(r.get("peak_kv") for r in rs)
        kv_tokens = rs[0].get("kv_tokens") or 0
        down = ""
        ops = list(rs[0]["per_op"])
        if len(ops) == 3:
            last = ops[2]
            calls = med(r["per_op"][last]["requests"] for r in rs)
            c = rs[0]["counters"].get(last, {})
            dec = Counter()
            for r in rs[:1]:
                for d in r["counters"].get("block_decisions", []) or []:
                    dec[(d.get("op"), d.get("reason") or d.get("decision"))] += 1
            sizes = c.get("block_sizes")
            down = (f"{last} calls {calls}, rows {c.get('rows')}, passed {c.get('passed')}, "
                    f"sizes {sizes}, decisions(r1) {dict(dec)}")
        print(f"{name:22} {len(rs):>2} {med(lats):>7.2f} "
              f"{min(lats):>6.1f}-{max(lats):<6.1f} {med(r['computed_tokens'] for r in rs):>9.0f} "
              f"{kv if kv is not None else float('nan'):>7.3f} "
              f"{(kv or 0) * kv_tokens:>7.0f} {med(r['rows_out'] for r in rs):>5.0f}  {down}")


if __name__ == "__main__":
    main()
