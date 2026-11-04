"""Summarize an M3 sweep (run_sweep.py): latency over repeats, calls, tokens,
rows out, block counters, accuracy against labels and agreement with the
per-row runs.

Answers are taken from repeat 1; `stable` says whether every repeat gave the
same answers. Agreement is over all input rows (filters: kept or not; map:
same value; join and pipelines: same set of output pairs, Jaccard).
Join rows come back without an index, so a pair is identified by its
contract (first user message) and the hypothesis LABEL_ID.

Usage:
    python experiments/sweep_m3/analyze.py <results dir>
"""
import csv
import gzip
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "medec/sweep_m3"
N = 64


def answers(result, kind):
    """kind 'rows': {idx: last output value}; kind 'pairs': {(contract, label): last value}."""
    out = {}
    for r in result["results"]:
        value = str(r["outputs"][-1]["value"]).strip() if r["outputs"] else ""
        if kind == "rows":
            out[int(r["idx"])] = value
        else:
            texts = [str(m.get("content", "")) for m in r["input_context"]]
            users = [t for m, t in zip(r["input_context"], texts) if m.get("role") == "user"]
            label = next((m.group() for t in texts for m in [re.search(r"LABEL_ID: nda-\d+", t)] if m), "?")
            out[(users[0][:400] if users else "?", label)] = value
    return out


def labels(workload):
    if workload == "medec":
        rows = list(csv.DictReader(open(DATA / "medec64.csv", encoding="utf-8")))
        return ({i: r["Error Flag"].strip() == "1" for i, r in enumerate(rows)},
                {i: r["Error Sentence ID"].strip() for i, r in enumerate(rows)
                 if r["Error Flag"].strip() == "1"})
    rows = list(csv.DictReader(open(DATA / f"{workload}.csv", encoding="utf-8")))
    return {i: r["label"] == "1" for i, r in enumerate(rows)}, {}


def workload_of(name):
    if name.startswith("medec"):
        return "medec"
    if name.startswith("rev"):
        return f"reviews{name[3:5]}"
    return None


def reference(name):
    prefix = name.rsplit("_", 1)[0] if not name.endswith("_fixed") else name.split("_")[0]
    if name.startswith("join"):
        return "join_pair", None
    if name.startswith(("fjm", "fjf")):
        return f"{name.split('_')[0]}_row", None
    return f"{prefix}_row", f"{prefix}_strict"


def agreement(a, b, kind, is_filter):
    if a is None or b is None:
        return None
    if kind == "pairs":
        sa, sb = set(a), set(b)
        return round(len(sa & sb) / max(1, len(sa | sb)), 2)
    if is_filter:
        return round(sum((i in a) == (i in b) for i in range(N)) / N, 2)
    keys = set(a) | set(b)
    return round(sum(a.get(i) == b.get(i) for i in keys) / max(1, len(keys)), 2)


def main():
    out = Path(sys.argv[1])
    runs = [json.loads(l) for l in open(out / "runs.jsonl")]
    by = defaultdict(list)
    for r in runs:
        by[r["setting"]].append(r)
    cfg = json.loads((out / "config.json").read_text())
    ans = {}
    for name in by:
        kind = "pairs" if name.startswith(("join", "fj")) else "rows"
        # Raw per-run replies: <name>.r<N>.json, or the committed .json.gz copies.
        reps = sorted(out.glob(f"{name}.r*.json")) or sorted(out.glob(f"{name}.r*.json.gz"))
        got = [answers(json.loads(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_text()),
                       kind) for p in reps]
        ans[name] = (got[0] if got else None, all(g == got[0] for g in got) if got else None, kind)

    table = []
    for name, rs in by.items():
        ok = [r for r in rs if "error" not in r]
        lat = [r["latency_s"] for r in ok]
        a, stable, kind = ans[name]
        is_filter = "filter" in name or name.startswith("rev")
        row = {"setting": name, "runs": f"{len(ok)}/{len(rs)}",
               "latency_med": round(statistics.median(lat), 1) if lat else None,
               "latency_min": min(lat, default=None), "latency_max": max(lat, default=None),
               "calls": ok[0]["requests"] if ok else None,
               "prompt": ok[0]["prompt_tokens"] if ok else None,
               "cached": ok[0]["cached_tokens"] if ok else None,
               "computed": ok[0]["computed_tokens"] if ok else None,
               "output": ok[0]["output_tokens"] if ok else None,
               "rows_out": ok[0]["rows_out"] if ok else None, "stable": stable}
        counters = {k: v for k, v in (ok[0]["counters"] if ok else {}).items() if ":" in k}
        row["unanswered"] = sum(c.get("unanswered", 0) for c in counters.values()) if counters else None
        row["recovery_calls"] = sum(c.get("recovery_calls", 0) for c in counters.values()) if counters else None
        ref_row, ref_strict = reference(name)
        row["agree_row"] = agreement(a, ans.get(ref_row, (None,))[0], kind, is_filter)
        row["agree_strict"] = agreement(a, ans.get(ref_strict, (None,))[0], kind, is_filter) if ref_strict else None
        w = workload_of(name)
        if w and a is not None:
            flag, sid = labels(w)
            if is_filter:
                row["accuracy"] = round(sum((i in a) == flag[i] for i in range(N)) / N, 2)
            else:
                hits = [re.search(r"\d+", a.get(i, "")) for i in sid]
                row["accuracy"] = round(sum(bool(h) and h.group() == sid[i]
                                            for h, i in zip(hits, sid)) / len(sid), 2)
        table.append(row)

    (out / "summary.json").write_text(json.dumps({"kv_tokens": cfg.get("kv_tokens"), "rows": table}, indent=1))
    cols = ["setting", "runs", "latency_med", "latency_min", "latency_max", "calls", "cached",
            "computed", "output", "rows_out", "unanswered", "accuracy", "agree_row", "agree_strict", "stable"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table:
        lines.append("| " + " | ".join("" if row.get(c) is None else str(row.get(c)) for c in cols) + " |")
    md = f"KV cache {cfg.get('kv_tokens')} tokens, model {cfg.get('model')}\n\n" + "\n".join(lines) + "\n"
    (out / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
