"""Where the cost model's error comes from: a per-operator breakdown of the
prediction check (predict.py --cache-aware) for the join and the pipelines.

predict.py prices each operator as if it ran alone with all its requests
ready at once (decode concurrency n = number of requests) and adds the
operators of a pipeline. This script puts each term of that prediction next
to what the sweep measured for the same operator, from the per-query stats
(BLOCK_OPERATORS.md §9) of the median-latency repeat:

  1. Best block size, predicted against measured (the M4 table), for the
     isolated join and the two pipelines.
  2. Per operator: requests, predicted prefill / decode / total, the
     concurrency the model assumes against the mean calls in flight measured
     (LLM seconds / active window), per-call time, and the active window.
  3. Per pipeline setting: when each operator ended, the tail after the join
     (time the last operator ran on alone), and memory pressure at the block
     decisions (admission blocked, KV cache used; sampled when a block
     operator finishes, not continuously).

Usage:
    python experiments/prediction_check/breakdown.py \
        [--sweep experiments/sweep_m3/results/2026-11-03_full] \
        [--auto experiments/sweep_m3/results/2026-11-03_auto]
"""
import argparse
import gzip
import importlib.util
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GROUPS = ("join", "fjm", "fjf")

_spec = importlib.util.spec_from_file_location("predict", HERE / "predict.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)
pc.CACHE_AWARE = True  # the variant the report uses (Sec. 4.6)


def terms(requests, prompt, computed, output):
    """predict.predict() split into its terms (cache-aware prefill; decode
    with steps = mean reply, as for in-engine runs)."""
    p = pc.MODEL["prefill"]
    P = prompt / requests
    c = (prompt - computed) / requests
    prefill = requests * (p["p1"] * (P - c) + p["p2"] * (P * P - c * c))
    steps = max(1.0, output / requests)
    n = output / steps
    decode = steps * pc.step_ms(n, n * P) / 1000.0
    return dict(prefill=prefill, decode=decode, total=p["p0"] + prefill + decode,
                assumed_n=n, steps=steps)


def load_median_runs(dirs):
    by = defaultdict(list)
    for d in dirs:
        for f in Path(d).glob("*.json.gz"):
            m = re.match(r"(.+)\.r\d+\.json\.gz$", f.name)
            if m and m.group(1).startswith(GROUPS):
                with gzip.open(f, "rt") as fh:
                    by[m.group(1)].append(json.load(fh))
    out = {}
    for s, rs in by.items():
        rs.sort(key=lambda r: r["latency_sec"])
        out[s] = rs[(len(rs) - 1) // 2]
    return out


def group_of(setting):
    return setting.split("_", 1)[0]


def order(setting):
    if setting.endswith(("_row", "_pair")):
        return (0, 0)
    nums = re.findall(r"_j(\d+)", setting)
    return (1, int(nums[0])) if nums else (2, 0)


def best_table(sweep):
    rows = [r for r in pc.engine_rows(Path(sweep)) if r["group"] in
            {f"engine/{g}" for g in GROUPS}]
    lines = ["| workload | settings | measured best | predicted best | match | "
             "measured at predicted best vs best | median abs error % |",
             "|---|---|---|---|---|---|---|"]
    detail = ["| workload | setting | measured s | predicted s | error % |", "|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    for g, rs in by.items():
        rs.sort(key=lambda r: order(r["setting"]))
        mb = min(rs, key=lambda r: r["measured"])
        pb = min(rs, key=lambda r: r["predicted"])
        regret = 100 * (pb["measured"] - mb["measured"]) / mb["measured"]
        errs = [abs(100 * (r["predicted"] - r["measured"]) / r["measured"]) for r in rs]
        lines.append(f"| {g.split('/')[1]} | {len(rs)} | {mb['setting']} ({mb['measured']:.1f} s) | "
                     f"{pb['setting']} | {'yes' if mb is pb else 'no'} | +{regret:.1f} % | "
                     f"{statistics.median(errs):.1f} |")
        for r in rs:
            err = 100 * (r["predicted"] - r["measured"]) / r["measured"]
            detail.append(f"| {g.split('/')[1]} | {r['setting']} | {r['measured']:.1f} | "
                          f"{r['predicted']:.1f} | {err:+.1f} |")
    return "\n".join(lines) + "\n\n" + "\n".join(detail)


def op_table(runs):
    lines = ["| setting | operator | requests | pred. prefill s | pred. decode s | pred. total s | "
             "assumed in flight | measured in flight | s per call | active s (start-end) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(runs, key=lambda s: (group_of(s), order(s))):
        st = runs[s]["stats"]
        for label, o in st["ops"].items():
            if not o["requests"] or o.get("computed_tokens") is None:
                continue
            t = terms(o["requests"], o["prompt_tokens"], o["computed_tokens"],
                      o["completion_tokens"])
            window = o["last_end"] - o["first_start"]
            lines.append(
                f"| {s} | {label} | {o['requests']} | {t['prefill']:.1f} | {t['decode']:.1f} | "
                f"{t['total']:.1f} | {t['assumed_n']:.0f} | {o['llm_seconds'] / window:.1f} | "
                f"{o['llm_seconds'] / o['requests']:.1f} | {window:.1f} "
                f"({o['first_start']:.1f}-{o['last_end']:.1f}) |")
    return "\n".join(lines)


def pipeline_table(runs):
    lines = ["| setting | latency s | sum of predicted ops s | 1st op ends s | join ends s | "
             "last op ends s | tail after join s | admission blocked | KV used (median) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(runs, key=lambda s: (group_of(s), order(s))):
        if group_of(s) == "join":
            continue
        st = runs[s]["stats"]
        ops = list(st["ops"].values())
        pred = sum(terms(o["requests"], o["prompt_tokens"], o["computed_tokens"],
                         o["completion_tokens"])["total"] for o in ops)
        decisions = st["counters"].get("block_decisions", [])
        kv = [d["kv_used_fraction"] for d in decisions if d.get("kv_used_fraction") is not None]
        blocked = sum(1 for d in decisions if d.get("admission_blocked"))
        lines.append(
            f"| {s} | {st['elapsed_seconds']:.1f} | {pred:.1f} | {ops[0]['last_end']:.1f} | "
            f"{ops[1]['last_end']:.1f} | {ops[2]['last_end']:.1f} | "
            f"{ops[2]['last_end'] - ops[1]['last_end']:.1f} | "
            f"{f'{blocked}/{len(decisions)}' if decisions else 'n/a (per row)'} | "
            f"{f'{statistics.median(kv):.2f}' if kv else 'n/a'} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", default=str(REPO / "experiments/sweep_m3/results/2026-11-03_full"))
    ap.add_argument("--auto", default=str(REPO / "experiments/sweep_m3/results/2026-11-03_auto"))
    a = ap.parse_args()
    runs = load_median_runs([a.sweep, a.auto])
    md = "\n\n".join([
        "# Cost-model prediction: breakdown\n\nGenerated by `breakdown.py` from "
        f"`{Path(a.sweep).name}` (+ auto runs from `{Path(a.auto).name}` in the per-operator "
        "tables). Predictions are `predict.py --cache-aware`.",
        "## 1. Best block size, predicted against measured\n\nMeasured latency is the "
        "median of 3 repeats. \"Measured at predicted best vs best\": how much slower the "
        "setting the model picks actually ran.\n\n" + best_table(a.sweep),
        "## 2. Per operator, median repeat\n\n\"Assumed in flight\" is the decode "
        "concurrency the model uses (every request at once); \"measured in flight\" is LLM "
        "seconds / active window.\n\n" + op_table(runs),
        "## 3. Pipelines: critical path and memory pressure\n\nAdmission blocked and KV used "
        "are read from the block decision log, sampled when a block operator finishes.\n\n"
        + pipeline_table(runs),
    ]) + "\n"
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "breakdown.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
