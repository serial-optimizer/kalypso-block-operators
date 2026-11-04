"""Prediction check: does the fitted cost model predict operator latency, and
does it rank block sizes the way the measurements do?

An aggregate token model, not an event-level simulator: the runs recorded
per-run (11-01 sweeps) or per-operator (in-engine) token totals, not every
request. For one operator run with R requests, C computed prompt tokens,
P prompt tokens and O output tokens, all requests ready at once:

  prefill = C * (p1 + p2 * P/R)          prefill is serial and doesn't gain
                                          from concurrency (engine profile);
                                          per-token cost grows with prompt
                                          length (the L^2 term)
  decode  = steps * step(N, KV)          steps = longest reply (11-01 data)
                                          or mean reply (in-engine: no max
                                          recorded); N = O / steps sequences
                                          decoding together; KV = N * P/R
  step(N, KV) = s1 (N <= 1) or sN + n*N, + d * KV/1000  ms
  predicted = p0 + prefill + decode

Prefill and decode are added, not overlapped, so the model leans high when
many short replies decode while others still prefill. Pipelines are the sum
of their operators (no overlap), an upper bound.

Inputs: experiments/engine_profile/results/cost_model.json; the 11-01 sweeps
in experiments/batching/results/ (outside Kalypso); an in-engine sweep's
runs.jsonl (experiments/sweep_m3/). Reports error per setting, and per group
of settings the Spearman rank correlation and whether the predicted best
setting is the measured best.

Usage:
    python experiments/prediction_check/predict.py \
        [--sweep experiments/sweep_m3/results/2026-11-03_full]
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL = json.loads((REPO / "experiments/engine_profile/results/cost_model.json").read_text())
BATCHING = REPO / "experiments/batching/results"
# The 11-01 runs used in the report (bad-prompt runs excluded).
OUTSIDE = ["2026-11-01_1445_reviews", "2026-11-01_1449_filter", "2026-11-01_1500_map_id",
           "2026-11-01_1508_join", "2026-11-01_1521_map_fix"]


def step_ms(n, kv):
    s = MODEL["step_ms"]
    base = s["s1"] if n <= 1.0 else s["sN"] + s["n"] * n
    return base + s["d"] * kv / 1000.0


CACHE_AWARE = False  # set by --cache-aware


def predict(requests, prompt, computed, output, steps):
    p = MODEL["prefill"]
    if requests <= 0:
        return 0.0
    avg_prompt = prompt / requests
    if CACHE_AWARE:
        # Integral of the per-token cost p1 + 2 p2 x over the new positions
        # x in [c, P] of each request (c = cached prefix): new tokens also
        # attend over the cached ones.
        P, c = avg_prompt, (prompt - computed) / requests
        prefill = requests * (p["p1"] * (P - c) + p["p2"] * (P * P - c * c))
    else:
        prefill = computed * (p["p1"] + p["p2"] * avg_prompt)
    steps = max(1.0, steps)
    n = output / steps
    decode = steps * step_ms(n, n * avg_prompt) / 1000.0
    return p["p0"] + prefill + decode


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    return round(1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1)), 2)


def outside_rows():
    rows = []
    for name in OUTSIDE:
        path = BATCHING / name / "summary.csv"
        if not path.exists():
            continue
        for r in csv.DictReader(open(path)):
            sel = r.get("selectivity") or ""
            op = name.split("_", 2)[2]
            group = f"outside/{op}" + (f"/sel{sel}" if sel else "")
            pred = predict(float(r["requests"]), float(r["prompt_tokens"]), float(r["computed_tokens"]),
                           float(r["output_tokens"]), float(r["max_reply_tokens"]))
            rows.append({"group": group, "setting": r["setting"], "measured": float(r["wall_s"]),
                         "predicted": pred})
    return rows


def engine_group(name):
    if name.startswith("rev"):
        return f"engine/reviews/sel0.{name[3]}"
    for prefix in ("medec_filter", "medec_map", "join", "fjm", "fjf"):
        if name.startswith(prefix):
            return f"engine/{prefix}"
    return "engine/other"


def engine_rows(sweep):
    by = defaultdict(list)
    for line in open(sweep / "runs.jsonl"):
        r = json.loads(line)
        if "error" not in r:
            by[r["setting"]].append(r)
    rows = []
    for name, runs in by.items():
        measured = statistics.median(r["latency_s"] for r in runs)
        pred = 0.0
        for op in runs[0]["per_op"].values():
            req = op.get("requests") or 0
            prompt = op.get("prompt_tokens") or 0
            cached = op.get("cached_tokens") or 0
            out = op.get("completion_tokens") or 0
            pred += predict(req, prompt, prompt - cached, out, out / req if req else 1)
        rows.append({"group": engine_group(name), "setting": name, "measured": measured,
                     "predicted": pred, "repeats": len(runs)})
    return rows


def report(rows):
    groups = defaultdict(list)
    for r in rows:
        r["error_pct"] = round(100 * (r["predicted"] - r["measured"]) / r["measured"], 1)
        groups[r["group"]].append(r)
    lines = ["| group | setting | measured s | predicted s | error % |", "|---|---|---|---|---|"]
    verdicts = ["| group | settings | Spearman | measured best | predicted best | best matches | median abs error % |",
                "|---|---|---|---|---|---|---|"]
    for g, rs in groups.items():
        for r in rs:
            lines.append(f"| {g} | {r['setting']} | {r['measured']:.1f} | {r['predicted']:.1f} | {r['error_pct']} |")
        m = [r["measured"] for r in rs]
        p = [r["predicted"] for r in rs]
        mb = rs[m.index(min(m))]["setting"]
        pb = rs[p.index(min(p))]["setting"]
        verdicts.append(f"| {g} | {len(rs)} | {spearman(m, p)} | {mb} | {pb} | {mb == pb} | "
                        f"{statistics.median(abs(r['error_pct']) for r in rs)} |")
    return "\n".join(verdicts) + "\n\n" + "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", help="in-engine sweep results dir (runs.jsonl)")
    ap.add_argument("--cache-aware", action="store_true",
                    help="prefill = p1 (P - c) + p2 (P^2 - c^2) per request (see predict())")
    a = ap.parse_args()
    global CACHE_AWARE
    CACHE_AWARE = a.cache_aware
    rows = outside_rows()
    if a.sweep:
        rows += engine_rows(Path(a.sweep))
    md = report(rows)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    tag = "_cache_aware" if a.cache_aware else ""
    (out / f"prediction_check{tag}.md").write_text(md)
    (out / f"prediction_check{tag}.json").write_text(json.dumps(rows, indent=1))
    print(md)


if __name__ == "__main__":
    main()
