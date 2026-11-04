"""Trummer's block-join cost model (arXiv:2510.08489, Sections 4-5) on our
ContractNLI join: the batch sizes it chooses, and how its cost ranks the
layouts we measured.

His model (g = relative cost of generated tokens, t = token limit per call
minus the task description p):
  tokens per call       p + b1 s1 + b2 s2 + b1 b2 sigma s3              (Lemma 4.1)
  calls                 (r1 / b1) (r2 / b2)                             (Lemma 4.3)
  cost c(b1, b2)        calls * (p + b1 s1 + b2 s2 + b1 b2 sigma s3 g)  (Cor. 4.4)
  constraint            b1 s1 + b2 s2 + b1 b2 s3 sigma <= t             (Eq. 1)
  optimum (Thm 5.6)     b1* = [-s1 s2 + sqrt(s1^2 s2^2 + s1 s2 s3 sigma t)] / (s1 s3 sigma)
                        b2* = (t - b1* s1) / (s2 + b1* s3 sigma)        (Lemma 5.4)
With b2 capped at r2 (there are only r2 hypotheses) the integer optimum is
found by enumerating b1 in 1..r1, b2 in 1..r2 under the constraint.

Parameters are measured on our data with Qwen3-4B's tokenizer: s1, s2 from
the contract and hypothesis texts as Kalypso sends them, s3 and sigma from
the in-engine sweep (output tokens per passing pair; passing share of pairs
in the per-pair run), p from the per-pair prompt minus its two rows.

Usage:
    python experiments/trummer/trummer_check.py
"""
import json
import math
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONTRACTS = REPO / "vllm/kalypso/benchmark/sample_data/contract-nli/contracts"
HYPOTHESES = REPO / "medec/contract-nli/hypotheses"
SWEEP = REPO / "experiments/sweep_m3/results/2026-11-03_full"
MAX_MODEL_LEN = 16384
CAP = int(0.9 * MAX_MODEL_LEN)  # Kalypso's default block token cap


def median_runs():
    by = {}
    for line in open(SWEEP / "runs.jsonl"):
        r = json.loads(line)
        if "error" not in r:
            by.setdefault(r["setting"], []).append(r)
    return {k: sorted(v, key=lambda r: r["latency_s"])[len(v) // 2] for k, v in by.items()}


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    n = lambda text: len(tok.encode(text))
    contracts = [p.read_text().strip() for p in sorted(CONTRACTS.glob("*.txt"), key=lambda p: int(p.stem))]
    hyps = [p.read_text().strip() for p in sorted(HYPOTHESES.glob("*.txt"), key=lambda p: int(p.stem))]
    r1, r2 = len(contracts), len(hyps)
    s1 = sum(map(n, contracts)) / r1
    s2 = sum(map(n, hyps)) / r2
    runs = median_runs()
    pair = runs["join_pair"]
    sigma = pair["rows_out"] / (r1 * r2)
    # Per-pair prompt = p + s1 + s2 on average.
    p = pair["prompt_tokens"] / pair["requests"] - s1 - s2
    # s3: output tokens per passing pair in the 1 x j runs, minus ~2 tokens of DONE per call.
    s3s = []
    for j in (5, 10, 17):
        r = runs[f"join_j{j}"]
        s3s.append((r["output_tokens"] - 2 * r["requests"]) / max(1, r["rows_out"]))
    s3 = sum(s3s) / len(s3s)
    t = CAP - p
    g = 1.0

    def tokens(b1, b2):
        return b1 * s1 + b2 * s2 + b1 * b2 * sigma * s3

    def cost(b1, b2):
        return (r1 / b1) * (r2 / b2) * (p + b1 * s1 + b2 * s2 + b1 * b2 * sigma * s3 * g)

    b1_star = (-s1 * s2 + math.sqrt(s1 ** 2 * s2 ** 2 + s1 * s2 * s3 * sigma * t)) / (s1 * s3 * sigma)
    b2_star = (t - b1_star * s1) / (s2 + b1_star * s3 * sigma)
    feasible = [(cost(b1, b2), b1, b2) for b1 in range(1, r1 + 1) for b2 in range(1, r2 + 1)
                if tokens(b1, b2) <= t]
    best = min(feasible)
    best_1xj = min(c for c in feasible if c[1] == 1)

    measured = {"pair": runs["join_pair"]["latency_s"]}
    for j in (2, 5, 10, 17):
        measured[f"1x{j}"] = runs[f"join_j{j}"]["latency_s"]
    layouts = {"pair": (1, 1), "1x2": (1, 2), "1x5": (1, 5), "1x10": (1, 10), "1x17": (1, 17),
               "2x5": (2, 5), "2x10": (2, 10), "best": (best[1], best[2])}
    rows = []
    for name, (b1, b2) in layouts.items():
        rows.append({"layout": name if name != "best" else f"{best[1]}x{best[2]} (Trummer's choice)",
                     "b1": b1, "b2": b2, "trummer_tokens": round(cost(b1, b2)),
                     "calls": round((r1 / b1) * (r2 / b2), 1),
                     "in_engine_s": measured.get(name)})
    out = {"params": {"r1": r1, "r2": r2, "s1": round(s1, 1), "s2": round(s2, 1), "s3": round(s3, 2),
                      "sigma": round(sigma, 3), "p": round(p, 1), "t": round(t), "g": g},
           "continuous_optimum": {"b1": round(b1_star, 2), "b2": round(b2_star, 1)},
           "integer_optimum": {"b1": best[1], "b2": best[2], "cost": round(best[0])},
           "best_1xj": {"b2": best_1xj[2], "cost": round(best_1xj[0])},
           "layouts": rows}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/trummer_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
