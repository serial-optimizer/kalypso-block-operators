"""Smoke runs of the M2 block operators through Kalypso (BLOCK_OPERATORS.md).

Not a benchmark: one run per setting, small inputs. The question is whether
each setting runs end to end on a real model and does what the design says:
  - every setting returns rows, with the expected number of LLM calls;
  - continued blocks are served from the prefix cache (cached tokens of the
    operators after the first, in the query's "stats");
  - operators overlap in time (activity windows in "stats");
  - answers are parsed (few unanswered / recovered / dropped rows).

Settings (arguments: BLOCK_OPERATORS.md, Quick start):
  MEDEC, the repo's 10-row sample, filter -> map (sentence ID) -> map (fix):
    row          Kalypso's default (per-row filter, row first)
    row_strict   per row, strict parse + condition_first layout (§11)
    m1_keys      M1: block filter, keys format, per-row maps
    blk_filter   block filter (select format), per-row maps
    fixed        block filter + block maps, reform=never
    reformed     the same, reform=always
    cost         the same, reform=cost (the default rule)
  ContractNLI, the repo's 10 contracts x 10 hypotheses,
  filter -> join -> map (explanation):
    cnli_row         Kalypso's default
    cnli_join        1 x 10 block join, per-row filter and map
    cnli_join_fixed  1 x 10 block join + block map, reform=never
    cnli_all         block filter (5) + block join + block map, reform=cost

The prefix cache is reset before every run (needs the server started with
VLLM_SERVER_DEV_MODE=1). Results: experiments/smoke_m2/results/<time>/.

Usage:
    python experiments/smoke_m2/run_smoke.py \
        --model Qwen/Qwen3-4B [--only row,fixed] [--port 8000]
"""
import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[2]
BENCHMARK = REPO / "vllm/kalypso/benchmark"
sys.path.insert(0, str(BENCHMARK))
import scenarios  # noqa: E402

MEDEC_CSV = BENCHMARK / "sample_data/MEDEC-TrainingSet-1000.csv"
CONTRACTS = BENCHMARK / "sample_data/contract-nli/contracts"
HYPOTHESES = BENCHMARK / "sample_data/contract-nli/hypotheses"


def medec_ops(filter_args=None, map_args=None):
    f = {"prompt": scenarios.MEDEC_ERROR_FILTER, "max_tokens": 128, **(filter_args or {})}
    m1 = {"prompt": scenarios.MEDEC_ERROR_SENTENCE_ID_MAP, **(map_args or {})}
    m2 = {"prompt": scenarios.MEDEC_CORRECTED_SENTENCE_MAP, **(map_args or {})}
    if map_args and "block_size" in map_args:
        m1["answer_tokens_per_row"], m2["answer_tokens_per_row"] = 12, 128
    return [{"op": "sem_filter", "args": f}, {"op": "sem_map", "args": m1},
            {"op": "sem_map", "args": m2}]


def cnli_ops(filter_args=None, join_args=None, map_args=None):
    return [
        {"op": "sem_filter", "args": {"prompt": scenarios.CONTRACT_NLI_VALID_CONTRACT,
                                      **(filter_args or {})}},
        {"op": "join", "args": {"instruction": scenarios.CONTRACT_NLI_ENTAILMENT_JOIN,
                                "right_table": str(HYPOTHESES), **(join_args or {})}},
        {"op": "sem_map", "args": {"prompt": scenarios.CONTRACT_NLI_EXPLAIN_ENTAILMENT,
                                   **(map_args or {})}},
    ]


BLOCK = 5
SETTINGS = {
    "row": ("medec", medec_ops()),
    "row_strict": ("medec", medec_ops({"strict_parse": True, "layout": "condition_first"},
                                      {"layout": "condition_first"})),
    "m1_keys": ("medec", medec_ops({"block_size": BLOCK, "answer_format": "keys"})),
    "blk_filter": ("medec", medec_ops({"block_size": BLOCK})),
    "fixed": ("medec", medec_ops({"block_size": BLOCK, "reform": "never"},
                                 {"block_size": BLOCK, "reform": "never"})),
    "reformed": ("medec", medec_ops({"block_size": BLOCK, "reform": "always"},
                                    {"block_size": BLOCK, "reform": "always"})),
    "cost": ("medec", medec_ops({"block_size": BLOCK}, {"block_size": BLOCK})),
    "cnli_row": ("cnli", cnli_ops()),
    "cnli_join": ("cnli", cnli_ops(join_args={"block_size": 10})),
    "cnli_join_fixed": ("cnli", cnli_ops(join_args={"block_size": 10, "reform": "never"},
                                         map_args={"block_size": 10, "reform": "never",
                                                   "answer_tokens_per_row": 64})),
    "cnli_all": ("cnli", cnli_ops({"block_size": 5}, {"block_size": 10},
                                  {"block_size": 10, "answer_tokens_per_row": 64})),
}


def post(base, path, body=None, timeout=1800):
    response = requests.post(f"{base}{path}", json=body, timeout=timeout)
    if response.status_code != 200:
        raise RuntimeError(f"{path}: HTTP {response.status_code}: {response.text[:2000]}")
    return response.json() if response.text else {}


def score_medec(result):
    """Filter accuracy against the labels over the 10 notes, and sentence-ID
    accuracy over the kept notes that have an error."""
    rows = list(csv.DictReader(open(MEDEC_CSV)))
    kept = {r["idx"]: [o["value"] for o in r["outputs"]] for r in result["results"]}
    correct = id_ok = with_error_kept = 0
    for i, row in enumerate(rows):
        has_error = row["Error Flag"].strip() == "1"
        correct += (i in kept) == has_error
        if has_error and i in kept and len(kept[i]) > 1:
            with_error_kept += 1
            match = re.search(r"\d+", str(kept[i][1]))
            id_ok += bool(match) and match.group() == row["Error Sentence ID"].strip()
    return {"filter_correct": f"{correct}/{len(rows)}", "kept": len(kept),
            "sentence_id_correct": f"{id_ok}/{with_error_kept}"}


def summarize(name, result, elapsed):
    stats = result.get("stats") or {}
    ops = stats.get("ops", {})
    line = {"setting": name, "latency_s": round(elapsed, 2),
            "rows_out": result.get("num_output_rows"),
            "requests": stats.get("total", {}).get("requests"),
            "prompt_tokens": stats.get("total", {}).get("prompt_tokens"),
            "cached_tokens": stats.get("total", {}).get("cached_tokens"),
            "computed_tokens": stats.get("total", {}).get("computed_tokens"),
            "output_tokens": stats.get("total", {}).get("completion_tokens"),
            "per_op": {label: {k: op.get(k) for k in
                               ("requests", "prompt_tokens", "cached_tokens", "completion_tokens",
                                "first_start", "last_end")}
                       for label, op in ops.items()},
            "counters": stats.get("counters", {})}
    return line


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--only", help="comma-separated setting names")
    args = parser.parse_args()
    base = f"http://localhost:{args.port}"
    names = args.only.split(",") if args.only else list(SETTINGS)

    out_dir = Path(__file__).resolve().parent / "results" / datetime.now().strftime("%Y-%m-%d_%H%M")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in names:
        workload, ops = SETTINGS[name]
        data_path = str(MEDEC_CSV if workload == "medec" else CONTRACTS)
        post(base, "/reset_prefix_cache")
        print(f"== {name}", flush=True)
        start = time.perf_counter()
        try:
            result = post(base, "/v1/semantic/query",
                          {"data_path": data_path, "ops": ops, "model_name": args.model})
        except Exception as error:   # keep going: one failing setting is a finding
            print(f"   FAILED: {error}", flush=True)
            summary.append({"setting": name, "error": str(error)[:2000]})
            continue
        elapsed = time.perf_counter() - start
        (out_dir / f"{name}.json").write_text(json.dumps(result, indent=1))
        line = summarize(name, result, elapsed)
        if workload == "medec":
            line.update(score_medec(result))
        summary.append(line)
        print("   " + json.dumps({k: v for k, v in line.items()
                                  if k not in ("per_op", "counters")}), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"results: {out_dir}")


if __name__ == "__main__":
    main()
