"""In-engine sweep for milestone 3: filter, map and join alone and in
pipelines, through Kalypso's query API (no engine change).

Every setting runs `--repeats` times, repeat-major (all settings once, then
again), with the prefix cache reset before every run. Each run's full reply
is saved, and one line per run is appended to runs.jsonl as soon as it ends,
so a partial sweep is still usable.

Isolation (data in medec/sweep_m3/, git-ignored, built by --prepare):
  medec_filter_*   MEDEC filter, first 64 notes of the full set
  medec_map_*      MEDEC sentence-ID map alone, same 64 notes
  rev{10,50,90}_*  reviews filter, 64 reviews at selectivity 0.1/0.5/0.9
  join_*           ContractNLI join alone, 10 contracts x 17 hypotheses
                   (pair = Kalypso's per-pair join; jN = 1 x N block join)
Pipelines (10 contracts x 17 hypotheses):
  fjm_*            filter -> join -> map (explanation)
  fjf_*            the spec's filter -> join -> filter

Settings ending in _row are Kalypso's default per-row execution (its layout and parse);
_strict is per row with strict_parse + condition_first (BLOCK_OPERATORS.md §11);
_bN is blocks of N; fixed pipelines continue blocks (reform=never) after a
per-row filter. fjf_jN_always / fjf_jN_cost re-form the blocks after the join
instead (reform=always, or the cost rule); run them with --only.

Every run also records peak_kv, the highest vllm:kv_cache_usage_perc (share
of the KV cache) seen while it ran (runs from 2026-12-01 on).

Usage:
    python experiments/sweep_m3/run_sweep.py --prepare
    python experiments/sweep_m3/run_sweep.py \
        --model Qwen/Qwen3-4B --repeats 3 --kv-tokens 50736 [--only a,b]
"""
import argparse
import csv
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments/smoke_m2"))
import run_smoke as smoke  # noqa: E402  (post, summarize, scenarios)

scenarios = smoke.scenarios


class KVSampler(threading.Thread):
    """Peak vllm:kv_cache_usage_perc (0-1) during a run, polled every 0.2 s
    (the same sampler as experiments/batching/ops_bench.py)."""

    def __init__(self, base):
        super().__init__(daemon=True)
        self.base, self.peak, self.stop = base, 0.0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                for line in requests.get(self.base + "/metrics", timeout=2).text.splitlines():
                    if line.startswith("vllm:kv_cache_usage_perc"):
                        self.peak = max(self.peak, float(line.split()[-1]))
            except requests.RequestException:
                pass
            self.stop.wait(0.2)
DATA = REPO / "medec/sweep_m3"
MEDEC_FULL = REPO / "medec/medec/MEDEC-TrainingSet-1000.csv"
MEDEC64 = DATA / "medec64.csv"
CONTRACTS = REPO / "vllm/kalypso/benchmark/sample_data/contract-nli/contracts"  # 10
HYPOTHESES = REPO / "medec/contract-nli/hypotheses"  # all 17
N_ROWS = 64

REVIEW_COND = "Does this review complain about the staff service?"
# Second filter of the spec's filter -> join -> filter, over (contract,
# hypothesis) pairs. Our own wording; not from the Kalypso scenarios.
CNLI_SECOND_FILTER = (
    "Does the hypothesis concern how the receiving party may use or share the "
    "confidential information (rather than what counts as confidential)?"
)


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(MEDEC_FULL, encoding="utf-8")))[:N_ROWS]
    with open(MEDEC64, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sys.path.insert(0, str(REPO / "experiments/batching"))
    import ops_bench
    for sel in (0.1, 0.5, 0.9):
        picked = ops_bench.load_reviews(N_ROWS, sel, seed=0)
        path = DATA / f"reviews{int(sel * 100)}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["data", "label"])
            for r in picked:
                w.writerow([r["text"], int(bool(r["label_error"]))])
    print(f"prepared {DATA}")


def filt(prompt, **kw):
    return {"op": "sem_filter", "args": {"prompt": prompt, "max_tokens": 128, **kw}}


def mapop(prompt, **kw):
    return {"op": "sem_map", "args": {"prompt": prompt, **kw}}


def join(**kw):
    return {"op": "join", "args": {"instruction": scenarios.CONTRACT_NLI_ENTAILMENT_JOIN,
                                   "right_table": str(HYPOTHESES), **kw}}


STRICT = {"strict_parse": True, "layout": "condition_first"}
NEVER = {"reform": "never"}


def settings():
    s = {}
    mf, mm = scenarios.MEDEC_ERROR_FILTER, scenarios.MEDEC_ERROR_SENTENCE_ID_MAP
    s["medec_filter_row"] = (MEDEC64, [filt(mf)])
    s["medec_filter_strict"] = (MEDEC64, [filt(mf, **STRICT)])
    for k in (4, 8, 16):
        s[f"medec_filter_b{k}"] = (MEDEC64, [filt(mf, block_size=k)])
    s["medec_map_row"] = (MEDEC64, [mapop(mm)])
    s["medec_map_strict"] = (MEDEC64, [mapop(mm, layout="condition_first")])
    for k in (4, 8, 16):
        s[f"medec_map_b{k}"] = (MEDEC64, [mapop(mm, block_size=k, answer_tokens_per_row=12)])
    for sel in (10, 50, 90):
        path = DATA / f"reviews{sel}.csv"
        s[f"rev{sel}_row"] = (path, [filt(REVIEW_COND)])
        s[f"rev{sel}_strict"] = (path, [filt(REVIEW_COND, **STRICT)])
        for k in (8, 16):
            s[f"rev{sel}_b{k}"] = (path, [filt(REVIEW_COND, block_size=k)])
    s["join_pair"] = (CONTRACTS, [join()])
    for j in (2, 5, 10, 17):
        s[f"join_j{j}"] = (CONTRACTS, [join(block_size=j)])
    cf, ce = scenarios.CONTRACT_NLI_VALID_CONTRACT, scenarios.CONTRACT_NLI_EXPLAIN_ENTAILMENT
    s["fjm_row"] = (CONTRACTS, [filt(cf), join(), mapop(ce)])
    for j in (5, 10, 17):
        s[f"fjm_j{j}_fixed"] = (CONTRACTS, [filt(cf), join(block_size=j, **NEVER),
                                            mapop(ce, block_size=j, answer_tokens_per_row=64, **NEVER)])
    s["fjf_row"] = (CONTRACTS, [filt(cf), join(), filt(CNLI_SECOND_FILTER)])
    for j in (10, 17):
        s[f"fjf_j{j}_fixed"] = (CONTRACTS, [filt(cf), join(block_size=j, **NEVER),
                                            filt(CNLI_SECOND_FILTER, block_size=j, **NEVER)])
    # Keep against re-form after the join: "always" re-packs the join's live
    # rows into new blocks of j; "cost" lets controller/strategy.py decide.
    for j in (10, 17):
        for policy in ("always", "cost"):
            s[f"fjf_j{j}_{policy}"] = (CONTRACTS, [
                filt(cf), join(block_size=j, reform=policy),
                filt(CNLI_SECOND_FILTER, block_size=j, reform=policy)])
    # block_size "auto" (controller/autobatch.py) on every operator; the
    # rest of each query as above. Run with --only.
    AUTO = {"block_size": "auto"}
    s["medec_filter_auto"] = (MEDEC64, [filt(mf, **AUTO)])
    s["medec_map_auto"] = (MEDEC64, [mapop(mm, answer_tokens_per_row=12, **AUTO)])
    for sel in (50, 90):
        s[f"rev{sel}_auto"] = (DATA / f"reviews{sel}.csv", [filt(REVIEW_COND, **AUTO)])
    s["join_auto"] = (CONTRACTS, [join(**AUTO)])
    s["fjm_auto"] = (CONTRACTS, [filt(cf, **AUTO), join(**AUTO),
                                 mapop(ce, answer_tokens_per_row=64, **AUTO)])
    s["fjf_auto"] = (CONTRACTS, [filt(cf, **AUTO), join(**AUTO), filt(CNLI_SECOND_FILTER, **AUTO)])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--kv-tokens", type=int, required=False,
                    help="KV cache size from the server log, recorded with every run")
    ap.add_argument("--only")
    ap.add_argument("--out")
    ap.add_argument("--first-repeat", type=int, default=1,
                    help="resume an interrupted sweep: start at this repeat number")
    ap.add_argument("--skip-first", default="",
                    help="with --first-repeat: settings already done in that repeat")
    a = ap.parse_args()
    if a.prepare:
        return prepare()
    base = f"http://localhost:{a.port}"
    all_settings = settings()
    names = a.only.split(",") if a.only else [
        n for n in all_settings if not n.endswith(("_auto", "_always", "_cost"))]
    out = Path(a.out) if a.out else HERE / "results" / datetime.now().strftime("%Y-%m-%d_%H%M")
    out.mkdir(parents=True, exist_ok=True)
    skip = set(filter(None, a.skip_first.split(",")))
    cfg_path = out / "config.json" if a.first_repeat == 1 else out / f"config.r{a.first_repeat}.json"
    cfg_path.write_text(json.dumps(
        {"model": a.model, "kv_tokens": a.kv_tokens, "repeats": a.repeats, "names": names,
         "settings": {n: {"data": str(all_settings[n][0]), "ops": all_settings[n][1]} for n in names}},
        indent=1))
    log = open(out / "runs.jsonl", "a")
    for rep in range(a.first_repeat, a.repeats + 1):
        for name in names:
            if rep == a.first_repeat and name in skip:
                continue
            data, ops = all_settings[name]
            smoke.post(base, "/reset_prefix_cache")
            sampler = KVSampler(base)
            sampler.start()
            start = time.perf_counter()
            try:
                result = smoke.post(base, "/v1/semantic/query",
                                    {"data_path": str(data), "ops": ops, "model_name": a.model})
                line = smoke.summarize(name, result, time.perf_counter() - start)
                (out / f"{name}.r{rep}.json").write_text(json.dumps(result, indent=1))
            except Exception as error:  # one failing setting is a finding; keep going
                line = {"setting": name, "error": str(error)[:2000]}
            finally:
                sampler.stop.set()
                sampler.join()
            line.update(repeat=rep, kv_tokens=a.kv_tokens, peak_kv=round(sampler.peak, 4),
                        at=datetime.now().isoformat(timespec="seconds"))
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(f"r{rep} {name}: " + (f"FAILED {line['error'][:200]}" if "error" in line else
                  f"{line['latency_s']} s, {line['requests']} calls, rows {line['rows_out']}"),
                  flush=True)
    print(f"done: {out}", flush=True)


if __name__ == "__main__":
    main()
