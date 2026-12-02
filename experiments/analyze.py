"""Turn experiments/results_l4/<wave>/runs.jsonl into tables and figures.

  .venv/bin/python experiments/analyze.py            # all waves present

Writes experiments/results_l4/summary.csv (one row per cell, medians over
repeats), per-wave CSV/Markdown tables and figures in report_l4/figures/.
Accuracy:
  MEDEC     first filter vs gold Error Flag (precision/recall/F1 on the
            output set), sentence-ID map vs gold Error Sentence ID.
  ContractNLI  output pairs vs the gold filter->join->filter result (F1),
            join pairs vs gold entailment.
  agreement Jaccard similarity of the output set with the same plan run per
            row by Kalypso (configuration a) in the same repeat.
"""

import os
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import workloads  # noqa: E402

RES = HERE / os.environ.get("KALYPSO_RESULTS", "results_l4")
DATA = HERE / "data_built"
FIG = HERE.parent / os.environ.get("KALYPSO_REPORT", "report_l4") / "figures"

MEDEC_GOLD = {}
CNLI_GOLD = {}


def medec_gold(path):
    if path not in MEDEC_GOLD:
        local = DATA / path.split("/data/")[1]
        rows = list(csv.DictReader(local.open(encoding="utf-8")))
        MEDEC_GOLD[path] = {str(i): r for i, r in enumerate(rows)}
    return MEDEC_GOLD[path]


def cnli_gold(n):
    if n not in CNLI_GOLD:
        CNLI_GOLD[n] = json.load((DATA / "cnli" / f"labels_n{n}.json").open())
    return CNLI_GOLD[n]


def prf(pred: set, gold: set):
    tp = len(pred & gold)
    p = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    r = tp / len(gold) if gold else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def jaccard(a: set, b: set):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


# ------------------------------------------------------------ output parsing

def outputs_of(rec):
    """Return (kind, output-set, per-row values) in a uniform form.

    MEDEC: set of row indices (str) that passed the first filter, values
    {row: [op outputs...]}.  ContractNLI: set of (contract, hypothesis).
    """
    resp = rec.get("response") or {}
    if rec["cell"]["block"] is None:
        res = resp.get("results", [])
        if "contracts" in rec["cell"]["data"]:
            if any(o["op"] == "join" for o in rec["cell"]["ops"]):
                s = {(str(r["idx"]), str(r["right_idx"])) for r in res}
            else:
                s = {(str(r["idx"]),) for r in res}
            return s, {}
        vals = {str(r["idx"]): r["outputs"] for r in res}
        return set(vals), vals
    outs = resp.get("outputs", [])
    if "contracts" in rec["cell"]["data"]:
        s = set()
        for o in outs:
            if o.get("parent") is not None:
                s.add((str(o["parent"]), str(o["right_id"])))
            else:
                s.add((str(o["rid"]),))
        return s, {}
    vals = {}
    for o in outs:
        labs = sorted(o["outputs"], key=lambda k: int(k.split(":")[0]) if k.split(":")[0].isdigit() else 0)
        vals[str(o["rid"])] = [o["outputs"][k] for k in labs]
    return set(vals), vals


def sentence_id(v):
    m = re.search(r"\d+", str(v or ""))
    return m.group(0) if m else None


def accuracy(rec):
    cell = rec["cell"]
    s, vals = outputs_of(rec)
    acc = {}
    if "medec" in cell["data"]:
        gold = medec_gold(cell["data"])
        has_filter = cell["ops"][0]["op"] == "sem_filter"
        if has_filter:
            fp = cell["ops"][0]["args"]["prompt"]
            m = re.search(r"older than (\d+) years", fp)
            if m:
                g = {i for i, r in gold.items() if int(r["Age"]) > int(m.group(1))}
            elif "female" in fp:
                g = {i for i, r in gold.items() if str(r["Female"]) == "1"}
            else:
                g = {i for i, r in gold.items() if str(r["Error Flag"]).strip() == "1"}
            acc["filter_p"], acc["filter_r"], acc["filter_f1"] = prf(s, g)
        # sentence id accuracy over output rows that truly have an error
        idx = 1 if has_filter else 0
        hits = tot = 0
        for i, v in vals.items():
            r = gold.get(i)
            if r is None or str(r["Error Flag"]).strip() != "1" or len(v) <= idx:
                continue
            tot += 1
            hits += sentence_id(v[idx]) == str(r["Error Sentence ID"]).strip()
        if tot:
            acc["sentid_acc"] = hits / tot
    else:
        n = int(re.search(r"contracts_n(\d+)", cell["data"]).group(1))
        G = cnli_gold(n)
        gold, meta = G["gold"], G["meta"]
        ops = cell["ops"]
        has_join = any(o["op"] == "join" for o in ops)
        if has_join:
            ent = {(c, h) for c, hs in gold.items() for h, v in hs.items() if v == "Entailment"}
            if ops[0]["op"] == "join":
                acc["join_p"], acc["join_r"], acc["join_f1"] = prf(s, ent)
            else:
                sel = next(k for k, v in workloads.CNLI_F1.items() if v[1] == ops[0]["args"]["prompt"])
                fh = str(workloads.CNLI_F1[sel][0])
                f1_pass = {c for c in gold if gold[c][fh] == "Entailment"}
                f2_true = set(meta["pair_filter_true"])
                want = {(c, h) for (c, h) in ent if c in f1_pass and (len(ops) < 3 or h in f2_true)}
                acc["e2e_p"], acc["e2e_r"], acc["e2e_f1"] = prf(s, want)
    return acc, s


# ------------------------------------------------------------ loading

def open_runs(path):
    """runs.jsonl as written by run.py, or gzipped as committed."""
    import gzip
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def load():
    recs = []
    for f in sorted(RES.glob("*/runs.jsonl*")):
        wave = f.parent.name
        for line in open_runs(f):
            r = json.loads(line)
            r["wave"] = wave
            recs.append(r)
    return recs


def base_id(cell_id):
    return re.sub(r"\.r\d+$", "", cell_id)


def config_fields(cell):
    b = cell["block"]
    ops = cell["ops"]
    f = {"config": "a_rowwise" if b is None else
         ("b_materialized" if b["mode"] == "materialized" else
          {"fixed": "c_fixed", "always": "d_always", "threshold": "d_threshold"}[b["policy"]])}
    for i, o in enumerate(ops):
        bs = o["args"].get("block_size")
        f[f"op{i}"] = o["op"]
        f[f"bs{i}"] = bs if bs is not None else ""
        if o["op"] == "join":
            f["shape"] = o["args"].get("join_shape", "1xj") if bs is not None else "pairs"
            f["k_left"] = o["args"].get("k", 1)
            f["top_k"] = o["args"].get("top_k", "")
    if b is not None:
        f.update(theta=b["theta"] if b["policy"] == "threshold" else "", linger_ms=b["linger_ms"],
                 ordering=b["ordering"], output_mode=b["output_mode"])
    return f


def main():
    recs = load()
    if not recs:
        print("no results")
        return
    # rowwise reference outputs per (group, repeat)
    ref = {}
    for r in recs:
        if r.get("ok") and r["cell"]["block"] is None:
            ops = [{"op": o["op"], "args": {k: v for k, v in o["args"].items() if k not in
                    ("block_size", "join_shape", "k", "top_k", "answer_tokens_per_row")}}
                   for o in r["cell"]["ops"]]
            ref[(r["cell"]["data"], json.dumps(ops, sort_keys=True), r["cell"]["repeat"])] = outputs_of(r)[0]

    def ref_for(r):
        """Rowwise output for the same data and the same plan without block args."""
        ops = []
        for o in r["cell"]["ops"]:
            a = {k: v for k, v in o["args"].items() if k not in
                 ("block_size", "join_shape", "k", "top_k", "answer_tokens_per_row")}
            ops.append({"op": o["op"], "args": a})
        key = (r["cell"]["data"], json.dumps(ops, sort_keys=True))
        for rep in (r["cell"]["repeat"], 0, 1, 2):
            if key + (rep,) in ref:
                return ref[key + (rep,)]
        return None

    per = defaultdict(list)
    for r in recs:
        if not r.get("ok"):
            per[(r["wave"], base_id(r["cell_id"]))].append({"failed": r.get("error", "")[:200]})
            continue
        acc, s = accuracy(r)
        rf = ref_for(r)
        m = r["metrics"]
        summ = r.get("summary") or {}
        row = {
            "latency": r["latency_sec"],
            "requests": m["requests"],
            "prompt_tokens": m["prompt_tokens"],
            "gen_tokens": m["generation_tokens"],
            "computed_prompt_tokens": m["prompt_tokens"] - m["prefix_cache_hits"],
            "cache_hit_rate": m["prefix_cache_hit_rate"],
            "peak_kv": r["peak_kv_usage"],
            "out_rows": len(s),
            "agreement": jaccard(s, rf) if rf is not None else None,
            "recovery_calls": summ.get("recovery_calls"),
            "unrecovered": sum(v for k, v in (summ.get("counters") or {}).items() if k.endswith("unrecovered")),
            "problems": sum(sum(d.get("problems", {}).values()) for d in (summ.get("by_op") or {}).values()),
            **acc,
        }
        fo = summ.get("first_output") or {}
        for st, t in fo.items():
            row[f"first_out_s{st}"] = t
        occ = [d.get("mean_occupancy") for d in (summ.get("by_op") or {}).values()]
        if len(occ) > 1 and occ[1] is not None:
            row["occupancy_op1"] = occ[1]
        per[(r["wave"], base_id(r["cell_id"]))].append(row)

    table = []
    for (wave, cid), runs in sorted(per.items()):
        cell = next(r["cell"] for r in recs if base_id(r["cell_id"]) == cid and r["wave"] == wave)
        good = [x for x in runs if "failed" not in x]
        row = {"wave": wave, "cell": cid, "repeats": len(good), "failed": len(runs) - len(good),
               **config_fields(cell)}
        keys = sorted({k for x in good for k in x})
        for k in keys:
            vals = [x[k] for x in good if x.get(k) is not None]
            if vals:
                row[k] = statistics.median(vals)
                if k == "latency" and len(vals) > 1:
                    row["latency_min"] = min(vals)
                    row["latency_max"] = max(vals)
        table.append(row)
    cols = sorted({k for r in table for k in r}, key=lambda k: (k not in ("wave", "cell"), k))
    out = RES / "summary.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(table)
    print(f"wrote {out} ({len(table)} cells)")
    json.dump(table, (RES / "summary.json").open("w"), indent=1, default=str)


if __name__ == "__main__":
    main()
