"""Accuracy against labels, per row vs blocks.

Scores a sweep's saved replies against labels (--score; with --m3, the
in-engine sweep's own inputs, as in
experiments/sweep_m3/results/2026-11-03_full/accuracy_m3.md). It can also run
the same settings on held-out inputs (--prepare, then a run); that held-out
run has not been done yet.

Labels:
  MEDEC        Error Flag (filter) and Error Sentence ID (sentence-ID map), from
               the 1,000-note training set. Held-out notes: a seeded sample of
               rows 64-999 (the M3 sweep used rows 0-63).
  ContractNLI  the official Stanford release (train/dev/test.json, downloaded by
               --prepare), matched to our contract files by their text. A
               (contract, hypothesis) pair should be kept by the entailment join
               iff its label is Entailment. Held-out contracts: a seeded sample
               of those not in the M3 sample and no longer than its longest.

Usage (server running, as in experiments/sweep_m3):
  python -I experiments/accuracy/run_accuracy.py --prepare [--medec-rows 300 --contracts 30]
  python -I experiments/accuracy/run_accuracy.py --model M --kv-tokens N --out DIR [--only a,b]
  python -I experiments/accuracy/run_accuracy.py --score DIR
  python -I experiments/accuracy/run_accuracy.py --score experiments/sweep_m3/results/2026-11-03_full --m3
      (scores the M3 sweep's saved replies: 64 notes, the 10 sample contracts)
"""
import argparse
import csv
import gzip
import io
import json
import random
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments/sweep_m3"))
sys.path.insert(0, str(REPO / "experiments/smoke_m2"))

DATA = REPO / "medec/accuracy"
MEDEC_FULL = REPO / "medec/medec/MEDEC-TrainingSet-1000.csv"
ALL_CONTRACTS = REPO / "medec/contract-nli/contracts"
SAMPLE_CONTRACTS = REPO / "vllm/kalypso/benchmark/sample_data/contract-nli/contracts"
OFFICIAL = REPO / "medec/contract-nli-official"
OFFICIAL_URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
M3_ROWS = 64


def norm(text, n=200):
    return re.sub(r"\s+", " ", text).strip()[:n]


def official_labels():
    """{normalized contract prefix: {nda-N: choice}} from the official release."""
    if not (OFFICIAL / "train.json").exists():
        OFFICIAL.mkdir(parents=True, exist_ok=True)
        blob = urllib.request.urlopen(OFFICIAL_URL, timeout=300).read()
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for name in ("train.json", "dev.json", "test.json"):
                member = next(m for m in z.namelist() if m.endswith("/" + name))
                (OFFICIAL / name).write_bytes(z.read(member))
    out = {}
    for split in ("train", "dev", "test"):
        for d in json.load(open(OFFICIAL / f"{split}.json"))["documents"]:
            ann = d["annotation_sets"][0]["annotations"]
            out[norm(d["text"])] = {k: v["choice"] for k, v in ann.items()}
    return out


def gold_for(contract_dir):
    labels = official_labels()
    gold = {}
    for p in sorted(Path(contract_dir).glob("*.txt")):
        key = norm(p.read_text(encoding="utf-8"))
        if key not in labels:
            raise SystemExit(f"{p} not found in the official ContractNLI release")
        gold[p.name] = labels[key]
    return gold


def prepare(medec_rows, n_contracts, seed=0):
    DATA.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(MEDEC_FULL, encoding="utf-8")))
    picked = sorted(random.Random(seed).sample(range(M3_ROWS, len(rows)), medec_rows))
    with open(DATA / "medec.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows[i] for i in picked)
    sample = {norm(p.read_text(encoding="utf-8")) for p in SAMPLE_CONTRACTS.glob("*.txt")}
    longest = max(len(p.read_text(encoding="utf-8")) for p in SAMPLE_CONTRACTS.glob("*.txt"))
    pool = sorted((p for p in ALL_CONTRACTS.glob("*.txt")
                   if norm(p.read_text(encoding="utf-8")) not in sample
                   and len(p.read_text(encoding="utf-8")) <= longest), key=lambda p: int(p.stem))
    chosen = sorted(random.Random(seed).sample(pool, n_contracts), key=lambda p: int(p.stem))
    cdir = DATA / "contracts"
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir()
    for p in chosen:
        shutil.copyfile(p, cdir / p.name)
    gold = gold_for(cdir)
    (DATA / "gold_contracts.json").write_text(json.dumps(gold, indent=1))
    (DATA / "gold_m3_sample.json").write_text(json.dumps(gold_for(SAMPLE_CONTRACTS), indent=1))
    (DATA / "prepare.json").write_text(json.dumps(
        {"seed": seed, "medec_rows": picked, "contracts": [p.name for p in chosen]}, indent=1))
    pos = sum(v == "Entailment" for g in gold.values() for v in g.values())
    print(f"prepared {DATA}: {medec_rows} MEDEC notes, {len(chosen)} contracts "
          f"({pos}/{len(chosen) * 17} entailed pairs)")


def settings():
    import run_sweep as rs
    mf = rs.scenarios.MEDEC_ERROR_FILTER
    mm = rs.scenarios.MEDEC_ERROR_SENTENCE_ID_MAP
    medec, contracts = DATA / "medec.csv", DATA / "contracts"
    auto = {"block_size": "auto"}
    s = {"medec_filter_row": (medec, [rs.filt(mf)]),
         "medec_filter_strict": (medec, [rs.filt(mf, **rs.STRICT)])}
    for k in (4, 8, 16):
        s[f"medec_filter_b{k}"] = (medec, [rs.filt(mf, block_size=k)])
    s["medec_filter_auto"] = (medec, [rs.filt(mf, **auto)])
    s["medec_map_row"] = (medec, [rs.mapop(mm)])
    s["medec_map_strict"] = (medec, [rs.mapop(mm, layout="condition_first")])
    for k in (4, 8, 16):
        s[f"medec_map_b{k}"] = (medec, [rs.mapop(mm, block_size=k, answer_tokens_per_row=12)])
    s["medec_map_auto"] = (medec, [rs.mapop(mm, answer_tokens_per_row=12, **auto)])
    s["join_pair"] = (contracts, [rs.join()])
    for j in (5, 10, 17):
        s[f"join_j{j}"] = (contracts, [rs.join(block_size=j)])
    s["join_auto"] = (contracts, [rs.join(**auto)])
    return s


def run(a):
    import run_smoke as smoke  # imported by run_sweep's path setup
    base = f"http://localhost:{a.port}"
    all_settings = settings()
    names = a.only.split(",") if a.only else list(all_settings)
    out = Path(a.out) if a.out else HERE / "results" / datetime.now().strftime("%Y-%m-%d_%H%M")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        {"model": a.model, "kv_tokens": a.kv_tokens, "repeats": a.repeats, "names": names,
         "prepare": json.loads((DATA / "prepare.json").read_text()),
         "settings": {n: {"data": str(all_settings[n][0]), "ops": all_settings[n][1]} for n in names}},
        indent=1))
    shutil.copyfile(DATA / "gold_contracts.json", out / "gold_contracts.json")
    shutil.copyfile(DATA / "medec.csv", out / "medec.csv")
    log = open(out / "runs.jsonl", "a")
    for rep in range(1, a.repeats + 1):
        for name in names:
            data, ops = all_settings[name]
            smoke.post(base, "/reset_prefix_cache")
            start = time.perf_counter()
            try:
                result = smoke.post(base, "/v1/semantic/query",
                                    {"data_path": str(data), "ops": ops, "model_name": a.model},
                                    timeout=7200)
                line = smoke.summarize(name, result, time.perf_counter() - start)
                (out / f"{name}.r{rep}.json").write_text(json.dumps(result, indent=1))
            except Exception as error:
                line = {"setting": name, "error": str(error)[:2000]}
            line.update(repeat=rep, kv_tokens=a.kv_tokens, at=datetime.now().isoformat(timespec="seconds"))
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(f"r{rep} {name}: " + (f"FAILED {line['error'][:200]}" if "error" in line else
                  f"{line['latency_s']} s, {line['requests']} calls, rows {line['rows_out']}"), flush=True)
    print(f"done: {out}", flush=True)
    score(out, m3=False)


# ---------- scoring ----------

def load(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_text())


def kept_rows(result):
    return {int(r["idx"]): (str(r["outputs"][-1]["value"]).strip() if r["outputs"] else "")
            for r in result["results"]}


def kept_pairs(result, prefixes):
    """Set of (contract file, nda-N) the join kept."""
    out = set()
    for r in result["results"]:
        texts = [str(m.get("content", "")) for m in r["input_context"]]
        flat = norm(" ".join(texts), 10 ** 9)
        label = next((m.group(1) for t in texts for m in [re.search(r"LABEL_ID: (nda-\d+)", t)] if m), None)
        contract = next((f for f, pre in prefixes.items() if pre in flat), None)
        out.add((contract, label))
    return out


def prf(pred, gold_pos, universe):
    tp = len(pred & gold_pos)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold_pos) if gold_pos else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    acc = sum((x in pred) == (x in gold_pos) for x in universe) / len(universe)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "accuracy": round(acc, 3), "kept": len(pred), "gold_pos": len(gold_pos)}


def block_k(name, result):
    m = re.search(r"_b(\d+)$", name)
    if m:
        return int(m.group(1))
    for key, c in (result.get("stats", {}).get("counters") or {}).items():
        if ":" in key and isinstance(c, dict) and c.get("block_sizes"):
            return max(int(x) for x in c["block_sizes"])
    return 1


def score(out, m3):
    out = Path(out)
    if m3:
        rows = list(csv.DictReader(open(MEDEC_FULL, encoding="utf-8")))[:M3_ROWS]
        gold = gold_for(SAMPLE_CONTRACTS)
        cdir = SAMPLE_CONTRACTS
    else:
        rows = list(csv.DictReader(open(out / "medec.csv", encoding="utf-8")))
        gold = json.loads((out / "gold_contracts.json").read_text())
        cdir = DATA / "contracts"
    flag = {i: r["Error Flag"].strip() == "1" for i, r in enumerate(rows)}
    sid = {i: r["Error Sentence ID"].strip() for i, r in enumerate(rows) if flag[i]}
    prefixes = {f: norm((cdir / f).read_text(encoding="utf-8")) for f in gold}
    universe = {(f, h) for f, g in gold.items() for h in g}
    gold_pos = {(f, h) for f, g in gold.items() for h, v in g.items() if v == "Entailment"}

    table = []
    for p in sorted(set(out.glob("*.r1.json")) | set(out.glob("*.r1.json.gz"))):
        name = p.name.split(".r1.")[0]
        res = load(p)
        row = {"setting": name}
        if name.startswith("medec_filter"):
            kept = kept_rows(res)
            pred = {i for i in flag if i in kept}
            row.update(prf(pred, {i for i in flag if flag[i]}, set(flag)))
            k = block_k(name, res)
            if k > 1:
                # Rows of one block answered alike (all kept or all dropped),
                # vs what independent answers at the kept rate would give.
                n = len(flag)
                blocks = [sum(i in pred for i in range(b, min(b + k, n))) for b in range(0, n, k)]
                sizes = [min(k, n - b) for b in range(0, n, k)]
                q = len(pred) / n
                row["uniform_blocks"] = f"{sum(c in (0, m) for c, m in zip(blocks, sizes))}/{len(blocks)}"
                row["uniform_chance"] = round(sum(q ** m + (1 - q) ** m for m in sizes) / len(blocks), 2)
        elif name.startswith("medec_map"):
            ans = kept_rows(res)
            hits = [re.search(r"\d+", ans.get(i, "")) for i in sid]
            row["accuracy"] = round(sum(bool(h) and h.group() == sid[i] for h, i in zip(hits, sid)) / len(sid), 3)
            row["n"] = len(sid)
        elif name.startswith("join"):
            pred = kept_pairs(res, prefixes)
            unmatched = sum(c is None or h is None for c, h in pred)
            row.update(prf(pred & universe, gold_pos, universe))
            row["unmatched"] = unmatched
        else:
            continue
        table.append(row)

    cols = ["setting", "accuracy", "precision", "recall", "f1", "kept", "gold_pos", "n", "unmatched", "uniform_blocks", "uniform_chance"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table:
        lines.append("| " + " | ".join("" if row.get(c) is None else str(row[c]) for c in cols) + " |")
    md = (f"Accuracy against labels ({'M3 sweep inputs' if m3 else 'held-out inputs'}): "
          f"{len(rows)} MEDEC notes ({len(sid)} with an error), {len(gold)} contracts "
          f"({len(gold_pos)}/{len(universe)} entailed pairs)\n\n" + "\n".join(lines) + "\n")
    (out / ("accuracy_m3.md" if m3 else "accuracy.md")).write_text(md)
    (out / ("accuracy_m3.json" if m3 else "accuracy.json")).write_text(json.dumps(table, indent=1))
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--medec-rows", type=int, default=300)
    ap.add_argument("--contracts", type=int, default=30)
    ap.add_argument("--score")
    ap.add_argument("--m3", action="store_true", help="with --score: M3 sweep inputs")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--kv-tokens", type=int)
    ap.add_argument("--only")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.prepare:
        return prepare(a.medec_rows, a.contracts)
    if a.score:
        return score(a.score, a.m3)
    run(a)


if __name__ == "__main__":
    main()
