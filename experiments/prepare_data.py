"""Build the workload inputs (deterministic, seed 0).

Outputs under experiments/data_built/:
  medec/medec_n{N}_sel{S}.csv     MEDEC notes with an error-note share of S%
                                  (controls the first filter's selectivity)
  cnli/contracts_n{N}/<i>.txt     ContractNLI NDAs of at most MAX_CHARS characters
  cnli/hypotheses/<i>.txt         the 17 ContractNLI hypotheses (right relation)
  cnli/labels.json                gold labels: contract x hypothesis -> choice,
                                  hand labels for the pair filter, metadata
  stats.json                      dataset statistics (row counts, token lengths)

Inputs: medec/medec/MEDEC-TrainingSet-1000.csv and the official ContractNLI
release (medec/cnli-official/contract-nli/{train,dev,test}.json).
"""

import argparse
import csv
import json
import random
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "medec"
OUT = Path(__file__).resolve().parent / "data_built"

# The pair filter's predicate (second filter of filter -> join -> filter) and
# its hand labels: does the hypothesis grant a permission ("may")?
PAIR_FILTER_PERMISSION = {"nda-3", "nda-5", "nda-7", "nda-12", "nda-13", "nda-17", "nda-20"}

MAX_CHARS = 8000


def build_medec(n: int, shares, seed: int = 0):
    rows = list(csv.DictReader((SRC / "medec" / "MEDEC-TrainingSet-1000.csv").open(encoding="utf-8")))
    err = [r for r in rows if str(r["Error Flag"]).strip() == "1"]
    ok = [r for r in rows if str(r["Error Flag"]).strip() == "0"]
    out_dir = OUT / "medec"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for share in shares:
        rng = random.Random(seed)
        ne = round(n * share / 100)
        pick = rng.sample(err, ne) + rng.sample(ok, n - ne)
        rng.shuffle(pick)
        path = out_dir / f"medec_n{n}_sel{share}.csv"
        keep = ["data", "Text ID", "Error Flag", "Error Type", "Error Sentence ID",
                "Error Sentence", "Corrected Sentence"]
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keep, extrasaction="ignore")
            w.writeheader()
            w.writerows(pick)
        stats[path.name] = {"rows": n, "error_share": ne / n,
                            "chars_mean": statistics.mean(len(r["data"]) for r in pick)}
    return stats


AGE = re.compile(r"(\d{1,3})[- ](?:year|yr)s?[- ]old", re.I)
FEMALE = re.compile(r"\b(woman|girl|female|lady)\b", re.I)
MALE = re.compile(r"\b(man|boy|male|gentleman)\b", re.I)


def build_medec_attr(n: int, seed: int = 0):
    """64 notes with an explicit age and an unambiguous sex (gold for the
    simple filters), half of them with an injected error (for the maps).
    Selectivity of the age filter is set by its threshold; the thresholds
    for 25/50/75 % are stored in stats."""
    rows = list(csv.DictReader((SRC / "medec" / "MEDEC-TrainingSet-1000.csv").open(encoding="utf-8")))
    ok = []
    for r in rows:
        head = r["Text"][:200]
        m = AGE.search(r["Text"])
        f, mm = bool(FEMALE.search(head)), bool(MALE.search(head))
        if m and (f != mm):
            r["Age"] = int(m.group(1))
            r["Female"] = int(f)
            ok.append(r)
    rng = random.Random(seed)
    err = [r for r in ok if str(r["Error Flag"]).strip() == "1"]
    no = [r for r in ok if str(r["Error Flag"]).strip() == "0"]
    pick = rng.sample(err, n // 2) + rng.sample(no, n - n // 2)
    rng.shuffle(pick)
    ages = sorted(r["Age"] for r in pick)
    # threshold T: "older than T" passes the share s of notes
    thr = {}
    for share in (25, 50, 75):
        target = round(n * share / 100)
        best = min(range(0, 101), key=lambda t: abs(sum(a > t for a in ages) - target))
        thr[share] = {"older_than": best, "pass": sum(a > best for a in ages) / n}
    path = OUT / "medec" / f"medec_attr_n{n}.csv"
    keep = ["data", "Text ID", "Age", "Female", "Error Flag", "Error Type", "Error Sentence ID",
            "Error Sentence", "Corrected Sentence"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keep, extrasaction="ignore")
        w.writeheader()
        w.writerows(pick)
    return {path.name: {"rows": n, "age_thresholds": thr,
                        "female_share": sum(r["Female"] for r in pick) / n}}


def build_cnli(n: int, seed: int = 0):
    docs = []
    labels_meta = None
    for split in ("train", "dev", "test"):
        d = json.load((SRC / "cnli-official" / "contract-nli" / f"{split}.json").open())
        labels_meta = d["labels"]
        for doc in d["documents"]:
            doc["_split"] = split
            docs.append(doc)
    short = [d for d in docs if len(d["text"]) <= MAX_CHARS]
    rng = random.Random(seed)
    pick = rng.sample(short, n)
    cdir = OUT / "cnli" / f"contracts_n{n}"
    cdir.mkdir(parents=True, exist_ok=True)
    hyp_ids = sorted(labels_meta, key=lambda s: int(s.split("-")[1]))
    hdir = OUT / "cnli" / "hypotheses"
    hdir.mkdir(parents=True, exist_ok=True)
    for i, h in enumerate(hyp_ids, 1):
        (hdir / f"{i}.txt").write_text(labels_meta[h]["hypothesis"], encoding="utf-8")
    gold = {}
    for i, doc in enumerate(pick, 1):
        (cdir / f"{i}.txt").write_text(doc["text"], encoding="utf-8")
        ann = doc["annotation_sets"][0]["annotations"]
        gold[str(i)] = {str(j): ann[h]["choice"] for j, h in enumerate(hyp_ids, 1)}
    meta = {
        "hypothesis_ids": {str(j): h for j, h in enumerate(hyp_ids, 1)},
        "hypotheses": {str(j): labels_meta[h]["hypothesis"] for j, h in enumerate(hyp_ids, 1)},
        "pair_filter_true": sorted(str(j) for j, h in enumerate(hyp_ids, 1) if h in PAIR_FILTER_PERMISSION),
        "contracts": {str(i): {"id": d["id"], "file": d["file_name"], "split": d["_split"],
                               "chars": len(d["text"])} for i, d in enumerate(pick, 1)},
    }
    path = OUT / "cnli" / f"labels_n{n}.json"
    json.dump({"gold": gold, "meta": meta}, path.open("w"), indent=1)
    ent = {j: sum(gold[c][j] == "Entailment" for c in gold) / n for j in meta["hypothesis_ids"]}
    return {f"contracts_n{n}": {"rows": n, "chars_mean": statistics.mean(len(d["text"]) for d in pick),
                                "entailment_rate_by_hypothesis": ent,
                                "pool_le_max_chars": len(short), "pool_total": len(docs)}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--medec-n", type=int, default=64)
    ap.add_argument("--cnli-n", type=int, nargs="+", default=[24, 8])
    a = ap.parse_args()
    stats = {"medec": build_medec(a.medec_n, (25, 50, 75))}
    stats["medec"].update(build_medec(16, (50,)))
    stats["medec"].update(build_medec_attr(64))
    for n in a.cnli_n:
        stats.setdefault("cnli", {}).update(build_cnli(n))
    json.dump(stats, (OUT / "stats.json").open("w"), indent=1)
    print(json.dumps(stats, indent=1)[:3000])
