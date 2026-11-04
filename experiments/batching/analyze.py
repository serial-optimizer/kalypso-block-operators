"""Summarize an ops_bench.py results folder: median per setting, plus agreement
of each setting's answers with the per-row ('1' or 'pair') answers of the same
repeat and selectivity.

Usage: python -I analyze.py experiments/batching/results/<folder> [...]
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

NUM = ["wall_s", "requests", "unanswered", "peak_kv", "prompt_tokens", "computed_tokens",
       "output_tokens", "max_reply_tokens", "prefill_s_sum", "decode_s_sum", "queue_s_sum",
       "accuracy", "kept"]


def agreement(a, ref):
    common = [k for k in ref if k in a]
    if not ref:
        return None
    # Unanswered rows count as disagreement.
    return round(sum(a[k] == ref[k] for k in common) / len(ref), 4)


def main():
    for folder in map(Path, sys.argv[1:]):
        runs = list(csv.DictReader((folder / "runs.csv").open()))
        answers = [json.loads(line) for line in (folder / "answers.jsonl").open()]
        refs = {(a["selectivity"], a["rep"]): a["answers"] for a in answers if a["setting"] in ("1", "pair")}
        agree = defaultdict(list)
        for a in answers:
            ref = refs.get((a["selectivity"], a["rep"]))
            if ref is not None:
                agree[(a["setting"], a["selectivity"])].append(agreement(a["answers"], ref))

        groups = defaultdict(list)
        for r in runs:
            groups[(r["setting"], r["selectivity"] or None)].append(r)
        out = folder / "summary.csv"
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["setting", "selectivity", "reps"] + NUM + ["agree_per_row"])
            for (setting, sel), rs in groups.items():
                vals = []
                for c in NUM:
                    xs = [float(r[c]) for r in rs if r.get(c) not in (None, "")]
                    vals.append(round(statistics.median(xs), 4) if xs else "")
                ag = [x for x in agree.get((setting, float(sel) if sel else None), []) if x is not None]
                w.writerow([setting, sel, len(rs)] + vals + [statistics.median(ag) if ag else ""])
        print(f"== {folder.name}")
        print(out.read_text())


if __name__ == "__main__":
    main()
