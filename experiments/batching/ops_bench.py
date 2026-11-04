"""Block vs tuple-wise execution of filter, map and join, outside Kalypso.

Talks to vLLM's OpenAI API directly (like RQ1), so the comparison measures the
engine, not Kalypso's scheduler. Every request of a run is sent at once and
vLLM batches and queues them. The prefix cache is reset before each run.

Operators (all on the Kalypso paper's workloads):
  filter    MEDEC "does the note contain a medical error?"
            per row: TRUE/FALSE.  block: the numbers of the notes with an
            error, then DONE (output grows with selectivity, not block size).
  map_id    MEDEC "which sentence has the error?" on notes that have one.
            per row: an integer.  block: one "<note>: <id>" line per note.
  map_fix   MEDEC "rewrite the erroneous sentence" (long output per row).
            per row: the sentence.  block: one "<note>: <sentence>" line per note.
  join      ContractNLI contracts x hypotheses, "does the contract entail it?"
            pair:  one request per (contract, hypothesis), contract first so
                   its KV is shared by the prefix cache (Kalypso's layout).
            1xj:   one contract + j hypotheses, returns matching hypothesis numbers.
            kxj:   k contracts + j hypotheses, returns matching "C<a>-H<b>" pairs.

Block replies must end with DONE. A reply without it (or cut off by
max_tokens) counts as unanswered for all its rows. Out-of-range and repeated
numbers are ignored. Correctness is reported against labels where they exist
(filter, map_id) and, for every operator, as agreement with the per-row run
(computed by analyze.py from answers.jsonl).

Needs: VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-4B --gpu-memory-utilization 0.5
       --enable-prompt-tokens-details   (KALYPSO_MAX_MODEL_LEN=16384)

Examples:
  python -I ops_bench.py --op filter --rows 64 --blocks 1,4,8,16,32
  python -I ops_bench.py --op filter --rows 64 --selectivity 0.1,0.5,0.9
  python -I ops_bench.py --op join --contracts 10 --hypotheses 10 --blocks pair,1x5,1x10,2x5
"""
import argparse
import csv
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(REPO / "vllm/kalypso/benchmark"))
import scenarios  # noqa: E402
import vllm_metrics  # noqa: E402

DATA = REPO / "vllm/kalypso/benchmark/sample_data"
# Full 1,000-row MEDEC from the README's Google Drive folder (git-ignored);
# the repo's sample_data copy has only 10 rows.
MEDEC_FULL = REPO / "medec/medec/MEDEC-TrainingSet-1000.csv"
MEDEC_CSV = MEDEC_FULL if MEDEC_FULL.exists() else DATA / "MEDEC-TrainingSet-1000.csv"
NLI = DATA / "contract-nli"
SYSTEM = "You are a careful analyst. Judge each item independently of the others."
END = "DONE"

# ---------------------------------------------------------------- data


def load_medec(n, selectivity, error_only, seed):
    rows = list(csv.DictReader(MEDEC_CSV.open()))
    for r in rows:
        r["label_error"] = r["Error Flag"] == "1"
        r["label_sid"] = int(r["Error Sentence ID"]) if r["label_error"] else None
    rng = random.Random(seed)
    if error_only:
        pool = [r for r in rows if r["label_error"]]
        return pool[:n]
    if selectivity is None:
        return rows[:n]
    pos = [r for r in rows if r["label_error"]]
    neg = [r for r in rows if not r["label_error"]]
    k = round(n * selectivity)
    picked = pos[:k] + neg[:n - k]
    rng.shuffle(picked)
    return picked


def load_reviews(n, selectivity, seed):
    """RQ1's labeled restaurant reviews (medium length). The model answers these
    reliably, so label-controlled selectivity is close to the model's actual
    selectivity (unlike MEDEC). More than one filler seed gives enough
    distinct positives for high selectivities."""
    sys.path.insert(0, str(HERE.parent / "rq1_block_filter"))
    import block_vs_row as rq1
    pos, neg = [], []
    for s in range(7, 7 + 16):  # 16 filler seeds: enough for 512 rows at sel. 0.1
        for i, (text, label) in enumerate(rq1.make_rows("medium", seed=s)):
            row = {"Text ID": f"r{s}-{i}", "text": text, "label_error": label}
            (pos if label else neg).append(row)
    k = round(n * (0.5 if selectivity is None else selectivity))
    if k > len(pos) or n - k > len(neg):
        raise SystemExit(f"not enough reviews for n={n}, selectivity={selectivity}")
    picked = pos[:k] + neg[:n - k]
    random.Random(seed).shuffle(picked)
    return picked


def load_nli(n_contracts, n_hyp):
    contracts = sorted((NLI / "contracts").glob("*.txt"), key=lambda p: int(p.stem))[:n_contracts]
    hyps = sorted((NLI / "hypotheses").glob("*.txt"), key=lambda p: int(p.stem))[:n_hyp]

    def hyp_text(p):
        t = p.read_text()
        return t.split("HYPOTHESIS:", 1)[1].strip() if "HYPOTHESIS:" in t else t.strip()

    return ([(p.stem, p.read_text().strip()) for p in contracts],
            [(p.stem, hyp_text(p)) for p in hyps])


# ---------------------------------------------------------------- requests


def chat(args, user, max_tokens):
    return {"model": args.model, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}


def note_text(r):
    return r["text"] if "text" in r else r["Sentences"].strip()


# Qwen3-4B (no thinking) answered "no" to nearly every review with RQ1's long
# condition and its exclusions (9/16 correct, 1 "yes"); this short form got
# 13/16 (2026-11-01). Accuracy isn't the goal; tracking the labels is, so
# that label-controlled selectivity moves the model's selectivity.
REVIEW_COND = "Does this review complain about the staff service?"
FILTER_ASK_ROW = "Answer with exactly one word: TRUE or FALSE."
FILTERS = ("filter", "reviews")
FILTER_ASK_BLOCK = (f"List the numbers of the notes that contain an error, separated by commas, "
                    f"then write {END} on its own line. If no note contains an error, write NONE "
                    f"and then {END}. Write nothing else.")
# Block maps need their own instruction: the per-row one ("Identify the
# numbered sentence...") made the model answer once per block (2026-11-01).
# Answers are prefixed "Note <n>:" so note numbers aren't confused with the
# notes' own 0-based sentence numbers.
MAP_BLOCK_INTRO = {
    "map_id": ("Each clinical note below contains one medical error in one of its numbered sentences. "
               "Answer separately for EVERY note: give the ID of the sentence in that note that "
               "contains the error."),
    "map_fix": ("Each clinical note below contains one medical error in one of its numbered sentences. "
                "Answer separately for EVERY note: rewrite that note's erroneous sentence so it is "
                "medically correct."),
}
MAP_ID_ASK_BLOCK = (f"Write exactly one line per note, in order, of the form 'Note <note number>: "
                    f"<sentence ID>', then write {END} on its own line. Write nothing else.")
MAP_FIX_ASK_BLOCK = (f"Write exactly one line per note, in order, of the form 'Note <note number>: "
                     f"<corrected sentence>', then write {END} on its own line. Write nothing else.")
JOIN_ASK_PAIR = "Answer with exactly one word: TRUE or FALSE."


def instr(op):
    if op == "reviews":
        return REVIEW_COND
    return {"filter": scenarios.MEDEC_ERROR_FILTER.replace("Return only TRUE or FALSE.", "").strip(),
            "map_id": scenarios.MEDEC_ERROR_SENTENCE_ID_MAP,
            "map_fix": scenarios.MEDEC_CORRECTED_SENTENCE_MAP}[op]


def medec_requests(args, op, rows, k):
    """[(body, [item ids], kind)]. Instruction first in both layouts, so the
    per-row baseline gets the prefix-cache sharing RQ1 found to be 2-2.8x faster."""
    out = []
    if k == 1:
        for r in rows:
            if op == "reviews":
                user, mt = f"REVIEW:\n{note_text(r)}\n\n{instr(op)} Answer yes or no.", 4
            elif op == "filter":
                user, mt = f"{instr(op)}\n\nNOTE:\n{note_text(r)}\n\n{FILTER_ASK_ROW}", 4
            elif op == "map_id":
                user, mt = f"{instr(op)}\n\nNOTE:\n{note_text(r)}\n\nSentence ID:", 6
            else:
                user, mt = f"{instr(op)}\n\nNOTE:\n{note_text(r)}\n\nCorrected sentence:", 128
            out.append((chat(args, user, mt), [r["Text ID"]], "row"))
        return out
    for s in range(0, len(rows), k):
        blk = rows[s:s + k]
        noun = "Review" if op == "reviews" else "Note"
        listing = "\n\n".join(f"[{noun} {i}]\n{note_text(r)}" for i, r in enumerate(blk, 1))
        ask = {"filter": FILTER_ASK_BLOCK, "map_id": MAP_ID_ASK_BLOCK, "map_fix": MAP_FIX_ASK_BLOCK,
               "reviews": FILTER_ASK_BLOCK.replace("notes that contain an error", "reviews that complain about the staff service")
               .replace("no note contains an error", "no review does")}[op]
        per_row = {"filter": 4, "reviews": 4, "map_id": 12, "map_fix": 128}[op]
        intro = MAP_BLOCK_INTRO.get(op, instr(op))
        user = f"{intro}\n\n{noun.upper()}S:\n{listing}\n\n{ask}"
        out.append((chat(args, user, per_row * len(blk) + 16), [r["Text ID"] for r in blk], "block"))
    return out


def join_requests(args, contracts, hyps, strategy):
    """strategy: 'pair' or '<k>x<j>'. Item ids are 'c<contract>-h<hyp>'."""
    out = []
    if strategy == "pair":
        for cid, ctext in contracts:
            for hid, htext in hyps:
                user = (f"CONTRACT:\n{ctext}\n\n{scenarios.CONTRACT_NLI_ENTAILMENT_JOIN}\n\n"
                        f"HYPOTHESIS:\n{htext}\n\n{JOIN_ASK_PAIR}")
                out.append((chat(args, user, 4), [f"c{cid}-h{hid}"], "pair"))
        return out
    k, j = (int(x) for x in strategy.split("x"))
    for cs in range(0, len(contracts), k):
        cblk = contracts[cs:cs + k]
        for hs in range(0, len(hyps), j):
            hblk = hyps[hs:hs + j]
            hlist = "\n".join(f"[H{b}] {t}" for b, (_, t) in enumerate(hblk, 1))
            ids = [f"c{cid}-h{hid}" for cid, _ in cblk for hid, _ in hblk]
            if k == 1:
                user = (f"CONTRACT:\n{cblk[0][1]}\n\n{scenarios.CONTRACT_NLI_ENTAILMENT_JOIN}\n\n"
                        f"HYPOTHESES:\n{hlist}\n\nList the numbers of the hypotheses the contract "
                        f"entails, e.g. 'H2, H5', then write {END} on its own line. If it entails "
                        f"none, write NONE and then {END}. Write nothing else.")
                mt = 4 * len(hblk) + 16
            else:
                clist = "\n\n".join(f"[C{a}]\n{t}" for a, (_, t) in enumerate(cblk, 1))
                user = (f"CONTRACTS:\n{clist}\n\n{scenarios.CONTRACT_NLI_ENTAILMENT_JOIN}\n\n"
                        f"HYPOTHESES:\n{hlist}\n\nList every (contract, hypothesis) pair where the "
                        f"contract entails the hypothesis, as 'C<a>-H<b>' separated by commas, then "
                        f"write {END} on its own line. If there are none, write NONE and then {END}. "
                        f"Write nothing else.")
                mt = 8 * len(ids) + 32  # ~7 tokens per "C1-H2, "
            style = "one" if k == 1 else "multi"
            out.append((chat(args, user, mt), ids, f"{style}:{len(cblk)}x{len(hblk)}"))
    return out


# ---------------------------------------------------------------- parsing


def first_word_bool(text):
    """Strict: the first word decides; anything else is unanswered (None)."""
    m = re.match(r"\W*(true|false|yes|no)\b", text.strip(), re.I)
    return None if not m else m.group(1).lower() in ("true", "yes")


def parse(op, kind, text, ids, finish):
    """Returns {item id: answer}; items missing from it are unanswered."""
    if kind in ("row", "pair"):
        if op in FILTERS or op == "join":
            v = first_word_bool(text)
            return {} if v is None else {ids[0]: v}
        if op == "map_id":
            m = re.search(r"\d+", text)
            return {ids[0]: int(m.group())} if m else {}
        return {ids[0]: text.strip()} if text.strip() else {}
    # Blocks: need the end marker and a clean finish.
    if finish != "stop" or not re.search(rf"\b{END}\b", text):
        return {}
    body = text[:text.rfind(END)]
    if op in FILTERS or (op == "join" and kind.startswith("one:")):
        nums = {int(x) for x in re.findall(r"H?(\d+)", body)}
        return {iid: (i in nums) for i, iid in enumerate(ids, 1)}
    if op == "join":
        n_c, n_h = (int(x) for x in kind.split(":")[1].split("x"))
        pairs = {(int(a), int(b)) for a, b in re.findall(r"C(\d+)\s*-\s*H(\d+)", body)}
        # ids are ordered contract-major: index (a-1)*n_h + (b-1)
        return {ids[(a - 1) * n_h + (b - 1)]: ((a, b) in pairs)
                for a in range(1, n_c + 1) for b in range(1, n_h + 1)}
    got = {}
    for line in body.splitlines():
        m = re.match(r"\s*\[?(?:Note\s*)?(\d+)\]?\s*[:.)-]\s*(.*)$", line, re.I)
        if not m:
            continue
        i = int(m.group(1))
        if 1 <= i <= len(ids) and ids[i - 1] not in got:
            val = m.group(2).strip()
            if op == "map_id":
                n = re.search(r"\d+", val)
                if n:
                    got[ids[i - 1]] = int(n.group())
            elif val:
                got[ids[i - 1]] = val
    return got


# ---------------------------------------------------------------- running


class KVSampler(threading.Thread):
    """Peak vllm:kv_cache_usage_perc during a run."""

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


def post(base, path, body=None):
    r = requests.post(base + path, json=body, timeout=3600)
    r.raise_for_status()
    return r.json() if r.content else None


def run_once(args, op, reqs):
    requests.post(args.base + "/reset_prefix_cache", timeout=60).raise_for_status()
    before = vllm_metrics.snapshot(args.base)
    sampler = KVSampler(args.base)
    sampler.start()
    start = time.perf_counter()
    with ThreadPoolExecutor(min(len(reqs), args.max_concurrency)) as ex:
        resps = list(ex.map(lambda r: post(args.base, "/v1/chat/completions", r[0]), reqs))
    wall = time.perf_counter() - start
    sampler.stop.set()
    sampler.join()
    time.sleep(0.3)
    d = vllm_metrics.diff(before, vllm_metrics.snapshot(args.base))

    answers, replies = {}, []
    for (body, ids, kind), resp in zip(reqs, resps):
        ch = resp["choices"][0]
        text = ch["message"]["content"] or ""
        answers.update(parse(op, kind, text, ids, ch.get("finish_reason")))
        replies.append({"ids": ids, "text": text, "finish": ch.get("finish_reason"),
                        "usage": resp["usage"]})
    n_items = sum(len(ids) for _, ids, _ in reqs)
    metrics = dict(wall_s=round(wall, 3), requests=len(reqs), items=n_items,
                   unanswered=n_items - len(answers), peak_kv=round(sampler.peak, 4),
                   prompt_tokens=d.get("prompt_tokens"), cached_tokens=d.get("cached_tokens"),
                   computed_tokens=round(d.get("prompt_tokens", 0) - d.get("cached_tokens", 0)),
                   output_tokens=d.get("generation_tokens"), preemptions=d.get("preemptions"),
                   prefill_s_sum=d.get("prefill_s"), decode_s_sum=d.get("decode_s"),
                   queue_s_sum=d.get("queue_s"),
                   max_reply_tokens=max(r["usage"]["completion_tokens"] for r in replies))
    return metrics, answers, replies


def score(op, answers, rows_by_id):
    if op in FILTERS:
        lab = {i: r["label_error"] for i, r in rows_by_id.items()}
    elif op == "map_id":
        lab = {i: r["label_sid"] for i, r in rows_by_id.items()}
    else:
        return {}
    correct = sum(answers.get(i) == v for i, v in lab.items())
    kept = sum(1 for v in answers.values() if v is True) if op in FILTERS else None
    return dict(accuracy=round(correct / len(lab), 4), kept=kept)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--op", required=True, choices=["filter", "reviews", "map_id", "map_fix", "join"])
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--selectivity", default=None,
                    help="comma list of label-positive fractions for filter, e.g. 0.1,0.5,0.9")
    ap.add_argument("--blocks", default=None,
                    help="MEDEC: block sizes, 1 = per row. join: pair,1x5,2x5,...")
    ap.add_argument("--contracts", type=int, default=10)
    ap.add_argument("--hypotheses", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-concurrency", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    out_dir = args.out or HERE / "results" / f"{time.strftime('%Y-%m-%d_%H%M')}_{args.op}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    # Build the list of (setting label, selectivity, requests, rows_by_id).
    settings = []
    if args.op == "join":
        contracts, hyps = load_nli(args.contracts, args.hypotheses)
        for strat in (args.blocks or "pair,1x5,1x10,2x5").split(","):
            settings.append((strat, None, join_requests(args, contracts, hyps, strat), {}))
    else:
        sels = [None] if args.selectivity is None else [float(s) for s in args.selectivity.split(",")]
        for sel in sels:
            rows = (load_reviews(args.rows, sel, args.seed) if args.op == "reviews"
                    else load_medec(args.rows, sel, args.op != "filter", args.seed))
            by_id = {r["Text ID"]: r for r in rows}
            for k in (int(b) for b in (args.blocks or "1,4,8,16,32").split(",")):
                settings.append((str(k), sel, medec_requests(args, args.op, rows, k), by_id))

    # Warm-up outside the timed runs.
    post(args.base, "/v1/chat/completions", {**settings[0][2][0][0], "max_tokens": 2})

    with (out_dir / "runs.csv").open("w", newline="") as fcsv, \
            (out_dir / "answers.jsonl").open("w") as fans:
        w = None
        for setting, sel, reqs, by_id in settings:
            for rep in range(args.reps):
                metrics, answers, replies = run_once(args, args.op, reqs)
                row = dict(op=args.op, setting=setting, selectivity=sel, rep=rep, **metrics,
                           **score(args.op, answers, by_id))
                if w is None:
                    w = csv.DictWriter(fcsv, fieldnames=list(row.keys()) + ["accuracy", "kept"],
                                       extrasaction="ignore")
                    w.writeheader()
                w.writerow(row)
                fcsv.flush()
                fans.write(json.dumps(dict(setting=setting, selectivity=sel, rep=rep,
                                           answers=answers, replies=replies)) + "\n")
                fans.flush()
                print(json.dumps(row), flush=True)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
