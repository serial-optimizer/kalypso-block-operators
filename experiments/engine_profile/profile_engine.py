"""Engine profile: what prefill and decode cost on this machine and model.

These are the inputs a batching decision needs, and the "hardware" section of
the report. Three sweeps, each cell repeated --reps times, prefix cache reset
before every cell, prompts made of random token ids (exact lengths, no shared
prefixes):

  prefill   one request of L prompt tokens, 1 output token.
            -> prefill time as a function of prompt length.
  prefill_n N concurrent requests of L tokens, 1 output token each.
            -> does batching raise prefill throughput (tokens/s)?
  decode    N concurrent requests, each with C context tokens, forced to
            write G tokens (ignore_eos).
            -> time per decode step as a function of N (batch) and C (context).
               A block of k rows decodes serially (one sequence), k separate
               rows decode in parallel (N = k), so this is the core tradeoff.

Cells whose KV would exceed the cache (--kv-tokens) are skipped, so the
numbers aren't confounded by preemption.

Needs a server started with VLLM_SERVER_DEV_MODE=1 (for /reset_prefix_cache).
Usage: python experiments/engine_profile/profile_engine.py
"""
import argparse
import csv
import json
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
import vllm_metrics  # noqa: E402

TOKEN_RANGE = (1000, 30000)  # ordinary-vocabulary ids for Llama and Qwen


def post(base, path, body=None, timeout=1200):
    r = requests.post(base + path, json=body, timeout=timeout)
    r.raise_for_status()
    return r.json() if r.content else None


def prompt_ids(n, rng):
    return [rng.randint(*TOKEN_RANGE) for _ in range(n)]


def stream(base, body):
    """Stream one completion; return (usage, arrival time of each token chunk)."""
    times, usage = [], None
    with requests.post(base + "/v1/completions", timeout=1200, stream=True,
                       json={**body, "stream": True, "stream_options": {"include_usage": True}}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("choices") and chunk["choices"][0].get("text"):
                times.append(time.perf_counter())
    return usage, times


def steady_step_ms(token_times):
    """Time per decode step while all sequences are decoding together: from the
    last sequence's first token to the first sequence's last token, divided by
    the steps a sequence takes in that window. None if the window is empty."""
    lo = max(t[0] for t in token_times)
    hi = min(t[-1] for t in token_times)
    steps = [sum(lo <= x <= hi for x in t) - 1 for t in token_times]
    mean_steps = statistics.mean(steps)
    if hi <= lo or mean_steps < 4:
        return None, 0
    return round(1000 * (hi - lo) / mean_steps, 2), round(mean_steps, 1)


def run_cell(args, n_req, prompt_len, gen, rng):
    """Send n_req requests at once; return wall time and engine-side deltas."""
    bodies = [{"model": args.model, "prompt": prompt_ids(prompt_len, rng), "max_tokens": gen,
               "ignore_eos": True, "temperature": 0}
              for _ in range(n_req)]
    post(args.base, "/reset_prefix_cache")
    before = vllm_metrics.snapshot(args.base)
    start = time.perf_counter()
    with ThreadPoolExecutor(n_req) as ex:
        results = list(ex.map(lambda b: stream(args.base, b), bodies))
    wall = time.perf_counter() - start
    resps = [{"usage": u} for u, _ in results]
    steady, window_steps = steady_step_ms([t for _, t in results]) if gen > 1 else (None, 0)
    time.sleep(0.3)  # let the metrics catch up
    d = vllm_metrics.diff(before, vllm_metrics.snapshot(args.base))
    out_tokens = sum(r["usage"]["completion_tokens"] for r in resps)
    n = max(d.get("prefill_s_n", 0), 1)
    row = dict(n_req=n_req, prompt_len=prompt_len, gen=gen, wall_s=round(wall, 4),
               out_tokens=out_tokens, prompt_tokens=d.get("prompt_tokens"),
               cached_tokens=d.get("cached_tokens"), preemptions=d.get("preemptions"),
               prefill_s_mean=round(d.get("prefill_s", 0) / n, 4),
               decode_s_mean=round(d.get("decode_s", 0) / n, 4),
               queue_s_mean=round(d.get("queue_s", 0) / n, 4),
               ttft_s_mean=round(d.get("ttft_s", 0) / n, 4))
    # Time per decode step seen by one sequence: decode time over its steps.
    # This one includes steps where other requests' prefill chunks ran too.
    row["step_ms"] = round(1000 * row["decode_s_mean"] / (gen - 1), 2) if gen > 1 else None
    # Pure decode: only the window where all n_req sequences decode together.
    row["steady_step_ms"] = steady
    row["window_steps"] = window_steps
    row["prefill_tok_per_s"] = round(n_req * prompt_len / wall, 1) if gen == 1 else None
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--kv-tokens", type=int, default=32560, help="KV cache size from the server log")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--sweeps", default="prefill,prefill_n,decode")
    ap.add_argument("--gen", type=int, default=64, help="tokens per sequence in the decode sweep")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out_dir = args.out or Path(__file__).with_name("results") / time.strftime("%Y-%m-%d_%H%M")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)

    cells = []
    sweeps = args.sweeps.split(",")
    if "prefill" in sweeps:
        for L in (128, 256, 512, 1024, 2048, 4096, 8192, args.max_len - 64):
            cells.append(("prefill", 1, L, 1))
    if "prefill_n" in sweeps:
        for L in (256, 1024):
            for N in (1, 2, 4, 8, 16, 32):
                cells.append(("prefill_n", N, L, 1))
    if "decode" in sweeps:
        for C in (128, 1024, 4096, 8192):
            for N in (1, 2, 4, 8, 16, 32, 64, 128):
                cells.append(("decode", N, C, args.gen))
    cells = [c for c in cells if c[1] * (c[2] + c[3] + 16) <= args.kv_tokens]

    # Warm-up: load kernels outside the timed cells.
    run_cell(args, 2, 256, 8, rng)

    meta = dict(model=args.model, base=args.base, kv_tokens=args.kv_tokens, reps=args.reps,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    rows = []
    with (out_dir / "runs.csv").open("w", newline="") as f:
        w = None
        for i, (sweep, N, L, G) in enumerate(cells):
            for rep in range(args.reps):
                row = dict(sweep=sweep, rep=rep, **run_cell(args, N, L, G, rng))
                rows.append(row)
                if w is None:
                    w = csv.DictWriter(f, fieldnames=row.keys())
                    w.writeheader()
                w.writerow(row)
                f.flush()
            last = [r for r in rows if (r["sweep"], r["n_req"], r["prompt_len"]) == (sweep, N, L)]
            print(f"[{i + 1}/{len(cells)}] {sweep} N={N} L={L}: wall "
                  f"{statistics.median(r['wall_s'] for r in last):.3f}s"
                  + (f", step {statistics.median(r['step_ms'] for r in last):.1f} ms" if G > 1 else ""),
                  flush=True)

    # Medians per cell.
    keys = sorted({(r["sweep"], r["n_req"], r["prompt_len"]) for r in rows}, key=lambda k: (k[0], k[2], k[1]))
    num = ["wall_s", "prefill_s_mean", "decode_s_mean", "queue_s_mean", "ttft_s_mean", "step_ms", "steady_step_ms",
           "prefill_tok_per_s", "preemptions", "cached_tokens"]
    with (out_dir / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sweep", "n_req", "prompt_len"] + num)
        for k in keys:
            cell = [r for r in rows if (r["sweep"], r["n_req"], r["prompt_len"]) == k]
            vals = [[r[c] for r in cell if r[c] is not None] for c in num]
            w.writerow(list(k) + [statistics.median(v) if v else None for v in vals])
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
