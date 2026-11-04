"""Fit a latency model to an engine profile (profile_engine.py results).

  prefill(L)        = p0 + p1*L + p2*L^2            seconds, one prompt of L tokens
  step(N, KV)       = s1 + d*KV                     ms, if N == 1
                    = sN + n*N + d*KV               ms, if N >= 2
                      (KV = context tokens held by the whole batch)

Prefill takes the 'prefill' sweep; the step model takes the 'decode' sweep's
steady_step_ms (only the window where all N sequences decode together).
Prints the coefficients and the fit error per cell; writes cost_model.json.

Usage: python -I fit_cost.py <prefill results dir> <decode results dir>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def rows(d):
    return list(csv.DictReader((Path(d) / "summary.csv").open()))


def main():
    pre_dir, dec_dir = sys.argv[1], sys.argv[2]
    pre = [r for r in rows(pre_dir) if r["sweep"] == "prefill"]
    L = np.array([float(r["prompt_len"]) for r in pre])
    T = np.array([float(r["prefill_s_mean"]) for r in pre])
    A = np.stack([np.ones_like(L), L, L ** 2], 1)
    p, *_ = np.linalg.lstsq(A, T, rcond=None)
    print("prefill(L) = %.4f + %.3e*L + %.3e*L^2  s" % tuple(p))
    for l, t, e in zip(L, T, A @ p):
        print(f"  L={int(l):6d}  measured {t:7.3f}s  fit {e:7.3f}s  ({100 * (e - t) / t:+.0f}%)")

    dec = [r for r in rows(dec_dir) if r["sweep"] == "decode" and r["steady_step_ms"]]
    N = np.array([float(r["n_req"]) for r in dec])
    C = np.array([float(r["prompt_len"]) for r in dec])
    S = np.array([float(r["steady_step_ms"]) for r in dec])
    gen = 128  # tokens per sequence in the sweep; mean context during decode = C + gen/2
    KV = N * (C + gen / 2)
    one = (N == 1).astype(float)
    A = np.stack([one, 1 - one, (1 - one) * N, KV], 1)
    s, *_ = np.linalg.lstsq(A, S, rcond=None)
    print("step(N=1)  = %.1f + %.3f*KV/1000 ms" % (s[0], s[3] * 1000))
    print("step(N>=2) = %.1f + %.2f*N + %.3f*KV/1000 ms" % (s[1], s[2], s[3] * 1000))
    for n, c, m, e in zip(N, C, S, A @ s):
        print(f"  N={int(n):3d} C={int(c):5d}  measured {m:6.1f}ms  fit {e:6.1f}ms  ({100 * (e - m) / m:+.0f}%)")

    model = dict(prefill=dict(p0=p[0], p1=p[1], p2=p[2]),
                 step_ms=dict(s1=s[0], sN=s[1], n=s[2], d=s[3]),
                 sources=[str(pre_dir), str(dec_dir)])
    out = Path(dec_dir).parent / "cost_model.json"
    out.write_text(json.dumps(model, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
