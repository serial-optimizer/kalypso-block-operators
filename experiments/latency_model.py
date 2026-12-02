"""A latency cost model for block (and per-row) semantic operators on vLLM.

Three parts, all fitted on the traces and metrics of the 617 measured runs:

1. Call-level model (37K traced block calls). One LLM call costs
       T(c) = h + a*U + b*U*P + G*(d0 + d1*n)
   U = uncached prompt tokens (prompt - prefix-cache hits), P = prompt length,
   G = output tokens, n = calls in flight when the call started.  It gives the
   engine constants: prefill seconds per token (a, b) and the decode step time
   t_step(n) = d0 + d1*n.  Train on repeat 0, test on repeat 1.

2. Query-level model (all 261 settings, per-row and blocks alike, from vLLM's
   counters).  Query latency is the GPU's total prefill work plus the decode
   time on the critical path plus a per-request overhead:
       L = c0 + c1*U + c2*U*Pbar + c3*G + c4*D + c5*R
   U = prefilled tokens, Pbar = mean prompt length, G = generated tokens,
   D = serial decode tokens on the critical path ~ (#operators) * G / R,
   R = requests.  Validated by leave-one-workload-out and leave-one-group-out.

3. Choosing the block size.  (a) Closed form: blocking k rows saves the
   uncached per-call overhead p_u on (n - n/k) calls and lengthens the reply
   by (k - 1) g tokens, so
       k* = sqrt(a * p_u * n / (g * t_step)).
   (b) Calibrate-and-predict: from two runs of a sweep (smallest and largest
   block), fit U(k) = U_rows + calls(k) * p_u and the output per row, predict
   every other block size with the query model, and compare the predicted best
   block size with the measured one.

Writes experiments/results/latency_model.json and report/figures/latency_model.{pdf,png}.
"""

import os
import gzip
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
RES = HERE / os.environ.get("KALYPSO_RESULTS", "results_l4")
FIG = HERE.parent / os.environ.get("KALYPSO_REPORT", "report_l4") / "figures"


def runs():
    for f in sorted(RES.glob("*/runs.jsonl*")):
        op = gzip.open if f.suffix == ".gz" else open
        for line in op(f, "rt"):
            r = json.loads(line)
            if r.get("ok"):
                yield r


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def mape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.median(np.abs(p - y) / y))


# ------------------------------------------------------------------ 1. calls

def call_rows(all_runs):
    X, y, rep = [], [], []
    for r in all_runs:
        tr = (r.get("response") or {}).get("trace")
        if not tr:
            continue
        calls = tr["calls"]
        starts = sorted(c["start"] for c in calls)
        ends = sorted(c["end"] for c in calls)
        for c in calls:
            dur = c["end"] - c["start"]
            if dur <= 0 or c["prompt_tokens"] <= 0:
                continue
            # calls in flight when this one started (including itself)
            n = np.searchsorted(starts, c["start"], "right") - np.searchsorted(ends, c["start"], "right")
            U = max(0, c["prompt_tokens"] - c["cached_tokens"])
            P = c["prompt_tokens"]
            G = c["completion_tokens"]
            X.append([1.0, U, U * P / 1e3, G, G * n])
            y.append(dur)
            rep.append(r["cell"]["repeat"])
    return np.array(X), np.array(y), np.array(rep)


def fit_calls(all_runs):
    X, y, rep = call_rows(all_runs)
    tr, te = rep == 0, rep == 1
    coef, _ = nnls(X[tr], y[tr])
    p = X @ coef
    h, a, b, d0, d1 = coef
    return {
        "coef": {"h_s": h, "a_s_per_uncached_token": a, "b_s_per_token_x_ktoken": b,
                 "d0_s_per_step": d0, "d1_s_per_step_per_inflight_call": d1},
        "calls_train": int(tr.sum()), "calls_test": int(te.sum()),
        "r2_train": float(r2(y[tr], p[tr])), "r2_test": float(r2(y[te], p[te])),
        "median_ape_test": mape(y[te], p[te]),
        "prefill_ms_per_1k_tokens_at_2k_prompt": 1000 * (a * 1000 + b * 1000 * 2),
        "decode_ms_per_step_at_n": {n: 1000 * (d0 + d1 * n) for n in (1, 8, 32, 64)},
    }, (X, y, p, rep)


# ------------------------------------------------------------------ 2. queries

def n_ops(cell):
    return len(cell["ops"])


def family(cell):
    return "cnli" if "contracts" in cell["data"] else "medec"


def query_features(m, cell):
    R = max(1.0, m["requests"])
    U = m["prompt_tokens"] - m["prefix_cache_hits"]
    Pbar = m["prompt_tokens"] / R
    G = m["generation_tokens"]
    D = n_ops(cell) * G / R
    return [1.0, U, U * Pbar / 1e3, G, D, R]


FEATS = ["c0", "U", "U*Pbar/1k", "G", "D", "R"]


def setting_table(all_runs):
    by = defaultdict(list)
    for r in all_runs:
        cid = re.sub(r"\.r\d+$", "", r["cell_id"])
        by[(r["cell"]["wave"] if "wave" in r["cell"] else "", cid)].append(r)
    rows = []
    for (wave, cid), rs in by.items():
        feats = np.median([query_features(r["metrics"], r["cell"]) for r in rs], axis=0)
        rows.append({"cell": cid, "family": family(rs[0]["cell"]), "group": cid.split(".")[0],
                     "x": feats, "y": st.median(r["latency_sec"] for r in rs),
                     "block": rs[0]["cell"]["block"] is not None, "cellspec": rs[0]["cell"]})
    return rows


# Candidate query models (columns of FEATS).  The chosen one is the two-term
# physical model: total uncached prefill at the GPU's prefill throughput plus
# serial decode on the critical path.  The others are reported for comparison.
VARIANTS = {"U+D (chosen)": [1, 4], "c0+U+D": [0, 1, 4], "c0+U+D+R": [0, 1, 4, 5],
            "c0+U+G+D": [0, 1, 3, 4], "all six": [0, 1, 2, 3, 4, 5]}
CHOSEN = "U+D (chosen)"


def _cv(X, y, rows, cols, key):
    pred = np.zeros_like(y)
    for g in sorted({r[key] for r in rows}):
        te = np.array([r[key] == g for r in rows])
        c, _ = nnls(X[~te][:, cols], y[~te])
        pred[te] = X[te][:, cols] @ c
    return pred


def fit_queries(rows):
    X = np.array([r["x"] for r in rows])
    y = np.array([r["y"] for r in rows])
    out = {"settings": len(rows), "variants": {}}
    for name, cols in VARIANTS.items():
        c, _ = nnls(X[:, cols], y)
        pg, pf = _cv(X, y, rows, cols, "group"), _cv(X, y, rows, cols, "family")
        out["variants"][name] = {
            "coef": {FEATS[i]: float(v) for i, v in zip(cols, c)},
            "r2_in_sample": float(r2(y, X[:, cols] @ c)),
            "r2_leave_one_group_out": float(r2(y, pg)), "median_ape_leave_one_group_out": mape(y, pg),
            "r2_leave_one_family_out": float(r2(y, pf)), "median_ape_leave_one_family_out": mape(y, pf)}
    cols = VARIANTS[CHOSEN]
    c, _ = nnls(X[:, cols], y)
    coef = np.zeros(len(FEATS))
    coef[cols] = c
    pg = _cv(X, y, rows, cols, "group")
    for r, p, q in zip(rows, X @ coef, pg):
        r["pred"], r["pred_cv"] = float(p), float(q)
    out["chosen"] = CHOSEN
    out["coef"] = {FEATS[i]: float(coef[i]) for i in cols}
    out["prefill_throughput_tokens_per_s"] = 1.0 / coef[1] if coef[1] else None
    out["decode_s_per_critical_token"] = float(coef[4])
    out.update({k: v for k, v in out["variants"][CHOSEN].items() if k != "coef"})
    # per-row vs block breakdown of the held-out error
    for lab, sel in (("per_row", [not r["block"] for r in rows]), ("blocks", [r["block"] for r in rows])):
        sel = np.array(sel)
        out[f"median_ape_leave_one_group_out_{lab}"] = mape(y[sel], pg[sel])
    return coef, out


# ------------------------------------------------------------------ 3. block size

SWEEPS = {
    # name: (cell prefix pattern with {k}, block sizes, rows n, #ops)
    "MEDEC filter alone": ("iso_medec_filter.k{k}.guided", [1, 2, 4, 8, 16, 32, 64], 64, 1),
    "MEDEC map alone": ("iso_medec_map.k{k}.guided", [1, 2, 4, 8, 16, 32, 64], 64, 1),
    "CNLI join alone (1 x j)": ("iso_join.1x{k}.guided", [1, 2, 4, 8, 17], 408, 1),
    "MEDEC F->M->M, fixed": ("mage_fmm.k{k}.fixed", [1, 2, 4, 8, 16, 32, 64], 64, 3),
    "MEDEC F->M->M, always": ("mage_fmm.k{k}.always", [1, 2, 4, 8, 16, 32, 64], 64, 3),
    "CNLI F->J->F, fixed": ("cnli_fjf.k1.j{k}.fixed", [1, 4, 8, 17], 408, 3),
    "CNLI F->J->F, always": ("cnli_fjf.k1.j{k}.always", [1, 4, 8, 17], 408, 3),
}


def calibrate_and_predict(rows, qcoef, ccoef):
    by = {r["cell"]: r for r in rows}
    a, t_step = qcoef[1], qcoef[4]
    out = {}
    for name, (pat, ks, n, nops) in SWEEPS.items():
        pts = [(k, by.get(pat.format(k=k))) for k in ks]
        pts = [(k, r) for k, r in pts if r is not None]
        if len(pts) < 3:
            continue
        # calibration: smallest and largest block only
        (k1, r1), (k2, r2_) = pts[0], pts[-1]
        R1, R2 = r1["x"][5], r2_["x"][5]
        U1, U2 = r1["x"][1], r2_["x"][1]
        p_u = (U1 - U2) / (R1 - R2) if R1 != R2 else 0.0
        U_rows = U1 - R1 * p_u
        # Output tokens split the same way: a per-call part g0 (JSON braces,
        # "done") and a per-row part G_rows.
        G1, G2 = r1["x"][3], r2_["x"][3]
        g0 = (G1 - G2) / (R1 - R2) if R1 != R2 else 0.0
        G_rows = G1 - R1 * g0
        pred, meas = {}, {}
        for k, r in pts:
            R = r["x"][5]   # calls: known from the plan (and the filter's pass rate)
            U = max(0.0, U_rows + R * p_u)
            G = max(0.0, G_rows + R * g0)
            D = nops * G / R
            x = np.zeros(len(FEATS))
            x[[0, 1, 3, 4, 5]] = [1.0, U, G, D, R]
            pred[k] = float(x @ qcoef)
            meas[k] = float(r["y"])
        # closed form: blocking k rows saves a*p_u on (n - n/k) calls and makes
        # each reply (k-1)*g tokens longer on the critical path
        g = G_rows / n
        kstar = math.sqrt(max(a * max(p_u, 0) * n, 0) / max(g * t_step * nops, 1e-9))
        out[name] = {
            "measured_best_k": min(meas, key=meas.get), "predicted_best_k": min(pred, key=pred.get),
            "closed_form_k_star": round(kstar, 2), "p_u_uncached_tokens_per_call": round(p_u, 1),
            "g_tokens_per_row": round(g, 2), "g0_tokens_per_call": round(g0, 1), "calibrated_on": [k1, k2],
            "measured": meas, "predicted": pred,
            "median_ape_uncalibrated_points": mape([meas[k] for k in meas if k not in (k1, k2)],
                                                   [pred[k] for k in meas if k not in (k1, k2)])
            if len(meas) > 2 else None,
        }
    return out


# ------------------------------------------------------------------ figure

def figure(rows, call_data, sweeps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "figure.constrained_layout.use": True,
                         "figure.constrained_layout.w_pad": 0.08})
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    X, y, p, rep = call_data
    te = rep == 1
    axs[0].scatter(y[te], p[te], s=2, alpha=0.25, color="#1f77b4")
    m = max(y[te].max(), p[te].max())
    axs[0].plot([0, m], [0, m], "k--", lw=1)
    axs[0].set_xlabel("measured call time (s)")
    axs[0].set_ylabel("predicted call time (s)")
    axs[0].set_title("1. Call model (held-out repeat)")
    ys = np.array([r["y"] for r in rows])
    ps = np.array([r["pred_cv"] for r in rows])
    col = ["#d62728" if not r["block"] else ("#2ca02c" if r["family"] == "cnli" else "#ff7f0e") for r in rows]
    axs[1].scatter(ys, ps, s=12, c=col)
    m = max(ys.max(), ps.max())
    axs[1].plot([0, m], [0, m], "k--", lw=1)
    axs[1].set_xlabel("measured query latency (s)")
    axs[1].set_ylabel("predicted (group left out)")
    axs[1].set_title("2. Query model, group left out\n(red: per row, orange: MEDEC blocks, green: CNLI blocks)", fontsize=8)
    for name, c in (("MEDEC F->M->M, fixed", "#1f77b4"), ("CNLI join alone (1 x j)", "#2ca02c"),
                    ("MEDEC filter alone", "#ff7f0e")):
        s = sweeps.get(name)
        if not s:
            continue
        ks = sorted(s["measured"], key=float)
        axs[2].plot(ks, [s["measured"][k] for k in ks], "o-", color=c, label=f"{name} measured")
        axs[2].plot(ks, [s["predicted"][k] for k in ks], "x--", color=c, label="predicted from 2 runs")
    axs[2].set_xscale("log", base=2)
    axs[2].set_xlabel("block size")
    axs[2].set_ylabel("latency (s)")
    axs[2].set_title("3. Predicting the block-size curve")
    axs[2].legend(fontsize=6)
    import os
    out = Path(os.environ.get("FIG_DIR", FIG))
    if "FIG_DIR" not in os.environ:
        fig.savefig(out / "latency_model.pdf")
    fig.savefig(out / "latency_model.png", dpi=int(os.environ.get("FIG_DPI", 110)))


def main():
    all_runs = list(runs())
    # older result files did not store the wave in the cell; recover it from the path
    calls, call_data = fit_calls(all_runs)
    rows = setting_table(all_runs)
    qcoef, q = fit_queries(rows)
    sweeps = calibrate_and_predict(rows, qcoef, calls["coef"])
    out = {"call_model": calls, "query_model": q, "block_size": sweeps}
    json.dump(out, (RES / "latency_model.json").open("w"), indent=1, default=float)
    figure(rows, call_data, sweeps)
    print(json.dumps({"call_model": {k: v for k, v in calls.items()},
                      "query_model": {k: v for k, v in q.items() if k != "variants"},
                      "variants": {k: {kk: round(vv, 3) for kk, vv in v.items() if kk != "coef"}
                                   for k, v in q["variants"].items()},
                      "block_size": {k: {kk: v[kk] for kk in ("measured_best_k", "predicted_best_k",
                                                              "closed_form_k_star", "p_u_uncached_tokens_per_call",
                                                              "g_tokens_per_row", "g0_tokens_per_call",
                                                              "median_ape_uncalibrated_points")}
                                     for k, v in sweeps.items()}}, indent=1, default=float))


if __name__ == "__main__":
    main()
