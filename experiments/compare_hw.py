"""Compare two GPUs on the same 261 settings (default: L40S in results/, L4 in results_l4/).

  KALYPSO_REPORT=report_l4 .venv/bin/python experiments/compare_hw.py

Answers three questions:
  1. How much slower is the smaller GPU, overall and per kind of setting?
  2. Do the block-versus-per-row decisions survive the change of GPU?  For every
     block setting with a per-row baseline we compare the speedup on both GPUs and
     count decisions that flip (one GPU says faster by >10%, the other slower by >10%).
  3. Does the latency cost model transfer?  (a) the big GPU's constants applied as
     they are; (b) Theta and tau re-fitted on only the end points of the block-size
     sweeps (a short calibration), then used for every setting; (c) a full refit.
Writes <B>/hw_compare.json and <report>/figures/hw_compare.{pdf,png}.
"""

import json
import os
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import latency_model as M  # noqa: E402

A_DIR = HERE / os.environ.get("HW_A", "results")       # reference GPU
B_DIR = HERE / os.environ.get("HW_B", "results_l4")    # new GPU
A_NAME = os.environ.get("HW_A_NAME", "L40S")
B_NAME = os.environ.get("HW_B_NAME", "L4")
FIG = HERE.parent / os.environ.get("KALYPSO_REPORT", "report_l4") / "figures"
NOISE = 0.10


def summary(d):
    return {r["cell"]: r for r in json.load((d / "summary.json").open())}


def baseline(cell, S):
    if cell.startswith("recovery."):
        return "recovery.map.a_rowwise" if "recovery.map.a_rowwise" in S else None
    parts = cell.split(".")
    for i in range(len(parts) - 1, 0, -1):
        b = ".".join(parts[:i]) + ".a_rowwise"
        if b in S:
            return b
    return None


def settings(d):
    M.RES = d
    return {r["cell"]: r for r in M.setting_table(list(M.runs()))}


def fit(rows):
    X = np.array([[r["x"][1], r["x"][4]] for r in rows])
    y = np.array([r["y"] for r in rows])
    c, _ = nnls(X, y)
    return c


def predict(c, rows):
    return np.array([c[0] * r["x"][1] + c[1] * r["x"][4] for r in rows])


def main():
    SA, SB = summary(A_DIR), summary(B_DIR)
    common = sorted(set(SA) & set(SB))
    out = {"gpus": [A_NAME, B_NAME], "settings_common": len(common)}

    # 1. slowdown
    ratio = {c: SB[c]["latency"] / SA[c]["latency"] for c in common}
    rr = list(ratio.values())
    out["slowdown"] = {"median": st.median(rr), "p10": float(np.percentile(rr, 10)),
                       "p90": float(np.percentile(rr, 90)), "min": min(rr), "max": max(rr)}
    per_row = [ratio[c] for c in common if c.endswith("a_rowwise")]
    blocks = [ratio[c] for c in common if not c.endswith("a_rowwise")]
    out["slowdown"]["median_per_row"] = st.median(per_row)
    out["slowdown"]["median_blocks"] = st.median(blocks)
    groups = {}
    for c in common:
        groups.setdefault(c.split(".")[0], []).append(ratio[c])
    out["slowdown"]["by_group"] = {g: st.median(v) for g, v in sorted(groups.items())}
    out["peak_kv"] = {n: {"max": max(S[c]["peak_kv"] or 0 for c in common),
                          "median": st.median(S[c]["peak_kv"] or 0 for c in common),
                          "argmax": max(common, key=lambda c: S[c]["peak_kv"] or 0)}
                      for n, S in ((A_NAME, SA), (B_NAME, SB))}
    out["complete"] = {n: {"failed": sum(S[c]["failed"] for c in S),
                           "unrecovered": sum(S[c]["unrecovered"] or 0 for c in S)}
                       for n, S in ((A_NAME, SA), (B_NAME, SB))}

    # 2. decisions
    pairs = []
    for c in common:
        b = baseline(c, SA)
        if c.endswith("a_rowwise") or not b or b not in SB:
            continue
        sa = SA[b]["latency"] / SA[c]["latency"]
        sb = SB[b]["latency"] / SB[c]["latency"]
        pairs.append({"cell": c, "base": b, "speedup_" + A_NAME: sa, "speedup_" + B_NAME: sb})

    def verdict(s):
        return "faster" if s > 1 + NOISE else ("slower" if s < 1 - NOISE else "tie")
    same = flips = soft = 0
    flip_cells, soft_cells = [], []
    for p in pairs:
        va, vb = verdict(p["speedup_" + A_NAME]), verdict(p["speedup_" + B_NAME])
        if va == vb:
            same += 1
        elif "tie" in (va, vb):
            soft += 1
            soft_cells.append(p["cell"])
        else:
            flips += 1
            flip_cells.append(p["cell"])
    out["decisions"] = {"pairs": len(pairs), "same_verdict": same, "one_side_tie": soft,
                        "flipped": flips, "flipped_cells": flip_cells,
                        "faster_" + A_NAME: sum(verdict(p["speedup_" + A_NAME]) == "faster" for p in pairs),
                        "faster_" + B_NAME: sum(verdict(p["speedup_" + B_NAME]) == "faster" for p in pairs),
                        "spearman_speedups": float(_spearman([p["speedup_" + A_NAME] for p in pairs],
                                                             [p["speedup_" + B_NAME] for p in pairs]))}
    # best configuration per sweep: does the winner change?
    sweeps = {}
    for c in common:
        if c.endswith("a_rowwise"):
            continue
        key = c.rsplit(".", 1)[0] if c.count(".") >= 2 else c.split(".")[0]
        sweeps.setdefault(c.split(".")[0], []).append(c)
    winners = {}
    for g, cs in sweeps.items():
        wa, wb = min(cs, key=lambda c: SA[c]["latency"]), min(cs, key=lambda c: SB[c]["latency"])
        winners[g] = {A_NAME: wa, B_NAME: wb,
                      "B_latency_of_A_winner_over_B_best": SB[wa]["latency"] / SB[wb]["latency"]}
    out["winners"] = winners
    out["pairs"] = pairs

    # 3. cost-model transfer
    RA, RB = settings(A_DIR), settings(B_DIR)
    keys = sorted(set(RA) & set(RB))
    ra, rb = [RA[k] for k in keys], [RB[k] for k in keys]
    yb = np.array([r["y"] for r in rb])
    cA, cB = fit(ra), fit(rb)
    calib = set()
    for name, (pat, ks, n, nops) in M.SWEEPS.items():
        present = [pat.format(k=k) for k in ks if pat.format(k=k) in RB]
        if present:
            calib.update({present[0], present[-1]})
    cal_rows = [RB[k] for k in calib]
    cC = fit(cal_rows)
    rest = np.array([k not in calib for k in keys])
    pa, pc, pb = predict(cA, rb), predict(cC, rb), predict(cB, rb)
    tf = {}
    for lab, c, p in ((f"{A_NAME} constants as they are", cA, pa),
                      (f"re-fit on {len(calib)} sweep end points", cC, pc),
                      (f"full refit on {B_NAME}", cB, pb)):
        tf[lab] = {"theta_tokens_per_s": 1 / c[0] if c[0] else None, "tau_ms": 1000 * c[1],
                   "theta_x_tau_tokens": (c[1] / c[0]) if c[0] else None,
                   "r2_other_settings": float(M.r2(yb[rest], p[rest])),
                   "median_ape_other_settings": M.mape(yb[rest], p[rest])}
    out["transfer"] = tf
    out["model_" + A_NAME] = {"theta": 1 / cA[0], "tau_ms": 1000 * cA[1], "theta_x_tau": cA[1] / cA[0]}
    out["model_" + B_NAME] = {"theta": 1 / cB[0], "tau_ms": 1000 * cB[1], "theta_x_tau": cB[1] / cB[0]}
    # block-size choice per sweep: model calibrated on B, versus measured on both
    M.RES = B_DIR
    rows_b = list(RB.values())
    qcoef = np.zeros(len(M.FEATS))
    qcoef[[1, 4]] = cB
    sw_b = M.calibrate_and_predict(rows_b, qcoef, None)
    rows_a = list(RA.values())
    qa = np.zeros(len(M.FEATS))
    qa[[1, 4]] = cA
    sw_a = M.calibrate_and_predict(rows_a, qa, None)
    out["block_size"] = {n: {"measured_best_" + A_NAME: sw_a[n]["measured_best_k"],
                             "measured_best_" + B_NAME: sw_b[n]["measured_best_k"],
                             "predicted_best_" + B_NAME: sw_b[n]["predicted_best_k"],
                             "k_star_" + A_NAME: sw_a[n]["closed_form_k_star"],
                             "k_star_" + B_NAME: sw_b[n]["closed_form_k_star"],
                             "measured_" + B_NAME: sw_b[n]["measured"],
                             "predicted_" + B_NAME: sw_b[n]["predicted"]}
                         for n in sw_b if n in sw_a}

    (B_DIR / "hw_compare.json").write_text(json.dumps(out, indent=1, default=float))
    figure(SA, SB, common, pairs, yb, pa, pc, rest, out)
    show = {k: v for k, v in out.items() if k not in ("pairs",)}
    print(json.dumps(show, indent=1, default=lambda x: round(float(x), 3))[:9000])


def _spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def figure(SA, SB, common, pairs, yb, pa, pc, rest, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "figure.constrained_layout.use": True,
                         "figure.constrained_layout.w_pad": 0.08})
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    xa = np.array([SA[c]["latency"] for c in common])
    xb = np.array([SB[c]["latency"] for c in common])
    rowwise = np.array([c.endswith("a_rowwise") for c in common])
    axs[0].scatter(xa[~rowwise], xb[~rowwise], s=10, color="#ff7f0e", label="blocks")
    axs[0].scatter(xa[rowwise], xb[rowwise], s=22, color="#444444", marker="s", label="per row (Kalypso)")
    lim = np.array([min(xa.min(), xb.min()) * 0.8, max(xa.max(), xb.max()) * 1.2])
    for f, ls in ((1, "k--"), (2, "k:"), (3, "k-.")):
        axs[0].plot(lim, f * lim, ls, lw=0.8, label=f"{f}x")
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xlabel(f"latency on {A_NAME} (s)")
    axs[0].set_ylabel(f"latency on {B_NAME} (s)")
    axs[0].set_title(f"1. Same 261 settings, {B_NAME} vs {A_NAME}\n(median {out['slowdown']['median']:.2f}x slower)",
                     fontsize=9)
    axs[0].legend(fontsize=6)

    sa = np.array([p["speedup_" + A_NAME] for p in pairs])
    sb = np.array([p["speedup_" + B_NAME] for p in pairs])
    fam = ["#2ca02c" if p["cell"].startswith(("cnli", "iso_join", "fanout", "sel_cnli")) else "#ff7f0e"
           for p in pairs]
    axs[1].scatter(sa, sb, s=10, c=fam)
    lo, hi = min(sa.min(), sb.min()) * 0.9, max(sa.max(), sb.max()) * 1.1
    axs[1].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    axs[1].axhline(1, color="grey", lw=0.8)
    axs[1].axvline(1, color="grey", lw=0.8)
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ticks = [0.2, 0.3, 0.5, 1, 2, 3]
    for axis in (axs[1].xaxis, axs[1].yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    axs[1].set_xlabel(f"speedup over per row on {A_NAME}")
    axs[1].set_ylabel(f"speedup over per row on {B_NAME}")
    d = out["decisions"]
    axs[1].set_title(f"2. Is blocking worth it? Same answer in {d['same_verdict']}/{d['pairs']},\n"
                     f"flipped in {d['flipped']} (green: ContractNLI, orange: MEDEC)", fontsize=9)

    axs[2].scatter(yb[rest], pa[rest], s=10, color="#d62728", label=f"{A_NAME} constants")
    axs[2].scatter(yb[rest], pc[rest], s=10, color="#1f77b4", label="re-fit on sweep end points")
    m = max(yb.max(), pa.max(), pc.max())
    axs[2].plot([0, m], [0, m], "k--", lw=0.8)
    axs[2].set_xlabel(f"measured latency on {B_NAME} (s)")
    axs[2].set_ylabel("predicted latency (s)")
    t = out["transfer"]
    k1, k2 = list(t)[:2]
    axs[2].set_title(f"3. Cost model on {B_NAME}: median error\n"
                     f"{100 * t[k1]['median_ape_other_settings']:.0f}% as is, "
                     f"{100 * t[k2]['median_ape_other_settings']:.0f}% after re-fitting Θ, τ", fontsize=9)
    axs[2].legend(fontsize=6)
    FIG.mkdir(parents=True, exist_ok=True)
    out_dir = Path(os.environ.get("FIG_DIR", FIG))
    if "FIG_DIR" not in os.environ:
        fig.savefig(out_dir / "hw_compare.pdf")
    fig.savefig(out_dir / "hw_compare.png", dpi=int(os.environ.get("FIG_DPI", 110)))


if __name__ == "__main__":
    main()
