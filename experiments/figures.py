"""Figures for the report from experiments/results_l4/summary.json and raw traces."""

import gzip
import os
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / os.environ.get("KALYPSO_RESULTS", "results_l4")
FIG = HERE.parent / os.environ.get("KALYPSO_REPORT", "report_l4") / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COL = {"a_rowwise": "#444444", "b_materialized": "#8c6bb1", "c_fixed": "#1f77b4",
       "d_always": "#d62728", "d_threshold": "#2ca02c"}
LAB = {"a_rowwise": "(a) Kalypso per row", "b_materialized": "(b) blocks, materialized",
       "c_fixed": "(c) pipelined, fixed", "d_always": "(d) pipelined, always re-form",
       "d_threshold": "(d) pipelined, threshold 0.5"}

# constrained layout reserves space for every axis label, so labels never
# run into the neighbouring panel
plt.rcParams.update({"figure.constrained_layout.use": True,
                     "figure.constrained_layout.w_pad": 0.08, "figure.constrained_layout.wspace": 0.06,
                     "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    # FIG_DIR / FIG_DPI let slides get sharper copies without touching the report's
    out = Path(os.environ.get("FIG_DIR", FIG))
    out.mkdir(parents=True, exist_ok=True)
    if "FIG_DIR" not in os.environ:
        fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=int(os.environ.get("FIG_DPI", 110)))


def load():
    return json.load((RES / "summary.json").open())


def pick(T, prefix):
    return [r for r in T if r["cell"].startswith(prefix)]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def sweep(ax, rows, xkey, ykey, base=None, configs=None, logx=True, ylabel=None):
    by = defaultdict(list)
    for r in rows:
        if r["config"] == "a_rowwise" or num(r.get(xkey)) is None or r.get(ykey) is None:
            continue
        by[r["config"]].append((num(r[xkey]), r[ykey]))
    for cfg, pts in sorted(by.items()):
        if configs and cfg not in configs:
            continue
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3, color=COL.get(cfg), label=LAB.get(cfg, cfg))
    if base is not None and base.get(ykey) is not None:
        ax.axhline(base[ykey], color=COL["a_rowwise"], ls="--", lw=1, label=LAB["a_rowwise"])
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_ylabel(ylabel or ykey)


def fig_medec_fmm(T):
    rows = pick(T, "mage_fmm")
    base = next((r for r in rows if r["config"] == "a_rowwise"), None)
    if not rows:
        return
    fig, axs = plt.subplots(1, 4, figsize=(13.6, 3.3))
    sweep(axs[0], rows, "bs0", "latency", base, ylabel="latency (s)")
    sweep(axs[1], rows, "bs0", "requests", base, ylabel="LLM requests")
    sweep(axs[2], rows, "bs0", "computed_prompt_tokens", base, ylabel="prefilled tokens\n(not cached)")
    sweep(axs[3], rows, "bs0", "agreement", None, ylabel="agreement\nwith (a)")
    for ax in axs:
        ax.set_xlabel("block size k")
    axs[0].legend(fontsize=7)
    fig.suptitle("MEDEC filter (age > 34) -> map -> map, 64 notes")
    save(fig, "medec_fmm")
    plt.close(fig)


def fig_cnli_fjf(T):
    rows = pick(T, "cnli_fjf")
    base = next((r for r in rows if r["config"] == "a_rowwise"), None)
    if not rows:
        return
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    for i, k1 in enumerate((1, 4)):
        sub = [r for r in rows if r["config"] == "a_rowwise" or num(r.get("bs0")) == k1]
        sweep(axs[i][0], sub, "bs1", "latency", base, ylabel=f"latency (s)\nfirst filter k={k1}")
        sweep(axs[i][1], sub, "bs1", "requests", base, ylabel="LLM requests")
        sweep(axs[i][2], sub, "bs1", "e2e_f1", base, ylabel="F1 vs gold")
        for ax in axs[i]:
            ax.set_xlabel("join block j")
    axs[0][0].legend(fontsize=7)
    fig.suptitle("ContractNLI filter -> join -> filter (24 contracts x 17 hypotheses)")
    save(fig, "cnli_fjf")
    plt.close(fig)


def fig_isolated(T):
    rows = pick(T, "iso_medec_filter")
    if rows:
        fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.3))
        base = next((r for r in rows if r["config"] == "a_rowwise"), None)
        for om, c in (("guided", "#1f77b4"), ("text", "#ff7f0e")):
            pts = sorted((num(r["bs0"]), r) for r in rows if r.get("output_mode") == om)
            for ax, key in zip(axs, ("latency", "filter_f1", "requests")):
                ax.plot([p[0] for p in pts], [p[1].get(key) for p in pts], "o-", ms=3, color=c,
                        label=f"block, {om}")
        if base:
            axs[0].axhline(base["latency"], color="#444", ls="--", lw=1, label="per row")
            axs[1].axhline(base.get("filter_f1", 0), color="#444", ls="--", lw=1)
            axs[2].axhline(base["requests"], color="#444", ls="--", lw=1)
        for ax, yl in zip(axs, ("latency (s)", "filter F1 vs gold", "LLM requests")):
            ax.set_xscale("log", base=2)
            ax.set_xlabel("block size k")
            ax.set_ylabel(yl)
        axs[0].legend(fontsize=7)
        fig.suptitle("MEDEC block filter alone")
        save(fig, "iso_medec_filter")
        plt.close(fig)
    rows = pick(T, "iso_join.")
    if rows:
        fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.3))
        base = next((r for r in rows if r["config"] == "a_rowwise"), None)
        for om, c in (("guided", "#1f77b4"), ("text", "#ff7f0e")):
            pts = sorted((num(r["bs0"]), r) for r in rows if r.get("output_mode") == om
                         and r.get("shape") == "1xj")
            for ax, key in zip(axs, ("latency", "join_f1", "computed_prompt_tokens")):
                ax.plot([p[0] for p in pts], [p[1].get(key) for p in pts], "o-", ms=3, color=c,
                        label=f"1 x j, {om}")
        kxj = sorted((num(r["k_left"]), r) for r in rows if r.get("shape") == "kxj"
                     and num(r.get("bs0")) == 17)
        if kxj:
            for ax, key in zip(axs, ("latency", "join_f1", "computed_prompt_tokens")):
                ax.plot([17] * len(kxj), [p[1].get(key) for p in kxj], "s", color="#2ca02c", ms=4,
                        label="k x 17 (k = 2..24)")
        if base:
            for ax, key in zip(axs, ("latency", "join_f1", "computed_prompt_tokens")):
                if base.get(key) is not None:
                    ax.axhline(base[key], color="#444", ls="--", lw=1, label="per pair")
        for ax, yl in zip(axs, ("latency (s)", "join F1 vs gold", "prefilled tokens")):
            ax.set_xscale("log", base=2)
            ax.set_xlabel("candidates per call j")
            ax.set_ylabel(yl)
        axs[0].legend(fontsize=7)
        fig.suptitle("ContractNLI block join alone (24 x 17)")
        save(fig, "iso_join")
        plt.close(fig)


def fig_selectivity(T):
    rows = pick(T, "sel_mage")
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for ax, k in zip(axs, (8, 16)):
        for cfg in ("c_fixed", "d_always", "d_threshold"):
            pts = []
            for s in (25, 50, 75):
                base = next((r for r in rows if r["cell"] == f"sel_mage.s{s}.a_rowwise"), None)
                r = next((r for r in rows if r["config"] == cfg and r["cell"] in (f"sel_mage.s{s}.k{k}.fixed", f"sel_mage.s{s}.k{k}.always", f"sel_mage.s{s}.k{k}.thr50")), None)
                if r and base:
                    pts.append((s, r["latency"] / base["latency"]))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=COL[cfg], label=LAB[cfg])
        ax.axhline(1.0, color="#444", ls="--", lw=1)
        ax.set_xlabel("share of notes passing the filter (%)")
        ax.set_ylabel(f"latency ÷ per-row\n(k = {k})")
    axs[0].legend(fontsize=7)
    fig.suptitle("MEDEC: block management vs filter selectivity")
    save(fig, "selectivity")
    plt.close(fig)


def fig_linger(T):
    for pre, name in (("linger_cnli", "ContractNLI F->J->F"), ("linger_mage", "MEDEC F->M->M")):
        rows = pick(T, pre)
        if not rows:
            continue
        pts = []
        for r in rows:
            lg = r.get("linger_ms")
            x = 1e4 if lg in (None, "", "None") else max(1.0, float(lg))
            pts.append((x, r))
        pts.sort(key=lambda p: p[0])
        fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3))
        axs[0].plot([p[0] for p in pts], [p[1]["latency"] for p in pts], "o-")
        axs[1].plot([p[0] for p in pts], [p[1]["requests"] for p in pts], "o-")
        for ax, yl in zip(axs, ("latency (s)", "LLM requests")):
            ax.set_xscale("log")
            ax.set_xlabel("linger.ms (10^4 = no timeout)")
            ax.set_ylabel(yl)
        fig.suptitle(f"linger.ms sweep, {name}, always re-form")
        save(fig, f"{pre}")
        plt.close(fig)


def fig_ordering(T):
    rows = pick(T, "ord_sex.k")
    if not rows:
        return
    order = ["none", "random", "survival_proposal", "survival"]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3))
    width = 0.2
    groups = sorted({re.match(r"ord_sex\.(k\d+)", r["cell"]).group(1) for r in rows}, key=lambda g: int(g[1:]))
    for i, o in enumerate(order):
        for ax, key in zip(axs, ("cache_hit_rate", "latency")):
            ys = []
            for g in groups:
                r = next((r for r in rows if r["cell"] == f"ord_sex.{g}.{o}"), None)
                ys.append(r.get(key) if r else 0)
            ax.bar([x + i * width for x in range(len(groups))], ys, width, label=o)
    for ax, yl in zip(axs, ("prefix-cache hit rate", "latency (s)")):
        ax.set_xticks([x + 1.5 * width for x in range(len(groups))])
        ax.set_xticklabels(groups)
        ax.set_ylabel(yl)
    axs[0].legend(fontsize=7)
    fig.suptitle("Survival-aware ordering: MEDEC sex filter -> map -> map, always re-form")
    save(fig, "ordering")
    plt.close(fig)


def fig_fanout(T):
    rows = pick(T, "fanout")
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for tag, c in (("j1", "#d62728"), ("jtop", "#1f77b4")):
        pts = []
        for r in rows:
            m = re.match(r"fanout\.top(\d+)\.j(\d+)", r["cell"])
            tk, j = int(m.group(1)), int(m.group(2))
            if (tag == "j1") == (j == 1):
                pts.append((tk, r["latency"]))
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c,
                label="one call per pair" if tag == "j1" else "one 1 x top_k call per contract")
    ax.set_xlabel("join fanout (BM25 top_k candidates)")
    ax.set_ylabel("latency (s)")
    ax.legend(fontsize=7)
    save(fig, "fanout")
    plt.close(fig)


def fig_timeline(cell_prefixes):
    """Gantt of LLM calls per operator for chosen cells (repeat 0)."""
    recs = {}
    for f in RES.glob("*/runs.jsonl*"):
        for line in (gzip.open(f, "rt") if f.suffix == ".gz" else f.open()):
            r = json.loads(line)
            if r["cell"]["repeat"] == 0 and r["cell_id"].rsplit(".r", 1)[0] in cell_prefixes and r.get("ok"):
                recs[r["cell_id"].rsplit(".r", 1)[0]] = r
    if not recs:
        return
    fig, axs = plt.subplots(len(recs), 1, figsize=(9, 1.7 * len(recs)), squeeze=False)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for ax, cid in zip(axs[:, 0], cell_prefixes):
        r = recs.get(cid)
        if r is None:
            continue
        calls = r["response"]["trace"]["calls"]
        for c in calls:
            ax.plot([c["start"], c["end"]], [c["stage"] + (hash((c["block"], c["start"])) % 7) / 10] * 2,
                    color=colors[c["stage"] % 4], lw=1.2, alpha=0.8)
        ax.set_yticks([0.3, 1.3, 2.3])
        ax.set_yticklabels([o["op"].replace("sem_", "") for o in r["cell"]["ops"]][:3])
        ax.set_title(cid, fontsize=8)
        ax.set_xlabel("seconds since query start")
    save(fig, "timeline")
    plt.close(fig)


def main():
    T = load()
    fig_medec_fmm(T)
    fig_cnli_fjf(T)
    fig_isolated(T)
    fig_selectivity(T)
    fig_linger(T)
    fig_ordering(T)
    fig_fanout(T)
    fig_timeline(["cnli_fjf.k1.j4.d_always" if False else "cnli_fjf.k1.j4.always",
                  "cnli_fjf.k1.j4.materialized", "cnli_fjf.k1.j4.fixed"])
    print("figures in", FIG)


if __name__ == "__main__":
    main()


def fig_recovery(T):
    rows = pick(T, "recovery.map8")
    if not rows:
        return
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.3))
    for om, c in (("guided", "#1f77b4"), ("text", "#ff7f0e")):
        pts = sorted((int(re.search(r"\.a(\d+)\.", r["cell"]).group(1)), r) for r in rows if r["cell"].endswith(om))
        for ax, key in zip(axs, ("recovery_calls", "requests", "latency")):
            ax.plot([p[0] for p in pts], [p[1].get(key) for p in pts], "o-", color=c, label=om)
    base = next((r for r in T if r["cell"] == "recovery.map.a_rowwise"), None)
    if base:
        axs[1].axhline(base["requests"], color="#444", ls="--", lw=1, label="per row")
        axs[2].axhline(base["latency"], color="#444", ls="--", lw=1, label="per row")
    for ax, yl in zip(axs, ("recovery calls", "LLM requests", "latency (s)")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("output budget per row (tokens)")
        ax.set_ylabel(yl)
    axs[1].legend(fontsize=7)
    fig.suptitle("Forced truncation: corrected-sentence block map, k = 8, 64 notes (all rows answered)")
    save(fig, "recovery")
    plt.close(fig)


def fig_policy(T):
    """Fixed vs re-form on the MEDEC pipeline: prefill saved vs latency."""
    rows = pick(T, "mage_fmm.k")
    if not rows:
        return
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.3))
    for key, ax, yl in (("cache_hit_rate", axs[0], "prefix-cache hit rate"),
                        ("computed_prompt_tokens", axs[1], "prefilled tokens"),
                        ("occupancy_op1", axs[2], "live share of\nmap-1 blocks")):
        sweep(ax, rows, "bs0", key, None, configs=("c_fixed", "d_always", "d_threshold", "b_materialized"),
              ylabel=yl)
        ax.set_xlabel("block size k")
    axs[0].legend(fontsize=7)
    fig.suptitle("MEDEC filter -> map -> map: block management")
    save(fig, "policy")
    plt.close(fig)


if __name__ == "__main__":
    _T = load()
    fig_recovery(_T)
    fig_policy(_T)
