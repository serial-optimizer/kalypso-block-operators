"""LaTeX tables for the report from experiments/results_l4/summary.json."""

import os
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / os.environ.get("KALYPSO_RESULTS", "results_l4")
OUT = HERE.parent / os.environ.get("KALYPSO_REPORT", "report_l4") / "tables"
OUT.mkdir(parents=True, exist_ok=True)

CFG = {"a_rowwise": "(a) per row", "b_materialized": "(b) materialized", "c_fixed": "(c) fixed",
       "d_always": "(d) always", "d_threshold": "(d) thr. 0.5"}


def f(v, d=1):
    if v is None or v == "":
        return "--"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if abs(v) >= 1000:
        return f"{v / 1000:.1f}K"
    return f"{v:.{d}f}"


def pct(v):
    return "--" if v is None else f"{100 * float(v):.0f}\\%"


def write(name, header, rows, caption, label, colspec=None):
    colspec = colspec or "l" + "r" * (len(header) - 1)
    # Full page width (table*): these tables do not fit one column.
    lines = [r"\begin{table*}[t]\centering\small", rf"\caption{{{caption}}}\label{{{label}}}",
             r"\setlength{\tabcolsep}{5pt}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(map(str, r)) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines))


def main():
    T = json.load((RES / "summary.json").open())
    by = {r["cell"]: r for r in T}

    def row(r, extra=()):
        return [*extra, f(r.get("latency")), f(r.get("requests"), 0), f(r.get("computed_prompt_tokens"), 0),
                f(r.get("gen_tokens"), 0), pct(r.get("cache_hit_rate")), pct(r.get("peak_kv")),
                f(r.get("recovery_calls"), 0)]

    H = ["latency (s)", "requests", "prefilled", "generated", "cache hit", "peak KV", "recov."]

    # MEDEC pipeline
    rows = []
    if "mage_fmm.a_rowwise" in by:
        rows.append(row(by["mage_fmm.a_rowwise"], ["(a) per row", "--"]) +
                    [f(by["mage_fmm.a_rowwise"].get("filter_f1"), 2), "1.00"])
    for k in (1, 2, 4, 8, 16, 32, 64):
        for c in ("materialized", "fixed", "always", "thr50"):
            r = by.get(f"mage_fmm.k{k}.{c}")
            if r:
                rows.append(row(r, [CFG[r["config"]], k]) + [f(r.get("filter_f1"), 2), f(r.get("agreement"), 2)])
    if rows:
        write("medec_fmm", ["config", "$k$"] + H + ["F1", "agree"], rows,
              "MEDEC filter (age $>$ 34)$\\to$map$\\to$map, 64 notes (medians). Prefilled = prompt tokens not served by the prefix cache.",
              "tab:medec", "llrrrrrrrrr")

    rows = []
    if "cnli_fjf.a_rowwise" in by:
        rows.append(row(by["cnli_fjf.a_rowwise"], ["(a) per row", "--", "--"]) +
                    [f(by["cnli_fjf.a_rowwise"].get("e2e_f1"), 2), "1.00"])
    for k1 in (1, 4):
        for j in (1, 4, 8, 17):
            for c in ("materialized", "fixed", "always", "thr50"):
                r = by.get(f"cnli_fjf.k{k1}.j{j}.{c}")
                if r:
                    rows.append(row(r, [CFG[r["config"]], k1, j]) + [f(r.get("e2e_f1"), 2), f(r.get("agreement"), 2)])
    if rows:
        write("cnli_fjf", ["config", "$k_1$", "$j$"] + H + ["F1", "agree"], rows,
              "ContractNLI filter$\\to$join$\\to$filter, 24 contracts $\\times$ 17 hypotheses (second filter $k=8$; medians).",
              "tab:cnli", "lllrrrrrrrrr")


if __name__ == "__main__":
    main()
