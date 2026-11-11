#!/usr/bin/env python3
"""Operator activity figures from an in-engine sweep: pipelining, concurrency
and block occupancy.

Reads the per-query stats Kalypso returns (BLOCK_OPERATORS.md §9) from the
raw replies a sweep saves (`<setting>.r<repeat>.json.gz`, as written by
experiments/sweep_m3/run_sweep.py) and draws, for each group of settings
(e.g. every `fjm_*` run):

  activity_<group>.pdf/png   one panel per setting: when each operator was
                             active (first call start to last call end), its
                             mean number of calls in flight (LLM seconds /
                             active window), and the query's end. Overlapping
                             bars are the pipelining the specification asks
                             us to show.
  calls_<setting>.pdf/png    only for runs with a per-call trace (server
                             started with KALYPSO_TRACE_CALLS=1): every call
                             as a bar, and active calls per operator over time.
  occupancy_<group>.pdf/png  block operators only: how full each block call
                             was (rows in the call / the operator's block
                             size, from the `block_sizes` counter), and LLM
                             calls per operator.
  overlap_<group>.csv/.tex   per setting and adjacent operator pair: upstream
                             last end, downstream first start, overlap, and
                             latency against the sum of operator windows.

One repeat per setting is drawn: the one with the median latency (repeats
agree within about 1 %, BLOCK_OPERATORS.md §1).

Usage:
    python experiments/figures/plot_activity.py \
        experiments/sweep_m3/results/2026-11-03_full --groups fjm fjf join \
        --out experiments/figures/results/2026-11-03_full

Ported from the M3 overlap/occupancy plots (per-call CSV trace from the
harness) to the stats Kalypso now records itself.
"""
import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical palette, fixed order (checked for colour-vision-deficiency
# separation; every series is also labelled directly or in a legend).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cc2", "#c9a227", "#5e6b7a"]
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e4e3dd"
SHORT = {"sem_filter": "filter", "join": "join", "sem_map": "map"}
FILE_RE = re.compile(r"^(?P<setting>.+)\.r(?P<repeat>\d+)\.json\.gz$")


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- loading

def load_runs(results_dir):
    """setting -> the median-latency repeat's reply (dict with ops and stats)."""
    by_setting = defaultdict(list)
    for path in sorted(results_dir.glob("*.json.gz")):
        m = FILE_RE.match(path.name)
        if not m:
            continue
        with gzip.open(path, "rt") as f:
            reply = json.load(f)
        if "stats" not in reply:
            continue
        reply["_repeat"] = int(m["repeat"])
        by_setting[m["setting"]].append(reply)
    chosen = {}
    for setting, replies in by_setting.items():
        replies.sort(key=lambda r: r["latency_sec"])
        chosen[setting] = replies[(len(replies) - 1) // 2]
    return chosen


def op_names(reply):
    """Display name per logical position: '1 filter', '2 join', '3 map'."""
    return {i: f"{i + 1} {SHORT.get(op['op'], op['op'])}" for i, op in enumerate(reply["ops"])}


def block_size_of(reply, position):
    """The operator's block size, or None for per row. A `"auto"` setting is
    read from the decision auto mode recorded (counters.auto_block_size,
    BLOCK_OPERATORS.md §10); k = 1 there means per row."""
    k = reply["ops"][position]["args"].get("block_size")
    if k == "auto":
        for decision in reply["stats"]["counters"].get("auto_block_size", []):
            if decision["op"].split(":", 1)[0] == str(position):
                k = decision.get("k")
                break
    return k if isinstance(k, int) and k > 1 else None


def operators(reply):
    """[(label, display name, position, op stats)] in pipeline order."""
    names = op_names(reply)
    rows = []
    for label, s in reply["stats"]["ops"].items():
        pos = label.split(":", 1)[0]
        if not pos.lstrip("-").isdigit() or int(pos) < 0 or s.get("first_start") is None:
            continue  # unlabeled calls (outside a stage) have no position
        pos = int(pos)
        rows.append((label, names.get(pos, label), pos, s))
    rows.sort(key=lambda r: (r[2], r[3]["first_start"]))
    return rows


def setting_label(setting, group):
    rest = setting[len(group):].lstrip("_")
    return rest.replace("_", " ") or setting


# ---------------------------------------------------------------- summary

def overlap_rows(runs, settings):
    rows = []
    for setting in settings:
        reply = runs[setting]
        ops = operators(reply)
        window_sum = sum(s["last_end"] - s["first_start"] for _, _, _, s in ops)
        latency = reply["stats"]["elapsed_seconds"]
        for (_, up, _, su), (_, down, _, sd) in zip(ops, ops[1:]):
            overlap = su["last_end"] - sd["first_start"]
            rows.append(dict(
                setting=setting, upstream=up, downstream=down,
                upstream_last_end=round(su["last_end"], 1),
                downstream_first_start=round(sd["first_start"], 1),
                overlap_s=round(overlap, 1), pipelined=overlap > 0,
                latency_s=round(latency, 1), window_sum_s=round(window_sum, 1),
                latency_over_window_sum=round(latency / window_sum, 2) if window_sum else None,
            ))
    return rows


def write_overlap(rows, out, group):
    if not rows:
        return
    keys = list(rows[0])
    with open(out / f"overlap_{group}.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    lines = ["\\begin{tabular}{@{}lllrrrr@{}}", "\\toprule",
             "Setting & Upstream & Downstream & Up.\\ last end (s) & Down.\\ first start (s) "
             "& Overlap (s) & Latency / $\\sum$ windows \\\\", "\\midrule"]
    for r in rows:
        setting = r["setting"].replace("_", "\\_")
        lines.append(f"{setting} & {r['upstream']} & {r['downstream']} & "
                     f"{r['upstream_last_end']:.1f} & {r['downstream_first_start']:.1f} & "
                     f"{r['overlap_s']:.1f} & {r['latency_over_window_sum']:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / f"overlap_{group}.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- figures

def plot_activity(runs, settings, group, out):
    """One panel per setting; one bar per operator spanning its active window."""
    n_ops = max(len(operators(runs[s])) for s in settings)
    t_max = max(runs[s]["stats"]["elapsed_seconds"] for s in settings)
    fig, axes = plt.subplots(len(settings), 1, sharex=True,
                             figsize=(8.6, 0.55 + (0.42 * n_ops + 0.35) * len(settings)))
    axes = np.atleast_1d(axes)
    for ax, setting in zip(axes, settings):
        reply = runs[setting]
        ops = operators(reply)
        for i, (_, name, _, s) in enumerate(ops):
            start, end = s["first_start"], s["last_end"]
            window = end - start
            in_flight = s["llm_seconds"] / window if window > 0 else 0.0
            ax.broken_barh([(start, window)], (i - 0.36, 0.72),
                           facecolors=COLORS[i % len(COLORS)], edgecolor="white", lw=0.6)
            label = f"{s['requests']} calls, {in_flight:.1f} in flight"
            inside = window > 0.32 * t_max
            ax.text(start + (window / 2 if inside else window + 0.01 * t_max), i, label,
                    ha="center" if inside else "left", va="center", fontsize=7,
                    color="white" if inside else INK)
        latency = reply["stats"]["elapsed_seconds"]
        ax.axvline(latency, color=INK, lw=1, ls=":")
        ax.text(latency, -0.75, f" {latency:.0f} s", fontsize=7, color=INK, va="bottom")
        ax.set_yticks(range(len(ops)), [name for _, name, _, _ in ops], fontsize=8, color=INK)
        ax.set_ylim(len(ops) - 0.4, -0.95)
        ax.set_ylabel(setting_label(setting, group), fontsize=8.5, color=INK, rotation=0,
                      ha="right", va="center", labelpad=10)
        style(ax)
    axes[0].set_title(f"Operator activity windows, {group} (median of repeats)",
                      fontsize=10, color=INK, loc="left")
    axes[-1].set_xlim(0, t_max * 1.04)
    axes[-1].set_xlabel("Time since query start (s)", fontsize=9, color=INK)
    save(fig, out, f"activity_{group}")


def pack_lanes(calls):
    """Greedy interval packing: concurrent calls of one operator on separate lanes."""
    lane_ends, lanes = [], []
    for c in calls:
        for k, e in enumerate(lane_ends):
            if e <= c["start"]:
                lane_ends[k] = c["end"]
                lanes.append(k)
                break
        else:
            lane_ends.append(c["end"])
            lanes.append(len(lane_ends) - 1)
    return lanes, max(len(lane_ends), 1)


def plot_calls(reply, setting, out):
    """Per-call timeline; needs the trace (KALYPSO_TRACE_CALLS=1)."""
    calls = reply["stats"].get("calls")
    if not calls:
        return False
    ops = operators(reply)
    t_max = reply["stats"]["elapsed_seconds"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.6, 4.6), sharex=True,
                                   gridspec_kw=dict(height_ratios=[1.5, 1]))
    grid = np.linspace(0, t_max, 600)
    for i, (label, name, _, _) in enumerate(ops):
        mine = sorted((c for c in calls if c["op"] == label), key=lambda c: c["start"])
        if not mine:
            continue
        lanes, n_lanes = pack_lanes(mine)
        h = 0.8 / n_lanes
        for c, lane in zip(mine, lanes):
            ax1.broken_barh([(c["start"], c["end"] - c["start"])], (i - 0.4 + lane * h, h * 0.85),
                            facecolors=COLORS[i % len(COLORS)], edgecolor="none")
        starts = np.array([c["start"] for c in mine])
        ends = np.array([c["end"] for c in mine])
        active = ((starts[None, :] <= grid[:, None]) & (ends[None, :] > grid[:, None])).sum(1)
        ax2.step(grid, active, where="post", color=COLORS[i % len(COLORS)], lw=1.8, label=name)
    ax1.set_yticks(range(len(ops)), [name for _, name, _, _ in ops], fontsize=9, color=INK)
    ax1.set_ylim(len(ops) - 0.5, -0.5)
    ax1.set_title(f"LLM calls, {setting}", fontsize=10, color=INK, loc="left")
    style(ax1)
    ax2.set_ylabel("Active calls", fontsize=9, color=INK)
    ax2.set_xlabel("Time since query start (s)", fontsize=9, color=INK)
    ax2.legend(fontsize=8, frameon=False, ncol=len(ops), loc="upper right")
    style(ax2, grid_axis="y")
    save(fig, out, f"calls_{setting}")
    return True


def plot_occupancy(runs, settings, group, out):
    """Block fill per block operator, and calls per operator, by setting."""
    names = sorted({name for s in settings for _, name, _, _ in operators(runs[s])})
    has_blocks = False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.2))
    width = 0.8 / len(settings)
    for i, setting in enumerate(settings):
        reply = runs[setting]
        counters = reply["stats"]["counters"]
        x_of = {}
        for label, name, pos, s in operators(reply):
            x = names.index(name) + (i - (len(settings) - 1) / 2) * width
            x_of[name] = x
            ax2.bar(x, s["requests"], width=width * 0.9, color=COLORS[i % len(COLORS)],
                    label=setting_label(setting, group) if name == operators(reply)[0][1] else None)
            ax2.text(x, s["requests"], str(s["requests"]), ha="center", va="bottom",
                     fontsize=6.5, color=INK)
            k = block_size_of(reply, pos)
            sizes = counters.get(label, {}).get("block_sizes")
            if not k or not sizes:
                continue
            has_blocks = True
            fills = np.repeat([int(n) / k for n in sizes], list(sizes.values()))
            ax1.scatter(np.full(len(fills), x) + np.linspace(-width / 4, width / 4, len(fills)),
                        fills, s=9, color=COLORS[i % len(COLORS)], alpha=0.4, linewidths=0)
            ax1.scatter([x], [fills.mean()], s=44, color=COLORS[i % len(COLORS)],
                        edgecolor="white", lw=1, zorder=3)
            ax1.text(x, fills.mean() + 0.05, f"{fills.mean():.2f}", ha="center", fontsize=6.5,
                     color=INK)
    if not has_blocks:
        plt.close(fig)
        return False
    for ax in (ax1, ax2):
        ax.set_xticks(range(len(names)), names, fontsize=8.5, color=INK)
        style(ax, grid_axis="y")
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Rows in call / block size", fontsize=9, color=INK)
    ax1.set_title("Block occupancy (dot: mean)", fontsize=10, color=INK, loc="left")
    ax2.set_ylabel("LLM calls", fontsize=9, color=INK)
    ax2.set_title("Calls per operator", fontsize=10, color=INK, loc="left")
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.08)
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=len(labels),
               loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"occupancy_{group}.{ext}", dpi=160)
    plt.close(fig)
    return True


# ---------------------------------------------------------------- main

def setting_order(setting):
    """Per row first, then by the first number in the name (j5 < j10 < j17)."""
    if setting.endswith(("_row", "_pair", "_strict")):
        return (0, 0, setting)
    nums = re.findall(r"_[jbk](\d+)", setting)
    return (1, int(nums[-1]) if nums else 10**6, setting)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, nargs="+",
                    help="sweep results folder(s); settings from all are merged")
    ap.add_argument("--groups", nargs="+", default=["fjm", "fjf", "join"],
                    help="setting-name prefixes, one figure set each")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for d in a.results:
        runs.update(load_runs(d))
    if not runs:
        raise SystemExit(f"no <setting>.r<n>.json.gz with stats in {a.results}")
    for group in a.groups:
        settings = sorted((s for s in runs if s == group or s.startswith(group + "_")),
                          key=setting_order)
        if not settings:
            print(f"{group}: no settings")
            continue
        rows = overlap_rows(runs, settings)
        write_overlap(rows, a.out, group)
        plot_activity(runs, settings, group, a.out)
        occupancy = plot_occupancy(runs, settings, group, a.out)
        traced = [s for s in settings if plot_calls(runs[s], s, a.out)]
        print(f"{group}: {len(settings)} settings ({', '.join(settings)}); "
              f"occupancy {'yes' if occupancy else 'no blocks'}; "
              f"per-call trace for {len(traced)}")
        for r in rows:
            print(f"   {r['setting']:16s} {r['upstream']:>9s} -> {r['downstream']:9s} "
                  f"overlap {r['overlap_s']:6.1f} s   latency/sum windows "
                  f"{r['latency_over_window_sum']}")
    print(f"wrote {a.out}/")


if __name__ == "__main__":
    main()
