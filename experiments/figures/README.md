# Figures: operator activity, pipelining and block occupancy

`plot_activity.py` draws figures from the per-query stats Kalypso returns
(`BLOCK_OPERATORS.md` §9), reading the raw replies an in-engine sweep saves
(`<setting>.r<repeat>.json.gz`). No server or GPU is needed.

```bash
python experiments/figures/plot_activity.py \
    experiments/sweep_m3/results/2026-11-03_full \
    experiments/sweep_m3/results/2026-11-03_auto \
    --groups fjm fjf join medec_map \
    --out experiments/figures/results/2026-11-03
```

For each group of settings (a setting-name prefix), it writes:

| File | What |
|---|---|
| `activity_<group>` | each operator's active window (first call start to last call end), its calls and mean calls in flight (LLM seconds / window), the query's end; one panel per setting |
| `occupancy_<group>` | rows per block call / block size for block operators (from the `block_sizes` counter; `"auto"` resolved from `counters.auto_block_size`), and calls per operator |
| `overlap_<group>.csv/.tex` | per adjacent operator pair: upstream last end, downstream first start, overlap, and latency / sum of operator windows |
| `calls_<setting>` | every call and active calls over time; only for runs with a per-call trace (below) |

One repeat per setting is drawn, the one with the median latency.

## Per-call trace

The per-operator totals don't say how many calls were running at each moment.
Start the server with `KALYPSO_TRACE_CALLS=1` and every query's stats also
carry `"calls"`: one entry per LLM call (operator, start, end, tokens, finish
reason). It is off by default, so replies and the `[query] stats=` log line
are unchanged without it. The 2026-11-03 sweeps ran without it.

## What `results/2026-11-03` shows

- In filter -> join -> map, operators overlap in every setting: latency is
  0.47-0.73 of the sum of operator windows.
- The j = 10 / 17 trade-off of the report (Sec. 3): at j = 17 the join ends at
  64 s instead of 103 s, but the map starts at 54 s instead of 32 s (its first
  input is a whole 17-hypothesis block), runs 5.6 calls at a time instead of
  9.0, and the query ends later (151 s against 136 s).
- Block fill: join blocks are 0.85 full at j = 5 and 10 (17 = 10 + 7), map
  blocks after a join 0.65-0.81, since a block can only hold one contract's
  passing pairs.
