#!/usr/bin/env bash
# Re-run of the map and join sweeps after the block-prompt fixes (2026-11-01).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
run() { "$PY" -I ops_bench.py "$@"; }
run --op map_id --rows 64 --blocks 1,4,8,16,32 --reps 3
run --op join --contracts 10 --hypotheses 10 --blocks pair,1x2,1x5,1x10,2x5,2x10 --reps 3
run --op map_fix --rows 64 --blocks 1,4,8,16 --reps 2
for d in results/*/; do "$PY" -I analyze.py "$d" >/dev/null; done
echo "all sweeps done"
