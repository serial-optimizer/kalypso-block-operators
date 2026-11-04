#!/usr/bin/env bash
# The operator sweeps for the mid-term report, one after another (they must not
# overlap: each run measures the whole engine). Results go to
# experiments/batching/results/<date>_<op>/. About 1-1.5 hours on the M2 Max.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
run() { "$PY" -I ops_bench.py "$@"; }

# Filter, controlled selectivity (RQ1 reviews).
run --op reviews --rows 64 --selectivity 0.1,0.5,0.9 --blocks 1,4,8,16,32 --reps 3
# Filter, real workload (MEDEC; this model keeps almost every note).
run --op filter --rows 64 --blocks 1,4,8,16 --reps 3
# Maps on MEDEC notes with an error: short (sentence ID) and long (rewrite) output.
run --op map_id --rows 64 --blocks 1,4,8,16,32 --reps 3
run --op map_fix --rows 64 --blocks 1,4,8,16 --reps 2
# Join: 10 ContractNLI contracts x 10 hypotheses = 100 pairs.
run --op join --contracts 10 --hypotheses 10 --blocks pair,1x2,1x5,1x10,2x5,2x10 --reps 3

for d in results/*/; do "$PY" -I analyze.py "$d" >/dev/null; done
echo "all sweeps done"
