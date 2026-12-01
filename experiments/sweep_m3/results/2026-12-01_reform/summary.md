# Keep against re-form after the join, filter -> join -> filter (10 contracts x 17 hypotheses)

Qwen3-4B, Apple M2 Max, KV cache 50,736 tokens, prefix cache reset before every run, 3 repeats. Peak KV is the highest `vllm:kv_cache_usage_perc` sampled every 0.2 s during the run. Produced by `run_sweep.py --only ...`; `analyze_reform_memory.py` prints the same medians.

| Setting | Runs | Latency, median (s) | Range (s) | Computed prompt tokens | Peak KV (share of cache) | Rows out | Second-filter calls |
|---|---|---|---|---|---|---|---|
| fjf_row | 3 | 98.6 | 98.3-100.8 | 61,567 | 0.189 | 87 | 134 |
| fjf_j10_fixed | 3 | 67.8 | 67.8-68.0 | 39,137 | 0.577 | 87 | 20 |
| fjf_j10_always | 3 | 74.5 | 74.3-74.7 | 44,068 | 0.537 | 94 | 20 |
| fjf_j10_cost | 3 | 67.8 | 67.8-67.9 | 39,137 | 0.563 | 87 | 20 |
| fjf_j17_fixed | 3 | 65.6 | 65.5-65.6 | 37,516 | 0.702 | 69 | 10 |
| fjf_j17_always | 3 | 73.0 | 73.0-73.1 | 42,965 | 0.687 | 61 | 10 |
| fjf_j17_cost | 3 | 65.4 | 65.4-65.6 | 37,516 | 0.702 | 69 | 10 |
