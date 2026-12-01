# Peak KV per row and in blocks, operators alone

Qwen3-4B, Apple M2 Max, KV cache 50,736 tokens, prefix cache reset before every run, 3 repeats. Peak KV is the highest `vllm:kv_cache_usage_perc` sampled every 0.2 s during the run. Produced by `run_sweep.py --only ...`; `analyze_reform_memory.py` prints the same medians.

| Setting | Runs | Latency, median (s) | Range (s) | Computed prompt tokens | Peak KV (share of cache) | Rows out |
|---|---|---|---|---|---|---|
| medec_filter_strict | 3 | 28.9 | 28.9-29.0 | 27,111 | 0.055 | 64 |
| medec_filter_b8 | 3 | 39.8 | 39.8-39.9 | 27,535 | 0.477 | 47 |
| medec_map_strict | 3 | 28.5 | 28.5-28.6 | 27,143 | 0.083 | 64 |
| medec_map_b8 | 3 | 46.2 | 46.2-46.3 | 27,407 | 0.550 | 64 |
| join_pair | 3 | 72.4 | 72.4-72.8 | 48,010 | 0.140 | 134 |
| join_j10 | 3 | 52.7 | 52.7-52.9 | 34,862 | 0.557 | 128 |
