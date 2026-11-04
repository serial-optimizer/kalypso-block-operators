KV cache 50736 tokens, model Qwen/Qwen3-4B

| setting | runs | latency_med | latency_min | latency_max | calls | cached | computed | output | rows_out | unanswered | accuracy | agree_row | agree_strict | stable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medec_filter_auto | 3/3 | 29.0 | 28.85 | 29.28 | 64 | 14112 | 27111 | 128 | 64 |  | 0.62 |  |  | True |
| medec_map_auto | 3/3 | 28.7 | 28.51 | 28.68 | 64 | 8064 | 27143 | 147 | 64 |  | 0.2 |  |  | True |
| rev50_auto | 3/3 | 5.7 | 5.66 | 5.75 | 64 | 7472 | 5234 | 128 | 6 |  | 0.59 |  |  | True |
| rev90_auto | 3/3 | 5.8 | 5.73 | 5.79 | 64 | 7440 | 5307 | 128 | 13 |  | 0.3 |  |  | True |
| join_auto | 3/3 | 52.9 | 52.7 | 53.04 | 20 | 26176 | 34862 | 304 | 128 | 0 |  |  |  | True |
| fjm_auto | 3/3 | 136.7 | 135.52 | 138.5 | 50 | 111904 | 39275 | 4763 | 129 | 0 |  |  |  | False |
| fjf_auto | 3/3 | 67.8 | 67.62 | 68.35 | 50 | 111904 | 39137 | 552 | 87 | 0 |  |  |  | True |
