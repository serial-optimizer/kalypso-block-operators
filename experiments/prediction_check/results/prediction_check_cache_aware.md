| group | settings | Spearman | measured best | predicted best | best matches | median abs error % |
|---|---|---|---|---|---|---|
| outside/reviews/sel0.1 | 5 | 0.9 | 8 | 8 | True | 5.2 |
| outside/reviews/sel0.5 | 5 | 0.7 | 8 | 4 | False | 2.7 |
| outside/reviews/sel0.9 | 5 | 0.9 | 4 | 4 | True | 5.4 |
| outside/filter | 4 | 0.8 | 1 | 1 | True | 6.95 |
| outside/map_id | 5 | 1.0 | 1 | 1 | True | 15.5 |
| outside/join | 6 | 1.0 | 1x10 | 1x10 | True | 6.75 |
| outside/map_fix | 4 | 1.0 | 1 | 1 | True | 15.950000000000001 |
| engine/medec_filter | 5 | 1.0 | medec_filter_strict | medec_filter_strict | True | 7.2 |
| engine/medec_map | 5 | 1.0 | medec_map_strict | medec_map_strict | True | 12.4 |
| engine/reviews/sel0.1 | 4 | 1.0 | rev10_strict | rev10_strict | True | 7.6 |
| engine/reviews/sel0.5 | 4 | 0.8 | rev50_strict | rev50_strict | True | 9.25 |
| engine/reviews/sel0.9 | 4 | 1.0 | rev90_strict | rev90_strict | True | 10.15 |
| engine/join | 5 | 0.9 | join_j10 | join_j17 | False | 9.0 |
| engine/fjm | 4 | 0.8 | fjm_j10_fixed | fjm_j5_fixed | False | 50.05 |
| engine/fjf | 3 | 1.0 | fjf_j17_fixed | fjf_j17_fixed | True | 19.5 |

| group | setting | measured s | predicted s | error % |
|---|---|---|---|---|
| outside/reviews/sel0.1 | 1 | 5.6 | 5.1 | -9.0 |
| outside/reviews/sel0.1 | 4 | 5.9 | 6.8 | 15.2 |
| outside/reviews/sel0.1 | 8 | 4.9 | 4.7 | -5.2 |
| outside/reviews/sel0.1 | 16 | 5.2 | 5.0 | -4.1 |
| outside/reviews/sel0.1 | 32 | 5.5 | 5.4 | -0.9 |
| outside/reviews/sel0.5 | 1 | 5.7 | 5.2 | -8.4 |
| outside/reviews/sel0.5 | 4 | 5.4 | 5.2 | -3.8 |
| outside/reviews/sel0.5 | 8 | 5.4 | 5.2 | -2.4 |
| outside/reviews/sel0.5 | 16 | 5.8 | 5.7 | -1.2 |
| outside/reviews/sel0.5 | 32 | 6.4 | 6.6 | 2.7 |
| outside/reviews/sel0.9 | 1 | 5.7 | 5.3 | -8.1 |
| outside/reviews/sel0.9 | 4 | 5.5 | 5.3 | -4.5 |
| outside/reviews/sel0.9 | 8 | 5.6 | 5.3 | -5.9 |
| outside/reviews/sel0.9 | 16 | 6.4 | 6.1 | -5.4 |
| outside/reviews/sel0.9 | 32 | 7.3 | 7.1 | -2.0 |
| outside/filter | 1 | 12.4 | 11.4 | -7.5 |
| outside/filter | 4 | 16.4 | 15.1 | -8.0 |
| outside/filter | 8 | 18.5 | 18.7 | 1.3 |
| outside/filter | 16 | 19.7 | 18.5 | -6.4 |
| outside/map_id | 1 | 15.0 | 13.3 | -11.3 |
| outside/map_id | 4 | 19.4 | 17.0 | -12.4 |
| outside/map_id | 8 | 23.6 | 20.0 | -15.5 |
| outside/map_id | 16 | 32.2 | 27.2 | -15.5 |
| outside/map_id | 32 | 50.9 | 42.0 | -17.4 |
| outside/join | pair | 41.1 | 39.8 | -3.2 |
| outside/join | 1x2 | 44.2 | 40.6 | -8.3 |
| outside/join | 1x5 | 40.3 | 36.9 | -8.5 |
| outside/join | 1x10 | 38.4 | 32.9 | -14.3 |
| outside/join | 2x5 | 54.9 | 52.1 | -5.2 |
| outside/join | 2x10 | 51.7 | 50.9 | -1.5 |
| outside/map_fix | 1 | 28.8 | 24.0 | -16.6 |
| outside/map_fix | 4 | 30.4 | 25.7 | -15.3 |
| outside/map_fix | 8 | 38.0 | 30.5 | -19.7 |
| outside/map_fix | 16 | 54.6 | 46.9 | -14.0 |
| engine/medec_filter | medec_filter_row | 39.3 | 36.6 | -6.9 |
| engine/medec_filter | medec_filter_strict | 28.8 | 26.8 | -7.2 |
| engine/medec_filter | medec_filter_b4 | 34.6 | 31.6 | -8.5 |
| engine/medec_filter | medec_filter_b8 | 39.8 | 36.6 | -7.8 |
| engine/medec_filter | medec_filter_b16 | 50.1 | 46.7 | -6.9 |
| engine/medec_map | medec_map_row | 33.0 | 30.5 | -7.7 |
| engine/medec_map | medec_map_strict | 28.5 | 26.3 | -7.8 |
| engine/medec_map | medec_map_b4 | 37.5 | 32.8 | -12.4 |
| engine/medec_map | medec_map_b8 | 46.2 | 39.6 | -14.3 |
| engine/medec_map | medec_map_b16 | 62.2 | 54.1 | -13.1 |
| engine/reviews/sel0.1 | rev10_row | 9.4 | 8.6 | -9.0 |
| engine/reviews/sel0.1 | rev10_strict | 5.5 | 4.9 | -11.1 |
| engine/reviews/sel0.1 | rev10_b8 | 5.6 | 5.2 | -6.2 |
| engine/reviews/sel0.1 | rev10_b16 | 5.7 | 5.4 | -5.5 |
| engine/reviews/sel0.5 | rev50_row | 9.5 | 8.7 | -8.1 |
| engine/reviews/sel0.5 | rev50_strict | 5.7 | 5.1 | -10.4 |
| engine/reviews/sel0.5 | rev50_b8 | 6.2 | 5.6 | -10.6 |
| engine/reviews/sel0.5 | rev50_b16 | 6.1 | 5.7 | -7.2 |
| engine/reviews/sel0.9 | rev90_row | 9.5 | 8.7 | -8.6 |
| engine/reviews/sel0.9 | rev90_strict | 5.7 | 5.1 | -10.3 |
| engine/reviews/sel0.9 | rev90_b8 | 6.3 | 5.6 | -10.0 |
| engine/reviews/sel0.9 | rev90_b16 | 7.1 | 6.2 | -12.6 |
| engine/join | join_pair | 72.3 | 68.2 | -5.7 |
| engine/join | join_j2 | 61.8 | 53.8 | -12.9 |
| engine/join | join_j5 | 55.4 | 50.5 | -9.0 |
| engine/join | join_j10 | 52.7 | 48.3 | -8.3 |
| engine/join | join_j17 | 53.2 | 46.2 | -13.3 |
| engine/fjm | fjm_row | 190.5 | 93.5 | -50.9 |
| engine/fjm | fjm_j5_fixed | 145.6 | 68.3 | -53.1 |
| engine/fjm | fjm_j10_fixed | 136.9 | 69.6 | -49.2 |
| engine/fjm | fjm_j17_fixed | 151.9 | 80.0 | -47.3 |
| engine/fjf | fjf_row | 98.2 | 82.2 | -16.3 |
| engine/fjf | fjf_j10_fixed | 67.6 | 52.6 | -22.1 |
| engine/fjf | fjf_j17_fixed | 65.4 | 52.6 | -19.5 |
