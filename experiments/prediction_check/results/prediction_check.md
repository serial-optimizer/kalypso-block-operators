| group | settings | Spearman | measured best | predicted best | best matches | median abs error % |
|---|---|---|---|---|---|---|
| outside/reviews/sel0.1 | 5 | 0.9 | 8 | 8 | True | 5.4 |
| outside/reviews/sel0.5 | 5 | 0.7 | 8 | 4 | False | 2.6 |
| outside/reviews/sel0.9 | 5 | 0.9 | 4 | 4 | True | 5.5 |
| outside/filter | 4 | 0.8 | 1 | 1 | True | 8.1 |
| outside/map_id | 5 | 1.0 | 1 | 1 | True | 15.7 |
| outside/join | 6 | 0.89 | 1x10 | 1x10 | True | 17.5 |
| outside/map_fix | 4 | 1.0 | 1 | 1 | True | 16.2 |
| engine/medec_filter | 5 | 0.9 | medec_filter_strict | medec_filter_strict | True | 9.2 |
| engine/medec_map | 5 | 1.0 | medec_map_strict | medec_map_strict | True | 13.3 |
| engine/reviews/sel0.1 | 4 | 1.0 | rev10_strict | rev10_strict | True | 8.3 |
| engine/reviews/sel0.5 | 4 | 0.8 | rev50_strict | rev50_strict | True | 10.0 |
| engine/reviews/sel0.9 | 4 | 1.0 | rev90_strict | rev90_strict | True | 11.15 |
| engine/join | 5 | 0.5 | join_j10 | join_j5 | False | 22.2 |
| engine/fjm | 4 | 0.8 | fjm_j10_fixed | fjm_j5_fixed | False | 54.35 |
| engine/fjf | 3 | 0.5 | fjf_j17_fixed | fjf_j10_fixed | False | 26.3 |

| group | setting | measured s | predicted s | error % |
|---|---|---|---|---|
| outside/reviews/sel0.1 | 1 | 5.6 | 5.1 | -9.2 |
| outside/reviews/sel0.1 | 4 | 5.9 | 6.7 | 14.9 |
| outside/reviews/sel0.1 | 8 | 4.9 | 4.7 | -5.4 |
| outside/reviews/sel0.1 | 16 | 5.2 | 4.9 | -4.3 |
| outside/reviews/sel0.1 | 32 | 5.5 | 5.4 | -1.0 |
| outside/reviews/sel0.5 | 1 | 5.7 | 5.2 | -8.6 |
| outside/reviews/sel0.5 | 4 | 5.4 | 5.2 | -4.1 |
| outside/reviews/sel0.5 | 8 | 5.4 | 5.2 | -2.6 |
| outside/reviews/sel0.5 | 16 | 5.8 | 5.7 | -1.4 |
| outside/reviews/sel0.5 | 32 | 6.4 | 6.6 | 2.6 |
| outside/reviews/sel0.9 | 1 | 5.7 | 5.3 | -8.3 |
| outside/reviews/sel0.9 | 4 | 5.5 | 5.3 | -4.8 |
| outside/reviews/sel0.9 | 8 | 5.6 | 5.3 | -6.2 |
| outside/reviews/sel0.9 | 16 | 6.4 | 6.1 | -5.5 |
| outside/reviews/sel0.9 | 32 | 7.3 | 7.1 | -2.1 |
| outside/filter | 1 | 12.4 | 11.2 | -9.2 |
| outside/filter | 4 | 16.4 | 14.9 | -9.1 |
| outside/filter | 8 | 18.5 | 18.6 | 0.4 |
| outside/filter | 16 | 19.7 | 18.3 | -7.1 |
| outside/map_id | 1 | 15.0 | 13.3 | -11.8 |
| outside/map_id | 4 | 19.4 | 16.9 | -12.9 |
| outside/map_id | 8 | 23.6 | 19.9 | -15.9 |
| outside/map_id | 16 | 32.2 | 27.2 | -15.7 |
| outside/map_id | 32 | 50.9 | 42.0 | -17.5 |
| outside/join | pair | 41.1 | 33.1 | -19.6 |
| outside/join | 1x2 | 44.2 | 34.4 | -22.2 |
| outside/join | 1x5 | 40.3 | 33.2 | -17.5 |
| outside/join | 1x10 | 38.4 | 32.8 | -14.4 |
| outside/join | 2x5 | 54.9 | 45.3 | -17.5 |
| outside/join | 2x10 | 51.7 | 50.9 | -1.6 |
| outside/map_fix | 1 | 28.8 | 23.9 | -16.8 |
| outside/map_fix | 4 | 30.4 | 25.6 | -15.6 |
| outside/map_fix | 8 | 38.0 | 30.4 | -19.9 |
| outside/map_fix | 16 | 54.6 | 46.8 | -14.1 |
| engine/medec_filter | medec_filter_row | 39.3 | 36.4 | -7.4 |
| engine/medec_filter | medec_filter_strict | 28.8 | 26.1 | -9.4 |
| engine/medec_filter | medec_filter_b4 | 34.6 | 31.0 | -10.2 |
| engine/medec_filter | medec_filter_b8 | 39.8 | 36.1 | -9.2 |
| engine/medec_filter | medec_filter_b16 | 50.1 | 46.2 | -7.8 |
| engine/medec_map | medec_map_row | 33.0 | 30.3 | -8.2 |
| engine/medec_map | medec_map_strict | 28.5 | 25.9 | -9.1 |
| engine/medec_map | medec_map_b4 | 37.5 | 32.5 | -13.3 |
| engine/medec_map | medec_map_b8 | 46.2 | 39.3 | -15.0 |
| engine/medec_map | medec_map_b16 | 62.2 | 53.8 | -13.5 |
| engine/reviews/sel0.1 | rev10_row | 9.4 | 8.5 | -9.5 |
| engine/reviews/sel0.1 | rev10_strict | 5.5 | 4.9 | -12.2 |
| engine/reviews/sel0.1 | rev10_b8 | 5.6 | 5.2 | -7.1 |
| engine/reviews/sel0.1 | rev10_b16 | 5.7 | 5.4 | -6.3 |
| engine/reviews/sel0.5 | rev50_row | 9.5 | 8.7 | -8.6 |
| engine/reviews/sel0.5 | rev50_strict | 5.7 | 5.0 | -11.5 |
| engine/reviews/sel0.5 | rev50_b8 | 6.2 | 5.5 | -11.4 |
| engine/reviews/sel0.5 | rev50_b16 | 6.1 | 5.6 | -7.9 |
| engine/reviews/sel0.9 | rev90_row | 9.5 | 8.6 | -9.1 |
| engine/reviews/sel0.9 | rev90_strict | 5.7 | 5.1 | -11.4 |
| engine/reviews/sel0.9 | rev90_b8 | 6.3 | 5.6 | -10.9 |
| engine/reviews/sel0.9 | rev90_b16 | 7.1 | 6.2 | -13.2 |
| engine/join | join_pair | 72.3 | 56.3 | -22.2 |
| engine/join | join_j2 | 61.8 | 44.7 | -27.5 |
| engine/join | join_j5 | 55.4 | 43.1 | -22.2 |
| engine/join | join_j10 | 52.7 | 43.4 | -17.5 |
| engine/join | join_j17 | 53.2 | 46.0 | -13.6 |
| engine/fjm | fjm_row | 190.5 | 82.6 | -56.7 |
| engine/fjm | fjm_j5_fixed | 145.6 | 63.1 | -56.6 |
| engine/fjm | fjm_j10_fixed | 136.9 | 65.5 | -52.1 |
| engine/fjm | fjm_j17_fixed | 151.9 | 76.4 | -49.7 |
| engine/fjf | fjf_row | 98.2 | 72.4 | -26.3 |
| engine/fjf | fjf_j10_fixed | 67.6 | 48.6 | -28.1 |
| engine/fjf | fjf_j17_fixed | 65.4 | 49.0 | -25.0 |
