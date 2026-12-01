Accuracy against labels (M3 sweep inputs): 64 MEDEC notes (40 with an error), 10 contracts (84/170 entailed pairs)

| setting | accuracy | precision | recall | f1 | kept | gold_pos | n | unmatched | uniform_blocks | uniform_chance |
|---|---|---|---|---|---|---|---|---|---|---|
| join_j10 | 0.6 | 0.562 | 0.857 | 0.679 | 128 | 84 |  | 0 |  |  |
| join_j17 | 0.576 | 0.549 | 0.798 | 0.65 | 122 | 84 |  | 0 |  |  |
| join_j2 | 0.547 | 0.522 | 0.988 | 0.683 | 159 | 84 |  | 0 |  |  |
| join_j5 | 0.512 | 0.503 | 0.976 | 0.664 | 163 | 84 |  | 0 |  |  |
| join_pair | 0.624 | 0.575 | 0.917 | 0.706 | 134 | 84 |  | 0 |  |  |
| medec_filter_b16 | 0.453 | 0.586 | 0.425 | 0.493 | 29 | 40 |  |  | 3/4 | 0.0 |
| medec_filter_b4 | 0.453 | 0.586 | 0.425 | 0.493 | 29 | 40 |  |  | 14/16 | 0.13 |
| medec_filter_b8 | 0.578 | 0.638 | 0.75 | 0.69 | 47 | 40 |  |  | 7/8 | 0.08 |
| medec_filter_row | 0.625 | 0.625 | 1.0 | 0.769 | 64 | 40 |  |  |  |  |
| medec_filter_strict | 0.625 | 0.625 | 1.0 | 0.769 | 64 | 40 |  |  |  |  |
| medec_map_b16 | 0.825 |  |  |  |  |  | 40 |  |  |  |
| medec_map_b4 | 0.7 |  |  |  |  |  | 40 |  |  |  |
| medec_map_b8 | 0.775 |  |  |  |  |  | 40 |  |  |  |
| medec_map_row | 0.175 |  |  |  |  |  | 40 |  |  |  |
| medec_map_strict | 0.2 |  |  |  |  |  | 40 |  |  |  |
