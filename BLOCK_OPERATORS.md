# Block operators in Kalypso

This adds **block operators** to Kalypso: semantic filter, map and join that
evaluate a block of rows in **one LLM call**, instead of one call per row, and
that compose in Kalypso's pipelined executor. Without `block_size` on an
operator, Kalypso runs exactly as before (same requests, same outputs).

Code comments refer to the sections below as `BLOCK_OPERATORS.md §N`.

## Quick start

Block settings are per operator, in the query's `args`:

```python
ops = [
    {"op": "sem_filter", "args": {"prompt": FILTER, "block_size": 8}},
    {"op": "join", "args": {"instruction": JOIN, "right_table": RIGHT_DIR,
                            "block_size": 10}},
    {"op": "sem_map", "args": {"prompt": MAP, "block_size": 10,
                               "answer_tokens_per_row": 64}},
]
```

| Setting | Arguments |
|---|---|
| Kalypso as before | none |
| Block filter | `block_size: k` (`answer_format: "select"` default, `"keys"` = M1 format) |
| Block map | `block_size: k`, `answer_tokens_per_row: n` |
| Block join (1 x j) | on the `join` op: `block_size: j` |
| Let Kalypso choose (§10) | `block_size: "auto"` (optional `auto_max_k`, `auto_join_j`, `selectivity_hint`) |
| What happens after a block operator (§4) | `reform: "cost"` (default) / `"never"` / `"always"` / a threshold in [0, 1] |
| Token cap on a block (§7) | `max_block_tokens: n` (default 90 % of `KALYPSO_MAX_MODEL_LEN`) |
| Per-row baseline options (§11) | `strict_parse: true`, `layout: "condition_first"` |

The benchmark clients expose these as environment variables:
`MEDEC_BLOCK_SIZE`, `MEDEC_MAP_BLOCK_SIZE`, `MEDEC_REFORM`,
`MEDEC_ANSWER_FORMAT`, `MEDEC_STRICT_PARSE`, `MEDEC_LAYOUT`
(`vllm/kalypso/benchmark/client_medec_filter_map_map.py`) and
`CNLI_FILTER_BLOCK_SIZE`, `CNLI_JOIN_BLOCK_SIZE`, `CNLI_MAP_BLOCK_SIZE`,
`CNLI_REFORM`, `CNLI_MAX_BLOCK_TOKENS`, `CNLI_STRICT_PARSE`
(`client_contract_nli_filter_join_map.py`).

Every query response now has a `"stats"` field (§9). Start the server with
`--enable-prompt-tokens-details` to get cached-token counts.

## Where the code is

| File | What |
|---|---|
| `vllm/kalypso/sem_ops/block_prompt.py` | prompts, continuation turns, reply parsers (§5, §8) |
| `vllm/kalypso/sem_ops/block_base.py` | one block call, shared by all block operators |
| `vllm/kalypso/sem_ops/filters.py` | `BlockSemFilter`, `BlockSemJoin` |
| `vllm/kalypso/sem_ops/map.py` | `BlockSemMap` |
| `vllm/kalypso/sem_ops/joins.py`, `context/context.py` | `parent_id` on join children |
| `vllm/kalypso/controller/stage.py` | `BlockTask`, admission, `run_block` (§3, §6, §7) |
| `vllm/kalypso/controller/strategy.py` | keep or split a block (§4) |
| `vllm/kalypso/controller/plan.py` | `parse_ops` arguments, stage minimum, resolving `"auto"` |
| `vllm/kalypso/controller/autobatch.py` | `block_size: "auto"`: per row or a block size per operator (§10) |
| `vllm/kalypso/execution/pipeline_execution.py` | routing rows after a block |
| `vllm/kalypso/execution/query_stats.py` | per-query measurements (§9) |

## Tests

Unit tests with a stub model and tokenizer (no GPU, no server) are in
`tests/kalypso/`. They use `unittest`, so run each file directly after
`pip install -e .`:

```bash
python tests/kalypso/test_block_formats.py     # prompts and parsers (§5, §8)
python tests/kalypso/test_block_operators.py   # BlockSemFilter / Map / Join
python tests/kalypso/test_block_pipeline.py    # fixed blocks, strategy, cap (§3-§7)
python tests/kalypso/test_query_stats.py       # per-query stats (§9)
python tests/kalypso/test_autobatch.py         # block_size "auto" (§10)
python tests/kalypso/test_block_filter.py      # M1 block filter
```

## §1 What was measured

Qwen3-4B on an Apple M2 Max (vLLM 0.29 with the Metal backend), KV cache
fixed at 50,736 tokens, prefix cache reset before every run, 3 repeats
(medians; repeats agree within ~1 %). Harness and raw results:
`experiments/sweep_m3/`; full analysis: `report/milestone3_report.pdf`.

| Workload | Kalypso per row | Per row, instruction first | Blocks |
|---|---|---|---|
| MEDEC filter, 64 notes | 39.3 s | **28.8 s** | k = 4 / 8 / 16: 34.6 / 39.8 / 50.1 s |
| MEDEC sentence-ID map, 64 | 33.0 s | **28.5 s** | 37.5 / 46.2 / 62.2 s |
| Reviews filter, sel. 0.5 | 9.5 s | **5.7 s** | k = 8 / 16: 6.2 / 6.1 s |
| ContractNLI join, 10 x 17 | 72.3 s (pairs) | | j = 2 / 5 / 10 / 17: 61.8 / 55.4 / **52.7** / 53.2 s |
| filter -> join -> map | 190.5 s | | j = 5 / 10 / 17: 145.6 / **136.9** / 151.9 s |
| filter -> join -> filter | 98.2 s | | j = 10 / 17: 67.6 / **65.4** s |

- **Filter and map blocks were slower than per row** in every case. With
  the instruction first, the prefix cache shares it across per-row calls, so
  a block cannot save prefill (its rows also attend over each other), and
  its reply decodes serially while per-row replies decode in parallel.
- **1 x j joins were up to 27 % faster than pairs**, flat from j = 10: the
  left row (a contract) is a cached prefix, and j cuts the attention over
  it. In pipelines, a per-row filter, a 1 x j join and a continued block
  after it (§3) were 28-33 % faster than per row.
- **k x j joins** (several left rows per call) were slower and lost pairs;
  **a block filter in front of a join** hurt, because its prompt is not a
  prefix of the join's, so the join recomputes every left row.
- The KV cache size moves results (27 % on the per-row ContractNLI
  pipeline between a 19K- and a 46K-token cache); report it with every
  number.
- **Blocks hold more KV cache**: peak KV is 3-9x that of per row (MEDEC
  filter 0.055 vs 0.48 of the cache at k = 8; map 0.083 vs 0.55; join 0.14
  for pairs vs 0.56 at j = 10; filter -> join -> filter 0.19 vs 0.58-0.70).
  Results: `experiments/sweep_m3/results/2026-12-01_memory/` and
  `2026-12-01_reform/`.
- **Re-forming after a 1 x j join did not pay** (§4): 10-11 % slower than
  keeping the blocks, 4.9-5.4K more computed prompt tokens, and peak KV only
  2-7 % lower, because the rows that die are short hypotheses while the
  contract is live in every block. The cost rule kept every block.
- **Blocks change answers.** Against labels
  (`experiments/sweep_m3/results/2026-11-03_full/accuracy_m3.md`), join F1
  is 0.71 per pair and 0.65-0.68 for 1 x j blocks, with recall falling as j
  grows (accepting every pair scores 0.66); MEDEC block filters mostly gave
  a whole block the same answer; block maps found the erroneous sentence
  more often than per row (0.70-0.82 vs 0.18-0.20). Agreement with per row
  is 0.67-0.79 for the join and lower for filters and maps. A faster block
  setting is a different result, not the same result sooner.

## §3 Fixed blocks across operators

A block forms at its first block operator and runs, in one scheduler task,
the consecutive block operators of its stage. Each later operator
**continues the block's conversation**: its prompt is the previous prompt,
the previous answer, and a new turn naming only the live rows and repeating
the full instruction and answer format. vLLM's prefix cache then serves the
whole previous prompt. A block always splits at a per-row operator, a join
fanout or the end of the stage. Row numbers are positions 1..k, fixed for the
block's life.

## §4 Keep or split: the strategy

After each block operator, if the next one is also a block operator, the
strategy decides whether the block goes on (fixed) or splits (its live rows
are re-packed into new blocks at the next operator):
- `never` keeps, `always` splits, a threshold θ keeps while live / k >= θ;
- `cost` (default) compares the cost of keeping the dead rows (decode time
  spent attending over their KV) with the cost of re-sending the live rows
  (one prefill). Its constants come from a fit on one machine; tune them in
  `CostRulePolicy`, or pass any object with `keep_block(info)`.
Every decision is logged in the query stats with its reason and inputs.

### §4a The strategy object

`reform` is set per block operator and read after that operator, so a query
can keep a block after the filter and split it after a map.
`controller/strategy.py` holds the policies; `BlockInfo` is what they see.

### §4b Cost-rule inputs and memory pressure

- Dead tokens are each dead row's own tokens (a join candidate's text, not
  its shared left row).
- Re-form cost is the prefill of the prompt a re-formed block would actually
  send.
- A block splits for memory pressure only when other work at its stage is
  waiting and failed admission, and the block's KV is mostly dead rows.
  Kalypso's own reservation total is not used: it overstates vLLM's real use.
- Rows from a join fanout are grouped by parent, and a block of them sends
  the parent's history once (`BlockOpMixin.block_layout`).

## §5 Prompt layout

The first operator to touch a row or block puts its condition first; every
later operator appends its turn at the end. This lets all blocks of an
operator share the condition in the prefix cache, and every later operator
reuse everything before it. After a join, the pair's history (left row first)
comes first, as Kalypso builds join pairs.

## §6 Reservation

A block reserves its largest call (the last of its span) and holds it until
it splits. With no pinning, that reservation is what keeps admission from
crowding out the block's KV. The planner's stage minimum is computed from a
sample block.

## §7 Token cap

Admission cuts a block, from the end, until its largest call fits
`max_block_tokens`. A single row over the cap still runs alone.

## §8 Formats and parsing

- Filter: the numbers of the passing rows, then `DONE` (`NONE` + `DONE` for
  none). Map: one `Row <n>: <answer>` line per live row, then `DONE`. Join:
  the numbers of the matching candidates, then `DONE`.
- Parsers accept only the IDs that were asked about. Without `DONE` an
  unlisted row is unanswered, not false. A cut-off reply keeps what was
  finished; a reply that ignored the format is distrusted.
- Rows a filter or join rejected stay in the block's prompt as text (their
  KV is already paid for) and are never asked about again.
- Unanswered rows are re-asked alone once at the same operator, then dropped
  and counted.

## §9 Measurement

`execution/query_stats.py` records every LLM call under the operator that
made it, per query: calls, prompt / cached / computed / output tokens, and
each operator's first start and last end (overlap = pipelining). Returned in
the query response under `"stats"`, together with operator counters and the
block decision log.

## §10 Auto block size

`block_size: "auto"` on `sem_filter`, `sem_map` or `join` lets Kalypso decide,
per operator, between per row and a block size. It runs once per query,
after the rows are loaded and before the plan is built
(`controller/autobatch.py`, called from `SemanticPlan.execute`), and
rewrites each `"auto"` into a number or into per row. Operators with a
numeric `block_size`, or none, are not touched. Operators are visited in
pipeline order and the first rule that applies decides:

1. **Join:** 1 x j with j = min(10, right rows, largest j under the token
   cap). One left row per call keeps it a cached prefix. j = 10 is a
   measured value (`auto_join_j` overrides it).
2. **After a block operator:** the same k, continuing the block (§3), whose
   whole prompt is then a cached prefix.
3. **A filter feeding a join:** per row, row first, so each left row stays a
   cached prefix of the join's prompts.
4. **Any other filter or map:** the k in {1, 4, 8, 16} with the lowest
   latency predicted by the cost model, within the token cap and
   `auto_max_k`. k = 1 means per row with the instruction first and the
   strict parse (§11).

The cost model predicts prefill from computed and cached prompt tokens and
decode from reply length and the number of sequences decoding together; its
constants come from `experiments/engine_profile/` and are specific to one
machine and model. For another machine or model, run
`experiments/engine_profile/profile_engine.py` and `fit_cost.py` there and
start the server with `KALYPSO_COST_MODEL=<path to cost_model.json>`; unset,
the built-in Apple M2 Max fit is used. The keep-or-split cost rule (§4)
still uses the built-in prefill constants. Every decision, with its reason,
predicted latencies and the fit it used (`cost_model`), is returned in the
query stats under `counters.auto_block_size`. Accuracy is
not modelled: `auto_max_k` caps k by hand. The derivation and the
validation are in `report/milestone3_report.pdf`, Sections 4, 5 and 7.

## §11 Per-row baseline options

The default per-row filter is unchanged. Opt-in options for comparisons:
- `strict_parse`: the reply's first word (TRUE/FALSE) decides. By default a
  row passes unless the reply contains "false" anywhere.
- `layout: "condition_first"`: the first operator's condition before the row,
  later operators appending, and the filter keeping its turn in the row's
  history.

## M1 decisions (the first block filter, kept for comparison)

1. A block is a separate `BlockTask` with its own task id; the per-row path
   is untouched.
2. Blocks form at admission, from rows waiting at the same operator, in queue
   order.
3. A block's survivors continue as ordinary row tasks.
4. A block reserves only its own calls; survivors reserve their per-row
   operators when admitted again. A block that doesn't fit is force-launched
   once nothing else runs.
5. A row leaving a block looks exactly as after the per-row operator: same
   history, one output entry.
6. M1 format: one boolean per row ID as schema-constrained JSON
   (`answer_format: "keys"`); no repetition penalties on block calls.
7. A row without an answer is retried alone once, then dropped and counted.
8. A partial block runs immediately rather than waiting to fill up.
