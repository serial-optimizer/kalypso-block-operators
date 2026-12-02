# Block semantic operators for Kalypso

A **block operator** evaluates many rows in one LLM call and returns one
validated answer per row (filter, map) or the list of matching pairs (join).
Code: `vllm/kalypso/block/`. Experiments: `experiments/`. Report:
`report/final_report.pdf`.

## Using it

A query runs on the block pipeline when the request has a `block` object;
without it Kalypso runs per row exactly as before.

```python
payload = {
  "data_path": "/data/cnli/contracts_n24",
  "block": {"mode": "pipelined",        # or "materialized" (operator at a time)
            "policy": "fixed",          # fixed | always | threshold
            "theta": 0.5,               # threshold: keep while live/size >= theta
            "linger_ms": 50,            # flush a partial block after this long (None = never)
            "ordering": "none",         # none | survival | survival_proposal | random
            "output_mode": "guided"},   # guided (JSON schema) | text (strict lines)
  "ops": [
    {"op": "sem_filter", "args": {"prompt": "...", "block_size": 4}},
    {"op": "join", "args": {"instruction": "...", "right_table": "/data/cnli/hypotheses",
                            "block_size": 8, "join_shape": "1xj"}},   # or "kxj" with "k"
    {"op": "sem_filter", "args": {"prompt": "...", "block_size": 8}},
  ],
}
```

Per operator: `block_size` (rows per block; `j` for a join), `policy`,
`theta`, `linger_ms` (override the query's), `answer_tokens_per_row` (map),
`join_shape`, `k`, `top_k` (join fanout: BM25 candidates per left row).

The response has `outputs` (rows with every operator's answer), `answers`
(every operator's answer for every row it saw), `evaluated_pairs` and `trace`
(every LLM call with start/end, block size, live rows, token usage, problems;
flush and keep/re-form decisions).

## Modules

| File | What |
|---|---|
| `core.py` | `Row` (stable id, text, parent for join pairs), `Block` (rows, live indices, chat history), `Trace` |
| `config.py` | `OpSpec`, `BlockConfig` |
| `prompts.py` | row-first prompts (`[system][rows][task]`), JSON schemas for guided decoding |
| `validate.py` | parse + validate: malformed, missing, duplicate, invented ids, truncation / completion marker |
| `operators.py` | block filter/map, block join (1 x j, k x j), recovery, admission (`KalypsoGate`) |
| `former.py` | `BlockFormer`: batch.size, linger.ms, token cap, end of input |
| `engine.py` | streaming pipeline, fixed / always / threshold block management, materialized mode |
| `ordering.py` | BM25 survival estimates and survival-aware ordering |
| `sizing.py` | filter block-size bound (proposal eq. 4) and Trummer's join cost model |
| `kalypso_adapter.py`, `llm.py` | Kalypso query -> block plan; in-process vLLM calls |

## Design decisions

1. **Row-first layout.** Rows precede the instruction so a block's prompt is
   a prefix of the next call on the same rows.
2. **Fixed boundaries continue the conversation.** A kept block's next call is
   `previous prompt + previous answer + new task naming the live rows`, so the
   whole previous prompt is served by vLLM's prefix cache.
3. **Re-formed pair blocks never mix left rows** and are laid out like the
   join prompt (`[system][LEFT RECORD][CANDIDATES]`), so they share the
   `[system + contract]` prefix with the join call.
4. **Output contract.** Guided decoding (JSON schema with exactly the
   requested ids) where supported, else strict lines ending in `END`. Join
   replies carry `"done": true` / `END`; without it the reply is treated as
   truncated. Missing or untrusted rows are re-asked in halves, then alone,
   then with a plain per-tuple question; all recovery calls are traced.
5. **Admission.** Each block call reserves `prompt + max output` tokens of KV
   memory in its stage's budget in Kalypso's `KVMemoryManager` (one combined
   reservation per block); a block larger than the stage budget runs alone.
6. **Priorities.** Downstream stages get higher vLLM priority
   (`--scheduling-policy priority`), as in Kalypso.
7. **Survival ordering.** With independent survival probabilities `P_i` and
   lengths `L_i`, the expected prefix kept after a filter is
   `sum_i L_i prod_{j<=i} P_j`; swapping adjacent rows shows it is maximised
   by sorting on `L_i P_i / (1 - P_i)` (`ordering: survival`). The proposal's
   `L_i / P_i` is `ordering: survival_proposal`.

## Tests

```bash
.venv/bin/python -m pytest tests/block -q -p no:cacheprovider --confcutdir=tests/block --rootdir=tests/block -c /dev/null
```

CPU only, with a rule-based fake model (`tests/block/fake_model.py`) that can
drop, invent, duplicate or truncate answers.
