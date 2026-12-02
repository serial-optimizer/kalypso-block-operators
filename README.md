<p align="center">
  <img src="icon.png" alt="Kalypso logo" width="200">
</p>

<h1 align="center">Block Semantic Operators for Kalypso, on an NVIDIA L4</h1>

<p align="center">
Evaluating many tuples per LLM call in pipelined semantic queries<br>
CS692S Systems for Machine Learning, Fall 2026 &middot; branch <code>venkat-l4</code>
</p>

---

[Kalypso](README_KALYPSO.md) runs LLM-powered operators (filter, map, join) one
row, or one candidate pair, per LLM request and lets vLLM batch the requests.
This branch adds **block operators**: a block filter, block map and block join
evaluate **many rows in one LLM call** and return a validated answer per row (or
the matching pairs, for a join). Blocks stream through a pipelined executor that
runs beside Kalypso's scheduler and shares its KV memory manager. The branch
measures when this helps, on Qwen3-4B served by vLLM 0.29 on one **NVIDIA L4
(24 GB)** GPU on Modal: **617 queries over 261 settings, all complete, with no
unanswered row**.

**Final report:** [`report_l4/final_report.pdf`](report_l4/final_report.pdf) (14 pages)
&middot; **Design note:** [`BLOCKS.md`](BLOCKS.md)
&middot; **Original Kalypso README:** [`README_KALYPSO.md`](README_KALYPSO.md)

> This branch is a separate implementation from the one on `main` (block
> operators inside Kalypso's scheduler with `block_size: "auto"`, measured on an
> Apple M2 Max). Both change the same Kalypso files, so this branch keeps
> Kalypso's per-row operators unmodified and removes the in-scheduler ones; they
> remain on `main`.

## How it fits into Kalypso

```
POST /v1/semantic/query  {"ops": [...], "block": {...}}
        |
        v
SemanticPlan.execute ── no "block" ──> Kalypso per row, unchanged
        |
        | "block" present
        v
vllm/kalypso/block/  streaming block pipeline
  stage 1 ──> stage 2 ──> stage 3        one stage per operator, all active at once
    |  block former: batch.size, linger.ms, token cap, end of input
    |  block task:   one LLM call per block, KV reserved in Kalypso's KVMemoryManager
    |  reply:        xgrammar-guided JSON or strict text -> validate -> recover
    v
  keep the block (continue its conversation)  or  re-form the live rows
```

Kalypso changed in four small places: the query accepts an optional `block`
object, `SemanticPlan.execute` routes such queries to the block pipeline, the
semantic endpoint returns the block result, and per-row joins record the right
row's index so their output can be scored.

## Features

| | |
|---|---|
| Operators | block filter, block map, block join in two shapes: **1 x j** (one left row, j candidates) and **k x j** (Trummer's block nested-loop join); BM25 **top-k** candidates to control join fanout |
| Output contract | **xgrammar**-guided JSON that admits exactly the requested row labels, or a strict line format ending in `END` |
| Validation | malformed output, missing, duplicate and invented row ids, truncation (`finish_reason=length` or no completion marker) |
| Recovery | re-ask in half-size blocks, then single rows, then a plain per-tuple question, then a default (counted as unrecovered); every recovery call is traced and counted |
| Block formation | `batch.size`, `linger.ms` flush timeout, token cap, end of input |
| Block management | **fixed** boundaries (continue the block's conversation, served by the prefix cache), **always** re-form, **threshold** re-form at live share theta |
| Ordering | BM25 survival estimates; order by `L*P/(1-P)` (optimal, derived in the report) or the proposal's `L/P` |
| Execution | **pipelined** (all stages active at once) or **materialized** (operator at a time) |
| Admission | each block call reserves prompt + maximum output tokens in Kalypso's `KVMemoryManager` |
| Cost models | Trummer's token-cost model and the filter bound; our **latency model** `L = U / Theta + tau * D` with a closed-form block size `k* = sqrt(p_u n / (Theta g tau))` |
| Tracing | every LLM call (start, end, block, live rows, tokens, problems), every flush and keep / re-form decision |

## Headline results on the L4

Qwen3-4B, vLLM 0.29, prefix caching, medians of 2-3 repeats.

| Workload | Kalypso per row | Block operators | |
|---|---|---|---|
| ContractNLI join alone, 24 contracts x 17 hypotheses | 13.8 s, 408 requests | **1 x 17: 8.6 s (text) / 9.7 s (guided), 24 requests** | **30-38 % faster**, same F1 |
| Trummer's optimum: 24 x 17 in one prompt | | 64.6 s | 4.7x slower than per pair |
| ContractNLI filter -> join -> filter | **12.9 s**, 347 requests | 15.4 s (1 x 17), 16.2 s (1 x 8, 102 requests) | fewer requests, not faster |
| MEDEC filter -> map -> map, 64 notes | 10.1 s | k = 1: 8.8 s; k = 16: 32-44 s | maps decode serially in a block |
| MEDEC filter alone / map alone | 5.8 s / 5.3 s | k = 2: 5.6-5.9 s / 5.7 s | no gain |

- **When blocks help.** A 1 x j join with a long left row and short candidates
  sends the contract once per call instead of once per pair. Block filters and
  maps over short rows gain nothing: vLLM's prefix cache already shares the
  instruction and the row across per-row requests, while a block reply is one
  sequence whose answers decode one after another. Putting several contracts in
  one prompt (k x j) destroys the cached prefix: slower than 1 x 17 from k = 4
  on, and 4.7x slower than per pair at k = 24.
- **Pipelining** beats materialized execution in **all 15** settings (6-28 %
  faster); the trace shows all three operators of filter -> join -> filter
  running at once.
- **Block management.** Fixed boundaries raise the prefix-cache hit rate from
  12-34 % to 51-65 % and cut computed prompt tokens by up to 19 %, but carry
  dead rows. Keep blocks when most rows survive the filter (75 % pass: fixed
  28.1 s against 36.5 s for re-forming); at low selectivity the policies tie.
  After a join, re-forming is nearly free because re-formed pair blocks keep
  the contract as a shared prefix.
- **Recovery.** Forcing truncation on a block map produced 300 reply problems,
  all recovered; the text contract needed 21 extra calls where guided JSON
  needed 102. Guided JSON costs 13-25 % latency on the join.
- **Memory.** Blocks hold 4-10x the peak KV cache of per-row execution; the
  highest peak was 52 % of the L4's pool, so memory never limited admission.
- **Accuracy** is reported only relative to per row: join recall falls from
  0.99 per pair to 0.80 at j = 17, and agreement with per row falls as blocks
  grow.

## Latency cost model

`experiments/latency_model.py` fits a two-term model on the counters of all 617
runs: query latency = uncached prompt tokens / **4,230 tokens/s** + **78.3 ms**
per output token on the critical path. It predicts held-out experiment groups
with R^2 = 0.77 (14 % median error) and carries over between workloads
(R^2 = 0.79 trained on MEDEC and tested on ContractNLI, and vice versa). From
the smallest and largest block of a sweep it predicts the whole latency curve
and picks the measured best block size in 4 of 7 sweeps and the neighbouring
size in the other 3. Its closed form puts MEDEC operators at k* <= 2 and the
join at 3.5-7.5, where the measured optima are, while the token-cost models
recommend 75 notes per filter call and 24 contracts per join call.

The report also repeats every setting on an L40S (48 GB): queries take a median
3.3x longer on the L4, 172 of 201 block-versus-per-row verdicts are the same on
both GPUs, and both model constants change by 3.5x while their product (331
tokens) does not, so k* is the same on both GPUs.

## Using block operators

A query runs on the block pipeline when it carries a `block` object.

```python
import requests

payload = {
    "data_path": "/data/cnli/contracts_n24",
    "block": {
        "mode": "pipelined",       # or "materialized"
        "policy": "fixed",         # fixed | always | threshold
        "theta": 0.5,              # threshold: keep while live/size >= theta
        "linger_ms": 50,           # flush a partial block after 50 ms (None = never)
        "ordering": "none",        # none | survival | survival_proposal | random
        "output_mode": "guided",   # guided (xgrammar JSON) | text
    },
    "ops": [
        {"op": "sem_filter", "args": {"prompt": "Does the agreement allow ...?", "block_size": 1}},
        {"op": "join", "args": {"instruction": "The contract entails the hypothesis.",
                                "right_table": "/data/cnli/hypotheses",
                                "block_size": 8, "join_shape": "1xj"}},
        {"op": "sem_filter", "args": {"prompt": "The hypothesis grants a permission.", "block_size": 8}},
    ],
}
resp = requests.post("http://localhost:8000/v1/semantic/query", json=payload).json()
resp["outputs"]   # surviving rows with every operator's answer
resp["trace"]     # every LLM call, flush and keep/re-form decision
```

Per-operator arguments: `block_size` (rows per block; `j` for a join),
`answer_tokens_per_row` (map), `join_shape` and `k` (join), `top_k` (join
fanout), and `policy` / `theta` / `linger_ms` overrides.

## Repository map

```
vllm/kalypso/block/          the block operator package (about 2,000 lines)
  core.py                    Row, Block, Trace
  config.py                  OpSpec, BlockConfig
  prompts.py                 row-first prompts, JSON schemas for guided decoding
  validate.py                reply parsing and validation
  operators.py               block filter / map / join, recovery, KV admission
  former.py                  batch.size / linger.ms / token-cap block former
  engine.py                  streaming pipeline and block-management policies
  ordering.py                BM25 survival-aware ordering
  sizing.py                  filter bound and Trummer's join cost model
  kalypso_adapter.py, llm.py Kalypso query -> block plan; calls to vLLM
vllm/kalypso/controller/plan.py, interface.py, query.py, context/context.py,
sem_ops/joins.py, vllm/entrypoints/openai/api_server.py   routing (small changes)
tests/block/                 55 CPU unit tests with a fault-injecting fake model
experiments/
  prepare_data.py            builds the inputs in data_built/ (seed 0)
  workloads.py               operator plans, prompts and the experiment matrix
  modal_app.py, cell.py      vLLM + Kalypso server on a Modal L4; one measured run
  run.py                     shards runs over parallel GPU containers (--resume)
  analyze.py, figures.py, tables.py, cost_model.py, build_report.py
  latency_model.py           latency cost model fitted on the traces; best block size
  compare_hw.py              L4 against L40S on the same settings
  results_l4/<group>/runs.jsonl.gz   every L4 run with its full trace
  results_l4/summary.json    one row per setting (medians)
  results/                   the same runs on an L40S (for the comparison only)
report_l4/                   final_report.tex, sections/, figures/, tables/, PDF
```

## Reproducing

```bash
python3 -m venv .venv
.venv/bin/pip install modal pandas matplotlib numpy scipy requests aiohttp pytest gdown transformers

# Inputs: MEDEC and ContractNLI (Kalypso's Google Drive folder) + the labelled
# ContractNLI release, into medec/ (git-ignored; the MEDEC rows in
# experiments/data_built/medec are git-ignored too and rebuilt here)
.venv/bin/gdown --folder https://drive.google.com/drive/folders/1N2UvdBGyHPgq5FjdA_FDtCegItCdC8pd -O medec
(cd medec && unzip medec.zip && unzip contract-nli.zip)
mkdir -p medec/cnli-official && curl -L https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip \
  -o medec/cnli-official/cnli.zip && (cd medec/cnli-official && unzip cnli.zip)
.venv/bin/python experiments/prepare_data.py

# Unit tests (CPU only)
.venv/bin/python -m pytest tests/block -q -p no:cacheprovider --confcutdir=tests/block --rootdir=tests/block -c /dev/null

# GPU runs on a Modal L4 (after `.venv/bin/modal token new`), at most 10 GPUs at once
.venv/bin/python experiments/run.py --smoke
.venv/bin/python experiments/run.py --wave core core2 isolated selectivity selectivity2 fanout \
  linger linger2 ordering ordering2 recovery --repeats 2 --core-repeats 3 --resume

# Analysis, figures, tables, cost models, report
.venv/bin/python experiments/analyze.py
.venv/bin/python experiments/figures.py
.venv/bin/python experiments/tables.py
.venv/bin/python experiments/cost_model.py
.venv/bin/python experiments/latency_model.py
.venv/bin/python experiments/compare_hw.py
.venv/bin/python experiments/build_report.py
```

Every script defaults to the L4 (`KALYPSO_GPU=L4`, results in
`experiments/results_l4`, report in `report_l4`); set `KALYPSO_GPU`,
`KALYPSO_RESULTS` and `KALYPSO_REPORT` to run on another GPU without touching
these. A full run is 617 queries in 53 containers, about 30 minutes of wall
clock with 10 GPUs and 3.6 GPU-hours of query time. Server settings for every
run: `vllm serve Qwen/Qwen3-4B --enable-prefix-caching
--enable-prompt-tokens-details --no-async-scheduling --api-server-count 1
--max-model-len 32768 --gpu-memory-utilization 0.85 --scheduling-policy priority
--dtype bfloat16 --structured-outputs-config '{"backend": "xgrammar"}'` on vLLM
0.29.0, with this branch's Kalypso layered on by `docker/kalypso/prepare.py`.

## Notes

- Why an L4: it is the smallest Modal GPU that fits the study. Qwen3-4B's
  weights take 8 GB and the 24 x 17 join needs a 32K context; a 16 GB T4 would
  leave too little KV cache for it.
- Accuracy is not the goal of this project. On MEDEC's error-detection
  predicate Qwen3-4B has no skill (per row it answers TRUE for every note), so
  the MEDEC pipeline experiments use filters with exact labels (patient age,
  sex) to keep the work done by every configuration comparable; the groups
  `core2`, `selectivity2`, `linger2` and `ordering2` hold those runs.
- The workloads are small (64 notes, 24 contracts) and the inputs are
  available at once, so `linger.ms` and memory admission were exercised but
  never decisive.

## Team

Shivansh Chhawri, Yash Pathak, Romasha Guin, Justin Ly, Shri Venkatakrishnan Vasudevan.
Advisor: Prof. Marco Serafini.
