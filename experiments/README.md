# Experiments

The measurements behind [`report/milestone3_report.pdf`](../report/milestone3_report.pdf),
and the later accuracy, peak-memory and keep vs re-form results.
Each folder holds its script(s) and the results it produced under
`results/<date>_<time>/`. The block operators themselves are described in
[`BLOCK_OPERATORS.md`](../BLOCK_OPERATORS.md).

| Folder | What it measures | Report |
|---|---|---|
| [`engine_profile/`](engine_profile/) | Prefill time against prompt length, prefill under concurrency, decode step time against batch size and context; `fit_cost.py` fits the cost model (`results/cost_model.json`) | Sec. 4.1-4.2 |
| [`sweep_m3/`](sweep_m3/) | **Main in-engine sweep**: filter, map and join alone and in pipelines through Kalypso, per row and in blocks, 3 repeats (`results/2026-11-03_full/summary.md`). Auto mode on the same workloads: `results/2026-11-03_auto/`. Keep vs re-form after the join, with peak KV: `results/2026-12-01_reform/`; peak KV of each operator per row and in blocks: `results/2026-12-01_memory/` (each with a `summary.md`) | Sec. 3, 7 (M3 sweep and auto) |
| [`accuracy/`](accuracy/) | Accuracy against labels (MEDEC error flag and erroneous sentence; ContractNLI official entailment labels), per row vs blocks. Scores a sweep's saved replies: `sweep_m3/results/2026-11-03_full/accuracy_m3.md` | - |
| [`prediction_check/`](prediction_check/) | Cost model against the measured latencies (`--cache-aware` for the cached-prefix prefill) | Sec. 4.6 |
| [`trummer/`](trummer/) | Trummer's block-join cost model (arXiv:2510.08489) on our join | Sec. 6 |
| [`smoke_m2/`](smoke_m2/) | One run per block setting on small inputs: does each run end to end, reuse the prefix cache and pipeline; two KV cache sizes | Sec. 1 (KV size) |
| [`batching/`](batching/) | Block vs per row sent straight to vLLM, without Kalypso's scheduler (11-01); inputs to the prediction check's outside-engine rows | - |
| [`rq1_block_filter/`](rq1_block_filter/) | Labelled restaurant-review generator used for the reviews workload | - |
| [`common/`](common/) | Reading vLLM's `/metrics` | - |

## Setup used for every result

- Apple M2 Max (32 GB), vLLM 0.29.0 with the vllm-metal plugin and Kalypso
  ported to 0.29 (`docker/kalypso/prepare.py`). On a CUDA machine, install
  this repo as in the [README](../README.md) instead.
- Model `Qwen/Qwen3-4B`, thinking off (Kalypso sets it per request).
- Server, as used for the M3 sweep (KV cache 50,736 tokens):

  ```bash
  VLLM_SERVER_DEV_MODE=1 KALYPSO_MAX_MODEL_LEN=16384 vllm serve Qwen/Qwen3-4B \
    --port 8000 --gpu-memory-utilization 0.6 --max-model-len 16384 \
    --enable-prefix-caching --enable-prompt-tokens-details \
    --no-async-scheduling --api-server-count 1
  ```

  `VLLM_SERVER_DEV_MODE=1` enables `/reset_prefix_cache`, which every
  harness calls before each run. `--enable-prompt-tokens-details` makes vLLM
  report cached prompt tokens, which Kalypso's per-query stats record. The
  KV cache size changes results, so it is recorded with every run
  (`--kv-tokens`).
- Latency is the client's wall clock; token counts come from vLLM's
  per-reply usage; the prefill fit uses vLLM's `/metrics`.

## Data

The repo's `sample_data` has only 10 MEDEC notes and 10 ContractNLI
contracts. The full datasets are in the README's Google Drive folder;
download it into `medec/` at the repo root (git-ignored) and unzip there:

```bash
uvx gdown --folder https://drive.google.com/drive/folders/1N2UvdBGyHPgq5FjdA_FDtCegItCdC8pd -O medec
cd medec && unzip contract-nli.zip && unzip "old_data(medec,fever)/medec.zip"
```

The scripts expect `medec/medec/MEDEC-TrainingSet-1000.csv` and
`medec/contract-nli/hypotheses`. The Drive folder was reorganized in
December 2026: the MEDEC file behind every result here is
`old_data(medec,fever)/medec.zip`; `medec_new.zip` at the top level is a
different file that these results did not use.

## Reproducing the report's numbers

```bash
python experiments/engine_profile/profile_engine.py --model Qwen/Qwen3-4B --kv-tokens 50736
python experiments/engine_profile/fit_cost.py <prefill results dir> <decode results dir>

python experiments/sweep_m3/run_sweep.py --prepare          # builds medec/sweep_m3/
python experiments/sweep_m3/run_sweep.py --model Qwen/Qwen3-4B --repeats 3 --kv-tokens 50736
python experiments/sweep_m3/analyze.py experiments/sweep_m3/results/<run>
python experiments/accuracy/run_accuracy.py --score experiments/sweep_m3/results/2026-11-03_full --m3

# keep vs re-form after the join, and peak KV of each operator (2026-12-01)
python experiments/sweep_m3/run_sweep.py --model Qwen/Qwen3-4B --repeats 3 --kv-tokens 50736 \
    --only fjf_row,fjf_j10_fixed,fjf_j10_always,fjf_j10_cost,fjf_j17_fixed,fjf_j17_always,fjf_j17_cost
python experiments/sweep_m3/run_sweep.py --model Qwen/Qwen3-4B --repeats 3 --kv-tokens 50736 \
    --only medec_filter_strict,medec_filter_b8,medec_map_strict,medec_map_b8,join_pair,join_j10
python experiments/sweep_m3/analyze_reform_memory.py experiments/sweep_m3/results/<run>

python experiments/prediction_check/predict.py --cache-aware \
    --sweep experiments/sweep_m3/results/2026-11-03_full
python experiments/trummer/trummer_check.py
```

Each script's docstring lists its options. Raw replies in `sweep_m3` are
stored gzipped (`*.r<repeat>.json.gz`); `runs.jsonl` has one line per run.
Result files record the absolute data paths of the machine they ran on.
