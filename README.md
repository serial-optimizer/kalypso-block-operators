
<p align="center">
  <img src="icon.png" alt="Kalypso logo" width="300">
</p>
<h1>Kalypso: Relational LLM Serving</h1>



This repository is built on top of vLLM `v0.13.0rc4` with an added semantic
query processor under [`vllm/kalypso`](./vllm/kalypso).

[Kalypso](https://en.wikipedia.org/wiki/Calypso_(mythology)) is a relational LLM serving system that executes semantic query plans
as memory-aware pipelines, reusing KV-cache state across operators to reduce
recomputation and improve query completion time.

**Block operators** (semantic filter, map and join over a block of rows in
one LLM call): see [BLOCK_OPERATORS.md](./BLOCK_OPERATORS.md).

| | |
|---|---|
| Report (milestone 3) | [`report/milestone3_report.pdf`](./report/milestone3_report.pdf) ([LaTeX source](./report/milestone3_report.tex)) |
| Design and usage | [`BLOCK_OPERATORS.md`](./BLOCK_OPERATORS.md) |
| Code | `vllm/kalypso/sem_ops/` (block operators), `vllm/kalypso/controller/` (blocks in the scheduler, strategy, `block_size: "auto"`) |
| Tests | [`tests/kalypso/`](./tests/kalypso/) (stub model, no GPU) |
| Experiments and results | [`experiments/`](./experiments/) |

## Installation

Clone the repository and install vLLM from source, Kalypso is built on top of vLLM as a Semantic Query Processing component:

```bash

pip install -U pip setuptools wheel ninja cmake packaging
pip install -r requirements/build.txt
pip install -r requirements/common.txt

pip install -e . --no-build-isolation
```

## Run vLLM

Start the vLLM OpenAI-compatible API server with Llama 3.3 70B:
```bash

VLLM_ENABLE_V1_MULTIPROCESSING=0 vllm serve \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --port 8003
```


## Deploy ICP and Cascade Service

Some benchmark pipelines use ICP/indexed retrieval. Start the ICP service before
running those clients.

#### ICP Service

For BioDEX, use the default FAISS backend:

```bash

python vllm/kalypso/icp/vector_service.py
```

For FEVER, use the ColBERT backend. Before starting the service, build a
ColBERT index over the Wikipedia data. Then start the ICP service with the
ColBERT backend:

```bash

python vllm/kalypso/icp/vector_service.py --backend colbert
```

#### Cascade Model

Cascade/proxy filtering should use a separate vLLM proxy service. 
For example, run a Llama 8B server and configure benchmark clients with a separate `cascade_api_base` and `cascade_model` explicitly if you use cascade operators.

```bash

VLLM_ENABLE_V1_MULTIPROCESSING=0 vllm serve \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --port 8004
```

## Benchmark

The example clients live in the benchmark directory[`vllm/kalypso/benchmark`](./vllm/kalypso/benchmark).

### MEDEC block-filter benchmark on Vast.ai

This runs only the MEDEC medical-error filter with block execution. It uses
`meta-llama/Llama-3.2-1B-Instruct`, writes the complete response and a labeled
accuracy summary under `benchmark-results/`, and downloads that result and the
server log to the local checkout. The local `~/secure/huggingface/token` file
is copied to the instance over SSH and is never placed in the repository or a
command argument.

Install and authenticate the [Vast.ai CLI](https://docs.vast.ai/cli/hello-world),
then register the SSH key you want to use if it is not already registered:

```bash
vastai show user
vastai create ssh-key ~/.ssh/epistemic-style-transfer-vast.pub
```

Search verified, rentable GPUs by hourly price. `compute_cap>=700` filters out
older GPUs unsupported by current vLLM; at least 8 GiB of VRAM is sufficient
for the 1B model:

```bash
vastai search offers \
  'gpu_ram>=8 num_gpus=1 reliability>0.98 verified=true rentable=true compute_cap>=700' \
  --on-demand --order dph_total --limit 10 --raw
```

Choose the cheapest compatible offer with enough `disk_space` (50 GiB is a
reasonable starting point). Create the instance using the PyTorch CUDA image
and direct SSH access:

```bash
vastai create instance OFFER_ID \
  --image pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime \
  --disk 50 --ssh --direct --label kalypso-medec-block-filter
```

Wait for `vastai show instance INSTANCE_ID` to report `running`, connect once
to create the transfer directories, then prepare a source archive without
local environments or build caches and copy it to the instance. Keep Git
metadata in the archive because the editable build uses it to select a
matching precompiled wheel. Use the `C.INSTANCE_ID:` form with this CLI:

```bash
ssh -i ~/.ssh/epistemic-style-transfer-vast -p SSH_PORT \
  -o StrictHostKeyChecking=accept-new root@SSH_HOST \
  'mkdir -p /workspace /workspace/hf-auth /workspace/medec'
tar --exclude=.venv --exclude=.deps --exclude=.pytest_cache \
  -czf /tmp/kalypso-vast.tar.gz -C "$PWD" .
mkdir -p /tmp/kalypso-vast-upload
mv /tmp/kalypso-vast.tar.gz /tmp/kalypso-vast-upload/
vastai copy local:/tmp/kalypso-vast-upload/ C.INSTANCE_ID:/workspace/ \
  --identity ~/.ssh/epistemic-style-transfer-vast
```

On the instance, extract the source and install the dependencies from the
README and the precomputed build command from `PRECOMPUTE.md`:

```bash
mkdir -p /workspace/kalypso
tar -xzf /workspace/kalypso-vast.tar.gz -C /workspace/kalypso
cd /workspace/kalypso
git config --global --add safe.directory /workspace/kalypso
python -m venv .venv
source .venv/bin/activate
apt-get update && apt-get install -y build-essential
python -m pip install --upgrade pip setuptools wheel ninja cmake packaging uv
uv pip install -r requirements/build.txt
uv pip install -r requirements/common.txt
VLLM_USE_PRECOMPILED=1 uv pip install --editable . --no-build-isolation
```

Transfer the gated-model token using a private temporary directory. Run these
commands locally, substituting the instance ID; then use SSH to move the token
into Hugging Face's standard cache location and remove the transfer copy:

```bash
install -d -m 700 /tmp/kalypso-hf-auth
install -m 600 ~/secure/huggingface/token /tmp/kalypso-hf-auth/token
vastai copy local:/tmp/kalypso-hf-auth/ C.INSTANCE_ID:/workspace/hf-auth/ \
  --identity ~/.ssh/epistemic-style-transfer-vast
rm -rf /tmp/kalypso-hf-auth
ssh -i ~/.ssh/epistemic-style-transfer-vast -p SSH_PORT \
  -o StrictHostKeyChecking=accept-new root@SSH_HOST \
  'mkdir -p ~/.cache/huggingface && install -m 600 /workspace/hf-auth/token ~/.cache/huggingface/token && rm -rf /workspace/hf-auth'
```

Start vLLM on the instance. Keep the server log so it can be downloaded with
the benchmark output:

```bash
cd /workspace/kalypso
source .venv/bin/activate
mkdir -p logs benchmark-results
VLLM_ENABLE_V1_MULTIPROCESSING=0 nohup vllm serve \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.8 \
  --enable-prefix-caching \
  --max-model-len 4096 \
  --attention-backend TRITON_ATTN \
  --port 8003 > logs/vllm-server.log 2>&1 &
for attempt in $(seq 1 120); do
  if curl -fsS http://localhost:8003/v1/models >/dev/null; then break; fi
  sleep 5
done
curl -fsS http://localhost:8003/v1/models >/dev/null
```

Run the filter-only client (all 10 records in the checked-in MEDEC sample are
used by default):

```bash
cd /workspace/kalypso
source .venv/bin/activate
python vllm/kalypso/benchmark/client_medec_block_filter.py
```

For the full 1,000-row MEDEC CSV, extract it from `medec.zip`, upload it to the
instance, and pass its path explicitly:

```bash
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile

with ZipFile(Path.home() / "Downloads/medec.zip") as archive:
    member = "medec/MEDEC-TrainingSet-1000.csv"
    Path("/tmp/MEDEC-TrainingSet-1000.csv").write_bytes(archive.read(member))
PY
scp -P SSH_PORT -i ~/.ssh/epistemic-style-transfer-vast \
  /tmp/MEDEC-TrainingSet-1000.csv root@SSH_HOST:/workspace/medec/
```

The full CSV can be run through block execution with:

```bash
python vllm/kalypso/benchmark/client_medec_block_filter.py \
  --data-path /workspace/medec/MEDEC-TrainingSet-1000.csv \
  --results-dir benchmark-results/full-run \
  --max-rows 1
```

In the recorded Llama 3.2 1B run, `max_rows=4` failed strict validation at
block `b235` because the model repeated a row ID in its decisions. The
singleton run completed all rows, but it does not measure multirow batching.
See [`benchmark-results/full-run-singleton`](./benchmark-results/full-run-singleton)
for the full response, server log, and failed multirow attempt details.

Copy the result artifact and server log back before destroying the instance:

```bash
vastai copy C.INSTANCE_ID:/workspace/kalypso/benchmark-results/ local:./benchmark-results/ \
  --identity ~/.ssh/epistemic-style-transfer-vast
vastai copy C.INSTANCE_ID:/workspace/kalypso/logs/ local:./benchmark-results/logs/ \
  --identity ~/.ssh/epistemic-style-transfer-vast
vastai destroy instance INSTANCE_ID
```

Destroy the instance even after a failed run; storage and GPU charges accrue
while it remains rented. The client accepts `--endpoint`, `--data-path`,
`--results-dir`, and block-size/concurrency options for other setups.

### MEDEC `filter_map_map` block comparison

The original `client_medec_filter_map_map.py` workload can run either the
existing tuple path or the block filter → sentence-ID map → correction map
path. It reads the same three operation prompts and the same CSV in both modes.
Set `MEDEC_WORKLOAD` to `map`, `map_map`, `filter_map`, `map_filter`, or
`filter_map_map` to select an isolated map or chain; the default remains
`filter_map_map`. Run the same workload and data file in tuple and block modes
for a comparable request. Saved summaries report completion counts for each map
stage, so partial mapping is visible separately from filter accuracy.
Use the same vLLM server settings for both runs, including a 32K context and
`--max-num-seqs 4`; the tuple `SemMap` length retry can request 8,192 output
tokens, and this comparison reserves 16,384 output tokens per block. A 32K
context leaves room for the block prompt plus its full output allowance. Block
stages use concurrency four by default. The client saves the full
request/response and a summary when `MEDEC_RESULTS_DIR` is set.
`MEDEC_BLOCK_MAX_OUTPUT_TOKENS` is the cap for the entire block response,
including row IDs, delimiters, and all mapped values; it is not multiplied by
the number of rows in the block.

For example, start the server with:

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 vllm serve \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.8 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --max-num-seqs 4 \
  --attention-backend TRITON_ATTN \
  --port 8003
```

Run the tuple baseline:

```bash
MEDEC_CSV=/workspace/medec/MEDEC-TrainingSet-1000.csv \
MEDEC_RESULTS_DIR=benchmark-results/filter-map-map-tuple \
python vllm/kalypso/benchmark/client_medec_filter_map_map.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct --port 8003
```

Run the same logical workload through block operators:

```bash
MEDEC_BLOCK_EXECUTION=1 \
MEDEC_BLOCK_MAX_ROWS=4 \
MEDEC_BLOCK_CONCURRENCY=4 \
MEDEC_BLOCK_QUEUE_CAPACITY=4 \
MEDEC_BLOCK_MAX_OUTPUT_TOKENS=16384 \
MEDEC_CSV=/workspace/medec/MEDEC-TrainingSet-1000.csv \
MEDEC_RESULTS_DIR=benchmark-results/filter-map-map-block \
python vllm/kalypso/benchmark/client_medec_filter_map_map.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct --port 8003
```

Compare client/server latency, input and output rows, filter accuracy and
confusion matrix, map completion cardinality, block request/token counters,
and rows per second from the two JSON artifacts. The API call's wall time
includes the whole three-stage query. A map row is valid when each stage adds
one `SemMap` result for it; accuracy and complete-map row counts are reported
separately so dropped or failed rows are visible.

Block map prompts list each active row's source messages and prior map results
as labeled text fields; they do not use JSON or replay the accumulated
operation transcript. Results are materialized in row-local `map_results` and
the query result ledger. For example, the correction map needs the materialized
sentence-ID result, so the executor includes it as a labeled field in the model
prompt; the model cannot read executor memory directly. The adapter retains
the row-local transcript in final `input_context`. The output grammar validates
row IDs and single-line values, not whether a value is a sentence ID or
corrected sentence.

A two-map prompt has this shape:

```text
Mapping instruction: Correct the sentence identified in the prior result.

ROWS IN INPUT ORDER:
ROW r0
SOURCE:
[user]
Clinical note with numbered sentences ...
PRIOR MAP RESULTS:
Instruction: Identify the sentence ID with the medical error.
Value: 3

Return one line per row in the same order as `row-id: mapped value`.
r0: The corrected sentence goes here.
```

For detailed information on the experiment setup, please refer to the paper.

### Contract NLI block join

`client_contract_nli_block_join.py` runs the same Contract NLI workload with
either tuple or block execution. Set `CONTRACT_NLI_WORKLOAD` to `join`,
`filter_join_map`, or `filter_join_filter`; the latter is the overlap workload
for the filter → join → filter pipeline. `CONTRACT_NLI_EXECUTION` accepts
`block` or `tuple` and defaults to `block`. The client saves successful and
failed request artifacts under
`benchmark-results/contract-nli-block-join/` by default; override this with
`CONTRACT_NLI_RESULTS_DIR`.

The bundled sample has a contract whose rendered prompt is about 5,136 tokens.
Serve with at least an 8,192-token context, then reserve 1,024 output tokens and
allow up to 7,168 prompt tokens for filters. These limits fit within the model
context (`7,168 + 1,024 = 8,192`). On a runtime image without `nvcc`, select
Triton attention:

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 vllm serve \
  meta-llama/Llama-3.2-1B-Instruct \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.8 \
  --enable-prefix-caching --max-model-len 8192 \
  --attention-backend TRITON_ATTN --port 8003
```

With the semantic API and both relation directories available on the server,
run the client:

```bash
CONTRACT_NLI_WORKLOAD=filter_join_filter \
CONTRACT_NLI_EXECUTION=block \
CONTRACT_NLI_JOIN_MAX_PROMPT_TOKENS=7168 \
CONTRACT_NLI_JOIN_MAX_LEFT_ROWS=2 \
CONTRACT_NLI_JOIN_MAX_RIGHT_ROWS=4 \
CONTRACT_NLI_JOIN_MAX_PAIRS=8 \
CONTRACT_NLI_JOIN_MAX_OUTPUT_ROWS=4 \
CONTRACT_NLI_JOIN_CONCURRENCY=2 \
CONTRACT_NLI_JOIN_TILE_QUEUE_CAPACITY=2 \
CONTRACT_NLI_FILTER_MAX_PROMPT_TOKENS=7168 \
CONTRACT_NLI_FILTER_MAX_OUTPUT_TOKENS=1024 \
CONTRACT_NLI_CONTRACT_DIR=/workspace/contract-nli/contracts \
CONTRACT_NLI_HYPOTHESIS_DIR=/workspace/contract-nli/hypotheses \
python vllm/kalypso/benchmark/client_contract_nli_block_join.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct --port 8003
```

Use the same workload, input directories, model, server limits, and cache
conditions for tuple/block comparisons. `CONTRACT_NLI_JOIN_*` controls join
tiles, `CONTRACT_NLI_FILTER_*` controls block filters, and
`CONTRACT_NLI_MAP_*` controls block maps. Relation paths are read by the server.
Block join results include a stable pair `row_id`, explicit left/right lineage,
the original left `idx`, and `right_input_context`; the canonical pair is also
available in `input_context`. `block_stats.join_tile_events` records tile
dimensions, candidate counts, matches, and completion state. These artifacts
report structural/cardinality and timing data; semantic quality still requires
labelled evaluation.

Full benchmark datasets are available as zip files on
[Google Drive](https://drive.google.com/drive/u/0/folders/1N2UvdBGyHPgq5FjdA_FDtCegItCdC8pd).


## Citation

If you use Kalypso, please cite our [paper](https://arxiv.org/abs/2607.23815):

```bibtex
@misc{son2026kalypsorelationalllmserving,
      title={Kalypso: Relational LLM Serving}, 
      author={Hojae Son and Md Ashraful Islam and Huy Gia Cao and Hui Guan and Marco Serafini},
      year={2026},
      eprint={2607.23815},
      archivePrefix={arXiv},
      primaryClass={cs.DB},
      url={https://arxiv.org/abs/2607.23815}, 
}
```


## Contact Us

- Hojae Son <hojaeson@umass.edu>
- Md Ashraful Islam <mdashrafulis@umass.edu>
- Huy Gia Cao <hcao@umass.edu>
- Hui Guan <huiguan@cs.umass.edu>
- Marco Serafini <marco@cs.umass.edu>
