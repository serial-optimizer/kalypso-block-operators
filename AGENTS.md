# Implementation instructions

These instructions apply to all agents working in this repository, including Luna implementation agents.

## Code and change quality

- Develop in small, focused increments that are easy to understand and review. Each approved increment should form a coherent commit.
- Keep code clean and follow the repository's conventions and established best practices.
- Add functions and helpers alongside their first real caller. Avoid commits that introduce unused runtime functions ahead of the feature path that will use them; keep implementation history in the order a reader can follow it.
- Add comments wherever they help explain intent, assumptions, invariants, or non-obvious behavior. Comments may be as detailed as necessary.
- Run focused checks appropriate to each increment and report their results and any limitations.
- Keep implementation plans and design discussions in `plans/`; consult the relevant approved design before implementing.

## Mandatory review before committing

- The user wants to review every change. After completing one reviewable increment, stop and report the changed files, behavior, validation results, and any open questions.
- Do not continue to the next increment while the current increment awaits review.
- Make requested revisions, then stop again for review.
- Do not stage or commit implementation changes until the user explicitly approves committing that increment. Approval of a plan or authorization to implement is not approval to commit.
- When a commit is approved, write a detailed commit message explaining the problem, the resulting behavior, relevant design decisions, and validation.
- Preserve unrelated user changes and never include them in a commit without authorization.

## Agent workflow

- The user prefers Luna for block-filter implementation and code-related discussion to reduce usage. Keep routine implementation work and follow-up discussion with the Luna agent; consult the primary agent when requested or when a design issue needs escalation.
- Start with one small implementation increment, not the entire block-filter feature in one change. Follow `plans/BLOCK_FILTER_DESIGN.md` and its implementation sequence.
- Agents must honor the same review pauses regardless of who delegates the work. A handoff is not permission to commit or to proceed past a review boundary.

## Vast.ai benchmark workflow notes

- Search verified, rentable offers with a current-vLLM-compatible `compute_cap`, then sort by `dph_total` and inspect VRAM, host disk, and reliability before renting. Use the smallest disk that fits the source tree, build dependencies, model cache, and results.
- The Vast.ai CLI has no `show offer` subcommand; inspect offer details in the JSON returned by `vastai search offers --raw`.
- To check Vast.ai spending credit, read the human-readable `Credit` column or the raw `credit` field from `vastai show user --raw`; the raw `balance` field can be zero even when spendable credit is available.
- If adding `--storage N` to `vastai search offers` unexpectedly returns no offers while the same query without that option returns offers, retry without `--storage`, compare each offer's `disk_space`, and choose a host with enough space before setting the instance `--disk` size.
- If `vastai copy` reports `Invalid dst_full_path`, create the destination directory on the running instance over SSH (`mkdir -p <destination>`) and retry the copy.
- When preparing an instance from an uploaded source archive, extract it before deleting the archive; keep cleanup after successful extraction so the source cannot be removed prematurely.
- If legacy `vastai copy LOCAL INSTANCE_ID:/path` fails with `Unknown module 'INSTANCE_ID'`, use the container path form `vastai copy LOCAL C.INSTANCE_ID:/path` (the instance ID is accepted as the container identifier by the current CLI).
- After any credential or dataset copy, verify the exact local source exists before transfer and verify the remote destination exists before deleting the local temporary copy or using it; a failed/incorrectly sourced copy must not be treated as complete.
- If `vastai copy` reports a successful transfer but the file is absent from the instance's SSH-visible path, use `scp -P SSH_PORT` to the host and port from `vastai ssh-url`, then verify the file with a remote `test -s` before using it.
- If `vastai copy` fails with `Permission denied (publickey)` or an rsync greeting error despite accepting the specified identity, upload through the working direct SSH endpoint with `scp -P SSH_PORT -i SSH_KEY`, then verify the remote file with `test -s`.
- If SSH returns `Connection refused` after Vast reports `running`, re-read `vastai ssh-url INSTANCE_ID` and the instance state. While `actual_status` is `loading` or `created`, wait 30 seconds between checks and allow up to 5 minutes for SSH to come up; these provisioning states are not terminal. Once `actual_status` is `running`, refresh the SSH endpoint and retry. If the instance enters a terminal/offline state or SSH remains unavailable after 5 minutes, destroy it and try another verified offer if the benchmark instructions permit. One RTX PRO 4000 host in the 2026-11-02 MEDEC run took about 155 seconds before SSH worked; a Q RTX 5000 host stayed in `loading` without SSH for 5 minutes; an RTX 4060 Ti host reached `running` after 5 minutes but both its proxy and refreshed direct SSH endpoint refused connections.
- If a newly assigned Vast host fails SSH with `Host key verification failed`, remove only the stale `known_hosts` entry for the reported host/port (`ssh-keygen -R '[HOST]:PORT'`) and reconnect with `StrictHostKeyChecking=accept-new` to record the new host key.
- If the editable install fails with `AssertionError: CUDA_HOME is not set`, check the environment variable spelling against `vllm/envs.py`; this checkout expects `VLLM_USE_PRECOMPILED` (with `...COMPILED`, not `...COMPUTED`) to skip the local `nvcc` probe for precompiled artifacts.
- On a Vast PyTorch CUDA image that already supplies the matching CUDA-enabled Torch, install build and common requirements into that environment with `uv pip install --system ...`; resolving `torch==...` inside an isolated venv can download a second multi-gigabyte Torch/NVIDIA stack. If using a venv, invoke the available uv executable explicitly with `uv pip install --python .venv/bin/python ...` rather than assuming `.venv/bin/uv` exists.
- When starting a remote server in the background, create its log directory in a completed foreground command before using shell `&`; an `&& ... & echo ...` list can background the directory creation and race the PID/log-file write. Then verify the process and `/v1/models` readiness separately.
- For the tuple MEDEC `filter_map_map` benchmark, `SemMap` may retry a length-limited result with 8192 output tokens. If vLLM rejects it because `prompt_tokens + 8192` exceeds `max_model_len`, restart with a context window of at least 16K (subject to GPU KV capacity) and verify `/v1/models` before retrying. The tuple response adapter may then report a secondary `KeyError: 'id'`; diagnose the original context-limit `ValueError` in the server log. Preserve the failed attempt and response/log details.
- If a full block MEDEC query returns HTTP 502 because a map block ends with `finish_reason="length"`, retain the failed attempt. Reduce `max_rows` or increase the whole-block output cap based on the experiment being measured; do not treat the failed query as a latency result. After the API returns, verify vLLM has no running/waiting requests before reusing it: sibling engine calls from the failed query may take time to drain, and cache/latency state should be reset before a retry.
- In the 2026-11-02 Llama 3.2 1B full `filter_map_map` run on RTX 2070 Super, `max_rows=4` failed at block `b3` with both 2048 and 4096 whole-block output caps (662.7s/9344 generated tokens and 1259.9s/17513 generated tokens, respectively). Increasing the cap did not resolve this workload's repeated long map output; try fewer rows per block and record the changed batching setting. The same host showed EngineCore CPU saturation with low GPU utilization during constrained decoding.
- If the editable install from an extracted source archive fails because `setuptools-scm` cannot detect a version, the archive omitted Git metadata; include `.git` in the source transfer so precompiled-wheel selection can find the source's upstream base commit.
- If Git reports `detected dubious ownership` for the extracted source on the instance, mark that trusted workspace as safe for the instance user (`git config --global --add safe.directory /workspace/kalypso`) before invoking setup.py.
- If vLLM startup exits with Triton's `Failed to find C compiler`, install the host compiler toolchain in the container (`apt-get update && apt-get install -y build-essential`) before starting the server again.
- If a CUDA runtime image has no `nvcc` and the default FlashInfer backend exits with `Could not find nvcc`, retry on supported pre-Ampere GPUs with `--attention-backend TRITON_ATTN`; use a CUDA devel image if the workload requires FlashInfer.
- If `ss` is unavailable in the base image during process/network diagnosis, use `ps` and `/proc` inspection or install `iproute2` if `ss` is needed.
- If `unzip` is absent from the base image while inspecting a wheel/archive, use Python's `zipfile` module or install `unzip`; do not treat the missing inspection utility as a package-build failure.
- Do not inspect a precompiled wheel while `uv pip install` is still running; a partially downloaded wheel can raise `BadZipFile`. Wait for the install process to finish before validating the archive.
- If the semantic benchmark endpoint returns an HTTP error, print a bounded `response.text` before raising; the response detail distinguishes block-output validation failures from execution failures when server logs only show the HTTP status.
- If a multirow block run returns `Invalid block output ... duplicate decision for row ...`, the model emitted repeated row IDs despite constrained decoding. For a complete block-protocol run without retries, rerun with `max_rows=1`; singleton decisions cannot contain duplicate IDs, but this does not measure multirow batching. Preserve the failed attempt and report the batching limitation rather than silently dropping a bad block.
- When benchmarking Qwen3 through the legacy per-row `SemFilter`, its default thinking mode can consume the operator's 8-token output limit before returning `TRUE`/`FALSE`; check vLLM `finish_reason` counts and do not treat truncated outputs as valid classifications. Disable thinking with `chat_template_kwargs={"enable_thinking": false}` when the request path supports it, or append Qwen3's `/no_think` control to the task prompt when it does not.
- Before committing captured vLLM logs, strip ANSI terminal escapes and trailing whitespace; progress bars and colored output can otherwise fail `git diff --check`.
- On GPUs with compute capability below 8.0, vLLM may log that FlashAttention 2 is unsupported; proceed if it selects another available attention backend (for example FlashInfer or Triton), and check that the server remains running.
- Register an SSH public key before creating an SSH instance. Poll instance state with a timeout and stop on terminal states (`exited`, `unknown`, or `offline`) instead of waiting indefinitely.
- Keep gated-model credentials out of CLI arguments, repository files, and logs. Transfer the Hugging Face token through a private temporary directory, install it at `~/.cache/huggingface/token` on the instance with mode `600`, and remove both transfer copies after use.
- Copy benchmark artifacts and server logs back to the checkout before destroying the instance. Destroy rented instances after success or failure to stop storage and GPU charges.
