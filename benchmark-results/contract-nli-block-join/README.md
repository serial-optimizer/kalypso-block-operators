# Contract NLI block join smoke run

Run on 2026-11-03 UTC using Vast instance `58892105` (verified RTX 3060, 12 GiB VRAM, billed at about `$0.0778/hour`) and `meta-llama/Llama-3.2-1B-Instruct`. The tested checkout was `7a5aae8c`.

## Block pipeline

Workload: `filter_join_filter` over the bundled sample (10 contracts and 10 hypotheses). The pipeline used block execution for both filters and the join. Join tiles were limited to 2 left rows × 4 right rows, 8 candidate pairs, and 4 output rows. Each filter used up to 4 rows. Server context was 8,192 tokens; prompt cap was 7,168 with 1,024 output tokens reserved for filters and 256 for join.

The run completed with HTTP 200 in **13.925 s client / 13.913 s server**. It evaluated 20 blocks across the operators, completed all 20 model calls, recorded 9 completed join tiles, and returned 2 rows after the final filter. The block stats record 91,536 prompt tokens and 263 generated tokens. Both final rows carry `SemJoin` lineage and stable pair row IDs (`j1_r5_j1r3`, `j1_r5_j1r6`). There were no block output validation failures.

The sample includes a long contract whose prompt rendered to 5,136 tokens. The first attempt used a 4,096-token context and failed during preflight, before inference, because the effective prompt budget was 3,072 after reserving 1,024 output tokens. That failed artifact is retained. The successful rerun used 8,192 context and a 7,168 prompt cap.

## Tuple-mode reference

The same workload and files completed in **14.055 s client / 14.019 s server**, returning 100 rows. Its response had no block stats and its row outputs contained no `SemJoin` lineage events. Since the tuple and block runs returned different cardinalities and lineage, this is only a smoke reference, **not a valid head-to-head latency or accuracy comparison**. The 0.13-second latency difference should not be interpreted as a block-join speedup or regression. The bundled sample has no labels for an accuracy score.

## Artifacts

- `contract-nli-filter_join_filter-block-20261103T000354Z.json`: successful block request and full response.
- `contract-nli-filter_join_filter-block-20261103T000208Z.json`: retained 4K prompt-sizing failure.
- `contract-nli-filter_join_filter-tuple-20261103T000432Z.json`: tuple-mode response.
- `vllm-server-initial-failure.log`: initial server failure due to missing C compiler.
- `vllm-server-retry.log`: retry after installing `build-essential`.
- `vllm-server-8k.log`: successful 8K server and request logs.
- `contract-nli-block*.log`, `contract-nli-tuple.log`: client request logs.
- `install.log`: dependency and precompiled vLLM install output.
- `models-8k.json`: successful `/v1/models` readiness check.
