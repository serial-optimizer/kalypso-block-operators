# Block semantic map: low-level implementation design

Status: approved; implementation in progress (2026-11-02).

Parent: [block operators high-level plan](BLOCK_OPERATORS_PLAN.md). Foundation: [block filter design and implementation record](BLOCK_FILTER_DESIGN.md).

## 1. Scope and acceptance boundary

Implement one-to-one semantic mapping: one nonempty block produces one LLM request and exactly one text value for every active input row. Preserve row identity, order, and cardinality. Make the mapped value available to later operators through row-local history.

Support isolated block maps and arbitrary linear chains of block filters and maps, including:

```text
source → block map → results
source → block filter → block map → block map → results
source → block map → block filter → results
```

The MEDEC filter → sentence-ID map → corrected-sentence map workload is the initial composition example. The second map must see its own row's first mapped value while retaining the original report.

Retain the current tuple path for plans with no block execution. Reject mixed tuple/block execution, joins, reducers, ranking, ICP/cascade operators, `blocking=True`, explicit pinning, and expansion options in block plans. Mixing *block filter and block map* is supported; mixing execution modes requires a later adapter design.

No automatic retries, truncation recovery, tuple fallback, cross-envelope coalescing, learned output sizing, explicit KV pin ownership, or core vLLM scheduler changes. Fit-based splitting remains supported. Source loading and final HTTP results remain materialized as today; bounded intermediate execution does not imply constant memory for the entire query.

## 2. Current implementation and necessary changes

The checked-in implementation provides the following foundation:

| Existing code | Reuse or change |
| --- | --- |
| `blocks/types.py` | Reuse immutable `BlockRow`, `BlockEnvelope`, `BlockBatch`, and `PreparedBlockCall`; add map-specific results alongside their first caller. |
| `blocks/config.py` | Reuse strict `BlockLimits`; add a separate `BlockMapConfig`. |
| `sem_ops/block_filter.py` | Currently owns `BlockRuntime` and `TokenCompletion` as well as filter behavior. Move shared contracts out when map first needs them. |
| `blocks/packing.py` | Packing is operationally reusable but its annotations/imports depend on `BlockFilter`; generalize to the supported unary operator contract. |
| `execution/block_execution.py` | `execute_filter_chain` directly consumes `result.decisions`, records filter-only history, and collects source IDs. Extend it to publish transformed batches and typed row events. |
| `controller/block_plan.py` | `BlockFilterPlan` and its compiler recognize only block filters. Generalize classification to block filter/map plans, including map-only opt-in. |
| `controller/plan.py` | Reuse effective model/tokenizer setup, preflight, source loading, and block-ID allocation through a general block-plan entry point. |
| `execution/vllm_executor.py` | Reuse `complete_tokens` and its per-request regex; no JSON-schema executor branch is needed for this protocol. |
| `sem_ops/map.py` | Leave tuple behavior intact. It appends a map task and assistant answer to the row's conversation and uses ratio-based budgeting with a length retry. Block map must define its own budget and failure policy. |

Do not assume the shared operator protocol proposed in the filter design already exists: current packing and execution still contain concrete filter dependencies. Refactor those dependencies with real map callers and regression tests, rather than introducing an unused generic framework first.

## 3. Public configuration

Retain the logical name `sem_map`; opt in with `execution: "block"`:

```json
{
  "data_path": "/path/to/MEDEC-TrainingSet-1000.csv",
  "blocking": false,
  "ops": [
    {
      "op": "sem_filter",
      "args": {
        "prompt": "Does the report contain a medical error?",
        "execution": "block",
        "block": {"max_rows": 4, "max_output_tokens": 256}
      }
    },
    {
      "op": "sem_map",
      "args": {
        "prompt": "Return the sentence ID containing the medical error.",
        "execution": "block",
        "block": {
          "max_rows": 4,
          "max_prompt_tokens": 4096,
          "max_output_tokens": 1024,
          "concurrency": 2,
          "queue_capacity": 2
        }
      }
    },
    {
      "op": "sem_map",
      "args": {
        "prompt": "Using the previously identified sentence ID, return the corrected sentence.",
        "execution": "block",
        "block": {"max_rows": 4, "max_output_tokens": 2048}
      }
    }
  ]
}
```

`BlockMapConfig` contains only `prompt`, `execution`, and `block`. Require a nonblank string instruction, the exact block mode, strict positive integer limits, and no unknown keys. Reject Boolean numeric values. Reject tuple options such as `max_tokens`, `expand`, `pin`, `unpin`, and `predicate` rather than accepting settings the block operator cannot honor. `negate` belongs only to filter configuration.

Proposed map defaults: `max_rows=4`, `max_prompt_tokens=4096`, `max_output_tokens=2048`, `concurrency=2`, `queue_capacity=2`. These conservative starting settings differ from filter's 32-row/1024-output-token defaults because arbitrary mapped text can be much larger than Boolean decisions. Supply a map-specific default factory without changing filter defaults. Defaults are benchmark starting points, not a guarantee of output fit.

`max_output_tokens` is the cap for the **whole response**, including row IDs, delimiters, quotes, escaping, and every mapped value. It is neither a per-row cap nor multiplied by `max_rows`. Users choose smaller blocks or a larger allowance for longer outputs. Retain the current supported output cap of 16384 and the served model's effective context limit. Reject impossible static settings before reading data or invoking the model.

## 4. Row semantics, identity, and history

Mapping is one-to-one even when two rows have equal input or output values. Stable source IDs (`r0`, `r1`, …) remain unchanged through maps, filters, and fit splits. Original `idx` values remain API metadata, not identity. Empty strings are valid mapped values and do not remove rows. A string containing JSON, a list, or a number is still one text value; expansion and typed result schemas are deferred.

Use `BlockRow.messages` as the downstream row-local conversation. A successful map appends exactly two messages to each active row:

1. A user task message describing this map instruction, using the same map-task wording as tuple `get_task_prompt(..., OpName.SEM_MAP)` where practical.
2. An assistant message containing only that row's decoded mapped text.

Preserve prior messages, including earlier map tasks and values, in the row-local conversation used by the final API adapter. Do not replace the original report with its mapped value. Keep a separate immutable source-message snapshot and compact map-result history for block prompts: each later map receives the source messages and prior map instruction/value pairs, not the accumulated prompt transcript. This preserves relevant inputs without replaying prompts and unrelated conversation history. Filter decisions remain in the result ledger and do not become assistant turns, preserving existing block-filter behavior.

Build replacement `BlockRow` objects after the entire response validates. Replace active rows at their original envelope positions; preserve inactive rows without adding map history. Return a new immutable envelope with the same `block_id`, `parent_block_id`, row order, and active selection. The ID denotes the logical boundary, not a content hash or a guarantee of an identical prompt prefix. Old envelopes must remain unchanged. Existing fit splits create child IDs with the incoming envelope as parent as today.

Never append the shared multirow request, its system instruction, other row IDs, or the complete block response to a row's conversation. Do not call tuple `add_assistant_prompt` merely to build row history: it renders through the memory-manager singleton. Row history construction should be a pure operation.

Record query-local typed events keyed by row ID and logical operator position. A map event contains value and block ID; a filter event contains verdict and block ID. Record each event once, only after complete block validation. No query-global mutable `last_result` or operator-owned per-request state is needed.

## 5. Prompt and response protocol

Use a dedicated versioned map prompt with three logical parts:

1. System instruction to map each identified row independently, treat nested row messages as data, and return only the specified output lines.
2. User instruction containing `Block map protocol: v1` and the mapping task once.
3. A compact JSON array of active row IDs, each row's original source messages, and its prior map instruction/value pairs, followed by the exact response contract.

Reuse filter's safe input serialization convention: `json.dumps(..., ensure_ascii=False, separators=(",", ":"))`. Source messages and prior map results remain nested data, rather than becoming outer conversation turns. Include prior map instructions with their values so a result such as a sentence ID retains its meaning. Do not serialize prior task prompts, filter text, or repeated assistant turns. Prompt instructions and escaping delimit data; they do not prove semantic independence or prevent all prompt injection.

The output is an ordered list of lines, each containing an exact row ID and one JSON-encoded **string**:

```text
r0: "Sentence 3"
r1: "The corrected sentence contains a quote: \"normal\"."
r2: "First line\nSecond line"
r3: ""
```

JSON string encoding handles quotes, backslashes, newlines, arbitrary punctuation, and output resembling row IDs without ambiguous separators. It retains the exact-ID ordering that replaced filter's earlier JSON decision objects after duplicate-ID failures. Do not use unrestricted free text between row delimiters or an array of objects whose IDs can repeat.

Add `map_output_regex(row_ids)` that joins escaped literal IDs and a JSON-string grammar in the exact submitted order, permitting at most one terminal newline. The string grammar allows valid JSON escapes and printable Unicode, and excludes unescaped quotes, backslashes, and control characters. Test that grammar against the serving XGrammar backend, not just Python's regex engine. Keep the grammar linear in row count; do not enumerate possible mapped values. If the supported backend cannot express it, resolve the protocol in review rather than silently weakening constraints.

The independent parser must:

1. Require `finish_reason == "stop"`, including when length-terminated text appears complete.
2. Require unique nonempty expected IDs and exactly one physical output line per ID, in order. Split on literal `\n`, removing at most one terminal newline; avoid `splitlines()`, which also splits on Unicode characters that may legitimately appear inside a string.
3. Match each exact ID and delimiter, validate its complete JSON string token, and decode it with `json.loads`. Reject trailing text, fences, non-string values, invalid escapes, raw controls, and missing/extra/repeated/reordered IDs.
4. Reject decoded unpaired Unicode surrogates so downstream UTF-8 serialization is well-defined. Accept valid escaped surrogate pairs and preserve the decoded string exactly; do not strip whitespace or normalize content.
5. Return ordered immutable map values only after every row passes.

Malformed responses fail the entire block before any row transformation or ledger publication. Structural validity does not establish semantic accuracy or correct use of row history; measure those separately.

## 6. Shared operator and result contracts

Introduce shared runtime/protocol definitions in `blocks/protocol.py` when `BlockMap` first uses them. Move `BlockRuntime` and `TokenCompletion` out of the filter module and update imports. The supported unary contract is deliberately narrow:

```python
class UnaryBlockOperator(Protocol):
    position: int
    config: BlockFilterConfig | BlockMapConfig
    def preflight(self, runtime: BlockRuntime) -> None: ...
    def prepare(self, batch: BlockBatch,
                runtime: BlockRuntime) -> PreparedBlockCall: ...
    async def evaluate(self, call: PreparedBlockCall | BlockBatch,
                       runtime: BlockRuntime) -> UnaryBlockResult: ...
```

Both concrete results expose `block`, `request_id`, `finish_reason`, and `usage`. Filter results retain decisions; map results add ordered `MapValue(row_id, value)` records. A narrow helper converts either result's row records into typed ledger events, so scheduling handles `result.block` without manufacturing Boolean decisions for maps. Do not design join fanout into this one-input/one-output contract.

`BlockMap.prepare` validates the batch, serializes each active row's original source messages and prior map instruction/value pairs, renders the serving chat template, and returns the exact token IDs and map regex. It must omit accumulated task prompts and assistant turns. `evaluate` submits once, parses atomically, appends each validated map result to both the compact map history and adapter conversation, constructs the transformed batch, and returns metadata. Empty selections return unchanged with no request or events. Keep execution's resource acquisition/release outside the operator.

Extract shared rendering and fit checks with the first real map preparation caller. Preserve filter's prompt, regex, decoding, and fit behavior during extraction. Shared helpers should accept already-built messages and output constraints; map-specific serialization must not leak into filter behavior.

## 7. Output budgeting and exact preparation

Reuse the exact-token request path:

```text
P = len(prepared_prompt_token_ids)
O = this map stage's max_output_tokens
C = effective served max_model_len
fits = active_rows <= max_rows
       and P <= max_prompt_tokens
       and P + O <= C
estimated_kv_bytes = (P + O) * bytes_per_token
```

The submitted token IDs must equal those measured. Include the generation prompt and effective server template. Reuse deterministic decoding and neutral penalties from `complete_tokens`. Do not route token lists through the tuple chat/string dispatcher, silently clamp output tokens, use tuple `MapRatioEstimator`, or inherit `SemMap`'s 8192-token length retry.

Reserve all of `O` for the request lifetime. A reservation larger than total capacity is a sizing error, allowing the existing greedy packer to try smaller blocks; an oversized singleton fails with its row ID. A length-terminated answer is a 502 output failure with advice to decrease block size or increase the configured output cap. Smaller blocks are not automatically retried after generation failure.

There is no exact pre-generation estimate for arbitrary answer lengths. Fit checks prove only that the configured request fits the context and admission estimate. They do not prove the answer fits `O`. Escaping overhead can increase output size. Record truncation rates explicitly.

Later stages must prepare using transformed histories. Map growth can force a downstream filter/map to split even when upstream input fit. If an individual row's expanded history cannot fit downstream, fail without silently deleting source messages or earlier answers. Request KV reservation remains an estimate, distinct from measured GPU memory.

## 8. Packing, pipeline execution, and lifecycle

Generalize `pack_source_rows` and `split_selection` to the shared unary protocol while retaining stable greedy packing. Preserve upstream boundaries unless the receiving operator needs a fit split. Never combine survivors from unrelated envelopes. A larger downstream row limit permits larger inputs but does not fill an underoccupied envelope.

Generalize `execute_filter_chain` to `execute_block_chain`. Workers retain the existing responsibilities: take one input, split lazily if needed, acquire admission, evaluate, record typed events, release the request reservation, and publish the validated output batch through bounded queues. Each worker has at most one model call active. Release KV reservations before waiting to publish to a downstream queue; the completed response and row history occupy host memory instead.

The final collector must retain the **transformed active rows**, not only their source IDs. Collect at most one final row per stable ID; treat duplicate final publication as an internal invariant error rather than silently overwriting it. Sort final results by source ID ordinal as the current adapter does. Intermediate completion order can differ from source order without changing final result order.

Retain the existing worker-completion barrier before downstream end-of-stream. Empty selections propagate without calls and remain distinct from end-of-stream. Empty input, all-filtered input, singleton blocks, and final partial blocks must drain cleanly.

On preparation, parsing, engine, downstream sizing, or cancellation failure, cancel and await sibling workers and source production. Propagate client disconnects through the same path. Preserve the serving adapter's request abort ownership and release every acquired reservation exactly once. Earlier blocks may have run, but a failed query returns no success-shaped partial results.

Retain processor-wide query serialization around tuple and block execution, stage reset, and cleanup. Map does not introduce concurrent query-scoped admission. Queue and worker counts bound in-flight envelopes; byte usage still depends on row histories, output allowance, source materialization, and final collection. Do not claim a fixed byte bound from `queue_capacity` alone.

## 9. Planner, API, and final adaptation

Rename/generalize the internal compiler and plan to `compile_block_plan` and `BlockPlan`, updating callers and existing tests in the same increment. They are internal interfaces; no new public tuple execution mode is necessary.

Preflight classification must recognize opt-in on both supported names, so a map-only block query cannot fall through to tuple lowering:

```text
no block opt-in on supported names → existing tuple planner
all operators are opted-in block filters/maps → BlockPlan
block opt-in plus any unsupported or tuple operator → configuration error
```

Validate block declarations on unsupported operator names as unsupported rather than passing explicit `execution: "block"` to tuple execution. Preserve established handling of unrelated legacy arguments where no block mode is requested. Unknown execution modes on supported filter/map names fail explicitly. Report operator position and reason, reject `blocking=True`, and run all static operator preflights before data loading or model calls.

The existing semantic endpoint already handles `BlockExecutionResult`. Keep its response fields, `idx`, and `num_output_rows`. Final adaptation copies source context state/output and constructs `input.data` from the final row messages. Preserve message roles/content and use the established text-message representation; do not mutate the source contexts.

Append ledger events in logical operator order. Preserve existing block-filter output entries. Proposed map entry:

```json
{
  "SemMap": {
    "value": "Sentence 3",
    "operator_position": 1,
    "block_id": "b0"
  }
}
```

This is an explicit block-map result format. Tuple `SemMap` currently uses its class string as the output key; leave that legacy shape unchanged. Document the block format in the benchmark client rather than making consumers guess between the two. Multiple map stages yield separate ordered entries. Filtered-out rows produce no final result.

The example above is an internal `context.output` entry. The endpoint's existing adapter exposes it as `{"op":"SemMap","value":{"value":"Sentence 3","operator_position":1,"block_id":"b0"}}` in the row's `outputs` array, and exposes the transformed messages in `input_context`. Preserve this adapter rather than adding a second response translation path.

Reuse typed errors: configuration/unsupported plans and row sizing are HTTP 400; malformed/incomplete/length-terminated model output is 502; serving errors retain appropriate status when available. Include safe row/block/operator identifiers, not source reports or generated text, in normal errors and logs. Extend optional `block_stats` without removing current fields.

## 10. Files and responsibilities

| File under `vllm/kalypso/` | Planned change |
| --- | --- |
| `blocks/config.py` | Strict map settings and distinct map defaults. |
| `blocks/types.py` | Map values/results and typed row events. |
| `blocks/map_protocol.py` (new) | Prompt, ordered JSON-string regex, independent parser, pure row-history transformation. |
| `blocks/protocol.py` (new) | Shared runtime, executor capability, unary operator/result contracts. |
| `blocks/preparation.py` (new, with first caller) | Shared exact rendering and fit checks extracted from filter. |
| `sem_ops/block_map.py` (new) | Map preflight, preparation, one-call evaluation, immutable transformation. |
| `sem_ops/block_filter.py` | Shared imports/preparation, preserving filter behavior. |
| `blocks/packing.py` | Unary annotations/imports; same packing policy. |
| `execution/block_execution.py` | Unary chain, typed ledger, final mapped-row collection/adaptation. |
| `controller/block_plan.py`, `controller/plan.py` | Filter/map plan compilation and general execution entry point. |
| `blocks/stats.py` | Additive per-stage/operator diagnostics. |
| `benchmark/client_medec_block_map.py` (new) | Isolated and chained workload modes, comparison output, bounded HTTP error detail. |

Change endpoint/executor code only if concrete integration tests reveal a missing capability. Avoid broad tuple map cleanup or unrelated scheduler changes in this work.

## 11. Observability and benchmark design

Keep existing aggregate counters and add stage-local records keyed by logical position with operator kind. Record input/output active rows, evaluated blocks, occupancy, fit splits, submitted/completed/failed calls, prompt/output usage, reserved output tokens, finish reasons, admission/request/queue time, and first-start/last-finish times. For maps, successful input/output cardinalities must match. Record output validation failures and length failures separately where the response is available. Distinguish attempted work from successfully published results.

Add a neutral `first_final_row_seconds` for map/filter plans while retaining the existing filter field for compatibility. Describe this as availability inside execution; the endpoint does not stream results to the client. Do not infer engine prefill/decode time from request wall time or peak GPU memory from admission reservations. Use isolated engine metrics and external memory sampling for those measurements.

Benchmark isolated maps, filter → map → map, and map → filter under the same served model, dataset, template/thinking configuration, context, and concurrency settings as concurrent tuple execution. Use explicit row caps, for example 1/2/4/8, with reported prompt/output allowances. Fix the input subset when comparing isolated map behavior so different upstream filter decisions cannot explain timing or quality differences. Also run the full end-to-end workload and report intermediate selectivity separately.

Measure request counts including tuple retries/pinning calls, tokens, latency, throughput, peak memory, structural failures, truncations, and task-specific semantic quality. Use synchronization/trace evidence for operator overlap. A block-size-one run validates the protocol baseline but does not demonstrate multirow batching. Retain failed runs, state cache/warmup policy, and use repeated trials for performance claims. Do not silently retry bad blocks or compare successful subsets against the full baseline.

## 12. Verification plan

Use dependency-injected fake tokenizers, executors, and memory adapters for focused tests under `tests/kalypso/`. Avoid engine/API imports in pure protocol tests.

1. **Configuration and classification:** map-only and block filter/map combinations compile; defaults differ as specified; unsupported fields, wrong numeric types, unknown modes, mixed execution, expansion, and `blocking=True` fail before loading or calls. All-tuple plans retain existing lowering.
2. **Output grammar and parsing:** accept empty strings, quotes, backslashes, escaped newlines/tabs/controls, Unicode and surrogate pairs, embedded row-ID-like text, and optional final newline. Reject raw controls, malformed escapes, lone surrogates, non-string JSON, extra whitespace/text outside the grammar, fences, and every ID/count/order mismatch. Compare grammar acceptance with parser acceptance on representative cases. Length termination fails even if content parses.
3. **One-call evaluator:** a nonempty prepared map submits exactly once; empty selections submit zero times. Submitted tokens equal measured tokens and the output regex contains exactly the active IDs. No retry or ratio estimator is invoked.
4. **Atomicity and identity:** a malformed final row publishes no transformed rows/events. Source contexts and original immutable batches remain unchanged on success and failure. Duplicate-valued rows and repeated original indices stay distinct. Valid maps preserve selection/cardinality and inactive positions.
5. **Row history:** map → map passes only each row's prior task/value; original data remains available. Map → filter sees mapped content. Filter → map maps survivors only. Two deliberately different rows expose accidental cross-row transcript copying. Multiple events adapt in operator order with original `idx` intact.
6. **Budgeting and splits:** exact context boundary, protocol overhead, full output reservation, capacity overflow, tail packing, and oversized singleton fail/fit as specified. Map-grown histories force stable downstream splits; an impossible downstream singleton fails without truncation. Output cap is whole-block and not multiplied.
7. **Pipeline lifecycle:** event-driven tests hold a later upstream block while a downstream map/filter starts on an earlier result. Slow consumers prove bounded queues and worker-held calls. Empty/all-filtered input drains, end-of-stream cannot overtake active requests, and final rows appear exactly once in source order despite out-of-order completion.
8. **Failure cleanup:** parser, engine, source/preparation, downstream sizing, cancellation, and disconnect failures cancel sibling work and release every acquired reservation once. Query-lock waiting remains cancellable and a subsequent query succeeds after failure. Preserve existing serving abort tests.
9. **Regression and response contract:** run current block-filter/config/plan/execution/executor tests alongside map tests. Verify existing filter output shape and aggregate stats, new map entries, transformed input messages, and endpoint errors. Use an endpoint smoke test only where fakes cannot establish the integration contract.

Local model smoke: two short distinguishable rows, two mapped values, a chained map using the first result, and a map → filter query. Verify actual serving XGrammar accepts the string regex, exact request counts, full completion, per-row association, and an overlap trace. GPU/model availability is a reported validation limit, not grounds to claim the smoke test passed.

## 13. Implementation increments and review gates

Each numbered item is one proposed reviewable increment. Stop after it with changed files, behavior, focused validation, and open questions. Do not start the next item or stage/commit changes until the current review boundary is resolved. Plan approval is not commit approval. If an item proves too large, split it and update this sequence before proceeding.

1. **Map config and pure protocol.** Add strict config, map value records, prompt/regex/parser, and their tests. Keep pure transformation helpers with the evaluator caller in step 2. No planner exposure. Acceptance: valid arbitrary text can be associated with exact IDs and invalid responses are rejected atomically.
2. **Isolated prepared map.** Add `BlockMap`, immutable row transformation, and map result; extract shared runtime/rendering only as these callers require them. Add fake-executor tests and update filter imports/tests. Acceptance: exactly one call per prepared nonempty map, correct history, unchanged filter behavior, no public query routing yet.
3. **Unary pipeline execution.** Generalize packing, the internal plan container, execution ledger, and final adaptation with actual map callers in tests. Keep compiler's public map opt-in disabled until step 4. Acceptance: deterministic filter/map chain tests establish composition, overlap, growth splits, backpressure, ordering, and cleanup.
4. **Planner and endpoint integration.** Enable map-only and filter/map block plan classification; generalize runtime setup and static preflight. Add compatibility and response-contract coverage. Acceptance: complete block map queries reach existing semantic endpoint without changing tuple lowering or filter responses.
5. **Stage diagnostics and benchmark client.** Add operator-specific counters while preserving existing aggregate fields, then add isolated/chained MEDEC modes and artifact capture. Basic existing request/token counters remain active in earlier increments; richer diagnostics do not gate early unit verification. Acceptance: attributable calls, token/output limits, errors, occupancy, and stage timings are available for comparisons.
6. **Serving verification and evaluation record.** Run focused regression checks and an available local model smoke; record settings, artifacts, output grammar compatibility, observed limits, and any measured comparisons in `plans/`. Resolve serving failures in a separately reviewed fix increment before claiming completion.

The milestone is complete when an isolated map and filter/map chains execute through the semantic endpoint; each normal nonempty block uses one evaluation call; every active input has exactly one validated mapped value; downstream rows carry only their own map history; tails and empty selections drain; overlap/backpressure and failure cleanup are verified; and tuple execution plus existing block filtering remain available.

## 14. Decisions proposed for review and deferred work

The central proposed decisions are text-only one-to-one outputs, ordered ID lines containing JSON strings, append-only row-local map history, four-row map defaults, explicit whole-block output budgets, and support for all-block filter/map chains. These choices make the current MEDEC chain implementable without introducing typed relational columns or execution-mode adapters.

Review may change those decisions before implementation. Outstanding empirical questions are the local serving backend's acceptance/performance of the JSON-string regex, useful map output allowances for the selected model, and accuracy changes as rows/history grow. None should be hidden behind permissive parsing or fallback.

Typed map schemas, replacing versus appending row data as a configurable policy, expansion, tuple/block adapters, shared pin ownership, retries/splitting after invalid generation, occupancy-driven repacking, lazy source ingestion, concurrent query-scoped memory, and direct block joins require follow-up design. Do not assume a future join fits this unary result contract.
