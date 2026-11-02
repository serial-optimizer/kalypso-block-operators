# Block semantic join: low-level implementation design

Status: code implementation complete; model-serving evaluation pending (2026-11-02).

Implementation progress: increments 1–7 are implemented. Increment 8's focused
regression and XGrammar checks passed; an actual vLLM model smoke remains.

Parent: [block operators high-level plan](BLOCK_OPERATORS_PLAN.md). Foundations: [block filter design](BLOCK_FILTER_DESIGN.md) and [block map design](BLOCK_MAP_DESIGN.md), including their current implementation decisions.

## 1. Scope and acceptance boundary

Implement a direct semantic inner join between a stream of left blocks and one materialized right relation. One LLM invocation evaluates an admitted rectangular tile of left and right rows. Construct joined rows only for positive decisions, and publish bounded output blocks while other tiles and upstream operators continue running.

The principal demonstration is:

```text
source → block filter → block join(right table) → block filter → results
```

Also support isolated joins and block filter/map stages before and after the join. Contract NLI's filter → join → explanation map is the initial existing workload to adapt. A map before the join contributes its row-local values to the join predicate; a map after the join sees the matched pair.

Start with one left row against a right block, then generalize to configurable K×J tiles. The completed milestone supports at most one join per linear plan. Both source relations are loaded using existing loaders; only the left intermediate stream is pipelined. Two independently streamed branches, multiple joins, outer/semi/anti joins, indexed retrieval, cascades, aggregation, mixed tuple/block execution, and `blocking=True` are outside this milestone.

Retain explicit failure on malformed or length-terminated output. No automatic retry, tuple fallback, speculative pair publication, output truncation, cross-envelope coalescing, adaptive optimization, or explicit KV pinning. A logical join remains one physical block stage; do not lower it through `CartesianProduct` and `SemFilter`.

## 2. Current code and architectural gaps

The repository now implements block filters and maps. In particular, map prompts use labeled source text and compact prior instruction/value results, and map outputs use ordered plain-text lines. This join design follows that current implementation rather than the earlier JSON-string map proposal.

| Existing module under `vllm/kalypso/` | Relevant behavior or required change |
| --- | --- |
| `sem_ops/joins.py` | Tuple joins construct one context per candidate. Keep this baseline; block execution must bypass candidate context expansion. |
| `controller/plan.py` | Tuple `join` loads `right_table` and lowers to Cartesian expansion plus filtering. Add direct block-join preparation before tuple lowering. |
| `controller/block_plan.py` | `BlockPlan` currently accepts only `BlockFilter`/`BlockMap`. Add a join specification and validate supported plan shape. |
| `blocks/types.py` | `BlockRow` has messages, immutable source messages, and compact map results. Add explicit pair provenance without using source `idx` as identity. |
| `blocks/protocol.py` | `UnaryBlockOperator` promises one output batch. Preserve that contract; give join a separate tile/result contract. |
| `blocks/preparation.py` | Exact token admission currently assumes one unary batch. Extract common rendering/budget checks with the first tile caller. |
| `execution/block_execution.py` | Source preparation assumes the first stage is unary; workers consume `result.block`; histories are keyed by source IDs; final ordering parses `rN`. These assumptions must be changed for join-first plans, descendants, and fanout. |
| `blocks/stats.py` | Existing aggregate and per-operator counters need tile/candidate/match diagnostics. |

Reuse the serving tokenizer/template, `complete_tokens`, structured regex decoding, deterministic sampling, shared KV admission, processor query lock, cancellation ownership, and typed API errors. Do not change vLLM's scheduler or tuple join behavior to implement the block stage.

## 3. Public configuration

Keep the existing logical name and join argument spelling: `join`, `instruction`, and `right_table`. Opt in with `execution: "block"`.

```json
{
  "data_path": "/path/to/contracts",
  "blocking": false,
  "ops": [
    {
      "op": "sem_filter",
      "args": {
        "prompt": "Is this a valid contract?",
        "execution": "block",
        "block": {"max_rows": 4}
      }
    },
    {
      "op": "join",
      "args": {
        "instruction": "Does the left contract entail the right hypothesis?",
        "right_table": "/path/to/hypotheses",
        "execution": "block",
        "block": {
          "max_left_rows": 1,
          "max_right_rows": 8,
          "max_pairs": 64,
          "max_output_rows": 8,
          "max_prompt_tokens": 4096,
          "max_output_tokens": 256,
          "concurrency": 2,
          "queue_capacity": 2,
          "tile_queue_capacity": 2
        }
      }
    },
    {
      "op": "sem_filter",
      "args": {
        "prompt": "Does the matched contract provide explicit evidence for this hypothesis?",
        "execution": "block",
        "block": {"max_rows": 4}
      }
    }
  ]
}
```

These values are proposed defaults, not performance recommendations. Add strict frozen `BlockJoinConfig` and a separate `JoinBlockLimits` model; do not overload unary `BlockLimits.max_rows` with an ambiguous meaning.

| Setting | Meaning |
| --- | --- |
| `max_left_rows`, `max_right_rows` | Upper bounds on tile dimensions. No filling across incoming left envelopes. |
| `max_pairs` | Independent upper bound on K×J candidate decisions per call. Split oversized rectangles; do not discard candidates. |
| `max_output_rows` | Maximum matched rows in one emitted block. Does not limit total matches or alter semantics. |
| `max_prompt_tokens` | Cap on the complete rendered tile input. |
| `max_output_tokens` | Whole-response generation allowance, reserved for each request. |
| `concurrency` | Tile workers, each with at most one active model request. |
| `queue_capacity` | Incoming left envelopes waiting for join dispatch, excluding the dispatcher-held envelope. |
| `tile_queue_capacity` | Prepared tile jobs waiting for workers, excluding worker-held jobs. |

Require nonblank instruction/path strings and strictly positive integers; reject Booleans as integers and unknown keys. Keep the supported 16384-token output ceiling and served context validation. Reject `max_rows`, `negate`, `icp`, cascade/retrieval controls, pin/unpin, and outer-join options, even when supplied with false/default-looking values. A right-table path denotes the existing server-local loader input, not a new SQL table or remote URL.

Separate configuration validation from dataset loading. Validate the entire plan and effective runtime before opening either relation. Then load and snapshot the right side before starting source execution; loading/format errors must not become an empty relation. Reuse supported file formats and report unsupported paths explicitly rather than relying on a loader that yields nothing.

## 4. Identity, bag semantics, and provenance

Use stable source IDs independent of values, original indices, prompt positions, and completion order. Keep current left IDs `r0`, `r1`, … for compatibility. Assign right IDs in a disjoint namespace such as `j1r0`, `j1r1`, …, incorporating logical join position. Equal-valued right rows remain distinct. Self-joins still use separate left/right relation roles.

A joined row represents `(join position, left ID, right ID)`. Define an immutable `JoinLineage` containing those IDs plus source ordinals and original left/right indices. Use an injective deterministic joined ID, for example `j1_r2_j1r5` under the engine-controlled ID grammar. Do not allocate row IDs by completion order or concatenate arbitrary user strings. If ID syntax changes, the identity helper and tests must change together.

Each candidate identity is evaluated exactly once in a successful query. All positive pairs survive as distinct tuples, including identical-valued pairs and multiple right matches for one left row. No value-based deduplication or top-k limit is applied. A pair appears at most once because tiling partitions the candidate domain and parser validation is exact; assert this invariant during final publication.

The existing single `parent_block_id` describes unary splitting, not two-parent provenance. Introduce explicit tile provenance with tile ID, join position, incoming left-envelope ID, left/right row IDs or ranges, and stable right-slice ID. Join output blocks get fresh descendant block IDs and use the incoming left envelope as `parent_block_id`; retain the tile/right provenance separately. Do not claim the single parent field captures the complete join lineage.

Final ordering is lexicographic by left source ordinal and right source ordinal. Unary maps/filters preserve that order key. Replace `int(row_id[1:])` with an explicit ordering helper; do not teach the collector to reverse-engineer arbitrary joined IDs. Original `idx` may repeat and must never be used for deduplication.

## 5. Pair representation and downstream meaning

Construct row content only after validating a complete tile response. For each match, create a canonical pair source message with labeled `LEFT` and `RIGHT` sections. Each side contains its source messages and compact prior map instruction/value pairs. Preserve roles as labeled data inside the pair; do not promote a parent's historical system message to an outer system instruction.

The joined row's `source_messages` contains this pair representation, `messages` initially contains the same representation, and its new `map_results` starts empty. Any pre-join maps are already represented on the appropriate side. Post-join maps append their own results as today. A downstream filter reads the canonical pair; a downstream map reads that pair plus subsequent compact map results. The current map's single-line output restriction remains unchanged.

Use a shared, pure compact-row serializer where filter/map/join need the same logical representation. Keep existing nonjoined prompts unchanged unless a concrete compatibility issue requires an explicitly described change. Never include a shared tile transcript, unmatched candidate rows, bitmap, or unrelated row history in a matched row. Assert that later unary transformations preserve `JoinLineage` and ordering metadata when reconstructing immutable rows.

Record a `SemJoin` event per matched pair with join position, pair identities, tile ID, and block ID. Preserve applicable upstream events through a lineage reference to the left row rather than eagerly copying its whole history for every candidate. Downstream map/filter events are keyed by the joined row ID. Materialize inherited output entries for final API rows in logical operator order. Negative decisions are statistics, not emitted tuples or row histories.

Pair messages duplicate some parent content across actual matches. This is bounded per emitted block but total result memory still grows with true fanout. Immutable parent payloads may be shared internally where convenient; do not introduce a reference-counted storage subsystem merely to avoid output copies in this milestone.

## 6. Tile prompt and complete decision protocol

Use a dedicated `Block join protocol: v1` prompt. State the semantic predicate once, identify the two relation roles, and serialize each participating row once per side. Use current compact labeled source/prior-map data; delimit rows with engine IDs. Ask for independent decisions on **every** left/right combination, using the explicit ordered right-ID list.

Proposed generated format: one left-ID line containing a fixed-width bit vector. For left IDs `r0`, `r1` and right order `[j1r0, j1r1, j1r2]`:

```text
r0: 101
r1: 000
```

Bit `1` means the predicate holds for that left row and the right ID at that position; `0` means it does not. The example yields `(r0,j1r0)` and `(r0,j1r2)`. State bit orientation and right order explicitly in the prompt. Do not let model-generated order redefine the right domain.

This deliberately chooses complete decisions over a sparse list of matched pairs for version one. A sparse list can be structurally valid after silently omitting candidates; a complete vector proves each candidate has a returned slot. It still cannot prove the model evaluated it correctly: an erroneous zero remains a semantic false negative. Output size grows with K×J even for sparse joins, which must be measured rather than presented as a universal improvement.

Build a per-request regex by escaping each left ID and requiring exactly J ASCII bits per line, in submitted left order, with at most one terminal newline. Conceptually:

```text
r0: [01]{3}\nr1: [01]{3}\n?
```

The request owns the exact ordered right IDs, so decoded pair identities come from prepared metadata, not inferred model text. This avoids duplicate/right-ID output ambiguity while keeping a small grammar. Regex length grows with left-ID text and the width specification; decoded response length and pair interpretation still grow with candidate count.

Independently validate `finish_reason == "stop"`, unique nonempty IDs on each side, exact line count/order/IDs/delimiters, exactly J bits per line, and no CR, extra whitespace, commentary, or fences. Split on literal LF, removing at most one terminal newline. Reject truncated vectors even when all received bits are zero; an empty string is invalid for a nonempty tile. The all-zero complete response is a valid empty join result. Empty tile sides bypass generation entirely.

Parse and validate the entire response before constructing or publishing any matched row. Decode matches in left-major/right-minor order from the immutable candidate domain. Constrained decoding plus parser validation is structural enforcement, not an accuracy guarantee. Verify the regex with the local serving backend as well as Python tests. Any change to sparse pairs or textual Boolean decisions requires a versioned protocol decision and a documented comparison.

## 7. Tile contracts and request preparation

Add join-specific contracts with their first real callers:

```text
JoinTile:
    tile_id, operator_position, left_parent_block_id, right_slice_id
    ordered left rows, ordered right rows

PreparedJoinCall:
    tile, prompt_token_ids, output_regex
    max_output_tokens, estimated_kv_bytes

JoinTileResult:
    tile, ordered validated matched identity pairs
    request_id, finish_reason, usage
```

Tile metadata is internal and immutable. It holds row references, not K×J `SemContext` instances. `BlockJoin.prepare(tile, runtime)` validates dimensions/domain and produces the exact request. `evaluate(prepared, runtime)` submits once and returns matches after complete validation. An output iterator constructs bounded joined batches from that result. Admission, task ownership, and downstream queue writes belong to execution.

Do not put a fake `block` field on join results or encode matches as `FilterDecision` on Cartesian contexts. Unary stages keep their existing one-batch result contract; the execution layer dispatches explicitly between unary stages and the join stage.

Extract rendering and token/KV checks from `prepare_prompt_tokens` without inventing a fake unary batch for a tile. Preserve the unary wrapper and its existing validation. Use the effective served template and generation prompt, and submit the same token IDs that were measured.

For K left and J right rows:

```text
P = len(prepared prompt token IDs)
O = configured whole-tile output allowance
C = effective served max_model_len
fits = K <= max_left_rows and J <= max_right_rows
       and K*J <= max_pairs
       and P <= max_prompt_tokens and P+O <= C
reservation = (P+O) * bytes_per_token
```

Reserve the full output allowance; reject a reservation beyond total capacity before awaiting admission. Keep deterministic decoding and neutral penalties. The fixed vector bounds response characters, but tokenizer segmentation and serving termination mean a character count is not an exact output-token proof. Preflight can detect clearly impossible settings; runtime length termination remains a whole-tile output error. Never silently clamp `O`, infer it from tuple map ratios, or retry after generation failure.

## 8. Lazy candidate coverage and fit splitting

Materialize only the right rows and their immutable snapshots before execution. Retain a bounded-size view for each nominal right slice; avoid creating every left×right tile up front.

For each incoming left selection:

1. If empty, record bypass and advance completion without a call.
2. Partition active left rows stably into slices of at most `max_left_rows` without merging envelopes.
3. For each left slice, traverse the right relation in slices of at most `max_right_rows`.
4. Lazily partition a nominal rectangle further for `max_pairs`, exact prompt fit, or impossible KV reservation.
5. Submit each fitting nonempty rectangle once. Never re-evaluate the original rectangle after its children are submitted.

Use deterministic recursive bisection: split the left dimension when K>1; otherwise split the right dimension when J>1. Stop at a fitting rectangle or a failing 1×1. Implement the traversal with a lazy iterator/stack, not an eagerly built list of leaves. Every split partitions a rectangle into disjoint rectangles with identical union. Input-size splitting is preparation, not a retry, and creates no model calls for rejected parent rectangles.

A 1×1 request that cannot fit fails with both row IDs and measured limits. Never truncate either side or skip a long right row. Different left payloads can cause different right-side splits, so cache row snapshots or serialization if useful but do not assume one global token-fit partition works for all left rows.

With all nominal tiles fitting, request count for an incoming envelope of A active rows and a right relation of R rows is `ceil(A/K) * ceil(R/J)`. Sum over envelopes; do not use a global ceiling that assumes coalescing. Empty sides yield zero calls. Fit splits increase this count and must be reported. A larger downstream/left limit permits larger slices but does not refill sparse upstream selections.

## 9. Bounded stage scheduling, fanout, and completion

Give join one left-input dispatcher, a bounded tile-job queue, and `concurrency` tile workers. The dispatcher holds at most one incoming left envelope plus its lazy tiling cursor. It waits when the tile queue is full; that propagates backpressure to the left input queue and upstream filters/maps. Tiles can execute concurrently even though dispatch visits one left envelope at a time. Fairness across different left envelopes is a later policy.

Tile workers acquire the existing global KV reservation, submit one request, validate, and release the reservation in cleanup. After release, construct and enqueue matched blocks of at most `max_output_rows`; downstream unary stages additionally split for their own row/token limits. Do not hold a GPU request reservation while waiting for a downstream queue. A worker may retain at most one tile's validated matches/response while blocked, bounded by `max_pairs` and the output allowance.

Output blocks belong to one tile and retain its provenance. No cross-tile filling or occupancy-driven repacking occurs. Emit a partial tail immediately when that tile has no more matches; do not wait for other tiles. A zero-match tile emits no row block, but updates completion/statistics. Empty upstream selections need not fan out into empty tile work; only the final end-of-stream closes the stage.

The dispatcher sends worker stop tokens only after upstream end-of-stream and all tile jobs have been queued. Workers consume stops after prior queued jobs; the final worker to finish sends downstream end-of-stream only after every worker's final output has been published. Upstream unary stages retain their current worker completion barrier. The final collector runs concurrently so a join as the last stage cannot block behind an undrained output queue.

For a join-first plan, source formation is independent of semantic evaluation: produce left `BlockBatch` envelopes using the join left-row cap, then let the dispatcher perform exact two-sided fitting. Do not call unary `prepare` on the first operator. For unary-first plans, retain existing exact source packing. Right-empty execution still drains incoming left work and closes the pipeline without join calls; short-circuiting upstream work is deferred.

Bounded queues constrain intermediate envelope/job counts, not complete query memory. Both sources and final HTTP results are materialized; true join fanout can be as large as L×R. Tile metadata should reference shared right snapshots. Do not accumulate completed tile results in an unbounded reorder buffer. Final ordering can be applied at the already-materializing collector after all results arrive.

## 10. Errors, cancellation, and ownership

Supervise source production, unary stages, join dispatcher/workers, and final collection under one failure owner. On any preparation, engine, parser, downstream sizing, or task failure, cancel siblings, await cleanup, and return an error without partial success. Never treat cancellation as a zero-match result.

Each admitted tile owns one reservation and at most one serving request. Preserve request abort ownership from the existing adapter and release every acquired reservation exactly once on success, parse error, service failure, and cancellation. Do not assume returning HTTP 502 alone proves engine calls have drained; serving verification must check that no owned requests remain running/waiting.

Client disconnects use the same cancellation path. Cancellation while waiting for input, tile-queue space, admission, or output space must terminate the dispatcher/workers. Right/source references and internal history are query-owned and released after cleanup. Keep processor-wide query serialization across tuple and block execution until query-scoped admission is separately designed.

Configuration, unsupported plan/path/data shape, and oversized singleton pair errors are HTTP 400. Malformed/incomplete/length-terminated output is 502 with join position and tile ID. Preserve appropriate serving error statuses. Ordinary errors/logs include identifiers and limits, not contract text, reports, or full generated output. Save bounded failure details through the benchmark artifact path where explicitly requested.

## 11. Planner, history, and API adaptation

Extend `compile_block_plan` to recognize block `join`, including join-only queries. Validate exactly one join, all operators opted into block mode, and only filter/map neighbors. Reject unsupported shapes before relation loading or model invocation. Retain all-tuple lowering and the existing filter/map-only route. Store right path/config in a compiled join specification; load the table in plan execution, not the compiler or tuple parser.

Preflight all operators against the effective runtime before loading data. A minimal synthetic pair establishes instruction/template feasibility but cannot prove every real pair fits. Validate/snapshot right rows with relation-specific IDs after loading, retaining original context/index metadata for final adaptation. Do not pass the right side through the source helper that rejects joined `right_data` or assigns overlapping IDs without extending it deliberately.

The current execution ledger is source-only. Extend history lookup to resolve inherited left events for a joined row, then its join event, then downstream events. Preserve filter/map-only result behavior. Reconstruct final contexts from left source state with copied output lists and fresh row-local input; do not share mutable execution state between pair descendants.

For new joined results:

- `idx` is the original left index for compatibility; it can repeat across matches.
- Add `row_id` and `lineage` to joined API row objects, containing left/right IDs, original indices, and join position. These identify pairs without changing `idx` into a different type.
- `input_context` is the canonical joined row conversation, including post-join map history.
- `right_input_context` contains the matched right parent's row-local messages for inspection. The execution prompt consumes the canonical pair once; the API's separate right field is not appended a second time to downstream prompts.
- Add a `SemJoin` output entry through the endpoint's existing `{op, value}` adapter. Preserve upstream and downstream entries in logical order.

Add row metadata through an explicit optional context/result field rather than ad hoc dynamic attributes. Existing nonjoined response rows and tuple responses retain their current shape. Document that canonical joined input differs from legacy tuple join's separate mutable inputs; the new block path guarantees both sides are visible downstream.

## 12. Observability and evaluation

Extend current per-operator statistics with right-row count/load time, active left rows received, nominal/admitted tiles, tile dimensions, candidate pairs evaluated, fit split counts, empty-side bypasses, matched pairs, emitted output blocks/tails, fanout per left row, queue peaks, and time to first matched output. Distinguish incoming left envelopes, tile jobs, and emitted blocks rather than calling all of them input rows.

Record requests submitted/completed/failed, validation/length failures, exact prepared prompt tokens, reserved output tokens, actual usage, admission wait, model wall time, output-queue wait, and first-start/last-finish per logical stage. Tile events carry query/operator/tile IDs, left parent block, right slice, and dimensions. Record negative candidate decisions as counts, not per-pair context objects. In successful full evaluation, candidate counts must equal the surviving left cardinality times right cardinality.

A request wall time includes serving overhead; it is not pure GPU prefill/decode time. Admission bounds are estimates, not measured peak memory. Preserve labeled process-wide engine deltas and externally measured host/GPU memory. Time to first internal output is not client-visible streaming latency.

Evaluate isolated join, Contract NLI filter → join → map, and the required filter → join → filter overlap workload. Compare against concurrent tuple joins with matched model, input subset, context, decoding/thinking settings, queue/concurrency configuration, and cache policy. Count actual auxiliary/retry calls on the tuple baseline. Include 1×1, 1×4/8, and small multi-left tiles such as 2×4 and 4×4 where they fit.

Vary left/right lengths, predicate length, selectivity, and fanout using deterministic synthetic workloads and a task with available semantic labels. Measure latency, throughput, actual calls/tokens, structural failures, semantic precision/recall, peak memory, and block occupancy. Dense decision vectors cost output even for zero matches; joined content costs host/downstream work when fanout is high. Report both effects.

Use fixed left inputs when isolating join behavior so changing upstream filter decisions cannot explain results. In end-to-end comparisons, report each stage's cardinality. Preserve failed/length-limited attempts and never present a partial or failed query as a latency result. Use repeated trials and explicitly distinguish protocol-only 1×1 tests from multi-candidate tile results. Investigate existing constrained-decoding CPU overhead rather than assuming fewer calls imply lower latency.

## 13. Verification plan

Use pure protocol tests and fake tokenizers/executors/admission adapters for ordinary focused checks. Suggested new suites are `test_block_join_protocol.py`, `test_block_join.py`, and join-focused execution/plan cases alongside current tests.

1. **Strict configuration and compilation:** join-only and valid filter/map neighbors compile; multiple joins, unknown fields/modes, mixed execution, unsupported join variants, bad limits, and `blocking=True` fail before data/model access. Legacy tuple and block unary plans retain behavior.
2. **Protocol:** validate 1×N and K×J all-zero/all-one/mixed vectors, exact left order/right-position mapping, optional final LF, and engine IDs requiring regex escaping. Reject bad widths, nonbits, duplicates, missing/extra/reordered lines, CR/fences/commentary, and non-stop finish reasons atomically.
3. **Coverage:** for fitting rectangles, request counts match per-envelope ceilings. Recursive pair-cap/token/KV splits cover every candidate once with no overlap, including ragged tails and different right splits for different left rows. Empty sides produce zero requests.
4. **Preparation:** exact submitted token IDs equal measured IDs, both sides are serialized once, full output reservation is used, impossible admission fails without waiting, and a 1×1 oversize reports both identities. No candidate `SemContext` is constructed before a positive response.
5. **Bag semantics and order:** duplicate values and repeated indices stay distinct; self-join roles do not collide; all matches appear once in left/right ordinal order despite concurrent completion. All-negative responses are valid and do not hang.
6. **Composition:** pre-join maps affect their own side; downstream filter/map sees both matched parents and inherited map values, with no unmatched data/transcript leakage. Pair lineage and compact source fields survive unary reconstruction and downstream splits. Source contexts remain unmodified.
7. **Fanout/backpressure:** an all-positive tile creates multiple bounded output chunks with an immediate tail. A blocked downstream stage bounds prepared jobs, active calls, dispatcher-held input, and completed worker-held results. Releasing KV before output waits prevents admission/output deadlock.
8. **Three-stage overlap:** use events to hold a later first-filter block and a later join tile; assert the join starts before the first filter completes, and final filtering starts before the join completes. Avoid timing-sleep assertions.
9. **Completion and cleanup:** end-of-stream cannot overtake slow requests/output publication; join-first/join-last, empty input/right, zero matches, and all-filtered chains drain. Failures and disconnects cancel dispatcher/workers/collector, abort owned requests, release leases exactly once, and allow a subsequent query to run.
10. **API and statistics:** joined IDs/lineage, repeated left `idx`, canonical inputs/right inspection, logical event order, unique final publication, candidate/match counts, and additive diagnostics are correct. Existing tuple and unary output contracts remain unchanged.

Then run an actual serving smoke on an available small model: at least two left and several distinguishable right rows, 1×N and K×J regex acceptance, one zero-match tile, a matched pair consumed by filter/map, and a traced three-stage overlap case. Verify no owned engine requests remain after a deliberately failed/cancelled query. Report missing GPU/model access as a validation limit rather than claiming integration success.

## 14. Implementation increments and acceptance

Use small coherent increments, each with its first real callers, focused validation, and a report of behavior/limitations. Keep commits within the scope authorized by the user. The plan itself does not authorize implementation, commits, remote rentals, or benchmarks.

1. **Isolated 1×N evaluator.** Add strict join config, tile/prepared/result records, ordered vector protocol, and `BlockJoin.prepare/evaluate` together. Extract shared exact rendering with this caller. No planner exposure yet. Acceptance: one call validates all candidates and returns only matched identities; malformed output publishes nothing.
2. **Lazy 1×N tiling and matched rows.** Add right snapshots, stable right/pair IDs, explicit lineage/order metadata, fit splitting, compact pair representation, and bounded output construction with isolated tests. Acceptance: full exact coverage, duplicate preservation, oversized-pair failure, and no eager Cartesian contexts.
3. **Bounded join stage.** Add dispatcher, tile queue/workers, fanout publication, and owned cleanup using the isolated evaluator. Test join-first/join-last execution internally; public compilation remains disabled. Acceptance: backpressure, empty sides, partial chunks, end-of-stream, and failure cleanup.
4. **Unary composition and descendants.** Extend ledger/final collection and unary row reconstruction to preserve lineage and support real joined IDs. Acceptance: deterministic filter → join → filter and map composition tests prove correct row content, ordering, three-stage overlap, and cancellation.
5. **Planner and API vertical slice.** Enable the one-join all-block plan, load the right relation directly, and add explicit joined response metadata. Acceptance: isolated 1×N joins and chained queries reach the semantic endpoint; tuple/unary compatibility tests pass.
6. **K×J generalization.** Extend tile construction/validation from one to multiple left rows, apply the candidate cap, and test rectangular recursive splits. Acceptance: exact coverage and pair identity remain invariant across dimensions; first-version 1×N behavior is preserved.
7. **Join diagnostics and workload client.** Extend stage/tile counters and add `benchmark/client_contract_nli_block_join.py` for isolated/chain modes, saved error artifacts, and settings capture. Earlier increments use existing call/token metrics; attribution grows here. Acceptance: experiments distinguish nominal tiles, fit splits, candidate decisions, matches, and emitted blocks.
8. **Serving verification and recorded evaluation.** Run focused regression checks and available local model smokes, then record artifacts, protocol compatibility, measured limits, and comparison results in `plans/`. Review any fixes as separate focused increments. Remote GPU spending requires task-specific authorization.

The milestone is complete when the endpoint supports direct 1×N and K×J semantic inner joins with filter/map neighbors; every admitted nonempty tile uses one evaluation call; candidate coverage and match identities are exact structurally; fanout is emitted through bounded handoffs; the three-stage overlap demonstration succeeds; errors/cancellation leave no owned work; and tuple execution plus existing block unary behavior remain available.

## 15. Decisions proposed for review and follow-ups

The main proposed choices are a materialized right side, one join per linear plan, complete bit-vector decisions, explicit pair identity/lineage, canonical pair inputs downstream, deterministic fit splitting, and a dedicated bounded join stage. The bit-vector format is a new protocol choice and should be reviewed for model reliability; explicit IDs in every pair decision would be a more verbose alternative if positional accuracy is poor.

Open empirical questions include multi-left semantic accuracy, useful tile/output limits, constrained-decoding overhead, dense-vector cost for sparse results, and whether preserving envelopes causes excessive underoccupancy. The implementation should expose these effects rather than introduce hidden retries or an optimizer.

Follow-up designs cover sparse match protocols, indexed candidate domains, multiple/nested joins, two streaming input branches, outer/semi/anti semantics, fair cursor scheduling, result streaming, true byte-based intermediate limits, pin ownership, query-scoped admission, and measured repacking policies. None is implied by the unary block interface or this first join milestone.

## 16. Implementation validation record

- The complete `tests/kalypso` suite passes: 106 tests.
- The join regex compiled with the installed XGrammar package and accepted valid
  1×N and K×J decision vectors, including escaped row IDs and a terminal LF.
- Fake-executor pipeline tests cover filter → join → map → filter composition,
  three-stage overlap, exact candidate coverage, duplicate-preserving fanout,
  zero matches, empty right input, cancellation, and reservation cleanup.
- This host reports `torch.cuda.is_available() == False` and has no `nvidia-smi`.
  No model-serving/GPU smoke or performance evaluation was run. Remote GPU rental
  needs separate task-specific authorization; the implementation is ready for
  that evaluation.
