# Full MEDEC comparison using ordered-list block output

Run date: 2026-11-02. This matched comparison uses the current block-filter implementation with ordered `row-id: TRUE|FALSE` output, compared with the standard per-row semantic filter. Both runs used Qwen3-8B, the same full MEDEC CSV, the same RTX PRO 4000 Blackwell host, identical predicate text (including `/no_think`), and the same vLLM configuration. The server was restarted between modes to clear prefix-cache state. Each mode ran once; startup time is excluded.

## Results

| Metric | Standard per-row filter | Block filter, list output |
| --- | ---: | ---: |
| End-to-end client latency | 127.974 s | 185.649 s |
| Server query latency | 127.948 s | 185.628 s |
| Throughput | 7.82 rows/s | 5.39 rows/s |
| Input rows | 1,000 | 1,000 |
| Rows retained | 945 (94.5%) | 761 (76.1%) |
| LLM calls completed | 1,000 | 253 |
| Prompt tokens | 649,930 | 515,443 |
| Generated tokens | 6,000 | 7,143 |
| Accuracy | 57.1% | 53.1% |
| Precision | 57.6% | 56.8% |
| Recall | 95.1% | 75.5% |
| Specificity | 6.3% | 23.1% |
| F1 | 71.7% | 64.8% |
| Balanced accuracy | 50.7% | 49.3% |
| TP / FP / TN / FN | 544 / 401 / 27 / 28 | 432 / 329 / 99 / 140 |

## Interpretation

The list-output block path reduced calls by 74.7% and prompt tokens by 20.7%, but took 57.7 seconds longer: **1.45× the wall latency**. Throughput fell by 31.1%. It generated 19.1% more tokens than the per-row path (7,143 versus 6,000), because every block decision includes a row ID. The list format is materially shorter than the earlier JSON block output: 7,143 generated tokens in this run versus 12,408 in the earlier Qwen3-8B JSON run, a 42.4% reduction. That cross-run token comparison is indicative; the older run used a different host and prompt setup.

The engine counters show that blocking reduced aggregate model work despite worse wall latency: cumulative prefill time was 87.8 seconds versus 136.5 seconds, cumulative decode time was 263.1 seconds versus 366.6 seconds, and aggregate inference time was 350.9 seconds versus 503.1 seconds. These are sums across concurrent requests, not wall-clock durations. The block executor ran at most two requests concurrently, while the standard path kept up to four requests running in the engine. This lower concurrency and the block pipeline's queueing erased the saved prefill/decode work in end-to-end time. The block metrics report 183.3 seconds of cumulative queue wait across tasks; this is not an additional wall-time term.

Quality remains weak for both paths. The dataset has 572 positive and 428 negative labels, so the majority-class accuracy baseline is 57.2%. The per-row path is effectively at that baseline: it retains nearly every row, producing high recall (95.1%) but only 6.3% specificity. Blocking is more selective and raises specificity to 23.1%, but lowers recall to 75.5%; its accuracy, F1, and balanced accuracy are all lower than the per-row result. The block path therefore saves calls and prompt tokens but does not improve this classifier's overall quality or latency.

The new response protocol completed all 253 block calls with `finish_reason=stop` and no failed calls, malformed responses, or missing decisions. This confirms the constrained ordered-list protocol worked for this full run.

## Limits

This is one run per mode, in blocked-then-nonblocked order. Restarting the server cleared prefix-cache state between runs, but a single pair does not capture run-to-run variance. The modes also differ in execution shape by design: block prompts contain multiple rows, while standard prompts contain one. The results measure the current end-to-end paths on this host; they do not isolate the cost of changing only the output encoding.

## Artifacts

- [Blocked raw response and block statistics](matched/medec-block-filter-list-no-think-20261102T045936Z.json)
- [Nonblocked raw response and server metric deltas](matched/medec-filter-nonblock-20261102T050238Z.json)
- [Run metadata and dataset checksum](run-metadata.json)
- [Blocked vLLM server log](matched/logs/vllm-server-block-matched.log)
- [Nonblocked vLLM server log](matched/logs/vllm-server-nonblock-matched.log)
- Earlier prompt-mismatched and 10-row smoke-run artifacts are retained under [exploratory](exploratory/), excluded from the table above.
