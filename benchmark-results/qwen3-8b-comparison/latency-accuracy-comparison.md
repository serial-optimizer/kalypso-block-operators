# Full MEDEC latency and quality comparison

Run date: 2026-11-02. Both successful runs used Qwen3-8B, all 1,000 MEDEC rows, the same RTX 4000 Ada instance, the same vLLM server, and the same filter task. The ordinary path used `blocking=false`; the block path used four rows per request, concurrency 2, and XGrammar JSON-schema output.

## Results

| Metric | Standard nonblocked pipeline | Block filter |
| --- | ---: | ---: |
| End-to-end client latency | 179.207 s | 414.697 s |
| Server query latency | 179.142 s | 414.671 s |
| Input rows | 1000 | 1000 |
| Rows retained by filter | 944 | 379 |
| LLM calls completed | 1000 | 253 |
| Prompt tokens | 649,930 | 514,178 |
| Generated tokens | 6,000 | 12,408 |
| Accuracy | 57.2% | 51.3% |
| TP / FP / TN / FN | 544 / 400 / 28 / 28 | 232 / 147 / 281 / 340 |
| Precision / F1 | 57.6% / 71.8% | 61.2% / 48.8% |
| Recall / specificity | 95.1% / 6.5% | 40.6% / 65.7% |
| Balanced accuracy | 50.8% | 53.1% |

The nonblocked run took **2.31× less time** than block execution (235.5 seconds saved, or 56.8% lower latency). Throughput was 5.58 rows/s nonblocked and 2.41 rows/s blocked.

## Interpretation

- Block execution cut LLM calls by **74.7%** and prompt tokens by **20.9%**. It nevertheless took 2.31× longer end to end.
- The block JSON responses generated **106.8% more tokens** (12,408 vs. 6,000). The server query metrics attribute 483.5 aggregate seconds to nonblocked decode and 694.5 to block decode. The saved prefill work did not offset the extra JSON generation.
- Nonblocked accuracy, **57.2%**, equals the dataset's majority-class baseline. It retained 944 rows, so it classified nearly everything as an error: recall was 95.1%, but specificity was only 6.5%.
- Block accuracy was 51.3%. It retained 379 rows and was more selective: specificity was 65.7%, but recall fell to 40.6%. Its balanced accuracy was slightly higher (53.1% vs. 50.8%), while its raw accuracy, recall, and F1 were lower. Neither path is a strong classifier in this run.
- The ordinary path uses one short TRUE/FALSE answer per row. The block path emits row IDs plus Boolean decisions, so each row costs more generated tokens. This is a significant part of the current latency result; reducing calls alone did not make the block path faster.

## Measurement limits

This is one run per mode, not a repeated benchmark distribution. Both modes used the same instance and warmed server, but the ordinary path ran first. The ordinary prompt includes Qwen3's `/no_think` control because legacy `SemFilter` caps output at 8 tokens; without it, Qwen3 spent the token limit thinking and returned truncated answers. The block path instead uses schema-constrained JSON. Thus, this evaluates the actual working paths, not only the scheduler difference. The server's `inference_time_seconds` is aggregate model work across concurrent calls; the end-to-end `latency_sec` values are the wall-clock comparison.

## Artifacts

- Standard nonblocked response: [medec-filter-nonblock-20261102T041651Z.json](../qwen3-8b-nonblock/medec-filter-nonblock-20261102T041651Z.json)
- Same-host block response: [medec-block-filter-20261102T042406Z.json](../qwen3-8b-block-samehost/medec-block-filter-20261102T042406Z.json)
- Server log: [vllm-server.log](logs/vllm-server.log)
- Discarded thinking-mode attempt: [discarded-thinking-mode-attempt.json](discarded-thinking-mode-attempt.json)
