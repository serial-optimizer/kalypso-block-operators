# Full MEDEC comparison with concurrency matched at four

Run date: 2026-11-02. Both modes used the same 1,000-row MEDEC CSV, Llama 3.2 1B Instruct, task prompt, RTX 3060 host, and vLLM server configuration. The block filter used four rows per request, `concurrency=4`, and `queue_capacity=4`; vLLM used `max_num_seqs=4`. The server was restarted between modes to clear prefix-cache state. Each mode ran once, with server startup excluded from request latency.

## Results

| Metric | Standard per-row filter | Block filter, list output |
| --- | ---: | ---: |
| End-to-end client latency | 70.905 s | 58.539 s |
| Server query latency | 70.853 s | 58.518 s |
| Throughput | 14.10 rows/s | 17.08 rows/s |
| Input rows | 1,000 | 1,000 |
| Rows retained | 982 (98.2%) | 362 (36.2%) |
| LLM calls completed | 1,000 | 251 |
| Prompt tokens | 647,144 | 497,221 |
| Generated tokens | 7,224 | 5,044 |
| Accuracy | 57.4% | 46.4% |
| TP / FP / TN / FN | 564 / 418 / 10 / 8 | 199 / 163 / 265 / 373 |

## Latency interpretation

With the block executor concurrency raised from two to four, the blocked run was **12.4 seconds faster** (17.4% lower latency) than the per-row run. Its throughput was 21.2% higher. This reverses the previous Qwen3-8B result, where block concurrency was limited to two and blocking was slower. The current block stats show a queue peak of four; server logs show up to four active model requests for the block run and three for the per-row run, so the concurrency levels were close but not identical.

Blocking also cut prompt tokens by 23.1% and generated tokens by 30.2%, while reducing calls by 74.9%. These reductions coincide with the latency gain. This run does not isolate which reduction caused how much of the improvement, and a single run per mode does not establish a stable performance distribution.

Accuracy was lower in block mode (46.4% versus 57.4%). Since this experiment is focused on latency, treat that as a quality caveat rather than the optimization target. The response protocol completed all 251 block calls with `finish_reason=stop` and no failed calls.

## Run limits and artifacts

The instance used a half-share RTX 3060 with 12 GiB reported VRAM. Both modes ran on that same shared GPU, but contention from other users may affect absolute latency. The engine observed peak running requests of four for block mode and three for standard mode despite both using a server `max_num_seqs` of four. This is a close concurrency match, not an exact per-mode execution trace match.

- [Blocked raw response and stats](matched/medec-block-20261102T053034Z.json)
- [Nonblocked raw response and metrics](matched/medec-nonblock-20261102T053225Z.json)
- [Run metadata and dataset checksum](run-metadata.json)
- [Blocked server log](matched/logs/vllm-server-block.log)
- [Nonblocked server log](matched/logs/vllm-server-nonblock.log)
