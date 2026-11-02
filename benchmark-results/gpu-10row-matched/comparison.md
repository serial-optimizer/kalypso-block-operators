# Matched 10-row GPU comparison

Both runs used the same 10-row MEDEC input, `meta-llama/Llama-3.2-1B-Instruct`, and the same Vast.ai instance (RTX 2070, host 154155, instance 58864819). The runs were sequential. vLLM was restarted between them to clear its prefix cache. The server used the same settings for both runs, including a 32,768-token context and four maximum sequences.

| Mode | Client latency | Server latency | Rows returned | Filter accuracy | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuple (non-blocked) | 7.386 s | 7.378 s | 10 | 0.70 | 1.354 input rows/s |
| Block | 95.172 s | 95.165 s | 3 | 0.40 | 0.105 input rows/s |

The block run took about 12.9 times as long and returned fewer rows. Its block statistics confirm that it exercised `BlockFilter` and two `BlockMap` operators: seven model calls completed, with 9,526 prompt tokens and 987 generated tokens. The request specified `execution: block` on all three operations with `max_rows=4`, `max_prompt_tokens=4096`, `max_output_tokens=16384`, and concurrency/queue capacity of four. The response's top-level `blocking: false` is a separate request flag; it does not indicate tuple execution.

These results do **not** establish a valid latency-only comparison. The block output is not semantically equivalent to the tuple output: only three of ten input rows were returned, filter accuracy was lower, and the saved block results show the map operators returning the full numbered note instead of the requested sentence ID and corrected sentence. The latency regression is real for this run, but it should not be attributed to block scheduling alone until this output behavior is fixed and remeasured. The two modes also produced different filter predictions, so accuracy is not controlled.

## Artifacts

- Tuple response: `tuple/medec-filter-map-map-tuple-20261102T190828Z.json`
- Block response: `block/medec-filter-map-map-block-20261102T191111Z.json`
- Client and server logs: `../../logs/gpu-10row-matched/`

The instance cost was $0.066944 per hour including its 25 GiB disk. It was destroyed after the artifacts were copied back.
