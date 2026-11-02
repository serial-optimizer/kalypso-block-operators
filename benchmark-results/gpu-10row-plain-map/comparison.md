# Plain-text block map comparison

The tuple and block runs used the same 10-row MEDEC input, Llama 3.2 1B Instruct, and the same RTX 2070 instance (Vast host 154155, instance 58874560). They ran sequentially; vLLM was restarted between modes to clear prefix cache. Server settings were identical: 32,768-token context, four maximum sequences, prefix caching enabled, and Triton attention.

| Mode | End-to-end client latency | Server latency | Rows returned | Filter accuracy | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuple | 7.342 s | 7.332 s | 10 | 0.70 | 1.362 input rows/s |
| Block, plain-text sequence | 4.577 s | 4.569 s | 3 | 0.40 | 2.185 input rows/s |

The block run was about 38% faster than tuple and passed all seven constrained model calls. Block statistics show 8,714 prompt tokens and 90 generated tokens. The line-based regex was accepted by vLLM/XGrammar. The map prompt used a labeled text sequence and the response used plain `row-id: value` lines, with no JSON encoding.

This is not a functionally equivalent comparison: block mode returned only three rows and had lower filter accuracy. The first map returned the values `0`, `1`, and `0`; the correction map repeated those same values instead of producing corrected sentences. Map output validity currently checks row IDs, order, and single-line shape, so these short values pass protocol validation while failing the requested correction task. Accuracy and latency should not be weighed as if both modes completed the same work.

Compared with the prior compact-history block run, which used JSON-encoded map values, this run took 4.577 s versus 53.887 s and generated 90 versus 624 tokens. That 91% lower latency coincided with 86% fewer generated tokens. The prompt input and output protocol both changed, so this experiment cannot isolate which change caused the reduction. Each mode was run once on a 10-row sample; repeat trials and task-correct map values are needed before making a performance claim.

## Artifacts

- Tuple response: `tuple/medec-filter-map-map-tuple-20261102T204517Z.json`
- Block response: `block/medec-filter-map-map-block-20261102T204623Z.json`
- Exact input: `input/MEDEC-10.csv.gz` (decompress before passing it to the client)
- Run settings: `run-metadata.json`
- Sanitized client, server, and install logs: `logs/`

The instance cost was $0.066944 per hour including the 25 GiB disk. It was destroyed after artifact transfer.
