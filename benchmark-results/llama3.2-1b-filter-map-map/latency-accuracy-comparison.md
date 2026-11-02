# MEDEC filter_map_map: tuple vs block

## Status

The tuple baseline completed on all 1,000 rows. Two four-row block attempts failed strict output validation at block `b3`, so there is no valid full-query block latency, throughput, or accuracy result yet. Failed attempts are preserved under `raw/`.

## Tuple baseline

| Measure | Tuple result |
| --- | ---: |
| End-to-end client latency | 208.039 s |
| Server latency | 207.88 s |
| Inputs | 1,000 |
| Returned rows | 985 |
| Rows with both map outputs | 985 |
| Filter accuracy | 57.3% |
| Prompt tokens | 1,835,779 |
| Computed prefill tokens | 726,771 |
| Reused prefix tokens | 1,109,008 |
| Generated tokens | 47,181 |
| Model calls | approximately 2,994 |
| Aggregate engine inference time | 809.1 s |
| Engine decode / prefill time | 668.4 s / 140.7 s |
| Decode / prefill token rate | 70.6 / 5,165 tokens/s |

The call count is 1,000 filter calls plus two map calls for each of 985 returned rows, plus 24 observed tuple map length retries. The 1B model returned free-form filter values; accuracy was calculated from their leading TRUE/FALSE verdict, with filtered-out rows treated as negative.

## Failed block attempts

Both used the same four-row blocks, concurrency four, queue capacity four, model, dataset, server settings, and fresh vLLM process. The 2,048 output-token cap failed after 662.7 s with 9,344 generated tokens recorded. The 4,096 cap failed after 1,259.9 s with 17,513 generated tokens recorded. Both failures were `finish_reason="length"` for block `b3`; the block pipeline correctly returned HTTP 502 instead of partial results. These elapsed times are failure durations, not valid benchmark latency measurements.

The 2,048-cap attempt reported 78,450 prompt tokens and 9,344 generated tokens before failure. The 4,096-cap attempt reported 103,791 prompt tokens and 17,513 generated tokens before failure. The 4,096 cap did not resolve the repeated long output at `b3`.

During block decoding the EngineCore saturated approximately one CPU core while GPU utilization was observed at about 4%; vLLM reported roughly 13–16 generation tokens/s. This points to CPU-side constrained-decoding/request handling as a likely bottleneck on this low-cost host, but the failed runs do not establish a complete latency comparison.

## Configuration and artifacts

The host was an RTX 2070 Super with 8 GiB VRAM at about $0.0794/hour. Both modes used Llama 3.2 1B Instruct, vLLM `max_model_len=16384`, `max_num_seqs=4`, Triton attention, and prefix caching. See [run metadata](run-metadata.json) and [raw artifacts](raw/).

## 16,384-token retry on RTX A2000

The tuple baseline was rerun on the same RTX A2000 host and server settings as
the block attempt. It completed in 209.0 seconds on all 1,000 inputs, returned
985 rows, and reached 57.3% filter accuracy. Its full response is saved under
[`raw/round-16384/tuple`](raw/round-16384/tuple/).

The block attempt used four-row blocks, concurrency four, a 16,384-token
whole-block output cap, and a 32K context window. It returned HTTP 502 after
2,894.8 seconds (48.2 minutes). Strict validation rejected length-terminated
output; vLLM recorded two `finish_reason=length` requests when the endpoint
failed and three after sibling requests drained. The run processed 274,325
prompt tokens and 66,882 generated tokens before the endpoint returned the
error. It did not return any partial rows, so there is no block accuracy or
valid latency result. The failure duration was about 13.9 times the successful
tuple duration, but this is not a valid latency comparison.

This attempt did not need more VRAM: the 12 GiB RTX A2000 completed the 32K
server startup and kept KV-cache usage well below capacity. The limit remained
length-terminated block output. The SSH session reset while the request was
running, and the client printed its HTTP error before persisting its failure
artifact; the server logs and query work metrics were retained, but the exact
HTTP response body was not. The client now saves a failed response before
printing it. See [round metadata and failure record](raw/round-16384/).
