# Block map prompt-history comparison

The tuple and updated block runs used the same 10-row MEDEC input, Llama 3.2 1B Instruct, and the same RTX 2070 instance (Vast host 154155, instance 58868436). They ran sequentially; vLLM was restarted between modes to clear prefix cache. Server settings were identical: 32,768-token context, four maximum sequences, prefix caching enabled, and Triton attention.

| Mode | End-to-end client latency | Server latency | Rows returned | Filter accuracy | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuple | 7.064 s | 7.055 s | 10 | 0.70 | 1.416 input rows/s |
| Block, compact map inputs | 53.887 s | 53.878 s | 3 | 0.40 | 0.186 input rows/s |

The block prompts now contain original source messages and prior map instruction/value pairs. They omit the accumulated operation transcript. For this `filter_map_map` workload, block mode made seven calls (three filter, two first-map, two second-map) and generated 624 tokens. The earlier full-history block run on the same RTX 2070 host took 95.172 seconds and generated 987 tokens. The updated run was about 43% faster than that block run, with about 37% fewer generated tokens. Prompt tokens changed from 9,526 to 9,189.

Block mode still took about 7.6 times as long as the tuple run, and this is not a functionally equivalent latency-only comparison: it returned only three rows, with 0.40 filter accuracy versus tuple's 0.70. The block map values also remain semantically wrong. For example, the sentence-ID map returned the first sentence of the report instead of an integer, and the correction map repeated that sentence rather than correcting it. The grammar constrains row IDs and string encoding, not the meaning of the mapped value. The prompt change reduced verbosity but did not resolve map quality.

The block stats report 42.84 seconds for the first map stage and 31.54 seconds for the correction stage; these stage request-wall values overlap in the pipeline and should not be added to estimate end-to-end latency. The measured end-to-end latency is 53.887 seconds.

## Artifacts

- Tuple response: `tuple/medec-filter-map-map-tuple-20261102T195142Z.json`
- Updated block response: `block/medec-filter-map-map-block-20261102T195342Z.json`
- Earlier full-history block response: `../gpu-10row-matched/block/medec-filter-map-map-block-20261102T191111Z.json`
- Client, server, dependency, editable-install, and compiler-install logs: `../../logs/gpu-10row-remap-comparison/`

The GPU cost was about $0.066944/hour including the 25 GiB disk. The instance was destroyed after artifact transfer.
