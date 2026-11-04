"""Read vLLM's Prometheus /metrics and diff two snapshots.

A run's engine-side timing is the difference between a snapshot taken before
it and one taken after it (the server must be otherwise idle):

    before = snapshot(base)
    ... run ...
    delta = diff(before, snapshot(base))
    delta["prefill_s"], delta["decode_s"], delta["queue_s"], ...

Times are summed over the run's requests (vLLM records one value per request),
so prefill_s is the total time requests spent in prefill, not wall time.
"""
import re

import requests

# Histogram name -> short key. Each yields <key> (sum) and <key>_n (count).
HISTOGRAMS = {
    "vllm:request_prefill_time_seconds": "prefill_s",
    "vllm:request_decode_time_seconds": "decode_s",
    "vllm:request_queue_time_seconds": "queue_s",
    "vllm:request_inference_time_seconds": "inference_s",
    "vllm:time_to_first_token_seconds": "ttft_s",
    "vllm:e2e_request_latency_seconds": "e2e_s",
    "vllm:request_prefill_kv_computed_tokens": "kv_computed_tokens",
}
COUNTERS = {
    "vllm:prompt_tokens_total": "prompt_tokens",
    "vllm:prompt_tokens_cached_total": "cached_tokens",
    "vllm:generation_tokens_total": "generation_tokens",
    "vllm:num_preemptions_total": "preemptions",
    "vllm:request_success_total": "requests_done",
}

_LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)$')


def snapshot(base, timeout=10):
    """Return {key: value} summed over label sets, for the metrics above."""
    out = {}
    for line in requests.get(f"{base}/metrics", timeout=timeout).text.splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        name, value = m.group(1), float(m.group(3))
        key = None
        for h, short in HISTOGRAMS.items():
            if name == h + "_sum":
                key = short
            elif name == h + "_count":
                key = short + "_n"
        if name in COUNTERS:
            key = COUNTERS[name]
        if key:
            out[key] = out.get(key, 0.0) + value
    return out


def diff(before, after):
    """after - before, rounded; keys missing from either side count as 0."""
    keys = set(before) | set(after)
    return {k: round(after.get(k, 0.0) - before.get(k, 0.0), 4) for k in sorted(keys)}
