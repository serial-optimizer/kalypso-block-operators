"""Run one experiment cell against a running Kalypso server (stdlib + requests).

A cell is {"cell_id", "data", "ops", "block" (None = Kalypso per-row), ...}.
Measured per cell:
  latency_sec        client wall clock of the /v1/semantic/query call
  metrics            deltas of vLLM counters over the cell: requests, prompt
                     and generated tokens, prefix-cache queries and hits
  peak_kv_usage      max of vllm:kv_cache_usage_perc sampled every 0.1 s
  response           the server's answer (prompts stripped from per-row results)
"""

import re
import threading
import time

import requests

COUNTERS = {
    "requests": r"^vllm:request_success_total",
    "prompt_tokens": r"^vllm:prompt_tokens_total",
    "generation_tokens": r"^vllm:generation_tokens_total",
    "prefix_cache_queries": r"^vllm:prefix_cache_queries_total",
    "prefix_cache_hits": r"^vllm:prefix_cache_hits_total",
}
KV_GAUGE = r"^vllm:(gpu_)?kv_cache_usage_perc"


def read_metrics(base):
    text = requests.get(f"{base}/metrics", timeout=10).text
    out = {k: 0.0 for k in COUNTERS}
    kv = None
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_part, _, val = line.rpartition(" ")
        try:
            v = float(val)
        except ValueError:
            continue
        for k, pat in COUNTERS.items():
            if re.match(pat, name_part):
                out[k] += v
        if re.match(KV_GAUGE, name_part):
            kv = max(kv or 0.0, v)
    return out, kv


def kv_capacity(base):
    try:
        return requests.get(f"{base}/v1/semantic/scheduler_state", timeout=10).json()
    except Exception as e:  # pragma: no cover
        return {"error": str(e)}


class KVSampler(threading.Thread):
    def __init__(self, base, period=0.1):
        super().__init__(daemon=True)
        self.base, self.period = base, period
        self.peak = 0.0
        self.samples = []
        self.stop_ev = threading.Event()
        self.t0 = time.time()

    def run(self):
        while not self.stop_ev.is_set():
            try:
                _, kv = read_metrics(self.base)
                if kv is not None:
                    self.peak = max(self.peak, kv)
                    self.samples.append((round(time.time() - self.t0, 2), kv))
            except Exception:
                pass
            self.stop_ev.wait(self.period)


def _trim(resp):
    if not isinstance(resp, dict):
        return resp
    if "results" in resp:
        resp["results"] = [
            {"idx": r.get("idx"), "right_idx": r.get("right_idx"),
             "outputs": [o.get("value") for o in r.get("outputs", [])]}
            for r in resp["results"]
        ]
    return resp


def run_cell(base, cell, timeout=7200):
    rec = {"cell_id": cell["cell_id"], "cell": cell, "ok": False}
    try:
        requests.post(f"{base}/reset_prefix_cache", timeout=60)
    except Exception as e:
        rec["reset_error"] = str(e)
    payload = {"data_path": cell["data"], "ops": cell["ops"]}
    if cell.get("block") is not None:
        payload["block"] = cell["block"]
    before, _ = read_metrics(base)
    sampler = KVSampler(base)
    sampler.start()
    t0 = time.time()
    try:
        r = requests.post(f"{base}/v1/semantic/query", json=payload, timeout=timeout)
        rec["latency_sec"] = time.time() - t0
        if r.status_code >= 400:
            rec["error"] = f"HTTP {r.status_code}: {r.text[:2000]}"
        else:
            resp = r.json()
            rec["response"] = _trim(resp)
            rec["num_output_rows"] = resp.get("num_output_rows")
            rec["server_latency_sec"] = resp.get("latency_sec")
            if "trace" in resp:
                rec["summary"] = resp["trace"]["summary"]
            rec["ok"] = True
    except Exception as e:
        rec["latency_sec"] = time.time() - t0
        rec["error"] = repr(e)
    finally:
        sampler.stop_ev.set()
        sampler.join(timeout=2)
    after, _ = read_metrics(base)
    rec["metrics"] = {k: after[k] - before[k] for k in COUNTERS}
    q = rec["metrics"]["prefix_cache_queries"]
    rec["metrics"]["prefix_cache_hit_rate"] = (rec["metrics"]["prefix_cache_hits"] / q) if q else None
    rec["peak_kv_usage"] = sampler.peak
    rec["kv_samples"] = sampler.samples[:: max(1, len(sampler.samples) // 400)]
    return rec


# ------------------------------------------------------------------ smoke

MEDEC16 = "/data/medec/medec_n16_sel50.csv"
FILTER = ("This clinical note may contain one deliberately injected medical error in one "
          "numbered sentence (wrong diagnosis, drug, test, or clinical fact). Is there a "
          "medical error in the note?")


def smoke_cells():
    f = {"op": "sem_filter", "args": {"prompt": FILTER}}
    fb = {"op": "sem_filter", "args": {"prompt": FILTER, "block_size": 4}}
    return [
        {"cell_id": "smoke_rowwise", "data": MEDEC16, "ops": [f], "block": None},
        {"cell_id": "smoke_block4", "data": MEDEC16, "ops": [fb], "block": {"policy": "fixed"}},
        {"cell_id": "smoke_block4_text", "data": MEDEC16, "ops": [fb],
         "block": {"policy": "always", "output_mode": "text"}},
    ]


def warmup(base):
    c = smoke_cells()[1]
    c = dict(c, cell_id="warmup")
    run_cell(base, c)
