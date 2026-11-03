import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import requests

import scenarios
from cli_utils import parse_query_args


DEFAULT_MEDEC_CSV = (
    Path(__file__).resolve().parent
    / "sample_data"
    / "MEDEC-TrainingSet-1000.csv"
)
DEFAULT_CASCADE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_CASCADE_API_BASE = "http://localhost:8006/v1"
DEFAULT_CASCADE_LOW_THRESHOLD = 0.5
DEFAULT_CASCADE_HIGH_THRESHOLD = 1.0
TIMER_INTERVAL_SECONDS = int(os.environ.get("QLLM_TIMER_INTERVAL_SECONDS", "60"))


def _response_summary(result: dict) -> dict:
    return {
        "request_id": result.get("request_id"),
        "predicate_result": result.get("predicate_result"),
        "num_output_rows": result.get("num_output_rows"),
        "latency_sec": result.get("latency_sec"),
        "response_keys": sorted(result.keys()),
    }


@contextmanager
def request_timer(label: str, interval_seconds: int = TIMER_INTERVAL_SECONDS):
    start = time.perf_counter()
    stop_event = threading.Event()

    def log_elapsed():
        while not stop_event.wait(interval_seconds):
            elapsed = time.perf_counter() - start
            print(f"  TIMER: {label} still running ({elapsed:.0f}s)", flush=True)

    timer_thread = threading.Thread(target=log_elapsed, daemon=True)
    timer_thread.start()
    try:
        yield
    finally:
        stop_event.set()
        timer_thread.join(timeout=1)


def _results_head(result: dict, limit: int = 5):
    rows = result.get("results")
    if not isinstance(rows, list):
        return result
    return rows[:limit]


def _check_cascade_server(api_base: str):
    models_url = f"{api_base.rstrip('/')}/models"
    try:
        response = requests.get(models_url, timeout=10)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Cascade vLLM server is not reachable at {models_url}") from exc


class SemanticQueryBuilder:
    def __init__(self, data_path: str, model_name: str | None = None):
        self.data_path = data_path
        self.model_name = model_name
        self.plan = []

    def sem_filter(
        self,
        prompt: str,
        *,
        max_tokens: int = 8,
        cascade: bool = False,
        cascade_model: str | None = None,
        cascade_api_base: str | None = None,
        cascade_max_tokens: int = 8,
        cascade_low_threshold: float | None = None,
        cascade_high_threshold: float | None = None,
        block_size: int | None = None,
        **options,
    ):
        args = {
            "prompt": prompt,
            "max_tokens": max_tokens,
        }
        # Further per-operator options, passed through to parse_ops
        # (BLOCK_OPERATORS.md): for a block filter
        # answer_format ("select" or M1's "keys"), reform ("cost", "never",
        # "always" or a threshold), max_block_tokens; for the per-row filter the
        # opt-in baselines strict_parse and layout ("condition_first", §11).
        args.update({key: value for key, value in options.items() if value is not None})
        # block_size=k runs the filter as a block filter: k rows per LLM
        # call, one boolean each (BLOCK_OPERATORS.md, M1 decisions).
        # block_size=1 is the block format with one row per call; leaving it
        # out runs Kalypso's per-row filter.
        if block_size is not None:
            args["block_size"] = block_size
        if cascade:
            args.update({
                "cascade": True,
                "cascade_model": cascade_model or DEFAULT_CASCADE_MODEL,
                "cascade_api_base": cascade_api_base or DEFAULT_CASCADE_API_BASE,
                "cascade_max_tokens": cascade_max_tokens,
                "cascade_low_threshold": (
                    cascade_low_threshold
                    if cascade_low_threshold is not None
                    else DEFAULT_CASCADE_LOW_THRESHOLD
                ),
                "cascade_high_threshold": (
                    cascade_high_threshold
                    if cascade_high_threshold is not None
                    else DEFAULT_CASCADE_HIGH_THRESHOLD
                ),
            })

        self.plan.append(
            {
                "op": "sem_filter",
                "args": args,
            }
        )
        return self

    def sem_map(self, prompt: str, *, block_size: int | None = None, **options):
        # block_size=k runs the map as a block map; further options as for
        # sem_filter (answer_tokens_per_row, reform, max_block_tokens, layout).
        args = {"prompt": prompt}
        if block_size is not None:
            args["block_size"] = block_size
        args.update({key: value for key, value in options.items() if value is not None})
        self.plan.append(
            {
                "op": "sem_map",
                "args": args,
            }
        )
        return self

    def build(self) -> dict:
        payload = {
            "data_path": self.data_path,
            "ops": self.plan,
        }
        if self.model_name is not None:
            payload["model_name"] = self.model_name
        return payload

    def execute(self, endpoint: str):
        payload = self.build()
        print(json.dumps(payload, indent=2))

        start = time.perf_counter()
        with request_timer("QLLM request"):
            response = requests.post(
                endpoint,
                json=payload,
                headers={"Content-Type": "application/json"},
            )
        elapsed = time.perf_counter() - start

        response.raise_for_status()
        print(f"Request latency: {elapsed:.3f} seconds")
        return response.json(), elapsed


if __name__ == "__main__":
    model_name, endpoint = parse_query_args()

    medec_csv = os.environ.get("MEDEC_CSV", str(DEFAULT_MEDEC_CSV))
    filter_only = os.environ.get("MEDEC_FILTER_ONLY", "0") == "1"
    # MEDEC_BLOCK_SIZE=k runs the filter as a block filter; unset = Kalypso's per-row filter.
    # MEDEC_MAP_BLOCK_SIZE=k runs both maps as block maps (BLOCK_OPERATORS.md §3).
    # MEDEC_REFORM: cost (default) | never | always | a threshold in [0, 1].
    # MEDEC_ANSWER_FORMAT=keys reproduces M1's block filter format.
    # MEDEC_STRICT_PARSE=1, MEDEC_LAYOUT=condition_first: per-row baselines (§11).
    def env_int(name):
        value = os.environ.get(name)
        return int(value) if value else None

    reform = os.environ.get("MEDEC_REFORM")
    if reform not in (None, "cost", "never", "always"):
        reform = float(reform)
    map_block_size = env_int("MEDEC_MAP_BLOCK_SIZE")
    layout = os.environ.get("MEDEC_LAYOUT")

    query = (
        SemanticQueryBuilder(medec_csv, model_name=model_name)
        .sem_filter(
            scenarios.MEDEC_ERROR_FILTER,
            max_tokens=128,
            block_size=env_int("MEDEC_BLOCK_SIZE"),
            answer_format=os.environ.get("MEDEC_ANSWER_FORMAT"),
            reform=reform,
            strict_parse=(os.environ.get("MEDEC_STRICT_PARSE") == "1") or None,
            layout=layout,
        )
        # Answer budgets per row 12 for a sentence ID,
        # 128 for a rewritten sentence.
        .sem_map(scenarios.MEDEC_ERROR_SENTENCE_ID_MAP, block_size=map_block_size,
                 answer_tokens_per_row=12 if map_block_size else None,
                 reform=reform, layout=layout)
        .sem_map(scenarios.MEDEC_CORRECTED_SENTENCE_MAP, block_size=map_block_size,
                 answer_tokens_per_row=128 if map_block_size else None,
                 reform=reform, layout=layout)
    )

    result, latency = query.execute(endpoint)

    print("\nResponse Summary:")
    print(json.dumps(_response_summary(result), indent=2))
    print(f"\nTotal request time: {latency:.3f} seconds")
