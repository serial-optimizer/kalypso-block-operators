import json
import os
import re
import threading
import time
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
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


def _save_failed_attempt(payload: dict, block_execution: bool, elapsed: float, response):
    results_dir = os.environ.get("MEDEC_RESULTS_DIR")
    if not results_dir:
        return
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    failed_path = directory / f"medec-filter-map-map-failed-{stamp}.json"
    failed_path.write_text(
        json.dumps(
            {
                "benchmark": "MEDEC filter_map_map",
                "mode": "block" if block_execution else "tuple",
                "request": payload,
                "client_latency_sec": round(elapsed, 3),
                "status_code": response.status_code,
                "response_text": response.text[:4000],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _is_filter_output(output: dict) -> bool:
    return "SemFilter" in str(output.get("op", ""))


def _is_map_output(output: dict) -> bool:
    return "SemMap" in str(output.get("op", ""))


def _filter_verdict(output: dict) -> bool | None:
    value = output.get("value")
    if isinstance(value, dict):
        value = value.get("passed")
        return value if type(value) is bool else None
    if isinstance(value, str):
        match = re.match(r"\s*(true|false)\b", value, flags=re.IGNORECASE)
        if match:
            return match.group(1).lower() == "true"
    return None


def _summarize_full_benchmark(
    result: dict,
    labels: dict[int, bool],
    elapsed: float,
    expected_map_stages: int,
    input_rows: int,
) -> dict:
    predictions = {}
    map_counts = {}
    parsed_filter_rows = 0
    for row in result.get("results", []):
        row_id = int(row["idx"])
        outputs = row.get("outputs", [])
        for output in outputs:
            if _is_filter_output(output):
                verdict = _filter_verdict(output)
                if verdict is not None:
                    predictions[row_id] = verdict
                    parsed_filter_rows += 1
        map_counts[row_id] = sum(_is_map_output(output) for output in outputs)

    confusion = {"true_positive": 0, "false_positive": 0, "true_negative": 0, "false_negative": 0}
    for row_id, expected in labels.items():
        actual = predictions.get(row_id, False)
        if expected and actual:
            confusion["true_positive"] += 1
        elif expected:
            confusion["false_negative"] += 1
        elif actual:
            confusion["false_positive"] += 1
        else:
            confusion["true_negative"] += 1
    return {
        "client_latency_sec": round(elapsed, 3),
        "server_latency_sec": result.get("latency_sec"),
        "input_rows": input_rows,
        "output_rows": result.get("num_output_rows"),
        "expected_map_stages": expected_map_stages,
        "rows_with_all_maps": sum(
            count >= expected_map_stages for count in map_counts.values()
        ),
        "map_stage_completion_counts": {
            str(stage): sum(count >= stage for count in map_counts.values())
            for stage in range(1, expected_map_stages + 1)
        },
        "rows_with_both_maps": sum(count >= 2 for count in map_counts.values()),
        "parsed_filter_rows": parsed_filter_rows,
        "filter_accuracy": (
            (confusion["true_positive"] + confusion["true_negative"]) / len(labels)
            if labels
            else None
        ),
        "filter_confusion_matrix": confusion,
        "throughput_rows_per_sec": len(labels) / elapsed if elapsed else None,
        "block_stats": result.get("block_stats"),
        "response_keys": sorted(result),
    }


class SemanticQueryBuilder:
    def __init__(
        self,
        data_path: str,
        model_name: str | None = None,
        blocking: bool = False,
        block_execution: bool = False,
        block_limits: dict | None = None,
    ):
        self.data_path = data_path
        self.model_name = model_name
        self.blocking = blocking
        self.block_execution = block_execution
        self.block_limits = block_limits or {}
        self.plan = []

    def sem_filter(
        self,
        prompt: str,
        *,
        cascade: bool = False,
        cascade_model: str | None = None,
        cascade_api_base: str | None = None,
        cascade_max_tokens: int = 8,
        cascade_low_threshold: float | None = None,
        cascade_high_threshold: float | None = None,
    ):
        args = {
            "prompt": prompt,
        }
        if self.block_execution:
            args.update({"execution": "block", "block": self.block_limits})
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

    def sem_map(self, prompt: str):
        args = {"prompt": prompt}
        if self.block_execution:
            args.update({"execution": "block", "block": self.block_limits})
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
            "blocking": self.blocking,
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

        try:
            response.raise_for_status()
        except requests.HTTPError:
            _save_failed_attempt(payload, self.block_execution, elapsed, response)
            print(
                f"Semantic endpoint error ({response.status_code}): "
                f"{response.text[:4000]}",
                flush=True,
            )
            raise
        print(f"Request latency: {elapsed:.3f} seconds")
        return response.json(), elapsed


def main(*, blocking: bool = False):
    model_name, endpoint = parse_query_args()

    medec_csv = os.environ.get("MEDEC_CSV", str(DEFAULT_MEDEC_CSV))
    block_execution = os.environ.get("MEDEC_BLOCK_EXECUTION", "0") == "1"
    workload = os.environ.get("MEDEC_WORKLOAD", "filter_map_map")
    workload_ops = {
        "map": (("map", scenarios.MEDEC_ERROR_SENTENCE_ID_MAP),),
        "map_map": (
            ("map", scenarios.MEDEC_ERROR_SENTENCE_ID_MAP),
            ("map", scenarios.MEDEC_CORRECTED_SENTENCE_MAP),
        ),
        "filter_map": (
            ("filter", scenarios.MEDEC_ERROR_FILTER),
            ("map", scenarios.MEDEC_ERROR_SENTENCE_ID_MAP),
        ),
        "map_filter": (
            ("map", scenarios.MEDEC_ERROR_SENTENCE_ID_MAP),
            ("filter", scenarios.MEDEC_ERROR_FILTER),
        ),
        "filter_map_map": (
            ("filter", scenarios.MEDEC_ERROR_FILTER),
            ("map", scenarios.MEDEC_ERROR_SENTENCE_ID_MAP),
            ("map", scenarios.MEDEC_CORRECTED_SENTENCE_MAP),
        ),
    }
    if workload not in workload_ops:
        raise ValueError(
            "MEDEC_WORKLOAD must be one of: " + ", ".join(workload_ops)
        )
    block_limits = {
        "max_rows": int(os.environ.get("MEDEC_BLOCK_MAX_ROWS", "4")),
        "max_prompt_tokens": int(os.environ.get("MEDEC_BLOCK_MAX_PROMPT_TOKENS", "4096")),
        "max_output_tokens": int(os.environ.get("MEDEC_BLOCK_MAX_OUTPUT_TOKENS", "2048")),
        "concurrency": int(os.environ.get("MEDEC_BLOCK_CONCURRENCY", "4")),
        "queue_capacity": int(os.environ.get("MEDEC_BLOCK_QUEUE_CAPACITY", "4")),
    }

    query = SemanticQueryBuilder(
        medec_csv,
        model_name=model_name,
        blocking=blocking,
        block_execution=block_execution,
        block_limits=block_limits,
    )
    expected_map_stages = 0
    for kind, prompt in workload_ops[workload]:
        if kind == "filter":
            query.sem_filter(prompt)
        else:
            query.sem_map(prompt)
            expected_map_stages += 1

    result, latency = query.execute(endpoint)

    print("\nResponse Summary:")
    print(json.dumps(_response_summary(result), indent=2))
    print(f"\nTotal request time: {latency:.3f} seconds")

    results_dir = os.environ.get("MEDEC_RESULTS_DIR")
    if results_dir:
        with open(medec_csv, newline="", encoding="utf-8") as source:
            records = list(csv.DictReader(source))
        input_rows = len(records)
        labels = (
            {
                index: record["Error Flag"].strip() == "1"
                for index, record in enumerate(records)
            }
            if any(kind == "filter" for kind, _ in workload_ops[workload])
            else {}
        )
        artifact = {
            "benchmark": f"MEDEC {workload}",
            "workload": workload,
            "mode": "block" if block_execution else "tuple",
            "request": query.build(),
            "summary": _summarize_full_benchmark(
                result, labels, latency, expected_map_stages, input_rows
            ),
            "response": result,
        }
        directory = Path(results_dir)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = directory / f"medec-{workload}-{artifact['mode']}-{stamp}.json"
        path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
        print(f"Benchmark artifact: {path}")


if __name__ == "__main__":
    main()
