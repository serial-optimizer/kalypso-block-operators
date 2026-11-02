"""Tuple/block Contract NLI workloads for direct semantic join evaluation."""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

import scenarios
from cli_utils import parse_query_args


DATA_ROOT = Path(__file__).resolve().parent / "sample_data"
DEFAULT_CONTRACT_DIR = DATA_ROOT / "contract-nli" / "contracts"
DEFAULT_HYPOTHESIS_DIR = DATA_ROOT / "contract-nli" / "hypotheses"
DEFAULT_RESULTS_DIR = Path("benchmark-results/contract-nli-block-join")
FINAL_PAIR_FILTER = (
    "Does the contract text provide explicit support for the matched hypothesis? "
    "Use both sides of the joined pair."
)


class SemanticQueryBuilder:
    def __init__(
        self,
        data_path: str,
        right_table: str,
        model_name: str | None,
        *,
        block_execution: bool,
        block_limits: dict,
        filter_limits: dict,
        map_limits: dict,
    ):
        self.data_path = data_path
        self.right_table = right_table
        self.model_name = model_name
        self.block_execution = block_execution
        self.block_limits = block_limits
        self.filter_limits = filter_limits
        self.map_limits = map_limits
        self.ops = []

    def sem_filter(self, prompt: str):
        args = {"prompt": prompt}
        if self.block_execution:
            args.update({"execution": "block", "block": self.filter_limits})
        self.ops.append({"op": "sem_filter", "args": args})
        return self

    def sem_join(self, instruction: str):
        args = {"instruction": instruction, "right_table": self.right_table}
        if self.block_execution:
            args.update({"execution": "block", "block": self.block_limits})
        self.ops.append({"op": "join", "args": args})
        return self

    def sem_map(self, prompt: str):
        args = {"prompt": prompt}
        if self.block_execution:
            args.update({"execution": "block", "block": self.map_limits})
        self.ops.append({"op": "sem_map", "args": args})
        return self

    def build(self) -> dict:
        payload = {"data_path": self.data_path, "blocking": False, "ops": self.ops}
        if self.model_name:
            payload["model_name"] = self.model_name
        return payload


def _summary(response: dict, elapsed: float, workload: str) -> dict:
    results = response.get("results", [])
    return {
        "workload": workload,
        "client_latency_seconds": round(elapsed, 3),
        "server_latency_seconds": response.get("latency_sec"),
        "output_rows": response.get("num_output_rows"),
        "rows_with_join_event": sum(
            any(item.get("op") == "SemJoin" for item in row.get("outputs", []))
            for row in results
        ),
        "rows_with_map_event": sum(
            any(item.get("op") == "SemMap" for item in row.get("outputs", []))
            for row in results
        ),
        "block_stats": response.get("block_stats"),
    }


def _write_artifact(directory: Path, artifact: dict, mode: str, workload: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"contract-nli-{workload}-{mode}-{stamp}.json"
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return path


def _limits(prefix: str, defaults: dict) -> dict:
    return {
        key: int(os.environ.get(f"CONTRACT_NLI_{prefix}_{key.upper()}", value))
        for key, value in defaults.items()
    }


def main():
    model_name, endpoint = parse_query_args()
    workload = os.environ.get("CONTRACT_NLI_WORKLOAD", "filter_join_map")
    workloads = {"join", "filter_join_map", "filter_join_filter"}
    if workload not in workloads:
        raise ValueError(
            "CONTRACT_NLI_WORKLOAD must be one of: " + ", ".join(sorted(workloads))
        )
    mode = os.environ.get("CONTRACT_NLI_EXECUTION", "block")
    if mode not in {"block", "tuple"}:
        raise ValueError("CONTRACT_NLI_EXECUTION must be 'block' or 'tuple'")
    block_execution = mode == "block"
    contract_dir = os.environ.get(
        "CONTRACT_NLI_CONTRACT_DIR", str(DEFAULT_CONTRACT_DIR)
    )
    hypothesis_dir = os.environ.get(
        "CONTRACT_NLI_HYPOTHESIS_DIR", str(DEFAULT_HYPOTHESIS_DIR)
    )
    block_limits = _limits(
        "JOIN",
        {
            "max_left_rows": 1,
            "max_right_rows": 8,
            "max_pairs": 64,
            "max_output_rows": 8,
            "max_prompt_tokens": 4096,
            "max_output_tokens": 256,
            "concurrency": 2,
            "queue_capacity": 2,
            "tile_queue_capacity": 2,
        },
    )
    filter_limits = _limits(
        "FILTER", {"max_rows": 4, "max_prompt_tokens": 4096, "max_output_tokens": 1024,
                    "concurrency": 2, "queue_capacity": 2}
    )
    map_limits = _limits(
        "MAP", {"max_rows": 4, "max_prompt_tokens": 4096, "max_output_tokens": 2048,
                 "concurrency": 2, "queue_capacity": 2}
    )
    builder = SemanticQueryBuilder(
        contract_dir,
        hypothesis_dir,
        model_name,
        block_execution=block_execution,
        block_limits=block_limits,
        filter_limits=filter_limits,
        map_limits=map_limits,
    )
    if workload != "join":
        builder.sem_filter(scenarios.CONTRACT_NLI_VALID_CONTRACT)
    builder.sem_join(scenarios.CONTRACT_NLI_ENTAILMENT_JOIN)
    if workload == "filter_join_map":
        builder.sem_map(scenarios.CONTRACT_NLI_EXPLAIN_ENTAILMENT)
    elif workload == "filter_join_filter":
        builder.sem_filter(FINAL_PAIR_FILTER)
    payload = builder.build()
    settings = {
        "execution": mode,
        "workload": workload,
        "block_limits": block_limits if block_execution else None,
        "filter_limits": filter_limits if block_execution else None,
        "map_limits": map_limits if block_execution else None,
        "contract_dir": contract_dir,
        "hypothesis_dir": hypothesis_dir,
    }
    results_dir = Path(
        os.environ.get("CONTRACT_NLI_RESULTS_DIR", str(DEFAULT_RESULTS_DIR))
    )
    print(json.dumps(payload, indent=2), flush=True)
    started = datetime.now(timezone.utc)
    timer = time.perf_counter()
    try:
        response = requests.post(
            endpoint,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=None,
        )
        elapsed = time.perf_counter() - timer
        response.raise_for_status()
        body = response.json()
        artifact = {
            "benchmark": "Contract NLI block join",
            "started_at": started.isoformat(),
            "settings": settings,
            "request": payload,
            "summary": _summary(body, elapsed, workload),
            "response": body,
        }
    except requests.RequestException as exc:
        elapsed = time.perf_counter() - timer
        response = getattr(exc, "response", None)
        artifact = {
            "benchmark": "Contract NLI block join",
            "started_at": started.isoformat(),
            "settings": settings,
            "request": payload,
            "failure": {
                "exception": type(exc).__name__,
                "status_code": getattr(response, "status_code", None),
                "response_text": response.text[:4000] if response is not None else None,
                "client_latency_seconds": round(elapsed, 3),
            },
        }
        path = _write_artifact(results_dir, artifact, mode, workload)
        print(f"Saved failed attempt: {path}", flush=True)
        raise

    path = _write_artifact(results_dir, artifact, mode, workload)
    print(json.dumps(artifact["summary"], indent=2), flush=True)
    print(f"Saved benchmark artifact: {path}", flush=True)


if __name__ == "__main__":
    main()
