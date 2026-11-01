"""Run the MEDEC medical-error filter as one block semantic filter."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from scenarios import MEDEC_ERROR_FILTER


DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "sample_data/MEDEC-TrainingSet-1000.csv"
DEFAULT_ENDPOINT = "http://localhost:8003/v1/semantic/query"
DEFAULT_MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
DEFAULT_RESULTS_DIR = Path("benchmark-results")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--max-rows", type=int, default=4)
    parser.add_argument("--max-prompt-tokens", type=int, default=3072)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--queue-capacity", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=3600)
    return parser.parse_args()


def load_labels(data_path: Path) -> dict[int, bool]:
    with data_path.open(newline="", encoding="utf-8") as source:
        rows = csv.DictReader(source)
        return {
            index: row["Error Flag"].strip() == "1"
            for index, row in enumerate(rows)
        }


def summarize(response: dict, labels: dict[int, bool], elapsed: float) -> dict:
    predicted = {}
    for row in response.get("results", []):
        row_id = int(row["idx"])
        passed = any(
            output.get("op") == "SemFilter"
            and output.get("value", {}).get("passed") is True
            for output in row.get("outputs", [])
        )
        predicted[row_id] = passed

    true_positive = false_positive = true_negative = false_negative = 0
    for row_id, expected in labels.items():
        actual = predicted.get(row_id, False)
        if expected and actual:
            true_positive += 1
        elif expected:
            false_negative += 1
        elif actual:
            false_positive += 1
        else:
            true_negative += 1

    correct = true_positive + true_negative
    return {
        "request_id": response.get("request_id"),
        "model_name": response.get("model_name"),
        "input_rows": len(labels),
        "output_rows": response.get("num_output_rows"),
        "latency_sec": response.get("latency_sec", elapsed),
        "client_elapsed_sec": round(elapsed, 3),
        "accuracy": correct / len(labels) if labels else None,
        "confusion_matrix": {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "true_negative": true_negative,
            "false_negative": false_negative,
        },
        "block_stats": response.get("block_stats"),
    }


def main() -> None:
    args = parse_args()
    payload = {
        "model_name": args.model_name,
        "data_path": str(args.data_path),
        "ops": [
            {
                "op": "sem_filter",
                "args": {
                    "prompt": MEDEC_ERROR_FILTER,
                    "execution": "block",
                    "block": {
                        "max_rows": args.max_rows,
                        "max_prompt_tokens": args.max_prompt_tokens,
                        "max_output_tokens": args.max_output_tokens,
                        "concurrency": args.concurrency,
                        "queue_capacity": args.queue_capacity,
                    },
                },
            }
        ],
    }

    started = time.perf_counter()
    response = requests.post(
        args.endpoint,
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=args.timeout,
    )
    elapsed = time.perf_counter() - started
    try:
        response.raise_for_status()
    except requests.HTTPError:
        print(
            f"Semantic endpoint error ({response.status_code}): "
            f"{response.text[:4000]}",
            flush=True,
        )
        raise
    result = response.json()
    summary = summarize(result, load_labels(args.data_path), elapsed)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = args.results_dir / f"medec-block-filter-{stamp}.json"
    artifact = {
        "benchmark": "MEDEC block filter only",
        "request": payload,
        "summary": summary,
        "response": result,
    }
    output_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"result_file": str(output_path), **summary}, indent=2))


if __name__ == "__main__":
    main()
