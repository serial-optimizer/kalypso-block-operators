"""Benchmark a block-oriented MEDEC Filter -> Map pipeline."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
import time
from pathlib import Path

import requests

if __package__:
    from . import scenarios
else:
    import scenarios


DEFAULT_MEDEC_CSV = (
    Path(__file__).resolve().parent
    / "sample_data"
    / "MEDEC-TrainingSet-1000.csv"
)

# BlockMap uses structured JSON with string values. Keep the sentence ID
# textual so the instruction agrees with its output schema.
MEDEC_ERROR_SENTENCE_ID_MAP = (
    "Identify the numbered sentence that contains the medical error. "
    'Return only the sentence ID as a string, for example "3". '
    "Do not include explanations or any other text."
)


def count_rows(path: Path) -> int:
    with path.open(encoding="utf-8", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark a BlockFilter -> BlockMap MEDEC pipeline."
    )

    parser.add_argument(
        "--model-name",
        default=os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8003")),
    )
    parser.add_argument(
        "--filter-block-size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--map-block-size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--ordering-strategy",
        choices=["none", "bm25", "length_weighted_bm25"],
        default="none",
    )
    parser.add_argument(
        "--filter-max-tokens",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--map-max-tokens",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--map-max-retries",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--map-tokens-per-row",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--execution-mode",
        choices=["blocking", "streaming"],
        default="blocking",
        help="Use sequential blocking operators or streaming pipeline stages.",
    )
    parser.add_argument(
        "--boundary-policy",
        choices=["fixed", "always_reform", "threshold_reform"],
        default="fixed",
        help="Boundary policy for the downstream BlockMap stage.",
    )
    parser.add_argument(
        "--reform-threshold",
        type=float,
        default=0.75,
    )
    parser.add_argument(
        "--linger-ms",
        type=float,
        default=10.0,
    )
    parser.add_argument(
        "--experiment-id",
        default="medec_streaming",
        help="Identifier for this experiment configuration.",
    )
    parser.add_argument(
        "--repetition",
        type=int,
        default=1,
        help="Repetition number for this experiment.",
    )
    parser.add_argument(
        "--results-file",
        default="experiments/results/medec_streaming.jsonl",
        help="JSONL file to which successful experiment results are appended.",
    )
    parser.add_argument(
        "--data",
        default=os.environ.get("MEDEC_CSV", str(DEFAULT_MEDEC_CSV)),
    )

    args = parser.parse_args()

    if args.repetition < 1:
        raise ValueError("Repetition must be >= 1")

    if not 0.0 <= args.reform_threshold <= 1.0:
        raise ValueError("Reform threshold must be between 0 and 1")
    if not math.isfinite(args.linger_ms) or args.linger_ms < 0:
        raise ValueError("Linger time must be finite and non-negative")

    if args.filter_block_size < 1 or args.map_block_size < 1:
        raise ValueError("Filter and Map block sizes must be >= 1")
    if args.filter_max_tokens < 1 or args.map_max_tokens < 1:
        raise ValueError("Token limits must be >= 1")
    if args.map_max_retries < 0:
        raise ValueError("Map retries must be >= 0")
    if args.map_tokens_per_row < 1:
        raise ValueError("Map tokens per row must be >= 1")

    data_path = Path(args.data).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"MEDEC CSV does not exist: {data_path}")

    input_rows = count_rows(data_path)
    expected_filter_blocks = (
        input_rows + args.filter_block_size - 1
    ) // args.filter_block_size

    endpoint = (
        f"http://localhost:{args.port}/v1/semantic/query"
    )

    payload = {
        "data_path": str(data_path),
        "ops": [
            {
                "op": "block_filter",
                "args": {
                    "prompt": scenarios.MEDEC_ERROR_FILTER,
                    "block_size": args.filter_block_size,
                    "max_tokens": args.filter_max_tokens,
                    "ordering_strategy": args.ordering_strategy,
                    "streaming": args.execution_mode == "streaming",
                    "boundary_policy": "fixed",
                    "reform_threshold": args.reform_threshold,
                    "linger_ms": args.linger_ms,
                },
            },
            {
                "op": "block_map",
                "args": {
                    "prompt": MEDEC_ERROR_SENTENCE_ID_MAP,
                    "block_size": args.map_block_size,
                    "max_tokens": args.map_max_tokens,
                    "max_retries": args.map_max_retries,
                    "tokens_per_row": args.map_tokens_per_row,
                    "streaming": args.execution_mode == "streaming",
                    "boundary_policy": args.boundary_policy,
                    "reform_threshold": args.reform_threshold,
                    "linger_ms": args.linger_ms,
                },
            },
        ],
        "model_name": args.model_name,
    }

    experiment = {
        "pipeline": "BlockFilter -> BlockMap",
        "model": args.model_name,
        "dataset": str(data_path),
        "input_rows": input_rows,
        "filter_block_size": args.filter_block_size,
        "map_block_size": args.map_block_size,
        "ordering_strategy": args.ordering_strategy,
        "execution_mode": args.execution_mode,
        "map_boundary_policy": args.boundary_policy,
        "reform_threshold": args.reform_threshold,
        "linger_ms": args.linger_ms,
        "filter_max_tokens": args.filter_max_tokens,
        "map_max_tokens": args.map_max_tokens,
        "map_max_retries": args.map_max_retries,
        "map_tokens_per_row": args.map_tokens_per_row,
        "experiment_id": args.experiment_id,
        "repetition": args.repetition,
        "expected_filter_blocks": expected_filter_blocks,
        "endpoint": endpoint,
    }

    print("=== MEDEC Filter -> Map Experiment ===")
    print(json.dumps(experiment, indent=2))
    print("\n=== Query Payload ===")
    print(json.dumps(payload, indent=2))
    print("\nExecuting query...", flush=True)

    started = time.perf_counter()

    response = requests.post(
        endpoint,
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=None,
    )

    elapsed = time.perf_counter() - started
    response.raise_for_status()
    result = response.json()

    summary = {
        **experiment,
        "request_id": result.get("request_id"),
        "num_output_rows": result.get("num_output_rows"),
        "server_latency_sec": result.get("latency_sec"),
        "client_latency_sec": elapsed,
        "execution_stats": result.get("execution_stats", {}),
        "response_keys": sorted(result.keys()),
    }

    # Persist one complete record per successful run.
    results_path = Path(args.results_file).expanduser()
    results_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": args.experiment_id,
        "repetition": args.repetition,
        "experiment": experiment,
        "result": summary,
    }

    with results_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\\n")

    print("\n=== Experiment Result ===")
    print(json.dumps(summary, indent=2))
    print(f"\\nSaved experiment record to: {results_path.resolve()}")
    print("\nStage execution statistics are included in the result above.")


if __name__ == "__main__":
    main()
