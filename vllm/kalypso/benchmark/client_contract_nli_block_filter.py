"""Run a Contract-NLI block-filter workload against a local semantic server."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

from scenarios import CONTRACT_NLI_VALID_CONTRACT


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "sample_data/contract-nli/contracts"
DEFAULT_ENDPOINT = "http://localhost:8003/v1/semantic/query"
DEFAULT_MODEL_NAME = "meta-llama/Llama-3.3-70B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-rows", type=int, default=2)
    parser.add_argument("--max-prompt-tokens", type=int, default=8192)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--queue-capacity", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=900)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = {
        "model_name": args.model_name,
        "data_path": str(args.data_path),
        "ops": [
            {
                "op": "sem_filter",
                "args": {
                    "prompt": CONTRACT_NLI_VALID_CONTRACT,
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
    print("Request:")
    print(json.dumps(payload, indent=2))
    started = time.perf_counter()
    response = requests.post(
        args.endpoint,
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=args.timeout,
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    result = response.json()
    print(f"\nRequest latency: {elapsed:.3f} seconds")
    print("Response summary:")
    print(
        json.dumps(
            {
                "request_id": result.get("request_id"),
                "model_name": result.get("model_name"),
                "num_output_rows": result.get("num_output_rows"),
                "latency_sec": result.get("latency_sec"),
                "block_stats": result.get("block_stats"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
