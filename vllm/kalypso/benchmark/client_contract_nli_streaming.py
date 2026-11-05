"""Streaming BlockFilter -> BlockJoin -> BlockMap ContractNLI benchmark."""

import argparse
import json
import os
import time
from pathlib import Path

import requests

if __package__:
    from . import scenarios
else:
    import scenarios


DATA_ROOT = Path(__file__).resolve().parent / "sample_data"
DEFAULT_CONTRACT_DIR = DATA_ROOT / "contract-nli" / "contracts"
DEFAULT_HYPOTHESIS_DIR = DATA_ROOT / "contract-nli" / "hypotheses"


def count_files(directory: Path) -> int:
    return sum(1 for path in directory.iterdir() if path.is_file())


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark streaming ContractNLI Filter -> Join -> Map."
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
        "--contract-dir",
        default=os.environ.get(
            "CONTRACT_NLI_CONTRACT_DIR", str(DEFAULT_CONTRACT_DIR)
        ),
    )
    parser.add_argument(
        "--hypothesis-dir",
        default=os.environ.get(
            "CONTRACT_NLI_HYPOTHESIS_DIR", str(DEFAULT_HYPOTHESIS_DIR)
        ),
    )
    parser.add_argument("--filter-block-size", type=int, default=4)
    parser.add_argument("--join-left-block-size", type=int, default=4)
    parser.add_argument("--join-right-block-size", type=int, default=4)
    parser.add_argument("--map-block-size", type=int, default=8)
    parser.add_argument(
        "--boundary-policy",
        choices=["fixed", "always_reform", "threshold_reform"],
        default="fixed",
    )
    parser.add_argument("--reform-threshold", type=float, default=0.75)
    parser.add_argument("--linger-ms", type=float, default=600000.0)
    parser.add_argument("--filter-max-tokens", type=int, default=128)
    parser.add_argument("--join-max-tokens", type=int, default=512)
    parser.add_argument("--map-max-tokens", type=int, default=512)
    parser.add_argument("--join-max-retries", type=int, default=1)
    parser.add_argument("--map-max-retries", type=int, default=1)
    parser.add_argument("--join-tokens-per-row", type=int, default=8)
    parser.add_argument("--map-tokens-per-row", type=int, default=32)

    args = parser.parse_args()

    contract_dir = Path(args.contract_dir).expanduser().resolve()
    hypothesis_dir = Path(args.hypothesis_dir).expanduser().resolve()

    if not contract_dir.is_dir():
        raise FileNotFoundError(f"Contract directory not found: {contract_dir}")
    if not hypothesis_dir.is_dir():
        raise FileNotFoundError(
            f"Hypothesis directory not found: {hypothesis_dir}"
        )

    for name in (
        "filter_block_size",
        "join_left_block_size",
        "join_right_block_size",
        "map_block_size",
        "filter_max_tokens",
        "join_max_tokens",
        "map_max_tokens",
        "join_tokens_per_row",
        "map_tokens_per_row",
    ):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be >= 1")

    if args.join_max_retries < 0 or args.map_max_retries < 0:
        raise ValueError("Retry counts must be non-negative")
    if not 0.0 <= args.reform_threshold <= 1.0:
        raise ValueError("Reform threshold must be between 0 and 1")
    if args.linger_ms < 0:
        raise ValueError("linger_ms must be non-negative")

    contract_count = count_files(contract_dir)
    hypothesis_count = count_files(hypothesis_dir)

    if contract_count == 0 or hypothesis_count == 0:
        raise ValueError("Both ContractNLI directories must contain files")

    endpoint = f"http://localhost:{args.port}/v1/semantic/query"

    # The source boundary is fixed. The selected policy is applied to
    # both downstream boundaries: Filter -> Join and Join -> Map.
    payload = {
        "data_path": str(contract_dir),
        "model_name": args.model_name,
        "ops": [
            {
                "op": "block_filter",
                "args": {
                    "prompt": scenarios.CONTRACT_NLI_VALID_CONTRACT,
                    "block_size": args.filter_block_size,
                    "max_tokens": args.filter_max_tokens,
                    "ordering_strategy": "none",
                    "streaming": True,
                    "boundary_policy": "fixed",
                    "reform_threshold": args.reform_threshold,
                    "linger_ms": args.linger_ms,
                },
            },
            {
                "op": "block_join",
                "args": {
                    "instruction": scenarios.CONTRACT_NLI_ENTAILMENT_JOIN,
                    "right_table": str(hypothesis_dir),
                    "left_block_size": args.join_left_block_size,
                    "right_block_size": args.join_right_block_size,
                    "max_tokens": args.join_max_tokens,
                    "max_retries": args.join_max_retries,
                    "tokens_per_row": args.join_tokens_per_row,
                    "streaming": True,
                    "boundary_policy": args.boundary_policy,
                    "reform_threshold": args.reform_threshold,
                    "linger_ms": args.linger_ms,
                },
            },
            {
                "op": "block_map",
                "args": {
                    "prompt": scenarios.CONTRACT_NLI_EXPLAIN_ENTAILMENT,
                    "block_size": args.map_block_size,
                    "max_tokens": args.map_max_tokens,
                    "max_retries": args.map_max_retries,
                    "tokens_per_row": args.map_tokens_per_row,
                    "streaming": True,
                    "boundary_policy": args.boundary_policy,
                    "reform_threshold": args.reform_threshold,
                    "linger_ms": args.linger_ms,
                },
            },
        ],
    }

    experiment = {
        "pipeline": "BlockFilter -> BlockJoin -> BlockMap",
        "model": args.model_name,
        "contract_directory": str(contract_dir),
        "hypothesis_directory": str(hypothesis_dir),
        "contract_count": contract_count,
        "hypothesis_count": hypothesis_count,
        "maximum_candidate_pairs": contract_count * hypothesis_count,
        "execution_mode": "streaming",
        "filter_block_size": args.filter_block_size,
        "join_left_block_size": args.join_left_block_size,
        "join_right_block_size": args.join_right_block_size,
        "map_block_size": args.map_block_size,
        "boundary_policy": args.boundary_policy,
        "reform_threshold": args.reform_threshold,
        "linger_ms": args.linger_ms,
        "endpoint": endpoint,
    }

    print("=== ContractNLI Streaming Experiment ===")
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
    client_elapsed = time.perf_counter() - started

    response.raise_for_status()
    result = response.json()

    summary = {
        **experiment,
        "request_id": result.get("request_id"),
        "num_output_rows": result.get("num_output_rows"),
        "server_latency_sec": result.get("latency_sec"),
        "client_latency_sec": client_elapsed,
        "execution_stats": result.get("execution_stats", {}),
        "response_keys": sorted(result.keys()),
    }

    print("\n=== Experiment Result ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
