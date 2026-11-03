import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import requests

import scenarios
from cli_utils import parse_query_args


DATA_ROOT = Path(__file__).resolve().parent / "sample_data"
DEFAULT_CONTRACT_DIR = DATA_ROOT / "contract-nli" / "contracts"
DEFAULT_HYPOTHESIS_DIR = DATA_ROOT / "contract-nli" / "hypotheses"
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


class SemanticQueryBuilder:
    def __init__(self, data_path: str, model_name: str | None = None):
        self.data_path = data_path
        self.model_name = model_name
        self.plan = []

    # Each builder takes optional per-operator settings, passed through to
    # parse_ops (BLOCK_OPERATORS.md): block_size, reform
    # ("cost", "never", "always" or a threshold), max_block_tokens,
    # answer_tokens_per_row (maps), strict_parse and layout (per-row
    # baselines, §11). None values are left out.
    @staticmethod
    def _with(args, options):
        args.update({key: value for key, value in options.items() if value is not None})
        return args

    def sem_filter(self, prompt: str, **options):
        self.plan.append(
            {
                "op": "sem_filter",
                "args": self._with({"prompt": prompt}, options),
            }
        )
        return self

    def sem_join(self, instruction: str, right_table: str, **options):
        # block_size=j runs the join as 1 x j blocks: one contract with up to
        # j hypotheses per call (BlockSemJoin, BLOCK_OPERATORS.md §1, §8).
        self.plan.append(
            {
                "op": "join",
                "args": self._with(
                    {"instruction": instruction, "right_table": right_table}, options
                ),
            }
        )
        return self

    def sem_map(self, prompt: str, **options):
        self.plan.append(
            {
                "op": "sem_map",
                "args": self._with({"prompt": prompt}, options),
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

    contract_dir = os.environ.get(
        "CONTRACT_NLI_CONTRACT_DIR",
        str(DEFAULT_CONTRACT_DIR),
    )
    hypothesis_dir = os.environ.get(
        "CONTRACT_NLI_HYPOTHESIS_DIR",
        str(DEFAULT_HYPOTHESIS_DIR),
    )

    # Block settings per operator, all unset by default (Kalypso without blocks):
    # CNLI_FILTER_BLOCK_SIZE, CNLI_JOIN_BLOCK_SIZE, CNLI_MAP_BLOCK_SIZE,
    # CNLI_REFORM (cost | never | always | threshold), CNLI_MAX_BLOCK_TOKENS,
    # CNLI_STRICT_PARSE=1 (per-row filters, §11).
    def env_int(name):
        value = os.environ.get(name)
        return int(value) if value else None

    reform = os.environ.get("CNLI_REFORM")
    if reform not in (None, "cost", "never", "always"):
        reform = float(reform)
    common = dict(reform=reform, max_block_tokens=env_int("CNLI_MAX_BLOCK_TOKENS"))
    strict = (os.environ.get("CNLI_STRICT_PARSE") == "1") or None

    query = (
        SemanticQueryBuilder(contract_dir, model_name=model_name)
        .sem_filter(scenarios.CONTRACT_NLI_VALID_CONTRACT,
                    block_size=env_int("CNLI_FILTER_BLOCK_SIZE"), strict_parse=strict, **common)
        .sem_join(
            scenarios.CONTRACT_NLI_ENTAILMENT_JOIN,
            hypothesis_dir,
            block_size=env_int("CNLI_JOIN_BLOCK_SIZE"), strict_parse=strict, **common,
        )
        # A one-sentence explanation: 64 tokens per row is ample.
        .sem_map(scenarios.CONTRACT_NLI_EXPLAIN_ENTAILMENT,
                 block_size=env_int("CNLI_MAP_BLOCK_SIZE"),
                 answer_tokens_per_row=64 if env_int("CNLI_MAP_BLOCK_SIZE") else None,
                 **common)
    )

    result, latency = query.execute(endpoint)

    print("\nResponse Summary:")
    print(json.dumps(_response_summary(result), indent=2))
    print(f"\nTotal request time: {latency:.3f} seconds")
