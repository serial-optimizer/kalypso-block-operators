"""Auto block size: `block_size: "auto"` on sem_filter, sem_map or join.

Before the plan is built (SemanticPlan.execute, controller/plan.py),
`resolve` rewrites each "auto" into a number, or into per row, from the
query's own rows. Operators with a numeric block_size, or none, are left
exactly as they are, so a query without "auto" runs as before.

The decision (BLOCK_OPERATORS.md §10; measurements in experiments/sweep_m3/;
cost model in report/milestone3_report.pdf, Sections 4-5):

  join            1 x j. j = AUTO_JOIN_J (10: the measured best on our test
                  machine; the cost model can't separate j = 5 / 10 / 17,
                  which were within 5 %), at most the right table's size
                  and what fits under the block token cap.
  filter feeding  per row, in Kalypso's row-first layout, so each left row
  a join          stays a cached prefix of the join's prompts (a block
                  filter in front of the join left 496 of 31K contract tokens
                  cached, a per-row filter 24.9K).
  after a block   the previous operator's block size: the block is continued,
  operator        its whole prompt a cached prefix (1 x 10 join + continued
                  block map 88 s, the same join + per-row map 105 s).
  filter, map     the k in {1, 4, 8, 16} with the lowest predicted latency,
  otherwise       within the token cap and `auto_max_k`. k = 1 is per row with
                  the instruction first (a cached prefix across rows) and the
                  strict parse (BLOCK_OPERATORS.md §11).

Predicted latency for R rows, instruction I tokens, row s tokens:

  per row   p0 + R [p1 s + p2 ((I + s)^2 - I^2)] + o1 * step(R)
  block k   p0 + (R/k) [p1 (I + k s) + p2 (I + k s)^2] + o_k * step(R/k)

with prefill and decode-step constants from the engine profile
(experiments/engine_profile/results/cost_model.json; the same prefill
constants as the cost rule in controller/strategy.py), o1 / o_k the reply
tokens per call (filter: about 2 per row / 2 per passing row + 2; map:
answer_tokens_per_row per row), and step(N) the decode step of N sequences.
With the instruction cached, a block never saves prefill (report Sec. 4.3), so
blocks are chosen only where decode or a missing cache makes up for it.

Accuracy is not predicted: blocks change answers (agreement with per row
0.11-0.79 in the sweep). `auto_max_k` bounds k for a query that needs
answers close to per row; calibrating it per query on a sample is future
work.
"""
from __future__ import annotations

import json
import math
import os
from statistics import mean

from vllm.kalypso.sem_ops.base import OpName

# Prefill and decode-step fit: Qwen3-4B on an Apple M2 Max, vLLM 0.29 with
# the Metal backend (experiments/engine_profile). Hardware- and model-specific.
P0, P1, P2 = 0.069, 8.85e-4, 1.06e-7          # seconds, per token, per token^2
STEP_1, STEP_N, STEP_PER_SEQ = 0.0276, 0.0730, 0.0004   # seconds

# Another machine's fit: set KALYPSO_COST_MODEL to a cost_model.json written
# by experiments/engine_profile/fit_cost.py. It is read once, at import
# (server start). Unset, the built-in constants above are used.
COST_MODEL_SOURCE = "built in (Apple M2 Max, Qwen3-4B)"
if os.environ.get("KALYPSO_COST_MODEL"):
    with open(os.environ["KALYPSO_COST_MODEL"]) as _f:
        _fit = json.load(_f)
    P0, P1, P2 = (_fit["prefill"][k] for k in ("p0", "p1", "p2"))
    STEP_1, STEP_N, STEP_PER_SEQ = (_fit["step_ms"][k] / 1000 for k in ("s1", "sN", "n"))
    COST_MODEL_SOURCE = os.environ["KALYPSO_COST_MODEL"]
MAX_SEQS = 256                                  # vLLM's default max_num_seqs

AUTO_JOIN_J = 10
CANDIDATES = (1, 4, 8, 16)
FILTER_ROW_REPLY = 2            # "TRUE" / "FALSE" and an end token
FILTER_INDEX_TOKENS = 2         # one row number in a block filter's reply
DONE_TOKENS = 2
DEFAULT_MAP_TOKENS = 12         # per row, when answer_tokens_per_row isn't set
DEFAULT_SELECTIVITY = 0.5
FORMAT_TOKENS = 40              # block answer-format instructions
SAMPLE = 32


def step_seconds(n):
    n = max(1.0, min(float(n), MAX_SEQS))
    return STEP_1 if n <= 1.0 else STEP_N + STEP_PER_SEQ * n


def prefill_seconds(prompt, cached=0.0):
    """Report Sec. 4.1, Eq. 2: new tokens also attend over the cached prefix."""
    return P0 + P1 * (prompt - cached) + P2 * (prompt * prompt - cached * cached)


def decode_seconds(reply_tokens, calls):
    """reply_tokens steps of `calls` sequences decoding together, in waves of
    at most MAX_SEQS."""
    waves = math.ceil(calls / MAX_SEQS) if calls > 0 else 1
    return reply_tokens * step_seconds(min(calls, MAX_SEQS)) * waves


def predict_per_row(rows, instruction, row, reply):
    # Instruction first: cached after the first row.
    prefill = P0 + rows * (P1 * row + P2 * ((instruction + row) ** 2 - instruction ** 2))
    return prefill + decode_seconds(reply, rows)


def predict_block(rows, instruction, row, k, reply):
    calls = math.ceil(rows / k)
    prompt = instruction + FORMAT_TOKENS + k * row
    prefill = P0 + calls * (P1 * prompt + P2 * prompt * prompt)
    return prefill + decode_seconds(reply, calls)


def _row_text(ctx):
    data = ctx.input.data
    if isinstance(data, str):
        return data
    return "\n".join(str(m.get("content", "")) for m in data if m.get("role") != "system")


def _right_rows(path):
    from vllm.kalypso.data import data
    return list(data._data_source(None, path, None))


def _mean_tokens(ctxs, token_length):
    sample = ctxs[:SAMPLE]
    return mean(token_length(_row_text(c)) for c in sample) if sample else 0.0


def resolve(logical_ops, ctxs, token_length, max_block_tokens, system_tokens=0,
            right_rows=_right_rows):
    """Return (ops with every "auto" block_size resolved, decision log).

    `token_length(text) -> int` counts tokens (KVMemoryManager.token_length in
    the server); `right_rows(path)` loads a join's right table.
    """
    resolved, decisions = [], []
    rows = len(ctxs)
    row_tokens = _mean_tokens(ctxs, token_length)
    previous_k = None   # block size of the previous operator, if a block one

    for i, node in enumerate(logical_ops):
        name = node["op"]
        args = dict(node.get("args", {}))
        next_name = logical_ops[i + 1]["op"] if i + 1 < len(logical_ops) else None
        if args.get("block_size") != "auto":
            resolved.append(node)
            k = args.get("block_size")
            previous_k = k if (name in (OpName.SEM_FILTER, OpName.SEM_MAP, OpName.JOIN) and k) else None
            continue

        decision = {"op": f"{i}:{name}"}
        if name == OpName.JOIN:
            right = right_rows(args["right_table"]) if args.get("right_table") else []
            r2 = len(right)
            s2 = _mean_tokens(right, token_length)
            fixed = system_tokens + token_length(args.get("instruction", "")) + FORMAT_TOKENS
            room = max_block_tokens - fixed - row_tokens
            fits = int(room // (s2 + 8)) if s2 + 8 > 0 else r2   # +8: "[Row n]" label
            j = max(1, min(int(args.get("auto_join_j", AUTO_JOIN_J)), r2 or 1, fits))
            k = j if j >= 2 else None
            decision.update(k=k or 1, reason="join_1xj" if k else "join_per_pair",
                            right_rows=r2, left_tokens=round(row_tokens), right_tokens=round(s2))
        elif name in (OpName.SEM_FILTER, OpName.SEM_MAP) and previous_k:
            k = previous_k
            decision.update(k=k, reason="continue_block")
        elif name == OpName.SEM_FILTER and next_name == OpName.JOIN:
            k = None
            decision.update(k=1, reason="per_row_before_join")
        elif name in (OpName.SEM_FILTER, OpName.SEM_MAP):
            instruction = system_tokens + token_length(args.get("prompt", ""))
            sigma = float(args.get("selectivity_hint", DEFAULT_SELECTIVITY))
            per_answer = (args.get("answer_tokens_per_row") or DEFAULT_MAP_TOKENS
                          if name == OpName.SEM_MAP else None)
            max_k = int(args.get("auto_max_k", max(CANDIDATES)))
            predicted = {}
            for cand in CANDIDATES:
                if cand > max_k or (cand > 1 and cand > rows):
                    continue
                if name == OpName.SEM_MAP:
                    reply = per_answer * cand + (DONE_TOKENS if cand > 1 else 0)
                else:
                    reply = (FILTER_ROW_REPLY if cand == 1
                             else sigma * cand * FILTER_INDEX_TOKENS + DONE_TOKENS)
                if cand == 1:
                    predicted[cand] = predict_per_row(rows, instruction, row_tokens, reply)
                else:
                    if instruction + FORMAT_TOKENS + cand * row_tokens + reply > max_block_tokens:
                        continue
                    predicted[cand] = predict_block(rows, instruction, row_tokens, cand, reply)
            best = min(predicted, key=predicted.get)
            k = best if best > 1 else None
            decision.update(k=best, reason="cost_model", cost_model=COST_MODEL_SOURCE, rows=rows,
                            instruction_tokens=round(instruction), row_tokens=round(row_tokens),
                            predicted_s={str(c): round(t, 2) for c, t in predicted.items()})
        else:
            raise ValueError(f'block_size "auto" is not supported on {name}')

        if k:
            args["block_size"] = k
        else:
            args.pop("block_size", None)
            if name == OpName.SEM_FILTER:
                args.setdefault("strict_parse", True)
                if decision["reason"] == "cost_model":
                    args.setdefault("layout", "condition_first")
            elif name == OpName.SEM_MAP:
                args.setdefault("layout", "condition_first")
            elif name == OpName.JOIN:
                args.setdefault("strict_parse", True)
        previous_k = k
        resolved.append({**node, "args": args})
        decisions.append(decision)
    return resolved, decisions
