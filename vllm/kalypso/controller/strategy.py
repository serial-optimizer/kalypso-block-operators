"""Block strategy: what happens to a block between two block operators.

See BLOCK_OPERATORS.md §4 (re-form policy: no single policy; the strategy
looks at the pipeline), §4a (the strategy object), §4b (cost-rule inputs and
memory pressure), §6 (reservation) and §7 (token cap).

Only block operators reach this module: a query without `block_size` never
consults it, so Kalypso without blocks is unaffected.

Where it's used. A block runs its stage's consecutive block operators in one
scheduler task (controller/stage.py, Stage.run_block). After each operator,
if the next operator is also a block operator, the stage calls
`decide(policy, info)`:
  - keep: the block goes on as it is (fixed). The next operator continues the
    block's conversation and reuses its whole prompt from the prefix cache;
    the dead rows stay in it (§3, §8).
  - split: its live rows wait as ordinary rows at the next operator, where
    admission packs them, with other blocks' survivors, into new blocks
    (re-formed: the rows' text is sent again).
At a per-row operator, a join fanout or the end of the stage a block always
splits; that's not a policy decision. Every decision, with its reason and
inputs, is logged in the query stats (Stage.run_block).

Policies (the `reform` argument of a block operator):
  "never"   always keep (fixed blocks);
  "always"  always split (re-form at every block operator; M1's behaviour);
  float θ   keep while live / k >= θ;
  "cost"    the default: the cost rule below. It is the hook the batching
            algorithm replaces or tunes.

The cost rule (§4, revised §4b). Keeping a block keeps its dead rows' KV:
every decode step of the batch attends over it. Splitting sends the live
rows' text again in new blocks: one prefill. For the block operators still
ahead in this block's span:

    keep_cost   = dead_tokens * STEP_SECONDS_PER_KV_TOKEN * output_steps_ahead
    reform_cost = prefill_seconds(reform_tokens)
    keep  iff  keep_cost <= reform_cost   (and no memory-pressure split, below)

  - dead_tokens: the dead rows' OWN tokens in the block's prompt (each row's
    text, or a join candidate's text), not the prompt divided by k: a join
    block's shared left row isn't dead when a candidate is (§4b, finding 1).
  - reform_tokens: the prompt the next operator would send as the first call
    of a re-formed block of the live rows (§4b, finding 2). For pairs after a
    join this includes their shared left row once (shared-parent layout,
    sem_ops/block_base.py); counting it as computed is conservative (it may
    still be cached) and leans toward keeping.
  - output_steps_ahead: the output budgets of the block operators still ahead
    (an upper bound on what they'll write).

Memory pressure (§4b, finding 3). Kalypso's own accounting (reservations:
prompt + maximum output per task, and per task even when vLLM shares a cached
prefix) overstates vLLM's real KV use, the deciding block's own reservation
is counted in it, and it describes the whole stage, not this block. So the
stage's used/cap is no longer a reason to split. Instead a block splits for
pressure only when both hold:
  - other work at this stage is waiting and the last admission attempt failed
    (Stage.admission_blocked), so releasing memory lets something in; and
  - the block's dead tokens are at least DEAD_SHARE of its reservation, so
    releasing it frees mostly dead KV.

Constants: a fit measured on one machine (Qwen3-4B on an Apple M2 Max,
vLLM 0.29 with the Metal backend):
    prefill(L) = 0.069 + 8.85e-4 L + 1.06e-7 L^2   seconds
    decode step: + 1.97 ms per 1,000 KV tokens in the batch
They are hardware- and model-specific. Not validated yet on the long-output
side (§4).
"""
import os
from dataclasses import dataclass


@dataclass
class BlockInfo:
    """What the policy sees about a block after one block operator."""
    k: int                         # rows the block was formed with
    live: int                      # rows still alive
    dead_tokens: int               # dead rows' own tokens in the block's prompt
    reform_tokens: int             # first prompt of a re-formed block of the live rows
    reserved_tokens: int           # the block's reservation (its largest call)
    output_steps_ahead: int        # output budget of the block operators still ahead
    admission_blocked: bool        # stage has waiting work that failed admission
    kv_used_fraction: float = 0.0  # the stage's used/cap (Kalypso's books); logged only


class NeverReform:
    name = "never"

    def keep_block(self, info: BlockInfo) -> bool:
        return True


class AlwaysReform:
    name = "always"

    def keep_block(self, info: BlockInfo) -> bool:
        return False


class OccupancyThreshold:
    """Keep the block while live / k >= theta."""

    def __init__(self, theta: float):
        if not 0.0 <= theta <= 1.0:
            raise ValueError(f"reform threshold must be in [0, 1], got {theta}")
        self.theta = theta
        self.name = f"theta={theta}"

    def keep_block(self, info: BlockInfo) -> bool:
        return info.live / info.k >= self.theta


class CostRulePolicy:
    """The cost rule (module docstring). Pass other constants to tune it."""

    name = "cost"

    def __init__(
        self,
        prefill_coefficients=(0.069, 8.85e-4, 1.06e-7),
        step_seconds_per_kv_token=1.97e-6,
        dead_share=0.5,
    ):
        self.prefill_coefficients = prefill_coefficients
        self.step_seconds_per_kv_token = step_seconds_per_kv_token
        self.dead_share = dead_share

    def prefill_seconds(self, tokens: float) -> float:
        a, b, c = self.prefill_coefficients
        return a + b * tokens + c * tokens * tokens

    def explain(self, info: BlockInfo) -> dict:
        """The decision with its reason and the two costs (for the log)."""
        keep_cost = info.dead_tokens * self.step_seconds_per_kv_token * info.output_steps_ahead
        reform_cost = self.prefill_seconds(info.reform_tokens)
        dead_share = info.dead_tokens / info.reserved_tokens if info.reserved_tokens else 0.0
        if info.admission_blocked and dead_share >= self.dead_share:
            keep, reason = False, "split_pressure"
        elif keep_cost > reform_cost:
            keep, reason = False, "split_cost"
        else:
            keep, reason = True, "keep_cost"
        return {
            "keep": keep,
            "reason": reason,
            "keep_cost_s": round(keep_cost, 4),
            "reform_cost_s": round(reform_cost, 4),
            "dead_share": round(dead_share, 3),
        }

    def keep_block(self, info: BlockInfo) -> bool:
        return self.explain(info)["keep"]


def decide(policy, info: BlockInfo) -> dict:
    """{"keep": bool, "reason": str, ...} for any policy. Policies with an
    `explain` method (the cost rule) give their own reason and costs; for the
    others the reason is the policy's name."""
    if hasattr(policy, "explain"):
        return policy.explain(info)
    keep = policy.keep_block(info)
    name = getattr(policy, "name", type(policy).__name__)
    return {"keep": keep, "reason": f"{'keep' if keep else 'split'}_{name}"}


def make_policy(reform):
    """The policy for a block operator's `reform` argument (module docstring)."""
    if reform is None or reform == "cost":
        return CostRulePolicy()
    if reform == "never":
        return NeverReform()
    if reform == "always":
        return AlwaysReform()
    if isinstance(reform, (int, float)) and not isinstance(reform, bool):
        return OccupancyThreshold(float(reform))
    if hasattr(reform, "keep_block"):
        return reform
    raise ValueError(f"unknown reform policy {reform!r}")


def default_max_block_tokens():
    """Token cap on one block call (§7): 90% of the server's context length.

    Kalypso doesn't see vLLM's max_model_len, so this reads the same setting
    should match vLLM's --max-model-len (KALYPSO_MAX_MODEL_LEN, default 8192).
    The 10% headroom covers the chat template and tokenizer differences
    between Kalypso's estimate and vLLM's count.
    """
    return int(0.9 * int(os.environ.get("KALYPSO_MAX_MODEL_LEN", "8192")))
