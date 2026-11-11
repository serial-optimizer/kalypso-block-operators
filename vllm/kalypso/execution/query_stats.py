"""Per-query measurements: LLM calls, tokens and timing for each operator.

Design: BLOCK_OPERATORS.md §9.

Why this exists. Until now Kalypso threw away each reply's `usage`, and the
M1 block filter kept its counters on the class, printed to the server log
(concurrent queries would mix them). Every experiment needs,
per operator and per query:
  - how many LLM calls it made;
  - prompt tokens sent, how many of them the prefix cache served (cached)
    and how many were computed, and output tokens;
  - when it was active: first call start and last call end, relative to the
    query's start. If an operator starts before the one upstream of it ends,
    the two ran concurrently: that's the pipelining the spec asks us to show
    (filter -> join -> filter all active at once).

How the right query and operator are found without passing them around.
Two context variables:
  - the query's `QueryStats` is set once in `SemanticPlan.execute`. asyncio
    copies the current context into every task it creates, so every
    `stage.run_task` task started by the scheduler sees its own query's
    stats, and two queries running at once each see their own;
  - the current operator is set by `Stage` around each operator call. Each
    `run_task` runs in its own asyncio task, so this setting stays local to
    that row (or block) and doesn't leak to other rows running concurrently.
`VLLMExecutor.execute` reads both and records the call. An LLM call made
outside a stage (e.g. `BlockingExecutor` for sem_agg/topk) is recorded under
"unlabeled".

Per-call trace (opt-in). The totals above cannot show how many calls of an
operator were running at each moment, which the overlap timeline needs
(experiments/figures/plot_activity.py). With KALYPSO_TRACE_CALLS=1 in the
server's environment, every call is also kept as one entry (operator, start,
end, tokens, finish reason) and returned under "calls". Off by default: a
query's response and its "[query] stats=" log line stay the same size.

Nothing here changes what Kalypso executes: it only records.
"""
import contextvars
import os
import time

UNLABELED = "unlabeled"
TRACE_ENV = "KALYPSO_TRACE_CALLS"


def trace_enabled():
    """True when the server runs with KALYPSO_TRACE_CALLS set to 1/true/yes."""
    return os.environ.get(TRACE_ENV, "").strip().lower() in ("1", "true", "yes")

_CURRENT_QUERY = contextvars.ContextVar("kalypso_query_stats", default=None)
_CURRENT_OP = contextvars.ContextVar("kalypso_current_op", default=UNLABELED)


def op_label(op):
    """Stable name for an operator in the stats: '<position>:<class>'.

    `position` is the logical operator's index in the query (parse_ops), so a
    join's CartesianProduct and its pair filter share the position and are
    told apart by the class name.
    """
    return f"{getattr(op, 'position', -1)}:{type(op).__name__}"


class OpStats:
    """Totals for one operator within one query."""

    def __init__(self):
        self.requests = 0
        self.prompt_tokens = 0
        # Prompt tokens served from vLLM's prefix cache. vLLM reports them
        # only when the server runs with --enable-prompt-tokens-details;
        # calls without the field are counted in cached_tokens_missing, so a
        # missing value is never mistaken for "nothing was cached".
        self.cached_tokens = 0
        self.cached_tokens_missing = 0
        self.completion_tokens = 0
        self.truncated = 0              # calls with finish_reason == "length"
        self.llm_seconds = 0.0          # sum of call durations (calls overlap)
        self.first_start = None         # seconds since the query started
        self.last_end = None

    def to_dict(self):
        computed = (
            self.prompt_tokens - self.cached_tokens
            if self.cached_tokens_missing == 0 else None
        )
        return {
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens if self.cached_tokens_missing == 0 else None,
            "computed_tokens": computed,
            "completion_tokens": self.completion_tokens,
            "truncated": self.truncated,
            "llm_seconds": round(self.llm_seconds, 4),
            "first_start": None if self.first_start is None else round(self.first_start, 4),
            "last_end": None if self.last_end is None else round(self.last_end, 4),
        }


class QueryStats:
    """Everything measured for one query. Created by `start_query`."""

    def __init__(self, trace=None):
        self.started = time.monotonic()
        self.ops = {}          # op label -> OpStats, in first-call order
        self.counters = {}     # operator-specific counters, e.g. block filter
        # One entry per call when tracing (module docstring), else None.
        if trace is None:
            trace = trace_enabled()
        self.calls = [] if trace else None

    def record_call(self, label, started, ended, result):
        """Record one finished LLM call. `started`/`ended` are monotonic times;
        `result` is a CompletionResult (token fields may be None)."""
        stats = self.ops.setdefault(label, OpStats())
        stats.requests += 1
        stats.prompt_tokens += result.prompt_tokens or 0
        if result.cached_tokens is None:
            stats.cached_tokens_missing += 1
        else:
            stats.cached_tokens += result.cached_tokens
        stats.completion_tokens += result.completion_tokens or 0
        stats.truncated += result.finish_reason == "length"
        stats.llm_seconds += ended - started
        start, end = started - self.started, ended - self.started
        stats.first_start = start if stats.first_start is None else min(stats.first_start, start)
        stats.last_end = end if stats.last_end is None else max(stats.last_end, end)
        if self.calls is not None:
            self.calls.append({
                "op": label,
                "start": round(start, 4),
                "end": round(end, 4),
                "prompt_tokens": result.prompt_tokens,
                "cached_tokens": result.cached_tokens,
                "completion_tokens": result.completion_tokens,
                "finish_reason": result.finish_reason,
            })

    def to_dict(self):
        ops = {label: stats.to_dict() for label, stats in self.ops.items()}
        total = OpStats()
        for stats in self.ops.values():
            total.requests += stats.requests
            total.prompt_tokens += stats.prompt_tokens
            total.cached_tokens += stats.cached_tokens
            total.cached_tokens_missing += stats.cached_tokens_missing
            total.completion_tokens += stats.completion_tokens
            total.truncated += stats.truncated
            total.llm_seconds += stats.llm_seconds
        totals = total.to_dict()
        # first_start/last_end of the total aren't meaningful as a sum.
        totals.pop("first_start")
        totals.pop("last_end")
        out = {
            "elapsed_seconds": round(time.monotonic() - self.started, 4),
            "total": totals,
            "ops": ops,
            "counters": self.counters,
        }
        if self.calls is not None:
            # In the order calls finished; sort by "start" for a timeline.
            out["calls"] = list(self.calls)
        return out


def start_query():
    """Start measuring a query in the current context. Returns (stats, token);
    pass the token to `end_query`."""
    stats = QueryStats()
    return stats, _CURRENT_QUERY.set(stats)


def end_query(token):
    _CURRENT_QUERY.reset(token)


def current_query():
    """The running query's QueryStats, or None outside a query (e.g. tests
    that call operators directly)."""
    return _CURRENT_QUERY.get()


def set_current_op(op):
    """Mark `op` as the operator making the next LLM calls in this task.
    Returns a token for `reset_current_op`."""
    return _CURRENT_OP.set(op_label(op))


def reset_current_op(token):
    _CURRENT_OP.reset(token)


def current_op_label():
    return _CURRENT_OP.get()
