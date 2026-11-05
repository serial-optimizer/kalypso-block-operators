from dataclasses import dataclass, field
import math
import time
from itertools import count
from typing import Any

from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.context import RETRY_TASK, RetryTaskResult
from vllm.kalypso.execution import query_stats
from vllm.kalypso.sem_ops import OpBehavior, block_prompt, ops

from .strategy import BlockInfo, CostRulePolicy, decide, default_max_block_tokens


_TASK_IDS = count()


@dataclass
class Task:
    ctx: Any
    stage_index: int
    trackers: tuple = ()
    op_index: int = 0
    retry_priority: int | None = None
    reserved_budget: int = 0
    task_id: int = field(default_factory=lambda: next(_TASK_IDS))
    # Set on a row that a block operator left unanswered and that is being
    # re-asked on its own: admission never groups it with other rows, and
    # if it's unanswered again it's dropped (M1 decision 7).
    block_retry: bool = False
    # Set on a row that comes back to its stage's queue from a block (it
    # survived or must be recovered). It was already counted as a stage input
    # when its block was admitted, so admission doesn't count it again (fixes
    # the double count of the 10-26 review, finding 4).
    reentry: bool = False


@dataclass
class BlockTask:
    """A block: rows admitted and run together through block operators.

    Design: BLOCK_OPERATORS.md, M1 decisions 1-4 (a separate
    task type, formed at admission) and BLOCK_OPERATORS.md §3
    (fixed blocks), §6 (reservation), §8 (dead rows).

    A BlockTask is formed at its first block operator (`op_index`) and runs,
    in one scheduler task, every consecutive block operator of its stage
    (its "span", Stage.block_span) for as long as the strategy keeps it
    together (controller/strategy.py). The row Tasks are kept whole (not just
    their ctxs) so each row's trackers survive the block. `positions[i]` is
    rows[i]'s number in the block, 1..k, fixed for the block's life. It has
    its own task_id, so the scheduler's running_tasks / budget bookkeeping
    treats it like any task.
    """
    rows: list
    positions: list
    stage_index: int
    op_index: int
    reserved_budget: int = 0
    task_id: int = field(default_factory=lambda: next(_TASK_IDS))
    # Each row's own tokens in the block's first call (by position), measured
    # at admission (BlockOpMixin.row_own_tokens). The cost rule's dead tokens
    # are the dead rows' entries (controller/strategy.py; BLOCK_OPERATORS.md §4b).
    own_tokens: dict = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.positions)

    @property
    def is_recovery(self) -> bool:
        # Recovery rows are always admitted alone (Stage.admission_unit).
        return self.rows[0].block_retry


@dataclass
class BlockResult:
    """What happened to a BlockTask's rows. The scheduler routes them
    (execution/pipeline_execution.py, the BlockResult branch)."""
    # (row Task, op_index): live rows when the block split, to continue
    # alone at op_index (the operator after the last one the block ran).
    passed: list = field(default_factory=list)
    # row Tasks a filter or join rejected: dropped, as in per-row Kalypso.
    failed: list = field(default_factory=list)
    # (row Task, op_index): no usable answer at that operator. Re-asked alone
    # there once, or dropped if this was already that retry.
    unanswered: list = field(default_factory=list)


class Stage:
    def __init__(
        self,
        stage_id: int,
        operators,
        behavior: OpBehavior | None = None,
        fanout_op=None,
        priority_offset: int = 0,
    ):
        self.stage_id = stage_id
        self.operators = tuple(operators)
        self.behavior = behavior or self._infer_behavior()
        self.fanout_op = fanout_op
        self.priority_offset = priority_offset
        self.waiting_tasks = []
        self.running_tasks = {}
        self.bytes_per_token = KVMemoryManager.get_instance().bytes_per_token
        self.low_threshold = 1
        self.high_threshold = 5
        # True while this stage has waiting work whose last admission attempt
        # failed (set by the scheduler, execution/pipeline_execution.py). The
        # cost rule splits a block for memory pressure only then (BLOCK_OPERATORS.md
        # §4b, finding 3). Only block operators read it.
        self.admission_blocked = False

    def _infer_behavior(self) -> OpBehavior:
        return OpBehavior.TUPLE_INDEPENDENT

    def task_priority(self, task: Task) -> int:
        if task.retry_priority is not None:
            return task.retry_priority
        return -(self.priority_offset + task.op_index)

    def enqueue(self, task: Task) -> None:
        task_priority = self.task_priority(task)
        insert_at = len(self.waiting_tasks)
        for idx, queued_task in enumerate(self.waiting_tasks):
            queued_priority = self.task_priority(queued_task)
            if (
                task_priority < queued_priority
                or (
                    task_priority == queued_priority
                    and task.task_id < queued_task.task_id
                )
            ):
                insert_at = idx
                break
        self.waiting_tasks.insert(insert_at, task)

    def clear_tasks(self) -> None:
        self.waiting_tasks.clear()
        self.running_tasks.clear()

    def has_waiting_tasks(self) -> bool:
        return bool(self.waiting_tasks)

    def ready_count(self) -> int:
        return len(self.waiting_tasks)

    def running_count(self) -> int:
        return len(self.running_tasks)

    def is_starving(self) -> bool:
        return self.ready_count() < self.low_threshold

    def is_saturated(self) -> bool:
        return self.ready_count() > self.high_threshold

    def tune_thresholds(self):
        manager = KVMemoryManager.get_instance()
        min_budget = int(manager._stage_min_capacity.get(self.stage_id, 0))
        if min_budget <= 0:
            min_budget = max(1, int(self.bytes_per_token))

        _, cur_cap = manager.stage_usage(self.stage_id)
        self.high_threshold = max(1, int(1 * cur_cap // min_budget))
        self.low_threshold = max(1, int(0.5 * cur_cap // min_budget))
        # print(f'{self.stage_id}-{self.low_threshold}, self.is_starving(): {self.is_starving()}, self.is_saturated(): {self.is_saturated()}')

    def peek_task(self) -> Task | None:
        if not self.waiting_tasks:
            return None
        return self.waiting_tasks[0]

    def pop_task(self) -> Task | None:
        if not self.waiting_tasks:
            return None
        return self.waiting_tasks.pop(0)

    # ----- Block operators -----
    # Design: BLOCK_OPERATORS.md (M1 decisions 1-4, 7, 8)
    # and BLOCK_OPERATORS.md (§3 fixed blocks, §4 strategy,
    # §6 reservation, §7 token cap).

    def block_op(self, op_index: int):
        """The operator at op_index if it evaluates rows in blocks, else None.

        Any operator with `run_block_call` counts (BlockSemFilter,
        BlockSemMap, BlockSemJoin: sem_ops/block_base.py).
        """
        if op_index >= len(self.operators):
            return None
        op = self.operators[op_index]
        return op if hasattr(op, "run_block_call") else None

    def block_span(self, op_index: int) -> list:
        """The consecutive block operators from op_index on: the operators a
        block formed at op_index can run before it must split (§3). It always
        splits at a per-row operator or the end of the stage (a join fanout
        is always the end of a stage)."""
        span = []
        while self.block_op(op_index) is not None:
            span.append(op_index)
            op_index += 1
        return span

    def admission_unit(self, head: Task):
        """What admitting the queue's head task should actually admit.

        A row at an ordinary operator is admitted alone, as before. A row at
        a block operator is admitted together with the rows waiting behind
        it at the same operator, up to the operator's block_size, as one
        BlockTask (M1 decision 2). Rows are taken in queue order, so the block
        is the k oldest rows waiting there. Rules:
          - only rows with the operator's group_key (BlockSemJoin: the same
            join parent, so a block is one left row x j right rows);
          - a recovery row (block_retry) is always a block of one;
          - a partial block runs right away rather than waiting to fill up
            (M1 decision 8);
          - the block is cut, from the end, until its largest call fits the
            token cap (§7); a single row over the cap still runs alone.
        Rows that survived a block which split (re-formed, §4) wait here like
        any row, so this is also where re-formed blocks are packed.
        Nothing is removed from the queue here; see take_waiting.
        """
        op = self.block_op(head.op_index)
        if op is None:
            return head
        rows = [head]
        if not head.block_retry:
            key = op.group_key(head.ctx)
            for task in self.waiting_tasks:
                if len(rows) >= op.block_size:
                    break
                if (
                    task is not head
                    and task.op_index == head.op_index
                    and not task.block_retry
                    and op.group_key(task.ctx) == key
                ):
                    rows.append(task)
        block = BlockTask(
            rows=rows,
            positions=list(range(1, len(rows) + 1)),
            stage_index=head.stage_index,
            op_index=head.op_index,
        )
        cap = getattr(op, "max_block_tokens", None) or default_max_block_tokens()
        while block.k > 1 and self.block_tokens(block) > cap:
            block.rows.pop()
            block.positions.pop()
        return block

    def sample_block_budgets(self, ctxs) -> list:
        """Reservations of one sample block at each block operator that starts
        a span, for the planner's stage minimum (plan.py, build). The sample
        is the first block_size of `ctxs` with the operator's group key.
        Estimated on the rows as they enter the stage, so a block operator
        after per-row operators is estimated without their answers."""
        budgets = []
        for op_index, op in enumerate(self.operators):
            starts_span = self.block_op(op_index) is not None and (
                op_index == 0 or self.block_op(op_index - 1) is None
            )
            if not starts_span:
                continue
            if not ctxs:
                break
            key = op.group_key(ctxs[0])
            sample = [ctx for ctx in ctxs if op.group_key(ctx) == key][: op.block_size]
            block = BlockTask(
                rows=[Task(ctx=ctx, stage_index=0, op_index=op_index) for ctx in sample],
                positions=list(range(1, len(sample) + 1)),
                stage_index=0,
                op_index=op_index,
            )
            # Admission cuts a block to the token cap, so the sample is capped too.
            cap = getattr(op, "max_block_tokens", None) or default_max_block_tokens()
            budgets.append(min(self.block_tokens(block), cap) * self.bytes_per_token)
        return budgets

    def block_tokens(self, block: BlockTask) -> int:
        """KV tokens of the largest call the block can make (§6): the last
        call of its span. Its prompt holds the first call's prompt, then for
        each later operator the previous answer (at most that operator's
        output budget) and the operator's turn, plus the last operator's
        output budget.

        Cached per row set: when a block doesn't fit, admission forms the same
        block again on the next scheduler loop, and this would otherwise
        tokenize the whole block prompt each time (10-20 review, item 3).
        """
        cache_key = (block.op_index, block.is_recovery, tuple(r.task_id for r in block.rows))
        cache = self.__dict__.setdefault("_block_token_cache", {})
        if cache_key in cache:
            # admission_unit builds a new BlockTask on every loop, so the
            # cached per-row tokens must be set on it too (the cost rule
            # reads them).
            total, own = cache[cache_key]
            block.own_tokens = dict(own)
            return total

        ctxs = [row.ctx for row in block.rows]
        first = self.operators[block.op_index]
        total = first.estimate_call_tokens(block.positions, ctxs)
        block.own_tokens = dict(zip(block.positions, first.row_own_tokens(ctxs)))
        span = [block.op_index] if block.is_recovery else self.block_span(block.op_index)
        manager = KVMemoryManager.get_instance()
        noun = first.noun_for(ctxs)
        for op_index in span[1:]:
            op = self.operators[op_index]
            turn = block_prompt.continuation_turn(
                op.BLOCK_KIND, op.instruction, block.positions, noun=noun
            )
            total += manager.token_length(turn["content"]) + op.reply_budget(block.k)
        if len(cache) > 4096:
            cache.clear()
        cache[cache_key] = (total, dict(block.own_tokens))
        return total

    def take_waiting(self, unit) -> None:
        """Remove an admitted unit (a Task or every row of a BlockTask) from the queue."""
        if not isinstance(unit, BlockTask):
            self.pop_task()
            return
        taken = {row.task_id for row in unit.rows}
        self.waiting_tasks[:] = [
            task for task in self.waiting_tasks if task.task_id not in taken
        ]

    def estimate_budget(self, task: Task) -> int:
        if isinstance(task, BlockTask):
            # A block reserves its largest call (the last of its span) and
            # holds it until it splits (§6): with no pinning, the reservation
            # is what keeps admission from crowding out the block's KV while
            # its next operator reuses it. Its rows reserve their per-row
            # operators when they're admitted again on their own after the
            # split (M1 decision 4).
            return self.block_tokens(task) * self.bytes_per_token

        max_boundary = -1
        for op in self.operators[task.op_index:]:
            if isinstance(op, ops.CartesianProduct):
                break

            if not hasattr(op, "estimate_tokens"):
                raise AttributeError(f"{op} must define `estimate_tokens`")

            estimated_tokens = op.estimate_tokens(task.ctx)
            if estimated_tokens > max_boundary:
                max_boundary = estimated_tokens

        # No operators left (max_boundary stays -1) happens only for a row
        # that passed a block filter which was the stage's last operator: it
        # re-enters at op_index == len(operators) just to go through the
        # stage-exit path (fanout / next stage / output), and needs no
        # memory. Without the max() it would "reserve" a negative budget.
        return max(0, max_boundary) * self.bytes_per_token


    async def accept(self, task: Task, manager=None) -> int | None:
        manager = manager or KVMemoryManager.get_instance()
        if task.reserved_budget > 0:
            budget = task.reserved_budget
            task.reserved_budget = 0
            self.running_tasks[task.task_id] = budget
            return budget

        budget = self.estimate_budget(task)
        if not await manager.try_allocate_stage(self.stage_id, budget):
            return None
        self.running_tasks[task.task_id] = budget
        return budget


    async def force_accept(self, task: Task, manager=None) -> int:
        manager = manager or KVMemoryManager.get_instance()
        if task.reserved_budget > 0:
            budget = task.reserved_budget
            task.reserved_budget = 0
            self.running_tasks[task.task_id] = budget
            return budget

        budget = self.estimate_budget(task)
        await manager.force_allocate_stage(self.stage_id, budget)
        self.running_tasks[task.task_id] = budget
        return budget

    def detach_budget(self, task: Task) -> int:
        return self.running_tasks.pop(task.task_id, 0)

    async def release_budget(self, budget: int, manager=None) -> None:
        manager = manager or KVMemoryManager.get_instance()
        await manager.release_stage(self.stage_id, budget)

    # async def release(self, task: Task, manager=None) -> None:
    #     budget = self.detach_budget(task)
    #     await self.release_budget(budget, manager)

    async def run_block(self, block: BlockTask) -> BlockResult:
        """Run a block through its span of block operators (§3, §4).

        One call per operator, over the rows still alive. After each call:
          - rows a filter or join rejected are dead: they leave the block
            (BlockResult.failed) and from then on exist only as text in the
            block's conversation (§8);
          - rows without a usable answer leave the block, to be re-asked alone
            at that operator (BlockResult.unanswered);
          - if the next operator is also a block operator, the strategy
            (controller/strategy.py, the operator's `reform_policy`) decides
            whether the block goes on, continuing its conversation, or splits.
        The live rows of a block that splits (or reaches the end of its span)
        are returned in BlockResult.passed with the operator they continue
        at. They are not continued here: the scheduler's completion loop
        enqueues them (pipeline_execution.py, the BlockResult branch), so
        their later operators are admitted, budgeted and scheduled like any
        row's, and survivors of a split are re-packed by admission.

        A recovery block (one row re-asked) runs only its operator, then
        splits: a recovered row has no block to continue.
        """
        rows = list(block.rows)
        positions = list(block.positions)
        span = [block.op_index] if block.is_recovery else self.block_span(block.op_index)
        result = BlockResult()
        previous = None

        for step, op_index in enumerate(span):
            op = self.operators[op_index]
            for row in rows:
                row.ctx.state.stage_id = self.stage_id
            # Label the call with its operator for the per-query stats (§9).
            label_token = query_stats.set_current_op(op)
            try:
                outcome = await op.run_block_call(
                    positions,
                    [row.ctx for row in rows],
                    previous=previous,
                    priority=-(self.priority_offset + op_index),
                    recovery=block.is_recovery,
                )
            finally:
                query_stats.reset_current_op(label_token)

            live_rows, live_positions = [], []
            for row, position in zip(rows, positions):
                answer = outcome.answers[position]
                if answer is None:
                    result.unanswered.append((row, op_index))
                elif answer is False:
                    result.failed.append(row)
                else:
                    live_rows.append(row)
                    live_positions.append(position)
            rows, positions = live_rows, live_positions
            next_index = op_index + 1
            ahead = span[step + 1:]
            if not rows:
                # Nothing left alive: the block ends here and the scheduler
                # releases its reservation (§4: at very low selectivity almost
                # every block ends at its first filter).
                self._log_decision(op, block, rows, "no_survivors")
                return result
            if block.is_recovery:
                self._log_decision(op, block, rows, "recovery")
                break
            if not ahead:
                self._log_decision(op, block, rows, "end_of_span")
                break
            if getattr(op, "answer_format", None) == "keys":
                # The M1 keys format can't be continued (its schema is for a
                # first call); the block splits and re-forms.
                self._log_decision(op, block, rows, "keys_format")
                break

            policy = getattr(op, "reform_policy", None) or CostRulePolicy()
            info = self._block_info(block, rows, positions, ahead)
            decision = decide(policy, info)
            self._log_decision(op, block, rows, decision["reason"], info, decision)
            if not decision["keep"]:
                break
            previous = outcome.conversation

        result.passed = [(row, next_index) for row in rows]
        return result

    def _block_info(self, block, rows, positions, ahead) -> BlockInfo:
        """What the strategy sees after a block operator (strategy.BlockInfo;
        BLOCK_OPERATORS.md §4b). `rows`/`positions` are the live rows; `ahead` the
        block operators still ahead in the span."""
        live_own = sum(block.own_tokens.get(p, 0) for p in positions)
        dead_tokens = sum(block.own_tokens.values()) - live_own
        # What splitting would send: the next operator's first call over the
        # live rows, as a re-formed block of them would be built.
        next_op = self.operators[ahead[0]]
        manager = KVMemoryManager.get_instance()
        reform_prompt = next_op.call_prompt(
            list(range(1, len(rows) + 1)), [row.ctx for row in rows], None
        )
        reform_tokens = manager.token_length(manager.apply_chat_template(reform_prompt))
        used, cap = manager.stage_usage(self.stage_id)
        return BlockInfo(
            k=block.k,
            live=len(rows),
            dead_tokens=dead_tokens,
            reform_tokens=reform_tokens,
            reserved_tokens=self.block_tokens(block),
            output_steps_ahead=sum(self.operators[i].reply_budget(len(rows)) for i in ahead),
            admission_blocked=self.admission_blocked,
            kv_used_fraction=(used / cap) if cap else 0.0,
        )

    DECISION_LOG_LIMIT = 50

    def _log_decision(self, op, block, rows, reason, info=None, decision=None):
        """Record why a block went on or split after `op`, in the query stats
        (execution/query_stats.py; BLOCK_OPERATORS.md §4b):
          counters[<op>]["decisions"][reason]  every decision, counted;
          counters["block_decisions"]          the first DECISION_LOG_LIMIT
                                               decisions with their inputs.
        Reasons: keep_cost / split_cost / split_pressure (the cost rule),
        keep_<policy> / split_<policy> (never, always, theta=...), and the
        splits that aren't the policy's: end_of_span (next operator per row,
        or end of stage), no_survivors, recovery, keys_format."""
        stats = query_stats.current_query()
        if stats is None:
            return
        counters = stats.counters.setdefault(query_stats.op_label(op), {})
        decisions = counters.setdefault("decisions", {})
        decisions[reason] = decisions.get(reason, 0) + 1
        log = stats.counters.setdefault("block_decisions", [])
        if len(log) < self.DECISION_LOG_LIMIT:
            entry = {"op": query_stats.op_label(op), "k": block.k, "live": len(rows),
                     "reason": reason}
            if info is not None:
                entry.update(dead_tokens=info.dead_tokens, reform_tokens=info.reform_tokens,
                             reserved_tokens=info.reserved_tokens,
                             output_steps_ahead=info.output_steps_ahead,
                             admission_blocked=info.admission_blocked,
                             kv_used_fraction=round(info.kv_used_fraction, 3))
            if decision is not None:
                entry.update({key: value for key, value in decision.items()
                              if key not in ("keep", "reason")})
            log.append(entry)

    async def run_task(self, task: Task):
        if isinstance(task, BlockTask):
            return await self.run_block(task)

        task.ctx.state.stage_id = self.stage_id

        keep_going = True
        for idx in range(task.op_index, len(self.operators)):
            op = self.operators[idx]
            if keep_going:
                priority = (
                    task.retry_priority
                    if idx == task.op_index and task.retry_priority is not None
                    else -(self.priority_offset + idx)
                )
                # Every LLM call this operator makes for this row is recorded
                # under the operator's label (execution/query_stats.py; design
                # note BLOCK_OPERATORS.md §9). run_task runs in
                # its own asyncio task, so the label stays local to this row.
                label_token = query_stats.set_current_op(op)
                try:
                    keep_going = await op(
                        task.ctx,
                        priority=priority,
                    )
                finally:
                    query_stats.reset_current_op(label_token)
                if keep_going is RETRY_TASK:
                    return RetryTaskResult(
                        ctx=task.ctx,
                        op_index=idx,
                        retain_budget=False,
                    )
                if keep_going is False:
                    return None

        return task.ctx


def stage_builder(operators, stage_id, priority_offset: int = 0):
    return Stage(
        stage_id=stage_id,
        operators=operators,
        priority_offset=priority_offset,
    )


@dataclass
class BlockStageTask:
    """One scheduled block of input tasks for a streaming block stage."""

    items: tuple[Task, ...]
    stage_index: int
    block_id: int
    op_index: int = 0
    retry_priority: int | None = None
    reserved_budget: int = 0
    task_id: int = field(default_factory=lambda: next(_TASK_IDS))

    @property
    def ctx(self):
        """Representative context for scheduler logging."""
        return self.items[0].ctx

    @property
    def trackers(self):
        return ()


@dataclass
class BlockStageResult:
    """Outputs grouped by the input task from which they originated."""

    outputs: list[tuple[Task, list[Any]]]


class BlockStage(Stage):
    """Accumulate input contexts and execute them using a block operator."""

    def __init__(
        self,
        stage_id: int,
        operator,
        priority_offset: int = 0,
        boundary_policy: str = "fixed",
        reform_threshold: float = 0.75,
        linger_ms: float = 10.0,
    ):
        self.operator = operator

        if hasattr(operator, "left_block_size"):
            self.block_size = operator.left_block_size
        else:
            self.block_size = operator.block_size

        if self.block_size < 1:
            raise ValueError("BlockStage block_size must be >= 1")

        valid_policies = {
            "fixed",
            "always_reform",
            "threshold_reform",
        }
        if boundary_policy not in valid_policies:
            raise ValueError(
                f"Unknown boundary policy {boundary_policy!r}; "
                f"expected one of {sorted(valid_policies)}"
            )

        if not 0.0 <= reform_threshold <= 1.0:
            raise ValueError("reform_threshold must be between 0 and 1")

        linger_ms = float(linger_ms)
        if not math.isfinite(linger_ms) or linger_ms < 0:
            raise ValueError("linger_ms must be finite and non-negative")

        self.boundary_policy = boundary_policy
        self.reform_threshold = reform_threshold
        self.linger_ms = linger_ms

        super().__init__(
            stage_id=stage_id,
            operators=(operator,),
            behavior=OpBehavior.BLOCK_STREAMING,
            priority_offset=priority_offset,
        )

        self.pending_inputs: list[Task] = []
        self.pending_since: float | None = None
        self.next_block_id = 0
        self.stats = {
            "input_rows": 0,
            "blocks_emitted": 0,
            "underfilled_blocks": 0,
            "preserved_groups": 0,
            "reformed_groups": 0,
            "block_sizes": [],
            "received_group_sizes": [],
            "candidate_pairs_generated": 0,
            "join_batches": 0,
            "join_batch_sizes": [],
            "matched_pairs": 0,
            "execution_samples": 0,
            "execution_seconds_total": 0.0,
            "execution_seconds_max": 0.0,
        }

    def _enqueue_block(self, items: list[Task]) -> None:
        if not items:
            return

        block_task = BlockStageTask(
            items=tuple(items),
            stage_index=items[0].stage_index,
            block_id=self.next_block_id,
        )
        self.next_block_id += 1
        super().enqueue(block_task)

        self.stats["blocks_emitted"] += 1
        self.stats["input_rows"] += len(items)
        self.stats["block_sizes"].append(len(items))

        if len(items) < self.block_size:
            self.stats["underfilled_blocks"] += 1

    def _append_pending(self, items: list[Task]) -> None:
        if not items:
            return
        if not self.pending_inputs:
            self.pending_since = time.monotonic()
        self.pending_inputs.extend(items)

    def _emit_full_pending(self) -> None:
        while len(self.pending_inputs) >= self.block_size:
            items = self.pending_inputs[:self.block_size]
            del self.pending_inputs[:self.block_size]
            self._enqueue_block(items)
        if not self.pending_inputs:
            self.pending_since = None

    def enqueue(self, task: Task) -> None:
        """Accumulate ungrouped tuple input into dense blocks.

        This is used when the preceding stage does not expose block groups.
        """
        self._append_pending([task])
        self._emit_full_pending()

    def enqueue_group(self, items: list[Task]) -> None:
        """Accept one completed upstream block's output group.

        Fixed boundaries preserve each group.
        Always-reform combines groups into full blocks.
        Threshold-reform combines only groups below the occupancy threshold.
        """
        items = list(items)
        if not items:
            return

        # Record the exact size of each group delivered to this stage,
        # before applying its boundary policy.
        self.stats["received_group_sizes"].append(len(items))

        if self.boundary_policy == "fixed":
            # A pending buffer can exist when input came from a non-block
            # upstream stage. Close it before preserving this explicit group.
            if self.pending_inputs:
                self.flush_pending()

            self.stats["preserved_groups"] += 1
            for start in range(0, len(items), self.block_size):
                self._enqueue_block(items[start:start + self.block_size])
            return

        if self.boundary_policy == "always_reform":
            self.stats["reformed_groups"] += 1
            self._append_pending(items)
            self._emit_full_pending()
            return

        occupancy = min(1.0, len(items) / self.block_size)

        if occupancy < self.reform_threshold:
            self.stats["reformed_groups"] += 1
            self._append_pending(items)
            self._emit_full_pending()
            return

        # This group is sufficiently occupied to preserve. Flush any
        # accumulated low-occupancy groups before preserving this boundary.
        if self.pending_inputs:
            self.flush_pending()

        self.stats["preserved_groups"] += 1
        for start in range(0, len(items), self.block_size):
            self._enqueue_block(items[start:start + self.block_size])

    def flush_pending(self) -> bool:
        """Queue the final underfilled re-formed block."""
        if not self.pending_inputs:
            return False

        items = self.pending_inputs
        self.pending_inputs = []
        self.pending_since = None
        self._enqueue_block(items)
        return True

    def linger_timeout(self, now: float | None = None) -> float | None:
        """Seconds remaining before the pending block must be flushed."""
        if not self.pending_inputs:
            return None
        if self.pending_since is None:
            self.pending_since = time.monotonic()
        if now is None:
            now = time.monotonic()
        deadline = self.pending_since + self.linger_ms / 1000.0
        return max(0.0, deadline - now)

    def flush_if_linger_expired(self, now: float | None = None) -> bool:
        """Flush pending rows if their linger deadline has expired."""
        timeout = self.linger_timeout(now)
        if timeout is None or timeout > 0:
            return False
        return self.flush_pending()

    def has_pending_inputs(self) -> bool:
        return bool(self.pending_inputs)

    def diagnostics(self) -> dict:
        """Return block-boundary and occupancy diagnostics."""
        total_capacity = (
            self.stats["blocks_emitted"] * self.block_size
        )

        average_occupancy = (
            self.stats["input_rows"] / total_capacity
            if total_capacity else 0.0
        )

        average_execution_seconds = (
            self.stats["execution_seconds_total"]
            / self.stats["execution_samples"]
            if self.stats["execution_samples"] else 0.0
        )

        operator_stats = getattr(self.operator, "stats", {})
        if not isinstance(operator_stats, dict):
            operator_stats = {}

        return {
            "boundary_policy": self.boundary_policy,
            "reform_threshold": self.reform_threshold,
            "linger_ms": self.linger_ms,
            "block_size": self.block_size,
            **self.stats,
            "operator_stats": dict(operator_stats),
            "average_occupancy": average_occupancy,
            "average_execution_seconds": average_execution_seconds,
        }

    def clear_tasks(self) -> None:
        super().clear_tasks()
        self.pending_inputs.clear()
        self.pending_since = None
        self.next_block_id = 0
        self.stats = {
            "input_rows": 0,
            "blocks_emitted": 0,
            "underfilled_blocks": 0,
            "preserved_groups": 0,
            "reformed_groups": 0,
            "block_sizes": [],
            "received_group_sizes": [],
            "candidate_pairs_generated": 0,
            "join_batches": 0,
            "join_batch_sizes": [],
            "matched_pairs": 0,
            "execution_samples": 0,
            "execution_seconds_total": 0.0,
            "execution_seconds_max": 0.0,
        }

    @staticmethod
    def _make_map_batch(operator, contexts, block_id):
        from vllm.kalypso.sem_ops.block_join_map import (
            _BlockBatch,
            _BlockRow,
        )
        from vllm.kalypso.sem_ops.block_utils import get_or_assign_row_id

        rows = []
        for offset, ctx in enumerate(contexts):
            row_id = get_or_assign_row_id(ctx)

            rows.append(
                _BlockRow(
                    row_id=row_id,
                    payload=operator._context_text(ctx),
                    order=offset,
                    ctx=ctx,
                )
            )

        return _BlockBatch(
            batch_index=block_id,
            rows=rows,
        )

    def estimate_budget(self, task) -> int:
        """Estimate memory for the actual block or a representative sample."""
        from vllm.kalypso.sem_ops.block import Block, BlockFilter
        from vllm.kalypso.sem_ops.block_join_map import BlockJoin, BlockMap

        if isinstance(task, BlockStageTask):
            contexts = [item.ctx for item in task.items]
            block_id = task.block_id
        else:
            # Used during SemanticPlan's initial memory estimation.
            contexts = [task.ctx] * self.block_size
            block_id = 0

        if not contexts:
            return self.bytes_per_token

        if isinstance(self.operator, BlockFilter):
            block = Block.from_contexts(
                block_id, contexts, persist_ids=False
            )
            return self.operator.estimate_block_budget(block)

        if isinstance(self.operator, BlockMap):
            batch = self._make_map_batch(
                self.operator, contexts, block_id
            )
            return self.operator.estimate_batch_budget(batch)

        if isinstance(self.operator, BlockJoin):
            batches = self.operator.build_join_batches(contexts)

            if not batches:
                return self.bytes_per_token

            # Join candidate batches execute sequentially within this task.
            return max(
                self.operator.estimate_batch_budget(batch)
                for batch, _pair_rows in batches
            )

        raise TypeError(
            f"Unsupported streaming block operator: "
            f"{type(self.operator).__name__}"
        )

    def _record_execution_time(self, elapsed: float) -> None:
        """Accumulate time spent inside block-operator execution calls."""
        self.stats["execution_samples"] += 1
        self.stats["execution_seconds_total"] += elapsed
        self.stats["execution_seconds_max"] = max(
            self.stats["execution_seconds_max"], elapsed
        )

    async def run_task(self, task: BlockStageTask):
        """Execute a block and retain the association with its input tasks."""
        from vllm.kalypso.sem_ops.block import Block, BlockFilter
        from vllm.kalypso.sem_ops.block_join_map import BlockJoin, BlockMap

        contexts = [item.ctx for item in task.items]
        outputs_by_context = {
            id(ctx): [] for ctx in contexts
        }

        for ctx in contexts:
            ctx.state.stage_id = self.stage_id

        if isinstance(self.operator, BlockFilter):
            block = Block.from_contexts(
                task.block_id,
                contexts,
            )
            started_at = time.perf_counter()
            try:
                passed_contexts = await self.operator.execute_block(block)
            finally:
                self._record_execution_time(
                    time.perf_counter() - started_at
                )

            for ctx in passed_contexts:
                outputs_by_context[id(ctx)].append(ctx)

        elif isinstance(self.operator, BlockMap):
            batch = self._make_map_batch(
                self.operator,
                contexts,
                task.block_id,
            )
            started_at = time.perf_counter()
            try:
                values = await self.operator.execute_batch(batch)
            finally:
                self._record_execution_time(
                    time.perf_counter() - started_at
                )

            expected_ids = {row.row_id for row in batch.rows}
            if set(values) != expected_ids:
                raise RuntimeError(
                    "BlockMap result coverage mismatch in BlockStage"
                )

            for row in batch.rows:
                ctx = row.ctx
                mapped = values[row.row_id]

                ctx.input.data = list(ctx.input.data or []) + [{
                    "role": "assistant",
                    "type": "text",
                    "content": mapped,
                }]
                ctx.input.right_data = []
                ctx.output.append({
                    str(self.operator.__class__): mapped
                })

                outputs_by_context[id(ctx)].append(ctx)

            self.operator.stats["rows_processed"] += len(batch.rows)

        elif isinstance(self.operator, BlockJoin):
            batches = self.operator.build_join_batches(contexts)

            self.stats["join_batches"] += len(batches)
            self.stats["candidate_pairs_generated"] += sum(
                len(batch.rows) for batch, _pair_rows in batches
            )
            self.stats["join_batch_sizes"].extend(
                len(batch.rows) for batch, _pair_rows in batches
            )

            for batch, pair_rows in batches:
                started_at = time.perf_counter()
                try:
                    joined_contexts = await self.operator.execute_join_batch(
                        batch,
                        pair_rows,
                    )
                finally:
                    self._record_execution_time(
                        time.perf_counter() - started_at
                    )

                self.stats["matched_pairs"] += len(joined_contexts)

                for joined_ctx in joined_contexts:
                    source_ctx = getattr(
                        joined_ctx,
                        "_block_source_context",
                        None,
                    )

                    if source_ctx is None:
                        raise RuntimeError(
                            "BlockJoin output is missing its source context"
                        )

                    delattr(joined_ctx, "_block_source_context")
                    outputs_by_context[id(source_ctx)].append(joined_ctx)

        else:
            raise TypeError(
                f"Unsupported streaming block operator: "
                f"{type(self.operator).__name__}"
            )

        output_items = list(task.items)

        if (
            isinstance(self.operator, BlockFilter)
            and self.operator.survival_aware_ordering
        ):
            passing_rank = {
                id(ctx): rank
                for rank, ctx in enumerate(passed_contexts)
            }
            original_rank = {
                id(item.ctx): rank
                for rank, item in enumerate(task.items)
            }

            output_items.sort(
                key=lambda item: (
                    passing_rank[id(item.ctx)]
                    if id(item.ctx) in passing_rank
                    else len(passing_rank) + original_rank[id(item.ctx)]
                )
            )

        return BlockStageResult(
            outputs=[
                (item, outputs_by_context[id(item.ctx)])
                for item in output_items
            ]
        )


def block_stage_builder(operator, stage_id, priority_offset: int = 0):
    return BlockStage(
        stage_id=stage_id,
        operator=operator,
        priority_offset=priority_offset,
        boundary_policy=getattr(
            operator, "streaming_boundary_policy", "fixed"
        ),
        reform_threshold=getattr(
            operator, "streaming_reform_threshold", 0.75
        ),
        linger_ms=getattr(operator, "streaming_linger_ms", 10.0),
    )
