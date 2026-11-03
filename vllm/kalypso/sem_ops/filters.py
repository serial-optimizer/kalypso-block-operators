import asyncio
import math
import os
import re
from typing import Any, List

import requests

from . import block_prompt
from .base import BaseOp, OpBehavior, OpName
from .block_base import BlockOpMixin
from .prompt_utils import (
    LAYOUTS,
    add_assistant_prompt,
    condition_first_prompt,
    get_data_prompt,
    get_prompt,
    get_system_prompt,
)
from vllm.kalypso.context import (
    RETRY_TASK,
    ExecutionState,
    SemContext,
    SemanticInput,
)
from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.execution import query_stats
from vllm.kalypso.controller.map_estimator import MapRatioEstimator
from vllm.kalypso.execution.pipeline_execution import BlockingExecutor


class SemFilter(BaseOp):

    TRUE = 'true'
    FALSE = 'false'
    LOG = False

    def __init__(
        self,
        instruction,
        negate=False,
        pin=False,
        unpin=False,
        max_tokens=8,
        position=-1,
        predicate=True,
        strict_parse=False,
        layout="kalypso",
    ):
        super().__init__(
            behavior=OpBehavior.TUPLE_INDEPENDENT,
            position=position,
            predicate=predicate,
        )
        self.instruction = instruction
        self.negate = negate
        self.pin = pin
        self.unpin = unpin
        self.max_tokens = max_tokens
        # Opt-in baseline options (BLOCK_OPERATORS.md
        #  §11); the defaults are Kalypso's filter, unchanged.
        #   strict_parse: the reply's first word decides (TRUE/FALSE). By
        #     default a row passes unless "false" appears anywhere in the
        #     reply (BaseOp.predicate_passed), so a reply that answers TRUE
        #     and then explains itself with the word "false" is dropped.
        #   layout: "kalypso" (row first) or "condition_first" (§5).
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}")
        self.strict_parse = strict_parse
        self.layout = layout

    _FIRST_WORD = re.compile(r"\W*(true|false)\b", re.IGNORECASE)

    def predicate_passed(self, verdict):
        if not self.strict_parse:
            return super().predicate_passed(verdict)
        match = self._FIRST_WORD.match(str(verdict).strip())
        if match is None:
            # The per-row path has no "unanswered" outcome (no recovery), so
            # an unparsable reply drops the row, counted so it's visible.
            stats = query_stats.current_query()
            if stats is not None:
                counters = stats.counters.setdefault(query_stats.op_label(self), {})
                counters["unparsed"] = counters.get("unparsed", 0) + 1
        passed = match is not None and match.group(1).lower() == "true"
        return (not passed) if self.negate else passed

    def _build_prompts(self, ctx):
        if self.layout == "condition_first" and not ctx.input.right_data:
            # The history kept after the call is the whole prompt plus the
            # answer (see _run_single), so later operators append to it.
            prompt = condition_first_prompt(self.instruction, ctx.input.data, op=OpName.SEM_FILTER)
            return prompt, prompt
        if ctx.input.right_data:
            joined_data = ctx.input.data + ctx.input.right_data
            data_prompt = joined_data if 'system' in joined_data[0]['role'] else get_system_prompt() + joined_data
            full_prompt = get_prompt(self.instruction, joined_data, op=OpName.SEM_JOIN)
        else:
            data_prompt = ctx.input.data if 'system' in ctx.input.data[0]['role'] else get_system_prompt() + ctx.input.data
            full_prompt = get_prompt(self.instruction, ctx.input.data, op=OpName.SEM_FILTER)
        return data_prompt, full_prompt
    
    def estimate_tokens(self, ctx):
        _, prompt = self._build_prompts(ctx)
            
        prompt_str = KVMemoryManager.get_instance().apply_chat_template(prompt)
        prompt_token_len = KVMemoryManager.get_instance().token_length(prompt_str)

        return prompt_token_len + self.max_tokens


    async def _run_single(self, ctx: SemContext, priority: int = 0):
        data_part, prompt = self._build_prompts(ctx)

        # Data part is only required to bin
        # data_result = await ctx.state.executor.execute(
        #         raw_request=ctx.state.raw_request,
        #         prompt=data_part,
        #         max_tokens=1,
        #         pin=self.pin,
        # )
        output = await ctx.state.executor.execute(
                raw_request=ctx.state.raw_request,
                prompt=prompt,
                max_tokens=self.max_tokens,
                pin=self.pin,
                priority=priority,
        )
        if self.pin:
            ctx.state.pin_req_id = output.request_id

        # appended_prompt, appended_prompt_str = add_assistant_prompt(prompt, output.text)
        verdict = (output.text or "").strip().lower()

        if self.layout == "condition_first" and not ctx.input.right_data:
            # Keep this filter's turn in the row's history (§5, §11), so the
            # next operator's prompt starts with this one.
            ctx.input.data, _ = add_assistant_prompt(prompt, output.text or "")
        else:
            ctx.input.data = prompt[:-1]
        
        if bool(ctx.input.right_data):
            ctx.input.right_data = []

        ctx.output.append({
            str(self.__class__): verdict
        })

        return await self.handle_output(ctx, verdict)

    async def _run_blocking(self, ctxs: List[SemContext]) -> List[SemContext]:
        parent = self

        def build_task(ctx: SemContext):
            class FilterTask:
                def __init__(self):
                    self.ctx = ctx
                    self.budget = (
                        parent.estimate_tokens(ctx)
                        * KVMemoryManager.get_instance().bytes_per_token
                    )

                async def __call__(self):
                    passed = await parent._run_single(self.ctx)
                    return self.ctx if passed else None

            return FilterTask()

        results = await BlockingExecutor.execute_tasks(
            seeds=ctxs,
            task_builder=build_task,
        )
        return [ctx for ctx in results if ctx is not None]

    async def __call__(self, ctx: SemContext | List[SemContext], priority: int = 0):
        if isinstance(ctx, list):
            return await self._run_blocking(ctx)
        return await self._run_single(ctx, priority=priority)


class BlockSemFilter(BlockOpMixin, SemFilter):
    """Semantic filter that evaluates a block of rows in ONE LLM call.

    Two code paths, kept side by side while the scheduler moves to M2:
      - M2 (BLOCK_OPERATORS.md): `run_block_call`, from
        BlockOpMixin (sem_ops/block_base.py). The reply lists the passing
        rows, then DONE (`answer_format="select"`, the default); a later block
        operator can continue the block's conversation (§3).
      - M1 (BLOCK_OPERATORS.md, M1 decisions): `run_block` below, the keys
        format `{"1": bool, ...}` under a JSON schema. Kept to reproduce M1;
        `answer_format="keys"` selects the same format on the M2 path, for a
        block's first call only (the keys schema can't continue a block).

    M1 design, in short:
      - The pipeline scheduler groups up to `block_size` rows waiting at this
        operator into a BlockTask (controller/stage.py) and calls
        `run_block` once per block. `__call__` on a single row is never used.
      - The model returns `{"1": bool, ..., "k": bool}`, enforced by a JSON
        schema (sem_ops/block_prompt.py).
      - Each answered row leaves with the same history and one output entry,
        exactly as SemFilter would leave it, so the per-row maps after it
        work unchanged. Unanswered rows are returned as None and left
        untouched, so the scheduler can re-ask them on their own.

    Not to be confused with SemFilter._run_blocking / BlockingExecutor, which
    run a list of rows one request per row as a materialized (non-pipelined)
    step.
    """

    # Kalypso sends every request with frequency_penalty=0.5 and
    # repetition_penalty=1.3 (execution/vllm_executor.py). In a block answer
    # those penalize each `true`/`false` already written, pushing later rows
    # toward the other answer. The keys format was validated without
    # penalties, so block requests turn them off.
    SAMPLING_OVERRIDES = {"frequency_penalty": 0.0, "repetition_penalty": 1.0}

    # Counters for the current query, printed by SemanticPlan.execute at the
    # end of the query (same pattern as ICPFilter.STATS). "requests" counts
    # block-filter LLM calls, recovery calls included.
    STATS = {
        "requests": 0,                # LLM calls made by this operator
        "rows": 0,                    # rows sent, counting a recovered row twice
        "passed": 0,
        "failed": 0,
        "unanswered": 0,              # rows with no usable answer in a call
        "truncated_requests": 0,      # calls cut off by max_tokens
        "recovery_requests": 0,       # single-row calls re-asking an unanswered row
        "dropped_unanswered": 0,      # rows still unanswered after recovery
        "block_sizes": {},            # {k: number of calls with k rows}
    }

    @classmethod
    def reset_stats(cls):
        for key, value in cls.STATS.items():
            cls.STATS[key] = {} if isinstance(value, dict) else 0

    @classmethod
    def get_stats(cls):
        stats = dict(cls.STATS)
        stats["block_sizes"] = dict(cls.STATS["block_sizes"])
        return stats

    BLOCK_KIND = block_prompt.FILTER
    ANSWER_FORMATS = ("select", "keys")

    def __init__(self, instruction, block_size, position=-1, predicate=True,
                 answer_format="select"):
        block_size = self._check_block_args(block_size)
        # 10-26 review finding 3: the block path implements only a plain
        # predicate filter. predicate=False would make handle_output return
        # the ctx, which the scheduler would read as "passed"; negate isn't
        # applied by the block parsers. Neither is built by parse_ops; refuse
        # them instead of silently doing the wrong thing. (pin can be set
        # later by parse_ops' apply_pin_unpin; block calls never pin, by
        # design, see BlockOpMixin.run_block_call.)
        if not predicate:
            raise ValueError("BlockSemFilter supports only predicate=True")
        if answer_format not in self.ANSWER_FORMATS:
            raise ValueError(f"answer_format must be one of {self.ANSWER_FORMATS}")
        # max_tokens is per call and depends on the block's row count
        # (reply_budget), so the query's filter max_tokens is not used here.
        super().__init__(
            instruction=instruction,
            max_tokens=block_prompt.block_max_tokens(1),
            position=position,
            predicate=predicate,
        )
        self.block_size = block_size
        self.answer_format = answer_format

    # ----- M2 hooks for BlockOpMixin (sem_ops/block_base.py) -----

    def noun_for(self, ctxs):
        return "row"

    def group_key(self, ctx):
        """Rows a block may mix (BlockOpMixin.group_key). Ordinary rows have
        parent_id None, so any rows at this operator mix, as before. Rows that
        came out of a join fanout are grouped by their parent, so a block of
        them can send the parent's history once (block_layout; BLOCK_OPERATORS.md
        §4b, finding 4)."""
        return ctx.state.parent_id

    def first_turn(self, ctxs):
        if self.answer_format == "keys":
            # M1, unchanged: system prompt + condition + flattened rows.
            texts = [self._row_text(ctx) for ctx in ctxs]
            return block_prompt.block_filter_prompt(self.instruction, texts)
        prefix, texts = self.block_layout(ctxs)
        return prefix + [
            block_prompt.rows_turn(block_prompt.FILTER, self.instruction, texts)
        ]

    def call_prompt(self, positions, ctxs, previous):
        if previous is not None and self.answer_format == "keys":
            raise ValueError("the keys format (M1) can't continue a block")
        return super().call_prompt(positions, ctxs, previous)

    def reply_budget(self, n):
        if self.answer_format == "keys":
            return block_prompt.block_max_tokens(n)
        return block_prompt.select_max_tokens(n)

    def structured_outputs_for(self, n):
        if self.answer_format == "keys":
            return {"json": block_prompt.block_answer_schema(n)}
        return None

    def parse(self, text, positions, truncated):
        if self.answer_format == "keys":
            # Keys are 1..k, which equal the positions on a block's first call.
            values = block_prompt.parse_block_answer(text, len(positions), truncated=truncated)
            return dict(zip(positions, values))
        return block_prompt.parse_selection(text, positions, truncated=truncated)

    async def run_block_call(self, positions, ctxs, previous=None, priority=0, recovery=False):
        outcome = await super().run_block_call(
            positions, ctxs, previous=previous, priority=priority, recovery=recovery
        )
        if self.answer_format == "keys":
            # Keep M1's class counters for the M1 format (printed as
            # "[query] BlockSemFilter stats="), so M1 runs report as before.
            # The M2 counters are in the query stats.
            self._record(len(positions), list(outcome.answers.values()),
                         outcome.truncated, recovery)
        return outcome

    async def apply_answer(self, ctx, passed):
        """Leave an answered row exactly as SemFilter would (M1 decision 5):
        history = system prompt + the row's own messages (joined with the
        right row after a join), nothing from the block; one output entry;
        handle_output to release a failed row's earlier pin, if any."""
        data_prompt, _ = self._build_prompts(ctx)
        ctx.input.data = data_prompt
        if ctx.input.right_data:
            ctx.input.right_data = []
        ctx.output.append({str(self.__class__): "true" if passed else "false"})
        return await self.handle_output(ctx, passed)

    @staticmethod
    def _row_text(ctx):
        """The row's own content, as it appears inside a block prompt.

        This is every non-system message of the row's history (plus the
        right-hand row after a join, as SemFilter includes it), flattened to
        text. For M1's MEDEC query the filter is the first operator, so this
        is just the row's CONTEXT message. A block filter placed after a map
        would flatten that map's question and answer into the row's text.
        """
        messages = list(ctx.input.data) + list(ctx.input.right_data or [])
        return "\n".join(
            message["content"]
            for message in messages
            if "system" not in message["role"]
        )

    def _block_prompt(self, ctxs):
        return block_prompt.block_filter_prompt(
            self.instruction,
            [self._row_text(ctx) for ctx in ctxs],
        )

    def estimate_block_tokens(self, ctxs):
        """KV tokens one call over these rows needs: prompt + max output."""
        prompt = self._block_prompt(ctxs)
        manager = KVMemoryManager.get_instance()
        prompt_token_len = manager.token_length(manager.apply_chat_template(prompt))
        return prompt_token_len + block_prompt.block_max_tokens(len(ctxs))

    def estimate_tokens(self, ctx):
        # Per-row estimates (the planner's stage minimum, a stalled-queue
        # report) see this operator as a block of one, in the format it
        # actually sends (M2 select, or M1 keys).
        return self.estimate_call_tokens([1], [ctx])

    async def run_block(self, ctxs, priority=0, recovery=False):
        """Evaluate the condition on every row in one call.

        Returns one entry per row, in order: True (passed), False (failed),
        or None (no usable answer; the row is left untouched for recovery).
        `recovery` marks a single-row call re-asking a row that a previous
        block left unanswered; it only affects the counters.
        """
        k = len(ctxs)
        # All rows of a query share one request and executor (data/data.py).
        state = ctxs[0].state
        output = await state.executor.execute(
            raw_request=state.raw_request,
            prompt=self._block_prompt(ctxs),
            max_tokens=block_prompt.block_max_tokens(k),
            # Never pin a block: its KV isn't a prefix of any row's later
            # prompts (M1 decision 5).
            pin=False,
            priority=priority,
            structured_outputs={"json": block_prompt.block_answer_schema(k)},
            sampling_overrides=self.SAMPLING_OVERRIDES,
        )
        truncated = output.finish_reason == "length"
        answers = block_prompt.parse_block_answer(output.text, k, truncated=truncated)

        results = []
        for ctx, answer in zip(ctxs, answers):
            if answer is None:
                results.append(None)
                continue
            # Same history SemFilter leaves (its prompt[:-1]): the system
            # prompt and the row's own messages, nothing from the block.
            data_prompt, _ = self._build_prompts(ctx)
            ctx.input.data = data_prompt
            if ctx.input.right_data:
                ctx.input.right_data = []
            ctx.output.append({str(self.__class__): "true" if answer else "false"})
            # handle_output unpins a failed row's earlier pin, if any.
            results.append(await self.handle_output(ctx, answer))

        self._record(k, results, truncated, recovery)
        if self.LOG:
            print(
                "[sem-op] BlockSemFilter "
                f"k={k} recovery={recovery} finish_reason={output.finish_reason} "
                f"answers={results} text={output.text!r}"
            )
        return results

    @classmethod
    def _record(cls, k, results, truncated, recovery):
        stats = cls.STATS
        stats["requests"] += 1
        stats["rows"] += k
        stats["block_sizes"][k] = stats["block_sizes"].get(k, 0) + 1
        stats["passed"] += sum(result is True for result in results)
        stats["failed"] += sum(result is False for result in results)
        unanswered = sum(result is None for result in results)
        stats["unanswered"] += unanswered
        stats["truncated_requests"] += truncated
        if recovery:
            stats["recovery_requests"] += 1
            # The scheduler drops a row still unanswered after recovery.
            stats["dropped_unanswered"] += unanswered

    async def __call__(self, ctx, priority: int = 0):
        # The scheduler admits rows at a block operator only as BlockTasks
        # (Stage.admission_unit) and calls run_block. Reaching this means a
        # row bypassed block formation; fail loudly instead of quietly
        # running a different filter and skewing the measurements.
        raise RuntimeError(
            "BlockSemFilter runs only through Stage.run_block; "
            "a row reached it outside a BlockTask."
        )


class BlockSemJoin(BlockSemFilter):
    """1 x j block join: one left row and j right rows in ONE LLM call.

    Design note: BLOCK_OPERATORS.md §1 (what was tried: 1 x 10
    was the best layout measured; k x j lost pairs) and §8 (format).

    Where it sits in a plan. Kalypso's join is a fanout (CartesianProduct or
    IndexedCartesianProduct) that turns each left row into one pair per
    right row, followed by a per-pair filter. This operator replaces that
    per-pair filter. The fanout gives every pair of one left row the same
    `state.parent_id`, and `group_key` makes the scheduler build each block
    only from pairs with the same parent, so a block is exactly
    "left row x up to j right rows" (j = block_size).

    Prompt (§5): the left row's own history first, as Kalypso builds join
    pairs (contract first). Every block of the same left row starts with it,
    and if the left row went through per-row operators before the join, its
    history is already in the prefix cache. Then one user message with the
    condition, the numbered candidates and the answer format: the numbers of
    the matching candidates, then DONE.

    A matching pair leaves exactly as the per-pair SemFilter leaves it (left
    and right joined in its history, one output entry). A later block
    operator can continue this block's conversation; its turns call the rows
    "candidates".
    """

    def __init__(self, instruction, block_size, position=-1):
        super().__init__(instruction, block_size, position=position)

    def group_key(self, ctx):
        return ctx.state.parent_id

    def noun_for(self, ctxs):
        return "candidate"

    def first_turn(self, ctxs):
        parents = {ctx.state.parent_id for ctx in ctxs}
        if len(parents) != 1:
            raise ValueError(
                "BlockSemJoin needs the pairs of exactly one left row in a block "
                f"(parent_ids {parents}); the join fanout must set state.parent_id"
            )
        # parent_id None only reaches here in plan-time estimates: when a
        # query starts with a join, build() runs the fanout as a separate
        # step and estimates the join's stage on the left rows themselves
        # (plan.py, build). Those rows have no right row yet; the estimate is
        # the left row's history plus the turn.
        left = list(ctxs[0].input.data)
        if "system" not in left[0]["role"]:
            left = get_system_prompt() + left
        candidates = [self._flatten(ctx.input.right_data) for ctx in ctxs]
        return left + [block_prompt.join_turn(self.instruction, candidates)]

    def row_own_tokens(self, ctxs):
        """A candidate's own tokens: its right row's text (+ its label). The
        left row is shared by the whole block, so a failed candidate leaves
        only this behind (the cost rule's dead tokens, §4b finding 1)."""
        manager = KVMemoryManager.get_instance()
        return [manager.token_length(self._flatten(ctx.input.right_data)) + 4 for ctx in ctxs]

    def estimate_tokens(self, ctx):
        # Per-row estimate (the planner's stage minimum): a block of one pair.
        return self.estimate_call_tokens([1], [ctx])


class ICPFilter(BaseOp):
    LOG = False
    STATS = {
        "called": 0,
        "fallback": 0,
        "accepted": 0,
        "rejected": 0,
        "helper_positive": 0,
        "helper_negative": 0,
        "fallback_accepted": 0,
        "fallback_rejected": 0,
    }

    @classmethod
    def reset_stats(cls):
        for key in cls.STATS:
            cls.STATS[key] = 0

    @classmethod
    def get_stats(cls):
        return dict(cls.STATS)

    @classmethod
    def _record(cls, resolved_by, passed):
        cls.STATS["called"] += 1
        cls.STATS["accepted" if passed else "rejected"] += 1

        if resolved_by == "icp_helper_positive":
            cls.STATS["helper_positive"] += 1
        elif resolved_by == "icp_helper_negative":
            cls.STATS["helper_negative"] += 1
        elif resolved_by == "icp_oracle_fallback":
            cls.STATS["fallback"] += 1
            cls.STATS["fallback_accepted" if passed else "fallback_rejected"] += 1

        if cls.LOG:
            print(f"[sem-op] ICPFilter stats={cls.STATS}")

    def __init__(
        self,
        instruction,
        low_threshold,
        high_threshold,
        max_tokens=8,
        position=-1,
        predicate=True,
    ):
        super().__init__(
            behavior=OpBehavior.TUPLE_INDEPENDENT,
            position=position,
            predicate=predicate,
        )
        if low_threshold is None or high_threshold is None:
            raise ValueError("ICPFilter requires both low_threshold and high_threshold.")
        if low_threshold > high_threshold:
            raise ValueError("ICPFilter requires low_threshold <= high_threshold.")
        self.instruction = instruction
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.max_tokens = max_tokens
        self.oracle_filter = SemFilter(
            instruction=instruction,
            max_tokens=max_tokens,
            position=position,
        )

    def estimate_tokens(self, ctx):
        score = ctx.state.helper_score
        if score is not None and (
            score >= self.high_threshold or score <= self.low_threshold
        ):
            return 1
        return self.oracle_filter.estimate_tokens(ctx)

    async def __call__(self, ctx: SemContext, priority: int = 0):
        score = ctx.state.helper_score
        if score is None:
            raise ValueError("ICPFilter expected helper_score on context state.")

        if score >= self.high_threshold:
            self._record("icp_helper_positive", True)
            ctx.output.append({
                str(self.__class__): {
                    "resolved_by": "icp_helper_positive",
                    "score": score,
                }
            })
            return await self.handle_output(ctx, True)

        if score <= self.low_threshold:
            self._record("icp_helper_negative", False)
            ctx.output.append({
                str(self.__class__): {
                    "resolved_by": "icp_helper_negative",
                    "score": score,
                }
            })
            return await self.handle_output(ctx, False)

        passed = await self.oracle_filter(ctx, priority=priority)
        self._record("icp_oracle_fallback", passed)
        ctx.output.append({
            str(self.__class__): {
                "resolved_by": "icp_oracle_fallback",
                "score": score,
            }
        })
        return await self.handle_output(ctx, passed)


class CascadeOperator(BaseOp):
    TRUE = 'true'
    FALSE = 'false'
    LOG = True
    delegate_to_main_count = 0
    STATS = {
        "called": 0,
        "fallback": 0,
        "accepted": 0,
        "rejected": 0,
        "helper_accepted": 0,
        "helper_rejected": 0,
        "fallback_accepted": 0,
        "fallback_rejected": 0,
    }

    @classmethod
    def reset_stats(cls):
        cls.delegate_to_main_count = 0
        for key in cls.STATS:
            cls.STATS[key] = 0

    @classmethod
    def get_stats(cls):
        return dict(cls.STATS)

    @classmethod
    def _record(cls, resolved_by, passed):
        cls.STATS["called"] += 1
        cls.STATS["accepted" if passed else "rejected"] += 1

        if resolved_by == "main":
            cls.STATS["fallback"] += 1
            cls.STATS["fallback_accepted" if passed else "fallback_rejected"] += 1
        else:
            cls.STATS["helper_accepted" if passed else "helper_rejected"] += 1

    def __init__(
        self,
        instruction,
        negate=False,
        pin=False,
        unpin=False,
        model_name=None,
        api_base=None,
        api_port=None,
        max_tokens=8,
        temperature=0,
        seed=42,
        low_threshold=None,
        high_threshold=None,
        position=-1,
        predicate=True,
    ):
        super().__init__(
            behavior=OpBehavior.TUPLE_INDEPENDENT,
            position=position,
            predicate=predicate,
        )
        self.instruction = instruction
        self.negate = negate
        self.pin = pin
        self.unpin = unpin
        self.model_name = (
            model_name
            or os.environ.get("SEMOPS_CASCADE_MODEL")
            or os.environ.get("SEMOPS_ICP_VLLM_MODEL")
            or "meta-llama/Llama-3.1-8B-Instruct"
        )
        self.api_base = (
            api_base
            or os.environ.get("SEMOPS_CASCADE_API_BASE")
            or os.environ.get("SEMOPS_ICP_VLLM_API_BASE")
            or os.environ.get("VLLM_8B_API_BASE")
            or (
                f"http://localhost:{api_port}/v1"
                if api_port is not None
                else "http://localhost:8004/v1"
            )
        )
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        if (self.low_threshold is None) != (self.high_threshold is None):
            raise ValueError("low_threshold and high_threshold must be provided together.")
        if (
            self.low_threshold is not None
            and self.high_threshold is not None
            and self.low_threshold > self.high_threshold
        ):
            raise ValueError("low_threshold must be <= high_threshold.")

    def _build_prompts(self, ctx):
        if ctx.input.right_data:
            joined_data = ctx.input.data + ctx.input.right_data
            data_prompt = joined_data if 'system' in joined_data[0]['role'] else get_system_prompt() + joined_data
            full_prompt = get_prompt(self.instruction, joined_data, op=OpName.SEM_JOIN)
        else:
            data_prompt = ctx.input.data if 'system' in ctx.input.data[0]['role'] else get_system_prompt() + ctx.input.data
            full_prompt = get_prompt(self.instruction, ctx.input.data, op=OpName.SEM_FILTER)
        return data_prompt, full_prompt

    def estimate_tokens(self, ctx):
        _, prompt = self._build_prompts(ctx)
        prompt_str = KVMemoryManager.get_instance().apply_chat_template(prompt)
        prompt_token_len = KVMemoryManager.get_instance().token_length(prompt_str)
        return prompt_token_len + self.max_tokens

    @staticmethod
    def _get_attr_or_key(obj, key, default=None):
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @classmethod
    def _normalize_logprob_token(cls, token):
        if token is None:
            return ""
        return str(token).replace("Ġ", " ").replace("▁", " ").strip().lower()

    @classmethod
    def _extract_first_token_probs(cls, response):
        choices = cls._get_attr_or_key(response, "choices", [])
        if not choices:
            return None

        choice = choices[0]
        logprobs = cls._get_attr_or_key(choice, "logprobs")
        if logprobs is None:
            return None

        content = cls._get_attr_or_key(logprobs, "content")
        if not content:
            return None

        first = content[0]
        top_logprobs = cls._get_attr_or_key(first, "top_logprobs", []) or []
        token_logprobs = list(top_logprobs)
        if cls._get_attr_or_key(first, "token") is not None:
            token_logprobs.append(first)

        probs = {}
        top_token = cls._normalize_logprob_token(cls._get_attr_or_key(first, "token"))
        top_logprob = cls._get_attr_or_key(first, "logprob")
        for item in token_logprobs:
            token = cls._normalize_logprob_token(cls._get_attr_or_key(item, "token"))
            logprob = cls._get_attr_or_key(item, "logprob")
            if token in (cls.TRUE, cls.FALSE) and logprob is not None:
                probs[token] = max(probs.get(token, 0.0), math.exp(logprob))

        true_prob = probs.get(cls.TRUE, 0.0)
        false_prob = probs.get(cls.FALSE, 0.0)
        if true_prob > 0.0 and false_prob > 0.0:
            normalized_true_prob = true_prob / (true_prob + false_prob)
        else:
            normalized_true_prob = true_prob

        return {
            "top_token": top_token,
            "top_prob": math.exp(top_logprob) if top_logprob is not None else None,
            "true_prob": normalized_true_prob,
            "false_prob": false_prob,
        }

    def _call_vllm(self, messages):
        try:
            import litellm
        except ImportError as exc:
            raise RuntimeError(
                "CascadeOperator requires litellm in this environment."
            ) from exc

        use_thresholds = self.low_threshold is not None and self.high_threshold is not None
        completion_kwargs = {
            "model": f"hosted_vllm/{self.model_name}",
            "messages": messages,
            "api_base": self.api_base,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "seed": self.seed,
        }
        if use_thresholds:
            completion_kwargs.update({
                "logprobs": True,
                "top_logprobs": 20,
            })

        response = litellm.completion(**completion_kwargs)
        if not response.choices:
            return "", None

        choice = response.choices[0]
        message = self._get_attr_or_key(choice, "message", {})
        content = self._get_attr_or_key(message, "content", "") or ""
        return content, self._extract_first_token_probs(response) if use_thresholds else None

    async def _fallback_to_main_executor(self, ctx, prompt, priority):
        type(self).delegate_to_main_count += 1
        output = await ctx.state.executor.execute(
            raw_request=ctx.state.raw_request,
            prompt=prompt,
            max_tokens=self.max_tokens,
            pin=self.pin,
            priority=priority,
        )
        if self.pin:
            ctx.state.pin_req_id = output.request_id
        return (output.text or "").strip().lower(), "main"

    def _resolve_with_thresholds(self, helper_probs):
        if self.low_threshold is None or self.high_threshold is None:
            return None
        if helper_probs is None:
            return None

        top_token = helper_probs["top_token"]
        if top_token not in (self.TRUE, self.FALSE):
            return None

        true_prob = helper_probs["true_prob"]
        if true_prob >= self.high_threshold:
            return True, true_prob
        if true_prob <= self.low_threshold:
            return False, true_prob
        return None, true_prob

    async def __call__(self, ctx: SemContext, priority: int = 0):
        _, prompt = self._build_prompts(ctx)
        output_text, helper_probs = await asyncio.to_thread(self._call_vllm, prompt)
        verdict = output_text.strip().lower()

        if self.low_threshold is None and self.high_threshold is None:
            passed = self.FALSE not in verdict
            resolved_by = "helper"
            positive_prob = None
        else:
            resolved = self._resolve_with_thresholds(helper_probs)
            print(resolved)
            if resolved is None or resolved[0] is None:
                verdict, resolved_by = await self._fallback_to_main_executor(ctx, prompt, priority)
                passed = self.FALSE not in verdict
                positive_prob = resolved[1] if resolved is not None else None
            else:
                passed, positive_prob = resolved
                resolved_by = "helper"

            
            if self.LOG:
                print(
                    "[cascade-op] "
                    f"model={self.model_name}"
                    f"verdict={verdict!r} resolved_by={resolved_by} "
                    f"positive_prob={positive_prob}"
                )

        ctx.input.data = prompt[:-1]
        if bool(ctx.input.right_data):
            ctx.input.right_data = []

        if self.negate:
            passed = not passed
        type(self)._record(resolved_by, passed)

        ctx.output.append({
            str(self.__class__): verdict,
            "cascade_resolved_by": resolved_by,
            "cascade_positive_prob": positive_prob,
            "cascade_delegate_to_main_count": type(self).delegate_to_main_count,
        })

        return await self.handle_output(ctx, passed)
