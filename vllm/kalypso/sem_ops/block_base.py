"""What every block operator shares: one LLM call over the live rows of a block.

Design note: BLOCK_OPERATORS.md §3 (fixed blocks continue as a
conversation), §5 (layout), §8 (formats, dead and unanswered rows).

A block operator (BlockSemFilter, BlockSemMap, BlockSemJoin) evaluates the
live rows of a block in ONE call. The scheduler (controller/stage.py)
owns the block: which rows are in it, their fixed positions 1..k, which are
still alive, and the block's conversation so far. For each call it hands the
operator:
  - `positions`: the live rows' positions in the block, in order;
  - `ctxs`: those rows' ctxs, in the same order;
  - `previous`: the BlockConversation left by the previous block operator on
    this block, or None if this operator is the block's first.
The operator returns a BlockOutcome: one answer per position, plus the new
BlockConversation for the next block operator to continue.

The operator never decides what happens to the rows next (continue as a
block, split, recover, drop): that's the scheduler's and the strategy's job.
It only asks, parses, and records each answered row's result on its ctx
exactly as the per-row operator would, so that a row leaving the block is
indistinguishable from one that ran per row (M1 decision 5).
"""
from dataclasses import dataclass

from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.execution import query_stats

from . import block_prompt
from .prompt_utils import get_system_prompt


@dataclass
class BlockConversation:
    """The block's conversation after a call: the prompt that was sent and
    the reply. The next block operator's prompt is exactly
    `prompt + [assistant: reply] + [its own turn]` (§3), so this call's whole
    prompt is a cached prefix of the next one.

    `noun` is how the rows are called in the turns: "row", or "candidate" for
    a block that came out of a 1 x j join.
    """
    prompt: list
    reply: str
    noun: str = "row"


@dataclass
class BlockOutcome:
    """What one block call decided, by position in the block.

    answers[position] is the operator's result for that row:
      - filter / join: True (passed), False (failed), None (no usable answer);
      - map: True (answered, the answer is on the ctx), None (no answer).
    A None row was left untouched, so the scheduler can re-ask it alone.
    """
    answers: dict
    conversation: BlockConversation
    truncated: bool


class BlockOpMixin:
    """Shared call logic. A subclass provides:

      BLOCK_KIND                      block_prompt.FILTER or block_prompt.MAP
      first_turn(ctxs) -> messages    the full prompt of a block's first call
      noun_for(ctxs) -> str           "row" or "candidate"
      reply_budget(n) -> int          max_tokens for n live rows
      parse(text, positions, truncated) -> {position: parsed value}
      apply_answer(ctx, value) -> awaitable result (see BlockOutcome)

    and sets self.block_size and self.instruction.
    """

    # Kalypso sends every request with frequency_penalty=0.5 and
    # repetition_penalty=1.3 (execution/vllm_executor.py). In a block reply
    # those penalize every row number or "Row <n>:" already written, pushing
    # later rows toward different answers. The block formats were measured
    # without penalties, so block calls turn them off (M1 decision 6).
    SAMPLING_OVERRIDES = {"frequency_penalty": 0.0, "repetition_penalty": 1.0}

    def structured_outputs_for(self, n):
        """vLLM structured-output spec for a call over n rows, or None."""
        return None

    def group_key(self, ctx):
        """Rows with different keys never share a block (None: no constraint).
        The scheduler's admission reads it (Stage.admission_unit)."""
        return None

    def _check_block_args(self, block_size):
        if int(block_size) < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        return int(block_size)

    # ----- prompts -----

    def call_prompt(self, positions, ctxs, previous):
        """The messages to send for this call (§3, §5).

        First block operator (previous is None): condition first, then the
        rows, then the answer format. The rows are numbered 1..len(ctxs),
        which equals `positions` because a block's first call always has all
        its rows alive.
        Later operator: the previous prompt, its reply, and a turn naming only
        the live positions.
        """
        if previous is None:
            return self.first_turn(ctxs)
        turn = block_prompt.continuation_turn(
            self.BLOCK_KIND, self.instruction, positions, noun=previous.noun
        )
        return block_prompt.continue_conversation(previous.prompt, previous.reply, turn)

    def estimate_call_tokens(self, positions, ctxs, previous=None):
        """KV tokens this call needs: the whole prompt (the cached prefix
        included: it occupies KV for the call's whole life) + max output."""
        prompt = self.call_prompt(positions, ctxs, previous)
        manager = KVMemoryManager.get_instance()
        prompt_tokens = manager.token_length(manager.apply_chat_template(prompt))
        return prompt_tokens + self.reply_budget(len(positions))

    # ----- the call -----

    async def run_block_call(self, positions, ctxs, previous=None, priority=0, recovery=False):
        """Ask about the live rows in one call. See the module docstring.

        `recovery` marks a single-row call re-asking a row an earlier call
        left unanswered; it only affects the counters.
        """
        positions = list(positions)
        prompt = self.call_prompt(positions, ctxs, previous)
        # All rows of a query share one request and executor (data/data.py).
        state = ctxs[0].state
        output = await state.executor.execute(
            raw_request=state.raw_request,
            prompt=prompt,
            max_tokens=self.reply_budget(len(positions)),
            # Never pin: nothing is pinned in our setup (virtual_pinning),
            # and the block's KV survives through the prefix cache and the
            # block's reservation (§6).
            pin=False,
            priority=priority,
            # Only the M1 keys format constrains the output (a JSON schema);
            # the M2 formats are plain text ending in DONE.
            structured_outputs=self.structured_outputs_for(len(positions)),
            sampling_overrides=self.SAMPLING_OVERRIDES,
        )
        truncated = output.finish_reason == "length"
        parsed = self.parse(output.text, positions, truncated)

        answers = {}
        for position, ctx in zip(positions, ctxs):
            value = parsed.get(position)
            answers[position] = None if value is None else await self.apply_answer(ctx, value)

        self._count(len(positions), answers, truncated, recovery)
        noun = previous.noun if previous is not None else self.noun_for(ctxs)
        return BlockOutcome(
            answers=answers,
            conversation=BlockConversation(prompt=prompt, reply=output.text or "", noun=noun),
            truncated=truncated,
        )

    def _count(self, k, answers, truncated, recovery):
        """Per-query counters, under this operator's label in the query stats
        (execution/query_stats.py), so concurrent queries don't mix them."""
        stats = query_stats.current_query()
        if stats is None:
            return
        label = query_stats.op_label(self)
        counters = stats.counters.setdefault(label, {
            "calls": 0, "rows": 0, "answered": 0, "passed": 0, "failed": 0,
            "unanswered": 0, "truncated_calls": 0, "recovery_calls": 0,
            "block_sizes": {},
        })
        counters["calls"] += 1
        counters["rows"] += k
        counters["block_sizes"][k] = counters["block_sizes"].get(k, 0) + 1
        values = list(answers.values())
        counters["answered"] += sum(v is not None for v in values)
        counters["passed"] += sum(v is True for v in values)
        counters["failed"] += sum(v is False for v in values)
        counters["unanswered"] += sum(v is None for v in values)
        counters["truncated_calls"] += truncated
        counters["recovery_calls"] += recovery

    # ----- the rows' text in a block's first call (§5, §4b) -----

    def block_layout(self, ctxs):
        """(prefix messages, one text per row) for a block's first call.

        Ordinary rows: the prefix is the system prompt, and each row's text is
        its whole history flattened.

        Rows that came out of a join fanout, all with the same parent (the
        group key puts only such rows in one block): their histories start
        with the same messages, the parent row's own history (e.g. system +
        a contract). The prefix is that shared part, sent ONCE before the
        block's turn, and each row's text is only the rest of its history (its
        candidate and later answers). Without this a block of pairs repeats
        the parent in every row: a measured ContractNLI run sent 107K prompt
        tokens for 76 pairs that way (§4b, finding 4). It also starts the
        prompt with the same tokens as the join call that produced the rows,
        so the parent can be served from the prefix cache.
        """
        histories = [self._history(ctx) for ctx in ctxs]
        parents = {ctx.state.parent_id for ctx in ctxs}
        shared = 1   # the system prompt
        if len(parents) == 1 and None not in parents:
            shortest = min(len(h) for h in histories)
            while (
                shared < shortest - 1   # keep at least one message per row
                and all(h[shared] == histories[0][shared] for h in histories)
            ):
                shared += 1
        texts = [self._flatten(h[shared:]) for h in histories]
        # Ordinary rows get Kalypso's system prompt, exactly as before.
        prefix = get_system_prompt() if shared == 1 else histories[0][:shared]
        return prefix, texts

    def row_own_tokens(self, ctxs):
        """Each row's own tokens in this operator's first call: its text in
        `block_layout` plus its "[Row n]" label. What a dead row leaves behind
        in the block's KV (the cost rule's dead tokens, controller/strategy.py)."""
        manager = KVMemoryManager.get_instance()
        _, texts = self.block_layout(ctxs)
        return [manager.token_length(text) + 4 for text in texts]

    @staticmethod
    def _history(ctx):
        """A row's messages as one list, system prompt first (as Kalypso's
        per-row prompts have it), including the right row of an unmerged
        join pair."""
        messages = list(ctx.input.data) + list(ctx.input.right_data or [])
        if "system" not in messages[0]["role"]:
            messages = get_system_prompt() + messages
        return messages

    # ----- helpers for subclasses -----

    @staticmethod
    def _flatten(messages):
        """Every non-system message's text, joined: a row's content as it
        appears inside a block prompt. For a row whose first block operator
        comes after per-row operators, their questions and answers are part
        of the row's text (the block prompt can't reuse that history's KV
        anyway: it starts with the condition, §5)."""
        return "\n".join(
            str(message["content"])
            for message in messages or []
            if "system" not in message["role"]
        )

    def __call__(self, ctx, priority=0):
        # Every row reaches a block operator inside a block (the scheduler's
        # admission). A single row arriving here is a scheduler bug.
        raise RuntimeError(
            f"{type(self).__name__} runs only on blocks (Stage.admission_unit); "
            "it was called on a single row"
        )
