import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any

from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.context import SemContext
from vllm.kalypso.sem_ops.base import BaseOp, OpBehavior
from vllm.kalypso.sem_ops.prompt_utils import get_system_prompt
from vllm.kalypso.sem_ops.block_utils import get_or_assign_row_id


class BlockValidationError(ValueError):
    """Raised when an LLM block output violates the block output contract."""


@dataclass(frozen=True)
class BlockRow:
    row_id: str
    ctx: SemContext


@dataclass(frozen=True)
class Block:
    """
    Ordered group of input rows evaluated by one LLM request.
    """

    block_id: int
    rows: tuple[BlockRow, ...]

    @classmethod
    def from_contexts(
        cls,
        block_id: int,
        contexts: list[SemContext],
        *,
        persist_ids: bool = True,
    ) -> "Block":
        rows = []
        seen_ids = set()

        for offset, ctx in enumerate(contexts):
            state = getattr(ctx, "state", None)

            if persist_ids:
                row_id = get_or_assign_row_id(ctx)
            else:
                # Budget estimation can repeat the same context object
                # several times. Use temporary IDs and never mutate it.
                existing = getattr(state, "block_row_id", None)
                source_idx = getattr(state, "idx", -1)
                row_id = (
                    str(existing)
                    if existing is not None
                    else f"R{source_idx}:estimate:{offset}"
                )

                if row_id in seen_ids:
                    row_id = f"R{source_idx}:estimate:{offset}"

            if row_id in seen_ids:
                raise BlockValidationError(
                    f"Duplicate row ID {row_id!r} inside block {block_id}"
                )

            seen_ids.add(row_id)
            rows.append(BlockRow(row_id=row_id, ctx=ctx))

        return cls(
            block_id=block_id,
            rows=tuple(rows),
        )

    @property
    def row_ids(self) -> tuple[str, ...]:
        return tuple(row.row_id for row in self.rows)


@dataclass
class BlockTask:
    """
    One scheduled block = one LLM request.
    """

    parent: "BlockFilter"
    block: Block
    already_ordered: bool = False

    def __post_init__(self):
        self.budget = self.parent.estimate_block_budget(self.block)

    async def __call__(self):
        return await self.parent._run_block(
            self.block,
            already_ordered=self.already_ordered,
        )


class BlockFilter(BaseOp):
    """
    Evaluate multiple rows in one LLM request.

    Input:
        [ctx0, ctx1, ..., ctxB-1]

    Output contract:
        {
            "row_id_0": true,
            "row_id_1": false,
            ...
        }

    The block is valid only when the output contains exactly one
    boolean answer for every expected row ID.
    """

    LOG = True

    def __init__(
        self,
        instruction: str,
        block_size: int = 1,
        max_tokens: int = 128,
        position: int = -1,
        survival_aware_ordering: bool = False,
        ordering_strategy: str | None = None,
        ordering_fallback_probability: float = 0.5,
    ):
        super().__init__(
            behavior=OpBehavior.BLOCKING,
            position=position,
            predicate=True,
        )

        if block_size <= 0:
            raise ValueError("block_size must be > 0")

        if max_tokens <= 0:
            raise ValueError("max_tokens must be > 0")

        self.instruction = instruction
        self.block_size = block_size
        self.max_tokens = max_tokens
        if not isinstance(survival_aware_ordering, bool):
            raise TypeError("survival_aware_ordering must be a bool")

        valid_strategies = {
            "none",
            "survival_probability",
            "expected_prefix",
            "bm25",
            "length_weighted_bm25",
        }

        if ordering_strategy is None:
            ordering_strategy = (
                "expected_prefix"
                if survival_aware_ordering else "none"
            )

        if ordering_strategy not in valid_strategies:
            raise ValueError(
                f"Unknown ordering_strategy {ordering_strategy!r}; "
                f"expected one of {sorted(valid_strategies)}"
            )

        fallback_probability = float(ordering_fallback_probability)
        if (
            not math.isfinite(fallback_probability)
            or not 0.0 <= fallback_probability <= 1.0
        ):
            raise ValueError(
                "ordering_fallback_probability must be finite and in [0, 1]"
            )

        self.ordering_strategy = ordering_strategy
        self.ordering_fallback_probability = fallback_probability
        self.survival_aware_ordering = ordering_strategy != "none"
        self.bm25_diagnostics: dict = {}

        self.stats = {
            "blocks": 0,
            "llm_calls": 0,
            "input_rows": 0,
            "validated_rows": 0,
            "passed_rows": 0,
            "ordering_rows": 0,
            "ordering_fallback_probabilities": 0,
            "ordering_zero_probability_rows": 0,
            "ordering_changed_blocks": 0,
            "ordering_token_length_total": 0,
            "ordering_overhead_seconds": 0.0,
            "ordering_bm25_zero_scores": 0,
            "ordering_bm25_missing_scores": 0,
        }

    def _context_text(self, ctx: SemContext) -> str:
        from vllm.kalypso.sem_ops.block_utils import block_context_text
        return block_context_text(ctx)

    def _order_block(
        self,
        block: Block,
        *,
        count_changed_blocks: bool = True,
    ) -> Block:
        """Order rows using survival estimates or corpus-level BM25 scores."""
        if self.ordering_strategy == "none" or not block.rows:
            return block

        started = time.perf_counter()
        strategy = self.ordering_strategy

        needs_token_length = strategy in {
            "survival_probability",
            "expected_prefix",
            "length_weighted_bm25",
        }
        manager = (
            KVMemoryManager.get_instance()
            if needs_token_length
            else None
        )

        scored_rows = []
        fallback_count = 0
        zero_probability_count = 0
        token_length_total = 0
        zero_bm25_count = 0
        missing_bm25_count = 0

        for original_position, row in enumerate(block.rows):
            state = getattr(row.ctx, "state", None)
            token_length = 0

            if strategy in {"bm25", "length_weighted_bm25"}:
                score_store = getattr(state, "bm25_scores", {})
                if score_store is None:
                    score_store = {}

                if not isinstance(score_store, dict):
                    raise TypeError(
                        "state.bm25_scores must be a dictionary; "
                        f"got {type(score_store).__name__} "
                        f"for row {row.row_id}"
                    )

                raw_score = score_store.get(self.position)

                if raw_score is None:
                    bm25_score = 0.0
                    missing_bm25_count += 1
                else:
                    try:
                        bm25_score = float(raw_score)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Invalid BM25 score for row {row.row_id}: "
                            f"{raw_score!r}"
                        ) from exc

                if not math.isfinite(bm25_score) or bm25_score < 0.0:
                    raise ValueError(
                        "BM25 score must be finite and non-negative; "
                        f"got {bm25_score!r} for row {row.row_id}"
                    )

                if bm25_score == 0.0:
                    zero_bm25_count += 1

                if strategy == "length_weighted_bm25":
                    row_text = self._context_text(row.ctx)
                    token_length = max(
                        0, int(manager.token_length(row_text))
                    )
                    token_length_total += token_length
                    priority = token_length * bm25_score
                else:
                    priority = bm25_score

            else:
                probability = getattr(
                    state, "survival_probability", None
                )

                if probability is None:
                    probability = self.ordering_fallback_probability
                    fallback_count += 1
                else:
                    try:
                        probability = float(probability)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Invalid survival_probability for {row.row_id}: "
                            f"{probability!r}"
                        ) from exc

                if (
                    not math.isfinite(probability)
                    or not 0.0 <= probability <= 1.0
                ):
                    raise ValueError(
                        "survival_probability must be finite and in [0, 1]; "
                        f"got {probability!r} for row {row.row_id}"
                    )

                row_text = self._context_text(row.ctx)
                token_length = max(
                    0, int(manager.token_length(row_text))
                )
                token_length_total += token_length

                if probability == 0.0:
                    zero_probability_count += 1

                if strategy == "survival_probability":
                    priority = probability

                elif strategy == "expected_prefix":
                    if probability == 1.0:
                        priority = (
                            float("inf") if token_length > 0 else 0.0
                        )
                    else:
                        priority = (
                            token_length * probability / (1.0 - probability)
                        )
                else:
                    raise RuntimeError(
                        f"Unhandled ordering strategy: {strategy}"
                    )

            scored_rows.append(
                (priority, original_position, row)
            )

        # Descending score, with original input order breaking ties.
        scored_rows.sort(key=lambda item: (-item[0], item[1]))

        ordered_rows = tuple(item[2] for item in scored_rows)

        original_ids = tuple(row.row_id for row in block.rows)
        ordered_ids = tuple(row.row_id for row in ordered_rows)

        self.stats["ordering_rows"] += len(block.rows)
        self.stats["ordering_fallback_probabilities"] += fallback_count
        self.stats["ordering_zero_probability_rows"] += zero_probability_count
        self.stats["ordering_token_length_total"] += token_length_total
        self.stats["ordering_bm25_zero_scores"] += zero_bm25_count
        self.stats["ordering_bm25_missing_scores"] += missing_bm25_count

        if ordered_ids != original_ids and count_changed_blocks:
            self.stats["ordering_changed_blocks"] += 1

        self.stats["ordering_overhead_seconds"] += (
            time.perf_counter() - started
        )

        return Block(
            block_id=block.block_id,
            rows=ordered_rows,
        )

    def _build_block_prompt(self, block: Block):
        records = [
            {
                "row_id": row.row_id,
                "context": self._context_text(row.ctx),
            }
            for row in block.rows
        ]

        """content = (
            "You are evaluating a semantic filter over multiple independent rows.\n\n"
            "FILTER CONDITION:\n"
            f"{self.instruction}\n\n"
            "ROWS:\n"
            + "\n\n"
            + "\n\n".join(rows)
            + "\n\n"
            "OUTPUT CONTRACT:\n"
            "Return exactly one JSON object.\n"
            "Every key must be one of the provided ROW_ID values.\n"
            "Every row ID must appear exactly once.\n"
            "Do not omit any row.\n"
            "Do not add any extra row IDs.\n"
            "Every value must be a JSON boolean: true or false.\n"
            "Do not include markdown, explanation, or any other text.\n\n"
            "Example format only:\n"
            f'{json.dumps(example)}\n'
        )"""

        """
        example = {row_id: True for row_id in block.row_ids}

        if len(block.rows) == 1:
            output_contract = (
                "\n\nOUTPUT CONTRACT:\n"
                "Return exactly one JSON object and nothing else.\n"
                "This block contains exactly ONE row.\n"
                "Evaluate only that row.\n"
                "Do not provide an explanation.\n"
                "Do not output any other text.\n"
                "Example format only:\n"
                f'{json.dumps(example)}\n'
            )
        else:
            valid_ids = ", ".join(repr(row_id) for row_id in block.row_ids)

            output_contract = (
                "\n\nOUTPUT CONTRACT:\n"
                "Return exactly one JSON object and nothing else.\n"
                f"This block contains exactly {len(block.rows)} row(s).\n"
                f"The only valid row IDs are: [{valid_ids}]\n"
                "Use every valid row ID exactly once.\n"
                "Do not add any other row IDs.\n"
                "Do not omit any valid row ID.\n"
                "Every value must be the JSON boolean true or false.\n"
                "Do not include explanations, markdown, comments, or text outside the JSON object.\n"
                "Example format only:\n"
                f'{json.dumps(example)}\n'
            )
        """
        valid_ids = ", ".join(repr(row_id) for row_id in block.row_ids)

        example = {row_id: True for row_id in block.row_ids}

        if len(block.rows) == 1:
            output_contract = (
                "\n\nOUTPUT CONTRACT:\n"
                "Respond STRICTLY with a valid JSON object matching the example format.\n\n"
                f"This block contains exactly {len(block.rows)} row(s).\n"
                f"Allowed Keys: [{valid_ids}]\n"
                f"Allowed Values: boolean (true or false)\n\n"
                "RULES:\n"
                "1. This block contains exactly ONE row. The key is listed in Allowed Keys. Evaluate only that row.\n"
                "2. Do NOT add extra keys, markdown tags (e.g., ```json), or text before/after the JSON.\n\n"
                f"EXAMPLE OUTPUT FORMAT ONLY:\n"
                f'{json.dumps(example)}\n'
            )
        else:
            output_contract = (
                "\n\nOUTPUT CONTRACT:\n"
                "Respond STRICTLY with a valid JSON object matching the example format.\n\n"
                f"This block contains exactly {len(block.rows)} row(s).\n"
                f"Allowed Keys: [{valid_ids}]\n"
                f"Allowed Values: boolean (true or false)\n\n"
                "RULES:\n"
                "1. You MUST include every key listed in Allowed Keys.\n"
                "2. Do NOT add extra keys, markdown tags (e.g., ```json), or text before/after the JSON.\n\n"
                f"EXAMPLE OUTPUT FORMAT ONLY:\n"
                f'{json.dumps(example)}\n'
            )

        content = (
            "INPUT RECORDS (JSON):\n"
            f"{json.dumps(records, ensure_ascii=False)}\n\n"
            "OPERATION: BLOCK SEMANTIC FILTER\n"
            f"INSTRUCTION: {self.instruction}"
            + output_contract
        )

        return get_system_prompt() + [
            {
                "role": "user",
                "type": "text",
                "content": content,
            }
        ]

    def estimate_block_tokens(self, block: Block) -> int:
        prompt = self._build_block_prompt(block)

        prompt_str = KVMemoryManager.get_instance().apply_chat_template(
            prompt
        )

        prompt_token_len = KVMemoryManager.get_instance().token_length(
            prompt_str
        )

        return prompt_token_len + self.max_tokens

    @staticmethod
    def _remove_code_fence(text: str) -> str:
        text = text.strip()

        if not text.startswith("```"):
            return text

        lines = text.splitlines()

        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        return "\n".join(lines).strip()

    @staticmethod
    def _json_object_hook(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
        result = {}

        for key, value in pairs:
            if key in result:
                raise BlockValidationError(
                    f"Duplicate row ID in LLM output: {key!r}"
                )

            result[key] = value

        return result

    @classmethod
    def validate_output(
        cls,
        text: str,
        expected_ids: tuple[str, ...],
    ) -> dict[str, bool]:
        cleaned = cls._remove_code_fence(text)

        cleaned = re.sub(
            r",\s*([}\]])",
            r"\1",
            cleaned,
        )

        try:
            parsed = json.loads(
                cleaned,
                object_pairs_hook=cls._json_object_hook,
            )
        except json.JSONDecodeError as exc:
            raise BlockValidationError(
                f"Malformed JSON block output: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise BlockValidationError(
                f"Expected JSON object, got {type(parsed).__name__}"
            )

        actual_ids = set(parsed.keys())
        expected_set = set(expected_ids)

        missing = expected_set - actual_ids
        extra = actual_ids - expected_set

        if missing:
            raise BlockValidationError(
                f"Missing row IDs in block output: {sorted(missing)}"
            )

        if extra:
            raise BlockValidationError(
                f"Invented row IDs in block output: {sorted(extra)}"
            )

        normalized = {}

        for row_id in expected_ids:
            value = parsed[row_id]

            if isinstance(value, bool):
                normalized[row_id] = value
                continue

            if isinstance(value, str):
                lowered = value.strip().lower()

                if lowered == "true":
                    normalized[row_id] = True
                    continue

                if lowered == "false":
                    normalized[row_id] = False
                    continue

            raise BlockValidationError(
                f"Row {row_id!r} has invalid boolean value: {value!r}"
            )

        return normalized

    @staticmethod
    def _structured_outputs_for_block(block: Block) -> dict[str, Any]:
        """Constrain generation to the exact row IDs in this block."""
        expected_ids = list(block.row_ids)

        schema = {
            "type": "object",
            "properties": {
                row_id: {"type": "boolean"}
                for row_id in expected_ids
            },
            "required": expected_ids,
            "additionalProperties": False,
        }

        return {"json": schema}

    async def _run_block(
        self,
        block: Block,
        *,
        already_ordered: bool = False,
    ):
        if not block.rows:
            raise BlockValidationError(
                f"Block {block.block_id} is empty"
            )

        executor = block.rows[0].ctx.state.executor
        raw_request = block.rows[0].ctx.state.raw_request

        if not already_ordered:
            block = self._order_block(block)

        prompt = self._build_block_prompt(block)

        self.stats["llm_calls"] += 1

        output = await executor.execute(
            raw_request=raw_request,
            prompt=prompt,
            max_tokens=self.max_tokens,
            pin=False,
            priority=0,
            structured_outputs=self._structured_outputs_for_block(block),
        )

        """
        decisions = self.validate_output(
            output.text or "",
            block.row_ids,
        )
        """
        raw_text = output.text or ""

        print(
            "[block-filter] RAW "
            f"block={block.block_id} "
            f"row_ids={block.row_ids} "
            f"finish_reason={output.finish_reason!r} "
            f"text={raw_text!r}"
        )

        try:
            decisions = self.validate_output(
                raw_text,
                block.row_ids,
            )
        except BlockValidationError as exc:
            print(
                "[block-filter] VALIDATION FAILED "
                f"block={block.block_id} "
                f"row_ids={block.row_ids} "
                f"error={exc} "
                f"raw={raw_text!r}"
            )
            raise

        self.stats["blocks"] += 1
        #self.stats["input_rows"] += len(block.rows)
        self.stats["validated_rows"] += len(block.rows)

        passed_count = sum(
            1 for row_id in block.row_ids
            if decisions[row_id]
        )
        self.stats["passed_rows"] += passed_count

        if self.LOG:
            print(
                "[block-filter] "
                f"block={block.block_id} "
                f"rows={len(block.rows)} "
                f"request_id={output.request_id} "
                f"validated={len(block.rows)} "
                f"passed={passed_count}"
            )

        return block.block_id, [
            (row.ctx, decisions[row.row_id])
            for row in block.rows
        ]
    def estimate_block_budget(self, block: Block) -> int:
        """Estimate the KV memory required by one block request."""
        return (
            self.estimate_block_tokens(block)
            * KVMemoryManager.get_instance().bytes_per_token
        )

    async def execute_block(self, block: Block) -> list[SemContext]:
        """Execute one block and return only the contexts that pass."""
        _, block_results = await self._run_block(block)

        passed_contexts = []

        for ctx, passed in block_results:
            verdict = "true" if passed else "false"

            ctx.output.append({
                str(self.__class__): verdict
            })

            if passed:
                passed_contexts.append(ctx)

        return passed_contexts

    async def __call__(self, ctxs, priority: int = 0):
        from vllm.kalypso.execution.pipeline_execution import BlockingExecutor

        if not isinstance(ctxs, list):
            raise TypeError(
                "BlockFilter expects a list of SemContext objects"
            )

        if not ctxs:
            return []

        """
        blocks = [
            Block.from_contexts(
                block_id=block_id,
                contexts=ctxs[start:start + self.block_size],
            )
            for block_id, start in enumerate(
                range(0, len(ctxs), self.block_size)
            )
        ]

        self.stats = {
            "blocks": 0,
            "llm_calls": 0,
            "input_rows": 0,
            "validated_rows": 0,
            "passed_rows": 0,
            "ordering_rows": 0,
            "ordering_fallback_probabilities": 0,
            "ordering_zero_probability_rows": 0,
            "ordering_changed_blocks": 0,
            "ordering_token_length_total": 0,
            "ordering_overhead_seconds": 0.0,
            "ordering_bm25_zero_scores": 0,
            "ordering_bm25_missing_scores": 0,
        }
        """
        self.stats = {
            "blocks": 0,
            "llm_calls": 0,
            "input_rows": 0,
            "validated_rows": 0,
            "passed_rows": 0,
            "ordering_rows": 0,
            "ordering_fallback_probabilities": 0,
            "ordering_zero_probability_rows": 0,
            "ordering_changed_blocks": 0,
            "ordering_token_length_total": 0,
            "ordering_overhead_seconds": 0.0,
            "ordering_bm25_zero_scores": 0,
            "ordering_bm25_missing_scores": 0,
        }

        # Preserve query-time BM25 index/scoring measurements across
        # the execution statistics reset above.
        self.stats.update(self.bm25_diagnostics)

        print(
            f"[block-filter] RECEIVED ctxs={len(ctxs)} "
            f"block_size={self.block_size}"
        )

        original_blocks = [
            Block.from_contexts(
                block_id=block_id,
                contexts=ctxs[start:start + self.block_size],
            )
            for block_id, start in enumerate(
                range(0, len(ctxs), self.block_size)
            )
        ]

        blocks_already_ordered = False

        if self.ordering_strategy in {
            "bm25",
            "length_weighted_bm25",
        }:
            # Globally rank all input records before creating blocks.
            corpus_block = Block.from_contexts(
                block_id=-1,
                contexts=ctxs,
            )

            ordered_corpus = self._order_block(
                corpus_block,
                count_changed_blocks=False,
            )

            ordered_contexts = [
                row.ctx for row in ordered_corpus.rows
            ]

            blocks = [
                Block.from_contexts(
                    block_id=block_id,
                    contexts=ordered_contexts[start:start + self.block_size],
                )
                for block_id, start in enumerate(
                    range(0, len(ordered_contexts), self.block_size)
                )
            ]

            # Count actual execution blocks affected by global ordering.
            self.stats["ordering_changed_blocks"] += sum(
                new_block.row_ids != old_block.row_ids
                for new_block, old_block in zip(blocks, original_blocks)
            )

            blocks_already_ordered = True
        else:
            blocks = original_blocks

        self.stats["input_rows"] = sum(
            len(block.rows) for block in blocks
        )

        print(
            "[block-filter] CREATED BLOCKS "
            + str([len(block.rows) for block in blocks])
        )

        print(
            f"[block-filter] TOTAL BLOCK ROWS="
            f"{self.stats['input_rows']}"
        )

        results = await BlockingExecutor.execute_tasks(
            seeds=blocks,
            task_builder=lambda block: BlockTask(
                self,
                block,
                already_ordered=blocks_already_ordered,
            ),
        )

        results.sort(key=lambda item: item[0])

        passed_contexts = []

        for _, block_results in results:
            for ctx, passed in block_results:
                verdict = "true" if passed else "false"

                ctx.output.append({
                    str(self.__class__): verdict
                })

                if passed:
                    passed_contexts.append(ctx)

        complete = (
            self.stats["validated_rows"] == self.stats["input_rows"]
            and self.stats["llm_calls"] == self.stats["blocks"]
        )

        print(
            "[block-filter] "
            f"SUMMARY block_size={self.block_size} "
            f"blocks={self.stats['blocks']} "
            f"llm_calls={self.stats['llm_calls']} "
            f"input_rows={self.stats['input_rows']} "
            f"validated_rows={self.stats['validated_rows']} "
            f"passed_rows={self.stats['passed_rows']} "
            f"ordering_strategy={self.ordering_strategy} "
            f"ordering_changed_blocks={self.stats['ordering_changed_blocks']} "
            f"bm25_documents={self.stats.get('bm25_index_documents', 0)} "
            f"bm25_index_build_seconds={self.stats.get('bm25_index_build_seconds', 0.0):.4f} "
            f"bm25_scoring_seconds={self.stats.get('bm25_scoring_seconds', 0.0):.4f} "
            f"bm25_zero_score_rows={self.stats.get('bm25_zero_score_rows', 0)} "
            f"bm25_missing_scores={self.stats['ordering_bm25_missing_scores']} "
            f"complete={complete}"
        )

        if not complete:
            raise BlockValidationError(
                "BlockFilter did not validate a complete result for every input row"
            )

        return passed_contexts
