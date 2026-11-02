"""Source adaptation and execution for block-filter plans."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic

from vllm.kalypso.blocks.errors import BlockConfigurationError, BlockOutputError
from vllm.kalypso.blocks.packing import pack_source_rows, split_selection
from vllm.kalypso.blocks.stats import BlockExecutionStats
from vllm.kalypso.blocks.types import (
    BlockBatch,
    BlockRow,
    RowMessage,
    source_row,
)
from vllm.kalypso.controller.block_plan import BlockPlan
from vllm.kalypso.blocks.protocol import BlockRuntime
from vllm.kalypso.blocks.types import FilterBlockResult


@dataclass(frozen=True)
class BlockExecutionResult:
    contexts: list
    stats: BlockExecutionStats


def snapshot_source_contexts(contexts) -> tuple[tuple[BlockRow, ...], dict[str, object]]:
    """Assign query-local stable IDs and preserve original contexts by ID."""
    rows: list[BlockRow] = []
    context_by_id = {}
    for index, context in enumerate(contexts):
        row_id = f"r{index}"
        messages = getattr(context.input, "data", None)
        if not isinstance(messages, list) or not messages:
            raise BlockConfigurationError(
                f"source row {row_id} must contain text messages"
            )
        row_messages = []
        for message in messages:
            if not isinstance(message, dict):
                raise BlockConfigurationError(
                    f"source row {row_id} contains an unsupported message"
                )
            if message.get("type", "text") != "text":
                raise BlockConfigurationError(
                    f"source row {row_id} contains non-text content"
                )
            row_messages.append(
                RowMessage(message.get("role"), message.get("content"))
            )
        row = source_row(
            row_id,
            tuple(row_messages),
            right_data=getattr(context.input, "right_data", ()),
        )
        row = BlockRow(
            row.row_id,
            row.messages,
            row.source_messages,
            row.map_results,
            order_key=(index,),
            original_idx=getattr(context.state, "idx", None),
        )
        rows.append(row)
        context_by_id[row_id] = context
    return tuple(rows), context_by_id


async def execute_block_chain(
    plan: BlockPlan,
    contexts,
    runtime: BlockRuntime,
    new_block_id: Callable[[str | None], str],
    stats: BlockExecutionStats | None = None,
    query_id: str | None = None,
) -> BlockExecutionResult:
    """Run a bounded concurrent filter pipeline and adapt final survivors."""
    stats = stats or BlockExecutionStats()
    stats.query_id = query_id
    started_at = monotonic()
    if not plan.operators:
        return BlockExecutionResult(list(contexts), stats)
    rows, context_by_id = snapshot_source_contexts(contexts)
    stats.input_rows = len(rows)
    history: dict[str, dict[int, tuple[str, object, str]]] = {
        row.row_id: {} for row in rows
    }

    queues = [
        asyncio.Queue(maxsize=operator.config.block.queue_capacity)
        for operator in plan.operators
    ]
    stop_counts = [0 for _ in plan.operators]
    final_rows: dict[str, BlockRow] = {}
    stop = object()
    outstanding_reservation_bytes = 0

    def stage_stats_for(operator):
        metric_key = f"{operator.position}:{type(operator).__name__}"
        return stats.operator_stats.setdefault(
            metric_key,
            {
                "operator_position": operator.position,
                "operator": type(operator).__name__,
                "input_envelopes": 0,
                "input_rows": 0,
                "output_envelopes": 0,
                "output_rows": 0,
                "calls_submitted": 0,
                "calls_completed": 0,
                "calls_failed": 0,
                "output_validation_failures": 0,
                "engine_failures": 0,
                "prompt_tokens": 0,
                "actual_prompt_tokens": 0,
                "output_tokens": 0,
                "reserved_output_tokens": 0,
                "request_wall_seconds": 0.0,
                "admission_wait_seconds": 0.0,
                "queue_wait_seconds": 0.0,
                "fit_splits": 0,
                "blocks_evaluated": 0,
                "occupancy_rows": 0,
                "occupancy_histogram": {},
                "finish_reasons": {},
                "first_start_seconds": None,
                "last_finish_seconds": None,
            },
        )

    async def enqueue(stage_index: int, item) -> None:
        before = monotonic()
        await queues[stage_index].put(item)
        waited = monotonic() - before
        stats.queue_wait_seconds += waited
        operator = plan.operators[stage_index]
        stage_stats = stage_stats_for(operator)
        stage_stats["queue_wait_seconds"] += waited
        if item is not stop:
            key = str(stage_index)
            stats.queue_peak[key] = max(
                stats.queue_peak.get(key, 0), queues[stage_index].qsize()
            )

    async def publish(stage_index: int, batch: BlockBatch) -> None:
        if stage_index + 1 < len(queues):
            await enqueue(stage_index + 1, batch)
            stats.output_envelopes += 1
        else:
            active_rows = {
                batch.envelope.rows[position].row_id: batch.envelope.rows[position]
                for position in batch.active_positions
            }
            if active_rows and stats.first_final_row_seconds is None:
                elapsed = monotonic() - started_at
                stats.first_final_row_seconds = elapsed
                stats.first_final_survivor_seconds = elapsed
            duplicate_ids = final_rows.keys() & active_rows.keys()
            if duplicate_ids:
                raise RuntimeError(
                    f"duplicate final block publication for row {sorted(duplicate_ids)[0]}"
                )
            final_rows.update(active_rows)
            stats.output_envelopes += 1

    async def run_worker(stage_index: int) -> None:
        nonlocal outstanding_reservation_bytes
        operator = plan.operators[stage_index]
        stage_stats = stage_stats_for(operator)
        queue = queues[stage_index]
        while True:
            item = await queue.get()
            if item is stop:
                queue.task_done()
                stop_counts[stage_index] += 1
                if (
                    stop_counts[stage_index] == operator.config.block.concurrency
                    and stage_index + 1 < len(queues)
                ):
                    downstream = queues[stage_index + 1]
                    for _ in range(
                        plan.operators[stage_index + 1].config.block.concurrency
                    ):
                        await enqueue(stage_index + 1, stop)
                return

            try:
                stats.input_envelopes += 1
                stage_stats["input_envelopes"] += 1
                active_row_count = (
                    len(item.block.active_positions)
                    if hasattr(item, "block")
                    else len(item.active_positions)
                )
                stage_stats["input_rows"] += active_row_count
                stats.stage_started.setdefault(str(operator.position), monotonic())
                if stage_stats["first_start_seconds"] is None:
                    stage_stats["first_start_seconds"] = monotonic() - started_at
                if stage_index == 0:
                    calls = (item,)
                else:
                    batch = item
                    if not batch.active_positions:
                        stats.empty_blocks_bypassed += 1
                        await publish(stage_index, batch)
                        continue
                    calls = split_selection(batch, operator, runtime, new_block_id)

                split_count = 0
                for call in calls:
                    acquired = False
                    reserved = False
                    manager = runtime.memory_manager
                    try:
                        if manager is not None:
                            admission_started = monotonic()
                            await manager.allocate(call.estimated_kv_bytes)
                            admission_wait = monotonic() - admission_started
                            stats.admission_wait_seconds += admission_wait
                            stage_stats["admission_wait_seconds"] += admission_wait
                            acquired = True
                        outstanding_reservation_bytes += call.estimated_kv_bytes
                        reserved = True
                        stats.peak_estimated_outstanding_reservation_bytes = max(
                            stats.peak_estimated_outstanding_reservation_bytes,
                            outstanding_reservation_bytes,
                        )
                        stats.calls_submitted += 1
                        stats.prompt_tokens += len(call.prompt_token_ids)
                        stats.reserved_output_tokens += call.max_output_tokens
                        stage_stats["calls_submitted"] += 1
                        stage_stats["prompt_tokens"] += len(call.prompt_token_ids)
                        stage_stats["reserved_output_tokens"] += call.max_output_tokens
                        stats.singleton_blocks += int(
                            len(call.block.active_positions) == 1
                        )
                        request_started = monotonic()
                        result = await operator.evaluate(call, runtime)
                        request_wall = monotonic() - request_started
                        stats.request_wall_seconds += request_wall
                        stage_stats["request_wall_seconds"] += request_wall
                        stats.calls_completed += 1
                        stats.evaluated_blocks += 1
                        stage_stats["calls_completed"] += 1
                        stage_stats["blocks_evaluated"] += 1
                        occupancy = len(call.block.active_positions)
                        stage_stats["occupancy_rows"] += occupancy
                        occupancy_histogram = stage_stats["occupancy_histogram"]
                        occupancy_key = str(occupancy)
                        occupancy_histogram[occupancy_key] = (
                            occupancy_histogram.get(occupancy_key, 0) + 1
                        )
                        stage_stats["output_envelopes"] += 1
                        stage_stats["output_rows"] += len(result.block.active_positions)
                        usage = result.usage if isinstance(result.usage, dict) else {}
                        if type(usage.get("prompt_tokens")) is int:
                            stats.actual_prompt_tokens += usage["prompt_tokens"]
                            stage_stats["actual_prompt_tokens"] += usage["prompt_tokens"]
                        if type(usage.get("completion_tokens")) is int:
                            stats.actual_output_tokens += usage["completion_tokens"]
                            stage_stats["output_tokens"] += usage["completion_tokens"]
                        if result.finish_reason is not None:
                            reason = result.finish_reason
                            stats.finish_reasons[reason] = (
                                stats.finish_reasons.get(reason, 0) + 1
                            )
                            stage_reasons = stage_stats["finish_reasons"]
                            stage_reasons[reason] = stage_reasons.get(reason, 0) + 1
                    except BaseException as exc:
                        stats.calls_failed += 1
                        stage_stats["calls_failed"] += 1
                        if isinstance(exc, BlockOutputError):
                            stage_stats["output_validation_failures"] += 1
                        elif not isinstance(exc, asyncio.CancelledError):
                            stage_stats["engine_failures"] += 1
                        raise
                    finally:
                        try:
                            if acquired:
                                await manager.release(call.estimated_kv_bytes)
                        finally:
                            if reserved:
                                outstanding_reservation_bytes -= call.estimated_kv_bytes
                    split_count += 1
                    if isinstance(result, FilterBlockResult):
                        for decision in result.decisions:
                            history[decision.row_id][operator.position] = (
                                "filter",
                                decision.passed,
                                result.block.envelope.block_id,
                            )
                    else:
                        for value in result.values:
                            history[value.row_id][operator.position] = (
                                "map",
                                value.value,
                                result.block.envelope.block_id,
                            )
                    await publish(stage_index, result.block)
                if split_count > 1:
                    stats.fit_splits += 1
                    stage_stats["fit_splits"] += 1
                stats.stage_last_finish[str(operator.position)] = monotonic()
                stage_stats["last_finish_seconds"] = monotonic() - started_at
            finally:
                queue.task_done()

    async def produce_source() -> None:
        first = plan.operators[0]
        source_calls = iter(pack_source_rows(rows, first, runtime, new_block_id))
        pending_call = next(source_calls, None)
        while pending_call is not None:
            next_call = next(source_calls, None)
            await enqueue(0, pending_call)
            if next_call is None and len(pending_call.block.active_positions) < first.config.block.max_rows:
                stats.final_tails += 1
            pending_call = next_call
        for _ in range(first.config.block.concurrency):
            await enqueue(0, stop)

    tasks = [
        asyncio.create_task(run_worker(stage_index))
        for stage_index, operator in enumerate(plan.operators)
        for _ in range(operator.config.block.concurrency)
    ]
    producer = asyncio.create_task(produce_source())
    tasks.append(producer)
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    ordered_ids = sorted(final_rows, key=lambda row_id: int(row_id[1:]))
    output_contexts = []
    for row_id in ordered_ids:
        context = copy.copy(context_by_id[row_id])
        context.input = copy.deepcopy(context_by_id[row_id].input)
        context.output = copy.deepcopy(context_by_id[row_id].output)
        context.state = copy.copy(context_by_id[row_id].state)
        if any(kind == "map" for kind, _, _ in history[row_id].values()):
            context.input.data = [
                {"role": message.role, "type": "text", "content": message.content}
                for message in final_rows[row_id].messages
            ]
        for position, (kind, value, block_id) in sorted(history[row_id].items()):
            if kind == "filter":
                entry = {
                    "SemFilter": {
                        "passed": value,
                        "operator_position": position,
                        "block_id": block_id,
                    }
                }
            else:
                entry = {
                    "SemMap": {
                        "value": value,
                        "operator_position": position,
                        "block_id": block_id,
                    }
                }
            context.output.append(entry)
        output_contexts.append(context)
    stats.output_rows = len(output_contexts)
    return BlockExecutionResult(output_contexts, stats)


# Compatibility alias while the existing filter tests migrate to the generic name.
execute_filter_chain = execute_block_chain
