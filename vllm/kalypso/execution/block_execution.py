"""Source adaptation and execution for block-filter plans."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from time import monotonic

from vllm.kalypso.blocks.errors import BlockConfigurationError, BlockOutputError
from vllm.kalypso.blocks.packing import pack_source_rows, split_selection
from vllm.kalypso.blocks.join_rows import (
    iter_join_calls,
    iter_join_output_batches,
    pack_join_left_rows,
)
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
from vllm.kalypso.sem_ops.block_join import BlockJoin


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
    right_rows_by_position: dict[int, tuple[BlockRow, ...]] | None = None,
    right_contexts_by_id: dict[str, object] | None = None,
    right_load_seconds_by_position: dict[int, float] | None = None,
) -> BlockExecutionResult:
    """Run bounded unary and join stages and adapt the final rows."""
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
    def history_for(row_id: str, row: BlockRow | None = None):
        if row_id not in history:
            inherited = {}
            if row is not None and row.lineage is not None:
                inherited.update(history.get(row.lineage.left_row_id, {}))
            history[row_id] = inherited
        return history[row_id]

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
                "output_queue_wait_seconds": 0.0,
                "fit_splits": 0,
                "blocks_evaluated": 0,
                "occupancy_rows": 0,
                "occupancy_histogram": {},
                "finish_reasons": {},
                "first_start_seconds": None,
                "last_finish_seconds": None,
                "nominal_tiles": 0,
                "admitted_tiles": 0,
                "candidate_pairs": 0,
                "matched_pairs": 0,
                "negative_pairs": 0,
                "emitted_blocks": 0,
                "empty_side_bypasses": 0,
                "tile_dimensions": {},
                "tile_queue_peak": 0,
                "tile_queue_wait_seconds": 0.0,
                "active_left_rows_received": 0,
                "right_rows": 0,
                "right_load_seconds": 0.0,
                "length_failures": 0,
                "first_match_seconds": None,
                "fanout_histogram": {},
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
        for position in batch.active_positions:
            row = batch.envelope.rows[position]
            history_for(row.row_id, row)
        if stage_index + 1 < len(queues):
            publish_started = monotonic()
            await enqueue(stage_index + 1, batch)
            stats.operator_stats[
                f"{plan.operators[stage_index].position}:{type(plan.operators[stage_index]).__name__}"
            ]["output_queue_wait_seconds"] += monotonic() - publish_started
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
                            history_for(decision.row_id)[operator.position] = (
                                "filter",
                                decision.passed,
                                result.block.envelope.block_id,
                            )
                    else:
                        for value in result.values:
                            history_for(value.row_id)[operator.position] = (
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

    async def run_join_stage(stage_index: int) -> None:
        nonlocal outstanding_reservation_bytes
        operator = plan.operators[stage_index]
        if not isinstance(operator, BlockJoin):
            raise TypeError("join dispatcher requires a BlockJoin stage")
        stage_stats = stage_stats_for(operator)
        right_rows = (right_rows_by_position or {}).get(operator.position, ())
        stage_stats["right_rows"] = len(right_rows)
        stage_stats["right_load_seconds"] = (right_load_seconds_by_position or {}).get(
            operator.position, 0.0
        )
        stats.right_rows_loaded += len(right_rows)
        stats.right_load_seconds += stage_stats["right_load_seconds"]
        tile_queue = asyncio.Queue(maxsize=operator.config.block.tile_queue_capacity)
        tile_stop = object()
        input_stop_count = 0
        tile_sequence = count()
        tile_event_by_id = {}
        tile_queued_at = {}
        fanout_by_left_id = {}

        async def dispatch_inputs() -> None:
            nonlocal input_stop_count
            while input_stop_count < operator.config.block.concurrency:
                batch = await queues[stage_index].get()
                try:
                    if batch is stop:
                        input_stop_count += 1
                        continue
                    stats.input_envelopes += 1
                    stage_stats["input_envelopes"] += 1
                    stage_stats["input_rows"] += len(batch.active_positions)
                    stage_stats["active_left_rows_received"] += len(batch.active_positions)
                    stats.stage_started.setdefault(str(operator.position), monotonic())
                    if stage_stats["first_start_seconds"] is None:
                        stage_stats["first_start_seconds"] = monotonic() - started_at
                    if not batch.active_positions or not right_rows:
                        stage_stats["empty_side_bypasses"] += 1
                        stats.empty_blocks_bypassed += 1
                        for position in batch.active_positions:
                            fanout_by_left_id.setdefault(
                                batch.envelope.rows[position].row_id, 0
                            )
                        continue
                    for position in batch.active_positions:
                        fanout_by_left_id.setdefault(
                            batch.envelope.rows[position].row_id, 0
                        )

                    max_left = operator.config.block.max_left_rows
                    max_right = operator.config.block.max_right_rows
                    nominal = (
                        (len(batch.active_positions) + max_left - 1) // max_left
                    ) * ((len(right_rows) + max_right - 1) // max_right)
                    stage_stats["nominal_tiles"] += nominal
                    before_admitted = stage_stats["admitted_tiles"]
                    calls = iter_join_calls(
                        batch,
                        right_rows,
                        operator,
                        runtime,
                        lambda: f"j{operator.position}-t{next(tile_sequence)}",
                    )
                    for call in calls:
                        stage_stats["admitted_tiles"] += 1
                        dimensions = f"{len(call.tile.left_rows)}x{len(call.tile.right_rows)}"
                        tile_dimensions = stage_stats["tile_dimensions"]
                        tile_dimensions[dimensions] = tile_dimensions.get(dimensions, 0) + 1
                        tile_event = {
                            "query_id": query_id,
                            "operator_position": operator.position,
                            "tile_id": call.tile.tile_id,
                            "left_parent_block_id": call.tile.left_parent_block_id,
                            "right_slice_id": call.tile.right_slice_id,
                            "left_row_ids": [row.row_id for row in call.tile.left_rows],
                            "right_row_ids": [row.row_id for row in call.tile.right_rows],
                            "dimensions": dimensions,
                            "candidate_pairs": len(call.tile.left_rows) * len(call.tile.right_rows),
                            "status": "queued",
                        }
                        stats.join_tile_events.append(tile_event)
                        tile_event_by_id[call.tile.tile_id] = tile_event
                        tile_queued_at[call.tile.tile_id] = monotonic()
                        await tile_queue.put(call)
                        stage_stats["tile_queue_peak"] = max(
                            stage_stats["tile_queue_peak"], tile_queue.qsize()
                        )
                    admitted = stage_stats["admitted_tiles"] - before_admitted
                    if admitted > nominal:
                        split_count = admitted - nominal
                        stage_stats["fit_splits"] += split_count
                        stats.fit_splits += split_count
                finally:
                    queues[stage_index].task_done()

            for _ in range(operator.config.block.concurrency):
                await tile_queue.put(tile_stop)

        async def run_tile_worker() -> None:
            nonlocal outstanding_reservation_bytes
            while True:
                call = await tile_queue.get()
                if call is tile_stop:
                    tile_queue.task_done()
                    return
                tile_queue_wait = monotonic() - tile_queued_at.pop(call.tile.tile_id)
                stage_stats["tile_queue_wait_seconds"] += tile_queue_wait
                acquired = False
                reserved = False
                manager = runtime.memory_manager
                try:
                    tile_event_by_id[call.tile.tile_id]["status"] = "submitted"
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
                    stage_stats["calls_submitted"] += 1
                    stats.prompt_tokens += len(call.prompt_token_ids)
                    stage_stats["prompt_tokens"] += len(call.prompt_token_ids)
                    stats.reserved_output_tokens += call.max_output_tokens
                    stage_stats["reserved_output_tokens"] += call.max_output_tokens
                    request_started = monotonic()
                    result = await operator.evaluate(call, runtime)
                    request_wall = monotonic() - request_started
                    stats.request_wall_seconds += request_wall
                    stage_stats["request_wall_seconds"] += request_wall
                    stats.calls_completed += 1
                    stats.evaluated_blocks += 1
                    stage_stats["calls_completed"] += 1
                    stage_stats["blocks_evaluated"] += 1
                    tile = result.tile
                    candidate_count = len(tile.left_rows) * len(tile.right_rows)
                    stage_stats["candidate_pairs"] += candidate_count
                    stage_stats["matched_pairs"] += len(result.matches)
                    stage_stats["negative_pairs"] += candidate_count - len(result.matches)
                    matches_for_left = {}
                    for match in result.matches:
                        matches_for_left[match.left_row_id] = (
                            matches_for_left.get(match.left_row_id, 0) + 1
                        )
                    for left_id, match_count in matches_for_left.items():
                        fanout_by_left_id[left_id] = (
                            fanout_by_left_id.get(left_id, 0) + match_count
                        )
                    tile_event = tile_event_by_id[tile.tile_id]
                    tile_event.update(
                        {
                            "status": "completed",
                            "matched_pairs": len(result.matches),
                            "request_wall_seconds": request_wall,
                            "finish_reason": result.finish_reason,
                        }
                    )
                    if result.matches and stage_stats["first_match_seconds"] is None:
                        first_match = monotonic() - started_at
                        stage_stats["first_match_seconds"] = first_match
                        if stats.first_join_match_seconds is None:
                            stats.first_join_match_seconds = first_match
                    stage_stats["occupancy_rows"] += len(tile.left_rows)
                    dimensions = f"{len(tile.left_rows)}x{len(tile.right_rows)}"
                    occupancy_histogram = stage_stats["occupancy_histogram"]
                    occupancy_histogram[dimensions] = occupancy_histogram.get(dimensions, 0) + 1
                    usage = result.usage if isinstance(result.usage, dict) else {}
                    if type(usage.get("prompt_tokens")) is int:
                        stats.actual_prompt_tokens += usage["prompt_tokens"]
                        stage_stats["actual_prompt_tokens"] += usage["prompt_tokens"]
                    if type(usage.get("completion_tokens")) is int:
                        stats.actual_output_tokens += usage["completion_tokens"]
                        stage_stats["output_tokens"] += usage["completion_tokens"]
                    if result.finish_reason is not None:
                        reason = result.finish_reason
                        stats.finish_reasons[reason] = stats.finish_reasons.get(reason, 0) + 1
                        reasons = stage_stats["finish_reasons"]
                        reasons[reason] = reasons.get(reason, 0) + 1
                except BaseException as exc:
                    stats.calls_failed += 1
                    stage_stats["calls_failed"] += 1
                    if isinstance(exc, BlockOutputError):
                        stage_stats["output_validation_failures"] += 1
                        if "finish_reason" in exc.reason and "length" in exc.reason:
                            stage_stats["length_failures"] += 1
                    elif not isinstance(exc, asyncio.CancelledError):
                        stage_stats["engine_failures"] += 1
                    tile_event_by_id[call.tile.tile_id].update(
                        {"status": "failed", "error_type": type(exc).__name__}
                    )
                    raise
                finally:
                    try:
                        if acquired:
                            await manager.release(call.estimated_kv_bytes)
                    finally:
                        if reserved:
                            outstanding_reservation_bytes -= call.estimated_kv_bytes
                    tile_queue.task_done()

                for batch in iter_join_output_batches(
                    result,
                    max_output_rows=operator.config.block.max_output_rows,
                    new_block_id=new_block_id,
                ):
                    for position in batch.active_positions:
                        row = batch.envelope.rows[position]
                        history_for(row.row_id, row)[operator.position] = (
                            "join",
                            {
                                "left_row_id": row.lineage.left_row_id,
                                "right_row_id": row.lineage.right_row_id,
                                "left_idx": row.lineage.left_idx,
                                "right_idx": row.lineage.right_idx,
                                "tile_id": result.tile.tile_id,
                            },
                            batch.envelope.block_id,
                        )
                    stage_stats["emitted_blocks"] += 1
                    stage_stats["output_envelopes"] += 1
                    stage_stats["output_rows"] += len(batch.active_positions)
                    await publish(stage_index, batch)
                stats.stage_last_finish[str(operator.position)] = monotonic()
                stage_stats["last_finish_seconds"] = monotonic() - started_at

        dispatch_task = asyncio.create_task(dispatch_inputs())
        worker_tasks = [
            asyncio.create_task(run_tile_worker())
            for _ in range(operator.config.block.concurrency)
        ]
        managed_tasks = [dispatch_task, *worker_tasks]
        try:
            await asyncio.gather(*managed_tasks)
            fanout_histogram = stage_stats["fanout_histogram"]
            for fanout in fanout_by_left_id.values():
                key = str(fanout)
                fanout_histogram[key] = fanout_histogram.get(key, 0) + 1
            if stage_index + 1 < len(queues):
                for _ in range(plan.operators[stage_index + 1].config.block.concurrency):
                    await enqueue(stage_index + 1, stop)
        except BaseException:
            for task in managed_tasks:
                task.cancel()
            await asyncio.gather(*managed_tasks, return_exceptions=True)
            raise

    async def produce_source() -> None:
        first = plan.operators[0]
        if isinstance(first, BlockJoin):
            source_batches = iter(pack_join_left_rows(rows, first, new_block_id))
            pending = next(source_batches, None)
            while pending is not None:
                next_batch = next(source_batches, None)
                await enqueue(0, pending)
                if next_batch is None and len(pending.active_positions) < first.config.block.max_left_rows:
                    stats.final_tails += 1
                pending = next_batch
            for _ in range(first.config.block.concurrency):
                await enqueue(0, stop)
            return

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

    tasks = []
    for stage_index, operator in enumerate(plan.operators):
        if isinstance(operator, BlockJoin):
            tasks.append(asyncio.create_task(run_join_stage(stage_index)))
        else:
            tasks.extend(
                asyncio.create_task(run_worker(stage_index))
                for _ in range(operator.config.block.concurrency)
            )
    producer = asyncio.create_task(produce_source())
    tasks.append(producer)
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    ordered_ids = sorted(
        final_rows,
        key=lambda row_id: final_rows[row_id].order_key
        or (int(row_id[1:]),),
    )
    output_contexts = []
    for row_id in ordered_ids:
        row = final_rows[row_id]
        source_id = row.lineage.left_row_id if row.lineage is not None else row_id
        context = copy.copy(context_by_id[source_id])
        context.input = copy.deepcopy(context_by_id[source_id].input)
        context.output = copy.deepcopy(context_by_id[source_id].output)
        context.state = copy.copy(context_by_id[source_id].state)
        row_history = history_for(row_id, row)
        if any(kind in {"map", "join"} for kind, _, _ in row_history.values()):
            context.input.data = [
                {"role": message.role, "type": "text", "content": message.content}
                for message in row.messages
            ]
        for position, (kind, value, block_id) in sorted(row_history.items()):
            if kind == "filter":
                entry = {
                    "SemFilter": {
                        "passed": value,
                        "operator_position": position,
                        "block_id": block_id,
                    }
                }
            elif kind == "map":
                entry = {
                    "SemMap": {
                        "value": value,
                        "operator_position": position,
                        "block_id": block_id,
                    }
                }
            else:
                entry = {
                    "SemJoin": {
                        **value,
                        "operator_position": position,
                        "block_id": block_id,
                    }
                }
            context.output.append(entry)
        if row.lineage is not None:
            from vllm.kalypso.context import BlockResultMetadata

            right_context = (right_contexts_by_id or {}).get(row.lineage.right_row_id)
            context.block_metadata = BlockResultMetadata(
                row_id=row.row_id,
                lineage={
                    "join_position": row.lineage.join_position,
                    "left_row_id": row.lineage.left_row_id,
                    "right_row_id": row.lineage.right_row_id,
                    "left_idx": row.lineage.left_idx,
                    "right_idx": row.lineage.right_idx,
                },
                right_input_context=(
                    copy.deepcopy(right_context.input.data)
                    if right_context is not None
                    else []
                ),
            )
        output_contexts.append(context)
    stats.output_rows = len(output_contexts)
    return BlockExecutionResult(output_contexts, stats)


# Compatibility alias while the existing filter tests migrate to the generic name.
execute_filter_chain = execute_block_chain
