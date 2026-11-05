from types import SimpleNamespace

import pytest

from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.controller.stage import BlockStage, Task
from vllm.kalypso.sem_ops.block import BlockFilter


class FakeStageBudgetManager:
    bytes_per_token = 1


def make_stage(monkeypatch, block_size=4, linger_ms=50):
    monkeypatch.setattr(
        KVMemoryManager,
        "get_instance",
        staticmethod(lambda: FakeStageBudgetManager()),
    )

    return BlockStage(
        stage_id=1,
        operator=BlockFilter("filter", block_size=block_size),
        boundary_policy="always_reform",
        reform_threshold=0.75,
        linger_ms=linger_ms,
    )


def make_tasks(count):
    return [
        Task(
            ctx=SimpleNamespace(
                state=SimpleNamespace(idx=i)
            ),
            stage_index=0,
        )
        for i in range(count)
    ]


def test_partial_block_flushes_at_linger_deadline(monkeypatch):
    stage = make_stage(monkeypatch, block_size=4, linger_ms=50)

    stage.enqueue_group(make_tasks(2))
    started = stage.pending_since
    deadline = started + 0.050

    assert len(stage.pending_inputs) == 2
    assert stage.linger_timeout(now=deadline - 0.010) == pytest.approx(0.010)
    assert not stage.flush_if_linger_expired(now=deadline - 0.010)

    assert stage.flush_if_linger_expired(now=deadline)
    assert not stage.pending_inputs
    assert stage.pending_since is None

    assert len(stage.waiting_tasks) == 1
    assert len(stage.waiting_tasks[0].items) == 2


def test_later_input_does_not_reset_linger_deadline(monkeypatch):
    stage = make_stage(monkeypatch, block_size=4, linger_ms=50)

    stage.enqueue_group(make_tasks(1))
    original_start = stage.pending_since

    stage.enqueue_group(make_tasks(1))

    assert stage.pending_since == original_start
    assert len(stage.pending_inputs) == 2


def test_full_block_clears_timer_and_next_block_gets_new_timer(monkeypatch):
    stage = make_stage(monkeypatch, block_size=2, linger_ms=50)

    stage.enqueue_group(make_tasks(1))
    assert stage.pending_since is not None

    stage.enqueue_group(make_tasks(1))

    assert not stage.pending_inputs
    assert stage.pending_since is None
    assert len(stage.waiting_tasks) == 1
    assert len(stage.waiting_tasks[0].items) == 2

    stage.enqueue_group(make_tasks(1))
    assert len(stage.pending_inputs) == 1
    assert stage.pending_since is not None


def test_zero_linger_is_immediately_expired(monkeypatch):
    stage = make_stage(monkeypatch, block_size=4, linger_ms=0)

    stage.enqueue_group(make_tasks(1))

    assert stage.flush_if_linger_expired()
    assert not stage.pending_inputs
    assert len(stage.waiting_tasks) == 1
