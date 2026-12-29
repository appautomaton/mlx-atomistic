"""Test temporary reservations without shrinking the developer's process grant."""

import asyncio
import contextvars
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from mlx_atomistic import _admission as gate
from mlx_atomistic import temporary_compute_stage
from mlx_atomistic._admission_host import HostMemory

GIB = 1 << 30


@pytest.fixture
def table(monkeypatch):
    """Stand in for a private ledger with one legacy owner and adjustable VM counters."""
    pid = os.getpid()
    state = SimpleNamespace(
        pid=pid,
        rows={pid: (100, 4 * GIB)},
        birth=100,
        usage=3 * GIB,
        sync=[],
        error=False,
        pressure=False,
        swap=False,
        available=60 * GIB,
        active=0,
        cache=0,
    )

    def transact(name, action):
        rows = state.rows.copy()
        answer = action(rows)
        state.rows = rows
        return answer

    def sync(device):
        state.sync.append(device)
        if state.error:
            raise RuntimeError("unfinished stream")

    mx = SimpleNamespace(
        cpu="cpu",
        gpu="gpu",
        metal=SimpleNamespace(is_available=lambda: True),
        synchronize=sync,
        get_active_memory=lambda: state.active,
        get_cache_memory=lambda: state.cache,
        clear_cache=lambda: setattr(state, "cache", 0),
    )
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setattr(gate, "transact", transact)
    monkeypatch.setattr(
        gate, "host_memory", lambda: HostMemory(128 * GIB, state.available, state.pressure, 7)
    )
    monkeypatch.setattr(gate, "process_usage", lambda p: (state.birth, state.usage))
    monkeypatch.setattr(gate, "recent_swapout", lambda *a, **k: state.swap)
    monkeypatch.setattr(gate, "_local", (0, 0))
    monkeypatch.setattr(gate, "_generation", 0)
    yield state
    assert gate._stage is None


def test_real_idle_reservation_replay(table):
    table.usage = 3_748_138_728
    with temporary_compute_stage(additional_bytes=24 * GIB - table.usage):
        assert gate.status()["grant_bytes"] == 24 * GIB
        table.available = 27_444_461_568
        assert gate.status()["outstanding_bytes"] == 22_021_665_048
        with pytest.raises(MemoryError):
            gate.admit(additional_bytes=192 << 20, refresh=True)
    assert table.sync == ["cpu", "gpu"]
    assert gate.status()["grant_bytes"] == 4 * GIB
    assert gate.admit(additional_bytes=192 << 20, refresh=True) == 4 * GIB


def test_nested_stage_keeps_outer_and_unscoped_promises(table):
    gate.admit(6 * GIB)
    with temporary_compute_stage(additional_bytes=8 * GIB):
        with temporary_compute_stage(additional_bytes=10 * GIB):
            gate.admit(16 * GIB)
        assert gate.status()["grant_bytes"] == 16 * GIB
        assert not table.sync
    assert gate.status()["grant_bytes"] == 6 * GIB
    assert gate.admit(7 * GIB) == 7 * GIB


@pytest.mark.parametrize(
    ("rss", "active", "cached", "expected"), [(8, 2, 2, 8), (5, 6, 1, 7), (2, 0, 0, 4)]
)
def test_release_keeps_live_memory_once(table, rss, active, cached, expected):
    with temporary_compute_stage(additional_bytes=10 * GIB):
        table.usage = rss * GIB
        table.active = active * GIB
        table.cache = cached * GIB
    assert gate.status()["grant_bytes"] == expected * GIB


def test_footprint_above_forecast_does_not_hide_retained_mlx_after_rss_falls(table):
    with temporary_compute_stage(additional_bytes=5 * GIB):
        assert gate.status()["grant_bytes"] == 8 * GIB
        table.usage = 10 * GIB
        table.active = 9 * GIB
    table.usage = 7 * GIB
    assert gate.status()["committed_bytes"] == 10 * GIB


def test_outer_failure_and_stale_workspace_must_revalidate(table):
    w = gate.Workspace()
    with gate.workspace_scope():
        with (
            pytest.raises(ValueError, match="solver failed"),
            temporary_compute_stage(additional_bytes=9 * GIB),
        ):
            w.cover(7 * GIB)
            ctx = contextvars.copy_context()
            raise ValueError("solver failed")
        assert gate.status()["grant_bytes"] == 4 * GIB
        table.pressure = True
        with pytest.raises(MemoryError):
            ctx.run(w.check, 7 * GIB)
        with pytest.raises(MemoryError):
            gate.admit(10 * GIB)


def test_foreign_admission_cannot_consume_or_retire_a_stage(table):
    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        temporary_compute_stage(additional_bytes=9 * GIB),
    ):
        with gate.workspace_scope():
            w = gate.Workspace()
            w.cover(6 * GIB)
            for call in (lambda: gate.admit(GIB), lambda: w.check(GIB)):
                ctx = contextvars.copy_context()
                with pytest.raises(RuntimeError, match="exclusive"):
                    executor.submit(ctx.run, call).result(timeout=5)
        assert gate.status()["grant_bytes"] == 12 * GIB


def test_foreign_async_task_with_copied_context_is_refused(table):
    async def other():
        with pytest.raises(RuntimeError, match="exclusive"):
            gate.admit(GIB)

    async def owner():
        with temporary_compute_stage(additional_bytes=9 * GIB):
            await asyncio.create_task(other())
            assert gate.admit(GIB) == 12 * GIB

    asyncio.run(owner())
    assert gate.status()["grant_bytes"] == 4 * GIB


@pytest.mark.parametrize("failure", ["sync", "birth", "grant"])
def test_missing_proof_never_shrinks_the_grant(table, failure):
    with pytest.raises(RuntimeError), temporary_compute_stage(additional_bytes=9 * GIB):
        if failure == "sync":
            table.error = True
        if failure == "birth":
            table.birth += 1
        if failure == "grant":
            table.rows[table.pid] = (table.birth, 18 * GIB)
    assert table.rows[table.pid][1] >= 12 * GIB


def test_copy_context_or_foreign_thread_cannot_close_the_owner(table):
    stage = temporary_compute_stage(additional_bytes=6 * GIB)
    with stage, ThreadPoolExecutor(max_workers=1) as executor:
        ctx = contextvars.copy_context()
        with pytest.raises(RuntimeError, match="original context"):
            ctx.run(stage.__exit__, None, None, None)
        with pytest.raises(RuntimeError, match="owner"):
            executor.submit(ctx.run, stage.__exit__, None, None, None).result(timeout=5)
        assert gate.admit(GIB) == 9 * GIB
        assert not table.sync
        with pytest.raises(RuntimeError, match="exclusive"):
            executor.submit(gate.admit, GIB).result(timeout=5)
    assert table.sync == ["cpu", "gpu"]
    assert gate.status()["grant_bytes"] == 4 * GIB
    with pytest.raises(RuntimeError, match="single-use"), stage:
        pytest.fail("reused context manager")


def test_outer_cannot_release_inner_even_with_separate_exit_stacks(table):
    outer = temporary_compute_stage(additional_bytes=6 * GIB)
    with outer:
        with temporary_compute_stage(additional_bytes=10 * GIB):
            with pytest.raises(RuntimeError, match="reverse entry order"):
                outer.__exit__(None, None, None)
            assert not table.sync
            assert gate.status()["grant_bytes"] == 13 * GIB
        assert not table.sync
        assert gate.admit(GIB) == 13 * GIB
    assert gate.status()["grant_bytes"] == 4 * GIB


def test_new_owner_with_zero_footprint_still_publishes_a_valid_row(table):
    table.rows.clear()
    table.usage = 0
    with temporary_compute_stage(additional_bytes=GIB):
        assert gate.status()["grant_bytes"] == GIB
    assert 0 < table.rows[table.pid][1] <= GIB


def test_uncovered_allocator_is_published_and_stale_coverage_invalidated(table):
    with gate.workspace_scope():
        with (
            pytest.raises(MemoryError, match="exceeded"),
            temporary_compute_stage(additional_bytes=5 * GIB),
        ):
            gate.cover_workspace(5 * GIB)
            table.active = 6 * GIB
            table.cache = 3 * GIB
        assert gate.status()["grant_bytes"] == 9 * GIB
        table.pressure = True
        with pytest.raises(MemoryError):
            gate.ensure_workspace(GIB)
        with pytest.raises(MemoryError):
            gate.admit(7 * GIB)


def test_forked_child_forgets_parent_and_workspace(monkeypatch, table):
    # Exercise the child callback in a copied context without forking a live MLX process.
    def child():
        with monkeypatch.context() as patch:
            patch.setattr(gate, "_local", gate._local)
            patch.setattr(gate, "_stage", gate._stage)
            patch.setattr(gate, "_lock", gate._lock)
            patch.setattr(gate.os, "getpid", lambda: table.pid + 1)
            gate._after_fork()
            assert gate._current_stage.get() is gate._stage is None
            assert gate._local == (0, 0)
            table.pressure = True
            with pytest.raises(MemoryError):
                gate.ensure_workspace(GIB)
            table.pressure = False
            with pytest.raises(RuntimeError, match="owner"):
                stage.__exit__(None, None, None)

    stage = temporary_compute_stage(additional_bytes=6 * GIB)
    with stage, gate.workspace_scope():
        gate.cover_workspace(6 * GIB)
        contextvars.copy_context().run(child)
        assert gate.status()["grant_bytes"] == 9 * GIB
        assert not table.sync
    assert gate.status()["grant_bytes"] == 4 * GIB


def test_denied_or_invalid_stage_leaves_ledger_unchanged(table):
    for value in (-1, 0, False, 1.0):
        with pytest.raises(ValueError), temporary_compute_stage(additional_bytes=value):
            pytest.fail("invalid entry")
    for pressure, swap, request in (
        (True, False, GIB),
        (False, True, GIB),
        (False, False, 83 * GIB),
    ):
        table.pressure, table.swap = pressure, swap
        with pytest.raises(MemoryError), temporary_compute_stage(additional_bytes=request):
            pytest.fail("denied entry")
    assert table.rows[table.pid] == (100, 4 * GIB)
    assert gate._local == (0, 0)
