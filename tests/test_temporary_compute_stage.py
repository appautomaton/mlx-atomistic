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
    monkeypatch.setattr(gate, "_deferred", (0, 0, 0))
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
            patch.setattr(gate, "_deferred", gate._deferred)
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


@pytest.mark.parametrize(
    ("rss", "active", "cache", "baseline"),
    [(3, 1, 1, 4), (6, 1, 1, 6), (3, 5, 2, 7)],
)
def test_retained_output_charged_on_top_of_entry_baseline(table, rss, active, cache, baseline):
    table.usage, table.active, table.cache = rss * GIB, active * GIB, cache * GIB
    with temporary_compute_stage(additional_bytes=8 * GIB, retained_bytes=2 * GIB):
        assert table.rows[table.pid][1] == (baseline + 8) * GIB
        # An untouched output buffer has capacity even when reported use falls.
        table.usage = GIB
        table.active = table.cache = 0
    assert gate.status()["grant_bytes"] == (baseline + 2) * GIB


def test_second_client_can_take_only_the_returned_scratch_once(table, monkeypatch):
    # Free pages allow 9 GiB outstanding. The original job already owes 1 GiB.
    table.available = 12 * GIB
    other = table.pid + 1
    table.rows[other] = (200, GIB)
    monkeypatch.setattr(
        gate, "process_usage", lambda p: (100, table.usage) if p == table.pid else (200, GIB)
    )

    def other_requests(growth):
        # Use the real decision function against a private two-owner ledger.
        with monkeypatch.context() as patch:
            patch.setattr(gate, "os", SimpleNamespace(getpid=lambda: other))
            return gate.transact(gate._NAME, lambda rows: gate._decide(rows, 0, growth))

    with temporary_compute_stage(additional_bytes=8 * GIB, retained_bytes=2 * GIB):
        with pytest.raises(MemoryError, match=r"increase 1\)"):
            other_requests(1)
        assert table.rows[other] == (200, GIB)
    assert table.rows[table.pid] == (100, 6 * GIB)
    assert other_requests(6 * GIB)["growth_bytes"] == 0
    with pytest.raises(MemoryError):
        other_requests(6 * GIB + 1)
    assert table.rows == {table.pid: (100, 6 * GIB), other: (200, 7 * GIB)}


def test_untouched_output_remains_reserved_above_unrelated_cache(table):
    with temporary_compute_stage(additional_bytes=10 * GIB, retained_bytes=2 * GIB):
        with temporary_compute_stage(additional_bytes=16 * GIB):
            table.usage = 8 * GIB
            table.active = 7 * GIB
            table.cache = 2 * GIB
        assert table.rows[table.pid][1] == 19 * GIB
    assert table.rows[table.pid][1] == 11 * GIB


def test_untouched_output_does_not_fund_the_next_stage(table):
    with temporary_compute_stage(additional_bytes=8 * GIB, retained_bytes=2 * GIB):
        table.usage = 6 * GIB
    assert gate.status()["outstanding_bytes"] == 2 * GIB
    with temporary_compute_stage(
        additional_bytes=3 * GIB, retained_bytes=0, materialized_bytes=2 * GIB
    ):
        assert table.rows[table.pid] == (100, 11 * GIB)
        table.usage += 2 * GIB  # Fill the retained output while scratch is live.
    assert table.rows[table.pid] == (100, 8 * GIB)


@pytest.mark.parametrize("declaration", [None, 0])
def test_prior_untouched_output_survives_unrelated_growth_and_blocks_second_owner(
    table, monkeypatch, declaration
):
    with temporary_compute_stage(additional_bytes=8 * GIB, retained_bytes=2 * GIB):
        table.usage = 6 * GIB
    with temporary_compute_stage(additional_bytes=3 * GIB, retained_bytes=declaration):
        table.usage = 8 * GIB  # Unrelated buffers. No output page has been written.
    assert table.rows[table.pid] == (100, 10 * GIB)
    assert gate.status()["outstanding_bytes"] == 2 * GIB
    table.available = 4 * GIB  # 2 GiB reserve, 2 GiB already promised.
    other = table.pid + 1
    table.rows[other] = (200, GIB)
    monkeypatch.setattr(
        gate, "process_usage", lambda p: (100, table.usage) if p == table.pid else (200, GIB)
    )
    monkeypatch.setattr(gate, "os", SimpleNamespace(getpid=lambda: other))
    with pytest.raises(MemoryError):
        gate.transact(gate._NAME, lambda rows: gate._decide(rows, 0, 1))


def test_deferred_output_overrun_published_before_reporting_failure(table):
    with (
        pytest.raises(MemoryError, match="retained capacity"),
        temporary_compute_stage(additional_bytes=4 * GIB, retained_bytes=2 * GIB),
    ):
        table.usage = 7 * GIB
    assert table.rows[table.pid] == (100, 9 * GIB)
    assert gate._local == (0, 0)


def test_overrun_cannot_consume_confirmation_twice_on_retry(table):
    with temporary_compute_stage(additional_bytes=8 * GIB, retained_bytes=2 * GIB):
        table.usage = 6 * GIB
    with (
        pytest.raises(MemoryError, match="retained capacity"),
        temporary_compute_stage(
            additional_bytes=2 * GIB, retained_bytes=2 * GIB, materialized_bytes=2 * GIB
        ),
    ):
        table.usage = 9 * GIB
    assert table.rows[table.pid] == (100, 13 * GIB)
    assert gate.status()["outstanding_bytes"] == 4 * GIB
    with temporary_compute_stage(
        additional_bytes=4 * GIB, retained_bytes=0, materialized_bytes=2 * GIB
    ):
        table.usage = 12 * GIB
    assert table.rows[table.pid] == (100, 14 * GIB)
    assert gate.status()["outstanding_bytes"] == 2 * GIB
    with temporary_compute_stage(additional_bytes=GIB):
        table.active = 10 * GIB
        table.cache = 3 * GIB
    assert table.rows[table.pid] == (100, 15 * GIB)


@pytest.mark.parametrize("failure", ["body", "drain", "denied"])
def test_failed_stage_cannot_confirm_prior_pages(table, failure):
    with temporary_compute_stage(additional_bytes=4 * GIB, retained_bytes=GIB):
        pass
    table.pressure = failure == "denied"
    with (
        pytest.raises(MemoryError if table.pressure else RuntimeError),
        temporary_compute_stage(
            additional_bytes=2 * GIB, retained_bytes=0, materialized_bytes=GIB
        ),
    ):
        if failure == "body":
            raise RuntimeError("partial output")
        if failure == "drain":
            table.error = True
    table.error = table.pressure = False
    table.usage = 8 * GIB
    with temporary_compute_stage(additional_bytes=GIB):
        assert table.rows[table.pid] == (100, 10 * GIB)
    assert gate.status()["outstanding_bytes"] == GIB


def test_confirmation_requires_prior_capacity_and_valid_counts(table):
    for bad in (-1, False, 0.5, 1):
        with (
            pytest.raises(ValueError, match="materialized_bytes"),
            temporary_compute_stage(additional_bytes=GIB, retained_bytes=0, materialized_bytes=bad),
        ):
            pytest.fail("invalid confirmation")
    with pytest.raises(ValueError, match="retained_bytes"):
        temporary_compute_stage(additional_bytes=GIB, materialized_bytes=1)
    assert table.rows == {table.pid: (100, 4 * GIB)}


def test_prior_capacity_stays_protected_on_unscoped_growth_and_resets_at_fork(table, monkeypatch):
    with temporary_compute_stage(additional_bytes=4 * GIB, retained_bytes=2 * GIB):
        pass
    table.usage = 7 * GIB
    assert gate.admit(additional_bytes=GIB) == 10 * GIB
    with monkeypatch.context() as patch:
        patch.setattr(gate, "_lock", gate._lock)
        patch.setattr(gate.os, "getpid", lambda: table.pid + 1)
        gate._after_fork()
        assert gate._deferred == (0, 0, 0)
        assert gate.admit(additional_bytes=GIB) == 8 * GIB


def test_uncertain_retained_output_cannot_release_peak(table):
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        temporary_compute_stage(additional_bytes=8 * GIB, retained_bytes=GIB),
    ):
        raise RuntimeError("interrupted")
    assert table.rows[table.pid] == (100, 12 * GIB)
    assert gate._local == (0, 0)


def test_retained_growth_denied_before_entering_or_claiming_capacity(table):
    table.available = 12 * GIB
    with (
        pytest.raises(MemoryError),
        temporary_compute_stage(additional_bytes=8 * GIB + 1, retained_bytes=1),
    ):
        pytest.fail("the old unmaterialized commitment was reused")
    assert table.rows == {table.pid: (100, 4 * GIB)}
    assert not table.sync
    assert gate._local == (0, 0)


def test_trim_retry_captures_the_successful_baseline_only(table):
    table.available = 12 * GIB
    table.active = 3 * GIB
    table.cache = 4 * GIB
    # Only 9 GiB can be outstanding. Before the trim the request would
    # need 7 + 8 - 3 = 12 GiB. Afterward the old 4 GiB grant sets the floor.
    with temporary_compute_stage(additional_bytes=8 * GIB, retained_bytes=GIB):
        assert table.cache == 0
        assert table.rows[table.pid] == (100, 12 * GIB)
    assert table.rows[table.pid] == (100, 5 * GIB)


def test_retained_growth_requires_one_outer_declaration(table):
    for bad in (-1, 0.5, True, GIB + 1):
        with pytest.raises(ValueError, match="retained_bytes"):
            temporary_compute_stage(additional_bytes=GIB, retained_bytes=bad)
    for cm in (gate.workspace_scope(), temporary_compute_stage(additional_bytes=GIB)):
        with (
            cm,
            pytest.raises(RuntimeError, match="retained_bytes"),
            temporary_compute_stage(additional_bytes=GIB, retained_bytes=0),
        ):
            pytest.fail("nested declaration")
    assert table.rows[table.pid] == (100, 4 * GIB)


def test_scratch_only_entry_and_exit_each_need_one_transaction(table, monkeypatch):
    calls = []
    real = gate.transact

    def count(name, action):
        calls.append(name)
        return real(name, action)

    monkeypatch.setattr(gate, "transact", count)
    with temporary_compute_stage(additional_bytes=8 * GIB):
        assert len(calls) == 1
        assert table.rows[table.pid] == (100, 11 * GIB)
        with gate.workspace_scope():
            gate.cover_workspace(GIB)
            for _ in range(100):
                gate.ensure_workspace(GIB)
        assert len(calls) == 1
    assert len(calls) == 2
    assert table.rows[table.pid] == (100, 4 * GIB)


def test_paid_scratch_cannot_escape_via_copied_context(table):
    w = gate.Workspace()
    with gate.workspace_scope(), ThreadPoolExecutor(max_workers=1) as executor:
        w.cover(GIB)
        ctx = contextvars.copy_context()
        table.pressure = True
        w.check(GIB)
        with pytest.raises(MemoryError):
            executor.submit(ctx.run, w.check, GIB).result(timeout=5)
    with pytest.raises(MemoryError):
        ctx.run(w.check, GIB)
    table.pressure = False

    def later_stage():
        with temporary_compute_stage(additional_bytes=GIB, retained_bytes=0):
            assert table.rows[table.pid][1] == 5 * GIB

    ctx.run(later_stage)


def test_async_task_cannot_consume_or_extend_parent_coverage(table):
    async def other():
        gate.cover_workspace(2 * GIB)
        with pytest.raises(MemoryError):
            gate.ensure_workspace(GIB)

    async def owner():
        with gate.workspace_scope():
            gate.cover_workspace(GIB)
            table.pressure = True
            await asyncio.create_task(other())
            gate.ensure_workspace(GIB)
            with pytest.raises(MemoryError):
                gate.ensure_workspace(2 * GIB)

    asyncio.run(owner())
