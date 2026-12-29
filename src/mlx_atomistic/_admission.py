"""Shared local compute admission. This module must also work before MLX is loaded.

Every participant updates one per-user ledger. A job's reservation follows
its actual process through exec and stays charged while that process is idle.
The ledger never stores scientific state. See docs/runtime-boundaries.md.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from weakref import WeakKeyDictionary

if __package__:
    from ._admission_host import host_memory, process_usage
    from ._admission_store import recent_swapout, transact
else:
    # The primary worktree launcher runs this file with the package directory
    # on sys.path. Its interpreter may have no MLX or project installation.
    from _admission_host import host_memory, process_usage
    from _admission_store import recent_swapout, transact

_NAME = f"/mxa_admit_{os.geteuid()}"
_GIB = 1 << 30
# A floor for small jobs, not a claim that it covers an arbitrary workload.
_SMALL_JOB = 128 << 20
_local = (0, 0)
# Future output pages cannot be inferred from changes to RSS. Carry them
# across exclusive stages in this interpreter, independently of fast paths.
_deferred = (0, 0, 0)  # PID, birth, bytes
_lock = threading.RLock()
_generation = 0


def _task() -> object | None:
    """Identify a task only if asyncio is already in use."""
    current = getattr(sys.modules.get("asyncio"), "current_task", None)
    if current is not None:
        try:
            return current()
        except RuntimeError:  # No running loop in this thread.
            pass
    return None


class _Stage(AbstractContextManager[None]):
    def __init__(self, additional: int, retained: int | None, materialized: int) -> None:
        self.additional = additional
        self.retained = retained
        self.materialized = materialized
        self.pid: int | None = None

    def __enter__(self) -> None:
        global _stage
        with _lock:
            _check_owner()
            if self.pid is not None:
                raise RuntimeError("temporary compute stages are single-use")
            self.parent = _stage
            pid = os.getpid()
            scope = _workspace.get()
            if self.retained is not None and (
                self.parent is not None or (scope is not None and scope.thread is not None)
            ):
                raise RuntimeError("declare retained_bytes outside all stages and workspaces")
            # Capture the baseline in the same transaction that admits the peak.
            _admit(0, self.additional, True, None, entry=self if self.parent is None else None)
            self.thread = threading.current_thread()
            self.task = _task()
            self.pid = pid
            self.token = _current_stage.set(self)
            _stage = self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        global _stage
        with _lock:
            if self is not _stage or not self.owns():
                raise RuntimeError("only the current stage owner can exit in reverse entry order")
            # A copied Context can contain the very same stage. Only the
            # original context may reset this token. Validate before draining.
            try:
                _current_stage.reset(self.token)
            except ValueError as exc:
                raise RuntimeError("exit the stage in its original context") from exc
        try:
            if self.parent is None:
                _retire(self, completed=exc_type is None)
        finally:
            with _lock:
                if _stage is self:
                    _stage = self.parent

    def owns(self) -> bool:
        return (
            self.pid == os.getpid()
            and self.thread is threading.current_thread()
            and self.task is _task()
            and _current_stage.get() is self
        )


_stage: _Stage | None = None
_current_stage: ContextVar[_Stage | None] = ContextVar("temporary_compute_stage", default=None)


def _after_fork() -> None:
    global _lock, _stage, _local, _deferred
    _lock = threading.RLock()
    _stage = None
    _local = (0, 0)
    _deferred = (0, 0, 0)
    _current_stage.set(None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


class Workspace:
    """Admit a workspace on first use and when its estimated high-water mark grows."""

    def check(self, workspace_bytes: int) -> None:
        scope = _workspace.get()
        if scope is None or not scope.owns():
            admit(additional_bytes=workspace_bytes)
            return
        pid = os.getpid()
        with _lock:
            _check_owner()
            owner, generation, covered_bytes = scope.covered.get(self, (0, -1, -1))
            if owner == pid and generation == _generation and workspace_bytes <= covered_bytes:
                return
            admit(additional_bytes=workspace_bytes)
            self.cover(workspace_bytes)

    def cover(self, workspace_bytes: int) -> None:
        """Record scratch explicitly included in a successful stage forecast."""
        scope = _workspace.get()
        if scope is None or not scope.owns():
            return
        pid = os.getpid()
        with _lock:
            _check_owner()
            owner, generation, covered_bytes = scope.covered.get(self, (0, -1, -1))
            if owner != pid or generation != _generation or workspace_bytes > covered_bytes:
                scope.covered[self] = (pid, _generation, workspace_bytes)


class _Scope:
    """Scratch coverage for one active calculation, keyed weakly by Workspace."""

    def __init__(self) -> None:
        self.default = Workspace()
        self.thread: threading.Thread | None = threading.current_thread()
        self.task = _task()
        self.covered: WeakKeyDictionary[Workspace, tuple[int, int, int]] = WeakKeyDictionary()

    def owns(self) -> bool:
        # Task creation and copy_context can propagate a scope beyond its
        # original sequential calculation. Such work needs its own admission.
        return self.thread is threading.current_thread() and self.task is _task()


_workspace: ContextVar[_Scope | None] = ContextVar("compute_workspace", default=None)


@contextmanager
def workspace_scope() -> Iterator[None]:
    """Reuse sequential scratch only within the current calculation."""
    scope = _Scope()
    token = _workspace.set(scope)
    try:
        yield
    finally:
        scope.thread = scope.task = None
        _workspace.reset(token)


def cover_workspace(workspace_bytes: int) -> None:
    """Mark a stage's scratch as paid after reserving its entire working set."""
    scope = _workspace.get()
    if scope is not None:
        scope.default.cover(workspace_bytes)


def ensure_workspace(workspace_bytes: int) -> None:
    """An absolute process grant is not free space for another computation."""
    scope = _workspace.get()
    if scope is None:
        admit(additional_bytes=workspace_bytes)
    else:
        scope.default.check(workspace_bytes)


class _Denied(MemoryError):
    """A policy refusal, distinct from a failed allocation or a full ledger."""

    def __init__(self, message: str, *, shortfall: int, reclaimable: int) -> None:
        super().__init__(message)
        self.shortfall = shortfall
        self.reclaimable = reclaimable


def _decide(
    rows: dict[int, tuple[int, int]],
    planned: int | None,
    additional: int,
    allocator: int = 0,
    included_cache: int = 0,
    *,
    entry: _Stage | None = None,
) -> dict:
    pid = os.getpid()
    sizes = {}
    # Each process appears once, regardless of nested solvers or launcher.
    # Never expire an idle owner on a time limit or client disconnect.
    for owner, (birth, _) in list(rows.items()):
        usage = process_usage(owner)
        if usage is None or usage[0] != birth:
            del rows[owner]
        else:
            sizes[owner] = usage[1]

    host = host_memory()
    total, available, pressure = host.total, host.available, host.pressure
    if not 0 <= available <= total or total <= 0:
        raise RuntimeError("invalid host memory counters")
    cap = total * 65 // 100
    if host.swapouts is None:
        # Linux MemAvailable already includes reclaimable storage.
        reserve = min(40 * _GIB, total * 5 // 16)
        swapping = False
    else:
        # Darwin reports free pages only. Keep a quarter of those pages for
        # concurrent growth, with a small floor against repeated admissions.
        reserve = max(available // 4, min(2 * _GIB, total // 16))
        # With a large file cache, allow a small job from actual free pages.
        # Leave at least half of those pages untouched when using this allowance.
        small = min(available // 2, 2 * _SMALL_JOB, host.cache_hint // 16)
        # Later jobs see progressively fewer free pages as earlier grants
        # materialize. Never let repeated exceptions consume the last buffer.
        minimum = min(512 << 20, total // 16)
        reserve = max(minimum, min(reserve, available - small))
        swapping = recent_swapout(_NAME, host.swapouts, live=bool(rows))
    steady = False
    if planned is not None:
        if pid not in rows:
            usage = process_usage(pid)
            if usage is None:
                raise RuntimeError("cannot identify the requesting process")
            sizes[pid] = usage[1]
            rows[pid] = (usage[0], 0)
        birth, held = rows[pid]
        prior = _deferred[2] if _deferred[:2] == (pid, birth) else 0
        observed = max(sizes[pid], allocator)
        floor = max(held, min(_SMALL_JOB, total // 64), planned - included_cache)
        if entry is not None:
            if entry.materialized > prior:
                raise ValueError("materialized_bytes exceeds prior deferred output capacity")
            entry.birth = birth
            entry.prior = prior
            entry.floor = held
            if entry.retained is not None or prior:
                # The old grant may cover untouched pages. The new outputs
                # coexist with those promises, even if neither appears in RSS.
                floor = max(floor, held + additional)
                entry.floor = max(held, observed + prior)
        # The OS and MLX observe overlapping pages. Treat the allocator as
        # another lower bound, never as an independent pool of physical RAM.
        grant = max(floor, planned, observed + prior + additional)
        steady = host.swapouts is not None and grant == held and additional == 0
        rows[pid] = (birth, grant)

    # Physical usage is already reflected in the host's available bytes.
    # Only the unmaterialized part of a promise competes for that headroom.
    committed = sum(max(n, sizes[p]) for p, (_, n) in rows.items())
    measured = sum(sizes.values())
    pending = committed - measured
    shortfall = max(0, committed - cap, pending + reserve - available)
    # A periodic check of an existing grant requests no new storage. Keep
    # enforcing pressure and the aggregate cap even for that check.
    blocked = pressure or committed > cap or (not steady and (swapping or shortfall))
    if planned is not None and blocked:
        raise _Denied(
            f"compute admission denied: project {committed:,}/{cap:,} bytes, "
            f"unallocated reservations {pending:,}, host available {available:,}, "
            f"reserve {reserve:,}, elevated pressure {pressure}, recent swap-out {swapping}. "
            f"Grant in bytes (previous {held:,}, requested {grant:,}, increase {grant - held:,}). "
            "Reduce the workload or wait for memory to become available.",
            shortfall=shortfall,
            reclaimable=grant - floor,
        )
    receipt = {
        "physical_bytes": total,
        "available_bytes": available,
        "reserve_bytes": reserve,
        "project_limit_bytes": cap,
        "committed_bytes": committed,
        "observed_bytes": measured,
        "outstanding_bytes": pending,
        "elevated_pressure": pressure,
        "recent_swapout": swapping,
        "growth_bytes": 0
        if pressure or swapping
        else max(0, min(cap - committed, available - reserve - pending)),
        "process_count": len(rows),
        "grant_bytes": rows[pid][1] if pid in rows else 0,
    }
    if planned is None and host.vm is not None:
        receipt["host_breakdown_bytes"] = host.breakdown()
        receipt["swapout_pages"] = host.swapouts
    return receipt


def status() -> dict:
    """Inspect the shared budget and reclaim only confirmed dead reservations."""
    return transact(_NAME, lambda rows: _decide(rows, None, 0))


def _allocator_bytes() -> tuple[int, int]:
    """Read the loaded allocator without loading MLX or selecting a device."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return 0, 0
    try:
        return int(mx.get_active_memory()), int(mx.get_cache_memory())
    except RuntimeError:
        # Some CPU builds have no allocator counters. OS telemetry still applies.
        return 0, 0


def admit(
    planned_bytes: int = 0,
    *,
    additional_bytes: int = 0,
    refresh: bool = False,
    mlx_sample: tuple[int, int] | None = None,
) -> int:
    """Reserve this process's projected peak before work, raising on denial.

    Args:
        planned_bytes: Absolute process demand, including retained data.
        additional_bytes: Known growth above physical usage right now. The
            larger of this projection and the absolute estimate wins.
        refresh: Recheck headroom at a user-controlled calculation boundary
            even if the local grant already covers the absolute estimate.
        mlx_sample: Active and cached bytes already included in the absolute
            estimate. Only the idle portion may be revised after a cache trim.

    Returns:
        Total bytes granted to this process. Smaller requests cannot release
        storage that a different solver in the process still owns.
    """
    with _lock:
        _check_owner()
        return _admit(planned_bytes, additional_bytes, refresh, mlx_sample)


def _check_owner() -> None:
    if _stage is not None and not _stage.owns():
        raise RuntimeError("temporary compute stage requires exclusive use of this process")


def _admit(
    planned_bytes: int,
    additional_bytes: int,
    refresh: bool,
    mlx_sample: tuple[int, int] | None,
    *,
    entry: _Stage | None = None,
) -> int:
    global _local
    if any(type(n) is not int or n < 0 for n in (planned_bytes, additional_bytes)):
        raise ValueError("compute admission requires nonnegative integer byte counts")
    pid = os.getpid()
    if not refresh and not additional_bytes and _local[0] == pid and planned_bytes <= _local[1]:
        return _local[1]

    active, cache = _allocator_bytes() if mlx_sample is None else mlx_sample
    if mlx_sample is not None and not 0 <= cache <= planned_bytes:
        raise ValueError("the forecast must include the sampled cache")
    fixed = planned_bytes if mlx_sample is None else planned_bytes - cache

    def reserve(active_bytes: int, idle_bytes: int) -> int:
        included = 0 if mlx_sample is None else idle_bytes
        return transact(
            _NAME,
            lambda rows: _decide(
                rows,
                fixed + included,
                additional_bytes,
                active_bytes + idle_bytes,
                included,
                entry=entry,
            ),
        )["grant_bytes"]

    try:
        grant = reserve(active, cache)
    except _Denied as exc:
        # Dropping idle cache can only help the part of the request driven by
        # measured use. An already promised byte would just become outstanding.
        if exc.shortfall > exc.reclaimable:
            raise
        if cache < max(1, exc.shortfall):
            raise
        sys.modules["mlx.core"].clear_cache()
        grant = reserve(*_allocator_bytes())
    _local = pid, grant
    return grant


def _retire(stage: _Stage, *, completed: bool) -> None:
    """Return only growth above the entry grant after the caller's work is complete."""
    global _local, _generation, _deferred
    # A failed drain or publication must not confirm any prior pages as
    # filled. Keep the conservative amount until retirement succeeds.
    new_pages = stage.retained or 0
    _deferred = (stage.pid, stage.birth, stage.prior + new_pages)
    # Drain outside the admission lock. A failing drain leaves the original grant intact.
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        mx.synchronize(mx.cpu)
        if mx.metal.is_available():
            mx.synchronize(mx.gpu)
        allocator = int(mx.get_active_memory()) + int(mx.get_cache_memory())
    else:
        allocator = 0
    with _lock:
        if stage is not _stage or stage.pid != os.getpid():
            raise RuntimeError("only the owner can finish a temporary compute stage")
        expected = _local

        def finish(rows: dict[int, tuple[int, int]]) -> dict:
            current = rows.get(stage.pid)
            usage = process_usage(stage.pid)
            if (
                usage is None
                or usage[0] != stage.birth
                or expected[0] != stage.pid
                or current != (stage.birth, expected[1])
            ):
                raise RuntimeError("cannot verify temporary compute stage reservation")
            # Every ledger entry must be positive, even on a first admission
            # with zero reported RSS. Other processes can see RSS but cannot
            # see this MLX allocator, so publish any uncovered bytes first.
            # Unrelated live pages can grow while new output capacity is
            # still untouched. Never spend that capacity on resident data.
            observed = max(usage[1], allocator)
            prior = stage.prior - stage.materialized if completed else stage.prior
            keep = max(1, stage.floor + new_pages, observed + prior + new_pages)
            overrun = keep > max(expected[1], usage[1])
            if overrun:
                # A failed exit cannot consume a confirmation. Preserve the
                # same full promise in the ledger and in the owner process.
                keep = max(keep, observed + stage.prior + new_pages)
            if stage.retained is not None and not completed:
                # A traceback or partially built output may still own the peak.
                keep = max(keep, expected[1])
            rows[stage.pid] = (stage.birth, keep)
            return {"overrun": overrun}

        # Invalidate before publication, even if a signal interrupts the return.
        _local = (0, 0)
        _generation += 1
        outcome = transact(_NAME, finish)
        if outcome["overrun"]:
            raise MemoryError("live memory and retained capacity exceeded the stage reservation")
        if completed:
            _deferred = (stage.pid, stage.birth, stage.prior - stage.materialized + new_pages)


def temporary_compute_stage(
    *, additional_bytes: int, retained_bytes: int | None = None, materialized_bytes: int = 0
) -> AbstractContextManager[None]:
    """Reserve temporary growth for one synchronous, exclusive calculation.

    Enter before building temporary arrays. Finish all work, including any
    custom streams, before leaving. Close deferred workspaces and evaluate
    lazy outputs inside the block. Exclude concurrent work in this process.
    The outermost stage keeps the entry grant and the final observed usage.
    Nested stages share its lifetime. Ordinary unscoped grants never shrink.
    When reserving new capacity that will outlive the stage, declare it
    before entering the outermost stage, outside any running calculation.

    Args:
        additional_bytes: Estimated peak growth above the current footprint
            in bytes, including scratch, outputs and overlapping allocations.
        retained_bytes: Part of that growth reserved for additional pages that
            may be touched after return. If specified,
            reserve the peak above the largest of the entry grant, process
            footprint and MLX active plus cached bytes. Keep the retained
            increment above both that baseline and observed exit usage on
            success. Keep the full grant on exception. Earlier deferred
            outputs are protected automatically, even if this is omitted.
        materialized_bytes: Prior deferred capacity known to be fully backed
            by live pages on successful exit. Declare only with retained_bytes
            on the outer stage. Leave at zero when unsure. The original grant
            remains a floor. An exception confirms no pages.

    Returns:
        A single-use context manager. Admission happens on entry.

    Raises:
        ValueError: If the peak or output counts are invalid, or more pages
            are confirmed than were previously deferred.
        MemoryError: If admission refuses growth or uncovered allocator use
            or retained capacity exceeds the reservation on exit.
        RuntimeError: If ownership, accounting or synchronization fails, or
            retained capacity is declared in a nested stage or workspace.
    """
    if type(additional_bytes) is not int or additional_bytes <= 0:
        raise ValueError("additional_bytes must be a positive integer")
    if retained_bytes is not None and (
        type(retained_bytes) is not int or not 0 <= retained_bytes <= additional_bytes
    ):
        raise ValueError("retained_bytes must be an integer from zero to additional_bytes")
    if type(materialized_bytes) is not int or materialized_bytes < 0:
        raise ValueError("materialized_bytes must be a nonnegative integer")
    if materialized_bytes and retained_bytes is None:
        raise ValueError("materialized_bytes requires an explicit retained_bytes declaration")
    return _Stage(additional_bytes, retained_bytes, materialized_bytes)
