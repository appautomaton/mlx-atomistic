"""Shared local compute admission. This module must also work before MLX is loaded.

Every participant updates one per-user ledger. A job's reservation follows
its actual process through exec and stays charged while that process is idle.
The ledger never stores scientific state. See docs/runtime-boundaries.md.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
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


class Workspace:
    """Admit a workspace on first use and when its estimated high-water mark grows."""

    def check(self, workspace_bytes: int) -> None:
        scope = _workspace.get()
        if scope is None:
            admit(additional_bytes=workspace_bytes)
            return
        pid = os.getpid()
        owner, covered_bytes = scope.covered.get(self, (0, -1))
        if owner == pid and workspace_bytes <= covered_bytes:
            return
        admit(additional_bytes=workspace_bytes)
        self.cover(workspace_bytes)

    def cover(self, workspace_bytes: int) -> None:
        """Record scratch explicitly included in a successful stage forecast."""
        scope = _workspace.get()
        if scope is None:
            return
        pid = os.getpid()
        owner, covered_bytes = scope.covered.get(self, (0, -1))
        if owner != pid or workspace_bytes > covered_bytes:
            scope.covered[self] = (pid, workspace_bytes)


class _Scope:
    """Scratch coverage for one active calculation, keyed weakly by Workspace."""

    def __init__(self) -> None:
        self.default = Workspace()
        self.covered: WeakKeyDictionary[Workspace, tuple[int, int]] = WeakKeyDictionary()


_workspace: ContextVar[_Scope | None] = ContextVar("compute_workspace", default=None)


@contextmanager
def workspace_scope() -> Iterator[None]:
    """Reuse sequential scratch only within the current calculation."""
    token = _workspace.set(_Scope())
    try:
        yield
    finally:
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
        floor = max(held, min(_SMALL_JOB, total // 64), planned - included_cache)
        # The OS and MLX observe overlapping pages. Treat the allocator as
        # another lower bound, never as an independent pool of physical RAM.
        grant = max(floor, planned, max(sizes[pid], allocator) + additional)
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
                rows, fixed + included, additional_bytes, active_bytes + idle_bytes, included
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
