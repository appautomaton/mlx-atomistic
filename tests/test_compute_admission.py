"""Exercise shared compute admission with byte arithmetic and tiny isolated processes."""

from __future__ import annotations

import gc
import mmap
import os
import secrets
import select
import subprocess
import sys
import weakref
import zlib
from contextlib import ExitStack, suppress
from types import SimpleNamespace

import pytest

from mlx_atomistic import _admission as gate
from mlx_atomistic import _admission_store as store
from mlx_atomistic._admission_host import HostMemory

GIB = 1 << 30


@pytest.mark.parametrize(
    ("free", "observed", "outstanding"),
    [
        # First refusal from the serial Metal test run.
        (45_068_025_856, 2_384_775_472, 2_568_366_424),
        # No running job, normal pressure, less than 40 GiB free.
        (41_468_706_816, 0, 128 << 20),
    ],
)
def test_macos_admits_normal_pressure_replays(monkeypatch, free, observed, outstanding):
    monkeypatch.setattr(gate, "recent_swapout", lambda name, pages, live: False)
    monkeypatch.setattr(gate, "host_memory", lambda: HostMemory(128 * GIB, free, False, 0))
    monkeypatch.setattr(gate, "process_usage", lambda pid: (1, observed))
    receipt = gate._decide({}, 0, outstanding)
    assert receipt["outstanding_bytes"] == outstanding
    assert receipt["reserve_bytes"] == free // 4
    assert receipt["growth_bytes"] == free - free // 4 - outstanding


@pytest.mark.parametrize("gib", [8, 16, 32, 64, 128, 256])
def test_macos_capacity_replay_uses_free_pages_and_outstanding_once(monkeypatch, gib):
    total = gib * GIB
    peer = os.getpid() + 1
    monkeypatch.setattr(gate, "recent_swapout", lambda *a, **kw: False)
    monkeypatch.setattr(gate, "process_usage", lambda pid: (42, GIB // 4))
    for hint in (0, total // 3):
        # Cold files and dirty or actively read files are indistinguishable.
        host = HostMemory(total, total // 2, False, 0, hint)
        monkeypatch.setattr(gate, "host_memory", lambda host=host: host)
        empty = gate._decide({}, None, 0)
        assert empty["project_limit_bytes"] == total * 65 // 100
        assert empty["growth_bytes"] == 3 * total // 8
        report = gate._decide({peer: (42, GIB)}, None, 0)
        assert report["growth_bytes"] == empty["growth_bytes"] - (768 << 20)
        assert report["outstanding_bytes"] == 768 << 20


def test_status_separates_ledger_and_overlapping_local_storage(monkeypatch):
    pid = os.getpid()
    rows = {pid: (17, 6 * GIB)}
    monkeypatch.setattr(gate, "recent_swapout", lambda *a, **kw: False)
    monkeypatch.setattr(gate, "process_usage", lambda p: (17, 4 * GIB))
    monkeypatch.setattr(gate, "transact", lambda name, decide: decide(rows.copy()))
    monkeypatch.setattr(gate, "_deferred", (pid, 17, GIB))
    host = HostMemory(16 * GIB, 8 * GIB, False, 1, page_size=4096)
    monkeypatch.setattr(gate, "host_memory", lambda: host)
    modules = {}
    monkeypatch.setattr(gate, "sys", SimpleNamespace(modules=modules))
    launcher = gate.status()
    assert launcher["page_size_bytes"] == 4096
    assert launcher["mlx_active_bytes"] is launcher["mlx_cache_bytes"] is None
    assert launcher["process_known_bytes"] == 4 * GIB
    assert launcher["deferred_bytes"] == GIB and launcher["grant_bytes"] == 6 * GIB
    for active, expected in ((GIB, 4 * GIB), (4 * GIB, 5 * GIB)):
        modules["mlx.core"] = SimpleNamespace(
            get_active_memory=lambda active=active: active, get_cache_memory=lambda: GIB
        )
        report = gate.status()
        assert report["mlx_active_bytes"] == active and report["mlx_cache_bytes"] == GIB
        assert report["process_footprint_bytes"] == 4 * GIB
        assert report["process_known_bytes"] == expected
        assert report["outstanding_bytes"] == 2 * GIB
        assert report["growth_bytes"] == launcher["growth_bytes"]
    rows.clear()
    assert gate.status()["deferred_bytes"] == 0
    assert gate.status()["process_count"] == 0 and not rows


def test_macos_headroom_is_shared_and_pressure_wins(monkeypatch):
    monkeypatch.setattr(gate, "recent_swapout", lambda name, pages, live: False)
    available = [12 * GIB]
    pressure = [False]
    monkeypatch.setattr(
        gate, "host_memory", lambda: HostMemory(128 * GIB, available[0], pressure[0], 0)
    )
    monkeypatch.setattr(gate, "process_usage", lambda pid: (1, GIB))
    rows = {101: (1, 7 * GIB)}
    monkeypatch.setattr(gate, "os", SimpleNamespace(getpid=lambda: 102))
    assert gate._decide(rows, None, 0)["growth_bytes"] == 3 * GIB
    with pytest.raises(MemoryError):
        gate._decide(rows.copy(), 0, 3 * GIB + 1)
    assert gate._decide(rows, 0, 3 * GIB)["growth_bytes"] == 0
    # Repeated small jobs cannot drain the last free pages.
    available[0] = 2 * GIB
    with pytest.raises(MemoryError):
        gate._decide({}, 0, 1)
    available[0] = 128 * GIB
    cap = 128 * GIB * 65 // 100
    assert gate._decide(rows.copy(), cap - 7 * GIB, 0)["growth_bytes"] == 0
    with pytest.raises(MemoryError):
        gate._decide(rows.copy(), cap - 7 * GIB + 1, 0)
    pressure[0] = True
    assert gate._decide(rows, None, 0)["growth_bytes"] == 0
    with pytest.raises(MemoryError, match="pressure True"):
        gate._decide(rows, 0, 1)


@pytest.mark.parametrize("initial_pages", [0, 123])
def test_swapout_pause_survives_denial_and_expires(private_table, monkeypatch, initial_pages):
    # Simulate kernel counters without swapping out a single page.
    now = [100]
    pages = [initial_pages]
    clock = SimpleNamespace(monotonic_ns=lambda: now[0] * 10**9, monotonic=lambda: now[0])
    monkeypatch.setattr(store, "time", clock)
    monkeypatch.setattr(
        gate, "host_memory", lambda: HostMemory(128 * GIB, 40 * GIB, False, pages[0])
    )
    assert gate.status()["growth_bytes"] == 30 * GIB
    pages[0] += 1
    now[0] += 1
    with pytest.raises(MemoryError, match="recent swap-out True"):
        gate.admit(128 << 20, refresh=True)
    report = gate.status()
    assert report["recent_swapout"] and not report["elevated_pressure"]
    assert report["growth_bytes"] == report["committed_bytes"] == 0
    now[0] += 4
    assert gate.status()["growth_bytes"] == 0
    # A new increment extends the pause. Static swap usage does not.
    pages[0] += 1
    assert gate.status()["recent_swapout"]
    now[0] += 5
    assert gate.status()["growth_bytes"] == 30 * GIB
    pages[0] += 1
    now[0] += 60
    assert not gate.status()["recent_swapout"]


def test_live_owner_does_not_miss_swapouts_during_a_long_solve(private_table, monkeypatch):
    now = [100]
    pages = [0]
    pressure = [False]
    clock = SimpleNamespace(monotonic_ns=lambda: now[0] * 10**9, monotonic=lambda: now[0])
    monkeypatch.setattr(store, "time", clock)
    monkeypatch.setattr(gate, "process_usage", lambda pid: (1, 256 << 20))
    monkeypatch.setattr(gate, "_allocator_bytes", lambda: (0, 0))
    monkeypatch.setattr(
        gate, "host_memory", lambda: HostMemory(128 * GIB, 40 * GIB, pressure[0], pages[0])
    )
    held = gate.admit(GIB)
    now[0] += 90
    pages[0] += 2048
    assert gate.admit(GIB, refresh=True) == held
    assert gate.status()["recent_swapout"]
    with pytest.raises(MemoryError, match="recent swap-out True"):
        gate.admit(held + 1)
    with pytest.raises(MemoryError):
        gate.admit(additional_bytes=1)
    pressure[0] = True
    with pytest.raises(MemoryError, match="pressure True"):
        gate.admit(GIB, refresh=True)


def test_low_free_with_large_file_cache_still_limits_small_jobs(monkeypatch):
    monkeypatch.setattr(gate, "recent_swapout", lambda name, pages, live: False)
    monkeypatch.setattr(gate, "process_usage", lambda pid: (1, 0))
    free = 768 << 20
    sample = HostMemory(128 * GIB, free, False, 0, 70 * GIB)
    monkeypatch.setattr(gate, "host_memory", lambda: sample)
    assert gate._decide({}, 0, 0)["grant_bytes"] == 128 << 20
    assert gate._decide({}, None, 0)["growth_bytes"] == 256 << 20
    with pytest.raises(MemoryError):
        gate._decide({}, (256 << 20) + 1, 0)
    # Once the first grant is resident, a second small process must stop.
    sample = sample._replace(available=512 << 20)
    assert gate._decide({}, None, 0)["growth_bytes"] == 0
    with pytest.raises(MemoryError):
        gate._decide({}, 0, 0)
    sample = sample._replace(available=free)
    sample = sample._replace(pressure=True)
    with pytest.raises(MemoryError):
        gate._decide({}, 0, 0)
    sample = sample._replace(pressure=False, cache_hint=0)
    assert gate._decide({}, None, 0)["growth_bytes"] == 0


def test_budget_charges_only_outstanding_growth_against_free_memory(monkeypatch):
    # There is room for a further 10 GiB. Of that, 4 GiB is already promised.
    usage = {1: (10, 8 * GIB), 2: (20, 2 * GIB)}
    monkeypatch.setattr(gate, "host_memory", lambda: HostMemory(128 * GIB, 50 * GIB, False))
    monkeypatch.setattr(gate, "process_usage", usage.get)
    monkeypatch.setattr(gate, "os", SimpleNamespace(getpid=lambda: 2))
    rows = {1: (10, 12 * GIB)}
    report = gate._decide(rows, 8 * GIB, 6 * GIB)
    assert report["observed_bytes"] == 10 * GIB
    assert report["outstanding_bytes"] == 10 * GIB
    assert report["committed_bytes"] == 20 * GIB
    assert report["growth_bytes"] == 0
    # A smaller nested request cannot drop the live process's grant.
    assert gate._decide(rows, 1, 0)["grant_bytes"] == 8 * GIB
    with pytest.raises(MemoryError):
        gate._decide(rows.copy(), 0, 6 * GIB + 1)
    # Already materialized bytes count even when they exceed the original forecast.
    usage[1] = (10, 14 * GIB)
    assert gate._decide(rows, None, 0)["committed_bytes"] == 22 * GIB


def test_project_cap_pressure_and_birth_identity(monkeypatch):
    pid = os.getpid()
    rows = {pid: (22, 80 * GIB), 1: (11, GIB)}
    monkeypatch.setattr(gate, "host_memory", lambda: HostMemory(128 * GIB, 128 * GIB, False))
    monkeypatch.setattr(gate, "process_usage", {pid: (23, 1)}.get)
    report = gate._decide(rows, 0, 0)
    assert rows == {pid: (23, 128 << 20)}
    assert report["reserve_bytes"] == 40 * GIB
    limit = 128 * GIB * 65 // 100
    assert gate._decide(rows, limit, 0)["growth_bytes"] == 0
    with pytest.raises(MemoryError):
        gate._decide(rows.copy(), limit + 1, 0)
    monkeypatch.setattr(gate, "host_memory", lambda: HostMemory(8 * GIB, 7 * GIB, True))
    assert gate._decide({}, None, 0)["growth_bytes"] == 0
    with pytest.raises(MemoryError, match="pressure True"):
        gate._decide({}, 1, 0)


def test_local_hit_does_not_sample_or_change_a_sibling_grant(monkeypatch):
    monkeypatch.setattr(gate, "_local", (os.getpid(), 256 << 20))
    calls = []
    monkeypatch.setattr(
        gate, "transact", lambda *args: calls.append(args) or {"grant_bytes": 257 << 20}
    )
    assert gate.admit(256 << 20) == gate.admit() == 256 << 20
    assert not calls
    gate.admit(257 << 20)
    gate.admit(refresh=True)
    assert len(calls) == 2
    for bad in (-1, True, 0.5):
        with pytest.raises(ValueError):
            gate.admit(bad)


def test_standalone_workspace_is_growth_and_only_explicitly_paid_scratch_is_reusable(monkeypatch):
    requests = []
    monkeypatch.setattr(gate, "_local", (os.getpid(), 128 << 20))
    monkeypatch.setattr(
        gate, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    gate.ensure_workspace(64 << 20)
    with gate.workspace_scope():
        gate.cover_workspace(64 << 20)
        gate.ensure_workspace(64 << 20)
        gate.ensure_workspace(80 << 20)
        gate.ensure_workspace(80 << 20)
    gate.ensure_workspace(64 << 20)
    assert requests == [64 << 20, 80 << 20, 64 << 20]


def test_workspace_scoping_categories_nesting_fork_exceptions_and_weak_lifetime(monkeypatch):
    requests: list[int] = []
    deny_above = [1 << 60]
    current_pid = [os.getpid()]

    def fake_admit(*, additional_bytes: int) -> int:
        requests.append(additional_bytes)
        if additional_bytes > deny_above[0]:
            raise MemoryError("budget exceeded")
        return additional_bytes

    monkeypatch.setattr(gate, "admit", fake_admit)
    monkeypatch.setattr(gate, "os", SimpleNamespace(getpid=lambda: current_pid[0]))

    ws_a = gate.Workspace()
    ws_b = gate.Workspace()

    # Loose direct calls outside a scope always revalidate, even after cover().
    ws_a.cover(64 << 20)
    ws_a.check(64 << 20)
    ws_a.check(64 << 20)
    assert requests == [64 << 20, 64 << 20]
    requests.clear()

    # Separate categories inside one scope do not cover each other's overlapping scratch.
    with gate.workspace_scope():
        gate.cover_workspace(64 << 20)
        gate.ensure_workspace(64 << 20)
        ws_a.check(64 << 20)
        ws_a.check(64 << 20)
        ws_b.check(64 << 20)
        ws_b.check(64 << 20)
        assert requests == [64 << 20, 64 << 20]

        # Nested scope revalidates independently and never leaks growth back to outer.
        with gate.workspace_scope():
            ws_a.check(64 << 20)
            ws_a.check(80 << 20)
            ws_a.check(80 << 20)
        assert requests == [64 << 20, 64 << 20, 64 << 20, 80 << 20]
        ws_a.check(64 << 20)
        assert len(requests) == 4
        ws_a.check(80 << 20)
        assert len(requests) == 5

        # Denied growth is not cached, and a forked PID must revalidate.
        deny_above[0] = 80 << 20
        with pytest.raises(MemoryError):
            ws_a.check(96 << 20)
        with pytest.raises(MemoryError):
            ws_a.check(96 << 20)
        assert requests[-2:] == [96 << 20, 96 << 20]
        deny_above[0] = 1 << 60

        current_pid[0] += 1
        ws_a.check(64 << 20)
        assert requests[-1] == 64 << 20

        # Weakly keyed coverage never retains transient owners during or after a scope.
        ephemeral = gate.Workspace()
        ref = weakref.ref(ephemeral)
        ephemeral.check(32 << 20)
        del ephemeral
        gc.collect()
        assert ref() is None

    # Exception exit still clears the active scope so subsequent calls revalidate.
    with pytest.raises(RuntimeError), gate.workspace_scope():
        ws_a.check(64 << 20)
        raise RuntimeError("abort")
    before = len(requests)
    ws_a.check(64 << 20)
    assert len(requests) == before + 1


def test_incomplete_writer_and_incompatible_protocol_do_not_reset_live_grants():
    with mmap.mmap(-1, store._SIZE) as view:
        rows = {42: (13, GIB)}
        store._commit(view, rows)
        assert store._load(view) == rows
        # A torn write in the uncommitted bank must not replace a live reservation.
        end = 1 + store._BANK
        view[end : end + 4] = b"BAD!"
        assert store._load(view) == rows
        view[1:5] = b"OLD!"
        with pytest.raises(RuntimeError, match="incompatible"):
            store._load(view)
        view[1:5] = store._VERSION
        view[1 + store._HEADER.size] ^= 1
        with pytest.raises(RuntimeError, match="checksum"):
            store._load(view)
        view[0] = 0
        with pytest.raises(RuntimeError, match="marker"):
            store._load(view)


class _SimulatedCrash(BaseException):
    pass


class _CrashTable(bytearray):
    """Interruptible bytearray table supporting the buffer protocol."""

    def __init__(self) -> None:
        super().__init__(store._SIZE)
        self.fail_on = None

    def __setitem__(self, key, value) -> None:
        if self.fail_on is not None:
            action = self.fail_on(key, value)
            if action == "abort":
                raise _SimulatedCrash
            if isinstance(action, int):
                super().__setitem__(slice(key.start, key.start + action), value[:action])
                raise _SimulatedCrash
        super().__setitem__(key, value)


@pytest.mark.parametrize(
    "fail_on",
    [
        lambda key, value: "abort" if isinstance(key, slice) else None,
        lambda key, value: 5 if isinstance(key, slice) else None,
        lambda key, value: "abort" if key == 0 else None,
    ],
    ids=["before-bank1", "torn-bank1", "before-marker"],
)
def test_interrupted_first_commit_recovers_without_stranding(fail_on):
    table = _CrashTable()
    table.fail_on = fail_on
    with pytest.raises(_SimulatedCrash):
        store._commit(table, {42: (13, GIB)})
    assert table[0] == 0
    assert table[store._INIT_MARKER] == store._INIT_PENDING
    assert store._load(table) == {}

    table.fail_on = None
    replacement = {99: (7, 2 * GIB)}
    store._commit(table, replacement)
    assert table[0] == 1
    assert table[store._INIT_MARKER] == 0
    assert store._load(table) == replacement


def test_post_publish_and_later_interruptions_keep_committed_grants():
    first = {42: (13, GIB)}
    second = {42: (13, GIB), 99: (7, 2 * GIB)}
    table = _CrashTable()
    table.fail_on = (
        lambda key, value: "abort" if key == store._INIT_MARKER and value == 0 else None
    )
    with pytest.raises(_SimulatedCrash):
        store._commit(table, first)
    assert table[0] == 1
    assert table[store._INIT_MARKER] == store._INIT_PENDING
    assert store._load(table) == first

    table.fail_on = None
    store._commit(table, second)
    assert table[0] == 2
    assert table[store._INIT_MARKER] == 0
    assert store._load(table) == second

    for fail_on in (
        lambda key, value: "abort" if key == 0 else None,
        lambda key, value: 6 if isinstance(key, slice) else None,
    ):
        table.fail_on = fail_on
        with pytest.raises(_SimulatedCrash):
            store._commit(table, first)
        assert table[0] == 2
        assert store._load(table) == second


def test_ordinary_table_compatibility_and_marker_zero_rejections():
    ordinary = _CrashTable()
    payload = store._ENTRY.pack(42, 13, GIB)
    block = store._HEADER.pack(store._VERSION, 1, zlib.crc32(payload)) + payload
    ordinary[1 : 1 + len(block)] = block
    ordinary[0] = 1
    assert store._load(ordinary) == {42: (13, GIB)}
    store._commit(ordinary, {42: (13, GIB), 99: (7, 2 * GIB)})
    assert ordinary[0] == 2
    assert ordinary[store._INIT_MARKER] == 0

    def corrupt_committed() -> _CrashTable:
        t = _CrashTable()
        store._commit(t, {42: (13, GIB)})
        t[0] = 0
        return t

    def legacy_nonempty() -> _CrashTable:
        t = _CrashTable()
        t[1:5] = store._VERSION
        return t

    def dirty_bank2() -> _CrashTable:
        t = _CrashTable()
        t[store._INIT_MARKER] = store._INIT_PENDING
        t[store._BANK2] = 1
        return t

    def bad_sentinel() -> _CrashTable:
        t = _CrashTable()
        t[store._INIT_MARKER] = 1
        return t

    def bad_active() -> _CrashTable:
        t = _CrashTable()
        t[0] = 3
        return t

    for factory in (corrupt_committed, legacy_nonempty, dirty_bank2, bad_sentinel, bad_active):
        table = factory()
        snapshot = bytes(table)
        with pytest.raises(RuntimeError, match="marker"):
            store._load(table)
        with pytest.raises(RuntimeError, match="marker"):
            store._commit(table, {99: (7, 2 * GIB)})
        assert bytes(table) == snapshot


def test_cache_trim_retries_once_only_when_it_can_help(monkeypatch):
    rows = {}
    cache = [2 * GIB]
    probes = []

    def measure():
        probes.append(cache[0])
        return HostMemory(8 * GIB, 4 * GIB - cache[0], False)

    def commit(name, decide):
        pending = rows.copy()
        report = decide(pending)
        rows.update(pending)
        return report

    mx = SimpleNamespace(
        get_active_memory=lambda: GIB,
        get_cache_memory=lambda: cache[0],
        clear_cache=lambda: cache.__setitem__(0, 0),
    )
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setattr(gate, "_local", (0, 0))
    monkeypatch.setattr(gate, "transact", commit)
    monkeypatch.setattr(gate, "host_memory", measure)
    monkeypatch.setattr(gate, "process_usage", lambda pid: (1, GIB + cache[0]))
    with pytest.raises(MemoryError):
        gate.admit(9 * GIB)
    assert probes == [2 * GIB] and not rows
    assert gate.admit(additional_bytes=GIB) == 2 * GIB
    assert probes == [2 * GIB, 2 * GIB, 0]
    assert rows == {os.getpid(): (1, 2 * GIB)}

    rows.clear()
    cache[0] = 2 * GIB
    # An MD observation names the idle portion of its otherwise absolute plan.
    assert gate.admit(4 * GIB, additional_bytes=GIB, mlx_sample=(GIB, 2 * GIB)) == 2 * GIB
    assert cache[0] == 0


def test_mlx_and_host_usage_are_overlapping_lower_bounds(monkeypatch):
    monkeypatch.setattr(gate, "host_memory", lambda: HostMemory(128 * GIB, 96 * GIB, False))
    monkeypatch.setattr(gate, "process_usage", lambda pid: (11, 4 * GIB))
    for allocator, expected in [(2, 5), (6, 7)]:
        receipt = gate._decide({}, 0, GIB, allocator * GIB)
        assert receipt["grant_bytes"] == expected * GIB
        assert receipt["observed_bytes"] == 4 * GIB
        assert receipt["outstanding_bytes"] == (expected - 4) * GIB


@pytest.fixture
def private_table(monkeypatch):
    """Use an exclusive test semaphore and never touch another user's or test's table."""
    import _posixshmem

    name = "/mxa_t_" + secrets.token_hex(8)
    key = (zlib.crc32(name.encode()) & 0x7FFFFFFF) or 1
    sem = store._LIBC.semget(key, 1, 0o1000 | 0o2000 | 0o600)
    assert sem >= 0
    monkeypatch.setattr(gate, "_NAME", name)
    monkeypatch.setattr(gate, "_local", (0, 0))
    monkeypatch.setattr(gate, "host_memory", lambda: HostMemory(8 * GIB, 8 * GIB, False))
    try:
        yield name
    finally:
        with suppress(FileNotFoundError):
            _posixshmem.shm_unlink(name)
        with suppress(FileNotFoundError):
            _posixshmem.shm_unlink(name + "_vm")
        assert store._LIBC.semctl(sem, 0, 0, 0) == 0


def test_writer_death_unlocks_without_forgetting_live_owners(private_table):
    # The current test worker may already be larger than this forecast.
    granted = gate.admit(192 << 20)
    assert granted >= 192 << 20
    code = """
import os, sys
from mlx_atomistic._admission_store import transact
def interrupt(rows):
    rows.clear()
    os._exit(17)
transact(sys.argv[1], interrupt)
"""
    child = subprocess.run([sys.executable, "-B", "-c", code, private_table], timeout=10)
    assert child.returncode == 17
    assert gate.status()["grant_bytes"] == granted


@pytest.mark.parametrize("available, swapouts", [(8, None), (6, 0)])
def test_two_clients_cannot_reserve_the_same_last_bytes(private_table, available, swapouts):
    # The input is a forecast. The processes never allocate the requested GiB.
    code = """
import sys
from mlx_atomistic import _admission as gate
from mlx_atomistic._admission_host import HostMemory
gate._NAME = sys.argv[1]
gate.host_memory = lambda: HostMemory(8 << 30, int(sys.argv[2]) << 30, False,
                                     None if sys.argv[3] == "None" else int(sys.argv[3]))
print("ready", flush=True)
for _ in sys.stdin:
    try:
        gate.admit(3 << 30, refresh=True)
    except MemoryError:
        print("denied", flush=True)
    else:
        print("accepted", flush=True)
"""

    def reply(child):
        assert select.select([child.stdout], [], [], 10)[0]
        return child.stdout.readline().strip()

    def send(child):
        child.stdin.write("go\n")
        child.stdin.flush()

    with ExitStack() as stack:
        clients = []
        for _ in range(2):
            child = stack.enter_context(
                subprocess.Popen(
                    [
                        sys.executable, "-B", "-c", code, private_table,
                        str(available), str(swapouts),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            stack.callback(child.kill)
            clients.append(child)
        assert [reply(c) for c in clients] == ["ready", "ready"]
        for child in clients:
            send(child)
        results = [reply(c) for c in clients]
        assert sorted(results) == ["accepted", "denied"]
        assert gate.status()["process_count"] == 1
        winner = clients[results.index("accepted")]
        loser = clients[results.index("denied")]
        winner.kill()
        winner.wait(timeout=5)
        send(loser)
        assert reply(loser) == "accepted"
        assert gate.status()["committed_bytes"] == 3 << 30
    assert gate.status()["committed_bytes"] == 0
