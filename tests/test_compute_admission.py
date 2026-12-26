"""Exercise shared compute admission with byte arithmetic and tiny isolated processes."""

from __future__ import annotations

import mmap
import os
import secrets
import select
import subprocess
import sys
import zlib
from contextlib import ExitStack, suppress
from types import SimpleNamespace

import pytest

from mlx_atomistic import _admission as gate
from mlx_atomistic import _admission_store as store

GIB = 1 << 30


def test_budget_charges_only_outstanding_growth_against_free_memory(monkeypatch):
    # There is room for a further 10 GiB. Of that, 4 GiB is already promised.
    usage = {1: (10, 8 * GIB), 2: (20, 2 * GIB)}
    monkeypatch.setattr(gate, "host_memory", lambda: (128 * GIB, 50 * GIB, False))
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
    monkeypatch.setattr(gate, "host_memory", lambda: (128 * GIB, 128 * GIB, False))
    monkeypatch.setattr(gate, "process_usage", {pid: (23, 1)}.get)
    report = gate._decide(rows, 0, 0)
    assert rows == {pid: (23, 128 << 20)}
    assert report["reserve_bytes"] == 40 * GIB
    limit = 128 * GIB * 65 // 100
    assert gate._decide(rows, limit, 0)["growth_bytes"] == 0
    with pytest.raises(MemoryError):
        gate._decide(rows.copy(), limit + 1, 0)
    monkeypatch.setattr(gate, "host_memory", lambda: (8 * GIB, 7 * GIB, True))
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


class _CrashTable:
    """Fake bytearray-backed admission table that can interrupt any write."""

    def __init__(self, data: bytearray | None = None) -> None:
        self.data = bytearray(store._SIZE) if data is None else bytearray(data)
        self.fail_on = None

    def __enter__(self) -> _CrashTable:
        return self

    def __exit__(self, *args) -> bool:
        return False

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value) -> None:
        if self.fail_on is not None:
            action = self.fail_on(key, value)
            if action == "abort":
                raise _SimulatedCrash
            if isinstance(action, int):
                assert isinstance(key, slice)
                start = 0 if key.start is None else key.start
                self.data[start : start + action] = value[:action]
                raise _SimulatedCrash
        self.data[key] = value


def test_interrupted_first_commit_recovers_and_later_interruptions_keep_grants():
    first_rows = {42: (13, GIB)}
    second_rows = {99: (7, 2 * GIB)}
    third_rows = {42: (13, GIB), 99: (7, 2 * GIB)}

    # Interrupt right after setting the sentinel, before writing bank 1.
    armed = _CrashTable()
    armed.fail_on = lambda key, value: "abort" if isinstance(key, slice) else None
    with pytest.raises(_SimulatedCrash):
        store._commit(armed, first_rows)
    assert armed[0] == 0
    assert armed[store._INIT_MARKER] == store._INIT_PENDING
    assert armed[1 : store._BANK2] == bytes(store._BANK)
    assert store._load(armed) == {}
    armed.fail_on = None
    store._commit(armed, second_rows)
    assert store._load(armed) == second_rows
    assert armed[store._INIT_MARKER] == 0

    # Interrupt right between filling bank 1 and publishing the commit marker.
    table = _CrashTable()
    table.fail_on = lambda key, value: "abort" if key == 0 else None
    with pytest.raises(_SimulatedCrash):
        store._commit(table, first_rows)
    assert table[0] == 0
    assert table[store._INIT_MARKER] == store._INIT_PENDING
    assert table[1 : store._BANK2] != bytes(store._BANK)
    assert store._load(table) == {}

    # A second client recovers cleanly and clears the initialization sentinel.
    table.fail_on = None
    store._commit(table, second_rows)
    assert table[0] == 1
    assert table[store._INIT_MARKER] == 0
    assert store._load(table) == second_rows

    # A torn slice write during the first commit also leaves future clients unblocked.
    torn = _CrashTable()
    torn.fail_on = lambda key, value: 5 if isinstance(key, slice) else None
    with pytest.raises(_SimulatedCrash):
        store._commit(torn, first_rows)
    assert torn[0] == 0
    assert torn[store._INIT_MARKER] == store._INIT_PENDING
    assert store._load(torn) == {}
    torn.fail_on = None
    store._commit(torn, second_rows)
    assert store._load(torn) == second_rows
    assert torn[store._INIT_MARKER] == 0

    # Interrupting right after publishing bank 1 but before clearing the sentinel
    # preserves the committed grant and clears the sentinel on the next write.
    after_publish = _CrashTable()
    after_publish.fail_on = (
        lambda key, value: "abort" if key == store._INIT_MARKER and value == 0 else None
    )
    with pytest.raises(_SimulatedCrash):
        store._commit(after_publish, first_rows)
    assert after_publish[0] == 1
    assert after_publish[store._INIT_MARKER] == store._INIT_PENDING
    assert store._load(after_publish) == first_rows
    after_publish.fail_on = None
    store._commit(after_publish, third_rows)
    assert after_publish[0] == 2
    assert after_publish[store._INIT_MARKER] == 0
    assert store._load(after_publish) == third_rows

    # Later interruptions before flipping the marker keep committed grants intact.
    after_publish.fail_on = lambda key, value: "abort" if key == 0 else None
    with pytest.raises(_SimulatedCrash):
        store._commit(after_publish, second_rows)
    assert after_publish[0] == 2
    assert store._load(after_publish) == third_rows

    after_publish.fail_on = lambda key, value: 6 if isinstance(key, slice) else None
    with pytest.raises(_SimulatedCrash):
        store._commit(after_publish, second_rows)
    assert after_publish[0] == 2
    assert store._load(after_publish) == third_rows


def test_ambiguous_or_corrupt_marker_zero_tables_are_rejected():
    # Ordinary pre-existing tables without the sentinel remain readable and writable.
    ordinary = _CrashTable()
    payload = store._ENTRY.pack(42, 13, GIB)
    block = store._HEADER.pack(store._VERSION, 1, zlib.crc32(payload)) + payload
    ordinary[1 : 1 + len(block)] = block
    ordinary[0] = 1
    assert store._load(ordinary) == {42: (13, GIB)}
    store._commit(ordinary, {42: (13, GIB), 99: (7, 2 * GIB)})
    assert ordinary[0] == 2
    assert ordinary[store._INIT_MARKER] == 0
    assert store._load(ordinary) == {42: (13, GIB), 99: (7, 2 * GIB)}

    # A committed table whose marker was lost (without the first-write sentinel)
    # is never silently reset, and direct commits refuse to overwrite it.
    committed = _CrashTable()
    store._commit(committed, {42: (13, GIB)})
    assert committed[store._INIT_MARKER] == 0
    committed[0] = 0
    snapshot = bytes(committed.data)
    with pytest.raises(RuntimeError, match="marker"):
        store._load(committed)
    with pytest.raises(RuntimeError, match="marker"):
        store._commit(committed, {99: (7, 2 * GIB)})
    assert bytes(committed.data) == snapshot

    # An ambiguous pre-sentinel nonempty bank 1 with marker 0 stays rejected.
    legacy_torn = _CrashTable()
    legacy_torn[1:5] = store._VERSION
    with pytest.raises(RuntimeError, match="marker"):
        store._load(legacy_torn)

    # Sentinel set with a nonempty bank 2 is inconsistent and must fail closed.
    dirty_bank2 = _CrashTable()
    dirty_bank2[store._INIT_MARKER] = store._INIT_PENDING
    dirty_bank2[store._BANK2] = 1
    with pytest.raises(RuntimeError, match="marker"):
        store._load(dirty_bank2)
    with pytest.raises(RuntimeError, match="marker"):
        store._commit(dirty_bank2, {99: (7, 2 * GIB)})

    # An unrecognized byte in the spare sentinel position fails closed.
    bad_sentinel = _CrashTable()
    bad_sentinel[store._INIT_MARKER] = 1
    with pytest.raises(RuntimeError, match="marker"):
        store._load(bad_sentinel)

    # An out-of-range active bank marker fails closed on both load and commit.
    bad_active = _CrashTable()
    bad_active[0] = 3
    with pytest.raises(RuntimeError, match="marker"):
        store._load(bad_active)
    with pytest.raises(RuntimeError, match="marker"):
        store._commit(bad_active, {99: (7, 2 * GIB)})


def test_transact_recovers_from_interrupted_init_and_clears_stale_sentinel(monkeypatch):
    table = _CrashTable()
    truncated: list[int] = []

    class _NoopLock:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    fake_os = SimpleNamespace(
        O_RDWR=os.O_RDWR,
        O_CREAT=os.O_CREAT,
        fstat=lambda _fd: SimpleNamespace(
            st_uid=os.geteuid(),
            st_mode=0o600,
            st_size=0 if not truncated else store._SIZE,
        ),
        geteuid=os.geteuid,
        ftruncate=lambda _fd, size: truncated.append(size),
        close=lambda _fd: None,
    )
    monkeypatch.setattr(store, "_exclusive", lambda _name: _NoopLock())
    monkeypatch.setattr(store, "os", fake_os)
    monkeypatch.setattr(store, "mmap", SimpleNamespace(mmap=lambda _fd, _size: table))
    monkeypatch.setitem(
        sys.modules, "_posixshmem", SimpleNamespace(shm_open=lambda *args, **kwargs: 99)
    )

    # Interrupted first commit through transact leaves future readers and writers working.
    table.fail_on = lambda key, value: "abort" if key == 0 else None
    with pytest.raises(_SimulatedCrash):
        store.transact(
            "/mxa_fake", lambda rows: rows.__setitem__(42, (13, GIB)) or {"committed": True}
        )
    assert truncated == [store._SIZE]
    table.fail_on = None
    assert store.transact("/mxa_fake", lambda rows: {"rows": rows.copy()}) == {"rows": {}}
    assert store.transact(
        "/mxa_fake", lambda rows: rows.__setitem__(99, (7, 2 * GIB)) or {"committed": True}
    ) == {"committed": True}
    assert table[0] == 1
    assert table[store._INIT_MARKER] == 0

    # A read-only transact clears a stale init sentinel left after publication.
    table[store._INIT_MARKER] = store._INIT_PENDING
    seen = store.transact("/mxa_fake", lambda rows: {"rows": rows.copy()})
    assert seen == {"rows": {99: (7, 2 * GIB)}}
    assert table[0] == 1
    assert table[store._INIT_MARKER] == 0


def test_cache_trim_retries_once_only_when_it_can_help(monkeypatch):
    rows = {}
    cache = [2 * GIB]
    probes = []

    def measure():
        probes.append(cache[0])
        return 8 * GIB, 4 * GIB - cache[0], False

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
    monkeypatch.setattr(gate, "host_memory", lambda: (128 * GIB, 96 * GIB, False))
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
    monkeypatch.setattr(gate, "host_memory", lambda: (8 * GIB, 8 * GIB, False))
    try:
        yield name
    finally:
        with suppress(FileNotFoundError):
            _posixshmem.shm_unlink(name)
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


def test_two_clients_cannot_reserve_the_same_last_bytes(private_table):
    # The input is a forecast. The processes never allocate the requested GiB.
    code = """
import sys
from mlx_atomistic import _admission as gate
gate._NAME = sys.argv[1]
gate.host_memory = lambda: (8 << 30, 8 << 30, False)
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
                    [sys.executable, "-B", "-c", code, private_table],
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
