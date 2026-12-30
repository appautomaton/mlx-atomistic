"""Exercise the native memory probes without importing the runtime."""

from __future__ import annotations

import ctypes
import errno
import importlib.util
import os
import select
import subprocess
import sys
from pathlib import Path

import pytest

_SOURCE = Path(__file__).parents[1] / "src" / "mlx_atomistic" / "_admission_host.py"
_SPEC = importlib.util.spec_from_file_location("_admission_host", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
host = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(host)


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="native telemetry only")
def test_native_host_snapshot() -> None:
    sample = host.host_memory()
    assert 0 <= sample.available <= sample.total
    assert sample.total > 0
    assert isinstance(sample.pressure, bool)
    if sys.platform == "darwin":
        assert isinstance(sample.swapouts, int) and sample.swapouts >= 0
        assert sample.page_size == os.sysconf("SC_PAGE_SIZE")
        assert sum(sample.breakdown().values()) == sample.total
        assert "purgeable" in sample.overlapping()
    else:
        assert sample.swapouts is None
        assert sample.breakdown() == {}
        assert sample.overlapping() == {}


@pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="native telemetry only")
def test_process_identity_survives_exec_and_detects_exit() -> None:
    allocated = 8 << 20
    after_exec = (
        f"import sys; memory = bytearray({allocated}); "
        "memory[::4096] = b'x' * (len(memory) // 4096); "
        "print('allocated', flush=True); sys.stdin.readline()"
    )
    before_exec = (
        "import os, sys; print('started', flush=True); sys.stdin.readline(); "
        f"os.execv(sys.executable, [sys.executable, '-B', '-c', {after_exec!r}])"
    )
    with subprocess.Popen(
        [sys.executable, "-B", "-c", before_exec],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        assert child.stdin is not None and child.stdout is not None
        try:
            assert select.select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline().strip() == "started"
            before = host.process_usage(child.pid)
            assert before is not None and min(before) > 0

            child.stdin.write("\n")
            child.stdin.flush()
            assert select.select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline().strip() == "allocated"
            after = host.process_usage(child.pid)
            assert after is not None
            assert after[0] == before[0]
            assert after[1] >= allocated

            child.stdin.close()
            os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
            assert host.process_usage(child.pid) is None
            assert child.wait(timeout=5) == 0
            assert host.process_usage(child.pid) is None
        finally:
            if child.poll() is None:
                child.kill()


@pytest.mark.parametrize(("pressure", "expected"), [(1, False), (2, True), (4, True), (0, True)])
def test_darwin_pressure_and_conservative_available(monkeypatch, pressure, expected) -> None:
    def sysctl_int(name, value):
        return {
            b"hw.memsize": 1 << 30,
            b"kern.memorystatus_vm_pressure_level": pressure,
            b"vm.page_booter_count": 3,
            b"vm.page_free_count": 4,
            b"vm.page_speculative_count": 4,
        }[name]

    monkeypatch.setattr(host, "_sysctl_int", sysctl_int)
    stats = host._VMStatistics64Rev1(
        free_count=8, speculative_count=4, purgeable_count=128,
        external_page_count=8192, swapins=4, swapouts=39,
    )
    monkeypatch.setattr(host, "_darwin_vm_stats", lambda: stats)
    sample = host._darwin_host_memory()
    page_size = os.sysconf("SC_PAGE_SIZE")
    assert sample.total == 1 << 30
    assert sample.available == 8 * page_size
    assert sample.pressure is expected and sample.swapouts == 39
    assert sample.cache_hint == (8192 - 4) * page_size
    assert sample.breakdown()["file_backed_excluding_speculative"] == (8192 - 4) * page_size


def test_darwin_vm_statistics_rev1_layout():
    # The Mach interface uses a count of 32-bit integers, including the 64-bit fields.
    assert ctypes.sizeof(host._VMStatistics64Rev1) == 38 * 4
    assert host._VMStatistics64Rev1.swapouts.offset == 120


@pytest.mark.parametrize("page", [4096, 16384])
def test_darwin_cache_views_keep_the_sampled_page_size_and_never_sum(monkeypatch, page):
    stats = host._VMStatistics64Rev1(
        free_count=100, speculative_count=10, external_page_count=110,
        inactive_count=80, purgeable_count=70, internal_page_count=90,
    )
    counters = {
        b"hw.memsize": 8 << 30,
        b"kern.memorystatus_vm_pressure_level": 1,
        b"vm.page_free_count": 60,
        b"vm.page_speculative_count": 10,
    }

    def read(name, value):
        if name not in counters:
            raise OSError("optional counter unavailable")
        return counters[name]

    monkeypatch.setattr(host, "sys", type("System", (), {"platform": "darwin"}))
    monkeypatch.setattr(host, "_sysctl_int", read)
    monkeypatch.setattr(host, "_darwin_vm_stats", lambda: stats)
    with monkeypatch.context() as patch:
        patch.setattr(host.os, "sysconf", lambda key: page)
        sample = host._darwin_host_memory()
    assert sample.page_size == page
    assert sample.total == 8 << 30 and sample.available == 70 * page
    assert sample.breakdown()["file_backed_excluding_speculative"] == 100 * page
    assert sample.cache_hint == 100 * page
    views = {"speculative": 10 * page, "purgeable": 70 * page, "inactive": 80 * page}
    assert sample.overlapping() == views
    counters.update({b"vm.page_reusable_count": 55, b"vm.page_cleaned_count": 2})
    assert sample.overlapping() == {**views, "reusable": 55 * page, "cleaned": 2 * page}
    assert sum(sample.breakdown().values()) == sample.total
    monkeypatch.setattr(host.os, "sysconf", lambda key: 0)
    with pytest.raises(OSError, match="invalid macOS"):
        host._darwin_host_memory()


@pytest.mark.parametrize(("direct", "expected"), [(3, 5), (12, 8), (None, 8)])
def test_admission_cross_checks_cached_mach_counts(monkeypatch, direct, expected):
    stats = host._VMStatistics64Rev1(free_count=8, speculative_count=2, external_page_count=1)

    def sysctl_int(name, value):
        if name == b"hw.memsize":
            return 1 << 30
        if name == b"kern.memorystatus_vm_pressure_level":
            return 1
        if name == b"vm.page_speculative_count":
            return 2
        if name == b"vm.page_free_count" and direct is not None:
            return direct
        raise OSError("no optional counter")

    monkeypatch.setattr(host, "_sysctl_int", sysctl_int)
    monkeypatch.setattr(host, "_darwin_vm_stats", lambda: stats)
    sample = host._darwin_host_memory()
    page = os.sysconf("SC_PAGE_SIZE")
    assert sample.available == expected * page
    assert sample.breakdown()["free_including_speculative"] == 8 * page
    assert sample.breakdown()["file_backed_excluding_speculative"] == 0


def test_darwin_snapshot_reconciles_real_pages_without_summing_overlaps(monkeypatch):
    # Raw page counts on a 128 GiB Mac. Speculative pages are also file-backed.
    stats = host._VMStatistics64Rev1(
        free_count=2_651_703, speculative_count=37_517, external_page_count=2_282_706,
        internal_page_count=2_918_263, wire_count=444_898, compressor_page_count=69_548,
        purgeable_count=290_000,
    )
    monkeypatch.setattr(host, "sys", type("System", (), {"platform": "darwin"}))
    monkeypatch.setattr(host.os, "sysconf", lambda key: 16_384)
    monkeypatch.setattr(host, "_sysctl_int", lambda name, value: 59_007)
    sample = host.HostMemory(128 << 30, stats.free_count * 16_384, False, 0, vm=stats)
    parts = sample.breakdown()
    assert parts["unclassified"] == 0
    assert parts["boot_reserved"] == 59_007 * 16_384
    assert parts["file_backed_excluding_speculative"] == 2_245_189 * 16_384
    stats.wire_count += 1
    assert sample.breakdown()["unclassified"] == -16_384

    def unavailable(*args):
        raise OSError("no boot counter")

    monkeypatch.setattr(host, "_sysctl_int", unavailable)
    assert sample.breakdown()["unclassified"] == (59_007 - 1) * 16_384


def _patch_darwin_libproc(monkeypatch, *, rusage, pidinfo=None):
    class _FakeLibProc:
        def proc_pid_rusage(self, pid, flavor, usage_ptr):
            return rusage(pid, flavor, usage_ptr._obj)

        def proc_pidinfo(self, pid, flavor, arg, buf_ptr, size):
            if pidinfo is None:
                pytest.fail("unexpected proc_pidinfo call")
            assert flavor == host._PROC_PIDT_SHORTBSDINFO and arg == 0
            return pidinfo(pid, size)

    monkeypatch.setattr(host, "_darwin_libproc", lambda: _FakeLibProc())


@pytest.mark.parametrize(
    ("rusage_err", "pidinfo_result", "pidinfo_err", "expected"),
    [
        (errno.ESRCH, None, 0, None),
        (errno.EPERM, 0, errno.ESRCH, None),
        (errno.EPERM, 64, 0, errno.EPERM),
        (errno.EPERM, 0, errno.EPERM, errno.EPERM),
        (errno.EACCES, None, 0, errno.EACCES),
    ],
    ids=["esrch", "eperm-dead", "eperm-live", "eperm-denied", "eacces"],
)
def test_darwin_rusage_errors_require_esrch_to_prove_death(
    monkeypatch, rusage_err, pidinfo_result, pidinfo_err, expected
) -> None:
    def fail_rusage(_pid, _flavor, _usage):
        ctypes.set_errno(rusage_err)
        return -1

    pidinfo = None
    if pidinfo_result is not None:

        def pidinfo(_pid, _size):
            ctypes.set_errno(pidinfo_err)
            return pidinfo_result

    _patch_darwin_libproc(monkeypatch, rusage=fail_rusage, pidinfo=pidinfo)
    if expected is None:
        assert host._darwin_process_usage(555) is None
    else:
        with pytest.raises(PermissionError) as exc:
            host._darwin_process_usage(555)
        assert exc.value.errno == expected


def test_darwin_cached_exit_uses_live_only_probe(monkeypatch) -> None:
    def exited_rusage(_pid, _flavor, usage):
        usage.start_abstime = 4200
        usage.exit_abstime = 4300
        return 0

    def dead_probe(_pid, _size):
        ctypes.set_errno(errno.ESRCH)
        return 0

    _patch_darwin_libproc(monkeypatch, rusage=exited_rusage, pidinfo=dead_probe)
    assert host._darwin_process_usage(321) is None

    _patch_darwin_libproc(monkeypatch, rusage=exited_rusage, pidinfo=lambda _p, size: size)
    with pytest.raises(OSError, match="confirm exit"):
        host._darwin_process_usage(321)


def test_linux_host_uses_ancestor_cgroup_headroom(monkeypatch) -> None:
    files = {
        "/proc/meminfo": "MemTotal: 65536 kB\nMemAvailable: 32768 kB\n",
        "/proc/self/cgroup": "0::/slice/session/task\n",
        "/proc/self/mountinfo": (
            "21 20 0:21 /slice /sys/fs/memory\\040scope rw - cgroup2 cgroup rw\n"
            "22 20 0:21 /slice/session /bind rw - cgroup2 cgroup rw\n"
        ),
        "/sys/fs/memory scope/session/task/memory.max": "max\n",
        "/sys/fs/memory scope/session/memory.max": str(16 << 20),
        "/sys/fs/memory scope/session/memory.current": str(2 << 20),
        "/sys/fs/memory scope/memory.max": str(24 << 20),
        "/sys/fs/memory scope/memory.current": str(23 << 20),
    }
    monkeypatch.setattr(Path, "read_text", lambda path, **_: files[str(path)])
    assert host._linux_host_memory() == (16 << 20, 1 << 20, False)


@pytest.mark.parametrize("state", [b"S", b"Z"])
def test_linux_proc_stat_accepts_parentheses_and_non_utf8_names(monkeypatch, state) -> None:
    fields = [state, *([b"0"] * 18), b"1000", b"0", b"12"]
    stat = b"234 (a) b\xff\nc) " + b" ".join(fields)
    monkeypatch.setattr(Path, "read_bytes", lambda _: stat)
    expected = None if state == b"Z" else (1000, 12 * os.sysconf("SC_PAGE_SIZE"))
    assert host._linux_process_usage(234) == expected


def test_linux_hidden_live_process_is_ambiguous(monkeypatch) -> None:
    def missing_stat(_):
        raise FileNotFoundError

    monkeypatch.setattr(Path, "read_bytes", missing_stat)
    monkeypatch.setattr(os, "kill", lambda pid, signum: None)
    with pytest.raises(FileNotFoundError):
        host._linux_process_usage(234)
