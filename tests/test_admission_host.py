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
    total, available, elevated = host.host_memory()
    assert 0 <= available <= total
    assert total > 0
    assert isinstance(elevated, bool)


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
        return {b"hw.memsize": 1 << 30, b"kern.memorystatus_vm_pressure_level": pressure}[name]

    monkeypatch.setattr(host, "_sysctl_int", sysctl_int)
    monkeypatch.setattr(host, "_darwin_free_pages", lambda: 8)
    assert host._darwin_host_memory() == (1 << 30, 8 * os.sysconf("SC_PAGE_SIZE"), expected)


def _mock_darwin_libproc(monkeypatch, *, rusage_fn, pidinfo_fn):
    calls: list[tuple] = []

    class _FakeLibProc:
        def proc_pid_rusage(self, pid, flavor, usage_ptr):
            calls.append(("rusage", pid, flavor))
            return rusage_fn(pid, flavor, usage_ptr._obj)

        def proc_pidinfo(self, pid, flavor, arg, buf_ptr, size):
            calls.append(("pidinfo", pid, flavor, arg, size))
            return pidinfo_fn(pid, flavor, arg, buf_ptr._obj, size)

    monkeypatch.setattr(host, "_darwin_libproc", lambda: _FakeLibProc())
    return calls


def test_darwin_process_usage_live_esrch_and_cached_exit(monkeypatch) -> None:
    def live_rusage(_pid, _flavor, usage):
        usage.start_abstime = 4200
        usage.physical_footprint = 8 << 20
        usage.exit_abstime = 0
        return 0

    calls = _mock_darwin_libproc(
        monkeypatch, rusage_fn=live_rusage, pidinfo_fn=lambda *_: pytest.fail("unexpected pidinfo")
    )
    assert host._darwin_process_usage(321) == (4200, 8 << 20)
    assert calls == [("rusage", 321, host._RUSAGE_INFO_V0)]

    def missing_rusage(_pid, _flavor, _usage):
        ctypes.set_errno(errno.ESRCH)
        return -1

    calls = _mock_darwin_libproc(
        monkeypatch,
        rusage_fn=missing_rusage,
        pidinfo_fn=lambda *_: pytest.fail("unexpected pidinfo"),
    )
    assert host._darwin_process_usage(321) is None
    assert calls == [("rusage", 321, host._RUSAGE_INFO_V0)]

    def exited_rusage(_pid, _flavor, usage):
        usage.start_abstime = 4200
        usage.exit_abstime = 4300
        return 0

    def absent_pidinfo(_pid, _flavor, _arg, _buf, _size):
        ctypes.set_errno(errno.ESRCH)
        return 0

    calls = _mock_darwin_libproc(
        monkeypatch, rusage_fn=exited_rusage, pidinfo_fn=absent_pidinfo
    )
    assert host._darwin_process_usage(321) is None
    assert calls == [
        ("rusage", 321, host._RUSAGE_INFO_V0),
        ("pidinfo", 321, host._PROC_PIDT_SHORTBSDINFO, 0, 64),
    ]

    _mock_darwin_libproc(
        monkeypatch, rusage_fn=exited_rusage, pidinfo_fn=lambda _p, _f, _a, _b, size: size
    )
    with pytest.raises(OSError, match="confirm exit"):
        host._darwin_process_usage(321)


def test_darwin_eperm_only_treats_esrch_live_probe_as_dead(monkeypatch) -> None:
    def eperm_rusage(_pid, _flavor, _usage):
        ctypes.set_errno(errno.EPERM)
        return -1

    # EPERM followed by ESRCH from live-only SHORTBSDINFO proves the PID is dead or a zombie.
    def absent_pidinfo(_pid, _flavor, _arg, _buf, _size):
        ctypes.set_errno(errno.ESRCH)
        return 0

    calls = _mock_darwin_libproc(
        monkeypatch, rusage_fn=eperm_rusage, pidinfo_fn=absent_pidinfo
    )
    assert host._darwin_process_usage(555) is None
    assert calls == [
        ("rusage", 555, host._RUSAGE_INFO_V0),
        ("pidinfo", 555, host._PROC_PIDT_SHORTBSDINFO, 0, 64),
    ]

    # Live process returned by SHORTBSDINFO (such as cross-UID PID reuse) fails closed.
    calls = _mock_darwin_libproc(
        monkeypatch, rusage_fn=eperm_rusage, pidinfo_fn=lambda _p, _f, _a, _b, size: size
    )
    with pytest.raises(PermissionError) as live_exc:
        host._darwin_process_usage(555)
    assert live_exc.value.errno == errno.EPERM
    assert calls == [
        ("rusage", 555, host._RUSAGE_INFO_V0),
        ("pidinfo", 555, host._PROC_PIDT_SHORTBSDINFO, 0, 64),
    ]

    # EPERM on SHORTBSDINFO (such as sandbox or MACF denial) never proves death.
    def eperm_pidinfo(_pid, _flavor, _arg, _buf, _size):
        ctypes.set_errno(errno.EPERM)
        return 0

    _mock_darwin_libproc(monkeypatch, rusage_fn=eperm_rusage, pidinfo_fn=eperm_pidinfo)
    with pytest.raises(PermissionError) as denied_exc:
        host._darwin_process_usage(555)
    assert denied_exc.value.errno == errno.EPERM

    # Other errors from proc_pid_rusage fail closed without probing SHORTBSDINFO.
    def eacces_rusage(_pid, _flavor, _usage):
        ctypes.set_errno(errno.EACCES)
        return -1

    _mock_darwin_libproc(
        monkeypatch,
        rusage_fn=eacces_rusage,
        pidinfo_fn=lambda *_: pytest.fail("unexpected pidinfo"),
    )
    with pytest.raises(PermissionError) as access_exc:
        host._darwin_process_usage(555)
    assert access_exc.value.errno == errno.EACCES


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
