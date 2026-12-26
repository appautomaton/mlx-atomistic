"""Admit one command and enforce its physical-memory ceiling across the process tree."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import runpy
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

_ADMITTED_EXEC = "--_admitted-exec"


class _RUsageInfoV0(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
    ]


_LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
_LIBPROC.proc_listchildpids.argtypes = (
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
)
_LIBPROC.proc_listchildpids.restype = ctypes.c_int
_LIBPROC.proc_pid_rusage.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(_RUsageInfoV0),
)
_LIBPROC.proc_pid_rusage.restype = ctypes.c_int


def _child_pids(parent: int) -> tuple[int, ...]:
    count = _LIBPROC.proc_listchildpids(parent, None, 0)
    if count <= 0:
        return ()
    buffer = (ctypes.c_int * count)()
    returned = _LIBPROC.proc_listchildpids(
        parent,
        buffer,
        ctypes.sizeof(buffer),
    )
    if returned < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return tuple(int(buffer[index]) for index in range(min(returned, count)))


def _descendants(root: int) -> set[int]:
    selected: set[int] = set()
    pending = [root]
    while pending:
        pid = pending.pop()
        if pid in selected:
            continue
        selected.add(pid)
        pending.extend(_child_pids(pid))
    return selected


def _physical_footprint(pid: int) -> int:
    usage = _RUsageInfoV0()
    if _LIBPROC.proc_pid_rusage(pid, 0, ctypes.byref(usage)) != 0:
        error = ctypes.get_errno()
        if error in {3, 22}:
            return 0
        raise OSError(error, os.strerror(error))
    return int(usage.ri_phys_footprint)


def _process_tree_physical_bytes(root: int) -> tuple[int, set[int]]:
    pids = _descendants(root)
    return sum(_physical_footprint(pid) for pid in pids), pids


def _signal_processes(pids: set[int], signum: signal.Signals) -> None:
    for pid in sorted(pids, reverse=True):
        try:
            os.kill(pid, signum)
        except (PermissionError, ProcessLookupError):
            continue


def _alive_processes(pids: set[int]) -> set[int]:
    alive: set[int] = set()
    for pid in pids:
        try:
            os.kill(pid, 0)
        except (PermissionError, ProcessLookupError):
            continue
        alive.add(pid)
    return alive


def _terminate_processes(pids: set[int]) -> None:
    pids = _alive_processes(pids)
    if not pids:
        return
    _signal_processes(pids, signal.SIGSTOP)
    _signal_processes(pids, signal.SIGTERM)
    _signal_processes(pids, signal.SIGCONT)
    time.sleep(0.1)
    _signal_processes(_alive_processes(pids), signal.SIGKILL)


def _percentile90(values: Sequence[int]) -> int:
    if not values:
        raise ValueError("memory percentile requires at least one sample")
    ordered = sorted(values)
    return ordered[max(0, (9 * len(ordered) + 9) // 10 - 1)]


def _memory_trace_summary(samples: Sequence[dict[str, float | int]]) -> dict[str, object]:
    """Summarize late-run physical-memory growth without hiding raw samples."""

    peak = max((int(sample["physical_bytes"]) for sample in samples), default=0)
    if len(samples) < 8:
        return {
            "peak_physical_bytes": peak,
            "plateau_evaluated": False,
            "plateau_passed": None,
        }
    midpoint = len(samples) // 2
    third_quarter = samples[midpoint : midpoint + (len(samples) - midpoint) // 2]
    fourth_quarter = samples[midpoint + (len(samples) - midpoint) // 2 :]
    preceding = _percentile90(
        [int(sample["physical_bytes"]) for sample in third_quarter]
    )
    final = _percentile90(
        [int(sample["physical_bytes"]) for sample in fourth_quarter]
    )
    allowance = max(512 * 1024 * 1024, int(0.15 * preceding))
    return {
        "peak_physical_bytes": peak,
        "plateau_evaluated": True,
        "preceding_quarter_p90_bytes": preceding,
        "final_quarter_p90_bytes": final,
        "late_growth_allowance_bytes": allowance,
        "plateau_passed": final - preceding <= allowance,
    }


def _admit_and_exec(command: Sequence[str], planned_bytes: int) -> int:
    """Reserve the opaque command's peak in the PID that will execute it."""
    package = Path(__file__).resolve().parents[1] / "src" / "mlx_atomistic"
    sys.path.insert(0, str(package))
    try:
        admit = runpy.run_path(str(package / "_admission.py"))["admit"]
        admit(planned_bytes)
    except (MemoryError, RuntimeError, OSError) as exc:
        print(f"error: cannot admit bounded command: {exc}", file=sys.stderr)
        return 1
    finally:
        sys.path.pop(0)

    # Match Popen's signal defaults after the intermediate Python startup.
    for name in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):
        signum = getattr(signal, name, None)
        if signum is not None:
            signal.signal(signum, signal.SIG_DFL)
    try:
        os.execvp(command[0], command)
    except OSError as exc:
        print(f"error: cannot execute bounded command: {exc}", file=sys.stderr)
        return 1


def run_bounded(
    command: Sequence[str],
    *,
    max_bytes: int,
    poll_seconds: float,
    planned_bytes: int | None = None,
    timeout_seconds: float | None = None,
    trace_out: str | Path | None = None,
) -> int:
    """Admit and run ``command``, terminating its process tree above ``max_bytes``."""

    if not command:
        raise ValueError("bounded process command must not be empty")
    if max_bytes <= 0:
        raise ValueError("bounded process max_bytes must be positive")
    # Opaque programs have no allocation hooks. Use their explicit ceiling
    # as a conservative fallback only when no separate forecast is supplied.
    forecast = max_bytes if planned_bytes is None else planned_bytes
    if type(forecast) is not int or not 0 < forecast <= max_bytes:
        raise ValueError("planned_bytes must be positive and no greater than max_bytes")
    if not 0.05 <= poll_seconds <= 5.0:
        raise ValueError("bounded process poll_seconds must lie in [0.05, 5]")
    if timeout_seconds is not None and timeout_seconds <= 0.0:
        raise ValueError("bounded process timeout_seconds must be positive")
    process = subprocess.Popen(
        (
            sys.executable,
            "-I",
            "-S",
            "-B",
            str(Path(__file__).resolve()),
            _ADMITTED_EXEC,
            str(forecast),
            *command,
        ),
        start_new_session=True,
    )
    started = time.monotonic()
    peak_bytes = 0
    exceeded = False
    timed_out = False
    samples: list[dict[str, float | int]] = []
    observed_pids: set[int] = {process.pid}
    tracked_pids: set[int] = {process.pid}
    try:
        while process.poll() is None:
            physical_bytes, observed_pids = _process_tree_physical_bytes(process.pid)
            tracked_pids.update(observed_pids)
            peak_bytes = max(peak_bytes, physical_bytes)
            elapsed = time.monotonic() - started
            samples.append(
                {
                    "elapsed_seconds": elapsed,
                    "physical_bytes": physical_bytes,
                    "process_count": len(observed_pids),
                }
            )
            if physical_bytes > max_bytes:
                exceeded = True
                _terminate_processes(tracked_pids)
                break
            if timeout_seconds is not None and elapsed > timeout_seconds:
                timed_out = True
                _terminate_processes(tracked_pids)
                break
            time.sleep(poll_seconds)
    except BaseException:
        if process.poll() is None:
            try:
                _, observed_pids = _process_tree_physical_bytes(process.pid)
            except (OSError, subprocess.SubprocessError, ValueError):
                observed_pids = {process.pid}
            tracked_pids.update(observed_pids)
            _terminate_processes(tracked_pids)
        raise
    returncode = process.wait()
    orphans = _alive_processes(tracked_pids - {process.pid})
    _terminate_processes(orphans)
    trace_summary = _memory_trace_summary(samples)
    report = {
        "bounded_process_exceeded": exceeded,
        "bounded_process_limit_bytes": max_bytes,
        "bounded_process_planned_bytes": forecast,
        "bounded_process_orphans_terminated": len(orphans),
        "bounded_process_peak_physical_bytes": peak_bytes,
        "bounded_process_returncode": returncode,
        "bounded_process_timed_out": timed_out,
        "bounded_process_timeout_seconds": timeout_seconds,
        "memory_trace_summary": trace_summary,
    }
    if trace_out is not None:
        destination = Path(trace_out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
        temporary.write_text(
            json.dumps({**report, "samples": samples}, indent=2, sort_keys=True) + "\n"
        )
        temporary.replace(destination)
    print(
        json.dumps(report, sort_keys=True),
        file=sys.stderr,
        flush=True,
    )
    return 137 if exceeded else 124 if timed_out else returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-bytes", type=int, required=True)
    parser.add_argument(
        "--planned-bytes", type=int, help="Estimated peak, defaulting to --max-bytes"
    )
    parser.add_argument("--poll-seconds", type=float, default=0.25)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--trace-out", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    command = arguments.command
    if command[:1] == ["--"]:
        command = command[1:]
    return run_bounded(
        command,
        max_bytes=arguments.max_bytes,
        planned_bytes=arguments.planned_bytes,
        poll_seconds=arguments.poll_seconds,
        timeout_seconds=arguments.timeout_seconds,
        trace_out=arguments.trace_out,
    )


if __name__ == "__main__":
    if sys.argv[1:2] == [_ADMITTED_EXEC]:
        raise SystemExit(_admit_and_exec(sys.argv[3:], int(sys.argv[2])))
    raise SystemExit(main())
