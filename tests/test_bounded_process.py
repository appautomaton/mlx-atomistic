"""Tests for bounded process-tree admission and memory tracing."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

# The bounded-process tracer reads macOS process memory through libproc, which
# it dlopens at import time. That is macOS-only by design, so this module skips
# on other platforms (the Linux CI runner) rather than failing collection.
if sys.platform != "darwin":
    pytest.skip(
        "bounded-process memory tracing uses the macOS libproc API",
        allow_module_level=True,
    )

_SCRIPT = Path(__file__).parents[1] / "scripts" / "run_bounded_process.py"
_SPEC = importlib.util.spec_from_file_location("run_bounded_process", _SCRIPT)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("could not load bounded-process script")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
_memory_trace_summary = _MODULE._memory_trace_summary


def _samples(values: list[int]) -> list[dict[str, float | int]]:
    return [
        {"elapsed_seconds": float(index), "physical_bytes": value, "process_count": 1}
        for index, value in enumerate(values)
    ]


def test_memory_trace_summary_accepts_a_stable_late_plateau() -> None:
    summary = _memory_trace_summary(
        _samples([1, 2, 3, 4, 1_000_000_000, 1_050_000_000, 1_060_000_000, 1_070_000_000])
    )

    assert summary["plateau_evaluated"] is True
    assert summary["plateau_passed"] is True
    assert summary["peak_physical_bytes"] == 1_070_000_000


def test_memory_trace_summary_rejects_large_late_growth() -> None:
    summary = _memory_trace_summary(
        _samples([1, 2, 3, 4, 1_000_000_000, 1_100_000_000, 2_000_000_000, 2_100_000_000])
    )

    assert summary["plateau_evaluated"] is True
    assert summary["plateau_passed"] is False


def _bounded_python(
    code: str, max_bytes: int, *arguments: str, limits: tuple[str, ...] = ()
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-B",
            str(_SCRIPT),
            "--max-bytes",
            str(max_bytes),
            "--poll-seconds",
            "0.05",
            *limits,
            "--",
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            code,
            *arguments,
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def test_bounded_child_keeps_its_admission_and_status_across_exec() -> None:
    planned_bytes = 192 << 20
    package = _SCRIPT.parents[1] / "src" / "mlx_atomistic"
    code = """
import os
import sys
sys.path.insert(0, sys.argv[1])
from _admission import _NAME, admit, process_usage
from _admission_store import transact
pid = os.getpid()
grant = int(sys.argv[2])
assert os.getsid(0) == pid
before = transact(_NAME, lambda rows: rows[pid])
assert before == (process_usage(pid)[0], grant)
assert admit() == grant
assert transact(_NAME, lambda rows: rows[pid]) == before
print("payload ran")
raise SystemExit(23)
"""
    ceiling = 2 * planned_bytes
    result = _bounded_python(
        code, ceiling, str(package), str(planned_bytes),
        limits=("--planned-bytes", str(planned_bytes)),
    )
    assert result.returncode == 23, result.stderr
    assert result.stdout.strip() == "payload ran"
    report = json.loads(result.stderr.splitlines()[-1])
    assert report["bounded_process_returncode"] == 23
    assert report["bounded_process_exceeded"] is False
    assert report["bounded_process_limit_bytes"] == ceiling
    assert report["bounded_process_planned_bytes"] == planned_bytes


def test_bounded_child_denial_stops_the_payload_before_exec() -> None:
    result = _bounded_python("print('payload ran')", 1 << 60)
    assert result.returncode == 1, result.stderr
    assert result.stdout == ""
    assert "compute admission denied" in result.stderr
    report = json.loads(result.stderr.splitlines()[-1])
    assert report["bounded_process_returncode"] == 1
    assert report["bounded_process_exceeded"] is False


def test_bounded_child_still_times_out_after_exec() -> None:
    result = _bounded_python(
        "import time\nprint('payload ran', flush=True)\ntime.sleep(3)",
        192 << 20,
        limits=("--timeout-seconds", "0.5"),
    )
    assert result.returncode == 124, result.stderr
    assert result.stdout.strip() == "payload ran"
    report = json.loads(result.stderr.splitlines()[-1])
    assert report["bounded_process_timed_out"] is True
    assert report["bounded_process_exceeded"] is False


def test_admitted_exec_bootstrap_does_not_import_the_runtime() -> None:
    code = """
import runpy
import sys
def deny_runtime_import(event, args):
    if event == "import" and args[0].split(".")[0] in {"mlx", "mlx_atomistic"}:
        raise AssertionError(args[0])
sys.addaudithook(deny_runtime_import)
script = sys.argv[1]
sys.argv = [script, sys.argv[2], str(192 << 20), "/usr/bin/true"]
runpy.run_path(script, run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", code, str(_SCRIPT), _MODULE._ADMITTED_EXEC],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
