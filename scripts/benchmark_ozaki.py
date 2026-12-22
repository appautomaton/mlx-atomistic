"""Gate G10 for complete Ozaki products, with one isolated process per shape."""

import argparse
import hashlib
import json
import math
import platform
import resource
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from mlx_atomistic._ozaki import gemm
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, blas_provider

DEADLINE = 240
REPEATS = 5
SPEEDUP = 1.20
SEED = 771


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    m: int
    k: int
    n: int
    reuse_b: bool = False


CASES = (
    *(Case(f"square-{n}", "square", n, n, n) for n in (512, 1024, 2048, 4096)),
    Case("gram", "gram", 64, 8192, 64),
    Case("posthf-512", "posthf", 512, 2048, 256),
    Case("posthf-1024", "posthf", 1024, 4096, 512),
    Case("reuse-512", "reuse", 512, 512, 512, True),
    Case("reuse-1024", "reuse", 1024, 1024, 1024, True),
)
BY_NAME = {case.name: case for case in CASES}


def _measure(case: Case, backend: str, workspace: int) -> tuple[dict, list[bytes]]:
    """Time synchronous end-to-end products with identical seeded inputs per route."""
    if backend == "gpu":
        import mlx.core as mx

        mx.reset_peak_memory()
    rng = np.random.default_rng(SEED)
    samples, copies, peaks = [], [], []
    fingerprints = []
    b = None
    for run in range(REPEATS + 2):
        # Balanced dyadics make the workload reproducible and keep CRT admission fixed.
        a = rng.integers(-32768, 32768, (case.m, case.k), dtype=np.int16).astype(np.float64)
        a *= 2.0**-15
        if case.family == "gram":
            b = a.T
        elif b is None or not case.reuse_b:
            b = rng.integers(-32768, 32768, (case.k, case.n), dtype=np.int16).astype(np.float64)
            b *= 2.0**-15
        start = perf_counter()
        result, info = gemm(a, b, backend=backend, workspace=workspace, return_info=True)
        # gemm returns a materialized NumPy array after the last output tile.
        elapsed = perf_counter() - start
        if info.route != ("gpu" if backend == "gpu" else "blas"):
            raise RuntimeError(f"Unexpected execution route {info.route}")
        if run == 0:
            cold = elapsed
        elif run > 1:
            samples.append(elapsed)
            copies.append(info.copy_bytes)
            peaks.append(info.peak_bytes)
        # Check every output outside the timed interval without retaining seven matrices.
        fingerprints.append(hashlib.sha256(np.ascontiguousarray(result)).digest())
        del result
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "cold_s": cold,
        "median_s": statistics.median(samples),
        "range_s": [min(samples), max(samples)],
        "samples_s": samples,
        "peak_bytes": max(peaks),
        "copy_bytes": max(copies),
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "mlx_peak_bytes": mx.get_peak_memory() if backend == "gpu" else None,
        "tiles": info.tiles,
        "prefixes": info.prefixes,
        "route": info.route,
    }, fingerprints


def _worker(name: str, backend: str, workspace: int) -> dict:
    """Use one process for the baseline and candidate so the deadline covers both."""
    case = BY_NAME[name]
    cpu, baseline = _measure(case, "cpu", workspace)
    record = {"case": name, "cpu": cpu, "status": "ok", "qualifies": False}
    if backend == "gpu":
        import mlx.core as mx

        with mx.stream(mx.gpu):
            gpu, candidate = _measure(case, "gpu", workspace)
            device = mx.device_info(mx.gpu)["device_name"]
        # K <= 8192 and signed 16-bit inputs bound each exact integer sum below 2^44.
        accurate = baseline == candidate
        ratio = cpu["median_s"] / gpu["median_s"]
        record.update(
            gpu=gpu,
            device=device,
            speedup=ratio,
            accurate=accurate,
            qualifies=accurate and ratio >= SPEEDUP,
        )
        if not accurate:
            record["status"] = "accuracy_failure"
    return record


def run_case(case: Case, backend: str, workspace: int) -> dict:
    """Kill a single over-budget process, including setup, JIT and both routes."""
    code = (
        "from scripts.benchmark_ozaki import _worker\n"
        "import json,sys\n"
        "print(json.dumps(_worker(sys.argv[1],sys.argv[2],int(sys.argv[3])),allow_nan=False))"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code, case.name, backend, str(workspace)],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=DEADLINE,
            check=True,
        )
        return json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        return {"case": case.name, "status": "timeout", "qualifies": False}
    except subprocess.CalledProcessError as exc:
        return {
            "case": case.name,
            "status": "error",
            "qualifies": False,
            "error": exc.stderr[-1200:],
        }


def admission(records: list[dict]) -> list[list[str]]:
    """Report adjacent qualifying pairs without enabling automatic dispatch."""
    if any(r["status"] != "ok" or r.get("accurate") is False for r in records):
        return []
    winners = {
        r["case"]
        for r in records
        if r.get("accurate") and math.isfinite(r["speedup"]) and r["speedup"] >= SPEEDUP
    }
    return [
        [a.name, b.name]
        for a, b in zip(CASES, CASES[1:], strict=False)
        if a.family == b.family and a.name in winners and b.name in winners
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=BY_NAME, dest="cases")
    parser.add_argument(
        "--backend",
        choices=("cpu", "gpu"),
        default="cpu",
        help="GPU also measures the CPU baseline",
    )
    parser.add_argument("--workspace", type=int, default=MAX_WORKSPACE, help="Metal byte cap")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without measuring")
    args = parser.parse_args()
    if args.workspace <= 0:
        parser.error("workspace must be positive")
    names = args.cases or list(BY_NAME)
    if len(set(names)) != len(names):
        parser.error("each case may be selected only once")
    selected = [BY_NAME[name] for name in names]
    records = [] if args.dry_run else [run_case(c, args.backend, args.workspace) for c in selected]
    report = {
        "gate": "G10",
        "dry_run": args.dry_run,
        "backend": args.backend,
        "evidence": "project-derived" if args.dry_run else "current-verified",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "mlx": version("mlx"),
        "numpy": np.__version__,
        "blas": blas_provider(),
        "seed": SEED,
        "warmups": 1,
        "timed_calls": REPEATS,
        "timeout_s_per_shape": DEADLINE,
        "workspace": args.workspace,
        "speedup_threshold": SPEEDUP,
        "cases": [asdict(c) for c in selected],
        "measurements": records,
        "adjacent_qualifiers": admission(records),
        "auto_enabled": False,
        "accounting": (
            "peak_bytes bounds live Metal payload. copy_bytes counts explicit host uploads "
            "and result writes per call. RSS is the process high-water mark. "
            "Reused B keeps the host operand fixed and includes all repacking."
        ),
    }
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(any(r["status"] != "ok" for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
