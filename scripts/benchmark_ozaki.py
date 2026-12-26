"""Gate G10 for complete Ozaki products, with isolated route timings per shape."""

import argparse
import hashlib
import json
import math
import platform
import random
import resource
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._ozaki import gemm
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, PREFIXES, SLAB_K, blas_provider
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage

DEADLINE = 240
REPEATS = 5
SPEEDUP = 1.20
SEED = 771
_CACHE_LIMIT_BYTES = 256 << 20
_NORMAL_POWER_MODES = frozenset({"normal", "0", "powermode 0", "lowpowermode 0"})


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    m: int
    k: int
    n: int
    reuse_b: bool = False
    distribution: str = "dyadic16"
    low: int = -62


CASES = (
    *(Case(f"square-{n}", "square", n, n, n) for n in (512, 1024, 2048, 4096)),
    Case("gram", "gram", 64, 8192, 64),
    Case("posthf-512", "posthf", 512, 2048, 256),
    Case("posthf-1024", "posthf", 1024, 4096, 512),
    Case("reuse-512", "reuse", 512, 512, 512, True),
    Case("reuse-1024", "reuse", 1024, 1024, 1024, True),
    Case("wide-1024", "wide", 1024, 1024, 1024, distribution="binary64"),
    Case("wide-2048", "wide", 2048, 2048, 2048, distribution="binary64"),
    *(
        Case(f"spread-{n}", "spread", n, n, n, distribution="binary64", low=-74)
        for n in (1024, 2048)
    ),
    Case("split-k", "split-k", 16, SLAB_K + 1, 16),
    *(Case(f"split-k-{n}", "split-k", n, SLAB_K + 1, n) for n in (128, 256)),
    *(
        Case(f"complex-{n}", "complex", n, n, n, distribution="complex16")
        for n in (512, 1024, 2048)
    ),
)
BY_NAME = {case.name: case for case in CASES}


def _matrix(
    rng: np.random.Generator, shape: tuple[int, int], distribution: str, low: int = -62
) -> np.ndarray:
    if distribution == "binary64":
        # Odd 53-bit mantissas across several exponents force the general packing path.
        significands = rng.integers(1 << 52, 1 << 53, shape) | 1
        significands *= rng.choice([-1, 1], size=shape)
        return np.ldexp(significands.astype(np.float64), rng.integers(low, -51, shape))
    values = rng.integers(-32768, 32768, shape, dtype=np.int16).astype(np.float64)
    if distribution == "complex16":
        values = values + 1j * rng.integers(-32768, 32768, shape, dtype=np.int16)
    return values * 2.0**-15


def _sample(a: np.ndarray, b: np.ndarray, result: np.ndarray):
    """Retain only the sampled dots from each call for validation after timing."""
    indices = random.Random(SEED).sample(range(result.size), min(64, result.size))
    i, j = np.unravel_index(indices, result.shape)
    return a[i], b.T[j], result[i, j], bool(np.isfinite(result).all())


def _integers(row):
    ratios = [x.as_integer_ratio() for x in row.tolist()]
    denominator = max(d for _, d in ratios)
    return [n * (denominator // d) for n, d in ratios], denominator


def _wide_matches(sample, *, exact: bool) -> bool:
    """Require once-rounded GPU dots and a forward error bound for CPU BLAS."""
    rows, cols, values, finite = sample
    if not finite:
        return False
    for row, col, value in zip(rows, cols, values, strict=True):
        x, dx = _integers(row)
        y, dy = _integers(col)
        dot = math.sumprod(x, y)
        if exact:
            if value.tobytes() != np.float64(Fraction(dot, dx * dy)).tobytes():
                return False
        else:
            # Use gamma_k times the sum of absolute products, including near cancellation.
            k = len(x)
            error = abs(Fraction(value) * (dx * dy) - dot)
            if error * (2**53 - k) > k * math.sumprod(map(abs, x), map(abs, y)):
                return False
    return True


def _power_mode() -> str | None:
    """Read the current macOS mode for provenance only."""
    if sys.platform != "darwin":
        return None
    try:
        text = subprocess.check_output(
            ["pmset", "-g", "live"], text=True, timeout=2, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] in ("powermode", "lowpowermode"):
            return " ".join(fields)
    return None


def _is_normal_power_mode(mode: str | None) -> bool:
    """Return whether a recorded macOS power mode indicates normal power."""
    if not isinstance(mode, str):
        return False
    return mode.strip().lower() in _NORMAL_POWER_MODES


def _evidence_label(backend: str, records: list[dict]) -> str:
    """Return current-verified only for accurate normal-power GPU runs."""
    if backend != "gpu" or not records:
        return "project-derived"
    if not all(
        record.get("status") == "ok"
        and record.get("accurate") is True
        and _is_normal_power_mode(record.get("cpu", {}).get("power_mode"))
        and _is_normal_power_mode(record.get("gpu", {}).get("power_mode"))
        for record in records
    ):
        return "project-derived"
    return "current-verified"


def _measure(case: Case, backend: str, workspace: int) -> dict:
    """Time synchronous end-to-end products with identical seeded inputs per route."""
    # A route has its own PID. Include operand generation and comparison
    # before the timer starts, and bound Metal scratch by the actual shape.
    m, n, k = case.m, case.n, case.k
    complex_input = case.distribution == "complex16"
    gram = case.family == "gram"
    payload = (16 if complex_input else 8) * (m * k + (0 if gram else n * k) + m * n)
    scratch = 0
    if backend == "gpu":
        inputs = input_usage(m, n, k, complex_input, shared=gram)
        tile = tile_usage(m, n, k, (max(PREFIXES),) * (4 if complex_input else 1))
        scratch = min(workspace, inputs.peak_bytes + tile.peak_bytes)
    _admission.admit(additional_bytes=max(3 * payload, payload + scratch))
    mx = None
    metal_active = False
    prev_cache_limit = None
    if backend == "gpu":
        import mlx.core as mx

        metal_active = bool(mx.metal.is_available())
        if metal_active:
            prev_cache_limit = mx.set_cache_limit(min(workspace, _CACHE_LIMIT_BYTES))
            mx.clear_cache()
            mx.reset_peak_memory()
    try:
        rng = np.random.default_rng(SEED)
        samples, copies, peaks = [], [], []
        fingerprints = []
        dots = []
        relative_error = None
        max_active_plus_cache = None
        b = None
        for run in range(REPEATS + 2):
            a = _matrix(rng, (case.m, case.k), case.distribution, case.low)
            if case.family == "gram":
                b = a.T
            elif b is None or not case.reuse_b:
                b = _matrix(rng, (case.k, case.n), case.distribution, case.low)
            start = perf_counter()
            result, info = gemm(a, b, backend=backend, workspace=workspace, return_info=True)
            # gemm returns a materialized NumPy array after the last output tile.
            elapsed = perf_counter() - start
            if metal_active and mx is not None:
                active_plus_cache = int(mx.get_active_memory() + mx.get_cache_memory())
                max_active_plus_cache = (
                    active_plus_cache
                    if max_active_plus_cache is None
                    else max(max_active_plus_cache, active_plus_cache)
                )
            if info.route != ("gpu" if backend == "gpu" else "blas"):
                raise RuntimeError(f"Unexpected execution route {info.route}")
            if run == 0:
                cold = elapsed
            elif run > 1:
                samples.append(elapsed)
                copies.append(info.copy_bytes)
                peaks.append(info.peak_bytes)
            if case.distribution == "binary64":
                dots.append(_sample(a, b, result))
            else:
                # Both routes hash every exact dyadic product before discarding it.
                fingerprints.append(hashlib.sha256(np.ascontiguousarray(result)).hexdigest())
            if run != REPEATS + 1:
                del result
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if dots:
            wide_ok = all(_wide_matches(sample, exact=backend == "gpu") for sample in dots)
            reference = a @ b
            error = float(np.linalg.norm(result - reference) / np.linalg.norm(reference))
            relative_error = error if math.isfinite(error) else None
            wide_ok &= relative_error is not None and relative_error <= 5e-15
        return {
            "cold_s": cold,
            "median_s": statistics.median(samples),
            "range_s": [min(samples), max(samples)],
            "samples_s": samples,
            "peak_bytes": max(peaks),
            "copy_bytes": max(copies),
            "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
            "mlx_peak_bytes": mx.get_peak_memory() if metal_active and mx is not None else None,
            "mlx_active_plus_cache_bytes": max_active_plus_cache if metal_active else None,
            "tiles": info.tiles,
            "prefixes": info.prefixes,
            "route": info.route,
            "slabs": info.slabs,
            "relative_frobenius_error": relative_error,
            "validation": wide_ok if case.distribution == "binary64" else fingerprints,
        }
    finally:
        if mx is not None and prev_cache_limit is not None:
            mx.set_cache_limit(prev_cache_limit)


def _worker(name: str, backend: str, workspace: int) -> dict:
    """Use a fresh process per route so peak RSS belongs to that route."""
    case = BY_NAME[name]
    mode = _power_mode()
    if backend == "gpu":
        import mlx.core as mx

        with mx.stream(mx.gpu):
            result = _measure(case, backend, workspace)
            result["device"] = mx.device_info(mx.gpu)["device_name"]
    else:
        result = _measure(case, backend, workspace)
    result["power_mode"] = mode
    return result


def run_case(case: Case, backend: str, workspace: int, *, order_seed: int = SEED) -> dict:
    """Share one wall deadline across both processes, including setup and JIT."""
    code = (
        "from scripts.benchmark_ozaki import _worker\n"
        "import json,sys\n"
        "print(json.dumps(_worker(sys.argv[1],sys.argv[2],int(sys.argv[3])),allow_nan=False))"
    )
    order = ["cpu"] if backend == "cpu" else ["cpu", "gpu"]
    random.Random(f"{order_seed}-{case.name}").shuffle(order)
    record = {"case": case.name, "order": order, "status": "ok", "qualifies": False}
    deadline = perf_counter() + DEADLINE
    checks = {}
    try:
        for route in order:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(route, DEADLINE)
            proc = subprocess.run(
                [sys.executable, "-c", code, case.name, route, str(workspace)],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=remaining,
                check=True,
            )
            result = json.loads(proc.stdout)
            if not isinstance(result, dict) or result.get("route") != (
                "blas" if route == "cpu" else "gpu"
            ):
                raise ValueError("Unexpected benchmark worker output")
            elapsed = result["median_s"]
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Invalid benchmark timing")
            checks[route] = result.pop("validation")
            record[route] = result
        if case.distribution == "binary64" and checks["cpu"] is not True:
            record.update(status="accuracy_failure", accurate=False)
        if backend == "gpu":
            if case.distribution == "binary64":
                accurate = checks["cpu"] is True and checks["gpu"] is True
            else:
                accurate = len(checks["cpu"]) == REPEATS + 2 and checks["cpu"] == checks["gpu"]
            ratio = record["cpu"]["median_s"] / record["gpu"]["median_s"]
            if not math.isfinite(ratio):
                raise ValueError("Invalid benchmark speedup")
            record.update(
                device=record["gpu"].get("device"),
                speedup=ratio,
                accurate=accurate,
                qualifies=accurate and ratio >= SPEEDUP,
            )
            if not accurate:
                record["status"] = "accuracy_failure"
    except subprocess.TimeoutExpired:
        record["status"] = "timeout"
    except subprocess.CalledProcessError as exc:
        record.update(status="error", error=(exc.stderr or str(exc))[-1200:])
    except (ValueError, KeyError, TypeError, OSError) as exc:
        record.update(status="error", error=str(exc)[-1200:])
    return record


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=BY_NAME, dest="cases")
    parser.add_argument(
        "--backend",
        choices=("cpu", "gpu"),
        default="cpu",
        help="GPU also measures the CPU baseline",
    )
    parser.add_argument("--order-seed", type=int, default=SEED, help="Shuffle route order by case")
    parser.add_argument("--workspace", type=int, default=MAX_WORKSPACE, help="Metal byte cap")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without measuring")
    args = parser.parse_args(argv)
    if args.workspace <= 0:
        parser.error("workspace must be positive")
    names = args.cases or list(BY_NAME)
    if len(set(names)) != len(names):
        parser.error("each case may be selected only once")
    selected = [BY_NAME[name] for name in names]
    records = (
        []
        if args.dry_run
        else [
            run_case(c, args.backend, args.workspace, order_seed=args.order_seed) for c in selected
        ]
    )
    report = {
        "gate": "G10",
        "dry_run": args.dry_run,
        "backend": args.backend,
        "evidence": _evidence_label(args.backend, records),
        "order_seed": args.order_seed,
        "validation": {
            "binary64": (
                "64 dots per call, exact on GPU and gamma_k on CPU, "
                "final relative Frobenius error <= 5e-15"
            ),
            "dyadic16": "all CPU and GPU output hashes",
            "complex16": "all CPU and GPU output hashes",
        },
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
            "peak_bytes bounds live Metal payload. copy_bytes estimates explicit copies and "
            "scan metadata reads per call, excluding shared input and result buffers. "
            "RSS is the isolated route process high-water mark. "
            "Reused B keeps the host operand fixed and includes all repacking."
        ),
    }
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(any(r["status"] != "ok" for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
