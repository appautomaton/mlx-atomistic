"""Time QC backends offline and check the actual automatic routes."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from mlx_atomistic._ozaki.policy import blas_provider
from mlx_atomistic.qc import (
    RHFConfig,
    RIIntegrals,
    RIMP2Config,
    RIUMP2Config,
    UHFConfig,
    run_rhf,
    run_rimp2,
    run_riump2,
    run_uhf,
)
from mlx_atomistic.qc._backend import ensure_ozaki_available, qc_gemm

if __package__:
    from .benchmark_ozaki import _power_mode
else:
    from benchmark_ozaki import _power_mode

# Exchange Gram products have shape (m, k) @ (k, m).
_EXCHANGE = (
    (326, 33_592),
    (512, 2048),
    (768, 3072),
    (768, 15_360),
    (1024, 1024),
    (1024, 4096),
    (1536, 3072),
    (2048, 2048),
    (2048, 4096),
    (2560, 2048),
    (3072, 1024),
    (3072, 2048),
    (3584, 1216),
    (4096, 512),
)
# Atomic orbitals, occupied orbitals and auxiliary functions for one SCF step.
_SCF = ((1024, 128, 32), (1536, 192, 16))
# Occupied, virtual, auxiliary and frozen counts before the spin split.
_CORRELATION = (
    (8, 64, 256, 0),
    (16, 64, 512, 0),
    (13, 128, 512, 0),
    (16, 128, 512, 0),
    (32, 128, 512, 0),
    (32, 128, 1024, 0),
    (48, 128, 1024, 0),
    (64, 128, 1024, 0),
    (32, 256, 1024, 0),
    (80, 128, 1536, 0),
    (68, 258, 1080, 19),
)
_CASES = {
    "exchange": _EXCHANGE,
    "rhf": _SCF,
    "uhf": _SCF,
    "mp2": _CORRELATION,
    "ump2": _CORRELATION,
}


def _make_case(method, shape):
    rng = np.random.default_rng(771)
    if method == "exchange":
        a = rng.standard_normal(shape) * 0.001

        def exchange(backend):
            value, info = qc_gemm(
                a, a, op_b="T", backend=backend, allow_cpu_fallback_for_small=False
            )
            return value, (info,), backend

        return exchange

    scf = method in ("rhf", "uhf")
    if scf:
        n, occ, aux = shape
    else:
        occ, virt, aux, frozen = shape
        n = occ + virt
    factors = rng.standard_normal((aux, n, n)) * 0.001
    factors += factors.transpose(0, 2, 1)
    integrals = RIIntegrals(
        overlap=np.eye(n),
        kinetic=np.diag(np.linspace(-2, 2, n)),
        nuclear=np.zeros((n, n)),
        b_tensor=factors if scf else np.zeros((1, n, n)),
        nuclear_repulsion_energy=0.0,
        n_electrons=2 * occ,
        b_tensor_mp2=None if scf else factors,
    )
    if scf:

        def iteration(backend):
            if method == "rhf":
                result = run_rhf(integrals, config=RHFConfig(backend=backend, max_iterations=1))
            else:
                result = run_uhf(
                    integrals, spin=2, config=UHFConfig(backend=backend, max_iterations=1)
                )
            return result.total_energy, result.gemm_info, result.backend_used

        return iteration

    # Build the diagonal reference once, outside all correlation timings.
    if method == "mp2":
        reference = run_rhf(integrals, config=RHFConfig(backend="cpu"))
        solve, config = run_rimp2, RIMP2Config
    else:
        reference = run_uhf(integrals, spin=2, config=UHFConfig(backend="cpu"))
        solve, config = run_riump2, RIUMP2Config
    if not reference.converged:
        raise RuntimeError("Synthetic reference failed to converge")

    def correlation(backend):
        cfg = (
            config(n_frozen=frozen)
            if backend == "auto"
            else config(n_frozen=frozen, backend=backend, ozaki_min_dim=0, ozaki_min_ops=0)
        )
        result = solve(reference, integrals, config=cfg)
        energies = result.same_spin_energy, result.opposite_spin_energy
        return energies, result.gemm_info, result.backend_used

    return correlation


def _verify_route(method, request, resolved, infos):
    if resolved not in ("cpu", "ozaki") or (request != "auto" and request != resolved):
        raise RuntimeError(f"Unexpected QC route {request} -> {resolved}")
    expected = "gpu" if resolved == "ozaki" else "blas"
    if (resolved == "ozaki" and not infos) or any(i.route != expected for i in infos):
        raise RuntimeError(f"Unexpected contraction route for {request} -> {resolved}")
    if (
        method in ("mp2", "ump2")
        and request == "auto"
        and resolved == "ozaki"
        and any(i.reason != "prepacked Metal 4" for i in infos)
    ):
        raise RuntimeError("Automatic correlation dispatch missed the prepacked path")


def _measure(method, shape, repeats):
    run = _make_case(method, shape)
    timings = {"cpu": [], "ozaki": []}
    if method != "exchange":
        timings["auto"] = []
    orders = tuple(permutations(timings))
    chosen = None
    max_error = 0.0
    memory = 0
    for pair in range(repeats + 1):
        outputs = {}
        for backend in orders[(pair - 1) % len(orders)]:
            start = perf_counter()
            value, infos, resolved = run(backend)
            elapsed = perf_counter() - start
            _verify_route(method, backend, resolved, infos)
            if backend == "auto":
                if chosen is not None and chosen != resolved:
                    raise RuntimeError(f"Unstable dispatch for {method} {shape}")
                chosen = resolved
            if pair:
                timings[backend].append(elapsed)
            memory = max(memory, mx.get_active_memory() + mx.get_cache_memory())
            outputs[backend] = value
        baseline = outputs.pop("cpu")
        for candidate in outputs.values():
            diff = np.abs(np.subtract(baseline, candidate))
            if not np.isfinite(diff).all() or diff.max() > 1e-10:
                raise ArithmeticError(f"Numerical mismatch for {method} {shape}")
            max_error = max(max_error, float(diff.max()))
        del outputs, value, candidate, baseline, diff
    return {
        "method": method,
        "shape": shape,
        "seconds": timings,
        "speedup": median(timings["cpu"]) / median(timings["ozaki"]),
        "auto_backend": chosen,
        "auto_speedup": median(timings["cpu"]) / median(timings["auto"]) if chosen else None,
        "max_abs_difference": max_error,
        "sampled_active_plus_cache_bytes": memory,
        "peak_active_bytes": mx.get_peak_memory(),
    }


def _source_digest():
    root = Path(__file__).resolve().parents[1]
    source = root / "src" / "mlx_atomistic"
    digest = hashlib.sha256()
    for path in (
        Path(__file__).resolve(),
        *sorted(source.glob("qc/*.py")),
        *sorted(source.glob("_ozaki/*.py")),
    ):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--method", choices=tuple(_CASES))
    parser.add_argument(
        "--crossover", action="store_true", help="Only time shapes around the dispatch cutoffs."
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    ensure_ozaki_available()
    print(
        json.dumps(
            {
                "evidence": "current-verified",
                "device": mx.device_info(mx.gpu)["device_name"],
                "power_mode": _power_mode(),
                "blas": blas_provider(),
                "source_sha256": _source_digest(),
                "mlx": version("mlx"),
                "numpy": np.__version__,
                "platform": platform.platform(),
            }
        ),
        flush=True,
    )
    previous = mx.set_cache_limit(256 << 20)
    try:
        for method, shapes in _CASES.items():
            if args.method and args.method != method:
                continue
            for shape in shapes:
                if args.crossover and (
                    (method == "exchange" and shape[0] > 1536)
                    or (method in ("mp2", "ump2") and (shape[0] > 32 or shape[1] > 128))
                ):
                    continue
                mx.clear_cache()
                mx.reset_peak_memory()
                print(json.dumps(_measure(method, shape, args.repeats)), flush=True)
    finally:
        mx.set_cache_limit(previous)


if __name__ == "__main__":
    main()
