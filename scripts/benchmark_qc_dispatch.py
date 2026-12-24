"""Time QC backends or run targeted Step 3a structural dispatch checks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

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
    run_uhf,
)
from mlx_atomistic.qc._backend import ensure_ozaki_available, qc_gemm
from mlx_atomistic.qc._dispatch import (
    plan_auto_correlation,
    plan_exchange,
    resident_factor_bytes,
)
from mlx_atomistic.qc.mp2 import _run_rimp2_impl
from mlx_atomistic.qc.ump2 import _run_riump2_impl


def _load_power_mode():
    if __package__:
        from .benchmark_ozaki import _power_mode

        return _power_mode
    sibling = Path(__file__).resolve().with_name("benchmark_ozaki.py")
    if sibling.is_file():
        try:
            spec = importlib.util.spec_from_file_location("_benchmark_ozaki_helper", sibling)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                fn = getattr(mod, "_power_mode", None)
                if callable(fn):
                    return fn
        except Exception:
            pass
    return lambda: "unknown"


_power_mode = _load_power_mode()


@dataclass(frozen=True)
class _BenchCase:
    name: str
    shape: tuple[int, ...]
    initial_density: bool = False
    dev_only: bool = False


def _exchange_cases() -> tuple[_BenchCase, ...]:
    formal_shapes = (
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
    return (
        _BenchCase("dev_small", (128, 256), dev_only=True),
        *tuple(_BenchCase(f"{m}x{k}", (m, k)) for m, k in formal_shapes),
    )


def _scf_cases() -> tuple[_BenchCase, ...]:
    return (
        _BenchCase("dev_small", (32, 8, 16), dev_only=True),
        _BenchCase("dev_init_density", (32, 8, 16), initial_density=True, dev_only=True),
        _BenchCase("1024_128_32", (1024, 128, 32)),
        _BenchCase("1536_192_16", (1536, 192, 16)),
        _BenchCase("occ256", (1024, 256, 16)),
        _BenchCase("occ256_init_density", (1024, 256, 16), initial_density=True),
    )


def _correlation_cases() -> tuple[_BenchCase, ...]:
    formal_shapes = (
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
    return (
        _BenchCase("dev_small", (8, 12, 32, 2), dev_only=True),
        _BenchCase("dev_tail_frozen", (11, 16, 32, 3), dev_only=True),
        *tuple(
            _BenchCase(f"{o}_{v}_{p}_f{f}", (o, v, p, f))
            for o, v, p, f in formal_shapes
        ),
        _BenchCase("tail_frozen", (39, 128, 512, 5)),
    )


_CASES: dict[str, tuple[_BenchCase, ...]] = {
    "exchange": _exchange_cases(),
    "rhf": _scf_cases(),
    "uhf": _scf_cases(),
    "mp2": _correlation_cases(),
    "ump2": _correlation_cases(),
}


def _fixture_digest(method: str, case: _BenchCase, seed: int = 771) -> str:
    payload = {
        "method": method,
        "name": case.name,
        "shape": list(case.shape),
        "initial_density": case.initial_density,
        "seed": seed,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _parse_case_arg(method: str, case_arg: str) -> _BenchCase:
    cases = _CASES[method]
    for item in cases:
        if item.name == case_arg:
            return item
    if case_arg.isdigit():
        idx = int(case_arg)
        if 0 <= idx < len(cases):
            return cases[idx]
    cleaned = case_arg.replace("x", ",").replace("X", ",")
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        if all(p.isdigit() for p in parts):
            shape = tuple(int(p) for p in parts)
            expected_ndim = 2 if method == "exchange" else (3 if method in ("rhf", "uhf") else 4)
            if len(shape) == expected_ndim:
                return _BenchCase(name=f"custom_{'x'.join(parts)}", shape=shape)
    available = ", ".join(item.name for item in cases)
    raise ValueError(f"Unknown case {case_arg!r} for {method}. Available: {available}")


def _resolve_cases(method: str, *, mode: str, case_arg: str | None, crossover: bool):
    if case_arg is not None:
        return (_parse_case_arg(method, case_arg),)
    cases = _CASES[method]
    if mode == "dev":
        # Never run an implicit sweep in dev mode.
        return (next(item for item in cases if item.name == "dev_small"),)
    selected = tuple(item for item in cases if not item.dev_only)
    if crossover:
        selected = tuple(
            item
            for item in selected
            if not (
                (method == "exchange" and item.shape[0] > 1536)
                or (method in ("mp2", "ump2") and (item.shape[0] > 32 or item.shape[1] > 128))
            )
        )
    return selected


def _make_initial_density(method: str, n_ao: int, n_occ: int):
    if method == "rhf":
        c0 = np.eye(n_ao, n_occ, dtype=np.float64)
        return 2.0 * (c0 @ c0.T)
    n_alpha = n_occ + 1
    n_beta = n_occ - 1
    ca = np.eye(n_ao, n_alpha, dtype=np.float64)
    cb = np.eye(n_ao, n_beta, dtype=np.float64)
    return (ca @ ca.T, cb @ cb.T)


def _stage_telemetry(resolved: str, infos: tuple[Any, ...]) -> dict[str, Any]:
    stages = [
        {
            "route": info.route,
            "reason": info.reason,
            "tiles": int(info.tiles),
            "slabs": int(info.slabs),
            "copy_bytes": int(info.copy_bytes),
            "peak_bytes": int(info.peak_bytes),
            "prefixes": list(info.prefixes),
        }
        for info in infos
    ]
    return {
        "resolved_backend": resolved,
        "gemm_count": len(infos),
        "routes": sorted({info.route for info in infos}),
        "reasons": sorted({info.reason for info in infos}),
        "total_tiles": sum(int(info.tiles) for info in infos),
        "total_slabs": sum(int(info.slabs) for info in infos),
        "total_copy_bytes": sum(int(info.copy_bytes) for info in infos),
        "max_peak_bytes": max((int(info.peak_bytes) for info in infos), default=0),
        "stages": stages,
    }


def _verify_route(method: str, request: str, resolved: str, infos: tuple[Any, ...]) -> None:
    if resolved not in ("cpu", "ozaki") or (request != "auto" and request != resolved):
        raise RuntimeError(f"Unexpected QC route {request} -> {resolved}")
    if resolved == "cpu":
        if any(info.route == "gpu" for info in infos):
            raise RuntimeError(f"Unexpected GPU contraction on CPU route for {method}")
        return
    # Legitimate mixed BLAS + GPU routes occur for exact CPU Coulomb J,
    # half-transforms with occ < 256, and small tail blocks.
    if any(info.route not in ("blas", "gpu") for info in infos):
        raise RuntimeError(f"Unexpected route label in {request} -> {resolved}")
    if method == "exchange" and not any(info.route == "gpu" for info in infos):
        raise RuntimeError("Forced Ozaki exchange did not execute on GPU")
    if (
        method in ("mp2", "ump2")
        and request == "auto"
        and any(
            info.route == "gpu" and info.reason != "prepacked Metal 4"
            for info in infos
        )
    ):
        raise RuntimeError("Automatic correlation dispatch missed the prepacked path")


def _active_plus_cache_bytes() -> int:
    try:
        return int(mx.get_active_memory() + mx.get_cache_memory())
    except RuntimeError:
        return 0


def _peak_memory_bytes() -> int:
    try:
        return int(mx.get_peak_memory())
    except RuntimeError:
        return 0


def _make_case(method: str, case: _BenchCase, *, seed: int = 771):
    rng = np.random.default_rng(seed)
    shape = case.shape
    if method == "exchange":
        a = rng.standard_normal(shape) * 0.001

        def plan_info():
            return {"method": method, "shape": list(shape), "allow_cpu_fallback_for_small": False}

        def exchange(backend: str):
            value, info = qc_gemm(
                a, a, op_b="T", backend=backend, allow_cpu_fallback_for_small=False
            )
            payload = {"matrix": value}
            timing = {"transform_s": None, "prepack_s": None, "contraction_s": None}
            return payload, (info,), backend, timing

        return exchange, plan_info

    scf = method in ("rhf", "uhf")
    if scf:
        n, occ, aux = shape
        frozen = 0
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
        init_density = (
            _make_initial_density(method, n, occ) if case.initial_density else None
        )

        def plan_info():
            if method == "rhf":
                cfg = RHFConfig(backend="auto", max_iterations=1)
                occ_tuple = (occ,)
            else:
                cfg = UHFConfig(backend="auto", max_iterations=1)
                occ_tuple = (occ + 1, occ - 1)
            planned_backend, blocks = plan_exchange(
                cfg,
                n,
                aux,
                occ_tuple,
                has_initial_density=init_density is not None,
            )
            return {
                "planned_backend": planned_backend,
                "exchange_blocks": list(blocks),
                "has_initial_density": init_density is not None,
                "occ_counts": list(occ_tuple),
            }

        def iteration(backend: str):
            if method == "rhf":
                result = run_rhf(
                    integrals,
                    config=RHFConfig(backend=backend, max_iterations=1),
                    initial_density=init_density,
                )
                payload = {
                    "energy": float(result.total_energy),
                    "fock": result.fock_matrix,
                }
            else:
                result = run_uhf(
                    integrals,
                    spin=2,
                    config=UHFConfig(backend=backend, max_iterations=1),
                    initial_density=init_density,
                )
                payload = {
                    "energy": float(result.total_energy),
                    "fock_alpha": result.fock_matrix_alpha,
                    "fock_beta": result.fock_matrix_beta,
                }
            timing = {"transform_s": None, "prepack_s": None, "contraction_s": None}
            return payload, result.gemm_info, result.backend_used, timing

        return iteration, plan_info

    # Build the diagonal reference once, outside all correlation timings.
    if method == "mp2":
        reference = run_rhf(integrals, config=RHFConfig(backend="cpu"))
        cfg_cls = RIMP2Config
    else:
        reference = run_uhf(integrals, spin=2, config=UHFConfig(backend="cpu"))
        cfg_cls = RIUMP2Config
    if not reference.converged:
        raise RuntimeError("Synthetic reference failed to converge")

    def plan_info():
        cfg = cfg_cls(n_frozen=frozen)
        if method == "mp2":
            o_act = occ - frozen
            e_o = reference.orbital_energies[frozen:occ]
            e_v = reference.orbital_energies[occ:n]
            dummy_b = np.full((o_act, virt, aux), 1e-3, dtype=np.float64)
            try:
                host, block = plan_auto_correlation(
                    cfg,
                    aux,
                    ((dummy_b, e_o, e_v),),
                    resident_bytes=resident_factor_bytes(integrals, factors),
                )
            finally:
                del dummy_b
            return {
                "planned_backend": "ozaki" if host is not None else "cpu",
                "block_size": block,
                "active_occ": [o_act],
                "active_virt": [virt],
                "n_frozen": frozen,
                "n_aux": aux,
            }
        oa_act = reference.n_alpha - frozen
        ob_act = reference.n_beta - frozen
        va = n - reference.n_alpha
        vb = n - reference.n_beta
        dummy_a = np.full((oa_act, va, aux), 1e-3, dtype=np.float64)
        dummy_b = np.full((ob_act, vb, aux), 1e-3, dtype=np.float64)
        try:
            host, block = plan_auto_correlation(
                cfg,
                aux,
                (
                    (dummy_a, reference.mo_energies_alpha[frozen : reference.n_alpha],
                     reference.mo_energies_alpha[reference.n_alpha : n]),
                    (dummy_b, reference.mo_energies_beta[frozen : reference.n_beta],
                     reference.mo_energies_beta[reference.n_beta : n]),
                ),
                resident_bytes=resident_factor_bytes(integrals, factors),
            )
        finally:
            del dummy_a, dummy_b
        return {
            "planned_backend": "ozaki" if host is not None else "cpu",
            "block_size": block,
            "active_occ": [oa_act, ob_act],
            "active_virt": [va, vb],
            "n_frozen": frozen,
            "n_aux": aux,
        }

    def correlation(backend: str):
        cfg = (
            cfg_cls(n_frozen=frozen)
            if backend == "auto"
            else cfg_cls(n_frozen=frozen, backend=backend, ozaki_min_dim=0, ozaki_min_ops=0)
        )
        profile: dict[str, object] = {}
        if method == "mp2":
            result = _run_rimp2_impl(reference, integrals, config=cfg, profile=profile)
            payload = {
                "same_spin": float(result.same_spin_energy),
                "opposite_spin": float(result.opposite_spin_energy),
                "correlation": float(result.correlation_energy),
            }
        else:
            result = _run_riump2_impl(reference, integrals, config=cfg, profile=profile)
            payload = {
                "alpha_alpha": float(result.alpha_alpha_energy),
                "beta_beta": float(result.beta_beta_energy),
                "same_spin": float(result.same_spin_energy),
                "opposite_spin": float(result.opposite_spin_energy),
                "correlation": float(result.correlation_energy),
            }
        timing = {
            "transform_s": (
                None
                if "b_iap_transform_s" not in profile
                else float(profile["b_iap_transform_s"])
            ),
            "prepack_s": None if "prepack_s" not in profile else float(profile["prepack_s"]),
            "contraction_s": (
                None
                if "contract_reduce_s" not in profile
                else float(profile["contract_reduce_s"])
            ),
        }
        return payload, result.gemm_info, result.backend_used, timing

    return correlation, plan_info


def _channel_errors(
    method: str,
    baseline: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, float]:
    def max_diff(key: str) -> float:
        ref = baseline[key]
        worst = 0.0
        for cand in candidates:
            diff = np.abs(np.subtract(ref, cand[key]))
            if not np.isfinite(diff).all():
                raise ArithmeticError(f"Non-finite difference for {method} field {key}")
            worst = max(worst, float(diff.max()))
        return worst

    if method == "exchange":
        err = max_diff("matrix")
        return {"max_abs_difference": err}
    if method == "rhf":
        e_err = max_diff("energy")
        f_err = max_diff("fock")
        return {
            "energy_max_abs_diff": e_err,
            "fock_max_abs_diff": f_err,
            "max_abs_difference": max(e_err, f_err),
        }
    if method == "uhf":
        e_err = max_diff("energy")
        fa_err = max_diff("fock_alpha")
        fb_err = max_diff("fock_beta")
        f_err = max(fa_err, fb_err)
        return {
            "energy_max_abs_diff": e_err,
            "fock_alpha_max_abs_diff": fa_err,
            "fock_beta_max_abs_diff": fb_err,
            "fock_max_abs_diff": f_err,
            "max_abs_difference": max(e_err, f_err),
        }
    if method == "mp2":
        ss_err = max_diff("same_spin")
        os_err = max_diff("opposite_spin")
        corr_err = max_diff("correlation")
        return {
            "same_spin_max_abs_diff": ss_err,
            "opposite_spin_max_abs_diff": os_err,
            "correlation_max_abs_diff": corr_err,
            "max_abs_difference": max(ss_err, os_err, corr_err),
        }
    aa_err = max_diff("alpha_alpha")
    bb_err = max_diff("beta_beta")
    ss_err = max_diff("same_spin")
    os_err = max_diff("opposite_spin")
    corr_err = max_diff("correlation")
    return {
        "alpha_alpha_max_abs_diff": aa_err,
        "beta_beta_max_abs_diff": bb_err,
        "same_spin_max_abs_diff": ss_err,
        "opposite_spin_max_abs_diff": os_err,
        "correlation_max_abs_diff": corr_err,
        "max_abs_difference": max(aa_err, bb_err, ss_err, os_err, corr_err),
    }


def _probe_ozaki_available(*, structural_only: bool) -> bool:
    if (
        structural_only
        or os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() == "cpu"
    ):
        return False
    try:
        ensure_ozaki_available()
        return True
    except RuntimeError:
        return False


def _measure(
    method: str,
    case: _BenchCase,
    repeats: int,
    *,
    mode: str,
    include_ozaki: bool | None,
    structural_only: bool = False,
    source_sha: str,
    source_sha256: str,
) -> dict[str, Any]:
    run, plan_fn = _make_case(method, case)
    # Run planner and structural metadata collection before probing GPU availability.
    planner = plan_fn()
    ozaki_ok = (
        _probe_ozaki_available(structural_only=structural_only)
        if include_ozaki is None
        else include_ozaki
    )
    backends = ["cpu"]
    if method != "exchange":
        backends.append("auto")
    if ozaki_ok:
        backends.append("ozaki")

    timings: dict[str, list[float]] = {b: [] for b in backends}
    transform_s: dict[str, list[float]] = {b: [] for b in backends}
    prepack_s: dict[str, list[float]] = {b: [] for b in backends}
    contraction_s: dict[str, list[float]] = {b: [] for b in backends}
    telemetry: dict[str, dict[str, Any]] = {}
    orders = tuple(permutations(backends))
    chosen: str | None = None
    memory = 0
    errors: dict[str, float] = {}
    iterations = repeats if mode == "dev" else repeats + 1

    for pair in range(iterations):
        outputs: dict[str, dict[str, Any]] = {}
        for backend in orders[pair % len(orders)]:
            start = perf_counter()
            payload, infos, resolved, stage_t = run(backend)
            elapsed = perf_counter() - start
            _verify_route(method, backend, resolved, infos)
            if backend == "auto":
                if chosen is not None and chosen != resolved:
                    raise RuntimeError(f"Unstable dispatch for {method} {case.name}")
                chosen = resolved
            record = mode == "dev" or pair > 0
            if record:
                timings[backend].append(elapsed)
                if stage_t["transform_s"] is not None:
                    transform_s[backend].append(float(stage_t["transform_s"]))
                if stage_t["prepack_s"] is not None:
                    prepack_s[backend].append(float(stage_t["prepack_s"]))
                if stage_t["contraction_s"] is not None:
                    contraction_s[backend].append(float(stage_t["contraction_s"]))
            telemetry[backend] = _stage_telemetry(resolved, infos)
            memory = max(memory, _active_plus_cache_bytes())
            outputs[backend] = payload
        baseline = outputs.pop("cpu")
        if outputs:
            step_errors = _channel_errors(method, baseline, list(outputs.values()))
            for key, val in step_errors.items():
                if mode == "formal" and val > 1e-10:
                    raise ArithmeticError(
                        f"Numerical mismatch for {method} {case.name} ({key}={val:.3e})"
                    )
                errors[key] = max(errors.get(key, 0.0), val)
        else:
            errors = _channel_errors(method, baseline, [baseline])
        del outputs, baseline

    max_err = errors.get("max_abs_difference", 0.0)
    check_passed = bool(np.isfinite(max_err) and max_err <= 1e-10)
    oz_speedup = (
        median(timings["cpu"]) / median(timings["ozaki"])
        if "ozaki" in timings and timings["ozaki"]
        else None
    )
    auto_speedup = (
        median(timings["cpu"]) / median(timings["auto"])
        if "auto" in timings and timings["auto"]
        else None
    )
    row: dict[str, Any] = {
        "method": method,
        "case": case.name,
        "shape": list(case.shape),
        "initial_density": case.initial_density,
        "mode": mode,
        "workload": (
            "non-quiescent/dev-qualitative" if mode == "dev" else "formal-calibration"
        ),
        "calibration_eligible": mode == "formal",
        "evidence": "dev-qualitative" if mode == "dev" else "current-verified",
        "ozaki_available": ozaki_ok,
        "source_sha": source_sha,
        "source_sha256": source_sha256,
        "fixture_digest": _fixture_digest(method, case),
        "check_passed": check_passed,
        "planner": planner,
        "seconds": timings,
        "transform_seconds": transform_s if method in ("mp2", "ump2") else None,
        "prepack_seconds": prepack_s if method in ("mp2", "ump2") else None,
        "contraction_seconds": contraction_s if method in ("mp2", "ump2") else None,
        "speedup": oz_speedup,
        "auto_backend": chosen,
        "auto_speedup": auto_speedup,
        "stage_telemetry": telemetry,
        "sampled_active_plus_cache_bytes": memory,
        "peak_active_bytes": _peak_memory_bytes(),
    }
    row.update(errors)
    return row


def _source_sha() -> str:
    root = Path(__file__).resolve().parents[1]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _source_digest() -> str:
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


def _device_name() -> str:
    if not mx.metal.is_available():
        return "cpu"
    try:
        return str(mx.device_info(mx.gpu)["device_name"])
    except Exception:
        return "gpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("dev", "formal"),
        default="dev",
        help="Execution mode: targeted dev qualitative checks or formal calibration.",
    )
    parser.add_argument("--method", choices=tuple(_CASES))
    parser.add_argument(
        "--case",
        help="Single case name, 0-based index, or comma/x-separated shape literal.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Repeat count (defaults to 1 in dev mode and 6 in formal mode).",
    )
    parser.add_argument(
        "--crossover",
        action="store_true",
        help="Time shapes around dispatch cutoffs (requires --mode formal).",
    )
    parser.add_argument(
        "--structural-only",
        action="store_true",
        help="In dev mode, skip forced Ozaki GPU execution and run planner plus CPU/auto.",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="Print the named case catalog as JSON and exit.",
    )
    args = parser.parse_args()

    if args.list_cases:
        catalog = {
            method: [
                {
                    "name": item.name,
                    "shape": list(item.shape),
                    "initial_density": item.initial_density,
                    "dev_only": item.dev_only,
                }
                for item in cases
            ]
            for method, cases in _CASES.items()
        }
        print(json.dumps(catalog, indent=2), flush=True)
        return

    if args.crossover and args.mode != "formal":
        parser.error("--crossover requires --mode formal")
    if args.mode == "dev" and args.method is None:
        parser.error("--mode dev requires --method to avoid an implicit full sweep")
    repeats = (1 if args.mode == "dev" else 6) if args.repeats is None else args.repeats
    if repeats < 1:
        parser.error("--repeats must be positive")

    ozaki_available: bool | None = None
    if args.mode == "formal":
        ensure_ozaki_available()
        ozaki_available = True

    sha = _source_sha()
    digest = _source_digest()
    header = {
        "mode": args.mode,
        "workload": (
            "non-quiescent/dev-qualitative" if args.mode == "dev" else "formal-calibration"
        ),
        "calibration_eligible": args.mode == "formal",
        "evidence": "dev-qualitative" if args.mode == "dev" else "current-verified",
        "ozaki_available": (
            ozaki_available if ozaki_available is not None else "deferred-to-row"
        ),
        "device": _device_name(),
        "power_mode": _power_mode(),
        "blas": blas_provider(),
        "source_sha": sha,
        "source_sha256": digest,
        "mlx": version("mlx"),
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    print(json.dumps(header), flush=True)

    has_metal = mx.metal.is_available()
    previous = mx.set_cache_limit(256 << 20) if has_metal else None
    try:
        methods = (args.method,) if args.method else tuple(_CASES)
        for method in methods:
            cases = _resolve_cases(
                method,
                mode=args.mode,
                case_arg=args.case,
                crossover=args.crossover,
            )
            for case in cases:
                if has_metal:
                    mx.clear_cache()
                    mx.reset_peak_memory()
                row = _measure(
                    method,
                    case,
                    repeats,
                    mode=args.mode,
                    include_ozaki=ozaki_available,
                    structural_only=args.structural_only,
                    source_sha=sha,
                    source_sha256=digest,
                )
                print(json.dumps(row), flush=True)
    finally:
        if previous is not None:
            mx.set_cache_limit(previous)


if __name__ == "__main__":
    main()
