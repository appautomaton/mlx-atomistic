"""Serialized ABBA MLX CPU vs MLX Metal benchmark for AceFF-2.0 / TensorNet2.

Runs ``CPU -> Metal -> Metal -> CPU`` across ``batch=1`` and ``batch=32`` on
non-periodic molecular fixtures, separating cold first call, graph build,
forward energy, forward+forces, and L-BFGS minimize step latency. Conforms to
``mlx_atomistic.benchmarks.schema.normalize_benchmark_payload`` and reuses
``collect_host_provenance`` (``pmset -g batt``, ``pmset -g custom``,
``kern.thermal_pressure``, ``sw_vers``, ``system_profiler``).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any

# Default to strict IEEE FP32 on Apple M5 NAX GPUs before MLX initializes.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from mlx_atomistic.benchmarks.dft_runtime_contract import collect_host_provenance  # noqa: E402
from mlx_atomistic.benchmarks.schema import normalize_benchmark_payload  # noqa: E402
from mlx_atomistic.minimize import minimize_energy  # noqa: E402
from mlx_atomistic.mlip_weights import load_mlip_safetensors_package  # noqa: E402
from mlx_atomistic.prep import import_amber_prmtop  # noqa: E402
from mlx_atomistic.tensornet2 import (  # noqa: E402
    AceFFForceTerm,
    TensorNet2Config,
    TensorNet2Weights,
    _pairwise_geometry,
    tensornet2_energy,
    tensornet2_energy_forces,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "mlip"
ALANINE_PRMTOP = REPO_ROOT / "tests" / "fixtures" / "amber" / "alanine-dipeptide-implicit.prmtop"
ALANINE_INPCRD = REPO_ROOT / "tests" / "fixtures" / "amber" / "alanine-dipeptide-implicit.inpcrd"
DEFAULT_ACEFF2_DIR = REPO_ROOT / "results" / "models" / "aceff_2_0" / "mlx-fp32"
DEFAULT_MEMORY_CAP_BYTES = 512 << 20
CACHE_LIMIT_BYTES = 256 << 20
DEV_MAX_BATCH_COUNT = 2
DEV_MAX_BATCH_SIZE = 4
DEV_MAX_WARMUP = 2
DEV_MAX_REPEATS = 2
FORMAL_MIN_REPEATS = 5
PARITY_ENERGY_TOL = 1e-3
PARITY_FORCE_TOL = 5e-3

FIXTURE_CATEGORIES: dict[str, str] = {
    "toluene": "neutral_aromatic",
    "alanine": "neutral_peptide",
    "ejm_31": "neutral_ligand",
    "acetate": "anionic",
    "methylammonium": "cationic",
}

SYMBOL_TO_Z = {
    "H": 1,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Br": 35,
    "I": 53,
}

ABBA_ORDER: tuple[str, ...] = ("cpu", "gpu", "gpu", "cpu")


def _load_fixture_geometry(name: str) -> tuple[np.ndarray, np.ndarray, float]:
    if name in ("toluene", "ejm_31", "acetate", "methylammonium"):
        if name in ("acetate", "methylammonium"):
            path = FIXTURE_DIR / "charged_molecules.json"
            data = json.loads(path.read_text(encoding="utf-8"))["molecules"][name]
        else:
            data = json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))
        return (
            np.asarray(data["atomic_numbers"], dtype=np.int64),
            np.asarray(data["positions_angstrom"], dtype=np.float64),
            float(data["charge"]),
        )
    if name == "alanine":
        ps = import_amber_prmtop(prmtop_path=ALANINE_PRMTOP, coords_path=ALANINE_INPCRD)
        z = np.asarray([SYMBOL_TO_Z[s] for s in ps.symbols], dtype=np.int64)
        return z, np.asarray(ps.positions, dtype=np.float64), 0.0
    raise ValueError(f"Unsupported fixture {name!r}")


def _tile_batch(
    z: np.ndarray, pos: np.ndarray, charge: float, batch_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    z_all = np.broadcast_to(z[None, :], (batch_size, z.shape[0])).copy()
    pos_chunks = []
    for b in range(batch_size):
        jitter = rng.normal(0.0, 0.02, size=pos.shape) if b > 0 else 0.0
        pos_chunks.append(pos + jitter)
    pos_all = np.stack(pos_chunks, axis=0)
    q_all = np.full((batch_size,), charge, dtype=np.float64)
    return z_all, pos_all, q_all


def _identity_from_manifest(manifest: dict[str, Any]) -> dict[str, str]:
    """Extract source and model SHA-256 provenance from a verified manifest."""

    return {
        "source_sha256": manifest["identity"]["source_sha256"],
        "model_sha256": next(
            entry["sha256"]
            for entry in manifest["files"]
            if entry["path"] == "model.safetensors"
        ),
    }


def _build_bundle(
    model_dir: Path | None,
    synthetic: bool,
    *,
    identity_out: dict[str, str] | None = None,
) -> tuple[TensorNet2Weights, TensorNet2Config]:
    if synthetic:
        # Direct script execution puts scripts/ rather than the checkout on sys.path.
        sys.path.insert(0, str(REPO_ROOT))
        try:
            from tests.helpers.tensornet2_numpy_oracle import make_synthetic_tensornet2_fixture
        finally:
            sys.path.pop(0)

        cfg_dict, sd = make_synthetic_tensornet2_fixture(seed=0, coulomb_cutoff=None, scale=0.05)
        cfg = TensorNet2Config.from_mapping(cfg_dict)
        mx_sd = {k: mx.array(np.asarray(v, dtype=np.float32)) for k, v in sd.items()}
        return TensorNet2Weights.from_state_dict(mx_sd, cfg), cfg

    target = DEFAULT_ACEFF2_DIR if model_dir is None else model_dir
    pkg = load_mlip_safetensors_package(target)
    if identity_out is not None and not identity_out:
        identity_out.update(_identity_from_manifest(pkg.manifest))
    cfg = TensorNet2Config.from_mapping(pkg.config)
    return TensorNet2Weights.from_state_dict(pkg.weights, cfg), cfg


def _measure_graph_build_ms(positions: mx.array, mask: mx.array, cfg: TensorNet2Config) -> float:
    """Time the same dense MLX geometry as the model, including synchronization."""

    t0 = time.perf_counter()
    geometry = _pairwise_geometry(positions, mask, cfg.cutoff_lower, cfg.cutoff_upper)
    mx.eval(*geometry)
    return (time.perf_counter() - t0) * 1000.0


def list_fixtures() -> dict[str, dict[str, Any]]:
    """Return metadata for all representative fixtures without loading weights."""

    catalog: dict[str, dict[str, Any]] = {}
    for name, category in FIXTURE_CATEGORIES.items():
        z, _pos, charge = _load_fixture_geometry(name)
        catalog[name] = {
            "fixture": name,
            "atom_count": int(z.shape[0]),
            "charge": float(charge),
            "category": category,
        }
    return catalog


def _resolve_mode_options(
    *,
    mode: str,
    batch_sizes: tuple[int, ...] | None,
    warmup: int | None,
    repeats: int | None,
    memory_cap_bytes: int | None,
) -> tuple[tuple[int, ...], int, int, int | None]:
    if mode == "dev":
        resolved_batches = (1,) if batch_sizes is None else tuple(batch_sizes)
        resolved_warmup = 1 if warmup is None else warmup
        resolved_repeats = 1 if repeats is None else repeats
        resolved_cap = memory_cap_bytes
    elif mode == "formal":
        resolved_batches = (1, 32) if batch_sizes is None else tuple(batch_sizes)
        resolved_warmup = 2 if warmup is None else warmup
        resolved_repeats = FORMAL_MIN_REPEATS if repeats is None else repeats
        resolved_cap = DEFAULT_MEMORY_CAP_BYTES if memory_cap_bytes is None else memory_cap_bytes
    else:
        raise ValueError(f"Unsupported mode {mode!r}")
    return resolved_batches, resolved_warmup, resolved_repeats, resolved_cap


def _validate_run_options(
    *,
    mode: str,
    fixture: str,
    batch_sizes: tuple[int, ...],
    order: tuple[str, ...],
    warmup: int,
    repeats: int,
    memory_cap_bytes: int | None,
) -> None:
    if mode not in ("dev", "formal"):
        raise ValueError(f"Unsupported mode {mode!r}")
    if fixture not in FIXTURE_CATEGORIES:
        raise ValueError(f"Unsupported fixture {fixture!r}")
    if not batch_sizes or min(batch_sizes) < 1:
        raise ValueError("Specify positive batch sizes")
    if not order or any(device not in ("cpu", "gpu") for device in order):
        raise ValueError("Specify valid devices from cpu and gpu")
    if repeats < 1 or warmup < 0:
        raise ValueError("Specify positive repeats and nonnegative warmup")
    if memory_cap_bytes is not None and memory_cap_bytes <= 0:
        raise ValueError("memory_cap_bytes must be positive")
    if mode == "dev":
        if len(batch_sizes) > DEV_MAX_BATCH_COUNT:
            raise ValueError(f"--mode dev allows at most {DEV_MAX_BATCH_COUNT} batch sizes")
        if max(batch_sizes) > DEV_MAX_BATCH_SIZE:
            raise ValueError(f"--mode dev limits max batch size to {DEV_MAX_BATCH_SIZE}")
        if warmup > DEV_MAX_WARMUP:
            raise ValueError(f"--mode dev limits warmup to {DEV_MAX_WARMUP}")
        if repeats > DEV_MAX_REPEATS:
            raise ValueError(f"--mode dev limits repeats to {DEV_MAX_REPEATS}")


def build_dry_run_plan(
    *,
    mode: str = "dev",
    fixture: str = "toluene",
    batch_sizes: tuple[int, ...] | None = None,
    order: tuple[str, ...] = ABBA_ORDER,
    synthetic: bool = False,
    warmup: int | None = None,
    repeats: int | None = None,
    memory_cap_bytes: int | None = None,
) -> dict[str, Any]:
    """Build a validated execution plan without loading weights or running MLX."""

    resolved_batches, resolved_warmup, resolved_repeats, resolved_cap = _resolve_mode_options(
        mode=mode,
        batch_sizes=batch_sizes,
        warmup=warmup,
        repeats=repeats,
        memory_cap_bytes=memory_cap_bytes,
    )
    _validate_run_options(
        mode=mode,
        fixture=fixture,
        batch_sizes=resolved_batches,
        order=order,
        warmup=resolved_warmup,
        repeats=resolved_repeats,
        memory_cap_bytes=resolved_cap,
    )
    z, _pos, charge = _load_fixture_geometry(fixture)
    workload = (
        "non-quiescent/dev-qualitative" if mode == "dev" else "formal-calibration-intent"
    )
    return {
        "dry_run": True,
        "mode": mode,
        "fixture": fixture,
        "atom_count_per_molecule": int(z.shape[0]),
        "charge": float(charge),
        "batch_sizes": list(resolved_batches),
        "abba_order": list(order),
        "warmup": resolved_warmup,
        "repeats": resolved_repeats,
        "synthetic_weights": synthetic,
        "memory_cap_bytes": resolved_cap,
        "workload": workload,
        "calibration_eligible": False,
        "evidence_status": "unverified",
    }


def _active_plus_cache_memory_bytes(device_name: str) -> int | None:
    if device_name != "gpu" or not mx.metal.is_available():
        return None
    try:
        return int(mx.get_active_memory() + mx.get_cache_memory())
    except RuntimeError:
        return None


def _peak_mlx_memory_bytes(device_name: str) -> int | None:
    if device_name != "gpu" or not mx.metal.is_available():
        return None
    getter = getattr(mx, "get_peak_memory", None)
    if not callable(getter):
        return None
    try:
        return int(getter())
    except RuntimeError:
        return None


def _record_max_memory(current: int | None, device_name: str) -> int | None:
    sample = _active_plus_cache_memory_bytes(device_name)
    if sample is None:
        return current
    return sample if current is None else max(current, sample)


def _reset_mlx_peak_memory() -> None:
    reset = getattr(mx, "reset_peak_memory", None)
    if callable(reset):
        reset()


def _compute_batch_parity(slot_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    cpu_slots = [slot for slot in slot_outputs if slot["device"] == "cpu"]
    gpu_slots = [slot for slot in slot_outputs if slot["device"] == "gpu"]
    if not cpu_slots or not gpu_slots:
        return {
            "comparison_status": "not_compared",
            "parity_checked": False,
            "parity_passed": None,
            "max_abs_energy_diff": None,
            "max_abs_force_diff": None,
        }
    ref_e = cpu_slots[0]["_e_cold_arr"]
    ref_f = cpu_slots[0]["_f_cold_arr"]
    max_e = 0.0
    max_f = 0.0
    for slot in gpu_slots:
        e_diff = np.abs(slot["_e_cold_arr"] - ref_e)
        f_diff = np.abs(slot["_f_cold_arr"] - ref_f)
        if not np.all(np.isfinite(e_diff)) or not np.all(np.isfinite(f_diff)):
            return {
                "comparison_status": "compared",
                "parity_checked": True,
                "parity_passed": False,
                "max_abs_energy_diff": None,
                "max_abs_force_diff": None,
            }
        max_e = max(max_e, float(np.max(e_diff)))
        max_f = max(max_f, float(np.max(f_diff)))
    passed = bool(max_e <= PARITY_ENERGY_TOL and max_f <= PARITY_FORCE_TOL)
    return {
        "comparison_status": "compared",
        "parity_checked": True,
        "parity_passed": passed,
        "max_abs_energy_diff": max_e,
        "max_abs_force_diff": max_f,
    }


def _evaluate_memory_gate(
    cases: list[dict[str, Any]],
    memory_cap_bytes: int | None,
) -> tuple[bool, bool | None]:
    gpu_rows = [row for row in cases if row["device"] == "gpu"]
    if not gpu_rows:
        return False, None
    for row in gpu_rows:
        if (
            row.get("mlx_active_plus_cache_bytes") is None
            or row.get("mlx_peak_memory_bytes") is None
        ):
            return False, None
    if memory_cap_bytes is None:
        return True, None
    passed = all(
        0 <= row["mlx_active_plus_cache_bytes"] <= memory_cap_bytes
        and 0 <= row["mlx_peak_memory_bytes"] <= memory_cap_bytes
        for row in gpu_rows
    )
    return True, bool(passed)


def _evaluate_aceff2_eligibility(
    *,
    mode: str,
    synthetic: bool,
    order: tuple[str, ...],
    repeats: int,
    all_finite: bool,
    parity_checked: bool,
    parity_passed: bool | None,
    memory_cap_bytes: int | None,
    memory_checked: bool,
    memory_gate_passed: bool | None,
    low_power_mode: int | None,
    ac_power_verified: bool = False,
    quiescent_host_verified: bool = False,
    calibration_window_approved: bool = False,
) -> tuple[bool, str, list[str]]:
    reasons: list[str] = []
    if mode != "formal":
        reasons.append("mode is not formal")
    if synthetic:
        reasons.append("synthetic weights cannot calibrate formal metrics")
    if tuple(order) != ABBA_ORDER:
        reasons.append("device order is not ABBA")
    if repeats < FORMAL_MIN_REPEATS:
        reasons.append(f"repeats ({repeats}) is below required {FORMAL_MIN_REPEATS}")
    if not all_finite:
        reasons.append("non-finite energy or force output detected")
    if not (parity_checked and parity_passed is True):
        reasons.append("paired CPU/GPU parity check did not run and pass")
    if memory_cap_bytes is None or memory_cap_bytes <= 0:
        reasons.append("memory_cap_undeclared")
    if not memory_checked:
        reasons.append("memory counters are unavailable")
    elif memory_gate_passed is False:
        reasons.append("memory_exceeded_declared_cap")
    elif memory_gate_passed is not True:
        reasons.append("memory check did not pass")
    if low_power_mode != 0:
        reasons.append(f"low_power_mode {low_power_mode!r} is not normal")
    if not ac_power_verified:
        reasons.append("AC power supply is unverified")
    if not quiescent_host_verified:
        reasons.append("quiescent host state is unverified")
    if not calibration_window_approved:
        reasons.append("approved calibration window is unverified")
    if reasons:
        return False, "unverified", reasons
    return True, "current-verified", []


def _stats_ms(samples: list[float]) -> dict[str, float]:
    return {
        "median_ms": float(statistics.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "mean_ms": float(statistics.fmean(samples)),
        "min_ms": float(min(samples)),
        "max_ms": float(max(samples)),
    }


def _run_slot(
    *,
    device_name: str,
    model_dir: Path | None,
    synthetic: bool,
    fixture: str,
    batch_size: int,
    warmup: int,
    repeats: int,
    identity_out: dict[str, str] | None = None,
) -> dict[str, Any]:
    prev_device = mx.default_device()
    has_metal = mx.metal.is_available()
    prev_cache = mx.set_cache_limit(CACHE_LIMIT_BYTES) if has_metal else None
    device = mx.cpu if device_name == "cpu" else mx.gpu
    try:
        mx.set_default_device(device)
        if device_name == "gpu" and has_metal:
            mx.clear_cache()
            _reset_mlx_peak_memory()

        if identity_out is None:
            weights, cfg = _build_bundle(model_dir, synthetic=synthetic)
        else:
            weights, cfg = _build_bundle(
                model_dir,
                synthetic=synthetic,
                identity_out=identity_out,
            )
        z1, pos1, charge = _load_fixture_geometry(fixture)
        z_np, pos_np, q_np = _tile_batch(z1, pos1, charge, batch_size)
        z_mx = mx.array(z_np.astype(np.int32))
        pos_mx = mx.array(pos_np.astype(np.float32))
        q_mx = mx.array(q_np.astype(np.float32))
        mx.eval(z_mx, pos_mx, q_mx)
        sampled_mem: int | None = None

        # Cold first call (includes compilation and kernel setup).
        t_cold = time.perf_counter()
        out_cold, f_cold = tensornet2_energy_forces(
            weights,
            cfg,
            z_mx,
            pos_mx,
            total_charge=q_mx,
            coulomb_cutoff=None,
            remove_ref_energy=True,
        )
        mx.eval(out_cold.energy_interaction, f_cold)
        cold_first_call_ms = (time.perf_counter() - t_cold) * 1000.0
        sampled_mem = _record_max_memory(sampled_mem, device_name)

        for _ in range(warmup):
            ow = tensornet2_energy(
                weights,
                cfg,
                z_mx,
                pos_mx,
                total_charge=q_mx,
                coulomb_cutoff=None,
                remove_ref_energy=True,
            )
            mx.eval(ow.energy_interaction)
            ow_f, fw = tensornet2_energy_forces(
                weights,
                cfg,
                z_mx,
                pos_mx,
                total_charge=q_mx,
                coulomb_cutoff=None,
                remove_ref_energy=True,
            )
            mx.eval(ow_f.energy_interaction, fw)
            sampled_mem = _record_max_memory(sampled_mem, device_name)

        mask = mx.ones(z_mx.shape, dtype=mx.bool_)
        mx.eval(mask)
        graph_build_samples = [_measure_graph_build_ms(pos_mx, mask, cfg) for _ in range(repeats)]
        sampled_mem = _record_max_memory(sampled_mem, device_name)

        fwd_samples: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            out_e = tensornet2_energy(
                weights,
                cfg,
                z_mx,
                pos_mx,
                total_charge=q_mx,
                coulomb_cutoff=None,
                remove_ref_energy=True,
            )
            mx.eval(out_e.energy_interaction)
            fwd_samples.append((time.perf_counter() - t0) * 1000.0)
            sampled_mem = _record_max_memory(sampled_mem, device_name)

        ff_samples: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            out_f, forces = tensornet2_energy_forces(
                weights,
                cfg,
                z_mx,
                pos_mx,
                total_charge=q_mx,
                coulomb_cutoff=None,
                remove_ref_energy=True,
            )
            mx.eval(out_f.energy_interaction, forces)
            ff_samples.append((time.perf_counter() - t0) * 1000.0)
            sampled_mem = _record_max_memory(sampled_mem, device_name)

        # Single-molecule L-BFGS minimize step via AceFFForceTerm (batch=1 only).
        minimize_step_ms: float | None = None
        min_finite = True
        if batch_size == 1:
            term = AceFFForceTerm(
                weights,
                cfg,
                z1.astype(np.int32),
                total_charge=charge,
                coulomb_cutoff=None,
                remove_ref_energy=True,
            )
            pos1_mx = mx.array(pos1.astype(np.float32))
            mx.eval(pos1_mx)
            t_min = time.perf_counter()
            min_res = minimize_energy(
                pos1_mx,
                term,
                cell=None,
                method="l-bfgs",
                max_steps=1,
                force_tolerance=1e-6,
            )
            mx.eval(min_res.positions, min_res.energy)
            minimize_step_ms = (time.perf_counter() - t_min) * 1000.0
            sampled_mem = _record_max_memory(sampled_mem, device_name)
            min_finite = bool(np.isfinite(float(min_res.energy.item())))

        if mx.default_device() != device:
            raise RuntimeError(f"Device changed during {device_name} timing: {mx.default_device()}")
        ru_maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "linux":
            ru_maxrss *= 1024
        peak_mem = _peak_mlx_memory_bytes(device_name)
        e_cold_arr = np.asarray(out_cold.total_energy_f64(), dtype=np.float64)
        f_cold_arr = np.asarray(f_cold, dtype=np.float64)
        finite = bool(np.all(np.isfinite(e_cold_arr)) and np.all(np.isfinite(f_cold_arr)))
        finite = finite and min_finite

        return {
            "device": device_name,
            "fixture": fixture,
            "batch_size": batch_size,
            "atom_count_per_molecule": int(z1.shape[0]),
            "atom_count": int(z_np.size),
            "cold_first_call_ms": cold_first_call_ms,
            "graph_build_ms": _stats_ms(graph_build_samples)["median_ms"],
            "forward_energy_ms": _stats_ms(fwd_samples)["median_ms"],
            "forward_and_forces_ms": _stats_ms(ff_samples)["median_ms"],
            "minimize_step_ms": minimize_step_ms,
            "forward_energy_stats": _stats_ms(fwd_samples),
            "forward_and_forces_stats": _stats_ms(ff_samples),
            "mlx_active_plus_cache_bytes": sampled_mem,
            "mlx_peak_memory_bytes": peak_mem,
            "ru_maxrss_bytes": ru_maxrss,
            "finite": finite,
            "_e_cold_arr": e_cold_arr,
            "_f_cold_arr": f_cold_arr,
        }
    finally:
        mx.set_default_device(prev_device)
        if prev_cache is not None:
            mx.set_cache_limit(prev_cache)


def run_benchmark(
    *,
    mode: str = "dev",
    fixture: str = "toluene",
    batch_sizes: tuple[int, ...] | None = None,
    order: tuple[str, ...] = ABBA_ORDER,
    model_dir: Path | None = None,
    synthetic: bool = False,
    warmup: int | None = None,
    repeats: int | None = None,
    memory_cap_bytes: int | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run serialized AceFF-2.0 CPU vs Metal benchmark and return normalized payload."""

    resolved_batches, resolved_warmup, resolved_repeats, resolved_cap = _resolve_mode_options(
        mode=mode,
        batch_sizes=batch_sizes,
        warmup=warmup,
        repeats=repeats,
        memory_cap_bytes=memory_cap_bytes,
    )
    _validate_run_options(
        mode=mode,
        fixture=fixture,
        batch_sizes=resolved_batches,
        order=order,
        warmup=resolved_warmup,
        repeats=resolved_repeats,
        memory_cap_bytes=resolved_cap,
    )
    if "gpu" in order and os.environ.get("MLX_ATOMISTIC_DEVICE") == "cpu":
        raise ValueError("Unset MLX_ATOMISTIC_DEVICE=cpu or run with --devices cpu")
    if "gpu" in order and not mx.metal.is_available():
        raise ValueError("Metal GPU is unavailable, run with --devices cpu")

    host = collect_host_provenance()
    identity: dict[str, str] = {}

    prev_device = mx.default_device()
    has_metal = mx.metal.is_available()
    prev_cache = mx.set_cache_limit(CACHE_LIMIT_BYTES) if has_metal else None
    cases: list[dict[str, Any]] = []
    batch_parity: dict[str, dict[str, Any]] = {}
    try:
        for batch_size in resolved_batches:
            slot_outputs: list[dict[str, Any]] = []
            for slot_idx, device_name in enumerate(order):
                row = _run_slot(
                    device_name=device_name,
                    model_dir=model_dir,
                    synthetic=synthetic,
                    fixture=fixture,
                    batch_size=batch_size,
                    warmup=resolved_warmup,
                    repeats=resolved_repeats,
                    identity_out=None if (synthetic or identity) else identity,
                )
                row["abba_slot"] = slot_idx
                slot_outputs.append(row)
            batch_parity[str(batch_size)] = _compute_batch_parity(slot_outputs)
            for row in slot_outputs:
                row.pop("_e_cold_arr", None)
                row.pop("_f_cold_arr", None)
                cases.append(row)
    finally:
        mx.set_default_device(prev_device)
        if prev_cache is not None:
            mx.set_cache_limit(prev_cache)

    compared_batches = [
        entry for entry in batch_parity.values() if entry["comparison_status"] == "compared"
    ]
    if compared_batches:
        comparison_status = "compared"
        parity_checked = True
        parity_passed: bool | None = all(
            entry["parity_passed"] is True for entry in compared_batches
        )
        energy_diffs = [entry["max_abs_energy_diff"] for entry in compared_batches]
        force_diffs = [entry["max_abs_force_diff"] for entry in compared_batches]
        max_abs_energy_diff: float | None = (
            max(energy_diffs) if all(val is not None for val in energy_diffs) else None
        )
        max_abs_force_diff: float | None = (
            max(force_diffs) if all(val is not None for val in force_diffs) else None
        )
    else:
        comparison_status = "not_compared"
        parity_checked = False
        parity_passed = None
        max_abs_energy_diff = None
        max_abs_force_diff = None

    all_finite = bool(cases) and all(bool(row.get("finite")) for row in cases)
    memory_checked, memory_gate_passed = _evaluate_memory_gate(cases, resolved_cap)
    raw_low_power = host.get("low_power_mode")
    low_power_mode = raw_low_power if isinstance(raw_low_power, int) else None
    eligible, evidence_status, disqualifications = _evaluate_aceff2_eligibility(
        mode=mode,
        synthetic=synthetic,
        order=order,
        repeats=resolved_repeats,
        all_finite=all_finite,
        parity_checked=parity_checked,
        parity_passed=parity_passed,
        memory_cap_bytes=resolved_cap,
        memory_checked=memory_checked,
        memory_gate_passed=memory_gate_passed,
        low_power_mode=low_power_mode,
        ac_power_verified=False,
        quiescent_host_verified=False,
        calibration_window_approved=False,
    )
    workload = (
        "formal-calibration"
        if eligible
        else (
            "formal-calibration-unverified"
            if mode == "formal"
            else "non-quiescent/dev-qualitative"
        )
    )
    payload = normalize_benchmark_payload(
        {
            "protocol": "ABBA_serialized" if order == ABBA_ORDER else "serial",
            "mode": mode,
            "workload": workload,
            "calibration_eligible": eligible,
            "evidence_status": evidence_status,
            "calibration_disqualifications": disqualifications,
            "formal_prerequisites": {
                "normal_power_mode": low_power_mode == 0,
                "ac_power_verified": False,
                "quiescent_host_verified": False,
                "calibration_window_approved": False,
            },
            "comparison_status": comparison_status,
            "parity_checked": parity_checked,
            "parity_passed": parity_passed,
            "max_abs_energy_diff": max_abs_energy_diff,
            "max_abs_force_diff": max_abs_force_diff,
            "batch_parity": batch_parity,
            "declared_memory_cap_bytes": resolved_cap,
            "memory_checked": memory_checked,
            "memory_gate_passed": memory_gate_passed,
            "timing_unit": "ms",
            "warmup": resolved_warmup,
            "repeats": resolved_repeats,
            "abba_order": list(order),
            "batch_sizes": list(resolved_batches),
            "synthetic_weights": synthetic,
            "cases": cases,
        },
        benchmark_name="aceff2_tensornet2",
        fixture=fixture,
        timing_metric="forward_and_forces_ms",
        hardware=host,
        runtime={
            **identity,
            "mlx_version": getattr(mx, "__version__", None),
            "precision": "float32",
            "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32"),
            "coulomb_mode": "gas_phase_all_to_all",
            "remove_ref_energy": True,
        },
        atom_count=cases[0]["atom_count"] if cases else None,
        evaluation_count=resolved_repeats,
        command=(
            f"uv run python scripts/benchmark_aceff2.py --mode {mode} --fixture {fixture}"
            f" --batch-sizes {' '.join(map(str, resolved_batches))}"
            f" --warmup {resolved_warmup} --repeats {resolved_repeats}"
            + (" --devices cpu" if order == ("cpu",) else "")
            + (" --synthetic" if synthetic else "")
            + (f" --memory-cap-bytes {resolved_cap}" if resolved_cap is not None else "")
            + (f" --model-dir {model_dir}" if model_dir else "")
        ),
        raw_output_path=output_path,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serialized ABBA AceFF-2.0 MLX benchmark.")
    parser.add_argument("--mode", choices=("dev", "formal"), default="dev")
    parser.add_argument(
        "--fixture",
        choices=tuple(FIXTURE_CATEGORIES),
        default="toluene",
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    parser.add_argument(
        "--devices",
        choices=("abba", "cpu"),
        default="abba",
        help="Run full ABBA (cpu,gpu,gpu,cpu) or CPU-only mode.",
    )
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--memory-cap-bytes", type=int, default=None)
    parser.add_argument("--list-fixtures", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.list_fixtures:
        print(json.dumps(list_fixtures(), indent=2))
        return 0

    order = ABBA_ORDER if args.devices == "abba" else ("cpu",)
    batch_sizes = None if args.batch_sizes is None else tuple(args.batch_sizes)
    if args.dry_run:
        try:
            plan = build_dry_run_plan(
                mode=args.mode,
                fixture=args.fixture,
                batch_sizes=batch_sizes,
                order=order,
                synthetic=args.synthetic,
                warmup=args.warmup,
                repeats=args.repeats,
                memory_cap_bytes=args.memory_cap_bytes,
            )
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(plan, indent=2))
        return 0

    try:
        payload = run_benchmark(
            mode=args.mode,
            fixture=args.fixture,
            batch_sizes=batch_sizes,
            order=order,
            model_dir=args.model_dir,
            synthetic=args.synthetic,
            warmup=args.warmup,
            repeats=args.repeats,
            memory_cap_bytes=args.memory_cap_bytes,
            output_path=args.output,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
