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
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "benchmarks"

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


def _build_bundle(
    model_dir: Path | None, synthetic: bool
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
    cfg = TensorNet2Config.from_mapping(pkg.config)
    return TensorNet2Weights.from_state_dict(pkg.weights, cfg), cfg


def _measure_graph_build_ms(positions: mx.array, mask: mx.array, cfg: TensorNet2Config) -> float:
    """Time the same dense MLX geometry as the model, including synchronization."""

    t0 = time.perf_counter()
    geometry = _pairwise_geometry(positions, mask, cfg.cutoff_lower, cfg.cutoff_upper)
    mx.eval(*geometry)
    return (time.perf_counter() - t0) * 1000.0


def _peak_mlx_memory_bytes() -> int | None:
    getter = getattr(mx, "get_peak_memory", None)
    if callable(getter):
        return int(getter())
    return None


def _reset_mlx_peak_memory() -> None:
    reset = getattr(mx, "reset_peak_memory", None)
    if callable(reset):
        reset()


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
) -> dict[str, Any]:
    device = mx.cpu if device_name == "cpu" else mx.gpu
    mx.set_default_device(device)
    _reset_mlx_peak_memory()

    weights, cfg = _build_bundle(model_dir, synthetic=synthetic)
    z1, pos1, charge = _load_fixture_geometry(fixture)
    z_np, pos_np, q_np = _tile_batch(z1, pos1, charge, batch_size)
    z_mx = mx.array(z_np.astype(np.int32))
    pos_mx = mx.array(pos_np.astype(np.float32))
    q_mx = mx.array(q_np.astype(np.float32))

    # Cold first call (includes compilation/kernel setup)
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

    mask = mx.ones(z_mx.shape, dtype=mx.bool_)
    mx.eval(mask)
    graph_build_samples = [_measure_graph_build_ms(pos_mx, mask, cfg) for _ in range(repeats)]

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
        t_min = time.perf_counter()
        min_res = minimize_energy(
            mx.array(pos1.astype(np.float32)),
            term,
            cell=None,
            method="l-bfgs",
            max_steps=1,
            force_tolerance=1e-6,
        )
        minimize_step_ms = (time.perf_counter() - t_min) * 1000.0
        min_finite = bool(np.isfinite(float(min_res.energy.item())))

    if mx.default_device() != device:
        raise RuntimeError(f"Device changed during {device_name} timing: {mx.default_device()}")
    ru_maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "linux":
        ru_maxrss *= 1024
    peak_mem = _peak_mlx_memory_bytes()
    e_cold_arr = np.asarray(out_cold.total_energy_f64(), dtype=np.float64)
    finite = bool(np.all(np.isfinite(e_cold_arr)) and np.all(np.isfinite(np.asarray(f_cold))))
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
        "mlx_peak_memory_bytes": peak_mem,
        "ru_maxrss_bytes": ru_maxrss,
        "finite": finite,
    }


def run_benchmark(
    *,
    fixture: str = "toluene",
    batch_sizes: tuple[int, ...] = (1, 32),
    order: tuple[str, ...] = ABBA_ORDER,
    model_dir: Path | None = None,
    synthetic: bool = False,
    warmup: int = 2,
    repeats: int = 5,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run serialized ABBA AceFF-2.0 CPU vs Metal benchmark and return normalized payload."""

    if not batch_sizes or min(batch_sizes) < 1 or not order or repeats < 1 or warmup < 0:
        raise ValueError("Specify positive batch sizes and repeats, devices and nonnegative warmup")
    if "gpu" in order and os.environ.get("MLX_ATOMISTIC_DEVICE") == "cpu":
        raise ValueError("Unset MLX_ATOMISTIC_DEVICE=cpu or run with --devices cpu")
    host = collect_host_provenance()
    identity = {}
    if not synthetic:
        package = load_mlip_safetensors_package(model_dir or DEFAULT_ACEFF2_DIR)
        identity = {
            "source_sha256": package.manifest["identity"]["source_sha256"],
            "model_sha256": next(
                entry["sha256"]
                for entry in package.manifest["files"]
                if entry["path"] == "model.safetensors"
            ),
        }
        del package
    cases: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        for slot_idx, device_name in enumerate(order):
            row = _run_slot(
                device_name=device_name,
                model_dir=model_dir,
                synthetic=synthetic,
                fixture=fixture,
                batch_size=batch_size,
                warmup=warmup,
                repeats=repeats,
            )
            row["abba_slot"] = slot_idx
            cases.append(row)

    target_out = (
        DEFAULT_OUTPUT_DIR / f"aceff2_{fixture}.json" if output_path is None else output_path
    )
    payload = normalize_benchmark_payload(
        {
            "protocol": "ABBA_serialized" if order == ABBA_ORDER else "serial",
            "timing_unit": "ms",
            "warmup": warmup,
            "repeats": repeats,
            "abba_order": list(order),
            "batch_sizes": list(batch_sizes),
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
        evaluation_count=repeats,
        command=(
            f"uv run python scripts/benchmark_aceff2.py --fixture {fixture}"
            f" --batch-sizes {' '.join(map(str, batch_sizes))}"
            f" --warmup {warmup} --repeats {repeats}"
            + (" --devices cpu" if order == ("cpu",) else "")
            + (" --synthetic" if synthetic else "")
            + (f" --model-dir {model_dir}" if model_dir else "")
        ),
        raw_output_path=target_out,
    )
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serialized ABBA AceFF-2.0 MLX benchmark.")
    parser.add_argument(
        "--fixture",
        choices=("toluene", "alanine", "ejm_31", "acetate", "methylammonium"),
        default="toluene",
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32])
    parser.add_argument(
        "--devices",
        choices=("abba", "cpu"),
        default="abba",
        help="Run full ABBA (cpu,gpu,gpu,cpu) or CPU-only dry run.",
    )
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    order = ABBA_ORDER if args.devices == "abba" else ("cpu",)
    payload = run_benchmark(
        fixture=args.fixture,
        batch_sizes=tuple(args.batch_sizes),
        order=order,
        model_dir=args.model_dir,
        synthetic=args.synthetic,
        warmup=args.warmup,
        repeats=args.repeats,
        output_path=args.output,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
