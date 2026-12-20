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
import resource
import statistics
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic.benchmarks.dft_runtime_contract import collect_host_provenance
from mlx_atomistic.benchmarks.schema import normalize_benchmark_payload
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.prep import import_amber_prmtop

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
    if name == "toluene":
        data = json.loads((FIXTURE_DIR / "toluene.json").read_text(encoding="utf-8"))
        return (
            np.asarray(data["atomic_numbers"], dtype=np.int64),
            np.asarray(data["positions_angstrom"], dtype=np.float64),
            float(data["charge"]),
        )
    if name == "ejm_31":
        data = json.loads((FIXTURE_DIR / "ejm_31.json").read_text(encoding="utf-8"))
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    z_all = np.tile(z, batch_size)
    pos_chunks = []
    batch_chunks = []
    for b in range(batch_size):
        jitter = rng.normal(0.0, 0.02, size=pos.shape) if b > 0 else 0.0
        pos_chunks.append(pos + jitter)
        batch_chunks.append(np.full((z.shape[0],), b, dtype=np.int64))
    pos_all = np.concatenate(pos_chunks, axis=0)
    batch_all = np.concatenate(batch_chunks, axis=0)
    q_all = np.full((batch_size,), charge, dtype=np.float64)
    return z_all, pos_all, batch_all, q_all


def _build_model(model_dir: Path | None, synthetic: bool) -> Any:
    if synthetic:
        from mlx_atomistic.tensornet2 import TensorNet2Model

        from tests.helpers.tensornet2_numpy_oracle import make_synthetic_tensornet2_fixture

        cfg, sd = make_synthetic_tensornet2_fixture(seed=0, coulomb_cutoff=None, scale=0.05)
        return TensorNet2Model.from_state_dict(config=cfg, state_dict=sd)

    from mlx_atomistic.mlip_weights import load_aceff2_mlx_dir

    target = DEFAULT_ACEFF2_DIR if model_dir is None else model_dir
    model, _, _ = load_aceff2_mlx_dir(target, coulomb_cutoff=None, remove_ref_energy=True)
    return model


def _measure_graph_build_ms(pos: np.ndarray, batch: np.ndarray, cutoff: float = 5.0) -> float:
    t0 = time.perf_counter()
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    same_mol = batch[:, None] == batch[None, :]
    mask = same_mol & (dist < cutoff)
    _ = np.nonzero(mask)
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
        "mean_ms": float(statistics.fmean(samples)),
        "min_ms": float(min(samples)),
        "max_ms": float(max(samples)),
    }


class _SingleForceTerm:
    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False

    def __init__(self, model: Any, z_mx: mx.array, batch_mx: mx.array, q_mx: mx.array) -> None:
        self.model = model
        self.name = "aceff2"
        self._z = z_mx
        self._batch = batch_mx
        self._q = q_mx

    def energy_forces(
        self, positions: mx.array, cell: Any = None, pairs: Any = None
    ) -> tuple[mx.array, mx.array]:
        del cell, pairs

        def _fn(p: mx.array) -> mx.array:
            return mx.sum(self.model(self._z, p, batch=self._batch, q=self._q))

        e, g = mx.value_and_grad(_fn)(positions)
        f = -g
        mx.eval(e, f)
        return e, f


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

    model = _build_model(model_dir, synthetic=synthetic)
    z1, pos1, charge = _load_fixture_geometry(fixture)
    z_np, pos_np, batch_np, q_np = _tile_batch(z1, pos1, charge, batch_size)
    z_mx = mx.array(z_np.astype(np.int32))
    pos_mx = mx.array(pos_np.astype(np.float32))
    batch_mx = mx.array(batch_np.astype(np.int32))
    q_mx = mx.array(q_np.astype(np.float32))

    def _energy_only(p: mx.array) -> mx.array:
        return mx.sum(model(z_mx, p, batch=batch_mx, q=q_mx))

    e_and_g = mx.value_and_grad(_energy_only)

    # Cold first call (includes compilation/kernel setup)
    t_cold = time.perf_counter()
    e_cold, g_cold = e_and_g(pos_mx)
    mx.eval(e_cold, g_cold)
    cold_first_call_ms = (time.perf_counter() - t_cold) * 1000.0

    for _ in range(warmup):
        ew = _energy_only(pos_mx)
        mx.eval(ew)
        e_w, g_w = e_and_g(pos_mx)
        mx.eval(e_w, g_w)

    graph_build_samples = [_measure_graph_build_ms(pos_np, batch_np) for _ in range(repeats)]

    fwd_samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        e_out = _energy_only(pos_mx)
        mx.eval(e_out)
        fwd_samples.append((time.perf_counter() - t0) * 1000.0)

    ff_samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        e_out, g_out = e_and_g(pos_mx)
        mx.eval(e_out, g_out)
        ff_samples.append((time.perf_counter() - t0) * 1000.0)

    # Single L-BFGS minimize step on batch=1 (avoid huge multi-mol minimize overhead on batch=32)
    term = _SingleForceTerm(model, z_mx, batch_mx, q_mx)
    t_min = time.perf_counter()
    min_res = minimize_energy(
        pos_mx, term, cell=None, method="l-bfgs", max_steps=1, force_tolerance=1e-6
    )
    minimize_step_ms = (time.perf_counter() - t_min) * 1000.0

    ru_maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_mem = _peak_mlx_memory_bytes()
    finite = bool(np.isfinite(float(e_cold.item())) and np.isfinite(float(min_res.energy.item())))

    return {
        "device": device_name,
        "fixture": fixture,
        "batch_size": batch_size,
        "atom_count": int(z_np.shape[0]),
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

    host = collect_host_provenance()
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
            "protocol": "ABBA_serialized",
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
            "mlx_version": getattr(mx, "__version__", None),
            "precision": "float32",
            "coulomb_mode": "gas_phase_all_to_all",
            "remove_ref_energy": True,
        },
        atom_count=cases[0]["atom_count"] if cases else None,
        evaluation_count=repeats,
        command="uv run python scripts/benchmark_aceff2.py",
        raw_output_path=target_out,
    )
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serialized ABBA AceFF-2.0 MLX benchmark.")
    parser.add_argument("--fixture", choices=("toluene", "alanine", "ejm_31"), default="toluene")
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
