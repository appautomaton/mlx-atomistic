"""Conformer ranking and L-BFGS relaxation demo using MLX AceFF-2.0 / TensorNet2.

Uses the freshly imported 22-atom ``alanine-dipeptide-implicit`` fixture (verifying
that ``CA`` imports as ``"C"``) with pure-NumPy Rodrigues ``(phi, psi)`` twists,
optional ``ejm_31`` ligand twists, Kabsch RMSD, initial vs relaxed ranking, and
separate MLX and optimizer timings. FIRE can finish an early L-BFGS stop.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

# Default to strict IEEE FP32 on Apple M5 NAX GPUs before MLX initializes.
if __name__ == "__main__":
    os.environ.setdefault("MLX_ENABLE_TF32", "0")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from mlx_atomistic.minimize import minimize_energy  # noqa: E402
from mlx_atomistic.mlip_weights import load_mlip_safetensors_package  # noqa: E402
from mlx_atomistic.prep import import_amber_prmtop  # noqa: E402
from mlx_atomistic.tensornet2 import (  # noqa: E402
    AceFFForceTerm,
    TensorNet2Config,
    TensorNet2Weights,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ALANINE_PRMTOP = REPO_ROOT / "tests" / "fixtures" / "amber" / "alanine-dipeptide-implicit.prmtop"
ALANINE_INPCRD = REPO_ROOT / "tests" / "fixtures" / "amber" / "alanine-dipeptide-implicit.inpcrd"
EJM31_JSON = REPO_ROOT / "tests" / "fixtures" / "mlip" / "ejm_31.json"
DEFAULT_ACEFF2_DIR = REPO_ROOT / "results" / "models" / "aceff_2_0" / "mlx-fp32"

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

# Standard backbone conformer seeds: (label, phi_deg, psi_deg)
ALANINE_CONFORMER_SEEDS: tuple[tuple[str, float, float], ...] = (
    ("c7_eq", -82.0, 79.0),
    ("alpha_r", -60.0, -45.0),
    ("beta_ext", -139.0, 135.0),
    ("ppii", -75.0, 145.0),
    ("alpha_l", 60.0, 45.0),
)


def _downstream_atoms(n_atoms: int, bonds: np.ndarray, anchor: int, pivot: int) -> np.ndarray:
    """Return atom indices reachable from ``pivot`` without crossing ``(anchor, pivot)``."""

    adj: dict[int, list[int]] = defaultdict(list)
    for a, b in bonds:
        ia, ib = int(a), int(b)
        if (ia == anchor and ib == pivot) or (ia == pivot and ib == anchor):
            continue
        adj[ia].append(ib)
        adj[ib].append(ia)

    visited = {pivot}
    queue = deque([pivot])
    while queue:
        node = queue.popleft()
        for nbr in adj[node]:
            if nbr not in visited:
                visited.add(nbr)
                queue.append(nbr)
    if anchor in visited:
        raise ValueError(f"Bond ({anchor}, {pivot}) belongs to a ring; cannot rigidly twist")
    visited.discard(pivot)
    return np.asarray(sorted(visited), dtype=np.int64)


def _rodrigues_rotate(
    points: np.ndarray, origin: np.ndarray, axis: np.ndarray, angle_rad: float
) -> np.ndarray:
    """Rotate ``points`` around the axis through ``origin`` using Rodrigues' formula."""

    k = axis / np.linalg.norm(axis)
    v = points - origin
    cos_a = float(np.cos(angle_rad))
    sin_a = float(np.sin(angle_rad))
    cross = np.cross(k, v)
    dot = np.sum(v * k, axis=-1, keepdims=True)
    rotated = v * cos_a + cross * sin_a + k * dot * (1.0 - cos_a)
    return origin + rotated


def _dihedral_rad(pos: np.ndarray, i: int, j: int, k: int, l_idx: int) -> float:
    b0 = pos[i] - pos[j]
    b1 = pos[k] - pos[j]
    b2 = pos[l_idx] - pos[k]
    b1_u = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    x = np.dot(v, w)
    y = np.dot(np.cross(b1_u, v), w)
    return float(np.arctan2(y, x))


def set_dihedral(
    pos: np.ndarray,
    bonds: np.ndarray,
    i: int,
    j: int,
    k: int,
    l_idx: int,
    target_deg: float,
) -> np.ndarray:
    """Set dihedral ``(i, j, k, l)`` to ``target_deg`` using a pure-NumPy Rodrigues twist."""

    out = pos.copy()
    current = _dihedral_rad(out, i, j, k, l_idx)
    delta = np.deg2rad(target_deg) - current
    moving = _downstream_atoms(out.shape[0], bonds, j, k)
    out[moving] = _rodrigues_rotate(out[moving], out[j], out[k] - out[j], delta)
    return out


def kabsch_rmsd(pos_a: np.ndarray, pos_b: np.ndarray) -> float:
    """Compute optimal superposition RMSD between two ``(N, 3)`` geometries."""

    a = pos_a - np.mean(pos_a, axis=0, keepdims=True)
    b = pos_b - np.mean(pos_b, axis=0, keepdims=True)
    cov = a.T @ b
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    corr = np.diag([1.0, 1.0, d])
    rot = vt.T @ corr @ u.T
    aligned = a @ rot.T
    return float(np.sqrt(np.mean(np.sum((aligned - b) ** 2, axis=-1))))


class _TimedAceFFForceTerm(AceFFForceTerm):
    """Nonperiodic ``AceFFForceTerm`` subclass tracking MLX eval time separately from SciPy."""

    def __init__(
        self,
        weights: TensorNet2Weights,
        config: TensorNet2Config,
        atomic_numbers: np.ndarray,
        total_charge: float = 0.0,
        name: str = "aceff2",
    ) -> None:
        super().__init__(
            weights,
            config,
            atomic_numbers.astype(np.int32),
            total_charge=total_charge,
            coulomb_cutoff=None,
            remove_ref_energy=True,
            name=name,
        )
        self.eval_count = 0
        self.mlx_eval_s = 0.0

    def reset_timers(self) -> None:
        self.eval_count = 0
        self.mlx_eval_s = 0.0

    def energy_forces(
        self, positions: mx.array, cell: Any = None, pairs: Any = None
    ) -> tuple[mx.array, mx.array]:
        t0 = time.perf_counter()
        energy, forces = super().energy_forces(positions, cell=cell, pairs=pairs)
        mx.eval(energy, forces)
        self.mlx_eval_s += time.perf_counter() - t0
        self.eval_count += 1
        return energy, forces


def _load_alanine_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    ps = import_amber_prmtop(prmtop_path=ALANINE_PRMTOP, coords_path=ALANINE_INPCRD)
    ca_idx = list(ps.atom_names).index("CA")
    ca_symbol = ps.symbols[ca_idx]
    if ca_symbol != "C":
        raise RuntimeError(f"Expected alanine CA to import as 'C', got {ca_symbol!r}")
    z = np.asarray([SYMBOL_TO_Z[s] for s in ps.symbols], dtype=np.int64)
    pos = np.asarray(ps.positions, dtype=np.float64)
    bonds = np.asarray(ps.bonds, dtype=np.int64)
    return z, pos, bonds, list(ps.symbols)


def _load_ejm31_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = json.loads(EJM31_JSON.read_text(encoding="utf-8"))
    z = np.asarray(data["atomic_numbers"], dtype=np.int64)
    pos = np.asarray(data["positions_angstrom"], dtype=np.float64)
    bonds = np.asarray([[b[0], b[1]] for b in data["bonds"]], dtype=np.int64)
    return z, pos, bonds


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


def _rank_map(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    ordered = sorted(rows, key=lambda r: r[key])
    return {r["label"]: idx + 1 for idx, r in enumerate(ordered)}


def _finish_with_fire(
    term: AceFFForceTerm, positions: np.ndarray, remaining: int, tolerance: float
) -> tuple[np.ndarray, float, float, int]:
    """Refine a stalled FP32 energy line search using FIRE and the original force target.

    Use unit fictitious masses and reduced time units. FIRE (Bitzek et al.,
    doi:10.1103/PhysRevLett.97.170201) follows forces without resolving small
    differences between rounded energies. The step count has no physical
    time interpretation.
    """

    x = positions.copy()
    velocity = np.zeros_like(x)
    dt, mixing, downhill = 0.02, 0.1, 0
    for step in range(remaining + 1):
        energy, forces = term.energy_forces(mx.array(x, dtype=mx.float32))
        force = np.asarray(forces, dtype=np.float64)
        max_force = float(np.max(np.abs(force)))
        if not np.isfinite(max_force):
            raise FloatingPointError("Non-finite force in FIRE refinement")
        if max_force <= tolerance or step == remaining:
            return x.astype(np.float32), float(energy.item()), max_force, step
        if np.sum(force * velocity) > 0.0:
            downhill += 1
            speed = np.linalg.norm(velocity)
            velocity = (1 - mixing) * velocity + mixing * speed * force / np.linalg.norm(force)
            if downhill > 5:
                dt = min(dt * 1.1, 0.1)
                mixing *= 0.99
        else:
            velocity.fill(0)
            dt *= 0.5
            mixing, downhill = 0.1, 0
        velocity += dt * force
        x += dt * velocity
    raise ValueError("FIRE requires a nonnegative step budget")


def run_conformer_demo(
    *,
    system: str = "alanine",
    model_dir: Path | None = None,
    synthetic: bool = False,
    max_steps: int = 500,
    force_tolerance: float = 1e-2,
) -> dict[str, Any]:
    """Run conformer twisting, L-BFGS relaxation, and Kabsch RMSD ranking."""

    weights, cfg = _build_bundle(model_dir, synthetic=synthetic)
    if system == "alanine":
        z, base_pos, bonds, symbols = _load_alanine_fixture()
        conformers = [
            (
                label,
                set_dihedral(
                    set_dihedral(base_pos, bonds, 4, 6, 8, 14, phi),
                    bonds,
                    6,
                    8,
                    14,
                    16,
                    psi,
                ),
            )
            for label, phi, psi in ALANINE_CONFORMER_SEEDS
        ]
        ca_check = symbols[8]
    elif system == "ejm_31":
        z, base_pos, bonds = _load_ejm31_fixture()
        # Amide-adjacent rotatable bonds in ejm_31 (indices verified from SDF bond table)
        conformers = [
            ("native", base_pos.copy()),
            ("twist_p60", set_dihedral(base_pos, bonds, 2, 3, 7, 8, 60.0)),
            ("twist_m60", set_dihedral(base_pos, bonds, 2, 3, 7, 8, -60.0)),
            ("twist_180", set_dihedral(base_pos, bonds, 2, 3, 7, 8, 180.0)),
        ]
        ca_check = None
    else:
        raise ValueError(f"Unsupported system {system!r}; expected 'alanine' or 'ejm_31'")

    term = _TimedAceFFForceTerm(weights, cfg, z, total_charge=0.0)
    rows: list[dict[str, Any]] = []
    for label, pos0 in conformers:
        term.reset_timers()
        e0, _ = term.energy_forces(mx.array(pos0.astype(np.float32)))
        e_init = float(e0.item())

        term.reset_timers()
        t_total_0 = time.perf_counter()
        result = minimize_energy(
            mx.array(pos0.astype(np.float32)),
            term,
            cell=None,
            method="l-bfgs",
            max_steps=max_steps,
            force_tolerance=force_tolerance,
        )
        pos_final = np.asarray(result.positions, dtype=np.float64)
        e_final = float(result.energy.item())
        max_force = float(result.max_force_history[-1].item())
        reason = result.convergence_reason
        fire_steps = 0
        if reason == "optimizer_success" and result.steps < max_steps and not result.converged:
            pos_final, e_final, max_force, fire_steps = _finish_with_fire(
                term, pos_final, max_steps - result.steps, force_tolerance
            )
            reason = "force_tolerance" if max_force <= force_tolerance else "max_steps"
        total_wall_s = time.perf_counter() - t_total_0
        rows.append(
            {
                "label": label,
                "initial_energy_ev": e_init,
                "final_energy_ev": e_final,
                "delta_energy_ev": e_final - e_init,
                "kabsch_rmsd_angstrom": kabsch_rmsd(pos0, pos_final),
                "steps": int(result.steps) + fire_steps,
                "lbfgs_steps": int(result.steps),
                "lbfgs_stop_reason": result.convergence_reason,
                "fire_steps": fire_steps,
                "converged": max_force <= force_tolerance,
                "convergence_reason": reason,
                "max_force_component_ev_angstrom": max_force,
                "final_positions_angstrom": pos_final.tolist(),
                "eval_count": int(term.eval_count),
                "mlx_eval_ms": term.mlx_eval_s * 1000.0,
                "optimizer_overhead_ms": max(0.0, (total_wall_s - term.mlx_eval_s) * 1000.0),
                "total_wall_ms": total_wall_s * 1000.0,
            }
        )

    init_rank = _rank_map(rows, "initial_energy_ev")
    # An unfinished relaxation cannot establish a minimum or outrank one.
    final_rank = _rank_map([row for row in rows if row["converged"]], "final_energy_ev")
    for row in rows:
        row["initial_rank"] = init_rank[row["label"]]
        row["final_rank"] = final_rank.get(row["label"])

    return {
        "system": system,
        "atom_count": int(z.shape[0]),
        "atomic_numbers": z.tolist(),
        "max_steps": max_steps,
        "force_tolerance_ev_angstrom": force_tolerance,
        "converged_count": len(final_rank),
        "device": str(mx.default_device()),
        "ca_symbol": ca_check,
        "synthetic_weights": synthetic,
        "coulomb_mode": "gas_phase_all_to_all",
        "remove_ref_energy": True,
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32"),
        "model_dir": (
            None if synthetic else str(DEFAULT_ACEFF2_DIR if model_dir is None else model_dir)
        ),
        "conformers": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AceFF-2.0 conformer ranking and L-BFGS demo.")
    parser.add_argument("--system", choices=("alanine", "ejm_31"), default="alanine")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument(
        "--synthetic", action="store_true", help="Use tiny synthetic weights (no download)."
    )
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--force-tolerance", type=float, default=1e-2)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    payload = run_conformer_demo(
        system=args.system,
        model_dir=args.model_dir,
        synthetic=args.synthetic,
        max_steps=args.max_steps,
        force_tolerance=args.force_tolerance,
    )
    rendered = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
