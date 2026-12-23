#!/usr/bin/env python3
"""Standalone pure-MLX alanine dipeptide enhanced-sampling runner.

Generates a SHA-256 verified enhanced-sampling artifact bundle containing:
1. Unbiased contrast NVT trajectory (``unbiased_trajectory.npz``).
2. 2D ``(phi, psi)`` umbrella sampling + MBAR PMF (``umbrella_pmf.npz``).
3. 2D ``(phi, psi)`` Well-Tempered Metadynamics run (``metadynamics.npz``).
4. Optional solute observables and analysis diagnostics (``analysis.npz``).
   With ``--solvent obc2``, solute energy is the implicit-solvent effective
   potential (``solute_energy_basis="obc2_effective"``). With
   ``--solvent explicit``, solute energy is the intramolecular vacuum solute
   potential (``solute_energy_basis="vacuum_intramolecular"``), so
   ``minus_ts_kj_mol`` bundles solvation enthalpy with ``-T Delta S``.
5. Bundle manifest with self-consistency diagnostics (``manifest.json``).
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling import (
    DihedralCV,
    PeriodicTorsionBiasPotential,
    WellTemperedMetadynamicsBias,
    bin_expectation_2d_from_mbar,
    circular_statistical_inefficiency,
    evaluate_umbrella_bias_matrix,
    metadynamics_time_sliced_convergence,
    pmf_2d_from_mbar,
    run_umbrella_window,
    simulate_metadynamics_nvt,
    solve_mbar,
    tiwary_parrinello_reweight,
    verify_enhanced_sampling_bundle,
    wrap_periodic_angle,
    write_enhanced_sampling_bundle,
)
from mlx_atomistic.force_evaluation import ForceTerm, _energy_forces_from_terms
from mlx_atomistic.initialize import thermal_velocities
from mlx_atomistic.md import LangevinThermostat, SimulationConfig, simulate_nvt
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.runner import configure_prepared_pme
from mlx_atomistic.prep.topology_import import import_amber_prmtop
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K, DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL

REPO_ROOT = Path(__file__).resolve().parents[1]
AMBER_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "amber"
PHI_PSI_ATOMS = [[4, 6, 8, 14], [6, 8, 14, 16]]
SOLUTE_ATOM_COUNT = 22


@dataclass(frozen=True)
class PresetConfig:
    """Protocol parameters for one alanine dipeptide runner preset."""

    name: str
    temperature_k: float
    dt_ps: float
    friction_per_ps: float
    unbiased_steps: int
    unbiased_sample_interval: int
    umbrella_grid: int
    umbrella_k_kj_mol: float
    umbrella_warmin_steps: int
    umbrella_eq_steps: int
    umbrella_prod_steps: int
    umbrella_sample_interval: int
    pmf_bins: int
    metad_steps: int
    metad_height_kj_mol: float
    metad_sigma_rad: float
    metad_bias_factor: float
    metad_pace: int
    metad_grid_width: int
    metad_sample_interval: int
    metad_snapshot_interval: int


PRESETS: dict[str, PresetConfig] = {
    "smoke": PresetConfig(
        name="smoke",
        temperature_k=300.0,
        dt_ps=0.002,
        friction_per_ps=2.0,
        unbiased_steps=500,
        unbiased_sample_interval=5,
        umbrella_grid=6,
        umbrella_k_kj_mol=30.0,
        umbrella_warmin_steps=50,
        umbrella_eq_steps=100,
        umbrella_prod_steps=200,
        umbrella_sample_interval=5,
        pmf_bins=18,
        metad_steps=3000,
        metad_height_kj_mol=1.5,
        metad_sigma_rad=0.35,
        metad_bias_factor=6.0,
        metad_pace=25,
        metad_grid_width=64,
        metad_sample_interval=10,
        metad_snapshot_interval=250,
    ),
    "production": PresetConfig(
        name="production",
        temperature_k=300.0,
        dt_ps=0.002,
        friction_per_ps=1.0,
        unbiased_steps=500_000,
        unbiased_sample_interval=100,
        umbrella_grid=12,
        umbrella_k_kj_mol=40.0,
        umbrella_warmin_steps=2_500,
        umbrella_eq_steps=25_000,
        umbrella_prod_steps=100_000,
        umbrella_sample_interval=50,
        pmf_bins=36,
        metad_steps=2_500_000,
        metad_height_kj_mol=1.2,
        metad_sigma_rad=0.30,
        metad_bias_factor=8.0,
        metad_pace=250,
        metad_grid_width=72,
        metad_sample_interval=100,
        metad_snapshot_interval=25_000,
    ),
}


def _sim_config(
    preset: PresetConfig,
    *,
    steps: int,
    sample_interval: int,
    diagnostic_interval: int,
    compile_force_evaluator: bool,
    retain_sampled_frames: bool,
) -> SimulationConfig:
    return SimulationConfig(
        dt=preset.dt_ps,
        steps=steps,
        sample_interval=sample_interval,
        diagnostic_interval=diagnostic_interval,
        compile_force_evaluator=compile_force_evaluator,
        retain_sampled_frames=retain_sampled_frames,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )


def _load_system(solvent: str):
    if solvent == "obc2":
        prmtop = AMBER_FIXTURES / "alanine-dipeptide-implicit.prmtop"
        inpcrd = AMBER_FIXTURES / "alanine-dipeptide-implicit.inpcrd"
        prepared = import_amber_prmtop(
            prmtop_path=prmtop,
            coords_path=inpcrd,
            implicit_solvent="obc2",
        )
        compile_ok = False
        cutoff = None
    elif solvent == "explicit":
        prmtop = AMBER_FIXTURES / "alanine-dipeptide-explicit.prmtop"
        inpcrd = AMBER_FIXTURES / "alanine-dipeptide-explicit.inpcrd"
        prepared = configure_prepared_pme(
            import_amber_prmtop(prmtop_path=prmtop, coords_path=inpcrd),
            cutoff=9.0,
            alpha=0.34,
            grid_shape=(32, 32, 32),
            interpolation_order=4,
        )
        compile_ok = True
        cutoff = 9.0
    else:
        msg = f"unsupported solvent {solvent!r}, expected 'obc2' or 'explicit'"
        raise ValueError(msg)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_prepared_system(prepared, Path(tmpdir))
        artifact = load_prepared_mlx_artifact(Path(tmpdir), require_production=True)
        system, terms, constraints = build_mlx_system_from_artifact(artifact)
    return prepared, system, terms, constraints, compile_ok, cutoff


def _load_solute_energy_terms(
    solvent: str,
    full_terms: Sequence[ForceTerm],
) -> tuple[ForceTerm, ...]:
    """Return force terms that evaluate the 22-atom solute potential energy."""

    if solvent == "obc2":
        return tuple(full_terms)
    prmtop = AMBER_FIXTURES / "alanine-dipeptide-implicit.prmtop"
    inpcrd = AMBER_FIXTURES / "alanine-dipeptide-implicit.inpcrd"
    prepared = import_amber_prmtop(
        prmtop_path=prmtop,
        coords_path=inpcrd,
        implicit_solvent=None,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        save_prepared_system(prepared, Path(tmpdir))
        artifact = load_prepared_mlx_artifact(Path(tmpdir), require_production=True)
        _, solute_terms, _ = build_mlx_system_from_artifact(artifact)
    return tuple(solute_terms)


def _unwrap_solute_positions(
    positions_batch: mx.array | np.ndarray,
    cell: Cell | None,
    *,
    solute_atom_count: int = SOLUTE_ATOM_COUNT,
) -> np.ndarray:
    """Slice and unwrap solute coordinates so molecules stay intact across PBC."""

    solute = mx.array(positions_batch[:, :solute_atom_count, :], dtype=mx.float32)
    if int(solute.shape[0]) == 0:
        return np.empty((0, solute_atom_count, 3), dtype=np.float32)
    if cell is None:
        return np.asarray(solute, dtype=np.float32)

    anchor = solute[:, 0:1, :]
    delta = cell.minimum_image(solute - anchor)
    unwrapped = anchor + delta
    return np.asarray(unwrapped, dtype=np.float32)


def _evaluate_solute_potential_energies(
    solute_positions: np.ndarray,
    solute_terms: Sequence[ForceTerm],
) -> np.ndarray:
    """Evaluate 22-atom solute potential energies in kJ/mol on CPU."""

    n_frames = int(solute_positions.shape[0])
    energies = np.empty(n_frames, dtype=np.float64)
    with mx.stream(mx.cpu):
        for frame_idx in range(n_frames):
            frame_mx = mx.array(solute_positions[frame_idx], dtype=mx.float32)
            energy, _ = _energy_forces_from_terms(frame_mx, solute_terms, cell=None, pairs=None)
            energies[frame_idx] = float(energy)
    return energies


def _make_neighbor_manager(system, terms, cutoff: float | None) -> NeighborListManager | None:
    if cutoff is None:
        return None
    (nb_term,) = [term for term in terms if term.name == "nonbonded"]
    return NeighborListManager(
        system.cell,
        cutoff=cutoff,
        skin=1.0,
        backend="mlx_interaction32",
        interaction32_exclusion_pairs=nb_term._aligned_lj_exclusion_pairs,
        interaction32_one_four_pairs=nb_term._aligned_lj_one_four_pairs,
    )


def _torus_distance(a: np.ndarray, b: np.ndarray) -> float:
    delta = np.asarray(wrap_periodic_angle(a - b), dtype=np.float64)
    return float(np.linalg.norm(delta))


def _consistency_diagnostics(
    umbrella_pmf,
    metad_bias: WellTemperedMetadynamicsBias,
    metad_fe_grid: np.ndarray,
) -> dict[str, float | int | list[float] | None]:
    phi_grid, psi_grid = np.meshgrid(
        umbrella_pmf.phi_centers,
        umbrella_pmf.psi_centers,
        indexing="ij",
    )
    query_pts = np.stack([phi_grid, psi_grid], axis=-1)
    metad_bias_at_bins = metad_bias.evaluate_bias_from_cv(query_pts)
    if math.isfinite(metad_bias.bias_factor):
        scale = -metad_bias.bias_factor / (metad_bias.bias_factor - 1.0)
    else:
        scale = -1.0
    metad_fe_at_bins = scale * metad_bias_at_bins
    metad_fe_at_bins -= float(np.min(metad_fe_at_bins))

    mbar_fe = umbrella_pmf.free_energy
    occupied = np.isfinite(mbar_fe)
    low_energy = occupied & (mbar_fe < 25.0)
    occ_count = int(np.sum(occupied))
    low_count = int(np.sum(low_energy))
    if occ_count == 0:
        return {
            "occupied_bin_count": 0,
            "low_energy_bin_count": 0,
            "correlation": None,
            "mean_aligned_rmse_kj_mol": None,
            "global_basin_distance_rad": None,
            "mbar_global_basin_rad": None,
            "metad_global_basin_rad": None,
        }

    corr: float | None = None
    rmse: float | None = None
    if low_count >= 3:
        x = mbar_fe[low_energy]
        y = metad_fe_at_bins[low_energy]
        if float(np.std(x)) > 0.0 and float(np.std(y)) > 0.0:
            corr = float(np.corrcoef(x, y)[0, 1])
        x_centered = x - float(np.mean(x))
        y_centered = y - float(np.mean(y))
        rmse = float(np.sqrt(np.mean((x_centered - y_centered) ** 2)))

    safe_mbar = np.where(occupied, mbar_fe, np.inf)
    mbar_min_idx = np.unravel_index(int(np.argmin(safe_mbar)), mbar_fe.shape)
    mbar_min_coord = np.asarray(
        [umbrella_pmf.phi_centers[mbar_min_idx[0]], umbrella_pmf.psi_centers[mbar_min_idx[1]]],
        dtype=np.float64,
    )
    metad_min_idx = np.unravel_index(int(np.argmin(metad_fe_grid)), metad_fe_grid.shape)
    metad_centers = metad_bias.grid_centers
    metad_min_coord = np.asarray(
        [metad_centers[0][metad_min_idx[0]], metad_centers[1][metad_min_idx[1]]],
        dtype=np.float64,
    )
    basin_dist = _torus_distance(mbar_min_coord, metad_min_coord)
    return {
        "occupied_bin_count": occ_count,
        "low_energy_bin_count": low_count,
        "correlation": corr,
        "mean_aligned_rmse_kj_mol": rmse,
        "global_basin_distance_rad": basin_dist,
        "mbar_global_basin_rad": [float(mbar_min_coord[0]), float(mbar_min_coord[1])],
        "metad_global_basin_rad": [float(metad_min_coord[0]), float(metad_min_coord[1])],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the alanine dipeptide enhanced-sampling bundle pipeline.",
    )
    parser.add_argument(
        "--solvent",
        choices=("obc2", "explicit"),
        default="obc2",
        help="Solvent model (default: obc2).",
    )
    parser.add_argument(
        "--preset",
        choices=("smoke", "production"),
        default="smoke",
        help="Execution preset (default: smoke).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for the enhanced-sampling artifact bundle.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Base RNG seed (default: 2026).",
    )
    parser.add_argument(
        "--record-solute",
        action="store_true",
        help=(
            "Record unwrapped solute coordinates, solute potential energy, "
            "and MBAR observable decomposition (explicit solvent uses "
            "intramolecular vacuum solute energy, so minus_ts_kj_mol bundles "
            "solvation enthalpy with -T Delta S)."
        ),
    )
    return parser.parse_args()


def _initial_thermal_velocities(
    positions: mx.array,
    masses: mx.array,
    *,
    temperature_k: float,
    cell: Cell | None,
    constraints,
    seed: int,
) -> mx.array:
    return thermal_velocities(
        int(positions.shape[0]),
        temperature=temperature_k,
        masses=masses,
        seed=seed,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        positions=positions,
        cell=cell,
        constraints=constraints,
        remove_com=True,
    )


def main() -> None:
    args = _parse_args()
    preset = PRESETS[args.preset]
    started = time.perf_counter()

    if args.solvent == "explicit":
        mx.set_default_device(mx.gpu)
    else:
        mx.set_default_device(mx.cpu)

    prepared, system, terms, constraints, compile_ok, cutoff = _load_system(args.solvent)
    solute_terms = _load_solute_energy_terms(args.solvent, terms) if args.record_solute else ()
    cv = DihedralCV(PHI_PSI_ATOMS, name="phi_psi")
    positions0 = mx.array(prepared.positions, dtype=mx.float32)
    masses_mx = mx.array(prepared.masses, dtype=mx.float32)
    velocities0 = _initial_thermal_velocities(
        positions0,
        masses_mx,
        temperature_k=preset.temperature_k,
        cell=system.cell,
        constraints=constraints,
        seed=args.seed,
    )
    symbols_arr = np.asarray([str(s) for s in prepared.symbols], dtype="U4")
    kbt = BOLTZMANN_CONSTANT_KJ_MOL_K * preset.temperature_k

    # 1. Unbiased contrast NVT trajectory.
    unbiased_cfg = _sim_config(
        preset,
        steps=preset.unbiased_steps,
        sample_interval=preset.unbiased_sample_interval,
        diagnostic_interval=preset.unbiased_sample_interval,
        compile_force_evaluator=compile_ok,
        retain_sampled_frames=True,
    )
    unbiased_res = simulate_nvt(
        positions0,
        velocities0,
        masses=masses_mx,
        cell=system.cell,
        force_terms=terms,
        neighbor_manager=_make_neighbor_manager(system, terms, cutoff),
        config=unbiased_cfg,
        thermostat=LangevinThermostat(
            temperature=preset.temperature_k,
            friction=preset.friction_per_ps,
            seed=args.seed,
        ),
        constraints=constraints,
    )
    unbiased_cv = cv.evaluate_trajectory(unbiased_res.sampled_positions, cell=system.cell)
    unbiased_payload: dict[str, np.ndarray] = {
        "steps": np.asarray(unbiased_res.sampled_steps, dtype=np.int64),
        "time_ps": np.asarray(unbiased_res.sampled_time, dtype=np.float64),
        "phi_rad": unbiased_cv[:, 0],
        "psi_rad": unbiased_cv[:, 1],
        "positions_angstrom": np.asarray(unbiased_res.sampled_positions, dtype=np.float32),
        "symbols": symbols_arr,
        "potential_energy_kj_mol": np.asarray(unbiased_res.potential_energy, dtype=np.float64),
        "kinetic_energy_kj_mol": np.asarray(unbiased_res.kinetic_energy, dtype=np.float64),
        "temperature_K": np.asarray(unbiased_res.temperature, dtype=np.float64),
    }
    if args.record_solute:
        unbiased_solute_pos = _unwrap_solute_positions(
            unbiased_res.sampled_positions,
            system.cell,
        )
        unbiased_payload["solute_positions_angstrom"] = unbiased_solute_pos
        unbiased_payload["solute_potential_energy_kj_mol"] = _evaluate_solute_potential_energies(
            unbiased_solute_pos,
            solute_terms,
        )

    # 2. 2D (phi, psi) umbrella sampling + MBAR PMF.
    axes = np.linspace(-np.pi, np.pi, preset.umbrella_grid, endpoint=False)
    centers_list = [[float(p), float(s)] for p in axes for s in axes]
    restraints = [
        PeriodicTorsionBiasPotential(
            cv=cv,
            centers=center,
            force_constants=[preset.umbrella_k_kj_mol, preset.umbrella_k_kj_mol],
            form="cosine",
        )
        for center in centers_list
    ]
    umbrella_samples: list[np.ndarray] = []
    umbrella_counts: list[int] = []
    umbrella_g: list[float] = []
    umbrella_solute_positions: list[np.ndarray] = []
    umbrella_solute_energies: list[np.ndarray] = []

    warmin_cfg = _sim_config(
        preset,
        steps=preset.umbrella_warmin_steps,
        sample_interval=preset.umbrella_warmin_steps,
        diagnostic_interval=preset.umbrella_warmin_steps,
        compile_force_evaluator=compile_ok,
        retain_sampled_frames=False,
    )
    eq_cfg = _sim_config(
        preset,
        steps=preset.umbrella_eq_steps,
        sample_interval=preset.umbrella_eq_steps,
        diagnostic_interval=preset.umbrella_eq_steps,
        compile_force_evaluator=compile_ok,
        retain_sampled_frames=False,
    )
    prod_cfg = _sim_config(
        preset,
        steps=preset.umbrella_prod_steps,
        sample_interval=preset.umbrella_sample_interval,
        diagnostic_interval=preset.umbrella_prod_steps,
        compile_force_evaluator=compile_ok,
        retain_sampled_frames=True,
    )
    for idx, (center, restraint) in enumerate(zip(centers_list, restraints, strict=True)):
        win_vel0 = _initial_thermal_velocities(
            positions0,
            masses_mx,
            temperature_k=preset.temperature_k,
            cell=system.cell,
            constraints=constraints,
            seed=args.seed + 500 + idx,
        )
        # Short harmonic warm-in pulls antipodal windows cleanly toward their target bin.
        warmin_restraint = PeriodicTorsionBiasPotential(
            cv=cv,
            centers=center,
            force_constants=[preset.umbrella_k_kj_mol, preset.umbrella_k_kj_mol],
            form="harmonic",
        )
        warmin_out = run_umbrella_window(
            positions0,
            win_vel0,
            base_force_terms=terms,
            restraint=warmin_restraint,
            masses=masses_mx,
            cell=system.cell,
            neighbor_manager=_make_neighbor_manager(system, terms, cutoff),
            config=warmin_cfg,
            thermostat=LangevinThermostat(
                temperature=preset.temperature_k,
                friction=preset.friction_per_ps,
                seed=args.seed + 800 + idx,
            ),
            constraints=constraints,
        )
        eq_out = run_umbrella_window(
            warmin_out.result.final_state.positions,
            warmin_out.result.final_state.velocities,
            base_force_terms=terms,
            restraint=restraint,
            masses=masses_mx,
            cell=system.cell,
            neighbor_manager=_make_neighbor_manager(system, terms, cutoff),
            config=eq_cfg,
            thermostat=LangevinThermostat(
                temperature=preset.temperature_k,
                friction=preset.friction_per_ps,
                seed=args.seed + 1000 + idx,
            ),
            constraints=constraints,
        )
        prod_out = run_umbrella_window(
            eq_out.result.final_state.positions,
            eq_out.result.final_state.velocities,
            base_force_terms=terms,
            restraint=restraint,
            masses=masses_mx,
            cell=system.cell,
            neighbor_manager=_make_neighbor_manager(system, terms, cutoff),
            config=prod_cfg,
            thermostat=LangevinThermostat(
                temperature=preset.temperature_k,
                friction=preset.friction_per_ps,
                seed=args.seed + 2000 + idx,
            ),
            constraints=constraints,
        )
        win_cv = prod_out.cv_trajectory[1:]
        win_bias = prod_out.bias_energy[1:]
        umbrella_samples.append(win_cv)
        umbrella_counts.append(int(win_cv.shape[0]))
        umbrella_g.append(circular_statistical_inefficiency(win_cv, win_bias))
        if args.record_solute:
            win_solute_pos = _unwrap_solute_positions(
                prod_out.result.sampled_positions[1:],
                system.cell,
            )
            umbrella_solute_positions.append(win_solute_pos)
            umbrella_solute_energies.append(
                _evaluate_solute_potential_energies(win_solute_pos, solute_terms)
            )

    all_cv = np.concatenate(umbrella_samples, axis=0)
    n_k = np.asarray(umbrella_counts, dtype=np.int64)
    g_k = np.asarray(umbrella_g, dtype=np.float64)
    u_kn = evaluate_umbrella_bias_matrix(all_cv, restraints, kbt)
    mbar_res = solve_mbar(u_kn, n_k, tol=1e-12)
    umbrella_pmf = pmf_2d_from_mbar(
        all_cv,
        mbar_res,
        u_kn,
        n_k,
        bins=preset.pmf_bins,
        kbt=kbt,
        statistical_inefficiencies=g_k,
    )

    # 3. 2D (phi, psi) Well-Tempered Metadynamics.
    metad_bias = WellTemperedMetadynamicsBias(
        cv=cv,
        height=preset.metad_height_kj_mol,
        sigmas=(preset.metad_sigma_rad, preset.metad_sigma_rad),
        bias_factor=preset.metad_bias_factor,
        temperature=preset.temperature_k,
        grid_widths=(preset.metad_grid_width, preset.metad_grid_width),
    )
    metad_cfg = _sim_config(
        preset,
        steps=preset.metad_steps,
        sample_interval=preset.metad_sample_interval,
        diagnostic_interval=preset.metad_snapshot_interval,
        compile_force_evaluator=compile_ok,
        retain_sampled_frames=False,
    )
    metad_vel0 = _initial_thermal_velocities(
        positions0,
        masses_mx,
        temperature_k=preset.temperature_k,
        cell=system.cell,
        constraints=constraints,
        seed=args.seed + 4500,
    )
    metad_res = simulate_metadynamics_nvt(
        positions0,
        metad_vel0,
        base_force_terms=terms,
        bias=metad_bias,
        pace=preset.metad_pace,
        masses=masses_mx,
        cell=system.cell,
        neighbor_manager=_make_neighbor_manager(system, terms, cutoff),
        config=metad_cfg,
        thermostat=LangevinThermostat(
            temperature=preset.temperature_k,
            friction=preset.friction_per_ps,
            seed=args.seed + 5000,
        ),
        constraints=constraints,
        grid_snapshot_interval=preset.metad_snapshot_interval,
    )

    consistency = _consistency_diagnostics(
        umbrella_pmf,
        metad_bias,
        metad_res.estimated_free_energy,
    )

    analysis_payload: dict[str, np.ndarray] | None = None
    if args.record_solute:
        all_solute_pos = np.concatenate(umbrella_solute_positions, axis=0)
        all_solute_energy = np.concatenate(umbrella_solute_energies, axis=0)
        energy_decomp = bin_expectation_2d_from_mbar(
            all_solute_energy,
            all_cv,
            mbar_res,
            u_kn,
            n_k,
            bins=preset.pmf_bins,
            statistical_inefficiencies=g_k,
            pmf=umbrella_pmf,
        )
        tp_c_t, tp_log_weights = tiwary_parrinello_reweight(
            metad_res,
            kbt=kbt,
            bias_factor=preset.metad_bias_factor,
        )
        convergence = metadynamics_time_sliced_convergence(metad_res, umbrella_pmf)
        analysis_payload = {
            "umbrella_cv_samples": all_cv,
            "umbrella_mbar_log_weights": mbar_res.log_weights,
            "umbrella_solute_positions_angstrom": all_solute_pos,
            "umbrella_solute_potential_energy_kj_mol": all_solute_energy,
            "solute_symbols": symbols_arr[:SOLUTE_ATOM_COUNT],
            "solute_energy_mean_kj_mol": energy_decomp.mean,
            "solute_energy_uncertainty_kj_mol": energy_decomp.uncertainty,
            "minus_ts_kj_mol": energy_decomp.minus_ts,
            "minus_ts_uncertainty_kj_mol": energy_decomp.minus_ts_uncertainty,
            "tiwary_parrinello_c_t_kj_mol": tp_c_t,
            "tiwary_parrinello_log_weights": tp_log_weights,
            "convergence_snapshot_steps": convergence.snapshot_steps,
            "convergence_rmse_kj_mol": convergence.rmse,
            "convergence_pearson_r": convergence.pearson_r,
        }

    elapsed_s = time.perf_counter() - started

    solute_energy_basis = (
        "obc2_effective" if args.solvent == "obc2" else "vacuum_intramolecular"
    )
    metadata = {
        "system": f"alanine-dipeptide-{args.solvent}",
        "solvent": args.solvent,
        "preset": preset.name,
        "seed": int(args.seed),
        "record_solute": bool(args.record_solute),
        "solute_energy_basis": solute_energy_basis,
        "cv": "phi_psi ((4,6,8,14), (6,8,14,16))",
        "temperature_k": preset.temperature_k,
        "dt_ps": preset.dt_ps,
        "friction_per_ps": preset.friction_per_ps,
        "restraint_form": "cosine",
        "umbrella_warmin_form": "harmonic",
        "umbrella_warmin_steps": preset.umbrella_warmin_steps,
        "umbrella_windows": len(restraints),
        "umbrella_k_kj_mol": preset.umbrella_k_kj_mol,
        "umbrella_mbar_converged": bool(mbar_res.converged),
        "umbrella_mbar_max_gradient": float(mbar_res.max_gradient),
        "umbrella_mbar_iterations": int(mbar_res.n_iterations),
        "umbrella_mean_g": float(np.mean(g_k)),
        "metad_hills": int(metad_res.hill_steps.shape[0]),
        "metad_snapshots": int(metad_res.bias_snapshot_steps.shape[0]),
        "metad_height_kj_mol": preset.metad_height_kj_mol,
        "metad_sigma_rad": preset.metad_sigma_rad,
        "metad_bias_factor": preset.metad_bias_factor,
        "metad_pace": preset.metad_pace,
        "metad_grid_width": preset.metad_grid_width,
        "consistency": consistency,
        "elapsed_seconds": float(elapsed_s),
    }
    bundle_path = write_enhanced_sampling_bundle(
        args.output_dir,
        metadata=metadata,
        umbrella_pmf=umbrella_pmf,
        umbrella_mbar=mbar_res,
        umbrella_window_centers=np.asarray(centers_list, dtype=np.float64),
        umbrella_window_k=np.full((len(restraints), 2), preset.umbrella_k_kj_mol, dtype=np.float64),
        umbrella_window_g=g_k,
        umbrella_window_counts=n_k,
        unbiased_trajectory=unbiased_payload,
        metadynamics=metad_res,
        analysis=analysis_payload,
    )
    manifest = verify_enhanced_sampling_bundle(bundle_path)
    print(json.dumps({"bundle_dir": str(bundle_path), "manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
