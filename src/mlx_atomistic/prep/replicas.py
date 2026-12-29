"""Batched-replica MLX runs for the solvated ligand-receptor example."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import time
import zipfile
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, BinaryIO

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._session.retention import planned_sample_count
from mlx_atomistic.compatibility import normalize_compatibility_report
from mlx_atomistic.constraints import DistanceConstraints, _ConstraintMonitor
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.forcefields import _all_pairs_workspace_components, _listed_pair_workspace
from mlx_atomistic.io import (
    _atomic_savez_compressed,
    _decode_npz_json,
    _encode_npz_json,
    save_npz_trajectory,
)
from mlx_atomistic.md import (
    ForceTerm,
    SimulationState,
    _constrained_position_step,
    _dense_pair_count,
    _energy_forces_by_term,
    _energy_forces_from_terms,
    _MDPressureCheck,
    _named_force_terms,
    _temperature_degrees_of_freedom,
)
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.neighbors import _bounded_metal_md_cache
from mlx_atomistic.nonbonded import (
    DEFAULT_DENSE_MEMORY_BUDGET_BYTES,
    _dense_topology_bytes,
    estimate_dense_nonbonded_bytes,
)
from mlx_atomistic.prep._inspect import _read_npy_header
from mlx_atomistic.prep.runner import (
    TRAJECTORY_NAME,
    _artifact_from_prepared_system,
    _initialize_system_velocities,
    _project_and_rescale_velocities,
    _protected_prepared_inputs,
    _validate_output_paths,
)
from mlx_atomistic.prep.schema import PreparedSystem
from mlx_atomistic.prep.solvated_example import (
    ELECTROSTATICS_MODEL,
    SOLVATED_LIGAND_RECEPTOR_WORKFLOW,
    ensure_solvated_ligand_receptor_prepared,
    prepare_solvated_ligand_receptor_example,
    validate_complete_solvated_ligand_receptor_system,
)
from mlx_atomistic.topology import DEFAULT_EAGER_NONBONDED_PAIR_LIMIT
from mlx_atomistic.units import MDUnitSystem

ALL_REPLICAS_TRAJECTORY_NAME = "replicas_trajectory.npz"
PROFILE_JSON_NAME = "performance_profile.json"
PROFILE_CSV_NAME = "performance_profile.csv"
REPLICA_WORKFLOW = f"{SOLVATED_LIGAND_RECEPTOR_WORKFLOW}_replicas"
SELECTED_REPLICA_KIND = "mlx_atomistic.prep_nvt_replicas_selected"
ALL_REPLICAS_KIND = "mlx_atomistic.prep_nvt_replicas_all"
ARCHIVE_ROLE_SELECTED = "selected"
ARCHIVE_ROLE_ALL_REPLICAS = "all_replicas"
DEFAULT_CONSTRAINT_MAX_ITERATIONS = 40


@dataclass(frozen=True)
class ReplicaRunSummary:
    """In-memory results, metrics, and optional explicit output paths from a batched-replica run."""

    prepared_dir: Path | None
    selected_trajectory_path: Path | None
    all_replicas_trajectory_path: Path | None
    metadata: dict[str, Any]
    generated_artifact: bool
    generated_trajectory: bool
    selected_result: _SelectedReplicaResult | None = None
    batched_result: _BatchedNVTResult | None = None


@dataclass(frozen=True)
class _BatchedNVTResult:
    sampled_positions: mx.array
    sampled_velocities: mx.array
    sampled_steps: mx.array
    sampled_time: mx.array
    diagnostic_steps: mx.array
    diagnostic_time: mx.array
    potential_energy: mx.array
    kinetic_energy: mx.array
    total_energy: mx.array
    temperature: mx.array
    pair_count: mx.array
    rebuild_count: mx.array
    constraint_max_error: mx.array
    selected_potential_energy_by_term: dict[str, mx.array]
    final_state: SimulationState
    target_temperature: float
    sampled_replica_index: int | None = None


@dataclass(frozen=True)
class _SelectedReplicaResult:
    sampled_positions: mx.array
    sampled_velocities: mx.array
    sampled_steps: mx.array
    sampled_time: mx.array
    diagnostic_steps: mx.array
    diagnostic_time: mx.array
    potential_energy: mx.array
    kinetic_energy: mx.array
    total_energy: mx.array
    potential_energy_by_term: dict[str, mx.array]
    temperature: mx.array
    pair_count: mx.array
    rebuild_count: mx.array
    constraint_max_error: mx.array
    final_state: SimulationState
    target_temperature: float


@_admission.workspace_scope()
def run_ligand_receptor_replicas(
    prepared: str | Path | PreparedSystem | None = None,
    *,
    out: str | Path | None = None,
    all_replicas_out: str | Path | None = None,
    prepared_out: str | Path | None = None,
    replicas: int = 4,
    selected_replica: int = 0,
    steps: int = 5000,
    dt: float = 0.001,
    sample_interval: int = 25,
    temperature: float = 300.0,
    friction: float = 1.0,
    seed: int = 7,
    force: bool = False,
    refresh_prepared: bool | None = None,
    water_count: int = 48,
    minimize_steps: int = 100,
    equilibration_steps: int = 250,
    restraint_k: float = 10.0,
    constraint_max_iterations: int = DEFAULT_CONSTRAINT_MAX_ITERATIONS,
    diagnostic_interval: int | None = None,
    retain_sampled_frames: bool | None = None,
    retain_diagnostics: bool | None = None,
) -> ReplicaRunSummary:
    """Run independent copies of the bundled system in one MLX batched loop.

    Writes zero files or directories by default. Pass explicit ``out``,
    ``all_replicas_out``, or ``prepared_out`` paths to persist artifacts.
    When no trajectory output path is requested, frame and diagnostic histories
    default to bounded non-retaining mode unless explicitly enabled.
    Admission estimates numerical buffers for the bundled force field. It
    excludes Python objects, compilation and custom force workspaces.
    """

    replicas = _require_strict_int(replicas, name="replicas", minimum=1)
    selected_replica = _require_strict_int(
        selected_replica,
        name="selected_replica",
        minimum=0,
    )
    if selected_replica >= replicas:
        msg = "selected_replica must be in [0, replicas)"
        raise ValueError(msg)
    steps = _require_strict_int(steps, name="steps", minimum=0)
    dt = _require_finite_float(dt, name="dt", strictly_positive=True)
    sample_interval = _require_strict_int(sample_interval, name="sample_interval", minimum=1)
    temperature = _require_finite_float(temperature, name="temperature", minimum=0.0)
    friction = _require_finite_float(friction, name="friction", minimum=0.0)
    seed = _require_strict_int(seed, name="seed")
    water_count = _require_strict_int(water_count, name="water_count", minimum=0)
    minimize_steps = _require_strict_int(minimize_steps, name="minimize_steps", minimum=0)
    equilibration_steps = _require_strict_int(
        equilibration_steps,
        name="equilibration_steps",
        minimum=0,
    )
    restraint_k = _require_finite_float(restraint_k, name="restraint_k", minimum=0.0)
    constraint_max_iterations = _require_strict_int(
        constraint_max_iterations,
        name="constraint_max_iterations",
        minimum=1,
    )

    if diagnostic_interval is None:
        diagnostic_interval = sample_interval
    diagnostic_interval = _require_strict_int(
        diagnostic_interval,
        name="diagnostic_interval",
        minimum=1,
    )

    trajectory_path = None if out is None else Path(out)
    all_replicas_path = None if all_replicas_out is None else Path(all_replicas_out)
    outputs = {"out": trajectory_path, "all_replicas_out": all_replicas_path}
    protected = {}
    reserved = {}
    if isinstance(prepared, (str, Path)):
        source = Path(prepared)
        base = source.parent if source.is_file() else source
        protected.update(_protected_prepared_inputs(source, base_dir=base) or {})
        reserved["prepared"] = base
    if prepared_out is not None:
        base = Path(prepared_out)
        protected.update(_protected_prepared_inputs(base, base_dir=base) or {})
        reserved["prepared_out"] = base
    _validate_output_paths(outputs, protected_inputs=protected, reserved_dirs=reserved)
    has_trajectory_output = trajectory_path is not None or all_replicas_path is not None
    effective_retain_frames = (
        has_trajectory_output if retain_sampled_frames is None else bool(retain_sampled_frames)
    )
    if has_trajectory_output and not effective_retain_frames:
        raise ValueError("out and all_replicas_out require retain_sampled_frames=True")
    effective_retain_diagnostics = (
        has_trajectory_output if retain_diagnostics is None else bool(retain_diagnostics)
    )
    effective_retain_all_replicas = all_replicas_path is not None or trajectory_path is None
    prepared_dir: Path | None = None
    generated_artifact = False

    if isinstance(prepared, PreparedSystem):
        prepared_system = prepared
        validate_complete_solvated_ligand_receptor_system(prepared_system)
        if prepared_out is not None:
            from mlx_atomistic.prep.io import save_prepared_system

            prepared_dir = Path(prepared_out)
            save_prepared_system(prepared_system, prepared_dir)
            generated_artifact = True
    elif prepared is not None:
        from mlx_atomistic.prep.io import load_prepared_system

        prepared_dir = Path(prepared)
        prepared_system = load_prepared_system(prepared_dir)
        _validate_output_paths(
            outputs,
            protected_inputs=_protected_prepared_inputs(
                prepared_dir,
                base_dir=prepared_dir.parent if prepared_dir.is_file() else prepared_dir,
                metadata=prepared_system.metadata.to_json_dict(),
            ),
        )
        validate_complete_solvated_ligand_receptor_system(prepared_system)
    elif prepared_out is not None:
        prepared_force = force if refresh_prepared is None else bool(refresh_prepared)
        prepared_dir = Path(prepared_out)
        prepared_status = ensure_solvated_ligand_receptor_prepared(
            prepared_dir,
            water_count=water_count,
            force=prepared_force,
        )
        prepared_system = prepared_status["prepared"]
        generated_artifact = bool(prepared_status["generated_artifact"])
        validate_complete_solvated_ligand_receptor_system(prepared_system)
    else:
        prepared_system = prepare_solvated_ligand_receptor_example(water_count=water_count)
        validate_complete_solvated_ligand_receptor_system(prepared_system)
        generated_artifact = True

    artifact = _artifact_from_prepared_system(prepared_system, require_production=False)
    normalized_compat = artifact.metadata["compatibility_report"]
    effective_water_count = _effective_water_count(prepared_system, water_count)
    prepared_fingerprint = _prepared_system_fingerprint(
        prepared_system,
        compatibility_report=normalized_compat,
    )
    expected_frames = (
        _scheduled_sample_count(steps, sample_interval) if effective_retain_frames else 0
    )
    expected_diagnostic_points = (
        _scheduled_sample_count(steps, diagnostic_interval)
        if effective_retain_diagnostics
        else 1
    )
    cache_entries: list[tuple[Path, bool]] = []
    if trajectory_path is not None:
        cache_entries.append((trajectory_path, False))
    if all_replicas_path is not None:
        cache_entries.append((all_replicas_path, True))
    if cache_entries and not force and not bool(refresh_prepared):
        cached = [
            _matching_replica_metadata(
                path,
                replicas=replicas,
                selected_replica=selected_replica,
                atoms_per_replica=prepared_system.atom_count,
                steps=steps,
                dt=dt,
                sample_interval=sample_interval,
                water_count=effective_water_count,
                minimize_steps=minimize_steps,
                equilibration_steps=equilibration_steps,
                restraint_k=restraint_k,
                constraint_max_iterations=constraint_max_iterations,
                diagnostic_interval=diagnostic_interval,
                temperature=temperature,
                friction=friction,
                seed=seed,
                prepared_fingerprint=prepared_fingerprint,
                expected_frames=expected_frames,
                expected_diagnostic_points=expected_diagnostic_points,
                all_replicas=is_all_replicas,
            )
            for path, is_all_replicas in cache_entries
        ]
        if all(item is not None for item in cached):
            metadata = cached[0]
            assert metadata is not None
            return ReplicaRunSummary(
                prepared_dir=prepared_dir,
                selected_trajectory_path=trajectory_path,
                all_replicas_trajectory_path=all_replicas_path,
                metadata=metadata,
                generated_artifact=generated_artifact,
                generated_trajectory=False,
            )

    # A cache hit above needs no integration workspace. The batched input and
    # current state stay live while the next positions, velocities and forces
    # are evaluated. Equilibration keeps its final state but no frame history.
    atoms = prepared_system.atom_count
    xyz_bytes = 3 * 4 * atoms
    input_vectors = 3 if equilibration_steps else 2
    state_vectors = 6 if steps or equilibration_steps else 3
    state_bytes = (input_vectors + state_vectors) * replicas * xyz_bytes + 4 * atoms
    force_workspace_bytes = _batched_replica_force_workspace_bytes(
        artifact,
        atoms=atoms,
        replicas=replicas,
    )

    # Only coordinate and velocity histories are sliced before retention.
    # Diagnostics have seven scalar series per replica, plus selected energies.
    frame_replicas = replicas if effective_retain_all_replicas else 1
    frame_bytes = expected_frames * 2 * frame_replicas * xyz_bytes
    components = 0
    if effective_retain_diagnostics:
        # LJ and Coulomb, the active bonded terms and the optional restraint.
        bonded = (
            prepared_system.bonds,
            prepared_system.angles,
            prepared_system.dihedrals,
            prepared_system.impropers,
        )
        components = 2 + int(restraint_k > 0) + sum(len(indices) > 0 for indices in bonded)
    diagnostic_bytes = 4 * expected_diagnostic_points * (7 * replicas + components)
    axis_bytes = 2 * 4 * (expected_frames + expected_diagnostic_points)
    # Stacking overlaps retained arrays, after the force workspace is gone.
    history_bytes = frame_bytes + diagnostic_bytes
    peak_bytes = state_bytes + history_bytes + max(
        force_workspace_bytes, history_bytes + axis_bytes
    )
    _admission.admit(additional_bytes=peak_bytes)
    _admission.cover_workspace(force_workspace_bytes)

    from mlx_atomistic.artifacts import build_mlx_system_from_artifact

    system, force_terms, constraints = build_mlx_system_from_artifact(
        artifact,
        restraint_k=restraint_k,
        constraint_max_iterations=constraint_max_iterations,
    )
    unit_system = artifact.unit_system or MDUnitSystem.from_metadata(prepared_system.metadata.units)

    positions = np.asarray(system.positions, dtype=np.float32)
    if minimize_steps > 0:
        minimized = minimize_energy(
            positions,
            force_terms=force_terms,
            cell=system.cell,
            max_steps=minimize_steps,
        )
        positions = np.asarray(minimized.positions, dtype=np.float32)
    velocities = _initial_replica_velocities(
        prepared_system,
        masses=np.asarray(system.masses, dtype=np.float32),
        positions=positions,
        replicas=replicas,
        temperature=temperature,
        seed=seed,
        constraints=constraints,
        cell=system.cell,
        unit_system=unit_system,
    )
    positions_batch = np.repeat(positions[None, :, :], replicas, axis=0)

    run_started = time.perf_counter()
    pressure_check = _MDPressureCheck("Batched replica equilibration")
    if equilibration_steps > 0:
        equilibration = _simulate_batched_nvt(
            positions_batch,
            velocities,
            masses=np.asarray(system.masses, dtype=np.float32),
            cell=system.cell,
            force_terms=tuple(force_terms),
            constraints=constraints,
            steps=equilibration_steps,
            dt=dt,
            sample_interval=max(1, equilibration_steps),
            diagnostic_interval=max(1, equilibration_steps),
            temperature=temperature,
            friction=friction,
            seed=seed + 10_000,
            unit_system=unit_system,
            selected_replica=selected_replica,
            retain_sampled_frames=False,
            retain_diagnostics=False,
            retain_all_replicas=False,
            pressure_check=pressure_check,
        )
        if steps > 0:
            pressure_check.before_continuation(equilibration.final_state.step)
        positions_batch = np.asarray(equilibration.final_state.positions, dtype=np.float32)
        velocities = np.asarray(equilibration.final_state.velocities, dtype=np.float32)

    pressure_check.phase = "Batched replica production"
    result = _simulate_batched_nvt(
        positions_batch,
        velocities,
        masses=np.asarray(system.masses, dtype=np.float32),
        cell=system.cell,
        force_terms=tuple(force_terms),
        constraints=constraints,
        steps=steps,
        dt=dt,
        sample_interval=sample_interval,
        diagnostic_interval=diagnostic_interval,
        temperature=temperature,
        friction=friction,
        seed=seed + 20_000,
        unit_system=unit_system,
        selected_replica=selected_replica,
        retain_sampled_frames=effective_retain_frames,
        retain_diagnostics=effective_retain_diagnostics,
        retain_all_replicas=effective_retain_all_replicas,
        pressure_check=pressure_check,
    )
    mx.eval(
        result.sampled_positions,
        result.sampled_velocities,
        result.potential_energy,
        result.kinetic_energy,
        result.total_energy,
        result.temperature,
        result.constraint_max_error,
        result.final_state.positions,
        result.final_state.velocities,
        result.final_state.forces,
    )
    elapsed_wall_seconds = time.perf_counter() - run_started

    selected_result = _select_replica_result(result, selected_replica)
    max_constraint_error_a = float(
        np.max(np.asarray(selected_result.constraint_max_error, dtype=np.float32))
    )
    metadata = _replica_metadata(
        prepared_system,
        replicas=replicas,
        selected_replica=selected_replica,
        steps=steps,
        dt=dt,
        sample_interval=sample_interval,
        temperature=temperature,
        friction=friction,
        seed=seed,
        water_count=effective_water_count,
        minimize_steps=minimize_steps,
        equilibration_steps=equilibration_steps,
        restraint_k=restraint_k,
        constraint_max_iterations=constraint_max_iterations,
        diagnostic_interval=diagnostic_interval,
        elapsed_wall_seconds=elapsed_wall_seconds,
        max_constraint_error_a=max_constraint_error_a,
        prepared_fingerprint=prepared_fingerprint,
        frames=int(result.sampled_steps.shape[0]),
        diagnostic_points=int(result.diagnostic_steps.shape[0]),
    )
    symbols = tuple(str(item) for item in prepared_system.symbols.tolist())
    if trajectory_path is not None:
        save_npz_trajectory(
            trajectory_path,
            selected_result,
            symbols=symbols,
            cell=system.cell,
            metadata=metadata,
        )
    if all_replicas_path is not None:
        _save_all_replicas_trajectory(
            all_replicas_path,
            result,
            symbols=symbols,
            cell=system.cell,
            metadata=metadata,
        )
    return ReplicaRunSummary(
        prepared_dir=prepared_dir,
        selected_trajectory_path=trajectory_path,
        all_replicas_trajectory_path=all_replicas_path,
        metadata=metadata,
        generated_artifact=generated_artifact,
        generated_trajectory=trajectory_path is not None or all_replicas_path is not None,
        selected_result=selected_result,
        batched_result=result,
    )


def profile_ligand_receptor_performance(
    out_dir: str | Path | None = None,
    *,
    durations_ps: list[float] | tuple[float, ...] = (5.0, 50.0, 200.0),
    replica_counts: list[int] | tuple[int, ...] = (1, 4, 8, 16),
    dt: float = 0.001,
    sample_interval: int = 100,
    temperature: float = 300.0,
    friction: float = 1.0,
    seed: int = 7,
    water_count: int = 48,
    minimize_steps: int = 100,
    equilibration_steps: int = 250,
    restraint_k: float = 10.0,
    constraint_max_iterations: int = DEFAULT_CONSTRAINT_MAX_ITERATIONS,
    diagnostic_interval: int | None = None,
    force: bool = False,
    json_out: str | Path | None = None,
    csv_out: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run repeatable single and multi-replica benchmark rows.

    Runs strictly in memory when ``out_dir``, ``json_out``, and ``csv_out`` are
    omitted.
    """

    out_path = None if out_dir is None else Path(out_dir)
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
    in_memory_prepared = (
        prepare_solvated_ligand_receptor_example(water_count=water_count)
        if out_path is None
        else None
    )
    rows: list[dict[str, Any]] = []
    for duration_ps in durations_ps:
        steps = int(round(float(duration_ps) / dt))
        for replicas in replica_counts:
            row_dir = None if out_path is None else out_path / f"{duration_ps:g}ps-r{replicas}"
            component_profile = profile_batched_components(
                in_memory_prepared if row_dir is None else row_dir,
                replicas=replicas,
                water_count=water_count,
                restraint_k=restraint_k,
                constraint_max_iterations=constraint_max_iterations,
                force=force,
            )
            summary = run_ligand_receptor_replicas(
                in_memory_prepared if row_dir is None else None,
                out=None if row_dir is None else row_dir / TRAJECTORY_NAME,
                prepared_out=row_dir,
                replicas=replicas,
                selected_replica=0,
                steps=steps,
                dt=dt,
                sample_interval=sample_interval,
                temperature=temperature,
                friction=friction,
                seed=seed,
                water_count=water_count,
                minimize_steps=minimize_steps,
                equilibration_steps=equilibration_steps,
                restraint_k=restraint_k,
                constraint_max_iterations=constraint_max_iterations,
                diagnostic_interval=diagnostic_interval,
                force=force,
                refresh_prepared=False,
            )
            metadata = dict(summary.metadata)
            cached_constraint_error = metadata.get("max_constraint_error_A")
            if cached_constraint_error is not None:
                max_constraint_error = float(cached_constraint_error)
            elif summary.selected_trajectory_path is not None:
                max_constraint_error = _max_constraint_error(summary.selected_trajectory_path)
            else:
                max_constraint_error = 0.0
            row = {
                "duration_ps": float(duration_ps),
                "steps": steps,
                "replicas": replicas,
                "atoms_per_replica": int(metadata["atoms_per_replica"]),
                "gpu_visible_atoms": int(metadata["gpu_visible_atoms"]),
                "gpu_visible_dense_pair_slots": int(metadata["gpu_visible_dense_pair_slots"]),
                "wall_s": float(metadata["elapsed_wall_seconds"]),
                "per_replica_steps_per_s": float(metadata["per_replica_steps_per_second"]),
                "aggregate_steps_per_s": float(metadata["aggregate_integration_steps_per_second"]),
                "per_replica_ps_per_s": float(metadata["simulated_ps_per_wall_second"]),
                "aggregate_ps_per_s": float(metadata["aggregate_simulated_ps_per_wall_second"]),
                "frames": int(metadata["frames"]),
                "diagnostic_points": int(metadata["diagnostic_points"]),
                "constraint_max_iterations": int(metadata["constraint_max_iterations"]),
                "max_constraint_error_A": max_constraint_error,
                "artifact_size_bytes": 0 if row_dir is None else _directory_size_bytes(row_dir),
                "selected_trajectory": (
                    None
                    if summary.selected_trajectory_path is None
                    else str(summary.selected_trajectory_path)
                ),
                "all_replicas_trajectory": (
                    None
                    if summary.all_replicas_trajectory_path is None
                    else str(summary.all_replicas_trajectory_path)
                ),
                **component_profile,
            }
            rows.append(row)
    if json_out is not None:
        json_path = Path(json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(rows, indent=2) + "\n")
    if csv_out is not None:
        csv_path = Path(csv_out)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        _write_profile_csv(csv_path, rows)
    return rows


def profile_batched_components(
    prepared: str | Path | PreparedSystem | None = None,
    *,
    replicas: int = 4,
    water_count: int = 48,
    restraint_k: float = 10.0,
    constraint_max_iterations: int = DEFAULT_CONSTRAINT_MAX_ITERATIONS,
    force: bool = False,
    repeats: int = 3,
) -> dict[str, float | int]:
    """Measure force and constraint component costs on the prepared example."""

    from mlx_atomistic.artifacts import build_mlx_system_from_artifact

    if isinstance(prepared, PreparedSystem):
        prepared_system = prepared
    elif prepared is None:
        prepared_system = prepare_solvated_ligand_receptor_example(water_count=water_count)
    else:
        out_path = Path(prepared)
        status = ensure_solvated_ligand_receptor_prepared(
            out_path,
            water_count=water_count,
            force=force,
        )
        prepared_system = status["prepared"]
    artifact = _artifact_from_prepared_system(prepared_system, require_production=False)
    system, force_terms, constraints = build_mlx_system_from_artifact(
        artifact,
        restraint_k=restraint_k,
        constraint_max_iterations=constraint_max_iterations,
    )
    prepared = prepared_system
    positions = mx.stack([as_mx_array(system.positions)] * replicas)
    velocities = mx.zeros_like(positions)
    masses = as_mx_array(system.masses)
    force_evaluator = _make_batched_force_evaluator(
        tuple(force_terms),
        cell=system.cell,
        compile_evaluator=True,
    )
    project_positions, _, project_velocities = _make_constraint_projectors(
        constraints,
        masses=masses,
        cell=system.cell,
        replicas=replicas,
    )

    energy, forces = force_evaluator(positions)
    mx.eval(energy, forces)
    force_total_ms = _time_repeated(lambda: force_evaluator(positions), repeats=repeats)

    if constraints is not None:
        projected, error = project_positions(positions)
        mx.eval(projected, error)
        constraint_position_ms = _time_repeated(
            lambda: project_positions(positions),
            repeats=repeats,
        )
        projected_velocities = project_velocities(positions, velocities)
        mx.eval(projected_velocities)
        constraint_velocity_ms = _time_repeated(
            lambda: project_velocities(positions, velocities),
            repeats=repeats,
        )
    else:
        constraint_position_ms = 0.0
        constraint_velocity_ms = 0.0

    named_terms = _named_force_terms(tuple(force_terms))
    selected_energy, selected_forces, energy_by_term = _energy_forces_by_term(
        positions[0],
        named_terms,
        cell=system.cell,
        pairs=None,
    )
    mx.eval(selected_energy, selected_forces, *energy_by_term.values())
    diagnostic_by_term_ms = _time_repeated(
        lambda: _energy_forces_by_term(positions[0], named_terms, cell=system.cell, pairs=None),
        repeats=repeats,
    )

    n_atoms = prepared.atom_count
    return {
        "force_total_ms": force_total_ms,
        "constraint_position_ms": constraint_position_ms,
        "constraint_velocity_ms": constraint_velocity_ms,
        "diagnostic_by_term_ms": diagnostic_by_term_ms,
        "component_profile_repeats": repeats,
        "atoms_per_replica": n_atoms,
        "gpu_visible_atoms": n_atoms * replicas,
        "gpu_visible_dense_pair_slots": replicas * n_atoms * n_atoms,
    }


@_bounded_metal_md_cache()
def _simulate_batched_nvt(
    positions,
    velocities,
    *,
    masses: np.ndarray,
    cell: Cell | None,
    force_terms: tuple[ForceTerm, ...],
    constraints: DistanceConstraints | None,
    steps: int,
    dt: float,
    sample_interval: int,
    diagnostic_interval: int,
    temperature: float,
    friction: float,
    seed: int,
    unit_system: MDUnitSystem,
    selected_replica: int,
    retain_sampled_frames: bool = True,
    retain_diagnostics: bool = True,
    retain_all_replicas: bool = True,
    pressure_check: _MDPressureCheck | None = None,
) -> _BatchedNVTResult:
    positions = as_mx_array(positions)
    velocities = as_mx_array(velocities)
    masses_mx = as_mx_array(masses)
    replicas = int(positions.shape[0])
    n_atoms = int(positions.shape[1])
    retained_replicas = replicas if retain_all_replicas else 1
    sampled_replica_index = None if retain_all_replicas else selected_replica
    force_evaluator = _make_batched_force_evaluator(
        force_terms,
        cell=cell,
        compile_evaluator=True,
    )
    project_positions, constrain_step, project_velocities = _make_constraint_projectors(
        constraints,
        masses=masses_mx,
        cell=cell,
        replicas=replicas,
    )
    monitor = _ConstraintMonitor(constraints, cell)
    constraint_error = _zero_constraint_error_batch(positions)
    if constraints is not None:
        positions, constraint_error = project_positions(positions)
        monitor.observe(positions, constraint_error)
        monitor.check(0)
        velocities = project_velocities(positions, velocities)
    potential_energy, forces = force_evaluator(positions)

    temperature_dof = _temperature_degrees_of_freedom(positions[0], constraints, remove_com=False)
    kinetic_energy_scale = unit_system.kinetic_energy_scale
    force_to_acceleration_scale = unit_system.force_to_acceleration_scale
    boltzmann_constant = unit_system.boltzmann_constant

    state = SimulationState(
        positions=positions,
        velocities=velocities,
        masses=masses_mx,
        forces=forces,
    )

    sampled_positions: list[mx.array] = []
    sampled_velocities: list[mx.array] = []
    sampled_steps: list[int] = []
    sampled_times: list[float] = []
    diagnostic_steps: list[int] = []
    diagnostic_times: list[float] = []
    potential_energies: list[mx.array] = []
    kinetic_energies: list[mx.array] = []
    temperatures: list[mx.array] = []
    pair_counts: list[mx.array] = []
    rebuild_counts: list[mx.array] = []
    constraint_errors: list[mx.array] = []
    potential_energy_by_term: dict[str, list[mx.array]] = {}
    running_max_constraint_error = constraint_error
    pending_eval: list[mx.array] = [
        state.positions,
        state.velocities,
        state.forces,
        potential_energy,
        running_max_constraint_error,
    ]

    if retain_sampled_frames:
        sampled_positions.append(
            _select_sampled_slice(
                state.positions,
                selected_replica=selected_replica,
                retain_all_replicas=retain_all_replicas,
            )
        )
        sampled_velocities.append(
            _select_sampled_slice(
                state.velocities,
                selected_replica=selected_replica,
                retain_all_replicas=retain_all_replicas,
            )
        )
        sampled_steps.append(0)
        sampled_times.append(0.0)
        pending_eval.extend((sampled_positions[-1], sampled_velocities[-1]))

    def _record_diagnostic_snapshot(
        step_value: int,
        time_value: float,
        pot_energy: mx.array,
        step_constraint_error: mx.array,
    ) -> None:
        kinetic_value = _batched_kinetic_energy(
            state.velocities,
            masses_mx,
            kinetic_energy_scale=kinetic_energy_scale,
        )
        temp_value = _batched_temperature(
            kinetic_value,
            dof=temperature_dof,
            boltzmann_constant=boltzmann_constant,
        )
        pair_count_value = mx.full(
            (replicas,),
            _dense_pair_count(state.positions[0]),
            dtype=mx.int32,
        )
        rebuild_count_value = mx.zeros((replicas,), dtype=mx.int32)
        diagnostic_steps.append(step_value)
        diagnostic_times.append(time_value)
        potential_energies.append(pot_energy)
        kinetic_energies.append(kinetic_value)
        temperatures.append(temp_value)
        pair_counts.append(pair_count_value)
        rebuild_counts.append(rebuild_count_value)
        constraint_errors.append(step_constraint_error)
        pending_eval.extend((
            pot_energy, kinetic_value, temp_value, pair_count_value,
            rebuild_count_value, step_constraint_error,
        ))
        if retain_diagnostics:
            components = _selected_energy_by_term(
                state.positions[selected_replica], force_terms, cell=cell
            )
            for name, energy in components.items():
                potential_energy_by_term.setdefault(name, []).append(energy)
                pending_eval.append(energy)

    if retain_diagnostics or steps == 0:
        _record_diagnostic_snapshot(0, 0.0, potential_energy, running_max_constraint_error)

    if steps > 0:
        key = mx.random.key(seed)
        velocity_decay = float(np.exp(-friction * dt))
        noise_scale = float(
            np.sqrt(
                (1.0 - velocity_decay * velocity_decay)
                * temperature
                * boltzmann_constant
                / kinetic_energy_scale
            )
        )
        thermal_scale = noise_scale / mx.sqrt(masses_mx)[None, :, None]
        stepper = _make_batched_baoab_stepper(
            force_evaluator=force_evaluator,
            constrain_step=constrain_step,
            project_velocities=project_velocities,
            cell=cell,
            masses=masses_mx,
            force_to_acceleration_scale=force_to_acceleration_scale,
            dt=dt,
            velocity_decay=velocity_decay,
            thermal_scale=thermal_scale,
            constraints=constraints,
            compile_stepper=True,
        )
        try:
            first_step = stepper(state.positions, state.velocities, state.forces, key)
            mx.eval(*first_step)
        except (RuntimeError, ValueError, TypeError, NotImplementedError):
            first_step = None
            stepper = _make_batched_baoab_stepper(
                force_evaluator=force_evaluator,
                constrain_step=constrain_step,
                project_velocities=project_velocities,
                cell=cell,
                masses=masses_mx,
                force_to_acceleration_scale=force_to_acceleration_scale,
                dt=dt,
                velocity_decay=velocity_decay,
                thermal_scale=thermal_scale,
                constraints=constraints,
                compile_stepper=False,
            )

        for step in range(1, steps + 1):
            (
                next_positions,
                next_velocities,
                next_forces,
                potential_energy,
                constraint_error,
                key,
            ) = (
                first_step
                if first_step is not None
                else stepper(state.positions, state.velocities, state.forces, key)
            )
            first_step = None
            monitor.observe(next_positions, constraint_error)

            state = SimulationState(
                positions=next_positions,
                velocities=next_velocities,
                masses=masses_mx,
                forces=next_forces,
                step=step,
                time=step * dt,
            )

            if retain_sampled_frames and (step % sample_interval == 0 or step == steps):
                sampled_positions.append(
                    _select_sampled_slice(
                        state.positions,
                        selected_replica=selected_replica,
                        retain_all_replicas=retain_all_replicas,
                    )
                )
                sampled_velocities.append(
                    _select_sampled_slice(
                        state.velocities,
                        selected_replica=selected_replica,
                        retain_all_replicas=retain_all_replicas,
                    )
                )
                sampled_steps.append(step)
                sampled_times.append(state.time)
                pending_eval.extend((sampled_positions[-1], sampled_velocities[-1]))
            if step % diagnostic_interval == 0 or step == steps:
                if retain_diagnostics:
                    _record_diagnostic_snapshot(
                        step,
                        state.time,
                        potential_energy,
                        constraint_error,
                    )
                else:
                    running_max_constraint_error = mx.maximum(
                        running_max_constraint_error,
                        constraint_error,
                    )
                    if step == steps:
                        _record_diagnostic_snapshot(
                            step,
                            state.time,
                            potential_energy,
                            running_max_constraint_error,
                        )
            if step % 25 == 0 or step == steps:
                mx.eval(
                    state.positions,
                    state.velocities,
                    state.forces,
                    potential_energy,
                    running_max_constraint_error,
                    key,
                    *pending_eval,
                    *monitor.values(),
                )
                monitor.check(step)
                pending_eval.clear()
                if pressure_check is not None and step < steps:
                    pressure_check.before_continuation(step)

    if pending_eval:
        mx.eval(*pending_eval)
        pending_eval.clear()

    sampled_positions_series = (
        mx.stack(sampled_positions)
        if sampled_positions
        else mx.zeros((0, retained_replicas, n_atoms, 3), dtype=positions.dtype)
    )
    sampled_velocities_series = (
        mx.stack(sampled_velocities)
        if sampled_velocities
        else mx.zeros((0, retained_replicas, n_atoms, 3), dtype=velocities.dtype)
    )
    sampled_steps_series = (
        mx.array(sampled_steps, dtype=mx.int32)
        if sampled_steps
        else mx.zeros((0,), dtype=mx.int32)
    )
    sampled_time_series = (
        mx.array(sampled_times, dtype=positions.dtype)
        if sampled_times
        else mx.zeros((0,), dtype=positions.dtype)
    )
    potential_energy_series = mx.stack(potential_energies)
    kinetic_energy_series = mx.stack(kinetic_energies)
    return _BatchedNVTResult(
        sampled_positions=sampled_positions_series,
        sampled_velocities=sampled_velocities_series,
        sampled_steps=sampled_steps_series,
        sampled_time=sampled_time_series,
        diagnostic_steps=mx.array(diagnostic_steps, dtype=mx.int32),
        diagnostic_time=mx.array(diagnostic_times, dtype=positions.dtype),
        potential_energy=potential_energy_series,
        kinetic_energy=kinetic_energy_series,
        total_energy=potential_energy_series + kinetic_energy_series,
        temperature=mx.stack(temperatures),
        pair_count=mx.stack(pair_counts),
        rebuild_count=mx.stack(rebuild_counts),
        constraint_max_error=mx.stack(constraint_errors),
        selected_potential_energy_by_term={
            name: mx.stack(energies) for name, energies in potential_energy_by_term.items()
        },
        final_state=state,
        target_temperature=temperature,
        sampled_replica_index=sampled_replica_index,
    )


def _excluded_pair_count(arrays: dict[str, Any], n_atoms: int) -> int:
    """Count unique valid excluded pairs across bonds and nonbonded exceptions."""

    if n_atoms < 2:
        return 0
    codes: list[np.ndarray] = []
    for key in ("bonds", "nonbonded_exception_pairs"):
        raw = arrays.get(key)
        if raw is None:
            continue
        try:
            arr = np.asarray(raw)
        except (TypeError, ValueError):
            continue
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
            continue
        if arr.dtype.kind not in {"i", "u"}:
            continue
        left = np.minimum(arr[:, 0], arr[:, 1]).astype(np.int64, copy=False)
        right = np.maximum(arr[:, 0], arr[:, 1]).astype(np.int64, copy=False)
        valid = (left >= 0) & (right < n_atoms) & (left < right)
        if np.any(valid):
            codes.append(left[valid] * np.int64(n_atoms) + right[valid])
    if not codes:
        return 0
    return int(np.unique(np.concatenate(codes)).size)


def _batched_replica_force_workspace_bytes(
    artifact: Any,
    *,
    atoms: int,
    replicas: int,
) -> int:
    """Estimate simultaneously live force workspace for one batched replica step.

    Returns the exact dense estimate on the ordinary cutoff path, and splits
    shared (1x) versus per-replica (Rx) storage when the artifact routes
    through an all-pairs nonbonded path under ``mx.vmap``.
    """

    from mlx_atomistic.artifacts import (
        _array_present,
        _metadata_electrostatics_mode,
        _metadata_lambda_value,
        _metadata_terms,
        _pme_config_from_artifact,
    )

    # The prepared force topology is shared across all mapped positions.
    dense_bytes = _dense_topology_bytes(atoms) + replicas * estimate_dense_nonbonded_bytes(
        atoms, components="combined"
    )
    requested_terms = _metadata_terms(artifact.metadata)

    def batched_bytes(shared: int, per_replica: int) -> int:
        single = shared + per_replica
        if single > DEFAULT_DENSE_MEMORY_BUDGET_BYTES:
            msg = (
                f"one replica of {atoms} atoms exceeds memory budget: "
                f"estimated_bytes={single}, "
                f"memory_budget_bytes={DEFAULT_DENSE_MEMORY_BUDGET_BYTES}. "
                "Use a smaller system or a workflow with a neighbor list."
            )
            raise MemoryError(msg)
        return shared + replicas * per_replica

    # Keep defensive estimates for artifact variants even when the public
    # solvated example rejects their combination of terms during validation.
    if "charmm_force_switch_nonbonded" in requested_terms:
        return batched_bytes(*_all_pairs_workspace_components(atoms, artifact.cell))
    restricted = "pair_restricted_lj_coulomb" in requested_terms
    total_pairs = atoms * (atoms - 1) // 2
    if not restricted and total_pairs > DEFAULT_EAGER_NONBONDED_PAIR_LIMIT:
        nonbonded_pairs = total_pairs - _excluded_pair_count(artifact.arrays, atoms)
        if nonbonded_pairs > DEFAULT_EAGER_NONBONDED_PAIR_LIMIT:
            return dense_bytes

    electrostatics_mode = _metadata_electrostatics_mode(artifact.metadata)
    protocol_metadata = dict(artifact.metadata.get("protocol_metadata", {}) or {})
    nonbonded_metadata = dict(protocol_metadata.get("nonbonded", {}) or {})
    switch_distance = artifact.metadata.get("switch_distance")
    if switch_distance is None:
        switch_distance = nonbonded_metadata.get("switch_distance")

    lambda_terms = requested_terms & {"soft_core_lj", "lambda_scaled_nonbonded"}
    has_soft_core = False
    if lambda_terms:
        lambda_term = (
            "soft_core_lj" if "soft_core_lj" in lambda_terms else "lambda_scaled_nonbonded"
        )
        lambda_lj = _metadata_lambda_value(
            artifact.metadata,
            "lambda_lj",
            term=lambda_term,
        )
        lambda_electrostatics = _metadata_lambda_value(
            artifact.metadata,
            "lambda_electrostatics",
            term=lambda_term,
        )
        has_soft_core = lambda_lj < 1.0 or lambda_electrostatics < 1.0

    overrides = 0
    if "nbfix_pair_overrides" in requested_terms:
        arrays = artifact.arrays
        if _array_present(arrays, "nbfix_pairs"):
            nbfix_pairs = np.asarray(arrays["nbfix_pairs"])
            if nbfix_pairs.ndim == 2 and nbfix_pairs.shape[1] == 2:
                overrides += int(nbfix_pairs.shape[0])
        if _array_present(arrays, "nbfix_type_pairs") and _array_present(arrays, "atom_types"):
            nbfix_type_pairs = np.asarray(arrays["nbfix_type_pairs"], dtype=str)
            if nbfix_type_pairs.ndim == 2 and nbfix_type_pairs.shape[1] == 2:
                atom_type_names = set(np.asarray(arrays["atom_types"], dtype=str).tolist())
                overrides += sum(
                    str(left) in atom_type_names and str(right) in atom_type_names
                    for left, right in nbfix_type_pairs.tolist()
                )
    if restricted:
        # Fixed lists bypass the eager topology limit. Exceptions are evaluated
        # separately even when the ordinary pair list is sparse.
        count = len(artifact.arrays.get("nonbonded_pairs", ()))
        count += len(artifact.arrays.get("nonbonded_exception_pairs", ()))
        return batched_bytes(*_listed_pair_workspace(count, artifact.cell, overrides))

    uses_all_pairs = (
        electrostatics_mode != "cutoff"
        or switch_distance is not None
        or has_soft_core
        or overrides > 0
    )
    if not uses_all_pairs:
        return dense_bytes

    pme_config = (
        _pme_config_from_artifact(artifact.metadata, artifact.arrays, required=True)
        if electrostatics_mode == "pme"
        else None
    )
    shared, per_replica = _all_pairs_workspace_components(
        atoms,
        artifact.cell,
        overrides=overrides,
        electrostatics=electrostatics_mode,
        pme_config=pme_config,
    )
    return batched_bytes(shared, per_replica)


def _make_batched_force_evaluator(
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    compile_evaluator: bool,
):
    def evaluate(batch_positions: mx.array):
        return mx.vmap(
            lambda pos: _energy_forces_from_terms(
                pos,
                force_terms,
                cell=cell,
                pairs=None,
            )
        )(batch_positions)

    return mx.compile(evaluate) if compile_evaluator else evaluate


def _make_batched_baoab_stepper(
    *,
    force_evaluator,
    constrain_step,
    project_velocities,
    cell: Cell | None,
    masses: mx.array,
    force_to_acceleration_scale: float,
    dt: float,
    velocity_decay: float,
    thermal_scale: mx.array,
    constraints: DistanceConstraints | None,
    compile_stepper: bool,
):
    def step(
        positions: mx.array,
        velocities: mx.array,
        forces: mx.array,
        key: mx.array,
    ):
        acceleration = force_to_acceleration_scale * forces / masses[None, :, None]
        velocities_half = velocities + 0.5 * dt * acceleration
        next_positions = positions + 0.5 * dt * velocities_half
        if cell is not None:
            next_positions = cell.wrap(next_positions)

        keys = mx.random.split(key, 2)
        next_key = keys[0]
        noise = mx.random.normal(velocities.shape, key=keys[1])
        thermostatted_velocities = velocity_decay * velocities_half + thermal_scale * noise

        next_positions = next_positions + 0.5 * dt * thermostatted_velocities
        if cell is not None:
            next_positions = cell.wrap(next_positions)
        constraint_error = _zero_constraint_error_batch(next_positions)
        if constraints is not None:
            next_positions, constraint_displacement, constraint_error = constrain_step(
                positions,
                next_positions,
            )
            thermostatted_velocities = thermostatted_velocities + constraint_displacement / dt

        potential_energy, next_forces = force_evaluator(next_positions)
        next_acceleration = force_to_acceleration_scale * next_forces / masses[None, :, None]
        next_velocities = thermostatted_velocities + 0.5 * dt * next_acceleration
        if constraints is not None:
            next_velocities = project_velocities(next_positions, next_velocities)
        return (
            next_positions,
            next_velocities,
            next_forces,
            potential_energy,
            constraint_error,
            next_key,
        )

    return mx.compile(step) if compile_stepper else step


def _make_constraint_projectors(
    constraints: DistanceConstraints | None,
    *,
    masses: mx.array,
    cell: Cell | None,
    replicas: int,
):
    """Return batched functions for the start positions, one drift and the velocities."""

    if constraints is None:
        def positions_identity(batch_positions):
            return batch_positions, _zero_constraint_error_batch(batch_positions)

        def step_identity(_batch_references, batch_positions):
            zero = mx.zeros_like(batch_positions)
            return batch_positions, zero, _zero_constraint_error_batch(batch_positions)

        def velocities_identity(_batch_positions, batch_velocities):
            return batch_velocities

        return positions_identity, step_identity, velocities_identity

    def project_positions(positions):
        return constraints.apply_positions(positions, masses, cell)

    def constrain_step(reference, predicted):
        return _constrained_position_step(
            constraints, reference, predicted, masses, cell, validate=True
        )

    def project_velocities(positions, velocities):
        return constraints.apply_velocities(positions, velocities, masses, cell)

    probe = mx.zeros((replicas, int(masses.shape[0]), 3))
    return (
        _batched_over_replicas(project_positions, probe),
        _batched_over_replicas(constrain_step, probe, probe),
        _batched_over_replicas(project_velocities, probe, probe),
    )


def _batched_over_replicas(function, *probe):
    """Vectorize a single-replica function, or loop when it cannot be vectorized."""

    compiled = mx.compile(mx.vmap(function))
    try:
        mx.eval(compiled(*probe))
    except Exception:
        return _replica_loop(function)
    return compiled


def _replica_loop(function):
    """Apply a single-replica function to each replica and stack the results."""

    def batched(*batches):
        results = [function(*arrays) for arrays in zip(*batches, strict=True)]
        if isinstance(results[0], tuple):
            return tuple(mx.stack(values) for values in zip(*results, strict=True))
        return mx.stack(results)

    return batched


def _initial_replica_velocities(
    prepared: PreparedSystem,
    *,
    masses: np.ndarray,
    positions: np.ndarray,
    replicas: int,
    temperature: float,
    seed: int,
    constraints: DistanceConstraints | None,
    cell: Cell | None,
    unit_system: MDUnitSystem,
) -> np.ndarray:
    velocities = []
    for replica in range(replicas):
        replica_velocities = _initialize_system_velocities(
            prepared,
            masses,
            temperature=temperature,
            seed=seed + replica,
            kinetic_energy_scale=unit_system.kinetic_energy_scale,
            boltzmann_constant=unit_system.boltzmann_constant,
        )
        replica_velocities = _project_and_rescale_velocities(
            replica_velocities,
            positions=positions,
            masses=masses,
            constraints=constraints,
            cell=cell,
            temperature=temperature,
            kinetic_energy_scale=unit_system.kinetic_energy_scale,
            boltzmann_constant=unit_system.boltzmann_constant,
        )
        velocities.append(replica_velocities)
    return np.stack(velocities).astype(np.float32)


def _batched_kinetic_energy(
    velocities: mx.array,
    masses: mx.array,
    *,
    kinetic_energy_scale: float,
) -> mx.array:
    return kinetic_energy_scale * 0.5 * mx.sum(
        masses[None, :, None] * velocities * velocities,
        axis=(1, 2),
    )


def _batched_temperature(
    kinetic_energy_value: mx.array,
    *,
    dof: int,
    boltzmann_constant: float,
) -> mx.array:
    return 2.0 * kinetic_energy_value / (dof * boltzmann_constant)


def _selected_energy_by_term(
    positions: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
) -> dict[str, mx.array]:
    _, _, energy_by_term = _energy_forces_by_term(
        positions,
        _named_force_terms(force_terms),
        cell=cell,
        pairs=None,
    )
    return energy_by_term


def _zero_constraint_error_batch(positions: mx.array) -> mx.array:
    return mx.sum(positions[:, :, 0] * 0.0, axis=1)


def _require_strict_int(
    value: object,
    *,
    name: str,
    minimum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer"
        raise ValueError(msg)
    result = int(value)
    if minimum is not None and result < minimum:
        bound = "positive" if minimum == 1 else f">= {minimum}"
        msg = f"{name} must be {bound}"
        raise ValueError(msg)
    return result


def _require_finite_float(
    value: object,
    *,
    name: str,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        msg = f"{name} must be a finite number"
        raise ValueError(msg)
    result = float(value)
    if not math.isfinite(result):
        msg = f"{name} must be finite"
        raise ValueError(msg)
    if strictly_positive and result <= 0.0:
        msg = f"{name} must be positive"
        raise ValueError(msg)
    if minimum is not None and result < minimum:
        msg = f"{name} must be >= {minimum}"
        raise ValueError(msg)
    return result


def _strict_int_equals(raw: object, expected: int) -> bool:
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        return False
    return int(raw) == expected


def _strict_float_equals(raw: object, expected: float) -> bool:
    # The writer stores round-trippable JSON numbers. Distinct input values
    # describe distinct requests, even for very small integration time steps.
    return type(raw) in (float, int) and raw == expected and math.isfinite(expected)


def _select_sampled_slice(
    array: mx.array,
    *,
    selected_replica: int,
    retain_all_replicas: bool,
) -> mx.array:
    """Return all replicas or a standalone 1-replica copy for the selected replica."""

    if retain_all_replicas:
        return array
    index = mx.array([selected_replica], dtype=mx.int32)
    return mx.take(array, index, axis=0)


def _scheduled_sample_count(steps: int, interval: int) -> int:
    return planned_sample_count(0, steps, interval, include_initial=True, include_final=True)


def _effective_water_count(prepared: PreparedSystem, fallback_water_count: int) -> int:
    """Return the actual water count of a PreparedSystem from arrays or metadata."""

    water_mask = np.asarray(prepared.water_mask, dtype=bool)
    if water_mask.size > 0:
        if not np.any(water_mask):
            return 0
        chain_ids = np.asarray(prepared.chain_ids, dtype=str)[water_mask]
        residue_ids = np.asarray(prepared.residue_ids, dtype=np.int64)[water_mask]
        return len(set(zip(chain_ids.tolist(), residue_ids.tolist(), strict=True)))
    selections_water = prepared.metadata.selections.get("water_count")
    if selections_water is not None:
        return int(selections_water)
    source_water = prepared.metadata.source.get("water_count")
    if source_water is not None:
        return int(source_water)
    return int(fallback_water_count)


def _prepared_system_fingerprint(
    prepared: PreparedSystem,
    *,
    compatibility_report: dict[str, Any] | None = None,
) -> str:
    """Return a deterministic SHA-256 hex digest over PreparedSystem inputs."""

    array_fields = sorted(
        (field_info for field_info in fields(prepared) if field_info.name != "metadata"),
        key=lambda field_info: field_info.name,
    )
    arrays = {item.name: np.asarray(getattr(prepared, item.name)) for item in array_fields}
    normalized_report = (
        normalize_compatibility_report(
            prepared.metadata.compatibility_report,
            source=prepared.metadata.source,
            parameter_source=prepared.metadata.parameter_source,
            arrays=arrays,
        )
        if compatibility_report is None
        else dict(compatibility_report)
    )

    digest = hashlib.sha256()
    meta_payload = {
        "artifact_version": int(prepared.metadata.artifact_version),
        "parameter_source": str(prepared.metadata.parameter_source),
        "units": dict(prepared.metadata.units),
        "pme_config": dict(prepared.metadata.pme_config),
        "protocol_metadata": dict(prepared.metadata.protocol_metadata),
        "compatibility_report": normalized_report,
    }
    meta_bytes = json.dumps(meta_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest.update(b"metadata:")
    digest.update(len(meta_bytes).to_bytes(8, "little"))
    digest.update(meta_bytes)

    for item in array_fields:
        arr = arrays[item.name]
        header = f"{item.name}:{arr.shape}:".encode()
        digest.update(header)
        if arr.dtype.kind in {"U", "S", "O"}:
            encoded = json.dumps(
                [str(entry) for entry in arr.ravel().tolist()],
                separators=(",", ":"),
            ).encode("utf-8")
            digest.update(b"str:")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
        else:
            canonical = np.ascontiguousarray(
                arr.astype(arr.dtype.newbyteorder("<"), copy=False)
            )
            digest.update(canonical.dtype.str.encode("utf-8"))
            digest.update(b":")
            if canonical.size:
                raw_view = memoryview(canonical).cast("B")
                digest.update(len(raw_view).to_bytes(8, "little"))
                digest.update(raw_view)
            else:
                digest.update((0).to_bytes(8, "little"))
    return digest.hexdigest()


def _select_replica_result(
    result: _BatchedNVTResult,
    selected_replica: int,
) -> _SelectedReplicaResult:
    if result.sampled_replica_index is not None:
        if result.sampled_replica_index != selected_replica:
            msg = (
                f"batched result only retained sampled frames for replica "
                f"{result.sampled_replica_index}, cannot select replica {selected_replica}"
            )
            raise ValueError(msg)
        sampled_positions = result.sampled_positions[:, 0]
        sampled_velocities = result.sampled_velocities[:, 0]
    else:
        sampled_positions = result.sampled_positions[:, selected_replica]
        sampled_velocities = result.sampled_velocities[:, selected_replica]
    return _SelectedReplicaResult(
        sampled_positions=sampled_positions,
        sampled_velocities=sampled_velocities,
        sampled_steps=result.sampled_steps,
        sampled_time=result.sampled_time,
        diagnostic_steps=result.diagnostic_steps,
        diagnostic_time=result.diagnostic_time,
        potential_energy=result.potential_energy[:, selected_replica],
        kinetic_energy=result.kinetic_energy[:, selected_replica],
        total_energy=result.total_energy[:, selected_replica],
        potential_energy_by_term=result.selected_potential_energy_by_term,
        temperature=result.temperature[:, selected_replica],
        pair_count=result.pair_count[:, selected_replica],
        rebuild_count=result.rebuild_count[:, selected_replica],
        constraint_max_error=result.constraint_max_error[:, selected_replica],
        final_state=SimulationState(
            positions=result.final_state.positions[selected_replica],
            velocities=result.final_state.velocities[selected_replica],
            masses=result.final_state.masses,
            forces=result.final_state.forces[selected_replica],
            step=result.final_state.step,
            time=result.final_state.time,
        ),
        target_temperature=result.target_temperature,
    )


def _replica_metadata(
    prepared: PreparedSystem,
    *,
    replicas: int,
    selected_replica: int,
    steps: int,
    dt: float,
    sample_interval: int,
    temperature: float,
    friction: float,
    seed: int,
    water_count: int,
    minimize_steps: int,
    equilibration_steps: int,
    restraint_k: float,
    constraint_max_iterations: int,
    diagnostic_interval: int,
    elapsed_wall_seconds: float,
    max_constraint_error_a: float | None = None,
    prepared_fingerprint: str | None = None,
    frames: int | None = None,
    diagnostic_points: int | None = None,
) -> dict[str, Any]:
    atoms_per_replica = prepared.atom_count
    resolved_frames = (
        _scheduled_sample_count(steps, sample_interval) if frames is None else int(frames)
    )
    resolved_diagnostic_points = (
        _scheduled_sample_count(steps, diagnostic_interval)
        if diagnostic_points is None
        else int(diagnostic_points)
    )
    resolved_water_count = _effective_water_count(prepared, water_count)
    resolved_fingerprint = (
        _prepared_system_fingerprint(prepared)
        if prepared_fingerprint is None
        else str(prepared_fingerprint)
    )
    return {
        "kind": SELECTED_REPLICA_KIND,
        "archive_role": ARCHIVE_ROLE_SELECTED,
        "engine": "mlx_atomistic",
        "source": "mlx_atomistic",
        "workflow": REPLICA_WORKFLOW,
        "base_workflow": SOLVATED_LIGAND_RECEPTOR_WORKFLOW,
        "dataset_id": "t4l-benzene-solvated-short-range-mlx",
        "prepared_artifact_version": prepared.metadata.artifact_version,
        "prepared_fingerprint": resolved_fingerprint,
        "parameter_source": prepared.metadata.parameter_source,
        "production_force_field": bool(
            prepared.metadata.compatibility_report.get("production_force_field", False)
        ),
        "replicas": replicas,
        "selected_replica": selected_replica,
        "atoms_per_replica": atoms_per_replica,
        "gpu_visible_atoms": atoms_per_replica * replicas,
        "gpu_visible_dense_pair_slots": atoms_per_replica * atoms_per_replica * replicas,
        "frames": resolved_frames,
        "diagnostic_points": resolved_diagnostic_points,
        "dt": dt,
        "steps": steps,
        "sample_interval": sample_interval,
        "temperature": temperature,
        "friction": friction,
        "seed": seed,
        "water_count": resolved_water_count,
        "ion_count": int(np.count_nonzero(prepared.ion_mask)),
        "restraint_k": restraint_k,
        "minimize_steps": minimize_steps,
        "equilibration_steps": equilibration_steps,
        "constraint_max_iterations": constraint_max_iterations,
        "max_constraint_error_A": max_constraint_error_a,
        "diagnostic_interval": diagnostic_interval,
        "elapsed_wall_seconds": elapsed_wall_seconds,
        "per_replica_steps_per_second": (
            steps / elapsed_wall_seconds if elapsed_wall_seconds > 0.0 else None
        ),
        "aggregate_integration_steps_per_second": (
            (steps * replicas) / elapsed_wall_seconds if elapsed_wall_seconds > 0.0 else None
        ),
        "simulated_time_ps": steps * dt,
        "simulated_ps_per_wall_second": (
            (steps * dt) / elapsed_wall_seconds if elapsed_wall_seconds > 0.0 else None
        ),
        "aggregate_simulated_ps_per_wall_second": (
            (steps * dt * replicas) / elapsed_wall_seconds
            if elapsed_wall_seconds > 0.0
            else None
        ),
        "units": prepared.metadata.units,
        "electrostatics_model": ELECTROSTATICS_MODEL,
        "pme": False,
        "npt_barostat": False,
        "runtime_note": (
            "Batched independent MLX NVT replicas of the same solvated "
            "ligand-receptor system. Trajectory output is opt-in."
        ),
        "warnings": prepared.metadata.warnings,
    }


def _save_all_replicas_trajectory(
    path: Path | BinaryIO,
    result: _BatchedNVTResult,
    *,
    symbols: tuple[str, ...],
    cell: Cell | None,
    metadata: dict[str, Any],
) -> None:
    if (
        result.sampled_replica_index is not None
        and int(result.final_state.positions.shape[0]) > 1
    ):
        msg = "cannot save all-replicas trajectory from a selected-replica-only result"
        raise ValueError(msg)
    if cell is None:
        cell_array = np.asarray([], dtype=np.float32)
    else:
        matrix = np.asarray(cell.matrix, dtype=np.float32)
        if np.array_equal(matrix, np.diag(np.diag(matrix))):
            cell_array = np.diag(matrix).copy()
        else:
            cell_array = matrix.copy()
    all_metadata = {
        **metadata,
        "kind": ALL_REPLICAS_KIND,
        "archive_role": ARCHIVE_ROLE_ALL_REPLICAS,
    }
    payload = {
        "sampled_positions": np.asarray(result.sampled_positions),
        "sampled_velocities": np.asarray(result.sampled_velocities),
        "sampled_steps": np.asarray(result.sampled_steps),
        "sampled_time": np.asarray(result.sampled_time),
        "diagnostic_steps": np.asarray(result.diagnostic_steps),
        "diagnostic_time": np.asarray(result.diagnostic_time),
        "potential_energy": np.asarray(result.potential_energy),
        "kinetic_energy": np.asarray(result.kinetic_energy),
        "total_energy": np.asarray(result.total_energy),
        "temperature": np.asarray(result.temperature),
        "pair_count": np.asarray(result.pair_count),
        "rebuild_count": np.asarray(result.rebuild_count),
        "constraint_max_error": np.asarray(result.constraint_max_error),
        "symbols": np.asarray(list(symbols), dtype=str),
        "cell": cell_array,
        "metadata_json": _encode_npz_json(all_metadata),
    }
    if hasattr(path, "write"):
        np.savez_compressed(path, **payload)
    else:
        _atomic_savez_compressed(Path(path), payload)


def _load_trajectory_metadata_and_shape(
    source: Path | io.BytesIO,
) -> tuple[dict[str, Any], tuple[int, ...]]:
    """Validate the archive layout without decompressing any coordinate series."""
    with zipfile.ZipFile(source, "r") as archive:
        info = archive.getinfo("metadata_json.npy")
        if info.file_size > 1 << 20:
            raise ValueError("oversized replica metadata")
        with archive.open(info) as stream:
            header = _read_npy_header(stream, member=info.filename, file_size=info.file_size)
            if header.dtype != np.uint8 or len(header.shape) != 1:
                raise ValueError("expected byte-encoded replica metadata")
            metadata = json.loads(stream.read(header.payload_bytes))
            if not isinstance(metadata, dict):
                raise ValueError("invalid replica metadata")
        shapes = {}
        for name, kind in (
            ("sampled_positions", "f"), ("sampled_velocities", "f"),
            ("sampled_steps", "iu"), ("sampled_time", "f"),
            ("diagnostic_steps", "iu"), ("diagnostic_time", "f"),
            ("potential_energy", "f"), ("kinetic_energy", "f"),
            ("total_energy", "f"), ("temperature", "f"),
            ("pair_count", "iu"), ("rebuild_count", "iu"), ("constraint_max_error", "f"),
        ):
            info = archive.getinfo(f"{name}.npy")
            with archive.open(info) as stream:
                header = _read_npy_header(stream, member=info.filename, file_size=info.file_size)
            if header.dtype.kind not in kind:
                raise ValueError(f"invalid {name} dtype")
            shapes[name] = header.shape
        shape = shapes["sampled_positions"]
        if (
            len(shape) not in (3, 4)
            or shapes["sampled_velocities"] != shape
            or shapes["sampled_steps"] != shape[:1]
            or shapes["sampled_time"] != shape[:1]
            or shapes["diagnostic_steps"] != (metadata.get("diagnostic_points"),)
            or shapes["diagnostic_time"] != shapes["diagnostic_steps"]
            or any(
                shapes[key] != shapes["diagnostic_steps"] + shape[1:-2]
                for key in (
                    "potential_energy", "kinetic_energy", "total_energy", "temperature",
                    "pair_count", "rebuild_count", "constraint_max_error",
                )
            )
        ):
            raise ValueError("inconsistent replica trajectory columns")
    return metadata, shape


def _matching_replica_metadata(
    path: Path,
    *,
    replicas: int,
    selected_replica: int,
    atoms_per_replica: int,
    steps: int,
    dt: float,
    sample_interval: int,
    water_count: int,
    minimize_steps: int,
    equilibration_steps: int,
    restraint_k: float,
    constraint_max_iterations: int,
    diagnostic_interval: int,
    temperature: float,
    friction: float,
    seed: int,
    prepared_fingerprint: str,
    expected_frames: int,
    expected_diagnostic_points: int,
    all_replicas: bool,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        metadata, sampled_positions_shape = _load_trajectory_metadata_and_shape(path)
    except (OSError, EOFError, KeyError, ValueError, TypeError, zipfile.BadZipFile):
        return None
    expected_kind = ALL_REPLICAS_KIND if all_replicas else SELECTED_REPLICA_KIND
    expected_role = ARCHIVE_ROLE_ALL_REPLICAS if all_replicas else ARCHIVE_ROLE_SELECTED
    expected_shape = (
        (int(expected_frames), int(replicas), int(atoms_per_replica), 3)
        if all_replicas
        else (int(expected_frames), int(atoms_per_replica), 3)
    )
    if sampled_positions_shape != expected_shape:
        return None
    if not isinstance(prepared_fingerprint, str) or not prepared_fingerprint:
        return None
    meta_fingerprint = metadata.get("prepared_fingerprint")
    if not isinstance(meta_fingerprint, str) or meta_fingerprint != prepared_fingerprint:
        return None
    matches = (
        metadata.get("source") == "mlx_atomistic"
        and metadata.get("workflow") == REPLICA_WORKFLOW
        and metadata.get("kind") == expected_kind
        and metadata.get("archive_role") == expected_role
        and _strict_int_equals(metadata.get("replicas"), replicas)
        and _strict_int_equals(metadata.get("selected_replica"), selected_replica)
        and _strict_int_equals(metadata.get("atoms_per_replica"), atoms_per_replica)
        and _strict_int_equals(metadata.get("steps"), steps)
        and _strict_float_equals(metadata.get("dt"), dt)
        and _strict_int_equals(metadata.get("sample_interval"), sample_interval)
        and _strict_int_equals(metadata.get("water_count"), water_count)
        and _strict_int_equals(metadata.get("minimize_steps"), minimize_steps)
        and _strict_int_equals(metadata.get("equilibration_steps"), equilibration_steps)
        and _strict_float_equals(metadata.get("restraint_k"), restraint_k)
        and _strict_int_equals(
            metadata.get("constraint_max_iterations"),
            constraint_max_iterations,
        )
        and _strict_int_equals(metadata.get("diagnostic_interval"), diagnostic_interval)
        and _strict_float_equals(metadata.get("temperature"), temperature)
        and _strict_float_equals(metadata.get("friction"), friction)
        and _strict_int_equals(metadata.get("seed"), seed)
        and _strict_int_equals(metadata.get("frames"), expected_frames)
        and _strict_int_equals(metadata.get("diagnostic_points"), expected_diagnostic_points)
    )
    return metadata if matches else None


def _load_trajectory_metadata(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        return _decode_npz_json(data["metadata_json"])


def _max_constraint_error(path: Path) -> float:
    with np.load(path, allow_pickle=False) as data:
        return float(np.max(np.asarray(data["constraint_max_error"], dtype=np.float32)))


def _directory_size_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _time_repeated(callable_obj, *, repeats: int) -> float:
    elapsed_ms = []
    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        values = callable_obj()
        if not isinstance(values, tuple):
            values = (values,)
        mx.eval(*values)
        elapsed_ms.append((time.perf_counter() - started) * 1000.0)
    return float(np.median(np.asarray(elapsed_ms, dtype=np.float64)))


def _write_profile_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


__all__ = [
    "ALL_REPLICAS_TRAJECTORY_NAME",
    "PROFILE_CSV_NAME",
    "PROFILE_JSON_NAME",
    "REPLICA_WORKFLOW",
    "ReplicaRunSummary",
    "profile_batched_components",
    "profile_ligand_receptor_performance",
    "run_ligand_receptor_replicas",
    "DEFAULT_CONSTRAINT_MAX_ITERATIONS",
]
