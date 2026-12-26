"""Run repeatable full-MD performance benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic.benchmarks import (
    default_benchmark_command,
    get_hardware_info,
    normalize_benchmark_payload,
    normalize_benchmark_row,
)
from mlx_atomistic.benchmarks._paths import SAME_WORKLOAD_OUTPUT_ROOT
from mlx_atomistic.initialize import fcc_lattice, thermal_velocities
from mlx_atomistic.io import trajectory_record_from_result
from mlx_atomistic.md import (
    RUNTIME_SYNC_REASONS,
    LangevinThermostat,
    LennardJonesPotential,
    SimulationConfig,
    simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.nonbonded import (
    DEFAULT_FULL_LOOP_DENSE_THRESHOLD,
    FullLoopNonbondedPolicy,
    NonbondedBackend,
    choose_full_loop_nonbonded_policy,
    estimate_dense_nonbonded_bytes,
)
from mlx_atomistic.runtime import get_runtime_info
from mlx_atomistic.validation import build_platform_validation_evidence

BenchmarkMode = Literal["auto", "dense", "dynamic-neighbor"]
S5_LARGE_BENCHMARK_SIZES: tuple[int, ...] = (5000,)
COMMAND = default_benchmark_command("md_performance")
COMPARISON_OUTPUT_ROOT = SAME_WORKLOAD_OUTPUT_ROOT.as_posix()


@dataclass(frozen=True)
class MDPerformanceResult:
    """One full-MD benchmark row."""

    case: str
    mode: str
    particles: int
    replicas: int
    steps: int
    dt: float
    simulated_ps: float
    wall_s: float
    steps_per_s: float
    ps_per_s: float
    frames: int
    diagnostic_points: int
    backend: str
    estimated_dense_bytes: int
    final_pair_count: int
    rebuild_count: int
    max_constraint_error: float
    energy_drift: float
    relative_energy_drift: float
    mean_temperature: float
    final_temperature: float
    max_rss_mb: float
    finite: bool
    benchmark_name: str = "md_performance"
    fixture: str = ""
    atom_count: int = 0
    step_count: int = 0
    selected_backend: str = ""
    selected_policy: str = ""
    selected_representation: str = ""
    neighbor_backend: str | None = None
    neighbor_candidate_count: int | None = None
    compact_pair_count: int = 0
    candidate_waste_count: int | None = None
    candidate_waste_fraction: float | None = None
    compaction_backend: str | None = None
    fallback_reason: str | None = None
    neighbor_build_wall_s: float = 0.0
    neighbor_update_wall_s: float = 0.0
    force_eval_wall_s: float = 0.0
    force_eval_ms_per_step: float = 0.0
    sample_interval: int = 0
    diagnostic_interval: int = 0
    evaluation_interval: int = 0
    neighbor_check_interval: int = 0
    reporting_cadence: str = ""
    sync_cadence: str = ""
    materialized_frame_count: int = 0
    diagnostic_sync_count: int = 0
    evaluation_sync_count: int = 0
    runtime_sync_reason_counts: dict[str, int] = field(default_factory=dict)
    runtime_sync_reason_wall_s: dict[str, float] = field(default_factory=dict)
    runtime_materialization_reason_counts: dict[str, int] = field(default_factory=dict)
    runtime_materialization_reason_wall_s: dict[str, float] = field(default_factory=dict)
    policy_evidence: str = ""
    policy_blocker: str | None = None
    timing_boundary: str = "pure_compute_in_memory"
    timing_schema_version: str = "v2"
    use_fused_kernel_requested: bool = False
    use_fused_kernel_active: bool = False
    requested_lj_route: str = ""
    actual_lj_route: str = ""

    def to_dict(self) -> dict:
        """Return a JSON- and CSV-safe row."""

        return asdict(self)


def _parse_ints(value: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not values or any(item <= 0 for item in values):
        msg = "value must contain positive integers"
        raise ValueError(msg)
    return values


def _with_large_sizes(sizes: tuple[int, ...]) -> tuple[int, ...]:
    """Return sizes plus the S5 large benchmark case without duplicates."""

    return tuple(dict.fromkeys((*sizes, *S5_LARGE_BENCHMARK_SIZES)))


def _max_rss_mb() -> float:
    # macOS reports ru_maxrss in bytes while Linux reports KiB.
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _finite_result(result) -> bool:
    arrays = [
        np.asarray(result.sampled_positions),
        np.asarray(result.potential_energy),
        np.asarray(result.kinetic_energy),
        np.asarray(result.total_energy),
        np.asarray(result.temperature),
        np.asarray(result.constraint_max_error),
    ]
    return all(array.size > 0 and bool(np.all(np.isfinite(array))) for array in arrays)


def _candidate_waste(
    *,
    candidate_count: int | None,
    pair_count: int,
) -> tuple[int | None, float | None]:
    if candidate_count is None:
        return None, None
    waste = max(0, int(candidate_count) - int(pair_count))
    fraction = waste / float(candidate_count) if candidate_count > 0 else 0.0
    return waste, fraction


def _cadence_label(
    *,
    sample_interval: int,
    diagnostic_interval: int,
    evaluation_interval: int,
) -> str:
    return (
        f"samples:{sample_interval}; diagnostics:{diagnostic_interval}; "
        f"mx_eval:{evaluation_interval}; final:always"
    )


def _evaluation_sync_count(*, steps: int, evaluation_interval: int) -> int:
    if steps <= 0:
        return 0
    regular = steps // evaluation_interval
    return regular if steps % evaluation_interval == 0 else regular + 1


def _runtime_sync_fields_from_report(report: dict) -> dict:
    return {
        "runtime_sync_reason_counts": {
            reason: int(report.get(f"runtime_sync_{reason}_count") or 0)
            for reason in RUNTIME_SYNC_REASONS
        },
        "runtime_sync_reason_wall_s": {
            reason: float(report.get(f"runtime_sync_{reason}_wall_seconds") or 0.0)
            for reason in RUNTIME_SYNC_REASONS
        },
        "runtime_materialization_reason_counts": {
            reason: int(report.get(f"runtime_materialization_{reason}_count") or 0)
            for reason in RUNTIME_SYNC_REASONS
        },
        "runtime_materialization_reason_wall_s": {
            reason: float(report.get(f"runtime_materialization_{reason}_wall_seconds") or 0.0)
            for reason in RUNTIME_SYNC_REASONS
        },
    }


def _can_run_fused_metal_lj() -> tuple[bool, str | None]:
    """Return whether the fused Metal LJ kernel can run on the active device."""

    if not mx.metal.is_available():
        return False, "metal_unavailable"
    if mx.default_device() != mx.gpu:
        return False, "cpu_default_device"
    return True, None


def _baseline_fields_from_report(
    report: dict,
    *,
    case: str,
    policy: FullLoopNonbondedPolicy,
    particles: int,
    steps: int,
    sample_interval: int,
    diagnostic_interval: int,
    evaluation_interval: int,
    neighbor_check_interval: int,
    frames: int,
    diagnostic_points: int,
    selected_backend_override: str | None = None,
    fallback_reason_override: str | None = None,
) -> dict:
    pair_count = int(report.get("pair_count") or 0)
    compact_pair_count = int(report.get("compact_pair_count") or pair_count)
    candidate_count_raw = report.get("candidate_count")
    candidate_count = None if candidate_count_raw is None else int(candidate_count_raw)
    waste_raw = report.get("candidate_waste_count")
    waste_fraction_raw = report.get("candidate_waste_fraction")
    if waste_raw is None or waste_fraction_raw is None:
        waste, waste_fraction = _candidate_waste(
            candidate_count=candidate_count,
            pair_count=compact_pair_count,
        )
    else:
        waste = int(waste_raw)
        waste_fraction = float(waste_fraction_raw)
    force_eval_wall_s = float(report.get("force_evaluation_wall_seconds") or 0.0)
    return {
        "fixture": case,
        "atom_count": particles,
        "step_count": steps,
        "selected_backend": selected_backend_override or policy.selected_backend,
        "selected_policy": policy.selected_policy,
        "selected_representation": str(report.get("representation_kind") or "unknown"),
        "neighbor_backend": None
        if report.get("backend") == "dense_all_pairs"
        else str(report.get("backend")),
        "neighbor_candidate_count": candidate_count,
        "compact_pair_count": compact_pair_count,
        "candidate_waste_count": waste,
        "candidate_waste_fraction": waste_fraction,
        "compaction_backend": report.get("compaction_backend"),
        "fallback_reason": report.get("fallback_reason") or fallback_reason_override,
        "neighbor_build_wall_s": float(report.get("neighbor_rebuild_wall_seconds") or 0.0),
        "neighbor_update_wall_s": float(report.get("neighbor_update_wall_seconds") or 0.0),
        "force_eval_wall_s": force_eval_wall_s,
        "force_eval_ms_per_step": force_eval_wall_s * 1000.0 / max(steps, 1),
        "sample_interval": sample_interval,
        "diagnostic_interval": diagnostic_interval,
        "evaluation_interval": evaluation_interval,
        "neighbor_check_interval": neighbor_check_interval,
        "reporting_cadence": _cadence_label(
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=evaluation_interval,
        ),
        "sync_cadence": _cadence_label(
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=evaluation_interval,
        ),
        "materialized_frame_count": frames,
        "diagnostic_sync_count": diagnostic_points,
        "evaluation_sync_count": _evaluation_sync_count(
            steps=steps,
            evaluation_interval=evaluation_interval,
        ),
        **_runtime_sync_fields_from_report(report),
        "policy_evidence": policy.evidence,
        "policy_blocker": policy.blocker,
    }


def _batched_lj_energy_forces(
    positions: mx.array,
    cell,
    *,
    epsilon: float = 1.0,
    sigma: float = 1.0,
    cutoff: float | None = 2.5,
    shift: bool = True,
) -> tuple[mx.array, mx.array]:
    displacement = positions[:, :, None, :] - positions[:, None, :, :]
    if cell is not None:
        displacement = cell.minimum_image(displacement)
    r2 = mx.sum(displacement * displacement, axis=-1)
    pair_mask = r2 > 0.0
    if cutoff is not None:
        pair_mask = pair_mask & (r2 < cutoff * cutoff)

    safe_r2 = mx.where(pair_mask, r2, 1.0)
    sigma2_over_r2 = (sigma * sigma) / safe_r2
    inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
    inv_r12 = inv_r6 * inv_r6
    pair_energy = 4.0 * epsilon * (inv_r12 - inv_r6)
    if shift and cutoff is not None:
        sigma2_over_rc2 = (sigma * sigma) / (cutoff * cutoff)
        inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
        inv_rc12 = inv_rc6 * inv_rc6
        pair_energy = pair_energy - 4.0 * epsilon * (inv_rc12 - inv_rc6)
    pair_energy = mx.where(pair_mask, pair_energy, 0.0)
    scalar = 24.0 * epsilon * (2.0 * inv_r12 - inv_r6) / safe_r2
    scalar = mx.where(pair_mask, scalar, 0.0)
    forces = mx.sum(scalar[:, :, :, None] * displacement, axis=2)
    return 0.5 * mx.sum(pair_energy, axis=(1, 2)), forces


def _batched_kinetic_energy(velocities: mx.array) -> mx.array:
    return 0.5 * mx.sum(velocities * velocities, axis=(1, 2))


def _batched_temperature(velocities: mx.array) -> mx.array:
    dof = max(1, int(velocities.shape[1]) * 3 - 3)
    return 2.0 * _batched_kinetic_energy(velocities) / dof


def run_synthetic_case(
    *,
    particles: int,
    steps: int,
    dt: float,
    mode: BenchmarkMode = "auto",
    dense_threshold: int = DEFAULT_FULL_LOOP_DENSE_THRESHOLD,
    sample_interval: int | None = None,
    diagnostic_interval: int | None = None,
    evaluation_interval: int = 25,
    neighbor_check_interval: int = 1,
    # Skin 1.2 (reduced units) measured on M5 Max (50k LJ, 2026-06-19): a larger
    # Verlet skin trades cheap extra pairs for far fewer expensive host rebuilds.
    # Pareto-better than the old 0.4 for both the op-chain (+33%) and the fused
    # kernel (+148%); matches the published same-workload-lj-scaling report. See
    # memory/project_perf_levers_measured.md.
    neighbor_skin: float = 1.2,
    block_size: int = 1,
    use_fused_kernel: bool = False,
    temperature: float = 1.0,
    friction: float = 0.5,
    density: float = 0.8,
    seed: int = 11,
) -> MDPerformanceResult:
    """Run one synthetic LJ NVT benchmark case."""

    if sample_interval is None:
        sample_interval = max(1, steps)
    if diagnostic_interval is None:
        diagnostic_interval = max(1, sample_interval)
    if evaluation_interval <= 0:
        msg = "evaluation_interval must be positive"
        raise ValueError(msg)
    if not np.isfinite(neighbor_skin) or neighbor_skin < 0.0:
        msg = "neighbor_skin must be finite and non-negative"
        raise ValueError(msg)
    if use_fused_kernel and mode == "dense":
        msg = "--fused-lj requires neighbor-list execution and cannot be used with --mode dense"
        raise ValueError(msg)
    positions, cell = fcc_lattice(particles, density=density)
    velocities = thermal_velocities(particles, temperature=temperature, seed=seed)

    policy = choose_full_loop_nonbonded_policy(
        mode=mode,
        n_atoms=particles,
        cutoff=2.5,
        cell_provided=True,
        dense_threshold=dense_threshold,
    )
    requested_lj_route = (
        "fused_metal_lj"
        if use_fused_kernel
        else ("neighbor_pair_op_chain" if policy.use_neighbor_list else "dense_lj")
    )
    fused_active = False
    fused_fallback: str | None = None
    if use_fused_kernel:
        if not policy.use_neighbor_list:
            fused_fallback = "dense_policy_below_threshold"
        elif policy.neighbor_backend != "mlx_cell_pairs":
            fused_fallback = f"unsupported_neighbor_backend:{policy.neighbor_backend}"
        elif cell is None or not cell.is_orthorhombic:
            fused_fallback = "non_orthorhombic_cell"
        else:
            fused_active, fused_fallback = _can_run_fused_metal_lj()

    backend: NonbondedBackend = policy.potential_backend
    potential = LennardJonesPotential(
        cutoff=2.5, backend=backend, use_fused_kernel=fused_active
    )
    neighbor_manager = (
        NeighborListManager(
            cell,
            cutoff=potential.cutoff or 2.5,
            skin=neighbor_skin,
            check_interval=neighbor_check_interval,
            backend=policy.neighbor_backend or "auto",
        )
        if policy.use_neighbor_list
        else None
    )

    config = SimulationConfig(
        dt=dt,
        steps=steps,
        sample_interval=sample_interval,
        diagnostic_interval=diagnostic_interval,
        evaluation_interval=evaluation_interval,
        compile_force_evaluator=neighbor_manager is None,
        block_size=block_size,
    )
    mx.eval(positions, velocities)
    start = perf_counter()
    result = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        neighbor_manager=neighbor_manager,
        config=config,
        thermostat=LangevinThermostat(temperature=temperature, friction=friction, seed=seed),
    )
    mx.eval(
        result.sampled_positions,
        result.sampled_velocities,
        result.total_energy,
        result.temperature,
        result.constraint_max_error,
        result.pair_count,
        result.rebuild_count,
    )
    wall_s = perf_counter() - start

    total_energy = np.asarray(result.total_energy, dtype=np.float64)
    initial_energy = float(total_energy[0])
    energy_drift = float(total_energy[-1] - initial_energy)
    relative_energy_drift = energy_drift / max(abs(initial_energy), 1e-12)
    simulated_ps = steps * dt
    report = result.nonbonded_report
    rep_kind = str(report.get("representation_kind") or "unknown")
    report_backend = str(report.get("backend") or "")
    final_pair_count = int(np.asarray(result.pair_count)[-1])
    compact_pairs = int(report.get("compact_pair_count") or final_pair_count)
    if fused_active:
        if not policy.use_neighbor_list or report_backend == "dense_all_pairs":
            fused_active = False
            fused_fallback = "dense_report_backend"
        elif rep_kind != "pairs":
            fused_active = False
            fused_fallback = f"unexpected_representation:{rep_kind}"
        elif final_pair_count <= 0 or compact_pairs <= 0:
            fused_active = False
            fused_fallback = "empty_pair_list_no_kernel_launch"
    if fused_active:
        actual_lj_route = "fused_metal_lj"
    elif not policy.use_neighbor_list or report_backend == "dense_all_pairs":
        actual_lj_route = "dense_lj"
    elif rep_kind == "blocks":
        actual_lj_route = "neighbor_block_op_chain"
    elif final_pair_count <= 0 or compact_pairs <= 0:
        actual_lj_route = "empty_pairs_short_circuit"
    else:
        actual_lj_route = "neighbor_pair_op_chain"
    effective_backend = (
        f"{policy.selected_backend}+fused_lj" if fused_active else policy.selected_backend
    )
    frames = int(np.asarray(result.sampled_positions).shape[0])
    diagnostic_points = int(np.asarray(result.diagnostic_steps).shape[0])
    return MDPerformanceResult(
        case="synthetic_lj",
        mode=mode,
        particles=particles,
        replicas=1,
        steps=steps,
        dt=dt,
        simulated_ps=simulated_ps,
        wall_s=wall_s,
        steps_per_s=steps / wall_s if wall_s > 0.0 else 0.0,
        ps_per_s=simulated_ps / wall_s if wall_s > 0.0 else 0.0,
        frames=frames,
        diagnostic_points=diagnostic_points,
        backend=effective_backend,
        estimated_dense_bytes=estimate_dense_nonbonded_bytes(particles, components="lj"),
        final_pair_count=final_pair_count,
        rebuild_count=int(np.asarray(result.rebuild_count)[-1]),
        max_constraint_error=float(np.max(np.asarray(result.constraint_max_error))),
        energy_drift=energy_drift,
        relative_energy_drift=relative_energy_drift,
        mean_temperature=float(np.mean(np.asarray(result.temperature))),
        final_temperature=float(np.asarray(result.temperature)[-1]),
        max_rss_mb=_max_rss_mb(),
        finite=_finite_result(result),
        use_fused_kernel_requested=bool(use_fused_kernel),
        use_fused_kernel_active=fused_active,
        requested_lj_route=requested_lj_route,
        actual_lj_route=actual_lj_route,
        **_baseline_fields_from_report(
            report,
            case="synthetic_lj",
            policy=policy,
            particles=particles,
            steps=steps,
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=evaluation_interval,
            neighbor_check_interval=neighbor_check_interval,
            frames=frames,
            diagnostic_points=diagnostic_points,
            selected_backend_override=effective_backend,
            fallback_reason_override=fused_fallback,
        ),
    )


def run_batched_synthetic_case(
    *,
    particles: int,
    replicas: int,
    steps: int,
    dt: float,
    sample_interval: int | None = None,
    diagnostic_interval: int | None = None,
    evaluation_interval: int = 25,
    temperature: float = 1.0,
    friction: float = 0.5,
    density: float = 0.8,
    seed: int = 11,
) -> MDPerformanceResult:
    """Run a dense LJ NVT benchmark with independent replicas in one MLX graph."""

    if replicas <= 0:
        msg = "replicas must be positive"
        raise ValueError(msg)
    if evaluation_interval <= 0:
        msg = "evaluation_interval must be positive"
        raise ValueError(msg)
    if sample_interval is None:
        sample_interval = max(1, steps)
    if diagnostic_interval is None:
        diagnostic_interval = max(1, sample_interval)

    base_positions, cell = fcc_lattice(particles, density=density)
    positions = mx.stack([base_positions for _ in range(replicas)])
    velocities = mx.stack(
        [
            thermal_velocities(particles, temperature=temperature, seed=seed + replica)
            for replica in range(replicas)
        ]
    )
    potential_energy, forces = _batched_lj_energy_forces(positions, cell)
    sampled_positions = [positions]
    diagnostic_steps = [0]
    total_energies = [potential_energy + _batched_kinetic_energy(velocities)]
    temperatures = [_batched_temperature(velocities)]

    key = mx.random.key(seed)
    velocity_decay = float(np.exp(-friction * dt))
    noise_scale = float(np.sqrt((1.0 - velocity_decay * velocity_decay) * temperature))
    mx.eval(
        positions,
        velocities,
        potential_energy,
        forces,
        total_energies[0],
        temperatures[0],
        key,
    )
    start = perf_counter()
    for step in range(1, steps + 1):
        velocities_half = velocities + 0.5 * dt * forces
        positions = positions + 0.5 * dt * velocities_half
        positions = cell.wrap(positions)
        keys = mx.random.split(key, 2)
        key = keys[0]
        noise = mx.random.normal(velocities.shape, key=keys[1])
        velocities = velocity_decay * velocities_half + noise_scale * noise
        positions = positions + 0.5 * dt * velocities
        positions = cell.wrap(positions)
        potential_energy, forces = _batched_lj_energy_forces(positions, cell)
        velocities = velocities + 0.5 * dt * forces

        if step % sample_interval == 0 or step == steps:
            sampled_positions.append(positions)
        if step % diagnostic_interval == 0 or step == steps:
            diagnostic_steps.append(step)
            total_energies.append(potential_energy + _batched_kinetic_energy(velocities))
            temperatures.append(_batched_temperature(velocities))
        if step % evaluation_interval == 0 or step == steps:
            mx.eval(positions, velocities, forces, potential_energy)

    sampled_positions_array = mx.stack(sampled_positions)
    total_energy_array = mx.stack(total_energies)
    temperature_array = mx.stack(temperatures)
    mx.eval(sampled_positions_array, total_energy_array, temperature_array)
    wall_s = perf_counter() - start

    total_energy = np.asarray(total_energy_array, dtype=np.float64)
    per_replica_drift = total_energy[-1] - total_energy[0]
    mean_initial_energy = float(np.mean(total_energy[0]))
    energy_drift = float(np.mean(per_replica_drift))
    relative_energy_drift = energy_drift / max(abs(mean_initial_energy), 1e-12)
    simulated_ps = steps * dt
    return MDPerformanceResult(
        case="synthetic_lj_replicas",
        mode="batched-dense",
        particles=particles,
        replicas=replicas,
        steps=steps,
        dt=dt,
        simulated_ps=simulated_ps,
        wall_s=wall_s,
        steps_per_s=(steps * replicas) / wall_s if wall_s > 0.0 else 0.0,
        ps_per_s=(simulated_ps * replicas) / wall_s if wall_s > 0.0 else 0.0,
        frames=int(sampled_positions_array.shape[0]),
        diagnostic_points=len(diagnostic_steps),
        backend="batched_mlx_dense",
        estimated_dense_bytes=replicas * estimate_dense_nonbonded_bytes(
            particles,
            components="lj",
        ),
        final_pair_count=particles * (particles - 1) // 2,
        rebuild_count=0,
        max_constraint_error=0.0,
        energy_drift=energy_drift,
        relative_energy_drift=relative_energy_drift,
        mean_temperature=float(np.mean(np.asarray(temperature_array))),
        final_temperature=float(np.mean(np.asarray(temperature_array[-1]))),
        max_rss_mb=_max_rss_mb(),
        finite=bool(
            np.all(np.isfinite(np.asarray(sampled_positions_array)))
            and np.all(np.isfinite(total_energy))
            and np.all(np.isfinite(np.asarray(temperature_array)))
        ),
        fixture="synthetic_lj_replicas",
        atom_count=particles,
        step_count=steps,
        selected_backend="batched_mlx_dense",
        selected_policy="batched-dense",
        selected_representation="dense_all_pairs",
        neighbor_candidate_count=particles * (particles - 1) // 2,
        compact_pair_count=particles * (particles - 1) // 2,
        candidate_waste_count=0,
        candidate_waste_fraction=0.0,
        force_eval_wall_s=wall_s,
        force_eval_ms_per_step=wall_s * 1000.0 / max(steps, 1),
        sample_interval=sample_interval,
        diagnostic_interval=diagnostic_interval,
        evaluation_interval=evaluation_interval,
        reporting_cadence=_cadence_label(
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=evaluation_interval,
        ),
        sync_cadence=_cadence_label(
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=evaluation_interval,
        ),
        materialized_frame_count=int(sampled_positions_array.shape[0]),
        diagnostic_sync_count=len(diagnostic_steps),
        evaluation_sync_count=_evaluation_sync_count(
            steps=steps,
            evaluation_interval=evaluation_interval,
        ),
        requested_lj_route="batched_dense_lj",
        actual_lj_route="batched_dense_lj",
    )


def run_atp_case(
    *,
    prepared: Path | object,
    steps: int,
    dt: float,
    sample_interval: int,
    diagnostic_interval: int,
    constraint_max_iterations: int,
    require_production: bool = True,
) -> MDPerformanceResult:
    """Run the prepared ATP-pocket benchmark through mlx_atomistic.prep in memory."""

    from mlx_atomistic.prep.io import load_prepared_system
    from mlx_atomistic.prep.runner import run_mlx

    if isinstance(prepared, (str, Path)):
        prepared_system = load_prepared_system(Path(prepared))
    else:
        prepared_system = prepared

    mx.synchronize()
    start = perf_counter()
    result = run_mlx(
        prepared_system,
        out=None,
        retain_sampled_frames=True,
        steps=steps,
        sample_interval=sample_interval,
        dt=dt,
        require_production=require_production,
        minimize_steps=0,
        equilibration_steps=0,
        constraint_max_iterations=constraint_max_iterations,
        diagnostic_interval=diagnostic_interval,
    )
    mx.eval(
        result.final_state.positions,
        result.final_state.velocities,
        result.final_state.forces,
        result.sampled_positions,
        result.total_energy,
        result.temperature,
        result.constraint_max_error,
    )
    wall_s = perf_counter() - start

    symbols = tuple(str(item) for item in prepared_system.symbols.tolist())
    cell = getattr(result, "final_cell", None)
    record = trajectory_record_from_result(
        result,
        symbols=symbols,
        cell=cell,
    )

    sampled_positions = np.asarray(record.sampled_positions)
    total_energy = np.asarray(record.total_energy, dtype=np.float64)
    temperature = np.asarray(record.temperature, dtype=np.float64)
    constraint_max_error = np.asarray(record.constraint_max_error, dtype=np.float64)
    pair_count = np.asarray(record.pair_count)
    rebuild_count = np.asarray(record.rebuild_count)
    if (
        sampled_positions.ndim != 3
        or sampled_positions.shape[0] <= 0
        or total_energy.size <= 0
        or temperature.size <= 0
        or constraint_max_error.size <= 0
        or pair_count.size <= 0
        or rebuild_count.size <= 0
    ):
        msg = "ATP benchmark produced empty simulation diagnostics"
        raise ValueError(msg)

    initial_energy = float(total_energy[0])
    energy_drift = float(total_energy[-1] - initial_energy)
    relative_energy_drift = energy_drift / max(abs(initial_energy), 1e-12)
    particles = int(sampled_positions.shape[1])
    simulated_ps = steps * dt
    return MDPerformanceResult(
        case="atp_pocket",
        mode="production_mlx",
        particles=particles,
        replicas=1,
        steps=steps,
        dt=dt,
        simulated_ps=simulated_ps,
        wall_s=wall_s,
        steps_per_s=steps / wall_s if wall_s > 0.0 else 0.0,
        ps_per_s=simulated_ps / wall_s if wall_s > 0.0 else 0.0,
        frames=int(sampled_positions.shape[0]),
        diagnostic_points=int(np.asarray(record.diagnostic_steps).shape[0]),
        backend="artifact_force_terms",
        estimated_dense_bytes=estimate_dense_nonbonded_bytes(particles, components="combined"),
        final_pair_count=int(pair_count[-1]),
        rebuild_count=int(rebuild_count[-1]),
        max_constraint_error=float(np.max(constraint_max_error)),
        energy_drift=energy_drift,
        relative_energy_drift=relative_energy_drift,
        mean_temperature=float(np.mean(temperature)),
        final_temperature=float(temperature[-1]),
        max_rss_mb=_max_rss_mb(),
        finite=bool(
            np.all(np.isfinite(sampled_positions))
            and np.all(np.isfinite(total_energy))
            and np.all(np.isfinite(temperature))
            and np.all(np.isfinite(constraint_max_error))
        ),
        fixture="atp_pocket",
        atom_count=particles,
        step_count=steps,
        selected_backend="artifact_force_terms",
        selected_policy="production_mlx",
        selected_representation="artifact_force_terms",
        compact_pair_count=int(pair_count[-1]),
        sample_interval=sample_interval,
        diagnostic_interval=diagnostic_interval,
        evaluation_interval=25,
        reporting_cadence=_cadence_label(
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=25,
        ),
        sync_cadence=_cadence_label(
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=25,
        ),
        materialized_frame_count=int(sampled_positions.shape[0]),
        diagnostic_sync_count=int(np.asarray(record.diagnostic_steps).shape[0]),
        evaluation_sync_count=_evaluation_sync_count(steps=steps, evaluation_interval=25),
        timing_boundary="pure_compute_in_memory",
        timing_schema_version="v2",
        requested_lj_route="artifact_force_terms",
        actual_lj_route="artifact_force_terms",
    )


def build_payload(
    *,
    sizes: tuple[int, ...],
    steps: int,
    dt: float,
    mode: BenchmarkMode,
    dense_threshold: int,
    sample_interval: int,
    diagnostic_interval: int,
    evaluation_interval: int = 25,
    neighbor_check_interval: int = 1,
    neighbor_skin: float = 1.2,  # see run_synthetic_case: rebuild-vs-pairs tradeoff
    replicas: int = 1,
    include_atp: bool = False,
    prepared: Path | None = None,
    constraint_max_iterations: int = 4,
    block_size: int = 1,
    use_fused_kernel: bool = False,
) -> dict:
    """Run the selected benchmark cases and return a payload."""

    if use_fused_kernel:
        if replicas != 1:
            msg = "--fused-lj requires --replicas 1"
            raise ValueError(msg)
        if mode == "dense":
            msg = "--fused-lj requires neighbor-list execution and cannot be used with --mode dense"
            raise ValueError(msg)
        if include_atp:
            msg = (
                "--fused-lj applies only to synthetic LJ cases and cannot be "
                "combined with --include-atp"
            )
            raise ValueError(msg)

    if replicas == 1:
        cases = [
            run_synthetic_case(
                particles=size,
                steps=steps,
                dt=dt,
                mode=mode,
                dense_threshold=dense_threshold,
                sample_interval=sample_interval,
                diagnostic_interval=diagnostic_interval,
                evaluation_interval=evaluation_interval,
                neighbor_check_interval=neighbor_check_interval,
                neighbor_skin=neighbor_skin,
                block_size=block_size,
                use_fused_kernel=use_fused_kernel,
            )
            for size in sizes
        ]
    else:
        cases = [
            run_batched_synthetic_case(
                particles=size,
                replicas=replicas,
                steps=steps,
                dt=dt,
                sample_interval=sample_interval,
                diagnostic_interval=diagnostic_interval,
                evaluation_interval=evaluation_interval,
            )
            for size in sizes
        ]
    if include_atp:
        if prepared is None:
            msg = "--include-atp requires --prepared"
            raise ValueError(msg)
        cases.append(
            run_atp_case(
                prepared=prepared,
                steps=steps,
                dt=dt,
                sample_interval=sample_interval,
                diagnostic_interval=diagnostic_interval,
                constraint_max_iterations=constraint_max_iterations,
            )
        )

    rows = []
    for case in cases:
        row = normalize_benchmark_row(
            case.to_dict(),
            benchmark_name="md_performance",
            timing_metric="steps_per_s",
        )
        if row.get("case") == "synthetic_lj":
            row.update(
                {
                    "comparison_pair_id": "lj-synthetic-loop",
                    "comparison_role": "mlx",
                    "comparison_metric_family": "steps/s",
                    "comparison_command": COMMAND,
                    "comparison_raw_output_path": (
                        f"{COMPARISON_OUTPUT_ROOT}/mlx-lj-synthetic-loop.json"
                    ),
                }
            )
        rows.append(row)
    finite_outputs = all(bool(row["finite"]) for row in rows)
    platform_evidence = build_platform_validation_evidence(
        name="md_performance",
        status="passed" if finite_outputs else "failed",
        fixture="synthetic_lj",
        acceptance_criteria=("AC5",),
        gap_ids=("G2", "G11", "G16"),
        finite_outputs=finite_outputs,
        metrics={
            "case_count": len(rows),
            "atom_counts": [int(row["atom_count"]) for row in rows],
            "benchmark_name": "md_performance",
        },
    ).to_dict()
    hardware = get_hardware_info()
    runtime = asdict(get_runtime_info())
    payload = {
        "benchmark_name": "md_performance",
        "fixture": "synthetic_lj",
        "hardware": hardware,
        "runtime": runtime,
        "platform_evidence": platform_evidence,
        "config": {
            "sizes": list(sizes),
            "steps": steps,
            "dt": dt,
            "mode": mode,
            "dense_threshold": dense_threshold,
            "sample_interval": sample_interval,
            "diagnostic_interval": diagnostic_interval,
            "evaluation_interval": evaluation_interval,
            "neighbor_check_interval": neighbor_check_interval,
            "neighbor_skin": neighbor_skin,
            "block_size": block_size,
            "use_fused_kernel": bool(use_fused_kernel),
            "replicas": replicas,
            "include_atp": include_atp,
            "prepared": str(prepared) if prepared is not None else None,
        },
        "case_count": len(rows),
        "cases": rows,
    }
    return normalize_benchmark_payload(
        payload,
        benchmark_name="md_performance",
        fixture="synthetic_lj",
        timing_metric="steps_per_s",
        hardware=hardware,
        runtime=runtime,
        step_count=steps,
        finite=finite_outputs,
        command=COMMAND,
    )


def _write_csv(path: str | Path, rows: list[dict]) -> None:
    if not rows:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="386,2000")
    parser.add_argument(
        "--include-large",
        action="store_true",
        help="append the S5 5000-particle large benchmark case if absent",
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument(
        "--mode",
        choices=["auto", "dense", "dynamic-neighbor"],
        default="auto",
    )
    parser.add_argument("--dense-threshold", type=int, default=DEFAULT_FULL_LOOP_DENSE_THRESHOLD)
    parser.add_argument("--sample-interval", type=int, default=100)
    parser.add_argument("--diagnostic-interval", type=int, default=100)
    parser.add_argument("--evaluation-interval", type=int, default=25)
    parser.add_argument("--neighbor-check-interval", type=int, default=1)
    parser.add_argument("--neighbor-skin", type=float, default=1.2)
    parser.add_argument("--block-size", type=int, default=1)
    parser.add_argument(
        "--fused-lj",
        action="store_true",
        help="use the fused Metal LJ force kernel (neighbor path, orthorhombic cell)",
    )
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--include-atp", action="store_true")
    parser.add_argument("--prepared", type=Path, default=None)
    parser.add_argument("--constraint-max-iterations", type=int, default=4)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="write the normalized JSON payload to this path",
    )
    args = parser.parse_args(argv)

    sizes = _parse_ints(args.sizes)
    if args.include_large:
        sizes = _with_large_sizes(sizes)
    payload = build_payload(
        sizes=sizes,
        steps=args.steps,
        dt=args.dt,
        mode=args.mode,
        dense_threshold=args.dense_threshold,
        sample_interval=args.sample_interval,
        diagnostic_interval=args.diagnostic_interval,
        evaluation_interval=args.evaluation_interval,
        neighbor_check_interval=args.neighbor_check_interval,
        neighbor_skin=args.neighbor_skin,
        block_size=args.block_size,
        use_fused_kernel=args.fused_lj,
        replicas=args.replicas,
        include_atp=args.include_atp,
        prepared=args.prepared,
        constraint_max_iterations=args.constraint_max_iterations,
    )
    if args.csv is not None:
        _write_csv(args.csv, payload["cases"])
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    if args.json:
        print(json.dumps(payload, indent=2))
        return

    runtime = payload["runtime"]
    print(
        f"runtime mlx={runtime['mlx_version']} device={runtime['default_device']} "
        f"metal={runtime['metal_available']}"
    )
    print(
        "case,mode,particles,replicas,steps,wall_s,steps_per_s,ps_per_s,"
        "backend,pairs,rebuilds,max_constraint_error,finite"
    )
    for row in payload["cases"]:
        print(
            f"{row['case']},{row['mode']},{row['particles']},{row['replicas']},{row['steps']},"
            f"{row['wall_s']:.3f},{row['steps_per_s']:.3f},{row['ps_per_s']:.3f},"
            f"{row['backend']},{row['final_pair_count']},{row['rebuild_count']},"
            f"{row['max_constraint_error']:.6g},{row['finite']}"
        )


if __name__ == "__main__":
    main()
