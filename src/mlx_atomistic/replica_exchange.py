"""Replica exchange molecular dynamics driver."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, exp, isclose, isfinite, isinf, isnan, pi, sqrt
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._md_thermodynamics import (
    _temperature_degrees_of_freedom,
    instantaneous_temperature,
    kinetic_energy,
)
from mlx_atomistic.constraints import (
    CompositeConstraints,
    DistanceConstraints,
    SettleWaterConstraints,
    _require_valid_distances,
)
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.force_evaluation import ForceTerm
from mlx_atomistic.forcefields import NonbondedPotential, SoftCoreNonbondedPotential
from mlx_atomistic.lj import _lj_workspace_bytes
from mlx_atomistic.md import (
    LangevinThermostat,
    RuntimeReporter,
    SimulationConfig,
    SimulationState,
    _auto_bind_pme_force_terms,
    _evaluate_energy_forces_for_neighbor_list,
    _finite_boundary,
    _local_prng_key,
    _MDPressureCheck,
    _NVTSegmentCarry,
    _simulate_nvt,
    _validate_compact_nonbonded_backend,
)
from mlx_atomistic.neighbors import NeighborList, NeighborListManager


@dataclass(frozen=True)
class SwapAttempt:
    """One attempted exchange between adjacent thermodynamic states."""

    step: int
    left: int
    right: int
    probability: float
    accepted: bool
    log_acceptance: float
    random_value: float


@dataclass(frozen=True)
class ReplicaExchangeResult:
    """Final states and diagnostics from a replica exchange run."""

    replica_states: tuple[SimulationState, ...]
    temperatures: tuple[float, ...]
    lambdas: tuple[float | None, ...]
    swap_attempts: tuple[SwapAttempt, ...]
    accepted_swaps: int
    energy_history: mx.array
    state_index_history: mx.array


def metropolis_acceptance_probability(
    energy_left_at_left: float,
    energy_right_at_right: float,
    energy_left_at_right: float,
    energy_right_at_left: float,
    beta_left: float,
    beta_right: float,
) -> tuple[float, float]:
    """Return generalized replica-exchange Metropolis probability and log value."""

    e_left_at_left = float(energy_left_at_left)
    e_right_at_right = float(energy_right_at_right)
    e_left_at_right = float(energy_left_at_right)
    e_right_at_left = float(energy_right_at_left)
    b_left = float(beta_left)
    b_right = float(beta_right)
    for name, value in (
        ("energy_left_at_left", e_left_at_left),
        ("energy_right_at_right", e_right_at_right),
    ):
        if not isfinite(value):
            msg = f"{name} must be finite, got {value!r}"
            raise ValueError(msg)
    for name, value in (
        ("energy_left_at_right", e_left_at_right),
        ("energy_right_at_left", e_right_at_left),
    ):
        if isnan(value) or (isinf(value) and value < 0.0):
            msg = f"{name} must be finite or +inf, got {value!r}"
            raise ValueError(msg)
    for name, value in (("beta_left", b_left), ("beta_right", b_right)):
        if not isfinite(value) or value <= 0.0:
            msg = f"{name} must be finite and positive, got {value!r}"
            raise ValueError(msg)

    if isinf(e_left_at_right) or isinf(e_right_at_left):
        return 0.0, float("-inf")

    log_acceptance = (
        b_left * e_left_at_left
        + b_right * e_right_at_right
        - b_left * e_left_at_right
        - b_right * e_right_at_left
    )
    if not isfinite(log_acceptance):
        msg = f"log_acceptance must be finite, got {log_acceptance!r}"
        raise ValueError(msg)
    if log_acceptance >= 0.0:
        return 1.0, log_acceptance
    return exp(log_acceptance), log_acceptance


def temperature_exchange_probability(
    energy_left: float,
    energy_right: float,
    beta_left: float,
    beta_right: float,
) -> tuple[float, float]:
    """Return the temperature-exchange Metropolis probability."""

    return metropolis_acceptance_probability(
        energy_left,
        energy_right,
        energy_right,
        energy_left,
        beta_left,
        beta_right,
    )


@_admission.workspace_scope()
def simulate_replica_exchange(
    initial_states: list[SimulationState] | tuple[SimulationState, ...],
    force_terms: ForceTerm
    | list[ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...]]
    | tuple[ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...], ...],
    *,
    temperatures: list[float] | tuple[float, ...],
    lambdas: list[float | None] | tuple[float | None, ...] | None = None,
    cell: Cell | None = None,
    config: SimulationConfig | None = None,
    neighbor_manager: NeighborListManager | None = None,
    constraints: DistanceConstraints | SettleWaterConstraints | CompositeConstraints | None = None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None = None,
    swap_interval: int = 10,
    thermostat_friction: float = 1.0,
    seed: int | None = None,
) -> ReplicaExchangeResult:
    """Run adjacent-pair temperature or Hamiltonian replica exchange.

    ``force_terms`` may be one shared force-term set or one explicit nested
    force-term set per replica, e.g. ``[(term_a,), (term_b,)]``. When
    ``lambdas`` is provided with a shared lambda-scalable nonbonded term,
    per-replica soft-core nonbonded terms are created for Hamiltonian exchange.

    When ``neighbor_manager`` is provided, each replica receives an isolated
    clone configured with the same cutoff, skin, and backend settings, leaving
    the caller's manager unmodified. When ``constraints`` is provided, initial
    positions and velocities are projected once at setup and preserved across
    exchange chunks and temperature rescaling.

    Each call starts new per-replica Langevin random streams derived from
    ``seed``. Streams persist across swaps within that call. Passing final
    states into another call does not restore the previous random streams.
    Admission estimates the numerical state, exchange histories, per-replica
    neighbor caches, and constraint workspace. Custom force workspaces and
    Python swap records can require additional memory.
    """

    if config is None:
        config = SimulationConfig()
    _validate_supported_runtime_inputs(
        config=config,
        neighbor_manager=neighbor_manager,
        constraints=constraints,
        reporters=reporters,
    )
    if swap_interval <= 0:
        msg = "swap_interval must be positive"
        raise ValueError(msg)
    states = tuple(initial_states)
    if len(states) < 2:
        msg = "replica exchange requires at least two replicas"
        raise ValueError(msg)
    for index, state in enumerate(states):
        if int(state.step) != int(config.initial_step):
            msg = (
                f"replica {index} state.step ({state.step}) must match "
                f"config.initial_step ({config.initial_step})"
            )
            raise ValueError(msg)
        if not isfinite(float(state.time)) or not isclose(
            float(state.time),
            float(config.initial_time),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            msg = (
                f"replica {index} state.time ({state.time}) must be finite and match "
                f"config.initial_time ({config.initial_time})"
            )
            raise ValueError(msg)
    temps = tuple(float(temperature) for temperature in temperatures)
    if len(temps) != len(states):
        msg = "temperatures must match the number of replicas"
        raise ValueError(msg)
    if any((not isfinite(temperature) or temperature <= 0.0) for temperature in temps):
        msg = "temperatures must be finite and positive"
        raise ValueError(msg)
    lambda_values = _normalize_lambdas(lambdas, len(states))
    term_sets = _replica_force_terms(force_terms, len(states), lambda_values)
    _validate_replica_neighbor_manager(
        neighbor_manager,
        cell=cell,
        term_sets=term_sets,
    )
    _validate_replica_constraints(constraints, states)
    workspace_bytes, force_bytes = _replica_exchange_workspace_bytes(
        states,
        term_sets,
        config=config,
        swap_interval=swap_interval,
        cell=cell,
        neighbor_manager=neighbor_manager,
        constraints=constraints,
    )
    _admission.admit(additional_bytes=workspace_bytes)
    if force_bytes:
        _admission.cover_workspace(force_bytes)
    pressure_check = _MDPressureCheck("Replica exchange")
    term_sets = _bind_replica_force_terms(term_sets, cell)
    rng = np.random.default_rng(seed)
    carries = _initial_replica_carries(len(states), seed=seed)
    replica_neighbor_managers: list[NeighborListManager | None] = [
        None if neighbor_manager is None else _clone_neighbor_manager(neighbor_manager)
        for _ in range(len(states))
    ]

    current_states, initial_energies = _evaluate_initial_states(
        states,
        term_sets,
        cell=cell,
        config=config,
        neighbor_managers=replica_neighbor_managers,
        constraints=constraints,
    )
    energy_history = [initial_energies]
    state_indices = list(range(len(states)))
    state_index_history = [list(state_indices)]
    attempts: list[SwapAttempt] = []

    completed = 0
    swap_round = 0
    while completed < config.steps:
        chunk_steps = min(swap_interval, config.steps - completed)
        chunk_results = [
            _run_replica_chunk(
                state,
                term_sets[index],
                temperature=temps[index],
                cell=cell,
                config=config,
                neighbor_manager=replica_neighbor_managers[index],
                constraints=constraints,
                steps=chunk_steps,
                carry=carries[index],
                thermostat_friction=thermostat_friction,
                replica_index=index,
                chunk_round=swap_round + 1,
            )
            for index, state in enumerate(current_states)
        ]
        current_states = tuple(state for state, _ in chunk_results)
        energies = [energy for _, energy in chunk_results]
        completed += chunk_steps
        (
            current_states,
            replica_neighbor_managers,
            state_indices,
            energies,
            chunk_attempts,
        ) = _attempt_adjacent_swaps(
            current_states,
            replica_neighbor_managers,
            state_indices,
            energies,
            term_sets,
            temps,
            config.boltzmann_constant,
            cell=cell,
            rng=rng,
            step=config.initial_step + completed,
            parity=swap_round % 2,
        )
        swap_round += 1
        attempts.extend(chunk_attempts)
        energy_history.append(energies)
        state_index_history.append(list(state_indices))
        # Single-replica chunks are out of step until the entire swap round ends.
        if completed < config.steps:
            pressure_check.before_continuation(config.initial_step + completed)

    return ReplicaExchangeResult(
        replica_states=current_states,
        temperatures=temps,
        lambdas=lambda_values,
        swap_attempts=tuple(attempts),
        accepted_swaps=sum(1 for attempt in attempts if attempt.accepted),
        energy_history=mx.array(np.asarray(energy_history, dtype=np.float32)),
        state_index_history=mx.array(np.asarray(state_index_history, dtype=np.int32)),
    )


def _initial_replica_carries(
    count: int,
    *,
    seed: int | None,
) -> tuple[_NVTSegmentCarry, ...]:
    """Create independent persistent PRNG carry state for each replica slot."""

    if seed is not None:
        split_keys = mx.random.split(mx.random.key(seed), count)
        mx.eval(split_keys)
        return tuple(
            _NVTSegmentCarry(prng_key=split_keys[index], rng_step_offset=0)
            for index in range(count)
        )
    random_keys = [_local_prng_key(None) for _ in range(count)]
    mx.eval(*random_keys)
    return tuple(_NVTSegmentCarry(prng_key=key, rng_step_offset=0) for key in random_keys)


def _require_finite_replica_state(
    *,
    replica_index: int,
    stage: str,
    state: SimulationState,
    boundary_finite: mx.array,
    potential_energy: float,
    kinetic_energy_value: float,
    temperature_value: float,
    masses_finite: bool = True,
) -> None:
    if (
        bool(boundary_finite)
        and masses_finite
        and isfinite(float(state.time))
        and isfinite(potential_energy)
        and isfinite(kinetic_energy_value)
        and isfinite(temperature_value)
    ):
        return
    nonfinite_fields: list[str] = []
    if not bool(mx.all(mx.isfinite(state.positions))):
        nonfinite_fields.append("positions")
    if not bool(mx.all(mx.isfinite(state.velocities))):
        nonfinite_fields.append("velocities")
    if not bool(mx.all(mx.isfinite(state.forces))):
        nonfinite_fields.append("forces")
    if not masses_finite or not bool(mx.all(mx.isfinite(state.masses))):
        nonfinite_fields.append("masses")
    if not isfinite(float(state.time)):
        nonfinite_fields.append("time")
    if not isfinite(potential_energy):
        nonfinite_fields.append("potential_energy")
    if not isfinite(kinetic_energy_value):
        nonfinite_fields.append("kinetic_energy")
    if not isfinite(temperature_value):
        nonfinite_fields.append("temperature")
    if not nonfinite_fields:
        nonfinite_fields.append("boundary_finite")
    fields = ", ".join(nonfinite_fields)
    msg = (
        f"replica {replica_index} diverged at {stage} "
        f"(step {state.step}): non-finite {fields}"
    )
    raise ValueError(msg)


def _neighbor_manager_pair_bytes_per_pair(backend: str) -> int:
    if backend == "mlx_cell_blocks":
        return 16
    if backend in {"mlx_cell_tiles", "mlx_interaction32"}:
        return 12
    return 8


def _replica_exchange_workspace_bytes(
    states: tuple[SimulationState, ...],
    term_sets: tuple[tuple[ForceTerm, ...], ...],
    *,
    config: SimulationConfig,
    swap_interval: int,
    cell: Cell | None,
    neighbor_manager: NeighborListManager | None,
    constraints: DistanceConstraints | SettleWaterConstraints | CompositeConstraints | None,
) -> tuple[int, int]:
    """Estimate peak additional memory for replica states, histories, and caches."""

    # Chunks keep no trajectory. The old and new FP32 positions, velocities
    # and forces overlap, with one mass vector and one two-word key per slot.
    atoms = sum(len(state.positions) for state in states)
    xyz_bytes = 3 * 4 * atoms
    state_bytes = (6 if config.steps else 1) * xyz_bytes + 4 * atoms + 8 * len(states)
    # Both output matrices include the initial row and a final partial round.
    # One NumPy conversion buffer coexists with the FP32 and int32 results.
    whole_rounds, tail = divmod(int(config.steps), swap_interval)
    rounds = int(whole_rounds) + int(tail != 0)
    history_bytes = 3 * 4 * len(states) * (rounds + 1)

    force_bytes = max(
        (
            _lj_workspace_bytes(
                len(state.positions),
                terms,
                neighbor_manager=neighbor_manager,
                cell=cell,
            )
            for state, terms in zip(states, term_sets, strict=True)
        ),
        default=0,
    )

    neighbor_bytes = 0
    if neighbor_manager is not None and cell is not None:
        search_radius = float(neighbor_manager.cutoff) + float(neighbor_manager.skin)
        volume = float(abs(np.linalg.det(np.asarray(cell.matrix, dtype=np.float64))))
        sphere_volume = (4.0 / 3.0) * pi * (search_radius**3)
        volume_fraction = 1.0 if volume <= 0.0 else min(1.0, sphere_volume / volume)
        bytes_per_pair = _neighbor_manager_pair_bytes_per_pair(neighbor_manager.backend)
        observed_pair_bytes = (
            0
            if neighbor_manager.neighbor_list is None
            else int(neighbor_manager.neighbor_list.estimated_pair_bytes)
        )
        max_replica_pair_bytes = 0
        for state in states:
            n_atoms = len(state.positions)
            max_pairs = n_atoms * (n_atoms - 1) // 2
            if max_pairs == 0:
                estimated_pairs = 0
            else:
                uniform_pairs = ceil(2.0 * max_pairs * volume_fraction)
                estimated_pairs = min(max_pairs, max(n_atoms, uniform_pairs))
            replica_pair_bytes = max(
                observed_pair_bytes,
                estimated_pairs * bytes_per_pair,
            )
            max_replica_pair_bytes = max(max_replica_pair_bytes, replica_pair_bytes)
            # Reference coordinates (12 B/atom), cell-list scratch (20 B/atom),
            # and retained per-replica neighbor storage.
            neighbor_bytes += replica_pair_bytes + 32 * n_atoms
        # One replica rebuilds at a time while its old and new lists overlap.
        neighbor_bytes += max_replica_pair_bytes

    constraint_bytes = 0
    if constraints is not None:
        n_constraints = int(np.asarray(constraints.pairs).shape[0])
        if n_constraints > 0:
            # Constrained coordinate and velocity deltas plus per-pair vectors
            # and multipliers across the replica ensemble.
            constraint_bytes = 3 * 4 * atoms + 64 * n_constraints * len(states)

    total = int(state_bytes + history_bytes + force_bytes + neighbor_bytes + constraint_bytes)
    return total, int(force_bytes)


def _clone_neighbor_manager(manager: NeighborListManager) -> NeighborListManager:
    """Create an isolated per-replica NeighborListManager matching caller settings."""

    return NeighborListManager(
        manager.cell,
        cutoff=manager.cutoff,
        skin=manager.skin,
        check_interval=manager.check_interval,
        sort_pairs=manager.sort_pairs,
        max_workers=manager.max_workers,
        backend=manager.backend,
        max_mlx_dense_atoms=manager.max_mlx_dense_atoms,
        block_size=manager.block_size,
        displacement_check_backend=manager.displacement_check_backend,
        inner_skin=manager.inner_skin,
        interaction32_exclusion_pairs=manager.interaction32_exclusion_pairs,
        interaction32_one_four_pairs=manager.interaction32_one_four_pairs,
        interaction32_ordinary_tiles_per_group=(
            manager.interaction32_ordinary_tiles_per_group
        ),
    )


def _current_neighbor_list(
    neighbor_manager: NeighborListManager | None,
    positions: mx.array,
) -> NeighborList | None:
    if neighbor_manager is None:
        return None
    if neighbor_manager.neighbor_list is None:
        return neighbor_manager.update(positions)
    return neighbor_manager.neighbor_list


def _bind_replica_force_terms(
    term_sets: tuple[tuple[ForceTerm, ...], ...],
    cell: Cell | None,
) -> tuple[tuple[ForceTerm, ...], ...]:
    if cell is None:
        return term_sets
    bound_cache: dict[int, ForceTerm] = {}
    bound_sets: list[tuple[ForceTerm, ...]] = []
    for terms in term_sets:
        bound_terms: list[ForceTerm] = []
        for term in terms:
            key = id(term)
            bound = bound_cache.get(key)
            if bound is None:
                (bound,) = _auto_bind_pme_force_terms((term,), cell)
                bound_cache[key] = bound
            bound_terms.append(bound)
        bound_sets.append(tuple(bound_terms))
    return tuple(bound_sets)


def _run_replica_chunk(
    state: SimulationState,
    terms: tuple[ForceTerm, ...],
    *,
    temperature: float,
    cell: Cell | None,
    config: SimulationConfig,
    neighbor_manager: NeighborListManager | None,
    constraints: DistanceConstraints | SettleWaterConstraints | CompositeConstraints | None,
    steps: int,
    carry: _NVTSegmentCarry,
    thermostat_friction: float,
    replica_index: int,
    chunk_round: int,
) -> tuple[SimulationState, float]:
    end_interval = max(1, state.step + steps + 1)
    chunk_config = replace(
        config,
        steps=steps,
        initial_step=state.step,
        initial_time=state.time,
        sample_interval=end_interval,
        diagnostic_interval=end_interval,
        pressure_diagnostics=False,
        retain_sampled_frames=False,
        retain_diagnostics=False,
    )
    result = _simulate_nvt(
        state.positions,
        state.velocities,
        masses=state.masses,
        cell=cell,
        force_terms=terms,
        neighbor_manager=neighbor_manager,
        config=chunk_config,
        thermostat=LangevinThermostat(
            temperature=temperature,
            friction=thermostat_friction,
            seed=None,
            rng_step_offset=0 if carry.rng_step_offset is None else carry.rng_step_offset,
        ),
        constraints=constraints,
        initial_forces=state.forces,
        resumed_boundary=True,
        record_initial_frame=False,
        record_final_frame_always=True,
        segment_carry=carry,
    )
    boundary_finite = carry.boundary_finite
    if boundary_finite is None:
        boundary_finite = _finite_boundary(result.final_state)
        mx.eval(boundary_finite)
    potential_energy = float(np.asarray(result.potential_energy[-1]))
    kinetic_energy_value = float(np.asarray(result.kinetic_energy[-1]))
    temperature_value = float(np.asarray(result.temperature[-1]))
    _require_finite_replica_state(
        replica_index=replica_index,
        stage=f"chunk {chunk_round}",
        state=result.final_state,
        boundary_finite=boundary_finite,
        potential_energy=potential_energy,
        kinetic_energy_value=kinetic_energy_value,
        temperature_value=temperature_value,
    )
    return result.final_state, potential_energy


def _same_term_set(
    left: tuple[ForceTerm, ...],
    right: tuple[ForceTerm, ...],
) -> bool:
    return len(left) == len(right) and all(
        term_left is term_right for term_left, term_right in zip(left, right, strict=True)
    )


def _attempt_adjacent_swaps(
    states: tuple[SimulationState, ...],
    neighbor_managers: list[NeighborListManager | None],
    state_indices: list[int],
    energies: list[float],
    term_sets: tuple[tuple[ForceTerm, ...], ...],
    temperatures: tuple[float, ...],
    boltzmann_constant: float,
    *,
    cell: Cell | None,
    rng: np.random.Generator,
    step: int,
    parity: int,
) -> tuple[
    tuple[SimulationState, ...],
    list[NeighborListManager | None],
    list[int],
    list[float],
    list[SwapAttempt],
]:
    mutable_states = list(states)
    mutable_managers = list(neighbor_managers)
    mutable_indices = list(state_indices)
    mutable_energies = list(energies)
    attempts: list[SwapAttempt] = []
    for left in range(parity, len(states) - 1, 2):
        right = left + 1
        beta_left = 1.0 / (boltzmann_constant * temperatures[left])
        beta_right = 1.0 / (boltzmann_constant * temperatures[right])
        cross_forces_finite: tuple[mx.array, mx.array] | None = None
        right_neighbor_list: NeighborList | None = None
        left_neighbor_list: NeighborList | None = None
        if _same_term_set(term_sets[left], term_sets[right]):
            energy_left_at_right = mutable_energies[right]
            energy_right_at_left = mutable_energies[left]
            forces_left_at_right = mutable_states[right].forces
            forces_right_at_left = mutable_states[left].forces
        else:
            right_neighbor_list = _current_neighbor_list(
                mutable_managers[right],
                mutable_states[right].positions,
            )
            left_neighbor_list = _current_neighbor_list(
                mutable_managers[left],
                mutable_states[left].positions,
            )
            energy_left_at_right_arr, forces_left_at_right = (
                _evaluate_energy_forces_for_neighbor_list(
                    mutable_states[right].positions,
                    term_sets[left],
                    cell=cell,
                    neighbor_list=right_neighbor_list,
                    need_energy=True,
                    need_forces=True,
                )
            )
            energy_right_at_left_arr, forces_right_at_left = (
                _evaluate_energy_forces_for_neighbor_list(
                    mutable_states[left].positions,
                    term_sets[right],
                    cell=cell,
                    neighbor_list=left_neighbor_list,
                    need_energy=True,
                    need_forces=True,
                )
            )
            if (
                energy_left_at_right_arr is None
                or forces_left_at_right is None
                or energy_right_at_left_arr is None
                or forces_right_at_left is None
            ):
                msg = "cross-Hamiltonian evaluation did not return energy and forces"
                raise RuntimeError(msg)
            left_forces_finite = mx.all(mx.isfinite(forces_left_at_right))
            right_forces_finite = mx.all(mx.isfinite(forces_right_at_left))
            mx.eval(
                energy_left_at_right_arr,
                forces_left_at_right,
                energy_right_at_left_arr,
                forces_right_at_left,
                left_forces_finite,
                right_forces_finite,
            )
            cross_forces_finite = (left_forces_finite, right_forces_finite)
            energy_left_at_right = float(np.asarray(energy_left_at_right_arr))
            energy_right_at_left = float(np.asarray(energy_right_at_left_arr))
            if (
                isnan(energy_left_at_right)
                or (isinf(energy_left_at_right) and energy_left_at_right < 0.0)
                or isnan(energy_right_at_left)
                or (isinf(energy_right_at_left) and energy_right_at_left < 0.0)
            ):
                msg = (
                    f"replica pair ({left}, {right}) diverged at exchange step {step}: "
                    "non-finite cross-Hamiltonian potential_energy"
                )
                raise ValueError(msg)
        probability, log_acceptance = metropolis_acceptance_probability(
            mutable_energies[left],
            mutable_energies[right],
            energy_left_at_right,
            energy_right_at_left,
            beta_left,
            beta_right,
        )
        random_value = float(rng.random())
        accepted = random_value < probability
        if accepted:
            if cross_forces_finite is not None:
                if not bool(cross_forces_finite[0]):
                    msg = (
                        f"replica {left} diverged at exchange step {step}: "
                        "non-finite swapped forces"
                    )
                    raise ValueError(msg)
                if not bool(cross_forces_finite[1]):
                    msg = (
                        f"replica {right} diverged at exchange step {step}: "
                        "non-finite swapped forces"
                    )
                    raise ValueError(msg)
            left_state = _rescale_state_temperature(
                mutable_states[right],
                old_temperature=temperatures[right],
                new_temperature=temperatures[left],
                terms=term_sets[left],
                cell=cell,
                forces=forces_left_at_right,
                neighbor_list=right_neighbor_list,
            )
            right_state = _rescale_state_temperature(
                mutable_states[left],
                old_temperature=temperatures[left],
                new_temperature=temperatures[right],
                terms=term_sets[right],
                cell=cell,
                forces=forces_right_at_left,
                neighbor_list=left_neighbor_list,
            )
            left_vel_finite = mx.all(mx.isfinite(left_state.velocities))
            right_vel_finite = mx.all(mx.isfinite(right_state.velocities))
            mx.eval(left_vel_finite, right_vel_finite)
            if not bool(left_vel_finite):
                msg = (
                    f"replica {left} diverged at exchange step {step}: "
                    "non-finite rescaled velocities"
                )
                raise ValueError(msg)
            if not bool(right_vel_finite):
                msg = (
                    f"replica {right} diverged at exchange step {step}: "
                    "non-finite rescaled velocities"
                )
                raise ValueError(msg)
            mutable_states[left], mutable_states[right] = left_state, right_state
            mutable_managers[left], mutable_managers[right] = (
                mutable_managers[right],
                mutable_managers[left],
            )
            # Force a displacement check on the first step after an accepted swap
            # when check_interval > 1 so hotter or stiffer slots stay safe.
            for swapped_manager in (mutable_managers[left], mutable_managers[right]):
                if swapped_manager is not None and swapped_manager.check_interval > 1:
                    swapped_manager.updates_since_check = swapped_manager.check_interval - 1
            mutable_indices[left], mutable_indices[right] = (
                mutable_indices[right],
                mutable_indices[left],
            )
            mutable_energies[left], mutable_energies[right] = (
                energy_left_at_right,
                energy_right_at_left,
            )
        attempts.append(
            SwapAttempt(
                step=step,
                left=left,
                right=right,
                probability=probability,
                accepted=accepted,
                log_acceptance=log_acceptance,
                random_value=random_value,
            )
        )
    return (
        tuple(mutable_states),
        mutable_managers,
        mutable_indices,
        mutable_energies,
        attempts,
    )


def _rescale_state_temperature(
    state: SimulationState,
    *,
    old_temperature: float,
    new_temperature: float,
    terms: tuple[ForceTerm, ...],
    cell: Cell | None,
    forces: mx.array | None = None,
    neighbor_list: NeighborList | None = None,
) -> SimulationState:
    scale = sqrt(new_temperature / old_temperature)
    velocities = state.velocities * scale
    if forces is None:
        _, forces = _evaluate_energy_forces_for_neighbor_list(
            state.positions,
            terms,
            cell=cell,
            neighbor_list=neighbor_list,
            need_energy=False,
            need_forces=True,
        )
        if forces is None:
            msg = "swapped replica force evaluation did not return forces"
            raise RuntimeError(msg)
    return replace(state, velocities=velocities, forces=forces)


def _evaluate_initial_states(
    states: tuple[SimulationState, ...],
    term_sets: tuple[tuple[ForceTerm, ...], ...],
    *,
    cell: Cell | None,
    config: SimulationConfig,
    neighbor_managers: list[NeighborListManager | None],
    constraints: DistanceConstraints | SettleWaterConstraints | CompositeConstraints | None,
) -> tuple[tuple[SimulationState, ...], list[float]]:
    updated_states: list[SimulationState] = []
    energies: list[float] = []
    for index, (state, terms, replica_manager) in enumerate(
        zip(states, term_sets, neighbor_managers, strict=True)
    ):
        positions = as_mx_array(state.positions)
        velocities = as_mx_array(state.velocities)
        masses = as_mx_array(state.masses)
        constraint_error: mx.array | None = None
        if constraints is not None:
            positions, constraint_error = constraints.apply_positions(
                positions,
                masses,
                cell,
            )
            _require_valid_distances(
                constraints, positions, cell, label="initial replica", error=constraint_error
            )
            velocities = constraints.apply_velocities(
                positions,
                velocities,
                masses,
                cell,
            )
        if replica_manager is not None:
            pos_finite = mx.all(mx.isfinite(positions))
            masses_finite_pre = mx.all(mx.isfinite(masses))
            mx.eval(pos_finite, masses_finite_pre)
            if not bool(pos_finite):
                failed_state = replace(
                    state,
                    positions=positions,
                    velocities=velocities,
                    masses=masses,
                    forces=mx.zeros_like(positions),
                )
                _require_finite_replica_state(
                    replica_index=index,
                    stage="initial setup",
                    state=failed_state,
                    boundary_finite=pos_finite,
                    potential_energy=0.0,
                    kinetic_energy_value=0.0,
                    temperature_value=0.0,
                    masses_finite=bool(masses_finite_pre),
                )
            neighbor_list = replica_manager.update(positions)
        else:
            neighbor_list = None
        energy, forces = _evaluate_energy_forces_for_neighbor_list(
            positions,
            terms,
            cell=cell,
            neighbor_list=neighbor_list,
            need_energy=True,
            need_forces=True,
        )
        if energy is None or forces is None:
            msg = "initial replica force evaluation did not return energy and forces"
            raise RuntimeError(msg)
        ke = kinetic_energy(
            velocities,
            masses,
            kinetic_energy_scale=config.kinetic_energy_scale,
        )
        remove_com = config.center_of_mass_motion_interval is not None and positions.shape[0] > 1
        dof = _temperature_degrees_of_freedom(positions, constraints, remove_com=remove_com)
        temp = instantaneous_temperature(
            velocities,
            masses,
            dof=dof,
            remove_com=remove_com,
            kinetic_energy_scale=config.kinetic_energy_scale,
            boltzmann_constant=config.boltzmann_constant,
        )
        updated_state = replace(
            state,
            positions=positions,
            velocities=velocities,
            masses=masses,
            forces=forces,
        )
        boundary_finite = (
            _finite_boundary(updated_state)
            if constraint_error is None
            else _finite_boundary(updated_state, constraint_error)
        )
        masses_finite = mx.all(mx.isfinite(masses))
        if constraint_error is None:
            mx.eval(energy, forces, ke, temp, boundary_finite, masses_finite)
        else:
            mx.eval(
                positions,
                velocities,
                energy,
                forces,
                ke,
                temp,
                constraint_error,
                boundary_finite,
                masses_finite,
            )
        potential_energy = float(np.asarray(energy))
        kinetic_energy_value = float(np.asarray(ke))
        temperature_value = float(np.asarray(temp))
        _require_finite_replica_state(
            replica_index=index,
            stage="initial setup",
            state=updated_state,
            boundary_finite=boundary_finite,
            potential_energy=potential_energy,
            kinetic_energy_value=kinetic_energy_value,
            temperature_value=temperature_value,
            masses_finite=bool(masses_finite),
        )
        updated_states.append(updated_state)
        energies.append(potential_energy)
    return tuple(updated_states), energies


def _normalize_lambdas(
    lambdas: list[float | None] | tuple[float | None, ...] | None,
    count: int,
) -> tuple[float | None, ...]:
    if lambdas is None:
        return tuple(None for _ in range(count))
    values = tuple(None if value is None else float(value) for value in lambdas)
    if len(values) != count:
        msg = "lambdas must match the number of replicas"
        raise ValueError(msg)
    if any(
        value is not None and (not isfinite(value) or not 0.0 <= value <= 1.0)
        for value in values
    ):
        msg = "lambdas must be finite values in [0, 1]"
        raise ValueError(msg)
    return values


def _replica_force_terms(
    force_terms: ForceTerm
    | list[ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...]]
    | tuple[ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...], ...],
    count: int,
    lambdas: tuple[float | None, ...],
) -> tuple[tuple[ForceTerm, ...], ...]:
    if _looks_like_per_replica_terms(force_terms, count):
        term_sets = tuple(_as_term_tuple(term_set) for term_set in force_terms)  # type: ignore[arg-type]
    else:
        term_sets = tuple(_as_term_tuple(force_terms) for _ in range(count))  # type: ignore[arg-type]
    if any(value is not None for value in lambdas):
        return tuple(
            _lambda_scaled_terms(term_set, 1.0 if lambda_value is None else lambda_value)
            for term_set, lambda_value in zip(term_sets, lambdas, strict=True)
        )
    return term_sets


def _looks_like_per_replica_terms(force_terms: object, count: int) -> bool:
    if not isinstance(force_terms, (list, tuple)) or len(force_terms) != count:
        return False
    return any(isinstance(item, (list, tuple)) for item in force_terms)


def _as_term_tuple(
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
) -> tuple[ForceTerm, ...]:
    if isinstance(force_terms, tuple):
        return force_terms
    if isinstance(force_terms, list):
        return tuple(force_terms)
    return (force_terms,)


def _lambda_scaled_terms(
    force_terms: tuple[ForceTerm, ...],
    lambda_value: float,
) -> tuple[ForceTerm, ...]:
    scaled: list[ForceTerm] = []
    for term in force_terms:
        if isinstance(term, SoftCoreNonbondedPotential):
            scaled.append(
                replace(
                    term,
                    lambda_lj=lambda_value,
                    lambda_electrostatics=lambda_value,
                )
            )
        elif isinstance(term, NonbondedPotential):
            scaled.append(
                SoftCoreNonbondedPotential(
                    term,
                    lambda_lj=lambda_value,
                    lambda_electrostatics=lambda_value,
                )
            )
        else:
            scaled.append(term)
    return tuple(scaled)


def replica_exchange_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return normalized replica-exchange artifact metadata."""

    payload = metadata.get("replica_exchange", {})
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        msg = "replica_exchange metadata must be an object"
        raise ValueError(msg)
    _validate_replica_exchange_metadata_payload(payload, error_cls=ValueError)
    return dict(payload)


def _validate_supported_runtime_inputs(
    *,
    config: SimulationConfig,
    neighbor_manager: NeighborListManager | None,
    constraints: DistanceConstraints | SettleWaterConstraints | CompositeConstraints | None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None,
) -> None:
    if neighbor_manager is not None and not isinstance(neighbor_manager, NeighborListManager):
        msg = "neighbor_manager must be a NeighborListManager instance"
        raise ValueError(msg)
    if constraints is not None:
        _validate_constraint_protocol(constraints)
    if reporters is not None:
        msg = "replica exchange does not yet support reporters"
        raise ValueError(msg)
    if config.virtual_sites is not None:
        msg = "simulate_replica_exchange does not support virtual_sites"
        raise ValueError(msg)


def _validate_constraint_protocol(constraints: object) -> np.ndarray:
    if (
        not hasattr(constraints, "pairs")
        or not callable(getattr(constraints, "apply_positions", None))
        or not callable(getattr(constraints, "apply_velocities", None))
        or not callable(getattr(constraints, "max_error", None))
    ):
        msg = (
            "constraints must expose pairs, apply_positions, "
            "apply_velocities, and max_error"
        )
        raise ValueError(msg)
    pairs = np.asarray(constraints.pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        msg = "constraints.pairs must have shape (n_constraints, 2)"
        raise ValueError(msg)
    if pairs.size > 0 and (
        pairs.dtype == np.bool_ or not np.issubdtype(pairs.dtype, np.integer)
    ):
        msg = "constraints.pairs must contain integer atom indices"
        raise ValueError(msg)
    return pairs


def _validate_replica_constraints(
    constraints: object | None,
    states: tuple[SimulationState, ...],
) -> None:
    if constraints is None:
        return
    pairs = _validate_constraint_protocol(constraints)
    if pairs.size == 0:
        return
    min_index = int(np.min(pairs))
    max_index = int(np.max(pairs))
    if min_index < 0:
        msg = "constraint pair indices must be non-negative"
        raise ValueError(msg)
    for index, state in enumerate(states):
        n_particles = len(state.positions)
        if max_index >= n_particles:
            msg = (
                f"constraint pair index {max_index} is outside replica {index} "
                f"positions of length {n_particles}"
            )
            raise ValueError(msg)


def _coverage_force_terms(terms: tuple[ForceTerm, ...]) -> tuple[ForceTerm, ...]:
    return tuple(
        term.potential if isinstance(term, SoftCoreNonbondedPotential) else term
        for term in terms
    )


def _validate_replica_neighbor_manager(
    neighbor_manager: NeighborListManager | None,
    *,
    cell: Cell | None,
    term_sets: tuple[tuple[ForceTerm, ...], ...],
) -> None:
    if neighbor_manager is not None:
        if cell is None:
            msg = "neighbor_manager requires a matching periodic cell"
            raise ValueError(msg)
        listed = neighbor_manager.cell
        if listed is None or not np.array_equal(
            np.asarray(listed.matrix),
            np.asarray(cell.matrix),
        ):
            msg = "neighbor_manager cell must match cell"
            raise ValueError(msg)
    for terms in term_sets:
        if not terms:
            msg = "force_terms must not be empty"
            raise ValueError(msg)
        _validate_compact_nonbonded_backend(
            _coverage_force_terms(terms),
            cell=cell,
            neighbor_manager=neighbor_manager,
        )


def _validate_replica_exchange_metadata_payload(
    payload: dict[str, Any],
    *,
    error_cls: type[Exception],
) -> None:
    if "swap_interval" in payload:
        try:
            interval = int(payload["swap_interval"])
        except (TypeError, ValueError) as err:
            msg = "replica_exchange swap_interval must be a positive integer"
            raise error_cls(msg) from err
        if interval <= 0 or float(interval) != float(payload["swap_interval"]):
            msg = "replica_exchange swap_interval must be a positive integer"
            raise error_cls(msg)
    temperatures = _metadata_float_sequence(payload, "temperatures", error_cls=error_cls)
    lambdas = _metadata_float_sequence(payload, "lambdas", error_cls=error_cls)
    if temperatures is not None and (
        len(temperatures) < 2
        or any(not isfinite(value) or value <= 0.0 for value in temperatures)
    ):
        msg = "replica_exchange temperatures must contain finite positive values"
        raise error_cls(msg)
    if lambdas is not None and (
        len(lambdas) < 2
        or any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in lambdas)
    ):
        msg = "replica_exchange lambdas must contain finite values in [0, 1]"
        raise error_cls(msg)
    if temperatures is not None and lambdas is not None and len(temperatures) != len(lambdas):
        msg = "replica_exchange temperatures and lambdas must have matching lengths"
        raise error_cls(msg)


def _metadata_float_sequence(
    payload: dict[str, Any],
    name: str,
    *,
    error_cls: type[Exception],
) -> tuple[float, ...] | None:
    if name not in payload:
        return None
    raw_values = payload[name]
    if not isinstance(raw_values, (list, tuple)):
        msg = f"replica_exchange {name} must be a list"
        raise error_cls(msg)
    try:
        return tuple(float(value) for value in raw_values)
    except (TypeError, ValueError) as err:
        msg = f"replica_exchange {name} must contain numeric values"
        raise error_cls(msg) from err


def replica_exchange_initial_state(positions, velocities, masses) -> SimulationState:
    """Build an initial replica state with zero placeholder forces."""

    positions_array = as_mx_array(positions)
    velocities_array = as_mx_array(velocities)
    return SimulationState(
        positions=positions_array,
        velocities=velocities_array,
        masses=as_mx_array(masses),
        forces=mx.zeros_like(positions_array),
    )
