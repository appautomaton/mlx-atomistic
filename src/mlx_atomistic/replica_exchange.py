"""Replica exchange molecular dynamics driver."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, isclose, isfinite, isinf, isnan, sqrt
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._md_thermodynamics import (
    _temperature_degrees_of_freedom,
    instantaneous_temperature,
    kinetic_energy,
)
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.force_evaluation import ForceTerm, _energy_forces_from_terms
from mlx_atomistic.forcefields import NonbondedPotential, SoftCoreNonbondedPotential
from mlx_atomistic.md import (
    LangevinThermostat,
    RuntimeReporter,
    SimulationConfig,
    SimulationState,
    _finite_boundary,
    _local_prng_key,
    _NVTSegmentCarry,
    _simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager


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
    constraints: DistanceConstraints | None = None,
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

    Each call starts new per-replica Langevin random streams derived from
    ``seed``. Streams persist across swaps within that call. Passing final
    states into another call does not restore the previous random streams.
    Admission estimates the numerical state and exchange histories. Custom
    force workspaces and Python swap records can require additional memory.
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
    _admission.admit(additional_bytes=state_bytes + history_bytes)
    term_sets = _replica_force_terms(force_terms, len(states), lambda_values)
    rng = np.random.default_rng(seed)
    carries = _initial_replica_carries(len(states), seed=seed)

    current_states, initial_energies = _evaluate_initial_states(
        states,
        term_sets,
        cell=cell,
        config=config,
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
        current_states, state_indices, energies, chunk_attempts = _attempt_adjacent_swaps(
            current_states,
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


def _run_replica_chunk(
    state: SimulationState,
    terms: tuple[ForceTerm, ...],
    *,
    temperature: float,
    cell: Cell | None,
    config: SimulationConfig,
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
        retain_sampled_frames=False,
        retain_diagnostics=False,
    )
    result = _simulate_nvt(
        state.positions,
        state.velocities,
        masses=state.masses,
        cell=cell,
        force_terms=terms,
        config=chunk_config,
        thermostat=LangevinThermostat(
            temperature=temperature,
            friction=thermostat_friction,
            seed=None,
            rng_step_offset=0 if carry.rng_step_offset is None else carry.rng_step_offset,
        ),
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
) -> tuple[tuple[SimulationState, ...], list[int], list[float], list[SwapAttempt]]:
    mutable_states = list(states)
    mutable_indices = list(state_indices)
    mutable_energies = list(energies)
    attempts: list[SwapAttempt] = []
    for left in range(parity, len(states) - 1, 2):
        right = left + 1
        beta_left = 1.0 / (boltzmann_constant * temperatures[left])
        beta_right = 1.0 / (boltzmann_constant * temperatures[right])
        cross_forces_finite: tuple[mx.array, mx.array] | None = None
        if _same_term_set(term_sets[left], term_sets[right]):
            energy_left_at_right = mutable_energies[right]
            energy_right_at_left = mutable_energies[left]
            forces_left_at_right = mutable_states[right].forces
            forces_right_at_left = mutable_states[left].forces
        else:
            energy_left_at_right_arr, forces_left_at_right = _energy_forces_from_terms(
                mutable_states[right].positions,
                term_sets[left],
                cell=cell,
                pairs=None,
            )
            energy_right_at_left_arr, forces_right_at_left = _energy_forces_from_terms(
                mutable_states[left].positions,
                term_sets[right],
                cell=cell,
                pairs=None,
            )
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
            )
            right_state = _rescale_state_temperature(
                mutable_states[left],
                old_temperature=temperatures[left],
                new_temperature=temperatures[right],
                terms=term_sets[right],
                cell=cell,
                forces=forces_right_at_left,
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
    return tuple(mutable_states), mutable_indices, mutable_energies, attempts


def _rescale_state_temperature(
    state: SimulationState,
    *,
    old_temperature: float,
    new_temperature: float,
    terms: tuple[ForceTerm, ...],
    cell: Cell | None,
    forces: mx.array | None = None,
) -> SimulationState:
    scale = sqrt(new_temperature / old_temperature)
    velocities = state.velocities * scale
    if forces is None:
        _, forces = _energy_forces_from_terms(state.positions, terms, cell=cell, pairs=None)
    return replace(state, velocities=velocities, forces=forces)


def _evaluate_initial_states(
    states: tuple[SimulationState, ...],
    term_sets: tuple[tuple[ForceTerm, ...], ...],
    *,
    cell: Cell | None,
    config: SimulationConfig,
) -> tuple[tuple[SimulationState, ...], list[float]]:
    updated_states: list[SimulationState] = []
    energies: list[float] = []
    for index, (state, terms) in enumerate(zip(states, term_sets, strict=True)):
        positions = as_mx_array(state.positions)
        velocities = as_mx_array(state.velocities)
        masses = as_mx_array(state.masses)
        energy, forces = _energy_forces_from_terms(positions, terms, cell=cell, pairs=None)
        ke = kinetic_energy(
            velocities,
            masses,
            kinetic_energy_scale=config.kinetic_energy_scale,
        )
        dof = _temperature_degrees_of_freedom(positions, None)
        temp = instantaneous_temperature(
            velocities,
            masses,
            dof=dof,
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
        boundary_finite = _finite_boundary(updated_state)
        masses_finite = mx.all(mx.isfinite(masses))
        mx.eval(energy, forces, ke, temp, boundary_finite, masses_finite)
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
    constraints: DistanceConstraints | None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None,
) -> None:
    if neighbor_manager is not None:
        msg = "replica exchange does not yet support neighbor_manager runtime inputs"
        raise ValueError(msg)
    if constraints is not None:
        msg = "replica exchange does not yet support constrained runtime inputs"
        raise ValueError(msg)
    if reporters is not None:
        msg = "replica exchange does not yet support reporters"
        raise ValueError(msg)
    if config.virtual_sites is not None:
        msg = "simulate_replica_exchange does not support virtual_sites"
        raise ValueError(msg)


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
