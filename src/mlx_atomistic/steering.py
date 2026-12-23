"""Steered molecular dynamics utilities."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import exp, sqrt
from typing import ClassVar

import mlx.core as mx
import numpy as np

from mlx_atomistic._md_thermodynamics import (
    _temperature_degrees_of_freedom,
    instantaneous_temperature,
    kinetic_energy,
)
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.force_evaluation import (
    ForceTerm,
    _as_force_terms,
    _dense_pair_count,
    _energy_forces_by_term,
    _energy_forces_from_terms,
    _named_force_terms,
)
from mlx_atomistic.md import (
    LangevinThermostat,
    SimulationConfig,
    SimulationState,
    _advance_prng_key,
    _constrained_position_step,
    _is_diagnostic_step,
    _zero_constraint_error,
)
from mlx_atomistic.neighbors import NeighborListManager


def _contains_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, mx.array):
        return bool(value.dtype == mx.bool_)
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_contains_bool(item) for item in value.flat)
        return False
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_bool(item) for item in value)
    return False


def _validate_index_group(value: object, *, name: str) -> np.ndarray:
    if _contains_bool(value):
        msg = f"{name} must contain non-boolean integer indices"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        msg = f"{name} must contain integer indices"
        raise ValueError(msg)
    indices = np.asarray(raw, dtype=np.int32)
    if indices.ndim != 1 or indices.size == 0:
        msg = f"{name} must be a non-empty 1D index array"
        raise ValueError(msg)
    if np.any(indices < 0):
        msg = f"{name} must be non-negative"
        raise ValueError(msg)
    if len(set(indices.tolist())) != int(indices.size):
        msg = f"{name} must not contain duplicate atom indices"
        raise ValueError(msg)
    return indices


def _group_com(
    positions: mx.array,
    indices: mx.array,
    weights: mx.array,
    cell: Cell | None,
) -> mx.array:
    group_positions = positions[indices]
    if cell is not None:
        anchor = group_positions[0]
        relative = cell.minimum_image(group_positions - anchor[None, :])
        return anchor + mx.sum(relative * weights[:, None], axis=0)
    return mx.sum(group_positions * weights[:, None], axis=0)


@dataclass(frozen=True)
class SteeredCOMBiasPotential:
    """Moving harmonic restraint on a ligand center-of-mass projection.

    When ``reference_indices`` is ``None``, projects the ligand COM onto
    ``direction``. When ``reference_indices`` is provided, projects the
    minimum-image vector from the reference-group COM to the ligand COM onto
    ``direction`` and applies equal and opposite forces so total momentum is
    conserved. When ``cell`` is provided, each atom group is unwrapped relative
    to its first atom via ``cell.minimum_image``, which requires every atom in
    each group to lie within half the shortest periodic box length
    (``< L / 2``) of its anchor atom.

    Args:
        ligand_indices: Non-empty 1D integer atom indices of the steered group.
        direction: Non-zero 3D steering axis vector (normalized internally).
        target: Target projection value along ``direction``.
        k: Non-negative harmonic spring constant.
        masses: Optional 1D atomic masses array covering all indexed atoms.
            Defaults to ``None`` (equal weights).
        name: Force-term label used in diagnostics. Defaults to
            ``"steered_com_bias"``.
        reference_indices: Optional non-empty 1D integer atom indices of a
            disjoint reference group for relative COM steering. Defaults to
            ``None``.
    """

    uses_neighbor_list: ClassVar[bool] = False
    _neighbor_tile_diagnostic_policy: ClassVar[str] = "ignore"
    supports_compile: ClassVar[bool] = True

    ligand_indices: object
    direction: object
    target: float
    k: float
    masses: object | None = None
    name: str = "steered_com_bias"
    reference_indices: Sequence[int] | None = None
    _precomputed: tuple[object, ...] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if isinstance(self.k, (bool, np.bool_)) or not isinstance(
            self.k, (int, float, np.integer, np.floating)
        ):
            msg = "bias force constant k must be a finite non-negative number"
            raise ValueError(msg)
        k_val = float(self.k)
        if not np.isfinite(k_val) or k_val < 0.0:
            msg = "bias force constant k must be non-negative"
            raise ValueError(msg)
        if isinstance(self.target, (bool, np.bool_)) or not isinstance(
            self.target, (int, float, np.integer, np.floating)
        ):
            msg = "target must be a finite real number"
            raise ValueError(msg)
        target_val = float(self.target)
        if not np.isfinite(target_val):
            msg = "target must be finite"
            raise ValueError(msg)
        object.__setattr__(self, "k", k_val)
        object.__setattr__(self, "target", target_val)

        if self._precomputed is not None:
            (
                prev_indices,
                prev_direction,
                prev_masses,
                prev_weights,
                prev_ref_indices,
                prev_ref_weights,
                prev_max_atom_index,
            ) = self._precomputed
            if (
                self.ligand_indices is prev_indices
                and self.direction is prev_direction
                and self.masses is prev_masses
                and self.reference_indices is prev_ref_indices
            ):
                object.__setattr__(self, "weights", prev_weights)
                object.__setattr__(self, "reference_weights", prev_ref_weights)
                object.__setattr__(self, "_max_atom_index", prev_max_atom_index)
                return

        ligand_indices = _validate_index_group(self.ligand_indices, name="ligand_indices")
        ref_indices_np: np.ndarray | None = None
        if self.reference_indices is not None:
            ref_indices_np = _validate_index_group(
                self.reference_indices,
                name="reference_indices",
            )
            if set(ligand_indices.tolist()) & set(ref_indices_np.tolist()):
                msg = "ligand_indices and reference_indices must be disjoint"
                raise ValueError(msg)
        max_idx = int(np.max(ligand_indices))
        if ref_indices_np is not None:
            max_idx = max(max_idx, int(np.max(ref_indices_np)))

        if _contains_bool(self.direction):
            msg = "direction must contain finite non-boolean floats"
            raise ValueError(msg)
        raw_dir = np.asarray(self.direction)
        if (
            raw_dir.dtype == np.bool_
            or not np.issubdtype(raw_dir.dtype, np.number)
            or np.issubdtype(raw_dir.dtype, np.complexfloating)
        ):
            msg = "direction must contain finite real numbers"
            raise ValueError(msg)
        direction_fp64 = np.asarray(raw_dir, dtype=np.float64)
        if direction_fp64.shape != (3,) or not np.all(np.isfinite(direction_fp64)):
            msg = "direction must be finite with shape (3,)"
            raise ValueError(msg)
        norm = float(np.linalg.norm(direction_fp64))
        if norm <= 0.0:
            msg = "direction must be non-zero"
            raise ValueError(msg)

        if self.masses is None:
            weights = np.full(
                (ligand_indices.size,),
                1.0 / ligand_indices.size,
                dtype=np.float32,
            )
            ref_weights = (
                None
                if ref_indices_np is None
                else np.full(
                    (ref_indices_np.size,),
                    1.0 / ref_indices_np.size,
                    dtype=np.float32,
                )
            )
        else:
            if _contains_bool(self.masses):
                msg = "masses must contain finite non-boolean floats"
                raise ValueError(msg)
            raw_masses = np.asarray(self.masses)
            if (
                raw_masses.dtype == np.bool_
                or not np.issubdtype(raw_masses.dtype, np.number)
                or np.issubdtype(raw_masses.dtype, np.complexfloating)
            ):
                msg = "masses must contain finite real numbers"
                raise ValueError(msg)
            masses_fp64 = np.asarray(raw_masses, dtype=np.float64)
            if masses_fp64.ndim != 1 or not np.all(np.isfinite(masses_fp64)):
                msg = "masses must be finite with shape (n_atoms,)"
                raise ValueError(msg)
            if np.any(masses_fp64 < 0.0):
                msg = "masses must be non-negative"
                raise ValueError(msg)
            if masses_fp64.shape[0] <= max_idx:
                msg = (
                    f"masses contain {masses_fp64.shape[0]} entries, "
                    f"but atom index {max_idx} was requested"
                )
                raise ValueError(msg)
            selected = masses_fp64[ligand_indices]
            if np.any(selected <= 0.0):
                msg = "selected ligand masses must be positive"
                raise ValueError(msg)
            weights = (selected / float(np.sum(selected))).astype(np.float32)
            if ref_indices_np is None:
                ref_weights = None
            else:
                selected_ref = masses_fp64[ref_indices_np]
                if np.any(selected_ref <= 0.0):
                    msg = "selected reference masses must be positive"
                    raise ValueError(msg)
                ref_weights = (selected_ref / float(np.sum(selected_ref))).astype(np.float32)

        ligand_indices_mx = mx.array(ligand_indices, dtype=mx.int32)
        direction_mx = as_mx_array((direction_fp64 / norm).astype(np.float32))
        weights_mx = as_mx_array(weights)
        ref_indices_mx = (
            None if ref_indices_np is None else mx.array(ref_indices_np, dtype=mx.int32)
        )
        ref_weights_mx = None if ref_weights is None else as_mx_array(ref_weights)
        object.__setattr__(self, "ligand_indices", ligand_indices_mx)
        object.__setattr__(self, "direction", direction_mx)
        object.__setattr__(self, "weights", weights_mx)
        object.__setattr__(self, "reference_indices", ref_indices_mx)
        object.__setattr__(self, "reference_weights", ref_weights_mx)
        object.__setattr__(self, "_max_atom_index", max_idx)
        object.__setattr__(
            self,
            "_precomputed",
            (
                ligand_indices_mx,
                direction_mx,
                self.masses,
                weights_mx,
                ref_indices_mx,
                ref_weights_mx,
                max_idx,
            ),
        )

    def _validate_positions(self, positions: mx.array) -> mx.array:
        coords = as_mx_array(positions)
        if coords.ndim != 2 or coords.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if int(coords.shape[0]) <= self._max_atom_index:
            msg = (
                f"positions contain {int(coords.shape[0])} atoms, "
                f"but atom index {self._max_atom_index} was requested"
            )
            raise ValueError(msg)
        return coords

    def collective_variable(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return COM (or relative COM) projection onto the steering direction.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell used to unwrap each group relative to
                its anchor atom and compute minimum-image COM separation.
                Defaults to ``None``.

        Returns:
            The projected center of mass (or relative COM displacement) as a
            scalar array.

        Raises:
            ValueError: If ``positions`` does not have shape ``(n_atoms, 3)``
                or contains too few atoms for the indexed groups.
        """

        positions = self._validate_positions(positions)
        ligand_com = _group_com(positions, self.ligand_indices, self.weights, cell)
        if self.reference_indices is None:
            return mx.sum(ligand_com * self.direction)
        ref_com = _group_com(positions, self.reference_indices, self.reference_weights, cell)
        delta_com = ligand_com - ref_com
        if cell is not None:
            delta_com = cell.minimum_image(delta_com)
        return mx.sum(delta_com * self.direction)

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the steering COM-bias energy ``0.5 * k * (cv - target)**2``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell used to unwrap group coordinates and
                compute minimum-image COM separation. Defaults to ``None``.

        Returns:
            The bias energy as a scalar array.

        Raises:
            ValueError: If ``positions`` does not have shape ``(n_atoms, 3)``
                or contains too few atoms for the indexed groups.
        """

        displacement = self.collective_variable(positions, cell=cell) - self.target
        return 0.5 * self.k * displacement * displacement

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the steering COM-bias energy and per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell used to unwrap group coordinates and
                compute minimum-image COM separation. Defaults to ``None``.
            pairs: Accepted for interface uniformity and ignored because the term
                uses its stored index list. Defaults to ``None``.

        Returns:
            An ``(energy, forces)`` tuple containing scalar energy and per-atom
                forces of shape ``(n_atoms, 3)``.

        Raises:
            ValueError: If ``positions`` does not have shape ``(n_atoms, 3)``
                or contains too few atoms for the indexed groups.
        """

        del pairs
        positions = self._validate_positions(positions)
        cv = self.collective_variable(positions, cell=cell)
        displacement = cv - self.target
        energy = 0.5 * self.k * displacement * displacement
        ligand_force = -self.k * displacement * self.direction
        per_atom_forces = self.weights[:, None] * ligand_force[None, :]
        forces = mx.zeros_like(positions).at[self.ligand_indices].add(per_atom_forces)
        if self.reference_indices is not None:
            per_ref_forces = self.reference_weights[:, None] * (-ligand_force)[None, :]
            forces = forces.at[self.reference_indices].add(per_ref_forces)
        return energy, forces


@dataclass(frozen=True)
class SteeredNVTResult:
    """Trajectory and steering diagnostics from an NVT SMD run."""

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
    sampled_cv: mx.array
    sampled_target: mx.array
    sampled_bias_energy: mx.array
    sampled_work: mx.array
    diagnostic_cv: mx.array
    diagnostic_target: mx.array
    diagnostic_bias_energy: mx.array
    diagnostic_work: mx.array
    final_state: SimulationState
    target_temperature: float


def simulate_steered_nvt(
    positions,
    velocities,
    *,
    masses=None,
    ligand_indices,
    direction,
    target_start: float,
    target_velocity: float,
    k: float,
    reference_indices: Sequence[int] | None = None,
    cell: Cell | None = None,
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...] | None = None,
    neighbor_manager: NeighborListManager | None = None,
    config: SimulationConfig | None = None,
    thermostat: LangevinThermostat | None = None,
    constraints: DistanceConstraints | None = None,
) -> SteeredNVTResult:
    """Run Langevin NVT while steering a ligand COM projection."""

    if config is None:
        config = SimulationConfig()
    if thermostat is None:
        thermostat = LangevinThermostat()
    if force_terms is None:
        msg = "force_terms are required for steered NVT"
        raise ValueError(msg)
    if config.virtual_sites is not None and config.virtual_sites.n_virtual_sites > 0:
        msg = "steered NVT does not support virtual sites"
        raise ValueError(msg)
    base_terms = _as_force_terms(force_terms)
    named_base_terms = _named_force_terms(base_terms)

    positions = as_mx_array(positions)
    velocities = as_mx_array(velocities)
    masses = as_mx_array([1.0] * positions.shape[0]) if masses is None else as_mx_array(masses)
    bias = _bias(
        ligand_indices,
        direction,
        target_start,
        k,
        masses,
        reference_indices=reference_indices,
    )
    constraint_error = _zero_constraint_error(positions)
    if constraints is not None:
        positions, constraint_error = constraints.apply_positions(positions, masses, cell)
        velocities = constraints.apply_velocities(positions, velocities, masses, cell)
    temperature_dof = _temperature_degrees_of_freedom(positions, constraints)

    neighbor_list = neighbor_manager.update(positions) if neighbor_manager is not None else None
    pairs = None if neighbor_list is None else neighbor_list.pairs
    pair_count = _dense_pair_count(positions) if neighbor_list is None else neighbor_list.pair_count
    rebuild_count = 0 if neighbor_manager is None else neighbor_manager.rebuild_count

    potential_energy, forces, energy_by_term = _energy_forces_with_bias_by_term(
        positions,
        named_base_terms,
        bias,
        cell=cell,
        pairs=pairs,
    )
    state = SimulationState(
        positions=positions,
        velocities=velocities,
        masses=masses,
        forces=forces,
        step=config.initial_step,
        time=config.initial_time,
    )

    cv = bias.collective_variable(state.positions, cell=cell)
    bias_energy = bias.potential_energy(state.positions, cell=cell)
    accumulated_work = cv * 0.0

    sampled_positions = [state.positions]
    sampled_velocities = [state.velocities]
    sampled_steps = [config.initial_step]
    sampled_times = [config.initial_time]
    sampled_cv = [cv]
    sampled_target = [as_mx_array(target_start)]
    sampled_bias_energy = [bias_energy]
    sampled_work = [accumulated_work]
    diagnostic_steps = [config.initial_step]
    diagnostic_times = [config.initial_time]
    diagnostic_cv = [cv]
    diagnostic_target = [as_mx_array(target_start)]
    diagnostic_bias_energy = [bias_energy]
    diagnostic_work = [accumulated_work]
    potential_energies = [potential_energy]
    potential_energy_by_term = {name: [energy] for name, energy in energy_by_term.items()}
    kinetic_energies = [
        kinetic_energy(state.velocities, masses, kinetic_energy_scale=config.kinetic_energy_scale)
    ]
    temperatures = [
        instantaneous_temperature(
            state.velocities,
            masses,
            dof=temperature_dof,
            kinetic_energy_scale=config.kinetic_energy_scale,
            boltzmann_constant=config.boltzmann_constant,
        )
    ]
    pair_counts = [pair_count]
    rebuild_counts = [rebuild_count]
    constraint_errors = [constraint_error]

    key = _local_prng_key(thermostat.seed)
    rng_step_offset = (
        config.initial_step
        if thermostat.rng_step_offset is None
        else thermostat.rng_step_offset
    )
    key = _advance_prng_key(key, rng_step_offset)
    velocity_decay = exp(-thermostat.friction * config.dt)
    noise_scale = sqrt(
        (1.0 - velocity_decay * velocity_decay)
        * thermostat.temperature
        * config.boltzmann_constant
        / config.kinetic_energy_scale
    )
    previous_target = target_start

    for local_step in range(1, config.steps + 1):
        current_step = config.initial_step + local_step
        current_time = config.initial_time + local_step * config.dt
        acceleration = config.force_to_acceleration_scale * state.forces / masses[:, None]
        velocities_half = state.velocities + 0.5 * config.dt * acceleration
        next_positions = state.positions + 0.5 * config.dt * velocities_half
        if cell is not None:
            next_positions = cell.wrap(next_positions)

        keys = mx.random.split(key, 2)
        key = keys[0]
        noise = mx.random.normal(state.velocities.shape, key=keys[1])
        thermal_scale = noise_scale / mx.sqrt(masses)[:, None]
        thermostatted_velocities = velocity_decay * velocities_half + thermal_scale * noise

        next_positions = next_positions + 0.5 * config.dt * thermostatted_velocities
        if cell is not None:
            next_positions = cell.wrap(next_positions)
        constraint_error = _zero_constraint_error(next_positions)
        if constraints is not None:
            next_positions, constraint_displacement, constraint_error = _constrained_position_step(
                constraints,
                state.positions,
                next_positions,
                masses,
                cell,
                validate=True,
            )
            thermostatted_velocities = (
                thermostatted_velocities + constraint_displacement / config.dt
            )

        neighbor_list = (
            neighbor_manager.update(next_positions) if neighbor_manager is not None else None
        )
        pairs = None if neighbor_list is None else neighbor_list.pairs
        pair_count = (
            _dense_pair_count(next_positions) if neighbor_list is None else neighbor_list.pair_count
        )
        rebuild_count = 0 if neighbor_manager is None else neighbor_manager.rebuild_count

        target = target_start + target_velocity * (local_step * config.dt)
        bias = replace(bias, target=float(target))
        diagnostic_step = _is_diagnostic_step(
            current_step,
            config,
            final=local_step == config.steps,
        )
        if diagnostic_step:
            potential_energy, next_forces, energy_by_term = _energy_forces_with_bias_by_term(
                next_positions,
                named_base_terms,
                bias,
                cell=cell,
                pairs=pairs,
            )
        else:
            potential_energy, next_forces = _energy_forces_with_bias(
                next_positions,
                base_terms,
                bias,
                cell=cell,
                pairs=pairs,
            )
            energy_by_term = None
        cv = bias.collective_variable(next_positions, cell=cell)
        bias_energy = bias.potential_energy(next_positions, cell=cell)
        target_delta = target - previous_target
        accumulated_work = accumulated_work + (-k * (cv - target)) * target_delta
        previous_target = target

        next_acceleration = config.force_to_acceleration_scale * next_forces / masses[:, None]
        next_velocities = thermostatted_velocities + 0.5 * config.dt * next_acceleration
        if constraints is not None:
            next_velocities = constraints.apply_velocities(
                next_positions,
                next_velocities,
                masses,
                cell,
            )
        state = SimulationState(
            positions=next_positions,
            velocities=next_velocities,
            masses=masses,
            forces=next_forces,
            step=current_step,
            time=current_time,
        )

        if current_step % config.sample_interval == 0 or local_step == config.steps:
            sampled_positions.append(state.positions)
            sampled_velocities.append(state.velocities)
            sampled_steps.append(current_step)
            sampled_times.append(state.time)
            sampled_cv.append(cv)
            sampled_target.append(as_mx_array(target))
            sampled_bias_energy.append(bias_energy)
            sampled_work.append(accumulated_work)
        if diagnostic_step:
            diagnostic_steps.append(current_step)
            diagnostic_times.append(state.time)
            diagnostic_cv.append(cv)
            diagnostic_target.append(as_mx_array(target))
            diagnostic_bias_energy.append(bias_energy)
            diagnostic_work.append(accumulated_work)
            potential_energies.append(potential_energy)
            if energy_by_term is not None:
                for name, energy in energy_by_term.items():
                    potential_energy_by_term[name].append(energy)
            kinetic_energies.append(
                kinetic_energy(
                    state.velocities,
                    masses,
                    kinetic_energy_scale=config.kinetic_energy_scale,
                )
            )
            temperatures.append(
                instantaneous_temperature(
                    state.velocities,
                    masses,
                    dof=temperature_dof,
                    kinetic_energy_scale=config.kinetic_energy_scale,
                    boltzmann_constant=config.boltzmann_constant,
                )
            )
            pair_counts.append(pair_count)
            rebuild_counts.append(rebuild_count)
            constraint_errors.append(constraint_error)
        if local_step % config.evaluation_interval == 0 or local_step == config.steps:
            mx.eval(state.positions, state.velocities, state.forces, potential_energy, cv)

    potential_energy_series = mx.stack(potential_energies)
    kinetic_energy_series = mx.stack(kinetic_energies)
    return SteeredNVTResult(
        sampled_positions=mx.stack(sampled_positions),
        sampled_velocities=mx.stack(sampled_velocities),
        sampled_steps=mx.array(sampled_steps, dtype=mx.int32),
        sampled_time=mx.array(sampled_times),
        diagnostic_steps=mx.array(diagnostic_steps, dtype=mx.int32),
        diagnostic_time=mx.array(diagnostic_times),
        potential_energy=potential_energy_series,
        kinetic_energy=kinetic_energy_series,
        total_energy=potential_energy_series + kinetic_energy_series,
        potential_energy_by_term={
            name: mx.stack(energies) for name, energies in potential_energy_by_term.items()
        },
        temperature=mx.stack(temperatures),
        pair_count=mx.array(pair_counts, dtype=mx.int32),
        rebuild_count=mx.array(rebuild_counts, dtype=mx.int32),
        constraint_max_error=mx.stack(constraint_errors),
        sampled_cv=mx.stack(sampled_cv),
        sampled_target=mx.stack(sampled_target),
        sampled_bias_energy=mx.stack(sampled_bias_energy),
        sampled_work=mx.stack(sampled_work),
        diagnostic_cv=mx.stack(diagnostic_cv),
        diagnostic_target=mx.stack(diagnostic_target),
        diagnostic_bias_energy=mx.stack(diagnostic_bias_energy),
        diagnostic_work=mx.stack(diagnostic_work),
        final_state=state,
        target_temperature=thermostat.temperature,
    )


def _energy_forces_with_bias(
    positions: mx.array,
    force_terms: tuple[ForceTerm, ...],
    bias: SteeredCOMBiasPotential,
    *,
    cell: Cell | None,
    pairs: mx.array | None,
) -> tuple[mx.array, mx.array]:
    base_energy, base_forces = _energy_forces_from_terms(
        positions,
        force_terms,
        cell=cell,
        pairs=pairs,
    )
    bias_energy, bias_forces = bias.energy_forces(positions, cell=cell, pairs=pairs)
    return base_energy + bias_energy, base_forces + bias_forces


def _energy_forces_with_bias_by_term(
    positions: mx.array,
    force_terms: tuple[tuple[str, ForceTerm], ...],
    bias: SteeredCOMBiasPotential,
    *,
    cell: Cell | None,
    pairs: mx.array | None,
) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
    base_energy, base_forces, energy_by_term = _energy_forces_by_term(
        positions,
        force_terms,
        cell=cell,
        pairs=pairs,
    )
    bias_energy, bias_forces = bias.energy_forces(positions, cell=cell, pairs=pairs)
    energy_by_term = dict(energy_by_term)
    energy_by_term[bias.name] = bias_energy
    return base_energy + bias_energy, base_forces + bias_forces, energy_by_term


def _bias(
    ligand_indices,
    direction,
    target: float,
    k: float,
    masses,
    *,
    reference_indices: Sequence[int] | None = None,
) -> SteeredCOMBiasPotential:
    return SteeredCOMBiasPotential(
        ligand_indices=ligand_indices,
        direction=direction,
        target=float(target),
        k=float(k),
        masses=np.asarray(masses, dtype=np.float32),
        reference_indices=reference_indices,
    )


def _local_prng_key(seed: int | None) -> mx.array:
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    return mx.random.key(seed)


__all__ = [
    "SteeredCOMBiasPotential",
    "SteeredNVTResult",
    "simulate_steered_nvt",
]
