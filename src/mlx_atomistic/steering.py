"""Steered molecular dynamics utilities."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import exp, sqrt
from typing import ClassVar

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._md_thermodynamics import (
    _remove_center_of_mass_velocity,
    _temperature_degrees_of_freedom,
    instantaneous_temperature,
    kinetic_energy,
)
from mlx_atomistic.constraints import (
    DistanceConstraints,
    _ConstraintMonitor,
    _require_valid_distances,
)
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.force_evaluation import (
    ForceTerm,
    _as_force_terms,
    _dense_pair_count,
    _energy_forces_by_term,
    _energy_forces_from_terms,
    _named_force_terms,
    _validate_neighbor_coverage,
)
from mlx_atomistic.md import (
    LangevinThermostat,
    ReporterEvent,
    RuntimeReporter,
    SimulationConfig,
    SimulationState,
    _admit_direct_md,
    _advance_prng_key,
    _array_or_empty,
    _constrained_position_step,
    _finite_boundary,
    _flush_reporters,
    _is_diagnostic_step,
    _MDPressureCheck,
    _normalize_reporters,
    _notify_reporters,
    _record_diagnostic_value,
    _reporters_need_energy_by_term,
    _stack_or_empty,
    _thermostat_metadata,
    _validate_neighbor_manager_cell,
    _zero_constraint_error,
)
from mlx_atomistic.neighbors import NeighborListManager, _bounded_metal_md_cache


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

    Without ``reference_indices`` the projection depends on the periodic image of
    the first ligand atom. `simulate_steered_nvt` therefore integrates continuous
    coordinates in this mode. With another integrator, set ``wrap_positions=False``.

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


@dataclass
class _SteeredSegmentCarry:
    """Carry live steered-NVT PRNG state, protocol progress, and boundary scalars."""

    prng_key: mx.array | None = None
    rng_step_offset: int | None = None
    accumulated_work: mx.array | float | None = None
    accumulated_work_f64: float | None = None
    previous_target: float | None = None
    protocol_time: float = 0.0
    boundary_constraint_error: mx.array | None = None
    last_diagnostic_step: int | None = None
    boundary_finite: mx.array | None = None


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
    """Run Langevin NVT while steering a ligand COM projection.

    Without ``reference_indices`` the target is an absolute position. The
    integrator and ``final_state`` then keep continuous coordinates, which can leave
    the cell. Sampled frames still follow ``config.wrap_positions``, so continue a
    run from ``final_state`` and not from a frame. With a reference group all
    coordinates are wrapped as configured.
    """

    return _run_direct_steered_nvt(
        positions,
        velocities,
        masses=masses,
        ligand_indices=ligand_indices,
        direction=direction,
        target_start=target_start,
        target_velocity=target_velocity,
        k=k,
        reference_indices=reference_indices,
        cell=cell,
        force_terms=force_terms,
        neighbor_manager=neighbor_manager,
        config=config,
        thermostat=thermostat,
        constraints=constraints,
    )


@_bounded_metal_md_cache()
@_admission.workspace_scope()
def _run_direct_steered_nvt(positions, velocities, **options) -> SteeredNVTResult:
    """Own cache and workspace scopes for standalone and prepared steering."""
    return _simulate_steered_nvt(positions, velocities, _admit_public=True, **options)


def _simulate_steered_nvt(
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
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None = None,
    initial_forces: mx.array | None = None,
    initial_constraint_error: mx.array | None = None,
    resumed_boundary: bool = False,
    record_initial_frame: bool = True,
    record_final_frame_always: bool = True,
    retain_sampled_frames: bool | None = None,
    retain_diagnostics: bool | None = None,
    segment_carry: _SteeredSegmentCarry | None = None,
    _admit_public: bool = False,
    after_equilibration: tuple[_MDPressureCheck, int] | None = None,
) -> SteeredNVTResult:
    """Run steered Langevin NVT with optional hot continuation and streaming reporters."""

    if config is None:
        config = SimulationConfig()
    if thermostat is None:
        thermostat = LangevinThermostat()
    if not isinstance(thermostat, LangevinThermostat):
        msg = "steered NVT requires a LangevinThermostat"
        raise TypeError(msg)
    if force_terms is None:
        msg = "force_terms are required for steered NVT"
        raise ValueError(msg)
    if config.virtual_sites is not None and config.virtual_sites.n_virtual_sites > 0:
        msg = "steered NVT does not support virtual sites"
        raise ValueError(msg)
    # Wrapping the first ligand atom would shift an absolute projection by a cell vector.
    # In that mode only the reported frames are wrapped.
    wrap_requested = cell is not None and config.wrap_positions
    wrap_positions = wrap_requested and reference_indices is not None
    wrap_frames = wrap_requested and reference_indices is None
    base_terms = _as_force_terms(force_terms)
    _validate_neighbor_coverage(base_terms, cell=cell, neighbor_manager=neighbor_manager)
    named_base_terms = _named_force_terms(base_terms)
    reporters_tuple = _normalize_reporters(reporters)
    pressure_check = None
    if _admit_public:
        def admit_steering() -> None:
            _admit_direct_md(
                positions, config, base_terms, reporters_tuple,
                neighbor_manager=neighbor_manager, cell=cell,
            )

        if after_equilibration is None:
            admit_steering()
            pressure_check = _MDPressureCheck("Steered NVT")
        else:
            pressure_check, step = after_equilibration
            if step > 0 and config.steps > 0:
                pressure_check.before_continuation(step, admit_next=admit_steering)
            else:
                admit_steering()
            pressure_check.phase = "Steered NVT"
    keep_samples = (
        bool(config.retain_sampled_frames)
        if retain_sampled_frames is None
        else bool(retain_sampled_frames)
    )
    keep_diagnostics = (
        bool(config.retain_diagnostics)
        if retain_diagnostics is None
        else bool(retain_diagnostics)
    )
    emit_term_energy = keep_diagnostics or _reporters_need_energy_by_term(reporters_tuple)

    positions = as_mx_array(positions)
    velocities = as_mx_array(velocities)
    masses = as_mx_array([1.0] * positions.shape[0]) if masses is None else as_mx_array(masses)
    protocol_time = 0.0 if segment_carry is None else float(segment_carry.protocol_time)
    initial_target = float(target_start + target_velocity * protocol_time)
    bias = _bias(
        ligand_indices,
        direction,
        initial_target,
        k,
        masses,
        reference_indices=reference_indices,
    )
    reuse_boundary = not record_initial_frame
    if initial_constraint_error is not None:
        constraint_error = initial_constraint_error
    else:
        constraint_error = _zero_constraint_error(positions)
    if constraints is not None and resumed_boundary:
        constraint_error = constraints.max_error(positions, cell)
    elif constraints is not None and not reuse_boundary:
        positions, constraint_error = constraints.apply_positions(positions, masses, cell)
        velocities = constraints.apply_velocities(positions, velocities, masses, cell)
    monitor = _ConstraintMonitor(constraints, cell)
    if not reuse_boundary or resumed_boundary:
        _require_valid_distances(
            constraints, positions, cell, label="initial steering state", error=constraint_error
        )
    remove_com = config.center_of_mass_motion_interval is not None and positions.shape[0] > 1
    temperature_dof = _temperature_degrees_of_freedom(positions, constraints, remove_com=remove_com)

    if neighbor_manager is None:
        neighbor_list = None
    elif (
        reuse_boundary or (resumed_boundary and initial_forces is not None)
    ) and neighbor_manager.neighbor_list is not None:
        _validate_neighbor_manager_cell(neighbor_manager, cell)
        neighbor_list = neighbor_manager.neighbor_list
    else:
        neighbor_list = neighbor_manager.update(positions)
    pairs = None if neighbor_list is None else neighbor_list.pairs
    pair_count = _dense_pair_count(positions) if neighbor_list is None else neighbor_list.pair_count
    rebuild_count = 0 if neighbor_manager is None else neighbor_manager.rebuild_count

    if not record_initial_frame:
        potential_energy = None
        if initial_forces is not None:
            forces = as_mx_array(initial_forces)
        else:
            potential_energy, forces = _energy_forces_with_bias(
                positions,
                base_terms,
                bias,
                cell=cell,
                pairs=pairs,
            )
        energy_by_term: dict[str, mx.array] | None = {}
    else:
        potential_energy, forces, energy_by_term = _energy_forces_with_bias_by_term(
            positions,
            named_base_terms,
            bias,
            cell=cell,
            pairs=pairs,
            include_components=emit_term_energy,
        )
        if resumed_boundary and initial_forces is not None:
            forces = as_mx_array(initial_forces)
    state = SimulationState(
        positions=positions,
        velocities=velocities,
        masses=masses,
        forces=forces,
        step=config.initial_step,
        time=config.initial_time,
    )

    if segment_carry is not None and segment_carry.accumulated_work is not None:
        raw_work = segment_carry.accumulated_work
        if isinstance(raw_work, (int, float, np.integer, np.floating)):
            accumulated_work_f64 = float(raw_work)
        else:
            carry_work_np = np.asarray(as_mx_array(raw_work))
            carry_work_val = float(carry_work_np.item())
            if (
                segment_carry.accumulated_work_f64 is not None
                and float(
                    np.asarray(
                        segment_carry.accumulated_work_f64,
                        dtype=carry_work_np.dtype,
                    )
                )
                == carry_work_val
            ):
                accumulated_work_f64 = float(segment_carry.accumulated_work_f64)
            else:
                accumulated_work_f64 = carry_work_val
    elif segment_carry is not None and segment_carry.accumulated_work_f64 is not None:
        accumulated_work_f64 = float(segment_carry.accumulated_work_f64)
    else:
        accumulated_work_f64 = 0.0

    if segment_carry is not None and segment_carry.rng_step_offset is not None:
        rng_step_offset = int(segment_carry.rng_step_offset)
    elif thermostat.rng_step_offset is not None:
        rng_step_offset = int(thermostat.rng_step_offset)
    else:
        rng_step_offset = int(config.initial_step)

    if segment_carry is not None and segment_carry.prng_key is not None:
        key = segment_carry.prng_key
    else:
        key = _advance_prng_key(_local_prng_key(thermostat.seed), rng_step_offset)

    velocity_decay = exp(-thermostat.friction * config.dt)
    noise_scale = sqrt(
        (1.0 - velocity_decay * velocity_decay)
        * thermostat.temperature
        * config.boltzmann_constant
        / config.kinetic_energy_scale
    )
    previous_target = (
        initial_target
        if segment_carry is None or segment_carry.previous_target is None
        else float(segment_carry.previous_target)
    )
    thermostat_metadata = _thermostat_metadata(
        thermostat,
        dof=temperature_dof,
        boltzmann_constant=config.boltzmann_constant,
        rng_step_offset=rng_step_offset,
    )

    sampled_positions: list[mx.array] = []
    sampled_velocities: list[mx.array] = []
    sampled_steps: list[int] = []
    sampled_times: list[float] = []
    sampled_cv: list[mx.array] = []
    sampled_target: list[mx.array] = []
    sampled_bias_energy: list[mx.array] = []
    sampled_work: list[float] = []
    diagnostic_steps: list[int] = []
    diagnostic_times: list[float] = []
    diagnostic_cv: list[mx.array] = []
    diagnostic_target: list[mx.array] = []
    diagnostic_bias_energy: list[mx.array] = []
    diagnostic_work: list[float] = []
    pending_work_cvs: list[mx.array] = []
    pending_work_targets: list[float] = []
    pending_work_deltas: list[float] = []
    pending_sampled_slots: list[tuple[int, int]] = []
    pending_diagnostic_slots: list[tuple[int, int]] = []

    def _flush_pending_work(*extra_eval: mx.array) -> None:
        nonlocal accumulated_work_f64
        if not pending_work_cvs:
            if extra_eval:
                mx.eval(*extra_eval)
            return
        if len(pending_work_cvs) == 1:
            batch = pending_work_cvs[0]
            mx.eval(*extra_eval, batch)
            cv_values: Sequence[float] = (float(np.asarray(batch)),)
        else:
            batch = mx.stack(pending_work_cvs)
            mx.eval(*extra_eval, batch)
            cv_values = np.asarray(batch, dtype=np.float64).tolist()
        cumulative_after: list[float] = []
        for cv_val, step_target, step_delta in zip(
            cv_values,
            pending_work_targets,
            pending_work_deltas,
            strict=True,
        ):
            accumulated_work_f64 += (-k * (float(cv_val) - step_target)) * step_delta
            cumulative_after.append(accumulated_work_f64)
        for slot_idx, step_offset in pending_sampled_slots:
            sampled_work[slot_idx] = cumulative_after[step_offset]
        for slot_idx, step_offset in pending_diagnostic_slots:
            diagnostic_work[slot_idx] = cumulative_after[step_offset]
        pending_work_cvs.clear()
        pending_work_targets.clear()
        pending_work_deltas.clear()
        pending_sampled_slots.clear()
        pending_diagnostic_slots.clear()
    potential_energies: list[mx.array] = []
    potential_energy_by_term: dict[str, list[mx.array]] = {}
    kinetic_energies: list[mx.array] = []
    temperatures: list[mx.array] = []
    pair_counts: list[int] = []
    rebuild_counts: list[int] = []
    constraint_errors: list[mx.array] = []

    if record_initial_frame:
        cv = bias.collective_variable(state.positions, cell=cell)
        bias_energy = bias.potential_energy(state.positions, cell=cell)
        initial_target_arr = mx.array(initial_target, dtype=positions.dtype)
        if keep_samples or reporters_tuple:
            mx.eval(state.positions, state.velocities)
        if keep_samples:
            sampled_positions.append(state.positions)
            sampled_velocities.append(state.velocities)
            sampled_steps.append(config.initial_step)
            sampled_times.append(config.initial_time)
            sampled_cv.append(cv)
            sampled_target.append(initial_target_arr)
            sampled_bias_energy.append(bias_energy)
            sampled_work.append(accumulated_work_f64)
        _record_diagnostic_value(diagnostic_steps, config.initial_step, retain=keep_diagnostics)
        _record_diagnostic_value(diagnostic_times, config.initial_time, retain=keep_diagnostics)
        _record_diagnostic_value(diagnostic_cv, cv, retain=keep_diagnostics)
        _record_diagnostic_value(diagnostic_target, initial_target_arr, retain=keep_diagnostics)
        _record_diagnostic_value(diagnostic_bias_energy, bias_energy, retain=keep_diagnostics)
        _record_diagnostic_value(diagnostic_work, accumulated_work_f64, retain=keep_diagnostics)
        assert potential_energy is not None
        _record_diagnostic_value(potential_energies, potential_energy, retain=keep_diagnostics)
        if keep_diagnostics and energy_by_term is not None:
            for name, energy in energy_by_term.items():
                _record_diagnostic_value(
                    potential_energy_by_term.setdefault(name, []),
                    energy,
                    retain=True,
                )
        init_ke = kinetic_energy(
            state.velocities,
            masses,
            kinetic_energy_scale=config.kinetic_energy_scale,
        )
        init_temp = instantaneous_temperature(
            state.velocities,
            masses,
            dof=temperature_dof,
            remove_com=remove_com,
            kinetic_energy_scale=config.kinetic_energy_scale,
            boltzmann_constant=config.boltzmann_constant,
        )
        _record_diagnostic_value(kinetic_energies, init_ke, retain=keep_diagnostics)
        _record_diagnostic_value(temperatures, init_temp, retain=keep_diagnostics)
        _record_diagnostic_value(pair_counts, pair_count, retain=keep_diagnostics)
        _record_diagnostic_value(rebuild_counts, rebuild_count, retain=keep_diagnostics)
        _record_diagnostic_value(constraint_errors, constraint_error, retain=keep_diagnostics)
        if reporters_tuple:
            _notify_reporters(
                reporters_tuple,
                ReporterEvent(
                    ensemble="steered_nvt",
                    event_type="sample",
                    step=config.initial_step,
                    time=config.initial_time,
                    state=state,
                    thermostat=thermostat_metadata,
                    cell=cell,
                ),
            )
            _notify_reporters(
                reporters_tuple,
                ReporterEvent(
                    ensemble="steered_nvt",
                    event_type="diagnostic",
                    step=config.initial_step,
                    time=config.initial_time,
                    state=state,
                    potential_energy=potential_energy,
                    kinetic_energy=init_ke,
                    total_energy=potential_energy + init_ke,
                    temperature=init_temp,
                    energy_by_term=(
                        {} if (not emit_term_energy or energy_by_term is None) else energy_by_term
                    ),
                    pair_count=pair_count,
                    rebuild_count=rebuild_count,
                    constraint_max_error=constraint_error,
                    thermostat=thermostat_metadata,
                    cell=cell,
                ),
            )

    for local_step in range(1, config.steps + 1):
        current_step = config.initial_step + local_step
        current_time = config.initial_time + local_step * config.dt
        acceleration = config.force_to_acceleration_scale * state.forces / masses[:, None]
        velocities_half = state.velocities + 0.5 * config.dt * acceleration
        next_positions = state.positions + 0.5 * config.dt * velocities_half
        if wrap_positions:
            next_positions = cell.wrap(next_positions)

        keys = mx.random.split(key, 2)
        key = keys[0]
        noise = mx.random.normal(state.velocities.shape, key=keys[1])
        thermal_scale = noise_scale / mx.sqrt(masses)[:, None]
        thermostatted_velocities = velocity_decay * velocities_half + thermal_scale * noise

        next_positions = next_positions + 0.5 * config.dt * thermostatted_velocities
        if wrap_positions:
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

        target = float(target_start + target_velocity * (protocol_time + local_step * config.dt))
        bias = replace(bias, target=target)
        is_final_local = local_step == config.steps
        is_recorded_final = record_final_frame_always and is_final_local
        diagnostic_step = _is_diagnostic_step(
            current_step,
            config,
            final=is_recorded_final,
        )
        sample_step = current_step % config.sample_interval == 0 or is_recorded_final
        if diagnostic_step:
            potential_energy, next_forces, energy_by_term = _energy_forces_with_bias_by_term(
                next_positions,
                named_base_terms,
                bias,
                cell=cell,
                pairs=pairs,
                include_components=emit_term_energy,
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
        pending_work_cvs.append(cv)
        pending_work_targets.append(target)
        pending_work_deltas.append(target_delta)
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
        if remove_com and current_step % config.center_of_mass_motion_interval == 0:
            next_velocities = _remove_center_of_mass_velocity(next_velocities, masses)
        state = SimulationState(
            positions=next_positions,
            velocities=next_velocities,
            masses=masses,
            forces=next_forces,
            step=current_step,
            time=current_time,
        )
        frame = (
            replace(state, positions=cell.wrap(state.positions))
            if wrap_frames and (sample_step or diagnostic_step)
            else state
        )
        if reporters_tuple and (sample_step or diagnostic_step):
            thermostat_metadata = _thermostat_metadata(
                thermostat,
                dof=temperature_dof,
                boltzmann_constant=config.boltzmann_constant,
                rng_step_offset=rng_step_offset + local_step,
            )

        target_arr = (
            mx.array(target, dtype=positions.dtype)
            if (sample_step or diagnostic_step)
            else None
        )
        monitor.observe(next_positions, constraint_error)
        eval_step = current_step % config.evaluation_interval == 0 or local_step == config.steps
        if sample_step:
            if keep_samples or reporters_tuple or is_final_local:
                mx.eval(state.positions, state.velocities, frame.positions, *monitor.values())
                monitor.check(current_step)
            if keep_samples:
                assert target_arr is not None
                sampled_positions.append(frame.positions)
                sampled_velocities.append(state.velocities)
                sampled_steps.append(current_step)
                sampled_times.append(state.time)
                sampled_cv.append(cv)
                sampled_target.append(target_arr)
                sampled_bias_energy.append(bias_energy)
                pending_sampled_slots.append((len(sampled_work), len(pending_work_cvs) - 1))
                sampled_work.append(0.0)
            if reporters_tuple:
                _notify_reporters(
                    reporters_tuple,
                    ReporterEvent(
                        ensemble="steered_nvt",
                        event_type="sample",
                        step=current_step,
                        time=state.time,
                        state=frame,
                        thermostat=thermostat_metadata,
                        cell=cell,
                    ),
                )
        if diagnostic_step:
            assert target_arr is not None
            ke = kinetic_energy(
                state.velocities,
                masses,
                kinetic_energy_scale=config.kinetic_energy_scale,
            )
            temp = instantaneous_temperature(
                state.velocities,
                masses,
                dof=temperature_dof,
                remove_com=remove_com,
                kinetic_energy_scale=config.kinetic_energy_scale,
                boltzmann_constant=config.boltzmann_constant,
            )
            _record_diagnostic_value(diagnostic_steps, current_step, retain=keep_diagnostics)
            _record_diagnostic_value(diagnostic_times, state.time, retain=keep_diagnostics)
            _record_diagnostic_value(diagnostic_cv, cv, retain=keep_diagnostics)
            _record_diagnostic_value(diagnostic_target, target_arr, retain=keep_diagnostics)
            _record_diagnostic_value(diagnostic_bias_energy, bias_energy, retain=keep_diagnostics)
            if not keep_diagnostics:
                diagnostic_work.clear()
                pending_diagnostic_slots.clear()
            pending_diagnostic_slots.append((len(diagnostic_work), len(pending_work_cvs) - 1))
            diagnostic_work.append(0.0)
            _record_diagnostic_value(potential_energies, potential_energy, retain=keep_diagnostics)
            if keep_diagnostics and energy_by_term is not None:
                for name, energy in energy_by_term.items():
                    _record_diagnostic_value(
                        potential_energy_by_term.setdefault(name, []),
                        energy,
                        retain=True,
                    )
            _record_diagnostic_value(kinetic_energies, ke, retain=keep_diagnostics)
            _record_diagnostic_value(temperatures, temp, retain=keep_diagnostics)
            _record_diagnostic_value(pair_counts, pair_count, retain=keep_diagnostics)
            _record_diagnostic_value(rebuild_counts, rebuild_count, retain=keep_diagnostics)
            _record_diagnostic_value(constraint_errors, constraint_error, retain=keep_diagnostics)
            if reporters_tuple:
                _notify_reporters(
                    reporters_tuple,
                    ReporterEvent(
                        ensemble="steered_nvt",
                        event_type="diagnostic",
                        step=current_step,
                        time=state.time,
                        state=frame,
                        potential_energy=potential_energy,
                        kinetic_energy=ke,
                        total_energy=potential_energy + ke,
                        temperature=temp,
                        energy_by_term=(
                            {}
                            if (not emit_term_energy or energy_by_term is None)
                            else energy_by_term
                        ),
                        pair_count=pair_count,
                        rebuild_count=rebuild_count,
                        constraint_max_error=constraint_error,
                        thermostat=thermostat_metadata,
                        cell=cell,
                    ),
                )
        if eval_step:
            _flush_pending_work(
                state.positions,
                state.velocities,
                state.forces,
                potential_energy,
                cv,
                key,
                *monitor.values(),
            )
            monitor.check(current_step)
            if pressure_check is not None and local_step < config.steps:
                pressure_check.before_continuation(current_step)

    if segment_carry is not None:
        accumulated_work_mx = mx.array(accumulated_work_f64, dtype=positions.dtype)
        segment_carry.boundary_finite = _finite_boundary(state, accumulated_work_mx)
        mx.eval(
            key,
            accumulated_work_mx,
            constraint_error,
            state.positions,
            state.velocities,
            state.forces,
            segment_carry.boundary_finite,
        )
        segment_carry.prng_key = key
        segment_carry.rng_step_offset = int(rng_step_offset) + int(config.steps)
        segment_carry.accumulated_work = accumulated_work_mx
        segment_carry.accumulated_work_f64 = accumulated_work_f64
        segment_carry.previous_target = float(previous_target)
        segment_carry.protocol_time = float(protocol_time + config.steps * config.dt)
        segment_carry.boundary_constraint_error = constraint_error
        if diagnostic_steps:
            segment_carry.last_diagnostic_step = int(diagnostic_steps[-1])

    _flush_reporters(reporters_tuple)
    potential_energy_series = _stack_or_empty(
        potential_energies,
        tail_shape=(),
        dtype=positions.dtype,
    )
    kinetic_energy_series = _stack_or_empty(
        kinetic_energies,
        tail_shape=(),
        dtype=positions.dtype,
    )
    return SteeredNVTResult(
        sampled_positions=_stack_or_empty(
            sampled_positions,
            tail_shape=(positions.shape[0], 3),
            dtype=positions.dtype,
        ),
        sampled_velocities=_stack_or_empty(
            sampled_velocities,
            tail_shape=(velocities.shape[0], 3),
            dtype=positions.dtype,
        ),
        sampled_steps=_array_or_empty(sampled_steps, dtype=mx.int32),
        sampled_time=_array_or_empty(sampled_times, dtype=positions.dtype),
        diagnostic_steps=_array_or_empty(diagnostic_steps, dtype=mx.int32),
        diagnostic_time=_array_or_empty(diagnostic_times, dtype=positions.dtype),
        potential_energy=potential_energy_series,
        kinetic_energy=kinetic_energy_series,
        total_energy=potential_energy_series + kinetic_energy_series,
        potential_energy_by_term={
            name: _stack_or_empty(energies, tail_shape=(), dtype=positions.dtype)
            for name, energies in potential_energy_by_term.items()
        },
        temperature=_stack_or_empty(temperatures, tail_shape=(), dtype=positions.dtype),
        pair_count=_array_or_empty(pair_counts, dtype=mx.int32),
        rebuild_count=_array_or_empty(rebuild_counts, dtype=mx.int32),
        constraint_max_error=_stack_or_empty(
            constraint_errors,
            tail_shape=(),
            dtype=positions.dtype,
        ),
        sampled_cv=_stack_or_empty(sampled_cv, tail_shape=(), dtype=positions.dtype),
        sampled_target=_stack_or_empty(sampled_target, tail_shape=(), dtype=positions.dtype),
        sampled_bias_energy=_stack_or_empty(
            sampled_bias_energy,
            tail_shape=(),
            dtype=positions.dtype,
        ),
        sampled_work=_array_or_empty(sampled_work, dtype=positions.dtype),
        diagnostic_cv=_stack_or_empty(diagnostic_cv, tail_shape=(), dtype=positions.dtype),
        diagnostic_target=_stack_or_empty(
            diagnostic_target,
            tail_shape=(),
            dtype=positions.dtype,
        ),
        diagnostic_bias_energy=_stack_or_empty(
            diagnostic_bias_energy,
            tail_shape=(),
            dtype=positions.dtype,
        ),
        diagnostic_work=_array_or_empty(diagnostic_work, dtype=positions.dtype),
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
    include_components: bool = True,
) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
    base_energy, base_forces, energy_by_term = _energy_forces_by_term(
        positions,
        force_terms,
        cell=cell,
        pairs=pairs,
        include_components=include_components,
    )
    bias_energy, bias_forces = bias.energy_forces(positions, cell=cell, pairs=pairs)
    if include_components:
        energy_by_term = dict(energy_by_term)
        energy_by_term[bias.name] = bias_energy
    else:
        energy_by_term = {}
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
