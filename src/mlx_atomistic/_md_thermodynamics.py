"""Thermodynamic observables shared by molecular-dynamics integrators."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.nonbonded import _MoleculeReduction, normalize_molecule_ids


def kinetic_energy(
    velocities: mx.array,
    masses: mx.array,
    *,
    kinetic_energy_scale: float = 1.0,
) -> mx.array:
    """Return the total kinetic energy in the configured unit system.

    Args:
        velocities: Per-particle velocities, shape ``(n_particles, 3)``.
        masses: Per-particle masses, shape ``(n_particles,)``.
        kinetic_energy_scale: Multiplicative factor converting the raw kinetic
            quantity into the configured energy unit. Defaults to ``1.0``.

    Returns:
        Scalar kinetic energy ``½ · scale · Σ_i m_i |v_i|²``.
    """

    velocities = as_mx_array(velocities)
    masses = as_mx_array(masses)
    return kinetic_energy_scale * 0.5 * mx.sum(masses[:, None] * velocities * velocities)


def _remove_center_of_mass_velocity(
    velocities: mx.array,
    masses: mx.array,
    *,
    total_mass: mx.array | None = None,
) -> mx.array:
    if total_mass is None:
        total_mass = mx.sum(masses)
    center_velocity = mx.sum(masses[:, None] * velocities, axis=0) / total_mass
    return velocities - center_velocity


def instantaneous_temperature(
    velocities: mx.array,
    masses: mx.array,
    *,
    dof: int | None = None,
    remove_com: bool = False,
    kinetic_energy_scale: float = 1.0,
    boltzmann_constant: float = 1.0,
) -> mx.array:
    """Return the instantaneous temperature from the kinetic energy.

    Args:
        velocities: Per-particle velocities, shape ``(n_particles, 3)``.
        masses: Per-particle masses, shape ``(n_particles,)``.
        dof: Number of thermal degrees of freedom after all exclusions.
            By default only the requested translation modes are excluded.
        remove_com: Subtract mass-weighted center-of-mass motion for two
            or more particles before evaluating thermal kinetic energy.
        kinetic_energy_scale: Energy-unit factor forwarded to
            `kinetic_energy`. Defaults to ``1.0``.
        boltzmann_constant: Boltzmann constant in the configured units.
            Defaults to ``1.0`` (reduced units).

    Returns:
        Scalar temperature ``2·E_kin / (dof · k_B)``.
    """

    if dof is None:
        dof = _temperature_degrees_of_freedom(velocities, None, remove_com=remove_com)
    if remove_com and velocities.shape[0] > 1:
        velocities = _remove_center_of_mass_velocity(as_mx_array(velocities), as_mx_array(masses))
    return (
        2.0
        * kinetic_energy(
            velocities,
            masses,
            kinetic_energy_scale=kinetic_energy_scale,
        )
        / (dof * boltzmann_constant)
    )


def virial_tensor(positions: mx.array, forces: mx.array) -> mx.array:
    """Return the non-periodic configurational virial tensor.

    Args:
        positions: Particle coordinates, shape ``(n_particles, 3)``.
        forces: Forces on each particle, shape ``(n_particles, 3)``.

    Returns:
        The ``(3, 3)`` virial tensor ``positionsᵀ · forces``.

    Raises:
        ValueError: If ``positions`` and ``forces`` do not both have
            shape ``(n_particles, 3)``.
    """

    positions = as_mx_array(positions)
    forces = as_mx_array(forces)
    if positions.shape != forces.shape or positions.ndim != 2 or positions.shape[1] != 3:
        msg = "positions and forces must both have shape (n_particles, 3)"
        raise ValueError(msg)
    return mx.sum(positions[:, :, None] * forces[:, None, :], axis=0)


def kinetic_pressure_tensor(
    velocities: mx.array,
    masses: mx.array,
    *,
    kinetic_energy_scale: float = 1.0,
    molecule_ids: object | None = None,
    molecule_reduction: _MoleculeReduction | None = None,
) -> mx.array:
    """Return the kinetic momentum-flux tensor in the configured units.

    Args:
        velocities: Per-particle velocities, shape ``(n_particles, 3)``.
        masses: Per-particle masses, shape ``(n_particles,)``.
        kinetic_energy_scale: Multiplicative factor converting the raw kinetic
            quantity into the configured energy unit. Defaults to ``1.0``.
        molecule_ids: Optional contiguous per-particle molecule identifiers.
            When present, the tensor uses molecular center-of-mass momenta.
        molecule_reduction: Optional precomputed molecular reduction matching
            ``molecule_ids`` to avoid repeated CPU label grouping. Defaults to
            ``None``.

    Returns:
        The ``(3, 3)`` tensor ``scale · Σ_i m_i v_i ⊗ v_i``.

    Raises:
        ValueError: If ``velocities`` is not ``(n_particles, 3)`` or
            ``masses`` is not ``(n_particles,)``.
    """

    velocities = as_mx_array(velocities)
    masses = as_mx_array(masses)
    if velocities.ndim != 2 or velocities.shape[1] != 3:
        msg = "velocities must have shape (n_particles, 3)"
        raise ValueError(msg)
    if masses.shape != (velocities.shape[0],):
        msg = "masses must have shape (n_particles,)"
        raise ValueError(msg)
    if molecule_reduction is not None or molecule_ids is not None:
        if molecule_reduction is not None:
            reduction = molecule_reduction
        else:
            ids = normalize_molecule_ids(
                molecule_ids,
                particle_count=velocities.shape[0],
            )
            reduction = _MoleculeReduction.from_ids(ids, dtype=masses.dtype)
        molecule_masses = reduction.sums(masses)
        molecule_momenta = reduction.sums(masses[:, None] * velocities)
        molecule_velocities = molecule_momenta / molecule_masses[:, None]
        weighted_velocities = molecule_masses[:, None] * molecule_velocities
        return kinetic_energy_scale * mx.sum(
            molecule_velocities[:, :, None] * weighted_velocities[:, None, :],
            axis=0,
        )
    weighted_velocities = masses[:, None] * velocities
    return kinetic_energy_scale * mx.sum(
        velocities[:, :, None] * weighted_velocities[:, None, :],
        axis=0,
    )


def _zero_scalar(dtype: mx.Dtype) -> mx.array:
    """Return a local scalar zero created on the active MLX device and stream."""

    return mx.array(0.0, dtype=dtype)


def _zero_tensor33(
    dtype: mx.Dtype,
    *,
    zero_scalar: mx.array | None = None,
) -> mx.array:
    """Return a zero ``(3, 3)`` broadcast view backed by a single scalar."""

    base = _zero_scalar(dtype) if zero_scalar is None else zero_scalar
    return mx.broadcast_to(base, (3, 3))


def _broadcast_zero_series(
    count: int,
    *,
    tail_shape: tuple[int, ...],
    dtype: mx.Dtype,
    zero_scalar: mx.array | None = None,
) -> mx.array:
    """Return an O(1)-memory zero broadcast view with shape ``(count, *tail_shape)``."""

    base = _zero_scalar(dtype) if zero_scalar is None else zero_scalar
    return mx.broadcast_to(base, (int(count), *tail_shape))


def _pressure_diagnostics_from_virial(
    virial: mx.array | None,
    positions: mx.array,
    velocities: mx.array,
    masses: mx.array,
    *,
    cell: Cell | None,
    kinetic_energy_scale: float,
    enabled: bool,
    molecule_ids: object | None = None,
    molecule_reduction: _MoleculeReduction | None = None,
) -> tuple[mx.array | None, mx.array | None, mx.array | None]:
    """Assemble pressure from the virial owned by one diagnostic evaluation."""

    del positions
    if not enabled:
        return None, None, None
    if virial is None:
        msg = "enabled pressure diagnostics require a configurational virial"
        raise RuntimeError(msg)
    if cell is None:
        return virial, None, None
    volume = cell.volume
    if float(np.asarray(volume)) <= 0.0:
        msg = "pressure diagnostics require positive cell volume"
        raise ValueError(msg)
    kinetic_tensor = kinetic_pressure_tensor(
        velocities,
        masses,
        kinetic_energy_scale=kinetic_energy_scale,
        molecule_ids=molecule_ids,
        molecule_reduction=molecule_reduction,
    )
    tensor = (kinetic_tensor + virial) / volume
    return virial, tensor, mx.trace(tensor) / 3.0


_INITIALIZE_EXPORTS = frozenset(
    {
        "SpeedDistributionResult",
        "maxwell_boltzmann_speed_distribution",
    }
)


def __getattr__(name: str):
    if name in _INITIALIZE_EXPORTS:
        from mlx_atomistic import initialize

        return getattr(initialize, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _INITIALIZE_EXPORTS)


def _temperature_degrees_of_freedom(
    positions: mx.array,
    constraints: DistanceConstraints | None,
    *,
    remove_com: bool,
) -> int:
    return _thermal_dof(
        positions.shape[0], 0 if constraints is None else constraints.pairs.shape[0],
        remove_com=remove_com,
    )


def _thermal_dof(n_atoms: int, n_constraints: int, *, remove_com: bool) -> int:
    removed = 3 if remove_com and n_atoms > 1 else 0
    return max(1, 3 * n_atoms - n_constraints - removed)
