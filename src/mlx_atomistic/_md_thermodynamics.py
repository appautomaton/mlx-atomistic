"""Thermodynamic observables shared by molecular-dynamics integrators."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.nonbonded import _MoleculeReduction, normalize_molecule_ids
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K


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
    kinetic_energy_scale: float = 1.0,
    boltzmann_constant: float = 1.0,
) -> mx.array:
    """Return the instantaneous temperature from the kinetic energy.

    Args:
        velocities: Per-particle velocities, shape ``(n_particles, 3)``.
        masses: Per-particle masses, shape ``(n_particles,)``.
        dof: Degrees of freedom in the equipartition denominator; ``None``
            uses ``velocities.size`` (no constraints removed). Defaults to ``None``.
        kinetic_energy_scale: Energy-unit factor forwarded to
            `kinetic_energy`. Defaults to ``1.0``.
        boltzmann_constant: Boltzmann constant in the configured units.
            Defaults to ``1.0`` (reduced units).

    Returns:
        Scalar temperature ``2·E_kin / (dof · k_B)``.
    """

    if dof is None:
        dof = velocities.size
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
) -> mx.array:
    """Return the kinetic momentum-flux tensor in the configured units.

    Args:
        velocities: Per-particle velocities, shape ``(n_particles, 3)``.
        masses: Per-particle masses, shape ``(n_particles,)``.
        kinetic_energy_scale: Multiplicative factor converting the raw kinetic
            quantity into the configured energy unit. Defaults to ``1.0``.
        molecule_ids: Optional contiguous per-particle molecule identifiers.
            When present, the tensor uses molecular center-of-mass momenta.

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
    if molecule_ids is not None:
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
) -> tuple[mx.array, mx.array, mx.array]:
    """Assemble pressure from the virial owned by one diagnostic evaluation."""

    if not enabled:
        zeros = mx.zeros((3, 3), dtype=positions.dtype)
        return zeros, zeros, mx.sum(positions[:, 0] * 0.0)
    if virial is None:
        msg = "enabled pressure diagnostics require a configurational virial"
        raise RuntimeError(msg)
    if cell is None:
        zeros = mx.zeros((3, 3), dtype=virial.dtype)
        return virial, zeros, mx.sum(virial * 0.0)
    volume = cell.volume
    if float(np.asarray(volume)) <= 0.0:
        msg = "pressure diagnostics require positive cell volume"
        raise ValueError(msg)
    kinetic_tensor = kinetic_pressure_tensor(
        velocities,
        masses,
        kinetic_energy_scale=kinetic_energy_scale,
        molecule_ids=molecule_ids,
    )
    tensor = (kinetic_tensor + virial) / volume
    return virial, tensor, mx.trace(tensor) / 3.0


@dataclass(frozen=True)
class SpeedDistributionResult:
    """Empirical and analytic Maxwell-Boltzmann speed distributions."""

    bin_edges: np.ndarray
    bin_centers: np.ndarray
    empirical_density: np.ndarray
    analytic_pdf: np.ndarray
    group_temperature: float


def maxwell_boltzmann_speed_distribution(
    velocities: np.ndarray | mx.array,
    masses: np.ndarray | mx.array,
    *,
    temperature: float,
    boltzmann_constant: float = BOLTZMANN_CONSTANT_KJ_MOL_K,
    kinetic_energy_scale: float = 0.01,
    atom_mask: np.ndarray | None = None,
    bins: int | np.ndarray = 50,
    dof_per_atom: float = 3.0,
) -> SpeedDistributionResult:
    """Compare empirical atomic speeds against the Maxwell-Boltzmann speed PDF.

    For a selection containing multiple atomic masses, ``analytic_pdf`` is the
    equal-weight mixture over the selected atoms of the 3D Maxwell-Boltzmann
    speed density
    ``4 * pi * (a / pi)**1.5 * v**2 * exp(-a * v**2)``, where
    ``a = m * kinetic_energy_scale / (2 * boltzmann_constant * temperature)``.

    Args:
        velocities: Atomic velocities with shape ``(n_atoms, 3)`` or
            ``(n_frames, n_atoms, 3)``.
        masses: Per-atom masses with shape ``(n_atoms,)``.
        temperature: Target temperature used for the analytic PDF.
        boltzmann_constant: Boltzmann constant in the configured unit system.
            Defaults to ``BOLTZMANN_CONSTANT_KJ_MOL_K``.
        kinetic_energy_scale: Multiplicative factor converting
            ``0.5 * mass * speed**2`` into the configured energy unit.
            Defaults to ``0.01`` (Dalton, Angstrom, picosecond to kJ/mol).
        atom_mask: Optional boolean mask with shape ``(n_atoms,)`` selecting a
            subset of atoms. ``None`` selects every atom. Defaults to ``None``.
        bins: Positive integer count of uniform speed bins spanning
            ``[0, max(max_speed, 6 * sigma_max)]``, or a 1D array of strictly
            increasing non-negative bin edges. Defaults to ``50``.
        dof_per_atom: Effective degrees of freedom per selected atom used to
            compute ``group_temperature``. Defaults to ``3.0``.

    Returns:
        A `SpeedDistributionResult` containing ``bin_edges``, ``bin_centers``,
        ``empirical_density``, ``analytic_pdf``, and ``group_temperature``.

    Raises:
        ValueError: If array shapes, mask values, bin definitions, or scalar
            thermodynamic parameters are invalid.
    """

    if not np.isfinite(temperature) or temperature <= 0.0:
        msg = "temperature must be finite and positive"
        raise ValueError(msg)
    if not np.isfinite(boltzmann_constant) or boltzmann_constant <= 0.0:
        msg = "boltzmann_constant must be finite and positive"
        raise ValueError(msg)
    if not np.isfinite(kinetic_energy_scale) or kinetic_energy_scale <= 0.0:
        msg = "kinetic_energy_scale must be finite and positive"
        raise ValueError(msg)
    if not np.isfinite(dof_per_atom) or dof_per_atom <= 0.0:
        msg = "dof_per_atom must be finite and positive"
        raise ValueError(msg)

    velocities_np = np.asarray(velocities, dtype=np.float64)
    if velocities_np.ndim == 2:
        velocities_np = velocities_np[None, :, :]
    elif velocities_np.ndim != 3:
        msg = "velocities must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
        raise ValueError(msg)
    if (
        velocities_np.shape[0] == 0
        or velocities_np.shape[1] == 0
        or velocities_np.shape[2] != 3
    ):
        msg = "velocities must have shape (n_atoms, 3) or (n_frames, n_atoms, 3)"
        raise ValueError(msg)
    if not np.all(np.isfinite(velocities_np)):
        msg = "velocities must be finite"
        raise ValueError(msg)

    n_atoms = velocities_np.shape[1]
    masses_np = np.asarray(masses, dtype=np.float64)
    if masses_np.shape != (n_atoms,):
        msg = "masses must have shape (n_atoms,)"
        raise ValueError(msg)
    if not np.all(np.isfinite(masses_np)) or np.any(masses_np <= 0.0):
        msg = "masses must be finite and positive"
        raise ValueError(msg)

    if atom_mask is not None:
        mask = np.asarray(atom_mask)
        if mask.dtype != np.bool_ or mask.shape != (n_atoms,):
            msg = "atom_mask must be a boolean array with shape (n_atoms,)"
            raise ValueError(msg)
        if not np.any(mask):
            msg = "atom_mask must select at least one atom"
            raise ValueError(msg)
        selected_velocities = velocities_np[:, mask, :]
        selected_masses = masses_np[mask]
    else:
        selected_velocities = velocities_np
        selected_masses = masses_np

    speed_sq = np.sum(selected_velocities * selected_velocities, axis=-1)
    speeds = np.sqrt(speed_sq).reshape(-1)
    mean_kinetic_energy = (
        0.5
        * kinetic_energy_scale
        * float(np.mean(np.sum(selected_masses[None, :] * speed_sq, axis=1)))
    )
    group_temperature = float(
        2.0
        * mean_kinetic_energy
        / (selected_masses.size * dof_per_atom * boltzmann_constant)
    )

    if isinstance(bins, (int, np.integer)) and not isinstance(bins, bool):
        n_bins = int(bins)
        if n_bins <= 0:
            msg = "bins must be a positive integer or strictly increasing finite 1D edges"
            raise ValueError(msg)
        sigma_max = float(
            np.sqrt(
                (boltzmann_constant * temperature)
                / (kinetic_energy_scale * float(np.min(selected_masses)))
            )
        )
        max_speed = max(float(np.max(speeds)), 6.0 * sigma_max)
        bin_edges = np.linspace(0.0, max_speed, n_bins + 1, dtype=np.float64)
    else:
        bin_edges = np.asarray(bins, dtype=np.float64)
        if (
            bin_edges.ndim != 1
            or bin_edges.size < 2
            or not np.all(np.isfinite(bin_edges))
            or np.any(np.diff(bin_edges) <= 0.0)
        ):
            msg = "bins must be a positive integer or strictly increasing finite 1D edges"
            raise ValueError(msg)
        if bin_edges[0] < 0.0:
            msg = "speed bin edges must be non-negative"
            raise ValueError(msg)

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_widths = np.diff(bin_edges)
    counts, _ = np.histogram(speeds, bins=bin_edges)
    total_count = int(np.sum(counts))
    if total_count > 0:
        empirical_density = counts.astype(np.float64) / (total_count * bin_widths)
    else:
        empirical_density = np.zeros_like(bin_centers, dtype=np.float64)

    unique_masses, mass_counts = np.unique(selected_masses, return_counts=True)
    weights = mass_counts.astype(np.float64) / float(selected_masses.size)
    exponent_scale = (unique_masses * kinetic_energy_scale) / (
        2.0 * boltzmann_constant * temperature
    )
    prefactor = 4.0 * np.pi * np.power(exponent_scale / np.pi, 1.5)
    v_sq = bin_centers * bin_centers
    component_pdfs = (
        prefactor[:, None] * v_sq[None, :] * np.exp(-exponent_scale[:, None] * v_sq[None, :])
    )
    analytic_pdf = np.sum(weights[:, None] * component_pdfs, axis=0)

    return SpeedDistributionResult(
        bin_edges=bin_edges,
        bin_centers=bin_centers,
        empirical_density=empirical_density,
        analytic_pdf=analytic_pdf,
        group_temperature=group_temperature,
    )


def _temperature_degrees_of_freedom(
    positions: mx.array,
    constraints: DistanceConstraints | None,
    *,
    remove_com: bool = True,
) -> int:
    dof = int(positions.size)
    if constraints is not None:
        dof -= int(constraints.pairs.shape[0])
    if remove_com and positions.shape[0] > 1:
        dof -= 3
    return max(1, dof)
