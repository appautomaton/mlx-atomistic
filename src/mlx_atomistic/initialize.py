"""Initial configurations, thermal velocities, and speed diagnostics for MD."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import mlx.core as mx
import numpy as np

from mlx_atomistic._md_thermodynamics import (
    _remove_center_of_mass_velocity,
    _temperature_degrees_of_freedom,
    instantaneous_temperature,
)
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K


def _validate_real_scalar(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a real scalar"
        raise ValueError(msg)
    return float(value)


def _validate_positive_finite(name: str, value: object) -> float:
    scalar = _validate_real_scalar(name, value)
    if not np.isfinite(scalar) or scalar <= 0.0:
        msg = f"{name} must be finite and positive"
        raise ValueError(msg)
    return scalar


def _validate_non_negative_finite(name: str, value: object) -> float:
    scalar = _validate_real_scalar(name, value)
    if not np.isfinite(scalar) or scalar < 0.0:
        msg = f"{name} must be finite and non-negative"
        raise ValueError(msg)
    return scalar


def _validate_positive_int(name: str, value: object) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) <= 0
    ):
        msg = f"{name} must be a positive integer"
        raise ValueError(msg)
    return int(value)


def _as_numeric_float64_array(name: str, value: object) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must be a numeric array, not boolean or non-numeric"
        raise ValueError(msg)
    if np.issubdtype(raw.dtype, np.complexfloating):
        msg = f"{name} must be a real numeric array"
        raise ValueError(msg)
    return raw.astype(np.float64, copy=False)


def _validate_masses_np(n_particles: int, masses) -> np.ndarray:
    if masses is None:
        return np.ones((n_particles,), dtype=np.float64)
    masses_np = _as_numeric_float64_array("masses", masses)
    if masses_np.shape != (n_particles,):
        msg = "masses must have shape (n_particles,)"
        raise ValueError(msg)
    if not np.all(np.isfinite(masses_np)) or np.any(masses_np <= 0.0):
        msg = "masses must be finite and positive"
        raise ValueError(msg)
    return masses_np


@dataclass(frozen=True)
class SpeedDistributionResult:
    """Empirical and analytic Maxwell-Boltzmann speed distributions.

    Args:
        bin_edges: Monotonically increasing speed bin boundaries, shape
            ``(n_bins + 1,)``.
        bin_centers: Midpoints of each speed bin, shape ``(n_bins,)``.
        empirical_density: Empirical speed density normalized over all
            sampled atoms and frames, shape ``(n_bins,)``.
        analytic_pdf: Mass-mixture Maxwell-Boltzmann speed density evaluated
            at ``bin_centers``, shape ``(n_bins,)``.
        group_temperature: Mean equipartition temperature of the selected
            atoms across all frames using ``dof_per_atom``.
    """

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

    temperature = _validate_positive_finite("temperature", temperature)
    boltzmann_constant = _validate_positive_finite("boltzmann_constant", boltzmann_constant)
    kinetic_energy_scale = _validate_positive_finite("kinetic_energy_scale", kinetic_energy_scale)
    dof_per_atom = _validate_positive_finite("dof_per_atom", dof_per_atom)

    velocities_np = _as_numeric_float64_array("velocities", velocities)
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
    masses_np = _validate_masses_np(n_atoms, masses)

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

    if isinstance(bins, (bool, np.bool_)):
        msg = "bins must be a positive integer or strictly increasing finite 1D edges"
        raise ValueError(msg)
    if isinstance(bins, (int, np.integer)):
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
        if not np.isfinite(max_speed) or max_speed <= 0.0:
            msg = "computed speed bin range must be positive"
            raise ValueError(msg)
        bin_edges = np.linspace(0.0, max_speed, n_bins + 1, dtype=np.float64)
    else:
        bin_edges = _as_numeric_float64_array("bins", bins)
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
    empirical_density = counts.astype(np.float64) / (speeds.size * bin_widths)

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


def simple_cubic_lattice(n_particles: int, *, density: float = 0.8) -> tuple[mx.array, Cell]:
    """Return positions on a simple cubic lattice and a cubic cell."""

    if n_particles <= 0:
        msg = "n_particles must be positive"
        raise ValueError(msg)
    if density <= 0.0:
        msg = "density must be positive"
        raise ValueError(msg)

    cells_per_axis = ceil(n_particles ** (1.0 / 3.0))
    length = (n_particles / density) ** (1.0 / 3.0)
    spacing = length / cells_per_axis

    positions = []
    for ix in range(cells_per_axis):
        for iy in range(cells_per_axis):
            for iz in range(cells_per_axis):
                positions.append([(ix + 0.5) * spacing, (iy + 0.5) * spacing, (iz + 0.5) * spacing])
                if len(positions) == n_particles:
                    return as_mx_array(positions), Cell.cubic(length)

    return as_mx_array(positions), Cell.cubic(length)


def fcc_lattice(n_particles: int, *, density: float = 0.8) -> tuple[mx.array, Cell]:
    """Return positions on an FCC lattice and a cubic cell."""

    if n_particles <= 0:
        msg = "n_particles must be positive"
        raise ValueError(msg)
    if density <= 0.0:
        msg = "density must be positive"
        raise ValueError(msg)

    cells_per_axis = ceil((n_particles / 4.0) ** (1.0 / 3.0))
    length = (n_particles / density) ** (1.0 / 3.0)
    lattice_constant = length / cells_per_axis
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
        dtype=np.float32,
    )

    positions = []
    for ix in range(cells_per_axis):
        for iy in range(cells_per_axis):
            for iz in range(cells_per_axis):
                origin = np.array([ix, iy, iz], dtype=np.float32)
                for offset in basis:
                    positions.append(((origin + offset) * lattice_constant).tolist())
                    if len(positions) == n_particles:
                        return as_mx_array(positions), Cell.cubic(length)

    return as_mx_array(positions), Cell.cubic(length)


def random_velocities(
    n_particles: int,
    *,
    temperature: float = 1.0,
    masses=None,
    seed: int | None = None,
    boltzmann_constant: float = 1.0,
    kinetic_energy_scale: float = 1.0,
) -> mx.array:
    """Draw Gaussian Maxwell-Boltzmann velocities in reduced or physical units.

    Each Cartesian component of particle ``i`` is sampled independently from
    ``N(0, sigma_i**2)`` with
    ``sigma_i = sqrt(boltzmann_constant * temperature / (kinetic_energy_scale * m_i))``.

    Args:
        n_particles: Number of particles to sample.
        temperature: Target temperature in reduced or physical units.
            Defaults to ``1.0``.
        masses: Optional per-particle masses with shape ``(n_particles,)``.
            ``None`` uses unit masses. Defaults to ``None``.
        seed: Optional NumPy random seed for reproducible draws.
            Defaults to ``None``.
        boltzmann_constant: Boltzmann constant in the configured unit system.
            Defaults to ``1.0`` (reduced units).
        kinetic_energy_scale: Multiplicative factor converting
            ``0.5 * mass * speed**2`` into the configured energy unit.
            Defaults to ``1.0`` (reduced units).

    Returns:
        Sampled velocities with shape ``(n_particles, 3)`` as ``mx.float32``.

    Raises:
        ValueError: If ``n_particles``, ``temperature``, ``masses``,
            ``boltzmann_constant``, or ``kinetic_energy_scale`` is invalid.
    """

    n_particles = _validate_positive_int("n_particles", n_particles)
    temperature = _validate_non_negative_finite("temperature", temperature)
    boltzmann_constant = _validate_positive_finite("boltzmann_constant", boltzmann_constant)
    kinetic_energy_scale = _validate_positive_finite("kinetic_energy_scale", kinetic_energy_scale)
    masses_np = _validate_masses_np(n_particles, masses)

    rng = np.random.default_rng(seed)
    std = np.sqrt((boltzmann_constant * temperature) / (kinetic_energy_scale * masses_np))[:, None]
    velocities = rng.normal(0.0, std, size=(n_particles, 3)).astype(np.float32)
    return as_mx_array(velocities)


def remove_center_of_mass_velocity(velocities, masses=None) -> mx.array:
    """Remove center-of-mass velocity."""

    velocities = as_mx_array(velocities)
    masses = as_mx_array([1.0] * velocities.shape[0]) if masses is None else as_mx_array(masses)
    return _remove_center_of_mass_velocity(velocities, masses)


def rescale_temperature(
    velocities,
    masses=None,
    *,
    temperature: float = 1.0,
    boltzmann_constant: float = 1.0,
    kinetic_energy_scale: float = 1.0,
    dof: int | None = None,
) -> mx.array:
    """Rescale velocities to match a target instantaneous temperature.

    Args:
        velocities: Atomic velocities with shape ``(n_particles, 3)``.
        masses: Optional per-particle masses with shape ``(n_particles,)``.
            ``None`` uses unit masses. Defaults to ``None``.
        temperature: Target temperature in reduced or physical units.
            Defaults to ``1.0``.
        boltzmann_constant: Boltzmann constant in the configured unit system.
            Defaults to ``1.0`` (reduced units).
        kinetic_energy_scale: Multiplicative factor converting
            ``0.5 * mass * speed**2`` into the configured energy unit.
            Defaults to ``1.0`` (reduced units).
        dof: Optional degrees of freedom in the equipartition denominator.
            ``None`` uses ``3 * n_particles``. Defaults to ``None``.

    Returns:
        Rescaled velocities with shape ``(n_particles, 3)``.

    Raises:
        ValueError: If velocity or mass shapes, ``dof``, scalar unit factors,
            or ``temperature`` are invalid, if ``velocities`` contains
            non-finite entries, or if ``temperature`` is positive while the
            current instantaneous temperature is zero or non-finite.
    """

    temperature = _validate_non_negative_finite("temperature", temperature)
    boltzmann_constant = _validate_positive_finite("boltzmann_constant", boltzmann_constant)
    kinetic_energy_scale = _validate_positive_finite("kinetic_energy_scale", kinetic_energy_scale)

    velocities_np = _as_numeric_float64_array("velocities", velocities)
    if velocities_np.ndim != 2 or velocities_np.shape[0] == 0 or velocities_np.shape[1] != 3:
        msg = "velocities must have shape (n_particles, 3)"
        raise ValueError(msg)
    if not np.all(np.isfinite(velocities_np)):
        msg = "velocities must be finite"
        raise ValueError(msg)

    masses_np = _validate_masses_np(velocities_np.shape[0], masses)

    if dof is not None:
        dof = _validate_positive_int("dof", dof)

    velocities_mx = as_mx_array(velocities)
    if temperature == 0.0:
        return mx.zeros_like(velocities_mx)

    masses_mx = as_mx_array(masses_np)
    current = float(
        np.array(
            instantaneous_temperature(
                velocities_mx,
                masses_mx,
                dof=dof,
                kinetic_energy_scale=kinetic_energy_scale,
                boltzmann_constant=boltzmann_constant,
            )
        )
    )
    if not np.isfinite(current) or current <= 0.0:
        msg = "cannot rescale velocities with zero instantaneous temperature"
        raise ValueError(msg)
    return velocities_mx * (temperature / current) ** 0.5


def thermal_velocities(
    n_particles: int,
    *,
    temperature: float = 1.0,
    masses=None,
    seed: int | None = None,
    boltzmann_constant: float = 1.0,
    kinetic_energy_scale: float = 1.0,
    positions=None,
    cell: Cell | None = None,
    constraints=None,
    remove_com: bool = True,
) -> mx.array:
    """Return thermalized velocities with optional COM removal and constraints.

    Draws Gaussian velocities, removes center-of-mass momentum when
    ``remove_com`` is ``True`` and ``n_particles > 1``, projects onto any
    holonomic velocity constraints, and rescales to the exact target
    temperature using the constrained degrees of freedom.

    Args:
        n_particles: Number of particles to initialize.
        temperature: Target temperature in reduced or physical units.
            Defaults to ``1.0``.
        masses: Optional per-particle masses with shape ``(n_particles,)``.
            ``None`` uses unit masses. Defaults to ``None``.
        seed: Optional NumPy random seed for reproducible draws.
            Defaults to ``None``.
        boltzmann_constant: Boltzmann constant in the configured unit system.
            Defaults to ``1.0`` (reduced units).
        kinetic_energy_scale: Multiplicative factor converting
            ``0.5 * mass * speed**2`` into the configured energy unit.
            Defaults to ``1.0`` (reduced units).
        positions: Particle coordinates with shape ``(n_particles, 3)``.
            Required whenever ``constraints`` is not ``None``.
            Defaults to ``None``.
        cell: Optional periodic cell forwarded to constraint velocity
            projection. Defaults to ``None``.
        constraints: Optional constraint object exposing ``pairs`` and
            ``apply_velocities``. Defaults to ``None``.
        remove_com: Whether to remove center-of-mass momentum before
            rescaling. Defaults to ``True``.

    Returns:
        Initialized velocities with shape ``(n_particles, 3)``.

    Raises:
        ValueError: If ``constraints`` is provided without ``positions``, if
            ``positions``, ``masses``, or ``constraints`` are invalid, if
            constrained degrees of freedom are non-positive, or if scalar unit
            or temperature parameters are invalid.
    """

    n_particles = _validate_positive_int("n_particles", n_particles)
    temperature = _validate_non_negative_finite("temperature", temperature)
    boltzmann_constant = _validate_positive_finite("boltzmann_constant", boltzmann_constant)
    kinetic_energy_scale = _validate_positive_finite("kinetic_energy_scale", kinetic_energy_scale)
    masses_np = _validate_masses_np(n_particles, masses)

    positions_mx = None
    if constraints is not None and positions is None:
        msg = "positions are required when constraints are provided"
        raise ValueError(msg)
    if positions is not None:
        positions_np = _as_numeric_float64_array("positions", positions)
        if positions_np.ndim != 2 or positions_np.shape != (n_particles, 3):
            msg = "positions must have shape (n_particles, 3)"
            raise ValueError(msg)
        if not np.all(np.isfinite(positions_np)):
            msg = "positions must be finite"
            raise ValueError(msg)
        positions_mx = as_mx_array(positions)

    n_constraints = 0
    if constraints is not None:
        if not hasattr(constraints, "pairs") or not callable(
            getattr(constraints, "apply_velocities", None)
        ):
            msg = "constraints must expose pairs and a callable apply_velocities"
            raise ValueError(msg)
        pairs_np = np.asarray(constraints.pairs)
        if pairs_np.ndim != 2 or pairs_np.shape[1] != 2:
            msg = "constraints.pairs must have shape (n_constraints, 2)"
            raise ValueError(msg)
        if pairs_np.size > 0:
            if pairs_np.dtype == np.bool_ or not np.issubdtype(pairs_np.dtype, np.integer):
                msg = "constraints.pairs must contain integer atom indices"
                raise ValueError(msg)
            if int(np.min(pairs_np)) < 0 or int(np.max(pairs_np)) >= n_particles:
                msg = "constraint pair indices must be in [0, n_particles)"
                raise ValueError(msg)
        n_constraints = int(pairs_np.shape[0])

    raw_dof = 3 * n_particles - n_constraints - (3 if remove_com and n_particles > 1 else 0)
    if raw_dof <= 0:
        msg = "constrained degrees of freedom must be positive"
        raise ValueError(msg)

    velocities = random_velocities(
        n_particles,
        temperature=temperature,
        masses=masses_np,
        seed=seed,
        boltzmann_constant=boltzmann_constant,
        kinetic_energy_scale=kinetic_energy_scale,
    )
    if temperature == 0.0:
        return velocities

    masses_mx = as_mx_array(masses_np)
    if remove_com and n_particles > 1:
        velocities = _remove_center_of_mass_velocity(velocities, masses_mx)
    if constraints is not None:
        # Two projection passes remove FP32 ill-conditioning residual on heavy-light
        # clusters (such as rigid O-H water triplets) down to FP32 storage precision.
        for _ in range(2):
            velocities = constraints.apply_velocities(
                positions_mx,
                velocities,
                masses_mx,
                cell=cell,
            )
        if remove_com and n_particles > 1:
            velocities = _remove_center_of_mass_velocity(velocities, masses_mx)

    dof = _temperature_degrees_of_freedom(
        velocities,
        constraints,
        remove_com=remove_com,
    )
    return rescale_temperature(
        velocities,
        masses_mx,
        temperature=temperature,
        boltzmann_constant=boltzmann_constant,
        kinetic_energy_scale=kinetic_energy_scale,
        dof=dof,
    )


__all__ = [
    "SpeedDistributionResult",
    "fcc_lattice",
    "maxwell_boltzmann_speed_distribution",
    "random_velocities",
    "remove_center_of_mass_velocity",
    "rescale_temperature",
    "simple_cubic_lattice",
    "thermal_velocities",
]
