"""Initial configurations, thermal velocities, and speed diagnostics for MD."""

from __future__ import annotations

from math import ceil

import mlx.core as mx
import numpy as np

from mlx_atomistic._md_thermodynamics import (
    SpeedDistributionResult,
    _remove_center_of_mass_velocity,
    _temperature_degrees_of_freedom,
    instantaneous_temperature,
    maxwell_boltzmann_speed_distribution,
)
from mlx_atomistic.core import Cell, as_mx_array


def _validate_positive_finite(name: str, value: float) -> float:
    if not np.isfinite(value) or value <= 0.0:
        msg = f"{name} must be finite and positive"
        raise ValueError(msg)
    return float(value)


def _validate_non_negative_finite(name: str, value: float) -> float:
    if not np.isfinite(value) or value < 0.0:
        msg = f"{name} must be finite and non-negative"
        raise ValueError(msg)
    return float(value)


def _validate_masses_np(n_particles: int, masses) -> np.ndarray:
    if masses is None:
        return np.ones((n_particles,), dtype=np.float64)
    masses_np = np.asarray(masses, dtype=np.float64)
    if masses_np.shape != (n_particles,):
        msg = "masses must have shape (n_particles,)"
        raise ValueError(msg)
    if not np.all(np.isfinite(masses_np)) or np.any(masses_np <= 0.0):
        msg = "masses must be finite and positive"
        raise ValueError(msg)
    return masses_np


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

    if n_particles <= 0:
        msg = "n_particles must be positive"
        raise ValueError(msg)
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
            or ``temperature`` are invalid, or if the current instantaneous
            temperature is zero.
    """

    temperature = _validate_non_negative_finite("temperature", temperature)
    boltzmann_constant = _validate_positive_finite("boltzmann_constant", boltzmann_constant)
    kinetic_energy_scale = _validate_positive_finite("kinetic_energy_scale", kinetic_energy_scale)

    velocities = as_mx_array(velocities)
    if velocities.ndim != 2 or velocities.shape[0] == 0 or velocities.shape[1] != 3:
        msg = "velocities must have shape (n_particles, 3)"
        raise ValueError(msg)
    masses_np = _validate_masses_np(velocities.shape[0], masses)
    masses_mx = as_mx_array(masses_np)

    if dof is not None:
        if not isinstance(dof, (int, np.integer)) or isinstance(dof, bool) or int(dof) <= 0:
            msg = "dof must be a positive integer"
            raise ValueError(msg)
        dof = int(dof)

    current = float(
        np.array(
            instantaneous_temperature(
                velocities,
                masses_mx,
                dof=dof,
                kinetic_energy_scale=kinetic_energy_scale,
                boltzmann_constant=boltzmann_constant,
            )
        )
    )
    if current <= 0.0:
        msg = "cannot rescale velocities with zero instantaneous temperature"
        raise ValueError(msg)
    return velocities * (temperature / current) ** 0.5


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
            ``positions`` or ``masses`` have invalid shapes, or if scalar unit
            or temperature parameters are invalid.
    """

    if n_particles <= 0:
        msg = "n_particles must be positive"
        raise ValueError(msg)
    temperature = _validate_non_negative_finite("temperature", temperature)
    boltzmann_constant = _validate_positive_finite("boltzmann_constant", boltzmann_constant)
    kinetic_energy_scale = _validate_positive_finite("kinetic_energy_scale", kinetic_energy_scale)
    masses_np = _validate_masses_np(n_particles, masses)

    positions_mx = None
    if constraints is not None:
        if positions is None:
            msg = "positions are required when constraints are provided"
            raise ValueError(msg)
        positions_mx = as_mx_array(positions)
        if positions_mx.ndim != 2 or positions_mx.shape != (n_particles, 3):
            msg = "positions must have shape (n_particles, 3)"
            raise ValueError(msg)
    elif positions is not None:
        positions_mx = as_mx_array(positions)
        if positions_mx.ndim != 2 or positions_mx.shape != (n_particles, 3):
            msg = "positions must have shape (n_particles, 3)"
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
