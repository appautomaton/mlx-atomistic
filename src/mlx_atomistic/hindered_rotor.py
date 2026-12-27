"""Thermal energies of one periodic torsion from its potential and moment of inertia."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import astuple, dataclass, fields, replace

import numpy as np
from scipy.linalg import eig_banded

from mlx_atomistic import _admission
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K

__all__ = ["HinderedRotorThermal", "compute_hindered_rotor_thermal"]

# hbar**2 N_A / 2 for a moment of inertia in Da Angstrom**2, in kJ/mol. One mole of daltons has
# a mass of 1 g, as elsewhere in this package.
_KJ_MOL_DA_ANGSTROM2 = 0.5 * (6.62607015e-34 / (2.0 * math.pi) * 6.02214076e23) ** 2 * 1e20
# Largest accepted change of an energy in kJ/mol, and of the entropy and the heat capacity in
# kJ/(mol K), when the cutoff grows from three quarters of its value to all of it.
_ENERGY_LIMIT = 1e-6
_ENTROPY_LIMIT = 1e-8
# Largest accepted bound on the thermal sums over the levels above the cutoff.
_TAIL_LIMIT = 1e-10
# exp(-800) is exactly zero in float64, so a larger ratio of energy to kT changes nothing.
_FROZEN = 800.0


@dataclass(frozen=True)
class HinderedRotorThermal:
    """Levels and thermal quantities of one torsion at one temperature.

    Attributes:
        temperature_k: Absolute temperature in K.
        ground_energy_kj_mol: Lowest level, on the energy scale of the supplied
            potential. Subtract the minimum of the potential to get the zero-point
            energy.
        first_excitation_kj_mol: Second lowest level minus the lowest one. For two
            equal wells it is their tunneling splitting. A splitting below about
            1e-15 of the highest level in the basis is only rounding.
        internal_energy_kj_mol: Energy U on the scale of the supplied potential.
        helmholtz_energy_kj_mol: Free energy F = U - T S on the same scale.
        entropy_kj_mol_k: Entropy S in kJ/(mol K).
        heat_capacity_kj_mol_k: Heat capacity at constant volume in kJ/(mol K).
    """

    temperature_k: float
    ground_energy_kj_mol: float
    first_excitation_kj_mol: float
    internal_energy_kj_mol: float
    helmholtz_energy_kj_mol: float
    entropy_kj_mol_k: float
    heat_capacity_kj_mol_k: float


def _real_number(value: object, name: str, *, positive: bool | None) -> float:
    """Return a finite float that is positive, nonnegative (``False``) or any (``None``)."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if positive is not None and (number < 0.0 or (positive and number == 0.0)):
        raise ValueError(f"{name} must {'be positive' if positive else 'not be negative'}")
    return number


def _count_harmonics(values: object, name: str) -> int:
    if not isinstance(values, (Sequence, np.ndarray)) or getattr(values, "ndim", 1) != 1:
        raise ValueError(f"{name} must be a one-dimensional sequence")
    return len(values)


def _coefficients(values: Sequence[float] | np.ndarray, count: int, name: str) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(count)
    return np.array(
        [
            _real_number(value, f"{name}[{index}]", positive=None)
            for index, value in enumerate(values)
        ]
    )


def _levels(rotational: float, harmonics: np.ndarray, cutoff: int) -> np.ndarray:
    """Return all levels in the angular momenta from ``-cutoff`` to ``cutoff``, in order."""

    momenta = np.arange(-cutoff, cutoff + 1, dtype=np.float64)
    band = np.empty((len(harmonics) + 1, len(momenta)), dtype=harmonics.dtype, order="F")
    band[0] = rotational * momenta * momenta
    band[1:] = harmonics[:, None]
    if not np.all(np.isfinite(band)):
        raise ValueError("the kinetic energy at max_angular_momentum exceeds the range of float64")
    return eig_banded(
        band, lower=True, eigvals_only=True, overwrite_a_band=True, check_finite=False
    )


def _thermal(levels: np.ndarray, temperature: float) -> HinderedRotorThermal:
    """Sum over the levels, counted from the lowest one so that its value cannot hide a gap."""

    ground, gap = float(levels[0]), float(levels[1] - levels[0])
    thermal = BOLTZMANN_CONSTANT_KJ_MOL_K * temperature
    if thermal == 0.0:
        # The lowest level of a periodic motion in one dimension is never degenerate.
        return HinderedRotorThermal(temperature, ground, gap, ground, ground, 0.0, 0.0)
    with np.errstate(over="ignore"):
        ratios = np.minimum((levels - ground) / thermal, _FROZEN)
    weights = np.exp(-ratios)
    log_partition = math.log1p(float(np.sum(weights[1:])))
    weights /= np.sum(weights)
    mean = float(weights @ ratios)
    ratios -= mean
    return HinderedRotorThermal(
        temperature_k=temperature,
        ground_energy_kj_mol=ground,
        first_excitation_kj_mol=gap,
        internal_energy_kj_mol=ground + thermal * mean,
        helmholtz_energy_kj_mol=ground - thermal * log_partition,
        entropy_kj_mol_k=BOLTZMANN_CONSTANT_KJ_MOL_K * (mean + log_partition),
        heat_capacity_kj_mol_k=BOLTZMANN_CONSTANT_KJ_MOL_K * float(weights @ (ratios * ratios)),
    )


def _tail_bound(
    rotational: float, depth: float, ground: float, cutoff: int, thermal: float
) -> float:
    """Bound the sums of 1, x and x**2 times exp(-x) over all levels above the cutoff.

    ``x`` is a level above the ground state over kT. The potential is nowhere below ``-depth``, so
    the levels ``2 m - 1`` and ``2 m`` are at least ``rotational * m**2 - depth``. Each of the three
    factors is at most ``16 exp(x / 2 - 2)``, which leaves a geometric series over ``m``.
    """

    first = (rotational * (cutoff + 1) ** 2 - depth - ground) / thermal
    ratio = -math.expm1(-rotational * (2 * cutoff + 3) / (2.0 * thermal))
    if first <= 0.0 or ratio <= 0.0:
        return math.inf
    return 32.0 * math.exp(-2.0 - 0.5 * first) / ratio


def compute_hindered_rotor_thermal(
    inertia_da_angstrom2: float,
    temperature_k: float,
    *,
    max_angular_momentum: int,
    cosine_kj_mol: Sequence[float] | np.ndarray = (),
    sine_kj_mol: Sequence[float] | np.ndarray = (),
    offset_kj_mol: float = 0.0,
) -> HinderedRotorThermal:
    """Calculate the levels and thermal quantities of one torsion over a full turn.

    The Hamiltonian is ``-B d**2/dphi**2 + V(phi)`` with ``B = hbar**2 / (2 I)`` and

    ``V(phi) = offset + sum(cosine[n - 1] * cos(n phi) + sine[n - 1] * sin(n phi))``

    for ``n = 1, 2, ...`` and ``phi`` in radians over the full turn. For example,
    ``V = 10 + 8 cos(phi) - 3 cos(2 phi) + 1.5 sin(2 phi)`` in kJ/mol is::

        compute_hindered_rotor_thermal(
            0.9,
            298.15,
            max_angular_momentum=40,
            offset_kj_mol=10.0,
            cosine_kj_mol=[8.0, -3.0],
            sine_kj_mol=[0.0, 1.5],
        )

    Without coefficients the rotor is free. The offset shifts the lowest level, U
    and F. The gap, S and the heat capacity stay the same. All energies are on the
    scale of the supplied potential, whose zero does not have to be its minimum.

    **What is counted.** The levels cover all wells of the potential, so do not add
    a factor for equivalent wells. If the torsion replaces a harmonic mode, leave
    the wavenumber of that mode out of `compute_harmonic_thermal`. Otherwise it
    counts twice. Which mode that is, the fit of the potential, the moment of
    inertia, which is constant here, symmetry numbers and nuclear spin weights are
    choices of the caller. They can matter more than the cutoff.

    **Convergence.** The levels are calculated for angular momenta up to three
    quarters of the cutoff and up to the cutoff. The lowest level, the first gap, U
    and F may change by at most 1e-6 kJ/mol, and S and the heat capacity by at most
    1e-8 kJ/(mol K). This is a diagnostic and not a bound on the error. A strict
    bound on the thermal sums over all levels above the cutoff must be at most
    1e-10. If a check fails, raise ``max_angular_momentum``. It is never raised
    automatically, and the potential is never changed.

    Args:
        inertia_da_angstrom2: Positive effective moment of inertia in Da Angstrom**2.
        temperature_k: Absolute temperature in K, zero or positive.
        max_angular_momentum: Largest angular momentum of the basis, at least 2. Three
            quarters of it, rounded down, must reach the highest harmonic of the
            potential.
        cosine_kj_mol: Cosine coefficients in kJ/mol, starting at ``n = 1``.
        sine_kj_mol: Sine coefficients in kJ/mol, starting at ``n = 1``. If both kinds
            are given, they need the same length.
        offset_kj_mol: Constant part of the potential in kJ/mol.

    Returns:
        The lowest level, the first gap, U, F, S and the heat capacity.

    Raises:
        TypeError: If a value is not a real number or the cutoff is not an integer.
        ValueError: If a value is out of range or not finite, the cutoff does not hold
            the potential, a convergence check fails, or the temperature is too low
            for the rounding of the levels.
        MemoryError: If shared compute admission refuses the workspace.
    """

    inertia = _real_number(inertia_da_angstrom2, "inertia_da_angstrom2", positive=True)
    temperature = _real_number(temperature_k, "temperature_k", positive=False)
    offset = _real_number(offset_kj_mol, "offset_kj_mol", positive=None)
    if isinstance(max_angular_momentum, (bool, np.bool_)) or not isinstance(
        max_angular_momentum, (int, np.integer)
    ):
        raise TypeError("max_angular_momentum must be an integer")
    cutoff = int(max_angular_momentum)
    if cutoff < 2:
        raise ValueError("max_angular_momentum must be at least 2")
    smaller = 3 * cutoff // 4
    n_cosine = _count_harmonics(cosine_kj_mol, "cosine_kj_mol")
    n_sine = _count_harmonics(sine_kj_mol, "sine_kj_mol")
    if n_cosine and n_sine and n_cosine != n_sine:
        raise ValueError("cosine_kj_mol and sine_kj_mol must have the same length")
    count = max(n_cosine, n_sine)
    if count > smaller:
        raise ValueError(
            f"the potential has harmonics up to {count}, but three quarters of "
            f"max_angular_momentum are {smaller}. Raise max_angular_momentum"
        )
    # The larger band, a possible copy of it, the levels and the work of the solver.
    _admission.admit(additional_bytes=32 * (count + 2) * (2 * cutoff + 1) + 65_536)

    cosine = _coefficients(cosine_kj_mol, count, "cosine_kj_mol")
    sine = _coefficients(sine_kj_mol, count, "sine_kj_mol")
    with np.errstate(over="ignore"):
        depth = float(np.sum(np.hypot(cosine, sine)))
    rotational = _KJ_MOL_DA_ANGSTROM2 / inertia
    if not (math.isfinite(depth) and math.isfinite(rotational) and rotational > 0.0):
        raise ValueError("the moment of inertia or the potential exceeds the range of float64")
    # Matrix elements between the angular momenta m + n and m.
    harmonics = 0.5 * cosine if not np.any(sine) else 0.5 * (cosine - 1j * sine)

    coarse = _thermal(_levels(rotational, harmonics, smaller), temperature)
    fine = _thermal(_levels(rotational, harmonics, cutoff), temperature)
    thermal = BOLTZMANN_CONSTANT_KJ_MOL_K * temperature
    if temperature > 0.0:
        largest = rotational * cutoff**2 + depth
        rounding = 8.0 * np.finfo(np.float64).eps * largest
        # Rounding changes the occupations unless it is far below kT or all levels are frozen.
        frozen = fine.first_excitation_kj_mol - rounding >= _FROZEN * thermal
        if rounding > 1e-6 * thermal and not frozen:
            raise ValueError(
                f"float64 does not resolve levels up to {largest:.3g} kJ/mol well enough for "
                f"{temperature:g} K. Use 0 K or a smaller max_angular_momentum"
            )
    for field in fields(HinderedRotorThermal)[1:]:
        change = abs(getattr(fine, field.name) - getattr(coarse, field.name))
        limit = _ENTROPY_LIMIT if field.name.endswith("_k") else _ENERGY_LIMIT
        if not change <= limit:
            raise ValueError(
                f"{field.name} changes by {change:.3g} between the cutoffs {smaller} and {cutoff}, "
                f"more than {limit:g}. Raise max_angular_momentum"
            )
    if thermal > 0.0:
        # The smaller basis has the higher and thus the safe estimate of the lowest level.
        tail = _tail_bound(rotational, depth, coarse.ground_energy_kj_mol, cutoff, thermal)
        if not tail <= _TAIL_LIMIT:
            raise ValueError(
                f"levels above the cutoff {cutoff} may add {tail:.3g} to the thermal sums at "
                f"{temperature:g} K, more than {_TAIL_LIMIT:g}. Raise max_angular_momentum"
            )
    result = replace(
        fine,
        ground_energy_kj_mol=fine.ground_energy_kj_mol + offset,
        internal_energy_kj_mol=fine.internal_energy_kj_mol + offset,
        helmholtz_energy_kj_mol=fine.helmholtz_energy_kj_mol + offset,
    )
    if not all(math.isfinite(value) for value in astuple(result)):
        raise ValueError("the thermal quantities exceed the range of float64")
    return result
