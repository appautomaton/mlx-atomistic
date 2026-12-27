"""Thermal energies of independent harmonic oscillators from their wavenumbers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K

__all__ = ["HarmonicThermal", "compute_harmonic_thermal"]

# h c N_A for 1/cm in kJ/mol, from the exact SI values.
_KJ_MOL_PER_CM1 = 6.62607015e-34 * 299792458.0 * 6.02214076e23 * 100.0 / 1000.0
# exp(-800) is exactly zero in float64, so a larger ratio of quantum to kT changes nothing.
_FROZEN = 800.0
_BLOCK = 8192


@dataclass(frozen=True)
class HarmonicThermal:
    """Vibrational quantities at one temperature, summed over the supplied modes.

    Attributes:
        temperature_k: Absolute temperature in K.
        zero_point_energy_kj_mol: Energy of the vibrational ground state.
        internal_energy_kj_mol: Vibrational energy U with the zero-point energy.
        helmholtz_energy_kj_mol: Free energy F = U - T S with the zero-point energy.
        entropy_kj_mol_k: Vibrational entropy S in kJ/(mol K).
        heat_capacity_kj_mol_k: Heat capacity at constant volume in kJ/(mol K). The
            wavenumbers do not change with temperature.
    """

    temperature_k: float
    zero_point_energy_kj_mol: float
    internal_energy_kj_mol: float
    helmholtz_energy_kj_mol: float
    entropy_kj_mol_k: float
    heat_capacity_kj_mol_k: float


def _require_real_vector(raw: np.ndarray, name: str) -> None:
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"{name} must be one-dimensional with at least one value")
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numbers")


def _open_vector(values: object, name: str) -> np.ndarray | Sequence[float]:
    """Return an array without a copy, or another sequence unread."""

    if hasattr(values, "dtype"):
        raw = np.asarray(values)
        _require_real_vector(raw, name)
        return raw
    if not isinstance(values, Sequence) or len(values) == 0:
        raise ValueError(f"{name} must be one-dimensional with at least one value")
    return values


def _positive_block(values: np.ndarray | Sequence[float], start: int, name: str) -> np.ndarray:
    stop = min(start + _BLOCK, len(values))
    if isinstance(values, np.ndarray):
        raw = values[start:stop]
    else:
        items = [values[index] for index in range(start, stop)]
        # NumPy turns a truth value among numbers into 0 or 1.
        if any(isinstance(item, (bool, np.bool_)) for item in items):
            raise TypeError(f"{name} must contain real numbers")
        raw = np.asarray(items)
        _require_real_vector(raw, name)
    block = np.asarray(raw, dtype=np.float64)
    accepted = (block > 0.0) & np.isfinite(block)
    if not np.all(accepted):
        index = int(np.argmin(accepted))
        raise ValueError(
            f"{name} must be positive and finite, but value {start + index} is {block[index]:g}"
        )
    return block


def compute_harmonic_thermal(
    wavenumbers_cm1: Sequence[float] | np.ndarray,
    temperature_k: float,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
) -> HarmonicThermal:
    """Calculate the thermal quantities of harmonic modes at one temperature.

    Every mode is an independent quantum oscillator. At 0 K the energies are the
    zero-point energy, and the entropy and the heat capacity vanish.

    The result is the vibrational part only. The free energy of a gas also needs
    translation, rotation, symmetry and electronic states. For a molecule, pass all
    internal wavenumbers of a minimum, such as ``HarmonicModes.wavenumbers_cm1``. A
    negative value there marks an imaginary wavenumber, and a saddle point has no
    harmonic free energy. Such a value is refused, and no mode is dropped, raised to
    a floor or replaced by its magnitude.

    Very soft modes dominate the entropy, which grows without bound as a wavenumber
    approaches zero. At 298.15 K a mode at 20 instead of 50 1/cm lowers F by 2.28
    kJ/mol. Such modes are often hindered rotations, for which a harmonic oscillator
    is a poor model.

    For a crystal, the sum stands for an integral over the Brillouin zone. It needs
    wavenumbers at enough wave vectors, with their weights. The three acoustic modes
    at the zone center have the wavenumber zero and no finite free energy. The modes
    at that point alone are not a free energy of the crystal.

    Args:
        wavenumbers_cm1: Positive wavenumbers in 1/cm, shape ``(n_modes,)``.
        temperature_k: Absolute temperature in K, zero or positive.
        weights: Positive factor for the contribution of each mode, for example its
            multiplicity, with the same shape. They are used as given and are not
            normalized. ``None`` counts every mode once.

    Returns:
        Energies in kJ/mol, and the entropy and heat capacity in kJ/(mol K).

    Raises:
        TypeError: If a value is not a real number.
        ValueError: If a wavenumber or weight is not positive and finite, the
            temperature is negative or not finite, the shapes differ, or a result
            exceeds the range of float64.
    """

    if isinstance(temperature_k, (bool, np.bool_)) or not isinstance(
        temperature_k, (int, float, np.integer, np.floating)
    ):
        raise TypeError("temperature_k must be a real number")
    temperature = float(temperature_k)
    if not (math.isfinite(temperature) and temperature >= 0.0):
        raise ValueError(f"temperature_k must be finite and not negative, got {temperature:g}")
    modes = _open_vector(wavenumbers_cm1, "wavenumbers_cm1")
    factors = None if weights is None else _open_vector(weights, "weights")
    if factors is not None and len(factors) != len(modes):
        raise ValueError(
            f"weights must have the shape of wavenumbers_cm1, got {len(factors)} values "
            f"for {len(modes)} modes"
        )

    thermal = BOLTZMANN_CONSTANT_KJ_MOL_K * temperature
    ground = excited = log_ground = capacity = 0.0
    with np.errstate(all="ignore"):
        for start in range(0, len(modes), _BLOCK):
            quanta = _KJ_MOL_PER_CM1 * _positive_block(modes, start, "wavenumbers_cm1")
            factor = 1.0 if factors is None else _positive_block(factors, start, "weights")
            ratio = np.minimum(quanta / thermal, _FROZEN)
            # The gap 1 - exp(-ratio) is the population of the ground state. The gap and its
            # logarithm keep their digits for very soft and for very stiff modes.
            decay = np.exp(-ratio)
            gap = -np.expm1(-ratio)
            ground += 0.5 * float(np.sum(factor * quanta))
            excited += float(np.sum(factor * ratio * decay / gap))
            log_ground += float(
                np.sum(factor * np.where(ratio < 0.7, np.log(gap), np.log1p(-decay)))
            )
            capacity += float(np.sum(factor * (ratio * np.exp(-0.5 * ratio) / gap) ** 2))
    result = HarmonicThermal(
        temperature_k=temperature,
        zero_point_energy_kj_mol=ground,
        internal_energy_kj_mol=ground + thermal * excited,
        helmholtz_energy_kj_mol=ground + thermal * log_ground,
        entropy_kj_mol_k=BOLTZMANN_CONSTANT_KJ_MOL_K * (excited - log_ground),
        heat_capacity_kj_mol_k=BOLTZMANN_CONSTANT_KJ_MOL_K * capacity,
    )
    if not all(
        math.isfinite(value)
        for value in (
            result.internal_energy_kj_mol,
            result.helmholtz_energy_kj_mol,
            result.entropy_kj_mol_k,
            result.heat_capacity_kj_mol_k,
        )
    ):
        raise ValueError("the thermal quantities exceed the range of float64")
    return result
