"""Thermal energies of harmonic modes from their wavenumbers, and an entropy for soft modes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K

__all__ = [
    "HarmonicThermal",
    "QuasiRRHOEntropy",
    "compute_harmonic_thermal",
    "compute_quasi_rrho_entropy",
]

# h c N_A for 1/cm in kJ/mol, from the exact SI values.
_KJ_MOL_PER_CM1 = 6.62607015e-34 * 299792458.0 * 6.02214076e23 * 100.0 / 1000.0
# hbar**2 / 2 for a moment of inertia in kg m**2, in kJ/mol.
_KJ_MOL_KG_M2 = 0.5 * (6.62607015e-34 / (2.0 * math.pi)) ** 2 * 6.02214076e23 / 1000.0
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


@dataclass(frozen=True)
class QuasiRRHOEntropy:
    """Vibrational entropy with a free rotor in place of each soft mode.

    Attributes:
        temperature_k: Absolute temperature in K.
        crossover_cm1: Wavenumber in 1/cm at which both models count equally.
        limiting_inertia_kg_m2: Limit for the moment of inertia of the rotors in kg m**2.
        harmonic_entropy_kj_mol_k: Entropy of the harmonic modes in kJ/(mol K).
        interpolated_entropy_kj_mol_k: Entropy after the interpolation in kJ/(mol K).
        free_energy_correction_kj_mol: ``-T`` times the change from the harmonic to the
            interpolated entropy in kJ/mol. Add it to a free energy with harmonic modes.
    """

    temperature_k: float
    crossover_cm1: float
    limiting_inertia_kg_m2: float
    harmonic_entropy_kj_mol_k: float
    interpolated_entropy_kj_mol_k: float
    free_energy_correction_kj_mol: float


def _real_number(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    try:
        return float(value)
    except OverflowError:
        return math.inf


def _positive_number(value: object, name: str) -> float:
    number = _real_number(value, name)
    if not 0.0 < number < math.inf:
        raise ValueError(f"{name} must be finite and positive, got {number:g}")
    return number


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


def _single_value(item: object, name: str) -> object:
    """Return a real item of a sequence, but refuse a row before NumPy can expand it."""

    # NumPy turns a truth value among numbers into 0 or 1.
    if isinstance(item, (int, float, np.number)) and not isinstance(item, bool):
        return item
    if isinstance(item, np.ndarray) and item.ndim == 0 and item.dtype.kind in "iuf":
        return item
    single = isinstance(item, (str, bytes)) or getattr(item, "shape", None) == ()
    if hasattr(item, "__len__") and not single:
        raise ValueError(f"{name} must be one-dimensional with at least one value")
    raise TypeError(f"{name} must contain real numbers")


def _positive_block(values: np.ndarray | Sequence[float], start: int, name: str) -> np.ndarray:
    stop = min(start + _BLOCK, len(values))
    if isinstance(values, np.ndarray):
        raw = values[start:stop]
    else:
        raw = np.asarray([_single_value(values[index], name) for index in range(start, stop)])
        _require_real_vector(raw, name)
    block = np.asarray(raw, dtype=np.float64)
    accepted = (block > 0.0) & np.isfinite(block)
    if not np.all(accepted):
        index = int(np.argmin(accepted))
        raise ValueError(
            f"{name} must be positive and finite, but value {start + index} is {block[index]:g}"
        )
    return block


def _ground_state(ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exp(-ratio), the population of the ground state and its logarithm.

    The population is the gap 1 - exp(-ratio). It and its logarithm keep their digits for very
    soft and for very stiff modes.
    """

    decay = np.exp(-ratio)
    gap = -np.expm1(-ratio)
    return decay, gap, np.where(ratio < 0.7, np.log(gap), np.log1p(-decay))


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
    is a poor model. `compute_quasi_rrho_entropy` shows how much F changes with
    another model for them.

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

    temperature = _real_number(temperature_k, "temperature_k")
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
            decay, gap, log_gap = _ground_state(ratio)
            ground += 0.5 * float(np.sum(factor * quanta))
            excited += float(np.sum(factor * ratio * decay / gap))
            log_ground += float(np.sum(factor * log_gap))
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


def compute_quasi_rrho_entropy(
    wavenumbers_cm1: Sequence[float] | np.ndarray,
    temperature_k: float,
    *,
    crossover_cm1: float,
    limiting_inertia_kg_m2: float = 1e-44,
) -> QuasiRRHOEntropy:
    """Estimate how much the vibrational entropy depends on the model for soft modes.

    The entropy of a harmonic mode grows without bound as its wavenumber falls. This
    interpolation by Grimme (https://doi.org/10.1002/chem.201200497) replaces it step by step
    with the entropy of a free rotor, which has a limit. A mode ``v`` keeps the fraction
    ``w = 1 / (1 + (crossover / v)**4)`` of its harmonic entropy and gets ``1 - w`` of the
    rotor. The rotor has the frequency of the mode, and its moment of inertia ``m`` is reduced
    to ``m B / (m + B)`` with the limit ``B``.

    Compare the correction for the structures that a ranking depends on::

        for wavenumbers in (first_conformer, second_conformer):
            soft = compute_quasi_rrho_entropy(wavenumbers, 298.15, crossover_cm1=100.0)
            print(soft.free_energy_correction_kj_mol)

    If the two corrections differ by as much as the free energies, the ranking depends on the
    model. Report the crossover and the limiting inertia with the result, and try another
    crossover.

    **Only the entropy changes.** The zero-point energy, the energy and the enthalpy stay
    harmonic. The interpolated entropy is not the temperature derivative of the corrected free
    energy, so no heat capacity follows from it.

    **An empirical model.** The crossover and the exponent have no derivation, and the result
    is not necessarily closer to experiment. The function does not look at the motion of a
    mode or at the symmetry of the molecule. The rotor is classical. If ``R T`` is small
    compared with the quantum of a mode at the crossover, its entropy is negative and the model
    has no meaning. With the default inertia and a crossover of 100 1/cm that happens below
    17 K.

    **Explicit rotors.** If a separate calculation such as `compute_hindered_rotor_thermal`
    replaces a mode, leave out its wavenumber here and in `compute_harmonic_thermal`.
    Otherwise it counts twice.

    Args:
        wavenumbers_cm1: Positive wavenumbers in 1/cm, shape ``(n_modes,)``. They are used as
            given, without a scaling factor. An imaginary mode, stored as a negative value, is
            refused.
        temperature_k: Absolute temperature in K, larger than zero.
        crossover_cm1: Wavenumber in 1/cm at which both entropies count one half. The
            publication uses 100.
        limiting_inertia_kg_m2: Limit ``B`` for the moment of inertia in kg m**2. The default
            is the value of the publication.

    Returns:
        The harmonic and the interpolated entropy, the correction to the free energy and the
        settings.

    Raises:
        TypeError: If a value is not a real number.
        ValueError: If a value is not positive and finite, the wavenumbers are empty or not
            one-dimensional, or a result exceeds the range of float64.
    """

    temperature = _positive_number(temperature_k, "temperature_k")
    crossover = _positive_number(crossover_cm1, "crossover_cm1")
    inertia = _positive_number(limiting_inertia_kg_m2, "limiting_inertia_kg_m2")
    modes = _open_vector(wavenumbers_cm1, "wavenumbers_cm1")

    thermal = BOLTZMANN_CONSTANT_KJ_MOL_K * temperature
    excited = log_ground = change = 0.0
    with np.errstate(all="ignore"):
        slowest = np.float64(_KJ_MOL_KG_M2 / inertia) / thermal
        for start in range(0, len(modes), _BLOCK):
            block = _positive_block(modes, start, "wavenumbers_cm1")
            quanta = _KJ_MOL_PER_CM1 * block / thermal
            ratio = np.minimum(quanta, _FROZEN)
            decay, gap, log_gap = _ground_state(ratio)
            occupation = ratio * decay / gap
            excited += float(np.sum(occupation))
            log_ground += float(np.sum(log_gap))
            # 8 pi**3 m kB T / h**2 of the rotor is pi / quanta. The limit B adds its own
            # quantum hbar**2 / (2 B kB T) to the denominator.
            rotor = 0.5 * (1.0 + math.log(math.pi) - np.log(quanta + slowest))
            share = 1.0 / (1.0 + (block / crossover) ** 4)
            change += float(np.sum(share * (rotor - (occupation - log_gap))))
    result = QuasiRRHOEntropy(
        temperature_k=temperature,
        crossover_cm1=crossover,
        limiting_inertia_kg_m2=inertia,
        harmonic_entropy_kj_mol_k=BOLTZMANN_CONSTANT_KJ_MOL_K * (excited - log_ground),
        interpolated_entropy_kj_mol_k=BOLTZMANN_CONSTANT_KJ_MOL_K * (excited - log_ground + change),
        free_energy_correction_kj_mol=0.0 - thermal * change,
    )
    if not all(
        math.isfinite(value)
        for value in (
            result.harmonic_entropy_kj_mol_k,
            result.interpolated_entropy_kj_mol_k,
            result.free_energy_correction_kj_mol,
        )
    ):
        raise ValueError("the entropies exceed the range of float64")
    return result
