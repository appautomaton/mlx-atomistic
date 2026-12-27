"""Translation of the molecules of an ideal gas at a given pressure."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from numbers import Real

from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K

__all__ = ["IdealGasTranslation", "compute_ideal_gas_translation"]

_AVOGADRO_PER_MOL = 6.02214076e23
_BOLTZMANN_J_PER_K = 1000.0 * BOLTZMANN_CONSTANT_KJ_MOL_K / _AVOGADRO_PER_MOL
# Logarithm of kB (2 pi m kB / h**2)**(3/2) in SI units for m = 1 Da. One mole of daltons has
# a mass of 1 g, as elsewhere in this package.
_LOG_UNIT = math.log(_BOLTZMANN_J_PER_K) + 1.5 * (
    math.log(2.0 * math.pi * 1e-3 / _AVOGADRO_PER_MOL * _BOLTZMANN_J_PER_K)
    - 2.0 * math.log(6.62607015e-34)
)


@dataclass(frozen=True)
class IdealGasTranslation:
    """Translation in an ideal gas at one temperature and pressure.

    Attributes:
        mass_da: Mass of one molecule in Da.
        temperature_k: Absolute temperature in K.
        pressure_pa: Pressure of this gas in Pa.
        log_partition_function: Natural logarithm of the partition function of one molecule
            in the volume ``kB T / p``, which is the volume of the gas per molecule.
        internal_energy_kj_mol: Translational energy U.
        enthalpy_kj_mol: Enthalpy H = U + R T.
        gibbs_energy_kj_mol: Gibbs energy G = H - T S.
        entropy_kj_mol_k: Translational entropy S in kJ/(mol K).
    """

    mass_da: float
    temperature_k: float
    pressure_pa: float
    log_partition_function: float
    internal_energy_kj_mol: float
    enthalpy_kj_mol: float
    gibbs_energy_kj_mol: float
    entropy_kj_mol_k: float


def _positive_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not 0.0 < number < math.inf:
        raise ValueError(f"{name} must be finite and positive, got {number:g}")
    return number


def compute_ideal_gas_translation(
    *,
    mass_da: float,
    temperature_k: float,
    pressure_pa: float,
) -> IdealGasTranslation:
    """Calculate the translational part of the thermal quantities of an ideal gas.

    A molecule of mass ``m`` has the thermal wavelength ``L = h / sqrt(2 pi m kB T)``, and the
    gas has the volume ``kB T / p`` per molecule. The logarithm of the partition function is
    ``ln q = ln(kB T / p) - 3 ln L``. It gives ``U = 3/2 R T``, ``H = 5/2 R T``,
    ``S = R (ln q + 5/2)`` and ``G = -R T ln q``. The heat capacity is ``3/2 R`` at constant
    volume and ``5/2 R`` at constant pressure.

    **Pressure.** It has no default, because the entropy and G depend on it. Use 100000 Pa for
    1 bar and 101325 Pa for 1 atm. An ideal gas with 1 mol/L has the pressure ``1000 R T`` with
    ``R`` in J/(mol K), which is 24.9 bar at 300 K::

        gas_constant = 8.31446261815324
        one_molar = compute_ideal_gas_translation(
            mass_da=18.015,
            temperature_k=300.0,
            pressure_pa=1000.0 * gas_constant * 300.0,
        )

    From pressure ``p1`` to ``p2``, G changes by ``R T ln(p2 / p1)`` per mole of gas. From 1 atm
    to 1 mol/L at 300 K that is +7.990 kJ/mol. In a reaction every gas counts with its
    stoichiometric number, so G of the reaction A + B -> AB changes by -7.990 kJ/mol. A
    result that already holds this change must not receive it again.

    **Other terms.** Rotation and vibration do not depend on the volume. Add their free energies
    F to this G, and their energies to H. Electronic energy and degeneracy are not included.
    This term describes a gas. It is neither a free energy of solvation nor that of releasing a
    restraint.

    **Classical limit.** The gas is ideal, and its molecules are far apart compared with ``L``.
    That needs ``ln q`` well above zero, which the function does not check. For a cold or dense
    gas the result is wrong, and the entropy can become negative.

    Args:
        mass_da: Mass of the whole molecule in Da, the sum over all its atoms. Choose isotopes
            or average atomic masses explicitly.
        temperature_k: Absolute temperature in K, larger than zero.
        pressure_pa: Pressure of this gas in Pa, larger than zero. In a mixture, this is its
            partial pressure.

    Returns:
        The logarithm of the partition function, and U, H, G and S per mole.

    Raises:
        TypeError: If an input is not a real number.
        ValueError: If an input is not finite and positive, or a result exceeds the range of
            float64.
    """

    mass = _positive_number(mass_da, "mass_da")
    temperature = _positive_number(temperature_k, "temperature_k")
    pressure = _positive_number(pressure_pa, "pressure_pa")
    log_partition = (
        _LOG_UNIT + 1.5 * math.log(mass) + 2.5 * math.log(temperature) - math.log(pressure)
    )
    thermal = BOLTZMANN_CONSTANT_KJ_MOL_K * temperature
    gibbs = 0.0 - thermal * log_partition
    # A thermal energy below the smallest normal number has lost digits.
    if thermal < sys.float_info.min or not math.isfinite(gibbs):
        raise ValueError("the thermal quantities exceed the range of float64")
    return IdealGasTranslation(
        mass_da=mass,
        temperature_k=temperature,
        pressure_pa=pressure,
        log_partition_function=log_partition,
        internal_energy_kj_mol=1.5 * thermal,
        enthalpy_kj_mol=2.5 * thermal,
        gibbs_energy_kj_mol=gibbs,
        entropy_kj_mol_k=BOLTZMANN_CONSTANT_KJ_MOL_K * (log_partition + 2.5),
    )
