"""Intersystem crossing rates for explicitly matched singlet and triplet states."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from .photophysics import _require_nonneg_float, _require_real_float, marcus_jortner_isc_rate

__all__ = [
    "ISCChannelCoupling",
    "ISCChannelRate",
    "ISCChannelRates",
    "compute_isc_channel_rates",
]


@dataclass(frozen=True)
class ISCChannelCoupling:
    """Spin-orbit coupling for one directed channel between matched states.

    Attributes:
        initial_state: Exact identifier of the initial electronic state.
        final_state: Exact identifier of the final electronic state.
        spin_summed_soc_cm_inv: Norm over the three triplet spin sublevels
            in inverse centimeters, as in ``SOCResult.rms_cm_inv``.
    """

    initial_state: str
    final_state: str
    spin_summed_soc_cm_inv: float


@dataclass(frozen=True)
class ISCChannelRate:
    """Rate to one final state from the initial state of an ISC calculation.

    Attributes:
        final_state: Exact identifier of the final electronic state.
        delta_e_ev: Signed adiabatic gap ``E_final - E_initial`` in eV.
        spin_summed_soc_cm_inv: Input coupling norm in inverse centimeters.
        rate_s_inv: Channel rate in inverse seconds.
    """

    final_state: str
    delta_e_ev: float
    spin_summed_soc_cm_inv: float
    rate_s_inv: float


@dataclass(frozen=True)
class ISCChannelRates:
    """Intersystem crossing rates from one initial electronic state.

    Attributes:
        initial_state: Exact identifier of the initial electronic state.
        initial_spin: Spin multiplicity of the initial state.
        channels: Channel results sorted by final-state identifier.
        total_rate_s_inv: Sum of the listed channel rates in inverse seconds.
    """

    initial_state: str
    initial_spin: Literal["singlet", "triplet"]
    channels: tuple[ISCChannelRate, ...]
    total_rate_s_inv: float


def _require_state_id(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        msg = f"{name} must be a nonblank state identifier, got {value!r}"
        raise ValueError(msg)


def compute_isc_channel_rates(
    initial_state: str,
    state_energies_ev: Mapping[str, float],
    couplings: Iterable[ISCChannelCoupling],
    reorganization_energy_ev: float,
    *,
    initial_spin: Literal["singlet", "triplet"],
    temperature_k: float = 298.15,
    high_freq_mode_ev: float = 0.17,
    huang_rhys: float = 0.0,
    max_quanta: int = 30,
) -> ISCChannelRates:
    """Sum Marcus-Jortner ISC rates to distinct, identified final states.

    The caller matches the electronic states across calculations and supplies
    adiabatic energies on a common reference. Each final state has the opposite
    spin multiplicity from the initial state. The rate model assumes independent
    channels and uses one bath parameter set for all channels. Starting from a
    singlet, it sums over the three final triplet sublevels. Starting from a
    triplet, it assumes equally populated initial sublevels and divides the
    coupling norm by ``sqrt(3)`` internally. State matching and experimental
    validation are separate steps.

    Args:
        initial_state: Exact initial-state identifier, including case.
        state_energies_ev: Adiabatic energies in eV keyed by nonblank state
            identifiers. Include the initial state and exactly the selected
            final states.
        couplings: One spin-summed coupling from the initial state to each
            selected final state. Use the same endpoint identifiers as for the
            energies.
        reorganization_energy_ev: Positive classical bath reorganization
            energy in eV.
        initial_spin: ``"singlet"`` or ``"triplet"``.
        temperature_k: Positive bath temperature in kelvin.
        high_freq_mode_ev: Positive effective quantum-mode energy in eV.
        huang_rhys: Nonnegative dimensionless Huang-Rhys factor.
        max_quanta: Nonnegative maximum quantum number in the vibrational sum.

    Returns:
        Individual channel rates and their sum from the specified initial state.

    Raises:
        ValueError: If channels are empty, duplicated or mismatched, an input
            is invalid, or the total rate overflows.
    """
    _require_state_id(initial_state, "initial_state")
    if not isinstance(initial_spin, str) or initial_spin not in ("singlet", "triplet"):
        msg = f"initial_spin must be 'singlet' or 'triplet', got {initial_spin!r}"
        raise ValueError(msg)
    if not isinstance(state_energies_ev, Mapping):
        msg = "state_energies_ev must map state identifiers to energies"
        raise ValueError(msg)
    for state_id in state_energies_ev:
        _require_state_id(state_id, "energy key")
    if initial_state not in state_energies_ev:
        msg = f"Missing energy for initial state {initial_state!r}"
        raise ValueError(msg)

    soc_by_final: dict[str, float] = {}
    for coupling in couplings:
        if not isinstance(coupling, ISCChannelCoupling):
            msg = "couplings must contain ISCChannelCoupling records"
            raise ValueError(msg)
        _require_state_id(coupling.initial_state, "coupling initial_state")
        final_state = coupling.final_state
        _require_state_id(final_state, "coupling final_state")
        if coupling.initial_state != initial_state:
            msg = (
                f"Coupling from {coupling.initial_state!r} to {final_state!r} "
                f"has a different initial state from {initial_state!r}"
            )
            raise ValueError(msg)
        if final_state == initial_state:
            msg = f"Final state {final_state!r} equals the initial state"
            raise ValueError(msg)
        if final_state in soc_by_final:
            msg = f"Duplicate coupling for final state {final_state!r}"
            raise ValueError(msg)
        soc_by_final[final_state] = _require_nonneg_float(
            coupling.spin_summed_soc_cm_inv, f"spin_summed_soc_cm_inv for {final_state!r}"
        )
    if not soc_by_final:
        msg = "At least one coupling is required"
        raise ValueError(msg)

    energy_finals = state_energies_ev.keys() - {initial_state}
    missing = soc_by_final.keys() - energy_finals
    unmatched = energy_finals - soc_by_final.keys()
    if missing or unmatched:
        msg = (
            f"Final-state labels must match: missing energies for {sorted(missing)!r}, "
            f"unmatched energies for {sorted(unmatched)!r}"
        )
        raise ValueError(msg)

    initial_energy_ev = _require_real_float(
        state_energies_ev[initial_state], f"energy for {initial_state!r}"
    )
    spin_divisor = math.sqrt(3.0) if initial_spin == "triplet" else 1.0
    channels = []
    for final_state, spin_summed_soc_cm_inv in sorted(soc_by_final.items()):
        final_energy_ev = _require_real_float(
            state_energies_ev[final_state], f"energy for {final_state!r}"
        )
        delta_e_ev = final_energy_ev - initial_energy_ev
        rate_s_inv = marcus_jortner_isc_rate(
            delta_e_ev,
            spin_summed_soc_cm_inv / spin_divisor,
            reorganization_energy_ev,
            temperature_k=temperature_k,
            high_freq_mode_ev=high_freq_mode_ev,
            huang_rhys=huang_rhys,
            max_quanta=max_quanta,
        )
        channels.append(ISCChannelRate(final_state, delta_e_ev, spin_summed_soc_cm_inv, rate_s_inv))

    try:
        total_rate_s_inv = math.fsum(channel.rate_s_inv for channel in channels)
    except OverflowError as exc:
        msg = "Total ISC rate overflowed"
        raise ValueError(msg) from exc
    return ISCChannelRates(initial_state, initial_spin, tuple(channels), total_rate_s_inv)
