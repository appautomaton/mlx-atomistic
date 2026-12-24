"""Photophysical rate primitives, spectra, master equation kinetics, and optical modulation."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import scipy.linalg

# Exact CODATA 2018 / SI 2019 physical constants.
SPEED_OF_LIGHT_M_S: float = 2.99792458e8
PLANCK_J_S: float = 6.62607015e-34
HBAR_J_S: float = PLANCK_J_S / (2.0 * math.pi)
ELEMENTARY_CHARGE_C: float = 1.602176634e-19
BOLTZMANN_J_K: float = 1.380649e-23
AVOGADRO_MOL_INV: float = 6.02214076e23
ELECTRON_MASS_KG: float = 9.1093837015e-31
VACUUM_PERMITTIVITY_F_M: float = 8.8541878128e-12

EV_TO_CM_INV: float = ELEMENTARY_CHARGE_C / (PLANCK_J_S * SPEED_OF_LIGHT_M_S * 100.0)
EV_NM_PRODUCT: float = (PLANCK_J_S * SPEED_OF_LIGHT_M_S * 1e9) / ELEMENTARY_CHARGE_C
KB_EV_PER_K: float = BOLTZMANN_J_K / ELEMENTARY_CHARGE_C
HBAR_EV_S: float = HBAR_J_S / ELEMENTARY_CHARGE_C

# Exact integrated absorption cross section per unit oscillator strength in cm^2 * eV:
# int sigma(E) dE = 10^4 * (pi * e * hbar) / (2 * eps_0 * m_e * c) * f_eff.
SIGMA_EV_CM2_PREFACTOR: float = (
    1e4
    * math.pi
    * ELEMENTARY_CHARGE_C
    * HBAR_J_S
    / (2.0 * VACUUM_PERMITTIVITY_F_M * ELECTRON_MASS_KG * SPEED_OF_LIGHT_M_S)
)

# Exact Einstein A coefficient prefactor for vacuum k_r = pref * (delta_E_eV)^2 * f in s^-1:
# k_r = (e^2 / (2 * pi * eps_0 * m_e * c^3 * hbar^2)) * (delta_E_J)^2 * f.
_EINSTEIN_EV2_PREFACTOR: float = (
    (ELEMENTARY_CHARGE_C**4)
    / (
        2.0
        * math.pi
        * VACUUM_PERMITTIVITY_F_M
        * ELECTRON_MASS_KG
        * (SPEED_OF_LIGHT_M_S**3)
        * (HBAR_J_S**2)
    )
)

# Beer-Lambert conversion: epsilon [M^-1 cm^-1] = (10^-3 * N_A / ln(10)) * sigma [cm^2].
_SIGMA_CM2_TO_EPSILON_M_INV_CM_INV: float = 1e-3 * AVOGADRO_MOL_INV / math.log(10.0)

STATE_LABELS_4STATE: tuple[str, str, str, str] = ("S0", "S1", "T1", "Tn")

__all__ = [
    "KineticsResult",
    "OpticalModulationResult",
    "PhotophysicalRates",
    "SIGMA_EV_CM2_PREFACTOR",
    "STATE_LABELS_4STATE",
    "SpectrumResult",
    "broadened_spectrum",
    "build_rate_matrix",
    "compute_optical_modulation_curve",
    "einstein_radiative_rate",
    "marcus_jortner_isc_rate",
    "solve_master_equation",
]

_COLSUM_TOL: float = 1e-9
_OFFDIAG_TOL: float = 1e-12
_POPSUM_TOL: float = 1e-9
_EIG_COND_LIMIT: float = 1e7
_EIG_RESIDUAL_LIMIT: float = 1e-10
_DECAY_CUTOFF: float = 50.0


def _local_field_scales(
    refractive_index: float,
    local_field: str,
) -> tuple[float, float]:
    """Return ``(abs_scale, em_scale)`` multiplying vacuum absorption and Einstein A.

    Satisfies ``em_scale / abs_scale == refractive_index**2`` identically across
    all three local-field conventions so the medium Einstein A/B relation holds
    to machine precision.
    """

    if not isinstance(local_field, str) or local_field not in (
        "strickler_berg",
        "none",
        "lorentz",
    ):
        msg = (
            "local_field must be 'strickler_berg', 'none', or 'lorentz', "
            f"got {local_field!r}"
        )
        raise ValueError(msg)
    if local_field == "strickler_berg":
        return 1.0, refractive_index * refractive_index
    if local_field == "none":
        return 1.0 / refractive_index, refractive_index
    l_fac = (refractive_index * refractive_index + 2.0) / 3.0
    l_sq = l_fac * l_fac
    return l_sq / refractive_index, refractive_index * l_sq


def _require_real_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    out = float(value)
    if not np.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


def _require_pos_float(value: object, name: str) -> float:
    out = _require_real_float(value, name)
    if out <= 0.0:
        msg = f"{name} must be strictly positive, got {out!r}"
        raise ValueError(msg)
    return out


def _require_nonneg_float(value: object, name: str) -> float:
    out = _require_real_float(value, name)
    if out < 0.0:
        msg = f"{name} must be nonnegative, got {out!r}"
        raise ValueError(msg)
    return out


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
        raise ValueError(msg)
    return out


def _as_real_f64_1d(value: object, name: str, *, allow_empty: bool = False) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        msg = f"{name} must be a real numeric sequence, not str or bytes"
        raise ValueError(msg)
    if np.iscomplexobj(value):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if arr.ndim != 1:
        msg = f"{name} must be a 1D array, got shape {arr.shape}"
        raise ValueError(msg)
    if not allow_empty and arr.shape[0] < 1:
        msg = f"{name} must be nonempty"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def einstein_radiative_rate(
    delta_e_ev: float,
    oscillator_strength: float,
    *,
    refractive_index: float = 1.0,
    local_field: Literal["strickler_berg", "none", "lorentz"] = "strickler_berg",
) -> tuple[float, float]:
    """Compute the spontaneous radiative decay rate and natural lifetime.

    Uses the exact CODATA 2018 spontaneous emission relation in a medium of
    refractive index ``n`` with a selectable dielectric local-field model
    ``L(n)`` matching `broadened_spectrum`:

        k_r = (2 * pi * e^2 / (eps_0 * m_e * c^3)) * n * L(n)^2 * nu^2 * f

    Supported ``local_field`` models are ``"strickler_berg"`` (``L(n)^2 = n``,
    giving the standard Strickler-Berg ``n^2`` scaling), ``"none"``
    (``L(n) = 1``, giving ``n`` scaling), and ``"lorentz"``
    (``L(n) = (n^2 + 2) / 3``). All three models preserve the exact medium
    Einstein A/B relation ``k_r = (8 * pi * n^2 * nu^2 / c^2) * int sigma(nu) dnu``.
    When ``oscillator_strength == 0.0``, returns ``(0.0, math.inf)``.

    Args:
        delta_e_ev: Vertical or adiabatic transition energy in eV (strictly
            positive).
        oscillator_strength: Dimensionless electric-dipole oscillator strength
            ``f >= 0``.
        refractive_index: Medium refractive index ``n > 0``. Defaults to
            ``1.0`` (vacuum).
        local_field: Dielectric local-field convention, one of
            ``"strickler_berg"``, ``"none"``, or ``"lorentz"``. Defaults to
            ``"strickler_berg"``.

    Returns:
        Tuple ``(k_r_s_inv, tau_rad_s)`` containing the radiative rate in
        inverse seconds and radiative lifetime ``1 / k_r`` in seconds.

    Raises:
        ValueError: If ``delta_e_ev <= 0``, ``oscillator_strength < 0``,
            ``refractive_index <= 0``, ``local_field`` is invalid, or any
            argument is non-finite.
    """

    de = _require_pos_float(delta_e_ev, "delta_e_ev")
    osc = _require_nonneg_float(oscillator_strength, "oscillator_strength")
    n_ref = _require_pos_float(refractive_index, "refractive_index")
    _, em_scale = _local_field_scales(n_ref, local_field)

    with np.errstate(over="ignore", under="ignore"):
        k_r = float(_EINSTEIN_EV2_PREFACTOR * em_scale * (de * de) * osc)
    if not np.isfinite(k_r):
        msg = "einstein_radiative_rate overflowed to a non-finite value"
        raise ValueError(msg)
    tau_rad = (1.0 / k_r) if k_r > 0.0 else math.inf
    return k_r, tau_rad


@dataclass(frozen=True)
class SpectrumResult:
    """Broadened electronic absorption spectrum on a wavelength grid.

    Attributes:
        wavelengths_nm: Read-only float64 array of wavelengths in nanometers.
        energies_ev: Read-only float64 array of corresponding photon energies
            in eV (``h * c / lambda``).
        cross_section_cm2: Read-only float64 array of molecular absorption
            cross sections ``sigma(lambda)`` in ``cm^2``.
        molar_extinction: Read-only float64 array of decadic molar extinction
            coefficients ``epsilon(lambda)`` in ``M^-1 cm^-1``.
        lineshape: Broadening profile used, ``"gaussian"`` or ``"lorentzian"``.
        fwhm_ev: Full width at half maximum in eV.
        refractive_index: Medium refractive index used to scale cross sections.
        local_field: Dielectric local-field model used for medium scaling.
    """

    wavelengths_nm: np.ndarray
    energies_ev: np.ndarray
    cross_section_cm2: np.ndarray
    molar_extinction: np.ndarray
    lineshape: Literal["gaussian", "lorentzian"]
    fwhm_ev: float
    refractive_index: float
    local_field: Literal["strickler_berg", "none", "lorentz"] = "strickler_berg"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpectrumResult):
            return NotImplemented
        return (
            self.lineshape == other.lineshape
            and self.fwhm_ev == other.fwhm_ev
            and self.refractive_index == other.refractive_index
            and self.local_field == other.local_field
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.energies_ev, other.energies_ev)
            and np.array_equal(self.cross_section_cm2, other.cross_section_cm2)
            and np.array_equal(self.molar_extinction, other.molar_extinction)
        )


def broadened_spectrum(
    energies_ev: Sequence[float] | np.ndarray,
    oscillator_strengths: Sequence[float] | np.ndarray,
    wavelengths_nm: Sequence[float] | np.ndarray,
    *,
    fwhm_ev: float = 0.25,
    lineshape: Literal["gaussian", "lorentzian"] = "gaussian",
    refractive_index: float = 1.0,
    local_field: Literal["strickler_berg", "none", "lorentz"] = "strickler_berg",
) -> SpectrumResult:
    """Compute a broadened absorption cross-section and molar extinction spectrum.

    Convolves discrete stick transitions ``(E_k, f_k)`` with an energy-normalized
    Gaussian or Lorentzian profile so that the exact oscillator-strength sum
    rule holds in energy space:

        int sigma(E) dE = (pi * e^2 * hbar / (2 * eps_0 * m_e * c)) * (L(n)^2 / n) * sum_k f_k

    with the same dielectric local-field model ``L(n)`` as
    `einstein_radiative_rate`. Under the default ``"strickler_berg"`` convention
    (``L(n)^2 = n``), ``L(n)^2 / n = 1`` so the integrated cross section matches
    the vacuum oscillator-strength sum rule and the medium Einstein A/B relation
    holds identically.

    Args:
        energies_ev: 1D sequence of positive transition energies in eV.
        oscillator_strengths: 1D sequence of nonnegative dimensionless
            oscillator strengths matching ``energies_ev`` in length.
        wavelengths_nm: 1D sequence of positive evaluation wavelengths in nm.
        fwhm_ev: Full width at half maximum of the broadening profile in eV.
            Defaults to ``0.25``.
        lineshape: Broadening profile, either ``"gaussian"`` or
            ``"lorentzian"``. Defaults to ``"gaussian"``.
        refractive_index: Medium refractive index ``n > 0``. Defaults to
            ``1.0``.
        local_field: Dielectric local-field convention, one of
            ``"strickler_berg"``, ``"none"``, or ``"lorentz"``. Defaults to
            ``"strickler_berg"``.

    Returns:
        `SpectrumResult` with read-only arrays for wavelength, energy,
        absorption cross section in ``cm^2``, and molar extinction in
        ``M^-1 cm^-1``.

    Raises:
        ValueError: If input arrays have mismatched lengths, invalid signs,
            non-finite entries, an unsupported ``lineshape``, or an unsupported
            ``local_field``.
    """

    e_trans = _as_real_f64_1d(energies_ev, "energies_ev")
    f_trans = _as_real_f64_1d(oscillator_strengths, "oscillator_strengths")
    wl = _as_real_f64_1d(wavelengths_nm, "wavelengths_nm")
    if e_trans.shape != f_trans.shape:
        msg = (
            f"energies_ev and oscillator_strengths must have matching lengths, "
            f"got {e_trans.shape[0]} and {f_trans.shape[0]}"
        )
        raise ValueError(msg)
    if bool(np.any(e_trans <= 0.0)):
        msg = "energies_ev must contain strictly positive values"
        raise ValueError(msg)
    if bool(np.any(f_trans < 0.0)):
        msg = "oscillator_strengths must contain nonnegative values"
        raise ValueError(msg)
    if bool(np.any(wl <= 0.0)):
        msg = "wavelengths_nm must contain strictly positive values"
        raise ValueError(msg)

    fwhm = _require_pos_float(fwhm_ev, "fwhm_ev")
    n_ref = _require_pos_float(refractive_index, "refractive_index")
    abs_scale, _ = _local_field_scales(n_ref, local_field)
    if not isinstance(lineshape, str) or lineshape not in ("gaussian", "lorentzian"):
        msg = f"lineshape must be 'gaussian' or 'lorentzian', got {lineshape!r}"
        raise ValueError(msg)

    e_grid = np.ascontiguousarray(EV_NM_PRODUCT / wl, dtype=np.float64)
    delta = e_grid[:, None] - e_trans[None, :]

    if lineshape == "gaussian":
        sigma_g = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        norm = 1.0 / (sigma_g * math.sqrt(2.0 * math.pi))
        with np.errstate(over="ignore", under="ignore"):
            profile = norm * np.exp(-0.5 * (delta / sigma_g) ** 2)
    else:
        gamma = 0.5 * fwhm
        profile = (gamma / math.pi) / (delta * delta + gamma * gamma)

    scale = SIGMA_EV_CM2_PREFACTOR * abs_scale
    sigma_cm2 = np.ascontiguousarray(scale * (profile @ f_trans), dtype=np.float64)
    molar_ext = np.ascontiguousarray(
        _SIGMA_CM2_TO_EPSILON_M_INV_CM_INV * sigma_cm2,
        dtype=np.float64,
    )
    if not np.all(np.isfinite(sigma_cm2)) or not np.all(np.isfinite(molar_ext)):
        msg = "broadened_spectrum produced non-finite values"
        raise ValueError(msg)

    wl_ro = np.array(wl, dtype=np.float64, copy=True)
    wl_ro.setflags(write=False)
    e_grid.setflags(write=False)
    sigma_cm2.setflags(write=False)
    molar_ext.setflags(write=False)
    return SpectrumResult(
        wavelengths_nm=wl_ro,
        energies_ev=e_grid,
        cross_section_cm2=sigma_cm2,
        molar_extinction=molar_ext,
        lineshape=lineshape,
        fwhm_ev=fwhm,
        refractive_index=n_ref,
        local_field=local_field,
    )


def marcus_jortner_isc_rate(
    delta_e_ev: float,
    soc_cm_inv: float,
    reorganization_energy_ev: float,
    *,
    temperature_k: float = 298.15,
    high_freq_mode_ev: float = 0.17,
    huang_rhys: float = 0.0,
    max_quanta: int = 30,
) -> float:
    """Compute the semiclassical Marcus-Jortner nonradiative ISC or rISC rate.

    Evaluates Fermi's Golden Rule with classical low-frequency solvent/bath
    reorganization ``lambda_s`` and one quantized high-frequency vibrational
    mode of energy ``hbar * omega_eff`` and Huang-Rhys factor ``S``:

        k_ISC = (2 * pi / hbar) * |H_SO|^2 / sqrt(4 * pi * lambda_s * k_B * T)
                * sum_{v=0}^{max_quanta} [exp(-S) * S^v / v!]
                * exp(-(delta_E + lambda_s + v * hbar * omega_eff)^2 / (4 * lambda_s * k_B * T))

    Here ``delta_E = E_final - E_initial`` so exothermic transitions have
    ``delta_E < 0``. In the classical limit ``huang_rhys == 0.0``, forward and
    reverse rates with the same ``soc_cm_inv`` obey exact detailed balance
    ``k(delta_E) / k(-delta_E) == exp(-delta_E / (k_B * T))``. For spin-triplet
    final states ``S_1 -> T_n``, pass the RMS coupling summed over the three
    triplet sublevels. For thermally averaged ``T_n -> S_1`` reverse ISC, scale
    ``soc_cm_inv`` by ``1 / sqrt(3)`` (or divide the rate by 3) to reflect the
    triplet spin degeneracy.

    Args:
        delta_e_ev: Adiabatic energy gap ``E_final - E_initial`` in eV.
        soc_cm_inv: Spin-orbit coupling magnitude ``|H_SO|`` in ``cm^-1``
            (nonnegative).
        reorganization_energy_ev: Classical low-frequency reorganization energy
            ``lambda_s`` in eV (strictly positive).
        temperature_k: Temperature in Kelvin (strictly positive). Defaults to
            ``298.15``.
        high_freq_mode_ev: Effective high-frequency quantum vibrational mode
            energy ``hbar * omega_eff`` in eV (strictly positive). Defaults to
            ``0.17``.
        huang_rhys: Dimensionless Huang-Rhys electron-phonon coupling factor
            ``S >= 0``. Defaults to ``0.0`` (pure Marcus limit).
        max_quanta: Maximum vibrational quantum number ``v_max >= 0`` included
            in the Franck-Condon sum. Defaults to ``30``.

    Returns:
        Nonnegative finite ISC or rISC rate constant in ``s^-1``.

    Raises:
        ValueError: If any parameter has an invalid sign, type, or non-finite
            value, or if the resulting rate overflows.
    """

    de = _require_real_float(delta_e_ev, "delta_e_ev")
    soc = _require_nonneg_float(soc_cm_inv, "soc_cm_inv")
    lam = _require_pos_float(reorganization_energy_ev, "reorganization_energy_ev")
    temp = _require_pos_float(temperature_k, "temperature_k")
    hw = _require_pos_float(high_freq_mode_ev, "high_freq_mode_ev")
    s_hr = _require_nonneg_float(huang_rhys, "huang_rhys")
    v_max = _require_nonneg_int(max_quanta, "max_quanta")

    if soc == 0.0:
        return 0.0

    kbt = KB_EV_PER_K * temp
    denom = 4.0 * lam * kbt
    soc_ev = soc / EV_TO_CM_INV
    prefactor = (2.0 * math.pi / HBAR_EV_S) * (soc_ev * soc_ev) / math.sqrt(math.pi * denom)

    fcwd_sum = 0.0
    if s_hr == 0.0:
        exponent = -((de + lam) ** 2) / denom
        if exponent > -745.0:
            fcwd_sum = math.exp(exponent)
    else:
        log_s = math.log(s_hr)
        for v in range(v_max + 1):
            log_fc = -s_hr + v * log_s - math.lgamma(v + 1)
            gap = de + lam + v * hw
            log_term = log_fc - (gap * gap) / denom
            if log_term > -745.0:
                fcwd_sum += math.exp(log_term)

    rate = float(prefactor * fcwd_sum)
    if not np.isfinite(rate):
        msg = "marcus_jortner_isc_rate overflowed to a non-finite value"
        raise ValueError(msg)
    return rate


@dataclass(frozen=True)
class PhotophysicalRates:
    """Rate constants and cross sections for a 4-state ``(S0, S1, T1, Tn)`` model.

    Models single-molecule and ensemble fluorescence kinetics with dark-state
    triplet shelving (``S1 -> T1``) and secondary near-infrared optically
    activated reverse intersystem crossing (``T1 -> Tn -> S1``, SAFIRe / OADF).

    Attributes:
        k_r: Radiative fluorescence rate ``S1 -> S0`` in ``s^-1``.
        k_ic: Nonradiative internal conversion rate ``S1 -> S0`` in ``s^-1``.
        k_isc: Forward intersystem crossing rate ``S1 -> T1`` in ``s^-1``.
        k_t1_decay: Spontaneous dark-state decay rate ``T1 -> S0`` in ``s^-1``.
        k_tn_ic: Triplet manifold internal conversion rate ``Tn -> T1`` in
            ``s^-1``.
        k_risc: Optically activated reverse intersystem crossing rate
            ``Tn -> S1`` in ``s^-1``.
        sigma_s0_s1_cm2: Ground-state absorption cross section ``S0 -> S1`` in
            ``cm^2``.
        sigma_t1_tn_cm2: Triplet excited-state absorption cross section
            ``T1 -> Tn`` in ``cm^2``.
        primary_wavelength_nm: Primary excitation laser wavelength in nm.
        secondary_wavelength_nm: Secondary NIR modulation laser wavelength in
            nm.
    """

    k_r: float
    k_ic: float
    k_isc: float
    k_t1_decay: float
    k_tn_ic: float
    k_risc: float
    sigma_s0_s1_cm2: float
    sigma_t1_tn_cm2: float
    primary_wavelength_nm: float
    secondary_wavelength_nm: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "k_r", _require_nonneg_float(self.k_r, "k_r"))
        object.__setattr__(self, "k_ic", _require_nonneg_float(self.k_ic, "k_ic"))
        object.__setattr__(self, "k_isc", _require_nonneg_float(self.k_isc, "k_isc"))
        object.__setattr__(
            self, "k_t1_decay", _require_nonneg_float(self.k_t1_decay, "k_t1_decay")
        )
        object.__setattr__(self, "k_tn_ic", _require_nonneg_float(self.k_tn_ic, "k_tn_ic"))
        object.__setattr__(self, "k_risc", _require_nonneg_float(self.k_risc, "k_risc"))
        object.__setattr__(
            self,
            "sigma_s0_s1_cm2",
            _require_nonneg_float(self.sigma_s0_s1_cm2, "sigma_s0_s1_cm2"),
        )
        object.__setattr__(
            self,
            "sigma_t1_tn_cm2",
            _require_nonneg_float(self.sigma_t1_tn_cm2, "sigma_t1_tn_cm2"),
        )
        object.__setattr__(
            self,
            "primary_wavelength_nm",
            _require_pos_float(self.primary_wavelength_nm, "primary_wavelength_nm"),
        )
        object.__setattr__(
            self,
            "secondary_wavelength_nm",
            _require_pos_float(self.secondary_wavelength_nm, "secondary_wavelength_nm"),
        )

    @property
    def s1_lifetime_s(self) -> float:
        """Return the natural ``S1`` lifetime ``1 / (k_r + k_ic + k_isc)`` in seconds."""

        total = self.k_r + self.k_ic + self.k_isc
        return (1.0 / total) if total > 0.0 else math.inf

    @property
    def quantum_yield_s1(self) -> float:
        """Return the intrinsic fluorescence quantum yield ``k_r / (k_r + k_ic + k_isc)``."""

        total = self.k_r + self.k_ic + self.k_isc
        return (self.k_r / total) if total > 0.0 else 0.0

    @property
    def triplet_yield(self) -> float:
        """Return the triplet formation quantum yield ``k_isc / (k_r + k_ic + k_isc)``."""

        total = self.k_r + self.k_ic + self.k_isc
        return (self.k_isc / total) if total > 0.0 else 0.0

    @property
    def risc_efficiency(self) -> float:
        """Return the ``Tn -> S1`` branching efficiency ``k_risc / (k_tn_ic + k_risc)``."""

        total = self.k_tn_ic + self.k_risc
        return (self.k_risc / total) if total > 0.0 else 0.0


def _photon_excitation_rate(
    cross_section_cm2: float,
    intensity_w_cm2: float,
    wavelength_nm: float,
) -> float:
    photon_energy_j = PLANCK_J_S * SPEED_OF_LIGHT_M_S / (wavelength_nm * 1e-9)
    flux_cm2_s = intensity_w_cm2 / photon_energy_j
    rate = float(cross_section_cm2 * flux_cm2_s)
    if not np.isfinite(rate):
        msg = "photon excitation rate overflowed to a non-finite value"
        raise ValueError(msg)
    return rate


def build_rate_matrix(
    rates: PhotophysicalRates,
    *,
    primary_intensity_w_cm2: float,
    secondary_intensity_w_cm2: float = 0.0,
    primary_wavelength_nm: float | None = None,
    secondary_wavelength_nm: float | None = None,
    include_stimulated_emission: bool = False,
) -> np.ndarray:
    """Build the 4-state ``(S0, S1, T1, Tn)`` Markov rate generator matrix ``K``.

    Constructs the ``4 x 4`` column-sum-zero matrix governing ``dp/dt = K @ p``
    for the state vector ``p = [p(S0), p(S1), p(T1), p(Tn)]``. Optical
    pumping rates are computed from photon flux as
    ``k_exc = sigma * I / (h * c / lambda)``.

    Args:
        rates: Validated `PhotophysicalRates` parameter container.
        primary_intensity_w_cm2: Primary excitation laser intensity in
            ``W cm^-2`` (nonnegative).
        secondary_intensity_w_cm2: Secondary NIR modulation laser intensity in
            ``W cm^-2`` (nonnegative). Defaults to ``0.0``.
        primary_wavelength_nm: Optional override for the primary laser
            wavelength in nm. Defaults to ``rates.primary_wavelength_nm``.
        secondary_wavelength_nm: Optional override for the secondary laser
            wavelength in nm. Defaults to ``rates.secondary_wavelength_nm``.
        include_stimulated_emission: If ``True``, include resonant stimulated
            emission ``S1 -> S0`` at rate ``k_exc_1``. Defaults to ``False``.

    Returns:
        Contiguous float64 array of shape ``(4, 4)`` in ``s^-1`` with exact
        zero column sums.

    Raises:
        ValueError: If ``rates``, laser intensities, wavelengths, or flags are
            invalid.
    """

    if not isinstance(rates, PhotophysicalRates):
        msg = f"rates must be a PhotophysicalRates instance, got {type(rates).__name__}"
        raise ValueError(msg)
    if not isinstance(include_stimulated_emission, bool):
        msg = (
            "include_stimulated_emission must be a bool, "
            f"got {include_stimulated_emission!r}"
        )
        raise ValueError(msg)

    i1 = _require_nonneg_float(primary_intensity_w_cm2, "primary_intensity_w_cm2")
    i2 = _require_nonneg_float(secondary_intensity_w_cm2, "secondary_intensity_w_cm2")
    wl1 = (
        rates.primary_wavelength_nm
        if primary_wavelength_nm is None
        else _require_pos_float(primary_wavelength_nm, "primary_wavelength_nm")
    )
    wl2 = (
        rates.secondary_wavelength_nm
        if secondary_wavelength_nm is None
        else _require_pos_float(secondary_wavelength_nm, "secondary_wavelength_nm")
    )

    k_exc1 = _photon_excitation_rate(rates.sigma_s0_s1_cm2, i1, wl1)
    k_exc2 = _photon_excitation_rate(rates.sigma_t1_tn_cm2, i2, wl2)
    k_s1_to_s0 = rates.k_r + rates.k_ic + (k_exc1 if include_stimulated_emission else 0.0)

    k_mat = np.array(
        [
            [-k_exc1, k_s1_to_s0, rates.k_t1_decay, 0.0],
            [k_exc1, -(k_s1_to_s0 + rates.k_isc), 0.0, rates.k_risc],
            [0.0, rates.k_isc, -(rates.k_t1_decay + k_exc2), rates.k_tn_ic],
            [0.0, 0.0, k_exc2, -(rates.k_tn_ic + rates.k_risc)],
        ],
        dtype=np.float64,
    )
    return np.ascontiguousarray(k_mat, dtype=np.float64)


@dataclass(frozen=True)
class KineticsResult:
    """Solution of a linear continuous-time photophysical master equation.

    Attributes:
        times_s: Read-only float64 array of evaluation times in seconds.
        populations: Read-only float64 array of shape ``(n_times, n_states)``
            holding state populations ``p(t)``.
        steady_state: Read-only float64 array of shape ``(n_states,)`` holding
            the equilibrium population vector ``p_ss``.
        eigenvalues_s_inv: Read-only complex128 array of shape ``(n_states,)``
            holding eigenvalues of the rate matrix ordered by decreasing real
            part.
        dark_state_lifetime_s: Effective slowest non-zero relaxation lifetime
            ``-1 / max_{lambda != 0} Re(lambda)`` in seconds (``math.inf`` if
            all eigenvalues are zero).
    """

    times_s: np.ndarray
    populations: np.ndarray
    steady_state: np.ndarray
    eigenvalues_s_inv: np.ndarray
    dark_state_lifetime_s: float

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KineticsResult):
            return NotImplemented
        return (
            self.dark_state_lifetime_s == other.dark_state_lifetime_s
            and np.array_equal(self.times_s, other.times_s)
            and np.array_equal(self.populations, other.populations)
            and np.array_equal(self.steady_state, other.steady_state)
            and np.array_equal(self.eigenvalues_s_inv, other.eigenvalues_s_inv)
        )


def _validate_rate_matrix(rate_matrix: np.ndarray) -> np.ndarray:
    if np.iscomplexobj(rate_matrix):
        msg = "rate_matrix must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(rate_matrix)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"rate_matrix must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    k_mat = np.ascontiguousarray(raw, dtype=np.float64)
    if k_mat.ndim != 2 or k_mat.shape[0] != k_mat.shape[1] or k_mat.shape[0] < 2:
        msg = f"rate_matrix must have square shape (n, n) with n >= 2, got {k_mat.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(k_mat)):
        msg = "rate_matrix must contain only finite values"
        raise ValueError(msg)

    scale = max(1.0, float(np.max(np.abs(k_mat))))
    col_sums = np.sum(k_mat, axis=0)
    max_colsum = float(np.max(np.abs(col_sums)))
    if max_colsum > _COLSUM_TOL * scale:
        msg = (
            f"rate_matrix columns must sum to zero within {_COLSUM_TOL:.1e} * scale, "
            f"got max |col_sum| = {max_colsum:.3e}"
        )
        raise ValueError(msg)

    offdiag_mask = ~np.eye(k_mat.shape[0], dtype=bool)
    min_offdiag = float(np.min(k_mat[offdiag_mask]))
    if min_offdiag < -_OFFDIAG_TOL * scale:
        msg = (
            "rate_matrix off-diagonal transition rates must be nonnegative, "
            f"got minimum off-diagonal entry {min_offdiag:.3e}"
        )
        raise ValueError(msg)
    return k_mat


def _offdiag_transition_weights(k_mat: np.ndarray) -> np.ndarray:
    """Return nonnegative off-diagonal transition weights ``w[i, j] = max(K[i, j], 0)``."""

    w = np.maximum(np.array(k_mat, dtype=np.float64, copy=True), 0.0)
    np.fill_diagonal(w, 0.0)
    return w


def _weakly_connected_components(k_mat: np.ndarray) -> list[list[int]]:
    """Decompose ``{0, ..., n - 1}`` into weakly connected components of ``K[i, j] > 0``."""

    n = k_mat.shape[0]
    w = _offdiag_transition_weights(k_mat)
    adj_mask = (w > 0.0) | (w.T > 0.0)
    visited = [False] * n
    components: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        queue = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in range(n):
                if not visited[v] and adj_mask[u, v]:
                    visited[v] = True
                    queue.append(v)
        comp.sort()
        components.append(comp)
    return components


def _tarjan_sccs(w_mat: np.ndarray) -> tuple[list[list[int]], list[bool]]:
    """Compute Tarjan strongly connected components and terminal-sink flags.

    Directed edges are ``j -> i`` whenever ``w_mat[i, j] > 0``. A component is
    terminal when it has no outgoing directed edge to any vertex outside itself.
    """

    n = w_mat.shape[0]
    out_adj: list[list[int]] = [
        [i for i in range(n) if i != j and w_mat[i, j] > 0.0] for j in range(n)
    ]

    index_counter = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(n):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack[start] = True

        while call_stack:
            v, next_pos = call_stack[-1]
            nbrs = out_adj[v]
            if next_pos < len(nbrs):
                call_stack[-1] = (v, next_pos + 1)
                w_node = nbrs[next_pos]
                if indices[w_node] == -1:
                    indices[w_node] = index_counter
                    lowlink[w_node] = index_counter
                    index_counter += 1
                    stack.append(w_node)
                    on_stack[w_node] = True
                    call_stack.append((w_node, 0))
                elif on_stack[w_node]:
                    if indices[w_node] < lowlink[v]:
                        lowlink[v] = indices[w_node]
            else:
                call_stack.pop()
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        node = stack.pop()
                        on_stack[node] = False
                        comp.append(node)
                        if node == v:
                            break
                    comp.sort()
                    sccs.append(comp)
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]

    comp_id = [0] * n
    for cid, comp in enumerate(sccs):
        for node in comp:
            comp_id[node] = cid
    terminal_flags: list[bool] = []
    for cid, comp in enumerate(sccs):
        is_terminal = all(comp_id[dst] == cid for src in comp for dst in out_adj[src])
        terminal_flags.append(is_terminal)
    return sccs, terminal_flags


def _gth_steady_state(k_scc: np.ndarray) -> np.ndarray:
    """Compute the exact stationary distribution of an irreducible SCC via GTH.

    Uses subtraction-free Grassmann-Taksar-Heyman elimination with overflow-safe
    outer products and forward-substitution rescaling so every component is
    accurate to machine precision even across extreme rate ratios.
    """

    q = k_scc.shape[0]
    if q == 1:
        return np.array([1.0], dtype=np.float64)

    w_orig = _offdiag_transition_weights(k_scc)
    visited = [False] * q
    order = [0]
    visited[0] = True
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for v in range(q):
            if not visited[v] and w_orig[u, v] > 0.0:
                visited[v] = True
                order.append(v)
                queue.append(v)
    if len(order) != q:
        msg = "GTH steady state requires a strongly connected terminal block"
        raise ValueError(msg)

    perm = np.array(order, dtype=np.int64)
    w = np.ascontiguousarray(w_orig[np.ix_(perm, perm)], dtype=np.float64)
    c_mat = np.eye(q, dtype=np.float64)

    for k in range(q - 1, 0, -1):
        dk = float(np.sum(w[:k, k]))
        if not np.isfinite(dk) or dk <= 0.0:
            msg = "GTH steady-state elimination encountered a non-positive pivot"
            raise ValueError(msg)
        r_col = w[:k, k] / dk
        c_mat[k, :k] = -w[k, :k] / dk
        if k > 1:
            w[:k, :k] += np.outer(r_col, w[k, :k])
            np.fill_diagonal(w[:k, :k], 0.0)

    p = np.zeros(q, dtype=np.float64)
    p[0] = 1.0
    for k in range(1, q):
        val = max(0.0, -float(np.dot(c_mat[k, :k], p[:k])))
        p[k] = val
        if val > 1e100:
            p[: k + 1] /= val
    total = float(np.sum(p))
    if not np.isfinite(total) or total <= 0.0:
        msg = "failed to normalize GTH steady-state population vector"
        raise ValueError(msg)
    p_perm = p / total
    p_out = np.empty(q, dtype=np.float64)
    p_out[perm] = p_perm
    return np.ascontiguousarray(p_out, dtype=np.float64)


def _gth_unichain_factor(
    k_sub: np.ndarray,
    root: int,
    terminal_nodes: set[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute subtraction-free GTH steady state and deflated inverse for a unichain.

    Orders vertices by reverse BFS from ``root`` (chosen as the maximum
    stationary-probability vertex in the unique terminal SCC so ``p_ss[root]``
    is ``O(1)`` and avoiding cancellation in the group-inverse projection).
    Bottom-up Grassmann-Taksar-Heyman elimination then guarantees strictly
    positive pivots using pure additions of nonnegative rates, yielding both
    ``p_ss_p`` and the exact group-inverse operator ``(-K_elim)^{-1}`` on
    permuted coordinates ``1..m-1``.
    """

    m = k_sub.shape[0]
    w_orig = _offdiag_transition_weights(k_sub)
    visited = [False] * m
    order = [root]
    visited[root] = True
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in range(m):
            if not visited[v] and w_orig[u, v] > 0.0:
                visited[v] = True
                order.append(v)
                queue.append(v)
    if len(order) != m:
        msg = "unichain GTH factorization requires all states to reach the terminal SCC"
        raise ValueError(msg)

    perm = np.array(order, dtype=np.int64)
    kp = np.ascontiguousarray(k_sub[np.ix_(perm, perm)], dtype=np.float64)
    w = np.ascontiguousarray(w_orig[np.ix_(perm, perm)], dtype=np.float64)
    d = np.zeros(m, dtype=np.float64)
    r_mat = np.eye(m, dtype=np.float64)
    c_mat = np.eye(m, dtype=np.float64)

    for k in range(m - 1, 0, -1):
        dk = float(np.sum(w[:k, k]))
        if not np.isfinite(dk) or dk <= 0.0:
            msg = "GTH unichain elimination encountered a non-positive pivot"
            raise ValueError(msg)
        d[k] = dk
        r_mat[:k, k] = -w[:k, k] / dk
        c_mat[k, :k] = -w[k, :k] / dk
        if k > 1:
            w[:k, :k] += np.outer(-r_mat[:k, k], w[k, :k])
            np.fill_diagonal(w[:k, :k], 0.0)

    p = np.zeros(m, dtype=np.float64)
    p[0] = 1.0
    for k in range(1, m):
        if int(perm[k]) in terminal_nodes:
            val = max(0.0, -float(np.dot(c_mat[k, :k], p[:k])))
            p[k] = val
            if val > 1e100:
                p[: k + 1] /= val
        else:
            p[k] = 0.0
    total = float(np.sum(p))
    if not np.isfinite(total) or total <= 0.0:
        msg = "failed to normalize GTH steady-state population vector"
        raise ValueError(msg)
    p_ss_p = np.ascontiguousarray(p / total, dtype=np.float64)

    # Exact (-K_elim)^{-1} on permuted coordinates 1..m-1.
    z_sub = scipy.linalg.solve_triangular(
        r_mat[1:, 1:],
        np.eye(m - 1, dtype=np.float64),
        lower=False,
        unit_diagonal=True,
        check_finite=False,
    )
    v_sub = z_sub / d[1:, None]
    y_tilde_sub = scipy.linalg.solve_triangular(
        c_mat[1:, 1:],
        v_sub,
        lower=True,
        unit_diagonal=True,
        check_finite=False,
    )
    inv_neg_k_elim = np.ascontiguousarray(
        y_tilde_sub - np.outer(p_ss_p[1:], np.sum(y_tilde_sub, axis=0)),
        dtype=np.float64,
    )
    return perm, kp, p_ss_p, inv_neg_k_elim


def _gth_m_matrix_inverse(w_block: np.ndarray, leak: np.ndarray) -> np.ndarray:
    """Compute entrywise-accurate ``(-B)^{-1}`` for a transient M-matrix block.

    Given nonnegative off-diagonal weights ``w_block`` (zero diagonal) and exact
    nonnegative outgoing leak rates ``leak`` where every state has a directed
    path to a positive-leak state, performs subtraction-free bottom-up LDU
    factorization on ``-B = diag(leak + col_sum(w_block)) - w_block``.
    """

    q = w_block.shape[0]
    if q == 1:
        return np.array([[1.0 / float(leak[0])]], dtype=np.float64)

    visited = [False] * q
    order: list[int] = []
    queue: deque[int] = deque()
    for idx in range(q):
        if float(leak[idx]) > 0.0:
            visited[idx] = True
            order.append(idx)
            queue.append(idx)
    while queue:
        u = queue.popleft()
        for v in range(q):
            if not visited[v] and w_block[u, v] > 0.0:
                visited[v] = True
                order.append(v)
                queue.append(v)
    if len(order) != q:
        msg = "transient block contains states with no path to an outgoing leak"
        raise ValueError(msg)

    perm = np.array(order, dtype=np.int64)
    w = np.ascontiguousarray(w_block[np.ix_(perm, perm)], dtype=np.float64)
    np.fill_diagonal(w, 0.0)
    s = np.array(leak[perm], dtype=np.float64, copy=True)
    d = np.zeros(q, dtype=np.float64)
    r_mat = np.eye(q, dtype=np.float64)
    c_mat = np.eye(q, dtype=np.float64)

    for k in range(q - 1, -1, -1):
        dk = float(s[k] + np.sum(w[:k, k]))
        if not np.isfinite(dk) or dk <= 0.0:
            msg = "M-matrix GTH elimination encountered a non-positive pivot"
            raise ValueError(msg)
        d[k] = dk
        if k > 0:
            r_mat[:k, k] = -w[:k, k] / dk
            c_mat[k, :k] = -w[k, :k] / dk
            w[:k, :k] += np.outer(-r_mat[:k, k], w[k, :k])
            np.fill_diagonal(w[:k, :k], 0.0)
            s[:k] += (s[k] / dk) * w[k, :k]

    r_inv = scipy.linalg.solve_triangular(
        r_mat,
        np.eye(q, dtype=np.float64),
        lower=False,
        unit_diagonal=True,
        check_finite=False,
    )
    d_inv_r_inv = r_inv / d[:, None]
    n_perm = scipy.linalg.solve_triangular(
        c_mat,
        d_inv_r_inv,
        lower=True,
        unit_diagonal=True,
        check_finite=False,
    )
    n_mat = np.empty((q, q), dtype=np.float64)
    n_mat[np.ix_(perm, perm)] = n_perm
    return np.ascontiguousarray(n_mat, dtype=np.float64)


def _col_normalize(v_mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v_mat, axis=0)
    safe = np.where(norms > 0.0, norms, 1.0)
    return v_mat / safe[None, :]


def _max_mode_residual(
    mat: np.ndarray,
    evals: np.ndarray,
    evecs: np.ndarray,
) -> float:
    """Return scale-invariant maximum per-mode eigenpair residual."""

    if evals.size == 0:
        return 0.0
    max_res = 0.0
    for j in range(evals.size):
        vj = evecs[:, j]
        v_norm = float(np.linalg.norm(vj))
        if v_norm == 0.0:
            return math.inf
        mv = mat @ vj
        denom = max(1e-300, float(np.linalg.norm(mv)), float(abs(evals[j])) * v_norm)
        res = float(np.linalg.norm(mv - evals[j] * vj)) / denom
        if not np.isfinite(res):
            return math.inf
        if res > max_res:
            max_res = res
    return max_res


def _solve_modal_coefficients(
    v_mat: np.ndarray,
    y0: np.ndarray,
) -> np.ndarray | None:
    """Solve ``V @ coeffs = y0`` on a certified column-normalized eigenvector basis."""

    try:
        coeffs = scipy.linalg.solve(v_mat, y0, check_finite=False)
    except scipy.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coeffs)):
        return None
    return np.asarray(coeffs, dtype=np.complex128)


def _extract_interior_shifts(
    w_full: np.ndarray,
    leak: np.ndarray | None,
    min_inv: float,
    max_dir: float,
) -> list[float]:
    """Identify log-separated interior rate scales between ``min_inv`` and ``max_dir``."""

    rates = w_full[w_full > 0.0]
    if leak is not None:
        leak_pos = leak[leak > 0.0]
        if leak_pos.size > 0:
            rates = np.concatenate((rates, leak_pos)) if rates.size > 0 else leak_pos
    if rates.size == 0:
        return []

    log_rates = np.sort(np.log10(rates))
    clusters: list[float] = []
    cur = [float(log_rates[0])]
    for val in log_rates[1:]:
        if float(val) - cur[-1] <= 1.5:
            cur.append(float(val))
        else:
            clusters.append(10.0 ** (sum(cur) / len(cur)))
            cur = [float(val)]
    clusters.append(10.0 ** (sum(cur) / len(cur)))

    lo_cut = 10.0 * min_inv
    hi_cut = 0.1 * max_dir
    raw_shifts = [s for s in clusters if lo_cut < s < hi_cut]
    if not raw_shifts and max_dir / min_inv > 1e8:
        raw_shifts.append(math.sqrt(max_dir * min_inv))

    # Deduplicate anchors closer than 2 decades so band cutpoints stay well separated.
    dedup: list[float] = []
    for s in raw_shifts:
        if not dedup or (s / dedup[-1]) > 1e2:
            dedup.append(s)
    return dedup


def _select_interval_indices(
    vals: np.ndarray,
    lo_inc: float,
    hi_exc: float,
) -> np.ndarray:
    """Select indices with ``lo_inc <= |val| < hi_exc``, keeping conjugate pairs intact."""

    mags = np.abs(vals)
    selected = (mags >= lo_inc) & (mags < hi_exc)
    # Keep complex conjugate partners paired when a pair sits right on a boundary.
    n = vals.size
    for i in range(n):
        if selected[i] and abs(vals[i].imag) > 1e-12 * max(1e-300, float(mags[i])):
            conj_i = np.conj(vals[i])
            for j in range(n):
                if (
                    j != i
                    and not selected[j]
                    and abs(vals[j] - conj_i) <= 1e-8 * max(1e-300, float(mags[i]))
                ):
                    selected[j] = True
                    break
    return np.flatnonzero(selected)


def _multiband_shifted_eigenpairs(
    k_direct: np.ndarray,
    inv_neg_k: np.ndarray,
    lam_dir: np.ndarray,
    v_dir: np.ndarray,
    mu_inv: np.ndarray,
    v_inv: np.ndarray,
    min_inv: float,
    max_dir: float,
    w_full: np.ndarray,
    leak: np.ndarray | None,
    is_eliminated_unichain: bool,
) -> tuple[np.ndarray, np.ndarray | None, bool] | None:
    """Resolve 3+ timescale spectra via subtraction-free shifted M-matrix resolvents."""

    q = k_direct.shape[0]
    shifts = _extract_interior_shifts(w_full, leak, min_inv, max_dir)
    if not shifts:
        return None

    anchors = [min_inv, *shifts, max_dir]
    cuts = [math.sqrt(anchors[i] * anchors[i + 1]) for i in range(len(anchors) - 1)]

    lam_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    max_res = 0.0

    # Bottom band (sigma = 0): (-K)^{-1} resolves modes strictly below cuts[0].
    mu_abs = np.abs(mu_inv)
    mu_max = float(np.max(mu_abs)) if mu_abs.size else 0.0
    valid_inv = mu_abs > 1e-13 * mu_max
    lam_inv_all = np.where(valid_inv, -1.0 / np.where(valid_inv, mu_inv, 1.0), np.inf + 0.0j)
    bot_idx = _select_interval_indices(lam_inv_all, 0.0, cuts[0])
    if bot_idx.size > 0:
        mu_bot = mu_inv[bot_idx]
        lam_bot = np.asarray(-1.0 / mu_bot, dtype=np.complex128)
        v_bot = v_inv[:, bot_idx]
        max_res = max(max_res, _max_mode_residual(inv_neg_k, mu_bot, v_bot))
        lam_parts.append(lam_bot)
        v_parts.append(v_bot)

    # Interior bands: subtraction-free shifted resolvent R(sigma) = (sigma I - K)^{-1}.
    m_full = w_full.shape[0]
    for b_idx, sigma in enumerate(shifts):
        if is_eliminated_unichain:
            r_full = _gth_m_matrix_inverse(w_full, np.full(m_full, sigma, dtype=np.float64))
            r_op = np.ascontiguousarray(r_full[1:, 1:] - r_full[1:, [0]], dtype=np.float64)
        else:
            assert leak is not None
            r_op = _gth_m_matrix_inverse(w_full, leak + sigma)

        r_bal, t_r = scipy.linalg.matrix_balance(r_op, separate=False)
        mu_s, v_r_bal = scipy.linalg.eig(r_bal, check_finite=False)
        v_s = _col_normalize(t_r @ v_r_bal)

        mu_s_abs = np.abs(mu_s)
        good_mu = (mu_s_abs * sigma >= 1e-6) & (np.abs(1.0 - mu_s * sigma) >= 1e-6)
        lam_s_all = np.where(
            good_mu,
            sigma - 1.0 / np.where(good_mu, mu_s, 1.0),
            np.inf + 0.0j,
        )
        mid_idx = _select_interval_indices(lam_s_all, cuts[b_idx], cuts[b_idx + 1])
        if mid_idx.size > 0:
            mu_mid = mu_s[mid_idx]
            lam_mid = np.asarray(sigma - 1.0 / mu_mid, dtype=np.complex128)
            v_mid = v_s[:, mid_idx]
            max_res = max(max_res, _max_mode_residual(r_op, mu_mid, v_mid))
            lam_parts.append(lam_mid)
            v_parts.append(v_mid)

    # Top band (sigma = inf): direct balanced K resolves modes at or above cuts[-1].
    top_idx = _select_interval_indices(lam_dir, cuts[-1], math.inf)
    if top_idx.size > 0:
        lam_top = np.asarray(lam_dir[top_idx], dtype=np.complex128)
        v_top = v_dir[:, top_idx]
        max_res = max(max_res, _max_mode_residual(k_direct, lam_top, v_top))
        lam_parts.append(lam_top)
        v_parts.append(v_top)

    total_modes = sum(part.size for part in lam_parts)
    if total_modes != q:
        return None

    lam_all = np.concatenate(lam_parts)
    v_all = np.hstack(v_parts)
    cond = float(np.linalg.cond(v_all))
    usable = (
        np.isfinite(cond)
        and cond < _EIG_COND_LIMIT
        and np.isfinite(max_res)
        and max_res < _EIG_RESIDUAL_LIMIT
        and bool(np.all(np.isfinite(lam_all)))
    )
    return lam_all, (v_all if usable else None), usable


def _stitched_eigenpairs(
    k_direct: np.ndarray,
    inv_neg_k: np.ndarray,
    *,
    w_full: np.ndarray | None = None,
    leak: np.ndarray | None = None,
    is_eliminated_unichain: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Compute certified eigenpairs across arbitrary stiffness from ``K`` and ``(-K)^{-1}``.

    Fast modes (``|lambda| >= midpoint``) are extracted from balanced
    ``k_direct``, and slow modes (``1/|mu| < midpoint``) are extracted from
    balanced ``inv_neg_k``. When intermediate timescales degrade the 2-band
    residuals and ``w_full`` is supplied, refines intermediate bands using
    subtraction-free shifted M-matrix resolvents ``(sigma I - K)^{-1}``.
    Complex conjugate pairs are kept intact across splits, and spectral
    propagation is enabled only when column-normalized conditioning and
    scale-invariant per-mode residuals both pass.
    """

    q = k_direct.shape[0]
    if q == 1:
        val = complex(k_direct[0, 0])
        return (
            np.array([val], dtype=np.complex128),
            np.ones((1, 1), dtype=np.complex128),
            True,
        )

    k_bal, t_k = scipy.linalg.matrix_balance(k_direct, separate=False)
    lam_dir, v_k_bal = scipy.linalg.eig(k_bal, check_finite=False)
    v_dir = _col_normalize(t_k @ v_k_bal)

    inv_bal, t_inv = scipy.linalg.matrix_balance(inv_neg_k, separate=False)
    mu_inv, v_inv_bal = scipy.linalg.eig(inv_bal, check_finite=False)
    v_inv = _col_normalize(t_inv @ v_inv_bal)

    lam_dir_abs = np.abs(lam_dir)
    mu_abs = np.abs(mu_inv)
    max_dir = float(np.max(lam_dir_abs)) if lam_dir_abs.size else 0.0
    mu_max = float(np.max(mu_abs)) if mu_abs.size else 0.0
    min_inv = (1.0 / mu_max) if mu_max > 0.0 else 0.0

    # Non-stiff regime: direct eigendecomposition resolves all modes accurately.
    if max_dir <= 0.0 or min_inv <= 0.0 or (max_dir / min_inv) <= 1e6:
        cond = float(np.linalg.cond(v_dir))
        res_dir = _max_mode_residual(k_direct, lam_dir, v_dir)
        usable = (
            np.isfinite(cond)
            and cond < _EIG_COND_LIMIT
            and np.isfinite(res_dir)
            and res_dir < _EIG_RESIDUAL_LIMIT
            and bool(np.all(np.isfinite(lam_dir)))
        )
        return (
            np.asarray(lam_dir, dtype=np.complex128),
            v_dir if usable else None,
            usable,
        )

    # Stiff regime: split at geometric midpoint, keeping complex conjugate pairs intact.
    midpoint = math.sqrt(max_dir * min_inv)
    ord_d = np.argsort(-lam_dir_abs, kind="mergesort")
    ord_i = np.argsort(-mu_abs, kind="mergesort")
    valid_inv = int(np.sum(mu_abs > 1e-13 * mu_max))

    n_fast = int(np.sum(lam_dir_abs >= midpoint))
    if 0 < n_fast < q:
        left_val = lam_dir[ord_d[n_fast - 1]]
        right_val = lam_dir[ord_d[n_fast]]
        if abs(left_val - np.conj(right_val)) <= 1e-8 * max(1e-300, abs(left_val)):
            n_fast += 1
    n_slow = q - n_fast
    if 0 < n_slow < valid_inv:
        left_mu = mu_inv[ord_i[n_slow - 1]]
        right_mu = mu_inv[ord_i[n_slow]]
        if abs(left_mu - np.conj(right_mu)) <= 1e-8 * max(1e-300, abs(left_mu)):
            n_slow += 1
            n_fast = q - n_slow
    if n_slow > valid_inv:
        n_slow = valid_inv
        n_fast = q - n_slow

    fast_idx = ord_d[:n_fast]
    slow_idx = ord_i[:n_slow]
    lam_fast = np.asarray(lam_dir[fast_idx], dtype=np.complex128)
    v_fast = v_dir[:, fast_idx]
    mu_slow = np.asarray(mu_inv[slow_idx], dtype=np.complex128)
    lam_slow = (
        np.asarray(-1.0 / mu_slow, dtype=np.complex128)
        if n_slow > 0
        else np.empty(0, dtype=np.complex128)
    )
    v_slow = v_inv[:, slow_idx]

    lam_all = np.concatenate((lam_fast, lam_slow))
    if n_fast == 0:
        v_all = v_slow
    elif n_slow == 0:
        v_all = v_fast
    else:
        v_all = np.hstack((v_fast, v_slow))

    res_fast = _max_mode_residual(k_direct, lam_fast, v_fast)
    res_slow = _max_mode_residual(inv_neg_k, mu_slow, v_slow)
    cond = float(np.linalg.cond(v_all))
    usable = (
        np.isfinite(cond)
        and cond < _EIG_COND_LIMIT
        and np.isfinite(res_fast)
        and res_fast < _EIG_RESIDUAL_LIMIT
        and np.isfinite(res_slow)
        and res_slow < _EIG_RESIDUAL_LIMIT
        and bool(np.all(np.isfinite(lam_all)))
    )
    if usable:
        return lam_all, v_all, True

    # If 2-band residuals degraded (3+ separated timescales), refine via shifted resolvents.
    if w_full is not None and (is_eliminated_unichain or leak is not None):
        mb = _multiband_shifted_eigenpairs(
            k_direct,
            inv_neg_k,
            lam_dir,
            v_dir,
            mu_inv,
            v_inv,
            min_inv,
            max_dir,
            w_full,
            leak,
            is_eliminated_unichain,
        )
        if mb is not None:
            return mb

    return lam_all, None, False


def _gth_extrap_propagate(
    w_mat: np.ndarray,
    p0: np.ndarray,
    t: float,
    *,
    rtol: float = 1e-13,
    max_doublings: int = 12,
) -> np.ndarray:
    """Propagate ``dp/dt = K p`` over ``[0, t]`` via L-stable GTH-extrapolated Implicit Euler.

    Uses only subtraction-free shifted M-matrix solves
    ``P(h) = (I - h K)^{-1} = _gth_m_matrix_inverse(h * w_mat, 1)``, avoiding
    diagonal cancellation, negative explosions, and ``expm`` overflow even on
    stiff defective blocks or 3+ timescale generators with ``||K|| * t >> 1e18``.
    """

    if t == 0.0:
        return p0.copy()
    m = w_mat.shape[0]
    ones = np.ones(m, dtype=np.float64)
    seq = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    n_sub = 4
    best_p = p0.copy()
    best_err = math.inf

    for _ in range(max_doublings):
        h_big = t / n_sub
        tol_step = max(1e-15, rtol / n_sub)
        table: list[list[np.ndarray]] = []
        e_step: np.ndarray | None = None
        err = math.inf
        for k, nk in enumerate(seq):
            h = h_big / nk
            p_h = _gth_m_matrix_inverse(w_mat * h, ones)
            t_k0 = np.linalg.matrix_power(p_h, nk)
            row = [t_k0]
            for j in range(1, k + 1):
                denom = (nk / seq[k - j]) - 1.0
                row.append(row[j - 1] + (row[j - 1] - table[k - 1][j - 1]) / denom)
            table.append(row)
            if k >= 2:
                err = float(np.max(np.abs(row[-1] - row[-2])))
                if np.isfinite(err) and err <= tol_step:
                    e_step = row[-1]
                    break
            e_step = row[-1]
        if e_step is not None and np.all(np.isfinite(e_step)):
            e_total = np.linalg.matrix_power(e_step, n_sub)
            p_cand = e_total @ p0
            if np.all(np.isfinite(p_cand)):
                est_total = err * n_sub
                if est_total < best_err:
                    best_err = est_total
                    best_p = p_cand
                if np.isfinite(err) and err <= tol_step:
                    return np.ascontiguousarray(best_p, dtype=np.float64)
        n_sub *= 2

    return np.ascontiguousarray(best_p, dtype=np.float64)


def _duhamel_integral(lam: complex, mu: complex, t: float) -> complex:
    """Evaluate ``int_0^t exp(mu * (t - tau)) * exp(lam * tau) dtau`` safely."""

    lam_c = complex(min(float(lam.real), 0.0), float(lam.imag))
    mu_c = complex(min(float(mu.real), 0.0), float(mu.imag))
    if lam_c.real < mu_c.real:
        lam_c, mu_c = mu_c, lam_c
    a = lam_c * t
    if a.real <= -745.0:
        return 0.0 + 0.0j
    e_a = complex(np.exp(a))
    diff_rate = mu_c - lam_c
    delta = diff_rate * t
    if not np.isfinite(delta) or delta.real <= -745.0:
        return e_a / (lam_c - mu_c)
    if abs(delta) < 1e-7:
        return t * e_a * (1.0 + 0.5 * delta + (delta * delta) / 6.0)
    e_d = complex(np.exp(delta))
    return t * e_a * (e_d - 1.0) / delta


def _scc_nonzero_eigenvalues(
    k_wcc: np.ndarray,
    w_wcc: np.ndarray,
    sccs: list[list[int]],
    terminal_flags: list[bool],
) -> np.ndarray:
    """Compute exact nonzero eigenvalues of a WCC block-by-block across Tarjan SCCs."""

    nz_parts: list[np.ndarray] = []
    m_wcc = k_wcc.shape[0]
    for scc, is_terminal in zip(sccs, terminal_flags, strict=True):
        q = len(scc)
        idx = np.array(scc, dtype=np.int64)
        w_sub = np.ascontiguousarray(w_wcc[np.ix_(idx, idx)], dtype=np.float64)
        if is_terminal:
            if q == 1:
                continue
            if q == 2:
                rate = float(w_sub[1, 0] + w_sub[0, 1])
                nz_parts.append(np.array([-rate + 0.0j], dtype=np.complex128))
                continue
            k_scc = np.ascontiguousarray(k_wcc[np.ix_(idx, idx)], dtype=np.float64)
            pi_scc = _gth_steady_state(k_scc)
            root = int(np.argmax(pi_scc))
            _, kp, _, inv_k = _gth_unichain_factor(k_scc, root, set(range(q)))
            k_elim = np.ascontiguousarray(kp[1:, 1:] - kp[1:, [0]], dtype=np.float64)
            w_p = _offdiag_transition_weights(kp)
            lam_scc, _, _ = _stitched_eigenpairs(
                k_elim,
                inv_k,
                w_full=w_p,
                is_eliminated_unichain=True,
            )
            nz_parts.append(lam_scc)
        else:
            in_scc = np.zeros(m_wcc, dtype=bool)
            in_scc[idx] = True
            leak = np.sum(w_wcc[~in_scc][:, idx], axis=0)
            if q == 1:
                nz_parts.append(np.array([-float(leak[0]) + 0.0j], dtype=np.complex128))
                continue
            if q == 2:
                l0, l1 = float(leak[0]), float(leak[1])
                w10, w01 = float(w_sub[1, 0]), float(w_sub[0, 1])
                trace_pos = l0 + w10 + l1 + w01
                det_pos = l0 * l1 + l0 * w01 + l1 * w10
                diff = (l0 + w10) - (l1 + w01)
                disc = math.sqrt(diff * diff + 4.0 * w10 * w01)
                fast_mag = 0.5 * (trace_pos + disc)
                slow_mag = (det_pos / fast_mag) if fast_mag > 0.0 else 0.0
                nz_parts.append(
                    np.array([-slow_mag + 0.0j, -fast_mag + 0.0j], dtype=np.complex128)
                )
                continue
            b_sub = np.array(w_sub, dtype=np.float64, copy=True)
            np.fill_diagonal(b_sub, -(leak + np.sum(w_sub, axis=0)))
            n_inv = _gth_m_matrix_inverse(w_sub, leak)
            lam_scc, _, _ = _stitched_eigenpairs(
                b_sub,
                n_inv,
                w_full=w_sub,
                leak=leak,
                is_eliminated_unichain=False,
            )
            nz_parts.append(lam_scc)

    if not nz_parts:
        return np.empty(0, dtype=np.complex128)
    return np.ascontiguousarray(np.concatenate(nz_parts), dtype=np.complex128)


def _solve_wcc(
    k_wcc: np.ndarray,
    p0_wcc: np.ndarray,
    times: np.ndarray,
    *,
    evolve: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve kinetics, steady state, and exact SCC spectrum on one weakly connected component."""

    m = k_wcc.shape[0]
    n_t = times.shape[0]
    if m == 1:
        zeros_e = np.array([0.0 + 0.0j], dtype=np.complex128)
        empty_nz = np.empty(0, dtype=np.complex128)
        if not evolve:
            return (
                np.zeros((n_t, 1), dtype=np.float64),
                np.zeros(1, dtype=np.float64),
                zeros_e,
                empty_nz,
            )
        pops_1 = np.repeat(p0_wcc[None, :], n_t, axis=0)
        return pops_1, p0_wcc.copy(), zeros_e, empty_nz

    w_wcc = _offdiag_transition_weights(k_wcc)
    sccs, terminal_flags = _tarjan_sccs(w_wcc)
    term_sccs = [scc for scc, is_t in zip(sccs, terminal_flags, strict=True) if is_t]
    nz_evals = _scc_nonzero_eigenvalues(k_wcc, w_wcc, sccs, terminal_flags)
    evals_all = np.concatenate(
        (np.zeros(len(term_sccs), dtype=np.complex128), nz_evals)
    )
    if not evolve:
        return (
            np.zeros((n_t, m), dtype=np.float64),
            np.zeros(m, dtype=np.float64),
            evals_all,
            nz_evals,
        )

    decaying = nz_evals.real[nz_evals.real < 0.0]
    tau_wcc = (-1.0 / float(np.max(decaying))) if decaying.size > 0 else math.inf
    slowest_decay = (1.0 / tau_wcc) if (math.isfinite(tau_wcc) and tau_wcc > 0.0) else 0.0
    decay_cutoff = max(_DECAY_CUTOFF, 10.0 * m)
    pos_w = w_wcc[w_wcc > 0.0]
    max_rate_wcc = float(np.max(pos_w)) if pos_w.size > 0 else 0.0
    min_rate_wcc = float(np.min(pos_w)) if pos_w.size > 0 else 0.0
    stiff_wcc = min_rate_wcc > 0.0 and (max_rate_wcc / min_rate_wcc) > 1e6
    pops = np.empty((n_t, m), dtype=np.float64)

    if len(term_sccs) == 1:
        term_list = term_sccs[0]
        term_set = set(term_list)
        if len(term_list) == 1:
            root = term_list[0]
        else:
            t_arr = np.array(term_list, dtype=np.int64)
            pi_term = _gth_steady_state(
                np.ascontiguousarray(k_wcc[np.ix_(t_arr, t_arr)], dtype=np.float64)
            )
            root = term_list[int(np.argmax(pi_term))]

        perm, kp, p_ss_p, inv_k = _gth_unichain_factor(k_wcc, root, term_set)
        p_ss = np.empty(m, dtype=np.float64)
        p_ss[perm] = p_ss_p
        k_elim = np.ascontiguousarray(kp[1:, 1:] - kp[1:, [0]], dtype=np.float64)
        y0_keep = np.ascontiguousarray(p0_wcc[perm[1:]] - p_ss_p[1:], dtype=np.float64)

        use_spectral = False
        evals_red = np.empty(0, dtype=np.complex128)
        v_mat: np.ndarray | None = None
        coeffs = np.empty(0, dtype=np.complex128)

        w_p = _offdiag_transition_weights(kp)
        if m == 2:
            use_spectral = True
            evals_red = np.array([-float(w_p[1, 0] + w_p[0, 1]) + 0.0j], dtype=np.complex128)
            v_mat = np.ones((1, 1), dtype=np.complex128)
            coeffs = y0_keep.astype(np.complex128)
        else:
            lam_cand, v_cand, usable = _stitched_eigenpairs(
                k_elim,
                inv_k,
                w_full=w_p,
                is_eliminated_unichain=True,
            )
            if usable and v_cand is not None:
                c_cand = _solve_modal_coefficients(v_cand, y0_keep)
                if c_cand is not None:
                    use_spectral = True
                    evals_red = lam_cand
                    v_mat = v_cand
                    coeffs = c_cand

        y_full = np.empty(m, dtype=np.float64)
        for idx, t in enumerate(times):
            if t == 0.0:
                pops[idx] = p0_wcc
            elif use_spectral and v_mat is not None:
                re_clamped = np.minimum(evals_red.real, 0.0)
                exponents = (re_clamped + 1j * evals_red.imag) * t
                exp_mask = exponents.real > -745.0
                safe_exp = np.where(exp_mask, exponents, 0.0 + 0.0j)
                factors = np.where(exp_mask, np.exp(safe_exp), 0.0 + 0.0j)
                yt = (v_mat @ (factors * coeffs)).real
                y_full[perm[1:]] = yt
                y_full[perm[0]] = -float(np.sum(yt))
                pops[idx] = _clean_population_vector(p_ss + y_full)
            else:
                if slowest_decay > 0.0 and slowest_decay * t > decay_cutoff:
                    pops[idx] = p_ss
                elif stiff_wcc or max_rate_wcc * float(t) > 50.0:
                    pt = _gth_extrap_propagate(w_wcc, p0_wcc, float(t))
                    pops[idx] = _clean_population_vector(pt)
                else:
                    yt = scipy.linalg.expm(k_elim * t) @ y0_keep
                    y_full[perm[1:]] = yt
                    y_full[perm[0]] = -float(np.sum(yt))
                    pops[idx] = _clean_population_vector(p_ss + y_full)
        return pops, p_ss, evals_all, nz_evals

    # Multiple terminal SCCs inside one WCC (branching absorption): compute exact
    # absorption probabilities via subtraction-free M-matrix fundamental matrix.
    term_union: set[int] = set()
    for scc in term_sccs:
        term_union.update(scc)
    trans_nodes = sorted(i for i in range(m) if i not in term_union)
    t_idx = np.array(trans_nodes, dtype=np.int64)
    in_trans = np.zeros(m, dtype=bool)
    in_trans[t_idx] = True
    w_u = np.ascontiguousarray(w_wcc[np.ix_(t_idx, t_idx)], dtype=np.float64)
    leak_u = np.sum(w_wcc[~in_trans][:, t_idx], axis=0)
    b_u = np.array(w_u, dtype=np.float64, copy=True)
    np.fill_diagonal(b_u, -(leak_u + np.sum(w_u, axis=0)))
    n_u = _gth_m_matrix_inverse(w_u, leak_u)
    p0_u = p0_wcc[t_idx]
    stay_u = n_u @ p0_u

    p_ss = np.zeros(m, dtype=np.float64)
    term_pis: list[np.ndarray] = []
    for scc in term_sccs:
        s_idx = np.array(scc, dtype=np.int64)
        pi_s = (
            np.array([1.0], dtype=np.float64)
            if len(scc) == 1
            else _gth_steady_state(
                np.ascontiguousarray(k_wcc[np.ix_(s_idx, s_idx)], dtype=np.float64)
            )
        )
        term_pis.append(pi_s)
        alpha_s = float(np.sum(p0_wcc[s_idx])) + float(
            np.sum(w_wcc[np.ix_(s_idx, t_idx)] @ stay_u)
        )
        p_ss[s_idx] = max(0.0, alpha_s) * pi_s
    ss_total = float(np.sum(p_ss))
    if ss_total > 0.0:
        p_ss = np.ascontiguousarray(p_ss / ss_total, dtype=np.float64)

    # Attempt stiffness-free modal transient propagation + exact sink decoupling.
    lam_u, v_u, usable_u = _stitched_eigenpairs(
        b_u,
        n_u,
        w_full=w_u,
        leak=leak_u,
        is_eliminated_unichain=False,
    )
    coeffs_u = (
        _solve_modal_coefficients(v_u, p0_u)
        if (usable_u and v_u is not None)
        else None
    )
    use_modal_branch = coeffs_u is not None and v_u is not None

    # Precompute modal representations for any non-singleton terminal SCCs.
    sink_modal_data: list[dict[str, Any] | None] = []
    if use_modal_branch:
        assert v_u is not None and coeffs_u is not None
        for scc, pi_s in zip(term_sccs, term_pis, strict=True):
            if len(scc) == 1:
                sink_modal_data.append(None)
                continue
            s_idx = np.array(scc, dtype=np.int64)
            k_s = np.ascontiguousarray(k_wcc[np.ix_(s_idx, s_idx)], dtype=np.float64)
            root_s = int(np.argmax(pi_s))
            perm_s, kp_s, pi_p, inv_s = _gth_unichain_factor(k_s, root_s, set(range(len(scc))))
            k_elim_s = np.ascontiguousarray(kp_s[1:, 1:] - kp_s[1:, [0]], dtype=np.float64)
            w_ps = _offdiag_transition_weights(kp_s)
            lam_s, v_s, usable_s = _stitched_eigenpairs(
                k_elim_s,
                inv_s,
                w_full=w_ps,
                is_eliminated_unichain=True,
            )
            if not (usable_s and v_s is not None):
                use_modal_branch = False
                break
            p0_s = p0_wcc[s_idx]
            y0_s = p0_s[perm_s[1:]] - float(np.sum(p0_s)) * pi_p[1:]
            c0_s = _solve_modal_coefficients(v_s, y0_s)
            if c0_s is None:
                use_modal_branch = False
                break
            # Source projection onto zero-sum coordinates of terminal SCC:
            # g_u = ((I - pi_p 1^T) @ W_{s_perm, U})[1:, :] @ (V_u * coeffs_u)
            w_su_perm = w_wcc[np.ix_(s_idx[perm_s], t_idx)]
            proj_w = w_su_perm[1:, :] - np.outer(pi_p[1:], np.sum(w_su_perm, axis=0))
            forcing_modes = proj_w @ (v_u * coeffs_u[None, :])
            f_modal = np.empty((len(scc) - 1, lam_u.size), dtype=np.complex128)
            for m_idx in range(lam_u.size):
                col_c = _solve_modal_coefficients(v_s, forcing_modes[:, m_idx])
                if col_c is None:
                    use_modal_branch = False
                    break
                f_modal[:, m_idx] = col_c
            if not use_modal_branch:
                break
            sink_modal_data.append(
                {
                    "perm": perm_s,
                    "pi_p": pi_p,
                    "lam": lam_s,
                    "v": v_s,
                    "c0": c0_s,
                    "f_modal": f_modal,
                }
            )

    for idx, t in enumerate(times):
        if t == 0.0:
            pops[idx] = p0_wcc
        elif slowest_decay > 0.0 and slowest_decay * t > decay_cutoff:
            pops[idx] = p_ss
        elif use_modal_branch and v_u is not None and coeffs_u is not None:
            re_u = np.minimum(lam_u.real, 0.0)
            exp_u = (re_u + 1j * lam_u.imag) * float(t)
            mask_u = exp_u.real > -745.0
            safe_u = np.where(mask_u, exp_u, 0.0 + 0.0j)
            fac_u = np.where(mask_u, np.exp(safe_u), 0.0 + 0.0j)
            pu_t = (v_u @ (fac_u * coeffs_u)).real
            int_u = n_u @ (p0_u - pu_t)

            pt = np.zeros(m, dtype=np.float64)
            pt[t_idx] = pu_t
            for scc, pi_s, s_data in zip(term_sccs, term_pis, sink_modal_data, strict=True):
                s_idx = np.array(scc, dtype=np.int64)
                alpha_t = float(np.sum(p0_wcc[s_idx])) + float(
                    np.sum(w_wcc[np.ix_(s_idx, t_idx)] @ int_u)
                )
                if s_data is None:
                    pt[s_idx[0]] = alpha_t
                else:
                    perm_s = s_data["perm"]
                    pi_p = s_data["pi_p"]
                    lam_s = s_data["lam"]
                    v_s = s_data["v"]
                    c0_s = s_data["c0"]
                    f_modal = s_data["f_modal"]
                    re_s = np.minimum(lam_s.real, 0.0)
                    exp_s = (re_s + 1j * lam_s.imag) * float(t)
                    mask_s = exp_s.real > -745.0
                    safe_s = np.where(mask_s, exp_s, 0.0 + 0.0j)
                    fac_s = np.where(mask_s, np.exp(safe_s), 0.0 + 0.0j)
                    z_t = fac_s * c0_s
                    for l_i in range(lam_s.size):
                        for m_i in range(lam_u.size):
                            z_t[l_i] += f_modal[l_i, m_i] * _duhamel_integral(
                                complex(lam_u[m_i]), complex(lam_s[l_i]), float(t)
                            )
                    ys_sub = (v_s @ z_t).real
                    ys_full = np.empty(len(scc), dtype=np.float64)
                    ys_full[perm_s[1:]] = ys_sub
                    ys_full[perm_s[0]] = -float(np.sum(ys_sub))
                    ps_t = alpha_t * pi_s + ys_full
                    pt[s_idx] = ps_t
            pops[idx] = _clean_population_vector(pt)
        elif stiff_wcc or max_rate_wcc * float(t) > 50.0:
            pt = _gth_extrap_propagate(w_wcc, p0_wcc, float(t))
            pops[idx] = _clean_population_vector(pt)
        else:
            pt = scipy.linalg.expm(k_wcc * float(t)) @ p0_wcc
            pt_sum = float(np.sum(pt))
            pops[idx] = _clean_population_vector(pt / pt_sum if pt_sum > 0.0 else p_ss)
    return pops, p_ss, evals_all, nz_evals


def _clean_population_vector(vec: np.ndarray) -> np.ndarray:
    """Clean tiny floating-point roundoff negatives while conserving unit sum."""

    out = np.array(vec, dtype=np.float64, copy=True)
    if float(np.min(out)) < 0.0 and float(np.min(out)) >= -1e-12:
        out = np.maximum(out, 0.0)
        s = float(np.sum(out))
        if s > 0.0:
            out /= s
    return out


def solve_master_equation(
    rate_matrix: np.ndarray,
    initial_populations: Sequence[float] | np.ndarray,
    times_s: Sequence[float] | np.ndarray,
) -> KineticsResult:
    """Solve ``dp/dt = K @ p`` for time-resolved populations, steady state, and lifetime.

    Decomposes the transition graph into weakly connected components and Tarjan
    strongly connected components (SCCs) combinatorially without magnitude-based
    singular-value thresholds. Within each component, applies subtraction-free
    Grassmann-Taksar-Heyman (GTH) elimination for steady states and deflated
    group inverses, preserving exact probability conservation ``sum(p(t)) == 1``
    and accurate dark-state lifetimes across extreme timescale stiffness
    exceeding ``1e15``.

    Args:
        rate_matrix: Square ``(n_states, n_states)`` column-sum-zero generator
            matrix ``K`` in ``s^-1`` with nonnegative off-diagonal entries.
        initial_populations: Length-``n_states`` nonnegative initial state
            probabilities summing to ``1.0``.
        times_s: Nonempty 1D sequence of nonnegative evaluation times in
            seconds.

    Returns:
        `KineticsResult` with time-resolved populations, steady-state
        distribution, eigenvalues, and effective dark-state lifetime.

    Raises:
        ValueError: If ``rate_matrix``, ``initial_populations``, or ``times_s``
            fails shape, positivity, conservation, or finiteness validation.
    """

    k_mat = _validate_rate_matrix(rate_matrix)
    n = k_mat.shape[0]
    p0 = _as_real_f64_1d(initial_populations, "initial_populations")
    if p0.shape[0] != n:
        msg = f"initial_populations must have length {n}, got {p0.shape[0]}"
        raise ValueError(msg)
    if bool(np.any(p0 < 0.0)):
        msg = "initial_populations must contain nonnegative values"
        raise ValueError(msg)
    p0_sum = float(np.sum(p0))
    if abs(p0_sum - 1.0) > _POPSUM_TOL:
        msg = f"initial_populations must sum to 1.0 within {_POPSUM_TOL:.1e}, got {p0_sum:.12g}"
        raise ValueError(msg)
    p0 = np.ascontiguousarray(p0 / p0_sum, dtype=np.float64)

    times = _as_real_f64_1d(times_s, "times_s")
    if bool(np.any(times < 0.0)):
        msg = "times_s must contain nonnegative values"
        raise ValueError(msg)

    wccs = _weakly_connected_components(k_mat)
    n_t = times.shape[0]
    pops = np.zeros((n_t, n), dtype=np.float64)
    p_ss = np.zeros(n, dtype=np.float64)
    all_eval_parts: list[np.ndarray] = []
    nz_eval_parts: list[np.ndarray] = []

    for comp in wccs:
        c_idx = np.array(comp, dtype=np.int64)
        k_wcc = np.ascontiguousarray(k_mat[np.ix_(c_idx, c_idx)], dtype=np.float64)
        p0_sub = p0[c_idx]
        w_mass = float(np.sum(p0_sub))
        if w_mass > 0.0:
            p0_norm = np.ascontiguousarray(p0_sub / w_mass, dtype=np.float64)
            pops_c, p_ss_c, evals_c, nz_c = _solve_wcc(k_wcc, p0_norm, times, evolve=True)
            pops[:, c_idx] = w_mass * pops_c
            p_ss[c_idx] = w_mass * p_ss_c
        else:
            _, _, evals_c, nz_c = _solve_wcc(k_wcc, np.zeros_like(p0_sub), times, evolve=False)
        all_eval_parts.append(evals_c)
        if nz_c.size > 0:
            nz_eval_parts.append(nz_c)

    evals_all = np.concatenate(all_eval_parts)
    order = np.argsort(-evals_all.real)
    evals_sorted = np.ascontiguousarray(evals_all[order], dtype=np.complex128)

    if nz_eval_parts:
        nz_all = np.concatenate(nz_eval_parts)
        decaying = nz_all.real[nz_all.real < 0.0]
        if decaying.size > 0:
            slowest_rate = -float(np.max(decaying))
            tau_dark = (1.0 / slowest_rate) if slowest_rate > 0.0 else math.inf
        else:
            tau_dark = math.inf
    else:
        tau_dark = math.inf

    for idx in range(n_t):
        pops[idx] = _clean_population_vector(pops[idx])
    p_ss = _clean_population_vector(p_ss)

    times_ro = np.array(times, dtype=np.float64, copy=True)
    times_ro.setflags(write=False)
    pops.setflags(write=False)
    p_ss = np.ascontiguousarray(p_ss, dtype=np.float64)
    p_ss.setflags(write=False)
    evals_sorted.setflags(write=False)
    return KineticsResult(
        times_s=times_ro,
        populations=pops,
        steady_state=p_ss,
        eigenvalues_s_inv=evals_sorted,
        dark_state_lifetime_s=tau_dark,
    )


@dataclass(frozen=True)
class OpticalModulationResult:
    """Steady-state fluorescence modulation curve under secondary NIR illumination.

    Attributes:
        primary_intensity_w_cm2: Primary excitation laser intensity in
            ``W cm^-2``.
        secondary_intensities_w_cm2: Read-only float64 array of secondary laser
            intensities in ``W cm^-2``.
        wavelengths_nm: Read-only float64 array of secondary laser wavelengths
            in nm corresponding to each evaluation point.
        fluorescence_rates: Read-only float64 array of steady-state photon
            emission rates ``F(I_2) = k_r * p_ss[S1]`` in ``s^-1``.
        enhancement_percent: Read-only float64 array of percentage fluorescence
            enhancement ``100 * (F(I_2) - F(0)) / F(0)``.
        dark_state_fractions: Read-only float64 array of steady-state triplet
            dark-state populations ``p_ss[T1]``.
        dark_state_lifetimes_s: Read-only float64 array of effective dark-state
            relaxation lifetimes ``tau_dark`` in seconds.
        steady_state_populations: Read-only float64 array of shape
            ``(n_points, 4)`` holding ``[p(S0), p(S1), p(T1), p(Tn)]`` at each
            intensity point.
    """

    primary_intensity_w_cm2: float
    secondary_intensities_w_cm2: np.ndarray
    wavelengths_nm: np.ndarray
    fluorescence_rates: np.ndarray
    enhancement_percent: np.ndarray
    dark_state_fractions: np.ndarray
    dark_state_lifetimes_s: np.ndarray
    steady_state_populations: np.ndarray

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OpticalModulationResult):
            return NotImplemented
        return (
            self.primary_intensity_w_cm2 == other.primary_intensity_w_cm2
            and np.array_equal(self.secondary_intensities_w_cm2, other.secondary_intensities_w_cm2)
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.fluorescence_rates, other.fluorescence_rates)
            and np.array_equal(self.enhancement_percent, other.enhancement_percent)
            and np.array_equal(self.dark_state_fractions, other.dark_state_fractions)
            and np.array_equal(self.dark_state_lifetimes_s, other.dark_state_lifetimes_s)
            and np.array_equal(self.steady_state_populations, other.steady_state_populations)
        )


def compute_optical_modulation_curve(
    rates: PhotophysicalRates,
    primary_intensity_w_cm2: float,
    secondary_intensities_w_cm2: Sequence[float] | np.ndarray,
    *,
    wavelengths_nm: float | Sequence[float] | np.ndarray | None = None,
    secondary_cross_sections_cm2: Sequence[float] | np.ndarray | None = None,
    include_stimulated_emission: bool = False,
) -> OpticalModulationResult:
    """Evaluate steady-state SAFIRe / OADF fluorescence modulation across NIR intensities.

    Computes the baseline single-laser steady state ``F(0) = k_r * p_ss[S1]``
    at ``I_2 = 0`` and evaluates ``F(I_2)``, percentage fluorescence
    enhancement, triplet dark-state fraction, and dark-state relaxation
    lifetime across ``secondary_intensities_w_cm2``.

    Args:
        rates: Validated `PhotophysicalRates` parameter container.
        primary_intensity_w_cm2: Primary excitation laser intensity in
            ``W cm^-2`` (nonnegative).
        secondary_intensities_w_cm2: Nonempty 1D sequence of secondary NIR
            laser intensities in ``W cm^-2`` (nonnegative).
        wavelengths_nm: Optional secondary laser wavelength override in nm,
            either a positive scalar or a 1D sequence matching
            ``secondary_intensities_w_cm2``. Defaults to
            ``rates.secondary_wavelength_nm``.
        secondary_cross_sections_cm2: Optional 1D sequence of wavelength-dependent
            ``T1 -> Tn`` cross sections in ``cm^2`` matching
            ``secondary_intensities_w_cm2``. Defaults to ``rates.sigma_t1_tn_cm2``.
        include_stimulated_emission: Forwarded to `build_rate_matrix`. Defaults
            to ``False``.

    Returns:
        `OpticalModulationResult` containing fluorescence rates, percentage
        enhancements, dark-state fractions, lifetimes, and full steady-state
        populations.

    Raises:
        ValueError: If ``rates``, intensities, wavelengths, or cross sections
            fail validation.
    """

    if not isinstance(rates, PhotophysicalRates):
        msg = f"rates must be a PhotophysicalRates instance, got {type(rates).__name__}"
        raise ValueError(msg)
    i1 = _require_nonneg_float(primary_intensity_w_cm2, "primary_intensity_w_cm2")
    i2_arr = _as_real_f64_1d(secondary_intensities_w_cm2, "secondary_intensities_w_cm2")
    if bool(np.any(i2_arr < 0.0)):
        msg = "secondary_intensities_w_cm2 must contain nonnegative values"
        raise ValueError(msg)
    n_pts = i2_arr.shape[0]

    if wavelengths_nm is None:
        wl_arr = np.full(n_pts, rates.secondary_wavelength_nm, dtype=np.float64)
    elif isinstance(wavelengths_nm, (int, float, np.number)) and not isinstance(
        wavelengths_nm, bool
    ):
        wl_val = _require_pos_float(wavelengths_nm, "wavelengths_nm")
        wl_arr = np.full(n_pts, wl_val, dtype=np.float64)
    else:
        wl_arr = _as_real_f64_1d(wavelengths_nm, "wavelengths_nm")
        if wl_arr.shape[0] != n_pts:
            msg = (
                f"wavelengths_nm must match secondary_intensities_w_cm2 length ({n_pts}), "
                f"got {wl_arr.shape[0]}"
            )
            raise ValueError(msg)
        if bool(np.any(wl_arr <= 0.0)):
            msg = "wavelengths_nm must contain strictly positive values"
            raise ValueError(msg)

    if secondary_cross_sections_cm2 is None:
        sig2_arr = np.full(n_pts, rates.sigma_t1_tn_cm2, dtype=np.float64)
    else:
        sig2_arr = _as_real_f64_1d(secondary_cross_sections_cm2, "secondary_cross_sections_cm2")
        if sig2_arr.shape[0] != n_pts:
            msg = (
                "secondary_cross_sections_cm2 must match secondary_intensities_w_cm2 "
                f"length ({n_pts}), got {sig2_arr.shape[0]}"
            )
            raise ValueError(msg)
        if bool(np.any(sig2_arr < 0.0)):
            msg = "secondary_cross_sections_cm2 must contain nonnegative values"
            raise ValueError(msg)

    # Evaluate exact baseline steady state at I_2 == 0.
    p0_ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    t_dummy = np.array([0.0], dtype=np.float64)
    k0 = build_rate_matrix(
        rates,
        primary_intensity_w_cm2=i1,
        secondary_intensity_w_cm2=0.0,
        include_stimulated_emission=include_stimulated_emission,
    )
    res0 = solve_master_equation(k0, p0_ref, t_dummy)
    f_base = float(rates.k_r * res0.steady_state[1])

    fluor = np.empty(n_pts, dtype=np.float64)
    dark_frac = np.empty(n_pts, dtype=np.float64)
    dark_tau = np.empty(n_pts, dtype=np.float64)
    ss_pops = np.empty((n_pts, 4), dtype=np.float64)

    for idx in range(n_pts):
        pt_rates = (
            rates
            if sig2_arr[idx] == rates.sigma_t1_tn_cm2
            else replace(rates, sigma_t1_tn_cm2=float(sig2_arr[idx]))
        )
        k_pt = build_rate_matrix(
            pt_rates,
            primary_intensity_w_cm2=i1,
            secondary_intensity_w_cm2=float(i2_arr[idx]),
            secondary_wavelength_nm=float(wl_arr[idx]),
            include_stimulated_emission=include_stimulated_emission,
        )
        kin = solve_master_equation(k_pt, p0_ref, t_dummy)
        p_ss = kin.steady_state
        ss_pops[idx] = p_ss
        fluor[idx] = rates.k_r * p_ss[1]
        dark_frac[idx] = p_ss[2]
        dark_tau[idx] = kin.dark_state_lifetime_s

    if f_base > 0.0:
        enh = np.ascontiguousarray(100.0 * (fluor - f_base) / f_base, dtype=np.float64)
    else:
        enh = np.zeros(n_pts, dtype=np.float64)

    i2_ro = np.array(i2_arr, dtype=np.float64, copy=True)
    wl_ro = np.array(wl_arr, dtype=np.float64, copy=True)
    for arr in (i2_ro, wl_ro, fluor, enh, dark_frac, dark_tau, ss_pops):
        arr.setflags(write=False)

    return OpticalModulationResult(
        primary_intensity_w_cm2=i1,
        secondary_intensities_w_cm2=i2_ro,
        wavelengths_nm=wl_ro,
        fluorescence_rates=fluor,
        enhancement_percent=enh,
        dark_state_fractions=dark_frac,
        dark_state_lifetimes_s=dark_tau,
        steady_state_populations=ss_pops,
    )
