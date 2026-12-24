"""Photophysical rate primitives, spectra, master equation kinetics, and optical modulation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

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
    "AVOGADRO_MOL_INV",
    "BOLTZMANN_J_K",
    "ELECTRON_MASS_KG",
    "ELEMENTARY_CHARGE_C",
    "EV_NM_PRODUCT",
    "EV_TO_CM_INV",
    "HBAR_EV_S",
    "HBAR_J_S",
    "KB_EV_PER_K",
    "KineticsResult",
    "OpticalModulationResult",
    "PLANCK_J_S",
    "PhotophysicalRates",
    "SIGMA_EV_CM2_PREFACTOR",
    "SPEED_OF_LIGHT_M_S",
    "STATE_LABELS_4STATE",
    "SpectrumResult",
    "VACUUM_PERMITTIVITY_F_M",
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
_EIG_COND_LIMIT: float = 1e8
_EIG_RESIDUAL_LIMIT: float = 1e-11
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


def _eliminate_conservation_coordinate(
    k_mat: np.ndarray,
    col_norms: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Deflate the zero-sum conservation mode by eliminating the smallest-norm column.

    Eliminating coordinate ``m = argmin_j ||K_{:, j}||_inf`` via
    ``y_m = -sum_{j != m} y_j`` yields the reduced generator
    ``K_elim = K[idx, idx] - K[idx, m][:, None]``, avoiding dense mixing of
    fast ``O(1e13)`` columns into slow ``O(1e-2)`` relaxation modes.
    """

    n = k_mat.shape[0]
    elim_idx = int(np.argmin(col_norms))
    keep_idx = np.array([i for i in range(n) if i != elim_idx], dtype=np.int64)
    k_elim = np.ascontiguousarray(
        k_mat[np.ix_(keep_idx, keep_idx)] - k_mat[keep_idx, elim_idx][:, None],
        dtype=np.float64,
    )
    return elim_idx, keep_idx, k_elim


def _analyze_unique_steady_state(
    k_mat: np.ndarray,
) -> tuple[
    bool,
    np.ndarray | None,
    np.ndarray,
    int | None,
    np.ndarray | None,
    np.ndarray | None,
    float,
]:
    """Check whether ``K`` has nullity 1 and compute equilibrated steady state and spectrum.

    Returns:
        Tuple ``(unique, p_ss, evals_sorted, elim_idx, keep_idx, k_elim, tau_dark)``.
        When ``unique`` is ``True``, ``p_ss`` is the equilibrated unique steady
        state, ``(elim_idx, keep_idx, k_elim)`` defines the exact coordinate
        reduction onto the zero-sum hyperplane, and ``evals_sorted`` holds
        ``[0, *evals(k_elim)]`` sorted by decreasing real part.
    """

    n = k_mat.shape[0]
    col_norms = np.max(np.abs(k_mat), axis=0)
    max_norm = float(np.max(col_norms))
    if max_norm == 0.0:
        zeros = np.zeros(n, dtype=np.complex128)
        return False, None, zeros, None, None, None, math.inf

    # Column-equilibrate K before SVD so stiff rate matrices (spanning >1e15) stay well conditioned.
    scales = np.where(col_norms > 0.0, col_norms, 1.0)
    k_scaled = k_mat / scales[None, :]
    _, svals, vh = scipy.linalg.svd(k_scaled, check_finite=False)
    # Nullity is 1 when the second-smallest singular value is well separated from zero.
    null_tol = 1e-12 * max(1.0, float(svals[0]))
    if float(svals[-2]) <= null_tol:
        evals_full = scipy.linalg.eigvals(k_mat, check_finite=False)
        order = np.argsort(-evals_full.real)
        evals_sorted = np.ascontiguousarray(evals_full[order], dtype=np.complex128)
        tau_dark = _dark_lifetime_from_evals(evals_sorted, max_norm)
        return False, None, evals_sorted, None, None, None, tau_dark

    q_null = vh[-1]
    p_raw = q_null / scales
    if float(np.sum(p_raw)) < 0.0:
        p_raw = -p_raw
    p_raw = np.where(np.abs(p_raw) < 1e-15 * float(np.max(np.abs(p_raw))), 0.0, p_raw)
    p_raw = np.maximum(p_raw, 0.0)
    total = float(np.sum(p_raw))
    if not np.isfinite(total) or total <= 0.0:
        msg = "failed to normalize steady-state population vector"
        raise ValueError(msg)
    p_ss = np.ascontiguousarray(p_raw / total, dtype=np.float64)

    elim_idx, keep_idx, k_elim = _eliminate_conservation_coordinate(k_mat, col_norms)
    if k_elim.shape[0] == 1:
        evals_red = np.array([complex(k_elim[0, 0])], dtype=np.complex128)
    else:
        k_bal, _ = scipy.linalg.matrix_balance(k_elim, separate=False)
        evals_red = np.asarray(scipy.linalg.eigvals(k_bal, check_finite=False), dtype=np.complex128)

    evals_all = np.concatenate((np.array([0.0 + 0.0j], dtype=np.complex128), evals_red))
    order = np.argsort(-evals_all.real)
    evals_sorted = np.ascontiguousarray(evals_all[order], dtype=np.complex128)
    # Nullity is certified to be 1, so every negative real part in evals_red is a genuine
    # physical relaxation mode regardless of stiffness ratio against max_norm.
    decaying = evals_red.real[evals_red.real < 0.0]
    if decaying.size == 0:
        tau_dark = math.inf
    else:
        slowest_rate = -float(np.max(decaying))
        tau_dark = (1.0 / slowest_rate) if slowest_rate > 0.0 else math.inf
    return True, p_ss, evals_sorted, elim_idx, keep_idx, k_elim, tau_dark


def _dark_lifetime_from_evals(evals: np.ndarray, max_rate: float) -> float:
    zero_tol = 1e-12 * max(1.0, max_rate)
    decaying = evals.real[evals.real < -zero_tol]
    if decaying.size == 0:
        return math.inf
    slowest_rate = -float(np.max(decaying))
    return (1.0 / slowest_rate) if slowest_rate > 0.0 else math.inf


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

    For irreducible or single-absorbing-state generators, deflates the exact
    zero-eigenvalue conservation mode on the zero-sum hyperplane
    ``{x : sum(x) == 0}`` and applies balanced spectral propagation (falling
    back to reduced-space matrix exponentials for defective matrices). This
    preserves exact probability conservation ``sum(p(t)) == 1`` across extreme
    timescale stiffness spanning picoseconds to seconds.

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

    unique, p_ss_unique, evals_sorted, elim_idx, keep_idx, k_elim, tau_dark = (
        _analyze_unique_steady_state(k_mat)
    )
    n_t = times.shape[0]
    pops = np.empty((n_t, n), dtype=np.float64)

    if (
        unique
        and p_ss_unique is not None
        and elim_idx is not None
        and keep_idx is not None
        and k_elim is not None
    ):
        p_ss = p_ss_unique
        y0_keep = np.ascontiguousarray((p0 - p_ss)[keep_idx], dtype=np.float64)

        # Try balanced spectral propagation on the (n-1)x(n-1) coordinate-reduced subspace.
        use_spectral = False
        evals_red = np.empty(0, dtype=np.complex128)
        t_bal = np.eye(n - 1, dtype=np.float64)
        evecs_bal = np.eye(n - 1, dtype=np.complex128)
        coeffs = np.empty(0, dtype=np.complex128)

        if k_elim.shape[0] == 1:
            use_spectral = True
            evals_red = np.array([complex(k_elim[0, 0])], dtype=np.complex128)
            coeffs = y0_keep.astype(np.complex128)
        else:
            k_bal, t_bal = scipy.linalg.matrix_balance(k_elim, separate=False)
            evals_cand, evecs_cand = scipy.linalg.eig(k_bal, check_finite=False)
            cond = float(np.linalg.cond(evecs_cand))
            k_norm = max(1.0, float(scipy.linalg.norm(k_bal)))
            resid = float(
                scipy.linalg.norm(k_bal @ evecs_cand - evecs_cand * evals_cand[None, :]) / k_norm
            )
            if (
                np.isfinite(cond)
                and cond < _EIG_COND_LIMIT
                and np.isfinite(resid)
                and resid < _EIG_RESIDUAL_LIMIT
            ):
                try:
                    rhs = scipy.linalg.solve(t_bal, y0_keep, check_finite=False)
                    coeffs = scipy.linalg.solve(evecs_cand, rhs, check_finite=False)
                except scipy.linalg.LinAlgError:
                    use_spectral = False
                else:
                    if np.all(np.isfinite(coeffs)):
                        use_spectral = True
                        evals_red = np.asarray(evals_cand, dtype=np.complex128)
                        evecs_bal = np.asarray(evecs_cand, dtype=np.complex128)

        slowest_decay = (1.0 / tau_dark) if (math.isfinite(tau_dark) and tau_dark > 0.0) else 0.0
        decay_cutoff = max(_DECAY_CUTOFF, 10.0 * n)
        y_full = np.empty(n, dtype=np.float64)
        for idx, t in enumerate(times):
            if t == 0.0:
                pops[idx] = p0
            elif use_spectral:
                # Clamp any positive numerical roundoff on real parts to zero.
                re_clamped = np.minimum(evals_red.real, 0.0)
                exponents = (re_clamped + 1j * evals_red.imag) * t
                exp_mask = exponents.real > -745.0
                safe_exp = np.where(exp_mask, exponents, 0.0 + 0.0j)
                factors = np.where(exp_mask, np.exp(safe_exp), 0.0 + 0.0j)
                if k_elim.shape[0] == 1:
                    yt = (factors * coeffs).real
                else:
                    yt = (t_bal @ (evecs_bal @ (factors * coeffs))).real
                y_full[keep_idx] = yt
                y_full[elim_idx] = -float(np.sum(yt))
                pops[idx] = _clean_population_vector(p_ss + y_full)
            else:
                if slowest_decay > 0.0 and slowest_decay * t > decay_cutoff:
                    pops[idx] = p_ss
                else:
                    yt = scipy.linalg.expm(k_elim * t) @ y0_keep
                    y_full[keep_idx] = yt
                    y_full[elim_idx] = -float(np.sum(yt))
                    pops[idx] = _clean_population_vector(p_ss + y_full)
    else:
        # Multi-nullity or zero-rate matrix: evaluate directly with expm and project steady state.
        max_rate = float(np.max(np.abs(k_mat)))
        if max_rate == 0.0:
            p_ss = p0.copy()
            pops[:] = p0[None, :]
        else:
            t_inf = (_DECAY_CUTOFF * tau_dark) if math.isfinite(tau_dark) else 0.0
            for idx, t in enumerate(times):
                if t == 0.0:
                    pops[idx] = p0
                else:
                    t_eff = min(float(t), t_inf) if t_inf > 0.0 else float(t)
                    pt = scipy.linalg.expm(k_mat * t_eff) @ p0
                    pops[idx] = _clean_population_vector(pt / float(np.sum(pt)))
            if t_inf > 0.0:
                p_end = scipy.linalg.expm(k_mat * t_inf) @ p0
                p_ss = _clean_population_vector(p_end / float(np.sum(p_end)))
            else:
                p_ss = p0.copy()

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
