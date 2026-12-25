"""Extrapolate resolved optically activated delayed fluorescence (OADF) decay rates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri, stdtrit

from mlx_atomistic.qc.photophysics import (
    PLANCK_J_S,
    SPEED_OF_LIGHT_M_S,
    _as_real_f64_1d,
    _require_nonneg_float,
    _require_pos_float,
)

__all__ = ["OADFIntensityFit", "fit_oadf_intensity_series"]


@dataclass(frozen=True, slots=True)
class OADFIntensityFit:
    """Low-flux fit of a single pump-off decay mode at one secondary wavelength.

    Args:
        secondary_wavelength_nm: Secondary wavelength in nanometers.
        zero_intensity_rate_s_inv: Extrapolated rate at zero secondary intensity.
        slope_cm2_per_j: Signed change in rate per unit irradiance in W/cm².
        zero_intensity_rate_se_s_inv: Standard error of the intercept.
        slope_se_cm2_per_j: Standard error of the slope.
        lifetime_s: Reciprocal of the intercept, or None if its two-sided
            95% interval reaches numerical zero or the fitted slope is negative.
        lifetime_ci95_s: Inverted intercept interval, or None with no lifetime.
        residuals_s_inv: Observed minus fitted rates in calibration input order.
        chi_squared: Sum of squared standardized residuals for supplied
            absolute errors, otherwise None. The fit has N - 2 degrees of freedom.
    """

    secondary_wavelength_nm: float
    zero_intensity_rate_s_inv: float
    slope_cm2_per_j: float
    zero_intensity_rate_se_s_inv: float
    slope_se_cm2_per_j: float
    lifetime_s: float | None
    lifetime_ci95_s: tuple[float, float] | None
    residuals_s_inv: tuple[float, ...]
    chi_squared: float | None

    @property
    def effective_depletion_cross_section_cm2(self) -> float | None:
        """Return slope times photon energy, or None for a negative slope.

        In the single-reservoir model this is the product of absorption
        cross section and depletion yield. It cannot identify the fraction
        that returns through the emitting state.
        """
        if self.slope_cm2_per_j < 0:
            return None
        energy_j = PLANCK_J_S * SPEED_OF_LIGHT_M_S * 1e9 / self.secondary_wavelength_nm
        return _require_nonneg_float(self.slope_cm2_per_j * energy_j, "effective cross section")

    def predict_rate_s_inv(self, secondary_intensity_w_cm2: float) -> float:
        """Evaluate the fitted line without refitting on the test condition.

        Args:
            secondary_intensity_w_cm2: Nonnegative irradiance in W/cm² at the
                calibration wavelength.

        Returns:
            Signed prediction in inverse seconds. Nonpositive rates are unphysical.
        """
        intensity = _require_nonneg_float(secondary_intensity_w_cm2, "secondary_intensity_w_cm2")
        prediction = self.zero_intensity_rate_s_inv + intensity * self.slope_cm2_per_j
        if not math.isfinite(prediction):
            raise ValueError("predicted rate exceeds float64 range")
        return prediction


def fit_oadf_intensity_series(
    secondary_intensity_w_cm2: Sequence[float] | np.ndarray,
    decay_rates_s_inv: Sequence[float] | np.ndarray,
    *,
    secondary_wavelength_nm: float,
    rate_standard_errors_s_inv: Sequence[float] | np.ndarray | None = None,
) -> OADFIntensityFit:
    """Fit pump-off decay rates versus secondary irradiance in the linear regime.

    Fit each resolved, blank-corrected photon trace first. Use the same mode,
    construct, wavelength and detector protocol throughout. Exclude dark blanks,
    unresolved traces and held-out conditions before calling. Inspect residuals
    and held-out predictions for curvature before interpreting a lifetime.
    The slope times photon energy gives an effective depletion cross section.
    It cannot resolve the individual absorption and branching factors or
    establish the molecular identity of the mode.

    The model is k(I) = k(0) + slope * I. It assumes independent Gaussian rate
    errors and negligible irradiance error. Known absolute standard errors give
    inverse-variance weights and a normal confidence interval. Without them,
    estimate a common variance from residuals and use Student's t with N - 2
    degrees of freedom. The interval excludes uncertainty in the kinetic model.

    Args:
        secondary_intensity_w_cm2: Positive calibration irradiances in W/cm².
        decay_rates_s_inv: Positive decay rates in inverse seconds, one per
            irradiance. Use rates rather than lifetimes for the linear fit.
        secondary_wavelength_nm: Positive wavelength of the secondary laser in nm.
        rate_standard_errors_s_inv: Optional positive absolute standard errors
            for the rates, in inverse seconds. Required for a two-point fit.

    Returns:
        Linear fit with signed diagnostics and an optional extrapolated lifetime.

    Raises:
        ValueError: If the inputs are invalid or the fit is numerically singular.
    """
    wavelength = _require_pos_float(secondary_wavelength_nm, "secondary_wavelength_nm")
    intensity = _as_real_f64_1d(secondary_intensity_w_cm2, "secondary_intensity_w_cm2")
    rates = _as_real_f64_1d(decay_rates_s_inv, "decay_rates_s_inv")
    if intensity.size != rates.size or rates.size < 2:
        raise ValueError("provide at least two matched intensities and decay rates")
    if np.any(intensity <= 0) or np.any(rates <= 0):
        raise ValueError("resolved decay rates and calibration intensities must be positive")

    sigma = None
    if rate_standard_errors_s_inv is not None:
        sigma = _as_real_f64_1d(rate_standard_errors_s_inv, "rate_standard_errors_s_inv")
        if sigma.shape != rates.shape or np.any(sigma <= 0):
            raise ValueError("provide one positive standard error per rate")
    elif rates.size == 2:
        raise ValueError("two rates require known standard errors to estimate uncertainty")

    # Scale the design and whiten the residuals. The thin SVD supplies both
    # coefficients and standard errors without forming the normal equations.
    scale = float(intensity.max())
    design = np.column_stack((np.ones_like(intensity), intensity / scale))
    weights = np.ones_like(rates) if sigma is None else sigma.min() / sigma
    u, s, vt = np.linalg.svd(design * weights[:, None], full_matrices=False)
    if s[-1] <= s[0] * rates.size * np.finfo(float).eps:
        raise ValueError("need at least two numerically distinct calibration intensities")
    inverse = vt.T / s
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            # Subtract the highest-weight rate so flat series give zero slope
            # and noisy low-weight outliers never destroy mantissa precision.
            anchor = float(rates[int(np.argmax(weights))])
            coefficients = inverse @ (u.T @ (weights * (rates - anchor)))
            coefficients[0] += anchor
            residuals = rates - design @ coefficients
            intercept, slope = coefficients / [1.0, scale]
            if sigma is None:
                noise = np.hypot.reduce(residuals) / math.sqrt(rates.size - 2)
                critical = stdtrit(rates.size - 2, 0.975)
                chi_squared = None
            else:
                noise = sigma.min()
                critical = ndtri(0.975)
                chi_squared = float(np.sum(np.square(residuals / sigma)))
            se = np.linalg.norm(inverse, axis=1) * noise / [1.0, scale]
            low, high = intercept + np.array([-1.0, 1.0]) * critical * se[0]
            lifetime = interval = None
            # A noiseless line through the origin can leave a tiny positive
            # intercept after rounding. Its reciprocal has no useful precision.
            resolution = np.finfo(float).eps * (s[0] / s[-1]) * rates.max()
            if low > resolution and slope >= 0:
                lifetime = float(1 / intercept)
                interval = (float(1 / high), float(1 / low))
        except FloatingPointError as exc:
            raise ValueError("intensity fit exceeds float64 range") from exc

    return OADFIntensityFit(
        secondary_wavelength_nm=wavelength,
        zero_intensity_rate_s_inv=float(intercept),
        slope_cm2_per_j=float(slope),
        zero_intensity_rate_se_s_inv=float(se[0]),
        slope_se_cm2_per_j=float(se[1]),
        lifetime_s=lifetime,
        lifetime_ci95_s=interval,
        residuals_s_inv=tuple(map(float, residuals)),
        chi_squared=chi_squared,
    )
