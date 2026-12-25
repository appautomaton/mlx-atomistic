"""Small synthetic checks for pump-off intensity extrapolation."""

import math

import numpy as np
import pytest

from mlx_atomistic.qc.oadf_inference import fit_oadf_intensity_series


def test_rate_extrapolation_and_independent_holdout():
    # Rates were generated as k = 2000 + I. The central point is never fitted.
    result = fit_oadf_intensity_series(
        [1000, 3000],
        [3000, 5000],
        secondary_wavelength_nm=830,
        rate_standard_errors_s_inv=[10, 20],
    )
    assert result.predict_rate_s_inv(2000) == pytest.approx(4000)
    assert result.predict_rate_s_inv(0) == pytest.approx(2000)
    assert result.lifetime_s == pytest.approx(0.0005)
    # k0 = (3 k1 - k2)/2, assuming independent absolute standard errors.
    se = math.hypot(15, 10)
    assert result.zero_intensity_rate_se_s_inv == pytest.approx(se)
    assert result.slope_se_cm2_per_j == pytest.approx(math.hypot(10, 20) / 2000)
    half = 1.95996398454 * se
    assert result.lifetime_ci95_s == pytest.approx((1 / (2000 + half), 1 / (2000 - half)))
    photon_energy = 6.62607015e-34 * 299792458 / 830e-9
    assert result.effective_depletion_cross_section_cm2 == pytest.approx(
        photon_energy, rel=1e-13, abs=0
    )
    with pytest.raises(ValueError):
        result.predict_rate_s_inv(-1)


def test_absolute_errors_weight_outlier_and_preserve_input_order():
    result = fit_oadf_intensity_series(
        [3, 1, 2],
        [106, 102, 105],
        secondary_wavelength_nm=830,
        rate_standard_errors_s_inv=[1, 1, 2],
    )
    assert result.slope_cm2_per_j == pytest.approx(2)
    assert result.zero_intensity_rate_s_inv == pytest.approx(100 + 1 / 9)
    assert result.zero_intensity_rate_se_s_inv == pytest.approx(math.sqrt(22) / 3)
    assert result.residuals_s_inv == pytest.approx((-1 / 9, -1 / 9, 8 / 9))
    assert result.chi_squared == pytest.approx(2 / 9)


def test_unknown_noise_uses_residual_variance_and_small_sample_interval():
    fit = fit_oadf_intensity_series([1, 2, 3], [102, 105, 106], secondary_wavelength_nm=800)
    k0 = 100 + 1 / 3
    assert fit.chi_squared is None
    assert fit.zero_intensity_rate_s_inv == pytest.approx(k0)
    assert fit.slope_se_cm2_per_j == pytest.approx(1 / math.sqrt(3))
    # One residual degree of freedom gives the Cauchy quantile.
    half = math.tan(0.475 * math.pi) * math.sqrt(14) / 3
    assert fit.lifetime_ci95_s == pytest.approx((1 / (k0 + half), 1 / (k0 - half)))


def test_flat_rate_and_zero_intercept_have_different_limits():
    flat = fit_oadf_intensity_series([1, 2, 3], [20, 20, 20], secondary_wavelength_nm=830)
    assert flat.slope_cm2_per_j == 0.0
    assert flat.lifetime_s == pytest.approx(0.05)
    through_zero = fit_oadf_intensity_series([1, 2, 3], [10, 20, 30], secondary_wavelength_nm=830)
    assert through_zero.lifetime_s is through_zero.lifetime_ci95_s is None


def test_unresolved_intercept_and_negative_slope_keep_diagnostics():
    uncertain = fit_oadf_intensity_series(
        [1, 2], [11, 21], rate_standard_errors_s_inv=[1, 1], secondary_wavelength_nm=830
    )
    assert uncertain.zero_intensity_rate_s_inv == pytest.approx(1)
    assert uncertain.lifetime_s is uncertain.lifetime_ci95_s is None
    decreasing = fit_oadf_intensity_series([1, 2, 3], [10, 9, 8], secondary_wavelength_nm=830)
    assert decreasing.slope_cm2_per_j == pytest.approx(-1)
    assert decreasing.effective_depletion_cross_section_cm2 is None
    assert decreasing.lifetime_s is decreasing.lifetime_ci95_s is None


@pytest.mark.parametrize(
    ("intensity", "rates", "errors"),
    [
        ([1, 1, 1], [2, 3, 4], None),
        ([0, 1, 2], [1, 2, 3], None),
        ([1, 2, 3], [1, 0, 3], None),
        ([1, 2, 3], [1, np.nan, 3], None),
        ([1, 2, 3], [1, 2], None),
        ([1, 2], [2, 3], None),
        ([1, 2], [2, 3], [0, 1]),
        ([1, 2], [2, 3], [1]),
    ],
)
def test_exclude_blanks_and_reject_unidentifiable_fits(intensity, rates, errors):
    with pytest.raises(ValueError):
        fit_oadf_intensity_series(
            intensity, rates, secondary_wavelength_nm=830, rate_standard_errors_s_inv=errors
        )


def test_wls_low_weight_outlier_at_index_zero_preserves_precision_and_order_invariance():
    fit_first = fit_oadf_intensity_series(
        [5.0, 1.0, 2.0, 3.0],
        [1.0e16, 102.0, 104.0, 106.0],
        secondary_wavelength_nm=830,
        rate_standard_errors_s_inv=[1.0e16, 1.0, 1.0, 1.0],
    )
    fit_last = fit_oadf_intensity_series(
        [1.0, 2.0, 3.0, 5.0],
        [102.0, 104.0, 106.0, 1.0e16],
        secondary_wavelength_nm=830,
        rate_standard_errors_s_inv=[1.0, 1.0, 1.0, 1.0e16],
    )
    assert fit_first.zero_intensity_rate_s_inv == pytest.approx(100.0, rel=1e-12, abs=0.0)
    assert fit_first.slope_cm2_per_j == pytest.approx(2.0, rel=1e-12, abs=0.0)
    assert fit_first.zero_intensity_rate_s_inv == pytest.approx(
        fit_last.zero_intensity_rate_s_inv, rel=1e-12, abs=0.0
    )
    assert fit_first.slope_cm2_per_j == pytest.approx(
        fit_last.slope_cm2_per_j, rel=1e-12, abs=0.0
    )
    assert fit_first.lifetime_s == pytest.approx(0.01, rel=1e-12, abs=0.0)
