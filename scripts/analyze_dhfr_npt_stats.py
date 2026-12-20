"""Standalone NPT scalar time-series statistical diagnostics.

Analyzes dense ``trajectory.npz`` archives (MLX or OpenMM layouts from
``scripts/run_dhfr_npt_physical.py``) and generic scalar ``.npz`` or ``.json``
time series using CPU-only NumPy and the Python standard library. It never
imports MLX, OpenMM, Torch, or Metal APIs and never modifies frozen protocols,
thresholds, or input files.

Example usage for historical read-only DHFR runs::

    MLX_ATOMISTIC_DEVICE=cpu uv run --no-sync python scripts/analyze_dhfr_npt_stats.py \
        --seed-dir /path/to/seed-313 \
        --seed-dir /path/to/seed-7 \
        --out-dir results/dhfr-stats-a6f1022
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# Physical constants matching src/mlx_atomistic/units.py and run_dhfr_npt_physical.py.
AVOGADRO = 6.02214076e23
BOLTZMANN_KJ_MOL_K = 0.00831446261815324
BAR_KJ_MOL_ANGSTROM3 = 1e5 * 1e-30 * AVOGADRO / 1e3
CELL_CHANGE_TOL_ANGSTROM = 1e-7
ORTHO_OFF_DIAG_TOL_ANGSTROM = 1e-6
SCALARS_V1_SCHEMA = "mlx-atomistic.dhfr-npt-scalars.v1"

# Diagnostic heuristics only. These are NOT formal pass/fail validation gates.
MIN_ESS_ADEQUATE = 20.0
MIN_HALF_ESS_ADEQUATE = 10.0
MIN_BLOCKS_PLATEAU = 8
MIN_GEWEKE_SEGMENT_SAMPLES = 10
MIN_GEWEKE_SEGMENT_ESS = 5.0
Z_FLAG_THRESHOLD = 2.0
DRIFT_Z_FLAG_THRESHOLD = 3.0

HISTORICAL_OBSERVABLES = (
    "temperature_K",
    "pressure_bar",
    "volume_angstrom3",
    "density_g_cm3",
    "potential_energy_kj_mol",
    "kinetic_energy_kj_mol",
    "total_energy_kj_mol",
    "constraint_error_angstrom",
)

EXTENDED_OBSERVABLES = (
    "lx_angstrom",
    "ly_angstrom",
    "lz_angstrom",
    "aspect_lx_lz",
    "aspect_ly_lz",
    "aspect_lx_ly",
    "volume_angstrom3",
    "density_g_cm3",
    "potential_energy_kj_mol",
    "kinetic_energy_kj_mol",
    "total_energy_kj_mol",
    "temperature_K",
    "pressure_bar",
    "pressure_xx_bar",
    "pressure_yy_bar",
    "pressure_zz_bar",
    "pressure_anisotropy_spread_bar",
    "pressure_off_diag_max_abs_bar",
    "constraint_error_angstrom",
)

KAPPA_T_CAVEAT = (
    "Descriptive apparent kappa_T only. Do NOT certify a solvated protein solution "
    "against bulk-water compressibility because protein partial volume, hydration shells, "
    "barostat sampling, and short-window non-stationarity bias the fluctuation estimate. "
    "Low volume ESS or persistent drift renders this value statistically unreliable."
)

CONFORMATIONAL_EQUILIBRIUM_CAVEAT = (
    "Volume and density equilibration does NOT prove global protein conformational "
    "equilibrium. Thermodynamic scalars alone (volume, density, energy, temperature, "
    "pressure) cannot detect trapped side-chain rotamers, loop rearrangements, or slow "
    "folding transitions. Structural observables across independent trajectories are "
    "required to assess conformational convergence."
)

VELOCITY_CONVENTION_CAVEAT = (
    "MLX saves full-step projected BAOAB velocities while OpenMM saves LangevinMiddle "
    "half-step leapfrog velocities. At finite dt and friction, instantaneous kinetic "
    "energy and temperature means differ systematically between these two definitions "
    "even for identical dynamics. Do NOT interpret raw temperature or kinetic-energy "
    "mean offsets as thermostat bias without matching velocity conventions or computing "
    "configurational temperature."
)

GUARDRAIL_NOTE = (
    "Diagnostic sufficiency indicators only, not formal pass/fail validation thresholds. "
    "No density margin is applied or relaxed, and wide error bars never produce a pass."
)

VELOCITY_CONVENTIONS = {
    "mlx": "Full-step projected BAOAB velocities",
    "openmm": "LangevinMiddle half-step leapfrog velocities",
}

PRESSURE_METHODS = {
    "mlx": "Mean molecular pressure from the analytic virial with cutoff crossing correction",
    "openmm": "Mean of OpenMM anisotropic barostat computeCurrentPressure in bar",
}


def _sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _to_1d_float64(values: Sequence[float] | np.ndarray, *, name: str = "series") -> np.ndarray:
    """Validate and convert an input sequence to a finite 1D float64 array.

    Args:
        values: Input 1D sequence of numeric values.
        name: Label used in error messages.

    Returns:
        Finite 1D NumPy array with dtype float64.

    Raises:
        ValueError: If the array is not 1D, is empty, or contains non-finite values.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _is_effectively_constant(x: np.ndarray) -> bool:
    """Return True when the sample variance is zero up to floating-point underflow."""
    if x.size < 2:
        return True
    centered = x - np.mean(x)
    scale = max(1.0, float(np.max(np.abs(x))))
    return float(np.max(np.abs(centered))) <= 1e-15 * scale


def _wilson_ci(successes: int, trials: int, z: float = 1.959963984540054) -> list[float] | None:
    """Compute the descriptive Wilson score interval for a binomial proportion."""
    if trials <= 0:
        return None
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def _normal_two_sided_p(z_score: float) -> float:
    """Compute a two-sided standard normal p-value using math.erfc."""
    return float(math.erfc(abs(z_score) / math.sqrt(2.0)))


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to a file via a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically serialize a mapping as deterministic JSON."""
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_text(path, text)


def _json_sanitize(value: Any) -> Any:
    """Convert non-JSON values (non-finite floats, NumPy scalars) safely for output."""
    if isinstance(value, Mapping):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_sanitize(value.tolist())
    return value


def compute_acf(
    values: Sequence[float] | np.ndarray,
    *,
    max_lag: int | None = None,
    method: str = "biased",
) -> dict[str, Any]:
    """Compute the sample autocorrelation function via zero-padded FFT.

    The default ``biased`` estimator divides lag-k autocovariance by ``N``,
    which guarantees a positive semi-definite sequence matching Geyer (1992),
    Sokal (1997), and standard MD time-series practice.

    Args:
        values: Finite 1D time series.
        max_lag: Maximum lag to return (inclusive). Defaults to ``N - 1``.
        method: Either ``"biased"`` (``1 / N``) or ``"unbiased"`` (``1 / (N - k)``).

    Returns:
        Dictionary containing ``acf`` values, ``method``, ``n``, ``is_constant``,
        ``lag1_acf``, and ``first_zero_lag``.

    Raises:
        ValueError: If ``method`` or ``max_lag`` is invalid.
    """
    x = _to_1d_float64(values, name="values")
    n = int(x.size)
    if method not in ("biased", "unbiased"):
        raise ValueError(f"unsupported ACF method: {method}")
    limit = n - 1 if max_lag is None else int(max_lag)
    if limit < 0 or limit >= n:
        raise ValueError(f"max_lag must satisfy 0 <= max_lag < {n}, got {limit}")

    if _is_effectively_constant(x):
        return {
            "n": n,
            "method": method,
            "is_constant": True,
            "acf": np.array([1.0], dtype=np.float64),
            "lag1_acf": None,
            "first_zero_lag": None,
        }

    centered = x - np.mean(x)
    nfft = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=nfft)
    raw = np.fft.irfft(spectrum * np.conj(spectrum), n=nfft)[: limit + 1]
    if method == "biased":
        acov = raw / float(n)
    else:
        denom = np.arange(n, n - limit - 1, -1, dtype=np.float64)
        acov = raw / denom
    rho = acov / acov[0]
    rho[0] = 1.0

    non_pos = np.flatnonzero(rho[1:] <= 0.0)
    first_zero = int(non_pos[0] + 1) if non_pos.size else None
    lag1 = float(rho[1]) if limit >= 1 else None
    return {
        "n": n,
        "method": method,
        "is_constant": False,
        "acf": rho,
        "lag1_acf": lag1,
        "first_zero_lag": first_zero,
    }


def geyer_ips(
    acf: Sequence[float] | np.ndarray,
    n: int,
    *,
    sample_std: float | None = None,
) -> dict[str, Any]:
    """Estimate statistical inefficiency and ESS via Geyer's Initial Positive Sequence.

    Forms consecutive lag pairs ``Gamma_m = rho(2m) + rho(2m + 1)`` and stops at
    the first pair with ``Gamma_m <= 0``. Reports both statistical inefficiency
    ``g = 1 + 2 * sum_{k>=1} rho(k)`` and Sokal-convention ``tau_int = g / 2``,
    with ``ess = n / g``. White noise yields ``g = 1.0`` and ``tau_int = 0.5``.

    Args:
        acf: Autocorrelation sequence starting at lag 0 (``acf[0] == 1``).
        n: Number of samples in the original series.
        sample_std: Optional sample standard deviation (ddof=1) for SE of the mean.

    Returns:
        Dictionary of Geyer IPS estimates and truncation diagnostics.
    """
    rho = _to_1d_float64(acf, name="acf")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if rho.size < 2:
        return {
            "estimator": "geyer_ips",
            "statistical_inefficiency_g": None,
            "statistical_inefficiency_g_raw": None,
            "sokal_tau_int": None,
            "ess": None,
            "cutoff_lag": 0,
            "num_pairs_summed": 0,
            "truncated_at_end": True,
            "se_mean": None,
            "available": False,
            "reason": "acf_too_short",
        }

    pair_sum = 0.0
    m = 0
    truncated = True
    while 2 * m + 1 < rho.size:
        gamma_m = float(rho[2 * m] + rho[2 * m + 1])
        if gamma_m <= 0.0:
            truncated = False
            break
        pair_sum += gamma_m
        m += 1

    g_raw = -1.0 + 2.0 * pair_sum
    g = max(1.0, g_raw)
    ess = float(n) / g
    cutoff_lag = 2 * m - 1 if m > 0 else 0
    se_mean = None if sample_std is None else float(sample_std) / math.sqrt(ess)
    return {
        "estimator": "geyer_ips",
        "statistical_inefficiency_g": float(g),
        "statistical_inefficiency_g_raw": float(g_raw),
        "sokal_tau_int": float(0.5 * g),
        "ess": float(ess),
        "cutoff_lag": int(cutoff_lag),
        "num_pairs_summed": int(m),
        "truncated_at_end": bool(truncated),
        "se_mean": se_mean,
        "available": True,
        "reason": None,
    }


def sokal_tau_int(
    acf: Sequence[float] | np.ndarray,
    n: int,
    *,
    c: float = 5.0,
    sample_std: float | None = None,
) -> dict[str, Any]:
    """Estimate integrated autocorrelation time via Sokal's automatic windowing.

    Accumulates ``tau_int(M) = 0.5 + sum_{k=1}^{M} rho(k)`` until
    ``M >= c * max(0.5, tau_int(M))``. Reports both Sokal-convention
    ``sokal_tau_int`` (white-noise baseline 0.5) and statistical inefficiency
    ``statistical_inefficiency_g = 2 * sokal_tau_int`` (white-noise baseline 1.0).

    Args:
        acf: Autocorrelation sequence starting at lag 0 (``acf[0] == 1``).
        n: Number of samples in the original series.
        c: Windowing constant (standard Sokal default is 5.0).
        sample_std: Optional sample standard deviation (ddof=1) for SE of the mean.

    Returns:
        Dictionary of Sokal estimates and window-convergence diagnostics.
    """
    rho = _to_1d_float64(acf, name="acf")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if c <= 0.0:
        raise ValueError(f"c must be positive, got {c}")
    if rho.size < 2:
        return {
            "estimator": "sokal_auto_window",
            "c_window": float(c),
            "sokal_tau_int": None,
            "sokal_tau_int_raw": None,
            "statistical_inefficiency_g": None,
            "ess": None,
            "cutoff_lag": 0,
            "window_converged": False,
            "se_mean": None,
            "available": False,
            "reason": "acf_too_short",
        }

    tau_raw = 0.5
    converged = False
    cutoff_lag = int(rho.size - 1)
    for lag in range(1, rho.size):
        tau_raw += float(rho[lag])
        tau_clamped = max(0.5, tau_raw)
        if lag >= c * tau_clamped:
            converged = True
            cutoff_lag = lag
            break

    tau = max(0.5, tau_raw)
    g = 2.0 * tau
    ess = float(n) / g
    se_mean = None if sample_std is None else float(sample_std) / math.sqrt(ess)
    return {
        "estimator": "sokal_auto_window",
        "c_window": float(c),
        "sokal_tau_int": float(tau),
        "sokal_tau_int_raw": float(tau_raw),
        "statistical_inefficiency_g": float(g),
        "ess": float(ess),
        "cutoff_lag": int(cutoff_lag),
        "window_converged": bool(converged),
        "se_mean": se_mean,
        "available": True,
        "reason": None,
    }


def flyvbjerg_petersen_blocking(
    values: Sequence[float] | np.ndarray,
    *,
    min_blocks: int = 4,
    min_plateau_blocks: int = MIN_BLOCKS_PLATEAU,
) -> dict[str, Any]:
    """Compute Flyvbjerg-Petersen iterative pairwise blocking SE estimates.

    At level ``k``, adjacent pairs are averaged into blocks of size ``2**k``
    (dropping one trailing element whenever a level has odd length). A plateau
    is reported only when two consecutive levels with at least
    ``min_plateau_blocks`` blocks agree within their combined Flyvbjerg-Petersen
    error bar ``sqrt(sigma_k^2 + sigma_{k+1}^2)``.

    Args:
        values: Finite 1D time series.
        min_blocks: Minimum number of blocks required to emit a transform level.
        min_plateau_blocks: Minimum block count required to declare a plateau.

    Returns:
        Dictionary containing blocking levels, plateau diagnostics, and SE bounds.
    """
    x = _to_1d_float64(values, name="values")
    if min_blocks < 2:
        raise ValueError(f"min_blocks must be >= 2, got {min_blocks}")
    if min_plateau_blocks < min_blocks:
        raise ValueError("min_plateau_blocks must be >= min_blocks")

    if _is_effectively_constant(x):
        return {
            "available": False,
            "reason": "constant_or_too_short",
            "n_samples": int(x.size),
            "levels": [],
            "plateau_observed": False,
            "plateau_level": None,
            "plateau_block_size": None,
            "plateau_n_blocks": None,
            "plateau_se": None,
            "max_level_se": None,
            "max_level_block_size": None,
            "max_level_n_blocks": None,
            "se_lower_bound": None,
            "monotonic_growth_tail": False,
            "status": "insufficient_constant_or_too_short",
        }

    levels: list[dict[str, Any]] = []
    current = x.copy()
    level = 0
    se0 = float(np.std(current, ddof=1) / math.sqrt(current.size))
    dropped_total = 0

    while current.size >= min_blocks:
        n_blocks = int(current.size)
        block_size = 1 << level
        std_b = float(np.std(current, ddof=1))
        se_b = std_b / math.sqrt(n_blocks)
        se_err = se_b / math.sqrt(2.0 * (n_blocks - 1))
        implied_g = (se_b / se0) ** 2 if se0 > 0.0 else None
        levels.append(
            {
                "level": level,
                "block_size": block_size,
                "n_blocks": n_blocks,
                "dropped_tail_points": dropped_total,
                "se_mean": se_b,
                "se_uncertainty": se_err,
                "implied_g": implied_g,
            }
        )
        next_pairs = current.size // 2
        if next_pairs < min_blocks:
            break
        if current.size % 2 == 1:
            dropped_total += block_size
        trimmed = current[: 2 * next_pairs]
        current = 0.5 * (trimmed[0::2] + trimmed[1::2])
        level += 1

    if not levels:
        return {
            "available": False,
            "reason": "insufficient_samples",
            "n_samples": int(x.size),
            "levels": [],
            "plateau_observed": False,
            "plateau_level": None,
            "plateau_block_size": None,
            "plateau_n_blocks": None,
            "plateau_se": None,
            "max_level_se": None,
            "max_level_block_size": None,
            "max_level_n_blocks": None,
            "se_lower_bound": None,
            "monotonic_growth_tail": False,
            "status": "insufficient_blocks",
        }

    # Check if the top two reliable levels (or final three levels) are still rising.
    reliable_levels = [lvl for lvl in levels if lvl["n_blocks"] >= min_plateau_blocks]
    plateau_level = None
    for idx in range(len(reliable_levels) - 1):
        cur = reliable_levels[idx]
        nxt = reliable_levels[idx + 1]
        combined_err = math.hypot(cur["se_uncertainty"], nxt["se_uncertainty"])
        if abs(nxt["se_mean"] - cur["se_mean"]) <= combined_err:
            # Guard against a still-rising tail using each later level's own FP uncertainty.
            tail_consistent = all(
                (item["se_mean"] - cur["se_mean"])
                <= 2.5 * math.hypot(cur["se_uncertainty"], item["se_uncertainty"])
                for item in reliable_levels[idx + 1 :]
            )
            if tail_consistent:
                plateau_level = cur
                break

    max_lvl = max(levels, key=lambda item: item["se_mean"])
    # Monotonic tail growth over the last 3 levels flags drift or unresolved correlation.
    monotonic_tail = False
    if len(levels) >= 3:
        tail = levels[-3:]
        monotonic_tail = (
            tail[2]["se_mean"] > tail[1]["se_mean"] > tail[0]["se_mean"]
            and (tail[2]["se_mean"] - tail[0]["se_mean"])
            > math.hypot(tail[2]["se_uncertainty"], tail[0]["se_uncertainty"])
        )
    if monotonic_tail:
        plateau_level = None

    if plateau_level is not None:
        status = "plateau_observed"
    elif len(reliable_levels) < 2:
        status = "insufficient_blocks"
    elif monotonic_tail:
        status = "no_plateau_se_still_rising"
    else:
        status = "no_plateau_observed"

    return {
        "available": True,
        "reason": None,
        "n_samples": int(x.size),
        "levels": levels,
        "min_plateau_blocks": int(min_plateau_blocks),
        "plateau_observed": plateau_level is not None,
        "plateau_level": None if plateau_level is None else plateau_level["level"],
        "plateau_block_size": None if plateau_level is None else plateau_level["block_size"],
        "plateau_n_blocks": None if plateau_level is None else plateau_level["n_blocks"],
        "plateau_se": None if plateau_level is None else plateau_level["se_mean"],
        "max_level_se": max_lvl["se_mean"],
        "max_level_block_size": max_lvl["block_size"],
        "max_level_n_blocks": max_lvl["n_blocks"],
        "se_lower_bound": max_lvl["se_mean"],
        "monotonic_growth_tail": bool(monotonic_tail),
        "status": status,
    }


def _block_means(x: np.ndarray, n_blocks: int) -> np.ndarray:
    """Split a 1D array into ``n_blocks`` contiguous chunks and return their means."""
    return np.asarray([float(np.mean(chunk)) for chunk in np.array_split(x, n_blocks)], float)


def compute_linear_drift(
    values: Sequence[float] | np.ndarray,
    time_axis: Sequence[float] | np.ndarray | None = None,
    *,
    time_unit: str = "ps",
    n_slope_blocks: int = 8,
) -> dict[str, Any]:
    """Fit OLS linear drift and estimate autocorrelation-adjusted slope SE.

    Reports the naive OLS slope SE alongside a residual Geyer-IPS adjusted SE
    and an optional block-mean OLS slope SE so correlated fluctuations are not
    mistaken for deterministic drift.

    Args:
        values: Finite 1D observable series.
        time_axis: Optional 1D monotonic time values matching ``values``.
        time_unit: Label for the horizontal axis units.
        n_slope_blocks: Target number of contiguous blocks for block-mean OLS.

    Returns:
        Dictionary with OLS slope, fitted span change, z-scores, and drift status.
    """
    y = _to_1d_float64(values, name="values")
    n = int(y.size)
    if time_axis is None:
        t = np.arange(n, dtype=np.float64)
        axis_unit = "samples"
    else:
        t = _to_1d_float64(time_axis, name="time_axis")
        if t.size != n:
            raise ValueError(f"time_axis length {t.size} != values length {n}")
        axis_unit = time_unit

    if n < 3 or _is_effectively_constant(t):
        return {
            "available": False,
            "reason": "insufficient_samples_or_constant_time",
            "time_unit": axis_unit,
            "drift_status": "inconclusive_insufficient_data",
        }
    if _is_effectively_constant(y):
        return {
            "available": True,
            "reason": None,
            "time_unit": axis_unit,
            "slope": 0.0,
            "intercept": float(y[0]),
            "r_squared": 0.0,
            "fitted_delta": 0.0,
            "time_span": float(t[-1] - t[0]),
            "naive_se_slope": 0.0,
            "naive_z": None,
            "residual_g_geyer_ips": None,
            "residual_ess_geyer_ips": None,
            "residual_truncated_at_end": None,
            "autocorr_adjusted_se_slope": None,
            "autocorr_adjusted_z": None,
            "block_slope_se": None,
            "block_slope_z": None,
            "block_slope_n_blocks": 0,
            "normal_approx_reliable": False,
            "approx_two_sided_p_normal": None,
            "drift_status": "inconclusive_constant_series",
        }

    t_mean = float(np.mean(t))
    y_mean = float(np.mean(y))
    dt = t - t_mean
    dy = y - y_mean
    sxx = float(np.dot(dt, dt))
    syy = float(np.dot(dy, dy))
    slope = float(np.dot(dt, dy) / sxx)
    intercept = y_mean - slope * t_mean
    residuals = y - (intercept + slope * t)
    rss = float(np.dot(residuals, residuals))
    r_squared = float(max(0.0, min(1.0, 1.0 - rss / syy))) if syy > 0.0 else 0.0
    time_span = float(t[-1] - t[0])
    fitted_delta = slope * time_span

    if rss <= 1e-30 * max(1.0, syy):
        return {
            "available": True,
            "reason": None,
            "time_unit": axis_unit,
            "slope": slope,
            "intercept": intercept,
            "r_squared": 1.0,
            "fitted_delta": fitted_delta,
            "time_span": time_span,
            "naive_se_slope": 0.0,
            "naive_z": math.copysign(math.inf, slope) if slope != 0.0 else 0.0,
            "residual_g_geyer_ips": 1.0,
            "residual_ess_geyer_ips": float(n),
            "residual_truncated_at_end": False,
            "autocorr_adjusted_se_slope": 0.0,
            "autocorr_adjusted_z": math.copysign(math.inf, slope) if slope != 0.0 else 0.0,
            "block_slope_se": 0.0,
            "block_slope_z": math.copysign(math.inf, slope) if slope != 0.0 else 0.0,
            "block_slope_n_blocks": min(n_slope_blocks, n),
            "normal_approx_reliable": False,
            "approx_two_sided_p_normal": 0.0 if slope != 0.0 else 1.0,
            "drift_status": "drift_detected" if slope != 0.0 else "no_clear_drift_observed",
        }

    se_naive = math.sqrt((rss / (n - 2)) / sxx)
    naive_z = slope / se_naive

    res_acf = compute_acf(residuals, method="biased")
    res_geyer = geyer_ips(res_acf["acf"], n) if not res_acf["is_constant"] else None
    has_res_geyer = bool(res_geyer and res_geyer["available"])
    g_res = res_geyer["statistical_inefficiency_g"] if has_res_geyer else None
    ess_res = res_geyer["ess"] if has_res_geyer else None
    trunc_res = res_geyer["truncated_at_end"] if has_res_geyer else None
    se_adj = se_naive * math.sqrt(g_res) if g_res is not None else None
    z_adj = slope / se_adj if se_adj is not None and se_adj > 0.0 else None

    # Block-mean OLS provides a complementary check when enough blocks exist.
    b_count = min(n_slope_blocks, n // 4)
    block_slope_se = None
    block_slope_z = None
    if b_count >= 4:
        tb = _block_means(t, b_count)
        yb = _block_means(y, b_count)
        dtb = tb - np.mean(tb)
        sxx_b = float(np.dot(dtb, dtb))
        if sxx_b > 0.0:
            slope_b = float(np.dot(dtb, yb - np.mean(yb)) / sxx_b)
            res_b = yb - (np.mean(yb) + slope_b * dtb)
            rss_b = float(np.dot(res_b, res_b))
            if rss_b > 0.0:
                block_slope_se = math.sqrt((rss_b / (b_count - 2)) / sxx_b)
                block_slope_z = slope_b / block_slope_se
    else:
        b_count = 0

    normal_reliable = bool(
        ess_res is not None and ess_res >= MIN_ESS_ADEQUATE and not trunc_res
    )
    approx_p = (
        _normal_two_sided_p(z_adj)
        if z_adj is not None and normal_reliable
        else None
    )

    if (z_adj is not None and abs(z_adj) >= DRIFT_Z_FLAG_THRESHOLD) or (
        block_slope_z is not None and abs(block_slope_z) >= DRIFT_Z_FLAG_THRESHOLD + 0.5
    ):
        drift_status = "drift_detected"
    elif not normal_reliable:
        drift_status = "inconclusive_low_ess_or_short_window"
    else:
        drift_status = "no_clear_drift_observed"

    return {
        "available": True,
        "reason": None,
        "time_unit": axis_unit,
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
        "fitted_delta": fitted_delta,
        "time_span": time_span,
        "naive_se_slope": se_naive,
        "naive_z": naive_z,
        "residual_g_geyer_ips": g_res,
        "residual_ess_geyer_ips": ess_res,
        "residual_truncated_at_end": trunc_res,
        "autocorr_adjusted_se_slope": se_adj,
        "autocorr_adjusted_z": z_adj,
        "block_slope_se": block_slope_se,
        "block_slope_z": block_slope_z,
        "block_slope_n_blocks": int(b_count),
        "normal_approx_reliable": normal_reliable,
        "approx_two_sided_p_normal": approx_p,
        "drift_status": drift_status,
    }


def _pooled_within_half_geyer(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    """Estimate pooled within-half statistical inefficiency via Geyer IPS."""
    n1, n2 = int(first.size), int(second.size)
    acf1 = compute_acf(first, method="biased")
    acf2 = compute_acf(second, method="biased")
    if acf1["is_constant"] and acf2["is_constant"]:
        return {
            "g": None,
            "sokal_tau_int": None,
            "half_ess_min": None,
            "truncated_at_end": True,
            "available": False,
        }
    if acf1["is_constant"]:
        rho_pool = acf2["acf"]
    elif acf2["is_constant"]:
        rho_pool = acf1["acf"]
    else:
        common = min(acf1["acf"].size, acf2["acf"].size)
        rho_pool = (n1 * acf1["acf"][:common] + n2 * acf2["acf"][:common]) / float(n1 + n2)
        rho_pool[0] = 1.0
    res = geyer_ips(rho_pool, min(n1, n2))
    return {
        "g": res["statistical_inefficiency_g"],
        "sokal_tau_int": res["sokal_tau_int"],
        "half_ess_min": res["ess"],
        "truncated_at_end": res["truncated_at_end"],
        "available": res["available"],
    }


def compute_half_window_comparison(
    values: Sequence[float] | np.ndarray,
    *,
    full_geyer_g: float | None = None,
    full_sokal_g: float | None = None,
    target_blocks_per_half: int = 4,
) -> dict[str, Any]:
    """Compare second half minus first half with block and autocorrelation SE z-scores.

    Uses ``np.array_split(values, 2)`` to match ``run_dhfr_npt_physical.py``.
    Reports three complementary SEs: within-half Geyer IPS (not blinded by a
    step shift between halves), full-series Geyer IPS / Sokal, and contiguous
    sub-block SEs within each half.

    Args:
        values: Finite 1D time series.
        full_geyer_g: Optional full-series Geyer IPS statistical inefficiency.
        full_sokal_g: Optional full-series Sokal statistical inefficiency.
        target_blocks_per_half: Desired number of sub-blocks per half.

    Returns:
        Dictionary of half-window means, difference, SE estimates, and z-scores.
    """
    x = _to_1d_float64(values, name="values")
    if x.size < 4:
        return {
            "available": False,
            "reason": "insufficient_samples",
            "status": "inconclusive_insufficient_samples",
        }
    first, second = np.array_split(x, 2)
    n1, n2 = int(first.size), int(second.size)
    m1, m2 = float(np.mean(first)), float(np.mean(second))
    diff = m2 - m1

    v1 = float(np.var(first, ddof=1))
    v2 = float(np.var(second, ddof=1))
    welch_var = v1 / n1 + v2 / n2
    se_naive = math.sqrt(welch_var)
    z_naive = diff / se_naive if se_naive > 0.0 else None

    if _is_effectively_constant(x):
        return {
            "available": True,
            "reason": None,
            "first_half_n": n1,
            "second_half_n": n2,
            "first_half_mean": m1,
            "second_half_mean": m2,
            "second_minus_first_half_mean": 0.0,
            "se_diff_naive": 0.0,
            "z_naive": None,
            "se_diff_within_half_geyer": None,
            "z_within_half_geyer": None,
            "within_half_g_geyer_ips": None,
            "within_half_ess_min": None,
            "se_diff_full_geyer": None,
            "z_full_geyer": None,
            "se_diff_full_sokal": None,
            "z_full_sokal": None,
            "blocks_per_half": 0,
            "block_size_per_half_approx": None,
            "se_diff_block": None,
            "z_block": None,
            "block_se_reliable": False,
            "status": "inconclusive_constant_series",
        }

    within = _pooled_within_half_geyer(first, second)
    if within["available"] and within["g"] is not None:
        se_within = math.sqrt(within["g"] * welch_var)
        z_within = (
            diff / se_within
            if se_within > 0.0
            else (math.copysign(math.inf, diff) if diff != 0.0 else 0.0)
        )
    else:
        se_within = None
        z_within = None

    se_full_geyer = math.sqrt(full_geyer_g * welch_var) if full_geyer_g is not None else None
    z_full_geyer = diff / se_full_geyer if se_full_geyer and se_full_geyer > 0.0 else None

    se_full_sokal = math.sqrt(full_sokal_g * welch_var) if full_sokal_g is not None else None
    z_full_sokal = diff / se_full_sokal if se_full_sokal and se_full_sokal > 0.0 else None

    b_half = min(target_blocks_per_half, n1 // 2, n2 // 2)
    se_block = None
    z_block = None
    block_size_approx = None
    block_reliable = False
    if b_half >= 2:
        bm1 = _block_means(first, b_half)
        bm2 = _block_means(second, b_half)
        se1_b = float(np.std(bm1, ddof=1) / math.sqrt(b_half))
        se2_b = float(np.std(bm2, ddof=1) / math.sqrt(b_half))
        se_block = math.hypot(se1_b, se2_b)
        if se_block > 0.0:
            z_block = diff / se_block
        elif diff != 0.0:
            z_block = math.copysign(math.inf, diff)
        else:
            z_block = 0.0
        block_size_approx = float(min(n1, n2) / b_half)
        tau_within = within["sokal_tau_int"]
        if (
            b_half >= 4
            and tau_within is not None
            and not within["truncated_at_end"]
            and block_size_approx >= 2.0 * max(1.0, tau_within)
        ):
            block_reliable = True

    half_ess = within["half_ess_min"]
    if (
        (z_within is not None and abs(z_within) >= DRIFT_Z_FLAG_THRESHOLD)
        or (z_block is not None and block_reliable and abs(z_block) >= DRIFT_Z_FLAG_THRESHOLD)
    ):
        status = "half_shift_detected"
    elif (
        half_ess is None
        or half_ess < MIN_HALF_ESS_ADEQUATE
        or within["truncated_at_end"]
    ):
        status = "inconclusive_low_half_ess"
    elif z_within is not None and abs(z_within) >= Z_FLAG_THRESHOLD:
        status = "marginal_half_shift"
    else:
        status = "no_clear_half_shift_observed"

    return {
        "available": True,
        "reason": None,
        "first_half_n": n1,
        "second_half_n": n2,
        "first_half_mean": m1,
        "second_half_mean": m2,
        "second_minus_first_half_mean": diff,
        "se_diff_naive": se_naive,
        "z_naive": z_naive,
        "se_diff_within_half_geyer": se_within,
        "z_within_half_geyer": z_within,
        "within_half_g_geyer_ips": within["g"],
        "within_half_ess_min": half_ess,
        "within_half_truncated_at_end": within["truncated_at_end"],
        "se_diff_full_geyer": se_full_geyer,
        "z_full_geyer": z_full_geyer,
        "se_diff_full_sokal": se_full_sokal,
        "z_full_sokal": z_full_sokal,
        "blocks_per_half": int(b_half if b_half >= 2 else 0),
        "block_size_per_half_approx": block_size_approx,
        "se_diff_block": se_block,
        "z_block": z_block,
        "block_se_reliable": bool(block_reliable),
        "status": status,
    }


def compute_geweke(
    values: Sequence[float] | np.ndarray,
    *,
    first_frac: float = 0.1,
    last_frac: float = 0.5,
) -> dict[str, Any]:
    """Compute the Geweke (1992) two-window convergence z-score.

    Compares the mean of the first ``first_frac`` fraction against the mean of
    the last ``last_frac`` fraction using spectral density at frequency zero
    estimated via Geyer IPS within each segment.

    Args:
        values: Finite 1D time series.
        first_frac: Leading window fraction in ``(0, 0.5)``.
        last_frac: Trailing window fraction in ``(0, 0.5]``.

    Returns:
        Dictionary with segment lengths, ESS, Geweke z-score, and reliability flags.
    """
    x = _to_1d_float64(values, name="values")
    if not (0.0 < first_frac < 0.5) or not (0.0 < last_frac <= 0.5):
        raise ValueError("require 0 < first_frac < 0.5 and 0 < last_frac <= 0.5")
    if first_frac + last_frac >= 1.0:
        raise ValueError("first_frac + last_frac must be < 1.0")

    n = int(x.size)
    na = int(round(n * first_frac))
    nb = int(round(n * last_frac))
    if na < 4 or nb < 4 or na + nb > n:
        return {
            "available": False,
            "reason": "insufficient_segment_samples",
            "first_frac": first_frac,
            "last_frac": last_frac,
            "n_first": na,
            "n_last": nb,
            "reliable": False,
            "status": "inconclusive_insufficient_samples",
        }

    seg_a = x[:na]
    seg_b = x[n - nb :]
    mean_a, mean_b = float(np.mean(seg_a)), float(np.mean(seg_b))
    diff = mean_a - mean_b
    var_a = float(np.var(seg_a, ddof=1))
    var_b = float(np.var(seg_b, ddof=1))
    se_naive = math.sqrt(var_a / na + var_b / nb)
    z_naive = diff / se_naive if se_naive > 0.0 else None

    if _is_effectively_constant(x):
        return {
            "available": True,
            "reason": None,
            "first_frac": first_frac,
            "last_frac": last_frac,
            "n_first": na,
            "n_last": nb,
            "mean_first": mean_a,
            "mean_last": mean_b,
            "diff_first_minus_last": 0.0,
            "ess_first": None,
            "ess_last": None,
            "g_first": None,
            "g_last": None,
            "se_naive": 0.0,
            "z_naive": None,
            "se_spectral": None,
            "z_score": None,
            "reliable": False,
            "status": "inconclusive_constant_series",
        }

    def _seg_spec(seg: np.ndarray, var: float) -> tuple[float, float, float, bool]:
        if _is_effectively_constant(seg):
            return 0.0, 1.0, float(seg.size), False
        acf = compute_acf(seg, method="biased")
        g_info = geyer_ips(acf["acf"], int(seg.size))
        g_val = g_info["statistical_inefficiency_g"]
        ess_val = g_info["ess"]
        return var * g_val, g_val, ess_val, bool(g_info["truncated_at_end"])

    s0_a, g_a, ess_a, trunc_a = _seg_spec(seg_a, var_a)
    s0_b, g_b, ess_b, trunc_b = _seg_spec(seg_b, var_b)
    se_spec = math.sqrt(s0_a / na + s0_b / nb)
    if se_spec > 0.0:
        z_spec = diff / se_spec
    elif diff != 0.0:
        z_spec = math.copysign(math.inf, diff)
    else:
        z_spec = 0.0

    reliable = bool(
        na >= MIN_GEWEKE_SEGMENT_SAMPLES
        and nb >= MIN_GEWEKE_SEGMENT_SAMPLES
        and ess_a >= MIN_GEWEKE_SEGMENT_ESS
        and ess_b >= MIN_GEWEKE_SEGMENT_ESS
        and not trunc_a
        and not trunc_b
    )

    if abs(z_spec) >= DRIFT_Z_FLAG_THRESHOLD:
        status = "nonstationary_flagged"
    elif not reliable:
        status = "inconclusive_low_segment_ess"
    elif abs(z_spec) >= Z_FLAG_THRESHOLD:
        status = "marginal_difference"
    else:
        status = "no_clear_shift_observed"

    return {
        "available": True,
        "reason": None,
        "first_frac": first_frac,
        "last_frac": last_frac,
        "n_first": na,
        "n_last": nb,
        "mean_first": mean_a,
        "mean_last": mean_b,
        "diff_first_minus_last": diff,
        "ess_first": ess_a,
        "ess_last": ess_b,
        "g_first": g_a,
        "g_last": g_b,
        "truncated_first": trunc_a,
        "truncated_last": trunc_b,
        "se_naive": se_naive,
        "z_naive": z_naive,
        "se_spectral": se_spec,
        "z_score": z_spec,
        "reliable": reliable,
        "status": status,
    }


def compute_mser(
    values: Sequence[float] | np.ndarray,
    *,
    batch_size: int = 1,
    max_discard_frac: float = 0.75,
    min_tail_batches: int = 8,
    steps: Sequence[int] | np.ndarray | None = None,
    time_ps: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute MSER (batch_size=1) or MSER-b (e.g. batch_size=5) truncation point.

    Minimizes ``MSER(d) = sum_{i=d}^{K-1} (y_i - mean(y_{d:K}))^2 / (K - d)^2``
    over candidate batch truncation indices ``d`` while keeping at least
    ``min_tail_batches`` and ``ceil((1 - max_discard_frac) * K)`` tail batches.

    Args:
        values: Finite 1D time series.
        batch_size: Non-overlapping batch size (1 for raw MSER, 5 for MSER-5).
        max_discard_frac: Maximum allowed discarded fraction of batches.
        min_tail_batches: Minimum retained batches at the upper search bound.
        steps: Optional step array aligned with ``values``.
        time_ps: Optional time array in picoseconds aligned with ``values``.

    Returns:
        Dictionary with optimal discard index, step, time, MSER ratio, and boundary flag.
    """
    x = _to_1d_float64(values, name="values")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not (0.1 <= max_discard_frac < 1.0):
        raise ValueError(f"max_discard_frac must be in [0.1, 1.0), got {max_discard_frac}")

    n = int(x.size)
    k = n // batch_size
    dropped_tail = n - k * batch_size
    if k < min_tail_batches + 2:
        return {
            "available": False,
            "reason": "insufficient_batches",
            "batch_size": int(batch_size),
            "n_samples": n,
            "n_batches": int(k),
            "dropped_tail_samples": int(dropped_tail),
        }

    batched = (
        x if batch_size == 1 else x[: k * batch_size].reshape(k, batch_size).mean(axis=1)
    )

    if _is_effectively_constant(batched):
        return {
            "available": False,
            "reason": "constant_series",
            "batch_size": int(batch_size),
            "n_samples": n,
            "n_batches": int(k),
            "dropped_tail_samples": int(dropped_tail),
        }

    min_tail = max(min_tail_batches, int(math.ceil((1.0 - max_discard_frac) * k)))
    max_d = k - min_tail
    if max_d < 1:
        return {
            "available": False,
            "reason": "search_range_empty",
            "batch_size": int(batch_size),
            "n_samples": n,
            "n_batches": int(k),
            "dropped_tail_samples": int(dropped_tail),
        }

    # Exact reverse cumulative computation avoids O(K^2) passes and catastrophic cancellation
    # by centering once before computing tail sums and sums of squares.
    shifted = batched - float(np.mean(batched))
    rev = shifted[::-1]
    csum = np.cumsum(rev)
    csq = np.cumsum(rev * rev)
    counts = np.arange(1, k + 1, dtype=np.float64)
    tail_sse = np.maximum(0.0, csq - (csum * csum) / counts)
    mser_all = (tail_sse / (counts * counts))[::-1]
    search = mser_all[: max_d + 1]
    opt_b = int(np.argmin(search))
    opt_idx = opt_b * batch_size
    mser_zero = float(mser_all[0])
    mser_opt = float(mser_all[opt_b])
    reduction = mser_opt / mser_zero if mser_zero > 0.0 else None

    discard_step = None
    if steps is not None:
        step_arr = np.asarray(steps)
        if step_arr.size == n:
            discard_step = int(step_arr[opt_idx])
    discard_time = None
    if time_ps is not None:
        time_arr = np.asarray(time_ps, dtype=np.float64)
        if time_arr.size == n:
            discard_time = float(time_arr[opt_idx])

    return {
        "available": True,
        "reason": None,
        "batch_size": int(batch_size),
        "n_samples": n,
        "n_batches": int(k),
        "dropped_tail_samples": int(dropped_tail),
        "max_discard_batch": int(max_d),
        "discard_batch_index": opt_b,
        "discard_index": int(opt_idx),
        "discard_fraction": float(opt_idx / n),
        "discard_step": discard_step,
        "discard_time_ps": discard_time,
        "mser_at_zero": mser_zero,
        "mser_at_opt": mser_opt,
        "reduction_ratio": reduction,
        "at_search_boundary": bool(opt_b >= max_d - 1),
    }


def compute_apparent_kappa_t(
    volume_angstrom3: Sequence[float] | np.ndarray,
    *,
    temperature_K: float,
    volume_ess_geyer_ips: float | None = None,
    time_ps: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute descriptive apparent isothermal compressibility from volume fluctuations.

    Uses ``kappa_T = Var(V) / (k_B * T * mean(V))`` converted to ``bar^-1`` and
    ``GPa^-1``. Also reports a linearly detrended fluctuation value to expose how
    much apparent compressibility stems from secular drift.

    Args:
        volume_angstrom3: Finite 1D box volume series in cubic angstroms.
        temperature_K: Reference or mean temperature in kelvin.
        volume_ess_geyer_ips: Optional Geyer IPS effective sample size for volume.
        time_ps: Optional aligned time axis in picoseconds for detrended estimate.

    Returns:
        Dictionary with apparent ``kappa_T`` and mandatory bulk-water caveat.
    """
    vol = _to_1d_float64(volume_angstrom3, name="volume_angstrom3")
    if temperature_K <= 0.0:
        raise ValueError(f"temperature_K must be positive, got {temperature_K}")
    if vol.size < 2 or float(np.mean(vol)) <= 0.0:
        return {
            "available": False,
            "reason": "insufficient_or_nonpositive_volume",
            "caveat": KAPPA_T_CAVEAT,
            "do_not_certify_against_bulk_water": True,
        }

    mean_v = float(np.mean(vol))
    var_v = float(np.var(vol, ddof=1))
    kbt = BOLTZMANN_KJ_MOL_K * float(temperature_K)
    kappa_bar_inv = (var_v / (kbt * mean_v)) * BAR_KJ_MOL_ANGSTROM3

    # Linearly detrended residual variance exposes drift inflation descriptively.
    t = np.arange(vol.size, dtype=np.float64) if time_ps is None else _to_1d_float64(time_ps)
    kappa_detrended_bar_inv = None
    if t.size == vol.size and vol.size >= 3 and not _is_effectively_constant(t):
        dt = t - np.mean(t)
        slope = float(np.dot(dt, vol - mean_v) / np.dot(dt, dt))
        resid = vol - (mean_v + slope * dt)
        var_resid = float(np.sum(resid * resid) / (vol.size - 2))
        kappa_detrended_bar_inv = (var_resid / (kbt * mean_v)) * BAR_KJ_MOL_ANGSTROM3

    rel_se_gaussian = None
    if volume_ess_geyer_ips is not None and volume_ess_geyer_ips > 0.0:
        rel_se_gaussian = math.sqrt(2.0 / volume_ess_geyer_ips)

    return {
        "available": True,
        "reason": None,
        "temperature_used_K": float(temperature_K),
        "mean_volume_angstrom3": mean_v,
        "variance_volume_angstrom6": var_v,
        "apparent_kappa_T_bar_inv": float(kappa_bar_inv),
        "apparent_kappa_T_gpa_inv": float(kappa_bar_inv * 1e4),
        "detrended_apparent_kappa_T_bar_inv": kappa_detrended_bar_inv,
        "detrended_apparent_kappa_T_gpa_inv": (
            None if kappa_detrended_bar_inv is None else float(kappa_detrended_bar_inv * 1e4)
        ),
        "volume_ess_geyer_ips": volume_ess_geyer_ips,
        "approx_relative_se_gaussian_note": rel_se_gaussian,
        "reliable_estimate": bool(
            volume_ess_geyer_ips is not None and volume_ess_geyer_ips >= 50.0
        ),
        "do_not_certify_against_bulk_water": True,
        "caveat": KAPPA_T_CAVEAT,
    }


def analyze_scalar_series(
    values: Sequence[float] | np.ndarray,
    *,
    time_ps: Sequence[float] | np.ndarray | None = None,
    steps: Sequence[int] | np.ndarray | None = None,
    min_blocks: int = 4,
    sokal_c: float = 5.0,
    mser_batch: int = 5,
    geweke_first: float = 0.1,
    geweke_last: float = 0.5,
    block_target_per_half: int = 4,
    max_acf_lags_saved: int = 40,
) -> dict[str, Any]:
    """Run the full diagnostic suite on a single 1D scalar time series.

    Args:
        values: Finite 1D numeric series.
        time_ps: Optional aligned time axis in picoseconds.
        steps: Optional aligned integer MD step axis.
        min_blocks: Minimum block count for Flyvbjerg-Petersen levels.
        sokal_c: Windowing multiplier for Sokal automatic windowing.
        mser_batch: Batch size for batched MSER (default 5 for MSER-5).
        geweke_first: Leading window fraction for Geweke z-score.
        geweke_last: Trailing window fraction for Geweke z-score.
        block_target_per_half: Target sub-blocks per half for half-window block SE.
        max_acf_lags_saved: Number of leading ACF lags serialized into the report.

    Returns:
        Dictionary containing summary statistics, ACF, Geyer IPS, Sokal, blocking,
        linear drift, half-window comparison, Geweke, MSER, and sufficiency flags.
    """
    x = _to_1d_float64(values, name="values")
    n = int(x.size)
    lower, median, upper = np.quantile(x, [0.05, 0.5, 0.95])
    first_raw, last_raw = np.array_split(x, 2) if n >= 2 else (x, x)
    sample_std = float(np.std(x, ddof=1)) if n >= 2 else 0.0
    is_const = _is_effectively_constant(x)

    summary = {
        "n": n,
        "mean": float(np.mean(x)),
        "sample_std": sample_std,
        "min": float(np.min(x)),
        "p05": float(lower),
        "median": float(median),
        "p95": float(upper),
        "max": float(np.max(x)),
        "second_minus_first_half_mean": float(np.mean(last_raw) - np.mean(first_raw)),
        "is_constant": bool(is_const),
    }

    acf_info = compute_acf(x, method="biased")
    acf_arr = acf_info["acf"]
    acf_saved = [float(v) for v in acf_arr[: min(acf_arr.size, max_acf_lags_saved + 1)]]

    if is_const:
        geyer_info = {
            "estimator": "geyer_ips",
            "statistical_inefficiency_g": None,
            "statistical_inefficiency_g_raw": None,
            "sokal_tau_int": None,
            "ess": None,
            "cutoff_lag": 0,
            "num_pairs_summed": 0,
            "truncated_at_end": True,
            "se_mean": None,
            "available": False,
            "reason": "constant_series",
        }
        sokal_info = {
            "estimator": "sokal_auto_window",
            "c_window": float(sokal_c),
            "sokal_tau_int": None,
            "sokal_tau_int_raw": None,
            "statistical_inefficiency_g": None,
            "ess": None,
            "cutoff_lag": 0,
            "window_converged": False,
            "se_mean": None,
            "available": False,
            "reason": "constant_series",
        }
    else:
        geyer_info = geyer_ips(acf_arr, n, sample_std=sample_std)
        sokal_info = sokal_tau_int(acf_arr, n, c=sokal_c, sample_std=sample_std)

    blocking = flyvbjerg_petersen_blocking(x, min_blocks=min_blocks)
    drift = compute_linear_drift(x, time_axis=time_ps, time_unit="ps")
    half_cmp = compute_half_window_comparison(
        x,
        full_geyer_g=geyer_info.get("statistical_inefficiency_g"),
        full_sokal_g=sokal_info.get("statistical_inefficiency_g"),
        target_blocks_per_half=block_target_per_half,
    )
    geweke = compute_geweke(x, first_frac=geweke_first, last_frac=geweke_last)
    mser_raw = compute_mser(x, batch_size=1, steps=steps, time_ps=time_ps)
    mser_batched = (
        compute_mser(x, batch_size=mser_batch, steps=steps, time_ps=time_ps)
        if mser_batch > 1
        else None
    )

    # Diagnostic sufficiency indicators (NEVER formal pass/fail validation gates).
    flags: list[str] = []
    if is_const:
        flags.append("constant_or_stalled")
    if geyer_info.get("ess") is None or geyer_info["ess"] < MIN_ESS_ADEQUATE:
        flags.append("low_ess_geyer_ips")
    if geyer_info.get("truncated_at_end"):
        flags.append("geyer_ips_truncated_at_end")
    if not sokal_info.get("window_converged"):
        flags.append("sokal_window_not_converged")
    if not blocking.get("plateau_observed"):
        flags.append("no_blocking_plateau")
    if drift.get("drift_status") == "drift_detected":
        flags.append("linear_drift_detected")
    if half_cmp.get("status") == "half_shift_detected":
        flags.append("half_window_shift_detected")
    if geweke.get("status") == "nonstationary_flagged":
        flags.append("geweke_nonstationary_flagged")

    if is_const:
        sampling_status = "insufficient_constant_or_stalled"
    elif (
        "linear_drift_detected" in flags
        or "half_window_shift_detected" in flags
        or "geweke_nonstationary_flagged" in flags
    ):
        sampling_status = "insufficient_nonstationary"
    elif (
        "low_ess_geyer_ips" in flags
        or "geyer_ips_truncated_at_end" in flags
        or "sokal_window_not_converged" in flags
        or "no_blocking_plateau" in flags
    ):
        sampling_status = "insufficient"
    elif half_cmp.get("status") == "inconclusive_low_half_ess" or not geweke.get("reliable"):
        sampling_status = "marginal"
    else:
        sampling_status = "adequate_for_mean_se_only"

    result: dict[str, Any] = {
        "summary": summary,
        "acf": {
            "method": acf_info["method"],
            "n": acf_info["n"],
            "is_constant": acf_info["is_constant"],
            "lag1_acf": acf_info["lag1_acf"],
            "first_zero_lag": acf_info["first_zero_lag"],
            "lags": acf_saved,
        },
        "geyer_ips": geyer_info,
        "sokal": sokal_info,
        "blocking": blocking,
        "linear_drift": drift,
        "half_window": half_cmp,
        "geweke": geweke,
        "mser_raw": mser_raw,
        "diagnostics": {
            "sampling_status": sampling_status,
            "flags": flags,
            "formal_pass_fail": False,
            "guardrail_note": GUARDRAIL_NOTE,
        },
    }
    if mser_batch > 1:
        result[f"mser_{mser_batch}"] = mser_batched
    return result


def _quarter_acceptance(
    changed: np.ndarray,
    *,
    transition_start_steps: np.ndarray,
    transition_end_steps: np.ndarray,
    transition_end_times_ps: np.ndarray | None,
) -> dict[str, Any]:
    """Compute overall and quarter-by-quarter acceptance counts and rates."""
    total = int(changed.size)
    if total == 0:
        return {"available": False, "reason": "no_transitions"}
    accepted_total = int(np.count_nonzero(changed))
    quarters = []
    idx_chunks = np.array_split(np.arange(total), 4)
    for q_idx, idx in enumerate(idx_chunks, start=1):
        if idx.size == 0:
            continue
        q_changed = changed[idx]
        q_acc = int(np.count_nonzero(q_changed))
        q_n = int(q_changed.size)
        entry: dict[str, Any] = {
            "quarter": q_idx,
            "attempts": q_n,
            "accepted": q_acc,
            "acceptance_rate": float(q_acc / q_n),
            "wilson_95_ci": _wilson_ci(q_acc, q_n),
            "step_start_exclusive": int(transition_start_steps[idx[0]]),
            "step_end_inclusive": int(transition_end_steps[idx[-1]]),
        }
        if transition_end_times_ps is not None:
            entry["time_end_ps"] = float(transition_end_times_ps[idx[-1]])
        quarters.append(entry)
    return {
        "available": True,
        "attempts": total,
        "accepted": accepted_total,
        "acceptance_rate": float(accepted_total / total),
        "wilson_95_ci": _wilson_ci(accepted_total, total),
        "quarters": quarters,
    }


def _derive_cell_observables(
    cells: np.ndarray,
    *,
    total_mass_dalton: float | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Derive box lengths, aspect ratios, volume, and optional density from cells."""
    c = np.asarray(cells, dtype=np.float64)
    if c.ndim != 3 or c.shape[1:] != (3, 3):
        raise ValueError(f"cell_history must have shape (N, 3, 3), got {c.shape}")
    if not np.isfinite(c).all():
        raise ValueError("cell_history contains non-finite values")
    dets = np.linalg.det(c)
    if np.any(dets <= 0.0):
        raise ValueError("cell_history contains nonpositive cell volume")

    # Lattice-vector norms equal diagonal entries for orthorhombic cells.
    lengths = np.linalg.norm(c, axis=2)
    lx, ly, lz = lengths[:, 0], lengths[:, 1], lengths[:, 2]
    off_diag = c.copy()
    off_diag[:, 0, 0] = 0.0
    off_diag[:, 1, 1] = 0.0
    off_diag[:, 2, 2] = 0.0
    max_off_diag = float(np.max(np.abs(off_diag)))

    series: dict[str, np.ndarray] = {
        "lx_angstrom": lx,
        "ly_angstrom": ly,
        "lz_angstrom": lz,
        "aspect_lx_lz": lx / lz,
        "aspect_ly_lz": ly / lz,
        "aspect_lx_ly": lx / ly,
        "volume_angstrom3": dets,
    }
    if total_mass_dalton is not None:
        series["density_g_cm3"] = (float(total_mass_dalton) / AVOGADRO) / (dets * 1e-24)

    box_info = {
        "is_orthorhombic": bool(max_off_diag <= ORTHO_OFF_DIAG_TOL_ANGSTROM),
        "max_cell_off_diagonal_angstrom": max_off_diag,
        "initial_lengths_angstrom": [float(lx[0]), float(ly[0]), float(lz[0])],
        "final_lengths_angstrom": [float(lx[-1]), float(ly[-1]), float(lz[-1])],
        "fractional_change_lengths": [
            float((lx[-1] - lx[0]) / lx[0]),
            float((ly[-1] - ly[0]) / ly[0]),
            float((lz[-1] - lz[0]) / lz[0]),
        ],
        "initial_volume_angstrom3": float(dets[0]),
        "final_volume_angstrom3": float(dets[-1]),
        "volume_ratio_min": float(np.min(dets) / dets[0]),
        "volume_ratio_mean": float(np.mean(dets) / dets[0]),
        "volume_ratio_max": float(np.max(dets) / dets[0]),
    }
    return series, box_info


def _check_uniform_cadence(steps: np.ndarray | None, time_ps: np.ndarray | None) -> dict[str, Any]:
    """Verify uniform spacing on step and time axes."""
    info: dict[str, Any] = {"uniform": True, "sample_step_stride": None, "sample_dt_ps": None}
    if steps is not None and steps.size >= 2:
        diffs = np.diff(steps)
        unique = np.unique(diffs)
        info["sample_step_stride"] = int(unique[0]) if unique.size == 1 else None
        if unique.size != 1 or unique[0] <= 0:
            info["uniform"] = False
            info["step_stride_min_max"] = [int(diffs.min()), int(diffs.max())]
    if time_ps is not None and time_ps.size >= 2:
        dt = np.diff(time_ps)
        med = float(np.median(dt))
        info["sample_dt_ps"] = med
        if med <= 0.0 or np.max(np.abs(dt - med)) > 1e-6 * max(1.0, abs(med)):
            info["uniform"] = False
            info["dt_ps_min_max"] = [float(dt.min()), float(dt.max())]
    return info


def _compute_correlations(series_map: Mapping[str, np.ndarray]) -> dict[str, float | None]:
    """Compute descriptive Pearson correlations among key NPT observables."""
    pairs = (
        ("volume_angstrom3", "potential_energy_kj_mol"),
        ("volume_angstrom3", "pressure_bar"),
        ("volume_angstrom3", "density_g_cm3"),
        ("temperature_K", "pressure_bar"),
        ("lx_angstrom", "ly_angstrom"),
        ("lx_angstrom", "lz_angstrom"),
        ("ly_angstrom", "lz_angstrom"),
    )
    out: dict[str, float | None] = {}
    for a, b in pairs:
        if a not in series_map or b not in series_map:
            continue
        xa, xb = series_map[a], series_map[b]
        if xa.size < 3 or _is_effectively_constant(xa) or _is_effectively_constant(xb):
            out[f"pearson_{a}__vs__{b}"] = None
        else:
            out[f"pearson_{a}__vs__{b}"] = float(np.corrcoef(xa, xb)[0, 1])
    return out


def _read_metadata_json(npz: np.lib.npyio.NpzFile) -> dict[str, Any]:
    """Read an embedded UTF-8 JSON metadata array from an NPZ archive if present."""
    if "metadata_json" not in npz.files:
        return {}
    raw = npz["metadata_json"]
    if raw.dtype == np.uint8:
        return json.loads(raw.tobytes().decode("utf-8"))
    if raw.ndim == 0:
        return json.loads(str(raw.item()))
    return json.loads(raw.tobytes().decode("utf-8"))


def load_dhfr_trajectory_npz(
    path: Path,
    *,
    engine: str | None = None,
    plan: Mapping[str, Any] | None = None,
    report: Mapping[str, Any] | None = None,
    post_discard_path: Path | None = None,
    total_mass_dalton: float | None = None,
    thermal_dof: int | None = None,
    dt_ps: float | None = None,
    barostat_interval: int | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Load scalar NPT series from a dense DHFR ``trajectory.npz`` without coordinates.

    Explicitly avoids reading ``sampled_positions`` and ``sampled_velocities`` so
    large archives remain fast and light on CPU. For OpenMM trajectories, which
    do not store constraint errors directly in ``trajectory.npz``, reads retained
    constraint errors from ``post_discard_path`` when provided.

    Args:
        path: Path to ``trajectory.npz``.
        engine: Optional explicit engine label (``"mlx"`` or ``"openmm"``).
        plan: Optional ``plan`` dictionary from ``report.json``.
        report: Optional full ``report.json`` dictionary for provenance checks.
        post_discard_path: Optional path to ``post_discard.npz``.
        total_mass_dalton: Optional total mass override in daltons.
        thermal_dof: Optional thermal degrees-of-freedom override.
        dt_ps: Optional timestep override in picoseconds.
        barostat_interval: Optional barostat attempt interval in MD steps.
        verify_hashes: If True and ``report`` lists ``trajectory.npz``, verify SHA-256.

    Returns:
        Normalized dataset dictionary suitable for :func:`analyze_dataset`.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    artifact_check: dict[str, Any] = {"checked": False}
    if report is not None and verify_hashes:
        matching = [
            rec for rec in report.get("artifacts", []) if rec.get("path") == path.name
        ]
        if matching:
            rec = matching[0]
            actual_size = path.stat().st_size
            actual_sha = _sha256(path)
            size_ok = actual_size == rec.get("byte_size")
            sha_ok = actual_sha == rec.get("sha256")
            if not (size_ok and sha_ok):
                raise ValueError(
                    f"artifact mismatch for {path}: expected {rec}, "
                    f"got size={actual_size} sha256={actual_sha}"
                )
            artifact_check = {
                "checked": True,
                "byte_size": actual_size,
                "sha256": actual_sha,
                "matches_report": True,
            }

    effective_plan = dict(plan) if plan is not None else dict((report or {}).get("plan", {}))
    protocol = dict(effective_plan.get("protocol", {}))
    barostat_cfg = dict(protocol.get("barostat", {}))

    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        meta = _read_metadata_json(data)
        detected_engine = engine
        if detected_engine is None:
            if "metadata_json" in files and "pressure" in files:
                detected_engine = "mlx"
            elif "pressure_diagonal_bar" in files:
                detected_engine = "openmm"
            else:
                raise ValueError(f"cannot auto-detect trajectory engine from keys: {sorted(files)}")

        steps = np.asarray(data["sampled_steps"], dtype=np.int64)
        if steps.ndim != 1 or steps.size < 2:
            raise ValueError(f"invalid sampled_steps shape {steps.shape}")

        eff_dt = dt_ps
        if eff_dt is None:
            eff_dt = protocol.get("dt_ps", meta.get("dt"))
        if eff_dt is not None:
            time_ps = steps.astype(np.float64) * float(eff_dt)
        elif "diagnostic_time" in files:
            time_ps = np.asarray(data["diagnostic_time"], dtype=np.float64)
        elif "sampled_time" in files:
            time_ps = np.asarray(data["sampled_time"], dtype=np.float64)
        else:
            time_ps = None

        cells = np.asarray(data["cell_history"], dtype=np.float64)
        if cells.shape != (steps.size, 3, 3):
            raise ValueError(f"cell_history shape {cells.shape} does not match {steps.size} steps")

        eff_mass = total_mass_dalton
        if eff_mass is None:
            eff_mass = effective_plan.get("total_mass_dalton")
        cell_series, box_info = _derive_cell_observables(cells, total_mass_dalton=eff_mass)

        kinetic = np.asarray(data["kinetic_energy"], dtype=np.float64)
        potential = np.asarray(data["potential_energy"], dtype=np.float64)
        if kinetic.shape != steps.shape or potential.shape != steps.shape:
            raise ValueError("kinetic_energy or potential_energy shape mismatch")

        eff_dof = thermal_dof if thermal_dof is not None else effective_plan.get(
            "thermal_degrees_of_freedom"
        )
        temp_provenance = "computed_from_kinetic_energy_and_dof"
        if eff_dof is not None:
            temperature = 2.0 * kinetic / (float(eff_dof) * BOLTZMANN_KJ_MOL_K)
        elif "temperature" in files:
            temperature = np.asarray(data["temperature"], dtype=np.float64)
            temp_provenance = "stored_temperature_array"
        else:
            temperature = None
            temp_provenance = "unavailable"

        pressure_extra: dict[str, Any] = {}
        series: dict[str, np.ndarray] = {
            **cell_series,
            "potential_energy_kj_mol": potential,
            "kinetic_energy_kj_mol": kinetic,
            "total_energy_kj_mol": potential + kinetic,
        }
        if temperature is not None:
            series["temperature_K"] = temperature

        if detected_engine == "mlx":
            if "diagnostic_steps" in files and not np.array_equal(
                np.asarray(data["diagnostic_steps"], dtype=np.int64), steps
            ):
                raise ValueError("MLX diagnostic_steps misaligned with sampled_steps")
            p_iso = np.asarray(data["pressure"], dtype=np.float64) / BAR_KJ_MOL_ANGSTROM3
            series["pressure_bar"] = p_iso
            if "pressure_tensor" in files:
                p_tensor = (
                    np.asarray(data["pressure_tensor"], dtype=np.float64) / BAR_KJ_MOL_ANGSTROM3
                )
                p_diag = np.diagonal(p_tensor, axis1=1, axis2=2)
                series["pressure_xx_bar"] = p_diag[:, 0]
                series["pressure_yy_bar"] = p_diag[:, 1]
                series["pressure_zz_bar"] = p_diag[:, 2]
                series["pressure_anisotropy_spread_bar"] = (
                    np.max(p_diag, axis=1) - np.min(p_diag, axis=1)
                )
                off_p = p_tensor.copy()
                off_p[:, 0, 0] = 0.0
                off_p[:, 1, 1] = 0.0
                off_p[:, 2, 2] = 0.0
                series["pressure_off_diag_max_abs_bar"] = np.max(np.abs(off_p), axis=(1, 2))
                pressure_extra["max_abs_iso_minus_diag_mean_bar"] = float(
                    np.max(np.abs(p_iso - p_diag.mean(axis=1)))
                )
                pressure_extra["off_diagonal_shear_available"] = True
            else:
                pressure_extra["off_diagonal_shear_available"] = False
            if "constraint_max_error" in files:
                series["constraint_error_angstrom"] = np.asarray(
                    data["constraint_max_error"], dtype=np.float64
                )
                constraint_prov = "trajectory.npz:constraint_max_error"
            else:
                constraint_prov = "unavailable"
        else:
            p_diag = np.asarray(data["pressure_diagonal_bar"], dtype=np.float64)
            if p_diag.shape != (steps.size, 3):
                raise ValueError(f"invalid pressure_diagonal_bar shape {p_diag.shape}")
            series["pressure_xx_bar"] = p_diag[:, 0]
            series["pressure_yy_bar"] = p_diag[:, 1]
            series["pressure_zz_bar"] = p_diag[:, 2]
            series["pressure_bar"] = p_diag.mean(axis=1)
            series["pressure_anisotropy_spread_bar"] = (
                np.max(p_diag, axis=1) - np.min(p_diag, axis=1)
            )
            pressure_extra["off_diagonal_shear_available"] = False
            constraint_prov = "unavailable_in_openmm_trajectory_npz"

    # Load OpenMM retained constraint errors from post_discard.npz when available.
    post_discard_series: dict[str, np.ndarray] = {}
    post_discard_steps: np.ndarray | None = None
    if post_discard_path is not None and Path(post_discard_path).is_file():
        with np.load(post_discard_path, allow_pickle=False) as pd_data:
            if "step" in pd_data.files:
                post_discard_steps = np.asarray(pd_data["step"], dtype=np.int64)
            for key in pd_data.files:
                if key in ("step", "time_ps"):
                    continue
                post_discard_series[key] = np.asarray(pd_data[key], dtype=np.float64)
        if (
            "constraint_error_angstrom" not in series
            and "constraint_error_angstrom" in post_discard_series
        ):
            constraint_prov = "post_discard.npz_retained_window_only"

    for name, arr in series.items():
        if arr.shape != steps.shape or not np.isfinite(arr).all():
            raise ValueError(f"invalid or non-finite series {name}")

    # Cell-change acceptance tracking (overall and per axis).
    cell_diffs = np.abs(np.diff(cells, axis=0))
    any_changed = np.max(cell_diffs, axis=(1, 2)) > CELL_CHANGE_TOL_ANGSTROM
    axis_changed = {
        "x": np.abs(np.diff(cell_series["lx_angstrom"])) > CELL_CHANGE_TOL_ANGSTROM,
        "y": np.abs(np.diff(cell_series["ly_angstrom"])) > CELL_CHANGE_TOL_ANGSTROM,
        "z": np.abs(np.diff(cell_series["lz_angstrom"])) > CELL_CHANGE_TOL_ANGSTROM,
    }
    cadence = _check_uniform_cadence(steps, time_ps)
    eff_baro_interval = (
        barostat_interval
        if barostat_interval is not None
        else barostat_cfg.get("interval", meta.get("barostat_interval"))
    )
    meta_attempts = meta.get("barostat_attempts")
    meta_accepted = meta.get("barostat_accepted")
    if (
        eff_baro_interval is not None
        and cadence["sample_step_stride"] is not None
        and cadence["sample_step_stride"] == int(eff_baro_interval)
    ):
        acceptance_method = "observed_cell_changes_gt_1e-7A_per_scheduled_attempt"
        acceptance_cadence_matched = True
    else:
        acceptance_method = "unavailable_or_cadence_mismatch"
        acceptance_cadence_matched = False

    engine_details = dict((report or {}).get("engine_details", {}))
    velocity_conv = engine_details.get(
        "velocity_sampling",
        VELOCITY_CONVENTIONS.get(detected_engine, "unspecified"),
    )
    pressure_method = engine_details.get(
        "pressure_method",
        PRESSURE_METHODS.get(detected_engine, "unspecified"),
    )

    constraint_summary_only = None
    if report is not None:
        full_rep = report.get("analysis", {}).get("full_trajectory", {})
        if "maximum_constraint_error_angstrom" in full_rep:
            constraint_summary_only = {
                "value": float(full_rep["maximum_constraint_error_angstrom"]),
                "provenance": (
                    "report.json:analysis.full_trajectory.maximum_constraint_error_angstrom"
                ),
            }

    return {
        "source_path": str(path),
        "source_kind": f"dhfr_{detected_engine}_trajectory_npz",
        "engine": detected_engine,
        "evidence": "project-derived",
        "artifact_check": artifact_check,
        "steps": steps,
        "time_ps": time_ps,
        "cadence": cadence,
        "series": series,
        "post_discard_override_steps": post_discard_steps,
        "post_discard_override_series": post_discard_series,
        "box_info": box_info,
        "cell_changes": {
            "any": any_changed,
            "axes": axis_changed,
            "acceptance_method": acceptance_method,
            "cadence_matched": acceptance_cadence_matched,
            "barostat_interval": eff_baro_interval,
            "metadata_barostat_attempts": meta_attempts,
            "metadata_barostat_accepted": meta_accepted,
            "observed_vs_metadata_accepted_match": (
                None
                if meta_accepted is None
                else bool(int(np.count_nonzero(any_changed)) == int(meta_accepted))
            ),
        },
        "pressure_metadata": pressure_extra,
        "constraint_provenance": constraint_prov,
        "constraint_full_max_summary_only": constraint_summary_only,
        "temperature_provenance": temp_provenance,
        "velocity_convention": velocity_conv,
        "pressure_method": pressure_method,
        "target_temperature_K": protocol.get("temperature_K", meta.get("temperature")),
        "target_pressure_bar": protocol.get("pressure_bar"),
        "discard_through_step": effective_plan.get("discard_through_step"),
        "seed": (protocol.get("seeds") or [meta.get("seed")])[0],
        "plan": effective_plan,
        "report": dict(report) if report is not None else None,
        "metadata": meta,
    }


def load_dhfr_scalars_npz(
    path: Path,
    *,
    engine: str | None = None,
    report: Mapping[str, Any] | None = None,
    total_mass_dalton: float | None = None,
    dt_ps: float | None = None,
    barostat_interval: int | None = None,
    velocity_convention: str | None = None,
    label: str | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Load scalar NPT series from a streaming ``scalars.npz`` archive.

    Supports schema ``mlx-atomistic.dhfr-npt-scalars.v1``. When
    ``metadata_json`` sets ``has_pressure_diagonal=false``, skips
    ``pressure_diagonal_bar`` cleanly even when all entries are NaN. When
    ``has_barostat_accepted=false``, treats the ``-1`` sentinel in
    ``barostat_accepted`` as unavailable rather than a count.

    Args:
        path: Path to ``scalars.npz``.
        engine: Optional explicit engine label override.
        report: Optional ``report.json`` dictionary for artifact verification.
        total_mass_dalton: Optional total mass override in daltons.
        dt_ps: Optional timestep override in picoseconds.
        barostat_interval: Optional barostat interval override in MD steps.
        velocity_convention: Optional velocity convention override.
        label: Optional engine/dataset label override for generic ``--input`` use.
        verify_hashes: If True and ``report`` lists ``scalars.npz``, verify SHA-256.

    Returns:
        Normalized dataset dictionary suitable for :func:`analyze_dataset`.

    Raises:
        ValueError: If schema, shapes, sentinels, or finite-value checks fail.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    artifact_check: dict[str, Any] = {"checked": False}
    if report is not None and verify_hashes:
        matching = [
            rec for rec in report.get("artifacts", []) if rec.get("path") == path.name
        ]
        if matching:
            rec = matching[0]
            actual_size = path.stat().st_size
            actual_sha = _sha256(path)
            if actual_size != rec.get("byte_size") or actual_sha != rec.get("sha256"):
                raise ValueError(
                    f"artifact mismatch for {path}: expected {rec}, "
                    f"got size={actual_size} sha256={actual_sha}"
                )
            artifact_check = {
                "checked": True,
                "byte_size": actual_size,
                "sha256": actual_sha,
                "matches_report": True,
            }

    effective_plan = dict((report or {}).get("plan", {}))
    protocol = dict(effective_plan.get("protocol", {}))
    barostat_cfg = dict(protocol.get("barostat", {}))

    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        meta = _read_metadata_json(data)
        schema = meta.get("schema")
        if schema != SCALARS_V1_SCHEMA:
            raise ValueError(
                f"expected scalars schema {SCALARS_V1_SCHEMA!r}, got {schema!r}"
            )

        required = (
            "step",
            "time_ps",
            "cell_matrix_angstrom",
            "volume_angstrom3",
            "density_g_cm3",
            "pressure_bar",
            "potential_energy_kj_mol",
            "kinetic_energy_kj_mol",
            "total_energy_kj_mol",
            "temperature_K",
            "constraint_max_error_angstrom",
        )
        missing = [key for key in required if key not in files]
        if missing:
            raise ValueError(f"scalars.npz missing required keys: {missing}")

        steps = np.asarray(data["step"], dtype=np.int64)
        if steps.ndim != 1 or steps.size < 2:
            raise ValueError(f"invalid step shape {steps.shape}")

        if dt_ps is not None:
            time_ps = steps.astype(np.float64) * float(dt_ps)
        else:
            time_ps = _to_1d_float64(data["time_ps"], name="time_ps")
            if time_ps.size != steps.size:
                raise ValueError(f"time_ps length {time_ps.size} != step length {steps.size}")

        cells = np.asarray(data["cell_matrix_angstrom"], dtype=np.float64)
        if cells.shape != (steps.size, 3, 3):
            raise ValueError(
                f"cell_matrix_angstrom shape {cells.shape} does not match {steps.size} steps"
            )
        eff_mass = (
            total_mass_dalton
            if total_mass_dalton is not None
            else meta.get("total_mass_dalton", effective_plan.get("total_mass_dalton"))
        )
        cell_series, box_info = _derive_cell_observables(cells, total_mass_dalton=eff_mass)

        if "cell_lengths_angstrom" in files:
            cell_lengths = np.asarray(data["cell_lengths_angstrom"], dtype=np.float64)
            if cell_lengths.shape != (steps.size, 3) or not np.isfinite(cell_lengths).all():
                raise ValueError(f"invalid cell_lengths_angstrom shape {cell_lengths.shape}")
            cell_series["lx_angstrom"] = cell_lengths[:, 0]
            cell_series["ly_angstrom"] = cell_lengths[:, 1]
            cell_series["lz_angstrom"] = cell_lengths[:, 2]
            cell_series["aspect_lx_lz"] = cell_lengths[:, 0] / cell_lengths[:, 2]
            cell_series["aspect_ly_lz"] = cell_lengths[:, 1] / cell_lengths[:, 2]
            cell_series["aspect_lx_ly"] = cell_lengths[:, 0] / cell_lengths[:, 1]

        series: dict[str, np.ndarray] = {
            **cell_series,
            "volume_angstrom3": _to_1d_float64(
                data["volume_angstrom3"], name="volume_angstrom3"
            ),
            "density_g_cm3": _to_1d_float64(data["density_g_cm3"], name="density_g_cm3"),
            "potential_energy_kj_mol": _to_1d_float64(
                data["potential_energy_kj_mol"], name="potential_energy_kj_mol"
            ),
            "kinetic_energy_kj_mol": _to_1d_float64(
                data["kinetic_energy_kj_mol"], name="kinetic_energy_kj_mol"
            ),
            "total_energy_kj_mol": _to_1d_float64(
                data["total_energy_kj_mol"], name="total_energy_kj_mol"
            ),
            "temperature_K": _to_1d_float64(data["temperature_K"], name="temperature_K"),
            "pressure_bar": _to_1d_float64(data["pressure_bar"], name="pressure_bar"),
            "constraint_error_angstrom": _to_1d_float64(
                data["constraint_max_error_angstrom"], name="constraint_max_error_angstrom"
            ),
        }

        has_pdiag = meta.get("has_pressure_diagonal", "pressure_diagonal_bar" in files)
        pressure_extra: dict[str, Any] = {
            "diagonal_pressure_available": False,
            "off_diagonal_shear_available": False,
        }
        if has_pdiag is False:
            pressure_extra["diagonal_pressure_reason"] = "has_pressure_diagonal=false"
        elif "pressure_diagonal_bar" in files:
            p_diag = np.asarray(data["pressure_diagonal_bar"], dtype=np.float64)
            if p_diag.shape != (steps.size, 3) or not np.isfinite(p_diag).all():
                raise ValueError(
                    "pressure_diagonal_bar must have finite shape "
                    f"({steps.size}, 3) when has_pressure_diagonal is not false"
                )
            series["pressure_xx_bar"] = p_diag[:, 0]
            series["pressure_yy_bar"] = p_diag[:, 1]
            series["pressure_zz_bar"] = p_diag[:, 2]
            series["pressure_anisotropy_spread_bar"] = (
                np.max(p_diag, axis=1) - np.min(p_diag, axis=1)
            )
            pressure_extra["diagonal_pressure_available"] = True
            pressure_extra["max_abs_iso_minus_diag_mean_bar"] = float(
                np.max(np.abs(series["pressure_bar"] - p_diag.mean(axis=1)))
            )

        attempts_arr = (
            np.asarray(data["barostat_attempts"], dtype=np.int64)
            if "barostat_attempts" in files
            else None
        )
        accepted_arr = (
            np.asarray(data["barostat_accepted"], dtype=np.int64)
            if "barostat_accepted" in files
            else None
        )
        observed_arr = (
            np.asarray(data["barostat_observed_cell_changes"], dtype=np.int64)
            if "barostat_observed_cell_changes" in files
            else None
        )

    for name, arr in series.items():
        if arr.shape != steps.shape or not np.isfinite(arr).all():
            raise ValueError(f"invalid or non-finite series {name}")

    # Cell-change acceptance tracking (overall and per axis).
    cell_diffs = np.abs(np.diff(cells, axis=0))
    any_changed = np.max(cell_diffs, axis=(1, 2)) > CELL_CHANGE_TOL_ANGSTROM
    axis_changed = {
        "x": np.abs(np.diff(cell_series["lx_angstrom"])) > CELL_CHANGE_TOL_ANGSTROM,
        "y": np.abs(np.diff(cell_series["ly_angstrom"])) > CELL_CHANGE_TOL_ANGSTROM,
        "z": np.abs(np.diff(cell_series["lz_angstrom"])) > CELL_CHANGE_TOL_ANGSTROM,
    }
    cadence = _check_uniform_cadence(steps, time_ps)
    eff_baro_interval = (
        barostat_interval
        if barostat_interval is not None
        else meta.get("barostat_interval", barostat_cfg.get("interval"))
    )
    if (
        eff_baro_interval is not None
        and cadence["sample_step_stride"] is not None
        and cadence["sample_step_stride"] == int(eff_baro_interval)
    ):
        acceptance_method = "observed_cell_changes_gt_1e-7A_per_scheduled_attempt"
        acceptance_cadence_matched = True
    else:
        acceptance_method = "unavailable_or_cadence_mismatch"
        acceptance_cadence_matched = False

    meta_attempts = int(attempts_arr[-1]) if attempts_arr is not None else None
    has_accepted = meta.get("has_barostat_accepted")
    if has_accepted is False:
        meta_accepted = None
    elif accepted_arr is not None:
        if np.any(accepted_arr < 0):
            raise ValueError(
                "negative barostat_accepted sentinel found while has_barostat_accepted is not false"
            )
        meta_accepted = int(accepted_arr[-1])
    else:
        meta_accepted = None

    observed_total = int(np.count_nonzero(any_changed))
    observed_arr_final = int(observed_arr[-1]) if observed_arr is not None else None
    observed_arr_match = (
        None if observed_arr_final is None else bool(observed_arr_final == observed_total)
    )

    detected_engine = engine or label or str(meta.get("engine", "generic"))
    engine_details = dict((report or {}).get("engine_details", {}))
    velocity_conv = (
        velocity_convention
        if velocity_convention is not None
        else engine_details.get(
            "velocity_sampling",
            VELOCITY_CONVENTIONS.get(detected_engine, "unspecified"),
        )
    )
    pressure_method = engine_details.get(
        "pressure_method",
        PRESSURE_METHODS.get(detected_engine, "unspecified"),
    )

    return {
        "source_path": str(path),
        "source_kind": "dhfr_scalars_v1_npz",
        "engine": detected_engine,
        "evidence": "project-derived",
        "artifact_check": artifact_check,
        "steps": steps,
        "time_ps": time_ps,
        "cadence": cadence,
        "series": series,
        "post_discard_override_steps": None,
        "post_discard_override_series": {},
        "box_info": box_info,
        "cell_changes": {
            "any": any_changed,
            "axes": axis_changed,
            "acceptance_method": acceptance_method,
            "cadence_matched": acceptance_cadence_matched,
            "barostat_interval": eff_baro_interval,
            "metadata_barostat_attempts": meta_attempts,
            "metadata_barostat_accepted": meta_accepted,
            "has_barostat_accepted": has_accepted,
            "barostat_observed_cell_changes_final": observed_arr_final,
            "observed_vs_array_match": observed_arr_match,
            "observed_vs_metadata_accepted_match": (
                None if meta_accepted is None else bool(observed_total == meta_accepted)
            ),
        },
        "pressure_metadata": pressure_extra,
        "constraint_provenance": "scalars.npz:constraint_max_error_angstrom",
        "constraint_full_max_summary_only": None,
        "temperature_provenance": "scalars.npz:temperature_K",
        "velocity_convention": velocity_conv,
        "pressure_method": pressure_method,
        "target_temperature_K": meta.get(
            "target_temperature_K",
            meta.get("temperature_K", protocol.get("temperature_K", meta.get("temperature"))),
        ),
        "target_pressure_bar": meta.get("target_pressure_bar", protocol.get("pressure_bar")),
        "discard_through_step": effective_plan.get(
            "discard_through_step", meta.get("discard_through_step")
        ),
        "seed": meta.get("seed", (protocol.get("seeds") or [None])[0]),
        "plan": effective_plan or None,
        "report": dict(report) if report is not None else None,
        "metadata": meta,
    }


def load_generic_scalar_series(
    path: Path,
    *,
    time_key: str | None = None,
    step_key: str | None = None,
    dt_ps: float | None = None,
    total_mass_dalton: float | None = None,
    velocity_convention: str = "unspecified",
    label: str | None = None,
) -> dict[str, Any]:
    """Load generic scalar NPT time series from an ``.npz`` or ``.json`` file.

    Supported layouts:
      - ``.npz`` containing 1D numeric arrays and optionally ``cell_history``
        ``(N, 3, 3)``, ``cell`` ``(N, 3)``, ``pressure_diagonal_bar`` ``(N, 3)``,
        ``pressure_tensor`` ``(N, 3, 3)``, and ``metadata_json``.
      - ``.json`` containing either ``{"series": {...}, "time_ps": [...], ...}``
        or a flat dictionary mapping names to equal-length numeric lists.

    Args:
        path: Path to the ``.npz`` or ``.json`` input file.
        time_key: Optional explicit key for the time axis in picoseconds.
        step_key: Optional explicit key for the integer MD step axis.
        dt_ps: Optional timestep used to derive ``time_ps`` from ``steps``.
        total_mass_dalton: Optional total mass used to derive density from volume.
        velocity_convention: Label describing the velocity sampling convention.
        label: Optional dataset label.

    Returns:
        Normalized dataset dictionary suitable for :func:`analyze_dataset`.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    raw_arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    suffix = path.suffix.lower()

    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            meta = _read_metadata_json(data)
            if meta.get("schema") == SCALARS_V1_SCHEMA:
                return load_dhfr_scalars_npz(
                    path,
                    dt_ps=dt_ps,
                    total_mass_dalton=total_mass_dalton,
                    velocity_convention=(
                        None if velocity_convention == "unspecified" else velocity_convention
                    ),
                    label=label,
                )
            for key in data.files:
                if key == "metadata_json":
                    continue
                arr = np.asarray(data[key])
                if arr.dtype.kind in ("i", "u", "f"):
                    raw_arrays[key] = arr
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON input must be an object")
        if "metadata" in payload and isinstance(payload["metadata"], dict):
            meta = dict(payload["metadata"])
        if "series" in payload and isinstance(payload["series"], dict):
            for key, val in payload["series"].items():
                raw_arrays[key] = np.asarray(val, dtype=np.float64)
            for axis_key in ("time_ps", "time", "step", "steps", "sampled_steps"):
                if axis_key in payload and axis_key not in raw_arrays:
                    raw_arrays[axis_key] = np.asarray(payload[axis_key])
        else:
            for key, val in payload.items():
                if (
                    isinstance(val, list)
                    and val
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in val)
                ):
                    raw_arrays[key] = np.asarray(val)
    else:
        raise ValueError(f"unsupported generic scalar file extension: {suffix}")

    if not raw_arrays:
        raise ValueError(f"no numeric arrays found in {path}")

    # Detect step and time axes.
    eff_step_key = step_key
    if eff_step_key is None:
        for cand in ("step", "steps", "sampled_steps"):
            if cand in raw_arrays and raw_arrays[cand].ndim == 1:
                eff_step_key = cand
                break
    eff_time_key = time_key
    if eff_time_key is None:
        for cand in ("time_ps", "time", "sampled_time", "diagnostic_time"):
            if cand in raw_arrays and raw_arrays[cand].ndim == 1:
                eff_time_key = cand
                break

    steps = (
        np.asarray(raw_arrays[eff_step_key], dtype=np.int64)
        if eff_step_key is not None
        else None
    )
    time_ps = (
        _to_1d_float64(raw_arrays[eff_time_key], name=eff_time_key)
        if eff_time_key is not None
        else None
    )
    if time_ps is None and steps is not None and dt_ps is not None:
        time_ps = steps.astype(np.float64) * float(dt_ps)

    n = None
    if steps is not None:
        n = int(steps.size)
    elif time_ps is not None:
        n = int(time_ps.size)

    series: dict[str, np.ndarray] = {}
    box_info: dict[str, Any] | None = None
    for key, arr in raw_arrays.items():
        if key in (eff_step_key, eff_time_key):
            continue
        if arr.ndim == 1:
            if n is None:
                n = int(arr.size)
            if arr.size != n:
                raise ValueError(f"series {key} has length {arr.size}, expected {n}")
            series[key] = _to_1d_float64(arr, name=key)
        elif key == "cell_history" and arr.ndim == 3 and arr.shape[1:] == (3, 3):
            if n is None:
                n = int(arr.shape[0])
            derived, box_info = _derive_cell_observables(
                arr, total_mass_dalton=total_mass_dalton
            )
            for dk, dv in derived.items():
                series.setdefault(dk, dv)
        elif key == "cell" and arr.ndim == 2 and arr.shape[1] == 3:
            if n is None:
                n = int(arr.shape[0])
            mats = np.zeros((arr.shape[0], 3, 3), dtype=np.float64)
            mats[:, 0, 0] = arr[:, 0]
            mats[:, 1, 1] = arr[:, 1]
            mats[:, 2, 2] = arr[:, 2]
            derived, box_info = _derive_cell_observables(
                mats, total_mass_dalton=total_mass_dalton
            )
            for dk, dv in derived.items():
                series.setdefault(dk, dv)
        elif key == "pressure_diagonal_bar" and arr.ndim == 2 and arr.shape[1] == 3:
            p_diag = np.asarray(arr, dtype=np.float64)
            if not np.isfinite(p_diag).all():
                raise ValueError("pressure_diagonal_bar contains non-finite values")
            series.setdefault("pressure_xx_bar", p_diag[:, 0])
            series.setdefault("pressure_yy_bar", p_diag[:, 1])
            series.setdefault("pressure_zz_bar", p_diag[:, 2])
            series.setdefault("pressure_bar", p_diag.mean(axis=1))
            series.setdefault(
                "pressure_anisotropy_spread_bar",
                np.max(p_diag, axis=1) - np.min(p_diag, axis=1),
            )
        elif key == "pressure_tensor" and arr.ndim == 3 and arr.shape[1:] == (3, 3):
            p_ten = np.asarray(arr, dtype=np.float64)
            if not np.isfinite(p_ten).all():
                raise ValueError("pressure_tensor contains non-finite values")
            p_diag = np.diagonal(p_ten, axis1=1, axis2=2)
            series.setdefault("pressure_xx_bar", p_diag[:, 0])
            series.setdefault("pressure_yy_bar", p_diag[:, 1])
            series.setdefault("pressure_zz_bar", p_diag[:, 2])
            series.setdefault("pressure_bar", p_diag.mean(axis=1))

    if n is None or not series:
        raise ValueError(f"no usable 1D scalar series extracted from {path}")
    for key, arr in series.items():
        if arr.size != n:
            raise ValueError(f"series {key} length {arr.size} != {n}")

    if steps is None:
        steps = np.arange(n, dtype=np.int64)

    return {
        "source_path": str(path),
        "source_kind": f"generic_{suffix.lstrip('.')}",
        "engine": label or str(meta.get("engine", "generic")),
        "evidence": "project-derived",
        "artifact_check": {"checked": False},
        "steps": steps,
        "time_ps": time_ps,
        "cadence": _check_uniform_cadence(steps, time_ps),
        "series": series,
        "post_discard_override_steps": None,
        "post_discard_override_series": {},
        "box_info": box_info,
        "cell_changes": None,
        "pressure_metadata": {},
        "constraint_provenance": (
            f"{path.name}:constraint_error_angstrom"
            if "constraint_error_angstrom" in series
            else "unavailable"
        ),
        "constraint_full_max_summary_only": None,
        "temperature_provenance": "input_series" if "temperature_K" in series else "unavailable",
        "velocity_convention": str(meta.get("velocity_convention", velocity_convention)),
        "pressure_method": str(meta.get("pressure_method", "input_series")),
        "target_temperature_K": meta.get("temperature_K", meta.get("temperature")),
        "target_pressure_bar": meta.get("pressure_bar"),
        "discard_through_step": meta.get("discard_through_step"),
        "seed": meta.get("seed"),
        "plan": None,
        "report": None,
        "metadata": meta,
    }


def _analyze_window(
    series_map: Mapping[str, np.ndarray],
    *,
    steps: np.ndarray,
    time_ps: np.ndarray | None,
    target_temperature_K: float | None,
    cell_change_mask: np.ndarray | None,
    axis_change_masks: Mapping[str, np.ndarray] | None,
    transition_start_steps: np.ndarray | None,
    transition_end_steps: np.ndarray | None,
    transition_end_times_ps: np.ndarray | None,
    cadence_matched_acceptance: bool,
    min_blocks: int,
    sokal_c: float,
    mser_batch: int,
    geweke_first: float,
    geweke_last: float,
    block_target_per_half: int,
) -> dict[str, Any]:
    """Analyze all available observables within a single contiguous step window."""
    # Order known NPT observables first, then append any extra generic scalar keys.
    ordered_keys = [k for k in EXTENDED_OBSERVABLES if k in series_map]
    ordered_keys.extend(sorted(k for k in series_map if k not in ordered_keys))

    observables: dict[str, Any] = {}
    for key in ordered_keys:
        observables[key] = analyze_scalar_series(
            series_map[key],
            time_ps=time_ps,
            steps=steps,
            min_blocks=min_blocks,
            sokal_c=sokal_c,
            mser_batch=mser_batch,
            geweke_first=geweke_first,
            geweke_last=geweke_last,
            block_target_per_half=block_target_per_half,
        )

    kappa_t = None
    if "volume_angstrom3" in series_map:
        ref_t = None
        if target_temperature_K is not None:
            ref_t = float(target_temperature_K)
        elif "temperature_K" in observables:
            ref_t = float(observables["temperature_K"]["summary"]["mean"])
        if ref_t is not None and ref_t > 0.0:
            vol_ess = observables["volume_angstrom3"]["geyer_ips"].get("ess")
            kappa_t = compute_apparent_kappa_t(
                series_map["volume_angstrom3"],
                temperature_K=ref_t,
                volume_ess_geyer_ips=vol_ess,
                time_ps=time_ps,
            )
            if "temperature_K" in observables:
                mean_t = float(observables["temperature_K"]["summary"]["mean"])
                kappa_mean_t = compute_apparent_kappa_t(
                    series_map["volume_angstrom3"],
                    temperature_K=mean_t,
                    volume_ess_geyer_ips=vol_ess,
                    time_ps=time_ps,
                )
                kappa_t["apparent_kappa_T_at_mean_T_bar_inv"] = kappa_mean_t[
                    "apparent_kappa_T_bar_inv"
                ]
                kappa_t["mean_temperature_K"] = mean_t

    acceptance = None
    if (
        cell_change_mask is not None
        and transition_start_steps is not None
        and transition_end_steps is not None
        and cell_change_mask.size == transition_end_steps.size
    ):
        if cadence_matched_acceptance:
            overall = _quarter_acceptance(
                cell_change_mask,
                transition_start_steps=transition_start_steps,
                transition_end_steps=transition_end_steps,
                transition_end_times_ps=transition_end_times_ps,
            )
            per_axis = {}
            if axis_change_masks is not None:
                for axis, mask in axis_change_masks.items():
                    per_axis[axis] = _quarter_acceptance(
                        mask,
                        transition_start_steps=transition_start_steps,
                        transition_end_steps=transition_end_steps,
                        transition_end_times_ps=transition_end_times_ps,
                    )
            acceptance = {"available": True, "overall": overall, "per_axis": per_axis}
        else:
            acceptance = {
                "available": False,
                "reason": "sample_and_barostat_cadence_mismatch",
            }

    aspect_summary = {}
    for key in ("aspect_lx_lz", "aspect_ly_lz", "aspect_lx_ly"):
        if key in observables:
            aspect_summary[key] = {
                "mean": observables[key]["summary"]["mean"],
                "sample_std": observables[key]["summary"]["sample_std"],
                "deviation_from_unity": float(observables[key]["summary"]["mean"] - 1.0),
                "second_minus_first_half_mean": observables[key]["summary"][
                    "second_minus_first_half_mean"
                ],
                "sampling_status": observables[key]["diagnostics"]["sampling_status"],
            }

    # Aggregate overall window status conservatively: any insufficient core observable keeps
    # the window insufficient.
    core_keys = [
        k
        for k in (
            "volume_angstrom3",
            "density_g_cm3",
            "potential_energy_kj_mol",
            "pressure_bar",
            "temperature_K",
        )
        if k in observables
    ]
    core_statuses = {k: observables[k]["diagnostics"]["sampling_status"] for k in core_keys}
    if any(s.startswith("insufficient") for s in core_statuses.values()):
        window_status = "insufficient_statistical_evidence"
    elif any(s == "marginal" for s in core_statuses.values()):
        window_status = "marginal_statistical_evidence"
    elif core_statuses:
        window_status = "adequate_for_mean_se_only"
    else:
        window_status = "no_core_observables"

    return {
        "n_samples": int(steps.size),
        "first_step": int(steps[0]),
        "last_step": int(steps[-1]),
        "first_time_ps": None if time_ps is None else float(time_ps[0]),
        "last_time_ps": None if time_ps is None else float(time_ps[-1]),
        "window_status": window_status,
        "core_observable_statuses": core_statuses,
        "formal_pass_fail": False,
        "guardrail_note": GUARDRAIL_NOTE,
        "observables": observables,
        "apparent_kappa_T": kappa_t,
        "aspect_ratio_summary": aspect_summary,
        "barostat_acceptance": acceptance,
        "correlations": _compute_correlations(series_map),
    }


def analyze_dataset(
    dataset: Mapping[str, Any],
    *,
    discard_through_step: int | None = None,
    min_blocks: int = 4,
    sokal_c: float = 5.0,
    mser_batch: int = 5,
    geweke_first: float = 0.1,
    geweke_last: float = 0.5,
    block_target_per_half: int = 4,
) -> dict[str, Any]:
    """Run full-trajectory and post-discard NPT diagnostics on a loaded dataset.

    Args:
        dataset: Normalized dictionary from a loader function.
        discard_through_step: Optional exclusive lower step bound for the retained
            window (retains ``steps > discard_through_step``).
        min_blocks: Minimum block count for Flyvbjerg-Petersen levels.
        sokal_c: Windowing multiplier for Sokal automatic windowing.
        mser_batch: Batch size for MSER-b (default 5).
        geweke_first: Leading window fraction for Geweke z-score.
        geweke_last: Trailing window fraction for Geweke z-score.
        block_target_per_half: Target sub-blocks per half for half-window block SE.

    Returns:
        Structured diagnostic report dictionary with explicit caveats.
    """
    steps = np.asarray(dataset["steps"], dtype=np.int64)
    time_ps = dataset.get("time_ps")
    series = dict(dataset["series"])
    cell_changes = dataset.get("cell_changes")
    full_change = cell_changes["any"] if cell_changes else None
    full_axes = cell_changes["axes"] if cell_changes else None
    cadence_matched = bool(cell_changes["cadence_matched"]) if cell_changes else False

    full_window = _analyze_window(
        series,
        steps=steps,
        time_ps=time_ps,
        target_temperature_K=dataset.get("target_temperature_K"),
        cell_change_mask=full_change,
        axis_change_masks=full_axes,
        transition_start_steps=steps[:-1] if full_change is not None else None,
        transition_end_steps=steps[1:] if full_change is not None else None,
        transition_end_times_ps=(
            time_ps[1:] if (full_change is not None and time_ps is not None) else None
        ),
        cadence_matched_acceptance=cadence_matched,
        min_blocks=min_blocks,
        sokal_c=sokal_c,
        mser_batch=mser_batch,
        geweke_first=geweke_first,
        geweke_last=geweke_last,
        block_target_per_half=block_target_per_half,
    )

    eff_discard = (
        dataset.get("discard_through_step")
        if discard_through_step is None
        else int(discard_through_step)
    )
    retained_window = None
    if eff_discard is not None:
        keep = steps > int(eff_discard)
        if int(np.count_nonzero(keep)) >= 2:
            ret_series = {k: v[keep] for k, v in series.items()}
            ret_steps = steps[keep]
            ret_time = time_ps[keep] if time_ps is not None else None
            # Attach retained-only constraint error from post_discard.npz when aligned.
            pd_steps = dataset.get("post_discard_override_steps")
            pd_series = dataset.get("post_discard_override_series", {})
            if (
                "constraint_error_angstrom" not in ret_series
                and "constraint_error_angstrom" in pd_series
                and pd_steps is not None
                and np.array_equal(pd_steps, ret_steps)
            ):
                ret_series["constraint_error_angstrom"] = pd_series["constraint_error_angstrom"]
            t_keep = keep[1:]
            ret_change = full_change[t_keep] if full_change is not None else None
            ret_axes = (
                {ax: mask[t_keep] for ax, mask in full_axes.items()}
                if full_axes is not None
                else None
            )
            ret_t_starts = steps[:-1][t_keep] if full_change is not None else None
            ret_t_ends = steps[1:][t_keep] if full_change is not None else None
            ret_t_times = (
                time_ps[1:][t_keep]
                if (full_change is not None and time_ps is not None)
                else None
            )
            retained_window = _analyze_window(
                ret_series,
                steps=ret_steps,
                time_ps=ret_time,
                target_temperature_K=dataset.get("target_temperature_K"),
                cell_change_mask=ret_change,
                axis_change_masks=ret_axes,
                transition_start_steps=ret_t_starts,
                transition_end_steps=ret_t_ends,
                transition_end_times_ps=ret_t_times,
                cadence_matched_acceptance=cadence_matched,
                min_blocks=min_blocks,
                sokal_c=sokal_c,
                mser_batch=mser_batch,
                geweke_first=geweke_first,
                geweke_last=geweke_last,
                block_target_per_half=block_target_per_half,
            )
            retained_window["discard_through_step"] = int(eff_discard)

    cell_meta = None
    if cell_changes is not None:
        cell_meta = {
            "acceptance_method": cell_changes["acceptance_method"],
            "cadence_matched": cell_changes["cadence_matched"],
            "barostat_interval": cell_changes["barostat_interval"],
            "metadata_barostat_attempts": cell_changes["metadata_barostat_attempts"],
            "metadata_barostat_accepted": cell_changes["metadata_barostat_accepted"],
            "observed_total_changes": int(np.count_nonzero(cell_changes["any"])),
            "observed_vs_metadata_accepted_match": cell_changes[
                "observed_vs_metadata_accepted_match"
            ],
        }

    return {
        "schema": "mlx-atomistic.dhfr-npt-stats.v1",
        "evidence": dataset.get("evidence", "project-derived"),
        "source_path": dataset["source_path"],
        "source_kind": dataset["source_kind"],
        "engine": dataset["engine"],
        "seed": dataset.get("seed"),
        "artifact_check": dataset.get("artifact_check", {"checked": False}),
        "cadence": dataset.get("cadence"),
        "box_info": dataset.get("box_info"),
        "barostat_metadata": cell_meta,
        "pressure_metadata": dataset.get("pressure_metadata", {}),
        "constraint_provenance": dataset.get("constraint_provenance"),
        "constraint_full_max_summary_only": dataset.get("constraint_full_max_summary_only"),
        "temperature_provenance": dataset.get("temperature_provenance"),
        "velocity_convention": dataset.get("velocity_convention"),
        "pressure_method": dataset.get("pressure_method"),
        "caveats": {
            "velocity_convention": VELOCITY_CONVENTION_CAVEAT,
            "conformational_equilibrium": CONFORMATIONAL_EQUILIBRIUM_CAVEAT,
            "kappa_T": KAPPA_T_CAVEAT,
            "guardrails": GUARDRAIL_NOTE,
        },
        "formal_pass_fail": False,
        "density_margin_applied": False,
        "full_trajectory": full_window,
        "post_discard": retained_window,
    }


def _empirical_differences(mlx: np.ndarray, openmm: np.ndarray) -> dict[str, float]:
    """Compute marginal distribution differences matching run_dhfr_npt_physical.py."""
    x, y = np.sort(mlx), np.sort(openmm)
    support = np.union1d(x, y)
    counts = np.searchsorted(x, support, side="right") - np.searchsorted(y, support, side="right")
    return {
        "mean_mlx_minus_openmm": float(x.mean() - y.mean()),
        "wasserstein_1": float(np.abs(x - y).mean()),
        "max_empirical_cdf_gap": float(np.abs(counts).max() / x.size),
    }


def compare_engine_reports(
    mlx_dataset: Mapping[str, Any],
    openmm_dataset: Mapping[str, Any],
    mlx_report: Mapping[str, Any],
    openmm_report: Mapping[str, Any],
    *,
    historical_comparison: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare MLX and OpenMM post-discard windows without turning wide SEs into a pass.

    Args:
        mlx_dataset: Loaded MLX dataset dictionary.
        openmm_dataset: Loaded OpenMM dataset dictionary.
        mlx_report: Output of :func:`analyze_dataset` for MLX.
        openmm_report: Output of :func:`analyze_dataset` for OpenMM.
        historical_comparison: Optional ``comparison.json`` mapping for cross-checking.

    Returns:
        Structured comparison dictionary with SE-aware differences and caveats.
    """
    mlx_pd = mlx_report.get("post_discard")
    omm_pd = openmm_report.get("post_discard")
    if mlx_pd is None or omm_pd is None:
        return {"available": False, "reason": "missing_post_discard_window"}

    discard_mlx = int(mlx_pd["discard_through_step"])
    discard_omm = int(omm_pd["discard_through_step"])
    keep_mlx = np.asarray(mlx_dataset["steps"], dtype=np.int64) > discard_mlx
    keep_omm = np.asarray(openmm_dataset["steps"], dtype=np.int64) > discard_omm

    comparisons: dict[str, Any] = {}
    for key in HISTORICAL_OBSERVABLES:
        if key not in mlx_pd["observables"] or key not in omm_pd["observables"]:
            continue
        m_obs = mlx_pd["observables"][key]
        o_obs = omm_pd["observables"][key]
        m_mean = m_obs["summary"]["mean"]
        o_mean = o_obs["summary"]["mean"]
        diff = m_mean - o_mean

        m_se = m_obs["geyer_ips"].get("se_mean")
        o_se = o_obs["geyer_ips"].get("se_mean")
        comb_se = (
            math.hypot(m_se, o_se)
            if m_se is not None and o_se is not None
            else None
        )
        z_geyer = diff / comb_se if comb_se is not None and comb_se > 0.0 else None

        m_se_s = m_obs["sokal"].get("se_mean")
        o_se_s = o_obs["sokal"].get("se_mean")
        comb_se_s = (
            math.hypot(m_se_s, o_se_s)
            if m_se_s is not None and o_se_s is not None
            else None
        )

        # Raw arrays for exact Wasserstein-1 and max empirical CDF gap cross-check.
        m_arr = mlx_dataset["series"].get(key)
        if m_arr is not None:
            m_arr = m_arr[keep_mlx]
        o_arr = openmm_dataset["series"].get(key)
        if o_arr is not None:
            o_arr = o_arr[keep_omm]
        elif (
            key == "constraint_error_angstrom"
            and "constraint_error_angstrom"
            in openmm_dataset.get("post_discard_override_series", {})
        ):
            o_arr = openmm_dataset["post_discard_override_series"]["constraint_error_angstrom"]

        dist = (
            _empirical_differences(m_arr, o_arr)
            if m_arr is not None and o_arr is not None and m_arr.size == o_arr.size
            else None
        )

        m_status = m_obs["diagnostics"]["sampling_status"]
        o_status = o_obs["diagnostics"]["sampling_status"]
        if m_status.startswith("insufficient") or o_status.startswith("insufficient"):
            precision_status = "insufficient_statistical_evidence"
        elif m_status == "marginal" or o_status == "marginal":
            precision_status = "marginal_statistical_evidence"
        else:
            precision_status = "descriptive_only_no_equivalence_threshold"

        entry: dict[str, Any] = {
            "mean_mlx": m_mean,
            "mean_openmm": o_mean,
            "mean_mlx_minus_openmm": diff,
            "combined_se_geyer_ips": comb_se,
            "z_geyer_ips": z_geyer,
            "combined_se_sokal": comb_se_s,
            "mlx_ess_geyer_ips": m_obs["geyer_ips"].get("ess"),
            "openmm_ess_geyer_ips": o_obs["geyer_ips"].get("ess"),
            "mlx_sampling_status": m_status,
            "openmm_sampling_status": o_status,
            "comparison_precision_status": precision_status,
            "formal_pass_fail": False,
        }
        if dist is not None:
            entry["wasserstein_1"] = dist["wasserstein_1"]
            entry["max_empirical_cdf_gap"] = dist["max_empirical_cdf_gap"]
        if key in ("temperature_K", "kinetic_energy_kj_mol"):
            entry["caveat"] = VELOCITY_CONVENTION_CAVEAT
        comparisons[key] = entry

    cross_check = None
    if historical_comparison is not None:
        cross_check = _cross_check_historical_comparison(
            mlx_report, openmm_report, comparisons, historical_comparison
        )

    return {
        "available": True,
        "formal_pass_fail": False,
        "density_margin_applied": False,
        "velocity_convention_caveat": VELOCITY_CONVENTION_CAVEAT,
        "conformational_equilibrium_caveat": CONFORMATIONAL_EQUILIBRIUM_CAVEAT,
        "guardrail_note": GUARDRAIL_NOTE,
        "mlx_velocity_convention": mlx_report.get("velocity_convention"),
        "openmm_velocity_convention": openmm_report.get("velocity_convention"),
        "post_discard_differences": comparisons,
        "historical_cross_check": cross_check,
    }


def _cross_check_historical_comparison(
    mlx_report: Mapping[str, Any],
    openmm_report: Mapping[str, Any],
    comparisons: Mapping[str, Any],
    historical: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify exact reproduction of historical comparison.json summary statistics."""
    max_rel = 0.0
    max_abs = 0.0
    mismatches: list[str] = []
    fields = ("mean", "sample_std", "p05", "median", "p95", "second_minus_first_half_mean")

    def _record(label: str, actual: float, expected: float) -> None:
        nonlocal max_rel, max_abs
        abs_err = abs(actual - expected)
        rel_err = abs_err / max(1e-30, abs(expected))
        max_abs = max(max_abs, abs_err)
        max_rel = max(max_rel, rel_err)
        if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
            mismatches.append(f"{label}: actual={actual} expected={expected} abs={abs_err}")

    for eng, rep in (("mlx", mlx_report), ("openmm", openmm_report)):
        hist_pd = historical["engines"][eng]["analysis"]["post_discard"]
        cur_pd = rep["post_discard"]["observables"]
        for obs in HISTORICAL_OBSERVABLES:
            for field in fields:
                _record(
                    f"{eng}.post_discard.{obs}.{field}",
                    float(cur_pd[obs]["summary"][field]),
                    float(hist_pd[obs][field]),
                )

    for obs, hist_diff in historical.get("post_discard_differences", {}).items():
        if obs not in comparisons:
            continue
        cur_diff = comparisons[obs]
        for field in ("mean_mlx_minus_openmm", "wasserstein_1", "max_empirical_cdf_gap"):
            if field in cur_diff and field in hist_diff:
                _record(
                    f"diff.{obs}.{field}",
                    float(cur_diff[field]),
                    float(hist_diff[field]),
                )

    return {
        "matches": len(mismatches) == 0,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "mismatches": mismatches,
    }


def analyze_seed_dir(
    seed_dir: Path,
    *,
    discard_steps: int | None = None,
    verify_hashes: bool = True,
    min_blocks: int = 4,
    sokal_c: float = 5.0,
    mser_batch: int = 5,
    geweke_first: float = 0.1,
    geweke_last: float = 0.5,
    block_target_per_half: int = 4,
) -> dict[str, Any]:
    """Analyze a historical DHFR seed directory containing ``mlx/`` and ``openmm/``."""
    seed_dir = Path(seed_dir)
    if not seed_dir.is_dir():
        raise FileNotFoundError(seed_dir)

    comp_path = seed_dir / "comparison.json"
    historical_comp = (
        json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.is_file() else None
    )

    datasets: dict[str, dict[str, Any]] = {}
    reports: dict[str, dict[str, Any]] = {}
    for eng in ("mlx", "openmm"):
        eng_dir = seed_dir / eng
        rep_path = eng_dir / "report.json"
        rep_meta = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else None
        pd_path = eng_dir / "post_discard.npz"
        traj_path = eng_dir / "trajectory.npz"
        scalars_path = eng_dir / "scalars.npz"
        if traj_path.is_file():
            ds = load_dhfr_trajectory_npz(
                traj_path,
                engine=eng,
                report=rep_meta,
                post_discard_path=pd_path if pd_path.is_file() else None,
                verify_hashes=verify_hashes,
            )
        elif scalars_path.is_file():
            ds = load_dhfr_scalars_npz(
                scalars_path,
                engine=eng,
                report=rep_meta,
                verify_hashes=verify_hashes,
            )
        else:
            raise FileNotFoundError(
                f"neither trajectory.npz nor scalars.npz found under {eng_dir}"
            )
        datasets[eng] = ds
        reports[eng] = analyze_dataset(
            ds,
            discard_through_step=discard_steps,
            min_blocks=min_blocks,
            sokal_c=sokal_c,
            mser_batch=mser_batch,
            geweke_first=geweke_first,
            geweke_last=geweke_last,
            block_target_per_half=block_target_per_half,
        )

    comparison = compare_engine_reports(
        datasets["mlx"],
        datasets["openmm"],
        reports["mlx"],
        reports["openmm"],
        historical_comparison=historical_comp,
    )
    seed_val = reports["mlx"].get("seed")
    if seed_val is None:
        seed_val = reports["openmm"].get("seed")

    return {
        "schema": "mlx-atomistic.dhfr-npt-stats-seed.v1",
        "evidence": "project-derived",
        "historical_input_evidence": "historical-frozen",
        "seed_dir": str(seed_dir),
        "seed": seed_val,
        "formal_pass_fail": False,
        "density_margin_applied": False,
        "caveats": {
            "velocity_convention": VELOCITY_CONVENTION_CAVEAT,
            "conformational_equilibrium": CONFORMATIONAL_EQUILIBRIUM_CAVEAT,
            "kappa_T": KAPPA_T_CAVEAT,
            "guardrails": GUARDRAIL_NOTE,
        },
        "engines": reports,
        "comparison": comparison,
    }


def _fmt(val: float | None, precision: int = 3) -> str:
    """Format a float concisely for Markdown tables."""
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val:.{precision}f}"


def render_markdown_summary(seed_reports: Sequence[Mapping[str, Any]]) -> str:
    """Render a compact Markdown diagnostic summary for one or more DHFR seeds."""
    lines = [
        "# DHFR NPT Statistical Diagnostics",
        "",
        "Evidence class: `project-derived` computed read-only from `historical-frozen` runs.",
        "This report sets `formal_pass_fail: false` and applies no density margin "
        "or new threshold.",
        "",
        "## Scope and Scientific Caveats",
        "",
        f"- **Guardrails:** {GUARDRAIL_NOTE}",
        f"- **Velocity convention:** {VELOCITY_CONVENTION_CAVEAT}",
        f"- **Apparent compressibility:** {KAPPA_T_CAVEAT}",
        f"- **Conformational equilibrium:** {CONFORMATIONAL_EQUILIBRIUM_CAVEAT}",
        "",
    ]
    for srep in seed_reports:
        seed = srep.get("seed")
        comp = srep.get("comparison", {})
        xc = comp.get("historical_cross_check")
        lines.append(f"## Seed {seed}")
        lines.append("")
        if xc is not None:
            lines.append(
                f"Historical `comparison.json` cross-check: match=`{xc['matches']}`, "
                f"max_abs_err=`{xc['max_abs_error']:.3e}`, max_rel_err=`{xc['max_rel_error']:.3e}`."
            )
            lines.append("")
        lines.append("### Post-Discard Volume, Density, Energy, and Pressure")
        lines.append("")
        lines.append(
            "| Engine | Window (ps) | Obs | Mean | Std | Half-Diff (2nd-1st) | "
            "Geyer g | Geyer N_eff | Sokal tau | Sokal N_eff | FP Plateau | Drift z_adj | Status |"
        )
        lines.append(
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        )
        key_obs = (
            "volume_angstrom3",
            "density_g_cm3",
            "potential_energy_kj_mol",
            "temperature_K",
            "pressure_bar",
            "pressure_xx_bar",
            "pressure_yy_bar",
            "pressure_zz_bar",
            "lx_angstrom",
            "ly_angstrom",
            "lz_angstrom",
            "aspect_lx_lz",
            "aspect_ly_lz",
            "aspect_lx_ly",
            "constraint_error_angstrom",
        )
        for eng in ("mlx", "openmm"):
            pd = srep["engines"][eng].get("post_discard")
            if pd is None:
                continue
            win = (
                f"[{pd['first_time_ps']:.3f}, {pd['last_time_ps']:.3f}]"
                if pd["first_time_ps"] is not None and pd["last_time_ps"] is not None
                else "n/a"
            )
            for obs in key_obs:
                if obs not in pd["observables"]:
                    continue
                d = pd["observables"][obs]
                sm = d["summary"]
                gi = d["geyer_ips"]
                sk = d["sokal"]
                bl = d["blocking"]
                dr = d["linear_drift"]
                if obs == "density_g_cm3":
                    prec = 5
                elif obs in ("aspect_lx_lz", "aspect_ly_lz", "aspect_lx_ly"):
                    prec = 4
                elif obs == "constraint_error_angstrom":
                    prec = 7
                else:
                    prec = 2
                lines.append(
                    f"| {eng} | {win} | {obs} | {_fmt(sm['mean'], prec)} | "
                    f"{_fmt(sm['sample_std'], prec)} | "
                    f"{_fmt(sm['second_minus_first_half_mean'], prec)} | "
                    f"{_fmt(gi.get('statistical_inefficiency_g'), 2)} | "
                    f"{_fmt(gi.get('ess'), 2)} | "
                    f"{_fmt(sk.get('sokal_tau_int'), 2)} | "
                    f"{_fmt(sk.get('ess'), 2)} | "
                    f"{bl.get('plateau_observed')} | "
                    f"{_fmt(dr.get('autocorr_adjusted_z'), 2)} | "
                    f"`{d['diagnostics']['sampling_status']}` |"
                )
        lines.append("")
        lines.append("### Equilibration Window Diagnostics (Post-Discard)")
        lines.append("")
        lines.append(
            "| Engine | Obs | Half z (within-Geyer) | Half z (block) | "
            "Geweke z | Geweke reliable | MSER-5 discard idx | MSER-5 boundary |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for eng in ("mlx", "openmm"):
            pd = srep["engines"][eng].get("post_discard")
            if pd is None:
                continue
            for obs in (
                "volume_angstrom3",
                "density_g_cm3",
                "potential_energy_kj_mol",
                "pressure_bar",
            ):
                if obs not in pd["observables"]:
                    continue
                d = pd["observables"][obs]
                hw = d["half_window"]
                gw = d["geweke"]
                m5 = d.get("mser_5") or {}
                lines.append(
                    f"| {eng} | {obs} | {_fmt(hw.get('z_within_half_geyer'), 2)} | "
                    f"{_fmt(hw.get('z_block'), 2)} | "
                    f"{_fmt(gw.get('z_score'), 2)} | {gw.get('reliable')} | "
                    f"{m5.get('discard_index', 'n/a')} | {m5.get('at_search_boundary', 'n/a')} |"
                )
        lines.append("")
        lines.append("### Apparent Compressibility (Descriptive Only)")
        lines.append("")
        for eng in ("mlx", "openmm"):
            pd = srep["engines"][eng].get("post_discard")
            if pd and pd.get("apparent_kappa_T") and pd["apparent_kappa_T"].get("available"):
                kt = pd["apparent_kappa_T"]
                lines.append(
                    f"- **{eng}** post-discard apparent kappa_T = "
                    f"`{kt['apparent_kappa_T_bar_inv']:.3e} bar^-1` "
                    f"(detrended `{kt['detrended_apparent_kappa_T_bar_inv']:.3e} bar^-1`, "
                    f"volume Geyer N_eff = `{_fmt(kt['volume_ess_geyer_ips'], 2)}`, "
                    f"reliable=`{kt['reliable_estimate']}`). "
                    "Do NOT certify against bulk-water compressibility."
                )
        lines.append("")
        lines.append("### Barostat Acceptance (Quarter-by-Quarter)")
        lines.append("")
        for eng in ("mlx", "openmm"):
            for scope_label, win in (
                ("full", srep["engines"][eng]["full_trajectory"]),
                ("post-discard", srep["engines"][eng].get("post_discard")),
            ):
                if not win:
                    continue
                acc = win.get("barostat_acceptance")
                if acc and acc.get("available"):
                    ov = acc["overall"]
                    q_str = ", ".join(
                        f"Q{q['quarter']}={q['accepted']}/{q['attempts']} "
                        f"({q['acceptance_rate']:.3f})"
                        for q in ov["quarters"]
                    )
                    lines.append(
                        f"- **{eng} ({scope_label})**: total `{ov['accepted']}/{ov['attempts']}` "
                        f"(`{ov['acceptance_rate']:.3f}`): {q_str}"
                    )
        lines.append("")
    return "\n".join(lines)


def _compact_seed_summary(seed_report: Mapping[str, Any]) -> dict[str, Any]:
    """Extract key diagnostic highlights for summary.json."""
    engines_out = {}
    for eng in ("mlx", "openmm"):
        rep = seed_report["engines"][eng]
        pd = rep.get("post_discard")
        full = rep["full_trajectory"]
        pd_highlights = {}
        if pd is not None:
            for key in (
                "volume_angstrom3",
                "density_g_cm3",
                "temperature_K",
                "pressure_bar",
                "potential_energy_kj_mol",
                "lx_angstrom",
                "ly_angstrom",
                "lz_angstrom",
                "aspect_lx_lz",
                "aspect_ly_lz",
                "aspect_lx_ly",
            ):
                if key not in pd["observables"]:
                    continue
                d = pd["observables"][key]
                pd_highlights[key] = {
                    "mean": d["summary"]["mean"],
                    "sample_std": d["summary"]["sample_std"],
                    "second_minus_first_half_mean": d["summary"]["second_minus_first_half_mean"],
                    "geyer_g": d["geyer_ips"].get("statistical_inefficiency_g"),
                    "geyer_ess": d["geyer_ips"].get("ess"),
                    "sokal_tau_int": d["sokal"].get("sokal_tau_int"),
                    "sokal_ess": d["sokal"].get("ess"),
                    "blocking_status": d["blocking"].get("status"),
                    "drift_z_adj": d["linear_drift"].get("autocorr_adjusted_z"),
                    "half_z_within_geyer": d["half_window"].get("z_within_half_geyer"),
                    "half_z_block": d["half_window"].get("z_block"),
                    "geweke_z": d["geweke"].get("z_score"),
                    "mser_5_discard_index": (
                        None
                        if d.get("mser_5") is None
                        else d["mser_5"].get("discard_index")
                    ),
                    "sampling_status": d["diagnostics"]["sampling_status"],
                }
        engines_out[eng] = {
            "artifact_check": rep["artifact_check"],
            "velocity_convention": rep["velocity_convention"],
            "full_window_status": full["window_status"],
            "post_discard_window_status": None if pd is None else pd["window_status"],
            "post_discard_apparent_kappa_T": None if pd is None else pd["apparent_kappa_T"],
            "full_acceptance": (
                None
                if not full.get("barostat_acceptance")
                else full["barostat_acceptance"].get("overall")
            ),
            "post_discard_highlights": pd_highlights,
        }
    return {
        "seed": seed_report["seed"],
        "seed_dir": seed_report["seed_dir"],
        "historical_cross_check": seed_report["comparison"].get("historical_cross_check"),
        "formal_pass_fail": False,
        "engines": engines_out,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--seed-dir",
        type=Path,
        action="append",
        help="Read-only historical DHFR seed directory containing mlx/ and openmm/.",
    )
    source.add_argument(
        "--input",
        type=Path,
        help="Generic scalar .npz or .json file.",
    )
    parser.add_argument("--out-dir", type=Path, help="Output directory for JSON and Markdown.")
    parser.add_argument("--out-json", type=Path, help="Single JSON output path.")
    parser.add_argument("--discard-steps", type=int, help="Exclusive discard step bound.")
    parser.add_argument("--dt-ps", type=float, help="Optional timestep override (ps).")
    parser.add_argument(
        "--total-mass-dalton", type=float, help="Optional total mass override (dalton)."
    )
    parser.add_argument("--label", type=str, help="Dataset label for --input mode.")
    parser.add_argument(
        "--velocity-convention",
        type=str,
        default="unspecified",
        help="Velocity convention label for --input mode.",
    )
    parser.add_argument(
        "--no-verify-hashes",
        action="store_true",
        help="Skip SHA-256 verification against report.json.",
    )
    parser.add_argument("--min-blocks", type=int, default=4)
    parser.add_argument("--sokal-c", type=float, default=5.0)
    parser.add_argument("--mser-batch", type=int, default=5)
    parser.add_argument("--geweke-first", type=float, default=0.1)
    parser.add_argument("--geweke-last", type=float, default=0.5)
    parser.add_argument("--block-target-per-half", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for standalone NPT scalar time-series diagnostics."""
    args = _parse_args(argv)
    if args.seed_dir:
        seed_reports = []
        for sdir in args.seed_dir:
            srep = _json_sanitize(
                analyze_seed_dir(
                    sdir,
                    discard_steps=args.discard_steps,
                    verify_hashes=not args.no_verify_hashes,
                    min_blocks=args.min_blocks,
                    sokal_c=args.sokal_c,
                    mser_batch=args.mser_batch,
                    geweke_first=args.geweke_first,
                    geweke_last=args.geweke_last,
                    block_target_per_half=args.block_target_per_half,
                )
            )
            seed_reports.append(srep)
            if args.out_dir is not None:
                seed_name = Path(sdir).name
                _atomic_write_json(args.out_dir / f"{seed_name}.json", srep)
        summary_payload = _json_sanitize(
            {
                "schema": "mlx-atomistic.dhfr-npt-stats-summary.v1",
                "evidence": "project-derived",
                "historical_input_evidence": "historical-frozen",
                "formal_pass_fail": False,
                "density_margin_applied": False,
                "caveats": {
                    "velocity_convention": VELOCITY_CONVENTION_CAVEAT,
                    "conformational_equilibrium": CONFORMATIONAL_EQUILIBRIUM_CAVEAT,
                    "kappa_T": KAPPA_T_CAVEAT,
                    "guardrails": GUARDRAIL_NOTE,
                },
                "seeds": [_compact_seed_summary(sr) for sr in seed_reports],
            }
        )
        if args.out_dir is not None:
            _atomic_write_json(args.out_dir / "summary.json", summary_payload)
            _atomic_write_text(
                args.out_dir / "summary.md",
                render_markdown_summary(seed_reports),
            )
            print(args.out_dir / "summary.json")
        if args.out_json is not None:
            payload = seed_reports[0] if len(seed_reports) == 1 else summary_payload
            _atomic_write_json(args.out_json, payload)
            print(args.out_json)
        if args.out_dir is None and args.out_json is None:
            print(json.dumps(summary_payload, indent=2, sort_keys=True))
        return 0

    dataset = load_generic_scalar_series(
        args.input,
        dt_ps=args.dt_ps,
        total_mass_dalton=args.total_mass_dalton,
        velocity_convention=args.velocity_convention,
        label=args.label,
    )
    report = _json_sanitize(
        analyze_dataset(
            dataset,
            discard_through_step=args.discard_steps,
            min_blocks=args.min_blocks,
            sokal_c=args.sokal_c,
            mser_batch=args.mser_batch,
            geweke_first=args.geweke_first,
            geweke_last=args.geweke_last,
            block_target_per_half=args.block_target_per_half,
        )
    )
    if args.out_dir is not None:
        _atomic_write_json(args.out_dir / "report.json", report)
        print(args.out_dir / "report.json")
    if args.out_json is not None:
        _atomic_write_json(args.out_json, report)
        print(args.out_json)
    if args.out_dir is None and args.out_json is None:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
