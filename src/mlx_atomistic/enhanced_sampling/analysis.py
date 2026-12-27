"""Post-processing analysis for MBAR reweighting and metadynamics convergence."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import logsumexp

from mlx_atomistic import _admission
from mlx_atomistic.enhanced_sampling._mbar_helpers import (
    _basin_diff_workspace_bytes,
    _bin_expectation_2d_workspace_bytes,
    _inspect_real_array,
    _is_heterogeneous_g_k,
    _woodbury_identified_spectral_factor,
)
from mlx_atomistic.enhanced_sampling.mbar import (
    MBARResult,
    PMF2DResult,
    _bin_axis,
    _finalize_mbar_reporting_problem,
    _inspect_mbar_reporting_problem,
    _require_identified_mbar,
)

if TYPE_CHECKING:
    from mlx_atomistic.enhanced_sampling.metadynamics import MetadynamicsResult


def _freeze_array(value: object, *, dtype: np.dtype[Any] | type[Any]) -> np.ndarray:
    arr = np.array(value, dtype=dtype, copy=True)
    arr.flags.writeable = False
    return arr


def _validate_real_scalar(value: object, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a real scalar"
        raise ValueError(msg)
    scalar = float(value)
    if not math.isfinite(scalar):
        msg = f"{name} must be finite"
        raise ValueError(msg)
    return scalar


def _validate_positive_scalar(value: object, *, name: str) -> float:
    scalar = _validate_real_scalar(value, name=name)
    if scalar <= 0.0:
        msg = f"{name} must be positive"
        raise ValueError(msg)
    return scalar


def _validate_int_scalar(value: object, *, name: str, minimum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer"
        raise ValueError(msg)
    result = int(value)
    if minimum is not None and result < minimum:
        msg = f"{name} must be at least {minimum}, got {result}"
        raise ValueError(msg)
    return result


def _as_finite_float64_array(value: object, *, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must be a real numeric array"
        raise ValueError(msg)
    if np.issubdtype(raw.dtype, np.complexfloating):
        msg = f"{name} must be a real numeric array"
        raise ValueError(msg)
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def _as_int64_array(value: object, *, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        msg = f"{name} must contain integer values"
        raise ValueError(msg)
    return np.asarray(raw, dtype=np.int64)


def _validate_bool_mask(value: object, *, length: int, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype != np.bool_ or arr.shape != (length,):
        msg = f"{name} must be a boolean array with shape ({length},)"
        raise ValueError(msg)
    return arr


def _validate_bins_2d(bins: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(bins, (bool, np.bool_)):
        msg = "bins must be a positive integer or a 2-tuple of positive integers"
        raise ValueError(msg)
    if isinstance(bins, (int, np.integer)):
        b_val = int(bins)
        if b_val < 1:
            msg = "bins must be at least 1"
            raise ValueError(msg)
        return b_val, b_val
    if not isinstance(bins, Sequence) or isinstance(bins, (str, bytes)) or len(bins) != 2:
        msg = "bins must be a positive integer or a 2-tuple of positive integers"
        raise ValueError(msg)
    b0 = _validate_int_scalar(bins[0], name="bins[0]", minimum=1)
    b1 = _validate_int_scalar(bins[1], name="bins[1]", minimum=1)
    return b0, b1


def _validate_ranges(
    ranges: Sequence[tuple[float, float]],
    *,
    expected_dim: int,
    name: str,
) -> tuple[tuple[float, float], ...]:
    if isinstance(ranges, (str, bytes)) or not isinstance(ranges, Sequence):
        msg = f"{name} must be a sequence of (low, high) pairs"
        raise ValueError(msg)
    if len(ranges) != expected_dim:
        msg = f"{name} must have length {expected_dim}, got {len(ranges)}"
        raise ValueError(msg)
    parsed: list[tuple[float, float]] = []
    for axis, bounds in enumerate(ranges):
        if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence) or len(bounds) != 2:
            msg = f"{name}[{axis}] must be a (low, high) pair"
            raise ValueError(msg)
        lo = _validate_real_scalar(bounds[0], name=f"{name}[{axis}][0]")
        hi = _validate_real_scalar(bounds[1], name=f"{name}[{axis}][1]")
        if not lo < hi:
            msg = f"{name}[{axis}] must satisfy low < high, got ({lo}, {hi})"
            raise ValueError(msg)
        parsed.append((lo, hi))
    return tuple(parsed)


def _apply_g_k_sandwich(
    var_woodbury: float,
    z_vec: np.ndarray,
    *,
    q_mat: np.ndarray,
    eigvecs: np.ndarray,
    alpha: np.ndarray,
    counts_k: np.ndarray,
    g_k: np.ndarray | None,
    sparse_updates: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    dense_v: np.ndarray | None = None,
) -> float:
    """Scale a Woodbury variance by scalar or heterogeneous per-window g_k."""

    if var_woodbury <= 0.0 or g_k is None:
        return max(var_woodbury, 0.0)
    sampled_g = g_k[counts_k > 0]
    if np.allclose(sampled_g, sampled_g[0]):
        return max(float(sampled_g[0]) * var_woodbury, 0.0)

    coeff = eigvecs @ (alpha * z_vec)
    psi = q_mat @ coeff
    if dense_v is not None:
        psi = psi + dense_v
    if sparse_updates is not None:
        for indices, values in sparse_updates:
            psi[indices] += values

    var_g = 0.0
    var_1 = 0.0
    offset = 0
    for k_idx, n_val in enumerate(counts_k.tolist()):
        if n_val > 0:
            psi_k = psi[offset : offset + n_val]
            centered = psi_k - float(np.mean(psi_k))
            ss = float(np.dot(centered, centered))
            var_1 += ss
            var_g += float(g_k[k_idx]) * ss
            offset += n_val
    if var_1 > 0.0:
        return max(var_woodbury * (var_g / var_1), 0.0)
    return max(var_woodbury * float(np.max(g_k[counts_k > 0])), 0.0)


@dataclass(frozen=True)
class BinExpectation2DResult:
    """MBAR-reweighted 2D conditional expectation and optional entropy decomposition.

    Args:
        edges_x: Bin edges along the first CV axis, shape ``(M_x + 1,)``.
        edges_y: Bin edges along the second CV axis, shape ``(M_y + 1,)``.
        centers_x: Bin centers along the first CV axis, shape ``(M_x,)``.
        centers_y: Bin centers along the second CV axis, shape ``(M_y,)``.
        mean: Conditional expectation ``<A>_m`` per bin, shape ``(M_x, M_y)``.
            Empty bins are ``NaN``.
        uncertainty: Asymptotic Woodbury 1-sigma uncertainty of ``mean``, shape
            ``(M_x, M_y)``. Empty bins are ``NaN``.
        counts: Raw sample counts per bin, shape ``(M_x, M_y)``.
        neff: Kish effective sample size per bin, shape ``(M_x, M_y)``.
        minus_ts: Optional relative entropic contribution
            ``(F_m - F_ref) - (<A>_m - <A>_ref)`` shifted to ``pmf.ref_bin``
            when ``pmf`` is supplied, shape ``(M_x, M_y)``. Empty bins are
            ``NaN``.
        minus_ts_uncertainty: Optional correlated Woodbury 1-sigma uncertainty
            of ``minus_ts``, shape ``(M_x, M_y)``. Empty bins are ``NaN``.
    """

    edges_x: np.ndarray
    edges_y: np.ndarray
    centers_x: np.ndarray
    centers_y: np.ndarray
    mean: np.ndarray
    uncertainty: np.ndarray
    counts: np.ndarray
    neff: np.ndarray
    minus_ts: np.ndarray | None = None
    minus_ts_uncertainty: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "edges_x", _freeze_array(self.edges_x, dtype=np.float64))
        object.__setattr__(self, "edges_y", _freeze_array(self.edges_y, dtype=np.float64))
        object.__setattr__(self, "centers_x", _freeze_array(self.centers_x, dtype=np.float64))
        object.__setattr__(self, "centers_y", _freeze_array(self.centers_y, dtype=np.float64))
        object.__setattr__(self, "mean", _freeze_array(self.mean, dtype=np.float64))
        object.__setattr__(
            self, "uncertainty", _freeze_array(self.uncertainty, dtype=np.float64)
        )
        object.__setattr__(self, "counts", _freeze_array(self.counts, dtype=np.int64))
        object.__setattr__(self, "neff", _freeze_array(self.neff, dtype=np.float64))
        if self.minus_ts is not None:
            object.__setattr__(
                self, "minus_ts", _freeze_array(self.minus_ts, dtype=np.float64)
            )
        if self.minus_ts_uncertainty is not None:
            object.__setattr__(
                self,
                "minus_ts_uncertainty",
                _freeze_array(self.minus_ts_uncertainty, dtype=np.float64),
            )


def _validate_matching_pmf(
    pmf: PMF2DResult,
    *,
    edges_x: np.ndarray,
    edges_y: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int], float]:
    if not isinstance(pmf, PMF2DResult):
        msg = "pmf must be a PMF2DResult instance"
        raise TypeError(msg)
    kbt_val = _validate_positive_scalar(pmf.kbt, name="pmf.kbt")
    phi_edges = _as_finite_float64_array(pmf.phi_edges, name="pmf.phi_edges")
    psi_edges = _as_finite_float64_array(pmf.psi_edges, name="pmf.psi_edges")
    if phi_edges.shape != edges_x.shape or not np.allclose(
        phi_edges, edges_x, rtol=0.0, atol=1e-12
    ):
        msg = "pmf.phi_edges must match the requested x bin grid"
        raise ValueError(msg)
    if psi_edges.shape != edges_y.shape or not np.allclose(
        psi_edges, edges_y, rtol=0.0, atol=1e-12
    ):
        msg = "pmf.psi_edges must match the requested y bin grid"
        raise ValueError(msg)

    pmf_counts = _as_int64_array(pmf.counts, name="pmf.counts")
    if pmf_counts.shape != counts.shape or not np.array_equal(pmf_counts, counts):
        msg = "pmf.counts must match the histogram counts of cv_samples"
        raise ValueError(msg)

    raw_fe = np.asarray(pmf.free_energy)
    if raw_fe.dtype == np.bool_ or not np.issubdtype(raw_fe.dtype, np.number):
        msg = "pmf.free_energy must be a real numeric array"
        raise ValueError(msg)
    if np.issubdtype(raw_fe.dtype, np.complexfloating):
        msg = "pmf.free_energy must be a real numeric array"
        raise ValueError(msg)
    pmf_fe = np.asarray(raw_fe, dtype=np.float64)
    if pmf_fe.shape != counts.shape:
        msg = f"pmf.free_energy must have shape {counts.shape}, got {pmf_fe.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(pmf_fe[counts > 0])):
        msg = "pmf.free_energy must be finite on all occupied bins"
        raise ValueError(msg)

    if not isinstance(pmf.ref_bin, Sequence) or len(pmf.ref_bin) != 2:
        msg = "pmf.ref_bin must be a 2-tuple of integer bin indices"
        raise ValueError(msg)
    r0 = _validate_int_scalar(pmf.ref_bin[0], name="pmf.ref_bin[0]", minimum=0)
    r1 = _validate_int_scalar(pmf.ref_bin[1], name="pmf.ref_bin[1]", minimum=0)
    if r0 >= counts.shape[0] or r1 >= counts.shape[1]:
        msg = f"pmf.ref_bin {(r0, r1)} is out of bounds for grid shape {counts.shape}"
        raise ValueError(msg)
    if counts[r0, r1] <= 0 or not np.isfinite(pmf_fe[r0, r1]):
        msg = f"pmf.ref_bin {(r0, r1)} must refer to an occupied finite bin"
        raise ValueError(msg)
    return pmf_fe, (r0, r1), kbt_val


def bin_expectation_2d_from_mbar(
    observable: np.ndarray,
    cv_samples: np.ndarray,
    mbar: MBARResult,
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    bins: int | tuple[int, int] = 36,
    ranges: tuple[tuple[float, float], tuple[float, float]] = (
        (-np.pi, np.pi),
        (-np.pi, np.pi),
    ),
    statistical_inefficiencies: float | np.ndarray | None = None,
    pmf: PMF2DResult | None = None,
) -> BinExpectation2DResult:
    """Compute MBAR-reweighted 2D bin expectations and Woodbury uncertainties.

    For each occupied bin ``m``, evaluates the conditional expectation
    ``<A>_m = sum_{n in B_m} w_n A_n / sum_{n in B_m} w_n`` using
    ``mbar.log_weights`` (for the target distribution configured in
    `solve_mbar`, zero reduced potential by default or an explicit
    ``target_u_n``) and computes its asymptotic 1-sigma uncertainty by
    projecting the delta-method influence vector
    ``(A_n - <A>_m) * w_n / P_m`` through the Woodbury spectral factor with
    optional ``g_k`` stratified sandwich scaling.

    When ``pmf`` is provided on the same grid, also computes the relative
    entropic contribution ``minus_ts = (F_m - F_ref) - (<A>_m - <A>_ref)``
    anchored at ``pmf.ref_bin`` so that ``minus_ts[ref_bin] == 0.0`` and the
    result is invariant to additive shifts in ``observable``. Its correlated
    1-sigma uncertainty ``minus_ts_uncertainty`` accounts for the exact MBAR
    covariance between ``F_m - F_ref`` and ``<A>_m - <A>_ref``. For
    solver-produced results, ``u_kn`` and ``n_k`` must match the solved
    problem. Re-solve with ``solve_mbar(u_kn, n_k, target_u_n=...)`` when using
    shifted potentials or a different target. Refuses unconverged solves or
    disconnected sampled overlap graphs under the shared Woodbury null cutoff.
    Passing that check cannot prove physical sampling convergence.

    Args:
        observable: Per-frame scalar observable ``A_n`` of shape ``(N,)``,
            ordered contiguously by state matching ``n_k``.
        cv_samples: Two-dimensional CV coordinates of shape ``(N, 2)``,
            ordered contiguously by state matching ``n_k``.
        mbar: Converged ``MBARResult`` matching ``u_kn`` and ``n_k``.
        u_kn: Reduced potential energies of shape ``(K, N)``.
        n_k: Non-negative integer sample counts per state of shape ``(K,)``.
        bins: Histogram bin count (int or ``(M_x, M_y)``). Defaults to ``36``.
        ranges: Axis bounds ``((x_lo, x_hi), (y_lo, y_hi))``.
            Defaults to ``((-pi, pi), (-pi, pi))``.
        statistical_inefficiencies: Optional scalar or per-window array ``g_k``
            (values ``>= 1.0``) scaling asymptotic variance for correlated
            samples. Defaults to ``None``.
        pmf: Optional ``PMF2DResult`` on the same bin grid. When provided,
            ``minus_ts`` and ``minus_ts_uncertainty`` are populated.
            Defaults to ``None``.

    Returns:
        ``BinExpectation2DResult`` with read-only FP64 outputs.

    Raises:
        TypeError: If ``mbar`` or ``pmf`` has the wrong type.
        ValueError: If inputs contain booleans, non-finite values, mismatched
            shapes or solved potentials, invalid ranges, empty histograms, or
            incompatible ``pmf``.
        MemoryError: If the forecasted workspace exceeds the shared memory
            budget.
    """

    raw_u, counts_k, u_cast_bytes, g_k, raw_lw, raw_fe = _inspect_mbar_reporting_problem(
        mbar,
        u_kn,
        n_k,
        statistical_inefficiencies,
    )
    k_states, n_total = int(raw_u.shape[0]), int(raw_u.shape[1])

    raw_obs, obs_cast_bytes = _inspect_real_array(observable, name="observable")
    if raw_obs.shape != (n_total,):
        msg = f"observable must have shape ({n_total},), got {raw_obs.shape}"
        raise ValueError(msg)

    raw_samples, cv_cast_bytes = _inspect_real_array(cv_samples, name="cv_samples")
    if raw_samples.shape != (n_total, 2):
        msg = f"cv_samples must have shape ({n_total}, 2), got {raw_samples.shape}"
        raise ValueError(msg)

    n_x, n_y = _validate_bins_2d(bins)
    (x_lo, x_hi), (y_lo, y_hi) = _validate_ranges(ranges, expected_dim=2, name="ranges")
    if pmf is not None:
        if not isinstance(pmf, PMF2DResult):
            msg = "pmf must be a PMF2DResult instance"
            raise TypeError(msg)
        _validate_positive_scalar(pmf.kbt, name="pmf.kbt")

    k_sampled = int(np.count_nonzero(counts_k > 0))
    _require_identified_mbar(mbar, n_sampled=k_sampled)
    _admission.admit(
        additional_bytes=_bin_expectation_2d_workspace_bytes(
            k_states=k_states,
            k_sampled=k_sampled,
            n_total=n_total,
            n_x=n_x,
            n_y=n_y,
            u_cast_bytes=u_cast_bytes,
            cv_cast_bytes=cv_cast_bytes,
            obs_cast_bytes=obs_cast_bytes,
            has_pmf=pmf is not None,
            heterogeneous_g_k=_is_heterogeneous_g_k(g_k, counts_k),
        )
    )

    u, log_w, free_energies = _finalize_mbar_reporting_problem(
        mbar, raw_u, counts_k, raw_lw, raw_fe
    )
    del raw_u, raw_lw, raw_fe

    obs = raw_obs if raw_obs.dtype == np.float64 else np.asarray(raw_obs, dtype=np.float64)
    del raw_obs
    if not np.all(np.isfinite(obs)):
        msg = "observable must contain only finite values"
        raise ValueError(msg)

    samples = (
        raw_samples
        if raw_samples.dtype == np.float64
        else np.asarray(raw_samples, dtype=np.float64)
    )
    del raw_samples
    if not np.all(np.isfinite(samples)):
        msg = "cv_samples must contain only finite values"
        raise ValueError(msg)

    edges_x, idx_x = _bin_axis(samples[:, 0], x_lo, x_hi, n_x)
    edges_y, idx_y = _bin_axis(samples[:, 1], y_lo, y_hi, n_y)
    centers_x = 0.5 * (edges_x[:-1] + edges_x[1:])
    centers_y = 0.5 * (edges_y[:-1] + edges_y[1:])

    in_bounds = (idx_x >= 0) & (idx_y >= 0)
    flat_idx = np.where(in_bounds, idx_x * n_y + idx_y, -1)
    n_bins = n_x * n_y

    counts = np.zeros((n_x, n_y), dtype=np.int64)
    np.add.at(counts, (idx_x[in_bounds], idx_y[in_bounds]), 1)
    occupied = np.flatnonzero(counts.ravel() > 0)
    if occupied.size == 0:
        msg = "no samples fell inside the specified histogram ranges"
        raise ValueError(msg)

    pmf_fe: np.ndarray | None = None
    ref_bin: tuple[int, int] | None = None
    kbt_val = 0.0
    if pmf is not None:
        pmf_fe, ref_bin, kbt_val = _validate_matching_pmf(
            pmf,
            edges_x=edges_x,
            edges_y=edges_y,
            counts=counts,
        )

    valid_samples = np.flatnonzero(in_bounds)
    order = np.argsort(flat_idx[valid_samples], kind="mergesort")
    sorted_samples = valid_samples[order]
    sorted_bins = flat_idx[sorted_samples]
    split_starts = np.searchsorted(sorted_bins, occupied)
    split_ends = np.searchsorted(sorted_bins, occupied, side="right")

    mean_flat = np.full(n_bins, np.nan, dtype=np.float64)
    neff_flat = np.zeros(n_bins, dtype=np.float64)
    bin_log_z = np.full(n_bins, -np.inf, dtype=np.float64)

    for b_idx, start, end in zip(
        occupied.tolist(), split_starts.tolist(), split_ends.tolist(), strict=True
    ):
        s_idx = sorted_samples[start:end]
        lw_bin = log_w[s_idx]
        lz = float(logsumexp(lw_bin))
        bin_log_z[b_idx] = lz
        w_norm = np.exp(lw_bin - lz)
        mean_flat[b_idx] = float(np.dot(w_norm, obs[s_idx]))
        neff_flat[b_idx] = 1.0 / float(np.dot(w_norm, w_norm))

    pmf_contrast: np.ndarray | None = None
    ref_flat = -1
    if pmf_fe is not None and ref_bin is not None:
        r0, r1 = ref_bin
        ref_flat = r0 * n_y + r1
        pmf_fe_flat = pmf_fe.ravel()
        pmf_contrast = pmf_fe_flat[occupied] - pmf_fe_flat[ref_flat]
        expected_contrast = -kbt_val * (bin_log_z[occupied] - bin_log_z[ref_flat])
        if not np.allclose(
            pmf_contrast,
            expected_contrast,
            rtol=1e-9,
            atol=1e-9 * max(1.0, kbt_val),
        ):
            msg = (
                "pmf.free_energy contrasts do not match mbar.log_weights on occupied bins. "
                "Compute pmf with the same MBARResult target distribution"
            )
            raise ValueError(msg)

    q_mat, eigvecs, alpha = _woodbury_identified_spectral_factor(free_energies, u, counts_k)

    var_mean_flat = np.full(n_bins, np.nan, dtype=np.float64)
    minus_ts_flat: np.ndarray | None = None
    var_ts_flat: np.ndarray | None = None
    ref_samples = np.empty((0,), dtype=np.int64)
    v_ref_ts = np.empty((0,), dtype=np.float64)
    sum_v2_ref_ts = 0.0
    z_ref_ts = np.empty((0,), dtype=np.float64)

    if pmf_contrast is not None:
        minus_ts_flat = np.full(n_bins, np.nan, dtype=np.float64)
        var_ts_flat = np.full(n_bins, np.nan, dtype=np.float64)
        minus_ts_flat[occupied] = pmf_contrast - (mean_flat[occupied] - mean_flat[ref_flat])
        minus_ts_flat[ref_flat] = 0.0
        var_ts_flat[ref_flat] = 0.0

        ref_pos = int(np.searchsorted(occupied, ref_flat))
        ref_samples = sorted_samples[split_starts[ref_pos] : split_ends[ref_pos]]
        w_ref = np.exp(log_w[ref_samples] - bin_log_z[ref_flat])
        v_ref_ts = w_ref * (kbt_val + (obs[ref_samples] - mean_flat[ref_flat]))
        sum_v2_ref_ts = float(np.dot(v_ref_ts, v_ref_ts))
        z_ref_ts = (v_ref_ts @ q_mat[ref_samples]) @ eigvecs

    for b_idx, start, end in zip(
        occupied.tolist(), split_starts.tolist(), split_ends.tolist(), strict=True
    ):
        s_idx = sorted_samples[start:end]
        w_bin = np.exp(log_w[s_idx] - bin_log_z[b_idx])
        obs_centered = obs[s_idx] - mean_flat[b_idx]
        v_bin = w_bin * obs_centered
        sum_v2 = float(np.dot(v_bin, v_bin))
        z_bin = (v_bin @ q_mat[s_idx]) @ eigvecs
        var_wb = max(sum_v2 + float(np.sum(alpha * z_bin * z_bin)), 0.0)
        var_mean_flat[b_idx] = _apply_g_k_sandwich(
            var_wb,
            z_bin,
            q_mat=q_mat,
            eigvecs=eigvecs,
            alpha=alpha,
            counts_k=counts_k,
            g_k=g_k,
            sparse_updates=((s_idx, v_bin),),
        )

        if var_ts_flat is not None and b_idx != ref_flat:
            v_bin_ts = -w_bin * (kbt_val + obs_centered)
            sum_v2_ts = float(np.dot(v_bin_ts, v_bin_ts)) + sum_v2_ref_ts
            z_ts = (v_bin_ts @ q_mat[s_idx]) @ eigvecs + z_ref_ts
            var_ts_wb = max(sum_v2_ts + float(np.sum(alpha * z_ts * z_ts)), 0.0)
            var_ts_flat[b_idx] = _apply_g_k_sandwich(
                var_ts_wb,
                z_ts,
                q_mat=q_mat,
                eigvecs=eigvecs,
                alpha=alpha,
                counts_k=counts_k,
                g_k=g_k,
                sparse_updates=((s_idx, v_bin_ts), (ref_samples, v_ref_ts)),
            )

    uncertainty_flat = np.where(
        np.isfinite(var_mean_flat),
        np.sqrt(np.maximum(var_mean_flat, 0.0)),
        np.nan,
    )
    minus_ts_arr: np.ndarray | None = None
    minus_ts_se_arr: np.ndarray | None = None
    if minus_ts_flat is not None and var_ts_flat is not None:
        minus_ts_arr = minus_ts_flat.reshape(n_x, n_y)
        ts_se_flat = np.where(
            np.isfinite(var_ts_flat),
            np.sqrt(np.maximum(var_ts_flat, 0.0)),
            np.nan,
        )
        ts_se_flat[ref_flat] = 0.0
        minus_ts_se_arr = ts_se_flat.reshape(n_x, n_y)

    return BinExpectation2DResult(
        edges_x=edges_x,
        edges_y=edges_y,
        centers_x=centers_x,
        centers_y=centers_y,
        mean=mean_flat.reshape(n_x, n_y),
        uncertainty=uncertainty_flat.reshape(n_x, n_y),
        counts=counts,
        neff=neff_flat.reshape(n_x, n_y),
        minus_ts=minus_ts_arr,
        minus_ts_uncertainty=minus_ts_se_arr,
    )


def basin_free_energy_difference(
    mbar: MBARResult,
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    kbt: float,
    statistical_inefficiencies: float | np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute the free-energy difference between two arbitrary sample masks.

    Evaluates ``Delta F_{A->B} = -kbt * ln(P_B / P_A)`` using
    ``mbar.log_weights`` (for the target distribution configured in
    `solve_mbar`, zero reduced potential by default or an explicit
    ``target_u_n``) and computes its exact correlated Woodbury 1-sigma standard
    error. For solver-produced results, ``u_kn`` and ``n_k`` must match the
    solved problem. Re-solve with ``solve_mbar(u_kn, n_k, target_u_n=...)``
    when using shifted potentials or a different target. Refuses unconverged
    solves or disconnected sampled overlap graphs under the shared Woodbury
    null cutoff. Passing that check cannot prove physical sampling convergence.

    Args:
        mbar: Converged ``MBARResult`` matching ``u_kn`` and ``n_k``.
        u_kn: Reduced potential energies of shape ``(K, N)``.
        n_k: Non-negative integer sample counts per state of shape ``(K,)``.
        mask_a: Boolean sample mask defining basin A, shape ``(N,)``.
        mask_b: Boolean sample mask defining basin B, shape ``(N,)``.
        kbt: Positive finite thermal energy ``k_B * T``.
        statistical_inefficiencies: Optional scalar or per-window array ``g_k``
            (values ``>= 1.0``) scaling asymptotic variance for correlated
            samples. Defaults to ``None``.

    Returns:
        Tuple ``(delta_f, standard_error)`` in the same energy units as ``kbt``.

    Raises:
        TypeError: If ``mbar`` is not an ``MBARResult``.
        ValueError: If masks are empty, non-boolean, wrong shape, or if inputs
            contain non-finite, mismatched solved potentials or counts, or
            out-of-range values.
        MemoryError: If the forecasted workspace exceeds the shared memory
            budget.
    """

    raw_u, counts_k, u_cast_bytes, g_k, raw_lw, raw_fe = _inspect_mbar_reporting_problem(
        mbar,
        u_kn,
        n_k,
        statistical_inefficiencies,
    )
    k_states, n_total = int(raw_u.shape[0]), int(raw_u.shape[1])
    kbt_val = _validate_positive_scalar(kbt, name="kbt")

    arr_a = _validate_bool_mask(mask_a, length=n_total, name="mask_a")
    arr_b = _validate_bool_mask(mask_b, length=n_total, name="mask_b")
    mask_cast_bytes = (
        (0 if isinstance(mask_a, np.ndarray) and mask_a.dtype == np.bool_ else n_total)
        + (0 if isinstance(mask_b, np.ndarray) and mask_b.dtype == np.bool_ else n_total)
    )
    k_sampled = int(np.count_nonzero(counts_k > 0))
    _require_identified_mbar(mbar, n_sampled=k_sampled)
    _admission.admit(
        additional_bytes=_basin_diff_workspace_bytes(
            k_states=k_states,
            k_sampled=k_sampled,
            n_total=n_total,
            u_cast_bytes=u_cast_bytes,
            mask_cast_bytes=mask_cast_bytes,
            heterogeneous_g_k=_is_heterogeneous_g_k(g_k, counts_k),
        )
    )

    u, log_w, free_energies = _finalize_mbar_reporting_problem(
        mbar, raw_u, counts_k, raw_lw, raw_fe
    )
    del raw_u, raw_lw, raw_fe

    if not np.any(arr_a):
        msg = "mask_a must select at least one sample"
        raise ValueError(msg)
    if not np.any(arr_b):
        msg = "mask_b must select at least one sample"
        raise ValueError(msg)

    log_p_a = float(logsumexp(log_w[arr_a]))
    log_p_b = float(logsumexp(log_w[arr_b]))
    if not (math.isfinite(log_p_a) and math.isfinite(log_p_b)):
        msg = "selected basin weights underflowed to zero"
        raise ValueError(msg)
    delta_f = -kbt_val * (log_p_b - log_p_a)

    w_a = np.zeros(n_total, dtype=np.float64)
    w_b = np.zeros(n_total, dtype=np.float64)
    w_a[arr_a] = np.exp(log_w[arr_a] - log_p_a)
    w_b[arr_b] = np.exp(log_w[arr_b] - log_p_b)
    diff = w_b - w_a

    q_mat, eigvecs, alpha = _woodbury_identified_spectral_factor(free_energies, u, counts_k)

    sum_diff2 = float(np.dot(diff, diff))
    z_diff = (diff @ q_mat) @ eigvecs
    var_wb = max(sum_diff2 + float(np.sum(alpha * z_diff * z_diff)), 0.0)
    var_eff = _apply_g_k_sandwich(
        var_wb,
        z_diff,
        q_mat=q_mat,
        eigvecs=eigvecs,
        alpha=alpha,
        counts_k=counts_k,
        g_k=g_k,
        dense_v=diff,
    )
    se = kbt_val * math.sqrt(max(var_eff, 0.0))
    return float(delta_f), float(se)


def _kabsch_rotations_batch(
    mobile_centered: np.ndarray,
    target_centered: np.ndarray,
) -> np.ndarray:
    """Return proper SO(3) rotations ``(N, 3, 3)`` aligning each frame to target."""

    cov = np.einsum("nji,jk->nik", mobile_centered, target_centered)
    u_mat, _, vt_mat = np.linalg.svd(cov)
    v_mat = np.swapaxes(vt_mat, -1, -2)
    ut_mat = np.swapaxes(u_mat, -1, -2)
    dets = np.linalg.det(v_mat @ ut_mat)
    signs = np.where(dets < 0.0, -1.0, 1.0)
    v_signed = v_mat.copy()
    v_signed[:, :, 2] *= signs[:, None]
    rotations = v_signed @ ut_mat
    degenerate = np.max(np.abs(cov), axis=(1, 2)) <= 1e-15
    if np.any(degenerate):
        rotations[degenerate] = np.eye(3, dtype=np.float64)
    return rotations


@dataclass(frozen=True)
class MicrostateSampleResult:
    """Kabsch-aligned representative 3D microstates drawn from a CV region.

    Args:
        aligned_positions: Aligned 3D coordinates of shape
            ``(n_selected, n_atoms, 3)`` centered on ``align_indices`` and
            superposed onto the full-bin Boltzmann Procrustes mean.
        frame_indices: Indices into the original trajectory, shape
            ``(n_selected,)``.
        weights: Renormalized Boltzmann probabilities of the selected
            representative frames, shape ``(n_selected,)``.
        rms_spread_angstrom: Exact Boltzmann-weighted RMS atomic spread over
            all positive-weight frames inside the bin around their full-bin
            Boltzmann mean structure on ``align_indices``, in Angstroms.
    """

    aligned_positions: np.ndarray
    frame_indices: np.ndarray
    weights: np.ndarray
    rms_spread_angstrom: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "aligned_positions",
            _freeze_array(self.aligned_positions, dtype=np.float64),
        )
        object.__setattr__(
            self,
            "frame_indices",
            _freeze_array(self.frame_indices, dtype=np.int64),
        )
        object.__setattr__(
            self,
            "weights",
            _freeze_array(self.weights, dtype=np.float64),
        )
        object.__setattr__(self, "rms_spread_angstrom", float(self.rms_spread_angstrom))


def sample_bin_microstates(
    cv_samples: np.ndarray,
    log_weights: np.ndarray,
    positions: np.ndarray,
    *,
    bin_bounds: Sequence[tuple[float, float]],
    max_frames: int = 16,
    align_indices: Sequence[int] | np.ndarray | None = None,
    seed: int = 0,
) -> MicrostateSampleResult:
    """Select weighted representative 3D frames inside a CV region and align them.

    Applies non-periodic closed interval bounds ``[low, high]`` along each CV
    axis (regions that cross a periodic seam such as ``+-pi`` should be shifted
    into a contiguous interval before calling). Iterative proper Kabsch
    superposition (enforcing ``det(R) = +1`` so chiral structures are never
    reflected) is computed over all positive-weight frames inside the bin to
    obtain an unbiased full-bin Boltzmann mean and exact ``rms_spread_angstrom``
    with zero subsampling or double-weighting bias.

    When the bin contains at most ``max_frames`` positive-weight frames, all
    positive-weight frames are returned with their exact normalized Boltzmann
    weights. Otherwise, ``max_frames`` distinct representative frames are drawn
    without replacement using the exact in-bin Boltzmann probabilities, aligned
    to the full-bin Boltzmann mean, and returned alongside their renormalized
    Boltzmann probabilities in ``weights``.

    Args:
        cv_samples: CV coordinates of shape ``(N, D)`` (or ``(N,)`` when
            ``D == 1``).
        log_weights: Finite log-weights of shape ``(N,)``.
        positions: Trajectory coordinates of shape ``(N, n_atoms, 3)``.
        bin_bounds: Sequence of ``D`` non-periodic inclusive ``(low, high)``
            bounds defining the target CV region.
        max_frames: Maximum number of distinct frames to return.
            Defaults to ``16``.
        align_indices: Optional 1D sequence of unique atom indices used for
            Kabsch alignment and RMS spread calculation. ``None`` uses all
            atoms. Defaults to ``None``.
        seed: Integer RNG seed for reproducible weighted sampling when the bin
            holds more than ``max_frames`` positive-weight frames.
            Defaults to ``0``.

    Returns:
        ``MicrostateSampleResult`` with read-only FP64 arrays and exact
        full-bin Boltzmann-weighted RMS spread.

    Raises:
        ValueError: If inputs have invalid shapes, booleans, non-finite values,
            out-of-range indices, or if no frames fall inside ``bin_bounds``.
    """

    cv_arr = _as_finite_float64_array(cv_samples, name="cv_samples")
    if cv_arr.ndim == 1:
        cv_arr = cv_arr[:, None]
    elif cv_arr.ndim != 2:
        msg = f"cv_samples must have shape (N,) or (N, D), got {cv_arr.shape}"
        raise ValueError(msg)
    n_frames, dim = cv_arr.shape
    if n_frames < 1 or dim < 1:
        msg = f"cv_samples must be non-empty, got shape {cv_arr.shape}"
        raise ValueError(msg)

    lw_arr = _as_finite_float64_array(log_weights, name="log_weights")
    if lw_arr.shape != (n_frames,):
        msg = f"log_weights must have shape ({n_frames},), got {lw_arr.shape}"
        raise ValueError(msg)

    pos_arr = _as_finite_float64_array(positions, name="positions")
    if pos_arr.ndim != 3 or pos_arr.shape[0] != n_frames or pos_arr.shape[2] != 3:
        msg = f"positions must have shape ({n_frames}, n_atoms, 3), got {pos_arr.shape}"
        raise ValueError(msg)
    n_atoms = pos_arr.shape[1]
    if n_atoms < 1:
        msg = "positions must contain at least one atom"
        raise ValueError(msg)

    bounds = _validate_ranges(bin_bounds, expected_dim=dim, name="bin_bounds")
    max_k = _validate_int_scalar(max_frames, name="max_frames", minimum=1)
    seed_val = _validate_int_scalar(seed, name="seed", minimum=0)

    if align_indices is None:
        align_idx = np.arange(n_atoms, dtype=np.int64)
    else:
        align_idx = _as_int64_array(align_indices, name="align_indices")
        if align_idx.ndim != 1 or align_idx.size == 0:
            msg = "align_indices must be a non-empty 1D sequence of atom indices"
            raise ValueError(msg)
        if int(np.min(align_idx)) < 0 or int(np.max(align_idx)) >= n_atoms:
            msg = f"align_indices must lie in [0, {n_atoms})"
            raise ValueError(msg)
        if np.unique(align_idx).size != align_idx.size:
            msg = "align_indices must contain unique atom indices"
            raise ValueError(msg)

    in_bin_mask = np.ones(n_frames, dtype=np.bool_)
    for axis, (lo, hi) in enumerate(bounds):
        in_bin_mask &= (cv_arr[:, axis] >= lo) & (cv_arr[:, axis] <= hi)
    in_bin_indices = np.flatnonzero(in_bin_mask)
    if in_bin_indices.size == 0:
        msg = "no frames fell inside bin_bounds"
        raise ValueError(msg)

    lw_bin = lw_arr[in_bin_indices]
    p_bin = np.exp(lw_bin - float(logsumexp(lw_bin)))
    p_sum = float(np.sum(p_bin))
    if not math.isfinite(p_sum) or p_sum <= 0.0:
        msg = "conditional weights inside bin_bounds underflowed to zero"
        raise ValueError(msg)
    p_bin /= p_sum

    positive_local = np.flatnonzero(p_bin > 0.0)
    pos_indices = in_bin_indices[positive_local]
    lw_pos = lw_bin[positive_local]
    p_pos = p_bin[positive_local]
    p_pos = p_pos / float(np.sum(p_pos))
    n_pos = pos_indices.size

    # Compute exact full-bin iterative Procrustes mean and RMS spread on align_idx.
    align_coords = pos_arr[pos_indices][:, align_idx, :]
    align_centered = align_coords - np.mean(align_coords, axis=1, keepdims=True)
    if n_pos == 1:
        mean_align = align_centered[0].copy()
        rms_spread = 0.0
    else:
        best_local = int(np.lexsort((pos_indices, -lw_pos))[0])
        target = align_centered[best_local].copy()
        aligned_sub = align_centered
        for _ in range(12):
            rot_batch = _kabsch_rotations_batch(align_centered, target)
            aligned_sub = np.einsum("nji,nki->njk", align_centered, rot_batch)
            mean_struct = np.tensordot(p_pos, aligned_sub, axes=(0, 0))
            mean_struct = mean_struct - np.mean(mean_struct, axis=0, keepdims=True)
            shift = float(np.max(np.abs(mean_struct - target)))
            target = mean_struct
            if shift <= 1e-12:
                break
        mean_align = np.tensordot(p_pos, aligned_sub, axes=(0, 0))
        disp_sq = np.sum((aligned_sub - mean_align[None, :, :]) ** 2, axis=-1)
        per_frame_msd = np.mean(disp_sq, axis=-1)
        rms_spread = math.sqrt(max(float(np.dot(p_pos, per_frame_msd)), 0.0))

    if n_pos <= max_k:
        chosen_pos_idx = np.arange(n_pos, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed_val)
        chosen_pos_idx = rng.choice(n_pos, size=max_k, replace=False, p=p_pos)

    # Sort deterministically by descending weight, breaking ties by frame index.
    sort_order = np.lexsort((pos_indices[chosen_pos_idx], -lw_pos[chosen_pos_idx]))
    chosen_pos_idx = chosen_pos_idx[sort_order]
    frame_indices = pos_indices[chosen_pos_idx]
    sel_lw = lw_pos[chosen_pos_idx]
    sel_weights = np.exp(sel_lw - float(logsumexp(sel_lw)))
    sel_weights /= float(np.sum(sel_weights))

    # Align selected full-atom frames onto the exact full-bin Boltzmann mean.
    selected_pos = pos_arr[frame_indices]
    centroids = np.mean(selected_pos[:, align_idx, :], axis=1, keepdims=True)
    centered_full = selected_pos - centroids
    if n_pos == 1:
        aligned = centered_full
    else:
        rot_sel = _kabsch_rotations_batch(centered_full[:, align_idx, :], mean_align)
        aligned = np.einsum("nji,nki->njk", centered_full, rot_sel)

    return MicrostateSampleResult(
        aligned_positions=aligned,
        frame_indices=frame_indices,
        weights=sel_weights,
        rms_spread_angstrom=rms_spread,
    )


@dataclass(frozen=True)
class TransitionCountResult:
    """Committed basin-to-basin transition statistics with core hysteresis.

    Args:
        n_transitions: Total number of committed transitions between core A and
            core B.
        transition_indices: Trajectory frame indices where each committed
            transition first entered the destination core, shape
            ``(n_transitions,)``.
        first_crossing_index: Frame index of the first committed transition, or
            ``None`` if no committed transition occurred.
        round_trips: Number of completed round trips (``A -> B -> A`` or
            ``B -> A -> B``), equal to ``n_transitions // 2``.
    """

    n_transitions: int
    transition_indices: np.ndarray
    first_crossing_index: int | None
    round_trips: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_transitions", int(self.n_transitions))
        object.__setattr__(
            self,
            "transition_indices",
            _freeze_array(self.transition_indices, dtype=np.int64),
        )
        if self.first_crossing_index is not None:
            object.__setattr__(self, "first_crossing_index", int(self.first_crossing_index))
        object.__setattr__(self, "round_trips", int(self.round_trips))


def _evaluate_basin_masks(
    cv_array: np.ndarray,
    basin_a_fn: Callable[[np.ndarray], np.ndarray],
    basin_b_fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if not callable(basin_a_fn) or not callable(basin_b_fn):
        msg = "basin_a_fn and basin_b_fn must be callable"
        raise TypeError(msg)
    n_points = cv_array.shape[0]
    in_a = _validate_bool_mask(basin_a_fn(cv_array), length=n_points, name="basin_a_fn output")
    in_b = _validate_bool_mask(basin_b_fn(cv_array), length=n_points, name="basin_b_fn output")
    if np.any(in_a & in_b):
        msg = "basin_a_fn and basin_b_fn must define disjoint basin cores"
        raise ValueError(msg)
    return in_a, in_b


def count_basin_transitions(
    cv_trajectory: np.ndarray,
    basin_a_fn: Callable[[np.ndarray], np.ndarray],
    basin_b_fn: Callable[[np.ndarray], np.ndarray],
) -> TransitionCountResult:
    """Count committed transitions between two disjoint basin cores.

    Implements core-set commitment hysteresis: exiting core A into the
    intermediate region and returning to core A without entering core B counts
    as zero transitions.

    Args:
        cv_trajectory: CV time series of shape ``(T,)`` or ``(T, D)``.
        basin_a_fn: Callable mapping ``cv_trajectory`` to a 1D boolean mask of
            length ``T`` indicating membership in core A.
        basin_b_fn: Callable mapping ``cv_trajectory`` to a 1D boolean mask of
            length ``T`` indicating membership in core B. Must be disjoint from
            core A.

    Returns:
        ``TransitionCountResult`` with transition count, indices, first
        crossing index, and completed round trips.

    Raises:
        TypeError: If ``basin_a_fn`` or ``basin_b_fn`` is not callable.
        ValueError: If ``cv_trajectory`` is invalid or non-finite, or if basin
            masks are non-boolean, wrong shape, or overlapping.
    """

    traj = _as_finite_float64_array(cv_trajectory, name="cv_trajectory")
    if traj.ndim not in (1, 2):
        msg = f"cv_trajectory must have shape (T,) or (T, D), got {traj.shape}"
        raise ValueError(msg)
    if traj.ndim == 2 and traj.shape[1] < 1:
        msg = f"cv_trajectory must have D >= 1, got shape {traj.shape}"
        raise ValueError(msg)

    in_a, in_b = _evaluate_basin_masks(traj, basin_a_fn, basin_b_fn)
    visited = np.flatnonzero(in_a | in_b)
    if visited.size < 2:
        return TransitionCountResult(
            n_transitions=0,
            transition_indices=np.empty((0,), dtype=np.int64),
            first_crossing_index=None,
            round_trips=0,
        )

    states = in_b[visited]
    changed = np.flatnonzero(states[1:] != states[:-1])
    trans_indices = visited[changed + 1].astype(np.int64)
    n_trans = int(trans_indices.size)
    first_crossing = int(trans_indices[0]) if n_trans > 0 else None
    return TransitionCountResult(
        n_transitions=n_trans,
        transition_indices=trans_indices,
        first_crossing_index=first_crossing,
        round_trips=n_trans // 2,
    )


def _validate_metadynamics_snapshots(
    metad: MetadynamicsResult,
    *,
    required_dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from mlx_atomistic.enhanced_sampling.metadynamics import MetadynamicsResult

    if not isinstance(metad, MetadynamicsResult):
        msg = "metad must be a MetadynamicsResult instance"
        raise TypeError(msg)

    snapshots = _as_finite_float64_array(metad.bias_snapshots, name="metad.bias_snapshots")
    if snapshots.ndim not in (2, 3):
        msg = (
            "metad.bias_snapshots must have shape (S, G0) or (S, G0, G1), "
            f"got {snapshots.shape}"
        )
        raise ValueError(msg)
    dim = snapshots.ndim - 1
    if required_dim is not None and dim != required_dim:
        msg = f"expected {required_dim}D bias snapshots, got {dim}D with shape {snapshots.shape}"
        raise ValueError(msg)
    n_snaps = snapshots.shape[0]
    if n_snaps < 1:
        msg = "metad.bias_snapshots must contain at least one snapshot"
        raise ValueError(msg)
    if any(width < 4 for width in snapshots.shape[1:]):
        msg = f"bias snapshot grid widths must be at least 4, got {snapshots.shape[1:]}"
        raise ValueError(msg)

    snap_steps = _as_int64_array(metad.bias_snapshot_steps, name="metad.bias_snapshot_steps")
    if snap_steps.shape != (n_snaps,):
        msg = (
            f"metad.bias_snapshot_steps must have shape ({n_snaps},), "
            f"got {snap_steps.shape}"
        )
        raise ValueError(msg)
    if n_snaps > 1 and np.any(np.diff(snap_steps) <= 0):
        msg = "metad.bias_snapshot_steps must be strictly increasing"
        raise ValueError(msg)

    cv_traj = _as_finite_float64_array(metad.cv_trajectory, name="metad.cv_trajectory")
    if cv_traj.ndim != 2 or cv_traj.shape[1] != dim:
        msg = f"metad.cv_trajectory must have shape (T, {dim}), got {cv_traj.shape}"
        raise ValueError(msg)
    n_frames = cv_traj.shape[0]

    cv_steps = _as_int64_array(metad.cv_steps, name="metad.cv_steps")
    if cv_steps.shape != (n_frames,):
        msg = f"metad.cv_steps must have shape ({n_frames},), got {cv_steps.shape}"
        raise ValueError(msg)
    if n_frames > 1 and np.any(np.diff(cv_steps) < 0):
        msg = "metad.cv_steps must be non-decreasing"
        raise ValueError(msg)
    return snapshots, snap_steps, cv_traj, cv_steps


def _snapshot_spline_coeffs(snapshot: np.ndarray) -> np.ndarray:
    from mlx_atomistic.enhanced_sampling.metadynamics import (
        _periodic_bicubic_coefficients_2d,
        _periodic_cubic_coefficients_1d,
    )

    if snapshot.ndim == 1:
        return _periodic_cubic_coefficients_1d(snapshot)
    return _periodic_bicubic_coefficients_2d(snapshot)


def tiwary_parrinello_reweight(
    metad: MetadynamicsResult,
    *,
    kbt: float,
    bias_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Tiwary-Parrinello time-dependent offset ``c(t)`` and log-weights.

    On each snapshot grid ``V(s, t_k)`` in ``metad.bias_snapshots``, evaluates
    the shift-covariant Tiwary-Parrinello (2015) offset in FP64 using
    numerically stable log-sum-exp:

    ``c(t_k) = kbt * (logsumexp(gamma/(gamma - 1) * V/kbt) - logsumexp(1/(gamma - 1) * V/kbt))``

    Under any per-snapshot additive shift ``V(s, t_k) -> V(s, t_k) + C_k``,
    ``c(t_k)`` shifts by ``+C_k`` and ``V(s(t), t) - c(t)`` is strictly
    invariant. Assuming the quasi-stationary well-tempered regime between
    stored snapshots, each frame ``t`` in ``metad.cv_trajectory`` evaluates
    ``V(s(t), t)`` via periodic cubic or bicubic spline interpolation linearly
    interpolated in time between bracketing snapshots, interpolates ``c(t)``
    linearly, clamps any frame step outside
    ``[bias_snapshot_steps[0], bias_snapshot_steps[-1]]`` to the nearest
    boundary snapshot, and returns normalized reweighting log-weights
    proportional to ``(V(s(t), t) - c(t)) / kbt`` with
    ``logsumexp(log_weights) == 0.0``. When only two endpoint snapshots are
    present and both intervening hill depositions and interior CV frames lie
    strictly between those two steps, linear interpolation violates the
    quasi-stationary assumption and raises ``ValueError``. Record intermediate
    snapshots with ``grid_snapshot_interval`` and verify convergence against a
    finer snapshot history rather than assuming three snapshots suffice.

    Args:
        metad: ``MetadynamicsResult`` with 1D or 2D periodic ``bias_snapshots``.
        kbt: Positive finite thermal energy ``k_B * T``.
        bias_factor: Finite well-tempered bias factor ``gamma > 1.0``.

    Returns:
        Tuple ``(c_t, log_weights)`` of read-only FP64 NumPy arrays, where
        ``c_t`` has shape ``(n_snapshots,)`` and ``log_weights`` has shape
        ``(n_frames,)``.

    Raises:
        TypeError: If ``metad`` is not a ``MetadynamicsResult``.
        ValueError: If ``kbt``, ``bias_factor``, snapshots, or CV arrays are
            invalid or non-finite, or if ``bias_factor`` or ``kbt`` does not
            match ``metad.bias``.
    """

    kbt_val = _validate_positive_scalar(kbt, name="kbt")
    gamma = _validate_real_scalar(bias_factor, name="bias_factor")
    if gamma <= 1.0:
        msg = f"bias_factor must be strictly greater than 1.0, got {gamma}"
        raise ValueError(msg)

    snapshots, snap_steps, cv_traj, cv_steps = _validate_metadynamics_snapshots(metad)
    bias_obj = getattr(metad, "bias", None)
    if bias_obj is not None and hasattr(bias_obj, "bias_factor"):
        raw_metad_gamma = bias_obj.bias_factor
        if isinstance(raw_metad_gamma, (bool, np.bool_)) or not isinstance(
            raw_metad_gamma, (int, float, np.integer, np.floating)
        ):
            msg = "metad.bias.bias_factor must be a real number > 1.0 or +inf"
            raise ValueError(msg)
        metad_gamma = float(raw_metad_gamma)
        if math.isnan(metad_gamma) or metad_gamma <= 1.0:
            msg = f"metad.bias.bias_factor must be > 1.0 or +inf, got {metad_gamma}"
            raise ValueError(msg)
        both_pos_inf = (
            math.isinf(gamma) and gamma > 0.0 and math.isinf(metad_gamma) and metad_gamma > 0.0
        )
        both_finite_match = (
            math.isfinite(gamma)
            and math.isfinite(metad_gamma)
            and math.isclose(gamma, metad_gamma, rel_tol=1e-6, abs_tol=1e-9)
        )
        if not (both_pos_inf or both_finite_match):
            msg = (
                f"bias_factor ({gamma}) does not match "
                f"metad.bias.bias_factor ({metad_gamma})"
            )
            raise ValueError(msg)
    if bias_obj is not None and (
        hasattr(bias_obj, "boltzmann_constant") or hasattr(bias_obj, "temperature")
    ):
        bias_kb = _validate_positive_scalar(
            getattr(bias_obj, "boltzmann_constant", None),
            name="metad.bias.boltzmann_constant",
        )
        bias_temp = _validate_positive_scalar(
            getattr(bias_obj, "temperature", None),
            name="metad.bias.temperature",
        )
        bias_kbt = bias_kb * bias_temp
        if not math.isclose(kbt_val, bias_kbt, rel_tol=1e-6, abs_tol=0.0):
            msg = (
                f"kbt ({kbt_val}) does not match "
                f"metad.bias.boltzmann_constant * metad.bias.temperature ({bias_kbt})"
            )
            raise ValueError(msg)
    n_snaps = snapshots.shape[0]
    if n_snaps == 2 and cv_steps.size > 0:
        raw_hill_steps = getattr(metad, "hill_steps", None)
        if raw_hill_steps is not None:
            hill_steps = _as_int64_array(
                raw_hill_steps,
                name="metad.hill_steps",
            ).reshape(-1)
            has_intervening_hills = bool(
                np.any((hill_steps > snap_steps[0]) & (hill_steps < snap_steps[1]))
            )
            has_interior_frames = bool(
                np.any((cv_steps > snap_steps[0]) & (cv_steps < snap_steps[1]))
            )
            if has_intervening_hills and has_interior_frames:
                msg = (
                    "tiwary_parrinello_reweight cannot interpolate between only two "
                    f"endpoint bias snapshots ({int(snap_steps[0])}, {int(snap_steps[1])}) "
                    "when hills were deposited and CV frames were sampled in between. "
                    "Record intermediate bias grids with grid_snapshot_interval and "
                    "verify reweighted observables converge under a finer snapshot history"
                )
                raise ValueError(msg)
    grid_widths = tuple(int(w) for w in snapshots.shape[1:])
    beta = 1.0 / kbt_val
    num_scale = (gamma / (gamma - 1.0)) * beta
    den_scale = (1.0 / (gamma - 1.0)) * beta

    c_t = np.empty(n_snaps, dtype=np.float64)
    for idx in range(n_snaps):
        flat_v = snapshots[idx].ravel()
        c_t[idx] = kbt_val * (
            float(logsumexp(num_scale * flat_v)) - float(logsumexp(den_scale * flat_v))
        )

    n_frames = cv_traj.shape[0]
    if n_frames == 0:
        return _freeze_array(c_t, dtype=np.float64), _freeze_array(
            np.empty((0,), dtype=np.float64),
            dtype=np.float64,
        )

    from mlx_atomistic.enhanced_sampling.cv import wrap_periodic_angle
    from mlx_atomistic.enhanced_sampling.metadynamics import _eval_periodic_spline_np

    wrapped_cv = np.asarray(wrap_periodic_angle(cv_traj), dtype=np.float64)
    v_frame = np.empty(n_frames, dtype=np.float64)
    c_frame = np.empty(n_frames, dtype=np.float64)

    if n_snaps == 1:
        coeffs0 = _snapshot_spline_coeffs(snapshots[0])
        v_frame[:] = _eval_periodic_spline_np(coeffs0, wrapped_cv, grid_widths)
        c_frame[:] = c_t[0]
    else:
        # Locate left bracketing snapshot index for every frame.
        right_idx = np.searchsorted(snap_steps, cv_steps, side="right")
        left_idx = np.clip(right_idx - 1, 0, n_snaps - 1)

        spline_cache: dict[int, np.ndarray] = {}

        def _coeffs(snap_idx: int) -> np.ndarray:
            cached = spline_cache.get(snap_idx)
            if cached is None:
                cached = _snapshot_spline_coeffs(snapshots[snap_idx])
                spline_cache[snap_idx] = cached
            return cached

        for snap_idx in np.unique(left_idx).tolist():
            for stale_idx in [key for key in spline_cache if key < snap_idx]:
                del spline_cache[stale_idx]
            mask = left_idx == snap_idx
            pts = wrapped_cv[mask]
            steps_sub = cv_steps[mask]
            v_left = _eval_periodic_spline_np(_coeffs(snap_idx), pts, grid_widths)
            if snap_idx >= n_snaps - 1:
                v_frame[mask] = v_left
                c_frame[mask] = c_t[snap_idx]
            else:
                dt_snap = float(snap_steps[snap_idx + 1] - snap_steps[snap_idx])
                frac = np.clip((steps_sub - snap_steps[snap_idx]) / dt_snap, 0.0, 1.0)
                if np.all(frac == 0.0):
                    v_frame[mask] = v_left
                    c_frame[mask] = c_t[snap_idx]
                else:
                    v_right = _eval_periodic_spline_np(_coeffs(snap_idx + 1), pts, grid_widths)
                    v_frame[mask] = (1.0 - frac) * v_left + frac * v_right
                    c_frame[mask] = (1.0 - frac) * c_t[snap_idx] + frac * c_t[snap_idx + 1]

    raw_log_w = beta * (v_frame - c_frame)
    log_weights = raw_log_w - float(logsumexp(raw_log_w))
    return _freeze_array(c_t, dtype=np.float64), _freeze_array(log_weights, dtype=np.float64)


@dataclass(frozen=True)
class TimeSlicedConvergenceResult:
    """Time-sliced convergence of metadynamics snapshots against a reference PMF.

    Args:
        snapshot_steps: MD step index for each bias snapshot, shape ``(S,)``.
        rmse: Mean-aligned RMSE against ``reference_pmf`` over occupied bins up
            to ``max_free_energy``, shape ``(S,)``.
        pearson_r: Pearson correlation coefficient over the same bins, shape
            ``(S,)``. ``NaN`` when fewer than two bins are available or either
            surface is constant.
        delta_f: Optional basin free-energy difference ``Delta F_{A->B}(t)``
            integrated on each snapshot grid, shape ``(S,)``, or ``None`` when
            basin functions are not supplied.
        n_transitions: Optional cumulative committed transition count up to
            each snapshot step, shape ``(S,)``, or ``None`` when basin
            functions are not supplied.
    """

    snapshot_steps: np.ndarray
    rmse: np.ndarray
    pearson_r: np.ndarray
    delta_f: np.ndarray | None
    n_transitions: np.ndarray | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "snapshot_steps", _freeze_array(self.snapshot_steps, dtype=np.int64)
        )
        object.__setattr__(self, "rmse", _freeze_array(self.rmse, dtype=np.float64))
        object.__setattr__(self, "pearson_r", _freeze_array(self.pearson_r, dtype=np.float64))
        if self.delta_f is not None:
            object.__setattr__(self, "delta_f", _freeze_array(self.delta_f, dtype=np.float64))
        if self.n_transitions is not None:
            object.__setattr__(
                self, "n_transitions", _freeze_array(self.n_transitions, dtype=np.int64)
            )


def metadynamics_time_sliced_convergence(
    metad: MetadynamicsResult,
    reference_pmf: PMF2DResult,
    *,
    basin_a_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    basin_b_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    max_free_energy: float = 25.0,
) -> TimeSlicedConvergenceResult:
    """Evaluate metadynamics convergence across every stored bias snapshot.

    Compares the rescaled bicubic free-energy surface of every snapshot in
    ``metad.bias_snapshots`` against ``reference_pmf`` on occupied bins with
    ``reference_pmf.free_energy <= max_free_energy``. When both ``basin_a_fn``
    and ``basin_b_fn`` are provided, also computes the Boltzmann-integrated
    basin free-energy difference ``Delta F_{A->B}(t)`` on each snapshot grid
    and the cumulative number of committed basin transitions up to each
    snapshot step.

    Args:
        metad: 2D ``MetadynamicsResult`` containing ``bias_snapshots``.
        reference_pmf: Reference 2D ``PMF2DResult`` (for example from MBAR).
        basin_a_fn: Optional callable returning a boolean mask for basin A.
            Must be supplied together with ``basin_b_fn``. Defaults to ``None``.
        basin_b_fn: Optional callable returning a boolean mask for basin B.
            Must be supplied together with ``basin_a_fn``. Defaults to ``None``.
        max_free_energy: Upper energy threshold in ``reference_pmf`` units for
            bins included in RMSE and Pearson ``r``. Defaults to ``25.0``.

    Returns:
        ``TimeSlicedConvergenceResult`` with read-only arrays across snapshots.

    Raises:
        TypeError: If ``metad``, ``reference_pmf``, or basin callbacks have
            invalid types.
        ValueError: If inputs have invalid shapes, non-finite values, mismatched
            optional basin arguments, mismatched ``reference_pmf.kbt`` and
            ``metad.bias`` thermal energy, or empty basin grid selections.
    """

    snapshots, snap_steps, cv_traj, cv_steps = _validate_metadynamics_snapshots(
        metad,
        required_dim=2,
    )
    if not isinstance(reference_pmf, PMF2DResult):
        msg = "reference_pmf must be a PMF2DResult instance"
        raise TypeError(msg)
    if (basin_a_fn is None) != (basin_b_fn is None):
        msg = "basin_a_fn and basin_b_fn must either both be provided or both be None"
        raise ValueError(msg)
    max_fe = _validate_positive_scalar(max_free_energy, name="max_free_energy")
    kbt_val = _validate_positive_scalar(reference_pmf.kbt, name="reference_pmf.kbt")
    bias_kb = _validate_positive_scalar(
        getattr(metad.bias, "boltzmann_constant", None),
        name="metad.bias.boltzmann_constant",
    )
    bias_temp = _validate_positive_scalar(
        getattr(metad.bias, "temperature", None),
        name="metad.bias.temperature",
    )
    bias_kbt = bias_kb * bias_temp
    if not math.isclose(kbt_val, bias_kbt, rel_tol=1e-6, abs_tol=0.0):
        msg = (
            f"reference_pmf.kbt ({kbt_val}) does not match "
            f"metad.bias.boltzmann_constant * metad.bias.temperature ({bias_kbt})"
        )
        raise ValueError(msg)

    bias_factor_raw = metad.bias.bias_factor
    if isinstance(bias_factor_raw, (bool, np.bool_)) or not isinstance(
        bias_factor_raw, (int, float, np.integer, np.floating)
    ):
        msg = "metad.bias.bias_factor must be a real number > 1.0 or +inf"
        raise ValueError(msg)
    gamma = float(bias_factor_raw)
    if math.isnan(gamma) or gamma <= 1.0:
        msg = f"metad.bias.bias_factor must be > 1.0 or +inf, got {gamma}"
        raise ValueError(msg)
    fe_scale = -gamma / (gamma - 1.0) if math.isfinite(gamma) else -1.0

    phi_centers = _as_finite_float64_array(
        reference_pmf.phi_centers,
        name="reference_pmf.phi_centers",
    )
    psi_centers = _as_finite_float64_array(
        reference_pmf.psi_centers,
        name="reference_pmf.psi_centers",
    )
    if phi_centers.ndim != 1 or psi_centers.ndim != 1:
        msg = "reference_pmf centers must be 1D arrays"
        raise ValueError(msg)

    raw_ref_fe = np.asarray(reference_pmf.free_energy)
    if raw_ref_fe.dtype == np.bool_ or not np.issubdtype(raw_ref_fe.dtype, np.number):
        msg = "reference_pmf.free_energy must be a real numeric array"
        raise ValueError(msg)
    if np.issubdtype(raw_ref_fe.dtype, np.complexfloating):
        msg = "reference_pmf.free_energy must be a real numeric array"
        raise ValueError(msg)
    ref_fe = np.asarray(raw_ref_fe, dtype=np.float64)
    if ref_fe.shape != (phi_centers.shape[0], psi_centers.shape[0]):
        msg = (
            f"reference_pmf.free_energy shape {ref_fe.shape} does not match "
            f"centers ({phi_centers.shape[0]}, {psi_centers.shape[0]})"
        )
        raise ValueError(msg)

    phi_grid, psi_grid = np.meshgrid(phi_centers, psi_centers, indexing="ij")
    query_pts = np.stack([phi_grid, psi_grid], axis=-1)
    low_energy = np.isfinite(ref_fe) & (ref_fe <= max_fe)
    n_low = int(np.sum(low_energy))
    x_ref = ref_fe[low_energy]
    x_centered = x_ref - float(np.mean(x_ref)) if n_low > 0 else np.empty((0,), dtype=np.float64)
    x_std = float(np.std(x_ref)) if n_low >= 2 else 0.0

    n_snaps, g0, g1 = snapshots.shape
    grid_widths = (int(g0), int(g1))
    rmse_arr = np.full(n_snaps, np.nan, dtype=np.float64)
    pearson_arr = np.full(n_snaps, np.nan, dtype=np.float64)

    delta_f_arr: np.ndarray | None = None
    n_trans_arr: np.ndarray | None = None
    grid_mask_a = np.empty((0,), dtype=np.bool_)
    grid_mask_b = np.empty((0,), dtype=np.bool_)

    if basin_a_fn is not None and basin_b_fn is not None:
        if len(metad.grid_centers) != 2:
            msg = f"metad.grid_centers must have length 2, got {len(metad.grid_centers)}"
            raise ValueError(msg)
        c0 = _as_finite_float64_array(metad.grid_centers[0], name="metad.grid_centers[0]")
        c1 = _as_finite_float64_array(metad.grid_centers[1], name="metad.grid_centers[1]")
        if c0.shape != (g0,) or c1.shape != (g1,):
            msg = (
                f"metad.grid_centers shapes {(c0.shape, c1.shape)} do not match "
                f"snapshot grid {(g0, g1)}"
            )
            raise ValueError(msg)
        g_phi, g_psi = np.meshgrid(c0, c1, indexing="ij")
        grid_pts = np.column_stack([g_phi.ravel(), g_psi.ravel()])
        grid_mask_a, grid_mask_b = _evaluate_basin_masks(grid_pts, basin_a_fn, basin_b_fn)
        if not np.any(grid_mask_a):
            msg = "basin_a_fn selected no points on the metadynamics grid"
            raise ValueError(msg)
        if not np.any(grid_mask_b):
            msg = "basin_b_fn selected no points on the metadynamics grid"
            raise ValueError(msg)

        delta_f_arr = np.empty(n_snaps, dtype=np.float64)
        trans = count_basin_transitions(cv_traj, basin_a_fn, basin_b_fn)
        trans_steps = cv_steps[trans.transition_indices]
        n_trans_arr = np.searchsorted(trans_steps, snap_steps, side="right").astype(np.int64)

    from mlx_atomistic.enhanced_sampling.metadynamics import (
        _eval_periodic_spline_np,
        _periodic_bicubic_coefficients_2d,
    )

    beta = 1.0 / kbt_val
    for idx in range(n_snaps):
        snap = snapshots[idx]
        if n_low >= 2:
            coeffs = _periodic_bicubic_coefficients_2d(snap)
            v_at_bins = _eval_periodic_spline_np(coeffs, query_pts, grid_widths)
            fe_est = fe_scale * v_at_bins
            y_val = fe_est[low_energy]
            y_centered = y_val - float(np.mean(y_val))
            rmse_arr[idx] = float(np.sqrt(np.mean((x_centered - y_centered) ** 2)))
            y_std = float(np.std(y_val))
            if x_std > 0.0 and y_std > 0.0:
                pearson_arr[idx] = float(np.corrcoef(x_ref, y_val)[0, 1])

        if delta_f_arr is not None:
            fe_grid = fe_scale * snap.ravel()
            log_z_a = float(logsumexp(-beta * fe_grid[grid_mask_a]))
            log_z_b = float(logsumexp(-beta * fe_grid[grid_mask_b]))
            delta_f_arr[idx] = -kbt_val * (log_z_b - log_z_a)

    return TimeSlicedConvergenceResult(
        snapshot_steps=snap_steps,
        rmse=rmse_arr,
        pearson_r=pearson_arr,
        delta_f=delta_f_arr,
        n_transitions=n_trans_arr,
    )


__all__ = [
    "BinExpectation2DResult",
    "MicrostateSampleResult",
    "TimeSlicedConvergenceResult",
    "TransitionCountResult",
    "basin_free_energy_difference",
    "bin_expectation_2d_from_mbar",
    "count_basin_transitions",
    "metadynamics_time_sliced_convergence",
    "sample_bin_microstates",
    "tiwary_parrinello_reweight",
]
