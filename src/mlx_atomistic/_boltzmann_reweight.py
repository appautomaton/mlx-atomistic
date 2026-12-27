"""Private FP64 NumPy/SciPy validation, importance weighting, and bootstrap helpers."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import logsumexp

if TYPE_CHECKING:
    import mlx.core as mx


def _freeze_array(arr: np.ndarray, *, dtype: np.dtype[object] | type) -> np.ndarray:
    """Return a contiguous read-only NumPy copy with the requested dtype."""
    out = np.array(arr, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _validate_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate a non-boolean integer scalar with optional inclusive bounds."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-boolean integer, got {value!r}.")
    result = int(value)
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result}.")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {result}.")
    return result


def _validate_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
    max_value: float | None = None,
) -> float:
    """Validate a finite non-boolean real scalar with optional bounds."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite non-boolean real number, got {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None:
        if strict_min and result <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {result}.")
        if not strict_min and result < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {result}.")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {result}.")
    return result


def _validate_periodic_mask(
    periodic_mask: Sequence[bool] | None,
    dim: int,
) -> tuple[bool, ...]:
    """Validate an optional per-dimension boolean periodicity mask."""
    if periodic_mask is None:
        return tuple(False for _ in range(dim))
    if isinstance(periodic_mask, np.ndarray):
        if periodic_mask.ndim != 1 or periodic_mask.dtype != np.bool_:
            raise ValueError(
                "periodic_mask array must be 1D with boolean dtype, "
                f"got shape {periodic_mask.shape} and dtype {periodic_mask.dtype}."
            )
        entries = list(periodic_mask)
    else:
        if isinstance(periodic_mask, (str, bytes, bytearray)) or not isinstance(
            periodic_mask, Sequence
        ):
            raise ValueError("periodic_mask must be a sequence of booleans or None.")
        entries = list(periodic_mask)
    if len(entries) != dim:
        raise ValueError(f"periodic_mask length ({len(entries)}) must match dim ({dim}).")
    validated: list[bool] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, (bool, np.bool_)):
            raise ValueError(
                f"periodic_mask[{idx}] must be a boolean, got {entry!r} ({type(entry).__name__})."
            )
        validated.append(bool(entry))
    return tuple(validated)


def _contains_bool(value: object) -> bool:
    """Return True if a Python/NumPy/MLX container contains any boolean entry."""
    if isinstance(value, (bool, np.bool_)):
        return True
    mx = sys.modules.get("mlx.core")
    if mx is not None and isinstance(value, mx.array):
        return bool(value.dtype == mx.bool_)
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_contains_bool(item) for item in value.flat)
        return False
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_bool(item) for item in value)
    return False


def _as_finite_float64(value: object, name: str) -> np.ndarray:
    """Convert an MLX or NumPy numeric array into a finite float64 NumPy array."""
    if _contains_bool(value):
        raise ValueError(f"{name} must contain real numeric values, not booleans.")
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{name} must contain real numeric values, got dtype {raw.dtype}.")
    if np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError(f"{name} must contain real numeric values, not complex numbers.")
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _normalize_samples_for_reweight(samples: object) -> tuple[np.ndarray, int]:
    """Validate 1D or 2D samples and return ``(samples_2d, ndim_space)``."""
    arr = _as_finite_float64(samples, "samples")
    if arr.ndim == 1:
        if arr.shape[0] < 1:
            raise ValueError("samples must contain at least one sample.")
        return arr[:, None], 1
    if arr.ndim == 2:
        n_samples, dim = arr.shape
        if n_samples < 1:
            raise ValueError("samples must contain at least one sample.")
        if dim == 1:
            return arr, 1
        if dim == 2:
            return arr, 2
        raise ValueError(
            f"reweight_boltzmann_samples supports 1D or 2D coordinates, got dim={dim}."
        )
    raise ValueError(f"samples must be 1D or 2D, got shape {arr.shape}.")


def _normalize_1d_vector(value: object, name: str, expected_len: int) -> np.ndarray:
    """Validate a 1D finite float64 vector matching ``expected_len``."""
    arr = _as_finite_float64(value, name)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(f"{name} must have shape ({expected_len},), got {arr.shape}.")
    return arr


def _validate_range_pair(pair: object, name: str) -> tuple[float, float]:
    """Validate a ``(low, high)`` pair with ``low < high``."""
    if isinstance(pair, np.ndarray):
        if pair.ndim != 1 or pair.shape[0] != 2 or pair.dtype == np.bool_:
            raise ValueError(f"{name} must be a 1D numeric (low, high) pair, got {pair!r}.")
        items: Sequence[object] = pair.tolist()
    elif isinstance(pair, (str, bytes, bytearray)) or not isinstance(pair, Sequence):
        raise ValueError(f"{name} must be a (low, high) pair, got {pair!r}.")
    else:
        items = pair
    if len(items) != 2:
        raise ValueError(f"{name} must have length 2, got length {len(items)}.")
    low = _validate_float(items[0], f"{name}[0]")
    high = _validate_float(items[1], f"{name}[1]")
    if not low < high:
        raise ValueError(f"{name} must satisfy low < high, got ({low}, {high}).")
    return (low, high)


def _normalize_bins_and_ranges(
    samples_2d: np.ndarray,
    ndim_space: int,
    bins: int | tuple[int, int],
    ranges: tuple[float, float] | tuple[tuple[float, float], tuple[float, float]] | None,
) -> tuple[tuple[int, ...], tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Validate ``bins`` and ``ranges`` and construct FP64 edges and centers."""
    if ndim_space == 1:
        if isinstance(bins, Sequence) and not isinstance(bins, (str, bytes, bytearray)):
            raise ValueError("For 1D samples, bins must be a positive integer.")
        n_bins = _validate_int(bins, "bins", min_value=1)
        grid_shape: tuple[int, ...] = (n_bins,)
        if ranges is None:
            lo = float(np.min(samples_2d[:, 0]))
            hi = float(np.max(samples_2d[:, 0]))
            if lo == hi:
                lo -= 0.5
                hi += 0.5
            axis_ranges = ((lo, hi),)
        else:
            axis_ranges = (_validate_range_pair(ranges, "ranges"),)
    else:
        if isinstance(bins, Sequence) and not isinstance(bins, (str, bytes, bytearray)):
            if len(bins) != 2:
                raise ValueError(f"For 2D samples, bins tuple must have length 2, got {len(bins)}.")
            nx = _validate_int(bins[0], "bins[0]", min_value=1)
            ny = _validate_int(bins[1], "bins[1]", min_value=1)
        else:
            nx = _validate_int(bins, "bins", min_value=1)
            ny = nx
        grid_shape = (nx, ny)
        if ranges is None:
            pair_list: list[tuple[float, float]] = []
            for ax in range(2):
                lo = float(np.min(samples_2d[:, ax]))
                hi = float(np.max(samples_2d[:, ax]))
                if lo == hi:
                    lo -= 0.5
                    hi += 0.5
                pair_list.append((lo, hi))
            axis_ranges = (pair_list[0], pair_list[1])
        else:
            if isinstance(ranges, np.ndarray):
                if ranges.ndim != 2 or ranges.shape != (2, 2) or ranges.dtype == np.bool_:
                    raise ValueError(
                        "For 2D samples, ranges array must have numeric shape (2, 2)."
                    )
                range_items: Sequence[object] = (ranges[0], ranges[1])
            elif isinstance(ranges, (str, bytes, bytearray)) or not isinstance(ranges, Sequence):
                raise ValueError("For 2D samples, ranges must be ((lo_x, hi_x), (lo_y, hi_y)).")
            else:
                range_items = ranges
            if len(range_items) != 2:
                raise ValueError(
                    f"For 2D samples, ranges must have length 2, got length {len(range_items)}."
                )
            axis_ranges = (
                _validate_range_pair(range_items[0], "ranges[0]"),
                _validate_range_pair(range_items[1], "ranges[1]"),
            )

    edges_list: list[np.ndarray] = []
    centers_list: list[np.ndarray] = []
    for n_ax, (lo, hi) in zip(grid_shape, axis_ranges, strict=True):
        edge = np.linspace(lo, hi, n_ax + 1, dtype=np.float64)
        center = 0.5 * (edge[:-1] + edge[1:])
        edges_list.append(_freeze_array(edge, dtype=np.float64))
        centers_list.append(_freeze_array(center, dtype=np.float64))
    return grid_shape, tuple(edges_list), tuple(centers_list)


def _assign_bins(
    samples_2d: np.ndarray,
    edges: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Assign 1D or 2D samples to flat bin indices using standard histogram edges."""
    n_samples = samples_2d.shape[0]
    in_range = np.ones(n_samples, dtype=bool)
    axis_indices: list[np.ndarray] = []
    axis_sizes: list[int] = []

    for ax, edge in enumerate(edges):
        x = samples_2d[:, ax]
        n_bins = edge.shape[0] - 1
        lo = float(edge[0])
        hi = float(edge[-1])
        in_range &= (x >= lo) & (x <= hi)
        idx = np.searchsorted(edge, x, side="right") - 1
        idx = np.clip(idx, 0, n_bins - 1)
        axis_indices.append(idx)
        axis_sizes.append(n_bins)

    if len(edges) == 1:
        flat_idx = axis_indices[0].astype(np.int64)
    else:
        flat_idx = (axis_indices[0] * axis_sizes[1] + axis_indices[1]).astype(np.int64)
    flat_idx = np.where(in_range, flat_idx, -1)
    return flat_idx, in_range


def _compute_importance_weights(
    log_q: np.ndarray,
    potential_energies: np.ndarray,
    kbt: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute normalized FP64 Boltzmann importance weights and Kish ESS."""
    with np.errstate(over="ignore"):
        raw_log_w = -potential_energies / kbt - log_q
    log_z = float(logsumexp(raw_log_w))
    if not math.isfinite(log_z):
        raise ValueError("Importance weights overflowed or became non-finite.")
    log_weights = raw_log_w - log_z
    weights = np.exp(log_weights)
    with np.errstate(over="ignore"):
        log_sum_w2 = float(logsumexp(2.0 * log_weights))
    ess = float(np.exp(-log_sum_w2))
    ess_fraction = float(ess / float(log_q.shape[0]))
    return log_weights, weights, ess, ess_fraction


def _raw_free_energy_per_bin(
    valid_bins: np.ndarray,
    valid_log_weights: np.ndarray,
    n_total_bins: int,
    kbt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate unshifted bin free energies ``-kbt * log(sum w_i)`` in log space."""
    counts_flat = np.bincount(valid_bins, minlength=n_total_bins).astype(np.int64)
    raw_fe = np.full(n_total_bins, np.nan, dtype=np.float64)
    finite_lw = np.isfinite(valid_log_weights)
    if not np.any(finite_lw):
        return raw_fe, counts_flat

    fin_bins = valid_bins[finite_lw]
    fin_lw = valid_log_weights[finite_lw]
    max_lw = np.full(n_total_bins, -np.inf, dtype=np.float64)
    np.maximum.at(max_lw, fin_bins, fin_lw)
    scaled = np.exp(fin_lw - max_lw[fin_bins])
    sum_scaled = np.bincount(fin_bins, weights=scaled, minlength=n_total_bins)
    positive = (counts_flat > 0) & np.isfinite(max_lw) & (sum_scaled > 0.0)
    log_p = max_lw[positive] + np.log(sum_scaled[positive])
    raw_fe[positive] = -kbt * log_p
    return raw_fe, counts_flat


def _free_energy_from_log_weights(
    flat_idx: np.ndarray,
    in_range: np.ndarray,
    log_weights: np.ndarray,
    n_total_bins: int,
    grid_shape: tuple[int, ...],
    kbt: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute min-shifted bin free energy, counts, and reference flat bin index."""
    valid_bins = flat_idx[in_range]
    valid_lw = log_weights[in_range]
    raw_fe, counts_flat = _raw_free_energy_per_bin(valid_bins, valid_lw, n_total_bins, kbt)
    finite_mask = np.isfinite(raw_fe)
    fe_flat = np.full(n_total_bins, np.nan, dtype=np.float64)
    if not np.any(finite_mask):
        return fe_flat.reshape(grid_shape), counts_flat.reshape(grid_shape), -1
    min_fe = float(np.min(raw_fe[finite_mask]))
    fe_flat[finite_mask] = raw_fe[finite_mask] - min_fe
    ref_flat = int(np.nanargmin(fe_flat))
    return fe_flat.reshape(grid_shape), counts_flat.reshape(grid_shape), ref_flat


def _shift_replicate_free_energy(raw_fe: np.ndarray, ref_flat: int) -> np.ndarray:
    """Shift a bootstrap replicate to ``ref_flat`` when occupied, else its minimum."""
    finite_mask = np.isfinite(raw_fe)
    if not np.any(finite_mask):
        return raw_fe
    if ref_flat >= 0 and np.isfinite(raw_fe[ref_flat]):
        shift = float(raw_fe[ref_flat])
    else:
        shift = float(np.min(raw_fe[finite_mask]))
    shifted = np.full_like(raw_fe, np.nan)
    shifted[finite_mask] = raw_fe[finite_mask] - shift
    return shifted


def _bootstrap_free_energy_uncertainties(
    flat_idx: np.ndarray,
    in_range: np.ndarray,
    log_weights: np.ndarray,
    counts_flat: np.ndarray,
    rew_ref_flat: int,
    unw_ref_flat: int,
    n_total_bins: int,
    grid_shape: tuple[int, ...],
    kbt: float,
    n_bootstrap: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate 1-sigma bootstrap standard errors (``ddof=1``) via Welford updates."""
    n_samples = flat_idx.shape[0]
    rng = np.random.default_rng(seed)

    rew_n = np.zeros(n_total_bins, dtype=np.int64)
    rew_mean = np.zeros(n_total_bins, dtype=np.float64)
    rew_m2 = np.zeros(n_total_bins, dtype=np.float64)

    unw_n = np.zeros(n_total_bins, dtype=np.int64)
    unw_mean = np.zeros(n_total_bins, dtype=np.float64)
    unw_m2 = np.zeros(n_total_bins, dtype=np.float64)

    zero_lw = np.zeros(n_samples, dtype=np.float64)
    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, n_samples, size=n_samples)
        rep_in = in_range[sample_idx]
        rep_bins = flat_idx[sample_idx][rep_in]
        rep_lw = log_weights[sample_idx][rep_in]

        rep_rew_raw, _ = _raw_free_energy_per_bin(rep_bins, rep_lw, n_total_bins, kbt)
        rep_rew = _shift_replicate_free_energy(rep_rew_raw, rew_ref_flat)
        valid_rew = np.isfinite(rep_rew)
        rew_n[valid_rew] += 1
        delta_rew = rep_rew[valid_rew] - rew_mean[valid_rew]
        rew_mean[valid_rew] += delta_rew / rew_n[valid_rew]
        rew_m2[valid_rew] += delta_rew * (rep_rew[valid_rew] - rew_mean[valid_rew])

        rep_unw_raw, _ = _raw_free_energy_per_bin(
            rep_bins, zero_lw[: rep_bins.shape[0]], n_total_bins, kbt
        )
        rep_unw = _shift_replicate_free_energy(rep_unw_raw, unw_ref_flat)
        valid_unw = np.isfinite(rep_unw)
        unw_n[valid_unw] += 1
        delta_unw = rep_unw[valid_unw] - unw_mean[valid_unw]
        unw_mean[valid_unw] += delta_unw / unw_n[valid_unw]
        unw_m2[valid_unw] += delta_unw * (rep_unw[valid_unw] - unw_mean[valid_unw])

    occupied = counts_flat > 0
    rew_std = np.full(n_total_bins, np.nan, dtype=np.float64)
    rew_ready = occupied & (rew_n >= 2)
    rew_std[rew_ready] = np.sqrt(np.maximum(rew_m2[rew_ready] / (rew_n[rew_ready] - 1), 0.0))
    if rew_ref_flat >= 0 and occupied[rew_ref_flat]:
        rew_std[rew_ref_flat] = 0.0

    unw_std = np.full(n_total_bins, np.nan, dtype=np.float64)
    unw_ready = occupied & (unw_n >= 2)
    unw_std[unw_ready] = np.sqrt(np.maximum(unw_m2[unw_ready] / (unw_n[unw_ready] - 1), 0.0))
    if unw_ref_flat >= 0 and occupied[unw_ref_flat]:
        unw_std[unw_ref_flat] = 0.0
    return rew_std.reshape(grid_shape), unw_std.reshape(grid_shape)


def _compute_reweight_bundle(
    samples: np.ndarray | mx.array,
    log_q: np.ndarray | mx.array,
    potential_energies: np.ndarray | mx.array,
    *,
    kbt: float,
    bins: int | tuple[int, int],
    ranges: tuple[float, float] | tuple[tuple[float, float], tuple[float, float]] | None,
    n_bootstrap: int,
    seed: int,
) -> dict[str, object]:
    """Validate inputs and compute all FP64 importance-reweighting outputs."""
    samples_2d, ndim_space = _normalize_samples_for_reweight(samples)
    n_samples = samples_2d.shape[0]
    log_q_f64 = _normalize_1d_vector(log_q, "log_q", n_samples)
    energies_f64 = _normalize_1d_vector(potential_energies, "potential_energies", n_samples)
    kbt_val = _validate_float(kbt, "kbt", min_value=0.0, strict_min=True)
    n_boot = _validate_int(n_bootstrap, "n_bootstrap", min_value=2)
    seed_val = _validate_int(seed, "seed")

    grid_shape, edges, centers = _normalize_bins_and_ranges(samples_2d, ndim_space, bins, ranges)
    n_total_bins = int(math.prod(grid_shape))

    log_weights, weights, ess, ess_fraction = _compute_importance_weights(
        log_q_f64, energies_f64, kbt_val
    )
    flat_idx, in_range = _assign_bins(samples_2d, edges)
    if not np.any(in_range):
        raise ValueError("No samples fell inside the specified histogram ranges.")
    reweighted_fe, counts, rew_ref_flat = _free_energy_from_log_weights(
        flat_idx, in_range, log_weights, n_total_bins, grid_shape, kbt_val
    )
    unweighted_fe, _, unw_ref_flat = _free_energy_from_log_weights(
        flat_idx,
        in_range,
        np.zeros(n_samples, dtype=np.float64),
        n_total_bins,
        grid_shape,
        kbt_val,
    )
    reweighted_unc, unweighted_unc = _bootstrap_free_energy_uncertainties(
        flat_idx,
        in_range,
        log_weights,
        counts.reshape(-1),
        rew_ref_flat,
        unw_ref_flat,
        n_total_bins,
        grid_shape,
        kbt_val,
        n_boot,
        seed_val,
    )
    return {
        "log_weights": log_weights,
        "weights": weights,
        "ess": ess,
        "ess_fraction": ess_fraction,
        "edges": edges,
        "centers": centers,
        "reweighted_free_energy": reweighted_fe,
        "unweighted_free_energy": unweighted_fe,
        "reweighted_uncertainty": reweighted_unc,
        "unweighted_uncertainty": unweighted_unc,
        "counts": counts,
        "kbt": kbt_val,
    }
