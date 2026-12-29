"""Internal pure NumPy/SciPy FP64 helpers for MBAR and PMF estimation."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp

from mlx_atomistic._autocorrelation import autocorrelation

_EIG_TOL = 1e-12
_DIGEST_CHUNK_COLS = 8_192
_COVARIANCE_BLOCK_ENTRIES = 65_536


def _contains_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_contains_bool(item) for item in value.flat)
        return False
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_bool(item) for item in value)
    return False


def _freeze_array(value: object, *, dtype: np.dtype[Any] | type[Any]) -> np.ndarray:
    arr = np.array(value, dtype=dtype, copy=True)
    arr.flags.writeable = False
    return arr


def _validate_real_scalar(value: object, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a finite real scalar"
        raise ValueError(msg)
    scalar = float(value)
    if not np.isfinite(scalar):
        msg = f"{name} must be finite"
        raise ValueError(msg)
    return scalar


def _validate_positive_scalar(value: object, *, name: str) -> float:
    scalar = _validate_real_scalar(value, name=name)
    if scalar <= 0.0:
        msg = f"{name} must be finite and positive"
        raise ValueError(msg)
    return scalar


def _inspect_real_array(value: object, *, name: str) -> tuple[np.ndarray, int]:
    """Validate non-boolean real numeric array without casting to float64."""

    if _contains_bool(value):
        msg = f"{name} must be a non-boolean real numeric array"
        raise ValueError(msg)
    raw = np.asarray(value)
    if (
        raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        msg = f"{name} must be a real numeric array"
        raise ValueError(msg)
    cast_bytes = 0 if raw.dtype == np.float64 else 8 * int(raw.size)
    return raw, cast_bytes


def _as_real_float64_array(value: object, *, name: str) -> np.ndarray:
    raw, _ = _inspect_real_array(value, name=name)
    return np.asarray(raw, dtype=np.float64)


def _inspect_mbar_inputs(
    u_kn: object,
    n_k: object,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate shapes, types, and counts without casting ``u_kn`` to float64."""

    raw_u, cast_bytes = _inspect_real_array(u_kn, name="u_kn")
    if raw_u.ndim != 2:
        msg = f"u_kn must be 2D with shape (K, N), got {raw_u.shape}"
        raise ValueError(msg)
    k_states, n_total = int(raw_u.shape[0]), int(raw_u.shape[1])
    if k_states < 1 or n_total < 1:
        msg = f"u_kn must have K >= 1 and N >= 1, got shape {raw_u.shape}"
        raise ValueError(msg)

    if _contains_bool(n_k):
        msg = "n_k must contain non-negative integer counts"
        raise ValueError(msg)
    raw_n = np.asarray(n_k)
    if raw_n.ndim != 1 or raw_n.shape != (k_states,):
        msg = f"n_k must have shape ({k_states},), got {raw_n.shape}"
        raise ValueError(msg)
    if raw_n.dtype == np.bool_ or not np.issubdtype(raw_n.dtype, np.integer):
        msg = "n_k must contain non-negative integer counts"
        raise ValueError(msg)
    counts = np.asarray(raw_n, dtype=np.int64)
    if np.any(counts < 0):
        msg = "n_k counts must be non-negative"
        raise ValueError(msg)
    if int(np.sum(counts)) != n_total:
        msg = f"sum(n_k) = {int(np.sum(counts))} must equal u_kn.shape[1] = {n_total}"
        raise ValueError(msg)

    return raw_u, counts, cast_bytes


def _inspect_target_u_n(
    target_u_n: object,
    *,
    n_total: int,
) -> tuple[np.ndarray, int]:
    """Validate shape and dtype of ``target_u_n`` without casting to float64."""

    raw_t, cast_bytes = _inspect_real_array(target_u_n, name="target_u_n")
    if raw_t.ndim != 1 or raw_t.shape != (n_total,):
        msg = f"target_u_n must have shape ({n_total},), got {raw_t.shape}"
        raise ValueError(msg)
    return raw_t, cast_bytes


def _check_rows_finite(u: np.ndarray) -> None:
    """Verify finiteness row by row without allocating a K x N boolean mask."""

    for row in range(int(u.shape[0])):
        if not np.all(np.isfinite(u[row])):
            msg = "u_kn values must be finite"
            raise ValueError(msg)


def _mbar_problem_digest(u_kn: np.ndarray, counts_k: np.ndarray) -> str:
    """Return a streaming SHA-256 digest of canonical FP64 ``u_kn`` and ``counts_k``."""

    k_states, n_total = int(u_kn.shape[0]), int(u_kn.shape[1])
    hasher = hashlib.sha256()
    hasher.update(b"mlx_atomistic.mbar_problem.v1\0")
    hasher.update(struct.pack("<QQ", k_states, n_total))
    hasher.update(np.ascontiguousarray(counts_k, dtype="<i8").tobytes())
    buf = np.empty(min(n_total, _DIGEST_CHUNK_COLS), dtype="<f8")
    for row in range(k_states):
        u_row = u_kn[row]
        for start in range(0, n_total, _DIGEST_CHUNK_COLS):
            stop = min(start + _DIGEST_CHUNK_COLS, n_total)
            chunk = buf[: stop - start]
            chunk[:] = u_row[start:stop]
            # Normalize -0.0 to +0.0 without changing any nonzero finite value.
            chunk += 0.0
            hasher.update(chunk.tobytes())
    return hasher.hexdigest()


def _is_heterogeneous_g_k(g_k: np.ndarray | None, counts_k: np.ndarray) -> bool:
    if g_k is None:
        return False
    sampled_g = g_k[counts_k > 0]
    if sampled_g.size <= 1:
        return False
    return not bool(np.allclose(sampled_g, sampled_g[0]))


def _reporting_woodbury_stage_bytes(
    *,
    k_states: int,
    k_sampled: int,
    n_total: int,
    u_cast_bytes: int,
) -> int:
    all_sampled = k_sampled == k_states
    w_all_bytes = 8 * n_total * k_states
    w_s_bytes = 0 if all_sampled else 8 * n_total * k_sampled
    q_bytes = 8 * n_total * k_sampled
    return (
        u_cast_bytes
        + w_all_bytes
        + w_s_bytes
        + q_bytes
        + 32 * n_total
        + 32 * k_sampled * k_sampled
    )


def _pmf_1d_workspace_bytes(
    *,
    k_states: int,
    k_sampled: int,
    n_total: int,
    n_bins: int,
    max_window_n: int,
    u_cast_bytes: int,
    cv_cast_bytes: int,
    heterogeneous_g_k: bool,
) -> int:
    """Forecast peak scratch and final read-only output bytes for ``pmf_1d_from_mbar``."""

    m_occ_max = min(n_bins, n_total)
    woodbury_stage = (
        _reporting_woodbury_stage_bytes(
            k_states=k_states,
            k_sampled=k_sampled,
            n_total=n_total,
            u_cast_bytes=u_cast_bytes,
        )
        + cv_cast_bytes
        + 56 * n_total
        + 8 * k_states * n_bins
        + 40 * n_bins
    )
    cov_occ_factor = 176 if heterogeneous_g_k else 40
    gk_win_bytes = 16 * max_window_n * m_occ_max if heterogeneous_g_k else 0
    cov_stage = (
        u_cast_bytes
        + cv_cast_bytes
        + 8 * n_total * k_sampled
        + 56 * n_total
        + 16 * k_states * n_bins
        + 96 * n_bins
        + 16 * n_bins * n_bins
        + cov_occ_factor * m_occ_max * m_occ_max
        + gk_win_bytes
        + 16 * k_sampled * k_sampled
    )
    return max(woodbury_stage, cov_stage) + 65_536


def _pmf_2d_workspace_bytes(
    *,
    k_states: int,
    k_sampled: int,
    n_total: int,
    n_phi: int,
    n_psi: int,
    u_cast_bytes: int,
    cv_cast_bytes: int,
    heterogeneous_g_k: bool,
) -> int:
    """Forecast peak scratch and output bytes for ``pmf_2d_from_mbar``."""

    n_bins = n_phi * n_psi
    output_bytes = 8 * k_states * n_bins + 64 * n_bins + 32 * (n_phi + n_psi)
    woodbury_stage = (
        _reporting_woodbury_stage_bytes(
            k_states=k_states,
            k_sampled=k_sampled,
            n_total=n_total,
            u_cast_bytes=u_cast_bytes,
        )
        + cv_cast_bytes
        + 64 * n_total
        + output_bytes
    )
    loop_stage = (
        u_cast_bytes
        + cv_cast_bytes
        + 8 * n_total * k_sampled
        + (80 if heterogeneous_g_k else 64) * n_total
        + output_bytes
        + 16 * k_sampled * k_sampled
    )
    return max(woodbury_stage, loop_stage) + 65_536


def _bin_expectation_2d_workspace_bytes(
    *,
    k_states: int,
    k_sampled: int,
    n_total: int,
    n_x: int,
    n_y: int,
    u_cast_bytes: int,
    cv_cast_bytes: int,
    obs_cast_bytes: int,
    has_pmf: bool,
    heterogeneous_g_k: bool,
) -> int:
    """Forecast peak scratch and frozen output bytes for ``bin_expectation_2d_from_mbar``."""

    n_bins = n_x * n_y
    output_bytes = (128 if has_pmf else 72) * n_bins + 48 * (n_x + n_y)
    woodbury_stage = (
        _reporting_woodbury_stage_bytes(
            k_states=k_states,
            k_sampled=k_sampled,
            n_total=n_total,
            u_cast_bytes=u_cast_bytes,
        )
        + cv_cast_bytes
        + obs_cast_bytes
        + 64 * n_total
        + output_bytes
    )
    loop_stage = (
        u_cast_bytes
        + cv_cast_bytes
        + obs_cast_bytes
        + 8 * n_total * k_sampled
        + (96 if heterogeneous_g_k else 64) * n_total
        + output_bytes
        + 16 * k_sampled * k_sampled
    )
    return max(woodbury_stage, loop_stage) + 65_536


def _basin_diff_workspace_bytes(
    *,
    k_states: int,
    k_sampled: int,
    n_total: int,
    u_cast_bytes: int,
    mask_cast_bytes: int,
    heterogeneous_g_k: bool,
) -> int:
    """Forecast peak scratch bytes for ``basin_free_energy_difference``."""

    woodbury_stage = (
        _reporting_woodbury_stage_bytes(
            k_states=k_states,
            k_sampled=k_sampled,
            n_total=n_total,
            u_cast_bytes=u_cast_bytes,
        )
        + mask_cast_bytes
        + 48 * n_total
    )
    eval_stage = (
        u_cast_bytes
        + mask_cast_bytes
        + 8 * n_total * k_sampled
        + (64 if heterogeneous_g_k else 48) * n_total
        + 16 * k_sampled * k_sampled
    )
    return max(woodbury_stage, eval_stage) + 65_536


def _solve_mbar_workspace_bytes(
    *,
    k_states: int,
    k_sampled: int,
    n_total: int,
    max_window_n: int,
    u_cast_bytes: int,
    target_cast_bytes: int,
    heterogeneous_g_k: bool,
) -> int:
    """Forecast peak simultaneous scratch bytes for one ``solve_mbar`` call."""

    all_sampled = k_sampled == k_states
    u_s_bytes = 0 if all_sampled else 8 * k_sampled * n_total
    solve_stage = u_cast_bytes + u_s_bytes + (0 if k_sampled <= 1 else 8 * k_sampled * n_total)
    weights_stage = u_cast_bytes + 8 * k_states * n_total
    w_s_bytes = 0 if all_sampled else 8 * k_sampled * n_total
    g_k_bytes = 16 * max(k_states - 1, 0) * max_window_n if heterogeneous_g_k else 0
    cov_stage = 8 * k_states * n_total + 8 * k_sampled * n_total + max(w_s_bytes, g_k_bytes)
    aux_bytes = target_cast_bytes + 96 * n_total + 64 * k_states * k_states + 65_536
    return max(solve_stage, weights_stage, cov_stage) + aux_bytes


def _state_path_workspace_bytes(n_selected: int) -> int:
    """Forecast peak scratch and output bytes for ``state_path_from_mbar``."""

    # Three square arrays are alive, both while the states are checked and for the steps.
    return 24 * n_selected * n_selected + 256 * n_selected + 65_536


def _binding_workspace_bytes(n_bins: int, n_selected: int, covariance_type: type | None) -> int:
    """Forecast peak scratch bytes for ``binding_free_energy_from_1d_pmf``."""

    # The profile checks end before the arrays of the selected bins reach their peak.
    vectors = 40 * n_bins + 112 * n_selected + 65_536
    if covariance_type is None:
        return vectors
    # A few square blocks of one row or more are alive while the variance is summed.
    block = max(n_selected, min(n_selected * n_selected, _COVARIANCE_BLOCK_ENTRIES))
    gathered = 0
    if not issubclass(covariance_type, np.ndarray):
        # Only the selected rows of a sequence are converted, one after another.
        gathered = 8 * n_selected * n_selected + 32 * n_bins
    return vectors + 96 * block + gathered


def _validate_mbar_inputs(u_kn: object, n_k: object) -> tuple[np.ndarray, np.ndarray]:
    raw_u, counts, _ = _inspect_mbar_inputs(u_kn, n_k)
    u = raw_u if raw_u.dtype == np.float64 else np.asarray(raw_u, dtype=np.float64)
    _check_rows_finite(u)
    return u, counts


def _mbar_objective_and_gradient(
    f_free: np.ndarray,
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    col_ref: np.ndarray | None = None,
    work: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Return the MBAR dual objective and gradient on free states in ``O(K N)`` work.

    Assumes all states in ``n_k`` have positive sample counts and fixes the
    gauge ``f[0] = 0.0``. When ``col_ref`` is supplied, per-column offsets are
    cancelled before adding ``log(N_k) + f_k`` so large absolute potentials
    retain full float64 precision without copying ``u_kn``. When ``work`` is
    supplied, all ``(K, N)`` intermediates run in place inside ``work``, which
    holds ``q_{k, n} = N_k W_{n, k}`` on return.
    """

    k_states, n_total = u_kn.shape
    f_full = np.empty(k_states, dtype=np.float64)
    f_full[0] = 0.0
    f_full[1:] = f_free

    counts_f = n_k.astype(np.float64)
    log_n = np.log(counts_f)
    inv_n = 1.0 / float(n_total)

    shift = log_n + f_full
    buf = np.empty((k_states, n_total), dtype=np.float64) if work is None else work
    if col_ref is None:
        np.subtract(shift[:, None], u_kn, out=buf)
    else:
        np.subtract(col_ref[None, :], u_kn, out=buf)
        buf += shift[:, None]

    # Stable in-place logsumexp and softmax q_{k, n} = N_k * W_{n, k} inside buf.
    col_max = np.max(buf, axis=0)
    buf -= col_max[None, :]
    np.exp(buf, out=buf)
    col_sum = np.sum(buf, axis=0)
    log_denom = col_max + np.log(col_sum)
    objective = float(np.sum(log_denom) * inv_n - np.dot(counts_f, f_full) * inv_n)

    buf /= col_sum[None, :]
    row_sums = np.sum(buf, axis=1)
    grad_full = row_sums * inv_n - counts_f * inv_n
    return objective, grad_full[1:]


def _mbar_objective_grad_hessian(
    f_free: np.ndarray,
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    col_ref: np.ndarray | None = None,
    work: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return the MBAR dual objective, gradient, and Hessian on free states.

    The Hessian adds a ``K x K`` product over all samples, ``O(K^2 N)`` work. Only a
    Newton step needs it. The arguments are those of ``_mbar_objective_and_gradient``.
    """

    buf = np.empty(u_kn.shape, dtype=np.float64) if work is None else work
    objective, grad = _mbar_objective_and_gradient(f_free, u_kn, n_k, col_ref=col_ref, work=buf)
    hess_full = (np.diag(np.sum(buf, axis=1)) - buf @ buf.T) * (1.0 / float(u_kn.shape[1]))
    return objective, grad, hess_full[1:, 1:]


def _woodbury_null_tol(n_sampled: int, *, eig_tol: float = _EIG_TOL) -> float:
    """Return the Woodbury pseudoinverse null-mode cutoff for ``n_sampled`` states."""

    return max(float(eig_tol), float(n_sampled) * 1e-10)


def _count_woodbury_null_modes(
    overlap_eigenvalues: object,
    *,
    n_sampled: int,
    eig_tol: float = _EIG_TOL,
) -> int:
    """Count sampled-state overlap modes inside the Woodbury null cutoff."""

    eigs = _as_real_float64_array(overlap_eigenvalues, name="mbar.overlap_eigenvalues")
    if eigs.ndim != 1 or n_sampled < 1 or eigs.size < n_sampled:
        msg = (
            f"mbar.overlap_eigenvalues must be 1D with at least {n_sampled} "
            f"entries, got shape {eigs.shape}"
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(eigs)):
        msg = "mbar.overlap_eigenvalues must be finite"
        raise ValueError(msg)
    null_tol = _woodbury_null_tol(n_sampled, eig_tol=eig_tol)
    sampled_eigs = np.sort(eigs)[-n_sampled:]
    return int(np.count_nonzero((1.0 - sampled_eigs) <= null_tol))


def _woodbury_spectral_decomposition(
    w_s: np.ndarray,
    n_s: np.ndarray,
    *,
    eig_tol: float = _EIG_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(Q, eigvals, V, alpha)`` for the symmetric Woodbury covariance form."""

    sqrt_n = np.sqrt(n_s.astype(np.float64))
    q_mat = w_s * sqrt_n[None, :]
    s_mat = q_mat.T @ q_mat
    s_mat = 0.5 * (s_mat + s_mat.T)
    eigvals, eigvecs = np.linalg.eigh(s_mat)
    null_tol = _woodbury_null_tol(int(n_s.shape[0]), eig_tol=eig_tol)
    alpha = np.zeros_like(eigvals)
    near_one = (1.0 - eigvals) <= null_tol
    positive = (eigvals > eig_tol) & (~near_one)
    alpha[near_one] = -1.0 / np.maximum(eigvals[near_one], eig_tol)
    alpha[positive] = 1.0 / (1.0 - eigvals[positive])
    return q_mat, eigvals, eigvecs, alpha


def _woodbury_spectral_factor(
    w_s: np.ndarray,
    n_s: np.ndarray,
    *,
    eig_tol: float = _EIG_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(Q, V, alpha)`` for the symmetric Woodbury covariance form."""

    q_mat, _, eigvecs, alpha = _woodbury_spectral_decomposition(w_s, n_s, eig_tol=eig_tol)
    return q_mat, eigvecs, alpha


def _woodbury_identified_spectral_factor(
    free_energies: np.ndarray,
    u: np.ndarray,
    counts_k: np.ndarray,
    *,
    eig_tol: float = _EIG_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the Woodbury spectral factor and reject disconnected ``(u, counts_k)``."""

    sampled_mask = counts_k > 0
    n_s = counts_k[sampled_mask]
    k_sampled = int(n_s.shape[0])
    _, w_all = _weights_from_free_energies(free_energies, u, counts_k)
    w_s = w_all if k_sampled == int(u.shape[0]) else w_all[:, sampled_mask]
    q_mat, eigvals, eigvecs, alpha = _woodbury_spectral_decomposition(
        w_s, n_s, eig_tol=eig_tol
    )
    del w_s, w_all
    null_modes = _count_woodbury_null_modes(eigvals, n_sampled=k_sampled, eig_tol=eig_tol)
    if null_modes != 1:
        null_tol = _woodbury_null_tol(k_sampled, eig_tol=eig_tol)
        msg = (
            f"supplied u_kn and n_k have a disconnected or numerically unresolved "
            f"sampled overlap graph ({null_modes} null modes within Woodbury null "
            f"tolerance {null_tol:.3e} for {k_sampled} sampled states), refusing "
            f"to report an unidentified quantitative estimate"
        )
        raise ValueError(msg)
    return q_mat, eigvecs, alpha


def _woodbury_mbar_covariance_from_factor(
    w_all: np.ndarray,
    q_mat: np.ndarray,
    eigvecs: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Compute the Shirts & Chodera (2008) Eq. (8) covariance from a spectral factor."""

    z_mat = (w_all.T @ q_mat) @ eigvecs
    theta = w_all.T @ w_all + (z_mat * alpha[None, :]) @ z_mat.T
    return 0.5 * (theta + theta.T)


def _woodbury_mbar_covariance(
    w_all: np.ndarray,
    w_s: np.ndarray,
    n_s: np.ndarray,
    *,
    eig_tol: float = _EIG_TOL,
) -> np.ndarray:
    """Compute the Shirts & Chodera (2008) Eq. (8) covariance via Woodbury.

    Avoids constructing any ``N x N`` matrix. Complexity is ``O(N K^2 + K^3)``.
    """

    q_mat, eigvecs, alpha = _woodbury_spectral_factor(w_s, n_s, eig_tol=eig_tol)
    return _woodbury_mbar_covariance_from_factor(w_all, q_mat, eigvecs, alpha)


def _log_denom_shifted_from_u(
    u_kn: np.ndarray,
    f_sampled: np.ndarray,
    n_k: np.ndarray,
    col_ref: np.ndarray,
) -> np.ndarray:
    """Compute ``logsumexp_k(col_ref - u_s[k] + log(N_k) + f_k)`` in O(N) scratch."""

    n_total = int(u_kn.shape[1])
    sampled_indices = np.flatnonzero(n_k > 0)
    shift_s = np.log(n_k[sampled_indices].astype(np.float64)) + f_sampled
    col_max = np.full(n_total, -np.inf, dtype=np.float64)
    row_buf = np.empty(n_total, dtype=np.float64)
    for pos, k in enumerate(sampled_indices.tolist()):
        np.subtract(col_ref, u_kn[k], out=row_buf)
        row_buf += float(shift_s[pos])
        np.maximum(col_max, row_buf, out=col_max)
    col_sum = np.zeros(n_total, dtype=np.float64)
    for pos, k in enumerate(sampled_indices.tolist()):
        np.subtract(col_ref, u_kn[k], out=row_buf)
        row_buf += float(shift_s[pos])
        row_buf -= col_max
        np.exp(row_buf, out=row_buf)
        col_sum += row_buf
    return col_max + np.log(col_sum)


def _weights_from_free_energies(
    f_all: np.ndarray,
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    col_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(log_denom_shifted, W_nk)`` for all states with one ``(N, K)`` buffer.

    ``log_denom_shifted = log_denom + col_ref`` cancels per-sample column
    offsets before adding ``f_all``.
    """

    k_states, n_total = u_kn.shape
    sampled = n_k > 0
    if col_ref is None:
        col_ref = np.min(u_kn[sampled], axis=0)
    log_denom_shifted = _log_denom_shifted_from_u(u_kn, f_all[sampled], n_k, col_ref)
    w_nk = np.empty((n_total, k_states), dtype=np.float64)
    row_buf = np.empty(n_total, dtype=np.float64)
    for k in range(k_states):
        np.subtract(col_ref, u_kn[k], out=row_buf)
        row_buf += float(f_all[k])
        row_buf -= log_denom_shifted
        np.exp(row_buf, out=row_buf)
        w_nk[:, k] = row_buf
    return log_denom_shifted, w_nk


def _newton_solve(hess: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve an SPD linear system via Cholesky with escalating jitter fallback."""

    size = hess.shape[0]
    sym = 0.5 * (hess + hess.T)
    for jitter in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
        matrix = sym if jitter == 0.0 else sym + jitter * np.eye(size, dtype=np.float64)
        try:
            factor = cho_factor(matrix, lower=True, check_finite=True)
            return cho_solve(factor, rhs, check_finite=True)
        except np.linalg.LinAlgError:
            continue
    step, *_ = np.linalg.lstsq(sym, rhs, rcond=1e-12)
    return step


def _normalize_bins_1d(bins: int) -> int:
    if isinstance(bins, (bool, np.bool_)) or not isinstance(bins, (int, np.integer)):
        msg = "bins must be a positive integer"
        raise ValueError(msg)
    b_val = int(bins)
    if b_val < 1:
        msg = "bins must be at least 1"
        raise ValueError(msg)
    return b_val


def _normalize_bins_2d(bins: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(bins, (bool, np.bool_)):
        msg = "bins must be an int or a 2-tuple of ints"
        raise ValueError(msg)
    if isinstance(bins, (int, np.integer)):
        b = int(bins)
        if b < 1:
            msg = "bins must be at least 1"
            raise ValueError(msg)
        return b, b
    if isinstance(bins, (str, bytes)) or not isinstance(bins, Sequence) or len(bins) != 2:
        msg = "bins must be an int or a 2-tuple of ints"
        raise ValueError(msg)
    b0 = _normalize_bins_1d(bins[0])
    b1 = _normalize_bins_1d(bins[1])
    return b0, b1


def _validate_range_pair(bounds: object, *, name: str) -> tuple[float, float]:
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence) or len(bounds) != 2:
        msg = f"{name} must be a (low, high) pair"
        raise ValueError(msg)
    lo = _validate_real_scalar(bounds[0], name=f"{name}[0]")
    hi = _validate_real_scalar(bounds[1], name=f"{name}[1]")
    if not lo < hi:
        msg = f"{name} must satisfy low < high, got ({lo}, {hi})"
        raise ValueError(msg)
    return lo, hi


def _cut_bins(edges: np.ndarray, lo: float, hi: float) -> tuple[int, int]:
    """Return the first bin that ``[lo, hi]`` cuts and the end of these bins, without an array.

    Both stay within the profile, also for edges that are not checked yet.
    """

    n_bins = edges.size - 1
    first = max(int(np.searchsorted(edges, lo, side="right")) - 1, 0)
    stop = min(int(np.searchsorted(edges, hi, side="left")), n_bins)
    return first, max(first, stop)


def _bin_parts(
    edges: np.ndarray, free_energy: np.ndarray, lo: float, hi: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the occupied bins that ``[lo, hi]`` cuts and the ends of their parts inside it."""

    first, stop = _cut_bins(edges, lo, hi)
    bins = first + np.flatnonzero(np.isfinite(free_energy[first:stop]))
    return bins, np.maximum(edges[bins], lo), np.minimum(edges[bins + 1], hi)


def _bin_axis_explicit(
    values: np.ndarray,
    lo: float,
    hi: float,
    n_bins: int,
    *,
    periodic: bool,
) -> tuple[np.ndarray, np.ndarray]:
    width = hi - lo
    if width <= 0.0 or not np.isfinite(width):
        msg = f"range ({lo}, {hi}) must be finite with lo < hi"
        raise ValueError(msg)
    edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
    if periodic:
        # Preserve values already in [lo, hi) so nextafter(hi, lo) clamps to bin n_bins - 1
        # even when (values - lo) rounds to width in IEEE 754 arithmetic.
        in_primary = (values >= lo) & (values < hi)
        wrapped = np.where(in_primary, values - lo, (values - lo) % width)
        idx = np.clip(np.floor(wrapped * (n_bins / width)).astype(np.int64), 0, n_bins - 1)
    else:
        idx = np.full(values.shape, -1, dtype=np.int64)
        in_range = (values >= lo) & (values <= hi)
        if np.any(in_range):
            scaled = np.floor((values[in_range] - lo) * (n_bins / width)).astype(np.int64)
            idx[in_range] = np.clip(scaled, 0, n_bins - 1)
    return edges, idx


def _bin_axis(
    values: np.ndarray, lo: float, hi: float, n_bins: int
) -> tuple[np.ndarray, np.ndarray]:
    width = hi - lo
    if width <= 0.0 or not np.isfinite(width):
        msg = f"range ({lo}, {hi}) must be finite with lo < hi"
        raise ValueError(msg)
    is_periodic_2pi = abs(width - 2.0 * np.pi) <= 1e-6
    return _bin_axis_explicit(values, lo, hi, n_bins, periodic=is_periodic_2pi)


def _normalize_statistical_inefficiencies(
    statistical_inefficiencies: float | np.ndarray | None,
    k_states: int,
) -> np.ndarray | None:
    if statistical_inefficiencies is None:
        return None
    arr = _as_real_float64_array(
        statistical_inefficiencies,
        name="statistical_inefficiencies",
    )
    if arr.ndim == 0:
        val = float(arr)
        if not np.isfinite(val) or val < 1.0:
            msg = "statistical_inefficiencies must be finite and >= 1.0"
            raise ValueError(msg)
        return np.full((k_states,), val, dtype=np.float64)
    if arr.shape != (k_states,):
        msg = f"statistical_inefficiencies must be scalar or shape ({k_states},)"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)) or np.any(arr < 1.0):
        msg = "statistical_inefficiencies must be finite and >= 1.0"
        raise ValueError(msg)
    return arr


def _scale_pmf_variance_g_k(
    var_woodbury: float,
    z_diff: np.ndarray,
    *,
    q_mat: np.ndarray,
    eigvecs: np.ndarray,
    alpha: np.ndarray,
    counts_k: np.ndarray,
    g_k: np.ndarray | None,
    s_idx: np.ndarray,
    w_bin: np.ndarray,
    ref_samples: np.ndarray,
    w_ref: np.ndarray,
) -> float:
    """Apply scalar or heterogeneous per-window g_k sandwich scaling."""

    if g_k is None or var_woodbury <= 0.0:
        return max(var_woodbury, 0.0)
    sampled_g = g_k[counts_k > 0]
    if np.allclose(sampled_g, sampled_g[0]):
        return max(float(sampled_g[0]) * var_woodbury, 0.0)

    coeff = eigvecs @ (alpha * z_diff)
    psi = q_mat @ coeff
    psi[s_idx] += w_bin
    psi[ref_samples] -= w_ref
    var_g = 0.0
    var_1 = 0.0
    win_offset = 0
    for k_idx, n_val in enumerate(counts_k.tolist()):
        if n_val > 0:
            psi_k = psi[win_offset : win_offset + n_val]
            centered = psi_k - float(np.mean(psi_k))
            ss = float(np.dot(centered, centered))
            var_1 += ss
            var_g += float(g_k[k_idx]) * ss
            win_offset += n_val
    if var_1 > 0.0:
        return max(var_woodbury * (var_g / var_1), 0.0)
    return max(var_woodbury * float(np.max(sampled_g)), 0.0)


def _whiten_scale_covariance_g_k(
    c_0: np.ndarray,
    s_1: np.ndarray,
    s_g: np.ndarray,
    *,
    max_g: float,
) -> np.ndarray:
    """Apply whitened PSD g_k sandwich scaling to a free-block covariance."""

    c_sym = 0.5 * (c_0 + c_0.T)
    s_1_sym = 0.5 * (s_1 + s_1.T)
    s_g_sym = 0.5 * (s_g + s_g.T)
    eigvals_c, eigvecs_c = np.linalg.eigh(c_sym)
    max_c = float(np.max(eigvals_c)) if eigvals_c.size > 0 else 0.0
    if max_c <= 0.0:
        return np.zeros_like(c_sym)
    pos_c = eigvals_c > max(_EIG_TOL * max_c, 1e-30)
    u_c = eigvecs_c[:, pos_c]
    lam_c = eigvals_c[pos_c]
    sqrt_lam_c = np.sqrt(lam_c)
    white = u_c * (1.0 / sqrt_lam_c)[None, :]
    t_1 = white.T @ s_1_sym @ white
    t_1 = 0.5 * (t_1 + t_1.T)
    t_g = white.T @ s_g_sym @ white
    t_g = 0.5 * (t_g + t_g.T)

    mu, q_1 = np.linalg.eigh(t_1)
    max_mu = float(np.max(mu)) if mu.size > 0 else 0.0
    mu_tol = max(_EIG_TOL * max(1.0, max_mu), 1e-12)
    pos_mu = mu > mu_tol
    inv_sqrt_mu = np.where(pos_mu, 1.0 / np.sqrt(np.where(pos_mu, mu, 1.0)), 0.0)
    r_pos = (q_1 * inv_sqrt_mu[None, :]) @ q_1.T
    p_null = (q_1 * np.where(~pos_mu, 1.0, 0.0)[None, :]) @ q_1.T
    t_eff = r_pos @ t_g @ r_pos.T + float(max_g) * p_null
    t_eff = 0.5 * (t_eff + t_eff.T)

    unwhite = u_c * sqrt_lam_c[None, :]
    cov_free = unwhite @ t_eff @ unwhite.T
    return 0.5 * (cov_free + cov_free.T)


def _scale_pmf_covariance_g_k(
    cov_iid: np.ndarray,
    z_diff: np.ndarray,
    *,
    ref_pos: int,
    q_mat: np.ndarray,
    eigvecs: np.ndarray,
    alpha: np.ndarray,
    counts_k: np.ndarray,
    g_k: np.ndarray | None,
    bin_samples: list[np.ndarray],
    bin_weights: list[np.ndarray],
) -> np.ndarray:
    """Scale gauge-shifted occupied-bin Woodbury covariance by g_k."""

    m_occ = cov_iid.shape[0]
    if g_k is None or m_occ <= 1:
        out = 0.5 * (cov_iid + cov_iid.T)
        out[ref_pos, :] = 0.0
        out[:, ref_pos] = 0.0
        np.fill_diagonal(out, np.maximum(np.diag(out), 0.0))
        return out

    sampled_g = g_k[counts_k > 0]
    if np.allclose(sampled_g, sampled_g[0]):
        scaled = float(sampled_g[0]) * cov_iid
        scaled = 0.5 * (scaled + scaled.T)
        scaled[ref_pos, :] = 0.0
        scaled[:, ref_pos] = 0.0
        np.fill_diagonal(scaled, np.maximum(np.diag(scaled), 0.0))
        return scaled

    free_idx = np.array([i for i in range(m_occ) if i != ref_pos], dtype=np.int64)
    m_free = int(free_idx.size)
    n_total = int(q_mat.shape[0])

    a_mat = eigvecs @ (alpha[:, None] * z_diff[free_idx].T)

    sample_col = np.full(n_total, -1, dtype=np.int64)
    sample_w = np.zeros(n_total, dtype=np.float64)
    for col, occ_pos in enumerate(free_idx.tolist()):
        s_idx = bin_samples[occ_pos]
        sample_col[s_idx] = col
        sample_w[s_idx] = bin_weights[occ_pos]

    ref_w_full = np.zeros(n_total, dtype=np.float64)
    ref_w_full[bin_samples[ref_pos]] = bin_weights[ref_pos]

    s_1 = np.zeros((m_free, m_free), dtype=np.float64)
    s_g = np.zeros((m_free, m_free), dtype=np.float64)
    win_offset = 0
    for k_idx, n_val in enumerate(counts_k.tolist()):
        if n_val > 0:
            sl = slice(win_offset, win_offset + n_val)
            psi_k = q_mat[sl] @ a_mat
            cols_k = sample_col[sl]
            valid = cols_k >= 0
            if np.any(valid):
                psi_k[np.flatnonzero(valid), cols_k[valid]] += sample_w[sl][valid]
            rw_k = ref_w_full[sl]
            if np.any(rw_k != 0.0):
                psi_k -= rw_k[:, None]
            centered = psi_k - np.mean(psi_k, axis=0, keepdims=True)
            gram = centered.T @ centered
            s_1 += gram
            s_g += float(g_k[k_idx]) * gram
            win_offset += n_val

    c_0 = cov_iid[np.ix_(free_idx, free_idx)]
    cov_free = _whiten_scale_covariance_g_k(
        c_0,
        s_1,
        s_g,
        max_g=float(np.max(sampled_g)),
    )
    cov_out = np.zeros_like(cov_iid)
    cov_out[np.ix_(free_idx, free_idx)] = cov_free
    cov_out = 0.5 * (cov_out + cov_out.T)
    cov_out[ref_pos, :] = 0.0
    cov_out[:, ref_pos] = 0.0
    np.fill_diagonal(cov_out, np.maximum(np.diag(cov_out), 0.0))
    return cov_out


def _scale_mbar_covariance_g_k(
    cov_iid: np.ndarray,
    w_all: np.ndarray,
    counts_k: np.ndarray,
    g_k: np.ndarray,
    *,
    spectral_factor: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Scale gauge-projected MBAR covariance by scalar or per-window g_k."""

    k_states = cov_iid.shape[0]
    if k_states <= 1:
        return cov_iid.copy()
    sampled_mask = counts_k > 0
    sampled_g = g_k[sampled_mask]
    if np.allclose(sampled_g, sampled_g[0]):
        scaled = float(sampled_g[0]) * cov_iid
        scaled = 0.5 * (scaled + scaled.T)
        scaled[0, :] = 0.0
        scaled[:, 0] = 0.0
        np.fill_diagonal(scaled, np.maximum(np.diag(scaled), 0.0))
        return scaled

    if spectral_factor is None:
        q_mat, eigvecs, alpha = _woodbury_spectral_factor(
            w_all[:, sampled_mask],
            counts_k[sampled_mask],
        )
    else:
        q_mat, eigvecs, alpha = spectral_factor
    w_t_q = w_all.T @ q_mat
    z_mat = (w_t_q[1:] - w_t_q[0:1]) @ eigvecs
    coeff = eigvecs @ (alpha[:, None] * z_mat.T)

    m_free = k_states - 1
    s_1 = np.zeros((m_free, m_free), dtype=np.float64)
    s_g = np.zeros((m_free, m_free), dtype=np.float64)
    win_offset = 0
    for k_idx, n_val in enumerate(counts_k.tolist()):
        if n_val > 0:
            sl = slice(win_offset, win_offset + n_val)
            psi_k = w_all[sl, 1:] - w_all[sl, 0:1]
            psi_k += q_mat[sl] @ coeff
            psi_k -= np.mean(psi_k, axis=0, keepdims=True)
            gram = psi_k.T @ psi_k
            s_1 += gram
            s_g += float(g_k[k_idx]) * gram
            win_offset += n_val

    cov_free = _whiten_scale_covariance_g_k(
        cov_iid[1:, 1:],
        s_1,
        s_g,
        max_g=float(np.max(sampled_g)),
    )
    cov_out = np.zeros_like(cov_iid)
    cov_out[1:, 1:] = cov_free
    np.fill_diagonal(cov_out, np.maximum(np.diag(cov_out), 0.0))
    return cov_out


def _geyer_ips_1d(series: np.ndarray) -> float:
    """Compute Geyer's initial positive sequence statistical inefficiency."""

    # Biased positive-semidefinite autocorrelation (Geyer 1992 Theorem 3.1).
    rho = autocorrelation(series)
    if rho is None:
        return 1.0
    sum_gamma = 0.0
    for m in range(rho.shape[0] // 2):
        gamma_m = float(rho[2 * m] + rho[2 * m + 1])
        if gamma_m <= 0.0:
            break
        sum_gamma += gamma_m
    return max(1.0, 2.0 * sum_gamma - 1.0)


def _solve_mbar_sampled(
    u_s: np.ndarray,
    n_s: np.ndarray,
    *,
    tol: float,
    max_sc_iter: int,
    max_lbfgs_iter: int,
    max_newton_iter: int,
    col_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, float, bool, int]:
    """Solve the MBAR dual objective on sampled states with gauge ``f_0 = 0``."""

    k_s = int(u_s.shape[0])
    if k_s == 1:
        return np.zeros(1, dtype=np.float64), 0.0, True, 0

    if col_ref is None:
        col_ref = np.min(u_s, axis=0)
    log_n_s = np.log(n_s.astype(np.float64))
    work = np.empty((k_s, int(u_s.shape[1])), dtype=np.float64)
    total_iters = 0
    f_free = np.zeros(k_s - 1, dtype=np.float64)
    obj, grad = _mbar_objective_and_gradient(f_free, u_s, n_s, col_ref=col_ref, work=work)
    max_grad = float(np.max(np.abs(grad)))

    # Stage 1: damped self-consistent warm start reusing work in place.
    for _ in range(max(0, int(max_sc_iter))):
        if max_grad < tol:
            break
        total_iters += 1
        f_full = np.empty(k_s, dtype=np.float64)
        f_full[0] = 0.0
        f_full[1:] = f_free
        np.subtract(col_ref[None, :], u_s, out=work)
        work += (log_n_s + f_full)[:, None]
        col_max = np.max(work, axis=0)
        work -= col_max[None, :]
        np.exp(work, out=work)
        log_denom_shifted = col_max + np.log(np.sum(work, axis=0))
        np.subtract(col_ref[None, :], u_s, out=work)
        work -= log_denom_shifted[None, :]
        row_max = np.max(work, axis=1)
        work -= row_max[:, None]
        np.exp(work, out=work)
        f_sc = -(row_max + np.log(np.sum(work, axis=1)))
        f_sc -= f_sc[0]
        sc_free = f_sc[1:]
        cand_obj, cand_grad = _mbar_objective_and_gradient(
            sc_free, u_s, n_s, col_ref=col_ref, work=work
        )
        if np.isfinite(cand_obj) and cand_obj <= obj:
            f_free, obj, grad = sc_free, cand_obj, cand_grad
        else:
            half_free = 0.5 * (f_free + sc_free)
            half_obj, half_grad = _mbar_objective_and_gradient(
                half_free, u_s, n_s, col_ref=col_ref, work=work
            )
            if np.isfinite(half_obj) and half_obj <= obj:
                f_free, obj, grad = half_free, half_obj, half_grad
            else:
                break
        max_grad = float(np.max(np.abs(grad)))

    # Stage 2: L-BFGS-B on the convex dual objective.
    if max_grad >= tol and max_lbfgs_iter > 0:

        def _obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            return _mbar_objective_and_gradient(x, u_s, n_s, col_ref=col_ref, work=work)

        opt = minimize(
            _obj_and_grad,
            f_free,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": int(max_lbfgs_iter),
                "ftol": 0.0,
                "gtol": min(float(tol), 1e-10),
            },
        )
        total_iters += int(opt.nit)
        cand_obj, cand_grad = _mbar_objective_and_gradient(
            opt.x, u_s, n_s, col_ref=col_ref, work=work
        )
        if np.isfinite(cand_obj) and (
            cand_obj <= obj or float(np.max(np.abs(cand_grad))) < max_grad
        ):
            f_free, obj, grad = np.asarray(opt.x, dtype=np.float64), cand_obj, cand_grad
            max_grad = float(np.max(np.abs(grad)))

    # Stage 3: Newton-Raphson polish on the (K-1) x (K-1) SPD Hessian block.
    for _ in range(max(0, int(max_newton_iter))):
        if max_grad < tol:
            break
        total_iters += 1
        obj, grad, hess = _mbar_objective_grad_hessian(f_free, u_s, n_s, col_ref=col_ref, work=work)
        direction = -_newton_solve(hess, grad)
        directional_deriv = float(np.dot(grad, direction))
        if not np.isfinite(directional_deriv) or directional_deriv >= 0.0:
            direction = -grad
            directional_deriv = float(np.dot(grad, direction))

        step = 1.0
        accepted = False
        while step >= 1e-10:
            cand_free = f_free + step * direction
            cand_obj, cand_grad = _mbar_objective_and_gradient(
                cand_free, u_s, n_s, col_ref=col_ref, work=work
            )
            cand_max_grad = float(np.max(np.abs(cand_grad)))
            if np.isfinite(cand_obj) and (
                cand_obj <= obj + 1e-4 * step * directional_deriv or cand_max_grad < 0.9 * max_grad
            ):
                f_free = cand_free
                obj = cand_obj
                grad = cand_grad
                max_grad = cand_max_grad
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    f_s = np.empty(k_s, dtype=np.float64)
    f_s[0] = 0.0
    f_s[1:] = f_free
    return f_s, max_grad, bool(max_grad < tol), total_iters


def _bin_statistics_from_flat_idx(
    flat_idx: np.ndarray,
    *,
    n_bins: int,
    counts_flat: np.ndarray,
    log_w: np.ndarray,
    kbt: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
]:
    """Compute per-bin log partition functions, shifted free energies, and neff."""

    occupied = np.flatnonzero(counts_flat > 0)
    if occupied.size == 0:
        msg = "no samples fell inside the specified histogram range"
        raise ValueError(msg)

    in_bounds = flat_idx >= 0
    valid_samples = np.flatnonzero(in_bounds)
    order = np.argsort(flat_idx[valid_samples], kind="mergesort")
    sorted_samples = valid_samples[order]
    sorted_bins = flat_idx[sorted_samples]
    split_points = np.searchsorted(sorted_bins, occupied)
    split_ends = np.searchsorted(sorted_bins, occupied, side="right")

    free_energy_flat = np.full(n_bins, np.nan, dtype=np.float64)
    neff_flat = np.zeros(n_bins, dtype=np.float64)
    bin_log_z = np.full(n_bins, -np.inf, dtype=np.float64)
    for b_idx, start, end in zip(
        occupied.tolist(), split_points.tolist(), split_ends.tolist(), strict=True
    ):
        s_idx = sorted_samples[start:end]
        lw_bin = log_w[s_idx]
        lz = float(logsumexp(lw_bin))
        bin_log_z[b_idx] = lz
        free_energy_flat[b_idx] = -lz
        w_norm = np.exp(lw_bin - lz)
        neff_flat[b_idx] = 1.0 / float(np.sum(w_norm * w_norm))

    ref_flat = int(occupied[int(np.argmin(free_energy_flat[occupied]))])
    free_energy_flat[occupied] = (free_energy_flat[occupied] - free_energy_flat[ref_flat]) * kbt
    return (
        occupied,
        sorted_samples,
        split_points,
        split_ends,
        free_energy_flat,
        neff_flat,
        bin_log_z,
        ref_flat,
    )


def _pmf_profile_from_bins(
    flat_idx: np.ndarray,
    *,
    n_bins: int,
    counts_flat: np.ndarray,
    log_w: np.ndarray,
    free_energies: np.ndarray,
    u: np.ndarray,
    counts_k: np.ndarray,
    kbt: float,
    g_k: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute binned free energies, Woodbury uncertainties, and Kish neff."""

    (
        occupied,
        sorted_samples,
        split_points,
        split_ends,
        free_energy_flat,
        neff_flat,
        bin_log_z,
        ref_flat,
    ) = _bin_statistics_from_flat_idx(
        flat_idx,
        n_bins=n_bins,
        counts_flat=counts_flat,
        log_w=log_w,
        kbt=kbt,
    )

    q_mat, eigvecs, alpha = _woodbury_identified_spectral_factor(free_energies, u, counts_k)

    ref_pos = int(np.searchsorted(occupied, ref_flat))
    ref_samples = sorted_samples[split_points[ref_pos] : split_ends[ref_pos]]
    w_ref = np.exp(log_w[ref_samples] - bin_log_z[ref_flat])
    sum_w2_ref = float(np.sum(w_ref * w_ref))
    z_ref = (w_ref @ q_mat[ref_samples]) @ eigvecs

    var_flat = np.full(n_bins, np.nan, dtype=np.float64)
    for b_idx, start, end in zip(
        occupied.tolist(), split_points.tolist(), split_ends.tolist(), strict=True
    ):
        if b_idx == ref_flat:
            var_flat[b_idx] = 0.0
            continue
        s_idx = sorted_samples[start:end]
        w_bin = np.exp(log_w[s_idx] - bin_log_z[b_idx])
        sum_w2_bin = float(np.sum(w_bin * w_bin))
        z_bin = (w_bin @ q_mat[s_idx]) @ eigvecs
        z_diff = z_bin - z_ref
        var_woodbury = max(
            sum_w2_bin + sum_w2_ref + float(np.sum(alpha * z_diff * z_diff)),
            0.0,
        )
        var_flat[b_idx] = _scale_pmf_variance_g_k(
            var_woodbury,
            z_diff,
            q_mat=q_mat,
            eigvecs=eigvecs,
            alpha=alpha,
            counts_k=counts_k,
            g_k=g_k,
            s_idx=s_idx,
            w_bin=w_bin,
            ref_samples=ref_samples,
            w_ref=w_ref,
        )

    uncertainty_flat = np.where(
        np.isfinite(var_flat), kbt * np.sqrt(np.maximum(var_flat, 0.0)), np.nan
    )
    uncertainty_flat[ref_flat] = 0.0
    return free_energy_flat, uncertainty_flat, neff_flat, ref_flat


def _pmf_profile_with_covariance_from_bins(
    flat_idx: np.ndarray,
    *,
    n_bins: int,
    counts_flat: np.ndarray,
    log_w: np.ndarray,
    free_energies: np.ndarray,
    u: np.ndarray,
    counts_k: np.ndarray,
    kbt: float,
    g_k: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Compute binned free energies, full correlated Woodbury covariance, and neff."""

    (
        occupied,
        sorted_samples,
        split_points,
        split_ends,
        free_energy_flat,
        neff_flat,
        bin_log_z,
        ref_flat,
    ) = _bin_statistics_from_flat_idx(
        flat_idx,
        n_bins=n_bins,
        counts_flat=counts_flat,
        log_w=log_w,
        kbt=kbt,
    )

    q_mat, eigvecs, alpha = _woodbury_identified_spectral_factor(free_energies, u, counts_k)

    m_occ = int(occupied.size)
    ref_pos = int(np.searchsorted(occupied, ref_flat))
    sum_w2 = np.empty(m_occ, dtype=np.float64)
    z_bin = np.empty((m_occ, q_mat.shape[1]), dtype=np.float64)
    bin_samples: list[np.ndarray] = []
    bin_weights: list[np.ndarray] = []
    for occ_pos, (b_idx, start, end) in enumerate(
        zip(occupied.tolist(), split_points.tolist(), split_ends.tolist(), strict=True)
    ):
        s_idx = sorted_samples[start:end]
        w_bin = np.exp(log_w[s_idx] - bin_log_z[b_idx])
        bin_samples.append(s_idx)
        bin_weights.append(w_bin)
        sum_w2[occ_pos] = float(np.sum(w_bin * w_bin))
        z_bin[occ_pos] = (w_bin @ q_mat[s_idx]) @ eigvecs

    z_diff = z_bin - z_bin[ref_pos : ref_pos + 1]
    cov_iid = np.diag(sum_w2) + sum_w2[ref_pos] + (z_diff * alpha[None, :]) @ z_diff.T
    cov_iid = 0.5 * (cov_iid + cov_iid.T)
    cov_iid[ref_pos, :] = 0.0
    cov_iid[:, ref_pos] = 0.0
    np.fill_diagonal(cov_iid, np.maximum(np.diag(cov_iid), 0.0))

    cov_occ_reduced = _scale_pmf_covariance_g_k(
        cov_iid,
        z_diff,
        ref_pos=ref_pos,
        q_mat=q_mat,
        eigvecs=eigvecs,
        alpha=alpha,
        counts_k=counts_k,
        g_k=g_k,
        bin_samples=bin_samples,
        bin_weights=bin_weights,
    )
    cov_occ_phys = (kbt * kbt) * cov_occ_reduced
    cov_occ_phys = 0.5 * (cov_occ_phys + cov_occ_phys.T)
    cov_occ_phys[ref_pos, :] = 0.0
    cov_occ_phys[:, ref_pos] = 0.0
    np.fill_diagonal(cov_occ_phys, np.maximum(np.diag(cov_occ_phys), 0.0))

    cov_full = np.full((n_bins, n_bins), np.nan, dtype=np.float64)
    cov_full[np.ix_(occupied, occupied)] = cov_occ_phys

    uncertainty_flat = np.full(n_bins, np.nan, dtype=np.float64)
    uncertainty_flat[occupied] = np.sqrt(np.maximum(np.diag(cov_occ_phys), 0.0))
    uncertainty_flat[ref_flat] = 0.0
    return free_energy_flat, uncertainty_flat, neff_flat, ref_flat, cov_full


def _selected_variance(
    source: object, selected: np.ndarray, gradient: np.ndarray, n_bins: int
) -> float:
    """Return ``g^T C g`` over the selected bins, reading only their rows and columns."""

    if isinstance(source, np.ndarray):
        matrix, _ = _inspect_real_array(source, name="covariance")
        shape = matrix.shape
        picked = selected
    else:
        # Other inputs convert row by row. Rows of other bins are never read.
        shape = (len(source),) if hasattr(source, "__len__") else ()
        picked = np.arange(selected.size)
        if shape == (n_bins,):
            matrix = np.empty((selected.size, selected.size), dtype=np.float64)
            for row, index in enumerate(selected.tolist()):
                values = _as_real_float64_array(source[index], name="covariance")
                shape = (n_bins, *values.shape)
                if shape != (n_bins, n_bins):
                    break
                matrix[row] = values[selected]
    if shape != (n_bins, n_bins):
        msg = f"covariance must have shape ({n_bins}, {n_bins}), got {shape}"
        raise ValueError(msg)

    count = picked.size
    step = max(1, _COVARIANCE_BLOCK_ENTRIES // count)
    variance = 0.0
    largest = 1.0
    for start in range(0, count, step):
        rows = picked[start : start + step]
        block = np.asarray(matrix[np.ix_(rows, picked)], dtype=np.float64)
        mirror = np.asarray(matrix[np.ix_(picked, rows)], dtype=np.float64).T
        if not np.all(np.isfinite(block)):
            msg = "covariance must be finite on selected bins"
            raise ValueError(msg)
        if not np.allclose(block, mirror, rtol=1e-6, atol=1e-10):
            msg = "covariance must be symmetric on selected bins"
            raise ValueError(msg)
        offsets = np.arange(rows.size)
        if np.any(block[offsets, start + offsets] < -1e-12):
            msg = "covariance diagonal must be non-negative on selected bins"
            raise ValueError(msg)
        block = 0.5 * (block + mirror)
        largest = max(largest, float(np.max(np.abs(block))))
        variance += float(gradient[start : start + step] @ (block @ gradient))
    if variance < -1e-10 * largest:
        msg = "covariance must be positive semidefinite on selected bins"
        raise ValueError(msg)
    return variance
