"""Pure NumPy/SciPy FP64 MBAR solver, 2D periodic PMF, and autocorrelation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp

_EIG_TOL = 1e-12


@dataclass(frozen=True)
class MBARResult:
    """Result of solving the MBAR estimating equations in FP64."""

    free_energies: np.ndarray
    covariance: np.ndarray
    log_weights: np.ndarray
    overlap_matrix: np.ndarray
    overlap_eigenvalues: np.ndarray
    max_gradient: float
    converged: bool
    n_iterations: int


@dataclass(frozen=True)
class PMF2DResult:
    """Two-dimensional periodic potential of mean force from MBAR."""

    phi_edges: np.ndarray
    psi_edges: np.ndarray
    phi_centers: np.ndarray
    psi_centers: np.ndarray
    free_energy: np.ndarray
    uncertainty: np.ndarray
    counts: np.ndarray
    neff: np.ndarray
    ref_bin: tuple[int, int]
    kbt: float
    window_histograms: np.ndarray | None


def _validate_mbar_inputs(u_kn: object, n_k: object) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(u_kn, dtype=np.float64)
    if u.ndim != 2:
        msg = f"u_kn must be 2D with shape (K, N), got {u.shape}"
        raise ValueError(msg)
    k_states, n_total = u.shape
    if k_states < 1 or n_total < 1:
        msg = f"u_kn must have K >= 1 and N >= 1, got shape {u.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(u)):
        msg = "u_kn values must be finite"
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
    return u, counts


def _mbar_objective_grad_hessian(
    f_free: np.ndarray,
    u_kn: np.ndarray,
    n_k: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return the MBAR dual objective, gradient, and Hessian on free states.

    Assumes all states in ``n_k`` have positive sample counts and fixes the
    gauge ``f[0] = 0.0``.
    """

    k_states, n_total = u_kn.shape
    f_full = np.empty(k_states, dtype=np.float64)
    f_full[0] = 0.0
    f_full[1:] = f_free

    counts_f = n_k.astype(np.float64)
    log_n = np.log(counts_f)
    inv_n = 1.0 / float(n_total)

    log_terms = log_n[:, None] + f_full[:, None] - u_kn
    log_denom = logsumexp(log_terms, axis=0)
    objective = float(np.sum(log_denom) * inv_n - np.dot(counts_f, f_full) * inv_n)

    # q_{k, n} = N_k * W_{n, k}, row sums over k equal 1.
    q_kn = np.exp(log_terms - log_denom[None, :])
    grad_full = np.sum(q_kn, axis=1) * inv_n - counts_f * inv_n
    hess_full = (np.diag(np.sum(q_kn, axis=1)) - q_kn @ q_kn.T) * inv_n
    return objective, grad_full[1:], hess_full[1:, 1:]


def _woodbury_spectral_factor(
    w_s: np.ndarray,
    n_s: np.ndarray,
    *,
    eig_tol: float = _EIG_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(Q, V, alpha)`` for the symmetric Woodbury covariance form."""

    sqrt_n = np.sqrt(n_s.astype(np.float64))
    q_mat = w_s * sqrt_n[None, :]
    s_mat = q_mat.T @ q_mat
    s_mat = 0.5 * (s_mat + s_mat.T)
    eigvals, eigvecs = np.linalg.eigh(s_mat)
    null_tol = max(float(eig_tol), float(n_s.shape[0]) * 1e-10)
    alpha = np.zeros_like(eigvals)
    near_one = (1.0 - eigvals) <= null_tol
    positive = (eigvals > eig_tol) & (~near_one)
    alpha[near_one] = -1.0 / np.maximum(eigvals[near_one], eig_tol)
    alpha[positive] = 1.0 / (1.0 - eigvals[positive])
    return q_mat, eigvecs, alpha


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
    z_mat = (w_all.T @ q_mat) @ eigvecs
    theta = w_all.T @ w_all + (z_mat * alpha[None, :]) @ z_mat.T
    return 0.5 * (theta + theta.T)


def _weights_from_free_energies(
    f_all: np.ndarray,
    u_kn: np.ndarray,
    n_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(log_denom, W_nk)`` for all states (sampled and unsampled)."""

    sampled = n_k > 0
    log_n_s = np.log(n_k[sampled].astype(np.float64))
    log_denom = logsumexp(
        log_n_s[:, None] + f_all[sampled, None] - u_kn[sampled],
        axis=0,
    )
    w_nk = np.exp(f_all[None, :] - u_kn.T - log_denom[:, None])
    return log_denom, w_nk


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


def solve_mbar(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    tol: float = 1e-12,
    max_sc_iter: int = 100,
    max_lbfgs_iter: int = 500,
    max_newton_iter: int = 50,
) -> MBARResult:
    """Solve the MBAR equations by damped self-consistency, L-BFGS-B, and Newton.

    Minimizes the convex MBAR dual objective in FP64 with gauge ``f_0 = 0``.

    Args:
        u_kn: Reduced potential energies ``u_k(x_n)``, shape ``(K, N)``.
        n_k: Non-negative integer sample counts per state, shape ``(K,)``,
            summing to ``N``.
        tol: Infinity-norm gradient tolerance for convergence. Defaults to
            ``1e-12``.
        max_sc_iter: Maximum damped self-consistent warm-start iterations.
            Defaults to ``100``.
        max_lbfgs_iter: Maximum L-BFGS-B iterations. Defaults to ``500``.
        max_newton_iter: Maximum Newton-Raphson polish iterations. Defaults to
            ``50``.

    Returns:
        ``MBARResult`` containing free energies, gauge-projected asymptotic
        covariance, normalized unbiased log weights, overlap matrix, descending
        overlap eigenvalues, and convergence diagnostics.

    Raises:
        ValueError: If inputs have invalid shapes, types, or non-finite values.
    """

    u, counts = _validate_mbar_inputs(u_kn, n_k)
    k_states, _ = u.shape
    sampled_mask = counts > 0
    sampled_idx = np.flatnonzero(sampled_mask)
    k_s = sampled_idx.shape[0]
    u_s = u[sampled_mask]
    n_s = counts[sampled_mask]
    log_n_s = np.log(n_s.astype(np.float64))

    total_iters = 0
    max_grad = 0.0
    converged = True

    if k_s == 1:
        f_s = np.zeros(1, dtype=np.float64)
    else:
        f_free = np.zeros(k_s - 1, dtype=np.float64)
        obj, grad, _ = _mbar_objective_grad_hessian(f_free, u_s, n_s)
        max_grad = float(np.max(np.abs(grad)))

        # Stage 1: damped self-consistent warm start.
        for _ in range(max(0, int(max_sc_iter))):
            if max_grad < tol:
                break
            total_iters += 1
            f_full = np.empty(k_s, dtype=np.float64)
            f_full[0] = 0.0
            f_full[1:] = f_free
            log_denom = logsumexp(log_n_s[:, None] + f_full[:, None] - u_s, axis=0)
            f_sc = -logsumexp(-u_s - log_denom[None, :], axis=1)
            f_sc -= f_sc[0]
            sc_free = f_sc[1:]
            cand_obj, cand_grad, _ = _mbar_objective_grad_hessian(sc_free, u_s, n_s)
            if np.isfinite(cand_obj) and cand_obj <= obj:
                f_free, obj, grad = sc_free, cand_obj, cand_grad
            else:
                half_free = 0.5 * (f_free + sc_free)
                half_obj, half_grad, _ = _mbar_objective_grad_hessian(half_free, u_s, n_s)
                if np.isfinite(half_obj) and half_obj <= obj:
                    f_free, obj, grad = half_free, half_obj, half_grad
                else:
                    break
            max_grad = float(np.max(np.abs(grad)))

        # Stage 2: L-BFGS-B on the convex dual objective.
        if max_grad >= tol and max_lbfgs_iter > 0:
            def _obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
                value, g, _ = _mbar_objective_grad_hessian(x, u_s, n_s)
                return value, g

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
            cand_obj, cand_grad, _ = _mbar_objective_grad_hessian(opt.x, u_s, n_s)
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
            obj, grad, hess = _mbar_objective_grad_hessian(f_free, u_s, n_s)
            direction = -_newton_solve(hess, grad)
            directional_deriv = float(np.dot(grad, direction))
            if not np.isfinite(directional_deriv) or directional_deriv >= 0.0:
                direction = -grad
                directional_deriv = float(np.dot(grad, direction))

            step = 1.0
            accepted = False
            while step >= 1e-10:
                cand_free = f_free + step * direction
                cand_obj, cand_grad, _ = _mbar_objective_grad_hessian(cand_free, u_s, n_s)
                cand_max_grad = float(np.max(np.abs(cand_grad)))
                if np.isfinite(cand_obj) and (
                    cand_obj <= obj + 1e-4 * step * directional_deriv
                    or cand_max_grad < 0.9 * max_grad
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
        converged = bool(max_grad < tol)

    # Compute unsampled state free energies directly from the converged denominator.
    log_denom = logsumexp(log_n_s[:, None] + f_s[:, None] - u_s, axis=0)
    f_all = np.empty(k_states, dtype=np.float64)
    f_all[sampled_mask] = f_s
    if not np.all(sampled_mask):
        f_all[~sampled_mask] = -logsumexp(-u[~sampled_mask] - log_denom[None, :], axis=1)
    f_all -= f_all[0]

    log_denom, w_all = _weights_from_free_energies(f_all, u, counts)
    log_weights = -log_denom - logsumexp(-log_denom)

    # Row-stochastic overlap matrix O_ij = sum_n W_{n,i} W_{n,j} N_j (rows sum to 1).
    w_t_w = w_all.T @ w_all
    overlap_matrix = w_t_w * counts.astype(np.float64)[None, :]
    sqrt_counts = np.sqrt(counts.astype(np.float64))
    sym_overlap = (sqrt_counts[:, None] * w_t_w) * sqrt_counts[None, :]
    sym_overlap = 0.5 * (sym_overlap + sym_overlap.T)
    overlap_eigenvalues = np.clip(np.linalg.eigvalsh(sym_overlap)[::-1], 0.0, 1.0)

    # Shirts & Chodera (2008) Eq. (8) symmetric Woodbury covariance, projected to f_0 = 0.
    theta = _woodbury_mbar_covariance(w_all, w_all[:, sampled_mask], n_s)
    jacobian = np.eye(k_states, dtype=np.float64)
    jacobian[:, 0] -= 1.0
    covariance = jacobian @ theta @ jacobian.T
    covariance = 0.5 * (covariance + covariance.T)
    covariance[0, :] = 0.0
    covariance[:, 0] = 0.0
    np.fill_diagonal(covariance, np.maximum(np.diag(covariance), 0.0))

    return MBARResult(
        free_energies=f_all,
        covariance=covariance,
        log_weights=log_weights,
        overlap_matrix=overlap_matrix,
        overlap_eigenvalues=overlap_eigenvalues,
        max_gradient=max_grad,
        converged=converged,
        n_iterations=total_iters,
    )


def _normalize_bins_2d(bins: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(bins, int | np.integer):
        b = int(bins)
        if b < 1:
            msg = "bins must be at least 1"
            raise ValueError(msg)
        return b, b
    if len(bins) != 2:
        msg = "bins must be an int or a 2-tuple of ints"
        raise ValueError(msg)
    b0, b1 = int(bins[0]), int(bins[1])
    if b0 < 1 or b1 < 1:
        msg = "bins entries must be at least 1"
        raise ValueError(msg)
    return b0, b1


def _bin_axis(
    values: np.ndarray, lo: float, hi: float, n_bins: int
) -> tuple[np.ndarray, np.ndarray]:
    width = hi - lo
    if width <= 0.0 or not np.isfinite(width):
        msg = f"range ({lo}, {hi}) must be finite with lo < hi"
        raise ValueError(msg)
    edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
    is_periodic_2pi = abs(width - 2.0 * np.pi) <= 1e-6
    if is_periodic_2pi:
        # Preserve values already in [lo, hi) so nextafter(hi, lo) clamps to bin n_bins - 1
        # even when (values - lo) rounds to width in IEEE 754 arithmetic.
        in_primary = (values >= lo) & (values < hi)
        wrapped = np.where(in_primary, values - lo, (values - lo) % width)
        idx = np.clip(np.floor(wrapped * (n_bins / width)).astype(np.int64), 0, n_bins - 1)
    else:
        idx = np.floor((values - lo) / (width / n_bins)).astype(np.int64)
        idx = np.where((values >= lo) & (values <= hi), np.minimum(idx, n_bins - 1), -1)
    return edges, idx


def _normalize_statistical_inefficiencies(
    statistical_inefficiencies: float | np.ndarray | None,
    k_states: int,
) -> np.ndarray | None:
    if statistical_inefficiencies is None:
        return None
    arr = np.asarray(statistical_inefficiencies, dtype=np.float64)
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


def pmf_2d_from_mbar(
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
    kbt: float,
    statistical_inefficiencies: float | np.ndarray | None = None,
) -> PMF2DResult:
    """Estimate a 2D periodic PMF and Woodbury uncertainties from MBAR weights.

    Empty bins are strictly ``NaN`` in ``free_energy`` and ``uncertainty``.
    The reference bin is chosen at ``argmin(free_energy)`` so ``F[ref] = 0``
    and ``uncertainty[ref] = 0``.

    Samples along the leading axis of ``cv_samples`` and the trailing axis of
    ``u_kn`` must be grouped contiguously by state ``0..K-1`` matching ``n_k``.

    Args:
        cv_samples: Two-dimensional torsion samples in radians, shape ``(N, 2)``,
            ordered contiguously by state matching ``n_k``.
        mbar: Converged ``MBARResult`` matching ``u_kn`` and ``n_k``.
        u_kn: Reduced potential energies, shape ``(K, N)``, with columns ordered
            contiguously by state matching ``n_k``.
        n_k: Non-negative integer sample counts per state, shape ``(K,)``.
        bins: Histogram bin count (int or ``(M_phi, M_psi)``). Defaults to ``36``.
        ranges: Axis bounds ``((phi_lo, phi_hi), (psi_lo, psi_hi))``.
            Defaults to ``((-pi, pi), (-pi, pi))``.
        kbt: Thermal energy ``k_B * T`` used to convert reduced free energies
            into physical energy units. Must be positive and finite.
        statistical_inefficiencies: Optional scalar or per-window array ``g_k``
            (values ``>= 1.0``) scaling asymptotic variance for correlated
            samples. Defaults to ``None`` (i.i.d. samples, ``g_k = 1``).

    Returns:
        ``PMF2DResult`` containing bin geometry, free energy surface, Woodbury
        1-sigma uncertainties, sample counts, Kish effective sample sizes, and
        per-window histograms.

    Raises:
        ValueError: If inputs have invalid shapes, ranges, or non-finite values.
    """

    u, counts_k = _validate_mbar_inputs(u_kn, n_k)
    k_states, n_total = u.shape
    samples = np.asarray(cv_samples, dtype=np.float64)
    if samples.shape != (n_total, 2):
        msg = f"cv_samples must have shape ({n_total}, 2), got {samples.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(samples)):
        msg = "cv_samples must be finite"
        raise ValueError(msg)
    kbt_val = float(kbt)
    if not np.isfinite(kbt_val) or kbt_val <= 0.0:
        msg = "kbt must be finite and positive"
        raise ValueError(msg)
    n_phi, n_psi = _normalize_bins_2d(bins)
    g_k = _normalize_statistical_inefficiencies(statistical_inefficiencies, k_states)

    phi_edges, phi_idx = _bin_axis(samples[:, 0], float(ranges[0][0]), float(ranges[0][1]), n_phi)
    psi_edges, psi_idx = _bin_axis(samples[:, 1], float(ranges[1][0]), float(ranges[1][1]), n_psi)
    phi_centers = 0.5 * (phi_edges[:-1] + phi_edges[1:])
    psi_centers = 0.5 * (psi_edges[:-1] + psi_edges[1:])

    in_bounds = (phi_idx >= 0) & (psi_idx >= 0)
    flat_idx = np.where(in_bounds, phi_idx * n_psi + psi_idx, -1)
    n_bins = n_phi * n_psi

    counts = np.zeros((n_phi, n_psi), dtype=np.int64)
    np.add.at(counts, (phi_idx[in_bounds], psi_idx[in_bounds]), 1)

    window_histograms = np.zeros((k_states, n_phi, n_psi), dtype=np.int64)
    offset = 0
    for k_idx, n_val in enumerate(counts_k.tolist()):
        if n_val > 0:
            sl = slice(offset, offset + n_val)
            valid_sl = in_bounds[sl]
            np.add.at(
                window_histograms[k_idx],
                (phi_idx[sl][valid_sl], psi_idx[sl][valid_sl]),
                1,
            )
            offset += n_val

    log_w = np.asarray(mbar.log_weights, dtype=np.float64)
    if log_w.shape != (n_total,):
        msg = f"mbar.log_weights must have shape ({n_total},), got {log_w.shape}"
        raise ValueError(msg)
    free_energies = np.asarray(mbar.free_energies, dtype=np.float64)
    if free_energies.shape != (k_states,):
        msg = f"mbar.free_energies must have shape ({k_states},), got {free_energies.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(free_energies)):
        msg = "mbar.free_energies must be finite"
        raise ValueError(msg)

    free_energy_flat = np.full(n_bins, np.nan, dtype=np.float64)
    neff_flat = np.zeros(n_bins, dtype=np.float64)
    occupied = np.flatnonzero(counts.ravel() > 0)
    if occupied.size == 0:
        msg = "no samples fell inside the specified histogram ranges"
        raise ValueError(msg)

    # Sort sample indices by bin for fast O(N) grouped reductions.
    valid_samples = np.flatnonzero(in_bounds)
    order = np.argsort(flat_idx[valid_samples], kind="mergesort")
    sorted_samples = valid_samples[order]
    sorted_bins = flat_idx[sorted_samples]
    split_points = np.searchsorted(sorted_bins, occupied)
    split_ends = np.searchsorted(sorted_bins, occupied, side="right")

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
    ref_bin = (ref_flat // n_psi, ref_flat % n_psi)
    free_energy_flat[occupied] = (free_energy_flat[occupied] - free_energy_flat[ref_flat]) * kbt_val

    # Woodbury asymptotic variance for F_m - F_ref (no N x N or M x M matrices).
    sampled_mask = counts_k > 0
    n_s = counts_k[sampled_mask]
    _, w_all = _weights_from_free_energies(free_energies, u, counts_k)
    q_mat, eigvecs, alpha = _woodbury_spectral_factor(w_all[:, sampled_mask], n_s)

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
        var_woodbury = sum_w2_bin + sum_w2_ref + float(np.sum(alpha * z_diff * z_diff))
        var_woodbury = max(var_woodbury, 0.0)

        if g_k is not None:
            if np.allclose(g_k, g_k[0]):
                var_eff = float(g_k[0]) * var_woodbury
            else:
                # Stratified sandwich scaling for heterogeneous per-window g_k.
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
                    var_eff = var_woodbury * (var_g / var_1)
                else:
                    var_eff = var_woodbury * float(np.max(g_k[counts_k > 0]))
        else:
            var_eff = var_woodbury
        var_flat[b_idx] = max(var_eff, 0.0)

    uncertainty_flat = np.where(
        np.isfinite(var_flat), kbt_val * np.sqrt(np.maximum(var_flat, 0.0)), np.nan
    )
    uncertainty_flat[ref_flat] = 0.0

    return PMF2DResult(
        phi_edges=phi_edges,
        psi_edges=psi_edges,
        phi_centers=phi_centers,
        psi_centers=psi_centers,
        free_energy=free_energy_flat.reshape(n_phi, n_psi),
        uncertainty=uncertainty_flat.reshape(n_phi, n_psi),
        counts=counts,
        neff=neff_flat.reshape(n_phi, n_psi),
        ref_bin=ref_bin,
        kbt=kbt_val,
        window_histograms=window_histograms,
    )


def _geyer_ips_1d(series: np.ndarray) -> float:
    """Compute Geyer's initial positive sequence statistical inefficiency."""

    x = np.asarray(series, dtype=np.float64)
    n = x.shape[0]
    if n < 4:
        return 1.0
    if float(np.ptp(x)) == 0.0:
        return 1.0
    centered = x - float(np.mean(x))
    variance = float(np.dot(centered, centered)) / float(n)
    scale = max(1.0, float(np.mean(x * x)))
    if variance <= 1e-24 * scale or not np.isfinite(variance):
        return 1.0

    fft_size = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(centered, n=fft_size)
    acf = np.fft.irfft(spec * np.conj(spec), n=fft_size)[:n]
    if acf[0] <= 0.0 or not np.isfinite(acf[0]):
        return 1.0

    # Biased positive-semidefinite autocorrelation (Geyer 1992 Theorem 3.1).
    rho = acf / acf[0]

    max_pairs = n // 2
    sum_gamma = 0.0
    for m in range(max_pairs):
        gamma_m = float(rho[2 * m] + rho[2 * m + 1])
        if gamma_m <= 0.0 or not np.isfinite(gamma_m):
            break
        sum_gamma += gamma_m
    return max(1.0, 2.0 * sum_gamma - 1.0)


def circular_statistical_inefficiency(
    angles: np.ndarray,
    bias_energies: np.ndarray | None = None,
) -> float:
    """Estimate statistical inefficiency for periodic angles via Geyer IPS.

    Evaluates autocorrelation on ``(cos(theta), sin(theta))`` for each torsion
    dimension (and optional ``bias_energies``) so wraps across ``+-pi`` never
    create artificial jumps. Returns the maximum across components, clamped to
    at least ``1.0``.

    Args:
        angles: Torsion angle time series in radians, shape ``(N,)`` or
            ``(N, d)``.
        bias_energies: Optional 1D bias-energy time series, shape ``(N,)``.
            Defaults to ``None``.

    Returns:
        Estimated statistical inefficiency ``g >= 1.0``.

    Raises:
        ValueError: If inputs have invalid shapes or non-finite values.
    """

    arr = np.asarray(angles, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim != 2:
        msg = f"angles must have shape (N,) or (N, d), got {arr.shape}"
        raise ValueError(msg)
    n_samples, dim = arr.shape
    if n_samples < 1 or dim < 1:
        msg = f"angles must be non-empty, got shape {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "angles must be finite"
        raise ValueError(msg)

    g_max = 1.0
    for col in range(dim):
        theta = arr[:, col]
        g_max = max(g_max, _geyer_ips_1d(np.cos(theta)))
        g_max = max(g_max, _geyer_ips_1d(np.sin(theta)))

    if bias_energies is not None:
        bias = np.asarray(bias_energies, dtype=np.float64)
        if bias.ndim != 1 or bias.shape != (n_samples,):
            msg = f"bias_energies must have shape ({n_samples},), got {bias.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(bias)):
            msg = "bias_energies must be finite"
            raise ValueError(msg)
        g_max = max(g_max, _geyer_ips_1d(bias))

    return float(g_max)


__all__ = [
    "MBARResult",
    "PMF2DResult",
    "circular_statistical_inefficiency",
    "pmf_2d_from_mbar",
    "solve_mbar",
]
