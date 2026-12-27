"""Pure NumPy/SciPy FP64 MBAR solver, 1D and 2D PMFs, and autocorrelation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import logsumexp

from mlx_atomistic import _admission
from mlx_atomistic._autocorrelation import (
    autocorrelation_bytes,
    conversion_bytes,
    series_length,
)
from mlx_atomistic.enhanced_sampling._mbar_helpers import (
    _EIG_TOL,
    _as_real_float64_array,
    _bin_axis,
    _bin_axis_explicit,
    _bin_parts,
    _binding_workspace_bytes,
    _check_rows_finite,
    _count_woodbury_null_modes,
    _cut_bins,
    _freeze_array,
    _geyer_ips_1d,
    _inspect_mbar_inputs,
    _inspect_real_array,
    _inspect_target_u_n,
    _is_heterogeneous_g_k,
    _log_denom_shifted_from_u,
    _mbar_objective_grad_hessian,
    _mbar_problem_digest,
    _normalize_bins_1d,
    _normalize_bins_2d,
    _normalize_statistical_inefficiencies,
    _pmf_1d_workspace_bytes,
    _pmf_2d_workspace_bytes,
    _pmf_profile_from_bins,
    _pmf_profile_with_covariance_from_bins,
    _scale_mbar_covariance_g_k,
    _selected_variance,
    _solve_mbar_sampled,
    _solve_mbar_workspace_bytes,
    _state_path_workspace_bytes,
    _validate_mbar_inputs,
    _validate_positive_scalar,
    _validate_range_pair,
    _weights_from_free_energies,
    _woodbury_mbar_covariance,
    _woodbury_mbar_covariance_from_factor,
    _woodbury_null_tol,
    _woodbury_spectral_decomposition,
    _woodbury_spectral_factor,
)


@dataclass(frozen=True)
class MBARResult:
    """Result of solving the MBAR estimating equations in FP64.

    Raw outputs remain populated even when iterations fail to converge or when
    the sampled overlap graph has an additional numerically null mode so the
    caller can diagnose disconnected windows. Use ``supports_estimate``,
    ``converged``, ``overlap_connected``, and ``overlap_null_modes`` to
    distinguish iteration failure from unresolved sampled overlap. Passing
    these numerical checks cannot prove physical sampling convergence.

    Normalized ``log_weights`` target zero reduced potential in the supplied
    convention by default, or the explicit per-sample ``target_u_n`` when
    provided to `solve_mbar`.

    Solver-produced results carry a canonical ``problem_digest`` binding the
    result to the exact ``(u_kn, n_k)`` values solved and store read-only
    arrays without modifying the caller's inputs. Manually constructed results
    keep ``problem_digest=None`` (unknown provenance) while downstream
    reporting still checks the supplied overlap spectrum before emitting
    quantitative estimates. Re-solve with ``solve_mbar(u_kn, n_k,
    target_u_n=...)`` whenever shifting potentials or changing the target.
    """

    free_energies: np.ndarray
    covariance: np.ndarray
    log_weights: np.ndarray
    overlap_matrix: np.ndarray
    overlap_eigenvalues: np.ndarray
    max_gradient: float
    converged: bool
    n_iterations: int
    n_sampled_states: int | None = None
    problem_digest: str | None = None

    def __post_init__(self) -> None:
        for attr in (
            "free_energies",
            "covariance",
            "log_weights",
            "overlap_matrix",
            "overlap_eigenvalues",
        ):
            val = getattr(self, attr)
            if isinstance(val, np.ndarray) and val.flags.writeable:
                frozen = val.copy()
                frozen.setflags(write=False)
                object.__setattr__(self, attr, frozen)
        if self.problem_digest is not None:
            if not isinstance(self.problem_digest, str) or len(self.problem_digest) != 64:
                msg = "problem_digest must be a 64-character lowercase hex digest or None"
                raise ValueError(msg)
            try:
                int(self.problem_digest, 16)
            except ValueError as exc:
                msg = "problem_digest must be a 64-character lowercase hex digest or None"
                raise ValueError(msg) from exc
            if self.problem_digest != self.problem_digest.lower():
                msg = "problem_digest must be a 64-character lowercase hex digest or None"
                raise ValueError(msg)

    @property
    def has_problem_binding(self) -> bool:
        """Return whether this result carries a solver-verified ``(u_kn, n_k)`` digest."""

        return self.problem_digest is not None

    def _effective_n_sampled(self) -> int:
        if self.n_sampled_states is not None:
            return int(self.n_sampled_states)
        overlap = np.asarray(self.overlap_matrix, dtype=np.float64)
        if overlap.ndim == 2 and overlap.shape[0] == overlap.shape[1] and overlap.shape[0] >= 1:
            diag_pos = int(np.count_nonzero(np.diag(overlap) > 0.0))
            if diag_pos >= 1:
                return diag_pos
        return max(1, int(np.asarray(self.overlap_eigenvalues).size))

    @property
    def overlap_null_modes(self) -> int:
        """Return the number of sampled-state overlap modes in the Woodbury null cutoff."""

        return _count_woodbury_null_modes(
            self.overlap_eigenvalues,
            n_sampled=self._effective_n_sampled(),
        )

    @property
    def overlap_connected(self) -> bool:
        """Return whether the sampled overlap graph has only the single gauge null mode."""

        return self.overlap_null_modes == 1

    @property
    def supports_estimate(self) -> bool:
        """Return whether the solve converged with a numerically identified overlap graph."""

        return bool(self.converged) and self.overlap_connected


def _require_identified_mbar(
    mbar: MBARResult,
    *,
    n_sampled: int | None = None,
    context: str | None = None,
) -> None:
    """Reject unconverged or numerically unidentified MBAR results before reporting."""

    if not isinstance(mbar, MBARResult):
        msg = "mbar must be an MBARResult instance"
        raise TypeError(msg)
    prefix = "" if context is None else f"{context}: "
    if n_sampled is not None:
        sampled_count = int(n_sampled)
        if mbar.n_sampled_states is not None and int(mbar.n_sampled_states) != sampled_count:
            msg = (
                f"{prefix}mbar.n_sampled_states ({mbar.n_sampled_states}) does not match "
                f"sampled state count ({sampled_count})"
            )
            raise ValueError(msg)
    else:
        sampled_count = mbar._effective_n_sampled()

    null_modes = _count_woodbury_null_modes(
        mbar.overlap_eigenvalues,
        n_sampled=sampled_count,
    )
    converged = bool(mbar.converged)
    connected = null_modes == 1
    if converged and connected:
        return

    reasons: list[str] = []
    if not converged:
        reasons.append(
            f"MBAR solver did not converge (max_gradient={float(mbar.max_gradient):.3e})"
        )
    if not connected:
        eigs = np.sort(_as_real_float64_array(mbar.overlap_eigenvalues, name="overlap_eigenvalues"))
        sampled_eigs = eigs[-sampled_count:]
        null_tol = _woodbury_null_tol(sampled_count)
        if sampled_count >= 2:
            gap = float(1.0 - sampled_eigs[-2])
            reasons.append(
                f"MBAR sampled overlap is disconnected or numerically unresolved "
                f"(1 - lambda_2 = {gap:.3e} <= Woodbury null tolerance {null_tol:.3e} "
                f"for {sampled_count} sampled states, {null_modes} null modes)"
            )
        else:
            reasons.append(
                f"MBAR overlap spectrum has {null_modes} null modes for "
                f"{sampled_count} sampled state"
            )
    detail = " and ".join(reasons)
    raise ValueError(f"{prefix}{detail}, refusing to report an unidentified quantitative estimate")


def _inspect_mbar_reporting_problem(
    mbar: MBARResult,
    u_kn: object,
    n_k: object,
    statistical_inefficiencies: float | np.ndarray | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    int,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
]:
    """Validate MBAR reporting inputs in O(1) without casting ``u_kn`` to float64."""

    if not isinstance(mbar, MBARResult):
        msg = "mbar must be an MBARResult instance"
        raise TypeError(msg)
    raw_u, counts_k, u_cast_bytes = _inspect_mbar_inputs(u_kn, n_k)
    k_states, n_total = int(raw_u.shape[0]), int(raw_u.shape[1])

    raw_lw, _ = _inspect_real_array(mbar.log_weights, name="mbar.log_weights")
    if raw_lw.shape != (n_total,):
        msg = f"mbar.log_weights must have shape ({n_total},), got {raw_lw.shape}"
        raise ValueError(msg)
    raw_fe, _ = _inspect_real_array(mbar.free_energies, name="mbar.free_energies")
    if raw_fe.shape != (k_states,):
        msg = f"mbar.free_energies must have shape ({k_states},), got {raw_fe.shape}"
        raise ValueError(msg)

    g_k = _normalize_statistical_inefficiencies(statistical_inefficiencies, k_states)
    return raw_u, counts_k, u_cast_bytes, g_k, raw_lw, raw_fe


def _finalize_mbar_reporting_problem(
    mbar: MBARResult,
    raw_u: np.ndarray,
    counts_k: np.ndarray,
    raw_lw: np.ndarray,
    raw_fe: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Materialize float64 MBAR arrays after admission and verify solved-problem binding."""

    u = raw_u if raw_u.dtype == np.float64 else np.asarray(raw_u, dtype=np.float64)
    _check_rows_finite(u)

    log_w = raw_lw if raw_lw.dtype == np.float64 else np.asarray(raw_lw, dtype=np.float64)
    if not np.all(np.isfinite(log_w)):
        msg = "mbar.log_weights must be finite"
        raise ValueError(msg)
    free_energies = raw_fe if raw_fe.dtype == np.float64 else np.asarray(raw_fe, dtype=np.float64)
    if not np.all(np.isfinite(free_energies)):
        msg = "mbar.free_energies must be finite"
        raise ValueError(msg)

    if mbar.problem_digest is not None:
        actual_digest = _mbar_problem_digest(u, counts_k)
        if actual_digest != mbar.problem_digest:
            msg = (
                "supplied u_kn and n_k do not match the solved MBARResult. "
                "Re-solve with solve_mbar(u_kn, n_k, target_u_n=...) when using "
                "shifted potentials, reordered samples, or a different target"
            )
            raise ValueError(msg)
    return u, log_w, free_energies


@dataclass(frozen=True)
class PMF1DResult:
    """One-dimensional potential of mean force from MBAR with read-only arrays.

    Args:
        edges: Bin edges along the CV axis, shape ``(M + 1,)``.
        centers: Bin centers along the CV axis, shape ``(M,)``.
        free_energy: PMF values shifted to ``ref_bin``, shape ``(M,)``. Empty
            bins are ``NaN``.
        uncertainty: Asymptotic Woodbury 1-sigma uncertainties, shape ``(M,)``.
            Empty bins are ``NaN`` and ``uncertainty[ref_bin] == 0.0``.
        counts: Raw sample counts per bin, shape ``(M,)``.
        neff: Kish effective sample size per bin, shape ``(M,)``.
        ref_bin: Index of the minimum-free-energy reference bin.
        kbt: Thermal energy ``k_B * T`` in active energy units.
        window_histograms: Optional per-window raw bin counts, shape ``(K, M)``.
            Defaults to ``None``.
        free_energy_covariance: Optional symmetric Woodbury bin-bin covariance
            matrix shifted to ``ref_bin`` in squared physical energy units,
            shape ``(M, M)``. Empty bin rows and columns are ``NaN``,
            ``ref_bin`` row and column entries on occupied bins are ``0.0``,
            and the diagonal matches ``uncertainty ** 2``. Defaults to ``None``.
    """

    edges: np.ndarray
    centers: np.ndarray
    free_energy: np.ndarray
    uncertainty: np.ndarray
    counts: np.ndarray
    neff: np.ndarray
    ref_bin: int
    kbt: float
    window_histograms: np.ndarray | None = None
    free_energy_covariance: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "edges", _freeze_array(self.edges, dtype=np.float64))
        object.__setattr__(self, "centers", _freeze_array(self.centers, dtype=np.float64))
        object.__setattr__(
            self,
            "free_energy",
            _freeze_array(self.free_energy, dtype=np.float64),
        )
        object.__setattr__(
            self,
            "uncertainty",
            _freeze_array(self.uncertainty, dtype=np.float64),
        )
        object.__setattr__(self, "counts", _freeze_array(self.counts, dtype=np.int64))
        object.__setattr__(self, "neff", _freeze_array(self.neff, dtype=np.float64))
        object.__setattr__(self, "ref_bin", int(self.ref_bin))
        object.__setattr__(self, "kbt", float(self.kbt))
        if self.window_histograms is not None:
            object.__setattr__(
                self,
                "window_histograms",
                _freeze_array(self.window_histograms, dtype=np.int64),
            )
        if self.free_energy_covariance is not None:
            object.__setattr__(
                self,
                "free_energy_covariance",
                _freeze_array(self.free_energy_covariance, dtype=np.float64),
            )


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


def solve_mbar(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    tol: float = 1e-12,
    max_sc_iter: int = 100,
    max_lbfgs_iter: int = 500,
    max_newton_iter: int = 50,
    statistical_inefficiencies: float | np.ndarray | None = None,
    target_u_n: np.ndarray | None = None,
) -> MBARResult:
    """Solve the MBAR equations by damped self-consistency, L-BFGS-B, and Newton.

    Minimizes the convex MBAR dual objective in FP64 with gauge ``f_0 = 0``.
    When ``statistical_inefficiencies`` is supplied, columns of ``u_kn`` must
    be grouped contiguously by state ``0..K-1`` matching ``n_k`` so per-window
    correlation factors scale the asymptotic covariance accurately.

    Target distribution convention:
        When ``target_u_n`` is ``None`` (the default), ``log_weights`` target
        zero reduced potential in the supplied convention
        (``w_n proportional to 1 / sum_k N_k exp(f_k - u_kn)``). That is the
        physical unbiased ensemble for a bias-only umbrella matrix where
        ``u_kn`` stores only the biasing potential. When ``u_kn`` stores
        absolute reduced potentials or per-frame energy differences, pass an
        explicit ``target_u_n`` with the same per-frame energy zero so
        ``w_n proportional to exp(-target_u_n[n]) / sum_k N_k exp(f_k - u_kn)``.
        The target is never inferred from the first sampled row.

    Raw diagnostics remain available even if convergence fails or the sampled
    overlap graph is disconnected. Check ``result.supports_estimate`` before
    reporting quantitative contrasts.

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
        statistical_inefficiencies: Optional scalar or per-window array ``g_k``
            (values ``>= 1.0``) scaling ``MBARResult.covariance`` for
            correlated samples. Defaults to ``None`` (i.i.d. samples).
        target_u_n: Optional finite per-sample target reduced potential of
            shape ``(N,)`` sharing the per-frame energy zero of ``u_kn``.
            Defaults to ``None`` (zero reduced potential target).

    Returns:
        ``MBARResult`` containing free energies, gauge-projected asymptotic
        covariance, normalized target log weights, overlap matrix, descending
        overlap eigenvalues, convergence diagnostics, and sampled state count.

    Raises:
        ValueError: If inputs have invalid shapes, types, or non-finite values.
        MemoryError: If the forecasted workspace exceeds the shared memory
            budget.
    """

    raw_u, counts, u_cast_bytes = _inspect_mbar_inputs(u_kn, n_k)
    k_states, n_total = int(raw_u.shape[0]), int(raw_u.shape[1])
    g_k = _normalize_statistical_inefficiencies(statistical_inefficiencies, k_states)
    raw_t: np.ndarray | None = None
    target_cast_bytes = 0
    if target_u_n is not None:
        raw_t, target_cast_bytes = _inspect_target_u_n(target_u_n, n_total=n_total)

    sampled_mask = counts > 0
    k_sampled = int(np.count_nonzero(sampled_mask))
    all_sampled = k_sampled == k_states
    heterogeneous_g_k = False
    if g_k is not None and k_states > 1:
        sampled_g = g_k[sampled_mask]
        heterogeneous_g_k = not bool(np.allclose(sampled_g, sampled_g[0]))

    _admission.admit(
        additional_bytes=_solve_mbar_workspace_bytes(
            k_states=k_states,
            k_sampled=k_sampled,
            n_total=n_total,
            max_window_n=int(np.max(counts)),
            u_cast_bytes=u_cast_bytes,
            target_cast_bytes=target_cast_bytes,
            heterogeneous_g_k=heterogeneous_g_k,
        )
    )

    u = raw_u if raw_u.dtype == np.float64 else np.asarray(raw_u, dtype=np.float64)
    del raw_u
    _check_rows_finite(u)
    target_u: np.ndarray | None = None
    if raw_t is not None:
        target_u = raw_t if raw_t.dtype == np.float64 else np.asarray(raw_t, dtype=np.float64)
        if not np.all(np.isfinite(target_u)):
            msg = "target_u_n values must be finite"
            raise ValueError(msg)
    del raw_t

    u_s = u if all_sampled else u[sampled_mask]
    n_s = counts[sampled_mask]
    col_ref = np.min(u_s, axis=0)

    f_s, max_grad, converged, total_iters = _solve_mbar_sampled(
        u_s,
        n_s,
        tol=tol,
        max_sc_iter=max_sc_iter,
        max_lbfgs_iter=max_lbfgs_iter,
        max_newton_iter=max_newton_iter,
        col_ref=col_ref,
    )
    del u_s

    # Compute unsampled state free energies row by row in O(N) scratch.
    f_all = np.empty(k_states, dtype=np.float64)
    f_all[sampled_mask] = f_s
    if not all_sampled:
        log_denom_pre = _log_denom_shifted_from_u(u, f_s, counts, col_ref)
        row_buf = np.empty(n_total, dtype=np.float64)
        for k_idx in np.flatnonzero(~sampled_mask).tolist():
            np.subtract(col_ref, u[k_idx], out=row_buf)
            row_buf -= log_denom_pre
            f_all[k_idx] = -float(logsumexp(row_buf))
        del log_denom_pre, row_buf
    f_all -= f_all[0]

    log_denom_shifted, w_all = _weights_from_free_energies(f_all, u, counts, col_ref=col_ref)
    problem_digest = _mbar_problem_digest(u, counts)
    del u

    target_diff = col_ref if target_u is None else (col_ref - target_u)
    target_diff = target_diff - float(np.max(target_diff))
    log_unnorm = target_diff - log_denom_shifted
    log_weights = log_unnorm - float(logsumexp(log_unnorm))

    # Row-stochastic overlap matrix O_ij = sum_n W_{n,i} W_{n,j} N_j (rows sum to 1).
    w_t_w = w_all.T @ w_all
    overlap_matrix = w_t_w * counts.astype(np.float64)[None, :]

    # One shared spectral decomposition supplies overlap eigenvalues and Woodbury covariance.
    w_s = w_all if all_sampled else w_all[:, sampled_mask]
    q_mat, s_eigvals, eigvecs, alpha = _woodbury_spectral_decomposition(w_s, n_s)
    del w_s
    overlap_eigenvalues = np.zeros(k_states, dtype=np.float64)
    overlap_eigenvalues[: n_s.shape[0]] = np.clip(s_eigvals[::-1], 0.0, 1.0)

    # Shirts & Chodera (2008) Eq. (8) symmetric Woodbury covariance, projected to f_0 = 0.
    theta = _woodbury_mbar_covariance_from_factor(w_all, q_mat, eigvecs, alpha)
    jacobian = np.eye(k_states, dtype=np.float64)
    jacobian[:, 0] -= 1.0
    covariance = jacobian @ theta @ jacobian.T
    covariance = 0.5 * (covariance + covariance.T)
    covariance[0, :] = 0.0
    covariance[:, 0] = 0.0
    np.fill_diagonal(covariance, np.maximum(np.diag(covariance), 0.0))

    if g_k is not None:
        covariance = _scale_mbar_covariance_g_k(
            covariance,
            w_all,
            counts,
            g_k,
            spectral_factor=(q_mat, eigvecs, alpha),
        )

    for arr in (f_all, covariance, log_weights, overlap_matrix, overlap_eigenvalues):
        arr.setflags(write=False)

    return MBARResult(
        free_energies=f_all,
        covariance=covariance,
        log_weights=log_weights,
        overlap_matrix=overlap_matrix,
        overlap_eigenvalues=overlap_eigenvalues,
        max_gradient=max_grad,
        converged=converged,
        n_iterations=total_iters,
        n_sampled_states=int(n_s.shape[0]),
        problem_digest=problem_digest,
    )


@dataclass(frozen=True)
class StatePathResult:
    """Free energy along an ordered sequence of states, with read-only arrays.

    Args:
        states: Selected state indices in the order of the path, ``S`` values.
        step_energies: Free energy of each state minus that of the state before
            it, shape ``(S - 1,)``.
        step_covariance: Joint covariance of the steps in squared energy units,
            shape ``(S - 1, S - 1)``.
        free_energy_difference: Free energy of the last state minus that of the
            first state.
        standard_error: Standard error of ``free_energy_difference``. It contains
            the covariances between the steps.
        kbt: Thermal energy ``k_B * T`` that sets the energy unit.
    """

    states: tuple[int, ...]
    step_energies: np.ndarray
    step_covariance: np.ndarray
    free_energy_difference: float
    standard_error: float
    kbt: float


def _successive_contrasts(block: np.ndarray) -> np.ndarray:
    """Return the covariance of the differences between successive rows of ``block``."""

    steps = block[1:, 1:] + block[:-1, :-1]
    steps -= block[1:, :-1] + block[:-1, 1:]
    return steps


def _check_contrast_covariance(covariance: np.ndarray, states: np.ndarray) -> None:
    """Refuse a covariance that no differences between these distinct states can have."""

    block = np.asarray(covariance[states[:, None], states], dtype=np.float64)
    largest = max(float(np.max(block)), -float(np.min(block)))
    if not np.isfinite(largest):
        msg = "mbar.covariance must be finite for the selected states"
        raise ValueError(msg)
    # Each entry sums up to K overlap modes, and a common part cancels in it. Its rounding
    # error can therefore exceed a tiny entry, and one squared kBT is the smallest scale.
    rounding = 8.0 * covariance.shape[0] * np.finfo(np.float64).eps * max(1.0, largest)
    if float(np.max(block - block.T)) > rounding:
        msg = "mbar.covariance is not symmetric for the selected states"
        raise ValueError(msg)
    contrasts = _successive_contrasts(block)
    if not np.all(np.isfinite(contrasts)):
        msg = "the variances of the selected differences are not finite in float64"
        raise ValueError(msg)
    # The smallest eigenvalue bounds the variance of every combination of differences.
    lowest = float(np.min(np.linalg.eigvalsh(contrasts), initial=0.0))
    if lowest < -rounding * len(states):
        msg = (
            "mbar.covariance is inconsistent for the selected states. A combination of their "
            f"differences has the variance {lowest:.3e} in squared units of kBT"
        )
        raise ValueError(msg)


def state_path_from_mbar(
    mbar: MBARResult,
    states: Sequence[int] | np.ndarray,
    *,
    kbt: float,
) -> StatePathResult:
    """Report the free energy along selected states of one solved MBAR problem.

    The steps of a path share samples and states, so their errors are correlated.
    Add steps with ``step_covariance``. A sum of their variances alone can be far
    too small or too large. Correlation in time is already part of
    ``mbar.covariance`` if ``solve_mbar`` received the statistical inefficiencies.

    The order of ``states`` is the direction of the path. States may be skipped or
    repeated, and a path that ends where it starts gives exactly zero with a
    standard error of zero. The target of ``mbar.log_weights`` has no influence.

    One leg of a hydration free energy is one such path. If the path removes the
    interactions of a solute with its solvent, the free energy of solvation is
    ``-free_energy_difference``. This holds for unchanged internal interactions and
    equal standard concentrations in gas and solution. The chemistry of the end
    states and corrections for restraints, net charge or another standard state
    remain with the caller.

    Args:
        mbar: Converged result with connected sampled overlap.
        states: At least two state indices, counted from 0.
        kbt: Positive thermal energy ``k_B * T`` in the wanted energy unit.

    Returns:
        Step energies with their joint covariance, and the total with its error.

    Raises:
        TypeError: If ``mbar`` is not an ``MBARResult``.
        ValueError: If the result is not identified, if an index is not an integer
            in range, if the selected covariance is not symmetric or gives a
            significantly negative variance, or if a value is not finite.
        MemoryError: If the forecasted workspace exceeds the shared memory budget.
    """

    kbt_val = _validate_positive_scalar(kbt, name="kbt")
    _require_identified_mbar(mbar)
    raw_fe, _ = _inspect_real_array(mbar.free_energies, name="mbar.free_energies")
    raw_cov, _ = _inspect_real_array(mbar.covariance, name="mbar.covariance")
    if raw_fe.ndim != 1 or raw_cov.shape != 2 * raw_fe.shape:
        msg = (
            "mbar.free_energies and mbar.covariance must have shapes (K,) and (K, K), "
            f"got {raw_fe.shape} and {raw_cov.shape}"
        )
        raise ValueError(msg)
    n_states = int(raw_fe.shape[0])
    if (
        not isinstance(states, (Sequence, np.ndarray))
        or getattr(states, "ndim", 1) != 1
        or len(states) < 2
    ):
        msg = "states must be an ordered sequence of at least two state indices"
        raise ValueError(msg)
    _admission.admit(additional_bytes=_state_path_workspace_bytes(len(states)))
    for state in states:
        if isinstance(state, (bool, np.bool_)) or not isinstance(state, (int, np.integer)):
            msg = f"states must contain integers, got {state!r}"
            raise ValueError(msg)
        if not 0 <= state < n_states:
            msg = f"state {state} is outside the {n_states} states of the MBAR result"
            raise ValueError(msg)
    path = np.array(states, dtype=np.int64)
    with np.errstate(over="ignore", invalid="ignore"):
        _check_contrast_covariance(raw_cov, np.unique(path))
        energies = np.asarray(raw_fe[path], dtype=np.float64)
        block = np.asarray(raw_cov[path[:, None], path], dtype=np.float64)
        ends = float(block[-1, -1] + block[0, 0] - (block[0, -1] + block[-1, 0]))
        steps = _successive_contrasts(block)
        del block
        diagonal = np.einsum("ii->i", steps)
        np.maximum(diagonal, 0.0, out=diagonal)
        # Two factors, because the square of kbt may overflow where its product is zero.
        steps *= kbt_val
        steps *= kbt_val
        step_energies = kbt_val * np.diff(energies)
        difference = kbt_val * float(energies[-1] - energies[0])
        standard_error = kbt_val * float(np.sqrt(max(ends, 0.0)))
    if not (
        np.all(np.isfinite(step_energies))
        and np.all(np.isfinite(steps))
        and np.isfinite(difference)
        and np.isfinite(standard_error)
    ):
        msg = "the free energies of the path or their covariance are not finite in float64"
        raise ValueError(msg)
    for arr in (step_energies, steps):
        arr.setflags(write=False)
    return StatePathResult(
        states=tuple(path.tolist()),
        step_energies=step_energies,
        step_covariance=steps,
        free_energy_difference=difference,
        standard_error=standard_error,
        kbt=kbt_val,
    )


def pmf_1d_from_mbar(
    cv_samples: np.ndarray,
    mbar: MBARResult,
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    bins: int = 50,
    range_bounds: tuple[float, float],
    periodic: bool = False,
    kbt: float,
    statistical_inefficiencies: float | np.ndarray | None = None,
) -> PMF1DResult:
    """Estimate a 1D PMF and Woodbury uncertainties from MBAR weights.

    Empty bins are strictly ``NaN`` in ``free_energy`` and ``uncertainty``.
    The reference bin is chosen at ``argmin(free_energy)`` so
    ``free_energy[ref_bin] == 0.0`` and ``uncertainty[ref_bin] == 0.0``.
    Histograms and Woodbury variances use ``mbar.log_weights``, which reflect
    the target distribution configured in `solve_mbar` (zero reduced potential
    by default, or the explicit ``target_u_n`` when provided).

    Samples along ``cv_samples`` and the trailing axis of ``u_kn`` must be
    grouped contiguously by state ``0..K-1`` matching ``n_k``. For solver-produced
    results, ``u_kn`` and ``n_k`` must match the solved problem. Re-solve with
    ``solve_mbar(u_kn, n_k, target_u_n=...)`` when using shifted potentials or a
    different target. Refuses unconverged solves or disconnected sampled overlap
    graphs under the shared Woodbury null cutoff. Passing that check cannot
    prove physical sampling convergence.

    Args:
        cv_samples: One-dimensional CV samples of shape ``(N,)`` or ``(N, 1)``,
            ordered contiguously by state matching ``n_k``.
        mbar: Converged ``MBARResult`` matching ``u_kn`` and ``n_k``.
        u_kn: Reduced potential energies, shape ``(K, N)``, with columns ordered
            contiguously by state matching ``n_k``.
        n_k: Non-negative integer sample counts per state, shape ``(K,)``.
        bins: Positive histogram bin count. Defaults to ``50``.
        range_bounds: Ordered finite histogram bounds ``(low, high)``.
        periodic: Whether to wrap samples modulo ``high - low`` into
            ``[low, high)``. Defaults to ``False``.
        kbt: Thermal energy ``k_B * T`` used to convert reduced free energies
            into physical energy units. Must be positive and finite.
        statistical_inefficiencies: Optional scalar or per-window array ``g_k``
            (values ``>= 1.0``) scaling asymptotic variance for correlated
            samples. Defaults to ``None`` (i.i.d. samples, ``g_k = 1``).

    Returns:
        ``PMF1DResult`` containing read-only bin geometry, free energy profile,
        Woodbury 1-sigma uncertainties, correlated bin-bin covariance matrix,
        sample counts, Kish effective sample sizes, and per-window histograms.

    Raises:
        TypeError: If ``mbar`` is not an ``MBARResult``.
        ValueError: If inputs have invalid shapes, ranges, mismatched solved
            potentials or counts, or non-finite values.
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

    raw_samples, cv_cast_bytes = _inspect_real_array(cv_samples, name="cv_samples")
    if raw_samples.ndim == 2 and raw_samples.shape == (n_total, 1):
        raw_cv_1d = raw_samples[:, 0]
    elif raw_samples.ndim == 1 and raw_samples.shape == (n_total,):
        raw_cv_1d = raw_samples
    else:
        msg = f"cv_samples must have shape ({n_total},) or ({n_total}, 1), got {raw_samples.shape}"
        raise ValueError(msg)

    if not isinstance(periodic, (bool, np.bool_)):
        msg = "periodic must be a boolean"
        raise ValueError(msg)
    periodic_bool = bool(periodic)
    kbt_val = _validate_positive_scalar(kbt, name="kbt")
    n_bins = _normalize_bins_1d(bins)
    lo, hi = _validate_range_pair(range_bounds, name="range_bounds")

    k_sampled = int(np.count_nonzero(counts_k > 0))
    _require_identified_mbar(mbar, n_sampled=k_sampled)
    _admission.admit(
        additional_bytes=_pmf_1d_workspace_bytes(
            k_states=k_states,
            k_sampled=k_sampled,
            n_total=n_total,
            n_bins=n_bins,
            max_window_n=int(np.max(counts_k)),
            u_cast_bytes=u_cast_bytes,
            cv_cast_bytes=cv_cast_bytes,
            heterogeneous_g_k=_is_heterogeneous_g_k(g_k, counts_k),
        )
    )

    u, log_w, free_energies = _finalize_mbar_reporting_problem(
        mbar, raw_u, counts_k, raw_lw, raw_fe
    )
    del raw_u, raw_lw, raw_fe

    samples = (
        raw_cv_1d if raw_cv_1d.dtype == np.float64 else np.asarray(raw_cv_1d, dtype=np.float64)
    )
    del raw_samples, raw_cv_1d
    if not np.all(np.isfinite(samples)):
        msg = "cv_samples must be finite"
        raise ValueError(msg)

    edges, bin_idx = _bin_axis_explicit(samples, lo, hi, n_bins, periodic=periodic_bool)
    centers = 0.5 * (edges[:-1] + edges[1:])
    in_bounds = bin_idx >= 0

    counts = np.zeros(n_bins, dtype=np.int64)
    np.add.at(counts, bin_idx[in_bounds], 1)

    window_histograms = np.zeros((k_states, n_bins), dtype=np.int64)
    offset = 0
    for k_idx, n_val in enumerate(counts_k.tolist()):
        if n_val > 0:
            sl = slice(offset, offset + n_val)
            valid_sl = in_bounds[sl]
            np.add.at(window_histograms[k_idx], bin_idx[sl][valid_sl], 1)
            offset += n_val

    free_energy, uncertainty, neff, ref_bin, free_energy_covariance = (
        _pmf_profile_with_covariance_from_bins(
            bin_idx,
            n_bins=n_bins,
            counts_flat=counts,
            log_w=log_w,
            free_energies=free_energies,
            u=u,
            counts_k=counts_k,
            kbt=kbt_val,
            g_k=g_k,
        )
    )

    return PMF1DResult(
        edges=edges,
        centers=centers,
        free_energy=free_energy,
        uncertainty=uncertainty,
        counts=counts,
        neff=neff,
        ref_bin=ref_bin,
        kbt=kbt_val,
        window_histograms=window_histograms,
        free_energy_covariance=free_energy_covariance,
    )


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
    and ``uncertainty[ref] = 0``. Histograms and Woodbury variances use
    ``mbar.log_weights``, which reflect the target distribution configured in
    `solve_mbar` (zero reduced potential by default, or the explicit
    ``target_u_n`` when provided).

    Samples along the leading axis of ``cv_samples`` and the trailing axis of
    ``u_kn`` must be grouped contiguously by state ``0..K-1`` matching ``n_k``.
    For solver-produced results, ``u_kn`` and ``n_k`` must match the solved
    problem. Re-solve with ``solve_mbar(u_kn, n_k, target_u_n=...)`` when using
    shifted potentials or a different target. Refuses unconverged solves or
    disconnected sampled overlap graphs under the shared Woodbury null cutoff.
    Passing that check cannot prove physical sampling convergence.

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
        TypeError: If ``mbar`` is not an ``MBARResult``.
        ValueError: If inputs have invalid shapes, ranges, mismatched solved
            potentials or counts, or non-finite values.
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

    raw_samples, cv_cast_bytes = _inspect_real_array(cv_samples, name="cv_samples")
    if raw_samples.shape != (n_total, 2):
        msg = f"cv_samples must have shape ({n_total}, 2), got {raw_samples.shape}"
        raise ValueError(msg)
    kbt_val = _validate_positive_scalar(kbt, name="kbt")
    n_phi, n_psi = _normalize_bins_2d(bins)
    if isinstance(ranges, (str, bytes)) or not isinstance(ranges, Sequence) or len(ranges) != 2:
        msg = "ranges must contain two (low, high) pairs"
        raise ValueError(msg)
    phi_lo, phi_hi = _validate_range_pair(ranges[0], name="ranges[0]")
    psi_lo, psi_hi = _validate_range_pair(ranges[1], name="ranges[1]")

    k_sampled = int(np.count_nonzero(counts_k > 0))
    _require_identified_mbar(mbar, n_sampled=k_sampled)
    _admission.admit(
        additional_bytes=_pmf_2d_workspace_bytes(
            k_states=k_states,
            k_sampled=k_sampled,
            n_total=n_total,
            n_phi=n_phi,
            n_psi=n_psi,
            u_cast_bytes=u_cast_bytes,
            cv_cast_bytes=cv_cast_bytes,
            heterogeneous_g_k=_is_heterogeneous_g_k(g_k, counts_k),
        )
    )

    u, log_w, free_energies = _finalize_mbar_reporting_problem(
        mbar, raw_u, counts_k, raw_lw, raw_fe
    )
    del raw_u, raw_lw, raw_fe

    samples = (
        raw_samples
        if raw_samples.dtype == np.float64
        else np.asarray(raw_samples, dtype=np.float64)
    )
    del raw_samples
    if not np.all(np.isfinite(samples)):
        msg = "cv_samples must be finite"
        raise ValueError(msg)

    phi_edges, phi_idx = _bin_axis(samples[:, 0], phi_lo, phi_hi, n_phi)
    psi_edges, psi_idx = _bin_axis(samples[:, 1], psi_lo, psi_hi, n_psi)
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

    free_energy_flat, uncertainty_flat, neff_flat, ref_flat = _pmf_profile_from_bins(
        flat_idx,
        n_bins=n_bins,
        counts_flat=counts.ravel(),
        log_w=log_w,
        free_energies=free_energies,
        u=u,
        counts_k=counts_k,
        kbt=kbt_val,
        g_k=g_k,
    )
    ref_bin = (ref_flat // n_psi, ref_flat % n_psi)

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


def binding_free_energy_from_1d_pmf(
    pmf: PMF1DResult,
    *,
    bound_range: tuple[float, float],
    unbound_range: tuple[float, float],
    geometry: Literal["radial", "cylindrical"] = "radial",
    cylinder_area_angstrom2: float | None = None,
    standard_volume_angstrom3: float = 1660.539067,
    covariance: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute standard binding free energy and uncertainty from a 1D PMF.

    Expects ``pmf.free_energy`` to be the 1D probability-density PMF
    ``F(r) = -kBT * ln p(r) + C`` with ``p(r)`` per unit coordinate length.
    This differs from a uniform-bin histogram probability-mass PMF returned by
    ``pmf_1d_from_mbar`` only by an irrelevant additive constant, and makes the
    integration formula exact on variable-width bin edges as well.

    Each range is integrated exactly as given. A bin that a range cuts counts with
    the part inside the range, under one assumption about its interior:

    - For ``geometry="radial"``, the Jacobian-corrected PMF is constant within a
      shell, ``w_m = F_m + kBT * ln(V_m / (4 * pi * dr_m))`` with the full shell
      volume ``V_m = (4 / 3) * pi * (r_{m+1}^3 - r_m^3)``. It approaches
      ``F(r) + 2 * kBT * ln(r)`` as ``dr_m -> 0`` and is flat in unbound bulk.
      With ``v_m`` for the volume of the part inside a range,
      ``K_bind = sum_{m in bound} v_m * exp(-(w_m - w_unbound) / kBT)``.
    - For ``geometry="cylindrical"``, ``w_m = F_m`` is constant within a bin and
      ``v_m`` is the area ``cylinder_area_angstrom2`` times the length of the part.

    The baseline ``w_unbound`` is the gauge-invariant partition-function average
    over the parts inside ``unbound_range``, normalized by their total volume.
    Both ranges may cut the same bin at different places.

    An empty bin has no estimate. It adds nothing to ``K_bind``, and its volume is
    left out of the unbound average. A gap in the bound range therefore counts as
    forbidden, and a gap in the bulk counts like the rest of the bulk. Choose ranges
    that the windows cover.

    Standard binding free energy is ``Delta G_bind = -kBT * ln(K_bind / V0)``.
    Full correlated MBAR bin-bin covariance is propagated via the delta method
    whenever ``covariance`` or ``pmf.free_energy_covariance`` is available,
    making the standard error invariant to bin refinement at aligned edges and to
    the reference-bin gauge. Diagonal variance from ``pmf.uncertainty`` is used
    only as a fallback for manually constructed ``PMF1DResult`` instances without
    a covariance matrix. The error is conditional on the histogram. It contains no
    estimate of the discretization error, and a range end inside a bin adds no
    resolution within that bin.

    Args:
        pmf: One-dimensional MBAR PMF result.
        bound_range: Ordered finite bounds ``(low, high)`` defining the bound
            state integration domain in Angstrom. Must lie within ``pmf.edges``
            and must not overlap ``unbound_range``. A shared end is allowed.
        unbound_range: Ordered finite bounds ``(low, high)`` defining the
            unbound bulk baseline plateau in Angstrom. Must lie within
            ``pmf.edges`` and must not overlap ``bound_range``.
        geometry: Separation geometry, either ``"radial"`` or
            ``"cylindrical"``. Defaults to ``"radial"``.
        cylinder_area_angstrom2: Cross-sectional area in square Angstrom,
            required and positive when ``geometry="cylindrical"``, and must be
            ``None`` when ``geometry="radial"``. Defaults to ``None``.
        standard_volume_angstrom3: Standard-state volume ``V0`` in cubic
            Angstrom (1 M corresponds to ``1660.539067``). Defaults to
            ``1660.539067``.
        covariance: Optional symmetric bin-bin covariance matrix of shape
            ``(M, M)`` in squared physical energy units overriding
            ``pmf.free_energy_covariance``. Defaults to ``None``.

    Returns:
        Tuple ``(delta_g_bind, se_delta_g_bind)`` in the energy units of
        ``pmf.kbt``.

    Raises:
        TypeError: If ``pmf`` is not a ``PMF1DResult``.
        ValueError: If geometry, ranges, areas, bin edges or centers,
            covariance, or uncertainties are invalid, if either range
            contains no finite PMF bins, or if the result does not fit in
            float64.
        MemoryError: If the forecasted workspace exceeds the shared memory
            budget. The one check precedes the first array of the profile's size.
    """

    if not isinstance(pmf, PMF1DResult):
        msg = "pmf must be a PMF1DResult instance"
        raise TypeError(msg)
    if geometry not in {"radial", "cylindrical"}:
        msg = f"unsupported geometry {geometry!r}, expected 'radial' or 'cylindrical'"
        raise ValueError(msg)

    kbt = _validate_positive_scalar(pmf.kbt, name="pmf.kbt")
    v0 = _validate_positive_scalar(standard_volume_angstrom3, name="standard_volume_angstrom3")
    b_lo, b_hi = _validate_range_pair(bound_range, name="bound_range")
    u_lo, u_hi = _validate_range_pair(unbound_range, name="unbound_range")
    if min(b_hi, u_hi) > max(b_lo, u_lo):
        msg = "bound_range and unbound_range must not overlap"
        raise ValueError(msg)

    area_val: float | None = None
    if geometry == "cylindrical":
        if cylinder_area_angstrom2 is None:
            msg = "cylinder_area_angstrom2 is required when geometry='cylindrical'"
            raise ValueError(msg)
        area_val = _validate_positive_scalar(
            cylinder_area_angstrom2,
            name="cylinder_area_angstrom2",
        )
    elif cylinder_area_angstrom2 is not None:
        msg = "cylinder_area_angstrom2 must be None when geometry='radial'"
        raise ValueError(msg)

    edges = np.asarray(pmf.edges, dtype=np.float64)
    centers = np.asarray(pmf.centers, dtype=np.float64)
    free_energy = np.asarray(pmf.free_energy, dtype=np.float64)
    uncertainty = np.asarray(pmf.uncertainty, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2:
        msg = "pmf.edges must be a finite 1D array with at least 2 entries"
        raise ValueError(msg)
    n_bins = edges.size - 1
    if (
        centers.shape != (n_bins,)
        or free_energy.shape != (n_bins,)
        or uncertainty.shape != (n_bins,)
    ):
        msg = "pmf centers, free_energy, and uncertainty must match bin count"
        raise ValueError(msg)

    # Count the bins from the stored edges. The first array comes after the request.
    cuts = (_cut_bins(edges, b_lo, b_hi), _cut_bins(edges, u_lo, u_hi))
    n_selected = min(n_bins, sum(stop - first for first, stop in cuts))
    cov_source = covariance if covariance is not None else pmf.free_energy_covariance
    _admission.admit(
        additional_bytes=_binding_workspace_bytes(
            n_bins, n_selected, None if cov_source is None else type(cov_source)
        )
    )

    if not np.all(np.isfinite(edges)):
        msg = "pmf.edges must be a finite 1D array with at least 2 entries"
        raise ValueError(msg)
    if np.any(np.diff(edges) <= 0.0):
        msg = "pmf.edges must be strictly increasing"
        raise ValueError(msg)
    if not np.all(np.isfinite(centers)):
        msg = "pmf.centers must be finite"
        raise ValueError(msg)
    expected_centers = 0.5 * (edges[:-1] + edges[1:])
    if not np.allclose(centers, expected_centers, rtol=1e-6, atol=1e-6):
        msg = "pmf.centers must match bin midpoints 0.5 * (edges[:-1] + edges[1:])"
        raise ValueError(msg)

    for name, low, high in (("bound_range", b_lo, b_hi), ("unbound_range", u_lo, u_hi)):
        if low < edges[0] or high > edges[-1]:
            msg = f"{name} ({low}, {high}) exceeds the PMF edges ({edges[0]}, {edges[-1]})"
            raise ValueError(msg)
    b_idx, b_inner, b_outer = _bin_parts(edges, free_energy, b_lo, b_hi)
    u_idx, u_inner, u_outer = _bin_parts(edges, free_energy, u_lo, u_hi)
    if b_idx.size == 0:
        msg = "bound_range contains no finite PMF bins"
        raise ValueError(msg)
    if u_idx.size == 0:
        msg = "unbound_range contains no finite PMF bins"
        raise ValueError(msg)
    selected = np.union1d(b_idx, u_idx)
    if geometry == "radial" and (min(b_lo, u_lo) < 0.0 or edges[selected[0]] < 0.0):
        msg = "radial geometry requires non-negative bin edges and ranges"
        raise ValueError(msg)

    selected_unc = uncertainty[selected]
    if not np.all(np.isfinite(selected_unc)) or np.any(selected_unc < 0.0):
        msg = "pmf.uncertainty must be finite and non-negative on selected bins"
        raise ValueError(msg)

    def log_volume(inner: np.ndarray, outer: np.ndarray) -> np.ndarray:
        if geometry == "cylindrical":
            return np.log(outer - inner)
        ratio = inner / outer
        # outer^3 - inner^3 in factors, so that thin shells and small radii stay exact.
        return (
            np.log(4.0 * np.pi / 3.0 * (outer - inner))
            + 2.0 * np.log(outer)
            + np.log1p(ratio * (1.0 + ratio))
        )

    log_density = -free_energy[selected] / kbt
    if geometry == "radial":
        inner, outer = edges[selected], edges[selected + 1]
        log_density += np.log(4.0 * np.pi * (outer - inner)) - log_volume(inner, outer)

    b_pos = np.searchsorted(selected, b_idx)
    u_pos = np.searchsorted(selected, u_idx)
    log_b_terms = log_volume(b_inner, b_outer) + log_density[b_pos]
    log_u_volumes = log_volume(u_inner, u_outer)
    log_u_terms = log_u_volumes + log_density[u_pos]
    log_z_b = float(logsumexp(log_b_terms))
    log_z_u = float(logsumexp(log_u_terms))
    log_area = 0.0 if area_val is None else float(np.log(area_val))
    log_k_bind = log_area + log_z_b - log_z_u + float(logsumexp(log_u_volumes))
    delta_g_bind = -kbt * (log_k_bind - float(np.log(v0)))

    # A bin that both ranges cut has one free energy, so its two shares act together.
    grad = np.zeros(selected.size, dtype=np.float64)
    grad[b_pos] += np.exp(log_b_terms - log_z_b)
    grad[u_pos] -= np.exp(log_u_terms - log_z_u)

    if cov_source is not None:
        var_delta_g = _selected_variance(cov_source, selected, grad, n_bins)
    else:
        var_delta_g = float(np.sum((grad * selected_unc) ** 2))
    if not np.isfinite(delta_g_bind) or not np.isfinite(var_delta_g):
        msg = "the binding free energy or its variance does not fit in float64"
        raise ValueError(msg)
    return float(delta_g_bind), float(np.sqrt(max(var_delta_g, 0.0)))


def statistical_inefficiency(series: np.ndarray) -> float:
    """Estimate statistical inefficiency of a 1D time series via Geyer IPS.

    Computes Geyer's initial positive sequence estimator ``g = 1 + 2 * tau_int``
    using biased FFT autocorrelation and clamps the result to at least ``1.0``.
    A common offset, the sign and the scale of the series do not matter, as far as
    float64 represents the fluctuations. A constant series and one with fewer than
    four samples give ``1.0``, which does not show that the samples are independent.

    Args:
        series: One-dimensional finite real-valued time series with at least
            one sample.

    Returns:
        Estimated statistical inefficiency ``g >= 1.0``.

    Raises:
        ValueError: If ``series`` is empty, not 1D, boolean, complex, or
            contains non-finite values.
        MemoryError: If the conversion and the transforms exceed the shared
            memory budget.
    """

    _admission.admit(
        additional_bytes=conversion_bytes(series) + autocorrelation_bytes(series_length(series))
    )
    arr = _as_real_float64_array(series, name="series")
    if arr.ndim != 1 or arr.shape[0] < 1:
        msg = f"series must be a non-empty 1D array, got shape {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "series must be finite"
        raise ValueError(msg)
    return float(_geyer_ips_1d(arr))


def circular_statistical_inefficiency(
    angles: np.ndarray,
    bias_energies: np.ndarray | None = None,
) -> float:
    """Estimate statistical inefficiency for periodic angles via Geyer IPS.

    Evaluates autocorrelation on ``(cos(theta), sin(theta))`` for each torsion
    dimension (and optional ``bias_energies``) so wraps across ``+-pi`` never
    create artificial jumps. Returns the maximum across components, clamped to
    at least ``1.0``. Each component is treated as in ``statistical_inefficiency``.
    A cosine or sine is constant if every sample agrees with the one at the
    smallest angle within the rounding of its own angle, as ``a`` and
    ``a + 2 * pi`` do.

    Args:
        angles: Torsion angle time series in radians, shape ``(N,)`` or
            ``(N, d)``.
        bias_energies: Optional 1D bias-energy time series, shape ``(N,)``.
            Defaults to ``None``.

    Returns:
        Estimated statistical inefficiency ``g >= 1.0``.

    Raises:
        ValueError: If inputs have invalid shapes or non-finite values.
        MemoryError: If the conversions and the transforms exceed the shared
            memory budget.
    """

    # One component at a time, so the columns share the arrays of the transforms.
    _admission.admit(
        additional_bytes=conversion_bytes(angles)
        + conversion_bytes(bias_energies)
        + autocorrelation_bytes(series_length(angles))
    )
    arr = _as_real_float64_array(angles, name="angles")
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim != 2:
        msg = f"angles must have shape (N,) or (N, d), got {arr.shape}"
        raise ValueError(msg)
    n_samples, dim = arr.shape
    if n_samples < 1 or dim < 1:
        msg = f"angles must be non-empty, got shape {arr.shape}"
        raise ValueError(msg)
    if not all(np.all(np.isfinite(arr[:, col])) for col in range(dim)):
        msg = "angles must be finite"
        raise ValueError(msg)

    g_max = 1.0
    for col in range(dim):
        theta = arr[:, col]
        # A cosine or sine carries the rounding of its own angle. The smallest angle is resolved
        # best, so each sample is compared with that one, within its own rounding.
        rounding = 4.0 * np.finfo(np.float64).eps * np.abs(theta)
        origin = int(np.argmin(rounding))
        for project in (np.cos, np.sin):
            component = project(theta)
            if np.any(np.abs(component - component[origin]) > rounding):
                g_max = max(g_max, _geyer_ips_1d(component))

    if bias_energies is not None:
        bias = _as_real_float64_array(bias_energies, name="bias_energies")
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
    "PMF1DResult",
    "PMF2DResult",
    "StatePathResult",
    "binding_free_energy_from_1d_pmf",
    "circular_statistical_inefficiency",
    "pmf_1d_from_mbar",
    "pmf_2d_from_mbar",
    "solve_mbar",
    "state_path_from_mbar",
    "statistical_inefficiency",
]

# Re-export internal helpers imported by analysis.py and tests.
_INTERNAL_REEXPORTS = (
    _EIG_TOL,
    _bin_axis,
    _mbar_objective_grad_hessian,
    _normalize_statistical_inefficiencies,
    _validate_mbar_inputs,
    _weights_from_free_energies,
    _woodbury_mbar_covariance,
    _woodbury_spectral_factor,
)
