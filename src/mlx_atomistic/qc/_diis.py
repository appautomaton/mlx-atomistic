"""Pulay DIIS extrapolator for molecular SCF Fock matrices."""

from __future__ import annotations

import numpy as np

from mlx_atomistic.qc._validation import _SCFConvergenceError

_MAX_COEFF_NORM = 1e4
_RCOND_TOL = 1e-12
_COLLINEAR_TOL = 1e-12


def _as_real_f64_finite(value: np.ndarray, name: str) -> np.ndarray:
    if np.iscomplexobj(value):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    arr = np.array(raw, dtype=np.float64, copy=True, order="C")
    if not np.all(np.isfinite(arr)):
        # Only SCF iterations call this, so their matrices have diverged.
        msg = f"{name} must contain only finite values"
        raise _SCFConvergenceError(msg)
    return arr


class PulayDIIS:
    """Direct inversion in the iterative subspace for symmetric Fock matrices."""

    def __init__(self, max_space: int = 8) -> None:
        if (
            isinstance(max_space, bool)
            or not isinstance(max_space, (int, np.integer))
            or int(max_space) < 1
        ):
            msg = f"max_space must be a positive integer, got {max_space!r}"
            raise ValueError(msg)
        self.max_space = int(max_space)
        self._focks: list[np.ndarray] = []
        self._errors: list[np.ndarray] = []

    def _solve_subset(self, indices: list[int], last_err_norm: float) -> np.ndarray | None:
        m = len(indices)
        if m < 2:
            return None
        focks = [self._focks[idx] for idx in indices]
        errors = [self._errors[idx] for idx in indices]

        b_err = np.empty((m, m), dtype=np.float64)
        for i in range(m):
            ei = errors[i]
            b_err[i, i] = float(np.dot(ei, ei))
            for j in range(i + 1, m):
                val = float(np.dot(ei, errors[j]))
                b_err[i, j] = val
                b_err[j, i] = val

        diag = np.diag(b_err)
        if not np.all(np.isfinite(b_err)) or np.any(diag <= 0.0):
            return None

        d_inv = 1.0 / np.sqrt(diag)
        c_mat = (d_inv[:, None] * b_err) * d_inv[None, :]
        c_mat = 0.5 * c_mat + 0.5 * c_mat.T
        alpha = float(np.linalg.norm(d_inv))
        if not np.isfinite(alpha) or alpha <= 0.0:
            return None
        u_vec = d_inv / alpha

        system = np.empty((m + 1, m + 1), dtype=np.float64)
        system[:m, :m] = c_mat
        system[:m, m] = -u_vec
        system[m, :m] = -u_vec
        system[m, m] = 0.0
        rhs = np.zeros(m + 1, dtype=np.float64)
        rhs[m] = -1.0 / alpha

        try:
            svals = np.linalg.svd(system, compute_uv=False)
            if svals[0] <= 0.0 or svals[-1] <= _RCOND_TOL * svals[0]:
                return None
            sol = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            return None

        coeffs = d_inv * sol[:m]
        if (
            not np.all(np.isfinite(coeffs))
            or abs(float(np.sum(coeffs)) - 1.0) > 1e-6
            or float(np.sum(np.abs(coeffs))) > _MAX_COEFF_NORM
        ):
            return None

        err_extrap = np.zeros_like(errors[-1], dtype=np.float64)
        for coeff, err in zip(coeffs, errors, strict=True):
            err_extrap += float(coeff) * err
        extrap_norm = float(np.linalg.norm(err_extrap))
        if not np.isfinite(extrap_norm) or extrap_norm > (1.0 + 1e-6) * last_err_norm:
            return None

        f_extrap = np.zeros_like(focks[-1], dtype=np.float64)
        for coeff, mat in zip(coeffs, focks, strict=True):
            f_extrap += float(coeff) * mat
        if not np.all(np.isfinite(f_extrap)):
            return None
        return np.ascontiguousarray(0.5 * f_extrap + 0.5 * f_extrap.T, dtype=np.float64)

    def _deduplicate_indices(self, indices: list[int]) -> list[int]:
        kept_rev: list[int] = []
        kept_norms: list[float] = []
        for idx in reversed(indices):
            ei = self._errors[idx]
            norm_i = float(np.linalg.norm(ei))
            if norm_i <= 0.0:
                continue
            redundant = False
            for kj, norm_j in zip(kept_rev, kept_norms, strict=True):
                ej = self._errors[kj]
                diff_norm = float(np.linalg.norm(ei - ej))
                if diff_norm <= _COLLINEAR_TOL * max(norm_i, norm_j):
                    redundant = True
                    break
                cos_val = abs(float(np.dot(ei, ej))) / (norm_i * norm_j)
                if 1.0 - cos_val <= _COLLINEAR_TOL:
                    redundant = True
                    break
            if not redundant:
                kept_rev.append(idx)
                kept_norms.append(norm_i)
        kept_rev.reverse()
        return kept_rev

    def update(self, fock: np.ndarray, error: np.ndarray) -> np.ndarray:
        """Append a Fock and error pair and return the extrapolated Fock matrix."""

        f_arr = _as_real_f64_finite(fock, "fock")
        if f_arr.ndim != 2 or f_arr.shape[0] != f_arr.shape[1] or f_arr.shape[0] < 1:
            msg = f"fock must be a nonempty square 2D matrix, got shape {f_arr.shape}"
            raise ValueError(msg)
        e_vec = _as_real_f64_finite(error, "error").ravel()
        if e_vec.size < 1:
            msg = "error must be nonempty"
            raise ValueError(msg)
        if self._focks and (
            f_arr.shape != self._focks[0].shape or e_vec.shape != self._errors[0].shape
        ):
            msg = "fock and error shapes must remain consistent across DIIS updates"
            raise ValueError(msg)

        f_sym = np.ascontiguousarray(0.5 * f_arr + 0.5 * f_arr.T, dtype=np.float64)
        self._focks.append(f_sym)
        self._errors.append(e_vec)
        if len(self._focks) > self.max_space:
            self._focks.pop(0)
            self._errors.pop(0)

        n_hist = len(self._focks)
        if n_hist < 2:
            return f_sym.copy()

        last_err_norm = float(np.linalg.norm(e_vec))
        if not np.isfinite(last_err_norm) or last_err_norm <= 0.0:
            return f_sym.copy()

        for start in range(n_hist - 1):
            window = list(range(start, n_hist))
            solved = self._solve_subset(window, last_err_norm)
            if solved is not None:
                return solved
            if len(window) >= 3:
                dedup = self._deduplicate_indices(window)
                if len(dedup) < len(window) and len(dedup) >= 2:
                    solved = self._solve_subset(dedup, last_err_norm)
                    if solved is not None:
                        return solved

        return f_sym.copy()
