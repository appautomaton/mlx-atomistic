"""Pulay DIIS extrapolator for molecular SCF Fock matrices."""

from __future__ import annotations

import numpy as np


class PulayDIIS:
    """Direct inversion in the iterative subspace for symmetric Fock matrices."""

    def __init__(self, max_space: int = 8) -> None:
        if isinstance(max_space, bool) or not isinstance(max_space, int) or max_space < 1:
            msg = f"max_space must be a positive integer, got {max_space!r}"
            raise ValueError(msg)
        self.max_space = max_space
        self._focks: list[np.ndarray] = []
        self._errors: list[np.ndarray] = []

    def update(self, fock: np.ndarray, error: np.ndarray) -> np.ndarray:
        """Append a Fock and error pair and return the extrapolated Fock matrix."""

        self._focks.append(np.array(fock, dtype=np.float64, copy=True))
        self._errors.append(np.array(error, dtype=np.float64, copy=True).ravel())
        if len(self._focks) > self.max_space:
            self._focks.pop(0)
            self._errors.pop(0)

        for start in (0, 1):
            m = len(self._focks) - start
            if m < 2:
                break
            focks = self._focks[start:]
            errors = self._errors[start:]
            b_err = np.empty((m, m), dtype=np.float64)
            for i in range(m):
                ei = errors[i]
                b_err[i, i] = float(np.dot(ei, ei))
                for j in range(i + 1, m):
                    val = float(np.dot(ei, errors[j]))
                    b_err[i, j] = val
                    b_err[j, i] = val
            scale = float(np.max(np.abs(np.diag(b_err))))
            if not np.isfinite(scale) or scale <= 0.0:
                return fock.copy()

            system = np.empty((m + 1, m + 1), dtype=np.float64)
            system[:m, :m] = b_err / scale
            system[:m, m] = -1.0
            system[m, :m] = -1.0
            system[m, m] = 0.0
            rhs = np.zeros(m + 1, dtype=np.float64)
            rhs[m] = -1.0
            try:
                coeffs = np.linalg.solve(system, rhs)[:m]
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(coeffs)) or abs(float(np.sum(coeffs)) - 1.0) > 1e-6:
                continue
            f_extrap = np.zeros_like(fock, dtype=np.float64)
            for coeff, mat in zip(coeffs, focks, strict=True):
                f_extrap += float(coeff) * mat
            return 0.5 * (f_extrap + f_extrap.T)

        return fock.copy()
