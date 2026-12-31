"""Fixed-spin determinant algebra for the small CPU active-space solver."""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
from scipy.sparse import csr_matrix

from mlx_atomistic import _admission

_MAX_ORBITALS = 16
_MAX_DETERMINANTS = 65_536
_MAX_EXCITATION_VALUES = 8_000_000


def _sector_size(n: int, n_alpha: int, n_beta: int) -> int:
    """Count the sector without constructing spin strings or addressing tables."""
    if not 1 <= n <= _MAX_ORBITALS:
        raise ValueError(f"an active space requires 1 to {_MAX_ORBITALS} spatial orbitals")
    if not (0 <= n_alpha <= n and 0 <= n_beta <= n):
        raise ValueError("each spin count must lie between zero and the orbital count")
    return comb(n, n_alpha) * comb(n, n_beta)


def _fits_full(n: int, size: int) -> bool:
    return size <= _MAX_DETERMINANTS and n * n * size <= _MAX_EXCITATION_VALUES


def _check_size(n: int, n_alpha: int, n_beta: int) -> int:
    """Enforce limits specific to full-sector storage before enumeration."""
    size = _sector_size(n, n_alpha, n_beta)
    if not _fits_full(n, size):
        raise ValueError(
            f"active space exceeds the small CI limit ({size} determinants, "
            f"{n * n * size} excitation values). Use run_selected_ci with a smaller cap."
        )
    return size


def _readonly(a: np.ndarray) -> np.ndarray:
    """Return an immutable snapshot, including when the caller still owns a."""
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _davidson_values(size: int) -> int:
    """Allow for the ground-state Davidson basis, actions and complement check."""
    return size * (2 * min(256, size) + 8 * min(48, size) + 32) + 16 * min(256, size) ** 2


def _spin_links(n: int, count: int) -> tuple[np.ndarray, csr_matrix]:
    """Stack the n² one-body actions on just one spin's strings."""
    strings = sorted(sum(1 << p for p in occ) for occ in combinations(range(n), count))
    rank = {bits: i for i, bits in enumerate(strings)}
    size = len(strings)
    links = size * count * (n - count + 1)
    rows = np.empty(links, dtype=np.int32)
    cols = np.empty_like(rows)
    signs = np.empty(links, dtype=np.float64)
    k = 0
    for source, bits in enumerate(strings):
        for q in range(n):
            if not bits & (1 << q):
                continue
            rest = bits ^ (1 << q)
            before_q = (bits & ((1 << q) - 1)).bit_count()
            for p in range(n):
                if rest & (1 << p):
                    continue
                before_p = (rest & ((1 << p) - 1)).bit_count()
                rows[k] = (p * n + q) * size + rank[rest | (1 << p)]
                cols[k] = source
                signs[k] = -1.0 if (before_q + before_p) % 2 else 1.0
                k += 1
    matrix = csr_matrix((signs, (rows, cols)), shape=(n * n * size, size))
    return _readonly(np.asarray(strings, dtype=np.int64)), matrix


class _DeterminantSpace:
    """Apply spin-free generators to an alpha-by-beta coefficient matrix."""

    def __init__(self, h: np.ndarray, eri: np.ndarray, n_alpha: int, n_beta: int):
        self.n = n = len(h)
        self.size = _check_size(n, n_alpha, n_beta)
        # COO and CSR links, bit-mask ranks, orbital populations and diagonal.
        strings = comb(n, n_alpha) + comb(n, n_beta)
        links = sum(comb(n, k) * k * (n - k + 1) for k in (n_alpha, n_beta))
        scratch = 64 * links + (512 + 16 * n**2) * strings + 8 * (8 * self.size + n**4)
        _admission.admit(additional_bytes=scratch)
        self.alpha, self.a = _spin_links(n, n_alpha)
        if n_alpha == n_beta:
            self.beta, self.b = self.alpha, self.a
        else:
            self.beta, self.b = _spin_links(n, n_beta)
        self.shape = (len(self.alpha), len(self.beta))
        self.pairs = eri.reshape(n * n, n * n)
        # E_pq E_rs = sum_{στ} a†_pσ a†_rτ a_sτ a_qσ + delta_qr E_ps.
        # Subtract the one-body contraction exactly once.
        self.linear = (h - 0.5 * np.einsum("pqqs->ps", eri)).ravel()
        coulomb = np.einsum("pprr->pr", eri)
        exchange = np.einsum("pqqp->pq", eri)

        def diagonal(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            occ = ((bits[:, None] >> np.arange(n)) & 1).astype(np.float64)
            same_spin = np.sum((occ @ (coulomb - exchange)) * occ, axis=1)
            return occ, occ @ h.diagonal() + 0.5 * same_spin

        alpha, ea = diagonal(self.alpha)
        beta, eb = diagonal(self.beta)
        self.diagonal = _readonly((ea[:, None] + eb + alpha @ coulomb @ beta.T).ravel())
        if not np.isfinite(self.diagonal).all() or not np.isfinite(self.linear).all():
            raise FloatingPointError("nonfinite CI diagonal or normal-ordering correction")

    def admit(self, *, solve_size: int = 0) -> None:
        # The two spin actions, contraction and beta transpose use at most four
        # pair-by-determinant buffers. The ground-state Davidson complement
        # keeps up to 256 vectors and their actions alongside 48 Ritz vectors.
        values = 4 * self.n**2 * self.size + 20 * self.size + 8 * self.n**4
        values += _davidson_values(solve_size)
        _admission.admit(additional_bytes=8 * values)

    def _excite(self, c: np.ndarray) -> np.ndarray:
        """Return E_pq |c> with one row per ordered spatial-orbital pair."""
        c = c.reshape(self.shape)
        excited = (self.a @ c).reshape(-1, *self.shape)
        excited += (self.b @ c.T).reshape(-1, *self.shape[::-1]).swapaxes(1, 2)
        return excited.reshape(self.n**2, self.size)

    def apply(self, c: np.ndarray) -> np.ndarray:
        """Apply the active electronic operator, excluding the constant."""
        excited = self._excite(c)
        result = (self.linear @ excited).reshape(self.shape)
        transformed = self.pairs @ excited
        del excited
        transformed *= 0.5
        # Real chemists' integrals are symmetric within each pair, so summing
        # E_pq against the transformed rows equals summing its adjoint E_qp.
        na, nb = self.shape
        result += self.a.T @ transformed.reshape(-1, nb)
        beta_rows = transformed.reshape(-1, na, nb).swapaxes(1, 2).reshape(-1, na)
        result += (self.b.T @ beta_rows).T
        return result.ravel()

    def densities(self, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Form spin-summed one- and two-particle densities in chemists' order."""
        n = self.n
        excited = self._excite(c)
        one = (excited @ c).reshape(n, n)
        two = (excited @ excited.T).reshape(n, n, n, n).swapaxes(0, 1).copy()
        for q in range(n):
            two[:, q, q, :] -= one
        return one, two
