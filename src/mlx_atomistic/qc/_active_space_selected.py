"""Slater–Condon neighborhoods and reduced densities without a full-sector index."""

from __future__ import annotations

from collections.abc import Sequence
from math import comb
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix

from mlx_atomistic import _admission

from ._active_space_operators import _davidson_values, _fits_full
from .excited import _require_nonneg_int

if TYPE_CHECKING:
    from ._active_space_integrals import ActiveSpaceHamiltonian

_MAX_LINKS = 2_000_000
_TILE_LINKS = 32_768
_DIAGONAL_BLOCK = 1024


def _degree(h: ActiveSpaceHamiltonian) -> int:
    """Exact number of other masks one or two spin-preserving moves away."""
    n, a, b = len(h.one_body), h.n_alpha, h.n_beta
    sa, sb = a * (n - a), b * (n - b)
    same = sum(comb(k, 2) * comb(n - k, 2) for k in (a, b))
    return sa + sb + sa * sb + same


def _admit_selected(h: ActiveSpaceHamiltonian, limit: int) -> None:
    """Bound unscreened links, including external residual and PT2, before growth."""
    n, electrons = len(h.one_body), h.n_alpha + h.n_beta
    links = limit * _degree(h)
    if links > _MAX_LINKS:
        # A mid-sized sector can exceed the link cap and still allow the exact solve.
        advice = (
            "Reduce max_determinants, or solve the complete sector with run_active_space_ci."
            if _fits_full(n, h.dimension)
            else "Reduce max_determinants or the active space."
        )
        raise ValueError(
            f"selected CI requires up to {links} links, above {_MAX_LINKS}. {advice}"
        )
    # Allow coexisting targets/values/sources, sparse assembly, sort/inverse
    # permutations, direct-neighbor diagonals, ranking and residual work.
    graph = 20 * links + 32 * limit + _davidson_values(limit)
    # A tile holds two excitations, phases, integral gathers and spin Focks.
    tiles = 24 * min(links, _TILE_LINKS) + 8 * min(limit, 256) * n**2
    tiles += 16 * min(_DIAGONAL_BLOCK, max(limit, links)) * n
    # Removing ordered electron pairs gives at most this many hole records.
    density = 16 * limit * max(1, electrons**2) + 12 * n**4
    _admission.admit(additional_bytes=8 * (graph + tiles + density))


def _mask_count(initial: Sequence[Sequence[int]]) -> int:
    if (
        not isinstance(initial, (list, tuple, np.ndarray))
        or np.ma.isMaskedArray(initial)
        or (isinstance(initial, np.ndarray) and initial.ndim != 2)
        or not len(initial)
    ):
        raise ValueError("initial_determinants must be a nonempty sequence of mask pairs")
    return len(initial)


def _initial_keys(
    h: ActiveSpaceHamiltonian, limit: int, initial: Sequence[Sequence[int]] | None
) -> tuple[np.ndarray, np.ndarray]:
    """Pack alpha in the high bits and return keys and the input permutation."""
    n = len(h.one_body)
    if initial is None:
        initial = [((1 << h.n_alpha) - 1, (1 << h.n_beta) - 1)]
    count = _mask_count(initial)
    if count > limit:
        raise ValueError("initial_determinants must fit max_determinants")
    keys = np.empty(count, dtype=np.int64)
    for j, pair in enumerate(initial):
        if (
            not isinstance(pair, (tuple, list, np.ndarray))
            or np.ma.isMaskedArray(pair)
            or (isinstance(pair, np.ndarray) and pair.ndim != 1)
            or len(pair) != 2
        ):
            raise ValueError("initial_determinants must contain alpha and beta mask pairs")
        a, b = (_require_nonneg_int(x, "initial_determinants") for x in pair)
        if (
            a.bit_length() > n
            or b.bit_length() > n
            or a.bit_count() != h.n_alpha
            or b.bit_count() != h.n_beta
        ):
            raise ValueError("initial_determinants must match the orbital and spin counts")
        keys[j] = (a << n) | b
    order = np.argsort(keys)
    keys = keys[order]
    if np.any(keys[1:] == keys[:-1]):
        raise ValueError("initial_determinants must be distinct")
    return keys, order


def _determinant_labels(
    h: ActiveSpaceHamiltonian, keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rank only the retained strings by the combinatorial number system."""
    n = len(h.one_body)
    masks = np.column_stack((keys >> n, keys & ((1 << n) - 1)))
    ranks = np.zeros_like(masks)
    # Rank the string with occupied bits p_1 < ... < p_k by sum C(p_j, j).
    for spin in (0, 1):
        for row, bits in enumerate(masks[:, spin].tolist()):
            j = 0
            while bits:
                j += 1
                ranks[row, spin] += comb((bits & -bits).bit_length() - 1, j)
                bits &= bits - 1
    return ranks[:, 0] * comb(n, h.n_beta) + ranks[:, 1], masks


def _swap(key: np.ndarray, n: int) -> np.ndarray:
    """Convert alpha-major sort keys to alpha-first creation bits or back."""
    return (key >> n) | ((key & ((1 << n) - 1)) << n)


def _occupations(bits: np.ndarray, n: int) -> np.ndarray:
    return (bits[:, None] & (1 << np.arange(2 * n, dtype=np.int64))) != 0


def _diagonal(h: ActiveSpaceHamiltonian, keys: np.ndarray) -> np.ndarray:
    """Evaluate only the requested diagonals, excluding the scalar constant."""
    n = len(h.one_body)
    j = np.einsum("pprr->pr", h.two_body)
    same = j - np.einsum("pqqp->pq", h.two_body)
    out = np.empty(len(keys))
    for start in range(0, len(keys), _DIAGONAL_BLOCK):
        sl = slice(start, start + _DIAGONAL_BLOCK)
        occ = _occupations(keys[sl], n).astype(np.float64)
        a, b = occ[:, n:], occ[:, :n]
        out[sl] = (a + b) @ h.one_body.diagonal()
        out[sl] += 0.5 * np.sum((a @ same) * a + (b @ same) * b, axis=1)
        out[sl] += np.sum((a @ j) * b, axis=1)
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite selected CI diagonal")
    return out


def _links(
    h: ActiveSpaceHamiltonian, keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return nonzero (source row, target key, matrix element) triples.

    Reuse the same occupied and empty slot pattern for every determinant.
    Each same-spin double uses increasing holes and increasing particles
    exactly once. Exchanging the particles is included in its integral.
    """
    n, na, nb = len(h.one_body), h.n_alpha, h.n_beta
    degree = _degree(h)
    holes = np.arange(na + nb) < na
    particles = np.arange(2 * n - na - nb) < n - na
    q, p = np.nonzero(holes[:, None] == particles)
    # A pair of mutually ordered, disjoint moves labels each double once.
    left, right = np.triu_indices(len(q), 1)
    keep = (q[left] < q[right]) & (p[left] < p[right])
    left, right = left[keep], right[keep]
    same_spin = holes[q[left]] == holes[q[right]]
    coulomb = np.einsum("pqrr->rpq", h.two_body)
    exchange = np.einsum("prrq->rpq", h.two_body)
    same = coulomb - exchange
    block = min(256, max(1, _TILE_LINKS // max(1, degree)))
    length = len(keys) * degree
    source = np.empty(length, dtype=np.int32)
    target = np.empty(length, dtype=np.int64)
    value = np.empty(length, dtype=np.float64)
    used = 0
    for start in range(0, len(keys), block):
        bits = _swap(keys[start : start + block], n)
        occ = _occupations(bits, n)
        occupied = np.nonzero(occ)[1].reshape(len(bits), -1)
        empty = np.nonzero(~occ)[1].reshape(len(bits), -1)
        i, a = occupied[:, q], empty[:, p]
        bi, ba = 1 << i, 1 << a
        flip = bi | ba
        # A single changes sign for each occupied bit strictly between
        # its endpoints. The second move sees the first move's flipped bits.
        between = np.maximum(bi, ba) - 2 * np.minimum(bi, ba)
        odd = np.bitwise_count(bits[:, None] & between) & 1
        double_odd = (
            odd[:, left] ^ odd[:, right] ^ (np.bitwise_count(flip[:, left] & between[:, right]) & 1)
        )
        targets = bits[:, None] ^ np.concatenate((flip, flip[:, left] ^ flip[:, right]), axis=1)
        spin = occ.reshape(len(bits), 2, n).astype(np.float64)
        # Cancel the moved electron's own J-K term before summation so
        # the forward and reverse singles have exactly the same spectators.
        fock = h.one_body + np.einsum("bsr,rpq->bspq", spin, same)
        fock += np.einsum("bsr,rpq->bspq", spin[:, ::-1], coulomb)
        i, a = i % n, a % n
        singles = fock[np.arange(len(bits))[:, None], (q >= na).astype(int), a, i]
        singles *= np.where(odd, -1.0, 1.0)
        i1, i2, a1, a2 = i[:, left], i[:, right], a[:, left], a[:, right]
        doubles = h.two_body[a1, i1, a2, i2] - same_spin * h.two_body[a1, i2, a2, i1]
        doubles *= np.where(double_odd, -1.0, 1.0)
        elements = np.concatenate((singles, doubles), axis=1)
        if not np.isfinite(elements).all():
            raise FloatingPointError("nonfinite selected CI coupling")
        rows, cols = np.nonzero(elements)
        sl = slice(used, used + len(rows))
        source[sl] = start + rows
        target[sl] = _swap(targets[rows, cols], n)
        value[sl] = elements[rows, cols]
        used += len(rows)
    return source[:used], target[:used], value[:used]


class _SelectedSpace:
    """A selected CSR block and its uncontracted direct external links."""

    def __init__(self, h: ActiveSpaceHamiltonian, keys: np.ndarray):
        self.diagonal = _diagonal(h, keys)
        k = len(keys)
        source, target, value = _links(h, keys)
        address = np.minimum(np.searchsorted(keys, target), k - 1)
        inside = keys[address] == target
        self.internal = csr_matrix((value[inside], (address[inside], source[inside])), shape=(k, k))
        self._outside = target[~inside]
        self._sources = source[~inside]
        self._couplings = value[~inside]

    def apply(self, c: np.ndarray) -> np.ndarray:
        """Apply the projected electronic Hamiltonian only in the selected space."""
        return self.diagonal * c + self.internal @ c

    def external_action(self, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Combine paths to each external determinant once after the projected solve."""
        keys, inverse = np.unique(self._outside, return_inverse=True)
        # Bin compact row numbers only. Using a mask or sector rank as
        # the bin index would allocate up to the full determinant space.
        action = np.bincount(inverse, weights=self._couplings * c[self._sources])
        return keys, action.astype(np.float64, copy=False)


def _gram(keys: np.ndarray, cols: np.ndarray, c: np.ndarray, width: int) -> np.ndarray:
    """Contract equal hole configurations, including those outside the selected set."""
    unique, rows = np.unique(keys.ravel(), return_inverse=True)
    amplitudes = csr_matrix((c.ravel(), (rows, cols.ravel())), shape=(len(unique), width))
    return (amplitudes.T @ amplitudes).toarray()


def _densities(
    h: ActiveSpaceHamiltonian, keys: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Contract one- and two-electron annihilations in their own particle sectors."""
    n = len(h.one_body)
    bits = _swap(keys, n)
    positions = np.nonzero(_occupations(bits, n))[1].reshape(len(bits), -1)
    ne = positions.shape[1]
    single = bits[:, None] ^ (1 << positions)
    sign = 1 - 2 * (np.arange(ne) % 2)
    one = _gram(single, positions % n, c[:, None] * sign, n)
    i, j = np.nonzero(~np.eye(ne, dtype=bool))
    double = single[:, i] ^ (1 << positions[:, j])
    # Keep alpha-beta and beta-alpha channels distinct even though their
    # hole masks coincide. The first annihilation shifts later positions.
    channel = (double << 1) | (i >= h.n_alpha)
    pair = (positions[:, i] % n) * n + positions[:, j] % n
    sign = 1 - 2 * ((i + j - (i < j)) % 2)
    gram = _gram(channel, pair, c[:, None] * sign, n * n)
    return one, gram.reshape(n, n, n, n).swapaxes(1, 2)
