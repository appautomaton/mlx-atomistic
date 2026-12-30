"""Opt-in tensor hypercontraction of the RI-CCSD four-virtual ladder in float64 on the CPU.

The ladder needs ``sum_P Bb[P,a,c] Bb[P,b,d]`` with the ``T1``-dressed factor
``Bb[P,a,c] = B_vv[P,a,c] - sum_k t1[k,a] B_ov[P,k,c]``, which is not symmetric
in ``a`` and ``c``. This module fits the undressed factors once,

    ``B[P,p,c] ~ sum_m z[P,m] x[p,m] x[c,m]``    for occupied and virtual ``p``,

so the dressing only changes the left collocation matrix,
``left[a,m] = x[a,m] - sum_k t1[k,a] x[k,m]``. One fit therefore serves every
iteration, and the dressed factor keeps its asymmetry.

`contract_thc_ladder` is the bare approximate contraction. `run_riccsd_thc`
uses it inside RI-CCSD and corrects it with the exact contraction, so a
converged result satisfies the same residual test as `run_riccsd`. If the
approximation does not help, the calculation restarts with `run_riccsd` itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic.qc._validation import validate_integrals_identity
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.ccsd import (
    _T2_SYMMETRY_TOL,
    RICCSDConfig,
    RICCSDResult,
    _contract_vvvv_ladder,
    _require_nonneg_int,
    _require_pos_float,
    _solve_riccsd,
    run_riccsd,
)
from mlx_atomistic.qc.integrals import RIIntegrals, _as_real_array, _as_real_f64_contiguous
from mlx_atomistic.qc.mol_grids import build_molecular_grid, eval_ao_on_grid
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import RHFResult

__all__ = [
    "THCLadderConfig",
    "THCLadderFactors",
    "THCLadderReport",
    "THCRICCSDResult",
    "build_thc_ladder_factors",
    "contract_thc_ladder",
    "run_riccsd_thc",
]

# Candidate points whose remaining metric diagonal falls below this fraction of the
# largest are linearly dependent on the points already chosen.
_PIVOT_TOL = 1e-12
_FIT_BLOCK = 32
# Each exact check must at least halve the residual of the one before, and one is forced
# after this many approximate iterations. Slower progress is typical of a stretched bond,
# where the exact solver converges irregularly and the approximation makes it worse.
_MIN_PROGRESS = 0.5
_MAX_UNCHECKED = 10


@dataclass(frozen=True)
class THCLadderConfig:
    """Controls for the hypercontraction fit and its use inside RI-CCSD.

    Attributes:
        fit_tolerance: Relative Frobenius error at which the fit of the
            three-center factors stops adding points.
        max_points_per_orbital: Upper limit on the number of points divided by
            the number of active orbitals.
        n_radial: Radial shells per atom in the candidate grid.
        angular_degree: Exact spherical degree of the candidate grid.
        max_relative_defect: Largest accepted ratio between the maximum ladder
            error and the maximum exact ladder element at the first check. Above
            it `run_riccsd_thc` uses the exact contraction throughout.
    """

    fit_tolerance: float = 2e-2
    max_points_per_orbital: float = 12.0
    n_radial: int = 12
    angular_degree: int = 11
    max_relative_defect: float = 0.1

    def __post_init__(self) -> None:
        for name in ("fit_tolerance", "max_points_per_orbital", "max_relative_defect"):
            object.__setattr__(self, name, _require_pos_float(getattr(self, name), name))
        for name in ("n_radial", "angular_degree"):
            value = _require_nonneg_int(getattr(self, name), name)
            if value < 1:
                msg = f"{name} must be at least 1, got {value}"
                raise ValueError(msg)
            object.__setattr__(self, name, value)
        if self.fit_tolerance >= 1.0:
            msg = f"fit_tolerance must be below 1, got {self.fit_tolerance!r}"
            raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class THCLadderFactors:
    """Fitted factors of the undressed occupied-virtual and virtual-virtual blocks.

    Attributes:
        x_occ: Occupied collocation matrix of shape ``(n_occ, rank)``.
        x_vir: Virtual collocation matrix of shape ``(n_virt, rank)``.
        core: Symmetric matrix ``sum_P z[P,m] z[P,n]`` of shape ``(rank, rank)``.
        block_norms: Frobenius norm of every auxiliary slice, shape
            ``(2, n_aux)``. Row 0 is occupied-virtual and row 1 virtual-virtual.
        error_norms: Frobenius norm of every slice of the fit error, measured
            from the reconstructed factors, in the layout of ``block_norms``.
    """

    x_occ: np.ndarray
    x_vir: np.ndarray
    core: np.ndarray
    block_norms: np.ndarray
    error_norms: np.ndarray

    def __post_init__(self) -> None:
        for name in ("x_occ", "x_vir", "core", "block_norms", "error_norms"):
            array = _as_real_f64_contiguous(getattr(self, name), name)
            if array.ndim != 2 or min(array.shape) < 1 or not np.all(np.isfinite(array)):
                msg = f"{name} must be a finite two-dimensional array, got shape {array.shape}"
                raise ValueError(msg)
            if name in ("block_norms", "error_norms") and np.any(array < 0):
                raise ValueError(f"{name} must contain nonnegative norms")
            # A writable alias would invalidate the fit error and its bound.
            array = np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)
            object.__setattr__(self, name, array)
        rank = self.core.shape[0]
        n_aux = self.block_norms.shape[1]
        if (
            self.core.shape != (rank, rank)
            or self.x_occ.shape[1] != rank
            or self.x_vir.shape[1] != rank
            or self.block_norms.shape != (2, n_aux)
            or self.error_norms.shape != (2, n_aux)
        ):
            msg = "THC factor shapes disagree on the rank or the number of auxiliary functions"
            raise ValueError(msg)
        scale = float(np.max(np.abs(self.core), initial=0.0))
        if float(np.max(np.abs(self.core - self.core.T), initial=0.0)) > 1e-10 * scale:
            msg = "core must be symmetric"
            raise ValueError(msg)

    @property
    def rank(self) -> int:
        """Number of points kept by the fit."""
        return int(self.core.shape[0])

    @property
    def fit_error(self) -> float:
        """Relative Frobenius error of the fitted three-center factors."""
        norm = float(np.linalg.norm(self.block_norms))
        return float(np.linalg.norm(self.error_norms)) / norm if norm > 0.0 else 0.0

    def ladder_error_bound(self, t1: np.ndarray, t2: np.ndarray) -> float:
        """Bound the Frobenius error of `contract_thc_ladder` in exact arithmetic.

        Writing each dressed slice as ``Bb = Bt + E``, the ladder error is a sum of
        ``E * Bb + Bt * E`` products acting on ``t2``. The bound replaces every
        operator norm by a Frobenius norm. It is safe and usually far above the
        actual error, so it does not replace a check against the exact contraction.

        Args:
            t1: Singles amplitudes of shape ``(n_occ, n_virt)``.
            t2: Doubles amplitudes of shape ``(n_occ, n_occ, n_virt, n_virt)``.

        Returns:
            Upper bound on the Frobenius norm of the ladder error in Hartree.

        Raises:
            MemoryError: If the input checks do not fit in the shared memory budget.
            ValueError: If an amplitude array has an invalid shape or value.
        """
        t1, t2 = _checked_amplitudes(self, t1, t2)
        mixing = float(np.linalg.norm(t1, 2))
        block = self.block_norms[1] + mixing * self.block_norms[0]
        error = self.error_norms[1] + mixing * self.error_norms[0]
        return float(np.sum(error * (2.0 * block + error)) * np.linalg.norm(t2))


@dataclass(frozen=True)
class THCLadderReport:
    """What the hypercontracted ladder did in one `run_riccsd_thc` calculation.

    Attributes:
        candidate_points: Number of grid points offered to the fit.
        rank: Number of points kept.
        fit_error: Relative Frobenius error of the fitted three-center factors.
        relative_defect: Maximum ladder error divided by the maximum exact ladder
            element for the starting amplitudes.
        approximate_ladders: Number of hypercontracted ladder evaluations.
        exact_ladders: Number of exact ladder evaluations that checked them. Those of
            a restarted calculation are not included.
        fallback: ``None`` if the hypercontracted calculation converged. Otherwise
            the CCSD result comes from `run_riccsd`, because the first check exceeded
            ``max_relative_defect`` (``"rejected"``), a later check showed too little
            progress (``"stalled"``) or the iterations ran out (``"unconverged"``).
    """

    candidate_points: int
    rank: int
    fit_error: float
    relative_defect: float
    approximate_ladders: int
    exact_ladders: int
    fallback: Literal["rejected", "stalled", "unconverged"] | None


@dataclass(frozen=True)
class THCRICCSDResult:
    """An RI-CCSD result with the record of its hypercontracted ladder.

    Attributes:
        ccsd: Result whose ``max_residual`` was measured with the exact ladder.
        ladder: Report on the fit and the contractions, or ``None`` when there
            were no active occupied or no virtual orbitals.
    """

    ccsd: RICCSDResult
    ladder: THCLadderReport | None


def _conversion_bytes(*arrays: np.ndarray) -> int:
    """Reserve storage before copying strided or lower-precision input arrays."""
    return sum(8 * a.size for a in arrays if a.dtype != np.float64 or not a.flags.c_contiguous)


def _checked_amplitudes(
    factors: THCLadderFactors, t1: np.ndarray, t2: np.ndarray, *, workspace: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    n_o, n_v = factors.x_occ.shape[0], factors.x_vir.shape[0]
    t1 = _as_real_array(t1, "t1")
    t2 = _as_real_array(t2, "t2")
    if t1.shape != (n_o, n_v) or t2.shape != (n_o, n_o, n_v, n_v):
        msg = (
            f"t1 and t2 must have shapes {(n_o, n_v)} and {(n_o, n_o, n_v, n_v)}, "
            f"got {t1.shape} and {t2.shape}"
        )
        raise ValueError(msg)
    # The pair symmetry test below holds a difference and its absolute value.
    _admission.admit(additional_bytes=_conversion_bytes(t1, t2) + max(workspace, 16 * t2.size))
    t1 = np.ascontiguousarray(t1, dtype=np.float64)
    t2 = np.ascontiguousarray(t2, dtype=np.float64)
    if not (np.all(np.isfinite(t1)) and np.all(np.isfinite(t2))):
        msg = "t1 and t2 must contain only finite values"
        raise ValueError(msg)
    asymmetry = float(np.max(np.abs(t2 - t2.transpose(1, 0, 3, 2)), initial=0.0))
    if asymmetry > _T2_SYMMETRY_TOL:
        msg = (
            f"t2 must satisfy t2[i,j,a,b] == t2[j,i,b,a] within {_T2_SYMMETRY_TOL:.1e}, "
            f"got {asymmetry:.3e}"
        )
        raise ValueError(msg)
    return t1, t2


def _max_rank(config: THCLadderConfig, n_act: int, n_points: int) -> int:
    if config.max_points_per_orbital >= n_points / n_act:
        return n_points
    return max(1, min(n_points, int(np.ceil(config.max_points_per_orbital * n_act))))


def _fit_bytes(n_aux: int, n_o: int, n_v: int, n_points: int, rank: int) -> int:
    """Bound the fit's own arrays. The caller owns the collocation and factor inputs."""
    n_act = n_o + n_v
    width = min(_FIT_BLOCK, rank)
    # Pivoted Cholesky rows of every candidate, the projected factors with their
    # triangular solution, the chosen collocation columns and the core.
    held = n_points * (rank + 3) + rank * (5 * rank + 3 * n_aux + 2 * n_act)
    block = 2 * n_aux * n_act * width + 2 * width * n_points
    return 8 * (held + max(block, n_act * (rank + 3 * n_v)) + 4 * n_aux)


def _apply_bytes(n_o: int, n_v: int, rank: int) -> int:
    """Count one contraction, including its result."""
    return 8 * ((n_o * n_v) ** 2 + 4 * n_v * rank + 2 * rank**2 + n_v**2)


def _fit_factors(
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    x_occ: np.ndarray,
    x_vir: np.ndarray,
    config: THCLadderConfig,
) -> THCLadderFactors:
    """Choose points by pivoted Cholesky and fit both blocks by least squares.

    The metric of the pair functions is the elementwise product of two Gram
    matrices. Its Cholesky rows are nested, so the projected factor of a smaller
    rank is a leading block. That makes the fit error of every rank available
    while points are still being added.
    """
    n_aux, n_o, n_v = b_ov.shape
    n_points = x_vir.shape[1]
    max_rank = _max_rank(config, n_o + n_v, n_points)
    diagonal = (np.sum(x_occ**2, axis=0) + np.sum(x_vir**2, axis=0)) * np.sum(x_vir**2, axis=0)
    floor = _PIVOT_TOL * float(np.max(diagonal))
    if not floor > 0.0:
        msg = "collocation values vanish at every candidate point"
        raise ValueError(msg)

    norms = np.stack([np.linalg.norm(b.reshape(n_aux, -1), axis=1) for b in (b_ov, b_vv)])
    total = float(np.sum(norms**2))
    allowed = config.fit_tolerance**2 * total
    rows = np.zeros((n_points, max_rank), dtype=np.float64)
    projected = np.empty((max_rank, n_aux), dtype=np.float64)
    pivots: list[int] = []
    rank, missing = 0, total
    while rank < max_rank and missing > allowed:
        for k in range(rank, min(max_rank, rank + _FIT_BLOCK)):
            p = int(np.argmax(diagonal))
            if diagonal[p] <= floor:
                break
            column = (x_occ.T @ x_occ[:, p] + x_vir.T @ x_vir[:, p]) * (x_vir.T @ x_vir[:, p])
            column -= rows[:, :k] @ rows[p, :k]
            column /= np.sqrt(diagonal[p])
            rows[:, k] = column
            diagonal -= column**2
            np.maximum(diagonal, 0.0, out=diagonal)
            diagonal[p] = 0.0
            pivots.append(p)
        added = pivots[rank:]
        if not added:
            break
        # Project the factors on the new points and remove the part already described.
        right = x_vir[:, added]
        overlap = np.einsum(
            "Pkm,km->mP", (b_ov.reshape(-1, n_v) @ right).reshape(n_aux, n_o, -1), x_occ[:, added]
        )
        overlap += np.einsum(
            "Pam,am->mP", (b_vv.reshape(-1, n_v) @ right).reshape(n_aux, n_v, -1), right
        )
        stop = rank + len(added)
        overlap -= rows[added, :rank] @ projected[:rank]
        projected[rank:stop] = scipy.linalg.solve_triangular(
            rows[added, rank:stop], overlap, lower=True, check_finite=False
        )
        gains = np.cumsum(np.sum(projected[rank:stop] ** 2, axis=1))
        enough = np.flatnonzero(missing - gains <= allowed)
        stop = rank + int(enough[0]) + 1 if enough.size else stop
        missing -= float(gains[stop - rank - 1])
        rank = stop

    if rank == 0:
        # Both blocks are zero. Any single point represents them exactly.
        pivots, rank = [int(np.argmax(diagonal))], 1
        weights = np.zeros((1, n_aux), dtype=np.float64)
    else:
        weights = scipy.linalg.solve_triangular(
            rows[pivots[:rank], :rank], projected[:rank], lower=True, trans=1, check_finite=False
        )
    chosen = pivots[:rank]
    del rows, projected, diagonal
    left_o = np.ascontiguousarray(x_occ[:, chosen])
    left_v = np.ascontiguousarray(x_vir[:, chosen])
    # Measure the error from the factors themselves. The running estimate above
    # loses its digits when the points are nearly dependent.
    errors = np.empty_like(norms)
    for p in range(n_aux):
        errors[0, p] = np.linalg.norm(b_ov[p] - (left_o * weights[:, p]) @ left_v.T)
        errors[1, p] = np.linalg.norm(b_vv[p] - (left_v * weights[:, p]) @ left_v.T)
    core = weights @ weights.T
    return THCLadderFactors(left_o, left_v, 0.5 * (core + core.T), norms, errors)


def build_thc_ladder_factors(
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    x_occ: np.ndarray,
    x_vir: np.ndarray,
    *,
    config: THCLadderConfig | None = None,
) -> THCLadderFactors:
    """Fit undressed three-center factors on values of the orbitals at candidate points.

    The fit stops at ``config.fit_tolerance`` or at the point limit, whichever
    comes first. Read `THCLadderFactors.fit_error` before using the result.

    Args:
        b_ov: Occupied-virtual factor of shape ``(n_aux, n_occ, n_virt)``.
        b_vv: Virtual-virtual factor of shape ``(n_aux, n_virt, n_virt)``,
            symmetric in the virtual pair.
        x_occ: Occupied orbital values of shape ``(n_occ, n_points)``. Each point
            may carry any common scale, which the fit absorbs.
        x_vir: Virtual orbital values of shape ``(n_virt, n_points)``.
        config: Optional `THCLadderConfig`. Its grid settings are not used here.

    Returns:
        Read-only `THCLadderFactors` with the measured fit error.

    Raises:
        MemoryError: If the fit does not fit in the shared memory budget.
        ValueError: If an array has an invalid shape or value, or all orbitals
            vanish at every candidate point.
    """
    cfg = THCLadderConfig() if config is None else config
    if not isinstance(cfg, THCLadderConfig):
        msg = f"config must be a THCLadderConfig, got {type(cfg).__name__}"
        raise ValueError(msg)
    arrays = [
        _as_real_array(value, name)
        for value, name in ((b_ov, "b_ov"), (b_vv, "b_vv"), (x_occ, "x_occ"), (x_vir, "x_vir"))
    ]
    b_ov, b_vv, x_occ, x_vir = arrays
    if b_ov.ndim != 3 or x_vir.ndim != 2 or min(b_ov.shape + x_vir.shape) < 1:
        msg = f"b_ov and x_vir must be non-empty, got shapes {b_ov.shape} and {x_vir.shape}"
        raise ValueError(msg)
    n_aux, n_o, n_v = b_ov.shape
    n_points = x_vir.shape[1]
    expected = ((n_aux, n_o, n_v), (n_aux, n_v, n_v), (n_o, n_points), (n_v, n_points))
    if tuple(a.shape for a in arrays) != expected:
        msg = f"factor and collocation shapes must be {expected}, got {[a.shape for a in arrays]}"
        raise ValueError(msg)
    rank = _max_rank(cfg, n_o + n_v, n_points)
    fit = _fit_bytes(n_aux, n_o, n_v, n_points, rank)
    _admission.admit(
        additional_bytes=_conversion_bytes(*arrays) + max(fit, 8 * b_vv.size, 16 * n_v**2)
    )
    b_ov, b_vv, x_occ, x_vir = (np.ascontiguousarray(a, dtype=np.float64) for a in arrays)
    if not all(np.all(np.isfinite(a)) for a in (b_ov, b_vv, x_occ, x_vir)):
        msg = "factor and collocation arrays must contain only finite values"
        raise ValueError(msg)
    scale = float(np.max(np.abs(b_vv)))
    if max(float(np.max(np.abs(b - b.T))) for b in b_vv) > 1e-10 * scale:
        msg = "b_vv must be the undressed factor, symmetric in its virtual pair"
        raise ValueError(msg)
    return _fit_factors(b_ov, b_vv, x_occ, x_vir, cfg)


def _apply_ladder(factors: THCLadderFactors, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Contract one occupied pair at a time, so scratch does not grow with their number."""
    right = factors.x_vir
    left = right - t1.T @ factors.x_occ
    out = np.empty_like(t2)
    for i in range(t2.shape[0]):
        for j in range(i, t2.shape[0]):
            points = (right.T @ t2[i, j]) @ right
            points *= factors.core
            pair = (left @ points) @ left.T
            out[i, j] = pair
            if j > i:
                out[j, i] = pair.T
    return out


def contract_thc_ladder(
    factors: THCLadderFactors, t1: np.ndarray, t2: np.ndarray
) -> np.ndarray:
    """Approximate the ``T1``-dressed four-virtual ladder without the exact factors.

    Evaluates ``sum_{P,c,d} Bb[P,a,c] Bb[P,b,d] t2[i,j,c,d]`` for the fitted
    factors. The cost per occupied pair grows as ``rank^2 * n_virt``. Nothing here
    checks the result against the exact contraction.

    Args:
        factors: Output of `build_thc_ladder_factors`.
        t1: Singles amplitudes of shape ``(n_occ, n_virt)`` that dress the factors.
        t2: Doubles amplitudes of shape ``(n_occ, n_occ, n_virt, n_virt)`` with
            ``t2[i,j,a,b] == t2[j,i,b,a]``.

    Returns:
        Array of the shape of ``t2`` in Hartree.

    Raises:
        MemoryError: If the contraction does not fit in the shared memory budget.
        ValueError: If an input has an invalid type, shape, value or pair symmetry.
    """
    if not isinstance(factors, THCLadderFactors):
        msg = f"factors must be THCLadderFactors, got {type(factors).__name__}"
        raise ValueError(msg)
    workspace = _apply_bytes(factors.x_occ.shape[0], factors.x_vir.shape[0], factors.rank)
    t1, t2 = _checked_amplitudes(factors, t1, t2, workspace=workspace)
    result = _apply_ladder(factors, t1, t2)
    if not np.isfinite(result).all():
        raise ValueError("THC ladder contraction produced non-finite values")
    return result


class _LadderAbandoned(Exception):
    """Leave the CCSD solver because the hypercontracted ladder does not help."""

    def __init__(self, reason: Literal["rejected", "stalled"]) -> None:
        super().__init__(reason)
        self.reason: Literal["rejected", "stalled"] = reason


class _CorrectedLadder:
    """Ladder for the CCSD solver: hypercontracted, plus its last measured error.

    Between exact checks the residual uses ``THC(t) + defect``, where ``defect`` is
    the exact minus the hypercontracted ladder at the last check. The remaining
    error is that of the change in amplitudes since then, so it shrinks as the
    solution converges. The solver may only stop after `settle` returned true.
    """

    def __init__(self, ao_values: np.ndarray, config: THCLadderConfig) -> None:
        self.config = config
        self.candidate_points = int(ao_values.shape[0])
        self.approximate = self.exact = self.rank = 0
        self.fit_error = self.relative_defect = 0.0
        self._arrays: dict[str, np.ndarray] = {"ao": ao_values}
        self._factors: THCLadderFactors | None = None
        self._unchecked = 0
        self._checked_residual = np.inf
        self._expected_error = np.inf

    def workspace_bytes(self, n_aux: int, n_o: int, n_v: int) -> tuple[int, int]:
        """Return the fit's peak and what the iterations hold beyond the exact solver."""
        rank = _max_rank(self.config, n_o + n_v, self.candidate_points)
        collocation = 8 * (n_o + n_v) * self.candidate_points
        fit = collocation + _fit_bytes(n_aux, n_o, n_v, self.candidate_points, rank)
        # The stored defect and the ladder under test, beside the factors.
        held = 8 * (2 * (n_o * n_v) ** 2 + (n_o + n_v) * rank + rank**2)
        return fit, held + _apply_bytes(n_o, n_v, rank)

    def prepare(
        self, c_occ: np.ndarray, c_vir: np.ndarray, b_ov: np.ndarray, b_vv: np.ndarray
    ) -> None:
        """Fit the factors of this calculation and release the candidate values."""
        values = self._arrays.pop("ao")
        x_occ = np.ascontiguousarray((values @ c_occ).T)
        x_vir = np.ascontiguousarray((values @ c_vir).T)
        del values
        self._factors = _fit_factors(b_ov, b_vv, x_occ, x_vir, self.config)
        self.rank, self.fit_error = self._factors.rank, self._factors.fit_error

    def __call__(self, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        """Return the corrected approximation and keep it for a possible check."""
        assert self._factors is not None
        self.approximate += 1
        ladder = _apply_ladder(self._factors, t1, t2)
        if "defect" in self._arrays:
            ladder += self._arrays["defect"]
        self._arrays["ladder"] = ladder
        return ladder

    def settle(
        self,
        r1: np.ndarray,
        r2: np.ndarray,
        t1: np.ndarray,
        t2: np.ndarray,
        b_ov: np.ndarray,
        b_vv: np.ndarray,
        *,
        tolerance: float,
        energy_settled: bool = False,
        final: bool = False,
    ) -> bool:
        """Make ``r2`` exact when the approximation no longer resolves the residual.

        Returns whether ``r2`` now contains the exact ladder. Raises
        `_LadderAbandoned` when a check shows that the approximation does not help.
        """
        approximate = self._arrays.pop("ladder")
        size = _largest(r1, r2)
        first = "defect" not in self._arrays
        finished = energy_settled and size <= tolerance
        self._unchecked += 1
        overdue = self._unchecked >= _MAX_UNCHECKED
        if not (first or final or finished or overdue or size <= self._expected_error):
            return False

        self._unchecked = 0
        self.exact += 1
        change = _contract_vvvv_ladder(b_vv - np.matmul(t1.T, b_ov), t2)
        scale = _largest(change)
        change -= approximate
        jump = _largest(change)
        _require_finite(scale, jump)
        r2 += change
        size = _largest(r1, r2)
        _require_finite(size)
        if first:
            ratio = self.relative_defect = jump / scale if scale > 0.0 else 0.0
            if not ratio <= self.config.max_relative_defect:
                raise _LadderAbandoned("rejected")
            self._arrays["defect"] = change
        else:
            previous = self._checked_residual
            if not size <= max(tolerance, _MIN_PROGRESS * previous):
                raise _LadderAbandoned("stalled")
            ratio = jump / previous if previous > 0.0 else 0.0
            self._arrays["defect"] += change
        self._checked_residual = size
        # The next error is about this ratio times the correction still to come.
        self._expected_error = ratio * size
        return True

    def release(self) -> None:
        """Drop every array before a later stage, such as triples, claims the memory."""
        self._factors = None
        self._arrays.clear()


def _require_finite(*values: float) -> None:
    """Raise on NaN, which a later comparison would mistake for a poor fit."""
    if not np.all(np.isfinite(values)):
        msg = "RI-CCSD ladder check found non-finite values"
        raise ValueError(msg)


def _largest(*arrays: np.ndarray) -> float:
    """Return the largest magnitude, or NaN if any array contains one."""
    return float(np.max([np.max(np.abs(array)) for array in arrays]))


def run_riccsd_thc(
    rhf: RHFResult,
    integrals: RIIntegrals,
    *,
    system: MolecularSystem,
    basis: BasisSet,
    config: RICCSDConfig | None = None,
    thc: THCLadderConfig | None = None,
) -> THCRICCSDResult:
    """Run RI-CCSD or RI-CCSD(T) with a hypercontracted ladder and exact checks.

    Solves the same equations as `run_riccsd` to the same residual tolerance.
    The approximation carries the iterations. The exact contraction measures its
    error at the start, whenever that error would limit progress, and before
    convergence is declared. If this attempt is rejected, stalls or runs out of
    iterations, the function discards it and returns the result of `run_riccsd`.
    It can therefore take longer than `run_riccsd`, most likely for stretched bonds.
    Invalid inputs, non-finite values and refused memory raise an error instead.
    As with `run_riccsd`, check ``converged`` on the returned result.

    This route is experimental. It needs the orbital basis to place the fit
    points, uses float64 on the CPU, and holds more memory than `run_riccsd`.

    Args:
        rhf: Converged closed-shell `RHFResult`.
        integrals: `RIIntegrals` of the same molecule and basis.
        system: Molecule of ``rhf``.
        basis: Orbital `BasisSet` of ``rhf``.
        config: Optional `RICCSDConfig`, as for `run_riccsd`.
        thc: Optional `THCLadderConfig`.

    Returns:
        `THCRICCSDResult` holding the CCSD result and the ladder report.

    Raises:
        RICCSDTriplesAdmissionError: If triples stop after CCSD converged.
        MemoryError: If the forecast exceeds the shared memory budget.
        ValueError: If the inputs do not describe one molecule and basis, a
            calculation produces non-finite values, or any other condition of
            `run_riccsd` fails.
    """
    settings = THCLadderConfig() if thc is None else thc
    if not isinstance(settings, THCLadderConfig):
        msg = f"thc must be a THCLadderConfig, got {type(settings).__name__}"
        raise ValueError(msg)
    for value, kind, name in (
        (integrals, RIIntegrals, "integrals"),
        (system, MolecularSystem, "system"),
        (basis, BasisSet, "basis"),
    ):
        if not isinstance(value, kind):
            msg = f"{name} must be a {kind.__name__}, got {type(value).__name__}"
            raise ValueError(msg)
    if basis.n_ao != integrals.n_ao:
        msg = f"basis has {basis.n_ao} functions but integrals have {integrals.n_ao}"
        raise ValueError(msg)
    validate_integrals_identity(integrals, system=system, basis=basis, check_embedding=False)

    # Bound the unpruned angular product, radial shell arrays, Becke scratch
    # and pair distances before the first quadrature point is built.
    atoms = system.n_atoms
    points = 2 * (settings.angular_degree // 2 + 1) ** 2 * settings.n_radial
    grid_bytes = 256 * atoms * points + 96 * atoms**2 + 512 * settings.n_radial
    becke = 8 * points * (4 * atoms + 3)
    _admission.admit(additional_bytes=grid_bytes + becke)
    grid = build_molecular_grid(
        system, n_radial=settings.n_radial, angular_degree=settings.angular_degree
    )
    _admission.admit(additional_bytes=3 * 8 * grid.n_grid * basis.n_ao)
    values = eval_ao_on_grid(basis, grid.coords_bohr, deriv=0)
    # A quarter power on every orbital puts the square root of the weight on each pair.
    values *= grid.weights[:, None] ** 0.25
    ladder = _CorrectedLadder(values, settings)
    del values, grid
    fallback: Literal["rejected", "stalled", "unconverged"] | None = None
    result: RICCSDResult | None = None
    try:
        result = _solve_riccsd(rhf, integrals, system=system, config=config, ladder=ladder)
    except _LadderAbandoned as stop:
        fallback = stop.reason
    if result is not None and not result.converged:
        fallback, result = "unconverged", None
    if result is None:
        # Leaving the handler freed the arrays of the first attempt.
        ladder.release()
        result = run_riccsd(rhf, integrals, system=system, config=config)
    if ladder.approximate == 0:
        return THCRICCSDResult(ccsd=result, ladder=None)
    report = THCLadderReport(
        candidate_points=ladder.candidate_points,
        rank=ladder.rank,
        fit_error=ladder.fit_error,
        relative_defect=ladder.relative_defect,
        approximate_ladders=ladder.approximate,
        exact_ladders=ladder.exact,
        fallback=fallback,
    )
    return THCRICCSDResult(ccsd=result, ladder=report)
