"""Full and selected configuration interaction in a small fixed orbital space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._active_space_integrals import ActiveSpaceHamiltonian, _scalar, build_ri_active_space
from ._active_space_operators import _readonly
from .excited import _require_pos_int, davidson_eigensolver

__all__ = [
    "ActiveSpaceHamiltonian",
    "ActiveSpaceResult",
    "build_ri_active_space",
    "run_active_space_ci",
    "run_selected_ci",
]

_MIN_EXTERNAL_GAP = 1e-10


@dataclass(frozen=True, eq=False)
class ActiveSpaceResult:
    """One normalized fixed-spin-projection variational state on the CPU.

    Attributes:
        total_energy: Variational energy including the Hamiltonian constant, in Hartree.
        coefficients: Real amplitudes on the retained determinants, in index order.
        determinant_indices: Flat indices in the full alpha-major, beta-minor basis.
        determinants: Two integer masks per retained determinant, alpha then beta.
            Bit p denotes active orbital p, regardless of the original MO label.
        dimension: Full determinant count before selection.
        residual_norm: Norm of the fresh residual in the solved subspace, in Hartree.
        full_residual_norm: Norm of the same residual including external determinants.
        rdm1: Spin-summed active density D[p,q] = <E_pq> for the spin-free
            generator E_pq that moves one electron from q to p.
        rdm2: Active density G[p,q,r,s] = <E_pq E_rs> - delta_qr D[p,s].
            Its contraction with the chemists' integrals carries a factor of 1/2.
        spin_squared: Expectation of S² in units of hbar². Fixed spin counts
            constrain S_z and do not impose a pure total spin.
        pt2_correction: External Epstein-Nesbet energy in Hartree, zero for
            the full space and None if a denominator is unsafe.
        min_external_gap: Smallest external diagonal minus the variational
            energy in Hartree, or None for the full space.
        history: (determinant count, variational energy) after each eigensolve.
        matvec_count: Number of Hamiltonian applications including fresh residuals.
    """

    total_energy: float
    coefficients: np.ndarray
    determinant_indices: np.ndarray
    determinants: np.ndarray
    dimension: int
    residual_norm: float
    full_residual_norm: float
    rdm1: np.ndarray
    rdm2: np.ndarray
    spin_squared: float
    pt2_correction: float | None
    min_external_gap: float | None
    history: tuple[tuple[int, float], ...]
    matvec_count: int

    @property
    def corrected_energy(self) -> float | None:
        """Return the separate, nonvariational energy estimate when available."""
        return None if self.pt2_correction is None else self.total_energy + self.pt2_correction


def _external_space(
    diagonal: np.ndarray, indices: np.ndarray, energy: float, residual: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    outside = np.ones(len(diagonal), dtype=bool)
    outside[indices] = False
    ids = np.flatnonzero(outside)
    gaps = diagonal[ids] - energy
    safe = gaps > _MIN_EXTERNAL_GAP
    # Resolve intruders variationally before ranking ordinary EN contributions.
    # Never use a regularized or omitted near-pole term in the reported PT2.
    importance = np.abs(residual[ids])
    importance[safe] *= importance[safe] / gaps[safe]
    if not np.isfinite(importance).all() or not np.isfinite(gaps).all():
        raise FloatingPointError("nonfinite external CI contribution")
    order = np.lexsort((ids, gaps, -importance, safe))
    return ids[order], gaps, importance


def _solve(
    hamiltonian: ActiveSpaceHamiltonian,
    max_determinants: int | None,
    residual_tol: float,
    max_iterations: int,
) -> ActiveSpaceResult:
    if not isinstance(hamiltonian, ActiveSpaceHamiltonian):
        raise ValueError("supply an ActiveSpaceHamiltonian")
    tol = _scalar(residual_tol, "residual_tol")
    if tol <= 0:
        raise ValueError("residual_tol must be positive")
    iterations = _require_pos_int(max_iterations, "max_iterations")
    space = hamiltonian._space
    limit = space.size if max_determinants is None else min(space.size, max_determinants)
    space.admit(solve_size=limit)
    diagonal = space.diagonal
    indices = np.arange(space.size) if limit == space.size else np.array([np.argmin(diagonal)])
    history: list[tuple[int, float]] = []
    calls = 0

    def apply(c: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return space.apply(c)

    def project(v: np.ndarray) -> np.ndarray:
        if len(indices) == space.size:
            return apply(v)
        c = np.zeros(space.size)
        c[indices] = v
        return apply(c)[indices]

    while True:
        _, vectors, converged, _ = davidson_eigensolver(
            project, diagonal[indices], 1, tol=tol, max_iter=iterations
        )
        if not converged:
            raise RuntimeError(f"CI eigensolver did not converge on {len(indices)} determinants")
        vector = vectors[:, 0]
        c = np.zeros(space.size)
        c[indices] = vector / np.linalg.norm(vector)
        if c[np.argmax(np.abs(c))] < 0:
            c *= -1
        action = apply(c)
        # Shift out the constant throughout the solve, residual and EN gaps.
        energy = float(c @ action)
        residual = action - energy * c
        norm = float(np.linalg.norm(residual[indices]))
        full_norm = float(np.linalg.norm(residual))
        total = energy + hamiltonian.constant_energy
        if not np.isfinite([norm, full_norm, total]).all() or norm > tol:
            raise RuntimeError(f"CI residual {norm:.3e} Ha exceeds tolerance or is nonfinite")
        if history and total > history[-1][1] + max(tol, 1e-12):
            raise RuntimeError("nested CI variational energy increased")
        history.append((len(indices), total))
        outside, gaps, importance = _external_space(diagonal, indices, energy, residual)
        if len(indices) == limit:
            break
        add = min(len(indices), limit - len(indices))
        indices = np.sort(np.concatenate((indices, outside[:add])))

    min_gap = float(gaps.min()) if gaps.size else None
    pt2 = None if min_gap is not None and min_gap <= _MIN_EXTERNAL_GAP else -float(importance.sum())
    if pt2 is not None and not np.isfinite(total + pt2):
        raise FloatingPointError("nonfinite perturbative CI energy")

    # Retain the full intermediate space in the density product even for
    # selected CI. Projecting between the generators would omit valid terms.
    one, two = space.densities(c)
    n = hamiltonian.n_alpha + hamiltonian.n_beta
    s2 = n * (4 - n) / 4 - 0.5 * float(np.einsum("pqqp->", two))
    reconstructed = np.sum(hamiltonian.one_body * one) + 0.5 * np.sum(hamiltonian.two_body * two)
    if not (
        abs(float(np.trace(one)) - n) <= 1e-9
        and np.isfinite(s2)
        and abs(reconstructed - energy) <= 1e-10 * max(1.0, abs(energy))
    ):
        raise RuntimeError("CI densities did not recover the electron count and energy")
    alpha, beta = np.divmod(indices, len(space.beta))
    masks = np.column_stack((space.alpha[alpha], space.beta[beta]))
    return ActiveSpaceResult(
        total_energy=total,
        coefficients=_readonly(c[indices]),
        determinant_indices=_readonly(indices),
        determinants=_readonly(masks),
        dimension=space.size,
        residual_norm=norm,
        full_residual_norm=full_norm,
        rdm1=_readonly(one),
        rdm2=_readonly(two),
        spin_squared=s2,
        pt2_correction=pt2,
        min_external_gap=min_gap,
        history=tuple(history),
        matvec_count=calls,
    )


def run_active_space_ci(
    hamiltonian: ActiveSpaceHamiltonian,
    *,
    residual_tol: float = 1e-9,
    max_iterations: int = 200,
) -> ActiveSpaceResult:
    """Solve for the lowest state in the full fixed-spin-projection determinant space.

    The operator uses sparse spin-string links and dense orbital-pair contractions.
    The shared Davidson solver directly diagonalizes sectors of at most 64 states.

    Args:
        hamiltonian: Real fixed-orbital Hamiltonian.
        residual_tol: Maximum Euclidean eigenpair residual in Hartree.
        max_iterations: Positive Davidson iteration limit.

    Returns:
        A converged variational state in the declared active space.

    Raises:
        ValueError: For invalid inputs.
        RuntimeError: If convergence or a final check fails.
        MemoryError: If shared admission refuses the solve.
    """
    return _solve(hamiltonian, None, residual_tol, max_iterations)


def run_selected_ci(
    hamiltonian: ActiveSpaceHamiltonian,
    *,
    max_determinants: int,
    residual_tol: float = 1e-9,
    max_iterations: int = 200,
) -> ActiveSpaceResult:
    """Grow a reproducible variational subspace and estimate the external energy.

    Start at the lowest diagonal and double the retained count up to the cap.
    Prefer external diagonals at or below E + 1e-10 Ha, then rank by absolute
    Epstein-Nesbet contribution. Use diagonal then determinant index for ties.
    Withhold the entire correction while any such intruder remains. This small
    reference still scans the complete sector and does not remove its size limit.

    Args:
        hamiltonian: Real fixed-orbital Hamiltonian.
        max_determinants: Positive variational cap. At or above the full
            dimension this delegates directly to the full-space solve.
        residual_tol: Convergence criterion in Hartree inside each retained space.
        max_iterations: Positive Davidson iteration limit per selection round.

    Returns:
        Variational state with a separate optional second-order energy. The
        external residual and spin diagnostic remain properties of the
        uncorrected state.

    Raises:
        ValueError: For invalid inputs.
        RuntimeError: If a projected solve or final check fails.
        MemoryError: If shared admission refuses the workspace.
    """
    limit = _require_pos_int(max_determinants, "max_determinants")
    return _solve(hamiltonian, limit, residual_tol, max_iterations)
