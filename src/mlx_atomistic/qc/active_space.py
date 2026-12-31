"""Full and selected configuration interaction in a fixed orbital space."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._active_space_integrals import ActiveSpaceHamiltonian, _scalar, build_ri_active_space
from ._active_space_operators import _DeterminantSpace, _readonly
from ._active_space_selected import (
    _admit_selected,
    _densities,
    _determinant_labels,
    _diagonal,
    _initial_keys,
    _SelectedSpace,
)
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
        pt2_correction: Epstein-Nesbet contribution of directly coupled external
            determinants in Hartree. Zero for an empty neighborhood and None
            if any included denominator is unsafe.
        min_external_gap: Smallest directly coupled external diagonal minus the
            variational energy in Hartree, or None for an empty neighborhood.
        history: (determinant count, variational energy) after each eigensolve.
        matvec_count: Number of Hamiltonian applications including fresh residuals.
        connected_external_count: Number of unique external determinants with a
            nonzero matrix element to at least one retained determinant.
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
    connected_external_count: int = 0

    @property
    def corrected_energy(self) -> float | None:
        """Return the separate, nonvariational energy estimate when available."""
        return None if self.pt2_correction is None else self.total_energy + self.pt2_correction


def _lowest(
    space: _DeterminantSpace | _SelectedSpace, tol: float, iterations: int
) -> tuple[np.ndarray, float, float, int]:
    """Solve in exactly the supplied basis and reapply its electronic operator."""
    calls = 0

    def apply(c: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return space.apply(c)

    _, vectors, converged, _ = davidson_eigensolver(
        apply, space.diagonal, 1, tol=tol, max_iter=iterations
    )
    if not converged:
        raise RuntimeError(f"CI eigensolver did not converge on {len(space.diagonal)} determinants")
    vector = vectors[:, 0]
    length = np.linalg.norm(vector)
    if not 0 < length < np.inf:
        raise RuntimeError("invalid CI eigenvector")
    c = vector / length
    if c[np.argmax(np.abs(c))] < 0:
        c *= -1
    action = apply(c)
    energy = float(c @ action)
    norm = float(np.linalg.norm(action - energy * c))
    if not np.isfinite(norm) or norm > tol:
        raise RuntimeError(f"CI residual {norm:.3e} Ha exceeds tolerance or is nonfinite")
    return c, energy, norm, calls


def _external_space(
    h: ActiveSpaceHamiltonian, space: _SelectedSpace, energy: float, c: np.ndarray, add: int
) -> tuple[np.ndarray, float, float | None, float | None, int]:
    """Accumulate every signed connection before taking a norm or ranking a term."""
    outside, coupling = space.external_action(c)
    external_norm = float(np.linalg.norm(coupling))
    gaps = _diagonal(h, outside) - energy
    safe = gaps > _MIN_EXTERNAL_GAP
    importance = np.abs(coupling)
    importance[safe] *= importance[safe] / gaps[safe]
    if not (
        np.isfinite(external_norm) and np.isfinite(importance).all() and np.isfinite(gaps).all()
    ):
        raise FloatingPointError("nonfinite external CI contribution")
    if add:
        # Put intruders first, then descending importance, diagonal and index.
        order = np.lexsort((outside, gaps, -importance, safe))
        chosen = outside[order[:add]]
    else:
        chosen = outside[:0]
    minimum = float(gaps.min()) if len(gaps) else None
    pt2 = -float(importance.sum()) if safe.all() else None
    return chosen, external_norm, minimum, pt2, len(outside)


def _solve(
    hamiltonian: ActiveSpaceHamiltonian,
    max_determinants: int | None,
    residual_tol: float,
    max_iterations: int,
    initial: Sequence[Sequence[int]] | None = None,
) -> ActiveSpaceResult:
    if not isinstance(hamiltonian, ActiveSpaceHamiltonian):
        raise ValueError("supply an ActiveSpaceHamiltonian")
    tol = _scalar(residual_tol, "residual_tol")
    if tol <= 0:
        raise ValueError("residual_tol must be positive")
    iterations = _require_pos_int(max_iterations, "max_iterations")
    size = hamiltonian.dimension
    history: list[tuple[int, float]] = []
    if max_determinants is None or max_determinants >= size:
        full = hamiltonian._space
        full.admit(solve_size=size)
        if initial is not None:
            _initial_keys(hamiltonian, size, initial)
        c, energy, norm, calls = _lowest(full, tol, iterations)
        total = energy + hamiltonian.constant_energy
        history.append((size, total))
        indices = np.arange(size)
        alpha, beta = np.divmod(indices, len(full.beta))
        masks = np.column_stack((full.alpha[alpha], full.beta[beta]))
        full_norm, min_gap, pt2, external_count = norm, None, 0.0, 0
        one, two = full.densities(c)
    else:
        _admit_selected(hamiltonian, max_determinants)
        keys, _ = _initial_keys(hamiltonian, max_determinants, initial)
        calls = 0
        while True:
            space = _SelectedSpace(hamiltonian, keys)
            c, energy, norm, actions = _lowest(space, tol, iterations)
            calls += actions
            total = energy + hamiltonian.constant_energy
            if history and total > history[-1][1] + max(tol, 1e-12):
                raise RuntimeError("nested CI variational energy increased")
            history.append((len(keys), total))
            add = min(len(keys), max_determinants - len(keys))
            new, outside_norm, min_gap, pt2, external_count = _external_space(
                hamiltonian, space, energy, c, add
            )
            del space
            if not len(new):
                break
            keys = np.sort(np.concatenate((keys, new)))
        full_norm = float(np.hypot(norm, outside_norm))
        indices, masks = _determinant_labels(hamiltonian, keys)
        one, two = _densities(hamiltonian, keys, c)

    if not np.isfinite([total, full_norm]).all():
        raise FloatingPointError("nonfinite CI energy or residual")
    if pt2 is not None and not np.isfinite(total + pt2):
        raise FloatingPointError("nonfinite perturbative CI energy")
    n = hamiltonian.n_alpha + hamiltonian.n_beta
    s2 = n * (4 - n) / 4 - 0.5 * float(np.einsum("pqqp->", two))
    reconstructed = np.sum(hamiltonian.one_body * one) + 0.5 * np.sum(hamiltonian.two_body * two)
    if not (
        abs(float(np.trace(one)) - n) <= 1e-9
        and np.isfinite(s2)
        and abs(reconstructed - energy) <= 1e-10 * max(1.0, abs(energy))
    ):
        raise RuntimeError("CI densities did not recover the electron count and energy")
    return ActiveSpaceResult(
        total_energy=total,
        coefficients=_readonly(c),
        determinant_indices=_readonly(indices),
        determinants=_readonly(masks),
        dimension=size,
        residual_norm=norm,
        full_residual_norm=full_norm,
        rdm1=_readonly(one),
        rdm2=_readonly(two),
        spin_squared=s2,
        pt2_correction=pt2,
        min_external_gap=min_gap,
        history=tuple(history),
        matvec_count=calls,
        connected_external_count=external_count,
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
    initial_determinants: Sequence[Sequence[int]] | None = None,
    residual_tol: float = 1e-9,
    max_iterations: int = 200,
) -> ActiveSpaceResult:
    """Grow a reproducible variational subspace and estimate the external energy.

    Grow from the supplied determinants through nonzero single and double
    couplings, up to twice the current count each round. Prefer directly
    coupled external diagonals at or below E + 1e-10 Ha, then rank by absolute
    Epstein-Nesbet contribution. Use diagonal then determinant index for ties.
    Withhold the correction while any such intruder remains. The full residual
    is exact for this Hamiltonian, but no search for disconnected lower states
    or global minimum diagonal is performed.

    Args:
        hamiltonian: Real fixed-orbital Hamiltonian.
        max_determinants: Positive variational cap. At or above the full
            dimension this delegates directly to the full-space solve.
        initial_determinants: Optional distinct (alpha, beta) mask pairs in
            active column order. Defaults to the first n_alpha and n_beta
            columns occupied. Include seeds in different symmetry sectors to
            explore disconnected states. A full solve uses every determinant.
        residual_tol: Convergence criterion in Hartree inside each retained space.
        max_iterations: Positive Davidson iteration limit per selection round.

    Returns:
        Variational state with a separate optional second-order energy. The
        external residual and spin diagnostic remain properties of the
        uncorrected state.

    Raises:
        ValueError: For invalid inputs or an oversized neighbor forecast.
        RuntimeError: If a projected solve or final check fails.
        MemoryError: If shared admission refuses the workspace.
    """
    limit = _require_pos_int(max_determinants, "max_determinants")
    return _solve(hamiltonian, limit, residual_tol, max_iterations, initial_determinants)
