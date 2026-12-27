"""Checks that caller-supplied SCF and excited-state results fit the current inputs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

_AMPLITUDE_ORTHONORMALITY_TOL: float = 1e-6
# Limits for supplied results, as (float64, FP32) pairs in Hartree or radians. They sit well
# above converged solver output. An edit just inside a float64 limit can still change forces by
# a few 1e-5 Hartree/bohr, and one inside an FP32 limit by up to 3e-4.
_SUPPLIED_DENSITY_TOL: float = 1e-8
_SUPPLIED_FOCK_TOL: tuple[float, float] = (3e-5, 1e-4)
_SUPPLIED_ROOT_ENERGY_TOL: tuple[float, float] = (1e-6, 5e-5)
_SUPPLIED_ROOT_MIXING_TOL: tuple[float, float] = (1e-5, 3e-4)
_SUPPLIED_ROOT_RESIDUAL_RANGE: tuple[tuple[float, float], tuple[float, float]] = (
    (1e-6, 1e-4),
    (1e-4, 1e-3),
)
_FOCK_RESIDUAL_ADVICE: str = (
    "Pass the point charges and integrals that the SCF used. A Kohn-Sham result also needs its "
    "grid and functional, and its config if that changed density_floor. If the inputs already "
    "match, rerun the SCF with tighter thresholds"
)


def validate_supplied_scf(
    result: Any,
    build_fock: Callable[[np.ndarray], np.ndarray],
    name: str,
    *,
    is_fp32: bool,
) -> None:
    """Require a supplied closed-shell SCF result to be self-consistent on the current inputs.

    ``build_fock`` maps an AO density to the float64 Fock matrix for the current
    inputs. The matrix built from the occupied orbitals must reproduce the stored Fock
    matrix, orbitals, and orbital energies. For KS results this also detects another
    quadrature or functional definition behind the same grid label, point count, and
    functional name.
    """

    c_mo = result.mo_coefficients
    c_occ = c_mo[:, : result.n_occ]
    density = np.ascontiguousarray(2.0 * (c_occ @ c_occ.T), dtype=np.float64)
    validate_supplied_density(density, result.density_matrix, name)
    validate_supplied_fock(
        c_mo,
        result.orbital_energies,
        build_fock(density),
        result.fock_matrix,
        name,
        is_fp32=is_fp32,
    )


def validate_supplied_density(density: np.ndarray, stored: np.ndarray, name: str) -> None:
    """Check a closed-shell or single-spin density against the occupied orbitals."""

    if np.shape(stored) != density.shape:
        raise ValueError(f"{name}.density_matrix must have shape {density.shape}")
    density_err = float(np.max(np.abs(density - stored)))
    if not density_err <= _SUPPLIED_DENSITY_TOL:
        msg = (
            f"{name}.density_matrix does not match its occupied orbitals "
            f"(max error {density_err:.3e}). Pass the result as returned by the SCF solver"
        )
        raise ValueError(msg)


def validate_supplied_fock(
    c_mo: np.ndarray,
    energies: np.ndarray,
    fock: np.ndarray,
    stored_fock: np.ndarray,
    name: str,
    *,
    is_fp32: bool,
    semicanonical_blocks: tuple[int, int] | None = None,
    tol: float | None = None,
) -> None:
    """Check a complete MO space and its stored AO Fock matrix against the rebuilt Fock.

    ``tol`` replaces the default limit in Hartree for a caller that needs a tighter one.
    """

    fock_mo = c_mo.T @ fock @ c_mo
    diagonal = np.diag_indices_from(fock_mo)
    if semicanonical_blocks is None:
        fock_mo[diagonal] -= energies
    else:
        # UMP2 diagonalizes each supplied block before use. Rotations inside a block
        # may reorder its eigenvalues, but must preserve its spectrum and stationarity.
        n_frozen, n_occ = semicanonical_blocks
        errors = fock_mo.diagonal().copy()
        for block in (slice(n_frozen), slice(n_frozen, n_occ), slice(n_occ, None)):
            errors[block] = np.sort(errors[block]) - np.sort(energies[block])
        fock_mo[diagonal] = errors
    residual = max(
        float(np.max(np.abs(fock_mo))),
        float(np.max(np.abs(fock - stored_fock))),
    )
    tol = _SUPPLIED_FOCK_TOL[is_fp32] if tol is None else tol
    if not residual <= tol:
        msg = (
            f"{name} orbitals, orbital energies, or Fock matrix are inconsistent with the "
            f"current inputs (max Fock residual {residual:.3e} Ha > {tol:.1e} Ha). "
            f"{_FOCK_RESIDUAL_ADVICE}"
        )
        raise ValueError(msg)


def validate_supplied_occupied_orbitals(
    c_mo: tuple[np.ndarray, ...],
    mo_energies: tuple[np.ndarray, ...],
    n_occ: tuple[int, ...],
    focks: tuple[np.ndarray, ...],
    stored_focks: tuple[np.ndarray, ...] | None,
    name: str,
    *,
    is_fp32: bool,
) -> None:
    """Require the occupied orbitals of a supplied SCF result to fit the current inputs.

    This covers what a ground-state gradient is computed from. ``total_energy`` and
    ``s_squared``, which the gradient result only copies, are not checked.

    Virtual orbitals are not checked either, so passing does not qualify a result for
    excited-state methods. They would reject valid results. Integrals rebuilt in FP32 change
    the virtual block of benzene by 6e-4 Ha. The PBE potential of an empty orbital also
    diverges where one spin density vanishes, and FP32 results differ there by about 1e-3 Ha.

    Args:
        c_mo: MO coefficients of shape ``(n_ao, n_mo)``. This and the other tuples have one
            entry for a restricted result, or alpha and beta entries for an unrestricted result.
        mo_energies: Orbital energies of shape ``(n_mo,)``.
        n_occ: Occupied counts.
        focks: Float64 Fock matrices, rebuilt from the occupied orbitals on the current
            inputs.
        stored_focks: Fock matrices of the result when the gradient uses them, otherwise
            ``None``.
        name: Argument name used in error messages.
        is_fp32: Whether the result may come from an FP32 solver.

    Raises:
        ValueError: If a residual exceeds its limit.
    """

    residual = 0.0
    for spin in range(len(c_mo)):
        c_occ = c_mo[spin][:, : n_occ[spin]]
        fock_occ = c_mo[spin].T @ focks[spin] @ c_occ
        fock_occ[np.diag_indices(n_occ[spin])] -= mo_energies[spin][: n_occ[spin]]
        residual = np.maximum(residual, np.max(np.abs(fock_occ), initial=0.0))
        if stored_focks is not None:
            stored_err = (focks[spin] - stored_focks[spin]) @ c_occ
            residual = np.maximum(residual, np.max(np.abs(stored_err), initial=0.0))
    tol = _SUPPLIED_FOCK_TOL[is_fp32]
    if not residual <= tol:
        msg = (
            f"{name} occupied orbitals, their energies, or Fock matrices are inconsistent with "
            f"the current inputs (max Fock residual {residual:.3e} Ha > {tol:.1e} Ha). "
            f"{_FOCK_RESIDUAL_ADVICE}"
        )
        raise ValueError(msg)


def validate_supplied_root(
    amplitudes: np.ndarray,
    energies: np.ndarray,
    root0: int,
    apply_operator: Callable[[np.ndarray], np.ndarray],
    eps_diff: np.ndarray,
    name: str,
    *,
    is_fp32: bool,
) -> None:
    """Require the selected root of a supplied singles result to be an accurate eigenpair.

    A plain residual limit is not enough, because a residual ``r`` can hide a
    rotation of about ``r / gap`` into a nearby root. Projecting the residual onto
    the other supplied roots gives each rotation angle directly. Solver output has
    none at any tolerance, since its roots come from one subspace diagonalization.

    Args:
        amplitudes: Singles amplitudes of shape ``(n_roots, n_occ_active, n_virt)``.
        energies: Excitation energies in Hartree of shape ``(n_roots,)``.
        root0: Zero-based index of the selected root.
        apply_operator: Float64 product of the singles Hamiltonian with one amplitude
            matrix.
        eps_diff: Orbital energy differences of shape ``(n_occ_active, n_virt)``.
        name: Argument name used in error messages.
        is_fp32: Whether the result may come from an FP32 solver.

    Raises:
        ValueError: If the amplitudes are not orthonormal, the root is inaccurate, or a
            lower root is found to be missing.
    """

    n_roots = int(energies.shape[0])
    expected = (n_roots, *eps_diff.shape)
    if amplitudes.shape != expected:
        msg = f"{name}.amplitudes must have shape {expected}, got {amplitudes.shape}"
        raise ValueError(msg)
    vecs = amplitudes.reshape(n_roots, -1)
    ortho_err = float(np.max(np.abs(vecs @ vecs.T - np.eye(n_roots))))
    if not ortho_err <= _AMPLITUDE_ORTHONORMALITY_TOL:
        msg = (
            f"{name}.amplitudes must be orthonormal (max error {ortho_err:.3e}). Pass the result "
            f"as returned by the solver, or omit {name}"
        )
        raise ValueError(msg)

    omega = float(energies[root0])
    residual = apply_operator(amplitudes[root0]).ravel() - omega * vecs[root0]
    overlaps = vecs @ residual
    others = np.arange(n_roots) != root0
    # Callers reject degenerate roots separately, so the floor only avoids division by zero.
    gaps = np.maximum(np.abs(energies[others] - omega), 1e-12)
    energy_err = abs(float(overlaps[root0]))
    mixing = float(np.max(np.abs(overlaps[others]) / gaps, initial=0.0))
    outside = float(np.linalg.norm(residual - overlaps @ vecs))
    # A root missing from the result lies at least this far away.
    outer_gap = max(float(np.max(energies)) - omega, 0.0)
    outside_tol = float(np.clip(1e-3 * outer_gap, *_SUPPLIED_ROOT_RESIDUAL_RANGE[is_fp32]))
    if not (
        energy_err <= _SUPPLIED_ROOT_ENERGY_TOL[is_fp32]
        and mixing <= _SUPPLIED_ROOT_MIXING_TOL[is_fp32]
        and outside <= outside_tol
    ):
        msg = (
            f"supplied {name} root {root0 + 1} is not an accurate eigenpair for these inputs "
            f"(energy error {energy_err:.3e} Ha, mixing with other roots {mixing:.3e} rad, "
            f"remaining residual {outside:.3e} Ha). Omit {name} or solve it with a tighter tol"
        )
        raise ValueError(msg)

    # A trial vector orthogonal to every supplied root cannot have a Rayleigh quotient
    # below the selected energy unless a lower root is missing.
    remainder = 1.0 - np.sum(vecs * vecs, axis=0)
    candidates = np.where(remainder > 0.5, eps_diff.ravel(), np.inf)
    seed = int(np.argmin(candidates))
    if not np.isfinite(candidates[seed]):
        return
    trial = -vecs.T @ vecs[:, seed]
    trial[seed] += 1.0
    trial /= float(np.linalg.norm(trial))
    quotient = float(trial @ apply_operator(trial.reshape(eps_diff.shape)).ravel())
    if quotient < omega - _SUPPLIED_ROOT_ENERGY_TOL[is_fp32]:
        msg = (
            f"supplied {name} is missing a root below root {root0 + 1} "
            f"(found an energy at or below {quotient:.6f} Ha, selected {omega:.6f} Ha). Supply "
            f"every root up to the selected one, or omit {name}"
        )
        raise ValueError(msg)


def validate_nondegenerate_root(
    energies: np.ndarray,
    root0: int,
    n_dim: int,
    method: str,
    name: str,
    *,
    tol: float,
    solve_energies: Callable[[int], np.ndarray] | None,
) -> None:
    """Require the selected root to be separated from every other root by more than ``tol``.

    The check needs a root above the selected one when the singles space has one. State
    tracking can select the highest root available. ``solve_energies`` then returns the
    energies of a larger solve, used only for this check, so the selected state and the
    root order stay as they were. Pass ``None`` for a supplied result, which is rejected
    instead.
    """

    omega = float(energies[root0])
    n_needed = min(n_dim, root0 + 2)
    if energies.shape[0] < n_needed:
        if solve_energies is None:
            msg = (
                f"{method} state {root0 + 1} is the highest root in the supplied {name}, so its "
                f"non-degeneracy cannot be verified. Supply a {name} with at least {n_needed} "
                f"roots, or omit {name}"
            )
            raise ValueError(msg)
        energies = solve_energies(n_needed)
    gaps = np.abs(energies - omega)
    gaps[root0 if gaps[root0] <= tol else int(np.argmin(gaps))] = np.inf
    nearest = int(np.argmin(gaps))
    if gaps[nearest] <= tol:
        msg = (
            f"{method} target state {root0 + 1} is degenerate with state {nearest + 1} "
            f"(gap = {gaps[nearest]:.3e} Ha <= {tol:.1e} Ha)"
        )
        raise ValueError(msg)


def validate_reference_result(
    reference: Any,
    name: str,
    *,
    scf_energy: float | None = None,
    scf_name: str = "",
) -> None:
    """Require a state-tracking reference result to be converged and to match its SCF.

    Plain amplitude arrays carry neither property and pass through.
    """

    if not getattr(reference, "converged", True):
        msg = (
            f"{name} must be a converged {type(reference).__name__}. Solve it again with more "
            "iterations or a looser tol"
        )
        raise ValueError(msg)
    ground_energy = getattr(reference, "ground_energy", None)
    if scf_energy is None or ground_energy is None:
        return
    if not abs(float(ground_energy) - scf_energy) <= 1e-10:
        msg = (
            f"{name}.ground_energy does not match {scf_name}.total_energy "
            f"({float(ground_energy):.12f} vs {scf_energy:.12f}). Pass the SCF result that "
            "produced the reference"
        )
        raise ValueError(msg)
