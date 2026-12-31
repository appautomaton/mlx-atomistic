"""Curvature search and second-order minimization for RI-UHF, in float64 on the CPU.

The rotation vector holds the occupied-virtual block of the generator ``K`` for alpha and then for
beta, row by row. ``C @ expm(K)`` are the rotated orbitals of each spin. The Hessian is the full
second derivative, ``d^2 E / dt^2 = x^T H x``, as for ROHF. `build_uhf_stability_hvp` uses half
of it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.linalg

from mlx_atomistic.qc._rohf_newton import (
    CurvatureScreen,
    _exchange_response,
    minimize_over_rotations,
    search_negative_curvature,
)

# The search ends without an instability once its residual is this fraction of the curvature.
# It then found every saddle point of 128 radicals and ions, as it still did at three times this
# value. At five times this value it missed eleven.
_RELATIVE_RESIDUAL = 0.1


@dataclass(frozen=True)
class UHFPoint:
    """Alpha and beta orbitals together with everything built from them.

    Attributes:
        u_orth: Orbitals of each spin in the orthonormal AO basis.
        mo_coeff: The same orbitals in the AO basis.
        focks: AO Fock matrix of each spin.
        gradient: Energy derivative for the rotation vector of this module.
        max_err: Largest orthonormalized orbital-gradient entry.
        e_elec: Electronic energy in Hartree.
        e_tot: Total energy in Hartree.
    """

    u_orth: tuple[np.ndarray, np.ndarray]
    mo_coeff: tuple[np.ndarray, np.ndarray]
    focks: tuple[np.ndarray, np.ndarray]
    gradient: np.ndarray
    max_err: float
    e_elec: float
    e_tot: float


def split_spin_rotation(
    x: np.ndarray, n_mo: int, n_occ: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the occupied-virtual blocks of each spin in a UHF rotation vector."""

    n_a, n_b = n_occ
    split = n_a * (n_mo - n_a)
    return x[:split].reshape(n_a, n_mo - n_a), x[split:].reshape(n_b, n_mo - n_b)


def uhf_orbital_blocks(
    mo_coeff: tuple[np.ndarray, np.ndarray],
    focks: tuple[np.ndarray, np.ndarray],
    n_occ: tuple[int, int],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Return the MO Fock matrices, the energy gradient and the bare Hessian diagonal."""

    in_mo = [c.T @ f @ c for c, f in zip(mo_coeff, focks, strict=True)]
    gradient, diagonal = [], []
    for fock, n in zip(in_mo, n_occ, strict=True):
        eps = np.diag(fock)
        gradient.append(-2.0 * fock[:n, n:].ravel())
        diagonal.append((2.0 * (eps[None, n:] - eps[:n, None])).ravel())
    return in_mo, np.concatenate(gradient), np.concatenate(diagonal)


def build_uhf_hessian_product(
    mo_coeff: tuple[np.ndarray, np.ndarray],
    focks_mo: list[np.ndarray],
    b_tensor: np.ndarray,
    n_occ: tuple[int, int],
) -> Callable[[np.ndarray], np.ndarray]:
    """Return the product with the second derivative of the UHF energy at ``mo_coeff``."""

    n_aux, n_ao, _ = b_tensor.shape
    n_mo = mo_coeff[0].shape[1]
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
    occupied = [np.ascontiguousarray(c[:, :n]) for c, n in zip(mo_coeff, n_occ, strict=True)]
    virtual = [c[:, n:] for c, n in zip(mo_coeff, n_occ, strict=True)]

    def product(x: np.ndarray) -> np.ndarray:
        blocks = split_spin_rotation(x, n_mo, n_occ)
        changes = [-v @ k.T for v, k in zip(virtual, blocks, strict=True)]
        d_half = sum(dc @ c.T for dc, c in zip(changes, occupied, strict=True))
        coulomb = ((b_flat @ (d_half + d_half.T).ravel()) @ b_flat).reshape(n_ao, n_ao)
        out = []
        for k, dc, c, v, fock, n in zip(
            blocks, changes, occupied, virtual, focks_mo, n_occ, strict=True
        ):
            if k.size == 0:
                continue
            exchange, _ = _exchange_response(b_tensor, c, np.ascontiguousarray(dc), 0)
            response = c.T @ (coulomb - exchange) @ v
            out.append((2.0 * (k @ fock[n:, n:] - fock[:n, :n] @ k - response)).ravel())
        return np.concatenate(out) if out else np.zeros(0)

    return product


def _model(
    point: UHFPoint, b_tensor: np.ndarray, n_occ: tuple[int, int]
) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]:
    focks_mo, _, diagonal = uhf_orbital_blocks(point.mo_coeff, point.focks, n_occ)
    return build_uhf_hessian_product(point.mo_coeff, focks_mo, b_tensor, n_occ), diagonal


def screen_uhf_curvature(
    point: UHFPoint, b_tensor: np.ndarray, n_occ: tuple[int, int], *, refine_mode: bool
) -> CurvatureScreen:
    """Search briefly for a rotation of either spin along which the energy falls.

    See `screen_curvature`. A value below -1e-4 Ha proves a saddle point. A search that ends
    without one proves nothing.
    """

    return search_negative_curvature(
        *_model(point, b_tensor, n_occ),
        refine_mode=refine_mode,
        relative_residual=_RELATIVE_RESIDUAL,
    )


def rotate_orbitals(
    u_orth: tuple[np.ndarray, np.ndarray], x: np.ndarray, n_occ: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``u_orth @ expm(K)`` of each spin for a rotation vector."""

    n_mo = u_orth[0].shape[1]
    rotated = []
    for u, block, n in zip(u_orth, split_spin_rotation(x, n_mo, n_occ), n_occ, strict=True):
        generator = np.zeros((n_mo, n_mo), dtype=np.float64)
        generator[:n, n:] = block
        rotated.append(u @ scipy.linalg.expm(generator - generator.T))
    return rotated[0], rotated[1]


def minimize_uhf_energy(
    evaluate: Callable[[tuple[np.ndarray, np.ndarray]], UHFPoint],
    start: UHFPoint,
    b_tensor: np.ndarray,
    n_occ: tuple[int, int],
    *,
    grad_tol: float,
    max_evaluations: int,
) -> tuple[UHFPoint, int]:
    """Minimize the energy from ``start`` as `minimize_rohf_energy` does for ROHF."""

    return minimize_over_rotations(
        start,
        gradient_of=lambda point: point.gradient,
        model_at=lambda point: _model(point, b_tensor, n_occ),
        rotate=lambda point, step: evaluate(rotate_orbitals(point.u_orth, step, n_occ)),
        grad_tol=grad_tol,
        max_evaluations=max_evaluations,
    )
