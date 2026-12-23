"""Shared planar-safe dihedral geometry and analytic gradient helpers.

Existing molecular-mechanics torsion terms use ``delta_bc = pos[j] - pos[k]``,
which produces the internal signed angle ``phi_internal = -theta_iupac``.
Public collective variables and umbrella restraints use the physical IUPAC and
OpenMM signed angle ``theta_iupac = -phi_internal`` on ``[-pi, pi)``.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell
from mlx_atomistic.metal_kernels import _sum_atom_vectors

_DEFAULT_COLLINEAR_EPS = 1e-12


def _norm(vector: mx.array) -> mx.array:
    return mx.sqrt(mx.maximum(mx.sum(vector * vector, axis=-1), 1e-12))


def _cross(a: mx.array, b: mx.array) -> mx.array:
    return mx.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _valid_dihedral_mask(
    delta_bc: mx.array,
    cross_ab_bc: mx.array,
    cross_bc_cd: mx.array,
    sine: mx.array,
    cosine: mx.array,
    eps: float = _DEFAULT_COLLINEAR_EPS,
) -> mx.array:
    """Return a boolean mask marking non-degenerate torsion geometries."""

    norm_cross_1_sq = mx.sum(cross_ab_bc * cross_ab_bc, axis=-1)
    norm_cross_2_sq = mx.sum(cross_bc_cd * cross_bc_cd, axis=-1)
    norm_bc_sq = mx.sum(delta_bc * delta_bc, axis=-1)
    return (
        (norm_cross_1_sq > eps)
        & (norm_cross_2_sq > eps)
        & (norm_bc_sq > eps)
        & (mx.maximum(mx.abs(sine), mx.abs(cosine)) > eps)
    )


def _signed_dihedral_angle(
    delta_ab: mx.array,
    delta_bc: mx.array,
    cross_ab_bc: mx.array,
    cross_bc_cd: mx.array,
    *,
    eps: float = _DEFAULT_COLLINEAR_EPS,
) -> mx.array:
    """Return the internal signed torsion angle in radians, exact at planarity.

    An arccos of the cosine loses its slope at 0 and 180 degrees, where FP32
    cannot resolve the angle. The two-argument arctangent keeps full precision
    there. ``delta_bc`` points from the third atom to the second one, so the
    returned angle is ``-theta_iupac``. Degenerate and near-collinear terms
    return zero with a finite zero gradient.
    """

    sine = _norm(delta_bc) * mx.sum(delta_ab * cross_bc_cd, axis=-1)
    cosine = mx.sum(cross_ab_bc * cross_bc_cd, axis=-1)
    valid = _valid_dihedral_mask(delta_bc, cross_ab_bc, cross_bc_cd, sine, cosine, eps)
    return mx.arctan2(mx.where(valid, sine, 0.0), mx.where(valid, cosine, 1.0))


def _clamp_half_open_pi_mx(angle: mx.array) -> mx.array:
    """Keep angles inside FP64 ``[-pi, pi)`` even when ``float32(pi) > pi``."""

    if angle.dtype == mx.float32:
        # IEEE-754 float32(pi) rounds above exact pi, so -float32(pi) < -np.pi
        # in FP64. Map exact +-float32(pi) onto -nextafter(float32(pi), 0)
        # while keeping unit slope with respect to angle.
        pi_hi_f32 = np.float32(np.pi)
        pi_lo_f32 = np.nextafter(pi_hi_f32, np.float32(0.0))
        pi_hi = mx.array(pi_hi_f32, dtype=mx.float32)
        shift_pos = mx.array(np.float32(float(pi_hi_f32) + float(pi_lo_f32)), dtype=mx.float32)
        shift_neg = mx.array(np.float32(float(pi_hi_f32) - float(pi_lo_f32)), dtype=mx.float32)
        return mx.where(
            angle >= pi_hi,
            angle - shift_pos,
            mx.where(angle <= -pi_hi, angle + shift_neg, angle),
        )
    pi_val = mx.array(np.pi, dtype=angle.dtype)
    two_pi = mx.array(2.0 * np.pi, dtype=angle.dtype)
    return mx.where(angle >= pi_val, angle - two_pi, angle)


def _signed_dihedral_angle_iupac(
    delta_ab: mx.array,
    delta_bc: mx.array,
    cross_ab_bc: mx.array,
    cross_bc_cd: mx.array,
    *,
    eps: float = _DEFAULT_COLLINEAR_EPS,
) -> mx.array:
    """Return the physical IUPAC/OpenMM signed angle in ``[-pi, pi)`` directly.

    Computes ``atan2(-sine, cosine)`` without a ``sin``/``cos`` roundtrip so
    planar ``+-pi`` geometries avoid FP32 sign-flip artifacts.
    """

    sine = _norm(delta_bc) * mx.sum(delta_ab * cross_bc_cd, axis=-1)
    cosine = mx.sum(cross_ab_bc * cross_bc_cd, axis=-1)
    valid = _valid_dihedral_mask(delta_bc, cross_ab_bc, cross_bc_cd, sine, cosine, eps)
    angle = mx.arctan2(mx.where(valid, -sine, 0.0), mx.where(valid, cosine, 1.0))
    return _clamp_half_open_pi_mx(angle)


def wrap_iupac_angle_mx(angle: mx.array) -> mx.array:
    """Wrap an angle in radians onto the half-open interval ``[-pi, pi)``."""

    wrapped = mx.arctan2(mx.sin(angle), mx.cos(angle))
    return _clamp_half_open_pi_mx(wrapped)


def dihedral_geometry(
    positions: mx.array,
    atoms: mx.array,
    cell: Cell | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Compute internal signed dihedral angles and intermediate geometry vectors.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        atoms: Atom index quadruples, shape ``(n_terms, 4)``.
        cell: Optional periodic cell for minimum-image displacements.

    Returns:
        Tuple ``(phi_internal, delta_ab, delta_bc, delta_cd, cross_ab_bc, cross_bc_cd)``.
    """

    i = atoms[:, 0]
    j = atoms[:, 1]
    k = atoms[:, 2]
    m = atoms[:, 3]
    delta_ab = positions[j] - positions[i]
    delta_bc = positions[j] - positions[k]
    delta_cd = positions[m] - positions[k]
    if cell is not None:
        delta_ab = cell.minimum_image(delta_ab)
        delta_bc = cell.minimum_image(delta_bc)
        delta_cd = cell.minimum_image(delta_cd)
    cross_ab_bc = _cross(delta_ab, delta_bc)
    cross_bc_cd = _cross(delta_bc, delta_cd)
    phi_internal = _signed_dihedral_angle(delta_ab, delta_bc, cross_ab_bc, cross_bc_cd)
    return phi_internal, delta_ab, delta_bc, delta_cd, cross_ab_bc, cross_bc_cd


def dihedral_angles_internal(
    positions: mx.array,
    atoms: mx.array,
    cell: Cell | None = None,
) -> mx.array:
    """Return internal signed dihedral angles ``phi_internal = -theta_iupac``."""

    phi_internal, _, _, _, _, _ = dihedral_geometry(positions, atoms, cell)
    return phi_internal


def dihedral_angles_iupac(
    positions: mx.array,
    atoms: mx.array,
    cell: Cell | None = None,
) -> mx.array:
    """Return physical IUPAC/OpenMM signed dihedral angles in ``[-pi, pi)``."""

    _, delta_ab, delta_bc, _, cross_ab_bc, cross_bc_cd = dihedral_geometry(
        positions,
        atoms,
        cell,
    )
    return _signed_dihedral_angle_iupac(delta_ab, delta_bc, cross_ab_bc, cross_bc_cd)


def dihedral_angles_iupac_trajectory(
    positions_batch: mx.array,
    atoms: mx.array,
    cell: Cell | None = None,
) -> mx.array:
    """Return IUPAC/OpenMM signed dihedral angles for a batch of frames.

    Args:
        positions_batch: Frame coordinates, shape ``(n_frames, n_atoms, 3)``.
        atoms: Atom index quadruples, shape ``(n_terms, 4)``.
        cell: Optional periodic cell for minimum-image displacements.

    Returns:
        Signed dihedral angles in radians on ``[-pi, pi)``, shape
        ``(n_frames, n_terms)``.
    """

    i = atoms[:, 0]
    j = atoms[:, 1]
    k = atoms[:, 2]
    m = atoms[:, 3]
    delta_ab = positions_batch[:, j, :] - positions_batch[:, i, :]
    delta_bc = positions_batch[:, j, :] - positions_batch[:, k, :]
    delta_cd = positions_batch[:, m, :] - positions_batch[:, k, :]
    if cell is not None:
        delta_ab = cell.minimum_image(delta_ab)
        delta_bc = cell.minimum_image(delta_bc)
        delta_cd = cell.minimum_image(delta_cd)
    cross_ab_bc = _cross(delta_ab, delta_bc)
    cross_bc_cd = _cross(delta_bc, delta_cd)
    return _signed_dihedral_angle_iupac(delta_ab, delta_bc, cross_ab_bc, cross_bc_cd)


def dihedral_forces_from_d_energy_d_phi_internal(
    positions: mx.array,
    atoms: mx.array,
    delta_ab: mx.array,
    delta_bc: mx.array,
    delta_cd: mx.array,
    d_energy_d_phi_internal: mx.array,
    *,
    cross_ab_bc: mx.array | None = None,
    cross_bc_cd: mx.array | None = None,
    eps: float = _DEFAULT_COLLINEAR_EPS,
) -> mx.array:
    """Distribute torsion forces given ``dE / dphi_internal`` with collinear safety.

    Near-collinear terms failing the shared collinearity predicate receive zero
    force instead of dividing by a clamped denominator.
    """

    if cross_ab_bc is None:
        cross_ab_bc = _cross(delta_ab, delta_bc)
    if cross_bc_cd is None:
        cross_bc_cd = _cross(delta_bc, delta_cd)

    norm_cross_1_sq = mx.sum(cross_ab_bc * cross_ab_bc, axis=-1)
    norm_cross_2_sq = mx.sum(cross_bc_cd * cross_bc_cd, axis=-1)
    norm_bc_sq = mx.sum(delta_bc * delta_bc, axis=-1)
    sine = _norm(delta_bc) * mx.sum(delta_ab * cross_bc_cd, axis=-1)
    cosine = mx.sum(cross_ab_bc * cross_bc_cd, axis=-1)
    valid = _valid_dihedral_mask(delta_bc, cross_ab_bc, cross_bc_cd, sine, cosine, eps)

    safe_norm_cross_1 = mx.where(valid, norm_cross_1_sq, 1.0)
    safe_norm_cross_2 = mx.where(valid, norm_cross_2_sq, 1.0)
    safe_norm_bc2 = mx.where(valid, norm_bc_sq, 1.0)
    norm_bc = mx.sqrt(safe_norm_bc2)

    # In the internal convention tau = -dE / dphi_internal.
    tau = mx.where(valid, -d_energy_d_phi_internal, 0.0)

    factor_i = (-tau * norm_bc / safe_norm_cross_1)[:, None]
    factor_m = (tau * norm_bc / safe_norm_cross_2)[:, None]
    force_i = factor_i * cross_ab_bc
    force_m = factor_m * cross_bc_cd

    factor_j = (mx.sum(delta_ab * delta_bc, axis=-1) / safe_norm_bc2)[:, None]
    factor_k = (mx.sum(delta_cd * delta_bc, axis=-1) / safe_norm_bc2)[:, None]
    shared = factor_j * force_i - factor_k * force_m
    force_j = -(force_i - shared)
    force_k = -(force_m + shared)

    return _sum_atom_vectors(
        positions,
        (atoms[:, 0], force_i),
        (atoms[:, 1], force_j),
        (atoms[:, 2], force_k),
        (atoms[:, 3], force_m),
    )


def dihedral_forces_from_d_energy_d_theta(
    positions: mx.array,
    atoms: mx.array,
    delta_ab: mx.array,
    delta_bc: mx.array,
    delta_cd: mx.array,
    d_energy_d_theta: mx.array,
    *,
    cross_ab_bc: mx.array | None = None,
    cross_bc_cd: mx.array | None = None,
    eps: float = _DEFAULT_COLLINEAR_EPS,
) -> mx.array:
    """Distribute torsion forces given ``dE / dtheta_iupac`` with collinear safety."""

    return dihedral_forces_from_d_energy_d_phi_internal(
        positions,
        atoms,
        delta_ab,
        delta_bc,
        delta_cd,
        -d_energy_d_theta,
        cross_ab_bc=cross_ab_bc,
        cross_bc_cd=cross_bc_cd,
        eps=eps,
    )
