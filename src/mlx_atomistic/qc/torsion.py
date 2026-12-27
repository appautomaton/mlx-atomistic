"""Rigid rotation of one side of a molecule to a chosen dihedral angle."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.qc.molecule import MolecularSystem, _require_int

__all__ = ["rotate_to_dihedral"]

# Shortest rotation axis, and shortest distance of the two end atoms from it, that still
# define a dihedral angle.
_MIN_DISTANCE_BOHR = 1e-6


def rotate_to_dihedral(
    system: MolecularSystem,
    atoms: Sequence[int],
    moving_atoms: Iterable[int],
    angle_rad: float,
) -> tuple[MolecularSystem, np.ndarray]:
    """Rotate part of a molecule until four atoms form the requested dihedral angle.

    The atoms ``(a, b, c, d)`` define the signed IUPAC angle. Looking from ``b`` to ``c``, it
    is positive when ``d`` is clockwise from ``a``. The moving atoms turn as one rigid body
    around the line from ``b`` to ``c``, and all other atoms keep their exact positions.

    The moving atoms have to include ``d`` and leave out ``a``, ``b`` and ``c``. The two axis
    atoms would not move in any case. Bonds are not inferred. To keep the bond lengths and
    angles at ``c``, list every atom that is bonded to ``c`` or reached through it, except
    ``b`` and what lies behind it.

    The second return value is the derivative of the positions with respect to the angle, at
    the returned geometry. For a nuclear gradient in hartree/bohr at that geometry,
    ``np.sum(gradient * tangent)`` is dE/dphi in hartree/radian for this rigid rotation.
    With forces, the same sum is -dE/dphi.

    Args:
        system: Molecule to start from. It is not changed.
        atoms: Indices of the four different atoms ``(a, b, c, d)``, counted from zero.
        moving_atoms: Indices of the atoms to rotate, in any order and without repetition.
        angle_rad: Target angle in radians. Values that differ by full turns are equivalent,
            so ``-pi`` and ``pi`` give the same geometry.

    Returns:
        The rotated molecule and a read-only float64 array of shape ``(n_atoms, 3)`` in
        bohr/radian, which is zero for every atom that does not move.

    Raises:
        ValueError: If an index or the angle is invalid, the moving atoms do not match the
            rule above, the axis has no length, ``a`` or ``d`` lies on the axis, or the
            rotation puts two nuclei at the same position.
        MemoryError: If building the rotated molecule does not fit the shared memory budget.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    dihedral = _atom_indices(atoms, "atoms", system.n_atoms)
    if len(dihedral) != 4:
        msg = f"atoms must contain four indices, got {len(dihedral)}"
        raise ValueError(msg)
    moving = _atom_indices(moving_atoms, "moving_atoms", system.n_atoms)
    if dihedral[3] not in moving or not set(moving).isdisjoint(dihedral[:3]):
        msg = (
            f"moving_atoms must include the fourth atom of {dihedral} and none of the first "
            f"three, got {moving}"
        )
        raise ValueError(msg)
    if (
        isinstance(angle_rad, bool)
        or not isinstance(angle_rad, (int, float, np.integer, np.floating))
        or not math.isfinite(angle_rad)
    ):
        msg = f"angle_rad must be a finite real number, got {angle_rad!r}"
        raise ValueError(msg)

    axis, _, _, current = _dihedral_frame(system.positions_bohr, dihedral)
    third = system.positions_bohr[dihedral[2]]
    turn = math.remainder(angle_rad - current, 2.0 * math.pi)

    # The new molecule lists all its atom pairs for the nuclear repulsion, at up to 88 bytes
    # per pair. Allow 128, and 512 bytes per atom for the arrays below.
    _admission.ensure_workspace(64 * system.n_atoms**2 + 512 * system.n_atoms)
    # Rodrigues' formula, written as a displacement so that no turn means no change.
    rows = list(moving)
    positions = np.array(system.positions_bohr)
    turned = np.cross(axis, positions[rows] - third)
    positions[rows] += math.sin(turn) * turned + (1.0 - math.cos(turn)) * np.cross(axis, turned)
    rotated = replace(system, positions_bohr=positions)

    tangent = np.zeros_like(positions)
    tangent[rows] = np.cross(axis, positions[rows] - third)
    tangent.setflags(write=False)
    return rotated, tangent


def _dihedral_frame(
    positions: np.ndarray, atoms: Sequence[int]
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Return the unit axis, its length, both turned end offsets and the signed angle."""

    first, second, third, fourth = positions[list(atoms)]
    axis = third - second
    length = float(np.linalg.norm(axis))
    if length <= _MIN_DISTANCE_BOHR:
        msg = f"atoms {atoms[1]} and {atoms[2]} are too close to define a rotation axis"
        raise ValueError(msg)
    axis /= length
    # Each cross product is the offset of an end atom from the axis, turned by 90 degrees.
    # Turning both by the same angle keeps the angle between them.
    offsets = np.cross(axis, [first - second, fourth - third])
    for index, offset in zip((atoms[0], atoms[3]), offsets, strict=True):
        if float(np.linalg.norm(offset)) <= _MIN_DISTANCE_BOHR:
            msg = f"atom {index} lies on the rotation axis, so the dihedral angle is undefined"
            raise ValueError(msg)
    angle = math.atan2(float(axis @ np.cross(*offsets)), float(offsets[0] @ offsets[1]))
    return axis, length, offsets, angle


def _atom_indices(values: Iterable[int], name: str, n_atoms: int) -> tuple[int, ...]:
    """Read different indices in range, which stops after ``n_atoms + 1`` values at the latest."""

    indices: dict[int, None] = {}
    for value in values:
        index = _require_int(value, name)
        if not 0 <= index < n_atoms:
            msg = f"{name} must be between 0 and {n_atoms - 1}, got {index}"
            raise ValueError(msg)
        if index in indices:
            msg = f"{name} must not repeat an atom, got {index} twice"
            raise ValueError(msg)
        indices[index] = None
    return tuple(indices)
