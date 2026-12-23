"""Collective variable definitions for enhanced sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import mlx.core as mx
import numpy as np

from mlx_atomistic._dihedral_geometry import (
    dihedral_angles_iupac,
    dihedral_angles_iupac_trajectory,
    wrap_iupac_angle_mx,
)
from mlx_atomistic.core import Cell, as_mx_array


def wrap_periodic_angle(delta: object) -> mx.array | np.ndarray | float:
    """Wrap an angle difference in radians onto ``[-pi, pi)``.

    Uses ``atan2(sin(delta), cos(delta))`` and maps ``+pi`` onto ``-pi``.
    Supports both MLX arrays and NumPy arrays or Python scalars.

    Args:
        delta: Angle or angle difference in radians.

    Returns:
        Wrapped angle in radians on ``[-pi, pi)``. MLX inputs stay MLX arrays,
        NumPy array inputs return FP64 ``np.ndarray``, and scalar inputs return
        Python ``float``.
    """

    if isinstance(delta, mx.array):
        return wrap_iupac_angle_mx(delta)
    arr = np.asarray(delta, dtype=np.float64)
    wrapped = np.arctan2(np.sin(arr), np.cos(arr))
    wrapped = np.where(wrapped >= np.pi, wrapped - 2.0 * np.pi, wrapped)
    if np.ndim(delta) == 0 and not isinstance(delta, np.ndarray):
        return float(wrapped)
    return wrapped


@runtime_checkable
class CollectiveVariable(Protocol):
    """Protocol for differentiable collective variables."""

    @property
    def name(self) -> str:
        """Human-readable identifier for this collective variable."""

    @property
    def dim(self) -> int:
        """Number of scalar components returned by ``evaluate``."""

    @property
    def periodic(self) -> bool:
        """Whether each component lives on a periodic domain."""

    @property
    def period(self) -> float | None:
        """Domain period for periodic CVs, or ``None`` for non-periodic CVs."""

    @property
    def active_atoms(self) -> tuple[int, ...]:
        """Sorted unique atom indices referenced by this collective variable."""

    def evaluate(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Evaluate the collective variable on atomic coordinates.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.

        Returns:
            CV value array of shape ``(dim,)``.
        """


def _validate_dihedral_atoms(value: object) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        msg = "dihedral atom indices must be integers"
        raise ValueError(msg)
    atoms = np.asarray(raw, dtype=np.int32)
    if atoms.ndim == 1:
        if atoms.shape != (4,):
            msg = "dihedral atoms must have shape (4,) or (d, 4)"
            raise ValueError(msg)
        atoms = atoms[None, :]
    elif atoms.ndim != 2 or atoms.shape[1] != 4 or atoms.shape[0] == 0:
        msg = "dihedral atoms must have shape (4,) or (d, 4) with d >= 1"
        raise ValueError(msg)
    if np.any(atoms < 0):
        msg = "dihedral atom indices must be non-negative"
        raise ValueError(msg)
    for row_index, row in enumerate(atoms.tolist()):
        if len(set(row)) != 4:
            msg = f"dihedral at index {row_index} must contain 4 distinct atom indices"
            raise ValueError(msg)
    return atoms


@dataclass(frozen=True)
class DihedralCV:
    """Periodic torsion collective variable using the IUPAC/OpenMM sign convention.

    Accepts a single atom quadruple of shape ``(4,)`` or a stack of ``d``
    quadruples of shape ``(d, 4)`` and returns signed angles ``theta`` in
    radians on ``[-pi, pi)``.
    """

    atoms: object
    name: str = "dihedral"
    _active_atoms: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _max_atom_index: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        atoms_np = _validate_dihedral_atoms(self.atoms)
        unique_atoms = tuple(sorted(int(idx) for idx in np.unique(atoms_np)))
        object.__setattr__(self, "atoms", mx.array(atoms_np, dtype=mx.int32))
        object.__setattr__(self, "_active_atoms", unique_atoms)
        object.__setattr__(self, "_max_atom_index", unique_atoms[-1])

    @property
    def dim(self) -> int:
        """Number of torsion angles in this collective variable."""

        return int(self.atoms.shape[0])

    @property
    def periodic(self) -> bool:
        """Whether this collective variable is periodic (always ``True``)."""

        return True

    @property
    def period(self) -> float:
        """Domain period in radians (``2 * pi``)."""

        return float(2.0 * np.pi)

    @property
    def active_atoms(self) -> tuple[int, ...]:
        """Sorted unique atom indices referenced by this collective variable."""

        return self._active_atoms

    def evaluate(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Evaluate IUPAC/OpenMM signed dihedral angles on one coordinate frame.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.

        Returns:
            Signed dihedral angles in radians on ``[-pi, pi)``, shape ``(dim,)``.

        Raises:
            ValueError: If ``positions`` has invalid rank or too few atoms.
        """

        coords = as_mx_array(positions)
        if coords.ndim != 2 or coords.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if int(coords.shape[0]) <= self._max_atom_index:
            msg = (
                f"positions contain {int(coords.shape[0])} atoms, "
                f"but atom index {self._max_atom_index} was requested"
            )
            raise ValueError(msg)
        return dihedral_angles_iupac(coords, self.atoms, cell)

    def evaluate_trajectory(
        self,
        positions: mx.array | np.ndarray,
        cell: Cell | None = None,
    ) -> np.ndarray:
        """Evaluate IUPAC/OpenMM signed dihedral angles across a trajectory.

        Args:
            positions: Trajectory coordinates, shape ``(n_frames, n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.

        Returns:
            FP64 NumPy array of signed angles on ``[-pi, pi)``, shape
            ``(n_frames, dim)``.

        Raises:
            ValueError: If ``positions`` has invalid rank or too few atoms.
        """

        coords = as_mx_array(positions)
        if coords.ndim != 3 or coords.shape[2] != 3:
            msg = "positions must have shape (n_frames, n_atoms, 3)"
            raise ValueError(msg)
        if int(coords.shape[1]) <= self._max_atom_index:
            msg = (
                f"positions contain {int(coords.shape[1])} atoms, "
                f"but atom index {self._max_atom_index} was requested"
            )
            raise ValueError(msg)
        if int(coords.shape[0]) == 0:
            return np.empty((0, self.dim), dtype=np.float64)
        angles = dihedral_angles_iupac_trajectory(coords, self.atoms, cell)
        wrapped = wrap_periodic_angle(np.asarray(angles, dtype=np.float64))
        return np.asarray(wrapped, dtype=np.float64)


__all__ = [
    "CollectiveVariable",
    "DihedralCV",
    "wrap_periodic_angle",
]
