"""Collective variable definitions for enhanced sampling."""

from __future__ import annotations

from collections.abc import Sequence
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

_SAFE_DISTANCE_EPS = 1e-24


def _contains_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, mx.array):
        return bool(value.dtype == mx.bool_)
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_contains_bool(item) for item in value.flat)
        return False
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_bool(item) for item in value)
    return False


def _safe_norm(vectors: mx.array) -> mx.array:
    return mx.sqrt(mx.sum(vectors * vectors, axis=-1) + _SAFE_DISTANCE_EPS)


def _validate_positions_single(positions: object, *, max_atom_index: int) -> mx.array:
    coords = as_mx_array(positions)
    if coords.ndim != 2 or coords.shape[1] != 3:
        msg = "positions must have shape (n_atoms, 3)"
        raise ValueError(msg)
    if int(coords.shape[0]) <= max_atom_index:
        msg = (
            f"positions contain {int(coords.shape[0])} atoms, "
            f"but atom index {max_atom_index} was requested"
        )
        raise ValueError(msg)
    return coords


def _validate_positions_trajectory(positions: object, *, max_atom_index: int) -> mx.array:
    coords = as_mx_array(positions)
    if coords.ndim != 3 or coords.shape[2] != 3:
        msg = "positions must have shape (n_frames, n_atoms, 3)"
        raise ValueError(msg)
    if int(coords.shape[1]) <= max_atom_index:
        msg = (
            f"positions contain {int(coords.shape[1])} atoms, "
            f"but atom index {max_atom_index} was requested"
        )
        raise ValueError(msg)
    return coords


def _validate_distance_pairs(value: object) -> np.ndarray:
    if _contains_bool(value):
        msg = "distance pair indices must be non-boolean integers"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        msg = "distance pair indices must be integers"
        raise ValueError(msg)
    pairs = np.asarray(raw, dtype=np.int32)
    if pairs.ndim == 1:
        if pairs.shape != (2,):
            msg = "pairs must have shape (2,) or (M, 2) with M >= 1"
            raise ValueError(msg)
        pairs = pairs[None, :]
    elif pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.shape[0] == 0:
        msg = "pairs must have shape (2,) or (M, 2) with M >= 1"
        raise ValueError(msg)
    if np.any(pairs < 0):
        msg = "distance pair indices must be non-negative"
        raise ValueError(msg)
    if np.any(pairs[:, 0] == pairs[:, 1]):
        msg = "each distance pair must contain two distinct atom indices"
        raise ValueError(msg)
    return pairs


def _validate_atom_group(value: object, *, name: str) -> np.ndarray:
    if _contains_bool(value):
        msg = f"{name} must contain non-boolean integer atom indices"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        msg = f"{name} must contain integer atom indices"
        raise ValueError(msg)
    indices = np.asarray(raw, dtype=np.int32)
    if indices.ndim != 1 or indices.size == 0:
        msg = f"{name} must be a non-empty 1D sequence of atom indices"
        raise ValueError(msg)
    if np.any(indices < 0):
        msg = f"{name} atom indices must be non-negative"
        raise ValueError(msg)
    if len(set(indices.tolist())) != int(indices.size):
        msg = f"{name} must not contain duplicate atom indices"
        raise ValueError(msg)
    return indices


def _validate_combination_weights(value: object, *, count: int) -> np.ndarray:
    if _contains_bool(value):
        msg = "weights must contain non-boolean finite floats"
        raise ValueError(msg)
    raw = np.asarray(value)
    if (
        raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        msg = "weights must contain finite real numbers"
        raise ValueError(msg)
    weights = np.asarray(raw, dtype=np.float64)
    if weights.ndim != 1 or weights.shape != (count,):
        msg = f"weights must have shape ({count},), got {weights.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(weights)):
        msg = "weights must be finite"
        raise ValueError(msg)
    if np.all(weights == 0.0):
        msg = "weights must not be all zero"
        raise ValueError(msg)
    return weights


def _validate_masses_for_groups(
    value: object,
    *,
    group_a: np.ndarray,
    group_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if _contains_bool(value):
        msg = "masses must contain non-boolean finite floats"
        raise ValueError(msg)
    raw = np.asarray(value)
    if (
        raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        msg = "masses must contain finite real numbers"
        raise ValueError(msg)
    masses = np.asarray(raw, dtype=np.float64)
    if masses.ndim != 1 or masses.size == 0:
        msg = "masses must be a non-empty 1D array"
        raise ValueError(msg)
    if not np.all(np.isfinite(masses)):
        msg = "masses must be finite"
        raise ValueError(msg)
    if np.any(masses < 0.0):
        msg = "masses must be non-negative"
        raise ValueError(msg)
    max_index = max(int(np.max(group_a)), int(np.max(group_b)))
    if masses.shape[0] <= max_index:
        msg = (
            f"masses contain {masses.shape[0]} entries, "
            f"but atom index {max_index} was requested"
        )
        raise ValueError(msg)
    masses_a = masses[group_a]
    masses_b = masses[group_b]
    if np.any(masses_a <= 0.0) or np.any(masses_b <= 0.0):
        msg = "masses for atoms in group_a and group_b must be strictly positive"
        raise ValueError(msg)
    weights_a = masses_a / float(np.sum(masses_a))
    weights_b = masses_b / float(np.sum(masses_b))
    return masses, weights_a, weights_b


def _group_com(
    coords: mx.array,
    indices: mx.array,
    weights: mx.array,
    cell: Cell | None,
) -> mx.array:
    """Compute mass-weighted COM with anchor-relative minimum-image unwrapping."""

    group_pos = coords[..., indices, :]
    if cell is not None:
        anchor = group_pos[..., 0:1, :]
        relative = cell.minimum_image(group_pos - anchor)
        return anchor[..., 0, :] + mx.sum(relative * weights[:, None], axis=-2)
    return mx.sum(group_pos * weights[:, None], axis=-2)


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


@dataclass(frozen=True)
class DistanceCV:
    """Non-periodic pairwise interatomic distance collective variable.

    Accepts a single atom pair of shape ``(2,)`` or a sequence of ``M`` pairs
    of shape ``(M, 2)`` and evaluates minimum-image Euclidean distances using
    the smooth safe norm ``sqrt(||dr||^2 + 1e-24)``.

    Args:
        pairs: Sequence of ``(i, j)`` integer atom index pairs or array of
            shape ``(2,)`` or ``(M, 2)``.
        name: Human-readable CV label. Defaults to ``"distance"``.
    """

    pairs: object
    name: str = field(default="distance", kw_only=True)
    _active_atoms: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _max_atom_index: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pairs_np = _validate_distance_pairs(self.pairs)
        unique_atoms = tuple(sorted(int(idx) for idx in np.unique(pairs_np)))
        object.__setattr__(self, "pairs", mx.array(pairs_np, dtype=mx.int32))
        object.__setattr__(self, "_active_atoms", unique_atoms)
        object.__setattr__(self, "_max_atom_index", unique_atoms[-1])

    @property
    def dim(self) -> int:
        """Number of pairwise distances in this collective variable."""

        return int(self.pairs.shape[0])

    @property
    def periodic(self) -> bool:
        """Whether this collective variable is periodic (always ``False``)."""

        return False

    @property
    def period(self) -> float | None:
        """Domain period (always ``None`` for non-periodic distances)."""

        return None

    @property
    def active_atoms(self) -> tuple[int, ...]:
        """Sorted unique atom indices referenced by this collective variable."""

        return self._active_atoms

    def evaluate(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Evaluate pairwise distances on one coordinate frame.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.

        Returns:
            Pairwise distances of shape ``(dim,)``.

        Raises:
            ValueError: If ``positions`` has invalid rank or too few atoms.
        """

        coords = _validate_positions_single(positions, max_atom_index=self._max_atom_index)
        dr = coords[self.pairs[:, 1]] - coords[self.pairs[:, 0]]
        if cell is not None:
            dr = cell.minimum_image(dr)
        return _safe_norm(dr)

    def evaluate_trajectory(
        self,
        positions: mx.array | np.ndarray,
        cell: Cell | None = None,
    ) -> np.ndarray:
        """Evaluate pairwise distances across a trajectory.

        Args:
            positions: Trajectory coordinates, shape ``(n_frames, n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.

        Returns:
            FP64 NumPy array of distances, shape ``(n_frames, dim)``.

        Raises:
            ValueError: If ``positions`` has invalid rank or too few atoms.
        """

        coords = _validate_positions_trajectory(positions, max_atom_index=self._max_atom_index)
        if int(coords.shape[0]) == 0:
            return np.empty((0, self.dim), dtype=np.float64)
        dr = coords[:, self.pairs[:, 1], :] - coords[:, self.pairs[:, 0], :]
        if cell is not None:
            dr = cell.minimum_image(dr)
        return np.asarray(_safe_norm(dr), dtype=np.float64)


@dataclass(frozen=True)
class DistanceCombinationCV:
    """Scalar linear combination of pairwise interatomic distances.

    Evaluates ``q(x) = sum_m weights[m] * d(i_m, j_m)`` such as an asymmetric
    bond-difference reaction coordinate with ``weights=(+1.0, -1.0)``.

    Args:
        pairs: Sequence of ``(i, j)`` integer atom index pairs or array of
            shape ``(2,)`` or ``(M, 2)``.
        weights: Finite non-boolean coefficients of length ``M``, not all zero.
        name: Human-readable CV label. Defaults to ``"distance_combination"``.
    """

    pairs: object
    weights: object
    name: str = field(default="distance_combination", kw_only=True)
    _active_atoms: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _max_atom_index: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pairs_np = _validate_distance_pairs(self.pairs)
        weights_np = _validate_combination_weights(self.weights, count=int(pairs_np.shape[0]))
        unique_atoms = tuple(sorted(int(idx) for idx in np.unique(pairs_np)))
        object.__setattr__(self, "pairs", mx.array(pairs_np, dtype=mx.int32))
        object.__setattr__(self, "weights", as_mx_array(weights_np.astype(np.float32)))
        object.__setattr__(self, "_active_atoms", unique_atoms)
        object.__setattr__(self, "_max_atom_index", unique_atoms[-1])

    @property
    def dim(self) -> int:
        """Number of components (always ``1``)."""

        return 1

    @property
    def periodic(self) -> bool:
        """Whether this collective variable is periodic (always ``False``)."""

        return False

    @property
    def period(self) -> float | None:
        """Domain period (always ``None`` for non-periodic distance combinations)."""

        return None

    @property
    def active_atoms(self) -> tuple[int, ...]:
        """Sorted unique atom indices referenced by this collective variable."""

        return self._active_atoms

    def evaluate(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Evaluate the linear distance combination on one coordinate frame.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.

        Returns:
            Combined distance value of shape ``(1,)``.

        Raises:
            ValueError: If ``positions`` has invalid rank or too few atoms.
        """

        coords = _validate_positions_single(positions, max_atom_index=self._max_atom_index)
        dr = coords[self.pairs[:, 1]] - coords[self.pairs[:, 0]]
        if cell is not None:
            dr = cell.minimum_image(dr)
        distances = _safe_norm(dr)
        return mx.sum(self.weights * distances, axis=-1, keepdims=True)

    def evaluate_trajectory(
        self,
        positions: mx.array | np.ndarray,
        cell: Cell | None = None,
    ) -> np.ndarray:
        """Evaluate the linear distance combination across a trajectory.

        Args:
            positions: Trajectory coordinates, shape ``(n_frames, n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.

        Returns:
            FP64 NumPy array of shape ``(n_frames, 1)``.

        Raises:
            ValueError: If ``positions`` has invalid rank or too few atoms.
        """

        coords = _validate_positions_trajectory(positions, max_atom_index=self._max_atom_index)
        if int(coords.shape[0]) == 0:
            return np.empty((0, 1), dtype=np.float64)
        dr = coords[:, self.pairs[:, 1], :] - coords[:, self.pairs[:, 0], :]
        if cell is not None:
            dr = cell.minimum_image(dr)
        distances = _safe_norm(dr)
        combined = mx.sum(self.weights[None, :] * distances, axis=-1, keepdims=True)
        return np.asarray(combined, dtype=np.float64)


@dataclass(frozen=True)
class COMDistanceCV:
    """Minimum-image distance between mass-weighted centers of mass of two groups.

    When ``cell`` is provided, each atom group is unwrapped relative to its
    first atom via ``cell.minimum_image`` prior to mass-weighted averaging so
    multi-atom molecules straddling a periodic boundary remain intact. This
    anchor-based unwrapping requires every atom in each group to lie within
    half the shortest periodic box length (``< L / 2``) of the group's first
    atom.

    Args:
        group_a: Non-empty 1D sequence of unique non-negative atom indices.
        group_b: Non-empty 1D sequence of unique non-negative atom indices
            disjoint from ``group_a``.
        masses: 1D array of atomic masses covering all indexed atoms, with
            strictly positive finite values for atoms in ``group_a`` and
            ``group_b``.
        name: Human-readable CV label. Defaults to ``"com_distance"``.
    """

    group_a: object
    group_b: object
    masses: object
    name: str = field(default="com_distance", kw_only=True)
    _weights_a: mx.array = field(init=False, repr=False, compare=False)
    _weights_b: mx.array = field(init=False, repr=False, compare=False)
    _active_atoms: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _max_atom_index: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        group_a_np = _validate_atom_group(self.group_a, name="group_a")
        group_b_np = _validate_atom_group(self.group_b, name="group_b")
        if set(group_a_np.tolist()) & set(group_b_np.tolist()):
            msg = "group_a and group_b must be disjoint"
            raise ValueError(msg)
        masses_np, weights_a_np, weights_b_np = _validate_masses_for_groups(
            self.masses,
            group_a=group_a_np,
            group_b=group_b_np,
        )
        unique_atoms = tuple(sorted(set(group_a_np.tolist()) | set(group_b_np.tolist())))
        object.__setattr__(self, "group_a", mx.array(group_a_np, dtype=mx.int32))
        object.__setattr__(self, "group_b", mx.array(group_b_np, dtype=mx.int32))
        object.__setattr__(self, "masses", as_mx_array(masses_np.astype(np.float32)))
        object.__setattr__(self, "_weights_a", as_mx_array(weights_a_np.astype(np.float32)))
        object.__setattr__(self, "_weights_b", as_mx_array(weights_b_np.astype(np.float32)))
        object.__setattr__(self, "_active_atoms", unique_atoms)
        object.__setattr__(self, "_max_atom_index", unique_atoms[-1])

    @property
    def dim(self) -> int:
        """Number of components (always ``1``)."""

        return 1

    @property
    def periodic(self) -> bool:
        """Whether this collective variable is periodic (always ``False``)."""

        return False

    @property
    def period(self) -> float | None:
        """Domain period (always ``None`` for non-periodic COM distances)."""

        return None

    @property
    def active_atoms(self) -> tuple[int, ...]:
        """Sorted unique atom indices referenced by this collective variable."""

        return self._active_atoms

    def evaluate(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Evaluate the minimum-image COM distance on one coordinate frame.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for group unwrapping and minimum-image
                separation. Defaults to ``None``.

        Returns:
            Center-of-mass distance of shape ``(1,)``.

        Raises:
            ValueError: If ``positions`` has invalid rank or too few atoms.
        """

        coords = _validate_positions_single(positions, max_atom_index=self._max_atom_index)
        com_a = _group_com(coords, self.group_a, self._weights_a, cell)
        com_b = _group_com(coords, self.group_b, self._weights_b, cell)
        dr = com_b - com_a
        if cell is not None:
            dr = cell.minimum_image(dr)
        return _safe_norm(dr)[None]

    def evaluate_trajectory(
        self,
        positions: mx.array | np.ndarray,
        cell: Cell | None = None,
    ) -> np.ndarray:
        """Evaluate the minimum-image COM distance across a trajectory.

        Args:
            positions: Trajectory coordinates, shape ``(n_frames, n_atoms, 3)``.
            cell: Optional periodic cell for group unwrapping and minimum-image
                separation. Defaults to ``None``.

        Returns:
            FP64 NumPy array of shape ``(n_frames, 1)``.

        Raises:
            ValueError: If ``positions`` has invalid rank or too few atoms.
        """

        coords = _validate_positions_trajectory(positions, max_atom_index=self._max_atom_index)
        if int(coords.shape[0]) == 0:
            return np.empty((0, 1), dtype=np.float64)
        com_a = _group_com(coords, self.group_a, self._weights_a, cell)
        com_b = _group_com(coords, self.group_b, self._weights_b, cell)
        dr = com_b - com_a
        if cell is not None:
            dr = cell.minimum_image(dr)
        return np.asarray(_safe_norm(dr)[:, None], dtype=np.float64)


__all__ = [
    "COMDistanceCV",
    "CollectiveVariable",
    "DihedralCV",
    "DistanceCV",
    "DistanceCombinationCV",
    "wrap_periodic_angle",
]
