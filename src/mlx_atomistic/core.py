"""Core atomistic data structures."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from mlx_atomistic._nearest_image import IMAGE_OFFSETS, compact_index

DEFAULT_DTYPE = mx.float32
_TRICLINIC_IMAGE_OFFSETS_NP = IMAGE_OFFSETS.astype(np.float32)
# Largest rounding error of a vector for the image search, relative to its length.
_MAX_IMAGE_VECTOR_ERROR = 1e-4


def _metal_working_set_bytes() -> int | None:
    """Return the active Metal working-set size in bytes, or physical RAM."""

    info: dict[str, object] | None = None
    device_info = getattr(mx, "device_info", None)
    if callable(device_info):
        try:
            candidate = device_info()
            if isinstance(candidate, dict):
                info = candidate
        except RuntimeError:
            info = None
    if info is None:
        metal = getattr(mx, "metal", None)
        metal_info = getattr(metal, "device_info", None)
        if callable(metal_info):
            try:
                candidate = metal_info()
                if isinstance(candidate, dict):
                    info = candidate
            except RuntimeError:
                info = None
    if info is not None:
        for key in ("max_recommended_working_set_size", "max_buffer_length", "memory_size"):
            raw = info.get(key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
                return int(raw)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _bounded_metal_limit_bytes(
    *,
    cap_bytes: int,
    fraction: float,
    floor_bytes: int,
    working_set_bytes: int | None = None,
) -> int:
    """Scale a Metal byte cap to physical unified memory with a safe floor."""

    working_set = (
        _metal_working_set_bytes()
        if working_set_bytes is None
        else int(working_set_bytes)
    )
    if working_set is None or working_set <= 0:
        return cap_bytes
    scaled = int(fraction * working_set)
    return min(cap_bytes, max(floor_bytes, scaled))


@contextmanager
def _stricter_limit(set_limit: Callable[[int], int], requested: int) -> Iterator[None]:
    """Apply the smaller of the current and requested limit, then restore the current one."""

    # MLX reports the current cache limit only when it is replaced.
    previous = set_limit(requested)
    try:
        if previous < requested:
            set_limit(previous)
        yield
    finally:
        set_limit(previous)


def use_cpu_device() -> None:
    """Route subsequent MLX operations to the CPU device.

    MLX keeps a default stream per device. Selecting the CPU reuses that stream,
    including any stream the caller selected.
    """

    if mx.default_device() != mx.cpu:
        mx.set_default_device(mx.Device(mx.cpu, 0))


def _without_negative_strides(value):
    """Copy a reversed array view, which MLX cannot import, and pass on all other values.

    ``np.ascontiguousarray`` is not enough. It returns a reversed axis of length one
    unchanged, because NumPy already counts that view as contiguous.
    """

    if isinstance(value, np.ndarray | memoryview) and any(
        stride < 0 for stride in value.strides or ()
    ):
        return np.array(value, order="C")
    return value


def as_mx_array(
    value: Sequence | np.ndarray | mx.array, *, dtype: mx.Dtype = DEFAULT_DTYPE
) -> mx.array:
    """Convert a value to an MLX array in the project's default dtype.

    An existing ``mx.array`` is returned unchanged unless its dtype differs.
    Other inputs use the CPU when ``MLX_ATOMISTIC_DEVICE=cpu`` is set. If MLX
    reports that no Metal device is available, conversion retries on the CPU.

    Args:
        value: Array-like data to convert (a sequence, NumPy array, or
            ``mx.array``).
        dtype: Target MLX dtype. Defaults to ``mx.float32``.

    Returns:
        The data as an ``mx.array`` of ``dtype``.
    """

    if isinstance(value, mx.array):
        return value if value.dtype == dtype else value.astype(dtype)
    value = _without_negative_strides(value)
    if os.environ.get("MLX_ATOMISTIC_DEVICE") == "cpu":
        use_cpu_device()
        return mx.array(value, dtype=dtype)
    try:
        return mx.array(value, dtype=dtype)
    except RuntimeError as err:
        if "No Metal device available" not in str(err):
            raise
        use_cpu_device()
        return mx.array(value, dtype=dtype)


def _inv_3x3(matrix: mx.array) -> mx.array:
    """Compute the exact inverse of a 3x3 matrix via cofactors in pure MLX ops."""

    m00, m01, m02 = matrix[0, 0], matrix[0, 1], matrix[0, 2]
    m10, m11, m12 = matrix[1, 0], matrix[1, 1], matrix[1, 2]
    m20, m21, m22 = matrix[2, 0], matrix[2, 1], matrix[2, 2]

    c00 = m11 * m22 - m12 * m21
    c01 = m12 * m20 - m10 * m22
    c02 = m10 * m21 - m11 * m20

    c10 = m02 * m21 - m01 * m22
    c11 = m00 * m22 - m02 * m20
    c12 = m01 * m20 - m00 * m21

    c20 = m01 * m12 - m02 * m11
    c21 = m02 * m10 - m00 * m12
    c22 = m00 * m11 - m01 * m10

    determinant = m00 * c00 + m01 * c01 + m02 * c02
    adjugate = mx.stack(
        [
            mx.stack([c00, c10, c20]),
            mx.stack([c01, c11, c21]),
            mx.stack([c02, c12, c22]),
        ]
    )
    return adjugate / determinant


def _matmul_3x3(vectors: mx.array, matrix: mx.array) -> mx.array:
    """Multiply ``(..., 3)`` row vectors by a ``(3, 3)`` matrix in full float32.

    Elementwise contraction preserves 24-bit IEEE-754 float32 mantissa precision
    on Apple Silicon GPUs where ``mx.matmul`` routes real float32 GEMMs through
    10-bit TF32 tensor cores.
    """

    return (
        vectors[..., 0:1] * matrix[0, :]
        + vectors[..., 1:2] * matrix[1, :]
        + vectors[..., 2:3] * matrix[2, :]
    )


def _image_vectors(matrix: mx.array, values: np.ndarray) -> mx.array | None:
    """Return vectors of the same lattice in which the 27 nearest cells hold the shortest image.

    The result is ``matrix`` itself if its vectors are good enough, and ``None`` if float32
    cannot represent such vectors. Derivatives reach ``matrix``.
    """

    try:
        index = compact_index(values)
    except ValueError:
        return None
    if index is None:
        return matrix
    # A long tilt cancels in the product and leaves the rounding error of its float32 values.
    size = np.sum(np.abs(index) @ np.abs(values), axis=1)
    error = np.finfo(np.float32).eps * size / np.linalg.norm(index @ values, axis=1)
    if np.max(error) > _MAX_IMAGE_VECTOR_ERROR:
        return None
    return _matmul_3x3(as_mx_array(index, dtype=matrix.dtype), matrix)


@dataclass(frozen=True, init=False)
class Cell:
    """Periodic simulation cell in MD reduced units.

    The cell is stored as a row-vector matrix where row ``i`` is the ``i``-th
    cell vector. One-dimensional input preserves the historical orthorhombic
    API, while a full ``(3, 3)`` matrix stores an arbitrary triclinic box.

    Attributes:
        matrix: ``(3, 3)`` row-vector cell matrix.
    """

    matrix: mx.array
    _is_orthorhombic: bool
    _from_1d: bool = field(repr=False, compare=False)
    _lengths: mx.array | None = field(repr=False, compare=False)
    _inv_matrix: mx.array = field(repr=False, compare=False)
    _image_matrix: mx.array | None = field(repr=False, compare=False)
    _image_inverse: mx.array | None = field(repr=False, compare=False)
    _image_offsets: mx.array | None = field(repr=False, compare=False)
    _image_shifts: mx.array | None = field(repr=False, compare=False)

    def __init__(self, lengths: Sequence[float] | Sequence[Sequence[float]] | mx.array):
        """Build a cell from edge lengths or a full cell matrix.

        Args:
            lengths: Either three positive box lengths with shape ``(3,)`` for an
                orthorhombic cell, or a ``(3, 3)`` row-vector matrix for a
                triclinic cell.

        Raises:
            ValueError: If the lengths are non-positive, the matrix is singular or
                has a non-positive determinant, or the shape is neither ``(3,)``
                nor ``(3, 3)``.
        """

        values = as_mx_array(lengths)
        if values.shape == (3,):
            values_np = np.asarray(values, dtype=np.float64)
            if np.any(~np.isfinite(values_np)) or np.any(values_np <= 0.0):
                msg = "positive orthorhombic cell lengths required"
                raise ValueError(msg)
            matrix = mx.diag(values)
            is_orthorhombic = True
            from_1d = True
            lengths_vec: mx.array | None = values
            inv_matrix = mx.diag(1.0 / values)
            image_matrix = image_inverse = image_offsets = image_shifts = None
        elif values.shape == (3, 3):
            values_np = np.asarray(values, dtype=np.float64)
            determinant = float(np.linalg.det(values_np))
            if not np.isfinite(determinant) or determinant <= 0.0:
                msg = "cell matrix must have a positive non-singular determinant"
                raise ValueError(msg)
            matrix = values
            off_diagonal = values_np - np.diag(np.diag(values_np))
            is_orthorhombic = bool(
                np.allclose(off_diagonal, 0.0, atol=1e-7) and np.all(np.diag(values_np) > 0.0)
            )
            from_1d = False
            lengths_vec = mx.diag(matrix) if is_orthorhombic else None
            inv_matrix = _inv_3x3(matrix)
            image_matrix = None if is_orthorhombic else _image_vectors(matrix, values_np)
            image_inverse = image_offsets = image_shifts = None
            if image_matrix is not None:
                image_inverse = inv_matrix if image_matrix is matrix else _inv_3x3(image_matrix)
                image_offsets = as_mx_array(_TRICLINIC_IMAGE_OFFSETS_NP, dtype=matrix.dtype)
                image_shifts = _matmul_3x3(image_offsets, image_matrix)
        else:
            msg = "cell must have shape (3,) or (3, 3)"
            raise ValueError(msg)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "_is_orthorhombic", is_orthorhombic)
        object.__setattr__(self, "_from_1d", from_1d)
        object.__setattr__(self, "_lengths", lengths_vec)
        object.__setattr__(self, "_inv_matrix", inv_matrix)
        object.__setattr__(self, "_image_matrix", image_matrix)
        object.__setattr__(self, "_image_inverse", image_inverse)
        object.__setattr__(self, "_image_offsets", image_offsets)
        object.__setattr__(self, "_image_shifts", image_shifts)

    @classmethod
    def cubic(cls, length: float) -> Cell:
        """Create a cubic periodic cell.

        Args:
            length: Edge length of the cube.

        Returns:
            A cubic `Cell` with all three edges equal to ``length``.
        """

        return cls(as_mx_array([length, length, length]))

    @classmethod
    def orthorhombic(cls, lengths: Sequence[float]) -> Cell:
        """Create an orthorhombic (axis-aligned) periodic cell.

        Args:
            lengths: The three box edge lengths ``(a, b, c)``.

        Returns:
            An axis-aligned `Cell`.

        Raises:
            ValueError: If ``lengths`` does not contain exactly three values.
        """

        if len(lengths) != 3:
            msg = "orthorhombic cell requires exactly three lengths"
            raise ValueError(msg)
        return cls(as_mx_array(lengths))

    @classmethod
    def triclinic(cls, matrix: Sequence[Sequence[float]]) -> Cell:
        """Create a triclinic periodic cell from row-vector cell vectors.

        Args:
            matrix: ``(3, 3)`` matrix whose rows are the three cell vectors.

        Returns:
            A `Cell` for the given (possibly non-orthogonal) box.
        """

        return cls(matrix)

    @property
    def lengths(self) -> mx.array:
        """Cell-vector lengths ``(3,)``: the Euclidean norm of each row of
        `matrix`."""

        return mx.sqrt(mx.sum(self.matrix * self.matrix, axis=1))

    @property
    def perpendicular_heights(self) -> mx.array:
        """Perpendicular distances ``(3,)`` between opposite periodic cell faces.

        For row-vector cell matrix ``H``, the height along lattice axis ``i``
        is ``1 / ||(H^-1)[:, i]||_2``. Orthorhombic cells return `lengths`.
        """

        if self.is_orthorhombic:
            return self.lengths
        return 1.0 / mx.sqrt(mx.sum(self._inv_matrix * self._inv_matrix, axis=0))

    @property
    def is_orthorhombic(self) -> bool:
        """Whether the cell is axis-aligned orthorhombic (no off-diagonal terms)."""

        return self._is_orthorhombic

    @property
    def volume(self) -> mx.array:
        """Cell volume, computed as the determinant of `matrix`."""

        matrix = self.matrix
        determinant = (
            matrix[0, 0] * (matrix[1, 1] * matrix[2, 2] - matrix[1, 2] * matrix[2, 1])
            - matrix[0, 1] * (matrix[1, 0] * matrix[2, 2] - matrix[1, 2] * matrix[2, 0])
            + matrix[0, 2] * (matrix[1, 0] * matrix[2, 1] - matrix[1, 1] * matrix[2, 0])
        )
        return determinant

    def fractional_coordinates(self, positions: mx.array) -> mx.array:
        """Map Cartesian coordinates into the fractional cell basis.

        Args:
            positions: Cartesian row-vector coordinates, shape ``(..., 3)``.

        Returns:
            Fractional coordinates (Cartesian expressed in the cell basis), with
            the same shape as ``positions``.
        """

        positions = as_mx_array(positions)
        if self._from_1d and self._lengths is not None:
            return positions / self._lengths
        if self.is_orthorhombic:
            lengths = self._lengths if self._lengths is not None else mx.diag(self.matrix)
            off_diag = self.matrix - mx.diag(lengths)
            frac_diag = positions / lengths
            return frac_diag - _matmul_3x3(frac_diag, off_diag) / lengths
        return _matmul_3x3(positions, self._inv_matrix)

    def cartesian_coordinates(self, fractional: mx.array) -> mx.array:
        """Map fractional cell coordinates back to Cartesian coordinates.

        Args:
            fractional: Fractional row-vector coordinates, shape ``(..., 3)``.

        Returns:
            Cartesian coordinates, with the same shape as ``fractional``.
        """

        fractional = as_mx_array(fractional)
        if self._from_1d and self._lengths is not None:
            return fractional * self._lengths
        if self.is_orthorhombic:
            lengths = self._lengths if self._lengths is not None else mx.diag(self.matrix)
            off_diag = self.matrix - mx.diag(lengths)
            return fractional * lengths + _matmul_3x3(fractional, off_diag)
        return _matmul_3x3(fractional, self.matrix)

    def wrap(self, positions: mx.array) -> mx.array:
        """Wrap positions back into the primary periodic cell.

        Both orthorhombic and triclinic branches subtract an integer lattice
        vector directly (``x - n @ matrix``) instead of round-tripping through
        fractional coordinates. The round-trip form ``(x @ H^-1 - floor(x @ H^-1)) @ H``
        is algebraically identical but, in float32, can nudge atoms near a cell
        boundary by up to ~1e-2. Applied every MD step, that spurious
        displacement does work against the forces and injects energy, breaking
        energy conservation over long runs. Stopping gradients only on the
        integer image index keeps the wrap a pure lattice translation and
        preserves exact gradients with respect to ``matrix``.

        Args:
            positions: Cartesian row-vector coordinates, shape ``(..., 3)``.

        Returns:
            Positions translated into the primary cell, with the same shape as
            ``positions``.
        """

        positions = as_mx_array(positions)
        if positions.size == 0:
            return positions
        if self._from_1d and self._lengths is not None:
            image = mx.stop_gradient(mx.floor(positions / self._lengths))
            return positions - self._lengths * image
        if self.is_orthorhombic:
            lengths = self._lengths if self._lengths is not None else mx.diag(self.matrix)
            off_diag = self.matrix - mx.diag(lengths)
            image = mx.stop_gradient(mx.floor(positions / lengths))
            return positions - lengths * image - _matmul_3x3(image, off_diag)
        fractional = self.fractional_coordinates(positions)
        image = mx.stop_gradient(mx.floor(fractional))
        return positions - _matmul_3x3(image, self.matrix)

    def minimum_image(self, displacement: mx.array) -> mx.array:
        """Apply the minimum-image convention to displacement vectors.

        Returns the shortest periodic image of each displacement, so that pair
        distances use the nearest copy of each atom across cell boundaries. The
        result does not depend on which vectors describe the lattice.
        Gradients are stopped only on the discrete integer lattice-image
        selection so ``mx.grad`` with respect to ``matrix`` stays exact for
        both orthorhombic and triclinic cells.

        Args:
            displacement: Cartesian displacement vectors, shape ``(..., 3)``.

        Returns:
            Minimum-image displacements, with the same shape as the input.

        Raises:
            ValueError: If the cell vectors are too skewed to find the shortest
                image in float32.
        """

        displacement = as_mx_array(displacement)
        if displacement.size == 0:
            return displacement
        if self._from_1d and self._lengths is not None:
            image = mx.stop_gradient(mx.round(displacement / self._lengths))
            return displacement - self._lengths * image
        if self.is_orthorhombic:
            lengths = self._lengths if self._lengths is not None else mx.diag(self.matrix)
            off_diag = self.matrix - mx.diag(lengths)
            image = mx.stop_gradient(mx.round(displacement / lengths))
            return displacement - lengths * image - _matmul_3x3(image, off_diag)
        if self._image_matrix is None:
            msg = "the cell vectors are too skewed to find the shortest periodic image in float32"
            raise ValueError(msg)
        fractional = _matmul_3x3(displacement, self._image_inverse)
        base_offset = mx.stop_gradient(mx.round(fractional))
        detached_base = mx.stop_gradient(displacement) - _matmul_3x3(
            base_offset, mx.stop_gradient(self._image_matrix)
        )
        offsets = self._image_offsets
        shifts = mx.stop_gradient(self._image_shifts)
        candidates = detached_base[..., None, :] + shifts
        dist_sq = mx.sum(candidates * candidates, axis=-1)
        best_index = mx.argmin(dist_sq, axis=-1)
        chosen_offset = mx.stop_gradient(offsets[best_index])
        return displacement + _matmul_3x3(chosen_offset - base_offset, self._image_matrix)


@dataclass(frozen=True)
class Atoms:
    """A collection of atoms (or particles) with MLX-backed arrays.

    Attributes:
        symbols: Per-atom chemical symbols, one entry per atom.
        positions: ``(n_atoms, 3)`` Cartesian coordinates.
        masses: ``(n_atoms,)`` per-atom masses.
        velocities: Optional ``(n_atoms, 3)`` per-atom velocities.
    """

    symbols: tuple[str, ...]
    positions: mx.array
    masses: mx.array
    velocities: mx.array | None = None

    @classmethod
    def from_sequences(
        cls,
        symbols: Sequence[str],
        positions: Sequence[Sequence[float]],
        *,
        masses: Sequence[float] | None = None,
        velocities: Sequence[Sequence[float]] | None = None,
    ) -> Atoms:
        """Build an `Atoms` collection from plain Python sequences.

        Args:
            symbols: Chemical symbols, one per atom.
            positions: ``(n_atoms, 3)`` Cartesian coordinates.
            masses: Optional per-atom masses; defaults to unit mass for every
                atom.
            velocities: Optional ``(n_atoms, 3)`` initial velocities.

        Returns:
            An `Atoms` instance with MLX-backed arrays.
        """

        atom_count = len(symbols)
        if masses is None:
            masses = [1.0] * atom_count

        return cls(
            symbols=tuple(symbols),
            positions=as_mx_array(positions),
            masses=as_mx_array(masses),
            velocities=None if velocities is None else as_mx_array(velocities),
        )

    def __post_init__(self) -> None:
        atom_count = len(self.symbols)
        if self.positions.shape != (atom_count, 3):
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if self.masses.shape != (atom_count,):
            msg = "masses must have shape (n_atoms,)"
            raise ValueError(msg)
        if self.velocities is not None and self.velocities.shape != (atom_count, 3):
            msg = "velocities must have shape (n_atoms, 3)"
            raise ValueError(msg)

    @property
    def count(self) -> int:
        """Number of atoms in the collection."""

        return len(self.symbols)
