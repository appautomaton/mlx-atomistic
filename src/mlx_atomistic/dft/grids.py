"""Real- and reciprocal-space grids for toy plane-wave DFT."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import floor, pi, sqrt

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell, as_mx_array


def _next_smooth_fft_size(minimum: int) -> int:
    """Return the smallest integer >= max(2, minimum) with factors in {2, 3, 5}."""

    candidate = max(2, int(minimum))
    while True:
        reduced = candidate
        for factor in (2, 3, 5):
            while reduced % factor == 0:
                reduced //= factor
        if reduced == 1:
            return candidate
        candidate += 1


def recommend_fft_grid(
    cell: Cell | Sequence[float] | Sequence[Sequence[float]],
    cutoff_hartree: float,
    *,
    density_factor: float = 2.0,
) -> tuple[int, int, int]:
    """Recommend an FFT-friendly 5-smooth 3D grid shape for a plane-wave cutoff.

    The minimum grid count along each cell vector ``a_i`` follows the standard
    dual-grid plane-wave rule ``2 * floor(sqrt(2 * E_cut) * |a_i| / (2 * pi) *
    density_factor) + 1`` and rounds up to the next ``2^a * 3^b * 5^c`` integer
    so the resulting grid avoids density aliasing and passes `PlaneWaveBasis`
    validation.

    Args:
        cell: Periodic `Cell`, three orthorhombic lengths, or a 3 by 3
            row-vector cell matrix in bohr.
        cutoff_hartree: Plane-wave kinetic energy cutoff in Hartree.
        density_factor: Reciprocal-radius multiplier relative to the
            wavefunction cutoff radius. Defaults to ``2.0`` for aliasing-free
            charge densities.

    Returns:
        Three 5-smooth positive integers ``(nx, ny, nz)`` suitable for
        `RealSpaceGrid` and `PlaneWaveBasis`.

    Raises:
        ValueError: If ``cutoff_hartree`` is not finite and positive,
            ``density_factor`` is below ``1.0``, or cell lengths are invalid.
    """

    if (
        isinstance(cutoff_hartree, (bool, np.bool_))
        or not isinstance(cutoff_hartree, (int, float, np.integer, np.floating))
        or not np.isfinite(float(cutoff_hartree))
        or float(cutoff_hartree) <= 0.0
    ):
        msg = "cutoff_hartree must be finite and positive"
        raise ValueError(msg)
    if (
        isinstance(density_factor, (bool, np.bool_))
        or not isinstance(density_factor, (int, float, np.integer, np.floating))
        or not np.isfinite(float(density_factor))
        or float(density_factor) < 1.0
    ):
        msg = "density_factor must be finite and at least 1.0"
        raise ValueError(msg)
    parsed_cell = cell if isinstance(cell, Cell) else Cell(cell)
    lengths = np.asarray(parsed_cell.lengths, dtype=np.float64)
    if np.any(lengths <= 0.0) or not np.isfinite(lengths).all():
        msg = "cell lengths must be finite and positive"
        raise ValueError(msg)
    g_max = sqrt(2.0 * float(cutoff_hartree))
    scale = g_max * float(density_factor) / (2.0 * pi)
    counts = tuple(
        _next_smooth_fft_size(2 * int(floor(scale * float(length))) + 1)
        for length in lengths
    )
    return (counts[0], counts[1], counts[2])


def _shape_tuple(shape: Sequence[int]) -> tuple[int, int, int]:
    if len(shape) != 3:
        msg = "grid shape must contain exactly three dimensions"
        raise ValueError(msg)
    parsed = tuple(int(item) for item in shape)
    if any(item <= 0 for item in parsed):
        msg = "grid shape dimensions must be positive"
        raise ValueError(msg)
    return parsed


@dataclass(frozen=True)
class RealSpaceGrid:
    """Uniform fractional real-space grid in a periodic cell."""

    shape: tuple[int, int, int]
    cell: Cell

    def __init__(
        self,
        shape: Sequence[int],
        cell: Cell | Sequence[float] | Sequence[Sequence[float]],
    ):
        object.__setattr__(self, "shape", _shape_tuple(shape))
        parsed_cell = cell if isinstance(cell, Cell) else Cell(cell)
        object.__setattr__(self, "cell", parsed_cell)
        lengths = np.array(parsed_cell.lengths, dtype=np.float64)
        if np.any(lengths <= 0.0):
            msg = "cell lengths must be positive"
            raise ValueError(msg)

    @property
    def ndim(self) -> int:
        """Number of grid dimensions."""

        return 3

    @property
    def size(self) -> int:
        """Total number of grid points."""

        return int(np.prod(self.shape))

    @property
    def lengths(self) -> mx.array:
        """Cell lengths in atomic units."""

        return self.cell.lengths

    @property
    def spacing(self) -> mx.array:
        """Grid-vector step lengths in atomic units."""

        return self.cell.lengths / as_mx_array(self.shape)

    @property
    def volume(self) -> float:
        """Cell volume in bohr cubed."""

        if self.cell.is_orthorhombic:
            return float(np.prod(np.array(self.cell.lengths, dtype=np.float64)))
        return float(np.linalg.det(np.asarray(self.cell.matrix, dtype=np.float64)))

    @property
    def dv(self) -> float:
        """Volume represented by one grid point."""

        return self.volume / self.size

    def coordinates(self) -> mx.array:
        """Return cell-centered Cartesian grid coordinates with shape ``(*shape, 3)``."""

        if self.cell.is_orthorhombic:
            lengths = np.array(self.cell.lengths, dtype=np.float64)
            axes = [
                (np.arange(count, dtype=np.float64) + 0.5) * length / count
                for count, length in zip(self.shape, lengths, strict=True)
            ]
            mesh = np.meshgrid(*axes, indexing="ij")
            coordinates = np.stack(mesh, axis=-1)
        else:
            axes = [
                (np.arange(count, dtype=np.float64) + 0.5) / count
                for count in self.shape
            ]
            fractional = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
            coordinates = fractional @ np.asarray(self.cell.matrix, dtype=np.float64)
        return as_mx_array(coordinates.astype(np.float32))


def _fft_integer_g(shape: tuple[int, int, int]) -> mx.array:
    integer_axes = []
    for count in shape:
        indices = mx.arange(count, dtype=mx.int32)
        integer_axes.append(
            mx.where(indices <= (count - 1) // 2, indices, indices - count)
        )
    return mx.stack(
        [
            mx.broadcast_to(integer_axes[0][:, None, None], shape),
            mx.broadcast_to(integer_axes[1][None, :, None], shape),
            mx.broadcast_to(integer_axes[2][None, None, :], shape),
        ],
        axis=-1,
    )


def _reciprocal_fingerprint(grid: RealSpaceGrid) -> str:
    digest = sha256()
    digest.update(b"mlx-atomistic.reciprocal-grid.v1\0")
    digest.update(np.asarray(grid.shape, dtype=np.int64).tobytes())
    digest.update(np.asarray(grid.cell.matrix, dtype=np.float64).tobytes())
    digest.update(b"exact-numpy-fftfreq-integer-order-v1\0")
    return digest.hexdigest()


@dataclass(frozen=True, init=False)
class ReciprocalGrid:
    """Reciprocal-space vectors matching a `RealSpaceGrid` FFT layout."""

    real_grid: RealSpaceGrid
    vectors: mx.array
    g2: mx.array
    zero_mask: mx.array
    integer_g: mx.array
    basis_matrix: mx.array
    fingerprint: str

    def __init__(
        self,
        real_grid: RealSpaceGrid,
        vectors: mx.array,
        g2: mx.array,
        zero_mask: mx.array,
        integer_g: mx.array | None = None,
        basis_matrix: mx.array | None = None,
        fingerprint: str | None = None,
    ) -> None:
        object.__setattr__(self, "real_grid", real_grid)
        object.__setattr__(self, "vectors", mx.array(vectors))
        object.__setattr__(self, "g2", mx.array(g2))
        object.__setattr__(self, "zero_mask", mx.array(zero_mask))
        object.__setattr__(
            self,
            "integer_g",
            _fft_integer_g(real_grid.shape) if integer_g is None else mx.array(integer_g),
        )
        reciprocal = (
            2.0
            * pi
            * np.linalg.inv(np.asarray(real_grid.cell.matrix, dtype=np.float64)).T
        )
        object.__setattr__(
            self,
            "basis_matrix",
            mx.array(reciprocal.astype(np.float32))
            if basis_matrix is None
            else mx.array(basis_matrix),
        )
        object.__setattr__(
            self,
            "fingerprint",
            _reciprocal_fingerprint(real_grid) if fingerprint is None else fingerprint,
        )

    @classmethod
    def from_real_space(cls, grid: RealSpaceGrid) -> ReciprocalGrid:
        """Build reciprocal vectors in exact NumPy FFT frequency order.

        Args:
            grid: Real-space grid whose FFT ordering and cell define the
                reciprocal descriptor.

        Returns:
            Reciprocal metadata with exact integer ``G`` coordinates and a
            deterministic grid fingerprint.
        """

        integer_g = _fft_integer_g(grid.shape)
        basis_matrix = (
            2.0
            * pi
            * np.linalg.inv(np.asarray(grid.cell.matrix, dtype=np.float64)).T
        ).astype(np.float32)
        if grid.cell.is_orthorhombic:
            spacing = np.asarray(grid.spacing, dtype=np.float64)
            reciprocal_axes = [
                mx.array(
                    (2.0 * pi * np.fft.fftfreq(count, d=delta)).astype(np.float32)
                )
                for count, delta in zip(grid.shape, spacing, strict=True)
            ]
            vectors = mx.stack(
                [
                    mx.broadcast_to(reciprocal_axes[0][:, None, None], grid.shape),
                    mx.broadcast_to(reciprocal_axes[1][None, :, None], grid.shape),
                    mx.broadcast_to(reciprocal_axes[2][None, None, :], grid.shape),
                ],
                axis=-1,
            )
        else:
            ig = integer_g.astype(mx.float32)
            bm = mx.array(basis_matrix)
            vectors = (
                ig[..., 0:1] * bm[0, :]
                + ig[..., 1:2] * bm[1, :]
                + ig[..., 2:3] * bm[2, :]
            )
        g2 = mx.sum(vectors * vectors, axis=-1)
        return cls(
            real_grid=grid,
            vectors=vectors,
            g2=g2,
            zero_mask=g2 == 0.0,
            integer_g=integer_g,
            basis_matrix=mx.array(basis_matrix),
            fingerprint=_reciprocal_fingerprint(grid),
        )
