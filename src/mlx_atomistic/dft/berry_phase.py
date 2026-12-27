"""Geometric phase of the occupied bands along one closed reciprocal string."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import pi

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.dft._compact import _CompactLaneState
from mlx_atomistic.dft._periodic_models import (
    PeriodicBandPointResult,
    PeriodicBandStructureResult,
)
from mlx_atomistic.dft.kpoints import _reciprocal_shift_if_close

# Reduced coordinates of a basis pass through float32 reciprocal vectors.
_BASIS_COORDINATE_ATOL = 1e-6
_MAX_ORTHONORMALITY_ERROR = 1e-4
# Below this value one occupied direction is almost orthogonal to its neighbor, so
# rounding and residual errors of the states can set the phase.
_MIN_LINK_SINGULAR_VALUE = 1e-2
_COLUMNS_PER_BLOCK = 8192


@dataclass(frozen=True)
class OccupiedBerryPhaseResult:
    """Berry phase of the doubly occupied spatial bands on one closed string.

    Args:
        phase_rad: Phase in radians on the branch ``(-pi, pi]``. Each spatial
            band counts once, without a factor for spin.
        axis: Reciprocal axis that the string follows.
        kpoint_count: Number of k-points, equal to the number of links.
        occupied_band_count: Number of spatial bands in the phase.
        minimum_link_singular_value: Smallest singular value of all overlap
            matrices. One means that neighboring occupied spaces agree.
        weakest_link_index: Index of the k-point where that link starts.
        sampled_indirect_gap_hartree: Lowest empty minus highest occupied
            energy over the k-points of this string.
    """

    phase_rad: float
    axis: int
    kpoint_count: int
    occupied_band_count: int
    minimum_link_singular_value: float
    weakest_link_index: int
    sampled_indirect_gap_hartree: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe summary."""

        return asdict(self)


def _link_shift(
    bands: PeriodicBandStructureResult, index: int, *, axis: int
) -> tuple[int, int, int]:
    """Return the integer that carries the next k-point onto its place in the string."""

    count = len(bands.points)
    here = bands.points[index].requested_kpoint.vector
    following = bands.points[(index + 1) % count].requested_kpoint.vector
    shift = _reciprocal_shift_if_close(
        [here[i] + (i == axis) / count - following[i] for i in range(3)]
    )
    if shift is None:
        msg = (
            f"band k-points must advance by 1/{count} along reciprocal axis {axis} through one "
            f"full period without a repeated endpoint, but the link after point {index} does not"
        )
        raise ValueError(msg)
    return shift


def _validate_string(bands: PeriodicBandStructureResult, *, axis: int) -> None:
    """Require one closed string on one cell, FFT grid and cutoff."""

    reciprocal = bands.points[0].basis.reciprocal_grid
    cell = np.asarray(reciprocal.real_grid.cell.matrix, dtype=np.float64)
    for index, (kpoint, point) in enumerate(zip(bands.kpoints, bands.points, strict=True)):
        basis, requested = point.basis, point.requested_kpoint
        if (kpoint.coordinate_system, requested.coordinate_system) != ("reduced", "reduced") or (
            kpoint.vector != requested.vector
        ):
            msg = f"band k-point {index} does not match its reduced path coordinates"
            raise ValueError(msg)
        if (
            basis.reciprocal_grid.fingerprint != reciprocal.fingerprint
            or basis.cutoff_hartree != bands.cutoff_hartree
        ):
            msg = f"band k-point {index} uses another cell, grid or cutoff"
            raise ValueError(msg)
        reduced = cell @ np.asarray(basis.kpoint_cartesian) / (2.0 * pi)
        if not np.allclose(reduced, requested.vector, rtol=0.0, atol=_BASIS_COORDINATE_ATOL):
            msg = f"the basis of band k-point {index} belongs to another k-point"
            raise ValueError(msg)
        _link_shift(bands, index, axis=axis)


def _workspace_bytes(*, points: int, bands: int, occupied: int, active: int) -> int:
    """Bound the host copies for one pair of neighboring k-points."""

    # NumPy reads evaluated MLX arrays in place. Count a copy in case it cannot.
    states = 2 * 8 * bands * active
    index_maps = 160 * active
    blocks = 48 * occupied * min(active, _COLUMNS_PER_BLOCK)
    matrices = 8 * 16 * occupied**2
    energies = 8 * 8 * points * bands
    return states + index_maps + blocks + matrices + energies + (1 << 16)


def _real_values(values: object, name: str) -> np.ndarray:
    """Return a float64 copy, after refusing a type whose cast would drop a part."""

    host = np.asarray(values)
    if not np.issubdtype(host.dtype, np.floating):
        msg = f"band {name} must be real floating-point values, got dtype {host.dtype}"
        raise ValueError(msg)
    return host.astype(np.float64)


def _sampled_gap(bands: PeriodicBandStructureResult, occupied: int) -> float:
    """Return the indirect gap of the string, or fail when the residuals can close it."""

    energies = _real_values(bands.eigenvalues, "energies")
    residuals = _real_values(bands.residuals, "residuals")
    if not (np.isfinite(energies).all() and np.isfinite(residuals).all()) or residuals.min() < 0.0:
        msg = "band energies and residuals must be finite, with nonnegative residuals"
        raise ValueError(msg)
    for index, point in enumerate(bands.points):
        eigen = point.eigen
        if not eigen.converged:
            msg = f"band k-point {index} did not converge"
            raise ValueError(msg)
        if not (
            np.array_equal(eigen.eigenvalues, energies[index])
            and np.array_equal(eigen.residuals, residuals[index])
        ):
            msg = f"band k-point {index} differs from the energies of the band structure"
            raise ValueError(msg)
    # An eigenvalue lies within one residual norm of each published float32 energy.
    uncertainty = residuals + np.finfo(np.float32).eps * np.abs(energies)
    highest = (energies + uncertainty)[:, :occupied].max()
    lowest = (energies - uncertainty)[:, occupied:].min()
    gap = float(energies[:, occupied:].min() - energies[:, :occupied].max())
    if not lowest > highest:
        msg = (
            f"the occupied and empty bands of this string are not separated, "
            f"sampled indirect gap={gap:.6e} Ha"
        )
        raise ValueError(msg)
    return gap


def _occupied_coefficients(
    point: PeriodicBandPointResult, index: int, *, bands: int, occupied: int
) -> np.ndarray:
    """Return the occupied rows of one compact state after checking their overlaps."""

    state = point.eigen._compact_coefficients
    if not isinstance(state, _CompactLaneState):
        msg = "an occupied phase requires the compact eigenvectors of the band solver"
        raise ValueError(msg)
    point.basis._validate_state(state)
    if state.vector_count != bands:
        msg = f"band k-point {index} has {state.vector_count} eigenvectors for {bands} energies"
        raise ValueError(msg)
    values = np.asarray(state.values)[:occupied]
    columns = np.arange(values.shape[1])
    error = np.abs(_overlap(values, values, columns, columns) - np.eye(occupied)).max()
    if not error <= _MAX_ORTHONORMALITY_ERROR:
        msg = f"occupied states at band k-point {index} are not orthonormal, error={error:.3e}"
        raise ValueError(msg)
    return values


def _matching_columns(
    left_g: np.ndarray, right_g: np.ndarray, shift: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Pair each left G with the right entry at G + shift, by signed integers."""

    target = left_g + np.asarray(shift, dtype=np.int64)
    low = np.minimum(target.min(axis=0), right_g.min(axis=0))
    span = np.maximum(target.max(axis=0), right_g.max(axis=0)) - low + 1
    strides = np.array([span[1] * span[2], span[2], 1])
    _, left, right = np.intersect1d(
        (target - low) @ strides,
        (right_g - low) @ strides,
        assume_unique=True,
        return_indices=True,
    )
    return left, right


def _overlap(
    left: np.ndarray, right: np.ndarray, left_columns: np.ndarray, right_columns: np.ndarray
) -> np.ndarray:
    """Return ``conj(left) @ right.T`` over paired columns in complex128."""

    overlap = np.zeros((left.shape[0], right.shape[0]), dtype=np.complex128)
    for start in range(0, left_columns.size, _COLUMNS_PER_BLOCK):
        block = slice(start, start + _COLUMNS_PER_BLOCK)
        bra = left[:, left_columns[block]].astype(np.complex128)
        ket = right[:, right_columns[block]].astype(np.complex128)
        overlap += np.conj(bra, out=bra) @ ket.T
    return overlap


def occupied_berry_phase(
    bands: PeriodicBandStructureResult,
    *,
    axis: int,
) -> OccupiedBerryPhaseResult:
    """Return the Berry phase of the occupied bands around one reciprocal period.

    The string must be the complete path of ``bands``. It advances by ``1/N``
    along one reduced axis through one period, in positive order and without
    the repeated endpoint. The first point can lie anywhere, and a coordinate
    can wrap by a reciprocal lattice vector. The function closes the string.

    The phase is ``-arg(det M_0 ... det M_(N-1))``, where ``M_j`` holds the
    overlaps of the cell-periodic occupied states at neighboring k-points.
    Mixing the occupied states at any k-point does not change it. Moving all
    atoms by a fraction ``t`` of the lattice vector ``axis`` adds ``2 pi t``
    for each occupied band. Only differences modulo ``2 pi`` have a meaning
    that does not depend on the origin.

    The checks reject an unresolved gap, states that are not orthonormal and
    neighboring spaces that nearly lose a direction. They do not show that the
    number of k-points is converged. One string gives no bulk polarization and
    no proof of a gap elsewhere in the zone.

    Args:
        bands: Live result of `run_periodic_band_structure` with at least one
            empty band above the occupied ones.
        axis: Reciprocal axis of the string, 0, 1 or 2.

    Returns:
        Phase, counts, weakest link and sampled gap, without any states.

    Raises:
        ValueError: If the bands, their path or their basis data do not form
            one closed string of separated and converged occupied states.
        MemoryError: If the shared compute budget refuses the workspace.
    """

    if not isinstance(bands, PeriodicBandStructureResult):
        msg = "bands must be the PeriodicBandStructureResult of run_periodic_band_structure"
        raise ValueError(msg)
    if type(axis) is not int or axis not in (0, 1, 2):
        msg = "axis must be 0, 1 or 2"
        raise ValueError(msg)
    count = len(bands.points)
    if count < 2 or len(bands.kpoints) != count:
        msg = "a closed string requires at least two k-points and one band result for each"
        raise ValueError(msg)
    occupied = bands.occupied_band_count
    shape = tuple(bands.eigenvalues.shape)
    if len(shape) != 2 or shape[0] != count or tuple(bands.residuals.shape) != shape:
        msg = "band energies and residuals must have one row for each k-point"
        raise ValueError(msg)
    if type(occupied) is not int or not 0 < occupied < shape[1]:
        msg = "an occupied phase requires at least one occupied and one empty band"
        raise ValueError(msg)
    _admission.admit(
        additional_bytes=_workspace_bytes(
            points=count,
            bands=shape[1],
            occupied=occupied,
            active=max(point.basis.active_count for point in bands.points),
        )
    )

    _validate_string(bands, axis=axis)
    gap = _sampled_gap(bands, occupied)
    rotation = 1.0 + 0.0j
    weakest, weakest_index = np.inf, 0
    left = _occupied_coefficients(bands.points[0], 0, bands=shape[1], occupied=occupied)
    for index in range(count):
        following = (index + 1) % count
        right = _occupied_coefficients(
            bands.points[following], following, bands=shape[1], occupied=occupied
        )
        columns = _matching_columns(
            bands.points[index].basis._layout._active_integer_g_np,
            bands.points[following].basis._layout._active_integer_g_np,
            _link_shift(bands, index, axis=axis),
        )
        overlap = _overlap(left, right, *columns)
        smallest = float(np.linalg.svd(overlap, compute_uv=False).min())
        if not smallest >= _MIN_LINK_SINGULAR_VALUE:
            msg = (
                f"the occupied spaces after band k-point {index} nearly lose a direction, "
                f"singular value={smallest:.3e}, use a denser string"
            )
            raise ValueError(msg)
        if smallest < weakest:
            weakest, weakest_index = smallest, index
        rotation *= np.linalg.slogdet(overlap)[0]
        rotation /= abs(rotation)
        left = right
    phase = -float(np.angle(rotation))
    return OccupiedBerryPhaseResult(
        phase_rad=pi if phase == -pi else phase,
        axis=axis,
        kpoint_count=count,
        occupied_band_count=occupied,
        minimum_link_singular_value=weakest,
        weakest_link_index=weakest_index,
        sampled_indirect_gap_hartree=gap,
    )
