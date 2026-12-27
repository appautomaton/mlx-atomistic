"""Geometric phase of the occupied bands along closed reciprocal strings."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from math import pi, prod

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.dft._compact import _CompactLaneState
from mlx_atomistic.dft._periodic_models import (
    PeriodicBandPointResult,
    PeriodicBandStructureResult,
)
from mlx_atomistic.dft.grids import ReciprocalGrid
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


@dataclass(frozen=True)
class OccupiedBerryPhaseChangeResult:
    """Mean change of the occupied phase between two band results on one mesh.

    Args:
        mesh_shape: Number of k-points along each reciprocal axis.
        occupied_band_count: Number of spatial bands in each phase.
        mean_phase_change_rad: Final minus initial phase in radians for each
            reciprocal axis, averaged over its strings. Each spatial band
            counts once, without a factor for spin.
        largest_phase_step_rad: Largest absolute change of a single string.
        minimum_link_singular_value: Smallest singular value of all overlap
            matrices at both ends.
        sampled_indirect_gap_hartree: Smaller indirect gap of the two meshes.
    """

    mesh_shape: tuple[int, int, int]
    occupied_band_count: int
    mean_phase_change_rad: tuple[float, float, float]
    largest_phase_step_rad: float
    minimum_link_singular_value: float
    sampled_indirect_gap_hartree: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe summary."""

        return asdict(self)


def _band_counts(bands: object) -> tuple[int, int, int]:
    """Return the k-point, band and occupied counts from metadata alone."""

    if not isinstance(bands, PeriodicBandStructureResult):
        msg = "bands must be the PeriodicBandStructureResult of run_periodic_band_structure"
        raise ValueError(msg)
    count = len(bands.points)
    shape = tuple(bands.eigenvalues.shape)
    if (
        len(shape) != 2
        or not shape[0] == count == len(bands.kpoints)
        or tuple(bands.residuals.shape) != shape
    ):
        msg = "band energies, residuals and results must have one row for each k-point"
        raise ValueError(msg)
    occupied = bands.occupied_band_count
    if type(occupied) is not int or not 0 < occupied < shape[1]:
        msg = "an occupied phase requires at least one occupied and one empty band"
        raise ValueError(msg)
    return count, shape[1], occupied


def _link_offset(
    here: PeriodicBandPointResult,
    following: PeriodicBandPointResult,
    *,
    axis: int,
    count: int,
) -> list[float]:
    """Return the step of ``1/count`` minus the stored one, an integer on a valid string."""

    start, end = here.requested_kpoint.vector, following.requested_kpoint.vector
    return [start[i] + (i == axis) / count - end[i] for i in range(3)]


def _validate_point(
    bands: PeriodicBandStructureResult, index: int, reciprocal: ReciprocalGrid
) -> None:
    """Require the shared cell, FFT grid and cutoff, and coherent k-point metadata."""

    kpoint, point = bands.kpoints[index], bands.points[index]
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
    cell = np.asarray(reciprocal.real_grid.cell.matrix, dtype=np.float64)
    reduced = cell @ np.asarray(basis.kpoint_cartesian) / (2.0 * pi)
    if not np.allclose(reduced, requested.vector, rtol=0.0, atol=_BASIS_COORDINATE_ATOL):
        msg = f"the basis of band k-point {index} belongs to another k-point"
        raise ValueError(msg)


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
    """Return the indirect gap over all k-points, or fail when the residuals can close it."""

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
            f"the occupied and empty bands at these k-points are not separated, "
            f"sampled indirect gap={gap:.6e} Ha"
        )
        raise ValueError(msg)
    return gap


def _occupied_coefficients(point: PeriodicBandPointResult, occupied: int) -> np.ndarray:
    """Return the occupied rows of one compact state, read in place when possible."""

    return np.asarray(point.eigen._compact_coefficients.values)[:occupied]


def _validate_states(bands: PeriodicBandStructureResult, *, solved: int, occupied: int) -> None:
    """Require orthonormal occupied eigenvectors of the band solver at every k-point."""

    for index, point in enumerate(bands.points):
        state = point.eigen._compact_coefficients
        if not isinstance(state, _CompactLaneState):
            msg = "an occupied phase requires the compact eigenvectors of the band solver"
            raise ValueError(msg)
        point.basis._validate_state(state)
        if state.vector_count != solved:
            msg = f"band k-point {index} has {state.vector_count} eigenvectors for {solved} bands"
            raise ValueError(msg)
        values = _occupied_coefficients(point, occupied)
        columns = np.arange(values.shape[1])
        error = np.abs(_overlap(values, values, columns, columns) - np.eye(occupied)).max()
        if not error <= _MAX_ORTHONORMALITY_ERROR:
            msg = f"occupied states at band k-point {index} are not orthonormal, error={error:.3e}"
            raise ValueError(msg)


def _matching_columns(
    left_g: np.ndarray, right_g: np.ndarray, shift: Sequence[int]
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


def _string_rotation(
    bands: PeriodicBandStructureResult, order: Sequence[int], *, axis: int, occupied: int
) -> tuple[complex, float, int]:
    """Return the unit determinant product of a closed string and its weakest link."""

    count = len(order)
    rotation = 1.0 + 0.0j
    weakest, weakest_index = np.inf, 0
    here = bands.points[order[0]]
    left = _occupied_coefficients(here, occupied)
    for position in range(count):
        index = int(order[position])
        following = bands.points[order[(position + 1) % count]]
        right = _occupied_coefficients(following, occupied)
        columns = _matching_columns(
            here.basis._layout._active_integer_g_np,
            following.basis._layout._active_integer_g_np,
            [round(x) for x in _link_offset(here, following, axis=axis, count=count)],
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
        here, left = following, right
    return rotation, weakest, weakest_index


def _phase(rotation: complex) -> float:
    """Return minus the argument on the branch ``(-pi, pi]``."""

    phase = -float(np.angle(rotation))
    return pi if phase == -pi else phase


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

    count, solved, occupied = _band_counts(bands)
    if type(axis) is not int or axis not in (0, 1, 2):
        msg = "axis must be 0, 1 or 2"
        raise ValueError(msg)
    if count < 2:
        msg = "a closed string requires at least two k-points"
        raise ValueError(msg)
    _admission.admit(
        additional_bytes=_workspace_bytes(
            points=count,
            bands=solved,
            occupied=occupied,
            active=max(point.basis.active_count for point in bands.points),
        )
    )

    reciprocal = bands.points[0].basis.reciprocal_grid
    for index, point in enumerate(bands.points):
        _validate_point(bands, index, reciprocal)
        following = bands.points[(index + 1) % count]
        offset = _link_offset(point, following, axis=axis, count=count)
        if _reciprocal_shift_if_close(offset) is None:
            msg = (
                f"band k-points must advance by 1/{count} along reciprocal axis {axis} through "
                f"one full period without a repeated endpoint, but the link after point {index} "
                "does not"
            )
            raise ValueError(msg)
    gap = _sampled_gap(bands, occupied)
    _validate_states(bands, solved=solved, occupied=occupied)
    rotation, weakest, weakest_index = _string_rotation(
        bands, range(count), axis=axis, occupied=occupied
    )
    return OccupiedBerryPhaseResult(
        phase_rad=_phase(rotation),
        axis=axis,
        kpoint_count=count,
        occupied_band_count=occupied,
        minimum_link_singular_value=weakest,
        weakest_link_index=weakest_index,
        sampled_indirect_gap_hartree=gap,
    )


@contextmanager
def _named(label: str) -> Iterator[None]:
    """Say which of two band results an input error belongs to."""

    try:
        yield
    except ValueError as error:
        raise ValueError(f"{label} bands: {error}") from None


def _mesh_positions(
    bands: PeriodicBandStructureResult,
    mesh_shape: tuple[int, int, int],
    *,
    origin: tuple[float, float, float],
    reciprocal: ReciprocalGrid,
) -> np.ndarray:
    """Return the band index at each mesh position, for points in any order."""

    positions = np.full(mesh_shape, -1, dtype=np.int64)
    for index, point in enumerate(bands.points):
        _validate_point(bands, index, reciprocal)
        offset = [x - start for x, start in zip(point.requested_kpoint.vector, origin, strict=True)]
        nearest = [round(x * size) for x, size in zip(offset, mesh_shape, strict=True)]
        distance = [x - n / size for x, n, size in zip(offset, nearest, mesh_shape, strict=True)]
        if _reciprocal_shift_if_close(distance) is None:
            msg = f"band k-point {index} is not on the uniform mesh of the first initial k-point"
            raise ValueError(msg)
        position = tuple(n % size for n, size in zip(nearest, mesh_shape, strict=True))
        if positions[position] >= 0:
            msg = f"band k-points {positions[position]} and {index} share one mesh position"
            raise ValueError(msg)
        positions[position] = index
    return positions


def occupied_berry_phase_change(
    initial: PeriodicBandStructureResult,
    final: PeriodicBandStructureResult,
    *,
    mesh_shape: tuple[int, int, int],
    max_phase_step_rad: float,
) -> OccupiedBerryPhaseChangeResult:
    """Return the mean change of the occupied phase between two nearby band sets.

    Both results must cover the same complete uniform mesh of k-points. The
    points can come in any order and can differ by reciprocal lattice vectors.
    Along each reciprocal axis the function takes the phase of
    `occupied_berry_phase` on every string and pairs the strings at equal
    transverse coordinates. It reduces each difference to ``(-pi, pi]`` before
    the average, so a string that crosses the branch does no harm. All strings
    have equal weight.

    A difference is known only modulo ``2 pi``. ``max_phase_step_rad`` states
    how far one string can move between the two results. A larger change is
    refused, but two endpoints cannot show that a string did not wind around.

    The caller is responsible for two results of the same model and electron
    number, connected by a short insulating path. The result is a numerical
    comparison. It contains no ionic term and is not a bulk polarization or an
    effective charge.

    Args:
        initial: Live band result on the complete mesh, with at least one
            empty band.
        final: Band result of the changed structure on the same mesh, cell,
            grid and cutoff.
        mesh_shape: Number of k-points along each reciprocal axis, at least 2.
        max_phase_step_rad: Largest accepted change of one string, between 0
            and ``pi``.

    Returns:
        Mean change for each axis with the largest step, weakest link and
        smaller sampled gap, without any states.

    Raises:
        ValueError: If a band set or its mesh is invalid, the two do not match,
            or one string changes by more than ``max_phase_step_rad``.
        MemoryError: If the shared compute budget refuses the workspace.
    """

    counts = []
    for label, bands in (("initial", initial), ("final", final)):
        with _named(label):
            counts.append(_band_counts(bands))
    if (
        not isinstance(mesh_shape, tuple | list)
        or len(mesh_shape) != 3
        or any(type(size) is not int or size < 2 for size in mesh_shape)
    ):
        msg = "mesh_shape must hold three integers of at least 2"
        raise ValueError(msg)
    if (
        isinstance(max_phase_step_rad, bool)
        or not isinstance(max_phase_step_rad, int | float)
        or not 0.0 < max_phase_step_rad < pi
    ):
        msg = "max_phase_step_rad must lie between 0 and pi"
        raise ValueError(msg)
    shape = tuple(mesh_shape)
    count, _, occupied = counts[0]
    if count != prod(shape) or counts[1][0] != count:
        msg = (
            f"a {shape} mesh has {prod(shape)} k-points, but the initial and final bands have "
            f"{count} and {counts[1][0]}"
        )
        raise ValueError(msg)
    if counts[1][2] != occupied or final.cutoff_hartree != initial.cutoff_hartree:
        msg = "the initial and final bands must have one occupied count and one cutoff"
        raise ValueError(msg)
    # Two index maps and the reordered copy of each one accompany the link scratch.
    _admission.admit(
        additional_bytes=4 * 8 * count
        + _workspace_bytes(
            points=count,
            bands=max(solved for _, solved, _ in counts),
            occupied=occupied,
            active=max(
                point.basis.active_count for bands in (initial, final) for point in bands.points
            ),
        )
    )

    origin = initial.points[0].requested_kpoint.vector
    reciprocal = initial.points[0].basis.reciprocal_grid
    positions, gaps = [], []
    for (label, bands), (_, solved, _) in zip(
        (("initial", initial), ("final", final)), counts, strict=True
    ):
        with _named(label):
            positions.append(_mesh_positions(bands, shape, origin=origin, reciprocal=reciprocal))
            gaps.append(_sampled_gap(bands, occupied))
            _validate_states(bands, solved=solved, occupied=occupied)
    means = []
    largest, weakest = 0.0, np.inf
    for axis, size in enumerate(shape):
        strings = [np.moveaxis(indices, axis, -1).reshape(-1, size) for indices in positions]
        total = 0.0
        for first, second in zip(*strings, strict=True):
            with _named("initial"):
                before, link_before, _ = _string_rotation(
                    initial, first, axis=axis, occupied=occupied
                )
            with _named("final"):
                after, link_after, _ = _string_rotation(final, second, axis=axis, occupied=occupied)
            step = _phase(after * before.conjugate())
            if abs(step) > max_phase_step_rad:
                msg = (
                    f"the string through initial band k-point {first[0]} along reciprocal axis "
                    f"{axis} changes by {step:.6e} rad, more than max_phase_step_rad"
                )
                raise ValueError(msg)
            total += step
            largest = max(largest, abs(step))
            weakest = min(weakest, link_before, link_after)
        means.append(total / (count // size))
    return OccupiedBerryPhaseChangeResult(
        mesh_shape=shape,
        occupied_band_count=occupied,
        mean_phase_change_rad=tuple(means),
        largest_phase_step_rad=largest,
        minimum_link_singular_value=weakest,
        sampled_indirect_gap_hartree=min(gaps),
    )
