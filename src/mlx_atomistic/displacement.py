"""Tracer and collective charge mean squared displacement from in-memory frames."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from operator import length_hint
from typing import Literal, NamedTuple

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._nearest_image import IMAGE_OFFSETS, prepare_cell
from mlx_atomistic._species_transport import (
    SpeciesChargeDisplacement,
    SpeciesConductivityFit,
    SpeciesFits,
    SpeciesSums,
    check_common_frame,
    check_species_sums,
    fit_workspace_bytes,
    inspect_species,
    read_species,
    resolve_drift_correction,
    species_workspace_bytes,
)
from mlx_atomistic.core import Cell

_TRICLINIC_OFFSETS: np.ndarray = IMAGE_OFFSETS[1:]
_LAZY_SEQ_PRECHECK = 1_048_576
_CHARGES_EAGER_LIMIT = 1024
# First number of results for frames of unknown length. It doubles when they are used up.
_STREAM_FRAMES = 1024
_DECOMPOSITION_CHUNK = 65_536
_ELEMENTARY_CHARGE_C = 1.602176634e-19
_BOLTZMANN_J_PER_K = 1.380649e-23
_CONDUCTIVITY_NUMERATOR = (_ELEMENTARY_CHARGE_C * _ELEMENTARY_CHARGE_C) * 1e22
# Cell vectors rounded to float32 change the volume by a few float32 epsilons, and by more for
# skewed vectors.
_VOLUME_RTOL = 64.0 * float(np.finfo(np.float32).eps)
_UNSET = object()


@dataclass(frozen=True)
class CollectiveChargeDisplacement:
    """Multi-time-origin collective charge displacement with self and cross terms.

    Attributes:
        lag_times: Read-only float64 lag times with shape ``(n_lags,)``, equal
            to each requested lag index multiplied by ``frame_interval`` in the
            caller's time unit.
        origin_counts: Read-only int64 number of time origins averaged at each
            requested lag, with shape ``(n_lags,)``. Entry ``k`` equals
            ``n_frames - lags[k]``.
        total_mean_squared: Read-only float64 mean squared norm of the
            collective charge displacement vector
            ``M(t) = sum_i q_i * d_i(t)``, averaged over every available time
            origin at each requested lag, with shape ``(n_lags,)``. The unit is
            the caller's ``(charge * length)^2``, and lag 0 is exact zero.
        self_mean_squared: Read-only float64 self (uncorrelated) contribution
            ``< sum_i q_i^2 * |d_i(t + k) - d_i(t)|^2 >``, averaged over every
            available time origin at each requested lag, with shape
            ``(n_lags,)``. The unit is the caller's ``(charge * length)^2``,
            and lag 0 is exact zero.
        cross_mean_squared: Read-only float64 signed distinct (cross)
            correlation term ``total_mean_squared - self_mean_squared``, equal
            to the time-origin average of
            ``sum_{i != j} q_i * q_j * (d_i(t + k) - d_i(t)) . (d_j(t + k) - d_j(t))``,
            with shape ``(n_lags,)``. The unit is the caller's
            ``(charge * length)^2``, and lag 0 is exact zero.
        net_charge: Arithmetic sum ``sum_i q_i`` of the selected particle
            charges in the caller's charge unit. A nonzero value indicates that
            uniform translational drift of the selected group contributes to
            ``total_mean_squared``.
        largest_step: Largest unwrapped distance any tracked particle (selected
            charged particles and any ``drift_reference`` particles) moved
            between two adjacent frames before drift subtraction, in the input
            length unit.
        species: The same displacements split by species as a
            `SpeciesChargeDisplacement`, or ``None`` when no species were given.
        cell_volume: Volume of the fixed ``cell`` in the input length unit cubed,
            or ``None`` when no cell was given. It has to be converted with the
            other values when a record is converted to other units.
        drift_correction: Kind of the subtracted mean motion and number of
            particles in the reference group (``"none"``,
            ``"mean of N particles"``, or ``"weighted mean of N particles"``),
            or ``None`` when provenance is not recorded. Preserves the
            distinction between a known absence of subtraction (``"none"``) and
            missing provenance (``None``). An equal count cannot verify equal
            reference particles or weights.
    """

    lag_times: np.ndarray
    origin_counts: np.ndarray
    total_mean_squared: np.ndarray
    self_mean_squared: np.ndarray
    cross_mean_squared: np.ndarray
    net_charge: float
    largest_step: float
    species: SpeciesChargeDisplacement | None = None
    cell_volume: float | None = None
    drift_correction: str | None = None


@dataclass(frozen=True)
class MultiOriginTracerDisplacement:
    """Multi-time-origin mean squared displacement of tracer particles.

    Attributes:
        lag_times: Read-only float64 lag times with shape ``(n_lags,)``, equal
            to each requested lag index multiplied by ``frame_interval`` in the
            caller's time unit.
        origin_counts: Read-only int64 number of time origins averaged at each
            requested lag, with shape ``(n_lags,)``. Entry ``k`` equals
            ``n_frames - lags[k]``. With common origins every entry equals
            ``n_frames - max(lags)``.
        mean_squared: Read-only float64 mean squared displacement averaged over
            the counted time origins and selected tracers at each requested
            lag, with shape ``(n_lags,)``. The unit is the squared length unit
            of the input, and lag 0 is exact zero.
        largest_step: Largest unwrapped distance any tracked particle (tracers
            and any ``drift_reference`` particles) moved between two adjacent
            frames before drift subtraction, in the input length unit.
        drift_correction: Kind of the subtracted mean motion and number of
            particles in the reference group (``"none"``,
            ``"mean of N particles"``, or ``"weighted mean of N particles"``),
            or ``None`` when not recorded. A matching description cannot certify
            reference particle identities or weights.
        displacement_tensor: Read-only float64 mean of the outer product of
            each displacement vector with itself, with shape
            ``(n_lags, 3, 3)`` in the squared length unit, or ``None`` when not
            requested. It averages the same displacements as ``mean_squared``,
            which is its trace up to rounding.
        origin_mode: Choice of the time origins, ``"all"`` or ``"common"``, or
            ``None`` when not recorded.
        mean_fourth_power: Read-only float64 mean of the fourth power of the
            displacement length, with shape ``(n_lags,)`` in the fourth power of
            the length unit, or ``None`` when not requested. It averages the
            same displacements as ``mean_squared``.
        non_gaussian_parameter: Read-only float64 value of
            ``3 <r**4> / (5 <r**2>**2) - 1`` at each lag, with shape
            ``(n_lags,)``, or ``None`` when not requested. It is NaN where
            ``mean_squared`` is zero, which includes lag 0.
    """

    lag_times: np.ndarray
    origin_counts: np.ndarray
    mean_squared: np.ndarray
    largest_step: float
    drift_correction: str | None = None
    displacement_tensor: np.ndarray | None = None
    origin_mode: str | None = None
    mean_fourth_power: np.ndarray | None = None
    non_gaussian_parameter: np.ndarray | None = None


@dataclass(frozen=True)
class TracerWindowFit:
    """Linear-window fit summary of 3D multi-origin tracer MSD curves.

    Attributes:
        lag_times: Read-only float64 sorted lag times selected in the window,
            shape ``(n_points,)``, in the caller's time unit.
        apparent_diffusivities: Read-only float64 signed ``slope / 6`` fit per
            replica, shape ``(n_replicas,)``, in ``length^2 / time``.
        intercepts: Read-only float64 free intercepts per replica, shape
            ``(n_replicas,)``, in the squared length unit.
        mean_apparent_diffusivity: Signed arithmetic mean of
            ``apparent_diffusivities`` across replicas.
        standard_error: Between-replica standard error of the mean
            (``std(ddof=1) / sqrt(n_replicas)``), or ``None`` for one replica.
        early_apparent_diffusivities: Read-only float64 signed ``slope / 6``
            from the early half of the window per replica.
        late_apparent_diffusivities: Read-only float64 signed ``slope / 6``
            from the late half of the window per replica.
        mean_early_apparent_diffusivity: Arithmetic mean of
            ``early_apparent_diffusivities``.
        mean_late_apparent_diffusivity: Arithmetic mean of
            ``late_apparent_diffusivities``.
        weighting: Weights of the lag times in every fit, ``"uniform"`` or
            ``"inverse_time"``.
    """

    lag_times: np.ndarray
    apparent_diffusivities: np.ndarray
    intercepts: np.ndarray
    mean_apparent_diffusivity: float
    standard_error: float | None
    early_apparent_diffusivities: np.ndarray
    late_apparent_diffusivities: np.ndarray
    mean_early_apparent_diffusivity: float
    mean_late_apparent_diffusivity: float
    weighting: str = "uniform"


@dataclass(frozen=True)
class CollectiveConductivityFit:
    """Linear-window apparent conductivity fit from 3D collective charge MSDs.

    Attributes:
        lag_times: Read-only float64 sorted lag times selected in the window,
            shape ``(n_points,)``, in ps.
        volume_angstrom3: Caller-provided common fixed cell volume in cubic
            Angstrom.
        temperature_k: Caller-provided temperature in kelvin.
        reference_frame: Caller-declared physical reference frame label, or
            ``None`` when omitted for charge-neutral selections.
        apparent_conductivities: Read-only float64 signed apparent total
            (collective) ionic conductivity per replica in S/m, shape
            ``(n_replicas,)``.
        self_conductivities: Read-only float64 signed apparent self
            (uncorrelated) conductivity per replica in S/m, shape
            ``(n_replicas,)``.
        distinct_conductivities: Read-only float64 signed apparent distinct
            (cross) conductivity per replica in S/m, shape ``(n_replicas,)``.
        total_intercepts: Read-only float64 free intercepts of
            ``total_mean_squared`` per replica in ``e^2 * Angstrom^2``.
        self_intercepts: Read-only float64 free intercepts of
            ``self_mean_squared`` per replica in ``e^2 * Angstrom^2``.
        distinct_intercepts: Read-only float64 free intercepts of
            ``cross_mean_squared`` per replica in ``e^2 * Angstrom^2``.
        mean_apparent_conductivity: Signed arithmetic mean of
            ``apparent_conductivities`` across replicas in S/m.
        standard_error: Between-replica standard error of the mean of
            ``apparent_conductivities`` in S/m, or ``None`` for one replica.
        mean_self_conductivity: Signed arithmetic mean of
            ``self_conductivities`` across replicas in S/m.
        self_standard_error: Between-replica standard error of the mean of
            ``self_conductivities`` in S/m, or ``None`` for one replica.
        mean_distinct_conductivity: Signed arithmetic mean of
            ``distinct_conductivities`` across replicas in S/m.
        distinct_standard_error: Between-replica standard error of the mean of
            ``distinct_conductivities`` in S/m, or ``None`` for one replica.
        early_apparent_conductivities: Read-only float64 signed apparent total
            conductivity from the early half of the window per replica in S/m.
        late_apparent_conductivities: Read-only float64 signed apparent total
            conductivity from the late half of the window per replica in S/m.
        mean_early_apparent_conductivity: Arithmetic mean of
            ``early_apparent_conductivities`` in S/m.
        mean_late_apparent_conductivity: Arithmetic mean of
            ``late_apparent_conductivities`` in S/m.
        species: Fits of the parts as a `SpeciesConductivityFit`, or ``None`` when
            the replicas are not split by species.
        weighting: Weights of the lag times in every fit, also in those of the
            species, ``"uniform"`` or ``"inverse_time"``.
    """

    lag_times: np.ndarray
    volume_angstrom3: float
    temperature_k: float
    reference_frame: str | None
    apparent_conductivities: np.ndarray
    self_conductivities: np.ndarray
    distinct_conductivities: np.ndarray
    total_intercepts: np.ndarray
    self_intercepts: np.ndarray
    distinct_intercepts: np.ndarray
    mean_apparent_conductivity: float
    standard_error: float | None
    mean_self_conductivity: float
    self_standard_error: float | None
    mean_distinct_conductivity: float
    distinct_standard_error: float | None
    early_apparent_conductivities: np.ndarray
    late_apparent_conductivities: np.ndarray
    mean_early_apparent_conductivity: float
    mean_late_apparent_conductivity: float
    species: SpeciesConductivityFit | None = None
    weighting: str = "uniform"


@dataclass(frozen=True)
class TracerDisplacement:
    """Displacement of selected particles from the first frame.

    Attributes:
        mean_squared: Read-only float64 mean over the particles of the squared
            distance from the first frame, with shape ``(n_frames,)``. The unit
            is the squared length unit of the input. Entry 0 is zero.
        largest_step: Largest distance one particle moved between two adjacent
            frames, in the length unit of the input. In a periodic cell this is
            the minimum-image distance. See
            `tracer_mean_squared_displacement` for what it can and cannot show.
    """

    mean_squared: np.ndarray
    largest_step: float


def _molecular_weights(
    molecule_ids: Sequence[int] | np.ndarray,
    masses: Sequence[float] | np.ndarray,
    n_atoms: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Map sparse labels to sorted rows and normalize masses within each row."""
    if isinstance(molecule_ids, (np.ndarray, mx.array)):
        labels = np.asarray(molecule_ids)
        if labels.dtype.kind not in "iu":
            raise TypeError("molecule_ids must contain integers")
    else:
        # Converting mixed signed and unsigned integers together can round them to float64.
        labels = np.empty(n_atoms, dtype=object)
        for i in range(n_atoms):
            label = molecule_ids[i]
            if isinstance(label, (bool, np.bool_)) or not isinstance(label, (int, np.integer)):
                raise TypeError("molecule_ids must contain integers")
            labels[i] = int(label)
    unique, rows = np.unique(labels, return_inverse=True)
    weights = _materialize_real_sequence(masses, name="masses")
    if np.any(weights < 0.0):
        raise ValueError("masses must be nonnegative")
    # Molecules can have very different mass scales. Avoid overflowing their sums.
    scale = np.zeros(unique.size, dtype=np.float64)
    np.maximum.at(scale, rows, weights)
    if np.any(scale == 0.0):
        raise ValueError("each molecule must have positive total mass")
    with np.errstate(under="ignore"):
        weights /= scale[rows]
        weights /= np.bincount(rows, weights=weights)[rows]
    return rows, weights, unique.size


def iter_molecular_displacements(
    frames: Iterable[mx.array | np.ndarray],
    *,
    molecule_ids: Sequence[int] | np.ndarray,
    masses: Sequence[float] | np.ndarray,
    cell: Cell | None,
) -> Iterator[np.ndarray]:
    """Yield each molecule's mass-weighted displacement from the first frame.

    Each atom's step is mapped to its shortest periodic image before averaging
    within molecules. This cancels arbitrary initial images, even for a molecule
    split across a face. A wrapped atom moving more than half a box between
    samples can look like a shorter move in the opposite direction, even when
    internal motion leaves its molecular center nearly still. Choose the sampling
    interval for the fastest atom.

    The CPU calculation keeps one previous frame and float64 workspace linear
    in the atom count. It preserves drift. The outputs are continuous relative
    displacements and cannot locate a molecule in the original cell.

    Args:
        frames: At least one array of shape ``(n_atoms, 3)``, in fixed atom order
            and one length unit. A generator may reuse its frame buffer.
        molecule_ids: One integer label per atom. Labels may be sparse or negative.
        masses: One finite nonnegative mass per atom. Each molecule needs positive
            total mass.
        cell: Fixed periodic cell in the coordinate length unit. Pass ``None``
            for already continuous coordinates.

    Yields:
        One independent NumPy float64 array of shape ``(n_molecules, 3)`` per
        frame, starting at zero. Rows follow sorted unique molecule IDs. Use
        this order for molecular charges, selections and reference masses.

    Raises:
        TypeError: If labels are not integers, masses or coordinates are not
            real numbers, or the cell is invalid.
        ValueError: If input is empty, shapes disagree, masses are invalid, or
            coordinates or displacements cannot be represented safely in float64.
        MemoryError: If the shared compute budget refuses the workspace.

    Examples:
        Pass ``cell=None`` downstream to avoid unwrapping twice. Keep the source
        volume separately for a conductivity fit.

        >>> cell = Cell.cubic(10.0)
        >>> source_volume = float(cell.volume)
        >>> frames = np.zeros((2, 3, 3))
        >>> frames[:, 0, 0] = [9.75, 0.25]
        >>> motion = iter_molecular_displacements(
        ...     frames, molecule_ids=[7, 7, -2], masses=[1, 3, 2], cell=cell
        ... )
        >>> curve = collective_charge_mean_squared_displacement(
        ...     motion, charges=[-1, 1], frame_interval=1.0, lags=[1], cell=None
        ... )
    """
    if cell is not None and not isinstance(cell, Cell):
        raise TypeError("cell must be a Cell, or None for unwrapped frames")
    geometry = None if cell is None else _prepare_periodic_cell(cell)
    n_atoms = _inspect_real_sequence(masses, name="masses")
    if isinstance(molecule_ids, (str, bytes, bytearray)) or not isinstance(
        molecule_ids, (Sequence, np.ndarray, mx.array)
    ):
        raise TypeError("molecule_ids must be a sequence or array of integers")
    if isinstance(molecule_ids, (np.ndarray, mx.array)):
        shape = molecule_ids.shape
    else:
        shape = (len(molecule_ids),)
    if shape != (n_atoms,):
        raise ValueError("molecule_ids and masses must have one entry per atom")

    # Reserve rows, weights, running sum and output at one molecule per atom.
    # The additional vectors include the coordinate copies and image scratch.
    vectors = 3
    if geometry is not None:
        vectors = 5 if geometry[1] is None else 10
    # NumPy may buffer strided or broadcast operands in 64 KiB blocks.
    _admission.admit(additional_bytes=n_atoms * (64 + 24 * vectors) + (128 << 10))
    previous = None
    for number, frame in enumerate(frames):
        if tuple(np.shape(frame)) != (n_atoms, 3):
            raise ValueError(f"frame {number} must have shape ({n_atoms}, 3) to match masses")
        current = _selected_coordinates(frame, None)
        if not np.isfinite(current).all():
            raise ValueError(f"frame {number} has a non-finite coordinate")
        if previous is None:
            rows, weights, count = _molecular_weights(molecule_ids, masses, n_atoms)
            displacement = np.zeros((count, 3), dtype=np.float64)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                step = current - previous
                if geometry is not None:
                    step = _minimum_image_f64(step, *geometry, number)
                elif not np.isfinite(step).all():
                    raise ValueError(f"frame {number} moved too far in float64")
                for axis in range(3):
                    displacement[:, axis] += np.bincount(rows, weights=weights * step[:, axis])
                del step
            if not np.isfinite(displacement).all():
                raise ValueError(f"frame {number} displacement overflowed float64")
        previous = current
        yield displacement.copy()
    if previous is None:
        raise ValueError("frames must contain at least one frame")


def tracer_mean_squared_displacement(
    frames: Iterable[mx.array | np.ndarray],
    *,
    cell: Cell | None,
    particles: Sequence[int] | np.ndarray | None = None,
) -> TracerDisplacement:
    """Average the squared displacement of particles from the first frame.

    The first frame is the only time origin. Frames are consumed one at a time,
    so a generator works. Memory holds the previous coordinates and the summed
    displacement of the selected particles plus one number per frame. It is
    requested before coordinates are copied. If ``frames`` does not know its
    length, or gives more frames than that, another request comes each time the
    space for the results doubles.

    A periodic step is taken as the shortest one. A particle that really moves
    half a cell or more between two frames is therefore counted as a shorter
    move, and wrapped coordinates cannot reveal it. A ``largest_step`` near half
    the smallest entry of ``cell.perpendicular_heights`` warns that frames are
    too sparse. A long tilt makes these heights smaller than the distance between
    periodic copies, so the warning then comes early. A small value does not prove
    that frames are dense enough, because a move of almost a whole cell also looks
    small. Choose the interval from the fastest expected motion.

    The shortest step does not depend on which vectors describe the lattice.

    Collective drift is included, because no center of mass is removed. One
    origin gives strongly correlated values. The result is a displacement
    only. Diffusion coefficients and conductivities need a linear regime,
    several origins and an uncertainty estimate.

    Args:
        frames: Coordinates with shape ``(n_atoms, 3)`` in one length unit and
            a fixed particle order. At least one frame is required.
        cell: Fixed periodic cell in the same length unit for wrapped frames.
            Pass ``None`` when the frames are already unwrapped. Trajectories
            with a changing cell must be unwrapped first.
        particles: Distinct nonnegative indices of the particles to average.
            ``None`` selects all of them.

    Returns:
        Mean squared displacement per frame and the largest single step.

    Raises:
        TypeError: If ``cell`` is neither a `Cell` nor ``None``, if
            ``particles`` does not hold integers, or if a frame is not real.
        ValueError: If there is no frame, a shape or particle index is invalid,
            a selected coordinate is not finite, a periodic step or the cell
            vectors are too extreme to unwrap in float64, or a step or the mean
            squared displacement overflows float64.
        MemoryError: If shared compute admission refuses the workspace.
    """

    capacity = max(1, length_hint(frames, _STREAM_FRAMES))
    # The first frame is the only origin. Lag 0 alone needs no history of other frames.
    setup = _prepare_multi_origin_run(
        frames,
        frame_interval=1.0,
        lags=range(1),
        cell=cell,
        particles=particles,
        drift_reference=None,
        n_results=capacity,
    )
    displacement = np.zeros((setup.n_selected, 3), dtype=np.float64)
    values = np.zeros(capacity, dtype=np.float64)
    n_frames = 1
    largest_step = 0.0
    for number, frame in enumerate(setup.iterator, start=1):
        if number == values.size:
            _admission.admit(
                additional_bytes=setup.workspace_bytes + _result_bytes(2 * values.size)
            )
            grown = np.zeros(2 * values.size, dtype=np.float64)
            grown[:number] = values
            values = grown
        step_max = _advance_unwrapped_displacement(
            frame, number=number, setup=setup, displacement=displacement
        )
        largest_step = max(largest_step, step_max)
        with np.errstate(over="ignore"):
            value = float(np.mean(np.sum(displacement * displacement, axis=1)))
        if not np.isfinite(value):
            raise ValueError(f"frame {number} mean squared displacement overflowed float64")
        values[number] = value
        n_frames = number + 1

    # A copy releases the space that no frame has used.
    mean_squared = values if n_frames == values.size else values[:n_frames].copy()
    mean_squared.setflags(write=False)
    return TracerDisplacement(mean_squared=mean_squared, largest_step=largest_step)


def multi_origin_tracer_mean_squared_displacement(
    frames: Iterable[mx.array | np.ndarray],
    *,
    frame_interval: float,
    lags: Sequence[int] | np.ndarray,
    cell: Cell | None,
    particles: Sequence[int] | np.ndarray | None = None,
    drift_reference: Sequence[int] | np.ndarray | None = None,
    drift_reference_weights: Sequence[float] | np.ndarray | None = None,
    origin_mode: Literal["all", "common"] = "all",
    return_tensor: bool = False,
    return_fourth_moment: bool = False,
) -> MultiOriginTracerDisplacement:
    """Average squared tracer displacement over many time origins.

    Frames must be uniformly spaced by ``frame_interval`` and are consumed in
    one pass on the CPU in float64, so generators and reused frame buffers are
    supported. Memory is bounded by ``max(lags) + 1`` and the tracked particle
    count rather than the trajectory length. Shared compute admission is checked
    once before copying coordinates or allocating the lag ring buffer.

    In a fixed periodic cell, adjacent frames are unwrapped in float64 by
    choosing the shortest periodic image of each single-frame step. It does not
    depend on which vectors describe the lattice. Minimum image is never applied
    directly across a multi-frame lag. Cell vectors that are too skewed to find
    the image in float64 are refused. Unwrap the trajectory first and pass
    ``cell=None`` in that case. A particle that truly moves half a cell or more
    between adjacent frames aliases to a shorter step, and wrapped coordinates
    cannot detect it. A ``largest_step`` near half the smallest entry of
    ``cell.perpendicular_heights`` warns that frames are too sparse. The warning
    comes early for a cell with a long tilt, whose heights are smaller than the
    distance between periodic copies. A small value still does not prove dense
    sampling, because a move near a whole lattice vector also wraps to a small
    step.

    No translational drift is subtracted by default. When ``drift_reference`` is
    provided, each reference particle is unwrapped with the same adjacent-frame
    convention and the arithmetic mean displacement (reference centroid) of that
    group is subtracted at every step, or the normalized weighted average when
    ``drift_reference_weights`` (such as atomic masses) is also supplied.
    Weights align with ``drift_reference`` in the caller's order before any
    internal sorting. Do not pass the tracers themselves unless you specifically
    intend to remove collective tracer motion, because equal-weight centroid
    drift of the tracers biases self-diffusion and differs from mass-weighted
    center-of-mass drift for unequal masses.

    By default each lag uses every possible origin, so a short lag has more of
    them than a long one. With ``origin_mode="common"`` every lag uses the
    same origins, the first ``n_frames - max(lags)`` frames, as in some
    published analyses. The two choices give different curves for a finite
    trajectory, so state which one a value used.

    With ``return_tensor=True`` the result also holds the mean outer product
    ``M`` of the displacement vectors at each lag. For an interface with the
    unit normal ``n``, the motion along the normal and in the plane is::

        tensor = result.displacement_tensor
        normal = np.einsum("i,kij,j->k", n, tensor, n)
        in_plane = np.trace(tensor, axis1=1, axis2=2) - normal

    Keep the off-diagonal entries, because a tilted normal needs them. Only the
    requested drift is removed, and no mean displacement is subtracted. Where
    the motion is known to be diffusive, the slope with time divided by 2 gives
    the diffusion coefficient along the normal and divided by 4 the one in the
    plane. `fit_tracer_msd_window` divides by 6 and fits only the sum of all
    three directions.

    With ``return_fourth_moment=True`` the result also shows how unevenly the
    tracers move. The same mean squared displacement can come from many equal
    moves or from a few long ones. The non-Gaussian parameter
    ``3 <r**4> / (5 <r**2>**2) - 1`` is -0.4 when all displacements have the
    same length, 0 for Gaussian displacements that are equal in all directions,
    and larger when a few are much longer than the others. Both averages run
    over all tracers and origins of a lag before the ratio is formed. Gaussian
    motion that differs between directions also gives a value above 0, so the
    number alone does not prove hopping or two groups of particles.

    Row ``i`` has to be the same particle in every frame, and the frames have to
    be in the order of time. A trajectory file that changes the order of its
    atoms needs sorting first. The function cannot detect this.

    Overlapping time origins are correlated across origins and across lags. This
    function reports displacement only, not a fitted diffusion coefficient or
    ionic conductivity. It records a ``drift_correction`` description so replica
    fits can reject mixed drift conventions, though a matching description
    cannot certify reference particle identities or weights.

    Args:
        frames: Uniformly sampled coordinates with shape ``(n_atoms, 3)`` in
            one length unit and a fixed particle order. At least
            ``max(lags) + 1`` frames are required.
        frame_interval: Finite positive time spacing between adjacent frames in
            the caller's time unit.
        lags: Non-empty sequence of distinct nonnegative integer lag indices.
        cell: Fixed periodic cell in the same length unit for wrapped frames, or
            ``None`` when frames are already unwrapped. Trajectories with a
            changing cell must be unwrapped first.
        particles: Distinct nonnegative indices of the tracer particles to
            average. ``None`` selects all particles.
        drift_reference: Optional distinct nonnegative indices of a reference
            group whose unwrapped displacement average is subtracted from every
            tracer step. ``None`` leaves collective drift intact.
        drift_reference_weights: Optional positive finite weights aligned with
            ``drift_reference`` in the caller's order (for example atomic
            masses for a center-of-mass frame). Normalized safely once in
            float64. Requires ``drift_reference``. ``None`` uses the arithmetic
            centroid.
        origin_mode: ``"all"`` for every possible origin at each lag, or
            ``"common"`` for the same origins at every lag.
        return_tensor: Whether to return ``displacement_tensor`` as well.
        return_fourth_moment: Whether to return ``mean_fourth_power`` and
            ``non_gaussian_parameter`` as well.

    Returns:
        Lag times, origin counts, mean squared displacement at each requested
        lag, the largest adjacent-frame step across all tracked particles, and
        the displacement tensor and the fourth moment if requested.

    Raises:
        TypeError: If ``cell`` is neither a `Cell` nor ``None``, if
            ``frame_interval`` is not a real number, if ``lags``, ``particles``,
            or ``drift_reference`` does not hold integers, if
            ``drift_reference_weights`` does not hold real numbers, if
            ``origin_mode`` is not a string, if ``return_tensor`` or
            ``return_fourth_moment`` is not a truth value, or if a frame is not
            real.
        ValueError: If ``frame_interval`` is not finite and positive, if
            ``origin_mode`` is not supported, if ``lags``, ``particles``,
            ``drift_reference``, or ``drift_reference_weights`` is invalid, if
            ``drift_reference_weights`` is passed without ``drift_reference`` or
            with mismatched length, if ``frames`` has too few frames for
            ``max(lags)``, if a shape or index is invalid, if a tracked
            coordinate is not finite, if a periodic step or the cell vectors are
            too extreme to unwrap in float64, if a step, norm, or mean squared
            displacement overflows float64, or if a requested fourth moment is
            too large or too small for float64.
        MemoryError: If shared compute admission refuses the lag workspace.
    """

    _check_origin_mode(origin_mode)
    if not isinstance(return_tensor, (bool, np.bool_)):
        raise TypeError("return_tensor must be True or False")
    if not isinstance(return_fourth_moment, (bool, np.bool_)):
        raise TypeError("return_fourth_moment must be True or False")
    setup = _prepare_multi_origin_run(
        frames,
        frame_interval=frame_interval,
        lags=lags,
        cell=cell,
        particles=particles,
        drift_reference=drift_reference,
        drift_reference_weights=drift_reference_weights,
        displacement_tensor=bool(return_tensor),
        fourth_moment=bool(return_fourth_moment),
    )
    history = np.empty((setup.window, setup.n_selected, 3), dtype=np.float64)
    displacement = np.zeros((setup.n_selected, 3), dtype=np.float64)
    diff = np.empty((setup.n_selected, 3), dtype=np.float64)
    diff_flat = diff.ravel()
    history[0] = 0.0

    msd_sums = np.zeros(setup.lag_indices.size, dtype=np.float64)
    origin_counts = np.zeros(setup.lag_indices.size, dtype=np.int64)
    tensor = np.zeros((setup.lag_indices.size, 3, 3), dtype=np.float64) if return_tensor else None
    outer = np.empty((3, 3), dtype=np.float64) if return_tensor else None
    fourth = None
    if return_fourth_moment:
        fourth = _FourthMoment(setup.n_selected, setup.lag_indices.size)
    common = origin_mode == "common"
    largest_step = 0.0
    n_frames = 1

    for number, frame in enumerate(setup.iterator, start=1):
        step_max = _advance_unwrapped_displacement(
            frame, number=number, setup=setup, displacement=displacement
        )
        largest_step = max(largest_step, step_max)
        # The ring holds this frame and the max_lag frames before it. The origin that just got
        # its longest lag therefore still has all of its shorter ones.
        history[number % setup.window] = displacement
        if setup.max_lag > 0:
            with np.errstate(over="ignore"):
                for slot in range(setup.lag_indices.size):
                    lag = int(setup.lag_indices[slot])
                    origin = number - (setup.max_lag if common else lag)
                    if lag > 0 and origin >= 0:
                        end = origin + lag
                        np.subtract(
                            history[end % setup.window], history[origin % setup.window], out=diff
                        )
                        sq_sum = float(np.dot(diff_flat, diff_flat))
                        if not np.isfinite(sq_sum):
                            raise ValueError(f"frame {end} squared displacement overflowed float64")
                        msd_sums[slot] += sq_sum
                        origin_counts[slot] += 1
                        if tensor is not None:
                            tensor[slot] += np.dot(diff.T, diff, out=outer)
                        if fourth is not None:
                            # This is the last use of the differences, which it overwrites.
                            fourth.add(slot, diff, sq_sum, end)
        n_frames = number + 1

    if n_frames <= setup.max_lag:
        raise ValueError(
            f"frames has {n_frames} frame(s), but lag {setup.max_lag} requires at least "
            f"{setup.max_lag + 1}"
        )
    if setup.zero_slot is not None:
        origin_counts[setup.zero_slot] = n_frames - (setup.max_lag if common else 0)
    with np.errstate(over="ignore"):
        samples = origin_counts.astype(np.float64) * setup.n_selected
        mean_squared = np.divide(msd_sums, samples, dtype=np.float64)
        if tensor is not None:
            # No entry exceeds the sum of squares, which is checked below. One division for all
            # lags would need a buffer of 64 KiB.
            for matrix, count in zip(tensor, samples, strict=True):
                matrix /= count
            tensor.setflags(write=False)
    if setup.zero_slot is not None:
        mean_squared[setup.zero_slot] = 0.0
    if not np.isfinite(largest_step) or not np.isfinite(mean_squared).all():
        raise ValueError("mean squared displacement overflowed float64")
    fourth_power, non_gaussian = (
        (None, None) if fourth is None else fourth.average(samples, mean_squared)
    )
    setup.lag_times.setflags(write=False)
    origin_counts.setflags(write=False)
    mean_squared.setflags(write=False)
    return MultiOriginTracerDisplacement(
        lag_times=setup.lag_times,
        origin_counts=origin_counts,
        mean_squared=mean_squared,
        largest_step=largest_step,
        drift_correction=_drift_correction(setup),
        displacement_tensor=tensor,
        origin_mode=origin_mode,
        mean_fourth_power=fourth_power,
        non_gaussian_parameter=non_gaussian,
    )


def collective_charge_mean_squared_displacement(
    frames: Iterable[mx.array | np.ndarray],
    *,
    charges: Sequence[float] | np.ndarray,
    frame_interval: float,
    lags: Sequence[int] | np.ndarray,
    cell: Cell | None,
    particles: Sequence[int] | np.ndarray | None = None,
    drift_reference: Sequence[int] | np.ndarray | None = None,
    drift_reference_weights: Sequence[float] | np.ndarray | None = None,
    species: Sequence[int] | np.ndarray | None = None,
) -> CollectiveChargeDisplacement:
    """Compute multi-origin collective charge displacement with self and cross terms.

    Frames must be uniformly spaced by ``frame_interval`` and are consumed in
    one pass on the CPU in float64, so generators and reused frame buffers are
    supported. Memory is bounded by ``max(lags) + 1`` and the tracked particle
    count rather than the trajectory length, storing a ``(max(lags) + 1, M, 3)``
    displacement ring buffer to evaluate both the collective charge
    displacement ``delta M(t, k) = sum_i q_i * (d_i(t + k) - d_i(t))`` and the
    self term from the same lag differences. Shared compute admission is
    checked once before copying frame 0 coordinates or materializing compact
    range inputs.

    In a fixed periodic cell, adjacent frames are unwrapped in float64 using
    the same shortest-image convention and the same limits as
    `multi_origin_tracer_mean_squared_displacement`.

    No translational drift is subtracted by default. For a charge-neutral group
    (``net_charge == 0``), uniform rigid drift cancels in ``total_mean_squared``
    while shifting ``self_mean_squared`` and ``cross_mean_squared`` by equal
    and opposite amounts. For a group with nonzero ``net_charge``, uniform
    drift contributes directly to ``total_mean_squared``. Pass
    ``drift_reference`` to subtract the unwrapped arithmetic mean displacement
    of an explicit reference group (such as a host framework) at every step,
    and optionally pass ``drift_reference_weights`` (such as atomic masses) to
    use a weighted center of mass aligned with ``drift_reference`` in the
    caller's order. Do not pass the mobile ions themselves unless you intend to
    remove their collective motion.

    Overlapping time origins are correlated across origins and across lags.
    Pass ``species`` to split the result by species in the same pass. The total,
    self, and cross terms stay the same, and the parts show which species carry
    them. A single cross term can hide contributions of opposite sign.

    This function reports collective charge displacement (total, self, and
    cross terms) in the caller's ``(charge * length)^2`` units only, not ionic
    conductivity. Estimating ionic conductivity additionally requires fixed
    volume, temperature, an explicit charge convention (such as formal or
    effective charges), a drift reference frame, a verified linear diffusive
    regime, and uncertainty across independent replicas.

    Args:
        frames: Uniformly sampled coordinates with shape ``(n_atoms, 3)`` in
            one length unit and a fixed particle order. At least
            ``max(lags) + 1`` frames are required.
        charges: One-dimensional sequence or array of finite real charges with
            one entry per selected particle, matching ``n_atoms`` when
            ``particles`` is ``None`` and ``len(particles)`` (in the same
            order) when ``particles`` is provided.
        frame_interval: Finite positive time spacing between adjacent frames in
            the caller's time unit.
        lags: Non-empty sequence of distinct nonnegative integer lag indices.
        cell: Fixed periodic cell in the same length unit for wrapped frames,
            or ``None`` when frames are already unwrapped. Trajectories with a
            changing cell must be unwrapped first.
        particles: Distinct nonnegative indices of the charged particles to
            include. ``None`` selects all particles.
        drift_reference: Optional distinct nonnegative indices of a reference
            group whose unwrapped displacement average is subtracted from every
            selected particle step. ``None`` leaves collective drift intact.
        drift_reference_weights: Optional positive finite weights aligned with
            ``drift_reference`` in the caller's order (for example atomic
            masses for a center-of-mass frame). Normalized safely once in
            float64. Requires ``drift_reference``. ``None`` uses the arithmetic
            centroid.
        species: Optional integer label for each selected particle, in the same
            order as ``charges``. Any distinct integers work. The meaning of the
            labels belongs to the caller. Memory grows with the number of lags
            times the squared number of species.

    Returns:
        Lag times, origin counts, total, self, and cross collective charge
        mean squared displacements, net charge of the selection, the largest
        adjacent-frame step across all tracked particles, the parts of each
        species if ``species`` was given, the volume of ``cell``, and the
        recorded ``drift_correction`` description.

    Raises:
        TypeError: If ``cell`` is neither a `Cell` nor ``None``, if
            ``frame_interval`` is not a real number, if ``charges`` or
            ``drift_reference_weights`` is not a sequence or array of real
            numbers, if ``lags``, ``particles``, ``drift_reference``, or
            ``species`` does not hold integers, or if a frame is not real.
        ValueError: If ``frame_interval`` is not finite and positive, if
            ``charges``, ``lags``, ``species``, ``particles``, ``drift_reference``, or
            ``drift_reference_weights`` is invalid, if ``charges`` length does
            not match the selected particle count, if
            ``drift_reference_weights`` is passed without ``drift_reference`` or
            with mismatched length, if ``frames`` has too few frames for
            ``max(lags)``, if a shape or index is invalid, if a tracked
            coordinate is not finite, if a periodic step or the cell vectors are
            too extreme to unwrap in float64, or if charges, steps, norms, or
            charge displacements overflow float64.
        MemoryError: If shared compute admission refuses the lag workspace.
    """

    setup = _prepare_multi_origin_run(
        frames,
        frame_interval=frame_interval,
        lags=lags,
        cell=cell,
        particles=particles,
        drift_reference=drift_reference,
        drift_reference_weights=drift_reference_weights,
        charges=charges,
        species=species,
    )
    assert setup.charge_values is not None and setup.charges_sq is not None
    charge_values = setup.charge_values
    charges_sq = setup.charges_sq

    history = np.empty((setup.window, setup.n_selected, 3), dtype=np.float64)
    displacement = np.zeros((setup.n_selected, 3), dtype=np.float64)
    diff = np.empty((setup.n_selected, 3), dtype=np.float64)
    sq_norms = np.empty(setup.n_selected, dtype=np.float64)
    history[0] = 0.0

    total_sums = np.zeros(setup.lag_indices.size, dtype=np.float64)
    self_sums = np.zeros(setup.lag_indices.size, dtype=np.float64)
    origin_counts = np.zeros(setup.lag_indices.size, dtype=np.int64)
    parts = (
        None
        if setup.species is None
        else SpeciesSums(*setup.species, charge_values, charges_sq, setup.lag_indices.size)
    )
    largest_step = 0.0
    n_frames = 1

    for number, frame in enumerate(setup.iterator, start=1):
        step_max = _advance_unwrapped_displacement(
            frame, number=number, setup=setup, displacement=displacement
        )
        largest_step = max(largest_step, step_max)
        if setup.max_lag > 0:
            with np.errstate(over="ignore", invalid="ignore"):
                for slot in range(setup.lag_indices.size):
                    lag = int(setup.lag_indices[slot])
                    if 0 < lag <= number:
                        prev_slot = (number - lag) % setup.window
                        np.subtract(displacement, history[prev_slot], out=diff)
                        if parts is not None:
                            parts.add_displacements(slot, diff)
                        delta_m = charge_values @ diff
                        total_sq = float(np.dot(delta_m, delta_m))
                        np.multiply(diff, diff, out=diff)
                        np.sum(diff, axis=1, out=sq_norms)
                        self_sq = float(np.dot(charges_sq, sq_norms))
                        if parts is not None:
                            parts.add_squared_lengths(slot, sq_norms)
                        if (
                            not np.isfinite(delta_m).all()
                            or not np.isfinite(total_sq)
                            or not np.isfinite(self_sq)
                        ):
                            raise ValueError(
                                f"frame {number} collective charge displacement overflowed float64"
                            )
                        total_sums[slot] += total_sq
                        self_sums[slot] += self_sq
                        origin_counts[slot] += 1
        history[number % setup.window] = displacement
        n_frames = number + 1

    if n_frames <= setup.max_lag:
        raise ValueError(
            f"frames has {n_frames} frame(s), but lag {setup.max_lag} requires at least "
            f"{setup.max_lag + 1}"
        )
    if setup.zero_slot is not None:
        origin_counts[setup.zero_slot] = n_frames
    with np.errstate(over="ignore", invalid="ignore"):
        counts_f = origin_counts.astype(np.float64)
        total_mean_squared = np.divide(total_sums, counts_f, dtype=np.float64)
        self_mean_squared = np.divide(self_sums, counts_f, dtype=np.float64)
        if setup.zero_slot is not None:
            total_mean_squared[setup.zero_slot] = 0.0
            self_mean_squared[setup.zero_slot] = 0.0
        cross_mean_squared = total_mean_squared - self_mean_squared
        if setup.zero_slot is not None:
            cross_mean_squared[setup.zero_slot] = 0.0
    if (
        not np.isfinite(largest_step)
        or not np.isfinite(total_mean_squared).all()
        or not np.isfinite(self_mean_squared).all()
        or not np.isfinite(cross_mean_squared).all()
    ):
        raise ValueError("collective charge displacement overflowed float64")
    for arr in (
        setup.lag_times,
        origin_counts,
        total_mean_squared,
        self_mean_squared,
        cross_mean_squared,
    ):
        arr.setflags(write=False)
    cell_volume = None
    if setup.matrix is not None:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            # The search vectors span a cell of the same lattice, so the volume is the same.
            first, second, third = setup.matrix
            cell_volume = abs(float(first @ np.cross(second, third)))
    drift_correction = _drift_correction(setup)
    return CollectiveChargeDisplacement(
        lag_times=setup.lag_times,
        origin_counts=origin_counts,
        total_mean_squared=total_mean_squared,
        self_mean_squared=self_mean_squared,
        cross_mean_squared=cross_mean_squared,
        net_charge=setup.net_charge,
        largest_step=largest_step,
        species=(
            None
            if parts is None
            else parts.average(origin_counts, setup.zero_slot, drift_correction)
        ),
        cell_volume=cell_volume,
        drift_correction=drift_correction,
    )


def fit_tracer_msd_window(
    replicas: Sequence[MultiOriginTracerDisplacement],
    *,
    time_window: tuple[float, float],
    weighting: Literal["uniform", "inverse_time"] = "uniform",
) -> TracerWindowFit:
    """Fit ``y = intercept + slope * t`` on an explicit 3D MSD time window.

    Replicas are processed one at a time on the CPU in float64, retaining only
    the common lag-time grid and per-replica fit outputs, with shared compute
    admission checked once before sorting or casting curves. Each replica is
    fit separately by least squares with a free intercept and without weighting
    by ``origin_counts``. By default all lag times in the window count equally.
    With ``weighting="inverse_time"`` the squared residual at lag ``t`` has a
    weight proportional to ``1 / t``, as in some published analyses. The two
    conventions differ for a curve that is not a straight line, so state which
    one a value used. Overlapping origins inside a
    replica are correlated, so uncertainty is reported only as the
    between-replica standard error of the arithmetic mean for two or more
    replicas. Negative raw ``mean_squared`` values are rejected, while negative
    fitted slopes on decreasing nonnegative curves stay signed.

    To expose curvature, the sorted window points are split into disjoint early
    and late halves (at least two distinct times each) and fit the same way.
    Recorded ``drift_correction`` descriptions are checked across all replicas,
    including across legacy records without one, while records with ``None``
    remain usable when all recorded values agree. A matching description cannot
    certify that the same reference particle identities or weights were used.
    The caller is responsible for identical reference particle identities and
    weights, unaliased sampling, statistical independence of replicas, 3D
    coordinates in consistent units (slopes are divided by 6), and verifying a
    linear diffusive regime before claiming a physical diffusion coefficient.
    Conductivity needs separate validation.

    Curves with different recorded ``origin_mode`` values are refused, because
    the two choices average different parts of a trajectory. A curve with
    ``None`` remains usable when all recorded values agree.

    The window includes both ends and compares the stored times exactly. A
    stored time is a lag index multiplied by the frame interval, which can
    differ from the decimal number in the last digit. With an interval of 0.2,
    index 56 is stored as 11.200000000000001, so a window that ends at 11.2
    leaves it out. When a reference gives indices, take both ends from the
    curve::

        time_window = tuple(curve.lag_times[[19, 56]])

    Args:
        replicas: Non-empty sequence of `MultiOriginTracerDisplacement` results
            sharing a common lag-time grid (lag order may differ) and a common
            recorded ``drift_correction`` and ``origin_mode`` when present.
        time_window: Caller-chosen finite positive ``(start_time, end_time)``
            interval with ``0 < start_time < end_time`` selecting at least 4
            distinct lag times.
        weighting: ``"uniform"`` for equal weights, or ``"inverse_time"`` for
            weights proportional to ``1 / t`` inside every fit. Replicas count
            equally in the mean either way.

    Returns:
        Signed apparent diffusivities, free intercepts, between-replica mean
        and standard error, early/late half-window apparent diffusivities, and
        the weighting.

    Raises:
        TypeError: If ``replicas``, ``time_window``, ``weighting``, or a
            recorded ``drift_correction`` or ``origin_mode`` has an invalid
            type.
        ValueError: If ``replicas`` is empty, grids are invalid, negative, or
            mismatched, recorded ``drift_correction`` descriptions are blank or
            conflict across replicas, recorded ``origin_mode`` values are not
            supported or conflict, ``time_window`` is invalid or selects
            fewer than 4 distinct times, ``weighting`` is not supported, the lag
            times span too wide a range for it, or the fit overflows float64.
        MemoryError: If shared compute admission refuses the scratch workspace.
    """

    if isinstance(
        replicas, (str, bytes, bytearray, MultiOriginTracerDisplacement)
    ) or not isinstance(replicas, Sequence):
        raise TypeError("replicas must be a sequence of MultiOriginTracerDisplacement objects")
    n_replicas = len(replicas)
    if n_replicas == 0:
        raise ValueError("replicas must contain at least one MultiOriginTracerDisplacement")
    start, end = _parse_time_window(time_window)
    _check_weighting(weighting)

    grid_len: int | None = None
    drift_corrections: list[str | None] = []
    origin_mode: str | None = None
    for idx, replica in enumerate(replicas):
        if not isinstance(replica, MultiOriginTracerDisplacement):
            raise TypeError(f"replica {idx} must be a MultiOriginTracerDisplacement")
        raw_times, raw_msd = np.asarray(replica.lag_times), np.asarray(replica.mean_squared)
        counts = np.asarray(replica.origin_counts)
        if raw_times.dtype.kind not in "iuf" or raw_msd.dtype.kind not in "iuf":
            raise TypeError(f"replica {idx} lag_times and mean_squared must contain real numbers")
        if (
            raw_times.ndim != 1
            or raw_times.size == 0
            or raw_msd.shape != raw_times.shape
            or counts.shape != raw_times.shape
        ):
            raise ValueError(f"replica {idx} arrays must be non-empty 1D arrays of matching length")
        if not np.issubdtype(counts.dtype, np.integer):
            raise ValueError(f"replica {idx} origin_counts must contain positive integers")
        drift_corrections.append(
            resolve_drift_correction(replica.drift_correction, None, idx=idx)
        )
        if replica.origin_mode is not None:
            _check_origin_mode(replica.origin_mode)
            if origin_mode not in (None, replica.origin_mode):
                raise ValueError(
                    f"replicas must use the same time origins, but replica {idx} has origin_mode "
                    f"{replica.origin_mode!r} after {origin_mode!r}"
                )
            origin_mode = replica.origin_mode
        if grid_len is None:
            grid_len = int(raw_times.size)
        elif int(raw_times.size) != grid_len:
            raise ValueError("replicas must share a common lag_times grid")
    check_common_frame(drift_corrections)

    assert grid_len is not None
    # Single-curve sorting/casting scratch, common grid, window basis, and per-replica outputs.
    _admission.admit(
        additional_bytes=104 * grid_len + 48 * n_replicas + _weight_bytes(grid_len, weighting)
    )

    common_times: np.ndarray | None = None
    mask: np.ndarray | None = None
    window_times: np.ndarray | None = None
    full_basis: _LineBasis | None = None
    early_basis: _LineBasis | None = None
    late_basis: _LineBasis | None = None
    mid = 0
    apparent = np.empty(n_replicas, dtype=np.float64)
    intercepts = np.empty(n_replicas, dtype=np.float64)
    early_apparent = np.empty(n_replicas, dtype=np.float64)
    late_apparent = np.empty(n_replicas, dtype=np.float64)

    for idx, replica in enumerate(replicas):
        counts = np.asarray(replica.origin_counts)
        if int(counts.min()) <= 0:
            raise ValueError(f"replica {idx} origin_counts must contain positive integers")
        times = np.asarray(replica.lag_times, dtype=np.float64)
        msd = np.asarray(replica.mean_squared, dtype=np.float64)
        if not np.isfinite(times).all() or float(times.min()) < 0.0:
            raise ValueError(f"replica {idx} lag_times must be finite and nonnegative")
        if not np.isfinite(msd).all() or float(msd.min()) < 0.0:
            raise ValueError(f"replica {idx} mean_squared must be finite and nonnegative")
        order = np.argsort(times, kind="mergesort")
        ordered_times = times[order]
        if common_times is None:
            if ordered_times.size > 1 and np.any(np.diff(ordered_times) <= 0.0):
                raise ValueError(f"replica {idx} has duplicate lag times")
            common_times = ordered_times
            mask = (common_times >= start) & (common_times <= end)
            window_times = np.array(common_times[mask], dtype=np.float64, copy=True)
            if window_times.size < 4:
                raise ValueError("time_window must select at least 4 distinct lag times")
            mid = window_times.size // 2
            full_basis = _line_basis(window_times, weighting)
            early_basis = _line_basis(window_times[:mid], weighting)
            late_basis = _line_basis(window_times[mid:], weighting)
        elif not np.array_equal(ordered_times, common_times):
            raise ValueError("replicas must share a common lag_times grid")

        assert mask is not None and full_basis is not None
        assert early_basis is not None and late_basis is not None
        window_y = msd[order[mask]]
        intercept, slope = _fit_line(window_y, full_basis)
        intercepts[idx] = intercept
        apparent[idx] = slope / 6.0
        early_apparent[idx] = _fit_line(window_y[:mid], early_basis)[1] / 6.0
        late_apparent[idx] = _fit_line(window_y[mid:], late_basis)[1] / 6.0

    assert window_times is not None
    with np.errstate(over="ignore"):
        mean_apparent = float(np.mean(apparent))
        mean_early = float(np.mean(early_apparent))
        mean_late = float(np.mean(late_apparent))
        standard_error = (
            float(np.std(apparent, ddof=1)) / float(np.sqrt(n_replicas))
            if n_replicas >= 2
            else None
        )
    if any(not np.isfinite(v) for v in (mean_apparent, mean_early, mean_late)) or (
        standard_error is not None and not np.isfinite(standard_error)
    ):
        raise ValueError("linear window fit summary overflowed float64")

    for arr in (window_times, apparent, intercepts, early_apparent, late_apparent):
        arr.setflags(write=False)
    return TracerWindowFit(
        lag_times=window_times,
        apparent_diffusivities=apparent,
        intercepts=intercepts,
        mean_apparent_diffusivity=mean_apparent,
        standard_error=standard_error,
        early_apparent_diffusivities=early_apparent,
        late_apparent_diffusivities=late_apparent,
        mean_early_apparent_diffusivity=mean_early,
        mean_late_apparent_diffusivity=mean_late,
        weighting=weighting,
    )


def msd_log_slope(
    lag_times: Sequence[float] | np.ndarray,
    mean_squared: Sequence[float] | np.ndarray,
    *,
    time_window: tuple[float, float],
) -> float:
    """Return the slope of ``log(mean_squared)`` against ``log(lag_time)`` in one interval.

    The slope is the exponent of a power law. It is 0 for a plateau, 1 for a curve
    proportional to the time and 2 for ballistic motion. Points in the interval
    count equally on both logarithmic axes, and the units do not matter.

    Use a tracer curve or the total or self curve of a charge displacement. The
    distinct part can be negative and has no such exponent.

    A constant offset lowers the slope. For ``6 D t + b`` with a vibrational part
    ``b`` it is about ``6 D t / (6 D t + b)``, which approaches 1 only slowly. The
    value describes this interval alone. A slope near 1 does not establish
    diffusion at other times, and it is not a diffusion coefficient. Compare
    several intervals.

    Args:
        lag_times: Distinct nonnegative lag times in any order.
        mean_squared: Mean squared displacement at each lag time. It must be
            positive inside the interval and may be zero outside, as at lag zero.
        time_window: Finite positive ``(start_time, end_time)`` with
            ``start_time < end_time``, which holds at least 3 of the lag times.

    Returns:
        Dimensionless slope of an unweighted straight-line fit.

    Raises:
        TypeError: If an input does not contain real numbers.
        ValueError: If the shapes differ or are not one-dimensional, a value is not
            finite, a lag time is negative or repeated, a mean squared displacement
            is negative or is zero inside the interval, the interval holds fewer
            than 3 lag times, or the fit exceeds the range of float64.
        MemoryError: If shared compute admission refuses the scratch workspace.
    """

    start, end = _parse_time_window(time_window)
    n_lags = _inspect_real_sequence(lag_times, name="lag_times")
    if _inspect_real_sequence(mean_squared, name="mean_squared") != n_lags:
        raise ValueError("lag_times and mean_squared must have the same length")
    # Both inputs, the order and the sorted times, then the logarithms and their fit.
    _admission.admit(additional_bytes=80 * n_lags + 65_536)
    times = _materialize_real_sequence(lag_times, name="lag_times")
    order = np.argsort(times, kind="mergesort")
    times = times[order]
    if times[0] < 0.0:
        raise ValueError("lag_times must be nonnegative")
    if np.any(times[1:] == times[:-1]):
        raise ValueError("lag_times must be distinct")
    first = int(np.searchsorted(times, start, side="left"))
    stop = int(np.searchsorted(times, end, side="right"))
    if stop - first < 3:
        raise ValueError("time_window must select at least 3 distinct lag times")
    times = times[first:stop]
    values = _materialize_real_sequence(mean_squared, name="mean_squared")
    if np.min(values) < 0.0:
        raise ValueError("mean_squared must be nonnegative")
    values = values[order[first:stop]]
    if np.min(values) <= 0.0:
        raise ValueError("mean_squared must be positive throughout time_window")
    # Logarithms of the ratio to the smallest value, which stay exact for close values.
    with np.errstate(over="ignore"):
        log_times = np.log1p((times - times[0]) / times[0])
        lowest = np.min(values)
        log_values = np.log1p((values - lowest) / lowest)
    return _fit_line(log_values, _line_basis(log_times, "uniform"))[1]


def fit_collective_conductivity_window(
    replicas: Sequence[CollectiveChargeDisplacement],
    *,
    time_window: tuple[float, float],
    volume_angstrom3: float,
    temperature_k: float,
    reference_frame: str | None = None,
    weighting: Literal["uniform", "inverse_time"] = "uniform",
) -> CollectiveConductivityFit:
    """Fit apparent 3D ionic conductivities on an explicit collective MSD window.

    Replicas are processed one at a time on the CPU in float64 without stacking
    curves across replicas, with shared compute admission checked once before
    sorting or casting arrays. Each replica's ``total_mean_squared``,
    ``self_mean_squared``, and signed ``cross_mean_squared`` are fit separately
    by least squares with a free intercept, independent of lag order and
    ``origin_counts``. By default all lag times in the window count equally. With
    ``weighting="inverse_time"`` the squared residual at lag ``t`` has a weight
    proportional to ``1 / t`` in every fit, as in some published analyses. The two
    conventions differ for a curve that is not a straight line, so state which one a
    value used.

    Inputs must already be charge-weighted sums in ``e^2 * Angstrom^2`` with
    ``lag_times`` in ps, ``volume_angstrom3`` in cubic Angstrom, and
    ``temperature_k`` in kelvin. Each 3D slope is converted to S/m with exact
    2019 SI constants via ``slope * e^2 * 1e22 / (6 * V * k_B * T)`` without
    multiplying by particle count or squaring charges again. Overlapping time
    origins inside one replica are correlated, so between-replica standard
    errors are reported only for two or more replicas and are ``None`` for a
    single replica. To expose curvature, the sorted window points are split
    into disjoint early and late halves (at least two distinct times each) and
    fit on ``total_mean_squared``. Negative raw ``total_mean_squared`` or
    ``self_mean_squared`` values and incompatible ``total == self + cross``
    decompositions are rejected, while negative cross terms and negative fitted
    slopes remain signed.

    Replicas that are split by species are fit in parts with the same window and
    conversion. All of them must have the same species, populations, and charges, and
    the parts must add up to the total. A partial current depends on the reference
    frame even if the total charge is zero, so ``reference_frame`` is then required.

    Recorded ``drift_correction`` descriptions are checked across all replicas,
    with or without species, including older species-only records and contradictory
    aggregate and species descriptions on one record. Missing provenance
    (``None``) never hides two conflicting known corrections. Setting one
    ``reference_frame`` text label cannot establish a common physical frame, and
    an equal reference particle count cannot verify equal reference particles or
    weights. The caller remains responsible for using corresponding reference
    particles and weights across replicas, and for the frame of legacy records
    without a recorded ``drift_correction``.

    The fit rejects a recorded ``cell_volume`` that differs from ``volume_angstrom3``.
    It does not compare cell shape or composition, and it rescales nothing. Fit each
    volume on its own, with its own replicas. Records without a volume, for example
    from unwrapped frames, rely on the argument alone.

    The caller certifies the unit system (ps, Angstrom, e, cubic Angstrom, K), a
    common fixed volume where it is not recorded, unaliased sampling, statistical
    independence of replicas (do not pass split halves or pooled curves as
    independent replicas), consistent charge convention, and physical reference
    frame.
    Charged subgroups (any replica with ``net_charge != 0``) require an
    explicit ``reference_frame`` label. This function reports apparent
    conductivities over the requested window only. It does not infer diffusive
    convergence, a Haven ratio, a conducting phase, Arrhenius behavior, or a
    net-current convention from arrays alone.

    Args:
        replicas: Non-empty sequence of `CollectiveChargeDisplacement` results
            sharing a common lag-time grid (lag order may differ) in ps and
            ``e^2 * Angstrom^2``.
        time_window: Caller-chosen finite positive ``(start_time, end_time)``
            interval in ps with ``0 < start_time < end_time`` selecting at
            least 4 distinct lag times.
        volume_angstrom3: Common positive fixed simulation cell volume in cubic
            Angstrom. It may differ from a recorded volume by the rounding of a cell
            in single precision, a relative 7.6e-6.
        temperature_k: Common positive simulation temperature in kelvin.
        reference_frame: Optional non-empty label naming the physical reference
            frame used when computing the displacements. Required when any
            replica has nonzero ``net_charge`` or is split by species.
        weighting: ``"uniform"`` for equal weights, or ``"inverse_time"`` for
            weights proportional to ``1 / t`` inside every fit. Replicas count
            equally in the means either way.

    Returns:
        Signed per-replica apparent total, self, and distinct conductivities in
        S/m, free intercepts in ``e^2 * Angstrom^2``, arithmetic means and
        between-replica standard errors, early/late half-window collective
        conductivities, the parts of each species if the replicas have them, and
        the retained thermodynamic and frame metadata.

    Raises:
        TypeError: If ``replicas``, ``time_window``, ``volume_angstrom3``,
            ``temperature_k``, ``reference_frame``, ``weighting``, or replica
            array dtypes have invalid types.
        ValueError: If ``replicas`` is empty, grids are invalid or mismatched,
            raw total or self MSD is negative, ``total == self + cross`` is
            incompatible, ``time_window`` selects fewer than 4 distinct times,
            ``volume_angstrom3``, a recorded volume or ``temperature_k`` is not
            finite and positive, a recorded volume differs from
            ``volume_angstrom3``, ``reference_frame`` is empty or omitted for a
            charged subgroup or for species, recorded ``drift_correction``
            descriptions conflict within a record or across replicas, the species
            of the replicas do not match or do not add up, ``weighting`` is not
            supported, the lag times span too wide a range for it, or the fit
            overflows float64.
        MemoryError: If shared compute admission refuses the scratch workspace.
    """

    if isinstance(
        replicas, (str, bytes, bytearray, CollectiveChargeDisplacement)
    ) or not isinstance(replicas, Sequence):
        raise TypeError("replicas must be a sequence of CollectiveChargeDisplacement objects")
    n_replicas = len(replicas)
    if n_replicas == 0:
        raise ValueError("replicas must contain at least one CollectiveChargeDisplacement")
    start, end = _parse_time_window(time_window)
    _check_weighting(weighting)
    volume = _positive_finite_float(volume_angstrom3, "volume_angstrom3")
    temperature = _positive_finite_float(temperature_k, "temperature_k")
    if reference_frame is not None:
        if not isinstance(reference_frame, str):
            raise TypeError("reference_frame must be a string or None")
        if not reference_frame.strip():
            raise ValueError("reference_frame must be a non-empty string")

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scale = _CONDUCTIVITY_NUMERATOR / ((6.0 * _BOLTZMANN_J_PER_K) * volume * temperature)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("volume_angstrom3 and temperature_k conversion overflowed float64")

    grid_len: int | None = None
    drift_corrections: list[str | None] = []
    for idx, replica in enumerate(replicas):
        if not isinstance(replica, CollectiveChargeDisplacement):
            raise TypeError(f"replica {idx} must be a CollectiveChargeDisplacement")
        net_q = replica.net_charge
        if isinstance(net_q, (bool, np.bool_)) or not isinstance(
            net_q, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"replica {idx} net_charge must be a real number")
        net_q_val = float(net_q)
        if not np.isfinite(net_q_val):
            raise ValueError(f"replica {idx} net_charge must be finite")
        if net_q_val != 0.0 and reference_frame is None:
            raise ValueError(
                f"replica {idx} has nonzero net_charge ({net_q_val}), "
                "so an explicit reference_frame is required for charged subgroups"
            )
        if replica.cell_volume is not None:
            recorded = _positive_finite_float(replica.cell_volume, f"replica {idx} cell_volume")
            if abs(recorded - volume) > _VOLUME_RTOL * volume:
                raise ValueError(
                    f"replica {idx} was recorded in a cell of {recorded:.10g} cubic Angstrom, "
                    f"but volume_angstrom3 is {volume:.10g}"
                )
        raw_times = np.asarray(replica.lag_times)
        raw_total = np.asarray(replica.total_mean_squared)
        raw_self = np.asarray(replica.self_mean_squared)
        raw_cross = np.asarray(replica.cross_mean_squared)
        counts = np.asarray(replica.origin_counts)
        if any(arr.dtype.kind not in "iuf" for arr in (raw_times, raw_total, raw_self, raw_cross)):
            raise TypeError(
                f"replica {idx} lag_times and displacement arrays must contain real numbers"
            )
        if (
            raw_times.ndim != 1
            or raw_times.size == 0
            or raw_total.shape != raw_times.shape
            or raw_self.shape != raw_times.shape
            or raw_cross.shape != raw_times.shape
            or counts.shape != raw_times.shape
        ):
            raise ValueError(f"replica {idx} arrays must be non-empty 1D arrays of matching length")
        if not np.issubdtype(counts.dtype, np.integer):
            raise ValueError(f"replica {idx} origin_counts must contain positive integers")
        if grid_len is None:
            grid_len = int(raw_times.size)
        elif int(raw_times.size) != grid_len:
            raise ValueError("replicas must share a common lag_times grid")
        if (replica.species is None) != (replicas[0].species is None):
            raise ValueError("either all replicas or none must be split by species")
        if replica.species is not None:
            if reference_frame is None:
                raise ValueError("an explicit reference_frame is required for species")
            inspect_species(
                replica.species,
                replicas[0].species,
                idx=idx,
                n_lags=grid_len,
                net_charge=net_q_val,
            )
        drift_corrections.append(
            resolve_drift_correction(replica.drift_correction, replica.species, idx=idx)
        )

    assert grid_len is not None
    check_common_frame(drift_corrections)
    # Single-replica sort/cast scratch, common grid, window basis, chunked checks, and outputs.
    workspace_bytes = (
        96 * grid_len
        + 32 * min(grid_len, _DECOMPOSITION_CHUNK)
        + 80 * n_replicas
        + _weight_bytes(grid_len, weighting)
        + 65_536
    )
    n_species = 0 if replicas[0].species is None else len(replicas[0].species.labels)
    if n_species:
        workspace_bytes += fit_workspace_bytes(
            n_replicas=n_replicas, n_species=n_species, n_lags=grid_len
        )
    _admission.admit(additional_bytes=workspace_bytes)
    parts = SpeciesFits(n_replicas, n_species, scale) if n_species else None

    common_times: np.ndarray | None = None
    mask: np.ndarray | None = None
    window_times: np.ndarray | None = None
    full_basis: _LineBasis | None = None
    early_basis: _LineBasis | None = None
    late_basis: _LineBasis | None = None
    mid = 0

    apparent = np.empty(n_replicas, dtype=np.float64)
    self_cond = np.empty(n_replicas, dtype=np.float64)
    distinct_cond = np.empty(n_replicas, dtype=np.float64)
    total_intercepts = np.empty(n_replicas, dtype=np.float64)
    self_intercepts = np.empty(n_replicas, dtype=np.float64)
    distinct_intercepts = np.empty(n_replicas, dtype=np.float64)
    early_apparent = np.empty(n_replicas, dtype=np.float64)
    late_apparent = np.empty(n_replicas, dtype=np.float64)

    for idx, replica in enumerate(replicas):
        counts = np.asarray(replica.origin_counts)
        if int(counts.min()) <= 0:
            raise ValueError(f"replica {idx} origin_counts must contain positive integers")
        times = np.asarray(replica.lag_times, dtype=np.float64)
        if not np.isfinite(times).all() or float(times.min()) < 0.0:
            raise ValueError(f"replica {idx} lag_times must be finite and nonnegative")
        order = np.argsort(times, kind="mergesort")
        ordered_times = times[order]
        del times
        if common_times is None:
            if ordered_times.size > 1 and np.any(np.diff(ordered_times) <= 0.0):
                raise ValueError(f"replica {idx} has duplicate lag times")
            common_times = ordered_times
            mask = (common_times >= start) & (common_times <= end)
            window_times = np.array(common_times[mask], dtype=np.float64, copy=True)
            if window_times.size < 4:
                raise ValueError("time_window must select at least 4 distinct lag times")
            mid = window_times.size // 2
            full_basis = _line_basis(window_times, weighting)
            early_basis = _line_basis(window_times[:mid], weighting)
            late_basis = _line_basis(window_times[mid:], weighting)
        else:
            if not np.array_equal(ordered_times, common_times):
                raise ValueError("replicas must share a common lag_times grid")
            del ordered_times

        assert mask is not None and full_basis is not None
        assert early_basis is not None and late_basis is not None
        window_order = order[mask]
        del order

        raw_total = np.asarray(replica.total_mean_squared)
        raw_self = np.asarray(replica.self_mean_squared)
        raw_cross = np.asarray(replica.cross_mean_squared)
        max_eps = max(
            float(np.finfo(np.float64).eps),
            *(
                float(np.finfo(arr.dtype).eps) if arr.dtype.kind == "f" else 0.0
                for arr in (raw_total, raw_self, raw_cross)
            ),
        )
        decomp_rtol = max(1e-10, 64.0 * max_eps)
        total_msd = np.asarray(raw_total, dtype=np.float64)
        self_msd = np.asarray(raw_self, dtype=np.float64)
        cross_msd = np.asarray(raw_cross, dtype=np.float64)
        del raw_total, raw_self, raw_cross
        if not np.isfinite(total_msd).all() or float(total_msd.min()) < 0.0:
            raise ValueError(f"replica {idx} total_mean_squared must be finite and nonnegative")
        if not np.isfinite(self_msd).all() or float(self_msd.min()) < 0.0:
            raise ValueError(f"replica {idx} self_mean_squared must be finite and nonnegative")
        if not np.isfinite(cross_msd).all():
            raise ValueError(f"replica {idx} cross_mean_squared must be finite")
        _check_charge_decomposition(
            total_msd,
            self_msd,
            cross_msd,
            idx=idx,
            rtol=decomp_rtol,
        )
        if parts is not None:
            check_species_sums(replica.species, total_msd, self_msd, idx=idx, rtol=decomp_rtol)

        win_total = total_msd[window_order]
        win_self = self_msd[window_order]
        win_cross = cross_msd[window_order]
        del total_msd, self_msd, cross_msd
        if parts is not None:
            parts.add(idx, replica.species, window_order, partial(_fit_line, basis=full_basis))
        del window_order

        tot_b, tot_m = _fit_line(win_total, full_basis)
        self_b, self_m = _fit_line(win_self, full_basis)
        cross_b, cross_m = _fit_line(win_cross, full_basis)
        early_m = _fit_line(win_total[:mid], early_basis)[1]
        late_m = _fit_line(win_total[mid:], late_basis)[1]
        del win_total, win_self, win_cross

        with np.errstate(over="ignore", invalid="ignore"):
            tot_sig = tot_m * scale
            self_sig = self_m * scale
            dist_sig = cross_m * scale
            early_sig = early_m * scale
            late_sig = late_m * scale
        if any(not np.isfinite(v) for v in (tot_sig, self_sig, dist_sig, early_sig, late_sig)):
            raise ValueError("collective conductivity window fit overflowed float64")

        total_intercepts[idx] = tot_b
        self_intercepts[idx] = self_b
        distinct_intercepts[idx] = cross_b
        apparent[idx] = tot_sig
        self_cond[idx] = self_sig
        distinct_cond[idx] = dist_sig
        early_apparent[idx] = early_sig
        late_apparent[idx] = late_sig

    assert window_times is not None
    with np.errstate(over="ignore", invalid="ignore"):
        mean_apparent = float(np.mean(apparent))
        mean_self = float(np.mean(self_cond))
        mean_distinct = float(np.mean(distinct_cond))
        mean_early = float(np.mean(early_apparent))
        mean_late = float(np.mean(late_apparent))
        if n_replicas >= 2:
            inv_sqrt_n = 1.0 / float(np.sqrt(n_replicas))
            std_err: float | None = float(np.std(apparent, ddof=1)) * inv_sqrt_n
            self_std_err: float | None = float(np.std(self_cond, ddof=1)) * inv_sqrt_n
            dist_std_err: float | None = float(np.std(distinct_cond, ddof=1)) * inv_sqrt_n
        else:
            std_err = None
            self_std_err = None
            dist_std_err = None
    if any(
        not np.isfinite(v) for v in (mean_apparent, mean_self, mean_distinct, mean_early, mean_late)
    ) or any(v is not None and not np.isfinite(v) for v in (std_err, self_std_err, dist_std_err)):
        raise ValueError("collective conductivity window fit summary overflowed float64")

    for arr in (
        window_times,
        apparent,
        self_cond,
        distinct_cond,
        total_intercepts,
        self_intercepts,
        distinct_intercepts,
        early_apparent,
        late_apparent,
    ):
        arr.setflags(write=False)
    return CollectiveConductivityFit(
        lag_times=window_times,
        volume_angstrom3=volume,
        temperature_k=temperature,
        reference_frame=reference_frame,
        apparent_conductivities=apparent,
        self_conductivities=self_cond,
        distinct_conductivities=distinct_cond,
        total_intercepts=total_intercepts,
        self_intercepts=self_intercepts,
        distinct_intercepts=distinct_intercepts,
        mean_apparent_conductivity=mean_apparent,
        standard_error=std_err,
        mean_self_conductivity=mean_self,
        self_standard_error=self_std_err,
        mean_distinct_conductivity=mean_distinct,
        distinct_standard_error=dist_std_err,
        early_apparent_conductivities=early_apparent,
        late_apparent_conductivities=late_apparent,
        mean_early_apparent_conductivity=mean_early,
        mean_late_apparent_conductivity=mean_late,
        species=None if parts is None else parts.summarize(replicas[0].species),
        weighting=weighting,
    )


def _positive_finite_float(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _check_index(item: object, name: str) -> None:
    """Refuse a truth value and a row, which NumPy would turn into an index or a matrix."""

    if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
        return
    shape = getattr(item, "shape", None)
    if shape == () and np.asarray(item).dtype.kind in "iu":
        return
    if shape != () and hasattr(item, "__len__") and not isinstance(item, (str, bytes)):
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    raise TypeError(f"{name} must contain integer indices")


def _unique_nonnegative_ints(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    if not isinstance(values, (np.ndarray, range)) and isinstance(values, Sequence):
        if isinstance(values, (str, bytes, bytearray)):
            raise TypeError(f"{name} must contain integer indices")
        for item in values:
            _check_index(item, name)
    indices = np.asarray(values)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError(f"{name} must contain integer indices")
    if int(indices.min()) < 0 or np.unique(indices).size != indices.size:
        raise ValueError(f"{name} must be distinct and nonnegative")
    if int(indices.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} exceeds int64 range")
    return indices.astype(np.int64)


def _validate_range(values: range, name: str) -> tuple[int, int]:
    n = len(values)
    if n == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    first, last = values[0], values[-1]
    low, high = (first, last) if first <= last else (last, first)
    if low < 0:
        raise ValueError(f"{name} must be distinct and nonnegative")
    if high > np.iinfo(np.int64).max:
        raise ValueError(f"{name} exceeds int64 range")
    return n, high


def _materialize_range(values: range) -> np.ndarray:
    n = len(values)
    if n == 1:
        return np.array([values[0]], dtype=np.int64)
    return np.int64(values.start) + np.arange(n, dtype=np.int64) * np.int64(values.step)


def _parse_index_input(
    values: Sequence[int] | np.ndarray, name: str
) -> tuple[np.ndarray | None, int, int]:
    if isinstance(values, range):
        n, high = _validate_range(values, name)
        return None, n, high
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must contain integer indices")
    if isinstance(values, np.ndarray):
        if values.ndim == 1 and values.size > _LAZY_SEQ_PRECHECK:
            _admission.admit(additional_bytes=56 * values.size)
    elif isinstance(values, Sequence) and len(values) > _LAZY_SEQ_PRECHECK:
        _admission.admit(additional_bytes=56 * len(values))
    indices = _unique_nonnegative_ints(values, name)
    return indices, int(indices.size), int(indices.max())


def _resolve_tracked_groups(
    tracers: np.ndarray | None,
    reference: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if reference is None:
        return tracers, None, None
    if tracers is None:
        return None, None, reference
    tracked = np.union1d(tracers, reference)
    tracer_slots = np.searchsorted(tracked, tracers)
    ref_slots = np.searchsorted(tracked, reference)
    return tracked, tracer_slots, ref_slots


class _LineBasis(NamedTuple):
    """Center, weighted distances from it and their spread, for fits on one time grid."""

    center: float
    arms: np.ndarray
    spread: float
    # Normalized weights, or None for equal ones.
    shares: np.ndarray | None


@dataclass
class _MultiOriginSetup:
    iterator: Iterator[mx.array | np.ndarray]
    workspace_bytes: int
    shape: tuple[int, int]
    n_selected: int
    window: int
    max_lag: int
    lag_indices: np.ndarray
    lag_times: np.ndarray
    zero_slot: int | None
    tracked_indices: np.ndarray | None
    tracer_slots: np.ndarray | None
    ref_slots: np.ndarray | None
    ref_weights: np.ndarray | None
    matrix: np.ndarray | None
    inverse: np.ndarray | None
    ortho_lengths: np.ndarray | None
    shifts: np.ndarray | None
    previous: np.ndarray
    charge_values: np.ndarray | None
    charges_sq: np.ndarray | None
    net_charge: float
    # Labels in ascending order, and the position of each selected particle among them.
    species: tuple[np.ndarray, np.ndarray] | None = None


class _FourthMoment:
    """Sums of the fourth power of displacement lengths for each lag."""

    def __init__(self, n_tracers: int, n_lags: int) -> None:
        self._squares = np.empty(n_tracers, dtype=np.float64)
        self._sums = np.zeros(n_lags, dtype=np.float64)
        self._lost = np.zeros(n_lags, dtype=np.bool_)

    def add(self, slot: int, diff: np.ndarray, sq_sum: float, frame: int) -> None:
        """Add the displacements of one origin and replace them by their squares."""

        if sq_sum == 0.0 and np.any(diff):
            self._lost[slot] = True
        np.multiply(diff, diff, out=diff)
        np.sum(diff, axis=1, out=self._squares)
        total = self._sums[slot] + np.dot(self._squares, self._squares)
        if not np.isfinite(total):
            raise ValueError(f"frame {frame} fourth power of a displacement overflowed float64")
        self._sums[slot] = total

    def average(
        self, samples: np.ndarray, mean_squared: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean fourth power and the non-Gaussian parameter of each lag."""

        mean = np.divide(self._sums, samples, out=self._sums)
        moved = mean_squared > 0.0
        # Below the smallest normal number a mean loses digits or looks like no motion.
        self._lost &= ~moved
        self._lost |= moved & (mean < np.finfo(np.float64).tiny)
        if self._lost.any():
            raise ValueError("fourth power of the displacements underflowed float64")
        # The square of the mean could leave the range of float64, so divide twice.
        ratio = np.full(mean.size, np.nan, dtype=np.float64)
        np.divide(mean, mean_squared, out=ratio, where=moved)
        np.divide(ratio, mean_squared, out=ratio, where=moved)
        ratio *= 0.6
        ratio -= 1.0
        mean.setflags(write=False)
        ratio.setflags(write=False)
        return mean, ratio


def _drift_correction(setup: _MultiOriginSetup) -> str:
    """Describe the subtracted motion, so that results in different frames can be told apart."""

    if setup.ref_slots is None:
        return "none"
    kind = "mean" if setup.ref_weights is None else "weighted mean"
    return f"{kind} of {setup.ref_slots.size} particles"


def _validate_real_sequence_items(
    values: Sequence[float],
    *,
    name: str,
    positive_only: bool = False,
) -> None:
    kind = "finite positive real numbers" if positive_only else "finite real numbers"
    for item in values:
        if isinstance(item, (bool, np.bool_)):
            raise TypeError(f"{name} must contain real numbers")
        if isinstance(item, (int, float, np.integer, np.floating)):
            try:
                val = float(item)
            except OverflowError:
                raise ValueError(f"{name} must contain {kind}") from None
            if not np.isfinite(val) or (positive_only and val <= 0.0):
                raise ValueError(f"{name} must contain {kind}")
        elif isinstance(item, (Sequence, np.ndarray, mx.array)) and not isinstance(
            item, (str, bytes, bytearray)
        ):
            raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
        else:
            raise TypeError(f"{name} must contain real numbers")


def _inspect_real_sequence(
    values: Sequence[float] | np.ndarray,
    *,
    name: str,
    positive_only: bool = False,
) -> int:
    kind = "finite positive real numbers" if positive_only else "finite real numbers"
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must contain real numbers")
    if isinstance(values, range):
        n_items = len(values)
        if n_items == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
        try:
            low_f = float(values[0])
            high_f = float(values[-1])
        except OverflowError:
            raise ValueError(f"{name} must contain {kind}") from None
        if not (np.isfinite(low_f) and np.isfinite(high_f)):
            raise ValueError(f"{name} must contain {kind}")
        if positive_only and min(low_f, high_f) <= 0.0:
            raise ValueError(f"{name} must contain {kind}")
        return n_items
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
        if values.dtype.kind not in "iuf":
            raise TypeError(f"{name} must contain real numbers")
        if values.size <= _CHARGES_EAGER_LIMIT and (
            not np.isfinite(values).all() or (positive_only and float(values.min()) <= 0.0)
        ):
            raise ValueError(f"{name} must contain {kind}")
        return int(values.size)
    if isinstance(values, mx.array):
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
        if values.dtype == mx.bool_ or not (
            mx.issubdtype(values.dtype, mx.integer) or mx.issubdtype(values.dtype, mx.floating)
        ):
            raise TypeError(f"{name} must contain real numbers")
        if values.size <= _CHARGES_EAGER_LIMIT:
            arr = np.array(values, copy=True)
            if not np.isfinite(arr).all() or (positive_only and float(arr.min()) <= 0.0):
                raise ValueError(f"{name} must contain {kind}")
        return int(values.size)
    if isinstance(values, Sequence):
        n_items = len(values)
        if n_items == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
        if n_items <= _CHARGES_EAGER_LIMIT:
            _validate_real_sequence_items(values, name=name, positive_only=positive_only)
        return n_items
    raise TypeError(f"{name} must be a sequence or array of real numbers")


def _materialize_real_sequence(
    values: Sequence[float] | np.ndarray,
    *,
    name: str,
    positive_only: bool = False,
) -> np.ndarray:
    kind = "finite positive real numbers" if positive_only else "finite real numbers"
    if isinstance(values, range):
        n_items = len(values)
        info = np.iinfo(np.int64)
        if (
            info.min <= values[0] <= info.max
            and info.min <= values[-1] <= info.max
            and info.min <= values.step <= info.max
        ):
            arr = _materialize_range(values).astype(np.float64)
        elif n_items == 1:
            arr = np.array([float(values[0])], dtype=np.float64)
        else:
            try:
                step_f = float(values.step)
            except OverflowError:
                raise ValueError(f"{name} overflowed float64") from None
            with np.errstate(over="ignore", invalid="ignore"):
                arr = float(values.start) + np.arange(n_items, dtype=np.float64) * step_f
    elif isinstance(values, np.ndarray):
        arr = np.array(values, dtype=np.float64, copy=True)
    elif isinstance(values, mx.array):
        arr = np.array(values, copy=True).astype(np.float64, copy=False)
    else:
        assert isinstance(values, Sequence)
        if len(values) > _CHARGES_EAGER_LIMIT:
            _validate_real_sequence_items(values, name=name, positive_only=positive_only)
        arr = np.fromiter((float(item) for item in values), dtype=np.float64, count=len(values))

    if not np.isfinite(arr).all() or (positive_only and float(arr.min()) <= 0.0):
        raise ValueError(f"{name} must contain {kind}")
    return arr


def _materialize_charges(
    charges: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    values = _materialize_real_sequence(charges, name="charges", positive_only=False)
    with np.errstate(over="ignore", invalid="ignore"):
        charges_sq = values * values
        net_charge = float(np.sum(values))
    if not np.isfinite(charges_sq).all() or not np.isfinite(net_charge):
        raise ValueError("charges overflowed float64")
    return values, charges_sq, net_charge


def _materialize_reference_weights(
    weights: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Materialize positive finite reference weights and normalize safely once."""

    values = _materialize_real_sequence(weights, name="drift_reference_weights", positive_only=True)
    max_w = float(np.max(values))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values /= max_w
        total_w = float(np.sum(values))
        if not np.isfinite(total_w) or total_w <= 0.0:
            raise ValueError("drift_reference_weights could not be normalized in float64")
        values /= total_w
    if not np.isfinite(values).all():
        raise ValueError("drift_reference_weights could not be normalized in float64")
    return values


def _check_charge_decomposition(
    total_msd: np.ndarray,
    self_msd: np.ndarray,
    cross_msd: np.ndarray,
    *,
    idx: int,
    rtol: float,
) -> None:
    """Check ``total == self + cross`` in bounded chunks with cancellation tolerance."""

    n = int(total_msd.size)
    with np.errstate(over="ignore", invalid="ignore"):
        for start_i in range(0, n, _DECOMPOSITION_CHUNK):
            sl = slice(start_i, min(start_i + _DECOMPOSITION_CHUNK, n))
            tot_c = total_msd[sl]
            self_c = self_msd[sl]
            cross_c = cross_msd[sl]
            residual = np.abs(tot_c - (self_c + cross_c))
            scale = np.maximum(np.maximum(np.abs(tot_c), np.abs(self_c)), np.abs(cross_c))
            if not np.isfinite(residual).all() or not np.all(residual <= rtol * scale):
                raise ValueError(
                    f"replica {idx} total_mean_squared is incompatible with "
                    "self_mean_squared + cross_mean_squared"
                )


def _prepare_multi_origin_run(
    frames: Iterable[mx.array | np.ndarray],
    *,
    frame_interval: float,
    lags: Sequence[int] | np.ndarray,
    cell: Cell | None,
    particles: Sequence[int] | np.ndarray | None,
    drift_reference: Sequence[int] | np.ndarray | None,
    drift_reference_weights: Sequence[float] | np.ndarray | None = None,
    charges: Sequence[float] | np.ndarray | object = _UNSET,
    species: Sequence[int] | np.ndarray | None = None,
    displacement_tensor: bool = False,
    fourth_moment: bool = False,
    n_results: int = 0,
) -> _MultiOriginSetup:
    if cell is not None and not isinstance(cell, Cell):
        raise TypeError("cell must be a Cell, or None for unwrapped frames")
    interval = _positive_finite_float(frame_interval, "frame_interval")
    lag_arr, n_lags, max_lag = _parse_index_input(lags, "lags")
    if not np.isfinite(float(max_lag) * interval):
        raise ValueError("lag times overflow float64")
    tracer_arr: np.ndarray | None = None
    n_tracers_sel = 0
    max_tracer = -1
    if particles is not None:
        tracer_arr, n_tracers_sel, max_tracer = _parse_index_input(particles, "particles")
    ref_arr: np.ndarray | None = None
    n_ref = 0
    max_ref = -1
    if drift_reference is not None:
        ref_arr, n_ref, max_ref = _parse_index_input(drift_reference, "drift_reference")
    if drift_reference_weights is not None:
        if drift_reference is None:
            raise ValueError("drift_reference is required when drift_reference_weights is provided")
        n_ref_weights = _inspect_real_sequence(
            drift_reference_weights, name="drift_reference_weights", positive_only=True
        )
        if n_ref_weights != n_ref:
            raise ValueError(
                f"drift_reference_weights has length {n_ref_weights}, expected {n_ref} "
                "to match drift_reference"
            )

    has_charges = charges is not _UNSET
    n_charges = 0
    if has_charges:
        n_charges = _inspect_real_sequence(
            charges,  # type: ignore[arg-type]
            name="charges",
            positive_only=False,
        )
        if particles is not None and n_charges != n_tracers_sel:
            raise ValueError(
                f"charges has length {n_charges}, expected {n_tracers_sel} to match particles"
            )

    matrix: np.ndarray | None = None
    inverse: np.ndarray | None = None
    ortho_lengths: np.ndarray | None = None
    shifts: np.ndarray | None = None
    if cell is not None:
        matrix, inverse, ortho_lengths, shifts = _prepare_periodic_cell(cell)

    iterator = iter(frames)
    try:
        first_frame = next(iterator)
    except StopIteration:
        raise ValueError("frames must contain at least one frame") from None

    shape = tuple(np.shape(first_frame))
    if len(shape) != 2 or shape[1] != 3 or shape[0] == 0:
        raise ValueError("frames must have shape (n_atoms, 3) with at least one atom")
    n_atoms = shape[0]
    if particles is not None and max_tracer >= n_atoms:
        raise ValueError("particles contains an index outside the frames")
    if drift_reference is not None and max_ref >= n_atoms:
        raise ValueError("drift_reference contains an index outside the frames")

    n_selected = n_atoms if particles is None else n_tracers_sel
    if has_charges and n_charges != n_selected:
        raise ValueError(
            f"charges has length {n_charges}, expected {n_selected} to match selected particles"
        )
    if particles is None or drift_reference is None:
        n_tracked = n_selected
    else:
        n_tracked = min(n_atoms, n_selected + n_ref)
    window = max_lag + 1
    workspace_bytes = _multi_origin_workspace_bytes(
        window=window,
        n_tracers=n_selected,
        n_tracked=n_tracked,
        n_ref=n_ref,
        n_lags=n_lags,
        periodic=matrix is not None,
        triclinic=inverse is not None,
        collective_charge=has_charges,
        weighted_reference=drift_reference_weights is not None,
        displacement_tensor=displacement_tensor,
        fourth_moment=fourth_moment,
    )
    species_axes: tuple[np.ndarray, np.ndarray] | None = None
    if species is not None:
        species_axes = read_species(species, n_selected)
        workspace_bytes += species_workspace_bytes(
            n_sites=n_selected, n_species=species_axes[0].size, n_lags=n_lags
        )
    _admission.admit(additional_bytes=workspace_bytes + _result_bytes(n_results))

    lag_indices = _materialize_range(lags) if lag_arr is None else lag_arr
    lag_times = lag_indices.astype(np.float64) * interval
    selected_tracers = (
        None
        if particles is None
        else (_materialize_range(particles) if tracer_arr is None else tracer_arr)
    )
    selected_ref = (
        None
        if drift_reference is None
        else (_materialize_range(drift_reference) if ref_arr is None else ref_arr)
    )
    ref_weights = (
        None
        if drift_reference_weights is None
        else _materialize_reference_weights(drift_reference_weights)
    )
    charge_values: np.ndarray | None = None
    charges_sq: np.ndarray | None = None
    net_charge = 0.0
    if has_charges:
        charge_values, charges_sq, net_charge = _materialize_charges(charges)  # type: ignore[arg-type]
    tracked_indices, tracer_slots, ref_slots = _resolve_tracked_groups(
        selected_tracers, selected_ref
    )
    previous = _selected_coordinates(first_frame, tracked_indices)
    del first_frame
    if not np.isfinite(previous).all():
        raise ValueError("frame 0 has a non-finite selected coordinate")

    zero_matches = np.flatnonzero(lag_indices == 0)
    zero_slot = int(zero_matches[0]) if zero_matches.size else None
    return _MultiOriginSetup(
        iterator=iterator,
        workspace_bytes=workspace_bytes,
        shape=(shape[0], shape[1]),
        n_selected=n_selected,
        window=window,
        max_lag=max_lag,
        lag_indices=lag_indices,
        lag_times=lag_times,
        zero_slot=zero_slot,
        tracked_indices=tracked_indices,
        tracer_slots=tracer_slots,
        ref_slots=ref_slots,
        ref_weights=ref_weights,
        matrix=matrix,
        inverse=inverse,
        ortho_lengths=ortho_lengths,
        shifts=shifts,
        previous=previous,
        charge_values=charge_values,
        charges_sq=charges_sq,
        net_charge=net_charge,
        species=species_axes,
    )


def _advance_unwrapped_displacement(
    frame: mx.array | np.ndarray,
    *,
    number: int,
    setup: _MultiOriginSetup,
    displacement: np.ndarray,
) -> float:
    if tuple(np.shape(frame)) != setup.shape:
        raise ValueError(f"frame {number} has a different shape")
    current = _selected_coordinates(frame, setup.tracked_indices)
    if not np.isfinite(current).all():
        raise ValueError(f"frame {number} has a non-finite selected coordinate")
    with np.errstate(over="ignore"):
        step = current - setup.previous
        setup.previous = current
        del current
        if setup.matrix is not None:
            step = _minimum_image_f64(
                step,
                setup.matrix,
                setup.inverse,
                setup.ortho_lengths,
                setup.shifts,
                number,
            )
        elif not np.isfinite(step).all():
            raise ValueError(f"frame {number} moved too far in float64")
        step_max = float(np.max(np.linalg.norm(step, axis=1)))
    if not np.isfinite(step_max):
        raise ValueError(f"frame {number} step norm overflowed float64")
    tracer_step = step if setup.tracer_slots is None else step[setup.tracer_slots]
    with np.errstate(over="ignore", invalid="ignore"):
        if setup.ref_slots is not None:
            if setup.ref_weights is not None:
                drift = setup.ref_weights @ step[setup.ref_slots]
            else:
                drift = np.mean(step[setup.ref_slots], axis=0)
            displacement += tracer_step - drift
        else:
            displacement += tracer_step
    if not np.isfinite(displacement).all():
        raise ValueError(f"frame {number} displacement overflowed float64")
    return step_max


def _result_bytes(n_results: int) -> int:
    """Return the space for one number per frame and for a shorter copy of them."""

    return 16 * n_results


def _multi_origin_workspace_bytes(
    *,
    window: int,
    n_tracers: int,
    n_tracked: int,
    n_ref: int,
    n_lags: int,
    periodic: bool,
    triclinic: bool,
    collective_charge: bool = False,
    weighted_reference: bool = False,
    displacement_tensor: bool = False,
    fourth_moment: bool = False,
) -> int:
    # Ring buffer, accumulated displacement, diff scratch, and tracer gather/drift temps.
    tracer_buffers = window + 4
    # Retained previous/current coordinates, adjacent step, norm scratch, and unwrapping temps.
    if triclinic:
        tracked_buffers = 10
    elif periodic:
        tracked_buffers = 5
    else:
        tracked_buffers = 4
    ref_bytes = 24 * n_ref + 8 * (n_tracked + n_tracers + n_ref)
    if weighted_reference:
        ref_bytes += 16 * n_ref
    # Lag indices, lag times, accumulators, origin counts, output MSD, and division scratch.
    lag_bytes = 56 * n_lags
    total = 24 * (tracer_buffers * n_tracers + tracked_buffers * n_tracked) + ref_bytes + lag_bytes
    if collective_charge:
        # Charge, squared-charge, per-particle norm vectors, and extra lag arrays.
        total += 32 * n_tracers + 24 * n_lags
    if displacement_tensor:
        # One matrix for each lag, which becomes the result, and one product.
        total += 72 * (n_lags + 1)
    if fourth_moment:
        # One length for each tracer, two results for each lag and four truth values.
        total += 8 * n_tracers + 20 * n_lags
    return total


def _parse_time_window(time_window: tuple[float, float]) -> tuple[float, float]:
    if isinstance(time_window, (str, bytes, bytearray)) or not isinstance(time_window, Sequence):
        raise TypeError("time_window must be a two-element (start_time, end_time) sequence")
    if len(time_window) != 2:
        raise ValueError("time_window must contain exactly two endpoints")
    start = _positive_finite_float(time_window[0], "time_window[0]")
    end = _positive_finite_float(time_window[1], "time_window[1]")
    if end <= start:
        raise ValueError("time_window end must be greater than start")
    return start, end


def _check_origin_mode(origin_mode: object) -> None:
    if not isinstance(origin_mode, str):
        raise TypeError("origin_mode must be a string")
    if origin_mode not in ("all", "common"):
        raise ValueError(f"origin_mode must be 'all' or 'common', got {origin_mode!r}")


def _check_weighting(weighting: object) -> None:
    if not isinstance(weighting, str):
        raise TypeError("weighting must be a string")
    if weighting not in ("uniform", "inverse_time"):
        raise ValueError(f"weighting must be 'uniform' or 'inverse_time', got {weighting!r}")


def _weight_bytes(n_lags: int, weighting: str) -> int:
    """Forecast the shares of the lag times in the full window and in its two halves."""

    return 0 if weighting == "uniform" else 16 * n_lags


def _line_basis(t: np.ndarray, weighting: str) -> _LineBasis:
    """Prepare fits at ascending points ``t``, which are positive for inverse weights."""

    shares = None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if weighting == "uniform":
            center = float(np.mean(t))
            arms = t - center
            spread = float(np.dot(arms, arms))
        else:
            # The first time is the smallest, so these ratios to it cannot overflow.
            shares = t[0] / t
            shares /= np.sum(shares)
            if shares[-1] < np.finfo(np.float64).tiny:
                # A late time has leverage even with a tiny weight, so it may not vanish.
                raise ValueError(
                    "lag-time range too wide for inverse_time in float64, use a narrower "
                    "time_window"
                )
            center = float(np.dot(shares, t))
            offsets = t - center
            arms = shares * offsets
            spread = float(np.dot(arms, offsets))
    if not np.isfinite(spread) or spread <= 0.0:
        raise ValueError("time_window points cannot fit a finite slope in float64")
    return _LineBasis(center, arms, spread, shares)


def _fit_line(y: np.ndarray, basis: _LineBasis) -> tuple[float, float]:
    """Fit ``y = intercept + slope * t`` for one curve by centered float64 least squares."""

    with np.errstate(over="ignore", invalid="ignore"):
        y_mean = float(np.mean(y) if basis.shares is None else np.dot(basis.shares, y))
        slope = float(np.dot(y - y_mean, basis.arms)) / basis.spread
        intercept = y_mean - slope * basis.center
    if not np.isfinite(slope) or not np.isfinite(intercept):
        raise ValueError("linear window fit overflowed float64")
    return intercept, slope


def _prepare_periodic_cell(
    cell: Cell,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Return lattice vectors in which the 27 nearest cells hold the shortest image."""

    matrix = np.asarray(cell.matrix, dtype=np.float64)
    diagonal = np.diag(matrix)
    if np.all(matrix == np.diag(diagonal)) and np.all(diagonal > 0.0):
        return matrix, None, diagonal.copy(), None
    matrix, inverse = prepare_cell(matrix)
    return matrix, inverse, None, _TRICLINIC_OFFSETS @ matrix


def _minimum_image_f64(
    step: np.ndarray,
    matrix: np.ndarray,
    inverse: np.ndarray | None,
    ortho_lengths: np.ndarray | None,
    shifts: np.ndarray | None,
    frame_number: int,
) -> np.ndarray:
    if ortho_lengths is not None:
        fractional = step / ortho_lengths
        if not np.isfinite(fractional).all() or float(np.max(np.abs(fractional))) >= 2**52:
            raise ValueError(f"frame {frame_number} moved too far to unwrap in float64")
        result = step - np.round(fractional) * ortho_lengths
        if not np.isfinite(result).all():
            raise ValueError(f"frame {frame_number} moved too far to unwrap in float64")
        return result

    assert inverse is not None and shifts is not None
    fractional = step @ inverse
    if not np.isfinite(fractional).all() or float(np.max(np.abs(fractional))) >= 2**52:
        raise ValueError(f"frame {frame_number} moved too far to unwrap in float64")
    base_offset = np.round(fractional)
    del fractional
    reduced = step - base_offset @ matrix
    best_sq = np.sum(reduced * reduced, axis=-1)
    chosen = np.zeros_like(reduced)
    for offset_vec, shift_vec in zip(_TRICLINIC_OFFSETS, shifts, strict=True):
        cand = reduced + shift_vec
        cand_sq = np.sum(cand * cand, axis=-1)
        better = cand_sq < best_sq
        if np.any(better):
            best_sq = np.where(better, cand_sq, best_sq)
            chosen = np.where(better[:, None], offset_vec, chosen)
    result = step + (chosen - base_offset) @ matrix
    result_sq = np.sum(result * result, axis=-1)
    if not np.isfinite(result).all() or not np.isfinite(result_sq).all():
        raise ValueError(f"frame {frame_number} moved too far to unwrap in float64")
    return result


def _selected_coordinates(frame: mx.array | np.ndarray, selected: np.ndarray | None) -> np.ndarray:
    """Copy only the selected particles, because a source may reuse its buffer."""

    if isinstance(frame, mx.array):
        if selected is not None:
            frame = frame[mx.array(selected)]
        values = np.array(frame, copy=True)
        if values.dtype.kind not in "iuf":
            raise TypeError("frames must contain real numbers")
        return values.astype(np.float64, copy=False)
    arr = np.asarray(frame)
    if arr.dtype.kind not in "iuf":
        raise TypeError("frames must contain real numbers")
    if selected is not None:
        return arr[selected].astype(np.float64, copy=False)
    return np.array(arr, dtype=np.float64, copy=True)


__all__ = [
    "CollectiveChargeDisplacement",
    "CollectiveConductivityFit",
    "MultiOriginTracerDisplacement",
    "SpeciesChargeDisplacement",
    "SpeciesConductivityFit",
    "TracerDisplacement",
    "TracerWindowFit",
    "collective_charge_mean_squared_displacement",
    "fit_collective_conductivity_window",
    "fit_tracer_msd_window",
    "iter_molecular_displacements",
    "msd_log_slope",
    "multi_origin_tracer_mean_squared_displacement",
    "tracer_mean_squared_displacement",
]
