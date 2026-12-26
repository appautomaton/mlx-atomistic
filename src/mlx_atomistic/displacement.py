"""Mean squared displacement of tracer particles from in-memory frames."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell, as_mx_array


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


def tracer_mean_squared_displacement(
    frames: Iterable[mx.array | np.ndarray],
    *,
    cell: Cell | None,
    particles: Sequence[int] | np.ndarray | None = None,
) -> TracerDisplacement:
    """Average the squared displacement of particles from the first frame.

    The first frame is the only time origin. Frames are consumed one at a time,
    so a generator works. Memory holds the previous coordinates and the summed
    displacement of the selected particles plus one number per frame.

    A periodic step is taken as the shortest one. A particle that really moves
    half a cell or more between two frames is therefore counted as a shorter
    move, and wrapped coordinates cannot reveal it. A ``largest_step`` near half
    the smallest entry of ``cell.perpendicular_heights`` warns that frames are
    too sparse. A small value does not prove that they are dense enough, because
    a move of almost a whole cell also looks small. Choose the interval from the
    fastest expected motion.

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
            a selected coordinate is not finite, or a periodic step overflows.
    """

    if cell is not None and not isinstance(cell, Cell):
        raise TypeError("cell must be a Cell, or None for unwrapped frames")
    selected = None if particles is None else _particle_indices(particles)
    if cell is not None:
        matrix = np.asarray(cell.matrix, dtype=np.float64)
        inverse = np.linalg.inv(matrix)

    shape: tuple[int, ...] | None = None
    previous: np.ndarray | None = None
    values: list[float] = []
    largest_step = 0.0
    for number, frame in enumerate(frames):
        if shape is None:
            shape = tuple(np.shape(frame))
            if len(shape) != 2 or shape[1] != 3 or shape[0] == 0:
                raise ValueError("frames must have shape (n_atoms, 3) with at least one atom")
            if selected is not None and int(selected.max()) >= shape[0]:
                raise ValueError("particles contains an index outside the frames")
        elif tuple(np.shape(frame)) != shape:
            raise ValueError(f"frame {number} has a different shape")
        current = _selected_coordinates(frame, selected)
        if not np.isfinite(current).all():
            raise ValueError(f"frame {number} has a non-finite selected coordinate")

        if previous is None:
            displacement = np.zeros_like(current)
        else:
            step = current - previous
            if cell is not None:
                # Subtract whole lattice vectors in float64, so rounding does not accumulate.
                nearest = np.asarray(cell.minimum_image(as_mx_array(step)), dtype=np.float64)
                step -= np.round((step - nearest) @ inverse) @ matrix
            if not np.isfinite(step).all():
                raise ValueError(f"frame {number} moved too far to unwrap in float32")
            displacement += step
            largest_step = max(largest_step, float(np.max(np.linalg.norm(step, axis=1))))
        previous = current
        values.append(float(np.mean(np.sum(displacement * displacement, axis=1))))

    if not values:
        raise ValueError("frames must contain at least one frame")
    mean_squared = np.array(values, dtype=np.float64)
    mean_squared.setflags(write=False)
    return TracerDisplacement(mean_squared=mean_squared, largest_step=largest_step)


def _particle_indices(particles: Sequence[int] | np.ndarray) -> np.ndarray:
    indices = np.asarray(particles)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("particles must be a non-empty one-dimensional sequence")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("particles must contain integer indices")
    if int(indices.min()) < 0 or np.unique(indices).size != indices.size:
        raise ValueError("particles must be distinct and nonnegative")
    return indices.astype(np.int64)


def _selected_coordinates(frame: mx.array | np.ndarray, selected: np.ndarray | None) -> np.ndarray:
    """Copy only the selected particles, because a source may reuse its buffer."""

    if selected is not None:
        frame = (
            frame[mx.array(selected)]
            if isinstance(frame, mx.array)
            else np.asarray(frame)[selected]
        )
    values = np.array(frame)
    if values.dtype.kind not in "iuf":
        raise TypeError("frames must contain real numbers")
    return values.astype(np.float64, copy=False)


__all__ = ["TracerDisplacement", "tracer_mean_squared_displacement"]
