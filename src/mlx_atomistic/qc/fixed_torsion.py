"""Geometry relaxation of a molecule while one signed dihedral angle stays fixed."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._lbfgs_math import _lbfgs_direction, _valid_lbfgs_pair
from mlx_atomistic.qc.grad import _freeze_grad_array, _require_finite_real_scalar
from mlx_atomistic.qc.integrals import _validate_nonneg_real
from mlx_atomistic.qc.molecule import MolecularSystem, _require_int
from mlx_atomistic.qc.torsion import _dihedral_frame, rotate_to_dihedral

__all__ = ["FixedTorsionResult", "relax_at_dihedral"]

# Longest move of an atom in one step, before the angle is restored.
_MAX_MOVE_BOHR = 0.3
# Number of remembered steps in the quasi-Newton model.
_HISTORY = 20
# Each shorter trial halves the step, so the last one is 1/2048 of the first.
_MAX_TRIALS = 12
# Newton corrections that restore the angle after a move, and the error they have to reach.
_CORRECTIONS = 6
_RESTORED_RAD = 1e-10
# Smallest sine of the two bond angles, about 1.1 degrees away from a straight line.
_MIN_SINE = 0.02


@dataclass(frozen=True)
class FixedTorsionResult:
    """Outcome of a relaxation at a fixed dihedral angle.

    All values belong to the returned geometry. If ``steps`` is zero, that geometry is the
    rigid starting point and nothing was relaxed.

    Attributes:
        system: Molecule after the last accepted step. Apart from rounding, every accepted step
            lowers the energy.
        energy: Its energy in hartree.
        start_energy: Energy of the rigid starting point in hartree.
        dihedral_rad: Signed IUPAC dihedral angle in radians, between ``-pi`` and ``pi``.
        angle_residual_rad: Difference from the target angle in radians, wrapped to the range
            from ``-pi`` to ``pi``.
        projected_gradient_max: Largest absolute component, in hartree/bohr, of the gradient
            without its part along the gradient of the dihedral angle.
        energy_slope: Derivative of the relaxed energy with respect to the target angle in
            hartree/radian. It is the Lagrange multiplier of the angle and has this meaning
            only if ``converged`` is true. Its error is of the order of
            ``projected_gradient_max`` times one bohr.
        steps: Number of accepted relaxation steps.
        evaluations: Number of calls of the energy and gradient function.
        status: ``"converged"`` if both residuals pass. Otherwise the reason for stopping:
            ``"max_steps"``, ``"line_search_failed"`` if no shorter step lowered the energy at
            the target angle, ``"nearly_linear"`` if a bond angle next to the axis is within
            about 1.1 degrees of a straight line, where the dihedral angle loses its meaning, or
            ``"angle_not_reached"`` if only the gradient passes.
    """

    system: MolecularSystem
    energy: float
    start_energy: float
    dihedral_rad: float
    angle_residual_rad: float
    projected_gradient_max: float
    energy_slope: float
    steps: int
    evaluations: int
    status: Literal[
        "converged", "max_steps", "line_search_failed", "nearly_linear", "angle_not_reached"
    ]

    @property
    def converged(self) -> bool:
        """Return whether the angle and the projected gradient both pass."""

        return self.status == "converged"


def relax_at_dihedral(
    system: MolecularSystem,
    atoms: Sequence[int],
    moving_atoms: Iterable[int],
    angle_rad: float,
    energy_gradient: Callable[[MolecularSystem], tuple[float, np.ndarray]],
    *,
    max_steps: int = 100,
    gradient_tol: float = 1e-4,
    angle_tol: float = 1e-8,
) -> FixedTorsionResult:
    """Minimize the energy of a molecule at one fixed signed dihedral angle.

    The relaxation starts from the rigid rotation of `rotate_to_dihedral`, which defines
    ``atoms``, ``moving_atoms`` and the sign of the angle. After that every atom may move. The
    angle is an equality constraint, so no restoring force shifts it or adds to the energy.

    Each step follows a limited-memory BFGS direction perpendicular to the gradient of the
    dihedral angle. The angle is then restored with the smallest Cartesian displacement, and
    the step is shortened until the energy decreases. The result is a stationary point near the
    start, usually a local minimum. Second derivatives are not checked.

    Overall translation and rotation are not removed. For an isolated molecule neither the
    energy nor the angle depends on them, so the steps do not drive them. If the energy
    depends on the position in space, for example near external charges, they relax too.

    Args:
        system: Molecule to start from. It is not changed.
        atoms: Indices of the four different atoms that define the angle.
        moving_atoms: Indices of the atoms that turn in the initial rigid rotation.
        angle_rad: Target angle in radians. Values that differ by full turns are equivalent.
        energy_gradient: Function that returns the energy in hartree and its gradient of shape
            ``(n_atoms, 3)`` in hartree/bohr. The gradient has to be the derivative of that
            energy, not the force. Its exceptions are passed on.
        max_steps: Largest number of accepted steps. Zero evaluates the rigid starting point.
        gradient_tol: Limit for ``projected_gradient_max`` in hartree/bohr.
        angle_tol: Limit for the absolute value of ``angle_residual_rad``.

    Returns:
        The last accepted geometry with its residuals and the reason for stopping. Check
        ``converged`` before using it as a constrained minimum.

    Raises:
        ValueError: If an input is invalid, the dihedral angle is undefined at the start, or
            ``energy_gradient`` returns a wrong shape or a value that is not finite.
        MemoryError: If the molecule and the step history do not fit the shared memory budget.
            ``energy_gradient`` has to reserve its own memory.
    """

    step_limit = _require_int(max_steps, "max_steps")
    if step_limit < 0:
        msg = f"max_steps must not be negative, got {step_limit}"
        raise ValueError(msg)
    gradient_limit = _validate_nonneg_real(gradient_tol, "gradient_tol")
    angle_limit = _validate_nonneg_real(angle_tol, "angle_tol")
    start, _ = rotate_to_dihedral(system, atoms, moving_atoms, angle_rad)
    dihedral = list(atoms)
    # Rebuilding the molecule lists all atom pairs, see `rotate_to_dihedral`. The step history
    # holds 40 arrays of 24 bytes per atom, and the rest covers the arrays of one step.
    _admission.ensure_workspace(64 * start.n_atoms**2 + 2048 * start.n_atoms)

    point = _evaluate(energy_gradient, start, dihedral, angle_rad)
    start_energy, evaluations = point.energy, 1
    moves: deque[np.ndarray] = deque(maxlen=_HISTORY)
    changes: deque[np.ndarray] = deque(maxlen=_HISTORY)
    for steps in range(step_limit + 1):
        if point.sine < _MIN_SINE:
            status = "nearly_linear"
            break
        if point.gradient_max <= gradient_limit:
            status = "converged" if abs(point.residual) <= angle_limit else "angle_not_reached"
            break
        if steps == step_limit:
            status = "max_steps"
            break

        direction = _lbfgs_direction(point.gradient, moves, changes).reshape(-1, 3)
        _, direction = _split(direction, dihedral, point.normal)
        longest = float(np.max(np.linalg.norm(direction, axis=1)))
        direction *= min(1.0, _MAX_MOVE_BOHR / longest)
        descent = float(np.sum(point.gradient * direction))
        # Close to the minimum the decrease disappears in the rounding of the total energy.
        rounding = 1e-12 * max(1.0, abs(point.energy))
        for trial_index in range(_MAX_TRIALS):
            scale = 0.5**trial_index
            moved = _restored(point.system, scale * direction, dihedral, angle_rad)
            if moved is None:
                continue
            trial = _evaluate(energy_gradient, moved, dihedral, angle_rad)
            evaluations += 1
            if trial.energy <= point.energy + 1e-4 * scale * descent + rounding:
                break
        else:
            status = "line_search_failed"
            break

        # Compare both points in the space that is perpendicular to the new constraint.
        move = trial.system.positions_bohr - point.system.positions_bohr
        _, move = _split(move, dihedral, trial.normal)
        _, change = _split(trial.gradient - point.gradient, dihedral, trial.normal)
        if _valid_lbfgs_pair(move, change):
            moves.append(move)
            changes.append(change)
        point = trial

    return FixedTorsionResult(
        system=point.system,
        energy=point.energy,
        start_energy=start_energy,
        dihedral_rad=point.angle,
        angle_residual_rad=point.residual,
        projected_gradient_max=point.gradient_max,
        energy_slope=point.slope,
        steps=steps,
        evaluations=evaluations,
        status=status,
    )


class _Point(NamedTuple):
    """Energy and constraint at one geometry."""

    system: MolecularSystem
    energy: float
    angle: float
    residual: float
    sine: float
    normal: np.ndarray
    slope: float
    gradient: np.ndarray  # Without the part along the constraint.
    gradient_max: float


def _evaluate(
    energy_gradient: Callable[[MolecularSystem], tuple[float, np.ndarray]],
    system: MolecularSystem,
    atoms: list[int],
    target: float,
) -> _Point:
    """Call the energy function once and measure both residuals at the same geometry."""

    returned = energy_gradient(system)
    if not isinstance(returned, tuple) or len(returned) != 2:
        msg = f"energy_gradient must return (energy, gradient), got {type(returned).__name__}"
        raise ValueError(msg)
    energy = _require_finite_real_scalar(returned[0], "energy")
    gradient = _freeze_grad_array(returned[1], system.n_atoms, "gradient")
    angle, normal, sine = _dihedral(system.positions_bohr, atoms)
    slope, projected = _split(gradient, atoms, normal)
    return _Point(
        system=system,
        energy=energy,
        angle=angle,
        residual=math.remainder(angle - target, 2.0 * math.pi),
        sine=sine,
        normal=normal,
        slope=slope,
        gradient=projected,
        gradient_max=float(np.max(np.abs(projected))),
    )


def _dihedral(positions: np.ndarray, atoms: list[int]) -> tuple[float, np.ndarray, float]:
    """Return the signed angle, its gradient for the four atoms and the smaller sine.

    An end atom changes the angle by moving around the axis. An axis atom tilts the axis, which
    shifts both end atoms relative to it in proportion to their positions along the axis.
    """

    axis, length, offsets, angle = _dihedral_frame(positions, atoms)
    first, second, third, fourth = positions[atoms]
    bonds = np.array([first - second, fourth - third])
    distances = np.linalg.norm(offsets, axis=1)
    start, end = offsets / distances[:, None] ** 2
    before, after = bonds @ axis / length
    normal = np.array(
        [
            -start,
            (1.0 - before) * start + after * end,
            before * start - (1.0 + after) * end,
            end,
        ]
    )
    return angle, normal, float(np.min(distances / np.linalg.norm(bonds, axis=1)))


def _split(values: np.ndarray, atoms: list[int], normal: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the coefficient of the constraint gradient in ``values`` and the remainder."""

    coefficient = float(np.sum(values[atoms] * normal) / np.sum(normal**2))
    remainder = np.array(values)
    remainder[atoms] -= coefficient * normal
    return coefficient, remainder


def _restored(
    system: MolecularSystem, move: np.ndarray, atoms: list[int], target: float
) -> MolecularSystem | None:
    """Move the atoms and restore the angle, or return None if there is no valid geometry."""

    positions = system.positions_bohr + move
    try:
        for _ in range(_CORRECTIONS):
            angle, normal, _ = _dihedral(positions, atoms)
            residual = math.remainder(angle - target, 2.0 * math.pi)
            positions[atoms] -= residual * normal / np.sum(normal**2)
        # An undefined angle or two nuclei at the same position raise a ValueError.
        return replace(system, positions_bohr=positions) if abs(residual) <= _RESTORED_RAD else None
    except ValueError:
        return None
