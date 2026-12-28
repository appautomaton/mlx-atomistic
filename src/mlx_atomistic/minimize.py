"""Energy minimization helpers for molecular mechanics systems."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from scipy.optimize import minimize as scipy_minimize

from mlx_atomistic import _admission
from mlx_atomistic._lbfgs_math import _search_direction, _valid_lbfgs_pair
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.force_evaluation import (
    ForceTerm,
    _as_force_terms,
    _energy_forces_from_terms,
    _redistribute_virtual_site_forces,
    _validate_neighbor_coverage,
    _virtual_site_evaluation_positions,
)
from mlx_atomistic.lj import _lj_workspace_bytes
from mlx_atomistic.neighbors import NeighborListManager, _bounded_metal_md_cache
from mlx_atomistic.virtual_sites import VirtualSiteManager

_EnergyForces = Callable[[mx.array], tuple[mx.array, mx.array]]

_ARMIJO_C1 = 1e-4
_LBFGS_WOLFE_C2 = 0.9
_CG_WOLFE_C2 = 0.4
_MAX_LINE_SEARCH_EVALS = 25
_DEFAULT_INITIAL_STEP_CAP = 0.25
_DEFAULT_UNBOUNDED_STEP_CAP = 10.0


@dataclass(frozen=True)
class MinimizationResult:
    """Result of a local force-based energy minimization.

    Args:
        positions: Final coordinates with shape ``(n_atoms, 3)``.
        energy: Final potential energy scalar.
        energy_history: Recorded potential energy values along the run.
        max_force_history: Recorded maximum absolute force component along the run.
        steps: Number of accepted optimization steps.
        converged: Whether the final maximum force component met ``force_tolerance``.
        method: Normalized optimizer name used for the run.
        convergence_reason: Human-readable stopping condition.
        positions_history: Optional ``(n_recorded, n_atoms, 3)`` coordinate
            trajectory recorded when ``record_trajectory=True``. When ``cell``
            is provided, these coordinates are wrapped into the primary cell
            to match ``positions``.
        forces_history: Optional ``(n_recorded, n_atoms, 3)`` force trajectory
            recorded when ``record_trajectory=True``.
        search_directions: Optional ``(n_accepted, n_atoms, 3)`` descent search
            directions accepted at each step when ``record_trajectory=True``.
        lbfgs_displacements: Optional tuple of float64 flat displacement vectors
            ``s_k = x_{k+1} - x_k`` accepted by ``_valid_lbfgs_pair`` when
            ``record_trajectory=True``. When ``cell`` is provided, these remain
            continuous unwrapped displacements across periodic boundaries.
        lbfgs_gradient_diffs: Optional tuple of float64 flat gradient difference
            vectors ``y_k = g_{k+1} - g_k`` paired with ``lbfgs_displacements``.
    """

    positions: mx.array
    energy: mx.array
    energy_history: mx.array
    max_force_history: mx.array
    steps: int
    converged: bool
    method: str = "steepest_descent"
    convergence_reason: str = ""
    positions_history: mx.array | None = None
    forces_history: mx.array | None = None
    search_directions: mx.array | None = None
    lbfgs_displacements: tuple[np.ndarray, ...] | None = None
    lbfgs_gradient_diffs: tuple[np.ndarray, ...] | None = None


@dataclass(frozen=True)
class _LineSearchCandidate:
    unwrapped: np.ndarray
    eval_positions: mx.array
    energy_mx: mx.array
    forces_mx: mx.array
    energy: float
    forces: np.ndarray
    directional_derivative: float


def _only_rejects_geometry(error: ValueError) -> bool:
    # A marker on the error keeps this module independent of the packages that raise it.
    return getattr(error, "rejects_trial_geometry", False) is True


def _reject_marked_trials(energy_forces: _EnergyForces) -> _EnergyForces:
    """Return a trial evaluation with infinite energy where a term refuses the geometry.

    Every line search already rejects such an energy and shortens the step. The starting
    geometry must use the original function, so that its error reaches the caller.
    """

    def evaluate(positions: mx.array) -> tuple[mx.array, mx.array]:
        try:
            return energy_forces(positions)
        except ValueError as error:
            if not _only_rejects_geometry(error):
                raise
        return mx.array(float("inf"), dtype=positions.dtype), mx.zeros_like(positions)

    return evaluate


def _validate_real_scalar(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a finite real number"
        raise ValueError(msg)
    scalar = float(value)
    if not np.isfinite(scalar):
        msg = f"{name} must be a finite real number"
        raise ValueError(msg)
    return scalar


def _validated_positions(positions, *, dtype: mx.Dtype) -> mx.array:
    arr = as_mx_array(positions, dtype=dtype)
    if arr.ndim != 2 or arr.shape[1] != 3:
        msg = "positions must have shape (n_particles, 3)"
        raise ValueError(msg)
    if arr.shape[0] == 0:
        msg = "positions must contain at least one particle"
        raise ValueError(msg)
    return arr


def _is_finite_state(
    positions: mx.array | np.ndarray,
    energy: mx.array | float,
    forces: mx.array | np.ndarray,
) -> bool:
    mx_flags: list[mx.array] = []
    if isinstance(positions, mx.array):
        mx_flags.append(mx.all(mx.isfinite(positions)))
    elif not np.isfinite(np.asarray(positions, dtype=np.float64)).all():
        return False
    if isinstance(energy, mx.array):
        mx_flags.append(mx.all(mx.isfinite(energy)))
    elif not np.isfinite(float(energy)):
        return False
    if isinstance(forces, mx.array):
        mx_flags.append(mx.all(mx.isfinite(forces)))
    elif not np.isfinite(np.asarray(forces, dtype=np.float64)).all():
        return False
    if not mx_flags:
        return True
    combined = mx_flags[0]
    for flag in mx_flags[1:]:
        combined = combined & flag
    return bool(combined.item())


def _non_finite_initial_result(
    initial_positions: mx.array,
    *,
    method: str,
    record_trajectory: bool,
    include_lbfgs_pairs: bool,
    energy: mx.array | None = None,
    forces: mx.array | None = None,
) -> MinimizationResult:
    dtype = initial_positions.dtype
    n_atoms = initial_positions.shape[0]
    energy_mx = mx.array(float("nan"), dtype=dtype) if energy is None else energy
    forces_mx = (
        mx.full(initial_positions.shape, float("nan"), dtype=dtype)
        if forces is None
        else forces
    )
    max_force_mx = mx.max(mx.abs(forces_mx))
    return MinimizationResult(
        positions=initial_positions,
        energy=energy_mx,
        energy_history=mx.stack([energy_mx]),
        max_force_history=mx.stack([max_force_mx]),
        steps=0,
        converged=False,
        method=method,
        convergence_reason="non_finite",
        positions_history=mx.stack([initial_positions]) if record_trajectory else None,
        forces_history=mx.stack([forces_mx]) if record_trajectory else None,
        search_directions=(
            mx.zeros((0, n_atoms, 3), dtype=dtype) if record_trajectory else None
        ),
        lbfgs_displacements=() if (record_trajectory and include_lbfgs_pairs) else None,
        lbfgs_gradient_diffs=() if (record_trajectory and include_lbfgs_pairs) else None,
    )


@contextmanager
def _strict_neighbor_checks(
    neighbor_manager: NeighborListManager | None,
) -> Iterator[None]:
    if neighbor_manager is None:
        yield
        return
    prev_interval = neighbor_manager.check_interval
    neighbor_manager.check_interval = 1
    neighbor_manager.updates_since_check = 0
    try:
        yield
    finally:
        neighbor_manager.check_interval = prev_interval
        neighbor_manager.updates_since_check = 0


def _eval_positions(
    unwrapped: np.ndarray,
    cell: Cell | None,
    *,
    dtype: mx.Dtype,
) -> mx.array:
    positions = as_mx_array(unwrapped, dtype=dtype)
    if cell is not None:
        positions = cell.wrap(positions)
    return positions


def _quantize_unwrapped(unwrapped: np.ndarray, dtype: mx.Dtype) -> np.ndarray:
    if dtype == mx.float32:
        return unwrapped.astype(np.float32).astype(np.float64)
    return np.asarray(unwrapped, dtype=np.float64)


def _max_atom_norm(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.max(np.linalg.norm(values.reshape((-1, 3)), axis=1)))


def _min_cell_height(cell: Cell | None) -> float | None:
    if cell is None:
        return None
    matrix = np.asarray(cell.matrix, dtype=np.float64)
    volume = abs(float(np.linalg.det(matrix)))
    heights = [
        volume / max(float(np.linalg.norm(np.cross(matrix[j], matrix[k]))), 1e-30)
        for j, k in ((1, 2), (2, 0), (0, 1))
    ]
    return min(heights)


def _stack_search_directions(
    directions: list[mx.array],
    n_atoms: int,
    dtype: mx.Dtype,
) -> mx.array:
    if not directions:
        return mx.zeros((0, n_atoms, 3), dtype=dtype)
    return mx.stack(directions)


def _line_search_strong_wolfe(
    current_unwrapped: np.ndarray,
    current_energy: float,
    current_forces: np.ndarray,
    direction: np.ndarray,
    *,
    eval_fn: Callable[[np.ndarray], tuple[mx.array, mx.array, mx.array]],
    dtype: mx.Dtype,
    alpha_init: float,
    alpha_max: float,
    min_step_size: float,
    backtracking: float,
    c1: float = _ARMIJO_C1,
    c2: float = _LBFGS_WOLFE_C2,
    max_evaluations: int = _MAX_LINE_SEARCH_EVALS,
) -> _LineSearchCandidate | None:
    """Run Armijo and strong-Wolfe bracket-and-zoom line search with monotone fallback."""
    phi0 = current_energy
    if not np.isfinite(phi0):
        return None
    if not (np.isfinite(current_unwrapped).all() and np.isfinite(current_forces).all()):
        return None
    gradient_flat = (-current_forces).reshape(-1)
    direction_flat = direction.reshape(-1)
    dphi0 = float(np.dot(gradient_flat, direction_flat))
    if not np.isfinite(dphi0) or dphi0 >= 0.0:
        return None
    max_atom = _max_atom_norm(direction)
    if max_atom <= 0.0 or not np.isfinite(max_atom):
        return None

    min_alpha = min_step_size / max(1.0, max_atom)
    force_norm = float(np.linalg.norm(current_forces))
    eps = (
        float(np.finfo(np.float32).eps)
        if dtype == mx.float32
        else float(np.finfo(np.float64).eps)
    )

    def try_alpha(alpha: float) -> tuple[str, _LineSearchCandidate | None]:
        trial_unwrapped = _quantize_unwrapped(current_unwrapped + alpha * direction, dtype)
        if np.array_equal(trial_unwrapped, current_unwrapped):
            return ("quantized", None)
        if not np.isfinite(trial_unwrapped).all():
            return ("nonfinite", None)
        eval_pos, energy_mx, forces_mx = eval_fn(trial_unwrapped)
        eval_pos_np = np.asarray(eval_pos, dtype=np.float64)
        energy_val = float(np.asarray(energy_mx))
        forces_val = np.asarray(forces_mx, dtype=np.float64)
        if not (
            np.isfinite(eval_pos_np).all()
            and np.isfinite(energy_val)
            and np.isfinite(forces_val).all()
        ):
            return ("nonfinite", None)
        dphi_val = float(np.dot((-forces_val).reshape(-1), direction_flat))
        return (
            "ok",
            _LineSearchCandidate(
                unwrapped=trial_unwrapped,
                eval_positions=eval_pos,
                energy_mx=energy_mx,
                forces_mx=forces_mx,
                energy=energy_val,
                forces=forces_val,
                directional_derivative=dphi_val,
            ),
        )

    def satisfies_armijo(candidate: _LineSearchCandidate) -> bool:
        if candidate.energy > phi0:
            return False
        displacement = (candidate.unwrapped - current_unwrapped).reshape(-1)
        directional_change = float(np.dot(gradient_flat, displacement))
        if directional_change < 0.0 and candidate.energy <= phi0 + c1 * directional_change:
            return True
        return (
            directional_change <= 0.0
            and abs(directional_change) <= 16.0 * eps * max(1.0, abs(phi0))
            and float(np.linalg.norm(candidate.forces)) < force_norm
        )

    best_valid: _LineSearchCandidate | None = None

    def record_best(candidate: _LineSearchCandidate) -> None:
        nonlocal best_valid
        if best_valid is None or candidate.energy < best_valid.energy:
            best_valid = candidate
            return
        if candidate.energy == best_valid.energy and float(
            np.linalg.norm(candidate.forces)
        ) < float(np.linalg.norm(best_valid.forces)):
            best_valid = candidate

    def zoom(
        alpha_lo: float,
        lo_energy: float,
        lo_dphi: float,
        alpha_hi: float,
        hi_energy: float,
        evals_left: int,
    ) -> _LineSearchCandidate | None:
        for _ in range(evals_left):
            span = abs(alpha_hi - alpha_lo)
            if span <= min_alpha:
                break
            if np.isfinite(hi_energy) and np.isfinite(lo_dphi):
                denom = 2.0 * (hi_energy - lo_energy - lo_dphi * (alpha_hi - alpha_lo))
                if denom > 0.0:
                    alpha_j = alpha_lo - (lo_dphi * (alpha_hi - alpha_lo) ** 2) / denom
                    lower_bound = min(alpha_lo, alpha_hi) + 0.1 * span
                    upper_bound = max(alpha_lo, alpha_hi) - 0.1 * span
                    if not (lower_bound <= alpha_j <= upper_bound):
                        alpha_j = 0.5 * (alpha_lo + alpha_hi)
                else:
                    alpha_j = 0.5 * (alpha_lo + alpha_hi)
            else:
                alpha_j = 0.5 * (alpha_lo + alpha_hi)
            status, candidate = try_alpha(alpha_j)
            if status == "quantized":
                break
            if status == "nonfinite" or candidate is None:
                alpha_hi = alpha_j
                hi_energy = float("inf")
                continue
            if not satisfies_armijo(candidate) or candidate.energy > lo_energy:
                alpha_hi = alpha_j
                hi_energy = candidate.energy
            else:
                record_best(candidate)
                if abs(candidate.directional_derivative) <= -c2 * dphi0:
                    return candidate
                if candidate.directional_derivative * (alpha_hi - alpha_lo) >= 0.0:
                    alpha_hi = alpha_lo
                    hi_energy = lo_energy
                alpha_lo = alpha_j
                lo_energy = candidate.energy
                lo_dphi = candidate.directional_derivative
        return best_valid

    alpha_prev = 0.0
    energy_prev = phi0
    dphi_prev = dphi0
    upper_reject: tuple[float, float] | None = None
    alpha = min(max(alpha_init, min_alpha), alpha_max) if alpha_max >= min_alpha else alpha_max
    evaluations = 0

    while evaluations < max_evaluations and alpha >= min_alpha:
        status, candidate = try_alpha(alpha)
        if status == "quantized":
            if alpha_prev == 0.0 and upper_reject is None and alpha < alpha_max:
                next_alpha = min(2.0 * alpha, alpha_max)
                if next_alpha <= alpha:
                    break
                alpha = next_alpha
                continue
            break
        evaluations += 1
        if status == "nonfinite" or candidate is None:
            if alpha_prev > 0.0:
                return zoom(
                    alpha_prev,
                    energy_prev,
                    dphi_prev,
                    alpha,
                    float("inf"),
                    max_evaluations - evaluations,
                )
            upper_reject = (alpha, float("inf"))
            alpha *= min(backtracking, 0.25)
            continue

        armijo_ok = satisfies_armijo(candidate)
        if not armijo_ok or (alpha_prev > 0.0 and candidate.energy > energy_prev):
            if alpha_prev > 0.0:
                return zoom(
                    alpha_prev,
                    energy_prev,
                    dphi_prev,
                    alpha,
                    candidate.energy,
                    max_evaluations - evaluations,
                )
            upper_reject = (alpha, candidate.energy)
            denom = 2.0 * (candidate.energy - phi0 - alpha * dphi0)
            if np.isfinite(denom) and denom > 0.0:
                alpha_quad = -(dphi0 * alpha * alpha) / denom
                alpha = min(max(alpha_quad, 0.1 * alpha), backtracking * alpha)
            else:
                alpha *= backtracking
            continue

        record_best(candidate)
        if abs(candidate.directional_derivative) <= -c2 * dphi0:
            return candidate
        if candidate.directional_derivative >= 0.0:
            return zoom(
                alpha,
                candidate.energy,
                candidate.directional_derivative,
                alpha_prev,
                energy_prev,
                max_evaluations - evaluations,
            )
        if upper_reject is not None:
            return zoom(
                alpha,
                candidate.energy,
                candidate.directional_derivative,
                upper_reject[0],
                upper_reject[1],
                max_evaluations - evaluations,
            )
        if alpha >= alpha_max:
            return candidate
        alpha_prev = alpha
        energy_prev = candidate.energy
        dphi_prev = candidate.directional_derivative
        alpha = min(2.0 * alpha, alpha_max)

    return best_valid


def _admit_minimization(
    atoms: int,
    max_steps: int,
    *,
    dtype: mx.Dtype,
    method: str,
    periodic: bool,
    record: bool,
    history_size: int,
    virtual_sites: VirtualSiteManager | None,
    force_workspace: int,
) -> None:
    coordinates = atoms * 3 * dtype.size
    host_vector = atoms * 3 * 8
    records = max_steps + 1  # Includes the input even when no step is accepted.
    # Current and trial states, forces, directions and line-search scratch.
    # Native and SciPy host vectors already use FP64 at either MLX precision.
    state = 8 * coordinates + 8 * host_vector + force_workspace
    if virtual_sites is not None:
        state += 24 * (atoms + virtual_sites.n_virtual_sites)
    lbfgs = method in {"l-bfgs", "l-bfgs-two-loop"}
    scipy = (
        method in {"l-bfgs", "conjugate-gradient"} and not periodic and not record
    )
    if scipy:
        # SciPy records all objective calls. The pending force maxima can
        # hold their input force buffers until the result is stacked.
        calls_per_step = 20 if lbfgs else 64
        records = 1 + calls_per_step * max_steps + int(max_steps > 0)
        state += records * coordinates
        if lbfgs and max_steps:
            state += 20 * host_vector  # SciPy's default ten FP64 curvature pairs.
    elif lbfgs:
        state += 2 * host_vector * min(max_steps, history_size)

    # Scalar energy and force histories are recorded for every method.
    retention = 256 * records
    if record:
        # The position/force histories and accepted directions coexist with
        # the three stacked arrays. Curvature pairs are retained as FP64.
        retention += (2 * records + max_steps) * (2 * coordinates + 128)
        if lbfgs:
            retention += max_steps * (2 * host_vector + 256)
    _admission.admit(additional_bytes=state + retention)
    _admission.cover_workspace(force_workspace)


@_admission.workspace_scope()
def minimize_energy(
    positions,
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
    *,
    cell: Cell | None = None,
    max_steps: int = 200,
    step_size: float = 1e-3,
    force_tolerance: float = 1e-3,
    backtracking: float = 0.5,
    min_step_size: float = 1e-12,
    neighbor_manager: NeighborListManager | None = None,
    virtual_sites: VirtualSiteManager | None = None,
    method: str = "steepest_descent",
    record_trajectory: bool = False,
    history_size: int = 5,
) -> MinimizationResult:
    """Minimize potential energy with a selectable local optimizer.

    Args:
        positions: Initial particle coordinates with shape ``(n_atoms, 3)``.
            An explicit ``mx.float64`` array keeps double precision on the CPU
            for trial coordinates, force-term inputs, returned positions and
            recorded positions when ``cell``, ``neighbor_manager`` and
            ``virtual_sites`` are all ``None``. Other inputs and configurations
            use float32 coordinates, including NumPy float64 inputs.
        force_terms: One ``ForceTerm`` or a non-empty sequence of force terms.
            Each term controls its own arithmetic and may convert coordinates
            to lower precision internally.
        cell: Optional periodic simulation cell. When provided for L-BFGS or
            conjugate gradient, the native engine optimizes continuous
            unwrapped coordinates and wraps coordinates cleanly for force
            evaluation and return.
        max_steps: Maximum number of optimization iterations.
        step_size: Initial trial step scale for steepest descent.
        force_tolerance: Convergence threshold on the maximum absolute force
            component.
        backtracking: Backtracking contraction factor in ``(0, 1)``.
        min_step_size: Minimum line-search step floor.
        neighbor_manager: Optional periodic neighbor-list manager. It must
            share ``cell`` and cover the interaction cutoff of every term.
        virtual_sites: Reconstruct sites for force and neighbor evaluation.
            Inputs and optimized coordinates contain only real atoms.
        method: Optimizer name (``"steepest_descent"``, ``"conjugate_gradient"``,
            ``"l-bfgs"``, or ``"l-bfgs-two-loop"`` and common aliases).
        record_trajectory: When ``True``, record ``positions_history``,
            ``forces_history``, ``search_directions``, and (for L-BFGS methods)
            valid ``(s_k, y_k)`` curvature pairs on ``MinimizationResult``.
        history_size: Number of recent curvature pairs retained in the native
            two-loop L-BFGS inverse-Hessian window.

    Returns:
        MinimizationResult: Final coordinates, energy, convergence metadata,
            and optional recorded trajectory fields.

    Raises:
        TypeError: If ``record_trajectory`` is not a boolean.
        ValueError: If numeric controls, ``positions`` shape, ``force_terms``,
            or ``method`` are invalid, or if ``neighbor_manager`` cannot cover
            every term. An error of a force term also reaches the caller. The
            exception is an error with ``rejects_trial_geometry = True``, such as
            the one for an unstable electronic reference. It stops the run at the
            starting geometry and only shortens the step at a trial geometry.
    """

    if (
        isinstance(max_steps, (bool, np.bool_))
        or not isinstance(max_steps, (int, np.integer))
        or int(max_steps) < 0
    ):
        msg = "max_steps must be a non-negative integer"
        raise ValueError(msg)
    resolved_max_steps = int(max_steps)
    resolved_step_size = _validate_real_scalar(step_size, "step_size")
    resolved_min_step_size = _validate_real_scalar(min_step_size, "min_step_size")
    resolved_force_tolerance = _validate_real_scalar(force_tolerance, "force_tolerance")
    resolved_backtracking = _validate_real_scalar(backtracking, "backtracking")
    if resolved_step_size <= 0.0 or resolved_min_step_size <= 0.0:
        msg = "step sizes must be positive"
        raise ValueError(msg)
    if not 0.0 < resolved_backtracking < 1.0:
        msg = "backtracking must be between 0 and 1"
        raise ValueError(msg)
    if resolved_force_tolerance <= 0.0:
        msg = "force_tolerance must be positive"
        raise ValueError(msg)
    if not isinstance(record_trajectory, (bool, np.bool_)):
        msg = "record_trajectory must be a boolean"
        raise TypeError(msg)
    if (
        isinstance(history_size, (bool, np.bool_))
        or not isinstance(history_size, (int, np.integer))
        or int(history_size) <= 0
    ):
        msg = "history_size must be a positive integer"
        raise ValueError(msg)

    record = bool(record_trajectory)
    lbfgs_history = int(history_size)
    method_name = _normalize_method(method)
    terms = _as_force_terms(force_terms)
    _validate_neighbor_coverage(terms, cell=cell, neighbor_manager=neighbor_manager)
    explicit_fp64 = (
        isinstance(positions, mx.array)
        and positions.dtype == mx.float64
        and cell is None
        and neighbor_manager is None
        and virtual_sites is None
    )
    dtype = mx.float64 if explicit_fp64 else mx.float32
    shape = getattr(positions, "shape", None)
    initial_positions = None
    if shape is not None and len(shape) == 2 and shape[1] == 3 and shape[0] > 0:
        atoms = int(shape[0])
    elif (
        isinstance(positions, (list, tuple))
        and positions
        and isinstance(positions[0], (list, tuple, np.ndarray))
        and len(positions[0]) == 3
    ):
        atoms = len(positions)
    else:
        initial_positions = _validated_positions(positions, dtype=dtype)
        atoms = initial_positions.shape[0]
    _admit_minimization(
        atoms,
        resolved_max_steps,
        dtype=dtype,
        method=method_name,
        periodic=cell is not None,
        record=record,
        history_size=lbfgs_history,
        virtual_sites=virtual_sites,
        force_workspace=_lj_workspace_bytes(
            atoms + (0 if virtual_sites is None else virtual_sites.n_virtual_sites),
            terms,
            neighbor_manager=neighbor_manager,
            cell=cell,
        ),
    )
    if initial_positions is None:
        initial_positions = _validated_positions(positions, dtype=dtype)

    def energy_forces(real: mx.array) -> tuple[mx.array, mx.array]:
        # Use the same reconstructed coordinates for the pair list and force terms.
        full = _virtual_site_evaluation_positions(real, virtual_sites, cell)
        pairs = None if neighbor_manager is None else neighbor_manager.update(full).interactions
        energy, forces = _energy_forces_from_terms(
            full, terms, cell=cell, pairs=pairs, position_dtype=dtype
        )
        return energy, _redistribute_virtual_site_forces(forces, full, virtual_sites, cell)

    exec_stream = mx.stream(mx.cpu) if explicit_fp64 else nullcontext()
    with exec_stream, _bounded_metal_md_cache(), _strict_neighbor_checks(neighbor_manager):
        if method_name == "l-bfgs-two-loop":
            result = _minimize_lbfgs_two_loop(
                initial_positions,
                energy_forces,
                cell=cell,
                max_steps=resolved_max_steps,
                force_tolerance=resolved_force_tolerance,
                backtracking=resolved_backtracking,
                min_step_size=resolved_min_step_size,
                method="l-bfgs-two-loop",
                record_trajectory=record,
                history_size=lbfgs_history,
            )
        elif method_name == "l-bfgs":
            if record or cell is not None:
                result = _minimize_lbfgs_two_loop(
                    initial_positions,
                    energy_forces,
                    cell=cell,
                    max_steps=resolved_max_steps,
                    force_tolerance=resolved_force_tolerance,
                    backtracking=resolved_backtracking,
                    min_step_size=resolved_min_step_size,
                    method="l-bfgs",
                    record_trajectory=record,
                    history_size=lbfgs_history,
                )
            else:
                result = _minimize_with_scipy(
                    initial_positions,
                    energy_forces,
                    cell=cell,
                    max_steps=resolved_max_steps,
                    force_tolerance=resolved_force_tolerance,
                    method=method_name,
                )
        elif method_name == "conjugate-gradient":
            if record or cell is not None:
                result = _minimize_conjugate_gradient(
                    initial_positions,
                    energy_forces,
                    cell=cell,
                    max_steps=resolved_max_steps,
                    force_tolerance=resolved_force_tolerance,
                    backtracking=resolved_backtracking,
                    min_step_size=resolved_min_step_size,
                    method="conjugate-gradient",
                    record_trajectory=record,
                )
            else:
                result = _minimize_with_scipy(
                    initial_positions,
                    energy_forces,
                    cell=cell,
                    max_steps=resolved_max_steps,
                    force_tolerance=resolved_force_tolerance,
                    method=method_name,
                )
        else:
            result = _minimize_steepest_descent(
                initial_positions,
                energy_forces,
                cell=cell,
                max_steps=resolved_max_steps,
                step_size=resolved_step_size,
                force_tolerance=resolved_force_tolerance,
                backtracking=resolved_backtracking,
                min_step_size=resolved_min_step_size,
                record_trajectory=record,
            )

        if neighbor_manager is not None and np.isfinite(
            np.asarray(result.positions, dtype=np.float64)
        ).all():
            neighbor_manager.update(
                _virtual_site_evaluation_positions(result.positions, virtual_sites, cell)
            )
    return result


def _normalize_method(method: str) -> str:
    normalized = method.lower().replace("_", "-")
    aliases = {
        "sd": "steepest-descent",
        "steepest": "steepest-descent",
        "steepest-descent": "steepest-descent",
        "lbfgs": "l-bfgs",
        "l-bfgs": "l-bfgs",
        "l-bfgs-b": "l-bfgs",
        "lbfgs-two-loop": "l-bfgs-two-loop",
        "l-bfgs-two-loop": "l-bfgs-two-loop",
        "cg": "conjugate-gradient",
        "conjugate-gradient": "conjugate-gradient",
    }
    try:
        return aliases[normalized]
    except KeyError as err:
        expected = sorted(set(aliases.values()))
        msg = f"unknown minimization method {method!r}; expected one of {expected}"
        raise ValueError(msg) from err


def _minimize_steepest_descent(
    current_positions: mx.array,
    energy_forces: _EnergyForces,
    *,
    cell: Cell | None,
    max_steps: int,
    step_size: float,
    force_tolerance: float,
    backtracking: float,
    min_step_size: float,
    record_trajectory: bool = False,
) -> MinimizationResult:
    if not np.isfinite(np.asarray(current_positions, dtype=np.float64)).all():
        return _non_finite_initial_result(
            current_positions,
            method="steepest_descent",
            record_trajectory=record_trajectory,
            include_lbfgs_pairs=False,
        )
    if cell is not None:
        current_positions = cell.wrap(current_positions)
    energy, forces = energy_forces(current_positions)
    trial_energy_forces = _reject_marked_trials(energy_forces)
    if not _is_finite_state(current_positions, energy, forces):
        return _non_finite_initial_result(
            current_positions,
            method="steepest_descent",
            record_trajectory=record_trajectory,
            include_lbfgs_pairs=False,
            energy=energy,
            forces=forces,
        )
    max_force = mx.max(mx.abs(forces))
    energy_history = [energy]
    max_force_history = [max_force]
    positions_history = [current_positions] if record_trajectory else None
    forces_history = [forces] if record_trajectory else None
    search_directions: list[mx.array] | None = [] if record_trajectory else None
    mx.eval(max_force, energy)
    converged = bool(float(max_force.item()) <= force_tolerance)
    steps_taken = 0
    convergence_reason = "force_tolerance" if converged else "max_steps"

    for step in range(1, max_steps + 1):
        if converged:
            break
        trial_step = step_size
        accepted = False
        step_direction = forces
        current_energy_value = float(energy.item())
        while trial_step >= min_step_size:
            trial_positions = current_positions + trial_step * step_direction
            if cell is not None:
                trial_positions = cell.wrap(trial_positions)
            if not bool(mx.all(mx.isfinite(trial_positions)).item()):
                trial_step *= backtracking
                continue
            trial_energy, trial_forces = trial_energy_forces(trial_positions)
            trial_finite_mx = mx.all(mx.isfinite(trial_energy)) & mx.all(
                mx.isfinite(trial_forces)
            )
            trial_max_force = mx.max(mx.abs(trial_forces))
            mx.eval(trial_finite_mx, trial_energy, trial_max_force)
            trial_energy_value = float(trial_energy.item())
            if bool(trial_finite_mx.item()) and trial_energy_value <= current_energy_value:
                current_positions = trial_positions
                energy = trial_energy
                forces = trial_forces
                max_force = trial_max_force
                accepted = True
                break
            trial_step *= backtracking
        if not accepted:
            convergence_reason = "line_search_failed"
            break
        steps_taken = step
        energy_history.append(energy)
        max_force_history.append(max_force)
        if (
            positions_history is not None
            and forces_history is not None
            and search_directions is not None
        ):
            positions_history.append(current_positions)
            forces_history.append(forces)
            search_directions.append(step_direction)
        converged = bool(float(max_force.item()) <= force_tolerance)

    if converged:
        convergence_reason = "force_tolerance"

    return MinimizationResult(
        positions=current_positions,
        energy=energy,
        energy_history=mx.stack(energy_history),
        max_force_history=mx.stack(max_force_history),
        steps=steps_taken,
        converged=converged,
        method="steepest_descent",
        convergence_reason=convergence_reason,
        positions_history=None if positions_history is None else mx.stack(positions_history),
        forces_history=None if forces_history is None else mx.stack(forces_history),
        search_directions=(
            None
            if search_directions is None
            else _stack_search_directions(
                search_directions,
                current_positions.shape[0],
                current_positions.dtype,
            )
        ),
    )


def _minimize_lbfgs_two_loop(
    initial_positions: mx.array,
    energy_forces: _EnergyForces,
    *,
    cell: Cell | None,
    max_steps: int,
    force_tolerance: float,
    backtracking: float,
    min_step_size: float,
    method: str,
    record_trajectory: bool,
    history_size: int,
) -> MinimizationResult:
    if not np.isfinite(np.asarray(initial_positions, dtype=np.float64)).all():
        return _non_finite_initial_result(
            initial_positions,
            method=method,
            record_trajectory=record_trajectory,
            include_lbfgs_pairs=True,
        )
    dtype = initial_positions.dtype
    n_atoms = initial_positions.shape[0]

    trial_energy_forces = _reject_marked_trials(energy_forces)

    def evaluate_trial(unwrapped: np.ndarray) -> tuple[mx.array, mx.array, mx.array]:
        eval_pos = _eval_positions(unwrapped, cell, dtype=dtype)
        energy_val, forces_val = trial_energy_forces(eval_pos)
        return eval_pos, energy_val, forces_val

    current_unwrapped = np.asarray(initial_positions, dtype=np.float64)
    current_eval_positions = _eval_positions(current_unwrapped, cell, dtype=dtype)
    energy_mx, forces_mx = energy_forces(current_eval_positions)
    if not _is_finite_state(current_eval_positions, energy_mx, forces_mx):
        return _non_finite_initial_result(
            current_eval_positions,
            method=method,
            record_trajectory=record_trajectory,
            include_lbfgs_pairs=True,
            energy=energy_mx,
            forces=forces_mx,
        )
    current_energy = float(np.asarray(energy_mx))
    current_forces = np.asarray(forces_mx, dtype=np.float64)
    max_force_mx = mx.max(mx.abs(forces_mx))

    energy_history = [energy_mx]
    max_force_history = [max_force_mx]
    positions_history = [current_eval_positions] if record_trajectory else None
    forces_history = [forces_mx] if record_trajectory else None
    search_directions: list[mx.array] | None = [] if record_trajectory else None
    recorded_s: list[np.ndarray] | None = [] if record_trajectory else None
    recorded_y: list[np.ndarray] | None = [] if record_trajectory else None

    s_window: list[np.ndarray] = []
    y_window: list[np.ndarray] = []

    min_height = _min_cell_height(cell)
    initial_cap = (
        _DEFAULT_INITIAL_STEP_CAP
        if min_height is None
        else min(_DEFAULT_INITIAL_STEP_CAP, 0.25 * min_height)
    )
    step_cap = (
        _DEFAULT_UNBOUNDED_STEP_CAP if min_height is None else 0.25 * min_height
    )

    converged = _is_finite_state(current_eval_positions, energy_mx, forces_mx) and bool(
        float(np.asarray(max_force_mx)) <= force_tolerance
    )
    steps_taken = 0
    convergence_reason = "force_tolerance" if converged else "max_steps"

    for step in range(1, max_steps + 1):
        if converged:
            break
        gradient = -current_forces
        used_lbfgs = bool(s_window)
        direction = _search_direction(
            gradient,
            current_forces,
            optimizer="lbfgs",
            s_history=s_window,
            y_history=y_window,
        )
        if not used_lbfgs or np.array_equal(direction, current_forces):
            used_lbfgs = False

        candidate: _LineSearchCandidate | None = None
        accepted_direction = direction
        for attempt in range(2):
            if attempt == 1:
                if not used_lbfgs:
                    break
                s_window.clear()
                y_window.clear()
                direction = current_forces.copy()
                used_lbfgs = False
            max_atom = _max_atom_norm(direction)
            if max_atom <= 0.0 or not np.isfinite(max_atom):
                continue
            alpha_cap = step_cap if used_lbfgs else initial_cap
            alpha_max = step_cap / max_atom
            alpha_init = min(1.0, alpha_cap / max_atom)
            candidate = _line_search_strong_wolfe(
                current_unwrapped,
                current_energy,
                current_forces,
                direction,
                eval_fn=evaluate_trial,
                dtype=dtype,
                alpha_init=alpha_init,
                alpha_max=max(alpha_init, alpha_max),
                min_step_size=min_step_size,
                backtracking=backtracking,
                c1=_ARMIJO_C1,
                c2=_LBFGS_WOLFE_C2,
            )
            if candidate is not None:
                accepted_direction = direction
                break

        if candidate is None:
            convergence_reason = "line_search_failed"
            break

        s_vector = (candidate.unwrapped - current_unwrapped).reshape(-1)
        y_vector = (current_forces - candidate.forces).reshape(-1)
        if _valid_lbfgs_pair(s_vector, y_vector):
            s_window.append(s_vector)
            y_window.append(y_vector)
            del s_window[:-history_size]
            del y_window[:-history_size]
            if recorded_s is not None and recorded_y is not None:
                recorded_s.append(s_vector.copy())
                recorded_y.append(y_vector.copy())

        current_unwrapped = candidate.unwrapped
        current_eval_positions = candidate.eval_positions
        energy_mx = candidate.energy_mx
        forces_mx = candidate.forces_mx
        current_energy = candidate.energy
        current_forces = candidate.forces

        steps_taken = step
        max_force_mx = mx.max(mx.abs(forces_mx))
        energy_history.append(energy_mx)
        max_force_history.append(max_force_mx)
        if (
            positions_history is not None
            and forces_history is not None
            and search_directions is not None
        ):
            positions_history.append(current_eval_positions)
            forces_history.append(forces_mx)
            search_directions.append(as_mx_array(accepted_direction, dtype=dtype))
        converged = _is_finite_state(current_eval_positions, energy_mx, forces_mx) and bool(
            float(np.asarray(max_force_mx)) <= force_tolerance
        )

    if converged:
        convergence_reason = "force_tolerance"

    return MinimizationResult(
        positions=current_eval_positions,
        energy=energy_mx,
        energy_history=mx.stack(energy_history),
        max_force_history=mx.stack(max_force_history),
        steps=steps_taken,
        converged=converged,
        method=method,
        convergence_reason=convergence_reason,
        positions_history=None if positions_history is None else mx.stack(positions_history),
        forces_history=None if forces_history is None else mx.stack(forces_history),
        search_directions=(
            None
            if search_directions is None
            else _stack_search_directions(search_directions, n_atoms, dtype)
        ),
        lbfgs_displacements=None if recorded_s is None else tuple(recorded_s),
        lbfgs_gradient_diffs=None if recorded_y is None else tuple(recorded_y),
    )


def _minimize_conjugate_gradient(
    initial_positions: mx.array,
    energy_forces: _EnergyForces,
    *,
    cell: Cell | None,
    max_steps: int,
    force_tolerance: float,
    backtracking: float,
    min_step_size: float,
    method: str,
    record_trajectory: bool,
) -> MinimizationResult:
    if not np.isfinite(np.asarray(initial_positions, dtype=np.float64)).all():
        return _non_finite_initial_result(
            initial_positions,
            method=method,
            record_trajectory=record_trajectory,
            include_lbfgs_pairs=False,
        )
    dtype = initial_positions.dtype
    n_atoms = initial_positions.shape[0]
    restart_period = max(1, 3 * n_atoms)

    trial_energy_forces = _reject_marked_trials(energy_forces)

    def evaluate_trial(unwrapped: np.ndarray) -> tuple[mx.array, mx.array, mx.array]:
        eval_pos = _eval_positions(unwrapped, cell, dtype=dtype)
        energy_val, forces_val = trial_energy_forces(eval_pos)
        return eval_pos, energy_val, forces_val

    current_unwrapped = np.asarray(initial_positions, dtype=np.float64)
    current_eval_positions = _eval_positions(current_unwrapped, cell, dtype=dtype)
    energy_mx, forces_mx = energy_forces(current_eval_positions)
    if not _is_finite_state(current_eval_positions, energy_mx, forces_mx):
        return _non_finite_initial_result(
            current_eval_positions,
            method=method,
            record_trajectory=record_trajectory,
            include_lbfgs_pairs=False,
            energy=energy_mx,
            forces=forces_mx,
        )
    current_energy = float(np.asarray(energy_mx))
    current_forces = np.asarray(forces_mx, dtype=np.float64)
    max_force_mx = mx.max(mx.abs(forces_mx))

    energy_history = [energy_mx]
    max_force_history = [max_force_mx]
    positions_history = [current_eval_positions] if record_trajectory else None
    forces_history = [forces_mx] if record_trajectory else None
    search_directions: list[mx.array] | None = [] if record_trajectory else None

    min_height = _min_cell_height(cell)
    initial_cap = (
        _DEFAULT_INITIAL_STEP_CAP
        if min_height is None
        else min(_DEFAULT_INITIAL_STEP_CAP, 0.25 * min_height)
    )
    step_cap = (
        _DEFAULT_UNBOUNDED_STEP_CAP if min_height is None else 0.25 * min_height
    )

    direction = current_forces.copy()
    prev_scale: float | None = None
    converged = _is_finite_state(current_eval_positions, energy_mx, forces_mx) and bool(
        float(np.asarray(max_force_mx)) <= force_tolerance
    )
    steps_taken = 0
    convergence_reason = "force_tolerance" if converged else "max_steps"

    for step in range(1, max_steps + 1):
        if converged:
            break
        gradient = -current_forces
        if (
            not np.isfinite(direction).all()
            or float(np.sum(gradient * direction)) >= 0.0
        ):
            direction = current_forces.copy()
        using_cg = not np.array_equal(direction, current_forces)
        used_prev_scale = prev_scale is not None and prev_scale > 0.0

        candidate: _LineSearchCandidate | None = None
        accepted_direction = direction
        for attempt in range(2):
            if attempt == 1:
                if not (using_cg or used_prev_scale):
                    break
                direction = current_forces.copy()
                using_cg = False
                prev_scale = None
                used_prev_scale = False
            max_atom = _max_atom_norm(direction)
            if max_atom <= 0.0 or not np.isfinite(max_atom):
                continue
            alpha_max = step_cap / max_atom
            if prev_scale is not None and prev_scale > 0.0:
                alpha_init = min(prev_scale, alpha_max)
            else:
                alpha_init = min(1.0, initial_cap / max_atom)
            candidate = _line_search_strong_wolfe(
                current_unwrapped,
                current_energy,
                current_forces,
                direction,
                eval_fn=evaluate_trial,
                dtype=dtype,
                alpha_init=alpha_init,
                alpha_max=max(alpha_init, alpha_max),
                min_step_size=min_step_size,
                backtracking=backtracking,
                c1=_ARMIJO_C1,
                c2=_CG_WOLFE_C2,
            )
            if candidate is not None:
                accepted_direction = direction
                break

        if candidate is None:
            convergence_reason = "line_search_failed"
            break

        s_vector = (candidate.unwrapped - current_unwrapped).reshape(-1)
        y_vector = (current_forces - candidate.forces).reshape(-1)
        if _valid_lbfgs_pair(s_vector, y_vector):
            yy = float(np.dot(y_vector, y_vector))
            prev_scale = float(np.dot(s_vector, y_vector)) / max(yy, 1e-20)
        else:
            prev_scale = None

        g_prev_sq = float(np.dot(gradient.reshape(-1), gradient.reshape(-1)))
        next_gradient = -candidate.forces
        if step % restart_period == 0 or g_prev_sq <= 1e-30:
            next_direction = candidate.forces.copy()
            prev_scale = None
        else:
            beta_pr = float(np.dot(next_gradient.reshape(-1), y_vector)) / g_prev_sq
            beta = max(0.0, beta_pr) if np.isfinite(beta_pr) else 0.0
            if beta == 0.0:
                next_direction = candidate.forces.copy()
                prev_scale = None
            else:
                next_direction = candidate.forces + beta * accepted_direction
                if (
                    not np.isfinite(next_direction).all()
                    or float(np.sum(next_gradient * next_direction)) >= 0.0
                ):
                    next_direction = candidate.forces.copy()
                    prev_scale = None

        current_unwrapped = candidate.unwrapped
        current_eval_positions = candidate.eval_positions
        energy_mx = candidate.energy_mx
        forces_mx = candidate.forces_mx
        current_energy = candidate.energy
        current_forces = candidate.forces
        direction = next_direction

        steps_taken = step
        max_force_mx = mx.max(mx.abs(forces_mx))
        energy_history.append(energy_mx)
        max_force_history.append(max_force_mx)
        if (
            positions_history is not None
            and forces_history is not None
            and search_directions is not None
        ):
            positions_history.append(current_eval_positions)
            forces_history.append(forces_mx)
            search_directions.append(as_mx_array(accepted_direction, dtype=dtype))
        converged = _is_finite_state(current_eval_positions, energy_mx, forces_mx) and bool(
            float(np.asarray(max_force_mx)) <= force_tolerance
        )

    if converged:
        convergence_reason = "force_tolerance"

    return MinimizationResult(
        positions=current_eval_positions,
        energy=energy_mx,
        energy_history=mx.stack(energy_history),
        max_force_history=mx.stack(max_force_history),
        steps=steps_taken,
        converged=converged,
        method=method,
        convergence_reason=convergence_reason,
        positions_history=None if positions_history is None else mx.stack(positions_history),
        forces_history=None if forces_history is None else mx.stack(forces_history),
        search_directions=(
            None
            if search_directions is None
            else _stack_search_directions(search_directions, n_atoms, dtype)
        ),
    )


def _minimize_with_scipy(
    initial_positions: mx.array,
    energy_forces: _EnergyForces,
    *,
    cell: Cell | None,
    max_steps: int,
    force_tolerance: float,
    method: str,
) -> MinimizationResult:
    if not np.isfinite(np.asarray(initial_positions, dtype=np.float64)).all():
        return _non_finite_initial_result(
            initial_positions,
            method=method,
            record_trajectory=False,
            include_lbfgs_pairs=False,
        )
    shape = initial_positions.shape
    dtype = initial_positions.dtype

    energy_history: list[mx.array] = []
    max_force_history: list[mx.array] = []
    last_flat: np.ndarray | None = None
    last_result: (
        tuple[float, np.ndarray, mx.array, mx.array, mx.array, mx.array] | None
    ) = None
    # Position and evaluation of an accepted iterate. No later iterate is higher in energy.
    accepted: (
        tuple[np.ndarray, tuple[float, np.ndarray, mx.array, mx.array, mx.array, mx.array]] | None
    ) = None

    def evaluate(flat_positions: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal last_flat, last_result
        flat_f64 = np.asarray(flat_positions, dtype=np.float64)
        if last_flat is not None and last_result is not None and np.array_equal(
            flat_f64,
            last_flat,
        ):
            return last_result[0], last_result[1].copy()
        trial_positions = _eval_positions(flat_f64.reshape(shape), cell, dtype=dtype)
        try:
            energy, forces = energy_forces(trial_positions)
        except ValueError as error:
            if accepted is None or not _only_rejects_geometry(error):
                raise
            # SciPy interpolates between trial energies and needs finite ones. An uphill mirror
            # image of the accepted slope fails its decrease test and shortens the step.
            origin, (origin_energy, origin_gradient, *_) = accepted
            rise = abs(float(np.dot(origin_gradient, flat_f64 - origin)))
            # A smaller rise can vanish when it is added to the total energy of a molecule.
            rise = max(rise, 1e-10 * max(1.0, abs(origin_energy)))
            return origin_energy + rise, -origin_gradient
        max_force = mx.max(mx.abs(forces))
        energy_history.append(energy)
        max_force_history.append(max_force)
        energy_value = float(np.asarray(energy))
        gradient = -np.asarray(forces, dtype=np.float64).reshape(-1)
        last_flat = flat_f64.copy()
        last_result = (energy_value, gradient, trial_positions, energy, forces, max_force)
        return energy_value, gradient.copy()

    initial_flat = np.asarray(initial_positions, dtype=np.float64).reshape(-1)
    _, initial_gradient = evaluate(initial_flat)
    if last_result is None or not _is_finite_state(
        last_result[2],
        last_result[3],
        last_result[4],
    ):
        return _non_finite_initial_result(
            initial_positions if last_result is None else last_result[2],
            method=method,
            record_trajectory=False,
            include_lbfgs_pairs=False,
            energy=None if last_result is None else last_result[3],
            forces=None if last_result is None else last_result[4],
        )
    if max_steps == 0 or float(np.max(np.abs(initial_gradient))) <= force_tolerance:
        final_positions = last_result[2]
        converged0 = _is_finite_state(
            final_positions,
            last_result[3],
            last_result[4],
        ) and bool(float(np.asarray(max_force_history[-1])) <= force_tolerance)
        return MinimizationResult(
            positions=final_positions,
            energy=energy_history[-1],
            energy_history=mx.stack(energy_history),
            max_force_history=mx.stack(max_force_history),
            steps=0,
            converged=converged0,
            method=method,
            convergence_reason="force_tolerance" if converged0 else "max_steps",
        )

    accepted = (initial_flat.copy(), last_result)

    def record_accepted(flat_positions: np.ndarray) -> None:
        nonlocal accepted
        # SciPy can accept an earlier trial than the last one. The older iterate then stays valid.
        if last_result is not None and np.array_equal(flat_positions, last_flat):
            accepted = (last_flat, last_result)

    scipy_method = "L-BFGS-B" if method == "l-bfgs" else "CG"
    result = scipy_minimize(
        fun=evaluate,
        x0=initial_flat,
        jac=True,
        method=scipy_method,
        callback=record_accepted,
        options={"maxiter": max_steps, "gtol": force_tolerance},
    )

    result_flat = np.asarray(result.x, dtype=np.float64)
    ended_on_refused = False
    if last_flat is not None and last_result is not None and np.array_equal(
        result_flat,
        last_flat,
    ):
        final_positions = last_result[2]
        final_energy = last_result[3]
        final_forces = last_result[4]
        final_max_force = last_result[5]
    else:
        final_positions = as_mx_array(result_flat.reshape(shape), dtype=dtype)
        if cell is not None and np.isfinite(result_flat).all():
            final_positions = cell.wrap(final_positions)
        if np.isfinite(result_flat).all():
            try:
                final_energy, final_forces = energy_forces(final_positions)
            except ValueError as error:
                if not _only_rejects_geometry(error):
                    raise
                ended_on_refused = True
                _, _, final_positions, final_energy, final_forces, _ = accepted[1]
            final_max_force = mx.max(mx.abs(final_forces))
        else:
            final_energy = mx.array(float("nan"), dtype=dtype)
            final_forces = mx.full(shape, float("nan"), dtype=dtype)
            final_max_force = mx.array(float("nan"), dtype=dtype)
        energy_history.append(final_energy)
        max_force_history.append(final_max_force)
    final_finite = _is_finite_state(final_positions, final_energy, final_forces)
    converged = (
        final_finite
        and not ended_on_refused
        and bool(float(np.asarray(final_max_force)) <= force_tolerance)
    )
    if not final_finite:
        convergence_reason = "non_finite"
    elif ended_on_refused:
        convergence_reason = "line_search_failed"
    elif converged:
        convergence_reason = "force_tolerance"
    elif result.success:
        convergence_reason = "optimizer_success"
    elif result.nit >= max_steps:
        convergence_reason = "max_steps"
    else:
        convergence_reason = str(result.message)

    return MinimizationResult(
        positions=final_positions,
        energy=final_energy,
        energy_history=mx.stack(energy_history),
        max_force_history=mx.stack(max_force_history),
        steps=int(result.nit),
        converged=converged,
        method=method,
        convergence_reason=convergence_reason,
    )


__all__ = ["MinimizationResult", "minimize_energy"]
