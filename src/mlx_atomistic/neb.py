"""Nudged Elastic Band (NEB) and Climbing-Image NEB (CI-NEB) path optimization."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.core import _TRICLINIC_IMAGE_OFFSETS_NP, Cell, as_mx_array
from mlx_atomistic.force_evaluation import ForceTerm, _as_force_terms, _energy_forces_from_terms
from mlx_atomistic.lj import _lj_workspace_bytes
from mlx_atomistic.neighbors import NeighborListManager, _bounded_metal_md_cache

_FIRE_N_MIN = 5
_FIRE_F_INC = 1.1
_FIRE_F_DEC = 0.5
_FIRE_ALPHA_START = 0.1
_FIRE_F_ALPHA = 0.99
_TANGENT_NORM_EPS = 1e-15
_BARRIER_NOISE_ULPS = 4.0
_MAX_FLOAT32 = float(np.finfo(np.float32).max)
_IDPP_DIST_FLOOR = 1e-4
_IDPP_OVERLAP_EPS = _IDPP_DIST_FLOOR
_IDPP_NUDGE_SCALE = 1e-3
_IDPP_SPRING_CONSTANT = 0.5
_IDPP_FORCE_TOL = 1e-2
_REAL_MX_DTYPES = (
    mx.float16,
    mx.bfloat16,
    mx.float32,
    mx.float64,
    mx.int8,
    mx.int16,
    mx.int32,
    mx.int64,
    mx.uint8,
    mx.uint16,
    mx.uint32,
    mx.uint64,
)


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite positive real number")
    scalar = float(value)
    if not np.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real number")
    return scalar


def _validate_nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer")
    integer = int(value)
    if integer < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return integer


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean")
    return bool(value)


def _as_readonly_f64(values: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    arr = np.array(values, dtype=np.float64, copy=True)
    arr.setflags(write=False)
    return arr


def _as_float_mx_array(values: mx.array | np.ndarray, name: str) -> mx.array:
    if isinstance(values, mx.array):
        if values.dtype not in _REAL_MX_DTYPES:
            raise ValueError(f"{name} must have a real numeric dtype")
        dtype = values.dtype if values.dtype in (mx.float32, mx.float64) else mx.float32
        return as_mx_array(values, dtype=dtype)
    np_arr = np.asarray(values)
    if not (np.issubdtype(np_arr.dtype, np.floating) or np.issubdtype(np_arr.dtype, np.integer)):
        raise ValueError(f"{name} must have a real numeric dtype")
    return as_mx_array(values)


BarrierStatus = Literal[
    "resolved", "not_converged", "below_endpoints", "not_climbed", "not_assessed"
]


@dataclass(frozen=True)
class NEBConfig:
    """Configuration for Nudged Elastic Band and Climbing-Image NEB optimization.

    Args:
        spring_constant: Parallel elastic spring constant connecting adjacent
            images along the band.
        climb: Whether to enable the climbing image on the highest-energy
            interior image once ``climb_after_steps`` steps have completed. On a
            downhill path the image would climb past the higher endpoint. It is
            then put back between its neighbors to try once more. If it passes
            the endpoint again, it stops climbing while it is below that
            endpoint.
        climb_after_steps: Minimum number of optimization steps before
            activating the climbing image. When ``climb=True``, convergence is
            not declared before this step.
        force_tolerance: Convergence threshold on the maximum atomic Euclidean
            NEB force norm across all interior images.
        max_steps: Maximum number of global FIRE optimization steps.
        dt_init: Initial FIRE pseudo-time step.
        dt_max: Maximum FIRE pseudo-time step. Must be at least ``dt_init``.
        max_move: Maximum Euclidean displacement allowed for any single atom
            per FIRE step.
        record_history: Whether to store per-step images, energies, projected
            forces, and unit tangents on ``NEBResult``.
    """

    spring_constant: float = 5.0
    climb: bool = True
    climb_after_steps: int = 5
    force_tolerance: float = 0.05
    max_steps: int = 200
    dt_init: float = 0.1
    dt_max: float = 0.5
    max_move: float = 0.2
    record_history: bool = False

    def __post_init__(self) -> None:
        spring_constant = _validate_positive_float(self.spring_constant, "spring_constant")
        climb = _validate_bool(self.climb, "climb")
        climb_after_steps = _validate_nonnegative_int(self.climb_after_steps, "climb_after_steps")
        force_tolerance = _validate_positive_float(self.force_tolerance, "force_tolerance")
        max_steps = _validate_nonnegative_int(self.max_steps, "max_steps")
        dt_init = _validate_positive_float(self.dt_init, "dt_init")
        dt_max = _validate_positive_float(self.dt_max, "dt_max")
        if dt_init > dt_max:
            raise ValueError("dt_init must be less than or equal to dt_max")
        max_move = _validate_positive_float(self.max_move, "max_move")
        record_history = _validate_bool(self.record_history, "record_history")
        for key, val in (
            ("spring_constant", spring_constant),
            ("climb", climb),
            ("climb_after_steps", climb_after_steps),
            ("force_tolerance", force_tolerance),
            ("max_steps", max_steps),
            ("dt_init", dt_init),
            ("dt_max", dt_max),
            ("max_move", max_move),
            ("record_history", record_history),
        ):
            object.__setattr__(self, key, val)


@dataclass(frozen=True)
class NEBResult:
    """Result of a Nudged Elastic Band optimization.

    ``converged`` is a numerical statement about forces. Check
    ``has_resolved_barrier`` before using the barriers as physical results. The
    solver takes both endpoints as given and does not test whether they are
    minima. It also does not count negative curvatures at the saddle, so a band
    held on a ridge by symmetry can look like a first-order saddle.

    Args:
        images: Final band coordinates of shape ``(n_images, n_atoms, 3)``.
            Wrapped into the primary periodic cell when ``cell`` is provided.
        energies: Read-only float64 array of potential energies with shape
            ``(n_images,)``.
        max_neb_force: Final maximum atomic Euclidean NEB force norm across
            all interior images ``1 .. n_images - 2``.
        saddle_index: Index in ``1 .. n_images - 2`` of the highest-energy
            interior image.
        saddle_energy: Potential energy of the image at ``saddle_index``.
        forward_barrier: Activation barrier from reactant to saddle,
            ``saddle_energy - energies[0]``.
        reverse_barrier: Activation barrier from product to saddle,
            ``saddle_energy - energies[-1]``.
        steps: Number of FIRE optimization steps performed.
        converged: Whether all images, energies, and forces were finite,
            ``max_neb_force <= force_tolerance``, and ``climb_after_steps`` was
            reached when ``config.climb`` is ``True``.
        convergence_reason: Human-readable termination status
            (``"force_tolerance"``, ``"max_steps"``, or ``"non_finite"``).
        images_history: Optional read-only float64 array of shape
            ``(n_records, n_images, n_atoms, 3)`` recorded when
            ``record_history=True``.
        energies_history: Optional read-only float64 array of shape
            ``(n_records, n_images)`` recorded when ``record_history=True``.
        true_forces_perp_history: Optional read-only float64 array of shape
            ``(n_records, n_images - 2, n_atoms, 3)`` holding perpendicular
            true forces ``F_i^perp`` on interior images.
        spring_forces_par_history: Optional read-only float64 array of shape
            ``(n_records, n_images - 2, n_atoms, 3)`` holding parallel spring
            forces on interior images (zeros on an active climbing image).
        tangents_history: Optional read-only float64 array of shape
            ``(n_records, n_images - 2, n_atoms, 3)`` holding Henkelman and
            Jonsson upwind unit tangents on interior images.
        barrier_status: What the barriers mean. ``"resolved"`` is a converged
            climbing image above both endpoints. ``"not_converged"`` covers
            every unconverged exit. ``"below_endpoints"`` is a converged band
            with no interior image above both endpoints, such as a downhill path.
            A rise within energy rounding, or within ``max_neb_force`` times the
            distance to the higher endpoint, does not count. A barrier narrower
            than the image spacing is not excluded. ``"not_climbed"`` is a converged band above
            both endpoints without a climbing image, which generally
            underestimates the saddle energy. ``"not_assessed"`` is the default
            of a result that ``run_neb`` did not create.
    """

    images: mx.array
    energies: np.ndarray
    max_neb_force: float
    saddle_index: int
    saddle_energy: float
    forward_barrier: float
    reverse_barrier: float
    steps: int
    converged: bool
    convergence_reason: str
    images_history: np.ndarray | None = None
    energies_history: np.ndarray | None = None
    true_forces_perp_history: np.ndarray | None = None
    spring_forces_par_history: np.ndarray | None = None
    tangents_history: np.ndarray | None = None
    barrier_status: BarrierStatus = "not_assessed"

    @property
    def has_resolved_barrier(self) -> bool:
        """Whether a converged climbing image lies above both endpoints."""

        return self.barrier_status == "resolved"

    def __post_init__(self) -> None:
        for field_name in (
            "energies",
            "images_history",
            "energies_history",
            "true_forces_perp_history",
            "spring_forces_par_history",
            "tangents_history",
        ):
            value = getattr(self, field_name)
            if value is not None and (
                not isinstance(value, np.ndarray)
                or value.dtype != np.float64
                or value.flags.writeable
            ):
                object.__setattr__(self, field_name, _as_readonly_f64(value))


@contextmanager
def _strict_neighbor_checks(neighbor_manager: NeighborListManager | None) -> Iterator[None]:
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
        neighbor_manager.updates_since_check = max(prev_interval - 1, 0)


def _validated_endpoint(coords: mx.array | np.ndarray, name: str) -> mx.array:
    arr = _as_float_mx_array(coords, name)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n_atoms, 3)")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one atom")
    if not np.isfinite(np.asarray(arr, dtype=np.float64)).all():
        raise ValueError(f"{name} must contain finite coordinates")
    return arr


def _validated_initial_images(images: mx.array | np.ndarray) -> mx.array:
    arr = _as_float_mx_array(images, "initial_images")
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("initial_images must have shape (n_images, n_atoms, 3)")
    if arr.shape[0] < 3:
        raise ValueError("initial_images must contain at least 3 images")
    if arr.shape[1] == 0:
        raise ValueError("initial_images must contain at least one atom")
    if not np.isfinite(np.asarray(arr, dtype=np.float64)).all():
        raise ValueError("initial_images must contain finite coordinates")
    return arr


def _kabsch_align(mobile: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Align ``mobile`` onto ``reference`` via a proper SO(3) rotation."""

    ref_mean = np.mean(reference, axis=0, keepdims=True)
    mob_mean = np.mean(mobile, axis=0, keepdims=True)
    ref_centered = reference - ref_mean
    mob_centered = mobile - mob_mean
    u_mat, _, vt_mat = np.linalg.svd(mob_centered.T @ ref_centered)
    det_sign = -1.0 if float(np.linalg.det(u_mat @ vt_mat)) < 0.0 else 1.0
    rotation = u_mat @ np.diag([1.0, 1.0, det_sign]) @ vt_mat
    return mob_centered @ rotation + ref_mean


def _minimum_image_np(
    displacement: np.ndarray,
    cell: Cell | None,
    *,
    fp64: bool = False,
) -> np.ndarray:
    if cell is None:
        return displacement
    if not fp64:
        mic_mx = np.asarray(cell.minimum_image(as_mx_array(displacement)), dtype=np.float64)
        matrix = np.asarray(cell.matrix, dtype=np.float64)
        image_shifts = np.round((displacement - mic_mx) @ np.linalg.inv(matrix))
        return displacement - image_shifts @ matrix

    disp = np.asarray(displacement, dtype=np.float64)
    if disp.size == 0:
        return disp
    matrix = np.asarray(cell.matrix, dtype=np.float64)
    if cell.is_orthorhombic:
        lengths = (
            np.asarray(cell._lengths, dtype=np.float64)
            if cell._lengths is not None
            else np.diag(matrix)
        )
        return disp - np.round(disp / lengths) @ matrix
    inv_matrix = np.linalg.inv(matrix)
    base_offset = np.round(disp @ inv_matrix)
    reduced = disp - base_offset @ matrix
    offsets = np.asarray(_TRICLINIC_IMAGE_OFFSETS_NP, dtype=np.float64)
    shifts = offsets @ matrix
    best_sq = np.sum(reduced * reduced, axis=-1)
    chosen_offset = np.zeros_like(reduced)
    for offset_vec, shift_vec in zip(offsets[1:], shifts[1:], strict=True):
        cand = reduced + shift_vec
        cand_sq = np.sum(cand * cand, axis=-1)
        better = cand_sq < best_sq
        if np.any(better):
            best_sq = np.where(better, cand_sq, best_sq)
            chosen_offset = np.where(better[..., None], offset_vec, chosen_offset)
    return disp + (chosen_offset - base_offset) @ matrix


def _make_host_wrapper_f64(cell: Cell) -> Callable[[np.ndarray], np.ndarray]:
    """Build a float64 host lattice wrapper from ``cell`` once per NEB call."""

    matrix = np.asarray(cell.matrix, dtype=np.float64)
    if cell.is_orthorhombic:
        lengths = (
            np.asarray(cell._lengths, dtype=np.float64)
            if cell._lengths is not None
            else np.diag(matrix)
        )
        return lambda coords: coords - np.floor(coords / lengths) @ matrix
    inv_matrix = np.linalg.inv(matrix)
    return lambda coords: coords - np.floor(coords @ inv_matrix) @ matrix


def _unwrap_band(initial_images: mx.array, cell: Cell | None) -> np.ndarray:
    raw = np.asarray(initial_images, dtype=np.float64)
    if cell is None:
        return raw.copy()
    fp64 = initial_images.dtype == mx.float64
    unwrapped = np.empty_like(raw)
    unwrapped[0] = raw[0]
    for idx in range(1, raw.shape[0]):
        unwrapped[idx] = unwrapped[idx - 1] + _minimum_image_np(
            raw[idx] - raw[idx - 1], cell, fp64=fp64
        )
    return unwrapped


def _evaluate_image(
    unwrapped: np.ndarray,
    terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    neighbor_manager: NeighborListManager | None,
    dtype: mx.Dtype,
    host_wrap: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[mx.array, np.floating, np.ndarray]:
    """Return wrapped positions, the energy in its own precision, and float64 forces."""

    if dtype == mx.float64 and cell is not None and host_wrap is None:
        host_wrap = _make_host_wrapper_f64(cell)
    if host_wrap is not None:
        eval_pos = as_mx_array(host_wrap(unwrapped), dtype=dtype)
    else:
        eval_pos = as_mx_array(unwrapped, dtype=dtype)
        if cell is not None:
            eval_pos = cell.wrap(eval_pos)
    neighbor_list = neighbor_manager.update(eval_pos) if neighbor_manager is not None else None
    pairs = None if neighbor_list is None else neighbor_list.interactions
    energy_mx, forces_mx = _energy_forces_from_terms(
        eval_pos, terms, cell=cell, pairs=pairs, position_dtype=dtype
    )
    mx.eval(energy_mx, forces_mx)
    return eval_pos, np.asarray(energy_mx).reshape(())[()], np.asarray(forces_mx, dtype=np.float64)


def _upwind_tangent(
    tau_minus: np.ndarray,
    tau_plus: np.ndarray,
    e_prev: float,
    e_curr: float,
    e_next: float,
) -> np.ndarray:
    """Compute the Henkelman and Jonsson (2000) improved upwind unit tangent."""

    if e_next > e_curr > e_prev:
        tau = tau_plus
    elif e_next < e_curr < e_prev:
        tau = tau_minus
    else:
        dv_plus = abs(e_next - e_curr)
        dv_minus = abs(e_prev - e_curr)
        dv_max = max(dv_plus, dv_minus)
        dv_min = min(dv_plus, dv_minus)
        tau = (
            tau_plus * dv_max + tau_minus * dv_min
            if e_next > e_prev
            else tau_plus * dv_min + tau_minus * dv_max
        )

    norm = float(np.linalg.norm(tau))
    if norm > _TANGENT_NORM_EPS:
        return tau / norm
    for fallback in (tau_plus + tau_minus, tau_plus, tau_minus):
        fb_norm = float(np.linalg.norm(fallback))
        if fb_norm > _TANGENT_NORM_EPS:
            return fallback / fb_norm
    return np.zeros_like(tau_plus)


def _compute_neb_forces(
    unwrapped: np.ndarray,
    energies: np.ndarray,
    true_forces: np.ndarray,
    *,
    spring_constant: float,
    climbing_active: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Assemble NEB or CI-NEB forces, components, and unit tangents."""

    n_interior = unwrapped.shape[0] - 2
    saddle_index = 1 + int(np.argmax(energies[1:-1]))
    neb_forces = np.empty_like(true_forces)
    true_forces_perp = np.empty_like(true_forces)
    spring_forces_par = np.zeros_like(true_forces)
    tangents = np.empty_like(true_forces)

    for idx in range(n_interior):
        img = idx + 1
        tau_minus = unwrapped[img] - unwrapped[img - 1]
        tau_plus = unwrapped[img + 1] - unwrapped[img]
        tangent = _upwind_tangent(
            tau_minus,
            tau_plus,
            float(energies[img - 1]),
            float(energies[img]),
            float(energies[img + 1]),
        )
        tangents[idx] = tangent

        f_true = true_forces[idx]
        f_par_scalar = float(np.vdot(f_true, tangent))
        if not np.isfinite(f_par_scalar):
            nan_arr = np.full_like(f_true, np.nan)
            true_forces_perp[idx] = nan_arr
            neb_forces[idx] = nan_arr
            continue
        f_perp = f_true - f_par_scalar * tangent
        true_forces_perp[idx] = f_perp

        if climbing_active and img == saddle_index:
            neb_forces[idx] = f_true - 2.0 * f_par_scalar * tangent
        else:
            d_plus = float(np.linalg.norm(tau_plus))
            d_minus = float(np.linalg.norm(tau_minus))
            f_spring = spring_constant * (d_plus - d_minus) * tangent
            spring_forces_par[idx] = f_spring
            neb_forces[idx] = f_perp + f_spring

    return neb_forces, true_forces_perp, spring_forces_par, tangents, saddle_index


def _max_atomic_force_norm(forces: np.ndarray) -> float:
    if not np.isfinite(forces).all():
        return float("nan")
    scale = float(np.max(np.abs(forces)))
    if scale == 0.0:
        return 0.0
    return float(np.max(np.linalg.norm(forces / scale, axis=-1))) * scale


class _GlobalFireState:
    """Global FIRE optimizer state across all interior NEB images."""

    def __init__(self, shape: tuple[int, ...], *, dt_init: float, dt_max: float) -> None:
        self.velocity = np.zeros(shape, dtype=np.float64)
        self.dt = float(dt_init)
        self.dt_max = float(dt_max)
        self.dt_min = min(1e-6, 1e-3 * float(dt_init))
        self.alpha = _FIRE_ALPHA_START
        self.n_pos = 0
        self.has_velocity = False

    def reset_velocity(self) -> None:
        self.velocity.fill(0.0)
        self.alpha = _FIRE_ALPHA_START
        self.n_pos = 0
        self.has_velocity = False

    def step(self, forces: np.ndarray, *, max_move: float) -> np.ndarray:
        f_max = float(np.max(np.abs(forces)))
        if self.has_velocity:
            v_max = float(np.max(np.abs(self.velocity)))
            power_pos = False
            if f_max > 0.0 and v_max > 0.0:
                f_unit_scaled = forces / f_max
                v_unit_scaled = self.velocity / v_max
                power_pos = float(np.vdot(f_unit_scaled, v_unit_scaled)) > 0.0
            if power_pos:
                f_norm_s = float(np.linalg.norm(f_unit_scaled))
                v_norm_s = float(np.linalg.norm(v_unit_scaled))
                if f_norm_s > 0.0:
                    self.velocity = (
                        (1.0 - self.alpha) * self.velocity
                        + self.alpha * (v_norm_s / f_norm_s) * v_max * f_unit_scaled
                    )
                if self.n_pos > _FIRE_N_MIN:
                    self.dt = min(self.dt * _FIRE_F_INC, self.dt_max)
                    self.alpha *= _FIRE_F_ALPHA
                self.n_pos += 1
            else:
                self.velocity.fill(0.0)
                self.dt = max(self.dt * _FIRE_F_DEC, self.dt_min)
                self.alpha = _FIRE_ALPHA_START
                self.n_pos = 0
        else:
            self.has_velocity = True

        big = max(float(np.max(np.abs(self.velocity))), f_max)
        if big == 0.0:
            return np.zeros_like(forces)
        v_next_s = (self.velocity / big) + self.dt * (forces / big)
        disp_s = self.dt * v_next_s
        max_atom_s = float(np.max(np.linalg.norm(disp_s, axis=-1)))
        if max_atom_s > 0.0 and max_atom_s > max_move / big:
            displacement = disp_s * (max_move / max_atom_s)
            self.velocity = displacement / self.dt
            return displacement
        self.velocity = v_next_s * big
        return disp_s * big


def _pair_displacements_and_distances(
    positions: np.ndarray,
    cell: Cell | None,
    *,
    fp64: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    diff = positions[:, None, :] - positions[None, :, :]
    if cell is not None:
        diff = _minimum_image_np(diff, cell, fp64=fp64)
    return diff, np.linalg.norm(diff, axis=-1)


def _idpp_energy_forces(
    positions: np.ndarray,
    target_distances: np.ndarray,
    cell: Cell | None,
    *,
    fp64: bool = False,
) -> tuple[float, np.ndarray]:
    diff, dist = _pair_displacements_and_distances(positions, cell, fp64=fp64)
    off_diag = ~np.eye(positions.shape[0], dtype=bool)
    r_safe = np.where(off_diag, np.maximum(dist, _IDPP_DIST_FLOOR), 1.0)
    delta = np.where(off_diag, dist - target_distances, 0.0)
    energy = 0.5 * float(np.sum((delta**2) / (r_safe**4)))
    coeff = np.where(off_diag, -2.0 * delta * (1.0 - 2.0 * delta / r_safe) / (r_safe**5), 0.0)
    return energy, np.sum(coeff[:, :, None] * diff, axis=1)


def _break_exact_idpp_overlaps(
    images: np.ndarray,
    cell: Cell | None,
    *,
    fp64: bool = False,
) -> None:
    """Apply a tiny deterministic perpendicular nudge if atoms coincide closely."""

    n_images, n_atoms, _ = images.shape
    for img in range(1, n_images - 1):
        _, dist = _pair_displacements_and_distances(images[img], cell, fp64=fp64)
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                if dist[i, j] >= _IDPP_OVERLAP_EPS:
                    continue
                step_j = _minimum_image_np(
                    images[img + 1, j] - images[img, j], cell, fp64=fp64
                ) + _minimum_image_np(images[img, j] - images[img - 1, j], cell, fp64=fp64)
                step_i = _minimum_image_np(
                    images[img + 1, i] - images[img, i], cell, fp64=fp64
                ) + _minimum_image_np(images[img, i] - images[img - 1, i], cell, fp64=fp64)
                tangent = step_j - step_i
                t_norm = float(np.linalg.norm(tangent))
                if t_norm > _TANGENT_NORM_EPS:
                    t_hat = tangent / t_norm
                    basis = (
                        np.array([1.0, 0.0, 0.0])
                        if abs(float(t_hat[0])) < 0.9
                        else np.array([0.0, 1.0, 0.0])
                    )
                    nudge = np.cross(t_hat, basis)
                    nudge = nudge / float(np.linalg.norm(nudge))
                else:
                    nudge = np.array([1.0, 0.0, 0.0])
                half_nudge = 0.5 * _IDPP_NUDGE_SCALE * nudge
                images[img, j] = images[img, j] + half_nudge
                images[img, i] = images[img, i] - half_nudge


def _optimize_idpp_band(
    images: np.ndarray,
    *,
    cell: Cell | None,
    max_steps: int,
    fp64: bool = False,
) -> np.ndarray:
    n_images, n_atoms, _ = images.shape
    if n_atoms < 2 or max_steps == 0:
        return images
    _, d_start = _pair_displacements_and_distances(images[0], cell, fp64=fp64)
    _, d_end = _pair_displacements_and_distances(images[-1], cell, fp64=fp64)
    targets = [
        (1.0 - idx / (n_images - 1)) * d_start + (idx / (n_images - 1)) * d_end
        for idx in range(1, n_images - 1)
    ]

    band = images.copy()
    _break_exact_idpp_overlaps(band, cell, fp64=fp64)
    fire = _GlobalFireState(band[1:-1].shape, dt_init=0.05, dt_max=0.2)
    energies = np.zeros(n_images, dtype=np.float64)
    true_forces = np.empty((n_images - 2, n_atoms, 3), dtype=np.float64)

    for step in range(max_steps + 1):
        for idx in range(n_images - 2):
            energies[idx + 1], true_forces[idx] = _idpp_energy_forces(
                band[idx + 1], targets[idx], cell, fp64=fp64
            )
        neb_forces, _, _, _, _ = _compute_neb_forces(
            band,
            energies,
            true_forces,
            spring_constant=_IDPP_SPRING_CONSTANT,
            climbing_active=False,
        )
        if not np.isfinite(neb_forces).all():
            break
        if _max_atomic_force_norm(neb_forces) <= _IDPP_FORCE_TOL or step == max_steps:
            break
        band[1:-1] = band[1:-1] + fire.step(neb_forces, max_move=0.1)
    return band


def interpolate_neb_path(
    reactant: mx.array | np.ndarray,
    product: mx.array | np.ndarray,
    n_images: int,
    *,
    cell: Cell | None = None,
    method: Literal["linear", "idpp"] = "linear",
    align: bool = True,
    idpp_max_steps: int = 100,
) -> mx.array:
    """Interpolate an initial NEB reaction path between two endpoint geometries.

    When ``cell`` is provided, images follow the continuous unwrapped
    minimum-image displacement from ``reactant`` so adjacent images and bond
    vectors remain smooth across periodic faces. Use a reduced cell, because a
    tilt longer than the cell vector it follows can hide the nearest image.
    When ``cell`` is ``None`` and ``align=True`` with at least two atoms,
    ``product`` is rigidly aligned to ``reactant`` with a proper ``SO(3)``
    Kabsch rotation before interpolation.

    Args:
        reactant: Reactant coordinates with shape ``(n_atoms, 3)``.
        product: Product coordinates with shape ``(n_atoms, 3)``.
        n_images: Total number of images along the path, including both fixed
            endpoints. Must be at least ``3``.
        cell: Optional periodic simulation cell for minimum-image
            interpolation.
        method: Path interpolation method, ``"linear"`` or ``"idpp"``
            (Image-Dependent Pair Potential, Smidstrup et al. 2014).
        align: Whether to Kabsch-align ``product`` onto ``reactant`` when
            ``cell`` is ``None``. Ignored for periodic cells or single-atom
            systems.
        idpp_max_steps: Maximum number of NEB-FIRE iterations used when
            ``method="idpp"``.

    Returns:
        mx.array: Interpolated path coordinates with shape
            ``(n_images, n_atoms, 3)``.

    Raises:
        TypeError: If ``align`` is not a boolean.
        ValueError: If shapes, finiteness, ``n_images``, ``method``, or
            ``idpp_max_steps`` are invalid.
    """

    n_images_int = _validate_nonnegative_int(n_images, "n_images")
    if n_images_int < 3:
        raise ValueError("n_images must be at least 3")
    if method not in {"linear", "idpp"}:
        raise ValueError(f"unknown interpolation method {method!r}, expected 'linear' or 'idpp'")
    align_flag = _validate_bool(align, "align")
    idpp_steps = _validate_nonnegative_int(idpp_max_steps, "idpp_max_steps")

    reactant_mx = _validated_endpoint(reactant, "reactant")
    product_mx = _validated_endpoint(product, "product")
    if reactant_mx.shape != product_mx.shape:
        raise ValueError("reactant and product must have the same shape")

    dtype = reactant_mx.dtype
    fp64 = dtype == mx.float64
    reactant_np = np.asarray(reactant_mx, dtype=np.float64)
    product_np = np.asarray(product_mx, dtype=np.float64)
    fractions = np.linspace(0.0, 1.0, n_images_int, dtype=np.float64)[:, None, None]

    if cell is not None:
        displacement = _minimum_image_np(product_np - reactant_np, cell, fp64=fp64)
        band = reactant_np[None, :, :] + fractions * displacement[None, :, :]
    else:
        target_product = (
            _kabsch_align(product_np, reactant_np)
            if align_flag and reactant_np.shape[0] >= 2
            else product_np
        )
        band = (1.0 - fractions) * reactant_np[None, :, :] + fractions * target_product[None, :, :]

    if method == "idpp":
        band = _optimize_idpp_band(band, cell=cell, max_steps=idpp_steps, fp64=fp64)
    return as_mx_array(band, dtype=dtype)


@_bounded_metal_md_cache()
@_admission.workspace_scope()
def run_neb(
    initial_images: mx.array | np.ndarray,
    force_terms: ForceTerm | Sequence[ForceTerm],
    *,
    cell: Cell | None = None,
    neighbor_manager: NeighborListManager | None = None,
    config: NEBConfig | None = None,
) -> NEBResult:
    """Optimize a minimum-energy path with NEB or Climbing-Image NEB.

    Evaluates endpoint energies once, keeps interior images continuous
    (unwrapped) during optimization under periodic ``cell`` while wrapping
    each image before force evaluation, applies Henkelman and Jonsson (2000)
    upwind energy-weighted tangents and optional climbing-image force
    inversion, and advances all interior images jointly using global FIRE.
    Downhill paths can converge without a barrier. Use
    ``NEBResult.has_resolved_barrier`` to accept a barrier.

    Args:
        initial_images: Initial path coordinates of shape
            ``(n_images, n_atoms, 3)`` with ``n_images >= 3``. Endpoints
            ``initial_images[0]`` and ``initial_images[-1]`` remain fixed. With
            a ``cell``, adjacent images are joined by their minimum image, so
            keep every atom step shorter than half a cell height. Explicit
            ``mx.float64`` bands keep float64 coordinates on the CPU, subject
            to the float32 lattice vectors stored on ``cell``.
        force_terms: Single ``ForceTerm`` or non-empty sequence of force terms.
        cell: Optional periodic simulation cell. Returned ``images`` are
            wrapped into the primary cell when provided.
        neighbor_manager: Optional periodic neighbor-list manager. Strict
            per-evaluation rebuild checking is enforced during the run and
            restored in ``finally``.
        config: Optional ``NEBConfig``. Defaults to ``NEBConfig()``.

    Returns:
        NEBResult: Final wrapped images, read-only energies, saddle barrier
            summaries, convergence status, and optional optimization history.

    Raises:
        TypeError: If ``config`` is neither ``None`` nor an ``NEBConfig``.
        ValueError: If ``initial_images`` or ``force_terms`` are invalid, or
            if ``neighbor_manager`` is provided with ``cell=None``.
    """

    if config is None:
        cfg = NEBConfig()
    elif isinstance(config, NEBConfig):
        cfg = config
    else:
        raise TypeError("config must be an NEBConfig instance or None")
    if neighbor_manager is not None and cell is None:
        raise ValueError("cell must be provided when neighbor_manager is set")

    images_mx = _validated_initial_images(initial_images)
    terms = _as_force_terms(force_terms)
    dtype = images_mx.dtype
    n_images, n_atoms, _ = images_mx.shape
    n_interior = n_images - 2
    # Band, trial geometry, velocities, forces, tangents and FIRE work.
    xyz = 8 * n_atoms * 3
    state = xyz * (3 * n_images + 6 * n_interior)
    # History arrays coexist with the final contiguous, read-only copies.
    record_bytes = xyz * (n_images + 3 * n_interior) + 8 * n_images
    history_bytes = 2 * (cfg.max_steps + 1) * record_bytes if cfg.record_history else 0
    force_bytes = _lj_workspace_bytes(n_atoms, terms, neighbor_manager=neighbor_manager)
    _admission.admit(additional_bytes=state + history_bytes + force_bytes)
    _admission.cover_workspace(force_bytes)
    unwrapped = _unwrap_band(images_mx, cell)
    host_wrap = _make_host_wrapper_f64(cell) if (dtype == mx.float64 and cell is not None) else None

    history: dict[str, list[np.ndarray]] | None = (
        {"images": [], "energies": [], "f_perp": [], "f_spring": [], "tangents": []}
        if cfg.record_history
        else None
    )

    def record(
        eval_imgs: list[mx.array],
        energies_arr: np.ndarray,
        f_perp: np.ndarray,
        f_spring: np.ndarray,
        tangents: np.ndarray,
    ) -> None:
        if history is None:
            return
        history["images"].append(np.stack([np.asarray(img, dtype=np.float64) for img in eval_imgs]))
        history["energies"].append(energies_arr.copy())
        history["f_perp"].append(f_perp.copy())
        history["f_spring"].append(f_spring.copy())
        history["tangents"].append(tangents.copy())

    def eval_interior(band: np.ndarray) -> tuple[list[mx.array], np.ndarray, np.ndarray, bool]:
        eval_list: list[mx.array] = []
        interior_e = np.empty(n_interior, dtype=np.float64)
        interior_f = np.empty((n_interior, n_atoms, 3), dtype=np.float64)
        finite = True
        for idx in range(n_interior):
            pos_mx, e_val, f_val = _evaluate_image(
                band[idx + 1],
                terms,
                cell=cell,
                neighbor_manager=neighbor_manager,
                dtype=dtype,
                host_wrap=host_wrap,
            )
            eval_list.append(pos_mx)
            interior_e[idx] = e_val
            interior_f[idx] = f_val
            finite = finite and bool(np.isfinite(e_val) and np.isfinite(f_val).all())
        return eval_list, interior_e, interior_f, finite

    def build_result(
        eval_imgs: list[mx.array],
        energies_arr: np.ndarray,
        max_force: float,
        saddle_idx: int,
        steps_taken: int,
        converged: bool,
        reason: str,
        climbed: bool = False,
    ) -> NEBResult:
        saddle_e = float(energies_arr[saddle_idx])
        # A smaller rise is energy rounding, or work the residual force can account for.
        higher = 0 if energies_arr[0] >= energies_arr[-1] else n_images - 1
        distance = float(np.sum(np.linalg.norm(unwrapped[saddle_idx] - unwrapped[higher], axis=1)))
        resolution = max_force * distance + _BARRIER_NOISE_ULPS * energy_eps * float(
            np.max(np.abs(energies_arr))
        )
        status: BarrierStatus
        if not converged:
            status = "not_converged"
        elif not saddle_e - float(energies_arr[higher]) > resolution:
            status = "below_endpoints"
        else:
            status = "resolved" if climbed else "not_climbed"
        stacked_images = mx.stack(eval_imgs)
        if dtype == mx.float64:
            mx.eval(stacked_images)
        return NEBResult(
            images=stacked_images,
            energies=_as_readonly_f64(energies_arr),
            max_neb_force=float(max_force),
            saddle_index=int(saddle_idx),
            saddle_energy=saddle_e,
            forward_barrier=float(saddle_e - float(energies_arr[0])),
            reverse_barrier=float(saddle_e - float(energies_arr[-1])),
            steps=int(steps_taken),
            converged=bool(converged),
            convergence_reason=reason,
            images_history=None if history is None else _as_readonly_f64(history["images"]),
            energies_history=None if history is None else _as_readonly_f64(history["energies"]),
            true_forces_perp_history=(
                None if history is None else _as_readonly_f64(history["f_perp"])
            ),
            spring_forces_par_history=(
                None if history is None else _as_readonly_f64(history["f_spring"])
            ),
            tangents_history=None if history is None else _as_readonly_f64(history["tangents"]),
            barrier_status=status,
        )

    exec_stream = mx.stream(mx.cpu) if dtype == mx.float64 else nullcontext()
    with exec_stream, _strict_neighbor_checks(neighbor_manager):
        eval_start, e_start, f_start = _evaluate_image(
            unwrapped[0],
            terms,
            cell=cell,
            neighbor_manager=neighbor_manager,
            dtype=dtype,
            host_wrap=host_wrap,
        )
        eval_end, e_end, f_end = _evaluate_image(
            unwrapped[-1],
            terms,
            cell=cell,
            neighbor_manager=neighbor_manager,
            dtype=dtype,
            host_wrap=host_wrap,
        )
        endpoints_finite = bool(
            np.isfinite(e_start)
            and np.isfinite(e_end)
            and np.isfinite(f_start).all()
            and np.isfinite(f_end).all()
        )
        eval_interior_list, interior_e, true_forces, interior_finite = eval_interior(unwrapped)
        eval_images = [eval_start, *eval_interior_list, eval_end]
        # Later positions are checked on the host before evaluation, without reading them back.
        images_finite = all(
            np.isfinite(np.asarray(image, dtype=np.float64)).all() for image in eval_images
        )
        energy_eps = float(np.finfo(np.result_type(e_start, np.float32)).eps)
        energies = np.empty(n_images, dtype=np.float64)
        energies[0], energies[1:-1], energies[-1] = e_start, interior_e, e_end

        if not (endpoints_finite and interior_finite and images_finite):
            nan_interior = np.full((n_interior, n_atoms, 3), np.nan, dtype=np.float64)
            record(eval_images, energies, nan_interior, nan_interior, nan_interior)
            return build_result(eval_images, energies, float("nan"), 1, 0, False, "non_finite")

        # How often a climbing image has moved out of the band past each endpoint.
        times_passed = {0: 0, n_images - 1: 0}

        def climbs(band_energies: np.ndarray, step: int) -> bool:
            highest = 1 + int(np.argmax(band_energies[1:-1]))
            return (
                cfg.climb
                and step >= cfg.climb_after_steps
                and not any(
                    count > 1
                    and abs(highest - end) == 1
                    and band_energies[end] >= band_energies[highest]
                    for end, count in times_passed.items()
                )
            )

        def may_converge(step: int) -> bool:
            return not cfg.climb or step >= cfg.climb_after_steps

        climbing_active = climbs(energies, 0)
        neb_forces, f_perp, f_spring, tangents, saddle_index = _compute_neb_forces(
            unwrapped,
            energies,
            true_forces,
            spring_constant=cfg.spring_constant,
            climbing_active=climbing_active,
        )
        max_neb_force = _max_atomic_force_norm(neb_forces)
        record(eval_images, energies, f_perp, f_spring, tangents)
        if not (
            np.isfinite(max_neb_force)
            and np.isfinite(neb_forces).all()
            and np.isfinite(f_perp).all()
            and np.isfinite(f_spring).all()
            and np.isfinite(tangents).all()
        ):
            return build_result(
                eval_images, energies, max_neb_force, saddle_index, 0, False, "non_finite"
            )

        converged = may_converge(0) and max_neb_force <= cfg.force_tolerance
        convergence_reason = "force_tolerance" if converged else "max_steps"
        steps_taken = 0
        fire = _GlobalFireState((n_interior, n_atoms, 3), dt_init=cfg.dt_init, dt_max=cfg.dt_max)

        for step in range(1, cfg.max_steps + 1):
            if converged:
                break
            displacement = fire.step(neb_forces, max_move=cfg.max_move)
            if not np.isfinite(displacement).all():
                convergence_reason, converged = "non_finite", False
                break
            trial_unwrapped = unwrapped.copy()
            trial_unwrapped[1:-1] = unwrapped[1:-1] + displacement
            for end, count in times_passed.items():
                if not climbing_active or count > 1 or abs(saddle_index - end) != 1:
                    continue
                inner = 2 * saddle_index - end
                to_image, to_inner = trial_unwrapped[[saddle_index, inner]] - trial_unwrapped[end]
                if float(np.vdot(to_image, to_inner)) < 0.0:
                    times_passed[end] += 1
                    trial_unwrapped[saddle_index] = trial_unwrapped[end] + 0.5 * to_inner
                    fire.reset_velocity()
            # Forces are evaluated from float32 positions, so larger values would overflow.
            if not float(np.max(np.abs(trial_unwrapped))) <= _MAX_FLOAT32:
                convergence_reason, converged = "non_finite", False
                break
            trial_eval, trial_e, trial_f, trial_finite = eval_interior(trial_unwrapped)
            if not trial_finite:
                convergence_reason, converged = "non_finite", False
                break

            trial_energies = energies.copy()
            trial_energies[1:-1] = trial_e
            trial_climbing = climbs(trial_energies, step)
            (
                trial_neb_forces,
                trial_f_perp,
                trial_f_spring,
                trial_tangents,
                trial_saddle_index,
            ) = _compute_neb_forces(
                trial_unwrapped,
                trial_energies,
                trial_f,
                spring_constant=cfg.spring_constant,
                climbing_active=trial_climbing,
            )
            trial_max_neb_force = _max_atomic_force_norm(trial_neb_forces)
            if not (
                np.isfinite(trial_max_neb_force)
                and np.isfinite(trial_neb_forces).all()
                and np.isfinite(trial_f_perp).all()
                and np.isfinite(trial_f_spring).all()
                and np.isfinite(trial_tangents).all()
            ):
                convergence_reason, converged = "non_finite", False
                break

            prev_climbing = climbing_active
            prev_saddle_index = saddle_index
            unwrapped = trial_unwrapped
            eval_images = [eval_start, *trial_eval, eval_end]
            energies = trial_energies
            true_forces = trial_f
            climbing_active = trial_climbing
            neb_forces = trial_neb_forces
            f_perp = trial_f_perp
            f_spring = trial_f_spring
            tangents = trial_tangents
            saddle_index = trial_saddle_index
            max_neb_force = trial_max_neb_force

            if climbing_active and (not prev_climbing or saddle_index != prev_saddle_index):
                fire.reset_velocity()

            steps_taken = step
            record(eval_images, energies, f_perp, f_spring, tangents)
            if may_converge(step) and max_neb_force <= cfg.force_tolerance:
                converged, convergence_reason = True, "force_tolerance"
                break

        return build_result(
            eval_images,
            energies,
            max_neb_force,
            saddle_index,
            steps_taken,
            converged,
            convergence_reason,
            climbing_active,
        )


__all__ = [
    "BarrierStatus",
    "NEBConfig",
    "NEBResult",
    "interpolate_neb_path",
    "run_neb",
]
