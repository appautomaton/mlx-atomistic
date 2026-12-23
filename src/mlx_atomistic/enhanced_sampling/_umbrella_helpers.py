"""Internal validation, wrapping, and analytic force helpers for umbrella biases."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_atomistic._dihedral_geometry import wrap_iupac_angle_mx
from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling.cv import (
    CollectiveVariable,
    COMDistanceCV,
    DihedralCV,
    DistanceCombinationCV,
    DistanceCV,
    _contains_bool,
    _group_com,
    _safe_norm,
    wrap_periodic_angle,
)
from mlx_atomistic.forcefields import _explicit_intramolecular_zero_virial


def _validate_vector(value: object, *, count: int, name: str, non_negative: bool) -> np.ndarray:
    if _contains_bool(value):
        msg = f"{name} values must be non-boolean finite floats"
        raise ValueError(msg)
    raw = np.asarray(value)
    if (
        raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        msg = f"{name} values must be finite real numbers"
        raise ValueError(msg)
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim == 0:
        array = np.full((count,), float(array), dtype=np.float64)
    if array.shape != (count,):
        msg = f"{name} must be scalar or have shape ({count},)"
        raise ValueError(msg)
    if not np.all(np.isfinite(array)):
        msg = f"{name} values must be finite"
        raise ValueError(msg)
    if non_negative and np.any(array < 0.0):
        msg = f"{name} values must be non-negative"
        raise ValueError(msg)
    return array


def _wrap_periodic_np(delta: np.ndarray, period: float) -> np.ndarray:
    if abs(period - 2.0 * np.pi) <= 1e-12:
        return np.asarray(wrap_periodic_angle(delta), dtype=np.float64)
    scale = (2.0 * np.pi) / period
    wrapped = np.asarray(wrap_periodic_angle(delta * scale), dtype=np.float64)
    return wrapped / scale


def _wrap_periodic_mx(delta: mx.array, period: float) -> mx.array:
    if abs(period - 2.0 * np.pi) <= 1e-12:
        return wrap_iupac_angle_mx(delta)
    scale = float((2.0 * np.pi) / period)
    return wrap_iupac_angle_mx(delta * scale) / scale


def _signed_excess_mx(
    cv_val: mx.array,
    *,
    center: mx.array,
    flat_bottom_radius: mx.array,
    period: float | None,
) -> mx.array:
    delta = cv_val - center
    if period is not None:
        delta = _wrap_periodic_mx(delta, period)
    return mx.where(
        delta > flat_bottom_radius,
        delta - flat_bottom_radius,
        mx.where(delta < -flat_bottom_radius, delta + flat_bottom_radius, mx.zeros_like(delta)),
    )


def _analytic_distance_bias_eval(
    cv: DistanceCV | DistanceCombinationCV | COMDistanceCV,
    coords: mx.array,
    cell: Cell | None,
    *,
    center: mx.array,
    spring_constant: mx.array,
    flat_bottom_radius: mx.array,
    period: float | None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Evaluate exact energy, forces, and (3, 3) atomic virial for distance CVs."""

    if isinstance(cv, DistanceCV):
        idx_i = cv.pairs[:, 0]
        idx_j = cv.pairs[:, 1]
        dr = coords[idx_j] - coords[idx_i]
        if cell is not None:
            dr = cell.minimum_image(dr)
        dist = _safe_norm(dr)
        signed_excess = _signed_excess_mx(
            dist,
            center=center,
            flat_bottom_radius=flat_bottom_radius,
            period=period,
        )
        energy = 0.5 * mx.sum(spring_constant * signed_excess * signed_excess)
        d_energy_d_dist = spring_constant * signed_excess
        pair_forces = (-d_energy_d_dist / dist)[:, None] * dr
        forces = (
            mx.zeros_like(coords)
            .at[idx_j]
            .add(pair_forces)
            .at[idx_i]
            .add(-pair_forces)
        )
        virial = mx.sum(dr[:, :, None] * pair_forces[:, None, :], axis=0)
        return energy, forces, virial

    if isinstance(cv, DistanceCombinationCV):
        idx_i = cv.pairs[:, 0]
        idx_j = cv.pairs[:, 1]
        dr = coords[idx_j] - coords[idx_i]
        if cell is not None:
            dr = cell.minimum_image(dr)
        dist = _safe_norm(dr)
        q_val = mx.sum(cv.weights * dist, axis=-1, keepdims=True)
        signed_excess = _signed_excess_mx(
            q_val,
            center=center,
            flat_bottom_radius=flat_bottom_radius,
            period=period,
        )
        energy = 0.5 * mx.sum(spring_constant * signed_excess * signed_excess)
        d_energy_d_q = (spring_constant * signed_excess)[0]
        d_energy_d_dist = d_energy_d_q * cv.weights
        pair_forces = (-d_energy_d_dist / dist)[:, None] * dr
        forces = (
            mx.zeros_like(coords)
            .at[idx_j]
            .add(pair_forces)
            .at[idx_i]
            .add(-pair_forces)
        )
        virial = mx.sum(dr[:, :, None] * pair_forces[:, None, :], axis=0)
        return energy, forces, virial

    com_a = _group_com(coords, cv.group_a, cv._weights_a, cell)
    com_b = _group_com(coords, cv.group_b, cv._weights_b, cell)
    dr = com_b - com_a
    if cell is not None:
        dr = cell.minimum_image(dr)
    dist = _safe_norm(dr)
    signed_excess = _signed_excess_mx(
        dist[None],
        center=center,
        flat_bottom_radius=flat_bottom_radius,
        period=period,
    )
    energy = 0.5 * mx.sum(spring_constant * signed_excess * signed_excess)
    d_energy_d_dist = (spring_constant * signed_excess)[0]
    f_com_b = (-d_energy_d_dist / dist) * dr
    forces = (
        mx.zeros_like(coords)
        .at[cv.group_b]
        .add(cv._weights_b[:, None] * f_com_b[None, :])
        .at[cv.group_a]
        .add(cv._weights_a[:, None] * (-f_com_b)[None, :])
    )
    virial = dr[:, None] * f_com_b[None, :]
    return energy, forces, virial


def _intramolecular_zero_virial_for_cv(
    cv: CollectiveVariable,
    coords: mx.array,
    molecule_ids: np.ndarray,
    active_atoms: np.ndarray,
) -> mx.array | None:
    """Return an explicit zero virial when every CV term stays in one molecule."""

    if isinstance(cv, (DistanceCV, DistanceCombinationCV)):
        term_indices = cv.pairs
    elif isinstance(cv, DihedralCV):
        term_indices = cv.atoms
    else:
        term_indices = mx.array(active_atoms[None, :], dtype=mx.int32)
    return _explicit_intramolecular_zero_virial(term_indices, coords, molecule_ids)


def _apply_unwrapped_molecular_virial(
    virial: mx.array,
    coords: mx.array,
    forces: mx.array,
    cell: Cell,
    molecule_ids: np.ndarray,
    active_atoms: np.ndarray,
) -> mx.array:
    """Convert an atomic virial into a PBC-unwrapped rigid-molecule virial."""

    active_mols = np.unique(molecule_ids[active_atoms])
    correction = mx.zeros((3, 3), dtype=virial.dtype)
    for mol_id in active_mols.tolist():
        mol_atoms = np.flatnonzero(molecule_ids == mol_id)
        if mol_atoms.size <= 1:
            continue
        idx_mx = mx.array(mol_atoms, dtype=mx.int32)
        mol_pos = coords[idx_mx]
        rel = cell.minimum_image(mol_pos - mol_pos[0:1])
        d_mol = rel - mx.mean(rel, axis=0, keepdims=True)
        f_mol = forces[idx_mx]
        correction = correction + mx.sum(d_mol[:, :, None] * f_mol[:, None, :], axis=0)
    return virial - correction


def _evaluate_cv_trajectory(
    cv: CollectiveVariable,
    sampled_positions: mx.array,
    cell: Cell | None,
) -> np.ndarray:
    eval_traj = getattr(cv, "evaluate_trajectory", None)
    if callable(eval_traj):
        return np.asarray(eval_traj(sampled_positions, cell=cell), dtype=np.float64)
    n_frames = int(sampled_positions.shape[0])
    if n_frames == 0:
        return np.empty((0, cv.dim), dtype=np.float64)
    return np.stack(
        [
            np.asarray(cv.evaluate(sampled_positions[frame_idx], cell=cell), dtype=np.float64)
            for frame_idx in range(n_frames)
        ],
        axis=0,
    )
