"""Private validation, geometry, virial, and quadrature helpers for restraints."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import mlx.core as mx
import numpy as np
from scipy.integrate import quad

from mlx_atomistic import _admission
from mlx_atomistic._dihedral_geometry import (
    _DEFAULT_COLLINEAR_EPS,
    _cross,
    _norm,
    _signed_dihedral_angle_iupac,
    _valid_dihedral_mask,
    dihedral_geometry,
    wrap_iupac_angle_mx,
)
from mlx_atomistic._nearest_image import prepare_cell, shortest_images
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.enhanced_sampling._umbrella_helpers import _apply_unwrapped_molecular_virial
from mlx_atomistic.enhanced_sampling.cv import (
    _contains_bool,
    _validate_positions_single,
    wrap_periodic_angle,
)
from mlx_atomistic.forcefields import _explicit_intramolecular_zero_virial
from mlx_atomistic.metal_kernels import _sum_atom_vectors
from mlx_atomistic.nonbonded import normalize_molecule_ids


def _freeze_array(values: np.ndarray, *, dtype: object) -> np.ndarray:
    arr = np.array(values, dtype=dtype, copy=True)
    arr.flags.writeable = False
    return arr


def _validate_real_float(value: object, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a finite non-boolean real scalar"
        raise ValueError(msg)
    scalar = float(value)
    if not math.isfinite(scalar):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return scalar


def _validate_non_negative_float(value: object, *, name: str) -> float:
    scalar = _validate_real_float(value, name=name)
    if scalar < 0.0:
        msg = f"{name} must be non-negative, got {value!r}"
        raise ValueError(msg)
    return scalar


def _validate_positive_float(value: object, *, name: str) -> float:
    scalar = _validate_real_float(value, name=name)
    if scalar <= 0.0:
        msg = f"{name} must be strictly positive, got {value!r}"
        raise ValueError(msg)
    return scalar


def _validate_unit_interval_float(value: object, *, name: str) -> float:
    scalar = _validate_real_float(value, name=name)
    if not 0.0 <= scalar <= 1.0:
        msg = f"{name} must be in [0, 1], got {value!r}"
        raise ValueError(msg)
    return scalar


def _validate_positive_int(value: object, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a non-boolean integer >= 1, got {value!r}"
        raise ValueError(msg)
    integer = int(value)
    if integer < 1:
        msg = f"{name} must be >= 1, got {integer}"
        raise ValueError(msg)
    return integer


def _validate_bool_flag(value: object, *, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        msg = f"{name} must be a bool"
        raise TypeError(msg)
    return bool(value)


def _validate_boresch_anchors(value: object) -> tuple[int, int, int, int, int, int]:
    if isinstance(value, (str, bytes)):
        msg = "anchor_atoms must contain 6 distinct non-negative integer atom indices"
        raise ValueError(msg)
    if _contains_bool(value):
        msg = "anchor_atoms must contain non-boolean integer atom indices"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.ndim != 1 or raw.shape != (6,):
        msg = f"anchor_atoms must have length 6, got shape {raw.shape}"
        raise ValueError(msg)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        msg = "anchor_atoms must contain integer atom indices"
        raise ValueError(msg)
    anchors = tuple(int(idx) for idx in raw.tolist())
    if any(idx < 0 for idx in anchors):
        msg = "anchor_atoms indices must be non-negative"
        raise ValueError(msg)
    if len(set(anchors)) != 6:
        msg = "anchor_atoms must contain 6 distinct atom indices"
        raise ValueError(msg)
    return (
        anchors[0],
        anchors[1],
        anchors[2],
        anchors[3],
        anchors[4],
        anchors[5],
    )


def _validate_restraint_masses(
    value: object,
    *,
    receptor_atoms: np.ndarray,
    ligand_atoms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if _contains_bool(value):
        msg = "masses must contain non-boolean finite floats"
        raise ValueError(msg)
    raw = np.asarray(value)
    if (
        raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        msg = "masses must contain finite real numbers"
        raise ValueError(msg)
    masses = np.asarray(raw, dtype=np.float64)
    if masses.ndim != 1 or masses.size == 0:
        msg = "masses must be a non-empty 1D array"
        raise ValueError(msg)
    if not np.all(np.isfinite(masses)):
        msg = "masses must be finite"
        raise ValueError(msg)
    if np.any(masses < 0.0):
        msg = "masses must be non-negative"
        raise ValueError(msg)
    max_index = max(int(np.max(receptor_atoms)), int(np.max(ligand_atoms)))
    if masses.shape[0] <= max_index:
        msg = (
            f"masses contain {masses.shape[0]} entries, "
            f"but atom index {max_index} was requested"
        )
        raise ValueError(msg)
    rec_masses = masses[receptor_atoms]
    lig_masses = masses[ligand_atoms]
    if np.any(rec_masses <= 0.0) or np.any(lig_masses <= 0.0):
        msg = "masses for atoms in receptor_atoms and ligand_atoms must be strictly positive"
        raise ValueError(msg)
    weights_rec = rec_masses / float(np.sum(rec_masses))
    weights_lig = lig_masses / float(np.sum(lig_masses))
    return masses, weights_rec, weights_lig


def _batch_shape(values: object) -> tuple[int, ...]:
    """Return the shape of an array or nested sequence without reading its values."""

    if hasattr(values, "shape"):
        return tuple(int(size) for size in values.shape)
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return (len(values), *(_batch_shape(values[0]) if len(values) else ()))
    return np.shape(values)


def _cast_bytes(values: object, shape: tuple[int, ...]) -> int:
    """Forecast a float64 copy of ``values`` and the check that it is finite."""

    if not isinstance(values, np.ndarray):
        # A sequence is first stacked in its own precision.
        item_bytes = 16
    else:
        item_bytes = 0 if values.dtype == np.float64 else 8
    return (item_bytes + 1) * math.prod(shape)


def _cell_batch_bytes(n_frames: int) -> int:
    """Forecast one float64 matrix per frame, kept separately and then stacked."""

    return 512 * n_frames + 4096


def _image_search_bytes(n_vectors: int) -> int:
    """Forecast a nearest-image search and the squared lengths of its result."""

    # Four copies of the vectors, and tables of 27 candidates for up to 4096 of them.
    return 128 * n_vectors + 1800 * min(n_vectors, 4096)


def _check_positions_shape(
    shape: tuple[int, ...],
    *,
    min_atoms: int,
    exact_atoms: int | None = None,
    allow_2d: bool = True,
    allow_empty: bool = False,
) -> tuple[int, int]:
    """Return the number of frames and atoms, or refuse the shape."""

    if len(shape) == 2 and allow_2d:
        if shape[1] != 3:
            msg = f"positions must have shape (n_atoms, 3), got {shape}"
            raise ValueError(msg)
        shape = (1, *shape)
    elif len(shape) != 3 or shape[2] != 3:
        expected = (
            "(n_frames, n_atoms, 3) or (n_atoms, 3)" if allow_2d else "(n_frames, n_atoms, 3)"
        )
        msg = f"positions_batch must have shape {expected}, got {shape}"
        raise ValueError(msg)
    n_frames, n_atoms, _ = shape
    if not allow_empty and n_frames == 0:
        msg = "positions_batch must contain at least one frame"
        raise ValueError(msg)
    if exact_atoms is not None and n_atoms != exact_atoms:
        msg = f"positions_batch must have {exact_atoms} atoms, got {n_atoms}"
        raise ValueError(msg)
    if n_atoms < min_atoms:
        msg = f"positions_batch contain {n_atoms} atoms, but at least {min_atoms} are required"
        raise ValueError(msg)
    return n_frames, n_atoms


def _normalize_positions_batch_fp64(
    positions_batch: object,
    *,
    min_atoms: int,
    exact_atoms: int | None = None,
    allow_2d: bool = True,
    allow_empty: bool = False,
) -> np.ndarray:
    """Validate and return FP64 coordinates with shape ``(n_frames, n_atoms, 3)``."""

    if _contains_bool(positions_batch):
        msg = "positions_batch must contain non-boolean finite real numbers"
        raise ValueError(msg)
    raw = np.asarray(positions_batch)
    if (
        raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        msg = "positions_batch must contain finite real numbers"
        raise ValueError(msg)
    n_frames, n_atoms = _check_positions_shape(
        raw.shape,
        min_atoms=min_atoms,
        exact_atoms=exact_atoms,
        allow_2d=allow_2d,
        allow_empty=allow_empty,
    )
    coords = np.asarray(raw, dtype=np.float64).reshape(n_frames, n_atoms, 3)
    if not np.all(np.isfinite(coords)):
        msg = "positions_batch must contain only finite values"
        raise ValueError(msg)
    return coords


def _validate_cell_matrix_fp64(matrix: np.ndarray, *, name: str) -> np.ndarray:
    if matrix.shape != (3, 3):
        msg = f"{name} must have shape (3, 3), got {matrix.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(matrix)):
        msg = f"{name} must contain finite entries"
        raise ValueError(msg)
    det = float(np.linalg.det(matrix))
    if not math.isfinite(det) or det <= 0.0:
        msg = f"{name} must be invertible with a strictly positive determinant"
        raise ValueError(msg)
    return matrix


def _diag_cell_from_lengths_fp64(lengths: np.ndarray, *, name: str) -> np.ndarray:
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        msg = f"{name} must contain three finite strictly positive box lengths"
        raise ValueError(msg)
    return np.diag(lengths)


def _normalize_cells_batch_fp64(
    cells: object,
    *,
    n_frames: int,
    allow_none: bool = True,
) -> tuple[np.ndarray | None, bool]:
    """Normalize periodic cells to FP64 ``(1, 3, 3)`` (broadcast) or ``(n_frames, 3, 3)``."""

    if cells is None:
        if not allow_none:
            msg = "frames_cells is required and must not be None"
            raise ValueError(msg)
        return None, True

    if isinstance(cells, Cell):
        mat = _validate_cell_matrix_fp64(
            np.asarray(cells.matrix, dtype=np.float64),
            name="cells",
        )
        return mat[None, :, :], True

    if isinstance(cells, Sequence) and not isinstance(cells, (str, bytes)):
        if len(cells) > 0 and all(isinstance(item, Cell) for item in cells):
            if len(cells) != n_frames:
                msg = f"cells sequence length ({len(cells)}) must match n_frames ({n_frames})"
                raise ValueError(msg)
            stacked = np.stack(
                [
                    _validate_cell_matrix_fp64(
                        np.asarray(item.matrix, dtype=np.float64),
                        name="cells",
                    )
                    for item in cells
                ],
                axis=0,
            )
            return stacked, False
        if len(cells) == 0:
            if n_frames == 0:
                return np.empty((0, 3, 3), dtype=np.float64), False
            msg = "cells sequence must not be empty"
            raise ValueError(msg)
        if any(isinstance(item, Cell) for item in cells):
            msg = "cells sequence must contain only Cell instances or numeric arrays"
            raise TypeError(msg)

    if isinstance(cells, (str, bytes)):
        msg = "cells must be None, a Cell, a sequence of Cells, or a numeric array"
        raise TypeError(msg)
    if _contains_bool(cells):
        msg = "cells must contain non-boolean finite real numbers"
        raise ValueError(msg)
    raw = np.asarray(cells)
    if (
        raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        msg = "cells must contain finite real numbers"
        raise ValueError(msg)
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        msg = "cells must contain only finite values"
        raise ValueError(msg)

    if arr.ndim == 1:
        mat = _diag_cell_from_lengths_fp64(arr, name="cells")
        return mat[None, :, :], True
    if arr.ndim == 3:
        if arr.shape != (n_frames, 3, 3):
            msg = f"3D cells array must have shape ({n_frames}, 3, 3), got {arr.shape}"
            raise ValueError(msg)
        for frame_idx in range(n_frames):
            _validate_cell_matrix_fp64(arr[frame_idx], name=f"cells[{frame_idx}]")
        return arr, False
    if arr.ndim == 2:
        if arr.shape == (3, 3):
            if n_frames == 3:
                msg = (
                    "ambiguous cells array of shape (3, 3) for n_frames=3: "
                    "pass a Cell, a Sequence[Cell], or an explicit (3, 3, 3) array"
                )
                raise ValueError(msg)
            mat = _validate_cell_matrix_fp64(arr, name="cells")
            return mat[None, :, :], True
        if arr.shape == (n_frames, 3):
            stacked = np.stack(
                [
                    _diag_cell_from_lengths_fp64(arr[idx], name=f"cells[{idx}]")
                    for idx in range(n_frames)
                ],
                axis=0,
            )
            return stacked, False
    msg = (
        "cells array must have shape (3,), (3, 3), (n_frames, 3), or (n_frames, 3, 3), "
        f"got {arr.shape}"
    )
    raise ValueError(msg)


def _is_diagonal_cell_fp64(cell_matrix: np.ndarray) -> bool:
    off_diag = cell_matrix - np.diag(np.diag(cell_matrix))
    return bool(
        np.allclose(off_diag, 0.0, rtol=0.0, atol=1.0e-12)
        and np.all(np.diag(cell_matrix) > 0.0)
    )


def _minimum_image_fp64(dr: np.ndarray, cell_matrix: np.ndarray | None) -> np.ndarray:
    """Return shortest images in FP64, whichever vectors describe the lattice."""

    if cell_matrix is None:
        return dr
    if _is_diagonal_cell_fp64(cell_matrix):
        lengths = np.diag(cell_matrix)
        return dr - lengths * np.round(dr / lengths)
    return shortest_images(dr, *prepare_cell(cell_matrix))


def _group_com_fp64(
    positions: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    cell_matrix: np.ndarray | None,
) -> np.ndarray:
    """Compute anchor-unwrapped mass-weighted COM in FP64."""

    pts = positions[indices]
    if cell_matrix is None:
        return np.sum(pts * weights[:, None], axis=0)
    anchor = pts[0]
    rel = _minimum_image_fp64(pts - anchor[None, :], cell_matrix)
    return anchor + np.sum(rel * weights[:, None], axis=0)


def _angle_fp64(u: np.ndarray, v: np.ndarray) -> float:
    """Return the bond angle in ``[0, pi]`` via ``atan2(||u x v||, u . v)``."""

    cross_norm = float(np.linalg.norm(np.cross(u, v)))
    dot_val = float(np.dot(u, v))
    return float(math.atan2(cross_norm, dot_val))


def _dihedral_iupac_fp64(
    p_a: np.ndarray,
    p_b: np.ndarray,
    p_c: np.ndarray,
    p_d: np.ndarray,
    cell_matrix: np.ndarray | None,
) -> float:
    """Return the IUPAC/OpenMM signed torsion angle in ``[-pi, pi)`` in FP64."""

    delta_ab = _minimum_image_fp64(p_b - p_a, cell_matrix)
    delta_bc = _minimum_image_fp64(p_b - p_c, cell_matrix)
    delta_cd = _minimum_image_fp64(p_d - p_c, cell_matrix)
    cross_1 = np.cross(delta_ab, delta_bc)
    cross_2 = np.cross(delta_bc, delta_cd)
    norm_1_sq = float(np.dot(cross_1, cross_1))
    norm_2_sq = float(np.dot(cross_2, cross_2))
    norm_bc_sq = float(np.dot(delta_bc, delta_bc))
    sine = math.sqrt(max(norm_bc_sq, 1.0e-24)) * float(np.dot(delta_ab, cross_2))
    cosine = float(np.dot(cross_1, cross_2))
    if (
        norm_1_sq <= _DEFAULT_COLLINEAR_EPS
        or norm_2_sq <= _DEFAULT_COLLINEAR_EPS
        or norm_bc_sq <= _DEFAULT_COLLINEAR_EPS
        or max(abs(sine), abs(cosine)) <= _DEFAULT_COLLINEAR_EPS
    ):
        return 0.0
    angle = math.atan2(-sine, cosine)
    if angle >= math.pi:
        angle -= 2.0 * math.pi
    return float(angle)


def _angle_energy_forces_virial_mx(
    coords: mx.array,
    cell: Cell | None,
    atom_a: int,
    atom_b: int,
    atom_c: int,
    theta0: float,
    k_eff: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Evaluate angle energy, forces on (a, b, c), and ``(3, 3)`` atomic virial."""

    u = coords[atom_a] - coords[atom_b]
    v = coords[atom_c] - coords[atom_b]
    if cell is not None:
        u = cell.minimum_image(u)
        v = cell.minimum_image(v)
    u_norm2 = mx.sum(u * u)
    v_norm2 = mx.sum(v * v)
    cross_uv = _cross(u, v)
    cross_norm2 = mx.sum(cross_uv * cross_uv)
    cross_norm = mx.sqrt(mx.maximum(cross_norm2, 1.0e-24))
    dot_uv = mx.sum(u * v)
    theta = mx.arctan2(cross_norm, dot_uv)

    delta = theta - mx.array(theta0, dtype=coords.dtype)
    k_arr = mx.array(k_eff, dtype=coords.dtype)
    energy = 0.5 * k_arr * delta * delta
    d_energy_d_theta = k_arr * delta

    valid = (u_norm2 > 1.0e-12) & (v_norm2 > 1.0e-12) & (cross_norm2 > 1.0e-12)
    safe_u2 = mx.where(valid, u_norm2, 1.0)
    safe_v2 = mx.where(valid, v_norm2, 1.0)
    safe_cn = mx.where(valid, cross_norm, 1.0)

    grad_u = _cross(u, cross_uv) / (safe_u2 * safe_cn)
    grad_v = _cross(cross_uv, v) / (safe_v2 * safe_cn)
    zero3 = mx.zeros((3,), dtype=coords.dtype)
    f_a = mx.where(valid, -d_energy_d_theta * grad_u, zero3)
    f_c = mx.where(valid, -d_energy_d_theta * grad_v, zero3)
    f_b = -(f_a + f_c)
    virial = u[:, None] * f_a[None, :] + v[:, None] * f_c[None, :]
    return energy, f_a, f_b, f_c, virial


def _boresch_dihedrals_energy_forces_virial_mx(
    coords: mx.array,
    cell: Cell | None,
    dihedral_atoms: mx.array,
    phi0: mx.array,
    k_phi_eff: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Evaluate all 3 Boresch wrapped harmonic dihedrals with forces and virial."""

    _, delta_ab, delta_bc, delta_cd, cross_ab_bc, cross_bc_cd = dihedral_geometry(
        coords,
        dihedral_atoms,
        cell,
    )
    theta = _signed_dihedral_angle_iupac(delta_ab, delta_bc, cross_ab_bc, cross_bc_cd)
    delta = wrap_iupac_angle_mx(theta - phi0)
    energy = mx.sum(0.5 * k_phi_eff * delta * delta)
    d_energy_d_theta = k_phi_eff * delta

    norm_cross_1_sq = mx.sum(cross_ab_bc * cross_ab_bc, axis=-1)
    norm_cross_2_sq = mx.sum(cross_bc_cd * cross_bc_cd, axis=-1)
    norm_bc_sq = mx.sum(delta_bc * delta_bc, axis=-1)
    sine = _norm(delta_bc) * mx.sum(delta_ab * cross_bc_cd, axis=-1)
    cosine = mx.sum(cross_ab_bc * cross_bc_cd, axis=-1)
    valid = _valid_dihedral_mask(
        delta_bc,
        cross_ab_bc,
        cross_bc_cd,
        sine,
        cosine,
        _DEFAULT_COLLINEAR_EPS,
    )

    safe_norm_cross_1 = mx.where(valid, norm_cross_1_sq, 1.0)
    safe_norm_cross_2 = mx.where(valid, norm_cross_2_sq, 1.0)
    safe_norm_bc2 = mx.where(valid, norm_bc_sq, 1.0)
    norm_bc = mx.sqrt(safe_norm_bc2)

    # tau = -dE / dphi_internal = +dE / dtheta_iupac.
    tau = mx.where(valid, d_energy_d_theta, 0.0)
    factor_i = (-tau * norm_bc / safe_norm_cross_1)[:, None]
    factor_m = (tau * norm_bc / safe_norm_cross_2)[:, None]
    force_i = factor_i * cross_ab_bc
    force_m = factor_m * cross_bc_cd

    factor_j = (mx.sum(delta_ab * delta_bc, axis=-1) / safe_norm_bc2)[:, None]
    factor_k = (mx.sum(delta_cd * delta_bc, axis=-1) / safe_norm_bc2)[:, None]
    shared = factor_j * force_i - factor_k * force_m
    force_j = -(force_i - shared)
    force_k = -(force_m + shared)

    forces = _sum_atom_vectors(
        coords,
        (dihedral_atoms[:, 0], force_i),
        (dihedral_atoms[:, 1], force_j),
        (dihedral_atoms[:, 2], force_k),
        (dihedral_atoms[:, 3], force_m),
    )

    # Shift origin to atom j:
    # r_i - r_j = -delta_ab, r_k - r_j = -delta_bc, r_m - r_j = delta_cd - delta_bc.
    rel_i = -delta_ab
    rel_k = -delta_bc
    rel_m = delta_cd - delta_bc
    virial = (
        mx.sum(rel_i[:, :, None] * force_i[:, None, :], axis=0)
        + mx.sum(rel_k[:, :, None] * force_k[:, None, :], axis=0)
        + mx.sum(rel_m[:, :, None] * force_m[:, None, :], axis=0)
    )
    return energy, forces, virial


def _boresch_evaluate_mx(
    coords: mx.array,
    cell: Cell | None,
    *,
    anchor_atoms: tuple[int, int, int, int, int, int],
    dihedral_atoms_mx: mx.array,
    phi0_mx: mx.array,
    k_phi_mx: mx.array,
    r0: float,
    theta_a0: float,
    theta_b0: float,
    k_r: float,
    k_theta_a: float,
    k_theta_b: float,
    lambda_restraints: float,
    safe_distance_eps: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """Evaluate 6-DOF Boresch energy, forces, and ``(3, 3)`` atomic virial in MLX."""

    _, p2, p3, l1, l2, _ = anchor_atoms
    dr = coords[l1] - coords[p3]
    if cell is not None:
        dr = cell.minimum_image(dr)
    dist = mx.sqrt(mx.sum(dr * dr) + safe_distance_eps)
    delta_r = dist - mx.array(r0, dtype=coords.dtype)
    k_r_eff = mx.array(lambda_restraints * k_r, dtype=coords.dtype)
    e_bond = 0.5 * k_r_eff * delta_r * delta_r
    f_l1_bond = (-(k_r_eff * delta_r) / dist) * dr
    w_bond = dr[:, None] * f_l1_bond[None, :]

    e_tha, f_p2_a, f_p3_a, f_l1_a, w_tha = _angle_energy_forces_virial_mx(
        coords,
        cell,
        p2,
        p3,
        l1,
        theta_a0,
        lambda_restraints * k_theta_a,
    )
    e_thb, f_p3_b, f_l1_b, f_l2_b, w_thb = _angle_energy_forces_virial_mx(
        coords,
        cell,
        p3,
        l1,
        l2,
        theta_b0,
        lambda_restraints * k_theta_b,
    )
    k_phi_eff = k_phi_mx.astype(coords.dtype) * mx.array(lambda_restraints, dtype=coords.dtype)
    e_dih, f_dih, w_dih = _boresch_dihedrals_energy_forces_virial_mx(
        coords,
        cell,
        dihedral_atoms_mx,
        phi0_mx.astype(coords.dtype),
        k_phi_eff,
    )
    forces = (
        f_dih.at[p2]
        .add(f_p2_a)
        .at[p3]
        .add(-f_l1_bond + f_p3_a + f_p3_b)
        .at[l1]
        .add(f_l1_bond + f_l1_a + f_l1_b)
        .at[l2]
        .add(f_l2_b)
    )
    return e_bond + e_tha + e_thb + e_dih, forces, w_bond + w_tha + w_thb + w_dih


def _quad_intervals(integrand, breakpoints: Sequence[float]) -> float:
    """Integrate a smooth 1D function over ordered breakpoints in FP64."""

    pts = sorted(set(float(p) for p in breakpoints))
    total = 0.0
    for left, right in zip(pts[:-1], pts[1:], strict=True):
        if right <= left:
            continue
        val, _ = quad(integrand, left, right, epsabs=0.0, epsrel=1.0e-13, limit=200)
        total += float(val)
    return total


def _com_radial_partition_function(
    r0: float,
    flat_bottom_radius: float,
    spring_constant: float,
    kbt: float,
) -> float:
    """Compute exact 3D spherical configuration integral Z_r for COM restraint."""

    beta = 1.0 / kbt
    sigma = math.sqrt(kbt / spring_constant)
    r_lo = max(0.0, r0 - flat_bottom_radius)
    r_hi = r0 + flat_bottom_radius
    z_total = 0.0

    # Lower harmonic region [0, r_lo] in offset coordinate u = r_lo - r.
    if r_lo > 0.0:
        low_pts = [
            0.0,
            min(r_lo, 12.0 * sigma),
            min(r_lo, 40.0 * sigma),
        ]

        def _lower_integrand(u: float) -> float:
            r_val = r_lo - u
            return (
                4.0
                * math.pi
                * r_val
                * r_val
                * math.exp(-0.5 * beta * spring_constant * u * u)
            )

        z_total += _quad_intervals(_lower_integrand, low_pts)

    # Analytic flat-bottom shell [r_lo, r_hi] where U(r) == 0.
    if r_hi > r_lo:
        z_total += (4.0 / 3.0) * math.pi * (r_hi**3 - r_lo**3)

    # Upper harmonic tail [r_hi, inf) in offset coordinate u = r - r_hi.
    # Beyond 40*sigma, exp(-800) underflows to 0.0 in FP64.
    high_pts = [
        0.0,
        12.0 * sigma,
        40.0 * sigma,
    ]

    def _upper_integrand(u: float) -> float:
        r_val = r_hi + u
        return (
            4.0
            * math.pi
            * r_val
            * r_val
            * math.exp(-0.5 * beta * spring_constant * u * u)
        )

    z_total += _quad_intervals(_upper_integrand, high_pts)
    return z_total


def _boresch_quadrature_log_integral(
    *,
    r0: float,
    theta_a0: float,
    theta_b0: float,
    k_r: float,
    k_theta_a: float,
    k_theta_b: float,
    k_phi_a: float,
    k_phi_b: float,
    k_phi_c: float,
    kbt: float,
) -> float:
    """Return ``ln(I_r * I_thA * I_thB * I_phA * I_phB * I_phC)`` by exact 1D quadrature."""

    beta = 1.0 / kbt
    sigma_r = math.sqrt(kbt / k_r)
    r_pts = [
        -min(r0, 40.0 * sigma_r),
        -min(r0, 12.0 * sigma_r),
        0.0,
        12.0 * sigma_r,
        40.0 * sigma_r,
    ]
    i_r = _quad_intervals(
        lambda u: (r0 + u) ** 2 * math.exp(-0.5 * beta * k_r * u * u),
        r_pts,
    )

    def _integrate_angle(theta0: float, k_th: float) -> float:
        if k_th == 0.0:
            return 2.0
        sigma_th = math.sqrt(kbt / k_th)
        pts = [
            -min(theta0, 40.0 * sigma_th),
            -min(theta0, 12.0 * sigma_th),
            0.0,
            min(math.pi - theta0, 12.0 * sigma_th),
            min(math.pi - theta0, 40.0 * sigma_th),
        ]
        return _quad_intervals(
            lambda u: math.sin(theta0 + u) * math.exp(-0.5 * beta * k_th * u * u),
            pts,
        )

    def _integrate_torsion(k_ph: float) -> float:
        if k_ph == 0.0:
            return 2.0 * math.pi
        sigma_ph = math.sqrt(kbt / k_ph)
        pts = [
            0.0,
            min(math.pi, 12.0 * sigma_ph),
            min(math.pi, 40.0 * sigma_ph),
            math.pi,
        ]
        return 2.0 * _quad_intervals(
            lambda u: math.exp(-0.5 * beta * k_ph * u * u),
            pts,
        )

    i_tha = _integrate_angle(theta_a0, k_theta_a)
    i_thb = _integrate_angle(theta_b0, k_theta_b)
    i_pha = _integrate_torsion(k_phi_a)
    i_phb = _integrate_torsion(k_phi_b)
    i_phc = _integrate_torsion(k_phi_c)

    return (
        math.log(i_r)
        + math.log(i_tha)
        + math.log(i_thb)
        + math.log(i_pha)
        + math.log(i_phb)
        + math.log(i_phc)
    )


def _boresch_analytical_log_integral(
    *,
    r0: float,
    theta_a0: float,
    theta_b0: float,
    k_r: float,
    k_theta_a: float,
    k_theta_b: float,
    k_phi_a: float,
    k_phi_b: float,
    k_phi_c: float,
    kbt: float,
) -> float:
    """Return ``ln(I_6_asym)`` for Boresch et al. (2003) Eq. (32)."""

    for k_name, k_val in (
        ("k_theta_a", k_theta_a),
        ("k_theta_b", k_theta_b),
        ("k_phi_a", k_phi_a),
        ("k_phi_b", k_phi_b),
        ("k_phi_c", k_phi_c),
    ):
        if k_val <= 0.0:
            msg = f"analytical=True requires {k_name} > 0"
            raise ValueError(msg)
    return (
        2.0 * math.log(r0)
        + math.log(math.sin(theta_a0))
        + math.log(math.sin(theta_b0))
        + 3.0 * math.log(2.0 * math.pi * kbt)
        - 0.5
        * (
            math.log(k_r)
            + math.log(k_theta_a)
            + math.log(k_theta_b)
            + math.log(k_phi_a)
            + math.log(k_phi_b)
            + math.log(k_phi_c)
        )
    )


def _analytic_restraint_virial_tensor(
    positions: mx.array,
    *,
    cell: Cell,
    masses: mx.array | None,
    molecule_ids: object | None,
    max_atom_index: int,
    term_indices_mx: mx.array,
    active_atoms_np: np.ndarray,
    evaluate_fn: Callable[[mx.array, Cell | None], tuple[mx.array, mx.array, mx.array]],
) -> mx.array:
    """Shared PBC-safe analytic configurational virial tensor for restraints."""

    coords = _validate_positions_single(positions, max_atom_index=max_atom_index)
    n_atoms = int(coords.shape[0])
    if masses is not None and as_mx_array(masses).shape != (n_atoms,):
        msg = "masses must have shape (n_particles,)"
        raise ValueError(msg)

    mol_ids_np: np.ndarray | None = None
    if molecule_ids is not None:
        mol_ids_np = normalize_molecule_ids(molecule_ids, particle_count=n_atoms)
        zero = _explicit_intramolecular_zero_virial(term_indices_mx, coords, mol_ids_np)
        if zero is not None:
            return zero

    _, forces, virial = evaluate_fn(coords, cell)
    if mol_ids_np is not None:
        virial = _apply_unwrapped_molecular_virial(
            virial,
            coords,
            forces,
            cell,
            mol_ids_np,
            active_atoms_np,
        )
    if cell.is_orthorhombic:
        return mx.diag(mx.diag(virial))
    return virial


def _prepare_restraint_batch(
    positions_batch: object,
    cells: object,
    *,
    max_atom_index: int,
    n_selected: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reserve the memory of a restraint evaluation, then convert its frames and cells once."""

    shape = _batch_shape(positions_batch)
    n_frames, _ = _check_positions_shape(shape, min_atoms=max_atom_index + 1, allow_empty=True)
    _admission.admit(
        additional_bytes=_cast_bytes(positions_batch, shape)
        + (0 if cells is None else _cell_batch_bytes(n_frames))
        + 8 * n_frames
        + _image_search_bytes(n_selected)
    )
    coords = _normalize_positions_batch_fp64(
        positions_batch,
        min_atoms=max_atom_index + 1,
        allow_2d=True,
        allow_empty=True,
    )
    cell_mats, _ = _normalize_cells_batch_fp64(cells, n_frames=n_frames, allow_none=True)
    if cell_mats is not None:
        cell_mats = np.broadcast_to(cell_mats, (n_frames, 3, 3))
    return coords, cell_mats


def _unscaled_com_energy_fp64(
    coords: np.ndarray,
    cell_mats: np.ndarray | None,
    *,
    receptor_atoms_np: np.ndarray,
    ligand_atoms_np: np.ndarray,
    weights_rec_np: np.ndarray,
    weights_lig_np: np.ndarray,
    r0: float,
    flat_bottom_radius: float,
    spring_constant: float,
) -> np.ndarray:
    """Evaluate unscaled COM restraint energies of a prepared batch in FP64."""

    n_frames = int(coords.shape[0])
    energies = np.empty((n_frames,), dtype=np.float64)
    for frame_idx in range(n_frames):
        cmat = None if cell_mats is None else cell_mats[frame_idx]
        com_rec = _group_com_fp64(coords[frame_idx], receptor_atoms_np, weights_rec_np, cmat)
        com_lig = _group_com_fp64(coords[frame_idx], ligand_atoms_np, weights_lig_np, cmat)
        dr = _minimum_image_fp64(com_lig - com_rec, cmat)
        dist = float(np.linalg.norm(dr))
        excess = max(0.0, abs(dist - r0) - flat_bottom_radius)
        energies[frame_idx] = 0.5 * spring_constant * excess * excess
    return energies


def _unscaled_boresch_energy_fp64(
    coords: np.ndarray,
    cell_mats: np.ndarray | None,
    *,
    anchor_atoms: tuple[int, int, int, int, int, int],
    r0: float,
    theta_a0: float,
    theta_b0: float,
    phi_a0: float,
    phi_b0: float,
    phi_c0: float,
    k_r: float,
    k_theta_a: float,
    k_theta_b: float,
    k_phi_a: float,
    k_phi_b: float,
    k_phi_c: float,
) -> np.ndarray:
    """Evaluate unscaled Boresch restraint energies of a prepared batch in FP64."""

    n_frames = int(coords.shape[0])
    p1, p2, p3, l1, l2, l3 = anchor_atoms
    energies = np.empty((n_frames,), dtype=np.float64)
    for frame_idx in range(n_frames):
        pos = coords[frame_idx]
        cmat = None if cell_mats is None else cell_mats[frame_idx]
        dr = _minimum_image_fp64(pos[l1] - pos[p3], cmat)
        dist = float(np.linalg.norm(dr))
        theta_a = _angle_fp64(_minimum_image_fp64(pos[p2] - pos[p3], cmat), dr)
        theta_b = _angle_fp64(-dr, _minimum_image_fp64(pos[l2] - pos[l1], cmat))
        phi_a = _dihedral_iupac_fp64(pos[p1], pos[p2], pos[p3], pos[l1], cmat)
        phi_b = _dihedral_iupac_fp64(pos[p2], pos[p3], pos[l1], pos[l2], cmat)
        phi_c = _dihedral_iupac_fp64(pos[p3], pos[l1], pos[l2], pos[l3], cmat)

        d_r = dist - r0
        d_tha = theta_a - theta_a0
        d_thb = theta_b - theta_b0
        d_pha = float(wrap_periodic_angle(phi_a - phi_a0))
        d_phb = float(wrap_periodic_angle(phi_b - phi_b0))
        d_phc = float(wrap_periodic_angle(phi_c - phi_c0))
        energies[frame_idx] = (
            0.5 * k_r * d_r * d_r
            + 0.5 * k_theta_a * d_tha * d_tha
            + 0.5 * k_theta_b * d_thb * d_thb
            + 0.5 * k_phi_a * d_pha * d_pha
            + 0.5 * k_phi_b * d_phb * d_phb
            + 0.5 * k_phi_c * d_phc * d_phc
        )
    return energies
