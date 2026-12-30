"""Periodic point-charge electrostatics for full-rank cells."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import ceil, floor, isqrt, pi, prod, sqrt

import numpy as np
from scipy.special import erfc

from mlx_atomistic.core import Cell

_EWALD_LATTICE_CACHE_LIMIT = 32
# Maximum entries per real-space array (pairs, or pairs times half-translations).
# A vector entry has three FP64 components. Opposite images run sequentially.
_REAL_PAIR_CHUNK_BUDGET = 250_000
_RECIPROCAL_PHASE_CHUNK_BUDGET = 2_000_000
_COINCIDENT_SITE_TOL_BOHR = 1.0e-10
_COINCIDENT_PAIR_ROW_BLOCK = 256
_CORNER_SIGNS = np.asarray(
    (
        (1.0, 1.0, 1.0),
        (1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0),
        (1.0, -1.0, -1.0),
    ),
    dtype=np.float64,
)


def _positions(positions: Sequence[Sequence[float]]) -> np.ndarray:
    values = np.array(positions, dtype=np.float64, copy=True)
    if values.ndim != 2 or values.shape[1] != 3 or values.shape[0] == 0:
        msg = "positions must have shape (n_ions, 3)"
        raise ValueError(msg)
    values.setflags(write=False)
    return values


def _validate_non_coincident_periodic_sites(
    positions: np.ndarray,
    direct_matrix: np.ndarray,
    *,
    is_orthorhombic: bool,
    tol_bohr: float = _COINCIDENT_SITE_TOL_BOHR,
    reference_direct_matrix: np.ndarray | None = None,
    reference_is_orthorhombic: bool = False,
) -> None:
    """Reject identical or periodic-image-coincident ionic sites in bohr."""

    n_ions = int(positions.shape[0])
    if n_ions < 2:
        return
    if is_orthorhombic:
        lengths = np.diag(direct_matrix)
        fractional = positions / lengths[None, :]
    else:
        fractional = np.linalg.solve(direct_matrix.T, positions.T).T
    ref_direct = (
        None
        if (
            reference_direct_matrix is None
            or np.array_equal(reference_direct_matrix, direct_matrix)
        )
        else reference_direct_matrix
    )
    if ref_direct is None:
        ref_fractional = None
    elif reference_is_orthorhombic:
        ref_lengths = np.diag(ref_direct)
        ref_fractional = positions / ref_lengths[None, :]
    else:
        ref_fractional = np.linalg.solve(ref_direct.T, positions.T).T
    tol2 = float(tol_bohr) * float(tol_bohr)
    for start in range(0, n_ions - 1, _COINCIDENT_PAIR_ROW_BLOCK):
        stop = min(n_ions - 1, start + _COINCIDENT_PAIR_ROW_BLOCK)
        block_frac = fractional[start:stop]
        ref_block_frac = None if ref_fractional is None else ref_fractional[start:stop]
        for j_start in range(start + 1, n_ions, _COINCIDENT_PAIR_ROW_BLOCK):
            j_stop = min(n_ions, j_start + _COINCIDENT_PAIR_ROW_BLOCK)
            upper_mask = None
            if j_start < stop:
                row_idx = np.arange(start, stop)[:, None]
                col_idx = np.arange(j_start, j_stop)[None, :]
                upper_mask = col_idx > row_idx
            delta_frac = block_frac[:, None, :] - fractional[None, j_start:j_stop, :]
            delta_frac -= np.rint(delta_frac)
            diff = delta_frac @ direct_matrix
            dist2 = np.sum(diff * diff, axis=-1)
            if upper_mask is not None:
                dist2 = np.where(upper_mask, dist2, np.inf)
            if np.any(dist2 <= tol2):
                flat_min = int(np.argmin(dist2))
                local_i, local_j = divmod(flat_min, j_stop - j_start)
                ion_i = start + local_i
                ion_j = j_start + local_j
                distance = sqrt(float(dist2[local_i, local_j]))
                msg = (
                    "periodic ionic sites must not coincide modulo the lattice "
                    f"(ions {ion_i} and {ion_j} are separated by {distance:.3e} bohr)"
                )
                raise ValueError(msg)
            if ref_block_frac is not None and ref_direct is not None and ref_fractional is not None:
                ref_delta = ref_block_frac[:, None, :] - ref_fractional[None, j_start:j_stop, :]
                ref_delta -= np.rint(ref_delta)
                ref_diff = ref_delta @ ref_direct
                ref_dist2 = np.sum(ref_diff * ref_diff, axis=-1)
                if upper_mask is not None:
                    ref_dist2 = np.where(upper_mask, ref_dist2, np.inf)
                if np.any(ref_dist2 <= tol2):
                    flat_min = int(np.argmin(ref_dist2))
                    local_i, local_j = divmod(flat_min, j_stop - j_start)
                    ion_i = start + local_i
                    ion_j = j_start + local_j
                    distance = sqrt(float(ref_dist2[local_i, local_j]))
                    msg = (
                        "periodic ionic sites must not coincide modulo the lattice "
                        f"(ions {ion_i} and {ion_j} are separated by {distance:.3e} bohr)"
                    )
                    raise ValueError(msg)


def _cell_matrix_and_orthorhombic(
    cell_lengths: Cell | Sequence[float] | Sequence[Sequence[float]],
) -> tuple[np.ndarray, bool]:
    if isinstance(cell_lengths, Cell):
        return np.asarray(cell_lengths.matrix, dtype=np.float64), cell_lengths.is_orthorhombic
    raw = np.asarray(cell_lengths, dtype=np.float64)
    if raw.shape == (3,) and np.all(np.isfinite(raw)) and np.all(raw > 0.0):
        return np.diag(raw), True
    if raw.shape == (3, 3) and np.all(np.isfinite(raw)) and float(np.linalg.det(raw)) > 0.0:
        off_diagonal = raw - np.diag(np.diag(raw))
        is_ortho = bool(np.all(off_diagonal == 0.0) and np.all(np.diag(raw) > 0.0))
        return np.ascontiguousarray(raw, dtype=np.float64), is_ortho
    cell = Cell(cell_lengths)
    return np.asarray(cell.matrix, dtype=np.float64), cell.is_orthorhombic


@dataclass(frozen=True)
class _EwaldLatticeCache:
    """Cached cell-only real-space half translations and reciprocal vectors."""

    half_real_translations: np.ndarray
    half_real_norm2: np.ndarray
    self_image_energy_factor: float
    self_image_stress_matrix: np.ndarray
    g_vectors: np.ndarray
    g_damping: np.ndarray
    g_stress_factor: np.ndarray


_EWALD_LATTICE_CACHE: OrderedDict[tuple[object, ...], _EwaldLatticeCache] = OrderedDict()


@dataclass(frozen=True)
class _EwaldParameters:
    charge: np.ndarray
    centers: np.ndarray
    wrapped_fractional: np.ndarray
    direct_matrix: np.ndarray
    reciprocal_matrix: np.ndarray
    direct_lengths: np.ndarray
    eta: float
    real_cutoff: float
    reciprocal_cutoff: float
    volume: float
    lattice: _EwaldLatticeCache


def _build_ewald_lattice_cache(
    direct_matrix: np.ndarray,
    reciprocal_matrix: np.ndarray,
    *,
    eta: float,
    real_cutoff: float,
    reciprocal_cutoff: float,
    volume: float,
    is_orthorhombic: bool,
    lengths: np.ndarray,
) -> _EwaldLatticeCache:
    key: tuple[object, ...] = (
        np.ascontiguousarray(direct_matrix, dtype=np.float64).tobytes(),
        float(eta),
        float(real_cutoff),
        float(reciprocal_cutoff),
    )
    cached = _EWALD_LATTICE_CACHE.get(key)
    if cached is not None:
        _EWALD_LATTICE_CACHE.move_to_end(key)
        return cached

    if is_orthorhombic:
        real_max_indices = [
            int(floor(real_cutoff / float(length) + 0.5 + 1.0e-12))
            for length in lengths
        ]
    else:
        reciprocal_norms = np.linalg.norm(reciprocal_matrix, axis=1)
        real_max_indices = [
            int(floor(real_cutoff * float(norm) / (2.0 * pi) + 0.5 + 1.0e-12))
            for norm in reciprocal_norms
        ]
    real_axes = [np.arange(-bound, bound + 1, dtype=np.int64) for bound in real_max_indices]
    real_mesh = np.stack(np.meshgrid(*real_axes, indexing="ij"), axis=-1).reshape(-1, 3)
    half_real_mask = (
        (real_mesh[:, 0] > 0)
        | ((real_mesh[:, 0] == 0) & (real_mesh[:, 1] > 0))
        | ((real_mesh[:, 0] == 0) & (real_mesh[:, 1] == 0) & (real_mesh[:, 2] > 0))
    )
    half_real_indices = real_mesh[half_real_mask].astype(np.float64)
    if half_real_indices.size == 0:
        half_translations = np.empty((0, 3), dtype=np.float64)
        half_norm2 = np.empty((0,), dtype=np.float64)
        self_energy_factor = 0.0
        self_stress_matrix = np.zeros((3, 3), dtype=np.float64)
    else:
        all_translations = half_real_indices @ direct_matrix
        all_norms = np.linalg.norm(all_translations, axis=1)
        half_cell_diagonal = 0.5 * float(
            np.max(np.linalg.norm(_CORNER_SIGNS @ direct_matrix, axis=1))
        )
        keep_translations = all_norms <= real_cutoff + half_cell_diagonal + 1.0e-9
        half_translations = np.ascontiguousarray(
            all_translations[keep_translations],
            dtype=np.float64,
        )
        half_norms = all_norms[keep_translations]
        half_norm2 = np.ascontiguousarray(half_norms * half_norms, dtype=np.float64)

        self_mask = (half_norms > 1.0e-14) & (half_norms <= real_cutoff)
        if np.any(self_mask):
            d_self = half_norms[self_mask]
            t_self = half_translations[self_mask]
            eta_d = eta * d_self
            erfc_d = erfc(eta_d)
            self_energy_factor = float(np.sum(erfc_d / d_self))
            inv_d2 = 1.0 / (d_self * d_self)
            coeff_self = (
                erfc_d * inv_d2 / d_self
                + (2.0 * eta / sqrt(pi)) * np.exp(-(eta_d * eta_d)) * inv_d2
            )
            self_stress_matrix = np.ascontiguousarray(
                ((coeff_self[:, None] * t_self).T @ t_self) / volume,
                dtype=np.float64,
            )
        else:
            self_energy_factor = 0.0
            self_stress_matrix = np.zeros((3, 3), dtype=np.float64)
    half_translations.setflags(write=False)
    half_norm2.setflags(write=False)
    self_stress_matrix.setflags(write=False)

    max_g_indices = np.ceil(reciprocal_cutoff * lengths / (2.0 * pi)).astype(int)
    g_axes = [
        np.arange(-int(bound), int(bound) + 1, dtype=np.int64) for bound in max_g_indices
    ]
    g_mesh = np.stack(np.meshgrid(*g_axes, indexing="ij"), axis=-1).reshape(-1, 3)
    half_g_mask = (
        (g_mesh[:, 0] > 0)
        | ((g_mesh[:, 0] == 0) & (g_mesh[:, 1] > 0))
        | ((g_mesh[:, 0] == 0) & (g_mesh[:, 1] == 0) & (g_mesh[:, 2] > 0))
    )
    half_g_indices = g_mesh[half_g_mask].astype(np.float64)
    if half_g_indices.size == 0:
        g_vectors = np.empty((0, 3), dtype=np.float64)
        g_damping = np.empty((0,), dtype=np.float64)
        g_stress_factor = np.empty((0,), dtype=np.float64)
    else:
        all_vectors = half_g_indices @ reciprocal_matrix
        all_g2 = np.sum(all_vectors * all_vectors, axis=1)
        within_cutoff = np.sqrt(all_g2) <= reciprocal_cutoff
        g_vectors = np.ascontiguousarray(all_vectors[within_cutoff], dtype=np.float64)
        g2 = all_g2[within_cutoff]
        inv_four_eta2 = 1.0 / (4.0 * eta * eta)
        g_damping = np.ascontiguousarray(
            np.exp(-g2 * inv_four_eta2) / g2,
            dtype=np.float64,
        )
        g_stress_factor = np.ascontiguousarray(
            inv_four_eta2 + 1.0 / g2,
            dtype=np.float64,
        )
    g_vectors.setflags(write=False)
    g_damping.setflags(write=False)
    g_stress_factor.setflags(write=False)

    entry = _EwaldLatticeCache(
        half_real_translations=half_translations,
        half_real_norm2=half_norm2,
        self_image_energy_factor=self_energy_factor,
        self_image_stress_matrix=self_stress_matrix,
        g_vectors=g_vectors,
        g_damping=g_damping,
        g_stress_factor=g_stress_factor,
    )
    _EWALD_LATTICE_CACHE[key] = entry
    _EWALD_LATTICE_CACHE.move_to_end(key)
    while len(_EWALD_LATTICE_CACHE) > _EWALD_LATTICE_CACHE_LIMIT:
        _EWALD_LATTICE_CACHE.popitem(last=False)
    return entry


def _validated_ewald_parameters(
    charge: np.ndarray,
    centers: np.ndarray,
    cell_lengths: Cell | Sequence[float] | Sequence[Sequence[float]],
    *,
    eta: float | None,
    tolerance: float,
) -> _EwaldParameters:
    direct, is_orthorhombic = _cell_matrix_and_orthorhombic(cell_lengths)
    if charge.shape != (centers.shape[0],):
        msg = "charges length must match positions"
        raise ValueError(msg)
    if tolerance <= 0.0 or tolerance >= 1.0:
        msg = "tolerance must lie in (0, 1)"
        raise ValueError(msg)
    if is_orthorhombic:
        lengths = np.diag(direct).copy()
        volume = float(lengths[0] * lengths[1] * lengths[2])
        reciprocal = np.diag(2.0 * pi / lengths)
        fractional = centers / lengths[None, :]
        minimum_height = float(np.min(lengths))
    else:
        lengths = np.linalg.norm(direct, axis=1)
        volume = float(np.linalg.det(direct))
        reciprocal = 2.0 * pi * np.linalg.inv(direct).T
        fractional = np.linalg.solve(direct.T, centers.T).T
        face_areas = np.asarray(
            [
                np.linalg.norm(np.cross(direct[1], direct[2])),
                np.linalg.norm(np.cross(direct[2], direct[0])),
                np.linalg.norm(np.cross(direct[0], direct[1])),
            ]
        )
        minimum_height = float(np.min(volume / face_areas))
    wrapped_fractional = fractional - np.floor(fractional)
    wrapped_fractional = np.where(wrapped_fractional >= 1.0, 0.0, wrapped_fractional)
    wrapped_centers = wrapped_fractional @ direct
    wrapped_centers.setflags(write=False)
    wrapped_fractional.setflags(write=False)
    eta_value = float(eta) if eta is not None else 5.0 / minimum_height
    if eta_value <= 0.0:
        msg = "eta must be positive"
        raise ValueError(msg)
    cutoff_factor = sqrt(-np.log(tolerance))
    real_cutoff = cutoff_factor / eta_value
    reciprocal_cutoff = 2.0 * eta_value * cutoff_factor
    lattice = _build_ewald_lattice_cache(
        direct,
        reciprocal,
        eta=eta_value,
        real_cutoff=real_cutoff,
        reciprocal_cutoff=reciprocal_cutoff,
        volume=volume,
        is_orthorhombic=is_orthorhombic,
        lengths=lengths,
    )
    return _EwaldParameters(
        charge=charge,
        centers=wrapped_centers,
        wrapped_fractional=wrapped_fractional,
        direct_matrix=direct,
        reciprocal_matrix=reciprocal,
        direct_lengths=lengths,
        eta=eta_value,
        real_cutoff=real_cutoff,
        reciprocal_cutoff=reciprocal_cutoff,
        volume=volume,
        lattice=lattice,
    )


def _minimum_image_pair_displacements(
    parameters: _EwaldParameters,
    row: int,
    column: int,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build one row-major interval of the strict upper triangle, even within a row."""

    n_ions = len(parameters.centers)
    if not 0 <= row < column < n_ions:
        raise ValueError("invalid Ewald upper-triangle start")
    trailing = n_ions - row - 1
    available = n_ions - column + trailing * (trailing - 1) // 2
    if not 0 < count <= min(_REAL_PAIR_CHUNK_BUDGET, available):
        raise ValueError("invalid Ewald pair block size")
    left = np.empty(count, dtype=np.intp)
    right = np.empty(count, dtype=np.intp)
    offset = 0
    while offset < count:
        take = min(n_ions - column, count - offset)
        left[offset : offset + take] = row
        right[offset : offset + take] = np.arange(column, column + take)
        offset += take
        row += 1
        column = row + 1

    delta = parameters.wrapped_fractional[left] - parameters.wrapped_fractional[right]
    delta -= np.rint(delta)
    vectors = delta @ parameters.direct_matrix
    norm2 = np.sum(vectors * vectors, axis=1)
    if np.any(norm2 <= _COINCIDENT_SITE_TOL_BOHR * _COINCIDENT_SITE_TOL_BOHR):
        idx = int(np.argmin(norm2))
        distance = sqrt(float(norm2[idx]))
        msg = (
            "periodic ionic sites must not coincide modulo the lattice "
            f"(ions {int(left[idx])} and {int(right[idx])} are separated by "
            f"{distance:.3e} bohr)"
        )
        raise ValueError(msg)
    return left, right, vectors, norm2


def _real_image_blocks(
    parameters: _EwaldParameters,
    vectors: np.ndarray,
    norm2: np.ndarray,
    *,
    need_vectors: bool,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    """Yield in-cutoff pair offsets, distances and optional signed image vectors."""

    cutoff2 = parameters.real_cutoff * parameters.real_cutoff
    central = np.flatnonzero((norm2 > 1.0e-28) & (norm2 <= cutoff2))
    if central.size:
        yield central, np.sqrt(norm2[central]), vectors[central] if need_vectors else None
    del central

    # Limit the Cartesian product before forming dot products or masks. The
    # final pair block can use a wider translation slice than the others.
    shifts = parameters.lattice.half_real_translations
    shift_norm2 = parameters.lattice.half_real_norm2
    width = _REAL_PAIR_CHUNK_BUDGET // len(norm2)
    for start in range(0, len(shifts), width):
        stop = start + width
        translations = shifts[start:stop]
        twice_dot = vectors @ translations.T
        twice_dot *= 2.0
        base = norm2[:, None] + shift_norm2[None, start:stop]
        for sign in (1.0, -1.0):
            dist2 = base + twice_dot if sign > 0 else base - twice_dot
            pair, image = np.nonzero((dist2 > 1.0e-28) & (dist2 <= cutoff2))
            if pair.size:
                distances = np.sqrt(dist2[pair, image])
                displacement = None
                if need_vectors:
                    displacement = vectors[pair] + sign * translations[image]
                yield pair, distances, displacement
                del distances, displacement
            del dist2, pair, image
        del twice_dot, base


def _ewald_real_pairs(
    parameters: _EwaldParameters,
    *,
    forces: np.ndarray | None = None,
    stress: np.ndarray | None = None,
    force_direction: np.ndarray | None = None,
) -> float:
    """Sum distinct-pair energy or add the requested derivatives to their outputs."""

    n_ions = len(parameters.centers)
    remaining = n_ions * (n_ions - 1) // 2
    # Reserve room for a useful translation block even when the lattice
    # alone exceeds the budget. A zero-shift-only sum can use the whole tile.
    budget = _REAL_PAIR_CHUNK_BUDGET
    shift_count = len(parameters.lattice.half_real_translations)
    pair_limit = budget // max(1, min(shift_count, isqrt(budget)))
    eta = parameters.eta
    eta_coeff = 2.0 * eta / sqrt(pi)
    derivative = forces is not None or stress is not None
    energy = 0.0
    row, column = 0, 1
    while remaining:
        count = min(remaining, pair_limit)
        left, right, vectors, norm2 = _minimum_image_pair_displacements(
            parameters, row, column, count
        )
        products = parameters.charge[left] * parameters.charge[right]
        for pair, distances, displacement in _real_image_blocks(
            parameters, vectors, norm2, need_vectors=derivative
        ):
            eta_d = eta * distances
            if displacement is None:
                energy += float(np.sum(products[pair] * erfc(eta_d) / distances))
            else:
                inv_d2 = 1.0 / (distances * distances)
                coeff = products[pair] * (
                    erfc(eta_d) * inv_d2 / distances
                    + eta_coeff * np.exp(-(eta_d * eta_d)) * inv_d2
                )
                pair_forces = coeff[:, None] * displacement
                if force_direction is not None:
                    # Differentiate f(r) r along the relative ionic displacement.
                    du = force_direction[left[pair]] - force_direction[right[pair]]
                    radial = np.sum(du * displacement, axis=1) * inv_d2
                    gaussian = products[pair] * eta_coeff * np.exp(-(eta_d * eta_d))
                    change = -(3 * coeff + 2 * eta**2 * gaussian) * radial
                    pair_forces = coeff[:, None] * du + change[:, None] * displacement
                    del du, radial, gaussian, change
                if forces is not None:
                    # Scatter repeated ions without a full-length bincount for each tile.
                    np.add.at(forces, left[pair], pair_forces)
                    np.subtract.at(forces, right[pair], pair_forces)
                if stress is not None:
                    stress += (pair_forces.T @ displacement) / parameters.volume
                del inv_d2, coeff, pair_forces
            del pair, distances, displacement, eta_d

        remaining -= count
        row, column = int(left[-1]), int(right[-1]) + 1
        if column == n_ions:
            row += 1
            column = row + 1
        # Drop all tile references before constructing the next block.
        del left, right, vectors, norm2, products
    return energy


def _ewald_real_energy(parameters: _EwaldParameters) -> float:
    charge = parameters.charge
    self_images = float(np.dot(charge, charge)) * parameters.lattice.self_image_energy_factor
    return self_images + _ewald_real_pairs(parameters)


def _ewald_reciprocal_energy(parameters: _EwaldParameters) -> float:
    g_vectors = parameters.lattice.g_vectors
    g_damping = parameters.lattice.g_damping
    n_g = int(g_vectors.shape[0])
    if n_g == 0:
        return 0.0
    centers = parameters.centers
    charge = parameters.charge
    chunk_g = max(1, _RECIPROCAL_PHASE_CHUNK_BUDGET // max(1, int(centers.shape[0])))
    energy = 0.0
    for start in range(0, n_g, chunk_g):
        end = start + chunk_g
        gv = g_vectors[start:end]
        gd = g_damping[start:end]
        phases = centers @ gv.T
        s_real = charge @ np.cos(phases)
        s_imag = -(charge @ np.sin(phases))
        s_abs2 = s_real * s_real + s_imag * s_imag
        energy += float(np.dot(gd, s_abs2))
    return energy * (4.0 * pi / parameters.volume)


def _ewald_real_forces(parameters: _EwaldParameters) -> np.ndarray:
    forces = np.zeros_like(parameters.centers)
    _ewald_real_pairs(parameters, forces=forces)
    return forces


def _add_ewald_reciprocal_forces(
    parameters: _EwaldParameters,
    forces: np.ndarray,
    *,
    force_direction: np.ndarray | None = None,
) -> np.ndarray:
    g_vectors = parameters.lattice.g_vectors
    g_damping = parameters.lattice.g_damping
    n_g = int(g_vectors.shape[0])
    if n_g == 0:
        return forces
    centers = parameters.centers
    charge = parameters.charge
    chunk_g = max(1, _RECIPROCAL_PHASE_CHUNK_BUDGET // max(1, int(centers.shape[0])))
    accum = np.zeros_like(centers)
    for start in range(0, n_g, chunk_g):
        end = start + chunk_g
        gv = g_vectors[start:end]
        gd = g_damping[start:end]
        phases = centers @ gv.T
        cos_p = np.cos(phases)
        sin_p = np.sin(phases)
        s_real = charge @ cos_p
        s_imag = -(charge @ sin_p)
        w_imag = gd * s_imag
        w_real = gd * s_real
        if force_direction is None:
            accum += cos_p @ (w_imag[:, None] * gv) + sin_p @ (w_real[:, None] * gv)
        else:
            # Both the observation point and the source structure factor move.
            dphase = force_direction @ gv.T
            dcos = -sin_p * dphase
            dsin = cos_p * dphase
            accum += dcos @ (w_imag[:, None] * gv) + dsin @ (w_real[:, None] * gv)
            accum += sin_p @ ((gd * (charge @ dcos))[:, None] * gv)
            accum -= cos_p @ ((gd * (charge @ dsin))[:, None] * gv)
            del dphase, dcos, dsin
    forces += (8.0 * pi / parameters.volume) * charge[:, None] * accum
    return forces


def _ewald_analytic_forces(parameters: _EwaldParameters) -> np.ndarray:
    forces = _ewald_real_forces(parameters)
    return _add_ewald_reciprocal_forces(parameters, forces)


def _ewald_response_bytes(cell: Cell, count: int) -> int:
    """Bound the lattice and directional tiles for the default Ewald split."""
    direct = np.asarray(cell.matrix, dtype=np.float64)
    lengths = np.linalg.norm(direct, axis=1)
    inverse_height = max(np.linalg.norm(np.linalg.inv(direct), axis=0))
    g_bound = 10 * inverse_height * sqrt(-np.log(1e-10)) / (2 * pi)
    mesh = prod(2 * ceil(g_bound * side) + 1 for side in lengths)
    # The real cutoff is smaller than the minimum height. Each distinct
    # pair can therefore enter at most 27 translations. Only half of the
    # reciprocal mesh survives inversion, even before the spherical cut.
    real = min(_REAL_PAIR_CHUNK_BUDGET, 27 * count * (count - 1) // 2)
    reciprocal = min(_RECIPROCAL_PHASE_CHUNK_BUDGET, count * (mesh // 2))
    return 192 * mesh + max(256 * real, 80 * reciprocal) + 512 * count


def _ewald_force_response(
    charges: Sequence[float], positions: np.ndarray, cell: Cell, direction: np.ndarray
) -> np.ndarray:
    """Differentiate fixed-cell Ewald forces, keeping the same image convention."""
    parameters = _validated_ewald_parameters(
        np.asarray(charges, dtype=np.float64), positions, cell, eta=None, tolerance=1e-10
    )
    response = np.zeros_like(parameters.centers)
    _ewald_real_pairs(parameters, forces=response, force_direction=direction)
    return _add_ewald_reciprocal_forces(parameters, response, force_direction=direction)


def _ewald_analytic_stress(parameters: _EwaldParameters) -> np.ndarray:
    centers = parameters.centers
    charge = parameters.charge
    n_ions = int(centers.shape[0])
    volume = parameters.volume
    eta = parameters.eta
    stress = float(np.dot(charge, charge)) * parameters.lattice.self_image_stress_matrix
    _ewald_real_pairs(parameters, stress=stress)

    g_vectors = parameters.lattice.g_vectors
    g_damping = parameters.lattice.g_damping
    g_stress_factor = parameters.lattice.g_stress_factor
    n_g = int(g_vectors.shape[0])
    reciprocal_diagonal = 0.0
    if n_g > 0:
        chunk_g = max(1, _RECIPROCAL_PHASE_CHUNK_BUDGET // max(1, n_ions))
        for start in range(0, n_g, chunk_g):
            end = start + chunk_g
            gv = g_vectors[start:end]
            gd = g_damping[start:end]
            gsf = g_stress_factor[start:end]
            phases = centers @ gv.T
            s_real = charge @ np.cos(phases)
            s_imag = -(charge @ np.sin(phases))
            s_abs2 = s_real * s_real + s_imag * s_imag
            energy_g = (4.0 * pi / volume) * gd * s_abs2
            reciprocal_diagonal += float(np.sum(energy_g)) / volume
            stress_weights = (2.0 / volume) * energy_g * gsf
            stress -= (stress_weights[:, None] * gv).T @ gv

    stress += reciprocal_diagonal * np.eye(3)
    background = -(
        pi
        * float(np.sum(charge)) ** 2
        / (2.0 * eta * eta * volume)
    )
    stress += background / volume * np.eye(3)
    return 0.5 * (stress + stress.T)


def _ewald_finite_difference_forces(
    charges: Sequence[float],
    centers: np.ndarray,
    cell_lengths: Cell | Sequence[float] | Sequence[Sequence[float]],
    *,
    displacement: float,
    eta: float | None,
    tolerance: float,
) -> np.ndarray:
    forces = np.zeros_like(centers)
    for ion_index in range(centers.shape[0]):
        for axis in range(3):
            plus = centers.copy()
            minus = centers.copy()
            plus[ion_index, axis] += displacement
            minus[ion_index, axis] -= displacement
            e_plus = periodic_ewald_energy(
                charges,
                plus,
                cell_lengths,
                eta=eta,
                tolerance=tolerance,
            )
            e_minus = periodic_ewald_energy(
                charges,
                minus,
                cell_lengths,
                eta=eta,
                tolerance=tolerance,
            )
            forces[ion_index, axis] = -(e_plus - e_minus) / (2.0 * displacement)
    return forces


def periodic_ewald_energy(
    charges: Sequence[float],
    positions: Sequence[Sequence[float]],
    cell_lengths: Cell | Sequence[float] | Sequence[Sequence[float]],
    *,
    eta: float | None = None,
    tolerance: float = 1e-10,
) -> float:
    """Return periodic point-charge Ewald energy with neutralizing background.

    Args:
        charges: Point charges in atomic units.
        positions: Cartesian positions in bohr.
        cell_lengths: A periodic `Cell`, three orthorhombic lengths, or a full
            row-vector cell matrix in bohr.
        eta: Optional Ewald splitting parameter in inverse bohr. Defaults to a
            cell-scaled value.
        tolerance: Real/reciprocal truncation target. Defaults to ``1e-10``.

    Returns:
        Ewald energy in Hartree.
    """

    charge = np.asarray(charges, dtype=np.float64)
    parameters = _validated_ewald_parameters(
        charge,
        _positions(positions),
        cell_lengths,
        eta=eta,
        tolerance=tolerance,
    )
    real_energy = _ewald_real_energy(parameters)
    reciprocal_energy = _ewald_reciprocal_energy(parameters)
    self_energy = -parameters.eta / sqrt(pi) * float(np.sum(charge * charge))
    total_charge = float(np.sum(charge))
    background = -pi * total_charge * total_charge / (2.0 * parameters.eta**2 * parameters.volume)
    return float(real_energy + reciprocal_energy + self_energy + background)


def periodic_ewald_forces(
    charges: Sequence[float],
    positions: Sequence[Sequence[float]],
    cell_lengths: Cell | Sequence[float] | Sequence[Sequence[float]],
    *,
    displacement: float = 1e-4,
    eta: float | None = None,
    tolerance: float = 1e-10,
    method: str = "analytic",
) -> np.ndarray:
    """Return forces for the periodic Ewald ion-ion energy.

    Args:
        charges: Point charges in atomic units.
        positions: Cartesian positions in bohr.
        cell_lengths: A periodic `Cell`, three orthorhombic lengths, or a full
            row-vector cell matrix in bohr.
        displacement: Central-difference step used only when
            ``method="finite_difference"``. Defaults to ``1e-4``.
        eta: Optional Ewald splitting parameter. Defaults to a cell-scaled value.
        tolerance: Ewald truncation target. Defaults to ``1e-10``.
        method: ``"analytic"`` or the validation-only
            ``"finite_difference"``. Defaults to ``"analytic"``.

    Returns:
        Force array with shape ``(n_ions, 3)`` in Hartree/bohr.
    """

    if displacement <= 0.0:
        msg = "displacement must be positive"
        raise ValueError(msg)
    if method not in {"analytic", "finite_difference"}:
        msg = "method must be 'analytic' or 'finite_difference'"
        raise ValueError(msg)
    centers = _positions(positions)
    if method == "finite_difference":
        direct, is_orthorhombic = _cell_matrix_and_orthorhombic(cell_lengths)
        _validate_non_coincident_periodic_sites(
            centers,
            direct,
            is_orthorhombic=is_orthorhombic,
        )
        return _ewald_finite_difference_forces(
            charges,
            centers,
            cell_lengths,
            displacement=displacement,
            eta=eta,
            tolerance=tolerance,
        )
    parameters = _validated_ewald_parameters(
        np.asarray(charges, dtype=np.float64),
        centers,
        cell_lengths,
        eta=eta,
        tolerance=tolerance,
    )
    return _ewald_analytic_forces(parameters)


def periodic_ewald_stress(
    charges: Sequence[float],
    positions: Sequence[Sequence[float]],
    cell_lengths: Cell | Sequence[float] | Sequence[Sequence[float]],
    *,
    eta: float | None = None,
    tolerance: float = 1e-10,
) -> np.ndarray:
    """Return compression-positive periodic Ewald stress.

    Args:
        charges: Point charges in atomic units.
        positions: Cartesian positions in bohr.
        cell_lengths: Periodic cell in bohr.
        eta: Optional Ewald splitting parameter in inverse bohr.
        tolerance: Real/reciprocal truncation target.

    Returns:
        Symmetric stress tensor in Hartree/bohr cubed.
    """

    parameters = _validated_ewald_parameters(
        np.asarray(charges, dtype=np.float64),
        _positions(positions),
        cell_lengths,
        eta=eta,
        tolerance=tolerance,
    )
    return _ewald_analytic_stress(parameters)
