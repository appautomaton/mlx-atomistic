"""Shared validation and geometry for periodic pseudopotential operators."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint
from mlx_atomistic.dft.pseudopotentials import (
    PseudopotentialData,
    PseudopotentialFormat,
)

if TYPE_CHECKING:
    from mlx_atomistic.dft.grids import RealSpaceGrid
    from mlx_atomistic.dft.plane_wave import PlaneWaveBasis

_LOCAL_FORCE_ION_CHUNK_SIZE = 16


def _periodic_positions(positions: Sequence[Sequence[float]]) -> np.ndarray:
    values = np.array(positions, dtype=np.float64, copy=True)
    if values.ndim != 2 or values.shape[1] != 3 or values.shape[0] == 0:
        raise ValueError("positions must have shape (n_ions, 3)")
    if not np.isfinite(values).all():
        raise ValueError("positions must contain only finite values")
    values.setflags(write=False)
    return values


def _periodic_pseudopotentials(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    ion_count: int,
    *,
    expected_format: PseudopotentialFormat,
) -> tuple[PseudopotentialData, ...]:
    if isinstance(pseudopotential, PseudopotentialData):
        values = (pseudopotential,) * ion_count
    else:
        values = tuple(pseudopotential)
        if len(values) != ion_count:
            raise ValueError("pseudopotentials length must match the ion count")
    if any(not isinstance(value, PseudopotentialData) for value in values):
        raise TypeError("pseudopotentials must contain PseudopotentialData values")
    if any(value.format != expected_format for value in values):
        raise ValueError(
            f"periodic operator requires {expected_format.value.upper()} pseudopotentials"
        )
    return values


def _local_species(
    per_ion: Sequence[PseudopotentialData],
) -> dict[str, tuple[PseudopotentialData, list[int]]]:
    """Group by content, hashing repeated references only once per call."""
    fingerprints: dict[int, str] = {}
    grouped: dict[str, tuple[PseudopotentialData, list[int]]] = {}
    for index, pseudo in enumerate(per_ion):
        if id(pseudo) not in fingerprints:
            fingerprints[id(pseudo)] = _pseudopotential_fingerprint(pseudo)
        key = fingerprints[id(pseudo)]
        if key not in grouped:
            grouped[key] = (pseudo, [])
        grouped[key][1].append(index)
    return grouped


def _local_workspace_bytes(
    grid: RealSpaceGrid,
    per_ion: Sequence[PseudopotentialData],
    *,
    forces: bool = False,
    cache_species: bool = False,
    include_splines: bool = True,
) -> int:
    """Bound one local operator, including host phase and MLX contraction scratch."""
    groups = _local_species(per_ion)
    width = min(_LOCAL_FORCE_ION_CHUNK_SIZE, max(len(ids) for _, ids in groups.values()))
    if forces:
        # Density FFT and vector products, host and device G, form factor and
        # radial evaluation. Each pending species can hold a separate kernel.
        pending = min(_LOCAL_FORCE_ION_CHUNK_SIZE, len(per_ion))
        base = 288 + 32 * min(pending, len(groups))
        # float64 dots, complex128 phases, complex64 cast. Allow both an MLX
        # input and a packed copy for all pending rows across species.
        per_point = base + 32 * width + 16 * pending
    else:
        # G, G², local form factor, complex accumulator and product, two
        # complex128 reduction grids, and an 8 + 16 byte phase slab per row.
        # The form-factor evaluation and inverse FFT use separate scratch.
        per_point = max(192, 128 + 24 * width)
        if cache_species:
            per_point += 8 * len(groups)
    # Allow the ion index and coordinate copies, force rows and final stack.
    required = per_point * grid.size + 128 * len(per_ion)
    if include_splines and per_ion[0].format == PseudopotentialFormat.UPF:
        # A cold table or a larger q domain can also rebuild cached channels.
        from mlx_atomistic.dft.periodic_upf import _upf_spline_workspace_bytes

        persistent, scratch = _upf_spline_workspace_bytes(
            tuple(pseudo for pseudo, _ in groups.values()),
            cell_matrix=np.asarray(grid.cell.matrix, dtype=np.float64),
            grid_shape=grid.shape,
            need_core=True,
        )
        required += persistent + scratch
    return required


def _fill_ion_phases(
    chunk_centers: np.ndarray,
    vectors_flat: np.ndarray,
    phase_real: np.ndarray,
    phase_complex: np.ndarray,
) -> np.ndarray:
    """Fill exp(-i G . R) in float64 before any narrowing for MLX."""
    width = int(chunk_centers.shape[0])
    real_view = phase_real[:width]
    complex_view = phase_complex[:width]
    np.matmul(chunk_centers, vectors_flat.T, out=real_view)
    np.cos(real_view, out=complex_view.real)
    np.sin(real_view, out=complex_view.imag)
    np.negative(complex_view.imag, out=complex_view.imag)
    return complex_view


def _periodic_structure_factor(
    vectors: np.ndarray,
    positions: np.ndarray,
    *,
    buffers: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Sum one species in complex128 using at most one slab of phase values."""
    if not len(positions):
        return np.zeros(vectors.shape[:-1], dtype=np.complex128)
    flat = vectors.reshape(-1, vectors.shape[-1])
    if buffers is None:
        width = min(len(positions), _LOCAL_FORCE_ION_CHUNK_SIZE)
        buffers = _phase_buffers(width, len(flat))
    real, complex_values = buffers
    total = np.zeros(len(flat), dtype=np.complex128)
    subtotal = np.empty_like(total)
    width = min(len(real), _LOCAL_FORCE_ION_CHUNK_SIZE)
    for start in range(0, len(positions), width):
        slab = _fill_ion_phases(positions[start : start + width], flat, real, complex_values)
        np.sum(slab, axis=0, out=subtotal)
        total += subtotal
    return total.reshape(vectors.shape[:-1])


def _phase_buffers(width: int, n_grid: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.empty((width, n_grid), dtype=np.float64),
        np.empty((width, n_grid), dtype=np.complex128),
    )


def _local_force_sum(
    density: mx.array,
    basis: PlaneWaveBasis,
    centers: np.ndarray,
    per_ion: Sequence[PseudopotentialData],
    form_factor: Callable[[PseudopotentialData, np.ndarray], np.ndarray],
) -> mx.array:
    """Materialize bounded groups of force rows before retaining them in ion order."""
    density_array = mx.real(mx.array(density)).astype(mx.float32)
    if density_array.shape != basis.grid.shape:
        raise ValueError("density shape must match the periodic FFT grid")
    finite = mx.all(mx.isfinite(density_array))
    mx.eval(finite)
    if not bool(finite):
        raise ValueError("density must contain only finite values")

    vectors = np.asarray(basis.reciprocal_vectors, dtype=np.float64)
    flat = vectors.reshape(-1, 3)
    density_fft = mx.conjugate(mx.fft.fftn(density_array))
    density_vec = (
        density_fft[..., None]
        * mx.array(1j, dtype=mx.complex64)
        * mx.array(vectors.astype(np.float32))
        * basis.grid.dv
    )
    groups = _local_species(per_ion)
    width = min(_LOCAL_FORCE_ION_CHUNK_SIZE, max(len(ids) for _, ids in groups.values()))
    buffers = _phase_buffers(width, len(flat))
    rows: list[mx.array | None] = [None] * len(centers)
    pending: list[mx.array] = []
    pending_ions = 0
    for pseudo, indices in groups.values():
        single = form_factor(pseudo, vectors)
        kernel = mx.reshape(density_vec * mx.array(single.astype(np.float32))[..., None], (-1, 3))
        for start in range(0, len(indices), width):
            chunk = indices[start : start + width]
            if pending_ions + len(chunk) > _LOCAL_FORCE_ION_CHUNK_SIZE:
                # Slicing a lazy product retains the whole phase matrix. Evaluate
                # the products together, even for many singleton species.
                mx.eval(*pending)
                pending.clear()
                pending_ions = 0
            slab = _fill_ion_phases(centers[chunk], flat, *buffers)
            product = mx.real(mx.matmul(mx.array(slab.astype(np.complex64)), kernel))
            pending.append(product)
            pending_ions += len(chunk)
            for row, ion in enumerate(chunk):
                rows[ion] = product[row]
    result = mx.stack([row for row in rows if row is not None], axis=0).astype(mx.float32)
    mx.eval(result)
    return result
