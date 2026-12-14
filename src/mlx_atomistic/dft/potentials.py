"""Toy DFT potentials and energy helpers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from math import pi

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import as_mx_array
from mlx_atomistic.dft.density import density_from_orbitals, normalize_orbitals
from mlx_atomistic.dft.fft import fft3, ifft3
from mlx_atomistic.dft.grids import RealSpaceGrid, ReciprocalGrid
from mlx_atomistic.dft.xc import (
    DiracExchange,
    ExchangeCorrelationFunctional,
    LDAExchangeCorrelation,
)

_RECIPROCAL_DATA_CACHE_LIMIT = 8


@dataclass(frozen=True)
class _CachedReciprocalData:
    """Cached reciprocal descriptor and precomputed FFT operator arrays."""

    reciprocal: ReciprocalGrid
    vectors_axis_first: mx.array
    i_vectors_axis_first: mx.array
    hartree_kernel: mx.array


_RECIPROCAL_DATA_CACHE: OrderedDict[tuple[object, ...], _CachedReciprocalData] = (
    OrderedDict()
)


def _reciprocal_data_cache_key(grid: RealSpaceGrid) -> tuple[object, ...]:
    matrix = np.asarray(grid.cell.matrix, dtype=np.float64)
    return (
        grid.shape,
        matrix.tobytes(),
        str(mx.default_device()),
    )


def _cached_reciprocal_data(grid: RealSpaceGrid) -> _CachedReciprocalData:
    """Return cached reciprocal-space descriptors and FFT multipliers for a grid."""

    key = _reciprocal_data_cache_key(grid)
    cached = _RECIPROCAL_DATA_CACHE.get(key)
    if cached is not None:
        _RECIPROCAL_DATA_CACHE.move_to_end(key)
        return cached
    reciprocal = ReciprocalGrid.from_real_space(grid)
    vectors_axis_first = mx.transpose(reciprocal.vectors, (3, 0, 1, 2))
    i_vectors_axis_first = mx.array(1j, dtype=mx.complex64) * vectors_axis_first
    safe_g2 = mx.where(reciprocal.zero_mask, mx.ones_like(reciprocal.g2), reciprocal.g2)
    hartree_kernel = mx.where(
        reciprocal.zero_mask,
        mx.zeros_like(reciprocal.g2),
        mx.array(4.0 * pi, dtype=mx.float32) / safe_g2,
    )
    mx.eval(
        reciprocal.vectors,
        reciprocal.g2,
        reciprocal.zero_mask,
        vectors_axis_first,
        i_vectors_axis_first,
        hartree_kernel,
    )
    entry = _CachedReciprocalData(
        reciprocal=reciprocal,
        vectors_axis_first=vectors_axis_first,
        i_vectors_axis_first=i_vectors_axis_first,
        hartree_kernel=hartree_kernel,
    )
    _RECIPROCAL_DATA_CACHE[key] = entry
    _RECIPROCAL_DATA_CACHE.move_to_end(key)
    while len(_RECIPROCAL_DATA_CACHE) > _RECIPROCAL_DATA_CACHE_LIMIT:
        _RECIPROCAL_DATA_CACHE.popitem(last=False)
    return entry


def _cached_reciprocal_grid(grid: RealSpaceGrid) -> ReciprocalGrid:
    """Return a cached `ReciprocalGrid` for one periodic real-space grid."""

    return _cached_reciprocal_data(grid).reciprocal


@dataclass(frozen=True)
class LocalGaussianPseudopotential:
    """Simple periodic local Gaussian pseudopotential for toy SCF examples."""

    centers: mx.array
    amplitudes: mx.array
    widths: mx.array

    def __init__(
        self,
        centers: Sequence[Sequence[float]],
        amplitudes: Sequence[float] | float,
        widths: Sequence[float] | float,
    ):
        centers_np = np.array(centers, dtype=np.float32)
        if centers_np.ndim != 2 or centers_np.shape[1] != 3:
            msg = "centers must have shape (n_centers, 3)"
            raise ValueError(msg)
        n_centers = centers_np.shape[0]
        amplitudes_np = np.broadcast_to(np.array(amplitudes, dtype=np.float32), (n_centers,))
        widths_np = np.broadcast_to(np.array(widths, dtype=np.float32), (n_centers,))
        if np.any(widths_np <= 0.0):
            msg = "Gaussian widths must be positive"
            raise ValueError(msg)
        object.__setattr__(self, "centers", as_mx_array(centers_np))
        object.__setattr__(self, "amplitudes", as_mx_array(amplitudes_np))
        object.__setattr__(self, "widths", as_mx_array(widths_np))

    def field(self, grid: RealSpaceGrid) -> mx.array:
        """Evaluate the local potential on a real-space grid.

        Args:
            grid: Real-space grid to sample the potential on.

        Returns:
            The summed Gaussian local potential on the grid, shape ``grid.shape``.
        """

        coordinates = grid.coordinates()
        potential = mx.zeros(grid.shape, dtype=mx.float32)
        for index in range(int(self.centers.shape[0])):
            center = self.centers[index]
            width = self.widths[index]
            amplitude = self.amplitudes[index]
            displacement = grid.cell.minimum_image(coordinates - center)
            r2 = mx.sum(displacement * displacement, axis=-1)
            potential = potential + amplitude * mx.exp(-0.5 * r2 / (width * width))
        return potential

    __call__ = field


def hartree_potential(density: mx.array, grid: RealSpaceGrid) -> mx.array:
    """Solve the periodic Hartree potential for ``ρ`` with the ``G = 0`` term removed.

    Args:
        density: Electron density ``ρ`` on the grid, shape ``grid.shape``.
        grid: Real-space grid defining the FFT mesh.

    Returns:
        The real-space Hartree potential ``V_H``, shape ``grid.shape`` (the
            ``G = 0`` term is dropped against a neutralizing background).
    """

    cached = _cached_reciprocal_data(grid)
    field = density if isinstance(density, mx.array) else mx.array(density)
    density_g = mx.fft.fftn(field, axes=(-3, -2, -1))
    potential_g = density_g * cached.hartree_kernel
    return mx.real(mx.fft.ifftn(potential_g, axes=(-3, -2, -1)))


def lda_exchange_energy_potential(
    density: mx.array,
    grid: RealSpaceGrid | None = None,
    *,
    density_floor: float = 1e-12,
) -> tuple[mx.array, mx.array]:
    """Return Dirac LDA exchange energy and potential for an unpolarized density.

    Args:
        density: Electron density ``ρ`` on the grid, shape ``grid.shape``.
        grid: Real-space grid providing the integration weight ``dv``; ``None`` uses
            unit weight. Defaults to ``None``.
        density_floor: Lower clamp on the density for numerical stability.
            Defaults to ``1e-12``.

    Returns:
        An ``(energy, potential)`` tuple: the scalar exchange energy and the
            exchange potential on the grid.
    """

    result = DiracExchange().evaluate(density, grid, density_floor=density_floor)
    return result.total_energy, result.potential


def apply_kinetic(orbital: mx.array, grid: RealSpaceGrid) -> mx.array:
    """Apply the plane-wave kinetic operator ``-1/2 ∇²`` to one orbital.

    Args:
        orbital: A single real-space orbital, shape ``grid.shape``.
        grid: Real-space grid defining the FFT mesh.

    Returns:
        The kinetic operator applied to the orbital (real part), shape ``grid.shape``.
    """

    reciprocal = _cached_reciprocal_grid(grid)
    return mx.real(ifft3(0.5 * reciprocal.g2 * fft3(orbital)))


def kinetic_energy(
    orbitals: mx.array,
    grid: RealSpaceGrid,
    *,
    occupations: Sequence[float],
) -> mx.array:
    """Return the occupied one-particle kinetic energy.

    Args:
        orbitals: Real-space orbital(s); a single orbital of shape ``grid.shape`` or a
            stack ``(n_orbitals, *grid.shape)``.
        grid: Real-space grid; its ``dv`` weights the integral.
        occupations: Per-orbital occupation numbers.

    Returns:
        The scalar occupied kinetic energy ``Σᵢ fᵢ ⟨ψᵢ|T|ψᵢ⟩``.
    """

    stack = mx.array(orbitals)
    if stack.shape == grid.shape:
        stack = mx.reshape(stack, (1, *grid.shape))
    energy = mx.array(0.0, dtype=mx.float32)
    for index, occupation in enumerate(occupations):
        applied = apply_kinetic(stack[index], grid)
        expectation = mx.real(mx.sum(mx.conjugate(stack[index]) * applied))
        energy = energy + float(occupation) * expectation * grid.dv
    return energy


def energy_decomposition(
    orbitals: mx.array,
    density: mx.array,
    local_potential: mx.array,
    grid: RealSpaceGrid,
    *,
    occupations: Sequence[float],
    density_floor: float = 1e-12,
    xc_functional: ExchangeCorrelationFunctional | None = None,
) -> dict[str, mx.array]:
    """Return core toy-DFT energy terms.

    Args:
        orbitals: Real-space occupied orbital(s).
        density: Electron density ``ρ`` on the grid, shape ``grid.shape``.
        local_potential: External local potential on the grid, shape ``grid.shape``.
        grid: Real-space grid; its ``dv`` weights the integrals.
        occupations: Per-orbital occupation numbers.
        density_floor: Lower clamp on the density for XC stability. Defaults to ``1e-12``.
        xc_functional: Exchange-correlation functional; ``None`` uses
            `DiracExchange`. Defaults to ``None``.

    Returns:
        A dict of energy terms — ``kinetic``, ``local``, ``hartree``, ``xc``,
            ``total`` (plus ``exchange``/``correlation`` when the functional exposes them).
    """

    xc_functional = DiracExchange() if xc_functional is None else xc_functional
    v_hartree = hartree_potential(density, grid)
    xc = xc_functional.evaluate(density, grid, density_floor=density_floor)
    kinetic = kinetic_energy(orbitals, grid, occupations=occupations)
    local = mx.sum(density * local_potential) * grid.dv
    hartree = 0.5 * mx.sum(density * v_hartree) * grid.dv
    total = kinetic + local + hartree + xc.total_energy
    terms = {
        "kinetic": kinetic,
        "local": local,
        "hartree": hartree,
        "xc": xc.total_energy,
        "total": total,
    }
    if isinstance(xc_functional, LDAExchangeCorrelation):
        terms["exchange"] = xc_functional.exchange.evaluate(
            density,
            grid,
            density_floor=density_floor,
        ).total_energy
        terms["correlation"] = xc_functional.correlation.evaluate(
            density,
            grid,
            density_floor=density_floor,
        ).total_energy
    else:
        terms["exchange"] = xc.total_energy
    return terms


def electron_count(density: mx.array, grid: RealSpaceGrid) -> mx.array:
    """Integrate a density over the real-space grid.

    Args:
        density: Electron density ``ρ`` on the grid, shape ``grid.shape``.
        grid: Real-space grid; its ``dv`` weights the integral.

    Returns:
        The scalar integrated electron count ``∫ρ dr``.
    """

    return mx.sum(density) * grid.dv


def density_from_normalized_orbitals(
    orbitals: mx.array,
    grid: RealSpaceGrid,
    *,
    occupations: Sequence[float],
) -> mx.array:
    """Build a density after normalizing orbitals.

    Args:
        orbitals: Real-space orbital stack ``(n_orbitals, *grid.shape)``.
        grid: Real-space grid defining the FFT mesh.
        occupations: Per-orbital occupation numbers.

    Returns:
        The electron density ``ρ = Σᵢ fᵢ |ψᵢ|²`` on the grid, shape ``grid.shape``.
    """

    normalized = normalize_orbitals(orbitals, grid)
    return density_from_orbitals(normalized, grid, occupations=occupations)


def local_pseudopotential_forces(
    density: mx.array,
    grid: RealSpaceGrid,
    pseudopotential: LocalGaussianPseudopotential,
) -> mx.array:
    """Return Hellmann-Feynman forces on local Gaussian centers.

    The local energy is ``∫ρ(r)V_loc(r; R_I)dr``. This computes
    ``-∂E/∂R_I`` for the Gaussian center coordinates.

    Args:
        density: Electron density ``ρ`` on the grid, shape ``grid.shape``.
        grid: Real-space grid; its ``dv`` weights the integral.
        pseudopotential: The `LocalGaussianPseudopotential` whose centers feel
            the force.

    Returns:
        The force on each Gaussian center, shape ``(n_centers, 3)``.
    """

    coordinates = grid.coordinates()
    rho = mx.array(density)
    forces = []
    for index in range(int(pseudopotential.centers.shape[0])):
        center = pseudopotential.centers[index]
        width = pseudopotential.widths[index]
        amplitude = pseudopotential.amplitudes[index]
        displacement = grid.cell.minimum_image(coordinates - center)
        r2 = mx.sum(displacement * displacement, axis=-1)
        center_field = amplitude * mx.exp(-0.5 * r2 / (width * width))
        derivative = center_field[..., None] * displacement / (width * width)
        force = -mx.sum(rho[..., None] * derivative, axis=(0, 1, 2)) * grid.dv
        forces.append(force)
    return mx.stack(forces, axis=0)
