"""CHARMM-specific molecular mechanics force-term primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi

import mlx.core as mx
import numpy as np

from mlx_atomistic._dihedral_geometry import (
    _signed_dihedral_angle as _signed_dihedral_angle,
)
from mlx_atomistic._dihedral_geometry import (
    dihedral_angles_internal,
)
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.nonbonded import (
    _ALL_PAIRS_PAIR_HINT,
    DEFAULT_DENSE_MEMORY_BUDGET_BYTES,
)

_NBFIX_BUDGET_HINT = (
    "CHARMMNBFIXPairOverridePotential requires full-system evaluation. "
    "Raise memory_budget_bytes, or pass nbfix_pairs directly to "
    "NonbondedPotential to use a neighbor manager or explicit pairs."
)


def _zero_energy(positions: mx.array) -> mx.array:
    return mx.sum(positions[:, 0] * 0.0)


def _norm(vector: mx.array) -> mx.array:
    return mx.sqrt(mx.maximum(mx.sum(vector * vector, axis=-1), 1e-12))


def _cross(a: mx.array, b: mx.array) -> mx.array:
    return mx.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _parameter_array(value, *, count: int, name: str) -> mx.array:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        array = np.full((count,), float(array), dtype=np.float32)
    if array.shape != (count,):
        msg = f"{name} must be scalar or have shape ({count},)"
        raise ValueError(msg)
    return as_mx_array(array)


def _finite_parameter_array(value, *, count: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        array = np.full((count,), float(array), dtype=np.float32)
    if array.shape != (count,):
        msg = f"{name} must be scalar or have shape ({count},)"
        raise ValueError(msg)
    if not np.all(np.isfinite(array)):
        msg = f"{name} values must be finite"
        raise ValueError(msg)
    return array


def _index_array(value, *, width: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.int32)
    if array.size == 0:
        array = np.empty((0, width), dtype=np.int32)
    if array.ndim != 2 or array.shape[1] != width:
        msg = f"{name} must have shape (n, {width})"
        raise ValueError(msg)
    if np.any(array < 0):
        msg = f"{name} atom indices must be non-negative"
        raise ValueError(msg)
    return array


def _pair_array(value, *, name: str) -> np.ndarray:
    pairs = _index_array(value, width=2, name=name)
    seen: set[tuple[int, int]] = set()
    for left, right in pairs.tolist():
        if left == right:
            msg = f"{name} must not contain self pairs"
            raise ValueError(msg)
        pair = (min(int(left), int(right)), max(int(left), int(right)))
        if pair in seen:
            msg = f"{name} must not contain duplicate pairs"
            raise ValueError(msg)
        seen.add(pair)
    return pairs


def _all_pairs(count: int) -> mx.array:
    if count < 2:
        return mx.array(np.empty((0, 2), dtype=np.int32), dtype=mx.int32)
    pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
    return mx.array(pairs, dtype=mx.int32)


def _dihedral_angles(
    positions: mx.array,
    atoms: mx.array,
    cell: Cell | None,
) -> mx.array:
    return dihedral_angles_internal(positions, atoms, cell)


def _periodic_spline_derivatives(values: np.ndarray, *, axis: int) -> np.ndarray:
    size = values.shape[axis]
    spacing = 2.0 * np.pi / size
    matrix = np.zeros((size, size), dtype=np.float64)
    row = np.arange(size)
    matrix[row, row] = 4.0
    matrix[row, (row - 1) % size] = 1.0
    matrix[row, (row + 1) % size] = 1.0
    moved = np.moveaxis(np.asarray(values, dtype=np.float64), axis, 0)
    flat = moved.reshape((size, -1))
    right = 6.0 * (
        np.roll(flat, -1, axis=0) - 2.0 * flat + np.roll(flat, 1, axis=0)
    ) / (spacing * spacing)
    second = np.linalg.solve(matrix, right)
    derivative = (
        (np.roll(flat, -1, axis=0) - flat) / spacing
        - spacing * (2.0 * second + np.roll(second, -1, axis=0)) / 6.0
    )
    return np.moveaxis(derivative.reshape(moved.shape), 0, axis)


def _periodic_bicubic_coefficients(grids: np.ndarray) -> np.ndarray:
    transform = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [-3.0, 3.0, -2.0, -1.0],
            [2.0, -2.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    map_count, size, _ = grids.shape
    spacing = 2.0 * np.pi / size
    coefficients = np.empty((map_count, size, size, 4, 4), dtype=np.float32)
    for map_index, grid in enumerate(np.asarray(grids, dtype=np.float64)):
        derivative_phi = _periodic_spline_derivatives(grid, axis=0)
        derivative_psi = _periodic_spline_derivatives(grid, axis=1)
        derivative_cross = _periodic_spline_derivatives(derivative_psi, axis=0)
        for phi_index in range(size):
            next_phi = (phi_index + 1) % size
            for psi_index in range(size):
                next_psi = (psi_index + 1) % size
                values = np.asarray(
                    [
                        [
                            grid[phi_index, psi_index],
                            grid[phi_index, next_psi],
                            derivative_psi[phi_index, psi_index] * spacing,
                            derivative_psi[phi_index, next_psi] * spacing,
                        ],
                        [
                            grid[next_phi, psi_index],
                            grid[next_phi, next_psi],
                            derivative_psi[next_phi, psi_index] * spacing,
                            derivative_psi[next_phi, next_psi] * spacing,
                        ],
                        [
                            derivative_phi[phi_index, psi_index] * spacing,
                            derivative_phi[phi_index, next_psi] * spacing,
                            derivative_cross[phi_index, psi_index] * spacing * spacing,
                            derivative_cross[phi_index, next_psi] * spacing * spacing,
                        ],
                        [
                            derivative_phi[next_phi, psi_index] * spacing,
                            derivative_phi[next_phi, next_psi] * spacing,
                            derivative_cross[next_phi, psi_index] * spacing * spacing,
                            derivative_cross[next_phi, next_psi] * spacing * spacing,
                        ],
                    ]
                )
                coefficients[map_index, phi_index, psi_index] = (
                    transform @ values @ transform.T
                )
    return coefficients


def _periodic_cubic_grid_values(
    coefficients: mx.array,
    map_indices: mx.array,
    phi: mx.array,
    psi: mx.array,
) -> mx.array:
    size = int(coefficients.shape[1])
    scale = size / (2.0 * pi)
    phi_scaled = -phi * scale
    psi_scaled = -psi * scale
    phi_scaled = phi_scaled - mx.floor(phi_scaled / size) * size
    psi_scaled = psi_scaled - mx.floor(psi_scaled / size) * size
    phi_floor = mx.stop_gradient(mx.floor(phi_scaled))
    psi_floor = mx.stop_gradient(mx.floor(psi_scaled))
    patch = coefficients[
        map_indices,
        phi_floor.astype(mx.int32) % size,
        psi_floor.astype(mx.int32) % size,
    ]
    phi_t = phi_scaled - phi_floor
    psi_t = psi_scaled - psi_floor
    phi_powers = mx.stack(
        [mx.ones_like(phi_t), phi_t, phi_t * phi_t, phi_t**3],
        axis=-1,
    )
    psi_powers = mx.stack(
        [mx.ones_like(psi_t), psi_t, psi_t * psi_t, psi_t**3],
        axis=-1,
    )
    return mx.sum(
        patch * phi_powers[:, :, None] * psi_powers[:, None, :],
        axis=(1, 2),
    )


@dataclass(frozen=True)
class CHARMMUreyBradleyPotential:
    """CHARMM Urey-Bradley 1-3 distance term for angle triplets."""

    _neighbor_tile_diagnostic_policy = "ignore"
    _force_profile_route = "urey_bradley"

    urey_bradley_terms: object
    k: object
    distance: object
    name: str = "urey_bradley"
    supports_virial: bool = True

    def __post_init__(self) -> None:
        terms = _index_array(self.urey_bradley_terms, width=3, name="urey_bradley_terms")
        count = terms.shape[0]
        k = _finite_parameter_array(self.k, count=count, name="k")
        distance = _finite_parameter_array(self.distance, count=count, name="distance")
        if np.any(k < 0.0):
            msg = "k values must be non-negative"
            raise ValueError(msg)
        if np.any(distance <= 0.0):
            msg = "distance values must be positive"
            raise ValueError(msg)
        object.__setattr__(self, "urey_bradley_terms", mx.array(terms, dtype=mx.int32))
        object.__setattr__(self, "k", as_mx_array(k))
        object.__setattr__(self, "distance", as_mx_array(distance))

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the CHARMM Urey-Bradley 1-3 energy ``0.5 * sum(k * (r13 - r0)**2)``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.

        Returns:
            Total Urey-Bradley energy as a scalar array.
        """

        positions = as_mx_array(positions)
        if self.urey_bradley_terms.shape[0] == 0:
            return _zero_energy(positions)
        i = self.urey_bradley_terms[:, 0]
        k = self.urey_bradley_terms[:, 2]
        displacement = positions[i] - positions[k]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        distance = _norm(displacement)
        delta = distance - self.distance
        return 0.5 * mx.sum(self.k * delta * delta)

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the Urey-Bradley energy and per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Accepted for interface uniformity and ignored; the term uses its
                stored index list. Defaults to ``None``.

        Returns:
            An ``(energy, forces)`` tuple: scalar energy and per-atom forces of shape
                ``(n_atoms, 3)``.
        """

        del pairs
        positions = as_mx_array(positions)
        if self.urey_bradley_terms.shape[0] == 0:
            return _zero_energy(positions), mx.zeros_like(positions)
        i = self.urey_bradley_terms[:, 0]
        k = self.urey_bradley_terms[:, 2]
        displacement = positions[i] - positions[k]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        distance = _norm(displacement)
        delta = distance - self.distance
        energy = 0.5 * mx.sum(self.k * delta * delta)
        scalar = -self.k * delta / distance
        pair_forces = scalar[:, None] * displacement
        forces = mx.zeros_like(positions).at[i].add(pair_forces).at[k].add(-pair_forces)
        return energy, forces


@dataclass(frozen=True)
class CHARMMCMAPPotential:
    """CHARMM CMAP correction with periodic natural bicubic interpolation."""

    _neighbor_tile_diagnostic_policy = "ignore"
    _force_profile_route = "charmm_cmap"

    charmm_cmap_terms: object
    cmap_grids: object
    cmap_indices: object | None = None
    name: str = "charmm_cmap_terms"
    supports_virial: bool = True
    _coefficients: mx.array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        terms = _index_array(self.charmm_cmap_terms, width=8, name="charmm_cmap_terms")
        grids = np.asarray(self.cmap_grids, dtype=np.float32)
        if grids.ndim == 2:
            grids = grids[None, :, :]
        if grids.ndim != 3 or grids.shape[1] != grids.shape[2]:
            msg = "cmap_grids must have shape (n_maps, grid, grid) or (grid, grid)"
            raise ValueError(msg)
        if grids.shape[1] < 4:
            msg = "cmap_grids must use at least a 4x4 periodic grid"
            raise ValueError(msg)
        if not np.all(np.isfinite(grids)):
            msg = "cmap_grids must be finite"
            raise ValueError(msg)
        if self.cmap_indices is None:
            indices = np.zeros((terms.shape[0],), dtype=np.int32)
        else:
            indices = np.asarray(self.cmap_indices, dtype=np.int32)
        if indices.shape != (terms.shape[0],):
            msg = f"cmap_indices must have shape ({terms.shape[0]},)"
            raise ValueError(msg)
        if np.any(indices < 0) or np.any(indices >= grids.shape[0]):
            msg = "cmap_indices contain map indices outside cmap_grids"
            raise ValueError(msg)

        object.__setattr__(self, "charmm_cmap_terms", mx.array(terms, dtype=mx.int32))
        object.__setattr__(self, "cmap_grids", as_mx_array(grids))
        object.__setattr__(self, "cmap_indices", mx.array(indices, dtype=mx.int32))
        object.__setattr__(
            self,
            "_coefficients",
            as_mx_array(_periodic_bicubic_coefficients(grids)),
        )

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the CHARMM CMAP two-dihedral correction energy.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.

        Returns:
            Total CMAP energy as a scalar array.
        """

        positions = as_mx_array(positions)
        if self.charmm_cmap_terms.shape[0] == 0:
            return _zero_energy(positions)
        phi = _dihedral_angles(positions, self.charmm_cmap_terms[:, :4], cell)
        psi = _dihedral_angles(positions, self.charmm_cmap_terms[:, 4:], cell)
        return mx.sum(
            _periodic_cubic_grid_values(
                self._coefficients,
                self.cmap_indices,
                phi,
                psi,
            )
        )

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the CMAP energy and per-atom forces (forces via autodiff).

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Accepted for interface uniformity and ignored; the term uses its
                stored index list. Defaults to ``None``.

        Returns:
            An ``(energy, forces)`` tuple: scalar energy and per-atom forces of shape
                ``(n_atoms, 3)``.
        """

        del pairs
        positions = as_mx_array(positions)
        if self.charmm_cmap_terms.shape[0] == 0:
            return _zero_energy(positions), mx.zeros_like(positions)

        def energy_fn(current_positions: mx.array) -> mx.array:
            return self.potential_energy(current_positions, cell)

        energy = energy_fn(positions)
        forces = -mx.grad(energy_fn)(positions)
        return energy, forces


@dataclass(frozen=True)
class CHARMMForceSwitchNonbondedPotential:
    """CHARMM LJ force-switch nonbonded primitive."""

    sigma: object
    epsilon: object
    charges: object
    cutoff: float
    switch_distance: float
    coulomb_constant: float = 1.0
    lj_shift: bool = False
    coulomb_shift: bool = False
    topology: object | None = None
    lj_one_four_scale: float = 1.0
    coulomb_one_four_scale: float = 1.0
    exception_pairs: object = ()
    exception_charge_products: object | None = None
    exception_sigma: object | None = None
    exception_epsilon: object | None = None
    backend: str = "auto"
    tile_size: int = 512
    memory_budget_bytes: int | None = None
    name: str = "charmm_force_switch_nonbonded"
    supports_virial: bool = True
    _atom_count: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        sigma = as_mx_array(self.sigma)
        epsilon = as_mx_array(self.epsilon)
        charges = as_mx_array(self.charges)
        sigma_np = np.asarray(sigma)
        epsilon_np = np.asarray(epsilon)
        charges_np = np.asarray(charges)
        if sigma.ndim != 1 or epsilon.ndim != 1 or charges.ndim != 1:
            msg = "sigma, epsilon, and charges must have shape (n_atoms,)"
            raise ValueError(msg)
        if sigma.shape != epsilon.shape or sigma.shape != charges.shape:
            msg = "sigma, epsilon, and charges must have matching shapes"
            raise ValueError(msg)
        if not np.all(np.isfinite(sigma_np)) or np.any(sigma_np <= 0.0):
            msg = "sigma values must be finite and positive"
            raise ValueError(msg)
        if not np.all(np.isfinite(epsilon_np)) or np.any(epsilon_np < 0.0):
            msg = "epsilon values must be finite and non-negative"
            raise ValueError(msg)
        if not np.all(np.isfinite(charges_np)):
            msg = "charges values must be finite"
            raise ValueError(msg)
        if not np.isfinite(self.coulomb_constant):
            msg = "coulomb_constant must be finite"
            raise ValueError(msg)
        if not np.isfinite(self.cutoff) or self.cutoff <= 0.0:
            msg = "cutoff must be positive"
            raise ValueError(msg)
        if (
            not np.isfinite(self.switch_distance)
            or self.switch_distance <= 0.0
            or self.switch_distance >= self.cutoff
        ):
            msg = "switch_distance must be positive and smaller than cutoff"
            raise ValueError(msg)
        if self.lj_shift:
            msg = "CHARMM force-switch LJ is already zero at cutoff and does not support lj_shift"
            raise ValueError(msg)
        has_exception_pairs = np.asarray(self.exception_pairs, dtype=np.int32).size > 0
        if (
            self.topology is not None
            or self.lj_one_four_scale != 1.0
            or self.coulomb_one_four_scale != 1.0
            or has_exception_pairs
            or self.exception_charge_products is not None
            or self.exception_sigma is not None
            or self.exception_epsilon is not None
        ):
            msg = (
                "CHARMM force-switch primitive does not yet support "
                "topology or exception overrides"
            )
            raise ValueError(msg)
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "epsilon", epsilon)
        object.__setattr__(self, "charges", charges)
        object.__setattr__(self, "_atom_count", int(sigma.shape[0]))

    @property
    def required_neighbor_cutoff(self) -> float:
        """Return the interaction radius that a neighbor list must cover."""

        return float(self.cutoff)

    def _pairs(self, pairs: mx.array | None) -> mx.array:
        if pairs is None:
            return _all_pairs(self._atom_count)
        pair_array = _pair_array(pairs, name="pairs")
        if pair_array.size and np.any(pair_array >= self._atom_count):
            msg = "pairs contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)
        return mx.array(pair_array, dtype=mx.int32)

    def _component_energies_for_pairs(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array,
    ) -> dict[str, mx.array]:
        if pairs.shape[0] == 0:
            zero = _zero_energy(positions)
            return {"lj": zero, "coulomb": zero}
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = (r2 > 0.0) & (r2 < self.cutoff * self.cutoff)
        safe_r2 = mx.where(pair_mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)

        sigma_ij = 0.5 * (self.sigma[i] + self.sigma[j])
        epsilon_ij = mx.sqrt(self.epsilon[i] * self.epsilon[j])
        inv_r = 1.0 / distance
        inv_r3 = inv_r * inv_r * inv_r
        inv_r6 = inv_r3 * inv_r3
        sigma6 = sigma_ij**6
        sigma12 = sigma6 * sigma6
        c12 = 4.0 * epsilon_ij * sigma12
        c6 = 4.0 * epsilon_ij * sigma6

        rc = self.cutoff
        ri = self.switch_distance
        rc3 = rc**3
        rc6 = rc3 * rc3
        ri3 = ri**3
        ri6 = ri3 * ri3
        rc3_inv = 1.0 / rc3
        rc6_inv = 1.0 / rc6
        ri3_inv = 1.0 / ri3
        ri6_inv = 1.0 / ri6

        inner_lj = c12 * (inv_r6 * inv_r6 - ri6_inv * rc6_inv) - c6 * (
            inv_r6 - ri3_inv * rc3_inv
        )
        switched_lj = c12 * rc6 / (rc6 - ri6) * (inv_r6 - rc6_inv) ** 2 - c6 * rc3 / (
            rc3 - ri3
        ) * (inv_r3 - rc3_inv) ** 2
        lj_pair_energy = mx.where(distance <= ri, inner_lj, switched_lj)
        lj_pair_energy = mx.where(pair_mask, lj_pair_energy, 0.0)

        qij = self.charges[i] * self.charges[j]
        coulomb_pair_energy = self.coulomb_constant * qij / distance
        if self.coulomb_shift:
            coulomb_pair_energy = coulomb_pair_energy - self.coulomb_constant * qij / self.cutoff
        coulomb_pair_energy = mx.where(pair_mask, coulomb_pair_energy, 0.0)
        return {"lj": mx.sum(lj_pair_energy), "coulomb": mx.sum(coulomb_pair_energy)}

    def _components_and_forces_for_pairs(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array,
    ) -> tuple[dict[str, mx.array], mx.array]:
        if pairs.shape[0] == 0:
            zero = _zero_energy(positions)
            return {"lj": zero, "coulomb": zero}, mx.zeros_like(positions)
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = (r2 > 0.0) & (r2 < self.cutoff * self.cutoff)
        safe_r2 = mx.where(pair_mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)

        sigma_ij = 0.5 * (self.sigma[i] + self.sigma[j])
        epsilon_ij = mx.sqrt(self.epsilon[i] * self.epsilon[j])
        inv_r = 1.0 / distance
        inv_r2 = 1.0 / safe_r2
        inv_r3 = inv_r * inv_r * inv_r
        inv_r6 = inv_r3 * inv_r3
        sigma6 = sigma_ij**6
        sigma12 = sigma6 * sigma6
        c12 = 4.0 * epsilon_ij * sigma12
        c6 = 4.0 * epsilon_ij * sigma6

        rc = self.cutoff
        ri = self.switch_distance
        rc3 = rc**3
        rc6 = rc3 * rc3
        ri3 = ri**3
        ri6 = ri3 * ri3
        rc3_inv = 1.0 / rc3
        rc6_inv = 1.0 / rc6
        ri3_inv = 1.0 / ri3
        ri6_inv = 1.0 / ri6

        inner_lj = c12 * (inv_r6 * inv_r6 - ri6_inv * rc6_inv) - c6 * (
            inv_r6 - ri3_inv * rc3_inv
        )
        switched_lj = c12 * rc6 / (rc6 - ri6) * (inv_r6 - rc6_inv) ** 2 - c6 * rc3 / (
            rc3 - ri3
        ) * (inv_r3 - rc3_inv) ** 2
        use_inner = distance <= ri
        lj_pair_energy = mx.where(use_inner, inner_lj, switched_lj)
        lj_pair_energy = mx.where(pair_mask, lj_pair_energy, 0.0)

        inner_lj_scalar = 12.0 * c12 * inv_r6 * inv_r6 * inv_r2 - 6.0 * c6 * inv_r6 * inv_r2
        switched_lj_scalar = (
            12.0 * c12 * rc6 / (rc6 - ri6) * (inv_r6 - rc6_inv) * inv_r6 * inv_r2
            - 6.0 * c6 * rc3 / (rc3 - ri3) * (inv_r3 - rc3_inv) * inv_r3 * inv_r2
        )
        lj_scalar = mx.where(use_inner, inner_lj_scalar, switched_lj_scalar)

        qij = self.charges[i] * self.charges[j]
        coulomb_pair_energy = self.coulomb_constant * qij / distance
        if self.coulomb_shift:
            coulomb_pair_energy = coulomb_pair_energy - self.coulomb_constant * qij / self.cutoff
        coulomb_pair_energy = mx.where(pair_mask, coulomb_pair_energy, 0.0)
        coulomb_scalar = self.coulomb_constant * qij / (safe_r2 * distance)

        scalar = mx.where(pair_mask, lj_scalar + coulomb_scalar, 0.0)
        pair_forces = scalar[:, None] * displacement
        forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
        return {"lj": mx.sum(lj_pair_energy), "coulomb": mx.sum(coulomb_pair_energy)}, forces

    def potential_energy(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> mx.array:
        """Return the force-switched LJ and Coulomb energy.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Optional explicit atom-pair list, shape ``(n_pairs, 2)``; ``None``
                evaluates all unique pairs. Defaults to ``None``.

        Returns:
            Total force-switched nonbonded energy as a scalar array.
        """

        positions = as_mx_array(positions)
        pair_array = self._pairs(pairs)
        components = self._component_energies_for_pairs(positions, cell, pair_array)
        return components["lj"] + components["coulomb"]

    def component_energies(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> dict[str, mx.array]:
        """Return separate LJ and Coulomb force-switched energy components.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Optional explicit atom-pair list, shape ``(n_pairs, 2)``; ``None``
                evaluates all unique pairs. Defaults to ``None``.

        Returns:
            A dict of named energy components (e.g. ``"lj"``, ``"coulomb"``).
        """

        positions = as_mx_array(positions)
        return self._component_energies_for_pairs(positions, cell, self._pairs(pairs))

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the force-switched LJ and Coulomb energy and per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Optional explicit atom-pair list, shape ``(n_pairs, 2)``; ``None``
                evaluates all unique pairs. Defaults to ``None``.

        Returns:
            An ``(energy, forces)`` tuple: scalar energy and per-atom forces of shape
                ``(n_atoms, 3)``.
        """

        positions = as_mx_array(positions)
        pair_array = self._pairs(pairs)
        components, forces = self._components_and_forces_for_pairs(positions, cell, pair_array)
        energy = components["lj"] + components["coulomb"]
        return energy, forces

    def energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        """Return energy, forces, and LJ/Coulomb components in one pass.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Optional explicit atom-pair list, shape ``(n_pairs, 2)``; ``None``
                evaluates all unique pairs. Defaults to ``None``.

        Returns:
            An ``(energy, forces, components)`` tuple.
        """

        positions = as_mx_array(positions)
        pair_array = self._pairs(pairs)
        components, forces = self._components_and_forces_for_pairs(positions, cell, pair_array)
        energy = components["lj"] + components["coulomb"]
        return energy, forces, components


@dataclass(frozen=True)
class CHARMMNBFIXPairOverridePotential:
    """CHARMM NBFIX-style explicit-pair LJ override layered over regular nonbonded terms.

    ``memory_budget_bytes`` bounds the wrapped ``NonbondedPotential`` workspace
    and defaults to ``DEFAULT_DENSE_MEMORY_BUDGET_BYTES``.
    """

    sigma: object
    epsilon: object
    charges: object
    nbfix_pairs: object
    nbfix_sigma: object
    nbfix_epsilon: object
    coulomb_constant: float = 1.0
    cutoff: float | None = 2.5
    switch_distance: float | None = None
    lj_shift: bool = False
    coulomb_shift: bool = False
    backend: str = "auto"
    memory_budget_bytes: int | None = DEFAULT_DENSE_MEMORY_BUDGET_BYTES
    name: str = "nbfix_pair_overrides"
    supports_virial: bool = True
    potential: object = field(init=False, repr=False)
    _pairs_np: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        sigma = as_mx_array(self.sigma)
        epsilon = as_mx_array(self.epsilon)
        charges = as_mx_array(self.charges)
        if sigma.ndim != 1 or epsilon.ndim != 1 or charges.ndim != 1:
            msg = "sigma, epsilon, and charges must have shape (n_atoms,)"
            raise ValueError(msg)
        if sigma.shape != epsilon.shape or sigma.shape != charges.shape:
            msg = "sigma, epsilon, and charges must have matching shapes"
            raise ValueError(msg)
        sigma_np = np.asarray(sigma)
        epsilon_np = np.asarray(epsilon)
        charges_np = np.asarray(charges)
        if not np.all(np.isfinite(sigma_np)) or np.any(sigma_np <= 0.0):
            msg = "sigma values must be finite and positive"
            raise ValueError(msg)
        if not np.all(np.isfinite(epsilon_np)) or np.any(epsilon_np < 0.0):
            msg = "epsilon values must be finite and non-negative"
            raise ValueError(msg)
        if not np.all(np.isfinite(charges_np)):
            msg = "charges values must be finite"
            raise ValueError(msg)
        if not np.isfinite(self.coulomb_constant):
            msg = "coulomb_constant must be finite"
            raise ValueError(msg)
        if self.cutoff is not None and (not np.isfinite(self.cutoff) or self.cutoff <= 0.0):
            msg = "cutoff must be positive"
            raise ValueError(msg)
        if self.switch_distance is not None:
            if self.cutoff is None:
                msg = "switch_distance requires a cutoff"
                raise ValueError(msg)
            if (
                not np.isfinite(self.switch_distance)
                or self.switch_distance < 0.0
                or self.switch_distance >= self.cutoff
            ):
                msg = "switch_distance must be non-negative and smaller than cutoff"
                raise ValueError(msg)
        pairs = _pair_array(self.nbfix_pairs, name="nbfix_pairs")
        if pairs.size and np.any(pairs >= sigma.shape[0]):
            msg = "nbfix_pairs contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)
        pair_count = pairs.shape[0]
        nbfix_sigma = _parameter_array(self.nbfix_sigma, count=pair_count, name="nbfix_sigma")
        nbfix_epsilon = _parameter_array(self.nbfix_epsilon, count=pair_count, name="nbfix_epsilon")
        nbfix_sigma_np = np.asarray(nbfix_sigma)
        nbfix_epsilon_np = np.asarray(nbfix_epsilon)
        if bool(np.any(~np.isfinite(nbfix_sigma_np))) or bool(np.any(nbfix_sigma_np <= 0.0)):
            msg = "nbfix_sigma values must be finite and positive"
            raise ValueError(msg)
        if bool(np.any(~np.isfinite(nbfix_epsilon_np))) or bool(np.any(nbfix_epsilon_np < 0.0)):
            msg = "nbfix_epsilon values must be finite and non-negative"
            raise ValueError(msg)

        from mlx_atomistic.forcefields import NonbondedPotential

        potential = NonbondedPotential(
            sigma=sigma,
            epsilon=epsilon,
            charges=charges,
            coulomb_constant=self.coulomb_constant,
            cutoff=self.cutoff,
            lj_shift=self.lj_shift,
            coulomb_shift=self.coulomb_shift,
            switch_distance=self.switch_distance,
            backend=self.backend,
            memory_budget_bytes=self.memory_budget_bytes,
        )
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "epsilon", epsilon)
        object.__setattr__(self, "charges", charges)
        object.__setattr__(self, "nbfix_pairs", mx.array(pairs, dtype=mx.int32))
        object.__setattr__(self, "nbfix_sigma", nbfix_sigma)
        object.__setattr__(self, "nbfix_epsilon", nbfix_epsilon)
        object.__setattr__(self, "memory_budget_bytes", potential.memory_budget_bytes)
        object.__setattr__(self, "potential", potential)
        object.__setattr__(self, "_pairs_np", pairs)

    def _rewrite_budget_error(self, error: MemoryError) -> MemoryError:
        message = str(error)
        if _ALL_PAIRS_PAIR_HINT not in message:
            return error
        return MemoryError(message.replace(_ALL_PAIRS_PAIR_HINT, _NBFIX_BUDGET_HINT))

    def _all_pairs_forecast_bytes(
        self,
        n_atoms: int,
        *,
        cell: Cell | None,
        pairs_provided: bool,
    ) -> int:
        """Return the wrapped all-pairs workspace forecast, or refuse pair lists."""

        if pairs_provided:
            msg = "CHARMM NBFIX pair overrides require full-system nonbonded evaluation"
            raise ValueError(msg)
        try:
            return self.potential._all_pairs_forecast_bytes(
                n_atoms,
                cell=cell,
                pairs_provided=False,
            )
        except MemoryError as error:
            rewritten = self._rewrite_budget_error(error)
            if rewritten is error:
                raise
            raise rewritten from None

    def _switch(self, distance: mx.array) -> tuple[mx.array, mx.array]:
        if self.switch_distance is None or self.cutoff is None:
            return mx.ones_like(distance), mx.zeros_like(distance)
        width = self.cutoff - self.switch_distance
        x = mx.clip((distance - self.switch_distance) / width, 0.0, 1.0)
        smooth = 10.0 * x**3 - 15.0 * x**4 + 6.0 * x**5
        return 1.0 - smooth, mx.zeros_like(distance)

    def _lj_energy_for_parameters(
        self,
        positions: mx.array,
        cell: Cell | None,
        sigma: mx.array,
        epsilon: mx.array,
    ) -> mx.array:
        if self.nbfix_pairs.shape[0] == 0:
            return _zero_energy(positions)
        i = self.nbfix_pairs[:, 0]
        j = self.nbfix_pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        mask = r2 > 0.0
        if self.cutoff is not None:
            mask = mask & (r2 < self.cutoff * self.cutoff)
        safe_r2 = mx.where(mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)
        sigma2_over_r2 = (sigma * sigma) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        pair_energy = 4.0 * epsilon * (inv_r12 - inv_r6)
        if self.lj_shift and self.cutoff is not None:
            sigma2_over_rc2 = (sigma * sigma) / (self.cutoff * self.cutoff)
            inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
            inv_rc12 = inv_rc6 * inv_rc6
            pair_energy = pair_energy - 4.0 * epsilon * (inv_rc12 - inv_rc6)
        switch, _ = self._switch(distance)
        pair_energy = mx.where(mask, pair_energy * switch, 0.0)
        return mx.sum(pair_energy)

    def _correction_energy(self, positions: mx.array, cell: Cell | None) -> mx.array:
        if self.nbfix_pairs.shape[0] == 0:
            return _zero_energy(positions)
        i = self.nbfix_pairs[:, 0]
        j = self.nbfix_pairs[:, 1]
        mixed_sigma = 0.5 * (self.sigma[i] + self.sigma[j])
        mixed_epsilon = mx.sqrt(self.epsilon[i] * self.epsilon[j])
        override = self._lj_energy_for_parameters(
            positions,
            cell,
            self.nbfix_sigma,
            self.nbfix_epsilon,
        )
        regular = self._lj_energy_for_parameters(positions, cell, mixed_sigma, mixed_epsilon)
        return override - regular

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the base nonbonded energy plus the NBFIX explicit-pair LJ correction.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell. When given, distances use the minimum-image
                convention. Defaults to ``None``.

        Returns:
            Total NBFIX-corrected nonbonded energy as a scalar array.
        """

        positions = as_mx_array(positions)
        try:
            base_energy, _ = self.potential.energy_forces(positions, cell=cell)
        except MemoryError as error:
            rewritten = self._rewrite_budget_error(error)
            if rewritten is error:
                raise
            raise rewritten from None
        return base_energy + self._correction_energy(positions, cell)

    def component_energies(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> dict[str, mx.array]:
        """Return nonbonded components with the NBFIX LJ correction folded into the LJ term.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell. When given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Must be ``None`` because NBFIX overrides require full-system
                evaluation. Defaults to ``None``.

        Returns:
            A dict of named energy components (e.g. ``"lj"``, ``"coulomb"``).

        Raises:
            ValueError: If ``pairs`` is not ``None``.
        """

        if pairs is not None:
            msg = "CHARMM NBFIX pair overrides require full-system nonbonded evaluation"
            raise ValueError(msg)
        try:
            components = dict(
                self.potential.component_energies(positions, cell=cell, pairs=pairs)
            )
        except MemoryError as error:
            rewritten = self._rewrite_budget_error(error)
            if rewritten is error:
                raise
            raise rewritten from None
        components["nbfix_lj_correction"] = self._correction_energy(as_mx_array(positions), cell)
        components["lj"] = components["lj"] + components["nbfix_lj_correction"]
        return components

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the NBFIX-corrected nonbonded energy and per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell. When given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Must be ``None`` because NBFIX overrides require full-system
                evaluation. Defaults to ``None``.

        Returns:
            An ``(energy, forces)`` tuple: scalar energy and per-atom forces of shape
                ``(n_atoms, 3)``.

        Raises:
            ValueError: If ``pairs`` is not ``None``.
        """

        if pairs is not None:
            msg = "CHARMM NBFIX pair overrides require full-system nonbonded evaluation"
            raise ValueError(msg)
        positions = as_mx_array(positions)
        try:
            base_energy, base_forces = self.potential.energy_forces(positions, cell=cell)
        except MemoryError as error:
            rewritten = self._rewrite_budget_error(error)
            if rewritten is error:
                raise
            raise rewritten from None

        def correction_fn(current_positions: mx.array) -> mx.array:
            return self._correction_energy(current_positions, cell)

        correction_energy = correction_fn(positions)
        correction_forces = -mx.grad(correction_fn)(positions)
        return base_energy + correction_energy, base_forces + correction_forces


__all__ = [
    "CHARMMCMAPPotential",
    "CHARMMForceSwitchNonbondedPotential",
    "CHARMMNBFIXPairOverridePotential",
    "CHARMMUreyBradleyPotential",
]
