"""Molecular mechanics force terms."""

from __future__ import annotations

import builtins
from dataclasses import dataclass, field, replace
from types import NotImplementedType

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._dihedral_geometry import (
    dihedral_forces_from_d_energy_d_phi_internal,
    dihedral_geometry,
)
from mlx_atomistic._energy_sum import EnergySum
from mlx_atomistic._nonbonded_state import (
    _left_pair_csr as _build_left_pair_csr,
)
from mlx_atomistic._nonbonded_state import (
    _NonbondedConstructionSpec,
    _prepare_nonbonded_state,
)
from mlx_atomistic.charmm_terms import (
    CHARMMCMAPPotential as CHARMMCMAPPotential,
)
from mlx_atomistic.charmm_terms import (
    CHARMMForceSwitchNonbondedPotential as CHARMMForceSwitchNonbondedPotential,
)
from mlx_atomistic.charmm_terms import (
    CHARMMNBFIXPairOverridePotential as CHARMMNBFIXPairOverridePotential,
)
from mlx_atomistic.charmm_terms import (
    CHARMMUreyBradleyPotential as CHARMMUreyBradleyPotential,
)
from mlx_atomistic.core import Cell, _matmul_3x3, as_mx_array
from mlx_atomistic.custom_force import (
    CustomForcePotential as CustomForcePotential,
)
from mlx_atomistic.gbsa import GBSAForcePotential as GBSAForcePotential
from mlx_atomistic.interaction_engine import (
    _DeviceFusedHalfSchedule32,
    _fused_half32_direct_energy_forces,
    _fused_half32_direct_force_only,
)
from mlx_atomistic.metal_kernels import (
    _fused_bonded_force_only_prepared,
    _prepared_parameterized_pme_direct_force_only,
    _sum_atom_vectors,
    _tile_parameterized_pme_direct_force_only,
    aligned_topology_lj_scales,
    fused_parameterized_lj_forces,
    fused_parameterized_pme_direct_components,
    fused_parameterized_pme_direct_components_virial,
    fused_parameterized_pme_direct_force_only,
    fused_pme_cutoff_correction_virial,
    fused_sparse_pme_correction_forces,
    tile_topology_lj_masks,
)
from mlx_atomistic.neighbors import (
    _MLX_MD_CACHE_POLICY_ACTIVE,
    NeighborBlocks,
    NeighborTiles,
    _uses_metal_device,
    build_neighbor_list,
)
from mlx_atomistic.nonbonded import (
    _ALL_PAIRS_PAIR_HINT,
    DEFAULT_DENSE_MEMORY_BUDGET_BYTES,
    EwaldReferenceConfig,
    ForceScopeReport,
    NonbondedBackend,
    NonbondedElectrostatics,
    _MoleculeReduction,
    choose_nonbonded_backend,
    dense_combined_energy_forces,
    estimate_dense_nonbonded_bytes,
    ewald_reference_coulomb_energy_forces,
    ewald_reference_coulomb_total_energy_forces,
    full_strain_virial,
    normalize_force_scope,
    normalize_molecule_ids,
)
from mlx_atomistic.pme import (
    _DENSE_SHIFT_PAIR_BYTES,
    _SHIFT_TABLE_BYTES,
    PMEConfig,
    PMEExecutionPlan,
    _dense_shift_group,
    _neutralizing_plasma_energy_mx,
    _pme_coulomb_reciprocal_energy_forces_virial,
    _prepared_pme_reciprocal_space_forces,
    _real_space_energy_forces_virial_with_policy_mx,
    _real_space_shift_count,
    _resolve_real_cutoff,
    _validated_plan_cell,
    pme_coulomb_direct_space_energy_forces,
    pme_coulomb_energy_forces,
    pme_coulomb_reciprocal_space_energy_forces,
    pme_coulomb_strain_components,
    pme_coulomb_total_energy_forces,
    pme_direct_space_policy_report,
)
from mlx_atomistic.topology import Topology


def _parameter_array(value, *, count: int, name: str) -> mx.array:
    if isinstance(value, mx.array):
        array = value if value.dtype == mx.float32 else mx.astype(value, mx.float32)
        if array.ndim == 0:
            array = mx.broadcast_to(array, (count,))
        if array.shape != (count,):
            msg = f"{name} must be scalar or have shape ({count},)"
            raise ValueError(msg)
        return array
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        array = np.full((count,), float(array), dtype=np.float32)
    if array.shape != (count,):
        msg = f"{name} must be scalar or have shape ({count},)"
        raise ValueError(msg)
    return as_mx_array(array)


def _zero_energy(positions: mx.array) -> mx.array:
    return mx.sum(positions[:, 0] * 0.0)


def _explicit_intramolecular_zero_virial(
    term_indices: mx.array,
    positions: mx.array,
    molecule_ids: object | None,
) -> mx.array | None:
    """Return an explicit zero when every indexed term stays in one molecule."""

    if molecule_ids is None:
        return None
    ids = normalize_molecule_ids(
        molecule_ids,
        particle_count=positions.shape[0],
    )
    indices = np.asarray(term_indices, dtype=np.int32)
    if indices.shape[0] == 0 or np.all(
        ids[indices] == ids[indices[:, :1]],
    ):
        return mx.zeros((3, 3), dtype=positions.dtype)
    return None


def _unit_pair_scale() -> mx.array:
    return mx.array(1.0, dtype=mx.float32)


@dataclass(frozen=True)
class _NonbondedForceBinding:
    """Prepared ordinary-step binding for fused PME nonbonded forces."""

    cell: Cell
    pairs: mx.array | None
    pme_plan: PMEExecutionPlan
    aligned_lj_scales: mx.array | None
    box_lengths_and_inverses: mx.array
    half_sigma: mx.array
    sqrt_epsilon: mx.array
    cache_identity: tuple[object, ...]
    pair_force_ready: bool = True
    tile_geometry: NeighborTiles | None = None
    tile_lj_enabled_mask: mx.array | None = None
    tile_lj_one_four_mask: mx.array | None = None
    tile_atom_type_ids: mx.array | None = None
    tile_nbfix_type_sigma: mx.array | None = None
    tile_nbfix_type_epsilon: mx.array | None = None
    tile_nbfix_type_count: int = 0
    tile_decline_reason: str | None = None
    interaction32_schedule: _DeviceFusedHalfSchedule32 | None = None
    interaction32_params: mx.array | None = None


def _topology_pair_scales(
    topology: Topology,
    pairs: mx.array,
    *,
    one_four_scale: float,
) -> mx.array:
    if float(one_four_scale) == 1.0:
        return _unit_pair_scale()
    return topology.pair_scales(pairs, one_four_scale=one_four_scale)


def _topology_nonbonded_pair_scales(
    topology: Topology,
    *,
    one_four_scale: float,
) -> mx.array:
    if float(one_four_scale) == 1.0:
        return _unit_pair_scale()
    return topology.nonbonded_pair_scales(one_four_scale=one_four_scale)


def _norm(vector: mx.array) -> mx.array:
    return mx.sqrt(mx.maximum(mx.sum(vector * vector, axis=-1), 1e-12))


def _norm2(vector: mx.array) -> mx.array:
    return mx.maximum(mx.sum(vector * vector, axis=-1), 1e-12)


def _left_pair_csr(pairs: np.ndarray, n_atoms: int) -> tuple[np.ndarray, np.ndarray]:
    """Preserve the original private construction-helper import contract."""

    return _build_left_pair_csr(pairs, n_atoms)


def _isin_sorted_codes(codes: np.ndarray, sorted_codes: np.ndarray) -> np.ndarray:
    if codes.size == 0 or sorted_codes.size == 0:
        return np.zeros(codes.shape, dtype=bool)
    indices = np.searchsorted(sorted_codes, codes)
    matched = indices < sorted_codes.size
    result = np.zeros(codes.shape, dtype=bool)
    result[matched] = sorted_codes[indices[matched]] == codes[matched]
    return result


def _cross(a: mx.array, b: mx.array) -> mx.array:
    return mx.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


@dataclass(frozen=True)
class HarmonicBondPotential:
    """Harmonic bond stretch potential."""

    _neighbor_tile_diagnostic_policy = "ignore"

    bonds: object
    k: object
    length: object
    name: str = "bond"
    supports_virial: bool = True
    analytic_virial_supported: bool = True

    def __post_init__(self) -> None:
        bonds = np.asarray(self.bonds, dtype=np.int32)
        if bonds.size == 0:
            bonds = np.empty((0, 2), dtype=np.int32)
        if bonds.ndim != 2 or bonds.shape[1] != 2:
            msg = "bonds must have shape (n, 2)"
            raise ValueError(msg)
        count = bonds.shape[0]
        object.__setattr__(self, "bonds", mx.array(bonds, dtype=mx.int32))
        object.__setattr__(self, "k", _parameter_array(self.k, count=count, name="k"))
        object.__setattr__(
            self,
            "length",
            _parameter_array(self.length, count=count, name="length"),
        )

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the harmonic bond-stretch energy ``0.5 * sum(k * (r - r0)**2)``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.

        Returns:
            Total bond-stretch energy as a scalar array.
        """

        positions = as_mx_array(positions)
        if self.bonds.shape[0] == 0:
            return _zero_energy(positions)
        i = self.bonds[:, 0]
        j = self.bonds[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        distance = _norm(displacement)
        return 0.5 * mx.sum(self.k * (distance - self.length) * (distance - self.length))

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the harmonic bond-stretch energy and per-atom forces.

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
        if self.bonds.shape[0] == 0:
            return _zero_energy(positions), mx.zeros_like(positions)
        i = self.bonds[:, 0]
        j = self.bonds[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        distance = _norm(displacement)
        delta = distance - self.length
        energy = 0.5 * mx.sum(self.k * delta * delta)
        scalar = -self.k * delta / distance
        pair_forces = scalar[:, None] * displacement
        forces = _sum_atom_vectors(positions, (i, pair_forces), (j, -pair_forces))
        return energy, forces

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None,
        masses: mx.array | None,
        molecule_ids: object | None,
    ) -> mx.array:
        """Return the analytic molecular diagonal cell-strain virial."""

        del pairs
        positions = as_mx_array(positions)
        zero = _explicit_intramolecular_zero_virial(
            self.bonds,
            positions,
            molecule_ids,
        )
        if zero is not None:
            return zero
        return full_strain_virial(
            positions,
            cell,
            self.potential_energy,
            masses=masses,
            molecule_ids=molecule_ids,
        )


@dataclass(frozen=True)
class HarmonicAnglePotential:
    """Harmonic angle bend potential."""

    _neighbor_tile_diagnostic_policy = "ignore"

    angles: object
    k: object
    angle: object
    name: str = "angle"
    supports_virial: bool = True
    analytic_virial_supported: bool = True

    def __post_init__(self) -> None:
        angles = np.asarray(self.angles, dtype=np.int32)
        if angles.size == 0:
            angles = np.empty((0, 3), dtype=np.int32)
        if angles.ndim != 2 or angles.shape[1] != 3:
            msg = "angles must have shape (n, 3)"
            raise ValueError(msg)
        count = angles.shape[0]
        object.__setattr__(self, "angles", mx.array(angles, dtype=mx.int32))
        object.__setattr__(self, "k", _parameter_array(self.k, count=count, name="k"))
        object.__setattr__(self, "angle", _parameter_array(self.angle, count=count, name="angle"))

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the harmonic angle-bend energy ``0.5 * sum(k * (theta - theta0)**2)``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.

        Returns:
            Total angle-bend energy as a scalar array.
        """

        positions = as_mx_array(positions)
        if self.angles.shape[0] == 0:
            return _zero_energy(positions)
        i = self.angles[:, 0]
        j = self.angles[:, 1]
        k = self.angles[:, 2]
        left = positions[i] - positions[j]
        right = positions[k] - positions[j]
        if cell is not None:
            left = cell.minimum_image(left)
            right = cell.minimum_image(right)
        cosine = mx.sum(left * right, axis=-1) / (_norm(left) * _norm(right))
        theta = mx.arccos(mx.clip(cosine, -0.999999, 0.999999))
        return 0.5 * mx.sum(self.k * (theta - self.angle) * (theta - self.angle))

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the harmonic angle-bend energy and per-atom forces.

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
        if self.angles.shape[0] == 0:
            return _zero_energy(positions), mx.zeros_like(positions)
        i = self.angles[:, 0]
        j = self.angles[:, 1]
        k = self.angles[:, 2]
        left = positions[i] - positions[j]
        right = positions[k] - positions[j]
        if cell is not None:
            left = cell.minimum_image(left)
            right = cell.minimum_image(right)

        left_norm = _norm(left)
        right_norm = _norm(right)
        cosine = mx.sum(left * right, axis=-1) / (left_norm * right_norm)
        cosine = mx.clip(cosine, -0.999999, 0.999999)
        theta = mx.arccos(cosine)
        delta = theta - self.angle
        energy = 0.5 * mx.sum(self.k * delta * delta)

        sin_theta = mx.sqrt(mx.maximum(1.0 - cosine * cosine, 1e-12))
        prefactor = self.k * delta / sin_theta
        left_force = prefactor[:, None] * (
            right / (left_norm * right_norm)[:, None]
            - cosine[:, None] * left / (left_norm * left_norm)[:, None]
        )
        right_force = prefactor[:, None] * (
            left / (left_norm * right_norm)[:, None]
            - cosine[:, None] * right / (right_norm * right_norm)[:, None]
        )
        center_force = -(left_force + right_force)
        forces = _sum_atom_vectors(
            positions, (i, left_force), (j, center_force), (k, right_force)
        )
        return energy, forces

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None,
        masses: mx.array | None,
        molecule_ids: object | None,
    ) -> mx.array:
        """Return the analytic molecular diagonal cell-strain virial."""

        del pairs
        positions = as_mx_array(positions)
        zero = _explicit_intramolecular_zero_virial(
            self.angles,
            positions,
            molecule_ids,
        )
        if zero is not None:
            return zero
        return full_strain_virial(
            positions,
            cell,
            self.potential_energy,
            masses=masses,
            molecule_ids=molecule_ids,
        )


@dataclass(frozen=True)
class PositionalRestraintPotential:
    """Harmonic positional restraint for selected atoms.

    With a periodic cell, each atom is held to the nearest image of its
    reference, so wrapping its coordinates does not change energy or force.
    Without a cell, the spring acts on absolute positions.
    """

    _neighbor_tile_diagnostic_policy = "ignore"

    reference_positions: object
    mask: object
    k: float
    name: str = "positional_restraint"
    supports_virial: bool = True
    analytic_virial_supported: bool = False

    def __post_init__(self) -> None:
        reference = as_mx_array(self.reference_positions)
        mask = np.asarray(self.mask, dtype=bool)
        if reference.ndim != 2 or reference.shape[1] != 3:
            msg = "reference_positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if mask.shape != (reference.shape[0],):
            msg = "mask must have shape (n_atoms,)"
            raise ValueError(msg)
        if not isinstance(self.k, mx.array) and self.k < 0.0:
            msg = "restraint k must be non-negative"
            raise ValueError(msg)
        object.__setattr__(self, "reference_positions", reference)
        object.__setattr__(self, "mask", as_mx_array(mask.astype(np.float32)))

    def _displacement(self, positions: mx.array, cell: Cell | None) -> mx.array:
        displacement = as_mx_array(positions) - self.reference_positions
        return displacement if cell is None else cell.minimum_image(displacement)

    def _needs_another_image(self, positions: mx.array, cell: Cell) -> bool:
        """Whether any restrained atom is not in the image nearest its reference.

        Virtual sites follow the real atoms in the arrays and need no coordinates here.
        """

        count = int(positions.shape[0])
        direct = positions - self.reference_positions[:count]
        shift = cell.minimum_image(direct) - direct
        # Any lattice translation is at least one smallest cell height long.
        moved = mx.sum(shift * shift, axis=1) > (0.5 * mx.min(cell.perpendicular_heights)) ** 2
        return bool(np.asarray(mx.any(moved & (self.mask[:count] > 0.0))))

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the positional-restraint energy ``0.5 * k * sum(mask * |x - x_ref|**2)``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell. When given, displacements from the
                reference use the minimum-image convention. Defaults to ``None``.

        Returns:
            Total restraint energy as a scalar array.
        """

        displacement = self._displacement(positions, cell)
        squared = mx.sum(displacement * displacement, axis=-1)
        return 0.5 * self.k * mx.sum(squared * self.mask)

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the positional-restraint energy and per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell. When given, displacements from the
                reference use the minimum-image convention. Defaults to ``None``.
            pairs: Accepted for interface uniformity and ignored; the term uses its
                stored index list. Defaults to ``None``.

        Returns:
            An ``(energy, forces)`` tuple: scalar energy and per-atom forces of shape
                ``(n_atoms, 3)``.
        """

        del pairs
        displacement = self._displacement(positions, cell)
        squared = mx.sum(displacement * displacement, axis=-1)
        energy = 0.5 * self.k * mx.sum(squared * self.mask)
        return energy, -self.k * self.mask[:, None] * displacement


@dataclass(frozen=True)
class PeriodicDihedralPotential:
    """Periodic torsion potential with the package dihedral-angle convention."""

    _neighbor_tile_diagnostic_policy = "ignore"

    dihedrals: object
    k: object
    periodicity: object
    phase: object = 0.0
    name: str = "dihedral"
    supports_virial: bool = True
    analytic_virial_supported: bool = True

    def __post_init__(self) -> None:
        dihedrals = np.asarray(self.dihedrals, dtype=np.int32)
        if dihedrals.size == 0:
            dihedrals = np.empty((0, 4), dtype=np.int32)
        if dihedrals.ndim != 2 or dihedrals.shape[1] != 4:
            msg = "dihedrals must have shape (n, 4)"
            raise ValueError(msg)
        count = dihedrals.shape[0]
        object.__setattr__(self, "dihedrals", mx.array(dihedrals, dtype=mx.int32))
        object.__setattr__(self, "k", _parameter_array(self.k, count=count, name="k"))
        object.__setattr__(
            self,
            "periodicity",
            _parameter_array(self.periodicity, count=count, name="periodicity"),
        )
        object.__setattr__(self, "phase", _parameter_array(self.phase, count=count, name="phase"))

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the periodic torsion energy ``sum(k * (1 + cos(n * phi + phase)))``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.

        Returns:
            Total periodic torsion energy as a scalar array.
        """

        positions = as_mx_array(positions)
        if self.dihedrals.shape[0] == 0:
            return _zero_energy(positions)
        phi, _, _, _ = self._openmm_dihedral_components(positions, cell)
        return mx.sum(self.k * (1.0 + mx.cos(self.periodicity * phi + self.phase)))

    def _openmm_dihedral_components(
        self,
        positions: mx.array,
        cell: Cell | None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        phi, delta_ab, delta_bc, delta_cd, _, _ = dihedral_geometry(
            positions,
            self.dihedrals,
            cell,
        )
        return phi, delta_ab, delta_bc, delta_cd

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the periodic torsion energy and per-atom forces.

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
        if self.dihedrals.shape[0] == 0:
            return _zero_energy(positions), mx.zeros_like(positions)

        phi, delta_ab, delta_bc, delta_cd, cross_ab_bc, cross_bc_cd = dihedral_geometry(
            positions,
            self.dihedrals,
            cell,
        )
        delta_angle = self.periodicity * phi + self.phase
        energy = mx.sum(self.k * (1.0 + mx.cos(delta_angle)))
        d_energy_d_phi_internal = -(self.k * self.periodicity * mx.sin(delta_angle))

        forces = dihedral_forces_from_d_energy_d_phi_internal(
            positions,
            self.dihedrals,
            delta_ab,
            delta_bc,
            delta_cd,
            d_energy_d_phi_internal,
            cross_ab_bc=cross_ab_bc,
            cross_bc_cd=cross_bc_cd,
        )
        return energy, forces

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None,
        masses: mx.array | None,
        molecule_ids: object | None,
    ) -> mx.array:
        """Return the analytic molecular diagonal cell-strain virial."""

        del pairs
        positions = as_mx_array(positions)
        zero = _explicit_intramolecular_zero_virial(
            self.dihedrals,
            positions,
            molecule_ids,
        )
        if zero is not None:
            return zero
        return full_strain_virial(
            positions,
            cell,
            self.potential_energy,
            masses=masses,
            molecule_ids=molecule_ids,
        )


@dataclass(frozen=True)
class RBDihedralPotential:
    """Ryckaert-Bellemans torsion potential.

    Uses the OpenMM RB convention: E = sum(Cn * cos(phi - pi)^n), where phi is
    the package/OpenMM-style periodic dihedral angle.
    """

    _neighbor_tile_diagnostic_policy = "ignore"

    dihedrals: object
    c0: object
    c1: object
    c2: object
    c3: object
    c4: object
    c5: object
    name: str = "rb_dihedral"
    supports_virial: bool = True
    analytic_virial_supported: bool = False

    def __post_init__(self) -> None:
        dihedrals = np.asarray(self.dihedrals, dtype=np.int32)
        if dihedrals.size == 0:
            dihedrals = np.empty((0, 4), dtype=np.int32)
        if dihedrals.ndim != 2 or dihedrals.shape[1] != 4:
            msg = "dihedrals must have shape (n, 4)"
            raise ValueError(msg)
        count = dihedrals.shape[0]
        object.__setattr__(self, "dihedrals", mx.array(dihedrals, dtype=mx.int32))
        for name in ("c0", "c1", "c2", "c3", "c4", "c5"):
            object.__setattr__(
                self,
                name,
                _parameter_array(getattr(self, name), count=count, name=name),
            )

    def _energy_from_cosine(self, cosine: mx.array) -> mx.array:
        energy = self.c5 * cosine + self.c4
        energy = energy * cosine + self.c3
        energy = energy * cosine + self.c2
        energy = energy * cosine + self.c1
        return energy * cosine + self.c0

    def _energy_derivative_from_cosine(self, cosine: mx.array) -> mx.array:
        derivative = 5.0 * self.c5 * cosine + 4.0 * self.c4
        derivative = derivative * cosine + 3.0 * self.c3
        derivative = derivative * cosine + 2.0 * self.c2
        return derivative * cosine + self.c1

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the Ryckaert-Bellemans torsion energy ``sum(Cn * cos(phi - pi)**n)``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.

        Returns:
            Total Ryckaert-Bellemans torsion energy as a scalar array.
        """

        positions = as_mx_array(positions)
        if self.dihedrals.shape[0] == 0:
            return _zero_energy(positions)
        phi, _, _, _ = PeriodicDihedralPotential._openmm_dihedral_components(
            self,
            positions,
            cell,
        )
        cosine = mx.cos(phi - np.pi)
        return mx.sum(self._energy_from_cosine(cosine))

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the Ryckaert-Bellemans torsion energy and per-atom forces.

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
        if self.dihedrals.shape[0] == 0:
            return _zero_energy(positions), mx.zeros_like(positions)

        phi, delta_ab, delta_bc, delta_cd, cross_ab_bc, cross_bc_cd = dihedral_geometry(
            positions,
            self.dihedrals,
            cell,
        )
        rb_angle = phi - np.pi
        cosine = mx.cos(rb_angle)
        energy = self._energy_from_cosine(cosine)
        d_energy_d_cosine = self._energy_derivative_from_cosine(cosine)
        d_energy_d_phi_internal = -(mx.sin(rb_angle) * d_energy_d_cosine)

        forces = dihedral_forces_from_d_energy_d_phi_internal(
            positions,
            self.dihedrals,
            delta_ab,
            delta_bc,
            delta_cd,
            d_energy_d_phi_internal,
            cross_ab_bc=cross_ab_bc,
            cross_bc_cd=cross_bc_cd,
        )
        return mx.sum(energy), forces


@dataclass(frozen=True)
class ImproperDihedralPotential(PeriodicDihedralPotential):
    """Periodic or CHARMM-harmonic improper torsion potential.

    A nonzero periodicity uses the periodic torsion form inherited from
    :class:`PeriodicDihedralPotential`. A zero periodicity is the artifact
    sentinel for the CHARMM harmonic form ``k * wrap(phi + phase)**2``. The
    plus sign maps the stored CHARMM/OpenMM equilibrium angle onto this
    runtime's opposite signed dihedral convention.
    """

    name: str = "improper"

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the mixed periodic and CHARMM-harmonic improper energy."""

        positions = as_mx_array(positions)
        if self.dihedrals.shape[0] == 0:
            return _zero_energy(positions)
        phi, _, _, _ = self._openmm_dihedral_components(positions, cell)
        periodic_angle = self.periodicity * phi + self.phase
        periodic_energy = self.k * (1.0 + mx.cos(periodic_angle))
        harmonic_delta = mx.arctan2(mx.sin(phi + self.phase), mx.cos(phi + self.phase))
        harmonic_energy = self.k * harmonic_delta * harmonic_delta
        harmonic = self.periodicity == 0.0
        return mx.sum(mx.where(harmonic, harmonic_energy, periodic_energy))

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the mixed improper energy and per-atom forces."""

        del pairs
        positions = as_mx_array(positions)
        if self.dihedrals.shape[0] == 0:
            return _zero_energy(positions), mx.zeros_like(positions)

        phi, delta_ab, delta_bc, delta_cd, cross_ab_bc, cross_bc_cd = dihedral_geometry(
            positions,
            self.dihedrals,
            cell,
        )
        periodic_angle = self.periodicity * phi + self.phase
        periodic_energy = self.k * (1.0 + mx.cos(periodic_angle))
        periodic_force_derivative = self.k * self.periodicity * mx.sin(periodic_angle)
        harmonic_delta = mx.arctan2(mx.sin(phi + self.phase), mx.cos(phi + self.phase))
        harmonic_energy = self.k * harmonic_delta * harmonic_delta
        harmonic_force_derivative = -2.0 * self.k * harmonic_delta
        harmonic = self.periodicity == 0.0
        energy = mx.sum(mx.where(harmonic, harmonic_energy, periodic_energy))
        force_derivative = mx.where(
            harmonic,
            harmonic_force_derivative,
            periodic_force_derivative,
        )

        forces = dihedral_forces_from_d_energy_d_phi_internal(
            positions,
            self.dihedrals,
            delta_ab,
            delta_bc,
            delta_cd,
            -force_derivative,
            cross_ab_bc=cross_ab_bc,
            cross_bc_cd=cross_bc_cd,
        )
        return energy, forces


@dataclass(frozen=True)
class _FusedSparsePMECorrectionBinding:
    """Sparse PME correction inputs owned by a shared Metal force buffer."""

    pairs: mx.array
    charge_products: mx.array
    lj_sigma: mx.array
    lj_epsilon: mx.array
    coulomb_constant: float
    pairs_flat: mx.array = field(init=False, repr=False, compare=False)
    coulomb_array: mx.array = field(init=False, repr=False, compare=False)
    pair_count: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pairs_i32 = as_mx_array(self.pairs, dtype=mx.int32)
        object.__setattr__(self, "pairs", pairs_i32)
        object.__setattr__(
            self,
            "charge_products",
            as_mx_array(self.charge_products, dtype=mx.float32),
        )
        object.__setattr__(
            self,
            "lj_sigma",
            as_mx_array(self.lj_sigma, dtype=mx.float32),
        )
        object.__setattr__(
            self,
            "lj_epsilon",
            as_mx_array(self.lj_epsilon, dtype=mx.float32),
        )
        object.__setattr__(self, "pairs_flat", mx.reshape(pairs_i32, (-1,)))
        object.__setattr__(
            self,
            "coulomb_array",
            mx.array([float(self.coulomb_constant)], dtype=mx.float32),
        )
        object.__setattr__(self, "pair_count", int(pairs_i32.shape[0]))


@dataclass(frozen=True)
class _FusedBondedForceBinding:
    """Prepared force-only binding for supported bonded families."""

    term_indices: frozenset[int]
    box_lengths: mx.array
    bond: HarmonicBondPotential
    angle: HarmonicAnglePotential
    dihedral: PeriodicDihedralPotential
    improper: ImproperDihedralPotential
    cmap: CHARMMCMAPPotential
    _bond_atoms_flat: mx.array = field(init=False, repr=False, compare=False)
    _bond_k: mx.array = field(init=False, repr=False, compare=False)
    _bond_length: mx.array = field(init=False, repr=False, compare=False)
    _angle_atoms_flat: mx.array = field(init=False, repr=False, compare=False)
    _angle_k: mx.array = field(init=False, repr=False, compare=False)
    _angle_target: mx.array = field(init=False, repr=False, compare=False)
    _dihedral_atoms_flat: mx.array = field(init=False, repr=False, compare=False)
    _dihedral_k: mx.array = field(init=False, repr=False, compare=False)
    _dihedral_periodicity: mx.array = field(init=False, repr=False, compare=False)
    _dihedral_phase: mx.array = field(init=False, repr=False, compare=False)
    _improper_atoms_flat: mx.array = field(init=False, repr=False, compare=False)
    _improper_k: mx.array = field(init=False, repr=False, compare=False)
    _improper_periodicity: mx.array = field(init=False, repr=False, compare=False)
    _improper_phase: mx.array = field(init=False, repr=False, compare=False)
    _cmap_atoms_flat: mx.array = field(init=False, repr=False, compare=False)
    _cmap_indices: mx.array = field(init=False, repr=False, compare=False)
    _cmap_coefficients_flat: mx.array = field(init=False, repr=False, compare=False)
    _base_counts: tuple[int, int, int, int, int, int] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _base_total: int = field(init=False, repr=False, compare=False)
    _empty_correction_atoms_flat: mx.array = field(
        init=False,
        repr=False,
        compare=False,
    )
    _empty_correction_f32: mx.array = field(init=False, repr=False, compare=False)
    _zero_coulomb: mx.array = field(init=False, repr=False, compare=False)
    _count_array_cache: dict[int, mx.array] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        bond_atoms = as_mx_array(self.bond.bonds, dtype=mx.int32)
        angle_atoms = as_mx_array(self.angle.angles, dtype=mx.int32)
        dihedral_atoms = as_mx_array(self.dihedral.dihedrals, dtype=mx.int32)
        improper_atoms = as_mx_array(self.improper.dihedrals, dtype=mx.int32)
        cmap_atoms = as_mx_array(self.cmap.charmm_cmap_terms, dtype=mx.int32)
        cmap_coefficients = as_mx_array(self.cmap._coefficients, dtype=mx.float32)
        object.__setattr__(self, "box_lengths", as_mx_array(self.box_lengths, dtype=mx.float32))
        object.__setattr__(self, "_bond_atoms_flat", mx.reshape(bond_atoms, (-1,)))
        object.__setattr__(self, "_bond_k", as_mx_array(self.bond.k, dtype=mx.float32))
        object.__setattr__(self, "_bond_length", as_mx_array(self.bond.length, dtype=mx.float32))
        object.__setattr__(self, "_angle_atoms_flat", mx.reshape(angle_atoms, (-1,)))
        object.__setattr__(self, "_angle_k", as_mx_array(self.angle.k, dtype=mx.float32))
        object.__setattr__(self, "_angle_target", as_mx_array(self.angle.angle, dtype=mx.float32))
        object.__setattr__(self, "_dihedral_atoms_flat", mx.reshape(dihedral_atoms, (-1,)))
        object.__setattr__(self, "_dihedral_k", as_mx_array(self.dihedral.k, dtype=mx.float32))
        object.__setattr__(
            self,
            "_dihedral_periodicity",
            as_mx_array(self.dihedral.periodicity, dtype=mx.float32),
        )
        object.__setattr__(
            self,
            "_dihedral_phase",
            as_mx_array(self.dihedral.phase, dtype=mx.float32),
        )
        object.__setattr__(self, "_improper_atoms_flat", mx.reshape(improper_atoms, (-1,)))
        object.__setattr__(self, "_improper_k", as_mx_array(self.improper.k, dtype=mx.float32))
        object.__setattr__(
            self,
            "_improper_periodicity",
            as_mx_array(self.improper.periodicity, dtype=mx.float32),
        )
        object.__setattr__(
            self,
            "_improper_phase",
            as_mx_array(self.improper.phase, dtype=mx.float32),
        )
        object.__setattr__(self, "_cmap_atoms_flat", mx.reshape(cmap_atoms, (-1,)))
        object.__setattr__(
            self,
            "_cmap_indices",
            as_mx_array(self.cmap.cmap_indices, dtype=mx.int32),
        )
        object.__setattr__(
            self,
            "_cmap_coefficients_flat",
            mx.reshape(cmap_coefficients, (-1,)),
        )
        base_counts = (
            int(bond_atoms.shape[0]),
            int(angle_atoms.shape[0]),
            int(dihedral_atoms.shape[0]),
            int(improper_atoms.shape[0]),
            int(cmap_atoms.shape[0]),
            int(cmap_coefficients.shape[1]),
        )
        object.__setattr__(self, "_base_counts", base_counts)
        object.__setattr__(self, "_base_total", sum(base_counts[:5]))
        object.__setattr__(
            self,
            "_empty_correction_atoms_flat",
            mx.zeros((0,), dtype=mx.int32),
        )
        object.__setattr__(
            self,
            "_empty_correction_f32",
            mx.zeros((0,), dtype=mx.float32),
        )
        object.__setattr__(
            self,
            "_zero_coulomb",
            mx.array([0.0], dtype=mx.float32),
        )
        object.__setattr__(
            self,
            "_count_array_cache",
            {0: mx.array((*base_counts, 0), dtype=mx.int32)},
        )

    def forces(
        self,
        positions: mx.array,
        sparse_pme_corrections: _FusedSparsePMECorrectionBinding | None = None,
    ) -> mx.array:
        """Evaluate bound bonded interactions and optional PME corrections."""

        positions = as_mx_array(positions, dtype=mx.float32)
        corrections = sparse_pme_corrections
        if corrections is None:
            corr_count = 0
            corr_atoms_flat = self._empty_correction_atoms_flat
            corr_charge_products = self._empty_correction_f32
            corr_lj_sigma = self._empty_correction_f32
            corr_lj_epsilon = self._empty_correction_f32
            corr_coulomb = self._zero_coulomb
        else:
            corr_count = corrections.pair_count
            corr_atoms_flat = corrections.pairs_flat
            corr_charge_products = corrections.charge_products
            corr_lj_sigma = corrections.lj_sigma
            corr_lj_epsilon = corrections.lj_epsilon
            corr_coulomb = corrections.coulomb_array
        count_array = self._count_array_cache.get(corr_count)
        if count_array is None:
            count_array = mx.array((*self._base_counts, corr_count), dtype=mx.int32)
            self._count_array_cache[corr_count] = count_array
        return _fused_bonded_force_only_prepared(
            positions,
            self.box_lengths,
            self._bond_atoms_flat,
            self._bond_k,
            self._bond_length,
            self._angle_atoms_flat,
            self._angle_k,
            self._angle_target,
            self._dihedral_atoms_flat,
            self._dihedral_k,
            self._dihedral_periodicity,
            self._dihedral_phase,
            self._improper_atoms_flat,
            self._improper_k,
            self._improper_periodicity,
            self._improper_phase,
            self._cmap_atoms_flat,
            self._cmap_indices,
            self._cmap_coefficients_flat,
            corr_atoms_flat,
            corr_charge_products,
            corr_lj_sigma,
            corr_lj_epsilon,
            corr_coulomb,
            count_array,
            self._base_total + corr_count,
        )


def _prepare_fused_bonded_force_binding(
    force_terms: tuple[object, ...],
    cell: Cell | None,
) -> _FusedBondedForceBinding | None:
    """Prepare supported bonded families for one Metal dispatch."""

    if "gpu" not in str(mx.default_device()).lower() or cell is None or not cell.is_orthorhombic:
        return None
    standard_family_types = (
        HarmonicBondPotential,
        HarmonicAnglePotential,
        PeriodicDihedralPotential,
        ImproperDihedralPotential,
    )
    family_types = (
        *standard_family_types,
        CHARMMUreyBradleyPotential,
        CHARMMCMAPPotential,
    )
    matched: dict[type[object], tuple[int, object]] = {}
    for index, term in enumerate(force_terms):
        term_type = type(term)
        if term_type not in family_types:
            continue
        if term_type in matched:
            return None
        matched[term_type] = (index, term)
    if not matched or (len(matched) == 1 and CHARMMCMAPPotential not in matched):
        return None
    empty_terms = {
        HarmonicBondPotential: HarmonicBondPotential((), k=0.0, length=0.0),
        HarmonicAnglePotential: HarmonicAnglePotential((), k=0.0, angle=0.0),
        PeriodicDihedralPotential: PeriodicDihedralPotential(
            (),
            k=0.0,
            periodicity=0.0,
            phase=0.0,
        ),
        ImproperDihedralPotential: ImproperDihedralPotential(
            (),
            k=0.0,
            periodicity=0.0,
            phase=0.0,
        ),
    }
    selected = {
        family_type: matched.get(
            family_type,
            (-1, empty_terms[family_type]),
        )[1]
        for family_type in standard_family_types
    }
    bond = selected[HarmonicBondPotential]
    urey_match = matched.get(CHARMMUreyBradleyPotential)
    if urey_match is not None:
        urey = urey_match[1]
        bond = HarmonicBondPotential(
            np.concatenate(
                (
                    np.asarray(bond.bonds, dtype=np.int32),
                    np.asarray(urey.urey_bradley_terms, dtype=np.int32)[:, ::2],
                ),
                axis=0,
            ),
            k=np.concatenate(
                (
                    np.asarray(bond.k, dtype=np.float32),
                    np.asarray(urey.k, dtype=np.float32),
                )
            ),
            length=np.concatenate(
                (
                    np.asarray(bond.length, dtype=np.float32),
                    np.asarray(urey.distance, dtype=np.float32),
                )
            ),
        )
    term_indices = frozenset(index for index, _ in matched.values())
    cmap = matched.get(CHARMMCMAPPotential, (-1, None))[1]
    if cmap is None:
        cmap = CHARMMCMAPPotential(
            (),
            cmap_grids=np.zeros((1, 4, 4), dtype=np.float32),
        )
    return _FusedBondedForceBinding(
        term_indices=term_indices,
        box_lengths=mx.diag(cell.matrix),
        bond=bond,
        angle=selected[HarmonicAnglePotential],
        dihedral=selected[PeriodicDihedralPotential],
        improper=selected[ImproperDihedralPotential],
        cmap=cmap,
    )


@dataclass(frozen=True)
class CoulombPotential:
    """Direct pair Coulomb potential in reduced units."""

    charges: object | None = None
    coulomb_constant: float = 1.0
    cutoff: float | None = None
    shift: bool = False
    topology: Topology | None = None
    one_four_scale: float = 1.0
    name: str = "coulomb"
    supports_virial: bool = True
    analytic_virial_supported: bool = False

    def __post_init__(self) -> None:
        if self.topology is not None and self.charges is None:
            if self.topology.partial_charges is None:
                msg = "topology must define partial_charges when charges are not provided"
                raise ValueError(msg)
            charges = self.topology.partial_charges
        elif self.charges is None:
            msg = "charges are required"
            raise ValueError(msg)
        else:
            charges = as_mx_array(self.charges)

        if charges.ndim != 1:
            msg = "charges must have shape (n_atoms,)"
            raise ValueError(msg)
        if self.cutoff is not None and self.cutoff <= 0.0:
            msg = "cutoff must be positive"
            raise ValueError(msg)
        if self.one_four_scale < 0.0:
            msg = "one_four_scale must be non-negative"
            raise ValueError(msg)
        object.__setattr__(self, "charges", charges)

    @property
    def required_neighbor_cutoff(self) -> float:
        """Return the radius a neighbor list must cover, or infinity without a cutoff."""

        return float("inf") if self.cutoff is None else float(self.cutoff)

    def _pairs_and_scales(
        self,
        positions: mx.array,
        pairs: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        if self.topology is not None:
            if pairs is None and self.topology.nonbonded_pair_policy == "lazy":
                msg = (
                    "lazy topology requires a runtime nonbonded pair provider; "
                    "full dense pair materialization was not requested"
                )
                raise ValueError(msg)
            filtered = self.topology.nonbonded_pairs(pairs)
            scales = _topology_pair_scales(
                self.topology,
                filtered,
                one_four_scale=self.one_four_scale,
            )
            return filtered, scales

        if pairs is None:
            n_atoms = positions.shape[0]
            pairs = [(i, j) for i in range(n_atoms) for j in range(i + 1, n_atoms)]
            if not pairs:
                return (
                    mx.array(np.empty((0, 2), dtype=np.int32), dtype=mx.int32),
                    as_mx_array([]),
                )
            return mx.array(pairs, dtype=mx.int32), as_mx_array([1.0] * len(pairs))
        pairs = mx.array(pairs, dtype=mx.int32)
        return pairs, as_mx_array([1.0] * pairs.shape[0])

    def potential_energy(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> mx.array:
        """Return the direct pair Coulomb energy.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Optional explicit atom-pair list, shape ``(n_pairs, 2)``; ``None``
                evaluates all unique pairs. Defaults to ``None``.

        Returns:
            Total Coulomb energy as a scalar array.
        """

        positions = as_mx_array(positions)
        pairs, scales = self._pairs_and_scales(positions, pairs)
        if pairs.shape[0] == 0:
            return _zero_energy(positions)

        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        distance = _norm(displacement)
        mask = distance > 0.0
        if self.cutoff is not None:
            mask = mask & (distance < self.cutoff)
        safe_distance = mx.where(mask, distance, 1.0)
        qij = self.charges[i] * self.charges[j]
        pair_energy = self.coulomb_constant * qij / safe_distance
        if self.shift and self.cutoff is not None:
            pair_energy = pair_energy - self.coulomb_constant * qij / self.cutoff
        pair_energy = mx.where(mask, pair_energy * scales, 0.0)
        return mx.sum(pair_energy)

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the direct pair Coulomb energy and per-atom forces.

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
        pairs, scales = self._pairs_and_scales(positions, pairs)
        if pairs.shape[0] == 0:
            return _zero_energy(positions), mx.zeros_like(positions)

        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = r2 > 0.0
        if self.cutoff is not None:
            pair_mask = pair_mask & (r2 < self.cutoff * self.cutoff)
        safe_r2 = mx.where(pair_mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)
        qij = self.charges[i] * self.charges[j]
        pair_energy = self.coulomb_constant * qij / distance
        if self.shift and self.cutoff is not None:
            pair_energy = pair_energy - self.coulomb_constant * qij / self.cutoff
        pair_energy = mx.where(pair_mask, pair_energy * scales, 0.0)

        scalar = self.coulomb_constant * qij / (safe_r2 * distance)
        scalar = mx.where(pair_mask, scalar * scales, 0.0)
        pair_forces = scalar[:, None] * displacement
        forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
        return mx.sum(pair_energy), forces


# Upper bounds per unique atom pair for one evaluation that lists every pair.
# Host bytes cover the Python list (9 for its slot, 64 for the tuple, 32 for one
# integer) and its 16-byte conversion. The other limits count 4-byte MLX values,
# with every array of the energy and force graph live. Soft core needs most.
# Under batched vmap over positions, pair indices and static pair parameters
# (pairs: 2, scales: 2, sigma_ij, epsilon_ij, qij: 3, plus NBFIX masks) stay 1x
# shared while position-dependent pair arrays scale with the replica batch size.
_ALL_PAIRS_HOST_BYTES = 128
_ALL_PAIRS_VALUES = 168
_ALL_PAIRS_SHARED_VALUES = 7
_ALL_PAIRS_PER_REPLICA_VALUES = _ALL_PAIRS_VALUES - _ALL_PAIRS_SHARED_VALUES
_ORTHORHOMBIC_IMAGE_VALUES = 36
_GENERAL_IMAGE_VALUES = 272  # 27 candidate images per pair.
_NBFIX_ROW_VALUES = 4


def _all_pairs_workspace_components(
    n_atoms: int,
    cell: Cell | None,
    *,
    overrides: int = 0,
    electrostatics: NonbondedElectrostatics = "cutoff",
    pme_config: PMEConfig | None = None,
) -> tuple[int, int]:
    """Return shared (1x) and per-replica (Rx) all-pairs workspace byte bounds."""

    pairs = n_atoms * (n_atoms - 1) // 2
    shared_values = _ALL_PAIRS_SHARED_VALUES + _NBFIX_ROW_VALUES * overrides
    per_replica_values = _ALL_PAIRS_PER_REPLICA_VALUES
    if cell is not None:
        per_replica_values += (
            _ORTHORHOMBIC_IMAGE_VALUES if cell.is_orthorhombic else _GENERAL_IMAGE_VALUES
        )
    shared = pairs * (_ALL_PAIRS_HOST_BYTES + 4 * shared_values)
    per_replica = pairs * (4 * per_replica_values)
    if electrostatics == "pme" and cell is not None and pme_config is not None:
        heights = _validated_plan_cell(cell)[3]
        cutoff = _resolve_real_cutoff(pme_config, heights)
        count = _real_space_shift_count(heights, cutoff)
        group = min(count, _dense_shift_group(n_atoms))
        shared += _SHIFT_TABLE_BYTES * count
        per_replica += _DENSE_SHIFT_PAIR_BYTES * n_atoms**2 * group
    return shared, per_replica


@dataclass(frozen=True)
class NonbondedPotential:
    """Combined Lennard-Jones and Coulomb pair potential."""

    _neighbor_tile_diagnostic_policy = "consume"
    _supports_base_forces_epilogue = True

    sigma: object
    epsilon: object
    charges: object
    coulomb_constant: float = 1.0
    cutoff: float | None = 2.5
    lj_shift: bool = True
    coulomb_shift: bool = False
    electrostatics: NonbondedElectrostatics = "cutoff"
    switch_distance: float | None = None
    topology: Topology | None = None
    lj_one_four_scale: float = 1.0
    coulomb_one_four_scale: float = 1.0
    exception_pairs: object = ()
    exception_charge_products: object | None = None
    exception_sigma: object | None = None
    exception_epsilon: object | None = None
    atom_types: object | None = None
    nbfix_pairs: object = ()
    nbfix_sigma: object | None = None
    nbfix_epsilon: object | None = None
    nbfix_type_pairs: object = ()
    nbfix_type_sigma: object | None = None
    nbfix_type_epsilon: object | None = None
    backend: NonbondedBackend = "auto"
    ewald_config: EwaldReferenceConfig | None = None
    pme_config: PMEConfig | None = None
    pme_plan: PMEExecutionPlan | None = None
    tile_size: int = 512
    memory_budget_bytes: int | None = DEFAULT_DENSE_MEMORY_BUDGET_BYTES
    lambda_lj: float = 1.0
    lambda_electrostatics: float = 1.0
    use_dispersion_correction: bool = False
    name: str = "nonbonded"
    supports_virial: bool = True
    analytic_virial_supported: bool = field(init=False, default=False)
    _dispersion_coefficient: float = field(init=False, default=0.0, repr=False)

    def __post_init__(self) -> None:
        state = _prepare_nonbonded_state(
            _NonbondedConstructionSpec(
                sigma=self.sigma,
                epsilon=self.epsilon,
                charges=self.charges,
                coulomb_constant=self.coulomb_constant,
                cutoff=self.cutoff,
                switch_distance=self.switch_distance,
                topology=self.topology,
                lj_one_four_scale=self.lj_one_four_scale,
                coulomb_one_four_scale=self.coulomb_one_four_scale,
                exception_pairs=self.exception_pairs,
                exception_charge_products=self.exception_charge_products,
                exception_sigma=self.exception_sigma,
                exception_epsilon=self.exception_epsilon,
                atom_types=self.atom_types,
                nbfix_pairs=self.nbfix_pairs,
                nbfix_sigma=self.nbfix_sigma,
                nbfix_epsilon=self.nbfix_epsilon,
                nbfix_type_pairs=self.nbfix_type_pairs,
                nbfix_type_sigma=self.nbfix_type_sigma,
                nbfix_type_epsilon=self.nbfix_type_epsilon,
                backend=self.backend,
                electrostatics=self.electrostatics,
                pme_config=self.pme_config,
                pme_plan=self.pme_plan,
                tile_size=self.tile_size,
                memory_budget_bytes=self.memory_budget_bytes,
                lambda_lj=self.lambda_lj,
                lambda_electrostatics=self.lambda_electrostatics,
                use_dispersion_correction=self.use_dispersion_correction,
            )
        )
        state.install(self)
        self._compact_participating_nbfix_tables()
        object.__setattr__(
            self,
            "_dispersion_coefficient",
            self._openmm_dispersion_coefficient(),
        )
        object.__setattr__(self, "_pair_scale_cache", None)
        object.__setattr__(self, "_block_scale_cache", None)
        object.__setattr__(self, "_aligned_lj_scale_cache", None)
        object.__setattr__(self, "_pme_direct_space_cache", None)
        object.__setattr__(self, "_force_binding_cache", None)
        object.__setattr__(self, "_prepared_lj_invariants_cache", None)
        object.__setattr__(self, "_prepared_box_cache", None)

    @property
    def supports_compile(self) -> bool:
        """Whether changing positions can be traced. Ewald and PME validate them on the host."""

        return self.electrostatics == "cutoff"

    def _compact_participating_nbfix_tables(self) -> None:
        """Remap NBFIX type IDs to only the K types appearing in NBFIX pairs."""

        if int(self.nbfix_type_pairs.shape[0]) == 0:
            object.__setattr__(self, "_nbfix_atom_type_ids", self._atom_type_ids)
            return
        old_atom_type_ids = np.asarray(self._atom_type_ids, dtype=np.int32)
        old_pair_ids = np.asarray(self._nbfix_type_pair_ids, dtype=np.int32)
        participating = np.unique(old_pair_ids.reshape(-1))
        compact_count = int(participating.size)
        remap = np.full((int(self._nbfix_type_count),), -1, dtype=np.int32)
        remap[participating] = np.arange(compact_count, dtype=np.int32)
        compact_atom_type_ids = remap[old_atom_type_ids]
        compact_pair_ids = remap[old_pair_ids]
        sigma_values = np.asarray(self.nbfix_type_sigma, dtype=np.float32)
        epsilon_values = np.asarray(self.nbfix_type_epsilon, dtype=np.float32)
        compact_sigma_table = np.zeros(
            (compact_count * compact_count,),
            dtype=np.float32,
        )
        compact_epsilon_table = np.zeros(
            (compact_count * compact_count,),
            dtype=np.float32,
        )
        for (left_id, right_id), sigma_value, epsilon_value in zip(
            compact_pair_ids.tolist(),
            sigma_values.tolist(),
            epsilon_values.tolist(),
            strict=True,
        ):
            forward = left_id * compact_count + right_id
            reverse = right_id * compact_count + left_id
            compact_sigma_table[forward] = sigma_value
            compact_sigma_table[reverse] = sigma_value
            compact_epsilon_table[forward] = epsilon_value
            compact_epsilon_table[reverse] = epsilon_value
        compact_atom_type_ids_mx = mx.array(compact_atom_type_ids, dtype=mx.int32)
        object.__setattr__(self, "_atom_type_ids", compact_atom_type_ids_mx)
        object.__setattr__(self, "_nbfix_atom_type_ids", compact_atom_type_ids_mx)
        object.__setattr__(
            self,
            "_nbfix_type_pair_ids",
            mx.array(compact_pair_ids, dtype=mx.int32),
        )
        object.__setattr__(self, "_nbfix_type_count", compact_count)
        object.__setattr__(
            self,
            "_nbfix_type_sigma_table",
            mx.array(compact_sigma_table, dtype=mx.float32),
        )
        object.__setattr__(
            self,
            "_nbfix_type_epsilon_table",
            mx.array(compact_epsilon_table, dtype=mx.float32),
        )

    def _openmm_dispersion_coefficient(self) -> float:
        """Return OpenMM's unswitched long-range LJ correction coefficient.

        Type-pair NBFIX overrides replace the mixed parameters in the average, as
        in OpenMM's ``CustomNonbondedForce`` long-range correction.
        """

        if not self.use_dispersion_correction:
            return 0.0
        if self.cutoff is None:
            msg = "LJ dispersion correction requires a finite cutoff"
            raise ValueError(msg)
        sigma = np.asarray(self.sigma, dtype=np.float64)
        epsilon = np.asarray(self.epsilon, dtype=np.float64)
        override_types = np.zeros_like(sigma)
        overrides: dict[tuple[int, int], tuple[float, float]] = {}
        if int(self.nbfix_type_pairs.shape[0]) > 0:
            override_types = np.asarray(self._nbfix_atom_type_ids, dtype=np.float64)
            for (left, right), sigma_value, epsilon_value in zip(
                np.asarray(self._nbfix_type_pair_ids).tolist(),
                np.asarray(self.nbfix_type_sigma).tolist(),
                np.asarray(self.nbfix_type_epsilon).tolist(),
                strict=True,
            ):
                overrides[left, right] = overrides[right, left] = (sigma_value, epsilon_value)
        classes, counts = np.unique(
            np.stack([sigma, epsilon, override_types], axis=1),
            axis=0,
            return_counts=True,
        )
        sum_sigma12 = 0.0
        sum_sigma6 = 0.0
        for first_index, ((sigma_i, epsilon_i, type_i), count_i) in enumerate(
            zip(classes, counts, strict=True)
        ):
            same_count = float(count_i * (count_i + 1) // 2)
            same_sigma, same_epsilon = overrides.get(
                (int(type_i), int(type_i)), (float(sigma_i), float(epsilon_i))
            )
            sigma6 = same_sigma**6
            sum_sigma12 += same_count * same_epsilon * sigma6 * sigma6
            sum_sigma6 += same_count * same_epsilon * sigma6
            for (sigma_j, epsilon_j, type_j), count_j in zip(
                classes[:first_index],
                counts[:first_index],
                strict=True,
            ):
                mixed_sigma, mixed_epsilon = overrides.get(
                    (int(type_i), int(type_j)),
                    (
                        0.5 * (float(sigma_i) + float(sigma_j)),
                        float(np.sqrt(float(epsilon_i) * float(epsilon_j))),
                    ),
                )
                mixed_count = float(count_i * count_j)
                mixed_sigma6 = mixed_sigma**6
                sum_sigma12 += mixed_count * mixed_epsilon * mixed_sigma6 * mixed_sigma6
                sum_sigma6 += mixed_count * mixed_epsilon * mixed_sigma6
        particle_count = float(sigma.shape[0])
        interaction_count = particle_count * (particle_count + 1.0) / 2.0
        mean_sigma12 = sum_sigma12 / interaction_count
        mean_sigma6 = sum_sigma6 / interaction_count
        cutoff = float(self.cutoff)
        return (
            8.0
            * particle_count
            * particle_count
            * float(np.pi)
            * (mean_sigma12 / (9.0 * cutoff**9) - mean_sigma6 / (3.0 * cutoff**3))
        )

    def _dispersion_correction_energy(self, cell: Cell) -> mx.array:
        """Return the selected OpenMM LJ tail energy at the current volume."""

        if not self.use_dispersion_correction:
            return mx.sum(cell.matrix * 0.0)
        return self._dispersion_coefficient / cell.volume

    def build_pme_plan(self, cell: Cell) -> PMEExecutionPlan:
        """Build a compatible fixed-cell PME execution plan for this potential.

        Args:
            cell: Periodic orthorhombic or triclinic cell to bind.

        Returns:
            A materialized plan matching this potential's PME configuration and
            Coulomb constant.

        Raises:
            ValueError: If this potential does not use PME electrostatics.
        """

        if self.electrostatics != "pme" or self.pme_config is None:
            msg = "PME plan construction requires electrostatics='pme' and pme_config"
            raise ValueError(msg)
        return PMEExecutionPlan(
            cell,
            config=self.pme_config,
            coulomb_constant=self.coulomb_constant,
        )

    def bind_pme_plan(self, plan: PMEExecutionPlan | Cell) -> NonbondedPotential:
        """Return a copy explicitly bound to a compatible fixed-cell PME plan.

        Args:
            plan: Existing compatible plan, or a periodic orthorhombic or
                triclinic cell from which to build one.

        Returns:
            A new potential that reuses the bound plan for every PME scope.

        Raises:
            ValueError: If this potential is not configured for PME or the plan
                does not match its configuration.
        """

        execution_plan = self.build_pme_plan(plan) if isinstance(plan, Cell) else plan
        if not isinstance(execution_plan, PMEExecutionPlan):
            msg = "plan must be a PMEExecutionPlan or Cell"
            raise TypeError(msg)
        if self.electrostatics != "pme" or self.pme_config is None:
            msg = "PME plan binding requires electrostatics='pme' and pme_config"
            raise ValueError(msg)
        execution_plan.validate(
            execution_plan.cell,
            config=self.pme_config,
            coulomb_constant=self.coulomb_constant,
        )
        if type(self) is not NonbondedPotential:
            return replace(self, pme_plan=execution_plan)
        # Reuse validated static parameters, topology, exclusions, and NBFIX tables
        # directly instead of re-running __post_init__ on every NPT cell proposal.
        clone = object.__new__(NonbondedPotential)
        for attr_name, attr_value in self.__dict__.items():
            object.__setattr__(clone, attr_name, attr_value)
        object.__setattr__(clone, "pme_plan", execution_plan)
        object.__setattr__(clone, "_pair_scale_cache", None)
        object.__setattr__(clone, "_block_scale_cache", None)
        object.__setattr__(clone, "_aligned_lj_scale_cache", None)
        object.__setattr__(clone, "_pme_direct_space_cache", None)
        object.__setattr__(clone, "_force_binding_cache", None)
        object.__setattr__(clone, "_prepared_box_cache", None)
        return clone

    @property
    def pme_plan_diagnostics(self) -> dict[str, object] | None:
        """Diagnostics for the bound PME plan, or ``None`` when unbound."""

        return None if self.pme_plan is None else self.pme_plan.diagnostics

    @property
    def required_neighbor_cutoff(self) -> float | None:
        """Return the radius a neighbor list must cover, or infinity without a cutoff.

        PME also needs its configured direct-space radius. Returns ``None`` for
        Ewald reference electrostatics, which refuses pair lists itself.
        """

        if self.electrostatics == "ewald_reference":
            return None
        if self.cutoff is None:
            return float("inf")
        real_cutoff = None if self.pme_config is None else self.pme_config.real_cutoff
        if self.electrostatics != "pme" or real_cutoff is None:
            return float(self.cutoff)
        return max(float(self.cutoff), float(real_cutoff))

    @property
    def has_exceptions(self) -> bool:
        """Whether explicit nonbonded pair overrides are active."""

        return int(self.exception_pairs.shape[0]) > 0

    @property
    def has_nbfix(self) -> bool:
        """Whether NBFIX LJ overrides are active."""

        return int(self.nbfix_pairs.shape[0]) > 0 or int(self.nbfix_type_pairs.shape[0]) > 0

    @property
    def has_soft_core(self) -> bool:
        """Whether lambda-scaled soft-core pair evaluation is active."""

        return self.lambda_lj < 1.0 or self.lambda_electrostatics < 1.0

    def _pair_backend(self, n_atoms: int, *, pairs_provided: bool) -> NonbondedBackend:
        """Return the route cutoff electrostatics takes, after feature overrides."""

        backend = choose_nonbonded_backend(
            requested=self.backend,
            n_atoms=n_atoms,
            pairs_provided=pairs_provided,
            estimated_dense_bytes=estimate_dense_nonbonded_bytes(n_atoms, components="combined"),
            memory_budget_bytes=self.memory_budget_bytes,
        )
        if (
            self.switch_distance is not None
            or (self.has_exceptions and not self._exceptions_excluded_by_topology)
            or self.has_nbfix
            or self.has_soft_core
        ):
            return "mlx_pairs"
        return backend

    def _all_pairs_workspace_bytes(self, n_atoms: int, cell: Cell | None) -> int:
        """Bound one evaluation that lists every atom pair, or refuse it.

        Count the pair arrays in one forward graph, plus the dense real-space
        sum for PME without a neighbor list. Strain differentiation can retain
        a separate backward graph outside this estimate.

        Raises:
            MemoryError: If the bound exceeds ``memory_budget_bytes``.
        """

        # Even one ion has a periodic image sum on the dense PME route.
        overrides = int(self.nbfix_pairs.shape[0]) + int(self.nbfix_type_pairs.shape[0])
        shared, per_replica = _all_pairs_workspace_components(
            n_atoms,
            cell,
            overrides=overrides,
            electrostatics=self.electrostatics,
            pme_config=self.pme_config,
        )
        estimate = shared + per_replica
        budget = self.memory_budget_bytes
        if budget is not None and estimate > budget:
            msg = (
                f"all-pairs nonbonded evaluation of {n_atoms} atoms exceeds memory budget: "
                f"estimated_bytes={estimate}, memory_budget_bytes={budget}. "
                f"{_ALL_PAIRS_PAIR_HINT}"
            )
            raise MemoryError(msg)
        return estimate

    def _all_pairs_forecast_bytes(
        self, n_atoms: int, *, cell: Cell | None, pairs_provided: bool
    ) -> int:
        """Return the all-pairs workspace of a run, or zero if no full list is built.

        Dense and tiled routes check their own workspace. A lazy topology without
        pairs keeps its own error at evaluation.
        """

        if pairs_provided or n_atoms < 1:
            return 0
        if self.topology is not None and self.topology.nonbonded_pair_policy == "lazy":
            return 0
        if (
            self.electrostatics == "cutoff"
            and self._pair_backend(n_atoms, pairs_provided=False) != "mlx_pairs"
        ):
            return 0
        return self._all_pairs_workspace_bytes(n_atoms, cell)

    def _pairs_and_scales(
        self, positions: mx.array, pairs, *, cell: Cell | None = None
    ) -> tuple[mx.array, mx.array, mx.array]:
        if pairs is None:
            if self.topology is not None and self.topology.nonbonded_pair_policy == "lazy":
                msg = (
                    "lazy topology requires a runtime nonbonded pair provider; "
                    "full dense pair materialization was not requested"
                )
                raise ValueError(msg)
            # Check before the pair list exists. A run has already covered this.
            workspace = self._all_pairs_workspace_bytes(int(positions.shape[0]), cell)
            if workspace:
                _admission.ensure_workspace(workspace)
        if self.topology is not None:
            if pairs is not None:
                cache_key = (self.lj_one_four_scale, self.coulomb_one_four_scale)
                cache = self._pair_scale_cache
                if cache is not None and cache[0] is pairs and cache[1] == cache_key:
                    return cache[2]
            filtered = self.topology.nonbonded_pairs(pairs)
            if not self._exceptions_excluded_by_topology:
                filtered = self._remove_exception_pairs(filtered)
            if pairs is None and self._exceptions_excluded_by_topology:
                lj_scales = _topology_nonbonded_pair_scales(
                    self.topology,
                    one_four_scale=self.lj_one_four_scale,
                )
                coulomb_scales = _topology_nonbonded_pair_scales(
                    self.topology,
                    one_four_scale=self.coulomb_one_four_scale,
                )
            else:
                lj_scales = _topology_pair_scales(
                    self.topology,
                    filtered,
                    one_four_scale=self.lj_one_four_scale,
                )
                coulomb_scales = _topology_pair_scales(
                    self.topology,
                    filtered,
                    one_four_scale=self.coulomb_one_four_scale,
                )
            if pairs is not None:
                object.__setattr__(
                    self,
                    "_pair_scale_cache",
                    (
                        pairs,
                        cache_key,
                        (filtered, lj_scales, coulomb_scales),
                    ),
                )
            return filtered, lj_scales, coulomb_scales

        if pairs is None:
            n_atoms = positions.shape[0]
            pairs = [(i, j) for i in range(n_atoms) for j in range(i + 1, n_atoms)]
            if not pairs:
                empty_pairs = mx.array(np.empty((0, 2), dtype=np.int32), dtype=mx.int32)
                return empty_pairs, as_mx_array([]), as_mx_array([])
            pair_array = mx.array(pairs, dtype=mx.int32)
            # The Python list is far larger than the array. Free it before filtering.
            del pairs
        else:
            pair_array = as_mx_array(pairs, dtype=mx.int32)
        pair_array = self._remove_exception_pairs(pair_array)
        scales = _unit_pair_scale()
        return pair_array, scales, scales

    def _remove_exception_pairs(self, pairs: mx.array) -> mx.array:
        if not self.has_exceptions or pairs.shape[0] == 0:
            return pairs
        pair_array = np.asarray(pairs, dtype=np.int32)
        left = np.minimum(pair_array[:, 0], pair_array[:, 1])
        right = np.maximum(pair_array[:, 0], pair_array[:, 1])
        normalized = np.stack((left, right), axis=1).astype(np.int32, copy=False)
        codes = left.astype(np.int64) * np.int64(self.sigma.shape[0]) + right.astype(np.int64)
        keep = ~_isin_sorted_codes(codes, self._exception_pair_codes)
        if not np.any(keep):
            return mx.array(np.empty((0, 2), dtype=np.int32), dtype=mx.int32)
        return mx.array(normalized[keep], dtype=mx.int32)

    def _switch(self, distance: mx.array) -> tuple[mx.array, mx.array]:
        if self.switch_distance is None or self.cutoff is None:
            return mx.ones_like(distance), mx.zeros_like(distance)
        width = self.cutoff - self.switch_distance
        x = mx.clip((distance - self.switch_distance) / width, 0.0, 1.0)
        smooth = 10.0 * x**3 - 15.0 * x**4 + 6.0 * x**5
        switch = 1.0 - smooth
        derivative = -(30.0 * x**2 - 60.0 * x**3 + 30.0 * x**4) / width
        derivative = mx.where(distance <= self.switch_distance, 0.0, derivative)
        derivative = mx.where(distance >= self.cutoff, 0.0, derivative)
        return switch, derivative

    def mixed_pair_parameters(self, pairs) -> tuple[mx.array, mx.array]:
        """Return mixed sigma and epsilon, with NBFIX LJ overrides substituted.

        Args:
            pairs: Atom-index pairs, shape ``(n_pairs, 2)``.

        Returns:
            A ``(sigma_ij, epsilon_ij)`` tuple of per-pair mixed LJ parameters, each
                shape ``(n_pairs,)`` (NBFIX overrides applied where defined).
        """

        pair_array = as_mx_array(pairs, dtype=mx.int32)
        if pair_array.shape[0] == 0:
            return as_mx_array([]), as_mx_array([])
        i = pair_array[:, 0]
        j = pair_array[:, 1]
        sigma_ij = 0.5 * (self.sigma[i] + self.sigma[j])
        epsilon_ij = mx.sqrt(self.epsilon[i] * self.epsilon[j])
        if not self.has_nbfix:
            return sigma_ij, epsilon_ij
        if self.nbfix_type_pairs.shape[0] > 0:
            type_i = self._atom_type_ids[i]
            type_j = self._atom_type_ids[j]
            for index in range(int(self._nbfix_type_pair_ids.shape[0])):
                left = self._nbfix_type_pair_ids[index, 0]
                right = self._nbfix_type_pair_ids[index, 1]
                known_types = (left >= 0) & (right >= 0)
                matched = known_types & (
                    ((type_i == left) & (type_j == right)) | ((type_i == right) & (type_j == left))
                )
                sigma_ij = mx.where(matched, self.nbfix_type_sigma[index], sigma_ij)
                epsilon_ij = mx.where(matched, self.nbfix_type_epsilon[index], epsilon_ij)
        if self.nbfix_pairs.shape[0] > 0:
            for index in range(int(self.nbfix_pairs.shape[0])):
                left = self.nbfix_pairs[index, 0]
                right = self.nbfix_pairs[index, 1]
                matched = ((i == left) & (j == right)) | ((i == right) & (j == left))
                sigma_ij = mx.where(matched, self.nbfix_sigma[index], sigma_ij)
                epsilon_ij = mx.where(matched, self.nbfix_epsilon[index], epsilon_ij)
        return sigma_ij, epsilon_ij

    def _mixed_block_parameters(
        self,
        left: mx.array,
        right: mx.array,
    ) -> tuple[mx.array, mx.array]:
        sigma_ij = 0.5 * (self.sigma[left] + self.sigma[right])
        epsilon_ij = mx.sqrt(self.epsilon[left] * self.epsilon[right])
        if not self.has_nbfix:
            return sigma_ij, epsilon_ij
        if self.nbfix_type_pairs.shape[0] > 0:
            type_i = self._atom_type_ids[left]
            type_j = self._atom_type_ids[right]
            for index in range(int(self._nbfix_type_pair_ids.shape[0])):
                nbfix_left = self._nbfix_type_pair_ids[index, 0]
                nbfix_right = self._nbfix_type_pair_ids[index, 1]
                known_types = (nbfix_left >= 0) & (nbfix_right >= 0)
                matched = known_types & (
                    ((type_i == nbfix_left) & (type_j == nbfix_right))
                    | ((type_i == nbfix_right) & (type_j == nbfix_left))
                )
                sigma_ij = mx.where(matched, self.nbfix_type_sigma[index], sigma_ij)
                epsilon_ij = mx.where(matched, self.nbfix_type_epsilon[index], epsilon_ij)
        if self.nbfix_pairs.shape[0] > 0:
            for index in range(int(self.nbfix_pairs.shape[0])):
                nbfix_left = self.nbfix_pairs[index, 0]
                nbfix_right = self.nbfix_pairs[index, 1]
                matched = ((left == nbfix_left) & (right == nbfix_right)) | (
                    (left == nbfix_right) & (right == nbfix_left)
                )
                sigma_ij = mx.where(matched, self.nbfix_sigma[index], sigma_ij)
                epsilon_ij = mx.where(matched, self.nbfix_epsilon[index], epsilon_ij)
        return sigma_ij, epsilon_ij

    def _block_masks_and_scales(
        self,
        blocks: NeighborBlocks,
    ) -> tuple[mx.array, mx.array, mx.array]:
        cache_key = (
            self.lj_one_four_scale,
            self.coulomb_one_four_scale,
        )
        cache = self._block_scale_cache
        if cache is not None and cache[0] is blocks and cache[1] == cache_key:
            return cache[2]

        left = np.asarray(blocks.left, dtype=np.int32).reshape(-1)
        right = np.asarray(blocks.right, dtype=np.int32).reshape(-1)
        valid = np.asarray(blocks.valid_mask, dtype=bool).reshape(-1)
        n_atoms = int(self.sigma.shape[0])
        if np.any(left[valid] < 0) or np.any(right[valid] < 0):
            msg = "pairs contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)
        if np.any(left[valid] >= n_atoms) or np.any(right[valid] >= n_atoms):
            msg = "pairs contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)

        normalized_left = np.minimum(left, right).astype(np.int64, copy=False)
        normalized_right = np.maximum(left, right).astype(np.int64, copy=False)
        codes = normalized_left * np.int64(n_atoms) + normalized_right
        keep = valid.copy()
        one_four_codes = np.empty((0,), dtype=np.int64)
        if self.topology is not None:
            keep &= ~_isin_sorted_codes(codes, self.topology._exclusion_codes)
            one_four_codes = self.topology._one_four_codes
        if self.has_exceptions and (
            self.topology is None or not self._exceptions_excluded_by_topology
        ):
            keep &= ~_isin_sorted_codes(codes, self._exception_pair_codes)

        mask = mx.array(keep.reshape(blocks.left.shape))
        if float(self.lj_one_four_scale) == 1.0 or one_four_codes.size == 0:
            lj_scales = _unit_pair_scale()
        else:
            one_four = _isin_sorted_codes(codes, one_four_codes)
            lj_scales_np = np.where(one_four, float(self.lj_one_four_scale), 1.0).astype(np.float32)
            lj_scales = mx.array(lj_scales_np.reshape(blocks.left.shape), dtype=mx.float32)
        if float(self.coulomb_one_four_scale) == 1.0 or one_four_codes.size == 0:
            coulomb_scales = _unit_pair_scale()
        else:
            one_four = _isin_sorted_codes(codes, one_four_codes)
            coulomb_scales_np = np.where(
                one_four,
                float(self.coulomb_one_four_scale),
                1.0,
            ).astype(np.float32)
            coulomb_scales = mx.array(
                coulomb_scales_np.reshape(blocks.left.shape),
                dtype=mx.float32,
            )
        result = (mask, lj_scales, coulomb_scales)
        object.__setattr__(
            self,
            "_block_scale_cache",
            (blocks, cache_key, result),
        )
        return result

    def _compact_pair_masks_and_scales(
        self,
        pairs: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        pair_array = np.asarray(pairs, dtype=np.int32)
        if pair_array.ndim != 2 or pair_array.shape[1] != 2:
            msg = "pairs must have shape (n, 2)"
            raise ValueError(msg)
        n_atoms = int(self.sigma.shape[0])
        if np.any(pair_array < 0) or np.any(pair_array >= n_atoms):
            msg = "pairs contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)

        left = np.minimum(pair_array[:, 0], pair_array[:, 1]).astype(
            np.int64,
            copy=False,
        )
        right = np.maximum(pair_array[:, 0], pair_array[:, 1]).astype(
            np.int64,
            copy=False,
        )
        codes = left * np.int64(n_atoms) + right
        keep = np.ones((pair_array.shape[0],), dtype=bool)
        one_four_codes = np.empty((0,), dtype=np.int64)
        if self.topology is not None:
            keep &= ~_isin_sorted_codes(codes, self.topology._exclusion_codes)
            one_four_codes = self.topology._one_four_codes
        if self.has_exceptions and (
            self.topology is None or not self._exceptions_excluded_by_topology
        ):
            keep &= ~_isin_sorted_codes(codes, self._exception_pair_codes)

        mask = mx.array(keep)
        if float(self.lj_one_four_scale) == 1.0 or one_four_codes.size == 0:
            lj_scales = _unit_pair_scale()
        else:
            one_four = _isin_sorted_codes(codes, one_four_codes)
            lj_scales = mx.array(
                np.where(one_four, float(self.lj_one_four_scale), 1.0).astype(np.float32),
                dtype=mx.float32,
            )
        if float(self.coulomb_one_four_scale) == 1.0 or one_four_codes.size == 0:
            coulomb_scales = _unit_pair_scale()
        else:
            one_four = _isin_sorted_codes(codes, one_four_codes)
            coulomb_scales = mx.array(
                np.where(
                    one_four,
                    float(self.coulomb_one_four_scale),
                    1.0,
                ).astype(np.float32),
                dtype=mx.float32,
            )
        return mask, lj_scales, coulomb_scales

    def _compact_aligned_lj_scales(self, pairs: mx.array) -> mx.array:
        cache = self._aligned_lj_scale_cache
        scale_identity = (
            builtins.id(self.topology),
            builtins.id(self._aligned_lj_exclusion_pairs),
            builtins.id(self._aligned_lj_one_four_pairs),
            builtins.id(self._exception_pair_codes),
            float(self.lj_one_four_scale),
            str(mx.default_device()),
        )
        if cache is not None and cache[0] is pairs and cache[1] == scale_identity:
            return cache[2]
        if (
            "gpu" in str(mx.default_device()).lower()
            and self.topology is not None
            and self.topology.nonbonded_pair_policy == "lazy"
        ):
            aligned = aligned_topology_lj_scales(
                pairs,
                self._aligned_lj_exclusion_pairs,
                self._aligned_lj_one_four_pairs,
                one_four_scale=self.lj_one_four_scale,
            )
        else:
            mask, lj_scales, _ = self._compact_pair_masks_and_scales(pairs)
            aligned = mx.where(mask, lj_scales, 0.0).astype(mx.float32)
        object.__setattr__(
            self,
            "_aligned_lj_scale_cache",
            (pairs, scale_identity, aligned),
        )
        return aligned

    def _tile_aligned_lj_masks(
        self,
        tiles: NeighborTiles,
    ) -> tuple[mx.array, mx.array]:
        """Return binding-owned LJ eligibility and one-four tile masks."""

        if "gpu" in str(mx.default_device()).lower():
            enabled, one_four = tile_topology_lj_masks(
                tiles.atom_blocks,
                tiles.tile_blocks,
                tiles.member_mask,
                self._aligned_lj_exclusion_offsets,
                self._aligned_lj_exclusion_right,
                self._aligned_lj_one_four_offsets,
                self._aligned_lj_one_four_right,
            )
            mx.eval(enabled, one_four)
            return enabled, one_four

        atom_blocks = np.asarray(tiles.atom_blocks, dtype=np.int32)
        tile_blocks = np.asarray(tiles.tile_blocks, dtype=np.int32)
        member_words = np.asarray(tiles.member_mask, dtype=np.uint32)
        enabled_words = np.zeros_like(member_words)
        one_four_words = np.zeros_like(member_words)
        bit_indices = np.arange(32, dtype=np.uint32)
        bit_weights = np.left_shift(np.uint32(1), bit_indices)
        block_size = tiles.block_size
        lanes_per_tile = tiles.lanes_per_tile
        n_atoms = int(self.sigma.shape[0])
        for start in range(0, tiles.tile_count, 65_536):
            stop = min(start + 65_536, tiles.tile_count)
            words = member_words[start:stop]
            active = np.zeros((stop - start, lanes_per_tile), dtype=bool)
            for word_index in range(tiles.mask_word_count):
                lane_start = 32 * word_index
                lane_stop = min(lane_start + 32, lanes_per_tile)
                active[:, lane_start:lane_stop] = (
                    (words[:, word_index, None] >> bit_indices[None, : lane_stop - lane_start])
                    & np.uint32(1)
                ).astype(bool)
            block_pairs = tile_blocks[start:stop]
            left = atom_blocks[block_pairs[:, 0]][:, :, None]
            right = atom_blocks[block_pairs[:, 1]][:, None, :]
            tile_shape = (stop - start, block_size, block_size)
            left = np.broadcast_to(left, tile_shape).reshape((-1, lanes_per_tile))
            right = np.broadcast_to(right, tile_shape).reshape((-1, lanes_per_tile))
            safe_left = np.maximum(left, 0).astype(np.int64, copy=False)
            safe_right = np.maximum(right, 0).astype(np.int64, copy=False)
            codes = np.minimum(safe_left, safe_right) * np.int64(n_atoms) + np.maximum(
                safe_left, safe_right
            )
            enabled = active & (left >= 0) & (right >= 0)
            if self.topology is not None:
                enabled &= ~_isin_sorted_codes(codes, self.topology._exclusion_codes)
            if self.has_exceptions and (
                self.topology is None or not self._exceptions_excluded_by_topology
            ):
                enabled &= ~_isin_sorted_codes(codes, self._exception_pair_codes)
            one_four = enabled & _isin_sorted_codes(
                codes,
                (
                    np.empty((0,), dtype=np.int64)
                    if self.topology is None
                    else self.topology._one_four_codes
                ),
            )
            for word_index in range(tiles.mask_word_count):
                lane_start = 32 * word_index
                lane_stop = min(lane_start + 32, lanes_per_tile)
                weights = bit_weights[: lane_stop - lane_start]
                enabled_words[start:stop, word_index] = np.sum(
                    enabled[:, lane_start:lane_stop].astype(np.uint32) * weights,
                    axis=1,
                    dtype=np.uint32,
                )
                one_four_words[start:stop, word_index] = np.sum(
                    one_four[:, lane_start:lane_stop].astype(np.uint32) * weights,
                    axis=1,
                    dtype=np.uint32,
                )
        return (
            mx.array(enabled_words, dtype=mx.uint32),
            mx.array(one_four_words, dtype=mx.uint32),
        )

    def _supports_fused_pme_direct(
        self,
        cell: Cell,
        pairs: mx.array | NeighborBlocks,
    ) -> bool:
        return (
            isinstance(pairs, mx.array)
            and "gpu" in str(mx.default_device()).lower()
            and cell.is_orthorhombic
            and self.cutoff is not None
            and self.pme_config is not None
            and self.pme_config.real_cutoff is not None
            and np.isclose(
                float(self.cutoff),
                float(self.pme_config.real_cutoff),
                rtol=1e-6,
                atol=1e-7,
            )
            and not self.has_nbfix
        )

    def _supports_fused_pme_tile_direct(
        self,
        cell: Cell,
        tiles: NeighborTiles,
    ) -> bool:
        """Return whether exact spatial tiles own the recurring direct route."""

        return (
            "gpu" in str(mx.default_device()).lower()
            and cell.is_orthorhombic
            and self.cutoff is not None
            and self.pme_config is not None
            and self.pme_config.real_cutoff is not None
            and np.isclose(
                float(self.cutoff),
                float(self.pme_config.real_cutoff),
                rtol=1e-6,
                atol=1e-7,
            )
            and int(self.nbfix_pairs.shape[0]) == 0
            and tiles.force_columns is not None
            and tiles.force_group_starts is not None
            and tiles.force_group_counts is not None
        )

    def _block_components(
        self,
        positions: mx.array,
        cell: Cell | None,
        blocks: NeighborBlocks,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        empty_pairs = mx.array(np.empty((0, 2), dtype=np.int32), dtype=mx.int32)
        if blocks.candidate_count == 0:
            zero = _zero_energy(positions)
            return (
                empty_pairs,
                zero,
                zero,
                mx.zeros_like(positions),
                _unit_pair_scale(),
                _unit_pair_scale(),
            )

        i = blocks.left
        j = blocks.right
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)

        topology_mask, lj_scales, coulomb_scales = self._block_masks_and_scales(blocks)
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = topology_mask & (r2 > 0.0)
        if self.cutoff is not None:
            pair_mask = pair_mask & (r2 < self.cutoff * self.cutoff)
        safe_r2 = mx.where(pair_mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)

        sigma_ij, epsilon_ij = self._mixed_block_parameters(i, j)
        sigma2_over_r2 = (sigma_ij * sigma_ij) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        lj_pair_energy = 4.0 * epsilon_ij * (inv_r12 - inv_r6)
        if self.lj_shift and self.cutoff is not None:
            sigma2_over_rc2 = (sigma_ij * sigma_ij) / (self.cutoff * self.cutoff)
            inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
            inv_rc12 = inv_rc6 * inv_rc6
            lj_pair_energy = lj_pair_energy - 4.0 * epsilon_ij * (inv_rc12 - inv_rc6)
        switch, switch_derivative = self._switch(distance)
        unswitched_lj_pair_energy = lj_pair_energy
        lj_pair_energy = lj_pair_energy * switch
        lj_pair_energy = mx.where(pair_mask, lj_pair_energy * lj_scales, 0.0)

        qij = self.charges[i] * self.charges[j]
        coulomb_pair_energy = self.coulomb_constant * qij / distance
        if self.coulomb_shift and self.cutoff is not None:
            coulomb_pair_energy = coulomb_pair_energy - self.coulomb_constant * qij / self.cutoff
        coulomb_pair_energy = mx.where(
            pair_mask,
            coulomb_pair_energy * coulomb_scales,
            0.0,
        )

        lj_scalar = (
            24.0 * epsilon_ij * (2.0 * inv_r12 - inv_r6) / safe_r2 * switch
            - unswitched_lj_pair_energy * switch_derivative / distance
        )
        coulomb_scalar = self.coulomb_constant * qij / (safe_r2 * distance)
        scalar = mx.where(
            pair_mask,
            lj_scalar * lj_scales + coulomb_scalar * coulomb_scales,
            0.0,
        )
        pair_forces = scalar[..., None] * displacement
        flat_i = mx.reshape(i, (-1,))
        flat_j = mx.reshape(j, (-1,))
        flat_forces = mx.reshape(pair_forces, (-1, 3))
        forces = mx.zeros_like(positions).at[flat_i].add(flat_forces).at[flat_j].add(-flat_forces)
        return (
            empty_pairs,
            mx.sum(lj_pair_energy),
            mx.sum(coulomb_pair_energy),
            forces,
            lj_scales,
            coulomb_scales,
        )

    def _soft_core_pair_terms(
        self,
        r2: mx.array,
        pair_mask: mx.array,
        *,
        sigma_ij: mx.array,
        epsilon_ij: mx.array,
        qij: mx.array,
        lj_scales: mx.array,
        coulomb_scales: mx.array,
        switch: mx.array,
        switch_derivative: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        lambda_lj = self.lambda_lj
        lambda_coulomb = self.lambda_electrostatics
        safe_r2 = mx.where(pair_mask, r2, 0.0)
        sigma_safe = mx.maximum(sigma_ij, 1e-12)
        sigma2 = sigma_safe * sigma_safe
        sigma6 = sigma2 * sigma2 * sigma2
        r4 = safe_r2 * safe_r2
        r6 = r4 * safe_r2

        lj_alpha = 0.5
        lj_x = r6 / sigma6 + lj_alpha * (1.0 - lambda_lj) * (1.0 - lambda_lj)
        lj_x = mx.maximum(lj_x, 1e-12)
        inv_x = 1.0 / lj_x
        lj_shape = inv_x * inv_x - inv_x
        lj_pair_energy = lambda_lj * 4.0 * epsilon_ij * lj_shape
        lj_dshape_dx = -2.0 * inv_x * inv_x * inv_x + inv_x * inv_x
        dlj_x_dlambda = -2.0 * lj_alpha * (1.0 - lambda_lj)
        dlj_dlambda = 4.0 * epsilon_ij * (lj_shape + lambda_lj * lj_dshape_dx * dlj_x_dlambda)
        lj_scalar = (
            lambda_lj
            * 24.0
            * epsilon_ij
            * (2.0 * inv_x * inv_x * inv_x - inv_x * inv_x)
            * r4
            / sigma6
        )
        if self.lj_shift and self.cutoff is not None:
            rc2 = self.cutoff * self.cutoff
            rc6 = rc2 * rc2 * rc2
            cutoff_x = rc6 / sigma6 + lj_alpha * (1.0 - lambda_lj) * (1.0 - lambda_lj)
            cutoff_inv_x = 1.0 / mx.maximum(cutoff_x, 1e-12)
            cutoff_shape = cutoff_inv_x * cutoff_inv_x - cutoff_inv_x
            cutoff_dshape_dx = -2.0 * cutoff_inv_x**3 + cutoff_inv_x * cutoff_inv_x
            lj_pair_energy = lj_pair_energy - lambda_lj * 4.0 * epsilon_ij * cutoff_shape
            dlj_dlambda = dlj_dlambda - 4.0 * epsilon_ij * (
                cutoff_shape + lambda_lj * cutoff_dshape_dx * dlj_x_dlambda
            )
        unswitched_lj_pair_energy = lj_pair_energy
        lj_pair_energy = lj_pair_energy * switch
        dlj_dlambda = dlj_dlambda * switch
        lj_scalar = lj_scalar * switch - unswitched_lj_pair_energy * switch_derivative / mx.sqrt(
            mx.maximum(safe_r2, 1e-12)
        )

        coulomb_alpha = 0.5
        soft_r2 = safe_r2 + coulomb_alpha * (1.0 - lambda_coulomb) * (1.0 - lambda_coulomb)
        soft_r2 = mx.maximum(soft_r2, 1e-12)
        soft_r = mx.sqrt(soft_r2)
        coulomb_base = self.coulomb_constant * qij / soft_r
        coulomb_pair_energy = lambda_coulomb * coulomb_base
        dcoulomb_dlambda = (
            self.coulomb_constant
            * qij
            * (
                1.0 / soft_r
                + lambda_coulomb * coulomb_alpha * (1.0 - lambda_coulomb) / (soft_r2 * soft_r)
            )
        )
        coulomb_scalar = lambda_coulomb * self.coulomb_constant * qij / (soft_r2 * soft_r)
        if self.coulomb_shift and self.cutoff is not None:
            rc_soft2 = self.cutoff * self.cutoff + coulomb_alpha * (1.0 - lambda_coulomb) ** 2
            rc_soft = mx.sqrt(rc_soft2)
            coulomb_pair_energy = (
                coulomb_pair_energy - lambda_coulomb * self.coulomb_constant * qij / rc_soft
            )
            dcoulomb_dlambda = dcoulomb_dlambda - self.coulomb_constant * qij * (
                1.0 / rc_soft
                + lambda_coulomb * coulomb_alpha * (1.0 - lambda_coulomb) / (rc_soft2 * rc_soft)
            )

        lj_pair_energy = mx.where(pair_mask, lj_pair_energy * lj_scales, 0.0)
        coulomb_pair_energy = mx.where(pair_mask, coulomb_pair_energy * coulomb_scales, 0.0)
        dlj_dlambda = mx.where(pair_mask, dlj_dlambda * lj_scales, 0.0)
        dcoulomb_dlambda = mx.where(pair_mask, dcoulomb_dlambda * coulomb_scales, 0.0)
        scalar = mx.where(pair_mask, lj_scalar * lj_scales + coulomb_scalar * coulomb_scales, 0.0)
        return lj_pair_energy, coulomb_pair_energy, scalar, dlj_dlambda, dcoulomb_dlambda

    def _neighbor_blocks_to_pairs(self, blocks: NeighborBlocks) -> mx.array:
        left = np.asarray(blocks.left, dtype=np.int32).reshape(-1)
        right = np.asarray(blocks.right, dtype=np.int32).reshape(-1)
        valid = np.asarray(blocks.valid_mask, dtype=bool).reshape(-1)
        if not np.any(valid):
            return mx.array(np.empty((0, 2), dtype=np.int32), dtype=mx.int32)
        return mx.array(np.stack((left[valid], right[valid]), axis=1), dtype=mx.int32)

    def _pair_lambda_derivatives(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs,
    ) -> tuple[mx.array, mx.array]:
        if self.electrostatics != "cutoff":
            msg = "dU/dlambda is currently available for cutoff electrostatics only"
            raise ValueError(msg)
        if isinstance(pairs, NeighborBlocks):
            pairs = self._neighbor_blocks_to_pairs(pairs)
        pairs, lj_scales, coulomb_scales = self._pairs_and_scales(positions, pairs, cell=cell)
        if pairs.shape[0] == 0:
            return self._exception_lambda_derivatives(positions, cell)

        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = r2 >= 0.0 if self.has_soft_core else r2 > 0.0
        if self.cutoff is not None:
            pair_mask = pair_mask & (r2 < self.cutoff * self.cutoff)
        distance = mx.sqrt(mx.where(pair_mask, r2, 1.0))
        switch, switch_derivative = self._switch(distance)
        sigma_ij, epsilon_ij = self.mixed_pair_parameters(pairs)
        qij = self.charges[i] * self.charges[j]
        _, _, _, dlj_dlambda, dcoulomb_dlambda = self._soft_core_pair_terms(
            r2,
            pair_mask,
            sigma_ij=sigma_ij,
            epsilon_ij=epsilon_ij,
            qij=qij,
            lj_scales=lj_scales,
            coulomb_scales=coulomb_scales,
            switch=switch,
            switch_derivative=switch_derivative,
        )
        exception_lj, exception_coulomb = self._exception_lambda_derivatives(positions, cell)
        return mx.sum(dlj_dlambda) + exception_lj, mx.sum(dcoulomb_dlambda) + exception_coulomb

    def _exception_lambda_derivatives(
        self,
        positions: mx.array,
        cell: Cell | None,
    ) -> tuple[mx.array, mx.array]:
        if not self.has_exceptions:
            zero = _zero_energy(positions)
            return zero, zero
        pairs = self.exception_pairs
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = r2 >= 0.0 if self.has_soft_core else r2 > 0.0
        distance = mx.sqrt(mx.where(pair_mask, r2, 1.0))
        switch = mx.ones_like(distance)
        switch_derivative = mx.zeros_like(distance)
        _, _, _, dlj_dlambda, dcoulomb_dlambda = self._soft_core_pair_terms(
            r2,
            pair_mask,
            sigma_ij=self.exception_sigma,
            epsilon_ij=self.exception_epsilon,
            qij=self.exception_charge_products,
            lj_scales=_unit_pair_scale(),
            coulomb_scales=_unit_pair_scale(),
            switch=switch,
            switch_derivative=switch_derivative,
        )
        return mx.sum(dlj_dlambda), mx.sum(dcoulomb_dlambda)

    def _pair_components(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        if (
            self.topology is not None
            and pairs is None
            and self.topology.nonbonded_pair_policy == "lazy"
        ):
            msg = (
                "lazy topology requires a runtime nonbonded pair provider; "
                "full dense pair materialization was not requested"
            )
            raise ValueError(msg)
        if isinstance(pairs, NeighborBlocks) and self.has_soft_core:
            pairs = self._neighbor_blocks_to_pairs(pairs)
        if isinstance(pairs, NeighborBlocks):
            return self._block_components(positions, cell, pairs)

        concrete_backend = self._pair_backend(
            positions.shape[0],
            pairs_provided=pairs is not None,
        )
        if concrete_backend in {"mlx_dense", "mlx_tiled"}:
            lj_energy, coulomb_energy, forces = dense_combined_energy_forces(
                positions,
                sigma=self.sigma,
                epsilon=self.epsilon,
                charges=self.charges,
                coulomb_constant=self.coulomb_constant,
                cutoff=self.cutoff,
                lj_shift=self.lj_shift,
                coulomb_shift=self.coulomb_shift,
                cell=cell,
                topology=self.topology,
                lj_one_four_scale=self.lj_one_four_scale,
                coulomb_one_four_scale=self.coulomb_one_four_scale,
                tile_size=self.tile_size if concrete_backend == "mlx_tiled" else None,
            )
            empty_pairs = mx.array(np.empty((0, 2), dtype=np.int32), dtype=mx.int32)
            empty_scales = as_mx_array([])
            return empty_pairs, lj_energy, coulomb_energy, forces, empty_scales, empty_scales

        pairs, lj_scales, coulomb_scales = self._pairs_and_scales(positions, pairs, cell=cell)
        if pairs.shape[0] == 0:
            zero = _zero_energy(positions)
            return pairs, zero, zero, mx.zeros_like(positions), lj_scales, coulomb_scales

        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)

        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = r2 >= 0.0 if self.has_soft_core else r2 > 0.0
        if self.cutoff is not None:
            pair_mask = pair_mask & (r2 < self.cutoff * self.cutoff)
        safe_r2 = mx.where(pair_mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)

        sigma_ij, epsilon_ij = self.mixed_pair_parameters(pairs)
        switch, switch_derivative = self._switch(distance)
        qij = self.charges[i] * self.charges[j]
        if self.has_soft_core:
            lj_pair_energy, coulomb_pair_energy, scalar, _, _ = self._soft_core_pair_terms(
                r2,
                pair_mask,
                sigma_ij=sigma_ij,
                epsilon_ij=epsilon_ij,
                qij=qij,
                lj_scales=lj_scales,
                coulomb_scales=coulomb_scales,
                switch=switch,
                switch_derivative=switch_derivative,
            )
            pair_forces = scalar[:, None] * displacement
            forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
            return (
                pairs,
                mx.sum(lj_pair_energy),
                mx.sum(coulomb_pair_energy),
                forces,
                lj_scales,
                coulomb_scales,
            )
        sigma2_over_r2 = (sigma_ij * sigma_ij) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        lj_pair_energy = 4.0 * epsilon_ij * (inv_r12 - inv_r6)
        if self.lj_shift and self.cutoff is not None:
            sigma2_over_rc2 = (sigma_ij * sigma_ij) / (self.cutoff * self.cutoff)
            inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
            inv_rc12 = inv_rc6 * inv_rc6
            lj_pair_energy = lj_pair_energy - 4.0 * epsilon_ij * (inv_rc12 - inv_rc6)
        unswitched_lj_pair_energy = lj_pair_energy
        lj_pair_energy = lj_pair_energy * switch
        lj_pair_energy = mx.where(pair_mask, lj_pair_energy * lj_scales, 0.0)

        coulomb_pair_energy = self.coulomb_constant * qij / distance
        if self.coulomb_shift and self.cutoff is not None:
            coulomb_pair_energy = coulomb_pair_energy - self.coulomb_constant * qij / self.cutoff
        coulomb_pair_energy = mx.where(
            pair_mask,
            coulomb_pair_energy * coulomb_scales,
            0.0,
        )

        lj_scalar = (
            24.0 * epsilon_ij * (2.0 * inv_r12 - inv_r6) / safe_r2 * switch
            - unswitched_lj_pair_energy * switch_derivative / distance
        )
        coulomb_scalar = self.coulomb_constant * qij / (safe_r2 * distance)
        scalar = mx.where(
            pair_mask,
            lj_scalar * lj_scales + coulomb_scalar * coulomb_scales,
            0.0,
        )
        pair_forces = scalar[:, None] * displacement
        forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
        return (
            pairs,
            mx.sum(lj_pair_energy),
            mx.sum(coulomb_pair_energy),
            forces,
            lj_scales,
            coulomb_scales,
        )

    def _regular_lj_components(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | None = None,
        *,
        allow_fused_metal: bool = True,
    ) -> tuple[mx.array, mx.array]:
        if isinstance(pairs, NeighborBlocks):
            return self._regular_lj_block_components(positions, cell, pairs)

        pairs, lj_scales, _ = self._pairs_and_scales(positions, pairs, cell=cell)
        if pairs.shape[0] == 0:
            return _zero_energy(positions), mx.zeros_like(positions)
        if (
            allow_fused_metal
            and "gpu" in str(mx.default_device()).lower()
            and cell is not None
            and cell.is_orthorhombic
            and self.cutoff is not None
            and not self.has_nbfix
        ):
            return fused_parameterized_lj_forces(
                positions,
                pairs,
                mx.diag(cell.matrix),
                self.sigma,
                self.epsilon,
                lj_scales,
                cutoff=self.cutoff,
                shift=self.lj_shift,
                switch_distance=self.switch_distance,
            )

        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)

        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = r2 > 0.0
        if self.cutoff is not None:
            pair_mask = pair_mask & (r2 < self.cutoff * self.cutoff)
        safe_r2 = mx.where(pair_mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)

        sigma_ij, epsilon_ij = self.mixed_pair_parameters(pairs)
        sigma2_over_r2 = (sigma_ij * sigma_ij) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        pair_energy = 4.0 * epsilon_ij * (inv_r12 - inv_r6)
        if self.lj_shift and self.cutoff is not None:
            sigma2_over_rc2 = (sigma_ij * sigma_ij) / (self.cutoff * self.cutoff)
            inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
            inv_rc12 = inv_rc6 * inv_rc6
            pair_energy = pair_energy - 4.0 * epsilon_ij * (inv_rc12 - inv_rc6)
        switch, switch_derivative = self._switch(distance)
        unswitched_pair_energy = pair_energy
        pair_energy = pair_energy * switch
        pair_energy = mx.where(pair_mask, pair_energy * lj_scales, 0.0)

        scalar = (
            24.0 * epsilon_ij * (2.0 * inv_r12 - inv_r6) / safe_r2 * switch
            - unswitched_pair_energy * switch_derivative / distance
        )
        scalar = mx.where(pair_mask, scalar * lj_scales, 0.0)
        pair_forces = scalar[:, None] * displacement
        forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
        return mx.sum(pair_energy), forces

    def _regular_lj_block_components(
        self,
        positions: mx.array,
        cell: Cell | None,
        blocks: NeighborBlocks,
    ) -> tuple[mx.array, mx.array]:
        if blocks.candidate_count == 0:
            return _zero_energy(positions), mx.zeros_like(positions)

        i = blocks.left
        j = blocks.right
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)

        topology_mask, lj_scales, _ = self._block_masks_and_scales(blocks)
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = topology_mask & (r2 > 0.0)
        if self.cutoff is not None:
            pair_mask = pair_mask & (r2 < self.cutoff * self.cutoff)
        safe_r2 = mx.where(pair_mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)

        sigma_ij, epsilon_ij = self._mixed_block_parameters(i, j)
        sigma2_over_r2 = (sigma_ij * sigma_ij) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        pair_energy = 4.0 * epsilon_ij * (inv_r12 - inv_r6)
        if self.lj_shift and self.cutoff is not None:
            sigma2_over_rc2 = (sigma_ij * sigma_ij) / (self.cutoff * self.cutoff)
            inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
            inv_rc12 = inv_rc6 * inv_rc6
            pair_energy = pair_energy - 4.0 * epsilon_ij * (inv_rc12 - inv_rc6)
        switch, switch_derivative = self._switch(distance)
        unswitched_pair_energy = pair_energy
        pair_energy = pair_energy * switch
        pair_energy = mx.where(pair_mask, pair_energy * lj_scales, 0.0)

        scalar = (
            24.0 * epsilon_ij * (2.0 * inv_r12 - inv_r6) / safe_r2 * switch
            - unswitched_pair_energy * switch_derivative / distance
        )
        scalar = mx.where(pair_mask, scalar * lj_scales, 0.0)
        pair_forces = scalar[..., None] * displacement
        flat_i = mx.reshape(i, (-1,))
        flat_j = mx.reshape(j, (-1,))
        flat_forces = mx.reshape(pair_forces, (-1, 3))
        forces = mx.zeros_like(positions).at[flat_i].add(flat_forces).at[flat_j].add(-flat_forces)
        return mx.sum(pair_energy), forces

    def _exception_components_and_dlambda(
        self,
        positions: mx.array,
        cell: Cell | None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        if not self.has_exceptions:
            zero = _zero_energy(positions)
            return zero, zero, positions * 0.0, zero, zero
        pairs = self.exception_pairs
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        mask = r2 >= 0.0 if self.has_soft_core else r2 > 0.0
        safe_r2 = mx.where(mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)
        switch = mx.ones_like(distance)
        switch_derivative = mx.zeros_like(distance)

        if self.has_soft_core:
            (
                lj_pair_energy,
                coulomb_pair_energy,
                scalar,
                dlj_dlambda,
                dcoulomb_dlambda,
            ) = self._soft_core_pair_terms(
                r2,
                mask,
                sigma_ij=self.exception_sigma,
                epsilon_ij=self.exception_epsilon,
                qij=self.exception_charge_products,
                lj_scales=_unit_pair_scale(),
                coulomb_scales=_unit_pair_scale(),
                switch=switch,
                switch_derivative=switch_derivative,
            )
            pair_forces = scalar[:, None] * displacement
            forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
            return (
                mx.sum(lj_pair_energy),
                mx.sum(coulomb_pair_energy),
                forces,
                mx.sum(dlj_dlambda),
                mx.sum(dcoulomb_dlambda),
            )

        sigma2_over_r2 = (self.exception_sigma * self.exception_sigma) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        lj_pair_energy = 4.0 * self.exception_epsilon * (inv_r12 - inv_r6)
        coulomb_pair_energy = self.coulomb_constant * self.exception_charge_products / distance
        lj_pair_energy = mx.where(mask, lj_pair_energy, 0.0)
        coulomb_pair_energy = mx.where(mask, coulomb_pair_energy, 0.0)

        lj_scalar = 24.0 * self.exception_epsilon * (2.0 * inv_r12 - inv_r6) / safe_r2
        coulomb_scalar = (
            self.coulomb_constant * self.exception_charge_products / (safe_r2 * distance)
        )
        scalar = mx.where(mask, lj_scalar + coulomb_scalar, 0.0)
        pair_forces = scalar[:, None] * displacement
        forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
        _, _, _, dlj_dlambda, dcoulomb_dlambda = self._soft_core_pair_terms(
            r2,
            mask,
            sigma_ij=self.exception_sigma,
            epsilon_ij=self.exception_epsilon,
            qij=self.exception_charge_products,
            lj_scales=_unit_pair_scale(),
            coulomb_scales=_unit_pair_scale(),
            switch=switch,
            switch_derivative=switch_derivative,
        )
        return (
            mx.sum(lj_pair_energy),
            mx.sum(coulomb_pair_energy),
            forces,
            mx.sum(dlj_dlambda),
            mx.sum(dcoulomb_dlambda),
        )

    def _exception_components(
        self,
        positions: mx.array,
        cell: Cell | None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        if not self.has_exceptions:
            zero = _zero_energy(positions)
            return zero, zero, mx.zeros_like(positions)
        pairs = self.exception_pairs
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        mask = r2 >= 0.0 if self.has_soft_core else r2 > 0.0
        safe_r2 = mx.where(mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)

        if self.has_soft_core:
            switch = mx.ones_like(distance)
            switch_derivative = mx.zeros_like(distance)
            lj_pair_energy, coulomb_pair_energy, scalar, _, _ = self._soft_core_pair_terms(
                r2,
                mask,
                sigma_ij=self.exception_sigma,
                epsilon_ij=self.exception_epsilon,
                qij=self.exception_charge_products,
                lj_scales=_unit_pair_scale(),
                coulomb_scales=_unit_pair_scale(),
                switch=switch,
                switch_derivative=switch_derivative,
            )
            pair_forces = scalar[:, None] * displacement
            forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
            return mx.sum(lj_pair_energy), mx.sum(coulomb_pair_energy), forces

        sigma2_over_r2 = (self.exception_sigma * self.exception_sigma) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        lj_pair_energy = 4.0 * self.exception_epsilon * (inv_r12 - inv_r6)
        coulomb_pair_energy = self.coulomb_constant * self.exception_charge_products / distance
        lj_pair_energy = mx.where(mask, lj_pair_energy, 0.0)
        coulomb_pair_energy = mx.where(mask, coulomb_pair_energy, 0.0)

        lj_scalar = 24.0 * self.exception_epsilon * (2.0 * inv_r12 - inv_r6) / safe_r2
        coulomb_scalar = (
            self.coulomb_constant * self.exception_charge_products / (safe_r2 * distance)
        )
        scalar = mx.where(mask, lj_scalar + coulomb_scalar, 0.0)
        pair_forces = scalar[:, None] * displacement
        forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
        return mx.sum(lj_pair_energy), mx.sum(coulomb_pair_energy), forces

    def _exception_lj_components(
        self,
        positions: mx.array,
        cell: Cell | None,
    ) -> tuple[mx.array, mx.array]:
        if not self.has_exceptions:
            return _zero_energy(positions), mx.zeros_like(positions)
        pairs = self.exception_pairs
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        mask = r2 > 0.0
        safe_r2 = mx.where(mask, r2, 1.0)

        sigma2_over_r2 = (self.exception_sigma * self.exception_sigma) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        lj_pair_energy = 4.0 * self.exception_epsilon * (inv_r12 - inv_r6)
        lj_pair_energy = mx.where(mask, lj_pair_energy, 0.0)

        scalar = 24.0 * self.exception_epsilon * (2.0 * inv_r12 - inv_r6) / safe_r2
        scalar = mx.where(mask, scalar, 0.0)
        pair_forces = scalar[:, None] * displacement
        forces = _sum_atom_vectors(positions, (i, pair_forces), (j, -pair_forces))
        return mx.sum(lj_pair_energy), forces

    def _exception_lj_forces(
        self,
        positions: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        if not self.has_exceptions:
            return mx.zeros_like(positions)
        pairs = self.exception_pairs
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        mask = r2 > 0.0
        safe_r2 = mx.where(mask, r2, 1.0)
        sigma2_over_r2 = (self.exception_sigma * self.exception_sigma) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        scalar = 24.0 * self.exception_epsilon * (2.0 * inv_r12 - inv_r6) / safe_r2
        scalar = mx.where(mask, scalar, 0.0)
        pair_forces = scalar[:, None] * displacement
        return mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)

    def _bare_coulomb_rows(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array,
        charge_products: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Return one bare Coulomb energy per pair and the summed forces."""

        if pairs.shape[0] == 0:
            return mx.zeros((0,), dtype=positions.dtype), mx.zeros_like(positions)
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        mask = r2 > 0.0
        safe_r2 = mx.where(mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)

        pair_energy = self.coulomb_constant * charge_products / distance
        pair_energy = mx.where(mask, pair_energy, 0.0)
        scalar = self.coulomb_constant * charge_products / (safe_r2 * distance)
        scalar = mx.where(mask, scalar, 0.0)
        pair_forces = scalar[:, None] * displacement
        forces = _sum_atom_vectors(positions, (i, pair_forces), (j, -pair_forces))
        return pair_energy, forces

    def _bare_coulomb_forces(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array,
        charge_products: mx.array,
    ) -> mx.array:
        if pairs.shape[0] == 0:
            return mx.zeros_like(positions)
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        mask = r2 > 0.0
        safe_r2 = mx.where(mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)
        scalar = self.coulomb_constant * charge_products / (safe_r2 * distance)
        scalar = mx.where(mask, scalar, 0.0)
        pair_forces = scalar[:, None] * displacement
        return mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)

    def _ewald_correction_pairs(self) -> mx.array:
        return self._ewald_correction_pairs_cache

    def _ewald_one_four_pairs(self) -> mx.array:
        return self._ewald_one_four_pairs_cache

    def _periodic_coulomb_correction_sums(
        self,
        positions: mx.array,
        cell: Cell,
    ) -> tuple[EnergySum, mx.array, dict[str, mx.array]]:
        """Evaluate the exclusion, exception and one-four rows as one ``EnergySum``."""

        rows = {
            "coulomb_exclusion_correction": (
                self._ewald_correction_pairs(),
                self._ewald_correction_charge_products,
            ),
            "coulomb_exception": (self.exception_pairs, self.exception_charge_products),
            "coulomb_one_four_correction": (
                self._ewald_one_four_pairs(),
                self._ewald_one_four_charge_products,
            ),
        }
        energy = EnergySum.of(mx.zeros((0,), dtype=positions.dtype))
        forces = mx.zeros_like(positions)
        components = {}
        for name, (pairs, charge_products) in rows.items():
            pair_energy, pair_forces = self._bare_coulomb_rows(
                positions, cell, pairs, charge_products
            )
            row_energy = EnergySum.of(pair_energy)
            energy = energy + row_energy
            forces = forces + pair_forces
            components[name] = row_energy.value()
        return energy, forces, components

    def _periodic_coulomb_corrections(
        self,
        positions: mx.array,
        cell: Cell,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        energy, forces, components = self._periodic_coulomb_correction_sums(positions, cell)
        return energy.value(), forces, components

    def _runtime_coulomb_components(
        self,
        cell: Cell,
        real_energy: mx.array | EnergySum,
        reciprocal_energy: mx.array,
        correction_energy: EnergySum,
        correction_components: dict[str, mx.array],
    ) -> dict[str, mx.array]:
        """Combine the PME energy terms before converting their total to FP32."""

        self_energy = (
            -float(self.coulomb_constant)
            * self.pme_config.alpha
            / float(np.sqrt(np.pi))
            * mx.sum(self.charges * self.charges)
        )
        if self.pme_config.background_policy == "uniform_neutralizing_plasma":
            net_charge = mx.sum(self.charges)
            background_energy = (
                -float(self.coulomb_constant)
                * float(np.pi)
                / (2.0 * cell.volume * self.pme_config.alpha * self.pme_config.alpha)
                * net_charge
                * net_charge
            )
        else:
            background_energy = mx.sum(self.charges * 0.0)
        real_sum = EnergySum.of(real_energy)
        total = real_sum + correction_energy
        for term in (reciprocal_energy, self_energy, background_energy):
            total = total + EnergySum.of(term)
        return {
            "coulomb": total.value(),
            "coulomb_real": real_sum.value(),
            "coulomb_reciprocal": reciprocal_energy,
            "coulomb_self": self_energy,
            "coulomb_background": background_energy,
            **correction_components,
        }

    def _periodic_coulomb_correction_forces(
        self,
        positions: mx.array,
        cell: Cell,
    ) -> mx.array:
        correction_pairs = self._ewald_correction_pairs()
        if correction_pairs.shape[0] == 0:
            correction_forces = mx.zeros_like(positions)
        else:
            correction_forces = self._bare_coulomb_forces(
                positions,
                cell,
                correction_pairs,
                self._ewald_correction_charge_products,
            )

        exception_forces = self._bare_coulomb_forces(
            positions,
            cell,
            self.exception_pairs,
            self.exception_charge_products,
        )
        one_four_pairs = self._ewald_one_four_pairs()
        if one_four_pairs.shape[0] == 0:
            one_four_forces = mx.zeros_like(positions)
        else:
            one_four_forces = self._bare_coulomb_forces(
                positions,
                cell,
                one_four_pairs,
                self._ewald_one_four_charge_products,
            )
        return correction_forces + exception_forces + one_four_forces

    def _ewald_energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array | None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        if cell is None:
            msg = "Ewald reference electrostatics requires a periodic cell"
            raise ValueError(msg)
        if pairs is not None:
            msg = "Ewald reference electrostatics requires full-system evaluation"
            raise ValueError(msg)

        lj_energy, lj_forces = self._regular_lj_components(positions, cell)
        exception_lj, exception_lj_forces = self._exception_lj_components(positions, cell)
        lj_energy = lj_energy + exception_lj
        lj_forces = lj_forces + exception_lj_forces

        ewald_energy, ewald_forces, ewald_components = ewald_reference_coulomb_energy_forces(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.ewald_config,
        )
        correction_energy, correction_forces, correction_components = (
            self._periodic_coulomb_corrections(positions, cell)
        )
        coulomb_energy = ewald_energy + correction_energy
        coulomb_forces = ewald_forces + correction_forces
        components = {
            "lj": lj_energy,
            "coulomb": coulomb_energy,
            "coulomb_real": ewald_components["coulomb_real"],
            "coulomb_reciprocal": ewald_components["coulomb_reciprocal"],
            "coulomb_self": ewald_components["coulomb_self"],
            **correction_components,
        }
        return lj_energy + coulomb_energy, lj_forces + coulomb_forces, components

    def _ewald_energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        if cell is None:
            msg = "Ewald reference electrostatics requires a periodic cell"
            raise ValueError(msg)
        if pairs is not None:
            msg = "Ewald reference electrostatics requires full-system evaluation"
            raise ValueError(msg)

        lj_energy, lj_forces = self._regular_lj_components(positions, cell)
        exception_lj, exception_lj_forces = self._exception_lj_components(positions, cell)
        ewald_energy, ewald_forces = ewald_reference_coulomb_total_energy_forces(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.ewald_config,
        )
        correction_energy, correction_forces, _ = self._periodic_coulomb_corrections(
            positions,
            cell,
        )
        coulomb_energy = ewald_energy + correction_energy
        coulomb_forces = ewald_forces + correction_forces
        return (
            lj_energy + exception_lj + coulomb_energy,
            lj_forces + exception_lj_forces + coulomb_forces,
        )

    def _pme_energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | NeighborTiles | _DeviceFusedHalfSchedule32 | None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array | object]]:
        if cell is None:
            msg = "PME electrostatics requires a periodic cell"
            raise ValueError(msg)
        if self.pme_config is None:
            msg = "PME electrostatics requires pme_config"
            raise ValueError(msg)
        if isinstance(pairs, _DeviceFusedHalfSchedule32):
            return self._runtime_interaction32_energy_forces_with_components(
                positions,
                cell,
                pairs,
            )
        if isinstance(pairs, NeighborTiles):
            return self._runtime_tile_energy_forces_with_components(
                positions,
                cell,
                pairs,
            )

        direct_space_pairs = self._validated_pme_direct_space_pairs(cell, pairs)
        lj_energy, lj_forces = self._regular_lj_components(
            positions,
            cell,
            direct_space_pairs,
        )
        exception_lj, exception_lj_forces = self._exception_lj_components(positions, cell)
        dispersion_energy = self._dispersion_correction_energy(cell)
        lj_energy = lj_energy + exception_lj + dispersion_energy
        lj_forces = lj_forces + exception_lj_forces

        pme_energy, pme_forces, pme_components = pme_coulomb_energy_forces(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.pme_config,
            direct_space_pairs=direct_space_pairs,
            plan=self.pme_plan,
        )
        correction_energy, correction_forces, correction_components = (
            self._periodic_coulomb_corrections(positions, cell)
        )
        coulomb_energy = pme_energy + correction_energy
        coulomb_forces = pme_forces + correction_forces
        components = {
            "lj": lj_energy,
            "lj_dispersion_correction": dispersion_energy,
            "coulomb": coulomb_energy,
            "coulomb_real": pme_components["coulomb_real"],
            "coulomb_reciprocal": pme_components["coulomb_reciprocal"],
            "coulomb_self": pme_components["coulomb_self"],
            "coulomb_background": pme_components["coulomb_background"],
            **correction_components,
            "pme_diagnostics": pme_components["diagnostics"],
        }
        return lj_energy + coulomb_energy, lj_forces + coulomb_forces, components

    def _runtime_energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | NeighborTiles | None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array | object]]:
        """Return recurring energy components without mesh-inspection metadata."""

        if self.electrostatics != "pme":
            return self.energy_forces_with_components(
                positions,
                cell,
                pairs,
            )
        if cell is None:
            msg = "PME electrostatics requires a periodic cell"
            raise ValueError(msg)
        if self.pme_config is None:
            msg = "PME electrostatics requires pme_config"
            raise ValueError(msg)
        if isinstance(pairs, _DeviceFusedHalfSchedule32):
            return self._runtime_interaction32_energy_forces_with_components(
                positions,
                cell,
                pairs,
            )
        if isinstance(pairs, NeighborTiles):
            return self._runtime_tile_energy_forces_with_components(
                positions,
                cell,
                pairs,
            )

        direct_space_pairs = self._validated_pme_direct_space_pairs(
            cell,
            pairs,
        )
        fused_direct = self._supports_fused_pme_direct(
            cell,
            direct_space_pairs,
        )
        if not fused_direct:
            return self._pme_energy_forces_with_components(
                positions,
                cell,
                direct_space_pairs,
            )

        (
            direct_energy,
            direct_forces,
            lj_energy,
            coulomb_real_energy,
        ) = fused_parameterized_pme_direct_components(
            positions,
            direct_space_pairs,
            mx.diag(cell.matrix),
            self.sigma,
            self.epsilon,
            self.charges,
            self._compact_aligned_lj_scales(direct_space_pairs),
            cutoff=self.cutoff,
            shift=self.lj_shift,
            switch_distance=self.switch_distance,
            coulomb_constant=self.coulomb_constant,
            alpha=self.pme_config.alpha,
        )
        del direct_energy
        exception_lj, exception_lj_forces = self._exception_lj_components(
            positions,
            cell,
        )
        dispersion_energy = self._dispersion_correction_energy(cell)
        lj_energy = lj_energy + exception_lj + dispersion_energy
        reciprocal_energy, reciprocal_forces = pme_coulomb_reciprocal_space_energy_forces(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.pme_config,
            include_self_correction=False,
            plan=self.pme_plan,
        )
        correction_energy, correction_forces, correction_components = (
            self._periodic_coulomb_correction_sums(positions, cell)
        )
        components = {
            "lj": lj_energy,
            "lj_dispersion_correction": dispersion_energy,
            **self._runtime_coulomb_components(
                cell,
                coulomb_real_energy,
                reciprocal_energy,
                correction_energy,
                correction_components,
            ),
        }
        forces = direct_forces + exception_lj_forces + reciprocal_forces + correction_forces
        return lj_energy + components["coulomb"], forces, components

    def _runtime_tile_energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell,
        tiles: NeighborTiles,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array | object]]:
        """Evaluate a pair-free diagnostic pass from exact spatial tiles."""

        binding = self._prepare_tile_force_binding(cell, None, tiles)
        if binding is NotImplemented or binding.tile_decline_reason is not None:
            msg = "exact spatial tiles do not support the requested PME diagnostic"
            raise ValueError(msg)
        lj_direct, coulomb_real_energy, direct_forces = _tile_parameterized_pme_direct_force_only(
            positions,
            tiles.atom_blocks,
            tiles.tile_blocks,
            tiles.member_mask,
            binding.tile_lj_enabled_mask,
            binding.tile_lj_one_four_mask,
            tiles.force_columns,
            tiles.force_group_starts,
            tiles.force_group_counts,
            binding.box_lengths_and_inverses,
            binding.half_sigma,
            binding.sqrt_epsilon,
            self.charges,
            cutoff=self.cutoff,
            shift=self.lj_shift,
            switch_distance=self.switch_distance,
            one_four_scale=self.lj_one_four_scale,
            coulomb_constant=self.coulomb_constant,
            alpha=self.pme_config.alpha,
            atom_type_ids=binding.tile_atom_type_ids,
            nbfix_type_sigma=binding.tile_nbfix_type_sigma,
            nbfix_type_epsilon=binding.tile_nbfix_type_epsilon,
            nbfix_type_count=binding.tile_nbfix_type_count,
            _return_energy=True,
        )
        exception_lj, exception_lj_forces = self._exception_lj_components(
            positions,
            cell,
        )
        dispersion_energy = self._dispersion_correction_energy(cell)
        lj_energy = lj_direct + exception_lj + dispersion_energy
        reciprocal_energy, reciprocal_forces = pme_coulomb_reciprocal_space_energy_forces(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.pme_config,
            include_self_correction=False,
            plan=self.pme_plan,
        )
        correction_energy, correction_forces, correction_components = (
            self._periodic_coulomb_correction_sums(positions, cell)
        )
        components = {
            "lj": lj_energy,
            "lj_dispersion_correction": dispersion_energy,
            **self._runtime_coulomb_components(
                cell,
                coulomb_real_energy,
                reciprocal_energy,
                correction_energy,
                correction_components,
            ),
        }
        forces = direct_forces + exception_lj_forces + reciprocal_forces + correction_forces
        return lj_energy + components["coulomb"], forces, components

    def _runtime_interaction32_energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell,
        schedule: _DeviceFusedHalfSchedule32,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array | object]]:
        """Evaluate a pair-free diagnostic pass from an Interaction32 schedule."""

        binding = self._prepare_interaction32_force_binding(cell, None, schedule)
        if binding is NotImplemented:
            msg = "Interaction32 schedule does not support the requested PME diagnostic"
            raise ValueError(msg)
        lj_direct, coulomb_real_energy, direct_forces = (
            self._direct_energy_forces_from_binding(positions, binding)
        )
        exception_lj, exception_lj_forces = self._exception_lj_components(
            positions,
            cell,
        )
        dispersion_energy = self._dispersion_correction_energy(cell)
        lj_energy = lj_direct + exception_lj + dispersion_energy
        reciprocal_energy, reciprocal_forces = pme_coulomb_reciprocal_space_energy_forces(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.pme_config,
            include_self_correction=False,
            plan=self.pme_plan,
        )
        correction_energy, correction_forces, correction_components = (
            self._periodic_coulomb_correction_sums(positions, cell)
        )
        components = {
            "lj": lj_energy,
            "lj_dispersion_correction": dispersion_energy,
            **self._runtime_coulomb_components(
                cell,
                coulomb_real_energy,
                reciprocal_energy,
                correction_energy,
                correction_components,
            ),
        }
        forces = direct_forces + exception_lj_forces + reciprocal_forces + correction_forces
        return lj_energy + components["coulomb"], forces, components

    def _sparse_pme_virial_tensor(
        self,
        positions: mx.array,
        cell: Cell,
        strain_centers: mx.array,
        *,
        dispersion_energy: mx.array,
        background_energy: mx.array,
    ) -> mx.array:
        """Return the full 3x3 molecular strain virial of sparse PME and volume terms.

        A molecular strain translates each atom with its geometric center.
        The periodic image also scales with the orthorhombic box. Contract
        each pair force with that displacement derivative before reduction
        so shared atoms need no reverse-mode scatter on Metal.
        """

        # For U = C / V, the negative derivative with respect to strain is U * I.
        volume_terms = (dispersion_energy + background_energy) * mx.eye(
            3,
            dtype=positions.dtype,
        )
        pairs = self._sparse_correction_pairs
        if pairs.shape[0] == 0:
            return volume_terms

        left, right = pairs[:, 0], pairs[:, 1]
        separation = positions[left] - positions[right]
        lengths = cell.lengths
        image_shift = lengths * mx.stop_gradient(mx.round(separation / lengths))
        displacement = separation - image_shift
        strain_displacement = strain_centers[left] - strain_centers[right] - image_shift
        r2 = mx.sum(displacement * displacement, axis=-1)
        safe_r2 = mx.where(r2 > 0.0, r2, 1.0)
        coulomb = self.coulomb_constant * self._sparse_correction_charge_products
        sigma = self._sparse_correction_lj_sigma
        epsilon = self._sparse_correction_lj_epsilon
        sigma2_over_r2 = sigma * sigma / safe_r2
        lj6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        scalar = (
            coulomb / (safe_r2 * mx.sqrt(safe_r2))
            + 24.0 * epsilon * (2.0 * lj6 * lj6 - lj6) / safe_r2
        )
        pair_forces = mx.where(r2 > 0.0, scalar, 0.0)[:, None] * displacement
        return (
            mx.sum(strain_displacement[:, :, None] * pair_forces[:, None, :], axis=0)
            + volume_terms
        )

    def _sparse_pme_virial_diagonal(
        self,
        positions: mx.array,
        cell: Cell,
        strain_centers: mx.array,
        *,
        dispersion_energy: mx.array,
        background_energy: mx.array,
    ) -> mx.array:
        """Return the diagonal molecular strain virial of sparse PME and volume terms."""

        return mx.diag(
            self._sparse_pme_virial_tensor(
                positions,
                cell,
                strain_centers,
                dispersion_energy=dispersion_energy,
                background_energy=background_energy,
            )
        )

    def _runtime_energy_forces_with_components_virial(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | None,
        *,
        masses: mx.array | None,
        molecule_ids: object | None,
        cutoff_strain_pairs: mx.array | None = None,
    ) -> (
        tuple[
            mx.array,
            mx.array,
            dict[str, mx.array | object],
            mx.array,
        ]
        | NotImplementedType
    ):
        """Return one fused recurring PME diagnostic evaluation or decline."""

        if (
            self.electrostatics != "pme"
            or cell is None
            or self.pme_config is None
            or not self.analytic_virial_supported
        ):
            return NotImplemented
        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        particle_count = int(positions.shape[0])
        if masses is not None and as_mx_array(masses).shape != (particle_count,):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        direct_space_pairs = self._validated_pme_direct_space_pairs(
            cell,
            pairs,
        )
        if not self._supports_fused_pme_direct(
            cell,
            direct_space_pairs,
        ):
            return NotImplemented

        (
            _,
            direct_forces,
            lj_energy,
            coulomb_real_energy,
            direct_atomic_virial,
        ) = fused_parameterized_pme_direct_components_virial(
            positions,
            direct_space_pairs,
            mx.diag(cell.matrix),
            self.sigma,
            self.epsilon,
            self.charges,
            self._compact_aligned_lj_scales(direct_space_pairs),
            cutoff=self.cutoff,
            shift=self.lj_shift,
            switch_distance=self.switch_distance,
            coulomb_constant=self.coulomb_constant,
            alpha=self.pme_config.alpha,
        )
        exception_lj, exception_lj_forces = self._exception_lj_components(
            positions,
            cell,
        )
        dispersion_energy = self._dispersion_correction_energy(cell)
        lj_energy = lj_energy + exception_lj + dispersion_energy
        (
            reciprocal_energy,
            reciprocal_forces,
            reciprocal_virial,
        ) = _pme_coulomb_reciprocal_energy_forces_virial(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.pme_config,
            plan=self.pme_plan,
            masses=masses,
            molecule_ids=molecule_ids,
        )
        correction_energy, correction_forces, correction_components = (
            self._periodic_coulomb_correction_sums(positions, cell)
        )
        components = {
            "lj": lj_energy,
            "lj_dispersion_correction": dispersion_energy,
            **self._runtime_coulomb_components(
                cell,
                coulomb_real_energy,
                reciprocal_energy,
                correction_energy,
                correction_components,
            ),
        }
        forces = direct_forces + exception_lj_forces + reciprocal_forces + correction_forces

        ids = normalize_molecule_ids(
            molecule_ids,
            particle_count=particle_count,
        )
        if np.array_equal(
            ids,
            np.arange(particle_count, dtype=np.int32),
        ):
            strain_centers = positions
            molecular_correction = mx.zeros((3, 3), dtype=positions.dtype)
        else:
            reduction = _MoleculeReduction.from_ids(ids, dtype=positions.dtype)
            strain_centers = reduction.centers_by_atom(positions)
            delta = strain_centers - positions
            molecular_correction = mx.sum(
                delta[:, :, None] * direct_forces[:, None, :],
                axis=0,
            )

        direct_virial_tensor = (
            mx.diag(direct_atomic_virial)
            if direct_atomic_virial.ndim == 1
            else direct_atomic_virial
        )
        sparse_virial = self._sparse_pme_virial_tensor(
            positions,
            cell,
            strain_centers,
            dispersion_energy=dispersion_energy,
            background_energy=components["coulomb_background"],
        )
        local_virial = direct_virial_tensor + molecular_correction + sparse_virial
        strain_pairs = cutoff_strain_pairs
        if strain_pairs is None:
            strain_pairs = self._compact_cutoff_strain_pairs(
                positions,
                cell=cell,
                strain_epsilon=1.0e-3,
            )
        elif (
            not isinstance(strain_pairs, mx.array)
            or strain_pairs.ndim != 2
            or strain_pairs.shape[1] != 2
        ):
            msg = "cutoff strain pairs must have shape (n_pairs, 2)"
            raise ValueError(msg)
        aligned_strain_lj_scales = self._compact_aligned_lj_scales(strain_pairs)
        needs_lj = not (
            self.lj_shift
            or self.switch_distance is not None
            or not bool(np.any(np.asarray(self.epsilon) != 0.0))
        )
        needs_coulomb = bool(np.any(np.asarray(self.charges) != 0.0))
        cutoff_correction = fused_pme_cutoff_correction_virial(
            positions,
            strain_centers,
            strain_pairs,
            mx.diag(cell.matrix),
            self.sigma,
            self.epsilon,
            self.charges,
            aligned_strain_lj_scales,
            cutoff=float(self.cutoff),
            strain_epsilon=1.0e-3,
            coulomb_constant=self.coulomb_constant,
            alpha=self.pme_config.alpha,
            include_lj=needs_lj,
            include_coulomb=needs_coulomb,
        )
        virial = local_virial + reciprocal_virial + cutoff_correction
        return lj_energy + components["coulomb"], forces, components, virial

    def _runtime_energy_forces_with_components_virial_reusing_pairs(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | None,
        *,
        masses: mx.array | None,
        molecule_ids: object | None,
        cutoff_strain_pairs: mx.array,
    ) -> (
        tuple[
            mx.array,
            mx.array,
            dict[str, mx.array | object],
            mx.array,
        ]
        | NotImplementedType
    ):
        """Evaluate diagnostics using a scheduler-proven complete pair set."""

        return self._runtime_energy_forces_with_components_virial(
            positions,
            cell,
            pairs,
            masses=masses,
            molecule_ids=molecule_ids,
            cutoff_strain_pairs=cutoff_strain_pairs,
        )

    def _runtime_forces(
        self,
        positions: mx.array,
        *,
        cell: Cell | None = None,
        pairs: mx.array | NeighborBlocks | None = None,
    ) -> mx.array | NotImplementedType:
        """Return the optimized recurring PME forces or decline safely."""

        if self.electrostatics != "pme" or cell is None or self.pme_config is None:
            return NotImplemented
        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        direct_space_pairs = self._validated_pme_direct_space_pairs(cell, pairs)
        if not self._supports_fused_pme_direct(cell, direct_space_pairs):
            return NotImplemented

        direct_forces = fused_parameterized_pme_direct_force_only(
            positions,
            direct_space_pairs,
            mx.diag(cell.matrix),
            self.sigma,
            self.epsilon,
            self.charges,
            self._compact_aligned_lj_scales(direct_space_pairs),
            cutoff=self.cutoff,
            shift=self.lj_shift,
            switch_distance=self.switch_distance,
            coulomb_constant=self.coulomb_constant,
            alpha=self.pme_config.alpha,
        )
        _, reciprocal_forces = pme_coulomb_reciprocal_space_energy_forces(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.pme_config,
            plan=self.pme_plan,
        )
        return (
            direct_forces
            + self._exception_lj_forces(positions, cell)
            + reciprocal_forces
            + self._periodic_coulomb_correction_forces(positions, cell)
        )

    def _prepare_force_binding(
        self,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | None,
    ) -> _NonbondedForceBinding | NotImplementedType:
        """Bind recurring fused PME state to one exact pair representation."""

        return self._prepare_force_binding_impl(cell, pairs, tiles=None)

    def _prepare_tile_force_binding(
        self,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | None,
        tiles: NeighborTiles,
    ) -> _NonbondedForceBinding | NotImplementedType:
        """Prepare tile topology ownership with an optional compact fallback."""

        return self._prepare_force_binding_impl(cell, pairs, tiles=tiles)

    def _prepare_interaction32_force_binding(
        self,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | None,
        schedule: _DeviceFusedHalfSchedule32,
    ) -> _NonbondedForceBinding | NotImplementedType:
        """Bind one generation-owned Interaction32 direct-force schedule."""

        del pairs
        if (
            self.electrostatics != "pme"
            or cell is None
            or not cell.is_orthorhombic
            or self.pme_config is None
            or self.pme_plan is None
            or self.cutoff is None
            or self.pme_config.real_cutoff is None
            or not np.isclose(
                float(self.cutoff),
                float(self.pme_config.real_cutoff),
                rtol=1e-6,
                atol=1e-7,
            )
            or int(self.nbfix_pairs.shape[0]) != 0
            or schedule.generation is None
            or schedule.atom_count != int(self.sigma.shape[0])
        ):
            return NotImplemented
        generation = schedule.generation
        if generation.topology_digest != self._interaction32_topology_digest:
            msg = "Interaction32 schedule topology does not match the nonbonded force term"
            raise ValueError(msg)
        cell_lengths = np.asarray(np.diag(np.asarray(cell.matrix)), dtype=np.float32)
        if not np.allclose(
            np.asarray(generation.box_lengths, dtype=np.float32),
            cell_lengths,
            rtol=0.0,
            atol=1.0e-6,
        ):
            msg = "Interaction32 schedule box does not match the nonbonded force term"
            raise ValueError(msg)
        report = pme_direct_space_policy_report(
            cell,
            config=self.pme_config,
            pairs=mx.zeros((0, 2), dtype=mx.int32),
            plan=self.pme_plan,
        )
        if not report["uses_shared_neighbor_policy"]:
            return NotImplemented
        identity = (
            *self._force_binding_context_identity(cell, None, None),
            "interaction32",
            builtins.id(schedule),
            generation.value,
            generation.topology_digest,
        )
        cache = self._force_binding_cache
        if cache is not None and cache.cache_identity == identity:
            return cache
        lj_invariants = self._prepared_lj_invariants_cache
        lj_identity = (builtins.id(self.sigma), builtins.id(self.epsilon))
        if lj_invariants is None or lj_invariants[:2] != lj_identity:
            half_sigma = 0.5 * self.sigma
            sqrt_epsilon = mx.sqrt(self.epsilon)
            mx.eval(half_sigma, sqrt_epsilon)
            lj_invariants = (*lj_identity, half_sigma, sqrt_epsilon)
            object.__setattr__(self, "_prepared_lj_invariants_cache", lj_invariants)
        box_cache = self._prepared_box_cache
        if box_cache is None or box_cache[0] is not cell:
            box_lengths = mx.diag(cell.matrix)
            box_lengths_and_inverses = mx.concatenate(
                (box_lengths, 1.0 / box_lengths),
            )
            mx.eval(box_lengths_and_inverses)
            box_cache = (cell, box_lengths_and_inverses)
            object.__setattr__(self, "_prepared_box_cache", box_cache)
        has_type_nbfix = int(self.nbfix_type_pairs.shape[0]) > 0
        cutoff_value = float(self.cutoff)
        switch_value = 0.0 if self.switch_distance is None else float(self.switch_distance)
        switch_width = (
            1.0 if self.switch_distance is None else cutoff_value - switch_value
        )
        alpha_value = float(self.pme_config.alpha)
        parameter_values = [
            cutoff_value * cutoff_value,
            float(bool(self.lj_shift)),
            float(self.switch_distance is not None),
            switch_value,
            switch_width,
            cutoff_value,
            float(self.coulomb_constant),
            alpha_value,
            float(2.0 * alpha_value / np.sqrt(np.pi)),
            1.0 / switch_width,
            float(self.lj_one_four_scale),
        ]
        if has_type_nbfix:
            parameter_values.append(float(self._nbfix_type_count))
        interaction32_params = mx.array(parameter_values, dtype=mx.float32)
        mx.eval(interaction32_params)
        binding = _NonbondedForceBinding(
            cell=cell,
            pairs=None,
            pme_plan=self.pme_plan,
            aligned_lj_scales=None,
            box_lengths_and_inverses=box_cache[1],
            half_sigma=lj_invariants[2],
            sqrt_epsilon=lj_invariants[3],
            cache_identity=identity,
            pair_force_ready=False,
            tile_atom_type_ids=self._nbfix_atom_type_ids if has_type_nbfix else None,
            tile_nbfix_type_sigma=(
                self._nbfix_type_sigma_table if has_type_nbfix else None
            ),
            tile_nbfix_type_epsilon=(
                self._nbfix_type_epsilon_table if has_type_nbfix else None
            ),
            tile_nbfix_type_count=self._nbfix_type_count,
            interaction32_schedule=schedule,
            interaction32_params=interaction32_params,
        )
        object.__setattr__(self, "_force_binding_cache", binding)
        return binding

    def _force_binding_context_identity(
        self,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | None,
        tiles: NeighborTiles | None,
    ) -> tuple[object, ...]:
        """Return every declared input that owns a prepared force binding."""

        return (
            None if cell is None else np.asarray(cell.matrix, dtype=np.float32).tobytes(),
            builtins.id(self.pme_plan),
            getattr(self.pme_plan, "fingerprint", None),
            builtins.id(self.topology),
            builtins.id(self.sigma),
            builtins.id(self.epsilon),
            builtins.id(self.charges),
            builtins.id(self.exception_pairs),
            builtins.id(self.exception_charge_products),
            builtins.id(self.exception_sigma),
            builtins.id(self.exception_epsilon),
            builtins.id(self.nbfix_pairs),
            builtins.id(self.nbfix_sigma),
            builtins.id(self.nbfix_epsilon),
            builtins.id(self._atom_type_ids),
            builtins.id(self.nbfix_type_sigma),
            builtins.id(self.nbfix_type_epsilon),
            builtins.id(self._nbfix_type_sigma_table),
            builtins.id(self._nbfix_type_epsilon_table),
            builtins.id(self._aligned_lj_exclusion_pairs),
            builtins.id(self._aligned_lj_one_four_pairs),
            repr(self.pme_config),
            self.cutoff,
            float(self.lj_one_four_scale),
            float(self.coulomb_one_four_scale),
            bool(self.lj_shift),
            self.switch_distance,
            str(mx.default_device()),
            None if pairs is None else str(pairs.dtype),
            str(self.sigma.dtype),
            "tiles" if tiles is not None else "pairs",
            builtins.id(pairs),
            None if tiles is None else builtins.id(tiles),
            None if tiles is None else tiles.generation,
        )

    def _prepare_force_binding_impl(
        self,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | None,
        *,
        tiles: NeighborTiles | None,
    ) -> _NonbondedForceBinding | NotImplementedType:
        """Build one generation-bounded compact binding with optional tile masks."""

        if (
            self.electrostatics != "pme"
            or cell is None
            or not cell.is_orthorhombic
            or self.pme_config is None
            or self.pme_plan is None
        ):
            return NotImplemented
        if tiles is not None and pairs is None:
            report = pme_direct_space_policy_report(
                cell,
                config=self.pme_config,
                pairs=mx.zeros((0, 2), dtype=mx.int32),
                plan=self.pme_plan,
            )
            if not report["uses_shared_neighbor_policy"]:
                reason = (
                    report.get("fallback_reason") or "pme_direct_space_shared_policy_unsupported"
                )
                msg = f"PME production direct-space shared tile policy unsupported: {reason}"
                raise ValueError(msg)
            direct_space_pairs = None
        else:
            direct_space_pairs = self._validated_pme_direct_space_pairs(cell, pairs)
        pair_force_ready = self._supports_fused_pme_direct(cell, direct_space_pairs)
        tile_force_ready = bool(
            tiles is not None and self._supports_fused_pme_tile_direct(cell, tiles)
        )
        if (
            not pair_force_ready
            and not tile_force_ready
            and not isinstance(direct_space_pairs, mx.array)
        ):
            return NotImplemented
        identity = self._force_binding_context_identity(
            cell,
            direct_space_pairs,
            tiles,
        )
        cache = self._force_binding_cache
        if cache is not None and cache.cache_identity == identity:
            return cache
        lj_invariants = self._prepared_lj_invariants_cache
        lj_identity = (builtins.id(self.sigma), builtins.id(self.epsilon))
        if lj_invariants is None or lj_invariants[:2] != lj_identity:
            half_sigma = 0.5 * self.sigma
            sqrt_epsilon = mx.sqrt(self.epsilon)
            mx.eval(half_sigma, sqrt_epsilon)
            lj_invariants = (*lj_identity, half_sigma, sqrt_epsilon)
            object.__setattr__(
                self,
                "_prepared_lj_invariants_cache",
                lj_invariants,
            )
        box_cache = self._prepared_box_cache
        if box_cache is None or box_cache[0] is not cell:
            box_lengths = mx.diag(cell.matrix)
            box_lengths_and_inverses = mx.concatenate(
                (box_lengths, 1.0 / box_lengths),
            )
            mx.eval(box_lengths_and_inverses)
            box_cache = (cell, box_lengths_and_inverses)
            object.__setattr__(self, "_prepared_box_cache", box_cache)
        tile_lj_enabled_mask = None
        tile_lj_one_four_mask = None
        if tiles is not None:
            tile_lj_enabled_mask, tile_lj_one_four_mask = self._tile_aligned_lj_masks(
                tiles,
            )
        binding = _NonbondedForceBinding(
            cell=cell,
            pairs=direct_space_pairs,
            pme_plan=self.pme_plan,
            aligned_lj_scales=(
                None if tile_force_ready else self._compact_aligned_lj_scales(direct_space_pairs)
            ),
            box_lengths_and_inverses=box_cache[1],
            half_sigma=lj_invariants[2],
            sqrt_epsilon=lj_invariants[3],
            cache_identity=identity,
            pair_force_ready=pair_force_ready,
            tile_geometry=tiles,
            tile_lj_enabled_mask=tile_lj_enabled_mask,
            tile_lj_one_four_mask=tile_lj_one_four_mask,
            tile_atom_type_ids=(
                self._atom_type_ids if int(self.nbfix_type_pairs.shape[0]) > 0 else None
            ),
            tile_nbfix_type_sigma=(
                self._nbfix_type_sigma_table if int(self.nbfix_type_pairs.shape[0]) > 0 else None
            ),
            tile_nbfix_type_epsilon=(
                self._nbfix_type_epsilon_table if int(self.nbfix_type_pairs.shape[0]) > 0 else None
            ),
            tile_nbfix_type_count=self._nbfix_type_count,
            tile_decline_reason=(
                None
                if tiles is None
                else (
                    None
                    if tile_force_ready
                    else (
                        "tile_pair_kernel_unsupported"
                        if not pair_force_ready
                        else "tile_force_schedule_unavailable"
                    )
                )
            ),
        )
        object.__setattr__(self, "_force_binding_cache", binding)
        return binding

    def _prepared_sparse_correction_forces(
        self,
        positions: mx.array,
        binding: _NonbondedForceBinding,
    ) -> mx.array:
        """Evaluate recurring PME sparse corrections through one GPU force buffer."""

        if "gpu" not in str(mx.default_device()).lower() or not binding.cell.is_orthorhombic:
            return self._exception_lj_forces(
                positions,
                binding.cell,
            ) + self._periodic_coulomb_correction_forces(
                positions,
                binding.cell,
            )
        return fused_sparse_pme_correction_forces(
            positions,
            self._sparse_correction_pairs,
            binding.box_lengths_and_inverses,
            self._sparse_correction_charge_products,
            self._sparse_correction_lj_sigma,
            self._sparse_correction_lj_epsilon,
            coulomb_constant=self.coulomb_constant,
        )

    def _fused_sparse_pme_correction_binding(
        self,
        binding: _NonbondedForceBinding,
    ) -> _FusedSparsePMECorrectionBinding | None:
        """Expose validated sparse PME inputs to a shared Metal force dispatch."""

        if (
            "gpu" not in str(mx.default_device()).lower()
            or not isinstance(binding, _NonbondedForceBinding)
            or not binding.cell.is_orthorhombic
        ):
            return None
        return _FusedSparsePMECorrectionBinding(
            pairs=self._sparse_correction_pairs,
            charge_products=self._sparse_correction_charge_products,
            lj_sigma=self._sparse_correction_lj_sigma,
            lj_epsilon=self._sparse_correction_lj_epsilon,
            coulomb_constant=self.coulomb_constant,
        )

    def _forces_from_binding(
        self,
        positions: mx.array,
        binding: _NonbondedForceBinding,
    ) -> mx.array:
        """Evaluate forces from a setup-validated fused PME binding."""

        if not isinstance(binding, _NonbondedForceBinding):
            msg = "nonbonded force binding has an incompatible type"
            raise TypeError(msg)
        if not binding.pair_force_ready and binding.tile_decline_reason is not None:
            return NotImplemented
        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)

        return self._forces_from_binding_without_sparse_corrections(
            positions,
            binding,
        ) + self._prepared_sparse_correction_forces(
            positions,
            binding,
        )

    def _forces_from_binding_without_sparse_corrections(
        self,
        positions: mx.array,
        binding: _NonbondedForceBinding,
    ) -> mx.array:
        """Evaluate prepared PME forces whose sparse corrections have another owner."""

        direct_forces = self._direct_forces_from_binding(positions, binding)
        reciprocal_forces = _prepared_pme_reciprocal_space_forces(
            positions,
            self.charges,
            binding.pme_plan,
        )
        return direct_forces + reciprocal_forces

    def _neighbor_dependent_forces_from_binding(
        self,
        positions: mx.array,
        binding: _NonbondedForceBinding,
    ) -> mx.array:
        """Evaluate only the neighbor-list-dependent direct forces from a PME binding."""

        if not isinstance(binding, _NonbondedForceBinding):
            msg = "nonbonded force binding has an incompatible type"
            raise TypeError(msg)
        if not binding.pair_force_ready and binding.tile_decline_reason is not None:
            return NotImplemented
        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        return self._direct_forces_from_binding(positions, binding)

    def _neighbor_independent_forces_from_binding(
        self,
        positions: mx.array,
        binding: _NonbondedForceBinding,
        *,
        include_sparse_corrections: bool = True,
        base_forces: mx.array | None = None,
    ) -> mx.array:
        """Evaluate reciprocal PME forces and optional sparse corrections without neighbors."""

        if not isinstance(binding, _NonbondedForceBinding):
            msg = "nonbonded force binding has an incompatible type"
            raise TypeError(msg)
        if not binding.pair_force_ready and binding.tile_decline_reason is not None:
            return NotImplemented
        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        reciprocal_forces = _prepared_pme_reciprocal_space_forces(
            positions,
            self.charges,
            binding.pme_plan,
            base_forces=base_forces,
        )
        if not include_sparse_corrections:
            return reciprocal_forces
        return reciprocal_forces + self._prepared_sparse_correction_forces(
            positions,
            binding,
        )

    def _direct_forces_from_binding(
        self,
        positions: mx.array,
        binding: _NonbondedForceBinding,
    ) -> mx.array:
        """Evaluate the admitted spatial-tile or compact-pair direct route."""

        interaction32 = binding.interaction32_schedule
        if interaction32 is not None:
            generation = interaction32.generation
            if generation is None:
                msg = "Interaction32 binding requires generation ownership"
                raise RuntimeError(msg)
            return _fused_half32_direct_force_only(
                positions,
                interaction32,
                binding.box_lengths_and_inverses,
                binding.half_sigma,
                binding.sqrt_epsilon,
                self.charges,
                cutoff=self.cutoff,
                shift=self.lj_shift,
                switch_distance=self.switch_distance,
                one_four_scale=self.lj_one_four_scale,
                coulomb_constant=self.coulomb_constant,
                alpha=self.pme_config.alpha,
                atom_type_ids=binding.tile_atom_type_ids,
                nbfix_type_sigma=binding.tile_nbfix_type_sigma,
                nbfix_type_epsilon=binding.tile_nbfix_type_epsilon,
                nbfix_type_count=binding.tile_nbfix_type_count,
                expected_generation=generation.value,
                _cached_params=binding.interaction32_params,
            )
        tiles = binding.tile_geometry
        if (
            tiles is not None
            and binding.tile_decline_reason is None
            and binding.tile_lj_enabled_mask is not None
            and binding.tile_lj_one_four_mask is not None
        ):
            return _tile_parameterized_pme_direct_force_only(
                positions,
                tiles.atom_blocks,
                tiles.tile_blocks,
                tiles.member_mask,
                binding.tile_lj_enabled_mask,
                binding.tile_lj_one_four_mask,
                tiles.force_columns,
                tiles.force_group_starts,
                tiles.force_group_counts,
                binding.box_lengths_and_inverses,
                binding.half_sigma,
                binding.sqrt_epsilon,
                self.charges,
                cutoff=self.cutoff,
                shift=self.lj_shift,
                switch_distance=self.switch_distance,
                one_four_scale=self.lj_one_four_scale,
                coulomb_constant=self.coulomb_constant,
                alpha=self.pme_config.alpha,
                atom_type_ids=binding.tile_atom_type_ids,
                nbfix_type_sigma=binding.tile_nbfix_type_sigma,
                nbfix_type_epsilon=binding.tile_nbfix_type_epsilon,
                nbfix_type_count=binding.tile_nbfix_type_count,
            )
        if binding.pairs is None:
            msg = "compact-pair fallback requires explicit pairs"
            raise RuntimeError(msg)
        if not binding.pair_force_ready:
            _, lj_forces = self._regular_lj_components(
                positions,
                binding.cell,
                binding.pairs,
            )
            _, coulomb_direct_forces = pme_coulomb_direct_space_energy_forces(
                positions,
                self.charges,
                binding.cell,
                coulomb_constant=self.coulomb_constant,
                config=self.pme_config,
                pairs=binding.pairs,
                plan=binding.pme_plan,
            )
            return lj_forces + coulomb_direct_forces
        if binding.aligned_lj_scales is None:
            msg = "compact-pair fallback requires aligned LJ scales"
            raise RuntimeError(msg)
        return _prepared_parameterized_pme_direct_force_only(
            positions,
            binding.pairs,
            binding.box_lengths_and_inverses,
            binding.half_sigma,
            binding.sqrt_epsilon,
            self.charges,
            binding.aligned_lj_scales,
            cutoff=self.cutoff,
            shift=self.lj_shift,
            switch_distance=self.switch_distance,
            coulomb_constant=self.coulomb_constant,
            alpha=self.pme_config.alpha,
        )

    def _direct_energy_forces_from_binding(
        self,
        positions: mx.array,
        binding: _NonbondedForceBinding,
    ) -> tuple[mx.array, mx.array | EnergySum, mx.array]:
        """Evaluate direct LJ energy, direct Coulomb energy, and forces from a binding."""

        interaction32 = binding.interaction32_schedule
        if interaction32 is not None:
            generation = interaction32.generation
            if generation is None:
                msg = "Interaction32 binding requires generation ownership"
                raise RuntimeError(msg)
            lj_energy, coulomb_energy, forces = _fused_half32_direct_energy_forces(
                positions,
                interaction32,
                binding.box_lengths_and_inverses,
                binding.half_sigma,
                binding.sqrt_epsilon,
                self.charges,
                cutoff=self.cutoff,
                shift=self.lj_shift,
                switch_distance=self.switch_distance,
                one_four_scale=self.lj_one_four_scale,
                coulomb_constant=self.coulomb_constant,
                alpha=self.pme_config.alpha,
                atom_type_ids=binding.tile_atom_type_ids,
                nbfix_type_sigma=binding.tile_nbfix_type_sigma,
                nbfix_type_epsilon=binding.tile_nbfix_type_epsilon,
                nbfix_type_count=binding.tile_nbfix_type_count,
                expected_generation=generation.value,
                return_components=True,
                _cached_params=binding.interaction32_params,
            )
            return lj_energy.value(), coulomb_energy, forces
        tiles = binding.tile_geometry
        if (
            tiles is not None
            and binding.tile_decline_reason is None
            and binding.tile_lj_enabled_mask is not None
            and binding.tile_lj_one_four_mask is not None
        ):
            return _tile_parameterized_pme_direct_force_only(
                positions,
                tiles.atom_blocks,
                tiles.tile_blocks,
                tiles.member_mask,
                binding.tile_lj_enabled_mask,
                binding.tile_lj_one_four_mask,
                tiles.force_columns,
                tiles.force_group_starts,
                tiles.force_group_counts,
                binding.box_lengths_and_inverses,
                binding.half_sigma,
                binding.sqrt_epsilon,
                self.charges,
                cutoff=self.cutoff,
                shift=self.lj_shift,
                switch_distance=self.switch_distance,
                one_four_scale=self.lj_one_four_scale,
                coulomb_constant=self.coulomb_constant,
                alpha=self.pme_config.alpha,
                atom_type_ids=binding.tile_atom_type_ids,
                nbfix_type_sigma=binding.tile_nbfix_type_sigma,
                nbfix_type_epsilon=binding.tile_nbfix_type_epsilon,
                nbfix_type_count=binding.tile_nbfix_type_count,
                _return_energy=True,
            )
        msg = "direct energy-force binding requires an Interaction32 or spatial-tile schedule"
        raise RuntimeError(msg)

    def _profile_forces_from_binding(
        self,
        positions: mx.array,
        binding: _NonbondedForceBinding,
        route_profiler,
    ) -> mx.array:
        """Evaluate one prepared PME force call with exclusive route barriers."""

        if not isinstance(binding, _NonbondedForceBinding):
            msg = "nonbonded force binding has an incompatible type"
            raise TypeError(msg)
        if not binding.pair_force_ready and binding.tile_decline_reason is not None:
            return NotImplemented
        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)

        direct_started = route_profiler.start()
        direct_forces = self._direct_forces_from_binding(positions, binding)
        route_profiler.finish(
            (
                "direct_interaction32"
                if binding.interaction32_schedule is not None
                else (
                    "direct_spatial_tiles"
                    if binding.tile_geometry is not None and binding.tile_decline_reason is None
                    else "direct_lj_screened_coulomb"
                )
            ),
            direct_started,
            direct_forces,
        )

        reciprocal_started = route_profiler.start()
        reciprocal_forces = _prepared_pme_reciprocal_space_forces(
            positions,
            self.charges,
            binding.pme_plan,
        )
        route_profiler.finish(
            "reciprocal_pme",
            reciprocal_started,
            reciprocal_forces,
        )

        correction_started = route_profiler.start()
        correction_forces = self._prepared_sparse_correction_forces(
            positions,
            binding,
        )
        route_profiler.finish(
            "pme_exceptions_corrections",
            correction_started,
            correction_forces,
        )

        aggregation_started = route_profiler.start()
        forces = direct_forces + reciprocal_forces + correction_forces
        route_profiler.finish(
            "pme_force_aggregation",
            aggregation_started,
            forces,
        )
        return forces

    def _profile_forces_from_binding_without_sparse_corrections(
        self,
        positions: mx.array,
        binding: _NonbondedForceBinding,
        route_profiler,
    ) -> mx.array:
        """Profile prepared PME forces whose sparse work has another owner."""

        if not isinstance(binding, _NonbondedForceBinding):
            msg = "nonbonded force binding has an incompatible type"
            raise TypeError(msg)
        if not binding.pair_force_ready and binding.tile_decline_reason is not None:
            return NotImplemented
        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)

        direct_started = route_profiler.start()
        direct_forces = self._direct_forces_from_binding(positions, binding)
        route_profiler.finish(
            (
                "direct_interaction32"
                if binding.interaction32_schedule is not None
                else (
                    "direct_spatial_tiles"
                    if binding.tile_geometry is not None and binding.tile_decline_reason is None
                    else "direct_lj_screened_coulomb"
                )
            ),
            direct_started,
            direct_forces,
        )

        reciprocal_started = route_profiler.start()
        reciprocal_forces = _prepared_pme_reciprocal_space_forces(
            positions,
            self.charges,
            binding.pme_plan,
        )
        route_profiler.finish(
            "reciprocal_pme",
            reciprocal_started,
            reciprocal_forces,
        )

        aggregation_started = route_profiler.start()
        forces = direct_forces + reciprocal_forces
        route_profiler.finish(
            "pme_force_aggregation",
            aggregation_started,
            forces,
        )
        return forces

    def _pme_energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | NeighborTiles | _DeviceFusedHalfSchedule32 | None,
    ) -> tuple[mx.array, mx.array]:
        if cell is None:
            msg = "PME electrostatics requires a periodic cell"
            raise ValueError(msg)
        if self.pme_config is None:
            msg = "PME electrostatics requires pme_config"
            raise ValueError(msg)
        if isinstance(pairs, _DeviceFusedHalfSchedule32):
            energy, forces, _ = self._runtime_interaction32_energy_forces_with_components(
                positions,
                cell,
                pairs,
            )
            return energy, forces
        if isinstance(pairs, NeighborTiles):
            energy, forces, _ = self._runtime_tile_energy_forces_with_components(
                positions,
                cell,
                pairs,
            )
            return energy, forces

        direct_space_pairs = self._validated_pme_direct_space_pairs(cell, pairs)
        fused_direct = self._supports_fused_pme_direct(
            cell,
            direct_space_pairs,
        )
        if fused_direct:
            energy, forces, _ = self._runtime_energy_forces_with_components(
                positions, cell, direct_space_pairs
            )
            return energy, forces
        lj_energy, lj_forces = self._regular_lj_components(
            positions,
            cell,
            direct_space_pairs,
        )
        pme_energy, pme_forces = pme_coulomb_total_energy_forces(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.pme_config,
            direct_space_pairs=direct_space_pairs,
            plan=self.pme_plan,
        )
        exception_lj, exception_lj_forces = self._exception_lj_components(positions, cell)
        dispersion_energy = self._dispersion_correction_energy(cell)
        correction_energy, correction_forces, _ = self._periodic_coulomb_corrections(
            positions,
            cell,
        )
        return (
            lj_energy + pme_energy + exception_lj + dispersion_energy + correction_energy,
            lj_forces + pme_forces + exception_lj_forces + correction_forces,
        )

    def _pme_direct_space_energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | None,
    ) -> tuple[mx.array, mx.array]:
        if cell is None:
            msg = "PME electrostatics requires a periodic cell"
            raise ValueError(msg)
        if self.pme_config is None:
            msg = "PME electrostatics requires pme_config"
            raise ValueError(msg)

        direct_space_pairs = self._validated_pme_direct_space_pairs(cell, pairs)
        lj_energy, lj_forces = self._regular_lj_components(
            positions,
            cell,
            direct_space_pairs,
        )
        exception_lj, exception_lj_forces = self._exception_lj_components(positions, cell)
        dispersion_energy = self._dispersion_correction_energy(cell)
        direct_energy, direct_forces = pme_coulomb_direct_space_energy_forces(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.pme_config,
            pairs=direct_space_pairs,
            plan=self.pme_plan,
        )
        correction_energy, correction_forces, _ = self._periodic_coulomb_corrections(
            positions,
            cell,
        )
        return (
            lj_energy + exception_lj + dispersion_energy + direct_energy + correction_energy,
            lj_forces + exception_lj_forces + direct_forces + correction_forces,
        )

    def _pme_reciprocal_space_energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: mx.array | NeighborBlocks | None,
    ) -> tuple[mx.array, mx.array]:
        if cell is None:
            msg = "PME electrostatics requires a periodic cell"
            raise ValueError(msg)
        if pairs is not None:
            msg = "PME electrostatics requires full-system evaluation"
            raise ValueError(msg)
        if self.pme_config is None:
            msg = "PME electrostatics requires pme_config"
            raise ValueError(msg)
        return pme_coulomb_reciprocal_space_energy_forces(
            positions,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.pme_config,
            plan=self.pme_plan,
        )

    def _validated_pme_direct_space_pairs(
        self,
        cell: Cell,
        pairs: mx.array | NeighborBlocks | None,
    ) -> mx.array | NeighborBlocks | None:
        if pairs is None:
            return None
        if self.pme_config is None:
            msg = "PME electrostatics requires pme_config"
            raise ValueError(msg)
        cache = self._pme_direct_space_cache
        if (
            cache is not None
            and cache[0] is cell
            and cache[1] is pairs
            and cache[2] is self.pme_plan
        ):
            return pairs
        report = pme_direct_space_policy_report(
            cell,
            config=self.pme_config,
            pairs=pairs,
            plan=self.pme_plan,
        )
        if report["uses_shared_neighbor_policy"]:
            object.__setattr__(
                self,
                "_pme_direct_space_cache",
                (cell, pairs, self.pme_plan),
            )
            return pairs
        reason = report.get("fallback_reason") or "pme_direct_space_shared_policy_unsupported"
        msg = f"PME production direct-space shared pair policy unsupported: {reason}"
        raise ValueError(msg)

    def _regular_lj_components_with_virial(
        self,
        positions: mx.array,
        cell: Cell,
        pairs: mx.array | NeighborBlocks | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return regular LJ energy, forces, and atomic 3x3 pair virial."""

        if isinstance(pairs, NeighborBlocks):
            if pairs.candidate_count == 0:
                return (
                    _zero_energy(positions),
                    mx.zeros_like(positions),
                    mx.zeros((3, 3), dtype=positions.dtype),
                )
            i = pairs.left
            j = pairs.right
            displacement = cell.minimum_image(positions[i] - positions[j])
            topology_mask, lj_scales, _ = self._block_masks_and_scales(pairs)
            r2 = mx.sum(displacement * displacement, axis=-1)
            pair_mask = topology_mask & (r2 > 0.0)
            if self.cutoff is not None:
                pair_mask = pair_mask & (r2 < self.cutoff * self.cutoff)
            safe_r2 = mx.where(pair_mask, r2, 1.0)
            distance = mx.sqrt(safe_r2)
            sigma_ij, epsilon_ij = self._mixed_block_parameters(i, j)
            sigma2_over_r2 = (sigma_ij * sigma_ij) / safe_r2
            inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
            inv_r12 = inv_r6 * inv_r6
            pair_energy = 4.0 * epsilon_ij * (inv_r12 - inv_r6)
            if self.lj_shift and self.cutoff is not None:
                sigma2_over_rc2 = (sigma_ij * sigma_ij) / (self.cutoff * self.cutoff)
                inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
                inv_rc12 = inv_rc6 * inv_rc6
                pair_energy = pair_energy - 4.0 * epsilon_ij * (inv_rc12 - inv_rc6)
            switch, switch_derivative = self._switch(distance)
            unswitched_pair_energy = pair_energy
            pair_energy = mx.where(pair_mask, pair_energy * switch * lj_scales, 0.0)
            scalar = (
                24.0 * epsilon_ij * (2.0 * inv_r12 - inv_r6) / safe_r2 * switch
                - unswitched_pair_energy * switch_derivative / distance
            )
            scalar = mx.where(pair_mask, scalar * lj_scales, 0.0)
            pair_forces = scalar[..., None] * displacement
            flat_i = mx.reshape(i, (-1,))
            flat_j = mx.reshape(j, (-1,))
            flat_disp = mx.reshape(displacement, (-1, 3))
            flat_forces = mx.reshape(pair_forces, (-1, 3))
            forces = mx.zeros_like(positions).at[flat_i].add(flat_forces).at[flat_j].add(
                -flat_forces
            )
            virial = mx.sum(flat_disp[:, :, None] * flat_forces[:, None, :], axis=0)
            return mx.sum(pair_energy), forces, virial

        pair_indices, lj_scales, _ = self._pairs_and_scales(positions, pairs, cell=cell)
        if pair_indices.shape[0] == 0:
            return (
                _zero_energy(positions),
                mx.zeros_like(positions),
                mx.zeros((3, 3), dtype=positions.dtype),
            )
        i = pair_indices[:, 0]
        j = pair_indices[:, 1]
        displacement = cell.minimum_image(positions[i] - positions[j])
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = r2 > 0.0
        if self.cutoff is not None:
            pair_mask = pair_mask & (r2 < self.cutoff * self.cutoff)
        safe_r2 = mx.where(pair_mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)
        sigma_ij, epsilon_ij = self.mixed_pair_parameters(pair_indices)
        sigma2_over_r2 = (sigma_ij * sigma_ij) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        pair_energy = 4.0 * epsilon_ij * (inv_r12 - inv_r6)
        if self.lj_shift and self.cutoff is not None:
            sigma2_over_rc2 = (sigma_ij * sigma_ij) / (self.cutoff * self.cutoff)
            inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
            inv_rc12 = inv_rc6 * inv_rc6
            pair_energy = pair_energy - 4.0 * epsilon_ij * (inv_rc12 - inv_rc6)
        switch, switch_derivative = self._switch(distance)
        unswitched_pair_energy = pair_energy
        pair_energy = mx.where(pair_mask, pair_energy * switch * lj_scales, 0.0)
        scalar = (
            24.0 * epsilon_ij * (2.0 * inv_r12 - inv_r6) / safe_r2 * switch
            - unswitched_pair_energy * switch_derivative / distance
        )
        scalar = mx.where(pair_mask, scalar * lj_scales, 0.0)
        pair_forces = scalar[:, None] * displacement
        forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
        virial = mx.sum(displacement[:, :, None] * pair_forces[:, None, :], axis=0)
        return mx.sum(pair_energy), forces, virial

    def _exception_lj_components_with_virial(
        self,
        positions: mx.array,
        cell: Cell,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return explicit exception LJ energy, forces, and atomic 3x3 virial."""

        if not self.has_exceptions:
            return (
                _zero_energy(positions),
                mx.zeros_like(positions),
                mx.zeros((3, 3), dtype=positions.dtype),
            )
        pairs = self.exception_pairs
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = cell.minimum_image(positions[i] - positions[j])
        r2 = mx.sum(displacement * displacement, axis=-1)
        mask = r2 > 0.0
        safe_r2 = mx.where(mask, r2, 1.0)
        sigma2_over_r2 = (self.exception_sigma * self.exception_sigma) / safe_r2
        inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
        inv_r12 = inv_r6 * inv_r6
        lj_pair_energy = mx.where(mask, 4.0 * self.exception_epsilon * (inv_r12 - inv_r6), 0.0)
        scalar = mx.where(
            mask,
            24.0 * self.exception_epsilon * (2.0 * inv_r12 - inv_r6) / safe_r2,
            0.0,
        )
        pair_forces = scalar[:, None] * displacement
        forces = _sum_atom_vectors(positions, (i, pair_forces), (j, -pair_forces))
        virial = mx.sum(displacement[:, :, None] * pair_forces[:, None, :], axis=0)
        return mx.sum(lj_pair_energy), forces, virial

    def _bare_coulomb_components_with_virial(
        self,
        positions: mx.array,
        cell: Cell,
        pairs: mx.array,
        charge_products: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return bare Coulomb pair energy, forces, and atomic 3x3 virial."""

        if pairs.shape[0] == 0:
            return (
                _zero_energy(positions),
                mx.zeros_like(positions),
                mx.zeros((3, 3), dtype=positions.dtype),
            )
        i = pairs[:, 0]
        j = pairs[:, 1]
        displacement = cell.minimum_image(positions[i] - positions[j])
        r2 = mx.sum(displacement * displacement, axis=-1)
        mask = r2 > 0.0
        safe_r2 = mx.where(mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)
        pair_energy = mx.where(mask, self.coulomb_constant * charge_products / distance, 0.0)
        scalar = mx.where(
            mask,
            self.coulomb_constant * charge_products / (safe_r2 * distance),
            0.0,
        )
        pair_forces = scalar[:, None] * displacement
        forces = _sum_atom_vectors(positions, (i, pair_forces), (j, -pair_forces))
        virial = mx.sum(displacement[:, :, None] * pair_forces[:, None, :], axis=0)
        return mx.sum(pair_energy), forces, virial

    def _periodic_coulomb_corrections_with_virial(
        self,
        positions: mx.array,
        cell: Cell,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return exclusion, exception, and 1-4 Coulomb energy, forces, and 3x3 virial."""

        correction_pairs = self._ewald_correction_pairs()
        correction_energy, correction_forces, correction_virial = (
            self._bare_coulomb_components_with_virial(
                positions,
                cell,
                correction_pairs,
                self._ewald_correction_charge_products,
            )
        )
        exception_energy, exception_forces, exception_virial = (
            self._bare_coulomb_components_with_virial(
                positions,
                cell,
                self.exception_pairs,
                self.exception_charge_products,
            )
        )
        one_four_pairs = self._ewald_one_four_pairs()
        one_four_energy, one_four_forces, one_four_virial = (
            self._bare_coulomb_components_with_virial(
                positions,
                cell,
                one_four_pairs,
                self._ewald_one_four_charge_products,
            )
        )
        return (
            correction_energy + exception_energy + one_four_energy,
            correction_forces + exception_forces + one_four_forces,
            correction_virial + exception_virial + one_four_virial,
        )

    def energy_forces_virial(
        self,
        positions: mx.array,
        cell: Cell,
        pairs: object | None = None,
        *,
        masses: mx.array | None = None,
        molecule_ids: object | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return energy, forces, and exact full 3x3 analytic virial tensor.

        Works on both orthorhombic and general invertible triclinic cells.
        Includes direct LJ and Coulomb pairs, exclusions, 1-4 corrections,
        explicit exceptions, reciprocal PME, neutralizing background plasma,
        and long-range dispersion tail virials.

        Args:
            positions: Particle coordinates, shape ``(n_atoms, 3)``.
            cell: Periodic orthorhombic or triclinic cell.
            pairs: Optional neighbor pairs or neighbor blocks.
            masses: Optional per-particle masses for boundary validation.
            molecule_ids: Optional contiguous per-particle molecule identifiers
                for rigid molecular strain virials.

        Returns:
            An ``(energy, forces, virial)`` tuple where ``virial`` has shape
            ``(3, 3)`` and equals ``-dE/d_eps`` under ``H -> H (I + eps)``.

        Raises:
            ValueError: If this configuration lacks analytic virial support or
                if inputs are invalid.
        """

        if not self.analytic_virial_supported:
            msg = "nonbonded configuration lacks analytic virial support"
            raise ValueError(msg)
        if not isinstance(cell, Cell):
            msg = "energy_forces_virial requires a periodic Cell"
            raise ValueError(msg)
        positions_mx = as_mx_array(positions, dtype=mx.float32)
        particle_count = int(positions_mx.shape[0])
        if masses is not None and as_mx_array(masses).shape != (particle_count,):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)

        pair_data = pairs
        if isinstance(pair_data, (NeighborTiles, _DeviceFusedHalfSchedule32)):
            pair_data = self._compact_cutoff_strain_pairs(
                positions_mx,
                cell=cell,
                strain_epsilon=1.0e-3,
            )
        elif pair_data is not None and not isinstance(pair_data, NeighborBlocks):
            pair_data = mx.array(pair_data, dtype=mx.int32)

        if self.electrostatics != "pme":
            energy, forces = self.energy_forces(positions_mx, cell, pair_data)
            virial = full_strain_virial(
                positions_mx,
                cell,
                lambda strained_pos, strained_cell: self.energy_forces(
                    strained_pos,
                    strained_cell,
                    pair_data,
                )[0],
                masses=masses,
                molecule_ids=molecule_ids,
            )
            return energy, forces, virial

        if self.pme_config is None:
            msg = "analytic PME virial requires pme_config"
            raise ValueError(msg)
        direct_space_pairs = self._validated_pme_direct_space_pairs(cell, pair_data)
        _, _, _, heights_np, volume_f64 = _validated_plan_cell(cell)
        real_cutoff = _resolve_real_cutoff(self.pme_config, heights_np)

        lj_energy, lj_forces, lj_virial_atom = self._regular_lj_components_with_virial(
            positions_mx,
            cell,
            direct_space_pairs,
        )
        exc_lj_energy, exc_lj_forces, exc_lj_virial_atom = (
            self._exception_lj_components_with_virial(positions_mx, cell)
        )
        dispersion_energy = self._dispersion_correction_energy(cell)
        direct_energy, direct_forces, direct_virial_atom, _ = (
            _real_space_energy_forces_virial_with_policy_mx(
                cell.wrap(positions_mx),
                self.charges,
                cell,
                heights_np,
                alpha=self.pme_config.alpha,
                cutoff=real_cutoff,
                coulomb_constant=self.coulomb_constant,
                pairs=direct_space_pairs,
            )
        )
        corr_energy, corr_forces, corr_virial_atom = (
            self._periodic_coulomb_corrections_with_virial(positions_mx, cell)
        )
        rec_energy, rec_forces, rec_virial = _pme_coulomb_reciprocal_energy_forces_virial(
            positions_mx,
            self.charges,
            cell,
            coulomb_constant=self.coulomb_constant,
            config=self.pme_config,
            plan=self.pme_plan,
            masses=masses,
            molecule_ids=molecule_ids,
        )
        self_energy = (
            -float(self.coulomb_constant)
            * self.pme_config.alpha
            / float(np.sqrt(np.pi))
            * mx.sum(self.charges * self.charges)
        )
        background_energy = _neutralizing_plasma_energy_mx(
            self.charges,
            volume=volume_f64,
            alpha=self.pme_config.alpha,
            coulomb_constant=self.coulomb_constant,
            background_policy=self.pme_config.background_policy,
        )
        volume_virial = (dispersion_energy + background_energy) * mx.eye(3, dtype=mx.float32)

        nonrec_forces = lj_forces + exc_lj_forces + direct_forces + corr_forces
        nonrec_virial = (
            lj_virial_atom
            + exc_lj_virial_atom
            + direct_virial_atom
            + corr_virial_atom
            + volume_virial
        )
        ids = normalize_molecule_ids(molecule_ids, particle_count=particle_count)
        if not np.array_equal(ids, np.arange(particle_count, dtype=np.int32)):
            reduction = _MoleculeReduction.from_ids(ids, dtype=positions_mx.dtype)
            centers = reduction.centers_by_atom(positions_mx)
            delta = centers - positions_mx
            nonrec_virial = nonrec_virial + mx.sum(
                delta[:, :, None] * nonrec_forces[:, None, :],
                axis=0,
            )

        total_energy = (
            lj_energy
            + exc_lj_energy
            + dispersion_energy
            + direct_energy
            + corr_energy
            + rec_energy
            + self_energy
            + background_energy
        )
        total_forces = nonrec_forces + rec_forces
        total_virial = nonrec_virial + rec_virial
        return (
            total_energy.astype(mx.float32),
            total_forces.astype(mx.float32),
            total_virial.astype(mx.float32),
        )

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None,
        masses: mx.array | None,
        molecule_ids: object | None,
    ) -> mx.array:
        """Return the analytic full 3x3 molecular cell-strain virial tensor.

        Args:
            positions: Particle coordinates, shape ``(n_atoms, 3)``.
            cell: Source orthorhombic or triclinic periodic cell.
            pairs: Neighbor blocks or compact pairs held fixed during the local
                cell derivative.
            masses: Optional per-particle masses for molecular centers.
            molecule_ids: Optional contiguous per-particle molecule identifiers.

        Returns:
            The full ``(3, 3)`` configurational virial tensor ``-dE/d_eps``.

        Raises:
            ValueError: If this configuration is outside the admitted analytic
                virial envelope.
        """

        if not self.analytic_virial_supported:
            msg = "nonbonded configuration lacks analytic virial support"
            raise ValueError(msg)
        pair_data = pairs
        if pair_data is not None and not isinstance(
            pair_data,
            (NeighborBlocks, NeighborTiles, _DeviceFusedHalfSchedule32),
        ):
            pair_data = mx.array(pair_data, dtype=mx.int32)
        strain_pairs = None
        if (
            self.electrostatics == "pme"
            and self.cutoff is not None
            and (
                (self.topology is not None and self.topology.nonbonded_pair_policy == "lazy")
                or isinstance(pair_data, (NeighborTiles, _DeviceFusedHalfSchedule32))
            )
        ):
            strain_pairs = self._compact_cutoff_strain_pairs(
                positions,
                cell=cell,
                strain_epsilon=1.0e-3,
            )
            pair_data = strain_pairs
        if self.electrostatics == "pme" and self.pme_config is None:
            msg = "analytic PME virial requires pme_config"
            raise ValueError(msg)

        _, _, local_virial = self.energy_forces_virial(
            positions,
            cell,
            pair_data,
            masses=masses,
            molecule_ids=molecule_ids,
        )
        mx.eval(local_virial)
        # A bounded MD loop can reuse these buffers at its next pressure update.
        if _uses_metal_device() and not _MLX_MD_CACHE_POLICY_ACTIVE.get():
            mx.clear_cache()
        correction = self._cutoff_finite_strain_correction_virial(
            positions,
            cell=cell,
            masses=masses,
            molecule_ids=molecule_ids,
            strain_pairs=strain_pairs,
        )
        mx.eval(correction)
        return local_virial + correction

    def _compact_cutoff_strain_pairs(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        strain_epsilon: float,
    ) -> mx.array:
        if self.cutoff is None:
            msg = "cutoff strain pairs require a finite cutoff"
            raise ValueError(msg)
        pair_cutoff = float(self.cutoff)
        if self.electrostatics == "pme" and self.pme_config is not None:
            heights_np = np.asarray(cell.perpendicular_heights, dtype=np.float64)
            pair_cutoff = max(pair_cutoff, _resolve_real_cutoff(self.pme_config, heights_np))
        shell = float(np.max(np.asarray(cell.lengths, dtype=np.float64))) * strain_epsilon * 1.1
        backend = "mlx_cell_pairs" if cell.is_orthorhombic else "periodic_cell_list"
        pairs = build_neighbor_list(
            positions,
            cell,
            cutoff=pair_cutoff,
            skin=shell,
            backend=backend,
            sort_pairs=False,
        ).diagnostic_pairs
        if isinstance(pairs, NeighborBlocks):
            msg = "cutoff strain pairs require compact pairs"
            raise ValueError(msg)
        return pairs

    def _cutoff_finite_strain_correction_virial(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        masses: mx.array | None,
        molecule_ids: object | None,
        strain_epsilon: float = 1.0e-3,
        strain_pairs: mx.array | None = None,
    ) -> mx.array:
        needs_lj = not (
            self.cutoff is None
            or self.lj_shift
            or self.switch_distance is not None
            or not bool(np.any(np.asarray(self.epsilon) != 0.0))
        )
        needs_coulomb = (
            self.electrostatics == "pme"
            and self.pme_config is not None
            and bool(np.any(np.asarray(self.charges) != 0.0))
        )
        if not needs_lj and not needs_coulomb:
            return mx.zeros((3, 3), dtype=positions.dtype)
        if self.cutoff is None:
            msg = "cutoff impulse correction requires a finite cutoff"
            raise ValueError(msg)
        base_heights = np.asarray(cell.perpendicular_heights, dtype=np.float64)
        base_coulomb_cutoff = (
            _resolve_real_cutoff(self.pme_config, base_heights)
            if needs_coulomb and self.pme_config is not None
            else float(self.cutoff)
        )

        pairs = (
            self._compact_cutoff_strain_pairs(
                positions,
                cell=cell,
                strain_epsilon=strain_epsilon,
            )
            if strain_pairs is None
            else mx.array(strain_pairs, dtype=mx.int32)
        )

        left = pairs[:, 0]
        right = pairs[:, 1]
        topology_mask, lj_scales, _ = self._compact_pair_masks_and_scales(pairs)
        base_displacement = cell.minimum_image(positions[left] - positions[right])
        base_r2 = mx.sum(base_displacement * base_displacement, axis=-1)
        base_cutoff_mask = (base_r2 > 0.0) & (base_r2 < self.cutoff * self.cutoff)
        base_coulomb_mask = (base_r2 > 0.0) & (
            base_r2 < base_coulomb_cutoff * base_coulomb_cutoff
        )
        base_lj_mask = topology_mask & base_cutoff_mask
        sigma_ij, epsilon_ij = self._mixed_block_parameters(left, right)
        charge_products = self.charges[left] * self.charges[right]
        base_safe_r2 = mx.where(base_lj_mask, base_r2, 1.0)
        base_distance = mx.sqrt(base_safe_r2)
        base_sigma2_over_r2 = (sigma_ij * sigma_ij) / base_safe_r2
        base_inv_r6 = base_sigma2_over_r2 * base_sigma2_over_r2 * base_sigma2_over_r2
        base_d_energy_d_distance = (
            24.0 * epsilon_ij * (base_inv_r6 - 2.0 * base_inv_r6 * base_inv_r6) / base_distance
        )
        source_matrix = cell.matrix
        ids = normalize_molecule_ids(molecule_ids, particle_count=positions.shape[0])
        if masses is not None and as_mx_array(masses).shape != (positions.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        if np.array_equal(ids, np.arange(positions.shape[0], dtype=np.int32)):
            source_centers = positions
            source_frac = cell.fractional_coordinates(positions)
            source_frac = source_frac - mx.floor(source_frac)
        else:
            source_centers = _MoleculeReduction.from_ids(
                ids, dtype=positions.dtype
            ).centers_by_atom(positions)
            source_frac = cell.fractional_coordinates(source_centers)

        rows = []
        for a in range(3):
            cols = []
            for b in range(3):
                coulomb_boundary_energies = []
                lj_pair_energies = []
                strained_displacements = []
                for signed_epsilon in (strain_epsilon, -strain_epsilon):
                    delta = mx.zeros((3, 3), dtype=positions.dtype).at[a, b].add(signed_epsilon)
                    strained_cell = Cell(source_matrix + _matmul_3x3(source_matrix, delta))
                    target_centers = strained_cell.cartesian_coordinates(source_frac)
                    strained_positions = positions + (target_centers - source_centers)
                    displacement = strained_cell.minimum_image(
                        strained_positions[left] - strained_positions[right]
                    )
                    strained_displacements.append(displacement)
                    r2 = mx.sum(displacement * displacement, axis=-1)
                    strained_cutoff_mask = (r2 > 0.0) & (r2 < self.cutoff * self.cutoff)
                    strained_lj_mask = topology_mask & strained_cutoff_mask
                    safe_r2 = mx.where(
                        strained_cutoff_mask | base_cutoff_mask,
                        r2,
                        1.0,
                    )
                    sigma2_over_r2 = (sigma_ij * sigma_ij) / safe_r2
                    inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
                    if needs_lj:
                        lj_pair_energies.append(
                            mx.where(
                                strained_lj_mask,
                                4.0 * epsilon_ij * (inv_r6 * inv_r6 - inv_r6) * lj_scales,
                                0.0,
                            )
                        )
                    if needs_coulomb:
                        strained_coulomb_cutoff = (
                            float(self.pme_config.real_cutoff)
                            if self.pme_config.real_cutoff is not None
                            else _resolve_real_cutoff(
                                self.pme_config,
                                np.asarray(strained_cell.perpendicular_heights, dtype=np.float64),
                            )
                        )
                        strained_coulomb_mask = (r2 > 0.0) & (
                            r2 < strained_coulomb_cutoff * strained_coulomb_cutoff
                        )
                        coulomb_safe_r2 = mx.where(
                            strained_coulomb_mask | base_coulomb_mask,
                            r2,
                            1.0,
                        )
                        distance = mx.sqrt(coulomb_safe_r2)
                        coulomb_mask_delta = strained_coulomb_mask.astype(
                            positions.dtype
                        ) - base_coulomb_mask.astype(positions.dtype)
                        coulomb_boundary_energies.append(
                            mx.sum(
                                coulomb_mask_delta
                                * self.coulomb_constant
                                * charge_products
                                * (1.0 - mx.erf(self.pme_config.alpha * distance))
                                / distance
                            )
                        )
                correction = mx.array(0.0, dtype=positions.dtype)
                if needs_lj:
                    finite_strain_lj_virial = mx.sum(
                        -(lj_pair_energies[0] - lj_pair_energies[1]) / (2.0 * strain_epsilon)
                    )
                    displacement_derivative = (
                        strained_displacements[0] - strained_displacements[1]
                    ) / (2.0 * strain_epsilon)
                    distance_derivative = (
                        mx.sum(
                            base_displacement * displacement_derivative,
                            axis=-1,
                        )
                        / base_distance
                    )
                    local_lj_virial = mx.sum(
                        mx.where(
                            base_lj_mask,
                            -base_d_energy_d_distance * distance_derivative * lj_scales,
                            0.0,
                        )
                    )
                    correction = correction + (finite_strain_lj_virial - local_lj_virial)
                if needs_coulomb:
                    correction = correction - (
                        coulomb_boundary_energies[0] - coulomb_boundary_energies[1]
                    ) / (2.0 * strain_epsilon)
                mx.eval(correction)
                cols.append(correction)
            rows.append(mx.stack(cols))
        return mx.stack(rows)

    def finite_difference_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None,
        masses: mx.array | None,
        molecule_ids: object | None,
        strain_epsilon: float,
    ) -> mx.array:
        """Return a component-wise finite-strain virial without total-energy cancellation."""

        del pairs
        if self.electrostatics != "pme" or self.pme_config is None:
            msg = "component-wise finite-strain virial currently requires PME"
            raise ValueError(msg)
        if self.cutoff is None:
            msg = "component-wise finite-strain virial requires a cutoff"
            raise ValueError(msg)

        heights_np = np.asarray(cell.perpendicular_heights, dtype=np.float64)
        base_real_cutoff = _resolve_real_cutoff(self.pme_config, heights_np)
        pair_cutoff = max(float(self.cutoff), base_real_cutoff)
        shell = float(np.max(np.asarray(cell.lengths, dtype=np.float64))) * strain_epsilon * 1.1
        backend = "mlx_cell_pairs" if cell.is_orthorhombic else "periodic_cell_list"
        direct_space_pairs = build_neighbor_list(
            positions,
            cell,
            cutoff=pair_cutoff,
            skin=shell,
            backend=backend,
            sort_pairs=False,
        ).diagnostic_pairs

        left = direct_space_pairs[:, 0]
        right = direct_space_pairs[:, 1]
        topology_mask, lj_scales, _ = self._compact_pair_masks_and_scales(
            direct_space_pairs,
        )
        sigma_ij, epsilon_ij = self.mixed_pair_parameters(direct_space_pairs)
        charge_products = self.charges[left] * self.charges[right]
        correction_pairs = (
            self._ewald_correction_pairs(),
            self.exception_pairs,
            self._ewald_one_four_pairs(),
        )
        correction_products = (
            self._ewald_correction_charge_products,
            self.exception_charge_products,
            self._ewald_one_four_charge_products,
        )

        def pair_coulomb_energies(
            strained_positions: mx.array,
            strained_cell: Cell,
            pair_indices: mx.array,
            products: mx.array,
        ) -> mx.array:
            if pair_indices.shape[0] == 0:
                return mx.zeros((0,), dtype=positions.dtype)
            displacement = strained_cell.minimum_image(
                strained_positions[pair_indices[:, 0]] - strained_positions[pair_indices[:, 1]]
            )
            distance = mx.sqrt(mx.sum(displacement * displacement, axis=-1))
            return self.coulomb_constant * products / distance

        def exception_lj_energies(
            strained_positions: mx.array,
            strained_cell: Cell,
        ) -> mx.array:
            if self.exception_pairs.shape[0] == 0:
                return mx.zeros((0,), dtype=positions.dtype)
            displacement = strained_cell.minimum_image(
                strained_positions[self.exception_pairs[:, 0]]
                - strained_positions[self.exception_pairs[:, 1]]
            )
            r2 = mx.sum(displacement * displacement, axis=-1)
            sigma2_over_r2 = (self.exception_sigma * self.exception_sigma) / r2
            inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
            return 4.0 * self.exception_epsilon * (inv_r6 * inv_r6 - inv_r6)

        source_matrix = cell.matrix
        ids = normalize_molecule_ids(molecule_ids, particle_count=positions.shape[0])
        if masses is not None and as_mx_array(masses).shape != (positions.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        if np.array_equal(ids, np.arange(positions.shape[0], dtype=np.int32)):
            source_centers = positions
            source_frac = cell.fractional_coordinates(positions)
            source_frac = source_frac - mx.floor(source_frac)
        else:
            source_centers = _MoleculeReduction.from_ids(
                ids, dtype=positions.dtype
            ).centers_by_atom(positions)
            source_frac = cell.fractional_coordinates(source_centers)

        diagonal = []
        for axis in range(3):
            states = []
            for signed_epsilon in (strain_epsilon, -strain_epsilon):
                delta = mx.zeros((3, 3), dtype=positions.dtype).at[axis, axis].add(signed_epsilon)
                strained_cell = Cell(source_matrix + _matmul_3x3(source_matrix, delta))
                target_centers = strained_cell.cartesian_coordinates(source_frac)
                strained_positions = positions + (target_centers - source_centers)
                displacement = strained_cell.minimum_image(
                    strained_positions[left] - strained_positions[right]
                )
                r2 = mx.sum(displacement * displacement, axis=-1)
                lj_cutoff_mask = (r2 > 0.0) & (r2 < self.cutoff * self.cutoff)
                lj_mask = topology_mask & lj_cutoff_mask
                safe_lj_r2 = mx.where(lj_mask, r2, 1.0)
                sigma2_over_r2 = (sigma_ij * sigma_ij) / safe_lj_r2
                inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
                regular_lj = mx.where(
                    lj_mask,
                    4.0 * epsilon_ij * (inv_r6 * inv_r6 - inv_r6) * lj_scales,
                    0.0,
                )
                strained_real_cutoff = (
                    float(self.pme_config.real_cutoff)
                    if self.pme_config.real_cutoff is not None
                    else _resolve_real_cutoff(
                        self.pme_config,
                        np.asarray(strained_cell.perpendicular_heights, dtype=np.float64),
                    )
                )
                coulomb_cutoff_mask = (r2 > 0.0) & (
                    r2 < strained_real_cutoff * strained_real_cutoff
                )
                safe_coulomb_r2 = mx.where(coulomb_cutoff_mask, r2, 1.0)
                coulomb_distance = mx.sqrt(safe_coulomb_r2)
                coulomb_real = mx.where(
                    coulomb_cutoff_mask,
                    self.coulomb_constant
                    * charge_products
                    * (1.0 - mx.erf(self.pme_config.alpha * coulomb_distance))
                    / coulomb_distance,
                    0.0,
                )
                pme_components = pme_coulomb_strain_components(
                    strained_positions,
                    self.charges,
                    strained_cell,
                    coulomb_constant=self.coulomb_constant,
                    config=self.pme_config,
                    direct_space_pairs=direct_space_pairs,
                )
                states.append(
                    {
                        "regular_lj": regular_lj,
                        "coulomb_real": coulomb_real,
                        "exception_lj": exception_lj_energies(
                            strained_positions,
                            strained_cell,
                        ),
                        "corrections": tuple(
                            pair_coulomb_energies(
                                strained_positions,
                                strained_cell,
                                pair_indices,
                                products,
                            )
                            for pair_indices, products in zip(
                                correction_pairs,
                                correction_products,
                                strict=True,
                            )
                        ),
                        "reciprocal": (
                            pme_components["coulomb_reciprocal"]
                            + pme_components["coulomb_background"]
                        ),
                        "dispersion": self._dispersion_correction_energy(strained_cell),
                    }
                )

            difference = mx.sum(states[0]["regular_lj"] - states[1]["regular_lj"])
            difference = difference + mx.sum(states[0]["coulomb_real"] - states[1]["coulomb_real"])
            difference = difference + mx.sum(states[0]["exception_lj"] - states[1]["exception_lj"])
            difference = (
                difference
                + states[0]["reciprocal"]
                - states[1]["reciprocal"]
                + states[0]["dispersion"]
                - states[1]["dispersion"]
            )
            for plus, minus in zip(
                states[0]["corrections"],
                states[1]["corrections"],
                strict=True,
            ):
                difference = difference + mx.sum(plus - minus)
            diagonal.append(-difference / (2.0 * strain_epsilon))
        return mx.diag(mx.stack(diagonal))

    def force_scope_report(self, scope: str = "total") -> dict[str, object]:
        """Return support metadata for a force-evaluation scope.

        Args:
            scope: Force-evaluation scope to query. Defaults to ``"total"``.

        Returns:
            A `ForceScopeReport` dict describing whether the scope is supported
                and how it is evaluated for this potential's electrostatics.
        """

        normalized = normalize_force_scope(scope)
        requires_full_system = self.electrostatics in {"ewald_reference", "pme"}
        if normalized == "total":
            return ForceScopeReport(
                scope=normalized,
                supported=True,
                execution_path="nonbonded_total",
                backend=self.backend,
                electrostatics=self.electrostatics,
                production_total_only=True,
                requires_full_system=requires_full_system,
            ).to_dict()
        if normalized == "components":
            return ForceScopeReport(
                scope=normalized,
                supported=True,
                execution_path="nonbonded_components",
                backend=self.backend,
                electrostatics=self.electrostatics,
                diagnostic_components=True,
                component_work=True,
                requires_full_system=requires_full_system,
            ).to_dict()
        if normalized == "direct_space" and self.electrostatics in {"cutoff", "pme"}:
            execution_path = (
                "nonbonded_cutoff_direct_space"
                if self.electrostatics == "cutoff"
                else "nonbonded_pme_direct_space"
            )
            return ForceScopeReport(
                scope=normalized,
                supported=True,
                execution_path=execution_path,
                backend=self.backend,
                electrostatics=self.electrostatics,
                direct_space=True,
                requires_full_system=requires_full_system,
            ).to_dict()
        if normalized == "reciprocal_space" and self.electrostatics == "pme":
            return ForceScopeReport(
                scope=normalized,
                supported=True,
                execution_path="nonbonded_pme_reciprocal_space",
                backend=self.backend,
                electrostatics=self.electrostatics,
                reciprocal_space=True,
                requires_full_system=True,
            ).to_dict()

        if self.electrostatics == "ewald_reference":
            reason = (
                "ewald_reference exposes real/reciprocal energies through the "
                "diagnostic component scope, but standalone scoped forces are not exposed"
            )
        elif normalized == "reciprocal_space":
            reason = "reciprocal-space force scope is only available for PME electrostatics"
        else:
            reason = "direct-space force scope is not available for this electrostatics mode"
        return ForceScopeReport(
            scope=normalized,
            supported=False,
            execution_path="unsupported",
            backend=self.backend,
            electrostatics=self.electrostatics,
            requires_full_system=requires_full_system,
            unsupported_reason=reason,
        ).to_dict()

    def energy_forces_for_scope(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
        *,
        scope: str = "total",
    ) -> tuple[mx.array, mx.array]:
        """Evaluate energy and forces through an explicit force scope.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image distances. Defaults to ``None``.
            pairs: Optional precomputed neighbor/pair structure. Defaults to ``None``.
            scope: Force-evaluation scope to evaluate. Defaults to ``"total"``.

        Returns:
            An ``(energy, forces)`` tuple for the scope: scalar energy and ``(n_atoms, 3)`` forces.

        Raises:
            ValueError: If the scope is unsupported for this potential's electrostatics
                or ``positions`` is not ``(n_atoms, 3)``.
        """

        normalized = normalize_force_scope(scope)
        report = self.force_scope_report(normalized)
        if not report["supported"]:
            msg = (
                f"force scope {normalized!r} is unsupported for "
                f"{self.electrostatics!r}: {report['unsupported_reason']}"
            )
            raise ValueError(msg)

        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if normalized == "total":
            return self.energy_forces(positions, cell, pairs)
        if normalized == "components":
            energy, forces, _ = self.energy_forces_with_components(positions, cell, pairs)
            return energy, forces
        if normalized == "direct_space":
            if self.electrostatics == "pme":
                return self._pme_direct_space_energy_forces(positions, cell, pairs)
            return self.energy_forces(positions, cell, pairs)
        return self._pme_reciprocal_space_energy_forces(positions, cell, pairs)

    def component_energies(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> dict[str, mx.array | object]:
        """Return LJ and Coulomb energy components.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image distances. Defaults to ``None``.
            pairs: Optional precomputed neighbor/pair structure. Defaults to ``None``.

        Returns:
            A dict of named energy components (e.g. ``"lj"``, ``"coulomb"``).
        """

        positions = as_mx_array(positions)
        if self.electrostatics in {"ewald_reference", "pme"}:
            _, _, components = self.energy_forces_with_components(positions, cell, pairs)
            return components
        _, lj_energy, coulomb_energy, _, _, _ = self._pair_components(positions, cell, pairs)
        exception_lj, exception_coulomb, _ = self._exception_components(positions, cell)
        lj_energy = lj_energy + exception_lj
        coulomb_energy = coulomb_energy + exception_coulomb
        return {"lj": lj_energy, "coulomb": coulomb_energy}

    def energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array | object]]:
        """Return total energy, forces, and LJ/Coulomb components in one pass.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image distances. Defaults to ``None``.
            pairs: Optional precomputed neighbor/pair structure. Defaults to ``None``.

        Returns:
            An ``(energy, forces, components)`` tuple: scalar total energy, ``(n_atoms, 3)``
                forces, and a dict of ``"lj"``/``"coulomb"`` energies.

        Raises:
            ValueError: If ``positions`` is not ``(n_atoms, 3)``.
        """

        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if self.electrostatics == "ewald_reference":
            return self._ewald_energy_forces_with_components(positions, cell, pairs)
        if self.electrostatics == "pme":
            return self._pme_energy_forces_with_components(positions, cell, pairs)
        _, lj_energy, coulomb_energy, forces, _, _ = self._pair_components(
            positions,
            cell,
            pairs,
        )
        exception_lj, exception_coulomb, exception_forces = self._exception_components(
            positions,
            cell,
        )
        lj_energy = lj_energy + exception_lj
        coulomb_energy = coulomb_energy + exception_coulomb
        return (
            lj_energy + coulomb_energy,
            forces + exception_forces,
            {"lj": lj_energy, "coulomb": coulomb_energy},
        )

    def energy_forces_dlambda(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        """Return energy, forces, and analytic lambda derivatives in one pair pass.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image distances. Defaults to ``None``.
            pairs: Optional precomputed neighbor/pair structure. Defaults to ``None``.

        Returns:
            An ``(energy, forces, derivatives)`` tuple: scalar energy, ``(n_atoms, 3)`` forces,
                and a dict with ``"lambda_lj"`` and ``"lambda_electrostatics"`` dU/dlambda terms.

        Raises:
            ValueError: If the electrostatics mode is not ``"cutoff"`` or ``positions``
                does not have shape ``(n_atoms, 3)``.
        """

        if self.electrostatics != "cutoff":
            msg = "dU/dlambda is currently available for cutoff electrostatics only"
            raise ValueError(msg)
        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if isinstance(pairs, NeighborBlocks):
            pairs = self._neighbor_blocks_to_pairs(pairs)

        pair_indices, lj_scales, coulomb_scales = self._pairs_and_scales(
            positions,
            pairs,
            cell=cell,
        )
        (
            exception_lj,
            exception_coulomb,
            exception_forces,
            exception_dlj_dlambda,
            exception_dcoulomb_dlambda,
        ) = self._exception_components_and_dlambda(positions, cell)
        if pair_indices.shape[0] == 0:
            return (
                exception_lj + exception_coulomb,
                exception_forces,
                {
                    "lambda_lj": exception_dlj_dlambda,
                    "lambda_electrostatics": exception_dcoulomb_dlambda,
                },
            )

        i = pair_indices[:, 0]
        j = pair_indices[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = r2 >= 0.0 if self.has_soft_core else r2 > 0.0
        if self.cutoff is not None:
            pair_mask = pair_mask & (r2 < self.cutoff * self.cutoff)
        safe_r2 = mx.where(pair_mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)
        sigma_ij, epsilon_ij = self.mixed_pair_parameters(pair_indices)
        switch, switch_derivative = self._switch(distance)
        qij = self.charges[i] * self.charges[j]

        if self.has_soft_core:
            (
                lj_pair_energy,
                coulomb_pair_energy,
                scalar,
                dlj_dlambda,
                dcoulomb_dlambda,
            ) = self._soft_core_pair_terms(
                r2,
                pair_mask,
                sigma_ij=sigma_ij,
                epsilon_ij=epsilon_ij,
                qij=qij,
                lj_scales=lj_scales,
                coulomb_scales=coulomb_scales,
                switch=switch,
                switch_derivative=switch_derivative,
            )
        else:
            sigma2_over_r2 = (sigma_ij * sigma_ij) / safe_r2
            inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
            inv_r12 = inv_r6 * inv_r6
            lj_pair_energy = 4.0 * epsilon_ij * (inv_r12 - inv_r6)
            if self.lj_shift and self.cutoff is not None:
                sigma2_over_rc2 = (sigma_ij * sigma_ij) / (self.cutoff * self.cutoff)
                inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
                inv_rc12 = inv_rc6 * inv_rc6
                lj_pair_energy = lj_pair_energy - 4.0 * epsilon_ij * (inv_rc12 - inv_rc6)
            unswitched_lj_pair_energy = lj_pair_energy
            lj_pair_energy = mx.where(pair_mask, lj_pair_energy * switch * lj_scales, 0.0)

            coulomb_pair_energy = self.coulomb_constant * qij / distance
            if self.coulomb_shift and self.cutoff is not None:
                coulomb_pair_energy = (
                    coulomb_pair_energy - self.coulomb_constant * qij / self.cutoff
                )
            coulomb_pair_energy = mx.where(
                pair_mask,
                coulomb_pair_energy * coulomb_scales,
                0.0,
            )

            lj_scalar = (
                24.0 * epsilon_ij * (2.0 * inv_r12 - inv_r6) / safe_r2 * switch
                - unswitched_lj_pair_energy * switch_derivative / distance
            )
            coulomb_scalar = self.coulomb_constant * qij / (safe_r2 * distance)
            scalar = mx.where(
                pair_mask,
                lj_scalar * lj_scales + coulomb_scalar * coulomb_scales,
                0.0,
            )
            _, _, _, dlj_dlambda, dcoulomb_dlambda = self._soft_core_pair_terms(
                r2,
                pair_mask,
                sigma_ij=sigma_ij,
                epsilon_ij=epsilon_ij,
                qij=qij,
                lj_scales=lj_scales,
                coulomb_scales=coulomb_scales,
                switch=switch,
                switch_derivative=switch_derivative,
            )

        pair_forces = scalar[:, None] * displacement
        forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
        return (
            mx.sum(lj_pair_energy)
            + mx.sum(coulomb_pair_energy)
            + exception_lj
            + exception_coulomb,
            forces + exception_forces,
            {
                "lambda_lj": mx.sum(dlj_dlambda) + exception_dlj_dlambda,
                "lambda_electrostatics": (
                    mx.sum(dcoulomb_dlambda) + exception_dcoulomb_dlambda
                ),
            },
        )

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return total nonbonded energy and forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image distances. Defaults to ``None``.
            pairs: Optional precomputed neighbor/pair structure. Defaults to ``None``.

        Returns:
            An ``(energy, forces)`` tuple: scalar total nonbonded energy and
                ``(n_atoms, 3)`` forces.

        Raises:
            ValueError: If ``positions`` is not ``(n_atoms, 3)``.
        """

        positions = as_mx_array(positions)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if self.electrostatics == "ewald_reference":
            return self._ewald_energy_forces(
                positions,
                cell,
                pairs,
            )
        if self.electrostatics == "pme":
            return self._pme_energy_forces(positions, cell, pairs)
        _, lj_energy, coulomb_energy, forces, _, _ = self._pair_components(
            positions,
            cell,
            pairs,
        )
        exception_lj, exception_coulomb, exception_forces = self._exception_components(
            positions,
            cell,
        )
        return lj_energy + exception_lj + coulomb_energy + exception_coulomb, (
            forces + exception_forces
        )

    def _runtime_energy(
        self,
        positions: mx.array,
        *,
        cell: Cell | None = None,
        pairs: mx.array | NeighborBlocks | NeighborTiles | _DeviceFusedHalfSchedule32 | None = None,
    ) -> mx.array | NotImplementedType:
        """Return runtime PME energy without materializing pair lists when possible."""

        if (
            self.electrostatics == "pme"
            and cell is not None
            and isinstance(pairs, (_DeviceFusedHalfSchedule32, NeighborTiles))
        ):
            energy, _ = self._pme_energy_forces(as_mx_array(positions), cell, pairs)
            return energy
        return NotImplemented

    def potential_energy(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> mx.array:
        """Return total nonbonded potential energy.

        Args:
            positions: Atomic coordinates with shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image distances. Defaults
                to ``None``.
            pairs: Optional precomputed neighbor list, tile schedule, or
                Interaction32 schedule. Defaults to ``None``.

        Returns:
            Total nonbonded potential energy as a scalar array.

        Raises:
            ValueError: If ``positions`` does not have shape ``(n_atoms, 3)``.
        """

        energy, _ = self.energy_forces(positions, cell, pairs)
        return energy


@dataclass(frozen=True)
class PairRestrictedNonbondedPotential:
    """Nonbonded potential evaluated only on an explicit atom-pair list."""

    potential: NonbondedPotential
    pairs: object
    name: str = "pair_restricted_nonbonded"
    supports_virial: bool = True
    analytic_virial_supported: bool = False

    def __post_init__(self) -> None:
        pairs = np.asarray(self.pairs, dtype=np.int32)
        if pairs.size == 0:
            pairs = np.empty((0, 2), dtype=np.int32)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            msg = "pairs must have shape (n, 2)"
            raise ValueError(msg)
        atom_count = int(self.potential.sigma.shape[0])
        if pairs.size and (np.any(pairs < 0) or np.any(pairs >= atom_count)):
            msg = "pairs contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)
        object.__setattr__(self, "pairs", mx.array(pairs, dtype=mx.int32))

    def _validate_scope_is_pair_restricted(self) -> None:
        if self.potential.electrostatics not in {"ewald_reference", "pme"}:
            return
        msg = (
            "pair-restricted nonbonded evaluation is unsupported for "
            f"{self.potential.electrostatics!r}; full-system evaluation is required"
        )
        raise ValueError(msg)

    def component_energies(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> dict[str, mx.array]:
        """Return LJ and Coulomb components, evaluated on the fixed pair list.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Ignored; the fixed pair list supplied at construction is used.
                Defaults to ``None``.

        Returns:
            A dict of named energy components (e.g. ``"lj"``, ``"coulomb"``).

        Raises:
            ValueError: If the wrapped electrostatics needs full-system
                evaluation (``ewald_reference`` / ``pme``).
        """

        del pairs
        self._validate_scope_is_pair_restricted()
        return self.potential.component_energies(positions, cell=cell, pairs=self.pairs)

    def force_scope_report(self, scope: str = "total") -> dict[str, object]:
        """Return force-scope support metadata for pair-restricted evaluation.

        Args:
            scope: Force-evaluation scope, e.g. ``"total"`` or a direct/reciprocal-space
                component. Defaults to ``"total"``.

        Returns:
            A metadata dict describing whether the scope is supported and how it is
                evaluated; full-system scopes are marked unsupported.
        """

        report = dict(self.potential.force_scope_report(scope))
        if report["supported"] and report["requires_full_system"]:
            report.update(
                {
                    "supported": False,
                    "execution_path": "pair_restricted_unsupported",
                    "production_total_only": False,
                    "diagnostic_components": False,
                    "direct_space": False,
                    "reciprocal_space": False,
                    "component_work": False,
                    "unsupported_reason": (
                        "pair-restricted nonbonded evaluation supplies explicit pairs, "
                        f"but {self.potential.electrostatics!r} scopes require full-system "
                        "evaluation"
                    ),
                }
            )
        return report

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return total nonbonded energy and forces on the fixed pair list.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Ignored; the fixed pair list supplied at construction is used.
                Defaults to ``None``.

        Returns:
            An ``(energy, forces)`` tuple: scalar energy and per-atom forces of shape
                ``(n_atoms, 3)``.

        Raises:
            ValueError: If the wrapped electrostatics needs full-system
                evaluation (``ewald_reference`` / ``pme``).
        """

        del pairs
        self._validate_scope_is_pair_restricted()
        return self.potential.energy_forces(positions, cell=cell, pairs=self.pairs)

    def energy_forces_for_scope(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
        *,
        scope: str = "total",
    ) -> tuple[mx.array, mx.array]:
        """Evaluate energy and forces through an explicit force scope on the fixed pair list.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Ignored; the fixed pair list supplied at construction is used.
                Defaults to ``None``.
            scope: Force-evaluation scope, e.g. ``"total"`` or a direct/reciprocal-space
                component. Defaults to ``"total"``.

        Returns:
            An ``(energy, forces)`` tuple: scalar energy and per-atom forces of shape
                ``(n_atoms, 3)``.

        Raises:
            ValueError: If ``scope`` is unsupported for pair-restricted evaluation.
        """

        del pairs
        report = self.force_scope_report(scope)
        if not report["supported"]:
            msg = (
                f"force scope {report['scope']!r} is unsupported for pair-restricted "
                f"{self.potential.electrostatics!r}: {report['unsupported_reason']}"
            )
            raise ValueError(msg)
        return self.potential.energy_forces_for_scope(
            positions,
            cell=cell,
            pairs=self.pairs,
            scope=scope,
        )

    def energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        """Return energy, forces, and LJ/Coulomb components on the fixed pair list.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Ignored; the fixed pair list supplied at construction is used.
                Defaults to ``None``.

        Returns:
            An ``(energy, forces, components)`` tuple.

        Raises:
            ValueError: If the wrapped electrostatics needs full-system
                evaluation (``ewald_reference`` / ``pme``).
        """

        del pairs
        self._validate_scope_is_pair_restricted()
        return self.potential.energy_forces_with_components(
            positions,
            cell=cell,
            pairs=self.pairs,
        )


@dataclass(frozen=True)
class SoftCoreNonbondedPotential:
    """Lambda-scaled wrapper around a combined nonbonded potential."""

    potential: NonbondedPotential
    lambda_lj: float = 1.0
    lambda_electrostatics: float = 1.0
    name: str = "soft_core_nonbonded"
    supports_virial: bool = True
    analytic_virial_supported: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "potential",
            replace(
                self.potential,
                lambda_lj=self.lambda_lj,
                lambda_electrostatics=self.lambda_electrostatics,
            ),
        )

    @property
    def sigma(self) -> mx.array:
        """Per-atom Lennard-Jones ``sigma`` of the wrapped potential."""

        return self.potential.sigma

    @property
    def electrostatics(self) -> NonbondedElectrostatics:
        """Electrostatics mode of the wrapped potential."""

        return self.potential.electrostatics

    def _all_pairs_forecast_bytes(
        self, n_atoms: int, *, cell: Cell | None, pairs_provided: bool
    ) -> int:
        """Return the all-pairs workspace of the wrapped potential."""

        return self.potential._all_pairs_forecast_bytes(
            n_atoms, cell=cell, pairs_provided=pairs_provided
        )

    def component_energies(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> dict[str, mx.array | object]:
        """Return LJ and Coulomb components from the lambda-scaled potential.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Optional explicit atom-pair list, shape ``(n_pairs, 2)``; ``None``
                evaluates all unique pairs. Defaults to ``None``.

        Returns:
            A dict of named energy components (e.g. ``"lj"``, ``"coulomb"``).
        """

        return self.potential.component_energies(positions, cell=cell, pairs=pairs)

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return total energy and forces from the lambda-scaled potential.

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

        return self.potential.energy_forces(positions, cell=cell, pairs=pairs)

    def energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array | object]]:
        """Return energy, forces, and LJ/Coulomb components from the lambda-scaled potential.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Optional explicit atom-pair list, shape ``(n_pairs, 2)``; ``None``
                evaluates all unique pairs. Defaults to ``None``.

        Returns:
            An ``(energy, forces, components)`` tuple.
        """

        return self.potential.energy_forces_with_components(positions, cell=cell, pairs=pairs)

    def force_scope_report(self, scope: str = "total") -> dict[str, object]:
        """Return force-scope support metadata from the wrapped potential.

        Args:
            scope: Force-evaluation scope, e.g. ``"total"`` or a direct/reciprocal-space
                component. Defaults to ``"total"``.

        Returns:
            A metadata dict describing whether the scope is supported and how it is evaluated.
        """

        return self.potential.force_scope_report(scope)

    def energy_forces_for_scope(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
        *,
        scope: str = "total",
    ) -> tuple[mx.array, mx.array]:
        """Evaluate energy and forces through an explicit force scope (lambda-scaled).

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Optional explicit atom-pair list, shape ``(n_pairs, 2)``; ``None``
                evaluates all unique pairs. Defaults to ``None``.
            scope: Force-evaluation scope, e.g. ``"total"`` or a direct/reciprocal-space
                component. Defaults to ``"total"``.

        Returns:
            An ``(energy, forces)`` tuple: scalar energy and per-atom forces of shape
                ``(n_atoms, 3)``.
        """

        return self.potential.energy_forces_for_scope(
            positions,
            cell=cell,
            pairs=pairs,
            scope=scope,
        )

    def energy_forces_dlambda(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        """Return energy, forces, and analytic derivatives w.r.t. the coupling parameters.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell; when given, distances use the minimum-image
                convention. Defaults to ``None``.
            pairs: Optional explicit atom-pair list, shape ``(n_pairs, 2)``; ``None``
                evaluates all unique pairs. Defaults to ``None``.

        Returns:
            An ``(energy, forces, derivatives)`` tuple; ``derivatives`` maps
                each coupling parameter to dE/dlambda.
        """

        return self.potential.energy_forces_dlambda(positions, cell=cell, pairs=pairs)
