"""MLX execution helpers for pairwise nonbonded interactions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell, _matmul_3x3, as_mx_array
from mlx_atomistic.neighbors import DEFAULT_LARGE_SYSTEM_NEIGHBOR_BACKEND
from mlx_atomistic.topology import Topology

NonbondedBackend = Literal["auto", "mlx_dense", "mlx_tiled", "mlx_pairs", "python_neighbor"]
NonbondedElectrostatics = Literal["cutoff", "ewald_reference", "pme"]
ForceEvaluationScope = Literal["total", "components", "direct_space", "reciprocal_space"]
FullLoopNonbondedMode = Literal["auto", "dense", "dynamic-neighbor"]

DEFAULT_DENSE_MEMORY_BUDGET_BYTES = 32 * 1024**3
DEFAULT_FULL_LOOP_DENSE_THRESHOLD = 1536
_ALL_PAIRS_PAIR_HINT = (
    "Pass a neighbor manager or explicit pairs, or raise memory_budget_bytes."
)
_FLOAT_BYTES = 4
FORCE_EVALUATION_SCOPES: tuple[ForceEvaluationScope, ...] = (
    "total",
    "components",
    "direct_space",
    "reciprocal_space",
)
_ELECTROSTATICS_ALIASES = {
    "direct": "cutoff",
    "direct_cutoff": "cutoff",
    "minimum_image": "cutoff",
    "short_range": "cutoff",
    "short_range_cutoff": "cutoff",
    "short_range_electrostatics_prototype": "cutoff",
    "ewald": "ewald_reference",
    "reference_ewald": "ewald_reference",
    "particle_mesh_ewald": "pme",
    "pme_ewald": "pme",
    "pme_ewald_periodic_electrostatics": "pme",
}
_FORCE_SCOPE_ALIASES = {
    "production": "total",
    "production_total": "total",
    "production_total_only": "total",
    "total_only": "total",
    "diagnostic": "components",
    "diagnostics": "components",
    "component": "components",
    "component_energy": "components",
    "component_energies": "components",
    "real": "direct_space",
    "real_space": "direct_space",
    "direct": "direct_space",
    "direct_space": "direct_space",
    "reciprocal": "reciprocal_space",
    "mesh": "reciprocal_space",
    "fft": "reciprocal_space",
    "reciprocal_space": "reciprocal_space",
}


def normalize_molecule_ids(
    molecule_ids: object | None,
    *,
    particle_count: int,
) -> np.ndarray:
    """Return contiguous zero-based molecule identifiers.

    Args:
        molecule_ids: Optional per-particle molecule labels. When omitted, each
            particle is treated as a separate molecule.
        particle_count: Number of particles represented by the labels.

    Returns:
        An integer array of shape ``(particle_count,)``.

    Raises:
        ValueError: If labels have the wrong shape or are not finite,
            contiguous, zero-based integers.
    """

    if molecule_ids is None:
        return np.arange(particle_count, dtype=np.int32)
    raw = np.asarray(molecule_ids)
    if raw.shape != (particle_count,):
        msg = "molecule_ids must have shape (n_particles,)"
        raise ValueError(msg)
    numeric = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.floor(numeric)):
        msg = "molecule_ids must contain finite integers"
        raise ValueError(msg)
    normalized = numeric.astype(np.int32)
    labels = np.unique(normalized)
    if not np.array_equal(labels, np.arange(labels.size)):
        msg = "molecule_ids labels must be contiguous and start at zero"
        raise ValueError(msg)
    return normalized


@dataclass(frozen=True)
class _MoleculeReduction:
    """Group atoms by molecule size so each sum has a fixed input order.

    A repeated-index float scatter can accumulate contributions in different
    orders on Metal. Each atom appears once in the gather tables, even when
    a protein shares the box with thousands of water molecules.
    """

    atom_groups: tuple[mx.array, ...]
    restore_order: mx.array | None
    molecule_index: mx.array
    counts: mx.array

    @classmethod
    def from_ids(cls, ids: np.ndarray, *, dtype: mx.Dtype) -> _MoleculeReduction:
        """Prepare fixed gather indices from normalized molecule labels."""

        counts = np.bincount(ids)
        atoms = np.argsort(ids, kind="stable")
        starts = np.cumsum(counts) - counts
        groups = []
        molecule_order = []
        for size in np.unique(counts):
            molecules = np.flatnonzero(counts == size)
            rows = starts[molecules, None] + np.arange(size)
            groups.append(mx.array(atoms[rows], dtype=mx.int32))
            molecule_order.append(molecules)
        restore_order = None
        if len(groups) > 1:
            restore_order = mx.array(np.argsort(np.concatenate(molecule_order)), dtype=mx.int32)
        return cls(
            atom_groups=tuple(groups),
            restore_order=restore_order,
            molecule_index=mx.array(ids, dtype=mx.int32),
            counts=mx.array(counts, dtype=dtype),
        )

    def sums(self, values: mx.array) -> mx.array:
        """Sum scalar or vector particle data in molecule label order."""

        if not self.atom_groups:
            return values
        totals = [mx.sum(values[group], axis=1) for group in self.atom_groups]
        if self.restore_order is None:
            return totals[0]
        return mx.concatenate(totals, axis=0)[self.restore_order]

    def centers_by_atom(self, positions: mx.array) -> mx.array:
        """Return the geometric center of the molecule containing each atom."""

        centers = self.sums(positions) / self.counts[:, None]
        return centers[self.molecule_index]


def molecularly_strained_positions(
    positions: mx.array,
    *,
    source_cell: Cell,
    target_cell: Cell,
    masses: mx.array | None,
    molecule_ids: object | None,
) -> mx.array:
    """Map geometric molecular centers into a strained cell without stretching.

    This follows OpenMM's molecular Monte Carlo barostat convention: each
    molecule's arithmetic coordinate center is transformed with the cell while
    every intramolecular displacement is retained exactly. Runtime coordinates
    are kept continuous and are not independently minimum-image unwrapped,
    which would corrupt molecules wider than half a box.

    Args:
        positions: Particle coordinates, shape ``(n_particles, 3)``.
        source_cell: Authoritative cell before strain.
        target_cell: Candidate strained cell.
        masses: Optional per-particle masses, validated for boundary
            consistency but not used by the geometric-center convention.
        molecule_ids: Optional contiguous per-particle molecule identifiers.

    Returns:
        Coordinates in the target cell with each molecule translated rigidly.

    Raises:
        ValueError: If masses or molecule identifiers are invalid.
    """

    positions = as_mx_array(positions)
    particle_count = positions.shape[0]
    ids = normalize_molecule_ids(
        molecule_ids,
        particle_count=particle_count,
    )
    if masses is not None and as_mx_array(masses).shape != (particle_count,):
        msg = "masses must have shape (n_particles,)"
        raise ValueError(msg)
    if np.array_equal(ids, np.arange(particle_count, dtype=np.int32)):
        fractional_centers = source_cell.fractional_coordinates(positions)
        fractional_centers = fractional_centers - mx.floor(fractional_centers)
        target_centers = target_cell.cartesian_coordinates(fractional_centers)
        return positions + (target_centers - positions)

    # Expand centers before applying strain so differentiation with respect
    # to the cell does not scatter per-atom gradients back to a shared center.
    centers = _MoleculeReduction.from_ids(ids, dtype=positions.dtype).centers_by_atom(positions)
    if source_cell._from_1d and target_cell._from_1d:
        target_centers = centers * (target_cell.lengths / source_cell.lengths)
    else:
        fractional_centers = source_cell.fractional_coordinates(centers)
        target_centers = target_cell.cartesian_coordinates(fractional_centers)
    return positions + (target_centers - centers)


def full_strain_virial(
    positions: mx.array,
    cell: Cell,
    energy_function: Callable[[mx.array, Cell], mx.array],
    *,
    masses: mx.array | None,
    molecule_ids: object | None,
) -> mx.array:
    """Differentiate one MLX energy graph with respect to a full 3x3 cell strain.

    Applies homogeneous strain ``H -> H (I + eps)`` with molecularly strained
    coordinates and returns ``-dU/d_eps`` with shape ``(3, 3)``.

    Args:
        positions: Particle coordinates, shape ``(n_particles, 3)``.
        cell: Source orthorhombic or triclinic cell.
        energy_function: Scalar energy callable accepting strained coordinates
            and the corresponding strained cell.
        masses: Optional per-particle masses for molecular centers.
        molecule_ids: Optional contiguous per-particle molecule identifiers.

    Returns:
        The full ``(3, 3)`` configurational virial tensor ``-dU/d_eps``.
    """

    positions = as_mx_array(positions)
    source_matrix = cell.matrix

    def strained_energy(strain: mx.array) -> mx.array:
        target_cell = Cell(source_matrix + _matmul_3x3(source_matrix, strain))
        target_positions = molecularly_strained_positions(
            positions,
            source_cell=cell,
            target_cell=target_cell,
            masses=masses,
            molecule_ids=molecule_ids,
        )
        return energy_function(target_positions, target_cell)

    gradient = mx.grad(strained_energy)(
        mx.zeros((3, 3), dtype=positions.dtype),
    )
    return -gradient


def diagonal_strain_virial(
    positions: mx.array,
    cell: Cell,
    energy_function: Callable[[mx.array, Cell], mx.array],
    *,
    masses: mx.array | None,
    molecule_ids: object | None,
) -> mx.array:
    """Differentiate one MLX energy graph with respect to diagonal cell strain.

    Args:
        positions: Particle coordinates, shape ``(n_particles, 3)``.
        cell: Source orthorhombic cell.
        energy_function: Scalar energy callable accepting strained coordinates
            and the corresponding strained cell.
        masses: Optional per-particle masses for molecular centers.
        molecule_ids: Optional contiguous per-particle molecule identifiers.

    Returns:
        The diagonal configurational virial tensor, ``-dU/d(strain)``.

    Raises:
        ValueError: If the cell is not orthorhombic.
    """

    if not cell.is_orthorhombic:
        msg = "analytic diagonal strain virial requires an orthorhombic cell"
        raise ValueError(msg)
    positions = as_mx_array(positions)
    source_lengths = cell.lengths

    def strained_energy(strain: mx.array) -> mx.array:
        target_cell = Cell(source_lengths * (1.0 + strain))
        target_positions = molecularly_strained_positions(
            positions,
            source_cell=cell,
            target_cell=target_cell,
            masses=masses,
            molecule_ids=molecule_ids,
        )
        return energy_function(target_positions, target_cell)

    gradient = mx.grad(strained_energy)(
        mx.zeros((3,), dtype=positions.dtype),
    )
    return mx.diag(-gradient)


@dataclass(frozen=True)
class ForceScopeReport:
    """Metadata for a requested force-evaluation scope."""

    scope: ForceEvaluationScope
    supported: bool
    execution_path: str
    backend: str | None = None
    electrostatics: str | None = None
    production_total_only: bool = False
    diagnostic_components: bool = False
    direct_space: bool = False
    reciprocal_space: bool = False
    component_work: bool = False
    requires_full_system: bool = False
    unsupported_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the force-scope report as a plain JSON-serializable dict.

        Returns:
            The report's fields (scope, support flags, execution path, electrostatics,
                reason) as a dict.
        """

        return {
            "scope": self.scope,
            "supported": self.supported,
            "execution_path": self.execution_path,
            "backend": self.backend,
            "electrostatics": self.electrostatics,
            "production_total_only": self.production_total_only,
            "diagnostic_components": self.diagnostic_components,
            "direct_space": self.direct_space,
            "reciprocal_space": self.reciprocal_space,
            "component_work": self.component_work,
            "requires_full_system": self.requires_full_system,
            "unsupported_reason": self.unsupported_reason,
        }


@dataclass(frozen=True)
class NonbondedExecutionConfig:
    """Execution controls for MLX nonbonded pair evaluation."""

    backend: NonbondedBackend = "auto"
    electrostatics: NonbondedElectrostatics = "cutoff"
    tile_size: int = 512
    memory_budget_bytes: int | None = DEFAULT_DENSE_MEMORY_BUDGET_BYTES

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", validate_nonbonded_backend(self.backend))
        object.__setattr__(
            self,
            "electrostatics",
            validate_nonbonded_electrostatics(self.electrostatics),
        )
        if self.tile_size <= 0:
            msg = "tile_size must be positive"
            raise ValueError(msg)
        if self.memory_budget_bytes is not None and self.memory_budget_bytes <= 0:
            msg = "memory_budget_bytes must be positive when provided"
            raise ValueError(msg)


@dataclass(frozen=True)
class FullLoopNonbondedPolicy:
    """Evidence-backed nonbonded policy for full MD loops."""

    mode: FullLoopNonbondedMode
    use_neighbor_list: bool
    potential_backend: NonbondedBackend
    selected_backend: str
    selected_policy: str
    evidence: str
    neighbor_backend: str | None = None
    blocker: str | None = None


@dataclass(frozen=True)
class EwaldReferenceConfig:
    """Controls for the small-system Ewald reference electrostatics backend."""

    alpha: float = 0.35
    real_cutoff: float | None = None
    reciprocal_cutoff: int = 5
    charge_tolerance: float = 1e-5

    def __post_init__(self) -> None:
        if self.alpha <= 0.0:
            msg = "alpha must be positive"
            raise ValueError(msg)
        if self.real_cutoff is not None and self.real_cutoff <= 0.0:
            msg = "real_cutoff must be positive when provided"
            raise ValueError(msg)
        if self.reciprocal_cutoff < 0:
            msg = "reciprocal_cutoff must be non-negative"
            raise ValueError(msg)
        if self.charge_tolerance < 0.0:
            msg = "charge_tolerance must be non-negative"
            raise ValueError(msg)


def validate_nonbonded_backend(backend: str) -> NonbondedBackend:
    """Validate and normalize a nonbonded backend name.

    Args:
        backend: Backend name; one of ``"auto"``, ``"mlx_dense"``,
            ``"mlx_tiled"``, ``"mlx_pairs"``, ``"python_neighbor"``.

    Returns:
        The validated backend name.

    Raises:
        ValueError: If ``backend`` is not a recognized backend.
    """

    allowed = {"auto", "mlx_dense", "mlx_tiled", "mlx_pairs", "python_neighbor"}
    if backend not in allowed:
        msg = f"unknown nonbonded backend {backend!r}; expected one of {sorted(allowed)}"
        raise ValueError(msg)
    return backend  # type: ignore[return-value]


def validate_full_loop_nonbonded_mode(mode: str) -> FullLoopNonbondedMode:
    """Validate a full-loop nonbonded policy mode.

    Args:
        mode: Policy mode; one of ``"auto"``, ``"dense"``, ``"dynamic-neighbor"``.

    Returns:
        The validated mode.

    Raises:
        ValueError: If ``mode`` is not a recognized mode.
    """

    allowed = {"auto", "dense", "dynamic-neighbor"}
    if mode not in allowed:
        msg = f"unknown full-loop nonbonded mode {mode!r}; expected one of {sorted(allowed)}"
        raise ValueError(msg)
    return mode  # type: ignore[return-value]


def normalize_nonbonded_electrostatics(mode: str) -> NonbondedElectrostatics:
    """Normalize an electrostatics mode or known metadata alias.

    Args:
        mode: Electrostatics mode or alias (case/separator-insensitive), resolving
            to ``"cutoff"``, ``"ewald_reference"``, or ``"pme"``.

    Returns:
        The canonical electrostatics mode.

    Raises:
        ValueError: If ``mode`` does not resolve to a known electrostatics mode.
    """

    normalized = mode.strip().lower().replace("-", "_").replace(" ", "_")
    normalized = _ELECTROSTATICS_ALIASES.get(normalized, normalized)
    allowed = {"cutoff", "ewald_reference", "pme"}
    if normalized not in allowed:
        msg = f"unknown electrostatics mode {mode!r}; expected one of {sorted(allowed)}"
        raise ValueError(msg)
    return normalized  # type: ignore[return-value]


def validate_nonbonded_electrostatics(mode: str) -> NonbondedElectrostatics:
    """Validate an electrostatics mode for executable nonbonded evaluation.

    Args:
        mode: Electrostatics mode or alias to validate.

    Returns:
        The canonical electrostatics mode.

    Raises:
        ValueError: If ``mode`` is not a recognized electrostatics mode.
    """

    return normalize_nonbonded_electrostatics(mode)


def normalize_force_scope(scope: str) -> ForceEvaluationScope:
    """Validate and normalize a force-evaluation scope name.

    Args:
        scope: Scope name or alias (case/separator-insensitive), e.g. ``"total"``,
            ``"components"``, ``"direct_space"``, ``"reciprocal_space"``.

    Returns:
        The canonical force-evaluation scope.

    Raises:
        ValueError: If ``scope`` is not a recognized scope.
    """

    normalized = scope.strip().lower().replace("-", "_").replace(" ", "_")
    normalized = _FORCE_SCOPE_ALIASES.get(normalized, normalized)
    if normalized not in FORCE_EVALUATION_SCOPES:
        msg = f"unknown force scope {scope!r}; expected one of {list(FORCE_EVALUATION_SCOPES)}"
        raise ValueError(msg)
    return normalized  # type: ignore[return-value]


def ewald_reference_coulomb_energy(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float = 1.0,
    config: EwaldReferenceConfig | None = None,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Evaluate neutral orthorhombic Ewald Coulomb energy.

    This is a correctness reference for small periodic systems. It is not a
    particle-mesh implementation and is intentionally kept separate from the
    production nonbonded force path until force validation is complete.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges, shape ``(n_atoms,)``; the system must be
            net-neutral.
        cell: Periodic orthorhombic `Cell` (triclinic is unsupported).
        coulomb_constant: Coulomb prefactor in the configured unit system. Defaults to ``1.0``.
        config: Ewald reference parameters (alpha, cutoffs, charge tolerance);
            ``None`` uses defaults. Defaults to ``None``.

    Returns:
        An ``(energy, components)`` tuple: scalar total Coulomb energy and a dict
            of ``coulomb_real``/``coulomb_reciprocal``/``coulomb_self`` parts.

    Raises:
        ValueError: If shapes are wrong, the cell is non-orthorhombic, lengths are
            non-positive, or the system is not neutral.
    """

    config = EwaldReferenceConfig() if config is None else config
    positions = mx.array(positions, dtype=mx.float32)
    charges = mx.array(charges, dtype=mx.float32)
    if positions.ndim != 2 or positions.shape[1] != 3:
        msg = "positions must have shape (n_atoms, 3)"
        raise ValueError(msg)
    if charges.shape != (positions.shape[0],):
        msg = "charges must have shape (n_atoms,)"
        raise ValueError(msg)
    if not cell.is_orthorhombic:
        msg = (
            "Ewald reference currently supports orthorhombic cells only; "
            "triclinic cells are not supported"
        )
        raise ValueError(msg)
    cell_lengths = np.asarray(cell.lengths, dtype=np.float32)
    if cell_lengths.shape != (3,) or np.any(cell_lengths <= 0.0):
        msg = "Ewald reference requires positive orthorhombic cell lengths"
        raise ValueError(msg)
    net_charge = float(np.asarray(mx.sum(charges)))
    if abs(net_charge) > config.charge_tolerance:
        msg = (
            "Ewald reference electrostatics requires a neutral system: "
            f"net_charge={net_charge:g}"
        )
        raise ValueError(msg)

    real_cutoff = config.real_cutoff
    if real_cutoff is None:
        real_cutoff = 0.5 * float(np.min(cell_lengths))
    real_shifts = _ewald_real_shifts(cell_lengths, real_cutoff)
    k_vectors = _ewald_k_vectors(cell_lengths, config.reciprocal_cutoff)

    real_energy = _ewald_real_energy(
        positions,
        charges,
        real_shifts,
        alpha=config.alpha,
        cutoff=real_cutoff,
        coulomb_constant=coulomb_constant,
    )
    reciprocal_energy = _ewald_reciprocal_energy(
        positions,
        charges,
        k_vectors,
        cell_lengths=cell_lengths,
        alpha=config.alpha,
        coulomb_constant=coulomb_constant,
    )
    self_energy = (
        -float(coulomb_constant)
        * config.alpha
        / float(np.sqrt(np.pi))
        * mx.sum(charges * charges)
    )
    total = real_energy + reciprocal_energy + self_energy
    return total, {
        "coulomb_real": real_energy,
        "coulomb_reciprocal": reciprocal_energy,
        "coulomb_self": self_energy,
    }


def ewald_reference_coulomb_energy_forces(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float = 1.0,
    config: EwaldReferenceConfig | None = None,
) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
    """Evaluate neutral orthorhombic Ewald Coulomb energy and analytical forces.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges, shape ``(n_atoms,)``; the system must be
            net-neutral.
        cell: Periodic orthorhombic `Cell` (triclinic is unsupported).
        coulomb_constant: Coulomb prefactor in the configured unit system. Defaults to ``1.0``.
        config: Ewald reference parameters; ``None`` uses defaults. Defaults to ``None``.

    Returns:
        An ``(energy, forces, components)`` tuple: scalar energy, ``(n_atoms, 3)`` forces,
            and the real/reciprocal/self component dict.

    Raises:
        ValueError: If shapes/cell are invalid or the system is not neutral.
    """

    total, forces, components = _ewald_reference_coulomb_energy_forces_impl(
        positions,
        charges,
        cell,
        coulomb_constant=coulomb_constant,
        config=config,
        include_components=True,
    )
    if components is None:
        msg = "Ewald component evaluation did not produce components"
        raise RuntimeError(msg)
    return total, forces, components


def ewald_reference_coulomb_total_energy_forces(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float = 1.0,
    config: EwaldReferenceConfig | None = None,
) -> tuple[mx.array, mx.array]:
    """Evaluate neutral orthorhombic Ewald Coulomb total energy and forces.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges, shape ``(n_atoms,)``; the system must be
            net-neutral.
        cell: Periodic orthorhombic `Cell` (triclinic is unsupported).
        coulomb_constant: Coulomb prefactor in the configured unit system. Defaults to ``1.0``.
        config: Ewald reference parameters; ``None`` uses defaults. Defaults to ``None``.

    Returns:
        An ``(energy, forces)`` tuple: scalar total energy and ``(n_atoms, 3)`` forces.

    Raises:
        ValueError: If shapes/cell are invalid or the system is not neutral.
    """

    total, forces, _ = _ewald_reference_coulomb_energy_forces_impl(
        positions,
        charges,
        cell,
        coulomb_constant=coulomb_constant,
        config=config,
        include_components=False,
    )
    return total, forces


def _ewald_reference_coulomb_energy_forces_impl(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float,
    config: EwaldReferenceConfig | None,
    include_components: bool,
) -> tuple[mx.array, mx.array, dict[str, mx.array] | None]:
    config = EwaldReferenceConfig() if config is None else config
    positions = mx.array(positions, dtype=mx.float32)
    charges = mx.array(charges, dtype=mx.float32)
    if positions.ndim != 2 or positions.shape[1] != 3:
        msg = "positions must have shape (n_atoms, 3)"
        raise ValueError(msg)
    if charges.shape != (positions.shape[0],):
        msg = "charges must have shape (n_atoms,)"
        raise ValueError(msg)
    if not cell.is_orthorhombic:
        msg = (
            "Ewald reference currently supports orthorhombic cells only; "
            "triclinic cells are not supported"
        )
        raise ValueError(msg)
    cell_lengths = np.asarray(cell.lengths, dtype=np.float32)
    if cell_lengths.shape != (3,) or np.any(cell_lengths <= 0.0):
        msg = "Ewald reference requires positive orthorhombic cell lengths"
        raise ValueError(msg)
    net_charge = float(np.asarray(mx.sum(charges)))
    if abs(net_charge) > config.charge_tolerance:
        msg = (
            "Ewald reference electrostatics requires a neutral system: "
            f"net_charge={net_charge:g}"
        )
        raise ValueError(msg)

    real_cutoff = config.real_cutoff
    if real_cutoff is None:
        real_cutoff = 0.5 * float(np.min(cell_lengths))
    real_shifts = _ewald_real_shifts(cell_lengths, real_cutoff)
    k_vectors = _ewald_k_vectors(cell_lengths, config.reciprocal_cutoff)

    real_energy, real_forces = _ewald_real_energy_forces(
        positions,
        charges,
        real_shifts,
        alpha=config.alpha,
        cutoff=real_cutoff,
        coulomb_constant=coulomb_constant,
    )
    reciprocal_energy, reciprocal_forces = _ewald_reciprocal_energy_forces(
        positions,
        charges,
        k_vectors,
        cell_lengths=cell_lengths,
        alpha=config.alpha,
        coulomb_constant=coulomb_constant,
    )
    self_energy = (
        -float(coulomb_constant)
        * config.alpha
        / float(np.sqrt(np.pi))
        * mx.sum(charges * charges)
    )
    total = real_energy + reciprocal_energy + self_energy
    components = None
    if include_components:
        components = {
            "coulomb_real": real_energy,
            "coulomb_reciprocal": reciprocal_energy,
            "coulomb_self": self_energy,
        }
    return total, real_forces + reciprocal_forces, components


def estimate_dense_nonbonded_bytes(n_atoms: int, *, components: str = "combined") -> int:
    """Return a conservative estimate for dense MLX nonbonded temporaries.

    Args:
        n_atoms: Number of atoms in the dense evaluation.
        components: ``"lj"`` for Lennard-Jones-only temporaries or ``"combined"``
            for LJ+Coulomb. Defaults to ``"combined"``.

    Returns:
        The estimated peak temporary size in bytes (grows as ``n_atoms²``).

    Raises:
        ValueError: If ``n_atoms`` is negative.
    """

    if n_atoms < 0:
        msg = "n_atoms must be non-negative"
        raise ValueError(msg)
    # Pair displacement takes three dense float matrices. The remaining factors
    # cover r2, masks/scales, mixed parameters, energies, and force scalars.
    factor = 14 if components == "lj" else 22
    return int(n_atoms) * int(n_atoms) * factor * _FLOAT_BYTES


def _dense_topology_bytes(n_atoms: int) -> int:
    """Count one mask and two scale matrices in both NumPy and MLX."""

    return 2 * (1 + 2 * _FLOAT_BYTES) * n_atoms**2 if n_atoms > 1 else 0


def _pair_workspace_bytes(
    n_atoms: int, *, components: str, tile_size: int, topology: Topology | None
) -> int:
    # Row tiles bound pair arithmetic. A supplied topology still builds a
    # full mask and two scale matrices, first in NumPy and then in MLX.
    if n_atoms <= 1:
        return 0
    rows = min(n_atoms, tile_size)
    size = estimate_dense_nonbonded_bytes(n_atoms, components=components) * rows // n_atoms
    if topology is not None:
        size += _dense_topology_bytes(n_atoms)
    return size


def _check_pair_workspace(
    n_atoms: int, *, components: str, tile_size: int, topology: Topology | None
) -> None:
    _admission.ensure_workspace(
        _pair_workspace_bytes(
            n_atoms, components=components, tile_size=tile_size, topology=topology
        )
    )


def choose_nonbonded_backend(
    *,
    requested: NonbondedBackend,
    n_atoms: int,
    pairs_provided: bool,
    estimated_dense_bytes: int,
    memory_budget_bytes: int | None,
) -> NonbondedBackend:
    """Choose the concrete backend for one nonbonded evaluation.

    Args:
        requested: The requested backend; ``"auto"`` resolves from the inputs below.
        n_atoms: Number of atoms in the evaluation.
        pairs_provided: Whether an explicit pair list is supplied.
        estimated_dense_bytes: Estimated dense temporary size (see
            `estimate_dense_nonbonded_bytes`).
        memory_budget_bytes: Dense memory budget in bytes; ``None`` means unbounded.

    Returns:
        The concrete backend to execute.

    Raises:
        MemoryError: If ``"mlx_dense"`` is explicitly requested but exceeds the budget.
    """

    validate_nonbonded_backend(requested)
    if requested == "auto":
        if pairs_provided:
            return "mlx_pairs"
        if _within_budget(estimated_dense_bytes, memory_budget_bytes):
            return "mlx_dense"
        return "mlx_tiled"
    if requested == "python_neighbor":
        return "mlx_pairs" if pairs_provided else "mlx_tiled"
    if requested == "mlx_dense" and not _within_budget(estimated_dense_bytes, memory_budget_bytes):
        budget = "unbounded" if memory_budget_bytes is None else str(memory_budget_bytes)
        msg = (
            "mlx_dense nonbonded evaluation exceeds memory budget: "
            f"estimated_dense_bytes={estimated_dense_bytes}, memory_budget_bytes={budget}"
        )
        raise MemoryError(msg)
    return requested


def choose_full_loop_nonbonded_policy(
    *,
    mode: str,
    n_atoms: int,
    cutoff: float | None,
    cell_provided: bool,
    dense_threshold: int = DEFAULT_FULL_LOOP_DENSE_THRESHOLD,
) -> FullLoopNonbondedPolicy:
    """Choose the default nonbonded policy for a complete MD loop.

    The default is based on S1/S2 full-loop and staged-neighbor evidence: above
    the dense threshold use a dynamic neighbor list with compacted pairs
    (``mlx_cell_pairs``), which is measured to dominate the padded-block path at
    every tested scale (see ``DEFAULT_LARGE_SYSTEM_NEIGHBOR_BACKEND``), while
    preserving explicit dense and fallback modes.

    Args:
        mode: Requested policy mode (``"auto"``, ``"dense"``, ``"dynamic-neighbor"``).
        n_atoms: Number of atoms in the loop.
        cutoff: Nonbonded cutoff; required (finite, positive) for the neighbor-list path.
        cell_provided: Whether a periodic cell is available.
        dense_threshold: Atom count above which ``"auto"`` switches to a dynamic
            neighbor list. Defaults to ``DEFAULT_FULL_LOOP_DENSE_THRESHOLD``.

    Returns:
        The selected `FullLoopNonbondedPolicy` (backend, neighbor-list use,
            and the evidence/blocker provenance).

    Raises:
        ValueError: If counts are negative, or a ``"dynamic-neighbor"`` request
            lacks a periodic cell or a finite positive cutoff.
    """

    concrete_mode = validate_full_loop_nonbonded_mode(mode)
    if n_atoms < 0:
        msg = "n_atoms must be non-negative"
        raise ValueError(msg)
    if dense_threshold < 0:
        msg = "dense_threshold must be non-negative"
        raise ValueError(msg)

    if concrete_mode == "dense":
        return FullLoopNonbondedPolicy(
            mode=concrete_mode,
            use_neighbor_list=False,
            potential_backend="mlx_dense",
            selected_backend="mlx_dense",
            selected_policy="mode:dense",
            evidence="explicit-user-mode",
        )

    finite_positive_cutoff = cutoff is not None and bool(np.isfinite(cutoff)) and cutoff > 0.0
    periodic_cutoff_available = cell_provided and finite_positive_cutoff
    if concrete_mode == "dynamic-neighbor":
        if not cell_provided:
            msg = "dynamic-neighbor mode requires a periodic cell"
            raise ValueError(msg)
        if not finite_positive_cutoff:
            msg = "dynamic-neighbor mode requires a finite positive cutoff"
            raise ValueError(msg)

    if periodic_cutoff_available and (
        concrete_mode == "dynamic-neighbor" or n_atoms > dense_threshold
    ):
        policy = (
            "mode:dynamic-neighbor"
            if concrete_mode == "dynamic-neighbor"
            else f"auto:evidence_dynamic_neighbor; dense_threshold:{dense_threshold}"
        )
        evidence = (
            "s1_s2_s3_full_loop_policy_evidence"
            if concrete_mode == "auto"
            else "explicit-user-mode"
        )
        return FullLoopNonbondedPolicy(
            mode=concrete_mode,
            use_neighbor_list=True,
            potential_backend="mlx_pairs",
            selected_backend=f"dynamic-neighbor+{DEFAULT_LARGE_SYSTEM_NEIGHBOR_BACKEND}",
            selected_policy=policy,
            evidence=evidence,
            neighbor_backend=DEFAULT_LARGE_SYSTEM_NEIGHBOR_BACKEND,
        )

    blocker = None
    selected_policy = f"auto:evidence_dense_below_threshold; dense_threshold:{dense_threshold}"
    evidence = "s3_small_system_dense_threshold"
    if not periodic_cutoff_available:
        blocker = (
            "dynamic_neighbor_requires_periodic_cutoff"
            if not cell_provided or cutoff is None
            else "dynamic_neighbor_requires_finite_positive_cutoff"
        )
        selected_policy = f"auto:fallback_dense_{blocker}"
        evidence = "safety-fallback"

    return FullLoopNonbondedPolicy(
        mode=concrete_mode,
        use_neighbor_list=False,
        potential_backend="auto",
        selected_backend="mlx_dense",
        selected_policy=selected_policy,
        evidence=evidence,
        blocker=blocker,
    )


def _within_budget(estimated_dense_bytes: int, memory_budget_bytes: int | None) -> bool:
    return memory_budget_bytes is None or estimated_dense_bytes <= memory_budget_bytes


def dense_lj_energy_forces(
    positions: mx.array,
    *,
    epsilon: float,
    sigma: float,
    cutoff: float | None,
    shift: bool,
    cell: Cell | None,
    topology: Topology | None,
    one_four_scale: float,
    tile_size: int | None = None,
) -> tuple[mx.array, mx.array]:
    """Evaluate uniform Lennard-Jones energy and forces with dense MLX arrays.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        epsilon: Uniform LJ well depth ε.
        sigma: Uniform LJ diameter σ.
        cutoff: Pair cutoff distance; ``None`` disables the cutoff.
        shift: Whether to energy-shift the potential to zero at the cutoff.
        cell: Optional periodic cell for minimum-image distances; ``None`` is non-periodic.
        topology: Optional topology supplying exclusions and 1-4 scaling; ``None`` is all-pairs.
        one_four_scale: Scale factor applied to 1-4 interactions.
        tile_size: If set, evaluate in row tiles of this size instead of one dense
            matrix. Defaults to ``None``.

    Returns:
        An ``(energy, forces)`` tuple: scalar LJ energy and ``(n_atoms, 3)`` forces.
    """

    if tile_size is not None:
        return tiled_lj_energy_forces(
            positions,
            epsilon=epsilon,
            sigma=sigma,
            cutoff=cutoff,
            shift=shift,
            cell=cell,
            topology=topology,
            one_four_scale=one_four_scale,
            tile_size=tile_size,
        )
    n_atoms = int(positions.shape[0])
    if n_atoms <= 1:
        return _zero_energy(positions), mx.zeros_like(positions)
    _check_pair_workspace(n_atoms, components="lj", tile_size=n_atoms, topology=topology)
    displacement = positions[:, None, :] - positions[None, :, :]
    if cell is not None:
        displacement = cell.minimum_image(displacement)
    r2 = mx.sum(displacement * displacement, axis=-1)
    pair_mask, scales, _ = dense_pair_mask_and_scales(
        n_atoms,
        r2=r2,
        cutoff=cutoff,
        topology=topology,
        lj_one_four_scale=one_four_scale,
        coulomb_one_four_scale=one_four_scale,
    )
    energy, forces = _lj_from_displacement(
        displacement,
        r2,
        pair_mask,
        scales,
        epsilon=epsilon,
        sigma=sigma,
        cutoff=cutoff,
        shift=shift,
    )
    return energy, forces


def tiled_lj_energy_forces(
    positions: mx.array,
    *,
    epsilon: float,
    sigma: float,
    cutoff: float | None,
    shift: bool,
    cell: Cell | None,
    topology: Topology | None,
    one_four_scale: float,
    tile_size: int,
) -> tuple[mx.array, mx.array]:
    """Evaluate uniform Lennard-Jones energy and forces by row tiles.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        epsilon: Uniform LJ well depth ε.
        sigma: Uniform LJ diameter σ.
        cutoff: Pair cutoff distance; ``None`` disables the cutoff.
        shift: Whether to energy-shift the potential to zero at the cutoff.
        cell: Optional periodic cell for minimum-image distances; ``None`` is non-periodic.
        topology: Optional topology supplying exclusions and 1-4 scaling; ``None`` is all-pairs.
        one_four_scale: Scale factor applied to 1-4 interactions.
        tile_size: Row-block size for the tiled evaluation.

    Returns:
        An ``(energy, forces)`` tuple: scalar LJ energy and ``(n_atoms, 3)`` forces.
    """

    n_atoms = int(positions.shape[0])
    if n_atoms <= 1:
        return _zero_energy(positions), mx.zeros_like(positions)
    _check_pair_workspace(n_atoms, components="lj", tile_size=tile_size, topology=topology)
    topology_mask, lj_scales, _ = topology_dense_matrices(
        n_atoms,
        topology=topology,
        lj_one_four_scale=one_four_scale,
        coulomb_one_four_scale=one_four_scale,
    )
    force_blocks = []
    total_energy = _zero_energy(positions)
    cols = mx.arange(n_atoms)
    for start in range(0, n_atoms, tile_size):
        stop = min(start + tile_size, n_atoms)
        block = positions[start:stop]
        rows = mx.arange(stop - start) + start
        displacement = block[:, None, :] - positions[None, :, :]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = rows[:, None] != cols[None, :]
        if topology_mask is not None:
            pair_mask = pair_mask & topology_mask[start:stop]
        if cutoff is not None:
            pair_mask = pair_mask & (r2 < cutoff * cutoff)
        scales = mx.ones_like(r2)
        if lj_scales is not None:
            scales = lj_scales[start:stop]
        energy, forces = _lj_from_displacement(
            displacement,
            r2,
            pair_mask,
            scales,
            epsilon=epsilon,
            sigma=sigma,
            cutoff=cutoff,
            shift=shift,
        )
        total_energy = total_energy + energy
        force_blocks.append(forces)
    return total_energy, mx.concatenate(force_blocks, axis=0)


def dense_combined_energy_forces(
    positions: mx.array,
    *,
    sigma: mx.array,
    epsilon: mx.array,
    charges: mx.array,
    coulomb_constant: float,
    cutoff: float | None,
    lj_shift: bool,
    coulomb_shift: bool,
    cell: Cell | None,
    topology: Topology | None,
    lj_one_four_scale: float,
    coulomb_one_four_scale: float,
    tile_size: int | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Evaluate mixed LJ+Coulomb energy components and forces with dense MLX arrays.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        sigma: Per-atom LJ diameters, shape ``(n_atoms,)`` (Lorentz-Berthelot mixed).
        epsilon: Per-atom LJ well depths, shape ``(n_atoms,)`` (Lorentz-Berthelot mixed).
        charges: Per-atom partial charges, shape ``(n_atoms,)``.
        coulomb_constant: Coulomb prefactor in the configured unit system.
        cutoff: Pair cutoff distance; ``None`` disables the cutoff.
        lj_shift: Whether to energy-shift the LJ term at the cutoff.
        coulomb_shift: Whether to shift the Coulomb term at the cutoff.
        cell: Optional periodic cell for minimum-image distances.
        topology: Optional topology supplying exclusions and 1-4 scaling.
        lj_one_four_scale: 1-4 scale factor for the LJ term.
        coulomb_one_four_scale: 1-4 scale factor for the Coulomb term.
        tile_size: If set, evaluate in row tiles of this size. Defaults to ``None``.

    Returns:
        An ``(lj_energy, coulomb_energy, forces)`` tuple: the two scalar energy
            components and ``(n_atoms, 3)`` forces.
    """

    if tile_size is not None:
        return tiled_combined_energy_forces(
            positions,
            sigma=sigma,
            epsilon=epsilon,
            charges=charges,
            coulomb_constant=coulomb_constant,
            cutoff=cutoff,
            lj_shift=lj_shift,
            coulomb_shift=coulomb_shift,
            cell=cell,
            topology=topology,
            lj_one_four_scale=lj_one_four_scale,
            coulomb_one_four_scale=coulomb_one_four_scale,
            tile_size=tile_size,
        )
    n_atoms = int(positions.shape[0])
    if n_atoms <= 1:
        zero = _zero_energy(positions)
        return zero, zero, mx.zeros_like(positions)
    _check_pair_workspace(n_atoms, components="combined", tile_size=n_atoms, topology=topology)
    displacement = positions[:, None, :] - positions[None, :, :]
    if cell is not None:
        displacement = cell.minimum_image(displacement)
    r2 = mx.sum(displacement * displacement, axis=-1)
    pair_mask, lj_scales, coulomb_scales = dense_pair_mask_and_scales(
        n_atoms,
        r2=r2,
        cutoff=cutoff,
        topology=topology,
        lj_one_four_scale=lj_one_four_scale,
        coulomb_one_four_scale=coulomb_one_four_scale,
    )
    sigma_ij = 0.5 * (sigma[:, None] + sigma[None, :])
    epsilon_ij = mx.sqrt(epsilon[:, None] * epsilon[None, :])
    qij = charges[:, None] * charges[None, :]
    lj_energy, coulomb_energy, forces = _combined_from_displacement(
        displacement,
        r2,
        pair_mask,
        lj_scales,
        coulomb_scales,
        sigma_ij=sigma_ij,
        epsilon_ij=epsilon_ij,
        qij=qij,
        coulomb_constant=coulomb_constant,
        cutoff=cutoff,
        lj_shift=lj_shift,
        coulomb_shift=coulomb_shift,
    )
    return lj_energy, coulomb_energy, forces


def tiled_combined_energy_forces(
    positions: mx.array,
    *,
    sigma: mx.array,
    epsilon: mx.array,
    charges: mx.array,
    coulomb_constant: float,
    cutoff: float | None,
    lj_shift: bool,
    coulomb_shift: bool,
    cell: Cell | None,
    topology: Topology | None,
    lj_one_four_scale: float,
    coulomb_one_four_scale: float,
    tile_size: int,
) -> tuple[mx.array, mx.array, mx.array]:
    """Evaluate mixed LJ+Coulomb energy components and forces by row tiles.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        sigma: Per-atom LJ diameters, shape ``(n_atoms,)`` (Lorentz-Berthelot mixed).
        epsilon: Per-atom LJ well depths, shape ``(n_atoms,)`` (Lorentz-Berthelot mixed).
        charges: Per-atom partial charges, shape ``(n_atoms,)``.
        coulomb_constant: Coulomb prefactor in the configured unit system.
        cutoff: Pair cutoff distance; ``None`` disables the cutoff.
        lj_shift: Whether to energy-shift the LJ term at the cutoff.
        coulomb_shift: Whether to shift the Coulomb term at the cutoff.
        cell: Optional periodic cell for minimum-image distances.
        topology: Optional topology supplying exclusions and 1-4 scaling.
        lj_one_four_scale: 1-4 scale factor for the LJ term.
        coulomb_one_four_scale: 1-4 scale factor for the Coulomb term.
        tile_size: Row-block size for the tiled evaluation.

    Returns:
        An ``(lj_energy, coulomb_energy, forces)`` tuple: the two scalar energy
            components and ``(n_atoms, 3)`` forces.
    """

    n_atoms = int(positions.shape[0])
    if n_atoms <= 1:
        zero = _zero_energy(positions)
        return zero, zero, mx.zeros_like(positions)
    _check_pair_workspace(n_atoms, components="combined", tile_size=tile_size, topology=topology)
    topology_mask, lj_scale_matrix, coulomb_scale_matrix = topology_dense_matrices(
        n_atoms,
        topology=topology,
        lj_one_four_scale=lj_one_four_scale,
        coulomb_one_four_scale=coulomb_one_four_scale,
    )
    force_blocks = []
    total_lj = _zero_energy(positions)
    total_coulomb = _zero_energy(positions)
    cols = mx.arange(n_atoms)
    for start in range(0, n_atoms, tile_size):
        stop = min(start + tile_size, n_atoms)
        block = positions[start:stop]
        rows = mx.arange(stop - start) + start
        displacement = block[:, None, :] - positions[None, :, :]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = rows[:, None] != cols[None, :]
        if topology_mask is not None:
            pair_mask = pair_mask & topology_mask[start:stop]
        if cutoff is not None:
            pair_mask = pair_mask & (r2 < cutoff * cutoff)
        sigma_ij = 0.5 * (sigma[start:stop, None] + sigma[None, :])
        epsilon_ij = mx.sqrt(epsilon[start:stop, None] * epsilon[None, :])
        qij = charges[start:stop, None] * charges[None, :]
        lj_scales = mx.ones_like(r2)
        coulomb_scales = mx.ones_like(r2)
        if lj_scale_matrix is not None:
            lj_scales = lj_scale_matrix[start:stop]
        if coulomb_scale_matrix is not None:
            coulomb_scales = coulomb_scale_matrix[start:stop]
        lj_energy, coulomb_energy, forces = _combined_from_displacement(
            displacement,
            r2,
            pair_mask,
            lj_scales,
            coulomb_scales,
            sigma_ij=sigma_ij,
            epsilon_ij=epsilon_ij,
            qij=qij,
            coulomb_constant=coulomb_constant,
            cutoff=cutoff,
            lj_shift=lj_shift,
            coulomb_shift=coulomb_shift,
        )
        total_lj = total_lj + lj_energy
        total_coulomb = total_coulomb + coulomb_energy
        force_blocks.append(forces)
    return total_lj, total_coulomb, mx.concatenate(force_blocks, axis=0)


def dense_pair_mask_and_scales(
    n_atoms: int,
    *,
    r2: mx.array,
    cutoff: float | None,
    topology: Topology | None,
    lj_one_four_scale: float,
    coulomb_one_four_scale: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """Return dense pair mask and scale matrices.

    Args:
        n_atoms: Number of atoms (mask side length).
        r2: Pairwise squared distances, shape ``(n_atoms, n_atoms)``.
        cutoff: Pair cutoff distance; ``None`` disables the distance mask.
        topology: Optional topology supplying exclusions and 1-4 scaling.
        lj_one_four_scale: 1-4 scale factor for the LJ scale matrix.
        coulomb_one_four_scale: 1-4 scale factor for the Coulomb scale matrix.

    Returns:
        A ``(pair_mask, lj_scales, coulomb_scales)`` tuple of ``(n_atoms, n_atoms)``
            arrays: a boolean inclusion mask and the per-pair LJ/Coulomb scales.
    """

    indices = mx.arange(n_atoms)
    pair_mask = indices[:, None] != indices[None, :]
    topology_mask, lj_scales, coulomb_scales = topology_dense_matrices(
        n_atoms,
        topology=topology,
        lj_one_four_scale=lj_one_four_scale,
        coulomb_one_four_scale=coulomb_one_four_scale,
    )
    if topology_mask is not None:
        pair_mask = pair_mask & topology_mask
    if cutoff is not None:
        pair_mask = pair_mask & (r2 < cutoff * cutoff)
    if lj_scales is None:
        lj_scales = mx.ones_like(r2)
    if coulomb_scales is None:
        coulomb_scales = mx.ones_like(r2)
    return pair_mask, lj_scales, coulomb_scales


def topology_dense_matrices(
    n_atoms: int,
    *,
    topology: Topology | None,
    lj_one_four_scale: float,
    coulomb_one_four_scale: float,
) -> tuple[mx.array | None, mx.array | None, mx.array | None]:
    """Build dense topology masks/scales without creating explicit pair lists.

    Args:
        n_atoms: Number of atoms (matrix side length).
        topology: Topology supplying exclusions and 1-4 pairs; ``None`` returns all-``None``.
        lj_one_four_scale: 1-4 scale factor for the LJ scale matrix.
        coulomb_one_four_scale: 1-4 scale factor for the Coulomb scale matrix.

    Returns:
        A ``(mask, lj_scales, coulomb_scales)`` tuple of ``(n_atoms, n_atoms)``
            arrays, or all ``None`` when ``topology`` is ``None``.

    Raises:
        ValueError: If ``topology.n_atoms`` does not equal ``n_atoms``.
    """

    if topology is None:
        return None, None, None
    if topology.n_atoms != n_atoms:
        msg = "topology.n_atoms must match positions"
        raise ValueError(msg)
    enabled = np.ones((n_atoms, n_atoms), dtype=np.bool_)
    np.fill_diagonal(enabled, False)
    exclusions = np.asarray(topology.exclusions, dtype=np.int32)
    if exclusions.size:
        enabled[exclusions[:, 0], exclusions[:, 1]] = False
        enabled[exclusions[:, 1], exclusions[:, 0]] = False
    lj_scales = np.ones((n_atoms, n_atoms), dtype=np.float32)
    coulomb_scales = np.ones((n_atoms, n_atoms), dtype=np.float32)
    one_four = np.asarray(topology.one_four_pairs, dtype=np.int32)
    if one_four.size:
        lj_scales[one_four[:, 0], one_four[:, 1]] = float(lj_one_four_scale)
        lj_scales[one_four[:, 1], one_four[:, 0]] = float(lj_one_four_scale)
        coulomb_scales[one_four[:, 0], one_four[:, 1]] = float(coulomb_one_four_scale)
        coulomb_scales[one_four[:, 1], one_four[:, 0]] = float(coulomb_one_four_scale)
    return mx.array(enabled), mx.array(lj_scales), mx.array(coulomb_scales)


def _lj_from_displacement(
    displacement: mx.array,
    r2: mx.array,
    pair_mask: mx.array,
    scales: mx.array,
    *,
    epsilon: float,
    sigma: float,
    cutoff: float | None,
    shift: bool,
) -> tuple[mx.array, mx.array]:
    safe_r2 = mx.where(pair_mask, r2, 1.0)
    sigma2_over_r2 = (sigma * sigma) / safe_r2
    inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
    inv_r12 = inv_r6 * inv_r6
    pair_energy = 4.0 * epsilon * (inv_r12 - inv_r6)
    if shift and cutoff is not None:
        sigma2_over_rc2 = (sigma * sigma) / (cutoff * cutoff)
        inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
        inv_rc12 = inv_rc6 * inv_rc6
        pair_energy = pair_energy - 4.0 * epsilon * (inv_rc12 - inv_rc6)
    pair_energy = mx.where(pair_mask, pair_energy * scales, 0.0)
    scalar = 24.0 * epsilon * (2.0 * inv_r12 - inv_r6) / safe_r2
    scalar = mx.where(pair_mask, scalar * scales, 0.0)
    forces = mx.sum(scalar[:, :, None] * displacement, axis=1)
    return 0.5 * mx.sum(pair_energy), forces


def _combined_from_displacement(
    displacement: mx.array,
    r2: mx.array,
    pair_mask: mx.array,
    lj_scales: mx.array,
    coulomb_scales: mx.array,
    *,
    sigma_ij: mx.array,
    epsilon_ij: mx.array,
    qij: mx.array,
    coulomb_constant: float,
    cutoff: float | None,
    lj_shift: bool,
    coulomb_shift: bool,
) -> tuple[mx.array, mx.array, mx.array]:
    safe_r2 = mx.where(pair_mask, r2, 1.0)
    distance = mx.sqrt(safe_r2)

    sigma2_over_r2 = (sigma_ij * sigma_ij) / safe_r2
    inv_r6 = sigma2_over_r2 * sigma2_over_r2 * sigma2_over_r2
    inv_r12 = inv_r6 * inv_r6
    lj_pair_energy = 4.0 * epsilon_ij * (inv_r12 - inv_r6)
    if lj_shift and cutoff is not None:
        sigma2_over_rc2 = (sigma_ij * sigma_ij) / (cutoff * cutoff)
        inv_rc6 = sigma2_over_rc2 * sigma2_over_rc2 * sigma2_over_rc2
        inv_rc12 = inv_rc6 * inv_rc6
        lj_pair_energy = lj_pair_energy - 4.0 * epsilon_ij * (inv_rc12 - inv_rc6)
    lj_pair_energy = mx.where(pair_mask, lj_pair_energy * lj_scales, 0.0)

    coulomb_pair_energy = coulomb_constant * qij / distance
    if coulomb_shift and cutoff is not None:
        coulomb_pair_energy = coulomb_pair_energy - coulomb_constant * qij / cutoff
    coulomb_pair_energy = mx.where(pair_mask, coulomb_pair_energy * coulomb_scales, 0.0)

    lj_scalar = 24.0 * epsilon_ij * (2.0 * inv_r12 - inv_r6) / safe_r2
    coulomb_scalar = coulomb_constant * qij / (safe_r2 * distance)
    scalar = mx.where(
        pair_mask,
        lj_scalar * lj_scales + coulomb_scalar * coulomb_scales,
        0.0,
    )
    forces = mx.sum(scalar[:, :, None] * displacement, axis=1)
    return 0.5 * mx.sum(lj_pair_energy), 0.5 * mx.sum(coulomb_pair_energy), forces


def _ewald_real_shifts(cell_lengths: np.ndarray, cutoff: float) -> mx.array:
    ranges = [
        range(
            -int(ceil(float(cutoff) / float(length))) - 1,
            int(ceil(float(cutoff) / float(length))) + 2,
        )
        for length in cell_lengths
    ]
    shifts = [
        (
            nx * float(cell_lengths[0]),
            ny * float(cell_lengths[1]),
            nz * float(cell_lengths[2]),
        )
        for nx in ranges[0]
        for ny in ranges[1]
        for nz in ranges[2]
    ]
    return mx.array(np.asarray(shifts, dtype=np.float32))


def _ewald_k_vectors(cell_lengths: np.ndarray, reciprocal_cutoff: int) -> mx.array:
    if reciprocal_cutoff == 0:
        return mx.array(np.empty((0, 3), dtype=np.float32))
    vectors = []
    for nx in range(-reciprocal_cutoff, reciprocal_cutoff + 1):
        for ny in range(-reciprocal_cutoff, reciprocal_cutoff + 1):
            for nz in range(-reciprocal_cutoff, reciprocal_cutoff + 1):
                if nx == 0 and ny == 0 and nz == 0:
                    continue
                vectors.append(
                    (
                        2.0 * np.pi * nx / float(cell_lengths[0]),
                        2.0 * np.pi * ny / float(cell_lengths[1]),
                        2.0 * np.pi * nz / float(cell_lengths[2]),
                    )
                )
    return mx.array(np.asarray(vectors, dtype=np.float32))


def _ewald_real_energy(
    positions: mx.array,
    charges: mx.array,
    shifts: mx.array,
    *,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
) -> mx.array:
    displacement = positions[:, None, None, :] - positions[None, :, None, :] + shifts
    r2 = mx.sum(displacement * displacement, axis=-1)
    distance = mx.sqrt(mx.where(r2 > 0.0, r2, 1.0))
    zero_shift = mx.sum(shifts * shifts, axis=-1) == 0.0
    atom_index = mx.arange(positions.shape[0])
    self_image = (atom_index[:, None, None] == atom_index[None, :, None]) & zero_shift
    pair_mask = (r2 > 0.0) & (distance < cutoff) & ~self_image
    qij = charges[:, None, None] * charges[None, :, None]
    pair_energy = float(coulomb_constant) * qij * (1.0 - mx.erf(alpha * distance)) / distance
    pair_energy = mx.where(pair_mask, pair_energy, 0.0)
    return 0.5 * mx.sum(pair_energy)


def _ewald_real_energy_forces(
    positions: mx.array,
    charges: mx.array,
    shifts: mx.array,
    *,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
) -> tuple[mx.array, mx.array]:
    displacement = positions[:, None, None, :] - positions[None, :, None, :] + shifts
    r2 = mx.sum(displacement * displacement, axis=-1)
    distance = mx.sqrt(mx.where(r2 > 0.0, r2, 1.0))
    zero_shift = mx.sum(shifts * shifts, axis=-1) == 0.0
    atom_index = mx.arange(positions.shape[0])
    self_image = (atom_index[:, None, None] == atom_index[None, :, None]) & zero_shift
    pair_mask = (r2 > 0.0) & (distance < cutoff) & ~self_image
    qij = charges[:, None, None] * charges[None, :, None]
    erfc = 1.0 - mx.erf(alpha * distance)
    pair_energy = float(coulomb_constant) * qij * erfc / distance
    pair_energy = mx.where(pair_mask, pair_energy, 0.0)

    safe_r2 = mx.where(pair_mask, r2, 1.0)
    safe_distance = mx.sqrt(safe_r2)
    scalar = float(coulomb_constant) * qij * (
        erfc / (safe_r2 * safe_distance)
        + (2.0 * alpha / float(np.sqrt(np.pi)))
        * mx.exp(-(alpha * alpha) * safe_r2)
        / safe_r2
    )
    scalar = mx.where(pair_mask, scalar, 0.0)
    forces = mx.sum(scalar[:, :, :, None] * displacement, axis=(1, 2))
    return 0.5 * mx.sum(pair_energy), forces


def _ewald_reciprocal_energy(
    positions: mx.array,
    charges: mx.array,
    k_vectors: mx.array,
    *,
    cell_lengths: np.ndarray,
    alpha: float,
    coulomb_constant: float,
) -> mx.array:
    if k_vectors.shape[0] == 0:
        return _zero_energy(positions)
    k_dot_r = mx.sum(positions[:, None, :] * k_vectors[None, :, :], axis=-1)
    structure_cos = mx.sum(charges[:, None] * mx.cos(k_dot_r), axis=0)
    structure_sin = mx.sum(charges[:, None] * mx.sin(k_dot_r), axis=0)
    structure2 = structure_cos * structure_cos + structure_sin * structure_sin
    k2 = mx.sum(k_vectors * k_vectors, axis=-1)
    volume = float(np.prod(cell_lengths))
    coefficient = (
        float(coulomb_constant)
        * 2.0
        * float(np.pi)
        / volume
        * mx.exp(-k2 / (4.0 * alpha * alpha))
        / k2
    )
    return mx.sum(coefficient * structure2)


def _ewald_reciprocal_energy_forces(
    positions: mx.array,
    charges: mx.array,
    k_vectors: mx.array,
    *,
    cell_lengths: np.ndarray,
    alpha: float,
    coulomb_constant: float,
) -> tuple[mx.array, mx.array]:
    if k_vectors.shape[0] == 0:
        return _zero_energy(positions), mx.zeros_like(positions)
    k_dot_r = mx.sum(positions[:, None, :] * k_vectors[None, :, :], axis=-1)
    cos_phase = mx.cos(k_dot_r)
    sin_phase = mx.sin(k_dot_r)
    structure_cos = mx.sum(charges[:, None] * cos_phase, axis=0)
    structure_sin = mx.sum(charges[:, None] * sin_phase, axis=0)
    structure2 = structure_cos * structure_cos + structure_sin * structure_sin
    k2 = mx.sum(k_vectors * k_vectors, axis=-1)
    volume = float(np.prod(cell_lengths))
    coefficient = (
        float(coulomb_constant)
        * 2.0
        * float(np.pi)
        / volume
        * mx.exp(-k2 / (4.0 * alpha * alpha))
        / k2
    )
    energy = mx.sum(coefficient * structure2)
    force_scale = (
        2.0
        * coefficient[None, :]
        * charges[:, None]
        * (structure_cos[None, :] * sin_phase - structure_sin[None, :] * cos_phase)
    )
    forces = mx.sum(force_scale[:, :, None] * k_vectors[None, :, :], axis=1)
    return energy, forces


def _zero_energy(positions: mx.array) -> mx.array:
    return mx.sum(positions[:, 0] * 0.0)
