"""Strict loaders for prepared MLX molecular mechanics artifacts."""

from __future__ import annotations

import hashlib
import importlib
import json
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._array_io import _read_npy_header
from mlx_atomistic._artifact_identity import canonical_json_bytes
from mlx_atomistic.compatibility import normalize_compatibility_report
from mlx_atomistic.constraints import (
    CompositeConstraints,
    DistanceConstraints,
    SettleWaterConstraints,
    _ShakeClusterConstraints,
)
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.forcefields import (
    CHARMMCMAPPotential,
    CHARMMForceSwitchNonbondedPotential,
    CHARMMUreyBradleyPotential,
    CustomForcePotential,
    GBSAForcePotential,
    HarmonicAnglePotential,
    HarmonicBondPotential,
    NonbondedPotential,
    PeriodicDihedralPotential,
    PMEConfig,
    RBDihedralPotential,
    SoftCoreNonbondedPotential,
)
from mlx_atomistic.mm import (
    MMSystem,
    molecule_identity_sha256,
    normalize_molecule_ids,
)
from mlx_atomistic.nonbonded import normalize_nonbonded_electrostatics
from mlx_atomistic.pme import (
    PME_SUPPORTED_ASSIGNMENT_ORDERS,
    normalize_pme_background_policy,
)
from mlx_atomistic.replica_exchange import _validate_replica_exchange_metadata_payload
from mlx_atomistic.runtime import ReadinessReport
from mlx_atomistic.topology import DEFAULT_EAGER_NONBONDED_PAIR_LIMIT, Topology
from mlx_atomistic.virtual_sites import (
    ThreeParticleAverage,
    VirtualSiteManager,
    tip4p_ew_virtual_site,
)

if TYPE_CHECKING:
    from zipfile import ZipFile

    from mlx_atomistic.units import MDUnitSystem

PREPARED_JSON_NAME = "prepared_system.json"
PREPARED_NPZ_NAME = "prepared_system.npz"
DEFAULT_COULOMB_CONSTANT_KJ_MOL_ANGSTROM = 1389.3545764438198

SUPPORTED_FORCE_TERMS = frozenset(
    {
        "harmonic_bond",
        "harmonic_angle",
        "periodic_dihedral",
        "periodic_torsion",
        "periodic_improper",
        "charmm_harmonic_improper",
        "rb_dihedral",
        "nonbonded_lj_coulomb",
        "pair_restricted_lj_coulomb",
        "nonbonded_exception",
        "soft_core_lj",
        "lambda_scaled_nonbonded",
        "ewald_reference_electrostatics",
        "distance_constraint",
        "positional_restraint",
        "pme",
        "charmm_cmap",
        "urey_bradley",
        "nbfix_pair_overrides",
        "charmm_force_switch_nonbonded",
        "custom_force",
        "gbsa",
        "virtual_site",
        "lipid",
        "water",
        "ion",
        "receptor",
        "ligand",
        "replica_exchange",
    }
)
FAIL_CLOSED_TERMS = frozenset(
    {
        "ljpme",
        "barostat",
        "npt",
        "npt_barostat",
        "virtual_sites",
        "advanced_water",
        "advanced_water_model",
        "tip5p",
        "opc",
        "hmr_or_virtual_site_policy_required",
        "hydrogen_mass_repartitioning",
        "virtual_sites_or_hydrogen_mass_repartitioning_not_checked",
        "charmm_virtual_sites",
        "charmm_unsupported_water_model",
        "gromacs_virtual_sites",
        "gromacs_directive_virtual_sites2",
        "drude",
        "polarizable",
        "reactive",
        "bond_breaking",
        "qm_mm",
    }
)
TERM_ALIASES = {
    "bonds": "harmonic_bond",
    "angles": "harmonic_angle",
    "dihedrals": "periodic_dihedral",
    "rb_dihedrals": "rb_dihedral",
    "rb_torsion": "rb_dihedral",
    "rb_torsions": "rb_dihedral",
    "ryckaert_bellemans": "rb_dihedral",
    "ryckaert_bellemans_dihedral": "rb_dihedral",
    "ryckaert_bellemans_torsion": "rb_dihedral",
    "impropers": "periodic_improper",
    "ewald": "ewald_reference_electrostatics",
    "ewald_reference": "ewald_reference_electrostatics",
    "pme_ewald": "pme",
    "pme_ewald_periodic_electrostatics": "pme",
    "pme_mesh_periodic_electrostatics": "pme",
    "particle_mesh_ewald": "pme",
    "cmap": "charmm_cmap",
    "charmm_cmap_terms": "charmm_cmap",
    "urey": "urey_bradley",
    "urey_bradley_terms": "urey_bradley",
    "charmm_urey_bradley": "urey_bradley",
    "nbfix": "nbfix_pair_overrides",
    "nbfix_pair_override": "nbfix_pair_overrides",
    "nbfix_pair_overrides": "nbfix_pair_overrides",
    "pair_overrides": "nbfix_pair_overrides",
    "charmm_nbfix": "nbfix_pair_overrides",
    "force_switch": "charmm_force_switch_nonbonded",
    "force_switching": "charmm_force_switch_nonbonded",
    "charmm_force_switch": "charmm_force_switch_nonbonded",
    "lipids": "lipid",
    "lipid_mask": "lipid",
    "waters": "water",
    "water_mask": "water",
    "ions": "ion",
    "ion_mask": "ion",
    "receptor_mask": "receptor",
    "ligand_mask": "ligand",
    "constraints": "distance_constraint",
    "hmr": "hydrogen_mass_repartitioning",
    "hydrogen_mass_repartitioning": "hydrogen_mass_repartitioning",
    "exceptions": "nonbonded_exception",
    "nonbonded_exceptions": "nonbonded_exception",
    "soft_core": "soft_core_lj",
    "softcore_lj": "soft_core_lj",
    "lambda_nonbonded": "lambda_scaled_nonbonded",
    "lambda_scaled_lj_coulomb": "lambda_scaled_nonbonded",
    "tip4p": "virtual_site",
}

REQUIRED_ARRAYS = (
    "symbols",
    "atom_names",
    "atom_types",
    "positions",
    "velocities",
    "masses",
    "charges",
    "sigma",
    "epsilon",
    "bonds",
    "bond_k",
    "bond_length",
    "angles",
    "angle_k",
    "angle_theta",
    "dihedrals",
    "dihedral_k",
    "dihedral_periodicity",
    "dihedral_phase",
)

_CORE_BONDED_ARRAYS = {
    "bonds": (2, ("bond_k", "bond_length")),
    "angles": (3, ("angle_k", "angle_theta")),
    "dihedrals": (4, ("dihedral_k", "dihedral_periodicity", "dihedral_phase")),
}
RB_COEFFICIENT_ARRAYS = ("rb_c0", "rb_c1", "rb_c2", "rb_c3", "rb_c4", "rb_c5")
PME_CONFIG_ARRAYS = (
    "pme_mesh_shape",
    "pme_alpha",
    "pme_real_cutoff",
    "pme_assignment_order",
    "pme_charge_tolerance",
    "pme_deconvolve_assignment",
    "pme_background_policy",
)


class MLXCompatibilityError(ValueError):
    """Raised when a prepared artifact cannot be run faithfully by MLX."""


@dataclass(frozen=True)
class _ArtifactPositionalRestraintPotential:
    """Import-safe fallback for notebooks with an older loaded forcefields module."""

    reference_positions: object
    mask: object
    k: float
    name: str = "positional_restraint"

    def __post_init__(self) -> None:
        reference = as_mx_array(self.reference_positions)
        mask = np.asarray(self.mask, dtype=bool)
        if reference.ndim != 2 or reference.shape[1] != 3:
            msg = "reference_positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if mask.shape != (reference.shape[0],):
            msg = "mask must have shape (n_atoms,)"
            raise ValueError(msg)
        if self.k < 0.0:
            msg = "restraint k must be non-negative"
            raise ValueError(msg)
        object.__setattr__(self, "reference_positions", reference)
        object.__setattr__(self, "mask", as_mx_array(mask.astype(np.float32)))

    def _displacement(self, positions: mx.array, cell: Cell | None) -> mx.array:
        displacement = as_mx_array(positions) - self.reference_positions
        return displacement if cell is None else cell.minimum_image(displacement)

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        displacement = self._displacement(positions, cell)
        squared = mx.sum(displacement * displacement, axis=-1)
        return 0.5 * self.k * mx.sum(squared * self.mask)

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        del pairs
        energy = self.potential_energy(positions, cell)
        forces = -self.k * self.mask[:, None] * self._displacement(positions, cell)
        return energy, forces


@dataclass(frozen=True)
class _ArtifactPairRestrictedNonbondedPotential:
    """Import-safe fallback for explicit-pair nonbonded evaluation."""

    potential: NonbondedPotential
    pairs: object
    name: str = "pair_restricted_nonbonded"

    def __post_init__(self) -> None:
        pairs = np.asarray(self.pairs, dtype=np.int32)
        if pairs.size == 0:
            pairs = np.empty((0, 2), dtype=np.int32)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            msg = "pairs must have shape (n, 2)"
            raise ValueError(msg)
        object.__setattr__(self, "pairs", mx.array(pairs, dtype=mx.int32))

    def _all_pairs_forecast_bytes(
        self, n_atoms: int, *, cell: Cell | None, pairs_provided: bool
    ) -> int:
        del pairs_provided
        if n_atoms < 1:
            return 0
        from mlx_atomistic.forcefields import _listed_pair_workspace

        base = self.potential
        while hasattr(base, "potential") and not hasattr(base, "exception_pairs"):
            base = base.potential
        count = int(self.pairs.shape[0]) + int(base.exception_pairs.shape[0])
        overrides = int(base.nbfix_pairs.shape[0]) + int(base.nbfix_type_pairs.shape[0])
        estimate = sum(_listed_pair_workspace(count, cell, overrides))
        budget = base.memory_budget_bytes
        if budget is not None and estimate > budget:
            msg = (
                f"pair-restricted nonbonded evaluation of {count} listed pairs exceeds "
                f"memory budget: estimated_bytes={estimate}, memory_budget_bytes={budget}. "
                "Reduce the pair list or raise memory_budget_bytes."
            )
            raise MemoryError(msg)
        return estimate

    def component_energies(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> dict[str, mx.array]:
        del pairs
        return self.potential.component_energies(positions, cell=cell, pairs=self.pairs)

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        del pairs
        return self.potential.energy_forces(positions, cell=cell, pairs=self.pairs)

    def energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        del pairs
        return self.potential.energy_forces_with_components(
            positions,
            cell=cell,
            pairs=self.pairs,
        )


@dataclass(frozen=True)
class PreparedMLXArtifact:
    """Loaded prepared-system arrays plus validated production metadata."""

    base_dir: Path
    metadata: dict[str, Any]
    arrays: dict[str, np.ndarray]
    unit_system: MDUnitSystem | None

    @property
    def atom_count(self) -> int:
        """Number of atoms in the prepared system."""

        return int(self.arrays["positions"].shape[0])

    @property
    def cell(self) -> Cell | None:
        """Periodic cell reconstructed from the artifact arrays, or ``None`` if aperiodic."""

        cell_matrix = np.asarray(self.arrays.get("cell_matrix", np.asarray([])))
        if cell_matrix.size != 0:
            if cell_matrix.shape != (3, 3):
                msg = "cell_matrix must have shape (3, 3)"
                raise ValueError(msg)
            return Cell.triclinic(cell_matrix.astype(np.float32).tolist())
        cell_lengths = np.asarray(self.arrays.get("cell_lengths", np.asarray([])))
        if cell_lengths.size == 0:
            return None
        if cell_lengths.shape != (3,):
            msg = "cell_lengths must have shape (3,)"
            raise ValueError(msg)
        return Cell.orthorhombic(cell_lengths.astype(np.float32).tolist())

    @property
    def hmr_state(self) -> dict[str, Any]:
        """Return serialized HMR state without treating it as a force term."""

        return hmr_state_from_metadata(self.metadata)

    @property
    def hmr_original_masses(self) -> np.ndarray:
        """Original pre-HMR per-atom masses, or an empty float64 vector."""

        stored = np.asarray(
            self.arrays.get("hmr_original_masses", np.asarray([], dtype=np.float64))
        )
        if stored.size != 0:
            return stored
        legacy = self.hmr_state.get("original_masses")
        if isinstance(legacy, list) and legacy:
            return np.asarray(legacy, dtype=np.float64)
        return np.asarray([], dtype=np.float64)

    @property
    def molecule_ids(self) -> np.ndarray:
        """Exact per-atom molecule identifiers, or an empty vector."""

        return normalize_molecule_ids(
            self.arrays.get("molecule_ids", np.asarray([], dtype=np.int32)),
            atom_count=self.atom_count,
        )

    @property
    def molecule_identity_sha256(self) -> str | None:
        """Stable molecule-membership hash, or ``None`` when absent."""

        if self.molecule_ids.size == 0:
            return None
        return molecule_identity_sha256(
            self.molecule_ids,
            atom_count=self.atom_count,
        )


def hmr_mass_array_sha256(masses: np.ndarray) -> str:
    """Return a canonical SHA-256 digest for a one-dimensional mass array.

    Args:
        masses: Per-atom mass array convertible to little-endian float64.

    Returns:
        Lowercase hexadecimal SHA-256 digest of the contiguous float64 bytes.
    """

    canonical = np.ascontiguousarray(np.asarray(masses, dtype="<f8"))
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def hmr_state_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Extract the read-only HMR state from artifact or checkpoint metadata."""

    report = dict(metadata.get("compatibility_report", {}))
    protocol_metadata = dict(metadata.get("protocol_metadata", {}))
    raw_state = (
        protocol_metadata.get("hydrogen_mass_repartitioning")
        or metadata.get("hydrogen_mass_repartitioning")
        or metadata.get("hmr")
    )
    status = str(report.get("hydrogen_mass_repartitioning") or "").lower()
    if isinstance(raw_state, dict):
        state = dict(raw_state)
        state.setdefault("status", status or "represented_by_masses")
        state.setdefault("provenance_available", True)
        policy = dict(state.get("policy", {}))
        policy.setdefault("virtual_sites_supported", False)
        state["policy"] = policy
        return state
    if status:
        return {
            "status": status,
            "provenance_available": False,
            "policy": {"virtual_sites_supported": False},
        }
    return {
        "status": "absent",
        "provenance_available": False,
        "policy": {"virtual_sites_supported": False},
    }


def _jsonable_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _normalize_term(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    return TERM_ALIASES.get(normalized, normalized)


def _metadata_with_normalized_report(
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    normalized = dict(metadata)
    normalized["compatibility_report"] = normalize_compatibility_report(
        dict(metadata.get("compatibility_report", {})),
        source=dict(metadata.get("source", {})),
        parameter_source=str(metadata.get("parameter_source", "")),
        arrays=arrays,
    )
    return normalized


def _metadata_terms(metadata: dict[str, Any]) -> set[str]:
    report = dict(metadata.get("compatibility_report", {}))
    required = {
        _normalize_term(term)
        for term in _jsonable_list(
            report.get("required_terms_normalized", report.get("required_terms"))
        )
    }
    supported = {
        _normalize_term(term)
        for term in _jsonable_list(
            report.get("supported_terms_normalized", report.get("supported_terms"))
        )
    }
    return required or supported


def _metadata_electrostatics_mode(metadata: dict[str, Any]) -> str:
    report = dict(metadata.get("compatibility_report", {}))
    requested_terms = _metadata_terms(metadata)
    raw_mode = (
        metadata.get("electrostatics")
        or metadata.get("electrostatics_model")
        or report.get("electrostatics")
        or report.get("electrostatics_model")
        or (
            "pme"
            if "pme" in requested_terms
            else (
                "ewald_reference"
                if "ewald_reference_electrostatics" in requested_terms
                else "cutoff"
            )
        )
    )
    try:
        mode = normalize_nonbonded_electrostatics(str(raw_mode))
    except ValueError as err:
        raise MLXCompatibilityError(str(err)) from err
    return mode


def _metadata_nonbonded_cutoff(metadata: dict[str, Any]) -> float:
    protocol = metadata.get("protocol_metadata", {})
    if not isinstance(protocol, dict) or not isinstance(protocol.get("nonbonded", {}), dict):
        msg = "protocol_metadata and protocol_metadata.nonbonded must be objects"
        raise MLXCompatibilityError(msg)
    nonbonded = protocol.get("nonbonded", {})
    value = metadata.get("nonbonded_cutoff", nonbonded.get("cutoff", 10.0))
    msg = "nonbonded_cutoff must be a finite positive number"
    if isinstance(value, (bool, np.bool_)):
        raise MLXCompatibilityError(msg)
    try:
        cutoff = float(value)
    except (TypeError, ValueError, OverflowError) as err:
        raise MLXCompatibilityError(msg) from err
    if not np.isfinite(cutoff) or cutoff <= 0.0:
        raise MLXCompatibilityError(msg)
    return cutoff


def _metadata_pme_config_payload(metadata: dict[str, Any]) -> dict[str, Any]:
    report = dict(metadata.get("compatibility_report", {}))
    payload = metadata.get("pme_config") or report.get("pme_config") or {}
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        msg = "pme_config metadata must be an object"
        raise MLXCompatibilityError(msg)
    return dict(payload)


def _metadata_replica_exchange_payload(metadata: dict[str, Any]) -> dict[str, Any]:
    payload = metadata.get("replica_exchange", {})
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        msg = "replica_exchange metadata must be an object"
        raise MLXCompatibilityError(msg)
    _validate_replica_exchange_metadata_payload(payload, error_cls=MLXCompatibilityError)
    return dict(payload)


def _metadata_lambda_value(
    metadata: dict[str, Any],
    name: str,
    *,
    term: str | None = None,
) -> float:
    protocol = dict(metadata.get("protocol_metadata", {}))
    term_metadata = dict(metadata.get(term, {})) if term is not None else {}
    protocol_term_metadata = dict(protocol.get(term, {})) if term is not None else {}
    lambda_metadata = dict(metadata.get("lambda_scaled_nonbonded", {}))
    soft_core_metadata = dict(metadata.get("soft_core_lj", {}))
    protocol_lambda_metadata = dict(protocol.get("lambda_scaled_nonbonded", {}))
    protocol_soft_core_metadata = dict(protocol.get("soft_core_lj", {}))
    value = (
        metadata.get(name)
        if name in metadata
        else term_metadata.get(
            name,
            protocol_term_metadata.get(
                name,
                lambda_metadata.get(
                    name,
                    protocol_lambda_metadata.get(
                        name,
                        soft_core_metadata.get(name, protocol_soft_core_metadata.get(name, 1.0)),
                    ),
                ),
            ),
        )
    )
    try:
        lambda_value = float(value)
    except (TypeError, ValueError) as err:
        msg = f"{name} metadata must be a finite value in [0, 1]"
        raise MLXCompatibilityError(msg) from err
    if not np.isfinite(lambda_value) or not 0.0 <= lambda_value <= 1.0:
        msg = f"{name} metadata must be a finite value in [0, 1]"
        raise MLXCompatibilityError(msg)
    return lambda_value


def _array_present(arrays: dict[str, np.ndarray] | None, name: str) -> bool:
    return arrays is not None and name in arrays and np.asarray(arrays[name]).size != 0


def _pme_arrays_present(arrays: dict[str, np.ndarray] | None) -> bool:
    return any(_array_present(arrays, name) for name in PME_CONFIG_ARRAYS)


def _pme_scalar_from_arrays(
    arrays: dict[str, np.ndarray],
    name: str,
    *,
    dtype: type = float,
) -> Any:
    values = np.asarray(arrays.get(name, np.asarray([])))
    if values.shape != (1,):
        msg = f"{name} must have shape (1,) for pme artifacts"
        raise MLXCompatibilityError(msg)
    return dtype(values[0])


def _validate_pme_config_values(
    *,
    mesh_shape: object,
    alpha: float,
    real_cutoff: float | None,
    assignment_order: object,
    charge_tolerance: float,
    background_policy: object,
) -> tuple[tuple[int, int, int], int, str]:
    try:
        mesh_values = np.asarray(mesh_shape, dtype=np.float64)
    except (TypeError, ValueError) as err:
        msg = "pme artifacts require pme_mesh_shape dimensions to be finite integers >= 4"
        raise MLXCompatibilityError(msg) from err
    if (
        mesh_values.shape != (3,)
        or not np.all(np.isfinite(mesh_values))
        or not np.all(mesh_values == np.floor(mesh_values))
        or np.any(mesh_values < 4)
    ):
        msg = "pme artifacts require pme_mesh_shape dimensions to be integers >= 4"
        raise MLXCompatibilityError(msg)
    if not np.isfinite(alpha) or alpha <= 0.0:
        msg = "pme artifacts require finite positive pme_alpha"
        raise MLXCompatibilityError(msg)
    if real_cutoff is not None and (not np.isfinite(real_cutoff) or real_cutoff <= 0.0):
        msg = "pme artifacts require finite positive pme_real_cutoff when provided"
        raise MLXCompatibilityError(msg)
    try:
        assignment_order_value = float(assignment_order)
    except (TypeError, ValueError) as err:
        msg = "pme artifacts require pme_assignment_order to be one of 2, 4, or 5"
        raise MLXCompatibilityError(msg) from err
    if (
        not np.isfinite(assignment_order_value)
        or assignment_order_value != np.floor(assignment_order_value)
        or int(assignment_order_value) not in PME_SUPPORTED_ASSIGNMENT_ORDERS
    ):
        msg = "pme artifacts require pme_assignment_order to be one of 2, 4, or 5"
        raise MLXCompatibilityError(msg)
    if not np.isfinite(charge_tolerance) or charge_tolerance < 0.0:
        msg = "pme artifacts require finite non-negative pme_charge_tolerance"
        raise MLXCompatibilityError(msg)
    try:
        normalized_policy = normalize_pme_background_policy(background_policy)
    except ValueError as err:
        raise MLXCompatibilityError(str(err)) from err
    return (
        tuple(int(item) for item in mesh_values.tolist()),
        int(assignment_order_value),
        normalized_policy,
    )


def _pme_config_from_artifact(
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray] | None = None,
    *,
    required: bool = False,
) -> PMEConfig | None:
    has_array_config = _pme_arrays_present(arrays)
    payload = _metadata_pme_config_payload(metadata)
    artifact_version = int(metadata.get("artifact_version", 1))
    payload_policy = payload.get("background_policy")
    if arrays is not None and has_array_config:
        mesh_shape = np.asarray(arrays.get("pme_mesh_shape", np.asarray([])))
        if mesh_shape.shape != (3,):
            msg = "pme artifacts must include pme_mesh_shape with shape (3,)"
            raise MLXCompatibilityError(msg)
        try:
            alpha = float(_pme_scalar_from_arrays(arrays, "pme_alpha"))
            real_cutoff = float(_pme_scalar_from_arrays(arrays, "pme_real_cutoff"))
            assignment_order = float(_pme_scalar_from_arrays(arrays, "pme_assignment_order"))
            charge_tolerance = float(_pme_scalar_from_arrays(arrays, "pme_charge_tolerance"))
            if _array_present(arrays, "pme_background_policy"):
                array_policy = _pme_scalar_from_arrays(
                    arrays,
                    "pme_background_policy",
                    dtype=str,
                )
            elif artifact_version >= 3:
                msg = "artifact version 3 PME arrays require pme_background_policy"
                raise MLXCompatibilityError(msg)
            else:
                array_policy = payload_policy or "reject_non_neutral"
            if payload_policy is not None and normalize_pme_background_policy(
                payload_policy
            ) != normalize_pme_background_policy(array_policy):
                msg = "pme background policy metadata and array values must match"
                raise MLXCompatibilityError(msg)
            mesh_shape_tuple, assignment_order, background_policy = (
                _validate_pme_config_values(
                mesh_shape=mesh_shape,
                alpha=alpha,
                real_cutoff=real_cutoff,
                assignment_order=assignment_order,
                charge_tolerance=charge_tolerance,
                background_policy=array_policy,
                )
            )
            return PMEConfig(
                mesh_shape=mesh_shape_tuple,
                alpha=alpha,
                real_cutoff=real_cutoff,
                assignment_order=assignment_order,
                charge_tolerance=charge_tolerance,
                deconvolve_assignment=bool(
                    _pme_scalar_from_arrays(
                        arrays,
                        "pme_deconvolve_assignment",
                        dtype=bool,
                    )
                ),
                background_policy=background_policy,
            )
        except ValueError as err:
            raise MLXCompatibilityError(str(err)) from err

    if payload:
        try:
            alpha = float(payload.get("alpha", 0.35))
            real_cutoff = (
                None
                if payload.get("real_cutoff") is None
                else float(payload.get("real_cutoff"))
            )
            assignment_order = float(payload.get("assignment_order", 2))
            charge_tolerance = float(payload.get("charge_tolerance", 1e-5))
            mesh_shape_tuple, assignment_order, background_policy = (
                _validate_pme_config_values(
                mesh_shape=payload.get("mesh_shape", (32, 32, 32)),
                alpha=alpha,
                real_cutoff=real_cutoff,
                assignment_order=assignment_order,
                charge_tolerance=charge_tolerance,
                background_policy=payload.get(
                    "background_policy",
                    "reject_non_neutral",
                ),
                )
            )
            return PMEConfig(
                mesh_shape=mesh_shape_tuple,
                alpha=alpha,
                real_cutoff=real_cutoff,
                assignment_order=assignment_order,
                charge_tolerance=charge_tolerance,
                deconvolve_assignment=bool(payload.get("deconvolve_assignment", True)),
                background_policy=background_policy,
            )
        except (TypeError, ValueError) as err:
            raise MLXCompatibilityError(f"invalid pme_config: {err}") from err

    if required:
        msg = "pme artifacts must include pme_config or pme_* arrays"
        raise MLXCompatibilityError(msg)
    return None


def _improper_dihedral_potential_cls():
    from mlx_atomistic import forcefields

    return getattr(forcefields, "ImproperDihedralPotential", PeriodicDihedralPotential)


def _positional_restraint_potential_cls():
    from mlx_atomistic import forcefields

    return getattr(
        forcefields,
        "PositionalRestraintPotential",
        _ArtifactPositionalRestraintPotential,
    )


def _pair_restricted_nonbonded_potential_cls():
    from mlx_atomistic import forcefields

    return getattr(
        forcefields,
        "PairRestrictedNonbondedPotential",
        _ArtifactPairRestrictedNonbondedPotential,
    )


def _md_unit_system_cls():
    units = importlib.import_module("mlx_atomistic.units")
    cls = getattr(units, "MDUnitSystem", None)
    if cls is None:
        msg = (
            "mlx_atomistic.units is loaded without MDUnitSystem; reload the module "
            "or restart the notebook kernel"
        )
        raise MLXCompatibilityError(msg)
    return cls


def _coulomb_constant_kj_mol_angstrom() -> float:
    units = importlib.import_module("mlx_atomistic.units")
    return float(
        getattr(
            units,
            "COULOMB_CONSTANT_KJ_MOL_ANGSTROM",
            DEFAULT_COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        )
    )


def validate_mlx_compatibility(
    metadata: dict[str, Any],
    *,
    require_production: bool = False,
    arrays: dict[str, np.ndarray] | None = None,
) -> MDUnitSystem | None:
    """Validate fail-closed compatibility metadata for MLX execution."""

    metadata = _metadata_with_normalized_report(metadata, arrays)
    report = dict(metadata.get("compatibility_report", {}))
    unsupported = {
        _normalize_term(term)
        for term in _jsonable_list(
            report.get("unsupported_terms_normalized", report.get("unsupported_terms"))
        )
    }
    unsupported |= {
        _normalize_term(term)
        for term in _jsonable_list(
            report.get("rejected_terms_normalized", report.get("rejected_terms"))
        )
    }
    requested_terms = _metadata_terms(metadata)
    _validate_declared_term_arrays(metadata, requested_terms=requested_terms, arrays=arrays)
    if arrays is not None:
        _validate_core_shapes(arrays)
        _validate_term_count_metadata(metadata, arrays)

    blockers = sorted((unsupported | requested_terms) & FAIL_CLOSED_TERMS)
    if unsupported:
        joined = ", ".join(sorted(unsupported))
        msg = f"prepared artifact declares unsupported force-field terms: {joined}"
        raise MLXCompatibilityError(msg)
    if blockers:
        joined = ", ".join(blockers)
        msg = f"prepared artifact requires unsupported production terms: {joined}"
        raise MLXCompatibilityError(msg)
    declared_blockers = sorted(str(item) for item in _jsonable_list(report.get("blockers")))
    if declared_blockers:
        joined = ", ".join(declared_blockers)
        msg = f"prepared artifact declares blockers: {joined}"
        raise MLXCompatibilityError(msg)

    unknown = sorted(term for term in requested_terms if term and term not in SUPPORTED_FORCE_TERMS)
    if unknown:
        joined = ", ".join(unknown)
        msg = f"prepared artifact requires terms not implemented in mlx_atomistic: {joined}"
        raise MLXCompatibilityError(msg)

    _metadata_replica_exchange_payload(metadata)
    _metadata_nonbonded_cutoff(metadata)

    electrostatics_mode = _metadata_electrostatics_mode(metadata)
    if electrostatics_mode == "pme" or "pme" in requested_terms:
        _pme_config_from_artifact(metadata, arrays, required=True)

    if require_production and not bool(report.get("production_force_field", False)):
        msg = "prepared artifact is not marked as a production force-field export"
        raise MLXCompatibilityError(msg)
    if (
        require_production
        and electrostatics_mode == "cutoff"
        and arrays is not None
        and (_array_present(arrays, "cell_matrix") or _array_present(arrays, "cell_lengths"))
    ):
        matrix = _cell_matrix_from_artifact_arrays(arrays, mode="periodic cutoff")
        try:
            _require_nearest_image_cutoff(_metadata_nonbonded_cutoff(metadata), Cell(matrix))
        except ValueError as err:
            raise MLXCompatibilityError(str(err)) from err

    if (
        require_production
        or bool(report.get("production_force_field", False))
        or bool(report.get("physical_units", False))
    ):
        unit_system_cls = _md_unit_system_cls()
        return unit_system_cls.from_metadata(dict(metadata.get("units", {})))
    return None


def _require_nearest_image_cutoff(cutoff: float, cell: Cell) -> None:
    """Refuse a production direct cutoff that needs more than the nearest images.

    The pair sum visits one image of each neighbor. It is complete only below half
    of the smallest perpendicular cell height. Production PME uses the same limit.
    """

    half_height = 0.5 * float(np.min(np.asarray(cell.perpendicular_heights, dtype=np.float64)))
    if cutoff >= half_height:
        msg = (
            f"production direct cutoff {cutoff:g} must be smaller than half the minimum "
            f"perpendicular cell height {half_height:g}. Declare a shorter nonbonded cutoff, "
            "configure PME or use a larger cell."
        )
        raise ValueError(msg)


def artifact_readiness_report(
    metadata: dict[str, Any],
    *,
    require_production: bool = False,
    arrays: dict[str, np.ndarray] | None = None,
) -> ReadinessReport:
    """Return the artifact compatibility gate as a shared readiness report."""

    readiness_metadata: dict[str, Any] = {"require_production": bool(require_production)}
    try:
        metadata = _metadata_with_normalized_report(metadata, arrays)
        report = metadata["compatibility_report"]
        readiness_metadata.update(
            production_force_field=bool(report.get("production_force_field", False)),
            physical_units=bool(report.get("physical_units", False)),
            required_terms=sorted(_metadata_terms(metadata)),
            electrostatics_model=None,
        )
        readiness_metadata["electrostatics_model"] = _metadata_electrostatics_mode(metadata)
        validate_mlx_compatibility(
            metadata,
            require_production=require_production,
            arrays=arrays,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        return ReadinessReport(
            name="artifact",
            status="blocked",
            blockers=(f"artifact:{exc}",),
            metadata=readiness_metadata,
        )
    status = "ready" if readiness_metadata["production_force_field"] else "proof-level"
    if require_production:
        status = "ready"
    return ReadinessReport(
        name="artifact",
        status=status,
        metadata=readiness_metadata,
    )


def _validate_declared_term_arrays(
    metadata: dict[str, Any],
    *,
    requested_terms: set[str],
    arrays: dict[str, np.ndarray] | None,
) -> None:
    if arrays is None:
        return
    report = dict(metadata.get("compatibility_report", {}))
    declared_terms = set(requested_terms)
    declared_terms |= {
        _normalize_term(term) for term in _jsonable_list(report.get("unsupported_terms"))
    }
    declared_terms |= {
        _normalize_term(term) for term in _jsonable_list(report.get("rejected_terms"))
    }
    array_terms = {
        "charmm_cmap_terms": "charmm_cmap",
        "rb_dihedrals": "rb_dihedral",
        "rb_c0": "rb_dihedral",
        "rb_c1": "rb_dihedral",
        "rb_c2": "rb_dihedral",
        "rb_c3": "rb_dihedral",
        "rb_c4": "rb_dihedral",
        "rb_c5": "rb_dihedral",
        "urey_bradley_terms": "urey_bradley",
        "nbfix_pairs": "nbfix_pair_overrides",
        "nbfix_type_pairs": "nbfix_pair_overrides",
        "nbfix_type_sigma": "nbfix_pair_overrides",
        "nbfix_type_epsilon": "nbfix_pair_overrides",
        "custom_force_indices": "custom_force",
        "gbsa_radius": "gbsa",
        "gbsa_scale": "gbsa",
        "virtual_site_parent_atoms": "virtual_site",
        "virtual_site_weights": "virtual_site",
        "virtual_site_types": "virtual_site",
    }
    hidden = sorted(
        {
            term_name
            for array_name, term_name in array_terms.items()
            if _array_present(arrays, array_name) and term_name not in declared_terms
        }
    )
    if hidden:
        joined = ", ".join(hidden)
        msg = f"prepared artifact contains undeclared force-field arrays: {joined}"
        raise MLXCompatibilityError(msg)


def _optional_string_pairs(arrays: dict[str, np.ndarray], name: str) -> np.ndarray:
    array = np.asarray(arrays.get(name, np.empty((0, 2), dtype=str)))
    if array.size == 0:
        return np.empty((0, 2), dtype=str)
    if array.ndim != 2 or array.shape[1] != 2:
        msg = f"{name} must have shape (n, 2)"
        raise ValueError(msg)
    return array.astype(str, copy=False)


def _required_string_pairs(
    arrays: dict[str, np.ndarray],
    name: str,
    term_name: str,
) -> np.ndarray:
    try:
        values = _optional_string_pairs(arrays, name)
    except ValueError as err:
        raise MLXCompatibilityError(str(err)) from err
    if values.shape[0] == 0:
        msg = f"{term_name} artifacts must include {name}"
        raise MLXCompatibilityError(msg)
    return values


# A worker may tighten the input ceiling without changing the public loader.
_prepared_array_limit: ContextVar[int | None] = ContextVar("prepared_array_limit", default=None)


def _archive_array_bytes(archive: ZipFile) -> int:
    """Count decoded payloads, including optional arrays, on the loader's own file."""
    total = 0
    names = set(archive.namelist())
    if len(names) != len(archive.infolist()):
        raise ValueError("duplicate prepared array name")
    for entry in archive.infolist():
        name = entry.filename
        # NumPy resolves keys both with and without the .npy suffix.
        if not name.endswith(".npy") or name.removesuffix(".npy") in names:
            raise ValueError(f"invalid or ambiguous prepared array name: {name}")
        with archive.open(entry) as member:
            header = _read_npy_header(member, member=name, file_size=entry.file_size)
        if not header.dtype.itemsize:
            raise ValueError(f"zero-width prepared array dtype: {name}")
        total += header.payload_bytes
    return total


def _load_arrays(npz_path: Path) -> dict[str, np.ndarray]:
    # NPZ stays lazy. Read-only mapping prevents an unexpected standalone NPY
    # from being eagerly copied into memory before the format check.
    data = np.load(npz_path, allow_pickle=False, mmap_mode="r")
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ValueError("prepared arrays must be an NPZ archive")
    with data:
        missing = [name for name in REQUIRED_ARRAYS if name not in data.files]
        if missing:
            msg = f"prepared artifact is missing arrays: {', '.join(missing)}"
            raise ValueError(msg)
        size = _archive_array_bytes(data.zip)
        limit = _prepared_array_limit.get()
        if limit is not None and size > limit:
            raise MemoryError(f"prepared arrays require {size} bytes, exceeding max_bytes={limit}")
        _admission.admit(size, additional_bytes=size)
        return {name: np.asarray(data[name]) for name in data.files}


def _optional_indices(arrays: dict[str, np.ndarray], name: str, width: int) -> np.ndarray:
    array = np.asarray(arrays.get(name, np.empty((0, width), dtype=np.int32)), dtype=np.int32)
    if array.size == 0:
        return np.empty((0, width), dtype=np.int32)
    if array.ndim != 2 or array.shape[1] != width:
        msg = f"{name} must have shape (n, {width})"
        raise ValueError(msg)
    return array


def _optional_vector(arrays: dict[str, np.ndarray], name: str, count: int) -> np.ndarray:
    array = np.asarray(arrays.get(name, np.empty((0,), dtype=np.float32)), dtype=np.float32)
    if count == 0 and array.size == 0:
        return np.empty((0,), dtype=np.float32)
    if array.shape != (count,):
        msg = f"{name} must have shape ({count},)"
        raise ValueError(msg)
    return array


def load_prepared_mlx_artifact(
    path: str | Path,
    *,
    require_production: bool = False,
) -> PreparedMLXArtifact:
    """Load and validate a prepared MLX artifact directory or JSON path."""

    input_path = Path(path)
    base_dir = input_path.parent if input_path.is_file() else input_path
    json_path = input_path if input_path.is_file() else base_dir / PREPARED_JSON_NAME
    npz_path = base_dir / PREPARED_NPZ_NAME
    if not json_path.exists():
        msg = f"missing prepared artifact metadata: {json_path}"
        raise FileNotFoundError(msg)
    if not npz_path.exists():
        msg = f"missing prepared artifact arrays: {npz_path}"
        raise FileNotFoundError(msg)

    arrays = _load_arrays(npz_path)
    metadata = _metadata_with_normalized_report(json.loads(json_path.read_text()), arrays)
    unit_system = validate_mlx_compatibility(
        metadata,
        require_production=require_production,
        arrays=arrays,
    )
    _validate_molecule_identity_metadata(metadata, arrays)
    _validate_electrostatics_arrays(metadata, arrays)
    _validate_requested_term_arrays(metadata, arrays)
    if require_production or bool(
        dict(metadata.get("compatibility_report", {})).get("production_force_field", False)
    ):
        _validate_production_arrays(metadata, arrays)
    return PreparedMLXArtifact(
        base_dir=base_dir,
        metadata=metadata,
        arrays=arrays,
        unit_system=unit_system,
    )


def _validate_core_bonded_arrays(
    arrays: dict[str, np.ndarray],
    n_atoms: int | None,
) -> None:
    # Check original values before any int32 conversion or virtual-site permutation.
    for name, (width, parameters) in _CORE_BONDED_ARRAYS.items():
        if name not in arrays:
            continue
        indices = np.asarray(arrays[name])
        if indices.ndim != 2 or indices.shape[1] != width:
            msg = f"{name} must have shape (n, {width})"
            raise MLXCompatibilityError(msg)
        if indices.dtype.kind not in "iu" and (
            indices.dtype.kind != "f"
            or not np.all(np.isfinite(indices))
            or not np.all(indices == np.floor(indices))
        ):
            msg = f"{name} must contain finite integer atom indices"
            raise MLXCompatibilityError(msg)
        if np.any(indices < 0) or (n_atoms is not None and np.any(indices >= n_atoms)):
            msg = f"{name} contain atom indices outside [0, atom_count)"
            raise MLXCompatibilityError(msg)
        if name in {"bonds", "dihedrals"} and np.any(indices[:, 0] == indices[:, -1]):
            msg = f"{name} cannot reference the same atom at both endpoints"
            raise MLXCompatibilityError(msg)
        for parameter in parameters:
            if parameter in arrays:
                _required_vector(arrays, parameter, indices.shape[0], _normalize_term(name))


def _validate_core_shapes(arrays: dict[str, np.ndarray]) -> None:
    # Compatibility reports may provide only a subset of the artifact arrays.
    if "positions" not in arrays:
        _validate_core_bonded_arrays(arrays, n_atoms=None)
        return
    positions = np.asarray(arrays["positions"])
    if positions.ndim != 2 or positions.shape[1] != 3:
        msg = "positions must have shape (n, 3)"
        raise MLXCompatibilityError(msg)
    n_atoms = positions.shape[0]
    if n_atoms == 0:
        msg = "prepared artifact must contain at least one atom"
        raise MLXCompatibilityError(msg)
    _validate_core_bonded_arrays(arrays, n_atoms)
    for name in ["symbols", "atom_names", "atom_types", "masses", "charges", "sigma", "epsilon"]:
        if name in arrays and np.asarray(arrays[name]).shape != (n_atoms,):
            msg = f"{name} must have shape ({n_atoms},)"
            raise MLXCompatibilityError(msg)
    if "velocities" in arrays and np.asarray(arrays["velocities"]).shape != (n_atoms, 3):
        msg = f"velocities must have shape ({n_atoms}, 3)"
        raise MLXCompatibilityError(msg)
    for name in [
        "ligand_mask",
        "receptor_mask",
        "water_mask",
        "ion_mask",
        "lipid_mask",
        "restraint_mask",
    ]:
        if (
            name in arrays
            and np.asarray(arrays[name]).size
            and np.asarray(arrays[name]).shape != (n_atoms,)
        ):
            msg = f"{name} must have shape ({n_atoms},)"
            raise MLXCompatibilityError(msg)


def _validate_molecule_identity_metadata(
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> None:
    selections = dict(metadata.get("selections", {}))
    molecules = dict(dict(metadata.get("protocol_metadata", {})).get("molecules", {}))
    declared_counts = {
        int(value)
        for value in (
            selections.get("molecule_count"),
            molecules.get("count"),
        )
        if value is not None
    }
    declared_hashes = {
        str(value)
        for value in (
            selections.get("molecule_identity_sha256"),
            molecules.get("identity_sha256"),
        )
        if value is not None
    }
    if len(declared_counts) > 1 or len(declared_hashes) > 1:
        msg = "prepared artifact molecule identity metadata is internally inconsistent"
        raise ValueError(msg)
    atom_count = int(np.asarray(arrays["positions"]).shape[0])
    molecule_ids = normalize_molecule_ids(
        arrays.get("molecule_ids", np.asarray([], dtype=np.int32)),
        atom_count=atom_count,
        required=bool(declared_counts or declared_hashes),
    )
    if not declared_counts and not declared_hashes:
        return
    actual_count = int(np.max(molecule_ids)) + 1
    actual_hash = molecule_identity_sha256(
        molecule_ids,
        atom_count=atom_count,
    )
    if declared_counts and actual_count not in declared_counts:
        msg = "prepared artifact molecule_count metadata does not match molecule_ids"
        raise ValueError(msg)
    if declared_hashes and actual_hash not in declared_hashes:
        msg = (
            "prepared artifact molecule_identity_sha256 metadata does not match "
            "molecule_ids"
        )
        raise ValueError(msg)


def _validate_production_arrays(metadata: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    report = dict(metadata.get("compatibility_report", {}))
    symbols = np.char.upper(np.asarray(arrays["symbols"], dtype=str))
    hydrogen_count = int(np.count_nonzero(symbols == "H"))
    if hydrogen_count <= 0:
        msg = "production artifact must contain explicit hydrogen atoms"
        raise MLXCompatibilityError(msg)
    if not bool(report.get("hydrogens_present", False)):
        msg = "production artifact metadata must declare hydrogens_present=true"
        raise MLXCompatibilityError(msg)
    metadata_hydrogen_count = int(report.get("hydrogen_count", hydrogen_count))
    if metadata_hydrogen_count != hydrogen_count:
        msg = (
            "production artifact hydrogen_count metadata does not match arrays: "
            f"metadata={metadata_hydrogen_count}, arrays={hydrogen_count}"
        )
        raise MLXCompatibilityError(msg)
    parameter_source = str(metadata.get("parameter_source", "")).lower()
    if not parameter_source or "generic" in parameter_source or "demo" in parameter_source:
        msg = "production artifact must declare a non-demo parameter_source"
        raise MLXCompatibilityError(msg)
    for name in ["positions", "velocities", "masses", "charges", "sigma", "epsilon"]:
        values = np.asarray(arrays[name])
        if not np.all(np.isfinite(values)):
            msg = f"production artifact array {name} contains non-finite values"
            raise MLXCompatibilityError(msg)
    masses = np.asarray(arrays["masses"], dtype=np.float32)
    if "virtual_site" in _metadata_terms(metadata):
        if np.any(masses < 0.0) or not np.any(masses > 0.0):
            msg = "production artifact masses must be non-negative with positive real atoms"
            raise MLXCompatibilityError(msg)
    elif np.any(masses <= 0.0):
        msg = "production artifact masses must be positive"
        raise MLXCompatibilityError(msg)
    _validate_hmr_and_virtual_site_policy(metadata, arrays, symbols)


def _validate_hmr_and_virtual_site_policy(
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
    symbols: np.ndarray,
) -> None:
    report = dict(metadata.get("compatibility_report", {}))
    water_model = str(
        metadata.get("water_model")
        or report.get("water_model")
        or report.get("solvent_model")
        or ""
    ).lower()
    if bool(report.get("virtual_sites_present", False)) and "virtual_site" not in _metadata_terms(
        metadata
    ):
        msg = "virtual_site artifacts are not supported by mlx_atomistic"
        raise MLXCompatibilityError(msg)
    if any(model in water_model for model in ("tip5p", "opc", "advanced_water")):
        msg = f"virtual_site water model is not supported: {water_model}"
        raise MLXCompatibilityError(msg)
    if "tip4p" in water_model and "virtual_site" not in _metadata_terms(metadata):
        msg = f"virtual_site water model requires virtual_site metadata: {water_model}"
        raise MLXCompatibilityError(msg)

    masses = np.asarray(arrays["masses"], dtype=np.float32)
    hydrogen_masses = masses[symbols == "H"]
    if hydrogen_masses.size == 0:
        return
    hmr_status = str(report.get("hydrogen_mass_repartitioning", "")).lower()
    hmr_represented = hmr_status in {
        "represented_by_masses",
        "static_masses",
        "present_represented_by_masses",
        "transformed_by_mlx_atomistic",
    }
    hidden_hmr = bool(np.any(hydrogen_masses > 1.25))
    if hidden_hmr and not hmr_represented:
        msg = (
            "hydrogen_mass_repartitioning detected from hydrogen masses but not "
            "declared as represented_by_masses"
        )
        raise MLXCompatibilityError(msg)
    if hmr_represented and "distance_constraint" not in _metadata_terms(metadata):
        msg = "hydrogen_mass_repartitioning production artifacts require distance_constraint"
        raise MLXCompatibilityError(msg)
    hmr_state = hmr_state_from_metadata(metadata)
    if bool(dict(hmr_state.get("policy", {})).get("virtual_sites_supported", False)):
        msg = "hydrogen_mass_repartitioning metadata must not claim virtual-site support"
        raise MLXCompatibilityError(msg)
    if bool(hmr_state.get("provenance_available", False)):
        _validate_hmr_provenance(metadata, arrays, symbols, hmr_state)


def _validate_hmr_provenance(
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
    symbols: np.ndarray,
    hmr_state: dict[str, Any],
) -> None:
    masses = np.asarray(arrays["masses"], dtype=np.float64)
    has_inline_transformed = "transformed_masses" in hmr_state
    has_inline_original = "original_masses" in hmr_state
    has_transformed_hash = "transformed_masses_sha256" in hmr_state
    has_original_hash = "original_masses_sha256" in hmr_state

    if has_inline_transformed:
        transformed = np.asarray(hmr_state["transformed_masses"], dtype=np.float64)
        if transformed.shape != masses.shape:
            msg = "hydrogen_mass_repartitioning provenance masses must match artifact masses"
            raise MLXCompatibilityError(msg)
        if not np.allclose(transformed, masses, rtol=1e-6, atol=1e-6):
            msg = "hydrogen_mass_repartitioning transformed masses do not match artifact masses"
            raise MLXCompatibilityError(msg)
    if has_transformed_hash:
        expected_transformed = str(hmr_state["transformed_masses_sha256"])
        if hmr_mass_array_sha256(masses) != expected_transformed:
            msg = "hydrogen_mass_repartitioning transformed masses do not match artifact masses"
            raise MLXCompatibilityError(msg)
    if not has_inline_transformed and not has_transformed_hash:
        msg = "hydrogen_mass_repartitioning provenance masses must match artifact masses"
        raise MLXCompatibilityError(msg)

    stored_original = np.asarray(
        arrays.get("hmr_original_masses", np.asarray([], dtype=np.float64)),
        dtype=np.float64,
    )
    if has_inline_original:
        original = np.asarray(hmr_state["original_masses"], dtype=np.float64)
    elif stored_original.size != 0:
        original = stored_original
    else:
        msg = "hydrogen_mass_repartitioning provenance masses must match artifact masses"
        raise MLXCompatibilityError(msg)

    if original.shape != masses.shape or not np.all(np.isfinite(original)):
        msg = "hydrogen_mass_repartitioning provenance masses must match artifact masses"
        raise MLXCompatibilityError(msg)
    if has_original_hash:
        expected_original = str(hmr_state["original_masses_sha256"])
        if hmr_mass_array_sha256(original) != expected_original:
            msg = "hydrogen_mass_repartitioning original masses do not match provenance hash"
            raise MLXCompatibilityError(msg)

    total_original = float(np.sum(original, dtype=np.float64))
    total_transformed = float(np.sum(masses, dtype=np.float64))
    if not np.isclose(total_original, total_transformed, rtol=0.0, atol=1e-6):
        msg = "hydrogen_mass_repartitioning provenance does not preserve total mass"
        raise MLXCompatibilityError(msg)
    if "total_mass_before" in hmr_state and not np.isclose(
        float(hmr_state["total_mass_before"]),
        total_original,
        rtol=0.0,
        atol=1e-6,
    ):
        msg = "hydrogen_mass_repartitioning total_mass_before does not match original masses"
        raise MLXCompatibilityError(msg)
    if "total_mass_after" in hmr_state and not np.isclose(
        float(hmr_state["total_mass_after"]),
        total_transformed,
        rtol=0.0,
        atol=1e-6,
    ):
        msg = "hydrogen_mass_repartitioning total_mass_after does not match artifact masses"
        raise MLXCompatibilityError(msg)

    if "selected_hydrogens" in hmr_state:
        selected = hmr_state["selected_hydrogens"]
        if not isinstance(selected, list) or not selected:
            msg = "hydrogen_mass_repartitioning provenance must list selected_hydrogens"
            raise MLXCompatibilityError(msg)
        for record in selected:
            if not isinstance(record, dict):
                msg = "hydrogen_mass_repartitioning selected_hydrogens entries must be objects"
                raise MLXCompatibilityError(msg)
            hydrogen_index = int(record.get("hydrogen_index", -1))
            if (
                hydrogen_index < 0
                or hydrogen_index >= masses.shape[0]
                or symbols[hydrogen_index] != "H"
            ):
                msg = "hydrogen_mass_repartitioning selected_hydrogens must reference hydrogens"
                raise MLXCompatibilityError(msg)
    else:
        selected_count = hmr_state.get("selected_hydrogen_count")
        if (
            isinstance(selected_count, bool)
            or not isinstance(selected_count, int)
            or selected_count <= 0
        ):
            msg = (
                "hydrogen_mass_repartitioning provenance must declare a positive "
                "selected_hydrogen_count"
            )
            raise MLXCompatibilityError(msg)
        increased_hydrogens = int(np.count_nonzero((symbols == "H") & (masses > original)))
        if increased_hydrogens != selected_count:
            msg = (
                "hydrogen_mass_repartitioning selected_hydrogen_count does not match "
                "repartitioned hydrogens"
            )
            raise MLXCompatibilityError(msg)
        heavy_count = hmr_state.get("heavy_atom_count")
        if "heavy_atom_count" in hmr_state:
            if (
                isinstance(heavy_count, bool)
                or not isinstance(heavy_count, int)
                or heavy_count <= 0
            ):
                msg = (
                    "hydrogen_mass_repartitioning provenance must declare a positive "
                    "heavy_atom_count"
                )
                raise MLXCompatibilityError(msg)
            decreased_heavy = int(np.count_nonzero((symbols != "H") & (masses < original)))
            if decreased_heavy != heavy_count:
                msg = (
                    "hydrogen_mass_repartitioning heavy_atom_count does not match "
                    "repartitioned heavy atoms"
                )
                raise MLXCompatibilityError(msg)
        policy = dict(hmr_state.get("policy", {}))
        explicit_indices = policy.get("hydrogen_indices")
        if explicit_indices is not None:
            if not isinstance(explicit_indices, list) or len(explicit_indices) != selected_count:
                msg = (
                    "hydrogen_mass_repartitioning policy hydrogen_indices must match "
                    "selected_hydrogen_count"
                )
                raise MLXCompatibilityError(msg)
            for raw_index in explicit_indices:
                hydrogen_index = int(raw_index)
                if (
                    hydrogen_index < 0
                    or hydrogen_index >= masses.shape[0]
                    or symbols[hydrogen_index] != "H"
                ):
                    msg = "hydrogen_mass_repartitioning hydrogen_indices must reference hydrogens"
                    raise MLXCompatibilityError(msg)


def _validate_electrostatics_arrays(
    metadata: dict[str, Any], arrays: dict[str, np.ndarray]
) -> None:
    mode = _metadata_electrostatics_mode(metadata)
    if mode not in {"ewald_reference", "pme"}:
        return
    cell_matrix = _cell_matrix_from_artifact_arrays(arrays, mode=mode)
    if mode == "ewald_reference":
        off_diagonal = cell_matrix - np.diag(np.diag(cell_matrix))
        if not np.allclose(off_diagonal, 0.0, atol=1e-7):
            msg = (
                "ewald_reference artifacts require an orthorhombic cell and "
                "do not support a triclinic cell_matrix"
            )
            raise MLXCompatibilityError(msg)
    charges = np.asarray(arrays["charges"], dtype=np.float32)
    if not np.all(np.isfinite(charges)):
        msg = f"{mode} artifacts must include finite charges"
        raise MLXCompatibilityError(msg)
    pme_config = None
    charge_tolerance = 1e-5
    if mode == "pme":
        pme_config = _pme_config_from_artifact(metadata, arrays, required=True)
        charge_tolerance = float(pme_config.charge_tolerance)
    net_charge = float(np.sum(charges, dtype=np.float64))
    if abs(net_charge) > charge_tolerance:
        if mode != "pme" or pme_config is None:
            msg = f"{mode} artifacts must be neutral, got net_charge={net_charge:g}"
            raise MLXCompatibilityError(msg)
        if pme_config.background_policy != "uniform_neutralizing_plasma":
            msg = (
                "pme artifacts with non-zero net charge require "
                "background_policy='uniform_neutralizing_plasma', "
                f"got net_charge={net_charge:g}"
            )
            raise MLXCompatibilityError(msg)


def _cell_matrix_from_artifact_arrays(
    arrays: dict[str, np.ndarray],
    *,
    mode: str,
) -> np.ndarray:
    cell_matrix = np.asarray(arrays.get("cell_matrix", np.asarray([])), dtype=np.float32)
    if cell_matrix.size != 0:
        if cell_matrix.shape != (3, 3) or not np.all(np.isfinite(cell_matrix)):
            msg = f"{mode} artifacts must include finite cell_matrix with shape (3, 3)"
            raise MLXCompatibilityError(msg)
        determinant = float(np.linalg.det(cell_matrix.astype(np.float64)))
        if not np.isfinite(determinant) or determinant <= 0.0:
            msg = "cell matrix must have a positive non-singular determinant"
            raise MLXCompatibilityError(msg)
        return cell_matrix
    cell_lengths = np.asarray(arrays.get("cell_lengths", np.asarray([])), dtype=np.float32)
    if cell_lengths.shape != (3,) or not np.all(np.isfinite(cell_lengths)):
        msg = f"{mode} artifacts must include finite cell_lengths with shape (3,)"
        raise MLXCompatibilityError(msg)
    if np.any(cell_lengths <= 0.0):
        msg = f"{mode} artifacts must include positive cell_lengths"
        raise MLXCompatibilityError(msg)
    return np.diag(cell_lengths)


def _required_indices(
    arrays: dict[str, np.ndarray],
    name: str,
    width: int,
    term_name: str,
) -> np.ndarray:
    try:
        values = _optional_indices(arrays, name, width)
    except ValueError as err:
        raise MLXCompatibilityError(str(err)) from err
    if values.shape[0] == 0:
        msg = f"{term_name} artifacts must include {name}"
        raise MLXCompatibilityError(msg)
    return values


def _required_vector(
    arrays: dict[str, np.ndarray],
    name: str,
    count: int,
    term_name: str,
) -> np.ndarray:
    try:
        values = _optional_vector(arrays, name, count)
    except ValueError as err:
        raise MLXCompatibilityError(str(err)) from err
    if values.shape != (count,):
        msg = f"{term_name} artifacts must include {name} with shape ({count},)"
        raise MLXCompatibilityError(msg)
    if not np.all(np.isfinite(values)):
        msg = f"{term_name} artifacts must include finite {name}"
        raise MLXCompatibilityError(msg)
    return values


def _rb_arrays_present(arrays: dict[str, np.ndarray]) -> bool:
    return _array_present(arrays, "rb_dihedrals") or any(
        _array_present(arrays, name) for name in RB_COEFFICIENT_ARRAYS
    )


def _validate_rb_arrays(arrays: dict[str, np.ndarray], n_atoms: int) -> np.ndarray:
    rb_dihedrals = _required_indices(arrays, "rb_dihedrals", 4, "rb_dihedral")
    if np.any(rb_dihedrals < 0) or np.any(rb_dihedrals >= n_atoms):
        msg = "rb_dihedrals contain atom indices outside [0, atom_count)"
        raise MLXCompatibilityError(msg)
    for name in RB_COEFFICIENT_ARRAYS:
        _required_vector(arrays, name, rb_dihedrals.shape[0], "rb_dihedral")
    return rb_dihedrals


def _required_mask(arrays: dict[str, np.ndarray], name: str, n_atoms: int, term_name: str) -> None:
    values = np.asarray(arrays.get(name, np.asarray([])), dtype=bool)
    if values.shape != (n_atoms,):
        msg = f"{term_name} artifacts must include {name} with shape ({n_atoms},)"
        raise MLXCompatibilityError(msg)
    if not np.any(values):
        msg = f"{term_name} artifacts must include at least one true value in {name}"
        raise MLXCompatibilityError(msg)


def _validate_term_atom_indices(
    arrays: dict[str, np.ndarray],
    name: str,
    width: int,
    term_name: str,
    n_atoms: int | None,
) -> np.ndarray:
    if name not in arrays:
        msg = f"{term_name} artifacts must include {name}"
        raise MLXCompatibilityError(msg)
    raw = np.asarray(arrays[name])
    if raw.size == 0:
        msg = f"{term_name} artifacts must include {name}"
        raise MLXCompatibilityError(msg)
    if raw.ndim != 2 or raw.shape[1] != width:
        msg = f"{name} must have shape (n, {width})"
        raise MLXCompatibilityError(msg)
    if raw.dtype.kind not in "iu" and (
        raw.dtype.kind != "f"
        or not np.all(np.isfinite(raw))
        or not np.all(raw == np.floor(raw))
    ):
        msg = f"{name} must contain finite integer atom indices"
        raise MLXCompatibilityError(msg)
    if np.any(raw < 0) or (n_atoms is not None and np.any(raw >= n_atoms)):
        msg = f"{name} contain atom indices outside [0, atom_count)"
        raise MLXCompatibilityError(msg)
    max_i32 = int(np.iinfo(np.int32).max)
    if np.any(raw > max_i32):
        msg = f"{name} contain atom indices outside supported int32 range"
        raise MLXCompatibilityError(msg)
    return np.asarray(raw, dtype=np.int32)


def _validate_cmap_arrays(
    arrays: dict[str, np.ndarray],
    n_atoms: int | None = None,
) -> None:
    if n_atoms is None and "positions" in arrays:
        n_atoms = int(np.asarray(arrays["positions"]).shape[0])
    terms = _validate_term_atom_indices(
        arrays,
        "charmm_cmap_terms",
        8,
        "charmm_cmap",
        n_atoms,
    )
    grids = np.asarray(arrays.get("charmm_cmap_grids", np.asarray([])), dtype=np.float32)
    if grids.ndim != 3 or grids.shape[1] != grids.shape[2]:
        msg = "charmm_cmap artifacts must include charmm_cmap_grids with shape (n_maps, grid, grid)"
        raise MLXCompatibilityError(msg)
    if grids.shape[1] < 4:
        msg = "charmm_cmap artifacts must use at least a 4x4 periodic grid"
        raise MLXCompatibilityError(msg)
    if not np.all(np.isfinite(grids)):
        msg = "charmm_cmap artifacts must include finite charmm_cmap_grids"
        raise MLXCompatibilityError(msg)
    indices = np.asarray(arrays.get("charmm_cmap_grid_indices", np.asarray([])), dtype=np.int32)
    if indices.shape != (terms.shape[0],):
        msg = f"charmm_cmap_grid_indices must have shape ({terms.shape[0]},)"
        raise MLXCompatibilityError(msg)
    if np.any(indices < 0) or np.any(indices >= grids.shape[0]):
        msg = "charmm_cmap_grid_indices contain indices outside charmm_cmap_grids"
        raise MLXCompatibilityError(msg)


def _validate_requested_term_arrays(
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> None:
    requested_terms = _metadata_terms(metadata)
    n_atoms = int(np.asarray(arrays["positions"]).shape[0])
    if "rb_dihedral" in requested_terms:
        _validate_rb_arrays(arrays, n_atoms)
    if "charmm_cmap" in requested_terms:
        _validate_cmap_arrays(arrays, n_atoms)
    if "urey_bradley" in requested_terms:
        terms = _validate_term_atom_indices(
            arrays,
            "urey_bradley_terms",
            3,
            "urey_bradley",
            n_atoms,
        )
        _required_vector(arrays, "urey_bradley_k", terms.shape[0], "urey_bradley")
        _required_vector(arrays, "urey_bradley_distance", terms.shape[0], "urey_bradley")
    if "nbfix_pair_overrides" in requested_terms:
        has_legacy_pairs = _array_present(arrays, "nbfix_pairs")
        has_type_pairs = any(
            _array_present(arrays, name)
            for name in ("nbfix_type_pairs", "nbfix_type_sigma", "nbfix_type_epsilon")
        )
        if has_legacy_pairs:
            pairs = _required_indices(arrays, "nbfix_pairs", 2, "nbfix_pair_overrides")
            _required_vector(arrays, "nbfix_sigma", pairs.shape[0], "nbfix_pair_overrides")
            _required_vector(arrays, "nbfix_epsilon", pairs.shape[0], "nbfix_pair_overrides")
        elif has_type_pairs:
            pairs = _required_string_pairs(
                arrays,
                "nbfix_type_pairs",
                "nbfix_pair_overrides",
            )
            _required_vector(
                arrays,
                "nbfix_type_sigma",
                pairs.shape[0],
                "nbfix_pair_overrides",
            )
            _required_vector(
                arrays,
                "nbfix_type_epsilon",
                pairs.shape[0],
                "nbfix_pair_overrides",
            )
            atom_types = np.asarray(arrays.get("atom_types", np.asarray([])), dtype=str)
            if atom_types.shape != (n_atoms,):
                msg = "nbfix_pair_overrides artifacts require atom_types for every atom"
                raise MLXCompatibilityError(msg)
        else:
            msg = (
                "nbfix_pair_overrides artifacts must include "
                "nbfix_pairs or nbfix_type_pairs"
            )
            raise MLXCompatibilityError(msg)
    if "distance_constraint" in requested_terms:
        constraints = _required_indices(arrays, "constraints", 2, "distance_constraint")
        _required_vector(arrays, "constraint_distance", constraints.shape[0], "distance_constraint")
    if "virtual_site" in requested_terms:
        _validate_virtual_site_arrays(arrays)
    if "nonbonded_exception" in requested_terms:
        exceptions = _required_indices(
            arrays,
            "nonbonded_exception_pairs",
            2,
            "nonbonded_exception",
        )
        _required_vector(
            arrays,
            "nonbonded_exception_charge_product",
            exceptions.shape[0],
            "nonbonded_exception",
        )
        _required_vector(
            arrays,
            "nonbonded_exception_sigma",
            exceptions.shape[0],
            "nonbonded_exception",
        )
        _required_vector(
            arrays,
            "nonbonded_exception_epsilon",
            exceptions.shape[0],
            "nonbonded_exception",
        )
    if "custom_force" in requested_terms:
        _validate_term_atom_indices(
            arrays,
            "custom_force_indices",
            2,
            "custom_force",
            n_atoms,
        )
    if "gbsa" in requested_terms:
        _required_vector(arrays, "gbsa_radius", n_atoms, "gbsa")
        _required_vector(arrays, "gbsa_scale", n_atoms, "gbsa")
    for term_name, mask_name in [
        ("lipid", "lipid_mask"),
        ("water", "water_mask"),
        ("ion", "ion_mask"),
        ("receptor", "receptor_mask"),
        ("ligand", "ligand_mask"),
    ]:
        if term_name in requested_terms:
            _required_mask(arrays, mask_name, n_atoms, term_name)


def _validate_virtual_site_arrays(arrays: dict[str, np.ndarray]) -> None:
    missing = [
        name
        for name in ("virtual_site_parent_atoms", "virtual_site_weights", "virtual_site_types")
        if name not in arrays
    ]
    if missing:
        msg = f"virtual_site artifacts must include arrays: {', '.join(missing)}"
        raise MLXCompatibilityError(msg)
    parent_atoms = np.asarray(arrays["virtual_site_parent_atoms"], dtype=np.int32)
    weights = np.asarray(arrays["virtual_site_weights"], dtype=np.float32)
    types = np.asarray(arrays["virtual_site_types"], dtype=str)
    n_atoms = int(np.asarray(arrays["positions"]).shape[0])
    if parent_atoms.size == 0:
        msg = "virtual_site artifacts must include at least one virtual site"
        raise MLXCompatibilityError(msg)
    if parent_atoms.ndim != 2 or parent_atoms.shape[1] != 4:
        msg = "virtual_site_parent_atoms must have shape (n, 4)"
        raise MLXCompatibilityError(msg)
    if weights.shape != parent_atoms.shape:
        msg = f"virtual_site_weights must have shape {parent_atoms.shape}"
        raise MLXCompatibilityError(msg)
    if not np.all(np.isfinite(weights)):
        msg = "virtual_site_weights must be finite"
        raise MLXCompatibilityError(msg)
    if types.shape != (parent_atoms.shape[0],):
        msg = f"virtual_site_types must have shape ({parent_atoms.shape[0]},)"
        raise MLXCompatibilityError(msg)
    if np.any(parent_atoms < 0) or np.any(parent_atoms >= n_atoms):
        msg = "virtual_site_parent_atoms contain atom indices outside [0, atom_count)"
        raise MLXCompatibilityError(msg)
    supported = {"tip4p", "tip4p_ew", "tip4pew"}
    site_indices: list[int] = []
    for parents, site_type in zip(parent_atoms, types, strict=True):
        normalized_type = str(site_type).strip().lower().replace("-", "_")
        if normalized_type not in supported:
            msg = f"unsupported virtual_site type: {site_type}"
            raise MLXCompatibilityError(msg)
        if len(set(int(item) for item in parents.tolist())) != 4:
            msg = "tip4p virtual sites require three distinct parents and one distinct site atom"
            raise MLXCompatibilityError(msg)
        site_indices.append(int(parents[3]))
    if len(set(site_indices)) != len(site_indices):
        msg = "virtual_site atom indices must be unique"
        raise MLXCompatibilityError(msg)


def _validate_term_count_metadata(
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> None:
    report = dict(metadata.get("compatibility_report", {}))
    declared = {
        str(key): int(value)
        for key, value in dict(report.get("term_counts_normalized", {})).items()
    }
    actual = {
        str(key): int(value)
        for key, value in dict(
            report.get(
                "array_term_counts",
                normalize_compatibility_report({}, arrays=arrays).get(
                    "array_term_counts",
                    {},
                ),
            )
        ).items()
    }
    # Normalized reports omit zero counts. An explicitly empty table still
    # contradicts a declared positive count, unlike an omitted partial input.
    for name in _CORE_BONDED_ARRAYS:
        if name in arrays:
            actual[_normalize_term(name)] = int(np.asarray(arrays[name]).shape[0])
    mismatches = [
        f"{term}:metadata={declared[term]}:arrays={actual_count}"
        for term, actual_count in sorted(actual.items())
        if term in declared and declared[term] != actual_count
    ]
    if mismatches:
        joined = ", ".join(mismatches)
        msg = f"prepared artifact term_counts metadata does not match arrays: {joined}"
        raise MLXCompatibilityError(msg)


def _checkpoint_force_identity(
    artifact: PreparedMLXArtifact, *, restraint_k: float, constraint_max_iterations: int
) -> str:
    """Identify force and constraint inputs independently of paths and starting state."""

    metadata = artifact.metadata
    arrays = artifact.arrays
    electrostatics = _metadata_electrostatics_mode(metadata)
    pme = (
        _pme_config_from_artifact(metadata, arrays, required=True)
        if electrostatics == "pme"
        else None
    )
    settings = {
        "schema": "mlx-atomistic.checkpoint-forces.v1",
        "terms": sorted(_metadata_terms(metadata)),
        "units": None if artifact.unit_system is None else asdict(artifact.unit_system),
        "electrostatics": electrostatics,
        "pme": None if pme is None else asdict(pme),
        "restraint_k": float(restraint_k) if restraint_k > 0 else 0.0,
        "constraint_max_iterations": (
            int(constraint_max_iterations) if np.size(arrays.get("constraints", [])) else None
        ),
        # Nested settings are already checked as part of the protocol identity.
        "overrides": {
            key: metadata[key]
            for key in (
                "nonbonded_cutoff",
                "switch_distance",
                "gbsa",
                "custom_force",
                "lambda_lj",
                "lambda_electrostatics",
                "soft_core_lj",
                "lambda_scaled_nonbonded",
            )
            if key in metadata
        },
    }
    digest = hashlib.sha256(canonical_json_bytes(settings))
    # Checkpoint coordinates and cell replace these initial values. Exclude
    # descriptive labels and use the resolved PME settings from either storage form.
    excluded = {
        "positions",
        "velocities",
        "cell_lengths",
        "cell_matrix",
        "atom_names",
        "residue_names",
        "residue_ids",
        "chain_ids",
        "ligand_mask",
        "receptor_mask",
        "hmr_original_masses",
    }
    if restraint_k <= 0:
        excluded.update(("reference_positions", "restraint_mask"))
    for name in sorted(arrays):
        values = arrays[name]
        if name in excluded or name.startswith("pme_") or not values.size:
            continue
        array = np.ascontiguousarray(values, dtype=str if values.dtype.hasobject else None)
        digest.update(canonical_json_bytes([name, array.dtype.str, array.shape]))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def build_mlx_system_from_artifact(
    artifact: PreparedMLXArtifact,
    *,
    restraint_k: float = 0.0,
    constraint_max_iterations: int = 20,
    eager_nonbonded_pair_limit: int | None = DEFAULT_EAGER_NONBONDED_PAIR_LIMIT,
) -> tuple[
    MMSystem,
    list,
    DistanceConstraints | SettleWaterConstraints | CompositeConstraints | None,
]:
    """Convert a prepared artifact into `MMSystem`, force terms, and constraints."""

    arrays = dict(artifact.arrays)
    _validate_core_shapes(arrays)
    nonbonded_cutoff = _metadata_nonbonded_cutoff(artifact.metadata)
    requested_terms = _metadata_terms(artifact.metadata)
    layout = _virtual_site_layout(arrays) if "virtual_site" in requested_terms else None
    if layout is not None:
        arrays = _reordered_virtual_site_arrays(arrays, layout)
    n_atoms = int(np.asarray(arrays["positions"]).shape[0])
    impropers = _optional_indices(arrays, "impropers", 4)
    _validate_declared_term_arrays(
        artifact.metadata,
        requested_terms=requested_terms,
        arrays=arrays,
    )
    rb_dihedrals = (
        _validate_rb_arrays(arrays, n_atoms)
        if "rb_dihedral" in requested_terms
        else np.empty((0, 4), dtype=np.int32)
    )
    exception_pairs = _optional_indices(arrays, "nonbonded_exception_pairs", 2)
    nonbonded_pairs = _optional_indices(arrays, "nonbonded_pairs", 2)
    constraints = _optional_indices(arrays, "constraints", 2)
    constraint_distances = _optional_vector(arrays, "constraint_distance", constraints.shape[0])
    charge_products = _optional_vector(
        arrays,
        "nonbonded_exception_charge_product",
        exception_pairs.shape[0],
    )
    exception_sigma = _optional_vector(
        arrays,
        "nonbonded_exception_sigma",
        exception_pairs.shape[0],
    )
    exception_epsilon = _optional_vector(
        arrays,
        "nonbonded_exception_epsilon",
        exception_pairs.shape[0],
    )
    protocol_metadata = dict(artifact.metadata.get("protocol_metadata", {}))
    nonbonded_metadata = dict(protocol_metadata.get("nonbonded", {}))
    switch_distance = artifact.metadata.get("switch_distance")
    if switch_distance is None:
        switch_distance = nonbonded_metadata.get("switch_distance")

    uses_pair_restricted = (
        "pair_restricted_lj_coulomb" in requested_terms
        and "charmm_force_switch_nonbonded" not in requested_terms
    )
    topology_pair_limit = 0 if uses_pair_restricted else eager_nonbonded_pair_limit
    virtual_sites, virtual_site_types = _virtual_sites_from_arrays(arrays)
    force_topology = Topology.from_sequences(
        n_atoms=n_atoms,
        bonds=np.asarray(arrays["bonds"], dtype=np.int32),
        angles=np.asarray(arrays["angles"], dtype=np.int32),
        dihedrals=np.concatenate(
            [np.asarray(arrays["dihedrals"], dtype=np.int32), rb_dihedrals],
            axis=0,
        ),
        impropers=impropers,
        partial_charges=np.asarray(arrays["charges"], dtype=np.float32),
        nonbonded_exception_pairs=exception_pairs,
        exclude_bonds=True,
        nonbonded_cutoff=nonbonded_cutoff,
        eager_nonbonded_pair_limit=topology_pair_limit,
        virtual_sites=virtual_sites,
        virtual_site_types=virtual_site_types,
    )
    virtual_site_manager = (
        VirtualSiteManager(virtual_sites, n_real_atoms=n_atoms - len(virtual_sites))
        if virtual_sites
        else None
    )
    system_atom_count = (
        virtual_site_manager.n_real_atoms if virtual_site_manager is not None else n_atoms
    )
    if virtual_site_manager is None:
        system_topology = force_topology
    else:
        system_topology = Topology.from_sequences(
            n_atoms=system_atom_count,
            bonds=_real_only_indices(
                np.asarray(arrays["bonds"], dtype=np.int32),
                system_atom_count,
            ),
            angles=_real_only_indices(
                np.asarray(arrays["angles"], dtype=np.int32),
                system_atom_count,
            ),
            dihedrals=_real_only_indices(
                np.concatenate(
                    [np.asarray(arrays["dihedrals"], dtype=np.int32), rb_dihedrals],
                    axis=0,
                ),
                system_atom_count,
            ),
            impropers=_real_only_indices(impropers, system_atom_count),
            partial_charges=np.asarray(arrays["charges"], dtype=np.float32)[:system_atom_count],
            nonbonded_exception_pairs=_real_only_indices(exception_pairs, system_atom_count),
            exclude_bonds=True,
            nonbonded_cutoff=nonbonded_cutoff,
            eager_nonbonded_pair_limit=topology_pair_limit,
            virtual_sites=virtual_sites,
            virtual_site_types=virtual_site_types,
        )
    system = MMSystem.from_sequences(
        symbols=tuple(str(item) for item in arrays["symbols"][:system_atom_count].tolist()),
        atom_names=tuple(str(item) for item in arrays["atom_names"][:system_atom_count].tolist()),
        atom_types=tuple(str(item) for item in arrays["atom_types"][:system_atom_count].tolist()),
        positions=np.asarray(arrays["positions"], dtype=np.float32)[:system_atom_count],
        velocities=np.asarray(arrays["velocities"], dtype=np.float32)[:system_atom_count],
        masses=np.asarray(arrays["masses"], dtype=np.float32)[:system_atom_count],
        charges=np.asarray(arrays["charges"], dtype=np.float32)[:system_atom_count],
        topology=system_topology,
        cell=artifact.cell,
        virtual_sites=virtual_site_manager,
        molecule_ids=(
            None
            if not _array_present(arrays, "molecule_ids")
            else np.asarray(arrays["molecule_ids"], dtype=np.int32)[:system_atom_count]
        ),
    )

    terms = []
    if np.asarray(arrays["bonds"]).shape[0] > 0:
        terms.append(
            HarmonicBondPotential(
                arrays["bonds"],
                k=arrays["bond_k"],
                length=arrays["bond_length"],
            )
        )
    if np.asarray(arrays["angles"]).shape[0] > 0:
        terms.append(
            HarmonicAnglePotential(
                arrays["angles"],
                k=arrays["angle_k"],
                angle=arrays["angle_theta"],
            )
        )
    if np.asarray(arrays["dihedrals"]).shape[0] > 0:
        terms.append(
            PeriodicDihedralPotential(
                arrays["dihedrals"],
                k=arrays["dihedral_k"],
                periodicity=arrays["dihedral_periodicity"],
                phase=arrays["dihedral_phase"],
            )
        )
    if rb_dihedrals.shape[0] > 0:
        terms.append(
            RBDihedralPotential(
                rb_dihedrals,
                c0=_required_vector(arrays, "rb_c0", rb_dihedrals.shape[0], "rb_dihedral"),
                c1=_required_vector(arrays, "rb_c1", rb_dihedrals.shape[0], "rb_dihedral"),
                c2=_required_vector(arrays, "rb_c2", rb_dihedrals.shape[0], "rb_dihedral"),
                c3=_required_vector(arrays, "rb_c3", rb_dihedrals.shape[0], "rb_dihedral"),
                c4=_required_vector(arrays, "rb_c4", rb_dihedrals.shape[0], "rb_dihedral"),
                c5=_required_vector(arrays, "rb_c5", rb_dihedrals.shape[0], "rb_dihedral"),
            )
        )
    if impropers.shape[0] > 0:
        improper_potential = _improper_dihedral_potential_cls()
        terms.append(
            improper_potential(
                impropers,
                k=_optional_vector(arrays, "improper_k", impropers.shape[0]),
                periodicity=_optional_vector(arrays, "improper_periodicity", impropers.shape[0]),
                phase=_optional_vector(arrays, "improper_phase", impropers.shape[0]),
            )
        )
    if "urey_bradley" in requested_terms:
        urey_terms = _validate_term_atom_indices(
            arrays,
            "urey_bradley_terms",
            3,
            "urey_bradley",
            n_atoms,
        )
        terms.append(
            CHARMMUreyBradleyPotential(
                urey_terms,
                k=_required_vector(arrays, "urey_bradley_k", urey_terms.shape[0], "urey_bradley"),
                distance=_required_vector(
                    arrays,
                    "urey_bradley_distance",
                    urey_terms.shape[0],
                    "urey_bradley",
                ),
            )
        )
    if "charmm_cmap" in requested_terms:
        _validate_cmap_arrays(arrays, n_atoms)
        terms.append(
            CHARMMCMAPPotential(
                charmm_cmap_terms=np.asarray(arrays["charmm_cmap_terms"], dtype=np.int32),
                cmap_grids=np.asarray(arrays["charmm_cmap_grids"], dtype=np.float32),
                cmap_indices=np.asarray(arrays["charmm_cmap_grid_indices"], dtype=np.int32),
            )
        )
    if "custom_force" in requested_terms:
        custom_force_metadata = dict(
            artifact.metadata.get("custom_force", {})
            or artifact.metadata.get("protocol_metadata", {}).get("custom_force", {})
        )
        custom_indices = _validate_term_atom_indices(
            arrays,
            "custom_force_indices",
            2,
            "custom_force",
            n_atoms,
        )
        expression = custom_force_metadata.get("expression", "0.5 * k * (r - r0) ** 2")
        term_type = str(custom_force_metadata.get("term_type", "bond"))
        custom_params = {}
        for param_index in range(
            int(
                custom_force_metadata.get("parameter_count", 0)
                or custom_force_metadata.get("n_parameters", 0)
                or 0
            )
        ):
            param_name = str(
                custom_force_metadata.get(
                    f"parameter_{param_index}_name",
                    f"p{param_index}",
                )
            )
            param_key = f"custom_force_{param_name}"
            if param_key in arrays:
                custom_params[param_name] = _required_vector(
                    arrays, param_key, custom_indices.shape[0], "custom_force",
                )
        global_params = dict(custom_force_metadata.get("global_parameters", {}))
        terms.append(
            CustomForcePotential(
                indices=custom_indices,
                expression=expression,
                parameters=custom_params,
                global_parameters=global_params,
                term_type=term_type,
            )
        )

    units = artifact.unit_system
    coulomb_constant = (
        _coulomb_constant_kj_mol_angstrom()
        if units is None
        else units.coulomb_constant
    )
    electrostatics_mode = _metadata_electrostatics_mode(artifact.metadata)
    pme_config = (
        _pme_config_from_artifact(artifact.metadata, arrays, required=True)
        if electrostatics_mode == "pme"
        else None
    )
    if "gbsa" in requested_terms:
        gbsa_metadata = dict(
            artifact.metadata.get("gbsa", {})
            or artifact.metadata.get("protocol_metadata", {}).get("gbsa", {})
        )
        terms.append(
            GBSAForcePotential(
                charges=np.asarray(arrays["charges"], dtype=np.float32),
                radius=_required_vector(arrays, "gbsa_radius", n_atoms, "gbsa"),
                scale=_required_vector(arrays, "gbsa_scale", n_atoms, "gbsa"),
                solvent_dielectric=float(gbsa_metadata.get("solvent_dielectric", 78.5)),
                solute_dielectric=float(gbsa_metadata.get("solute_dielectric", 1.0)),
                surface_area_energy=float(
                    gbsa_metadata.get("surface_area_energy", 0.0225936)
                ),
                probe_radius=float(gbsa_metadata.get("probe_radius", 1.4)),
                radius_offset=float(gbsa_metadata.get("radius_offset", 0.09)),
                coulomb_constant=coulomb_constant,
            )
        )
    nbfix_pairs = np.empty((0, 2), dtype=np.int32)
    nbfix_sigma = np.asarray([], dtype=np.float32)
    nbfix_epsilon = np.asarray([], dtype=np.float32)
    nbfix_type_pairs = np.empty((0, 2), dtype=str)
    nbfix_type_sigma = np.asarray([], dtype=np.float32)
    nbfix_type_epsilon = np.asarray([], dtype=np.float32)
    if "nbfix_pair_overrides" in requested_terms:
        if _array_present(arrays, "nbfix_pairs"):
            nbfix_pairs = _required_indices(arrays, "nbfix_pairs", 2, "nbfix_pair_overrides")
            nbfix_sigma = _required_vector(
                arrays,
                "nbfix_sigma",
                nbfix_pairs.shape[0],
                "nbfix_pair_overrides",
            )
            nbfix_epsilon = _required_vector(
                arrays,
                "nbfix_epsilon",
                nbfix_pairs.shape[0],
                "nbfix_pair_overrides",
            )
        if _array_present(arrays, "nbfix_type_pairs"):
            nbfix_type_pairs = _required_string_pairs(
                arrays,
                "nbfix_type_pairs",
                "nbfix_pair_overrides",
            )
            nbfix_type_sigma = _required_vector(
                arrays,
                "nbfix_type_sigma",
                nbfix_type_pairs.shape[0],
                "nbfix_pair_overrides",
            )
            nbfix_type_epsilon = _required_vector(
                arrays,
                "nbfix_type_epsilon",
                nbfix_type_pairs.shape[0],
                "nbfix_pair_overrides",
            )
            atom_type_names = set(np.asarray(arrays["atom_types"], dtype=str).tolist())
            applicable_type_pairs = np.asarray(
                [
                    str(left) in atom_type_names and str(right) in atom_type_names
                    for left, right in nbfix_type_pairs.tolist()
                ],
                dtype=bool,
            )
            nbfix_type_pairs = nbfix_type_pairs[applicable_type_pairs]
            nbfix_type_sigma = nbfix_type_sigma[applicable_type_pairs]
            nbfix_type_epsilon = nbfix_type_epsilon[applicable_type_pairs]
    nonbonded_kwargs = {
        "sigma": np.asarray(arrays["sigma"], dtype=np.float32),
        "epsilon": np.asarray(arrays["epsilon"], dtype=np.float32),
        "charges": np.asarray(arrays["charges"], dtype=np.float32),
        "coulomb_constant": coulomb_constant,
        "cutoff": nonbonded_cutoff,
        "lj_shift": False,
        "electrostatics": electrostatics_mode,
        "switch_distance": switch_distance,
        "topology": force_topology,
        "exception_pairs": exception_pairs,
        "exception_charge_products": charge_products,
        "exception_sigma": exception_sigma,
        "exception_epsilon": exception_epsilon,
        "pme_config": pme_config,
        "use_dispersion_correction": bool(
            nonbonded_metadata.get("dispersion_correction", False)
        ),
        "atom_types": np.asarray(arrays["atom_types"], dtype=str),
        "nbfix_pairs": nbfix_pairs,
        "nbfix_sigma": nbfix_sigma,
        "nbfix_epsilon": nbfix_epsilon,
        "nbfix_type_pairs": nbfix_type_pairs,
        "nbfix_type_sigma": nbfix_type_sigma,
        "nbfix_type_epsilon": nbfix_type_epsilon,
    }
    lambda_terms = requested_terms & {"soft_core_lj", "lambda_scaled_nonbonded"}
    if lambda_terms:
        lambda_term = (
            "soft_core_lj" if "soft_core_lj" in lambda_terms else "lambda_scaled_nonbonded"
        )
        nonbonded_kwargs["lambda_lj"] = _metadata_lambda_value(
            artifact.metadata,
            "lambda_lj",
            term=lambda_term,
        )
        nonbonded_kwargs["lambda_electrostatics"] = _metadata_lambda_value(
            artifact.metadata,
            "lambda_electrostatics",
            term=lambda_term,
        )
    nonbonded = NonbondedPotential(
        **nonbonded_kwargs,
    )
    if lambda_terms:
        nonbonded = SoftCoreNonbondedPotential(
            nonbonded,
            lambda_lj=nonbonded_kwargs["lambda_lj"],
            lambda_electrostatics=nonbonded_kwargs["lambda_electrostatics"],
        )
    if "charmm_force_switch_nonbonded" in requested_terms:
        if (
            electrostatics_mode != "cutoff"
            or switch_distance is None
            or exception_pairs.shape[0] > 0
            or np.asarray(arrays["bonds"]).shape[0] > 0
            or np.asarray(arrays["angles"]).shape[0] > 0
            or np.asarray(arrays["dihedrals"]).shape[0] > 0
            or rb_dihedrals.shape[0] > 0
            or impropers.shape[0] > 0
        ):
            msg = (
                "charmm_force_switch_nonbonded artifacts cannot be faithfully "
                "combined with topology exclusions, exceptions, PME, or missing "
                "switch_distance yet"
            )
            raise MLXCompatibilityError(msg)
        terms.append(
            CHARMMForceSwitchNonbondedPotential(
                sigma=np.asarray(arrays["sigma"], dtype=np.float32),
                epsilon=np.asarray(arrays["epsilon"], dtype=np.float32),
                charges=np.asarray(arrays["charges"], dtype=np.float32),
                coulomb_constant=coulomb_constant,
                cutoff=nonbonded_cutoff,
                switch_distance=float(switch_distance),
            )
        )
    elif _metadata_terms(artifact.metadata) & {"pair_restricted_lj_coulomb"}:
        pair_restricted_nonbonded = _pair_restricted_nonbonded_potential_cls()
        terms.append(pair_restricted_nonbonded(nonbonded, nonbonded_pairs))
    else:
        terms.append(nonbonded)

    if restraint_k > 0.0 and "restraint_mask" in arrays and "reference_positions" in arrays:
        positional_restraint = _positional_restraint_potential_cls()
        terms.append(
            positional_restraint(
                reference_positions=np.asarray(arrays["reference_positions"], dtype=np.float32),
                mask=np.asarray(arrays["restraint_mask"], dtype=bool),
                k=restraint_k,
            )
        )
    distance_constraints = None
    if constraints.shape[0] > 0:
        distance_constraints = _runtime_constraints_from_artifact(
            arrays,
            constraints,
            constraint_distances,
            system_atom_count=system_atom_count,
            max_iterations=constraint_max_iterations,
        )
    return system, terms, distance_constraints


def _runtime_constraints_from_artifact(
    arrays: dict[str, np.ndarray],
    pairs: np.ndarray,
    distances: np.ndarray,
    *,
    system_atom_count: int,
    max_iterations: int,
) -> (
    DistanceConstraints
    | SettleWaterConstraints
    | _ShakeClusterConstraints
    | CompositeConstraints
):
    partition = _rigid_water_constraint_partition(
        arrays,
        pairs,
        distances,
        system_atom_count=system_atom_count,
    )
    water_mask = np.asarray(
        arrays.get("water_mask", np.asarray([], dtype=bool)),
        dtype=bool,
    )
    if partition is None and bool(np.any(water_mask[:system_atom_count])):
        return DistanceConstraints(
            pairs,
            distances=distances,
            max_iterations=max_iterations,
        )

    children: list[object] = []
    remaining_mask = np.ones((pairs.shape[0],), dtype=bool)
    if partition is not None:
        waters, water_rows, oh_distance, hh_distance = partition
        children.append(
            SettleWaterConstraints(
                waters,
                oh_distance=oh_distance,
                hh_distance=hh_distance,
            )
        )
        remaining_mask[water_rows] = False

    remaining_rows = np.flatnonzero(remaining_mask)
    shake_partition = _shake_cluster_constraint_partition(
        arrays,
        pairs[remaining_mask],
        distances[remaining_mask],
        system_atom_count=system_atom_count,
    )
    if shake_partition is not None:
        cluster_atoms, peripheral_counts, cluster_distances, shake_rows = (
            shake_partition
        )
        children.append(
            _ShakeClusterConstraints(
                cluster_atoms,
                peripheral_counts,
                cluster_distances,
                max_iterations=min(max_iterations, 8),
            )
        )
        remaining_mask[remaining_rows[shake_rows]] = False

    if np.any(remaining_mask):
        children.append(
            DistanceConstraints(
                pairs[remaining_mask],
                distances=distances[remaining_mask],
                max_iterations=(
                    min(max_iterations, 8) if children else max_iterations
                ),
            )
        )
    if len(children) == 1:
        return children[0]
    return CompositeConstraints(tuple(children))


def _shake_cluster_constraint_partition(
    arrays: dict[str, np.ndarray],
    pairs: np.ndarray,
    distances: np.ndarray,
    *,
    system_atom_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Select independent equal-peripheral star clusters for SHAKE/RATTLE."""

    pairs = np.asarray(pairs, dtype=np.int32).reshape((-1, 2))
    distances = np.asarray(distances, dtype=np.float32)
    masses = np.asarray(
        arrays.get("masses", np.asarray([], dtype=np.float32)),
        dtype=np.float32,
    )
    if pairs.shape[0] == 0 or masses.shape[0] < system_atom_count:
        return None
    masses = masses[:system_atom_count]

    atom_rows: dict[int, list[int]] = {}
    for row, (left, right) in enumerate(pairs.tolist()):
        atom_rows.setdefault(int(left), []).append(row)
        atom_rows.setdefault(int(right), []).append(row)

    selected_clusters: list[list[int]] = []
    selected_counts: list[int] = []
    selected_distances: list[float] = []
    selected_rows: list[int] = []
    unseen = set(range(pairs.shape[0]))
    while unseen:
        seed = min(unseen)
        component_rows: set[int] = set()
        pending = [seed]
        while pending:
            row = pending.pop()
            if row in component_rows:
                continue
            component_rows.add(row)
            unseen.discard(row)
            left, right = pairs[row]
            pending.extend(atom_rows[int(left)])
            pending.extend(atom_rows[int(right)])

        ordered_rows = sorted(component_rows)
        edge_count = len(ordered_rows)
        if edge_count < 1 or edge_count > 3:
            continue
        degrees: dict[int, int] = {}
        for row in ordered_rows:
            left, right = (int(value) for value in pairs[row])
            degrees[left] = degrees.get(left, 0) + 1
            degrees[right] = degrees.get(right, 0) + 1
        if len(degrees) != edge_count + 1:
            continue
        if edge_count == 1:
            center = int(pairs[ordered_rows[0], 0])
        else:
            centers = [atom for atom, degree in degrees.items() if degree == edge_count]
            if len(centers) != 1:
                continue
            center = centers[0]
        peripherals = sorted(atom for atom in degrees if atom != center)
        if (
            len(peripherals) != edge_count
            or any(degrees[atom] != 1 for atom in peripherals)
            or any(center not in pairs[row] for row in ordered_rows)
        ):
            continue
        component_distances = distances[ordered_rows]
        if not np.allclose(
            component_distances,
            component_distances[0],
            rtol=1.0e-5,
            atol=1.0e-6,
        ):
            continue
        peripheral_masses = masses[peripherals]
        if not np.allclose(
            peripheral_masses,
            peripheral_masses[0],
            rtol=1.0e-5,
            atol=1.0e-6,
        ):
            continue
        cluster = [center, *peripherals]
        cluster.extend([-1] * (4 - len(cluster)))
        selected_clusters.append(cluster)
        selected_counts.append(edge_count)
        selected_distances.append(float(component_distances[0]))
        selected_rows.extend(ordered_rows)

    if not selected_clusters:
        return None
    return (
        np.asarray(selected_clusters, dtype=np.int32),
        np.asarray(selected_counts, dtype=np.int32),
        np.asarray(selected_distances, dtype=np.float32),
        np.asarray(sorted(selected_rows), dtype=np.int32),
    )


def _rigid_water_constraint_partition(
    arrays: dict[str, np.ndarray],
    pairs: np.ndarray,
    distances: np.ndarray,
    *,
    system_atom_count: int,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    water_mask = np.asarray(
        arrays.get("water_mask", np.asarray([], dtype=bool)),
        dtype=bool,
    )
    molecule_ids = np.asarray(
        arrays.get("molecule_ids", np.asarray([], dtype=np.int32)),
        dtype=np.int32,
    )
    symbols = np.char.upper(
        np.asarray(
            arrays.get("symbols", np.asarray([], dtype=str)),
            dtype=str,
        )
    )
    if (
        water_mask.shape[0] < system_atom_count
        or symbols.shape[0] < system_atom_count
    ):
        return None
    water_mask = water_mask[:system_atom_count]
    symbols = symbols[:system_atom_count]
    water_atoms = np.flatnonzero(water_mask)
    if water_atoms.size == 0:
        return None

    edge_rows: dict[tuple[int, int], int] = {}
    for row, (left, right) in enumerate(
        np.asarray(pairs, dtype=np.int32)
    ):
        edge = tuple(sorted((int(left), int(right))))
        if edge in edge_rows:
            return None
        edge_rows[edge] = row

    if molecule_ids.shape[0] >= system_atom_count:
        molecule_ids = molecule_ids[:system_atom_count]
        water_mids = np.unique(molecule_ids[water_mask])
        positions_in_mids = np.searchsorted(water_mids, molecule_ids)
        matched = positions_in_mids < water_mids.size
        matched[matched] &= water_mids[positions_in_mids[matched]] == molecule_ids[matched]
        relevant_atoms = np.flatnonzero(matched).astype(np.int32)
        relevant_mids = molecule_ids[relevant_atoms]
        order = np.argsort(relevant_mids, kind="mergesort")
        sorted_atoms = relevant_atoms[order]
        sorted_mids = relevant_mids[order]
        _, group_starts = np.unique(sorted_mids, return_index=True)
        water_groups = np.split(sorted_atoms, group_starts[1:])
    else:
        adjacency = {int(atom): set() for atom in water_atoms}
        for left, right in edge_rows:
            left_is_water = bool(water_mask[left])
            right_is_water = bool(water_mask[right])
            if left_is_water != right_is_water:
                return None
            if left_is_water:
                adjacency[left].add(right)
                adjacency[right].add(left)
        water_groups = []
        visited: set[int] = set()
        for start in water_atoms.tolist():
            if start in visited:
                continue
            pending = [start]
            component: list[int] = []
            visited.add(start)
            while pending:
                atom = pending.pop()
                component.append(atom)
                for neighbor in adjacency[atom]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        pending.append(neighbor)
            component.sort()
            water_groups.append(np.asarray(component, dtype=np.int32))

    waters: list[tuple[int, int, int]] = []
    water_rows: list[int] = []
    oh_distances: list[float] = []
    hh_distances: list[float] = []
    for members in water_groups:
        if (
            members.shape != (3,)
            or not np.all(water_mask[members])
        ):
            return None
        member_symbols = symbols[members]
        oxygen_candidates = members[member_symbols == "O"]
        hydrogen_candidates = np.sort(members[member_symbols == "H"])
        if (
            oxygen_candidates.shape != (1,)
            or hydrogen_candidates.shape != (2,)
        ):
            return None
        oxygen = int(oxygen_candidates[0])
        hydrogen_a = int(hydrogen_candidates[0])
        hydrogen_b = int(hydrogen_candidates[1])
        edges = (
            tuple(sorted((oxygen, hydrogen_a))),
            tuple(sorted((oxygen, hydrogen_b))),
            tuple(sorted((hydrogen_a, hydrogen_b))),
        )
        if any(edge not in edge_rows for edge in edges):
            return None
        rows = [edge_rows[edge] for edge in edges]
        local_oh = [
            float(distances[rows[0]]),
            float(distances[rows[1]]),
        ]
        if not np.isclose(
            local_oh[0],
            local_oh[1],
            rtol=1.0e-5,
            atol=1.0e-6,
        ):
            return None
        local_hh = float(distances[rows[2]])
        if local_hh >= 2.0 * local_oh[0]:
            return None
        waters.append((oxygen, hydrogen_a, hydrogen_b))
        water_rows.extend(rows)
        oh_distances.append(local_oh[0])
        hh_distances.append(local_hh)

    if not waters:
        return None
    if not np.allclose(
        oh_distances,
        oh_distances[0],
        rtol=1.0e-5,
        atol=1.0e-6,
    ):
        return None
    if not np.allclose(
        hh_distances,
        hh_distances[0],
        rtol=1.0e-5,
        atol=1.0e-6,
    ):
        return None
    return (
        np.asarray(waters, dtype=np.int32),
        np.asarray(water_rows, dtype=np.int32),
        oh_distances[0],
        hh_distances[0],
    )


def _virtual_sites_from_arrays(
    arrays: dict[str, np.ndarray],
) -> tuple[tuple[ThreeParticleAverage, ...], tuple[str, ...]]:
    parent_atoms = np.asarray(
        arrays.get("virtual_site_parent_atoms", np.empty((0, 4), dtype=np.int32)),
        dtype=np.int32,
    )
    if parent_atoms.size == 0:
        return (), ()
    weights = np.asarray(arrays.get("virtual_site_weights", np.empty((0, 4))), dtype=np.float32)
    types = np.asarray(arrays.get("virtual_site_types", np.asarray([], dtype=str)), dtype=str)
    if parent_atoms.ndim != 2 or parent_atoms.shape[1] != 4:
        msg = "virtual_site_parent_atoms must have shape (n, 4)"
        raise MLXCompatibilityError(msg)
    if weights.shape != parent_atoms.shape:
        msg = f"virtual_site_weights must have shape {parent_atoms.shape}"
        raise MLXCompatibilityError(msg)
    if types.shape != (parent_atoms.shape[0],):
        msg = f"virtual_site_types must have shape ({parent_atoms.shape[0]},)"
        raise MLXCompatibilityError(msg)

    virtual_sites: list[ThreeParticleAverage] = []
    virtual_site_types: list[str] = []
    for parents, row_weights, site_type in zip(parent_atoms, weights, types, strict=True):
        normalized_type = str(site_type).strip().lower().replace("-", "_")
        active = [int(parent) for parent in parents[:3].tolist()]
        if normalized_type in {"tip4p", "tip4p_ew", "tip4pew"}:
            if len(active) != 3:
                msg = "tip4p virtual sites require exactly three parent atoms"
                raise MLXCompatibilityError(msg)
            if np.any(row_weights[:3] != 0.0):
                virtual_sites.append(
                    ThreeParticleAverage(
                        particle1=active[0],
                        particle2=active[1],
                        particle3=active[2],
                        weight1=float(row_weights[0]),
                        weight2=float(row_weights[1]),
                        weight3=float(row_weights[2]),
                    )
                )
            else:
                virtual_sites.append(tip4p_ew_virtual_site(active[0], active[1], active[2]))
            virtual_site_types.append("tip4p_ew")
            continue
        if normalized_type == "three_particle_average":
            if len(active) != 3:
                msg = "three_particle_average virtual sites require exactly three parent atoms"
                raise MLXCompatibilityError(msg)
            virtual_sites.append(
                ThreeParticleAverage(
                    particle1=active[0],
                    particle2=active[1],
                    particle3=active[2],
                    weight1=float(row_weights[0]),
                    weight2=float(row_weights[1]),
                    weight3=float(row_weights[2]),
                )
            )
            virtual_site_types.append(normalized_type)
            continue
        msg = f"unsupported virtual_site type: {site_type}"
        raise MLXCompatibilityError(msg)
    return tuple(virtual_sites), tuple(virtual_site_types)


def _real_only_indices(indices: np.ndarray, real_atom_count: int) -> np.ndarray:
    if indices.size == 0:
        return np.empty((0, indices.shape[1] if indices.ndim == 2 else 0), dtype=np.int32)
    mask = np.all(indices < real_atom_count, axis=1)
    return np.asarray(indices[mask], dtype=np.int32)


def _virtual_site_layout(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _validate_virtual_site_arrays(arrays)
    parent_atoms = np.asarray(arrays["virtual_site_parent_atoms"], dtype=np.int32)
    n_atoms = int(np.asarray(arrays["positions"]).shape[0])
    site_indices = parent_atoms[:, 3].astype(np.int32)
    mask = np.ones(n_atoms, dtype=bool)
    mask[site_indices] = False
    real_indices = np.flatnonzero(mask).astype(np.int32)
    permutation = np.concatenate([real_indices, site_indices])
    inverse = np.empty((n_atoms,), dtype=np.int32)
    inverse[permutation] = np.arange(n_atoms, dtype=np.int32)
    return {"permutation": permutation, "inverse": inverse}


def _reordered_virtual_site_arrays(
    arrays: dict[str, np.ndarray],
    layout: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    permutation = layout["permutation"]
    inverse = layout["inverse"]
    reordered = dict(arrays)
    for name in [
        "symbols",
        "atom_names",
        "atom_types",
        "residue_names",
        "residue_ids",
        "chain_ids",
        "positions",
        "velocities",
        "masses",
        "charges",
        "sigma",
        "epsilon",
        "ligand_mask",
        "receptor_mask",
        "restraint_mask",
        "reference_positions",
        "gbsa_radius",
        "gbsa_scale",
        "water_mask",
        "ion_mask",
        "lipid_mask",
        "molecule_ids",
        "hmr_original_masses",
    ]:
        if name in reordered and np.asarray(reordered[name]).shape[:1] == (len(permutation),):
            reordered[name] = np.asarray(reordered[name])[permutation]
    for name, width in [
        ("bonds", 2),
        ("angles", 3),
        ("dihedrals", 4),
        ("rb_dihedrals", 4),
        ("impropers", 4),
        ("nonbonded_pairs", 2),
        ("constraints", 2),
        ("nonbonded_exception_pairs", 2),
        ("urey_bradley_terms", 3),
        ("charmm_cmap_terms", 8),
        ("custom_force_indices", 2),
        ("nbfix_pairs", 2),
    ]:
        if name in reordered:
            values = np.asarray(reordered[name], dtype=np.int32)
            if values.size == 0:
                reordered[name] = np.empty((0, width), dtype=np.int32)
            else:
                reordered[name] = inverse[values]
    parent_atoms = np.asarray(reordered["virtual_site_parent_atoms"], dtype=np.int32)
    reordered["virtual_site_parent_atoms"] = inverse[parent_atoms]
    return reordered


__all__ = [
    "MLXCompatibilityError",
    "PreparedMLXArtifact",
    "artifact_readiness_report",
    "build_mlx_system_from_artifact",
    "load_prepared_mlx_artifact",
    "validate_mlx_compatibility",
]
