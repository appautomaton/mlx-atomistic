"""Remove classical internal energy of a solute or covalent active region."""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from mlx_atomistic.compatibility import normalize_compatibility_report
from mlx_atomistic.md import SimulationConfig
from mlx_atomistic.mlmm import (
    COVALENT_STRIP_SCHEMA,
    DEFAULT_LINK_SCALE_FACTORS,
    PET_ELEMENT_SYMBOLS,
    STRIP_SCHEMA,
    CovalentMLMMForceTerm,
    SoluteGeometryError,
    _bond_tree,
    _normalize_element_symbol,
    _validate_total_charge,
    require_solute_within_cutoff,
)
from mlx_atomistic.mm import MMSystem
from mlx_atomistic.prep.runner import build_mlx_simulation_bundle
from mlx_atomistic.prep.schema import PreparedSystem
from mlx_atomistic.units import MDUnitSystem

ACEFF2_ELEMENT_SYMBOLS = frozenset(
    {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}
)
SOLUTE_CHARGE_TOLERANCE = 1.0e-4
CHARGE_SCHEMES = ("shift", "none")

# Every array whose rows index atoms and whose solute rows AceFF replaces.
_REMOVED_TERMS: dict[str, tuple[str, ...]] = {
    "bonds": ("bond_k", "bond_length"),
    "angles": ("angle_k", "angle_theta"),
    "dihedrals": ("dihedral_k", "dihedral_periodicity", "dihedral_phase"),
    "rb_dihedrals": ("rb_c0", "rb_c1", "rb_c2", "rb_c3", "rb_c4", "rb_c5"),
    "impropers": ("improper_k", "improper_periodicity", "improper_phase"),
    "urey_bradley_terms": ("urey_bradley_k", "urey_bradley_distance"),
    "charmm_cmap_terms": ("charmm_cmap_grid_indices",),
    "constraints": ("constraint_distance",),
}
_EXCEPTION_PARAMETERS = (
    "nonbonded_exception_charge_product",
    "nonbonded_exception_sigma",
    "nonbonded_exception_epsilon",
)
# Terms that disappear from the declared force field once their last row is gone.
_COUNTED_TERMS = frozenset(
    {
        "harmonic_bond",
        "harmonic_angle",
        "periodic_dihedral",
        "rb_dihedral",
        "periodic_improper",
        "charmm_harmonic_improper",
        "urey_bradley",
        "charmm_cmap",
        "distance_constraint",
    }
)
_ALLOWED_TERMS = _COUNTED_TERMS | {
    "nonbonded_lj_coulomb",
    "nonbonded_exception",
    "pme",
    "water",
    "ion",
    "lipid",
    "receptor",
    "ligand",
}
_COVALENT_ALLOWED_TERMS = _ALLOWED_TERMS | {"nbfix_pair_overrides"}
# Optional arrays that carry solute energy this transform does not account for.
_REJECTED_ARRAYS = (
    "nonbonded_pairs",
    "gbsa_radius",
    "gbsa_scale",
    "nbfix_pairs",
    "nbfix_type_pairs",
    "virtual_site_parent_atoms",
)
# Covalent active-region stripping permits type-based NBFIX on the classical
# environment because active-active exclusions override NBFIX in NonbondedPotential.
_COVALENT_REJECTED_ARRAYS = (
    "nonbonded_pairs",
    "gbsa_radius",
    "gbsa_scale",
    "nbfix_pairs",
    "virtual_site_parent_atoms",
)


class SoluteStripError(ValueError):
    """Raised when a solute's classical internal energy cannot be removed exactly."""


@dataclass(frozen=True)
class CovalentMLMMSystem:
    """Bundled classical MM and covalent-active-region ML/MM simulation state.

    Attributes:
        stripped_prepared: Copy of the input `PreparedSystem` with active-region
            internal classical terms removed.
        system: Constructed classical `MMSystem` matching ``stripped_prepared``.
        classical_force_terms: Classical force terms for the environment and
            active-environment boundary interactions.
        mlmm_force_term: Active-region `CovalentMLMMForceTerm` bound to
            ``stripped_prepared``.
        force_terms: Combined tuple ``(*classical_force_terms, mlmm_force_term)``
            ready for ``minimize_energy``, ``simulate_nve``, or ``simulate_nvt``.
        constraints: Optional classical constraint solver from the stripped system.
        unit_system: Physical `MDUnitSystem` resolved from ``stripped_prepared``.
    """

    stripped_prepared: PreparedSystem
    system: MMSystem
    classical_force_terms: tuple[Any, ...]
    mlmm_force_term: CovalentMLMMForceTerm
    force_terms: tuple[Any, ...]
    constraints: Any | None
    unit_system: MDUnitSystem | None

    def simulation_config(
        self,
        *,
        dt: float,
        steps: int = 100,
        **kwargs: Any,
    ) -> SimulationConfig:
        """Construct a `SimulationConfig` populated with physical MD unit scales.

        Args:
            dt: Integration timestep in the system time unit.
            steps: Total number of integration steps.
            **kwargs: Additional keyword arguments forwarded to `SimulationConfig`.

        Returns:
            Configured `SimulationConfig` aligned with ``unit_system`` and
            ``system.virtual_sites``.
        """

        kinetic_scale = 1.0 if self.unit_system is None else self.unit_system.kinetic_energy_scale
        accel_scale = (
            1.0 if self.unit_system is None else self.unit_system.force_to_acceleration_scale
        )
        boltzmann = 1.0 if self.unit_system is None else self.unit_system.boltzmann_constant
        config_kwargs: dict[str, Any] = {
            "dt": dt,
            "steps": steps,
            "kinetic_energy_scale": kinetic_scale,
            "force_to_acceleration_scale": accel_scale,
            "boltzmann_constant": boltzmann,
            "virtual_sites": self.system.virtual_sites,
        }
        config_kwargs.update(kwargs)
        return SimulationConfig(**config_kwargs)


def strip_solute_internal_terms(
    prepared: PreparedSystem,
    solute_indices: Sequence[int] | np.ndarray,
    *,
    allowed_elements: Collection[str] = ACEFF2_ELEMENT_SYMBOLS,
    expected_charge: int = 0,
) -> PreparedSystem:
    """Return a copy of a PME system without the solute's classical internal energy.

    All solute bonded terms and distance constraints are removed. Every
    solute-solute pair becomes a zero-parameter nonbonded exception, which the
    runtime treats as an exclusion. Solute charges, Lennard-Jones parameters
    and masses stay in place for the solute-environment interactions. The
    result has no force holding the solute together until a learned energy is
    added.

    ``metadata.protocol_metadata["mlmm"]`` records the selection in the given
    order, the original solute bonds, the net solute charge, the row counts
    and a digest of the source arrays.

    Args:
        prepared: Orthorhombic system with PME configured.
        solute_indices: Global atom indices of one complete molecule.
        allowed_elements: Element symbols the learned model supports.
        expected_charge: Expected net integer solute charge in
            ``SUPPORTED_TOTAL_CHARGES``. Defaults to ``0``.

    Returns:
        A new prepared system. The input is not modified.

    Raises:
        ValueError: If ``expected_charge`` is not an integer in
            ``SUPPORTED_TOTAL_CHARGES``.
        SoluteStripError: If the selection is not one complete molecule with
            the expected charge, the full system violates its PME charge
            policy, a term mixes solute and environment atoms, or the system
            uses a force term outside the supported set.
        SoluteGeometryError: If the solute bonds do not connect every atom or a
            solute pair reaches the PME real-space cutoff.
    """

    charge = _validate_total_charge(expected_charge, label="expected_charge")
    prepared.validate()
    solute = _validated_selection(prepared, solute_indices)
    _require_supported_terms(prepared)
    solute_rows = {
        name: _solute_rows(name, getattr(prepared, name), solute)
        for name in (*_REMOVED_TERMS, "nonbonded_exception_pairs")
    }
    solute_bonds = np.asarray(prepared.bonds, dtype=np.int64)[solute_rows["bonds"]]
    _require_one_molecule(prepared, solute, solute_bonds)
    _require_model_ready_solute(prepared, solute, allowed_elements, expected_charge=charge)
    _require_system_charge_policy(prepared)
    real_cutoff = float(np.asarray(prepared.pme_real_cutoff)[0])
    extent = require_solute_within_cutoff(
        prepared.positions,
        solute,
        solute_bonds,
        cell_lengths=_orthorhombic_lengths(prepared),
        real_cutoff=real_cutoff,
    )

    updates: dict[str, Any] = {}
    for name, parameters in _REMOVED_TERMS.items():
        keep = ~solute_rows[name]
        for array_name in (name, *parameters):
            updates[array_name] = np.asarray(getattr(prepared, array_name))[keep].copy()
    if updates["charmm_cmap_terms"].shape[0] == 0:
        updates["charmm_cmap_grids"] = np.empty((0, 0, 0), dtype=np.float32)
    updates.update(_excluded_solute_exceptions(prepared, solute, solute_rows))
    restraint_mask = np.asarray(prepared.restraint_mask, dtype=bool).copy()
    restraint_mask[solute] = False
    updates["restraint_mask"] = restraint_mask

    exceptions = solute_rows["nonbonded_exception_pairs"]
    record = {
        "schema": STRIP_SCHEMA,
        "solute_indices": solute.tolist(),
        "solute_bonds": solute_bonds.tolist(),
        "solute_charge": charge,
        "removed_rows": {name: int(solute_rows[name].sum()) for name in _REMOVED_TERMS},
        "source_solute_exception_rows": int(exceptions.sum()),
        "excluded_solute_pairs": solute.size * (solute.size - 1) // 2,
        "real_cutoff": real_cutoff,
        "max_solute_pair_distance": extent,
        "source_arrays_sha256": _arrays_sha256(prepared),
    }
    stripped = replace(
        prepared,
        metadata=_stripped_metadata(prepared, updates, record),
        **updates,
    )
    stripped.validate()
    return stripped


def strip_covalent_active_region(
    prepared: PreparedSystem,
    active_indices: Sequence[int] | np.ndarray,
    *,
    allowed_elements: Collection[str] | None = None,
    expected_charge: int | None = None,
    link_scale: float | str | Mapping[tuple[int, int], float] | None = 0.723,
    link_element: str = "H",
    charge_scheme: str = "shift",
    charge_tolerance: float = SOLUTE_CHARGE_TOLERANCE,
) -> PreparedSystem:
    """Return a copy of a system with purely-internal active terms stripped.

    Unlike `strip_solute_internal_terms`, this function supports active regions
    that share covalent bonds with the classical environment (for example a
    covalently embedded chromophore or a chromophore plus an adjacent sidechain)
    and preserves type-based NBFIX overrides on the classical environment.

    All rows whose atoms lie completely inside ``active_indices`` are removed
    from bonded terms, constraints, and nonbonded exceptions. All boundary
    cross-terms spanning active and environment atoms stay intact. Every
    active-active pair is replaced by a zero-parameter nonbonded exception so
    internal classical LJ, Coulomb, and NBFIX terms vanish identically.

    Under ``charge_scheme="shift"``, each boundary MM host atom ``M1`` has its
    charge zeroed and distributed equally onto its non-boundary environment
    neighbors ``M2``, conserving total system charge to FP64 machine precision.

    The boundary graph includes constrained X-H bonds even when the bond
    force omits them. It skips rigid water H-H constraints and long 1-3
    springs identified by angle endpoints. Term removal always uses the
    original force rows.

    ``metadata.protocol_metadata["covalent_mlmm"]`` records the active indices,
    internal active bonds, cut link-bond specifications, charge scheme, row
    counts, and source array digest under schema
    ``"mlx-atomistic.covalent-mlmm-strip.v1"``.

    Args:
        prepared: Validated prepared system (periodic with PME, periodic cutoff,
            or non-periodic).
        active_indices: Nonempty, unique, in-range global atom indices forming
            the active region in model order.
        allowed_elements: Optional collection of element symbols accepted by the
            active-region model. When supplied, every active atom and the
            ``link_element`` (when cut bonds exist) must belong to this set.
        expected_charge: Optional expected integer net charge of the active
            region before charge shifting.
        link_scale: Placement factor ``g`` in ``(0, 1)`` along each cut bond
            ``(q1, m1)``. Accepts a uniform float (default ``0.723``), ``None``
            or ``"auto"`` to look up ``(Q1_element, M1_element)`` in
            `DEFAULT_LINK_SCALE_FACTORS`, or a per-bond mapping keyed by
            ``(q1, m1)``.
        link_element: Element symbol for capping link atoms. Defaults to ``"H"``.
        charge_scheme: Boundary charge treatment, ``"shift"`` (default) or
            ``"none"``.
        charge_tolerance: Maximum allowed absolute deviation between the sum of
            active-region charges and ``expected_charge``.

    Returns:
        A new validated `PreparedSystem`. The input is not modified.

    Raises:
        SoluteStripError: If any boundary invariant, charge policy, force-term
            check, element check, or link-scale argument fails validation.
    """

    prepared.validate()
    active = _validated_selection(prepared, active_indices, label="active_indices")
    _require_covalent_supported_terms(prepared)

    if not isinstance(charge_scheme, str) or charge_scheme not in CHARGE_SCHEMES:
        msg = f"charge_scheme must be one of {CHARGE_SCHEMES}, got {charge_scheme!r}"
        raise SoluteStripError(msg)
    if (
        isinstance(charge_tolerance, (bool, np.bool_))
        or not isinstance(charge_tolerance, (int, float, np.number))
        or not np.isfinite(float(charge_tolerance))
        or float(charge_tolerance) < 0.0
    ):
        msg = f"charge_tolerance must be finite and non-negative, got {charge_tolerance!r}"
        raise SoluteStripError(msg)
    tol = float(charge_tolerance)

    try:
        normalized_link_element = _normalize_element_symbol(link_element)
    except ValueError as err:
        raise SoluteStripError(str(err)) from err

    symbols = np.asarray(prepared.symbols)
    active_set = set(active.tolist())
    active_order = {int(atom): idx for idx, atom in enumerate(active.tolist())}
    bonds_arr = _covalent_edges(prepared)
    adj = _bond_adjacency(prepared.atom_count, bonds_arr)
    cut_bonds = _detect_cut_bonds(bonds_arr, active_set, active_order)

    _require_covalent_elements(
        symbols,
        active,
        allowed_elements,
        link_element=normalized_link_element,
        has_links=bool(cut_bonds),
    )
    _require_unrepartitioned_active_masses(prepared, active)

    m2_by_cut = _validate_covalent_boundaries(
        cut_bonds,
        adj=adj,
        symbols=symbols,
        active_set=active_set,
        charge_scheme=charge_scheme,
    )
    scales_by_cut = _resolve_link_scales(
        cut_bonds,
        symbols=symbols,
        link_scale=link_scale,
        link_element=normalized_link_element,
    )

    charges_orig = np.asarray(prepared.charges, dtype=np.float64)
    if not np.all(np.isfinite(charges_orig)):
        raise SoluteStripError("system charges must be finite")
    active_charge = float(np.sum(charges_orig[active], dtype=np.float64))
    checked_expected_charge: int | None = None
    if expected_charge is not None:
        if isinstance(expected_charge, (bool, np.bool_)) or not isinstance(
            expected_charge, (int, np.integer)
        ):
            msg = f"expected_charge must be an integer, got {expected_charge!r}"
            raise SoluteStripError(msg)
        checked_expected_charge = int(expected_charge)
        if abs(active_charge - float(checked_expected_charge)) > tol:
            msg = (
                f"active region charge must be {checked_expected_charge:d} e within "
                f"{tol:g} e, got {active_charge:.6g} e"
            )
            raise SoluteStripError(msg)

    m1_set = {m1 for _, m1 in cut_bonds}
    m2_set = {m2 for neighbors in m2_by_cut.values() for m2 in neighbors}
    charges_new = charges_orig.copy()
    link_records: list[dict[str, Any]] = []
    for q1, m1 in cut_bonds:
        m2_list = m2_by_cut[(q1, m1)]
        orig_q_m1 = float(charges_orig[m1])
        if charge_scheme == "shift":
            charges_new[m1] = 0.0
            share = orig_q_m1 / float(len(m2_list))
            for m2 in m2_list:
                charges_new[m2] += share
        link_records.append(
            {
                "q1": int(q1),
                "m1": int(m1),
                "m2_indices": [int(m2) for m2 in m2_list],
                "scale": float(scales_by_cut[(q1, m1)]),
                "link_element": normalized_link_element,
                "original_m1_charge": orig_q_m1,
            }
        )

    has_pme = np.asarray(prepared.pme_real_cutoff).size == 1
    real_cutoff: float | None = None
    active_max_pair_distance: float | None = None
    if has_pme:
        box_lengths = _orthorhombic_lengths(prepared)
        real_cutoff = float(np.asarray(prepared.pme_real_cutoff)[0])
        _require_system_charge_policy_for_charges(prepared, charges_new)
        if active.size >= 2:
            active_pos = np.asarray(prepared.positions, dtype=np.float64)[active]
            delta = active_pos[:, None, :] - active_pos[None, :, :]
            delta -= np.round(delta / box_lengths[None, None, :]) * box_lengths[None, None, :]
            dists = np.linalg.norm(delta, axis=-1)
            active_max_pair_distance = float(np.max(dists))
            if active_max_pair_distance >= real_cutoff:
                coord_unit = str(
                    prepared.metadata.units.get("coordinates")
                    or prepared.metadata.units.get("length")
                    or "angstrom"
                )
                warnings.warn(
                    f"active region diameter ({active_max_pair_distance:.2f} {coord_unit}) "
                    f"reaches or exceeds pme_real_cutoff ({real_cutoff:.2f} {coord_unit}), "
                    "which can introduce a direct-space exclusion cutoff discontinuity for "
                    "distant active pairs",
                    UserWarning,
                    stacklevel=2,
                )

    inside_rows: dict[str, np.ndarray] = {}
    boundary_rows: dict[str, np.ndarray] = {}
    for name in (*_REMOVED_TERMS, "nonbonded_exception_pairs"):
        inside, boundary = _partition_rows(getattr(prepared, name), active)
        inside_rows[name] = inside
        boundary_rows[name] = boundary

    active_bonds = bonds_arr[np.isin(bonds_arr, active).all(axis=1)]

    updates: dict[str, Any] = {}
    if charge_scheme == "shift" and cut_bonds:
        updates["charges"] = charges_new
    for name, parameters in _REMOVED_TERMS.items():
        keep = ~inside_rows[name]
        for array_name in (name, *parameters):
            updates[array_name] = np.asarray(getattr(prepared, array_name))[keep].copy()
    if updates["charmm_cmap_terms"].shape[0] == 0:
        updates["charmm_cmap_grids"] = np.empty((0, 0, 0), dtype=np.float32)

    updates.update(
        _covalent_excluded_exceptions(
            prepared,
            active,
            inside_rows["nonbonded_exception_pairs"],
            bonds=bonds_arr,
            charges_orig=charges_orig,
            charges_new=charges_new,
            charge_scheme=charge_scheme,
            m1_set=m1_set,
            modified_atoms=m1_set | m2_set,
        )
    )
    restraint_mask = np.asarray(prepared.restraint_mask, dtype=bool).copy()
    restraint_mask[active] = False
    updates["restraint_mask"] = restraint_mask

    record = {
        "schema": COVALENT_STRIP_SCHEMA,
        "active_indices": active.tolist(),
        "active_bonds": active_bonds.tolist(),
        "link_bonds": link_records,
        "charge_scheme": charge_scheme,
        "active_charge": active_charge,
        "expected_charge": checked_expected_charge,
        "removed_rows": {name: int(inside_rows[name].sum()) for name in _REMOVED_TERMS},
        "preserved_boundary_rows": {
            name: int(boundary_rows[name].sum())
            for name in (*_REMOVED_TERMS, "nonbonded_exception_pairs")
        },
        "source_active_exception_rows": int(inside_rows["nonbonded_exception_pairs"].sum()),
        "excluded_active_pairs": int(active.size * (active.size - 1) // 2),
        "real_cutoff": real_cutoff,
        "source_arrays_sha256": _arrays_sha256(prepared),
    }
    stripped = replace(
        prepared,
        metadata=_covalent_stripped_metadata(prepared, updates, record),
        **updates,
    )
    stripped.validate()
    return stripped


def build_covalent_mlmm_system(
    prepared: PreparedSystem,
    active_indices: Sequence[int] | np.ndarray,
    active_term: object,
    *,
    allowed_elements: Collection[str] | None = None,
    expected_charge: int | None = None,
    link_scale: float | str | Mapping[tuple[int, int], float] | None = 0.723,
    link_element: str = "H",
    charge_scheme: str = "shift",
    charge_tolerance: float = SOLUTE_CHARGE_TOLERANCE,
    restraint_k: float = 0.0,
    require_production: bool = False,
    constraint_max_iterations: int = 20,
    energy_scale: float | None = None,
    length_scale: float | None = None,
    name: str = "covalent_mlmm",
) -> CovalentMLMMSystem:
    """Strip an active region and build a ready-to-run hybrid ML/MM system.

    Works for both covalently embedded active sites (with link atoms) and
    whole-molecule active sites (without link atoms), including heavy and
    transition-metal elements when paired with `PETForceTerm` and
    `PET_ELEMENT_SYMBOLS`.

    Args:
        prepared: Validated prepared system.
        active_indices: Global atom indices of the active region in model order.
        active_term: Active-plus-link force term (for example `PETForceTerm`,
            `AceFFForceTerm`, `MLIPForceTerm`, or `QCForceTerm`) or callable
            ``(qm_positions, atomic_numbers) -> (energy, forces)``.
        allowed_elements: Optional collection of element symbols accepted by
            ``active_term``.
        expected_charge: Optional expected integer net charge of the active
            region before charge shifting.
        link_scale: Placement factor along each cut bond ``(q1, m1)``.
        link_element: Element symbol for capping link atoms. Defaults to ``"H"``.
        charge_scheme: Boundary charge treatment, ``"shift"`` or ``"none"``.
        charge_tolerance: Maximum allowed absolute deviation between the sum of
            active-region charges and ``expected_charge``.
        restraint_k: Optional harmonic position restraint stiffness forwarded to
            `build_mlx_simulation_bundle`.
        require_production: Whether to enforce production compatibility checks
            when constructing the classical bundle.
        constraint_max_iterations: Maximum constraint solver iterations
            forwarded to `build_mlx_simulation_bundle`.
        energy_scale: Optional explicit energy scale override for
            `CovalentMLMMForceTerm`.
        length_scale: Optional explicit length scale override for
            `CovalentMLMMForceTerm`.
        name: Energy component label for the ML/MM force term.

    Returns:
        `CovalentMLMMSystem` containing the stripped prepared system, `MMSystem`,
        classical force terms, `CovalentMLMMForceTerm`, combined ``force_terms``,
        constraints, and physical units.

    Raises:
        SoluteStripError: If active-region stripping fails validation.
        TypeError: If ``active_term`` has an unsupported interface.
        ValueError: If ``active_term`` disagrees with the active-plus-link
            cluster or classical bundle construction fails.
    """

    stripped = strip_covalent_active_region(
        prepared,
        active_indices,
        allowed_elements=allowed_elements,
        expected_charge=expected_charge,
        link_scale=link_scale,
        link_element=link_element,
        charge_scheme=charge_scheme,
        charge_tolerance=charge_tolerance,
    )
    mlmm_term = CovalentMLMMForceTerm.from_prepared(
        stripped,
        active_term,
        energy_scale=energy_scale,
        length_scale=length_scale,
        name=name,
    )
    bundle = build_mlx_simulation_bundle(
        stripped,
        restraint_k=restraint_k,
        require_production=require_production,
        constraint_max_iterations=constraint_max_iterations,
    )
    classical_terms = tuple(bundle.force_terms)
    return CovalentMLMMSystem(
        stripped_prepared=stripped,
        system=bundle.system,
        classical_force_terms=classical_terms,
        mlmm_force_term=mlmm_term,
        force_terms=(*classical_terms, mlmm_term),
        constraints=bundle.constraints,
        unit_system=bundle.unit_system,
    )


def _validated_selection(
    prepared: PreparedSystem,
    solute_indices: Sequence[int] | np.ndarray,
    *,
    label: str = "solute_indices",
) -> np.ndarray:
    solute = np.asarray(solute_indices)
    if (
        solute.ndim != 1
        or solute.size == 0
        or not np.issubdtype(solute.dtype, np.integer)
        or np.any((solute < 0) | (solute >= prepared.atom_count))
        or np.unique(solute).size != solute.size
    ):
        msg = f"{label} must be nonempty, unique, in-range integer atom indices"
        raise SoluteStripError(msg)
    return solute.astype(np.int64)


def _require_covalent_supported_terms(prepared: PreparedSystem) -> None:
    report = prepared.metadata.compatibility_report
    problems = [
        f"{key}={report[key]}"
        for key in ("unsupported_terms", "rejected_terms", "blockers")
        if report.get(key)
    ]
    declared = {
        *report.get("supported_terms_normalized", ()),
        *report.get("required_terms_normalized", ()),
    }
    problems.extend(f"force term {term}" for term in sorted(declared - _COVALENT_ALLOWED_TERMS))
    problems.extend(
        f"array {name}"
        for name in _COVALENT_REJECTED_ARRAYS
        if np.asarray(getattr(prepared, name)).size
    )
    if problems:
        msg = "cannot strip covalent active region in a system with " + ", ".join(problems)
        raise SoluteStripError(msg)


def _require_covalent_elements(
    symbols: np.ndarray,
    active: np.ndarray,
    allowed_elements: Collection[str] | None,
    *,
    link_element: str,
    has_links: bool,
) -> None:
    normalized_active: set[str] = set()
    for raw in symbols[active]:
        try:
            normalized_active.add(_normalize_element_symbol(str(raw)))
        except ValueError as err:
            raise SoluteStripError(str(err)) from err
    if allowed_elements is None:
        return
    allowed: set[str] = set()
    for item in allowed_elements:
        try:
            allowed.add(_normalize_element_symbol(item))
        except ValueError as err:
            raise SoluteStripError(str(err)) from err
    unsupported = sorted(normalized_active - allowed)
    if unsupported:
        msg = f"the active-region model does not support elements {unsupported}"
        raise SoluteStripError(msg)
    if has_links and link_element not in allowed:
        msg = f"the active-region model does not support link_element {link_element!r}"
        raise SoluteStripError(msg)


def _require_unrepartitioned_active_masses(
    prepared: PreparedSystem,
    active: np.ndarray,
) -> None:
    original_masses = np.asarray(prepared.hmr_original_masses)
    if original_masses.size and not np.allclose(
        original_masses[active],
        np.asarray(prepared.masses)[active],
        rtol=0.0,
        atol=1.0e-6,
    ):
        raise SoluteStripError("active region hydrogen masses were repartitioned")


_COVALENT_BOND_TOLERANCE_A = 0.3
_MIN_XH_EQUILIBRIUM_LENGTH_A = 0.5
_XH_DUPLICATE_LENGTH_ATOL_A = 1.0e-3


def _strict_covalent_edges(
    prepared: PreparedSystem,
    *,
    symbols: Sequence[str],
    to_angstrom: float,
) -> np.ndarray:
    """Recover covalent edges in bounded NumPy buffers with strict X-H checks."""
    from mlx_atomistic.prep.builder._chemistry import COVALENT_RADII

    n_atoms = prepared.atom_count
    sym_list = list(symbols)
    is_h = np.asarray([sym == "H" for sym in sym_list], dtype=bool)
    radii = np.asarray([COVALENT_RADII.get(sym, np.nan) for sym in sym_list], dtype=np.float64)
    r_h = COVALENT_RADII["H"]
    hh_limit = 2.0 * r_h + _COVALENT_BOND_TOLERANCE_A

    bonds_arr = np.asarray(prepared.bonds, dtype=np.int64).reshape((-1, 2))
    constraints_arr = np.asarray(prepared.constraints, dtype=np.int64).reshape((-1, 2))
    angles_arr = np.asarray(prepared.angles, dtype=np.int64).reshape((-1, 3))
    if bonds_arr.size and np.any(bonds_arr[:, 0] == bonds_arr[:, 1]):
        raise ValueError("bonds cannot contain self-edges")
    if constraints_arr.size and np.any(constraints_arr[:, 0] == constraints_arr[:, 1]):
        raise ValueError("constraints cannot contain self-edges")

    bond_lengths_a = np.asarray(prepared.bond_length, dtype=np.float64) * to_angstrom
    constraint_lengths_a = np.asarray(prepared.constraint_distance, dtype=np.float64) * to_angstrom
    if bond_lengths_a.size and not np.all(np.isfinite(bond_lengths_a)):
        raise ValueError("bond_length values must be finite")
    if constraint_lengths_a.size and not np.all(np.isfinite(constraint_lengths_a)):
        raise ValueError("constraint_distance values must be finite")

    if angles_arr.size:
        leg_u = np.concatenate(
            [
                np.minimum(angles_arr[:, 0], angles_arr[:, 1]),
                np.minimum(angles_arr[:, 1], angles_arr[:, 2]),
            ]
        )
        leg_v = np.concatenate(
            [
                np.maximum(angles_arr[:, 0], angles_arr[:, 1]),
                np.maximum(angles_arr[:, 1], angles_arr[:, 2]),
            ]
        )
        leg_keys = np.unique(leg_u * n_atoms + leg_v)
        end_u = np.minimum(angles_arr[:, 0], angles_arr[:, 2])
        end_v = np.maximum(angles_arr[:, 0], angles_arr[:, 2])
        end_keys = np.unique(end_u * n_atoms + end_v)
        only_end_keys = np.setdiff1d(end_keys, leg_keys, assume_unique=True)
    else:
        leg_keys = np.empty((0,), dtype=np.int64)
        only_end_keys = np.empty((0,), dtype=np.int64)

    kept_heavy_keys: list[np.ndarray] = []
    kept_xh_keys: list[np.ndarray] = []
    kept_xh_lengths: list[np.ndarray] = []

    def _check_and_collect(
        pairs: np.ndarray,
        lengths_a: np.ndarray,
        *,
        is_constraint: bool,
        table_name: str,
    ) -> None:
        if pairs.size == 0:
            return
        u = np.minimum(pairs[:, 0], pairs[:, 1])
        v = np.maximum(pairs[:, 0], pairs[:, 1])
        keys = u * n_atoms + v
        hh_mask = is_h[u] & is_h[v]
        if np.any(hh_mask):
            hh_len = lengths_a[hh_mask]
            if np.any(hh_len <= 0.0):
                msg = f"{table_name} contains non-positive H-H equilibrium lengths"
                raise ValueError(msg)
            if np.any(hh_len <= hh_limit):
                msg = (
                    f"{table_name} contains short covalent H-H lengths (<= {hh_limit:.2f} A), "
                    "which conflict with heavy-atom hydrogen parenting"
                )
                raise ValueError(msg)

        xh_mask = is_h[u] ^ is_h[v]
        if np.any(xh_mask):
            xh_u = u[xh_mask]
            xh_v = v[xh_mask]
            xh_len = lengths_a[xh_mask]
            if np.any(xh_len <= 0.0):
                msg = f"{table_name} contains non-positive X-H equilibrium lengths"
                raise ValueError(msg)
            if np.any(xh_len < _MIN_XH_EQUILIBRIUM_LENGTH_A):
                bad = float(np.min(xh_len))
                msg = (
                    f"{table_name} contains X-H equilibrium length {bad:.4g} A below "
                    f"{_MIN_XH_EQUILIBRIUM_LENGTH_A:.2f} A, check coordinate and length units"
                )
                raise ValueError(msg)
            heavy_idx = np.where(is_h[xh_u], xh_v, xh_u)
            heavy_radii = radii[heavy_idx]
            if np.any(np.isnan(heavy_radii)):
                bad_atom = int(heavy_idx[np.flatnonzero(np.isnan(heavy_radii))[0]])
                msg = (
                    f"no covalent radius available to validate X-H bond for element "
                    f"{sym_list[bad_atom]!r} at atom {bad_atom}"
                )
                raise ValueError(msg)
            xh_limit = heavy_radii + r_h + _COVALENT_BOND_TOLERANCE_A
            xh_keys = keys[xh_mask]
            keep_xh = xh_len <= xh_limit
            if is_constraint and only_end_keys.size:
                keep_xh = keep_xh & ~np.isin(xh_keys, only_end_keys)
            if np.any(keep_xh):
                kept_xh_keys.append(xh_keys[keep_xh])
                kept_xh_lengths.append(xh_len[keep_xh])

        heavy_mask = ~(hh_mask | xh_mask)
        if np.any(heavy_mask):
            hu = u[heavy_mask]
            hv = v[heavy_mask]
            hlen = lengths_a[heavy_mask]
            hkeys = keys[heavy_mask]
            hlimit = radii[hu] + radii[hv] + _COVALENT_BOND_TOLERANCE_A
            has_limit = ~np.isnan(hlimit)
            if not is_constraint:
                in_only_ends = (
                    np.isin(hkeys, only_end_keys)
                    if only_end_keys.size
                    else np.zeros(hkeys.shape, dtype=bool)
                )
                drop = in_only_ends & has_limit & (hlen > hlimit)
                kept_heavy_keys.append(hkeys[~drop])
            elif leg_keys.size:
                in_legs = np.isin(hkeys, leg_keys)
                not_only_end = (
                    ~np.isin(hkeys, only_end_keys)
                    if only_end_keys.size
                    else np.ones(hkeys.shape, dtype=bool)
                )
                keep_h = in_legs & not_only_end & has_limit & (hlen > 0.0) & (hlen <= hlimit)
                if np.any(keep_h):
                    kept_heavy_keys.append(hkeys[keep_h])

    _check_and_collect(bonds_arr, bond_lengths_a, is_constraint=False, table_name="bonds")
    _check_and_collect(
        constraints_arr,
        constraint_lengths_a,
        is_constraint=True,
        table_name="constraints",
    )

    all_parts: list[np.ndarray] = []
    if kept_xh_keys:
        merged_xh_keys = np.concatenate(kept_xh_keys)
        merged_xh_len = np.concatenate(kept_xh_lengths)
        order = np.argsort(merged_xh_keys)
        sorted_keys = merged_xh_keys[order]
        sorted_len = merged_xh_len[order]
        same_prev = sorted_keys[1:] == sorted_keys[:-1]
        if np.any(same_prev):
            diff = np.abs(sorted_len[1:] - sorted_len[:-1])
            bad_dup = np.flatnonzero(same_prev & (diff > _XH_DUPLICATE_LENGTH_ATOL_A))
            if bad_dup.size:
                dup_key = int(sorted_keys[bad_dup[0]])
                a_idx, b_idx = divmod(dup_key, n_atoms)
                msg = (
                    f"conflicting X-H equilibrium lengths for atom pair ({a_idx}, {b_idx}): "
                    f"{sorted_len[bad_dup[0]]:.4g} A vs {sorted_len[bad_dup[0] + 1]:.4g} A"
                )
                raise ValueError(msg)
        all_parts.append(sorted_keys)
    if kept_heavy_keys:
        all_parts.extend(kept_heavy_keys)

    if not all_parts:
        return np.empty((0, 2), dtype=np.int64)
    unique_keys = np.unique(np.concatenate(all_parts))
    out_u = unique_keys // n_atoms
    out_v = unique_keys % n_atoms
    return np.stack([out_u, out_v], axis=1).astype(np.int64, copy=False)


def _covalent_edges(
    prepared: PreparedSystem,
    *,
    strict_xh: bool = False,
    symbols: Sequence[str] | None = None,
    to_angstrom: float | None = None,
) -> np.ndarray:
    """Recover bond connectivity separately from the force and constraint rows.

    Some imports put Urey-Bradley springs in the bond force and store X-H
    bonds only as constraints. Use equilibrium lengths, never snapshot
    distances, to distinguish ambiguous rows. A real small-ring bond can
    be the end pair of an angle, so retain short bonds and known angle legs.
    """
    if strict_xh:
        resolved_symbols = prepared.symbols.tolist() if symbols is None else symbols
        if to_angstrom is None:
            units = prepared.metadata.units
            length_unit = units.get("coordinates") or units.get("length") or "angstrom"
            scale = 10.0 if length_unit in {"nanometer", "nm"} else 1.0
        else:
            scale = float(to_angstrom)
        return _strict_covalent_edges(
            prepared,
            symbols=resolved_symbols,
            to_angstrom=scale,
        )

    from mlx_atomistic.prep.builder._chemistry import COVALENT_RADII

    raw_symbols = prepared.symbols.tolist() if symbols is None else list(symbols)
    units = prepared.metadata.units
    length_unit = units.get("coordinates") or units.get("length") or "angstrom"
    scale = (
        (10.0 if length_unit in {"nanometer", "nm"} else 1.0)
        if to_angstrom is None
        else float(to_angstrom)
    )

    def pair(i: int, j: int) -> tuple[int, int]:
        return (i, j) if i < j else (j, i)

    def bond_length_limit(i: int, j: int) -> float | None:
        r1 = COVALENT_RADII.get(raw_symbols[i])
        r2 = COVALENT_RADII.get(raw_symbols[j])
        if r1 is None or r2 is None:
            return None
        return r1 + r2 + _COVALENT_BOND_TOLERANCE_A

    legs = set()
    ends = set()
    for i, j, k in prepared.angles.tolist():
        legs.update((pair(i, j), pair(j, k)))
        ends.add(pair(i, k))
    only_ends = ends - legs
    edges: dict[tuple[int, int], None] = {}
    for (i, j), length in zip(prepared.bonds.tolist(), prepared.bond_length, strict=True):
        edge = pair(i, j)
        if edge in only_ends:
            limit = bond_length_limit(i, j)
            if limit is not None and float(length) * scale > limit:
                continue
        edges[edge] = None

    for (i, j), length in zip(
        prepared.constraints.tolist(), prepared.constraint_distance, strict=True
    ):
        edge = pair(i, j)
        if edge in edges or edge in only_ends:
            continue
        # Distance constraints need not be chemical bonds. Use angle legs
        # for constrained heavy pairs and short X-H lengths for rigid waters.
        xh = (raw_symbols[i] == "H") != (raw_symbols[j] == "H")
        if not xh and (edge not in legs or raw_symbols[i] == "H"):
            continue
        limit = bond_length_limit(i, j)
        if limit is not None and 0.0 < float(length) * scale <= limit:
            edges[edge] = None
    return np.asarray(list(edges), dtype=np.int64).reshape((-1, 2))


def _bond_adjacency(atom_count: int, bonds: np.ndarray) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = {idx: set() for idx in range(atom_count)}
    for left, right in bonds.tolist():
        if left == right:
            continue
        adj[left].add(right)
        adj[right].add(left)
    return adj


def _detect_cut_bonds(
    bonds: np.ndarray,
    active_set: set[int],
    active_order: dict[int, int],
) -> list[tuple[int, int]]:
    seen: set[tuple[int, int]] = set()
    cuts: list[tuple[int, int]] = []
    for left, right in bonds.tolist():
        left_in = left in active_set
        right_in = right in active_set
        if left_in == right_in:
            continue
        pair = (left, right) if left_in else (right, left)
        if pair not in seen:
            seen.add(pair)
            cuts.append(pair)
    cuts.sort(key=lambda item: (active_order[item[0]], item[1]))
    return cuts


def _breaks_small_ring(adj: dict[int, set[int]], q1: int, m1: int) -> int | None:
    """Return 3 or 4 if cutting edge ``(q1, m1)`` breaks a 3- or 4-membered ring."""

    q1_neighbors = adj[q1] - {m1}
    m1_neighbors = adj[m1] - {q1}
    if q1_neighbors & m1_neighbors:
        return 3
    for u in q1_neighbors:
        if (adj[u] - {q1, m1}) & m1_neighbors:
            return 4
    return None


def _validate_covalent_boundaries(
    cut_bonds: list[tuple[int, int]],
    *,
    adj: dict[int, set[int]],
    symbols: np.ndarray,
    active_set: set[int],
    charge_scheme: str,
) -> dict[tuple[int, int], list[int]]:
    m1_to_q1s: dict[int, list[int]] = {}
    for q1, m1 in cut_bonds:
        m1_to_q1s.setdefault(m1, []).append(q1)
    for m1, q1s in m1_to_q1s.items():
        if len(q1s) > 1:
            msg = f"boundary MM atom {m1} is bonded to multiple active atoms {sorted(q1s)}"
            raise SoluteStripError(msg)

    m1_set = set(m1_to_q1s)
    m2_by_cut: dict[tuple[int, int], list[int]] = {}
    for q1, m1 in cut_bonds:
        try:
            q1_sym = _normalize_element_symbol(str(symbols[q1]))
            m1_sym = _normalize_element_symbol(str(symbols[m1]))
        except ValueError as err:
            raise SoluteStripError(str(err)) from err
        if m1_sym == "H":
            msg = f"cannot cut covalent bond ({q1}, {m1}) to hydrogen atom {m1}"
            raise SoluteStripError(msg)
        if q1_sym == "H":
            msg = f"cannot cut covalent bond ({q1}, {m1}) from active hydrogen atom {q1}"
            raise SoluteStripError(msg)
        ring_size = _breaks_small_ring(adj, q1, m1)
        if ring_size is not None:
            msg = f"cutting bond ({q1}, {m1}) breaks a {ring_size}-membered ring"
            raise SoluteStripError(msg)
        if not (adj[q1] & active_set):
            msg = (
                f"cutting bond ({q1}, {m1}) leaves active atom {q1} as a disconnected "
                "dangling single atom"
            )
            raise SoluteStripError(msg)
        env_neighbors = sorted(nb for nb in adj[m1] if nb not in active_set)
        if not env_neighbors:
            msg = (
                f"boundary MM atom {m1} in cut bond ({q1}, {m1}) has no environment "
                "neighbor m2"
            )
            raise SoluteStripError(msg)
        m2_neighbors = [nb for nb in env_neighbors if nb not in m1_set]
        if charge_scheme == "shift" and not m2_neighbors:
            msg = (
                f"boundary MM atom {m1} in cut bond ({q1}, {m1}) has no non-boundary "
                "environment neighbor m2 to receive shifted charge"
            )
            raise SoluteStripError(msg)
        m2_by_cut[(q1, m1)] = m2_neighbors
    return m2_by_cut


def _validate_link_scale_value(value: object, *, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        msg = f"{label} must be a real number in (0, 1), got {value!r}"
        raise SoluteStripError(msg)
    scale = float(value)
    if not np.isfinite(scale) or not (0.0 < scale < 1.0):
        msg = f"{label} must lie strictly in (0, 1), got {scale:g}"
        raise SoluteStripError(msg)
    return scale


def _resolve_link_scales(
    cut_bonds: list[tuple[int, int]],
    *,
    symbols: np.ndarray,
    link_scale: float | str | Mapping[tuple[int, int], float] | None,
    link_element: str,
) -> dict[tuple[int, int], float]:
    if link_scale is None or (isinstance(link_scale, str) and link_scale.strip().lower() == "auto"):
        if cut_bonds and link_element != "H":
            msg = (
                f"automatic link_scale lookup only supports link_element='H', "
                f"got {link_element!r}"
            )
            raise SoluteStripError(msg)
        resolved: dict[tuple[int, int], float] = {}
        for q1, m1 in cut_bonds:
            pair_key = (
                _normalize_element_symbol(str(symbols[q1])),
                _normalize_element_symbol(str(symbols[m1])),
            )
            if pair_key not in DEFAULT_LINK_SCALE_FACTORS:
                msg = (
                    f"no default link scale factor for element pair {pair_key} on cut bond "
                    f"({q1}, {m1}), pass an explicit link_scale"
                )
                raise SoluteStripError(msg)
            resolved[(q1, m1)] = DEFAULT_LINK_SCALE_FACTORS[pair_key]
        return resolved

    if isinstance(link_scale, Mapping):
        normalized_map: dict[tuple[int, int], float] = {}
        for key, raw_value in link_scale.items():
            if not isinstance(key, tuple) or len(key) != 2:
                msg = f"link_scale mapping keys must be (q1, m1) integer pairs, got {key!r}"
                raise SoluteStripError(msg)
            left, right = key
            if (
                isinstance(left, (bool, np.bool_))
                or isinstance(right, (bool, np.bool_))
                or not isinstance(left, (int, np.integer))
                or not isinstance(right, (int, np.integer))
            ):
                msg = f"link_scale mapping keys must be integer pairs, got {key!r}"
                raise SoluteStripError(msg)
            normalized_map[(int(left), int(right))] = _validate_link_scale_value(
                raw_value, label=f"link_scale[{key!r}]"
            )
        resolved = {}
        used_keys: set[tuple[int, int]] = set()
        for q1, m1 in cut_bonds:
            if (q1, m1) in normalized_map:
                resolved[(q1, m1)] = normalized_map[(q1, m1)]
                used_keys.add((q1, m1))
            elif (m1, q1) in normalized_map:
                resolved[(q1, m1)] = normalized_map[(m1, q1)]
                used_keys.add((m1, q1))
            else:
                msg = f"link_scale mapping is missing cut bond ({q1}, {m1})"
                raise SoluteStripError(msg)
        unused = sorted(set(normalized_map) - used_keys)
        if unused:
            msg = f"link_scale mapping contains keys that are not cut bonds: {unused}"
            raise SoluteStripError(msg)
        return resolved

    uniform = _validate_link_scale_value(link_scale, label="link_scale")
    return {cut: uniform for cut in cut_bonds}


def _partition_rows(indices: np.ndarray, active: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks for purely-active rows and boundary cross-term rows."""

    arr = np.asarray(indices)
    member = np.isin(arr, active)
    inside = np.all(member, axis=1)
    boundary = np.any(member, axis=1) & ~inside
    return inside, boundary


def _require_system_charge_policy_for_charges(
    prepared: PreparedSystem,
    charges: np.ndarray,
) -> None:
    if not np.all(np.isfinite(charges)):
        raise SoluteStripError("system charges must be finite")
    net_charge = float(np.sum(charges, dtype=np.float64))
    tolerance = (
        float(np.asarray(prepared.pme_charge_tolerance, dtype=np.float64)[0])
        if np.asarray(prepared.pme_charge_tolerance).size == 1
        else SOLUTE_CHARGE_TOLERANCE
    )
    policy = (
        str(np.asarray(prepared.pme_background_policy)[0])
        if np.asarray(prepared.pme_background_policy).size == 1
        else "reject_non_neutral"
    )
    if abs(net_charge) > tolerance and policy != "uniform_neutralizing_plasma":
        msg = (
            f"total system charge is {net_charge:.6g} e, which exceeds PME tolerance "
            f"{tolerance:g} e under background_policy={policy!r}"
        )
        raise SoluteStripError(msg)


def _bond_graph_14_pairs(bonds: np.ndarray, atom_count: int) -> set[tuple[int, int]]:
    """Return canonical pairs separated by exactly three covalent bonds."""

    adj: list[set[int]] = [set() for _ in range(atom_count)]
    pairs_12: set[tuple[int, int]] = set()
    for a_raw, b_raw in np.asarray(bonds, dtype=np.int64).reshape((-1, 2)).tolist():
        a, b = int(a_raw), int(b_raw)
        if a == b:
            continue
        adj[a].add(b)
        adj[b].add(a)
        pairs_12.add((min(a, b), max(a, b)))

    pairs_13: set[tuple[int, int]] = set()
    for center in range(atom_count):
        nbrs = sorted(adj[center])
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                pair = (nbrs[i], nbrs[j])
                if pair not in pairs_12:
                    pairs_13.add(pair)

    pairs_14: set[tuple[int, int]] = set()
    for u, v in pairs_12:
        for nu in adj[u]:
            if nu == v:
                continue
            for nv in adj[v]:
                if nv in (u, nu):
                    continue
                pair = (min(nu, nv), max(nu, nv))
                if pair not in pairs_12 and pair not in pairs_13:
                    pairs_14.add(pair)
    return pairs_14


def _covalent_excluded_exceptions(
    prepared: PreparedSystem,
    active: np.ndarray,
    inside_exceptions: np.ndarray,
    *,
    bonds: np.ndarray,
    charges_orig: np.ndarray,
    charges_new: np.ndarray,
    charge_scheme: str,
    m1_set: set[int],
    modified_atoms: set[int],
) -> dict[str, np.ndarray]:
    """Replace active-active exceptions with zero rows and preserve boundary rows."""

    keep = ~inside_exceptions
    all_pairs = np.sort(
        np.asarray(prepared.nonbonded_exception_pairs, dtype=np.int32).reshape((-1, 2)),
        axis=1,
    )
    all_cp = np.asarray(prepared.nonbonded_exception_charge_product, dtype=np.float64)
    kept_pairs = all_pairs[keep]
    kept_cp_f64 = all_cp[keep].copy()
    if charge_scheme == "shift" and modified_atoms and kept_pairs.shape[0] > 0:
        pairs_14 = _bond_graph_14_pairs(bonds, prepared.atom_count)
        inferred_coulomb14scale: float | None = None
        ambiguous_coulomb14scale = False
        for row_idx, (a, b) in enumerate(all_pairs.tolist()):
            if (a, b) not in pairs_14:
                continue
            old_cp = float(all_cp[row_idx])
            old_prod = float(charges_orig[a] * charges_orig[b])
            if old_cp != 0.0 and abs(old_prod) > 1.0e-12:
                scale = old_cp / old_prod
                if inferred_coulomb14scale is None:
                    inferred_coulomb14scale = scale
                elif not np.isclose(scale, inferred_coulomb14scale, rtol=1.0e-4, atol=1.0e-5):
                    ambiguous_coulomb14scale = True

        for row_idx, (a, b) in enumerate(kept_pairs.tolist()):
            if a not in modified_atoms and b not in modified_atoms:
                continue
            if a in m1_set or b in m1_set:
                kept_cp_f64[row_idx] = 0.0
                continue
            old_cp = float(kept_cp_f64[row_idx])
            old_prod = float(charges_orig[a] * charges_orig[b])
            new_prod = float(charges_new[a] * charges_new[b])
            if old_cp != 0.0 and abs(old_prod) > 1.0e-12:
                kept_cp_f64[row_idx] = old_cp * (new_prod / old_prod)
            elif (a, b) in pairs_14 and abs(old_prod) <= 1.0e-12:
                if ambiguous_coulomb14scale:
                    msg = (
                        "cannot unambiguously infer coulomb14scale for zero-charge M2 "
                        f"1-4 exception pair ({a}, {b}) across heterogeneous 1-4 scales"
                    )
                    raise SoluteStripError(msg)
                if inferred_coulomb14scale is not None:
                    kept_cp_f64[row_idx] = inferred_coulomb14scale * new_prod
    kept_cp = kept_cp_f64.astype(np.float32)

    ordered = np.sort(active)
    left, right = np.triu_indices(ordered.size, k=1)
    if left.size > 0:
        active_pairs = np.stack((ordered[left], ordered[right]), axis=1).astype(np.int32)
    else:
        active_pairs = np.empty((0, 2), dtype=np.int32)

    pairs = np.concatenate((kept_pairs, active_pairs), axis=0).astype(np.int32)
    zeros = np.zeros((active_pairs.shape[0],), dtype=np.float32)
    sigma = np.concatenate(
        (np.asarray(prepared.nonbonded_exception_sigma, dtype=np.float32)[keep], zeros)
    )
    epsilon = np.concatenate(
        (np.asarray(prepared.nonbonded_exception_epsilon, dtype=np.float32)[keep], zeros)
    )
    charge_product = np.concatenate((kept_cp, zeros))

    if pairs.shape[0] > 0:
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        pairs = pairs[order]
        charge_product = charge_product[order]
        sigma = sigma[order]
        epsilon = epsilon[order]

    return {
        "nonbonded_exception_pairs": pairs,
        "nonbonded_exception_charge_product": charge_product,
        "nonbonded_exception_sigma": sigma,
        "nonbonded_exception_epsilon": epsilon,
    }


def _covalent_stripped_metadata(
    prepared: PreparedSystem,
    updates: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    """Update compatibility metadata and record covalent ML/MM stripping provenance."""

    arrays = {
        field.name: updates.get(field.name, getattr(prepared, field.name))
        for field in fields(prepared)
        if field.name != "metadata"
    }
    counts = normalize_compatibility_report({}, arrays=arrays)["array_term_counts"]
    report = dict(prepared.metadata.compatibility_report)
    record["source_term_counts"] = dict(report.get("term_counts", {}))
    for stale in ("term_counts", "term_counts_normalized", "array_term_counts", "term_details"):
        report.pop(stale, None)
    report["term_counts"] = counts
    extra_terms = (
        {"nonbonded_exception"}
        if np.asarray(updates["nonbonded_exception_pairs"]).shape[0] > 0
        else set()
    )
    for key in ("supported_terms", "required_terms"):
        remaining = {
            term
            for term in report[f"{key}_normalized"]
            if term not in _COUNTED_TERMS or term in counts
        }
        report[key] = sorted(remaining | extra_terms)
    return replace(
        prepared.metadata,
        compatibility_report=report,
        protocol_metadata={**prepared.metadata.protocol_metadata, "covalent_mlmm": record},
        warnings=[
            *prepared.metadata.warnings,
            "Active-region internal terms were removed. Add a CovalentMLMMForceTerm "
            "before running MD.",
        ],
    )


def _require_supported_terms(prepared: PreparedSystem) -> None:
    report = prepared.metadata.compatibility_report
    problems = [
        f"{key}={report[key]}"
        for key in ("unsupported_terms", "rejected_terms", "blockers")
        if report.get(key)
    ]
    declared = {
        *report.get("supported_terms_normalized", ()),
        *report.get("required_terms_normalized", ()),
    }
    problems.extend(f"force term {term}" for term in sorted(declared - _ALLOWED_TERMS))
    problems.extend(
        f"array {name}" for name in _REJECTED_ARRAYS if np.asarray(getattr(prepared, name)).size
    )
    if problems:
        msg = "cannot strip a system with " + ", ".join(problems)
        raise SoluteStripError(msg)
    if np.asarray(prepared.pme_real_cutoff).size != 1:
        msg = "configure PME before stripping the solute"
        raise SoluteStripError(msg)


def _require_model_ready_solute(
    prepared: PreparedSystem,
    solute: np.ndarray,
    allowed_elements: Collection[str],
    *,
    expected_charge: int = 0,
) -> None:
    normalized_solute: set[str] = set()
    for raw in np.asarray(prepared.symbols)[solute]:
        try:
            normalized_solute.add(_normalize_element_symbol(str(raw)))
        except ValueError as err:
            raise SoluteStripError(str(err)) from err
    allowed: set[str] = set()
    for item in allowed_elements:
        try:
            allowed.add(_normalize_element_symbol(item))
        except ValueError as err:
            raise SoluteStripError(str(err)) from err
    unsupported = sorted(normalized_solute - allowed)
    if unsupported:
        msg = f"the learned model does not support solute elements {unsupported}"
        raise SoluteStripError(msg)
    solute_charges = np.asarray(prepared.charges, dtype=np.float64)[solute]
    charge = float(np.sum(solute_charges, dtype=np.float64))
    if (
        not np.all(np.isfinite(solute_charges))
        or not abs(charge - float(expected_charge)) <= SOLUTE_CHARGE_TOLERANCE
    ):
        if expected_charge == 0:
            msg = f"solute charge must be zero, got {charge:.6g} e"
        else:
            msg = f"solute charge must be {expected_charge:d} e, got {charge:.6g} e"
        raise SoluteStripError(msg)
    original_masses = np.asarray(prepared.hmr_original_masses)
    if original_masses.size and not np.allclose(
        original_masses[solute], np.asarray(prepared.masses)[solute], rtol=0.0, atol=1.0e-6
    ):
        msg = "solute hydrogen masses were repartitioned"
        raise SoluteStripError(msg)


def _require_system_charge_policy(prepared: PreparedSystem) -> None:
    charges = np.asarray(prepared.charges, dtype=np.float64)
    if not np.all(np.isfinite(charges)):
        raise SoluteStripError("system charges must be finite")
    net_charge = float(np.sum(charges, dtype=np.float64))
    tolerance = (
        float(np.asarray(prepared.pme_charge_tolerance, dtype=np.float64)[0])
        if np.asarray(prepared.pme_charge_tolerance).size == 1
        else SOLUTE_CHARGE_TOLERANCE
    )
    policy = (
        str(np.asarray(prepared.pme_background_policy)[0])
        if np.asarray(prepared.pme_background_policy).size == 1
        else "reject_non_neutral"
    )
    if abs(net_charge) > tolerance and policy != "uniform_neutralizing_plasma":
        msg = (
            f"total system charge is {net_charge:.6g} e, which exceeds PME tolerance "
            f"{tolerance:g} e under background_policy={policy!r}"
        )
        raise SoluteStripError(msg)


def _solute_rows(name: str, indices: np.ndarray, solute: np.ndarray) -> np.ndarray:
    """Mark rows made only of solute atoms and reject rows that mix both regions."""

    member = np.isin(np.asarray(indices), solute)
    inside = np.all(member, axis=1)
    mixed = np.flatnonzero(np.any(member, axis=1) & ~inside)
    if mixed.size:
        row = np.asarray(indices)[mixed[0]].tolist()
        msg = f"{name} row {int(mixed[0])} {row} mixes solute and environment atoms"
        raise SoluteStripError(msg)
    return inside


def _require_one_molecule(
    prepared: PreparedSystem, solute: np.ndarray, solute_bonds: np.ndarray
) -> None:
    _bond_tree(solute, solute_bonds)
    molecule_ids = np.asarray(prepared.molecule_ids)
    if molecule_ids.size == 0:
        return
    whole = np.flatnonzero(molecule_ids == molecule_ids[solute[0]])
    if not np.array_equal(whole, np.sort(solute)):
        msg = (
            f"solute must be one complete molecule, but molecule "
            f"{int(molecule_ids[solute[0]])} has {whole.size} atoms and the selection has "
            f"{solute.size}"
        )
        raise SoluteStripError(msg)


def _orthorhombic_lengths(prepared: PreparedSystem) -> np.ndarray:
    lengths = np.asarray(prepared.cell_lengths, dtype=np.float64)
    matrix = np.asarray(prepared.cell_matrix, dtype=np.float64)
    if lengths.size != 3 or (
        matrix.size and np.any(np.abs(matrix - np.diag(np.diag(matrix))) > 1.0e-5)
    ):
        msg = "stripping a solute requires an orthorhombic periodic cell"
        raise SoluteStripError(msg)
    return lengths


def _excluded_solute_exceptions(
    prepared: PreparedSystem, solute: np.ndarray, solute_rows: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Replace solute exception rows with one zero row for every solute pair."""

    keep = ~solute_rows["nonbonded_exception_pairs"]
    ordered = np.sort(solute)
    left, right = np.triu_indices(ordered.size, k=1)
    solute_pairs = np.stack((ordered[left], ordered[right]), axis=1)
    kept = np.sort(np.asarray(prepared.nonbonded_exception_pairs)[keep], axis=1)
    pairs = np.concatenate((kept, solute_pairs)).astype(np.int32)
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    updates = {"nonbonded_exception_pairs": pairs[order]}
    for name in _EXCEPTION_PARAMETERS:
        values = np.asarray(getattr(prepared, name), dtype=np.float32)[keep]
        zeros = np.zeros((solute_pairs.shape[0],), dtype=np.float32)
        updates[name] = np.concatenate((values, zeros))[order]
    return updates


def _stripped_metadata(
    prepared: PreparedSystem, updates: dict[str, Any], record: dict[str, Any]
) -> Any:
    """Describe the remaining force field and keep the source counts as provenance."""

    arrays = {
        field.name: updates.get(field.name, getattr(prepared, field.name))
        for field in fields(prepared)
        if field.name != "metadata"
    }
    counts = normalize_compatibility_report({}, arrays=arrays)["array_term_counts"]
    report = dict(prepared.metadata.compatibility_report)
    record["source_term_counts"] = dict(report.get("term_counts", {}))
    for stale in ("term_counts", "term_counts_normalized", "array_term_counts", "term_details"):
        report.pop(stale, None)
    report["term_counts"] = counts
    for key in ("supported_terms", "required_terms"):
        remaining = {
            term
            for term in report[f"{key}_normalized"]
            if term not in _COUNTED_TERMS or term in counts
        }
        report[key] = sorted(remaining | {"nonbonded_exception"})
    return replace(
        prepared.metadata,
        compatibility_report=report,
        protocol_metadata={**prepared.metadata.protocol_metadata, "mlmm": record},
        warnings=[
            *prepared.metadata.warnings,
            "Solute internal terms were removed. Add a learned solute energy before running MD.",
        ],
    )


def _arrays_sha256(prepared: PreparedSystem) -> str:
    """Digest every numerical and label array of the source system."""

    digest = hashlib.sha256()
    for field in fields(prepared):
        if field.name == "metadata":
            continue
        array = np.asarray(getattr(prepared, field.name))
        if array.dtype.kind in "OUS":
            payload = "\0".join(str(item) for item in array.ravel()).encode()
        else:
            payload = np.ascontiguousarray(array).tobytes()
        digest.update(f"{field.name}|{array.dtype.kind}|{array.shape}|".encode())
        digest.update(payload)
    return digest.hexdigest()


__all__ = [
    "ACEFF2_ELEMENT_SYMBOLS",
    "CHARGE_SCHEMES",
    "COVALENT_STRIP_SCHEMA",
    "DEFAULT_LINK_SCALE_FACTORS",
    "PET_ELEMENT_SYMBOLS",
    "SOLUTE_CHARGE_TOLERANCE",
    "STRIP_SCHEMA",
    "CovalentMLMMSystem",
    "SoluteGeometryError",
    "SoluteStripError",
    "build_covalent_mlmm_system",
    "require_solute_within_cutoff",
    "strip_covalent_active_region",
    "strip_solute_internal_terms",
]
