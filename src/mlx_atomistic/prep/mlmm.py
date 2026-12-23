"""Remove a solute's classical internal energy so that a learned model can supply it."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Sequence
from dataclasses import fields, replace
from typing import Any

import numpy as np

from mlx_atomistic.compatibility import normalize_compatibility_report
from mlx_atomistic.mlmm import (
    STRIP_SCHEMA,
    SoluteGeometryError,
    _bond_tree,
    _validate_total_charge,
    require_solute_within_cutoff,
)
from mlx_atomistic.prep.schema import PreparedSystem

ACEFF2_ELEMENT_SYMBOLS = frozenset(
    {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}
)
SOLUTE_CHARGE_TOLERANCE = 1.0e-4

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
# Optional arrays that carry solute energy this transform does not account for.
_REJECTED_ARRAYS = (
    "nonbonded_pairs",
    "gbsa_radius",
    "gbsa_scale",
    "nbfix_pairs",
    "nbfix_type_pairs",
    "virtual_site_parent_atoms",
)


class SoluteStripError(ValueError):
    """Raised when a solute's classical internal energy cannot be removed exactly."""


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


def _validated_selection(
    prepared: PreparedSystem, solute_indices: Sequence[int] | np.ndarray
) -> np.ndarray:
    solute = np.asarray(solute_indices)
    if (
        solute.ndim != 1
        or solute.size == 0
        or not np.issubdtype(solute.dtype, np.integer)
        or np.any((solute < 0) | (solute >= prepared.atom_count))
        or np.unique(solute).size != solute.size
    ):
        msg = "solute_indices must be nonempty, unique, in-range integer atom indices"
        raise SoluteStripError(msg)
    return solute.astype(np.int64)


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
    symbols = {str(symbol) for symbol in np.asarray(prepared.symbols)[solute]}
    unsupported = sorted(symbols - set(allowed_elements))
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
    "SOLUTE_CHARGE_TOLERANCE",
    "STRIP_SCHEMA",
    "SoluteGeometryError",
    "SoluteStripError",
    "require_solute_within_cutoff",
    "strip_solute_internal_terms",
]
