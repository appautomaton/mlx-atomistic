"""Native GROMACS topology and coordinate import for the supported subset."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mlx_atomistic.prep._errors import ImportErrorCategory, TopologyImportError
from mlx_atomistic.prep._parsing import (
    is_finite_float32,
    parse_fortran_float,
    parse_gro_numeric_tail,
    read_text_lines,
)
from mlx_atomistic.prep.schema import (
    ARTIFACT_VERSION,
    PreparedSystem,
    PreparedSystemMetadata,
    empty_indices,
)
from mlx_atomistic.prep.topology_import import (
    _ELEMENT_SYMBOLS,
    _coordinate_name_conflict,
    _coordinate_name_warnings,
    _hydrogen_bond_constraints,
    _infer_symbol,
    _ion_mask_from_residues,
    _ligand_mask_from_residues,
    _lipid_mask_from_residues,
    _molecule_ids_from_connectivity,
    _normalize_pair,
    _term_counts,
    _water_mask_from_residues,
)

NM_TO_ANGSTROM = 10.0
GROMACS_SUPPORTED_SECTIONS = frozenset(
    {
        "defaults",
        "atomtypes",
        "moleculetype",
        "atoms",
        "bonds",
        "angles",
        "dihedrals",
        "pairs",
        "exclusions",
        "system",
        "molecules",
    }
)
GROMACS_VIRTUAL_SITE_MARKERS = frozenset(
    {"DUM", "DUMMY", "EP", "LP", "LP1", "LP2", "M", "MW", "VS"}
)
_DIRECTIVE_HEADER_RE = re.compile(r"\[\s*([A-Za-z0-9_]+)\s*\]")
# Atom, shell, and the two spellings of a virtual site. Only atoms can be imported.
_GROMACS_PARTICLE_TYPES = frozenset({"A", "S", "V", "D"})
_INTEGER_TOKEN_RE = re.compile(r"[+-]?\d+")
_GROMACS_CPP_DIRECTIVES = frozenset(
    {"include", "define", "undef", "ifdef", "ifndef", "if", "elif", "else", "endif"}
)


@dataclass(frozen=True)
class GromacsDefaults:
    nbfunc: int
    combination_rule: int
    gen_pairs: bool
    fudge_lj: float
    fudge_qq: float


@dataclass(frozen=True)
class GromacsAtomType:
    name: str
    mass: float
    charge: float
    sigma: float
    epsilon: float
    atomic_number: int | None = None
    particle_type: str = "A"


@dataclass(frozen=True)
class GromacsAtom:
    index: int
    atom_type: str
    residue_id: int
    residue_name: str
    atom_name: str
    charge_group: int
    charge: float
    mass: float
    line_number: int | None = None


@dataclass(frozen=True)
class GromacsBond:
    i: int
    j: int
    k: float
    length: float


@dataclass(frozen=True)
class GromacsAngle:
    i: int
    j: int
    k: int
    force_constant: float
    theta: float


@dataclass(frozen=True)
class GromacsPeriodicDihedral:
    i: int
    j: int
    k: int
    m: int
    force_constant: float
    periodicity: float
    phase: float


@dataclass(frozen=True)
class GromacsRBDihedral:
    i: int
    j: int
    k: int
    m: int
    coefficients: tuple[float, float, float, float, float, float]


@dataclass
class GromacsMoleculeType:
    name: str
    nrexcl: int
    header_line: int | None = None
    atoms: list[GromacsAtom] = field(default_factory=list)
    bonds: list[GromacsBond] = field(default_factory=list)
    angles: list[GromacsAngle] = field(default_factory=list)
    dihedrals: list[GromacsPeriodicDihedral] = field(default_factory=list)
    rb_dihedrals: list[GromacsRBDihedral] = field(default_factory=list)
    pairs: set[tuple[int, int]] = field(default_factory=set)
    exclusions: set[tuple[int, int]] = field(default_factory=set)


@dataclass(frozen=True)
class GromacsTopology:
    defaults: GromacsDefaults
    atomtypes: Mapping[str, GromacsAtomType]
    molecule_types: Mapping[str, GromacsMoleculeType]
    molecules: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class GromacsSection:
    name: str
    header_line: int
    lines: tuple[tuple[int, str], ...]


def _format_section_label(section: str | None) -> str | None:
    if section is None:
        return None
    if section.startswith("["):
        return section
    return f"[ {section} ]"


def _gromacs_top_error(
    *,
    legacy_blocker: str,
    detail: str,
    code: str | None = None,
    category: ImportErrorCategory | None = None,
    path: Path | None = None,
    line_number: int | None = None,
    section: str | None = None,
) -> TopologyImportError:
    return TopologyImportError(
        code=code,
        category=category,
        path=path,
        line_number=line_number,
        section=_format_section_label(section),
        label="GROMACS topology file",
        detail=detail,
        legacy_blocker=legacy_blocker,
    )


def _gromacs_gro_error(
    *,
    legacy_blocker: str,
    detail: str,
    code: str | None = None,
    category: ImportErrorCategory | None = None,
    path: Path | None = None,
    line_number: int | None = None,
) -> TopologyImportError:
    return TopologyImportError(
        code=code,
        category=category,
        path=path,
        line_number=line_number,
        label="GROMACS coordinate file",
        detail=detail,
        legacy_blocker=legacy_blocker,
    )


def _resolve_gromacs_gro_path(
    gro_path: str | Path | None,
    coords_path: str | Path | None,
) -> Path:
    if gro_path is None and coords_path is None:
        raise _gromacs_gro_error(
            code="gromacs_missing_coordinates",
            category="missing_input",
            detail="provide either gro_path or coords_path",
            legacy_blocker="unsupported_terms:gromacs_malformed_gro",
        )
    if gro_path is not None and coords_path is not None and Path(gro_path) != Path(coords_path):
        raise _gromacs_gro_error(
            code="gromacs_conflicting_coordinates",
            category="malformed_input",
            detail=f"conflicting gro_path={str(gro_path)!r} and coords_path={str(coords_path)!r}",
            legacy_blocker="unsupported_terms:gromacs_malformed_gro",
        )
    selected = gro_path if gro_path is not None else coords_path
    assert selected is not None
    return Path(selected)


def import_gromacs_top_gro(
    *,
    top_path: str | Path,
    gro_path: str | Path | None = None,
    coords_path: str | Path | None = None,
) -> PreparedSystem:
    """Import a supported GROMACS `.top` plus `.gro` coordinate pair."""

    resolved_top = Path(top_path)
    resolved_gro = _resolve_gromacs_gro_path(gro_path, coords_path)
    topology = _read_gromacs_topology(resolved_top)
    positions, velocities, coordinate_names, cell_lengths, cell_matrix = _read_gromacs_gro(
        resolved_gro
    )
    expanded = _expand_gromacs_topology(topology, path=resolved_top)
    atom_count = int(expanded["positions_atom_count"])
    if positions.shape != (atom_count, 3):
        raise _gromacs_gro_error(
            code="gromacs_coordinate_atom_count_mismatch",
            category="malformed_input",
            path=resolved_gro,
            line_number=2,
            detail=(
                "coordinate atom count does not match GROMACS topology: "
                f"gro={positions.shape[0]}, topology={atom_count}"
            ),
            legacy_blocker="unsupported_terms:gromacs_malformed_gro",
        )
    if velocities.size == 0:
        velocities = np.zeros_like(positions, dtype=np.float32)

    symbols = np.asarray(
        [
            _infer_symbol(
                atom_name,
                atom_type,
                mass=float(mass),
                atomic_number=atomic_number,
            )
            for atom_name, atom_type, mass, atomic_number in zip(
                expanded["atom_names"],
                expanded["atom_types"],
                expanded["masses"],
                expanded["atomic_numbers"],
                strict=True,
            )
        ],
        dtype=str,
    )
    hydrogen_count = int(np.count_nonzero(np.char.upper(symbols.astype(str)) == "H"))
    if hydrogen_count == 0:
        raise _gromacs_top_error(
            code="gromacs_missing_hydrogens",
            category="malformed_input",
            path=resolved_top,
            detail="production GROMACS import found no hydrogens",
            legacy_blocker="unsupported_terms:gromacs_malformed_topology",
        )

    residue_names = np.asarray(expanded["residue_names"], dtype=str)
    renamed_atom_count, name_conflict = _coordinate_name_conflict(
        coordinate_names,
        atom_names=expanded["atom_names"],
        atom_types=expanded["atom_types"],
        symbols=symbols,
        masses=expanded["masses"],
        charges=expanded["charges"],
        residue_names=residue_names,
        residue_ids=expanded["residue_ids"],
        chain_ids=expanded["chain_ids"],
        bonds=expanded["bonds"],
    )
    if name_conflict is not None:
        raise _gromacs_gro_error(
            code="gromacs_coordinate_atom_order_mismatch",
            category="malformed_input",
            path=resolved_gro,
            detail=name_conflict,
            legacy_blocker="unsupported_terms:gromacs_malformed_gro",
        )
    ligand_mask = _ligand_mask_from_residues(residue_names)
    water_mask = _water_mask_from_residues(residue_names)
    ion_mask = _ion_mask_from_residues(residue_names)
    lipid_mask = _lipid_mask_from_residues(residue_names)
    receptor_mask = ~(ligand_mask | water_mask | ion_mask | lipid_mask)
    constraints, constraint_distance = _hydrogen_bond_constraints(
        expanded["bonds"],
        symbols=symbols,
        bond_lengths=expanded["bond_length"],
    )
    molecule_ids = _molecule_ids_from_connectivity(
        atom_count,
        bonds=expanded["bonds"],
        constraints=constraints,
        virtual_site_parent_atoms=empty_indices(4),
    )
    molecule_count = int(np.max(molecule_ids)) + 1

    supported_terms = ["nonbonded_lj_coulomb"]
    if expanded["bonds"].shape[0]:
        supported_terms.append("harmonic_bond")
    if expanded["angles"].shape[0]:
        supported_terms.append("harmonic_angle")
    if expanded["dihedrals"].shape[0]:
        supported_terms.append("periodic_dihedral")
    if expanded["rb_dihedrals"].shape[0]:
        supported_terms.append("rb_dihedral")
    if expanded["nonbonded_exception_pairs"].shape[0]:
        supported_terms.append("nonbonded_exception")
    if constraints.shape[0]:
        supported_terms.append("distance_constraint")

    term_counts = _term_counts(
        bonds=expanded["bonds"],
        angles=expanded["angles"],
        dihedrals=expanded["dihedrals"],
        impropers=empty_indices(4),
        constraints=constraints,
        nonbonded_exception_pairs=expanded["nonbonded_exception_pairs"],
    )
    term_counts.update(
        {
            "rb_dihedrals": int(expanded["rb_dihedrals"].shape[0]),
            "gromacs_molecule_types": len(topology.molecule_types),
            "gromacs_molecule_instances": int(expanded["molecule_instance_count"]),
            "gromacs_pair_exceptions": int(expanded["gromacs_pair_exception_count"]),
            "gromacs_exclusions": int(expanded["gromacs_exclusion_count"]),
        }
    )
    term_details = {
        "nonbonded_exception": {
            "source": "GROMACS nrexcl graph exclusions, [ exclusions ], and [ pairs ]",
            "fudge_lj": topology.defaults.fudge_lj,
            "fudge_qq": topology.defaults.fudge_qq,
            "gen_pairs": topology.defaults.gen_pairs,
        },
        "rb_dihedral": {
            "source": "GROMACS [ dihedrals ] function type 3",
            "angle_convention": "cos(phi - pi), direct coefficient mapping",
        },
    }

    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        source={
            "kind": "gromacs",
            "parser": "native_gromacs_top_gro",
            "top_path": str(resolved_top),
            "gro_path": str(resolved_gro),
        },
        selections={
            "atom_count": atom_count,
            "hydrogen_count": hydrogen_count,
            "ligand_atom_count": int(np.count_nonzero(ligand_mask)),
            "water_atom_count": int(np.count_nonzero(water_mask)),
            "ion_atom_count": int(np.count_nonzero(ion_mask)),
            "lipid_atom_count": int(np.count_nonzero(lipid_mask)),
            "system_charge": float(np.sum(expanded["charges"])),
            "molecule_count": molecule_count,
        },
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="gromacs_top_gro_native",
        compatibility_report={
            "engine": "mlx_atomistic",
            "parser": "native_gromacs_top_gro",
            "production_force_field": True,
            "hydrogens_present": True,
            "hydrogen_count": hydrogen_count,
            "water_present": bool(np.any(water_mask)),
            "ions_present": bool(np.any(ion_mask)),
            "lipids_present": bool(np.any(lipid_mask)),
            "periodic_box_present": bool(cell_lengths.shape == (3,)),
            "supported_terms": supported_terms,
            "required_terms": list(supported_terms),
            "unsupported_terms": [],
            "rejected_terms": [],
            "rejection_reasons": {},
            "rejected_term_details": {},
            "term_details": term_details,
            "parameter_counts_match_topology": True,
            "molecule_count": molecule_count,
            "term_counts": term_counts,
            "force_field_provenance": "native GROMACS .top/.gro import",
        },
        warnings=[
            "Imported with the native GROMACS parser for the declared supported subset. "
            "Preprocessing and unsupported directives are rejected.",
            *_coordinate_name_warnings(renamed_atom_count),
        ],
    )
    prepared = PreparedSystem(
        metadata=metadata,
        symbols=symbols,
        atom_names=np.asarray(expanded["atom_names"], dtype=str),
        atom_types=np.asarray(expanded["atom_types"], dtype=str),
        residue_names=residue_names,
        residue_ids=np.asarray(expanded["residue_ids"], dtype=np.int32),
        chain_ids=np.asarray(expanded["chain_ids"], dtype=str),
        positions=positions.astype(np.float32),
        velocities=velocities.astype(np.float32),
        masses=expanded["masses"],
        charges=expanded["charges"],
        sigma=expanded["sigma"],
        epsilon=expanded["epsilon"],
        bonds=expanded["bonds"],
        bond_k=expanded["bond_k"],
        bond_length=expanded["bond_length"],
        angles=expanded["angles"],
        angle_k=expanded["angle_k"],
        angle_theta=expanded["angle_theta"],
        dihedrals=expanded["dihedrals"],
        dihedral_k=expanded["dihedral_k"],
        dihedral_periodicity=expanded["dihedral_periodicity"],
        dihedral_phase=expanded["dihedral_phase"],
        nonbonded_pairs=empty_indices(2),
        ligand_mask=ligand_mask,
        receptor_mask=receptor_mask,
        restraint_mask=receptor_mask & ~ligand_mask,
        reference_positions=positions.astype(np.float32).copy(),
        cell_lengths=cell_lengths.astype(np.float32),
        cell_matrix=cell_matrix.astype(np.float32),
        rb_dihedrals=expanded["rb_dihedrals"],
        rb_c0=expanded["rb_c0"],
        rb_c1=expanded["rb_c1"],
        rb_c2=expanded["rb_c2"],
        rb_c3=expanded["rb_c3"],
        rb_c4=expanded["rb_c4"],
        rb_c5=expanded["rb_c5"],
        constraints=constraints,
        constraint_distance=constraint_distance,
        water_mask=water_mask,
        ion_mask=ion_mask,
        lipid_mask=lipid_mask,
        impropers=empty_indices(4),
        improper_k=np.asarray([], dtype=np.float32),
        improper_periodicity=np.asarray([], dtype=np.float32),
        improper_phase=np.asarray([], dtype=np.float32),
        nonbonded_exception_pairs=expanded["nonbonded_exception_pairs"],
        nonbonded_exception_charge_product=expanded["nonbonded_exception_charge_product"],
        nonbonded_exception_sigma=expanded["nonbonded_exception_sigma"],
        nonbonded_exception_epsilon=expanded["nonbonded_exception_epsilon"],
        molecule_ids=molecule_ids,
    )
    try:
        prepared.validate()
    except ValueError as exc:
        raise TopologyImportError(
            code="gromacs_schema_validation",
            category="schema_validation",
            path=resolved_top,
            label="Invalid GROMACS prepared system",
            detail=str(exc),
            legacy_blocker="unsupported_terms:gromacs_malformed_topology",
        ) from exc
    return prepared


def _read_gromacs_topology(path: Path) -> GromacsTopology:
    sections = _gromacs_sections(path)
    defaults: GromacsDefaults | None = None
    atomtypes: dict[str, GromacsAtomType] = {}
    molecule_types: dict[str, GromacsMoleculeType] = {}
    molecule_records: list[tuple[int, str, int]] = []
    current_molecule: GromacsMoleculeType | None = None

    for section in sections:
        if section.name == "defaults":
            if defaults is not None:
                raise _gromacs_top_error(
                    code="gromacs_duplicate_defaults",
                    legacy_blocker="unsupported_terms:gromacs_duplicate_defaults",
                    detail="duplicate [ defaults ] section",
                    path=path,
                    line_number=section.header_line,
                    section=section.name,
                )
            defaults = _parse_gromacs_defaults(section, path=path)
        elif section.name == "atomtypes":
            parsed_atomtypes = _parse_gromacs_atomtypes(
                section,
                path=path,
                existing_atomtypes=atomtypes,
            )
            atomtypes.update(parsed_atomtypes)
        elif section.name == "moleculetype":
            current_molecule, mol_line = _parse_gromacs_moleculetype(section, path=path)
            if current_molecule.name in molecule_types:
                raise _gromacs_top_error(
                    code="gromacs_duplicate_moleculetype",
                    legacy_blocker=(
                        f"unsupported_terms:gromacs_duplicate_moleculetype:{current_molecule.name}"
                    ),
                    detail=f"duplicate moleculetype {current_molecule.name!r}",
                    path=path,
                    line_number=mol_line,
                    section=section.name,
                )
            molecule_types[current_molecule.name] = current_molecule
        elif section.name == "atoms":
            mol = _require_gromacs_molecule_context(current_molecule, section, path=path)
            mol.atoms.extend(
                _parse_gromacs_atoms(
                    section,
                    atomtypes,
                    path=path,
                    start_index=len(mol.atoms),
                )
            )
        elif section.name == "bonds":
            mol = _require_gromacs_molecule_context(current_molecule, section, path=path)
            mol.bonds.extend(_parse_gromacs_bonds(section, mol, path=path))
        elif section.name == "angles":
            mol = _require_gromacs_molecule_context(current_molecule, section, path=path)
            mol.angles.extend(_parse_gromacs_angles(section, mol, path=path))
        elif section.name == "dihedrals":
            mol = _require_gromacs_molecule_context(current_molecule, section, path=path)
            periodic, rb = _parse_gromacs_dihedrals(section, mol, path=path)
            mol.dihedrals.extend(periodic)
            mol.rb_dihedrals.extend(rb)
        elif section.name == "pairs":
            mol = _require_gromacs_molecule_context(current_molecule, section, path=path)
            mol.pairs.update(_parse_gromacs_pairs(section, mol, path=path))
        elif section.name == "exclusions":
            mol = _require_gromacs_molecule_context(current_molecule, section, path=path)
            mol.exclusions.update(_parse_gromacs_exclusions(section, mol, path=path))
        elif section.name == "molecules":
            molecule_records.extend(_parse_gromacs_molecules(section, path=path))
        elif section.name == "system":
            continue
        else:  # pragma: no cover - _gromacs_sections rejects unsupported sections.
            raise _gromacs_top_error(
                code=f"gromacs_directive_{section.name}",
                legacy_blocker=f"unsupported_terms:gromacs_directive_{section.name}",
                detail=f"unsupported directive [ {section.name} ]",
                path=path,
                line_number=section.header_line,
                section=section.name,
            )

    if defaults is None:
        raise _gromacs_top_error(
            code="gromacs_missing_defaults",
            legacy_blocker="unsupported_terms:gromacs_missing_defaults",
            detail="missing required [ defaults ] section",
            path=path,
        )
    if not atomtypes:
        raise _gromacs_top_error(
            code="gromacs_missing_atomtypes",
            legacy_blocker="unsupported_terms:gromacs_missing_atomtypes",
            detail="missing required [ atomtypes ] definitions",
            path=path,
        )
    if not molecule_types:
        raise _gromacs_top_error(
            code="gromacs_missing_moleculetype",
            legacy_blocker="unsupported_terms:gromacs_missing_moleculetype",
            detail="missing required [ moleculetype ] definitions",
            path=path,
        )
    if not molecule_records:
        raise _gromacs_top_error(
            code="gromacs_missing_molecules",
            legacy_blocker="unsupported_terms:gromacs_missing_molecules",
            detail="missing required [ molecules ] records",
            path=path,
        )
    molecules: list[tuple[str, int]] = []
    for line_number, molecule_name, count in molecule_records:
        if molecule_name not in molecule_types:
            raise _gromacs_top_error(
                code="gromacs_missing_moleculetype",
                legacy_blocker=(f"unsupported_terms:gromacs_missing_moleculetype:{molecule_name}"),
                detail=f"undefined moleculetype {molecule_name!r} referenced in [ molecules ]",
                path=path,
                line_number=line_number,
                section="molecules",
            )
        molecules.append((molecule_name, count))
    for molecule in molecule_types.values():
        _validate_gromacs_molecule_type(molecule, atomtypes, defaults, path=path)
    return GromacsTopology(
        defaults=defaults,
        atomtypes=atomtypes,
        molecule_types=molecule_types,
        molecules=tuple(molecules),
    )


def _iter_gromacs_logical_lines(raw_lines: list[str]) -> list[tuple[int, str]]:
    logical_lines: list[tuple[int, str]] = []
    idx = 0
    total = len(raw_lines)
    while idx < total:
        start_line = idx + 1
        line = _strip_gromacs_comment(raw_lines[idx])
        idx += 1
        while line.endswith("\\"):
            prefix = line[:-1].rstrip()
            if idx >= total:
                line = prefix
                break
            continuation = _strip_gromacs_comment(raw_lines[idx])
            idx += 1
            line = f"{prefix} {continuation}".strip() if prefix else continuation
        if line:
            logical_lines.append((start_line, line))
    return logical_lines


def _gromacs_sections(path: Path) -> tuple[GromacsSection, ...]:
    raw_lines = read_text_lines(
        path,
        label="GROMACS topology file",
        code="gromacs_missing_file",
        legacy_blocker="unsupported_terms:gromacs_malformed_topology",
    )
    sections: list[GromacsSection] = []
    current_name: str | None = None
    current_header_line = 1
    current_lines: list[tuple[int, str]] = []
    for line_number, line in _iter_gromacs_logical_lines(raw_lines):
        directive_match = _DIRECTIVE_HEADER_RE.fullmatch(line)
        if directive_match is not None:
            if current_name is not None:
                sections.append(
                    GromacsSection(current_name, current_header_line, tuple(current_lines))
                )
            current_name = directive_match.group(1).lower()
            current_header_line = line_number
            current_lines = []
            if current_name not in GROMACS_SUPPORTED_SECTIONS:
                raise _gromacs_top_error(
                    code=f"gromacs_directive_{current_name}",
                    legacy_blocker=f"unsupported_terms:gromacs_directive_{current_name}",
                    detail=f"unsupported GROMACS directive [ {current_name} ]",
                    path=path,
                    line_number=line_number,
                    section=current_name,
                )
            continue
        if line.startswith("#"):
            tokens = line[1:].split(maxsplit=1)
            directive = tokens[0].lower() if tokens else "preprocessor"
            if current_name != "system" or directive in _GROMACS_CPP_DIRECTIVES:
                raise _gromacs_top_error(
                    code=f"gromacs_preprocessor_directive:{directive}",
                    legacy_blocker=f"unsupported_terms:gromacs_preprocessor_directive:{directive}",
                    detail=f"unexpanded preprocessor directive #{directive}",
                    path=path,
                    line_number=line_number,
                    section=current_name,
                )
        if current_name == "system":
            current_lines.append((line_number, line))
            continue
        if line.startswith("["):
            raise _gromacs_top_error(
                code="gromacs_malformed_directive",
                legacy_blocker="unsupported_terms:gromacs_malformed_directive",
                detail=f"malformed directive header {line!r}",
                path=path,
                line_number=line_number,
                section=current_name,
            )
        if current_name is None:
            raise _gromacs_top_error(
                code="gromacs_record_outside_section",
                legacy_blocker="unsupported_terms:gromacs_record_outside_section",
                detail="topology record appears outside any section directive",
                path=path,
                line_number=line_number,
            )
        current_lines.append((line_number, line))
    if current_name is not None:
        sections.append(GromacsSection(current_name, current_header_line, tuple(current_lines)))
    return tuple(sections)


def _strip_gromacs_comment(line: str) -> str:
    return line.split(";", maxsplit=1)[0].strip()


def _parse_gromacs_defaults(section: GromacsSection, *, path: Path) -> GromacsDefaults:
    rows = _gromacs_data_rows(section)
    if len(rows) != 1:
        line_number = rows[1][0] if len(rows) > 1 else section.header_line
        raise _gromacs_top_error(
            code="gromacs_malformed_defaults",
            legacy_blocker="unsupported_terms:gromacs_malformed_defaults",
            detail=f"expected exactly 1 [ defaults ] row, got {len(rows)}",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    line_number, fields = rows[0]
    if len(fields) not in {3, 5}:
        raise _gromacs_top_error(
            code="gromacs_malformed_defaults",
            legacy_blocker="unsupported_terms:gromacs_malformed_defaults",
            detail=f"expected 3 or 5 columns in [ defaults ], got {len(fields)}",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    nbfunc = _gromacs_int(
        fields[0],
        "unsupported_terms:gromacs_malformed_defaults",
        path=path,
        line_number=line_number,
        section=section.name,
    )
    combination_rule = _gromacs_int(
        fields[1],
        "unsupported_terms:gromacs_malformed_defaults",
        path=path,
        line_number=line_number,
        section=section.name,
    )
    gen_pairs_token = fields[2].lower()
    if nbfunc != 1:
        raise _gromacs_top_error(
            code=f"gromacs_nonbonded_function_{nbfunc}",
            legacy_blocker=f"unsupported_terms:gromacs_nonbonded_function_{nbfunc}",
            detail=f"unsupported nonbonded function {nbfunc}",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    if combination_rule != 2:
        raise _gromacs_top_error(
            code=f"gromacs_combination_rule_{combination_rule}",
            legacy_blocker=f"unsupported_terms:gromacs_combination_rule_{combination_rule}",
            detail=f"unsupported LJ combination rule {combination_rule}",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    if gen_pairs_token not in {"yes", "no"}:
        raise _gromacs_top_error(
            code="gromacs_malformed_defaults",
            legacy_blocker="unsupported_terms:gromacs_malformed_defaults",
            detail=f"gen-pairs must be 'yes' or 'no', got {fields[2]!r}",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    if len(fields) == 5:
        fudge_lj = _gromacs_float(
            fields[3],
            "unsupported_terms:gromacs_malformed_defaults",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        fudge_qq = _gromacs_float(
            fields[4],
            "unsupported_terms:gromacs_malformed_defaults",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    else:
        fudge_lj = 1.0
        fudge_qq = 1.0
    if fudge_lj < 0.0 or fudge_qq < 0.0:
        raise _gromacs_top_error(
            code="gromacs_malformed_defaults",
            legacy_blocker="unsupported_terms:gromacs_malformed_defaults",
            detail="fudgeLJ and fudgeQQ must be non-negative",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    return GromacsDefaults(
        nbfunc=nbfunc,
        combination_rule=combination_rule,
        gen_pairs=gen_pairs_token == "yes",
        fudge_lj=fudge_lj,
        fudge_qq=fudge_qq,
    )


def _parse_gromacs_atomtypes(
    section: GromacsSection,
    *,
    path: Path,
    existing_atomtypes: Mapping[str, GromacsAtomType] | None = None,
) -> dict[str, GromacsAtomType]:
    atomtypes: dict[str, GromacsAtomType] = {}
    prior = existing_atomtypes or {}
    for line_number, fields in _gromacs_data_rows(section):
        if len(fields) < 6:
            raise _gromacs_top_error(
                code="gromacs_malformed_atomtypes",
                legacy_blocker="unsupported_terms:gromacs_malformed_atomtypes",
                detail=f"expected at least 6 columns in [ atomtypes ], got {len(fields)}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        atom_type = fields[0]
        particle_type = fields[-3].upper()
        if particle_type not in _GROMACS_PARTICLE_TYPES:
            raise _gromacs_top_error(
                code="gromacs_malformed_atomtypes",
                legacy_blocker="unsupported_terms:gromacs_malformed_atomtypes",
                detail=f"unknown particle type {particle_type!r} for atomtype {atom_type!r}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        mass = _gromacs_float(
            fields[-5],
            "unsupported_terms:gromacs_malformed_atomtypes",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        charge = _gromacs_float(
            fields[-4],
            "unsupported_terms:gromacs_malformed_atomtypes",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        sigma = (
            _gromacs_float(
                fields[-2],
                "unsupported_terms:gromacs_malformed_atomtypes",
                path=path,
                line_number=line_number,
                section=section.name,
            )
            * NM_TO_ANGSTROM
        )
        epsilon = _gromacs_float(
            fields[-1],
            "unsupported_terms:gromacs_malformed_atomtypes",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        _validate_gromacs_nonbonded_values(
            mass=mass,
            charge=charge,
            sigma=sigma,
            epsilon=epsilon,
            blocker="unsupported_terms:gromacs_malformed_atomtypes",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        if atom_type in atomtypes or atom_type in prior:
            raise _gromacs_top_error(
                code="gromacs_duplicate_atomtype",
                legacy_blocker=f"unsupported_terms:gromacs_duplicate_atomtype:{atom_type}",
                detail=f"duplicate atomtype definition {atom_type!r}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        atomic_number: int | None = None
        if len(fields) == 8 or (len(fields) == 7 and _INTEGER_TOKEN_RE.fullmatch(fields[1])):
            raw_token = fields[2] if len(fields) == 8 else fields[1]
            parsed_number = _gromacs_int(
                raw_token,
                "unsupported_terms:gromacs_malformed_atomtypes",
                path=path,
                line_number=line_number,
                section=section.name,
            )
            if parsed_number >= len(_ELEMENT_SYMBOLS):
                raise _gromacs_top_error(
                    code="gromacs_malformed_atomtypes",
                    legacy_blocker="unsupported_terms:gromacs_malformed_atomtypes",
                    detail=(
                        f"atomic number {parsed_number} out of supported range "
                        f"[1, {len(_ELEMENT_SYMBOLS) - 1}] for atomtype {atom_type!r}"
                    ),
                    path=path,
                    line_number=line_number,
                    section=section.name,
                )
            atomic_number = parsed_number if parsed_number > 0 else None
        atomtypes[atom_type] = GromacsAtomType(
            name=atom_type,
            mass=mass,
            charge=charge,
            # A type without a well has no LJ interaction, so its zero size is stored as 1 A.
            sigma=sigma if sigma > 0.0 else 1.0,
            epsilon=epsilon,
            atomic_number=atomic_number,
            particle_type=particle_type,
        )
    return atomtypes


def _parse_gromacs_moleculetype(
    section: GromacsSection,
    *,
    path: Path,
) -> tuple[GromacsMoleculeType, int]:
    rows = _gromacs_data_rows(section)
    if len(rows) != 1:
        line_number = rows[1][0] if len(rows) > 1 else section.header_line
        raise _gromacs_top_error(
            code="gromacs_malformed_moleculetype",
            legacy_blocker="unsupported_terms:gromacs_malformed_moleculetype",
            detail=f"expected exactly 1 [ moleculetype ] row, got {len(rows)}",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    line_number, fields = rows[0]
    if len(fields) < 2:
        raise _gromacs_top_error(
            code="gromacs_malformed_moleculetype",
            legacy_blocker="unsupported_terms:gromacs_malformed_moleculetype",
            detail="expected molecule name and nrexcl in [ moleculetype ]",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    nrexcl = _gromacs_int(
        fields[1],
        "unsupported_terms:gromacs_malformed_moleculetype",
        path=path,
        line_number=line_number,
        section=section.name,
    )
    if nrexcl < 0 or nrexcl > 4:
        raise _gromacs_top_error(
            code=f"gromacs_nrexcl_{nrexcl}",
            legacy_blocker=f"unsupported_terms:gromacs_nrexcl_{nrexcl}",
            detail=f"unsupported nrexcl={nrexcl}",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    return (
        GromacsMoleculeType(name=fields[0], nrexcl=nrexcl, header_line=line_number),
        line_number,
    )


def _parse_gromacs_atoms(
    section: GromacsSection,
    atomtypes: Mapping[str, GromacsAtomType],
    *,
    path: Path,
    start_index: int = 0,
) -> list[GromacsAtom]:
    atoms: list[GromacsAtom] = []
    for line_number, fields in _gromacs_data_rows(section):
        if len(fields) > 8:
            raise _gromacs_top_error(
                code="gromacs_atoms_b_state",
                legacy_blocker="unsupported_terms:gromacs_atoms_b_state",
                detail="free-energy B-state columns in [ atoms ] are not supported",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        if len(fields) < 6:
            raise _gromacs_top_error(
                code="gromacs_malformed_atoms",
                legacy_blocker="unsupported_terms:gromacs_malformed_atoms",
                detail=f"expected 6 to 8 columns in [ atoms ], got {len(fields)}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        atom_type = fields[1]
        if atom_type not in atomtypes:
            raise _gromacs_top_error(
                code="gromacs_missing_atomtype",
                legacy_blocker=f"unsupported_terms:gromacs_missing_atomtype:{atom_type}",
                detail=f"atom references undefined atomtype {atom_type!r}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        type_record = atomtypes[atom_type]
        if type_record.particle_type != "A":
            particle_type = type_record.particle_type
            raise _gromacs_top_error(
                code=f"gromacs_particle_type_{particle_type.lower()}",
                legacy_blocker=f"unsupported_terms:gromacs_particle_type_{particle_type.lower()}",
                detail=f"unsupported particle type {particle_type!r} for atomtype {atom_type!r}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        index = (
            _gromacs_int(
                fields[0],
                "unsupported_terms:gromacs_malformed_atoms",
                path=path,
                line_number=line_number,
                section=section.name,
            )
            - 1
        )
        residue_id = _gromacs_int(
            fields[2],
            "unsupported_terms:gromacs_malformed_atoms",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        charge_group = _gromacs_int(
            fields[5],
            "unsupported_terms:gromacs_malformed_atoms",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        charge = (
            _gromacs_float(
                fields[6],
                "unsupported_terms:gromacs_malformed_atoms",
                path=path,
                line_number=line_number,
                section=section.name,
            )
            if len(fields) >= 7
            else type_record.charge
        )
        mass = (
            _gromacs_float(
                fields[7],
                "unsupported_terms:gromacs_malformed_atoms",
                path=path,
                line_number=line_number,
                section=section.name,
            )
            if len(fields) == 8
            else type_record.mass
        )
        expected_index = start_index + len(atoms)
        if index != expected_index or residue_id <= 0 or charge_group < 0:
            raise _gromacs_top_error(
                code="gromacs_malformed_atoms",
                legacy_blocker="unsupported_terms:gromacs_malformed_atoms",
                detail=(f"invalid atom numbering, residue_id={residue_id}, or cgnr={charge_group}"),
                path=path,
                line_number=line_number,
                section=section.name,
            )
        atom_name = fields[4]
        if mass <= 0.0 or atom_name.upper() in GROMACS_VIRTUAL_SITE_MARKERS:
            raise _gromacs_top_error(
                code="gromacs_virtual_sites",
                legacy_blocker="unsupported_terms:gromacs_virtual_sites",
                detail=f"virtual site or non-positive mass on atom {atom_name!r}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        _validate_gromacs_finite(
            "unsupported_terms:gromacs_malformed_atoms",
            charge,
            mass,
            path=path,
            line_number=line_number,
            section=section.name,
        )
        atoms.append(
            GromacsAtom(
                index=index,
                atom_type=atom_type,
                residue_id=residue_id,
                residue_name=fields[3],
                atom_name=atom_name,
                charge_group=charge_group,
                charge=charge,
                mass=mass,
                line_number=line_number,
            )
        )
    return atoms


def _parse_gromacs_bonds(
    section: GromacsSection,
    molecule: GromacsMoleculeType,
    *,
    path: Path,
) -> list[GromacsBond]:
    bonds: list[GromacsBond] = []
    for line_number, fields in _gromacs_data_rows(section):
        if len(fields) != 5:
            raise _gromacs_top_error(
                code="gromacs_malformed_bonds",
                legacy_blocker="unsupported_terms:gromacs_malformed_bonds",
                detail=f"expected 5 columns in [ bonds ], got {len(fields)}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        i = _gromacs_atom_index(
            fields[0],
            molecule,
            "unsupported_terms:gromacs_malformed_bonds",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        j = _gromacs_atom_index(
            fields[1],
            molecule,
            "unsupported_terms:gromacs_malformed_bonds",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        function_type = _gromacs_int(
            fields[2],
            "unsupported_terms:gromacs_malformed_bonds",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        if function_type != 1:
            raise _gromacs_top_error(
                code=f"gromacs_bond_function_{function_type}",
                legacy_blocker=f"unsupported_terms:gromacs_bond_function_{function_type}",
                detail=f"unsupported bond function type {function_type}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        length = (
            _gromacs_float(
                fields[3],
                "unsupported_terms:gromacs_malformed_bonds",
                path=path,
                line_number=line_number,
                section=section.name,
            )
            * NM_TO_ANGSTROM
        )
        force_constant = _gromacs_float(
            fields[4],
            "unsupported_terms:gromacs_malformed_bonds",
            path=path,
            line_number=line_number,
            section=section.name,
        ) / (NM_TO_ANGSTROM * NM_TO_ANGSTROM)
        _validate_gromacs_finite(
            "unsupported_terms:gromacs_malformed_bonds",
            length,
            force_constant,
            path=path,
            line_number=line_number,
            section=section.name,
        )
        if length <= 0.0 or force_constant < 0.0:
            raise _gromacs_top_error(
                code="gromacs_malformed_bonds",
                legacy_blocker="unsupported_terms:gromacs_malformed_bonds",
                detail="bond length must be positive and force constant non-negative",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        bonds.append(GromacsBond(i=i, j=j, k=force_constant, length=length))
    return bonds


def _parse_gromacs_angles(
    section: GromacsSection,
    molecule: GromacsMoleculeType,
    *,
    path: Path,
) -> list[GromacsAngle]:
    angles: list[GromacsAngle] = []
    for line_number, fields in _gromacs_data_rows(section):
        if len(fields) != 6:
            raise _gromacs_top_error(
                code="gromacs_malformed_angles",
                legacy_blocker="unsupported_terms:gromacs_malformed_angles",
                detail=f"expected 6 columns in [ angles ], got {len(fields)}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        i = _gromacs_atom_index(
            fields[0],
            molecule,
            "unsupported_terms:gromacs_malformed_angles",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        j = _gromacs_atom_index(
            fields[1],
            molecule,
            "unsupported_terms:gromacs_malformed_angles",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        k = _gromacs_atom_index(
            fields[2],
            molecule,
            "unsupported_terms:gromacs_malformed_angles",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        function_type = _gromacs_int(
            fields[3],
            "unsupported_terms:gromacs_malformed_angles",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        if function_type != 1:
            raise _gromacs_top_error(
                code=f"gromacs_angle_function_{function_type}",
                legacy_blocker=f"unsupported_terms:gromacs_angle_function_{function_type}",
                detail=f"unsupported angle function type {function_type}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        theta = float(
            np.deg2rad(
                _gromacs_float(
                    fields[4],
                    "unsupported_terms:gromacs_malformed_angles",
                    path=path,
                    line_number=line_number,
                    section=section.name,
                )
            )
        )
        force_constant = _gromacs_float(
            fields[5],
            "unsupported_terms:gromacs_malformed_angles",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        if force_constant < 0.0:
            raise _gromacs_top_error(
                code="gromacs_malformed_angles",
                legacy_blocker="unsupported_terms:gromacs_malformed_angles",
                detail="angle force constant must be non-negative",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        angles.append(
            GromacsAngle(
                i=i,
                j=j,
                k=k,
                force_constant=force_constant,
                theta=theta,
            )
        )
    return angles


def _parse_gromacs_dihedrals(
    section: GromacsSection,
    molecule: GromacsMoleculeType,
    *,
    path: Path,
) -> tuple[list[GromacsPeriodicDihedral], list[GromacsRBDihedral]]:
    periodic: list[GromacsPeriodicDihedral] = []
    rb: list[GromacsRBDihedral] = []
    for line_number, fields in _gromacs_data_rows(section):
        if len(fields) < 5:
            raise _gromacs_top_error(
                code="gromacs_malformed_dihedrals",
                legacy_blocker="unsupported_terms:gromacs_malformed_dihedrals",
                detail=f"expected at least 5 columns in [ dihedrals ], got {len(fields)}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        i = _gromacs_atom_index(
            fields[0],
            molecule,
            "unsupported_terms:gromacs_malformed_dihedrals",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        j = _gromacs_atom_index(
            fields[1],
            molecule,
            "unsupported_terms:gromacs_malformed_dihedrals",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        k = _gromacs_atom_index(
            fields[2],
            molecule,
            "unsupported_terms:gromacs_malformed_dihedrals",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        m = _gromacs_atom_index(
            fields[3],
            molecule,
            "unsupported_terms:gromacs_malformed_dihedrals",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        function_type = _gromacs_int(
            fields[4],
            "unsupported_terms:gromacs_malformed_dihedrals",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        if function_type == 1:
            if len(fields) != 8:
                raise _gromacs_top_error(
                    code="gromacs_malformed_dihedrals",
                    legacy_blocker="unsupported_terms:gromacs_malformed_dihedrals",
                    detail=f"expected 8 columns for periodic dihedral (type 1), got {len(fields)}",
                    path=path,
                    line_number=line_number,
                    section=section.name,
                )
            phase = float(
                np.deg2rad(
                    _gromacs_float(
                        fields[5],
                        "unsupported_terms:gromacs_malformed_dihedrals",
                        path=path,
                        line_number=line_number,
                        section=section.name,
                    )
                )
            )
            force_constant = _gromacs_float(
                fields[6],
                "unsupported_terms:gromacs_malformed_dihedrals",
                path=path,
                line_number=line_number,
                section=section.name,
            )
            periodicity = _gromacs_float(
                fields[7],
                "unsupported_terms:gromacs_malformed_dihedrals",
                path=path,
                line_number=line_number,
                section=section.name,
            )
            # GROMACS convparm.cpp accepts multiplicities within 0.01 of an integer.
            multiplicity = round(periodicity)
            if multiplicity <= 0 or abs(periodicity - multiplicity) > 0.01:
                raise _gromacs_top_error(
                    code="gromacs_malformed_dihedrals",
                    legacy_blocker="unsupported_terms:gromacs_malformed_dihedrals",
                    detail="periodic dihedral multiplicity must be a positive integer",
                    path=path,
                    line_number=line_number,
                    section=section.name,
                )
            periodic.append(
                GromacsPeriodicDihedral(
                    i=i,
                    j=j,
                    k=k,
                    m=m,
                    force_constant=force_constant,
                    periodicity=multiplicity,
                    phase=phase,
                )
            )
            continue
        if function_type == 3:
            if len(fields) != 11:
                raise _gromacs_top_error(
                    code="gromacs_malformed_rb_dihedrals",
                    legacy_blocker="unsupported_terms:gromacs_malformed_rb_dihedrals",
                    detail=f"expected 11 columns for RB dihedral (type 3), got {len(fields)}",
                    path=path,
                    line_number=line_number,
                    section=section.name,
                )
            coefficients = tuple(
                _gromacs_float(
                    value,
                    "unsupported_terms:gromacs_malformed_rb_dihedrals",
                    path=path,
                    line_number=line_number,
                    section=section.name,
                )
                for value in fields[5:11]
            )
            rb.append(
                GromacsRBDihedral(
                    i=i,
                    j=j,
                    k=k,
                    m=m,
                    coefficients=coefficients,  # type: ignore[arg-type]
                )
            )
            continue
        raise _gromacs_top_error(
            code=f"gromacs_dihedral_function_{function_type}",
            legacy_blocker=f"unsupported_terms:gromacs_dihedral_function_{function_type}",
            detail=f"unsupported dihedral function type {function_type}",
            path=path,
            line_number=line_number,
            section=section.name,
        )
    return periodic, rb


def _parse_gromacs_pairs(
    section: GromacsSection,
    molecule: GromacsMoleculeType,
    *,
    path: Path,
) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for line_number, fields in _gromacs_data_rows(section):
        if len(fields) != 3:
            raise _gromacs_top_error(
                code="gromacs_explicit_pair_parameters",
                legacy_blocker="unsupported_terms:gromacs_explicit_pair_parameters",
                detail="explicit 1-4 pair override parameters in [ pairs ] are not supported",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        i = _gromacs_atom_index(
            fields[0],
            molecule,
            "unsupported_terms:gromacs_malformed_pairs",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        j = _gromacs_atom_index(
            fields[1],
            molecule,
            "unsupported_terms:gromacs_malformed_pairs",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        function_type = _gromacs_int(
            fields[2],
            "unsupported_terms:gromacs_malformed_pairs",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        if function_type != 1:
            raise _gromacs_top_error(
                code=f"gromacs_pair_function_{function_type}",
                legacy_blocker=f"unsupported_terms:gromacs_pair_function_{function_type}",
                detail=f"unsupported 1-4 pair function type {function_type}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        pairs.add(_normalize_pair(i, j))
    return pairs


def _parse_gromacs_exclusions(
    section: GromacsSection,
    molecule: GromacsMoleculeType,
    *,
    path: Path,
) -> set[tuple[int, int]]:
    exclusions: set[tuple[int, int]] = set()
    for line_number, fields in _gromacs_data_rows(section):
        if len(fields) < 2:
            raise _gromacs_top_error(
                code="gromacs_malformed_exclusions",
                legacy_blocker="unsupported_terms:gromacs_malformed_exclusions",
                detail="expected at least 2 atom indices in [ exclusions ]",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        i = _gromacs_atom_index(
            fields[0],
            molecule,
            "unsupported_terms:gromacs_malformed_exclusions",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        for token in fields[1:]:
            j = _gromacs_atom_index(
                token,
                molecule,
                "unsupported_terms:gromacs_malformed_exclusions",
                path=path,
                line_number=line_number,
                section=section.name,
            )
            exclusions.add(_normalize_pair(i, j))
    return exclusions


def _parse_gromacs_molecules(
    section: GromacsSection,
    *,
    path: Path,
) -> list[tuple[int, str, int]]:
    molecules: list[tuple[int, str, int]] = []
    for line_number, fields in _gromacs_data_rows(section):
        if len(fields) != 2:
            raise _gromacs_top_error(
                code="gromacs_malformed_molecules",
                legacy_blocker="unsupported_terms:gromacs_malformed_molecules",
                detail=f"expected molecule name and count in [ molecules ], got {len(fields)}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        count = _gromacs_int(
            fields[1],
            "unsupported_terms:gromacs_malformed_molecules",
            path=path,
            line_number=line_number,
            section=section.name,
        )
        if count <= 0:
            raise _gromacs_top_error(
                code="gromacs_malformed_molecules",
                legacy_blocker="unsupported_terms:gromacs_malformed_molecules",
                detail=f"molecule count must be positive, got {count}",
                path=path,
                line_number=line_number,
                section=section.name,
            )
        molecules.append((line_number, fields[0], count))
    return molecules


def _gromacs_data_rows(section: GromacsSection) -> list[tuple[int, list[str]]]:
    return [(line_number, line.split()) for line_number, line in section.lines if line.split()]


def _require_gromacs_molecule_context(
    molecule: GromacsMoleculeType | None,
    section: GromacsSection,
    *,
    path: Path,
) -> GromacsMoleculeType:
    if molecule is None:
        raise _gromacs_top_error(
            code=f"gromacs_{section.name}_without_moleculetype",
            legacy_blocker=f"unsupported_terms:gromacs_{section.name}_without_moleculetype",
            detail=f"[ {section.name} ] appears before any [ moleculetype ] directive",
            path=path,
            line_number=section.header_line,
            section=section.name,
        )
    return molecule


def _validate_gromacs_molecule_type(
    molecule: GromacsMoleculeType,
    atomtypes: Mapping[str, GromacsAtomType],
    defaults: GromacsDefaults,
    *,
    path: Path,
) -> None:
    if not molecule.atoms:
        raise _gromacs_top_error(
            code="gromacs_moleculetype_without_atoms",
            legacy_blocker=f"unsupported_terms:gromacs_moleculetype_without_atoms:{molecule.name}",
            detail=f"moleculetype {molecule.name!r} defines no atoms",
            path=path,
            line_number=molecule.header_line,
            section="moleculetype",
        )
    if molecule.pairs and not defaults.gen_pairs:
        raise _gromacs_top_error(
            code="gromacs_pairs_without_generated_parameters",
            legacy_blocker="unsupported_terms:gromacs_pairs_without_generated_parameters",
            detail="[ pairs ] requires gen-pairs='yes' when explicit pair parameters are absent",
            path=path,
            line_number=molecule.header_line,
            section="pairs",
        )
    for atom in molecule.atoms:
        atomtype = atomtypes.get(atom.atom_type)
        if atomtype is None:
            raise _gromacs_top_error(
                code="gromacs_missing_atomtype",
                legacy_blocker=f"unsupported_terms:gromacs_missing_atomtype:{atom.atom_type}",
                detail=f"undefined atomtype {atom.atom_type!r}",
                path=path,
                line_number=atom.line_number or molecule.header_line,
                section="atoms",
            )
        if atom.atom_type.upper() in GROMACS_VIRTUAL_SITE_MARKERS:
            raise _gromacs_top_error(
                code="gromacs_virtual_sites",
                legacy_blocker="unsupported_terms:gromacs_virtual_sites",
                detail=f"virtual site atomtype {atom.atom_type!r} is not supported",
                path=path,
                line_number=atom.line_number or molecule.header_line,
                section="atoms",
            )
    if defaults.gen_pairs and not molecule.pairs and (molecule.dihedrals or molecule.rb_dihedrals):
        raise _gromacs_top_error(
            code="gromacs_generated_pairs",
            legacy_blocker="unsupported_terms:gromacs_generated_pairs",
            detail="gen-pairs='yes' with dihedrals requires explicit [ pairs ] records",
            path=path,
            line_number=molecule.header_line,
            section="moleculetype",
        )


def _expand_gromacs_topology(
    topology: GromacsTopology,
    *,
    path: Path | None = None,
) -> dict[str, Any]:
    atom_names: list[str] = []
    atom_types: list[str] = []
    residue_names: list[str] = []
    residue_ids: list[int] = []
    chain_ids: list[str] = []
    masses: list[float] = []
    atomic_numbers: list[int | None] = []
    charges: list[float] = []
    sigma: list[float] = []
    epsilon: list[float] = []
    bonds: list[tuple[int, int]] = []
    bond_k: list[float] = []
    bond_length: list[float] = []
    angles: list[tuple[int, int, int]] = []
    angle_k: list[float] = []
    angle_theta: list[float] = []
    dihedrals: list[tuple[int, int, int, int]] = []
    dihedral_k: list[float] = []
    dihedral_periodicity: list[float] = []
    dihedral_phase: list[float] = []
    rb_dihedrals: list[tuple[int, int, int, int]] = []
    rb_coefficients: list[tuple[float, float, float, float, float, float]] = []
    exceptions: dict[tuple[int, int], tuple[float, float, float]] = {}
    molecule_instance_count = 0
    gromacs_pair_exception_count = 0
    gromacs_exclusion_count = 0

    atom_offset = 0
    residue_offset = 0
    exception_cache: dict[
        str, tuple[dict[tuple[int, int], tuple[float, float, float]], int, int]
    ] = {}
    for molecule_name, count in topology.molecules:
        molecule = topology.molecule_types[molecule_name]
        cached_exceptions = exception_cache.get(molecule_name)
        if cached_exceptions is None:
            cached_exceptions = _gromacs_exceptions(
                molecule,
                topology.atomtypes,
                topology.defaults,
                path=path,
            )
            exception_cache[molecule_name] = cached_exceptions
        local_exceptions, local_pair_count, local_exclusion_count = cached_exceptions
        local_residue_ids = [atom.residue_id for atom in molecule.atoms]
        local_residue_span = max(local_residue_ids, default=0)
        for _instance_index in range(count):
            molecule_instance_count += 1
            for atom in molecule.atoms:
                atomtype = topology.atomtypes[atom.atom_type]
                atom_names.append(atom.atom_name)
                atom_types.append(atom.atom_type)
                residue_names.append(atom.residue_name)
                residue_ids.append(atom.residue_id + residue_offset)
                chain_ids.append("A")
                masses.append(atom.mass if atom.mass > 0.0 else atomtype.mass)
                atomic_numbers.append(atomtype.atomic_number)
                charges.append(atom.charge)
                sigma.append(atomtype.sigma)
                epsilon.append(atomtype.epsilon)
            for bond in molecule.bonds:
                bonds.append((atom_offset + bond.i, atom_offset + bond.j))
                bond_k.append(bond.k)
                bond_length.append(bond.length)
            for angle in molecule.angles:
                angles.append((atom_offset + angle.i, atom_offset + angle.j, atom_offset + angle.k))
                angle_k.append(angle.force_constant)
                angle_theta.append(angle.theta)
            for dihedral in molecule.dihedrals:
                dihedrals.append(
                    (
                        atom_offset + dihedral.i,
                        atom_offset + dihedral.j,
                        atom_offset + dihedral.k,
                        atom_offset + dihedral.m,
                    )
                )
                dihedral_k.append(dihedral.force_constant)
                dihedral_periodicity.append(dihedral.periodicity)
                dihedral_phase.append(dihedral.phase)
            for rb_dihedral in molecule.rb_dihedrals:
                rb_dihedrals.append(
                    (
                        atom_offset + rb_dihedral.i,
                        atom_offset + rb_dihedral.j,
                        atom_offset + rb_dihedral.k,
                        atom_offset + rb_dihedral.m,
                    )
                )
                rb_coefficients.append(rb_dihedral.coefficients)
            gromacs_pair_exception_count += local_pair_count
            gromacs_exclusion_count += local_exclusion_count
            for (i, j), values in local_exceptions.items():
                exceptions[(atom_offset + i, atom_offset + j)] = values
            atom_offset += len(molecule.atoms)
            residue_offset += local_residue_span

    exception_pairs = np.asarray(sorted(exceptions), dtype=np.int32).reshape((-1, 2))
    exception_values = [exceptions[tuple(pair)] for pair in exception_pairs.tolist()]
    coefficients = np.asarray(rb_coefficients, dtype=np.float32).reshape((-1, 6))
    return {
        "positions_atom_count": atom_offset,
        "molecule_instance_count": molecule_instance_count,
        "gromacs_pair_exception_count": gromacs_pair_exception_count,
        "gromacs_exclusion_count": gromacs_exclusion_count,
        "atom_names": atom_names,
        "atom_types": atom_types,
        "residue_names": residue_names,
        "residue_ids": residue_ids,
        "chain_ids": chain_ids,
        "masses": np.asarray(masses, dtype=np.float32),
        "atomic_numbers": atomic_numbers,
        "charges": np.asarray(charges, dtype=np.float32),
        "sigma": np.asarray(sigma, dtype=np.float32),
        "epsilon": np.asarray(epsilon, dtype=np.float32),
        "bonds": np.asarray(bonds, dtype=np.int32).reshape((-1, 2)),
        "bond_k": np.asarray(bond_k, dtype=np.float32),
        "bond_length": np.asarray(bond_length, dtype=np.float32),
        "angles": np.asarray(angles, dtype=np.int32).reshape((-1, 3)),
        "angle_k": np.asarray(angle_k, dtype=np.float32),
        "angle_theta": np.asarray(angle_theta, dtype=np.float32),
        "dihedrals": np.asarray(dihedrals, dtype=np.int32).reshape((-1, 4)),
        "dihedral_k": np.asarray(dihedral_k, dtype=np.float32),
        "dihedral_periodicity": np.asarray(dihedral_periodicity, dtype=np.float32),
        "dihedral_phase": np.asarray(dihedral_phase, dtype=np.float32),
        "rb_dihedrals": np.asarray(rb_dihedrals, dtype=np.int32).reshape((-1, 4)),
        "rb_c0": coefficients[:, 0].astype(np.float32),
        "rb_c1": coefficients[:, 1].astype(np.float32),
        "rb_c2": coefficients[:, 2].astype(np.float32),
        "rb_c3": coefficients[:, 3].astype(np.float32),
        "rb_c4": coefficients[:, 4].astype(np.float32),
        "rb_c5": coefficients[:, 5].astype(np.float32),
        "nonbonded_exception_pairs": exception_pairs,
        "nonbonded_exception_charge_product": np.asarray(
            [value[0] for value in exception_values],
            dtype=np.float32,
        ),
        "nonbonded_exception_sigma": np.asarray(
            [value[1] for value in exception_values],
            dtype=np.float32,
        ),
        "nonbonded_exception_epsilon": np.asarray(
            [value[2] for value in exception_values],
            dtype=np.float32,
        ),
    }


def _gromacs_exceptions(
    molecule: GromacsMoleculeType,
    atomtypes: Mapping[str, GromacsAtomType],
    defaults: GromacsDefaults,
    *,
    path: Path | None = None,
) -> tuple[dict[tuple[int, int], tuple[float, float, float]], int, int]:
    excluded = set(molecule.exclusions)
    if molecule.nrexcl > 0:
        excluded |= _bond_graph_pairs_within(molecule, max_depth=molecule.nrexcl)

    exceptions: dict[tuple[int, int], tuple[float, float, float]] = {
        pair: (0.0, 0.0, 0.0) for pair in excluded
    }
    for i, j in sorted(molecule.pairs):
        atom_i = molecule.atoms[i]
        atom_j = molecule.atoms[j]
        type_i = atomtypes[atom_i.atom_type]
        type_j = atomtypes[atom_j.atom_type]
        sigma = 0.5 * (type_i.sigma + type_j.sigma)
        epsilon = (type_i.epsilon * type_j.epsilon) ** 0.5 * defaults.fudge_lj
        qprod = atom_i.charge * atom_j.charge * defaults.fudge_qq
        _validate_gromacs_finite(
            "unsupported_terms:gromacs_malformed_pairs",
            sigma,
            epsilon,
            qprod,
            path=path,
            line_number=molecule.header_line,
            section="pairs",
        )
        exceptions[_normalize_pair(i, j)] = (qprod, sigma, epsilon)
    return exceptions, len(molecule.pairs), len(excluded)


def _bond_graph_pairs_within(
    molecule: GromacsMoleculeType,
    *,
    max_depth: int,
) -> set[tuple[int, int]]:
    adjacency: dict[int, set[int]] = {atom.index: set() for atom in molecule.atoms}
    for bond in molecule.bonds:
        adjacency[bond.i].add(bond.j)
        adjacency[bond.j].add(bond.i)
    pairs: set[tuple[int, int]] = set()
    for start in adjacency:
        queue: deque[tuple[int, int]] = deque((neighbor, 1) for neighbor in adjacency[start])
        seen = {start}
        while queue:
            node, depth = queue.popleft()
            if node in seen or depth > max_depth:
                continue
            seen.add(node)
            pairs.add(_normalize_pair(start, node))
            if depth == max_depth:
                continue
            for neighbor in adjacency[node]:
                if neighbor not in seen:
                    queue.append((neighbor, depth + 1))
    return pairs


def _read_gromacs_gro(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return positions, velocities, atom names, cell lengths, and cell matrix."""

    lines = read_text_lines(
        path,
        label="GROMACS coordinate file",
        code="gromacs_missing_file",
        legacy_blocker="unsupported_terms:gromacs_malformed_gro",
    )
    if len(lines) < 3:
        raise _gromacs_gro_error(
            code="gromacs_malformed_gro",
            path=path,
            line_number=max(1, len(lines)),
            detail="coordinate file must include title, atom count, atom lines, and box line",
            legacy_blocker="unsupported_terms:gromacs_malformed_gro",
        )
    try:
        atom_count = int(lines[1].strip())
    except ValueError as exc:
        raise _gromacs_gro_error(
            code="gromacs_malformed_gro",
            path=path,
            line_number=2,
            detail=f"invalid atom count {lines[1].strip()!r}",
            legacy_blocker="unsupported_terms:gromacs_malformed_gro",
        ) from exc
    if atom_count <= 0:
        raise _gromacs_gro_error(
            code="gromacs_malformed_gro",
            path=path,
            line_number=2,
            detail=f"atom count must be positive, got {atom_count}",
            legacy_blocker="unsupported_terms:gromacs_malformed_gro",
        )
    if len(lines) < atom_count + 3:
        raise _gromacs_gro_error(
            code="gromacs_malformed_gro",
            path=path,
            line_number=len(lines),
            detail=(
                f"expected at least {atom_count + 3} lines for {atom_count} atoms, got {len(lines)}"
            ),
            legacy_blocker="unsupported_terms:gromacs_malformed_gro",
        )

    positions: list[tuple[float, float, float]] = []
    velocities: list[tuple[float, float, float]] = []
    names: list[str] = []
    expected_has_velocity: bool | None = None
    for line_number, raw_line in enumerate(lines[2 : 2 + atom_count], start=3):
        try:
            pos_nm, vel_nm = parse_gro_numeric_tail(raw_line)
        except ValueError as exc:
            raise _gromacs_gro_error(
                code="gromacs_malformed_gro",
                path=path,
                line_number=line_number,
                detail=str(exc),
                legacy_blocker="unsupported_terms:gromacs_malformed_gro",
            ) from exc
        position = (
            pos_nm[0] * NM_TO_ANGSTROM,
            pos_nm[1] * NM_TO_ANGSTROM,
            pos_nm[2] * NM_TO_ANGSTROM,
        )
        if not all(is_finite_float32(val) for val in position):
            raise _gromacs_gro_error(
                code="gromacs_malformed_gro",
                path=path,
                line_number=line_number,
                detail="non-finite or out-of-range float32 coordinate",
                legacy_blocker="unsupported_terms:gromacs_malformed_gro",
            )
        has_velocity = vel_nm is not None
        if expected_has_velocity is None:
            expected_has_velocity = has_velocity
        elif has_velocity != expected_has_velocity:
            raise _gromacs_gro_error(
                code="gromacs_malformed_gro",
                path=path,
                line_number=line_number,
                detail="inconsistent velocity columns across GROMACS atom records",
                legacy_blocker="unsupported_terms:gromacs_malformed_gro",
            )
        positions.append(position)
        names.append(raw_line[10:15].strip())
        if vel_nm is not None:
            velocity = (
                vel_nm[0] * NM_TO_ANGSTROM,
                vel_nm[1] * NM_TO_ANGSTROM,
                vel_nm[2] * NM_TO_ANGSTROM,
            )
            if not all(is_finite_float32(val) for val in velocity):
                raise _gromacs_gro_error(
                    code="gromacs_malformed_gro",
                    path=path,
                    line_number=line_number,
                    detail="non-finite or out-of-range float32 velocity",
                    legacy_blocker="unsupported_terms:gromacs_malformed_gro",
                )
            velocities.append(velocity)

    position_array = np.asarray(positions, dtype=np.float32)
    velocity_array = (
        np.asarray(velocities, dtype=np.float32)
        if expected_has_velocity
        else np.asarray([], dtype=np.float32)
    )
    box_line_number = 3 + atom_count
    cell_lengths, cell_matrix = _parse_gromacs_gro_box(
        lines[2 + atom_count],
        path=path,
        line_number=box_line_number,
    )
    return (
        position_array,
        velocity_array,
        np.asarray(names, dtype="<U5"),
        cell_lengths,
        cell_matrix,
    )


def _parse_gromacs_gro_box(
    line: str,
    *,
    path: Path,
    line_number: int,
) -> tuple[np.ndarray, np.ndarray]:
    tokens = line.split()
    try:
        parsed_nm = [parse_fortran_float(token) for token in tokens]
    except ValueError as exc:
        raise _gromacs_gro_error(
            code="gromacs_invalid_periodic_box",
            path=path,
            line_number=line_number,
            detail=f"non-numeric periodic box vector values in {line.strip()!r}",
            legacy_blocker="unsupported_terms:gromacs_invalid_periodic_box",
        ) from exc
    scaled_values = [value * NM_TO_ANGSTROM for value in parsed_nm]
    if not all(is_finite_float32(value) for value in scaled_values):
        raise _gromacs_gro_error(
            code="gromacs_invalid_periodic_box",
            path=path,
            line_number=line_number,
            detail="non-finite or out-of-range periodic box vectors",
            legacy_blocker="unsupported_terms:gromacs_invalid_periodic_box",
        )
    values = np.asarray(scaled_values, dtype=np.float32)
    if values.shape == (3,):
        _validate_gromacs_box_lengths(values, path=path, line_number=line_number)
        return values, np.asarray([], dtype=np.float32)
    if values.shape == (9,):
        matrix = np.asarray(
            [
                [values[0], values[3], values[4]],
                [values[5], values[1], values[6]],
                [values[7], values[8], values[2]],
            ],
            dtype=np.float32,
        )
        lengths = np.linalg.norm(matrix, axis=1).astype(np.float32)
        _validate_gromacs_box_lengths(lengths, path=path, line_number=line_number)
        determinant = float(np.linalg.det(matrix.astype(np.float64)))
        if not np.isfinite(determinant) or determinant <= 0.0:
            raise _gromacs_gro_error(
                code="gromacs_invalid_periodic_box",
                path=path,
                line_number=line_number,
                detail="periodic box matrix must have positive determinant",
                legacy_blocker="unsupported_terms:gromacs_invalid_periodic_box",
            )
        return lengths, matrix
    raise _gromacs_gro_error(
        code="gromacs_invalid_periodic_box",
        path=path,
        line_number=line_number,
        detail=f"expected 3 or 9 periodic box values, got {len(tokens)}",
        legacy_blocker="unsupported_terms:gromacs_invalid_periodic_box",
    )


def _validate_gromacs_box_lengths(
    lengths: np.ndarray,
    *,
    path: Path,
    line_number: int,
) -> None:
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise _gromacs_gro_error(
            code="gromacs_invalid_periodic_box",
            path=path,
            line_number=line_number,
            detail="periodic box lengths must be finite and positive",
            legacy_blocker="unsupported_terms:gromacs_invalid_periodic_box",
        )


def _gromacs_atom_index(
    token: str,
    molecule: GromacsMoleculeType,
    blocker: str,
    *,
    path: Path,
    line_number: int,
    section: str,
) -> int:
    index = (
        _gromacs_int(
            token,
            blocker,
            path=path,
            line_number=line_number,
            section=section,
        )
        - 1
    )
    if index < 0 or index >= len(molecule.atoms):
        raise _gromacs_top_error(
            legacy_blocker=blocker,
            detail=(
                f"atom index {index + 1} out of range for moleculetype "
                f"{molecule.name!r} ({len(molecule.atoms)} atoms)"
            ),
            path=path,
            line_number=line_number,
            section=section,
        )
    return index


def _gromacs_int(
    token: str,
    blocker: str,
    *,
    path: Path,
    line_number: int,
    section: str,
) -> int:
    try:
        return int(token)
    except ValueError as exc:
        raise _gromacs_top_error(
            legacy_blocker=blocker,
            detail=f"expected integer token, got {token!r}",
            path=path,
            line_number=line_number,
            section=section,
        ) from exc


def _gromacs_float(
    token: str,
    blocker: str,
    *,
    path: Path,
    line_number: int,
    section: str,
) -> float:
    try:
        value = parse_fortran_float(token)
    except ValueError as exc:
        raise _gromacs_top_error(
            legacy_blocker=blocker,
            detail=f"expected floating-point token, got {token!r}",
            path=path,
            line_number=line_number,
            section=section,
        ) from exc
    _validate_gromacs_finite(
        blocker,
        value,
        path=path,
        line_number=line_number,
        section=section,
    )
    return value


def _validate_gromacs_finite(
    blocker: str,
    *values: float,
    path: Path | None = None,
    line_number: int | None = None,
    section: str | None = None,
) -> None:
    if not all(is_finite_float32(value) for value in values):
        raise _gromacs_top_error(
            legacy_blocker=blocker,
            detail="non-finite or out-of-range float32 parameter value",
            path=path,
            line_number=line_number,
            section=section,
        )


def _validate_gromacs_nonbonded_values(
    *,
    mass: float,
    charge: float,
    sigma: float,
    epsilon: float,
    blocker: str,
    path: Path,
    line_number: int,
    section: str,
) -> None:
    _validate_gromacs_finite(
        blocker,
        mass,
        charge,
        sigma,
        epsilon,
        path=path,
        line_number=line_number,
        section=section,
    )
    if mass < 0.0 or epsilon < 0.0 or sigma < 0.0 or (sigma == 0.0 and epsilon > 0.0):
        raise _gromacs_top_error(
            legacy_blocker=blocker,
            detail=(
                "atomtype requires non-negative mass and epsilon, and positive sigma "
                "unless epsilon is zero"
            ),
            path=path,
            line_number=line_number,
            section=section,
        )
