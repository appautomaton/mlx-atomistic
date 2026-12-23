"""Import prepared topology/parameter files into MLX-ready artifacts.

The importers in this module do not run molecular dynamics.  They translate
existing all-atom topology/parameter data into the strict artifact schema that
`mlx_atomistic` can validate and execute.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mlx_atomistic.gbsa import (
    DEFAULT_PROBE_RADIUS_A,
    DEFAULT_RADIUS_OFFSET_A,
    DEFAULT_SOLUTE_DIELECTRIC,
    DEFAULT_SOLVENT_DIELECTRIC,
    DEFAULT_SURFACE_AREA_ENERGY_KJ_MOL_A2,
)
from mlx_atomistic.prep._amber_io import (
    AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS as AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS,
)
from mlx_atomistic.prep._amber_io import (
    AMBER_RESTART_FIELD_WIDTH as AMBER_RESTART_FIELD_WIDTH,
)
from mlx_atomistic.prep._amber_io import (
    AmberPrmtop,
    _amber_box_from_topology,
    _read_amber_prmtop,
    _read_amber_restart,
    _require_valid_amber_periodic_box,
)
from mlx_atomistic.prep._amber_io import (
    _split_amber_restart_line as _split_amber_restart_line,
)
from mlx_atomistic.prep._charmm_io import (
    CharmmImproperParameter,
    CharmmMassPrelude,
    CharmmParameterSetNative,
    CharmmPsfAtom,
    CharmmPsfTopology,
    _charmm_cell_from_lengths_angles,
    _charmm_cmap_runtime_grid,
    _charmm_e14fac,
    _charmm_parameter_mass_types,
    _charmm_type_key,
    _psf_atom_type_masses,
    _read_charmm_coordinates,
    _read_charmm_logical_lines,
    _read_charmm_parameters,
    _read_charmm_psf,
    _read_charmm_xsc_box,
    _validate_charmm_finite,
)
from mlx_atomistic.prep._errors import TopologyImportError
from mlx_atomistic.prep._parsing import normalize_path_sequence
from mlx_atomistic.prep.schema import (
    ARTIFACT_VERSION,
    PreparedSystem,
    PreparedSystemMetadata,
    empty_indices,
)
from mlx_atomistic.virtual_sites import tip4p_ew_m_site_weights

AMBER_CHARGE_SCALE = 18.2223
KCAL_TO_KJ = 4.184
RMIN_TO_SIGMA = 2 ** (-1.0 / 6.0)
STANDARD_AMBER_14_ELECTROSTATIC_SCALE = 1.0 / 1.2
STANDARD_AMBER_14_LJ_SCALE = 1.0 / 2.0
AMBER_POINTER_IFPERT_INDEX = 20
AMBER_POINTER_IFBOX_INDEX = 27
AMBER_POINTER_IFCAP_INDEX = 29
AMBER_POINTER_NUMEXTRA_INDEX = 30
AMBER_WATER_RESIDUES = {"WAT", "HOH", "TIP3", "TP3", "SOL"}
UNSUPPORTED_AMBER_FLAGS = {
    "LENNARD_JONES_CCOEF": "amber_12_6_4_lj",
    "LENNARD_JONES_14_ACOEF": "amber_chamber_lj14",
    "LENNARD_JONES_14_BCOEF": "amber_chamber_lj14",
    "CHARMM_UREY_BRADLEY": "amber_chamber_urey_bradley",
    "CHARMM_CMAP_COUNT": "amber_chamber_cmap",
    "CMAP_COUNT": "amber_cmap",
    "CMAP_INDEX": "amber_cmap",
}
UNSUPPORTED_AMBER_FLAG_PREFIXES = {
    "CMAP_PARAMETER_": "amber_cmap",
    "CHARMM_CMAP_PARAMETER_": "amber_chamber_cmap",
}


def _amber_gbsa_obc2_parameters(
    topology: AmberPrmtop,
    *,
    atom_count: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Parse AMBER ``%FLAG RADII`` and ``%FLAG SCREEN`` for OBC2 GBSA."""

    if "RADII" not in topology.flags:
        msg = "AMBER prmtop is missing %FLAG RADII required for implicit_solvent='obc2'"
        raise ValueError(msg)
    if "SCREEN" not in topology.flags:
        msg = "AMBER prmtop is missing %FLAG SCREEN required for implicit_solvent='obc2'"
        raise ValueError(msg)
    radii = np.asarray(topology.flags["RADII"], dtype=np.float32)
    scales = np.asarray(topology.flags["SCREEN"], dtype=np.float32)
    if radii.shape != (atom_count,):
        msg = f"%FLAG RADII must have length {atom_count}, got {radii.shape[0]}"
        raise ValueError(msg)
    if scales.shape != (atom_count,):
        msg = f"%FLAG SCREEN must have length {atom_count}, got {scales.shape[0]}"
        raise ValueError(msg)
    if not np.all(np.isfinite(radii)) or np.any(radii <= DEFAULT_RADIUS_OFFSET_A):
        msg = (
            "%FLAG RADII values must be finite and greater than "
            f"radius_offset={DEFAULT_RADIUS_OFFSET_A}"
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(scales)) or np.any(scales < 0.0):
        msg = "%FLAG SCREEN values must be finite and non-negative"
        raise ValueError(msg)
    gbsa_metadata: dict[str, Any] = {
        "model": "obc2",
        "solvent_dielectric": float(DEFAULT_SOLVENT_DIELECTRIC),
        "solute_dielectric": float(DEFAULT_SOLUTE_DIELECTRIC),
        "surface_area_energy": float(DEFAULT_SURFACE_AREA_ENERGY_KJ_MOL_A2),
        "probe_radius": float(DEFAULT_PROBE_RADIUS_A),
        "radius_offset": float(DEFAULT_RADIUS_OFFSET_A),
    }
    radius_set_raw = topology.optional_values("RADIUS_SET")
    if radius_set_raw:
        gbsa_metadata["radius_set"] = " ".join(str(item).strip() for item in radius_set_raw).strip()
    return radii, scales, gbsa_metadata


def import_amber_prmtop(
    *,
    prmtop_path: str | Path,
    coords_path: str | Path,
    implicit_solvent: str | None = None,
) -> PreparedSystem:
    """Import an AMBER ``prmtop`` plus ``inpcrd``/``rst7`` coordinate file.

    Args:
        prmtop_path: Path to the AMBER prmtop topology file.
        coords_path: Path to the AMBER inpcrd or rst7 coordinate file.
        implicit_solvent: Optional implicit-solvent model. ``None`` preserves
            vacuum or explicit-solvent behavior. Pass ``"obc2"`` to parse
            ``%FLAG RADII`` and ``%FLAG SCREEN`` and enable ``GBSAForcePotential``.

    Returns:
        Validated ``PreparedSystem`` ready for artifact serialization.

    Raises:
        ValueError: If ``implicit_solvent`` is unsupported or required GBSA
            flags are missing or invalid.
    """

    normalized_implicit: str | None = None
    if implicit_solvent is not None:
        if not isinstance(implicit_solvent, str):
            msg = f"unsupported implicit_solvent {implicit_solvent!r}, expected None or 'obc2'"
            raise ValueError(msg)
        normalized_implicit = implicit_solvent.strip().lower()
        if normalized_implicit != "obc2":
            msg = f"unsupported implicit_solvent {implicit_solvent!r}, expected None or 'obc2'"
            raise ValueError(msg)

    prmtop_path = Path(prmtop_path)
    coords_path = Path(coords_path)
    topology = _read_amber_prmtop(prmtop_path)
    cached_virtual_sites = _check_unsupported_amber_records(topology)
    expect_periodic_box = _amber_has_periodic_box(topology)
    if normalized_implicit == "obc2" and expect_periodic_box:
        msg = "implicit_solvent='obc2' is not supported for periodic AMBER topologies"
        raise ValueError(msg)
    positions, velocities, cell_lengths, cell_matrix = _read_amber_restart(
        coords_path,
        expect_periodic_box=expect_periodic_box,
    )

    atom_count = _amber_atom_count(topology)
    atom_names = np.asarray([str(item).strip() for item in topology.values("ATOM_NAME")], dtype=str)
    if positions.shape != (atom_count, 3):
        msg = (
            f"coordinate atom count does not match prmtop: positions={positions.shape[0]}, "
            f"prmtop={atom_count}"
        )
        raise TopologyImportError(msg)
    if velocities.size == 0:
        velocities = np.zeros_like(positions, dtype=np.float32)

    atom_types_raw = topology.optional_values("AMBER_ATOM_TYPE")
    has_amber_atom_types = "AMBER_ATOM_TYPE" in topology.flags
    if has_amber_atom_types:
        atom_types = np.asarray([str(item).strip() for item in atom_types_raw], dtype=str)
    else:
        atom_type_indices_raw = topology.values("ATOM_TYPE_INDEX")
        atom_types = np.asarray(
            [str(item) for item in atom_type_indices_raw],
            dtype=str,
        )
    charges = np.asarray(topology.values("CHARGE"), dtype=np.float32) / AMBER_CHARGE_SCALE
    masses = np.asarray(topology.values("MASS"), dtype=np.float32)
    type_indices = np.asarray(topology.values("ATOM_TYPE_INDEX"), dtype=np.int32)
    _validate_amber_atom_arrays(
        atom_count=atom_count,
        atom_names=atom_names,
        atom_types=atom_types,
        charges=charges,
        masses=masses,
        type_indices=type_indices,
    )
    atomic_numbers = _amber_atomic_numbers(topology, atom_count=atom_count)
    symbols = np.asarray(
        [
            _infer_symbol(
                name,
                atom_type,
                mass=float(mass),
                atomic_number=None if atomic_numbers is None else int(atomic_numbers[idx]),
            )
            for idx, (name, atom_type, mass) in enumerate(
                zip(atom_names, atom_types, masses, strict=True)
            )
        ],
        dtype=str,
    )
    sigma, epsilon = _amber_lj_self_parameters(topology, type_indices)

    residue_names, residue_ids, chain_ids = _amber_residue_arrays(topology, atom_count)
    if cached_virtual_sites is not None:
        virtual_site_parent_atoms, virtual_site_weights, virtual_site_types = cached_virtual_sites
    else:
        virtual_site_parent_atoms, virtual_site_weights, virtual_site_types = (
            _amber_tip4p_ew_virtual_site_arrays(
                atom_names=atom_names,
                residue_names=residue_names,
                residue_ids=residue_ids,
            )
        )
    bonds, bond_k, bond_length = _amber_bonds(topology, atom_count=atom_count)
    angles, angle_k, angle_theta = _amber_angles(topology, atom_count=atom_count)
    dihedrals, dihedral_k, dihedral_periodicity, dihedral_phase, raw_14_scaling = _amber_dihedrals(
        topology,
        atom_count=atom_count,
        improper=False,
    )
    impropers, improper_k, improper_periodicity, improper_phase, _ = _amber_dihedrals(
        topology,
        atom_count=atom_count,
        improper=True,
    )
    exception_pairs, exception_qprod, exception_sigma, exception_epsilon = _amber_exceptions(
        topology=topology,
        bonds=bonds,
        angles=angles,
        excluded_pairs=_amber_excluded_pairs(topology, atom_count=atom_count),
        one_four_scaling=raw_14_scaling,
        charges=charges,
        type_indices=type_indices,
    )
    _validate_amber_lj_outputs(sigma, epsilon, exception_sigma, exception_epsilon)
    if cell_lengths.size == 0:
        cell_lengths, cell_matrix = _amber_box_from_topology(topology)
    if expect_periodic_box:
        _require_valid_amber_periodic_box(cell_lengths, cell_matrix)

    ligand_mask = _ligand_mask_from_residues(residue_names)
    water_mask = _water_mask_from_residues(residue_names)
    ion_mask = _ion_mask_from_residues(residue_names)
    lipid_mask = _lipid_mask_from_residues(residue_names)
    receptor_mask = ~(ligand_mask | water_mask | ion_mask | lipid_mask)
    restraint_mask = receptor_mask & ~ligand_mask
    constraints, constraint_distance = _hydrogen_bond_constraints(
        bonds,
        symbols=symbols,
        bond_lengths=bond_length,
    )
    molecule_ids = _molecule_ids_from_connectivity(
        atom_count,
        bonds=bonds,
        constraints=constraints,
        virtual_site_parent_atoms=virtual_site_parent_atoms,
    )
    molecule_count = int(np.max(molecule_ids)) + 1
    hydrogen_count = int(np.count_nonzero(np.char.upper(symbols.astype(str)) == "H"))
    if hydrogen_count == 0:
        msg = (
            "production AMBER import found no hydrogens. Add hydrogens/protonation "
            "before importing; production MLX MD requires an all-atom topology."
        )
        raise TopologyImportError(msg)

    supported_terms = ["nonbonded_lj_coulomb"]
    if bonds.shape[0]:
        supported_terms.append("harmonic_bond")
    if angles.shape[0]:
        supported_terms.append("harmonic_angle")
    if dihedrals.shape[0]:
        supported_terms.append("periodic_dihedral")
    if impropers.shape[0]:
        supported_terms.append("periodic_improper")
    if exception_pairs.shape[0]:
        supported_terms.append("nonbonded_exception")
    if constraints.shape[0]:
        supported_terms.append("distance_constraint")
    if virtual_site_types.shape[0]:
        supported_terms.append("virtual_site")
    gbsa_radius = np.asarray([], dtype=np.float32)
    gbsa_scale = np.asarray([], dtype=np.float32)
    gbsa_metadata: dict[str, Any] = {}
    if normalized_implicit == "obc2":
        gbsa_radius, gbsa_scale, gbsa_metadata = _amber_gbsa_obc2_parameters(
            topology,
            atom_count=atom_count,
        )
        supported_terms.append("gbsa")
    term_counts = _term_counts(
        bonds=bonds,
        angles=angles,
        dihedrals=dihedrals,
        impropers=impropers,
        constraints=constraints,
        nonbonded_exception_pairs=exception_pairs,
    )
    term_counts.update(
        {
            "amber_14_exceptions": int(len(raw_14_scaling)),
            "amber_excluded_pairs": int(max(0, exception_pairs.shape[0] - len(raw_14_scaling))),
            "virtual_site": int(virtual_site_types.shape[0]),
            **({"gbsa": int(atom_count)} if normalized_implicit == "obc2" else {}),
        }
    )
    negative_lj_pair_policy = _amber_allowed_negative_lj_pair_policy(topology)
    term_details = {
        "nonbonded_exception": {
            "source": "AMBER excluded-atom list and dihedral 1-4 records",
            "amber_14_scaling": _amber_14_scaling_metadata(topology, raw_14_scaling),
        },
        **(
            {
                "gbsa": {
                    "source": "AMBER prmtop %FLAG RADII and %FLAG SCREEN",
                    **gbsa_metadata,
                }
            }
            if normalized_implicit == "obc2"
            else {}
        ),
    }

    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        source={
            "kind": "amber",
            "prmtop_path": str(prmtop_path),
            "coords_path": str(coords_path),
            **({"implicit_solvent": normalized_implicit} if normalized_implicit else {}),
        },
        selections={
            "atom_count": atom_count,
            "hydrogen_count": hydrogen_count,
            "ligand_atom_count": int(np.count_nonzero(ligand_mask)),
            "water_atom_count": int(np.count_nonzero(water_mask)),
            "ion_atom_count": int(np.count_nonzero(ion_mask)),
            "lipid_atom_count": int(np.count_nonzero(lipid_mask)),
            "system_charge": float(np.sum(charges)),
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
        parameter_source="amber_prmtop",
        compatibility_report={
            "engine": "mlx_atomistic",
            "production_force_field": True,
            "hydrogens_present": True,
            "hydrogen_count": hydrogen_count,
            "water_present": bool(np.any(water_mask)),
            "ions_present": bool(np.any(ion_mask)),
            "lipids_present": bool(np.any(lipid_mask)),
            "periodic_box_present": bool(cell_lengths.shape == (3,)),
            "supported_terms": supported_terms,
            "required_terms": supported_terms,
            "unsupported_terms": [],
            "rejected_terms": [],
            "parameter_counts_match_topology": True,
            "molecule_count": molecule_count,
            "term_counts": term_counts,
            "term_details": term_details,
            "force_field_provenance": "AMBER prmtop/inpcrd import",
            "virtual_sites_present": bool(virtual_site_types.shape[0]),
            **({"water_model": "tip4p_ew"} if virtual_site_types.shape[0] else {}),
            **(
                {"amber_negative_lj_pair_policy": negative_lj_pair_policy}
                if negative_lj_pair_policy
                else {}
            ),
        },
        warnings=[
            "Imported from fixed-topology AMBER files. MLX generates trajectories; "
            "this importer does not run an external MD engine.",
        ],
        protocol_metadata={"gbsa": gbsa_metadata} if normalized_implicit == "obc2" else {},
    )
    prepared = PreparedSystem(
        metadata=metadata,
        symbols=symbols,
        atom_names=atom_names,
        atom_types=atom_types,
        residue_names=residue_names,
        residue_ids=residue_ids,
        chain_ids=chain_ids,
        positions=positions.astype(np.float32),
        velocities=velocities.astype(np.float32),
        masses=masses.astype(np.float32),
        charges=charges.astype(np.float32),
        sigma=sigma.astype(np.float32),
        epsilon=epsilon.astype(np.float32),
        bonds=bonds,
        bond_k=bond_k,
        bond_length=bond_length,
        angles=angles,
        angle_k=angle_k,
        angle_theta=angle_theta,
        dihedrals=dihedrals,
        dihedral_k=dihedral_k,
        dihedral_periodicity=dihedral_periodicity,
        dihedral_phase=dihedral_phase,
        nonbonded_pairs=empty_indices(2),
        ligand_mask=ligand_mask,
        receptor_mask=receptor_mask,
        restraint_mask=restraint_mask,
        reference_positions=positions.astype(np.float32).copy(),
        cell_lengths=cell_lengths.astype(np.float32),
        cell_matrix=cell_matrix.astype(np.float32),
        constraints=constraints,
        constraint_distance=constraint_distance,
        water_mask=water_mask,
        ion_mask=ion_mask,
        lipid_mask=lipid_mask,
        impropers=impropers,
        improper_k=improper_k,
        improper_periodicity=improper_periodicity,
        improper_phase=improper_phase,
        nonbonded_exception_pairs=exception_pairs,
        nonbonded_exception_charge_product=exception_qprod,
        nonbonded_exception_sigma=exception_sigma,
        nonbonded_exception_epsilon=exception_epsilon,
        virtual_site_parent_atoms=virtual_site_parent_atoms,
        virtual_site_weights=virtual_site_weights,
        virtual_site_types=virtual_site_types,
        molecule_ids=molecule_ids,
        gbsa_radius=gbsa_radius,
        gbsa_scale=gbsa_scale,
    )
    try:
        prepared.validate()
    except ValueError as exc:
        raise TopologyImportError(
            code="amber_schema_validation",
            category="schema_validation",
            label="Invalid AMBER prepared system",
            detail=str(exc),
            legacy_blocker="unsupported_terms:amber_malformed_topology",
        ) from exc
    return prepared


def import_charmm_with_parmed(
    *,
    psf_path: str | Path,
    params: str | Path | Sequence[str | Path],
    coords_path: str | Path,
    box_path: str | Path | None = None,
) -> PreparedSystem:
    """Import a CHARMM PSF/parameter/coordinate bundle through ParmEd parsing."""

    if importlib.util.find_spec("parmed") is None:
        msg = (
            "CHARMM import needs ParmEd as a parser. Install `uv sync --extra prep`; "
            "no external MD engine is used."
        )
        raise TopologyImportError(msg)

    import parmed as pmd

    param_list = [str(path) for path in normalize_path_sequence(params)]
    try:
        parameter_set = pmd.charmm.CharmmParameterSet(*param_list)
        structure = pmd.charmm.CharmmPsfFile(str(psf_path))
        structure.load_parameters(parameter_set)
        coordinates = pmd.load_file(str(coords_path))
        structure.coordinates = coordinates.coordinates
        coord_box = getattr(coordinates, "box", None)
        if coord_box is not None and getattr(structure, "box", None) is None:
            structure.box = coord_box
    except Exception as exc:  # pragma: no cover - depends on external parser details
        msg = f"could not parse CHARMM topology/parameters with ParmEd: {exc}"
        raise TopologyImportError(msg) from exc
    e14fac = 1.0
    for p_path in normalize_path_sequence(params):
        if p_path.exists() and p_path.is_file():
            for _ln, line in _read_charmm_logical_lines(p_path):
                e14fac = _charmm_e14fac(line.split(), current=e14fac)
    return _prepared_from_parmed_structure(
        structure,
        source={
            "kind": "charmm",
            "psf_path": str(psf_path),
            "params": param_list,
            "coords_path": str(coords_path),
            **({"box_path": str(box_path)} if box_path is not None else {}),
        },
        parameter_source="charmm_psf_parameters",
        box_path=None if box_path is None else Path(box_path),
        e14fac=e14fac,
    )


def _resolve_charmm_atom_type(raw_atom_type: str, parameters: CharmmParameterSetNative) -> str:
    key = _charmm_type_key(raw_atom_type)
    if key in parameters.nonbonded:
        return key
    try:
        code = int(key)
    except ValueError:
        return key
    return parameters.mass_types.get(code, key)


def import_charmm_psf(
    *,
    psf_path: str | Path,
    params: str | Path | Sequence[str | Path],
    coords_path: str | Path,
    box_path: str | Path | None = None,
) -> PreparedSystem:
    """Import a supported CHARMM PSF/parameter/coordinate bundle natively."""

    psf_path = Path(psf_path)
    coords_path = Path(coords_path)
    parameter_paths = list(normalize_path_sequence(params))
    topology = _read_charmm_psf(psf_path)
    parameters = _read_charmm_parameters(parameter_paths)
    positions, cell_lengths, cell_matrix = _read_charmm_coordinates(coords_path)
    if box_path is not None:
        cell_lengths, cell_matrix = _read_charmm_xsc_box(Path(box_path))

    atom_count = len(topology.atoms)
    if positions.shape != (atom_count, 3):
        msg = (
            f"coordinate atom count does not match PSF: positions={positions.shape[0]}, "
            f"psf={atom_count}"
        )
        raise TopologyImportError(msg)

    atom_names = np.asarray([atom.atom_name for atom in topology.atoms], dtype=str)
    atom_type_keys = [
        _resolve_charmm_atom_type(atom.atom_type, parameters) for atom in topology.atoms
    ]
    atom_types = np.asarray(
        [
            atom_type_keys[idx] if atom.atom_type.strip().isdigit() else atom.atom_type
            for idx, atom in enumerate(topology.atoms)
        ],
        dtype=str,
    )
    residue_names = np.asarray([atom.residue_name for atom in topology.atoms], dtype=str)
    residue_ids = _charmm_residue_ids(topology.atoms)
    chain_ids = np.asarray([atom.segid or "A" for atom in topology.atoms], dtype=str)
    masses = np.asarray([atom.mass for atom in topology.atoms], dtype=np.float32)
    charges = np.asarray([atom.charge for atom in topology.atoms], dtype=np.float32)
    source_net_charge = float(math.fsum(atom.charge for atom in topology.atoms))
    stored_net_charge = float(np.sum(charges, dtype=np.float64))
    _check_charmm_unsupported_atom_records(topology.atoms)
    sigma, epsilon = _charmm_nonbonded_atom_parameters(atom_type_keys, parameters)
    symbols = np.asarray(
        [
            _infer_symbol(atom.atom_name, str(atom_types[idx]), mass=float(atom.mass))
            for idx, atom in enumerate(topology.atoms)
        ],
        dtype=str,
    )
    hydrogen_count = int(np.count_nonzero(np.char.upper(symbols.astype(str)) == "H"))
    if hydrogen_count == 0:
        msg = "production CHARMM import found no hydrogens"
        raise TopologyImportError(msg)

    bonds, bond_k, bond_length = _charmm_bond_arrays(topology.bonds, atom_type_keys, parameters)
    angles, angle_k, angle_theta, urey_terms, urey_k, urey_distance = _charmm_angle_arrays(
        topology.angles,
        atom_type_keys,
        parameters,
    )
    dihedrals, dihedral_k, dihedral_periodicity, dihedral_phase = _charmm_dihedral_arrays(
        topology.dihedrals,
        atom_type_keys,
        parameters,
    )
    impropers, improper_k, improper_periodicity, improper_phase = _charmm_improper_arrays(
        topology.impropers,
        atom_type_keys,
        parameters,
    )
    charmm_cmap_terms, charmm_cmap_grid_indices, charmm_cmap_grids = _charmm_cmap_arrays(
        topology.cmaps,
        atom_type_keys,
        parameters,
    )
    nbfix_type_pairs, nbfix_type_sigma, nbfix_type_epsilon, nbfix_details = (
        _charmm_nbfix_type_overrides(parameters, atom_type_keys)
    )

    (
        exception_pairs,
        exception_charge_product,
        exception_sigma,
        exception_epsilon,
        exception_details,
    ) = _charmm_exceptions(
        topology=topology,
        bonds=bonds,
        atom_type_keys=atom_type_keys,
        charges=charges,
        parameters=parameters,
    )
    ligand_mask = _ligand_mask_from_residues(residue_names)
    water_mask = _water_mask_from_residues(residue_names)
    ion_mask = _ion_mask_from_residues(residue_names)
    lipid_mask = _lipid_mask_from_residues(residue_names)
    receptor_mask = ~(ligand_mask | water_mask | ion_mask | lipid_mask)
    constraints, constraint_distance = _hydrogen_bond_constraints(
        bonds,
        symbols=symbols,
        bond_lengths=bond_length,
    )
    molecule_ids = _molecule_ids_from_connectivity(
        atom_count,
        bonds=bonds,
        constraints=constraints,
        virtual_site_parent_atoms=empty_indices(4),
    )
    molecule_count = int(np.max(molecule_ids)) + 1

    supported_terms = ["nonbonded_lj_coulomb"]
    if bonds.shape[0]:
        supported_terms.append("harmonic_bond")
    if angles.shape[0]:
        supported_terms.append("harmonic_angle")
    if dihedrals.shape[0]:
        supported_terms.append("periodic_dihedral")
    if impropers.shape[0]:
        supported_terms.append("charmm_harmonic_improper")
    if exception_pairs.shape[0]:
        supported_terms.append("nonbonded_exception")
    if constraints.shape[0]:
        supported_terms.append("distance_constraint")
    if urey_terms.shape[0]:
        supported_terms.append("urey_bradley")
    if charmm_cmap_terms.shape[0]:
        supported_terms.append("charmm_cmap_terms")
    if nbfix_type_pairs.shape[0]:
        supported_terms.append("nbfix_pair_overrides")

    term_counts = _term_counts(
        bonds=bonds,
        angles=angles,
        dihedrals=dihedrals,
        impropers=impropers,
        constraints=constraints,
        nonbonded_exception_pairs=exception_pairs,
    )
    term_counts.pop("impropers", None)
    term_counts.update(
        {
            "charmm_harmonic_improper": int(impropers.shape[0]),
            "charmm_cmap_terms": int(charmm_cmap_terms.shape[0]),
            "charmm_cmap_grids": int(charmm_cmap_grids.shape[0]),
            "urey_bradley_terms": int(urey_terms.shape[0]),
            "nbfix_pair_overrides": int(nbfix_type_pairs.shape[0]),
            "nonbonded_exclusions": int(exception_details["excluded_pair_count"]),
            "charmm_14_exceptions": int(exception_details["one_four_pair_count"]),
        }
    )
    term_details = {"nonbonded_exception": exception_details}
    if nbfix_details:
        term_details["nbfix_pair_overrides"] = nbfix_details

    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        source={
            "kind": "charmm",
            "parser": "native_charmm_psf",
            "psf_path": str(psf_path),
            "params": [str(path) for path in parameter_paths],
            "coords_path": str(coords_path),
            **({"box_path": str(box_path)} if box_path is not None else {}),
        },
        selections={
            "atom_count": atom_count,
            "hydrogen_count": hydrogen_count,
            "ligand_atom_count": int(np.count_nonzero(ligand_mask)),
            "water_atom_count": int(np.count_nonzero(water_mask)),
            "ion_atom_count": int(np.count_nonzero(ion_mask)),
            "lipid_atom_count": int(np.count_nonzero(lipid_mask)),
            "system_charge": source_net_charge,
            "system_charge_source_precision": source_net_charge,
            "system_charge_stored_float32": stored_net_charge,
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
        parameter_source="charmm_psf_parameters_native",
        compatibility_report={
            "engine": "mlx_atomistic",
            "parser": "native_charmm_psf",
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
            "source_topology_counts": {
                "atoms": atom_count,
                "bonds": int(topology.bonds.shape[0]),
                "angles": int(topology.angles.shape[0]),
                "proper_dihedrals": int(topology.dihedrals.shape[0]),
                "impropers": int(topology.impropers.shape[0]),
                "cmaps": int(topology.cmaps.shape[0]),
            },
            "force_field_provenance": "native CHARMM PSF/parameter import",
        },
        warnings=[
            "Imported with the native CHARMM parser. MLX generates trajectories; "
            "this importer does not run an external MD engine.",
        ],
    )
    prepared = PreparedSystem(
        metadata=metadata,
        symbols=symbols,
        atom_names=atom_names,
        atom_types=atom_types,
        residue_names=residue_names,
        residue_ids=residue_ids,
        chain_ids=chain_ids,
        positions=positions.astype(np.float32),
        velocities=np.zeros_like(positions, dtype=np.float32),
        masses=masses,
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        bonds=bonds,
        bond_k=bond_k,
        bond_length=bond_length,
        angles=angles,
        angle_k=angle_k,
        angle_theta=angle_theta,
        dihedrals=dihedrals,
        dihedral_k=dihedral_k,
        dihedral_periodicity=dihedral_periodicity,
        dihedral_phase=dihedral_phase,
        nonbonded_pairs=empty_indices(2),
        ligand_mask=ligand_mask,
        receptor_mask=receptor_mask,
        restraint_mask=receptor_mask & ~ligand_mask,
        reference_positions=positions.astype(np.float32).copy(),
        cell_lengths=cell_lengths.astype(np.float32),
        cell_matrix=cell_matrix.astype(np.float32),
        constraints=constraints,
        constraint_distance=constraint_distance,
        water_mask=water_mask,
        ion_mask=ion_mask,
        lipid_mask=lipid_mask,
        impropers=impropers,
        improper_k=improper_k,
        improper_periodicity=improper_periodicity,
        improper_phase=improper_phase,
        nonbonded_exception_pairs=exception_pairs,
        nonbonded_exception_charge_product=exception_charge_product,
        nonbonded_exception_sigma=exception_sigma,
        nonbonded_exception_epsilon=exception_epsilon,
        charmm_cmap_terms=charmm_cmap_terms,
        charmm_cmap_grid_indices=charmm_cmap_grid_indices,
        charmm_cmap_grids=charmm_cmap_grids,
        urey_bradley_terms=urey_terms,
        urey_bradley_k=urey_k,
        urey_bradley_distance=urey_distance,
        nbfix_type_pairs=nbfix_type_pairs,
        nbfix_type_sigma=nbfix_type_sigma,
        nbfix_type_epsilon=nbfix_type_epsilon,
        molecule_ids=molecule_ids,
    )
    try:
        prepared.validate()
    except ValueError as exc:
        raise TopologyImportError(
            code="charmm_schema_validation",
            category="schema_validation",
            label="Invalid CHARMM prepared system",
            detail=str(exc),
            legacy_blocker="unsupported_terms:charmm_malformed_topology",
        ) from exc
    return prepared


def import_gromacs_top_gro(
    *,
    top_path: str | Path,
    gro_path: str | Path | None = None,
    coords_path: str | Path | None = None,
) -> PreparedSystem:
    """Import a supported GROMACS `.top` plus `.gro` coordinate pair."""

    from mlx_atomistic.prep.gromacs import import_gromacs_top_gro as _import_gromacs_top_gro

    return _import_gromacs_top_gro(
        top_path=top_path,
        gro_path=gro_path,
        coords_path=coords_path,
    )


def build_charmm_psf_mass_prelude(
    *,
    psf_path: str | Path,
    params: str | Path | Sequence[str | Path],
) -> CharmmMassPrelude | None:
    """Build missing CHARMM MASS records from atom types and masses in a PSF."""

    psf = Path(psf_path)
    psf_masses = _psf_atom_type_masses(psf)
    if not psf_masses:
        return None
    parameter_mass_types = _charmm_parameter_mass_types(params)
    missing_types = tuple(sorted(set(psf_masses) - parameter_mass_types))
    if not missing_types:
        return None
    lines = [
        "* generated from PSF atom type masses for ParmEd parsing",
        "*",
    ]
    for index, atom_type in enumerate(missing_types, start=1):
        lines.append(f"MASS {index:5d} {atom_type:<10s} {psf_masses[atom_type]:10.5f}")
    return CharmmMassPrelude(
        source_path=str(psf),
        missing_atom_types=missing_types,
        text="\n".join(lines) + "\n",
    )


def _check_charmm_unsupported_atom_records(atoms: Sequence[CharmmPsfAtom]) -> None:
    unsupported_water_models = {"TIP4", "TIP4P", "TIP5", "TIP5P", "SWM4", "SWM4NDP", "OPC"}
    virtual_markers = {"LP", "LP1", "LP2", "EP", "EPW", "DUM", "DUMMY", "VS"}
    blockers: set[str] = set()
    for atom in atoms:
        residue = atom.residue_name.upper()
        atom_name = atom.atom_name.upper()
        atom_type = atom.atom_type.upper()
        if residue in unsupported_water_models:
            blockers.add("charmm_unsupported_water_model")
        if atom.mass <= 0.0 or atom_name in virtual_markers or atom_type in virtual_markers:
            blockers.add("charmm_virtual_sites")
    if blockers:
        msg = "unsupported_terms:" + ",".join(sorted(blockers))
        raise TopologyImportError(msg)


def _charmm_residue_ids(atoms: Sequence[CharmmPsfAtom]) -> np.ndarray:
    ids: list[int] = []
    fallback_ids: dict[tuple[str, str, str], int] = {}
    for atom in atoms:
        raw = atom.residue_id_raw.strip()
        try:
            ids.append(int(raw))
            continue
        except ValueError:
            key = (atom.segid, raw, atom.residue_name)
            if key not in fallback_ids:
                fallback_ids[key] = len(fallback_ids) + 1
            ids.append(fallback_ids[key])
    return np.asarray(ids, dtype=np.int32)


def _charmm_nonbonded_atom_parameters(
    atom_type_keys: Sequence[str],
    parameters: CharmmParameterSetNative,
) -> tuple[np.ndarray, np.ndarray]:
    sigma: list[float] = []
    epsilon: list[float] = []
    for atom_type in atom_type_keys:
        values = parameters.nonbonded.get(atom_type)
        if values is None:
            msg = f"unsupported_terms:charmm_missing_nonbonded_parameter:{atom_type}"
            raise TopologyImportError(msg)
        if values[0] <= 0.0:
            msg = "unsupported_terms:charmm_malformed_nonbonded_parameters"
            raise TopologyImportError(msg)
        sigma.append(values[0])
        epsilon.append(values[1])
    return np.asarray(sigma, dtype=np.float32), np.asarray(epsilon, dtype=np.float32)


def _charmm_bond_arrays(
    bonds: np.ndarray,
    atom_type_keys: Sequence[str],
    parameters: CharmmParameterSetNative,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_values: list[float] = []
    lengths: list[float] = []
    lookup_cache: dict[tuple[str, str], tuple[float, float]] = {}
    for i, j in np.asarray(bonds, dtype=np.int32):
        query = (atom_type_keys[int(i)], atom_type_keys[int(j)])
        values = lookup_cache.get(query)
        if values is None:
            values = _charmm_lookup_parameter(
                parameters.bonds,
                query,
                blocker="unsupported_terms:charmm_missing_bond_parameter",
                reversible=True,
            )
            lookup_cache[query] = values
        k, distance = values
        k_values.append(k)
        lengths.append(distance)
    return (
        np.asarray(bonds, dtype=np.int32).reshape((-1, 2)),
        np.asarray(k_values, dtype=np.float32),
        np.asarray(lengths, dtype=np.float32),
    )


def _charmm_angle_arrays(
    angles: np.ndarray,
    atom_type_keys: Sequence[str],
    parameters: CharmmParameterSetNative,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k_values: list[float] = []
    theta_values: list[float] = []
    urey_terms: list[tuple[int, int, int]] = []
    urey_k_values: list[float] = []
    urey_distances: list[float] = []
    lookup_cache: dict[
        tuple[str, str, str],
        tuple[float, float, float | None, float | None],
    ] = {}
    for i, j, k in np.asarray(angles, dtype=np.int32):
        query = (atom_type_keys[int(i)], atom_type_keys[int(j)], atom_type_keys[int(k)])
        values = lookup_cache.get(query)
        if values is None:
            values = _charmm_lookup_parameter(
                parameters.angles,
                query,
                blocker="unsupported_terms:charmm_missing_angle_parameter",
                reversible=True,
            )
            lookup_cache[query] = values
        angle_k, theta, urey_k, urey_distance = values
        k_values.append(angle_k)
        theta_values.append(theta)
        if urey_k is not None and urey_distance is not None:
            if urey_k < 0.0 or urey_distance <= 0.0:
                msg = "unsupported_terms:charmm_invalid_urey_bradley_parameters"
                raise TopologyImportError(msg)
            urey_terms.append((int(i), int(j), int(k)))
            urey_k_values.append(urey_k)
            urey_distances.append(urey_distance)
    return (
        np.asarray(angles, dtype=np.int32).reshape((-1, 3)),
        np.asarray(k_values, dtype=np.float32),
        np.asarray(theta_values, dtype=np.float32),
        np.asarray(urey_terms, dtype=np.int32).reshape((-1, 3)),
        np.asarray(urey_k_values, dtype=np.float32),
        np.asarray(urey_distances, dtype=np.float32),
    )


def _charmm_dihedral_arrays(
    dihedrals: np.ndarray,
    atom_type_keys: Sequence[str],
    parameters: CharmmParameterSetNative,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[int, int, int, int]] = []
    k_values: list[float] = []
    periodicities: list[float] = []
    phases: list[float] = []
    lookup_cache: dict[
        tuple[str, str, str, str],
        tuple[tuple[float, float, float], ...],
    ] = {}
    for i, j, k, m in np.asarray(dihedrals, dtype=np.int32):
        query = (
            atom_type_keys[int(i)],
            atom_type_keys[int(j)],
            atom_type_keys[int(k)],
            atom_type_keys[int(m)],
        )
        records = lookup_cache.get(query)
        if records is None:
            records = _charmm_lookup_parameter(
                parameters.dihedrals,
                query,
                blocker="unsupported_terms:charmm_missing_dihedral_parameter",
                reversible=True,
            )
            lookup_cache[query] = records
        for force_constant, periodicity, phase in records:
            rows.append((int(i), int(j), int(k), int(m)))
            k_values.append(force_constant)
            periodicities.append(periodicity)
            phases.append(phase)
    return (
        np.asarray(rows, dtype=np.int32).reshape((-1, 4)),
        np.asarray(k_values, dtype=np.float32),
        np.asarray(periodicities, dtype=np.float32),
        np.asarray(phases, dtype=np.float32),
    )


def _charmm_improper_arrays(
    impropers: np.ndarray,
    atom_type_keys: Sequence[str],
    parameters: CharmmParameterSetNative,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[int, int, int, int]] = []
    k_values: list[float] = []
    periodicities: list[float] = []
    phases: list[float] = []
    lookup_cache: dict[tuple[str, str, str, str], CharmmImproperParameter] = {}
    for i, j, k, m in np.asarray(impropers, dtype=np.int32):
        query = (
            atom_type_keys[int(i)],
            atom_type_keys[int(j)],
            atom_type_keys[int(k)],
            atom_type_keys[int(m)],
        )
        parameter = lookup_cache.get(query)
        if parameter is None:
            parameter = _charmm_lookup_parameter(
                parameters.impropers,
                query,
                blocker="unsupported_terms:charmm_missing_improper_parameter",
                reversible=True,
            )
            lookup_cache[query] = parameter
        rows.append((int(i), int(j), int(k), int(m)))
        k_values.append(parameter.k)
        periodicities.append(parameter.periodicity)
        phases.append(parameter.phase)
    return (
        np.asarray(rows, dtype=np.int32).reshape((-1, 4)),
        np.asarray(k_values, dtype=np.float32),
        np.asarray(periodicities, dtype=np.float32),
        np.asarray(phases, dtype=np.float32),
    )


def _charmm_cmap_arrays(
    cmaps: np.ndarray,
    atom_type_keys: Sequence[str],
    parameters: CharmmParameterSetNative,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[int, int, int, int, int, int, int, int]] = []
    grid_indices: list[int] = []
    for row in np.asarray(cmaps, dtype=np.int32):
        query = tuple(atom_type_keys[int(index)] for index in row.tolist())
        grid_index = _charmm_lookup_parameter(
            parameters.cmap_indices,
            query,
            blocker="unsupported_terms:charmm_missing_cmap_parameter",
            reversible=True,
        )
        rows.append(tuple(int(index) for index in row.tolist()))
        grid_indices.append(int(grid_index))
    if parameters.cmap_grids:
        grid_shapes = {grid.shape for grid in parameters.cmap_grids}
        if len(grid_shapes) != 1:
            msg = "unsupported_terms:charmm_cmap_terms:mixed_grid_resolution"
            raise TopologyImportError(msg)
        grid_array = np.stack(parameters.cmap_grids).astype(np.float32)
    else:
        grid_array = np.empty((0, 0, 0), dtype=np.float32)
    return (
        np.asarray(rows, dtype=np.int32).reshape((-1, 8)),
        np.asarray(grid_indices, dtype=np.int32),
        grid_array,
    )


def _charmm_nbfix_type_overrides(
    parameters: CharmmParameterSetNative,
    atom_type_keys: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    present_types = set(atom_type_keys)
    selected = {
        pair: values
        for pair, values in parameters.nbfix.items()
        if pair[0] in present_types and pair[1] in present_types
    }
    if not selected:
        return (
            np.empty((0, 2), dtype=str),
            np.asarray([], dtype=np.float32),
            np.asarray([], dtype=np.float32),
            {},
        )
    pairs: list[tuple[str, str]] = []
    sigma_values: list[float] = []
    epsilon_values: list[float] = []
    detail_rows: list[dict[str, Any]] = []
    for type1, type2 in sorted(selected):
        rmin, epsilon_kcal, _rmin14, _epsilon14 = selected[(type1, type2)]
        sigma = rmin * RMIN_TO_SIGMA
        epsilon = abs(epsilon_kcal) * KCAL_TO_KJ
        _validate_charmm_finite(
            "unsupported_terms:nbfix_pair_overrides:malformed_entries",
            sigma,
            epsilon,
        )
        pairs.append((type1, type2))
        sigma_values.append(sigma)
        epsilon_values.append(epsilon)
        detail_rows.append(
            {
                "type1": type1,
                "type2": type2,
                "sigma": sigma,
                "epsilon": epsilon,
                "source_rmin": rmin,
                "source_epsilon_kcal_per_mol": epsilon_kcal,
            }
        )
    return (
        np.asarray(pairs, dtype=str).reshape((-1, 2)),
        np.asarray(sigma_values, dtype=np.float32),
        np.asarray(epsilon_values, dtype=np.float32),
        {
            "term": "nbfix_pair_overrides",
            "override_count": len(pairs),
            "atom_type_pair_override_count": len(pairs),
            "source": "charmm_parameter_nbfix",
            "source_parameter_override_count": int(len(parameters.nbfix)),
            "applicable_override_count": len(pairs),
            "converted_units": {
                "sigma": "angstrom",
                "epsilon": "kilojoule_per_mole",
            },
            "source_units": {
                "rmin": "angstrom",
                "epsilon": "kilocalorie_per_mole",
            },
            "atom_type_pairs": detail_rows,
        },
    )


def _charmm_exceptions(
    *,
    topology: CharmmPsfTopology,
    bonds: np.ndarray,
    atom_type_keys: Sequence[str],
    charges: np.ndarray,
    parameters: CharmmParameterSetNative,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    pair_12, pair_13, pair_14 = _charmm_connectivity_pairs(
        bonds,
        atom_count=len(topology.atoms),
    )
    excluded_pairs = pair_12 | pair_13
    one_four_pairs = pair_14 - excluded_pairs
    exceptions: dict[tuple[int, int], tuple[float, float, float]] = {
        pair: (0.0, 0.0, 0.0) for pair in excluded_pairs
    }
    electrostatic_scale = float(parameters.e14fac)
    for i, j in sorted(one_four_pairs):
        type_i = atom_type_keys[i]
        type_j = atom_type_keys[j]
        override = parameters.nbfix.get(tuple(sorted((type_i, type_j))))
        if override is not None:
            _rmin, _epsilon, rmin_14, epsilon_14_kcal = override
            sigma_14 = rmin_14 * RMIN_TO_SIGMA
            epsilon_14 = abs(epsilon_14_kcal) * KCAL_TO_KJ
        else:
            values_i = parameters.nonbonded[type_i]
            values_j = parameters.nonbonded[type_j]
            sigma_14 = 0.5 * (values_i[2] + values_j[2])
            epsilon_14 = float(math.sqrt(values_i[3] * values_j[3]))
        _validate_charmm_finite(
            "unsupported_terms:charmm_malformed_14_parameters",
            sigma_14,
            epsilon_14,
        )
        if sigma_14 <= 0.0 or epsilon_14 < 0.0:
            msg = "unsupported_terms:charmm_malformed_14_parameters"
            raise TopologyImportError(msg)
        exceptions[(i, j)] = (
            float(charges[i] * charges[j]) * electrostatic_scale,
            sigma_14,
            epsilon_14,
        )
    pairs = np.asarray(sorted(exceptions), dtype=np.int32).reshape((-1, 2))
    values = [exceptions[tuple(pair)] for pair in pairs.tolist()]
    return (
        pairs,
        np.asarray([value[0] for value in values], dtype=np.float32),
        np.asarray([value[1] for value in values], dtype=np.float32),
        np.asarray([value[2] for value in values], dtype=np.float32),
        {
            "source": "CHARMM NBXMOD bond-connectivity exclusions and 1-4 pairs",
            "excluded_pair_count": len(excluded_pairs),
            "one_four_pair_count": len(one_four_pairs),
            "total_exception_count": len(exceptions),
            "nbxmod": int(parameters.nbxmod),
            "e14fac": float(parameters.e14fac),
            "electrostatic_14_scale": electrostatic_scale,
            "lj_14_source": "per-type 1-4 parameters with NBFIX 1-4 overrides",
        },
    )


def _charmm_lookup_parameter(
    table: dict[tuple[str, ...], Any],
    query: tuple[str, ...],
    *,
    blocker: str,
    reversible: bool,
) -> Any:
    candidates = [query]
    if reversible:
        reverse = tuple(reversed(query))
        if reverse != query:
            candidates.append(reverse)
    for candidate in candidates:
        if candidate in table:
            return table[candidate]
    wildcard_matches: list[tuple[int, Any]] = []
    for key, value in table.items():
        for candidate in candidates:
            if _charmm_parameter_key_matches(key, candidate):
                specificity = sum(part != "X" for part in key)
                wildcard_matches.append((specificity, value))
                break
    if wildcard_matches:
        wildcard_matches.sort(key=lambda item: item[0], reverse=True)
        return wildcard_matches[0][1]
    msg = f"{blocker}:{'-'.join(query)}"
    raise TopologyImportError(msg)


def _charmm_parameter_key_matches(key: tuple[str, ...], query: tuple[str, ...]) -> bool:
    return len(key) == len(query) and all(
        key_part == "X" or key_part == query_part
        for key_part, query_part in zip(key, query, strict=True)
    )


def _parmed_atom_14_lj(atom: Any) -> tuple[float, float]:
    raw_sigma14 = getattr(atom, "sigma_14", None)
    if raw_sigma14 is None or raw_sigma14 == 0:
        sigma_14 = float(getattr(atom, "sigma", 1.0) or 1.0)
    else:
        sigma_14 = float(raw_sigma14)
    raw_eps14 = getattr(atom, "epsilon_14", None)
    if raw_eps14 is None:
        raw_eps14 = getattr(atom, "epsilon", 0.0) or 0.0
    eps_14 = abs(float(raw_eps14)) * KCAL_TO_KJ
    return sigma_14, eps_14


def _parmed_exceptions(
    structure: Any,
    *,
    atoms: Sequence[Any],
    bonds: np.ndarray,
    angles: np.ndarray,
    charges: np.ndarray,
    e14fac: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    atom_index_by_id = {id(atom): idx for idx, atom in enumerate(atoms)}
    pair_12, pair_13, pair_14 = _charmm_connectivity_pairs(bonds, atom_count=len(atoms))
    excluded_pairs = pair_12 | pair_13 | _pairs_from_angles(angles)
    table: dict[tuple[int, int], tuple[float, float, float]] = {
        pair: (0.0, 0.0, 0.0) for pair in excluded_pairs
    }
    adjusts = list(getattr(structure, "adjusts", []) or [])
    if adjusts:
        for adjust in adjusts:
            idx1 = atom_index_by_id.get(id(getattr(adjust, "atom1", None)))
            idx2 = atom_index_by_id.get(id(getattr(adjust, "atom2", None)))
            if idx1 is None or idx2 is None or idx1 == idx2:
                continue
            pair = (min(idx1, idx2), max(idx1, idx2))
            if pair in excluded_pairs:
                continue
            adj_type = getattr(adjust, "type", None)
            if adj_type is None:
                continue
            chgscale = float(getattr(adj_type, "chgscale", 1.0))
            raw_sigma = getattr(adj_type, "sigma", None)
            if raw_sigma is None:
                rmin = float(getattr(adj_type, "rmin", 0.0) or 0.0)
                sigma_14 = rmin * RMIN_TO_SIGMA
            else:
                sigma_14 = float(raw_sigma or 0.0)
            eps_14 = abs(float(getattr(adj_type, "epsilon", 0.0) or 0.0)) * KCAL_TO_KJ
            qprod_14 = float(charges[pair[0]] * charges[pair[1]]) * chgscale
            table[pair] = (qprod_14, sigma_14, eps_14)
    else:
        for i, j in sorted(pair_14 - excluded_pairs):
            atom_type_i = getattr(atoms[i], "atom_type", None)
            atom_type_j = getattr(atoms[j], "atom_type", None)
            type_i = _parmed_atom_type_name(atoms[i], atom_type_i)
            type_j = _parmed_atom_type_name(atoms[j], atom_type_j)
            nbfix_map_i = getattr(atom_type_i, "nbfix", None)
            nbfix_map_j = getattr(atom_type_j, "nbfix", None)
            raw_nbfix = None
            if isinstance(nbfix_map_i, dict) and type_j in nbfix_map_i:
                raw_nbfix = nbfix_map_i[type_j]
            elif isinstance(nbfix_map_j, dict) and type_i in nbfix_map_j:
                raw_nbfix = nbfix_map_j[type_i]
            if raw_nbfix is not None:
                _rmin, _eps, rmin14, eps14_kcal = _parmed_nbfix_values(raw_nbfix)
                sigma_14 = rmin14 * RMIN_TO_SIGMA
                eps_14 = abs(eps14_kcal) * KCAL_TO_KJ
            else:
                sig_i, eps_i = _parmed_atom_14_lj(atoms[i])
                sig_j, eps_j = _parmed_atom_14_lj(atoms[j])
                sigma_14 = 0.5 * (sig_i + sig_j)
                eps_14 = float(math.sqrt(eps_i * eps_j))
            qprod_14 = float(charges[i] * charges[j]) * float(e14fac)
            table[(i, j)] = (qprod_14, sigma_14, eps_14)

    if not table:
        return (
            empty_indices(2),
            np.asarray([], dtype=np.float32),
            np.asarray([], dtype=np.float32),
            np.asarray([], dtype=np.float32),
        )
    sorted_pairs = sorted(table)
    return (
        np.asarray(sorted_pairs, dtype=np.int32).reshape((-1, 2)),
        np.asarray([table[p][0] for p in sorted_pairs], dtype=np.float32),
        np.asarray([table[p][1] for p in sorted_pairs], dtype=np.float32),
        np.asarray([table[p][2] for p in sorted_pairs], dtype=np.float32),
    )


def _prepared_from_parmed_structure(
    structure: Any,
    *,
    source: dict[str, Any],
    parameter_source: str,
    box_path: Path | None = None,
    e14fac: float = 1.0,
) -> PreparedSystem:
    unexportable_terms = _unexportable_charmm_terms_from_parmed_structure(structure)
    if unexportable_terms:
        msg = "unsupported_terms:" + ",".join(unexportable_terms)
        raise TopologyImportError(msg)

    atoms = list(structure.atoms)
    atom_count = len(atoms)
    if atom_count <= 0:
        msg = "parsed topology contains no atoms"
        raise TopologyImportError(msg)
    if getattr(structure, "coordinates", None) is None:
        msg = "parsed topology does not include coordinates"
        raise TopologyImportError(msg)

    positions = np.asarray(structure.coordinates, dtype=np.float32).reshape((atom_count, 3))
    symbols = np.asarray([_parmed_atom_symbol(atom) for atom in atoms], dtype=str)
    hydrogen_count = int(np.count_nonzero(np.char.upper(symbols.astype(str)) == "H"))
    if hydrogen_count == 0:
        msg = "production topology import found no hydrogens"
        raise TopologyImportError(msg)

    atom_names = np.asarray(
        [str(getattr(atom, "name", f"A{idx + 1}")) for idx, atom in enumerate(atoms)],
    )
    atom_types = np.asarray(
        [str(getattr(atom, "type", symbols[idx])) for idx, atom in enumerate(atoms)],
    )
    residue_names = np.asarray(
        [str(getattr(getattr(atom, "residue", None), "name", "SYS")) for atom in atoms],
        dtype=str,
    )
    residue_ids = np.asarray(
        [
            int(getattr(getattr(atom, "residue", None), "number", idx + 1) or idx + 1)
            for idx, atom in enumerate(atoms)
        ],
        dtype=np.int32,
    )
    chain_ids = np.asarray(
        [
            str(
                getattr(atom, "segid", "")
                or getattr(getattr(atom, "residue", None), "chain", "")
                or "A"
            ).strip()
            or "A"
            for atom in atoms
        ],
        dtype=str,
    )
    masses = np.asarray([float(getattr(atom, "mass", 12.0)) for atom in atoms], dtype=np.float32)
    charges = np.asarray([float(getattr(atom, "charge", 0.0)) for atom in atoms], dtype=np.float32)
    sigma = np.asarray(
        [float(getattr(atom, "sigma", 1.0) or 1.0) for atom in atoms],
        dtype=np.float32,
    )
    epsilon = np.asarray(
        [abs(float(getattr(atom, "epsilon", 0.0) or 0.0)) * KCAL_TO_KJ for atom in atoms],
        dtype=np.float32,
    )

    bonds, bond_k, bond_length = _parmed_bonds(structure.bonds)
    angles, angle_k, angle_theta = _parmed_angles(getattr(structure, "angles", []))
    (
        dihedrals,
        dihedral_k,
        dihedral_periodicity,
        dihedral_phase,
        impropers,
        improper_k,
        improper_periodicity,
        improper_phase,
    ) = _parmed_dihedrals(
        getattr(structure, "dihedrals", []),
    )
    urey_bradley_terms, urey_bradley_k, urey_bradley_distance = _parmed_urey_bradleys(
        getattr(structure, "urey_bradleys", []),
        angles=angles,
    )
    charmm_cmap_terms, charmm_cmap_grid_indices, charmm_cmap_grids = _parmed_cmaps(
        getattr(structure, "cmaps", []),
    )
    nbfix_type_pairs, nbfix_type_sigma, nbfix_type_epsilon, nbfix_details = (
        _parmed_nbfix_type_overrides(structure)
    )

    (
        exception_pairs,
        exception_charge_product,
        exception_sigma,
        exception_epsilon,
    ) = _parmed_exceptions(
        structure,
        atoms=atoms,
        bonds=bonds,
        angles=angles,
        charges=charges,
        e14fac=e14fac,
    )
    cell_lengths = np.asarray([], dtype=np.float32)
    cell_matrix = np.asarray([], dtype=np.float32)
    if box_path is not None:
        cell_lengths, cell_matrix = _read_charmm_xsc_box(box_path)
    elif getattr(structure, "box", None) is not None:
        raw_box = np.asarray(structure.box, dtype=np.float32).reshape(-1)
        if raw_box.size >= 6 and np.all(raw_box[:3] > 0.0):
            cell_lengths, cell_matrix = _charmm_cell_from_lengths_angles(raw_box[:3], raw_box[3:6])
    ligand_mask = _ligand_mask_from_residues(residue_names)
    water_mask = _water_mask_from_residues(residue_names)
    ion_mask = _ion_mask_from_residues(residue_names)
    lipid_mask = _lipid_mask_from_residues(residue_names)
    receptor_mask = ~(ligand_mask | water_mask | ion_mask | lipid_mask)
    constraints, constraint_distance = _hydrogen_bond_constraints(
        bonds,
        symbols=symbols,
        bond_lengths=bond_length,
    )
    molecule_ids = _molecule_ids_from_connectivity(
        atom_count,
        bonds=bonds,
        constraints=constraints,
        virtual_site_parent_atoms=empty_indices(4),
    )
    molecule_count = int(np.max(molecule_ids)) + 1
    supported_terms = [
        "harmonic_bond",
        "harmonic_angle",
        "periodic_dihedral",
        "periodic_improper",
        "nonbonded_lj_coulomb",
        "nonbonded_exception",
    ]
    if constraints.shape[0]:
        supported_terms.append("distance_constraint")
    if urey_bradley_terms.shape[0]:
        supported_terms.append("urey_bradley")
    if charmm_cmap_terms.shape[0]:
        supported_terms.append("charmm_cmap_terms")
    if nbfix_type_pairs.shape[0]:
        supported_terms.append("nbfix_pair_overrides")
    required_terms = list(supported_terms)
    rejected_terms: list[str] = []
    rejection_reasons: dict[str, str] = {}
    term_counts = _term_counts(
        bonds=bonds,
        angles=angles,
        dihedrals=dihedrals,
        impropers=impropers,
        constraints=constraints,
        nonbonded_exception_pairs=exception_pairs,
    )
    term_counts.update(
        {
            "charmm_cmap_terms": int(charmm_cmap_terms.shape[0]),
            "charmm_cmap_grids": int(charmm_cmap_grids.shape[0]),
            "urey_bradley_terms": int(urey_bradley_terms.shape[0]),
            "nbfix_pair_overrides": int(nbfix_type_pairs.shape[0]),
        }
    )
    term_details = {}
    if nbfix_details:
        term_details["nbfix_pair_overrides"] = nbfix_details
    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        source=source,
        selections={
            "atom_count": atom_count,
            "hydrogen_count": hydrogen_count,
            "ligand_atom_count": int(np.count_nonzero(ligand_mask)),
            "water_atom_count": int(np.count_nonzero(water_mask)),
            "ion_atom_count": int(np.count_nonzero(ion_mask)),
            "lipid_atom_count": int(np.count_nonzero(lipid_mask)),
            "system_charge": float(np.sum(charges)),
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
        parameter_source=parameter_source,
        compatibility_report={
            "engine": "mlx_atomistic",
            "production_force_field": True,
            "hydrogens_present": True,
            "hydrogen_count": hydrogen_count,
            "water_present": bool(np.any(water_mask)),
            "ions_present": bool(np.any(ion_mask)),
            "lipids_present": bool(np.any(lipid_mask)),
            "periodic_box_present": bool(cell_lengths.shape == (3,)),
            "supported_terms": supported_terms,
            "required_terms": required_terms,
            "unsupported_terms": [],
            "rejected_terms": rejected_terms,
            "rejection_reasons": rejection_reasons,
            "rejected_term_details": {},
            "term_details": term_details,
            "parameter_counts_match_topology": True,
            "molecule_count": molecule_count,
            "term_counts": term_counts,
        },
        warnings=[
            "Imported with ParmEd as a parser only. MLX generates trajectories.",
        ],
    )
    prepared = PreparedSystem(
        metadata=metadata,
        symbols=symbols,
        atom_names=atom_names,
        atom_types=atom_types,
        residue_names=residue_names,
        residue_ids=residue_ids,
        chain_ids=chain_ids,
        positions=positions,
        velocities=np.zeros_like(positions, dtype=np.float32),
        masses=masses,
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        bonds=bonds,
        bond_k=bond_k,
        bond_length=bond_length,
        angles=angles,
        angle_k=angle_k,
        angle_theta=angle_theta,
        dihedrals=dihedrals,
        dihedral_k=dihedral_k,
        dihedral_periodicity=dihedral_periodicity,
        dihedral_phase=dihedral_phase,
        nonbonded_pairs=empty_indices(2),
        ligand_mask=ligand_mask,
        receptor_mask=receptor_mask,
        restraint_mask=receptor_mask & ~ligand_mask,
        reference_positions=positions.copy(),
        cell_lengths=cell_lengths.astype(np.float32),
        cell_matrix=cell_matrix.astype(np.float32),
        constraints=constraints,
        constraint_distance=constraint_distance,
        water_mask=water_mask,
        ion_mask=ion_mask,
        lipid_mask=lipid_mask,
        impropers=impropers,
        improper_k=improper_k,
        improper_periodicity=improper_periodicity,
        improper_phase=improper_phase,
        nonbonded_exception_pairs=exception_pairs,
        nonbonded_exception_charge_product=exception_charge_product,
        nonbonded_exception_sigma=exception_sigma,
        nonbonded_exception_epsilon=exception_epsilon,
        charmm_cmap_terms=charmm_cmap_terms,
        charmm_cmap_grid_indices=charmm_cmap_grid_indices,
        charmm_cmap_grids=charmm_cmap_grids,
        urey_bradley_terms=urey_bradley_terms,
        urey_bradley_k=urey_bradley_k,
        urey_bradley_distance=urey_bradley_distance,
        nbfix_type_pairs=nbfix_type_pairs,
        nbfix_type_sigma=nbfix_type_sigma,
        nbfix_type_epsilon=nbfix_type_epsilon,
        molecule_ids=molecule_ids,
    )
    try:
        prepared.validate()
    except ValueError as exc:
        raise TopologyImportError(
            code="charmm_schema_validation",
            category="schema_validation",
            label="Invalid CHARMM prepared system",
            detail=str(exc),
            legacy_blocker="unsupported_terms:charmm_malformed_topology",
        ) from exc
    return prepared


def _check_unsupported_amber_records(
    topology: AmberPrmtop,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    blockers: set[str] = set()
    pointers = [int(value) for value in topology.optional_values("POINTERS")]
    cached_virtual_sites: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if _amber_pointer_value(pointers, AMBER_POINTER_IFPERT_INDEX) > 0:
        blockers.add("amber_perturbation")
    if _amber_pointer_value(pointers, AMBER_POINTER_IFCAP_INDEX) > 0:
        blockers.add("amber_cap")
    if _amber_pointer_value(pointers, AMBER_POINTER_NUMEXTRA_INDEX) > 0:
        cached_virtual_sites = _amber_tip4p_ew_virtual_site_arrays_from_topology(topology)
        if cached_virtual_sites is None or cached_virtual_sites[0].shape[0] == 0:
            blockers.add("amber_extra_points")
    if _amber_pointer_value(pointers, AMBER_POINTER_IFBOX_INDEX) not in {0, 1, 2}:
        blockers.add("amber_unknown_box_type")
    for flag, blocker in UNSUPPORTED_AMBER_FLAGS.items():
        if flag in topology.flags:
            blockers.add(blocker)
    for flag in topology.flags:
        for prefix, blocker in UNSUPPORTED_AMBER_FLAG_PREFIXES.items():
            if flag.startswith(prefix):
                blockers.add(blocker)
    hbond_acoef = np.asarray(topology.optional_values("HBOND_ACOEF"), dtype=np.float64)
    hbond_bcoef = np.asarray(topology.optional_values("HBOND_BCOEF"), dtype=np.float64)
    if (hbond_acoef.size and np.any(np.abs(hbond_acoef) > 0.0)) or (
        hbond_bcoef.size and np.any(np.abs(hbond_bcoef) > 0.0)
    ):
        blockers.add("amber_10_12_hbond")
    if blockers:
        msg = "unsupported_terms:" + ",".join(sorted(blockers))
        raise TopologyImportError(msg)
    return cached_virtual_sites


def _amber_pointer_value(pointers: Sequence[int], index: int) -> int:
    if len(pointers) <= index:
        return 0
    return int(pointers[index])


def _amber_tip4p_ew_virtual_site_arrays_from_topology(
    topology: AmberPrmtop,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    try:
        atom_names = np.asarray(
            [str(item).strip() for item in topology.values("ATOM_NAME")],
            dtype=str,
        )
        atom_count = _amber_atom_count(topology)
        residue_names, residue_ids, _ = _amber_residue_arrays(topology, atom_count)
    except TopologyImportError:
        return None
    return _amber_tip4p_ew_virtual_site_arrays(
        atom_names=atom_names,
        residue_names=residue_names,
        residue_ids=residue_ids,
    )


def _amber_has_tip4p_ew_virtual_sites(topology: AmberPrmtop) -> bool:
    result = _amber_tip4p_ew_virtual_site_arrays_from_topology(topology)
    return result is not None and bool(result[0].shape[0])


def _amber_tip4p_ew_virtual_site_arrays(
    *,
    atom_names: np.ndarray,
    residue_names: np.ndarray,
    residue_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect explicit TIP4P-Ew water sites in AMBER-style atom/residue arrays."""

    tip4p_residues = {"TIP4P", "TIP4", "TP4E", "T4E", "WAT", "HOH"}
    oxygen_names = {"O", "OW", "OH2"}
    hydrogen_names = {"H", "H1", "H2", "HW1", "HW2", "H01", "H02"}
    site_names = {"M", "MW", "EP", "EPW", "LP"}
    res_ids = np.asarray(residue_ids, dtype=np.int32)
    if res_ids.size == 0:
        return empty_indices(4), np.empty((0, 4), dtype=np.float32), np.asarray([], dtype=str)
    grouped: dict[int, list[int]] = {}
    for index, residue_id in enumerate(res_ids.tolist()):
        grouped.setdefault(residue_id, []).append(index)
    rows: list[list[int]] = []
    for residue_id in sorted(grouped):
        indices = grouped[residue_id]
        if len(indices) < 4:
            continue
        residue = str(residue_names[indices[0]]).strip().upper()
        if residue not in tip4p_residues:
            continue
        oxygen: list[int] = []
        hydrogens: list[int] = []
        sites: list[int] = []
        for index in indices:
            name = str(atom_names[index]).strip().upper()
            if name in oxygen_names:
                oxygen.append(index)
            elif name in hydrogen_names:
                hydrogens.append(index)
            elif name in site_names:
                sites.append(index)
        if len(oxygen) != 1 or len(hydrogens) != 2 or len(sites) != 1:
            continue
        rows.append([oxygen[0], hydrogens[0], hydrogens[1], sites[0]])
    if not rows:
        return empty_indices(4), np.empty((0, 4), dtype=np.float32), np.asarray([], dtype=str)
    weights = np.zeros((len(rows), 4), dtype=np.float32)
    weights[:, :3] = np.asarray(tip4p_ew_m_site_weights(), dtype=np.float32)
    return (
        np.asarray(rows, dtype=np.int32),
        weights,
        np.asarray(["tip4p_ew"] * len(rows), dtype=str),
    )


def _amber_has_periodic_box(topology: AmberPrmtop) -> bool:
    pointers = [int(value) for value in topology.optional_values("POINTERS")]
    return _amber_pointer_value(pointers, AMBER_POINTER_IFBOX_INDEX) > 0 or (
        "BOX_DIMENSIONS" in topology.flags
    )


_ELEMENT_SYMBOLS: tuple[str, ...] = (
    "",
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt",
    "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
_ELEMENT_MASSES: dict[str, float] = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.012, "B": 10.811,
    "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Ne": 20.180,
    "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974,
    "S": 32.06, "Cl": 35.45, "Ar": 39.948, "K": 39.098, "Ca": 40.078,
    "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938,
    "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38,
    "Ga": 69.723, "Ge": 72.630, "As": 74.922, "Se": 78.971, "Br": 79.904,
    "Kr": 83.798, "Rb": 85.468, "Sr": 87.62, "Y": 88.906, "Zr": 91.224,
    "Nb": 92.906, "Mo": 95.95, "Tc": 98.0, "Ru": 101.07, "Rh": 102.906,
    "Pd": 106.42, "Ag": 107.868, "Cd": 112.414, "In": 114.818, "Sn": 118.710,
    "Sb": 121.760, "Te": 127.60, "I": 126.904, "Xe": 131.293, "Cs": 132.905,
    "Ba": 137.327, "La": 138.905, "Ce": 140.116, "Pr": 140.908, "Nd": 144.242,
    "Pm": 145.0, "Sm": 150.36, "Eu": 151.964, "Gd": 157.25, "Tb": 158.925,
    "Dy": 162.500, "Ho": 164.930, "Er": 167.259, "Tm": 168.934, "Yb": 173.045,
    "Lu": 174.967, "Hf": 178.49, "Ta": 180.948, "W": 183.84, "Re": 186.207,
    "Os": 190.23, "Ir": 192.217, "Pt": 195.084, "Au": 196.967, "Hg": 200.592,
    "Tl": 204.38, "Pb": 207.2, "Bi": 208.980, "Po": 209.0, "At": 210.0,
    "Rn": 222.0, "Fr": 223.0, "Ra": 226.0, "Ac": 227.0, "Th": 232.038,
    "Pa": 231.036, "U": 238.029, "Np": 237.0, "Pu": 244.0, "Am": 243.0,
    "Cm": 247.0, "Bk": 247.0, "Cf": 251.0, "Es": 252.0, "Fm": 257.0,
    "Md": 258.0, "No": 259.0, "Lr": 266.0, "Rf": 267.0, "Db": 268.0,
    "Sg": 269.0, "Bh": 270.0, "Hs": 277.0, "Mt": 278.0, "Ds": 281.0,
    "Rg": 282.0, "Cn": 285.0, "Nh": 286.0, "Fl": 289.0, "Mc": 290.0,
    "Lv": 293.0, "Ts": 294.0, "Og": 294.0,
}
_LEGACY_TWO_LETTER_SYMBOLS = ("CL", "BR", "NA", "MG", "ZN", "FE", "CA")
_ION_SYMBOL_ALIASES = {
    "SOD": "Na",
    "POT": "K",
    "CHL": "Cl",
    "CES": "Cs",
    "BAR": "Ba",
    "LIT": "Li",
    "RUB": "Rb",
}


def _element_from_atomic_number(atomic_number: int) -> str | None:
    if isinstance(atomic_number, bool) or not isinstance(atomic_number, (int, np.integer)):
        msg = f"atomic_number must be an integer, got {atomic_number!r}"
        raise ValueError(msg)
    number = int(atomic_number)
    if number <= 0:
        return None
    if number >= len(_ELEMENT_SYMBOLS):
        msg = f"atomic_number out of supported range [1, {len(_ELEMENT_SYMBOLS) - 1}]: {number}"
        raise ValueError(msg)
    return _ELEMENT_SYMBOLS[number]


def _two_letter_mass_matches(symbol: str, mass: float, fallback_symbol: str = "") -> bool:
    expected = _ELEMENT_MASSES[symbol]
    # Keep He tight enough to reject both 3.024 Da and 4.032 Da HMR hydrogens.
    tolerance = 0.02 if symbol == "He" else max(0.5, 0.05 * expected)
    delta = abs(mass - expected)
    if delta > tolerance:
        return False
    fallback_mass = _ELEMENT_MASSES.get(fallback_symbol)
    return fallback_mass is None or delta < abs(mass - fallback_mass)


def _infer_symbol_with_mass(text: str, atom_type_text: str, mass: float) -> str | None:
    matches: list[tuple[float, int, int, str]] = []
    for priority, candidate in enumerate((text, atom_type_text)):
        if not candidate:
            continue
        first_symbol = candidate[0].upper() if candidate[0].isalpha() else ""
        if len(candidate) >= 2 and candidate[:2].isalpha():
            two_letter = candidate[:2].title()
            if two_letter in _ELEMENT_MASSES and _two_letter_mass_matches(
                two_letter, mass, first_symbol
            ):
                matches.append(
                    (abs(mass - _ELEMENT_MASSES[two_letter]), priority, 0, two_letter)
                )
        if len(candidate) >= 3:
            alias_symbol = _ION_SYMBOL_ALIASES.get(candidate[:3])
            if alias_symbol is not None and _two_letter_mass_matches(
                alias_symbol, mass, first_symbol
            ):
                matches.append(
                    (abs(mass - _ELEMENT_MASSES[alias_symbol]), priority, 0, alias_symbol)
                )
        if first_symbol in _ELEMENT_MASSES:
            matches.append((abs(mass - _ELEMENT_MASSES[first_symbol]), priority, 1, first_symbol))
    if not matches:
        return None
    matches.sort()
    return matches[0][3]


def _parmed_atom_symbol(atom: Any) -> str:
    name = getattr(atom, "name", "")
    atom_type = getattr(atom, "type", "")
    raw_mass = getattr(atom, "mass", None)
    mass = None if raw_mass is None else float(raw_mass)
    raw_atomic_number = getattr(atom, "atomic_number", None)
    try:
        return _infer_symbol(name, atom_type, mass=mass, atomic_number=raw_atomic_number)
    except ValueError as exc:
        msg = f"invalid atomic_number for atom {name!r}: {exc}"
        raise TopologyImportError(msg) from exc


def _amber_atomic_numbers(topology: AmberPrmtop, *, atom_count: int) -> np.ndarray | None:
    if "ATOMIC_NUMBER" not in topology.flags:
        return None
    raw_values = topology.values("ATOMIC_NUMBER")
    if len(raw_values) != atom_count:
        msg = "unsupported_terms:amber_malformed_atom_arrays"
        raise TopologyImportError(msg)
    numbers: list[int] = []
    for raw in raw_values:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            msg = "unsupported_terms:amber_malformed_atom_arrays"
            raise TopologyImportError(msg)
        value = int(raw)
        if value >= len(_ELEMENT_SYMBOLS):
            msg = "unsupported_terms:amber_malformed_atom_arrays"
            raise TopologyImportError(msg)
        numbers.append(value)
    return np.asarray(numbers, dtype=np.int32)


def _infer_symbol(
    atom_name: str,
    atom_type: str = "",
    *,
    mass: float | None = None,
    atomic_number: int | None = None,
) -> str:
    if atomic_number is not None:
        resolved = _element_from_atomic_number(atomic_number)
        if resolved is not None:
            return resolved

    text = str(atom_name or atom_type).strip().upper().lstrip("0123456789")
    atom_type_text = str(atom_type).strip().upper().lstrip("0123456789")
    resolved_mass = None if mass is None else float(mass)
    if resolved_mass is not None and math.isfinite(resolved_mass) and resolved_mass > 0.0:
        symbol = _infer_symbol_with_mass(text, atom_type_text, resolved_mass)
        if symbol is not None:
            return symbol
    else:
        for candidate in (text, atom_type_text):
            if candidate.startswith(_LEGACY_TWO_LETTER_SYMBOLS):
                return candidate[:2].title()
    for character in text or atom_type_text:
        if character.isalpha():
            return character.upper()
    return "C"


def _amber_atom_count(topology: AmberPrmtop) -> int:
    pointers = topology.values("POINTERS")
    atom_count = int(pointers[0]) if pointers else 0
    if atom_count <= 0:
        msg = "unsupported_terms:amber_malformed_atom_arrays"
        raise TopologyImportError(msg)
    return atom_count


def _validate_amber_atom_arrays(
    *,
    atom_count: int,
    atom_names: np.ndarray,
    atom_types: np.ndarray,
    charges: np.ndarray,
    masses: np.ndarray,
    type_indices: np.ndarray,
) -> None:
    for values in (atom_names, atom_types, charges, masses, type_indices):
        if int(np.asarray(values).shape[0]) != atom_count:
            msg = "unsupported_terms:amber_malformed_atom_arrays"
            raise TopologyImportError(msg)
    if not np.all(np.isfinite(charges)):
        msg = "unsupported_terms:amber_malformed_atom_arrays"
        raise TopologyImportError(msg)
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0.0):
        msg = "unsupported_terms:amber_malformed_atom_arrays"
        raise TopologyImportError(msg)


def _amber_residue_arrays(
    topology: AmberPrmtop,
    atom_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    has_labels = "RESIDUE_LABEL" in topology.flags
    has_pointers = "RESIDUE_POINTER" in topology.flags
    if not has_labels and not has_pointers:
        return (
            np.asarray(["SYS"] * atom_count, dtype=str),
            np.ones((atom_count,), dtype=np.int32),
            np.asarray(["A"] * atom_count, dtype=str),
        )
    labels = [str(item).strip() or "SYS" for item in topology.optional_values("RESIDUE_LABEL")]
    pointers = [int(item) for item in topology.optional_values("RESIDUE_POINTER")]
    if (
        not labels
        or not pointers
        or len(labels) != len(pointers)
        or pointers[0] != 1
        or any(pointer < 1 or pointer > atom_count for pointer in pointers)
        or any(
            next_pointer <= pointer
            for pointer, next_pointer in zip(pointers, pointers[1:], strict=False)
        )
    ):
        msg = "unsupported_terms:amber_malformed_residues"
        raise TopologyImportError(msg)
    starts = [pointer - 1 for pointer in pointers] + [atom_count]
    residue_names: list[str] = []
    residue_ids: list[int] = []
    residue_ranges = zip(labels, starts[:-1], starts[1:], strict=True)
    for residue_index, (name, start, stop) in enumerate(residue_ranges, start=1):
        count = max(0, stop - start)
        residue_names.extend([name] * count)
        residue_ids.extend([residue_index] * count)
    if len(residue_names) != atom_count:
        msg = "unsupported_terms:amber_malformed_residues"
        raise TopologyImportError(msg)
    return (
        np.asarray(residue_names, dtype=str),
        np.asarray(residue_ids, dtype=np.int32),
        np.asarray(["A"] * atom_count, dtype=str),
    )


def _amber_bonds(
    topology: AmberPrmtop,
    *,
    atom_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    triples = _amber_index_parameter_records(
        topology.optional_values("BONDS_INC_HYDROGEN"),
        width=3,
        blocker="unsupported_terms:amber_malformed_bond_parameters",
    ) + _amber_index_parameter_records(
        topology.optional_values("BONDS_WITHOUT_HYDROGEN"),
        width=3,
        blocker="unsupported_terms:amber_malformed_bond_parameters",
    )
    force_constants = np.asarray(topology.optional_values("BOND_FORCE_CONSTANT"), dtype=np.float32)
    lengths = np.asarray(topology.optional_values("BOND_EQUIL_VALUE"), dtype=np.float32)
    _validate_amber_finite_parameter_arrays(
        "unsupported_terms:amber_malformed_bond_parameters",
        force_constants,
        lengths,
    )
    bonds: list[tuple[int, int]] = []
    k_values: list[float] = []
    length_values: list[float] = []
    for i_raw, j_raw, parameter_index in triples:
        _validate_amber_raw_atom_indices(
            (i_raw, j_raw),
            atom_count=atom_count,
            blocker="unsupported_terms:amber_malformed_bond_parameters",
        )
        bonds.append((i_raw // 3, j_raw // 3))
        param = parameter_index - 1
        if param < 0 or param >= force_constants.shape[0] or param >= lengths.shape[0]:
            msg = "unsupported_terms:amber_malformed_bond_parameters"
            raise TopologyImportError(msg)
        k_values.append(2.0 * float(force_constants[param]) * KCAL_TO_KJ)
        length_values.append(float(lengths[param]))
    return (
        np.asarray(bonds, dtype=np.int32).reshape((-1, 2)),
        np.asarray(k_values, dtype=np.float32),
        np.asarray(length_values, dtype=np.float32),
    )


def _amber_angles(
    topology: AmberPrmtop,
    *,
    atom_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    records = _amber_index_parameter_records(
        topology.optional_values("ANGLES_INC_HYDROGEN"),
        width=4,
        blocker="unsupported_terms:amber_malformed_angle_parameters",
    ) + _amber_index_parameter_records(
        topology.optional_values("ANGLES_WITHOUT_HYDROGEN"),
        width=4,
        blocker="unsupported_terms:amber_malformed_angle_parameters",
    )
    force_constants = np.asarray(topology.optional_values("ANGLE_FORCE_CONSTANT"), dtype=np.float32)
    theta = np.asarray(topology.optional_values("ANGLE_EQUIL_VALUE"), dtype=np.float32)
    _validate_amber_finite_parameter_arrays(
        "unsupported_terms:amber_malformed_angle_parameters",
        force_constants,
        theta,
    )
    angles: list[tuple[int, int, int]] = []
    k_values: list[float] = []
    theta_values: list[float] = []
    for i_raw, j_raw, k_raw, parameter_index in records:
        _validate_amber_raw_atom_indices(
            (i_raw, j_raw, k_raw),
            atom_count=atom_count,
            blocker="unsupported_terms:amber_malformed_angle_parameters",
        )
        angles.append((i_raw // 3, j_raw // 3, k_raw // 3))
        param = parameter_index - 1
        if param < 0 or param >= force_constants.shape[0] or param >= theta.shape[0]:
            msg = "unsupported_terms:amber_malformed_angle_parameters"
            raise TopologyImportError(msg)
        k_values.append(2.0 * float(force_constants[param]) * KCAL_TO_KJ)
        theta_values.append(float(theta[param]))
    return (
        np.asarray(angles, dtype=np.int32).reshape((-1, 3)),
        np.asarray(k_values, dtype=np.float32),
        np.asarray(theta_values, dtype=np.float32),
    )


def _amber_dihedrals(
    topology: AmberPrmtop,
    *,
    atom_count: int,
    improper: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[tuple[int, int], tuple[float, float]],
]:
    records = _amber_index_parameter_records(
        topology.optional_values("DIHEDRALS_INC_HYDROGEN"),
        width=5,
        blocker="unsupported_terms:amber_malformed_dihedral_parameters",
    ) + _amber_index_parameter_records(
        topology.optional_values("DIHEDRALS_WITHOUT_HYDROGEN"),
        width=5,
        blocker="unsupported_terms:amber_malformed_dihedral_parameters",
    )
    force_constants = np.asarray(
        topology.optional_values("DIHEDRAL_FORCE_CONSTANT"),
        dtype=np.float32,
    )
    periodicity = np.asarray(topology.optional_values("DIHEDRAL_PERIODICITY"), dtype=np.float32)
    phase = np.asarray(topology.optional_values("DIHEDRAL_PHASE"), dtype=np.float32)
    _validate_amber_finite_parameter_arrays(
        "unsupported_terms:amber_malformed_dihedral_parameters",
        force_constants,
        periodicity,
        phase,
    )
    selected: list[tuple[int, int, int, int]] = []
    k_values: list[float] = []
    periodicity_values: list[float] = []
    phase_values: list[float] = []
    one_four_scaling: dict[tuple[int, int], tuple[float, float]] = {}
    scee_values = np.asarray(topology.optional_values("SCEE_SCALE_FACTOR"), dtype=np.float64)
    scnb_values = np.asarray(topology.optional_values("SCNB_SCALE_FACTOR"), dtype=np.float64)
    for i_raw, j_raw, k_raw, l_raw, parameter_index in records:
        _validate_amber_raw_atom_indices(
            (i_raw, j_raw),
            atom_count=atom_count,
            blocker="unsupported_terms:amber_malformed_dihedral_parameters",
        )
        _validate_amber_raw_atom_indices(
            (k_raw, l_raw),
            atom_count=atom_count,
            blocker="unsupported_terms:amber_malformed_dihedral_parameters",
            allow_signed=True,
        )
        is_improper = l_raw < 0
        if is_improper != improper:
            continue
        atoms = (i_raw // 3, j_raw // 3, abs(k_raw) // 3, abs(l_raw) // 3)
        selected.append(atoms)
        param = parameter_index - 1
        if (
            param < 0
            or param >= force_constants.shape[0]
            or param >= periodicity.shape[0]
            or param >= phase.shape[0]
        ):
            msg = "unsupported_terms:amber_malformed_dihedral_parameters"
            raise TopologyImportError(msg)
        k_values.append(float(force_constants[param]) * KCAL_TO_KJ)
        periodicity_values.append(float(abs(periodicity[param])))
        phase_values.append(float(phase[param]))
        if not improper and k_raw >= 0 and l_raw >= 0:
            pair = _normalize_pair(atoms[0], atoms[3])
            scale = _amber_14_scale_for_parameter(
                param,
                scee_values=scee_values,
                scnb_values=scnb_values,
            )
            previous = one_four_scaling.get(pair)
            if previous is not None and not np.allclose(previous, scale, rtol=0.0, atol=1.0e-8):
                msg = "unsupported_terms:amber_conflicting_14_scaling"
                raise TopologyImportError(msg)
            one_four_scaling[pair] = scale
    return (
        np.asarray(selected, dtype=np.int32).reshape((-1, 4)),
        np.asarray(k_values, dtype=np.float32),
        np.asarray(periodicity_values, dtype=np.float32),
        np.asarray(phase_values, dtype=np.float32),
        one_four_scaling,
    )


def _amber_index_parameter_records(
    values: Sequence[int] | Sequence[float],
    *,
    width: int,
    blocker: str,
) -> list[tuple[int, ...]]:
    if not values:
        return []
    ints = [int(value) for value in values]
    if len(ints) % width:
        raise TopologyImportError(blocker)
    return [tuple(ints[index : index + width]) for index in range(0, len(ints), width)]


def _validate_amber_finite_parameter_arrays(blocker: str, *arrays: np.ndarray) -> None:
    for array in arrays:
        if array.size and not np.all(np.isfinite(array)):
            raise TopologyImportError(blocker)


def _validate_amber_raw_atom_indices(
    raw_indices: Sequence[int],
    *,
    atom_count: int,
    blocker: str,
    allow_signed: bool = False,
) -> None:
    for raw_index in raw_indices:
        if raw_index < 0 and not allow_signed:
            raise TopologyImportError(blocker)
        abs_index = abs(int(raw_index))
        if abs_index % 3 or abs_index // 3 >= atom_count:
            raise TopologyImportError(blocker)


def _amber_lj_self_parameters(
    topology: AmberPrmtop,
    atom_type_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pointers = topology.values("POINTERS")
    ntypes = int(pointers[1]) if len(pointers) > 1 else int(np.max(atom_type_indices))
    _validate_amber_atom_type_indices(atom_type_indices, ntypes)
    nb_index, acoef, bcoef = _amber_lj_arrays(topology, ntypes)
    type_sigma = np.zeros((ntypes,), dtype=np.float32)
    type_epsilon = np.zeros((ntypes,), dtype=np.float32)
    for type_id in range(1, ntypes + 1):
        packed_index = int(nb_index[(type_id - 1) * ntypes + (type_id - 1)])
        if packed_index <= 0:
            msg = "unsupported_terms:amber_10_12_nonbonded"
            raise TopologyImportError(msg)
        a, b = _amber_lj_coefficients(packed_index, acoef, bcoef)
        if a <= 0.0 or b <= 0.0:
            type_sigma[type_id - 1] = 1.0
            type_epsilon[type_id - 1] = 0.0
            continue
        sigma_value = float((a / b) ** (1.0 / 6.0))
        epsilon_value = float((b * b / (4.0 * a)) * KCAL_TO_KJ)
        _validate_amber_lj_outputs(
            np.asarray([sigma_value], dtype=np.float64),
            np.asarray([epsilon_value], dtype=np.float64),
        )
        type_sigma[type_id - 1] = sigma_value
        type_epsilon[type_id - 1] = epsilon_value
    _validate_amber_lj_outputs(type_sigma, type_epsilon)
    _check_amber_lj_combining_rules(
        topology,
        type_sigma,
        type_epsilon,
        ntypes,
        nb_index=nb_index,
        acoef=acoef,
        bcoef=bcoef,
    )
    indices = atom_type_indices.astype(np.int32) - 1
    return type_sigma[indices], type_epsilon[indices]


def _check_amber_lj_combining_rules(
    topology: AmberPrmtop,
    type_sigma: np.ndarray,
    type_epsilon: np.ndarray,
    ntypes: int,
    *,
    nb_index: np.ndarray | None = None,
    acoef: np.ndarray | None = None,
    bcoef: np.ndarray | None = None,
) -> None:
    if nb_index is None or acoef is None or bcoef is None:
        nb_index, acoef, bcoef = _amber_lj_arrays(topology, ntypes)
    hbond_zero = _amber_hbond_coefficients_are_zero(topology)
    type_contexts: dict[int, dict[str, Any]] | None = None
    for type_i in range(1, ntypes + 1):
        for type_j in range(1, ntypes + 1):
            packed_index = int(nb_index[(type_i - 1) * ntypes + (type_j - 1)])
            if packed_index <= 0 and type_contexts is None:
                type_contexts = _amber_all_atom_type_contexts(topology)
            sigma_ij, epsilon_ij = _amber_lj_type_pair_parameters(
                topology,
                type_i,
                type_j,
                ntypes=ntypes,
                nb_index=nb_index,
                acoef=acoef,
                bcoef=bcoef,
                hbond_zero=hbond_zero,
                type_contexts=type_contexts,
            )
            expected_sigma = 0.5 * (float(type_sigma[type_i - 1]) + float(type_sigma[type_j - 1]))
            expected_epsilon = (
                float(type_epsilon[type_i - 1]) * float(type_epsilon[type_j - 1])
            ) ** 0.5
            if epsilon_ij == 0.0 and expected_epsilon == 0.0:
                continue
            if not (
                np.isclose(sigma_ij, expected_sigma, rtol=1.0e-5, atol=1.0e-6)
                and np.isclose(epsilon_ij, expected_epsilon, rtol=1.0e-5, atol=1.0e-6)
            ):
                msg = "unsupported_terms:amber_modified_lj_pair_parameters"
                raise TopologyImportError(msg)


def _amber_lj_pair_parameters(
    topology: AmberPrmtop,
    atom_type_indices: np.ndarray,
    i: int,
    j: int,
    *,
    ntypes: int | None = None,
    nb_index: np.ndarray | None = None,
    acoef: np.ndarray | None = None,
    bcoef: np.ndarray | None = None,
    hbond_zero: bool | None = None,
    type_contexts: dict[int, dict[str, Any]] | None = None,
) -> tuple[float, float]:
    type_i = int(atom_type_indices[i])
    type_j = int(atom_type_indices[j])
    return _amber_lj_type_pair_parameters(
        topology,
        type_i,
        type_j,
        ntypes=ntypes,
        nb_index=nb_index,
        acoef=acoef,
        bcoef=bcoef,
        hbond_zero=hbond_zero,
        type_contexts=type_contexts,
    )


def _amber_lj_type_pair_parameters(
    topology: AmberPrmtop,
    type_i: int,
    type_j: int,
    *,
    ntypes: int | None = None,
    nb_index: np.ndarray | None = None,
    acoef: np.ndarray | None = None,
    bcoef: np.ndarray | None = None,
    hbond_zero: bool | None = None,
    type_contexts: dict[int, dict[str, Any]] | None = None,
) -> tuple[float, float]:
    if ntypes is None:
        pointers = topology.values("POINTERS")
        ntypes = int(pointers[1]) if len(pointers) > 1 else max(type_i, type_j)
    if type_i <= 0 or type_i > ntypes or type_j <= 0 or type_j > ntypes:
        msg = "unsupported_terms:amber_malformed_atom_types"
        raise TopologyImportError(msg)
    if nb_index is None or acoef is None or bcoef is None:
        nb_index, acoef, bcoef = _amber_lj_arrays(topology, ntypes)
    packed_index = int(nb_index[(type_i - 1) * ntypes + (type_j - 1)])
    if packed_index <= 0:
        if _amber_zero_lj_negative_pair_detail(
            topology,
            type_i=type_i,
            type_j=type_j,
            ntypes=ntypes,
            nb_index=nb_index,
            acoef=acoef,
            bcoef=bcoef,
            hbond_zero=hbond_zero,
            type_contexts=type_contexts,
        ):
            return 1.0, 0.0
        msg = "unsupported_terms:amber_10_12_nonbonded"
        raise TopologyImportError(msg)
    a, b = _amber_lj_coefficients(packed_index, acoef, bcoef)
    if a == 0.0 and b == 0.0:
        return 1.0, 0.0
    if a <= 0.0 or b <= 0.0:
        msg = "unsupported_terms:amber_nonpositive_lj_pair_parameters"
        raise TopologyImportError(msg)
    sigma = float((a / b) ** (1.0 / 6.0))
    epsilon = float((b * b / (4.0 * a)) * KCAL_TO_KJ)
    _validate_amber_lj_outputs(
        np.asarray([sigma], dtype=np.float64),
        np.asarray([epsilon], dtype=np.float64),
    )
    return sigma, epsilon


def _amber_allowed_negative_lj_pair_policy(topology: AmberPrmtop) -> dict[str, Any]:
    pointers = topology.values("POINTERS")
    ntypes = int(pointers[1]) if len(pointers) > 1 else 0
    if ntypes <= 0:
        return {}
    nb_index, acoef, bcoef = _amber_lj_arrays(topology, ntypes)
    hbond_zero = _amber_hbond_coefficients_are_zero(topology)
    type_contexts: dict[int, dict[str, Any]] | None = None
    pairs: list[dict[str, Any]] = []
    for type_i in range(1, ntypes + 1):
        for type_j in range(1, ntypes + 1):
            packed_index = int(nb_index[(type_i - 1) * ntypes + (type_j - 1)])
            if packed_index > 0:
                continue
            if type_contexts is None:
                type_contexts = _amber_all_atom_type_contexts(topology)
            detail = _amber_zero_lj_negative_pair_detail(
                topology,
                type_i=type_i,
                type_j=type_j,
                ntypes=ntypes,
                nb_index=nb_index,
                acoef=acoef,
                bcoef=bcoef,
                hbond_zero=hbond_zero,
                type_contexts=type_contexts,
            )
            if detail is not None:
                pairs.append(detail)
    if not pairs:
        return {}
    return {
        "status": "allowed_zero_lj_water_pairs",
        "reason": (
            "negative NONBONDED_PARM_INDEX entries are accepted only for water O/H "
            "type pairs with zero HBOND coefficients and zero standard mixed LJ epsilon"
        ),
        "affected_type_pairs": pairs,
    }


def _amber_zero_lj_negative_pair_detail(
    topology: AmberPrmtop,
    *,
    type_i: int,
    type_j: int,
    ntypes: int,
    nb_index: np.ndarray,
    acoef: np.ndarray,
    bcoef: np.ndarray,
    hbond_zero: bool | None = None,
    type_contexts: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if hbond_zero is None:
        hbond_zero = _amber_hbond_coefficients_are_zero(topology)
    if not hbond_zero:
        return None
    if type_contexts is None:
        type_contexts = _amber_all_atom_type_contexts(topology)
    context_i = _amber_atom_type_context(topology, type_i, contexts=type_contexts)
    context_j = _amber_atom_type_context(topology, type_j, contexts=type_contexts)
    symbols = {context_i["symbol"], context_j["symbol"]}
    if symbols != {"O", "H"}:
        return None
    if not (
        _amber_atom_type_context_is_water(context_i)
        and _amber_atom_type_context_is_water(context_j)
    ):
        return None
    epsilon_i = _amber_lj_self_epsilon(type_i, ntypes, nb_index, acoef, bcoef)
    epsilon_j = _amber_lj_self_epsilon(type_j, ntypes, nb_index, acoef, bcoef)
    mixed_epsilon = float((epsilon_i * epsilon_j) ** 0.5)
    if not np.isclose(mixed_epsilon, 0.0, rtol=0.0, atol=1.0e-12):
        return None
    return {
        "type_i": int(type_i),
        "type_j": int(type_j),
        "atom_types_i": context_i["atom_types"],
        "atom_types_j": context_j["atom_types"],
        "residue_names_i": context_i["residue_names"],
        "residue_names_j": context_j["residue_names"],
        "symbols": sorted(symbols),
        "mixed_epsilon_kj_mol": mixed_epsilon,
    }


def _amber_hbond_coefficients_are_zero(topology: AmberPrmtop) -> bool:
    hbond_acoef = np.asarray(topology.optional_values("HBOND_ACOEF"), dtype=np.float64)
    hbond_bcoef = np.asarray(topology.optional_values("HBOND_BCOEF"), dtype=np.float64)
    return not (
        (hbond_acoef.size and np.any(np.abs(hbond_acoef) > 0.0))
        or (hbond_bcoef.size and np.any(np.abs(hbond_bcoef) > 0.0))
    )


def _amber_lj_self_epsilon(
    type_id: int,
    ntypes: int,
    nb_index: np.ndarray,
    acoef: np.ndarray,
    bcoef: np.ndarray,
) -> float:
    packed_index = int(nb_index[(type_id - 1) * ntypes + (type_id - 1)])
    if packed_index <= 0:
        msg = "unsupported_terms:amber_10_12_nonbonded"
        raise TopologyImportError(msg)
    a, b = _amber_lj_coefficients(packed_index, acoef, bcoef)
    if a <= 0.0 or b <= 0.0:
        return 0.0
    return float((b * b / (4.0 * a)) * KCAL_TO_KJ)


def _amber_all_atom_type_contexts(topology: AmberPrmtop) -> dict[int, dict[str, Any]]:
    atom_count = _amber_atom_count(topology)
    type_indices = np.asarray(topology.values("ATOM_TYPE_INDEX"), dtype=np.int32)
    atom_names = [str(item).strip() for item in topology.values("ATOM_NAME")]
    atom_type_values = topology.optional_values("AMBER_ATOM_TYPE")
    if atom_type_values:
        atom_types = [str(item).strip() for item in atom_type_values]
    else:
        atom_types = [str(item) for item in type_indices.tolist()]
    masses: np.ndarray | None = None
    if "MASS" in topology.flags:
        masses = np.asarray(topology.values("MASS"), dtype=np.float32)
        if masses.shape[0] != atom_count or not np.all(np.isfinite(masses)):
            msg = "unsupported_terms:amber_malformed_atom_arrays"
            raise TopologyImportError(msg)
    atomic_numbers = _amber_atomic_numbers(topology, atom_count=atom_count)
    residue_names = _amber_residue_arrays(topology, atom_count)[0]
    grouped: dict[int, list[int]] = {}
    for index, type_id in enumerate(type_indices.tolist()):
        grouped.setdefault(type_id, []).append(index)
    contexts: dict[int, dict[str, Any]] = {}
    for type_id, selected in grouped.items():
        symbols = {
            _infer_symbol(
                atom_names[index],
                atom_types[index],
                mass=None if masses is None else float(masses[index]),
                atomic_number=None if atomic_numbers is None else int(atomic_numbers[index]),
            ).upper()
            for index in selected
        }
        symbol = symbols.pop() if len(symbols) == 1 else ""
        contexts[int(type_id)] = {
            "type_id": int(type_id),
            "atom_types": sorted({atom_types[index] for index in selected}),
            "atom_names": sorted({atom_names[index] for index in selected}),
            "residue_names": sorted(
                {str(residue_names[index]).strip().upper() for index in selected}
            ),
            "symbol": symbol,
            "atom_count": int(len(selected)),
        }
    return contexts


def _amber_atom_type_context(
    topology: AmberPrmtop,
    type_id: int,
    *,
    contexts: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if contexts is None:
        contexts = _amber_all_atom_type_contexts(topology)
    context = contexts.get(int(type_id))
    if context is None:
        msg = "unsupported_terms:amber_malformed_atom_types"
        raise TopologyImportError(msg)
    return context


def _amber_atom_type_context_is_water(context: dict[str, Any]) -> bool:
    residue_names = set(context["residue_names"])
    return bool(residue_names) and residue_names <= AMBER_WATER_RESIDUES


def _amber_14_scale_for_parameter(
    parameter_index: int,
    *,
    scee_values: np.ndarray,
    scnb_values: np.ndarray,
) -> tuple[float, float]:
    scee = _amber_scale_denominator(
        "SCEE_SCALE_FACTOR",
        scee_values,
        parameter_index,
        1.0 / STANDARD_AMBER_14_ELECTROSTATIC_SCALE,
    )
    scnb = _amber_scale_denominator(
        "SCNB_SCALE_FACTOR",
        scnb_values,
        parameter_index,
        1.0 / STANDARD_AMBER_14_LJ_SCALE,
    )
    return 1.0 / scee, 1.0 / scnb


def _amber_scale_denominator(
    flag_name: str,
    values: np.ndarray,
    parameter_index: int,
    default: float,
) -> float:
    if values.size == 0:
        return float(default)
    if parameter_index >= values.shape[0]:
        msg = "unsupported_terms:amber_incomplete_14_scaling"
        raise TopologyImportError(msg)
    value = float(values[parameter_index])
    if not np.isfinite(value) or value <= 0.0:
        msg = "unsupported_terms:amber_invalid_14_scaling"
        raise TopologyImportError(msg)
    return value


def _validate_amber_atom_type_indices(atom_type_indices: np.ndarray, ntypes: int) -> None:
    if ntypes <= 0:
        msg = "unsupported_terms:amber_malformed_atom_types"
        raise TopologyImportError(msg)
    indices = np.asarray(atom_type_indices, dtype=np.int32)
    if indices.size and (np.any(indices <= 0) or np.any(indices > ntypes)):
        msg = "unsupported_terms:amber_malformed_atom_types"
        raise TopologyImportError(msg)


def _amber_lj_arrays(
    topology: AmberPrmtop,
    ntypes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nb_index = np.asarray(topology.values("NONBONDED_PARM_INDEX"), dtype=np.int32)
    if nb_index.shape[0] != ntypes * ntypes:
        msg = "unsupported_terms:amber_malformed_lj_parameters"
        raise TopologyImportError(msg)
    acoef = np.asarray(topology.values("LENNARD_JONES_ACOEF"), dtype=np.float64)
    bcoef = np.asarray(topology.values("LENNARD_JONES_BCOEF"), dtype=np.float64)
    if not np.all(np.isfinite(acoef)) or not np.all(np.isfinite(bcoef)):
        msg = "unsupported_terms:amber_malformed_lj_parameters"
        raise TopologyImportError(msg)
    return (
        nb_index,
        acoef,
        bcoef,
    )


def _amber_lj_coefficients(
    packed_index: int,
    acoef: np.ndarray,
    bcoef: np.ndarray,
) -> tuple[float, float]:
    if packed_index > min(acoef.shape[0], bcoef.shape[0]):
        msg = "unsupported_terms:amber_malformed_lj_parameters"
        raise TopologyImportError(msg)
    a = float(acoef[packed_index - 1])
    b = float(bcoef[packed_index - 1])
    if not np.isfinite(a) or not np.isfinite(b):
        msg = "unsupported_terms:amber_malformed_lj_parameters"
        raise TopologyImportError(msg)
    return a, b


def _validate_amber_lj_outputs(*arrays: np.ndarray) -> None:
    float32_max = float(np.finfo(np.float32).max)
    for array in arrays:
        values = np.asarray(array)
        if values.size and (
            not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > float32_max)
        ):
            msg = "unsupported_terms:amber_malformed_lj_parameters"
            raise TopologyImportError(msg)


def _amber_excluded_pairs(
    topology: AmberPrmtop,
    *,
    atom_count: int,
) -> set[tuple[int, int]] | None:
    has_counts = "NUMBER_EXCLUDED_ATOMS" in topology.flags
    has_values = "EXCLUDED_ATOMS_LIST" in topology.flags
    if not has_counts and not has_values:
        return None
    counts = [int(value) for value in topology.optional_values("NUMBER_EXCLUDED_ATOMS")]
    values = [int(value) for value in topology.optional_values("EXCLUDED_ATOMS_LIST")]
    if len(counts) != atom_count:
        msg = "unsupported_terms:amber_malformed_exclusions"
        raise TopologyImportError(msg)
    if any(count < 0 for count in counts):
        msg = "unsupported_terms:amber_malformed_exclusions"
        raise TopologyImportError(msg)
    expected = sum(counts)
    if expected != len(values):
        msg = "unsupported_terms:amber_malformed_exclusions"
        raise TopologyImportError(msg)
    pairs: set[tuple[int, int]] = set()
    offset = 0
    for atom_index, count in enumerate(counts):
        for excluded_atom in values[offset : offset + count]:
            if excluded_atom < 0:
                msg = "unsupported_terms:amber_malformed_exclusions"
                raise TopologyImportError(msg)
            if excluded_atom == 0:
                continue
            if excluded_atom > atom_count or excluded_atom == atom_index + 1:
                msg = "unsupported_terms:amber_malformed_exclusions"
                raise TopologyImportError(msg)
            pairs.add(_normalize_pair(atom_index, excluded_atom - 1))
        offset += count
    return pairs


def _amber_14_scaling_metadata(
    topology: AmberPrmtop,
    one_four_scaling: dict[tuple[int, int], tuple[float, float]],
) -> dict[str, Any]:
    electrostatic = sorted({round(float(scale[0]), 10) for scale in one_four_scaling.values()})
    lj = sorted({round(float(scale[1]), 10) for scale in one_four_scaling.values()})
    return {
        "source": _amber_14_scaling_source(topology),
        "one_four_pair_count": int(len(one_four_scaling)),
        "electrostatic_scale_values": electrostatic,
        "lj_scale_values": lj,
    }


def _amber_14_scaling_source(topology: AmberPrmtop) -> str:
    has_scee = "SCEE_SCALE_FACTOR" in topology.flags
    has_scnb = "SCNB_SCALE_FACTOR" in topology.flags
    if has_scee and has_scnb:
        return "topology_scee_scnb"
    if has_scee:
        return "topology_scee_standard_scnb"
    if has_scnb:
        return "standard_scee_topology_scnb"
    return "standard_amber_fallback"


def _amber_exceptions(
    *,
    topology: AmberPrmtop,
    bonds: np.ndarray,
    angles: np.ndarray,
    excluded_pairs: set[tuple[int, int]] | None,
    one_four_scaling: dict[tuple[int, int], tuple[float, float]],
    charges: np.ndarray,
    type_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if excluded_pairs is None:
        excluded_pairs = _normalized_pairs(bonds) | _pairs_from_angles(angles)
    exceptions: dict[tuple[int, int], tuple[float, float, float]] = {
        pair: (0.0, 0.0, 0.0) for pair in excluded_pairs
    }
    if one_four_scaling:
        pointers = topology.values("POINTERS")
        ntypes = int(pointers[1]) if len(pointers) > 1 else int(np.max(type_indices))
        _validate_amber_atom_type_indices(type_indices, ntypes)
        nb_index, acoef, bcoef = _amber_lj_arrays(topology, ntypes)
        hbond_zero = _amber_hbond_coefficients_are_zero(topology)
        type_contexts: dict[int, dict[str, Any]] | None = None
        pair_param_cache: dict[tuple[int, int], tuple[float, float]] = {}
        for (i, j), (electrostatic_scale, lj_scale) in sorted(one_four_scaling.items()):
            type_i = int(type_indices[i])
            type_j = int(type_indices[j])
            cache_key = (type_i, type_j)
            cached_params = pair_param_cache.get(cache_key)
            if cached_params is None:
                packed_index = int(nb_index[(type_i - 1) * ntypes + (type_j - 1)])
                if packed_index <= 0 and type_contexts is None:
                    type_contexts = _amber_all_atom_type_contexts(topology)
                cached_params = _amber_lj_type_pair_parameters(
                    topology,
                    type_i,
                    type_j,
                    ntypes=ntypes,
                    nb_index=nb_index,
                    acoef=acoef,
                    bcoef=bcoef,
                    hbond_zero=hbond_zero,
                    type_contexts=type_contexts,
                )
                pair_param_cache[cache_key] = cached_params
            sigma_ij, epsilon_ij = cached_params
            exceptions[(i, j)] = (
                float(charges[i] * charges[j]) * electrostatic_scale,
                sigma_ij,
                epsilon_ij * lj_scale,
            )
    if not exceptions:
        return empty_indices(2), *(np.asarray([], dtype=np.float32) for _ in range(3))
    pairs = np.asarray(sorted(exceptions), dtype=np.int32)
    values = [exceptions[tuple(pair)] for pair in pairs.tolist()]
    return (
        pairs.reshape((-1, 2)),
        np.asarray([value[0] for value in values], dtype=np.float32),
        np.asarray([value[1] for value in values], dtype=np.float32),
        np.asarray([value[2] for value in values], dtype=np.float32),
    )


def _normalized_pairs(array: np.ndarray) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    if array.size == 0:
        return pairs
    for row in np.asarray(array, dtype=np.int32):
        pairs.add(_normalize_pair(int(row[0]), int(row[1])))
    return pairs


def _pairs_from_angles(angles: np.ndarray) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    if angles.size == 0:
        return pairs
    for i, _, k in np.asarray(angles, dtype=np.int32):
        pairs.add(_normalize_pair(int(i), int(k)))
    return pairs


def _pairs_from_dihedrals(dihedrals: np.ndarray) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    if dihedrals.size == 0:
        return pairs
    for i, _, _, m in np.asarray(dihedrals, dtype=np.int32):
        pairs.add(_normalize_pair(int(i), int(m)))
    return pairs


def _charmm_connectivity_pairs(
    bonds: np.ndarray,
    *,
    atom_count: int,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]], set[tuple[int, int]]]:
    pair_12 = _normalized_pairs(bonds)
    neighbors = [set() for _ in range(atom_count)]
    for i, j in pair_12:
        neighbors[i].add(j)
        neighbors[j].add(i)

    pair_13: set[tuple[int, int]] = set()
    for bonded_neighbors in neighbors:
        ordered = sorted(bonded_neighbors)
        for left_index, i in enumerate(ordered):
            for j in ordered[left_index + 1 :]:
                pair_13.add(_normalize_pair(i, j))
    pair_13 -= pair_12

    pair_14: set[tuple[int, int]] = set()
    for j, k in pair_12:
        for i in neighbors[j]:
            for m in neighbors[k]:
                if i != k and j != m and i != m:
                    pair_14.add(_normalize_pair(i, m))
    pair_14 -= pair_12 | pair_13
    return pair_12, pair_13, pair_14


def _normalize_pair(i: int, j: int) -> tuple[int, int]:
    return (min(i, j), max(i, j))


def _ligand_mask_from_residues(residue_names: np.ndarray) -> np.ndarray:
    ligand_resnames = {"ATP", "ADP", "ANP", "LIG", "P32"}
    return np.asarray([str(name).upper() in ligand_resnames for name in residue_names], dtype=bool)


def _water_mask_from_residues(residue_names: np.ndarray) -> np.ndarray:
    water_resnames = {"WAT", "HOH", "TIP3", "TP3", "SOL"}
    return np.asarray([str(name).upper() in water_resnames for name in residue_names], dtype=bool)


def _ion_mask_from_residues(residue_names: np.ndarray) -> np.ndarray:
    ion_resnames = {"NA", "K", "CL", "MG", "CA", "ZN", "SOD", "CLA"}
    return np.asarray([str(name).upper() in ion_resnames for name in residue_names], dtype=bool)


def _unexportable_charmm_terms_from_parmed_structure(structure: Any) -> tuple[str, ...]:
    terms: set[str] = set()
    attr_terms = {
        "out_of_plane_bends": "charmm_out_of_plane_bend_terms",
        "stretch_bends": "charmm_stretch_bend_terms",
        "improper_periodic": "charmm_periodic_improper_terms",
    }
    for attr_name, term_name in attr_terms.items():
        if _parmed_collection_present(getattr(structure, attr_name, None)):
            terms.add(term_name)
    return tuple(sorted(terms))


def _parmed_collection_present(value: Any) -> bool:
    if value is None:
        return False
    try:
        return len(value) > 0
    except TypeError:
        return bool(value)


def _parmed_urey_bradleys(
    urey_bradleys: Iterable[Any],
    *,
    angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[int, int, int]] = []
    k_values: list[float] = []
    distance_values: list[float] = []
    angle_centers: dict[tuple[int, int], int] = {}
    for i, j, k in np.asarray(angles, dtype=np.int32):
        pair = _normalize_pair(int(i), int(k))
        previous = angle_centers.get(pair)
        if previous is not None and previous != int(j):
            msg = "unsupported_terms:urey_bradley_terms"
            raise TopologyImportError(msg)
        angle_centers[pair] = int(j)
    for term in urey_bradleys:
        i = int(term.atom1.idx)
        k = int(term.atom2.idx)
        pair = _normalize_pair(i, k)
        if pair not in angle_centers:
            msg = "unsupported_terms:urey_bradley_terms"
            raise TopologyImportError(msg)
        term_type = getattr(term, "type", None)
        rows.append((i, angle_centers[pair], k))
        k_values.append(2.0 * float(getattr(term_type, "k", 0.0)) * KCAL_TO_KJ)
        distance_values.append(float(getattr(term_type, "req", 0.0)))
    return (
        np.asarray(rows, dtype=np.int32).reshape((-1, 3)),
        np.asarray(k_values, dtype=np.float32),
        np.asarray(distance_values, dtype=np.float32),
    )


def _parmed_cmaps(cmaps: Iterable[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[int, int, int, int, int, int, int, int]] = []
    grid_indices: list[int] = []
    grids: list[np.ndarray] = []
    grid_ids: dict[int, int] = {}
    for cmap in cmaps:
        cmap_type = getattr(cmap, "type", None)
        if cmap_type is None:
            msg = "unsupported_terms:charmm_cmap_terms"
            raise TopologyImportError(msg)
        grid_id = id(cmap_type)
        grid_index = grid_ids.get(grid_id)
        if grid_index is None:
            resolution = int(getattr(cmap_type, "resolution", 0))
            try:
                raw_grid = np.asarray(getattr(cmap_type, "grid", []), dtype=np.float64)
            except (TypeError, ValueError) as exc:
                msg = "unsupported_terms:charmm_cmap_terms"
                raise TopologyImportError(msg) from exc
            if resolution < 4 or raw_grid.size != resolution * resolution:
                msg = "unsupported_terms:charmm_cmap_terms"
                raise TopologyImportError(msg)
            grid = raw_grid.reshape((resolution, resolution)) * KCAL_TO_KJ
            _validate_charmm_finite("unsupported_terms:charmm_cmap_terms", grid)
            grid_index = len(grids)
            grid_ids[grid_id] = grid_index
            grids.append(_charmm_cmap_runtime_grid(grid))
        atom_ids = [int(getattr(cmap, f"atom{index}").idx) for index in range(1, 6)]
        rows.append(
            (
                atom_ids[0],
                atom_ids[1],
                atom_ids[2],
                atom_ids[3],
                atom_ids[1],
                atom_ids[2],
                atom_ids[3],
                atom_ids[4],
            )
        )
        grid_indices.append(grid_index)
    if grids:
        grid_array = np.stack(grids).astype(np.float32)
    else:
        grid_array = np.empty((0, 0, 0), dtype=np.float32)
    return (
        np.asarray(rows, dtype=np.int32).reshape((-1, 8)),
        np.asarray(grid_indices, dtype=np.int32),
        grid_array,
    )


def _parmed_nbfix_type_overrides(
    structure: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    overrides: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    for atom in getattr(structure, "atoms", []) or []:
        atom_type = getattr(atom, "atom_type", None)
        if atom_type is None:
            continue
        atom_type_name = _parmed_atom_type_name(atom, atom_type)
        for nbfix_attr in ("nbfix", "nbfixes", "nbfix_types"):
            nbfix = getattr(atom_type, nbfix_attr, None)
            if not _parmed_collection_present(nbfix):
                continue
            if not hasattr(nbfix, "items"):
                msg = "unsupported_terms:nbfix_pair_overrides:malformed_entries"
                raise TopologyImportError(msg)
            for partner, raw_values in nbfix.items():
                partner_name = str(partner).strip()
                if not atom_type_name or not partner_name:
                    msg = "unsupported_terms:nbfix_pair_overrides:missing_type_identifier"
                    raise TopologyImportError(msg)
                values = _parmed_nbfix_values(raw_values)
                pair = tuple(sorted((atom_type_name, partner_name)))
                previous = overrides.get(pair)
                if previous is not None and not np.allclose(previous, values, rtol=0.0, atol=1e-7):
                    msg = "unsupported_terms:nbfix_pair_overrides:conflicting_values"
                    raise TopologyImportError(msg)
                overrides[pair] = values
    if not overrides:
        return (
            np.empty((0, 2), dtype=str),
            np.asarray([], dtype=np.float32),
            np.asarray([], dtype=np.float32),
            {},
        )
    pairs: list[tuple[str, str]] = []
    sigma_values: list[float] = []
    epsilon_values: list[float] = []
    detail_rows: list[dict[str, Any]] = []
    for type1, type2 in sorted(overrides):
        rmin, epsilon_kcal, _rmin14, _epsilon14 = overrides[(type1, type2)]
        sigma = rmin * RMIN_TO_SIGMA
        epsilon = abs(epsilon_kcal) * KCAL_TO_KJ
        _validate_charmm_finite(
            "unsupported_terms:nbfix_pair_overrides:malformed_entries",
            sigma,
            epsilon,
        )
        pairs.append((type1, type2))
        sigma_values.append(sigma)
        epsilon_values.append(epsilon)
        detail_rows.append(
            {
                "type1": type1,
                "type2": type2,
                "sigma": sigma,
                "epsilon": epsilon,
                "source_rmin": rmin,
                "source_epsilon_kcal_per_mol": epsilon_kcal,
            }
        )
    return (
        np.asarray(pairs, dtype=str).reshape((-1, 2)),
        np.asarray(sigma_values, dtype=np.float32),
        np.asarray(epsilon_values, dtype=np.float32),
        {
            "term": "nbfix_pair_overrides",
            "override_count": len(pairs),
            "atom_type_pair_override_count": len(pairs),
            "source": "parmed_atom_type_nbfix",
            "converted_units": {
                "sigma": "angstrom",
                "epsilon": "kilojoule_per_mole",
            },
            "source_units": {
                "rmin": "angstrom",
                "epsilon": "kilocalorie_per_mole",
            },
            "atom_type_pairs": detail_rows,
        },
    )


def _parmed_atom_type_name(atom: Any, atom_type: Any) -> str:
    name = getattr(atom_type, "name", None)
    if name is None or str(name).strip() == "":
        name = getattr(atom, "type", "")
    return str(name).strip()


def _parmed_nbfix_values(raw_values: Any) -> tuple[float, float, float, float]:
    if all(hasattr(raw_values, name) for name in ("rmin", "epsilon")):
        rmin = raw_values.rmin
        epsilon = raw_values.epsilon
        rmin14 = getattr(raw_values, "rmin_14", rmin)
        epsilon14 = getattr(raw_values, "epsilon_14", epsilon)
    else:
        try:
            values = tuple(raw_values)
        except TypeError as err:
            msg = "unsupported_terms:nbfix_pair_overrides:missing_values"
            raise TopologyImportError(msg) from err
        if len(values) != 4:
            msg = "unsupported_terms:nbfix_pair_overrides:missing_values"
            raise TopologyImportError(msg)
        rmin, epsilon, rmin14, epsilon14 = values
    try:
        parsed = tuple(float(value) for value in (rmin, epsilon, rmin14, epsilon14))
    except (TypeError, ValueError) as err:
        msg = "unsupported_terms:nbfix_pair_overrides:missing_values"
        raise TopologyImportError(msg) from err
    if not np.all(np.isfinite(parsed)):
        msg = "unsupported_terms:nbfix_pair_overrides:nonfinite_parameters"
        raise TopologyImportError(msg)
    rmin_value, epsilon_value, rmin14_value, epsilon14_value = parsed
    if rmin_value <= 0.0 or rmin14_value <= 0.0:
        msg = "unsupported_terms:nbfix_pair_overrides:nonpositive_rmin"
        raise TopologyImportError(msg)
    if not np.isclose(rmin_value, rmin14_value, rtol=0.0, atol=1e-7) or not np.isclose(
        epsilon_value,
        epsilon14_value,
        rtol=0.0,
        atol=1e-7,
    ):
        msg = "unsupported_terms:nbfix_pair_overrides:distinct_1_4_values"
        raise TopologyImportError(msg)
    return parsed


def _lipid_mask_from_residues(residue_names: np.ndarray) -> np.ndarray:
    lipid_resnames = {
        "POPC",
        "POPE",
        "POPG",
        "POPS",
        "DOPC",
        "DOPE",
        "DPPC",
        "DMPC",
        "CHL",
        "CHOL",
    }
    return np.asarray([str(name).upper() in lipid_resnames for name in residue_names], dtype=bool)


def _hydrogen_bond_constraints(
    bonds: np.ndarray,
    *,
    symbols: np.ndarray,
    bond_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if bonds.size == 0:
        return empty_indices(2), np.asarray([], dtype=np.float32)
    bond_array = np.asarray(bonds, dtype=np.int32).reshape((-1, 2))
    length_array = np.asarray(bond_lengths, dtype=np.float32)
    if length_array.shape != (bond_array.shape[0],):
        msg = "unsupported_terms:constraint_equilibrium_geometry"
        raise TopologyImportError(msg)
    upper_symbols = np.char.upper(np.asarray(symbols, dtype=str))
    distances_by_pair: dict[tuple[int, int], float] = {}
    for (i, j), distance in zip(bond_array.tolist(), length_array.tolist(), strict=True):
        if upper_symbols[int(i)] != "H" and upper_symbols[int(j)] != "H":
            continue
        pair = (min(int(i), int(j)), max(int(i), int(j)))
        previous = distances_by_pair.get(pair)
        if previous is not None and not np.isclose(previous, distance, rtol=0.0, atol=1e-7):
            msg = "unsupported_terms:constraint_equilibrium_geometry"
            raise TopologyImportError(msg)
        distances_by_pair[pair] = float(distance)
    if not distances_by_pair:
        return empty_indices(2), np.asarray([], dtype=np.float32)
    pairs = sorted(distances_by_pair)
    constraints = np.asarray(pairs, dtype=np.int32).reshape((-1, 2))
    distances = np.asarray([distances_by_pair[pair] for pair in pairs], dtype=np.float32)
    return constraints, distances


def _molecule_ids_from_connectivity(
    atom_count: int,
    *,
    bonds: np.ndarray,
    virtual_site_parent_atoms: np.ndarray,
    constraints: np.ndarray | None = None,
) -> np.ndarray:
    """Return contiguous molecule labels from bonds, constraints, and virtual sites."""

    parents = np.arange(atom_count, dtype=np.int32)

    def find(atom: int) -> int:
        root = atom
        while int(parents[root]) != root:
            root = int(parents[root])
        while atom != root:
            next_atom = int(parents[atom])
            parents[atom] = root
            atom = next_atom
        return root

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[max(left_root, right_root)] = min(left_root, right_root)

    for left, right in np.asarray(bonds, dtype=np.int32).reshape((-1, 2)):
        union(int(left), int(right))
    if constraints is not None:
        for left, right in np.asarray(constraints, dtype=np.int32).reshape((-1, 2)):
            union(int(left), int(right))
    for row in np.asarray(
        virtual_site_parent_atoms,
        dtype=np.int32,
    ).reshape((-1, 4)):
        site = int(row[3])
        for parent in row[:3]:
            union(site, int(parent))

    labels_by_root: dict[int, int] = {}
    molecule_ids = np.empty((atom_count,), dtype=np.int32)
    for atom in range(atom_count):
        root = find(atom)
        label = labels_by_root.setdefault(root, len(labels_by_root))
        molecule_ids[atom] = label
    return molecule_ids


def _term_counts(
    *,
    bonds: np.ndarray,
    angles: np.ndarray,
    dihedrals: np.ndarray,
    impropers: np.ndarray,
    constraints: np.ndarray,
    nonbonded_exception_pairs: np.ndarray,
) -> dict[str, int]:
    return {
        "bonds": int(np.asarray(bonds).shape[0]),
        "angles": int(np.asarray(angles).shape[0]),
        "dihedrals": int(np.asarray(dihedrals).shape[0]),
        "impropers": int(np.asarray(impropers).shape[0]),
        "constraints": int(np.asarray(constraints).shape[0]),
        "nonbonded_exceptions": int(np.asarray(nonbonded_exception_pairs).shape[0]),
    }


def _parmed_bonds(bonds: Iterable[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[int, int]] = []
    k_values: list[float] = []
    lengths: list[float] = []
    for bond in bonds:
        rows.append((int(bond.atom1.idx), int(bond.atom2.idx)))
        bond_type = getattr(bond, "type", None)
        k_values.append(2.0 * float(getattr(bond_type, "k", 0.0)) * KCAL_TO_KJ)
        lengths.append(float(getattr(bond_type, "req", 0.0)))
    return (
        np.asarray(rows, dtype=np.int32).reshape((-1, 2)),
        np.asarray(k_values, dtype=np.float32),
        np.asarray(lengths, dtype=np.float32),
    )


def _parmed_angles(angles: Iterable[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[int, int, int]] = []
    k_values: list[float] = []
    theta_values: list[float] = []
    for angle in angles:
        rows.append((int(angle.atom1.idx), int(angle.atom2.idx), int(angle.atom3.idx)))
        angle_type = getattr(angle, "type", None)
        k_values.append(2.0 * float(getattr(angle_type, "k", 0.0)) * KCAL_TO_KJ)
        theta_values.append(np.deg2rad(float(getattr(angle_type, "theteq", 0.0))))
    return (
        np.asarray(rows, dtype=np.int32).reshape((-1, 3)),
        np.asarray(k_values, dtype=np.float32),
        np.asarray(theta_values, dtype=np.float32),
    )


def _parmed_dihedrals(
    dihedrals: Iterable[Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    proper_rows: list[tuple[int, int, int, int]] = []
    proper_k: list[float] = []
    proper_periodicity: list[float] = []
    proper_phase: list[float] = []
    improper_rows: list[tuple[int, int, int, int]] = []
    improper_k: list[float] = []
    improper_periodicity: list[float] = []
    improper_phase: list[float] = []
    for dihedral in dihedrals:
        row = (
            int(dihedral.atom1.idx),
            int(dihedral.atom2.idx),
            int(dihedral.atom3.idx),
            int(dihedral.atom4.idx),
        )
        dtype = getattr(dihedral, "type", None)
        is_improper = bool(getattr(dihedral, "improper", False))
        target_rows = improper_rows if is_improper else proper_rows
        target_k = improper_k if is_improper else proper_k
        target_periodicity = improper_periodicity if is_improper else proper_periodicity
        target_phase = improper_phase if is_improper else proper_phase
        target_rows.append(row)
        target_k.append(float(getattr(dtype, "phi_k", 0.0)) * KCAL_TO_KJ)
        target_periodicity.append(float(getattr(dtype, "per", 1.0)))
        target_phase.append(np.deg2rad(float(getattr(dtype, "phase", 0.0))))
    return (
        np.asarray(proper_rows, dtype=np.int32).reshape((-1, 4)),
        np.asarray(proper_k, dtype=np.float32),
        np.asarray(proper_periodicity, dtype=np.float32),
        np.asarray(proper_phase, dtype=np.float32),
        np.asarray(improper_rows, dtype=np.int32).reshape((-1, 4)),
        np.asarray(improper_k, dtype=np.float32),
        np.asarray(improper_periodicity, dtype=np.float32),
        np.asarray(improper_phase, dtype=np.float32),
    )


__all__ = [
    "CharmmMassPrelude",
    "TopologyImportError",
    "build_charmm_psf_mass_prelude",
    "import_amber_prmtop",
    "import_charmm_psf",
    "import_charmm_with_parmed",
    "import_gromacs_top_gro",
]
