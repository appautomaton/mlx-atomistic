"""Native zero-OpenMM biomolecular structure cleaner, builder, and importer."""

from __future__ import annotations

from mlx_atomistic.prep.builder._charmm_xml import charmm_residue_to_xml
from mlx_atomistic.prep.builder._molecules import (
    MoleculeInput,
    prepare_molecule_from_file,
    prepare_molecule_from_smiles,
)
from mlx_atomistic.prep.builder._pipeline import DEFAULT_FORCEFIELD_FILES, prepare_pdb
from mlx_atomistic.prep.builder._protonation import add_hydrogens
from mlx_atomistic.prep.builder._solvate import solvate_and_ionize
from mlx_atomistic.prep.builder._structure import (
    AtomRecord,
    Chain,
    CleanStructureResult,
    CrossLink,
    MissingAtomsReport,
    MissingLoop,
    Residue,
    Structure,
    clean_structure,
    load_structure,
)
from mlx_atomistic.prep.builder._xml_ff import (
    BUNDLED_FF_DATA_DIR,
    XMLForceField,
    resolve_ff_xml_path,
)

__all__ = [
    "BUNDLED_FF_DATA_DIR",
    "DEFAULT_FORCEFIELD_FILES",
    "AtomRecord",
    "Chain",
    "CleanStructureResult",
    "CrossLink",
    "MissingAtomsReport",
    "MissingLoop",
    "MoleculeInput",
    "Residue",
    "Structure",
    "XMLForceField",
    "add_hydrogens",
    "charmm_residue_to_xml",
    "clean_structure",
    "load_structure",
    "prepare_molecule_from_file",
    "prepare_molecule_from_smiles",
    "prepare_pdb",
    "resolve_ff_xml_path",
    "solvate_and_ionize",
]
