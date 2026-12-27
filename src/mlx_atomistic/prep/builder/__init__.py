"""Native zero-OpenMM biomolecular structure cleaner, builder, and importer."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from mlx_atomistic.prep.builder._charmm_xml import charmm_residue_to_xml
from mlx_atomistic.prep.builder._molecules import (
    MoleculeInput,
    prepare_molecule_from_file,
    prepare_molecule_from_smiles,
)
from mlx_atomistic.prep.builder._molfile import (
    MolfileBond,
    MolfileRecord,
    read_molfile_record,
)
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

if TYPE_CHECKING:
    from mlx_atomistic.prep.builder._pipeline import (
        ATOM37_NAMES,
        BACKBONE_ATOM_NAMES,
        DEFAULT_FORCEFIELD_FILES,
        bioemu2_sample_to_structure,
        prepare_pdb,
        write_bioemu2_pdb,
    )

# The protein pipeline loads on first use, so a fault in it cannot stop the other importers.
_PIPELINE_EXPORTS = frozenset(
    {
        "ATOM37_NAMES",
        "BACKBONE_ATOM_NAMES",
        "DEFAULT_FORCEFIELD_FILES",
        "bioemu2_sample_to_structure",
        "prepare_pdb",
        "write_bioemu2_pdb",
    }
)

__all__ = [
    "ATOM37_NAMES",
    "BACKBONE_ATOM_NAMES",
    "BUNDLED_FF_DATA_DIR",
    "DEFAULT_FORCEFIELD_FILES",
    "AtomRecord",
    "Chain",
    "CleanStructureResult",
    "CrossLink",
    "MissingAtomsReport",
    "MissingLoop",
    "MoleculeInput",
    "MolfileBond",
    "MolfileRecord",
    "Residue",
    "Structure",
    "XMLForceField",
    "add_hydrogens",
    "bioemu2_sample_to_structure",
    "charmm_residue_to_xml",
    "clean_structure",
    "load_structure",
    "prepare_molecule_from_file",
    "prepare_molecule_from_smiles",
    "prepare_pdb",
    "read_molfile_record",
    "resolve_ff_xml_path",
    "solvate_and_ionize",
    "write_bioemu2_pdb",
]


def __getattr__(name: str) -> Any:
    """Resolve an export of the protein pipeline on first access."""

    if name not in _PIPELINE_EXPORTS:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value = getattr(importlib.import_module(f"{__name__}._pipeline"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return module attributes including the exports that are not loaded yet."""

    return sorted(set(globals()) | set(__all__))
