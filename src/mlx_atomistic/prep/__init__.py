"""Optional preparation layer for MLX-compatible atomistic systems and paired variants."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlx_atomistic.prep._errors import TopologyImportError
    from mlx_atomistic.prep.assembly import (
        AssemblyAtom,
        AssemblyResidueKey,
        BiologicalAssembly,
        BiologicalAssemblySpec,
        BiomtOperator,
        expand_biological_assembly,
        expand_biological_assembly_from_file,
        expand_biological_assembly_from_text,
        parse_remark_350,
    )
    from mlx_atomistic.prep.builder import (
        BUNDLED_FF_DATA_DIR,
        DEFAULT_FORCEFIELD_FILES,
        AtomRecord,
        Chain,
        CleanStructureResult,
        CrossLink,
        MissingAtomsReport,
        MissingLoop,
        MoleculeInput,
        MolfileBond,
        MolfileRecord,
        Residue,
        Structure,
        XMLForceField,
        add_hydrogens,
        bioemu2_sample_to_structure,
        charmm_residue_to_xml,
        clean_structure,
        load_structure,
        prepare_molecule_from_file,
        prepare_molecule_from_smiles,
        prepare_pdb,
        read_molfile_record,
        resolve_ff_xml_path,
        solvate_and_ionize,
        write_bioemu2_pdb,
    )
    from mlx_atomistic.prep.cli import (
        StagedProtocolConfig,
        StagedProtocolResult,
        run_staged_protocol,
    )
    from mlx_atomistic.prep.gpcrmd import (
        GPCRMD_IMPORT_REPORT_NAME,
        GPCRMD_WORKLOAD_MANIFEST_NAME,
        GPCRmdCacheFileStatus,
        GPCRmdCacheInspection,
        GPCRmdFile,
        GPCRmdInspectionError,
        GPCRmdMLXCompatibilityReport,
        GPCRmdPreparedImportAttempt,
        GPCRmdTarget,
        GPCRmdTargetError,
        attempt_gpcrmd_prepared_artifact_import,
        build_gpcrmd_mlx_workload_manifest,
        default_gpcrmd_targets,
        gpcrmd_mlx_compatibility_report,
        gpcrmd_selection_reports,
        inspect_gpcrmd_cache,
        load_gpcrmd_targets,
        prepare_gpcrmd_artifact,
        select_gpcrmd_target,
        write_gpcrmd_import_report,
        write_gpcrmd_targets,
    )
    from mlx_atomistic.prep.gromacs import import_gromacs_top_gro
    from mlx_atomistic.prep.hbond_selection import HBondSelection, hbond_selection_from_prepared
    from mlx_atomistic.prep.hmr import (
        DEFAULT_HMR_TARGET_HYDROGEN_MASS,
        apply_hydrogen_mass_repartitioning,
    )
    from mlx_atomistic.prep.io import (
        load_prepared_system,
        save_prepared_system,
        synthetic_prepared_system,
        write_view_pdb,
    )
    from mlx_atomistic.prep.mlmm import (
        COVALENT_STRIP_SCHEMA,
        DEFAULT_LINK_SCALE_FACTORS,
        PET_ELEMENT_SYMBOLS,
        CovalentMLMMSystem,
        build_covalent_mlmm_system,
        strip_covalent_active_region,
        strip_solute_internal_terms,
    )
    from mlx_atomistic.prep.paired_variants import (
        LINK_HYDROGEN_BOND_LENGTHS_ANGSTROM,
        MVENUS_7PNN_CHAIN_A_MAP,
        ActiveChargeContact,
        ChromophoreLinkageReport,
        CovalentCutBond,
        ExtractedQMRegion,
        NearestActiveCharges,
        NestedQMRegionSpec,
        PairedVariantBundle,
        PocketProtonationCandidate,
        PointMutationSpec,
        ResidueNumberMap,
        RotamerProposal,
        audit_chromophore_linkages,
        build_paired_point_variant,
        enumerate_pocket_protonation_states,
        extract_nested_qm_regions,
        parse_point_mutation,
    )
    from mlx_atomistic.prep.pocket_audit import audit_pocket_environment
    from mlx_atomistic.prep.prepare import (
        MissingPrepDependencyError,
        ProductionPrepNotImplementedError,
        optional_prep_dependency_status,
        prepare_p2x4_atp,
        require_production_prep_dependencies,
    )
    from mlx_atomistic.prep.runner import (
        PreparedSimulationBundle,
        build_mlx_simulation_bundle,
        build_mlx_system,
        configure_prepared_pme,
        initialize_velocities,
        run_gpcrmd_mlx,
        run_mlx,
        run_steered_mlx,
        simulation_from_prepared,
    )
    from mlx_atomistic.prep.schema import ARTIFACT_VERSION, PreparedSystem, PreparedSystemMetadata
    from mlx_atomistic.prep.solvated_example import (
        SOLVATED_LIGAND_RECEPTOR_PARAMETER_SOURCE,
        SolvatedExampleError,
        ensure_solvated_ligand_receptor_example,
        prepare_solvated_ligand_receptor_example,
        validate_complete_solvated_ligand_receptor_system,
    )
    from mlx_atomistic.prep.supercell import (
        PreparedSupercellError,
        normalize_supercell_replicas,
        prepared_supercell_summary,
        replicate_prepared_system,
    )
    from mlx_atomistic.prep.t4l_benzene import T4L_BENZENE_PARAMETER_SOURCE, prepare_t4l_benzene
    from mlx_atomistic.prep.topology_import import (
        build_charmm_psf_mass_prelude,
        import_amber_prmtop,
        import_charmm_psf,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "ARTIFACT_VERSION": ("mlx_atomistic.prep.schema", "ARTIFACT_VERSION"),
    "ActiveChargeContact": ("mlx_atomistic.prep.paired_variants", "ActiveChargeContact"),
    "AssemblyAtom": ("mlx_atomistic.prep.assembly", "AssemblyAtom"),
    "AssemblyResidueKey": ("mlx_atomistic.prep.assembly", "AssemblyResidueKey"),
    "AtomRecord": ("mlx_atomistic.prep.builder", "AtomRecord"),
    "BUNDLED_FF_DATA_DIR": ("mlx_atomistic.prep.builder", "BUNDLED_FF_DATA_DIR"),
    "BiologicalAssembly": ("mlx_atomistic.prep.assembly", "BiologicalAssembly"),
    "BiologicalAssemblySpec": ("mlx_atomistic.prep.assembly", "BiologicalAssemblySpec"),
    "BiomtOperator": ("mlx_atomistic.prep.assembly", "BiomtOperator"),
    "COVALENT_STRIP_SCHEMA": ("mlx_atomistic.prep.mlmm", "COVALENT_STRIP_SCHEMA"),
    "Chain": ("mlx_atomistic.prep.builder", "Chain"),
    "ChromophoreLinkageReport": (
        "mlx_atomistic.prep.paired_variants",
        "ChromophoreLinkageReport",
    ),
    "CleanStructureResult": ("mlx_atomistic.prep.builder", "CleanStructureResult"),
    "CovalentCutBond": ("mlx_atomistic.prep.paired_variants", "CovalentCutBond"),
    "CovalentMLMMSystem": ("mlx_atomistic.prep.mlmm", "CovalentMLMMSystem"),
    "CrossLink": ("mlx_atomistic.prep.builder", "CrossLink"),
    "DEFAULT_FORCEFIELD_FILES": ("mlx_atomistic.prep.builder", "DEFAULT_FORCEFIELD_FILES"),
    "DEFAULT_HMR_TARGET_HYDROGEN_MASS": (
        "mlx_atomistic.prep.hmr",
        "DEFAULT_HMR_TARGET_HYDROGEN_MASS",
    ),
    "DEFAULT_LINK_SCALE_FACTORS": ("mlx_atomistic.prep.mlmm", "DEFAULT_LINK_SCALE_FACTORS"),
    "ExtractedQMRegion": ("mlx_atomistic.prep.paired_variants", "ExtractedQMRegion"),
    "GPCRMD_IMPORT_REPORT_NAME": (
        "mlx_atomistic.prep.gpcrmd",
        "GPCRMD_IMPORT_REPORT_NAME",
    ),
    "GPCRMD_WORKLOAD_MANIFEST_NAME": (
        "mlx_atomistic.prep.gpcrmd",
        "GPCRMD_WORKLOAD_MANIFEST_NAME",
    ),
    "GPCRmdCacheFileStatus": ("mlx_atomistic.prep.gpcrmd", "GPCRmdCacheFileStatus"),
    "GPCRmdCacheInspection": ("mlx_atomistic.prep.gpcrmd", "GPCRmdCacheInspection"),
    "GPCRmdFile": ("mlx_atomistic.prep.gpcrmd", "GPCRmdFile"),
    "GPCRmdInspectionError": ("mlx_atomistic.prep.gpcrmd", "GPCRmdInspectionError"),
    "GPCRmdMLXCompatibilityReport": (
        "mlx_atomistic.prep.gpcrmd",
        "GPCRmdMLXCompatibilityReport",
    ),
    "GPCRmdPreparedImportAttempt": (
        "mlx_atomistic.prep.gpcrmd",
        "GPCRmdPreparedImportAttempt",
    ),
    "GPCRmdTarget": ("mlx_atomistic.prep.gpcrmd", "GPCRmdTarget"),
    "GPCRmdTargetError": ("mlx_atomistic.prep.gpcrmd", "GPCRmdTargetError"),
    "HBondSelection": ("mlx_atomistic.prep.hbond_selection", "HBondSelection"),
    "LINK_HYDROGEN_BOND_LENGTHS_ANGSTROM": (
        "mlx_atomistic.prep.paired_variants",
        "LINK_HYDROGEN_BOND_LENGTHS_ANGSTROM",
    ),
    "MVENUS_7PNN_CHAIN_A_MAP": (
        "mlx_atomistic.prep.paired_variants",
        "MVENUS_7PNN_CHAIN_A_MAP",
    ),
    "MissingAtomsReport": ("mlx_atomistic.prep.builder", "MissingAtomsReport"),
    "MissingLoop": ("mlx_atomistic.prep.builder", "MissingLoop"),
    "MissingPrepDependencyError": (
        "mlx_atomistic.prep.prepare",
        "MissingPrepDependencyError",
    ),
    "MoleculeInput": ("mlx_atomistic.prep.builder", "MoleculeInput"),
    "MolfileBond": ("mlx_atomistic.prep.builder", "MolfileBond"),
    "MolfileRecord": ("mlx_atomistic.prep.builder", "MolfileRecord"),
    "NearestActiveCharges": ("mlx_atomistic.prep.paired_variants", "NearestActiveCharges"),
    "NestedQMRegionSpec": ("mlx_atomistic.prep.paired_variants", "NestedQMRegionSpec"),
    "PET_ELEMENT_SYMBOLS": ("mlx_atomistic.prep.mlmm", "PET_ELEMENT_SYMBOLS"),
    "PairedVariantBundle": ("mlx_atomistic.prep.paired_variants", "PairedVariantBundle"),
    "PocketProtonationCandidate": (
        "mlx_atomistic.prep.paired_variants",
        "PocketProtonationCandidate",
    ),
    "PointMutationSpec": ("mlx_atomistic.prep.paired_variants", "PointMutationSpec"),
    "PreparedSimulationBundle": ("mlx_atomistic.prep.runner", "PreparedSimulationBundle"),
    "PreparedSupercellError": ("mlx_atomistic.prep.supercell", "PreparedSupercellError"),
    "PreparedSystem": ("mlx_atomistic.prep.schema", "PreparedSystem"),
    "PreparedSystemMetadata": ("mlx_atomistic.prep.schema", "PreparedSystemMetadata"),
    "ProductionPrepNotImplementedError": (
        "mlx_atomistic.prep.prepare",
        "ProductionPrepNotImplementedError",
    ),
    "Residue": ("mlx_atomistic.prep.builder", "Residue"),
    "ResidueNumberMap": ("mlx_atomistic.prep.paired_variants", "ResidueNumberMap"),
    "RotamerProposal": ("mlx_atomistic.prep.paired_variants", "RotamerProposal"),
    "SOLVATED_LIGAND_RECEPTOR_PARAMETER_SOURCE": (
        "mlx_atomistic.prep.solvated_example",
        "SOLVATED_LIGAND_RECEPTOR_PARAMETER_SOURCE",
    ),
    "SolvatedExampleError": ("mlx_atomistic.prep.solvated_example", "SolvatedExampleError"),
    "StagedProtocolConfig": ("mlx_atomistic.prep.cli", "StagedProtocolConfig"),
    "StagedProtocolResult": ("mlx_atomistic.prep.cli", "StagedProtocolResult"),
    "Structure": ("mlx_atomistic.prep.builder", "Structure"),
    "T4L_BENZENE_PARAMETER_SOURCE": (
        "mlx_atomistic.prep.t4l_benzene",
        "T4L_BENZENE_PARAMETER_SOURCE",
    ),
    "TopologyImportError": ("mlx_atomistic.prep._errors", "TopologyImportError"),
    "XMLForceField": ("mlx_atomistic.prep.builder", "XMLForceField"),
    "add_hydrogens": ("mlx_atomistic.prep.builder", "add_hydrogens"),
    "apply_hydrogen_mass_repartitioning": (
        "mlx_atomistic.prep.hmr",
        "apply_hydrogen_mass_repartitioning",
    ),
    "attempt_gpcrmd_prepared_artifact_import": (
        "mlx_atomistic.prep.gpcrmd",
        "attempt_gpcrmd_prepared_artifact_import",
    ),
    "audit_chromophore_linkages": (
        "mlx_atomistic.prep.paired_variants",
        "audit_chromophore_linkages",
    ),
    "audit_pocket_environment": ("mlx_atomistic.prep.pocket_audit", "audit_pocket_environment"),
    "bioemu2_sample_to_structure": (
        "mlx_atomistic.prep.builder",
        "bioemu2_sample_to_structure",
    ),
    "build_charmm_psf_mass_prelude": (
        "mlx_atomistic.prep.topology_import",
        "build_charmm_psf_mass_prelude",
    ),
    "build_covalent_mlmm_system": (
        "mlx_atomistic.prep.mlmm",
        "build_covalent_mlmm_system",
    ),
    "build_gpcrmd_mlx_workload_manifest": (
        "mlx_atomistic.prep.gpcrmd",
        "build_gpcrmd_mlx_workload_manifest",
    ),
    "build_mlx_simulation_bundle": (
        "mlx_atomistic.prep.runner",
        "build_mlx_simulation_bundle",
    ),
    "build_mlx_system": ("mlx_atomistic.prep.runner", "build_mlx_system"),
    "build_paired_point_variant": (
        "mlx_atomistic.prep.paired_variants",
        "build_paired_point_variant",
    ),
    "charmm_residue_to_xml": ("mlx_atomistic.prep.builder", "charmm_residue_to_xml"),
    "clean_structure": ("mlx_atomistic.prep.builder", "clean_structure"),
    "configure_prepared_pme": ("mlx_atomistic.prep.runner", "configure_prepared_pme"),
    "default_gpcrmd_targets": ("mlx_atomistic.prep.gpcrmd", "default_gpcrmd_targets"),
    "ensure_solvated_ligand_receptor_example": (
        "mlx_atomistic.prep.solvated_example",
        "ensure_solvated_ligand_receptor_example",
    ),
    "enumerate_pocket_protonation_states": (
        "mlx_atomistic.prep.paired_variants",
        "enumerate_pocket_protonation_states",
    ),
    "expand_biological_assembly": (
        "mlx_atomistic.prep.assembly",
        "expand_biological_assembly",
    ),
    "expand_biological_assembly_from_file": (
        "mlx_atomistic.prep.assembly",
        "expand_biological_assembly_from_file",
    ),
    "expand_biological_assembly_from_text": (
        "mlx_atomistic.prep.assembly",
        "expand_biological_assembly_from_text",
    ),
    "extract_nested_qm_regions": (
        "mlx_atomistic.prep.paired_variants",
        "extract_nested_qm_regions",
    ),
    "gpcrmd_mlx_compatibility_report": (
        "mlx_atomistic.prep.gpcrmd",
        "gpcrmd_mlx_compatibility_report",
    ),
    "gpcrmd_selection_reports": ("mlx_atomistic.prep.gpcrmd", "gpcrmd_selection_reports"),
    "hbond_selection_from_prepared": (
        "mlx_atomistic.prep.hbond_selection",
        "hbond_selection_from_prepared",
    ),
    "import_amber_prmtop": ("mlx_atomistic.prep.topology_import", "import_amber_prmtop"),
    "import_charmm_psf": ("mlx_atomistic.prep.topology_import", "import_charmm_psf"),
    "import_gromacs_top_gro": ("mlx_atomistic.prep.gromacs", "import_gromacs_top_gro"),
    "initialize_velocities": ("mlx_atomistic.prep.runner", "initialize_velocities"),
    "inspect_gpcrmd_cache": ("mlx_atomistic.prep.gpcrmd", "inspect_gpcrmd_cache"),
    "load_gpcrmd_targets": ("mlx_atomistic.prep.gpcrmd", "load_gpcrmd_targets"),
    "load_prepared_system": ("mlx_atomistic.prep.io", "load_prepared_system"),
    "load_structure": ("mlx_atomistic.prep.builder", "load_structure"),
    "normalize_supercell_replicas": (
        "mlx_atomistic.prep.supercell",
        "normalize_supercell_replicas",
    ),
    "optional_prep_dependency_status": (
        "mlx_atomistic.prep.prepare",
        "optional_prep_dependency_status",
    ),
    "parse_point_mutation": ("mlx_atomistic.prep.paired_variants", "parse_point_mutation"),
    "parse_remark_350": ("mlx_atomistic.prep.assembly", "parse_remark_350"),
    "prepare_gpcrmd_artifact": ("mlx_atomistic.prep.gpcrmd", "prepare_gpcrmd_artifact"),
    "prepare_molecule_from_file": (
        "mlx_atomistic.prep.builder",
        "prepare_molecule_from_file",
    ),
    "prepare_molecule_from_smiles": (
        "mlx_atomistic.prep.builder",
        "prepare_molecule_from_smiles",
    ),
    "prepare_p2x4_atp": ("mlx_atomistic.prep.prepare", "prepare_p2x4_atp"),
    "prepare_pdb": ("mlx_atomistic.prep.builder", "prepare_pdb"),
    "prepare_solvated_ligand_receptor_example": (
        "mlx_atomistic.prep.solvated_example",
        "prepare_solvated_ligand_receptor_example",
    ),
    "prepare_t4l_benzene": ("mlx_atomistic.prep.t4l_benzene", "prepare_t4l_benzene"),
    "prepared_supercell_summary": (
        "mlx_atomistic.prep.supercell",
        "prepared_supercell_summary",
    ),
    "read_molfile_record": ("mlx_atomistic.prep.builder", "read_molfile_record"),
    "replicate_prepared_system": (
        "mlx_atomistic.prep.supercell",
        "replicate_prepared_system",
    ),
    "require_production_prep_dependencies": (
        "mlx_atomistic.prep.prepare",
        "require_production_prep_dependencies",
    ),
    "resolve_ff_xml_path": ("mlx_atomistic.prep.builder", "resolve_ff_xml_path"),
    "run_gpcrmd_mlx": ("mlx_atomistic.prep.runner", "run_gpcrmd_mlx"),
    "run_mlx": ("mlx_atomistic.prep.runner", "run_mlx"),
    "run_staged_protocol": ("mlx_atomistic.prep.cli", "run_staged_protocol"),
    "run_steered_mlx": ("mlx_atomistic.prep.runner", "run_steered_mlx"),
    "save_prepared_system": ("mlx_atomistic.prep.io", "save_prepared_system"),
    "select_gpcrmd_target": ("mlx_atomistic.prep.gpcrmd", "select_gpcrmd_target"),
    "simulation_from_prepared": ("mlx_atomistic.prep.runner", "simulation_from_prepared"),
    "solvate_and_ionize": ("mlx_atomistic.prep.builder", "solvate_and_ionize"),
    "strip_covalent_active_region": (
        "mlx_atomistic.prep.mlmm",
        "strip_covalent_active_region",
    ),
    "strip_solute_internal_terms": (
        "mlx_atomistic.prep.mlmm",
        "strip_solute_internal_terms",
    ),
    "synthetic_prepared_system": ("mlx_atomistic.prep.io", "synthetic_prepared_system"),
    "validate_complete_solvated_ligand_receptor_system": (
        "mlx_atomistic.prep.solvated_example",
        "validate_complete_solvated_ligand_receptor_system",
    ),
    "write_bioemu2_pdb": ("mlx_atomistic.prep.builder", "write_bioemu2_pdb"),
    "write_gpcrmd_import_report": (
        "mlx_atomistic.prep.gpcrmd",
        "write_gpcrmd_import_report",
    ),
    "write_gpcrmd_targets": ("mlx_atomistic.prep.gpcrmd", "write_gpcrmd_targets"),
    "write_view_pdb": ("mlx_atomistic.prep.io", "write_view_pdb"),
}

_SUBMODULES: frozenset[str] = (
    frozenset(
        module_name.split(".", 3)[2]
        for module_name, _ in _EXPORTS.values()
        if module_name.startswith("mlx_atomistic.prep.")
        and not module_name.split(".", 3)[2].startswith("_")
    )
    | {"builder", "gpcrmd_benchmark", "mlmm", "notebook", "replicas"}
)

__all__ = [
    "ARTIFACT_VERSION",
    "ActiveChargeContact",
    "AssemblyAtom",
    "AssemblyResidueKey",
    "AtomRecord",
    "BUNDLED_FF_DATA_DIR",
    "BiologicalAssembly",
    "BiologicalAssemblySpec",
    "BiomtOperator",
    "COVALENT_STRIP_SCHEMA",
    "Chain",
    "ChromophoreLinkageReport",
    "CleanStructureResult",
    "CovalentCutBond",
    "CovalentMLMMSystem",
    "CrossLink",
    "DEFAULT_FORCEFIELD_FILES",
    "DEFAULT_HMR_TARGET_HYDROGEN_MASS",
    "DEFAULT_LINK_SCALE_FACTORS",
    "ExtractedQMRegion",
    "GPCRMD_IMPORT_REPORT_NAME",
    "GPCRMD_WORKLOAD_MANIFEST_NAME",
    "GPCRmdCacheFileStatus",
    "GPCRmdCacheInspection",
    "GPCRmdFile",
    "GPCRmdInspectionError",
    "GPCRmdMLXCompatibilityReport",
    "GPCRmdPreparedImportAttempt",
    "GPCRmdTarget",
    "GPCRmdTargetError",
    "HBondSelection",
    "LINK_HYDROGEN_BOND_LENGTHS_ANGSTROM",
    "MVENUS_7PNN_CHAIN_A_MAP",
    "MissingAtomsReport",
    "MissingLoop",
    "MissingPrepDependencyError",
    "MoleculeInput",
    "MolfileBond",
    "MolfileRecord",
    "NearestActiveCharges",
    "NestedQMRegionSpec",
    "PET_ELEMENT_SYMBOLS",
    "PairedVariantBundle",
    "PocketProtonationCandidate",
    "PointMutationSpec",
    "PreparedSimulationBundle",
    "PreparedSupercellError",
    "PreparedSystem",
    "PreparedSystemMetadata",
    "ProductionPrepNotImplementedError",
    "Residue",
    "ResidueNumberMap",
    "RotamerProposal",
    "SOLVATED_LIGAND_RECEPTOR_PARAMETER_SOURCE",
    "SolvatedExampleError",
    "StagedProtocolConfig",
    "StagedProtocolResult",
    "Structure",
    "T4L_BENZENE_PARAMETER_SOURCE",
    "TopologyImportError",
    "XMLForceField",
    "add_hydrogens",
    "apply_hydrogen_mass_repartitioning",
    "attempt_gpcrmd_prepared_artifact_import",
    "audit_chromophore_linkages",
    "audit_pocket_environment",
    "bioemu2_sample_to_structure",
    "build_charmm_psf_mass_prelude",
    "build_covalent_mlmm_system",
    "build_gpcrmd_mlx_workload_manifest",
    "build_mlx_simulation_bundle",
    "build_mlx_system",
    "build_paired_point_variant",
    "charmm_residue_to_xml",
    "clean_structure",
    "configure_prepared_pme",
    "default_gpcrmd_targets",
    "ensure_solvated_ligand_receptor_example",
    "enumerate_pocket_protonation_states",
    "expand_biological_assembly",
    "expand_biological_assembly_from_file",
    "expand_biological_assembly_from_text",
    "extract_nested_qm_regions",
    "gpcrmd_mlx_compatibility_report",
    "gpcrmd_selection_reports",
    "hbond_selection_from_prepared",
    "import_amber_prmtop",
    "import_charmm_psf",
    "import_gromacs_top_gro",
    "initialize_velocities",
    "inspect_gpcrmd_cache",
    "load_gpcrmd_targets",
    "load_prepared_system",
    "load_structure",
    "normalize_supercell_replicas",
    "optional_prep_dependency_status",
    "parse_point_mutation",
    "parse_remark_350",
    "prepare_gpcrmd_artifact",
    "prepare_molecule_from_file",
    "prepare_molecule_from_smiles",
    "prepare_p2x4_atp",
    "prepare_pdb",
    "prepare_solvated_ligand_receptor_example",
    "prepare_t4l_benzene",
    "prepared_supercell_summary",
    "read_molfile_record",
    "replicate_prepared_system",
    "require_production_prep_dependencies",
    "resolve_ff_xml_path",
    "run_gpcrmd_mlx",
    "run_mlx",
    "run_staged_protocol",
    "run_steered_mlx",
    "save_prepared_system",
    "select_gpcrmd_target",
    "simulation_from_prepared",
    "solvate_and_ionize",
    "strip_covalent_active_region",
    "strip_solute_internal_terms",
    "synthetic_prepared_system",
    "validate_complete_solvated_ligand_receptor_system",
    "write_bioemu2_pdb",
    "write_gpcrmd_import_report",
    "write_gpcrmd_targets",
    "write_view_pdb",
]


def __getattr__(name: str) -> Any:
    """Resolve lazily exported prep symbols and public submodules on first access."""

    target = _EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    """Return module attributes including lazily exported public symbols."""

    return sorted(set(globals()) | set(__all__))
