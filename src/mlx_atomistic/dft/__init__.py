"""Legacy Γ-point reference and periodic plane-wave DFT runtimes."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlx_atomistic.dft._runtime_observer import RuntimeObserver
    from mlx_atomistic.dft.artifacts import (
        PERIODIC_SCF_CHECKPOINT_KIND,
        PERIODIC_SCF_CHECKPOINT_SCHEMA,
        PERIODIC_SCF_COMMAND_KIND,
        PeriodicSCFCheckpoint,
        PeriodicSCFExecutionIdentity,
        inspect_periodic_scf_checkpoint,
        load_periodic_scf_checkpoint,
        periodic_scf_calculation_contract,
        periodic_scf_execution_settings,
        periodic_scf_initialization_identity,
        publish_periodic_scf_checkpoint,
        run_periodic_scf_checkpointed,
    )
    from mlx_atomistic.dft.band_unfolding import (
        FoldedBandPath,
        PeriodicUnfoldedBandStructureResult,
        fold_band_path_to_supercell,
        unfold_periodic_band_structure,
    )
    from mlx_atomistic.dft.density import (
        density_from_orbitals,
        normalize_orbitals,
    )
    from mlx_atomistic.dft.fft import (
        fft3,
        fft_backend,
        ifft3,
        real_to_reciprocal,
        reciprocal_to_real,
    )
    from mlx_atomistic.dft.forces import (
        SCFForceConsistencyResult,
        scf_total_energy_forces,
    )
    from mlx_atomistic.dft.gga import (
        PBEExchangeCorrelation,
        ProductionPBEExchangeCorrelation,
    )
    from mlx_atomistic.dft.grids import (
        RealSpaceGrid,
        ReciprocalGrid,
        recommend_fft_grid,
    )
    from mlx_atomistic.dft.kpoints import (
        BandPath,
        BandStructureResult,
        GammaCenteredGrid,
        KPoint,
        KPointMesh,
        MonkhorstPackGrid,
        TimeReversalOwnership,
        TimeReversalOwnershipEntry,
        admit_time_reversal_bases,
        build_time_reversal_ownership,
        cubic_reciprocal_symmetry_operations,
        reciprocal_symmetry_operations_for_cell,
        reduce_kpoint_mesh_by_symmetry,
        run_band_structure,
    )
    from mlx_atomistic.dft.mixing import (
        LinearMixer,
        PulayDIISMixer,
    )
    from mlx_atomistic.dft.nonlocal_pseudopotential import (
        NonlocalPseudopotentialOperator,
        ProjectorSet,
        apply_nonlocal_pseudopotential,
        nonlocal_pseudopotential_energy,
    )
    from mlx_atomistic.dft.occupations import (
        FermiDiracOccupations,
        FixedOccupations,
        OccupationResult,
        SpinMode,
        magnetization_density,
        spin_density_from_orbitals,
    )
    from mlx_atomistic.dft.operators import (
        DavidsonDiagonalizer,
        DenseHamiltonianReference,
        DiagonalizationResult,
        EigensolverConfig,
        KineticPreconditioner,
        KohnShamOperator,
        SubspaceDiagonalizer,
        apply_hamiltonian,
        apply_hartree_xc_potential,
        apply_kinetic,
        apply_local_potential,
        orbital_residuals,
        orthonormality_error,
    )
    from mlx_atomistic.dft.optimization import (
        GeometryOptimizationConfig,
        GeometryOptimizationRecord,
        GeometryOptimizationResult,
        GeometryOptimizationStep,
        geometry_demo_system,
        load_geometry_optimization,
        optimize_geometry,
        save_geometry_optimization,
    )
    from mlx_atomistic.dft.periodic_cell_optimization import (
        PeriodicCellOptimizationConfig,
        PeriodicCellOptimizationResult,
        PeriodicCellOptimizationStep,
        optimize_periodic_cell,
    )
    from mlx_atomistic.dft.periodic_convergence import (
        PeriodicConvergenceCriterion,
        PeriodicConvergenceMetric,
        PeriodicConvergencePoint,
        PeriodicConvergenceReport,
        compare_periodic_convergence,
    )
    from mlx_atomistic.dft.periodic_density_volume import (
        PERIODIC_DENSITY_VOLUME_SCHEMA,
        PeriodicDensityVolume,
        periodic_density_volume,
        read_periodic_density_volume,
        write_periodic_density_volume,
    )
    from mlx_atomistic.dft.periodic_electrostatics import (
        periodic_ewald_energy,
        periodic_ewald_forces,
        periodic_ewald_stress,
    )
    from mlx_atomistic.dft.periodic_forces import (
        PeriodicForceResult,
        periodic_scf_forces,
    )
    from mlx_atomistic.dft.periodic_gth import (
        PeriodicGTHNonlocalOperator,
        gth_local_potential_grid,
        gth_local_reciprocal_coefficients,
        periodic_gth_local_forces,
    )
    from mlx_atomistic.dft.periodic_optimization import (
        PeriodicGeometryOptimizationConfig,
        PeriodicGeometryOptimizationResult,
        PeriodicGeometryOptimizationStep,
        optimize_periodic_geometry,
    )
    from mlx_atomistic.dft.periodic_phonon_persistence import (
        PERIODIC_PHONON_SAMPLES_SCHEMA,
        read_periodic_phonon_samples,
        write_periodic_phonon_samples,
    )
    from mlx_atomistic.dft.periodic_phonons import (
        ATOMIC_MASS_UNIT_TO_ELECTRON_MASS,
        HARTREE_TO_WAVENUMBER_CM1,
        PeriodicDisplacementMember,
        PeriodicDisplacementOrbit,
        PeriodicDisplacementPlan,
        PeriodicPhononConfig,
        PeriodicPhononConvergenceResult,
        PeriodicPhononResult,
        PeriodicPhononSample,
        PeriodicPhononSampleSet,
        PeriodicPhononSymmetry,
        assemble_periodic_phonons,
        compare_periodic_phonon_displacements,
        evaluate_periodic_phonon_sample,
        periodic_phonon_displaced_system,
        plan_periodic_phonon_displacements,
    )
    from mlx_atomistic.dft.periodic_scf import (
        PeriodicBandPointResult,
        PeriodicBandStructureResult,
        PeriodicCollinearSpinConfig,
        PeriodicDavidsonConfig,
        PeriodicDFTSystem,
        PeriodicDOSChannel,
        PeriodicDOSResult,
        PeriodicEigenResult,
        PeriodicFermiDiracSmearing,
        PeriodicFrozenDensity,
        PeriodicKohnShamOperator,
        PeriodicKPointResult,
        PeriodicSCFConfig,
        PeriodicSCFContinuation,
        PeriodicSCFResult,
        PeriodicSpinChannelResult,
        periodic_density_of_states,
        run_periodic_band_structure,
        run_periodic_scf,
        solve_periodic_eigenproblem,
    )
    from mlx_atomistic.dft.periodic_stress import (
        PeriodicStressConfig,
        PeriodicStressResult,
        PeriodicStressSample,
        periodic_analytic_stress,
        periodic_finite_difference_stress,
    )
    from mlx_atomistic.dft.periodic_upf import (
        PeriodicNLCCXCResult,
        PeriodicUPFNonlocalOperator,
        periodic_upf_local_forces,
        periodic_upf_nlcc_forces,
        periodic_upf_nlcc_stress,
        periodic_upf_nlcc_xc,
        upf_core_charge_density_grid,
        upf_core_charge_reciprocal_coefficients,
        upf_local_potential_grid,
        upf_local_reciprocal_coefficients,
    )
    from mlx_atomistic.dft.plane_wave import PlaneWaveBasis
    from mlx_atomistic.dft.potentials import (
        LocalGaussianPseudopotential,
        electron_count,
        energy_decomposition,
        hartree_potential,
        lda_exchange_energy_potential,
        local_pseudopotential_forces,
    )
    from mlx_atomistic.dft.pseudopotentials import (
        GTHProjectorChannel,
        Ion,
        IonCollection,
        LocalPseudopotentialField,
        NonlocalProjectorData,
        PseudopotentialData,
        PseudopotentialFormat,
        RadialGrid,
        read_gth,
        read_upf,
    )
    from mlx_atomistic.dft.references import (
        DFTQMScopeEntry,
        DFTQMScopeReport,
        ReferenceComparisonResult,
        ReferenceDFTCase,
        compare_reference_case,
        dft_qm_scope_readiness_report,
        get_dft_qm_scope_report,
    )
    from mlx_atomistic.dft.restart import (
        DenseSCFRestart,
        load_dense_scf_restart,
        save_dense_scf_restart,
    )
    from mlx_atomistic.dft.scf import (
        SCFConfig,
        SCFResult,
        run_scf,
    )
    from mlx_atomistic.dft.spin_gga import (
        ProductionSpinPBEExchangeCorrelation,
        SpinXCResult,
    )
    from mlx_atomistic.dft.stress import (
        StressResult,
        finite_difference_stress,
    )
    from mlx_atomistic.dft.system import (
        DFTSystem,
        center_center_energy,
        center_center_forces,
    )
    from mlx_atomistic.dft.xc import (
        DiracExchange,
        ExchangeCorrelationFunctional,
        LDACorrelationPW92,
        LDACorrelationPZ81,
        LDAExchangeCorrelation,
        XCResult,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "ATOMIC_MASS_UNIT_TO_ELECTRON_MASS": (
        "mlx_atomistic.dft.periodic_phonons",
        "ATOMIC_MASS_UNIT_TO_ELECTRON_MASS",
    ),
    "BandPath": ("mlx_atomistic.dft.kpoints", "BandPath"),
    "BandStructureResult": ("mlx_atomistic.dft.kpoints", "BandStructureResult"),
    "DFTQMScopeEntry": ("mlx_atomistic.dft.references", "DFTQMScopeEntry"),
    "DFTQMScopeReport": ("mlx_atomistic.dft.references", "DFTQMScopeReport"),
    "DFTSystem": ("mlx_atomistic.dft.system", "DFTSystem"),
    "DavidsonDiagonalizer": ("mlx_atomistic.dft.operators", "DavidsonDiagonalizer"),
    "DenseHamiltonianReference": ("mlx_atomistic.dft.operators", "DenseHamiltonianReference"),
    "DenseSCFRestart": ("mlx_atomistic.dft.restart", "DenseSCFRestart"),
    "DiagonalizationResult": ("mlx_atomistic.dft.operators", "DiagonalizationResult"),
    "DiracExchange": ("mlx_atomistic.dft.xc", "DiracExchange"),
    "EigensolverConfig": ("mlx_atomistic.dft.operators", "EigensolverConfig"),
    "ExchangeCorrelationFunctional": ("mlx_atomistic.dft.xc", "ExchangeCorrelationFunctional"),
    "FermiDiracOccupations": ("mlx_atomistic.dft.occupations", "FermiDiracOccupations"),
    "FixedOccupations": ("mlx_atomistic.dft.occupations", "FixedOccupations"),
    "FoldedBandPath": ("mlx_atomistic.dft.band_unfolding", "FoldedBandPath"),
    "GTHProjectorChannel": ("mlx_atomistic.dft.pseudopotentials", "GTHProjectorChannel"),
    "GammaCenteredGrid": ("mlx_atomistic.dft.kpoints", "GammaCenteredGrid"),
    "GeometryOptimizationConfig": ("mlx_atomistic.dft.optimization", "GeometryOptimizationConfig"),
    "GeometryOptimizationRecord": ("mlx_atomistic.dft.optimization", "GeometryOptimizationRecord"),
    "GeometryOptimizationResult": ("mlx_atomistic.dft.optimization", "GeometryOptimizationResult"),
    "GeometryOptimizationStep": ("mlx_atomistic.dft.optimization", "GeometryOptimizationStep"),
    "HARTREE_TO_WAVENUMBER_CM1": (
        "mlx_atomistic.dft.periodic_phonons",
        "HARTREE_TO_WAVENUMBER_CM1",
    ),
    "Ion": ("mlx_atomistic.dft.pseudopotentials", "Ion"),
    "IonCollection": ("mlx_atomistic.dft.pseudopotentials", "IonCollection"),
    "KPoint": ("mlx_atomistic.dft.kpoints", "KPoint"),
    "KPointMesh": ("mlx_atomistic.dft.kpoints", "KPointMesh"),
    "KineticPreconditioner": ("mlx_atomistic.dft.operators", "KineticPreconditioner"),
    "KohnShamOperator": ("mlx_atomistic.dft.operators", "KohnShamOperator"),
    "LDACorrelationPW92": ("mlx_atomistic.dft.xc", "LDACorrelationPW92"),
    "LDACorrelationPZ81": ("mlx_atomistic.dft.xc", "LDACorrelationPZ81"),
    "LDAExchangeCorrelation": ("mlx_atomistic.dft.xc", "LDAExchangeCorrelation"),
    "LinearMixer": ("mlx_atomistic.dft.mixing", "LinearMixer"),
    "LocalGaussianPseudopotential": (
        "mlx_atomistic.dft.potentials",
        "LocalGaussianPseudopotential",
    ),
    "LocalPseudopotentialField": (
        "mlx_atomistic.dft.pseudopotentials",
        "LocalPseudopotentialField",
    ),
    "MonkhorstPackGrid": ("mlx_atomistic.dft.kpoints", "MonkhorstPackGrid"),
    "NonlocalProjectorData": ("mlx_atomistic.dft.pseudopotentials", "NonlocalProjectorData"),
    "NonlocalPseudopotentialOperator": (
        "mlx_atomistic.dft.nonlocal_pseudopotential",
        "NonlocalPseudopotentialOperator",
    ),
    "OccupationResult": ("mlx_atomistic.dft.occupations", "OccupationResult"),
    "PBEExchangeCorrelation": ("mlx_atomistic.dft.gga", "PBEExchangeCorrelation"),
    "PERIODIC_DENSITY_VOLUME_SCHEMA": (
        "mlx_atomistic.dft.periodic_density_volume",
        "PERIODIC_DENSITY_VOLUME_SCHEMA",
    ),
    "PERIODIC_PHONON_SAMPLES_SCHEMA": (
        "mlx_atomistic.dft.periodic_phonon_persistence",
        "PERIODIC_PHONON_SAMPLES_SCHEMA",
    ),
    "PERIODIC_SCF_CHECKPOINT_KIND": ("mlx_atomistic.dft.artifacts", "PERIODIC_SCF_CHECKPOINT_KIND"),
    "PERIODIC_SCF_CHECKPOINT_SCHEMA": (
        "mlx_atomistic.dft.artifacts",
        "PERIODIC_SCF_CHECKPOINT_SCHEMA",
    ),
    "PERIODIC_SCF_COMMAND_KIND": ("mlx_atomistic.dft.artifacts", "PERIODIC_SCF_COMMAND_KIND"),
    "PeriodicBandPointResult": ("mlx_atomistic.dft.periodic_scf", "PeriodicBandPointResult"),
    "PeriodicBandStructureResult": (
        "mlx_atomistic.dft.periodic_scf",
        "PeriodicBandStructureResult",
    ),
    "PeriodicCellOptimizationConfig": (
        "mlx_atomistic.dft.periodic_cell_optimization",
        "PeriodicCellOptimizationConfig",
    ),
    "PeriodicCellOptimizationResult": (
        "mlx_atomistic.dft.periodic_cell_optimization",
        "PeriodicCellOptimizationResult",
    ),
    "PeriodicCellOptimizationStep": (
        "mlx_atomistic.dft.periodic_cell_optimization",
        "PeriodicCellOptimizationStep",
    ),
    "PeriodicCollinearSpinConfig": (
        "mlx_atomistic.dft.periodic_scf",
        "PeriodicCollinearSpinConfig",
    ),
    "PeriodicConvergenceCriterion": (
        "mlx_atomistic.dft.periodic_convergence",
        "PeriodicConvergenceCriterion",
    ),
    "PeriodicConvergenceMetric": (
        "mlx_atomistic.dft.periodic_convergence",
        "PeriodicConvergenceMetric",
    ),
    "PeriodicConvergencePoint": (
        "mlx_atomistic.dft.periodic_convergence",
        "PeriodicConvergencePoint",
    ),
    "PeriodicConvergenceReport": (
        "mlx_atomistic.dft.periodic_convergence",
        "PeriodicConvergenceReport",
    ),
    "PeriodicDFTSystem": ("mlx_atomistic.dft.periodic_scf", "PeriodicDFTSystem"),
    "PeriodicDOSChannel": ("mlx_atomistic.dft.periodic_scf", "PeriodicDOSChannel"),
    "PeriodicDOSResult": ("mlx_atomistic.dft.periodic_scf", "PeriodicDOSResult"),
    "PeriodicDavidsonConfig": ("mlx_atomistic.dft.periodic_scf", "PeriodicDavidsonConfig"),
    "PeriodicDensityVolume": ("mlx_atomistic.dft.periodic_density_volume", "PeriodicDensityVolume"),
    "PeriodicDisplacementMember": (
        "mlx_atomistic.dft.periodic_phonons",
        "PeriodicDisplacementMember",
    ),
    "PeriodicDisplacementOrbit": (
        "mlx_atomistic.dft.periodic_phonons",
        "PeriodicDisplacementOrbit",
    ),
    "PeriodicDisplacementPlan": ("mlx_atomistic.dft.periodic_phonons", "PeriodicDisplacementPlan"),
    "PeriodicEigenResult": ("mlx_atomistic.dft.periodic_scf", "PeriodicEigenResult"),
    "PeriodicFermiDiracSmearing": ("mlx_atomistic.dft.periodic_scf", "PeriodicFermiDiracSmearing"),
    "PeriodicForceResult": ("mlx_atomistic.dft.periodic_forces", "PeriodicForceResult"),
    "PeriodicFrozenDensity": ("mlx_atomistic.dft.periodic_scf", "PeriodicFrozenDensity"),
    "PeriodicGTHNonlocalOperator": (
        "mlx_atomistic.dft.periodic_gth",
        "PeriodicGTHNonlocalOperator",
    ),
    "PeriodicGeometryOptimizationConfig": (
        "mlx_atomistic.dft.periodic_optimization",
        "PeriodicGeometryOptimizationConfig",
    ),
    "PeriodicGeometryOptimizationResult": (
        "mlx_atomistic.dft.periodic_optimization",
        "PeriodicGeometryOptimizationResult",
    ),
    "PeriodicGeometryOptimizationStep": (
        "mlx_atomistic.dft.periodic_optimization",
        "PeriodicGeometryOptimizationStep",
    ),
    "PeriodicKPointResult": ("mlx_atomistic.dft.periodic_scf", "PeriodicKPointResult"),
    "PeriodicKohnShamOperator": ("mlx_atomistic.dft.periodic_scf", "PeriodicKohnShamOperator"),
    "PeriodicNLCCXCResult": ("mlx_atomistic.dft.periodic_upf", "PeriodicNLCCXCResult"),
    "PeriodicPhononConfig": ("mlx_atomistic.dft.periodic_phonons", "PeriodicPhononConfig"),
    "PeriodicPhononConvergenceResult": (
        "mlx_atomistic.dft.periodic_phonons",
        "PeriodicPhononConvergenceResult",
    ),
    "PeriodicPhononResult": ("mlx_atomistic.dft.periodic_phonons", "PeriodicPhononResult"),
    "PeriodicPhononSample": ("mlx_atomistic.dft.periodic_phonons", "PeriodicPhononSample"),
    "PeriodicPhononSampleSet": ("mlx_atomistic.dft.periodic_phonons", "PeriodicPhononSampleSet"),
    "PeriodicPhononSymmetry": ("mlx_atomistic.dft.periodic_phonons", "PeriodicPhononSymmetry"),
    "PeriodicSCFCheckpoint": ("mlx_atomistic.dft.artifacts", "PeriodicSCFCheckpoint"),
    "PeriodicSCFConfig": ("mlx_atomistic.dft.periodic_scf", "PeriodicSCFConfig"),
    "PeriodicSCFContinuation": ("mlx_atomistic.dft.periodic_scf", "PeriodicSCFContinuation"),
    "PeriodicSCFExecutionIdentity": ("mlx_atomistic.dft.artifacts", "PeriodicSCFExecutionIdentity"),
    "PeriodicSCFResult": ("mlx_atomistic.dft.periodic_scf", "PeriodicSCFResult"),
    "PeriodicSpinChannelResult": ("mlx_atomistic.dft.periodic_scf", "PeriodicSpinChannelResult"),
    "PeriodicStressConfig": ("mlx_atomistic.dft.periodic_stress", "PeriodicStressConfig"),
    "PeriodicStressResult": ("mlx_atomistic.dft.periodic_stress", "PeriodicStressResult"),
    "PeriodicStressSample": ("mlx_atomistic.dft.periodic_stress", "PeriodicStressSample"),
    "PeriodicUPFNonlocalOperator": (
        "mlx_atomistic.dft.periodic_upf",
        "PeriodicUPFNonlocalOperator",
    ),
    "PeriodicUnfoldedBandStructureResult": (
        "mlx_atomistic.dft.band_unfolding",
        "PeriodicUnfoldedBandStructureResult",
    ),
    "PlaneWaveBasis": ("mlx_atomistic.dft.plane_wave", "PlaneWaveBasis"),
    "ProductionPBEExchangeCorrelation": (
        "mlx_atomistic.dft.gga",
        "ProductionPBEExchangeCorrelation",
    ),
    "ProductionSpinPBEExchangeCorrelation": (
        "mlx_atomistic.dft.spin_gga",
        "ProductionSpinPBEExchangeCorrelation",
    ),
    "ProjectorSet": ("mlx_atomistic.dft.nonlocal_pseudopotential", "ProjectorSet"),
    "PseudopotentialData": ("mlx_atomistic.dft.pseudopotentials", "PseudopotentialData"),
    "PseudopotentialFormat": ("mlx_atomistic.dft.pseudopotentials", "PseudopotentialFormat"),
    "PulayDIISMixer": ("mlx_atomistic.dft.mixing", "PulayDIISMixer"),
    "RadialGrid": ("mlx_atomistic.dft.pseudopotentials", "RadialGrid"),
    "RealSpaceGrid": ("mlx_atomistic.dft.grids", "RealSpaceGrid"),
    "ReciprocalGrid": ("mlx_atomistic.dft.grids", "ReciprocalGrid"),
    "ReferenceComparisonResult": ("mlx_atomistic.dft.references", "ReferenceComparisonResult"),
    "ReferenceDFTCase": ("mlx_atomistic.dft.references", "ReferenceDFTCase"),
    "RuntimeObserver": ("mlx_atomistic.dft._runtime_observer", "RuntimeObserver"),
    "SCFConfig": ("mlx_atomistic.dft.scf", "SCFConfig"),
    "SCFForceConsistencyResult": ("mlx_atomistic.dft.forces", "SCFForceConsistencyResult"),
    "SCFResult": ("mlx_atomistic.dft.scf", "SCFResult"),
    "SpinMode": ("mlx_atomistic.dft.occupations", "SpinMode"),
    "SpinXCResult": ("mlx_atomistic.dft.spin_gga", "SpinXCResult"),
    "StressResult": ("mlx_atomistic.dft.stress", "StressResult"),
    "SubspaceDiagonalizer": ("mlx_atomistic.dft.operators", "SubspaceDiagonalizer"),
    "TimeReversalOwnership": ("mlx_atomistic.dft.kpoints", "TimeReversalOwnership"),
    "TimeReversalOwnershipEntry": ("mlx_atomistic.dft.kpoints", "TimeReversalOwnershipEntry"),
    "XCResult": ("mlx_atomistic.dft.xc", "XCResult"),
    "admit_time_reversal_bases": ("mlx_atomistic.dft.kpoints", "admit_time_reversal_bases"),
    "apply_hamiltonian": ("mlx_atomistic.dft.operators", "apply_hamiltonian"),
    "apply_hartree_xc_potential": ("mlx_atomistic.dft.operators", "apply_hartree_xc_potential"),
    "apply_kinetic": ("mlx_atomistic.dft.operators", "apply_kinetic"),
    "apply_local_potential": ("mlx_atomistic.dft.operators", "apply_local_potential"),
    "apply_nonlocal_pseudopotential": (
        "mlx_atomistic.dft.nonlocal_pseudopotential",
        "apply_nonlocal_pseudopotential",
    ),
    "assemble_periodic_phonons": (
        "mlx_atomistic.dft.periodic_phonons",
        "assemble_periodic_phonons",
    ),
    "build_time_reversal_ownership": ("mlx_atomistic.dft.kpoints", "build_time_reversal_ownership"),
    "center_center_energy": ("mlx_atomistic.dft.system", "center_center_energy"),
    "center_center_forces": ("mlx_atomistic.dft.system", "center_center_forces"),
    "compare_periodic_convergence": (
        "mlx_atomistic.dft.periodic_convergence",
        "compare_periodic_convergence",
    ),
    "compare_periodic_phonon_displacements": (
        "mlx_atomistic.dft.periodic_phonons",
        "compare_periodic_phonon_displacements",
    ),
    "compare_reference_case": ("mlx_atomistic.dft.references", "compare_reference_case"),
    "cubic_reciprocal_symmetry_operations": (
        "mlx_atomistic.dft.kpoints",
        "cubic_reciprocal_symmetry_operations",
    ),
    "density_from_orbitals": ("mlx_atomistic.dft.density", "density_from_orbitals"),
    "dft_qm_scope_readiness_report": (
        "mlx_atomistic.dft.references",
        "dft_qm_scope_readiness_report",
    ),
    "electron_count": ("mlx_atomistic.dft.potentials", "electron_count"),
    "energy_decomposition": ("mlx_atomistic.dft.potentials", "energy_decomposition"),
    "evaluate_periodic_phonon_sample": (
        "mlx_atomistic.dft.periodic_phonons",
        "evaluate_periodic_phonon_sample",
    ),
    "fft3": ("mlx_atomistic.dft.fft", "fft3"),
    "fft_backend": ("mlx_atomistic.dft.fft", "fft_backend"),
    "finite_difference_stress": ("mlx_atomistic.dft.stress", "finite_difference_stress"),
    "fold_band_path_to_supercell": (
        "mlx_atomistic.dft.band_unfolding",
        "fold_band_path_to_supercell",
    ),
    "geometry_demo_system": ("mlx_atomistic.dft.optimization", "geometry_demo_system"),
    "get_dft_qm_scope_report": ("mlx_atomistic.dft.references", "get_dft_qm_scope_report"),
    "gth_local_potential_grid": ("mlx_atomistic.dft.periodic_gth", "gth_local_potential_grid"),
    "gth_local_reciprocal_coefficients": (
        "mlx_atomistic.dft.periodic_gth",
        "gth_local_reciprocal_coefficients",
    ),
    "hartree_potential": ("mlx_atomistic.dft.potentials", "hartree_potential"),
    "ifft3": ("mlx_atomistic.dft.fft", "ifft3"),
    "inspect_periodic_scf_checkpoint": (
        "mlx_atomistic.dft.artifacts",
        "inspect_periodic_scf_checkpoint",
    ),
    "lda_exchange_energy_potential": (
        "mlx_atomistic.dft.potentials",
        "lda_exchange_energy_potential",
    ),
    "load_dense_scf_restart": ("mlx_atomistic.dft.restart", "load_dense_scf_restart"),
    "load_geometry_optimization": ("mlx_atomistic.dft.optimization", "load_geometry_optimization"),
    "load_periodic_scf_checkpoint": ("mlx_atomistic.dft.artifacts", "load_periodic_scf_checkpoint"),
    "local_pseudopotential_forces": (
        "mlx_atomistic.dft.potentials",
        "local_pseudopotential_forces",
    ),
    "magnetization_density": ("mlx_atomistic.dft.occupations", "magnetization_density"),
    "nonlocal_pseudopotential_energy": (
        "mlx_atomistic.dft.nonlocal_pseudopotential",
        "nonlocal_pseudopotential_energy",
    ),
    "normalize_orbitals": ("mlx_atomistic.dft.density", "normalize_orbitals"),
    "optimize_geometry": ("mlx_atomistic.dft.optimization", "optimize_geometry"),
    "optimize_periodic_cell": (
        "mlx_atomistic.dft.periodic_cell_optimization",
        "optimize_periodic_cell",
    ),
    "optimize_periodic_geometry": (
        "mlx_atomistic.dft.periodic_optimization",
        "optimize_periodic_geometry",
    ),
    "orbital_residuals": ("mlx_atomistic.dft.operators", "orbital_residuals"),
    "orthonormality_error": ("mlx_atomistic.dft.operators", "orthonormality_error"),
    "periodic_analytic_stress": ("mlx_atomistic.dft.periodic_stress", "periodic_analytic_stress"),
    "periodic_density_of_states": ("mlx_atomistic.dft.periodic_scf", "periodic_density_of_states"),
    "periodic_density_volume": (
        "mlx_atomistic.dft.periodic_density_volume",
        "periodic_density_volume",
    ),
    "periodic_ewald_energy": ("mlx_atomistic.dft.periodic_electrostatics", "periodic_ewald_energy"),
    "periodic_ewald_forces": ("mlx_atomistic.dft.periodic_electrostatics", "periodic_ewald_forces"),
    "periodic_ewald_stress": ("mlx_atomistic.dft.periodic_electrostatics", "periodic_ewald_stress"),
    "periodic_finite_difference_stress": (
        "mlx_atomistic.dft.periodic_stress",
        "periodic_finite_difference_stress",
    ),
    "periodic_gth_local_forces": ("mlx_atomistic.dft.periodic_gth", "periodic_gth_local_forces"),
    "periodic_phonon_displaced_system": (
        "mlx_atomistic.dft.periodic_phonons",
        "periodic_phonon_displaced_system",
    ),
    "periodic_scf_calculation_contract": (
        "mlx_atomistic.dft.artifacts",
        "periodic_scf_calculation_contract",
    ),
    "periodic_scf_execution_settings": (
        "mlx_atomistic.dft.artifacts",
        "periodic_scf_execution_settings",
    ),
    "periodic_scf_forces": ("mlx_atomistic.dft.periodic_forces", "periodic_scf_forces"),
    "periodic_scf_initialization_identity": (
        "mlx_atomistic.dft.artifacts",
        "periodic_scf_initialization_identity",
    ),
    "periodic_upf_local_forces": ("mlx_atomistic.dft.periodic_upf", "periodic_upf_local_forces"),
    "periodic_upf_nlcc_forces": ("mlx_atomistic.dft.periodic_upf", "periodic_upf_nlcc_forces"),
    "periodic_upf_nlcc_stress": ("mlx_atomistic.dft.periodic_upf", "periodic_upf_nlcc_stress"),
    "periodic_upf_nlcc_xc": ("mlx_atomistic.dft.periodic_upf", "periodic_upf_nlcc_xc"),
    "plan_periodic_phonon_displacements": (
        "mlx_atomistic.dft.periodic_phonons",
        "plan_periodic_phonon_displacements",
    ),
    "publish_periodic_scf_checkpoint": (
        "mlx_atomistic.dft.artifacts",
        "publish_periodic_scf_checkpoint",
    ),
    "read_gth": ("mlx_atomistic.dft.pseudopotentials", "read_gth"),
    "read_periodic_density_volume": (
        "mlx_atomistic.dft.periodic_density_volume",
        "read_periodic_density_volume",
    ),
    "read_periodic_phonon_samples": (
        "mlx_atomistic.dft.periodic_phonon_persistence",
        "read_periodic_phonon_samples",
    ),
    "read_upf": ("mlx_atomistic.dft.pseudopotentials", "read_upf"),
    "real_to_reciprocal": ("mlx_atomistic.dft.fft", "real_to_reciprocal"),
    "reciprocal_symmetry_operations_for_cell": (
        "mlx_atomistic.dft.kpoints",
        "reciprocal_symmetry_operations_for_cell",
    ),
    "reciprocal_to_real": ("mlx_atomistic.dft.fft", "reciprocal_to_real"),
    "recommend_fft_grid": ("mlx_atomistic.dft.grids", "recommend_fft_grid"),
    "reduce_kpoint_mesh_by_symmetry": (
        "mlx_atomistic.dft.kpoints",
        "reduce_kpoint_mesh_by_symmetry",
    ),
    "run_band_structure": ("mlx_atomistic.dft.kpoints", "run_band_structure"),
    "run_periodic_band_structure": (
        "mlx_atomistic.dft.periodic_scf",
        "run_periodic_band_structure",
    ),
    "run_periodic_scf": ("mlx_atomistic.dft.periodic_scf", "run_periodic_scf"),
    "run_periodic_scf_checkpointed": (
        "mlx_atomistic.dft.artifacts",
        "run_periodic_scf_checkpointed",
    ),
    "run_scf": ("mlx_atomistic.dft.scf", "run_scf"),
    "save_dense_scf_restart": ("mlx_atomistic.dft.restart", "save_dense_scf_restart"),
    "save_geometry_optimization": ("mlx_atomistic.dft.optimization", "save_geometry_optimization"),
    "scf_total_energy_forces": ("mlx_atomistic.dft.forces", "scf_total_energy_forces"),
    "solve_periodic_eigenproblem": (
        "mlx_atomistic.dft.periodic_scf",
        "solve_periodic_eigenproblem",
    ),
    "spin_density_from_orbitals": ("mlx_atomistic.dft.occupations", "spin_density_from_orbitals"),
    "unfold_periodic_band_structure": (
        "mlx_atomistic.dft.band_unfolding",
        "unfold_periodic_band_structure",
    ),
    "upf_core_charge_density_grid": (
        "mlx_atomistic.dft.periodic_upf",
        "upf_core_charge_density_grid",
    ),
    "upf_core_charge_reciprocal_coefficients": (
        "mlx_atomistic.dft.periodic_upf",
        "upf_core_charge_reciprocal_coefficients",
    ),
    "upf_local_potential_grid": ("mlx_atomistic.dft.periodic_upf", "upf_local_potential_grid"),
    "upf_local_reciprocal_coefficients": (
        "mlx_atomistic.dft.periodic_upf",
        "upf_local_reciprocal_coefficients",
    ),
    "write_periodic_density_volume": (
        "mlx_atomistic.dft.periodic_density_volume",
        "write_periodic_density_volume",
    ),
    "write_periodic_phonon_samples": (
        "mlx_atomistic.dft.periodic_phonon_persistence",
        "write_periodic_phonon_samples",
    ),
}

_SUBMODULES: frozenset[str] = frozenset(
    module_name.rsplit(".", 1)[-1]
    for module_name, _ in _EXPORTS.values()
    if not module_name.rsplit(".", 1)[-1].startswith("_")
    and module_name.rsplit(".", 1)[-1] not in _EXPORTS
)

__all__ = [
    "ATOMIC_MASS_UNIT_TO_ELECTRON_MASS",
    "BandPath",
    "BandStructureResult",
    "DFTQMScopeEntry",
    "DFTQMScopeReport",
    "DFTSystem",
    "DavidsonDiagonalizer",
    "DenseHamiltonianReference",
    "DenseSCFRestart",
    "DiagonalizationResult",
    "DiracExchange",
    "EigensolverConfig",
    "ExchangeCorrelationFunctional",
    "FermiDiracOccupations",
    "FixedOccupations",
    "FoldedBandPath",
    "GTHProjectorChannel",
    "GammaCenteredGrid",
    "GeometryOptimizationConfig",
    "GeometryOptimizationRecord",
    "GeometryOptimizationResult",
    "GeometryOptimizationStep",
    "HARTREE_TO_WAVENUMBER_CM1",
    "Ion",
    "IonCollection",
    "KPoint",
    "KPointMesh",
    "KineticPreconditioner",
    "KohnShamOperator",
    "LDACorrelationPW92",
    "LDACorrelationPZ81",
    "LDAExchangeCorrelation",
    "LinearMixer",
    "LocalGaussianPseudopotential",
    "LocalPseudopotentialField",
    "MonkhorstPackGrid",
    "NonlocalProjectorData",
    "NonlocalPseudopotentialOperator",
    "OccupationResult",
    "PBEExchangeCorrelation",
    "PERIODIC_DENSITY_VOLUME_SCHEMA",
    "PERIODIC_PHONON_SAMPLES_SCHEMA",
    "PERIODIC_SCF_CHECKPOINT_KIND",
    "PERIODIC_SCF_CHECKPOINT_SCHEMA",
    "PERIODIC_SCF_COMMAND_KIND",
    "PeriodicBandPointResult",
    "PeriodicBandStructureResult",
    "PeriodicCellOptimizationConfig",
    "PeriodicCellOptimizationResult",
    "PeriodicCellOptimizationStep",
    "PeriodicCollinearSpinConfig",
    "PeriodicConvergenceCriterion",
    "PeriodicConvergenceMetric",
    "PeriodicConvergencePoint",
    "PeriodicConvergenceReport",
    "PeriodicDFTSystem",
    "PeriodicDOSChannel",
    "PeriodicDOSResult",
    "PeriodicDavidsonConfig",
    "PeriodicDensityVolume",
    "PeriodicDisplacementMember",
    "PeriodicDisplacementOrbit",
    "PeriodicDisplacementPlan",
    "PeriodicEigenResult",
    "PeriodicFermiDiracSmearing",
    "PeriodicForceResult",
    "PeriodicFrozenDensity",
    "PeriodicGTHNonlocalOperator",
    "PeriodicGeometryOptimizationConfig",
    "PeriodicGeometryOptimizationResult",
    "PeriodicGeometryOptimizationStep",
    "PeriodicKPointResult",
    "PeriodicKohnShamOperator",
    "PeriodicNLCCXCResult",
    "PeriodicPhononConfig",
    "PeriodicPhononConvergenceResult",
    "PeriodicPhononResult",
    "PeriodicPhononSample",
    "PeriodicPhononSampleSet",
    "PeriodicPhononSymmetry",
    "PeriodicSCFCheckpoint",
    "PeriodicSCFConfig",
    "PeriodicSCFContinuation",
    "PeriodicSCFExecutionIdentity",
    "PeriodicSCFResult",
    "PeriodicSpinChannelResult",
    "PeriodicStressConfig",
    "PeriodicStressResult",
    "PeriodicStressSample",
    "PeriodicUPFNonlocalOperator",
    "PeriodicUnfoldedBandStructureResult",
    "PlaneWaveBasis",
    "ProductionPBEExchangeCorrelation",
    "ProductionSpinPBEExchangeCorrelation",
    "ProjectorSet",
    "PseudopotentialData",
    "PseudopotentialFormat",
    "PulayDIISMixer",
    "RadialGrid",
    "RealSpaceGrid",
    "ReciprocalGrid",
    "ReferenceComparisonResult",
    "ReferenceDFTCase",
    "RuntimeObserver",
    "SCFConfig",
    "SCFForceConsistencyResult",
    "SCFResult",
    "SpinMode",
    "SpinXCResult",
    "StressResult",
    "SubspaceDiagonalizer",
    "TimeReversalOwnership",
    "TimeReversalOwnershipEntry",
    "XCResult",
    "admit_time_reversal_bases",
    "apply_hamiltonian",
    "apply_hartree_xc_potential",
    "apply_kinetic",
    "apply_local_potential",
    "apply_nonlocal_pseudopotential",
    "assemble_periodic_phonons",
    "build_time_reversal_ownership",
    "center_center_energy",
    "center_center_forces",
    "compare_periodic_convergence",
    "compare_periodic_phonon_displacements",
    "compare_reference_case",
    "cubic_reciprocal_symmetry_operations",
    "density_from_orbitals",
    "dft_qm_scope_readiness_report",
    "electron_count",
    "energy_decomposition",
    "evaluate_periodic_phonon_sample",
    "fft3",
    "fft_backend",
    "finite_difference_stress",
    "fold_band_path_to_supercell",
    "geometry_demo_system",
    "get_dft_qm_scope_report",
    "gth_local_potential_grid",
    "gth_local_reciprocal_coefficients",
    "hartree_potential",
    "ifft3",
    "inspect_periodic_scf_checkpoint",
    "lda_exchange_energy_potential",
    "load_dense_scf_restart",
    "load_geometry_optimization",
    "load_periodic_scf_checkpoint",
    "local_pseudopotential_forces",
    "magnetization_density",
    "nonlocal_pseudopotential_energy",
    "normalize_orbitals",
    "optimize_geometry",
    "optimize_periodic_cell",
    "optimize_periodic_geometry",
    "orbital_residuals",
    "orthonormality_error",
    "periodic_analytic_stress",
    "periodic_density_of_states",
    "periodic_density_volume",
    "periodic_ewald_energy",
    "periodic_ewald_forces",
    "periodic_ewald_stress",
    "periodic_finite_difference_stress",
    "periodic_gth_local_forces",
    "periodic_phonon_displaced_system",
    "periodic_scf_calculation_contract",
    "periodic_scf_execution_settings",
    "periodic_scf_forces",
    "periodic_scf_initialization_identity",
    "periodic_upf_local_forces",
    "periodic_upf_nlcc_forces",
    "periodic_upf_nlcc_stress",
    "periodic_upf_nlcc_xc",
    "plan_periodic_phonon_displacements",
    "publish_periodic_scf_checkpoint",
    "read_gth",
    "read_periodic_density_volume",
    "read_periodic_phonon_samples",
    "read_upf",
    "real_to_reciprocal",
    "reciprocal_symmetry_operations_for_cell",
    "reciprocal_to_real",
    "recommend_fft_grid",
    "reduce_kpoint_mesh_by_symmetry",
    "run_band_structure",
    "run_periodic_band_structure",
    "run_periodic_scf",
    "run_periodic_scf_checkpointed",
    "run_scf",
    "save_dense_scf_restart",
    "save_geometry_optimization",
    "scf_total_energy_forces",
    "solve_periodic_eigenproblem",
    "spin_density_from_orbitals",
    "unfold_periodic_band_structure",
    "upf_core_charge_density_grid",
    "upf_core_charge_reciprocal_coefficients",
    "upf_local_potential_grid",
    "upf_local_reciprocal_coefficients",
    "write_periodic_density_volume",
    "write_periodic_phonon_samples",
]


def __getattr__(name: str) -> Any:
    """Resolve lazily exported DFT symbols and public submodules on first access."""

    target = _EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        leaf = module_name.rsplit(".", 1)[-1]
        if leaf != name and leaf in _EXPORTS and _EXPORTS[leaf][0] == module_name:
            globals()[leaf] = getattr(module, _EXPORTS[leaf][1])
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
