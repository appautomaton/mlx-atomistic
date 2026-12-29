"""Enhanced sampling collective variables, umbrella restraints, MBAR, and metadynamics."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlx_atomistic.enhanced_sampling.alchemical import (
        ABFECycleResult,
        AlchemicalLigandPotential,
        AlchemicalState,
        assemble_abfe_cycle,
        build_alchemical_force_terms,
        evaluate_alchemical_derivatives,
        evaluate_alchemical_u_kn,
    )
    from mlx_atomistic.enhanced_sampling.analysis import (
        BinExpectation2DResult,
        MicrostateSampleResult,
        TimeSlicedConvergenceResult,
        TransitionCountResult,
        basin_free_energy_difference,
        bin_expectation_2d_from_mbar,
        count_basin_transitions,
        metadynamics_time_sliced_convergence,
        sample_bin_microstates,
        tiwary_parrinello_reweight,
    )
    from mlx_atomistic.enhanced_sampling.bundles import (
        ENHANCED_SAMPLING_BUNDLE_SCHEMA,
        verify_enhanced_sampling_bundle,
        write_enhanced_sampling_bundle,
    )
    from mlx_atomistic.enhanced_sampling.cv import (
        CollectiveVariable,
        COMDistanceCV,
        DihedralCV,
        DistanceCombinationCV,
        DistanceCV,
        wrap_periodic_angle,
    )
    from mlx_atomistic.enhanced_sampling.mbar import (
        MBARResult,
        PMF1DResult,
        PMF2DResult,
        StatePathResult,
        binding_free_energy_from_1d_pmf,
        circular_statistical_inefficiency,
        pmf_1d_from_mbar,
        pmf_2d_from_mbar,
        solve_mbar,
        state_path_from_mbar,
        statistical_inefficiency,
    )
    from mlx_atomistic.enhanced_sampling.metadynamics import (
        MetadynamicsResult,
        WellTemperedMetadynamicsBias,
        simulate_metadynamics_nvt,
    )
    from mlx_atomistic.enhanced_sampling.mixing import (
        HiddenStateComparison,
        HiddenStateMixingResult,
        HiddenStateRun,
        HiddenStateRunSummary,
        diagnose_hidden_state_mixing,
    )
    from mlx_atomistic.enhanced_sampling.restraints import (
        BoreschRestraintPotential,
        COMRestraintPotential,
    )
    from mlx_atomistic.enhanced_sampling.thermodynamic_integration import (
        ThermodynamicIntegrationResult,
        integrate_mean_derivatives,
    )
    from mlx_atomistic.enhanced_sampling.umbrella import (
        HarmonicCVBiasPotential,
        PeriodicTorsionBiasPotential,
        UmbrellaBias,
        UmbrellaWindowResult,
        evaluate_umbrella_bias_matrix,
        run_umbrella_window,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "ABFECycleResult": (
        "mlx_atomistic.enhanced_sampling.alchemical",
        "ABFECycleResult",
    ),
    "AlchemicalLigandPotential": (
        "mlx_atomistic.enhanced_sampling.alchemical",
        "AlchemicalLigandPotential",
    ),
    "AlchemicalState": (
        "mlx_atomistic.enhanced_sampling.alchemical",
        "AlchemicalState",
    ),
    "BinExpectation2DResult": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "BinExpectation2DResult",
    ),
    "BoreschRestraintPotential": (
        "mlx_atomistic.enhanced_sampling.restraints",
        "BoreschRestraintPotential",
    ),
    "COMDistanceCV": ("mlx_atomistic.enhanced_sampling.cv", "COMDistanceCV"),
    "COMRestraintPotential": (
        "mlx_atomistic.enhanced_sampling.restraints",
        "COMRestraintPotential",
    ),
    "CollectiveVariable": ("mlx_atomistic.enhanced_sampling.cv", "CollectiveVariable"),
    "DihedralCV": ("mlx_atomistic.enhanced_sampling.cv", "DihedralCV"),
    "DistanceCV": ("mlx_atomistic.enhanced_sampling.cv", "DistanceCV"),
    "DistanceCombinationCV": (
        "mlx_atomistic.enhanced_sampling.cv",
        "DistanceCombinationCV",
    ),
    "ENHANCED_SAMPLING_BUNDLE_SCHEMA": (
        "mlx_atomistic.enhanced_sampling.bundles",
        "ENHANCED_SAMPLING_BUNDLE_SCHEMA",
    ),
    "HarmonicCVBiasPotential": (
        "mlx_atomistic.enhanced_sampling.umbrella",
        "HarmonicCVBiasPotential",
    ),
    "HiddenStateComparison": ("mlx_atomistic.enhanced_sampling.mixing", "HiddenStateComparison"),
    "HiddenStateMixingResult": (
        "mlx_atomistic.enhanced_sampling.mixing",
        "HiddenStateMixingResult",
    ),
    "HiddenStateRun": ("mlx_atomistic.enhanced_sampling.mixing", "HiddenStateRun"),
    "HiddenStateRunSummary": ("mlx_atomistic.enhanced_sampling.mixing", "HiddenStateRunSummary"),
    "MBARResult": ("mlx_atomistic.enhanced_sampling.mbar", "MBARResult"),
    "MetadynamicsResult": (
        "mlx_atomistic.enhanced_sampling.metadynamics",
        "MetadynamicsResult",
    ),
    "MicrostateSampleResult": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "MicrostateSampleResult",
    ),
    "PMF1DResult": ("mlx_atomistic.enhanced_sampling.mbar", "PMF1DResult"),
    "PMF2DResult": ("mlx_atomistic.enhanced_sampling.mbar", "PMF2DResult"),
    "PeriodicTorsionBiasPotential": (
        "mlx_atomistic.enhanced_sampling.umbrella",
        "PeriodicTorsionBiasPotential",
    ),
    "StatePathResult": ("mlx_atomistic.enhanced_sampling.mbar", "StatePathResult"),
    "ThermodynamicIntegrationResult": (
        "mlx_atomistic.enhanced_sampling.thermodynamic_integration",
        "ThermodynamicIntegrationResult",
    ),
    "TimeSlicedConvergenceResult": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "TimeSlicedConvergenceResult",
    ),
    "TransitionCountResult": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "TransitionCountResult",
    ),
    "UmbrellaBias": ("mlx_atomistic.enhanced_sampling.umbrella", "UmbrellaBias"),
    "UmbrellaWindowResult": (
        "mlx_atomistic.enhanced_sampling.umbrella",
        "UmbrellaWindowResult",
    ),
    "WellTemperedMetadynamicsBias": (
        "mlx_atomistic.enhanced_sampling.metadynamics",
        "WellTemperedMetadynamicsBias",
    ),
    "assemble_abfe_cycle": (
        "mlx_atomistic.enhanced_sampling.alchemical",
        "assemble_abfe_cycle",
    ),
    "basin_free_energy_difference": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "basin_free_energy_difference",
    ),
    "bin_expectation_2d_from_mbar": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "bin_expectation_2d_from_mbar",
    ),
    "binding_free_energy_from_1d_pmf": (
        "mlx_atomistic.enhanced_sampling.mbar",
        "binding_free_energy_from_1d_pmf",
    ),
    "build_alchemical_force_terms": (
        "mlx_atomistic.enhanced_sampling.alchemical",
        "build_alchemical_force_terms",
    ),
    "circular_statistical_inefficiency": (
        "mlx_atomistic.enhanced_sampling.mbar",
        "circular_statistical_inefficiency",
    ),
    "count_basin_transitions": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "count_basin_transitions",
    ),
    "diagnose_hidden_state_mixing": (
        "mlx_atomistic.enhanced_sampling.mixing",
        "diagnose_hidden_state_mixing",
    ),
    "evaluate_alchemical_derivatives": (
        "mlx_atomistic.enhanced_sampling.alchemical",
        "evaluate_alchemical_derivatives",
    ),
    "evaluate_alchemical_u_kn": (
        "mlx_atomistic.enhanced_sampling.alchemical",
        "evaluate_alchemical_u_kn",
    ),
    "evaluate_umbrella_bias_matrix": (
        "mlx_atomistic.enhanced_sampling.umbrella",
        "evaluate_umbrella_bias_matrix",
    ),
    "integrate_mean_derivatives": (
        "mlx_atomistic.enhanced_sampling.thermodynamic_integration",
        "integrate_mean_derivatives",
    ),
    "metadynamics_time_sliced_convergence": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "metadynamics_time_sliced_convergence",
    ),
    "pmf_1d_from_mbar": ("mlx_atomistic.enhanced_sampling.mbar", "pmf_1d_from_mbar"),
    "pmf_2d_from_mbar": ("mlx_atomistic.enhanced_sampling.mbar", "pmf_2d_from_mbar"),
    "run_umbrella_window": (
        "mlx_atomistic.enhanced_sampling.umbrella",
        "run_umbrella_window",
    ),
    "sample_bin_microstates": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "sample_bin_microstates",
    ),
    "simulate_metadynamics_nvt": (
        "mlx_atomistic.enhanced_sampling.metadynamics",
        "simulate_metadynamics_nvt",
    ),
    "solve_mbar": ("mlx_atomistic.enhanced_sampling.mbar", "solve_mbar"),
    "state_path_from_mbar": (
        "mlx_atomistic.enhanced_sampling.mbar",
        "state_path_from_mbar",
    ),
    "statistical_inefficiency": (
        "mlx_atomistic.enhanced_sampling.mbar",
        "statistical_inefficiency",
    ),
    "tiwary_parrinello_reweight": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "tiwary_parrinello_reweight",
    ),
    "verify_enhanced_sampling_bundle": (
        "mlx_atomistic.enhanced_sampling.bundles",
        "verify_enhanced_sampling_bundle",
    ),
    "wrap_periodic_angle": ("mlx_atomistic.enhanced_sampling.cv", "wrap_periodic_angle"),
    "write_enhanced_sampling_bundle": (
        "mlx_atomistic.enhanced_sampling.bundles",
        "write_enhanced_sampling_bundle",
    ),
}

_SUBMODULES: frozenset[str] = frozenset(
    module_name.rsplit(".", 1)[-1]
    for module_name, _ in _EXPORTS.values()
    if not module_name.rsplit(".", 1)[-1].startswith("_")
    and module_name.rsplit(".", 1)[-1] not in _EXPORTS
)

__all__ = [
    "ABFECycleResult",
    "AlchemicalLigandPotential",
    "AlchemicalState",
    "BinExpectation2DResult",
    "BoreschRestraintPotential",
    "COMDistanceCV",
    "COMRestraintPotential",
    "CollectiveVariable",
    "DihedralCV",
    "DistanceCV",
    "DistanceCombinationCV",
    "ENHANCED_SAMPLING_BUNDLE_SCHEMA",
    "HarmonicCVBiasPotential",
    "HiddenStateComparison",
    "HiddenStateMixingResult",
    "HiddenStateRun",
    "HiddenStateRunSummary",
    "MBARResult",
    "MetadynamicsResult",
    "MicrostateSampleResult",
    "PMF1DResult",
    "PMF2DResult",
    "PeriodicTorsionBiasPotential",
    "StatePathResult",
    "ThermodynamicIntegrationResult",
    "TimeSlicedConvergenceResult",
    "TransitionCountResult",
    "UmbrellaBias",
    "UmbrellaWindowResult",
    "WellTemperedMetadynamicsBias",
    "assemble_abfe_cycle",
    "basin_free_energy_difference",
    "bin_expectation_2d_from_mbar",
    "binding_free_energy_from_1d_pmf",
    "build_alchemical_force_terms",
    "circular_statistical_inefficiency",
    "count_basin_transitions",
    "diagnose_hidden_state_mixing",
    "evaluate_alchemical_derivatives",
    "evaluate_alchemical_u_kn",
    "evaluate_umbrella_bias_matrix",
    "integrate_mean_derivatives",
    "metadynamics_time_sliced_convergence",
    "pmf_1d_from_mbar",
    "pmf_2d_from_mbar",
    "run_umbrella_window",
    "sample_bin_microstates",
    "simulate_metadynamics_nvt",
    "solve_mbar",
    "state_path_from_mbar",
    "statistical_inefficiency",
    "tiwary_parrinello_reweight",
    "verify_enhanced_sampling_bundle",
    "wrap_periodic_angle",
    "write_enhanced_sampling_bundle",
]


def __getattr__(name: str) -> Any:
    """Resolve lazily exported enhanced-sampling symbols and submodules."""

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
