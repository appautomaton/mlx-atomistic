"""Enhanced sampling collective variables, umbrella restraints, MBAR, and metadynamics."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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
        binding_free_energy_from_1d_pmf,
        circular_statistical_inefficiency,
        pmf_1d_from_mbar,
        pmf_2d_from_mbar,
        solve_mbar,
        statistical_inefficiency,
    )
    from mlx_atomistic.enhanced_sampling.metadynamics import (
        MetadynamicsResult,
        WellTemperedMetadynamicsBias,
        simulate_metadynamics_nvt,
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
    "BinExpectation2DResult": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "BinExpectation2DResult",
    ),
    "COMDistanceCV": ("mlx_atomistic.enhanced_sampling.cv", "COMDistanceCV"),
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
    "circular_statistical_inefficiency": (
        "mlx_atomistic.enhanced_sampling.mbar",
        "circular_statistical_inefficiency",
    ),
    "count_basin_transitions": (
        "mlx_atomistic.enhanced_sampling.analysis",
        "count_basin_transitions",
    ),
    "evaluate_umbrella_bias_matrix": (
        "mlx_atomistic.enhanced_sampling.umbrella",
        "evaluate_umbrella_bias_matrix",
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
    "BinExpectation2DResult",
    "COMDistanceCV",
    "CollectiveVariable",
    "DihedralCV",
    "DistanceCV",
    "DistanceCombinationCV",
    "ENHANCED_SAMPLING_BUNDLE_SCHEMA",
    "HarmonicCVBiasPotential",
    "MBARResult",
    "MetadynamicsResult",
    "MicrostateSampleResult",
    "PMF1DResult",
    "PMF2DResult",
    "PeriodicTorsionBiasPotential",
    "TimeSlicedConvergenceResult",
    "TransitionCountResult",
    "UmbrellaBias",
    "UmbrellaWindowResult",
    "WellTemperedMetadynamicsBias",
    "basin_free_energy_difference",
    "bin_expectation_2d_from_mbar",
    "binding_free_energy_from_1d_pmf",
    "circular_statistical_inefficiency",
    "count_basin_transitions",
    "evaluate_umbrella_bias_matrix",
    "metadynamics_time_sliced_convergence",
    "pmf_1d_from_mbar",
    "pmf_2d_from_mbar",
    "run_umbrella_window",
    "sample_bin_microstates",
    "simulate_metadynamics_nvt",
    "solve_mbar",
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
