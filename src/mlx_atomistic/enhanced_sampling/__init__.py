"""Enhanced sampling collective variables, umbrella restraints, MBAR, and metadynamics."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlx_atomistic.enhanced_sampling.bundles import (
        ENHANCED_SAMPLING_BUNDLE_SCHEMA,
        verify_enhanced_sampling_bundle,
        write_enhanced_sampling_bundle,
    )
    from mlx_atomistic.enhanced_sampling.cv import (
        CollectiveVariable,
        DihedralCV,
        wrap_periodic_angle,
    )
    from mlx_atomistic.enhanced_sampling.mbar import (
        MBARResult,
        PMF2DResult,
        circular_statistical_inefficiency,
        pmf_2d_from_mbar,
        solve_mbar,
    )
    from mlx_atomistic.enhanced_sampling.metadynamics import (
        MetadynamicsResult,
        WellTemperedMetadynamicsBias,
        simulate_metadynamics_nvt,
    )
    from mlx_atomistic.enhanced_sampling.umbrella import (
        PeriodicTorsionBiasPotential,
        UmbrellaWindowResult,
        evaluate_umbrella_bias_matrix,
        run_umbrella_window,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "CollectiveVariable": ("mlx_atomistic.enhanced_sampling.cv", "CollectiveVariable"),
    "DihedralCV": ("mlx_atomistic.enhanced_sampling.cv", "DihedralCV"),
    "ENHANCED_SAMPLING_BUNDLE_SCHEMA": (
        "mlx_atomistic.enhanced_sampling.bundles",
        "ENHANCED_SAMPLING_BUNDLE_SCHEMA",
    ),
    "MBARResult": ("mlx_atomistic.enhanced_sampling.mbar", "MBARResult"),
    "MetadynamicsResult": (
        "mlx_atomistic.enhanced_sampling.metadynamics",
        "MetadynamicsResult",
    ),
    "PMF2DResult": ("mlx_atomistic.enhanced_sampling.mbar", "PMF2DResult"),
    "PeriodicTorsionBiasPotential": (
        "mlx_atomistic.enhanced_sampling.umbrella",
        "PeriodicTorsionBiasPotential",
    ),
    "UmbrellaWindowResult": (
        "mlx_atomistic.enhanced_sampling.umbrella",
        "UmbrellaWindowResult",
    ),
    "WellTemperedMetadynamicsBias": (
        "mlx_atomistic.enhanced_sampling.metadynamics",
        "WellTemperedMetadynamicsBias",
    ),
    "circular_statistical_inefficiency": (
        "mlx_atomistic.enhanced_sampling.mbar",
        "circular_statistical_inefficiency",
    ),
    "evaluate_umbrella_bias_matrix": (
        "mlx_atomistic.enhanced_sampling.umbrella",
        "evaluate_umbrella_bias_matrix",
    ),
    "pmf_2d_from_mbar": ("mlx_atomistic.enhanced_sampling.mbar", "pmf_2d_from_mbar"),
    "run_umbrella_window": (
        "mlx_atomistic.enhanced_sampling.umbrella",
        "run_umbrella_window",
    ),
    "simulate_metadynamics_nvt": (
        "mlx_atomistic.enhanced_sampling.metadynamics",
        "simulate_metadynamics_nvt",
    ),
    "solve_mbar": ("mlx_atomistic.enhanced_sampling.mbar", "solve_mbar"),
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
    "CollectiveVariable",
    "DihedralCV",
    "ENHANCED_SAMPLING_BUNDLE_SCHEMA",
    "MBARResult",
    "MetadynamicsResult",
    "PMF2DResult",
    "PeriodicTorsionBiasPotential",
    "UmbrellaWindowResult",
    "WellTemperedMetadynamicsBias",
    "circular_statistical_inefficiency",
    "evaluate_umbrella_bias_matrix",
    "pmf_2d_from_mbar",
    "run_umbrella_window",
    "simulate_metadynamics_nvt",
    "solve_mbar",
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
