"""All-electron Gaussian-orbital RI-RHF, RI-MP2, and RI-CCSD(T) quantum chemistry."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlx_atomistic.qc.basis import (
        BasisSet,
        BasisShell,
        available_basis_sets,
        default_aux_basis,
        load_basis,
    )
    from mlx_atomistic.qc.ccsd import (
        RICCSDConfig,
        RICCSDResult,
        compute_riccsd_triples,
        run_riccsd,
    )
    from mlx_atomistic.qc.grad import (
        QCForceTerm,
        RHFGradientResult,
        RIMP2GradientConfig,
        RIMP2GradientResult,
        run_rhf_gradient,
        run_rimp2_gradient,
    )
    from mlx_atomistic.qc.integrals import (
        RIIntegrals,
        build_ri_b_tensor,
        build_ri_integrals,
        compute_eri_2c,
        compute_eri_3c,
        compute_kinetic,
        compute_nuclear_attraction,
        compute_overlap,
    )
    from mlx_atomistic.qc.molecule import MolecularSystem
    from mlx_atomistic.qc.mp2 import RIMP2Config, RIMP2Result, run_rimp2
    from mlx_atomistic.qc.rhf import RHFConfig, RHFResult, run_rhf

_EXPORTS: dict[str, tuple[str, str]] = {
    "BasisSet": ("mlx_atomistic.qc.basis", "BasisSet"),
    "BasisShell": ("mlx_atomistic.qc.basis", "BasisShell"),
    "MolecularSystem": ("mlx_atomistic.qc.molecule", "MolecularSystem"),
    "QCForceTerm": ("mlx_atomistic.qc.grad", "QCForceTerm"),
    "RHFConfig": ("mlx_atomistic.qc.rhf", "RHFConfig"),
    "RHFGradientResult": ("mlx_atomistic.qc.grad", "RHFGradientResult"),
    "RHFResult": ("mlx_atomistic.qc.rhf", "RHFResult"),
    "RICCSDConfig": ("mlx_atomistic.qc.ccsd", "RICCSDConfig"),
    "RICCSDResult": ("mlx_atomistic.qc.ccsd", "RICCSDResult"),
    "RIIntegrals": ("mlx_atomistic.qc.integrals", "RIIntegrals"),
    "RIMP2Config": ("mlx_atomistic.qc.mp2", "RIMP2Config"),
    "RIMP2GradientConfig": ("mlx_atomistic.qc.grad", "RIMP2GradientConfig"),
    "RIMP2GradientResult": ("mlx_atomistic.qc.grad", "RIMP2GradientResult"),
    "RIMP2Result": ("mlx_atomistic.qc.mp2", "RIMP2Result"),
    "available_basis_sets": ("mlx_atomistic.qc.basis", "available_basis_sets"),
    "build_ri_b_tensor": ("mlx_atomistic.qc.integrals", "build_ri_b_tensor"),
    "build_ri_integrals": ("mlx_atomistic.qc.integrals", "build_ri_integrals"),
    "compute_eri_2c": ("mlx_atomistic.qc.integrals", "compute_eri_2c"),
    "compute_eri_3c": ("mlx_atomistic.qc.integrals", "compute_eri_3c"),
    "compute_kinetic": ("mlx_atomistic.qc.integrals", "compute_kinetic"),
    "compute_nuclear_attraction": ("mlx_atomistic.qc.integrals", "compute_nuclear_attraction"),
    "compute_overlap": ("mlx_atomistic.qc.integrals", "compute_overlap"),
    "compute_riccsd_triples": ("mlx_atomistic.qc.ccsd", "compute_riccsd_triples"),
    "default_aux_basis": ("mlx_atomistic.qc.basis", "default_aux_basis"),
    "load_basis": ("mlx_atomistic.qc.basis", "load_basis"),
    "run_rhf": ("mlx_atomistic.qc.rhf", "run_rhf"),
    "run_rhf_gradient": ("mlx_atomistic.qc.grad", "run_rhf_gradient"),
    "run_riccsd": ("mlx_atomistic.qc.ccsd", "run_riccsd"),
    "run_rimp2": ("mlx_atomistic.qc.mp2", "run_rimp2"),
    "run_rimp2_gradient": ("mlx_atomistic.qc.grad", "run_rimp2_gradient"),
}

_SUBMODULES: frozenset[str] = frozenset(
    module_name.rsplit(".", 1)[-1]
    for module_name, _ in _EXPORTS.values()
    if not module_name.rsplit(".", 1)[-1].startswith("_")
    and module_name.rsplit(".", 1)[-1] not in _EXPORTS
)

__all__ = [
    "BasisSet",
    "BasisShell",
    "MolecularSystem",
    "QCForceTerm",
    "RHFConfig",
    "RHFGradientResult",
    "RHFResult",
    "RICCSDConfig",
    "RICCSDResult",
    "RIIntegrals",
    "RIMP2Config",
    "RIMP2GradientConfig",
    "RIMP2GradientResult",
    "RIMP2Result",
    "available_basis_sets",
    "build_ri_b_tensor",
    "build_ri_integrals",
    "compute_eri_2c",
    "compute_eri_3c",
    "compute_kinetic",
    "compute_nuclear_attraction",
    "compute_overlap",
    "compute_riccsd_triples",
    "default_aux_basis",
    "load_basis",
    "run_rhf",
    "run_rhf_gradient",
    "run_riccsd",
    "run_rimp2",
    "run_rimp2_gradient",
]


def __getattr__(name: str) -> Any:
    """Resolve lazily exported quantum chemistry symbols and submodules."""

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
