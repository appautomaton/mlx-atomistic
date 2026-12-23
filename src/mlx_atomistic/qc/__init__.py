"""All-electron Gaussian-orbital RI-RHF and RI-MP2 quantum chemistry."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlx_atomistic.qc.integrals import RIIntegrals, build_ri_b_tensor
    from mlx_atomistic.qc.molecule import MolecularSystem
    from mlx_atomistic.qc.mp2 import RIMP2Config, RIMP2Result, run_rimp2
    from mlx_atomistic.qc.rhf import RHFConfig, RHFResult, run_rhf

_EXPORTS: dict[str, tuple[str, str]] = {
    "MolecularSystem": ("mlx_atomistic.qc.molecule", "MolecularSystem"),
    "RHFConfig": ("mlx_atomistic.qc.rhf", "RHFConfig"),
    "RHFResult": ("mlx_atomistic.qc.rhf", "RHFResult"),
    "RIIntegrals": ("mlx_atomistic.qc.integrals", "RIIntegrals"),
    "RIMP2Config": ("mlx_atomistic.qc.mp2", "RIMP2Config"),
    "RIMP2Result": ("mlx_atomistic.qc.mp2", "RIMP2Result"),
    "build_ri_b_tensor": ("mlx_atomistic.qc.integrals", "build_ri_b_tensor"),
    "run_rhf": ("mlx_atomistic.qc.rhf", "run_rhf"),
    "run_rimp2": ("mlx_atomistic.qc.mp2", "run_rimp2"),
}

_SUBMODULES: frozenset[str] = frozenset(
    module_name.rsplit(".", 1)[-1]
    for module_name, _ in _EXPORTS.values()
    if not module_name.rsplit(".", 1)[-1].startswith("_")
    and module_name.rsplit(".", 1)[-1] not in _EXPORTS
)

__all__ = [
    "MolecularSystem",
    "RHFConfig",
    "RHFResult",
    "RIIntegrals",
    "RIMP2Config",
    "RIMP2Result",
    "build_ri_b_tensor",
    "run_rhf",
    "run_rimp2",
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
