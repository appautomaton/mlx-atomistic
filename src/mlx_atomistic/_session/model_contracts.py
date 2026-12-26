"""Checkpoint inputs and units of built-in models.

The checkpoint identity covers public fields. Some built-in classes also keep
scientific inputs in private attributes, or sit inside another force term.
Classes are matched by qualified name, so no model module is imported here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isclose
from typing import Any

import numpy as np

from mlx_atomistic.units import SUPPORTED_REAL_UNITS, MDUnitSystem

_Reader = Callable[[Any], dict[str, Any]]


def _pet_region(term: Any) -> dict[str, Any]:
    # The skin only sets how often the graph is rebuilt, and the energy of the term
    # does not contain the composition energies. Both are left out.
    options = term._graphs._options
    active = options["active_indices"]
    if active is None:
        active = np.arange(len(term.atomic_numbers))
    return {
        "active_indices": np.asarray(active, dtype=np.int64),
        "periodic_axes": options["pbc"],
    }


def _behler_parrinello(model: Any) -> dict[str, Any]:
    # An MLX module keeps its arrays as dictionary items. The private ones are
    # caches or follow from the config.
    parameters = {key: item for key, item in model.items() if not key.startswith("_")}
    return {"config": model._config, "parameters": parameters}


def _public_fields(_: Any) -> dict[str, Any]:
    return {}


def _without_last_result(_: Any) -> dict[str, Any]:
    # A new term has no result yet, and its identity must equal that of a used one.
    # The reference state for root tracking is public and stays in the identity.
    return {"last_result": None, "last_tracking": None}


# The input names are part of the checkpoint format, the attribute names are not.
# Leave out caches and arrays that follow from the other inputs.
_INPUTS: dict[str, _Reader] = {
    "mlx_atomistic.pet.PETForceTerm": _pet_region,
    "mlx_atomistic.pet.PETModel": lambda model: {
        "energy_scale": model._energy_scale,
        "parameters": model._arrays,
    },
    "mlx_atomistic.tensornet2.AceFFForceTerm": lambda term: {"atomic_numbers": term._z_mx},
    "mlx_atomistic.mlip.MLIPForceTerm": lambda term: {
        "atom_count": term._n_atoms,
        "active_indices": term._active,
        "active_numbers": term._numbers,
    },
    "mlx_atomistic.mlip_train.BehlerParrinelloMLP": _behler_parrinello,
    "mlx_atomistic.mlmm.AceFFSoluteForceTerm": lambda term: {
        "atom_count": term._atom_count,
        "solute_indices": term._solute,
        "solute_bonds": term._bonds,
    },
    "mlx_atomistic.mlmm.AceFFRespSoluteForceTerm": lambda term: {
        "solute_charges": term._classical_charges,
        "environment_sources": term._sources,
    },
    "mlx_atomistic.mlmm.CovalentMLMMForceTerm": lambda term: {
        "atom_count": term._atom_count,
        "cluster_numbers": term._qm_atomic_numbers,
        "unwrap_parents": term._parents,
        "unwrap_children": term._children,
    },
    "mlx_atomistic.qc.grad.QCForceTerm": _public_fields,
    "mlx_atomistic.qc.mol_ks_grad.KSForceTerm": _public_fields,
    "mlx_atomistic.qc.mol_tda_grad.TDAForceTerm": _without_last_result,
    "mlx_atomistic.qc.excited_grad.CISForceTerm": _without_last_result,
}


def _class_name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def model_inputs(value: object) -> dict[str, Any] | None:
    """Return the scientific inputs of a known built-in model.

    Args:
        value: Any force term, or an object that one holds.

    Returns:
        Public fields and listed private inputs by name, or ``None`` for every other
        class. A subclass also gets the inputs of its known base classes. Arrays are
        the live ones, not copies.
    """

    readers = [
        _INPUTS[name]
        for cls in reversed(type(value).__mro__)
        if (name := _class_name(cls)) in _INPUTS
    ]
    if not readers:
        return None
    inputs = {key: item for key, item in vars(value).items() if not key.startswith("_")}
    for reader in readers:
        inputs.update(reader(value))
    return inputs


def _own_units(term: Any) -> tuple[str, str]:
    return term.unit, term.energy_unit


def _aceff_units(term: Any) -> tuple[str, str]:
    # The term exists, so its module is already loaded.
    from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA, OPENMM_ML_ADAPTER_EV_TO_KJ_MOL

    # The tolerance covers FP32 storage and factors given with five digits.
    scale = term.energy_scale
    if any(
        isclose(scale, factor, rel_tol=1e-5)
        for factor in (EV_TO_KJ_MOL_CODATA, OPENMM_ML_ADAPTER_EV_TO_KJ_MOL)
    ):
        return "angstrom", "kJ/mol"
    return "angstrom", f"eV with energy_scale={scale:g}"


# The units of the positions a term reads and of the energies it returns.
_UNITS: dict[str, Callable[[Any], tuple[str, str]]] = {
    "mlx_atomistic.pet.PETForceTerm": lambda term: ("angstrom", "kJ/mol"),
    "mlx_atomistic.tensornet2.AceFFForceTerm": _aceff_units,
    "mlx_atomistic.qc.grad.QCForceTerm": _own_units,
    "mlx_atomistic.qc.mol_ks_grad.KSForceTerm": _own_units,
    "mlx_atomistic.qc.mol_tda_grad.TDAForceTerm": _own_units,
    "mlx_atomistic.qc.excited_grad.CISForceTerm": _own_units,
    "mlx_atomistic.qc.dispersion.D3ForceTerm": _own_units,
}


def require_model_units(terms: Sequence[object], unit_system: MDUnitSystem | None) -> None:
    """Reject a built-in model that is set up for other units than the simulation.

    Only models passed directly are checked. Adapters, subclasses and terms of the caller
    can convert units, so they pass. So does a unit system without physical labels.

    Args:
        terms: Force terms of the simulation.
        unit_system: Units of the simulation, or ``None`` if it has none.

    Raises:
        ValueError: If a model reads or returns another physical unit.
    """

    if unit_system is None:
        return
    lengths, energies = SUPPORTED_REAL_UNITS["coordinates"], SUPPORTED_REAL_UNITS["energy"]
    remedy = "Set the term to these units or pass an adapter that converts them"
    for term in terms:
        declared = _UNITS.get(_class_name(type(term)))
        if declared is None:
            continue
        length, energy = declared(term)
        if unit_system.coordinates in lengths and unit_system.coordinates != length:
            raise ValueError(
                f"force term {term.name!r} reads positions in {length}, "
                f"but unit_system has {unit_system.coordinates}. {remedy}"
            )
        if unit_system.energy in energies and energy not in energies:
            raise ValueError(
                f"force term {term.name!r} returns energies in {energy}, "
                f"but unit_system has {unit_system.energy}. {remedy}"
            )
