"""Inputs of built-in models that a checkpoint must read explicitly.

The checkpoint identity covers public fields. The classes below also keep
scientific inputs in private attributes, or sit inside another force term.
Classes are matched by qualified name, so no model module is imported here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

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
        if (name := f"{cls.__module__}.{cls.__qualname__}") in _INPUTS
    ]
    if not readers:
        return None
    inputs = {key: item for key, item in vars(value).items() if not key.startswith("_")}
    for reader in readers:
        inputs.update(reader(value))
    return inputs
