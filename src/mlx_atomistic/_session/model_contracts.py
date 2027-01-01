"""Checkpoint inputs and units of built-in models.

The checkpoint identity covers public fields. Some built-in classes also keep
scientific inputs in private attributes, or sit inside another force term.
Classes are matched by qualified name, so no model module is imported here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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


def _pseudopotential(pseudo: Any) -> dict[str, Any]:
    from mlx_atomistic.dft._periodic_artifact_contracts import _single_pseudopotential_payload

    payload = _single_pseudopotential_payload(pseudo)
    if payload.get("format") == "upf":
        # UPF v2 content_sha256 already hashes each projector's radii and weights.
        return payload
    grids = [projector.radial_grid for projector in pseudo.nonlocal_projectors]
    return {**payload, "projector_grids": grids}


def _periodic_dft(term: Any) -> dict[str, Any]:
    # Building the term has loaded the DFT package already.
    from mlx_atomistic.bomd import _resolve_per_ion_pseudopotentials
    from mlx_atomistic.dft._periodic_artifact_contracts import _config_payload
    from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
    from mlx_atomistic.dft.pseudopotentials import PseudopotentialData
    from mlx_atomistic.dft.spin_gga import _PRODUCTION_SPIN_PBE_CONTRACT_ID

    symbols, pseudos = term._symbols, term._pseudopotentials
    if symbols is not None:
        pseudos = _resolve_per_ion_pseudopotentials(pseudos, n_atoms=len(symbols), symbols=symbols)
    if isinstance(pseudos, PseudopotentialData):
        pseudos = _pseudopotential(pseudos)
    elif isinstance(pseudos, Mapping):
        pseudos = {key: _pseudopotential(pseudo) for key, pseudo in pseudos.items()}
    else:
        pseudos = [_pseudopotential(pseudo) for pseudo in pseudos]
    mesh, functional = term._kpoint_mesh, term._xc_functional
    if functional is None:
        functional_payload: Any = (
            _PRODUCTION_SPIN_PBE_CONTRACT_ID
            if term._scf_config.spin is not None
            else ProductionPBEExchangeCorrelation()
        )
    else:
        functional_payload = functional
    return {
        "pseudopotentials": pseudos,
        "symbols": symbols,
        "grid_shape": term._grid_shape,
        "cutoff_hartree": term._cutoff_hartree,
        "kpoints": [(k.vector, k.weight, k.coordinate_system) for k in mesh.points],
        "kpoint_symmetry": mesh.to_dict().get("point_group_symmetry"),
        "scf": _config_payload(term._scf_config),
        "functional": functional_payload,
        "bands": None if term._n_bands is None else int(term._n_bands),
        "electrons": None if term._electron_count is None else float(term._electron_count),
        "default_cell": None if term._default_cell is None else term._default_cell.matrix,
        "length_unit_in_angstrom": term._unit_system.coordinate_scale_to_angstrom,
        "extrapolation_order": term._extrapolation_order,
        "reuse_coefficients": term._reuse_coefficients,
        "max_extrapolation_displacement_angstrom": term._max_displacement_angstrom,
    }


def _public_fields(_: Any) -> dict[str, Any]:
    return {}


def _molecular_scf(term: Any) -> dict[str, Any]:
    # A run that starts each SCF from the previous state follows that state, and its numbers
    # differ from those of default starts within the SCF limits. So the option is an input of the
    # run, as for periodic DFT. The state itself is not. Without the option no entry is added,
    # which keeps the identity of checkpoints from before it existed.
    return {"reuse_previous_scf": True} if term.reuse_previous_scf else {}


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
    "mlx_atomistic.mace.MACEForceTerm": lambda term: {
        "periodic_axes": term._graphs._options["pbc"],
    },
    # The settings and parameters are public fields.
    "mlx_atomistic.mace.MACEModel": _public_fields,
    "mlx_atomistic.dpa4.DPA4ForceTerm": lambda term: {
        "periodic_axes": term._graphs._options["pbc"],
        "element_energies": term._element_energies,
    },
    "mlx_atomistic.dpa4.DPA4Model": lambda model: {"parameters": model._arrays},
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
    "mlx_atomistic.bomd.PeriodicDFTForceTerm": _periodic_dft,
    "mlx_atomistic.qc.grad.QCForceTerm": _molecular_scf,
    "mlx_atomistic.qc.mol_ks_grad.KSForceTerm": _molecular_scf,
    "mlx_atomistic.qc.mol_tda_grad.TDAForceTerm": _without_last_result,
    "mlx_atomistic.qc.excited_grad.CISForceTerm": _without_last_result,
    # The QM term is a public field and gets its own entry above.
    "mlx_atomistic.qc.qmmm.ElectrostaticQMMMForceTerm": _public_fields,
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


def _is_builtin_functional(functional: object) -> bool:
    # A combined functional holds others, and each of them must be built in.
    return type(functional).__module__ in {
        "mlx_atomistic.dft.gga",
        "mlx_atomistic.dft.xc",
    } and all(
        isinstance(item, (str, int, float)) or _is_builtin_functional(item)
        for item in vars(functional).values()
    )


def _is_periodic_dft(term: object) -> bool:
    return any(
        _class_name(cls) == "mlx_atomistic.bomd.PeriodicDFTForceTerm"
        for cls in type(term).__mro__
    )


def is_periodic_model(term: object) -> bool:
    """Return whether a built-in model is set up for periodic images.

    Args:
        term: Any force term.

    Returns:
        ``True`` for periodic DFT and for PET, MACE or DPA with an explicit periodic axis.
        Other terms give ``False``, also if they become periodic when they get a cell.
    """

    pbc = getattr(getattr(term, "_graphs", None), "_options", {}).get("pbc")
    return _is_periodic_dft(term) or (pbc is not None and bool(np.any(pbc)))


def require_verifiable_models(terms: Sequence[object]) -> None:
    """Reject a DFT term whose functional a checkpoint cannot identify.

    Args:
        terms: Force terms for a resumed simulation.

    Raises:
        ValueError: If a periodic DFT term has a custom exchange-correlation functional.
    """

    for term in terms:
        if not _is_periodic_dft(term):
            continue
        functional = term._xc_functional
        if functional is not None and not _is_builtin_functional(functional):
            raise ValueError(
                f"force term {term.name!r} has a custom xc_functional, "
                "which a checkpoint cannot verify. Start a new run"
            )


def _own_units(term: Any) -> tuple[str, str]:
    return term.unit, term.energy_unit


def _physical_units(units: MDUnitSystem) -> tuple[str, str]:
    angstrom = units.coordinate_scale_to_angstrom == 1.0
    return "angstrom" if angstrom else "nanometer", "kJ/mol"


def _outer_units(term: Any) -> tuple[str, str] | None:
    # The scale factors of an adapter describe the model inside, so they do not count here.
    return None if term._outer_units is None else _physical_units(term._outer_units)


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


# The units of the positions a term reads and of the energies it returns, if it knows them.
_UNITS: dict[str, Callable[[Any], tuple[str, str] | None]] = {
    "mlx_atomistic.pet.PETForceTerm": lambda term: ("angstrom", "kJ/mol"),
    "mlx_atomistic.mace.MACEForceTerm": lambda term: ("angstrom", "kJ/mol"),
    "mlx_atomistic.dpa4.DPA4ForceTerm": lambda term: ("angstrom", "kJ/mol"),
    "mlx_atomistic.tensornet2.AceFFForceTerm": _aceff_units,
    "mlx_atomistic.mlmm.AceFFSoluteForceTerm": _outer_units,
    "mlx_atomistic.mlmm.AceFFRespSoluteForceTerm": _outer_units,
    "mlx_atomistic.mlmm.CovalentMLMMForceTerm": _outer_units,
    "mlx_atomistic.bomd.PeriodicDFTForceTerm": lambda term: _physical_units(term._unit_system),
    "mlx_atomistic.qc.grad.QCForceTerm": _own_units,
    "mlx_atomistic.qc.mol_ks_grad.KSForceTerm": _own_units,
    "mlx_atomistic.qc.mol_tda_grad.TDAForceTerm": _own_units,
    "mlx_atomistic.qc.excited_grad.CISForceTerm": _own_units,
    "mlx_atomistic.qc.dispersion.D3ForceTerm": _own_units,
    "mlx_atomistic.qc.qmmm.ElectrostaticQMMMForceTerm": _own_units,
}


def model_units(term: object) -> tuple[str, str] | None:
    """Return the units of a built-in model.

    Args:
        term: Any force term. A subclass counts as its built-in base class.

    Returns:
        Unit of the positions the term reads and unit of the energies it returns, or
        ``None`` for every other class. An ML/MM adapter is not a model and gives ``None``.
    """

    for cls in type(term).__mro__:
        declared = _UNITS.get(_class_name(cls))
        if declared is not None and declared is not _outer_units:
            return declared(term)
    return None


def require_model_units(terms: Sequence[object], unit_system: MDUnitSystem | None) -> None:
    """Reject a built-in model that is set up for other units than the simulation.

    Only models passed directly are checked. The built-in ML/MM adapters
    `AceFFSoluteForceTerm`, `AceFFRespSoluteForceTerm` and `CovalentMLMMForceTerm` are
    checked by the outer units they were built with, and pass if none were named.
    Subclasses, other adapters and terms of the caller can convert units, so they pass.
    So does a unit system without physical labels.

    Args:
        terms: Force terms of the simulation.
        unit_system: Units of the simulation, or ``None`` if it has none.

    Raises:
        ValueError: If a model or ML/MM adapter reads or returns another physical unit.
    """

    if unit_system is None:
        return
    lengths, energies = SUPPORTED_REAL_UNITS["coordinates"], SUPPORTED_REAL_UNITS["energy"]
    coordinates = "nanometer" if unit_system.coordinates == "nm" else unit_system.coordinates
    remedy = "Set the term to these units or pass an adapter that converts them"
    for term in terms:
        declared = _UNITS.get(_class_name(type(term)))
        units = None if declared is None else declared(term)
        if units is None:
            continue
        length, energy = units
        if coordinates in lengths and coordinates != length:
            raise ValueError(
                f"force term {term.name!r} reads positions in {length}, "
                f"but unit_system has {unit_system.coordinates}. {remedy}"
            )
        if unit_system.energy in energies and energy not in energies:
            raise ValueError(
                f"force term {term.name!r} returns energies in {energy}, "
                f"but unit_system has {unit_system.energy}. {remedy}"
            )
