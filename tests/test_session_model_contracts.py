"""Checkpoint identity and units of built-in model terms.

All models are tiny and random. Most cases only save and restore, so no model runs.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.ase as ase_bridge
import mlx_atomistic.simulation as simulation_module
from mlx_atomistic._session import carry, model_contracts
from mlx_atomistic._session.carry import force_terms_identity
from mlx_atomistic.bomd import PeriodicDFTForceTerm
from mlx_atomistic.dft import (
    GTHProjectorChannel,
    PeriodicCollinearSpinConfig,
    PeriodicSCFConfig,
    PseudopotentialData,
    PseudopotentialFormat,
)
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.pseudopotentials import NonlocalProjectorData, RadialGrid
from mlx_atomistic.dft.spin_gga import _PRODUCTION_SPIN_PBE_CONTRACT_ID
from mlx_atomistic.dft.xc import LDACorrelationPZ81, LDAExchangeCorrelation
from mlx_atomistic.dpa4 import DPA4ForceTerm
from mlx_atomistic.forcefields import HarmonicBondPotential
from mlx_atomistic.mace import MACEConfig, MACEForceTerm, MACEModel
from mlx_atomistic.mlip import MLIPForceTerm
from mlx_atomistic.mlip_train import BehlerParrinelloConfig, BehlerParrinelloMLP
from mlx_atomistic.mlmm import (
    AceFFRespSoluteForceTerm,
    AceFFSoluteForceTerm,
    CovalentMLMMForceTerm,
    LinkAtomSpec,
)
from mlx_atomistic.pet import PETForceTerm
from mlx_atomistic.qc.dispersion import D3ForceTerm
from mlx_atomistic.qc.excited_grad import CISForceTerm
from mlx_atomistic.qc.grad import QCForceTerm
from mlx_atomistic.qc.mol_ks_grad import KSForceTerm
from mlx_atomistic.qc.mol_tda_grad import TDAForceTerm
from mlx_atomistic.qc.qmmm import ElectrostaticQMMMForceTerm
from mlx_atomistic.simulation import Simulation
from mlx_atomistic.tensornet2 import (
    EV_TO_KJ_MOL_CODATA,
    OPENMM_ML_ADAPTER_EV_TO_KJ_MOL,
    AceFFForceTerm,
    TensorNet2Config,
    TensorNet2Weights,
)
from mlx_atomistic.units import MDUnitSystem
from tests.helpers import dpa4_synthetic
from tests.helpers.pet_synthetic import synthetic_weights
from tests.helpers.tensornet2_numpy_oracle import (
    make_synthetic_resp_fixture,
    make_synthetic_tensornet2_fixture,
)

WATER = [8, 1, 1]
POSITIONS = np.array(
    [[0.0, 0.0, 0.1], [0.0, 0.8, -0.5], [0.0, -0.8, -0.5], [2.0, 0.0, 0.0], [3.0, 1.0, 0.0]],
    dtype=np.float32,
)


def pet(numbers=WATER, *, seed=0, energy_scale=1.7, **options):
    weights = synthetic_weights(seed)
    config = replace(weights.config, neighbor_range=(8, 12))
    weights = replace(weights, config=config, energy_scale=energy_scale)
    return PETForceTerm(weights, numbers, **options)


def mace(numbers=WATER, *, seed=0, scale=1.0, dtype=mx.float32, **options):
    config = MACEConfig((1, 8), 3.0, channels=4, layers=1, radial_widths=(4,), scale=scale)
    return MACEForceTerm(MACEModel(config, seed=seed, dtype=dtype), numbers, **options)


def dpa(numbers=WATER, *, scale=1.0, **options):
    weights = dpa4_synthetic.synthetic_weights()
    name = "descriptor.envelope_mass"
    weights = replace(weights, arrays={**weights.arrays, name: scale * weights.arrays[name]})
    return DPA4ForceTerm(weights, numbers, task=weights.config.tasks[0], **options)


def aceff(numbers=WATER, *, seed=13, fixture=make_synthetic_tensornet2_fixture, **options):
    raw, state = fixture(seed=seed)
    config = TensorNet2Config.from_mapping(raw)
    arrays = {name: mx.array(np.asarray(value, np.float32)) for name, value in state.items()}
    weights = TensorNet2Weights.from_state_dict(arrays, config)
    return AceFFForceTerm(weights, config, numbers, remove_ref_energy=True, **options)


def solute(model=None, *, indices=(3, 0, 1), bonds=((3, 0), (3, 1)), **options):
    return AceFFSoluteForceTerm(
        model or aceff(),
        indices,
        bonds,
        **{"atom_count": 5, "real_cutoff": 9.0, "units": MDUnitSystem(), **options},
    )


def resp_solute(charges=(0.4, 0.4, 0.5, -0.8, -0.5), *, units=None):
    return AceFFRespSoluteForceTerm(
        aceff(fixture=make_synthetic_resp_fixture),
        (3, 0, 1),
        ((3, 0), (3, 1)),
        atom_count=5,
        real_cutoff=9.0,
        units=units or MDUnitSystem(),
        charges=charges,
        alpha=0.25,
        arm="control",
    )


def zero_model(positions, numbers):
    return mx.array(0.0), mx.zeros_like(positions)


def capped(model, *, bonds=((0, 1), (1, 2)), cls=CovalentMLMMForceTerm, **options):
    """Join atoms 0, 1 and 2 and one link hydrogen to a cluster of four atoms."""
    link = LinkAtomSpec(q1_local=2, q1_global=2, m1_global=3, scale=0.7)
    return cls(model, (0, 1, 2), (link,), atom_count=5, active_bonds=bonds, **options)


def mlip(*, active=(0, 1), **config):
    settings = {"species": (1, 8), "cutoff": 4.0, "hidden_dims": (4,), "exact_fp32_metal": False}
    model = BehlerParrinelloMLP(BehlerParrinelloConfig(**{**settings, **config}))
    return MLIPForceTerm(model, WATER, 4.0, active_indices=active, periodic=False)


HELIUM = PseudopotentialData(
    element="He",
    format=PseudopotentialFormat.GTH,
    valence_charge=2.0,
    gth_rloc=0.55,
    gth_coefficients=(-1.0,),
    gth_channels=(GTHProjectorChannel(0, 0.55, ((0.5,),)),),
)


def upf(
    *,
    projector_radii=(0.0, 0.5, 1.0),
    projector_weights=(0.1, 0.4, 0.1),
    generated="today",
):
    local_weights = (0.1, 0.4, 0.1)
    grid = RadialGrid((0.0, 0.5, 1.0), (-2.0, -1.5, -1.0), integration_weights=local_weights)
    values = (0.0, 0.3, 0.1)
    projector_grid = RadialGrid(projector_radii, values, integration_weights=projector_weights)
    return PseudopotentialData(
        element="He",
        format=PseudopotentialFormat.UPF,
        valence_charge=2.0,
        local_grid=grid,
        nonlocal_projectors=(NonlocalProjectorData(0, values, projector_grid, 1.0),),
        nonlocal_coupling_matrix=((0.5,),),
        metadata={
            "pseudo_type": "NC",
            "relativistic": "scalar",
            "is_ultrasoft": False,
            "is_paw": False,
            "has_so": False,
            "core_correction": False,
            "generated": generated,
        },
    )


def periodic_dft(pseudopotentials=HELIUM, **options):
    settings = {
        "grid_shape": (8, 8, 8),
        "cutoff_hartree": 4.0,
        "symbols": ("He", "He", "He"),
        "cell": [3.0, 3.0, 3.0],
        **options,
    }
    return PeriodicDFTForceTerm(pseudopotentials=pseudopotentials, **settings)


CLUSTER = [8, 6, 6, 1]
NANOMETER = MDUnitSystem(coordinates="nanometer")
# Each pair differs in one input that the identity did not cover before.
CHANGED: dict[str, tuple[Callable, Callable]] = {
    "PET parameters": (pet, lambda: pet(seed=1)),
    "PET output scale": (pet, lambda: pet(energy_scale=1.8)),
    "PET neighbor target": (pet, lambda: pet(num_neighbors=9)),
    "PET solver": (pet, lambda: pet(solver="upstream")),
    "PET precision": (pet, lambda: pet(dtype=mx.float64)),
    "PET active atoms": (pet, lambda: pet(active_indices=[0, 1])),
    "PET boundary": (pet, lambda: pet(pbc=(True, True, False))),
    "AceFF elements": (aceff, lambda: aceff([1, 8, 1])),
    "solute elements": (solute, lambda: solute(aceff([1, 8, 1]))),
    "solute parameters": (solute, lambda: solute(aceff(seed=14))),
    "solute atoms": (solute, lambda: solute(indices=(3, 0, 2), bonds=((3, 0), (3, 2)))),
    "solute bonds": (solute, lambda: solute(bonds=((3, 0), (0, 1)))),
    "RESP solute charges": (resp_solute, lambda: resp_solute((0.5, 0.3, 0.5, -0.8, -0.5))),
    "RESP environment": (resp_solute, lambda: resp_solute((0.4, 0.4, 0.6, -0.8, -0.6))),
    "MACE parameters": (mace, lambda: mace(seed=1)),
    "MACE settings": (mace, lambda: mace(scale=1.1)),
    "MACE precision": (mace, lambda: mace(dtype=mx.float64)),
    "MACE boundary": (mace, lambda: mace(pbc=(True, True, False))),
    "DPA parameters": (dpa, lambda: dpa(scale=np.float32(1.1))),
    "DPA precision": (dpa, lambda: dpa(dtype=mx.float64)),
    "DPA boundary": (dpa, lambda: dpa(pbc=(True, True, False))),
    "capped PET solver": (
        lambda: capped(pet(CLUSTER)),
        lambda: capped(pet(CLUSTER, solver="upstream")),
    ),
    "capped AceFF elements": (
        lambda: capped(aceff(CLUSTER)),
        lambda: capped(aceff([6, 8, 6, 1])),
    ),
    "capped QC charge": (
        lambda: capped(QCForceTerm(CLUSTER, "sto-3g", charge=1)),
        lambda: capped(QCForceTerm(CLUSTER, "sto-3g", charge=-1)),
    ),
    "capped callable elements": (
        lambda: capped(zero_model, atomic_numbers=CLUSTER),
        lambda: capped(zero_model, atomic_numbers=[6, 8, 6, 1]),
    ),
    "capped bonds": (
        lambda: capped(pet(CLUSTER)),
        lambda: capped(pet(CLUSTER), bonds=((0, 1), (0, 2))),
    ),
    "MLIP active atoms": (mlip, lambda: mlip(active=(0, 2))),
    "MLIP settings": (mlip, lambda: mlip(cutoff_envelope="hard")),
    "DFT GTH content": (
        periodic_dft,
        lambda: periodic_dft(replace(HELIUM, gth_coefficients=(-1.1,))),
    ),
    "DFT UPF projector grid": (
        lambda: periodic_dft(upf()),
        lambda: periodic_dft(upf(projector_radii=(0.0, 0.6, 1.0))),
    ),
    "DFT UPF projector weights": (
        lambda: periodic_dft(upf()),
        lambda: periodic_dft(upf(projector_weights=(0.1, 0.35, 0.1))),
    ),
    "DFT pseudopotential per atom": (
        lambda: periodic_dft({"He": HELIUM, "X": upf()}),
        lambda: periodic_dft([HELIUM, HELIUM, upf()]),
    ),
    "DFT symbols": (periodic_dft, lambda: periodic_dft(symbols=("He", "He", "X"))),
    "DFT grid": (periodic_dft, lambda: periodic_dft(grid_shape=(8, 8, 10))),
    "DFT cutoff": (periodic_dft, lambda: periodic_dft(cutoff_hartree=5.0)),
    "DFT k-points": (periodic_dft, lambda: periodic_dft(kpoint_mesh=(2, 1, 1))),
    "DFT SCF tolerance": (
        periodic_dft,
        lambda: periodic_dft(scf_config=PeriodicSCFConfig(density_tolerance=1e-6)),
    ),
    "DFT functional": (periodic_dft, lambda: periodic_dft(xc_functional=LDAExchangeCorrelation())),
    "DFT functional parameter": (
        lambda: periodic_dft(xc_functional=LDAExchangeCorrelation()),
        lambda: periodic_dft(
            xc_functional=LDAExchangeCorrelation(correlation=LDACorrelationPZ81(a=0.03))
        ),
    ),
    "DFT bands": (periodic_dft, lambda: periodic_dft(n_bands=5)),
    "DFT electrons": (periodic_dft, lambda: periodic_dft(electron_count=4.0)),
    "DFT default cell": (periodic_dft, lambda: periodic_dft(cell=[3.0, 3.0, 3.2])),
    "DFT length unit": (periodic_dft, lambda: periodic_dft(unit_system=NANOMETER)),
    "DFT starting density": (periodic_dft, lambda: periodic_dft(extrapolation_order=0)),
    "QC starting state": (
        lambda: QCForceTerm(["O", "H", "H"], "sto-3g"),
        lambda: QCForceTerm(["O", "H", "H"], "sto-3g", reuse_previous_scf=True),
    ),
    "KS starting state": (
        lambda: KSForceTerm(["O", "H", "H"], "sto-3g"),
        lambda: KSForceTerm(["O", "H", "H"], "sto-3g", reuse_previous_scf=True),
    ),
}


def simulation(term, **options):
    count = 5 if hasattr(term, "_atom_count") and term._atom_count == 5 else 3
    positions = POSITIONS[:count]
    return Simulation(positions, np.zeros_like(positions), force_terms=term, **options)


def previous_identity(term, monkeypatch):
    """Return the identity from public fields alone, as older versions store it."""
    with monkeypatch.context() as patch:
        patch.setattr(carry, "model_inputs", lambda value: None)
        return force_terms_identity([term])


@pytest.mark.parametrize("case", CHANGED)
def test_changed_model_input_cannot_resume(case, monkeypatch):
    build, build_changed = CHANGED[case]
    term, changed = build(), build_changed()
    assert previous_identity(term, monkeypatch) == previous_identity(changed, monkeypatch)

    saved = simulation(term).checkpoint()
    resumed = Simulation.from_checkpoint(saved, force_terms=build())
    assert resumed.step == 0
    with pytest.raises(ValueError, match="force-term parameters"):
        Simulation.from_checkpoint(saved, force_terms=changed)


def test_pet_resumes_after_a_run_and_steps_do_not_hash_the_model(monkeypatch):
    live = simulation(pet())
    with monkeypatch.context() as patch:
        patch.setattr(carry, "model_inputs", lambda value: pytest.fail("hashed during a run"))
        live.run(2)
    assert live._carry.force_terms[0]._graphs.graph is not None
    saved = live.checkpoint()
    # The skin and an explicit list of all atoms describe the same model and system.
    fresh = pet(skin=0.8, active_indices=[0, 1, 2])
    assert Simulation.from_checkpoint(saved, force_terms=fresh).step == 2


def test_mlip_identity_ignores_the_species_cache_of_the_model(monkeypatch):
    fresh, used = mlip(), mlip()
    used.energy_forces(mx.array(POSITIONS[:3]))
    assert previous_identity(used, monkeypatch) != previous_identity(fresh, monkeypatch)
    assert force_terms_identity([used]) == force_terms_identity([fresh])


def test_equal_dft_settings_resume_without_the_solver_history():
    used = periodic_dft(upf())
    used._density_history.append(mx.zeros((8, 8, 8)))
    used._last_scf = used._cached_output = object()
    saved = simulation(used).checkpoint()
    # Another spelling of the same defaults, and a pseudopotential from another file
    # whose projector reuses local_grid (same radii and weights, different unused values).
    alt = upf(generated="yesterday")
    equivalent = replace(
        alt,
        nonlocal_projectors=(replace(alt.nonlocal_projectors[0], radial_grid=alt.local_grid),),
    )
    fresh = periodic_dft(
        {"He": equivalent},
        kpoint_mesh=(1, 1, 1),
        scf_config=PeriodicSCFConfig(),
        xc_functional=ProductionPBEExchangeCorrelation(),
        unit_system=MDUnitSystem(),
    )
    assert Simulation.from_checkpoint(saved, force_terms=fresh).step == 0


class CustomExchange:
    name = "dirac-exchange"

    def evaluate(self, density, grid=None, *, density_floor=1e-12):
        raise AssertionError("no SCF runs in these tests")


@pytest.mark.parametrize(
    "functional", [CustomExchange(), LDAExchangeCorrelation(exchange=CustomExchange())]
)
def test_dft_with_a_custom_functional_cannot_resume(functional):
    term = periodic_dft(xc_functional=functional)
    saved = simulation(term).checkpoint()
    with pytest.raises(ValueError, match="custom xc_functional"):
        Simulation.from_checkpoint(saved, force_terms=term)


@pytest.mark.parametrize("term_type", [CISForceTerm, TDAForceTerm])
def test_excited_state_identity_ignores_the_last_result(term_type, monkeypatch):
    fresh, used = (term_type(["H", "H"], "sto-3g") for _ in range(2))
    used.last_result = used.last_tracking = object()
    assert force_terms_identity([used]) == force_terms_identity([fresh])
    # Checkpoints of a term without a result stay valid.
    assert force_terms_identity([fresh]) == previous_identity(fresh, monkeypatch)
    # The reference state decides which root the next step follows.
    used.reference_amplitudes = np.ones((1, 1))
    assert force_terms_identity([used]) != force_terms_identity([fresh])


def test_qmmm_term_resumes_and_binds_its_whole_partition():
    def build(charge=-0.4, basis="sto-3g", **options):
        qm_term = QCForceTerm(["H", "H"], basis, **options)
        return ElectrostaticQMMMForceTerm(qm_term, [1, 2], [0], [charge], atom_count=3)

    live = simulation(build(), unit_system=MDUnitSystem())
    live.run(1)
    saved = live.checkpoint()
    resumed = Simulation.from_checkpoint(saved, force_terms=build())
    live.run(1)
    resumed.run(1)
    np.testing.assert_array_equal(
        np.asarray(resumed.checkpoint().positions), np.asarray(live.checkpoint().positions)
    )
    for changed in (build(charge=-0.5), build(basis="def2-svp")):
        with pytest.raises(ValueError, match="force-term parameters"):
            Simulation.from_checkpoint(saved, force_terms=changed)

    fresh, used = (
        ElectrostaticQMMMForceTerm(
            CISForceTerm(["H", "H"], "sto-3g"), [1, 2], [0], [0.1], atom_count=3
        )
        for _ in range(2)
    )
    used.qm_term.last_result = object()
    assert force_terms_identity([used]) == force_terms_identity([fresh])


def test_run_that_reuses_scf_states_resumes_from_the_default_start():
    def build():
        return QCForceTerm(["H", "H"], "sto-3g", reuse_previous_scf=True)

    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.76]])
    used = build()
    live = Simulation(positions, np.zeros_like(positions), force_terms=used)
    live.run(2)
    saved = live.checkpoint()
    assert used._previous_scf is not None
    assert force_terms_identity([used]) == force_terms_identity([build()])
    fresh = build()
    resumed = Simulation.from_checkpoint(saved, force_terms=fresh)
    assert fresh._previous_scf is None
    live.run(1)
    resumed.run(1)
    # Positions are float32, and both SCF runs converge far below that.
    np.testing.assert_allclose(
        np.asarray(resumed.checkpoint().positions), np.asarray(live.checkpoint().positions),
        rtol=0, atol=1e-6,
    )


def test_identities_of_other_terms_are_unchanged(monkeypatch):
    class Custom:
        name = "custom"

        def __init__(self):
            self.scale, self.model, self._cache = 2.0, zero_model, [1.0]

    terms = [
        HarmonicBondPotential(bonds=[[0, 1]], k=[2.0], length=[1.0]),
        D3ForceTerm(["O", "H", "H"], c6_model="legacy"),
        D3ForceTerm(["O", "H", "H"]),
        QCForceTerm(["O", "H", "H"], "sto-3g"),
        KSForceTerm(["O", "H", "H"], "sto-3g"),
        Custom(),
    ]
    for term in terms:
        assert force_terms_identity([term]) == previous_identity(term, monkeypatch)


MISMATCHED: dict[str, tuple[Callable, MDUnitSystem, str]] = {
    "PET in nm": (pet, NANOMETER, "positions in angstrom"),
    "MACE in nm": (mace, NANOMETER, "positions in angstrom"),
    "DPA in nm": (dpa, NANOMETER, "positions in angstrom"),
    "AceFF in eV": (aceff, MDUnitSystem(), "energies in eV"),
    "AceFF in kcal/mol": (
        lambda: aceff(energy_scale=23.06055),
        MDUnitSystem(),
        "energy_scale=23.06.*adapter",
    ),
    "AceFF doubled": (lambda: aceff(energy_scale=2.0), MDUnitSystem(), "energy_scale=2,"),
    "AceFF in nm": (
        lambda: aceff(energy_scale=EV_TO_KJ_MOL_CODATA),
        NANOMETER,
        "positions in angstrom",
    ),
    "QC in bohr": (
        lambda: QCForceTerm(["O", "H", "H"], "sto-3g", unit="bohr"),
        MDUnitSystem(),
        "positions in bohr",
    ),
    "KS in hartree": (
        lambda: KSForceTerm(["O", "H", "H"], "sto-3g", energy_unit="hartree"),
        MDUnitSystem(),
        "energies in hartree",
    ),
    "QM/MM in bohr": (
        lambda: ElectrostaticQMMMForceTerm(
            QCForceTerm(["H", "H"], "sto-3g", unit="bohr"), [1, 2], [0], [0.1], atom_count=3
        ),
        MDUnitSystem(),
        "positions in bohr",
    ),
    "QM/MM in eV": (
        lambda: ElectrostaticQMMMForceTerm(
            QCForceTerm(["H", "H"], "sto-3g", energy_unit="eV"), [1, 2], [0], [0.1], atom_count=3
        ),
        MDUnitSystem(),
        "energies in eV",
    ),
    "D3 in nm": (lambda: D3ForceTerm(["O", "H", "H"]), NANOMETER, "positions in angstrom"),
    "DFT in nm": (periodic_dft, NANOMETER, "positions in angstrom"),
    "DFT set to nm": (
        lambda: periodic_dft(unit_system=NANOMETER),
        MDUnitSystem(),
        "positions in nanometer",
    ),
    "solute set to nm": (
        lambda: solute(units=NANOMETER),
        MDUnitSystem(),
        "'aceff_solute' reads positions in nanometer, but unit_system has angstrom",
    ),
    "solute in nm": (
        solute,
        NANOMETER,
        "'aceff_solute' reads positions in angstrom, but unit_system has nanometer",
    ),
    "RESP solute set to nm": (
        lambda: resp_solute(units=NANOMETER),
        MDUnitSystem(),
        "'aceff_resp_solute' reads positions in nanometer, but unit_system has angstrom",
    ),
    "RESP solute in nm": (
        resp_solute,
        NANOMETER,
        "'aceff_resp_solute' reads positions in angstrom, but unit_system has nanometer",
    ),
    "capped PET set to nm": (
        lambda: capped(pet(CLUSTER), units=NANOMETER),
        MDUnitSystem(),
        "'covalent_mlmm' reads positions in nanometer, but unit_system has angstrom",
    ),
    "capped PET in nm": (
        lambda: capped(pet(CLUSTER), units=MDUnitSystem()),
        NANOMETER,
        "'covalent_mlmm' reads positions in angstrom, but unit_system has nanometer",
    ),
    # A factor of 1.0 describes the model inside, not the system around the term.
    "capped PET with its own factor": (
        lambda: capped(pet(CLUSTER), units=NANOMETER, length_scale=1.0),
        MDUnitSystem(),
        "'covalent_mlmm' reads positions in nanometer, but unit_system has angstrom",
    ),
}


@pytest.mark.parametrize("case", MISMATCHED)
def test_model_in_other_units_is_rejected_before_use(case, monkeypatch):
    build, units, message = MISMATCHED[case]
    term = build()
    with pytest.raises(ValueError, match=message):
        simulation(term, unit_system=units)
    with pytest.raises(ValueError, match=message):
        Simulation.steered(
            POSITIONS[:3],
            np.zeros((3, 3), np.float32),
            ligand_indices=[0],
            direction=[1.0, 0.0, 0.0],
            target_start=0.0,
            target_velocity=0.0,
            bias_k=1.0,
            force_terms=term,
            unit_system=units,
        )

    live = simulation(HarmonicBondPotential([[0, 1]], [2.0], [1.0]), unit_system=units)
    before = live._carry.force_terms
    with pytest.raises(ValueError, match=message):
        live.set_force_terms(term)
    assert live._carry.force_terms is before

    # An older version could save this session.
    with monkeypatch.context() as patch:
        patch.setattr(simulation_module, "require_model_units", lambda *_: None)
        saved = simulation(term, unit_system=units).checkpoint()
    with pytest.raises(ValueError, match=message):
        Simulation.from_checkpoint(saved, force_terms=build())


class ScaledPET(PETForceTerm):
    """Read positions in nanometers, as an adapter of the caller could do."""

    def energy_forces(self, positions, cell=None, pairs=None):
        energy, forces = super().energy_forces(10.0 * positions, cell, pairs)
        return energy, 10.0 * forces


class BohrTerm:
    """Convert its units internally, and describe them in its own way."""

    name = "custom"
    unit, energy_unit = "bohr", "hartree"


@pytest.mark.parametrize(
    ("build", "units"),
    [
        (pet, MDUnitSystem()),
        (lambda: aceff(energy_scale=EV_TO_KJ_MOL_CODATA), MDUnitSystem()),
        (lambda: aceff(energy_scale=np.float32(EV_TO_KJ_MOL_CODATA)), MDUnitSystem()),
        (lambda: aceff(energy_scale=OPENMM_ML_ADAPTER_EV_TO_KJ_MOL), MDUnitSystem()),
        (lambda: aceff(energy_scale=96.485), MDUnitSystem()),
        (lambda: solute(units=NANOMETER), NANOMETER),
        (lambda: capped(pet(CLUSTER), units=NANOMETER), NANOMETER),
        (lambda: ScaledPET(synthetic_weights(), WATER), NANOMETER),
        (mlip, NANOMETER),
        (periodic_dft, MDUnitSystem()),
        (lambda: periodic_dft(unit_system=NANOMETER), MDUnitSystem(coordinates="nm")),
        (BohrTerm, MDUnitSystem()),
        (aceff, MDUnitSystem(energy="electronvolt")),
        (pet, MDUnitSystem(coordinates="reduced", energy="reduced")),
        (aceff, None),
        (lambda: QCForceTerm(["O", "H", "H"], "sto-3g", unit="bohr"), None),
    ],
)
def test_converted_custom_and_unlabeled_units_still_work(build, units):
    term = build()
    live = simulation(term, unit_system=units)
    live.set_force_terms(term)
    assert live._carry.force_terms == (term,)


def test_isolated_cluster_rejects_a_periodic_dft_term():
    for units in (None, NANOMETER):
        with pytest.raises(ValueError, match="PeriodicDFTForceTerm has.*periodic cell.*isolated"):
            capped(periodic_dft(unit_system=units), units=units)


@pytest.fixture
def calculator(monkeypatch):
    """Build ASE calculators, also where ASE is not installed."""
    monkeypatch.setattr(ase_bridge, "_require_ase", lambda: None)
    return ase_bridge.MLXCalculator.from_force_terms


QUANTUM_CHEMISTRY: dict[str, Callable] = {
    "HF": lambda **units: QCForceTerm(["H", "H"], "sto-3g", **units),
    "KS": lambda **units: KSForceTerm(["H", "H"], "sto-3g", **units),
    "TDA": lambda **units: TDAForceTerm(["H", "H"], "sto-3g", **units),
    "D3": lambda **units: D3ForceTerm(["H", "H"], **units),
}


@pytest.mark.parametrize("method", QUANTUM_CHEMISTRY)
def test_ase_calculator_reads_the_units_of_quantum_chemistry_terms(method, calculator):
    build = QUANTUM_CHEMISTRY[method]
    default = build()
    for units, message in (
        ({"unit": "bohr"}, "positions in bohr"),
        ({"energy_unit": "hartree"}, "energies in hartree"),
    ):
        term = build(**units)
        # The default units are angstrom and kJ/mol, and every term is checked.
        for terms in (term, [default, term]):
            with pytest.raises(ValueError, match=f"{term.name!r} .*{message}"):
                calculator(terms)
    assert calculator(default)._config["force_terms"] == (default,)


@pytest.mark.parametrize("case", MISMATCHED)
def test_ase_calculator_rejects_the_same_models_as_a_simulation(case, calculator):
    build, units, message = MISMATCHED[case]
    if case in {"PET in nm", "MACE in nm", "DPA in nm"}:
        message = "needs angstrom, not nanometer"  # The check of ``length_unit`` comes first.
    with pytest.raises(ValueError, match=message):
        calculator(build(), unit_system=units)


class ConvertedQC(QCForceTerm):
    """Stand for a subclass that converts the units itself."""


class PlainTerm:
    name = "custom"


class AngstromTerm(PlainTerm):
    length_unit = "angstrom"


@pytest.mark.parametrize(
    ("build", "units"),
    [
        (PlainTerm, NANOMETER),
        (BohrTerm, None),
        (AngstromTerm, None),
        (lambda: ConvertedQC(["H", "H"], "sto-3g", unit="bohr", energy_unit="hartree"), None),
        (lambda: capped(QCForceTerm(CLUSTER, "sto-3g", charge=1, unit="bohr")), None),
        (lambda: capped(pet(CLUSTER), units=NANOMETER), NANOMETER),
        (lambda: aceff(energy_scale=EV_TO_KJ_MOL_CODATA), None),
        (lambda: periodic_dft(unit_system=NANOMETER), MDUnitSystem(coordinates="nm")),
    ],
)
def test_ase_calculator_accepts_converted_and_custom_terms(build, units, calculator):
    term = build()
    assert calculator(term, unit_system=units)._config["force_terms"] == (term,)


class ConvertedCapped(CovalentMLMMForceTerm):
    """Stand for a subclass that converts the outer units itself."""


class CustomAdapter:
    name = "custom"

    def __init__(self, term):
        self.term = term
        self.length_scale = term.length_scale


@pytest.mark.parametrize(
    ("build", "units"),
    [
        (solute, MDUnitSystem()),
        (lambda: solute(units=NANOMETER), MDUnitSystem(coordinates="nm")),
        (resp_solute, MDUnitSystem()),
        (lambda: resp_solute(units=MDUnitSystem(coordinates="nm")), NANOMETER),
        (lambda: capped(pet(CLUSTER), units=MDUnitSystem()), MDUnitSystem()),
        (lambda: capped(pet(CLUSTER), units=MDUnitSystem(coordinates="nm")), NANOMETER),
        # Without ``units`` the term does not know the outer system.
        (lambda: capped(pet(CLUSTER)), MDUnitSystem()),
        (lambda: capped(pet(CLUSTER)), NANOMETER),
        (lambda: capped(pet(CLUSTER), length_scale=10.0), NANOMETER),
        (
            lambda: capped(pet(CLUSTER), units=NANOMETER, length_scale=1.0, energy_scale=2.0),
            NANOMETER,
        ),
        (lambda: capped(pet(CLUSTER), cls=ConvertedCapped, units=NANOMETER), MDUnitSystem()),
        (lambda: CustomAdapter(solute(units=NANOMETER)), MDUnitSystem()),
    ],
)
def test_adapters_with_matching_or_unknown_outer_units_are_accepted(build, units, calculator):
    term = build()
    live = simulation(term, unit_system=units)
    live.set_force_terms(term)
    assert live._carry.force_terms == (term,)
    assert calculator(term, unit_system=units)._config["force_terms"] == (term,)


@pytest.mark.parametrize(
    "build", [solute, resp_solute, lambda: capped(pet(CLUSTER), units=MDUnitSystem())]
)
def test_outer_units_stay_out_of_the_identity_and_of_nested_conversion(build):
    named, earlier = build(), build()
    earlier._outer_units = None  # Earlier versions did not keep them.
    assert named._outer_units == MDUnitSystem()
    assert force_terms_identity([named]) == force_terms_identity([earlier])
    saved = simulation(earlier, unit_system=MDUnitSystem()).checkpoint()
    assert Simulation.from_checkpoint(saved, force_terms=named).step == 0
    # An adapter inside another one keeps the factors of an unknown term.
    assert model_contracts.model_units(named) is None


def test_ase_calculator_checks_the_length_unit_of_custom_terms(calculator):
    with pytest.raises(ValueError, match="a force term needs angstrom, not nanometer"):
        calculator(AngstromTerm(), unit_system=NANOMETER)


def test_every_listed_model_class_exists():
    for name in {*model_contracts._INPUTS, *model_contracts._UNITS}:
        module, _, cls = name.rpartition(".")
        assert isinstance(getattr(importlib.import_module(module), cls), type), name


def test_spin_periodic_dft_session_identity_binds_spin_pbe_version(monkeypatch):
    unpolarized = periodic_dft()
    assert isinstance(
        model_contracts._periodic_dft(unpolarized)["functional"],
        ProductionPBEExchangeCorrelation,
    )

    spin_config = PeriodicSCFConfig(
        spin=PeriodicCollinearSpinConfig(mode="fixed_magnetization", magnetization=0.0)
    )
    spin_term = periodic_dft(scf_config=spin_config)
    assert (
        model_contracts._periodic_dft(spin_term)["functional"]
        == _PRODUCTION_SPIN_PBE_CONTRACT_ID
    )
    assert _PRODUCTION_SPIN_PBE_CONTRACT_ID == "production-spin-pbe-v2"

    saved = simulation(spin_term).checkpoint()
    resumed = Simulation.from_checkpoint(saved, force_terms=periodic_dft(scf_config=spin_config))
    assert resumed.step == 0

    # Simulate an older spin session checkpoint that stored the unpolarized PBE default.
    orig_reader = model_contracts._periodic_dft

    def legacy_spin_reader(term):
        payload = orig_reader(term)
        return {**payload, "functional": ProductionPBEExchangeCorrelation()}

    with monkeypatch.context() as scoped:
        scoped.setitem(
            model_contracts._INPUTS,
            "mlx_atomistic.bomd.PeriodicDFTForceTerm",
            legacy_spin_reader,
        )
        legacy_saved = simulation(spin_term).checkpoint()

    with pytest.raises(ValueError, match="force-term parameters"):
        Simulation.from_checkpoint(legacy_saved, force_terms=periodic_dft(scf_config=spin_config))
