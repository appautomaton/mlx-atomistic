"""Tests for PME plan auto-binding, un-gated Interaction32, and streaming run_mlx outputs."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.io import ScalarLogReporter, load_npz_trajectory, read_dcd_frames
from mlx_atomistic.md import (
    LangevinThermostat,
    MonteCarloBarostat,
    SimulationConfig,
    SimulationState,
    _attempt_barostat_move,
    _auto_bind_pme_force_terms,
    _validate_dynamic_cell_cutoffs,
    simulate_npt,
    simulate_nve,
    simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.pme import PMEConfig, PMEPlanMismatchError
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.runner import (
    DEFAULT_LONG_CUTOFF_NEIGHBOR_SKIN,
    GPCRMD_NEIGHBOR_SKIN,
    _production_accelerated_pme_eligible,
    _production_neighbor_manager,
    run_mlx,
)
from mlx_atomistic.prep.schema import (
    ARTIFACT_VERSION,
    PreparedSystem,
    PreparedSystemMetadata,
    empty_indices,
)
from mlx_atomistic.topology import Topology


def _tiny_pme_setup(box_length: float = 14.0):
    cell = Cell.cubic(box_length)
    positions = mx.array(
        [
            [2.0, 2.0, 2.0],
            [5.0, 2.0, 2.0],
            [2.0, 5.0, 2.0],
            [5.0, 5.0, 2.0],
        ],
        dtype=mx.float32,
    )
    velocities = mx.array(
        [
            [0.01, -0.01, 0.0],
            [-0.01, 0.01, 0.0],
            [0.0, 0.01, -0.01],
            [0.0, -0.01, 0.01],
        ],
        dtype=mx.float32,
    )
    masses = mx.array([12.0, 12.0, 12.0, 12.0], dtype=mx.float32)
    topology = Topology.from_sequences(n_atoms=4, eager_nonbonded_pair_limit=0)
    pme_config = PMEConfig(
        mesh_shape=(16, 16, 16),
        alpha=0.35,
        real_cutoff=6.0,
        assignment_order=4,
    )
    term = NonbondedPotential(
        sigma=mx.array([3.2, 3.2, 3.2, 3.2], dtype=mx.float32),
        epsilon=mx.array([0.4, 0.4, 0.4, 0.4], dtype=mx.float32),
        charges=mx.array([0.5, -0.5, 0.5, -0.5], dtype=mx.float32),
        topology=topology,
        cutoff=6.0,
        electrostatics="pme",
        pme_config=pme_config,
        coulomb_constant=1389.3545764438198,
    )
    return cell, positions, velocities, masses, term


def _tiny_periodic_prepared_system(*, npt: bool = False) -> PreparedSystem:
    positions = np.asarray(
        [
            [2.0, 2.0, 2.0],
            [2.96, 2.0, 2.0],
            [1.76, 2.93, 2.0],
            [8.0, 8.0, 8.0],
            [8.96, 8.0, 8.0],
            [7.76, 8.93, 8.0],
        ],
        dtype=np.float32,
    )
    cell_lengths = np.asarray([14.0, 14.0, 14.0], dtype=np.float32)
    protocol_metadata = (
        {
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": "monte_carlo",
            "npt_barostat": True,
            "membrane_barostat": False,
        }
        if npt
        else {
            "ensemble": "NVT",
            "proof_mode": "short_nvt",
            "barostat": "none",
            "npt_barostat": False,
            "membrane_barostat": False,
        }
    )
    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        created_at="test",
        source={"kind": "unit_test"},
        selections={"atom_count": 6},
        units={
            "coordinates": "angstrom",
            "length": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="unit_test_pme",
        compatibility_report={
            "engine": "mlx_atomistic",
            "production_force_field": True,
            "hydrogens_present": True,
            "hydrogen_count": 4,
            "constraints_present": True,
            "nonbonded_exceptions_present": True,
            "nonbonded_exclusions_present": True,
            "periodic_box_present": True,
            "water_present": True,
            "parameter_counts_match_topology": True,
            "supported_terms": [
                "harmonic_bond",
                "harmonic_angle",
                "nonbonded_lj_coulomb",
                "nonbonded_exception",
                "distance_constraint",
                "pme",
                "water",
            ],
            "required_terms": [
                "harmonic_bond",
                "harmonic_angle",
                "nonbonded_lj_coulomb",
                "nonbonded_exception",
                "distance_constraint",
                "pme",
                "water",
            ],
            "unsupported_terms": [],
            "rejected_terms": [],
            "blockers": [],
        },
        pme_config={
            "mesh_shape": [16, 16, 16],
            "alpha": 0.35,
            "real_cutoff": 6.0,
            "assignment_order": 5,
            "charge_tolerance": 1.0e-4,
            "deconvolve_assignment": True,
            "background_policy": "reject_non_neutral",
        },
        protocol_metadata=protocol_metadata,
    )
    bonds = np.asarray([[0, 1], [0, 2], [3, 4], [3, 5]], dtype=np.int32)
    angles = np.asarray([[1, 0, 2], [4, 3, 5]], dtype=np.int32)
    exceptions = np.asarray([[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5]], dtype=np.int32)
    constraints = np.asarray([[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5]], dtype=np.int32)
    constraint_dist = np.asarray(
        [0.9572, 0.9572, 1.5139, 0.9572, 0.9572, 1.5139],
        dtype=np.float32,
    )
    return PreparedSystem(
        metadata=metadata,
        symbols=np.asarray(["O", "H", "H", "O", "H", "H"], dtype=str),
        atom_names=np.asarray(["O", "H1", "H2", "O", "H1", "H2"], dtype=str),
        atom_types=np.asarray(["OW", "HW", "HW", "OW", "HW", "HW"], dtype=str),
        residue_names=np.asarray(["HOH", "HOH", "HOH", "HOH", "HOH", "HOH"], dtype=str),
        residue_ids=np.asarray([1, 1, 1, 2, 2, 2], dtype=np.int32),
        chain_ids=np.asarray(["A", "A", "A", "A", "A", "A"], dtype=str),
        positions=positions,
        velocities=np.zeros_like(positions),
        masses=np.asarray([15.9994, 1.008, 1.008, 15.9994, 1.008, 1.008], dtype=np.float32),
        charges=np.asarray([-0.834, 0.417, 0.417, -0.834, 0.417, 0.417], dtype=np.float32),
        sigma=np.asarray([3.1506, 1.0, 1.0, 3.1506, 1.0, 1.0], dtype=np.float32),
        epsilon=np.asarray([0.6364, 0.0, 0.0, 0.6364, 0.0, 0.0], dtype=np.float32),
        bonds=bonds,
        bond_k=np.full((4,), 4627.5, dtype=np.float32),
        bond_length=np.full((4,), 0.9572, dtype=np.float32),
        angles=angles,
        angle_k=np.full((2,), 836.8, dtype=np.float32),
        angle_theta=np.full((2,), np.deg2rad(104.52), dtype=np.float32),
        dihedrals=empty_indices(4),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.float32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        nonbonded_pairs=empty_indices(2),
        constraints=constraints,
        constraint_distance=constraint_dist,
        nonbonded_exception_pairs=exceptions,
        nonbonded_exception_charge_product=np.zeros((6,), dtype=np.float32),
        nonbonded_exception_sigma=np.ones((6,), dtype=np.float32),
        nonbonded_exception_epsilon=np.zeros((6,), dtype=np.float32),
        ligand_mask=np.zeros((6,), dtype=bool),
        receptor_mask=np.zeros((6,), dtype=bool),
        restraint_mask=np.zeros((6,), dtype=bool),
        water_mask=np.ones((6,), dtype=bool),
        reference_positions=positions.copy(),
        cell_lengths=cell_lengths,
        cell_matrix=np.diag(cell_lengths).astype(np.float32),
        pme_mesh_shape=np.asarray([16, 16, 16], dtype=np.int32),
        pme_alpha=np.asarray([0.35], dtype=np.float32),
        pme_real_cutoff=np.asarray([6.0], dtype=np.float32),
        pme_assignment_order=np.asarray([5], dtype=np.int32),
        pme_charge_tolerance=np.asarray([1.0e-4], dtype=np.float32),
        pme_deconvolve_assignment=np.asarray([True], dtype=bool),
        pme_background_policy=np.asarray(["reject_non_neutral"], dtype=str),
        molecule_ids=np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int32),
    )


def _mock_gpu_pme_term(
    *,
    atom_count: int,
    cutoff: float = 9.0,
    real_cutoff: float | None = None,
    assignment_order: int = 5,
    atom_pair_nbfix: bool = False,
    type_nbfix: bool = False,
):
    resolved_real_cutoff = cutoff if real_cutoff is None else real_cutoff
    return SimpleNamespace(
        topology=Topology.from_sequences(n_atoms=atom_count, eager_nonbonded_pair_limit=0),
        cutoff=cutoff,
        electrostatics="pme",
        pme_config=PMEConfig(
            mesh_shape=(64, 64, 64),
            alpha=0.35,
            real_cutoff=resolved_real_cutoff,
            assignment_order=assignment_order,
        ),
        has_nbfix=atom_pair_nbfix or type_nbfix,
        nbfix_pairs=(
            np.asarray([[0, 1]], dtype=np.int32)
            if atom_pair_nbfix
            else np.empty((0, 2), dtype=np.int32)
        ),
        nbfix_type_pairs=(
            np.asarray([["OT", "SOD"]], dtype=str)
            if type_nbfix
            else np.empty((0, 2), dtype=str)
        ),
        pme_plan=object(),
        _aligned_lj_exclusion_pairs=np.empty((0, 2), dtype=np.int32),
        _aligned_lj_one_four_pairs=np.empty((0, 2), dtype=np.int32),
        _prepare_interaction32_force_binding=lambda *args: None,
    )


def test_auto_bind_pme_plan_binds_none_reuses_matching_and_rebinds_changed_cell():
    cell_a, _, _, _, unbound_term = _tiny_pme_setup(14.0)
    cell_b = Cell.cubic(15.0)
    assert unbound_term.pme_plan is None

    (bound_a,) = _auto_bind_pme_force_terms((unbound_term,), cell_a)
    assert bound_a.pme_plan is not None
    assert bound_a.pme_plan.cell is cell_a

    # Matching cell reuses the exact term and execution plan without rebuilding.
    (reused_a,) = _auto_bind_pme_force_terms((bound_a,), cell_a)
    assert reused_a is bound_a
    assert reused_a.pme_plan is bound_a.pme_plan

    # Changed orthorhombic cell cleanly rebinds a fresh plan for the new cell.
    (rebound_b,) = _auto_bind_pme_force_terms((bound_a,), cell_b)
    assert rebound_b.pme_plan is not None
    assert rebound_b.pme_plan is not bound_a.pme_plan
    assert rebound_b.pme_plan.cell is cell_b
    assert rebound_b.pme_plan.fingerprint != bound_a.pme_plan.fingerprint

    # Mismatched PME physics parameters still fail closed.
    wrong_alpha_term = SimpleNamespace(
        electrostatics="pme",
        pme_config=replace(bound_a.pme_config, alpha=0.28),
        pme_plan=bound_a.pme_plan,
        coulomb_constant=bound_a.coulomb_constant,
        bind_pme_plan=bound_a.bind_pme_plan,
    )
    with pytest.raises(PMEPlanMismatchError):
        _auto_bind_pme_force_terms((wrong_alpha_term,), cell_a)


def test_simulate_nve_nvt_npt_auto_bind_unbound_pme_plan():
    cell, positions, velocities, masses, unbound_term = _tiny_pme_setup(14.0)
    bound_term = unbound_term.bind_pme_plan(cell)
    assert unbound_term.pme_plan is None

    config = SimulationConfig(
        dt=0.001,
        steps=2,
        sample_interval=1,
        diagnostic_interval=1,
        pressure_diagnostics=False,
    )
    mgr_unbound = NeighborListManager(cell, cutoff=6.0, skin=1.0, backend="mlx_cell_pairs")
    mgr_bound = NeighborListManager(cell, cutoff=6.0, skin=1.0, backend="mlx_cell_pairs")

    nve_unbound = simulate_nve(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=(unbound_term,),
        neighbor_manager=mgr_unbound,
        config=config,
    )
    nve_bound = simulate_nve(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=(bound_term,),
        neighbor_manager=mgr_bound,
        config=config,
    )
    np.testing.assert_allclose(
        np.asarray(nve_unbound.final_state.positions),
        np.asarray(nve_bound.final_state.positions),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(nve_unbound.potential_energy),
        np.asarray(nve_bound.potential_energy),
        atol=1e-5,
    )

    nvt_unbound = simulate_nvt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=(unbound_term,),
        neighbor_manager=NeighborListManager(cell, cutoff=6.0, skin=1.0, backend="mlx_cell_pairs"),
        config=config,
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=11),
    )
    nvt_bound = simulate_nvt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=(bound_term,),
        neighbor_manager=NeighborListManager(cell, cutoff=6.0, skin=1.0, backend="mlx_cell_pairs"),
        config=config,
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=11),
    )
    np.testing.assert_allclose(
        np.asarray(nvt_unbound.final_state.positions),
        np.asarray(nvt_bound.final_state.positions),
        atol=1e-6,
    )

    # Stale-cell bound term passed to NPT auto-rebinds cleanly on entry and cell moves.
    stale_term = unbound_term.bind_pme_plan(Cell.cubic(15.0))
    npt_res = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=(stale_term,),
        neighbor_manager=NeighborListManager(cell, cutoff=6.0, skin=1.0, backend="mlx_cell_pairs"),
        config=SimulationConfig(
            dt=0.001,
            steps=4,
            sample_interval=2,
            diagnostic_interval=2,
            pressure_diagnostics=False,
        ),
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=11),
        barostat=MonteCarloBarostat(pressure=1.0e-4, temperature=300.0, interval=2, seed=13),
        molecule_ids=np.asarray([0, 1, 2, 3], dtype=np.int32),
    )
    assert npt_res.final_force_terms[0].pme_plan is not None
    assert npt_res.final_force_terms[0].pme_plan.cell is npt_res.final_cell
    assert npt_res.barostat_attempts == 2


@pytest.mark.parametrize(
    ("atom_count", "cutoff", "assignment_order", "fixed_cell", "skin"),
    [
        (2_000, 9.0, 5, True, 5.5),
        (5_000, 8.0, 4, True, 2.5),
        (39_710, 10.0, 5, True, 3.5),
        (39_710, 12.0, 5, False, 3.5),
        (50_000, 6.0, 2, False, 2.0),
        (150_000, 15.0, 5, True, 3.5),
    ],
)
def test_ungated_interaction32_admits_general_gpu_pme_and_npt(
    monkeypatch: pytest.MonkeyPatch,
    atom_count: int,
    cutoff: float,
    assignment_order: int,
    fixed_cell: bool,
    skin: float,
):
    import mlx_atomistic.prep.runner as runner

    monkeypatch.setattr(runner.mx, "default_device", lambda: "Device(gpu, 0)")
    system = SimpleNamespace(
        cell=Cell.cubic(80.0),
        positions=SimpleNamespace(ndim=2, shape=(atom_count, 3)),
    )
    term = _mock_gpu_pme_term(
        atom_count=atom_count,
        cutoff=cutoff,
        assignment_order=assignment_order,
        type_nbfix=True,
    )
    assert _production_accelerated_pme_eligible(
        system,
        (term,),
        fixed_cell=fixed_cell,
        neighbor_skin=skin,
    )
    mgr = _production_neighbor_manager(
        system,
        (term,),
        require_production=True,
        fixed_cell=fixed_cell,
        neighbor_skin=skin,
    )
    assert mgr is not None
    assert mgr.backend == "mlx_interaction32"
    assert mgr.skin == pytest.approx(skin)


def test_ungated_interaction32_default_skin_and_fail_closed_rejections(
    monkeypatch: pytest.MonkeyPatch,
):
    import mlx_atomistic.prep.runner as runner

    monkeypatch.setattr(runner.mx, "default_device", lambda: "Device(gpu, 0)")
    system = SimpleNamespace(
        cell=Cell.cubic(80.0),
        positions=SimpleNamespace(ndim=2, shape=(39_710, 3)),
    )

    # Default skin keeps 5.5 A for cutoff 9.0 A and picks 3.5 A for cutoff >= 10.0 A.
    term_9 = _mock_gpu_pme_term(atom_count=39_710, cutoff=9.0)
    mgr_9 = _production_neighbor_manager(system, (term_9,), require_production=True)
    assert mgr_9 is not None
    assert mgr_9.backend == "mlx_interaction32"
    assert mgr_9.skin == pytest.approx(GPCRMD_NEIGHBOR_SKIN)

    term_10 = _mock_gpu_pme_term(atom_count=39_710, cutoff=10.0)
    mgr_10 = _production_neighbor_manager(system, (term_10,), require_production=True)
    assert mgr_10 is not None
    assert mgr_10.backend == "mlx_interaction32"
    assert mgr_10.skin == pytest.approx(DEFAULT_LONG_CUTOFF_NEIGHBOR_SKIN)

    # Explicit atom-pair nbfix_pairs is rejected fail-closed.
    term_atom_nbfix = _mock_gpu_pme_term(atom_count=39_710, cutoff=10.0, atom_pair_nbfix=True)
    assert not _production_accelerated_pme_eligible(
        system, (term_atom_nbfix,), fixed_cell=True, neighbor_skin=3.5
    )

    # Out-of-range cutoffs and non-orthorhombic cells are rejected.
    term_short = _mock_gpu_pme_term(atom_count=39_710, cutoff=5.5)
    term_long = _mock_gpu_pme_term(atom_count=39_710, cutoff=15.5)
    assert not _production_accelerated_pme_eligible(
        system, (term_short,), fixed_cell=True, neighbor_skin=3.5
    )
    assert not _production_accelerated_pme_eligible(
        system, (term_long,), fixed_cell=True, neighbor_skin=3.5
    )
    triclinic = SimpleNamespace(
        cell=Cell.triclinic([[80.0, 0.0, 0.0], [10.0, 80.0, 0.0], [0.0, 0.0, 80.0]]),
        positions=SimpleNamespace(ndim=2, shape=(39_710, 3)),
    )
    assert not _production_accelerated_pme_eligible(
        triclinic, (term_10,), fixed_cell=True, neighbor_skin=3.5
    )

    # Non-GPU device is rejected.
    monkeypatch.setattr(runner.mx, "default_device", lambda: "Device(cpu, 0)")
    assert not _production_accelerated_pme_eligible(
        system, (term_10,), fixed_cell=True, neighbor_skin=3.5
    )

    # Term with cutoff=None returns False cleanly instead of raising TypeError.
    monkeypatch.setattr(runner.mx, "default_device", lambda: "Device(gpu, 0)")
    none_cutoff_term = SimpleNamespace(**{**vars(term_10), "cutoff": None})
    assert not _production_accelerated_pme_eligible(
        system, (none_cutoff_term,), fixed_cell=True, neighbor_skin=3.5
    )


def test_interaction32_small_box_fallback_and_npt_compression_safety(
    monkeypatch: pytest.MonkeyPatch,
):
    import mlx_atomistic.prep.runner as runner

    monkeypatch.setattr(runner.mx, "default_device", lambda: "Device(gpu, 0)")

    # 2,000-atom box with L=27 A and cutoff=9 + skin=5.5 (2*14.5 = 29 >= 27) falls back.
    small_2k = SimpleNamespace(
        cell=Cell.cubic(27.0),
        positions=SimpleNamespace(ndim=2, shape=(2_000, 3)),
    )
    term_2k = _mock_gpu_pme_term(atom_count=2_000, cutoff=9.0)
    mgr_2k = _production_neighbor_manager(small_2k, (term_2k,), require_production=True)
    assert mgr_2k is not None
    assert mgr_2k.backend == "mlx_cell_pairs"

    # 5,000-atom box with L=36.8 A and cutoff=15 + skin=3.5 (2*18.5 = 37 >= 36.8) falls back.
    small_5k = SimpleNamespace(
        cell=Cell.cubic(36.8),
        positions=SimpleNamespace(ndim=2, shape=(5_000, 3)),
    )
    term_5k = _mock_gpu_pme_term(atom_count=5_000, cutoff=15.0)
    mgr_5k = _production_neighbor_manager(small_5k, (term_5k,), require_production=True)
    assert mgr_5k is not None
    assert mgr_5k.backend == "mlx_cell_pairs"

    # Box L=30 A fits fixed-cell NVT (2*14.5=29 < 30) but falls back on NPT (29*1.10=31.9 >= 30).
    margin_sys = SimpleNamespace(
        cell=Cell.cubic(30.0),
        positions=SimpleNamespace(ndim=2, shape=(3_000, 3)),
    )
    term_3k = _mock_gpu_pme_term(atom_count=3_000, cutoff=9.0)
    mgr_nvt = _production_neighbor_manager(
        margin_sys, (term_3k,), require_production=True, fixed_cell=True
    )
    mgr_npt = _production_neighbor_manager(
        margin_sys, (term_3k,), require_production=True, fixed_cell=False
    )
    assert mgr_nvt is not None and mgr_nvt.backend == "mlx_interaction32"
    assert mgr_npt is not None and mgr_npt.backend == "mlx_cell_pairs"

    # Resuming an NPT checkpoint compressed inside the 1.10x startup margin remains valid.
    mgr_npt_resume = _production_neighbor_manager(
        margin_sys,
        (term_3k,),
        require_production=True,
        fixed_cell=False,
        recorded_backend="mlx_interaction32",
    )
    assert mgr_npt_resume is not None and mgr_npt_resume.backend == "mlx_interaction32"

    # Dynamic-cell startup rejects Interaction32 when search_radius exceeds half-box.
    bad_mgr = SimpleNamespace(backend="mlx_interaction32", cutoff=9.0, skin=5.5)
    with pytest.raises(ValueError, match="search_radius"):
        _validate_dynamic_cell_cutoffs((), Cell.cubic(28.0), neighbor_manager=bad_mgr)

    # Mid-run NPT compression below 2*(cutoff + skin) gracefully rejects the proposal.
    cell, positions, velocities, masses, unbound_term = _tiny_pme_setup(30.0)
    bound_term = unbound_term.bind_pme_plan(cell)
    state = SimulationState(
        positions=positions,
        velocities=velocities,
        masses=masses,
        forces=mx.zeros_like(positions),
        step=0,
        time=0.0,
    )
    near_wall_mgr = SimpleNamespace(
        backend="mlx_interaction32",
        cutoff=6.0,
        skin=8.8,
        cell=cell,
        neighbor_list=object(),
    )

    class _ShrinkRng:
        def uniform(self, low: float, high: float) -> float:
            del high
            return low

        def random(self) -> float:
            return 0.0

    new_state, new_cell, _, accepted, proposal = _attempt_barostat_move(
        state,
        (bound_term,),
        cell,
        current_energy=mx.array(0.0, dtype=mx.float32),
        barostat=MonteCarloBarostat(pressure=1.0e-4, temperature=300.0, interval=1, seed=1),
        rng=_ShrinkRng(),
        volume_step=0.20 * float(np.asarray(cell.volume)),
        constraints=None,
        boltzmann_constant=0.008314462618,
        neighbor_manager=near_wall_mgr,
        molecule_ids=np.asarray([0, 1, 2, 3], dtype=np.int32),
    )
    assert accepted is False
    assert new_state is state
    assert new_cell is cell
    assert proposal.delta_energy is None
    assert proposal.log_acceptance is None


def test_run_mlx_streams_dcd_and_scalar_logs_without_ram_accumulation(tmp_path: Path):
    prepared = _tiny_periodic_prepared_system(npt=False)
    prepared_dir = tmp_path / "prepared"
    save_prepared_system(prepared, prepared_dir)

    npz_path = tmp_path / "traj.npz"
    dcd_path = tmp_path / "traj.dcd"
    csv_log = tmp_path / "thermo.csv"
    res = run_mlx(
        prepared_dir,
        out=npz_path,
        dcd_out=dcd_path,
        thermo_log_out=csv_log,
        steps=4,
        sample_interval=2,
        diagnostic_interval=2,
        dt=0.001,
        temperature=300.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=True,
    )
    assert npz_path.exists()
    assert dcd_path.exists()
    assert csv_log.exists()
    assert not (prepared_dir / "view.pdb").exists()

    record = load_npz_trajectory(npz_path)
    dcd = read_dcd_frames(dcd_path)
    assert dcd.n_frames == record.sampled_positions.shape[0] == 3
    assert dcd.n_atoms == prepared.atom_count
    assert dcd.unit_cell_lengths is not None
    np.testing.assert_allclose(dcd.positions, record.sampled_positions, atol=1e-5)
    np.testing.assert_allclose(dcd.unit_cell_lengths[0], [14.0, 14.0, 14.0], atol=1e-4)

    with csv_log.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert [int(row["step"]) for row in rows] == [0, 2, 4]
    assert all(row["ensemble"] == "nvt" for row in rows)
    assert float(rows[0]["volume"]) == pytest.approx(14.0**3, rel=1e-5)

    # Streaming-only mode avoids retaining frames in RAM and skips default npz creation.
    stream_dir = tmp_path / "stream_only"
    save_prepared_system(prepared, stream_dir)
    stream_dcd = tmp_path / "stream.dcd"
    jsonl_log = tmp_path / "thermo.jsonl"
    stream_res = run_mlx(
        stream_dir,
        out=None,
        dcd_out=stream_dcd,
        thermo_log_out=jsonl_log,
        retain_sampled_frames=False,
        steps=4,
        sample_interval=2,
        diagnostic_interval=2,
        dt=0.001,
        temperature=300.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=True,
    )
    assert stream_res.sampled_positions.shape[0] == 0
    assert not (stream_dir / "trajectory.npz").exists()
    streamed = read_dcd_frames(stream_dcd)
    assert streamed.n_frames == 3
    np.testing.assert_allclose(streamed.positions, dcd.positions, atol=1e-5)
    jsonl_rows = [json.loads(line) for line in jsonl_log.read_text(encoding="utf-8").splitlines()]
    assert len(jsonl_rows) == 3
    assert [row["step"] for row in jsonl_rows] == [0, 2, 4]
    assert "energy_by_term" in jsonl_rows[0]
    assert res.final_state.step == stream_res.final_state.step == 4


def test_run_mlx_npt_streams_dcd_and_preserves_checkpoint_resume(tmp_path: Path):
    prepared = _tiny_periodic_prepared_system(npt=True)
    prepared_dir = tmp_path / "npt_prepared"
    save_prepared_system(prepared, prepared_dir)

    ckpt_path = tmp_path / "ckpt.npz"
    dcd_part1 = tmp_path / "part1.dcd"
    dcd_part2 = tmp_path / "part2.dcd"
    log_part2 = tmp_path / "part2.csv"

    run_mlx(
        prepared_dir,
        out=tmp_path / "part1.npz",
        dcd_out=dcd_part1,
        checkpoint_out=ckpt_path,
        steps=4,
        sample_interval=2,
        diagnostic_interval=2,
        barostat_interval=2,
        dt=0.001,
        temperature=300.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=True,
    )
    run_mlx(
        prepared_dir,
        out=tmp_path / "part2.npz",
        dcd_out=dcd_part2,
        thermo_log_out=log_part2,
        resume_checkpoint=ckpt_path,
        steps=4,
        sample_interval=2,
        diagnostic_interval=2,
        barostat_interval=2,
        dt=0.001,
        temperature=300.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=True,
    )
    traj1 = read_dcd_frames(dcd_part1)
    traj2 = read_dcd_frames(dcd_part2)
    assert traj1.n_frames == 3
    assert traj2.n_frames == 3
    assert traj2.istart == 4
    assert traj2.unit_cell_lengths is not None
    with log_part2.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["step"]) for row in rows] == [4, 6, 8]
    assert all(row["ensemble"] == "npt" for row in rows)


def test_scalar_log_reporter_validation_and_append(tmp_path: Path):
    with pytest.raises(ValueError, match="unsupported scalar log format"):
        ScalarLogReporter(tmp_path / "bad.txt")
    with pytest.raises(ValueError, match="positive integer"):
        ScalarLogReporter(tmp_path / "good.csv", flush_interval=0)

    # Verify append=True for both CSV (single header) and JSONL across two segments.
    cell, positions, velocities, masses, term = _tiny_pme_setup(14.0)
    csv_path = tmp_path / "appended.csv"
    jsonl_path = tmp_path / "appended.jsonl"
    cfg1 = SimulationConfig(
        dt=0.001,
        steps=2,
        sample_interval=2,
        diagnostic_interval=2,
        pressure_diagnostics=False,
    )
    with (
        ScalarLogReporter(csv_path, append=False) as csv_rep1,
        ScalarLogReporter(jsonl_path, append=False) as jsonl_rep1,
    ):
        res1 = simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=(term,),
            neighbor_manager=NeighborListManager(
                cell, cutoff=6.0, skin=1.0, backend="mlx_cell_pairs"
            ),
            config=cfg1,
            thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=5),
            reporters=(csv_rep1, jsonl_rep1),
        )
    cfg2 = replace(cfg1, initial_step=2, initial_time=0.002)
    with (
        ScalarLogReporter(csv_path, append=True) as csv_rep2,
        ScalarLogReporter(jsonl_path, append=True) as jsonl_rep2,
    ):
        simulate_nvt(
            res1.final_state.positions,
            res1.final_state.velocities,
            masses=masses,
            cell=cell,
            force_terms=(term,),
            neighbor_manager=NeighborListManager(
                cell, cutoff=6.0, skin=1.0, backend="mlx_cell_pairs"
            ),
            config=cfg2,
            thermostat=LangevinThermostat(
                temperature=300.0,
                friction=1.0,
                seed=5,
                rng_step_offset=2,
            ),
            reporters=(csv_rep2, jsonl_rep2),
        )
    csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert csv_lines[0].startswith("step,")
    assert sum(1 for line in csv_lines if line.startswith("step,")) == 1
    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["step"]) for row in rows] == [0, 2, 2, 4]
    jsonl_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in jsonl_rows] == [0, 2, 2, 4]


def test_run_mlx_resume_fails_closed_on_existing_stream_outputs(tmp_path: Path):
    prepared = _tiny_periodic_prepared_system(npt=False)
    prepared_dir = tmp_path / "prepared"
    save_prepared_system(prepared, prepared_dir)

    ckpt_path = tmp_path / "stage1.ckpt.npz"
    dcd_path = tmp_path / "stage1.dcd"
    log_path = tmp_path / "stage1.csv"
    run_mlx(
        prepared_dir,
        out=tmp_path / "stage1.npz",
        dcd_out=dcd_path,
        thermo_log_out=log_path,
        checkpoint_out=ckpt_path,
        steps=2,
        sample_interval=1,
        diagnostic_interval=1,
        dt=0.001,
        temperature=300.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=True,
    )
    original_dcd_bytes = dcd_path.read_bytes()
    original_log_text = log_path.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="cannot overwrite existing dcd_out"):
        run_mlx(
            prepared_dir,
            out=tmp_path / "stage2a.npz",
            dcd_out=dcd_path,
            resume_checkpoint=ckpt_path,
            steps=2,
            sample_interval=1,
            diagnostic_interval=1,
            dt=0.001,
            temperature=300.0,
            require_production=True,
        )
    with pytest.raises(ValueError, match="cannot overwrite existing thermo_log_out"):
        run_mlx(
            prepared_dir,
            out=tmp_path / "stage2b.npz",
            thermo_log_out=log_path,
            resume_checkpoint=ckpt_path,
            steps=2,
            sample_interval=1,
            diagnostic_interval=1,
            dt=0.001,
            temperature=300.0,
            require_production=True,
        )
    assert dcd_path.read_bytes() == original_dcd_bytes
    assert log_path.read_text(encoding="utf-8") == original_log_text


def test_run_mlx_streaming_dcd_handles_virtual_sites_real_atom_count(tmp_path: Path):
    positions = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.75695, 0.58588, 0.0],
            [-0.75695, 0.58588, 0.0],
            [0.0, 0.125, 0.0],
        ],
        dtype=np.float32,
    )
    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        created_at="test",
        source={"kind": "unit_test_tip4p"},
        selections={"atom_count": 4},
        units={
            "coordinates": "angstrom",
            "length": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="tip4p_ew_test",
        compatibility_report={
            "engine": "mlx_atomistic",
            "production_force_field": False,
            "supported_terms": ["virtual_site", "nonbonded_lj_coulomb"],
            "required_terms": ["virtual_site", "nonbonded_lj_coulomb"],
            "unsupported_terms": [],
            "rejected_terms": [],
            "virtual_sites_present": True,
            "water_model": "tip4p_ew",
            "term_counts": {"virtual_site": 1},
        },
    )
    prepared = PreparedSystem(
        metadata=metadata,
        symbols=np.asarray(["O", "H", "H", "M"], dtype=str),
        atom_names=np.asarray(["O", "H1", "H2", "M"], dtype=str),
        atom_types=np.asarray(["OW", "HW", "HW", "MW"], dtype=str),
        residue_names=np.asarray(["WAT", "WAT", "WAT", "WAT"], dtype=str),
        residue_ids=np.asarray([1, 1, 1, 1], dtype=np.int32),
        chain_ids=np.asarray(["A", "A", "A", "A"], dtype=str),
        positions=positions,
        velocities=np.zeros_like(positions, dtype=np.float32),
        masses=np.asarray([15.999, 1.008, 1.008, 0.0], dtype=np.float32),
        charges=np.asarray([0.0, 0.52422, 0.52422, -1.04844], dtype=np.float32),
        sigma=np.asarray([3.16435, 1.0, 1.0, 1.0], dtype=np.float32),
        epsilon=np.asarray([0.680946, 0.0, 0.0, 0.0], dtype=np.float32),
        bonds=empty_indices(2),
        bond_k=np.asarray([], dtype=np.float32),
        bond_length=np.asarray([], dtype=np.float32),
        angles=empty_indices(3),
        angle_k=np.asarray([], dtype=np.float32),
        angle_theta=np.asarray([], dtype=np.float32),
        dihedrals=empty_indices(4),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.float32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        nonbonded_pairs=empty_indices(2),
        ligand_mask=np.zeros((4,), dtype=bool),
        receptor_mask=np.zeros((4,), dtype=bool),
        restraint_mask=np.zeros((4,), dtype=bool),
        reference_positions=positions.copy(),
        virtual_site_parent_atoms=np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        virtual_site_weights=np.asarray(
            [[0.78664654, 0.10667673, 0.10667673, 0.0]],
            dtype=np.float32,
        ),
        virtual_site_types=np.asarray(["tip4p_ew"], dtype=str),
    )
    prepared_dir = tmp_path / "tip4p"
    save_prepared_system(prepared, prepared_dir)
    dcd_path = tmp_path / "tip4p.dcd"
    run_mlx(
        prepared_dir,
        out=tmp_path / "tip4p.npz",
        dcd_out=dcd_path,
        steps=2,
        sample_interval=1,
        dt=0.001,
        temperature=300.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=False,
    )
    dcd = read_dcd_frames(dcd_path)
    assert dcd.n_frames == 3
    assert dcd.n_atoms == 3


def test_run_mlx_npt_without_bound_pme_plan_guards_non_analytic_virial_terms(tmp_path: Path):
    base = _tiny_periodic_prepared_system(npt=True)
    # Remove PME config arrays so bound_pme_plan is False, and enable positional restraints.
    cutoff_npt = replace(
        base,
        restraint_mask=np.asarray([True, False, False, False, False, False], dtype=bool),
        pme_mesh_shape=np.asarray([], dtype=np.int32),
        pme_alpha=np.asarray([], dtype=np.float32),
        pme_real_cutoff=np.asarray([], dtype=np.float32),
        pme_assignment_order=np.asarray([], dtype=np.int32),
        pme_charge_tolerance=np.asarray([], dtype=np.float32),
        pme_deconvolve_assignment=np.asarray([], dtype=bool),
        pme_background_policy=np.asarray([], dtype=str),
        metadata=replace(
            base.metadata,
            pme_config={},
            compatibility_report={
                **base.metadata.compatibility_report,
                "production_force_field": False,
                "supported_terms": [
                    "harmonic_bond",
                    "harmonic_angle",
                    "nonbonded_lj_coulomb",
                    "nonbonded_exception",
                    "distance_constraint",
                    "positional_restraint",
                    "water",
                ],
                "required_terms": [
                    "harmonic_bond",
                    "harmonic_angle",
                    "nonbonded_lj_coulomb",
                    "nonbonded_exception",
                    "distance_constraint",
                    "positional_restraint",
                    "water",
                ],
            },
        ),
    )
    out_npz = tmp_path / "cutoff_npt.npz"
    run_mlx(
        cutoff_npt,
        out=out_npz,
        steps=2,
        sample_interval=2,
        diagnostic_interval=2,
        barostat_interval=2,
        restraint_k=5.0,
        dt=0.001,
        temperature=300.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=False,
    )
    rec = load_npz_trajectory(out_npz)
    assert rec.metadata["pressure_diagnostics"] is False
    assert rec.metadata["pressure_diagnostics_reason"] == (
        "disabled_unsupported_analytic_virial_terms"
    )


def test_run_mlx_non_production_eager_pme_npt_disables_analytic_pressure(tmp_path: Path):
    base = _tiny_periodic_prepared_system(npt=True)
    out_npz = tmp_path / "eager_pme_npt.npz"
    run_mlx(
        base,
        out=out_npz,
        steps=2,
        sample_interval=2,
        diagnostic_interval=2,
        barostat_interval=2,
        restraint_k=0.0,
        dt=0.001,
        temperature=300.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=False,
    )
    rec = load_npz_trajectory(out_npz)
    assert rec.metadata["pressure_diagnostics"] is False
    assert rec.metadata["pressure_diagnostics_reason"] == "disabled_pme_without_compact_pairs"


def test_settle_metal_compatible_requires_float32_arrays(monkeypatch: pytest.MonkeyPatch):
    import mlx_atomistic.constraints as constraints_mod

    settle = constraints_mod.SettleWaterConstraints(
        waters=np.asarray([[0, 1, 2]], dtype=np.int32),
        oh_distance=0.9572,
        hh_distance=1.5139,
    )
    monkeypatch.setattr(constraints_mod.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(constraints_mod.mx, "default_device", lambda: "Device(gpu, 0)")
    assert settle._metal_compatible(None) is False
    f32 = mx.zeros((3, 3), dtype=mx.float32)
    f16 = mx.zeros((3, 3), dtype=mx.float16)
    assert settle._metal_compatible(None, f32) is True
    assert settle._metal_compatible(None, f32, f16) is False


@pytest.mark.parametrize("npt", [False, True])
def test_session_restore_distinguishes_pme_inputs_from_the_execution_plan(npt):
    from dataclasses import replace

    from mlx_atomistic._session.carry import force_terms_identity
    from mlx_atomistic.simulation import Simulation

    cell, positions, velocities, masses, term = _tiny_pme_setup()
    session = Simulation(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=term,
        barostat=MonteCarloBarostat(pressure=1.0, temperature=1.0) if npt else None,
        molecule_ids=np.arange(4) if npt else None,
    )
    saved = session.checkpoint()
    assert saved.metadata["session"]["force_terms_identity"] == force_terms_identity([term])
    restored = Simulation.from_checkpoint(saved, force_terms=term)
    assert restored._carry.force_terms[0].pme_plan is not None
    changed = replace(term, pme_config=replace(term.pme_config, alpha=0.36))
    with pytest.raises(ValueError, match="force-term parameters"):
        Simulation.from_checkpoint(saved, force_terms=changed)
    if npt:
        original_terms = restored._carry.force_terms
        original_cell = restored.cell
        with pytest.raises(ValueError, match="real_cutoff"):
            restored.set_cell(Cell.cubic(9.0))
        assert restored.cell is original_cell
        assert restored._carry.force_terms is original_terms
