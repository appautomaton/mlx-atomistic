"""CPU admission probes for the two replica loops that own their integration."""

from dataclasses import asdict, replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, artifacts, forcefields, pme, replica_exchange
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import NonbondedPotential, _all_pairs_workspace_components
from mlx_atomistic.md import SimulationConfig
from mlx_atomistic.nonbonded import estimate_dense_nonbonded_bytes
from mlx_atomistic.prep import replicas as batched
from mlx_atomistic.prep.io import synthetic_prepared_system
from mlx_atomistic.prep.runner import _artifact_from_prepared_system
from mlx_atomistic.units import MDUnitSystem


class _Well:
    def energy_forces(self, positions, cell=None, pairs=None):
        return 0.5 * mx.sum(positions * positions), -positions


def _exchange(steps, *, atoms=2, **settings):
    states = [
        replica_exchange.replica_exchange_initial_state(
            mx.full((atoms, 3), x), mx.zeros((atoms, 3)), mx.ones((atoms,))
        )
        for x in (0.25, 0.75)
    ]
    return replica_exchange.simulate_replica_exchange(
        states,
        _Well(),
        temperatures=(1.0, 1.5),
        swap_interval=2,
        seed=7,
        config=SimulationConfig(steps=steps, **settings),
    )


@pytest.fixture
def prepared(monkeypatch):
    base = synthetic_prepared_system()
    monkeypatch.setattr(
        batched, "validate_complete_solvated_ligand_receptor_system", lambda _: None
    )
    return replace(base, metadata=replace(base.metadata, units=asdict(MDUnitSystem())))


@pytest.fixture
def requests(monkeypatch):
    sizes = []

    def reserve(*, additional_bytes):
        sizes.append(additional_bytes)
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", reserve)
    return sizes


def test_exchange_reserves_once_for_swap_rows_including_partial_round(requests):
    result = _exchange(5)
    assert result.energy_history.shape == result.state_index_history.shape == (4, 2)
    _exchange(6, retain_sampled_frames=False, retain_diagnostics=False)
    _exchange(4)
    _exchange(4, atoms=3)
    assert len(requests) == 4
    assert requests[0] == requests[1]
    assert requests[0] - requests[2] == 2 * (4 + 4 + 4)  # One row and conversion buffer.
    assert requests[3] > requests[2]


def test_rejection_precedes_rng_and_system_construction(monkeypatch, prepared):
    def deny(*, additional_bytes):
        assert additional_bytes > 0
        raise MemoryError("replica budget")

    def forbidden(*args, **kwargs):
        pytest.fail("numerical setup before admission")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(replica_exchange, "_initial_replica_carries", forbidden)
    monkeypatch.setattr(artifacts, "build_mlx_system_from_artifact", forbidden)
    with pytest.raises(MemoryError, match="replica budget"):
        _exchange(5)
    with pytest.raises(MemoryError, match="replica budget"):
        batched.run_ligand_receptor_replicas(prepared)


def test_batched_equilibration_and_production_share_one_request(prepared, requests):
    result = batched.run_ligand_receptor_replicas(
        prepared,
        replicas=3,
        steps=3,
        equilibration_steps=2,
        minimize_steps=0,
        sample_interval=1,
        diagnostic_interval=1,
    )
    assert result.metadata["frames"] == 0
    assert result.metadata["diagnostic_points"] == 1
    assert len(requests) == 1
    assert requests[0] >= 3 * estimate_dense_nonbonded_bytes(prepared.atom_count)


def test_batched_projection_follows_retention_and_ignores_unretained_steps(monkeypatch, prepared):
    sizes = []

    def stop(*, additional_bytes):
        sizes.append(additional_bytes)
        raise MemoryError("probe")

    monkeypatch.setattr(_admission, "admit", stop)

    def estimate(steps, **options):
        with pytest.raises(MemoryError, match="probe"):
            batched.run_ligand_receptor_replicas(
                prepared,
                replicas=3,
                selected_replica=1,
                steps=steps,
                sample_interval=2,
                diagnostic_interval=2,
                force=True,
                **options,
            )
        return sizes[-1]

    baseline = estimate(1)
    assert estimate(10_000_000) == baseline
    selected = estimate(101, out="selected.npz", retain_diagnostics=False)
    full = estimate(101, all_replicas_out="all.npz", retain_diagnostics=False)
    assert baseline < selected < full
    # 0, 2, ..., 100, 101. In this history-dominated case both source and
    # stacked coordinates and velocities coexist for the two extra replicas.
    assert full - selected == 2 * 52 * 2 * 2 * prepared.atom_count * 3 * 4
    assert estimate(101, retain_diagnostics=True) > baseline
    assert estimate(101, retain_sampled_frames=True) == full


def test_cache_hit_and_invalid_selection_never_reserve(monkeypatch, prepared, requests):
    monkeypatch.setattr(batched, "_matching_replica_metadata", lambda *a, **kw: {"frames": 3})
    cached = batched.run_ligand_receptor_replicas(prepared, out="cached.npz")
    assert not cached.generated_trajectory
    with pytest.raises(ValueError, match="selected_replica"):
        batched.run_ligand_receptor_replicas(prepared, replicas=2, selected_replica=2)
    assert not requests


def _four_atom_prepared(monkeypatch, *, variant: str):
    base = synthetic_prepared_system()
    monkeypatch.setattr(
        batched, "validate_complete_solvated_ligand_receptor_system", lambda _: None
    )
    positions = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [2.4, 1.1, 1.0],
            [1.2, 2.7, 1.1],
            [2.8, 2.5, 1.3],
        ],
        dtype=np.float32,
    )
    system = replace(
        base,
        symbols=np.asarray(["C", "C", "O", "N"], dtype=str),
        atom_names=np.asarray(["C1", "C2", "O1", "N1"], dtype=str),
        atom_types=np.asarray(["CA", "CA", "OA", "NA"], dtype=str),
        residue_names=np.asarray(["LIG", "LIG", "REC", "REC"], dtype=str),
        residue_ids=np.asarray([1, 1, 2, 2], dtype=np.int32),
        chain_ids=np.asarray(["L", "L", "R", "R"], dtype=str),
        positions=positions,
        velocities=np.zeros_like(positions),
        masses=np.asarray([12.0, 12.0, 16.0, 14.0], dtype=np.float32),
        charges=np.asarray([0.25, -0.25, -0.35, 0.35], dtype=np.float32),
        sigma=np.asarray([1.1, 1.1, 1.0, 1.05], dtype=np.float32),
        epsilon=np.asarray([0.2, 0.2, 0.25, 0.18], dtype=np.float32),
        bonds=np.asarray([[0, 1]], dtype=np.int32),
        bond_k=np.asarray([50.0], dtype=np.float32),
        bond_length=np.asarray([1.4], dtype=np.float32),
        angles=np.empty((0, 3), dtype=np.int32),
        angle_k=np.asarray([], dtype=np.float32),
        angle_theta=np.asarray([], dtype=np.float32),
        dihedrals=np.empty((0, 4), dtype=np.int32),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.int32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        ligand_mask=np.asarray([True, True, False, False], dtype=bool),
        receptor_mask=np.asarray([False, False, True, True], dtype=bool),
        restraint_mask=np.asarray([False, False, True, False], dtype=bool),
        reference_positions=positions.copy(),
        water_mask=np.asarray([False, False, False, False], dtype=bool),
        ion_mask=np.asarray([False, False, False, False], dtype=bool),
        cell_lengths=np.asarray([12.0, 12.0, 12.0], dtype=np.float32),
        metadata=replace(
            base.metadata,
            units=asdict(MDUnitSystem()),
            protocol_metadata={"nonbonded": {"cutoff": 4.0}},
            compatibility_report={
                "production_force_field": False,
                "supported_terms": ["harmonic_bond"],
                "required_terms": ["harmonic_bond"],
                "unsupported_terms": [],
            },
        ),
    )
    if variant == "dense":
        return system
    if variant == "switch":
        return replace(
            system,
            metadata=replace(
                system.metadata,
                protocol_metadata={"nonbonded": {"cutoff": 4.0, "switch_distance": 3.0}},
            ),
        )
    if variant == "soft_core":
        return replace(
            system,
            metadata=replace(
                system.metadata,
                protocol_metadata={
                    "nonbonded": {"cutoff": 4.0},
                    "soft_core_lj": {"lambda_lj": 0.5, "lambda_electrostatics": 0.75},
                },
                compatibility_report={
                    "production_force_field": False,
                    "supported_terms": ["harmonic_bond", "soft_core_lj"],
                    "required_terms": ["harmonic_bond", "soft_core_lj"],
                    "unsupported_terms": [],
                },
            ),
        )
    if variant == "nbfix":
        return replace(
            system,
            nbfix_pairs=np.asarray([[0, 2]], dtype=np.int32),
            nbfix_sigma=np.asarray([1.15], dtype=np.float32),
            nbfix_epsilon=np.asarray([0.3], dtype=np.float32),
            nbfix_type_pairs=np.asarray([["CA", "NA"], ["ZZ", "NA"]], dtype=str),
            nbfix_type_sigma=np.asarray([1.2, 1.3], dtype=np.float32),
            nbfix_type_epsilon=np.asarray([0.28, 0.31], dtype=np.float32),
            metadata=replace(
                system.metadata,
                compatibility_report={
                    "production_force_field": False,
                    "supported_terms": ["harmonic_bond", "nbfix_pair_overrides"],
                    "required_terms": ["harmonic_bond", "nbfix_pair_overrides"],
                    "unsupported_terms": [],
                },
            ),
        )
    raise AssertionError(f"unexpected variant {variant!r}")


@pytest.mark.parametrize("variant", ["switch", "soft_core", "nbfix"])
def test_batched_all_pairs_routes_forecast_shared_plus_per_replica_and_admit_once(
    monkeypatch, requests, variant
):
    prepared = _four_atom_prepared(monkeypatch, variant=variant)
    artifact = _artifact_from_prepared_system(prepared, require_production=False)
    atoms = prepared.atom_count
    overrides = 2 if variant == "nbfix" else 0
    shared, per_replica = _all_pairs_workspace_components(
        atoms,
        artifact.cell,
        overrides=overrides,
    )
    fw_r1 = batched._batched_replica_force_workspace_bytes(artifact, atoms=atoms, replicas=1)
    fw_r3 = batched._batched_replica_force_workspace_bytes(artifact, atoms=atoms, replicas=3)
    assert fw_r1 == shared + per_replica
    assert fw_r3 == shared + 3 * per_replica
    assert fw_r3 - fw_r1 == 2 * per_replica
    assert fw_r3 > 3 * estimate_dense_nonbonded_bytes(atoms, components="combined") + 18 * atoms**2

    pair_calls = []
    original_pairs = NonbondedPotential._pairs_and_scales

    def track_pairs(self, positions, pairs, *, cell=None):
        pair_calls.append(pairs is None)
        return original_pairs(self, positions, pairs, cell=cell)

    monkeypatch.setattr(NonbondedPotential, "_pairs_and_scales", track_pairs)
    monkeypatch.setattr(
        forcefields,
        "dense_combined_energy_forces",
        lambda *args, **kwargs: pytest.fail("unexpected dense route for all-pairs artifact"),
    )

    for replica_count in (1, 3):
        summary = batched.run_ligand_receptor_replicas(
            prepared,
            replicas=replica_count,
            steps=2,
            equilibration_steps=0,
            minimize_steps=0,
            sample_interval=1,
            diagnostic_interval=1,
            retain_sampled_frames=False,
            retain_diagnostics=True,
        )
        assert summary.metadata["diagnostic_points"] == 3
        assert np.all(np.isfinite(np.asarray(summary.batched_result.final_state.positions)))

    # Exactly one admission call per run even with retain_diagnostics=True.
    assert len(requests) == 2
    assert any(pair_calls)
    # R=3 vs R=1 peak delta equals state delta + diagnostic delta + 2 * per_replica_bytes.
    state_delta = 2 * (2 + 6) * (3 * 4 * atoms)
    diag_delta = 4 * 3 * (7 * 2)
    assert requests[1] - requests[0] == state_delta + diag_delta + 2 * per_replica


@pytest.mark.parametrize("variant", ["switch", "soft_core", "nbfix"])
def test_batched_all_pairs_refusal_precedes_system_construction(monkeypatch, variant):
    prepared = _four_atom_prepared(monkeypatch, variant=variant)

    def deny(*, additional_bytes):
        assert additional_bytes > 0
        raise MemoryError("all-pairs replica budget")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(
        artifacts,
        "build_mlx_system_from_artifact",
        lambda *args, **kwargs: pytest.fail("built system before admission refusal"),
    )
    with pytest.raises(MemoryError, match="all-pairs replica budget"):
        batched.run_ligand_receptor_replicas(
            prepared,
            replicas=3,
            steps=2,
            equilibration_steps=0,
            minimize_steps=0,
        )

    # Per-term budget ceiling also refuses before build_mlx_system_from_artifact.
    monkeypatch.setattr(batched, "DEFAULT_DENSE_MEMORY_BUDGET_BYTES", 1)
    with pytest.raises(MemoryError, match="exceeds memory budget"):
        batched.run_ligand_receptor_replicas(
            prepared,
            replicas=3,
            steps=2,
            equilibration_steps=0,
            minimize_steps=0,
        )


def test_one_dense_replica_includes_topology_in_first_request(monkeypatch, requests):
    prepared = _four_atom_prepared(monkeypatch, variant="dense")
    batched.run_ligand_receptor_replicas(
        prepared, replicas=1, steps=1, equilibration_steps=0, minimize_steps=0
    )
    assert len(requests) == 1


def test_ordinary_dense_and_charmm_force_switch_workspace_forecasts(monkeypatch):
    dense = _four_atom_prepared(monkeypatch, variant="dense")
    dense_artifact = _artifact_from_prepared_system(dense, require_production=False)
    atoms = dense.atom_count
    for replica_count in (1, 3):
        assert batched._batched_replica_force_workspace_bytes(
            dense_artifact,
            atoms=atoms,
            replicas=replica_count,
        ) == replica_count * estimate_dense_nonbonded_bytes(atoms) + 18 * atoms**2

    charmm_switch = replace(
        dense,
        bonds=np.empty((0, 2), dtype=np.int32),
        bond_k=np.asarray([], dtype=np.float32),
        bond_length=np.asarray([], dtype=np.float32),
        metadata=replace(
            dense.metadata,
            protocol_metadata={"nonbonded": {"cutoff": 4.0, "switch_distance": 3.0}},
            compatibility_report={
                "production_force_field": False,
                "supported_terms": ["charmm_force_switch_nonbonded"],
                "required_terms": ["charmm_force_switch_nonbonded"],
                "unsupported_terms": [],
            },
        ),
    )
    charmm_artifact = _artifact_from_prepared_system(charmm_switch, require_production=False)
    shared, per_replica = _all_pairs_workspace_components(atoms, charmm_artifact.cell)
    assert batched._batched_replica_force_workspace_bytes(
        charmm_artifact,
        atoms=atoms,
        replicas=3,
    ) == shared + 3 * per_replica

    # CHARMM force-switch also enforces the per-term budget ceiling before system construction.
    monkeypatch.setattr(batched, "DEFAULT_DENSE_MEMORY_BUDGET_BYTES", 1)
    monkeypatch.setattr(
        artifacts,
        "build_mlx_system_from_artifact",
        lambda *args, **kwargs: pytest.fail("built system before charmm budget refusal"),
    )
    with pytest.raises(MemoryError, match="exceeds memory budget"):
        batched.run_ligand_receptor_replicas(
            charmm_switch,
            replicas=2,
            steps=1,
            equilibration_steps=0,
            minimize_steps=0,
        )


def test_restricted_replica_forecast_tracks_supplied_pairs_including_exceptions():
    from types import SimpleNamespace

    metadata = {"compatibility_report": {"required_terms": ["pair_restricted_lj_coulomb"]}}
    arrays = {
        "nonbonded_pairs": np.array([[0, 2], [1, 2]]),
        "nonbonded_exception_pairs": np.array([[0, 1]]),
    }
    artifact = SimpleNamespace(arrays=arrays, metadata=metadata, cell=Cell.cubic(20.0))
    # Three listed interactions cost the same as three atoms with all pairs,
    # even in a sparse system above the eager topology limit.
    shared, per_replica = _all_pairs_workspace_components(3, artifact.cell)
    for atoms in (3, 5000):
        assert batched._batched_replica_force_workspace_bytes(
            artifact, atoms=atoms, replicas=4
        ) == shared + 4 * per_replica


def test_batched_workspace_handles_post_exclusion_eager_threshold_fallbacks_and_pme(monkeypatch):
    from types import SimpleNamespace

    cell = Cell.cubic(20.0)
    atoms = 2001
    # total_pairs = 2,001,000 > 2,000,000, but 1,500 bonds give 1,999,500 <= 2,000,000 (eager).
    bonds_eager = np.stack([np.arange(1500), np.arange(1, 1501)], axis=1).astype(np.int32)
    artifact_eager = SimpleNamespace(
        cell=cell,
        metadata={
            "compatibility_report": {
                "supported_terms": ["harmonic_bond"],
                "required_terms": ["harmonic_bond"],
            },
            "protocol_metadata": {"nonbonded": {"cutoff": 4.0, "switch_distance": 2.0}},
        },
        arrays={
            "bonds": bonds_eager,
            "nonbonded_exception_pairs": np.empty((0, 2), dtype=np.int32),
        },
    )
    shared, per_replica = _all_pairs_workspace_components(atoms, cell)
    assert batched._batched_replica_force_workspace_bytes(
        artifact_eager,
        atoms=atoms,
        replicas=3,
    ) == shared + 3 * per_replica

    # With 500 bonds, 2,000,500 > 2,000,000 (lazy), so the forecast stays on dense_bytes.
    bonds_lazy = bonds_eager[:500]
    artifact_lazy = SimpleNamespace(
        cell=cell,
        metadata=artifact_eager.metadata,
        arrays={"bonds": bonds_lazy, "nonbonded_exception_pairs": np.empty((0, 2), dtype=np.int32)},
    )
    assert batched._batched_replica_force_workspace_bytes(
        artifact_lazy,
        atoms=atoms,
        replicas=3,
    ) == 3 * estimate_dense_nonbonded_bytes(atoms, components="combined") + 18 * atoms**2

    # Zero-match nbfix_type_pairs, missing atom_types, and lambda=1.0 soft-core fall back to dense.
    dense = _four_atom_prepared(monkeypatch, variant="dense")
    n4 = dense.atom_count
    expected_dense = 3 * estimate_dense_nonbonded_bytes(n4, components="combined") + 18 * n4**2

    no_match_nbfix = replace(
        dense,
        nbfix_type_pairs=np.asarray([["XX", "YY"]], dtype=str),
        nbfix_type_sigma=np.asarray([1.2], dtype=np.float32),
        nbfix_type_epsilon=np.asarray([0.2], dtype=np.float32),
        metadata=replace(
            dense.metadata,
            compatibility_report={
                "production_force_field": False,
                "supported_terms": ["harmonic_bond", "nbfix_pair_overrides"],
                "required_terms": ["harmonic_bond", "nbfix_pair_overrides"],
                "unsupported_terms": [],
            },
        ),
    )
    no_match_artifact = _artifact_from_prepared_system(no_match_nbfix, require_production=False)
    assert batched._batched_replica_force_workspace_bytes(
        no_match_artifact,
        atoms=n4,
        replicas=3,
    ) == expected_dense

    missing_atom_types = SimpleNamespace(
        cell=no_match_artifact.cell,
        metadata=no_match_artifact.metadata,
        arrays={k: v for k, v in no_match_artifact.arrays.items() if k != "atom_types"},
    )
    assert batched._batched_replica_force_workspace_bytes(
        missing_atom_types,
        atoms=n4,
        replicas=3,
    ) == expected_dense

    unit_lambda = replace(
        dense,
        metadata=replace(
            dense.metadata,
            protocol_metadata={
                "nonbonded": {"cutoff": 4.0},
                "soft_core_lj": {"lambda_lj": 1.0, "lambda_electrostatics": 1.0},
            },
            compatibility_report={
                "production_force_field": False,
                "supported_terms": ["harmonic_bond", "soft_core_lj"],
                "required_terms": ["harmonic_bond", "soft_core_lj"],
                "unsupported_terms": [],
            },
        ),
    )
    unit_lambda_artifact = _artifact_from_prepared_system(unit_lambda, require_production=False)
    assert batched._batched_replica_force_workspace_bytes(
        unit_lambda_artifact,
        atoms=n4,
        replicas=3,
    ) == expected_dense

    # PME all-pairs splits shift table (1x) and dense shift pair groups (Rx).
    pme_cell = Cell.cubic(10.0)
    pme_artifact = SimpleNamespace(
        cell=pme_cell,
        metadata={
            "artifact_version": 3,
            "electrostatics": "pme",
            "compatibility_report": {
                "supported_terms": ["harmonic_bond", "pme"],
                "required_terms": ["harmonic_bond", "pme"],
            },
            "pme_config": {
                "mesh_shape": [8, 8, 8],
                "alpha": 0.4,
                "real_cutoff": 2.5,
                "assignment_order": 4,
                "charge_tolerance": 1e-4,
                "background_policy": "reject_non_neutral",
            },
        },
        arrays={},
    )
    heights = np.asarray(pme_cell.perpendicular_heights, dtype=np.float64)
    shift_count = pme._real_space_shift_count(heights, 2.5)
    shift_group = min(shift_count, pme._dense_shift_group(n4))
    pair_shared, pair_per_replica = _all_pairs_workspace_components(n4, pme_cell)
    expected_pme_r1 = (
        pair_shared
        + pme._SHIFT_TABLE_BYTES * shift_count
        + pair_per_replica
        + pme._DENSE_SHIFT_PAIR_BYTES * n4**2 * shift_group
    )
    expected_pme_r3 = (
        pair_shared
        + pme._SHIFT_TABLE_BYTES * shift_count
        + 3 * (pair_per_replica + pme._DENSE_SHIFT_PAIR_BYTES * n4**2 * shift_group)
    )
    pme_r1 = batched._batched_replica_force_workspace_bytes(
        pme_artifact,
        atoms=n4,
        replicas=1,
    )
    pme_r3 = batched._batched_replica_force_workspace_bytes(
        pme_artifact,
        atoms=n4,
        replicas=3,
    )
    assert pme_r1 == expected_pme_r1
    assert pme_r3 == expected_pme_r3
    assert pme_r3 - pme_r1 == 2 * (
        pair_per_replica + pme._DENSE_SHIFT_PAIR_BYTES * n4**2 * shift_group
    )


@pytest.mark.gpu
def test_batched_all_pairs_replicas_metal_parity_and_bounded_memory(monkeypatch):
    from tests.helpers.metal import metal_device

    prepared = _four_atom_prepared(monkeypatch, variant="switch")
    artifact = _artifact_from_prepared_system(prepared, require_production=False)
    replicas = 3
    atoms = prepared.atom_count
    forecast_bytes = batched._batched_replica_force_workspace_bytes(
        artifact,
        atoms=atoms,
        replicas=replicas,
    )
    assert forecast_bytes > replicas * estimate_dense_nonbonded_bytes(atoms, components="combined")

    cpu_summary = batched.run_ligand_receptor_replicas(
        prepared,
        replicas=replicas,
        steps=4,
        friction=0.0,
        equilibration_steps=0,
        minimize_steps=0,
        sample_interval=2,
        diagnostic_interval=2,
        seed=11,
        retain_sampled_frames=False,
        retain_diagnostics=True,
    )
    cpu_single = batched.run_ligand_receptor_replicas(
        prepared,
        replicas=1,
        steps=4,
        friction=0.0,
        equilibration_steps=0,
        minimize_steps=0,
        sample_interval=2,
        diagnostic_interval=2,
        seed=11,
        retain_sampled_frames=False,
        retain_diagnostics=True,
    )
    np.testing.assert_allclose(
        np.asarray(cpu_summary.batched_result.final_state.positions[0]),
        np.asarray(cpu_single.batched_result.final_state.positions[0]),
        atol=1e-4,
        rtol=1e-4,
    )

    with metal_device(monkeypatch):
        old_limit = mx.set_cache_limit(16 * 1024 * 1024)
        mx.clear_cache()
        baseline_bytes = int(mx.get_active_memory()) + int(mx.get_cache_memory())
        try:
            gpu_summary = batched.run_ligand_receptor_replicas(
                prepared,
                replicas=replicas,
                steps=4,
                friction=0.0,
                equilibration_steps=0,
                minimize_steps=0,
                sample_interval=2,
                diagnostic_interval=2,
                seed=11,
                retain_sampled_frames=False,
                retain_diagnostics=True,
            )
            after_bytes = int(mx.get_active_memory()) + int(mx.get_cache_memory())
        finally:
            mx.clear_cache()
            mx.set_cache_limit(old_limit)

    np.testing.assert_allclose(
        np.asarray(gpu_summary.batched_result.potential_energy),
        np.asarray(cpu_summary.batched_result.potential_energy),
        atol=1e-3,
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(gpu_summary.batched_result.final_state.positions),
        np.asarray(cpu_summary.batched_result.final_state.positions),
        atol=2e-4,
        rtol=1e-4,
    )
    # Dev-qualitative Metal memory sentinel: bounded active + cache growth.
    assert after_bytes - baseline_bytes <= forecast_bytes + (8 * 1024 * 1024)
