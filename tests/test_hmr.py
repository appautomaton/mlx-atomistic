from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic.artifacts import (
    MLXCompatibilityError,
    build_mlx_system_from_artifact,
    hmr_mass_array_sha256,
    load_prepared_mlx_artifact,
)
from mlx_atomistic.prep import apply_hydrogen_mass_repartitioning
from mlx_atomistic.prep.io import save_prepared_system, synthetic_prepared_system


def _hmr_fixture():
    prepared = synthetic_prepared_system()
    metadata = replace(
        prepared.metadata,
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        compatibility_report={
            "production_force_field": True,
            "physical_units": True,
            "hydrogens_present": True,
            "hydrogen_count": 2,
            "supported_terms": ["harmonic_bond", "distance_constraint"],
            "required_terms": ["harmonic_bond", "distance_constraint"],
            "unsupported_terms": [],
        },
        parameter_source="hmr_fixture",
    )
    return replace(
        prepared,
        metadata=metadata,
        symbols=np.asarray(["C", "H", "H"], dtype=str),
        atom_names=np.asarray(["C1", "H1", "H2"], dtype=str),
        atom_types=np.asarray(["C", "H", "H"], dtype=str),
        residue_names=np.asarray(["LIG", "LIG", "LIG"], dtype=str),
        residue_ids=np.asarray([1, 1, 1], dtype=np.int32),
        chain_ids=np.asarray(["A", "A", "A"], dtype=str),
        positions=np.asarray(
            [[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [-1.09, 0.0, 0.0]],
            dtype=np.float32,
        ),
        velocities=np.zeros((3, 3), dtype=np.float32),
        masses=np.asarray([12.011, 1.008, 1.008], dtype=np.float32),
        charges=np.asarray([-0.2, 0.1, 0.1], dtype=np.float32),
        sigma=np.asarray([3.4, 2.5, 2.5], dtype=np.float32),
        epsilon=np.asarray([0.1, 0.0, 0.0], dtype=np.float32),
        bonds=np.asarray([[0, 2], [1, 0]], dtype=np.int32),
        bond_k=np.asarray([300.0, 300.0], dtype=np.float32),
        bond_length=np.asarray([1.09, 1.09], dtype=np.float32),
        constraints=np.asarray([[0, 1], [0, 2]], dtype=np.int32),
        constraint_distance=np.asarray([1.09, 1.09], dtype=np.float32),
        ligand_mask=np.asarray([True, True, True]),
        receptor_mask=np.asarray([False, False, False]),
        restraint_mask=np.asarray([False, False, False]),
        reference_positions=np.asarray(
            [[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [-1.09, 0.0, 0.0]],
            dtype=np.float32,
        ),
    )


def test_hmr_repartitions_selected_hydrogen_mass_deterministically():
    prepared = _hmr_fixture()

    hmr = apply_hydrogen_mass_repartitioning(prepared, hydrogen_indices=[2, 1])

    np.testing.assert_allclose(hmr.masses, [7.979, 3.024, 3.024], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.sum(hmr.masses), np.sum(prepared.masses), atol=1e-6)
    provenance = hmr.metadata.protocol_metadata["hydrogen_mass_repartitioning"]
    assert provenance["status"] == "represented_by_masses"
    assert provenance["policy"] == {
        "kind": "hydrogen_mass_repartitioning",
        "selection": "all_bonded_hydrogens",
        "target_hydrogen_mass": 3.024,
        "min_heavy_atom_mass": 0.0,
        "heavy_mass_policy": "subtract_hydrogen_mass_delta_from_bonded_heavy_atom",
        "require_constraints": True,
        "virtual_sites_supported": False,
    }
    assert provenance["selected_hydrogen_count"] == 2
    assert provenance["heavy_atom_count"] == 1
    assert provenance["original_masses_sha256"] == hmr_mass_array_sha256(prepared.masses)
    assert provenance["transformed_masses_sha256"] == hmr_mass_array_sha256(hmr.masses)
    np.testing.assert_allclose(hmr.hmr_original_masses, prepared.masses, rtol=0.0, atol=0.0)
    for bloated_key in (
        "original_masses",
        "transformed_masses",
        "selected_hydrogens",
        "heavy_atoms",
    ):
        assert bloated_key not in provenance


def test_hmr_promotes_large_float32_mass_arrays_to_preserve_total_mass():
    base = _hmr_fixture()
    pair_count = 10
    atom_count = pair_count * 2
    bonds = np.asarray(
        [[2 * pair, 2 * pair + 1] for pair in range(pair_count)],
        dtype=np.int32,
    )
    positions = np.asarray(
        [[float(index), 0.0, 0.0] for index in range(atom_count)],
        dtype=np.float32,
    )
    prepared = replace(
        base,
        metadata=replace(
            base.metadata,
            compatibility_report={
                **base.metadata.compatibility_report,
                "hydrogen_count": pair_count,
            },
        ),
        symbols=np.asarray(["C", "H"] * pair_count, dtype=str),
        atom_names=np.asarray([f"A{index}" for index in range(atom_count)], dtype=str),
        atom_types=np.asarray(["C", "H"] * pair_count, dtype=str),
        residue_names=np.asarray(["LIG"] * atom_count, dtype=str),
        residue_ids=np.arange(atom_count, dtype=np.int32),
        chain_ids=np.asarray(["A"] * atom_count, dtype=str),
        positions=positions,
        velocities=np.zeros((atom_count, 3), dtype=np.float32),
        masses=np.tile(np.asarray([12.011, 1.008], dtype=np.float32), pair_count),
        charges=np.zeros(atom_count, dtype=np.float32),
        sigma=np.ones(atom_count, dtype=np.float32),
        epsilon=np.zeros(atom_count, dtype=np.float32),
        bonds=bonds,
        bond_k=np.full(pair_count, 300.0, dtype=np.float32),
        bond_length=np.full(pair_count, 1.09, dtype=np.float32),
        constraints=bonds,
        constraint_distance=np.full(pair_count, 1.09, dtype=np.float32),
        ligand_mask=np.ones(atom_count, dtype=bool),
        receptor_mask=np.zeros(atom_count, dtype=bool),
        restraint_mask=np.zeros(atom_count, dtype=bool),
        reference_positions=positions.copy(),
    )

    hmr = apply_hydrogen_mass_repartitioning(prepared, target_hydrogen_mass=4.032)
    provenance = hmr.metadata.protocol_metadata["hydrogen_mass_repartitioning"]

    assert hmr.masses.dtype == np.float64
    assert provenance["input_mass_dtype"] == "float32"
    assert provenance["stored_mass_dtype"] == "float64"
    assert float(np.sum(hmr.masses, dtype=np.float64)) == pytest.approx(
        float(np.sum(prepared.masses, dtype=np.float64)),
        abs=1e-10,
    )


def test_hmr_explicit_subset_records_explicit_selection_policy():
    prepared = _hmr_fixture()

    hmr = apply_hydrogen_mass_repartitioning(prepared, hydrogen_indices=[2])

    provenance = hmr.metadata.protocol_metadata["hydrogen_mass_repartitioning"]
    assert provenance["policy"]["selection"] == "explicit_hydrogen_indices"
    assert provenance["policy"]["hydrogen_indices"] == [2]
    assert provenance["selected_hydrogen_count"] == 1
    assert provenance["heavy_atom_count"] == 1
    assert "selected_hydrogens" not in provenance
    np.testing.assert_allclose(hmr.masses, [9.995, 1.008, 3.024], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.sum(hmr.masses), np.sum(prepared.masses), atol=1e-6)


def test_hmr_rejects_non_floating_mass_dtype():
    prepared = replace(_hmr_fixture(), masses=np.asarray([12, 1, 1], dtype=np.int32))

    with pytest.raises(TypeError, match="floating dtype"):
        apply_hydrogen_mass_repartitioning(prepared)


def test_hmr_rejects_low_precision_dtype_that_loses_total_mass():
    prepared = replace(
        _hmr_fixture(),
        masses=np.asarray([12.011, 1.008, 1.008], dtype=np.float16),
    )

    with pytest.raises(ValueError, match="dtype conversion"):
        apply_hydrogen_mass_repartitioning(prepared, target_hydrogen_mass=5.9396463370412)


def test_hmr_artifact_round_trip_reports_provenance_without_virtual_sites(tmp_path):
    hmr = apply_hydrogen_mass_repartitioning(_hmr_fixture())
    save_prepared_system(hmr, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, _, constraints = build_mlx_system_from_artifact(artifact)

    assert constraints is not None
    np.testing.assert_allclose(np.asarray(system.masses), hmr.masses)
    assert artifact.hmr_state["provenance_available"] is True
    assert artifact.hmr_state["policy"]["virtual_sites_supported"] is False
    assert artifact.hmr_state["selected_hydrogen_count"] == 2
    assert artifact.hmr_state["heavy_atom_count"] == 1
    assert artifact.hmr_state["original_masses_sha256"] == hmr_mass_array_sha256(
        _hmr_fixture().masses
    )
    assert artifact.hmr_state["transformed_masses_sha256"] == hmr_mass_array_sha256(hmr.masses)
    assert "original_masses" not in artifact.hmr_state
    np.testing.assert_allclose(artifact.hmr_original_masses, _hmr_fixture().masses)
    assert artifact.metadata["compatibility_report"]["virtual_sites_present"] is False


def test_hmr_fails_when_required_constraint_is_missing():
    prepared = replace(
        _hmr_fixture(),
        constraints=np.asarray([[0, 1]], dtype=np.int32),
        constraint_distance=np.asarray([1.09], dtype=np.float32),
    )

    with pytest.raises(ValueError, match="missing constraint"):
        apply_hydrogen_mass_repartitioning(prepared)


def test_hmr_rejects_virtual_site_artifacts():
    prepared = _hmr_fixture()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "virtual_sites_present": True,
        },
    )

    with pytest.raises(ValueError, match="virtual-site"):
        apply_hydrogen_mass_repartitioning(replace(prepared, metadata=metadata))


def test_hmr_provenance_must_match_artifact_masses(tmp_path):
    hmr = apply_hydrogen_mass_repartitioning(_hmr_fixture())
    metadata = replace(
        hmr.metadata,
        protocol_metadata={
            "hydrogen_mass_repartitioning": {
                **hmr.metadata.protocol_metadata["hydrogen_mass_repartitioning"],
                "transformed_masses": [7.0, 3.024, 3.024],
            }
        },
    )
    save_prepared_system(replace(hmr, metadata=metadata), tmp_path)

    with pytest.raises(MLXCompatibilityError, match="transformed masses"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_hmr_compact_provenance_detects_tampered_hashes_and_counts(tmp_path):
    hmr = apply_hydrogen_mass_repartitioning(_hmr_fixture())
    base_prov = hmr.metadata.protocol_metadata["hydrogen_mass_repartitioning"]

    bad_transformed = replace(
        hmr,
        metadata=replace(
            hmr.metadata,
            protocol_metadata={
                "hydrogen_mass_repartitioning": {
                    **base_prov,
                    "transformed_masses_sha256": "0" * 64,
                }
            },
        ),
    )
    save_prepared_system(bad_transformed, tmp_path / "bad-transformed")
    with pytest.raises(MLXCompatibilityError, match="transformed masses"):
        load_prepared_mlx_artifact(tmp_path / "bad-transformed", require_production=True)

    bad_original = replace(
        hmr,
        metadata=replace(
            hmr.metadata,
            protocol_metadata={
                "hydrogen_mass_repartitioning": {
                    **base_prov,
                    "original_masses_sha256": "f" * 64,
                }
            },
        ),
    )
    save_prepared_system(bad_original, tmp_path / "bad-original")
    with pytest.raises(MLXCompatibilityError, match="original masses"):
        load_prepared_mlx_artifact(tmp_path / "bad-original", require_production=True)

    bad_count = replace(
        hmr,
        metadata=replace(
            hmr.metadata,
            protocol_metadata={
                "hydrogen_mass_repartitioning": {
                    **base_prov,
                    "selected_hydrogen_count": 1,
                }
            },
        ),
    )
    save_prepared_system(bad_count, tmp_path / "bad-count")
    with pytest.raises(MLXCompatibilityError, match="selected_hydrogen_count"):
        load_prepared_mlx_artifact(tmp_path / "bad-count", require_production=True)


def test_hmr_legacy_inline_provenance_remains_valid_without_npz_array(tmp_path):
    base = _hmr_fixture()
    hmr = apply_hydrogen_mass_repartitioning(base)
    legacy_provenance = {
        "status": "represented_by_masses",
        "policy": {
            "kind": "hydrogen_mass_repartitioning",
            "selection": "all_bonded_hydrogens",
            "target_hydrogen_mass": 3.024,
            "require_constraints": True,
            "virtual_sites_supported": False,
        },
        "original_masses": [float(v) for v in base.masses.tolist()],
        "transformed_masses": [float(v) for v in hmr.masses.tolist()],
        "selected_hydrogens": [
            {"hydrogen_index": 1, "heavy_atom_index": 0},
            {"hydrogen_index": 2, "heavy_atom_index": 0},
        ],
        "total_mass_before": float(np.sum(base.masses, dtype=np.float64)),
        "total_mass_after": float(np.sum(hmr.masses, dtype=np.float64)),
    }
    legacy = replace(
        hmr,
        hmr_original_masses=np.asarray([], dtype=np.float64),
        metadata=replace(
            hmr.metadata,
            protocol_metadata={"hydrogen_mass_repartitioning": legacy_provenance},
        ),
    )
    save_prepared_system(legacy, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    assert artifact.hmr_state["provenance_available"] is True
    assert artifact.hmr_state["original_masses"] == pytest.approx(base.masses.tolist())
    np.testing.assert_allclose(artifact.hmr_original_masses, base.masses)


def test_hmr_large_system_stays_compact_in_json_and_checkpoint(tmp_path):
    from mlx_atomistic.core import as_mx_array
    from mlx_atomistic.io import load_simulation_checkpoint, save_simulation_checkpoint
    from mlx_atomistic.md import SimulationState

    base = _hmr_fixture()
    pair_count = 600
    atom_count = pair_count * 2
    bonds = np.asarray(
        [[2 * pair, 2 * pair + 1] for pair in range(pair_count)],
        dtype=np.int32,
    )
    positions = np.asarray(
        [[float(index), 0.0, 0.0] for index in range(atom_count)],
        dtype=np.float32,
    )
    prepared = replace(
        base,
        metadata=replace(
            base.metadata,
            compatibility_report={
                **base.metadata.compatibility_report,
                "hydrogen_count": pair_count,
            },
        ),
        symbols=np.asarray(["C", "H"] * pair_count, dtype=str),
        atom_names=np.asarray([f"A{index}" for index in range(atom_count)], dtype=str),
        atom_types=np.asarray(["C", "H"] * pair_count, dtype=str),
        residue_names=np.asarray(["LIG"] * atom_count, dtype=str),
        residue_ids=np.arange(atom_count, dtype=np.int32),
        chain_ids=np.asarray(["A"] * atom_count, dtype=str),
        positions=positions,
        velocities=np.zeros((atom_count, 3), dtype=np.float32),
        masses=np.tile(np.asarray([12.011, 1.008], dtype=np.float32), pair_count),
        charges=np.zeros(atom_count, dtype=np.float32),
        sigma=np.ones(atom_count, dtype=np.float32),
        epsilon=np.zeros(atom_count, dtype=np.float32),
        bonds=bonds,
        bond_k=np.full(pair_count, 300.0, dtype=np.float32),
        bond_length=np.full(pair_count, 1.09, dtype=np.float32),
        constraints=bonds,
        constraint_distance=np.full(pair_count, 1.09, dtype=np.float32),
        ligand_mask=np.ones(atom_count, dtype=bool),
        receptor_mask=np.zeros(atom_count, dtype=bool),
        restraint_mask=np.zeros(atom_count, dtype=bool),
        reference_positions=positions.copy(),
    )
    hmr = apply_hydrogen_mass_repartitioning(prepared, target_hydrogen_mass=4.032)
    save_prepared_system(hmr, tmp_path)

    json_bytes = (tmp_path / "prepared_system.json").stat().st_size
    assert json_bytes < 10_000

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    assert artifact.atom_count == atom_count
    assert artifact.hmr_state["selected_hydrogen_count"] == pair_count
    assert artifact.hmr_original_masses.shape == (atom_count,)

    ckpt_path = tmp_path / "checkpoint.npz"
    state = SimulationState(
        positions=as_mx_array(positions),
        velocities=as_mx_array(np.zeros_like(positions)),
        masses=as_mx_array(hmr.masses),
        forces=as_mx_array(np.zeros_like(positions)),
        step=5,
        time=0.02,
    )
    save_simulation_checkpoint(
        ckpt_path,
        state,
        metadata={"hydrogen_mass_repartitioning": artifact.hmr_state},
    )
    with np.load(ckpt_path, allow_pickle=False) as archive:
        metadata_array = archive["metadata_json"]
        assert metadata_array.dtype == np.uint8
        assert metadata_array.nbytes < 15_000

    loaded = load_simulation_checkpoint(ckpt_path)
    assert loaded.hmr_state["selected_hydrogen_count"] == pair_count
    assert loaded.hmr_state["transformed_masses_sha256"] == hmr_mass_array_sha256(hmr.masses)


def test_hmr_4fs_constrained_dynamics_on_alanine_dipeptide(tmp_path):
    from pathlib import Path

    from mlx_atomistic.initialize import thermal_velocities
    from mlx_atomistic.md import (
        LangevinThermostat,
        SimulationConfig,
        simulate_nve,
        simulate_nvt,
    )
    from mlx_atomistic.prep.topology_import import import_amber_prmtop
    from mlx_atomistic.units import (
        BOLTZMANN_CONSTANT_KJ_MOL_K,
        DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
    )

    fixtures = Path(__file__).resolve().parent / "fixtures" / "amber"
    prepared = import_amber_prmtop(
        prmtop_path=fixtures / "alanine-dipeptide-implicit.prmtop",
        coords_path=fixtures / "alanine-dipeptide-implicit.inpcrd",
        implicit_solvent="obc2",
    )
    hmr = apply_hydrogen_mass_repartitioning(prepared, target_hydrogen_mass=3.024)
    save_prepared_system(hmr, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, constraints = build_mlx_system_from_artifact(artifact)
    assert constraints is not None

    hydrogen_mask = np.char.upper(np.asarray(prepared.symbols, dtype=str)) == "H"
    np.testing.assert_allclose(np.asarray(system.masses)[hydrogen_mask], 3.024, rtol=1e-6)
    np.testing.assert_allclose(
        float(np.sum(np.asarray(system.masses, dtype=np.float64))),
        float(np.sum(np.asarray(prepared.masses, dtype=np.float64))),
        atol=1e-5,
    )

    start_positions, init_err = constraints.apply_positions(
        system.positions,
        system.masses,
        system.cell,
    )
    assert float(init_err) <= 1e-4

    start_velocities = thermal_velocities(
        int(start_positions.shape[0]),
        temperature=300.0,
        masses=system.masses,
        seed=17,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        positions=start_positions,
        cell=system.cell,
        constraints=constraints,
        remove_com=True,
    )

    config = SimulationConfig(
        dt=0.004,
        steps=150,
        sample_interval=25,
        diagnostic_interval=10,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=100.0,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )

    nve = simulate_nve(
        start_positions,
        start_velocities,
        masses=system.masses,
        cell=system.cell,
        force_terms=terms,
        constraints=constraints,
        config=config,
    )
    nve_positions = np.asarray(nve.sampled_positions)
    nve_total_energy = np.asarray(nve.total_energy)
    nve_constraint_err = np.asarray(nve.constraint_max_error)
    assert np.all(np.isfinite(nve_positions))
    assert np.all(np.isfinite(nve_total_energy))
    assert float(np.max(nve_constraint_err)) <= 1e-4
    assert float(np.asarray(nve.max_energy_drift)) < 25.0

    nvt = simulate_nvt(
        start_positions,
        start_velocities,
        masses=system.masses,
        cell=system.cell,
        force_terms=terms,
        constraints=constraints,
        config=config,
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=29),
    )
    nvt_positions = np.asarray(nvt.sampled_positions)
    nvt_total_energy = np.asarray(nvt.total_energy)
    nvt_constraint_err = np.asarray(nvt.constraint_max_error)
    nvt_temperature = np.asarray(nvt.temperature)
    assert np.all(np.isfinite(nvt_positions))
    assert np.all(np.isfinite(nvt_total_energy))
    assert float(np.max(nvt_constraint_err)) <= 1e-4
    assert 200.0 < float(np.mean(nvt_temperature)) < 400.0
    assert float(np.max(nvt_temperature)) < 600.0
