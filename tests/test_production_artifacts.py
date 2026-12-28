import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic.artifacts import (
    MLXCompatibilityError,
    PreparedMLXArtifact,
    _runtime_constraints_from_artifact,
    artifact_readiness_report,
    build_mlx_system_from_artifact,
    load_prepared_mlx_artifact,
    validate_mlx_compatibility,
)
from mlx_atomistic.constraints import (
    CompositeConstraints,
    DistanceConstraints,
    SettleWaterConstraints,
    _ShakeClusterConstraints,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.mm import molecule_identity_sha256
from mlx_atomistic.neighbors import NeighborBlocks
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.prep.io import (
    load_prepared_system,
    save_prepared_system,
    synthetic_prepared_system,
)
from mlx_atomistic.topology import Topology


def _production_fixture():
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
            "hydrogens_present": True,
            "hydrogen_count": 1,
            "supported_terms": [
                "harmonic_bond",
                "nonbonded_lj_coulomb",
                "nonbonded_exception",
                "distance_constraint",
            ],
            "required_terms": [
                "harmonic_bond",
                "nonbonded_lj_coulomb",
                "nonbonded_exception",
                "distance_constraint",
            ],
            "unsupported_terms": [],
        },
        parameter_source="production_fixture",
    )
    return replace(
        prepared,
        metadata=metadata,
        symbols=np.asarray(["H", "O"], dtype=str),
        atom_names=np.asarray(["H1", "O1"], dtype=str),
        atom_types=np.asarray(["H", "O"], dtype=str),
        masses=np.asarray([1.008, 15.999], dtype=np.float32),
        constraints=np.asarray([[0, 1]], dtype=np.int32),
        constraint_distance=np.asarray([1.25], dtype=np.float32),
        nonbonded_exception_pairs=np.asarray([[0, 1]], dtype=np.int32),
        nonbonded_exception_charge_product=np.asarray([0.0], dtype=np.float32),
        nonbonded_exception_sigma=np.asarray([0.0], dtype=np.float32),
        nonbonded_exception_epsilon=np.asarray([0.0], dtype=np.float32),
    )


def _rb_production_fixture():
    prepared = synthetic_prepared_system()
    n_atoms = 4
    positions = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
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
            "hydrogens_present": True,
            "hydrogen_count": n_atoms,
            "supported_terms": ["nonbonded_lj_coulomb", "rb_dihedral"],
            "required_terms": ["nonbonded_lj_coulomb", "rb_dihedral"],
            "unsupported_terms": [],
        },
        parameter_source="rb_production_fixture",
    )
    return replace(
        prepared,
        metadata=metadata,
        symbols=np.asarray(["H"] * n_atoms, dtype=str),
        atom_names=np.asarray([f"H{index + 1}" for index in range(n_atoms)], dtype=str),
        atom_types=np.asarray(["H"] * n_atoms, dtype=str),
        residue_names=np.asarray(["LIG"] * n_atoms, dtype=str),
        residue_ids=np.ones((n_atoms,), dtype=np.int32),
        chain_ids=np.asarray(["A"] * n_atoms, dtype=str),
        positions=positions,
        velocities=np.zeros((n_atoms, 3), dtype=np.float32),
        masses=np.full((n_atoms,), 1.008, dtype=np.float32),
        charges=np.zeros((n_atoms,), dtype=np.float32),
        sigma=np.ones((n_atoms,), dtype=np.float32),
        epsilon=np.zeros((n_atoms,), dtype=np.float32),
        bonds=np.empty((0, 2), dtype=np.int32),
        bond_k=np.asarray([], dtype=np.float32),
        bond_length=np.asarray([], dtype=np.float32),
        angles=np.empty((0, 3), dtype=np.int32),
        angle_k=np.asarray([], dtype=np.float32),
        angle_theta=np.asarray([], dtype=np.float32),
        dihedrals=np.empty((0, 4), dtype=np.int32),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.float32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        nonbonded_pairs=np.empty((0, 2), dtype=np.int32),
        ligand_mask=np.ones((n_atoms,), dtype=bool),
        receptor_mask=np.zeros((n_atoms,), dtype=bool),
        restraint_mask=np.zeros((n_atoms,), dtype=bool),
        reference_positions=positions.copy(),
        rb_dihedrals=np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        rb_c0=np.asarray([0.1], dtype=np.float32),
        rb_c1=np.asarray([0.2], dtype=np.float32),
        rb_c2=np.asarray([0.3], dtype=np.float32),
        rb_c3=np.asarray([0.4], dtype=np.float32),
        rb_c4=np.asarray([0.5], dtype=np.float32),
        rb_c5=np.asarray([0.6], dtype=np.float32),
    )


def _amber_import_fixture():
    from mlx_atomistic.prep.topology_import import import_amber_prmtop

    return import_amber_prmtop(
        prmtop_path=Path("tests/fixtures/amber/alanine-dipeptide-implicit.prmtop"),
        coords_path=Path("tests/fixtures/amber/alanine-dipeptide-implicit.inpcrd"),
    )


def _charmm_import_fixture():
    from mlx_atomistic.prep import import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    return import_charmm_psf(
        psf_path=fixture_root / "native-mini.psf",
        params=[fixture_root / "native-mini.prm"],
        coords_path=fixture_root / "native-mini.pdb",
    )


def _gromacs_import_fixture():
    from mlx_atomistic.prep import import_gromacs_top_gro

    fixture_root = Path("tests/fixtures/gromacs")
    return import_gromacs_top_gro(
        top_path=fixture_root / "native-mini.top",
        gro_path=fixture_root / "native-mini.gro",
    )


def _expected_runtime_term_names(prepared):
    names = []
    if np.asarray(prepared.bonds).shape[0]:
        names.append("bond")
    if np.asarray(prepared.angles).shape[0]:
        names.append("angle")
    if np.asarray(prepared.dihedrals).shape[0]:
        names.append("dihedral")
    if np.asarray(prepared.rb_dihedrals).shape[0]:
        names.append("rb_dihedral")
    if np.asarray(prepared.impropers).shape[0]:
        names.append("improper")
    report_terms = set(prepared.metadata.compatibility_report["required_terms_normalized"])
    if "urey_bradley" in report_terms:
        names.append("urey_bradley")
    if "charmm_cmap" in report_terms:
        names.append("charmm_cmap_terms")
    names.append("nonbonded")
    return names


def _expected_array_term_counts(prepared):
    counts = {
        "harmonic_bond": int(np.asarray(prepared.bonds).shape[0]),
        "harmonic_angle": int(np.asarray(prepared.angles).shape[0]),
        "periodic_dihedral": int(np.asarray(prepared.dihedrals).shape[0]),
        "periodic_improper": int(np.asarray(prepared.impropers).shape[0]),
        "rb_dihedral": int(np.asarray(prepared.rb_dihedrals).shape[0]),
        "distance_constraint": int(np.asarray(prepared.constraints).shape[0]),
        "nonbonded_exception": int(np.asarray(prepared.nonbonded_exception_pairs).shape[0]),
        "charmm_cmap": int(np.asarray(prepared.charmm_cmap_terms).shape[0]),
        "urey_bradley": int(np.asarray(prepared.urey_bradley_terms).shape[0]),
        "nbfix_pair_overrides": int(np.asarray(prepared.nbfix_pairs).shape[0])
        + int(np.asarray(prepared.nbfix_type_pairs).shape[0]),
    }
    return {key: value for key, value in counts.items() if value > 0}


def _prepared_arrays(prepared):
    return {
        name: np.asarray(getattr(prepared, name))
        for name in (
            "symbols",
            "atom_names",
            "atom_types",
            "positions",
            "velocities",
            "masses",
            "charges",
            "sigma",
            "epsilon",
            "bonds",
            "bond_k",
            "bond_length",
            "angles",
            "angle_k",
            "angle_theta",
            "dihedrals",
            "dihedral_k",
            "dihedral_periodicity",
            "dihedral_phase",
            "rb_dihedrals",
            "rb_c0",
            "rb_c1",
            "rb_c2",
            "rb_c3",
            "rb_c4",
            "rb_c5",
            "constraints",
            "constraint_distance",
            "impropers",
            "nonbonded_pairs",
            "nonbonded_exception_pairs",
            "nonbonded_exception_charge_product",
            "nonbonded_exception_sigma",
            "nonbonded_exception_epsilon",
            "charmm_cmap_terms",
            "charmm_cmap_grid_indices",
            "charmm_cmap_grids",
            "urey_bradley_terms",
            "urey_bradley_k",
            "urey_bradley_distance",
            "nbfix_pairs",
            "nbfix_sigma",
            "nbfix_epsilon",
            "nbfix_type_pairs",
            "nbfix_type_sigma",
            "nbfix_type_epsilon",
        )
    }


def test_core_artifact_loader_rejects_non_production_when_required(tmp_path):
    save_prepared_system(synthetic_prepared_system(), tmp_path)

    with pytest.raises(MLXCompatibilityError, match="not marked as a production"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_pair_restricted_demo_term_validates_without_production_requirement(tmp_path):
    prepared = synthetic_prepared_system()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            "production_force_field": False,
            "supported_terms": ["harmonic_bond", "pair_restricted_lj_coulomb"],
            "unsupported_terms": [],
        },
    )
    prepared = replace(
        prepared,
        metadata=metadata,
        nonbonded_pairs=np.asarray([[0, 1]], dtype=np.int32),
    )
    save_prepared_system(prepared, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=False)
    system, terms, constraints = build_mlx_system_from_artifact(artifact)

    assert system.atom_count == prepared.atom_count
    assert [term.name for term in terms] == ["bond", "pair_restricted_nonbonded"]
    assert constraints is None
    with pytest.raises(MLXCompatibilityError, match="not marked as a production"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_pair_restricted_artifact_skips_full_pair_materialization_and_preserves_physics(
    tmp_path, monkeypatch
):
    from dataclasses import asdict

    import mlx.core as mx

    from mlx_atomistic.prep import replicas as batched
    from mlx_atomistic.prep.runner import _artifact_from_prepared_system
    from mlx_atomistic.topology import Topology
    from mlx_atomistic.units import MDUnitSystem

    base = synthetic_prepared_system()
    n_atoms = 6
    positions = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.3, 0.0, 0.0],
            [2.6, 0.4, 0.0],
            [3.8, 0.1, 0.3],
            [0.0, 3.2, 0.0],
            [2.1, 3.2, 0.0],
        ],
        dtype=np.float32,
    )
    metadata = replace(
        base.metadata,
        compatibility_report={
            "production_force_field": False,
            "supported_terms": [
                "harmonic_bond",
                "periodic_dihedral",
                "nonbonded_exception",
                "pair_restricted_lj_coulomb",
            ],
            "unsupported_terms": [],
        },
        protocol_metadata={"nonbonded": {"cutoff": 6.0}},
    )
    # Listed pairs include bonded (0, 1), 1-4 (0, 3), exception (4, 5), and ordinary (0, 4).
    prepared = replace(
        base,
        metadata=metadata,
        symbols=np.asarray(["C", "C", "C", "O", "N", "O"], dtype=str),
        atom_names=np.asarray(["C1", "C2", "C3", "O4", "N5", "O6"], dtype=str),
        atom_types=np.asarray(["C", "C", "C", "O", "N", "O"], dtype=str),
        residue_names=np.asarray(["LIG"] * n_atoms, dtype=str),
        residue_ids=np.ones(n_atoms, dtype=np.int32),
        chain_ids=np.asarray(["A"] * n_atoms, dtype=str),
        positions=positions,
        velocities=np.zeros_like(positions),
        masses=np.full(n_atoms, 12.0, dtype=np.float32),
        charges=np.asarray([0.3, -0.1, 0.1, -0.3, 0.4, -0.4], dtype=np.float32),
        sigma=np.asarray([3.2, 3.2, 3.2, 3.0, 3.1, 3.0], dtype=np.float32),
        epsilon=np.asarray([0.2, 0.2, 0.2, 0.3, 0.25, 0.3], dtype=np.float32),
        bonds=np.asarray([[0, 1], [1, 2], [2, 3]], dtype=np.int32),
        bond_k=np.asarray([100.0, 100.0, 100.0], dtype=np.float32),
        bond_length=np.asarray([1.3, 1.35, 1.25], dtype=np.float32),
        dihedrals=np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        dihedral_k=np.asarray([1.5], dtype=np.float32),
        dihedral_periodicity=np.asarray([2.0], dtype=np.float32),
        dihedral_phase=np.asarray([0.0], dtype=np.float32),
        nonbonded_pairs=np.asarray([[0, 1], [0, 3], [4, 5], [0, 4]], dtype=np.int32),
        nonbonded_exception_pairs=np.asarray([[4, 5]], dtype=np.int32),
        nonbonded_exception_charge_product=np.asarray([-0.08], dtype=np.float32),
        nonbonded_exception_sigma=np.asarray([2.9], dtype=np.float32),
        nonbonded_exception_epsilon=np.asarray([0.15], dtype=np.float32),
        cell_lengths=np.asarray([20.0, 20.0, 20.0], dtype=np.float32),
        ligand_mask=np.ones(n_atoms, dtype=bool),
        receptor_mask=np.zeros(n_atoms, dtype=bool),
        restraint_mask=np.zeros(n_atoms, dtype=bool),
        reference_positions=positions.copy(),
    )
    artifact = _artifact_from_prepared_system(prepared, require_production=False)

    # Build an unrestricted eager reference before guarding _materialize_nonbonded_pairs.
    eager_topology = Topology.from_sequences(
        n_atoms=n_atoms,
        bonds=prepared.bonds,
        dihedrals=prepared.dihedrals,
        partial_charges=prepared.charges,
        nonbonded_exception_pairs=prepared.nonbonded_exception_pairs,
        exclude_bonds=True,
        nonbonded_cutoff=6.0,
        eager_nonbonded_pair_limit=2_000_000,
    )
    assert eager_topology._nonbonded_pairs is not None

    monkeypatch.setattr(
        Topology,
        "_materialize_nonbonded_pairs",
        lambda *args, **kwargs: pytest.fail("full pair table materialized on restricted route"),
    )
    system, terms, _ = build_mlx_system_from_artifact(artifact)
    assert system.topology._nonbonded_pairs is None
    assert system.topology.one_four_set == frozenset({(0, 3)})
    assert {(0, 1), (1, 2), (2, 3), (4, 5)} <= system.topology.exclusion_set

    restricted = next(term for term in terms if term.name == "pair_restricted_nonbonded")
    assert restricted.potential.topology._nonbonded_pairs is None

    pos_mx = mx.array(positions)
    energy, forces = restricted.energy_forces(pos_mx, cell=system.cell)
    components = restricted.component_energies(pos_mx, cell=system.cell)

    ref_potential = replace(restricted.potential, topology=eager_topology)
    ref_energy, ref_forces = ref_potential.energy_forces(
        pos_mx,
        cell=system.cell,
        pairs=mx.array(prepared.nonbonded_pairs, dtype=mx.int32),
    )
    ref_components = ref_potential.component_energies(
        pos_mx,
        cell=system.cell,
        pairs=mx.array(prepared.nonbonded_pairs, dtype=mx.int32),
    )
    np.testing.assert_allclose(np.asarray(energy), np.asarray(ref_energy), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(forces), np.asarray(ref_forces), rtol=1e-6, atol=1e-6)
    for key in ("lj", "coulomb"):
        np.testing.assert_allclose(
            np.asarray(components[key]),
            np.asarray(ref_components[key]),
            rtol=1e-6,
            atol=1e-6,
        )

    # Also verify non-unit 1-4 scaling on (0, 3) without materializing full pairs.
    scaled_restricted = replace(
        restricted,
        potential=replace(
            restricted.potential,
            lj_one_four_scale=0.5,
            coulomb_one_four_scale=0.25,
        ),
    )
    scaled_ref = replace(
        ref_potential,
        lj_one_four_scale=0.5,
        coulomb_one_four_scale=0.25,
    )
    s_energy, s_forces = scaled_restricted.energy_forces(pos_mx, cell=system.cell)
    sr_energy, sr_forces = scaled_ref.energy_forces(
        pos_mx,
        cell=system.cell,
        pairs=mx.array(prepared.nonbonded_pairs, dtype=mx.int32),
    )
    assert not np.isclose(float(np.asarray(s_energy)), float(np.asarray(energy)))
    np.testing.assert_allclose(np.asarray(s_energy), np.asarray(sr_energy), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(s_forces), np.asarray(sr_forces), rtol=1e-6, atol=1e-6)

    # Batched replica runner also avoids _materialize_nonbonded_pairs on restricted input.
    monkeypatch.setattr(
        batched,
        "validate_complete_solvated_ligand_receptor_system",
        lambda _: None,
    )
    physical_prepared = replace(
        prepared,
        metadata=replace(prepared.metadata, units=asdict(MDUnitSystem())),
    )
    batched.run_ligand_receptor_replicas(
        physical_prepared,
        replicas=2,
        steps=1,
        equilibration_steps=0,
        minimize_steps=0,
    )

    # A fully excluded two-atom system also avoids _materialize_nonbonded_pairs.
    save_prepared_system(
        replace(
            base,
            metadata=replace(
                base.metadata,
                compatibility_report={
                    "production_force_field": False,
                    "supported_terms": ["harmonic_bond", "pair_restricted_lj_coulomb"],
                    "unsupported_terms": [],
                },
            ),
            nonbonded_pairs=np.asarray([[0, 1]], dtype=np.int32),
        ),
        tmp_path,
    )
    two_atom = load_prepared_mlx_artifact(tmp_path, require_production=False)
    build_mlx_system_from_artifact(two_atom)


def test_core_artifact_loader_builds_production_system_terms_and_constraints(tmp_path):
    molecule_ids = np.asarray([0, 0], dtype=np.int32)
    fixture = _production_fixture()
    prepared = replace(
        fixture,
        metadata=replace(
            fixture.metadata,
            selections={
                **fixture.metadata.selections,
                "molecule_count": 1,
                "molecule_identity_sha256": molecule_identity_sha256(
                    molecule_ids,
                    atom_count=2,
                ),
            },
        ),
        molecule_ids=molecule_ids,
    )
    save_prepared_system(prepared, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, constraints = build_mlx_system_from_artifact(artifact)

    assert system.atom_count == prepared.atom_count
    assert [term.name for term in terms] == ["bond", "nonbonded"]
    assert constraints is not None
    assert constraints.pairs.shape[0] == 1
    np.testing.assert_array_equal(artifact.molecule_ids, [0, 0])
    np.testing.assert_array_equal(system.molecule_ids, [0, 0])
    assert artifact.molecule_identity_sha256 is not None
    assert system.molecule_count == 1

    _, _, tuned_constraints = build_mlx_system_from_artifact(
        artifact,
        constraint_max_iterations=4,
    )
    assert tuned_constraints is not None
    assert tuned_constraints.max_iterations == 4


def test_artifact_constraints_partition_rigid_waters_from_residual_bonds():
    arrays = {
        "symbols": np.asarray(["O", "H", "H", "C", "H"], dtype=str),
        "water_mask": np.asarray([True, True, True, False, False]),
        "molecule_ids": np.asarray([0, 0, 0, 1, 1], dtype=np.int32),
    }
    pairs = np.asarray(
        [[0, 1], [0, 2], [1, 2], [3, 4]],
        dtype=np.int32,
    )
    distances = np.asarray([0.9572, 0.9572, 1.5139, 1.09], dtype=np.float32)

    constraints = _runtime_constraints_from_artifact(
        arrays,
        pairs,
        distances,
        system_atom_count=5,
        max_iterations=40,
    )

    assert isinstance(constraints, CompositeConstraints)
    settle, remaining = constraints.constraints
    assert isinstance(settle, SettleWaterConstraints)
    assert isinstance(remaining, DistanceConstraints)
    np.testing.assert_array_equal(np.asarray(settle.waters), [[0, 1, 2]])
    np.testing.assert_array_equal(np.asarray(remaining.pairs), [[3, 4]])
    assert remaining.max_iterations == 8


def test_artifact_constraints_recover_rigid_waters_without_molecule_ids():
    arrays = {
        "symbols": np.asarray(["O", "H", "H", "C", "H"], dtype=str),
        "water_mask": np.asarray([True, True, True, False, False]),
        "masses": np.asarray([16.0, 1.0, 1.0, 12.0, 1.0], dtype=np.float32),
    }
    pairs = np.asarray(
        [[0, 1], [0, 2], [1, 2], [3, 4]],
        dtype=np.int32,
    )
    distances = np.asarray([0.9572, 0.9572, 1.5139, 1.09], dtype=np.float32)

    constraints = _runtime_constraints_from_artifact(
        arrays,
        pairs,
        distances,
        system_atom_count=5,
        max_iterations=40,
    )

    assert isinstance(constraints, CompositeConstraints)
    settle, remaining = constraints.constraints
    assert isinstance(settle, SettleWaterConstraints)
    assert isinstance(remaining, _ShakeClusterConstraints)
    np.testing.assert_array_equal(np.asarray(settle.waters), [[0, 1, 2]])
    np.testing.assert_array_equal(np.asarray(remaining.pairs), [[3, 4]])


def test_artifact_constraints_fail_closed_on_ambiguous_water_graph():
    arrays = {
        "symbols": np.asarray(["O", "H", "H", "C"], dtype=str),
        "water_mask": np.asarray([True, True, True, False]),
    }
    pairs = np.asarray(
        [[0, 1], [0, 2], [1, 2], [2, 3]],
        dtype=np.int32,
    )
    distances = np.asarray([0.9572, 0.9572, 1.5139, 1.0], dtype=np.float32)

    constraints = _runtime_constraints_from_artifact(
        arrays,
        pairs,
        distances,
        system_atom_count=4,
        max_iterations=40,
    )

    assert isinstance(constraints, DistanceConstraints)
    assert constraints.max_iterations == 40
    np.testing.assert_array_equal(np.asarray(constraints.pairs), pairs)


def test_artifact_constraints_partition_disjoint_star_clusters_after_settle():
    arrays = {
        "symbols": np.asarray(
            ["O", "H", "H", "C", "H", "H", "N", "H"],
            dtype=str,
        ),
        "water_mask": np.asarray(
            [True, True, True, False, False, False, False, False],
            dtype=bool,
        ),
        "molecule_ids": np.asarray([0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int32),
        "masses": np.asarray(
            [16.0, 1.0, 1.0, 12.0, 1.0, 1.0, 14.0, 1.0],
            dtype=np.float32,
        ),
    }
    pairs = np.asarray(
        [[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [6, 7]],
        dtype=np.int32,
    )
    distances = np.asarray(
        [0.9572, 0.9572, 1.5139, 1.09, 1.09, 1.01],
        dtype=np.float32,
    )

    constraints = _runtime_constraints_from_artifact(
        arrays,
        pairs,
        distances,
        system_atom_count=8,
        max_iterations=40,
    )

    assert isinstance(constraints, CompositeConstraints)
    settle, shake = constraints.constraints
    assert isinstance(settle, SettleWaterConstraints)
    assert isinstance(shake, _ShakeClusterConstraints)
    assert not constraints._requires_iteration
    np.testing.assert_array_equal(
        np.asarray(shake.cluster_atoms),
        [[3, 4, 5, -1], [6, 7, -1, -1]],
    )
    np.testing.assert_array_equal(np.asarray(shake.peripheral_counts), [2, 1])
    np.testing.assert_allclose(np.asarray(shake.distances), [1.09, 1.01])


def test_artifact_constraints_fail_closed_when_water_topology_is_incomplete():
    arrays = {
        "symbols": np.asarray(["O", "H", "H", "C", "H"], dtype=str),
        "water_mask": np.asarray([True, True, True, False, False]),
        "molecule_ids": np.asarray([0, 0, 0, 1, 1], dtype=np.int32),
    }
    pairs = np.asarray([[0, 1], [0, 2], [3, 4]], dtype=np.int32)
    distances = np.asarray([0.9572, 0.9572, 1.09], dtype=np.float32)

    constraints = _runtime_constraints_from_artifact(
        arrays,
        pairs,
        distances,
        system_atom_count=5,
        max_iterations=40,
    )

    assert isinstance(constraints, DistanceConstraints)
    assert constraints.max_iterations == 40
    np.testing.assert_array_equal(np.asarray(constraints.pairs), pairs)


def test_legacy_artifact_without_molecule_ids_remains_readable(tmp_path):
    prepared = _production_fixture()
    save_prepared_system(prepared, tmp_path)
    npz_path = tmp_path / "prepared_system.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {
            name: np.asarray(data[name])
            for name in data.files
            if name != "molecule_ids"
        }
    np.savez_compressed(npz_path, **arrays)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, _, _ = build_mlx_system_from_artifact(artifact)

    assert artifact.molecule_ids.size == 0
    assert artifact.molecule_identity_sha256 is None
    assert system.molecule_ids is None
    assert system.molecule_count is None


def test_artifact_rejects_molecule_membership_that_disagrees_with_metadata(tmp_path):
    molecule_ids = np.asarray([0, 0], dtype=np.int32)
    fixture = _production_fixture()
    prepared = replace(
        fixture,
        metadata=replace(
            fixture.metadata,
            selections={
                **fixture.metadata.selections,
                "molecule_count": 1,
                "molecule_identity_sha256": molecule_identity_sha256(
                    molecule_ids,
                    atom_count=2,
                ),
            },
        ),
        molecule_ids=molecule_ids,
    )
    save_prepared_system(prepared, tmp_path)
    npz_path = tmp_path / "prepared_system.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name]) for name in data.files}
    arrays["molecule_ids"] = np.asarray([0, 1], dtype=np.int32)
    np.savez_compressed(npz_path, **arrays)

    with pytest.raises(ValueError, match="molecule_count metadata"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_rb_artifact_round_trips_and_builds_runtime_term(tmp_path):
    prepared = _rb_production_fixture()
    save_prepared_system(prepared, tmp_path)

    loaded = load_prepared_system(tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, constraints = build_mlx_system_from_artifact(artifact)

    assert constraints is None
    np.testing.assert_array_equal(loaded.rb_dihedrals, prepared.rb_dihedrals)
    np.testing.assert_allclose(loaded.rb_c5, prepared.rb_c5)
    assert "rb_dihedral" in artifact.metadata["compatibility_report"]["required_terms"]
    assert [term.name for term in terms] == ["rb_dihedral", "nonbonded"]
    assert [0, 3] in np.asarray(system.topology.one_four_pairs).tolist()
    rb_term = terms[0]
    energy, forces = rb_term.energy_forces(system.positions, system.cell)
    assert np.isfinite(float(np.asarray(energy)))
    assert np.all(np.isfinite(np.asarray(forces)))


@pytest.mark.parametrize(
    ("format_name", "prepared_factory", "parser_name"),
    [
        ("amber", _amber_import_fixture, "native_amber_prmtop"),
        ("charmm", _charmm_import_fixture, "native_charmm_psf"),
        ("gromacs", _gromacs_import_fixture, "native_gromacs_top_gro"),
    ],
)
def test_cross_format_artifact_reports_normalized_compatibility_metadata(
    tmp_path,
    format_name,
    prepared_factory,
    parser_name,
):
    prepared = prepared_factory()
    artifact_dir = tmp_path / format_name
    save_prepared_system(prepared, artifact_dir)

    reloaded = load_prepared_system(artifact_dir)
    artifact = load_prepared_mlx_artifact(artifact_dir, require_production=True)

    expected_counts = _expected_array_term_counts(prepared)
    for report in (
        reloaded.metadata.compatibility_report,
        artifact.metadata["compatibility_report"],
    ):
        normalized_required = set(report["required_terms_normalized"])
        assert set(report["supported_terms_normalized"]) <= normalized_required
        assert report["unsupported_terms_normalized"] == []
        assert report["rejected_terms_normalized"] == []
        assert report["blockers"] == []
        assert report["parser_provenance"]["parser"] == parser_name
        for term_name, count in expected_counts.items():
            assert report["term_counts_normalized"][term_name] == count
            assert report["array_term_counts"][term_name] == count

    np.testing.assert_array_equal(
        artifact.arrays["nonbonded_exception_pairs"],
        prepared.nonbonded_exception_pairs,
    )
    np.testing.assert_array_equal(artifact.arrays["constraints"], prepared.constraints)


@pytest.mark.parametrize(
    ("format_name", "prepared_factory"),
    [
        ("amber", _amber_import_fixture),
        ("charmm", _charmm_import_fixture),
        ("gromacs", _gromacs_import_fixture),
    ],
)
def test_cross_format_artifact_builds_expected_runtime_terms(
    tmp_path,
    format_name,
    prepared_factory,
):
    prepared = prepared_factory()
    artifact_dir = tmp_path / format_name
    save_prepared_system(prepared, artifact_dir)

    artifact = load_prepared_mlx_artifact(artifact_dir, require_production=True)
    _, terms, constraints = build_mlx_system_from_artifact(artifact)

    assert [term.name for term in terms] == _expected_runtime_term_names(prepared)
    assert (constraints is not None) == (prepared.constraints.shape[0] > 0)


def test_large_artifact_build_defers_dense_topology_pairs(tmp_path):
    n_atoms = 2100
    arrays = {
        "symbols": np.asarray(["H"] * n_atoms, dtype=str),
        "atom_names": np.asarray([f"H{index}" for index in range(n_atoms)], dtype=str),
        "atom_types": np.asarray(["H"] * n_atoms, dtype=str),
        "positions": np.zeros((n_atoms, 3), dtype=np.float32),
        "velocities": np.zeros((n_atoms, 3), dtype=np.float32),
        "masses": np.ones(n_atoms, dtype=np.float32),
        "charges": np.zeros(n_atoms, dtype=np.float32),
        "sigma": np.ones(n_atoms, dtype=np.float32),
        "epsilon": np.zeros(n_atoms, dtype=np.float32),
        "bonds": np.asarray([[0, 1]], dtype=np.int32),
        "bond_k": np.asarray([1.0], dtype=np.float32),
        "bond_length": np.asarray([1.0], dtype=np.float32),
        "angles": np.empty((0, 3), dtype=np.int32),
        "angle_k": np.asarray([], dtype=np.float32),
        "angle_theta": np.asarray([], dtype=np.float32),
        "dihedrals": np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        "dihedral_k": np.asarray([0.0], dtype=np.float32),
        "dihedral_periodicity": np.asarray([1.0], dtype=np.float32),
        "dihedral_phase": np.asarray([0.0], dtype=np.float32),
        "nonbonded_exception_pairs": np.asarray([[2, 3]], dtype=np.int32),
        "nonbonded_exception_charge_product": np.asarray([0.0], dtype=np.float32),
        "nonbonded_exception_sigma": np.asarray([0.0], dtype=np.float32),
        "nonbonded_exception_epsilon": np.asarray([0.0], dtype=np.float32),
    }
    metadata = {
        "nonbonded_cutoff": 10.0,
        "compatibility_report": {
            "production_force_field": True,
            "supported_terms": [
                "harmonic_bond",
                "periodic_dihedral",
                "nonbonded_lj_coulomb",
                "nonbonded_exception",
            ],
            "required_terms": [
                "harmonic_bond",
                "periodic_dihedral",
                "nonbonded_lj_coulomb",
                "nonbonded_exception",
            ],
            "unsupported_terms": [],
        },
    }
    artifact = PreparedMLXArtifact(tmp_path, metadata, arrays, unit_system=None)

    system, terms, constraints = build_mlx_system_from_artifact(artifact)

    assert constraints is None
    assert system.topology.nonbonded_pair_policy == "lazy"
    assert system.topology._nonbonded_pairs is None
    assert system.topology.nonbonded_build_report == {
        "pair_policy": "lazy",
        "atom_count": n_atoms,
        "cutoff": 10.0,
        "exclusions": 2,
        "exceptions": 1,
        "one_four_pairs": 1,
        "nonbonded_pairs": n_atoms * (n_atoms - 1) // 2 - 2,
    }
    nonbonded = terms[-1]
    pairs_backend = replace(nonbonded, backend="mlx_pairs")
    with pytest.raises(
        ValueError,
        match="lazy topology requires a runtime nonbonded pair provider",
    ):
        pairs_backend.energy_forces(system.positions, cell=system.cell)
    assert system.topology._nonbonded_pairs is None


def test_compatibility_report_fails_closed_for_unsupported_terms():
    metadata = _production_fixture().metadata.to_json_dict()
    metadata["compatibility_report"]["unsupported_terms"] = ["PME"]

    with pytest.raises(MLXCompatibilityError, match="unsupported force-field terms"):
        validate_mlx_compatibility(metadata, require_production=True)


def test_artifact_electrostatics_modes_are_validated():
    metadata = _production_fixture().metadata.to_json_dict()
    metadata["compatibility_report"]["electrostatics_model"] = "ewald_reference"

    unit_system = validate_mlx_compatibility(metadata, require_production=True)

    assert unit_system is not None

    metadata["compatibility_report"]["electrostatics_model"] = "pme"
    with pytest.raises(MLXCompatibilityError, match="pme_config"):
        validate_mlx_compatibility(metadata, require_production=True)

    metadata["pme_config"] = {
        "mesh_shape": [8, 8, 8],
        "alpha": 0.35,
        "real_cutoff": 5.0,
        "assignment_order": 2,
        "charge_tolerance": 1e-5,
    }
    assert validate_mlx_compatibility(metadata, require_production=True) is not None

    for assignment_order in (4, 5):
        metadata["pme_config"] = {
            **metadata["pme_config"],
            "assignment_order": assignment_order,
        }
        assert validate_mlx_compatibility(metadata, require_production=True) is not None

    for assignment_order in (3, 2.5):
        metadata["pme_config"] = {
            **metadata["pme_config"],
            "assignment_order": assignment_order,
        }
        with pytest.raises(MLXCompatibilityError, match="pme_assignment_order"):
            validate_mlx_compatibility(metadata, require_production=True)

    metadata["compatibility_report"]["electrostatics_model"] = "reaction_field"
    with pytest.raises(MLXCompatibilityError, match="unknown electrostatics mode"):
        validate_mlx_compatibility(metadata, require_production=True)


@pytest.mark.parametrize(
    ("metadata", "reason"),
    [
        ({"electrostatics_model": "reaction_field"}, "reaction_field"),
        ({"compatibility_report": {"physical_units": True}}, "units must define"),
    ],
)
def test_artifact_readiness_reports_invalid_metadata_as_blocked(metadata, reason):
    report = artifact_readiness_report(metadata)

    assert report.status == "blocked"
    assert reason in report.blockers[0]
    json.dumps(report.to_dict(), allow_nan=False)


def test_artifact_readiness_accepts_partial_inputs():
    metadata = _production_fixture().metadata.to_json_dict()
    for arrays in (None, {}, {"bonds": np.asarray([[0.0, 1.0]])}):
        report = artifact_readiness_report(metadata, arrays=arrays, require_production=True)

        assert report.status == "ready"
        assert report.metadata["electrostatics_model"] == "cutoff"


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf, False, True, None, "invalid"])
@pytest.mark.parametrize("nested", [False, True])
def test_artifact_rejects_invalid_cutoff_before_build(tmp_path, value, nested):
    prepared = _production_fixture()
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path)
    metadata = dict(artifact.metadata)
    metadata["protocol_metadata"] = {"nonbonded": {"cutoff": value if nested else 8.5}}
    if not nested:
        metadata["nonbonded_cutoff"] = value
    (tmp_path / "prepared_system.json").write_text(json.dumps(metadata))

    report = artifact_readiness_report(metadata)
    assert report.status == "blocked"
    assert "cutoff" in report.blockers[0]
    with pytest.raises(MLXCompatibilityError, match="cutoff"):
        load_prepared_mlx_artifact(tmp_path)
    with pytest.raises(MLXCompatibilityError, match="cutoff"):
        build_mlx_system_from_artifact(replace(artifact, metadata=metadata))


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, 10.0),
        ({"protocol_metadata": {"nonbonded": {"cutoff": 8.5}}}, 8.5),
        (
            {
                "nonbonded_cutoff": 9.0,
                "protocol_metadata": {"nonbonded": {"cutoff": 8.5}},
            },
            9.0,
        ),
    ],
)
def test_artifact_cutoff_default_and_precedence(tmp_path, overrides, expected):
    save_prepared_system(_production_fixture(), tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path)

    system, terms, _ = build_mlx_system_from_artifact(
        replace(artifact, metadata=artifact.metadata | overrides)
    )

    assert system.topology.nonbonded_cutoff == expected
    assert terms[-1].cutoff == expected


# The sheared cell has edges of at least 12 but a smallest height of only 10.73.
@pytest.mark.parametrize(
    "matrix",
    [np.diag([12.0, 14.0, 16.0]), [[12.0, 0.0, 0.0], [6.0, 12.0, 0.0], [0.0, 0.0, 12.0]]],
    ids=["orthorhombic", "sheared"],
)
@pytest.mark.parametrize(("factor", "allowed"), [(1 - 1e-6, True), (1.0, False), (1.05, False)])
def test_production_direct_cutoff_needs_only_nearest_images(matrix, factor, allowed):
    from mlx_atomistic.prep.runner import _production_neighbor_manager, build_mlx_simulation_bundle

    cell = Cell(np.asarray(matrix, dtype=np.float32))
    cutoff = factor * 0.5 * float(np.min(np.asarray(cell.perpendicular_heights, dtype=np.float64)))
    assert cutoff < 6.0 or factor >= 1.0
    fixture = _production_fixture()
    prepared = replace(
        fixture,
        metadata=replace(
            fixture.metadata, protocol_metadata={"nonbonded": {"cutoff": cutoff}}
        ),
        cell_lengths=np.asarray(cell.lengths),
        cell_matrix=np.asarray(cell.matrix),
    )
    topology = Topology.from_sequences(n_atoms=4, eager_nonbonded_pair_limit=0)
    term = SimpleNamespace(topology=topology, cutoff=cutoff, electrostatics="cutoff")

    def current_cell_manager():
        # A restored run can have a smaller cell than its artifact.
        return _production_neighbor_manager(
            SimpleNamespace(cell=cell), (term,), require_production=True, neighbor_skin=2.0
        )

    if allowed:
        bundle = build_mlx_simulation_bundle(prepared, require_production=True)
        assert bundle.force_terms[-1].cutoff == cutoff
        # Skin extends the search but not the interaction, so it does not count here.
        assert current_cell_manager().cutoff == cutoff
    else:
        with pytest.raises(MLXCompatibilityError, match="half the minimum perpendicular"):
            build_mlx_simulation_bundle(prepared, require_production=True)
        with pytest.raises(ValueError, match="half the minimum perpendicular"):
            current_cell_manager()
    # Exploratory systems keep their declared cutoff.
    assert build_mlx_simulation_bundle(prepared).force_terms[-1].cutoff == cutoff


def _compressible_production_system(cutoff):
    fixture = _production_fixture()
    positions = np.asarray([[1.0, 1.0, 1.0], [2.25, 1.0, 1.0]], dtype=np.float32)
    return replace(
        fixture,
        metadata=replace(
            fixture.metadata, protocol_metadata={"nonbonded": {"cutoff": cutoff}}
        ),
        positions=positions,
        reference_positions=positions.copy(),
        velocities=np.zeros_like(positions),
        cell_lengths=np.full(3, 12.0, dtype=np.float32),
        molecule_ids=np.zeros(2, dtype=np.int32),
    )


def _compress(prepared, route, *, production):
    """Run twelve volume moves under a pressure that favors contraction."""

    from mlx_atomistic.prep import simulation_from_prepared
    from mlx_atomistic.prep.runner import run_mlx

    settings = {
        "dt": 1e-4,
        "temperature": 300.0,
        "pressure_atm": 2e6,
        "barostat_interval": 1,
        "require_production": production,
    }
    if route == "session":
        session = simulation_from_prepared(prepared, ensemble="npt", **settings)
        session.run(12)
        return session._carry.last_result
    return run_mlx(
        prepared,
        steps=12,
        sample_interval=12,
        restraint_k=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        protocol_overrides={
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": "monte_carlo",
            "npt_barostat": True,
        },
        **settings,
    )


@pytest.mark.parametrize("route", ["session", "run_mlx"])
def test_production_volume_moves_keep_only_nearest_images(route):
    cutoff = 5.95
    result = _compress(_compressible_production_system(cutoff), route, production=True)
    side = float(np.min(np.asarray(result.final_cell.lengths)))
    history = result.barostat_metadata["proposal_history"]
    assert len(history) == result.barostat_attempts == 12
    assert result.barostat_accepted == sum(bool(move["accepted"]) for move in history)
    # The cell contracts up to the limit. Moves past it are rejected without an energy.
    assert 0.5 * side > cutoff and side < 12.0
    outside = [move for move in history if move["delta_energy"] is None]
    assert outside
    for move in outside:
        assert not move["accepted"] and move["log_uniform_draw"] is None

    # Exploratory runs keep their cutoff in any cell.
    exploratory = _compress(_compressible_production_system(cutoff), route, production=False)
    assert 0.5 * float(np.min(np.asarray(exploratory.final_cell.lengths))) < cutoff


@pytest.mark.parametrize("route", ["session", "run_mlx"])
def test_production_volume_moves_away_from_the_limit_are_unchanged(route):
    runs = [
        _compress(_compressible_production_system(4.0), route, production=production)
        for production in (True, False)
    ]
    guarded, plain = runs
    assert guarded.barostat_metadata["proposal_history"] == plain.barostat_metadata[
        "proposal_history"
    ]
    np.testing.assert_array_equal(guarded.final_cell.matrix, plain.final_cell.matrix)
    np.testing.assert_array_equal(guarded.final_state.positions, plain.final_state.positions)


def test_production_cell_rescaling_stops_at_the_direct_cutoff_limit():
    from mlx_atomistic.md import CRescaleBarostat, LangevinThermostat, simulate_npt
    from mlx_atomistic.prep.runner import build_mlx_simulation_bundle
    from mlx_atomistic.simulation import Simulation

    barostat = CRescaleBarostat(
        pressure=1e4, temperature=300.0, tau_p=0.01, compressibility=1e-4, interval=1, seed=3
    )
    thermostat = LangevinThermostat(temperature=300.0, friction=1.0, seed=3)

    def run(production):
        bundle = build_mlx_simulation_bundle(
            _compressible_production_system(5.95), require_production=production
        )
        system = bundle.system
        return simulate_npt(
            system.positions,
            np.zeros((2, 3), dtype=np.float32),
            masses=system.masses,
            cell=system.cell,
            force_terms=bundle.force_terms,
            constraints=bundle.constraints,
            molecule_ids=system.molecule_ids,
            config=bundle.simulation_config(dt=1e-4, steps=40, pressure_diagnostics=False),
            thermostat=thermostat,
            barostat=barostat,
        )

    # A continuous update has no rejection, so the run stops instead.
    with pytest.raises(ValueError, match="production direct cutoff"):
        run(True)
    assert 0.5 * float(np.min(np.asarray(run(False).final_cell.lengths))) < 5.95

    # A session cannot expose or save the unfinished segment.
    bundle = build_mlx_simulation_bundle(
        _compressible_production_system(5.95), require_production=True
    )
    session = Simulation(
        bundle.system.positions,
        np.zeros((2, 3), dtype=np.float32),
        masses=bundle.system.masses,
        cell=bundle.system.cell,
        force_terms=bundle.force_terms,
        constraints=bundle.constraints,
        molecule_ids=bundle.system.molecule_ids,
        unit_system=bundle.unit_system,
        dt=1e-4,
        thermostat=thermostat,
        barostat=barostat,
    )
    with pytest.raises(ValueError, match="production direct cutoff"):
        session.run(40)
    for publish in (session.checkpoint, lambda: session.state, lambda: session.run(1)):
        with pytest.raises(RuntimeError):
            publish()


def test_artifact_required_pme_term_requires_config():
    metadata = _production_fixture().metadata.to_json_dict()
    metadata["compatibility_report"]["required_terms"] = [
        "nonbonded_lj_coulomb",
        "pme_ewald_periodic_electrostatics",
    ]

    with pytest.raises(MLXCompatibilityError, match="pme_config"):
        validate_mlx_compatibility(metadata, require_production=True)


def test_virtual_site_water_model_fails_closed(tmp_path):
    prepared = _production_fixture()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "water_model": "TIP4P-Ew",
        },
    )
    save_prepared_system(replace(prepared, metadata=metadata), tmp_path)

    with pytest.raises(MLXCompatibilityError, match="virtual_site water model"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_artifact_round_trip_preserves_blockers_and_blocks_advanced_water(tmp_path):
    prepared = _production_fixture()
    metadata = replace(
        prepared.metadata,
        source={"kind": "amber", "parser": "native_amber_prmtop"},
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "unsupported_terms": ["virtual_sites"],
            "rejected_terms": ["advanced_water"],
            "blockers": ["parser:advanced_water"],
        },
    )
    save_prepared_system(replace(prepared, metadata=metadata), tmp_path)

    reloaded = load_prepared_system(tmp_path)
    report = reloaded.metadata.compatibility_report

    assert report["unsupported_terms_normalized"] == ["virtual_site"]
    assert report["rejected_terms_normalized"] == ["advanced_water"]
    assert "parser:advanced_water" in report["blockers"]
    assert "unsupported_terms:virtual_site" in report["blockers"]
    assert "rejected_terms:advanced_water" in report["blockers"]
    assert report["parser_provenance"]["parser"] == "native_amber_prmtop"
    with pytest.raises(MLXCompatibilityError, match="unsupported force-field terms"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_artifact_loader_rejects_term_count_metadata_mismatch(tmp_path):
    prepared = _production_fixture()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "term_counts": {"bonds": 999},
        },
    )
    save_prepared_system(replace(prepared, metadata=metadata), tmp_path)

    with pytest.raises(MLXCompatibilityError, match="term_counts metadata"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_validate_mlx_compatibility_rejects_term_count_metadata_mismatch():
    prepared = _production_fixture()
    metadata = prepared.metadata.to_json_dict()
    metadata["compatibility_report"] = {
        **metadata["compatibility_report"],
        "term_counts": {"bonds": 999},
    }

    with pytest.raises(MLXCompatibilityError, match="term_counts metadata"):
        validate_mlx_compatibility(
            metadata,
            require_production=True,
            arrays=_prepared_arrays(prepared),
        )


def test_artifact_readiness_report_blocks_term_count_metadata_mismatch():
    prepared = _production_fixture()
    metadata = prepared.metadata.to_json_dict()
    metadata["compatibility_report"] = {
        **metadata["compatibility_report"],
        "term_counts": {"bonds": 999},
    }

    report = artifact_readiness_report(
        metadata,
        require_production=True,
        arrays=_prepared_arrays(prepared),
    )

    assert report.status == "blocked"
    assert any("term_counts metadata" in blocker for blocker in report.blockers)


def test_hidden_hmr_masses_fail_closed_without_policy(tmp_path):
    prepared = replace(
        _production_fixture(),
        masses=np.asarray([3.024, 13.983], dtype=np.float32),
    )
    save_prepared_system(prepared, tmp_path)

    with pytest.raises(MLXCompatibilityError, match="hydrogen_mass_repartitioning detected"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_declared_hmr_masses_are_represented_by_artifact_masses(tmp_path):
    prepared = _production_fixture()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "hydrogen_mass_repartitioning": "represented_by_masses",
        },
    )
    prepared = replace(
        prepared,
        metadata=metadata,
        masses=np.asarray([3.024, 13.983], dtype=np.float32),
    )
    save_prepared_system(prepared, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, _, constraints = build_mlx_system_from_artifact(artifact)

    assert constraints is not None
    np.testing.assert_allclose(np.asarray(system.masses), [3.024, 13.983])
    assert artifact.hmr_state == {
        "status": "represented_by_masses",
        "provenance_available": False,
        "policy": {"virtual_sites_supported": False},
    }


def test_hmr_force_term_request_fails_closed(tmp_path):
    prepared = _production_fixture()
    report = {
        **prepared.metadata.compatibility_report,
        "required_terms": [
            *prepared.metadata.compatibility_report["required_terms"],
            "hydrogen_mass_repartitioning",
        ],
    }
    save_prepared_system(
        replace(prepared, metadata=replace(prepared.metadata, compatibility_report=report)),
        tmp_path,
    )

    with pytest.raises(MLXCompatibilityError, match="hydrogen_mass_repartitioning"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_gpcrmd_electrostatics_gate_accepts_ready_pme_artifact(tmp_path):
    from mlx_atomistic.prep.runner import _gpcrmd_electrostatics_report

    prepared = replace(
        _pme_fixture_with_config_arrays(),
        metadata=replace(
            _pme_fixture_with_config_arrays().metadata,
            source={"kind": "gpcrmd", "gpcrmd_target_id": "fixture"},
        ),
    )
    save_prepared_system(prepared, tmp_path)

    report = _gpcrmd_electrostatics_report(tmp_path, requested_electrostatics="pme")

    assert report["status"] == "ready"
    assert report["route"] == "pme"
    assert report["production_ready"] is True
    assert report["backend"] == "mlx_fft_cic"
    assert report["blockers"] == ()


def test_gpcrmd_short_range_prototype_report_is_explicitly_non_production(tmp_path):
    from mlx_atomistic.prep.runner import _gpcrmd_electrostatics_report

    prepared = replace(
        _production_fixture(),
        metadata=replace(
            _production_fixture().metadata,
            source={"kind": "gpcrmd", "gpcrmd_target_id": "fixture"},
        ),
    )
    save_prepared_system(prepared, tmp_path)

    report = _gpcrmd_electrostatics_report(
        tmp_path,
        requested_electrostatics="short-range-prototype",
    )

    assert report["status"] == "prototype_allowed"
    assert report["route"] == "short-range-prototype"
    assert report["metadata_model"] == "short_range_electrostatics_prototype"
    assert report["production_ready"] is False
    assert report["blockers"] == ()
    assert "not production GPCRmd PME" in report["warnings"][0]


def test_gpcrmd_production_neighbor_manager_uses_compact_pme_pairs():
    from mlx_atomistic.prep.runner import GPCRMD_NEIGHBOR_SKIN, _production_neighbor_manager

    system = SimpleNamespace(cell=Cell.cubic(4.0))
    topology = Topology.from_sequences(n_atoms=4, eager_nonbonded_pair_limit=0)
    cutoff_term = SimpleNamespace(topology=topology, cutoff=1.0, electrostatics="cutoff")
    manager = _production_neighbor_manager(
        system,
        (cutoff_term,),
        require_production=True,
    )

    assert manager is not None
    assert manager.skin == GPCRMD_NEIGHBOR_SKIN

    pme_term = SimpleNamespace(
        topology=topology,
        cutoff=1.0,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(8, 8, 8), alpha=0.35, real_cutoff=1.0),
    )
    pme_manager = _production_neighbor_manager(
        system,
        (pme_term,),
        require_production=True,
    )
    pme_neighbors = pme_manager.update(
        np.asarray(
            [[0.2, 0.2, 0.2], [0.8, 0.2, 0.2], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]],
            dtype=np.float32,
        )
    )
    assert pme_manager.backend == "mlx_cell_pairs"
    assert pme_neighbors.backend == "mlx_cell_pairs"
    assert not isinstance(pme_neighbors.interactions, NeighborBlocks)
    assert pme_neighbors.compaction_backend == "cpu_argwhere"
    assert topology._nonbonded_pairs is None

    no_cell_system = SimpleNamespace(cell=None)
    with pytest.raises(ValueError, match="periodic cell-list neighbors"):
        _production_neighbor_manager(
            no_cell_system,
            (cutoff_term,),
            require_production=True,
        )

    no_cutoff_term = SimpleNamespace(
        topology=topology,
        cutoff=None,
        electrostatics="cutoff",
    )
    with pytest.raises(ValueError, match="finite nonbonded cutoff"):
        _production_neighbor_manager(
            system,
            (no_cutoff_term,),
            require_production=True,
        )


def test_production_neighbor_manager_selects_and_pins_accelerated_pme_envelope(
    monkeypatch,
):
    import mlx_atomistic.prep.runner as runner

    monkeypatch.setattr(runner.mx, "default_device", lambda: "Device(gpu, 0)")
    topology = Topology.from_sequences(n_atoms=94_232, eager_nonbonded_pair_limit=0)
    system = SimpleNamespace(
        cell=Cell.cubic(124.0),
        positions=SimpleNamespace(ndim=2, shape=(94_232, 3)),
    )
    pme_term = SimpleNamespace(
        topology=topology,
        cutoff=9.0,
        electrostatics="pme",
        pme_config=PMEConfig(
            mesh_shape=(128, 128, 64),
            alpha=0.35,
            real_cutoff=9.0,
            assignment_order=5,
        ),
        has_nbfix=False,
        nbfix_pairs=np.empty((0, 2), dtype=np.int32),
        pme_plan=object(),
        _aligned_lj_exclusion_pairs=np.empty((0, 2), dtype=np.int32),
        _aligned_lj_one_four_pairs=np.empty((0, 2), dtype=np.int32),
        _prepare_interaction32_force_binding=lambda *args: None,
    )

    selected = runner._production_neighbor_manager(
        system,
        (pme_term,),
        require_production=True,
        fixed_cell=True,
    )
    measured_small_system = SimpleNamespace(
        cell=system.cell,
        positions=SimpleNamespace(ndim=2, shape=(23_558, 3)),
    )
    measured_small_term = SimpleNamespace(
        **{
            **vars(pme_term),
            "topology": Topology.from_sequences(
                n_atoms=23_558,
                eager_nonbonded_pair_limit=0,
            ),
        }
    )
    selected_small = runner._production_neighbor_manager(
        measured_small_system,
        (measured_small_term,),
        require_production=True,
        fixed_cell=True,
    )
    measured_water_system = SimpleNamespace(
        cell=system.cell,
        positions=SimpleNamespace(ndim=2, shape=(30_000, 3)),
    )
    measured_water_term = SimpleNamespace(
        **{
            **vars(pme_term),
            "topology": Topology.from_sequences(
                n_atoms=30_000,
                eager_nonbonded_pair_limit=0,
            ),
        }
    )
    selected_water = runner._production_neighbor_manager(
        measured_water_system,
        (measured_water_term,),
        require_production=True,
        fixed_cell=True,
    )
    pinned_pairs = runner._production_neighbor_manager(
        system,
        (pme_term,),
        require_production=True,
        fixed_cell=True,
        recorded_backend="mlx_cell_pairs",
    )
    pinned_tiles = runner._production_neighbor_manager(
        system,
        (pme_term,),
        require_production=True,
        fixed_cell=True,
        recorded_backend="mlx_cell_tiles",
    )
    pinned_interaction32 = runner._production_neighbor_manager(
        system,
        (pme_term,),
        require_production=True,
        fixed_cell=True,
        recorded_backend="mlx_interaction32",
    )
    npt = runner._production_neighbor_manager(
        system,
        (pme_term,),
        require_production=True,
        fixed_cell=False,
    )

    assert selected is not None and selected.backend == "mlx_interaction32"
    assert selected_small is not None and selected_small.backend == "mlx_interaction32"
    assert selected_water is not None and selected_water.backend == "mlx_interaction32"
    assert selected.interaction32_exclusion_pairs is pme_term._aligned_lj_exclusion_pairs
    assert selected.interaction32_one_four_pairs is pme_term._aligned_lj_one_four_pairs
    assert pinned_pairs is not None and pinned_pairs.backend == "mlx_cell_pairs"
    assert pinned_tiles is not None and pinned_tiles.backend == "mlx_cell_tiles"
    assert (
        pinned_interaction32 is not None
        and pinned_interaction32.backend == "mlx_interaction32"
    )
    assert npt is not None and npt.backend == "mlx_interaction32"
    type_nbfix_term = SimpleNamespace(**{**vars(pme_term), "has_nbfix": True})
    selected_type_nbfix = runner._production_neighbor_manager(
        system,
        (type_nbfix_term,),
        require_production=True,
        fixed_cell=True,
    )
    assert selected_type_nbfix is not None
    assert selected_type_nbfix.backend == "mlx_interaction32"
    tile_only_term = SimpleNamespace(
        **{
            **vars(pme_term),
            "_prepare_interaction32_force_binding": None,
        }
    )
    selected_tile_only = runner._production_neighbor_manager(
        system,
        (tile_only_term,),
        require_production=True,
        fixed_cell=True,
    )
    assert selected_tile_only is not None
    assert selected_tile_only.backend == "mlx_cell_tiles"
    nbfix_term = SimpleNamespace(
        **{
            **vars(pme_term),
            "has_nbfix": True,
            "nbfix_pairs": np.asarray([[0, 1]], dtype=np.int32),
        }
    )
    order_four_term = SimpleNamespace(
        **{
            **vars(pme_term),
            "pme_config": replace(pme_term.pme_config, assignment_order=4),
        }
    )
    mid_system = SimpleNamespace(
        cell=system.cell,
        positions=SimpleNamespace(ndim=2, shape=(47_116, 3)),
    )
    mid_term = SimpleNamespace(
        **{
            **vars(pme_term),
            "topology": Topology.from_sequences(n_atoms=47_116, eager_nonbonded_pair_limit=0),
        }
    )
    for candidate_system, candidate_term, skin in (
        (system, order_four_term, runner.GPCRMD_NEIGHBOR_SKIN),
        (system, pme_term, 4.0),
        (mid_system, mid_term, runner.GPCRMD_NEIGHBOR_SKIN),
    ):
        promoted = runner._production_neighbor_manager(
            candidate_system,
            (candidate_term,),
            require_production=True,
            fixed_cell=True,
            neighbor_skin=skin,
        )
        assert promoted is not None and promoted.backend == "mlx_interaction32"
    small_system = SimpleNamespace(
        cell=system.cell,
        positions=SimpleNamespace(ndim=2, shape=(1_500, 3)),
    )
    small_term = SimpleNamespace(
        **{
            **vars(pme_term),
            "topology": Topology.from_sequences(n_atoms=1_500, eager_nonbonded_pair_limit=0),
        }
    )
    for candidate_system, candidate_term, skin in (
        (system, nbfix_term, runner.GPCRMD_NEIGHBOR_SKIN),
        (small_system, small_term, runner.GPCRMD_NEIGHBOR_SKIN),
        (system, pme_term, 0.0),
    ):
        fallback = runner._production_neighbor_manager(
            candidate_system,
            (candidate_term,),
            require_production=True,
            fixed_cell=True,
            neighbor_skin=skin,
        )
        assert fallback is not None and fallback.backend == "mlx_cell_pairs"
    with pytest.raises(ValueError, match="outside the current production envelope"):
        runner._production_neighbor_manager(
            system,
            (nbfix_term,),
            require_production=True,
            fixed_cell=True,
            recorded_backend="mlx_cell_tiles",
        )
    with pytest.raises(ValueError, match="outside the current production envelope"):
        runner._production_neighbor_manager(
            system,
            (nbfix_term,),
            require_production=True,
            fixed_cell=True,
            recorded_backend="mlx_interaction32",
        )

    contract = runner._runtime_execution_contract(
        (pme_term,),
        neighbor_manager=selected,
        nonbonded_report={
            "backend": "mlx_interaction32",
            "representation_kind": "interaction32",
            "fallback_reason": None,
        },
        fixed_cell=True,
    )
    assert contract["shared_direct_space_neighbors"] is True
    assert contract["neighbor_representation"] == "interaction32"


def test_gpcrmd_short_range_prototype_pme_artifact_runs_cutoff_not_pme(tmp_path):
    from mlx_atomistic.io import load_npz_trajectory
    from mlx_atomistic.prep.runner import TRAJECTORY_NAME, run_gpcrmd_mlx

    prepared = _pme_fixture_with_config_arrays()
    prepared = replace(
        prepared,
        metadata=replace(
            prepared.metadata,
            source={
                "kind": "gpcrmd",
                "gpcrmd_target_id": "fixture",
                "gpcrmd_dynamics_id": 1,
            },
        ),
    )
    save_prepared_system(prepared, tmp_path)

    payload = run_gpcrmd_mlx(
        out=tmp_path,
        steps=1,
        sample_interval=1,
        temperature=0.0,
        restraint_k=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        diagnostic_interval=1,
        electrostatics="short-range-prototype",
    )
    record = load_npz_trajectory(tmp_path / TRAJECTORY_NAME)

    assert payload["status"] == "ran"
    assert payload["electrostatics_report"]["artifact_electrostatics_model"] == "pme"
    assert payload["run_metadata"]["electrostatics_model"] == (
        "short_range_electrostatics_prototype"
    )
    assert payload["run_metadata"]["electrostatics_production_ready"] is False
    assert "nonbonded.lj" in record.potential_energy_by_term
    assert "nonbonded.coulomb" in record.potential_energy_by_term
    assert not any("pme" in name for name in record.potential_energy_by_term)


def test_pme_artifact_builds_nonbonded_pme_with_config_arrays(tmp_path):
    prepared = _production_fixture()
    metadata = replace(
        prepared.metadata,
        pme_config={
            "mesh_shape": [8, 8, 8],
            "alpha": 0.35,
            "real_cutoff": 5.0,
            "assignment_order": 2,
            "charge_tolerance": 1e-5,
            "background_policy": "reject_non_neutral",
        },
        protocol_metadata={
            **prepared.metadata.protocol_metadata,
            "nonbonded": {
                "cutoff": 5.0,
                "dispersion_correction": True,
            },
        },
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "electrostatics_model": "pme",
            "supported_terms": [
                *prepared.metadata.compatibility_report["supported_terms"],
                "pme_mesh_periodic_electrostatics",
            ],
            "required_terms": [
                *prepared.metadata.compatibility_report["required_terms"],
                "pme_mesh_periodic_electrostatics",
            ],
        },
    )
    prepared = replace(
        prepared,
        metadata=metadata,
        cell_lengths=np.asarray([12.0, 12.0, 12.0], dtype=np.float32),
        pme_mesh_shape=np.asarray([8, 8, 8], dtype=np.int32),
        pme_alpha=np.asarray([0.35], dtype=np.float32),
        pme_real_cutoff=np.asarray([5.0], dtype=np.float32),
        pme_assignment_order=np.asarray([2], dtype=np.int32),
        pme_charge_tolerance=np.asarray([1e-5], dtype=np.float32),
        pme_deconvolve_assignment=np.asarray([True], dtype=bool),
        pme_background_policy=np.asarray(["reject_non_neutral"], dtype=str),
    )
    save_prepared_system(prepared, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, _ = build_mlx_system_from_artifact(artifact)
    nonbonded = terms[-1]
    energy, forces, components = nonbonded.energy_forces_with_components(
        system.positions,
        system.cell,
    )

    assert nonbonded.electrostatics == "pme"
    assert nonbonded.use_dispersion_correction is True
    assert nonbonded.pme_config.mesh_shape == (8, 8, 8)
    assert nonbonded.pme_config.background_policy == "reject_non_neutral"
    assert np.isfinite(float(np.asarray(energy)))
    assert np.all(np.isfinite(np.asarray(forces)))
    assert "lj_dispersion_correction" in components
    assert "pme_diagnostics" in components


def test_run_mlx_binds_one_fixed_cell_pme_execution_plan(tmp_path):
    from mlx_atomistic.io import load_npz_trajectory
    from mlx_atomistic.prep.runner import run_mlx

    prepared = _pme_fixture_with_config_arrays()
    trajectory_path = tmp_path / "trajectory.npz"

    result = run_mlx(
        prepared,
        out=trajectory_path,
        require_production=True,
        steps=1,
        minimize_steps=1,
        equilibration_steps=1,
        sample_interval=1,
        diagnostic_interval=1,
        restraint_k=0.0,
        temperature=0.0,
        friction=0.0,
    )
    record = load_npz_trajectory(trajectory_path)

    assert result.nonbonded_report["pme_execution_plan_count"] == 1
    plan = result.nonbonded_report["pme_execution_plans"][0]
    assert plan["build_count"] == 1
    assert plan["reuse_count"] >= 3
    assert plan["fingerprint"]
    recorded_plan = record.metadata["pme_execution_plans"][0]
    assert recorded_plan["fingerprint"] == plan["fingerprint"]
    assert recorded_plan["reuse_count"] == plan["reuse_count"]


def test_production_pme_execution_plan_binds_initial_npt_cell():
    from mlx_atomistic.prep.runner import (
        _artifact_from_prepared_system,
        _bind_initial_pme_plans,
    )

    artifact = _artifact_from_prepared_system(
        _pme_fixture_with_config_arrays(),
        require_production=True,
    )
    system, terms, _ = build_mlx_system_from_artifact(artifact)

    bound = _bind_initial_pme_plans(
        terms,
        system.cell,
        require_production=True,
    )

    pme_terms = tuple(
        term for term in bound if getattr(term, "electrostatics", None) == "pme"
    )
    assert len(pme_terms) == 1
    assert pme_terms[0].pme_plan is not None
    assert pme_terms[0].pme_plan.cell is system.cell


def test_run_mlx_admits_repeated_npt_with_dynamic_pme_plan():
    from mlx_atomistic.prep.runner import run_mlx

    prepared = _pme_fixture_with_config_arrays()
    prepared = replace(
        prepared,
        molecule_ids=np.zeros((prepared.positions.shape[0],), dtype=np.int32),
        metadata=replace(
            prepared.metadata,
            protocol_metadata={
                **prepared.metadata.protocol_metadata,
                "ensemble": "NPT",
                "proof_mode": "short_npt",
                "barostat": "monte_carlo",
                "npt_barostat": True,
                "center_of_mass_motion": {
                    "enabled": True,
                    "force": "CMMotionRemover",
                    "frequency_steps": 1,
                },
            },
        ),
    )

    result = run_mlx(
        prepared,
        require_production=True,
        steps=25,
        minimize_steps=0,
        equilibration_steps=0,
        sample_interval=25,
        diagnostic_interval=25,
        restraint_k=0.0,
        temperature=1.0,
        friction=0.0,
    )

    assert result.barostat_attempts == 1
    assert result.barostat_metadata["molecule_count"] == 1
    assert result.barostat_metadata["center_of_mass_motion_interval"] == 1
    assert result.nonbonded_report["pme_execution_plan_count"] == 1
    plan = result.nonbonded_report["pme_execution_plans"][0]
    assert plan["fingerprint"] in result.barostat_metadata[
        "final_pme_plan_fingerprints"
    ]
    assert result.nonbonded_report["fixed_cell"] is False
    assert result.nonbonded_report["pme_force_term_count"] == 1


@pytest.mark.parametrize("assignment_order", [2, 4, 5])
def test_prepared_system_validate_accepts_supported_pme_assignment_orders(assignment_order):
    _pme_fixture_with_config_arrays(assignment_order=assignment_order).validate()


@pytest.mark.parametrize("assignment_order", [4, 5])
def test_pme_artifact_round_trips_and_builds_supported_assignment_order(
    tmp_path,
    assignment_order,
):
    prepared = _pme_fixture_with_config_arrays(assignment_order=assignment_order)
    save_prepared_system(prepared, tmp_path)

    loaded = load_prepared_system(tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    _, terms, _ = build_mlx_system_from_artifact(artifact)
    nonbonded = terms[-1]

    assert loaded.metadata.pme_config["assignment_order"] == assignment_order
    assert int(loaded.pme_assignment_order[0]) == assignment_order
    assert artifact.metadata["pme_config"]["assignment_order"] == assignment_order
    assert int(artifact.arrays["pme_assignment_order"][0]) == assignment_order
    assert str(loaded.pme_background_policy[0]) == "reject_non_neutral"
    assert str(artifact.arrays["pme_background_policy"][0]) == "reject_non_neutral"
    assert nonbonded.electrostatics == "pme"
    assert nonbonded.pme_config.assignment_order == assignment_order


def test_charged_pme_artifact_requires_explicit_uniform_background(tmp_path):
    prepared = _pme_fixture_with_config_arrays()
    charged = replace(prepared, charges=np.asarray([0.1, 0.0], dtype=np.float32))

    with pytest.raises(MLXCompatibilityError, match="uniform_neutralizing_plasma"):
        save_prepared_system(charged, tmp_path / "reject")
        load_prepared_mlx_artifact(tmp_path / "reject", require_production=True)

    metadata = replace(
        charged.metadata,
        pme_config={
            **charged.metadata.pme_config,
            "background_policy": "uniform_neutralizing_plasma",
        },
    )
    accepted = replace(
        charged,
        metadata=metadata,
        pme_background_policy=np.asarray(
            ["uniform_neutralizing_plasma"],
            dtype=str,
        ),
    )
    save_prepared_system(accepted, tmp_path / "accepted")
    artifact = load_prepared_mlx_artifact(
        tmp_path / "accepted",
        require_production=True,
    )
    _, terms, _ = build_mlx_system_from_artifact(artifact)

    assert terms[-1].pme_config.background_policy == "uniform_neutralizing_plasma"


def _pme_fixture_with_config_arrays(assignment_order=2):
    prepared = _production_fixture()
    metadata = replace(
        prepared.metadata,
        pme_config={
            "mesh_shape": [8, 8, 8],
            "alpha": 0.35,
            "real_cutoff": 5.0,
            "assignment_order": assignment_order,
            "charge_tolerance": 1e-5,
            "background_policy": "reject_non_neutral",
        },
        protocol_metadata={
            **prepared.metadata.protocol_metadata,
            "nonbonded": {"cutoff": 5.0},
        },
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "electrostatics_model": "pme",
            "supported_terms": [
                *prepared.metadata.compatibility_report["supported_terms"],
                "pme_mesh_periodic_electrostatics",
            ],
            "required_terms": [
                *prepared.metadata.compatibility_report["required_terms"],
                "pme_mesh_periodic_electrostatics",
            ],
        },
    )
    return replace(
        prepared,
        metadata=metadata,
        cell_lengths=np.asarray([12.0, 12.0, 12.0], dtype=np.float32),
        pme_mesh_shape=np.asarray([8, 8, 8], dtype=np.int32),
        pme_alpha=np.asarray([0.35], dtype=np.float32),
        pme_real_cutoff=np.asarray([5.0], dtype=np.float32),
        pme_assignment_order=np.asarray([assignment_order], dtype=np.int32),
        pme_charge_tolerance=np.asarray([1e-5], dtype=np.float32),
        pme_deconvolve_assignment=np.asarray([True], dtype=bool),
        pme_background_policy=np.asarray(["reject_non_neutral"], dtype=str),
    )


def _replace_npz_array(artifact_dir, name, value):
    npz_path = artifact_dir / "prepared_system.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        payload = {array_name: np.asarray(data[array_name]) for array_name in data.files}
    payload[name] = np.asarray(value)
    np.savez_compressed(npz_path, **payload)


def _drop_npz_array(artifact_dir, name):
    npz_path = artifact_dir / "prepared_system.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        payload = {
            array_name: np.asarray(data[array_name])
            for array_name in data.files
            if array_name != name
        }
    np.savez_compressed(npz_path, **payload)


@pytest.mark.parametrize(
    ("name", "value", "reason"),
    [
        ("positions", np.asarray(0.0), "shape"),
        ("velocities", np.ones(3), "shape"),
        ("masses", np.ones(1), "shape"),
        ("bonds", np.asarray([[0, 2]]), "outside"),
        ("bonds", np.asarray([[0, 2**32 + 1]], dtype=np.int64), "outside"),
        ("bonds", np.asarray([[0, 1.25]]), "integer"),
        ("bonds", np.asarray([[0, np.nan]]), "integer"),
        ("bonds", np.asarray([[False, True]]), "integer"),
        ("bonds", np.asarray([[0, 0]]), "same atom"),
        ("angles", np.asarray([[0, -1, 1]]), "outside"),
        ("angles", np.empty((0, 2), dtype=np.int32), "shape"),
        ("dihedrals", np.asarray([0, 1, 0, 1]), "shape"),
        ("dihedrals", np.asarray([[0, 1, 0, 2]]), "outside"),
        ("bond_k", np.asarray([1.0, 1.0]), "shape"),
        ("bond_length", np.asarray([np.nan]), "finite"),
    ],
)
def test_core_artifact_arrays_fail_before_index_conversion(tmp_path, name, value, reason):
    save_prepared_system(_production_fixture(), tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path)
    arrays = artifact.arrays | {name: value}
    _replace_npz_array(tmp_path, name, value)

    report = artifact_readiness_report(artifact.metadata, arrays=arrays)
    assert report.status == "blocked"
    assert name in report.blockers[0]
    assert reason in report.blockers[0]
    with pytest.raises(MLXCompatibilityError, match=reason):
        validate_mlx_compatibility(artifact.metadata, arrays=arrays)
    with pytest.raises(MLXCompatibilityError, match=reason):
        load_prepared_mlx_artifact(tmp_path)
    with pytest.raises(MLXCompatibilityError, match=reason):
        build_mlx_system_from_artifact(replace(artifact, arrays=arrays))


def test_empty_core_array_cannot_hide_declared_term_count():
    metadata = {"compatibility_report": {"term_counts": {"bonds": 1}}}
    arrays = {"bonds": np.empty((0, 2), dtype=np.int32)}

    report = artifact_readiness_report(metadata, arrays=arrays)

    assert report.status == "blocked"
    assert "harmonic_bond:metadata=1:arrays=0" in report.blockers[0]


def test_required_rb_artifact_fails_when_coefficient_array_missing(tmp_path):
    save_prepared_system(_rb_production_fixture(), tmp_path)
    _drop_npz_array(tmp_path, "rb_c5")

    with pytest.raises(MLXCompatibilityError, match="rb_c5"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


@pytest.mark.parametrize(
    ("array_name", "value", "match"),
    [
        ("rb_dihedrals", np.asarray([0, 1, 2, 3], dtype=np.int32), "rb_dihedrals"),
        ("rb_dihedrals", np.asarray([[0, 1, 2, 8]], dtype=np.int32), "rb_dihedrals"),
        ("rb_c3", np.asarray([0.3, 0.4], dtype=np.float32), "rb_c3"),
        ("rb_c2", np.asarray([np.nan], dtype=np.float32), "rb_c2"),
    ],
)
def test_rb_artifact_load_rejects_invalid_arrays(tmp_path, array_name, value, match):
    save_prepared_system(_rb_production_fixture(), tmp_path)
    _replace_npz_array(tmp_path, array_name, value)

    with pytest.raises(MLXCompatibilityError, match=match):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_rb_arrays_cannot_be_hidden_by_metadata_only(tmp_path):
    prepared = _rb_production_fixture()
    report = {
        **prepared.metadata.compatibility_report,
        "supported_terms": ["nonbonded_lj_coulomb"],
        "required_terms": ["nonbonded_lj_coulomb"],
        "rejected_terms": [],
    }
    save_prepared_system(
        replace(prepared, metadata=replace(prepared.metadata, compatibility_report=report)),
        tmp_path,
    )

    with pytest.raises(
        MLXCompatibilityError,
        match="undeclared force-field arrays: rb_dihedral",
    ):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_supported_only_rb_arrays_fail_when_required_terms_skip_runtime(tmp_path):
    prepared = _rb_production_fixture()
    report = {
        **prepared.metadata.compatibility_report,
        "supported_terms": ["nonbonded_lj_coulomb", "rb_dihedral"],
        "required_terms": ["nonbonded_lj_coulomb"],
        "rejected_terms": [],
    }
    save_prepared_system(
        replace(prepared, metadata=replace(prepared.metadata, compatibility_report=report)),
        tmp_path,
    )

    with pytest.raises(
        MLXCompatibilityError,
        match="undeclared force-field arrays: rb_dihedral",
    ):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_rb_artifact_fails_closed_with_charmm_force_switch_nonbonded(tmp_path):
    prepared = _rb_production_fixture()
    report = {
        **prepared.metadata.compatibility_report,
        "supported_terms": [
            "nonbonded_lj_coulomb",
            "rb_dihedral",
            "charmm_force_switch_nonbonded",
        ],
        "required_terms": [
            "nonbonded_lj_coulomb",
            "rb_dihedral",
            "charmm_force_switch_nonbonded",
        ],
        "rejected_terms": [],
    }
    save_prepared_system(
        replace(prepared, metadata=replace(prepared.metadata, compatibility_report=report)),
        tmp_path,
    )
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    artifact.metadata["switch_distance"] = 0.8

    with pytest.raises(MLXCompatibilityError, match="charmm_force_switch_nonbonded"):
        build_mlx_system_from_artifact(artifact)


@pytest.mark.parametrize(
    ("array_name", "value", "match"),
    [
        ("pme_alpha", np.asarray([np.inf], dtype=np.float32), "pme_alpha"),
        ("pme_alpha", np.asarray([0.0], dtype=np.float32), "pme_alpha"),
        ("pme_real_cutoff", np.asarray([np.inf], dtype=np.float32), "pme_real_cutoff"),
        ("pme_real_cutoff", np.asarray([-1.0], dtype=np.float32), "pme_real_cutoff"),
        ("pme_assignment_order", np.asarray([3], dtype=np.int32), "pme_assignment_order"),
        ("pme_assignment_order", np.asarray([2.5], dtype=np.float32), "pme_assignment_order"),
        ("pme_charge_tolerance", np.asarray([np.nan], dtype=np.float32), "pme_charge_tolerance"),
        ("pme_charge_tolerance", np.asarray([-1.0], dtype=np.float32), "pme_charge_tolerance"),
        ("pme_mesh_shape", np.asarray([8, 8, 3], dtype=np.int32), "pme_mesh_shape"),
        ("pme_mesh_shape", np.asarray([8.5, 8, 8], dtype=np.float32), "pme_mesh_shape"),
        ("pme_mesh_shape", np.asarray([np.inf, 8, 8], dtype=np.float32), "pme_mesh_shape"),
        ("pme_mesh_shape", np.asarray([8, 8], dtype=np.int32), "pme_mesh_shape"),
        (
            "pme_background_policy",
            np.asarray(["unknown_policy"], dtype=str),
            "background_policy",
        ),
    ],
)
def test_pme_artifact_load_rejects_invalid_config_arrays(
    tmp_path,
    array_name,
    value,
    match,
):
    save_prepared_system(_pme_fixture_with_config_arrays(), tmp_path)
    _replace_npz_array(tmp_path, array_name, value)

    with pytest.raises(MLXCompatibilityError, match=match):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_pme_artifact_array_config_requires_complete_arrays(tmp_path):
    save_prepared_system(_pme_fixture_with_config_arrays(), tmp_path)
    _drop_npz_array(tmp_path, "pme_mesh_shape")

    with pytest.raises(MLXCompatibilityError, match="pme_mesh_shape"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_pme_artifact_v3_requires_background_policy_array(tmp_path):
    save_prepared_system(_pme_fixture_with_config_arrays(), tmp_path)
    _drop_npz_array(tmp_path, "pme_background_policy")

    with pytest.raises(MLXCompatibilityError, match="pme_background_policy"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


@pytest.mark.parametrize(
    ("field_name", "value", "match"),
    [
        ("pme_alpha", np.asarray([np.inf], dtype=np.float32), "pme_alpha"),
        ("pme_real_cutoff", np.asarray([np.inf], dtype=np.float32), "pme_real_cutoff"),
        ("pme_assignment_order", np.asarray([3], dtype=np.int32), "pme_assignment_order"),
        ("pme_assignment_order", np.asarray([2.5], dtype=np.float32), "pme_assignment_order"),
        ("pme_charge_tolerance", np.asarray([-1.0], dtype=np.float32), "pme_charge_tolerance"),
        ("pme_mesh_shape", np.asarray([8, 8, 3], dtype=np.int32), "pme_mesh_shape"),
        ("pme_mesh_shape", np.asarray([8.5, 8, 8], dtype=np.float32), "pme_mesh_shape"),
        ("pme_mesh_shape", np.asarray([np.inf, 8, 8], dtype=np.float32), "pme_mesh_shape"),
        ("pme_mesh_shape", np.asarray([8, 8], dtype=np.int32), "pme_mesh_shape"),
        (
            "pme_background_policy",
            np.asarray(["unknown_policy"], dtype=str),
            "background_policy",
        ),
    ],
)
def test_prepared_system_validate_rejects_invalid_pme_arrays(field_name, value, match):
    prepared = replace(_pme_fixture_with_config_arrays(), **{field_name: value})

    with pytest.raises(ValueError, match=match):
        prepared.validate()


def test_ewald_reference_artifact_builds_force_term_with_valid_cell(tmp_path):
    prepared = _production_fixture()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "electrostatics_model": "ewald_reference",
            "supported_terms": [
                *prepared.metadata.compatibility_report["supported_terms"],
                "ewald_reference_electrostatics",
            ],
            "required_terms": [
                *prepared.metadata.compatibility_report["required_terms"],
                "ewald_reference_electrostatics",
            ],
        },
    )
    prepared = replace(
        prepared,
        metadata=metadata,
        cell_lengths=np.asarray([12.0, 12.0, 12.0], dtype=np.float32),
    )
    save_prepared_system(prepared, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, _ = build_mlx_system_from_artifact(artifact)
    nonbonded = terms[-1]
    energy, forces, components = nonbonded.energy_forces_with_components(
        system.positions,
        system.cell,
    )

    assert nonbonded.electrostatics == "ewald_reference"
    assert system.cell is not None
    assert np.isfinite(float(np.asarray(energy)))
    assert np.all(np.isfinite(np.asarray(forces)))
    assert "coulomb_real" in components
    assert "coulomb_self" in components


def test_ewald_reference_artifact_requires_cell_and_neutral_charges(tmp_path):
    prepared = _production_fixture()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "electrostatics_model": "ewald_reference",
        },
    )
    save_prepared_system(replace(prepared, metadata=metadata), tmp_path / "missing-cell")

    with pytest.raises(MLXCompatibilityError, match="cell_lengths"):
        load_prepared_mlx_artifact(tmp_path / "missing-cell", require_production=True)

    charged = replace(
        prepared,
        metadata=metadata,
        charges=np.asarray([0.2, -0.1], dtype=np.float32),
        cell_lengths=np.asarray([12.0, 12.0, 12.0], dtype=np.float32),
    )
    save_prepared_system(charged, tmp_path / "charged")

    with pytest.raises(MLXCompatibilityError, match="must be neutral"):
        load_prepared_mlx_artifact(tmp_path / "charged", require_production=True)


def _charmm_artifact_fixture():
    prepared = synthetic_prepared_system()
    n_atoms = 8
    positions = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.1, 0.0],
            [1.4, 1.0, 0.2],
            [1.8, 1.2, 1.1],
            [0.2, 1.6, 0.1],
            [1.1, 1.7, 0.4],
            [1.6, 2.5, 0.9],
            [2.1, 2.4, 1.7],
        ],
        dtype=np.float32,
    )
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
        parameter_source="charmm36_fixture",
        protocol_metadata={
            "ensemble": "nvt",
            "temperature_kelvin": 310.0,
            "timestep_femtoseconds": 2.0,
        },
        compatibility_report={
            "production_force_field": True,
            "hydrogens_present": True,
            "hydrogen_count": n_atoms,
            "supported_terms": [
                "nonbonded_lj_coulomb",
                "charmm_cmap_terms",
                "urey_bradley",
                "nbfix_pair_overrides",
                "lipid",
                "water",
                "ion",
                "receptor",
                "ligand",
            ],
            "required_terms": [
                "nonbonded_lj_coulomb",
                "charmm_cmap_terms",
                "urey_bradley",
                "nbfix_pair_overrides",
                "lipid",
                "water",
                "ion",
                "receptor",
                "ligand",
            ],
            "unsupported_terms": [],
        },
    )
    return replace(
        prepared,
        metadata=metadata,
        symbols=np.asarray(["H"] * n_atoms, dtype=str),
        atom_names=np.asarray([f"H{index}" for index in range(n_atoms)], dtype=str),
        atom_types=np.asarray(["H"] * n_atoms, dtype=str),
        residue_names=np.asarray(
            ["LIG", "REC", "REC", "LIP", "LIP", "HOH", "NA", "REC"],
            dtype=str,
        ),
        residue_ids=np.arange(1, n_atoms + 1, dtype=np.int32),
        chain_ids=np.asarray(["A"] * n_atoms, dtype=str),
        positions=positions,
        velocities=np.zeros((n_atoms, 3), dtype=np.float32),
        masses=np.ones((n_atoms,), dtype=np.float32),
        charges=np.zeros((n_atoms,), dtype=np.float32),
        sigma=np.ones((n_atoms,), dtype=np.float32),
        epsilon=np.full((n_atoms,), 0.1, dtype=np.float32),
        bonds=np.empty((0, 2), dtype=np.int32),
        bond_k=np.asarray([], dtype=np.float32),
        bond_length=np.asarray([], dtype=np.float32),
        angles=np.empty((0, 3), dtype=np.int32),
        angle_k=np.asarray([], dtype=np.float32),
        angle_theta=np.asarray([], dtype=np.float32),
        dihedrals=np.empty((0, 4), dtype=np.int32),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.float32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        nonbonded_pairs=np.empty((0, 2), dtype=np.int32),
        ligand_mask=np.asarray([True, False, False, False, False, False, False, False]),
        receptor_mask=np.asarray([False, True, True, False, False, False, False, True]),
        restraint_mask=np.zeros((n_atoms,), dtype=bool),
        reference_positions=positions.copy(),
        water_mask=np.asarray([False, False, False, False, False, True, False, False]),
        ion_mask=np.asarray([False, False, False, False, False, False, True, False]),
        lipid_mask=np.asarray([False, False, False, True, True, False, False, False]),
        charmm_cmap_terms=np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32),
        charmm_cmap_grid_indices=np.asarray([0], dtype=np.int32),
        charmm_cmap_grids=np.zeros((1, 6, 6), dtype=np.float32),
        urey_bradley_terms=np.asarray([[0, 1, 2]], dtype=np.int32),
        urey_bradley_k=np.asarray([3.0], dtype=np.float32),
        urey_bradley_distance=np.asarray([1.4], dtype=np.float32),
        nbfix_pairs=np.asarray([[0, 1]], dtype=np.int32),
        nbfix_sigma=np.asarray([1.1], dtype=np.float32),
        nbfix_epsilon=np.asarray([0.2], dtype=np.float32),
    )


def test_charmm_lipid_protocol_arrays_round_trip_and_build(tmp_path):
    prepared = _charmm_artifact_fixture()
    save_prepared_system(prepared, tmp_path)

    reloaded = load_prepared_system(tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, constraints = build_mlx_system_from_artifact(artifact)

    assert constraints is None
    assert reloaded.metadata.artifact_version == prepared.metadata.artifact_version
    assert reloaded.metadata.protocol_metadata["ensemble"] == "nvt"
    assert reloaded.lipid_mask.shape == (prepared.atom_count,)
    assert reloaded.charmm_cmap_terms.shape == (1, 8)
    assert reloaded.urey_bradley_terms.shape == (1, 3)
    assert reloaded.nbfix_pairs.shape == (1, 2)
    assert [term.name for term in terms] == [
        "urey_bradley",
        "charmm_cmap_terms",
        "nonbonded",
    ]
    for term in terms:
        energy, forces = term.energy_forces(system.positions, system.cell)
        assert np.isfinite(np.asarray(energy)).all()
        assert np.isfinite(np.asarray(forces)).all()


def test_requested_charmm_term_requires_shape_valid_arrays(tmp_path):
    prepared = _production_fixture()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "supported_terms": [
                *prepared.metadata.compatibility_report["supported_terms"],
                "charmm_cmap_terms",
            ],
            "required_terms": [
                *prepared.metadata.compatibility_report["required_terms"],
                "charmm_cmap_terms",
            ],
        },
    )
    save_prepared_system(replace(prepared, metadata=metadata), tmp_path)

    with pytest.raises(MLXCompatibilityError, match="charmm_cmap_terms"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_charmm_arrays_cannot_be_hidden_by_metadata_only(tmp_path):
    prepared = _charmm_artifact_fixture()
    report = {
        **prepared.metadata.compatibility_report,
        "supported_terms": ["nonbonded_lj_coulomb"],
        "required_terms": ["nonbonded_lj_coulomb"],
        "rejected_terms": [],
    }
    save_prepared_system(
        replace(prepared, metadata=replace(prepared.metadata, compatibility_report=report)),
        tmp_path,
    )

    with pytest.raises(MLXCompatibilityError, match="undeclared force-field arrays"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_supported_only_charmm_arrays_fail_when_required_terms_skip_runtime(tmp_path):
    prepared = _charmm_artifact_fixture()
    report = {
        **prepared.metadata.compatibility_report,
        "supported_terms": [
            "nonbonded_lj_coulomb",
            "charmm_cmap_terms",
            "urey_bradley",
            "nbfix_pair_overrides",
        ],
        "required_terms": ["nonbonded_lj_coulomb"],
        "rejected_terms": [],
    }
    save_prepared_system(
        replace(prepared, metadata=replace(prepared.metadata, compatibility_report=report)),
        tmp_path,
    )

    with pytest.raises(MLXCompatibilityError, match="charmm_cmap"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_in_memory_runner_rejects_hidden_charmm_arrays():
    from mlx_atomistic.prep.runner import build_mlx_system

    prepared = _charmm_artifact_fixture()
    report = {
        **prepared.metadata.compatibility_report,
        "supported_terms": ["nonbonded_lj_coulomb"],
        "required_terms": ["nonbonded_lj_coulomb"],
        "rejected_terms": [],
    }
    prepared = replace(
        prepared,
        metadata=replace(prepared.metadata, compatibility_report=report),
    )

    with pytest.raises(MLXCompatibilityError, match="undeclared force-field arrays"):
        build_mlx_system(prepared, require_production=True)


def test_compact_nbfix_arrays_cannot_be_hidden_by_metadata_only(tmp_path):
    prepared = replace(
        _production_fixture(),
        nbfix_type_pairs=np.asarray([["O", "H"]], dtype=str),
        nbfix_type_sigma=np.asarray([2.672696], dtype=np.float32),
        nbfix_type_epsilon=np.asarray([0.4184], dtype=np.float32),
    )
    save_prepared_system(prepared, tmp_path)

    with pytest.raises(
        MLXCompatibilityError,
        match="undeclared force-field arrays: nbfix_pair_overrides",
    ):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_declared_compact_nbfix_artifact_builds_nonbonded_runtime(tmp_path):
    prepared = _production_fixture()
    report = {
        **prepared.metadata.compatibility_report,
        "supported_terms": [
            *prepared.metadata.compatibility_report["supported_terms"],
            "nbfix_pair_overrides",
        ],
        "required_terms": [
            *prepared.metadata.compatibility_report["required_terms"],
            "nbfix_pair_overrides",
        ],
    }
    prepared = replace(
        prepared,
        metadata=replace(prepared.metadata, compatibility_report=report),
        nbfix_type_pairs=np.asarray([["O", "H"], ["CLGR1", "H"]], dtype=str),
        nbfix_type_sigma=np.asarray([2.672696, 1.1], dtype=np.float32),
        nbfix_type_epsilon=np.asarray([0.4184, 0.2], dtype=np.float32),
    )
    save_prepared_system(prepared, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, _ = build_mlx_system_from_artifact(artifact)
    nonbonded = next(term for term in terms if term.name == "nonbonded")

    assert artifact.arrays["nbfix_type_pairs"].tolist() == [["O", "H"], ["CLGR1", "H"]]
    assert nonbonded.nbfix_type_pairs.tolist() == [["O", "H"]]
    assert nonbonded.has_nbfix
    assert all(term.name != "nbfix_pair_overrides" for term in terms)
    energy, forces = nonbonded.energy_forces(system.positions, system.cell)
    assert np.isfinite(np.asarray(energy)).all()
    assert np.isfinite(np.asarray(forces)).all()


def test_nbfix_respects_explicit_exception_pairs_in_artifacts(tmp_path):
    prepared = _production_fixture()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "supported_terms": [
                *prepared.metadata.compatibility_report["supported_terms"],
                "nbfix_pair_overrides",
            ],
            "required_terms": [
                *prepared.metadata.compatibility_report["required_terms"],
                "nbfix_pair_overrides",
            ],
        },
    )
    prepared = replace(
        prepared,
        metadata=metadata,
        nbfix_pairs=np.asarray([[0, 1]], dtype=np.int32),
        nbfix_sigma=np.asarray([1.0], dtype=np.float32),
        nbfix_epsilon=np.asarray([0.2], dtype=np.float32),
    )
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, _ = build_mlx_system_from_artifact(artifact)
    nonbonded = next(term for term in terms if term.name == "nonbonded")

    components = nonbonded.component_energies(system.positions, system.cell)

    assert nonbonded.has_nbfix
    np.testing.assert_allclose(np.asarray(components["lj"]), 0.0, atol=1e-7)


def test_restraint_acts_on_the_atoms_that_the_mask_selects(tmp_path):
    prepared = replace(_production_fixture(), restraint_mask=np.asarray([True, False]))
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    _, terms, _ = build_mlx_system_from_artifact(artifact, restraint_k=10.0)
    (restraint,) = (term for term in terms if term.name == "positional_restraint")

    shift = np.asarray([[0.1, 0.0, -0.2], [0.5, 0.4, 0.0]], dtype=np.float32)
    energy, forces = restraint.energy_forces(prepared.positions + shift)

    # 0.5 k |d|^2 with k = 10 and |d|^2 = 0.05 for the restrained atom only.
    assert float(np.asarray(energy)) == pytest.approx(0.25, abs=1.0e-5)
    np.testing.assert_allclose(
        np.asarray(forces), [[-1.0, 0.0, 2.0], [0.0, 0.0, 0.0]], atol=1.0e-5
    )


def test_configure_prepared_pme_follows_the_ewald_error_formulas():
    from mlx_atomistic.prep.runner import configure_prepared_pme

    prepared = replace(
        _production_fixture(), cell_lengths=np.asarray([30.0, 41.0, 60.0], dtype=np.float32)
    )
    cutoff, tolerance = 9.0, 5.0e-4
    configured = configure_prepared_pme(
        prepared, cutoff=cutoff, ewald_error_tolerance=tolerance
    )

    # OpenMM sets alpha so that exp(-(alpha r_c)^2) is twice the tolerance.
    alpha = float(configured.pme_alpha[0])
    assert np.exp(-((alpha * cutoff) ** 2)) == pytest.approx(2.0 * tolerance, rel=1.0e-5)
    # The mesh needs 2 alpha L / (3 tolerance^0.2) = 26.71, 36.50 and 53.41 points per axis.
    # The next sizes with prime factors up to 13 are 27, 39 and 54.
    assert np.asarray(configured.pme_mesh_shape).tolist() == [27, 39, 54]


@pytest.mark.parametrize("constrained", [False, True])
def test_starting_velocities_get_the_kinetic_energy_of_the_free_degrees_of_freedom(constrained):
    from mlx_atomistic.prep.runner import _project_and_rescale_velocities

    positions = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 2.0]], dtype=np.float32
    )
    masses = np.asarray([1.0, 2.0, 12.0, 16.0], dtype=np.float32)
    temperature, boltzmann, kinetic_scale = 300.0, 0.0083, 0.01
    velocities = _project_and_rescale_velocities(
        np.random.default_rng(6).normal(size=(4, 3)).astype(np.float32),
        positions=positions,
        masses=masses,
        constraints=DistanceConstraints([[0, 1]], [1.0]) if constrained else None,
        cell=None,
        temperature=temperature,
        kinetic_energy_scale=kinetic_scale,
        boltzmann_constant=boltzmann,
    )
    kinetic = 0.5 * kinetic_scale * np.sum(masses[:, None] * velocities.astype(np.float64) ** 2)
    # Four atoms have 12 coordinates. The center of mass takes 3 and the constraint takes 1.
    freedom = 8 if constrained else 9
    assert kinetic == pytest.approx(0.5 * freedom * boltzmann * temperature, rel=1.0e-5)


def test_minimization_lowers_energy_for_harmonic_fixture(tmp_path):
    prepared = _production_fixture()
    displaced = replace(
        prepared,
        positions=np.asarray([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float32),
    )
    save_prepared_system(displaced, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, _ = build_mlx_system_from_artifact(artifact)

    result = minimize_energy(
        system.positions,
        terms,
        max_steps=20,
        step_size=0.01,
        force_tolerance=1e-5,
    )

    final_energy = float(np.asarray(result.energy_history[-1]))
    initial_energy = float(np.asarray(result.energy_history[0]))
    assert final_energy < initial_energy


@pytest.mark.parametrize(
    "blocked_term",
    ["tip5p", "opc", "advanced_water", "advanced_water_model"],
)
def test_fail_closed_water_terms_are_not_aliased_to_virtual_site(blocked_term):
    prepared = _production_fixture()
    metadata = prepared.metadata.to_json_dict()
    metadata["compatibility_report"] = {
        **metadata["compatibility_report"],
        "supported_terms": [
            *metadata["compatibility_report"]["supported_terms"],
            blocked_term,
        ],
        "required_terms": [
            *metadata["compatibility_report"]["required_terms"],
            blocked_term,
        ],
    }

    with pytest.raises(MLXCompatibilityError, match=blocked_term):
        validate_mlx_compatibility(metadata, require_production=True)


def test_reordered_virtual_site_arrays_remaps_cmap_and_custom_force_indices():
    from mlx_atomistic.artifacts import (
        _reordered_virtual_site_arrays,
        _virtual_site_layout,
        _virtual_sites_from_arrays,
    )

    # Atom 1 is a virtual site; real atoms [0, 2, 3, 4, 5, 6, 7, 8] shift to [0..7], site moves to 8
    arrays = {
        "positions": np.zeros((9, 3), dtype=np.float32),
        "virtual_site_parent_atoms": np.asarray([[0, 2, 3, 1]], dtype=np.int32),
        "virtual_site_weights": np.asarray([[0.70, 0.15, 0.15, 0.0]], dtype=np.float32),
        "virtual_site_types": np.asarray(["tip4p"], dtype=str),
        "charmm_cmap_terms": np.asarray([[0, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int32),
        "custom_force_indices": np.asarray([[2, 8]], dtype=np.int32),
    }

    layout = _virtual_site_layout(arrays)
    reordered = _reordered_virtual_site_arrays(arrays, layout)

    assert layout["permutation"].tolist() == [0, 2, 3, 4, 5, 6, 7, 8, 1]
    assert reordered["charmm_cmap_terms"].tolist() == [[0, 1, 2, 3, 4, 5, 6, 7]]
    assert reordered["custom_force_indices"].tolist() == [[1, 7]]
    assert reordered["virtual_site_parent_atoms"].tolist() == [[0, 1, 2, 8]]

    sites, site_types = _virtual_sites_from_arrays(reordered)
    assert site_types == ("tip4p_ew",)
    assert sites[0].weight1 == pytest.approx(0.70)
    assert sites[0].weight2 == pytest.approx(0.15)
    assert sites[0].weight3 == pytest.approx(0.15)

    zero_weight_arrays = {
        **reordered,
        "virtual_site_weights": np.zeros((1, 4), dtype=np.float32),
    }
    fallback_sites, _ = _virtual_sites_from_arrays(zero_weight_arrays)
    assert fallback_sites[0].weight1 == pytest.approx(0.78664654, rel=1e-5)


def test_rigid_water_constraint_partition_handles_molecule_ids_and_adjacency():
    from mlx_atomistic.artifacts import _rigid_water_constraint_partition

    # Two rigid waters: atoms (0, 1, 2) and (4, 5, 6), with solute atom 3 in between.
    arrays = {
        "symbols": np.asarray(["O", "H", "H", "C", "O", "H", "H"], dtype=str),
        "water_mask": np.asarray([True, True, True, False, True, True, True], dtype=bool),
        "molecule_ids": np.asarray([2, 2, 2, 1, 0, 0, 0], dtype=np.int32),
    }
    pairs = np.asarray(
        [[0, 1], [0, 2], [1, 2], [4, 5], [4, 6], [5, 6]],
        dtype=np.int32,
    )
    distances = np.asarray([0.9572, 0.9572, 1.5139, 0.9572, 0.9572, 1.5139], dtype=np.float32)

    with_mids = _rigid_water_constraint_partition(arrays, pairs, distances, system_atom_count=7)
    assert with_mids is not None
    waters, water_rows, d_oh, d_hh = with_mids
    assert waters.tolist() == [[4, 5, 6], [0, 1, 2]]
    assert sorted(water_rows.tolist()) == [0, 1, 2, 3, 4, 5]
    assert d_oh == pytest.approx(0.9572)
    assert d_hh == pytest.approx(1.5139)

    without_mids = _rigid_water_constraint_partition(
        {"symbols": arrays["symbols"], "water_mask": arrays["water_mask"]},
        pairs,
        distances,
        system_atom_count=7,
    )
    assert without_mids is not None
    assert without_mids[0].tolist() == [[0, 1, 2], [4, 5, 6]]

    # Mixed water/non-water molecule_id must still fail closed.
    mixed = {
        **arrays,
        "molecule_ids": np.asarray([0, 0, 0, 0, 1, 1, 1], dtype=np.int32),
    }
    assert _rigid_water_constraint_partition(mixed, pairs, distances, system_atom_count=7) is None


def test_build_mlx_system_reuses_force_topology_without_virtual_sites(tmp_path):
    prepared = _production_fixture()
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)

    system, terms, _ = build_mlx_system_from_artifact(artifact)
    nonbonded = next(term for term in terms if term.name == "nonbonded")

    assert system.virtual_sites is None
    assert system.topology is nonbonded.topology


@pytest.mark.parametrize(
    ("array_name", "bad_value"),
    [
        ("charmm_cmap_terms", np.asarray([[-1, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)),
        ("charmm_cmap_terms", np.asarray([[0, 1, 2, 3, 4, 5, 6, 8]], dtype=np.int32)),
        ("urey_bradley_terms", np.asarray([[-1, 1, 2]], dtype=np.int32)),
        ("urey_bradley_terms", np.asarray([[0, 1, 8]], dtype=np.int32)),
    ],
)
def test_charmm_artifact_load_rejects_out_of_bounds_atom_indices(
    tmp_path,
    array_name,
    bad_value,
):
    save_prepared_system(_charmm_artifact_fixture(), tmp_path)
    _replace_npz_array(tmp_path, array_name, bad_value)

    with pytest.raises(MLXCompatibilityError, match=f"{array_name}.*outside"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


@pytest.mark.parametrize("indices", [[[-1, 1]], [[0, 8]]])
def test_custom_force_artifact_validation_rejects_out_of_bounds_atom_indices(indices):
    from mlx_atomistic.artifacts import _validate_requested_term_arrays

    metadata = {
        "compatibility_report": {
            "supported_terms": ["custom_force"],
            "required_terms": ["custom_force"],
        }
    }
    arrays = {
        "positions": np.zeros((8, 3), dtype=np.float32),
        "custom_force_indices": np.asarray(indices, dtype=np.int32),
    }

    with pytest.raises(MLXCompatibilityError, match="custom_force_indices.*outside"):
        _validate_requested_term_arrays(metadata, arrays)

    arrays["custom_force_indices"] = np.asarray([[0, 7]], dtype=np.int32)
    _validate_requested_term_arrays(metadata, arrays)


@pytest.mark.parametrize(
    ("bad_indices", "match"),
    [
        (np.asarray([[0.0, np.nan]], dtype=np.float64), "finite integer"),
        (np.asarray([[0.0, 1.5]], dtype=np.float64), "finite integer"),
        (np.asarray([[True, False]], dtype=bool), "finite integer"),
        (np.asarray([[0 + 0j, 1 + 0j]], dtype=np.complex128), "finite integer"),
        (np.asarray([[None, 1]], dtype=object), "finite integer"),
        (np.asarray([[0, 2**32]], dtype=np.int64), "outside"),
    ],
)
def test_validate_term_atom_indices_checks_raw_array_before_int32_narrowing(
    bad_indices,
    match,
):
    import warnings

    from mlx_atomistic.artifacts import _validate_term_atom_indices

    arrays = {"custom_force_indices": bad_indices}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(MLXCompatibilityError, match=match):
            _validate_term_atom_indices(
                arrays,
                "custom_force_indices",
                2,
                "custom_force",
                n_atoms=None,
            )


def test_build_mlx_system_from_artifact_rejects_out_of_bounds_urey_and_custom_indices(tmp_path):
    prepared = _charmm_artifact_fixture()
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)

    bad_urey_arrays = dict(artifact.arrays)
    bad_urey_arrays["urey_bradley_terms"] = np.asarray([[0, 1, 99]], dtype=np.int32)
    with pytest.raises(MLXCompatibilityError, match="urey_bradley_terms.*outside"):
        build_mlx_system_from_artifact(replace(artifact, arrays=bad_urey_arrays))

    base = _production_fixture()
    save_prepared_system(base, tmp_path / "custom")
    custom_artifact = load_prepared_mlx_artifact(tmp_path / "custom", require_production=True)
    custom_meta = dict(custom_artifact.metadata)
    report = dict(custom_meta["compatibility_report"])
    report["supported_terms"] = [*report["supported_terms"], "custom_force"]
    report["required_terms"] = [*report["required_terms"], "custom_force"]
    report.pop("supported_terms_normalized", None)
    report.pop("required_terms_normalized", None)
    custom_meta["compatibility_report"] = report
    custom_arrays = dict(custom_artifact.arrays)
    custom_arrays["custom_force_indices"] = np.asarray([[0, 99]], dtype=np.int32)
    with pytest.raises(MLXCompatibilityError, match="custom_force_indices.*outside"):
        build_mlx_system_from_artifact(
            replace(custom_artifact, metadata=custom_meta, arrays=custom_arrays)
        )
