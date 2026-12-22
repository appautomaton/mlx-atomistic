"""Gate 1 of the explicit-water ML/MM plan: exact accounting without a reference engine."""

import hashlib
import re
from dataclasses import fields, replace

import numpy as np
import pytest

from mlx_atomistic.constraints import SettleWaterConstraints
from mlx_atomistic.mlip_weights import SUPPORTED_ELEMENTS
from mlx_atomistic.prep.mlmm import (
    ACEFF2_ELEMENT_SYMBOLS,
    SoluteGeometryError,
    SoluteStripError,
    require_solute_within_cutoff,
    strip_solute_internal_terms,
)
from mlx_atomistic.prep.topology_import import _ELEMENT_SYMBOLS
from tests.helpers.mlmm_alanine import FIXTURES, REAL_CUTOFF, SOLUTE, build_from_disk
from tests.helpers.mlmm_alanine import load_full_system as _load_full_system

SOLUTE_PAIRS = {(i, j) for i in range(22) for j in range(i + 1, 22)}


@pytest.fixture(scope="module")
def full():
    return _load_full_system()


@pytest.fixture(scope="module")
def stripped(full):
    return strip_solute_internal_terms(full, SOLUTE)


def test_fixture_hashes_match_their_provenance_record():
    readme = (FIXTURES / "README.md").read_text()
    recorded = dict(re.findall(r"`([\w.-]+)` \|.*\| `([0-9a-f]{64})`", readme))
    actual = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in FIXTURES.iterdir()
        if path.name != "README.md"
    }
    assert recorded == actual


def test_row_counts_match_the_plan(full, stripped):
    expected = {
        "bonds": (2268, 2247),
        "angles": (36, 0),
        "dihedrals": (48, 0),
        "impropers": (4, 0),
        "constraints": (2259, 2247),
        "nonbonded_exception_pairs": (2345, 2478),
    }
    counts = {
        name: (len(getattr(full, name)), len(getattr(stripped, name))) for name in expected
    }
    assert counts == expected
    record = stripped.metadata.protocol_metadata["mlmm"]
    assert record["removed_rows"] == {
        "bonds": 21,
        "angles": 36,
        "dihedrals": 48,
        "rb_dihedrals": 0,
        "impropers": 4,
        "urey_bradley_terms": 0,
        "charmm_cmap_terms": 0,
        "constraints": 12,
    }
    assert record["source_solute_exception_rows"] == 98
    assert record["excluded_solute_pairs"] == 231
    assert record["max_solute_pair_distance"] == pytest.approx(8.848, abs=1e-3)


def test_solute_pairs_are_zero_rows_and_water_rows_are_unchanged(full, stripped):
    def table(system):
        columns = (
            system.nonbonded_exception_charge_product,
            system.nonbonded_exception_sigma,
            system.nonbonded_exception_epsilon,
        )
        pairs = map(tuple, np.sort(system.nonbonded_exception_pairs, axis=1).tolist())
        return dict(zip(pairs, zip(*(c.tolist() for c in columns), strict=True), strict=True))

    before, after = table(full), table(stripped)
    assert {pair: after[pair] for pair in SOLUTE_PAIRS} == dict.fromkeys(SOLUTE_PAIRS, (0.0,) * 3)
    assert {k: v for k, v in after.items() if k not in SOLUTE_PAIRS} == {
        k: v for k, v in before.items() if k not in SOLUTE_PAIRS
    }
    for name in ("bonds", "bond_k", "bond_length", "constraints", "constraint_distance"):
        index = "bonds" if name.startswith("bond") else "constraints"
        water = ~np.isin(getattr(full, index), SOLUTE).any(axis=1)
        np.testing.assert_array_equal(getattr(stripped, name), getattr(full, name)[water])


def test_only_accounted_arrays_change(full, stripped):
    changed = {
        field.name
        for field in fields(full)
        if field.name != "metadata"
        and not np.array_equal(getattr(full, field.name), getattr(stripped, field.name))
    }
    assert changed == {
        *("bonds", "bond_k", "bond_length"),
        *("angles", "angle_k", "angle_theta"),
        *("dihedrals", "dihedral_k", "dihedral_periodicity", "dihedral_phase"),
        *("impropers", "improper_k", "improper_periodicity", "improper_phase"),
        *("constraints", "constraint_distance", "restraint_mask"),
        *("nonbonded_exception_pairs", "nonbonded_exception_charge_product"),
        *("nonbonded_exception_sigma", "nonbonded_exception_epsilon"),
    }
    assert np.asarray(full.restraint_mask)[SOLUTE].all()
    assert not np.asarray(stripped.restraint_mask).any()


def test_runtime_excludes_every_solute_pair_and_keeps_only_water_constraints(stripped, tmp_path):
    system, terms, constraints = build_from_disk(stripped, tmp_path)
    assert [term.name for term in terms] == ["bond", "nonbonded"]
    assert not np.isin(np.asarray(terms[0].bonds), SOLUTE).any()
    nonbonded = terms[1]
    assert nonbonded.topology.exclusion_set >= SOLUTE_PAIRS
    assert len(nonbonded.topology.exclusion_set) == 2478
    exceptions = np.asarray(nonbonded.exception_pairs)
    inside = np.isin(exceptions, SOLUTE).all(axis=1)
    assert inside.sum() == 231
    assert not np.asarray(nonbonded.exception_charge_products)[inside].any()
    assert not np.asarray(nonbonded.exception_epsilon)[inside].any()
    assert isinstance(constraints, SettleWaterConstraints)
    assert np.asarray(constraints.waters).shape == (749, 3)
    assert not np.isin(np.asarray(constraints.waters), SOLUTE).any()
    np.testing.assert_array_equal(np.asarray(system.masses), np.asarray(stripped.masses))


def test_charmm_and_gromacs_solute_terms_are_removed(full):
    report = dict(full.metadata.compatibility_report)
    for key in ("supported_terms", "required_terms"):
        report[key] = [*report[key], "rb_dihedral", "urey_bradley", "charmm_cmap"]
    system = replace(
        full,
        metadata=replace(full.metadata, compatibility_report=report),
        rb_dihedrals=np.array([[4, 6, 8, 14]], dtype=np.int32),
        **{f"rb_c{i}": np.ones(1, dtype=np.float32) for i in range(6)},
        urey_bradley_terms=np.array([[4, 6, 8]], dtype=np.int32),
        urey_bradley_k=np.ones(1, dtype=np.float32),
        urey_bradley_distance=np.ones(1, dtype=np.float32),
        charmm_cmap_terms=np.array([[4, 6, 8, 14, 6, 8, 14, 16]], dtype=np.int32),
        charmm_cmap_grid_indices=np.zeros(1, dtype=np.int32),
        charmm_cmap_grids=np.ones((1, 4, 4), dtype=np.float32),
    )
    result = strip_solute_internal_terms(system, SOLUTE)
    for name in ("rb_dihedrals", "rb_c0", "rb_c5", "urey_bradley_terms", "urey_bradley_k"):
        assert len(getattr(result, name)) == 0
    assert len(result.charmm_cmap_terms) == len(result.charmm_cmap_grids) == 0
    assert set(result.metadata.compatibility_report["required_terms"]) == {
        *("nonbonded_lj_coulomb", "harmonic_bond", "nonbonded_exception"),
        *("distance_constraint", "pme"),
    }


def _with(system, **arrays):
    return replace(system, **{name: np.asarray(value) for name, value in arrays.items()})


def _edited(array, index, value):
    copy = np.array(array)
    copy[index] = value
    return copy


@pytest.mark.parametrize(
    ("change", "solute", "message"),
    [
        (lambda s: s, SOLUTE[:-1], "mixes solute and environment"),
        (lambda s: s, np.arange(25), "do not connect"),
        (lambda s: s, [0, 0], "unique"),
        (lambda s: s, [], "nonempty"),
        (lambda s: s, [0.0, 1.0], "integer"),
        (lambda s: _with(s, bonds=_edited(s.bonds, 0, [0, 22])), SOLUTE, "bonds row 0"),
        (
            lambda s: _with(s, constraints=_edited(s.constraints, 0, [0, 22])),
            SOLUTE,
            "constraints row 0",
        ),
        (
            lambda s: _with(
                s,
                nonbonded_exception_pairs=_edited(s.nonbonded_exception_pairs, 0, [0, 22]),
            ),
            SOLUTE,
            "nonbonded_exception_pairs row 0",
        ),
        (lambda s: _with(s, molecule_ids=_edited(s.molecule_ids, 22, 0)), SOLUTE, "one complete"),
        (lambda s: _with(s, charges=_edited(s.charges, 0, 1.0)), SOLUTE, "charge must be zero"),
        (lambda s: _with(s, symbols=_edited(s.symbols, 0, "K")), SOLUTE, "elements"),
        (
            lambda s: _with(s, hmr_original_masses=np.asarray(s.masses, dtype=np.float64) + 1.0),
            SOLUTE,
            "repartitioned",
        ),
        (
            lambda s: _with(s, gbsa_radius=np.ones(2269), gbsa_scale=np.ones(2269)),
            SOLUTE,
            "gbsa_radius",
        ),
        (lambda s: _with(s, nonbonded_pairs=np.array([[0, 5]])), SOLUTE, "nonbonded_pairs"),
        (
            lambda s: _with(
                s,
                nbfix_pairs=np.array([[0, 30]]),
                nbfix_sigma=np.ones(1),
                nbfix_epsilon=np.ones(1),
            ),
            SOLUTE,
            "nbfix_pairs",
        ),
    ],
)
def test_unsafe_systems_are_rejected(full, change, solute, message):
    with pytest.raises((SoluteStripError, SoluteGeometryError), match=message):
        strip_solute_internal_terms(change(full), solute)


def test_undeclared_force_terms_and_missing_pme_are_rejected(full):
    report = dict(full.metadata.compatibility_report)
    report["required_terms"] = [*report["required_terms"], "soft_core_lj"]
    softened = replace(full, metadata=replace(full.metadata, compatibility_report=report))
    with pytest.raises(SoluteStripError, match="soft_core_lj"):
        strip_solute_internal_terms(softened, SOLUTE)
    names = ("mesh_shape", "alpha", "real_cutoff", "assignment_order", "charge_tolerance")
    names += ("deconvolve_assignment", "background_policy")
    cutoff_only = _with(full, **{f"pme_{name}": [] for name in names})
    with pytest.raises(SoluteStripError, match="configure PME"):
        strip_solute_internal_terms(cutoff_only, SOLUTE)


def test_stretched_solute_and_oversized_cutoff_are_rejected(full):
    stretched = np.array(full.positions)
    axis = stretched[20] - stretched[0]
    stretched[16:22] += 5.0 * axis / np.linalg.norm(axis)
    with pytest.raises(SoluteGeometryError, match=r"solute atoms \d+ and \d+ are 1\d\.\d+ apart"):
        strip_solute_internal_terms(_with(full, positions=stretched), SOLUTE)
    with pytest.raises(SoluteGeometryError, match="half the shortest box edge"):
        strip_solute_internal_terms(_with(full, pme_real_cutoff=[16.0]), SOLUTE)


def test_cutoff_check_boundary_is_strict(full):
    def extent(cutoff):
        bonds = np.asarray(full.bonds)[np.isin(full.bonds, SOLUTE).all(axis=1)]
        return require_solute_within_cutoff(
            full.positions, SOLUTE, bonds, cell_lengths=full.cell_lengths, real_cutoff=cutoff
        )

    largest = extent(REAL_CUTOFF)
    assert extent(np.nextafter(largest, np.inf)) == largest
    with pytest.raises(SoluteGeometryError, match="not below real_cutoff"):
        extent(largest)


def test_wrapping_solute_atoms_does_not_change_the_extent(full):
    shifts = np.random.default_rng(3).integers(-2, 3, size=(22, 3))
    wrapped = np.array(full.positions, dtype=np.float64)
    wrapped[SOLUTE] += shifts * np.asarray(full.cell_lengths)
    result = strip_solute_internal_terms(_with(full, positions=wrapped), SOLUTE)
    assert result.metadata.protocol_metadata["mlmm"]["max_solute_pair_distance"] == pytest.approx(
        8.848018, abs=2e-5
    )


def test_selection_order_is_recorded_and_does_not_change_the_system(full, stripped):
    reordered = strip_solute_internal_terms(full, SOLUTE[::-1])
    assert reordered.metadata.protocol_metadata["mlmm"]["solute_indices"] == SOLUTE[::-1].tolist()
    np.testing.assert_array_equal(
        reordered.nonbonded_exception_pairs, stripped.nonbonded_exception_pairs
    )


def test_allowed_elements_match_the_converted_checkpoint():
    assert {_ELEMENT_SYMBOLS[z] for z in SUPPORTED_ELEMENTS} == ACEFF2_ELEMENT_SYMBOLS
