"""Small prepared-system contact checks without a trajectory or solver."""

from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic.prep import audit_pocket_environment, synthetic_prepared_system


def _pocket():
    base = synthetic_prepared_system()
    xyz = np.zeros((6, 3), dtype=np.float32)
    xyz[:, 0] = [0.5, 1.0, 2.0, 9.5, 5.0, 9.0]
    return replace(
        base,
        metadata=replace(
            base.metadata,
            units={"coordinates": "angstrom", "charge": "elementary_charge"},
        ),
        symbols=np.array(["O", "N", "H", "Na", "Cl", "O"]),
        atom_names=np.array(["OH", "ND1", "HD1", "NA", "CL", "O"]),
        atom_types=np.array(["O", "N", "H", "Na", "Cl", "O"]),
        residue_names=np.array(["CR2", "HIS", "HIS", "NA", "CL", "HOH"]),
        residue_ids=np.array([66, 147, 147, 1, 2, 3]),
        chain_ids=np.array(["A", "A", "A", "I", "I", "W"]),
        positions=xyz,
        reference_positions=xyz.copy(),
        velocities=np.zeros_like(xyz),
        masses=np.array([16.0, 14.0, 1.0, 23.0, 35.0, 16.0]),
        charges=np.array([0.0, 0.0, 0.0, 1.0, -1.0, 0.0]),
        sigma=np.ones(6),
        epsilon=np.ones(6),
        ligand_mask=np.array([True, False, False, False, False, False]),
        receptor_mask=np.array([False, True, True, False, False, False]),
        restraint_mask=np.zeros(6, dtype=bool),
        ion_mask=np.array([False, False, False, True, True, False]),
        water_mask=np.array([False, False, False, False, False, True]),
        # The 1-3 harmonic term is not a covalent O-H bond.
        bonds=np.array([[0, 2]], dtype=np.int32),
        bond_length=np.array([2.14]),
        constraints=np.array([[2, 1]], dtype=np.int32),
        constraint_distance=np.array([1.0]),
        cell_lengths=np.full(3, 10.0),
    )


def test_contacts_are_periodic_and_distinguish_hydrogens_from_urey_bradley():
    prepared = _pocket()
    original = prepared.positions.copy()
    report = audit_pocket_environment(prepared, [0], radius_angstrom=1.5)
    sodium, chloride = report["ions"]
    assert sodium["index"] == 3 and sodium["near_pocket"]
    assert sodium["distance_angstrom"] == 1.0 and sodium["receptor_heavy_count"] == 1
    assert not chloride["near_pocket"]
    assert [row["index"] for row in report["water_oxygens"]] == [5]
    assert [(r["atom_name"], r["hydrogen_name"]) for r in report["polar_hydrogens"]] == [
        ("ND1", "HD1")
    ]
    assert report["solvation"] is None
    np.testing.assert_array_equal(prepared.positions, original)
    finite = replace(prepared, cell_lengths=np.array([]))
    assert not audit_pocket_environment(finite, [0], radius_angstrom=1.5)["ions"][0]["near_pocket"]


def test_unknown_selections_or_geometry_are_not_silent_absence():
    prepared = _pocket()
    for anchors in ([], [0, 0], [True], [-1], [6], [3], [5]):
        with pytest.raises(ValueError):
            audit_pocket_environment(prepared, anchors)
    with pytest.raises(ValueError, match="masks"):
        audit_pocket_environment(replace(prepared, ion_mask=np.array([], dtype=bool)), [0])
    skew = np.array([[10.0, 0, 0], [1.0, 10.0, 0], [0, 0, 10.0]])
    with pytest.raises(ValueError, match="orthorhombic"):
        audit_pocket_environment(
            replace(prepared, cell_matrix=skew, cell_lengths=np.array([])), [0]
        )
