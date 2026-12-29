"""Unit tests for fixed-topology hydrogen-bond site selection from PreparedSystem."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from mlx_atomistic import HBondPathQuery, _admission
from mlx_atomistic.prep import (
    HBondSelection,
    hbond_selection_from_prepared,
)
from mlx_atomistic.prep.hmr import apply_hydrogen_mass_repartitioning
from mlx_atomistic.prep.schema import (
    ARTIFACT_VERSION,
    PreparedSystem,
    PreparedSystemMetadata,
    empty_indices,
)


def _physical_metadata(
    *,
    coordinates: str = "angstrom",
    length: str | None = None,
    compatibility_report: dict | None = None,
    protocol_metadata: dict | None = None,
) -> PreparedSystemMetadata:
    units: dict[str, str] = {
        "mass": "dalton",
        "charge": "elementary_charge",
        "energy": "kilojoule_per_mole",
        "time": "picosecond",
        "temperature": "kelvin",
    }
    if coordinates:
        units["coordinates"] = coordinates
    if length is not None:
        units["length"] = length
    return PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        created_at="2026-12-28T00:00:00Z",
        source={"kind": "unit_test"},
        selections={},
        units=units,
        parameter_source="test_hbond_selection",
        compatibility_report={} if compatibility_report is None else dict(compatibility_report),
        warnings=[],
        protocol_metadata={} if protocol_metadata is None else dict(protocol_metadata),
    )


def _peptide_water_fixture(
    *,
    coordinates_unit: str = "angstrom",
    bond_rows: list[tuple[int, int]] | None = None,
    bond_lengths_a: list[float] | None = None,
    constraint_rows: list[tuple[int, int]] | None = None,
    constraint_lengths_a: list[float] | None = None,
    angle_rows: list[tuple[int, int, int]] | None = None,
    water_resname: str = "HOH",
    include_water_mask: bool = True,
    include_ion: bool = False,
) -> PreparedSystem:
    """Build a compact explicit-H solute + water (+ optional ion) system.

    Atom layout (15 atoms without ions, 18 with ions):
      0: N   (backbone amide N, residue 1 ALA)
      1: H   (amide H on atom 0)
      2: CA  (C, residue 1 ALA)
      3: HA  (H on atom 2, C-H non-donor by default)
      4: C   (carbonyl C, residue 1 ALA)
      5: O   (carbonyl O acceptor, residue 1 ALA)
      6: NZ  (protonated lysine N+, residue 2 LYS)
      7: HZ1 (H on atom 6)
      8: HZ2 (H on atom 6)
      9: ND1 (unprotonated imidazole N, residue 3 HID, bonded to CA/CE1)
     10: OG  (hydroxyl O, residue 4 SER, bonded to CA=2 and HG=11)
     11: HG  (H on atom 10)
     12: OW  (water O, residue 10)
     13: HW1 (water H1 on atom 12)
     14: HW2 (water H2 on atom 12)
    """
    scale = 0.1 if coordinates_unit in {"nm", "nanometer"} else 1.0
    symbols = ["N", "H", "C", "H", "C", "O", "N", "H", "H", "N", "O", "H", "O", "H", "H"]
    atom_names = [
        "N",
        "H",
        "CA",
        "HA",
        "C",
        "O",
        "NZ",
        "HZ1",
        "HZ2",
        "ND1",
        "OG",
        "HG",
        "O",
        "H1",
        "H2",
    ]
    residue_names = [
        "ALA",
        "ALA",
        "ALA",
        "ALA",
        "ALA",
        "ALA",
        "LYS",
        "LYS",
        "LYS",
        "HID",
        "SER",
        "SER",
        water_resname,
        water_resname,
        water_resname,
    ]
    residue_ids = [1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 4, 4, 10, 10, 10]
    chain_ids = ["A"] * 12 + ["W"] * 3
    masses = [
        14.007,
        1.008,
        12.011,
        1.008,
        12.011,
        15.999,
        14.007,
        1.008,
        1.008,
        14.007,
        15.999,
        1.008,
        15.999,
        1.008,
        1.008,
    ]
    charges = [
        -0.40,
        0.30,
        0.10,
        0.05,
        0.50,
        -0.55,
        -0.30,
        0.33,
        0.33,
        -0.36,
        -0.65,
        0.42,
        -0.834,
        0.417,
        0.417,
    ]
    receptor_mask = [True] * 12 + [False] * 3
    water_mask = [False] * 12 + [True] * 3
    ion_mask = [False] * 15

    default_bonds = [
        (0, 2),
        (2, 4),
        (4, 5),
        (2, 6),
        (4, 9),
        (2, 10),
        (0, 1),
        (2, 3),
        (6, 7),
        (6, 8),
        (10, 11),
    ]
    default_bond_lengths = [1.46, 1.52, 1.23, 1.49, 1.38, 1.42, 1.01, 1.09, 1.01, 1.01, 0.96]
    default_constraints = [(12, 13), (12, 14), (13, 14)]
    default_constraint_lengths = [0.9572, 0.9572, 1.5139]

    if include_ion:
        # Append a flagged hydroxide-like oxygen ion (15, 16) and chloride ion (17)
        # to verify flagged ions are excluded from both donors and O acceptors.
        symbols.extend(["O", "H", "Cl"])
        atom_names.extend(["O1", "H1", "CL"])
        residue_names.extend(["OH", "OH", "CL"])
        residue_ids.extend([20, 20, 21])
        chain_ids.extend(["I", "I", "I"])
        masses.extend([15.999, 1.008, 35.45])
        charges.extend([-1.40, 0.40, -1.00])
        receptor_mask.extend([False, False, False])
        water_mask.extend([False, False, False])
        ion_mask.extend([True, True, True])
        default_bonds.append((15, 16))
        default_bond_lengths.append(0.97)

    n_atoms = len(symbols)
    bonds_use = default_bonds if bond_rows is None else bond_rows
    blen_use = default_bond_lengths if bond_lengths_a is None else bond_lengths_a
    cons_use = default_constraints if constraint_rows is None else constraint_rows
    clen_use = default_constraint_lengths if constraint_lengths_a is None else constraint_lengths_a
    ang_use = [] if angle_rows is None else angle_rows

    # Deliberately scramble instantaneous positions so any coordinate-based
    # bond guessing would get completely wrong connectivity.
    rng = np.random.default_rng(20261228)
    positions = (rng.uniform(-25.0, 25.0, size=(n_atoms, 3)) * scale).astype(np.float32)

    bonds_arr = (
        np.asarray(bonds_use, dtype=np.int32).reshape((-1, 2)) if bonds_use else empty_indices(2)
    )
    cons_arr = (
        np.asarray(cons_use, dtype=np.int32).reshape((-1, 2)) if cons_use else empty_indices(2)
    )
    angles_arr = (
        np.asarray(ang_use, dtype=np.int32).reshape((-1, 3)) if ang_use else empty_indices(3)
    )

    return PreparedSystem(
        metadata=_physical_metadata(coordinates=coordinates_unit),
        symbols=np.asarray(symbols, dtype=str),
        atom_names=np.asarray(atom_names, dtype=str),
        atom_types=np.asarray(symbols, dtype=str),
        residue_names=np.asarray(residue_names, dtype=str),
        residue_ids=np.asarray(residue_ids, dtype=np.int32),
        chain_ids=np.asarray(chain_ids, dtype=str),
        positions=positions,
        velocities=np.zeros((n_atoms, 3), dtype=np.float32),
        masses=np.asarray(masses, dtype=np.float32),
        charges=np.asarray(charges, dtype=np.float32),
        sigma=np.full((n_atoms,), 3.0 * scale, dtype=np.float32),
        epsilon=np.full((n_atoms,), 0.1, dtype=np.float32),
        bonds=bonds_arr,
        bond_k=np.full((bonds_arr.shape[0],), 300.0, dtype=np.float32),
        bond_length=(np.asarray(blen_use, dtype=np.float32) * scale),
        angles=angles_arr,
        angle_k=np.full((angles_arr.shape[0],), 50.0, dtype=np.float32),
        angle_theta=np.full((angles_arr.shape[0],), 1.91, dtype=np.float32),
        dihedrals=empty_indices(4),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.float32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        nonbonded_pairs=empty_indices(2),
        ligand_mask=np.zeros((n_atoms,), dtype=bool),
        receptor_mask=np.asarray(receptor_mask, dtype=bool),
        restraint_mask=np.zeros((n_atoms,), dtype=bool),
        reference_positions=positions.copy(),
        constraints=cons_arr,
        constraint_distance=(np.asarray(clen_use, dtype=np.float32) * scale),
        water_mask=(
            np.asarray(water_mask, dtype=bool) if include_water_mask else np.asarray([], dtype=bool)
        ),
        ion_mask=(np.asarray(ion_mask, dtype=bool) if include_ion else np.asarray([], dtype=bool)),
    )


def _permute_prepared(prepared: PreparedSystem, perm: np.ndarray) -> PreparedSystem:
    """Apply atom permutation ``new_array[i] = old_array[perm[i]]``."""
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)

    def remap_pairs(arr: np.ndarray) -> np.ndarray:
        if arr.size == 0:
            return arr
        return inv[arr].astype(np.int32)

    return replace(
        prepared,
        symbols=prepared.symbols[perm],
        atom_names=prepared.atom_names[perm],
        atom_types=prepared.atom_types[perm],
        residue_names=prepared.residue_names[perm],
        residue_ids=prepared.residue_ids[perm],
        chain_ids=prepared.chain_ids[perm],
        positions=prepared.positions[perm],
        velocities=prepared.velocities[perm],
        masses=prepared.masses[perm],
        charges=prepared.charges[perm],
        sigma=prepared.sigma[perm],
        epsilon=prepared.epsilon[perm],
        bonds=remap_pairs(prepared.bonds),
        angles=remap_pairs(prepared.angles),
        constraints=remap_pairs(prepared.constraints),
        ligand_mask=prepared.ligand_mask[perm],
        receptor_mask=prepared.receptor_mask[perm],
        restraint_mask=prepared.restraint_mask[perm],
        reference_positions=prepared.reference_positions[perm],
        water_mask=prepared.water_mask[perm] if prepared.water_mask.size else prepared.water_mask,
        ion_mask=prepared.ion_mask[perm] if prepared.ion_mask.size else prepared.ion_mask,
    )


def test_default_roles_exclude_amide_and_protonated_nitrogen_acceptors() -> None:
    prepared = _peptide_water_fixture()
    sites = hbond_selection_from_prepared(prepared)

    expected_dh = np.asarray(
        [
            [0, 1],
            [6, 7],
            [6, 8],
            [10, 11],
            [12, 13],
            [12, 14],
        ],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(sites.donor_hydrogen_pairs, expected_dh)
    # Only oxygens (5 carbonyl O, 10 Ser OG, 12 water O) are automatic acceptors.
    # Amide N (0), protonated LYS NZ (6), and unprotonated HID ND1 (9) are excluded by default.
    np.testing.assert_array_equal(sites.acceptors, np.asarray([5, 10, 12], dtype=np.int64))
    assert sites.water_oxygens is not None
    np.testing.assert_array_equal(sites.water_oxygens, np.asarray([12], dtype=np.int64))
    assert sites.n_atoms == 15
    assert "donor_elements=N+O" in sites.role_policy
    assert "acceptor_elements=O" in sites.role_policy

    # Restricting donor_elements to ("O",) keeps only Ser OG-HG and water O-H pairs.
    o_only = hbond_selection_from_prepared(prepared, donor_elements=("O",))
    np.testing.assert_array_equal(
        o_only.donor_hydrogen_pairs,
        np.asarray([[10, 11], [12, 13], [12, 14]], dtype=np.int64),
    )
    assert "donor_elements=O" in o_only.role_policy


def test_explicit_acceptor_overrides_and_flagged_ions() -> None:
    prepared = _peptide_water_fixture(include_ion=True)
    # Flagged ion atoms 15 (O) and 16 (H) must be excluded from automatic donors and O acceptors.
    base = hbond_selection_from_prepared(prepared)
    assert 15 not in base.acceptors.tolist()
    assert 15 not in base.donor_hydrogen_pairs[:, 0].tolist()

    # Explicitly add unprotonated HID ND1 (9) and exclude carbonyl O (5), with duplicate inputs.
    overridden = hbond_selection_from_prepared(
        prepared,
        extra_acceptors=[9, 9],
        excluded_acceptors=[5],
    )
    np.testing.assert_array_equal(overridden.acceptors, np.asarray([9, 10, 12], dtype=np.int64))
    assert overridden.role_counts["extra_acceptors"] == 1
    assert overridden.role_counts["excluded_acceptors"] == 1

    # Reject bools, floats, out-of-range indices, hydrogens, and conflicting add+exclude.
    with pytest.raises(ValueError, match="extra_acceptors"):
        hbond_selection_from_prepared(prepared, extra_acceptors=[True])
    with pytest.raises(ValueError, match="extra_acceptors"):
        hbond_selection_from_prepared(prepared, extra_acceptors=[1.5])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="outside"):
        hbond_selection_from_prepared(prepared, extra_acceptors=[-1])
    with pytest.raises(ValueError, match="outside"):
        hbond_selection_from_prepared(prepared, excluded_acceptors=[prepared.atom_count])
    with pytest.raises(ValueError, match="hydrogen"):
        hbond_selection_from_prepared(prepared, extra_acceptors=[1])
    with pytest.raises(ValueError, match="hydrogen"):
        hbond_selection_from_prepared(prepared, excluded_acceptors=[13])
    with pytest.raises(ValueError, match="conflicting"):
        hbond_selection_from_prepared(prepared, extra_acceptors=[9], excluded_acceptors=[9])


def test_bonds_constraints_reversed_duplicated_units_and_13_springs() -> None:
    baseline = hbond_selection_from_prepared(_peptide_water_fixture())

    all_edges = [
        (0, 2),
        (2, 4),
        (4, 5),
        (2, 6),
        (4, 9),
        (2, 10),
        (1, 0),  # reversed N-H
        (3, 2),  # reversed C-H
        (7, 6),  # reversed NZ-HZ1
        (6, 8),
        (11, 10),  # reversed OG-HG
        (13, 12),  # reversed water O-H1
        (14, 12),  # reversed water O-H2
        (13, 14),  # rigid water H-H leg in bonds
        (2, 11),  # orphan 1-3 C...HG Urey-Bradley spring with no angle row!
        (0, 3),  # angle-backed 1-3 N...HA spring
    ]
    all_lengths = [
        1.46,
        1.52,
        1.23,
        1.49,
        1.38,
        1.42,
        1.01,
        1.09,
        1.01,
        1.01,
        0.96,
        0.9572,
        0.9572,
        1.5139,
        1.98,
        2.05,
    ]

    # 1) Bond-only with reversed X-H, water H-H in bonds, and orphan + angle-backed 1-3 springs.
    bond_only = hbond_selection_from_prepared(
        _peptide_water_fixture(
            bond_rows=all_edges,
            bond_lengths_a=all_lengths,
            constraint_rows=[],
            constraint_lengths_a=[],
            angle_rows=[(0, 2, 3)],
        )
    )
    np.testing.assert_array_equal(bond_only.donor_hydrogen_pairs, baseline.donor_hydrogen_pairs)
    np.testing.assert_array_equal(bond_only.acceptors, baseline.acceptors)
    assert bond_only.water_oxygens is not None and baseline.water_oxygens is not None
    np.testing.assert_array_equal(bond_only.water_oxygens, baseline.water_oxygens)

    # 2) Constraint-only for all X-H and H-H pairs (heavy backbone stays in bonds).
    heavy_bonds = [(0, 2), (2, 4), (4, 5), (2, 6), (4, 9), (2, 10)]
    heavy_lengths = [1.46, 1.52, 1.23, 1.49, 1.38, 1.42]
    xh_constraints = [
        (1, 0),
        (3, 2),
        (7, 6),
        (8, 6),
        (11, 10),
        (13, 12),
        (14, 12),
        (13, 14),
        (2, 11),
    ]
    xh_clengths = [1.01, 1.09, 1.01, 1.01, 0.96, 0.9572, 0.9572, 1.5139, 1.98]
    constraint_only = hbond_selection_from_prepared(
        _peptide_water_fixture(
            bond_rows=heavy_bonds,
            bond_lengths_a=heavy_lengths,
            constraint_rows=xh_constraints,
            constraint_lengths_a=xh_clengths,
        )
    )
    np.testing.assert_array_equal(
        constraint_only.donor_hydrogen_pairs,
        baseline.donor_hydrogen_pairs,
    )
    assert constraint_only.water_oxygens is not None
    np.testing.assert_array_equal(constraint_only.water_oxygens, baseline.water_oxygens)

    # 3) Duplicated across both bonds and constraints, and in nanometer units.
    duplicated_nm = hbond_selection_from_prepared(
        _peptide_water_fixture(
            coordinates_unit="nm",
            bond_rows=all_edges + [(0, 1)],
            bond_lengths_a=all_lengths + [1.01],
            constraint_rows=xh_constraints,
            constraint_lengths_a=xh_clengths,
        )
    )
    np.testing.assert_array_equal(duplicated_nm.donor_hydrogen_pairs, baseline.donor_hydrogen_pairs)
    assert duplicated_nm.water_oxygens is not None
    np.testing.assert_array_equal(duplicated_nm.water_oxygens, baseline.water_oxygens)
    assert duplicated_nm.provenance["length_unit"] == "nm"


def test_hmr_and_topology_permutation_invariance() -> None:
    prepared = _peptide_water_fixture(
        bond_rows=[
            (0, 2),
            (2, 4),
            (4, 5),
            (2, 6),
            (4, 9),
            (2, 10),
            (0, 1),
            (2, 3),
            (6, 7),
            (6, 8),
            (10, 11),
            (12, 13),
            (12, 14),
        ],
        bond_lengths_a=[
            1.46,
            1.52,
            1.23,
            1.49,
            1.38,
            1.42,
            1.01,
            1.09,
            1.01,
            1.01,
            0.96,
            0.9572,
            0.9572,
        ],
        constraint_rows=[(0, 1), (2, 3), (6, 7), (6, 8), (10, 11), (12, 13), (12, 14), (13, 14)],
        constraint_lengths_a=[1.01, 1.09, 1.01, 1.01, 0.96, 0.9572, 0.9572, 1.5139],
    )
    base = hbond_selection_from_prepared(prepared)

    hmr_prepared = apply_hydrogen_mass_repartitioning(prepared)
    hmr_sites = hbond_selection_from_prepared(hmr_prepared)
    assert hmr_sites.provenance["hmr_active"] is True
    np.testing.assert_array_equal(hmr_sites.donor_hydrogen_pairs, base.donor_hydrogen_pairs)
    np.testing.assert_array_equal(hmr_sites.acceptors, base.acceptors)
    assert hmr_sites.water_oxygens is not None and base.water_oxygens is not None
    np.testing.assert_array_equal(hmr_sites.water_oxygens, base.water_oxygens)

    # Permute all atom indices randomly and verify exact index remapping.
    rng = np.random.default_rng(99)
    perm = rng.permutation(prepared.atom_count)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    permuted_sites = hbond_selection_from_prepared(_permute_prepared(prepared, perm))

    remapped_dh = inv[base.donor_hydrogen_pairs]
    remapped_dh = remapped_dh[np.lexsort((remapped_dh[:, 1], remapped_dh[:, 0]))]
    np.testing.assert_array_equal(permuted_sites.donor_hydrogen_pairs, remapped_dh)
    np.testing.assert_array_equal(permuted_sites.acceptors, np.sort(inv[base.acceptors]))
    assert permuted_sites.water_oxygens is not None
    np.testing.assert_array_equal(permuted_sites.water_oxygens, np.sort(inv[base.water_oxygens]))
    assert permuted_sites.atom(chain="A", residue_id=4, atom_name="OG") == int(inv[10])


def test_water_recognition_renamed_absent_and_conflicting_masks() -> None:
    # Renamed water ("SOLV") with matching water_mask succeeds via 1 O + 2 H neutral topology.
    renamed = hbond_selection_from_prepared(_peptide_water_fixture(water_resname="SOLV"))
    assert renamed.water_oxygens is not None
    np.testing.assert_array_equal(renamed.water_oxygens, np.asarray([12], dtype=np.int64))

    # Absent water_mask (size == 0) is treated as unknown (water_oxygens is None).
    unmasked = hbond_selection_from_prepared(_peptide_water_fixture(include_water_mask=False))
    assert unmasked.water_oxygens is None
    assert "water=unknown_absent_mask" in unmasked.role_policy

    # Explicitly empty water_mask on a dry system yields an empty int64 array (shape (0,)).
    dry = _peptide_water_fixture()
    dry_trimmed = replace(
        dry,
        symbols=dry.symbols[:12],
        atom_names=dry.atom_names[:12],
        atom_types=dry.atom_types[:12],
        residue_names=dry.residue_names[:12],
        residue_ids=dry.residue_ids[:12],
        chain_ids=dry.chain_ids[:12],
        positions=dry.positions[:12],
        velocities=dry.velocities[:12],
        masses=dry.masses[:12],
        charges=dry.charges[:12],
        sigma=dry.sigma[:12],
        epsilon=dry.epsilon[:12],
        ligand_mask=dry.ligand_mask[:12],
        receptor_mask=dry.receptor_mask[:12],
        restraint_mask=dry.restraint_mask[:12],
        reference_positions=dry.reference_positions[:12],
        constraints=empty_indices(2),
        constraint_distance=np.asarray([], dtype=np.float32),
        water_mask=np.zeros((12,), dtype=bool),
    )
    dry_sites = hbond_selection_from_prepared(dry_trimmed)
    assert dry_sites.water_oxygens is not None
    assert dry_sites.water_oxygens.shape == (0,)

    # Supplied all-False water_mask when a neutral H2O molecule exists must diagnose disagreement.
    omitted_water = replace(
        _peptide_water_fixture(),
        water_mask=np.zeros((15,), dtype=bool),
    )
    with pytest.raises(ValueError, match="disagrees"):
        hbond_selection_from_prepared(omitted_water)

    # Supplied water_mask marking non-water Ser atoms or non-neutral H2O must fail closed.
    bad_mask = _peptide_water_fixture().water_mask.copy()
    bad_mask[10] = True
    with pytest.raises(ValueError, match="conflicting water_mask and receptor_mask"):
        hbond_selection_from_prepared(replace(_peptide_water_fixture(), water_mask=bad_mask))

    charged_water = _peptide_water_fixture()
    bad_charges = charged_water.charges.copy()
    bad_charges[12] = -0.10  # net charge +0.734 e on H2O
    with pytest.raises(ValueError, match="disagrees"):
        hbond_selection_from_prepared(replace(charged_water, charges=bad_charges))

    # Conflicting water_mask & ion_mask must fail closed.
    overlap_ion = np.zeros((15,), dtype=bool)
    overlap_ion[12] = True
    with pytest.raises(ValueError, match="conflicting water_mask and ion_mask"):
        hbond_selection_from_prepared(replace(_peptide_water_fixture(), ion_mask=overlap_ion))


def test_fail_closed_for_missing_or_dual_parents_isotopes_virtual_and_stripped() -> None:
    base = _peptide_water_fixture()

    # 1) Missing H parent (drop bond (10, 11) so HG at index 11 has 0 parents).
    keep = ~((base.bonds[:, 0] == 10) & (base.bonds[:, 1] == 11))
    missing_parent = replace(
        base,
        bonds=base.bonds[keep],
        bond_k=base.bond_k[keep],
        bond_length=base.bond_length[keep],
    )
    with pytest.raises(ValueError, match="missing a covalent heavy parent"):
        hbond_selection_from_prepared(missing_parent)

    # 2) Dual H parents (bond HG=11 to both OG=10 and carbonyl O=5 at covalent length 0.98 A).
    dual_bonds = np.vstack([base.bonds, np.asarray([[5, 11]], dtype=np.int32)])
    dual_k = np.append(base.bond_k, np.float32(300.0))
    dual_len = np.append(base.bond_length, np.float32(0.98))
    with pytest.raises(ValueError, match="multiple covalent heavy parents"):
        hbond_selection_from_prepared(
            replace(base, bonds=dual_bonds, bond_k=dual_k, bond_length=dual_len)
        )

    # 3) Non-positive X-H equilibrium length fails closed.
    zero_len = base.bond_length.copy()
    zero_len[-1] = 0.0
    with pytest.raises(ValueError, match="positive"):
        hbond_selection_from_prepared(replace(base, bond_length=zero_len))

    # 4) Reduced or conflicting length units fail closed.
    reduced_meta = _physical_metadata(coordinates="angstrom_like_reduced")
    with pytest.raises(ValueError, match="unsupported or reduced unit"):
        hbond_selection_from_prepared(replace(base, metadata=reduced_meta))

    conflicting_meta = _physical_metadata(coordinates="angstrom", length="nm")
    with pytest.raises(ValueError, match="conflicting length units"):
        hbond_selection_from_prepared(replace(base, metadata=conflicting_meta))

    # 5) Unresolved hydrogen isotope labels ("D", "T") fail closed.
    deuterated_syms = base.symbols.copy()
    deuterated_syms[11] = "D"
    with pytest.raises(ValueError, match="isotope"):
        hbond_selection_from_prepared(replace(base, symbols=deuterated_syms))

    # 6) Unknown chemistry at a selected site fails closed, while an unselected spectator works.
    spectator_syms = np.append(base.symbols, "?")
    spectator = replace(
        base,
        symbols=spectator_syms,
        atom_names=np.append(base.atom_names, "X1"),
        atom_types=np.append(base.atom_types, "X"),
        residue_names=np.append(base.residue_names, "LIG"),
        residue_ids=np.append(base.residue_ids, np.int32(99)),
        chain_ids=np.append(base.chain_ids, "L"),
        positions=np.vstack([base.positions, np.zeros((1, 3), dtype=np.float32)]),
        velocities=np.vstack([base.velocities, np.zeros((1, 3), dtype=np.float32)]),
        masses=np.append(base.masses, np.float32(50.0)),
        charges=np.append(base.charges, np.float32(0.0)),
        sigma=np.append(base.sigma, np.float32(3.0)),
        epsilon=np.append(base.epsilon, np.float32(0.1)),
        ligand_mask=np.append(base.ligand_mask, True),
        receptor_mask=np.append(base.receptor_mask, False),
        restraint_mask=np.append(base.restraint_mask, False),
        reference_positions=np.vstack(
            [base.reference_positions, np.zeros((1, 3), dtype=np.float32)]
        ),
        water_mask=np.append(base.water_mask, False),
    )
    assert hbond_selection_from_prepared(spectator).n_atoms == 16
    with pytest.raises(ValueError, match="unknown element chemistry"):
        hbond_selection_from_prepared(spectator, extra_acceptors=[15])

    # 7) Zero-mass sites and interleaved virtual sites fail closed.
    zero_mass = base.masses.copy()
    zero_mass[9] = 0.0
    with pytest.raises(ValueError, match="zero-mass"):
        hbond_selection_from_prepared(replace(base, masses=zero_mass))

    vs_prepared = replace(
        base,
        virtual_site_parent_atoms=np.asarray([[12, 13, 14, 9]], dtype=np.int32),
        virtual_site_weights=np.asarray([[0.7, 0.15, 0.15, 0.0]], dtype=np.float32),
        virtual_site_types=np.asarray(["three_particle_average"], dtype=str),
    )
    with pytest.raises(ValueError, match="virtual-site"):
        hbond_selection_from_prepared(vs_prepared)

    # 8) Stripped ML/MM or covalent ML/MM systems fail closed.
    stripped_meta = _physical_metadata(
        protocol_metadata={"covalent_mlmm": {"schema": "mlx-atomistic.covalent-mlmm-strip.v1"}}
    )
    with pytest.raises(ValueError, match="stripping"):
        hbond_selection_from_prepared(replace(base, metadata=stripped_meta))


def test_atom_lookup_uniqueness_and_immutability() -> None:
    prepared = _peptide_water_fixture()
    sites = hbond_selection_from_prepared(prepared)

    assert sites.atom(chain="A", residue_id=4, atom_name="OG") == 10
    assert sites.atom(residue_id=4, atom_name="OG") == 10

    with pytest.raises(ValueError, match="no atom matches"):
        sites.atom(chain="A", residue_id=999, atom_name="OG")

    # Duplicate label (chain="A", residue_id=4, atom_name="OG") must report ambiguous IDs.
    dup_names = prepared.atom_names.copy()
    dup_res = prepared.residue_ids.copy()
    dup_names[5] = "OG"
    dup_res[5] = 4
    ambiguous_sites = hbond_selection_from_prepared(
        replace(prepared, atom_names=dup_names, residue_ids=dup_res)
    )
    with pytest.raises(ValueError, match=r"ambiguous.*\[5, 10\]"):
        ambiguous_sites.atom(chain="A", residue_id=4, atom_name="OG")

    # Output arrays and metadata dicts must be strictly immutable.
    assert sites.donor_hydrogen_pairs.flags.writeable is False
    assert sites.acceptors.flags.writeable is False
    assert sites.water_oxygens is not None and sites.water_oxygens.flags.writeable is False
    with pytest.raises(ValueError):
        sites.acceptors[0] = 0
    with pytest.raises(TypeError):
        sites.role_counts["acceptors"] = 0  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        sites.n_atoms = 1  # type: ignore[misc]


def test_memory_preflight_and_query_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = _peptide_water_fixture()
    calls: list[int] = []
    real_admit = _admission.admit

    def spy_admit(planned_bytes: int = 0, *, additional_bytes: int = 0, **kwargs: object) -> int:
        calls.append(additional_bytes)
        return real_admit(planned_bytes, additional_bytes=additional_bytes, **kwargs)

    monkeypatch.setattr(_admission, "admit", spy_admit)
    sites = hbond_selection_from_prepared(prepared)
    assert len(calls) == 1
    assert calls[0] > 65_536

    # Budget refusal happens before _admission.admit or graph allocations.
    calls.clear()
    with pytest.raises(MemoryError, match="memory_budget_bytes"):
        hbond_selection_from_prepared(prepared, memory_budget_bytes=1024)
    assert calls == []

    # Shared admission refusal propagates MemoryError immediately.
    def deny_admit(*args: object, **kwargs: object) -> int:
        raise MemoryError("simulated host pressure")

    monkeypatch.setattr(_admission, "admit", deny_admit)
    with pytest.raises(MemoryError, match="simulated host pressure"):
        hbond_selection_from_prepared(prepared)

    # Use the real public query and an explicitly positioned O-H donor.
    monkeypatch.setattr(_admission, "admit", real_admit)
    query_obj = sites.query(
        target=sites.atom(chain="A", residue_id=4, atom_name="OG"),
        kind="directed",
        min_edges=1,
        max_edges=3,
        distance_cutoff=3.3,
        angle_cutoff_deg=150.0,
    )
    assert isinstance(query_obj, HBondPathQuery)
    assert isinstance(sites, HBondSelection)
    np.testing.assert_array_equal(query_obj.donor_hydrogen_pairs, sites.donor_hydrogen_pairs)
    np.testing.assert_array_equal(query_obj.acceptors, sites.acceptors)
    np.testing.assert_array_equal(query_obj.water_oxygens, sites.water_oxygens)
    assert query_obj.n_atoms == 15 and query_obj.role_policy == sites.role_policy
    assert query_obj.target == 10
    xyz = prepared.positions.copy()
    xyz[[12, 13, 10]] = [[0, 0, 0], [1, 0, 0], [3, 0, 0]]
    result = query_obj.evaluate(xyz)
    assert [12, 13, 10] in result.triplets.tolist()
    assert result.distance_cutoff == 3.3 and result.angle_cutoff_deg == 150.0
    for array in (sites.acceptors, sites.water_oxygens, sites.donor_hydrogen_pairs):
        with pytest.raises(ValueError):
            array.setflags(write=True)


def test_preflight_shapes_and_list_backed_labels():
    prepared = _peptide_water_fixture()
    for key in ("donor_elements", "extra_acceptors", "excluded_acceptors"):
        for values in (np.array(5), np.array([[5]])):
            with pytest.raises(ValueError, match="one-dimensional"):
                hbond_selection_from_prepared(prepared, **{key: values})
    for key in ("positions", "chain_ids", "bonds", "constraints", "angles"):
        with pytest.raises(ValueError, match="row dimension"):
            hbond_selection_from_prepared(replace(prepared, **{key: np.array(3)}))
    listed = replace(
        prepared,
        chain_ids=prepared.chain_ids.tolist(),
        symbols=prepared.symbols.tolist(),
        bonds=prepared.bonds.tolist(),
        water_mask=prepared.water_mask.tolist(),
    )
    selection = hbond_selection_from_prepared(listed)
    assert selection.atom(chain="A", residue_id=4, atom_name="OG") == 10
    assert selection.water_oxygens.tolist() == [12]
    assert isinstance(listed.bonds, list)
