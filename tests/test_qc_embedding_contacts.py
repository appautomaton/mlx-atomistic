"""Setup-only checks for the closest nonzero MM charge to a QM boundary."""

import math
import tracemalloc
from dataclasses import FrozenInstanceError, astuple, replace

import numpy as np
import pytest

from mlx_atomistic.prep import (
    ActiveChargeContact,
    NearestActiveCharges,
    NestedQMRegionSpec,
    extract_nested_qm_regions,
    paired_variants,
)
from mlx_atomistic.qc import PointChargeField

LINK_LENGTH = 1.09


def _extract(positions, charges, qm, *, bonds=(), groups=None, elements=None, **options):
    """Extract one region from a frame whose atoms are carbon unless named otherwise."""
    n = len(positions)
    arguments = dict(cutoff_angstrom=1e3) | options
    (region,) = extract_nested_qm_regions(
        np.asarray(positions, dtype=np.float64),
        elements or ["C"] * n,
        [f"X{i}" for i in range(n)],
        [("A", i) for i in range(n)],
        ["FRG"] * n,
        np.asarray(charges, dtype=np.float64),
        bonds,
        (NestedQMRegionSpec("core", qm, charge=0, spin=len(bonds) % 2),),
        group_ids=[0] * n if groups is None else groups,
        **arguments,
    )
    return region


def _oracle(positions, charges, selected, sites):
    """Scan original Angstrom coordinates pair by pair, without the stored Bohr field."""
    pairs = [
        (math.dist(position, positions[mm]), mm, label)
        for label, position in sites
        for mm in selected
        if charges[mm] != 0
    ]
    return min(pairs, key=lambda pair: pair[0])


@pytest.mark.parametrize("include_nuc_mm", [True, False])
def test_zeroed_host_is_skipped_and_receiver_reports_its_shifted_charge(include_nuc_mm):
    # Atom 0 is a dropped group, so frame indices differ from field rows.
    positions = [[90, 0, 0], [0, 0, 0], [1.5, 0, 0], [2.5, 0, 0], [0, 3, 0]]
    charges = [1, 0.5, 0.25, -0.75, 0.125]
    region = _extract(
        positions,
        charges,
        (1,),
        bonds=((1, 2), (2, 3)),
        groups=[7, 1, 1, 1, 2],
        elements=["C", "N", "C", "C", "C"],
        cutoff_angstrom=4,
        include_nuc_mm=include_nuc_mm,
    )
    assert region.selected_mm_frame_indices == (2, 3, 4)
    np.testing.assert_array_equal(region.point_charge_field.charges, [0, -0.5, 0.125])

    nearest = region.nearest_active_charges()
    assert isinstance(nearest, NearestActiveCharges)
    # The host at 1.5 A is closer to both sites but carries no charge.
    assert nearest.qm_atom == ActiveChargeContact(pytest.approx(2.5), -0.5, 3, 1, None)
    link = nearest.link_atom
    assert (link.charge, link.mm_frame_index) == (-0.5, 3)
    assert (link.qm_atom_index, link.cut_bond) == (None, (1, 2))
    assert link.distance_angstrom == pytest.approx(2.5 - 1.01, abs=1e-12)
    for contact in (nearest.qm_atom, link):
        assert [type(value) for value in astuple(contact)[:3]] == [float, float, int]
    with pytest.raises(FrozenInstanceError):
        link.charge = 0.0

    # Dropping the host charge leaves the same receiver with its original value.
    dropped = _extract(
        positions,
        charges,
        (1,),
        bonds=((1, 2), (2, 3)),
        groups=[7, 1, 1, 1, 2],
        elements=["C", "N", "C", "C", "C"],
        cutoff_angstrom=4,
        charge_scheme="zero_host",
        include_nuc_mm=include_nuc_mm,
    ).nearest_active_charges()
    assert dropped.link_atom == replace(link, charge=-0.75)
    assert dropped.qm_atom == replace(nearest.qm_atom, charge=-0.75)


@pytest.mark.parametrize("block_rows", [1, 3, 4096])
def test_interleaved_groups_match_a_direct_scan(monkeypatch, block_rows):
    monkeypatch.setattr(paired_variants, "_CONTACT_BLOCK_ROWS", block_rows)
    rng = np.random.default_rng(20261229)
    links_seen = set()
    for _ in range(12):
        n = 40
        positions = rng.uniform(-6, 6, (n, 3))
        charges = rng.choice([-0.5, -0.25, 0, 0, 0.25, 0.5], n)
        qm = tuple(sorted(rng.choice(n, 5, replace=False).tolist()))
        others = [i for i in range(n) if i not in qm]
        picked = rng.choice(others, 2, replace=False).tolist()
        hosts = dict(zip(qm[:2], picked, strict=True))
        for q, host in hosts.items():
            direction = rng.normal(size=3)
            positions[host] = positions[q] + 1.5 * direction / np.linalg.norm(direction)
        groups = (np.arange(n) % 8).tolist()
        before = positions.copy(), charges.copy()
        region = _extract(
            positions,
            charges,
            qm,
            bonds=tuple(hosts.items()),
            groups=groups,
            cutoff_angstrom=1.2,
            required_groups=(3,),
            charge_scheme="zero_host",
        )
        selected = region.selected_mm_frame_indices
        assert {groups[i] for i in selected} >= {3} and len(selected) < len(others)

        treated = charges.copy()
        treated[list(hosts.values())] = 0
        real = [(q, positions[q]) for q in qm]
        links = [
            ((q, h), positions[q] + LINK_LENGTH * (positions[h] - positions[q]) / 1.5)
            for q, h in hosts.items()
        ]
        nearest = region.nearest_active_charges()
        for contact, sites in ((nearest.qm_atom, real), (nearest.link_atom, links)):
            distance, mm, site = _oracle(positions, treated, selected, sites)
            assert contact.distance_angstrom == pytest.approx(distance, abs=1e-12)
            assert (contact.mm_frame_index, contact.charge) == (mm, treated[mm])
            assert (contact.cut_bond or contact.qm_atom_index) == site
        links_seen.add(nearest.link_atom.cut_bond == region.cut_bonds[0])
        np.testing.assert_array_equal(positions, before[0])
        np.testing.assert_array_equal(charges, before[1])
    assert links_seen == {True, False}


def test_only_selected_groups_are_reported():
    # The cutoff is measured from the first region, so it drops a closer group.
    positions = [[0, 0, 0], [8, 0, 0], [-3, 0, 0], [8, 2, 0]]
    arguments = (
        np.array(positions, dtype=np.float64),
        ["O", "O", "O", "O"],
        ["O"] * 4,
        [("A", i) for i in range(4)],
        ["HOH"] * 4,
        [0, 0, 0.5, -0.5],
        (),
        (NestedQMRegionSpec("Q0", (0,), charge=0), NestedQMRegionSpec("Q1", (0, 1), charge=0)),
    )
    options = dict(cutoff_angstrom=4, anchor_mode="core")
    _, outer = extract_nested_qm_regions(*arguments, **options)
    contact = outer.nearest_active_charges().qm_atom
    assert (contact.mm_frame_index, contact.qm_atom_index, contact.charge) == (2, 0, 0.5)
    assert contact.distance_angstrom == pytest.approx(3)

    _, outer = extract_nested_qm_regions(*arguments, **options, required_groups=(3,))
    contact = outer.nearest_active_charges().qm_atom
    assert (contact.mm_frame_index, contact.qm_atom_index, contact.charge) == (3, 1, -0.5)
    assert contact.distance_angstrom == pytest.approx(2)


def test_no_contact_without_a_link_or_a_nonzero_charge():
    positions = [[0, 0, 0], [1.5, 0, 0], [3, 0, 0]]
    uncut = _extract(positions, [0, 0.5, 0.5], (0,)).nearest_active_charges()
    assert uncut.link_atom is None and uncut.qm_atom.mm_frame_index == 1

    empty = NearestActiveCharges(qm_atom=None, link_atom=None)
    zeros = _extract(positions, [0.5, 0, -0.0], (0,), bonds=((0, 1),), charge_scheme="zero_host")
    assert zeros.point_charge_field.n_charges == 2
    assert zeros.nearest_active_charges() == empty
    everything = _extract(positions, [0.5, 0, 0], (0, 1, 2))
    assert everything.point_charge_field.n_charges == 0
    assert everything.nearest_active_charges() == empty


@pytest.mark.parametrize("block_rows", [1, 4096])
def test_ties_choose_the_first_mm_atom_then_the_first_qm_site(monkeypatch, block_rows):
    monkeypatch.setattr(paired_variants, "_CONTACT_BLOCK_ROWS", block_rows)
    # Shared y coordinates cancel exactly, so both distances stay equal in Bohr.
    # The later QM atom owns the earlier MM atom.
    positions = [[0, 0, 0], [2, 9, 0], [-2, 0, 0], [0, 9, 0]]
    contact = _extract(positions, [0, 0.5, -0.5, 0], (0, 3)).nearest_active_charges().qm_atom
    assert (contact.mm_frame_index, contact.qm_atom_index) == (1, 3)

    # One MM atom halfway between two QM atoms belongs to the first.
    positions = [[2, 0, 0], [0, 0, 0], [-2, 0, 0]]
    contact = _extract(positions, [0, 0.5, 0], (0, 2)).nearest_active_charges().qm_atom
    assert (contact.mm_frame_index, contact.qm_atom_index) == (1, 0)

    # Two links mirrored about one charge.
    positions = [[-4, 0, 0], [4, 0, 0], [-2.5, 0, 0], [2.5, 0, 0], [0, 0, 0]]
    region = _extract(
        positions,
        [0, 0, 0, 0, 0.5],
        (0, 1),
        bonds=((0, 2), (1, 3)),
        charge_scheme="zero_host",
    )
    assert region.nearest_active_charges().link_atom.cut_bond == (0, 2)


def test_coincident_sites_and_tiny_charges_are_real_contacts():
    positions = [[0, 0, 0], [1.5, 0, 0], [0, 0, 0], [LINK_LENGTH, 0, 0], [0, 1, 0]]
    region = _extract(
        positions,
        [0, 0, 5e-324, -1e-18, 1],
        (0,),
        bonds=((0, 1),),
        charge_scheme="zero_host",
    )
    nearest = region.nearest_active_charges()
    assert nearest.qm_atom == ActiveChargeContact(0.0, 5e-324, 2, 0, None)
    assert nearest.link_atom == ActiveChargeContact(0.0, -1e-18, 3, None, (0, 1))


def test_extreme_separations_are_not_lost():
    # Squared differences would underflow to equal zeros and pick the farther atom.
    positions = [[0, 0, 0], [2e-200, 0, 0], [1e-200, 0, 0]]
    contact = _extract(positions, [0, 1, -1], (0,)).nearest_active_charges().qm_atom
    assert contact.mm_frame_index == 2
    assert contact.distance_angstrom == pytest.approx(1e-200, rel=1e-12, abs=0)

    region = _extract([[0, 0, 0], [1, 0, 0]], [0, 1], (0,))
    far = replace(region.qm_system, positions_bohr=[[-1.5e308, 0, 0]])
    field = PointChargeField([[1.5e308, 0, 0]], [1.0])
    with pytest.raises(ValueError, match=r"core.*overflow"):
        replace(region, qm_system=far, point_charge_field=field).nearest_active_charges()


def test_edited_region_with_unmatched_rows_is_rejected():
    region = _extract([[0, 0, 0], [1, 0, 0]], [0, 1], (0,))
    field = PointChargeField([[1, 0, 0], [2, 0, 0]], [1.0, 1.0])
    with pytest.raises(ValueError, match="does not match"):
        replace(region, point_charge_field=field).nearest_active_charges()
    with pytest.raises(ValueError, match="does not match"):
        replace(region, qm_atom_indices=(0, 1)).nearest_active_charges()


def test_large_field_uses_bounded_scratch():
    n = 200_000
    region = _extract([[0, 0, 0], [1, 0, 0]], [0, 1], (0,))
    coords = np.full((n, 3), 50.0)
    coords[-2] = [3, 0, 0]
    coords[-1] = [2, 0, 0]
    charges = np.ones(n)
    charges[-1] = 0
    large = replace(
        region,
        point_charge_field=PointChargeField(coords, charges),
        selected_mm_frame_indices=tuple(range(1, n + 1)),
    )
    tracemalloc.start()
    try:
        contact = large.nearest_active_charges().qm_atom
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert contact.mm_frame_index == n - 1
    # One int64 index per charge would already take 1.6 MB.
    assert peak < 500_000
