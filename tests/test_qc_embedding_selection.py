"""Synthetic tests for same-frame finite embedding shells."""

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from mlx_atomistic.qc.embedding import PointChargeField, nuclear_mm_repulsion_energy
from mlx_atomistic.qc.embedding_selection import select_embedding_shell
from mlx_atomistic.qc.molecule import MolecularSystem


@pytest.fixture
def environment():
    # The members of each water and the protein group are interleaved.
    coords = [
        [4.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [2.5, 0.0, 0.0],
        [4.8, 0.0, 0.0],
        [1.75, 0.0, 0.0],
        [0.0, -12.0, 0.0],
        [0.0, 17.0, 0.0],
        [4.6, 0.0, 0.0],
        [3.1, 0.0, 0.0],
    ]
    charges = [-0.8, 0.125, -0.8, 0.4, 0.4, 1.0, 0.0, 0.4, 0.4]
    groups = np.array([41, -3, 7, 41, 7, 91, -3, 41, 7])
    return PointChargeField(coords, charges, include_nuc_mm=False), groups


def test_nested_shells_select_whole_groups_and_keep_required_rows(environment):
    field, group_ids = environment
    anchors = [[0.0, 0.0, 0.0]]

    small, large, full = (
        select_embedding_shell(field, anchors, group_ids, cutoff, required_groups=[-3])
        for cutoff in (2.0, 4.0, 20.0)
    )

    # Only one hydrogen of the first water is within the smaller cutoff.
    assert small.selected_indices == (1, 2, 4, 6, 8)
    assert large.selected_indices == (0, 1, 2, 3, 4, 6, 7, 8)
    assert full.selected_indices == tuple(range(field.n_charges))
    assert small.net_charge == large.net_charge == 0.125
    assert full.net_charge == 1.125
    for shell in (small, large, full):
        rows = list(shell.selected_indices)
        np.testing.assert_array_equal(shell.field.coords_bohr, field.coords_bohr[rows])
        np.testing.assert_array_equal(shell.field.charges, field.charges[rows])
        assert shell.field.include_nuc_mm is False
    assert small.field.charges[3] == 0.0
    assert full.field == field


def test_exact_cutoff_with_multiple_anchors_and_just_outside_atom():
    field = PointChargeField(
        [[3.0, 4.0, 0.0], [np.nextafter(5.0, np.inf), 0.0, 0.0], [100.0, 0.0, 0.0]],
        [1.0, 1.0, -1.0],
    )
    anchors = [[0.0, 0.0, 0.0], [100.0, 0.0, 1.0]]
    shell = select_embedding_shell(field, anchors, [8, 2, 6], 5.0)
    assert shell.selected_indices == (0, 2)
    assert shell.net_charge == 0.0


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_cutoffs_outside_safe_squared_distance_range(scale):
    field = PointChargeField([[scale, 0, 0], [2 * scale, 0, 0]], [1.0, 1.0])
    assert select_embedding_shell(field, [[0, 0, 0]], [1, 2], scale).selected_indices == (0,)
    assert select_embedding_shell(field, [[0, 0, 0]], [1, 2], 0.0).selected_indices == ()


def test_empty_field_and_empty_selection(environment):
    field, group_ids = environment
    empty = PointChargeField.from_positions([], [], include_nuc_mm=False)
    anchors = [[0.0, 0.0, 0.0]]
    for shell in (
        select_embedding_shell(empty, anchors, [], 2.0),
        select_embedding_shell(field, anchors, group_ids, 0.0),
        select_embedding_shell(field, np.empty((0, 3)), group_ids, 100.0),
    ):
        assert shell.selected_indices == ()
        assert shell.net_charge == 0.0
        assert shell.field == empty

    required = select_embedding_shell(field, [], group_ids, 2.0, required_groups=[91, -3, 91])
    assert required.selected_indices == (1, 5, 6)
    assert required.net_charge == 1.125


def test_selection_is_independent_of_input_buffers(environment):
    field, group_ids = environment
    shell = select_embedding_shell(field, [[0.0, 0.0, 0.0]], group_ids, 2.0)
    assert not np.shares_memory(shell.field.coords_bohr, field.coords_bohr)
    assert not np.shares_memory(shell.field.charges, field.charges)
    with pytest.raises(ValueError, match="read-only"):
        shell.field.coords_bohr[0, 0] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        shell.field.charges[0] = 0.0
    with pytest.raises(FrozenInstanceError):
        shell.selected_indices = ()
    group_ids[:] = 0
    assert shell.selected_indices == (2, 4, 8)


def test_selected_field_is_consumed_by_native_nuclear_mm_energy():
    system = MolecularSystem.from_positions(["He"], [[0.0, 0.0, 0.0]])
    field = PointChargeField([[3, 0, 0], [4, 0, 0], [8, 0, 0]], [-0.25, 0.5, 1.0])
    shell = select_embedding_shell(field, system.positions_bohr, [2, 2, 3], 3.0)
    assert shell.field.include_nuc_mm is True
    assert nuclear_mm_repulsion_energy(system, shell.field) == pytest.approx(
        2 * (-0.25 / 3 + 0.5 / 4)
    )


# Two waters around an anchor at the origin with a cutoff of 5 Bohr. Water 7 has
# one hydrogen inside and its oxygen outside. Water 3 has only its oxygen inside.
_CONTACT_ROWS = {
    "O7": ([6.0, 0.0, 0.0], -0.8, 7, True),
    "H7a": ([4.5, 0.0, 0.0], 0.4, 7, False),
    "H7b": ([7.0, 1.5, 0.0], 0.4, 7, False),
    "O3": ([0.0, 4.5, 0.0], -0.8, 3, True),
    "H3a": ([0.0, 5.5, 1.5], 0.5, 3, False),
    "H3b": ([0.0, 5.5, -1.5], 0.0, 3, False),
}


def _contact_inputs(order, *, include_nuc_mm=True):
    coords, charges, groups, oxygens = zip(*(_CONTACT_ROWS[name] for name in order), strict=True)
    return PointChargeField(coords, charges, include_nuc_mm=include_nuc_mm), groups, oxygens


@pytest.mark.parametrize(
    "order",
    [
        ("O7", "H7a", "H7b", "O3", "H3a", "H3b"),
        ("H3b", "H3a", "O3", "H7b", "H7a", "O7"),
        ("H7a", "H3a", "O3", "O7", "H3b", "H7b"),
    ],
    ids=["oxygen-first", "reversed", "interleaved"],
)
def test_contact_mask_decides_which_member_can_bring_in_its_group(order):
    field, groups, oxygens = _contact_inputs(order, include_nuc_mm=False)
    hydrogens = [not oxygen for oxygen in oxygens]

    def selected(**options):
        shell = select_embedding_shell(field, [[0.0, 0.0, 0.0]], groups, 5.0, **options)
        rows = list(shell.selected_indices)
        assert rows == sorted(rows)
        np.testing.assert_array_equal(shell.field.coords_bohr, field.coords_bohr[rows])
        np.testing.assert_array_equal(shell.field.charges, field.charges[rows])
        assert shell.field.include_nuc_mm is False
        assert shell.net_charge == pytest.approx(math.fsum(field.charges[rows]))
        return {order[row] for row in rows}

    water_3, water_7 = {"O3", "H3a", "H3b"}, {"O7", "H7a", "H7b"}
    assert selected() == water_3 | water_7
    assert selected(contact_mask=oxygens) == water_3
    assert selected(contact_mask=hydrogens) == water_7
    assert selected(contact_mask=oxygens, required_groups=[7]) == water_3 | water_7


@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e200])
def test_contact_mask_keeps_the_inclusive_cutoff(scale):
    beyond = np.nextafter(5.0 * scale, np.inf)
    field = PointChargeField(
        [[5.0 * scale, 0, 0], [6.0 * scale, 0, 0], [0, beyond, 0], [0, 0, 1.0 * scale]],
        [-0.5, 0.5, -0.5, 0.5],
    )
    shell = select_embedding_shell(
        field, [[0, 0, 0]], [1, 1, 2, 2], 5.0 * scale, contact_mask=[True, False, True, False]
    )
    assert shell.selected_indices == (0, 1)


def test_uniform_contact_masks(environment):
    field, group_ids = environment
    n_rows = field.n_charges
    for cutoff in (0.0, 2.0, 4.0, 20.0):
        inputs = (field, [[0.0, 0.0, 0.0]], group_ids, cutoff)
        default = select_embedding_shell(*inputs)
        assert select_embedding_shell(*inputs, contact_mask=None) == default
        assert select_embedding_shell(*inputs, contact_mask=np.ones(n_rows, bool)) == default

        none = np.zeros(n_rows, bool)
        assert select_embedding_shell(*inputs, contact_mask=none).selected_indices == ()
        required = select_embedding_shell(*inputs, contact_mask=none, required_groups=[-3, 91])
        assert required.selected_indices == (1, 5, 6)

    empty = PointChargeField.from_positions([], [])
    for mask in ([], np.empty(0, bool)):
        shell = select_embedding_shell(empty, [[0, 0, 0]], [], 2.0, contact_mask=mask)
        assert shell.selected_indices == ()


def _rows_by_direct_distance(coords, anchors, groups, cutoff, required, eligible):
    kept = {int(label) for label in required}
    for point, label, allowed in zip(coords, groups, eligible, strict=True):
        if allowed and any(math.dist(point, anchor) <= cutoff for anchor in anchors):
            kept.add(int(label))
    return tuple(row for row, label in enumerate(groups) if int(label) in kept)


def test_contact_mask_agrees_with_direct_distances():
    rng = np.random.default_rng(20261227)
    kept_fewer = 0
    for _ in range(40):
        n_rows = int(rng.integers(1, 60))
        coords = rng.uniform(-10.0, 10.0, (n_rows, 3))
        anchors = rng.uniform(-4.0, 4.0, (int(rng.integers(1, 6)), 3))
        groups = rng.integers(-8, 8, n_rows)
        mask = rng.random(n_rows) < 0.4
        cutoff = float(rng.uniform(0.5, 6.0))
        required = groups[:1] if rng.random() < 0.5 else ()

        inputs = (PointChargeField(coords, rng.normal(size=n_rows)), anchors, groups, cutoff)
        default = select_embedding_shell(*inputs, required_groups=required)
        masked = select_embedding_shell(*inputs, required_groups=required, contact_mask=mask)
        oracle = (coords, anchors, groups, cutoff, required)
        assert default.selected_indices == _rows_by_direct_distance(*oracle, [True] * n_rows)
        assert masked.selected_indices == _rows_by_direct_distance(*oracle, mask)
        assert set(masked.selected_indices) <= set(default.selected_indices)
        kept_fewer += masked.selected_indices != default.selected_indices
    assert kept_fewer >= 10


def test_contact_mask_is_read_only_input(environment):
    field, group_ids = environment
    mask = np.array([True, False] * 4 + [True])
    before = (mask.copy(), field.coords_bohr.copy(), field.charges.copy(), group_ids.copy())
    mask.setflags(write=False)
    shell = select_embedding_shell(field, [[0, 0, 0]], group_ids, 2.6, contact_mask=mask)
    after = (mask, field.coords_bohr, field.charges, group_ids)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old, new)
    assert shell.selected_indices == (2, 4, 8)


def test_masked_shell_is_consumed_by_native_nuclear_mm_energy():
    system = MolecularSystem.from_positions(["He"], [[0.0, 0.0, 0.0]])
    order = ("H7a", "H3a", "O3", "O7", "H3b", "H7b")
    field, groups, oxygens = _contact_inputs(order)
    shell = select_embedding_shell(field, system.positions_bohr, groups, 5.0, contact_mask=oxygens)
    # The energy of water 3 alone, including the neutral hydrogen, from the table above.
    expected = 2 * (-0.8 / 4.5 + 0.5 / math.hypot(5.5, 1.5))
    assert shell.field.n_charges == 3
    assert nuclear_mm_repulsion_energy(system, shell.field) == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize(
    "mask",
    [
        True,
        "101",
        [],
        [True, False],
        [True, False, True, False],
        [[True, False, True]],
        [[True], [False], [True]],
        [[True], [False, True], True],
        [0, 1, 2],
        [1, 0, 1],
        [1.0, 0.0, 1.0],
        [True, 0, True],
        [True, None, True],
        ["True", "False", "True"],
        np.array([1, 0, 1], dtype=np.uint8),
    ],
    ids=repr,
)
def test_rejects_malformed_contact_masks(mask):
    field = PointChargeField([[3, 0, 0], [4, 0, 0], [8, 0, 0]], [-0.25, 0.5, 1.0])
    with pytest.raises(ValueError, match="contact_mask"):
        select_embedding_shell(field, [[0, 0, 0]], [1, 1, 2], 3.0, contact_mask=mask)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"field": None}, "field"),
        ({"anchors_bohr": [0.0, 0.0, 0.0]}, "anchors_bohr"),
        ({"anchors_bohr": np.empty((0, 2))}, "anchors_bohr"),
        ({"anchors_bohr": [[0.0, 0.0, np.nan]]}, "anchors_bohr"),
        ({"anchors_bohr": [[0.0, 0.0, 1.0j]]}, "anchors_bohr"),
        ({"group_ids": [10, 20]}, "group_ids"),
        ({"group_ids": [[10]]}, "group_ids"),
        ({"group_ids": [True]}, "group_ids"),
        ({"group_ids": [10.0]}, "group_ids"),
        ({"group_ids": [np.timedelta64(10, "ns")]}, "group_ids"),
        ({"group_ids": ["10"]}, "group_ids"),
        ({"cutoff_bohr": -0.1}, "cutoff_bohr"),
        ({"cutoff_bohr": np.nan}, "cutoff_bohr"),
        ({"cutoff_bohr": np.inf}, "cutoff_bohr"),
        ({"cutoff_bohr": [5.0]}, "cutoff_bohr"),
        ({"cutoff_bohr": "5"}, "cutoff_bohr"),
        ({"cutoff_bohr": True}, "cutoff_bohr"),
        ({"required_groups": 10}, "required_groups"),
        ({"required_groups": [10.0]}, "required_groups"),
        ({"required_groups": [99]}, "absent"),
    ],
)
def test_rejects_malformed_selection_inputs(overrides, match):
    inputs = {
        "field": PointChargeField([[3.0, 0.0, 0.0]], [1.0]),
        "anchors_bohr": [[0.0, 0.0, 0.0]],
        "group_ids": [10],
        "cutoff_bohr": 3.0,
    }
    with pytest.raises(ValueError, match=match):
        select_embedding_shell(**(inputs | overrides))
