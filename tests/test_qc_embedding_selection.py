"""Synthetic tests for same-frame finite embedding shells."""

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
