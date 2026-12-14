from __future__ import annotations

from collections import Counter

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.interaction_engine as interaction_engine
from mlx_atomistic.interaction_engine import (
    _build_interaction_schedule32,
    _DeviceBlockGeometry32,
    _DeviceFusedHalfSchedule32,
    _DeviceScheduleInventory32,
    _DeviceSpecialBlockInventory32,
    _filter_device_fused_half_schedule32,
    _Interaction32Generation,
    _Interaction32ScheduleCapacity,
    _InteractionSchedule32,
)


def _two_block_positions() -> np.ndarray:
    first = np.stack(
        (
            np.linspace(1.0, 1.31, 32),
            np.full((32,), 1.0),
            np.full((32,), 1.0),
        ),
        axis=1,
    )
    return np.concatenate((first, first + np.asarray([1.0, 0.0, 0.0])), axis=0)


def _represented_pairs(
    schedule: _InteractionSchedule32,
    positions: np.ndarray,
) -> Counter[tuple[int, int]]:
    box = schedule.box_lengths.astype(np.float64)
    radius2 = schedule.search_radius**2
    represented: Counter[tuple[int, int]] = Counter()

    def add_if_close(atom_i: int, atom_j: int) -> None:
        if atom_i < 0 or atom_j < 0 or atom_i == atom_j:
            return
        delta = positions[atom_i] - positions[atom_j]
        delta -= box * np.rint(delta / box)
        if float(np.dot(delta, delta)) < radius2:
            represented[tuple(sorted((atom_i, atom_j)))] += 1

    blocks = schedule.atom_order.reshape((-1, 32))
    for left_block, left_slice, right_atoms in zip(
        schedule.ordinary_left_blocks,
        schedule.ordinary_left_slices,
        schedule.ordinary_right_atoms,
        strict=True,
    ):
        start = schedule.left_slice_size * left_slice
        stop = start + schedule.left_slice_size
        for left_atom in blocks[left_block, start:stop]:
            for right_ordered in right_atoms:
                right_atom = (
                    -1
                    if right_ordered >= schedule.padded_atom_count
                    else schedule.atom_order[right_ordered]
                )
                add_if_close(int(left_atom), int(right_atom))
    for left_block, right_block in schedule.special_blocks:
        for left_slot, left_atom in enumerate(blocks[left_block]):
            for right_slot, right_atom in enumerate(blocks[right_block]):
                if left_block == right_block and left_slot >= right_slot:
                    continue
                add_if_close(int(left_atom), int(right_atom))
    return represented


def _brute_pairs(
    positions: np.ndarray,
    box: np.ndarray,
    radius: float,
) -> set[tuple[int, int]]:
    pairs = set()
    for atom_i in range(positions.shape[0]):
        delta = positions[atom_i + 1 :] - positions[atom_i]
        delta -= box * np.rint(delta / box)
        distance2 = np.sum(delta * delta, axis=1)
        for offset in np.nonzero(distance2 < radius**2)[0]:
            pairs.add((atom_i, atom_i + 1 + int(offset)))
    return pairs


def test_schedule_covers_each_periodic_search_pair_once():
    positions = _two_block_positions()
    box = np.asarray([20.0, 20.0, 20.0])
    schedule = _build_interaction_schedule32(
        positions,
        box,
        search_radius=3.0,
    )

    represented = _represented_pairs(schedule, positions)

    assert schedule.block_count == 2
    assert schedule.special_tile_count == 2
    assert schedule.ordinary_tile_count == 2
    assert schedule.ordinary_group_count == 2
    assert set(represented) == _brute_pairs(positions, box, 3.0)
    assert set(represented.values()) == {1}


@pytest.mark.parametrize("left_slice_size", (4, 8, 16))
def test_random_periodic_schedule_covers_each_pair_once(left_slice_size):
    rng = np.random.default_rng(17)
    box = np.asarray([12.0, 13.0, 14.0])
    positions = rng.random((96, 3)) * box
    base = _build_interaction_schedule32(positions, box, search_radius=2.5)
    excluded = [[int(base.atom_order[0]), int(base.atom_order[32])]]
    one_four = [[int(base.atom_order[1]), int(base.atom_order[33])]]
    schedule = _build_interaction_schedule32(
        positions,
        box,
        search_radius=2.5,
        lj_exclusion_pairs=excluded,
        lj_one_four_pairs=one_four,
        left_slice_size=left_slice_size,
    )

    represented = _represented_pairs(schedule, positions)

    assert schedule.special_tile_count > schedule.block_count
    assert set(represented) == _brute_pairs(positions, box, 2.5)
    assert set(represented.values()) == {1}


def test_special_masks_encode_exclusions_and_one_four_pairs():
    positions = _two_block_positions()
    base = _build_interaction_schedule32(
        positions,
        [20.0, 20.0, 20.0],
        search_radius=3.0,
    )
    excluded = np.sort([base.atom_order[0], base.atom_order[32]])
    one_four = np.sort([base.atom_order[1], base.atom_order[33]])
    schedule = _build_interaction_schedule32(
        positions,
        [20.0, 20.0, 20.0],
        search_radius=3.0,
        lj_exclusion_pairs=[excluded],
        lj_one_four_pairs=[one_four],
    )
    excluded_ordered = schedule.inverse_order[excluded]
    one_four_ordered = schedule.inverse_order[one_four]
    excluded_blocks = excluded_ordered // 32
    one_four_blocks = one_four_ordered // 32
    assert np.array_equal(excluded_blocks, one_four_blocks)
    assert excluded_blocks[0] != excluded_blocks[1]
    tile = int(
        np.nonzero(np.all(schedule.special_blocks == excluded_blocks[None, :], axis=1))[0][0]
    )

    excluded_left_slot, excluded_right_slot = excluded_ordered % 32
    one_four_left_slot, one_four_right_slot = one_four_ordered % 32
    excluded_word = schedule.special_lj_enabled[tile, excluded_right_slot]
    one_four_enabled_word = schedule.special_lj_enabled[tile, one_four_right_slot]
    one_four_word = schedule.special_lj_one_four[tile, one_four_right_slot]

    assert ((excluded_word >> excluded_left_slot) & 1) == 0
    assert ((one_four_enabled_word >> one_four_left_slot) & 1) == 1
    assert ((one_four_word >> one_four_left_slot) & 1) == 1


def test_schedule_rejects_overlapping_lj_pair_classes():
    with pytest.raises(ValueError, match="must be disjoint"):
        _build_interaction_schedule32(
            _two_block_positions(),
            [20.0, 20.0, 20.0],
            search_radius=3.0,
            lj_exclusion_pairs=[[0, 1]],
            lj_one_four_pairs=[[1, 0]],
        )


def test_ordinary_groups_preserve_left_block_runs_and_tile_coverage():
    rng = np.random.default_rng(23)
    box = np.asarray([18.0, 19.0, 20.0])
    positions = rng.random((256, 3)) * box
    schedule = _build_interaction_schedule32(
        positions,
        box,
        search_radius=3.0,
        ordinary_tiles_per_group=3,
    )

    covered: list[int] = []
    for start, count in zip(
        schedule.ordinary_group_starts,
        schedule.ordinary_group_counts,
        strict=True,
    ):
        assert 1 <= count <= 3
        stop = int(start + count)
        left_blocks = schedule.ordinary_left_blocks[start:stop]
        left_slices = schedule.ordinary_left_slices[start:stop]
        assert np.all(left_blocks == left_blocks[0])
        assert np.all(left_slices == left_slices[0])
        covered.extend(range(int(start), stop))

    assert covered == list(range(schedule.ordinary_tile_count))


def _dummy_outer_device_schedule(
    *,
    block_count: int = 2,
    outer_tile_count: int = 6,
    outer_group_count: int = 4,
    capacity_tiles: int = 64,
    capacity_groups: int = 32,
    ordinary_tiles_per_group: int = 2,
):
    atom_count = 32 * block_count
    padded = atom_count
    box = np.asarray([30.0, 30.0, 30.0], dtype=np.float32)
    positions = mx.zeros((atom_count, 3), dtype=mx.float32)
    atom_order = mx.arange(padded, dtype=mx.int32)
    geometry = _DeviceBlockGeometry32(
        atom_count=atom_count,
        search_radius=14.0,
        box_lengths=box,
        cell_counts=(3, 3, 3),
        occupied_cell_count=mx.array(1, dtype=mx.int32),
        atom_order=atom_order,
        inverse_order=atom_order,
        center_radius=mx.zeros((block_count, 4), dtype=mx.float32),
        half_extent=mx.zeros((block_count, 3), dtype=mx.float32),
        block_traversal=mx.arange(block_count, dtype=mx.int32),
    )
    special = _DeviceSpecialBlockInventory32(
        atom_count=atom_count,
        block_count=block_count,
        exclusion_pairs=mx.zeros((0, 2), dtype=mx.int32),
        one_four_pairs=mx.zeros((0, 2), dtype=mx.int32),
        block_codes=mx.zeros((block_count,), dtype=mx.int32),
        block_code_unique=mx.ones((block_count,), dtype=mx.int32),
        special_pair_words=mx.zeros((1,), dtype=mx.uint32),
        special_count=mx.array(block_count, dtype=mx.int32),
        topology_offsets=mx.zeros((atom_count + 1,), dtype=mx.int32),
        topology_neighbors=mx.zeros((0,), dtype=mx.int32),
        topology_classes=mx.zeros((0,), dtype=mx.int32),
    )
    run_count = 3 * block_count
    outer_mode_tile_counts = mx.zeros((run_count,), dtype=mx.int32)
    outer_mode_tile_prefix = mx.zeros((run_count,), dtype=mx.int32)
    inventory = _DeviceScheduleInventory32(
        positions=positions,
        geometry=geometry,
        special=special,
        ordinary_tiles_per_group=ordinary_tiles_per_group,
        occupied_cell_count=1,
        right_entry_count=outer_tile_count * 32,
        logical_pair_lanes=outer_tile_count * 32 * 16,
        ordinary_tile_count=outer_tile_count,
        ordinary_group_count=outer_group_count,
        special_tile_count=block_count,
        mode_cache_bytes=0,
        mode_entry_counts=mx.zeros((run_count,), dtype=mx.int32),
        mode_words=None,
        mode_tile_counts=outer_mode_tile_counts,
        mode_tile_prefix=outer_mode_tile_prefix,
        mode_group_counts=mx.zeros((run_count,), dtype=mx.int32),
        mode_group_prefix=mx.zeros((run_count,), dtype=mx.int32),
    )
    capacity = _Interaction32ScheduleCapacity(
        ordinary_tiles=capacity_tiles,
        ordinary_groups=capacity_groups,
        special_tiles=block_count,
    )
    generation = _Interaction32Generation(
        value=7,
        atom_count=atom_count,
        box_lengths=(30.0, 30.0, 30.0),
        search_radius=14.0,
        topology_digest="digest",
        capacity=capacity,
    )
    schedule = _DeviceFusedHalfSchedule32(
        atom_count=atom_count,
        search_radius=14.0,
        padded_atom_count=padded,
        ordinary_tile_count=outer_tile_count,
        ordinary_group_count=outer_group_count,
        atom_order=atom_order,
        ordinary_left_blocks=mx.zeros((outer_tile_count,), dtype=mx.int32),
        ordinary_right_atoms=mx.zeros((outer_tile_count, 32), dtype=mx.int32),
        ordinary_half_modes=mx.ones((outer_tile_count,), dtype=mx.int32),
        ordinary_group_starts=mx.zeros((outer_group_count,), dtype=mx.int32),
        ordinary_group_counts=mx.ones((outer_group_count,), dtype=mx.int32),
        special_work_left_blocks=mx.zeros((2 * block_count,), dtype=mx.int32),
        special_work_left_slices=mx.zeros((2 * block_count,), dtype=mx.int32),
        special_work_right_atoms=mx.zeros((2 * block_count, 32), dtype=mx.int32),
        special_work_lj_enabled=mx.zeros((2 * block_count, 32), dtype=mx.uint32),
        special_work_lj_one_four=mx.zeros((2 * block_count, 32), dtype=mx.uint32),
        special_work_diagonal=mx.zeros((2 * block_count,), dtype=mx.int32),
        generation=generation,
    )
    return positions, inventory, schedule


@pytest.mark.parametrize(
    ("mode_entries", "capacity_tiles", "capacity_groups", "expected_tiles", "expected_groups"),
    [
        ([65, 0, 33, 1, 0, 0], 64, 32, 6, 4),
        ([0, 0, 0, 0, 0, 0], 64, 32, 0, 0),
        ([0, 0, 0, 0, 0, 0], 0, 0, 0, 0),
    ],
)
def test_filter_device_fused_half_schedule32_slices_arrays_to_logical_counts(
    monkeypatch,
    mode_entries,
    capacity_tiles,
    capacity_groups,
    expected_tiles,
    expected_groups,
):
    positions, inventory, outer_schedule = _dummy_outer_device_schedule(
        block_count=2,
        outer_tile_count=0 if capacity_tiles == 0 else 6,
        outer_group_count=0 if capacity_groups == 0 else 4,
        capacity_tiles=capacity_tiles,
        capacity_groups=capacity_groups,
        ordinary_tiles_per_group=2,
    )

    def fake_mode_counts(*args, **kwargs):
        del args, kwargs
        return (
            mx.array(mode_entries, dtype=mx.int32),
            mx.zeros(outer_schedule.ordinary_right_atoms.shape, dtype=mx.uint32),
        )

    def fake_mode_scatter(*args, accepted_tile_count, **kwargs):
        del args, kwargs
        return (
            mx.arange(accepted_tile_count, dtype=mx.int32),
            mx.full((accepted_tile_count, 32), outer_schedule.padded_atom_count, dtype=mx.int32),
            mx.ones((accepted_tile_count,), dtype=mx.int32),
        )

    def fake_force_groups(*args, accepted_count, **kwargs):
        del args, kwargs
        return (
            mx.arange(accepted_count, dtype=mx.int32),
            mx.ones((accepted_count,), dtype=mx.int32),
        )

    monkeypatch.setattr(
        interaction_engine,
        "_interaction32_outer_inner_mode_counts",
        fake_mode_counts,
    )
    monkeypatch.setattr(
        interaction_engine,
        "_interaction32_outer_inner_mode_scatter_sized",
        fake_mode_scatter,
    )
    monkeypatch.setattr(
        interaction_engine,
        "_neighbor_tile_force_groups_sized",
        fake_force_groups,
    )

    inner = _filter_device_fused_half_schedule32(
        positions,
        inventory,
        outer_schedule,
        search_radius=12.0,
    )
    inner_schedule = inner.schedule

    assert inner.tile_count == expected_tiles
    assert inner.group_count == expected_groups
    assert inner_schedule.ordinary_tile_count == expected_tiles
    assert inner_schedule.ordinary_group_count == expected_groups
    assert inner_schedule.ordinary_left_blocks.shape == (inner_schedule.ordinary_tile_count,)
    assert inner_schedule.ordinary_right_atoms.shape == (inner_schedule.ordinary_tile_count, 32)
    assert inner_schedule.ordinary_half_modes.shape == (inner_schedule.ordinary_tile_count,)
    assert inner_schedule.ordinary_group_starts.shape == (inner_schedule.ordinary_group_count,)
    assert inner_schedule.ordinary_group_counts.shape == (inner_schedule.ordinary_group_count,)
