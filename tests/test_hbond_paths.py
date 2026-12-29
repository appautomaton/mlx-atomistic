"""Single-frame search contracts, admission and water-bridge geometry."""

from dataclasses import FrozenInstanceError, replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import (
    HBondPathFrameResult,
    HBondPathQuery,
    HBondSearchLimitError,
    _admission,
    hbond_paths,
)


def _line(*x):
    return np.column_stack((x, np.zeros((len(x), 2))))


def _query(**changes):
    options = dict(
        donor_hydrogen_pairs=[[0, 1], [2, 3]],
        acceptors=[2, 4],
        sources=[0],
        water_oxygens=[2],
        target=4,
        max_edges=2,
    )
    return HBondPathQuery(**(options | changes))


@pytest.mark.parametrize(
    "bad",
    [
        {"acceptors": [2, 6]},
        {"acceptors": [True, 4]},
        {"acceptors": [1, 4]},
        {"donor_hydrogen_pairs": [[0, 1], [2, 1]]},
        {"donor_hydrogen_pairs": [[0, 1], [1, 3]]},
        {"donor_hydrogen_pairs": [[0, 0]]},
        {"donor_hydrogen_pairs": [[0, 2.0]]},
        {"donor_hydrogen_pairs": np.array([[0, 2**63]], dtype=np.uint64)},
        {"sources": []},
        {"sources": [3]},
        {"water_oxygens": [1]},
        {"water_oxygens": [99], "n_atoms": 6},
        {"target": -1},
        {"target": False},
        {"target": 4.0},
        {"max_edges": 0},
        {"min_edges": 3},
        {"distance_mode": "hydrogen"},
        {"distance_cutoff": np.inf},
        {"angle_cutoff_deg": np.nan},
        {"angle_cutoff_deg": 0},
        {"angle_cutoff_deg": 181},
        {"max_paths": True},
        {"max_candidates": 0},
        {"max_expansions": 1.5},
        {"max_edges_stored": -2},
        {"memory_budget_bytes": False},
        {"kind": "any"},
        {"kind": "water_bridge", "sources": None},
        {"kind": "water_bridge", "water_oxygens": None},
        {"kind": "water_bridge", "min_edges": 1},
        {"kind": "water_bridge", "sources": [4]},
        {"kind": "water_bridge", "sources": [2]},
        {"kind": "water_bridge", "sources": [9]},
        {"kind": "water_bridge", "water_oxygens": [4]},
    ],
)
def test_invalid_query(bad):
    with pytest.raises(ValueError):
        _query(**bad)


def test_input_ownership_and_packed_output():
    original = np.array([[2, 3], [0, 1], [0, 1]], dtype=np.int32)
    query = _query(donor_hydrogen_pairs=original, acceptors=[4, 2, 2, 4])
    original.fill(99)
    with pytest.raises(FrozenInstanceError):
        query.target = 5
    result = query.evaluate(mx.array(_line(0, 1, 3, 4, 6), dtype=mx.float32))
    assert isinstance(result, HBondPathFrameResult)
    assert result.triplets.tolist() == [[0, 1, 2], [2, 3, 4]]
    assert result.offsets.tolist() == [0, 2]
    assert result.contains_internal_water.tolist() == [True]
    assert result.triplets.dtype == result.offsets.dtype == np.int64
    assert result.candidate_count == 4
    for values in (
        query.acceptors,
        query.donor_hydrogen_pairs,
        query.water_oxygens,
        query.sources,
        result.triplets,
        result.offsets,
        result.contains_internal_water,
    ):
        with pytest.raises(ValueError):
            values.setflags(write=True)


def test_empty_and_unreachable_selectors_still_validate_every_frame():
    empty = _query(donor_hydrogen_pairs=[], water_oxygens=None)
    xyz = _line(0, 1, 3, 4, 6, 7)
    result = empty.evaluate(xyz)
    assert result.triplets.shape == (0, 3)
    assert result.offsets.tolist() == [0]
    assert result.contains_internal_water is None
    assert not result.candidate_count
    for query in (
        replace(empty, sources=[6]),
        replace(empty, water_oxygens=[6]),
        replace(empty, n_atoms=7),
    ):
        with pytest.raises(ValueError):
            query.evaluate(xyz)
    with pytest.raises(ValueError):
        empty.evaluate(xyz[None])
    with pytest.raises(ValueError):
        empty.evaluate(xyz, cell=[10, 10, -1])
    xyz[-1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        empty.evaluate(xyz)


def test_water_only_bridges_allow_two_donors_or_two_acceptors():
    xyz = _line(0, 1, 3, 2, 6, 5, 4)
    # Donor-only target. Both endpoints donate to the same water.
    left = _query(kind="water_bridge", acceptors=[2], donor_hydrogen_pairs=[[0, 1], [4, 5]])
    # Acceptor-only target. The water donates two different hydrogens.
    right = _query(kind="water_bridge", acceptors=[0, 4], donor_hydrogen_pairs=[[2, 3], [2, 6]])
    for q, expected in [(left, [[0, 1, 2], [4, 5, 2]]), (right, [[2, 3, 0], [2, 6, 4]])]:
        result = q.evaluate(xyz)
        assert result.min_edges == 2
        assert result.offsets.tolist() == [0, 2]
        assert result.triplets.tolist() == expected
        assert result.contains_internal_water.tolist() == [True]
        directed = replace(q, kind="directed", acceptors=[0, 2, 4])
        assert directed.evaluate(xyz).offsets.tolist() == [0]


def test_single_bifurcated_hydrogen_cannot_be_a_water_bridge():
    xyz = _line(2, 0, 0, 1, 2)
    xyz[[0, 4], 1] = [0.75, -0.75]
    result = _query(kind="water_bridge", acceptors=[0, 4], donor_hydrogen_pairs=[[2, 3]]).evaluate(
        xyz
    )
    assert result.edge_count == 2
    assert result.offsets.tolist() == [0]


def test_bridge_frontier_stops_at_nonwater_and_charges_each_stored_triple_once():
    xyz = _line(0, 1, 3, 4, 6, 20)
    # Two donor pairs tested at the target. Reaching the water adds another
    # two incoming and three outgoing tests, including one rediscovered edge.
    q = _query(
        kind="water_bridge", max_edges=3, max_edges_stored=2, max_candidates=7, acceptors=[2, 4, 5]
    )
    result = q.evaluate(xyz)
    assert result.candidate_count == 7
    assert result.edge_count == 2
    assert result.offsets.tolist() == [0, 2]
    with pytest.raises(HBondSearchLimitError, match="max_candidates") as err:
        replace(q, max_candidates=6).evaluate(xyz)
    assert (err.value.limit, err.value.requested) == (6, 7)
    with pytest.raises(HBondSearchLimitError, match="max_edges_stored"):
        replace(q, max_edges_stored=1).evaluate(xyz)


def test_water_endpoints_do_not_make_a_bridge_or_count_as_interior():
    xyz = _line(0, 1, 3, 4, 6, 7, 9)
    q = _query(
        target=6,
        acceptors=[2, 4, 6],
        donor_hydrogen_pairs=[[0, 1], [2, 3], [4, 5]],
        sources=None,
        max_edges=3,
        water_oxygens=[0, 2],
    )
    assert q.evaluate(xyz).contains_internal_water.tolist() == [True, False, False]
    assert (
        replace(q, water_oxygens=[]).evaluate(xyz).contains_internal_water.tolist() == [False] * 3
    )
    bridge = replace(q, kind="water_bridge", sources=[0], water_oxygens=[2], min_edges=2)
    assert bridge.evaluate(xyz).offsets.tolist() == [0]
    assert replace(bridge, water_oxygens=[2, 4]).evaluate(xyz).offsets.tolist() == [0, 3]


def test_exact_cutoffs_and_degenerate_legs():
    q = _query(donor_hydrogen_pairs=[[0, 1]], angle_cutoff_deg=180, distance_cutoff=3.5)
    assert q.evaluate(_line(0, 1, 2, 3, 3.5)).offsets.tolist() == [0, 1]
    for xyz in (_line(0, 0, 2, 3, 3.5), _line(0, 1, 2, 3, 1), _line(0, 1, 2, 3, 3.50001)):
        assert q.evaluate(xyz).offsets.tolist() == [0]


def test_budget_and_admission_precede_staging(monkeypatch):
    xyz = _line(0, 1, 3, 4, 6)
    q = _query()
    small = replace(q, memory_budget_bytes=48 << 10)

    def refuse(**kwargs):
        raise MemoryError("shared refusal")

    def forbidden(*args, **kwargs):
        pytest.fail("staged before admission")

    monkeypatch.setattr(hbond_paths, "_materialize_geometry_positions", forbidden)
    monkeypatch.setattr(hbond_paths, "_normalize_atom_selectors", forbidden)
    monkeypatch.setattr(_admission, "admit", refuse)
    with pytest.raises(MemoryError, match="memory_budget_bytes"):
        _query(memory_budget_bytes=1)
    with pytest.raises(MemoryError, match="memory_budget_bytes"):
        small.evaluate(xyz)
    with pytest.raises(MemoryError, match="shared refusal"):
        q.evaluate(xyz)
    with pytest.raises(MemoryError, match="shared refusal"):
        _query()


def test_one_frame_workspace_per_scope_independent_of_force_scratch(monkeypatch):
    q = _query()
    calls = []
    monkeypatch.setattr(_admission, "admit", lambda **kw: calls.append(kw["additional_bytes"]))
    with _admission.workspace_scope():
        _admission.cover_workspace(1 << 30)
        for _ in range(2):
            q.evaluate(_line(0, 1, 3, 4, 6))
        assert len(calls) == 1
        q.evaluate(_line(0, 1, 3, 4, 6), cell=[15] * 3)
        assert len(calls) == 2 and calls[1] > calls[0]
    q.evaluate(_line(0, 1, 3, 4, 6))
    assert len(calls) == 3


def test_limit_exception_round_trips_across_processes():
    import pickle

    with pytest.raises(HBondSearchLimitError) as err:
        _query(max_candidates=1).evaluate(_line(0, 1, 3, 4, 6))
    restored = pickle.loads(pickle.dumps(err.value))
    assert (restored.name, restored.limit, restored.requested) == ("max_candidates", 1, 2)


@pytest.mark.parametrize("mode", ["donor_acceptor", "hydrogen_acceptor"])
def test_collapsed_angle_is_undefined_even_after_nonexact_lattice_translation(mode):
    from mlx_atomistic import compute_hbonds

    q = _query(donor_hydrogen_pairs=[[0, 1]], distance_mode=mode)
    for a, expected in ((0.9, False), (8.9, False), (8.9000002, True)):
        xyz = _line(0, 0.9, 4, 5, a)
        result = q.evaluate(xyz, cell=[8] * 3)
        assert (len(result.triplets) == 1) == expected
        dense = compute_hbonds(xyz, [[0, 1]], [4], cell=[8] * 3, distance_mode=mode)
        assert dense.contacts[0, 0] == expected


def test_candidate_cap_refuses_a_whole_layer_before_any_geometry(monkeypatch):
    original = hbond_paths._active_edges
    calls = []

    def observe(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(hbond_paths, "_active_edges", observe)
    xyz = _line(0, 1, 3, 4, 6)
    for cap, expected in [(1, 0), (3, 1)]:
        calls.clear()
        with pytest.raises(HBondSearchLimitError, match="max_candidates"):
            _query(max_candidates=cap).evaluate(xyz)
        assert len(calls) == expected
    for tile in [1, 2, 4096]:
        monkeypatch.setattr(hbond_paths, "_TILE", tile)
        result = _query(max_candidates=4).evaluate(xyz)
        assert result.candidate_count == 4
        assert result.triplets.tolist() == [[0, 1, 2], [2, 3, 4]]
