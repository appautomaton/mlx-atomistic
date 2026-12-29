"""A path is counted once per sampled frame. Incomplete searches stay visible."""

import gc
import weakref
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from mlx_atomistic import HBondPathQuery, OnlineHBondPaths, _admission


def _query(**changes):
    return HBondPathQuery(
        **(
            dict(
                donor_hydrogen_pairs=[[0, 1], [2, 3], [2, 4]],
                acceptors=[2, 5],
                water_oxygens=[2],
                sources=[0],
                target=5,
                min_edges=2,
                max_edges=2,
            )
            | changes
        )
    )


def _frame(first=1, second=4, third=2):
    xyz = np.zeros((6, 3))
    xyz[:, 0] = [0, first, 3, second, third, 6]
    return xyz


def test_cap_is_unresolved_and_breaks_a_run():
    online = OnlineHBondPaths(_query(max_paths=1))
    assert online.summary().path.fraction is online.summary().path.bounds is None
    online.observe_frame(_frame(), step=0)
    original = online.summary()
    online.observe_frame(_frame(third=4), step=1)
    online.observe_frame(_frame(first=-1), step=2)
    end = online.summary()
    assert original.path.bounds == (1.0, 1.0)
    assert original.observed == original.path.current_run == 1
    assert (end.observed, end.resolved, end.unresolved) == (3, 2, 1)
    assert end.limit_counts == (("max_paths", 1),)
    assert end.internal_water == end.path
    assert end.path.fraction == 0.5
    assert end.path.bounds == (1 / 3, 2 / 3)
    assert end.path.current_run == 0 and end.path.longest_run == 1
    with pytest.raises(FrozenInstanceError):
        end.path.hits = 0
    online.clear()
    online.observe_frame(_frame(third=4), step=0)
    assert online.summary().path.bounds == (0, 1)
    assert online.summary().path.fraction is None


def test_grid_and_continuity():
    online = OnlineHBondPaths(_query(), stride_steps=100)
    for step in [100, 200, 400]:
        online.observe_frame(_frame(third=4), step=step, cell=[20 + step / 100] * 3)
    end = online.summary()
    assert end.path.hits == end.observed == 3
    assert end.stride_breaks == 1
    assert end.path.longest_run == 2
    assert end.path.current_run == 1
    assert end.internal_water == end.path
    bad = _frame()
    bad[0, 0] = np.nan
    for step, xyz, cell in (
        (400, _frame(), [24] * 3),
        (300, _frame(), [24] * 3),
        (450, _frame(), [24] * 3),
        (500, _frame(), None),
        (500, np.zeros((7, 3)), [24] * 3),
        (500, bad, [24] * 3),
    ):
        with pytest.raises(ValueError):
            online.observe_frame(xyz, step=step, cell=cell)
        assert online.summary() is end
    online.clear()
    online.observe_frame(_frame(), step=0)
    assert online.summary().observed == 1


def test_disjoint_edges_do_not_combine_across_frames_or_retain_coordinates():
    online = OnlineHBondPaths(_query(water_oxygens=None))
    first = _frame(second=2)
    ref = weakref.ref(first)
    online.observe_frame(first, step=0)
    del first
    gc.collect()
    assert ref() is None
    online.observe_frame(_frame(first=-1), step=1)
    assert online.summary().path.hits == 0
    assert online.summary().internal_water is None


def test_memory_refusal_is_not_an_observation(monkeypatch):
    online = OnlineHBondPaths(_query())
    initial = online.summary()

    def refuse(**kwargs):
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(_admission, "admit", refuse)
        with pytest.raises(MemoryError):
            online.observe_frame(_frame(), step=0)
    assert online.summary() is initial
    online.observe_frame(_frame(), step=0, cell=[20] * 3)
    assert online.summary().observed == 1
