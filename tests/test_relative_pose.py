"""Placement of a group relative to fitted anchors, on synthetic geometry."""

from __future__ import annotations

import subprocess
import sys
import tracemalloc
from collections.abc import Sequence

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import mlx_atomistic.relative_pose as relative_pose
from mlx_atomistic.analysis import kabsch_align
from mlx_atomistic.relative_pose import measure_relative_pose

ANCHORS = np.array(
    [[0.0, 0.0, 0.0], [9.0, 1.0, 0.0], [2.0, 8.0, 1.0], [-3.0, 2.0, 7.0], [5.0, -4.0, 3.0]]
)
# A center with four different neighbors, followed by the neighbors.
GROUP = np.array(
    [[3.0, 2.0, 4.0], [4.4, 2.1, 4.2], [2.5, 3.3, 4.4], [2.6, 1.0, 5.0], [2.5, 1.8, 2.7]]
)
CENTER = (0, 1, 2, 3)
ROTATION = Rotation.from_rotvec([0.4, -0.9, 0.3]).as_matrix()
SHIFT = np.array([31.0, -12.0, 8.0])


def _moved(points):
    return points @ ROTATION.T + SHIFT


def _measure(points, anchors=None, *, reference=GROUP, reference_anchors=ANCHORS, **options):
    return measure_relative_pose(
        anchors=_moved(ANCHORS) if anchors is None else anchors,
        points=points,
        reference_anchors=reference_anchors,
        reference_points=reference,
        **options,
    )


def _with_neighbor_mirrored(points):
    """Reflect the first neighbor of the center through the plane of the other two."""

    normal = np.cross(points[2] - points[0], points[3] - points[0])
    normal /= np.linalg.norm(normal)
    mirrored = points.copy()
    mirrored[1] -= 2.0 * ((points[1] - points[0]) @ normal) * normal
    return mirrored


def test_a_shared_motion_gives_zero_and_a_shift_of_the_group_gives_its_length():
    anchors, points = _moved(ANCHORS), _moved(GROUP)
    kept = anchors.copy(), points.copy()
    pose = _measure(points, anchors)
    assert pose.anchor_rmsd < 1e-13
    assert pose.placement_rmsd < 1e-13
    np.testing.assert_allclose(pose.placed_points, GROUP, rtol=0.0, atol=1e-13)
    np.testing.assert_array_equal(pose.correspondence, np.arange(5))

    shift = np.array([2.0, -1.0, 2.0])
    pose = _measure(_moved(GROUP + shift).tolist(), anchors.tolist())
    assert pose.placement_rmsd == pytest.approx(3.0, abs=1e-13)
    np.testing.assert_allclose(pose.placed_points, GROUP + shift, rtol=0.0, atol=1e-13)
    assert kabsch_align(_moved(GROUP + shift), GROUP)[1] < 1e-13

    np.testing.assert_array_equal(anchors, kept[0])
    np.testing.assert_array_equal(points, kept[1])
    for array in (pose.correspondence, pose.placed_points):
        assert not array.flags.writeable


@pytest.mark.parametrize("unit", [1.0, 1e-10, 1e10])
def test_the_anchor_fit_and_its_error_follow_the_unit(unit):
    noisy = _moved(ANCHORS + np.random.default_rng(1).normal(scale=0.05, size=ANCHORS.shape))
    aligned, rmsd, rotation, translation = kabsch_align(noisy, ANCHORS)
    pose = _measure(
        unit * _moved(GROUP),
        unit * noisy,
        reference=unit * GROUP,
        reference_anchors=unit * ANCHORS,
        handed_centers=[CENTER],
    )
    assert rmsd > 0.03
    assert pose.anchor_rmsd == pytest.approx(unit * rmsd, rel=1e-12)
    expected = _moved(GROUP) @ rotation.T + translation
    np.testing.assert_allclose(pose.placed_points, unit * expected, rtol=1e-12)
    assert pose.placement_rmsd == pytest.approx(
        unit * np.sqrt(np.mean(np.sum((expected - GROUP) ** 2, axis=1))), rel=1e-12
    )


def test_a_correspondence_maps_reference_order_to_the_given_points():
    # The given points hold reference points 2, 0, 1, 3 and 4 in this order.
    points = _moved(GROUP[[2, 0, 1, 3, 4]])
    forward, backward = [1, 2, 0, 3, 4], [2, 0, 1, 3, 4]
    assert _measure(points).placement_rmsd > 0.5
    assert _measure(points, correspondences=[backward]).placement_rmsd > 0.5
    for options in ([forward], [range(5), backward, np.array(forward, dtype=np.uint8)]):
        pose = _measure(points, correspondences=options, handed_centers=[CENTER])
        assert pose.placement_rmsd < 1e-13
        np.testing.assert_array_equal(pose.correspondence, forward)
        np.testing.assert_allclose(pose.placed_points, GROUP, rtol=0.0, atol=1e-13)


def test_the_first_of_equally_good_correspondences_wins():
    # A square turned by an eighth fits equally well in two ways, up to rounding.
    square = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    eighth = Rotation.from_rotvec([0.0, 0.0, np.pi / 4]).as_matrix()
    ways = [[0, 1, 2, 3], [3, 0, 1, 2]]
    for offset in (0.0, 1e4):
        points = _moved(square @ eighth.T + offset)
        for order in (ways, ways[::-1]):
            pose = _measure(points, reference=square + offset, correspondences=iter(order))
            np.testing.assert_array_equal(pose.correspondence, order[0])
            assert pose.placement_rmsd == pytest.approx(2.0 * np.sin(np.pi / 8), abs=1e-10)
        # A worse way in front does not win.
        pose = _measure(points, reference=square + offset, correspondences=[[2, 1, 0, 3], *ways])
        np.testing.assert_array_equal(pose.correspondence, ways[0])


def test_an_inverted_center_is_refused_although_its_rmsd_is_low():
    inverted = _moved(_with_neighbor_mirrored(GROUP))
    assert _measure(inverted).placement_rmsd < 1.3
    with pytest.raises(ValueError, match="every correspondence"):
        _measure(inverted, handed_centers=[CENTER])
    # Exchanging two neighbors restores the handedness at the price of a larger RMSD.
    exchanged = [0, 1, 3, 2, 4]
    maps = [list(range(5)), exchanged]
    np.testing.assert_array_equal(_measure(inverted, correspondences=maps).correspondence, maps[0])
    pose = _measure(inverted, correspondences=maps, handed_centers=[CENTER])
    np.testing.assert_array_equal(pose.correspondence, exchanged)
    assert pose.placement_rmsd > _measure(inverted).placement_rmsd
    # One wrong center among several is enough.
    with pytest.raises(ValueError, match="every correspondence"):
        _measure(inverted, handed_centers=[(0, 2, 3, 4), CENTER])
    # The order of the neighbors sets the sign in both frames, so it does not matter here.
    assert _measure(_moved(GROUP), handed_centers=[(0, 2, 1, 3)]).placement_rmsd < 1e-13


def test_a_nearly_flat_center_is_unresolved_on_either_side():
    def flattened(height):
        group = GROUP.copy()
        for row, angle in enumerate((0.0, 2.0, 4.0), start=1):
            group[row] = group[0] + [np.cos(angle), np.sin(angle), height]
        return group

    for height, is_resolved in ((0.0, False), (0.02, False), (0.1, True), (-0.1, True)):
        flat = flattened(height)
        if is_resolved:
            pose = _measure(_moved(flat), reference=flat, handed_centers=[CENTER])
            assert pose.placement_rmsd < 1e-13
            continue
        with pytest.raises(ValueError, match="is flat or repeats"):
            _measure(_moved(flat), reference=flat, handed_centers=[CENTER])
        with pytest.raises(ValueError, match="every correspondence"):
            _measure(_moved(flat), reference=flattened(0.3), handed_centers=[CENTER])
    # A neighbor on top of the center has no direction.
    collapsed = GROUP.copy()
    collapsed[1] = collapsed[0]
    with pytest.raises(ValueError, match="every correspondence"):
        _measure(_moved(collapsed), handed_centers=[CENTER])


LINE = np.outer([0.0, 1.0, 2.5, 7.0], [1.0, 2.0, -1.0])
TETRAHEDRON = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])


@pytest.mark.parametrize(
    ("anchors", "reference_anchors"),
    [
        pytest.param(LINE, LINE, id="line"),
        pytest.param(np.round(LINE / 3.0, 3), np.round(LINE / 3.0, 3), id="rounded-line"),
        pytest.param(ANCHORS[:4], LINE, id="reference-line"),
        pytest.param(LINE, ANCHORS[:4], id="moved-line"),
        pytest.param(ANCHORS[:2], ANCHORS[:2], id="two"),
        pytest.param(ANCHORS[:1], ANCHORS[:1], id="one"),
        pytest.param(np.ones((4, 3)), ANCHORS[:4], id="coincident"),
        pytest.param(ANCHORS[:4], np.ones((4, 3)), id="reference-coincident"),
        pytest.param(1e-13 * ANCHORS + 0.3, ANCHORS, id="rounding"),
        pytest.param(ANCHORS, 1e-13 * ANCHORS + 0.3, id="reference-rounding"),
        pytest.param(-TETRAHEDRON, TETRAHEDRON, id="mirrored-symmetric"),
    ],
)
def test_anchors_that_leave_a_choice_of_orientation_are_refused(anchors, reference_anchors):
    with pytest.raises(ValueError, match="do not determine"):
        _measure(_moved(GROUP), _moved(anchors), reference_anchors=reference_anchors)


def test_planar_anchors_and_a_mirrored_set_use_a_proper_rotation():
    planar = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [1.0, 5.0, 0.0]])
    pose = _measure(_moved(GROUP), _moved(planar), reference_anchors=planar)
    assert pose.placement_rmsd < 1e-13
    # The anchors of a mirrored frame cannot fit, and the group keeps its own handedness.
    pose = _measure(_moved(-GROUP), _moved(-ANCHORS))
    assert pose.anchor_rmsd > 1.0
    edges = pose.placed_points[1:4] - pose.placed_points[0]
    assert np.linalg.det(edges) * np.linalg.det(GROUP[1:4] - GROUP[0]) < 0.0


IDENTITY = list(range(5))


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ([0, 1, 2, 3], ValueError),
        ([0, 1, 2, 3, 3], ValueError),
        ([0, 1, 2, 3, 5], ValueError),
        ([0, 1, 2, 3, -1], ValueError),
        ([0, True, 2, 3, 4], TypeError),
        ([0.0, 1.0, 2.0, 3.0, 4.0], TypeError),
        (np.arange(5.0), TypeError),
        (np.array([0, True, 2, 3, 4], dtype=object), TypeError),
        (np.arange(5)[None], ValueError),
        ("01234", TypeError),
        (3, TypeError),
    ],
)
def test_every_correspondence_is_checked_even_after_a_perfect_one(bad, error):
    with pytest.raises(error, match=r"correspondences\[1\]"):
        _measure(_moved(GROUP), correspondences=[IDENTITY, bad])
    # A map that a handed center would rule out is checked as well.
    with pytest.raises(error, match=r"correspondences\[1\]"):
        _measure(_moved(GROUP), correspondences=[[0, 2, 1, 3, 4], bad], handed_centers=[CENTER])


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"points": GROUP[:4]}, ValueError, "same number of rows"),
        ({"points": GROUP[:, 0]}, ValueError, "at least one row"),
        ({"points": GROUP[:, :2]}, ValueError, "at least one row"),
        ({"points": GROUP[:, :2].tolist()}, ValueError, "at least one row"),
        ({"points": GROUP[:, 0].tolist()}, ValueError, "at least one row"),
        ({"points": iter(GROUP)}, TypeError, "sequence of rows"),
        ({"points": GROUP[:0], "reference_points": GROUP[:0]}, ValueError, "at least one row"),
        ({"points": GROUP + 1j}, TypeError, "real numbers"),
        ({"points": np.where(GROUP == 5.0, np.nan, GROUP)}, ValueError, "points must be finite"),
        ({"anchors": np.where(ANCHORS == 9.0, np.inf, ANCHORS)}, ValueError, "must be finite"),
        ({"reference_points": -1e200 * GROUP}, ValueError, "must be finite"),
        ({"anchors": ANCHORS[:4]}, ValueError, "same number of rows"),
        ({"correspondences": []}, ValueError, "at least one permutation"),
        ({"handed_centers": iter([CENTER])}, TypeError, "sequence of rows"),
        ({"handed_centers": [(0, 1, 2)]}, ValueError, "4 indices"),
        ({"handed_centers": [(0, 1, 2, 2)]}, ValueError, "repeats an index"),
        ({"handed_centers": [CENTER, (0, 0, 1, 2)]}, ValueError, r"handed_centers\[1\]"),
        ({"handed_centers": [CENTER, (0, 1, 2, 5)]}, ValueError, r"handed_centers\[1\]"),
        ({"handed_centers": [(False, 1, 2, 3)]}, TypeError, "integers"),
    ],
)
def test_malformed_input_is_refused(changes, error, message):
    valid = {
        "anchors": ANCHORS,
        "points": GROUP,
        "reference_anchors": ANCHORS,
        "reference_points": GROUP,
    }
    with pytest.raises(error, match=message):
        measure_relative_pose(**(valid | changes))


def test_one_fit_and_one_admission_serve_every_correspondence(monkeypatch):
    fits, forecasts = [], []
    fit = relative_pose._kabsch_rotation
    monkeypatch.setattr(
        relative_pose, "_kabsch_rotation", lambda *args: fits.append(1) or fit(*args)
    )
    monkeypatch.setattr(relative_pose._admission, "admit", forecasts.append)
    n_points = 20_000
    points = np.random.default_rng(2).uniform(-30.0, 30.0, (n_points, 3))
    points[:5] = GROUP
    single = points.astype(np.float32)
    rolled = np.arange(n_points)
    rolled[5:] = np.roll(rolled[5:], 1)
    peaks = []
    for count in (1, 60):
        tracemalloc.start()
        pose = measure_relative_pose(
            anchors=single,
            points=single,
            reference_anchors=single,
            reference_points=single,
            correspondences=(rolled if row else np.arange(n_points) for row in range(count)),
            handed_centers=[CENTER],
        )
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        assert pose.placement_rmsd < 1e-12
    assert len(fits) == len(forecasts) == 2
    assert peaks[1] < 1.1 * peaks[0]
    assert 0.4 * forecasts[0] < peaks[0] < forecasts[0]


class _UnreadSequence(Sequence):
    """Sixteen rows that fail when one is read."""

    def __len__(self):
        return 16

    def __getitem__(self, index):
        raise AssertionError("read before the memory request")


class _UnreadArray(_UnreadSequence):
    """The same trap with the shape of an array and no way to convert it."""

    def __init__(self, width):
        self.shape = (16, width)

    def __array__(self, *args, **kwargs):
        raise AssertionError("converted before the memory request")


@pytest.mark.parametrize("name", ["anchors", "points", "handed_centers"])
@pytest.mark.parametrize("kind", ["sequence", "array"])
def test_memory_is_requested_before_any_input_is_read(monkeypatch, name, kind):
    def refuse(planned_bytes):
        raise MemoryError("refused")

    monkeypatch.setattr(relative_pose._admission, "admit", refuse)
    width = 4 if name == "handed_centers" else 3
    unread = _UnreadSequence() if kind == "sequence" else _UnreadArray(width)
    valid = {
        "anchors": ANCHORS,
        "points": GROUP,
        "reference_anchors": ANCHORS,
        "reference_points": GROUP,
        name: unread,
    }
    if name != "handed_centers":
        valid[f"reference_{name}"] = unread
    with pytest.raises(MemoryError, match="refused"):
        measure_relative_pose(**valid)


def test_the_module_loads_no_unrelated_part_of_the_package():
    code = (
        "import sys, mlx_atomistic; assert 'mlx_atomistic.relative_pose' not in sys.modules; "
        "import mlx_atomistic.relative_pose; "
        "print(*(n for n in sys.modules if n.startswith('mlx_atomistic.')))"
    )
    loaded = subprocess.run(
        [sys.executable, "-B", "-c", code], check=True, capture_output=True, text=True
    ).stdout.split()
    assert not {"qc", "dft", "prep", "md", "forcefields"} & {name.split(".")[1] for name in loaded}
