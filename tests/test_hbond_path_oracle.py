"""Check hydrogen-bond paths and water bridges against slow, independent enumeration.

The oracle tries every lattice image of every donor, hydrogen and acceptor, then
every ordering of the heavy atoms. It shares no geometry or graph code with the
search. Thresholds, image ties and work counts use values worked out by hand.
"""

from __future__ import annotations

import math
import tracemalloc
from collections import Counter, defaultdict
from itertools import pairwise, permutations, product

import numpy as np
import pytest

from mlx_atomistic import analysis
from mlx_atomistic.hbond_paths import HBondPathQuery, HBondSearchLimitError

MODES = ("donor_acceptor", "hydrogen_acceptor")
# Selects one acceptor per hydrogen in the graphs built by _embed.
STRICT = {"distance_cutoff": 3.5, "angle_cutoff_deg": 175.0}
BUDGET = 64 << 20
# Enough images for one unwrapped displacement in the most sheared cell below.
IMAGES = np.array(list(product(range(-9, 10), range(-3, 4), range(-3, 4))))


def _search(xyz, pairs, acceptors, target, depth, *, cell=None, **options):
    """Evaluate one frame with roomy limits and check the packed result."""
    options = {
        "min_edges": 1,
        "max_candidates": 2_000_000,
        "max_edges_stored": 4096,
        "max_expansions": 100_000,
        "max_paths": 4096,
        "memory_budget_bytes": BUDGET,
    } | options
    query = HBondPathQuery(
        donor_hydrogen_pairs=pairs, acceptors=acceptors, target=target, max_edges=depth, **options
    )
    return _unpack(query.evaluate(xyz, cell=cell), options, depth)


def _unpack(result, options, depth):
    """Return paths as tuples of (D, H, A) plus their water flags."""
    triplets, offsets, wet = result.triplets, result.offsets, result.contains_internal_water
    assert triplets.dtype == offsets.dtype == np.int64
    assert triplets.ndim == 2 and triplets.shape[1] == 3
    assert offsets.ndim == 1 and offsets[0] == 0 and offsets[-1] == len(triplets)
    assert not triplets.flags.writeable and not offsets.flags.writeable
    lengths = np.diff(offsets)
    assert np.all((lengths >= options["min_edges"]) & (lengths <= depth))
    if options.get("water_oxygens") is None:
        assert wet is None
    else:
        assert wet.dtype == np.bool_ and wet.shape == lengths.shape and not wet.flags.writeable
        wet = wet.tolist()
    rows = [tuple(row) for row in triplets.tolist()]
    return [tuple(rows[a:b]) for a, b in pairwise(offsets.tolist())], wet


def _nearest(vector, box):
    """Return the shortest of all listed images. Reject a tie or a range that is too small."""
    if box is None:
        return vector
    images = vector + IMAGES @ box
    lengths = np.linalg.norm(images, axis=1)
    best, second = np.argsort(lengths)[:2]
    assert lengths[second] - lengths[best] > 1e-6, "ambiguous fixture image"
    assert np.all(np.abs(IMAGES[best]) < IMAGES.max(axis=0)), "widen the image range"
    return images[best]


def _oracle_edges(xyz, pairs, acceptors, box, mode, cutoff, angle_cutoff):
    """Apply the geometric rule to every distinct donor, hydrogen and acceptor."""
    edges = []
    for d, h in sorted({tuple(map(int, pair)) for pair in pairs}):
        to_donor = _nearest(xyz[d] - xyz[h], box)
        for a in sorted(set(map(int, acceptors)) - {d, h}):
            if mode == "donor_acceptor":
                leg = _nearest(xyz[a] - xyz[d], box)
                to_acceptor = to_donor + leg
            else:
                leg = to_acceptor = _nearest(xyz[a] - xyz[h], box)
            distance = math.sqrt(math.fsum(leg * leg))
            # The half-angle form stays accurate near 180 degrees without a cross product.
            u = to_donor / np.linalg.norm(to_donor)
            v = to_acceptor / np.linalg.norm(to_acceptor)
            angle = math.degrees(2 * math.atan2(np.linalg.norm(u - v), np.linalg.norm(u + v)))
            assert abs(distance - cutoff) > 1e-6 and abs(angle - angle_cutoff) > 1e-6
            if distance <= cutoff and angle >= angle_cutoff:
                edges.append((d, h, a))
    return edges


def _oracle_paths(edges, target, sources, shortest, longest):
    """Order the heavy atoms first, then choose a hydrogen for each step."""
    witnesses = defaultdict(list)
    for d, h, a in edges:
        witnesses[d, a].append((d, h, a))
    heavy = {atom for d, _, a in edges for atom in (d, a)} - {target}
    found = []
    for length in range(shortest, min(longest, len(heavy)) + 1):
        for starts in permutations(heavy, length):
            if sources is None or starts[0] in sources:
                found += product(*(witnesses[step] for step in pairwise((*starts, target))))
    return sorted(found)


def _oracle_bridges(edges, target, sources, water, longest):
    """Order the waters first, then join neighbors by any bond without repeating a hydrogen."""
    joins = defaultdict(list)
    for d, h, a in edges:
        joins[frozenset((d, a))].append((d, h, a))
    found = []
    for length in range(2, longest + 1):
        for source, middle in product(sources, permutations(water, length - 1)):
            steps = pairwise((source, *middle, target))
            choices = product(*(joins[frozenset(step)] for step in steps))
            found += [path for path in choices if len({h for _, h, _ in path}) == length]
    return sorted(found)


def _words(text, edges):
    """Spell each path with letters for the edges in link order."""
    return [tuple(edges["abcdefg".index(name)] for name in word) for word in text.split()]


def _wet(paths, water):
    return [any(d in water for d, _, _ in path[1:]) for path in paths]


def _embed(links, heavy, idle=()):
    """Place heavy atoms 0..heavy-1 so that exactly the requested directed links are bonds.

    From any point on a sphere, the other points lie in well separated directions.
    A hydrogen on the line from D to A therefore bonds only to A at a strict angle.
    Hydrogen IDs follow the heavy atoms in link order. Idle hydrogens point outward.
    """
    turn = np.arange(heavy) * math.pi * (3 - math.sqrt(5))
    z = 1 - (2 * np.arange(heavy) + 1) / heavy
    ring = np.sqrt(1 - z * z)
    xyz = 1.7 * np.column_stack((ring * np.cos(turn), ring * np.sin(turn), z))
    seen, pairs, hydrogens = Counter(), [], []
    for d, a in links:
        seen[d, a] += 1
        hydrogens.append(xyz[d] + (0.2 + 0.1 * seen[d, a]) * (xyz[a] - xyz[d]))
        pairs.append((d, heavy + len(pairs)))
    for d in idle:
        hydrogens.append(1.3 * xyz[d])
        pairs.append((d, heavy + len(pairs)))
    xyz = np.concatenate((xyz, np.reshape(hydrogens, (-1, 3))))
    edges = [(d, h, a) for (d, h), (_, a) in zip(pairs, links, strict=False)]
    assert _oracle_edges(xyz, pairs, range(heavy), None, MODES[0], 3.5, 175.0) == sorted(edges)
    return xyz, pairs, edges


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "box",
    [
        None,
        [[7.5, 0, 0], [0, 8, 0], [0, 0, 8.5]],
        [[7.5, 0, 0], [3.6, 7, 0], [3.3, 3.1, 7]],
        [[7.5, 0, 0], [-3.6, 7, 0], [-3.3, 3.1, 7]],
        [[7.5, 0, 0], [19, 7, 0], [-2, -3.2, 7.5]],
    ],
    ids=["open", "orthorhombic", "skew-positive", "skew-negative", "long-shear"],
)
def test_search_agrees_with_every_image_and_every_ordering(box, mode) -> None:
    rng = np.random.default_rng(20261228)
    box = None if box is None else np.array(box, dtype=np.float64)
    ids = rng.permutation(34)
    heavy, hydrogens = ids[:10], ids[10:24]
    # The first eight heavy atoms donate, four of them twice. The last nine accept.
    donors = heavy[[0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 1, 3]]
    acceptors = heavy[1:]
    pairs = np.column_stack((donors, hydrogens))
    xyz = rng.random((34, 3)) @ (4 * np.eye(3) if box is None else box)
    bond = rng.normal(size=(14, 3))
    xyz[hydrogens] = xyz[donors] + bond / np.linalg.norm(bond, axis=1, keepdims=True)
    rule = {"distance_mode": mode, "distance_cutoff": 4.4, "angle_cutoff_deg": 105.0}

    edges = _oracle_edges(xyz, pairs, acceptors, box, mode, 4.4, 105.0)
    dense = analysis.compute_hbonds(xyz, pairs, acceptors, cell=box, **rule)
    assert sorted(map(tuple, dense.triplets[dense.contacts[0]].tolist())) == edges

    frames = [xyz]
    if box is not None:
        frames.append(xyz + rng.integers(-3, 4, xyz.shape) @ box)
    # Order and repetition of the selectors carry no meaning.
    shuffled = np.concatenate((pairs, pairs[:5]))[rng.permutation(19)]
    repeated = np.concatenate((acceptors[::-1], acceptors[:3]))
    sources, water = heavy[[0, 3, 5]].tolist(), heavy[[1, 4, 6]].tolist()
    sizes = Counter()
    for target in acceptors.tolist():
        into_target = [(edge,) for edge in edges if edge[2] == target]
        anywhere = _oracle_paths(edges, target, None, 1, 3)
        chosen = _oracle_paths(edges, target, sources, 2, 3)
        sizes.update(map(len, anywhere))
        for frame in frames:
            args = frame, shuffled, repeated, target
            assert _search(*args, 1, cell=box, **rule) == (into_target, None)
            assert _search(*args, 3, cell=box, **rule) == (anywhere, None)
            assert _search(
                *args, 3, cell=box, min_edges=2, sources=sources, water_oxygens=water, **rule
            ) == (chosen, _wet(chosen, water))
    assert min(sizes[1], sizes[2], sizes[3]) > 3, "fixture has too few chains"


def _bonded(x, *, cell=None, mode=MODES[0], cutoff=3.5, angle=120.0):
    """Return acceptors bonded to donor 0 through hydrogen 1. Accept rows of xyz or only their x."""
    xyz = np.asarray(x, dtype=np.float64)
    if xyz.ndim == 1:
        xyz = np.column_stack((xyz, np.ones((len(xyz), 2))))
    acceptors = range(2, len(xyz))
    rule = {"distance_mode": mode, "distance_cutoff": cutoff, "angle_cutoff_deg": angle}
    hits = []
    for target in acceptors:
        paths, _ = _search(xyz, [[0, 1]], acceptors, target, 1, cell=cell, **rule)
        assert paths in ([], [((0, 1, target),)])
        hits += [target] * len(paths)
    return hits


@pytest.mark.parametrize("tilt", [0, 1, -1, 41])
def test_distance_and_angle_use_one_acceptor_image(tilt) -> None:
    # H sits one unit right of D across the boundary. Acceptor 2 is either 3.25 to
    # the left at 0 degrees or 4.75 to the right at 180. Acceptor 3 is 3.25 to the right.
    x = [7.5, 0.5, 4.25, 2.75, 2.75 + 1e-8]
    box = np.array([[8, 0, 0], [tilt, 10, 0], [0, 0, 10]], dtype=np.float64)
    xyz = np.column_stack((x, np.ones((5, 2))))
    moved = xyz + np.array([[0, 1, 0], [-2, 1, 1], [1, -2, 0], [0, 0, -1], [2, -1, 1]]) @ box
    for frame in (xyz, moved):
        assert _bonded(frame, cell=box, cutoff=3.5) == [3, 4]
        assert _bonded(frame, cell=box, cutoff=3.75, mode=MODES[1]) == [2, 3, 4]
    assert _bonded(xyz, cell=box, cutoff=3.25) == [3]


@pytest.mark.parametrize("tilt", [0, 1, -1])
def test_image_ties_and_their_two_sides(tilt) -> None:
    box = np.array([[8, 0, 0], [tilt, 12, 0], [0, 0, 12]], dtype=np.float64)
    # Both images are 5 away and mirror each other across the D-H axis, so either
    # choice gives the same angle: 116.57 degrees from D, 126.87 degrees from H.
    for mode, height, angle in ((MODES[0], 3, 116.0), (MODES[1], 4, 126.0)):
        xyz = [[0, 0, 0], [0, 1, 0], [4, height, 0]]
        assert _bonded(xyz, cell=box, mode=mode, cutoff=5.0, angle=angle) == [2]
        assert _bonded(xyz, cell=box, mode=mode, cutoff=5.0, angle=angle + 1) == []
        assert _bonded(xyz, cell=box, mode=mode, cutoff=math.nextafter(5, 0), angle=angle) == []
    # Half a box along the D-H axis the angle jumps from 180 to 0 within float32 roundoff.
    for mode, origin in zip(MODES, (0, 1), strict=True):
        x = [0, 1, origin + 4 - 1e-8, origin + 4 + 1e-8]
        assert _bonded(x, cell=box, mode=mode, cutoff=4.5) == [2]


@pytest.mark.parametrize("offset", [0, 2**20])
def test_thresholds_are_inclusive_and_undefined_angles_are_skipped(offset) -> None:
    step = 2.0**-20
    x = np.array([0, 1, 3.5, 3.5 + step]) + offset
    for mode, cutoff in zip(MODES, (3.5, 2.5), strict=True):
        assert _bonded(x, mode=mode, cutoff=cutoff, angle=180.0) == [2]
        assert _bonded(x, mode=mode, cutoff=math.nextafter(cutoff, 0)) == []
    corner = np.array([[-1, 0, 0], [0, 0, 0], [0, 1, 0]], dtype=np.float64) + offset
    assert _bonded(corner, angle=90.0) == [2]
    assert _bonded(corner, angle=math.nextafter(90, 180)) == []
    # Acceptor 2 on the hydrogen, then a hydrogen on its donor, leave no angle to test.
    for mode in MODES:
        assert _bonded(np.array([0, 1, 1, 3]) + offset, mode=mode, angle=1e-3) == [3]
        assert _bonded(np.array([0, 0, 1, 3]) + offset, mode=mode, angle=1e-3) == []


def test_chain_ends_on_a_periodic_copy_of_the_target() -> None:
    # Heavy atoms at 1, 4, 6.5 and 0 in a 9 angstrom box. The last link reaches 9.
    # The bond from 6.5 back to 1 closes a cycle around the box, which paths avoid.
    xyz = np.zeros((7, 3))
    xyz[:, 0] = [1, 4, 6.5, 0, 2, 5, 7.5]
    pairs, acceptors = [[0, 4], [1, 5], [2, 6]], [0, 1, 2, 3]
    chain = ((0, 4, 1), (1, 5, 2), (2, 6, 3))
    args = xyz, pairs, acceptors
    assert _search(*args, 3, 3, cell=[9, 9, 9])[0] == [chain, chain[1:], chain[2:]]
    assert _search(*args, 3, 3)[0] == []
    around = _search(*args, 0, 3, cell=[9, 9, 9])[0]
    assert around == [((1, 5, 2), (2, 6, 0)), ((2, 6, 0),)]


@pytest.mark.parametrize(
    ("links", "target", "sources", "lengths", "water", "expected", "wet"),
    [
        # Links are named a, b, c in order. Each expected word is one path.
        ("01 12 02", 2, None, (1, 2), [1], "ab c b", "ab"),
        ("01 12 02", 2, None, (2, 2), [0, 2], "ab", ""),
        ("01 12 02", 2, [0], (1, 2), None, "ab c", ""),
        ("01 12", 2, [0, 1], (1, 2), [], "ab b", ""),
        ("01 12 12", 2, [0], (2, 2), [1], "ab ac", "ab ac"),
        ("02 26 04 46 68 62 86", 8, None, (1, 4), [0, 2, 8], "abe cde be de e", "abe"),
        ("10 01 21 12 20 02", 1, None, (1, 5), [2], "b fc c eb", "fc"),
        ("01 23", 3, [0], (1, 3), [1, 2], "", ""),
        ("01 12", 2, [3], (1, 3), [1], "", ""),
    ],
    ids=[
        "source also reached directly",
        "one length",
        "one source",
        "path through another source",
        "two hydrogens",
        "diamond and cycles",
        "cycles through the target",
        "different atoms never join",
        "unreachable source",
    ],
)
def test_small_graphs(links, target, sources, lengths, water, expected, wet) -> None:
    links = [tuple(map(int, link)) for link in links.split()]
    heavy = max(4, target + 1, *(max(link) + 1 for link in links))
    xyz, pairs, edges = _embed(links, heavy, idle=sources or ())
    words = _words(expected, edges)
    assert _oracle_paths(edges, target, sources, *lengths) == words
    paths, flags = _search(
        xyz, pairs, range(heavy), target, lengths[1],
        min_edges=lengths[0], sources=sources, water_oxygens=water, **STRICT,
    )  # fmt: skip
    assert paths == words
    assert flags == (None if water is None else [word in wet.split() for word in expected.split()])


def test_random_graphs_are_complete() -> None:
    rng = np.random.default_rng(7)
    sizes = Counter()
    for _ in range(12):
        links = [link for link in permutations(range(7), 2) if rng.random() < 0.4]
        links += [link for link in links if rng.random() < 0.2]
        xyz, pairs, edges = _embed(links, 7, idle=range(7))
        target, *water = rng.permutation(7)[:4].tolist()
        sources = None if rng.random() < 0.5 else rng.permutation(7)[:3].tolist()
        sources = None if sources is None else [atom for atom in sources if atom != target]
        expected = _oracle_paths(edges, target, sources, 1, 5)
        sizes.update(map(len, expected))
        result = _search(
            xyz, pairs, range(7), target, 5, sources=sources, water_oxygens=water, **STRICT
        )
        assert result == (expected, _wet(expected, water))
    assert min(sizes[length] for length in range(1, 6)) > 5, "fixture has too few chains"


# Source 0 meets water 1, and waters 1, 2 and 3 form a ring. Water 2 donates to target 4
# while target 4 donates to water 3, so both ways around the ring reach the target.
TRIANGLE = "01 12 23 31 43 24"


@pytest.mark.parametrize(
    ("links", "water", "expected"),
    [
        # Two waters between 0 and 3 with every choice of donor, including 0>1<2>3.
        *(
            (" ".join(steps), [1, 2], "abc")
            for steps in product(("01", "10"), ("12", "21"), ("23", "32"))
        ),
        (TRIANGLE, [1, 2, 3], "abce abf adcf ade"),
        # A ring member that is not water cannot carry the bridge.
        (TRIANGLE, [1, 3], "ade"),
        (TRIANGLE, [1, 2], "abf"),
        (TRIANGLE, [2, 3], ""),
    ],
)
def test_bridges_cross_waters_in_either_bond_direction(links, water, expected) -> None:
    links = [tuple(map(int, link)) for link in links.split()]
    last = max(map(max, links))
    xyz, pairs, edges = _embed(links, last + 1)
    assert _oracle_bridges(edges, last, [0], water, last) == _words(expected, edges)
    # Neither atom numbering nor the end where the search starts may matter.
    for ids in (np.arange(len(xyz)), np.random.default_rng(3).permutation(len(xyz))):
        frame = np.empty_like(xyz)
        frame[ids] = xyz
        bonds = [tuple(ids[list(edge)].tolist()) for edge in edges]
        for source, target in (ids[[0, last]].tolist(), ids[[last, 0]].tolist()):
            bridges = _oracle_bridges(bonds, target, [source], ids[water].tolist(), last)
            assert len(bridges) == len(expected.split())
            assert _search(
                frame, ids[np.array(pairs)], ids[: last + 1], target, last, kind="water_bridge",
                min_edges=2, sources=[source], water_oxygens=ids[water], **STRICT,
            ) == (bridges, [True] * len(bridges))  # fmt: skip


@pytest.mark.parametrize("mode", MODES)
def test_bridge_water_needs_a_different_hydrogen_on_each_side(mode) -> None:
    # In 0>1<2>3, either hydrogen of water 2 bonds to both water 1 and target 3.
    xyz = np.array(
        [[3, 4, 0], [3, 1, 0], [0, 0, 0], [3, -1, 0], [3, 3, 0], [1, 0, 0], [0.9, 0, 0.5]]
    )
    pairs = [(0, 4), (2, 5), (2, 6)]
    start, a, b, c, d = (0, 4, 1), (2, 5, 1), (2, 5, 3), (2, 6, 1), (2, 6, 3)
    assert _oracle_edges(xyz, pairs, range(4), None, mode, 3.5, 120.0) == [start, a, b, c, d]
    box = 12 * np.eye(3)
    moved = xyz + np.array(list(product((-1, 2), (0, 1), (1, -2))))[:7] @ box
    for frame, cell in ((xyz, None), (moved, box)):
        for hydrogens, expected in ((2, []), (3, [(start, a, d), (start, c, b)])):
            assert _search(
                frame, pairs[:hydrogens], range(4), 3, 3, cell=cell, kind="water_bridge",
                min_edges=2, sources=[0], water_oxygens=[1, 2], distance_mode=mode,
            ) == (expected, [True] * len(expected))  # fmt: skip


def test_every_bond_must_exist_in_the_same_frame_and_cell() -> None:
    xyz = np.zeros((5, 3))
    xyz[:, 0] = [0, 3, 6, 1, 4]
    first, second = xyz.copy(), xyz.copy()
    first[4, 0], second[3, 0] = 2, -1
    query = HBondPathQuery(
        donor_hydrogen_pairs=[[0, 3], [1, 4]], acceptors=[1, 2], target=2, min_edges=2, max_edges=2
    )
    counts = [
        len(query.evaluate(frame, cell=cell).offsets) - 1
        for frame, cell in (
            (first, None), (second, None), (xyz, None), (first, None),
            # In a 5 angstrom box the first link points backward to its nearest acceptor.
            (xyz, [20, 20, 20]), (xyz, [5, 20, 20]), (xyz, [20, 20, 20]),
        )
    ]  # fmt: skip
    assert counts == [0, 0, 1, 0, 1, 0, 1]


@pytest.mark.parametrize(
    ("lengths", "candidates", "edges", "expansions", "paths"),
    [
        ((1, 1), 6, 2, 2, 2),
        ((1, 2), 12, 4, 4, 4),
        ((1, 3), 18, 6, 8, 6),
        ((3, 3), 18, 6, 8, 2),
    ],
)
def test_each_limit_is_exact(lengths, candidates, edges, expansions, paths) -> None:
    # 3>2>1>0 with two hydrogens on 2>1, a bond back from 1 to 2 and donor-only atom 4.
    # Each layer tests all six donor pairs against its new acceptors: {0}, {1}, {2}.
    # Atom 4 is reached with atom 1 but adds no candidates. The six stored bonds include
    # the one back to atom 2. The expansions are 2 into atom 0, 2 into atom 1, then
    # 2 into atom 2 for each of the two partial paths that arrive there.
    links = [(1, 0), (2, 1), (2, 1), (3, 2), (1, 2), (4, 0)]
    xyz, pairs, _ = _embed(links, 5)
    # Repeated selectors must not inflate the count.
    args = xyz, [*pairs[::-1], *pairs[:3]], [3, 2, 1, 0, 0, 2], 0, lengths[1]
    options = STRICT | {"min_edges": lengths[0]}
    limits = {
        "max_candidates": candidates,
        "max_edges_stored": edges,
        "max_expansions": expansions,
        "max_paths": paths,
    }
    found, _ = _search(*args, **options, **limits)
    assert len(found) == paths
    for name, limit in limits.items():
        with pytest.raises(HBondSearchLimitError, match=name):
            _search(*args, **options, **{name: limit - 1})


def test_dense_cycles_without_an_answer_stop_at_the_expansion_limit() -> None:
    # Every ordering of six atoms is a partial path, and none starts at the source.
    links = list(permutations(range(7), 2))
    xyz, pairs, edges = _embed(links, 8, idle=[7])
    # Expand the target, then each simple partial path of one to three bonds.
    work = 6 * (1 + 6 + 6 * 5 + 6 * 5 * 4)
    args = xyz, pairs, range(8), 0, 4
    options = STRICT | {"sources": [7]}
    assert len(edges) == 42
    assert _search(*args, max_expansions=work, **options) == ([], None)
    with pytest.raises(HBondSearchLimitError, match="max_expansions"):
        _search(*args, max_expansions=work - 1, **options)

    # Twelve atoms and six bonds would take 709,192 expansions.
    xyz, pairs, _ = _embed(list(permutations(range(12), 2)), 13, idle=[12])
    with pytest.raises(HBondSearchLimitError, match="max_expansions"):
        _search(xyz, pairs, range(13), 0, 6, max_expansions=5000, sources=[12], **STRICT)


def test_every_path_through_wide_layers_is_returned_or_refused() -> None:
    # Four layers of ten atoms, all bonded to the next layer, then one target.
    layers = [range(1 + 10 * k, 11 + 10 * k) for k in range(4)]
    links = [link for upper, lower in pairwise(layers) for link in product(upper, lower)]
    links += [(d, 0) for d in layers[-1]]
    xyz, pairs, edges = _embed(links, 41)
    bond = {(d, a): (d, h, a) for d, h, a in edges}
    expected = [tuple(bond[step] for step in pairwise((*path, 0))) for path in product(*layers)]
    assert len(edges) == 310 and len(expected) == 10_000
    args = xyz, pairs, range(41), 0, 4
    assert _search(*args, min_edges=4, max_paths=10_000, **STRICT) == (expected, None)
    with pytest.raises(HBondSearchLimitError, match="max_paths"):
        _search(*args, min_edges=4, max_paths=9_999, **STRICT)


def test_work_follows_the_reached_atoms_in_a_large_box(monkeypatch) -> None:
    # A three-bond chain beside 19,683 donors that bond to each other in long rows.
    # One byte per donor and acceptor would take 387 MB, and the rows hold 18,954 bonds.
    filler = 20 + 3.1 * np.stack(np.indices((27, 27, 27)), axis=-1).reshape(-1, 3)
    chain = np.zeros((4, 3))
    chain[:, 0] = [9, 6, 3, 0]
    oxygens = np.concatenate((chain, filler))
    donors = np.delete(np.arange(len(oxygens)), 3)
    hydrogens = oxygens[donors] + [0.96, 0, 0]
    hydrogens[:3] -= [1.92, 0, 0]
    xyz = np.concatenate((oxygens, hydrogens))
    pairs = np.column_stack((donors, len(oxygens) + np.arange(len(donors))))

    def forbidden(*args, **kwargs):
        pytest.fail("built the dense donor and acceptor table")

    monkeypatch.setattr(analysis, "_hbond_triplets", forbidden)
    monkeypatch.setattr(analysis, "compute_hbonds", forbidden)
    query = {
        "donor_hydrogen_pairs": pairs,
        "acceptors": np.arange(len(oxygens)),
        "target": 3,
        "max_edges": 3,
        "max_edges_stored": 3,
        "max_expansions": 3,
        "max_paths": 3,
        "memory_budget_bytes": BUDGET,
    }
    work = 3 * len(pairs)
    exact = HBondPathQuery(**query, max_candidates=work)
    tracemalloc.start()
    try:
        result = exact.evaluate(xyz, cell=[130, 130, 130])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    links = [(k, len(oxygens) + k, k + 1) for k in range(3)]
    assert result.offsets.tolist() == [0, 3, 5, 6]
    assert list(map(tuple, result.triplets.tolist())) == links + links[1:] + links[2:]
    assert peak <= BUDGET < len(pairs) * len(oxygens)
    with pytest.raises(HBondSearchLimitError, match="max_candidates"):
        HBondPathQuery(**query, max_candidates=work - 1).evaluate(xyz, cell=[130, 130, 130])
