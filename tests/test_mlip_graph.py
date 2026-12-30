"""Gate P1: multi-image candidate graphs against an independent brute-force search.

Everything runs in FP64 on the CPU and needs no weights.
"""

import itertools

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.mlip_graph import (
    MAX_KEPT_EDGES,
    CandidateGraphManager,
    build_candidate_graph,
    edge_capacity,
    edge_derivatives,
    pack_edges,
)

FCC = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
BCC = np.array([[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]])
OPEN = (False, False, False)
FULL = (True, True, True)


def brute_force_edges(x, h, pbc, radius, margin=1e-7):
    """Find ``(i, j, S)`` for the raw positions by testing every image in range.

    Plane spacings come from the metric tensor and every pair is tested, so this shares
    no code and no formula with the module. No distance may be close to the radius,
    because rounding would then decide the answer.
    """
    ranges = [range(1)] * 3
    axes = np.flatnonzero(pbc)
    if len(axes):
        spacing = 1.0 / np.sqrt(np.diag(np.linalg.inv(h[axes] @ h[axes].T)))
        spread = np.linalg.norm(np.ptp(x, axis=0))
        for axis, far in zip(axes, ((radius + spread) / spacing).astype(int) + 1, strict=True):
            ranges[axis] = range(-far, far + 1)
    edges = set()
    for shift in itertools.product(*ranges):
        offset = shift[0] * h[0] + shift[1] * h[1] + shift[2] * h[2] if any(pbc) else np.zeros(3)
        distance = np.linalg.norm(x[None, :] - x[:, None] + offset, axis=-1)
        assert np.abs(distance - radius).min() > margin, "test geometry is ambiguous"
        for i, j in np.argwhere(distance < radius):
            if i != j or any(shift):
                edges.add((int(i), int(j), *shift))
    return edges


def graph_edges(graph, x, h):
    """Read ``(i, j, S)`` for the raw positions back from the edge vectors."""
    vectors = np.asarray(graph.edge_vectors(x, h, dtype=mx.float64))
    mask, neighbors = np.asarray(graph.mask), np.asarray(graph.neighbors)
    local = np.asarray(x)[graph.active_indices]
    source, column = np.nonzero(mask)
    target = neighbors[source, column]
    lattice = vectors[source, column] - (local[target] - local[source])
    shift = np.zeros_like(lattice)
    axes = np.flatnonzero(graph.periodic)
    if len(axes):
        exact = lattice @ np.linalg.pinv(h[axes])
        shift[:, axes] = np.rint(exact)
        np.testing.assert_allclose(exact, shift[:, axes], rtol=0, atol=1e-9)
        lattice = lattice - shift[:, axes] @ h[axes]
    np.testing.assert_allclose(lattice, 0.0, rtol=0, atol=1e-9)
    rows = np.column_stack([source, target, shift.astype(int)]).tolist()
    edges = {tuple(row) for row in rows}
    assert len(edges) == len(rows), "duplicate edge"
    return edges


def assert_consistent(graph, x, h):
    """Check the reverse map, the padding, and the order of the slots."""
    neighbors, reverse = np.asarray(graph.neighbors), np.asarray(graph.reverse)
    mask, shifts = np.asarray(graph.mask), np.asarray(graph.shifts)
    vectors = np.asarray(graph.edge_vectors(x, h, dtype=mx.float64))
    rows, width = mask.shape
    own = np.arange(rows * width).reshape(rows, width)
    row = own // width
    flat = reverse.reshape(-1)
    np.testing.assert_array_equal(flat[flat], own.reshape(-1))
    np.testing.assert_array_equal(flat[mask.reshape(-1)] // width, neighbors[mask])
    np.testing.assert_array_equal(neighbors.reshape(-1)[reverse], row)
    np.testing.assert_array_equal(shifts.reshape(-1, 3)[reverse][mask], -shifts[mask])
    np.testing.assert_array_equal(vectors.reshape(-1, 3)[reverse][mask], -vectors[mask])
    np.testing.assert_array_equal(reverse[~mask], own[~mask])
    np.testing.assert_array_equal(neighbors[~mask], row[~mask])
    assert np.linalg.norm(vectors[~mask], axis=-1).min(initial=1.0) > 0.5
    # Edges fill the front of each row in sorted order.
    counts = mask.sum(axis=1)
    np.testing.assert_array_equal(mask, np.arange(width) < counts[:, None])
    for i in range(rows):
        keys = [(neighbors[i, k], *shifts[i, k]) for k in range(counts[i])]
        assert keys == sorted(keys)


def random_cell(rng, size, skew):
    h = np.diag(size * rng.uniform(0.8, 1.2, 3)) + skew * size * rng.uniform(-1, 1, (3, 3))
    return h if np.linalg.det(h) > 0 else h[[1, 0, 2]]


def liquid(rng, count, length, spacing):
    """Place atoms at random with a minimum periodic distance."""
    points = np.zeros((0, 3))
    while len(points) < count:
        trial = rng.uniform(0, length, 3)
        delta = points - trial
        delta -= length * np.rint(delta / length)
        if not len(points) or np.linalg.norm(delta, axis=1).min() > spacing:
            points = np.vstack([points, trial])
    return points


def structures():
    rng = np.random.default_rng(20260909)
    diamond = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    triclinic = np.array([[6.1, 0.0, 0.0], [2.2, 5.3, 0.0], [-0.9, 1.4, 7.2]])
    skewed = np.array([[4.1, 0.0, 0.0], [11.0, 4.5, 0.0], [-9.0, 14.0, 5.0]])
    left_handed = triclinic[[1, 0, 2]]
    water = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
    slab = np.array([[3.2, 0.0, 0.0], [1.6, 2.9, 0.0], [0.0, 0.0, 0.0]])
    tall = np.array([[3.2, 0.0, 0.0], [1.6, 2.9, 0.0], [0.4, 0.3, 5.0]])
    wire = np.array([[0.0, 0.0, 0.0], [0.6, 2.8, 0.3], [0.0, 0.0, 0.0]])
    layers = rng.uniform(-1, 1, (5, 3)) * [4, 4, 9]
    return {
        "isolated atom": (np.array([[1.0, 2.0, 3.0]]), None, OPEN),
        "water molecule": (water, None, OPEN),
        "cluster": (rng.uniform(-9, 9, (60, 3)), None, OPEN),
        "copper, 1 atom": (np.array([[0.3, 0.1, 0.2]]), FCC * 3.615, FULL),
        "iron, 1 atom": (np.zeros((1, 3)), BCC * 2.866, FULL),
        "compressed diamond": (diamond * 3.21, FCC * 3.21, FULL),
        "triclinic": (rng.uniform(-1, 2, (7, 3)) @ triclinic, triclinic, FULL),
        "left-handed cell": (rng.uniform(0, 1, (4, 3)) @ left_handed, left_handed, FULL),
        "strongly skewed": (rng.uniform(0, 1, (3, 3)) @ skewed, skewed, FULL),
        "slab without a third vector": (layers, slab, (True, True, False)),
        "slab with a short third vector": (layers, tall, (True, True, False)),
        "wire": (layers[:3], wire, (False, True, False)),
        "liquid": (liquid(rng, 150, 13.0, 1.9), np.eye(3) * 13.0, FULL),
    }


# Every structure uses the PET-MAD-XS radii. The S and M radii need one structure each,
# because the search range depends on the sum of cutoff and skin alone.
@pytest.mark.parametrize(
    ("name", "cutoff", "skin"),
    [(name, 7.5, 0.5) for name in structures()]
    + [("strongly skewed", 8.0, 0.5), ("triclinic", 8.5, 0.0)],
)
def test_edges_match_brute_force(name, cutoff, skin):
    x, h, pbc = structures()[name]
    graph = build_candidate_graph(x, h, cutoff=cutoff, skin=skin, pbc=pbc)
    assert graph_edges(graph, x, h) == brute_force_edges(x, h, pbc, cutoff + skin)
    assert_consistent(graph, x, h)


@pytest.mark.parametrize("seed", range(40))
def test_random_cells_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    pbc = tuple(bool(axis) for axis in rng.integers(0, 2, 3)) if seed % 2 else FULL
    h = random_cell(rng, rng.uniform(3.0, 9.0), rng.uniform(0.0, 0.7))
    while abs(np.linalg.det(h)) < 25.0:
        h = random_cell(rng, rng.uniform(4.0, 9.0), rng.uniform(0.0, 0.7))
    x = rng.uniform(-1.5, 2.5, (int(rng.integers(1, 9)), 3)) @ h
    radius = rng.uniform(2.0, 7.0)
    graph = build_candidate_graph(x, h, cutoff=radius, skin=0.0, pbc=pbc)
    assert graph_edges(graph, x, h) == brute_force_edges(x, h, pbc, radius)
    assert_consistent(graph, x, h)


def test_neighbors_exactly_at_the_radius_keep_both_directions():
    # A shell of this lattice lies at exactly 8 length units. After a rotation, rounding
    # moves each distance slightly to either side.
    rng = np.random.default_rng(3)
    kept = set()
    for _ in range(20):
        h = FCC * 4.0 @ np.linalg.qr(rng.standard_normal((3, 3)))[0]
        x = np.array([np.zeros(3), 0.5 * h.sum(axis=0)]) + rng.uniform(0, 9, 3)
        graph = build_candidate_graph(x, h, cutoff=8.0, skin=0.0)
        assert_consistent(graph, x, h)
        kept.add(int(np.asarray(graph.mask).sum()))
    assert len(kept) > 1, "the test must reach the rounding boundary"


def test_cutoff_equal_to_a_multiple_of_the_cell_edge():
    # Images then sit exactly on the edge of the search range.
    rng = np.random.default_rng(4)
    for edge in (2.2, 4.0, 4.27, 4.929):
        for multiple in (1, 2, 3):
            for rotation in (np.eye(3), np.linalg.qr(rng.standard_normal((3, 3)))[0]):
                h = np.eye(3) * edge @ rotation
                x = np.array([[0.0, 0.5, 0.0], [0.5, 0.25, 0.0]]) @ h
                graph = build_candidate_graph(x, h, cutoff=multiple * edge, skin=0.0)
                assert_consistent(graph, x, h)


@pytest.mark.parametrize("gap", [5e-10, 1.4e-9])
def test_atoms_that_round_outside_the_cell_keep_their_images(gap):
    # Each first atom lies one rounding step below a lattice plane near 1e7. It wraps to
    # about -2e-9 and the second atom wraps to the opposite face. The cutoff is just below
    # three cell lengths, so the pair needs a shift of four cells.
    h = np.diag([1.1, 20.0, 20.0])
    cutoff = 3.3 - gap
    outside = 0
    for plane in range(9_000_000, 9_000_040):
        x = np.array([[np.nextafter(plane * 1.1, 0.0), 0.0, 0.0], [-1e-17, 0.0, 0.0]])
        graph = build_candidate_graph(x, h, cutoff=cutoff, skin=0.0)
        wrapped = graph.reference_positions
        expected = brute_force_edges(wrapped, h, FULL, cutoff, margin=1e-10)
        assert graph_edges(graph, wrapped, h) == expected
        outside += (0, 1, -4, 0, 0) in expected
    assert outside > 0, "the test must reach the rounding case"


def within(edges, x, h, radius):
    """Select edges by length for raw positions and shifts."""
    return {
        (i, j, *s)
        for i, j, *s in edges
        if np.linalg.norm(x[j] - x[i] + (np.array(s) @ h if h is not None else 0.0)) < radius
    }


@pytest.mark.parametrize("wrapped", [False, True])
def test_reused_list_never_misses_an_edge_during_motion(wrapped):
    rng = np.random.default_rng(11)
    h = random_cell(rng, 7.0, 0.3)
    x = rng.uniform(0, 1, (6, 3)) @ h
    manager = CandidateGraphManager(5.0, skin=0.6)
    drift = rng.standard_normal((6, 3)) * 0.05
    reused = 0
    for _ in range(60):
        x = x + drift + 0.02 * rng.standard_normal(x.shape)
        seen = x - np.floor(x @ np.linalg.inv(h)) @ h if wrapped else x
        before = manager.rebuild_count
        graph = manager.update(seen, h)
        reused += manager.rebuild_count == before
        edges = within(graph_edges(graph, seen, h), seen, h, 5.0)
        assert edges == brute_force_edges(seen, h, FULL, 5.0)
    assert reused >= 20
    assert manager.rebuild_count >= 5


def test_reused_list_never_misses_an_edge_during_cell_changes():
    rng = np.random.default_rng(12)
    reference = random_cell(rng, 6.0, 0.3)
    fractional = rng.uniform(0, 1, (5, 3))
    direction = rng.uniform(-1, 1, (3, 3))
    manager = CandidateGraphManager(5.0, skin=0.6)
    reused = 0
    for step in range(60):
        # The cell expands and contracts twice.
        strain = 0.25 * np.sin(step / 5) * direction + 0.002 * rng.uniform(-1, 1, (3, 3))
        h = reference @ (np.eye(3) + strain)
        x = fractional @ h + 0.02 * rng.standard_normal((5, 3))
        before = manager.rebuild_count
        graph = manager.update(x, h)
        reused += manager.rebuild_count == before
        edges = within(graph_edges(graph, x, h), x, h, 5.0)
        assert edges == brute_force_edges(x, h, FULL, 5.0)
    # A list built for a contracted cell also covers the expanded one, so few rebuilds
    # are expected. Both paths must have run.
    assert reused >= 20
    assert manager.rebuild_count >= 2


@pytest.mark.parametrize(
    "pbc", [(True, True, False), (False, True, True), (False, False, True), OPEN]
)
def test_reused_list_never_misses_an_edge_with_open_axes(pbc):
    rng = np.random.default_rng(21)
    reference = random_cell(rng, 6.0, 0.3)
    reference[~np.array(pbc)] = 0.0
    x = rng.uniform(0, 5, (6, 3))
    manager = CandidateGraphManager(5.0, skin=0.6, pbc=pbc)
    drift = rng.standard_normal((6, 3)) * 0.05
    reused = 0
    for step in range(40):
        strain = 0.1 * np.sin(step / 5) * np.ones((3, 3)) + 0.002 * rng.uniform(-1, 1, (3, 3))
        h = reference @ (np.eye(3) + strain)
        x = x + drift
        before = manager.rebuild_count
        graph = manager.update(x, h)
        reused += manager.rebuild_count == before
        assert within(graph_edges(graph, x, h), x, h, 5.0) == brute_force_edges(x, h, pbc, 5.0)
    assert reused >= 10
    assert manager.rebuild_count >= 2


@pytest.mark.parametrize("open_axes", [[0], [1], [2], [0, 1], [0, 2], [1, 2]])
def test_tiny_cell_noise_does_not_force_a_rebuild_with_missing_vectors(open_axes):
    h = np.eye(3) * 8.0
    h[open_axes] = 0.0
    pbc = [axis not in open_axes for axis in range(3)]
    x = np.array([[1.0, 1.0, 1.0], [3.5, 1.0, 1.0]])
    graph = build_candidate_graph(x, h, cutoff=5.0, pbc=pbc)
    for noise in (1e-17, -1e-17, 1e-12, -1e-12):
        changed = h.copy()
        changed[pbc] += noise
        assert graph.covers(x, changed)


@pytest.mark.parametrize("open_axes", [[0], [1], [2], [0, 1], [0, 2], [1, 2]])
def test_cell_rows_of_open_axes_have_no_effect(open_axes):
    rng = np.random.default_rng(22)
    pbc = np.array([axis not in open_axes for axis in range(3)])
    h = np.eye(3) * 4.0 + rng.uniform(-0.5, 0.5, (3, 3))
    missing, tilted = h.copy(), h.copy()
    missing[open_axes] = 0.0
    tilted[open_axes] += 10.0 * h[pbc].sum(axis=0)
    x = rng.uniform(0, 4, (4, 3))
    graph = build_candidate_graph(x, tilted, cutoff=7.5, pbc=pbc)
    plain = build_candidate_graph(x, missing, cutoff=7.5, pbc=pbc)
    assert graph_edges(graph, x, tilted) == brute_force_edges(x, tilted, pbc, 8.0)
    np.testing.assert_array_equal(graph.reference_cell, plain.reference_cell)
    np.testing.assert_array_equal(graph.shifts, plain.shifts)
    np.testing.assert_allclose(
        np.linalg.inv(graph.reference_cell)[:, pbc], np.linalg.pinv(tilted[pbc]), rtol=0, atol=1e-14
    )
    # Motion inside half the skin keeps the list, also along the open directions.
    normal = graph.reference_cell[open_axes[0]]
    moved = x.copy()
    moved[0] += 0.24 * normal
    assert graph.covers(moved, tilted)
    assert graph.covers(moved, missing)
    moved[0] += 0.02 * normal
    assert not graph.covers(moved, tilted)


def test_adding_or_removing_the_cell_rebuilds_the_graph():
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    h = np.eye(3) * 4.1
    manager = CandidateGraphManager(5.0)
    assert np.asarray(manager.update(x).mask).sum() == 2
    assert graph_edges(manager.update(x, h), x, h) == brute_force_edges(x, h, FULL, 5.5)
    assert np.asarray(manager.update(x).mask).sum() == 2
    assert manager.rebuild_count == 3


def test_rebuild_bound_is_tight_for_two_approaching_atoms():
    x = np.array([[0.0, 0.0, 0.0], [5.7, 0.0, 0.0]])
    graph = build_candidate_graph(x, cutoff=5.0, skin=0.6)
    assert not np.asarray(graph.mask).any()
    # Each atom may move by half the skin. Together they then close the gap.
    assert graph.covers(x + [[0.299, 0, 0], [-0.299, 0, 0]])
    assert not graph.covers(x + [[0.301, 0, 0], [-0.301, 0, 0]])
    # A uniform compression of 0.6 / 5.6 uses the same skin through the cell.
    h = np.eye(3) * 12.0
    graph = build_candidate_graph(x, h, cutoff=5.0, skin=0.6)
    limit = 5.0 / 5.6
    assert graph.covers(x * (limit + 1e-6), h * (limit + 1e-6))
    assert not graph.covers(x * (limit - 1e-6), h * (limit - 1e-6))


def test_wrapping_by_lattice_vectors_changes_nothing():
    rng = np.random.default_rng(13)
    h = random_cell(rng, 6.5, 0.3)
    x = rng.uniform(0, 1, (6, 3)) @ h
    manager = CandidateGraphManager(5.0)
    first = manager.update(x, h)
    vectors = np.asarray(first.edge_vectors(x, h, dtype=mx.float64))
    moved = x + rng.integers(-4, 5, (6, 3)) @ h
    assert manager.update(moved, h) is first
    np.testing.assert_allclose(
        np.asarray(first.edge_vectors(moved, h, dtype=mx.float64)), vectors, rtol=0, atol=1e-12
    )
    assert graph_edges(first, moved, h) == brute_force_edges(moved, h, FULL, 5.5)


def test_atom_order_and_equivalent_cells_give_the_same_graph():
    rng = np.random.default_rng(14)
    h = random_cell(rng, 5.0, 0.3)
    x = rng.uniform(0, 1, (4, 3)) @ h
    base = graph_edges(build_candidate_graph(x, h, cutoff=6.0), x, h)

    order = np.array([2, 0, 3, 1])
    permuted = graph_edges(build_candidate_graph(x[order], h, cutoff=6.0), x[order], h)
    assert {(order[i], order[j], *s) for i, j, *s in permuted} == base

    def lengths(points, cell):
        graph = build_candidate_graph(points, cell, cutoff=6.0)
        vectors = np.asarray(graph.edge_vectors(points, cell, dtype=mx.float64))
        distance = np.where(np.asarray(graph.mask), np.linalg.norm(vectors, axis=-1), np.inf)
        return np.sort(distance, axis=1)

    expected = lengths(x, h)
    skewed = np.array([[1, 1, 0], [0, 1, 2], [0, 0, 1]]) @ h
    np.testing.assert_allclose(lengths(x, skewed), expected, rtol=0, atol=1e-12)
    copies = np.array(list(itertools.product(range(2), repeat=3))) @ h
    supercell = lengths((copies[:, None] + x[None]).reshape(-1, 3), 2 * h)
    np.testing.assert_allclose(supercell, np.tile(expected, (8, 1)), rtol=0, atol=1e-12)


def test_active_atoms_form_their_own_graph():
    rng = np.random.default_rng(15)
    h = random_cell(rng, 6.0, 0.2)
    x = rng.uniform(0, 1, (9, 3)) @ h
    active = np.array([7, 2, 4])
    manager = CandidateGraphManager(5.0, active_indices=active)
    graph = manager.update(x, h)
    np.testing.assert_array_equal(graph.active_indices, active)
    assert graph_edges(graph, x, h) == brute_force_edges(x[active], h, FULL, 5.5)
    others = np.setdiff1d(np.arange(9), active)
    moved = x.copy()
    moved[others] += 3.0
    assert manager.update(moved, h) is graph


def test_cell_object_and_fp32_input_are_accepted():
    x = mx.array([[0.1, 0.2, 0.3], [5.8, 0.2, 0.3]], dtype=mx.float32)
    graph = build_candidate_graph(x, Cell.cubic(6.0), cutoff=2.0)
    vectors = graph.edge_vectors(x, Cell.cubic(6.0))
    assert vectors.dtype == mx.float32
    np.testing.assert_allclose(
        np.asarray(vectors)[:, 0], [[-0.3, 0, 0], [0.3, 0, 0]], rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("cell", [None, np.eye(3) * 6.0], ids=["molecule", "crystal"])
@pytest.mark.parametrize("offset", [1e4, 6e6])
def test_fp32_vectors_keep_their_precision_far_from_the_origin(cell, offset):
    x = np.array([[0.1, 0.2, 0.3], [1.0, 0.8, 0.3], [2.1, 0.7, 1.4]])
    far = x + [offset, -offset, offset]
    graph = build_candidate_graph(far, cell, cutoff=4.0)
    exact = np.asarray(graph.edge_vectors(far, cell, dtype=mx.float64))
    near = np.asarray(graph.edge_vectors(far, cell))
    np.testing.assert_allclose(near, exact, rtol=0, atol=1e-6)


def pair_model(graph, charges, capacity):
    """Return a small energy that needs every part of the graph.

    Each atom has its own cutoff, which depends on all candidates. The edge energy mixes
    each edge with its reverse edge.
    """
    dtype = mx.float64
    charges = mx.array(charges, dtype=dtype)
    probe = mx.array([0.3, -0.7, 0.5], dtype=dtype)

    def energy(vectors):
        distance = mx.sqrt(mx.sum(vectors * vectors, axis=-1))
        near = mx.where(graph.mask, mx.exp(-0.5 * distance), 0.0)
        radius = 3.0 + 1.5 * mx.tanh(mx.sum(near, axis=1))
        pair_radius = 0.5 * (radius[:, None] + radius[graph.neighbors])
        packed = pack_edges(graph, distance <= pair_radius, capacity)
        scaled = packed.gather(distance) / packed.gather(pair_radius)
        weight = mx.where(packed.mask, mx.maximum(1.0 - scaled * scaled, 0.0) ** 3, 0.0)
        slope = mx.sum(packed.gather(vectors) * probe, axis=-1)
        message = weight * slope * charges[:, None]
        reverse = message.reshape(-1)[packed.reverse]
        value = mx.sum((message + 0.4 * reverse) ** 2) + mx.sum(weight)
        return value, packed.counts

    return energy


def evaluate(graph, x, h, charges, capacity):
    energy = pair_model(graph, charges, capacity)
    vectors = graph.edge_vectors(x, h, dtype=mx.float64)
    (value, counts), gradient = mx.value_and_grad(energy)(vectors)
    forces, strain = edge_derivatives(graph, vectors, gradient)
    return value.item(), np.asarray(forces), np.asarray(strain), np.asarray(counts)


@pytest.mark.parametrize("active", [None, [3, 0, 1]], ids=["all atoms", "active region"])
def test_forces_and_strain_match_finite_differences(active):
    rng = np.random.default_rng(16)
    h = np.array([[4.1, 0.0, 0.0], [1.3, 3.8, 0.0], [-0.7, 0.9, 4.4]])
    x = np.array([[0, 0, 0], [0.5, 0.5, 0.1], [0.4, 0.1, 0.6], [0.9, 0.6, 0.5]]) @ h
    charges = rng.uniform(0.5, 1.5, 4 if active is None else 3)
    graph = build_candidate_graph(x, h, cutoff=4.5, skin=0.3, active_indices=active)
    value, forces, strain, counts = evaluate(graph, x, h, charges, 48)
    assert counts.min() > 0 and counts.max() < np.asarray(graph.mask).sum(axis=1).min()

    step = 1e-5
    expected = np.zeros_like(forces)
    for index in np.ndindex(*x.shape):
        shift = np.zeros_like(x)
        shift[index] = step
        high = evaluate(graph, x + shift, h, charges, 48)[0]
        low = evaluate(graph, x - shift, h, charges, 48)[0]
        expected[index] = -(high - low) / (2 * step)
    np.testing.assert_allclose(forces, expected, rtol=0, atol=1e-7 * np.abs(forces).max())
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, rtol=0, atol=1e-12)

    expected = np.zeros((3, 3))
    for index in np.ndindex(3, 3):
        change = np.zeros((3, 3))
        change[index] = step
        high = evaluate(graph, x @ (np.eye(3) + change), h @ (np.eye(3) + change), charges, 48)[0]
        low = evaluate(graph, x @ (np.eye(3) - change), h @ (np.eye(3) - change), charges, 48)[0]
        expected[index] = (high - low) / (2 * step)
    np.testing.assert_allclose(strain, expected, rtol=0, atol=1e-7 * np.abs(strain).max())
    if active is not None:
        np.testing.assert_array_equal(forces[2], 0.0)


def test_unused_slots_never_reach_forces_or_strain():
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [4.0, 0.0, 0.0]])
    graph = build_candidate_graph(x, cutoff=2.0)
    vectors = graph.edge_vectors(x, dtype=mx.float64)
    clean = mx.where(graph.mask[..., None], vectors, 0.0)
    forces, strain = edge_derivatives(graph, vectors, mx.ones_like(vectors) + clean)
    np.testing.assert_array_equal(np.asarray(forces), [[2.0, 1.0, 0.0], [-2.0, -1.0, 0.0], [0] * 3])
    pair = x[1] - x[0]
    np.testing.assert_allclose(np.asarray(strain), 2.0 * np.outer(pair, pair), rtol=0, atol=1e-15)


def test_packing_keeps_exactly_the_selected_edges():
    rng = np.random.default_rng(17)
    h = random_cell(rng, 5.5, 0.3)
    x = rng.uniform(0, 1, (5, 3)) @ h
    graph = build_candidate_graph(x, h, cutoff=5.0)
    vectors = graph.edge_vectors(x, h, dtype=mx.float64)
    keep = mx.sqrt(mx.sum(vectors * vectors, axis=-1)) <= 4.0
    kept = np.asarray(keep & graph.mask)
    for capacity in (int(kept.sum(axis=1).max()), 64, 4096):
        packed = pack_edges(graph, keep, capacity)
        mask, columns = np.asarray(packed.mask), np.asarray(packed.columns)
        reverse = np.asarray(packed.reverse)
        rows, width = mask.shape
        assert width == min(capacity, graph.mask.shape[1])
        np.testing.assert_array_equal(np.asarray(packed.counts), kept.sum(axis=1))
        for i in range(rows):
            np.testing.assert_array_equal(columns[i][mask[i]], np.flatnonzero(kept[i]))
        values = np.asarray(packed.gather(vectors))
        np.testing.assert_array_equal(values.reshape(-1, 3)[reverse][mask], -values[mask])
        np.testing.assert_array_equal(
            reverse[~mask], np.arange(rows * width).reshape(rows, width)[~mask]
        )


@pytest.mark.parametrize("capacity", [0, -3])
def test_packing_needs_a_positive_capacity(capacity):
    graph = build_candidate_graph(np.eye(3), cutoff=2.0)
    with pytest.raises(ValueError, match="capacity must be positive"):
        pack_edges(graph, graph.mask, capacity)


def test_result_does_not_depend_on_array_width_and_overflow_is_visible():
    rng = np.random.default_rng(18)
    h = random_cell(rng, 5.0, 0.2)
    x = rng.uniform(0, 1, (4, 3)) @ h
    charges = rng.uniform(0.5, 1.5, 4)
    narrow = build_candidate_graph(x, h, cutoff=4.5)
    wide = build_candidate_graph(x, h, cutoff=4.5, minimum_capacity=512)
    assert wide.mask.shape[1] == 512
    value, forces, strain, counts = evaluate(narrow, x, h, charges, 64)
    for graph, capacity in ((narrow, int(counts.max())), (wide, 64), (wide, 512)):
        other = evaluate(graph, x, h, charges, capacity)
        np.testing.assert_allclose(other[0], value, rtol=1e-13)
        np.testing.assert_allclose(other[1], forces, rtol=0, atol=1e-12)
        np.testing.assert_allclose(other[2], strain, rtol=0, atol=1e-12)
    short = evaluate(narrow, x, h, charges, int(counts.max()) - 1)
    np.testing.assert_array_equal(short[3], counts)
    retry = evaluate(narrow, x, h, charges, edge_capacity(short[3], limit=MAX_KEPT_EDGES))
    np.testing.assert_allclose(retry[0], value, rtol=1e-13)


def test_capacity_uses_fixed_widths_and_names_the_atom_above_the_limit():
    assert edge_capacity(np.array([0]), limit=1024) == 16
    assert edge_capacity(np.array([3, 17, 5]), limit=1024) == 24
    assert edge_capacity(np.array([3, 17, 5]), limit=1024, minimum=48) == 48
    assert edge_capacity(np.array([1024]), limit=1024) == 1024
    with pytest.raises(ValueError, match="must not exceed 1024"):
        edge_capacity(np.array([1500]), limit=2000)
    with pytest.raises(ValueError, match="must not exceed 1024"):
        edge_capacity(np.array([1]), limit=1024, minimum=2000)
    with pytest.raises(ValueError, match="atom 9 has 257 edges, above the limit of 256"):
        edge_capacity(np.array([3, 257]), limit=256, atom_indices=np.array([4, 9]))


def test_device_miss_checks_old_graph_once_before_rebuilding(monkeypatch):
    cell = np.eye(3) * 8.0
    manager = CandidateGraphManager(2.0, skin=0.5)
    positions = mx.array([[0.0, 0, 0], [2.625, 0, 0], [7.0, 0, 0]], dtype=mx.float32)
    old, _ = manager.update_and_edge_vectors(positions, cell)
    followed = []
    follow = type(old)._follow_mx

    def record(graph, x, h):
        followed.append(graph)
        return follow(graph, x, h)

    monkeypatch.setattr(type(old), "_follow_mx", record)
    delta = mx.array([[0.25, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=mx.float32)
    hit, _ = manager.update_and_edge_vectors(positions + delta, cell)
    assert hit is old and followed == [old]
    followed.clear()

    # The first and second atoms were outside the skin and are now within the cutoff.
    moved = positions + 3 * delta
    new, vectors = manager.update_and_edge_vectors(moved, cell)
    assert new is not old and manager.rebuild_count == 2
    assert sum(graph is old for graph in followed) == 1
    edge = np.asarray(new.mask[0]) & (np.asarray(new.neighbors[0]) == 1)
    np.testing.assert_array_equal(np.asarray(vectors[0])[edge], [[1.875, 0, 0]])


def test_rebuilds_never_shrink_the_array_width():
    atom = np.zeros((1, 3))
    manager = CandidateGraphManager(6.0)
    width = manager.update(atom, np.eye(3) * 3.0).neighbors.shape[1]
    graph = manager.update(atom, np.diag([2.5, 9.0, 9.0]))
    assert manager.rebuild_count == 2
    assert np.asarray(graph.mask).sum() == 4
    assert graph.neighbors.shape[1] == width > 16


@pytest.mark.parametrize("length", [0.3, 0.02, 1e-4])
def test_unphysical_density_fails_before_it_uses_much_memory(length):
    # Positions or cells in the wrong unit look like this.
    with pytest.raises(ValueError, match="units"):
        build_candidate_graph(np.zeros((1, 3)), np.eye(3) * length, cutoff=7.5)


def test_dense_cluster_in_the_wrong_unit_fails():
    rng = np.random.default_rng(19)
    with pytest.raises(ValueError, match="units"):
        build_candidate_graph(rng.uniform(0, 3.0, (3000, 3)), cutoff=7.5)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"cutoff": 0.0}, "cutoff"),
        ({"cutoff": float("nan")}, "cutoff"),
        ({"skin": -0.1}, "skin"),
        ({"positions": np.zeros((0, 3))}, "positions"),
        ({"positions": np.array([[0.0, np.nan, 0.0]])}, "finite"),
        ({"cell": None, "pbc": FULL}, "needs a cell"),
        ({"cell": np.ones((3, 3))}, "independent"),
        ({"cell": np.ones(3)}, "cell"),
        ({"cell": np.diag([9.0, 9.0, np.nan]), "pbc": (True, True, False)}, "finite"),
        ({"cell": np.ones((3, 3)), "pbc": (True, True, False)}, "independent"),
        ({"pbc": (True, True)}, "pbc"),
        ({"active_indices": [0, 0]}, "active_indices"),
        ({"active_indices": [2]}, "active_indices"),
    ],
)
def test_invalid_input_is_rejected(arguments, message):
    options = {
        "positions": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "cell": np.eye(3) * 9.0,
        "cutoff": 3.0,
    } | arguments
    with pytest.raises(ValueError, match=message):
        build_candidate_graph(options.pop("positions"), options.pop("cell"), **options)


def test_changed_atom_count_is_rejected():
    graph = build_candidate_graph(np.zeros((1, 3)), cutoff=3.0)
    with pytest.raises(ValueError, match="expected 1 atoms, got 2"):
        graph.covers(np.zeros((2, 3)))
