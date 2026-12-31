"""Local Behler-Parrinello rows against the dense descriptor and gradient oracle."""

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mutils
import numpy as np
import pytest

import mlx_atomistic.md as md
import mlx_atomistic.mlip_train as bp
from mlx_atomistic import _admission
from mlx_atomistic.core import Cell
from mlx_atomistic.force_runtime import _PreparedForcePipeline
from mlx_atomistic.forcefields import CoulombPotential, HarmonicBondPotential
from mlx_atomistic.mlip import MLIPForceTerm
from mlx_atomistic.neighbors import NeighborListManager, build_neighbor_list
from tests.helpers.metal import metal_device


def _model(envelope="cosine"):
    config = bp.BehlerParrinelloConfig(
        (1, 8),
        cutoff=2.0,
        hidden_dims=(8, 5),
        radial_etas=(0.1, 0.5),
        radial_shifts=(0.0, 1.0),
        angular_etas=(0.05,),
        angular_zetas=(1.0, 2.5),
        cutoff_envelope=envelope,
    )
    return bp.BehlerParrinelloMLP(config, seed=81)


def _seam():
    cell = Cell.triclinic([[8.0, 0, 0], [1.5, 7.5, 0], [0.2, -0.25, 8.0]])
    p = mx.array(
        [
            [0.125, 0.2, 0.3],
            [7.9, 0.1, 0.2],
            [0.9, 0.4, 0.3],
            [0.2, 1.0, 0.2],
            [2.125, 0.2, 0.3],
            [2.4, 0.5, 0.55],
            [4.2, 3.8, 3.7],
            [3.1, 2.8, 6.2],
            [0.6, 0.2, 0.1],
        ],
        dtype=mx.float32,
    )
    z = [8, 1, 8, 1, 8, 1, 8, 1, 1]
    active = [5, 0, 3, 2, 7, 4, 1, 6]
    pairs = build_neighbor_list(p, cell, cutoff=2.0, skin=0.5, backend="mlx_dense_pairs").pairs
    return p, z, cell, active, pairs


def _no_read(*args, **kwargs):
    pytest.fail("host read on a reused candidate generation")


@pytest.mark.parametrize("envelope", ["cosine", "hard"])
def test_compact_graph_matches_dense_across_seam_cutoff_and_rebuild(monkeypatch, envelope):
    p, z, cell, active, pairs = _seam()
    model, dense = _model(envelope), _model(envelope)
    term = MLIPForceTerm(model, z, 2.0, active)
    # The plain callable bypasses topology preparation on the oracle.
    oracle = MLIPForceTerm(lambda g: dense(g), z, 2.0, active)
    first = term.graph(p, cell, pairs)
    assert np.any(np.asarray(first.edge_shifts))
    assert not np.all(np.asarray(first.edge_mask))
    before = model.inspect(first)
    layout = model._prepared_edges[2]
    assert layout is not None
    moved = p.at[1, 0].add(-7.85).at[4, 0].add(-0.125)
    current = term.graph(moved, cell, pairs)
    assert model._prepared_edges[2] is layout
    assert not np.array_equal(first.edge_shifts, current.edge_shifts)
    assert not np.array_equal(first.edge_mask, current.edge_mask)
    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", _no_read)
        patch.setattr(mx.array, "item", _no_read)
        compiled = mx.compile(lambda x: term.energy_forces(x, cell, pairs))
        e, f = compiled(moved)
        mx.eval(e, f)
    expected_e, expected_f = oracle.energy_forces(moved, cell, pairs)
    np.testing.assert_allclose(e, expected_e, atol=2e-6)
    np.testing.assert_allclose(f, expected_f, atol=3e-6)
    np.testing.assert_array_equal(f[8], np.zeros(3))  # Inactive atom.

    for coords, generation in ((p, pairs), (moved, pairs), (moved, pairs[::-1])):
        graph = term.graph(coords, cell, generation)
        actual = model.inspect(graph)
        expected = dense.inspect(graph)
        np.testing.assert_allclose(actual.descriptors, expected.descriptors, atol=2e-6)
        atomic = model.atomic_energies(graph)
        np.testing.assert_allclose(atomic, expected.atomic_energies, atol=2e-6)
        np.testing.assert_allclose(model.total_energy_f64(graph), expected.total_energy, atol=2e-6)
        e, f = term.energy_forces(coords, cell, generation)
        ref_e, ref_f = oracle.energy_forces(coords, cell, generation)
        np.testing.assert_allclose(e, ref_e, atol=2e-6)
        np.testing.assert_allclose(f, ref_f, atol=3e-6)
    assert model._prepared_edges[2] is not layout
    # A graph retained by the caller must never see a newer table of the same shape.
    np.testing.assert_allclose(model.inspect(first).descriptors, before.descriptors, atol=2e-6)
    step = 1e-3
    plus = term.energy_forces(moved.at[3, 1].add(step), cell, pairs)[0]
    minus = term.energy_forces(moved.at[3, 1].add(-step), cell, pairs)[0]
    np.testing.assert_allclose(-(plus - minus) / (2 * step), expected_f[3, 1], atol=2e-4)
    permuted = MLIPForceTerm(model, z, 2.0, active[::-1])
    perm_e, perm_f = permuted.energy_forces(moved, cell, pairs)
    np.testing.assert_allclose(perm_e, expected_e, atol=2e-6)
    np.testing.assert_allclose(perm_f, expected_f, atol=3e-6)


def test_committee_uses_one_prepared_graph_per_prediction(monkeypatch):
    p, z, cell, _, pairs = _seam()
    ensemble = bp.MLIPEnsemble([_model(), _model("hard")], cutoff=2.0, atomic_numbers=z)
    expected = ensemble.predict(p, cell=cell)
    layouts = []
    original = bp._local_graph_descriptors

    def record(graph, layout, config):
        layouts.append(layout)
        return original(graph, layout, config)

    monkeypatch.setattr(bp, "_local_graph_descriptors", record)
    actual = ensemble.predict(p, cell=cell, pairs=pairs)
    assert len(layouts) == 2 and layouts[0] is layouts[1]
    np.testing.assert_allclose(actual.member_energies, expected.member_energies, atol=2e-6)
    np.testing.assert_allclose(actual.member_forces, expected.member_forces, atol=3e-6)


def _optional_list_term(kind):
    if kind == "ensemble":
        return bp.MLIPEnsemble([_model()], cutoff=2.0, atomic_numbers=[1, 8])
    return MLIPForceTerm(_model(), [1, 8], cutoff=2.0, periodic=False)


@pytest.mark.parametrize("kind", ["ensemble", "isolated"])
def test_nve_accepts_dense_or_covering_lists_and_rejects_short_cutoffs(kind):
    listing_cell = Cell.cubic(10.0)
    cell = listing_cell if kind == "ensemble" else None
    x = mx.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    term = _optional_list_term(kind)

    def run(manager):
        return md.simulate_nve(
            x,
            mx.zeros_like(x),
            force_terms=term,
            cell=cell,
            neighbor_manager=manager,
            config=md.SimulationConfig(steps=2, dt=0.002, diagnostic_interval=2),
        )

    dense = run(None)
    covered = run(NeighborListManager(listing_cell, cutoff=2.0, skin=0.0))
    assert np.max(np.abs(np.asarray(dense.final_state.forces))) > 1e-4
    np.testing.assert_allclose(covered.potential_energy, dense.potential_energy, atol=1e-6)
    np.testing.assert_allclose(covered.final_state.forces, dense.final_state.forces, atol=1e-6)
    for skin in (0.0, 1.0):
        with pytest.raises(ValueError, match=f"{term.name} requires .*cutoff >= 2.0"):
            run(NeighborListManager(listing_cell, cutoff=1.0, skin=skin))


@pytest.mark.parametrize("kind", ["ensemble", "isolated"])
def test_optional_list_forces_are_recomputed_after_a_speculative_neighbor_miss(kind):
    listing_cell = Cell.cubic(10.0)
    cell = listing_cell if kind == "ensemble" else None
    outside = mx.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    inside = mx.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    manager = NeighborListManager(listing_cell, cutoff=2.0, skin=0.1)
    terms = (
        HarmonicBondPotential([(0, 1)], k=1.0, length=1.0),
        _optional_list_term(kind),
        CoulombPotential([1.0, -1.0], cutoff=2.0),
    )
    pipeline = _PreparedForcePipeline.prepare(terms, cell=cell)
    old = pipeline.bind(manager.update(outside))
    independent, dependent = old.split_forces(inside)
    submission = md._SpeculativeForceSubmission(
        probe=None, binding=old, independent_forces=independent, dependent_forces=dependent
    )
    current = pipeline.bind(manager.update(inside))
    assert current is not old
    actual, reused = md._resolve_speculative_step(submission, current, inside, inside)
    assert not reused and actual is not None
    np.testing.assert_allclose(actual, current.forces(inside), atol=1e-6)


def _count_angular_slots(monkeypatch):
    original = bp._compute_angular_chunk
    shapes = []

    def counted(vec, *args):
        shapes.append(vec.shape[:3])
        return original(vec, *args)

    monkeypatch.setattr(bp, "_compute_angular_chunk", counted)
    return shapes


@pytest.mark.parametrize("hub", [False, True])
def test_angular_work_is_bounded_by_each_centers_candidate_degree(monkeypatch, hub):
    atoms = 129
    coords = mx.array([[0.8 * i, 0.2 * (i % 2), 0.0] for i in range(atoms)])
    pairs = [(i, j) for i in range(atoms) for j in range(i + 1, min(i + 3, atoms))]
    if hub:
        pairs.extend((0, j) for j in range(3, atoms))
    degrees = np.bincount(np.asarray(pairs).ravel(), minlength=atoms)
    term = MLIPForceTerm(_model(), [1] * atoms, 2.0, periodic=False)
    shapes = _count_angular_slots(monkeypatch)
    monkeypatch.setattr(bp, "_graph_to_batch_geometry", _no_read)
    e, f = term.energy_forces(coords, pairs=mx.array(pairs, dtype=mx.int32))
    mx.eval(e, f)
    assert np.isfinite(e.item()) and np.isfinite(np.asarray(f)).all()
    slots = sum(b * n * k**2 for b, n, k in shapes)
    assert sum(degrees**2) <= slots < 4 * sum(degrees**2)
    assert slots < atoms**3 // 20
    if not hub:
        assert max(k for _, _, k in shapes) == 4


def test_isolated_centers_have_zero_descriptors_and_repeated_edges_keep_dense_semantics():
    model = _model()
    term = MLIPForceTerm(model, [1, 8, 1, 8], 2.0, periodic=False)
    p = mx.array([[0.4 * i, 0.0, 0.0] for i in range(4)])
    empty = mx.zeros((0, 2), dtype=mx.int32)
    graph = term.graph(p, pairs=empty)
    assert model._prepared_edges[2].groups == ()
    np.testing.assert_array_equal(model.inspect(graph).descriptors, 0.0)
    np.testing.assert_array_equal(term.energy_forces(p, pairs=empty)[1], 0.0)
    duplicate = mx.array([[0, 1], [0, 1]], dtype=mx.int32)
    graph = term.graph(p, pairs=duplicate)
    assert model._prepared_edges[2] is None
    np.testing.assert_array_equal(model(graph), _model()(graph))


def test_local_packing_and_descriptor_allocation_require_admission(monkeypatch):
    p, z, cell, active, pairs = _seam()
    model = _model()
    term = MLIPForceTerm(model, z, 2.0, active)

    def deny(size):
        assert size > 0
        raise MemoryError("denied")

    with monkeypatch.context() as patch:
        patch.setattr(model._packing_admission, "check", deny)
        patch.setattr(np, "lexsort", _no_read)
        with pytest.raises(MemoryError, match="denied"):
            term.energy_forces(p, cell, pairs)
    graph = term.graph(p, cell, pairs)
    monkeypatch.setattr(model._inference_admission, "check", deny)
    monkeypatch.setattr(bp, "_local_graph_descriptors", _no_read)
    with pytest.raises(MemoryError, match="denied"):
        model(graph)


def test_dense_angular_forecast_covers_every_center_without_allocating_the_frame():
    config = _model().config
    atoms = 1024
    dense = bp._descriptor_workspace_values(config, atoms)
    assert dense == bp._descriptor_workspace_values(config, atoms, width=atoms)
    assert dense > bp._descriptor_workspace_values(config, atoms, width=atoms - 2)
    assert dense >= atoms**3


def test_one_full_degree_center_requires_dense_admission_before_angles(monkeypatch):
    atoms = 65
    # The center sees both groups. Each other atom sees only its own group and the center.
    positions = np.zeros((1, atoms, 3))
    positions[0, 1:, 0] = np.tile([-1.5, 1.5], 32)
    positions[0, :, 1] = np.linspace(0.0, 0.5, atoms)
    z = np.ones(atoms, dtype=np.int32)
    data = bp.MLIPDataset(z, positions, np.zeros(1), np.zeros_like(positions), np.array(["a"]))
    model = _model()
    term = MLIPForceTerm(model, z, 2.0, periodic=False)
    floor = 4 * bp._descriptor_workspace_values(model.config, atoms, width=atoms - 2)

    def limited_grant(*, additional_bytes):
        if additional_bytes >= floor:
            raise MemoryError("dense angular workspace")
        return additional_bytes

    def unexpected_descriptors(*args, **kwargs):
        pytest.fail("dense descriptors ran without an all-center grant")

    monkeypatch.setattr(_admission, "admit", limited_grant)
    monkeypatch.setattr(bp, "_compute_descriptors_batch", unexpected_descriptors)
    with pytest.raises(MemoryError, match="dense angular workspace"):
        model.fit_descriptor_standardization(data)
    with pytest.raises(MemoryError, match="dense angular workspace"):
        bp.evaluate_mlip(model, data)
    with pytest.raises(MemoryError, match="dense angular workspace"):
        bp.train_mlip(model, data, epochs=1, standardize_descriptors=False)
    with pytest.raises(MemoryError, match="dense angular workspace"):
        term.energy_forces(positions[0])


def test_independent_models_admit_retained_rows_and_keep_weights_unchanged(monkeypatch):
    p, z, cell, active, pairs = _seam()
    models = [_model(), _model()]
    terms = [MLIPForceTerm(model, z, 2.0, active) for model in models]
    indices = [term._edge_index(pairs) for term in terms]
    before = models[0].state_dict()
    trainable = [k for k, _ in mutils.tree_flatten(models[0].trainable_parameters())]
    calls = []

    def grant(*, additional_bytes):
        calls.append(additional_bytes)
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", grant)
    with _admission.workspace_scope():
        for term, edges in zip(terms, indices, strict=True):
            assert term.graph(p, cell, pairs).edge_index is edges
            assert term.graph(p, cell, pairs).edge_index is edges
    assert len(calls) == 2 and calls[0] == calls[1] > 0
    assert [k for k, _ in mutils.tree_flatten(models[0].trainable_parameters())] == trainable
    after = models[0].state_dict()
    assert before.keys() == after.keys()
    for name in before:
        np.testing.assert_array_equal(after[name], before[name])


def _force_loss(model, pos, z, cells, rows):
    def loss(net):
        e, f = bp._batch_energy_forces_bp(net, pos, z, cells, rows)
        return mx.sum(e**2) + mx.sum(f**2), (e, f)

    (value, (e, f)), grad = nn.value_and_grad(model, loss)(model)
    arrays = [value, e, f, *(v for _, v in mutils.tree_flatten(grad))]
    mx.eval(*arrays)
    return arrays


@pytest.mark.parametrize("periodic", [False, True])
def test_local_batches_match_force_loss_parameter_gradients(monkeypatch, periodic):
    p, z, cell, _, _ = _seam()
    # Include a tiny separation and collinear neighbors in the second frame.
    other = p.at[0].add(-p[0])
    other[1:4] = mx.array([[1e-19, 0, 0], [0.4, 0, 0], [0.8, 0, 0]])
    positions = mx.stack([p, other])
    species = mx.array([z, z[::-1]], dtype=mx.int32)
    cells = mx.stack([cell.matrix, cell.matrix]) if periodic else None
    model = _model()
    reference = _force_loss(model, positions, species, cells, None)
    monkeypatch.setattr(bp, "_ANGULAR_CHUNK_THRESHOLD", 4)
    monkeypatch.setattr(bp, "_ANGULAR_CHUNK_SIZE", 3)
    rows = bp._prepare_batch_rows(positions, cells, model.config)
    assert rows is not None
    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", _no_read)
        patch.setattr(mx.array, "item", _no_read)
        actual = _force_loss(model, positions, species, cells, rows)
    for observed, expected in zip(actual, reference, strict=True):
        assert np.all(np.isfinite(np.asarray(observed)))
        np.testing.assert_allclose(observed, expected, atol=2e-5, rtol=2e-5)


def _line_dataset(atoms=65):
    positions = np.zeros((2, atoms, 3))
    positions[:, :, 0] = 0.8 * np.arange(atoms)
    positions[1, :, 1] = 0.2 * np.cos(np.arange(atoms))
    return bp.MLIPDataset(
        np.ones(atoms, dtype=np.int32),
        positions,
        np.zeros(2),
        np.zeros_like(positions),
        np.array(["a", "b"]),
    )


def test_training_standardization_and_evaluation_use_local_angles(monkeypatch):
    data = _line_dataset()
    model = _model()
    shapes = _count_angular_slots(monkeypatch)
    result = bp.train_mlip(model, data, epochs=1, batch_size=2)
    metrics = bp.evaluate_mlip(model, data, batch_size=2)
    assert np.isfinite(result.train_loss[0]) and np.isfinite(metrics.force_rmse)
    assert sum(b * n * k**2 for b, n, k in shapes) == 3 * 2 * data.n_atoms * 4**2


def test_inspection_skips_angular_work_for_65_isolated_atoms(monkeypatch):
    positions = np.zeros((65, 3))
    positions[:, 0] = 10.0 * np.arange(65)
    shapes = _count_angular_slots(monkeypatch)
    inspection = _model().inspect(positions, [1] * 65)
    np.testing.assert_array_equal(inspection.descriptors, 0.0)
    assert shapes == []


@pytest.mark.gpu
def test_metal_local_bp_matches_dense_cpu(monkeypatch):
    p, z, cell, active, pairs = _seam()
    cpu = _model()
    e_cpu, f_cpu = MLIPForceTerm(lambda g: cpu(g), z, 2.0, active).energy_forces(p, cell, pairs)
    expected = [np.array(e_cpu), np.array(f_cpu)]
    with metal_device(monkeypatch), bp._bounded_metal_cache():
        p, z, cell, active, pairs = _seam()
        shapes = _count_angular_slots(monkeypatch)
        term = MLIPForceTerm(_model(), z, 2.0, active)
        e_gpu, f_gpu = term.energy_forces(p, cell, pairs)
        mx.eval(e_gpu, f_gpu)
        assert mx.default_device() == mx.gpu
        assert shapes and all(k < len(active) for _, _, k in shapes)
        np.testing.assert_allclose(e_gpu, expected[0], rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(f_gpu, expected[1], rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_metal_local_force_loss_and_training_match_cpu(monkeypatch):
    data = _line_dataset()
    cpu = bp.train_mlip(_model(), data, epochs=1, batch_size=2, standardize_descriptors=False)
    p, z, cell, _, _ = _seam()
    reference = _force_loss(_model(), p[None], mx.array([z]), cell.matrix[None], None)
    with metal_device(monkeypatch), bp._bounded_metal_cache():
        shapes = _count_angular_slots(monkeypatch)
        gpu = bp.train_mlip(_model(), data, epochs=1, batch_size=2, standardize_descriptors=False)
        assert shapes and max(k for _, _, k in shapes) == 4
        np.testing.assert_allclose(gpu.train_loss, cpu.train_loss, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(gpu.train_force_rmse, cpu.train_force_rmse, atol=1e-4, rtol=1e-4)

        monkeypatch.setattr(bp, "_ANGULAR_CHUNK_THRESHOLD", 4)
        model = _model()
        p, z, cell, _, _ = _seam()
        rows = bp._prepare_batch_rows(p[None], cell.matrix[None], model.config)
        assert rows is not None
        actual = _force_loss(model, p[None], mx.array([z]), cell.matrix[None], rows)
        assert mx.default_device() == mx.gpu
        for observed, expected in zip(actual, reference, strict=True):
            np.testing.assert_allclose(observed, expected, atol=1e-4, rtol=1e-4)
