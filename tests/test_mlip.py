"""Exercise periodic graph geometry and a composable scalar MLX model on CPU."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import HarmonicBondPotential
from mlx_atomistic.md import SimulationConfig, simulate_npt, simulate_nve, simulate_nvt
from mlx_atomistic.mlip import MLIPForceTerm, MLIPGraph
from mlx_atomistic.neighbors import NeighborListManager, build_neighbor_list


def _quadratic(graph: MLIPGraph) -> mx.array:
    # Each physical pair contributes 0.5 * r^2 over its two directed edges.
    r2 = mx.sum(graph.edge_vectors**2, axis=1)
    return 0.25 * mx.sum(mx.where(graph.edge_mask, r2, 0.0))


def test_induced_graph_has_local_indices_and_directed_periodic_images():
    positions = mx.array(
        [[0.25, 1, 0], [0, 1, 0], [5.75, 1, 0], [0.25, 2, 0], [2, 4, 1]],
        dtype=mx.float32,
    )
    cell = Cell([6.0, 8.0, 10.0])
    pairs = build_neighbor_list(
        positions, cell, cutoff=1.5, skin=0.2, backend="mlx_cell_pairs", sort_pairs=False
    ).pairs
    term = MLIPForceTerm(_quadratic, [6, 1, 7, 8, 9], 1.5, active_indices=[3, 0, 2])
    graph = term.graph(positions, cell, pairs)

    np.testing.assert_array_equal(graph.active_indices, [3, 0, 2])
    np.testing.assert_array_equal(graph.atomic_numbers, [8, 6, 7])
    np.testing.assert_array_equal(graph.positions, np.asarray(positions)[[3, 0, 2]])
    assert graph.edge_index.shape == (2, 6)
    assert graph.edge_shifts.dtype == mx.int32
    assert graph.edge_mask.dtype == mx.bool_
    src, dst = np.asarray(graph.edge_index)
    assert set(zip(src, dst, strict=True)) == {(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)}
    vectors = np.asarray(graph.edge_vectors)
    shifts = np.asarray(graph.edge_shifts)
    local = np.asarray(graph.positions)
    np.testing.assert_array_equal(
        vectors, local[dst] - local[src] + shifts @ np.asarray(graph.cell)
    )
    np.testing.assert_array_equal(shifts[(src == 1) & (dst == 2)], [[-1, 0, 0]])
    np.testing.assert_array_equal(vectors[(src == 1) & (dst == 2)], [[-0.5, 0, 0]])
    np.testing.assert_array_equal(vectors[3:], -vectors[:3])
    np.testing.assert_array_equal(shifts[3:], -shifts[:3])


def test_triclinic_row_vectors_recover_integer_shifts_for_unwrapped_positions():
    cell = Cell.triclinic([[6.0, 0, 0], [2.0, 5.0, 0], [0.5, 1.0, 7.0]])
    positions = mx.array([[0.0, 0.0, 0.0], [10.25, -4.5, 0.5]])
    pairs = build_neighbor_list(positions, cell, cutoff=1.0, backend="mlx_dense_pairs").pairs
    graph = MLIPForceTerm(_quadratic, [1, 1], 1.0).graph(positions, cell, pairs)
    np.testing.assert_array_equal(graph.edge_shifts, [[-2, 1, 0], [2, -1, 0]])
    np.testing.assert_array_equal(graph.edge_vectors, [[0.25, 0.5, 0.5], [-0.25, -0.5, -0.5]])


def test_reused_skin_candidates_update_shifts_and_strict_cutoff_without_host_reads(monkeypatch):
    cell = Cell.cubic(6.0)
    manager = NeighborListManager(cell, cutoff=1.0, skin=0.5)
    term = MLIPForceTerm(_quadratic, [1, 8], 1.0, active_indices=[1, 0])
    outside = mx.array([[5.9375, 0, 0], [1.0, 0, 0]])
    boundary = mx.array([[0.0, 0, 0], [1.0, 0, 0]])
    inside = mx.array([[0.0625, 0, 0], [1.0, 0, 0]])
    pairs = manager.update(outside).pairs
    assert manager.update(boundary).pairs is pairs
    assert manager.update(inside).pairs is pairs
    first = term.graph(outside, cell, pairs)
    np.testing.assert_array_equal(first.edge_mask, [False, False])
    np.testing.assert_array_equal(first.edge_shifts, [[1, 0, 0], [-1, 0, 0]])

    def fail_read(*args, **kwargs):
        pytest.fail("reused candidate evaluation read an array on the host")

    with monkeypatch.context() as patch:
        patch.setattr(mx.array, "item", fail_read)
        patch.setattr(np, "asarray", fail_read)
        at_cutoff = term.graph(boundary, cell, pairs)
        current = term.graph(inside, cell, pairs)
        energy, forces = term.energy_forces(inside, cell, pairs)
        mx.eval(energy, forces)

    assert first.edge_index is at_cutoff.edge_index is current.edge_index
    np.testing.assert_array_equal(at_cutoff.edge_mask, [False, False])
    np.testing.assert_array_equal(current.edge_mask, [True, True])
    np.testing.assert_array_equal(current.edge_shifts, np.zeros((2, 3)))
    np.testing.assert_allclose(energy, 0.5 * 0.9375**2)
    np.testing.assert_array_equal(forces, [[0.9375, 0, 0], [-0.9375, 0, 0]])
    _, outside_forces = term.energy_forces(outside, cell, pairs)
    np.testing.assert_array_equal(outside_forces, np.zeros((2, 3)))

    moved = mx.array([[3.0, 0, 0], [1.0, 0, 0]])
    rebuilt = term.graph(moved, cell, manager.update(moved).pairs)
    assert rebuilt.edge_index.shape == (2, 0)
    assert rebuilt.edge_vectors.shape == rebuilt.edge_shifts.shape == (0, 3)
    assert rebuilt.edge_mask.shape == (0,)


def test_model_gradient_matches_finite_differences_and_system_permutation():
    cell = Cell.cubic(6.0)
    positions = np.array(
        [[0.25, 0.32, 0.17], [0.4, 0.35, 0.21], [5.35, 0.9, 0.3], [0.64, 0.4, 0.78]],
        dtype=np.float32,
    )
    numbers = np.array([8, 1, 7, 6])
    active = np.array([3, 0, 2])

    def model(graph):
        i, j = graph.edge_index
        z = graph.atomic_numbers
        weight = (z[i] + z[j]).astype(mx.float32)
        return 0.25 * mx.sum(
            mx.where(graph.edge_mask, weight * mx.sum(graph.edge_vectors**2, 1), 0)
        )

    term = MLIPForceTerm(model, numbers, cutoff=1.8, active_indices=active)
    pairs = build_neighbor_list(positions, cell, cutoff=1.8).pairs
    energy, forces = term.energy_forces(positions, cell, pairs)
    np.testing.assert_array_equal(forces[1], np.zeros(3))
    np.testing.assert_allclose(mx.sum(forces, axis=0), np.zeros(3), atol=3e-6)

    def oracle(x):
        i, j = active[[0, 0, 1]], active[[1, 2, 2]]
        delta = x[j] - x[i]
        delta -= 6.0 * np.rint(delta / 6.0)
        return 0.5 * np.sum((numbers[i] + numbers[j]) * np.sum(delta**2, axis=1))

    x = positions.astype(np.float64)
    h = 1e-5
    basis = np.eye(x.size).reshape(-1, *x.shape)
    numerical = np.array([(oracle(x - h * e) - oracle(x + h * e)) / (2 * h) for e in basis])
    np.testing.assert_allclose(energy, oracle(x), rtol=2e-6)
    np.testing.assert_allclose(forces, numerical.reshape(x.shape), atol=3e-6)

    perm = np.array([2, 3, 1, 0])
    permuted = MLIPForceTerm(model, numbers[perm], 1.8, np.argsort(perm)[active[::-1]])
    new_pairs = build_neighbor_list(positions[perm], cell, cutoff=1.8).pairs
    new_energy, new_forces = permuted.energy_forces(positions[perm], cell, new_pairs)
    np.testing.assert_allclose(new_energy, energy, rtol=2e-6)
    np.testing.assert_allclose(new_forces, np.asarray(forces)[perm], atol=3e-6)


def test_isolated_active_atom_retains_node_energy_and_has_no_edges():
    cell = Cell.cubic(5.0)
    positions = mx.array([[0.0, 0, 0], [0.5, 0, 0]])
    pairs = build_neighbor_list(positions, cell, cutoff=1.0).pairs
    term = MLIPForceTerm(lambda g: mx.sum(g.atomic_numbers * 0.5) + _quadratic(g), [1, 8], 1, [1])
    assert term.graph(positions, cell, pairs).edge_index.shape == (2, 0)
    energy, forces = term.energy_forces(positions, cell, pairs)
    np.testing.assert_allclose(energy, 4)
    np.testing.assert_array_equal(forces, np.zeros((2, 3)))


def test_delta_plus_classical_nve_matches_two_analytic_bonds():
    positions = mx.array([[0.25, 1, 1], [1.5, 1, 1], [5.5, 1.25, 1]])
    velocities = mx.zeros_like(positions)
    cell = Cell.cubic(6.0)
    classical = HarmonicBondPotential([(0, 1)], k=3.0, length=1.0)
    delta = MLIPForceTerm(_quadratic, [6, 1, 8], 1.5, active_indices=[2, 0], name="delta")
    analytic = HarmonicBondPotential([(0, 2)], k=1.0, length=0.0, name="delta")

    def run(second_term):
        return simulate_nve(
            positions,
            velocities,
            cell=cell,
            force_terms=(classical, second_term),
            neighbor_manager=NeighborListManager(cell, cutoff=1.5, skin=0.4),
            config=SimulationConfig(dt=0.01, steps=6, diagnostic_interval=3),
        )

    actual, expected = run(delta), run(analytic)
    assert set(actual.potential_energy_by_term) == {"bond", "delta"}
    np.testing.assert_allclose(actual.potential_energy, expected.potential_energy, atol=1e-6)
    np.testing.assert_allclose(actual.sampled_positions, expected.sampled_positions, atol=1e-6)
    np.testing.assert_allclose(actual.sampled_velocities, expected.sampled_velocities, atol=1e-6)


@pytest.mark.parametrize("active", [[], [0, 0], [0, 2], [-1], [0.5], [[0]], [True]])
def test_invalid_active_indices_are_rejected(active):
    with pytest.raises(ValueError, match="active_indices"):
        MLIPForceTerm(_quadratic, [1, 8], 1.0, active_indices=active)


@pytest.mark.parametrize("numbers", [[], [0], [119], [1.5], [[1]]])
def test_invalid_atomic_numbers_are_rejected(numbers):
    with pytest.raises(ValueError, match="atomic_numbers"):
        MLIPForceTerm(_quadratic, numbers, 1.0)


@pytest.mark.parametrize("cutoff", [True, 0, -1, np.inf, np.nan])
def test_invalid_cutoffs_are_rejected(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        MLIPForceTerm(_quadratic, [1], cutoff)


def test_requires_periodic_compact_pairs_and_scalar_energy():
    positions = mx.array([[0.0, 0, 0], [0.5, 0, 0]])
    cell = Cell.cubic(5.0)
    pairs = build_neighbor_list(positions, cell, cutoff=1.0).pairs
    term = MLIPForceTerm(_quadratic, [1, 8], 1)
    with pytest.raises(ValueError, match="periodic cell"):
        term.energy_forces(positions, None, pairs)
    with pytest.raises(ValueError, match="compact periodic neighbor pairs"):
        term.energy_forces(positions, cell)
    with pytest.raises(ValueError, match="positions"):
        term.energy_forces(positions[:1], cell, pairs)
    with pytest.raises(ValueError, match="int32"):
        term.energy_forces(positions, cell, pairs.astype(mx.float32))
    for invalid in ([[0, 0]], [[1, 0]], [[-1, 0]], [[0, 2]]):
        with pytest.raises(ValueError, match="i < j"):
            term.energy_forces(positions, cell, mx.array(invalid))
    for value in (1.0, mx.array(1), mx.array([1.0])):
        bad = MLIPForceTerm(lambda g, value=value: value, [1, 8], 1)
        with pytest.raises(ValueError, match="floating-point scalar"):
            bad.energy_forces(positions, cell, pairs)


def test_pressure_diagnostics_reject_model_without_virial():
    term = MLIPForceTerm(_quadratic, [1, 1], 1.0)
    assert term.supports_virial is False
    with pytest.raises(ValueError, match="missing virial support.*mlip"):
        simulate_nve(
            mx.zeros((2, 3)),
            mx.zeros((2, 3)),
            force_terms=term,
            cell=Cell.cubic(5.0),
            config=SimulationConfig(steps=1, pressure_diagnostics=True),
        )


@pytest.mark.parametrize("simulate", [simulate_nve, simulate_nvt])
def test_manager_must_cover_physical_cutoff_in_the_same_cell(simulate):
    cell = Cell.cubic(10.0)
    term = MLIPForceTerm(_quadratic, [1, 1], 2.0)
    kwargs = dict(
        force_terms=term,
        cell=cell,
        config=SimulationConfig(steps=1, pressure_diagnostics=False),
    )
    x = mx.array([[0.0, 0, 0], [1.5, 0, 0]])
    for manager in (None, NeighborListManager(cell=cell, cutoff=1.0, skin=2.0)):
        with pytest.raises(ValueError, match="mlip requires a neighbor manager with cutoff"):
            simulate(x, mx.zeros_like(x), neighbor_manager=manager, **kwargs)
    manager = NeighborListManager(cell=Cell.cubic(11.0), cutoff=2.0)
    with pytest.raises(ValueError, match="share a periodic cell"):
        simulate(x, mx.zeros_like(x), neighbor_manager=manager, **kwargs)


def test_npt_rejects_fixed_cell_model_even_without_pressure_diagnostics():
    cell = Cell.cubic(10.0)
    term = MLIPForceTerm(_quadratic, [1, 1], 2.0)
    with pytest.raises(ValueError, match="mlip does not support NPT"):
        simulate_npt(
            mx.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
            mx.zeros((2, 3)),
            cell=cell,
            force_terms=term,
            neighbor_manager=NeighborListManager(cell=cell, cutoff=2.0),
            config=SimulationConfig(steps=1, pressure_diagnostics=False),
        )


def test_non_periodic_graph_caches_dense_edges_and_matches_finite_differences(monkeypatch):
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.9, 0.2, -0.1], [1.6, 0.8, 0.3], [0.3, 1.3, -0.4]],
        dtype=np.float32,
    )
    numbers = np.array([8, 1, 8, 1])
    active = np.array([3, 0, 2])
    cutoff = 3.0

    def smooth_model(graph: MLIPGraph) -> mx.array:
        r2 = mx.sum(graph.edge_vectors**2, axis=1)
        safe_r = mx.sqrt(mx.where(graph.edge_mask, r2, 1.0))
        fc = mx.where(graph.edge_mask, 0.5 * (mx.cos(np.pi * safe_r / cutoff) + 1.0), 0.0)
        return 0.5 * mx.sum(fc * (safe_r - 1.1) ** 2)

    term = MLIPForceTerm(
        smooth_model, numbers, cutoff=cutoff, active_indices=active, periodic=False
    )
    assert MLIPForceTerm.uses_neighbor_list is True
    assert term.uses_neighbor_list is False
    assert term.periodic is False
    assert term.required_neighbor_cutoff is None

    first = term.graph(positions, cell=None, pairs=None)
    assert first.cell is None
    assert first.edge_index.shape == (2, 6)
    np.testing.assert_array_equal(first.edge_shifts, np.zeros((6, 3), dtype=np.int32))
    src, dst = np.asarray(first.edge_index)
    local = np.asarray(first.positions)
    np.testing.assert_allclose(first.edge_vectors, local[dst] - local[src], atol=1e-6)
    np.testing.assert_allclose(first.edge_vectors[3:], -first.edge_vectors[:3], atol=1e-6)

    def fail_read(*args, **kwargs):
        pytest.fail("non-periodic dense pair evaluation read an array on the host")

    with monkeypatch.context() as patch:
        patch.setattr(mx.array, "item", fail_read)
        patch.setattr(np, "asarray", fail_read)
        second = term.graph(mx.array(positions), cell=None, pairs=None)
        energy, forces = term.energy_forces(mx.array(positions), cell=None, pairs=None)
        mx.eval(energy, forces)

    assert second.edge_index is first.edge_index
    np.testing.assert_array_equal(forces[1], np.zeros(3))
    np.testing.assert_allclose(mx.sum(forces, axis=0), np.zeros(3), atol=1e-5)

    h = 1e-3
    numerical = np.zeros_like(positions, dtype=np.float64)
    for atom_idx in range(positions.shape[0]):
        for axis in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[atom_idx, axis] += h
            minus[atom_idx, axis] -= h
            e_plus, _ = term.energy_forces(plus, cell=None, pairs=None)
            e_minus, _ = term.energy_forces(minus, cell=None, pairs=None)
            numerical[atom_idx, axis] = -(float(e_plus.item()) - float(e_minus.item())) / (2.0 * h)
    np.testing.assert_allclose(np.asarray(forces), numerical, atol=1e-3)

    explicit_pairs = mx.array([[0, 2], [0, 3], [2, 3]], dtype=mx.int32)
    e_explicit, f_explicit = term.energy_forces(positions, cell=None, pairs=explicit_pairs)
    np.testing.assert_allclose(e_explicit, energy, atol=1e-6)
    np.testing.assert_allclose(f_explicit, forces, atol=1e-6)


def test_non_periodic_validation_and_single_active_atom():
    with pytest.raises(TypeError, match="periodic must be a bool"):
        MLIPForceTerm(_quadratic, [1, 8], 1.0, periodic=1)  # type: ignore[arg-type]

    term = MLIPForceTerm(_quadratic, [1, 8], 2.0, periodic=False)
    pos = mx.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="non-periodic MLIPForceTerm requires cell=None"):
        term.graph(pos, cell=Cell.cubic(5.0))
    with pytest.raises(ValueError, match="non-periodic MLIPForceTerm requires cell=None"):
        term.energy_forces(pos, cell=Cell.cubic(5.0))

    single = MLIPForceTerm(
        lambda g: mx.sum(g.atomic_numbers.astype(mx.float32)) + _quadratic(g),
        [1, 8],
        2.0,
        active_indices=[1],
        periodic=False,
    )
    graph = single.graph(pos, cell=None, pairs=None)
    assert graph.cell is None
    assert graph.edge_index.shape == (2, 0)
    energy, forces = single.energy_forces(pos, cell=None, pairs=None)
    np.testing.assert_allclose(energy, 8.0)
    np.testing.assert_array_equal(forces, np.zeros((2, 3)))

    class _SpeciesCutoffModel:
        class _Cfg:
            species = (1, 8)
            cutoff = 4.0

        config = _Cfg()

        def __call__(self, g: MLIPGraph) -> mx.array:
            return _quadratic(g)

    model = _SpeciesCutoffModel()
    with pytest.raises(ValueError, match="does not support atomic numbers"):
        MLIPForceTerm(model, [6, 1, 8], 4.0, periodic=False)
    # Inactive unsupported atom is allowed when active_indices excludes it.
    active_only = MLIPForceTerm(model, [6, 1, 8], 4.0, active_indices=[1, 2], periodic=False)
    assert active_only.uses_neighbor_list is False
    with pytest.raises(ValueError, match="must be >= model.config.cutoff"):
        MLIPForceTerm(model, [1, 8], 3.5, periodic=False)


@pytest.mark.parametrize("compile_force_evaluator", [False, True])
def test_non_periodic_mlip_runs_nve_and_nvt_without_neighbor_manager(compile_force_evaluator):
    cutoff = 4.0

    def smooth_morse(graph: MLIPGraph) -> mx.array:
        r2 = mx.sum(graph.edge_vectors**2, axis=1)
        safe_r = mx.sqrt(mx.where(graph.edge_mask, r2, 1.0))
        fc = mx.where(graph.edge_mask, 0.5 * (mx.cos(np.pi * safe_r / cutoff) + 1.0), 0.0)
        return 0.5 * mx.sum(fc * 2.0 * (1.0 - mx.exp(-1.2 * (safe_r - 1.1))) ** 2)

    positions = mx.array([[0.0, 0.0, 0.0], [1.18, 0.05, 0.0], [0.45, 1.05, 0.1]], dtype=mx.float32)
    velocities = mx.array([[0.02, -0.01, 0.0], [-0.01, 0.03, 0.0], [-0.01, -0.02, 0.0]])
    term = MLIPForceTerm(smooth_morse, [8, 1, 1], cutoff=cutoff, name="gas_mlip", periodic=False)

    nve = simulate_nve(
        positions,
        velocities,
        masses=mx.array([16.0, 1.0, 1.0]),
        cell=None,
        force_terms=term,
        neighbor_manager=None,
        config=SimulationConfig(
            dt=0.002,
            steps=40,
            diagnostic_interval=1,
            compile_force_evaluator=compile_force_evaluator,
        ),
    )
    assert set(nve.potential_energy_by_term) == {"gas_mlip"}
    total_e = np.asarray(nve.total_energy)
    assert np.all(np.isfinite(total_e))
    assert float(np.max(np.abs(total_e - total_e[0]))) < 1e-4

    nvt = simulate_nvt(
        positions,
        velocities,
        masses=mx.array([16.0, 1.0, 1.0]),
        cell=None,
        force_terms=term,
        neighbor_manager=None,
        config=SimulationConfig(
            dt=0.002,
            steps=15,
            diagnostic_interval=5,
            compile_force_evaluator=compile_force_evaluator,
        ),
    )
    assert np.all(np.isfinite(np.asarray(nvt.final_state.positions)))
    assert np.all(np.isfinite(np.asarray(nvt.final_state.velocities)))
