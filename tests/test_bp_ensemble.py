"""Device-side committee reductions, numerical limits and force-only dispatch."""

import math
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _bp_ensemble
from mlx_atomistic.core import Cell
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.mlip_train import (
    BehlerParrinelloConfig,
    BehlerParrinelloMLP,
    MLIPEnsemble,
    _bounded_metal_cache,
)
from mlx_atomistic.neighbors import NeighborListManager, build_neighbor_list
from tests.helpers.metal import metal_device


def _case(references):
    models = [
        BehlerParrinelloMLP(
            BehlerParrinelloConfig(
                (1, 8), cutoff=2.0, hidden_dims=(6,), atomic_reference_energies={8: reference}
            ),
            seed=37 + i,
        )
        for i, reference in enumerate(references)
    ]
    term = MLIPEnsemble(models, cutoff=2.0, atomic_numbers=[8, 1, 1, 1])
    cell = Cell.cubic(8.0)
    x = mx.array([[0.25, 0.1, 0.2], [7.8, 0.3, 0.1], [1.0, 0.4, 0.0], [4.0, 4.0, 4.0]])
    pairs = build_neighbor_list(x, cell, cutoff=2.0, skin=0.25).pairs
    return term, x, cell, pairs


def _check_fp32_mean():
    largest = np.finfo(np.float32).max
    tiny = np.finfo(np.float32).tiny
    values = np.array(
        [
            [1e8, 1.0, -1e8],
            [1e20, 1.0, -1e20],
            [largest, largest, largest],
            [tiny, tiny, tiny],
            [np.inf, 0, 0],
            [-np.inf, 0, 0],
            [np.inf, -np.inf, 0],
            [np.nan, 1, 2],
        ],
        dtype=np.float32,
    ).T
    plan = _bp_ensemble.SharedReference.prepare(np.zeros(3))
    result = plan.mean(mx.array(values))
    np.testing.assert_allclose(
        result, [1 / 3, 1 / 3, largest, tiny, np.inf, -np.inf, np.nan, np.nan], rtol=2e-7
    )

    # A non-representable baseline almost cancels the interaction mean.
    baseline = -400000.123456789
    plan = _bp_ensemble.SharedReference.prepare(np.full(3, baseline))
    interactions = np.array([[400000.0] * 3, [1e12, -1e12, 1200000.0]], dtype=np.float32)
    oracle = [math.fsum([*row, *([baseline] * 3)]) / 3 for row in interactions]
    np.testing.assert_allclose(plan.mean(mx.array(interactions.T)), oracle, atol=2e-8)


def test_compensated_mean_preserves_cancellation_range_and_nonfinite_results():
    _check_fp32_mean()
    assert _bp_ensemble.SharedReference.prepare(np.full(3, 2**24)) is not None
    for refs in ([1.0, -1.0], [2**24 + 1], [np.inf], np.zeros(4097)):
        assert _bp_ensemble.SharedReference.prepare(np.asarray(refs)) is None


def test_small_cpu_committee_adds_distinct_references_in_reporting_order():
    refs = np.array([1e20, 1.0, -1e20, 3.0], dtype=np.float64)
    interactions = np.array([[1.0, 2.0], [0.0, 3.0], [0.0, -1.0], [2.0, 5.0]], dtype=np.float32)
    expected = np.mean(interactions.astype(np.float64) + refs[:, None], axis=0)
    actual = _bp_ensemble.cpu_mean(mx.array(interactions), mx.array(refs, dtype=mx.float64))
    np.testing.assert_array_equal(actual, expected.astype(np.float32))


def _no_host_mean(term, x, cell, pairs):
    prediction = term.predict(x, cell=cell, pairs=pairs)
    asarray = np.asarray

    def checked_asarray(value, *args, **kwargs):
        if isinstance(value, mx.array):
            pytest.fail("MD converted a dynamic MLX array to NumPy")
        return asarray(value, *args, **kwargs)

    with (
        patch.object(np, "asarray", checked_asarray),
        patch.object(mx, "eval", side_effect=AssertionError("explicit MD evaluation")),
        patch.object(mx.array, "item", side_effect=AssertionError("MD read a scalar")),
    ):
        energy, forces = term.energy_forces(x, cell=cell, pairs=pairs)
        with (
            patch.object(_bp_ensemble, "cpu_mean", side_effect=AssertionError("energy requested")),
            patch.object(
                _bp_ensemble.SharedReference, "mean", side_effect=AssertionError("energy requested")
            ),
        ):
            only = term._runtime_forces(x, cell=cell, pairs=pairs)
    mx.eval(energy, forces, only)
    assert energy.dtype == forces.dtype == mx.float32
    np.testing.assert_allclose(energy, prediction.energy_mean, rtol=2e-7, atol=2e-6)
    np.testing.assert_allclose(forces, prediction.force_mean, atol=2e-6)
    np.testing.assert_allclose(only, prediction.force_mean, atol=2e-6)


@pytest.mark.parametrize("refs", [[0.0] * 3, [-400000.125] * 3, [1e8, -1e8]])
def test_cpu_ensemble_mean_stays_lazy_for_dense_batched_and_reused_sparse_graphs(refs):
    term, x, cell, pairs = _case(refs)
    assert term.energy_mean_route == "cpu_fp64" and term.supports_compile
    _no_host_mean(term, x, None, None)
    _no_host_mean(term, mx.stack([x, x + 0.1]), cell, None)
    _no_host_mean(term, x, cell, pairs)
    _no_host_mean(term, x, cell, pairs[::-1])


def _check_dense_and_sparse_md(term, x, cell):
    config = SimulationConfig(
        steps=2, dt=0.002, diagnostic_interval=2, compile_force_evaluator=True
    )
    dense = simulate_nve(x, mx.zeros_like(x), cell=cell, force_terms=term, config=config)
    sparse = simulate_nve(
        x,
        mx.zeros_like(x),
        cell=cell,
        force_terms=term,
        neighbor_manager=NeighborListManager(cell, cutoff=2.0, skin=0.25),
        config=config,
    )
    np.testing.assert_allclose(dense.potential_energy, sparse.potential_energy, atol=2e-6)
    np.testing.assert_allclose(dense.final_state.forces, sparse.final_state.forces, atol=2e-6)


def test_compiled_periodic_cpu_ensemble_matches_sparse_md():
    term, x, cell, _ = _case([1e8, -1e8])
    _check_dense_and_sparse_md(term, x, cell)


@pytest.mark.gpu
def test_metal_ensemble_reduction_and_fp64_fallback(monkeypatch):
    cases = (
        ([0.0] * 3, "metal_compensated"),
        ([-400000.123456789] * 3, "metal_compensated"),
        ([1e8, -1e8], "cpu_fp64_fallback"),
        ([1e9, 1e9], "cpu_fp64_fallback"),
    )
    with metal_device(monkeypatch), _bounded_metal_cache():
        _check_fp32_mean()
        for refs, route in cases:
            term, x, cell, pairs = _case(refs)
            assert term.energy_mean_route == route and not term.supports_compile
            with patch.object(_bp_ensemble, "cpu_mean", wraps=_bp_ensemble.cpu_mean) as fallback:
                _no_host_mean(term, x, cell, pairs)
                _no_host_mean(term, mx.stack([x, x + 0.1]), cell, None)
            assert fallback.call_count == (2 if route == "cpu_fp64_fallback" else 0)
            assert mx.default_device() == mx.gpu
            _check_dense_and_sparse_md(term, x, cell)
