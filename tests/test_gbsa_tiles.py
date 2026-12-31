"""Independent dense reductions and workspace checks for the GB-OBC tile passes."""

from itertools import combinations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell, _stricter_limit
from mlx_atomistic.gbsa import GBSAForcePotential, _tile_mask, _tile_ranges
from mlx_atomistic.lj import _lj_workspace_bytes
from tests.helpers.metal import metal_device


def _example(n=11, width=4):
    rng = np.random.default_rng(123)
    q = rng.normal(0, 0.2, n)
    radii = rng.uniform(1.2, 1.8, n)
    scales = rng.uniform(0.65, 0.9, n)
    pos = mx.array(rng.uniform(0, 8, (n, 3)), dtype=mx.float32)
    return GBSAForcePotential(q, radii, scales, tile_size=width), pos


def _skew():
    return Cell([[8, 0, 0], [1.3, 7.5, 0], [0.3, 0.4, 8.2]])


def _dense(term, pos, cell, *, ace=False):
    """Apply the original distance formula and scatter both integrals on a tiny triangle."""
    ii, jj = np.triu_indices(len(pos), 1)
    i, j = mx.array(ii, mx.int32), mx.array(jj, mx.int32)
    delta = pos[i] - pos[j]
    if cell is not None:
        delta = cell.minimum_image(delta)
    r2 = mx.maximum(mx.sum(delta * delta, axis=-1), 1e-12)
    r = mx.sqrt(r2)
    a = term.radius - term.radius_offset
    ab = term._born_integral(r, a[i], a[j], term.scale[j])
    ba = term._born_integral(r, a[j], a[i], term.scale[i])
    psi = a * mx.zeros_like(a).at[i].add(ab).at[j].add(ba)
    born = 1.0 / (1.0 / a - mx.tanh(psi - 0.8 * psi**2 + 4.85 * psi**3) / term.radius)
    surface = (
        4
        * np.pi
        * term.surface_area_energy
        * mx.sum((term.radius + term.probe_radius) ** 2 * (term.radius / born) ** 6)
    )
    if ace:
        return surface
    c = term.coulomb_constant * (1 / term.solute_dielectric - 1 / term.solvent_dielectric)
    p = born[i] * born[j]
    f = mx.sqrt(r2 + p * mx.exp(-r2 / (4 * p)))
    q = term.charges
    return surface - c * (0.5 * mx.sum(q**2 / born) + mx.sum(q[i] * q[j] / f))


@pytest.mark.parametrize("width", [1, 3, 5, 32])
def test_distinct_pairs_visited_once_across_partial_tiles(width):
    n = 11
    visits = []
    for i, j, left, right in _tile_ranges(n, width):
        a, b = range(n)[left], range(n)[right]
        assert max(len(a), len(b)) <= width
        mask = _tile_mask(i, j, len(a))
        for row, u in enumerate(a):
            for col, v in enumerate(b):
                if mask is None or bool(mask[row, col]):
                    visits.append((u, v))
    assert sorted(visits) == list(combinations(range(n), 2))


@pytest.mark.parametrize("n", [0, 1])
def test_empty_and_single_particle_forces(n):
    term, pos = _example(n)
    energy, forces = term.energy_forces(pos)
    value, grad = mx.value_and_grad(term.potential_energy)(pos)
    np.testing.assert_array_equal(forces, np.zeros((n, 3)))
    np.testing.assert_array_equal(grad, forces)
    assert float(value) == pytest.approx(float(energy))
    if not n:
        assert float(energy) == 0


@pytest.mark.parametrize("width", [1, 3, 32])
@pytest.mark.parametrize("kind", ["isolated", "cubic", "skew"])
def test_real_energy_api_and_direct_force_match_dense_automatic_derivatives(width, kind):
    term, pos = _example(n=7, width=width)
    cell = {"isolated": None, "cubic": Cell.cubic(8.0), "skew": _skew()}[kind]
    energy, forces = term.energy_forces(pos, cell)
    for method, ace in ((term.potential_energy, False), (term.ace_surface_area_energy, True)):
        expected, dx = mx.value_and_grad(lambda x, ace=ace: _dense(term, x, cell, ace=ace))(pos)
        # A non-unit cotangent checks that external composition still works.
        actual, grad = mx.value_and_grad(lambda x, method=method: -2.5 * method(x, cell))(pos)
        np.testing.assert_allclose(actual, -2.5 * expected, atol=5e-5, rtol=3e-6)
        np.testing.assert_allclose(grad, -2.5 * dx, atol=2e-5, rtol=2e-5)
        assert np.max(np.abs(np.array(dx))) > 1e-3
        if not ace:
            np.testing.assert_allclose(energy, expected, atol=3e-5, rtol=3e-6)
            np.testing.assert_allclose(forces, -dx, atol=1e-5, rtol=2e-5)
            np.testing.assert_allclose(mx.sum(forces, axis=0), 0, atol=1e-5)


def test_skew_cell_and_coordinates_differentiate_together():
    term, pos = _example()
    h = _skew().matrix
    expected = mx.grad(lambda x, m: _dense(term, x, Cell(m)), argnums=(0, 1))(pos, h)
    actual = mx.grad(lambda x, m: term.potential_energy(x, Cell(m)), argnums=(0, 1))(pos, h)
    assert np.max(np.abs(np.array(expected[1]))) > 0.1
    for got, wanted in zip(actual, expected, strict=True):
        np.testing.assert_allclose(got, wanted, atol=1e-5, rtol=2e-5)
    direction = [pos / 7.0, mx.eye(3)]
    _, (tangent,) = mx.jvp(lambda x, m: term.potential_energy(x, Cell(m)), [pos, h], direction)
    projection = sum(mx.sum(a * b) for a, b in zip(expected, direction, strict=True))
    assert abs(float(projection)) > 0.1
    np.testing.assert_allclose(tangent, projection, atol=1e-5, rtol=2e-5)


def test_second_derivative_cannot_silently_use_detached_gradients():
    term, pos = _example()
    with pytest.raises(NotImplementedError, match="first derivatives"):
        mx.grad(lambda x: mx.grad(term.potential_energy)(x)[0, 0])(pos)
    with pytest.raises(NotImplementedError, match="first derivatives"):
        mx.jvp(mx.grad(term.potential_energy), [pos], [pos])


@pytest.mark.parametrize("bad_width", [True, 0, -1, 1.5])
def test_tile_size_requires_positive_integer(bad_width):
    with pytest.raises(ValueError, match="tile_size"):
        _example(width=bad_width)


@pytest.mark.parametrize("method", ["energy_forces", "potential_energy", "ace_surface_area_energy"])
def test_refusal_precedes_first_tile_even_with_neighbor_coverage(monkeypatch, method):
    term, pos = _example()
    cell = _skew()
    n = len(pos)
    forecast = term._all_pairs_forecast_bytes(n, cell=cell, pairs_provided=False)
    assert forecast == _lj_workspace_bytes(n, (term,), cell=cell, neighbor_manager=object())
    assert forecast > term._all_pairs_forecast_bytes(n, cell=None, pairs_provided=False)
    assert term._all_pairs_forecast_bytes(2 * n, cell=cell, pairs_provided=True) < 2 * forecast
    requests = []

    def refuse(size):
        requests.append(size)
        raise MemoryError("GBSA tile workspace")

    def forbidden(*args):
        pytest.fail("a tile ran before its workspace was admitted")

    monkeypatch.setattr(_admission, "ensure_workspace", refuse)
    monkeypatch.setattr(GBSAForcePotential, "_integrals", forbidden)
    kwargs = {} if method == "ace_surface_area_energy" else {"pairs": [[0, 1]]}
    with pytest.raises(MemoryError, match="tile workspace"):
        getattr(term, method)(pos, cell, **kwargs)
    assert requests == [forecast]


@pytest.mark.parametrize("method", ["energy_forces", "potential_energy", "ace_surface_area_energy"])
def test_fixed_tile_peak_does_not_retain_the_global_autodiff_tape(method):
    def peak(n):
        term, pos = _example(n=n, width=48)
        pos = pos * 4
        mx.eval(pos, term.charges, term.radius, term.scale)
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        evaluate = getattr(term, method)
        if method != "energy_forces":
            evaluate = mx.value_and_grad(evaluate)
        energy, gradient = evaluate(pos)
        mx.eval(energy, gradient)
        growth = mx.get_peak_memory() - before
        assert bool(mx.all(mx.isfinite(gradient))) and np.isfinite(float(energy))
        assert growth <= term._all_pairs_forecast_bytes(n, cell=None, pairs_provided=False)
        return growth

    # Four times as many atoms means sixteen times as many physical pairs.
    # At fixed width only linear accumulators should materially change the peak.
    small, large = peak(96), peak(384)
    if small <= 0 and large <= 0:
        pytest.skip("MLX allocator counters unavailable on this backend")
    assert 0 < large < 2 * small


def test_derivatives_when_mlx_cannot_share_cpu_buffers(monkeypatch):
    """A CPU-only MLX build refuses copy=False imports and must still give forces."""
    term, pos = _example()
    cell = _skew()
    _, expected = mx.value_and_grad(lambda x: _dense(term, x, cell))(pos)
    copies = []

    def copying(array, *, copy=None):
        if copy is False:
            raise ValueError("Cannot import a CPU array without a copy.")
        copies.append(array.shape)
        return mx.array(np.array(array))

    monkeypatch.setattr(mx, "from_dlpack", copying)
    _, grad = mx.value_and_grad(lambda x: term.potential_energy(x, cell))(pos)
    assert copies
    np.testing.assert_allclose(grad, expected, atol=1e-4, rtol=3e-5)


@pytest.mark.gpu
def test_metal_tiled_gbsa_matches_dense_cpu(monkeypatch):
    term, pos = _example()
    cell = _skew()
    energy, grad = mx.value_and_grad(lambda x: _dense(term, x, cell))(pos)
    expected = np.array(energy), np.array(grad)
    observations = []
    original = GBSAForcePotential._pair_energy_tile

    def observe(self, delta, *args):
        observations.append((mx.default_device(), delta.shape))
        return original(self, delta, *args)

    monkeypatch.setattr(GBSAForcePotential, "_pair_energy_tile", observe)
    with metal_device(monkeypatch), _stricter_limit(mx.set_cache_limit, 64 << 20):
        term, pos = _example()
        cell = _skew()
        energy, forces = term.energy_forces(pos, cell)
        value, grad = mx.value_and_grad(lambda x: term.potential_energy(x, cell))(pos)
        _, (tangent,) = mx.jvp(lambda x: term.potential_energy(x, cell), [pos], [pos])
        mx.eval(energy, forces, value, grad, tangent)
        assert mx.default_device() == mx.gpu
        assert len(observations) == 18
        assert all(device == mx.gpu and max(shape[:2]) <= 4 for device, shape in observations)
        for actual in (energy, value):
            np.testing.assert_allclose(actual, expected[0], atol=1e-4, rtol=2e-5)
        for actual in (-forces, grad):
            np.testing.assert_allclose(actual, expected[1], atol=1e-4, rtol=3e-5)
        np.testing.assert_allclose(
            tangent, np.sum(expected[1] * np.array(pos)), atol=4e-4, rtol=3e-5
        )
