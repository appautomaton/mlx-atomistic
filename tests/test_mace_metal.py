"""MACE on Metal: accuracy of FP32, the kernel route, and matrix products of strided batches.

Run with ``--run-gpu``. The limits are in ``tests/helpers/mace_gate_limits.py`` and were frozen
before the first run. The reference is the same model in FP64 on the CPU, which
``tests/test_mace.py`` compares with a separate implementation.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._metal_precision import matmul_fp32
from mlx_atomistic._sparse_contraction import contraction_route
from mlx_atomistic.core import _stricter_limit
from mlx_atomistic.mace import MACEModel
from tests.helpers import mace_gate_limits as limits
from tests.helpers.mace_cases import (
    TENSORS,
    VECTORS,
    count_kernels,
    crystal,
    evaluate,
    exact_and_single,
    metal_configs,
    molecule,
    on_cpu,
    small_config,
    supercell,
)
from tests.helpers.metal import metal_device

pytestmark = pytest.mark.gpu
CONFIGS = metal_configs()
CASES = {"crystal": crystal, "molecule": molecule, "supercell": supercell}
ROUTES = ["kernel", "plain"]


@pytest.fixture(autouse=True)
def metal(monkeypatch):
    """Make Metal the default device and limit the memory that MLX keeps for reuse."""
    with metal_device(monkeypatch), _stricter_limit(mx.set_cache_limit, 1_000_000_000):
        yield


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", CONFIGS)
def test_gate_4_energy_and_forces(name, case, route):
    structure = CASES[case]()
    exact, single = exact_and_single(CONFIGS[name], structure)
    energies, forces, _ = on_cpu(evaluate, exact, *structure)
    with contraction_route(route):
        found, turned, _ = evaluate(single, *structure)
    error = abs(found.sum() - energies.sum()) / len(energies)
    limits.check(f"{route}, energy per atom", error, limits.G4_ENERGY_PER_ATOM)
    limits.check(f"{route}, force", np.abs(turned - forces).max(), limits.G4_FORCE)


@pytest.mark.parametrize("changes", [{}, VECTORS, TENSORS], ids=["scalars", "vectors", "tensors"])
def test_gate_4_executed_route(monkeypatch, changes):
    """Count the kernels that MLX receives, and compare two runs of the kernel route."""
    calls = count_kernels(monkeypatch)
    structure = supercell()

    def run():
        # A new model builds new kernels, which the count needs.
        return evaluate(MACEModel(small_config(**changes), seed=1), *structure)

    with contraction_route("plain"):
        plain = run()
    assert calls == []
    first = run()
    contraction = {f"pair_contraction_{n}" for n in ("radial", "features", "harmonics", "density")}
    assert contraction | {f"channel_product_{slot}" for slot in range(3)} == set(calls)
    # The kernels add in a fixed order, so a repeated run gives the same bits.
    for found, expected, other in zip(run(), first, plain, strict=True):
        np.testing.assert_array_equal(found, expected)
        assert np.abs(other - expected).max() <= limits.G4_FORCE * np.abs(expected).max()


def test_fp32_products_of_strided_batches():
    """MLX steps wrongly through batches whose last two axes are both strided."""
    rng = np.random.default_rng(0)
    left, right, weight = (rng.normal(size=s) for s in ((2, 9, 8, 6), (2, 7, 8, 6), (2, 7, 9, 6)))

    def results(dtype):
        a, b, w = (mx.array(value, dtype=dtype) for value in (left, right, weight))

        def product(x, y):
            joined = matmul_fp32(x.transpose(0, 3, 1, 2), y.transpose(0, 3, 2, 1))
            rows = matmul_fp32(x[:, :7, 0].swapaxes(1, 2)[:, :1], y[:, :, 0])
            return joined.transpose(0, 3, 2, 1), rows

        def value(x, y):
            joined, rows = product(x, y)
            return mx.sum(joined * w) + mx.sum(mx.sin(rows))

        def second(x, y):
            return sum(mx.sum(g * g) for g in mx.grad(value, argnums=(0, 1))(x, y))

        arrays = (*product(a, b), *mx.grad(value, argnums=(0, 1))(a, b))
        arrays += tuple(mx.grad(second, argnums=(0, 1))(a, b))
        return [np.array(array, dtype=np.float64) for array in arrays]

    for found, expected in zip(results(mx.float32), on_cpu(results, mx.float64), strict=True):
        assert np.abs(found - expected).max() <= 2e-6 * np.abs(expected).max()
