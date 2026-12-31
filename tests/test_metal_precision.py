"""Check FP32 products of batches on Metal, also for operands that are views of other arrays."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _bioemu2_model as bioemu2
from mlx_atomistic import _metal_precision as metal_precision
from mlx_atomistic._metal_precision import matmul_fp32
from tests.helpers.metal import metal_device

# Shape and axis order of both factors. The last two cases have two strided matrix axes.
_LAYOUTS = {
    "contiguous": ((6, 40, 50), None, (6, 50, 30), None),
    "transposed matrix": ((6, 40, 50), None, (6, 30, 50), (0, 2, 1)),
    "batch axis second": ((40, 6, 50), (1, 0, 2), (50, 6, 30), (1, 0, 2)),
    "batch axis last": ((40, 50, 6), (2, 0, 1), (30, 50, 6), (2, 1, 0)),
    "pair update": ((1, 40, 50, 6), (0, 3, 1, 2), (1, 30, 50, 6), (0, 3, 2, 1)),
}


def _arrange(array, axes):
    return array if axes is None else array.transpose(axes)


@pytest.fixture
def block_route(monkeypatch):
    """Use Metal with the block product, which the default TF32 setting of MLX selects."""

    with metal_device(monkeypatch):
        if not metal_precision._uses_block_matmul():
            pytest.skip("MLX_ENABLE_TF32=0 selects the plain product")
        yield


@pytest.mark.gpu
@pytest.mark.parametrize("name", _LAYOUTS)
def test_batched_product_does_not_depend_on_the_memory_layout(name: str, block_route) -> None:
    """Verify values and both gradients, also for a strided cotangent.

    MLX 0.33 once returned wrong values without an error for the last two layouts.
    """

    first_shape, first_axes, second_shape, second_axes = _LAYOUTS[name]
    rng = np.random.default_rng(1)
    first = rng.standard_normal(first_shape).astype(np.float32)
    second = rng.standard_normal(second_shape).astype(np.float32)

    def product(x, y):
        return matmul_fp32(_arrange(x, first_axes), _arrange(y, second_axes))

    x, y = (
        _arrange(array.astype(np.float64), axes)
        for array, axes in ((first, first_axes), (second, second_axes))
    )
    expected = x @ y
    result = np.array(product(mx.array(first), mx.array(second)))
    assert np.abs(result - expected).max() < 2e-6 * np.abs(expected).max()

    # The weight reaches the product through a transposition, as in a network.
    order = (*range(expected.ndim - 3), expected.ndim - 1, expected.ndim - 3, expected.ndim - 2)
    weight = rng.standard_normal(expected.transpose(order).shape).astype(np.float32)
    gradients = mx.grad(
        lambda a, b: mx.sum(product(a, b).transpose(order) * mx.array(weight)), argnums=(0, 1)
    )(mx.array(first), mx.array(second))
    cotangent = weight.astype(np.float64).transpose(np.argsort(order))
    back = (cotangent @ np.swapaxes(y, -1, -2), np.swapaxes(x, -1, -2) @ cotangent)
    for gradient, exact, axes in zip(gradients, back, (first_axes, second_axes), strict=True):
        exact = exact if axes is None else exact.transpose(np.argsort(axes))
        assert np.abs(np.array(gradient) - exact).max() < 2e-6 * np.abs(exact).max()


@pytest.mark.gpu
@pytest.mark.parametrize("outgoing", [True, False])
def test_pair_update_of_bioemu2_matches_plain_sums(outgoing: bool, block_route) -> None:
    """Verify the update whose products have the affected layout.

    The weights reduce it to one sum over the third token, followed by a normalization.
    """

    tokens, channels = 12, 8
    rng = np.random.default_rng(2)
    x = rng.standard_normal((1, tokens, tokens, channels)).astype(np.float32)
    eye, zero = np.eye(channels), np.zeros((channels, channels))
    weights = {
        "norm_in.weight": np.ones(channels),
        "norm_in.bias": np.zeros(channels),
        "p_in.weight": np.concatenate([eye, 0.5 * eye[::-1]]),
        "g_in.weight": np.concatenate([zero, zero]),
        "norm_out.weight": np.ones(channels),
        "norm_out.bias": np.zeros(channels),
        "p_out.weight": eye,
        "g_out.weight": zero,
    }
    result = bioemu2._triangle_multiplication(
        mx.array(x),
        mx.ones((1, tokens, tokens), dtype=mx.bool_),
        {f"t.{name}": mx.array(value.astype(np.float32)) for name, value in weights.items()},
        "t",
        outgoing=outgoing,
    )

    def normalized(values):
        centered = values - values.mean(axis=-1, keepdims=True)
        return centered / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)

    # Every gate is sigmoid(0) = 0.5.
    a = 0.5 * normalized(x.astype(np.float64))
    b = 0.5 * a[..., ::-1]
    pattern = "bikd,bjkd->bijd" if outgoing else "bkid,bkjd->bijd"
    expected = 0.5 * normalized(np.einsum(pattern, a, b))
    assert np.abs(np.array(result) - expected).max() < 2e-5 * np.abs(expected).max()
