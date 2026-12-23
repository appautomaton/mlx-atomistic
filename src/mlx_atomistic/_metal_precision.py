"""Select an FP32 matrix product from the active Metal runtime's numerical behavior."""

from functools import cache

import mlx.core as mx


def _block_matmul(a: mx.array, b: mx.array) -> mx.array:
    # MLX 0.31 uses the FP32 Metal kernel for masked blocks. A broadcast
    # all-true mask preserves every product, including in the backward pass.
    return mx.block_masked_mm(a, b, block_size=32, mask_out=mx.ones((1, 1), mx.bool_))


@cache
def _metal_requires_block_matmul() -> bool:
    """Probe the active MLX precision once, even if MLX cached its flags before import."""

    # Every partial sum is exactly representable in FP32. TF32 rounds each
    # input to 1.0, losing the final 1/32 in this dot product.
    x = mx.full((64, 128), 1.0 + 2.0**-12)
    weight = mx.ones((128, 128))
    expected = 128.03125
    if mx.matmul(x, weight.T)[0, 0].item() == expected:
        return False
    if _block_matmul(x, weight.T)[0, 0].item() != expected:
        raise RuntimeError(
            "MLX did not preserve FP32 matrix products. Restart with MLX_ENABLE_TF32=0."
        )
    return True


def _uses_block_matmul() -> bool:
    return mx.default_device() == mx.gpu and _metal_requires_block_matmul()


def matmul_fp32(a: mx.array, b: mx.array) -> mx.array:
    """Multiply matrices or batches of matrices without TF32 operand rounding."""

    return _block_matmul(a, b) if _uses_block_matmul() else mx.matmul(a, b)


def linear_fp32(x: mx.array, weight: mx.array) -> mx.array:
    """Apply an output-by-input weight matrix without TF32 operand rounding."""

    if _uses_block_matmul():
        result = _block_matmul(x.reshape(-1, x.shape[-1]), weight.T)
        return result.reshape(*x.shape[:-1], weight.shape[0])
    return mx.matmul(x, weight.T)
