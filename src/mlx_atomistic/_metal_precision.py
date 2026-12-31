"""Select an FP32 matrix product from the active Metal runtime's numerical behavior."""

from functools import cache

import mlx.core as mx


@mx.custom_function
def _contiguous(x: mx.array) -> mx.array:
    return mx.contiguous(x)


@_contiguous.vjp
def _contiguous_vjp(primal: mx.array, cotangent: mx.array, _: mx.array) -> mx.array:
    # The gradient of `mx.contiguous` itself passes a strided cotangent on unchanged.
    del primal
    return _contiguous(cotangent)


@_contiguous.jvp
def _contiguous_jvp(primal: mx.array, tangent: mx.array) -> mx.array:
    del primal
    return _contiguous(tangent)


def _block_matmul(a: mx.array, b: mx.array) -> mx.array:
    # MLX 0.31 uses the FP32 Metal kernel for masked blocks. A broadcast
    # all-true mask preserves every product, including in the backward pass.
    mask = mx.ones((1, 1), mx.bool_)
    if max(a.ndim, b.ndim) == 2:
        return mx.block_masked_mm(a, b, block_size=32, mask_out=mask)
    # For batches, MLX 0.33 copies an operand whose last two axes are both strided, and then
    # steps through the copy with the strides of the original. The result is silently wrong.
    # Contiguous operands avoid the copy. The outer call does the same for the cotangent.
    a, b = _contiguous(a), _contiguous(b)
    return _contiguous(mx.block_masked_mm(a, b, block_size=32, mask_out=mask))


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
