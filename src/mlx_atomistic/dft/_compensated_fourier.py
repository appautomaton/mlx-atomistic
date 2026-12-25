"""Opt-in Metal direct Fourier sums for accuracy-sensitive local Hpsi actions."""

from __future__ import annotations

from functools import cache
from math import prod

import mlx.core as mx
import numpy as np


@cache
def _kernel():
    # One thread per Fourier coefficient. The table is rounded once from complex128.
    return mx.fast.metal_kernel(
        name="compensated_fourier",
        input_names=["x", "w", "s"],
        output_names=["out"],
        source="""
        uint i = thread_position_in_grid.x;
        uint n = s[0], stride = s[1];
        uint k = (i / stride) % n;
        uint first = i - k * stride;
        uint phase = 0;
        float2 acc = 0, c = 0;
        for (uint j = 0; j < n; j++) {
            uint r = 2 * phase, t = 2 * (first + j * stride);
            phase += k;
            if (phase >= n) phase -= n;
            float2 a = float2(x[t], x[t+1]);
            float2 b = float2(w[r], w[r+1]);
            float2 term = a.x * b + a.y * float2(-b.y, b.x);
            float2 y = term - c;
            float2 v = acc + y;
            c = (v - acc) - y;
            acc = v;
        }
        out[i*2] = acc.x;
        out[i*2+1] = acc.y;
        """,
    )


def _transform(z: mx.array, axis: int, roots: mx.array) -> mx.array:
    n = z.shape[axis]
    stride = prod(z.shape[z.ndim + axis + 1 :])
    (out,) = _kernel()(
        inputs=[z.view(mx.float32), roots.view(mx.float32), mx.array([n, stride])],
        output_shapes=[(*z.shape[:-1], 2 * z.shape[-1])],
        output_dtypes=[mx.float32],
        grid=(z.size, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return out.view(mx.complex64)


def compensated_local_pair(z: mx.array, field: mx.array) -> tuple[mx.array, mx.array]:
    """Apply a local potential with an unnormalized separable Fourier pair.

    Args:
        z: Scattered complex64 coefficients with three trailing grid axes.
        field: Real potential broadcast over lanes and orbitals.

    Returns:
        Unnormalized reciprocal action and normalized real-space orbitals.
    """
    if mx.default_device().type != mx.DeviceType.gpu:
        raise RuntimeError("compensated Hpsi requires Metal")
    if z.dtype != mx.complex64 or field.dtype != mx.float32 or z.size >= 2**31:
        raise ValueError("compensated Hpsi needs complex64, float32 and 32-bit buffer indices")
    # Reuse each distinct one-dimensional root table across the three axes.
    # No orbitals or potentials are staged through host memory.
    roots = {
        n: mx.array(np.exp(2j * np.pi * np.arange(n) / n).astype(np.complex64))
        for n in set(z.shape[-3:])
    }
    for axis in (-1, -2, -3):
        z = _transform(z, axis, roots[z.shape[axis]])
    orbitals = z / prod(z.shape[-3:])
    z = z * field
    for axis in (-3, -2, -1):
        z = _transform(z, axis, mx.conjugate(roots[z.shape[axis]]))
    return z, orbitals
