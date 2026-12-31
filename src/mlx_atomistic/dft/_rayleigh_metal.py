"""Compensated real inner products for compact complex64 bands on Metal."""

from __future__ import annotations

from functools import cache

import mlx.core as mx
import numpy as np

_THREADS = 256
_FIELDS = 8

# Each float4 holds the high words of (Re <x|Hx>, <x|x>) then their low words.
# A precise product residual and an error-free TwoSum both require strict math.
_HEADER = r"""
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

inline float4 ray_sum(float2 a, float2 b) {
    float2 s = a + b;
    float2 v = s - a;
    return float4(s, (a - (s - v)) + (b - v));
}

inline float4 ray_add(float4 a, float4 b, thread float2& lost) {
    float4 hi = ray_sum(a.xy, b.xy);
    float4 lo = ray_sum(a.zw, b.zw);
    float4 middle = ray_sum(hi.zw, lo.xy);
    // Track both terms that no longer fit in the two-word expansion.
    lost += abs(lo.zw) + abs(middle.zw);
    return ray_sum(hi.xy, middle.xy);
}
"""

_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint band = thread_position_in_grid.y;
    const uint width = x_shape[1];
    float4 acc = 0;
    float2 lost = 0;
    float mass = 0, peak = 0;
    // Read unpadded views of each stack directly, including different row strides.
    for (uint j = lane; j < width; j += GROUP) {
        auto u = x[band * x_strides[0] + j * x_strides[1]];
        auto v = hx[band * hx_strides[0] + j * hx_strides[1]];
        // Re(conj(u) * v) = u.real * v.real + u.imag * v.imag.
        for (uint part = 0; part < 2; ++part) {
            float a = part == 0 ? u.real : u.imag;
            float b = part == 0 ? v.real : v.imag;
            float2 p = a * float2(b, a);
            float2 e = metal::precise::fma(float2(a), float2(b, a), -p);
            acc = ray_add(acc, float4(p, e), lost);
            mass += abs(p.x);
            peak = max(peak, max(abs(a), abs(b)));
        }
    }
    threadgroup float4 sums[GROUP], checks[GROUP];
    sums[lane] = acc;
    checks[lane] = float4(lost, mass, peak);
    for (uint step = GROUP / 2; step > 0; step >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < step) {
            float4 u = checks[lane], v = checks[lane + step];
            float2 err = u.xy + v.xy;
            sums[lane] = ray_add(sums[lane], sums[lane + step], err);
            checks[lane] = float4(err, u.z + v.z, max(u.w, v.w));
        }
    }
    if (lane == 0) {
        for (uint i = 0; i < 4; ++i) {
            out[8 * band + i] = sums[0][i];
            out[8 * band + 4 + i] = checks[0][i];
        }
    }
"""


@cache
def _rayleigh_kernel():
    return mx.fast.metal_kernel(
        name="compact_rayleigh",
        input_names=["x", "hx"],
        output_names=["out"],
        header=_HEADER,
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


def _stage_rayleigh_summary(x: mx.array, hx: mx.array) -> mx.array | None:
    """Build one lazy, bounded summary per lane for the shared evaluation."""

    if mx.default_device().type != mx.DeviceType.gpu or not x.size:
        return None
    if x.shape != hx.shape or x.dtype != mx.complex64 or hx.dtype != mx.complex64:
        raise ValueError("compact Rayleigh inputs must be matching complex64 stacks")
    bands, waves = x.shape
    if waves >= 2**31 or bands * _FIELDS >= 2**32:
        return None
    (summary,) = _rayleigh_kernel()(
        inputs=[x, hx],
        template=[("GROUP", _THREADS)],
        output_shapes=[(bands, _FIELDS)],
        output_dtypes=[mx.float32],
        grid=(_THREADS, bands, 1),
        threadgroup=(_THREADS, 1, 1),
    )
    return summary


def _checked_rayleigh_sums(
    summary: np.ndarray, waves: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recombine in FP64 and identify rows requiring the complex128 reference."""

    num, norm = (summary[:, :2] + summary[:, 2:4]).T
    lost_num, lost_norm, mass, peak = summary[:, 4:].T
    scale = np.maximum(np.abs(num), norm)
    # Conservatively allow for flushed subnormal operands and products.
    # Reject ill-conditioned sums even if the device expansion lost no bits:
    # severe cancellation can make a different reduction order observable.
    flush = (4 * waves * float(np.finfo(np.float32).tiny)) * np.maximum(1.0, peak)
    safe = (
        np.isfinite(summary).all(axis=1)
        & (norm > 0)
        & (mass <= 32 * scale)
        & (lost_num + flush <= 1e-13 * scale)
        & (lost_norm + flush <= 1e-13 * norm)
    )
    return num, norm, safe
