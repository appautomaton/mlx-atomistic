"""Explicit real and complex Metal 4 products. Importing this module never creates a GPU stream."""

import os
import platform
import sys
from dataclasses import dataclass
from functools import cache
from math import prod

import numpy as np

from .complex import Product, combine, contractions
from .packing import Panel
from .policy import MAX_WORKSPACE, MODULI, SLAB_K, Hardware, choose_prefix
from .tiles import GROUP, Geometry
from .workspace import plan_workspace

_TILE_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_TILE = """
    const uint3 tile = threadgroup_position_in_grid;
    const int rows = dims[0], cols = dims[1], depth = dims[2];
    const int row = int(tile.y) * 64, col = int(tile.x) * 32;
    using Ext = dextents<int, 2>;
    using Input = tensor<device int8_t, Ext, tensor_inline>;
    // MPP requires mutable element types. These input views are only read.
    Input a(const_cast<device int8_t*>(lhs) + tile.z * rows * depth, Ext(depth, rows));
    Input b(const_cast<device int8_t*>(rhs) + tile.z * depth * cols, Ext(cols, depth));
    tensor<device int32_t, Ext, tensor_inline> c(
        raw + tile.z * rows * cols, Ext(cols, rows));
    constexpr auto desc = matmul2d_descriptor(
        64, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto first = a.slice<64, 64>(0, row);
    auto second = b.slice<32, 64>(col, 0);
    auto sum = op.get_destination_cooperative_tensor<decltype(first), decltype(second), int>();
    op.run(first, second, sum);
    for (int k = 64; k < depth; k += 64) {
        auto part = op.get_destination_cooperative_tensor<decltype(first), decltype(second), int>();
        auto next_a = a.slice<64, 64>(k, row);
        auto next_b = b.slice<32, 64>(col, k);
        op.run(next_a, next_b, part);
        #pragma unroll
        for (ushort j = 0; j < sum.get_capacity(); ++j) {
            if (sum.is_valid_element(j)) sum[j] += part[j];
        }
    }
    sum.store(c.slice<32, 64>(col, row));
"""

# Each plane has a fixed modulus and the inverse of the preceding product.
_MODULI = "constant uint oz_mod[] = {" + ", ".join(map(str, MODULI)) + "};\n"
_INVERSES = tuple(pow(prod(MODULI[:i]), -1, m) for i, m in enumerate(MODULI))
_INVERSE_TABLE = "constant uint oz_inv[] = {" + ", ".join(map(str, _INVERSES)) + "};\n"

_REDUCE = """
    const uint3 pos = thread_position_in_grid;
    const uint i = (pos.z * dims[0] + pos.y) * dims[1] + pos.x;
    const int m = int(oz_mod[pos.z]);
    const int rem = raw[i] % m;
    merged[i] = uchar((rem + m + int(previous[i])) % m);
"""

# Six little-endian limbs cover the 170-bit product of all 22 moduli.
# The half-word products below never exceed 25 bits.
_WIDE = """
struct OzWide {
    uint w[6];
};

inline uint oz_modulo(thread const OzWide& x, uint modulus) {
    uint r = 0;
    for (int i = 5; i >= 0; --i) {
        r = ((r << 16) | (x.w[i] >> 16)) % modulus;
        r = ((r << 16) | (x.w[i] & 65535u)) % modulus;
    }
    return r;
}

// Return x + q * digit. Both the multiplier and the carry fit nine bits.
inline OzWide oz_add_product(OzWide x, thread const OzWide& q, uint digit) {
    uint carry = 0;
    for (int i = 0; i < 6; ++i) {
        uint lo = (x.w[i] & 65535u) + (q.w[i] & 65535u) * digit + carry;
        uint hi = (x.w[i] >> 16) + (q.w[i] >> 16) * digit + (lo >> 16);
        x.w[i] = (lo & 65535u) | (hi << 16);
        carry = hi >> 16;
    }
    return x;
}

inline OzWide oz_complement(thread const OzWide& q, thread const OzWide& x) {
    OzWide diff;
    uint borrow = 0;
    for (int i = 0; i < 6; ++i) {
        uint v = q.w[i] - x.w[i];
        diff.w[i] = v - borrow;
        borrow = uint(q.w[i] < x.w[i] || v < borrow);
    }
    return diff;
}

inline int oz_compare(thread const OzWide& x, thread const OzWide& y) {
    for (int i = 5; i >= 0; --i) {
        if (x.w[i] != y.w[i]) return x.w[i] > y.w[i] ? 1 : -1;
    }
    return 0;
}

// Extract bits [start, start + 32), extending the integer by zeros on both sides.
inline uint oz_window(thread const OzWide& x, int start) {
    if (start <= -32 || start >= 192) return 0;
    if (start < 0) return x.w[0] << uint(-start);
    int i = start / 32;
    uint offset = uint(start % 32);
    uint v = x.w[i] >> offset;
    if (offset != 0 && i < 5) v |= x.w[i + 1] << (32u - offset);
    return v;
}

inline bool oz_sticky(thread const OzWide& x, int count) {
    for (int i = 0; i < 6 && count > 0; ++i, count -= 32) {
        uint mask = count >= 32 ? 0xffffffffu : (1u << uint(count)) - 1u;
        if (x.w[i] & mask) return true;
    }
    return false;
}

inline uint2 oz_round(thread const OzWide& x, int exponent, bool negative) {
    int top = 5;
    while (top >= 0 && x.w[top] == 0) --top;
    if (top < 0) return uint2(0);
    const uint sign = negative ? 0x80000000u : 0u;
    const int bits = (top + 1) * 32 - int(clz(x.w[top]));
    const int unit = max(-1074, exponent + bits - 53);
    if (unit > 971) return uint2(0, sign | 0x7ff00000u);
    const int shift = unit - exponent;
    uint lo = oz_window(x, shift);
    uint hi = oz_window(x, shift + 32);
    if (shift > 0 && (oz_window(x, shift - 1) & 1u) &&
            ((lo & 1u) || oz_sticky(x, shift - 1))) {
        ++lo;
        hi += uint(lo == 0);
    }
    // The implicit leading bit contributes one exponent unit, including at min normal.
    hi += uint(unit + 1074) << 20;
    return uint2(lo, sign | hi);
}
"""

_DECODE = """
struct OzSigned {
    OzWide mag;
    int sign;
};

inline OzSigned oz_decode(const device uchar* planes, uint index, uint area, int count) {
    OzWide x = {}, q = {}, zero = {};
    q.w[0] = 1;
    for (int i = 0; i < count; ++i) {
        const uint m = oz_mod[i];
        const uint r = uint(planes[i * area + index]);
        const uint d = ((r + m - oz_modulo(x, m)) * oz_inv[i]) % m;
        x = oz_add_product(x, q, d);
        q = oz_add_product(zero, q, m);
    }
    const OzWide other = oz_complement(q, x);
    const int cmp = oz_compare(x, other);
    // A zero sign signals the excluded midpoint. Exact zero has positive sign.
    return OzSigned{cmp > 0 ? other : x, -cmp};
}
"""

_GARNER = """
    const uint2 pos = thread_position_in_grid.xy;
    const uint area = uint(dims[0] * dims[1]);
    const uint index = pos.y * dims[1] + pos.x;
    const OzSigned value = oz_decode(residues, index, area, dims[3]);
    const int power = row_exp[pos.y] + col_exp[pos.x];
    const uint2 result = value.sign == 0 ? uint2(0, 0x7ff80000u)
        : oz_round(value.mag, power, value.sign < 0);
    words[2 * index] = result.x;
    words[2 * index + 1] = result.y;
"""

_ALIGN = """
inline int oz_top(thread const OzWide& x) {
    for (int i = 5; i >= 0; --i) {
        if (x.w[i]) return 32 * i + 31 - int(clz(x.w[i]));
    }
    return -1;
}

inline OzWide oz_align(thread const OzWide& x, int shift) {
    OzWide out;
    for (int i = 0; i < 6; ++i) out.w[i] = oz_window(x, 32 * i + shift);
    if (shift > 0 && oz_sticky(x, shift)) out.w[0] |= 1u;
    return out;
}

inline uint2 oz_combine(OzSigned a, int ea, OzSigned b, int eb) {
    if (a.sign == 0 || b.sign == 0) return uint2(0, 0x7ff80000u);
    const int ta = oz_top(a.mag), tb = oz_top(b.mag);
    if (ta < 0) return oz_round(b.mag, eb, b.sign < 0);
    if (tb < 0) return oz_round(a.mag, ea, a.sign < 0);
    // Place the leading bit at 190, leaving a carry bit at 191.
    // Each magnitude has at most 169 bits. Only a much smaller operand
    // can lose low bits, so cancellation cannot expose its sticky bit.
    const int unit = max(ea + ta, eb + tb) - 190;
    const OzWide x = oz_align(a.mag, unit - ea);
    const OzWide y = oz_align(b.mag, unit - eb);
    if (a.sign == b.sign) return oz_round(oz_add_product(x, y, 1), unit, a.sign < 0);
    if (oz_compare(x, y) >= 0) return oz_round(oz_complement(x, y), unit, a.sign < 0);
    return oz_round(oz_complement(y, x), unit, b.sign < 0);
}
"""

_PAIR = """
    const uint2 pos = thread_position_in_grid.xy;
    const uint area = uint(dims[0] * dims[1]);
    const uint index = pos.y * dims[1] + pos.x;
    const OzSigned a = oz_decode(first, index, area, dims[2]);
    OzSigned b = oz_decode(second, index, area, dims[3]);
    b.sign *= dims[4];
    const uint2 result = oz_combine(a, rows_a[pos.y] + cols_a[pos.x],
                                    b, rows_b[pos.y] + cols_b[pos.x]);
    words[2 * index] = result.x;
    words[2 * index + 1] = result.y;
"""


@dataclass(frozen=True)
class Kernel:
    """Source and argument names shared by dispatch and compile-only audits."""

    name: str
    inputs: tuple[str, ...]
    output: str
    header: str
    body: str


TILE = Kernel("ozaki_tile", ("lhs", "rhs", "dims"), "raw", _TILE_HEADER, _TILE)
REDUCE = Kernel("ozaki_reduce", ("raw", "previous", "dims"), "merged", _MODULI, _REDUCE)
GARNER = Kernel(
    "ozaki_garner",
    ("residues", "row_exp", "col_exp", "dims"),
    "words",
    _MODULI + _INVERSE_TABLE + _WIDE + _DECODE,
    _GARNER,
)
PAIR = Kernel(
    "ozaki_pair",
    ("first", "second", "rows_a", "cols_a", "rows_b", "cols_b", "dims"),
    "words",
    GARNER.header + _ALIGN,
    _PAIR,
)


@cache
def kernel(spec: Kernel):
    """Build an MLX kernel factory without evaluating or dispatching any work."""
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name=spec.name,
        input_names=list(spec.inputs),
        output_names=[spec.output],
        header=spec.header,
        source=spec.body,
    )


def hardware() -> Hardware:
    """Inspect only explicit GPU requests and fail closed for unrecognized devices."""
    if sys.platform != "darwin":
        return Hardware()
    import mlx.core as mx

    if mx.default_device().type != mx.DeviceType.gpu or not mx.metal.is_available():
        return Hardware()
    info = mx.device_info(mx.gpu)
    # MLX has no public supportsFamily query. Require both identifiers and no override.
    name = info.get("device_name", "")
    arch = info.get("architecture", "")
    recognized = (
        name in {"Apple M5", "Apple M5 Pro", "Apple M5 Max"}
        and arch.startswith("applegpu_g17")
        and not os.environ.get("MLX_METAL_GPU_ARCH")
    )
    return Hardware(
        gpu_stream=True,
        metal=True,
        macos_major=int(platform.mac_ver()[0].split(".")[0]),
        apple_family=10 if recognized else None,
        recommended_bytes=info.get("max_recommended_working_set_size"),
    )


def _multiply_slab(geometry: Geometry, lhs, rhs, previous):
    """Form one padded INT32 product and merge its reduced bytes on the GPU."""
    import mlx.core as mx

    rows, cols = geometry.padded
    depth = lhs.shape[-1]
    dimensions = geometry.dimensions(depth)
    shape = (geometry.planes, rows, cols)
    if (
        lhs.shape != (geometry.planes, rows, depth)
        or rhs.shape != (geometry.planes, depth, cols)
        or previous.shape != shape
        or lhs.dtype != mx.int8
        or rhs.dtype != mx.int8
        or previous.dtype != mx.uint8
    ):
        raise ValueError("Invalid packed Metal slab buffers")
    dims = mx.array(dimensions)
    (raw,) = kernel(TILE)(
        inputs=[lhs, rhs, dims],
        output_shapes=[shape],
        output_dtypes=[mx.int32],
        grid=geometry.grid,
        threadgroup=GROUP,
        stream=mx.gpu,
    )
    (merged,) = kernel(REDUCE)(
        inputs=[raw, previous, dims],
        output_shapes=[shape],
        output_dtypes=[mx.uint8],
        grid=(cols, rows, geometry.planes),
        threadgroup=(32, 4, 1),
        stream=mx.gpu,
    )
    return raw, merged


def _reconstruct(geometry: Geometry, residues, rows: tuple[int, ...], cols: tuple[int, ...]):
    import mlx.core as mx

    height, width = geometry.padded
    if residues.shape != (geometry.planes, height, width) or residues.dtype != mx.uint8:
        raise ValueError("Invalid CRT residue planes")
    if len(rows) != geometry.m or len(cols) != geometry.n:
        raise ValueError("Invalid CRT exponent vectors")
    row_exp = np.zeros(height, dtype=np.int32)
    col_exp = np.zeros(width, dtype=np.int32)
    row_exp[: geometry.m] = rows
    col_exp[: geometry.n] = cols
    dims = mx.array([height, width, 0, geometry.planes], dtype=mx.int32)
    (words,) = kernel(GARNER)(
        inputs=[residues, mx.array(row_exp), mx.array(col_exp), dims],
        output_shapes=[(height, width, 2)],
        output_dtypes=[mx.uint32],
        grid=(width, height, 1),
        threadgroup=(32, 4, 1),
        stream=mx.gpu,
    )
    return words


def _check_words(result: np.ndarray, planes: np.ndarray, rows: tuple, cols: tuple) -> None:
    from .reference import garner, round_binary64

    exact = garner(planes)
    for i, j in np.ndindex(result.shape):
        expected = round_binary64(int(exact[i, j]), rows[i] + cols[j])
        if result[i, j].tobytes() != np.float64(expected).tobytes():
            raise ArithmeticError(f"Metal Garner disagrees with CPU at ({i}, {j})")


def _pair_words(g: Geometry, planes: list, units: list, sign: int):
    """Decode both signed products, align, combine and round one component."""
    import mlx.core as mx

    height, width = g.padded
    shifts = []
    for rows, cols in units:
        for length, values in ((height, rows), (width, cols)):
            padded = np.zeros(length, dtype=np.int32)
            padded[: len(values)] = values
            shifts.append(mx.array(padded))
    dims = mx.array([height, width, *(p.shape[0] for p in planes), sign], dtype=mx.int32)
    (words,) = kernel(PAIR)(
        inputs=[*planes, *shifts, dims],
        output_shapes=[(height, width, 2)],
        output_dtypes=[mx.uint32],
        grid=(width, height, 1),
        threadgroup=(32, 4, 1),
        stream=mx.gpu,
    )
    return words


def _planes(g: Geometry, a: Panel, b: Panel, rows: slice, cols: slice):
    """Keep at most one input slab and the two merge buffers live."""
    import mlx.core as mx

    height, width = g.padded
    merged = mx.array(np.zeros((g.planes, height, width), dtype=np.uint8))
    for block, depth in g.slabs():
        lhs = np.zeros((g.planes, height, depth), dtype=np.int8)
        rhs = np.zeros((g.planes, depth, width), dtype=np.int8)
        a.encode(rows, block, lhs)
        b.encode(cols, block, rhs.transpose(0, 2, 1))
        raw, merged = _multiply_slab(g, mx.array(lhs), mx.array(rhs), merged)
        del raw, lhs, rhs
        mx.eval(merged)
    return merged


def _component(
    out: np.ndarray,
    rows: slice,
    cols: slice,
    pairs: tuple,
    prefixes: tuple[int, ...],
    sign: int,
    check_garner: bool,
) -> None:
    """Complete one independent real component before reusing the workspace."""
    import mlx.core as mx

    from .reference import garner

    m, n = out.shape
    planes, units = [], []
    for (a, b), prefix in zip(pairs, prefixes, strict=True):
        g = Geometry(m, n, a.values.shape[1], prefix)
        planes.append(_planes(g, a, b, rows, cols))
        units.append((a.exponents[rows], b.exponents[cols]))
    if len(pairs) == 1:
        words = _reconstruct(g, planes[0], *units[0])
    else:
        words = _pair_words(g, planes, units, sign)
    mx.eval(words)
    # View the padded words directly. Only the cropped destination is copied.
    out[:] = np.asarray(words).view("<f8")[:m, :n, 0]
    if np.isnan(out).any():
        raise ArithmeticError("Ambiguous GPU CRT midpoint")
    if check_garner:
        if len(pairs) == 1:
            _check_words(out, np.asarray(planes[0])[:, :m, :n], *units[0])
        else:
            products = [
                Product(garner(np.asarray(p)[:, :m, :n]), *u)
                for p, u in zip(planes, units, strict=True)
            ]
            if combine(*products, sign=sign).tobytes() != out.tobytes():
                raise ArithmeticError("Complex Metal Garner disagrees with CPU")


def metal_product(
    a: np.ndarray, b: np.ndarray, *, allow_14: bool, workspace: int, check_garner: bool
):
    """Stream DGEMM or four real contractions for ZGEMM on an explicit GPU stream."""
    from .reference import GemmInfo

    host = hardware()
    m, k = a.shape
    n = b.shape[1]
    Geometry(1, 1, k, 14 if allow_14 else 16).admit(host, MAX_WORKSPACE)
    ar, br = Panel.inspect(a.real), Panel.inspect(b.real.T)
    pairs = ((ar, br),)
    if a.dtype.kind == "c":
        pairs = contractions(ar, br, Panel.inspect(a.imag), Panel.inspect(b.imag.T))
    prefixes = tuple(choose_prefix(x.width, y.width, k, allow_14=allow_14) for x, y in pairs)
    if None in prefixes:
        raise OverflowError("GPU CRT capacity exceeded. Use the certified CPU path")
    plan = plan_workspace(m, n, k, prefixes, host, workspace)
    result = np.empty((m, n), dtype=a.dtype)
    for rows, cols in plan.tiles():
        out = result[rows, cols]
        _component(out.real, rows, cols, pairs[:2], prefixes[:2], -1, check_garner)
        if len(pairs) == 4:
            _component(out.imag, rows, cols, pairs[2:], prefixes[2:], 1, check_garner)
    usage = plan.usage
    return result, GemmInfo(
        "gpu",
        "explicit Metal 4",
        prefixes,
        (k + SLAB_K - 1) // SLAB_K,
        tiles=plan.tile_count,
        peak_bytes=usage.peak_bytes,
        copy_bytes=usage.copy_bytes,
    )
