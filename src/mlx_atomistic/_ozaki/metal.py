"""Explicit real and complex Metal 4 products. Importing this module never creates a GPU stream."""

import logging
import platform
import sys
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import cache
from math import prod

import numpy as np

from .complex import Product, combine, contractions
from .packing import gram_source, pack_words, shared_transpose, squared_norm_bound
from .policy import HEADROOM, MAX_WORKSPACE, MODULI, SLAB_K, Hardware, choose_prefix
from .tiles import GROUP, TILE_K, TILE_M, TILE_N, Geometry, _padded
from .workspace import input_usage, plan_workspace

_TILE_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_INPUTS = """
    const uint3 tile = threadgroup_position_in_grid;
    const int rows = dims[0], cols = dims[1], depth = dims[2];
    const int row = int(tile.y) * OZ_ROWS, col = int(tile.x) * OZ_COLS;
    using Ext = dextents<int, 2>;
    using Input = tensor<device int8_t, Ext, tensor_inline>;
    // MPP requires mutable element types. These input views are only read.
    Input a(const_cast<device int8_t*>(lhs) + size_t(tile.z) * rows * depth, Ext(depth, rows));
    Input b(const_cast<device int8_t*>(rhs) + size_t(tile.z) * depth * cols, Ext(cols, depth));
"""

_MULTIPLY = (
    _INPUTS.replace("OZ_ROWS", "64")
    + """
    constexpr auto desc = matmul2d_descriptor(
        64, OZ_COLS, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto first = a.slice<64, 64>(0, row);
    auto second = b.slice<OZ_COLS, 64>(col, 0);
    auto sum = op.get_destination_cooperative_tensor<decltype(first), decltype(second), int>();
    op.run(first, second, sum);
    constexpr auto mac = matmul2d_descriptor(
        64, OZ_COLS, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mac, execution_simdgroups<4>> accumulate;
    for (int k = 64; k < depth; k += 64) {
        auto next_a = a.slice<64, 64>(k, row);
        auto next_b = b.slice<OZ_COLS, 64>(col, k);
        accumulate.run(next_a, next_b, sum);
    }
"""
)

_TILE = (
    _MULTIPLY
    + """
    tensor<device int32_t, Ext, tensor_inline> c(
        raw + size_t(tile.z) * rows * cols, Ext(cols, rows));
    sum.store(c.slice<OZ_COLS, 64>(col, row));
"""
)

# MPP owns the depth loop for large products with full 128 by 64 tiles.
_DYNAMIC = (
    _INPUTS.replace("OZ_ROWS", "128")
    + """
    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(metal::dynamic_extent), false, false, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto first = a.slice<metal::dynamic_extent, 128>(0, row);
    auto second = b.slice<64, metal::dynamic_extent>(col, 0);
    auto sum = op.get_destination_cooperative_tensor<decltype(first), decltype(second), int>();
    op.run(first, second, sum);
"""
)

# A single-slab product can reduce each lane's accumulators before writing them.
_EPILOGUE = """
    const int m = int(oz_mod[tile.z]);
    #pragma unroll
    for (ushort t = 0; t < sum.get_capacity(); ++t) {
        if (sum.is_valid_element(t)) {
            auto coord = sum.get_multidimensional_index(t);
            const size_t idx = (size_t(tile.z) * rows + row + coord[1]) * cols + col + coord[0];
            const int r = sum[t] % m;
            merged[idx] = uchar(r < 0 ? r + m : r);
        }
    }
"""

# Each plane has a fixed modulus and the inverse of the preceding product.
_MODULI = "constant uint oz_mod[] = {" + ", ".join(map(str, MODULI)) + "};\n"
_INVERSES = tuple(pow(prod(MODULI[:i]), -1, m) for i, m in enumerate(MODULI))
_INVERSE_TABLE = "constant uint oz_inv[] = {" + ", ".join(map(str, _INVERSES)) + "};\n"

_REDUCE = """
    const uint3 pos = thread_position_in_grid;
    const size_t i = (size_t(pos.z) * dims[0] + pos.y) * dims[1] + pos.x;
    const int m = int(oz_mod[pos.z]);
    const int rem = raw[i] % m;
    merged[i] = uchar((rem + m + int(previous[i])) % m);
"""

# Six little-endian limbs cover the 170-bit product of all 22 moduli.
# The half-word products below never exceed 25 bits.
_WEIGHTS = (
    "constant ushort oz_weights[] = {"
    + ", ".join(str(pow(2, 16 * i, m)) for m in MODULI for i in range(12))
    + "};\n"
)
# Store all products including P_0 = 1 and the final signed decoding modulus.
_PRODUCTS = (
    "constant uint oz_prefix_prod[] = {"
    + ", ".join(
        str((prod(MODULI[:i]) >> shift) & 0xFFFFFFFF)
        for i in range(len(MODULI) + 1)
        for shift in range(0, 192, 32)
    )
    + "};\n"
)
_WIDE = """
struct OzWide {
    uint w[6];
};

// Twelve 16-bit digits times weights below 256 sum to less than 2^28.
// Reduce once after the dot to avoid a chain of dependent remainders.
inline uint oz_modulo(thread const OzWide& x, uint index) {
    uint sum = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        sum += (x.w[i] & 65535u) * oz_weights[index * 12 + i * 2];
        sum += (x.w[i] >> 16) * oz_weights[index * 12 + i * 2 + 1];
    }
    return sum % oz_mod[index];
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

inline OzWide oz_product(int index) {
    OzWide q;
    for (int j = 0; j < 6; ++j) q.w[j] = oz_prefix_prod[index * 6 + j];
    return q;
}

template<int count>
inline OzSigned oz_decode(const device uchar* planes, size_t index, size_t area) {
    OzWide x = {};
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        const uint m = oz_mod[i];
        const uint r = uint(planes[i * area + index]);
        const uint d = ((r + m - oz_modulo(x, i)) * oz_inv[i]) % m;
        x = oz_add_product(x, oz_product(i), d);
    }
    const OzWide q = oz_product(count);
    const OzWide other = oz_complement(q, x);
    const int cmp = oz_compare(x, other);
    // A zero sign signals the excluded midpoint. Exact zero has positive sign.
    return OzSigned{cmp > 0 ? other : x, -cmp};
}
"""

_GARNER = """
    const uint2 pos = thread_position_in_grid.xy;
    const size_t area = size_t(dims[0]) * dims[1];
    const size_t index = size_t(pos.y) * dims[1] + pos.x;
    const OzSigned value = oz_decode<OZ_FIRST>(residues, index, area);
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
    const size_t area = size_t(dims[0]) * dims[1];
    const size_t index = size_t(pos.y) * dims[1] + pos.x;
    const OzSigned a = oz_decode<OZ_FIRST>(first, index, area);
    OzSigned b = oz_decode<OZ_SECOND>(second, index, area);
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


TILE = Kernel(
    "ozaki_tile", ("lhs", "rhs", "dims"), "raw", _TILE_HEADER, _TILE.replace("OZ_COLS", "32")
)
FUSED = {
    (height, width): Kernel(
        f"ozaki_fused_{height}_{width}",
        TILE.inputs,
        "merged",
        _TILE_HEADER + _MODULI,
        (_DYNAMIC if height == 128 else _MULTIPLY).replace("OZ_COLS", str(width)) + _EPILOGUE,
    )
    for height, width in ((64, 32), (64, 64), (128, 64))
}
REDUCE = Kernel("ozaki_reduce", ("raw", "previous", "dims"), "merged", _MODULI, _REDUCE)
GARNER = Kernel(
    "ozaki_garner",
    ("residues", "row_exp", "col_exp", "dims"),
    "words",
    _MODULI + _INVERSE_TABLE + _WEIGHTS + _PRODUCTS + _WIDE + _DECODE,
    _GARNER,
)
PAIR = Kernel(
    "ozaki_pair",
    ("first", "second", "rows_a", "cols_a", "rows_b", "cols_b", "dims"),
    "words",
    GARNER.header + _ALIGN,
    _PAIR,
)


# The 128 threads form an 8 by 16 grid. Adjacent threads read adjacent
# columns. Process the taller tile in two strips to bound register use.
_PORTABLE_PRODUCT = """
    const uint3 tile = threadgroup_position_in_grid;
    const uint lane = thread_index_in_threadgroup;
    const uint rows = dims[0], cols = dims[1], depth = dims[2];
    const size_t row = size_t(tile.z) * rows + tile.y * OZ_ROWS + lane / 16;
    const uint col = tile.x * OZ_COLS + lane % 16;
    const size_t right = size_t(tile.z) * depth * cols + col;
    for (uint strip = 0; strip < OZ_ROWS; strip += 64) {
        intOZ_LANES sums[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) sums[i] = intOZ_LANES(0);
        for (uint k = 0; k < depth; ++k) {
            intOZ_LANES b;
            #pragma unroll
            for (uint j = 0; j < OZ_LANES; ++j) b[j] = int(rhs[right + k * cols + 16 * j]);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                const int a = int(lhs[(row + strip + 8 * i) * depth + k]);
                sums[i] += a * b;
            }
        }
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            #pragma unroll
            for (uint j = 0; j < OZ_LANES; ++j) {
                const size_t idx = (row + strip + 8 * i) * cols + col + 16 * j;
                OZ_STORE
            }
        }
    }
"""
_PORTABLE_REDUCE = """const int m = int(oz_mod[tile.z]);
                const int r = sums[i][j] % m;
                merged[idx] = uchar(r < 0 ? r + m : r);"""
_PRODUCT_SHAPES = {TILE: (TILE_M, TILE_N)} | {spec: shape for shape, spec in FUSED.items()}


@cache
def portable_product(spec: Kernel) -> Kernel:
    """Build the same signed INT8 product and epilogue using ordinary Metal integers."""
    if spec not in _PRODUCT_SHAPES:
        raise ValueError("Expected an Ozaki tile or fused product")
    height, width = _PRODUCT_SHAPES[spec]
    fused = spec.output == "merged"
    body = (
        _PORTABLE_PRODUCT.replace("OZ_ROWS", str(height))
        .replace("OZ_COLS", str(width))
        .replace("OZ_LANES", str(width // 16))
        .replace("OZ_STORE", _PORTABLE_REDUCE if fused else "raw[idx] = sums[i][j];")
    )
    return replace(spec, name=f"{spec.name}_portable", header=_MODULI if fused else "", body=body)


_SCAN_HEADER = """
inline int3 oz_bounds(uint lo, uint hi, int3 bounds) {
    const uint field = (hi >> 20) & 2047u;
    const uint top = (hi & 0xfffffu) | (uint(field != 0) << 20);
    bounds.z |= int(field == 2047);
    if ((lo | top) != 0) {
        const int unit = max(int(field), 1) - 1075;
        bounds.x = min(bounds.x, unit + int(lo ? ctz(lo) : 32u + ctz(top)));
        bounds.y = max(bounds.y, unit + int(top ? 64u - clz(top) : 32u - clz(lo)));
    }
    return bounds;
}
"""

_SCAN = """
    const uint row = threadgroup_position_in_grid.x;
    const uint part = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_threadgroup;
    const uint count = dims[0], k = dims[1], components = dims[2];
    int3 bounds = int3(1024, -1075, 0);
    for (uint j = lane; j < k; j += 128) {
        const uint element = dims[3] ? j * count + row : row * k + j;
        const uint off = 2 * (element * components + part);
        bounds = oz_bounds(bits[off], bits[off + 1], bounds);
    }
    threadgroup int3 partial[4];
    bounds = int3(simd_min(bounds.x), simd_max(bounds.y), simd_max(bounds.z));
    if ((lane & 31u) == 0) partial[lane >> 5] = bounds;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        for (int i = 1; i < 4; ++i) {
            bounds.x = min(bounds.x, partial[i].x);
            bounds.yz = max(bounds.yz, partial[i].yz);
        }
"""

_SCAN_COLUMNS = """
    // Each SIMD group reads adjacent columns at a common K index.
    const uint row = thread_position_in_grid.x;
    const uint part = threadgroup_position_in_grid.z;
    const uint lane = thread_index_in_threadgroup;
    const uint count = dims[0], k = dims[1], components = dims[2];
    int3 bounds = int3(1024, -1075, 0);
    for (uint j = lane / 32; row < count && j < k; j += 8) {
        const uint off = 2 * ((j * count + row) * components + part);
        bounds = oz_bounds(bits[off], bits[off + 1], bounds);
    }
    threadgroup int3 partial[256];
    partial[lane] = bounds;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 32 && row < count) {
        for (int i = 32; i < 256; i += 32) {
            bounds.x = min(bounds.x, partial[lane + i].x);
            bounds.yz = max(bounds.yz, partial[lane + i].yz);
        }
"""

_SCAN_STORE = """
        const uint base = 3 * part * count + row;
        metadata[base] = bounds.x == 1024 ? 0 : bounds.x;
        metadata[base + count] = max(0, bounds.y - bounds.x);
        metadata[base + 2 * count] = bounds.z;
    }
"""

_PACK = """
    // One thread reads a scalar once and emits all centered residues.
    const uint2 pos = thread_position_in_grid.xy;
    const uint width = dims[0], height = dims[1], count = dims[2], k = dims[3];
    const uint outer = dims[4], start = dims[5], stop = dims[6], column = dims[7];
    const uint components = dims[8], part = dims[9];
    const uint i = outer + (column ? pos.x : pos.y);
    const uint j = start + (column ? pos.y : pos.x);
    // Geometry bounds the entire packed array below 2^31 bytes before dispatch.
    const uint dest = pos.y * width + pos.x, stride = width * height;
    uint lo = 0, hi = 0, power = 0, negative = 0;
    if (i < stop && j < k) {
        const uint element = dims[10] ? j * count + i : i * k + j;
        const uint off = 2 * (element * components + part);
        lo = bits[off];
        hi = bits[off + 1];
        negative = (hi >> 31) ^ uint(dims[11]);
        const uint field = (hi >> 20) & 2047u;
        hi = (hi & 0xfffffu) | (uint(field != 0) << 20);
        const int shift = max(int(field), 1) - 1075 - metadata[3 * part * count + i];
        if (shift < 0) {
            // The scan proves every shifted-out bit is zero.
            uint cut = uint(-shift);
            lo = cut >= 64 ? 0 : cut >= 32 ? hi >> (cut - 32)
                : (lo >> cut) | (hi << (32 - cut));
            hi = cut >= 32 ? 0 : hi >> cut;
        } else {
            power = uint(shift);
        }
    }
    // A normal significand has 53 bits. A left shift at width <= 64 is at most 11.
    if (OZ_BITS == 64) {
        const ulong shifted = ((ulong(hi) << 32) | lo) << power;
        lo = uint(shifted);
        hi = uint(shifted >> 32);
    }
    #pragma unroll
    for (uint plane = 0; plane < OZ_PLANES; ++plane) {
        const uint m = oz_mod[plane];
        uint r = lo;
        if (OZ_BITS > 32) {
            // Four weighted digits sum to less than 2^26. Each divisor is constant.
            r = (lo & 65535u) + (lo >> 16) * oz_weights[plane * 12 + 1]
                + (hi & 65535u) * oz_weights[plane * 12 + 2]
                + (hi >> 16) * oz_weights[plane * 12 + 3];
        }
        r %= m;
        if (OZ_BITS > 64) r = (r * oz_powers[plane * OZ_WIDTH + power]) % m;
        if (negative && r) r = m - r;
        packed[plane * stride + dest] = char(int(r) - (r * 2 >= m ? int(m) : 0));
    }
"""

# Raw normal significands occupy 53 bits. Subnormals never shift left.
_POWER_COUNT = HEADROOM[22] - 53 + 1
_POWERS = (
    "constant uchar oz_powers[] = {"
    + ", ".join(str(pow(2, i, m)) for m in MODULI for i in range(_POWER_COUNT))
    + "};\n"
)
SCAN = Kernel("ozaki_scan", ("bits", "dims"), "metadata", _SCAN_HEADER, _SCAN + _SCAN_STORE)
SCAN_COLUMNS = Kernel(
    "ozaki_scan_columns", SCAN.inputs, "metadata", _SCAN_HEADER, _SCAN_COLUMNS + _SCAN_STORE
)
PACK = Kernel(
    "ozaki_pack",
    ("bits", "metadata", "dims"),
    "packed",
    _MODULI + _WEIGHTS + _POWERS,
    _PACK.replace("OZ_WIDTH", str(_POWER_COUNT)),
)


# Importing a host buffer creates a Metal resource. Keep the cached copy
# path for small panels, where setup can cost more than the copy.
_MIN_SHARED_INPUT_BYTES = 16 << 20


@dataclass(frozen=True)
class _DevicePanel:
    bits: object
    metadata: object
    count: int
    k: int
    components: int
    part: int
    column: bool
    width: int
    exponents: np.ndarray
    strided: bool
    conjugate: bool
    widths: np.ndarray
    shared_bytes: int = 0

    def encode(self, outer: slice, block: slice, depth: int, g: Geometry):
        """Pack one slab from resident binary64 words, including the physical padding."""
        import mlx.core as mx

        # The kernel uses the full row stride and pads only the final K slab.
        if (
            g.k != self.k
            or block.step not in (None, 1)
            or block.start is None
            or not 0 <= block.start < self.k
            or block.start % SLAB_K
            or block.stop != min(self.k, block.start + SLAB_K)
            or depth != _padded(block.stop - block.start, TILE_K)
        ):
            raise ValueError("Expected a complete physical K slab")
        if self.width > HEADROOM[22]:
            raise OverflowError("Panel width exceeds the residue power table")
        rows, cols = g.padded
        h, w = (depth, cols) if self.column else (rows, depth)
        dims = mx.array(
            [
                w,
                h,
                self.count,
                self.k,
                outer.start,
                block.start,
                outer.stop,
                int(self.column),
                self.components,
                self.part,
                int(self.strided),
                int(self.conjugate and self.part),
            ],
            dtype=mx.int32,
        )
        bits = 32 if self.width <= 32 else 64 if self.width <= 64 else HEADROOM[22]
        (result,) = kernel(PACK)(
            template=[("OZ_PLANES", g.planes), ("OZ_BITS", bits)],
            inputs=[self.bits, self.metadata, dims],
            output_shapes=[(g.planes, h, w)],
            output_dtypes=[mx.int8],
            grid=(w, h, 1),
            threadgroup=(32, 4, 1),
            stream=mx.gpu,
        )
        return result


def _scan(values: np.ndarray, column: bool):
    import mlx.core as mx

    count, k = values.shape[::-1] if column else values.shape
    components = 2 if values.dtype.kind == "c" else 1
    if values.size * 2 * components >= 2**32 or 128 * count >= 2**31:
        raise OverflowError("Binary64 input exceeds Metal word addressing")
    # Keep even a scalar input in the device address space used by the kernel.
    transpose = values.flags.f_contiguous and not values.flags.c_contiguous
    strided = column != transpose
    words = pack_words(values.T if transpose else values).reshape(-1)
    if words.size < 8:
        words = np.pad(words, (0, 8 - words.size))
    # Scan and pack must see the same bits. Snapshot writable inputs and
    # borrow only stable word buffers for the duration of this synchronous call.
    bits = None
    if not words.flags.writeable and words.nbytes >= _MIN_SHARED_INPUT_BYTES:
        # Some host allocations cannot be wrapped as Metal buffers.
        with suppress(ValueError):
            bits = mx.asarray(words, copy=False)
    shared_bytes = words.nbytes if bits is not None else 0
    if bits is None:
        bits = mx.array(words)
    dims = mx.array([count, k, components, int(strided)], dtype=mx.int32)
    # The grouped reduction amortizes its barrier on broad column strips.
    columns = strided and count >= 2048
    (metadata,) = kernel(SCAN_COLUMNS if columns else SCAN)(
        inputs=[bits, dims],
        output_shapes=[(max(8, 3 * components * count),)],
        output_dtypes=[mx.int32],
        grid=(_padded(count, 32), 8, components) if columns else (128 * count, components, 1),
        threadgroup=(32, 8, 1) if columns else GROUP,
        stream=mx.gpu,
    )
    return bits, metadata, strided, shared_bytes


def _panels(a: np.ndarray, b: np.ndarray, conjugate=(False, False)):
    import mlx.core as mx

    if a.dtype != b.dtype or a.dtype.type not in (np.float64, np.complex128):
        raise TypeError("Metal panels require matching promoted binary64 operands")
    gram = gram_source(a, b)
    inputs = (_scan(gram, False),) if gram is not None else (_scan(a, False), _scan(b, True))
    mx.eval(*(metadata for _, metadata, _, _ in inputs))
    panels = []
    # Read only O(M + N) scan metadata. The word buffers stay resident across all tiles.
    for column, (bits, metadata, strided, shared_bytes) in enumerate(inputs):
        count = b.shape[1] if column else a.shape[0]
        components = 2 if a.dtype.kind == "c" else 1
        bounds = np.asarray(metadata)[: 3 * components * count].reshape(components, 3, count)
        if bounds[:, 2].any():
            raise ValueError("Cannot encode NaN or infinity as an integer")
        for part, (units, widths, _) in enumerate(bounds):
            panels.append(
                _DevicePanel(
                    bits=bits,
                    metadata=metadata,
                    count=count,
                    k=a.shape[1],
                    components=components,
                    part=part,
                    column=bool(column),
                    width=int(widths.max()),
                    exponents=units,
                    strided=strided,
                    conjugate=conjugate[column],
                    widths=widths,
                    shared_bytes=shared_bytes,
                )
            )
    if gram is not None:
        panels += [replace(panel, column=True, conjugate=conjugate[1]) for panel in panels]
    if len(panels) == 2:
        return (tuple(panels),)
    ar, ai, br, bi = panels
    return contractions(ar, br, ai, bi)


def _int8_launch(spec: Kernel, mpp):
    """Resolve the lazy Metal pipeline once, retaining no input or output buffers."""
    import mlx.core as mx

    selected = None

    def launch(**kwargs):
        nonlocal selected
        if selected is not None:
            return selected(**kwargs)
        # MLX only builds the pipeline at evaluation. Use the first real tile
        # so admission, shapes and the Metal stream match the requested work.
        try:
            result = mpp(**kwargs)
            mx.eval(*result)
        except RuntimeError as error:
            # A virtual GPU can expose Metal 4 but reject cooperative_tensor.
            # Never retry a failed command buffer or an unrelated kernel.
            reason = str(error)
            if (
                f"Unable to load kernel custom_kernel_{spec.name}_" not in reason
                or "unsupported deferred-static-alloca-size" not in reason
                or "cooperative_tensor" not in reason
            ):
                raise
            logging.getLogger(__name__).info("%s uses portable Metal INT8", spec.name)
            selected = kernel(portable_product(spec))
            return selected(**kwargs)
        logging.getLogger(__name__).info("%s uses Metal MPP INT8", spec.name)
        selected = mpp
        return result

    return launch


@cache
def kernel(spec: Kernel):
    """Build an MLX kernel factory without evaluating or dispatching any work."""
    import mlx.core as mx

    factory = mx.fast.metal_kernel(
        name=spec.name,
        input_names=list(spec.inputs),
        output_names=[spec.output],
        header=spec.header,
        source=spec.body,
    )
    if spec is TILE or spec in FUSED.values():
        return _int8_launch(spec, factory)
    return factory


def hardware() -> Hardware:
    """Inspect the GPU stream and working set without inferring capabilities from a name."""
    if sys.platform != "darwin":
        return Hardware()
    import mlx.core as mx

    if mx.default_device().type != mx.DeviceType.gpu or not mx.metal.is_available():
        return Hardware()
    info = mx.device_info(mx.gpu)
    major = platform.mac_ver()[0].partition(".")[0]
    return Hardware(
        system=sys.platform,
        gpu_stream=True,
        metal=True,
        macos_major=int(major) if major.isdecimal() else 0,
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
        template=[("OZ_FIRST", geometry.planes)],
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
        expected = round_binary64(int(exact[i, j]), int(rows[i]) + int(cols[j]))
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
        template=[("OZ_FIRST", planes[0].shape[0]), ("OZ_SECOND", planes[1].shape[0])],
        inputs=[*planes, *shifts, dims],
        output_shapes=[(height, width, 2)],
        output_dtypes=[mx.uint32],
        grid=(width, height, 1),
        threadgroup=(32, 4, 1),
        stream=mx.gpu,
    )
    return words


def _planes(g: Geometry, a: _DevicePanel, b: _DevicePanel, rows: slice, cols: slice, rhs=None):
    """Keep at most one input slab and the two merge buffers live."""
    import mlx.core as mx

    height, width = g.padded
    merged = None
    for block, depth in g.slabs():
        lhs = a.encode(rows, block, depth, g)
        if rhs is None:
            rhs = b.encode(cols, block, depth, g)
        if g.slab_count == 1:
            cols_per_group = 64 if width % 64 == 0 else 32
            large = depth >= 1024 and height % 128 == 0 and cols_per_group == 64
            rows_per_group = 128 if large else 64
            (merged,) = kernel(FUSED[rows_per_group, cols_per_group])(
                inputs=[lhs, rhs, mx.array(g.dimensions(depth))],
                output_shapes=[(g.planes, height, width)],
                output_dtypes=[mx.uint8],
                grid=(128 * (width // cols_per_group), height // rows_per_group, g.planes),
                threadgroup=GROUP,
                stream=mx.gpu,
            )
            return merged
        if merged is None:
            merged = mx.zeros((g.planes, height, width), dtype=mx.uint8)
        raw, merged = _multiply_slab(g, lhs, rhs, merged)
        del raw, lhs
        rhs = None
        if block.stop < g.k:
            mx.eval(merged)
    return merged


def _component(
    out: np.ndarray | None,
    rows: slice,
    cols: slice,
    pairs: tuple,
    prefixes: tuple[int, ...],
    sign: int,
    check_garner: bool,
    rhs=None,
) -> np.ndarray:
    """Write one real component or export its complete buffer as a checked view."""
    import mlx.core as mx

    from .reference import garner

    m, n = rows.stop - rows.start, cols.stop - cols.start
    planes, units = [], []
    for (a, b), prefix in zip(pairs, prefixes, strict=True):
        g = Geometry(m, n, a.k, prefix)
        planes.append(_planes(g, a, b, rows, cols, rhs))
        if len(pairs) == 2 and len(planes) == 1:
            mx.eval(planes[0])
        units.append((a.exponents[rows], b.exponents[cols]))
    if len(pairs) == 1:
        words = _reconstruct(g, planes[0], *units[0])
    else:
        words = _pair_words(g, planes, units, sign)
    mx.eval(words)
    values = np.asarray(words).view("<f8")[:m, :n, 0]
    if out is None:
        # The NumPy buffer export holds the completed MLX words alive.
        out = np.require(values, requirements=["C", "W", "A"])
    else:
        out[:] = values
    if np.isnan(out).any():
        raise ArithmeticError("Ambiguous GPU CRT midpoint")
    if check_garner:
        if len(pairs) == 1:
            _check_words(out, np.asarray(planes[0])[:, :m, :n], *units[0])
        else:
            products = [
                Product(
                    garner(np.asarray(p)[:, :m, :n]), tuple(map(int, u[0])), tuple(map(int, u[1]))
                )
                for p, u in zip(planes, units, strict=True)
            ]
            if combine(*products, sign=sign).tobytes() != out.tobytes():
                raise ArithmeticError("Complex Metal Garner disagrees with CPU")
    return out


def _prefixes(a, b, pairs, allow_14):
    """Try the cheap width proof first, then Cauchy-Schwarz for borderline dots."""
    bounds = {}

    def norm(panel):
        key = panel.column, panel.part
        if key not in bounds:
            rows = b.T if panel.column else a
            values = rows.imag if panel.part else rows.real
            bounds[key] = squared_norm_bound(values, panel.exponents, panel.widths)
        return bounds[key]

    prefixes = []
    for left, right in pairs:
        prefix = choose_prefix(left.width, right.width, left.k, allow_14=allow_14)
        if prefix is None:
            if 4 * norm(left) * norm(right) >= prod(MODULI) ** 2:
                raise OverflowError("GPU CRT capacity exceeded. Use the certified CPU path")
            prefix = 22
        prefixes.append(prefix)
    return tuple(prefixes)


def metal_product(
    a: np.ndarray,
    b: np.ndarray,
    *,
    allow_14: bool,
    workspace: int,
    check_garner: bool,
    conjugate=(False, False),
):
    """Stream DGEMM or four real contractions for ZGEMM on an explicit GPU stream."""
    from .reference import GemmInfo

    host = hardware()
    m, k = a.shape
    n = b.shape[1]
    Geometry(1, 1, k, 14 if allow_14 else 16).admit(host, MAX_WORKSPACE)
    shared = shared_transpose(a, b)
    inputs = input_usage(m, n, k, a.dtype.kind == "c", shared=shared)
    budget = min(workspace, MAX_WORKSPACE, host.recommended_bytes // 10)
    if inputs.peak_bytes >= budget:
        raise MemoryError("Resident binary64 inputs exceed the workspace budget")
    pairs = _panels(a, b, conjugate)
    # Complex components share one word buffer per operand, as do Gram views.
    left, right = pairs[0]
    shared_input_bytes = left.shared_bytes + (0 if shared else right.shared_bytes)
    prefixes = _prefixes(a, b, pairs, allow_14)
    plan = plan_workspace(m, n, k, prefixes, host, budget - inputs.peak_bytes)
    # A cropped result could retain a much larger allocation. Complex and
    # multi-tile outputs need assembly into a single contiguous array.
    direct = len(pairs) == 1 and plan.tile_count == 1 and m % TILE_M == 0 and n % TILE_N == 0
    result = None if direct else np.empty((m, n), dtype=a.dtype.type)
    rhs = None
    for rows, cols in plan.tiles():
        local = prefixes
        if len(pairs) == 1 and k <= SLAB_K:
            left, right = pairs[0]
            if rows.start == 0:
                # Release the preceding strip before constructing the next lazy graph.
                rhs = None
                col_bits = int(right.widths[cols].max())
                strip = choose_prefix(left.width, col_bits, k, allow_14=allow_14) or prefixes[0]
                g = Geometry(rows.stop, cols.stop - cols.start, k, strip)
                rhs = right.encode(cols, slice(0, k), _padded(k, TILE_K), g)
            # A shorter launch reads only the leading planes of the resident strip.
            row_bits = int(left.widths[rows].max())
            local = (choose_prefix(row_bits, col_bits, k, allow_14=allow_14) or strip,)
        if result is None:
            result = _component(None, rows, cols, pairs, local, -1, check_garner, rhs)
            break
        out = result[rows, cols]
        _component(out.real, rows, cols, pairs[:2], local[:2], -1, check_garner, rhs)
        if len(pairs) == 4:
            _component(out.imag, rows, cols, pairs[2:], prefixes[2:], 1, check_garner)
    assert result is not None
    shared_output_bytes = result.nbytes if direct and not result.flags.owndata else 0
    usage = plan.usage
    return result, GemmInfo(
        "gpu",
        "explicit Metal 4",
        prefixes,
        (k + SLAB_K - 1) // SLAB_K,
        tiles=plan.tile_count,
        peak_bytes=usage.peak_bytes + inputs.peak_bytes,
        copy_bytes=usage.copy_bytes
        - shared_output_bytes
        + inputs.copy_bytes
        - shared_input_bytes
        + sum(
            v.nbytes
            for v in ((a,) if shared else (a, b))
            if not v.dtype.isnative or not (v.flags.c_contiguous or v.flags.f_contiguous)
        ),
    )
