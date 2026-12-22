"""Explicit real and complex Metal 4 products. Importing this module never creates a GPU stream."""

import os
import platform
import sys
from dataclasses import dataclass
from functools import cache
from math import prod

import numpy as np

from .complex import Product, combine, contractions
from .packing import pack_words
from .policy import HEADROOM, MAX_WORKSPACE, MODULI, SLAB_K, Hardware, choose_prefix
from .tiles import GROUP, TILE_K, Geometry, _padded
from .workspace import input_usage, plan_workspace

_TILE_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_MULTIPLY = """
    const uint3 tile = threadgroup_position_in_grid;
    const int rows = dims[0], cols = dims[1], depth = dims[2];
    const int row = int(tile.y) * 64, col = int(tile.x) * OZ_COLS;
    using Ext = dextents<int, 2>;
    using Input = tensor<device int8_t, Ext, tensor_inline>;
    // MPP requires mutable element types. These input views are only read.
    Input a(const_cast<device int8_t*>(lhs) + tile.z * rows * depth, Ext(depth, rows));
    Input b(const_cast<device int8_t*>(rhs) + tile.z * depth * cols, Ext(cols, depth));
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

_TILE = (
    _MULTIPLY
    + """
    tensor<device int32_t, Ext, tensor_inline> c(
        raw + tile.z * rows * cols, Ext(cols, rows));
    sum.store(c.slice<OZ_COLS, 64>(col, row));
"""
)

# A single-slab product can reduce each lane's accumulators before writing them.
_FUSED = (
    _MULTIPLY
    + """
    const int m = int(oz_mod[tile.z]);
    #pragma unroll
    for (ushort t = 0; t < sum.get_capacity(); ++t) {
        if (sum.is_valid_element(t)) {
            auto coord = sum.get_multidimensional_index(t);
            const uint idx = (tile.z * rows + row + coord[1]) * cols + col + coord[0];
            const int r = sum[t] % m;
            merged[idx] = uchar(r < 0 ? r + m : r);
        }
    }
"""
)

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
_WEIGHTS = (
    "constant ushort oz_weights[] = {"
    + ", ".join(str(pow(2, 16 * i, m)) for m in MODULI for i in range(12))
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

inline OzSigned oz_decode(const device uchar* planes, uint index, uint area, int count) {
    OzWide x = {}, q = {}, zero = {};
    q.w[0] = 1;
    for (int i = 0; i < count; ++i) {
        const uint m = oz_mod[i];
        const uint r = uint(planes[i * area + index]);
        const uint d = ((r + m - oz_modulo(x, i)) * oz_inv[i]) % m;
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


TILE = Kernel(
    "ozaki_tile", ("lhs", "rhs", "dims"), "raw", _TILE_HEADER, _TILE.replace("OZ_COLS", "32")
)
FUSED = {
    width: Kernel(
        f"ozaki_fused_{width}",
        TILE.inputs,
        "merged",
        _TILE_HEADER + _MODULI,
        _FUSED.replace("OZ_COLS", str(width)),
    )
    for width in (32, 64)
}
REDUCE = Kernel("ozaki_reduce", ("raw", "previous", "dims"), "merged", _MODULI, _REDUCE)
GARNER = Kernel(
    "ozaki_garner",
    ("residues", "row_exp", "col_exp", "dims"),
    "words",
    _MODULI + _INVERSE_TABLE + _WEIGHTS + _WIDE + _DECODE,
    _GARNER,
)
PAIR = Kernel(
    "ozaki_pair",
    ("first", "second", "rows_a", "cols_a", "rows_b", "cols_b", "dims"),
    "words",
    GARNER.header + _ALIGN,
    _PAIR,
)


_SCAN = """
    // Each threadgroup scans one row of A or one column of B.
    const uint row = threadgroup_position_in_grid.x;
    const uint part = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_threadgroup;
    const uint count = dims[0], k = dims[1], components = dims[2];
    int low = 1024, high = -1075;
    uint bad = 0;
    for (uint j = lane; j < k; j += 128) {
        const uint element = dims[3] ? j * count + row : row * k + j;
        const uint off = 2 * (element * components + part);
        const uint lo = bits[off], hi = bits[off + 1];
        const uint field = (hi >> 20) & 2047u;
        const uint top = (hi & 0xfffffu) | (uint(field != 0) << 20);
        bad |= uint(field == 2047);
        if ((lo | top) != 0) {
            const int unit = max(int(field), 1) - 1075;
            low = min(low, unit + int(lo ? ctz(lo) : 32u + ctz(top)));
            high = max(high, unit + int(top ? 64u - clz(top) : 32u - clz(lo)));
        }
    }
    threadgroup int3 partial[4];
    int3 bounds = int3(simd_min(low), simd_max(high), simd_max(bad));
    if ((lane & 31u) == 0) partial[lane >> 5] = bounds;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        for (int i = 1; i < 4; ++i) {
            bounds.x = min(bounds.x, partial[i].x);
            bounds.yz = max(bounds.yz, partial[i].yz);
        }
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
    const uint components = dims[8], part = dims[9], planes = dims[10];
    const uint i = outer + (column ? pos.x : pos.y);
    const uint j = start + (column ? pos.y : pos.x);
    const uint dest = pos.y * width + pos.x, stride = width * height;
    uint lo = 0, hi = 0, power = 0, negative = 0;
    if (i < stop && j < k) {
        const uint element = column ? j * count + i : i * k + j;
        const uint off = 2 * (element * components + part);
        lo = bits[off];
        hi = bits[off + 1];
        negative = hi >> 31;
        const uint field = (hi >> 20) & 2047u;
        hi = (hi & 0xfffffu) | (uint(field != 0) << 20);
        const int shift = max(int(field), 1) - 1075 - metadata[3 * part * count + i];
        if (shift < 0) {
            // The scan proves every shifted-out bit is zero.
            uint cut = uint(-shift);
            lo = cut >= 64 ? 0 : cut >= 32 ? hi >> (cut - 32)
                : (lo >> cut) | (hi << (32 - cut));
            hi = cut >= 32 ? 0 : hi >> cut;
        } else if (dims[11] <= 32) {
            lo = lo << (uint(shift) & 31u);
        } else {
            power = uint(shift);
        }
    }
    #pragma unroll
    for (uint plane = 0; plane < 22; ++plane) {
        if (plane < planes) {
            const uint m = oz_mod[plane];
            uint r = lo % m;
            if (dims[11] > 32) {
                r = (r + (hi % m) * oz_radix[plane]) % m;
                r = (r * oz_powers[plane * OZ_WIDTH + power]) % m;
            }
            if (negative && r) r = m - r;
            packed[plane * stride + dest] = char(int(r) - (r * 2 >= m ? int(m) : 0));
        }
    }
"""

_RADIX = "constant uint oz_radix[] = {" + ", ".join(str(2**32 % m) for m in MODULI) + "};\n"
_POWERS = (
    "constant uchar oz_powers[] = {"
    + ", ".join(str(pow(2, i, m)) for m in MODULI for i in range(HEADROOM[22]))
    + "};\n"
)
SCAN = Kernel("ozaki_scan", ("bits", "dims"), "metadata", "", _SCAN)
PACK = Kernel(
    "ozaki_pack",
    ("bits", "metadata", "dims"),
    "packed",
    _MODULI + _RADIX + _POWERS,
    _PACK.replace("OZ_WIDTH", str(HEADROOM[22])),
)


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
                g.planes,
                self.width,
            ],
            dtype=mx.int32,
        )
        (result,) = kernel(PACK)(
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
    words = pack_words(values).reshape(-1)
    if words.size < 8:
        words = np.pad(words, (0, 8 - words.size))
    bits = mx.array(words)
    dims = mx.array([count, k, components, int(column)], dtype=mx.int32)
    (metadata,) = kernel(SCAN)(
        inputs=[bits, dims],
        output_shapes=[(max(8, 3 * components * count),)],
        output_dtypes=[mx.int32],
        grid=(128 * count, components, 1),
        threadgroup=GROUP,
        stream=mx.gpu,
    )
    return bits, metadata


def _panels(a: np.ndarray, b: np.ndarray):
    import mlx.core as mx

    if a.dtype != b.dtype or a.dtype not in (np.float64, np.complex128):
        raise TypeError("Metal panels require matching promoted binary64 operands")
    inputs = (_scan(a, False), _scan(b, True))
    mx.eval(inputs[0][1], inputs[1][1])
    panels = []
    # Read only O(M + N) scan metadata. The word buffers stay resident across all tiles.
    for column, (bits, metadata) in enumerate(inputs):
        count = b.shape[1] if column else a.shape[0]
        components = 2 if a.dtype.kind == "c" else 1
        bounds = np.asarray(metadata)[: 3 * components * count].reshape(components, 3, count)
        if bounds[:, 2].any():
            raise ValueError("Cannot encode NaN or infinity as an integer")
        for part, (units, widths, _) in enumerate(bounds):
            panels.append(
                _DevicePanel(
                    bits,
                    metadata,
                    count,
                    a.shape[1],
                    components,
                    part,
                    bool(column),
                    int(widths.max()),
                    units,
                )
            )
    if len(panels) == 2:
        return (tuple(panels),)
    ar, ai, br, bi = panels
    return contractions(ar, br, ai, bi)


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
    major = platform.mac_ver()[0].partition(".")[0]
    return Hardware(
        gpu_stream=True,
        metal=True,
        macos_major=int(major) if major.isdecimal() else 0,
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
        inputs=[*planes, *shifts, dims],
        output_shapes=[(height, width, 2)],
        output_dtypes=[mx.uint32],
        grid=(width, height, 1),
        threadgroup=(32, 4, 1),
        stream=mx.gpu,
    )
    return words


def _planes(g: Geometry, a: _DevicePanel, b: _DevicePanel, rows: slice, cols: slice):
    """Keep at most one input slab and the two merge buffers live."""
    import mlx.core as mx

    height, width = g.padded
    merged = None
    for block, depth in g.slabs():
        lhs = a.encode(rows, block, depth, g)
        rhs = b.encode(cols, block, depth, g)
        if g.slab_count == 1:
            tile = 64 if width % 64 == 0 else 32
            (merged,) = kernel(FUSED[tile])(
                inputs=[lhs, rhs, mx.array(g.dimensions(depth))],
                output_shapes=[(g.planes, height, width)],
                output_dtypes=[mx.uint8],
                grid=(128 * (width // tile), height // 64, g.planes),
                threadgroup=GROUP,
                stream=mx.gpu,
            )
            return merged
        if merged is None:
            merged = mx.zeros((g.planes, height, width), dtype=mx.uint8)
        raw, merged = _multiply_slab(g, lhs, rhs, merged)
        del raw, lhs, rhs
        if block.stop < g.k:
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
        g = Geometry(m, n, a.k, prefix)
        planes.append(_planes(g, a, b, rows, cols))
        if len(pairs) == 2 and len(planes) == 1:
            mx.eval(planes[0])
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
                Product(
                    garner(np.asarray(p)[:, :m, :n]), tuple(map(int, u[0])), tuple(map(int, u[1]))
                )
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
    inputs = input_usage(m, n, k, a.dtype.kind == "c")
    budget = min(workspace, MAX_WORKSPACE, host.recommended_bytes // 10)
    if inputs.peak_bytes >= budget:
        raise MemoryError("Resident binary64 inputs exceed the workspace budget")
    pairs = _panels(a, b)
    prefixes = tuple(choose_prefix(x.width, y.width, k, allow_14=allow_14) for x, y in pairs)
    if None in prefixes:
        raise OverflowError("GPU CRT capacity exceeded. Use the certified CPU path")
    plan = plan_workspace(m, n, k, prefixes, host, budget - inputs.peak_bytes)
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
        peak_bytes=usage.peak_bytes + inputs.peak_bytes,
        copy_bytes=usage.copy_bytes
        + inputs.copy_bytes
        + sum(v.nbytes for v in (a, b) if not v.flags.c_contiguous),
    )
