"""Lossless host word transport and exact scaling of finite binary64 rows."""

from dataclasses import dataclass

import numpy as np

from .policy import HEADROOM, MODULI, SLAB_K


def validate_layout(a: np.ndarray) -> None:
    """Check alignment and the full reachable byte interval, including reversed views."""
    if not a.size:
        return
    if not a.flags.aligned or any(s % a.itemsize for s in a.strides):
        raise ValueError("Unaligned array or fractional element stride")
    # Follow views through stride-trick wrappers to the original allocation.
    base = a
    while getattr(base, "base", None) is not None:
        base = base.base
    if not isinstance(base, np.ndarray):
        # A transposed CPU MLX array can export a strided memoryview.
        # Preserve its strides when checking the extent of this allocation.
        base = np.asarray(memoryview(base))
    low, high = np.lib.array_utils.byte_bounds(a)
    start, end = np.lib.array_utils.byte_bounds(base)
    if low < start or high > end:
        raise ValueError("Array strides exceed the backing allocation")


def pack_words(values: np.ndarray) -> np.ndarray:
    """Return low/high uint32 pairs with real then imaginary components for complex data."""
    a = np.asarray(values)
    if a.dtype.type not in (np.float64, np.complex128):
        raise TypeError("Expected float64 or complex128")
    validate_layout(a)
    shape = a.shape + ((2, 2) if a.dtype.kind == "c" else (2,))
    storage = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    # A contiguous singleton axis can retain a non-unit stride after a transpose.
    return storage.ravel().view("<u4").reshape(shape)


def unpack_words(words: np.ndarray, *, complex_output: bool = False) -> np.ndarray:
    """Restore binary64 values using an explicit component layout."""
    a = np.asarray(words)
    tail = (2, 2) if complex_output else (2,)
    if a.dtype.type is not np.uint32 or a.shape[-len(tail) :] != tail:
        raise ValueError("Expected uint32 word pairs with the requested component layout")
    validate_layout(a)
    raw = np.ascontiguousarray(a, dtype="<u4")
    dtype = np.dtype("<c16" if complex_output else "<f8")
    return raw.reshape(-1).view(dtype).reshape(a.shape[: -len(tail)])


@dataclass(frozen=True)
class ScaledRows:
    """Each original row equals the stored integer row times two to its exponent."""

    integers: np.ndarray
    exponents: tuple[int, ...]
    width: int


def _dyadic(bits: int) -> tuple[int, int]:
    """Decode a finite binary64 value as an odd signed significand and exponent."""
    field = (bits >> 52) & 2047
    if field == 2047:
        raise ValueError("Cannot encode NaN or infinity as an integer")
    significand = bits & ((1 << 52) - 1)
    if field:
        significand |= 1 << 52
    if not significand:
        return 0, 0
    zeros = (significand & -significand).bit_length() - 1
    odd = significand >> zeros
    return (-odd if bits >> 63 else odd), max(field, 1) - 1075 + zeros


def scale_rows(values: np.ndarray) -> ScaledRows:
    """Choose each row's least occupied bit as its lossless binary unit."""
    a = np.asarray(values)
    if a.ndim != 2 or a.dtype.type is not np.float64:
        raise TypeError("Expected a real binary64 matrix")
    validate_layout(a)
    integers = np.empty(a.shape, dtype=object)
    exponents = []
    width = 0
    for i, row in enumerate(a.view(np.dtype("u8").newbyteorder(a.dtype.byteorder))):
        parts = [_dyadic(int(bits)) for bits in row]
        unit = min((e for x, e in parts if x), default=0)
        exponents.append(unit)
        for j, (x, e) in enumerate(parts):
            value = x << (e - unit) if x else 0
            integers[i, j] = value
            width = max(width, value.bit_length())
    return ScaledRows(integers, tuple(exponents), width)


def centered_residues(integers: np.ndarray, modulus: int) -> np.ndarray:
    """Map exact integers to the balanced INT8 interval, with 128 mapped to -128."""
    if not 2 <= modulus <= 256:
        raise ValueError("Modulus must fit an eight-bit residue plane")
    half = modulus // 2
    wide = np.asarray(integers, dtype=object)
    return np.asarray((wide + half) % modulus - half, dtype=np.int8)


def _parts(row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode a bounded vector without scaling any floating-point value."""
    bits = row.view(np.dtype("u8").newbyteorder(row.dtype.byteorder))
    field = ((bits >> 52) & 2047).astype(np.int32)
    if np.any(field == 2047):
        raise ValueError("Cannot encode NaN or infinity as an integer")
    mantissa = (bits & ((1 << 52) - 1)) | ((field != 0).astype(np.uint64) << 52)
    # The low set bit is a power of two and converts to binary64 exactly.
    trailing = np.frexp((mantissa & -mantissa).astype(np.float64))[1] - 1
    trailing = np.maximum(trailing, 0)
    return (
        mantissa >> trailing.astype(np.uint64),
        np.maximum(field, 1) - 1075 + trailing,
        bits >> 63,
    )


@dataclass(frozen=True)
class Panel:
    """A view of full-K rows with small per-row metadata for streaming residue packing."""

    values: np.ndarray
    exponents: tuple[int, ...]
    width: int

    @classmethod
    def inspect(cls, values: np.ndarray) -> "Panel":
        """Find full-dot scaling before any outer tile or K slab is submitted."""
        if values.ndim != 2 or values.dtype.type is not np.float64:
            raise TypeError("Expected a binary64 matrix")
        validate_layout(values)
        units = []
        width = 0
        for row in values:
            low, high = 1024, -1075
            for start in range(0, row.size, SLAB_K):
                odd, exponent, _ = _parts(row[start : start + SLAB_K])
                lengths = np.frexp(odd.astype(np.float64))[1]
                low = min(low, int(exponent.min(where=odd != 0, initial=1024)))
                high = max(high, int((exponent + lengths).max(where=odd != 0, initial=-1075)))
            units.append(0 if low == 1024 else low)
            width = max(width, high - low)
        return cls(values, tuple(units), width)

    def encode(self, outer: slice, block: slice, target: np.ndarray) -> None:
        """Write centered residues into pre-zeroed padded planes, one row at a time."""
        if self.width > HEADROOM[22]:
            raise OverflowError("Panel width exceeds the residue power table")
        moduli = _MODULUS_COLUMN[: len(target)]
        powers = _POWERS[: len(target)]
        signed_moduli = moduli.astype(np.int32)
        half = signed_moduli // 2
        for i, (row, unit) in enumerate(
            zip(self.values[outer, block], self.exponents[outer], strict=True)
        ):
            for start in range(0, row.size, 4096):
                odd, exponent, sign = _parts(row[start : start + 4096])
                shift = np.where(odd != 0, exponent - unit, 0)
                residue = (odd % moduli * powers[:, shift]).astype(np.int32)
                residue *= 1 - 2 * sign.astype(np.int32)
                centered = (residue + half) % signed_moduli - half
                target[:, i, start : start + odd.size] = centered


# A certified input's bit span cannot exceed the largest product budget.
_MODULUS_COLUMN = np.array(MODULI, dtype=np.uint64)[:, None]
_POWERS = np.array(
    [[pow(2, shift, m) for shift in range(HEADROOM[22])] for m in MODULI], dtype=np.uint64
)


def shared_transpose(a: np.ndarray, b: np.ndarray) -> bool:
    """Return true only when every logical row of A is the same view as a column of B."""
    return (
        a.dtype == b.dtype
        and a.shape == b.T.shape
        and a.strides == b.T.strides
        and a.ctypes.data == b.ctypes.data
    )


def gram_source(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Select one row view for a Gram product, preserving either input's write access."""
    if not shared_transpose(a, b):
        return None
    # The scanner snapshots writable inputs. Do not lose that requirement
    # when the two views expose different permissions on the same storage.
    return b.T if b.flags.writeable and not a.flags.writeable else a


def squared_norm_bound(rows: np.ndarray, units: np.ndarray, widths: np.ndarray) -> int:
    """Bound the largest squared norm of the lossless integer rows, rounding outward."""
    k = rows.shape[1]
    # Leave a sign bit and a spare bit. Even k rounded powers of two fit in int64.
    bits = (62 - (k - 1).bit_length()) // 2
    bound = 0
    for i in np.argsort(widths)[::-1]:
        width = int(widths[i])
        if width == 0 or (k << (2 * width)) <= bound:
            break
        if width > HEADROOM[22]:
            raise OverflowError("GPU CRT capacity exceeded. Use the certified CPU path")
        # The scaled nonzeros lie between 2^-168 and 2^31. Binary scaling is exact.
        drop = max(0, width - bits)
        scaled = np.ldexp(np.abs(rows[i]), -int(units[i]) - drop)
        upper = np.ceil(scaled).astype(np.int64)
        bound = max(bound, int(upper @ upper) << (2 * drop))
    return bound
