"""Lossless host word transport and exact scaling of finite binary64 rows."""

from dataclasses import dataclass

import numpy as np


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
    return storage.view("<u4").reshape(shape)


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
