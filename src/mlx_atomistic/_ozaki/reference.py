"""CPU reference for exact dyadic dots and once-rounded DGEMM and ZGEMM."""

import struct
from dataclasses import dataclass, replace
from functools import cache

import numpy as np

from .complex import Product, combine, contractions
from .packing import ScaledRows, centered_residues, gram_source, scale_rows, validate_layout
from .policy import (
    MAX_WORKSPACE,
    MODULI,
    PREFIXES,
    SLAB_K,
    blas_provider,
    choose_prefix,
    validate_shape,
)


@dataclass(frozen=True)
class GemmInfo:
    """Execution route and maximum certified prefix for each real contraction.

    A real single-slab tile can use fewer planes than the reported maximum.
    """

    route: str
    reason: str
    prefixes: tuple[int | None, ...] = ()
    slabs: int = 0
    blas: str | None = None
    tiles: int = 0
    peak_bytes: int = 0
    copy_bytes: int = 0


@cache
def _garner_steps(prefix: int) -> tuple[tuple[int, int, int], ...]:
    if prefix not in PREFIXES and prefix not in (7, 8):
        raise ValueError("Unsupported CRT prefix")
    product = 1
    steps = []
    for modulus in MODULI[:prefix]:
        steps.append((modulus, product, pow(product, -1, modulus)))
        product *= modulus
    return tuple(steps)


def garner(residues: np.ndarray) -> np.ndarray:
    """Recover signed integers from a leading axis of canonical residue planes."""
    planes = np.asarray(residues)
    if planes.ndim < 1 or planes.dtype.kind not in "iu":
        raise TypeError("Expected integer residue planes")
    steps = _garner_steps(len(planes))
    flat = planes.reshape(len(planes), -1)
    x = np.zeros(flat.shape[1], dtype=object)
    for r, (modulus, product, inverse) in zip(flat, steps, strict=True):
        if np.any(r < 0) or np.any(r >= modulus):
            raise ValueError("Expected nonnegative residues below each modulus")
        digit = (np.asarray(r, dtype=object) - x % modulus) * inverse % modulus
        x = x + product * digit
    modulus, product, _ = steps[-1]
    total = product * modulus
    if np.any(x == total // 2):
        raise ValueError("Ambiguous CRT midpoint")
    return np.where(x > total // 2, x - total, x).reshape(planes.shape[1:])


def round_binary64(integer: int, exponent: int) -> float:
    """Round integer times two to the exponent once, using ties to even."""
    if integer == 0:
        return 0.0
    magnitude = abs(integer)
    # Retain 53 significant bits, with a fixed unit of 2^-1074 below the normal range.
    unit = max(exponent + magnitude.bit_length() - 53, -1074)
    shift = unit - exponent
    if shift > magnitude.bit_length():
        mantissa = 0
    elif shift > 0:
        mantissa, remainder = divmod(magnitude, 1 << shift)
        half = 1 << (shift - 1)
        if remainder > half or (remainder == half and mantissa & 1):
            mantissa += 1
    else:
        mantissa = magnitude << -shift
    # The implicit leading bit increments the exponent field. A carry does so twice.
    bits = min((2047 << 52), ((unit + 1074) << 52) + mantissa)
    if integer < 0:
        bits |= 1 << 63
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


def _modular_dot(left: np.ndarray, right: np.ndarray, prefix: int) -> np.ndarray:
    """Reduce each fresh INT32 slab before merging its contribution."""
    rows, k = left.shape
    planes = np.empty((prefix, rows, len(right)), dtype=np.uint8)
    for plane, modulus in zip(planes, MODULI[:prefix], strict=True):
        merged = np.zeros(plane.shape, dtype=np.int32)
        for start in range(0, k, SLAB_K):
            block = slice(start, start + SLAB_K)
            a = centered_residues(left[:, block], modulus).astype(np.int32)
            b = centered_residues(right[:, block], modulus).astype(np.int32)
            merged = (merged + (a @ b.T) % modulus) % modulus
        plane[:] = merged
    return garner(planes)


def _products(a: np.ndarray, b: np.ndarray) -> list[tuple[ScaledRows, ScaledRows]]:
    ar, br = scale_rows(a.real), scale_rows(b.real.T)
    if a.dtype.kind != "c":
        return [(ar, br)]
    ai, bi = scale_rows(a.imag), scale_rows(b.imag.T)
    return list(contractions(ar, br, ai, bi))


def _reference(
    a: np.ndarray, b: np.ndarray, certified: bool, allow_14: bool
) -> tuple[np.ndarray, GemmInfo]:
    pairs = _products(a, b)
    k = a.shape[1]
    prefixes = tuple(choose_prefix(x.width, y.width, k, allow_14=allow_14) for x, y in pairs)
    if None in prefixes and not certified:
        return a @ b, GemmInfo("blas", "CRT capacity exceeded", prefixes, blas=blas_provider())

    terms = []
    for (x, y), prefix in zip(pairs, prefixes, strict=True):
        if prefix is None:
            # Python object arrays retain the unbounded integer dot for the escape path.
            values = x.integers @ y.integers.T
        else:
            values = _modular_dot(x.integers, y.integers, prefix)
        terms.append(Product(values, x.exponents, y.exponents))
    if len(terms) == 1:
        result = combine(terms[0])
    else:
        result = np.empty(terms[0].values.shape, dtype=np.complex128)
        result.real = combine(terms[0], terms[1], -1)
        result.imag = combine(terms[2], terms[3])
    slabs = (k + SLAB_K - 1) // SLAB_K if any(prefixes) else 0
    if None in prefixes:
        return result, GemmInfo("exact", "CRT capacity exceeded", prefixes, slabs)
    return result, GemmInfo("crt", "certified integer products", prefixes, slabs)


def _operand(values: np.ndarray, op: str) -> np.ndarray:
    a = np.asarray(values)
    if a.ndim != 2:
        raise ValueError("Expected a two-dimensional operand")
    if a.dtype.type not in (np.float32, np.float64, np.complex64, np.complex128):
        raise TypeError("Expected real or complex floating-point inputs")
    validate_layout(a)
    if op == "N":
        return a
    if op in ("T", "H"):
        return a.T
    raise ValueError("Operation must be N, T or H")


def gemm(
    a: np.ndarray,
    b: np.ndarray,
    *,
    op_a: str = "N",
    op_b: str = "N",
    precision: str = "ordinary",
    backend: str = "auto",
    allow_14: bool = False,
    workspace: int = MAX_WORKSPACE,
    return_info: bool = False,
    check_garner: bool = False,
) -> np.ndarray | tuple[np.ndarray, GemmInfo]:
    """Multiply host matrices with binary64 or complex128 output.

    Ordinary auto and CPU requests use NumPy BLAS. The reference backend
    exercises modular arithmetic. Certified finite dots use exact integers
    even beyond CRT capacity. Nonfinite inputs follow NumPy semantics.
    Explicit GPU requests require an active supported GPU stream. They reject
    nonfinite and over-capacity inputs. Set check_garner to compare
    the GPU reconstruction with CPU arithmetic on the same residue planes.
    Empty outputs and zero-length dots return zeros before device admission.

    Metal keeps both complete operands resident and streams output tiles.
    Large, contiguous, read-only host inputs may share storage with Metal.
    Keep their backing storage unchanged through all aliases until return.
    Writable inputs are copied before scanning and packing.
    A real result that fills one unpadded tile can be a writable NumPy
    view of the completed MLX buffer. The view keeps the buffer alive and
    is independent of both inputs. Other results use a host allocation.
    The byte budget includes input words, scan metadata and tile scratch.
    It cannot exceed 512 MiB or 10% of the recommended working set.
    For example, independent square complex128 products of order 4096 and float64
    products of order 8192 exceed this limit before the first tile.
    Explicit GPU requests raise MemoryError when inputs or one tile cannot fit.
    """
    if precision not in ("ordinary", "certified"):
        raise ValueError("Precision must be ordinary or certified")
    if backend not in ("auto", "cpu", "reference", "gpu"):
        raise ValueError("Unknown backend")
    if isinstance(workspace, bool) or not isinstance(workspace, int) or workspace < 0:
        raise ValueError("Workspace budget must be a nonnegative integer")
    if check_garner and backend != "gpu":
        raise ValueError("Garner parity checks require the GPU backend")
    left, right = _operand(a, op_a), _operand(b, op_b)
    copies = 0
    m, k = left.shape
    if right.shape[0] != k:
        raise ValueError("Incompatible matrix dimensions")
    n = right.shape[1]
    dtype = np.result_type(left.dtype, right.dtype, np.float64)
    validate_shape(m, n, k, dtype.itemsize)
    if not min(m, n, k):
        result, info = np.zeros((m, n), dtype=dtype), GemmInfo("empty", "zero dimension")
    else:
        # Validate both shapes before materializing a conjugate or promoted operand.
        if backend != "gpu" and op_a == "H" and left.dtype.kind == "c":
            left = np.conjugate(left)
            copies += left.nbytes
        if backend != "gpu" and op_b == "H" and right.dtype.kind == "c":
            right = np.conjugate(right)
            copies += right.nbytes
        gram = gram_source(left, right) if backend == "gpu" else None
        operands = (gram,) if gram is not None else (left, right)
        copies += sum(x.size * dtype.itemsize for x in operands if x.dtype != dtype)
        left = operands[0].astype(dtype, copy=False)
        right = left.T if gram is not None else right.astype(dtype, copy=False)
        certified = precision == "certified"
        if backend == "gpu":
            from .metal import metal_product

            result, info = metal_product(
                left,
                right,
                allow_14=allow_14,
                workspace=workspace,
                check_garner=check_garner,
                conjugate=(op_a == "H", op_b == "H"),
            )
        elif not (np.isfinite(left).all() and np.isfinite(right).all()):
            result = left @ right
            info = GemmInfo("blas", "nonfinite input", blas=blas_provider())
        elif certified or backend == "reference":
            result, info = _reference(left, right, certified, allow_14)
        else:
            reason = "explicit CPU" if backend == "cpu" else "Metal execution not validated"
            result, info = left @ right, GemmInfo("blas", reason, blas=blas_provider())
    if return_info and copies:
        info = replace(info, copy_bytes=info.copy_bytes + copies)
    return (result, info) if return_info else result
