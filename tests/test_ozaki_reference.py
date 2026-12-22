"""Exact rational cross-checks for the CPU Ozaki-II reference."""

import itertools
import math
import random
from fractions import Fraction

import numpy as np
import pytest

from mlx_atomistic._ozaki import gemm, pack_words, unpack_words
from mlx_atomistic._ozaki.packing import centered_residues, scale_rows
from mlx_atomistic._ozaki.policy import HEADROOM, MODULI, SLAB_K
from mlx_atomistic._ozaki.reference import garner, round_binary64


@pytest.mark.parametrize("prefix", HEADROOM)
def test_g1_signed_crt_and_midpoint(prefix):
    pool = MODULI[:prefix]
    half = math.prod(pool) // 2
    rng = random.Random(771)
    values = [0, 1, -1, 1 - half, half - 1]
    values.extend(rng.randrange(1 - half, half) for _ in range(1000))
    planes = np.array([[v % m for v in values] for m in pool], dtype=np.uint8)
    assert garner(planes).tolist() == values
    assert garner(planes[:, -1]).item() == values[-1]
    with pytest.raises(ValueError, match="midpoint"):
        garner(np.array([half % m for m in pool], dtype=np.uint8))
    invalid = planes.astype(np.int32)
    invalid[-1, 0] = pool[-1]
    with pytest.raises(ValueError, match="residues"):
        garner(invalid)


def test_g1_centered_planes():
    values = np.array([-(2**167), -257, -128, 0, 127, 128, 255, 2**169], dtype=object)
    for m in MODULI:
        plane = centered_residues(values, m)
        assert plane.dtype == np.int8
        assert -(m // 2) <= int(plane.min()) <= int(plane.max()) <= (m - 1) // 2
        assert (plane.astype(object) % m == values % m).all()
    assert centered_residues(values, 256)[5] == -128


@pytest.mark.parametrize("complex_output", [True, False])
def test_g1_word_transport_preserves_payloads_and_strided_views(complex_output):
    bits = np.array(
        [
            0,
            1 << 63,
            1,
            2**52,
            0x7FF8000000000421,
            0x7FF0000000000000,
            0xFFF0000000000000,
            0x7FEFFFFFFFFFFFFF,
        ],
        dtype=np.uint64,
    )
    values = bits.view(np.complex128 if complex_output else np.float64).reshape(2, -1)
    for a in (values, values[::-1, ::-1], values.astype(values.dtype.newbyteorder(">"))):
        words = pack_words(a)
        assert words.shape == a.shape + ((2, 2) if complex_output else (2,))
        assert words.dtype == np.uint32
        result = unpack_words(words, complex_output=complex_output)
        assert result.shape == a.shape
        assert result.tobytes() == a.astype(values.dtype).tobytes()
    assert pack_words(np.array(1.0)).tolist() == [0, 0x3FF00000]
    with pytest.raises(TypeError):
        pack_words(np.ones(2, np.float32))
    with pytest.raises(ValueError):
        unpack_words(np.ones(3, np.uint32))


def test_g1_lossless_exponents():
    sub = math.ldexp(1.0, -1074)
    a = np.array([[0.0, -0.0], [-sub, 3 * sub], [4, 8], [1, sub], [2**-1022, sub]])
    for layout in (a, a.astype(">f8"), a[:, ::-1]):
        rows = scale_rows(layout)
        assert rows.exponents == (0, -1074, 2, -1074, -1074)
        assert rows.width == 1075
        for (i, j), value in np.ndenumerate(layout):
            assert rows.integers[i, j] * Fraction(2) ** rows.exponents[i] == Fraction(value)


@pytest.mark.parametrize("special", [math.inf, -math.inf, math.nan])
def test_g1_nonfinite_host_semantics(special):
    x = np.array([[special]])
    with pytest.raises(ValueError, match="NaN"):
        scale_rows(x)
    result, info = gemm(x, np.ones_like(x), precision="certified", return_info=True)
    assert info.reason == "nonfinite input"
    np.testing.assert_array_equal(result, x)


def test_g1_round_once_against_fraction():
    rng = random.Random(771)
    cases = [
        (0, 0),
        (1, -1075),
        (3, -1075),
        (5, -1075),
        (1, -2100),
        (2**53 - 1, -1075),
        (2**53 + 1, -53),
        (2**53 + 3, -53),
        (2**54 - 1, -53),
        (2**54 - 2, 970),
        (2**54 - 1, 970),
    ]
    cases.extend(
        (rng.getrandbits(rng.randrange(1, 2100)), rng.randrange(-2250, 1025)) for _ in range(1500)
    )
    for x, power in cases:
        for sign in (-1, 1):
            exact = sign * x * Fraction(2) ** power
            try:
                expected = float(exact)
            except OverflowError:
                expected = math.copysign(math.inf, sign)
            assert round_binary64(sign * x, power).hex() == expected.hex()


def _op(x, op):
    return {"N": x, "T": x.T, "H": x.T.conj()}[op]


def _exact_complex_dot(row, col):
    real = imag = Fraction(0)
    for x, y in zip(row, col, strict=True):
        a, b, c, d = map(Fraction, (x.real, x.imag, y.real, y.imag))
        real += a * c - b * d
        imag += a * d + b * c
    return complex(float(real), float(imag))


@pytest.mark.parametrize(("op_a", "op_b"), itertools.product("NTH", repeat=2))
@pytest.mark.parametrize("complex_output", [False, True])
def test_rectangular_contractions(op_a, op_b, complex_output):
    rng = np.random.default_rng(771)
    a = rng.normal(size=(3, 7))
    b = rng.normal(size=(7, 5))
    if complex_output:
        a = a + 1j * rng.normal(size=a.shape)
        b = b + 1j * rng.normal(size=b.shape) * 2**-30
    result, info = gemm(
        _op(a, op_a), _op(b, op_b), op_a=op_a, op_b=op_b, precision="certified", return_info=True
    )
    assert info.route == "crt"
    assert len(info.prefixes) == (4 if complex_output else 1)
    expected = np.array([[_exact_complex_dot(row, col) for col in b.T] for row in a])
    if not complex_output:
        expected = expected.real.copy()
    assert result.dtype == expected.dtype
    assert result.tobytes() == expected.tobytes()
    np.testing.assert_allclose(result, a @ b, rtol=5e-15, atol=2e-15)


def test_g3_real_slab_merge_with_extreme_residues():
    # The odd significand 1 fixes the unit, so the remaining -128 entries stay -128.
    k = 2 * SLAB_K + 1
    a = np.full((1, k), -128.0)
    a[0, 0] = 1.0
    result, info = gemm(a, a.T, backend="reference", return_info=True)
    assert info.slabs == 3
    assert result.item() == 1 + 2**31


@pytest.mark.parametrize(
    ("d", "expected"), [(0, 16), (10, 16), (20, 18), (30, 20), (45, 22), (60, None)]
)
def test_g5_cancellation_and_capacity_escape(d, expected):
    t = math.ldexp(float.fromhex("0x1.5555555555555p+0"), -d)
    u = float.fromhex("0x1.aaaaaaaaaaaabp+0")
    a, b = np.zeros((2, 256))
    a[:3], b[:3] = (1, t, -1), (1, u, 1)
    result, info = gemm(a[None], b[:, None], precision="certified", return_info=True)
    assert info.prefixes == (expected,)
    assert info.route == ("exact" if expected is None else "crt")
    assert result.item() == float(Fraction(t) * Fraction(u))
    if expected is None:
        ordinary, info = gemm(a[None], b[:, None], backend="reference", return_info=True)
        assert info.route == "blas" and info.reason == "CRT capacity exceeded"
        np.testing.assert_array_equal(ordinary, a[None] @ b[:, None])


def test_g5_two_sided_spread_and_complex_cancellation():
    t = math.ldexp(float.fromhex("0x1.5555555555555p+0"), -21)
    assert 1 / t == 1_572_864
    a, b = np.zeros((2, 256))
    a[:3], b[:3] = (1, t, -1), (1, t, 1)
    result, info = gemm(a[None], b[:, None], precision="certified", return_info=True)
    assert info.prefixes == (22,)
    assert result.item() == float(Fraction(t) ** 2)
    # Rounding the two real dots before subtracting would erase this residual.
    delta = 2**-52
    x = np.array([[complex(1 + delta, 1)]])
    y = np.array([[complex(1 - delta, 1)]])
    z = gemm(x, y, precision="certified")
    assert z.item() == complex(-(delta**2), 2)
    assert gemm(x, x, op_b="H", precision="certified").item().imag == 0


def test_g5_subnormal_and_opt_in_prefix():
    sub = math.ldexp(1.0, -1074)
    a = np.array([[-sub], [3 * sub], [0.0]])
    result, info = gemm(
        a, np.array([[0.5]]), allow_14=True, precision="certified", return_info=True
    )
    assert info.prefixes == (14,)
    assert result.tobytes() == np.array([[-0.0], [2 * sub], [0.0]]).tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64])
def test_transposed_cpu_mlx_buffer(dtype):
    import mlx.core as mx

    host = np.arange(12, dtype=dtype).reshape(3, 4)
    if dtype == np.complex64:
        host.imag = host.real[::-1]
    with mx.stream(mx.cpu):
        transposed = mx.array(host, dtype=getattr(mx, np.dtype(dtype).name)).T
        actual = gemm(transposed, transposed, op_b="H", precision="certified")
    expected = host.T.astype(np.result_type(dtype, np.float64))
    np.testing.assert_array_equal(actual, expected @ expected.conj().T)


def test_wide_complex_combination_never_rounds_intermediate_overflow():
    largest = np.finfo(np.float64).max
    a = np.array([[complex(largest, largest)]])
    b = np.array([[complex(2, 2)]])
    result = gemm(a, b, precision="certified")
    assert result.item() == complex(0, math.inf)


def test_mixed_exact_and_modular_terms_across_binary64_range():
    sub = math.ldexp(1.0, -1074)
    largest = np.finfo(np.float64).max
    a = np.array([[complex(largest, 1), complex(sub, 0), complex(-largest, -1)]])
    b = np.array([[1.0], [1.0], [1.0]])
    result, info = gemm(a, b, precision="certified", return_info=True)
    assert info.route == "exact"
    assert None in info.prefixes and 16 in info.prefixes
    assert result.item() == complex(sub, 0)


def test_invalid_or_empty_adjoint_never_materializes_conjugate(monkeypatch):
    monkeypatch.setattr(np, "conjugate", lambda *_: pytest.fail("unexpected conjugate"))
    a = np.ones((3, 2), np.complex128)
    with pytest.raises(ValueError, match="dimensions"):
        gemm(a, np.ones((2, 3)), op_a="H")
    out, info = gemm(a, np.empty((3, 0)), op_a="H", backend="gpu", return_info=True)
    assert out.shape == (2, 0) and info.route == "empty" and info.copy_bytes == 0


def test_panel_matches_big_endian_scaling():
    from mlx_atomistic._ozaki.packing import Panel

    values = np.array([[2**-70, -1.25, 3], [-0.0, 2**-1074, -(2**-1022)]], dtype=">f8")
    panel, reference = Panel.inspect(values), scale_rows(values)
    assert (panel.width, panel.exponents) == (reference.width, reference.exponents)
    encoded = np.empty((22, *values.shape), dtype=np.int8)
    panel.encode(slice(None), slice(None), encoded)
    for plane, modulus in zip(encoded, MODULI, strict=True):
        np.testing.assert_array_equal(plane, centered_residues(reference.integers, modulus))


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_word_view_with_nonunit_singleton_stride(dtype):
    big = np.arange(1024, dtype=dtype).reshape(2, 512)
    column = big[0:1, :256].T
    assert column.flags.c_contiguous and column.strides[-1] != column.itemsize
    words = pack_words(column)
    assert np.shares_memory(words, column)
    assert unpack_words(words, complex_output=dtype is np.complex128).tobytes() == column.tobytes()
