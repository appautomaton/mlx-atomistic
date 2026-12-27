"""Small Ozaki-II accuracy checks with analytic answers and no BLAS oracle."""

import math
import sys

import numpy as np
import pytest

from mlx_atomistic._ozaki import gemm
from mlx_atomistic._ozaki.policy import Hardware
from mlx_atomistic.qc import _backend
from mlx_atomistic.qc._backend import max_width_for_ozaki, qc_gemm, round_rows_for_ozaki


def _check_binary64_rounding(backend: str) -> None:
    """Round an exact dot once, including ties and both sides of a midpoint."""
    ulp = math.ulp(1.0)
    tiny = math.ulp(0.0)
    normal = sys.float_info.min
    largest = sys.float_info.max
    # Each row gives x, y, z and the expected binary64 value of x + y/2 + z.
    # The last bit of z can decide the answer even when x + y/2 is a tie.
    cases = np.array(
        [
            [1.0, ulp, -(2.0**-120), 1.0],
            [1.0, ulp, 0.0, 1.0],
            [1.0, ulp, 2.0**-120, 1.0 + ulp],
            [1.0 + ulp, ulp, 0.0, 1.0 + 2 * ulp],
            [2.0 - ulp, ulp, 0.0, 2.0],
            [1.0, 2.0**-66, -1.0, 2.0**-67],
            [0.0, tiny, 0.0, 0.0],
            [0.0, 3 * tiny, 0.0, 2 * tiny],
            [normal, -tiny, 0.0, normal],
            [largest, 2.0**971, -(2.0**960), largest],
            [largest, 2.0**971, 0.0, math.inf],
        ]
    )
    # Negating the second column also checks the sign of underflowed zero.
    rhs = np.array([[1.0, -1.0], [0.5, -0.5], [1.0, -1.0]])
    expected = np.column_stack((cases[:, 3], -cases[:, 3]))
    result, info = gemm(cases[:, :3], rhs, backend=backend, return_info=True)
    assert info.route == ("gpu" if backend == "gpu" else "crt")
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result.view(np.uint64), expected.view(np.uint64))


def test_reference_binary64_rounding():
    _check_binary64_rounding("reference")


@pytest.mark.gpu
def test_metal_binary64_rounding(ozaki_gpu):
    _check_binary64_rounding("gpu")


def _tail_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # The exact dot is 1 + tail - 1. Probe both grids at and around half a step.
    steps = np.array([2.0**-56, 2.0**-63])
    tails = (steps[:, None] * [0.0625, 0.5, 0.75, 1.0, 1.5, 2.0]).ravel()
    tails = np.concatenate([tails, -tails])
    a = np.zeros((tails.size, 1024))
    b = np.zeros((1024, 1))
    a[:, 0], a[:, 1], a[:, 2] = 1.0, tails, -1.0
    b[:3, 0] = 1.0
    return a, b, tails[:, None]


@pytest.mark.gpu
def test_raw_ozaki_preserves_tails(ozaki_gpu):
    a, b, expected = _tail_case()
    result, info = gemm(a, b, backend="gpu", return_info=True)
    assert info.route == "gpu"
    np.testing.assert_array_equal(result, expected, strict=True)


# At k=1024 and row maximum 1, the grid steps are 2^-56 and 2^-63. Only
# the tail can incur rounding. Keep these half-step bounds independent of
# the production width calculation so a coarser grid cannot loosen the tests.
_QC_BUDGETS = [(16, 2.0**-57), (18, 2.0**-64)]


@pytest.mark.parametrize(("target", "budget"), _QC_BUDGETS)
def test_qc_row_rounding_budget(target, budget):
    a, _, _ = _tail_case()
    original = a.copy()
    width = max_width_for_ozaki(a.shape[1], target_prefix=target)
    rounded = round_rows_for_ozaki(a, max_width=width)
    np.testing.assert_array_equal(a, original)
    assert not np.shares_memory(rounded, a)
    np.testing.assert_allclose(rounded, original, rtol=0, atol=budget, strict=True)


@pytest.mark.parametrize("invalid", [math.inf, -math.inf, math.nan])
def test_qc_rounding_rejects_nonfinite_rows(invalid):
    with pytest.raises(ValueError, match="finite"):
        round_rows_for_ozaki(np.array([[0.0, 0.0], [-1.0, invalid]]), max_width=57)


def test_qc_rounding_strided_rows_and_extremes():
    tiny = math.ulp(0.0)
    # A width of 53 keeps the dominant binade. Each smaller binade uses
    # the same absolute grid, with 2^-1074 as the minimum step.
    a = np.array(
        [
            [-0.0, 0.0, -0.0],
            [-1.0, 2.0**-53, 3 * 2.0**-53],
            [0.5, 2.0**-54, -3 * 2.0**-54],
            [tiny, -tiny, sys.float_info.min],
        ]
    )[:, ::-1]
    a.flags.writeable = False
    expected = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0**-51, 0.0, -1.0],
            [-(2.0**-52), 0.0, 0.5],
            [sys.float_info.min, -tiny, tiny],
        ]
    )
    result = round_rows_for_ozaki(a, max_width=53)
    assert result.flags.c_contiguous
    np.testing.assert_array_equal(result.view(np.uint64), expected.view(np.uint64))


def _products(a: np.ndarray, b: np.ndarray, expected: np.ndarray):
    """Return the product and its transpose, so each operand holds the tails once."""
    return (a, b, expected), (b.T, a.T, expected.T)


@pytest.mark.parametrize("target", [16, 18])
def test_qc_leaves_a_fully_cancelled_dot_to_float64(monkeypatch, target):
    # The tail is the whole answer of this single column, and rounding a row to the
    # grid can remove it. The guard must decide before the Metal product starts.
    host = Hardware("darwin", True, True, 27, 10, 32 << 30)
    monkeypatch.setattr(_backend, "ensure_ozaki_available", lambda **_: host)
    monkeypatch.setattr(_backend, "ozaki_gemm", lambda *_, **__: pytest.fail("unexpected Metal"))
    for left, right, _ in _products(*_tail_case()):
        result, info = qc_gemm(
            left, right, backend="ozaki", target_prefix=target, allow_cpu_fallback_for_small=False
        )
        assert (info.route, info.reason) == ("blas", "dynamic range exceeds ozaki headroom")
        np.testing.assert_array_equal(result, left @ right, strict=True)


@pytest.mark.gpu
@pytest.mark.parametrize(("target", "budget"), _QC_BUDGETS)
def test_qc_ozaki_tail_budget(ozaki_gpu, target, budget):
    a, b, expected = _tail_case()
    # A second column gives 1 - tail - 1. With two columns the guard bounds the absolute
    # error, which stays far below its limit of 1e-13, so the product runs on Metal.
    b = np.hstack([b, b])
    b[1, 1] = -1.0
    expected = np.hstack([expected, -expected])
    for left, right, exact in _products(a, b, expected):
        result, info = qc_gemm(
            left, right, backend="ozaki", target_prefix=target, allow_cpu_fallback_for_small=False
        )
        assert info.route == "gpu"
        np.testing.assert_allclose(result, exact, rtol=0, atol=budget, strict=True)
        # This tail distinguishes the requested input grids even if the raw
        # dot would fit without pre-rounding and pass both error budgets.
        tail = 2.0**-60
        assert (result[exact == tail] == (0.0 if target == 16 else tail)).all()
        assert np.count_nonzero(exact == tail) == 2
