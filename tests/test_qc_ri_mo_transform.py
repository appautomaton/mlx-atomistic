"""The CPU transform of the RI factor from atomic to molecular orbitals."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from mlx_atomistic.qc import excited

_N_AO, _N_LEFT, _N_RIGHT = 6, 4, 5


def _inputs(n_aux):
    """Return a factor without any symmetry and two unrelated coefficient blocks."""
    rng = np.random.default_rng(29)
    shapes = (n_aux, _N_AO, _N_AO), (_N_AO, _N_LEFT), (_N_AO, _N_RIGHT)
    return [rng.normal(size=shape) for shape in shapes]


def _limit_rows(monkeypatch, rows):
    row_bytes = 8 * _N_AO * max(_N_LEFT, _N_RIGHT)
    monkeypatch.setattr(excited, "_HALF_TRANSFORM_CAP_BYTES", rows * row_bytes)


def _strided(array):
    padded = np.full([2 * n for n in array.shape], np.nan)
    view = padded[tuple(slice(None, None, 2) for _ in array.shape)]
    view[...] = array
    return view


@pytest.mark.parametrize("layout", [np.ascontiguousarray, np.asfortranarray, _strided])
def test_blocks_match_a_direct_sum_and_fill_the_result_in_place(layout, monkeypatch):
    factor, left, right = _inputs(8)
    expected = np.einsum("ul,puv,vr->plr", left, factor, right, optimize=False)
    _limit_rows(monkeypatch, 3)
    targets = []
    matmul = np.matmul

    def record(*args, out):
        targets.append(out)
        return matmul(*args, out=out)

    monkeypatch.setattr(np, "matmul", record)
    result = excited._transform_b_mo_block(*map(layout, (factor, left, right)))

    np.testing.assert_allclose(result, expected, rtol=0.0, atol=1e-13)
    assert result.dtype == np.float64 and result.flags.c_contiguous
    # Two full blocks and a narrow last one, each written straight into the result.
    assert [target.shape[0] for target in targets] == [3, 3, 2]
    assert all(np.shares_memory(target, result) for target in targets)


def test_scratch_stays_far_below_a_second_copy_of_the_result(monkeypatch):
    factor, left, right = _inputs(512)
    _limit_rows(monkeypatch, 8)
    tracemalloc.start()
    try:
        result = excited._transform_b_mo_block(factor, left, right)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.nbytes <= peak < 1.5 * result.nbytes


@pytest.mark.parametrize("empty", ["aux", "left", "right"])
def test_an_empty_dimension_keeps_the_shape_and_precision(empty):
    factor, left, right = _inputs(0 if empty == "aux" else 3)
    left = left[:, :0] if empty == "left" else left
    right = right[:, :0] if empty == "right" else right
    result = excited._transform_b_mo_block(factor, left, right)
    assert result.shape == (factor.shape[0], left.shape[1], right.shape[1])
    assert result.dtype == np.float64
