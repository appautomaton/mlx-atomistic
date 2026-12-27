"""Statistical inefficiency of correlated samples against direct sums over lags."""

from __future__ import annotations

import math
import tracemalloc
from collections.abc import Sequence

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.enhanced_sampling import (
    circular_statistical_inefficiency,
    statistical_inefficiency,
)

# Blocks of equal values, with fluctuations of 2**-12. Adding 2**30 to them is exact.
_BLOCKS = np.repeat(np.tile([-1.0, 1.0], 8), 40) * 2.0**-12
# A short walk without a period, whose steps are exact at every offset used here.
_WALK = np.cumsum([3, 1, -2, 4, 1, 1, -5, 2, -1, -4, 2, 2, 1, -3, 5, 1, -2]) * 2.0**-10


def _direct(series: np.ndarray) -> float:
    """Sum Geyer's initial positive pairs of the biased lag products one by one."""

    values = series - math.fsum(series) / len(series)
    products = [math.fsum(values[lag:] * values[: len(values) - lag]) for lag in range(len(values))]
    total = 0.0
    for first, second in zip(products[::2], products[1::2], strict=False):
        if first + second <= 0.0:
            break
        total += (first + second) / products[0]
    return max(1.0, 2.0 * total - 1.0)


@pytest.mark.parametrize("series", [_BLOCKS, _WALK, _WALK[:4], _WALK[:9]])
def test_common_offset_sign_and_scale_do_not_matter(series):
    expected = _direct(series)
    found = statistical_inefficiency(series)
    assert found == pytest.approx(expected, rel=1e-12)
    for offset in (2.0**30, -(2.0**40)):
        shifted = series + offset
        np.testing.assert_array_equal(shifted - offset, series)
        assert statistical_inefficiency(shifted) == found
    # The last two span float64, so that their range is not finite.
    unit = 2.0 * (series - np.min(series)) / np.ptp(series) - 1.0
    with np.errstate(all="raise"):
        for changed in (
            -series,
            3.0 * series,
            2.0**-1000 * series,
            1.7e308 * unit,
            -1.7e308 * unit,
        ):
            assert statistical_inefficiency(changed) == pytest.approx(expected, rel=1e-12)


def test_blocks_keep_their_correlation():
    assert statistical_inefficiency(_BLOCKS + 2.0**30) == pytest.approx(20.621875, rel=1e-12)
    # A constant angle adds nothing, and the bias keeps its own estimate.
    angles = np.full(_BLOCKS.size, 0.5)
    assert circular_statistical_inefficiency(angles) == 1.0
    assert circular_statistical_inefficiency(angles, _BLOCKS + 2.0**30) == pytest.approx(
        20.621875, rel=1e-12
    )


def test_constant_and_short_series_give_one():
    for series in (np.full(9, 1e300), np.zeros(9), [0.0, 1.0, 1.0], [7.0]):
        assert statistical_inefficiency(series) == 1.0
    # The same angle in two forms differs only by the rounding of its cosine and sine.
    turns = np.repeat([0.0, 1.0], 20)
    for angles in (0.5 + 2.0 * np.pi * turns, np.where(turns > 0.0, np.pi, -np.pi)):
        assert circular_statistical_inefficiency(angles) == 1.0


def test_one_poorly_resolved_angle_does_not_hide_the_others():
    angles = 0.632 * np.sign(_BLOCKS)
    # Neighboring float64 values are one radian apart here.
    angles[0] = 2.0**52
    expected = _direct(np.sin(angles))
    assert expected == pytest.approx(20.4233, abs=1e-4)
    assert circular_statistical_inefficiency(angles) == pytest.approx(expected, rel=1e-12)
    # Full turns up to that size leave a constant angle constant.
    turns = np.repeat([0.0, 1.0, 1e6, 1e12], 10)
    assert circular_statistical_inefficiency(0.5 + 2.0 * np.pi * turns) == 1.0


def test_circular_estimate_is_the_largest_component():
    fast = np.tile([0.3, -0.2, 0.1, -0.4], 160)
    angles = np.column_stack([fast, 1.0 + _BLOCKS, fast[::-1]])
    components = [project(column) for column in angles.T for project in (np.cos, np.sin)]
    expected = max(_direct(component) for component in components)
    assert expected > 20.0
    assert circular_statistical_inefficiency(angles) == pytest.approx(expected, rel=1e-9)
    assert circular_statistical_inefficiency(angles + 2.0 * np.pi) == pytest.approx(
        expected, rel=1e-9
    )


def test_one_request_comes_before_conversion_and_transforms(monkeypatch):
    class Unread(Sequence):
        """A sequence that shows its length and its first entry only."""

        def __init__(self, length: int, entry: object = 0.0):
            self.length, self.entry = length, entry

        def __len__(self):
            return self.length

        def __getitem__(self, index):
            assert index == 0, "the values were read before the request"
            return self.entry

    requests = []

    def refuse(*, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("refused")

    monkeypatch.setattr(_admission, "admit", refuse)
    monkeypatch.setattr(np.fft, "rfft", lambda *_, **__: pytest.fail("a transform was started"))
    for call in (
        lambda: statistical_inefficiency(Unread(8)),
        lambda: statistical_inefficiency(Unread(9)),
        lambda: statistical_inefficiency(np.zeros(8, dtype=np.float32)),
        lambda: statistical_inefficiency(np.zeros(8)),
        lambda: circular_statistical_inefficiency(np.zeros((8, 3)), np.zeros(8)),
        lambda: circular_statistical_inefficiency(Unread(8, [0.0] * 3), Unread(8)),
    ):
        with pytest.raises(MemoryError, match="refused"):
            call()
    listed, longer, single, ready, columns, listed_columns = requests
    # Nine points need transforms of 32 values instead of 16.
    assert longer - listed == 32 * 16 + 48
    assert (single - ready, listed - ready) == (8 * 8, 16 * 8)
    # The columns share one set of transforms.
    assert columns == ready
    assert listed_columns - ready == 16 * 8 * 4


def test_request_covers_the_traced_peak(monkeypatch):
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    # One point more than a power of two doubles the transform. With many columns, a check of
    # all values at once would exceed the request for one of them.
    long = np.sin(np.arange(3 * 1025)).reshape(1025, 3)
    for angles, padded in ((long, 4096), (np.zeros((16, 8192)), 32)):
        circular_statistical_inefficiency(angles)
        requests.clear()
        tracemalloc.start()
        circular_statistical_inefficiency(angles)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert len(requests) == 1
        # NumPy's own work arrays, two of the padded length, are not traced.
        assert peak <= requests[0] - 16 * padded
