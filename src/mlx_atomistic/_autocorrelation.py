"""Autocorrelation of one time series for the estimators of statistical inefficiency."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _declared_shape(values: object) -> tuple[int, ...]:
    """Return the shape that an input declares, from its shape or its lengths alone."""

    shape = getattr(values, "shape", None)
    if isinstance(shape, tuple):
        return tuple(int(size) for size in shape)
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)) and len(values):
        return (len(values), *_declared_shape(values[0]))
    return ()


def series_length(values: object) -> int:
    """Return the number of time points without reading the values, or 0 if it is not declared."""

    return next(iter(_declared_shape(values)), 0)


def conversion_bytes(values: object) -> int:
    """Forecast the arrays that turn an input into contiguous float64, without reading it."""

    size = math.prod(_declared_shape(values)) if series_length(values) else 0
    if isinstance(values, np.ndarray):
        return 0 if values.dtype == np.float64 and values.flags.c_contiguous else 8 * size
    # NumPy reads the integers of a sequence as int64 before they become float64.
    return 16 * size


def autocorrelation_bytes(n_points: int) -> int:
    """Forecast the peak of `autocorrelation` and of the sums over its result.

    The spectrum and the result have the padded length. NumPy's transform also holds a work array
    and a table of the same length, which it allocates natively and outside its own accounting.
    """

    return 32 * _padded_length(n_points) + 32 * n_points + 65_536


def _padded_length(n_points: int) -> int:
    return 1 << (2 * n_points - 1).bit_length() if n_points else 0


def autocorrelation(series: np.ndarray) -> np.ndarray | None:
    """Return the biased autocorrelation ``C(t) / C(0)`` for every lag of a finite series.

    ``C(t)`` is the sum over the products of the fluctuations ``t`` points apart. The lowest
    value is subtracted first, which keeps the represented differences however large the common
    offset is. The result is ``None`` for fewer than four points and for a constant series.
    """

    n_points = series.shape[0]
    lowest, highest = float(np.min(series)), float(np.max(series))
    if n_points < 4 or lowest == highest:
        return None
    if np.isfinite(highest - lowest):
        fluctuations = series - lowest
        fluctuations /= highest - lowest
    else:
        # Opposite extremes. Halves of such values are exact, and their difference is finite.
        fluctuations = 0.5 * series
        fluctuations -= 0.5 * lowest
        fluctuations /= 0.5 * highest - 0.5 * lowest
    # The values now span 0 to 1, so the fluctuations about their mean cannot vanish.
    fluctuations -= np.mean(fluctuations)

    padded = _padded_length(n_points)
    spectrum = np.fft.rfft(fluctuations, n=padded)
    del fluctuations
    # The squared magnitude in place, without further complex arrays.
    real, imaginary = spectrum.real, spectrum.imag
    np.multiply(real, real, out=real)
    np.multiply(imaginary, imaginary, out=imaginary)
    real += imaginary
    imaginary[:] = 0.0
    products = np.fft.irfft(spectrum, n=padded)[:n_points]
    products /= float(products[0])
    return products
