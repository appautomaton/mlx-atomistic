"""Lazy mean energies for Behler-Parrinello committees."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np


def cpu_mean(interactions: mx.array, references: mx.array) -> mx.array:
    """Add individual reference energies in FP64 on the MLX CPU stream."""
    with mx.stream(mx.cpu):
        refs = references if interactions.ndim == 1 else references[:, None]
        totals = interactions.astype(mx.float64) + refs
        count = interactions.shape[0]
        # NumPy adds small committees in member order. Keep that order for
        # cancellation between large references of opposite sign.
        if count < 8:
            total = totals[0]
            for i in range(1, count):
                total = total + totals[i]
        else:
            total = mx.sum(totals, axis=0)
        return (total / mx.array(count, dtype=mx.float64)).astype(mx.float32)


def _two_sum(a: mx.array, b: mx.array | float) -> tuple[mx.array, mx.array]:
    """Return an FP32 sum and its rounding residual, preserving nonfinite sums."""
    high = a + b
    added = high - a
    low = (a - (high - added)) + (b - added)
    return high, mx.where(mx.isfinite(high), low, 0.0)


@dataclass(frozen=True)
class SharedReference:
    """Scaled common energy offset split into two FP32 components for Metal."""

    width: int
    divisor: float
    high: float
    low: float

    @classmethod
    def prepare(cls, references: np.ndarray) -> SharedReference | None:
        """Select a route from fixed reference energies before tracing any coordinates."""
        common = float(references[0])
        count = len(references)
        # Two FP32 components give about 48 bits. Keep the absolute error
        # of splitting the shared offset at or below 2**-24 energy units. The
        # final quotient correction needs a divisor with at most 12 bits.
        if count > 4096 or not np.all(references == common) or abs(common) > 2**24:
            return None
        width = 1 << (count - 1).bit_length()
        divisor = count / width
        scaled = common * divisor
        high = float(np.float32(scaled))
        return cls(width, divisor, high, float(np.float32(scaled - high)))

    def mean(self, interactions: mx.array) -> mx.array:
        """Average FP32 interactions with compensated pairwise addition on device."""
        if self.width == 1 and self.high == self.low == 0.0:
            return interactions[0]
        # Prescale only frames at risk of overflowing the sum. Scaling every
        # input down would flush the smallest normal FP32 energies on Metal.
        limit = float(np.finfo(np.float32).max) / self.width
        ordinary = mx.max(mx.abs(interactions), axis=0) <= limit
        factor = mx.where(ordinary, float(self.width), 1.0)
        high = interactions * (factor / self.width)
        padding = self.width - interactions.shape[0]
        if padding:
            high = mx.pad(high, [(0, padding)] + [(0, 0)] * (high.ndim - 1))
        low = mx.zeros_like(high)
        while high.shape[0] > 1:
            summed, error = _two_sum(high[::2], high[1::2])
            high, low = _two_sum(summed, error + (low[::2] + low[1::2]))
        total, correction = high[0], low[0]
        if self.high != 0.0 or self.low != 0.0:
            total, error = _two_sum(total, self.high * factor)
            correction = error + (correction + self.low * factor)
        if self.divisor == 1.0:
            return (total + correction) / factor
        # Correct the quotient before rounding. Each half of a split FP32
        # quotient times the 12-bit divisor is an exact normal product.
        q = total / self.divisor
        split = 4097.0 * q
        q_hi = split - (split - q)
        remainder = (total - q_hi * self.divisor) - (q - q_hi) * self.divisor
        corrected = q + (remainder + correction) / self.divisor
        mean = mx.where(mx.isfinite(split), corrected, (total + correction) / self.divisor)
        return mean / factor
