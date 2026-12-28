"""Sum energy terms whose multi-million subtotals nearly cancel."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

_SCALE = 2.0**20
# Ten sums of this size stay inside the signed 64-bit range after scaling.
_LIMIT = 2.0**38
_BLOCK = 32
_BLOCK_THRESHOLD = 2**18


@dataclass(frozen=True)
class EnergySum:
    """A scalar energy that loses less to rounding than one FP32 running total.

    In PME the direct-space and exclusion subtotals grow to millions of kJ/mol, where one
    FP32 step is 0.5. Each value is split into an integer multiple of ``2**-20`` and a
    remainder. While ``in_range`` holds, adding the integers is exact and independent of
    the order, so large subtotals can cancel before the total is converted to FP32.

    The total itself is not exact. The input values, the block sums of long arrays, the
    sum of the remainders and the final conversion are all rounded in FP32.
    """

    plain: mx.array
    units: mx.array
    rest: mx.array
    in_range: mx.array

    @classmethod
    def of(cls, values: mx.array | EnergySum) -> EnergySum:
        """Sum an array, in short FP32 blocks if it is long, or return an existing sum."""

        if isinstance(values, EnergySum):
            return values
        if values.size == 0:
            values = mx.zeros((1,), dtype=values.dtype)
        plain = mx.sum(values)
        parts = mx.reshape(mx.stop_gradient(values), (-1,))
        if parts.size > _BLOCK_THRESHOLD:
            # Pair lists hold millions of values. FP32 blocks keep the scratch small. Each
            # block total is rounded, but at a much smaller size than one running total.
            whole = parts.size // _BLOCK * _BLOCK
            blocks = mx.sum(mx.reshape(parts[:whole], (-1, _BLOCK)), axis=1)
            parts = mx.concatenate((blocks, parts[whole:]))
        in_range = mx.max(mx.abs(parts)) * parts.size < _LIMIT
        parts = mx.where(in_range, parts, 0.0)
        units = mx.round(parts * _SCALE)
        return cls(
            plain=plain,
            units=mx.sum(units.astype(mx.int64)),
            rest=mx.sum(parts - units / _SCALE),
            in_range=in_range,
        )

    def __add__(self, other: EnergySum) -> EnergySum:
        return EnergySum(
            plain=self.plain + other.plain,
            units=self.units + other.units,
            rest=self.rest + other.rest,
            in_range=mx.logical_and(self.in_range, other.in_range),
        )

    def value(self) -> mx.array:
        """Convert the total to the input precision and return a scalar.

        Converting the integers and adding the remainder can each round. Gradients follow
        the ordinary sum. Values outside the integer range, for example from overlapping
        atoms, return the ordinary sum too, including infinity and NaN.
        """

        exact = mx.stop_gradient(self.units.astype(self.plain.dtype) / _SCALE + self.rest)
        # This difference is zero and carries the gradient. Adding ``exact - plain`` to
        # ``plain`` would round a small total away. NaN inputs still give NaN here.
        gradient = self.plain - mx.stop_gradient(self.plain)
        return mx.where(self.in_range, exact + gradient, self.plain)
