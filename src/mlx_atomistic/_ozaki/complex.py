"""Real contractions and exact signed alignment for four-product complex GEMM."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Product:
    """Signed dot integers with independent row and column binary units."""

    values: np.ndarray
    rows: tuple[int, ...]
    columns: tuple[int, ...]

    def entry(self, i: int, j: int) -> tuple[int, int]:
        """Return an exact integer times a power of two."""
        return int(self.values[i, j]), self.rows[i] + self.columns[j]


def combine(first: Product, second: Product | None = None, sign: int = 1) -> np.ndarray:
    """Align and add or subtract integer products before one binary64 rounding."""
    from .reference import round_binary64

    if sign not in (-1, 1):
        raise ValueError("The second term must have sign +1 or -1")
    if second is not None and second.values.shape != first.values.shape:
        raise ValueError("Product shapes disagree")
    result = np.empty(first.values.shape, dtype=np.float64)
    for i, j in np.ndindex(result.shape):
        x, power = first.entry(i, j)
        if second is not None:
            y, other = second.entry(i, j)
            common = min(power, other)
            x = (x << (power - common)) + sign * (y << (other - common))
            power = common
        result[i, j] = round_binary64(x, power)
    return result


def contractions[T](ar: T, br: T, ai: T, bi: T) -> tuple[tuple[T, T], ...]:
    """Order the two real terms before the two imaginary terms."""
    return ((ar, br), (ai, bi), (ar, bi), (ai, br))
