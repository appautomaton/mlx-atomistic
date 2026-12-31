"""Real spherical harmonics as polynomials, and the couplings that follow from them.

Harmonics are stored as coefficients of monomials in ``x``, ``y`` and ``z``. Products and
integrals over the sphere are then exact sums, so no Wigner code is needed.
"""

from __future__ import annotations

import math

import numpy as np

# Larger entries of a normalized coupling are real. Smaller ones are rounding of a zero.
_COUPLING_ZERO = 1e-12


def harmonic_tables(max_degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand real spherical harmonics and their gradients in monomials.

    The harmonics are solid harmonics scaled so that the squares of one degree sum to one on
    the unit sphere. Orders run from ``-l`` to ``l``. Degree 1 is ``(y, z, -x)``.

    Args:
        max_degree: Largest degree ``L``.

    Returns:
        Exponents of ``x``, ``y`` and ``z`` for each of ``M`` monomials with shape ``(M, 3)``,
        harmonic coefficients with shape ``(M, (L + 1)**2)``, and gradient coefficients with
        shape ``(M, 3, (L + 1)**2)``.
    """

    exponents = [
        (a, b, total - a - b)
        for total in range(max_degree + 1)
        for a in range(total, -1, -1)
        for b in range(total - a, -1, -1)
    ]
    row = {powers: index for index, powers in enumerate(exponents)}
    values = np.zeros((len(exponents), (max_degree + 1) ** 2))
    for degree in range(max_degree + 1):
        center = degree * (degree + 1)
        for order in range(degree + 1):
            # Terms are (-(x + iy) / 2)^p ((x - iy) / 2)^q z^s with p - q = order.
            total = np.zeros(len(exponents), dtype=np.complex128)
            norm = math.sqrt(math.factorial(degree + order) * math.factorial(degree - order))
            for q in range((degree - order) // 2 + 1):
                p, s = q + order, degree - order - 2 * q
                scale = norm * (-0.5) ** p * 0.5**q
                scale /= math.factorial(p) * math.factorial(q) * math.factorial(s)
                for i in range(p + 1):
                    for j in range(q + 1):
                        power = (p + q - i - j, i + j, s)
                        phase = 1j**i * (-1j) ** j
                        total[row[power]] += scale * math.comb(p, i) * math.comb(q, j) * phase
            if order == 0:
                values[:, center] = total.real
            else:
                values[:, center + order] = math.sqrt(2.0) * total.real
                values[:, center - order] = -math.sqrt(2.0) * total.imag
    gradients = np.zeros((len(exponents), 3, values.shape[1]))
    for index, powers in enumerate(exponents):
        for axis in range(3):
            if powers[axis]:
                lower = list(powers)
                lower[axis] -= 1
                gradients[row[tuple(lower)], axis] += powers[axis] * values[index]
    return np.array(exponents), values, gradients


def degree_slice(degree: int) -> slice:
    """Return the packed positions of all orders of one degree."""

    return slice(degree * degree, (degree + 1) ** 2)


def sphere_average(powers: np.ndarray) -> float:
    """Return the mean of ``x^a y^b z^c`` over the unit sphere."""

    if any(power % 2 for power in powers):
        return 0.0
    odd = [math.prod(range(1, int(power), 2)) for power in powers]
    return math.prod(odd) / math.prod(range(1, int(sum(powers)) + 2, 2))


def coupling(first: int, second: int, third: int) -> np.ndarray:
    """Couple three densities of the given degrees to an invariant.

    The tensor is the integral of three harmonics, scaled to unit Frobenius norm. It is the
    only invariant coupling of the three degrees, and it exists when their sum is even and
    they satisfy the triangle rule.

    Args:
        first: First degree.
        second: Second degree.
        third: Third degree.

    Returns:
        Array of shape ``(2 first + 1, 2 second + 1, 2 third + 1)``.

    Raises:
        ValueError: If the integral is zero for all orders.
    """

    degrees = (first, second, third)
    if sum(degrees) % 2 or 2 * max(degrees) > sum(degrees):
        raise ValueError(f"degrees {degrees} have no even invariant coupling")
    exponents, values, _ = harmonic_tables(max(degrees))
    averages = np.array(
        [[[sphere_average(a + b + c) for c in exponents] for b in exponents] for a in exponents]
    )
    blocks = [values[:, degree_slice(degree)] for degree in degrees]
    tensor = np.einsum("abc,ai,bj,ck->ijk", averages, *blocks)
    tensor /= np.linalg.norm(tensor)
    tensor[np.abs(tensor) < _COUPLING_ZERO] = 0.0
    return tensor
