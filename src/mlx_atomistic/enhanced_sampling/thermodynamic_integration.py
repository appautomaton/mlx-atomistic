"""Gauss-Legendre integration of mean energy derivatives along one coupling path."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mlx_atomistic.enhanced_sampling._mbar_helpers import _validate_real_scalar

__all__ = ["ThermodynamicIntegrationResult", "integrate_mean_derivatives"]

_MIN_NODES = 2
_MAX_NODES = 32
# Less than a fifth of the smallest gap in the largest rule, so a node within the
# tolerance can belong to one place only.
_MAX_NODE_TOLERANCE = 1e-3


@dataclass(frozen=True)
class ThermodynamicIntegrationResult:
    """Free energy change along one path, in the units of the supplied derivatives.

    Attributes:
        free_energy_difference: Value at the end of the path minus the value at its start.
        standard_error: Sampling error of the difference for independent windows, or
            ``None`` if the error of any window is unknown.
        coefficients: Signed factor of each window in the sum, in the order of the path.
            They sum to +1 for a path from 0 to 1 and to -1 for a path from 1 to 0.
    """

    free_energy_difference: float
    standard_error: float | None
    coefficients: tuple[float, ...]


def _check_vector(values: object, *, name: str, count: int | None = None) -> None:
    if not isinstance(values, (Sequence, np.ndarray)) or getattr(values, "ndim", 1) != 1:
        msg = f"{name} must be a one-dimensional sequence with one value for each window"
        raise ValueError(msg)
    if count is None and not _MIN_NODES <= len(values) <= _MAX_NODES:
        msg = f"{name} must have between {_MIN_NODES} and {_MAX_NODES} values, got {len(values)}"
        raise ValueError(msg)
    if count is not None and len(values) != count:
        msg = f"{name} must have one value for each of the {count} nodes, got {len(values)}"
        raise ValueError(msg)


def integrate_mean_derivatives(
    nodes: Sequence[float] | np.ndarray,
    mean_derivatives: Sequence[float] | np.ndarray,
    *,
    start: float,
    end: float,
    standard_errors: Sequence[float | None] | np.ndarray | None = None,
    node_tolerance: float = 1e-12,
) -> ThermodynamicIntegrationResult:
    """Integrate mean derivatives over one coordinate from ``start`` to ``end``.

    The windows must be the complete set of Gauss-Legendre nodes for their number,
    in the order of the path. For ``n`` windows from 0 to 1 the nodes are
    ``0.5 * (1 + x)`` with ``x`` from ``numpy.polynomial.legendre.leggauss(n)``.
    A path from 1 to 0 has the same nodes in the opposite order. Other sets are
    refused, and no other rule is tried.

    Each derivative is taken with respect to the coordinate that ``nodes`` holds, also
    on a path from 1 to 0. The sign of the result follows from ``start`` and ``end``.
    The derivatives from ``evaluate_alchemical_derivatives`` are reduced, so their
    means give a reduced free energy.

    The standard error assumes that the windows were sampled independently. It is the
    caller's statement and is not checked. It covers the errors of the means only. The
    error of the quadrature itself, for a derivative that varies quickly between the
    nodes, is not included or estimated.

    Args:
        nodes: Coordinate of each window, from 2 to 32 values.
        mean_derivatives: Mean derivative of the energy at each window.
        start: Coordinate at the start of the path, 0 or 1.
        end: Coordinate at the end of the path, the other one of 0 and 1.
        standard_errors: Standard error of each mean. ``None`` for all windows or for
            one of them makes the error of the result unavailable.
        node_tolerance: Largest accepted distance of a window from its exact node. Raise
            it only for coordinates that were rounded before the run, up to 1e-3. The
            weights stay those of the exact nodes.

    Returns:
        The difference, its standard error and the coefficient of each window.

    Raises:
        ValueError: If the path, the nodes or the values are not as described.
    """
    first = _validate_real_scalar(start, name="start")
    last = _validate_real_scalar(end, name="end")
    if (first, last) not in ((0.0, 1.0), (1.0, 0.0)):
        msg = f"the path must run from 0 to 1 or from 1 to 0, got {first:g} to {last:g}"
        raise ValueError(msg)
    tolerance = _validate_real_scalar(node_tolerance, name="node_tolerance")
    if not 0.0 <= tolerance <= _MAX_NODE_TOLERANCE:
        msg = f"node_tolerance must be between 0 and {_MAX_NODE_TOLERANCE:g}"
        raise ValueError(msg)
    _check_vector(nodes, name="nodes")
    count = len(nodes)
    _check_vector(mean_derivatives, name="mean_derivatives", count=count)
    if standard_errors is not None:
        _check_vector(standard_errors, name="standard_errors", count=count)

    points, weights = np.polynomial.legendre.leggauss(count)
    direction = last - first
    expected = 0.5 * (1.0 + direction * points)
    for index, (value, exact) in enumerate(zip(nodes, expected, strict=True)):
        node = _validate_real_scalar(value, name=f"nodes[{index}]")
        if abs(node - exact) > tolerance:
            msg = (
                f"nodes[{index}] is {node:.12g}, but on the path from {first:g} to {last:g} it "
                f"belongs at {exact:.12g}, a distance of {abs(node - exact):.3g}. The {count} "
                "windows must be a complete Gauss-Legendre set in the order of the path"
            )
            raise ValueError(msg)

    coefficients = tuple(float(0.5 * direction * weight) for weight in weights)
    slopes = [
        _validate_real_scalar(value, name=f"mean_derivatives[{index}]")
        for index, value in enumerate(mean_derivatives)
    ]
    return ThermodynamicIntegrationResult(
        free_energy_difference=math.fsum(
            factor * slope for factor, slope in zip(coefficients, slopes, strict=True)
        ),
        standard_error=_combine_independent_errors(coefficients, standard_errors),
        coefficients=coefficients,
    )


def _combine_independent_errors(
    coefficients: tuple[float, ...],
    standard_errors: Sequence[float | None] | np.ndarray | None,
) -> float | None:
    if standard_errors is None:
        return None
    terms = []
    for index, (factor, value) in enumerate(zip(coefficients, standard_errors, strict=True)):
        if value is None:
            continue
        error = _validate_real_scalar(value, name=f"standard_errors[{index}]")
        if error < 0.0:
            msg = f"standard_errors[{index}] must not be negative"
            raise ValueError(msg)
        terms.append(factor * error)
    return math.hypot(*terms) if len(terms) == len(coefficients) else None
