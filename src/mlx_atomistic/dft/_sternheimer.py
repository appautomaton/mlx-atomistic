"""Projected static orbital response in the compact plane-wave basis."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft._periodic_hamiltonian import PeriodicKohnShamOperator
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.grids import RealSpaceGrid
from mlx_atomistic.dft.potentials import hartree_potential


def _induced_potential(grid: RealSpaceGrid, density: mx.array, change: np.ndarray) -> np.ndarray:
    """Differentiate the same discretized PBE potential used by the ground state."""
    xc = ProductionPBEExchangeCorrelation()

    def potential(rho):
        return xc.evaluate(rho, grid).potential

    tangent = mx.array(change, dtype=mx.float32)
    _, (delta_xc,) = mx.jvp(potential, [density], [tangent])
    induced = np.asarray(hartree_potential(tangent, grid) + delta_xc, dtype=np.float64)
    if not np.isfinite(induced).all():
        raise RuntimeError("nonfinite induced Hartree or PBE potential")
    return induced


@dataclass(frozen=True)
class _OccupiedBlock:
    """One k point, with orthonormal occupied states in rows."""

    operator: PeriodicKohnShamOperator
    energies: np.ndarray
    occupied: np.ndarray
    real: np.ndarray
    weight: float

    def project(self, x: np.ndarray) -> np.ndarray:
        return x - (x @ self.occupied.conj().T) @ self.occupied

    def apply(self, x: np.ndarray) -> np.ndarray:
        state = self.operator.basis._state_from_compact(mx.array(x, dtype=mx.complex64))
        return np.asarray(self.operator._apply_compact(state).values, dtype=np.complex128)

    def local_action(self, potential: np.ndarray) -> np.ndarray:
        basis = self.operator.basis
        # Remove a constant exactly even when its mean rounds differently.
        shifted = potential - potential.flat[0]
        product = self.real * (shifted - shifted.mean())
        compact = basis._from_real_compact(mx.array(product, dtype=mx.complex64))
        return np.asarray(compact.values, dtype=np.complex128)

    def density_change(self, x: np.ndarray) -> np.ndarray:
        basis = self.operator.basis
        state = basis._state_from_compact(mx.array(x, dtype=mx.complex64))
        delta = np.asarray(basis._to_real_compact(state), dtype=np.complex128)
        # Two electrons per band and both terms of d(psi* psi).
        return 4.0 * self.weight * (self.real.conj() * delta).real.sum(axis=0)


def _dot(left: list[np.ndarray], right: list[np.ndarray], blocks: list[_OccupiedBlock]) -> float:
    # The screened operator is real-linear. The weighted real inner product
    # preserves symmetry when explicit k points carry different weights.
    return sum(
        b.weight * float(np.vdot(x, y).real) for x, y, b in zip(left, right, blocks, strict=True)
    )


def _density_response(blocks: list[_OccupiedBlock], x: list[np.ndarray]) -> np.ndarray:
    change = np.zeros(blocks[0].operator.basis.grid.shape)
    for b, dx in zip(blocks, x, strict=True):
        change += b.density_change(dx)
    return change


def _solve(
    blocks: list[_OccupiedBlock],
    rhs: list[np.ndarray],
    *,
    density: mx.array,
    screened: bool,
    tolerance: float,
    max_iterations: int,
    check_pressure: Callable[[], None],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, int, float]:
    """Solve the coupled projected equations by preconditioned conjugate gradients."""
    grid = blocks[0].operator.basis.grid
    scales = [
        1.0 / (1.0 + np.asarray(b.operator.basis.active_kinetic_energies, dtype=float))
        for b in blocks
    ]

    def action(x):
        induced = None
        if screened:
            induced = _induced_potential(grid, density, _density_response(blocks, x))
        values = []
        for b, dx in zip(blocks, x, strict=True):
            check_pressure()
            value = b.apply(dx) - b.energies[:, None] * dx
            if induced is not None:
                value += b.local_action(induced)
            values.append(b.project(value))
        return values

    def precondition(residual):
        return [b.project(r * scale) for r, scale, b in zip(residual, scales, blocks, strict=True)]

    norm2 = _dot(rhs, rhs, blocks)
    if not np.isfinite(norm2):
        raise RuntimeError("nonfinite Sternheimer right-hand side")
    solution = [np.zeros_like(b.occupied) for b in blocks]
    if norm2 == 0.0:
        return solution, np.zeros(grid.shape), np.zeros(grid.shape), 0, 0.0

    # Recheck the full equation before accepting. Mixed precision can
    # separate the recursively updated residual from the true one.
    residual = rhs
    direction = precondition(residual)
    rz = _dot(residual, direction, blocks)
    for step in range(1, max_iterations + 1):
        applied = action(direction)
        curvature = _dot(direction, applied, blocks)
        if not np.isfinite(curvature) or curvature <= 0.0 or rz <= 0.0:
            raise RuntimeError("nonpositive or invalid curvature in the projected response")
        alpha = rz / curvature
        solution = [
            b.project(x + alpha * p) for b, x, p in zip(blocks, solution, direction, strict=True)
        ]
        residual = [r - alpha * v for r, v in zip(residual, applied, strict=True)]
        if _dot(residual, residual, blocks) <= norm2 * tolerance**2 or step == max_iterations:
            residual = [r - v for r, v in zip(rhs, action(solution), strict=True)]
            error = float(np.sqrt(_dot(residual, residual, blocks) / norm2))
            if error <= tolerance:
                delta = _density_response(blocks, solution)
                field = (
                    _induced_potential(grid, density, delta) if screened else np.zeros(grid.shape)
                )
                return solution, delta, field, step, error
            if step == max_iterations:
                raise RuntimeError(f"response did not converge, relative residual {error:.6g}")
            direction = precondition(residual)
            rz = _dot(residual, direction, blocks)
            continue
        z = precondition(residual)
        new_rz = _dot(residual, z, blocks)
        direction = [v + (new_rz / rz) * p for v, p in zip(z, direction, strict=True)]
        rz = new_rz
    raise RuntimeError("missing response iteration")
