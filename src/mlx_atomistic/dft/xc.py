"""Exchange-correlation functionals for the spin-unpolarized DFT prototype."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi
from typing import Protocol

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft.grids import RealSpaceGrid

_DEKKER_SPLIT_F32 = 4097.0
_DEKKER_SAFE_MAX_F32 = 1e16
_DEKKER_SAFE_MIN_PROD_F32 = 1e-30


def _df_two_sum(a: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _df_two_prod(a: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
    p = a * b
    split = mx.array(_DEKKER_SPLIT_F32, dtype=mx.float32)
    ca = split * a
    a1 = ca - (ca - a)
    a2 = a - a1
    cb = split * b
    b1 = cb - (cb - b)
    b2 = b - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2
    return p, e


def _df_add(
    a_hi: mx.array, a_lo: mx.array, b_hi: mx.array, b_lo: mx.array
) -> tuple[mx.array, mx.array]:
    s_hi, s_lo = _df_two_sum(a_hi, b_hi)
    t_hi, t_lo = _df_two_sum(a_lo, b_lo)
    s_lo = s_lo + t_hi
    s_hi, s_lo = _df_two_sum(s_hi, s_lo)
    s_lo = s_lo + t_lo
    return _df_two_sum(s_hi, s_lo)


def _df_reduce_pair(hi: mx.array, lo: mx.array) -> tuple[mx.array, mx.array]:
    """Build the compensated reduction tree without synchronizing the device."""
    hi_1d = hi.reshape(-1)
    lo_1d = lo.reshape(-1)
    n = hi_1d.shape[0]
    while n > 1:
        half = n // 2
        s_hi, s_lo = _df_add(
            hi_1d[:half], lo_1d[:half], hi_1d[half : 2 * half], lo_1d[half : 2 * half]
        )
        if n % 2 == 1:
            hi_1d = mx.concatenate([s_hi, hi_1d[-1:]], axis=0)
            lo_1d = mx.concatenate([s_lo, lo_1d[-1:]], axis=0)
        else:
            hi_1d, lo_1d = s_hi, s_lo
        n = hi_1d.shape[0]
    return hi_1d, lo_1d


def _grid_reduction_leaves(
    left: mx.array, right: mx.array | None
) -> tuple[mx.array, ...] | None:
    """Return lazy scalars, an empty tuple for zero elements or None for a host reduction."""
    if not isinstance(left, mx.array) or left.dtype != mx.float32:
        return None
    if right is None:
        return _df_reduce_pair(left, mx.zeros_like(left)) if left.size else ()
    if not isinstance(right, mx.array) or right.dtype != mx.float32:
        return None
    if left.size != right.size:
        raise ValueError(f"grid dot requires matching sizes, got {left.size} and {right.size}")
    if not left.size:
        return ()
    a, b = left.reshape(-1), right.reshape(-1)
    hi, lo = _df_reduce_pair(*_df_two_prod(a, b))
    return hi, lo, mx.max(mx.abs(a)), mx.max(mx.abs(b))


def _safe_grid_product(l_max: float, r_max: float) -> bool:
    return (
        np.isfinite(l_max)
        and np.isfinite(r_max)
        and (
            l_max == 0.0
            or r_max == 0.0
            or (
                l_max <= _DEKKER_SAFE_MAX_F32
                and r_max <= _DEKKER_SAFE_MAX_F32
                and (l_max * r_max) >= _DEKKER_SAFE_MIN_PROD_F32
            )
        )
    )


def _float64_grid_reductions(
    dv: float, *terms: tuple[mx.array, mx.array | None]
) -> tuple[float, ...]:
    """Integrate independent fields or products with one shared MLX evaluation.

    Each pair represents a dot product, or a plain integral if the second
    operand is None. Only the term that fails its range check falls back.
    """
    leaves = tuple(_grid_reduction_leaves(*term) for term in terms)
    pending = [array for group in leaves if group for array in group]
    if pending:
        mx.eval(*pending)
    values = []
    for (left, right), group in zip(terms, leaves, strict=True):
        if group is not None:
            if not group:
                values.append(0.0)
                continue
            hi, lo, *bounds = group
            total = float(hi.item()) + float(lo.item())
            if np.isfinite(total) and (
                not bounds or _safe_grid_product(float(bounds[0].item()), float(bounds[1].item()))
            ):
                values.append(total * float(dv))
                continue
        left_np = np.asarray(left, dtype=np.float64)
        if right is None:
            total = np.sum(left_np, dtype=np.float64)
        else:
            total = np.dot(left_np.ravel(), np.asarray(right, dtype=np.float64).ravel())
        values.append(float(total * float(dv)))
    return tuple(values)


def _float64_grid_integral(field: mx.array, dv: float) -> float:
    """Integrate a real-space grid field with double-float accuracy on device."""

    return _float64_grid_reductions(dv, (field, None))[0]


def _float64_grid_dot(left: mx.array, right: mx.array, dv: float) -> float:
    """Integrate the pointwise product of two grid fields with double-float accuracy."""

    return _float64_grid_reductions(dv, (left, right))[0]


def _float64_scaled_diff_norm(
    target: mx.array,
    scale: float,
    current: mx.array,
    dv: float,
) -> float:
    """Compute ``sqrt(sum((target * scale - current)^2) * dv)`` in double-float on device."""

    scale_f64 = float(scale)
    if (
        isinstance(target, mx.array)
        and isinstance(current, mx.array)
        and target.dtype == mx.float32
        and current.dtype == mx.float32
        and np.isfinite(scale_f64)
    ):
        t_flat = target.reshape(-1)
        c_flat = current.reshape(-1)
        if t_flat.shape != c_flat.shape:
            msg = (
                "scaled diff norm requires matching sizes, "
                f"got {t_flat.shape[0]} and {c_flat.shape[0]}"
            )
            raise ValueError(msg)
        if t_flat.shape[0] == 0:
            return 0.0
        s_hi = float(np.float32(scale_f64))
        s_lo = float(np.float32(scale_f64 - s_hi))
        s_hi_mx = mx.array(s_hi, dtype=mx.float32)
        s_lo_mx = mx.array(s_lo, dtype=mx.float32)
        p_hi, p_lo = _df_two_prod(t_flat, s_hi_mx)
        t_hi, t_lo = _df_two_sum(p_hi, p_lo + t_flat * s_lo_mx)
        d_hi, d_lo = _df_add(t_hi, t_lo, -c_flat, mx.zeros_like(c_flat))
        max_d_mx = mx.max(mx.abs(d_hi))
        max_t_mx = mx.max(mx.abs(t_flat))
        sq_p_hi, sq_p_lo = _df_two_prod(d_hi, d_hi)
        sq_hi, sq_lo = _df_two_sum(sq_p_hi, sq_p_lo + 2.0 * d_hi * d_lo)
        hi_1d = sq_hi
        lo_1d = sq_lo
        n = hi_1d.shape[0]
        while n > 1:
            half = n // 2
            r_hi, r_lo = _df_add(
                hi_1d[:half], lo_1d[:half], hi_1d[half : 2 * half], lo_1d[half : 2 * half]
            )
            if n % 2 == 1:
                hi_1d = mx.concatenate([r_hi, hi_1d[-1:]], axis=0)
                lo_1d = mx.concatenate([r_lo, lo_1d[-1:]], axis=0)
            else:
                hi_1d, lo_1d = r_hi, r_lo
            n = hi_1d.shape[0]
        mx.eval(max_d_mx, max_t_mx, hi_1d, lo_1d)
        max_d = float(max_d_mx.item())
        max_t = float(max_t_mx.item())
        total_sq = float(hi_1d[0].item()) + float(lo_1d[0].item())
        if (
            np.isfinite(max_d)
            and np.isfinite(max_t)
            and np.isfinite(total_sq)
            and total_sq >= 0.0
            and max_t <= _DEKKER_SAFE_MAX_F32
            and abs(s_hi) <= _DEKKER_SAFE_MAX_F32
            and (
                max_d == 0.0
                or (
                    max_d <= _DEKKER_SAFE_MAX_F32
                    and (max_d * max_d) >= _DEKKER_SAFE_MIN_PROD_F32
                )
            )
        ):
            return float(np.sqrt(total_sq * float(dv)))
    delta_np = np.asarray(target, dtype=np.float64) * scale_f64 - np.asarray(
        current, dtype=np.float64
    )
    return float(np.sqrt(np.sum(delta_np * delta_np, dtype=np.float64) * float(dv)))


@dataclass(frozen=True)
class XCResult:
    """Exchange-correlation energy density, total energy, and potential."""

    name: str
    energy_density: mx.array
    potential: mx.array
    total_energy: mx.array
    _dv: float = field(default=1.0, repr=False, compare=False)

    def total_energy_float64(self, dv: float | None = None) -> float:
        """Return the integrated exchange-correlation energy reduced in float64.

        Args:
            dv: Optional grid volume element in bohr cubed. Defaults to the
                volume element recorded when this result was evaluated.

        Returns:
            Integrated exchange-correlation energy in Hartree.
        """

        volume_element = self._dv if dv is None else float(dv)
        return _float64_grid_integral(self.energy_density, volume_element)


class ExchangeCorrelationFunctional(Protocol):
    """Protocol for local exchange-correlation functionals."""

    name: str

    def evaluate(
        self,
        density: mx.array,
        grid: RealSpaceGrid | None = None,
        *,
        density_floor: float = 1e-12,
    ) -> XCResult:
        """Evaluate energy density, total energy, and potential for ``ρ``."""


@dataclass(frozen=True)
class DiracExchange:
    """Unpolarized Dirac LDA exchange."""

    name: str = "dirac-exchange"

    def evaluate(
        self,
        density: mx.array,
        grid: RealSpaceGrid | None = None,
        *,
        density_floor: float = 1e-12,
    ) -> XCResult:
        """Evaluate the Dirac LDA exchange energy density, potential, and total energy.

        Args:
            density: Electron density ``rho`` sampled on the grid.
            grid: Real-space grid providing the integration weight ``dv``; ``None``
                uses unit weight. Defaults to ``None``.
            density_floor: Lower clamp applied to the density for numerical stability.
                Defaults to ``1e-12``.

        Returns:
            An `XCResult` with the energy density, potential, and total energy.
        """

        rho = mx.maximum(mx.array(density), density_floor)
        coefficient = (3.0 / pi) ** (1.0 / 3.0)
        potential = -coefficient * rho ** (1.0 / 3.0)
        energy_density = -0.75 * coefficient * rho ** (4.0 / 3.0)
        dv = 1.0 if grid is None else grid.dv
        return XCResult(
            name=self.name,
            energy_density=energy_density,
            potential=potential,
            total_energy=mx.sum(energy_density) * dv,
            _dv=dv,
        )


@dataclass(frozen=True)
class LDACorrelationPZ81:
    """Perdew-Zunger 1981 unpolarized LDA correlation parameterization."""

    name: str = "lda-correlation-pz81"
    a: float = 0.0311
    b: float = -0.048
    c: float = 0.0020
    d: float = -0.0116
    gamma: float = -0.1423
    beta1: float = 1.0529
    beta2: float = 0.3334

    def evaluate(
        self,
        density: mx.array,
        grid: RealSpaceGrid | None = None,
        *,
        density_floor: float = 1e-12,
    ) -> XCResult:
        """Evaluate the PZ81 LDA correlation energy density, potential, and total energy.

        Args:
            density: Electron density ``rho`` sampled on the grid.
            grid: Real-space grid providing the integration weight ``dv``; ``None``
                uses unit weight. Defaults to ``None``.
            density_floor: Lower clamp applied to the density for numerical stability.
                Defaults to ``1e-12``.

        Returns:
            An `XCResult` with the energy density, potential, and total energy.
        """

        rho = mx.maximum(mx.array(density), density_floor)
        rs = (3.0 / (4.0 * pi * rho)) ** (1.0 / 3.0)
        sqrt_rs = mx.sqrt(rs)

        high_density_energy = (
            self.a * mx.log(rs) + self.b + self.c * rs * mx.log(rs) + self.d * rs
        )
        high_density_derivative = self.a / rs + self.c * mx.log(rs) + self.c + self.d

        denominator = 1.0 + self.beta1 * sqrt_rs + self.beta2 * rs
        low_density_energy = self.gamma / denominator
        low_density_derivative = (
            -self.gamma * (0.5 * self.beta1 / sqrt_rs + self.beta2) / (denominator**2)
        )

        correlation_per_particle = mx.where(rs < 1.0, high_density_energy, low_density_energy)
        derivative_rs = mx.where(rs < 1.0, high_density_derivative, low_density_derivative)
        potential = correlation_per_particle - (rs / 3.0) * derivative_rs
        energy_density = rho * correlation_per_particle
        dv = 1.0 if grid is None else grid.dv
        return XCResult(
            name=self.name,
            energy_density=energy_density,
            potential=potential,
            total_energy=mx.sum(energy_density) * dv,
            _dv=dv,
        )


@dataclass(frozen=True)
class LDACorrelationPW92:
    """Perdew-Wang 1992 unpolarized LDA correlation parameterization."""

    name: str = "lda-correlation-pw92"
    a: float = 0.0310907
    alpha1: float = 0.21370
    beta1: float = 7.5957
    beta2: float = 3.5876
    beta3: float = 1.6382
    beta4: float = 0.49294

    def correlation_per_particle(
        self,
        density: mx.array,
        *,
        density_floor: float = 1e-12,
    ) -> mx.array:
        """Return the PW92 correlation energy per electron.

        Args:
            density: Electron density ``rho``.
            density_floor: Lower density clamp. Defaults to ``1e-12``.

        Returns:
            Correlation energy per electron in Hartree.
        """

        rho = mx.maximum(mx.array(density), density_floor)
        rs = (3.0 / (4.0 * pi * rho)) ** (1.0 / 3.0)
        denominator = 2.0 * self.a * (
            self.beta1 * mx.sqrt(rs)
            + self.beta2 * rs
            + self.beta3 * rs ** 1.5
            + self.beta4 * rs * rs
        )
        return -2.0 * self.a * (1.0 + self.alpha1 * rs) * mx.log1p(1.0 / denominator)

    def evaluate(
        self,
        density: mx.array,
        grid: RealSpaceGrid | None = None,
        *,
        density_floor: float = 1e-12,
    ) -> XCResult:
        """Evaluate PW92 energy density, potential, and total energy.

        Args:
            density: Electron density ``rho`` sampled on the grid.
            grid: Real-space grid providing integration weight; ``None`` uses
                unit weight. Defaults to ``None``.
            density_floor: Lower density clamp. Defaults to ``1e-12``.

        Returns:
            PW92 correlation energy density, potential, and total energy.
        """

        rho = mx.maximum(mx.array(density), density_floor)
        dv = 1.0 if grid is None else grid.dv

        def total_energy(field: mx.array) -> mx.array:
            safe = mx.maximum(field, density_floor)
            return mx.sum(safe * self.correlation_per_particle(safe)) * dv

        energy_density = rho * self.correlation_per_particle(rho)
        potential = mx.grad(total_energy)(rho) / dv
        return XCResult(
            name=self.name,
            energy_density=energy_density,
            potential=potential,
            total_energy=mx.sum(energy_density) * dv,
            _dv=dv,
        )


@dataclass(frozen=True)
class LDAExchangeCorrelation:
    """Combined Dirac exchange plus PZ81 LDA correlation."""

    exchange: ExchangeCorrelationFunctional = field(default_factory=DiracExchange)
    correlation: ExchangeCorrelationFunctional = field(default_factory=LDACorrelationPZ81)
    name: str = "lda-xc-pz81"

    def evaluate(
        self,
        density: mx.array,
        grid: RealSpaceGrid | None = None,
        *,
        density_floor: float = 1e-12,
    ) -> XCResult:
        """Evaluate the combined LDA exchange-correlation (Dirac + PZ81).

        Args:
            density: Electron density ``rho`` sampled on the grid.
            grid: Real-space grid providing the integration weight ``dv``; ``None``
                uses unit weight. Defaults to ``None``.
            density_floor: Lower clamp applied to the density for numerical stability.
                Defaults to ``1e-12``.

        Returns:
            An `XCResult` with the energy density, potential, and total energy.
        """

        exchange = self.exchange.evaluate(density, grid, density_floor=density_floor)
        correlation = self.correlation.evaluate(density, grid, density_floor=density_floor)
        energy_density = exchange.energy_density + correlation.energy_density
        potential = exchange.potential + correlation.potential
        dv = 1.0 if grid is None else grid.dv
        return XCResult(
            name=self.name,
            energy_density=energy_density,
            potential=potential,
            total_energy=mx.sum(energy_density) * dv,
            _dv=dv,
        )
