"""Spin-polarized PBE exchange-correlation for periodic DFT."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi

import mlx.core as mx

from mlx_atomistic.dft.gga import (
    _BETA,
    _GAMMA,
    _pbe_exchange_energy_density,
)
from mlx_atomistic.dft.grids import RealSpaceGrid
from mlx_atomistic.dft.potentials import _cached_reciprocal_data
from mlx_atomistic.dft.xc import _float64_grid_integral

_PW92_UNPOLARIZED = (0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
_PW92_POLARIZED = (0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
_PW92_SPIN_STIFFNESS = (0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
_SPIN_INTERPOLATION_SECOND_DERIVATIVE = (8.0 / 9.0) / (2.0 ** (4.0 / 3.0) - 2.0)
_FLOAT32_SPIN_DENSITY_FLOOR = 1.0e-7
_PRODUCTION_SPIN_PBE_CONTRACT_ID = "production-spin-pbe-v2"


@dataclass(frozen=True)
class SpinXCResult:
    """Spin-resolved exchange-correlation energy and potentials."""

    name: str
    energy_density: mx.array
    potentials: mx.array
    total_energy: mx.array
    _dv: float = field(default=1.0, repr=False, compare=False)

    @property
    def up_potential(self) -> mx.array:
        """Return the spin-up exchange-correlation potential."""

        return self.potentials[0]

    @property
    def down_potential(self) -> mx.array:
        """Return the spin-down exchange-correlation potential."""

        return self.potentials[1]

    def total_energy_float64(self, dv: float | None = None) -> float:
        """Return the integrated spin exchange-correlation energy in float64.

        Args:
            dv: Optional grid volume element in bohr cubed. Defaults to the
                volume element recorded when this result was evaluated.

        Returns:
            Integrated exchange-correlation energy in Hartree.
        """

        volume_element = self._dv if dv is None else float(dv)
        return _float64_grid_integral(self.energy_density, volume_element)


def _pw92_energy(
    rs: mx.array,
    parameters: tuple[float, float, float, float, float, float],
) -> mx.array:
    a, alpha1, beta1, beta2, beta3, beta4 = parameters
    denominator = 2.0 * a * (
        beta1 * mx.sqrt(rs)
        + beta2 * rs
        + beta3 * rs**1.5
        + beta4 * rs * rs
    )
    return -2.0 * a * (1.0 + alpha1 * rs) * mx.log1p(1.0 / denominator)


def _pw92_spin_correlation_per_particle(
    density: mx.array,
    up_fraction: mx.array,
    down_fraction: mx.array,
    polarization: mx.array,
) -> mx.array:
    rs = (3.0 / (4.0 * pi * density)) ** (1.0 / 3.0)
    unpolarized = _pw92_energy(rs, _PW92_UNPOLARIZED)
    polarized = _pw92_energy(rs, _PW92_POLARIZED)
    stiffness = -_pw92_energy(rs, _PW92_SPIN_STIFFNESS)
    zeta2 = polarization * polarization
    zeta4 = zeta2 * zeta2
    one_minus_zeta4 = up_fraction * down_fraction * (1.0 + zeta2)
    interpolation = (
        up_fraction ** (4.0 / 3.0)
        + down_fraction ** (4.0 / 3.0)
        - 2.0
    ) / (2.0 ** (4.0 / 3.0) - 2.0)
    return (
        unpolarized
        + stiffness
        * interpolation
        * one_minus_zeta4
        / _SPIN_INTERPOLATION_SECOND_DERIVATIVE
        + (polarized - unpolarized) * interpolation * zeta4
    )


def _spin_density_gradients(
    spin_density: mx.array,
    grid: RealSpaceGrid,
) -> mx.array:
    """Return spin-up and spin-down gradients with one batched FFT pair."""

    cached = _cached_reciprocal_data(grid)
    spin_reciprocal = mx.fft.fftn(spin_density, axes=(-3, -2, -1))
    gradient_reciprocal = (
        cached.i_vectors_axis_first[None, ...] * spin_reciprocal[:, None, ...]
    )
    return mx.real(mx.fft.ifftn(gradient_reciprocal, axes=(-3, -2, -1)))


def _spin_pbe_energy_density_from_gradients(
    up: mx.array,
    down: mx.array,
    up_gradient: mx.array,
    down_gradient: mx.array,
) -> mx.array:
    exchange = 0.5 * (
        _pbe_exchange_energy_density(
            2.0 * up,
            4.0 * mx.sum(up_gradient * up_gradient, axis=0),
        )
        + _pbe_exchange_energy_density(
            2.0 * down,
            4.0 * mx.sum(down_gradient * down_gradient, axis=0),
        )
    )

    density = up + down
    # Evaluate 1 + zeta = 2 n_up / n and 1 - zeta = 2 n_down / n directly from
    # the floored channels so a positive dilute minority channel retains its
    # full precision and derivative without a second polarization clip.
    up_fraction = 2.0 * up / density
    down_fraction = 2.0 * down / density
    polarization = (up - down) / density
    phi = 0.5 * (
        up_fraction ** (2.0 / 3.0)
        + down_fraction ** (2.0 / 3.0)
    )
    phi3 = phi**3
    uniform_correlation = _pw92_spin_correlation_per_particle(
        density,
        up_fraction,
        down_fraction,
        polarization,
    )
    total_gradient = up_gradient + down_gradient
    sigma = mx.sum(total_gradient * total_gradient, axis=0)
    kf = (3.0 * pi * pi * density) ** (1.0 / 3.0)
    ks = mx.sqrt(4.0 * kf / pi)
    a = (_BETA / _GAMMA) / mx.expm1(-uniform_correlation / (_GAMMA * phi3))
    # Bound the reduced-gradient ratio z in [0, 1] so reverse-mode float32
    # differentiation never squares a large A * t^2 denominator to infinity.
    numerator = a * sigma
    denominator = 4.0 * phi * phi * ks * ks * density * density + numerator
    z = numerator / denominator
    reduced_gradient_term = z / (a * (1.0 - z + z * z))
    correlation_gradient = _GAMMA * phi3 * mx.log1p(
        (_BETA / _GAMMA) * reduced_gradient_term
    )
    return exchange + density * (uniform_correlation + correlation_gradient)


def _spin_pbe_energy_density(
    spin_density: mx.array,
    grid: RealSpaceGrid,
) -> mx.array:
    gradients = _spin_density_gradients(spin_density, grid)
    return _spin_pbe_energy_density_from_gradients(
        spin_density[0],
        spin_density[1],
        gradients[0],
        gradients[1],
    )


@dataclass(frozen=True)
class ProductionSpinPBEExchangeCorrelation:
    """Collinear spin-PBE with the PW92 uniform-gas baseline."""

    name: str = "spin-pbe-pw92-gga"

    def _energy_density_from_gradients(
        self,
        up: mx.array,
        down: mx.array,
        up_gradient: mx.array,
        down_gradient: mx.array,
    ) -> mx.array:
        return _spin_pbe_energy_density_from_gradients(
            up,
            down,
            up_gradient,
            down_gradient,
        )

    def evaluate(
        self,
        up_density: mx.array,
        down_density: mx.array,
        grid: RealSpaceGrid,
        *,
        density_floor: float = _FLOAT32_SPIN_DENSITY_FLOOR,
    ) -> SpinXCResult:
        """Evaluate spin-PBE energy and both local potentials.

        Args:
            up_density: Spin-up electron density on the real-space grid.
            down_density: Spin-down electron density on the real-space grid.
            grid: Periodic real-space integration grid.
            density_floor: Positive per-channel numerical density floor. The
                default keeps the float32 GGA derivative finite for a
                numerically empty minority channel.

        Returns:
            Spin-resolved PBE energy density, total energy, and potentials.

        Raises:
            ValueError: If density shapes or the floor are invalid.
        """

        up_raw = up_density if isinstance(up_density, mx.array) else mx.array(up_density)
        down_raw = (
            down_density if isinstance(down_density, mx.array) else mx.array(down_density)
        )
        up = mx.real(up_raw).astype(mx.float32)
        down = mx.real(down_raw).astype(mx.float32)
        if up.shape != grid.shape or down.shape != grid.shape:
            raise ValueError("spin densities must match the real-space grid")
        if density_floor <= 0.0:
            raise ValueError("density_floor must be positive")
        # Clamp each channel before automatic differentiation so points at or
        # below density_floor evaluate the smooth derivative at the floor
        # rather than jumping discontinuously to zero.
        spin_density = mx.stack(
            (mx.maximum(up, density_floor), mx.maximum(down, density_floor)),
            axis=0,
        )

        def energy_and_density(field: mx.array) -> tuple[mx.array, mx.array]:
            energy_density = _spin_pbe_energy_density(
                field,
                grid,
            )
            return mx.sum(energy_density) * grid.dv, energy_density

        (total_energy, energy_density), derivative = mx.value_and_grad(
            energy_and_density
        )(spin_density)
        return SpinXCResult(
            name=self.name,
            energy_density=energy_density,
            potentials=derivative / grid.dv,
            total_energy=total_energy,
            _dv=grid.dv,
        )
