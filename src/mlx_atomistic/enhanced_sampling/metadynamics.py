"""Periodic 1D and 2D Well-Tempered Metadynamics on torsion CVs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import ClassVar

import mlx.core as mx
import numpy as np

from mlx_atomistic._dihedral_geometry import (
    _signed_dihedral_angle_iupac,
    dihedral_forces_from_d_energy_d_theta,
    dihedral_geometry,
)
from mlx_atomistic._md_state import NVTResult, ReporterEvent, RuntimeReporter, SimulationConfig
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.enhanced_sampling.cv import DihedralCV, wrap_periodic_angle
from mlx_atomistic.force_evaluation import ForceTerm, _as_force_terms
from mlx_atomistic.forcefields import _explicit_intramolecular_zero_virial
from mlx_atomistic.md import Thermostat, simulate_nvt
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.nonbonded import diagonal_strain_virial
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K

_HERMITE_MATRIX = np.asarray(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [-3.0, 3.0, -2.0, -1.0],
        [2.0, -2.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
_TWO_PI = 2.0 * math.pi


def _periodic_spline_derivatives(values: np.ndarray, *, axis: int) -> np.ndarray:
    """Compute exact periodic cubic-spline nodal derivatives via FFT."""

    arr = np.asarray(values, dtype=np.float64)
    size = arr.shape[axis]
    spacing = _TWO_PI / float(size)
    rhs = (
        6.0
        * (np.roll(arr, -1, axis=axis) - 2.0 * arr + np.roll(arr, 1, axis=axis))
        / (spacing * spacing)
    )
    freqs = np.fft.rfftfreq(size) * float(size)
    eig = 4.0 + 2.0 * np.cos(_TWO_PI * freqs / float(size))
    shape = [1] * arr.ndim
    shape[axis] = eig.shape[0]
    second = np.fft.irfft(np.fft.rfft(rhs, axis=axis) / eig.reshape(shape), n=size, axis=axis)
    return (
        (np.roll(arr, -1, axis=axis) - arr) / spacing
        - spacing * (2.0 * second + np.roll(second, -1, axis=axis)) / 6.0
    )


def _periodic_cubic_coefficients_1d(grid: np.ndarray) -> np.ndarray:
    """Return FP64 periodic cubic Hermite coefficients of shape ``(G, 4)``."""

    values = np.asarray(grid, dtype=np.float64)
    spacing = _TWO_PI / float(values.shape[0])
    deriv = _periodic_spline_derivatives(values, axis=0)
    hermite_inputs = np.stack(
        [
            values,
            np.roll(values, -1, axis=0),
            deriv * spacing,
            np.roll(deriv, -1, axis=0) * spacing,
        ],
        axis=-1,
    )
    return hermite_inputs @ _HERMITE_MATRIX.T


def _periodic_bicubic_coefficients_2d(grid: np.ndarray) -> np.ndarray:
    """Return FP64 periodic bicubic Hermite coefficients of shape ``(G0, G1, 4, 4)``."""

    values = np.asarray(grid, dtype=np.float64)
    g0, g1 = values.shape
    h0 = _TWO_PI / float(g0)
    h1 = _TWO_PI / float(g1)
    d0 = _periodic_spline_derivatives(values, axis=0)
    d1 = _periodic_spline_derivatives(values, axis=1)
    d01 = _periodic_spline_derivatives(d1, axis=0)

    v_00 = values
    v_01 = np.roll(values, -1, axis=1)
    v_10 = np.roll(values, -1, axis=0)
    v_11 = np.roll(v_10, -1, axis=1)

    d1_00 = d1 * h1
    d1_01 = np.roll(d1_00, -1, axis=1)
    d1_10 = np.roll(d1_00, -1, axis=0)
    d1_11 = np.roll(d1_10, -1, axis=1)

    d0_00 = d0 * h0
    d0_01 = np.roll(d0_00, -1, axis=1)
    d0_10 = np.roll(d0_00, -1, axis=0)
    d0_11 = np.roll(d0_10, -1, axis=1)

    h01 = h0 * h1
    d01_00 = d01 * h01
    d01_01 = np.roll(d01_00, -1, axis=1)
    d01_10 = np.roll(d01_00, -1, axis=0)
    d01_11 = np.roll(d01_10, -1, axis=1)

    rhs = np.empty((g0, g1, 4, 4), dtype=np.float64)
    # Rows index axis 0 (values then d/dphi), columns index axis 1 (values then d/dpsi).
    rhs[:, :, 0, 0] = v_00
    rhs[:, :, 0, 1] = v_01
    rhs[:, :, 0, 2] = d1_00
    rhs[:, :, 0, 3] = d1_01
    rhs[:, :, 1, 0] = v_10
    rhs[:, :, 1, 1] = v_11
    rhs[:, :, 1, 2] = d1_10
    rhs[:, :, 1, 3] = d1_11
    rhs[:, :, 2, 0] = d0_00
    rhs[:, :, 2, 1] = d0_01
    rhs[:, :, 2, 2] = d01_00
    rhs[:, :, 2, 3] = d01_01
    rhs[:, :, 3, 0] = d0_10
    rhs[:, :, 3, 1] = d0_11
    rhs[:, :, 3, 2] = d01_10
    rhs[:, :, 3, 3] = d01_11
    return np.einsum("ia,pqab,jb->pqij", _HERMITE_MATRIX, rhs, _HERMITE_MATRIX)


def _eval_periodic_spline_np(
    coeffs_fp64: np.ndarray,
    cv_values: np.ndarray,
    grid_widths: tuple[int, ...],
) -> np.ndarray:
    """Evaluate the FP64 periodic cubic/bicubic spline on ``(..., dim)`` angles."""

    dim = len(grid_widths)
    wrapped = np.asarray(wrap_periodic_angle(cv_values), dtype=np.float64)
    if dim == 1:
        g0 = grid_widths[0]
        u0 = (wrapped[..., 0] + np.pi) * (float(g0) / _TWO_PI)
        u0 = u0 - np.floor(u0 / float(g0)) * float(g0)
        u0_floor = np.floor(u0)
        idx0 = u0_floor.astype(np.int64) % g0
        t0 = u0 - u0_floor
        patch = coeffs_fp64[idx0]
        p0 = np.stack([np.ones_like(t0), t0, t0 * t0, t0 * t0 * t0], axis=-1)
        return np.sum(patch * p0, axis=-1)

    g0, g1 = grid_widths
    u0 = (wrapped[..., 0] + np.pi) * (float(g0) / _TWO_PI)
    u1 = (wrapped[..., 1] + np.pi) * (float(g1) / _TWO_PI)
    u0 = u0 - np.floor(u0 / float(g0)) * float(g0)
    u1 = u1 - np.floor(u1 / float(g1)) * float(g1)
    u0_floor = np.floor(u0)
    u1_floor = np.floor(u1)
    idx0 = u0_floor.astype(np.int64) % g0
    idx1 = u1_floor.astype(np.int64) % g1
    t0 = u0 - u0_floor
    t1 = u1 - u1_floor
    patch = coeffs_fp64[idx0, idx1]
    p0 = np.stack([np.ones_like(t0), t0, t0 * t0, t0 * t0 * t0], axis=-1)
    p1 = np.stack([np.ones_like(t1), t1, t1 * t1, t1 * t1 * t1], axis=-1)
    return np.einsum("...i,...ij,...j->...", p0, patch, p1)


def _validate_positive_vector(value: object, *, count: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full((count,), float(arr), dtype=np.float64)
    if arr.shape != (count,):
        msg = f"{name} must be scalar or have shape ({count},)"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        msg = f"{name} values must be finite and positive"
        raise ValueError(msg)
    return arr


def _validate_grid_widths(
    grid_widths: int | Sequence[int] | None,
    sigmas: np.ndarray,
) -> tuple[int, ...]:
    dim = int(sigmas.shape[0])
    if grid_widths is None:
        return tuple(max(16, int(math.ceil(5.0 * _TWO_PI / float(s)))) for s in sigmas)
    if isinstance(grid_widths, bool):
        msg = "grid_widths must be an integer or sequence of integers"
        raise ValueError(msg)
    if isinstance(grid_widths, int | np.integer):
        widths = (int(grid_widths),) * dim
    else:
        raw = list(grid_widths)
        if len(raw) != dim:
            msg = f"grid_widths must have length {dim}, got {len(raw)}"
            raise ValueError(msg)
        widths = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int | np.integer):
                msg = "grid_widths entries must be integers"
                raise ValueError(msg)
            widths.append(int(item))
        widths = tuple(widths)
    if any(w < 8 for w in widths):
        msg = f"grid_widths entries must be at least 8, got {widths}"
        raise ValueError(msg)
    return widths


def _wrapped_gaussian_1d(nodes: np.ndarray, center: float, sigma: float) -> np.ndarray:
    """Evaluate a strictly periodic wrapped Gaussian on grid ``nodes``."""

    n_img = max(1, int(math.ceil(5.0 * sigma / _TWO_PI)))
    diff = np.asarray(wrap_periodic_angle(nodes - center), dtype=np.float64)
    inv_var = -0.5 / (sigma * sigma)
    total = np.zeros_like(diff)
    for image in range(-n_img, n_img + 1):
        shifted = diff + float(image) * _TWO_PI
        total += np.exp(inv_var * shifted * shifted)
    return total


def _validate_positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        msg = f"{name} must be a positive integer"
        raise ValueError(msg)
    result = int(value)
    if result < 1:
        msg = f"{name} must be a positive integer, got {result}"
        raise ValueError(msg)
    return result


class WellTemperedMetadynamicsBias:
    """Mutable periodic 1D or 2D Well-Tempered Metadynamics bias potential.

    Stores deposited Gaussians on a strict periodic ``endpoint=False`` grid
    covering ``[-pi, pi)`` (1D) or ``[-pi, pi)^2`` (2D). Evaluates energy and
    exact analytic torsion derivatives in ``O(1)`` time per step using a
    fixed-shape cubic or bicubic Hermite spline buffer.

    Setting ``bias_factor=math.inf`` enables untempered constant-height
    metadynamics.
    """

    uses_neighbor_list: ClassVar[bool] = False
    _neighbor_tile_diagnostic_policy: ClassVar[str] = "ignore"
    supports_compile: ClassVar[bool] = False

    def __init__(
        self,
        cv: DihedralCV,
        *,
        height: float,
        sigmas: float | Sequence[float],
        bias_factor: float,
        temperature: float,
        boltzmann_constant: float = BOLTZMANN_CONSTANT_KJ_MOL_K,
        grid_widths: int | Sequence[int] | None = None,
        name: str = "metadynamics_bias",
        supports_virial: bool = True,
        analytic_virial_supported: bool = True,
    ) -> None:
        """Create a periodic Well-Tempered Metadynamics bias term.

        Args:
            cv: Periodic ``DihedralCV`` of dimension 1 or 2.
            height: Initial Gaussian hill height in active energy units
                (non-negative and finite).
            sigmas: Gaussian width or per-axis widths in radians (positive).
            bias_factor: Well-tempered bias factor ``gamma > 1.0``, or
                ``math.inf`` for constant-height untempered metadynamics.
            temperature: Simulation temperature in Kelvin (positive).
            boltzmann_constant: Boltzmann constant matching the active energy
                unit. Defaults to ``BOLTZMANN_CONSTANT_KJ_MOL_K``.
            grid_widths: Optional per-axis grid node count (each ``>= 8``).
                Defaults to ``max(16, ceil(5 * 2 * pi / sigma))`` per axis.
            name: Force-term label used in energy diagnostics.
                Defaults to ``"metadynamics_bias"``.
            supports_virial: Whether this term participates in virial calls.
                Defaults to ``True``.
            analytic_virial_supported: Whether ``analytic_virial_tensor`` is
                available. Defaults to ``True``.

        Raises:
            TypeError: If ``cv`` is not a ``DihedralCV``.
            ValueError: If parameters are out of range or non-finite.
        """

        if not isinstance(cv, DihedralCV):
            msg = "cv must be a DihedralCV instance"
            raise TypeError(msg)
        if cv.dim not in (1, 2):
            msg = f"WellTemperedMetadynamicsBias supports 1D or 2D CVs, got dim={cv.dim}"
            raise ValueError(msg)

        height_val = float(height)
        if not math.isfinite(height_val) or height_val < 0.0:
            msg = "height must be finite and non-negative"
            raise ValueError(msg)

        bias_factor_val = float(bias_factor)
        if math.isnan(bias_factor_val) or bias_factor_val <= 1.0:
            msg = "bias_factor must be > 1.0 or +inf"
            raise ValueError(msg)

        temperature_val = float(temperature)
        if not math.isfinite(temperature_val) or temperature_val <= 0.0:
            msg = "temperature must be finite and positive"
            raise ValueError(msg)

        kb_val = float(boltzmann_constant)
        if not math.isfinite(kb_val) or kb_val <= 0.0:
            msg = "boltzmann_constant must be finite and positive"
            raise ValueError(msg)

        sigmas_np = _validate_positive_vector(sigmas, count=cv.dim, name="sigmas")
        widths = _validate_grid_widths(grid_widths, sigmas_np)

        self.cv = cv
        self.height = height_val
        self.sigmas = tuple(float(s) for s in sigmas_np)
        self.bias_factor = bias_factor_val
        self.temperature = temperature_val
        self.boltzmann_constant = kb_val
        self.name = str(name)
        self.supports_virial = bool(supports_virial)
        self.analytic_virial_supported = bool(analytic_virial_supported)

        self._sigmas_np = sigmas_np
        self._grid_widths = widths
        self._grid_centers = tuple(
            np.linspace(-np.pi, np.pi, g, endpoint=False, dtype=np.float64) for g in widths
        )
        self._grid_edges = tuple(
            np.linspace(-np.pi, np.pi, g + 1, dtype=np.float64) for g in widths
        )
        self._bias_grid = np.zeros(widths, dtype=np.float64)
        coeff_shape = (widths[0], 4) if cv.dim == 1 else (widths[0], widths[1], 4, 4)
        self._coefficients_fp64 = np.zeros(coeff_shape, dtype=np.float64)
        self._coefficients = mx.zeros(coeff_shape, dtype=mx.float32)

        self._hill_steps: list[int] = []
        self._hill_time: list[float] = []
        self._hill_centers: list[np.ndarray] = []
        self._hill_heights: list[float] = []
        self._hill_sigmas: list[np.ndarray] = []

    @property
    def bias_grid(self) -> np.ndarray:
        """Return an FP64 copy of the accumulated bias potential grid."""

        return self._bias_grid.copy()

    @property
    def grid_edges(self) -> tuple[np.ndarray, ...]:
        """Return copies of the periodic bin-edge arrays along each axis."""

        return tuple(edges.copy() for edges in self._grid_edges)

    @property
    def grid_centers(self) -> tuple[np.ndarray, ...]:
        """Return copies of the ``endpoint=False`` grid node coordinates."""

        return tuple(centers.copy() for centers in self._grid_centers)

    @property
    def grid_widths(self) -> tuple[int, ...]:
        """Return the number of periodic grid nodes along each CV axis."""

        return self._grid_widths

    def _normalize_cv_array(self, cv_values: object) -> tuple[np.ndarray, bool]:
        arr = np.asarray(cv_values, dtype=np.float64)
        dim = self.cv.dim
        scalar_input = False
        if arr.ndim == 0:
            if dim != 1:
                msg = f"scalar cv_values requires dim == 1, got dim == {dim}"
                raise ValueError(msg)
            arr = arr.reshape((1,))
            scalar_input = True
        elif arr.ndim == 1:
            if dim == 1 and arr.shape[0] != 1:
                arr = arr[:, None]
            elif arr.shape[0] == dim:
                scalar_input = True
            else:
                msg = f"cv_values must have trailing dimension {dim}, got {arr.shape}"
                raise ValueError(msg)
        elif arr.shape[-1] != dim:
            msg = f"cv_values must have trailing dimension {dim}, got {arr.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(arr)):
            msg = "cv_values must be finite"
            raise ValueError(msg)
        return arr, scalar_input

    def evaluate_bias_from_cv(self, cv_values: np.ndarray) -> np.ndarray:
        """Evaluate the current bias spline in FP64 directly from CV values.

        Args:
            cv_values: Torsion angles in radians with trailing dimension
                ``self.cv.dim`` (or 1D/scalar when ``self.cv.dim == 1``).

        Returns:
            FP64 NumPy array of bias energies with the trailing CV axis reduced.
        """

        values, scalar_input = self._normalize_cv_array(cv_values)
        result = _eval_periodic_spline_np(self._coefficients_fp64, values, self._grid_widths)
        if scalar_input:
            return np.asarray(float(result), dtype=np.float64)
        return np.asarray(result, dtype=np.float64)

    def deposit(self, cv_value: object, *, step: int, time: float) -> float:
        """Deposit a periodic wrapped Gaussian hill at ``cv_value``.

        Args:
            cv_value: Current CV coordinates in radians, shape ``(dim,)`` (or
                scalar when ``dim == 1``).
            step: Simulation step associated with this deposit.
            time: Simulation time associated with this deposit.

        Returns:
            Effective hill height added to the bias grid in active energy units.

        Raises:
            ValueError: If ``cv_value`` has invalid shape or non-finite values.
        """

        raw = np.asarray(cv_value, dtype=np.float64)
        if raw.ndim == 0 and self.cv.dim == 1:
            raw = raw.reshape((1,))
        if raw.shape != (self.cv.dim,):
            msg = f"cv_value must have shape ({self.cv.dim},), got {raw.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(raw)):
            msg = "cv_value must be finite"
            raise ValueError(msg)
        center = np.asarray(wrap_periodic_angle(raw), dtype=np.float64)

        # Clamp negative spline Gibbs undershoot so hills never amplify or overflow.
        v_curr = max(
            0.0,
            float(_eval_periodic_spline_np(self._coefficients_fp64, center, self._grid_widths)),
        )
        if math.isfinite(self.bias_factor):
            delta_t = self.temperature * (self.bias_factor - 1.0)
            exponent = -v_curr / (self.boltzmann_constant * delta_t)
            eff_height = self.height * math.exp(exponent)
        else:
            eff_height = self.height

        if self.cv.dim == 1:
            g0 = _wrapped_gaussian_1d(
                self._grid_centers[0], float(center[0]), float(self._sigmas_np[0])
            )
            self._bias_grid += eff_height * g0
            self._coefficients_fp64 = _periodic_cubic_coefficients_1d(self._bias_grid)
        else:
            g0 = _wrapped_gaussian_1d(
                self._grid_centers[0], float(center[0]), float(self._sigmas_np[0])
            )
            g1 = _wrapped_gaussian_1d(
                self._grid_centers[1], float(center[1]), float(self._sigmas_np[1])
            )
            self._bias_grid += eff_height * np.outer(g0, g1)
            self._coefficients_fp64 = _periodic_bicubic_coefficients_2d(self._bias_grid)

        self._coefficients = mx.array(self._coefficients_fp64.astype(np.float32), dtype=mx.float32)

        self._hill_steps.append(int(step))
        self._hill_time.append(float(time))
        self._hill_centers.append(center.copy())
        self._hill_heights.append(float(eff_height))
        self._hill_sigmas.append(self._sigmas_np.copy())
        return float(eff_height)

    def estimated_free_energy_grid(self) -> np.ndarray:
        """Return the FP64 free-energy estimate on the grid, min-shifted to zero."""

        if math.isfinite(self.bias_factor):
            scale = -self.bias_factor / (self.bias_factor - 1.0)
        else:
            scale = -1.0
        free_energy = scale * self._bias_grid
        return free_energy - float(np.min(free_energy))

    def hill_history(self) -> dict[str, np.ndarray]:
        """Return deposited hill telemetry as NumPy arrays."""

        dim = self.cv.dim
        count = len(self._hill_steps)
        if count == 0:
            return {
                "steps": np.empty((0,), dtype=np.int64),
                "time": np.empty((0,), dtype=np.float64),
                "centers": np.empty((0, dim), dtype=np.float64),
                "heights": np.empty((0,), dtype=np.float64),
                "sigmas": np.empty((0, dim), dtype=np.float64),
            }
        return {
            "steps": np.asarray(self._hill_steps, dtype=np.int64),
            "time": np.asarray(self._hill_time, dtype=np.float64),
            "centers": np.stack(self._hill_centers, axis=0).astype(np.float64, copy=False),
            "heights": np.asarray(self._hill_heights, dtype=np.float64),
            "sigmas": np.stack(self._hill_sigmas, axis=0).astype(np.float64, copy=False),
        }

    def _eval_spline_mx(self, theta: mx.array) -> tuple[mx.array, mx.array]:
        """Evaluate spline energy and analytic ``dE / dtheta`` in MLX."""

        pi_val = mx.array(np.pi, dtype=theta.dtype)
        two_pi = mx.array(_TWO_PI, dtype=theta.dtype)
        coeffs = self._coefficients

        if self.cv.dim == 1:
            g0 = self._grid_widths[0]
            g0_f = mx.array(float(g0), dtype=theta.dtype)
            inv_h0 = g0_f / two_pi
            u0 = (theta[0] + pi_val) * inv_h0
            u0 = u0 - mx.floor(u0 / g0_f) * g0_f
            u0_floor = mx.stop_gradient(mx.floor(u0))
            idx0 = u0_floor.astype(mx.int32) % g0
            t0 = u0 - u0_floor
            patch = coeffs[idx0]
            p0 = mx.stack([mx.ones_like(t0), t0, t0 * t0, t0 * t0 * t0], axis=-1)
            dp0 = mx.stack([mx.zeros_like(t0), mx.ones_like(t0), 2.0 * t0, 3.0 * t0 * t0], axis=-1)
            energy = mx.sum(patch * p0)
            dv0 = mx.sum(patch * dp0) * inv_h0
            return energy, mx.reshape(dv0, (1,))

        g0, g1 = self._grid_widths
        g0_f = mx.array(float(g0), dtype=theta.dtype)
        g1_f = mx.array(float(g1), dtype=theta.dtype)
        inv_h0 = g0_f / two_pi
        inv_h1 = g1_f / two_pi

        u0 = (theta[0] + pi_val) * inv_h0
        u1 = (theta[1] + pi_val) * inv_h1
        u0 = u0 - mx.floor(u0 / g0_f) * g0_f
        u1 = u1 - mx.floor(u1 / g1_f) * g1_f
        u0_floor = mx.stop_gradient(mx.floor(u0))
        u1_floor = mx.stop_gradient(mx.floor(u1))
        idx0 = u0_floor.astype(mx.int32) % g0
        idx1 = u1_floor.astype(mx.int32) % g1
        t0 = u0 - u0_floor
        t1 = u1 - u1_floor

        patch = coeffs[idx0, idx1]
        p0 = mx.stack([mx.ones_like(t0), t0, t0 * t0, t0 * t0 * t0], axis=-1)
        p1 = mx.stack([mx.ones_like(t1), t1, t1 * t1, t1 * t1 * t1], axis=-1)
        dp0 = mx.stack([mx.zeros_like(t0), mx.ones_like(t0), 2.0 * t0, 3.0 * t0 * t0], axis=-1)
        dp1 = mx.stack([mx.zeros_like(t1), mx.ones_like(t1), 2.0 * t1, 3.0 * t1 * t1], axis=-1)

        tmp1 = mx.sum(patch * p1[None, :], axis=-1)
        energy = mx.sum(p0 * tmp1)
        dv0 = mx.sum(dp0 * tmp1) * inv_h0
        tmp0 = mx.sum(p0[:, None] * patch, axis=0)
        dv1 = mx.sum(tmp0 * dp1) * inv_h1
        return energy, mx.stack([dv0, dv1])

    def _validate_positions(self, positions: object) -> mx.array:
        coords = as_mx_array(positions)
        if coords.ndim != 2 or coords.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if int(coords.shape[0]) <= self.cv._max_atom_index:
            msg = (
                f"positions contain {int(coords.shape[0])} atoms, "
                f"but atom index {self.cv._max_atom_index} was requested"
            )
            raise ValueError(msg)
        return coords

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the scalar metadynamics bias energy at ``positions``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.

        Returns:
            Scalar bias potential energy.
        """

        theta = self.cv.evaluate(positions, cell=cell)
        energy, _ = self._eval_spline_mx(theta)
        return energy

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return metadynamics bias energy and exact analytic per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.
            pairs: Ignored. Accepted for ``ForceTerm`` interface uniformity.
                Defaults to ``None``.

        Returns:
            Tuple ``(energy, forces)`` with scalar energy and forces of shape
            ``(n_atoms, 3)``.
        """

        del pairs
        coords = self._validate_positions(positions)
        _, delta_ab, delta_bc, delta_cd, cross_ab_bc, cross_bc_cd = dihedral_geometry(
            coords,
            self.cv.atoms,
            cell,
        )
        theta = _signed_dihedral_angle_iupac(delta_ab, delta_bc, cross_ab_bc, cross_bc_cd)
        energy, d_energy_d_theta = self._eval_spline_mx(theta)
        forces = dihedral_forces_from_d_energy_d_theta(
            coords,
            self.cv.atoms,
            delta_ab,
            delta_bc,
            delta_cd,
            d_energy_d_theta,
            cross_ab_bc=cross_ab_bc,
            cross_bc_cd=cross_bc_cd,
        )
        return energy, forces

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None,
        masses: mx.array | None,
        molecule_ids: object | None,
    ) -> mx.array:
        """Return the analytic diagonal cell-strain virial tensor.

        Intramolecular torsion biases contribute zero molecular virial.
        Intermolecular biases fall back to ``diagonal_strain_virial``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Periodic cell.
            pairs: Ignored. Accepted for interface uniformity.
            masses: Optional particle masses for molecular center scaling.
            molecule_ids: Optional per-atom molecule identifiers.

        Returns:
            Diagonal ``(3, 3)`` virial tensor.
        """

        del pairs
        coords = self._validate_positions(positions)
        zero = _explicit_intramolecular_zero_virial(
            self.cv.atoms,
            coords,
            molecule_ids,
        )
        if zero is not None:
            return zero
        return diagonal_strain_virial(
            coords,
            cell,
            self.potential_energy,
            masses=masses,
            molecule_ids=molecule_ids,
        )


@dataclass(frozen=True)
class MetadynamicsResult:
    """Outputs and telemetry from a Well-Tempered Metadynamics NVT run."""

    result: NVTResult
    bias: WellTemperedMetadynamicsBias
    cv_steps: np.ndarray
    cv_time: np.ndarray
    cv_trajectory: np.ndarray
    hill_steps: np.ndarray
    hill_time: np.ndarray
    hill_centers: np.ndarray
    hill_heights: np.ndarray
    hill_sigmas: np.ndarray
    bias_snapshot_steps: np.ndarray
    bias_snapshot_time: np.ndarray
    bias_snapshots: np.ndarray
    grid_edges: tuple[np.ndarray, ...]
    grid_centers: tuple[np.ndarray, ...]
    final_bias_grid: np.ndarray
    estimated_free_energy: np.ndarray


def _normalize_user_reporters(
    reporters: RuntimeReporter | Sequence[RuntimeReporter] | None,
) -> tuple[RuntimeReporter, ...]:
    if reporters is None:
        return ()
    if callable(reporters):
        return (reporters,)
    return tuple(reporters)


def simulate_metadynamics_nvt(
    positions: object,
    velocities: object,
    *,
    base_force_terms: ForceTerm | Sequence[ForceTerm],
    bias: WellTemperedMetadynamicsBias,
    pace: int,
    masses: object | None = None,
    cell: Cell | None = None,
    neighbor_manager: NeighborListManager | None = None,
    config: SimulationConfig | None = None,
    thermostat: Thermostat | None = None,
    constraints: DistanceConstraints | None = None,
    reporters: RuntimeReporter | Sequence[RuntimeReporter] | None = None,
    grid_snapshot_interval: int | None = None,
) -> MetadynamicsResult:
    """Run Well-Tempered Metadynamics using one continuous ``simulate_nvt`` call.

    User reporters and returned ``NVTResult`` sampled trajectories stay strictly
    at ``config.sample_interval`` even when ``pace`` or
    ``grid_snapshot_interval`` differs.

    Args:
        positions: Initial atomic coordinates, shape ``(n_atoms, 3)``.
        velocities: Initial atomic velocities, shape ``(n_atoms, 3)``.
        base_force_terms: Unbiased system force term or sequence of terms.
        bias: Mutable ``WellTemperedMetadynamicsBias`` added to the force terms.
        pace: Deposit cadence in MD steps (positive integer).
        masses: Optional per-particle masses, shape ``(n_atoms,)``.
        cell: Optional periodic cell.
        neighbor_manager: Optional neighbor-list manager.
        config: Optional simulation configuration. Defaults to ``SimulationConfig()``.
        thermostat: Optional thermostat forwarded to ``simulate_nvt``.
        constraints: Optional distance constraints forwarded to ``simulate_nvt``.
        reporters: Optional user reporter or sequence of reporters.
        grid_snapshot_interval: Optional step interval for recording bias grid
            snapshots (positive integer). Defaults to ``None`` (initial and final
            snapshots only).

    Returns:
        ``MetadynamicsResult`` containing the user-cadence ``NVTResult``, CV
        time series, deposited hill history, and grid snapshots.

    Raises:
        TypeError: If ``bias`` is not a ``WellTemperedMetadynamicsBias``.
        ValueError: If ``pace`` or ``grid_snapshot_interval`` is invalid.
    """

    if not isinstance(bias, WellTemperedMetadynamicsBias):
        msg = "bias must be a WellTemperedMetadynamicsBias instance"
        raise TypeError(msg)
    pace_val = _validate_positive_int(pace, name="pace")
    snap_interval: int | None = None
    if grid_snapshot_interval is not None:
        snap_interval = _validate_positive_int(
            grid_snapshot_interval,
            name="grid_snapshot_interval",
        )

    base_terms = _as_force_terms(base_force_terms)
    cfg = SimulationConfig() if config is None else config
    user_reporters = _normalize_user_reporters(reporters)

    # Fold cadences and initial_step so simulate_nvt hits every event step.
    inner_interval = math.gcd(cfg.sample_interval, pace_val)
    if snap_interval is not None:
        inner_interval = math.gcd(inner_interval, snap_interval)
    if cfg.initial_step > 0:
        inner_interval = math.gcd(inner_interval, cfg.initial_step)

    # Keep block_size=1 so compiled Langevin blocks cannot cache stale splines.
    inner_config = replace(
        cfg,
        sample_interval=inner_interval,
        retain_sampled_frames=False,
        block_size=1,
    )

    cv_steps: list[int] = []
    cv_time: list[float] = []
    cv_values: list[np.ndarray] = []
    sampled_positions: list[mx.array] = []
    sampled_velocities: list[mx.array] = []
    sampled_steps: list[int] = []
    sampled_times: list[float] = []
    snapshot_steps: list[int] = []
    snapshot_time: list[float] = []
    snapshots: list[np.ndarray] = []
    last_user_sample_step: int | None = None
    last_deposit_step: int | None = None
    last_snapshot_step: int | None = None

    def _deposit_reporter(event: ReporterEvent) -> None:
        nonlocal last_user_sample_step, last_deposit_step, last_snapshot_step
        if event.event_type != "sample":
            for rep in user_reporters:
                rep(event)
            return

        step = int(event.step)
        time_val = float(event.time)
        local_step = step - cfg.initial_step
        is_initial = local_step == 0
        is_final = local_step == cfg.steps
        is_user_sample = is_initial or (step % cfg.sample_interval == 0) or is_final
        is_deposit = (local_step > 0) and (local_step % pace_val == 0)
        is_snapshot = is_initial or (
            snap_interval is not None and local_step > 0 and local_step % snap_interval == 0
        )

        cv_val: np.ndarray | None = None
        if (is_user_sample and step != last_user_sample_step) or (
            is_deposit and step != last_deposit_step
        ):
            raw_cv = bias.cv.evaluate(event.state.positions, cell=cell)
            cv_val = np.asarray(
                wrap_periodic_angle(np.asarray(raw_cv, dtype=np.float64)),
                dtype=np.float64,
            )

        if is_user_sample and step != last_user_sample_step:
            assert cv_val is not None
            last_user_sample_step = step
            cv_steps.append(step)
            cv_time.append(time_val)
            cv_values.append(cv_val)
            if cfg.retain_sampled_frames:
                sampled_positions.append(event.state.positions)
                sampled_velocities.append(event.state.velocities)
                sampled_steps.append(step)
                sampled_times.append(time_val)
            for rep in user_reporters:
                rep(event)

        if is_deposit and step != last_deposit_step:
            assert cv_val is not None
            last_deposit_step = step
            bias.deposit(cv_val, step=step, time=time_val)

        if is_snapshot and step != last_snapshot_step:
            last_snapshot_step = step
            snapshot_steps.append(step)
            snapshot_time.append(time_val)
            snapshots.append(bias.bias_grid)

    nvt_raw = simulate_nvt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=[*base_terms, bias],
        neighbor_manager=neighbor_manager,
        config=inner_config,
        thermostat=thermostat,
        constraints=constraints,
        reporters=(_deposit_reporter,),
    )

    final_step = int(nvt_raw.final_state.step)
    final_time = float(nvt_raw.final_state.time)
    if last_snapshot_step != final_step:
        snapshot_steps.append(final_step)
        snapshot_time.append(final_time)
        snapshots.append(bias.bias_grid)

    pos_dtype = nvt_raw.final_state.positions.dtype
    vel_dtype = nvt_raw.final_state.velocities.dtype
    n_atoms = int(nvt_raw.final_state.positions.shape[0])
    if cfg.retain_sampled_frames and sampled_positions:
        rebuilt_positions = mx.stack(sampled_positions)
        rebuilt_velocities = mx.stack(sampled_velocities)
        rebuilt_steps = mx.array(sampled_steps, dtype=mx.int32)
        rebuilt_times = mx.array(sampled_times, dtype=pos_dtype)
    else:
        rebuilt_positions = mx.zeros((0, n_atoms, 3), dtype=pos_dtype)
        rebuilt_velocities = mx.zeros((0, n_atoms, 3), dtype=vel_dtype)
        rebuilt_steps = mx.zeros((0,), dtype=mx.int32)
        rebuilt_times = mx.zeros((0,), dtype=pos_dtype)

    nvt_result = replace(
        nvt_raw,
        sampled_positions=rebuilt_positions,
        sampled_velocities=rebuilt_velocities,
        sampled_steps=rebuilt_steps,
        sampled_time=rebuilt_times,
    )

    dim = bias.cv.dim
    cv_traj = (
        np.stack(cv_values, axis=0).astype(np.float64, copy=False)
        if cv_values
        else np.empty((0, dim), dtype=np.float64)
    )
    history = bias.hill_history()
    bias_snapshots = (
        np.stack(snapshots, axis=0).astype(np.float64, copy=False)
        if snapshots
        else np.empty((0, *bias.grid_widths), dtype=np.float64)
    )

    return MetadynamicsResult(
        result=nvt_result,
        bias=bias,
        cv_steps=np.asarray(cv_steps, dtype=np.int64),
        cv_time=np.asarray(cv_time, dtype=np.float64),
        cv_trajectory=cv_traj,
        hill_steps=history["steps"],
        hill_time=history["time"],
        hill_centers=history["centers"],
        hill_heights=history["heights"],
        hill_sigmas=history["sigmas"],
        bias_snapshot_steps=np.asarray(snapshot_steps, dtype=np.int64),
        bias_snapshot_time=np.asarray(snapshot_time, dtype=np.float64),
        bias_snapshots=bias_snapshots,
        grid_edges=bias.grid_edges,
        grid_centers=bias.grid_centers,
        final_bias_grid=bias.bias_grid,
        estimated_free_energy=bias.estimated_free_energy_grid(),
    )


__all__ = [
    "MetadynamicsResult",
    "WellTemperedMetadynamicsBias",
    "simulate_metadynamics_nvt",
]
