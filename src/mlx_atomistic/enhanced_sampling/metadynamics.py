"""Periodic 1D and 2D Well-Tempered Metadynamics on torsion CVs."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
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
from mlx_atomistic.md import (
    LangevinThermostat,
    NoseHooverThermostat,
    Thermostat,
    _admit_direct_md,
    _flush_reporters,
    _LangevinBlockRoute,
    _MDPressureCheck,
    _NPTSegmentAccumulator,
    _NVTSegmentCarry,
    _reporters_need_energy_by_term,
    _simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager, _bounded_metal_md_cache
from mlx_atomistic.nonbonded import diagonal_strain_virial
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K

WELL_TEMPERED_METADYNAMICS_BIAS_STATE_SCHEMA = (
    "mlx-atomistic.well-tempered-metadynamics-bias.v1"
)
_BIAS_STATE_KEYS = frozenset(
    {
        "schema",
        "cv",
        "height",
        "sigmas",
        "bias_factor",
        "temperature",
        "boltzmann_constant",
        "grid_widths",
        "name",
        "supports_virial",
        "analytic_virial_supported",
        "bias_grid",
        "hill_history",
    }
)
_CV_SPEC_KEYS = frozenset({"type", "name", "atoms", "dim", "periodic", "period"})
_HILL_HISTORY_KEYS = frozenset({"steps", "time", "centers", "heights", "sigmas"})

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


def _contains_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, mx.array):
        return bool(value.dtype == mx.bool_)
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_contains_bool(item) for item in value.flat)
        return False
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_bool(item) for item in value)
    return False


def _validate_real_scalar(
    value: object,
    *,
    name: str,
    allow_inf: bool = False,
    min_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a non-boolean real scalar"
        raise ValueError(msg)
    result = float(value)
    if math.isnan(result):
        msg = f"{name} must not be NaN"
        raise ValueError(msg)
    if not allow_inf and not math.isfinite(result):
        msg = f"{name} must be finite"
        raise ValueError(msg)
    if result == -math.inf:
        msg = f"{name} must not be negative infinity"
        raise ValueError(msg)
    if min_value is not None:
        if strict_min and result <= min_value:
            msg = f"{name} must be greater than {min_value}, got {result}"
            raise ValueError(msg)
        if not strict_min and result < min_value:
            msg = f"{name} must be at least {min_value}, got {result}"
            raise ValueError(msg)
    return result


def _validate_bool_scalar(value: object, *, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        msg = f"{name} must be a boolean"
        raise ValueError(msg)
    return bool(value)


def _validate_int_scalar(value: object, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a non-boolean integer"
        raise ValueError(msg)
    return int(value)


def _validate_real_array(
    value: object,
    *,
    name: str,
    expected_shape: tuple[int, ...] | None = None,
    expected_ndim: int | None = None,
) -> np.ndarray:
    if isinstance(value, (str, bytes)) or _contains_bool(value):
        msg = f"{name} must contain non-boolean finite real numbers"
        raise ValueError(msg)
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        msg = f"{name} must be convertible to a real numeric array"
        raise ValueError(msg) from exc
    if (
        raw.dtype == np.bool_
        or raw.dtype.hasobject
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        msg = f"{name} must contain real numbers"
        raise ValueError(msg)
    arr = np.array(raw, dtype=np.float64, copy=True)
    if expected_ndim is not None and arr.ndim != expected_ndim:
        msg = f"{name} must have rank {expected_ndim}, got shape {arr.shape}"
        raise ValueError(msg)
    if expected_shape is not None and arr.shape != expected_shape:
        msg = f"{name} must have shape {expected_shape}, got {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def _validate_int_array(
    value: object,
    *,
    name: str,
    expected_shape: tuple[int, ...] | None = None,
    expected_ndim: int | None = None,
    dtype: type[np.integer] = np.int64,
) -> np.ndarray:
    if isinstance(value, (str, bytes)) or _contains_bool(value):
        msg = f"{name} must contain non-boolean integers"
        raise ValueError(msg)
    if (
        isinstance(value, (list, tuple))
        and len(value) == 0
        and expected_ndim == 1
        and (expected_shape is None or expected_shape == (0,))
    ):
        return np.empty((0,), dtype=dtype)
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        msg = f"{name} must be convertible to an integer array"
        raise ValueError(msg) from exc
    if raw.dtype == np.bool_ or raw.dtype.hasobject or not np.issubdtype(raw.dtype, np.integer):
        msg = f"{name} must contain integers"
        raise ValueError(msg)
    arr = np.array(raw, dtype=dtype, copy=True)
    if expected_ndim is not None and arr.ndim != expected_ndim:
        msg = f"{name} must have rank {expected_ndim}, got shape {arr.shape}"
        raise ValueError(msg)
    if expected_shape is not None and arr.shape != expected_shape:
        msg = f"{name} must have shape {expected_shape}, got {arr.shape}"
        raise ValueError(msg)
    return arr


def _validate_positive_vector(value: object, *, count: int, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)) or _contains_bool(value):
        msg = f"{name} values must be non-boolean finite positive numbers"
        raise ValueError(msg)
    raw = np.asarray(value)
    if (
        raw.dtype == np.bool_
        or raw.dtype.hasobject
        or not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
    ):
        msg = f"{name} values must be finite and positive"
        raise ValueError(msg)
    arr = np.asarray(raw, dtype=np.float64)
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


def _eval_periodic_spline_mx(
    coeffs: mx.array,
    theta: mx.array,
    grid_widths: tuple[int, ...],
) -> tuple[mx.array, mx.array]:
    """Evaluate spline energy and analytic ``dE / dtheta`` in MLX."""

    pi_val = mx.array(np.pi, dtype=theta.dtype)
    two_pi = mx.array(_TWO_PI, dtype=theta.dtype)

    if len(grid_widths) == 1:
        g0 = grid_widths[0]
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

    g0, g1 = grid_widths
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


def _validate_positions_for_cv(positions: object, cv: DihedralCV) -> mx.array:
    coords = as_mx_array(positions)
    if coords.ndim != 2 or coords.shape[1] != 3:
        msg = "positions must have shape (n_atoms, 3)"
        raise ValueError(msg)
    if int(coords.shape[0]) <= cv._max_atom_index:
        msg = (
            f"positions contain {int(coords.shape[0])} atoms, "
            f"but atom index {cv._max_atom_index} was requested"
        )
        raise ValueError(msg)
    return coords


def _energy_forces_from_spline(
    positions: object,
    *,
    cv: DihedralCV,
    coeffs: mx.array,
    grid_widths: tuple[int, ...],
    cell: Cell | None,
) -> tuple[mx.array, mx.array]:
    coords = _validate_positions_for_cv(positions, cv)
    _, delta_ab, delta_bc, delta_cd, cross_ab_bc, cross_bc_cd = dihedral_geometry(
        coords,
        cv.atoms,
        cell,
    )
    theta = _signed_dihedral_angle_iupac(delta_ab, delta_bc, cross_ab_bc, cross_bc_cd)
    energy, d_energy_d_theta = _eval_periodic_spline_mx(coeffs, theta, grid_widths)
    forces = dihedral_forces_from_d_energy_d_theta(
        coords,
        cv.atoms,
        delta_ab,
        delta_bc,
        delta_cd,
        d_energy_d_theta,
        cross_ab_bc=cross_ab_bc,
        cross_bc_cd=cross_bc_cd,
    )
    return energy, forces


@dataclass(frozen=True)
class _FrozenMetadynamicsSplineBias:
    """Compile-safe immutable spline snapshot used inside one inter-deposit chunk."""

    cv: DihedralCV
    grid_widths: tuple[int, ...]
    coefficients: mx.array
    name: str
    supports_virial: bool
    analytic_virial_supported: bool

    uses_neighbor_list: ClassVar[bool] = False
    _neighbor_tile_diagnostic_policy: ClassVar[str] = "ignore"
    supports_compile: ClassVar[bool] = True

    @classmethod
    def from_bias(cls, bias: WellTemperedMetadynamicsBias) -> _FrozenMetadynamicsSplineBias:
        return cls(
            cv=bias.cv,
            grid_widths=bias.grid_widths,
            coefficients=bias._coefficients,
            name=bias.name,
            supports_virial=bias.supports_virial,
            analytic_virial_supported=bias.analytic_virial_supported,
        )

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        theta = self.cv.evaluate(positions, cell=cell)
        energy, _ = _eval_periodic_spline_mx(self.coefficients, theta, self.grid_widths)
        return energy

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        del pairs
        return _energy_forces_from_spline(
            positions,
            cv=self.cv,
            coeffs=self.coefficients,
            grid_widths=self.grid_widths,
            cell=cell,
        )

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None,
        masses: mx.array | None,
        molecule_ids: object | None,
    ) -> mx.array:
        del pairs
        coords = _validate_positions_for_cv(positions, self.cv)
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


class WellTemperedMetadynamicsBias:
    """Mutable periodic 1D or 2D Well-Tempered Metadynamics bias potential.

    Stores deposited Gaussians on a strict periodic ``endpoint=False`` grid
    covering ``[-pi, pi)`` (1D) or ``[-pi, pi)^2`` (2D). Evaluates energy and
    exact analytic torsion derivatives in ``O(1)`` time per step using a
    fixed-shape cubic or bicubic Hermite spline buffer.

    Setting ``bias_factor=math.inf`` enables untempered constant-height
    metadynamics.
    """

    STATE_SCHEMA: ClassVar[str] = WELL_TEMPERED_METADYNAMICS_BIAS_STATE_SCHEMA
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

        height_val = _validate_real_scalar(
            height,
            name="height",
            min_value=0.0,
            strict_min=False,
        )
        bias_factor_val = _validate_real_scalar(
            bias_factor,
            name="bias_factor",
            allow_inf=True,
            min_value=1.0,
            strict_min=True,
        )
        temperature_val = _validate_real_scalar(
            temperature,
            name="temperature",
            min_value=0.0,
            strict_min=True,
        )
        kb_val = _validate_real_scalar(
            boltzmann_constant,
            name="boltzmann_constant",
            min_value=0.0,
            strict_min=True,
        )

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

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize exact FP64 bias state, CV specification, and hill history.

        All returned arrays and nested containers are freshly copied so mutating
        the snapshot or continuing to deposit hills never aliases internal
        state.

        Returns:
            Dictionary containing the versioned schema tag, CV specification,
            bias parameters, exact FP64 bias grid, and full hill history.
        """

        return {
            "schema": self.STATE_SCHEMA,
            "cv": {
                "type": "DihedralCV",
                "name": str(self.cv.name),
                "atoms": np.asarray(self.cv.atoms, dtype=np.int32).copy(),
                "dim": int(self.cv.dim),
                "periodic": bool(self.cv.periodic),
                "period": float(self.cv.period),
            },
            "height": float(self.height),
            "sigmas": np.asarray(self._sigmas_np, dtype=np.float64).copy(),
            "bias_factor": float(self.bias_factor),
            "temperature": float(self.temperature),
            "boltzmann_constant": float(self.boltzmann_constant),
            "grid_widths": tuple(int(w) for w in self._grid_widths),
            "name": str(self.name),
            "supports_virial": bool(self.supports_virial),
            "analytic_virial_supported": bool(self.analytic_virial_supported),
            "bias_grid": self._bias_grid.copy(),
            "hill_history": self.hill_history(),
        }

    @classmethod
    def from_state_dict(
        cls,
        state: Mapping[str, Any],
        *,
        cv: DihedralCV | None = None,
    ) -> WellTemperedMetadynamicsBias:
        """Restore a bias instance with exact FP64 grid and spline parity.

        Reconstructs periodic spline coefficients directly from the serialized
        FP64 bias grid instead of replaying deposited hills, preserving
        bit-identical grids, coefficients, energies, and forces.

        Args:
            state: State mapping previously produced by ``to_state_dict``.
            cv: Optional ``DihedralCV`` to bind instead of reconstructing one
                from the serialized CV specification. Must match the serialized
                type, dimension, atom indices, and periodicity. Defaults to
                ``None``.

        Returns:
            Restored ``WellTemperedMetadynamicsBias`` instance.

        Raises:
            TypeError: If ``state`` is not a mapping.
            ValueError: If keys, schema, CV specification, parameters, bias
                grid, hill history, or explicit ``cv`` are invalid or
                mismatched.
        """

        if not isinstance(state, Mapping):
            msg = "metadynamics bias state must be a mapping"
            raise TypeError(msg)

        keys = set(state.keys())
        missing = _BIAS_STATE_KEYS - keys
        if missing:
            msg = f"metadynamics bias state is missing required keys: {sorted(missing)}"
            raise ValueError(msg)
        extra = keys - _BIAS_STATE_KEYS
        if extra:
            msg = f"metadynamics bias state contains unexpected keys: {sorted(extra)}"
            raise ValueError(msg)

        schema = state["schema"]
        if not isinstance(schema, str) or schema != cls.STATE_SCHEMA:
            msg = f"unsupported metadynamics bias state schema {schema!r}"
            raise ValueError(msg)

        cv_spec = state["cv"]
        if not isinstance(cv_spec, Mapping):
            msg = "cv specification must be a mapping"
            raise ValueError(msg)
        cv_keys = set(cv_spec.keys())
        if cv_keys != _CV_SPEC_KEYS:
            msg = f"cv specification keys must be exactly {sorted(_CV_SPEC_KEYS)}"
            raise ValueError(msg)
        cv_type = cv_spec["type"]
        if not isinstance(cv_type, str) or cv_type != "DihedralCV":
            msg = f"unsupported serialized CV type {cv_type!r}"
            raise ValueError(msg)
        cv_name = cv_spec["name"]
        if not isinstance(cv_name, str):
            msg = "cv.name must be a string"
            raise ValueError(msg)
        cv_dim = _validate_int_scalar(cv_spec["dim"], name="cv.dim")
        if cv_dim not in (1, 2):
            msg = f"cv.dim must be 1 or 2, got {cv_dim}"
            raise ValueError(msg)
        cv_periodic = _validate_bool_scalar(cv_spec["periodic"], name="cv.periodic")
        if not cv_periodic:
            msg = "cv.periodic must be True for periodic metadynamics"
            raise ValueError(msg)
        cv_period = _validate_real_scalar(
            cv_spec["period"],
            name="cv.period",
            min_value=0.0,
            strict_min=True,
        )
        if not math.isclose(cv_period, _TWO_PI, rel_tol=1e-12, abs_tol=1e-12):
            msg = f"cv.period must equal 2 * pi, got {cv_period}"
            raise ValueError(msg)
        atoms_np = _validate_int_array(
            cv_spec["atoms"],
            name="cv.atoms",
            expected_shape=(cv_dim, 4),
            dtype=np.int32,
        )
        if np.any(atoms_np < 0):
            msg = "cv.atoms indices must be non-negative"
            raise ValueError(msg)
        for row_idx, row in enumerate(atoms_np.tolist()):
            if len(set(row)) != 4:
                msg = f"cv.atoms row {row_idx} must contain 4 distinct atom indices"
                raise ValueError(msg)

        spec_cv = DihedralCV(atoms_np, name=cv_name)
        if cv is not None:
            if not isinstance(cv, DihedralCV):
                msg = (
                    "cv does not match serialized DihedralCV specification, "
                    f"got {type(cv).__name__}"
                )
                raise ValueError(msg)
            if cv.dim != cv_dim:
                msg = f"cv dimension mismatch: expected {cv_dim}, got {cv.dim}"
                raise ValueError(msg)
            if not bool(cv.periodic) or not math.isclose(
                float(cv.period),
                _TWO_PI,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                msg = "cv periodicity does not match serialized specification"
                raise ValueError(msg)
            if not np.array_equal(np.asarray(cv.atoms, dtype=np.int32), atoms_np):
                msg = "cv atom indices do not match serialized specification"
                raise ValueError(msg)
            resolved_cv = cv
        else:
            resolved_cv = spec_cv

        height_val = _validate_real_scalar(
            state["height"],
            name="height",
            min_value=0.0,
            strict_min=False,
        )
        sigmas_np = _validate_real_array(
            state["sigmas"],
            name="sigmas",
            expected_shape=(cv_dim,),
        )
        if np.any(sigmas_np <= 0.0):
            msg = "sigmas values must be finite and positive"
            raise ValueError(msg)
        bias_factor_val = _validate_real_scalar(
            state["bias_factor"],
            name="bias_factor",
            allow_inf=True,
            min_value=1.0,
            strict_min=True,
        )
        temperature_val = _validate_real_scalar(
            state["temperature"],
            name="temperature",
            min_value=0.0,
            strict_min=True,
        )
        kb_val = _validate_real_scalar(
            state["boltzmann_constant"],
            name="boltzmann_constant",
            min_value=0.0,
            strict_min=True,
        )
        widths_arr = _validate_int_array(
            state["grid_widths"],
            name="grid_widths",
            expected_shape=(cv_dim,),
            dtype=np.int64,
        )
        widths = tuple(int(w) for w in widths_arr.tolist())
        if any(w < 8 for w in widths):
            msg = f"grid_widths entries must be at least 8, got {widths}"
            raise ValueError(msg)
        name_val = state["name"]
        if not isinstance(name_val, str):
            msg = "name must be a string"
            raise ValueError(msg)
        supports_virial = _validate_bool_scalar(
            state["supports_virial"],
            name="supports_virial",
        )
        analytic_virial_supported = _validate_bool_scalar(
            state["analytic_virial_supported"],
            name="analytic_virial_supported",
        )

        bias_grid = _validate_real_array(
            state["bias_grid"],
            name="bias_grid",
            expected_shape=widths,
        )

        history_raw = state["hill_history"]
        if not isinstance(history_raw, Mapping):
            msg = "hill_history must be a mapping"
            raise ValueError(msg)
        if set(history_raw.keys()) != _HILL_HISTORY_KEYS:
            msg = f"hill_history keys must be exactly {sorted(_HILL_HISTORY_KEYS)}"
            raise ValueError(msg)
        steps_arr = _validate_int_array(
            history_raw["steps"],
            name="hill_history.steps",
            expected_ndim=1,
            dtype=np.int64,
        )
        n_hills = int(steps_arr.shape[0])
        if np.any(steps_arr < 0):
            msg = "hill_history.steps must be non-negative"
            raise ValueError(msg)

        time_arr = _validate_real_array(
            history_raw["time"],
            name="hill_history.time",
            expected_shape=(n_hills,),
        )
        if np.any(time_arr < 0.0):
            msg = "hill_history.time must be non-negative"
            raise ValueError(msg)

        centers_arr = _validate_real_array(
            history_raw["centers"],
            name="hill_history.centers",
            expected_shape=(n_hills, cv_dim),
        )
        if n_hills > 0 and np.any((centers_arr < -np.pi) | (centers_arr >= np.pi)):
            msg = "hill_history.centers must lie within [-pi, pi)"
            raise ValueError(msg)

        heights_arr = _validate_real_array(
            history_raw["heights"],
            name="hill_history.heights",
            expected_shape=(n_hills,),
        )
        if np.any(heights_arr < 0.0):
            msg = "hill_history.heights must be non-negative"
            raise ValueError(msg)

        hist_sigmas_arr = _validate_real_array(
            history_raw["sigmas"],
            name="hill_history.sigmas",
            expected_shape=(n_hills, cv_dim),
        )
        if np.any(hist_sigmas_arr <= 0.0):
            msg = "hill_history.sigmas must be positive"
            raise ValueError(msg)

        restored = cls(
            resolved_cv,
            height=height_val,
            sigmas=sigmas_np,
            bias_factor=bias_factor_val,
            temperature=temperature_val,
            boltzmann_constant=kb_val,
            grid_widths=widths,
            name=name_val,
            supports_virial=supports_virial,
            analytic_virial_supported=analytic_virial_supported,
        )
        restored._bias_grid = bias_grid.copy()
        if np.any(restored._bias_grid != 0.0):
            if cv_dim == 1:
                restored._coefficients_fp64 = _periodic_cubic_coefficients_1d(restored._bias_grid)
            else:
                restored._coefficients_fp64 = _periodic_bicubic_coefficients_2d(restored._bias_grid)
            restored._coefficients = mx.array(
                restored._coefficients_fp64.astype(np.float32),
                dtype=mx.float32,
            )
        restored._hill_steps = [int(step) for step in steps_arr.tolist()]
        restored._hill_time = [float(t) for t in time_arr.tolist()]
        restored._hill_centers = [centers_arr[idx].copy() for idx in range(n_hills)]
        restored._hill_heights = [float(h) for h in heights_arr.tolist()]
        restored._hill_sigmas = [hist_sigmas_arr[idx].copy() for idx in range(n_hills)]
        return restored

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

        return _eval_periodic_spline_mx(self._coefficients, theta, self._grid_widths)

    def _validate_positions(self, positions: object) -> mx.array:
        return _validate_positions_for_cv(positions, self.cv)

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
        return _energy_forces_from_spline(
            positions,
            cv=self.cv,
            coeffs=self._coefficients,
            grid_widths=self._grid_widths,
            cell=cell,
        )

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


def _admit_metadynamics_md(
    positions: object,
    config: SimulationConfig,
    terms: tuple[ForceTerm, ...],
    reporters: tuple[RuntimeReporter, ...],
    *,
    bias: WellTemperedMetadynamicsBias,
    pace: int,
    grid_snapshot_interval: int | None,
    neighbor_manager: NeighborListManager | None,
    cell: Cell | None,
) -> None:
    """Admit full NVT working set plus metadynamics telemetry once up front."""

    _admit_direct_md(
        positions,
        config,
        terms,
        reporters,
        neighbor_manager=neighbor_manager,
        cell=cell,
    )
    dim = bias.cv.dim
    start = int(config.initial_step)
    end = start + int(config.steps)

    def events(interval: int) -> int:
        """Count the absolute multiples of ``interval`` after the start of the run."""
        return end // interval - start // interval

    sample_count = 2 + events(int(config.sample_interval))
    hill_count = len(bias._hill_steps) + events(pace)
    snapshot_count = 2 + (0 if grid_snapshot_interval is None else events(grid_snapshot_interval))
    grid_bytes = int(bias._bias_grid.nbytes)
    extra_bytes = (
        2 * snapshot_count * grid_bytes
        + sample_count * (16 + 8 * dim)
        + hill_count * (24 + 16 * dim)
    )
    if extra_bytes > 0:
        _admission.admit(additional_bytes=int(extra_bytes))


@_admission.workspace_scope()
@_bounded_metal_md_cache()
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
    """Run Well-Tempered Metadynamics NVT with inter-deposit chunked integration.

    Splits execution at Gaussian deposit boundaries while carrying thermostat
    PRNG state, prepared force pipelines, and neighbor lists across chunks so
    compiled multi-step Langevin blocks can run between deposits without caching
    stale spline coefficients. User reporters and returned ``NVTResult`` sampled
    trajectories stay strictly at ``config.sample_interval`` even when ``pace``
    or ``grid_snapshot_interval`` differs.

    Args:
        positions: Initial atomic coordinates, shape ``(n_atoms, 3)``.
        velocities: Initial atomic velocities, shape ``(n_atoms, 3)``.
        base_force_terms: Unbiased system force term or sequence of terms.
        bias: Mutable ``WellTemperedMetadynamicsBias`` added to the force terms.
        pace: Deposit cadence in MD steps (positive integer). Hills fall on the
            absolute steps that are multiples of ``pace``, where the absolute step
            is ``config.initial_step`` plus the steps of this call. A run split
            into several calls therefore deposits the same hills as one call. A
            run that starts between two multiples deposits its first hill after
            fewer than ``pace`` steps. Earlier versions counted from the start of
            each call and deposited that hill later.
        masses: Optional per-particle masses, shape ``(n_atoms,)``.
        cell: Optional periodic cell.
        neighbor_manager: Optional neighbor-list manager.
        config: Optional simulation configuration. Defaults to ``SimulationConfig()``.
        thermostat: Optional thermostat forwarded to ``_simulate_nvt``.
        constraints: Optional distance constraints forwarded to ``_simulate_nvt``.
        reporters: Optional user reporter or sequence of reporters.
        grid_snapshot_interval: Optional step interval for recording bias grid
            snapshots (positive integer), counted in absolute steps like ``pace``.
            Defaults to ``None`` (initial and final snapshots only).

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
    need_reporter_terms = _reporters_need_energy_by_term(user_reporters)

    _admit_metadynamics_md(
        positions,
        cfg,
        (*base_terms, bias),
        user_reporters,
        bias=bias,
        pace=pace_val,
        grid_snapshot_interval=snap_interval,
        neighbor_manager=neighbor_manager,
        cell=cell,
    )

    pressure_check = _MDPressureCheck("Metadynamics")
    active_thermostat: Thermostat = LangevinThermostat() if thermostat is None else thermostat
    start_step = int(cfg.initial_step)
    start_time = float(cfg.initial_time)
    total_steps = int(cfg.steps)
    if isinstance(active_thermostat, LangevinThermostat):
        base_rng_offset = (
            start_step
            if active_thermostat.rng_step_offset is None
            else int(active_thermostat.rng_step_offset)
        )
    else:
        base_rng_offset = start_step

    first_chunk_steps = min(pace_val - start_step % pace_val, total_steps)
    max_chunk_steps = max(first_chunk_steps, min(pace_val, total_steps - first_chunk_steps))
    resolved_block_route: _LangevinBlockRoute | None = None
    if cfg.block_size > 1:
        if total_steps == 0:
            effective_block_size = 1
        elif pace_val == 1:
            effective_block_size = 1
            resolved_block_route = _LangevinBlockRoute(
                block_size=1,
                fallback_reason="metadynamics deposit pace is 1",
            )
        elif max_chunk_steps <= 1:
            effective_block_size = 1
            resolved_block_route = _LangevinBlockRoute(
                block_size=1,
                fallback_reason="single-step metadynamics chunks",
            )
        else:
            effective_block_size = min(int(cfg.block_size), max_chunk_steps)
    else:
        effective_block_size = 1

    cv_steps: list[int] = []
    cv_time: list[float] = []
    cv_values: list[np.ndarray] = []
    snapshot_steps: list[int] = [start_step]
    snapshot_time: list[float] = [start_time]
    snapshots: list[np.ndarray] = [bias.bias_grid]
    last_snapshot_step: int = start_step
    next_snap_local: int | None = (
        None if snap_interval is None else snap_interval - start_step % snap_interval
    )

    last_sample_step: int | None = None
    last_sample_cv: np.ndarray | None = None

    def _chunk_reporter(event: ReporterEvent) -> None:
        nonlocal last_sample_step, last_sample_cv
        if event.event_type == "sample":
            step = int(event.step)
            if step != last_sample_step:
                raw_cv = bias.cv.evaluate(event.state.positions, cell=cell)
                cv_val = np.asarray(
                    wrap_periodic_angle(np.asarray(raw_cv, dtype=np.float64)),
                    dtype=np.float64,
                )
                last_sample_step = step
                last_sample_cv = cv_val
                cv_steps.append(step)
                cv_time.append(float(event.time))
                cv_values.append(cv_val)
                for rep in user_reporters:
                    rep(event)
            return
        for rep in user_reporters:
            rep(event)

    _chunk_reporter._needs_energy_by_term = need_reporter_terms  # type: ignore[attr-defined]

    accumulator = _NPTSegmentAccumulator(retain_diagnostics=cfg.retain_diagnostics)
    carry = _NVTSegmentCarry()
    boundary_term_names: tuple[str, ...] | None = None
    current_positions: object = positions
    current_velocities: object = velocities
    current_masses: object | None = masses
    chunk_start_local = 0

    while accumulator.segment_count == 0 or chunk_start_local < total_steps:
        is_first_chunk = accumulator.segment_count == 0
        chunk_start_step = start_step + chunk_start_local
        # A chunk ends at the next absolute multiple of the pace, so the first and
        # the last chunk can be shorter.
        chunk_end_local = min(
            chunk_start_local + pace_val - chunk_start_step % pace_val, total_steps
        )
        chunk_steps = chunk_end_local - chunk_start_local
        is_final_chunk = chunk_end_local == total_steps
        should_deposit = chunk_steps > 0 and (start_step + chunk_end_local) % pace_val == 0

        chunk_start_time = start_time + chunk_start_local * cfg.dt
        chunk_config = replace(
            cfg,
            steps=chunk_steps,
            initial_step=chunk_start_step,
            initial_time=chunk_start_time,
            block_size=effective_block_size,
        )
        if isinstance(active_thermostat, LangevinThermostat):
            chunk_thermostat: Thermostat = replace(
                active_thermostat,
                rng_step_offset=base_rng_offset + chunk_start_local,
            )
        else:
            chunk_thermostat = active_thermostat

        frozen_bias = _FrozenMetadynamicsSplineBias.from_bias(bias)
        segment = _simulate_nvt(
            current_positions,
            current_velocities,
            masses=current_masses,
            cell=cell,
            force_terms=(*base_terms, frozen_bias),
            neighbor_manager=neighbor_manager,
            config=chunk_config,
            thermostat=chunk_thermostat,
            constraints=constraints,
            reporters=(_chunk_reporter,),
            initial_forces=None,
            initial_constraint_error=None if is_first_chunk else carry.boundary_constraint_error,
            resumed_boundary=False,
            record_initial_frame=is_first_chunk,
            record_final_frame_always=is_final_chunk,
            boundary_energy_term_names=boundary_term_names,
            segment_carry=carry,
            block_route=resolved_block_route,
            _admit_public=False,
            pressure_check=pressure_check,
        )

        if is_first_chunk and resolved_block_route is None:
            fallback_reason = segment.nonbonded_report.get("langevin_block_fallback_reason")
            resolved_block_route = _LangevinBlockRoute(
                block_size=int(segment.nonbonded_report.get("langevin_block_size", 1)),
                fallback_reason=None if fallback_reason is None else str(fallback_reason),
            )
        if boundary_term_names is None and segment.potential_energy_by_term:
            boundary_term_names = tuple(segment.potential_energy_by_term.keys())

        accumulator.add_segment(segment)

        # Snapshots strictly inside the chunk observe the constant pre-deposit grid.
        if next_snap_local is not None and snap_interval is not None:
            while next_snap_local < chunk_end_local:
                snap_step = start_step + next_snap_local
                snapshot_steps.append(snap_step)
                snapshot_time.append(start_time + next_snap_local * cfg.dt)
                snapshots.append(bias.bias_grid)
                last_snapshot_step = snap_step
                next_snap_local += snap_interval

        chunk_end_step = int(segment.final_state.step)
        chunk_end_time = float(segment.final_state.time)
        if should_deposit:
            if last_sample_step == chunk_end_step and last_sample_cv is not None:
                deposit_cv = last_sample_cv
            else:
                raw_cv = bias.cv.evaluate(segment.final_state.positions, cell=cell)
                deposit_cv = np.asarray(
                    wrap_periodic_angle(np.asarray(raw_cv, dtype=np.float64)),
                    dtype=np.float64,
                )
            bias.deposit(deposit_cv, step=chunk_end_step, time=chunk_end_time)
            # Clear cached compiled Langevin blocks so the next chunk compiles
            # against the newly deposited spline coefficients.
            carry.langevin_block_executor = None
            carry.langevin_block_signature = None

        if (
            next_snap_local is not None
            and snap_interval is not None
            and next_snap_local == chunk_end_local
        ):
            snapshot_steps.append(chunk_end_step)
            snapshot_time.append(chunk_end_time)
            snapshots.append(bias.bias_grid)
            last_snapshot_step = chunk_end_step
            next_snap_local += snap_interval

        current_positions = segment.final_state.positions
        current_velocities = segment.final_state.velocities
        current_masses = segment.final_state.masses
        if isinstance(active_thermostat, NoseHooverThermostat):
            active_thermostat = replace(
                active_thermostat,
                chain_position=float(segment.thermostat_metadata["chain_position"]),
                chain_velocity=float(segment.thermostat_metadata["chain_velocity"]),
            )
        chunk_start_local = chunk_end_local
        del segment
        if chunk_start_local >= total_steps:
            break
        # Interior evaluations use the same clock. The last step of a chunk
        # is complete only after its hill and any matching grid snapshot.
        pressure_check.before_continuation(chunk_end_step)

    _flush_reporters(user_reporters)
    nvt_result = accumulator.finalize_production()

    final_step = int(nvt_result.final_state.step)
    final_time = float(nvt_result.final_state.time)
    if last_snapshot_step != final_step:
        snapshot_steps.append(final_step)
        snapshot_time.append(final_time)
        snapshots.append(bias.bias_grid)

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
    "WELL_TEMPERED_METADYNAMICS_BIAS_STATE_SCHEMA",
    "MetadynamicsResult",
    "WellTemperedMetadynamicsBias",
    "simulate_metadynamics_nvt",
]
