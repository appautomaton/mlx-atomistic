"""Self-contained float64 molecular XC functionals and grid matrix builders."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_args

import mlx.core as mx
import numpy as np
import scipy.special

from mlx_atomistic.qc._ump2_metal import _gpu_gemm_fp32_nn
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.mol_grids import (
    GridAOCache,
    MolecularGrid,
    prepare_grid_ao_cache,
)

GridBackend = Literal["cpu", "mlx_fp32"]

__all__ = [
    "FunctionalSpec",
    "GridBackend",
    "RKSXCEval",
    "UKSXCEval",
    "build_vxc_matrix",
    "build_vxc_matrix_uks",
    "eval_xc_rks",
    "eval_xc_uks",
    "resolve_functional",
    "resolve_grid_backend",
]

_DEFAULT_DENSITY_FLOOR = 1e-15
_GRID_METAL_CACHE_LIMIT_BYTES = 64 << 20

# Slater / Dirac exchange constant C_x = (3/4) * (3/pi)^(1/3).
_SLATER_CX = 0.75 * ((3.0 / math.pi) ** (1.0 / 3.0))
# Single-spin Slater constant C_x_sigma = (3/4) * (6/pi)^(1/3).
_SLATER_CX_SPIN = 0.75 * ((6.0 / math.pi) ** (1.0 / 3.0))

# PBE exchange and correlation constants (Perdew, Burke, Ernzerhof PRL 77, 3865).
_PBE_KAPPA = 0.804
_PBE_BETA = 0.06672455060314922
_PBE_MU = _PBE_BETA * (math.pi * math.pi) / 3.0
_PBE_GAMMA = (1.0 - math.log(2.0)) / (math.pi * math.pi)
_PBE_BETA_OVER_GAMMA = _PBE_BETA / _PBE_GAMMA
_THREE_PI2_1_3 = (3.0 * math.pi * math.pi) ** (1.0 / 3.0)
_THREE_PI2_2_3 = _THREE_PI2_1_3 * _THREE_PI2_1_3

# Becke 1988 exchange constant (Becke PRA 38, 3098).
_B88_BETA = 0.0042

# VWN5 correlation parameters in Hartree (Vosko, Wilk, Nusair CJP 58, 1200).
_VWN5_P = (0.0310907, -0.10498, 3.72744, 12.9352)
_VWN5_F = (0.01554535, -0.32500, 7.06042, 18.0578)
_VWN5_A = (-1.0 / (6.0 * math.pi * math.pi), -0.00475840, 1.13107, 13.0045)
_SPIN_F_DENOM = (2.0 ** (4.0 / 3.0)) - 2.0
_SPIN_F_PP0 = 4.0 / (9.0 * ((2.0 ** (1.0 / 3.0)) - 1.0))

# PW92 LDA correlation parameters in Hartree (Perdew, Wang PRB 45, 13244).
_PW92_0 = (0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
_PW92_1 = (0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
_PW92_A = (0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)

# LYP correlation constants (Lee-Yang-Parr 1988, Miehlich-Savin-Stoll-Preussner 1989).
_LYP_A = 0.04918
_LYP_B = 0.132
_LYP_C = 0.2533
_LYP_D = 0.349
_LYP_CF = 0.3 * _THREE_PI2_2_3
_TWO_11_3 = 2.0 ** (11.0 / 3.0)

# CAM-B3LYP large-a asymptotic series coefficients for A(a) in powers of u = 1 / (2a).
_CAM_SERIES_COEFFS: tuple[tuple[int, float], ...] = tuple(
    (
        m,
        (2.0 if (m % 2 == 1) else -2.0) / float(math.factorial(m + 2) * (2 * m + 1)),
    )
    for m in range(1, 16)
)


def _require_finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


def _as_1d_f64(value: object, name: str) -> np.ndarray:
    if np.iscomplexobj(value):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if arr.ndim != 1:
        msg = f"{name} must be a 1D array, got shape {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


@dataclass(frozen=True)
class FunctionalSpec:
    """Specification for a molecular Kohn-Sham exchange-correlation functional.

    Attributes:
        name: Canonical lowercase functional name.
        is_gga: Whether the semilocal DFT part depends on density gradients.
        hf_exchange_alpha: Fraction of full-range Hartree-Fock exact exchange.
        lr_exchange_beta: Fraction of long-range attenuated Hartree-Fock exact
            exchange ``erf(omega * r12) / r12``.
        range_sep_omega_bohr_inv: Range-separation parameter ``omega`` in
            inverse Bohr (``0.0`` for global hybrids and semilocal functionals).
        slater_x_weight: Weight on Dirac-Slater LDA exchange.
        pbe_x_weight: Weight on PBE GGA exchange.
        b88_x_weight: Weight on full-range Becke88 GGA exchange (including its
            Slater local term).
        sr_b88_x_weight: Weight on short-range attenuated Becke88 exchange at
            ``range_sep_omega_bohr_inv``.
        vwn5_c_weight: Weight on Vosko-Wilk-Nusair VWN5 LDA correlation.
        pw92_c_weight: Weight on Perdew-Wang 1992 LDA correlation.
        pbe_c_weight: Weight on PBE GGA correlation (PW92 plus gradient term).
        lyp_c_weight: Weight on Lee-Yang-Parr GGA correlation.
    """

    name: str
    is_gga: bool
    hf_exchange_alpha: float
    lr_exchange_beta: float
    range_sep_omega_bohr_inv: float
    slater_x_weight: float = 0.0
    pbe_x_weight: float = 0.0
    b88_x_weight: float = 0.0
    sr_b88_x_weight: float = 0.0
    vwn5_c_weight: float = 0.0
    pw92_c_weight: float = 0.0
    pbe_c_weight: float = 0.0
    lyp_c_weight: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            msg = f"name must be a nonempty string, got {self.name!r}"
            raise ValueError(msg)
        if not isinstance(self.is_gga, bool):
            msg = f"is_gga must be a bool, got {self.is_gga!r}"
            raise ValueError(msg)

        alpha = _require_finite_real(self.hf_exchange_alpha, "hf_exchange_alpha")
        beta = _require_finite_real(self.lr_exchange_beta, "lr_exchange_beta")
        omega = _require_finite_real(self.range_sep_omega_bohr_inv, "range_sep_omega_bohr_inv")
        if omega < 0.0:
            msg = f"range_sep_omega_bohr_inv must be nonnegative, got {omega!r}"
            raise ValueError(msg)

        weights = (
            ("slater_x_weight", self.slater_x_weight),
            ("pbe_x_weight", self.pbe_x_weight),
            ("b88_x_weight", self.b88_x_weight),
            ("sr_b88_x_weight", self.sr_b88_x_weight),
            ("vwn5_c_weight", self.vwn5_c_weight),
            ("pw92_c_weight", self.pw92_c_weight),
            ("pbe_c_weight", self.pbe_c_weight),
            ("lyp_c_weight", self.lyp_c_weight),
        )
        object.__setattr__(self, "name", self.name.strip().lower())
        object.__setattr__(self, "hf_exchange_alpha", alpha)
        object.__setattr__(self, "lr_exchange_beta", beta)
        object.__setattr__(self, "range_sep_omega_bohr_inv", omega)
        for field_name, val in weights:
            object.__setattr__(self, field_name, _require_finite_real(val, field_name))

    @property
    def has_dft_xc(self) -> bool:
        """Return whether any semilocal DFT exchange or correlation term is active."""

        return bool(_xc_terms(self))


_CANONICAL_FUNCTIONALS: dict[str, FunctionalSpec] = {
    "lda": FunctionalSpec(
        name="lda",
        is_gga=False,
        hf_exchange_alpha=0.0,
        lr_exchange_beta=0.0,
        range_sep_omega_bohr_inv=0.0,
        slater_x_weight=1.0,
        vwn5_c_weight=1.0,
    ),
    "pbe": FunctionalSpec(
        name="pbe",
        is_gga=True,
        hf_exchange_alpha=0.0,
        lr_exchange_beta=0.0,
        range_sep_omega_bohr_inv=0.0,
        pbe_x_weight=1.0,
        pbe_c_weight=1.0,
    ),
    "blyp": FunctionalSpec(
        name="blyp",
        is_gga=True,
        hf_exchange_alpha=0.0,
        lr_exchange_beta=0.0,
        range_sep_omega_bohr_inv=0.0,
        b88_x_weight=1.0,
        lyp_c_weight=1.0,
    ),
    "pbe0": FunctionalSpec(
        name="pbe0",
        is_gga=True,
        hf_exchange_alpha=0.25,
        lr_exchange_beta=0.0,
        range_sep_omega_bohr_inv=0.0,
        pbe_x_weight=0.75,
        pbe_c_weight=1.0,
    ),
    "b3lyp": FunctionalSpec(
        name="b3lyp",
        is_gga=True,
        hf_exchange_alpha=0.20,
        lr_exchange_beta=0.0,
        range_sep_omega_bohr_inv=0.0,
        slater_x_weight=0.08,
        b88_x_weight=0.72,
        vwn5_c_weight=0.19,
        lyp_c_weight=0.81,
    ),
    "cam-b3lyp": FunctionalSpec(
        name="cam-b3lyp",
        is_gga=True,
        hf_exchange_alpha=0.19,
        lr_exchange_beta=0.46,
        range_sep_omega_bohr_inv=0.33,
        b88_x_weight=0.35,
        sr_b88_x_weight=0.46,
        vwn5_c_weight=0.19,
        lyp_c_weight=0.81,
    ),
    "hf": FunctionalSpec(
        name="hf",
        is_gga=False,
        hf_exchange_alpha=1.0,
        lr_exchange_beta=0.0,
        range_sep_omega_bohr_inv=0.0,
    ),
}

_FUNCTIONAL_ALIASES: dict[str, str] = {
    "lda": "lda",
    "svwn": "lda",
    "svwn5": "lda",
    "ldavwn5": "lda",
    "pbe": "pbe",
    "blyp": "blyp",
    "pbe0": "pbe0",
    "pbe1pbe": "pbe0",
    "b3lyp": "b3lyp",
    "camb3lyp": "cam-b3lyp",
    "hf": "hf",
}


def resolve_functional(functional: str | FunctionalSpec) -> FunctionalSpec:
    """Resolve a canonical functional name or `FunctionalSpec` instance.

    Supported canonical names (case-insensitive) are ``"lda"`` (alias
    ``"svwn"``), ``"pbe"``, ``"blyp"``, ``"pbe0"``, ``"b3lyp"``,
    ``"cam-b3lyp"``, and ``"hf"``.

    Args:
        functional: Functional name string or pre-built `FunctionalSpec`.

    Returns:
        Validated `FunctionalSpec` instance.

    Raises:
        ValueError: If ``functional`` is neither a recognized name nor a
            `FunctionalSpec`.
    """

    if isinstance(functional, FunctionalSpec):
        return functional
    if not isinstance(functional, str):
        msg = f"functional must be a string or FunctionalSpec, got {type(functional).__name__}"
        raise ValueError(msg)
    key = functional.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    canonical = _FUNCTIONAL_ALIASES.get(key)
    if canonical is None:
        supported = ", ".join(sorted(_CANONICAL_FUNCTIONALS))
        msg = f"unsupported XC functional {functional!r}, expected one of: {supported}"
        raise ValueError(msg)
    return _CANONICAL_FUNCTIONALS[canonical]


def resolve_grid_backend(grid_backend: GridBackend) -> GridBackend:
    """Resolve the active grid contraction backend with clean CPU fallback.

    An explicit ``"mlx_fp32"`` request selects Metal whenever
    ``mx.metal.is_available()`` is ``True`` (ignoring
    ``MLX_ATOMISTIC_DEVICE=cpu``), falling back to ``"cpu"`` only when Metal
    is genuinely unavailable.

    Args:
        grid_backend: Requested grid backend, ``"cpu"`` or ``"mlx_fp32"``.

    Returns:
        ``"mlx_fp32"`` when requested and an Apple Silicon Metal GPU is
        available, or ``"cpu"`` otherwise.

    Raises:
        ValueError: If ``grid_backend`` is neither ``"cpu"`` nor ``"mlx_fp32"``.
    """

    if not isinstance(grid_backend, str) or grid_backend not in ("cpu", "mlx_fp32"):
        msg = f"grid_backend must be 'cpu' or 'mlx_fp32', got {grid_backend!r}"
        raise ValueError(msg)
    if grid_backend == "cpu":
        return "cpu"
    if not mx.metal.is_available():
        return "cpu"
    try:
        mx.get_active_memory()
    except RuntimeError:
        return "cpu"
    return "mlx_fp32"


@dataclass(frozen=True)
class RKSXCEval:
    """Pointwise closed-shell XC energy density and partial derivatives.

    Attributes:
        exc: Energy density per unit volume ``e_xc`` of shape ``(n_pts,)``.
        v_rho: Derivative ``de_xc / drho`` of shape ``(n_pts,)``.
        v_sigma: Derivative ``de_xc / dsigma`` of shape ``(n_pts,)``.
    """

    exc: np.ndarray
    v_rho: np.ndarray
    v_sigma: np.ndarray


@dataclass(frozen=True)
class UKSXCEval:
    """Pointwise collinear spin-polarized XC energy density and derivatives.

    Attributes:
        exc: Energy density per unit volume ``e_xc`` of shape ``(n_pts,)``.
        v_rho_a: Derivative ``de_xc / drho_a`` of shape ``(n_pts,)``.
        v_rho_b: Derivative ``de_xc / drho_b`` of shape ``(n_pts,)``.
        v_sigma_aa: Derivative ``de_xc / dsigma_aa`` of shape ``(n_pts,)``.
        v_sigma_ab: Derivative ``de_xc / dsigma_ab`` of shape ``(n_pts,)``.
        v_sigma_bb: Derivative ``de_xc / dsigma_bb`` of shape ``(n_pts,)``.
    """

    exc: np.ndarray
    v_rho_a: np.ndarray
    v_rho_b: np.ndarray
    v_sigma_aa: np.ndarray
    v_sigma_ab: np.ndarray
    v_sigma_bb: np.ndarray


def _slater_x_spin(
    rho_s: np.ndarray,
    floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate single-spin Dirac-Slater exchange ``(e_x, de_x/drho_s)``."""

    n_pts = rho_s.shape[0]
    exc = np.zeros(n_pts, dtype=np.float64)
    vr = np.zeros(n_pts, dtype=np.float64)
    mask = rho_s > floor
    if not np.any(mask):
        return exc, vr
    rs = rho_s[mask]
    r13 = np.cbrt(rs)
    exc[mask] = -_SLATER_CX_SPIN * rs * r13
    vr[mask] = -(4.0 / 3.0) * _SLATER_CX_SPIN * r13
    return exc, vr


def _pbe_x_spin(
    rho_s: np.ndarray,
    sigma_ss: np.ndarray,
    floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate single-spin PBE exchange via exact spin scaling ``n = 2 * rho_s``."""

    n_pts = rho_s.shape[0]
    exc = np.zeros(n_pts, dtype=np.float64)
    vr = np.zeros(n_pts, dtype=np.float64)
    vs = np.zeros(n_pts, dtype=np.float64)
    mask = rho_s > floor
    if not np.any(mask):
        return exc, vr, vs

    n = 2.0 * rho_s[mask]
    sig_n = 4.0 * np.maximum(sigma_ss[mask], 0.0)
    n13 = np.cbrt(n)
    n43 = n * n13
    n83 = n43 * n43

    s2_denom = 4.0 * _THREE_PI2_2_3 * n83
    s2 = sig_n / s2_denom
    denom = 1.0 + (_PBE_MU / _PBE_KAPPA) * s2
    fx = 1.0 + _PBE_KAPPA - _PBE_KAPPA / denom
    dfx_ds2 = _PBE_MU / (denom * denom)

    ex_unpol = -_SLATER_CX * n43 * fx
    vn_unpol = -(4.0 / 3.0) * _SLATER_CX * n13 * (fx - 2.0 * s2 * dfx_ds2)
    vs_unpol = -(_SLATER_CX / (4.0 * _THREE_PI2_2_3)) * (dfx_ds2 / n43)

    exc[mask] = 0.5 * ex_unpol
    vr[mask] = vn_unpol
    vs[mask] = 2.0 * vs_unpol
    return exc, vr, vs


def _b88_x_spin(
    rho_s: np.ndarray,
    sigma_ss: np.ndarray,
    floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate single-spin Becke88 exchange (Slater plus B88 gradient term)."""

    n_pts = rho_s.shape[0]
    exc = np.zeros(n_pts, dtype=np.float64)
    vr = np.zeros(n_pts, dtype=np.float64)
    vs = np.zeros(n_pts, dtype=np.float64)
    mask = rho_s > floor
    if not np.any(mask):
        return exc, vr, vs

    rs = rho_s[mask]
    sig = np.maximum(sigma_ss[mask], 0.0)
    r13 = np.cbrt(rs)
    r43 = rs * r13
    x = np.sqrt(sig) / r43
    x2 = x * x
    ash = np.arcsinh(x)
    denom = 1.0 + 6.0 * _B88_BETA * x * ash
    g = (_B88_BETA * x2) / denom
    # gp_over_x = g'(x) / x remains smooth and finite as x -> 0.
    gp_over_x = (
        2.0
        * _B88_BETA
        * (1.0 + 3.0 * _B88_BETA * x * ash - (3.0 * _B88_BETA * x2) / np.sqrt(1.0 + x2))
        / (denom * denom)
    )
    x_gp = x2 * gp_over_x

    exc[mask] = -r43 * (_SLATER_CX_SPIN + g)
    vr[mask] = -(4.0 / 3.0) * _SLATER_CX_SPIN * r13 + (4.0 / 3.0) * r13 * (x_gp - g)
    vs[mask] = -0.5 * gp_over_x / r43
    return exc, vr, vs


def _cam_attenuation_and_deriv(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Hirao/Yanai short-range factor ``A(a)`` and ``A'(a)`` without cancellation."""

    out_a = np.ones_like(a, dtype=np.float64)
    out_da = np.zeros_like(a, dtype=np.float64)
    pos = a > 0.0
    if not np.any(pos):
        return out_a, out_da

    a_pos = a[pos]
    large = a_pos >= 1.5
    small = ~large

    if np.any(small):
        av = a_pos[small]
        inv_2a = 0.5 / av
        inv_4a2 = inv_2a * inv_2a
        with np.errstate(under="ignore"):
            exp_term = np.exp(-inv_4a2)
        erf_term = math.sqrt(math.pi) * scipy.special.erf(inv_2a)
        a2 = av * av
        a3 = a2 * av
        b_val = erf_term + (2.0 * av - 4.0 * a3) * exp_term - 3.0 * av + 4.0 * a3
        val = 1.0 - (8.0 / 3.0) * av * b_val
        dval = -(8.0 / 3.0) * (
            erf_term - 6.0 * av + 2.0 * av * exp_term + 16.0 * a3 * (1.0 - exp_term)
        )
        idx_s = np.flatnonzero(pos)[small]
        out_a[idx_s] = val
        out_da[idx_s] = dval

    if np.any(large):
        av = a_pos[large]
        u = 0.5 / av
        u2 = u * u
        val = np.zeros_like(av)
        dval = np.zeros_like(av)
        u2_pow = u2.copy()
        for m, coeff in _CAM_SERIES_COEFFS:
            term = coeff * u2_pow
            val += term
            dval -= (2.0 * float(m)) * term
            u2_pow *= u2
        dval /= av
        idx_l = np.flatnonzero(pos)[large]
        out_a[idx_l] = val
        out_da[idx_l] = dval

    return out_a, out_da


def _sr_b88_x_spin(
    rho_s: np.ndarray,
    sigma_ss: np.ndarray,
    omega: float,
    floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate single-spin Iikura-Yanai short-range attenuated B88 exchange."""

    if omega <= 0.0:
        return _b88_x_spin(rho_s, sigma_ss, floor)

    n_pts = rho_s.shape[0]
    exc = np.zeros(n_pts, dtype=np.float64)
    vr = np.zeros(n_pts, dtype=np.float64)
    vs = np.zeros(n_pts, dtype=np.float64)
    mask = rho_s > floor
    if not np.any(mask):
        return exc, vr, vs

    rs = rho_s[mask]
    sig = np.maximum(sigma_ss[mask], 0.0)
    r13 = np.cbrt(rs)
    r43 = rs * r13
    x = np.sqrt(sig) / r43
    x2 = x * x
    ash = np.arcsinh(x)
    denom = 1.0 + 6.0 * _B88_BETA * x * ash
    g = (_B88_BETA * x2) / denom
    gp_over_x = (
        2.0
        * _B88_BETA
        * (1.0 + 3.0 * _B88_BETA * x * ash - (3.0 * _B88_BETA * x2) / np.sqrt(1.0 + x2))
        / (denom * denom)
    )
    x_gp = x2 * gp_over_x

    e_b88 = -r43 * (_SLATER_CX_SPIN + g)
    vr_b88 = -(4.0 / 3.0) * _SLATER_CX_SPIN * r13 + (4.0 / 3.0) * r13 * (x_gp - g)
    vs_b88 = -0.5 * gp_over_x / r43

    k_sig = 2.0 * (_SLATER_CX_SPIN + g)
    dk_dr = -(8.0 / 3.0) * x_gp / rs
    dk_ds = gp_over_x / (r43 * r43)

    a_param = (omega / (6.0 * math.sqrt(math.pi))) * np.sqrt(k_sig) / r13
    da_dr = a_param * (0.5 * dk_dr / k_sig - 1.0 / (3.0 * rs))
    da_ds = a_param * (0.5 * dk_ds / k_sig)

    att, datt = _cam_attenuation_and_deriv(a_param)
    exc[mask] = e_b88 * att
    vr[mask] = vr_b88 * att + e_b88 * datt * da_dr
    vs[mask] = vs_b88 * att + e_b88 * datt * da_ds
    return exc, vr, vs


def _vwn5_aux(
    x: np.ndarray,
    params: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return VWN5 auxiliary function ``(G(x), G'(x))``."""

    a_val, x0, b_val, c_val = params
    q_val = math.sqrt(4.0 * c_val - b_val * b_val)
    big_x = x * x + b_val * x + c_val
    big_x0 = x0 * x0 + b_val * x0 + c_val
    atan_term = np.arctan(q_val / (2.0 * x + b_val))
    xm = x - x0

    val = a_val * (
        np.log((x * x) / big_x)
        + (2.0 * b_val / q_val) * atan_term
        - (b_val * x0 / big_x0)
        * (np.log((xm * xm) / big_x) + (2.0 * (b_val + 2.0 * x0) / q_val) * atan_term)
    )
    deriv = (2.0 * a_val / big_x) * (c_val / x - (b_val * x0) / xm)
    return val, deriv


def _vwn5_c_uks(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate spin-polarized VWN5 LDA correlation ``(e_c, v_rho_a, v_rho_b)``."""

    n_pts = rho_a.shape[0]
    exc = np.zeros(n_pts, dtype=np.float64)
    vra = np.zeros(n_pts, dtype=np.float64)
    vrb = np.zeros(n_pts, dtype=np.float64)

    ra = np.maximum(rho_a, 0.0)
    rb = np.maximum(rho_b, 0.0)
    rho = ra + rb
    mask = rho > floor
    if not np.any(mask):
        return exc, vra, vrb

    r = rho[mask]
    zeta = np.clip((ra[mask] - rb[mask]) / r, -1.0, 1.0)
    rs = np.cbrt(3.0 / (4.0 * math.pi * r))
    x = np.sqrt(rs)

    ec_p, dec_p = _vwn5_aux(x, _VWN5_P)
    ec_f, dec_f = _vwn5_aux(x, _VWN5_F)
    ac, dac = _vwn5_aux(x, _VWN5_A)

    opz = np.maximum(1.0 + zeta, 0.0)
    omz = np.maximum(1.0 - zeta, 0.0)
    opz13 = np.cbrt(opz)
    omz13 = np.cbrt(omz)
    f_z = (opz * opz13 + omz * omz13 - 2.0) / _SPIN_F_DENOM
    df_z = (4.0 / 3.0) * (opz13 - omz13) / _SPIN_F_DENOM

    z2 = zeta * zeta
    z3 = z2 * zeta
    z4 = z2 * z2
    ac_s = ac / _SPIN_F_PP0
    dac_s = dac / _SPIN_F_PP0
    diff_fp = ec_f - ec_p
    ddiff_fp = dec_f - dec_p

    eps_c = ec_p + ac_s * f_z * (1.0 - z4) + diff_fp * f_z * z4
    deps_dx = dec_p + dac_s * f_z * (1.0 - z4) + ddiff_fp * f_z * z4
    deps_dz = ac_s * (df_z * (1.0 - z4) - 4.0 * z3 * f_z) + diff_fp * (
        df_z * z4 + 4.0 * z3 * f_z
    )

    rho_deps_drho = -(x / 6.0) * deps_dx
    base = eps_c + rho_deps_drho
    exc[mask] = r * eps_c
    vra[mask] = base + (1.0 - zeta) * deps_dz
    vrb[mask] = base - (1.0 + zeta) * deps_dz
    return exc, vra, vrb


def _pw92_aux(
    rs: np.ndarray,
    params: tuple[float, float, float, float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return PW92 auxiliary function ``(G(r_s), dG/dr_s)``."""

    a_val, alpha1, b1, b2, b3, b4 = params
    sr = np.sqrt(rs)
    q0 = -2.0 * a_val * (1.0 + alpha1 * rs)
    q1 = 2.0 * a_val * (b1 * sr + b2 * rs + b3 * rs * sr + b4 * rs * rs)
    q1p = a_val * (b1 / sr + 2.0 * b2 + 3.0 * b3 * sr + 4.0 * b4 * rs)
    log_term = np.log1p(1.0 / q1)
    val = q0 * log_term
    deriv = -2.0 * a_val * alpha1 * log_term - (q0 * q1p) / (q1 * (q1 + 1.0))
    return val, deriv


def _pw92_eps_and_derivs(
    r: np.ndarray,
    zeta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return PW92 ``(eps_c, deps_c/drho_a, deps_c/drho_b)`` on active grid points."""

    rs = np.cbrt(3.0 / (4.0 * math.pi * r))
    ec0, dec0 = _pw92_aux(rs, _PW92_0)
    ec1, dec1 = _pw92_aux(rs, _PW92_1)
    mac, dmac = _pw92_aux(rs, _PW92_A)

    opz = np.maximum(1.0 + zeta, 0.0)
    omz = np.maximum(1.0 - zeta, 0.0)
    opz13 = np.cbrt(opz)
    omz13 = np.cbrt(omz)
    f_z = (opz * opz13 + omz * omz13 - 2.0) / _SPIN_F_DENOM
    df_z = (4.0 / 3.0) * (opz13 - omz13) / _SPIN_F_DENOM

    z2 = zeta * zeta
    z3 = z2 * zeta
    z4 = z2 * z2
    mac_s = mac / _SPIN_F_PP0
    dmac_s = dmac / _SPIN_F_PP0
    diff_10 = ec1 - ec0
    ddiff_10 = dec1 - dec0

    eps_c = ec0 - mac_s * f_z * (1.0 - z4) + diff_10 * f_z * z4
    deps_drs = dec0 - dmac_s * f_z * (1.0 - z4) + ddiff_10 * f_z * z4
    deps_dz = -mac_s * (df_z * (1.0 - z4) - 4.0 * z3 * f_z) + diff_10 * (
        df_z * z4 + 4.0 * z3 * f_z
    )
    deps_drho = -(rs / (3.0 * r)) * deps_drs
    deps_dra = deps_drho + ((1.0 - zeta) / r) * deps_dz
    deps_drb = deps_drho - ((1.0 + zeta) / r) * deps_dz
    return eps_c, deps_dra, deps_drb


def _pw92_c_uks(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate spin-polarized PW92 LDA correlation ``(e_c, v_rho_a, v_rho_b)``."""

    n_pts = rho_a.shape[0]
    exc = np.zeros(n_pts, dtype=np.float64)
    vra = np.zeros(n_pts, dtype=np.float64)
    vrb = np.zeros(n_pts, dtype=np.float64)

    ra = np.maximum(rho_a, 0.0)
    rb = np.maximum(rho_b, 0.0)
    rho = ra + rb
    mask = rho > floor
    if not np.any(mask):
        return exc, vra, vrb

    r = rho[mask]
    zeta = np.clip((ra[mask] - rb[mask]) / r, -1.0, 1.0)
    eps_c, deps_dra, deps_drb = _pw92_eps_and_derivs(r, zeta)
    exc[mask] = r * eps_c
    vra[mask] = eps_c + r * deps_dra
    vrb[mask] = eps_c + r * deps_drb
    return exc, vra, vrb


def _pbe_c_uks(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    sigma_aa: np.ndarray,
    sigma_ab: np.ndarray,
    sigma_bb: np.ndarray,
    floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate spin-polarized PBE GGA correlation energy density and derivatives."""

    n_pts = rho_a.shape[0]
    exc = np.zeros(n_pts, dtype=np.float64)
    vra = np.zeros(n_pts, dtype=np.float64)
    vrb = np.zeros(n_pts, dtype=np.float64)
    vsaa = np.zeros(n_pts, dtype=np.float64)
    vsab = np.zeros(n_pts, dtype=np.float64)
    vsbb = np.zeros(n_pts, dtype=np.float64)

    ra = np.maximum(rho_a, 0.0)
    rb = np.maximum(rho_b, 0.0)
    rho = ra + rb
    mask = rho > floor
    if not np.any(mask):
        return exc, vra, vrb, vsaa, vsab, vsbb

    r = rho[mask]
    xa = np.clip((2.0 * ra[mask]) / r, 0.0, 2.0)
    xb = np.clip((2.0 * rb[mask]) / r, 0.0, 2.0)
    zeta = np.clip((ra[mask] - rb[mask]) / r, -1.0, 1.0)
    sig_tot = np.maximum(sigma_aa[mask] + 2.0 * sigma_ab[mask] + sigma_bb[mask], 0.0)

    eps_lda, deps_dra, deps_drb = _pw92_eps_and_derivs(r, zeta)

    xa13 = np.cbrt(xa)
    xb13 = np.cbrt(xb)
    xa23 = xa13 * xa13
    xb23 = xb13 * xb13
    phi = 0.5 * (xa23 + xb23)
    phi2 = phi * phi
    phi3 = phi2 * phi

    # Algebraic form of dphi/drho_sigma avoids inf * 0 NaNs at full spin polarization.
    # The slope diverges as rho_sigma**(-1/3), so evaluate it at no less than the density
    # floor. libxc 7.2.1 does the same up to a total density of about 9 and drops the slope
    # above it. The cap at 1 leaves equal-spin points unchanged.
    x13_floor = np.cbrt(np.minimum(2.0 * floor / r, 1.0))
    xa13_safe = np.maximum(xa13, x13_floor)
    xb13_safe = np.maximum(xb13, x13_floor)
    dphi_dra = (xb / xa13_safe - xb23) / (3.0 * r)
    dphi_drb = (xa / xb13_safe - xa23) / (3.0 * r)

    r13 = np.cbrt(r)
    r73 = r * r * r13
    dt2_dsig = math.pi / (16.0 * phi2 * _THREE_PI2_1_3 * r73)
    t2 = sig_tot * dt2_dsig

    e_a = -eps_lda / (_PBE_GAMMA * phi3)
    with np.errstate(over="ignore"):
        exp_m1 = np.where(e_a < 500.0, np.expm1(e_a), np.inf)
    a_val = np.where(exp_m1 > 0.0, _PBE_BETA_OVER_GAMMA / exp_m1, 0.0)
    da_dea = -a_val * (1.0 + (_PBE_GAMMA / _PBE_BETA) * a_val)

    y = a_val * t2
    dq = 1.0 + y + y * y
    q_val = (1.0 + y) / dq
    w_val = 1.0 + _PBE_BETA_OVER_GAMMA * t2 * q_val
    h_val = _PBE_GAMMA * phi3 * np.log(w_val)

    dw_dt2 = _PBE_BETA_OVER_GAMMA * (1.0 + 2.0 * y) / (dq * dq)
    dw_da = -_PBE_BETA_OVER_GAMMA * (t2 * t2) * y * (2.0 + y) / (dq * dq)

    dh_dt2 = (_PBE_GAMMA * phi3 / w_val) * dw_dt2
    dh_deps = -(dw_da * da_dea) / w_val
    dh_dphi = (3.0 * h_val - 3.0 * eps_lda * dh_deps) / phi

    eps_tot = eps_lda + h_val
    one_plus_dh_deps = 1.0 + dh_deps
    phi_coeff = dh_dphi - (2.0 * t2 / phi) * dh_dt2
    t2_rho_term = -(7.0 / 3.0) * t2 * dh_dt2

    exc[mask] = r * eps_tot
    vra[mask] = eps_tot + r * (one_plus_dh_deps * deps_dra + phi_coeff * dphi_dra) + t2_rho_term
    vrb[mask] = eps_tot + r * (one_plus_dh_deps * deps_drb + phi_coeff * dphi_drb) + t2_rho_term

    vs_tot = r * dh_dt2 * dt2_dsig
    vsaa[mask] = vs_tot
    vsab[mask] = 2.0 * vs_tot
    vsbb[mask] = vs_tot
    return exc, vra, vrb, vsaa, vsab, vsbb


def _lyp_c_uks(
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    sigma_aa: np.ndarray,
    sigma_ab: np.ndarray,
    sigma_bb: np.ndarray,
    floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Miehlich-Savin-Stoll-Preussner spin-polarized LYP correlation."""

    n_pts = rho_a.shape[0]
    exc = np.zeros(n_pts, dtype=np.float64)
    vra = np.zeros(n_pts, dtype=np.float64)
    vrb = np.zeros(n_pts, dtype=np.float64)
    vsaa = np.zeros(n_pts, dtype=np.float64)
    vsab = np.zeros(n_pts, dtype=np.float64)
    vsbb = np.zeros(n_pts, dtype=np.float64)

    ra = np.maximum(rho_a, 0.0)
    rb = np.maximum(rho_b, 0.0)
    rho = ra + rb
    mask = rho > floor
    if not np.any(mask):
        return exc, vra, vrb, vsaa, vsab, vsbb

    r = rho[mask]
    a_d = ra[mask]
    b_d = rb[mask]
    s_aa = np.maximum(sigma_aa[mask], 0.0)
    s_ab = sigma_ab[mask]
    s_bb = np.maximum(sigma_bb[mask], 0.0)

    r13 = np.cbrt(r)
    z = 1.0 / r13
    dd = 1.0 + _LYP_D * z
    inv_r = 1.0 / r
    inv_r2 = inv_r * inv_r

    with np.errstate(under="ignore"):
        exp_cz = np.exp(-_LYP_C * z)
    r11_3 = (r * r * r) * (r13 * r13)
    omega = exp_cz / (dd * r11_3)
    delta = _LYP_C * z + (_LYP_D * z) / dd
    domega = omega * (delta - 11.0) * (inv_r / 3.0)
    ddelta = -(inv_r / 3.0) * (_LYP_C * z + (_LYP_D * z) / (dd * dd))

    ab_prod = a_d * b_d
    # Local term e0 = -4 * a * rho_a * rho_b / (rho * dd).
    q0 = inv_r / dd
    e0 = -4.0 * _LYP_A * ab_prod * q0
    q0_fac = (1.0 + (2.0 / 3.0) * _LYP_D * z) * q0
    de0_da = -4.0 * _LYP_A * q0 * (b_d - ab_prod * q0_fac)
    de0_db = -4.0 * _LYP_A * q0 * (a_d - ab_prod * q0_fac)

    # Kinetic local term: -a * b * 2^(11/3) * C_F * omega * ra * rb * (ra^(8/3) + rb^(8/3)).
    a13 = np.cbrt(a_d)
    b13 = np.cbrt(b_d)
    a83 = (a_d * a_d) * (a13 * a13)
    b83 = (b_d * b_d) * (b13 * b13)
    k1 = -_LYP_A * _LYP_B * _TWO_11_3 * _LYP_CF
    sum83 = a83 + b83
    e1 = k1 * omega * ab_prod * sum83
    de1_da = k1 * (
        domega * ab_prod * sum83 + omega * ((11.0 / 3.0) * a83 * b_d + b_d * b83)
    )
    de1_db = k1 * (
        domega * ab_prod * sum83 + omega * ((11.0 / 3.0) * b83 * a_d + a_d * a83)
    )

    # Gradient invariant coefficients c_aa, c_bb, c_ab.
    ab_coeff = -_LYP_A * _LYP_B
    frac_a = a_d * inv_r
    frac_b = b_d * inv_r
    dm11 = delta - 11.0

    f_a = 1.0 - 3.0 * delta - dm11 * frac_a
    df_a_da = -ddelta * (3.0 + frac_a) - dm11 * (b_d * inv_r2)
    df_a_db = -ddelta * (3.0 + frac_a) + dm11 * (a_d * inv_r2)
    a_aa = (1.0 / 9.0) * ab_prod * f_a - b_d * b_d
    da_aa_da = (1.0 / 9.0) * b_d * f_a + (1.0 / 9.0) * ab_prod * df_a_da
    da_aa_db = (1.0 / 9.0) * a_d * f_a + (1.0 / 9.0) * ab_prod * df_a_db - 2.0 * b_d
    c_aa = ab_coeff * omega * a_aa
    dc_aa_da = ab_coeff * (domega * a_aa + omega * da_aa_da)
    dc_aa_db = ab_coeff * (domega * a_aa + omega * da_aa_db)

    f_b = 1.0 - 3.0 * delta - dm11 * frac_b
    df_b_db = -ddelta * (3.0 + frac_b) - dm11 * (a_d * inv_r2)
    df_b_da = -ddelta * (3.0 + frac_b) + dm11 * (b_d * inv_r2)
    a_bb = (1.0 / 9.0) * ab_prod * f_b - a_d * a_d
    da_bb_db = (1.0 / 9.0) * a_d * f_b + (1.0 / 9.0) * ab_prod * df_b_db
    da_bb_da = (1.0 / 9.0) * b_d * f_b + (1.0 / 9.0) * ab_prod * df_b_da - 2.0 * a_d
    c_bb = ab_coeff * omega * a_bb
    dc_bb_da = ab_coeff * (domega * a_bb + omega * da_bb_da)
    dc_bb_db = ab_coeff * (domega * a_bb + omega * da_bb_db)

    t47 = 47.0 - 7.0 * delta
    a_ab = (1.0 / 9.0) * ab_prod * t47 - (4.0 / 3.0) * r * r
    da_ab_da = (1.0 / 9.0) * b_d * t47 - (7.0 / 9.0) * ab_prod * ddelta - (8.0 / 3.0) * r
    da_ab_db = (1.0 / 9.0) * a_d * t47 - (7.0 / 9.0) * ab_prod * ddelta - (8.0 / 3.0) * r
    c_ab = ab_coeff * omega * a_ab
    dc_ab_da = ab_coeff * (domega * a_ab + omega * da_ab_da)
    dc_ab_db = ab_coeff * (domega * a_ab + omega * da_ab_db)

    exc[mask] = e0 + e1 + c_aa * s_aa + c_ab * s_ab + c_bb * s_bb
    vra[mask] = de0_da + de1_da + dc_aa_da * s_aa + dc_ab_da * s_ab + dc_bb_da * s_bb
    vrb[mask] = de0_db + de1_db + dc_aa_db * s_aa + dc_ab_db * s_ab + dc_bb_db * s_bb
    vsaa[mask] = c_aa
    vsab[mask] = c_ab
    vsbb[mask] = c_bb
    return exc, vra, vrb, vsaa, vsab, vsbb


_SigmaDerivatives = tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]

# What the molecular grid code can pass to a formula. "sigma" stands for the products of the
# spin density gradients, and "omega" for the range-separation parameter.
_XC_INPUTS = frozenset({"rho", "sigma", "omega"})

# What a caller can ask of a functional.
#
# "potential": the energy density and all of its first derivatives, by both spin densities and
#     by the three gradient products, at any two spin densities. The formulas return it.
# "singlet", "triplet": how the potential of a closed shell changes if both spin densities change
#     equally or oppositely. Each is a derivative along one direction, not the full tensor.
# "collinear": every second derivative by the two spin densities and three gradient products,
#     where both spin densities exceed the density floor. Derivatives by a smaller spin density
#     are set to zero, so the response of an empty spin is incomplete.
# "spin_flip": the difference between the potentials of the two spins, divided by the spin
#     density. It is no second derivative. Where the spins balance, its limit is "triplet".
#
# The response kernels get all but the first from finite differences or quotients of the
# potential. Third derivatives are no request, because the RI-TDA gradient takes those itself.
_XCRequest = Literal["potential", "singlet", "triplet", "collinear", "spin_flip"]
_XC_REQUESTS: frozenset[_XCRequest] = frozenset(get_args(_XCRequest))

# What the response kernels evaluate to serve a request. The spin-flip kernel uses the triplet
# kernel where the spins balance.
_XC_PREREQUISITES: dict[_XCRequest, tuple[_XCRequest, ...]] = {
    "potential": (),
    "singlet": ("potential",),
    "triplet": ("potential",),
    "collinear": ("potential",),
    "spin_flip": ("potential", "triplet"),
}


@dataclass(frozen=True)
class _XCComponent:
    """One semilocal term of the molecular functionals and what its formula supports.

    A formula returns the energy density and its first derivatives in float64. The
    ``is_gga`` flag of a functional does not change what a term can use. If it is ``False``,
    a term with the input ``"sigma"`` is evaluated at zero gradient.

    Attributes:
        weight_field: Field of `FunctionalSpec` that holds the weight of the term.
        formula: Pointwise formula. It takes the inputs in order, then the density floor.
        inputs: Quantities that the formula depends on.
        couples_spins: Whether the formula takes both spins at once. Otherwise it takes one,
            and the term is the sum over the two spins.
        supports: Requests that the term can serve. A term must name each response request,
            since none of them follows from another.
    """

    weight_field: str
    formula: Callable[..., tuple[np.ndarray, ...]]
    inputs: tuple[str, ...]
    couples_spins: bool
    supports: frozenset[_XCRequest] = frozenset({"potential"})

    def evaluate(
        self,
        rho: tuple[np.ndarray, np.ndarray],
        sigma: tuple[np.ndarray, np.ndarray, np.ndarray],
        omega: float,
        floor: float,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], _SigmaDerivatives]:
        """Return the energy density and its derivatives by ``rho`` and by ``sigma``.

        ``sigma`` holds the ``aa``, ``ab`` and ``bb`` gradient products. A derivative by
        ``sigma`` is ``None`` if the term does not depend on that product.
        """

        def call(rho_in: tuple[np.ndarray, ...], sigma_in: tuple[np.ndarray, ...]) -> list:
            given = {"rho": rho_in, "sigma": sigma_in, "omega": (omega,)}
            return list(self.formula(*(x for name in self.inputs for x in given[name]), floor))

        if self.couples_spins:
            exc, v_a, v_b, *v_sigma = call(rho, sigma)
            return exc, (v_a, v_b), tuple(v_sigma) if v_sigma else (None, None, None)
        e_a, v_a, *v_aa = call(rho[:1], sigma[:1])
        e_b, v_b, *v_bb = call(rho[1:], sigma[2:])
        v_sigma = (v_aa[0], None, v_bb[0]) if v_aa else (None, None, None)
        return e_a + e_b, (v_a, v_b), v_sigma


# Terms are summed in this order, which fixes the rounding of the result.
_XC_COMPONENTS: tuple[_XCComponent, ...] = (
    _XCComponent(
        "slater_x_weight",
        _slater_x_spin,
        ("rho",),
        couples_spins=False,
        supports=_XC_REQUESTS,
    ),
    _XCComponent(
        "pbe_x_weight",
        _pbe_x_spin,
        ("rho", "sigma"),
        couples_spins=False,
        supports=_XC_REQUESTS,
    ),
    _XCComponent(
        "b88_x_weight",
        _b88_x_spin,
        ("rho", "sigma"),
        couples_spins=False,
        supports=_XC_REQUESTS,
    ),
    _XCComponent(
        "sr_b88_x_weight",
        _sr_b88_x_spin,
        ("rho", "sigma", "omega"),
        couples_spins=False,
        supports=_XC_REQUESTS,
    ),
    _XCComponent(
        "vwn5_c_weight",
        _vwn5_c_uks,
        ("rho",),
        couples_spins=True,
        supports=_XC_REQUESTS,
    ),
    _XCComponent(
        "pw92_c_weight",
        _pw92_c_uks,
        ("rho",),
        couples_spins=True,
        supports=_XC_REQUESTS,
    ),
    # Its potential diverges where one of the two spin densities vanishes. The solvers that this
    # affects check their own results for it.
    _XCComponent(
        "pbe_c_weight",
        _pbe_c_uks,
        ("rho", "sigma"),
        couples_spins=True,
        supports=_XC_REQUESTS,
    ),
    _XCComponent(
        "lyp_c_weight",
        _lyp_c_uks,
        ("rho", "sigma"),
        couples_spins=True,
        supports=_XC_REQUESTS,
    ),
)


def _xc_terms(spec: FunctionalSpec) -> tuple[tuple[float, _XCComponent], ...]:
    """Return the weight and component of every semilocal term with a nonzero weight."""

    return tuple(
        (weight, component)
        for component in _XC_COMPONENTS
        if (weight := getattr(spec, component.weight_field)) != 0.0
    )


def _require_xc_support(
    spec: FunctionalSpec, request: _XCRequest
) -> tuple[tuple[float, _XCComponent], ...]:
    """Return the active terms of ``spec`` after checking that all of them serve ``request``.

    A term must also support the prerequisites of ``request``. A functional without semilocal
    terms, such as Hartree-Fock, supports every request.

    Raises:
        ValueError: If a term needs an input that the grid code does not provide, or does not
            support ``request`` or one of its prerequisites.
    """

    terms = _xc_terms(spec)
    for _, component in terms:
        term = component.weight_field.removesuffix("_weight")
        unknown = sorted(set(component.inputs) - _XC_INPUTS)
        if unknown:
            msg = (
                f"functional {spec.name!r} needs {', '.join(unknown)} for its {term} term, "
                "which the molecular grid code does not provide"
            )
            raise ValueError(msg)
        for needed in (request, *_XC_PREREQUISITES[request]):
            if needed not in component.supports:
                reason = "" if needed == request else f", which {request!r} needs"
                msg = (
                    f"the {term} term of functional {spec.name!r} does not support the XC "
                    f"request {needed!r}{reason}"
                )
                raise ValueError(msg)
    return terms


def eval_xc_uks(
    functional: str | FunctionalSpec,
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    sigma_aa: np.ndarray | None = None,
    sigma_ab: np.ndarray | None = None,
    sigma_bb: np.ndarray | None = None,
    *,
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
) -> UKSXCEval:
    """Evaluate collinear spin-polarized molecular XC energy density and derivatives.

    Args:
        functional: Canonical functional name or `FunctionalSpec`.
        rho_a: Alpha electron density of shape ``(n_pts,)``.
        rho_b: Beta electron density of shape ``(n_pts,)``.
        sigma_aa: Optional ``|grad rho_a|^2`` of shape ``(n_pts,)`` (required
            for GGA functionals).
        sigma_ab: Optional ``grad rho_a . grad rho_b`` of shape ``(n_pts,)``
            (required for GGA functionals).
        sigma_bb: Optional ``|grad rho_b|^2`` of shape ``(n_pts,)`` (required
            for GGA functionals).
        density_floor: Positive density threshold below which grid points are
            masked to zero to prevent ``0/0`` NaNs. PBE correlation also uses
            it as the smallest spin density in its spin-polarization slope,
            which would otherwise diverge. Defaults to ``1e-15``.

    Returns:
        `UKSXCEval` holding float64 ``exc``, ``v_rho_a``, ``v_rho_b``,
        ``v_sigma_aa``, ``v_sigma_ab``, and ``v_sigma_bb``.

    Raises:
        ValueError: If inputs have mismatched shapes, non-finite entries,
            missing GGA gradients, or invalid ``density_floor``.
    """

    spec = resolve_functional(functional)
    terms = _require_xc_support(spec, "potential")
    floor = _require_finite_real(density_floor, "density_floor")
    if floor <= 0.0:
        msg = f"density_floor must be strictly positive, got {density_floor!r}"
        raise ValueError(msg)

    ra = _as_1d_f64(rho_a, "rho_a")
    rb = _as_1d_f64(rho_b, "rho_b")
    n_pts = int(ra.shape[0])
    if rb.shape != (n_pts,):
        msg = f"rho_b must have shape ({n_pts},), got {rb.shape}"
        raise ValueError(msg)

    if spec.is_gga:
        if sigma_aa is None or sigma_ab is None or sigma_bb is None:
            msg = f"GGA functional {spec.name!r} requires sigma_aa, sigma_ab, and sigma_bb"
            raise ValueError(msg)
        s_aa = _as_1d_f64(sigma_aa, "sigma_aa")
        s_ab = _as_1d_f64(sigma_ab, "sigma_ab")
        s_bb = _as_1d_f64(sigma_bb, "sigma_bb")
        if s_aa.shape != (n_pts,) or s_ab.shape != (n_pts,) or s_bb.shape != (n_pts,):
            msg = "sigma_aa, sigma_ab, and sigma_bb must match rho_a shape"
            raise ValueError(msg)
    else:
        s_aa = np.zeros(n_pts, dtype=np.float64)
        s_ab = np.zeros(n_pts, dtype=np.float64)
        s_bb = np.zeros(n_pts, dtype=np.float64)

    exc = np.zeros(n_pts, dtype=np.float64)
    vra = np.zeros(n_pts, dtype=np.float64)
    vrb = np.zeros(n_pts, dtype=np.float64)
    vsaa = np.zeros(n_pts, dtype=np.float64)
    vsab = np.zeros(n_pts, dtype=np.float64)
    vsbb = np.zeros(n_pts, dtype=np.float64)

    if n_pts == 0:
        return UKSXCEval(exc, vra, vrb, vsaa, vsab, vsbb)

    omega = spec.range_sep_omega_bohr_inv
    for w, component in terms:
        e_term, v_rho, v_sigma = component.evaluate((ra, rb), (s_aa, s_ab, s_bb), omega, floor)
        exc += w * e_term
        vra += w * v_rho[0]
        vrb += w * v_rho[1]
        for total, part in zip((vsaa, vsab, vsbb), v_sigma, strict=True):
            if part is not None:
                total += w * part

    return UKSXCEval(exc, vra, vrb, vsaa, vsab, vsbb)


def eval_xc_rks(
    functional: str | FunctionalSpec,
    rho: np.ndarray,
    sigma: np.ndarray | None = None,
    *,
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
) -> RKSXCEval:
    """Evaluate closed-shell molecular XC energy density and partial derivatives.

    Reduces identically to the unpolarized limit of `eval_xc_uks` at
    ``rho_a = rho_b = rho / 2`` and ``sigma_aa = sigma_ab = sigma_bb = sigma / 4``,
    guaranteeing exact consistency between closed-shell RKS and spin-zero UKS.

    Args:
        functional: Canonical functional name or `FunctionalSpec`.
        rho: Total electron density of shape ``(n_pts,)``.
        sigma: Optional squared density gradient ``|grad rho|^2`` of shape
            ``(n_pts,)`` (required for GGA functionals).
        density_floor: Positive density threshold below which grid points are
            masked to zero. Defaults to ``1e-15``.

    Returns:
        `RKSXCEval` holding float64 ``exc``, ``v_rho``, and ``v_sigma``.

    Raises:
        ValueError: If inputs have invalid shapes, non-finite values, or
            missing GGA gradients.
    """

    spec = resolve_functional(functional)
    floor = _require_finite_real(density_floor, "density_floor")
    if floor <= 0.0:
        msg = f"density_floor must be strictly positive, got {density_floor!r}"
        raise ValueError(msg)

    rho_arr = _as_1d_f64(rho, "rho")
    n_pts = int(rho_arr.shape[0])
    if spec.is_gga:
        if sigma is None:
            msg = f"GGA functional {spec.name!r} requires sigma"
            raise ValueError(msg)
        sig_arr = _as_1d_f64(sigma, "sigma")
        if sig_arr.shape != (n_pts,):
            msg = f"sigma must have shape ({n_pts},), got {sig_arr.shape}"
            raise ValueError(msg)
        sig_q = 0.25 * sig_arr
    else:
        sig_q = None

    half_rho = 0.5 * rho_arr
    uks = eval_xc_uks(
        spec,
        half_rho,
        half_rho,
        sigma_aa=sig_q,
        sigma_ab=sig_q,
        sigma_bb=sig_q,
        density_floor=0.5 * floor,
    )
    v_rho = 0.5 * (uks.v_rho_a + uks.v_rho_b)
    v_sigma = 0.25 * (uks.v_sigma_aa + uks.v_sigma_ab + uks.v_sigma_bb)
    return RKSXCEval(exc=uks.exc, v_rho=v_rho, v_sigma=v_sigma)


def _validate_density_matrix(density: np.ndarray, n_ao: int, name: str) -> np.ndarray:
    if np.iscomplexobj(density):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(density)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if arr.shape != (n_ao, n_ao):
        msg = f"{name} must have shape {(n_ao, n_ao)}, got {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return 0.5 * (arr + arr.T)


def _chunk_density_and_grad_cpu(
    ao_blk: np.ndarray,
    d_sym: np.ndarray,
    *,
    is_gga: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    if is_gga:
        chi = ao_blk[0]
        f_mat = chi @ d_sym
        rho = np.einsum("gi,gi->g", f_mat, chi)
        gx = 2.0 * np.einsum("gi,gi->g", f_mat, ao_blk[1])
        gy = 2.0 * np.einsum("gi,gi->g", f_mat, ao_blk[2])
        gz = 2.0 * np.einsum("gi,gi->g", f_mat, ao_blk[3])
        return rho, np.column_stack((gx, gy, gz))
    f_mat = ao_blk @ d_sym
    rho = np.einsum("gi,gi->g", f_mat, ao_blk)
    return rho, None


def _chunk_vxc_cpu(
    ao_blk: np.ndarray,
    weights: np.ndarray,
    v_rho: np.ndarray,
    grad_coeff: np.ndarray | None,
    *,
    is_gga: bool,
) -> np.ndarray:
    if is_gga:
        assert grad_coeff is not None
        chi = ao_blk[0]
        w_ao = (0.5 * weights * v_rho)[:, None] * chi
        w_ao += grad_coeff[:, 0:1] * ao_blk[1]
        w_ao += grad_coeff[:, 1:2] * ao_blk[2]
        w_ao += grad_coeff[:, 2:3] * ao_blk[3]
        return chi.T @ w_ao
    w_ao = (0.5 * weights * v_rho)[:, None] * ao_blk
    return ao_blk.T @ w_ao


def _chunk_density_and_grad_metal_fp32(
    ao_blk: np.ndarray,
    d_gpu: mx.array,
    *,
    is_gga: bool,
) -> tuple[np.ndarray, np.ndarray | None, mx.array, mx.array | None]:
    with mx.stream(mx.gpu):
        if is_gga:
            chi_gpu = mx.array(np.ascontiguousarray(ao_blk[0], dtype=np.float32), dtype=mx.float32)
            dchi_gpu = mx.array(
                np.ascontiguousarray(ao_blk[1:4], dtype=np.float32), dtype=mx.float32
            )
            f_gpu = _gpu_gemm_fp32_nn(chi_gpu, d_gpu)
            rho_gpu = mx.sum(f_gpu * chi_gpu, axis=1)
            gx_gpu = 2.0 * mx.sum(f_gpu * dchi_gpu[0], axis=1)
            gy_gpu = 2.0 * mx.sum(f_gpu * dchi_gpu[1], axis=1)
            gz_gpu = 2.0 * mx.sum(f_gpu * dchi_gpu[2], axis=1)
            grad_gpu = mx.stack([gx_gpu, gy_gpu, gz_gpu], axis=1)
            mx.eval(rho_gpu, grad_gpu)
            return (
                np.asarray(rho_gpu, dtype=np.float64),
                np.asarray(grad_gpu, dtype=np.float64),
                chi_gpu,
                dchi_gpu,
            )
        chi_gpu = mx.array(np.ascontiguousarray(ao_blk, dtype=np.float32), dtype=mx.float32)
        f_gpu = _gpu_gemm_fp32_nn(chi_gpu, d_gpu)
        rho_gpu = mx.sum(f_gpu * chi_gpu, axis=1)
        mx.eval(rho_gpu)
        return np.asarray(rho_gpu, dtype=np.float64), None, chi_gpu, None


def _chunk_contract_ao_metal_fp32(
    chi_gpu: mx.array,
    dchi_gpu: mx.array | None,
    weights: np.ndarray,
    v_rho: np.ndarray,
    grad_coeff: np.ndarray | None,
    *,
    is_gga: bool,
    chi_t_gpu: mx.array | None = None,
) -> np.ndarray:
    """Contract on the caller's current stream, reusing a transpose across spin channels."""

    a_gpu = mx.array(
        np.ascontiguousarray(0.5 * weights * v_rho, dtype=np.float32),
        dtype=mx.float32,
    )
    w_gpu = a_gpu[:, None] * chi_gpu
    if is_gga:
        assert dchi_gpu is not None and grad_coeff is not None
        b_gpu = mx.array(np.ascontiguousarray(grad_coeff, dtype=np.float32), dtype=mx.float32)
        w_gpu = (
            w_gpu
            + b_gpu[:, 0:1] * dchi_gpu[0]
            + b_gpu[:, 1:2] * dchi_gpu[1]
            + b_gpu[:, 2:3] * dchi_gpu[2]
        )
    if chi_t_gpu is None:
        chi_t_gpu = mx.contiguous(mx.transpose(chi_gpu))
    m_gpu = _gpu_gemm_fp32_nn(chi_t_gpu, w_gpu)
    mx.eval(m_gpu)
    return np.asarray(m_gpu, dtype=np.float64)


def build_vxc_matrix(
    basis: BasisSet,
    grid: MolecularGrid,
    density: np.ndarray,
    functional: str | FunctionalSpec,
    *,
    ao_cache: GridAOCache | None = None,
    grid_backend: GridBackend = "cpu",
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
) -> tuple[float, np.ndarray, float]:
    """Assemble the closed-shell XC energy, potential matrix ``V_xc``, and electron count.

    Evaluates ``E_xc = sum_g w_g e_xc(rho_g, sigma_g)`` and
    ``V_xc[mu, nu] = sum_g w_g [v_rho chi_mu chi_nu + 2 v_sigma grad_rho . grad(chi_mu chi_nu)]``
    in bounded grid chunks. Pointwise XC evaluation always runs in CPU float64.
    When ``grid_backend="mlx_fp32"`` and Metal is available, batched AO density
    and matrix-assembly products run on Metal GPU in FP32 with float64 host
    accumulation and strict ``mx.set_cache_limit`` restoration.

    Args:
        basis: Validated orbital `BasisSet`.
        grid: Validated `MolecularGrid`.
        density: Closed-shell AO density matrix ``(n_ao, n_ao)``.
        functional: Canonical functional name or `FunctionalSpec`.
        ao_cache: Optional precomputed `GridAOCache` reused across SCF steps.
        grid_backend: Matrix contraction backend, ``"cpu"`` (default) or
            ``"mlx_fp32"``.
        density_floor: Positive density threshold masking tiny tail points.
            Defaults to ``1e-15``.

    Returns:
        Tuple ``(xc_energy, v_xc_matrix, integrated_electrons)`` where
        ``v_xc_matrix`` is a contiguous symmetric float64 array of shape
        ``(n_ao, n_ao)``.

    Raises:
        ValueError: If inputs have invalid types, shapes, or parameters.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid, got {type(grid).__name__}"
        raise ValueError(msg)
    spec = resolve_functional(functional)
    # Refuse an unsupported functional before the AO values are computed.
    has_xc = bool(_require_xc_support(spec, "potential"))
    resolved_gb = resolve_grid_backend(grid_backend)
    n_ao = basis.n_ao
    d_sym = _validate_density_matrix(density, n_ao, "density")

    deriv = 1 if spec.is_gga else 0
    if (
        ao_cache is not None
        and ao_cache.deriv >= deriv
        and ao_cache.grid is grid
        and ao_cache.basis is basis
    ):
        cache = ao_cache
        use_ao_deriv = cache.deriv
    else:
        cache = prepare_grid_ao_cache(basis, grid, deriv=deriv)
        use_ao_deriv = deriv

    e_xc = 0.0
    n_elec = 0.0
    v_acc = np.zeros((n_ao, n_ao), dtype=np.float64)

    if resolved_gb == "mlx_fp32":
        prev_cache = mx.set_cache_limit(_GRID_METAL_CACHE_LIMIT_BYTES)
        try:
            with mx.stream(mx.gpu):
                d_gpu = mx.array(np.ascontiguousarray(d_sym, dtype=np.float32), dtype=mx.float32)
                for w_blk, ao_raw in cache.iter_batches():
                    ao_blk = ao_raw[0] if (not spec.is_gga and use_ao_deriv == 1) else ao_raw
                    rho, grad, chi_gpu, dchi_gpu = _chunk_density_and_grad_metal_fp32(
                        ao_blk,
                        d_gpu,
                        is_gga=spec.is_gga,
                    )
                    n_elec += float(np.dot(w_blk, rho))
                    if not has_xc:
                        continue
                    sigma = (
                        np.sum(grad * grad, axis=1)
                        if (spec.is_gga and grad is not None)
                        else None
                    )
                    xc = eval_xc_rks(spec, rho, sigma=sigma, density_floor=density_floor)
                    e_xc += float(np.dot(w_blk, xc.exc))
                    grad_coeff = (
                        (2.0 * w_blk * xc.v_sigma)[:, None] * grad
                        if (spec.is_gga and grad is not None)
                        else None
                    )
                    v_acc += _chunk_contract_ao_metal_fp32(
                        chi_gpu,
                        dchi_gpu,
                        w_blk,
                        xc.v_rho,
                        grad_coeff,
                        is_gga=spec.is_gga,
                    )
                del d_gpu
        finally:
            mx.set_cache_limit(prev_cache)
    else:
        for w_blk, ao_raw in cache.iter_batches():
            ao_blk = ao_raw[0] if (not spec.is_gga and use_ao_deriv == 1) else ao_raw
            rho, grad = _chunk_density_and_grad_cpu(ao_blk, d_sym, is_gga=spec.is_gga)
            n_elec += float(np.dot(w_blk, rho))
            if not has_xc:
                continue
            sigma = np.sum(grad * grad, axis=1) if (spec.is_gga and grad is not None) else None
            xc = eval_xc_rks(spec, rho, sigma=sigma, density_floor=density_floor)
            e_xc += float(np.dot(w_blk, xc.exc))
            grad_coeff = (
                (2.0 * w_blk * xc.v_sigma)[:, None] * grad
                if (spec.is_gga and grad is not None)
                else None
            )
            v_acc += _chunk_vxc_cpu(
                ao_blk,
                w_blk,
                xc.v_rho,
                grad_coeff,
                is_gga=spec.is_gga,
            )

    v_xc = np.ascontiguousarray(v_acc + v_acc.T, dtype=np.float64)
    return e_xc, v_xc, n_elec


def build_vxc_matrix_uks(
    basis: BasisSet,
    grid: MolecularGrid,
    density_alpha: np.ndarray,
    density_beta: np.ndarray,
    functional: str | FunctionalSpec,
    *,
    ao_cache: GridAOCache | None = None,
    grid_backend: GridBackend = "cpu",
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Assemble spin-polarized XC energy, potentials ``(V_xc_a, V_xc_b)``, and electron count.

    Evaluates spin-resolved densities and gradients in bounded grid chunks,
    computes float64 pointwise XC derivatives via `eval_xc_uks`, and contracts
    symmetric ``(V_xc_a, V_xc_b)`` matrices using
    ``b_a = w_g * (2 v_sigma_aa grad_rho_a + v_sigma_ab grad_rho_b)`` and
    ``b_b = w_g * (2 v_sigma_bb grad_rho_b + v_sigma_ab grad_rho_a)``.

    Args:
        basis: Validated orbital `BasisSet`.
        grid: Validated `MolecularGrid`.
        density_alpha: Alpha spin AO density matrix ``(n_ao, n_ao)``.
        density_beta: Beta spin AO density matrix ``(n_ao, n_ao)``.
        functional: Canonical functional name or `FunctionalSpec`.
        ao_cache: Optional precomputed `GridAOCache` reused across SCF steps.
        grid_backend: Matrix contraction backend, ``"cpu"`` (default) or
            ``"mlx_fp32"``.
        density_floor: Positive density threshold masking tiny tail points.
            Defaults to ``1e-15``.

    Returns:
        Tuple ``(xc_energy, v_xc_alpha, v_xc_beta, integrated_electrons)`` with
        contiguous symmetric float64 matrices of shape ``(n_ao, n_ao)``.

    Raises:
        ValueError: If inputs have invalid types, shapes, or parameters.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid, got {type(grid).__name__}"
        raise ValueError(msg)
    spec = resolve_functional(functional)
    # Refuse an unsupported functional before the AO values are computed.
    has_xc = bool(_require_xc_support(spec, "potential"))
    resolved_gb = resolve_grid_backend(grid_backend)
    n_ao = basis.n_ao
    pa_sym = _validate_density_matrix(density_alpha, n_ao, "density_alpha")
    pb_sym = _validate_density_matrix(density_beta, n_ao, "density_beta")

    deriv = 1 if spec.is_gga else 0
    if (
        ao_cache is not None
        and ao_cache.deriv >= deriv
        and ao_cache.grid is grid
        and ao_cache.basis is basis
    ):
        cache = ao_cache
        use_ao_deriv = cache.deriv
    else:
        cache = prepare_grid_ao_cache(basis, grid, deriv=deriv)
        use_ao_deriv = deriv

    e_xc = 0.0
    n_elec = 0.0
    va_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
    vb_acc = np.zeros((n_ao, n_ao), dtype=np.float64)

    if resolved_gb == "mlx_fp32":
        prev_cache = mx.set_cache_limit(_GRID_METAL_CACHE_LIMIT_BYTES)
        try:
            with mx.stream(mx.gpu):
                pa_gpu = mx.array(np.ascontiguousarray(pa_sym, dtype=np.float32), dtype=mx.float32)
                pb_gpu = mx.array(np.ascontiguousarray(pb_sym, dtype=np.float32), dtype=mx.float32)
                for w_blk, ao_raw in cache.iter_batches():
                    ao_blk = ao_raw[0] if (not spec.is_gga and use_ao_deriv == 1) else ao_raw
                    rho_a, grad_a, chi_gpu, dchi_gpu = _chunk_density_and_grad_metal_fp32(
                        ao_blk,
                        pa_gpu,
                        is_gga=spec.is_gga,
                    )
                    fb_gpu = _gpu_gemm_fp32_nn(chi_gpu, pb_gpu)
                    rho_b_gpu = mx.sum(fb_gpu * chi_gpu, axis=1)
                    if spec.is_gga:
                        assert dchi_gpu is not None
                        gb_gpu = mx.stack(
                            [
                                2.0 * mx.sum(fb_gpu * dchi_gpu[0], axis=1),
                                2.0 * mx.sum(fb_gpu * dchi_gpu[1], axis=1),
                                2.0 * mx.sum(fb_gpu * dchi_gpu[2], axis=1),
                            ],
                            axis=1,
                        )
                        mx.eval(rho_b_gpu, gb_gpu)
                        rho_b = np.asarray(rho_b_gpu, dtype=np.float64)
                        grad_b: np.ndarray | None = np.asarray(gb_gpu, dtype=np.float64)
                    else:
                        mx.eval(rho_b_gpu)
                        rho_b = np.asarray(rho_b_gpu, dtype=np.float64)
                        grad_b = None

                    n_elec += float(np.dot(w_blk, rho_a + rho_b))
                    if not has_xc:
                        continue
                    if spec.is_gga:
                        assert grad_a is not None and grad_b is not None
                        s_aa: np.ndarray | None = np.sum(grad_a * grad_a, axis=1)
                        s_ab: np.ndarray | None = np.sum(grad_a * grad_b, axis=1)
                        s_bb: np.ndarray | None = np.sum(grad_b * grad_b, axis=1)
                    else:
                        s_aa = None
                        s_ab = None
                        s_bb = None
                    xc = eval_xc_uks(
                        spec,
                        rho_a,
                        rho_b,
                        sigma_aa=s_aa,
                        sigma_ab=s_ab,
                        sigma_bb=s_bb,
                        density_floor=density_floor,
                    )
                    e_xc += float(np.dot(w_blk, xc.exc))
                    if spec.is_gga:
                        assert grad_a is not None and grad_b is not None
                        coeff_a: np.ndarray | None = w_blk[:, None] * (
                            (2.0 * xc.v_sigma_aa)[:, None] * grad_a
                            + xc.v_sigma_ab[:, None] * grad_b
                        )
                        coeff_b: np.ndarray | None = w_blk[:, None] * (
                            (2.0 * xc.v_sigma_bb)[:, None] * grad_b
                            + xc.v_sigma_ab[:, None] * grad_a
                        )
                    else:
                        coeff_a = None
                        coeff_b = None
                    chi_t_gpu = mx.contiguous(mx.transpose(chi_gpu))
                    va_acc += _chunk_contract_ao_metal_fp32(
                        chi_gpu,
                        dchi_gpu,
                        w_blk,
                        xc.v_rho_a,
                        coeff_a,
                        is_gga=spec.is_gga,
                        chi_t_gpu=chi_t_gpu,
                    )
                    vb_acc += _chunk_contract_ao_metal_fp32(
                        chi_gpu,
                        dchi_gpu,
                        w_blk,
                        xc.v_rho_b,
                        coeff_b,
                        is_gga=spec.is_gga,
                        chi_t_gpu=chi_t_gpu,
                    )
                    del chi_t_gpu
                del pa_gpu, pb_gpu
        finally:
            mx.set_cache_limit(prev_cache)
    else:
        for w_blk, ao_raw in cache.iter_batches():
            ao_blk = ao_raw[0] if (not spec.is_gga and use_ao_deriv == 1) else ao_raw
            rho_a, grad_a = _chunk_density_and_grad_cpu(ao_blk, pa_sym, is_gga=spec.is_gga)
            rho_b, grad_b = _chunk_density_and_grad_cpu(ao_blk, pb_sym, is_gga=spec.is_gga)
            n_elec += float(np.dot(w_blk, rho_a + rho_b))
            if not has_xc:
                continue
            if spec.is_gga:
                assert grad_a is not None and grad_b is not None
                s_aa = np.sum(grad_a * grad_a, axis=1)
                s_ab = np.sum(grad_a * grad_b, axis=1)
                s_bb = np.sum(grad_b * grad_b, axis=1)
            else:
                s_aa = None
                s_ab = None
                s_bb = None
            xc = eval_xc_uks(
                spec,
                rho_a,
                rho_b,
                sigma_aa=s_aa,
                sigma_ab=s_ab,
                sigma_bb=s_bb,
                density_floor=density_floor,
            )
            e_xc += float(np.dot(w_blk, xc.exc))
            if spec.is_gga:
                assert grad_a is not None and grad_b is not None
                coeff_a = w_blk[:, None] * (
                    (2.0 * xc.v_sigma_aa)[:, None] * grad_a + xc.v_sigma_ab[:, None] * grad_b
                )
                coeff_b = w_blk[:, None] * (
                    (2.0 * xc.v_sigma_bb)[:, None] * grad_b + xc.v_sigma_ab[:, None] * grad_a
                )
            else:
                coeff_a = None
                coeff_b = None
            va_acc += _chunk_vxc_cpu(
                ao_blk,
                w_blk,
                xc.v_rho_a,
                coeff_a,
                is_gga=spec.is_gga,
            )
            vb_acc += _chunk_vxc_cpu(
                ao_blk,
                w_blk,
                xc.v_rho_b,
                coeff_b,
                is_gga=spec.is_gga,
            )

    v_xc_a = np.ascontiguousarray(va_acc + va_acc.T, dtype=np.float64)
    v_xc_b = np.ascontiguousarray(vb_acc + vb_acc.T, dtype=np.float64)
    return e_xc, v_xc_a, v_xc_b, n_elec
