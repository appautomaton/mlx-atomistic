"""Isolate MgO q10 operator errors on CPU against a complex128 oracle.

This diagnostic runs strictly on the MLX CPU backend. It reads saved q10 point
reports and densities read-only, rebuilds each explicit k-point lane operator
on CPU, diagonalizes the rounded runtime operator in complex128, and compares
every component of a single operator application on the same rounded orbitals
against complex128 reference actions.

It also compares float32 runtime inputs against analytical float64 GTH/PBE
inputs, tests literal IEEE-754 float32-pair (double-float) arithmetic that
requires no native float64 hardware, and can benchmark one small CPU
complex128 iterative SCF baseline against a saved reference report.

No production defaults, locked thresholds, or contract gates are changed here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import sys
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import mlx.core as mx
import numpy as np
from scipy.linalg import eigh

from mlx_atomistic._artifact_identity import sha256_file
from mlx_atomistic.benchmarks._dft_eos_runner_core import runtime_fingerprint
from mlx_atomistic.benchmarks.dft_mgo import load_mgo_workload
from mlx_atomistic.benchmarks.dft_mgo_eos import (
    load_mgo_eos_references,
    validation_lattice_constants,
)
from mlx_atomistic.benchmarks.dft_mgo_eos_runner import (
    _kpoint_mesh,
    _scf_config,
    _system_geometry,
)
from mlx_atomistic.benchmarks.dft_mgo_q10_forces import _check_workload
from mlx_atomistic.benchmarks.dft_silicon import ANGSTROM_TO_BOHR
from mlx_atomistic.dft import PeriodicDFTSystem, read_gth
from mlx_atomistic.dft._compact import _CompactBatch
from mlx_atomistic.dft._periodic_hamiltonian import PeriodicKohnShamOperator
from mlx_atomistic.dft._periodic_scf_engine import (
    _PeriodicSCFController,
    _ProjectorCache,
)
from mlx_atomistic.dft.periodic_electrostatics import periodic_ewald_energy
from mlx_atomistic.dft.periodic_gth import _GTH_OVERLAP_CHUNK_SIZE
from mlx_atomistic.dft.pseudopotentials import GTHProjectorChannel, PseudopotentialData

# PBE-PW92 constants matching src/mlx_atomistic/dft/gga.py and xc.py.
_PBE_KAPPA = 0.804
_PBE_MU = 0.2195149727645171
_PBE_BETA = 0.06672455060314922
_PBE_GAMMA = (1.0 - math.log(2.0)) / (math.pi * math.pi)
_PW92_A = 0.0310907
_PW92_ALPHA1 = 0.21370
_PW92_BETA1 = 7.5957
_PW92_BETA2 = 3.5876
_PW92_BETA3 = 1.6382
_PW92_BETA4 = 0.49294

_DF_SPLIT_F32 = np.float32(4097.0)  # 2**12 + 1 for IEEE-754 binary32 Veltkamp split.


def _require_cpu_device() -> None:
    mx.set_default_device(mx.cpu)
    mx.set_default_stream(mx.new_stream(mx.cpu))
    if mx.default_device().type != mx.DeviceType.cpu:
        raise RuntimeError(f"CPU device required, got {mx.default_device()}")


def _rss_bytes() -> int:
    """Return process peak RSS in bytes on macOS or Linux."""

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(peak)
    return int(peak) * 1024


def _dense_hamiltonian(
    integer_g: np.ndarray,
    kinetic: np.ndarray,
    potential: np.ndarray,
    beta: np.ndarray,
    coupling: np.ndarray,
) -> np.ndarray:
    """Build H[G, G'] = T(G) + V[G - G'] + B^T D B* in complex128."""

    vg = np.fft.fftn(np.asarray(potential, dtype=np.float64), norm="forward")
    h = np.empty((len(integer_g), len(integer_g)), dtype=np.complex128, order="F")
    for start in range(0, len(integer_g), 256):
        rows = slice(start, start + 256)
        diff = integer_g[rows, None, :] - integer_g[None, :, :]
        h[rows] = (
            vg[tuple(diff.transpose(2, 0, 1))]
            + (beta[:, rows].T @ coupling) @ beta.conj()
        )
    h[np.diag_indices(len(integer_g))] += kinetic
    if not np.allclose(h, h.T.conj(), atol=1e-11, rtol=0.0):
        raise ValueError("reconstructed Hamiltonian is not Hermitian")
    return h


def _gth_radial_f64(
    channel: GTHProjectorChannel,
    projector_index: int,
    q: np.ndarray,
) -> np.ndarray:
    """Evaluate one GTH radial projector in float64."""

    radius = float(channel.radius)
    qr2 = (q * radius) ** 2
    gaussian = np.exp(-0.5 * qr2)
    l_value = channel.angular_momentum
    index = projector_index + 1
    if l_value == 0 and index == 1:
        return gaussian
    if l_value == 0 and index == 2:
        return 2.0 / math.sqrt(15.0) * gaussian * (3.0 - qr2)
    if l_value == 0 and index == 3:
        return (
            4.0
            / (3.0 * math.sqrt(105.0))
            * gaussian
            * (15.0 - 10.0 * qr2 + qr2**2)
        )
    if l_value == 1 and index == 1:
        return gaussian * q / math.sqrt(3.0)
    if l_value == 1 and index == 2:
        return 2.0 / math.sqrt(105.0) * gaussian * q * (5.0 - qr2)
    if l_value == 1 and index == 3:
        return (
            4.0
            / (3.0 * math.sqrt(1155.0))
            * gaussian
            * q
            * (35.0 - 14.0 * qr2 + qr2**2)
        )
    if l_value == 2 and index == 1:
        return gaussian * q**2 / math.sqrt(15.0)
    if l_value == 2 and index == 2:
        return 2.0 / (3.0 * math.sqrt(105.0)) * gaussian * q**2 * (7.0 - qr2)
    if l_value == 3 and index == 1:
        return gaussian * q**3 / math.sqrt(105.0)
    raise ValueError(f"unsupported GTH projector l={l_value} index={index}")


def _real_spherical_harmonics_f64(
    l_value: int,
    vectors: np.ndarray,
    q: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Evaluate real spherical harmonics through l=3 in float64."""

    if l_value == 0:
        return (np.full(q.shape, 1.0 / math.sqrt(4.0 * math.pi), dtype=np.float64),)
    safe = np.where(q > 1e-14, q, 1.0)
    if l_value == 1:
        c = math.sqrt(3.0 / (4.0 * math.pi))
        vals = (
            c * vectors[..., 2] / safe,
            -c * vectors[..., 0] / safe,
            -c * vectors[..., 1] / safe,
        )
        return tuple(np.where(q > 1e-14, v, 0.0) for v in vals)
    if l_value == 2:
        x, y, z = vectors[..., 0], vectors[..., 1], vectors[..., 2]
        r2 = safe * safe
        vals = (
            math.sqrt(5.0 / (16.0 * math.pi)) * (3.0 * z * z - r2) / r2,
            -math.sqrt(15.0 / (4.0 * math.pi)) * x * z / r2,
            -math.sqrt(15.0 / (4.0 * math.pi)) * y * z / r2,
            math.sqrt(15.0 / (16.0 * math.pi)) * (x * x - y * y) / r2,
            math.sqrt(15.0 / (4.0 * math.pi)) * x * y / r2,
        )
        return tuple(np.where(q > 1e-14, v, 0.0) for v in vals)
    if l_value == 3:
        ux, uy, uz = vectors[..., 0] / safe, vectors[..., 1] / safe, vectors[..., 2] / safe
        ux2, uy2, uz2 = ux * ux, uy * uy, uz * uz
        vals = (
            math.sqrt(7.0 / (16.0 * math.pi)) * uz * (5.0 * uz2 - 3.0),
            -math.sqrt(21.0 / (32.0 * math.pi)) * ux * (5.0 * uz2 - 1.0),
            -math.sqrt(21.0 / (32.0 * math.pi)) * uy * (5.0 * uz2 - 1.0),
            math.sqrt(105.0 / (16.0 * math.pi)) * uz * (ux2 - uy2),
            math.sqrt(105.0 / (4.0 * math.pi)) * ux * uy * uz,
            -math.sqrt(35.0 / (32.0 * math.pi)) * ux * (ux2 - 3.0 * uy2),
            -math.sqrt(35.0 / (32.0 * math.pi)) * uy * (3.0 * ux2 - uy2),
        )
        return tuple(np.where(q > 1e-14, v, 0.0) for v in vals)
    raise ValueError(f"unsupported angular momentum l={l_value}")


def _build_gth_projectors_f64(
    pseudopotentials: Sequence[PseudopotentialData],
    positions: np.ndarray,
    vectors: np.ndarray,
    volume: float,
) -> np.ndarray:
    """Build flattened periodic GTH projectors matching production order in complex128."""

    q = np.sqrt(np.sum(vectors * vectors, axis=-1))
    centers = np.asarray(positions, dtype=np.float64)
    phases = np.exp(-1j * (centers @ vectors.T))
    rows: list[np.ndarray] = []
    for ion_index, pseudo in enumerate(pseudopotentials):
        phase = phases[ion_index]
        for channel in pseudo.gth_channels:
            l_value = channel.angular_momentum
            angular_phase = (-1j) ** l_value
            prefactor = (
                4.0
                * math.pi
                * math.pi**0.25
                * math.sqrt(
                    2.0 ** (l_value + 1)
                    * float(channel.radius) ** (2 * l_value + 3)
                    / float(volume)
                )
            )
            radials = [
                prefactor * _gth_radial_f64(channel, p_idx, q) * angular_phase
                for p_idx in range(channel.projector_count)
            ]
            harmonics = _real_spherical_harmonics_f64(l_value, vectors, q)
            for harmonic in harmonics:
                for radial in radials:
                    rows.append(radial * harmonic * phase)
    return np.stack(rows, axis=0).astype(np.complex128)


def _build_gth_coupling_f64(
    pseudopotentials: Sequence[PseudopotentialData],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build block-diagonal GTH coupling matrix in float64 plus block metadata."""

    blocks = [
        (
            f"{pseudo.element}_l{channel.angular_momentum}_m{m_idx}",
            np.asarray(channel.coupling_matrix, dtype=np.float64),
        )
        for pseudo in pseudopotentials
        for channel in pseudo.gth_channels
        for m_idx in range(2 * channel.angular_momentum + 1)
    ]
    n_proj = sum(int(block.shape[0]) for _, block in blocks)
    coupling = np.zeros((n_proj, n_proj), dtype=np.float64)
    meta: list[dict[str, Any]] = []
    offset = 0
    for label, block in blocks:
        width = int(block.shape[0])
        coupling[offset : offset + width, offset : offset + width] = block
        svals = np.linalg.svd(block, compute_uv=False)
        meta.append(
            {
                "block": label,
                "offset": offset,
                "size": width,
                "max_abs": float(np.max(np.abs(block))),
                "spectral_norm": float(svals[0]),
                "min_singular_value": float(svals[-1]),
                "condition_number": float(svals[0] / svals[-1]) if svals[-1] > 0 else math.inf,
            }
        )
        offset += width
    return coupling, meta


def _reciprocal_vectors_f64(cell_matrix: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Compute exact float64 reciprocal vectors matching ReciprocalGrid convention."""

    b_rows = 2.0 * math.pi * np.linalg.inv(np.asarray(cell_matrix, dtype=np.float64)).T
    nx, ny, nz = shape
    gx = np.fft.fftfreq(nx, d=1.0 / nx)
    gy = np.fft.fftfreq(ny, d=1.0 / ny)
    gz = np.fft.fftfreq(nz, d=1.0 / nz)
    mesh = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1)
    return mesh @ b_rows


def _gth_local_potential_f64(
    pseudopotentials: Sequence[PseudopotentialData],
    positions: np.ndarray,
    rec_vecs_f64: np.ndarray,
    volume: float,
) -> np.ndarray:
    """Compute periodic GTH local potential in float64."""

    g2 = np.sum(rec_vecs_f64 * rec_vecs_f64, axis=-1)
    flat_g = rec_vecs_f64.reshape(-1, 3)
    grid_shape = rec_vecs_f64.shape[:3]
    coeffs = np.zeros(grid_shape, dtype=np.complex128)
    nonzero = g2 > 1e-14
    for pseudo, center in zip(pseudopotentials, positions, strict=True):
        rloc = float(pseudo.gth_rloc)
        c1, c2, c3, c4 = (list(pseudo.gth_coefficients) + [0.0] * 4)[:4]
        zion = float(pseudo.valence_charge)
        rq2 = g2 * rloc * rloc
        gaussian = np.exp(-0.5 * rq2)
        poly = (
            c1
            + c2 * (3.0 - rq2)
            + c3 * (15.0 - 10.0 * rq2 + rq2 * rq2)
            + c4 * (105.0 - rq2 * (105.0 - rq2 * (21.0 - rq2)))
        )
        single = np.empty_like(g2)
        single[nonzero] = (
            4.0
            * math.pi
            * gaussian[nonzero]
            * (-zion / g2[nonzero] + math.sqrt(math.pi / 2.0) * rloc**3 * poly[nonzero])
            / volume
        )
        epsatm = 2.0 * math.pi * rloc * rloc * zion + (2.0 * math.pi) ** 1.5 * rloc**3 * (
            c1 + 3.0 * c2 + 15.0 * c3 + 105.0 * c4
        )
        single[~nonzero] = epsatm / volume
        phase = np.exp(-1j * (flat_g @ np.asarray(center, dtype=np.float64))).reshape(grid_shape)
        coeffs += single * phase
    return np.real(np.fft.ifftn(coeffs) * coeffs.size)


def _hartree_potential_f64(
    density_f64: np.ndarray,
    rec_vecs_f64: np.ndarray,
    dv: float,
) -> tuple[np.ndarray, float]:
    """Compute Hartree potential and energy in float64."""

    g2 = np.sum(rec_vecs_f64 * rec_vecs_f64, axis=-1)
    zero_mask = g2 <= 1e-14
    safe_g2 = np.where(zero_mask, 1.0, g2)
    kernel = np.where(zero_mask, 0.0, 4.0 * math.pi / safe_g2)
    rho_g = np.fft.fftn(density_f64)
    potential = np.real(np.fft.ifftn(kernel * rho_g))
    energy = 0.5 * float(np.sum(density_f64 * potential) * dv)
    return potential, energy


def _pbe_pw92_f64(
    density_f64: np.ndarray,
    rec_vecs_f64: np.ndarray,
    dv: float,
    *,
    density_floor: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Evaluate PBE-PW92 energy density, potential, and total energy in float64."""

    rho_raw = np.asarray(density_f64, dtype=np.float64)
    active = rho_raw > density_floor
    rho = np.maximum(rho_raw, density_floor)
    i_vecs = 1j * np.transpose(rec_vecs_f64, (3, 0, 1, 2))
    rho_g = np.fft.fftn(rho)
    grad_rho = np.real(np.fft.ifftn(i_vecs * rho_g[None, ...], axes=(-3, -2, -1)))
    sigma = np.sum(grad_rho * grad_rho, axis=0)

    # PW92 uniform correlation and derivative wrt rho.
    rs = (3.0 / (4.0 * math.pi * rho)) ** (1.0 / 3.0)
    sqrt_rs = np.sqrt(rs)
    denom_pw = 2.0 * _PW92_A * (
        _PW92_BETA1 * sqrt_rs
        + _PW92_BETA2 * rs
        + _PW92_BETA3 * rs * sqrt_rs
        + _PW92_BETA4 * rs * rs
    )
    dd_drs = 2.0 * _PW92_A * (
        0.5 * _PW92_BETA1 / sqrt_rs
        + _PW92_BETA2
        + 1.5 * _PW92_BETA3 * sqrt_rs
        + 2.0 * _PW92_BETA4 * rs
    )
    log_pw = np.log1p(1.0 / denom_pw)
    eps_c_unif = -2.0 * _PW92_A * (1.0 + _PW92_ALPHA1 * rs) * log_pw
    deps_c_drs = (
        -2.0 * _PW92_A * _PW92_ALPHA1 * log_pw
        + 2.0 * _PW92_A * (1.0 + _PW92_ALPHA1 * rs) * dd_drs / (denom_pw * (denom_pw + 1.0))
    )
    deps_c_drho = deps_c_drs * (-rs / (3.0 * rho))

    # PBE exchange energy density and partial derivatives.
    cx = (3.0 / math.pi) ** (1.0 / 3.0)
    rho_13 = rho ** (1.0 / 3.0)
    rho_43 = rho * rho_13
    dirac = -0.75 * cx * rho_43
    ddirac_drho = -cx * rho_13
    c_x = 4.0 * _PBE_KAPPA * (3.0 * math.pi * math.pi) ** (2.0 / 3.0)
    rho_83 = rho_43 * rho_43
    rho_53 = rho_43 * rho_13
    num_x = _PBE_MU * sigma
    den_x = c_x * rho_83 + num_x
    fx = 1.0 + _PBE_KAPPA * num_x / den_x
    dfx_dsigma = _PBE_KAPPA * _PBE_MU * c_x * rho_83 / (den_x * den_x)
    dfx_drho = -_PBE_KAPPA * num_x * (8.0 / 3.0) * c_x * rho_53 / (den_x * den_x)
    eps_x = dirac * fx
    deps_x_drho = ddirac_drho * fx + dirac * dfx_drho
    deps_x_dsigma = dirac * dfx_dsigma

    # PBE correlation gradient term and partial derivatives.
    c_c = 4.0 * (4.0 / math.pi) * (3.0 * math.pi * math.pi) ** (1.0 / 3.0)
    b_c = c_c * rho * rho_43
    db_drho = (7.0 / 3.0) * c_c * rho_43
    e_neg = np.expm1(-eps_c_unif / _PBE_GAMMA)
    bg = _PBE_BETA / _PBE_GAMMA
    a_c = bg / e_neg
    da_deps = bg * (1.0 + e_neg) / (_PBE_GAMMA * e_neg * e_neg)
    num_c = a_c * sigma
    den_c = b_c + num_c
    z = num_c / den_c
    dz_da = sigma * b_c / (den_c * den_c)
    dz_dsigma = a_c * b_c / (den_c * den_c)
    dz_db = -num_c / (den_c * den_c)
    q_c = 1.0 - z + z * z
    r_c = z / (a_c * q_c)
    dr_dz = (1.0 - z * z) / (a_c * q_c * q_c)
    dr_da = -z / (a_c * a_c * q_c) + dr_dz * dz_da
    dr_dsigma = dr_dz * dz_dsigma
    dr_db = dr_dz * dz_db
    h = _PBE_GAMMA * np.log1p(bg * r_c)
    dh_dr = _PBE_BETA / (1.0 + bg * r_c)
    eps_c = rho * (eps_c_unif + h)
    deps_c_total_drho = (eps_c_unif + h) + rho * (
        deps_c_drho + dh_dr * (dr_da * da_deps * deps_c_drho + dr_db * db_drho)
    )
    deps_c_total_dsigma = rho * dh_dr * dr_dsigma

    energy_density = eps_x + eps_c
    v_rho = deps_x_drho + deps_c_total_drho
    v_sigma = deps_x_dsigma + deps_c_total_dsigma
    flux = 2.0 * v_sigma[None, ...] * grad_rho
    flux_g = np.fft.fftn(flux, axes=(-3, -2, -1))
    div_flux = np.real(np.fft.ifftn(np.sum(i_vecs * flux_g, axis=0)))
    potential = np.where(active, v_rho - div_flux, 0.0)
    total_energy = float(np.sum(energy_density) * dv)
    return energy_density, potential, total_energy


# ---------------------------------------------------------------------------
# Literal IEEE-754 float32-pair (double-float) arithmetic.
# Every operation below uses only float32 arrays, matching what Metal shaders
# can execute without native float64 hardware.
# ---------------------------------------------------------------------------


def _two_sum_f32(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(a + b, dtype=np.float32)
    bb = np.asarray(s - a, dtype=np.float32)
    e = np.asarray((a - (s - bb)) + (b - bb), dtype=np.float32)
    return s, e


def _quick_two_sum_f32(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(a + b, dtype=np.float32)
    e = np.asarray(b - (s - a), dtype=np.float32)
    return s, e


def _split_f32(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(_DF_SPLIT_F32 * a, dtype=np.float32)
    hi = np.asarray(c - (c - a), dtype=np.float32)
    lo = np.asarray(a - hi, dtype=np.float32)
    return hi, lo


def _two_prod_f32(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Error-free float32 product using Veltkamp splitting (no FMA required)."""

    p = np.asarray(a * b, dtype=np.float32)
    a_hi, a_lo = _split_f32(a)
    b_hi, b_lo = _split_f32(b)
    err = np.asarray(
        ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo,
        dtype=np.float32,
    )
    return p, err


def _df_add(
    a_hi: np.ndarray,
    a_lo: np.ndarray,
    b_hi: np.ndarray,
    b_lo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    s1, s2 = _two_sum_f32(a_hi, b_hi)
    t1, t2 = _two_sum_f32(a_lo, b_lo)
    s2 = np.asarray(s2 + t1, dtype=np.float32)
    s1, s2 = _quick_two_sum_f32(s1, s2)
    s2 = np.asarray(s2 + t2, dtype=np.float32)
    return _quick_two_sum_f32(s1, s2)


def _df_mul(
    a_hi: np.ndarray,
    a_lo: np.ndarray,
    b_hi: np.ndarray,
    b_lo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    p1, p2 = _two_prod_f32(a_hi, b_hi)
    p2 = np.asarray(p2 + (a_hi * b_lo + a_lo * b_hi), dtype=np.float32)
    return _quick_two_sum_f32(p1, p2)


def _split_f64_to_df(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode a float64 array as a (hi, lo) IEEE-754 float32 pair."""

    arr = np.asarray(values, dtype=np.float64)
    hi = arr.astype(np.float32)
    lo = (arr - hi.astype(np.float64)).astype(np.float32)
    return hi, lo


def _df_to_f64(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    return hi.astype(np.float64) + lo.astype(np.float64)


def _df_complex_pair(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (re_hi, re_lo, im_hi, im_lo) float32 arrays."""

    if np.issubdtype(values.dtype, np.complexfloating):
        re_hi, re_lo = _split_f64_to_df(np.real(values))
        im_hi, im_lo = _split_f64_to_df(np.imag(values))
    else:
        re_hi, re_lo = _split_f64_to_df(values)
        im_hi = np.zeros_like(re_hi)
        im_lo = np.zeros_like(re_hi)
    return re_hi, re_lo, im_hi, im_lo


def _df_sum_axis(hi: np.ndarray, lo: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a float32-pair array along one axis using double-float addition."""

    out_shape = hi.shape[:axis] + hi.shape[axis + 1 :]
    acc_hi = np.zeros(out_shape, dtype=np.float32)
    acc_lo = np.zeros(out_shape, dtype=np.float32)
    hi_moved = np.moveaxis(hi, axis, 0)
    lo_moved = np.moveaxis(lo, axis, 0)
    for k in range(hi_moved.shape[0]):
        acc_hi, acc_lo = _df_add(acc_hi, acc_lo, hi_moved[k], lo_moved[k])
    return acc_hi, acc_lo


def _df_complex_matmul(
    a_df: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    b_df: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    conj_a: bool = False,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute complex matrix product strictly in float32-pair arithmetic.

    Args:
        a_df: Left operand (re_hi, re_lo, im_hi, im_lo) with shape (m, k).
        b_df: Right operand (re_hi, re_lo, im_hi, im_lo) with shape (k, n).
        conj_a: If True, conjugate the left operand before multiplication.
        chunk_size: Reduction block size to bound temporary memory.

    Returns:
        Result tuple (re_hi, re_lo, im_hi, im_lo) with shape (m, n).
    """

    ar_hi, ar_lo, ai_hi, ai_lo = a_df
    br_hi, br_lo, bi_hi, bi_lo = b_df
    if conj_a:
        ai_hi = -ai_hi
        ai_lo = -ai_lo
    m, k_dim = ar_hi.shape
    n = br_hi.shape[1]
    out_r_hi = np.zeros((m, n), dtype=np.float32)
    out_r_lo = np.zeros((m, n), dtype=np.float32)
    out_i_hi = np.zeros((m, n), dtype=np.float32)
    out_i_lo = np.zeros((m, n), dtype=np.float32)
    for start in range(0, k_dim, chunk_size):
        stop = min(start + chunk_size, k_dim)
        ar1 = ar_hi[:, start:stop, None]
        ar2 = ar_lo[:, start:stop, None]
        ai1 = ai_hi[:, start:stop, None]
        ai2 = ai_lo[:, start:stop, None]
        br1 = br_hi[None, start:stop, :]
        br2 = br_lo[None, start:stop, :]
        bi1 = bi_hi[None, start:stop, :]
        bi2 = bi_lo[None, start:stop, :]
        p_rr_h, p_rr_l = _df_mul(ar1, ar2, br1, br2)
        p_ii_h, p_ii_l = _df_mul(ai1, ai2, bi1, bi2)
        p_ri_h, p_ri_l = _df_mul(ar1, ar2, bi1, bi2)
        p_ir_h, p_ir_l = _df_mul(ai1, ai2, br1, br2)
        re_h, re_l = _df_add(p_rr_h, p_rr_l, -p_ii_h, -p_ii_l)
        im_h, im_l = _df_add(p_ri_h, p_ri_l, p_ir_h, p_ir_l)
        # Tree-reduce chunk products in float32 pairs before accumulating.
        cr_h, cr_l = _df_sum_axis(re_h, re_l, axis=1)
        ci_h, ci_l = _df_sum_axis(im_h, im_l, axis=1)
        out_r_hi, out_r_lo = _df_add(out_r_hi, out_r_lo, cr_h, cr_l)
        out_i_hi, out_i_lo = _df_add(out_i_hi, out_i_lo, ci_h, ci_l)
    return out_r_hi, out_r_lo, out_i_hi, out_i_lo


def _df_nonlocal_action(
    beta: np.ndarray,
    coupling: np.ndarray,
    cq: np.ndarray,
) -> np.ndarray:
    """Apply B^T D B* cq using strictly float32-pair arithmetic and return complex64."""

    beta_df = _df_complex_pair(beta)
    coupling_df = _df_complex_pair(coupling)
    cq_df = _df_complex_pair(cq)
    ov_df = _df_complex_matmul(beta_df, cq_df, conj_a=True)
    mixed_df = _df_complex_matmul(coupling_df, ov_df, conj_a=False)
    bt_df = tuple(np.ascontiguousarray(part.T) for part in beta_df)
    out_df = _df_complex_matmul(bt_df, mixed_df, conj_a=False)
    return (out_df[0] + 1j * out_df[2]).astype(np.complex64)


def _df_complex_from_tuple(
    df: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    return _df_to_f64(df[0], df[1]) + 1j * _df_to_f64(df[2], df[3])


def _kahan_chunked_overlap_np_c64(
    beta_c64: np.ndarray,
    cq_c64: np.ndarray,
    chunk_size: int = _GTH_OVERLAP_CHUNK_SIZE,
) -> np.ndarray:
    """NumPy complex64 mirror of PeriodicGTHNonlocalOperator._compensated_projector_overlaps."""

    n_proj = beta_c64.shape[0]
    n_bands = cq_c64.shape[1]
    overlaps = np.zeros((n_proj, n_bands), dtype=np.complex64)
    compensation = np.zeros_like(overlaps)
    for start in range(0, beta_c64.shape[1], chunk_size):
        stop = min(start + chunk_size, beta_c64.shape[1])
        partial = np.asarray(
            np.conjugate(beta_c64[:, start:stop]) @ cq_c64[start:stop, :],
            dtype=np.complex64,
        )
        adjusted = np.asarray(partial - compensation, dtype=np.complex64)
        updated = np.asarray(overlaps + adjusted, dtype=np.complex64)
        compensation = np.asarray((updated - overlaps) - adjusted, dtype=np.complex64)
        overlaps = updated
    return overlaps


def _kahan_chunked_overlap_mlx(
    beta_mx: mx.array,
    cq_mx: mx.array,
    chunk_size: int,
) -> np.ndarray:
    """MLX complex64 Kahan-chunked overlap for arbitrary chunk size."""

    n_proj = int(beta_mx.shape[0])
    n_bands = int(cq_mx.shape[0])
    n_g = int(beta_mx.shape[1])
    overlaps = mx.zeros((n_proj, n_bands), dtype=mx.complex64)
    compensation = mx.zeros_like(overlaps)
    for start in range(0, n_g, chunk_size):
        stop = min(start + chunk_size, n_g)
        partial = mx.matmul(
            mx.conjugate(beta_mx[:, start:stop]),
            mx.transpose(cq_mx[:, start:stop]),
        )
        adjusted = partial - compensation
        updated = overlaps + adjusted
        compensation = (updated - overlaps) - adjusted
        overlaps = updated
    mx.eval(overlaps)
    return np.asarray(overlaps)


def _norm_summary(values: np.ndarray, *, axis: int = 0) -> dict[str, Any]:
    norms = np.linalg.norm(values, axis=axis)
    return {
        "max": float(np.max(norms)),
        "mean": float(np.mean(norms)),
        "argmax_band": int(np.argmax(norms)),
        "per_band": [float(v) for v in norms],
    }


def _rod_phase_array(plan: Any) -> np.ndarray:
    nx, ny, nz = plan.grid_shape
    gx, gy, gz = plan.g_min
    px = np.exp(2j * math.pi * np.arange(nx, dtype=np.float64) * gx / nx)
    py = np.exp(2j * math.pi * np.arange(ny, dtype=np.float64) * gy / ny)
    pz = np.exp(2j * math.pi * np.arange(nz, dtype=np.float64) * gz / nz)
    return px[:, None, None] * py[None, :, None] * pz[None, None, :]


def _isolate_lane(
    basis: Any,
    potential_mx: mx.array,
    nonlocal_op: Any,
    system: PeriodicDFTSystem,
    density_f32: np.ndarray,
    rec_vecs_f64: np.ndarray,
    lane: int,
    k_reduced: tuple[float, float, float],
) -> dict[str, Any]:
    layout = basis._layout
    n_g = layout.active_count
    grid_shape = layout.grid_shape
    active_idx = layout._active_flat_indices_np
    integer_g = layout._active_integer_g_np
    volume = float(system.grid.volume)
    dv = float(system.grid.dv)

    kinetic_rt_f32 = np.asarray(layout._active_kinetic_energies, dtype=np.float32)
    kinetic_rt_f64 = kinetic_rt_f32.astype(np.float64)
    potential_rt_f32 = np.asarray(potential_mx, dtype=np.float32)
    potential_rt_f64 = potential_rt_f32.astype(np.float64)
    beta_rt_mx = nonlocal_op._projectors_compact()
    mx.eval(beta_rt_mx)
    beta_rt_c64 = np.asarray(beta_rt_mx, dtype=np.complex64)
    beta_rt_c128 = beta_rt_c64.astype(np.complex128)
    coupling_rt_f32 = np.asarray(nonlocal_op._flattened_coupling, dtype=np.float32)
    coupling_rt_f64 = coupling_rt_f32.astype(np.float64)

    # Analytical float64 inputs for storage-precision isolation.
    b_rows = 2.0 * math.pi * np.linalg.inv(np.asarray(system.grid.cell.matrix, dtype=np.float64)).T
    k_red_f64 = np.asarray(k_reduced, dtype=np.float64)
    k_cart_f64 = k_red_f64 @ b_rows
    shifted_f64 = (integer_g.astype(np.float64) + k_red_f64[None, :]) @ b_rows
    kinetic_f64 = 0.5 * np.sum(shifted_f64 * shifted_f64, axis=1)
    density_f64 = np.asarray(density_f32, dtype=np.float64)
    v_loc_f64 = _gth_local_potential_f64(
        nonlocal_op.pseudopotentials,
        nonlocal_op.positions,
        rec_vecs_f64,
        volume,
    )
    v_h_f64, _ = _hartree_potential_f64(density_f64, rec_vecs_f64, dv)
    _, v_xc_f64, _ = _pbe_pw92_f64(density_f64, rec_vecs_f64, dv)
    v_eff_f64 = v_loc_f64 + v_h_f64 + v_xc_f64
    beta_f64 = _build_gth_projectors_f64(
        nonlocal_op.pseudopotentials,
        nonlocal_op.positions,
        shifted_f64,
        volume,
    )
    coupling_f64, coupling_blocks = _build_gth_coupling_f64(nonlocal_op.pseudopotentials)
    coupling_svals = np.linalg.svd(coupling_f64, compute_uv=False)

    # Diagonalize the rounded runtime operator in complex128, then round once.
    h_rt128 = _dense_hamiltonian(
        integer_g,
        kinetic_rt_f64,
        potential_rt_f64,
        beta_rt_c128,
        coupling_rt_f64,
    )
    evals_128, evecs_128 = eigh(h_rt128, subset_by_index=(0, 7))
    cq = evecs_128.astype(np.complex64)
    cq_128 = cq.astype(np.complex128)
    eq = evals_128.astype(np.float32)
    eq_64 = eq.astype(np.float64)
    n_bands = cq.shape[1]

    # Exact term actions on identical rounded cq with runtime inputs.
    t_exact = kinetic_rt_f64[:, None] * cq_128
    psi_exact_grid = np.zeros((n_bands, *grid_shape), dtype=np.complex128)
    psi_exact_flat = psi_exact_grid.reshape((n_bands, -1))
    psi_exact_flat[:, active_idx] = cq_128.T
    psi_exact_real = np.fft.ifftn(psi_exact_grid, axes=(-3, -2, -1))
    w_exact_real = psi_exact_real * potential_rt_f64[None, ...]
    vloc_exact_full = np.fft.fftn(w_exact_real, axes=(-3, -2, -1)).reshape((n_bands, -1))
    vloc_exact = vloc_exact_full[:, active_idx].T
    ov_exact = beta_rt_c128.conj() @ cq_128
    mixed_exact = coupling_rt_f64 @ ov_exact
    vnl_exact = beta_rt_c128.T @ mixed_exact
    h_exact = t_exact + vloc_exact + vnl_exact
    h_dense_check = h_rt128 @ cq_128

    # Compact MLX batch and rod FFT plan (CPU).
    cq_mx = mx.array(cq.T.copy())
    state = basis._state_from_compact(cq_mx)
    batch = _CompactBatch.from_states((state,))
    plan = batch._rod_fft_plan()
    rod_info: dict[str, Any] = {"active": plan is not None}
    if plan is not None:
        rod_info.update(
            {
                "box_shape": list(plan.box_shape),
                "g_min": list(plan.g_min),
                "n_rods": int(plan.n_rods),
                "grid_size": int(np.prod(grid_shape)),
                "rod_slots": int(plan.n_rods * plan.box_shape[2]),
            }
        )

    # Scatter / gather exactness.
    scattered_mx = batch.scatter()
    mx.eval(scattered_mx)
    scattered_np = np.asarray(scattered_mx)[0]
    scatter_err = float(np.max(np.abs(scattered_np - psi_exact_grid.astype(np.complex64))))
    gathered_mx = batch.gather(scattered_mx)
    mx.eval(gathered_mx)
    gather_err = float(np.max(np.abs(np.asarray(gathered_mx)[0] - cq.T)))

    # 1. Kinetic term isolation.
    kinetic_mlx_mx = batch.values * layout._active_kinetic_energies[None, None, :]
    mx.eval(kinetic_mlx_mx)
    t_mlx = np.asarray(kinetic_mlx_mx)[0].T
    t_err_exec = t_mlx.astype(np.complex128) - t_exact
    t_f64_action = kinetic_f64[:, None] * cq_128
    t_quant_err = t_f64_action - t_exact

    # 2. Inverse FFT isolation (from exact rounded cq).
    psi_full_mlx_mx = mx.fft.ifftn(scattered_mx, s=grid_shape, axes=(-3, -2, -1))
    mx.eval(psi_full_mlx_mx)
    psi_full_mlx = np.asarray(psi_full_mlx_mx)[0].astype(np.complex128)
    psi_np_c64 = np.fft.ifftn(psi_exact_grid.astype(np.complex64), axes=(-3, -2, -1)).astype(
        np.complex128
    )
    psi_rod_err = None
    psi_rod_vs_full = None
    psi_rod_mlx_shifted = None
    phase_f64 = None
    if plan is not None:
        phase_f64 = _rod_phase_array(plan)
        psi_exact_shifted = psi_exact_real * np.conj(phase_f64)[None, ...]
        psi_rod_mx = batch._rod_inverse_unscaled(plan)
        mx.eval(psi_rod_mx)
        psi_rod_mlx_shifted = np.asarray(psi_rod_mx)[0]
        psi_rod_err = _norm_summary(
            (psi_rod_mlx_shifted.astype(np.complex128) - psi_exact_shifted).reshape((n_bands, -1)).T
        )
        psi_rod_vs_full = _norm_summary(
            (
                psi_rod_mlx_shifted.astype(np.complex128) * phase_f64[None, ...]
                - psi_full_mlx
            )
            .reshape((n_bands, -1))
            .T
        )

    # 3. Real-space multiply V(r) * psi(r) isolation (starting from exact psi rounded once to c64).
    psi_c64 = psi_exact_real.astype(np.complex64)
    w_f32_mul_c64 = (psi_c64 * potential_rt_f32[None, ...]).astype(np.complex64)
    w_f64_mul_c128 = psi_exact_real * v_eff_f64[None, ...]
    w_f64_on_psic64 = psi_c64.astype(np.complex128) * v_eff_f64[None, ...]
    w_rt_on_psic64 = psi_c64.astype(np.complex128) * potential_rt_f64[None, ...]
    w_from_mlx_full = (
        psi_full_mlx.astype(np.complex64) * potential_rt_f32[None, ...]
    ).astype(np.complex128)
    w_mul_norm_exact = _norm_summary(w_exact_real.reshape((n_bands, -1)).T)

    # 4. Forward FFT isolation (starting from exact W = V*psi rounded once to c64).
    w_c64 = w_exact_real.astype(np.complex64)
    vloc_full_mlx_fwd_mx = batch.gather(
        mx.fft.fftn(mx.array(w_c64[None, ...]), s=grid_shape, axes=(-3, -2, -1))
    )
    mx.eval(vloc_full_mlx_fwd_mx)
    vloc_full_mlx_fwd = np.asarray(vloc_full_mlx_fwd_mx)[0].T.astype(np.complex128)
    vloc_np_c64_fwd = np.fft.fftn(w_c64, axes=(-3, -2, -1)).reshape((n_bands, -1))[:, active_idx].T
    vloc_rod_fwd_err = None
    if plan is not None and phase_f64 is not None:
        w_shifted_c64 = (w_exact_real * np.conj(phase_f64)[None, ...]).astype(np.complex64)
        vloc_rod_fwd_mx = batch._rod_forward_unscaled(plan, mx.array(w_shifted_c64[None, ...]))
        mx.eval(vloc_rod_fwd_mx)
        vloc_rod_fwd = np.asarray(vloc_rod_fwd_mx)[0].T.astype(np.complex128)
        vloc_rod_fwd_err = _norm_summary(vloc_rod_fwd - vloc_exact)

    # 5. Round-trip V=1 identity test.
    rt_full_mx = batch.gather(
        mx.fft.fftn(psi_full_mlx_mx, s=grid_shape, axes=(-3, -2, -1))
    )
    mx.eval(rt_full_mx)
    rt_full = np.asarray(rt_full_mx)[0].T.astype(np.complex128)
    rt_np_c64 = (
        np.fft.fftn(psi_np_c64.astype(np.complex64), axes=(-3, -2, -1))
        .reshape((n_bands, -1))[:, active_idx]
        .T
    )
    rt_rod_err = None
    if plan is not None and psi_rod_mlx_shifted is not None:
        rt_rod_mx = batch._rod_forward_unscaled(plan, mx.array(psi_rod_mlx_shifted[None, ...]))
        mx.eval(rt_rod_mx)
        rt_rod = np.asarray(rt_rod_mx)[0].T.astype(np.complex128)
        rt_rod_err = _norm_summary(rt_rod - cq_128)

    # 6. End-to-end local potential action: rod vs full vs numpy c64 vs f64 potential.
    local_rod_mx = batch.apply_local(potential_mx)
    mx.eval(local_rod_mx)
    local_rod = np.asarray(local_rod_mx)[0].T.astype(np.complex128)
    local_full_mx = batch.apply_local(potential_mx, scattered=scattered_mx)
    mx.eval(local_full_mx)
    local_full = np.asarray(local_full_mx)[0].T.astype(np.complex128)
    local_np_c64 = (
        np.fft.fftn(
            (psi_np_c64.astype(np.complex64) * potential_rt_f32[None, ...]).astype(np.complex64),
            axes=(-3, -2, -1),
        )
        .reshape((n_bands, -1))[:, active_idx]
        .T.astype(np.complex128)
    )
    vloc_vf64_c128 = (
        np.fft.fftn(w_f64_mul_c128, axes=(-3, -2, -1)).reshape((n_bands, -1))[:, active_idx].T
    )
    vloc_vf64_c64_fft_np = (
        np.fft.fftn(
            (psi_np_c64.astype(np.complex64) * v_eff_f64.astype(np.float32)[None, ...]).astype(
                np.complex64
            ),
            axes=(-3, -2, -1),
        )
        .reshape((n_bands, -1))[:, active_idx]
        .T.astype(np.complex128)
    )
    vloc_f64_mul_c64_fft_mlx_mx = batch.gather(
        mx.fft.fftn(
            mx.array(w_f64_mul_c128.astype(np.complex64)[None, ...]),
            s=grid_shape,
            axes=(-3, -2, -1),
        )
    )
    mx.eval(vloc_f64_mul_c64_fft_mlx_mx)
    vloc_f64_mul_c64_fft_mlx = np.asarray(vloc_f64_mul_c64_fft_mlx_mx)[0].T.astype(np.complex128)

    # Production local+kinetic operator.
    full_grid_mx = layout.unpack_fresh(cq_mx, single=False)
    lk_prod_op = PeriodicKohnShamOperator(basis, potential_mx)
    lk_prod = (
        np.asarray(lk_prod_op.apply(full_grid_mx))
        .reshape((n_bands, -1))[:, active_idx]
        .T.astype(np.complex128)
    )

    # 7. Nonlocal term isolation.
    beta_gen_vs_f64 = float(np.max(np.abs(beta_rt_c128 - beta_f64)))
    beta_f64_cast_c64 = beta_f64.astype(np.complex64).astype(np.complex128)
    beta_gen_vs_f64_cast = float(np.max(np.abs(beta_rt_c128 - beta_f64_cast_c64)))
    beta_cast_only = float(np.max(np.abs(beta_f64_cast_c64 - beta_f64)))

    # Overlap beta^H @ cq across implementations.
    ov_mlx_unchunked_mx = mx.matmul(mx.conjugate(beta_rt_mx), mx.transpose(cq_mx))
    mx.eval(ov_mlx_unchunked_mx)
    ov_mlx_unchunked = np.asarray(ov_mlx_unchunked_mx).astype(np.complex128)
    ov_mlx_kahan_1024 = _kahan_chunked_overlap_mlx(beta_rt_mx, cq_mx, 1024).astype(np.complex128)
    ov_mlx_kahan_512 = _kahan_chunked_overlap_mlx(beta_rt_mx, cq_mx, 512).astype(np.complex128)
    ov_mlx_kahan_256 = _kahan_chunked_overlap_mlx(beta_rt_mx, cq_mx, 256).astype(np.complex128)
    ov_np_c64_unchunked = (beta_rt_c64.conj() @ cq).astype(np.complex128)
    ov_np_c64_kahan_1024 = _kahan_chunked_overlap_np_c64(beta_rt_c64, cq, 1024).astype(
        np.complex128
    )
    ov_df_rt = _df_complex_from_tuple(
        _df_complex_matmul(_df_complex_pair(beta_rt_c64), _df_complex_pair(cq), conj_a=True)
    )
    ov_f64_beta = beta_f64.conj() @ cq_128

    def _amp_metrics(ov_test: np.ndarray, label: str) -> dict[str, Any]:
        ov_err = ov_test - ov_exact
        d_ov_err = coupling_rt_f64 @ ov_err
        bp_err = beta_rt_c128.T @ d_ov_err
        ov_norm = np.linalg.norm(ov_err, axis=0)
        d_norm = np.linalg.norm(d_ov_err, axis=0)
        bp_norm = np.linalg.norm(bp_err, axis=0)
        amp_d = np.where(ov_norm > 0, d_norm / np.maximum(ov_norm, 1e-30), 0.0)
        amp_total = np.where(ov_norm > 0, bp_norm / np.maximum(ov_norm, 1e-30), 0.0)
        return {
            "label": label,
            "overlap_err_max": float(np.max(ov_norm)),
            "overlap_err_per_band": [float(v) for v in ov_norm],
            "after_coupling_err_max": float(np.max(d_norm)),
            "after_backproj_err_max": float(np.max(bp_norm)),
            "coupling_amplification_max": float(np.max(amp_d)),
            "total_amplification_max": float(np.max(amp_total)),
        }

    # Coupling multiply D @ ov isolation (on exact ov rounded once to c64).
    ov_c64 = ov_exact.astype(np.complex64)
    mixed_mlx_mx = mx.matmul(nonlocal_op._flattened_coupling, mx.array(ov_c64))
    mx.eval(mixed_mlx_mx)
    mixed_mlx = np.asarray(mixed_mlx_mx).astype(np.complex128)
    mixed_np_c64 = (coupling_rt_f32 @ ov_c64).astype(np.complex128)
    mixed_d_f64_ov_c128 = coupling_f64 @ ov_exact
    mixed_d_rt_ov_c64 = coupling_rt_f64 @ ov_c64.astype(np.complex128)

    # Back-projection beta^T @ mixed isolation (on exact mixed rounded once to c64).
    mixed_c64 = mixed_exact.astype(np.complex64)
    bp_mlx_mx = mx.matmul(mx.transpose(mx.array(mixed_c64)), beta_rt_mx)
    mx.eval(bp_mlx_mx)
    bp_mlx = np.asarray(bp_mlx_mx).T.astype(np.complex128)
    bp_np_c64 = (beta_rt_c64.T @ mixed_c64).astype(np.complex128)
    bp_c128_on_mixed_c64 = beta_rt_c128.T @ mixed_c64.astype(np.complex128)
    bp_df = _df_complex_from_tuple(
        _df_complex_matmul(
            tuple(np.ascontiguousarray(part.T) for part in _df_complex_pair(beta_rt_c64)),
            _df_complex_pair(mixed_c64),
            conj_a=False,
        )
    )

    # Full production nonlocal apply.
    vnl_prod = (
        np.asarray(nonlocal_op.apply(full_grid_mx))
        .reshape((n_bands, -1))[:, active_idx]
        .T.astype(np.complex128)
    )
    vnl_beta_f64_d_rt = beta_f64.T @ (coupling_rt_f64 @ (beta_f64.conj() @ cq_128))
    vnl_beta_rt_d_f64 = beta_rt_c128.T @ (coupling_f64 @ (beta_rt_c128.conj() @ cq_128))
    vnl_full_f64 = beta_f64.T @ (coupling_f64 @ (beta_f64.conj() @ cq_128))
    # Also literal float32-pair double-float nonlocal on runtime inputs and f64 inputs.
    vnl_df_rt = _df_nonlocal_action(beta_rt_c64, coupling_rt_f32, cq).astype(np.complex128)
    vnl_df_f64 = _df_nonlocal_action(beta_f64, coupling_f64, cq).astype(np.complex128)

    # Also test end-to-end production operator.
    prod_op = PeriodicKohnShamOperator(basis, potential_mx, nonlocal_op)
    actual_prod = (
        np.asarray(prod_op.apply(full_grid_mx))
        .reshape((n_bands, -1))[:, active_idx]
        .T.astype(np.complex128)
    )

    # 8. Cancellation diagnostics.
    t_norms = np.linalg.norm(t_exact, axis=0)
    vloc_norms = np.linalg.norm(vloc_exact, axis=0)
    vnl_norms = np.linalg.norm(vnl_exact, axis=0)
    t_plus_vloc_norms = np.linalg.norm(t_exact + vloc_exact, axis=0)
    h_norms = np.linalg.norm(h_exact, axis=0)
    res_norms = np.linalg.norm(h_exact - cq_128 * eq_64[None, :], axis=0)
    t_err_vec = t_mlx.astype(np.complex128) - t_exact
    vloc_err_vec = local_rod - vloc_exact
    vnl_err_vec = vnl_prod - vnl_exact
    act_err_vec = actual_prod - h_exact
    sum_err_norms = (
        np.linalg.norm(t_err_vec, axis=0)
        + np.linalg.norm(vloc_err_vec, axis=0)
        + np.linalg.norm(vnl_err_vec, axis=0)
    )
    act_err_norms = np.linalg.norm(act_err_vec, axis=0)

    # Prototype fix comparisons against H_rt128 @ cq and H_full_f64 @ cq.
    h_full_f64_cq = t_f64_action + vloc_vf64_c128 + vnl_full_f64

    def _fix_summary(h_cand: np.ndarray) -> dict[str, Any]:
        err_rt = _norm_summary(h_cand - h_exact)
        err_f64 = _norm_summary(h_cand - h_full_f64_cq)
        res_eq = _norm_summary(h_cand - cq_128 * eq_64[None, :])
        return {
            "action_err_vs_rt128_max": err_rt["max"],
            "action_err_vs_rt128_argmax_band": err_rt["argmax_band"],
            "action_err_vs_full_f64_max": err_f64["max"],
            "residual_vs_eq_max": res_eq["max"],
            "below_2e-6_rt128": bool(err_rt["max"] < 2e-6),
            "below_2e-6_residual": bool(res_eq["max"] < 2e-6),
        }

    # Verify MLX production matches sum of isolated terms.
    prod_minus_sum = _norm_summary(
        actual_prod - (t_mlx.astype(np.complex128) + local_rod + vnl_prod)
    )

    result = {
        "lane": lane,
        "basis_size": int(n_g),
        "k_reduced": [float(v) for v in k_reduced],
        "k_cartesian": [float(v) for v in basis.kpoint_cartesian],
        "k_cartesian_f64_vs_f32_max": float(
            np.max(np.abs(k_cart_f64 - np.asarray(basis.kpoint_cartesian, dtype=np.float64)))
        ),
        "rod_fft": rod_info,
        "potential_stats": {
            "v_eff_rt_min": float(np.min(potential_rt_f64)),
            "v_eff_rt_max": float(np.max(potential_rt_f64)),
            "v_eff_rt_rms": float(np.sqrt(np.mean(potential_rt_f64**2))),
            "v_eff_rt_vs_f64_max_abs": float(np.max(np.abs(potential_rt_f64 - v_eff_f64))),
            "v_eff_rt_vs_f64_rms": float(np.sqrt(np.mean((potential_rt_f64 - v_eff_f64) ** 2))),
        },
        "projector_stats": {
            "projector_count": int(beta_rt_c64.shape[0]),
            "beta_rt_fro_norm": float(np.linalg.norm(beta_rt_c128)),
            "beta_gen_vs_f64_max_abs": beta_gen_vs_f64,
            "beta_gen_vs_f64_cast_c64_max_abs": beta_gen_vs_f64_cast,
            "beta_f64_cast_c64_only_max_abs": beta_cast_only,
            "coupling_max_abs": float(np.max(np.abs(coupling_f64))),
            "coupling_spectral_norm": float(coupling_svals[0]),
            "coupling_min_singular_value": float(coupling_svals[-1]),
            "coupling_condition_number": float(coupling_svals[0] / coupling_svals[-1]),
            "coupling_rt_vs_f64_max_abs": float(np.max(np.abs(coupling_rt_f64 - coupling_f64))),
            "coupling_blocks_summary": [
                {
                    "block": b["block"],
                    "size": b["size"],
                    "max_abs": b["max_abs"],
                    "spectral_norm": b["spectral_norm"],
                    "condition_number": b["condition_number"],
                }
                for b in coupling_blocks
            ],
        },
        "end_to_end": {
            "dense_residual": _norm_summary(h_rt128 @ evecs_128 - evecs_128 * evals_128[None, :]),
            "rounded_residual": _norm_summary(h_dense_check - cq_128 * eq_64[None, :]),
            "mlx_residual": _norm_summary(actual_prod - cq_128 * eq_64[None, :]),
            "action_error": _norm_summary(act_err_vec),
            "local_plus_kinetic_error": _norm_summary(lk_prod - (t_exact + vloc_exact)),
            "nonlocal_error": _norm_summary(vnl_err_vec),
            "prod_minus_term_sum_max": prod_minus_sum["max"],
        },
        "kinetic_isolation": {
            "t_mlx_vs_t_rt128": _norm_summary(t_err_exec),
            "t_f64_vs_t_rt128": _norm_summary(t_quant_err),
            "t_norm_max": float(np.max(t_norms)),
            "t_max_entry": float(np.max(kinetic_rt_f64)),
        },
        "scatter_gather": {
            "scatter_max_abs_err": scatter_err,
            "gather_max_abs_err": gather_err,
        },
        "fft_isolation": {
            "inverse_mlx_full_vs_c128": _norm_summary(
                (psi_full_mlx - psi_exact_real).reshape((n_bands, -1)).T
            ),
            "inverse_np_c64_vs_c128": _norm_summary(
                (psi_np_c64 - psi_exact_real).reshape((n_bands, -1)).T
            ),
            "inverse_mlx_rod_vs_c128_shifted": psi_rod_err,
            "inverse_mlx_rod_vs_full": psi_rod_vs_full,
            "real_space_mul_exact_norm": w_mul_norm_exact,
            "real_space_mul_f32_vs_f32_c128_on_psic64": _norm_summary(
                (w_f32_mul_c64.astype(np.complex128) - w_rt_on_psic64).reshape((n_bands, -1)).T
            ),
            "real_space_mul_f32_on_psic64_vs_exact": _norm_summary(
                (w_f32_mul_c64.astype(np.complex128) - w_exact_real).reshape((n_bands, -1)).T
            ),
            "real_space_mul_v_rt_vs_v_f64_on_psic64": _norm_summary(
                (w_rt_on_psic64 - w_f64_on_psic64).reshape((n_bands, -1)).T
            ),
            "real_space_mul_v_rt_vs_v_f64_on_exact": _norm_summary(
                (w_exact_real - w_f64_mul_c128).reshape((n_bands, -1)).T
            ),
            "real_space_mul_from_mlx_full_vs_exact": _norm_summary(
                (w_from_mlx_full - w_exact_real).reshape((n_bands, -1)).T
            ),
            "forward_mlx_full_vs_c128": _norm_summary(vloc_full_mlx_fwd - vloc_exact),
            "forward_np_c64_vs_c128": _norm_summary(
                vloc_np_c64_fwd.astype(np.complex128) - vloc_exact
            ),
            "forward_mlx_rod_vs_c128": vloc_rod_fwd_err,
            "roundtrip_mlx_full_vs_cq": _norm_summary(rt_full - cq_128),
            "roundtrip_np_c64_vs_cq": _norm_summary(rt_np_c64.astype(np.complex128) - cq_128),
            "roundtrip_mlx_rod_vs_cq": rt_rod_err,
            "local_mlx_rod_vs_c128": _norm_summary(vloc_err_vec),
            "local_mlx_full_vs_c128": _norm_summary(local_full - vloc_exact),
            "local_np_c64_vs_c128": _norm_summary(local_np_c64 - vloc_exact),
            "local_mlx_rod_vs_full": _norm_summary(local_rod - local_full),
            "local_vf64_c128_vs_vrt_c128": _norm_summary(vloc_vf64_c128 - vloc_exact),
            "local_vf64_c64_fft_np_vs_vrt_c128": _norm_summary(vloc_vf64_c64_fft_np - vloc_exact),
            "local_f64_mul_c64_fft_mlx_vs_vrt_c128": _norm_summary(
                vloc_f64_mul_c64_fft_mlx - vloc_exact
            ),
            "local_plus_kinetic_rod_vs_c128": _norm_summary(
                t_mlx.astype(np.complex128) + local_rod - (t_exact + vloc_exact)
            ),
            "local_plus_kinetic_full_vs_c128": _norm_summary(
                t_mlx.astype(np.complex128) + local_full - (t_exact + vloc_exact)
            ),
        },
        "nonlocal_isolation": {
            "exact_overlap_norm_max": float(np.max(np.linalg.norm(ov_exact, axis=0))),
            "exact_mixed_norm_max": float(np.max(np.linalg.norm(mixed_exact, axis=0))),
            "exact_vnl_norm_max": float(np.max(vnl_norms)),
            "overlap_variants": [
                _amp_metrics(ov_mlx_unchunked, "mlx_matmul_unchunked"),
                _amp_metrics(ov_mlx_kahan_1024, "mlx_kahan_chunk1024"),
                _amp_metrics(ov_mlx_kahan_512, "mlx_kahan_chunk512"),
                _amp_metrics(ov_mlx_kahan_256, "mlx_kahan_chunk256"),
                _amp_metrics(ov_np_c64_unchunked, "np_c64_unchunked"),
                _amp_metrics(ov_np_c64_kahan_1024, "np_c64_kahan_chunk1024"),
                _amp_metrics(ov_df_rt, "df_f32pair_chunk256"),
                _amp_metrics(ov_f64_beta, "c128_beta_f64_vs_beta_rt"),
            ],
            "coupling_multiply": {
                "mlx_f32_on_ov_c64_vs_c128": _norm_summary(mixed_mlx - mixed_exact),
                "np_c64_on_ov_c64_vs_c128": _norm_summary(mixed_np_c64 - mixed_exact),
                "d_rt_on_ov_c64_vs_c128": _norm_summary(mixed_d_rt_ov_c64 - mixed_exact),
                "d_f64_vs_d_rt_on_exact_ov": _norm_summary(mixed_d_f64_ov_c128 - mixed_exact),
            },
            "back_projection": {
                "mlx_c64_on_mixed_c64_vs_c128": _norm_summary(bp_mlx - vnl_exact),
                "np_c64_on_mixed_c64_vs_c128": _norm_summary(bp_np_c64 - vnl_exact),
                "c128_on_mixed_c64_vs_c128": _norm_summary(bp_c128_on_mixed_c64 - vnl_exact),
                "df_f32pair_on_mixed_c64_vs_c128": _norm_summary(bp_df - vnl_exact),
            },
            "storage_precision": {
                "vnl_beta_f64_d_rt_vs_rt": _norm_summary(vnl_beta_f64_d_rt - vnl_exact),
                "vnl_beta_rt_d_f64_vs_rt": _norm_summary(vnl_beta_rt_d_f64 - vnl_exact),
                "vnl_full_f64_vs_rt": _norm_summary(vnl_full_f64 - vnl_exact),
                "vnl_df_rt_vs_rt": _norm_summary(vnl_df_rt - vnl_exact),
                "vnl_df_f64_vs_rt": _norm_summary(vnl_df_f64 - vnl_exact),
                "vnl_df_f64_vs_full_f64": _norm_summary(vnl_df_f64 - vnl_full_f64),
            },
        },
        "cancellation": {
            "t_norm_per_band": [float(v) for v in t_norms],
            "vloc_norm_per_band": [float(v) for v in vloc_norms],
            "vnl_norm_per_band": [float(v) for v in vnl_norms],
            "t_plus_vloc_norm_per_band": [float(v) for v in t_plus_vloc_norms],
            "h_norm_per_band": [float(v) for v in h_norms],
            "residual_norm_per_band": [float(v) for v in res_norms],
            "t_vloc_cancel_ratio_max": float(
                np.max((t_norms + vloc_norms) / np.maximum(t_plus_vloc_norms, 1e-30))
            ),
            "total_cancel_ratio_max": float(
                np.max((t_norms + vloc_norms + vnl_norms) / np.maximum(h_norms, 1e-30))
            ),
            "term_sum_over_action_err_ratio": [
                float(s / max(a, 1e-30)) for s, a in zip(sum_err_norms, act_err_norms, strict=True)
            ],
            "term_err_max": {
                "t": float(np.max(np.linalg.norm(t_err_vec, axis=0))),
                "vloc": float(np.max(np.linalg.norm(vloc_err_vec, axis=0))),
                "vnl": float(np.max(np.linalg.norm(vnl_err_vec, axis=0))),
                "sum_bound": float(np.max(sum_err_norms)),
                "actual": float(np.max(act_err_norms)),
            },
        },
        "prototype_fixes": {
            "prod_current": _fix_summary(actual_prod),
            "df_nonlocal_rt_plus_mlx_rod_local": _fix_summary(
                t_mlx.astype(np.complex128) + local_rod + vnl_df_rt
            ),
            "df_nonlocal_rt_plus_mlx_full_local": _fix_summary(
                t_mlx.astype(np.complex128) + local_full + vnl_df_rt
            ),
            "df_nonlocal_f64_plus_mlx_rod_local": _fix_summary(
                t_mlx.astype(np.complex128) + local_rod + vnl_df_f64
            ),
            "df_nonlocal_f64_plus_f64_mul_c64_fft_mlx": _fix_summary(
                t_f64_action + vloc_f64_mul_c64_fft_mlx + vnl_df_f64
            ),
            "df_nonlocal_rt_plus_c128_local_vrt": _fix_summary(
                t_exact + vloc_exact + vnl_df_rt
            ),
            "df_nonlocal_rt_plus_c128_local_vrt_kf64": _fix_summary(
                t_f64_action + vloc_exact + vnl_df_rt
            ),
            "exact_c128_all_rt_inputs": _fix_summary(h_exact),
            "exact_c128_all_f64_inputs": _fix_summary(h_full_f64_cq),
        },
    }
    return result, cq_mx, h_exact


def diagnose_point_all_lanes(
    manifest: Path,
    point: Path,
    lanes: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run complete operator isolation across explicit k-point lanes of one point."""

    _require_cpu_device()
    t0 = perf_counter()
    workload, resources = load_mgo_workload(manifest)
    _check_workload(workload["workload_fingerprint"])
    report = json.loads(point.read_text())
    spec = report["point"]
    density_path = point.with_name("density.npy")
    if not (
        spec["workload_fingerprint"] == workload["workload_fingerprint"]
        and spec["runtime_fingerprint"] == runtime_fingerprint()
        and spec["pseudopotential_mode"] == "q10"
        and spec["cell_representation"] == "primitive"
        and spec["symmetry_reduction"] == "full_cubic_point_group"
        and report["result"]["density_artifact"]["sha256"] == sha256_file(density_path)
    ):
        raise ValueError("expected original q10 point with matching runtime and density")

    cell, positions = _system_geometry(
        workload["primitive_system"],
        spec["lattice_constant_angstrom"] * ANGSTROM_TO_BOHR,
    )
    system = PeriodicDFTSystem(
        cell,
        spec["fft_shape"],
        positions,
        electron_count=16,
        pseudopotentials=(
            read_gth(resources["mg_q10"], element="Mg", name="GTH-PBE-q10"),
            read_gth(resources["o_q6"], element="O", name="GTH-PBE-q6"),
        ),
    )
    if report["method"]["system_fingerprint"] != system.fingerprint:
        raise ValueError("system fingerprint mismatch")
    density_f32 = np.load(density_path, allow_pickle=False)
    rec_vecs_f64 = _reciprocal_vectors_f64(np.asarray(system.grid.cell.matrix), system.grid.shape)

    with _ProjectorCache() as cache:
        ctrl = _PeriodicSCFController.create(
            system,
            cutoff_hartree=spec["cutoff_hartree"],
            kpoint_mesh=_kpoint_mesh(spec, cell),
            n_bands=8,
            config=_scf_config(
                workload,
                max_batch_transient_bytes=spec["max_batch_transient_bytes"],
            ),
            xc_functional=None,
            initial_density=mx.array(density_f32),
            initial_coefficients=None,
            basis_integer_g=None,
            observer=None,
            projector_cache=cache,
            resume_state=None,
            checkpoint_callback=None,
            checkpoint_iteration=None,
        )
        selected = tuple(ctrl.setup.owned_indices) if lanes is None else tuple(lanes)
        for lane in selected:
            if lane not in ctrl.setup.owned_indices:
                raise ValueError(f"lane {lane} is not an owned k-point index")
        _, _, potential_mx = ctrl._effective_potential()
        lane_results: list[dict[str, Any]] = []
        batch_ops: list[PeriodicKohnShamOperator] = []
        batch_states = []
        batch_oracles = []
        for lane in selected:
            k_red = tuple(float(v) for v in ctrl.setup.kpoint_mesh.points[lane].vector)
            res, cq_mx, h_exact = _isolate_lane(
                ctrl.setup.bases[lane],
                potential_mx,
                ctrl.setup.nonlocal_operators[lane],
                system,
                density_f32,
                rec_vecs_f64,
                lane,
                k_red,
            )
            lane_results.append(res)
            if len(selected) > 1:
                basis = ctrl.setup.bases[lane]
                batch_ops.append(
                    PeriodicKohnShamOperator(
                        basis,
                        potential_mx,
                        ctrl.setup.nonlocal_operators[lane],
                    )
                )
                batch_states.append(basis._state_from_compact(cq_mx))
                batch_oracles.append(h_exact)

        # Check multi-lane batched apply on CPU against single-lane apply.
        batched_check: dict[str, Any] | None = None
        if len(selected) > 1:
            policy = ctrl.setup.config._compact_batch_policy()
            batch_out = PeriodicKohnShamOperator._apply_compact_batch(
                batch_ops,
                batch_states,
                policy=policy,
            )
            batched_action_errs = {}
            batched_nl_errs = {}
            for idx, lane in enumerate(selected):
                act = np.asarray(batch_out.action_for(idx).values).T.astype(np.complex128)
                err = float(np.max(np.linalg.norm(act - batch_oracles[idx], axis=0)))
                batched_action_errs[str(lane)] = err
                batched_nl_errs[str(lane)] = float(
                    abs(err - lane_results[idx]["end_to_end"]["action_error"]["max"])
                )
            batched_check = {
                "lanes": list(selected),
                "action_error_max_by_lane": batched_action_errs,
                "abs_diff_vs_single_lane_max_by_lane": batched_nl_errs,
                "worst_lane": int(max(batched_action_errs, key=batched_action_errs.get)),
                "worst_action_error_max": float(max(batched_action_errs.values())),
            }

    worst_res = max(lane_results, key=lambda r: r["end_to_end"]["mlx_residual"]["max"])
    worst_act = max(lane_results, key=lambda r: r["end_to_end"]["action_error"]["max"])
    worst_lk = max(lane_results, key=lambda r: r["end_to_end"]["local_plus_kinetic_error"]["max"])
    worst_nl = max(lane_results, key=lambda r: r["end_to_end"]["nonlocal_error"]["max"])
    return {
        "evidence": "project-derived",
        "device": str(mx.default_device()),
        "platform": platform.platform(),
        "report_path": str(point),
        "report_sha256": sha256_file(point),
        "density_sha256": sha256_file(density_path),
        "profile": spec["profile"],
        "volume_index": int(spec["volume_index"]),
        "cutoff_hartree": float(spec["cutoff_hartree"]),
        "fft_shape": list(spec["fft_shape"]),
        "saved_scf_converged": bool(report["result"]["converged"]),
        "saved_scf_iterations": int(report["result"]["scf_iterations"]),
        "saved_max_orbital_residual": float(report["result"]["maximum_orbital_residual"]),
        "saved_total_energy_hartree": float(report["result"]["total_energy_hartree"]),
        "elapsed_seconds": float(perf_counter() - t0),
        "peak_rss_bytes": _rss_bytes(),
        "summary": {
            "lanes_checked": [r["lane"] for r in lane_results],
            "worst_mlx_residual": {
                "lane": worst_res["lane"],
                "value": worst_res["end_to_end"]["mlx_residual"]["max"],
                "band": worst_res["end_to_end"]["mlx_residual"]["argmax_band"],
            },
            "worst_action_error": {
                "lane": worst_act["lane"],
                "value": worst_act["end_to_end"]["action_error"]["max"],
                "band": worst_act["end_to_end"]["action_error"]["argmax_band"],
            },
            "worst_local_plus_kinetic_error": {
                "lane": worst_lk["lane"],
                "value": worst_lk["end_to_end"]["local_plus_kinetic_error"]["max"],
                "band": worst_lk["end_to_end"]["local_plus_kinetic_error"]["argmax_band"],
            },
            "worst_nonlocal_error": {
                "lane": worst_nl["lane"],
                "value": worst_nl["end_to_end"]["nonlocal_error"]["max"],
                "band": worst_nl["end_to_end"]["nonlocal_error"]["argmax_band"],
            },
        },
        "batched_apply_check": batched_check,
        "lanes": lane_results,
    }


# ---------------------------------------------------------------------------
# Small CPU complex128 iterative SCF baseline (no Metal, no production edits).
# ---------------------------------------------------------------------------


def _pulay_mix_f64(
    densities: list[np.ndarray],
    residuals: list[np.ndarray],
    current: np.ndarray,
    target: np.ndarray,
    *,
    beta: float,
    history_size: int,
    regularization: float,
) -> np.ndarray:
    residual = target - current
    densities.append(current.copy())
    residuals.append(residual.copy())
    if len(densities) > history_size:
        densities.pop(0)
        residuals.pop(0)
    m = len(densities)
    if m < 2:
        return current + beta * residual
    mat = np.full((m + 1, m + 1), -1.0, dtype=np.float64)
    mat[-1, -1] = 0.0
    flat_r = np.stack([r.ravel() for r in residuals], axis=0)
    gram = flat_r @ flat_r.T
    mat[:m, :m] = gram + regularization * np.eye(m, dtype=np.float64)
    rhs = np.zeros(m + 1, dtype=np.float64)
    rhs[-1] = -1.0
    try:
        sol = np.linalg.solve(mat, rhs)
        coeffs = sol[:m]
    except np.linalg.LinAlgError:
        return current + beta * residual
    if not np.all(np.isfinite(coeffs)):
        return current + beta * residual
    mixed_d = sum(c * d for c, d in zip(coeffs, densities, strict=True))
    mixed_r = sum(c * r for c, r in zip(coeffs, residuals, strict=True))
    return mixed_d + beta * mixed_r


def _davidson_c128(
    active_idx: np.ndarray,
    grid_shape: tuple[int, int, int],
    kinetic: np.ndarray,
    potential: np.ndarray,
    beta: np.ndarray,
    coupling: np.ndarray,
    initial: np.ndarray,
    *,
    n_bands: int,
    tolerance: float,
    max_iterations: int = 48,
    max_subspace_size: int = 96,
    preconditioner_floor: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Matrix-free complex128 block-Davidson eigensolver for one k-point lane."""

    grid_size = int(np.prod(grid_shape))

    def apply_h(vecs: np.ndarray) -> np.ndarray:
        m = vecs.shape[1]
        if m > n_bands:
            chunks = [apply_h(vecs[:, start : start + n_bands]) for start in range(0, m, n_bands)]
            return np.concatenate(chunks, axis=1)
        grid = np.zeros((m, grid_size), dtype=np.complex128)
        grid[:, active_idx] = vecs.T
        real = np.fft.ifftn(grid.reshape((m, *grid_shape)), axes=(-3, -2, -1))
        local = (
            np.fft.fftn(real * potential[None, ...], axes=(-3, -2, -1))
            .reshape((m, grid_size))[:, active_idx]
            .T
        )
        ov = beta.conj() @ vecs
        nonlocal_part = beta.T @ (coupling @ ov)
        return kinetic[:, None] * vecs + local + nonlocal_part

    def orthonormalize(vecs: np.ndarray) -> np.ndarray:
        q, _ = np.linalg.qr(vecs, mode="reduced")
        return q

    sub = orthonormalize(initial[:, :n_bands].astype(np.complex128))
    h_sub = apply_h(sub)
    h_calls = sub.shape[1]
    evals = np.zeros(n_bands, dtype=np.float64)
    evecs = sub[:, :n_bands]
    res_norms = np.full(n_bands, math.inf, dtype=np.float64)
    for _ in range(max_iterations):
        proj = sub.conj().T @ h_sub
        proj = 0.5 * (proj + proj.conj().T)
        w, u = eigh(proj)
        evals = w[:n_bands]
        u_occ = u[:, :n_bands]
        evecs = sub @ u_occ
        h_evecs = h_sub @ u_occ
        residuals = h_evecs - evecs * evals[None, :]
        res_norms = np.linalg.norm(residuals, axis=0)
        if float(np.max(res_norms)) <= tolerance:
            break
        unconv = np.flatnonzero(res_norms > tolerance)
        denom = kinetic[:, None] - evals[None, unconv]
        sign = np.where(denom >= 0.0, 1.0, -1.0)
        safe_denom = np.where(
            np.abs(denom) < preconditioner_floor,
            sign * preconditioner_floor,
            denom,
        )
        new_vecs = residuals[:, unconv] / safe_denom
        # Two-pass classical Gram-Schmidt against current subspace.
        for _ in range(2):
            new_vecs = new_vecs - sub @ (sub.conj().T @ new_vecs)
        norms = np.linalg.norm(new_vecs, axis=0)
        keep = norms > 1e-12
        if not np.any(keep):
            break
        new_vecs = new_vecs[:, keep]
        new_q = orthonormalize(new_vecs)
        # Drop nearly dependent directions after QR.
        if sub.shape[1] + new_q.shape[1] > max_subspace_size:
            keep_count = max(n_bands, min(2 * n_bands, max_subspace_size - new_q.shape[1]))
            sub = orthonormalize(sub @ u[:, :keep_count])
            h_sub = apply_h(sub)
            h_calls += sub.shape[1]
            for _ in range(2):
                new_q = new_q - sub @ (sub.conj().T @ new_q)
            knorms = np.linalg.norm(new_q, axis=0)
            new_q = new_q[:, knorms > 1e-12]
            if new_q.shape[1] == 0:
                break
            new_q = orthonormalize(new_q)
        h_new = apply_h(new_q)
        h_calls += new_q.shape[1]
        sub = np.concatenate([sub, new_q], axis=1)
        h_sub = np.concatenate([h_sub, h_new], axis=1)

    # Final direct residual check on orthonormalized occupied eigenvectors.
    evecs = orthonormalize(evecs[:, :n_bands])
    h_direct = apply_h(evecs)
    h_calls += n_bands
    evals = np.real(np.sum(evecs.conj() * h_direct, axis=0))
    res_norms = np.linalg.norm(h_direct - evecs * evals[None, :], axis=0)
    return evals, evecs, res_norms, h_calls


def _run_cpu_c128_scf_point(
    manifest: Path,
    *,
    cutoff_hartree: float,
    fft_shape: tuple[int, int, int],
    volume_index: int,
    lattice_constant_angstrom: float,
    profile: str,
    max_batch_transient_bytes: int = 536870912,
    compare_report: Path | None = None,
) -> dict[str, Any]:
    """Run one cold CPU complex128 iterative SCF point for primitive MgO q10."""

    _require_cpu_device()
    tracemalloc.start()
    t_total_start = perf_counter()
    workload, resources = load_mgo_workload(manifest)
    _check_workload(workload["workload_fingerprint"])
    a_bohr = float(lattice_constant_angstrom) * ANGSTROM_TO_BOHR
    cell, positions = _system_geometry(workload["primitive_system"], a_bohr)
    system = PeriodicDFTSystem(
        cell,
        fft_shape,
        positions,
        electron_count=16,
        pseudopotentials=(
            read_gth(resources["mg_q10"], element="Mg", name="GTH-PBE-q10"),
            read_gth(resources["o_q6"], element="O", name="GTH-PBE-q6"),
        ),
    )
    spec = {
        "kpoint_centering": "gamma",
        "kpoint_mesh": [4, 4, 4],
        "symmetry_reduction": "full_cubic_point_group",
    }
    grid_shape = system.grid.shape
    grid_size = int(system.grid.size)
    volume = float(system.grid.volume)
    dv = float(system.grid.dv)
    n_bands = 8
    n_electrons = 16.0
    cell_matrix = np.asarray(system.grid.cell.matrix, dtype=np.float64)
    pos_f64 = np.asarray(system.positions, dtype=np.float64)
    rec_vecs_f64 = _reciprocal_vectors_f64(cell_matrix, grid_shape)
    b_rows = 2.0 * math.pi * np.linalg.inv(cell_matrix).T

    # Non-aliasing bound for primitive FCC cell (|a_i| = a / sqrt(2)).
    non_aliasing_bound_4r = 4.0 * a_bohr * math.sqrt(float(cutoff_hartree)) / (2.0 * math.pi)
    cubic_4r_info = 4.0 * a_bohr * math.sqrt(2.0 * float(cutoff_hartree)) / (2.0 * math.pi)
    min_grid = min(grid_shape)
    max_abs_g = 0
    max_g_span = 0

    with _ProjectorCache() as cache:
        ctrl = _PeriodicSCFController.create(
            system,
            cutoff_hartree=float(cutoff_hartree),
            kpoint_mesh=_kpoint_mesh(spec, cell),
            n_bands=n_bands,
            config=_scf_config(
                workload,
                max_batch_transient_bytes=max_batch_transient_bytes,
            ),
            xc_functional=None,
            initial_density=None,
            initial_coefficients=None,
            basis_integer_g=None,
            observer=None,
            projector_cache=cache,
            resume_state=None,
            checkpoint_callback=None,
            checkpoint_iteration=None,
        )
        sym_plan = ctrl.setup.density_symmetry_plan
        if sym_plan is None:
            raise RuntimeError("expected cubic point-group density symmetry plan")
        perms_np = [np.asarray(p, dtype=np.int64) for p in sym_plan.permutations]
        id_perm = sym_plan.identity_permutation_index
        terms_by_lane = sym_plan.terms_by_explicit_index
        owned = list(ctrl.setup.owned_indices)
        k_weights = [float(ctrl.setup.kpoint_mesh.points[idx].weight) for idx in owned]
        lane_data = []
        coupling_f64, _ = _build_gth_coupling_f64(system.pseudopotentials)
        for lane in owned:
            basis = ctrl.setup.bases[lane]
            layout = basis._layout
            active_idx = layout._active_flat_indices_np.astype(np.int64)
            integer_g_int = layout._active_integer_g_np
            max_abs_g = max(max_abs_g, int(np.max(np.abs(integer_g_int))))
            span = integer_g_int.max(axis=0) - integer_g_int.min(axis=0) + 1
            max_g_span = max(max_g_span, int(np.max(span)))
            integer_g = integer_g_int.astype(np.float64)
            k_red = np.asarray(ctrl.setup.kpoint_mesh.points[lane].vector, dtype=np.float64)
            shifted = (integer_g + k_red[None, :]) @ b_rows
            kinetic = 0.5 * np.sum(shifted * shifted, axis=1)
            beta_f64 = _build_gth_projectors_f64(system.pseudopotentials, pos_f64, shifted, volume)
            order = np.argsort(kinetic)[:n_bands]
            init = np.zeros((len(active_idx), n_bands), dtype=np.complex128)
            init[order, np.arange(n_bands)] = 1.0
            lane_data.append(
                {
                    "lane": lane,
                    "active_idx": active_idx,
                    "kinetic": kinetic,
                    "beta": beta_f64,
                    "evecs": init,
                }
            )

    v_loc_f64 = _gth_local_potential_f64(system.pseudopotentials, pos_f64, rec_vecs_f64, volume)
    ewald_energy = float(
        periodic_ewald_energy(
            [float(p.valence_charge) for p in system.pseudopotentials],
            pos_f64,
            cell_matrix,
        )
    )
    density = np.full(grid_shape, n_electrons / volume, dtype=np.float64)
    scf_cfg = workload["solver"]["scf"]
    dav_cfg = workload["solver"]["davidson"]
    densities_hist: list[np.ndarray] = []
    residuals_hist: list[np.ndarray] = []
    setup_seconds = perf_counter() - t_total_start

    pot_seconds = 0.0
    eig_seconds = 0.0
    den_seconds = 0.0
    total_h_calls = 0
    prev_energy = math.inf
    energy_delta = math.inf
    density_residual = math.inf
    max_orb_res = math.inf
    max_ortho_err = 0.0
    raw_target_electron_count = math.nan
    raw_electron_count_error = math.nan
    all_finite = True
    total_energy = math.nan
    converged = False
    iters_done = 0
    iter_times: list[float] = []
    density_scale = (grid_size * grid_size) / volume
    v_eff_min = math.nan
    v_eff_max = math.nan
    v_eff_rms = math.nan

    for iteration in range(1, int(scf_cfg["max_iterations"]) + 1):
        t_iter = perf_counter()
        iters_done = iteration
        t_p = perf_counter()
        v_h, e_h = _hartree_potential_f64(density, rec_vecs_f64, dv)
        _, v_xc, e_xc = _pbe_pw92_f64(density, rec_vecs_f64, dv)
        v_eff = v_loc_f64 + v_h + v_xc
        v_eff_min = float(np.min(v_eff))
        v_eff_max = float(np.max(v_eff))
        v_eff_rms = float(np.sqrt(np.mean(v_eff * v_eff)))
        pot_seconds += perf_counter() - t_p

        if (
            scf_cfg["adaptive_eigensolver_tolerance"]
            and iteration > 1
            and math.isfinite(density_residual)
        ):
            eig_tol = min(
                float(scf_cfg["initial_eigensolver_tolerance"]),
                max(
                    float(dav_cfg["tolerance"]),
                    float(scf_cfg["eigensolver_tolerance_scale"]) * density_residual,
                ),
            )
        elif iteration == 1:
            eig_tol = float(scf_cfg["initial_eigensolver_tolerance"])
        else:
            eig_tol = float(dav_cfg["tolerance"])

        t_e = perf_counter()
        band_energy = 0.0
        max_orb_res = 0.0
        max_ortho_err = 0.0
        raw_densities: dict[int, np.ndarray] = {}
        for item, weight in zip(lane_data, k_weights, strict=True):
            evals, evecs, res_norms, h_calls = _davidson_c128(
                item["active_idx"],
                grid_shape,
                item["kinetic"],
                v_eff,
                item["beta"],
                coupling_f64,
                item["evecs"],
                n_bands=n_bands,
                tolerance=eig_tol,
                max_iterations=int(dav_cfg["max_iterations"]),
                max_subspace_size=int(dav_cfg["max_subspace_size"]),
                preconditioner_floor=float(dav_cfg["preconditioner_floor"]),
            )
            item["evecs"] = evecs
            total_h_calls += h_calls
            band_energy += weight * 2.0 * float(np.sum(evals))
            max_orb_res = max(max_orb_res, float(np.max(res_norms)))
            gram = evecs.conj().T @ evecs
            max_ortho_err = max(max_ortho_err, float(np.max(np.abs(gram - np.eye(n_bands)))))
            grid = np.zeros((n_bands, grid_size), dtype=np.complex128)
            grid[:, item["active_idx"]] = evecs.T
            real = np.fft.ifftn(grid.reshape((n_bands, *grid_shape)), axes=(-3, -2, -1))
            raw_densities[item["lane"]] = (
                np.sum(real.real * real.real + real.imag * real.imag, axis=0) * density_scale
            )
        eig_seconds += perf_counter() - t_e

        t_d = perf_counter()
        target_density = np.zeros(grid_shape, dtype=np.float64)
        for lane, raw_rho in raw_densities.items():
            # Multiply by occupancy 2.0 per band, matching fixed-occupation unpolarized SCF.
            owner_rho = (2.0 * raw_rho).ravel()
            for term in terms_by_lane[lane]:
                if term.permutation_index == id_perm:
                    target_density += term.weight * owner_rho.reshape(grid_shape)
                else:
                    permuted = owner_rho[perms_np[term.permutation_index]].reshape(grid_shape)
                    target_density += term.weight * permuted
        target_count = float(np.sum(target_density) * dv)
        raw_target_electron_count = target_count
        raw_electron_count_error = abs(target_count - n_electrons)
        if not (
            np.all(np.isfinite(v_eff))
            and np.all(np.isfinite(target_density))
            and math.isfinite(target_count)
            and target_count > 0.0
            and math.isfinite(band_energy)
            and math.isfinite(e_h)
            and math.isfinite(e_xc)
        ):
            all_finite = False
            raise RuntimeError(f"non-finite SCF state at iteration {iteration}")
        target_density *= n_electrons / target_count
        density_xc = float(np.sum(density * v_xc) * dv)
        total_energy = band_energy - e_h + e_xc - density_xc + ewald_energy
        if not math.isfinite(total_energy):
            all_finite = False
            raise RuntimeError(f"non-finite total energy at iteration {iteration}")
        delta_rho = target_density - density
        density_residual = float(np.sqrt(np.sum(delta_rho * delta_rho, dtype=np.float64) * dv))
        energy_delta = total_energy - prev_energy if math.isfinite(prev_energy) else math.inf
        prev_energy = total_energy

        if (
            iteration >= int(scf_cfg["min_iterations"])
            and density_residual <= float(scf_cfg["density_tolerance"])
            and abs(energy_delta) <= float(scf_cfg["energy_tolerance_hartree"])
            and max_orb_res <= float(dav_cfg["tolerance"])
        ):
            converged = True
            density = target_density
            den_seconds += perf_counter() - t_d
            iter_times.append(perf_counter() - t_iter)
            break

        mixed = _pulay_mix_f64(
            densities_hist,
            residuals_hist,
            density,
            target_density,
            beta=float(scf_cfg["mixing_beta"]),
            history_size=6,
            regularization=1e-10,
        )
        mixed = np.maximum(mixed, 1e-12)
        mixed *= n_electrons / float(np.sum(mixed) * dv)
        density = mixed
        den_seconds += perf_counter() - t_d
        iter_times.append(perf_counter() - t_iter)

    total_wall = perf_counter() - t_total_start
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    electron_count = float(np.sum(density) * dv)

    saved_block: dict[str, Any] = {}
    if compare_report is not None:
        report = json.loads(compare_report.read_text())
        saved_energy = float(report["result"]["total_energy_hartree"])
        saved_wall = float(report["result"]["elapsed_wall_seconds"])
        saved_converged = bool(report["result"]["converged"])
        saved_block = {
            "report_path": str(compare_report),
            "report_sha256": sha256_file(compare_report),
            "saved_metal_energy_hartree": saved_energy,
            "saved_metal_converged": saved_converged,
            "saved_metal_energy_role": (
                "converged_reference" if saved_converged else "unconverged_diagnostic_only"
            ),
            "saved_metal_scf_iterations": int(report["result"]["scf_iterations"]),
            "saved_metal_max_orbital_residual": float(report["result"]["maximum_orbital_residual"]),
            "saved_metal_wall_seconds": saved_wall,
            "energy_diff_hartree": float(total_energy - saved_energy),
            "energy_diff_mev_per_atom": float(
                (total_energy - saved_energy) * 27211.386245988 / 2.0
            ),
            "cpu_c128_over_metal_ratio": float(total_wall / max(saved_wall, 1e-12)),
        }

    return {
        "evidence": "project-derived",
        "device": "cpu-numpy-scipy-complex128",
        "initial_guess": "cold-uniform-density-kinetic-orbitals",
        "thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
            "MLX_ATOMISTIC_DEVICE": os.environ.get("MLX_ATOMISTIC_DEVICE"),
        },
        "profile": profile,
        "volume_index": int(volume_index),
        "lattice_constant_angstrom": float(lattice_constant_angstrom),
        "lattice_constant_bohr": float(a_bohr),
        "cutoff_hartree": float(cutoff_hartree),
        "fft_shape": list(grid_shape),
        "explicit_kpoint_count": len(owned),
        "basis_sizes": [int(len(item["active_idx"])) for item in lane_data],
        "aliasing_check": {
            "non_aliasing_bound_4r": float(non_aliasing_bound_4r),
            "non_aliasing_margin": float(min_grid - non_aliasing_bound_4r),
            "non_aliasing_ok": bool(min_grid > non_aliasing_bound_4r),
            "max_abs_integer_g": int(max_abs_g),
            "density_conv_min_grid": int(2 * max_g_span - 1),
            "density_conv_ok": bool(min_grid >= 2 * max_g_span - 1),
            "cubic_4r_informational": float(cubic_4r_info),
            "pbe_translation_error_note": (
                "Separate from linear wavefunction/density aliasing, nonlinear PBE-PW92 "
                "grid sampling requires ~96^3 even at 40 Ha for sub-1e-4 Ha/bohr net force."
            ),
        },
        "potential_stats": {
            "v_eff_min": v_eff_min,
            "v_eff_max": v_eff_max,
            "v_eff_rms": v_eff_rms,
        },
        "converged": converged,
        "scf_iterations": iters_done,
        "total_energy_hartree": float(total_energy),
        "density_residual": float(density_residual),
        "energy_delta_hartree": float(energy_delta),
        "all_finite": bool(all_finite and np.all(np.isfinite(density))),
        "max_orbital_residual": float(max_orb_res),
        "max_orthonormality_error": float(max_ortho_err),
        "raw_target_electron_count": float(raw_target_electron_count),
        "raw_electron_count_error": float(raw_electron_count_error),
        "electron_count_error": float(abs(electron_count - n_electrons)),
        "total_h_vector_applies": int(total_h_calls),
        "timings_seconds": {
            "setup": float(setup_seconds),
            "effective_potential": float(pot_seconds),
            "eigensolver": float(eig_seconds),
            "density_and_mixing": float(den_seconds),
            "total_wall": float(total_wall),
            "mean_per_iteration": float(np.mean(iter_times)) if iter_times else 0.0,
        },
        "memory": {
            "peak_rss_bytes": _rss_bytes(),
            "tracemalloc_peak_bytes": int(peak_traced_bytes),
        },
        "comparison": saved_block or None,
    }


def run_cpu_c128_scf_baseline(manifest: Path, point: Path) -> dict[str, Any]:
    """Run and time one small complex128 CPU iterative SCF against a saved report."""

    report = json.loads(point.read_text())
    spec = report["point"]
    result = _run_cpu_c128_scf_point(
        manifest,
        cutoff_hartree=float(spec["cutoff_hartree"]),
        fft_shape=tuple(int(n) for n in spec["fft_shape"]),
        volume_index=int(spec["volume_index"]),
        lattice_constant_angstrom=float(spec["lattice_constant_angstrom"]),
        profile=str(spec["profile"]),
        max_batch_transient_bytes=int(spec["max_batch_transient_bytes"]),
        compare_report=point,
    )
    cmp = result.pop("comparison") or {}
    # Preserve top-level v1 keys used by earlier scf-baseline output.
    for key in (
        "report_path",
        "report_sha256",
        "saved_metal_energy_hartree",
        "energy_diff_hartree",
        "energy_diff_mev_per_atom",
    ):
        if key in cmp:
            result[key] = cmp[key]
    if "saved_metal_wall_seconds" in cmp:
        result["timings_seconds"]["saved_metal_wall_seconds"] = cmp["saved_metal_wall_seconds"]
        result["timings_seconds"]["cpu_c128_over_metal_ratio"] = cmp["cpu_c128_over_metal_ratio"]
    return result


def run_cpu_c128_scf_point(
    manifest: Path,
    *,
    cutoff_hartree: float,
    grid: int,
    volume_index: int,
    compare_report: Path | None = None,
) -> dict[str, Any]:
    """Run one opt-in CPU complex128 SCF point using reference EOS lattice constants."""

    if grid <= 0:
        raise ValueError("grid must be a positive integer")
    if cutoff_hartree <= 0.0:
        raise ValueError("cutoff_hartree must be positive")
    lattices = validation_lattice_constants(load_mgo_eos_references())
    if not 0 <= volume_index < len(lattices):
        raise ValueError(f"volume_index must be in [0, {len(lattices) - 1}]")
    lattice_a = float(lattices[volume_index])
    profile = f"cpu-c128-primitive-c{cutoff_hartree:g}-k4-grid{grid}"
    return _run_cpu_c128_scf_point(
        manifest,
        cutoff_hartree=float(cutoff_hartree),
        fft_shape=(int(grid), int(grid), int(grid)),
        volume_index=int(volume_index),
        lattice_constant_angstrom=lattice_a,
        profile=profile,
        compare_report=compare_report,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--point", type=Path, default=None)
    parser.add_argument("--lanes", type=int, nargs="*", default=None)
    parser.add_argument(
        "--mode",
        choices=("isolate", "scf-baseline", "scf-point"),
        default="isolate",
    )
    parser.add_argument("--cutoff", type=float, default=None)
    parser.add_argument("--grid", type=int, default=None)
    parser.add_argument("--volume-index", type=int, default=None)
    parser.add_argument("--compare-report", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.mode == "scf-point":
        if args.cutoff is None or args.grid is None or args.volume_index is None:
            parser.error("--mode scf-point requires --cutoff, --grid, and --volume-index")
        payload = run_cpu_c128_scf_point(
            args.manifest,
            cutoff_hartree=args.cutoff,
            grid=args.grid,
            volume_index=args.volume_index,
            compare_report=args.compare_report,
        )
    elif args.mode == "scf-baseline":
        if args.point is None:
            parser.error("--mode scf-baseline requires --point")
        payload = run_cpu_c128_scf_baseline(args.manifest, args.point)
    else:
        if args.point is None:
            parser.error("--mode isolate requires --point")
        payload = diagnose_point_all_lanes(args.manifest, args.point, args.lanes)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
