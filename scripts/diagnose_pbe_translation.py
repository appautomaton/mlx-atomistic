"""Measure the PBE integration error under rigid translation of a saved density.

The exact periodic integral has zero translation derivative. This NumPy probe
holds the Fourier series of a converged, unpolarized density fixed, evaluates
PBE-PW92 on successively finer grids, and reports -dE_xc/dx in Hartree/bohr.
Shifts are relative to the saved density. Scan several offsets because a
symmetry point can give zero force even on a poorly converged grid.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

_TERMS = ("lda_exchange", "gradient_exchange", "pw92_correlation", "gradient_correlation")


def _pbe_means(rho: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Spatial means of the four unpolarized energy-density terms, in atomic units."""

    # Use the original PBE s² and t² forms independently of the MLX implementation.
    kappa, mu = 0.804, 0.2195149727645171
    beta, gamma = 0.06672455060314922, (1.0 - np.log(2.0)) / np.pi**2
    kf = (3.0 * np.pi**2 * rho) ** (1.0 / 3.0)
    exchange = -0.75 * kf * rho / np.pi
    s2 = sigma / (4.0 * kf**2 * rho**2)
    gradient_exchange = exchange * (kappa - kappa / (1.0 + mu * s2 / kappa))

    rs = (3.0 / (4.0 * np.pi * rho)) ** (1.0 / 3.0)
    a = 0.0310907
    denom = 2.0 * a * (7.5957 * np.sqrt(rs) + 3.5876 * rs + 1.6382 * rs**1.5 + 0.49294 * rs**2)
    pw92 = -2.0 * a * (1.0 + 0.21370 * rs) * np.log1p(1.0 / denom)
    t2 = sigma * np.pi / (16.0 * kf * rho**2)
    at2 = (beta / gamma) * t2 / np.expm1(-pw92 / gamma)
    h = gamma * np.log1p((beta / gamma) * t2 * (1.0 + at2) / (1.0 + at2 + at2**2))
    return np.array(
        [exchange.mean(), gradient_exchange.mean(), (rho * pw92).mean(), (rho * h).mean()]
    )


def _fourier_series(
    density: np.ndarray, cell: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...], float]:
    """Build normalized coefficients and Cartesian wave vectors for a row-vector cell."""

    if density.ndim != 3 or min(density.shape) < 2 or density.dtype.kind != "f":
        raise ValueError("expected a real floating-point 3D density")
    if not np.isfinite(density).all() or density.min() <= 0.0:
        raise ValueError("density must be finite and positive")
    coefficients = np.fft.fftn(density.astype(np.float64), norm="forward")
    axes = [np.rint(np.fft.fftfreq(n) * n).astype(int) for n in density.shape]
    indices = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    # The sign of an even grid's Nyquist mode cannot be inferred from its samples.
    # Drop roundoff there, and refuse a density with significant ambiguous weight.
    nyquist = np.any(2 * indices == -np.array(density.shape), axis=-1)
    relative_norm = float(np.linalg.norm(coefficients[nyquist]) / np.linalg.norm(coefficients))
    if relative_norm > 1e-6:
        raise ValueError("density has unresolved Nyquist modes")
    coefficients[nyquist] = 0.0
    vectors = indices @ (2.0 * np.pi * np.linalg.inv(cell).T)
    return coefficients, vectors, np.ix_(*axes), relative_norm


def diagnose(
    density: np.ndarray,
    cell: np.ndarray,
    grids: list[int],
    shifts_bohr: list[float],
    step_bohr: float = 1e-5,
) -> dict:
    """Evaluate the native grid and selected cubic refinements at fixed density."""

    cell = np.asarray(cell, dtype=np.float64)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("expected a finite 3 by 3 cell in bohr")
    volume = float(np.linalg.det(cell))
    if not np.isfinite(volume) or volume <= 0.0:
        raise ValueError("expected a right-handed cell with finite positive volume")
    if not np.isfinite(step_bohr) or step_bohr <= 0:
        raise ValueError("finite-difference step must be finite and positive")
    shifts = sorted({0.0, *shifts_bohr})
    if len(shifts) < 2 or not np.isfinite(shifts).all():
        raise ValueError("include at least one finite nonzero translation")
    coeff, vectors, indices, nyquist_norm = _fourier_series(density, cell)
    if any(n < max(density.shape) for n in grids):
        raise ValueError("refinement cannot shrink a density axis")
    shapes = sorted({density.shape} | {(n, n, n) for n in grids})
    count = volume * float(density.mean(dtype=np.float64))

    def evaluate(shape: tuple[int, ...], shift: float) -> tuple[np.ndarray, float]:
        translated = coeff * np.exp(-1j * vectors[..., 0] * shift)
        padded = np.zeros(shape, dtype=np.complex128)

        def sample(values: np.ndarray) -> np.ndarray:
            # Negative FFT indices wrap to the high end of the refined grid.
            padded[indices] = values
            return np.fft.ifftn(padded, norm="forward").real

        rho = sample(translated)
        if rho.min() <= 0:
            raise ValueError("interpolated density is nonpositive")
        sigma = sum(sample(1j * translated * vectors[..., j]) ** 2 for j in range(3))
        return volume * _pbe_means(rho, sigma), abs(volume * rho.mean() - count)

    rows = []
    for shape in shapes:
        samples = []
        max_error = 0.0
        for shift in shifts:
            minus, err_minus = evaluate(shape, shift - step_bohr)
            plus, err_plus = evaluate(shape, shift + step_bohr)
            max_error = max(max_error, err_minus, err_plus)
            force = (minus - plus) / (2.0 * step_bohr)
            samples.append(
                {
                    "shift_x_bohr": shift,
                    "force_x_hartree_per_bohr": float(force.sum()),
                    "force_by_term_hartree_per_bohr": dict(
                        zip(_TERMS, force.tolist(), strict=True)
                    ),
                }
            )
        rows.append(
            {
                "fft_shape": list(shape),
                "max_electron_count_error": float(max_error),
                "max_abs_force_x_hartree_per_bohr": max(
                    abs(s["force_x_hartree_per_bohr"]) for s in samples
                ),
                "samples": samples,
            }
        )
    return {
        "evidence": "project-derived",
        "scope": "PBE-PW92 rigid translation of a fixed unpolarized density",
        "cell_bohr": cell.tolist(),
        "source_fft_shape": list(density.shape),
        "electron_count": count,
        "removed_nyquist_relative_l2": nyquist_norm,
        "central_difference_step_bohr": step_bohr,
        "grids": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--density", type=Path, required=True, help="Converged density.npy in bohr⁻³"
    )
    parser.add_argument("--cell-bohr", type=float, nargs=9, required=True, help="Three cell rows")
    parser.add_argument("--grids", type=int, nargs="+", required=True, help="Cubic FFT edge sizes")
    parser.add_argument(
        "--shifts-bohr",
        type=float,
        nargs="+",
        required=True,
        help="Additional rigid shifts along Cartesian x, always including zero",
    )
    parser.add_argument(
        "--step-bohr", type=float, default=1e-5, help="Central difference half-step"
    )
    args = parser.parse_args()
    raw = args.density.read_bytes()
    report = diagnose(
        np.load(io.BytesIO(raw), allow_pickle=False),
        np.array(args.cell_bohr).reshape(3, 3),
        args.grids,
        args.shifts_bohr,
        args.step_bohr,
    )
    report["density_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
