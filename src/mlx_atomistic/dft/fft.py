"""Small FFT wrapper for the DFT prototype."""

from __future__ import annotations

from typing import Literal

import mlx.core as mx

FFTBackend = Literal["mlx"]


def fft_backend() -> FFTBackend:
    """Return the active MLX FFT backend."""

    if not hasattr(mx, "fft") or not hasattr(mx.fft, "fftn"):
        msg = "mlx.core.fft.fftn is required for DFT FFT operations"
        raise RuntimeError(msg)
    return "mlx"


def fft3(field: mx.array) -> mx.array:
    """Return the 3D FFT of a real or complex field on the active MLX device."""

    field_mx = field if isinstance(field, mx.array) else mx.array(field)
    return mx.fft.fftn(field_mx, axes=(-3, -2, -1))


def ifft3(field_g: mx.array) -> mx.array:
    """Return the inverse 3D FFT of a reciprocal-space field on the active MLX device."""

    field_mx = field_g if isinstance(field_g, mx.array) else mx.array(field_g)
    return mx.fft.ifftn(field_mx, axes=(-3, -2, -1))


def real_to_reciprocal(field: mx.array) -> mx.array:
    """Alias for `fft3` used by notebooks and docs."""

    return fft3(field)


def reciprocal_to_real(field_g: mx.array) -> mx.array:
    """Return the real component of an inverse 3D FFT."""

    return mx.real(ifft3(field_g))
