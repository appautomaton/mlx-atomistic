"""Immutable FP32 orbital panels for the molecular grid contractions."""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from mlx_atomistic.qc._backend import bounded_qc_cache

_GRID_METAL_CACHE_LIMIT_BYTES = 64 << 20


class _MetalAOPanel(NamedTuple):
    values: mx.array
    gradients: mx.array | None


def _upload_ao_panel(ao: np.ndarray, *, is_gga: bool) -> _MetalAOPanel:
    """Use the same casts for retained and transient panels on the active Metal stream."""

    chi = mx.array(np.ascontiguousarray(ao[0] if is_gga else ao, dtype=np.float32))
    gradients = mx.array(np.ascontiguousarray(ao[1:4], dtype=np.float32)) if is_gga else None
    return _MetalAOPanel(chi, gradients)


def _retain_ao_panels(
    batches: Iterator[tuple[np.ndarray, np.ndarray]], *, is_gga: bool,
) -> tuple[tuple[np.ndarray, _MetalAOPanel], ...]:
    """Stage exactly one admitted prefix, releasing each FP64 batch before the next."""

    panels = []
    with bounded_qc_cache(_GRID_METAL_CACHE_LIMIT_BYTES), mx.stream(mx.gpu):
        for weights, ao in batches:
            panel = _upload_ao_panel(ao, is_gga=is_gga)
            del ao
            panels.append((weights, panel))
    return tuple(panels)
