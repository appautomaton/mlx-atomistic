"""Solve-boundary MLX allocator policy for periodic DFT."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import mlx.core as mx

from mlx_atomistic.core import _bounded_metal_limit_bytes, _metal_working_set_bytes

_DFT_MEMORY_LIMIT_BYTES = 40_000_000_000
_DFT_MIN_MEMORY_LIMIT_BYTES = 2_000_000_000
_DFT_MEMORY_WORKING_SET_FRACTION = 0.80
_DFT_CACHE_LIMIT_BYTES = 4_000_000_000
_DFT_MIN_CACHE_LIMIT_BYTES = 256_000_000
_DFT_CACHE_WORKING_SET_FRACTION = 0.125


def _effective_dft_allocator_limits() -> tuple[int, int]:
    """Compute physical-RAM-aware Metal memory and cache limits for DFT."""

    working_set = _metal_working_set_bytes()
    memory_limit = _bounded_metal_limit_bytes(
        cap_bytes=_DFT_MEMORY_LIMIT_BYTES,
        fraction=_DFT_MEMORY_WORKING_SET_FRACTION,
        floor_bytes=_DFT_MIN_MEMORY_LIMIT_BYTES,
        working_set_bytes=working_set,
    )
    cache_limit = _bounded_metal_limit_bytes(
        cap_bytes=_DFT_CACHE_LIMIT_BYTES,
        fraction=_DFT_CACHE_WORKING_SET_FRACTION,
        floor_bytes=_DFT_MIN_CACHE_LIMIT_BYTES,
        working_set_bytes=working_set,
    )
    return memory_limit, cache_limit


@contextmanager
def _bounded_dft_allocator() -> Iterator[None]:
    """Bound Metal allocations for one periodic DFT operation and restore caller policy."""

    if "gpu" not in str(mx.default_device()).lower():
        yield
        return
    try:
        mx.get_active_memory()
    except RuntimeError:
        yield
        return
    memory_limit, cache_limit = _effective_dft_allocator_limits()
    previous_memory = mx.set_memory_limit(memory_limit)
    try:
        if previous_memory < memory_limit:
            mx.set_memory_limit(previous_memory)
        previous_cache = mx.set_cache_limit(cache_limit)
        try:
            if previous_cache < cache_limit:
                mx.set_cache_limit(previous_cache)
            yield
        finally:
            mx.set_cache_limit(previous_cache)
    finally:
        mx.set_memory_limit(previous_memory)
