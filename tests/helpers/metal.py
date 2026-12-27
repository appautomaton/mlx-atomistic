"""Run part of a test on Metal and restore the CPU default afterwards."""

import os
from contextlib import contextmanager

import mlx.core as mx
import pytest


def require_strict_fp32() -> None:
    """Skip a test unless MLX was started without the faster TF32 matrix products."""

    if os.environ.get("MLX_ENABLE_TF32") != "0":
        pytest.skip("start pytest with MLX_ENABLE_TF32=0 to run this Metal gate")


@contextmanager
def metal_device(monkeypatch):
    """Make Metal the default device, or skip the test when it is unavailable.

    The CPU pin that ``conftest.py`` sets makes several constructors select the CPU again,
    so a bare ``mx.set_default_device(mx.gpu)`` can end up testing the CPU twice. This helper
    lifts the pin and fails the test when Metal is no longer the default at the end.
    """

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    previous = mx.default_device()
    with monkeypatch.context() as patch:
        patch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
        gpu = mx.Device(mx.gpu, 0)
        mx.set_default_device(gpu)
        mx.set_default_stream(mx.new_stream(gpu))
        try:
            yield
            assert mx.default_device() == gpu, "the tested code left the Metal device"
        finally:
            mx.set_default_device(previous)
            mx.set_default_stream(mx.new_stream(previous))
