import os

os.environ["MLX_ATOMISTIC_DEVICE"] = "cpu"
os.environ.setdefault("MLX_ATOMISTIC_SKIP_FSYNC", "1")

import mlx.core as mx
import pytest

from mlx_atomistic import _admission

_CPU_DEVICE = mx.Device(mx.cpu, 0)
mx.set_default_device(_CPU_DEVICE)
mx.set_default_stream(mx.new_stream(_CPU_DEVICE))


def pytest_configure(config):
    if not config.option.collectonly:
        # Each xdist worker has its own physical allocations, including on CPU.
        try:
            _admission.admit()
        except (MemoryError, RuntimeError, OSError) as exc:
            raise pytest.UsageError(f"Cannot admit test process: {exc}") from exc
    mx.set_default_device(_CPU_DEVICE)
    mx.set_default_stream(mx.new_stream(_CPU_DEVICE))


def pytest_addoption(parser):
    parser.addoption(
        "--run-data",
        action="store_true",
        default=False,
        help="run tests that require gitignored or externally mounted data",
    )
    parser.addoption(
        "--run-reference",
        action="store_true",
        default=False,
        help="run tests that require optional reference engines",
    )
    parser.addoption(
        "--run-gpu",
        action="store_true",
        default=False,
        help="run tests that require a Metal GPU",
    )
    parser.addoption(
        "--run-perf",
        action="store_true",
        default=False,
        help="run DFT performance and formal-evidence governance tests",
    )


def pytest_collection_modifyitems(config, items):
    skip_data = pytest.mark.skip(reason="requires --run-data")
    skip_reference = pytest.mark.skip(reason="requires --run-reference")
    skip_gpu = pytest.mark.skip(reason="requires --run-gpu")
    skip_perf = pytest.mark.skip(reason="requires --run-perf")
    run_data = config.getoption("--run-data")
    run_reference = config.getoption("--run-reference")
    run_gpu = config.getoption("--run-gpu")
    run_perf = config.getoption("--run-perf")
    for item in items:
        if not run_data and item.get_closest_marker("data"):
            item.add_marker(skip_data)
        if not run_reference and item.get_closest_marker("reference"):
            item.add_marker(skip_reference)
        if not run_gpu and item.get_closest_marker("gpu"):
            item.add_marker(skip_gpu)
        if not run_perf and item.get_closest_marker("perf"):
            item.add_marker(skip_perf)


@pytest.fixture
def ozaki_gpu():
    """Run explicit Ozaki tests only on a recognized Apple10 Metal 4 device."""
    from mlx_atomistic._ozaki import metal
    from mlx_atomistic._ozaki.policy import MAX_WORKSPACE
    from mlx_atomistic._ozaki.tiles import Geometry

    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    with mx.stream(mx.gpu):
        host = metal.hardware()
        if host.apple_family != 10 or host.macos_major < 26:
            pytest.skip("Ozaki requires a recognized Apple10 Metal 4 device")
        Geometry(1, 1, 1, 16).admit(host, MAX_WORKSPACE)
        yield mx
