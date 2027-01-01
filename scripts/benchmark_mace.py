"""Time MACE energies and forces on Metal, with the kernels and with plain MLX operations.

The structure is a disordered crystal with about 50 neighbors within 5 Angstrom. Each case runs
several times after a warm-up. The results are ``dev-qualitative`` and must not calibrate a
threshold. Run one benchmark at a time:

    uv run --no-project scripts/worktree.py run python scripts/benchmark_mace.py
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from collections.abc import Callable

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._sparse_contraction import contraction_route
from mlx_atomistic.core import _stricter_limit
from mlx_atomistic.mace import MACEConfig, MACEForceTerm, MACEModel

# Atoms per cubic Angstrom that give 50 neighbors within 5 Angstrom.
DENSITY = 50 / (4 / 3 * np.pi * 5.0**3)
CACHE_BYTES = 8_000_000_000


def structure(atoms: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return positions on a disturbed simple cubic lattice, and the cell."""

    length = (atoms / DENSITY) ** (1 / 3)
    side = round(atoms ** (1 / 3))
    if side**3 != atoms:
        raise SystemExit("the number of atoms must be a cube, for example 64 or 1000")
    sites = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)
    noise = np.random.default_rng(seed).normal(0, 0.15, (atoms, 3))
    return (sites + 0.5) * length / side + noise, length * np.eye(3)


def summarize(times: list[float], peak: int) -> dict[str, float]:
    """Return the median and spread of the times after the first one, in milliseconds."""

    later = np.array(times[4:]) * 1e3
    return {
        "first_ms": round(times[0] * 1e3, 1),
        "median_ms": round(float(np.median(later)), 2),
        "low_ms": round(float(np.percentile(later, 10)), 2),
        "high_ms": round(float(np.percentile(later, 90)), 2),
        "peak_mb": round(peak / 1e6),
    }


def measure_inference(model: MACEModel, atoms: int, repeats: int) -> dict[str, float]:
    """Time energy and forces along small random moves, with the reused neighbor list."""

    positions, cell = structure(atoms, 0)
    term = MACEForceTerm(model, np.full(atoms, 14))
    rng, times = np.random.default_rng(1), []
    for step in range(repeats + 4):
        moved = mx.array(positions + rng.normal(0, 0.01, positions.shape), dtype=mx.float32)
        mx.eval(moved)
        start = time.perf_counter()
        mx.eval(term.energy_forces(moved, cell))
        times.append(time.perf_counter() - start)
        if step == 3:
            mx.reset_peak_memory()
    return summarize(times, mx.get_peak_memory())


def run(task: str, measure: Callable[[MACEModel, int, int], dict[str, float]]) -> None:
    """Read the options and print one JSON record for each size and route."""

    parser = argparse.ArgumentParser(description=task)
    parser.add_argument("--atoms", type=int, nargs="+", default=[64, 1000])
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--message-degree", type=int, default=0)
    parser.add_argument("--nonlinear", action="store_true")
    parser.add_argument("--edge-channels", type=int, help="the same number in both layers")
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--cold", action="store_true", help="defeat the kernel cache of macOS")
    arguments = parser.parse_args()
    if mx.default_device() != mx.gpu:
        raise SystemExit("this benchmark needs the Metal device")
    if arguments.cold:
        build = mx.fast.metal_kernel
        mark = f"\n// {uuid.uuid4()}"
        mx.fast.metal_kernel = lambda *, source, **options: build(source=source + mark, **options)
    config = MACEConfig(
        (14,),
        5.0,
        channels=arguments.channels,
        mean_neighbors=50.0,
        message_degree=arguments.message_degree,
        nonlinear=arguments.nonlinear,
        edge_channels=(arguments.edge_channels,) * 2 if arguments.edge_channels else (),
    )
    label = {"evidence": "dev-qualitative", "calibration_eligible": False}
    print(json.dumps({**label, "device": mx.device_info()["device_name"], **config.to_dict()}))
    with _stricter_limit(mx.set_cache_limit, CACHE_BYTES), _admission.workspace_scope():
        for atoms in arguments.atoms:
            for route in ("kernel", "plain"):
                mx.clear_cache()
                with contraction_route(route):
                    result = measure(MACEModel(config), atoms, arguments.repeats)
                record = {"atoms": atoms, "task": task, "route": route, **result}
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    run("energy and forces", measure_inference)
