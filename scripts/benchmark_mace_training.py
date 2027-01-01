"""Time complete MACE training steps on Metal, with the kernels and with plain MLX operations.

The structures, the options, and the limits of the results are those of ``benchmark_mace.py``:

    uv run --no-project scripts/worktree.py run python scripts/benchmark_mace_training.py
"""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np
from benchmark_mace import run, structure, summarize

from mlx_atomistic.mace import MACEModel
from mlx_atomistic.mlip_frames import LabeledFrame
from mlx_atomistic.mlip_graph_train import PotentialTrainingConfig, train_potential


def measure_training(model: MACEModel, atoms: int, repeats: int) -> dict[str, float]:
    """Time complete training steps with one frame in each batch."""

    rng, frames = np.random.default_rng(2), []
    for index in range(4):
        positions, cell = structure(atoms, index)
        forces = rng.normal(size=positions.shape)
        frames.append(LabeledFrame(np.full(atoms, 14), positions, 0.0, forces, "a", cell))
    times, last = [], [0.0]

    def record(progress):
        now = time.perf_counter()
        times.append(now - last[0])
        if progress.step == 4:
            mx.reset_peak_memory()
        last[0] = time.perf_counter()

    config = PotentialTrainingConfig(epochs=repeats // 4 + 1, batch_size=1)
    last[0] = time.perf_counter()
    train_potential(model, frames, config=config, on_step=record)
    return summarize(times, mx.get_peak_memory())


if __name__ == "__main__":
    run("training step", measure_training)
