"""Exercise the installed core wheel on CPU without optional dependency groups."""

from __future__ import annotations

from importlib.metadata import distribution
from pathlib import Path

import mlx.core as mx
import numpy as np

import mlx_atomistic as ma


def main() -> None:
    package = distribution("mlx-atomistic")
    installed = package.locate_file("mlx_atomistic/__init__.py")
    if not Path(ma.__file__).samefile(installed) or ma.__version__ != package.version:
        raise RuntimeError("Expected the installed mlx-atomistic wheel and matching metadata")

    with mx.stream(mx.cpu):
        md = ma.simulate_nve(
            [[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]],
            np.zeros((2, 3), dtype=np.float32),
            force_terms=ma.HarmonicBondPotential([(0, 1)], k=4.0, length=1.0),
            config=ma.SimulationConfig(dt=0.001, steps=2),
        )
        np.testing.assert_equal(md.final_state.step, 2)
        np.testing.assert_allclose(np.asarray(md.total_energy), 0.125, atol=1e-6)

        system = ma.DFTSystem.one_center(grid_shape=(4, 4, 4))
        stress = ma.finite_difference_stress(
            system, config=ma.SCFConfig(max_iterations=1, solver="dense", seed=13)
        )
        np.testing.assert_equal(np.isfinite(stress.pressure), True)
        np.testing.assert_allclose(stress.pressure, np.asarray(stress.stress).mean(), atol=1e-8)

    print(f"mlx-atomistic {package.version} passed installed-wheel MD and DFT checks")


if __name__ == "__main__":
    main()
