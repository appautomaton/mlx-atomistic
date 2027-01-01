"""Checks of DPA-4.5-Plus with the real weights, and of the network on Metal.

Tests with the real weights need ``--run-data`` and the pinned checkpoint file. Set
``MLX_ATOMISTIC_DPA45_CHECKPOINT`` when the file is not at its default place. Metal tests need
``--run-gpu``. The limits were frozen before the first MLX evaluation. Run with ``-s`` to print
the measured values and with ``-rs`` to list skipped tests, because a skipped test is not a pass.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._metal_precision import _uses_block_matmul
from mlx_atomistic.dpa4 import DPA4ForceTerm, _balance_weights, _order_rescale
from mlx_atomistic.dpa4_weights import (
    DPA4_CHECKPOINTS,
    export_dpa4_package,
    load_dpa4_checkpoint,
    load_dpa4_package,
)
from mlx_atomistic.mlip_weights import _open_torch_archive
from tests.helpers.dpa4_reference import (
    FINITE_DIFFERENCE_FORCE_LIMIT,
    FINITE_DIFFERENCE_STEP,
    LIMITS,
    ROTATION_LIMITS,
    check_limits,
    differences,
    random_rotation,
    read_reference,
    results,
)
from tests.helpers.dpa4_synthetic import harmonics, synthetic_weights
from tests.helpers.metal import metal_device

ROOT = Path(__file__).resolve().parents[1]
NAME = "dpa-4.5-plus"
FILE = Path(
    os.environ.get("MLX_ATOMISTIC_DPA45_CHECKPOINT")
    or ROOT / "results/models/dpa_4_5_plus/original/DPA-4.5-Plus.pt"
)
PLUS, SYNTHETIC = read_reference("plus"), read_reference("synthetic")
CASES = sorted(PLUS["cases"])
CACHE_BYTES = 2_000_000_000


@pytest.fixture(scope="module")
def weights():
    if not FILE.is_file():
        pytest.skip(f"{FILE} is not installed")
    return load_dpa4_checkpoint(FILE, NAME)


@pytest.fixture
def metal(monkeypatch):
    with metal_device(monkeypatch):
        print(f"\nMLX rounds plain matrix products to TF32: {_uses_block_matmul()}")
        # MLX keeps the buffers of every array shape. Without a cap this can fill the memory.
        previous = mx.set_cache_limit(CACHE_BYTES)
        try:
            yield
        finally:
            mx.set_cache_limit(previous)
            mx.clear_cache()


def check_cases(weights, reference, dtype, *, scaled=False):
    """Compare all cases and print the largest differences."""
    worst = dict.fromkeys(("energy", "atom", "force", "virial"), 0.0)
    for name, case in reference["cases"].items():
        found = differences(weights, case, dtype)
        print(f"{name:15s}", "  ".join(f"{key} {value:.2e}" for key, value in found.items()))
        if scaled:
            # Random weights give large values, so compare with the size of each tensor.
            assert found["atom"] <= 3e-5 * np.abs(case["atom_energies"]).max()
            assert found["force"] <= 3e-5 * np.abs(case["forces"]).max()
            assert found["virial"] <= 3e-5 * np.abs(case["virial"]).max()
        else:
            check_limits(found, dtype)
        worst = {key: max(value, found[key]) for key, value in worst.items()}
    print("largest        ", "  ".join(f"{key} {value:.2e}" for key, value in worst.items()))


def check_rotation(weights, dtype):
    rng = np.random.default_rng(7)
    for name in ("acetamide", "mgo"):
        case = PLUS["cases"][name]
        positions = np.array(case["positions"])
        cell = None if case["cell"] is None else np.array(case["cell"])
        largest = 0.0
        base = None
        for sign in (0, 1, -1, 1, -1):
            matrix = sign * random_rotation(rng) if sign else np.eye(3)
            term = DPA4ForceTerm(weights, case["numbers"], task=case["task"], dtype=dtype)
            box = None if cell is None else cell @ matrix.T
            energy = results(term, positions @ matrix.T, box)["atoms"].sum()
            base = energy if base is None else base
            largest = max(largest, abs(energy - base) / len(positions))
        print(f"{name} rotation and inversion: {largest:.2e} eV/atom")
        assert largest <= ROTATION_LIMITS[dtype]


# --- Real weights on the CPU ----------------------------------------------------------------


@pytest.mark.data
def test_reference_belongs_to_the_pinned_checkpoint():
    assert PLUS["checkpoint_sha256"] == DPA4_CHECKPOINTS[NAME].sha256
    assert PLUS["deepmd_revision"] == DPA4_CHECKPOINTS[NAME].reference_revision


@pytest.mark.data
def test_package_keeps_the_checkpoint(weights, tmp_path):
    export_dpa4_package(FILE, tmp_path / "package", NAME)
    package = load_dpa4_package(tmp_path / "package")
    np.testing.assert_array_equal(package.element_energies, weights.element_energies)
    for name, value in weights.arrays.items():
        np.testing.assert_array_equal(package.arrays[name], value)


@pytest.mark.data
def test_dropped_tables_follow_from_the_sizes(weights):
    """The loader drops these tables by name, so compare the file with the formulas."""
    config, pinned = weights.config, DPA4_CHECKPOINTS[NAME]
    root = f"model.{config.tasks[0]}.atomic_model.descriptor"
    with _open_torch_archive(
        FILE, expected_sha256=pinned.sha256, expected_byte_size=pinned.byte_size
    ) as archive:
        state = archive.root["model"]

        def read(name):
            return archive.read_tensor(state[f"{root}.{name}"])[0]

        for block, degree in enumerate(config.degrees):
            balance = _balance_weights(degree, config.channels)
            for norm in ("pre_so2_norm", "pre_ffn_norms.0"):
                np.testing.assert_allclose(
                    read(f"blocks.{block}.{norm}.balance_weight"), balance, rtol=1e-7
                )
            np.testing.assert_allclose(
                read(f"blocks.{block}.so2_conv.rotate_inv_rescale_full"),
                _order_rescale(degree),
                rtol=1e-7,
            )
        np.testing.assert_allclose(
            read("readout_norm.balance_weight"),
            _balance_weights(config.max_degree, config.channels),
            rtol=1e-7,
        )


@pytest.mark.data
def test_grid_tables_are_the_harmonics_of_this_module(weights):
    for block, degree in enumerate(weights.config.degrees):
        name = f"descriptor.blocks.{block}.ffns.0.act.projector"
        to_grid = weights.arrays[f"{name}.to_grid_mat"].astype(np.float64)
        from_grid = weights.arrays[f"{name}.from_grid_mat"].astype(np.float64)
        # Degree 1 is (y, z, -x), so the table holds the position of each point.
        table = harmonics(to_grid[:, [3, 1, 2]] * [-1, 1, 1], degree)
        width = 2 * np.repeat(np.arange(degree + 1), 2 * np.arange(degree + 1) + 1) + 1
        np.testing.assert_allclose(to_grid, table, atol=3e-7)
        np.testing.assert_allclose(from_grid, width[:, None] * table.T * from_grid[0], atol=3e-7)
        np.testing.assert_allclose(from_grid @ to_grid, np.eye(len(width)), atol=1e-6)


@pytest.mark.data
@pytest.mark.parametrize("dtype", [mx.float64, mx.float32], ids=["fp64", "fp32"])
def test_plus_matches_the_official_implementation(weights, dtype):
    print(f"\nlimits {LIMITS[dtype]}")
    check_cases(weights, PLUS, dtype)
    check_rotation(weights, dtype)


@pytest.mark.data
@pytest.mark.parametrize("name", ["acetamide", "mgo"])
def test_plus_force_is_the_derivative_of_the_energy(weights, name):
    case = PLUS["cases"][name]
    positions = np.array(case["positions"])
    cell = None if case["cell"] is None else np.array(case["cell"])
    term = DPA4ForceTerm(weights, case["numbers"], task=case["task"], dtype=mx.float64)
    force = results(term, positions, cell)["force"]
    for atom, axis in ((0, 0), (1, 2), (len(positions) - 1, 1)):
        step = np.zeros_like(positions)
        step[atom, axis] = FINITE_DIFFERENCE_STEP
        change = results(term, positions + step, cell)["atoms"].sum()
        change -= results(term, positions - step, cell)["atoms"].sum()
        numeric = -change / (2 * FINITE_DIFFERENCE_STEP)
        assert force[atom, axis] == pytest.approx(numeric, abs=FINITE_DIFFERENCE_FORCE_LIMIT)


@pytest.mark.data
def test_plus_gives_known_chemistry(weights):
    """Agreement with upstream cannot show an error that upstream shares, so use known values.

    The free atoms need their ground-state multiplicity. The official code refers every atom to
    its singlet state, and the energies of the element table then give 395 kcal/mol for water.
    """

    def total(numbers, positions, multiplicity=1):
        term = DPA4ForceTerm(
            weights, numbers, task="OMol25", spin_multiplicity=multiplicity, dtype=mx.float64
        )
        return results(term, positions)["atoms"].sum()

    lengths = np.linspace(0.70, 0.78, 9)
    curve = np.polyfit(lengths, [total([1, 1], [[0, 0, 0], [x, 0, 0]]) for x in lengths], 3)
    minimum = [root for root in np.roots(np.polyder(curve)) if 0.7 < root < 0.78]
    assert minimum == pytest.approx([0.743], abs=0.005)

    atoms = {z: total([z], [[0, 0, 0]], m) for z, m in ((1, 2), (6, 3), (7, 4), (8, 3))}
    water = [[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]]
    methane = 0.6276 * np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    # Nonrelativistic electronic atomization energies in kcal/mol, rounded.
    for numbers, positions, expected in (
        ([8, 1, 1], water, 233),
        ([6, 1, 1, 1, 1], methane, 420),
        ([7, 7], [[0, 0, 0], [1.098, 0, 0]], 228),
    ):
        energy = sum(atoms[z] for z in numbers) - total(numbers, positions)
        print(f"{numbers} atomization {energy * 23.0605:.1f} kcal/mol, expected {expected}")
        assert energy * 23.0605 == pytest.approx(expected, abs=5)


# --- Metal ----------------------------------------------------------------------------------


@pytest.mark.gpu
def test_synthetic_network_on_metal(metal):
    mx.reset_peak_memory()
    check_cases(synthetic_weights(), SYNTHETIC, mx.float32, scaled=True)
    assert mx.get_peak_memory() > 0


@pytest.mark.gpu
@pytest.mark.data
def test_plus_on_metal(weights, metal):
    print(f"limits {LIMITS[mx.float32]}")
    mx.reset_peak_memory()
    check_cases(weights, PLUS, mx.float32)
    check_rotation(weights, mx.float32)
    # Parameters and activations must have been on the device.
    assert mx.get_peak_memory() > 4 * sum(value.size for value in weights.arrays.values())


@pytest.mark.gpu
@pytest.mark.data
def test_plus_on_metal_in_the_other_product_mode(weights):
    """MLX reads its TF32 switch once, so the other mode needs a new process."""
    environment = dict(os.environ)
    if environment.pop("MLX_ENABLE_TF32", None) != "0":
        environment["MLX_ENABLE_TF32"] = "0"
    command = [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "-s"]
    command += ["--run-gpu", "--run-data", f"{__file__}::test_plus_on_metal"]
    run = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
    print(run.stdout)
    # A skipped test would also return zero, but it would not print the differences.
    assert run.returncode == 0 and "largest" in run.stdout, run.stdout + run.stderr
