"""PET gates that need the pinned checkpoint. Run them with ``--run-data``.

The limits are in ``tests/helpers/pet_gate_limits.py`` and were frozen before the first run.
"""

from __future__ import annotations

import hashlib
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.pet_weights import (
    PET_CHECKPOINTS,
    export_pet_package,
    load_pet_checkpoint,
    load_pet_package,
)
from tests.helpers import pet_gate_limits as limits
from tests.helpers.pet_numpy_oracle import PETOracle, read_structures

ROOT = Path(__file__).resolve().parents[1]
XS = "pet-mad-xs-v1.6.0"
XS_FILE = ROOT / "results/models/pet_mad_xs_v1_6_0/original/pet-mad-xs-v1.6.0.ckpt"

FIXTURE = ROOT / "tests/fixtures/pet_jax"

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def checkpoint():
    if not XS_FILE.is_file():
        pytest.skip("pet-mad-xs-v1.6.0.ckpt is not installed")
    return XS_FILE


def test_gate_p0_checkpoint(checkpoint, tmp_path):
    start = time.perf_counter()
    assert dict(PET_CHECKPOINTS[XS].groups) == limits.P0_XS_GROUPS
    # Loading compares size, digest, versions, settings, names, shapes, types, and totals.
    weights = load_pet_checkpoint(checkpoint, XS)
    assert len(weights.arrays) == limits.P0_XS_GROUPS["energy"][0] - 1
    assert sum(array.size for array in weights.arrays.values()) == limits.P0_XS_FP32_VALUES

    # Every parameter must equal one stored buffer of the file, byte for byte.
    with zipfile.ZipFile(checkpoint) as archive:
        buffers = [name for name in archive.namelist() if "/data/" in name]
        stored = {hashlib.sha256(archive.read(name)).hexdigest() for name in buffers}
    digests = {hashlib.sha256(array.tobytes()).hexdigest() for array in weights.arrays.values()}
    assert len(digests) == len(weights.arrays)
    assert digests <= stored

    export_pet_package(checkpoint, tmp_path / "first", XS)
    export_pet_package(checkpoint, tmp_path / "second", XS)
    for name in ("artifact-manifest.json", "config.json", "model.safetensors"):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()
    package = load_pet_package(tmp_path / "first")
    assert package.config == weights.config
    assert package.energy_scale == weights.energy_scale
    np.testing.assert_array_equal(package.composition_energies, weights.composition_energies)
    for name, array in weights.arrays.items():
        np.testing.assert_array_equal(package.arrays[name], array, err_msg=name)
    assert time.perf_counter() - start < limits.GATE_SECONDS


def test_gate_p2_oracle(checkpoint):
    """Compare the NumPy oracle in upstream mode with the upstream FP64 values."""
    start = time.perf_counter()

    def check_time():
        if time.perf_counter() - start > limits.GATE_SECONDS:
            pytest.fail("no verdict: the gate reached its time limit")

    oracle = PETOracle(load_pet_checkpoint(checkpoint, XS), "upstream")
    structures = read_structures(FIXTURE / "test_mini.xyz")
    with np.load(FIXTURE / "test_mini_pet-mad-xs-v1.6.npz", allow_pickle=False) as file:
        reference = {name: file[name] for name in ("energy", "forces", "stress")}
    first = 0
    errors = {"energy": [], "force": [], "stress": []}
    print("\natoms  energy eV/atom   force eV/A  stress eV/A^3  seconds")
    for index, item in enumerate(structures):
        begin = time.perf_counter()
        count = len(item.numbers)
        edges = oracle.edges(item.positions, item.cell, item.pbc)
        energy = oracle.atom_energies(item.numbers, edges, edges.vector).real.sum()
        errors["energy"].append(abs(energy - reference["energy"][index]) / count)
        forces = oracle.forces(item.numbers, edges, check_time)
        expected = reference["forces"][first : first + count]
        errors["force"].append(np.abs(forces - expected).max())
        first += count
        stress_text = "not periodic"
        if all(item.pbc):
            strain = oracle.strain_derivative(item.numbers, edges, check_time)
            stress = 0.5 * (strain + strain.T) / abs(np.linalg.det(item.cell))
            errors["stress"].append(np.abs(stress - reference["stress"][index]).max())
            stress_text = f"{errors['stress'][-1]:.1e}"
        print(
            f"{count:5d}  {errors['energy'][-1]:14.1e}  {errors['force'][-1]:11.1e}  "
            f"{stress_text:>13s}  {time.perf_counter() - begin:7.1f}"
        )
    assert first == limits.P2_FORCE_VECTORS
    assert len(errors["energy"]) == limits.P2_STRUCTURES
    assert len(errors["stress"]) == limits.P2_STRESS_TENSORS
    worst = {name: float(max(values)) for name, values in errors.items()}
    print(f"largest errors {worst}, {time.perf_counter() - start:.0f} s")
    assert worst["energy"] <= limits.P2_ENERGY_PER_ATOM
    assert worst["force"] <= limits.P2_FORCE
    assert worst["stress"] <= limits.P2_STRESS
