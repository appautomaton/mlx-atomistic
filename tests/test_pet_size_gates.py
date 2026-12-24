"""Gates P0 and P3 to P9 for PET-MAD S and M v1.6.0.

Run one size with ``--run-data -k size_s`` or ``-k size_m``, and add ``--run-gpu`` for P7 to P9. The
checks are those of XS, from ``test_pet_gates.py`` and ``test_pet_metal_gates.py``. No upstream
values exist for S and M, so P2 is missing. P3 compares with the NumPy oracle, which P2 confirms
for XS, and P9 compares with DFT. The limits are in ``tests/helpers/pet_gate_limits.py`` and were
frozen before any trained parameter was read.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.pet import PETForceTerm
from mlx_atomistic.pet_weights import load_pet_checkpoint
from tests.helpers import pet_gate_limits as limits
from tests.helpers.pet_numpy_oracle import PETOracle
from tests.test_pet_gates import (
    ROOT,
    check_checkpoint,
    check_derivatives,
    check_symmetry,
    derivative_cases,
    directional_errors,
    evaluate,
    largest,
    read_references,
    report,
    start_clock,
)
from tests.test_pet_metal_gates import (
    capped_metal,
    check_accuracy,
    check_array_widths,
    check_energy_conservation,
)

FILES = {
    limits.S: ROOT / "results/models/pet_mad_s_v1_6_0/original/pet-mad-s-v1.6.0.ckpt",
    limits.M: ROOT / "results/models/pet_mad_m_v1_6_0/original/pet-mad-m-v1.6.0.ckpt",
}
# Arguments of `derivative_cases`. They depend on the cutoff and the neighbor target only.
DISTANCES = {
    limits.S: (7.94606881184, 0.4763052251394808, 7.304),
    limits.M: (8.471432667503848, 0.5140681323160166, 7.856),
}

pytestmark = pytest.mark.data


@pytest.fixture(scope="module", params=[limits.S, limits.M], ids=["size_s", "size_m"])
def model(request):
    if not FILES[request.param].is_file():
        pytest.skip(f"{request.param}.ckpt is not installed")
    return request.param


@pytest.fixture(scope="module")
def weights(model):
    return load_pet_checkpoint(FILES[model], model)


@pytest.fixture(scope="module", params=["upstream", "polished"])
def solver(request):
    return request.param


@pytest.fixture(scope="module")
def reference(weights, solver):
    """Return the pet-jax structures with their FP64 values from MLX on the CPU."""
    assert mx.default_device() == mx.cpu
    results = []
    for item, *_ in read_references():
        term = PETForceTerm(weights, item.numbers, pbc=item.pbc, solver=solver, dtype=mx.float64)
        results.append((item, evaluate(term, item.positions, item.cell)))
    assert len(results) == limits.P2_STRUCTURES
    return results


@pytest.fixture
def clock():
    return start_clock()


@pytest.fixture
def metal(monkeypatch):
    with capped_metal(monkeypatch):
        yield


def test_gate_p0_checkpoint(model, weights, tmp_path):
    groups, values = limits.P0_GROUPS[model], limits.P0_FP32_VALUES[model]
    check_checkpoint(FILES[model], model, groups, values, tmp_path, preloaded_weights=weights)


def test_gate_p3_fp64(weights, solver, reference, clock):
    """Compare the MLX model in FP64 with the oracle."""
    oracle = PETOracle(weights, solver)
    # Each run gets other directions, so an error hidden in one run shows in another.
    run = [weights.checkpoint == limits.M, solver == "polished"]
    rng = np.random.default_rng([limits.DIRECTION_SEED, *map(int, run)])
    rows = []
    for item, found in reference:
        edges = oracle.edges(item.positions, item.cell, item.pbc)
        atoms = oracle.atom_energies(item.numbers, edges, edges.vector).real
        moves, strains = directional_errors(
            oracle, item.numbers, edges, found, limits.DIRECTIONS, rng, clock
        )
        row = {"single atom energy": largest(found[0], atoms), "force along directions": moves}
        if all(item.pbc):
            row["stress along directions"] = strains / abs(np.linalg.det(item.cell))
        rows.append(row)
    assert sum("stress along directions" in row for row in rows) == limits.P2_STRESS_TENSORS
    worst = report(f"P3 FP64, {weights.checkpoint}, {solver} mode", rows, clock)
    assert worst["single atom energy"] <= limits.P3_ENERGY_PER_ATOM
    assert worst["force along directions"] <= limits.P3_FORCE
    assert worst["stress along directions"] <= limits.P3_STRESS


def check_fp32(weights, solver, reference, clock, gate):
    """Compare the MLX model in FP32 on the current device with its FP64 values."""
    rows = []
    for item, exact in reference:
        term = PETForceTerm(weights, item.numbers, pbc=item.pbc, solver=solver)
        found = evaluate(term, item.positions, item.cell)
        row = {
            "energy per atom": abs(found[0].sum() - exact[0].sum()) / len(item.numbers),
            "force": largest(found[1], exact[1]),
            "single atom energy, no limit": largest(found[0], exact[0]),
        }
        if all(item.pbc):
            row["stress"] = largest(found[2], exact[2]) / abs(np.linalg.det(item.cell))
        rows.append(row)
        clock()
    worst = report(f"{gate} FP32, {weights.checkpoint}, {solver} mode", rows, clock)
    energy, force, stress = limits.FP32_LIMITS[weights.checkpoint]
    assert worst["energy per atom"] <= energy
    assert worst["force"] <= force
    assert worst["stress"] <= stress


def test_gate_p4_fp32(weights, solver, reference, clock):
    check_fp32(weights, solver, reference, clock, "P4 CPU")


def test_gate_p5_derivatives(model, weights, solver, clock):
    check_derivatives(weights, clock, solver, derivative_cases(*DISTANCES[model]))


def test_gate_p6_symmetry(model, weights, clock):
    check_symmetry(weights, clock, derivative_cases(*DISTANCES[model]), limits.DIRECTIONS)


@pytest.mark.gpu
def test_gate_p7_metal(weights, solver, reference, clock, metal):
    check_fp32(weights, solver, reference, clock, "P7 Metal")


@pytest.mark.gpu
def test_gate_p7_array_widths_and_repeated_calls(model, weights, clock, metal):
    allowed = np.array(limits.FP32_LIMITS[model])
    check_array_widths(weights, clock, allowed, allowed / 10.0)


@pytest.mark.gpu
def test_gate_p8_energy_conservation(weights, clock, metal, tmp_path):
    check_energy_conservation(
        weights,
        clock,
        tmp_path,
        time_steps=limits.P8_SIZES_TIME_STEPS,
        pilot_steps=limits.P8_SIZES_PILOT_STEPS,
        run_seconds=limits.P8_SIZES_RUN_SECONDS,
        picoseconds=limits.P8_SIZES_PICOSECONDS,
        blocks=limits.P8_SIZES_BLOCKS,
    )


@pytest.mark.gpu
def test_gate_p9_accuracy(model, weights, clock, metal, monkeypatch):
    published = limits.P9_PUBLISHED[model]
    _, low, high = check_accuracy(weights, clock, monkeypatch, limits.P9_SAMPLE[model], published)
    if 0.5 * (high - low) > limits.P9_HALF_WIDTH * published[1]:
        pytest.fail("no verdict: the interval of the force error is too wide")
    assert low <= published[1] <= high
