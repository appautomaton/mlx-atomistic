"""Gates 5 to 7 of the explicit-water ML/MM plan, with the real AceFF-2.0 weights.

The limits are locked in docs/mlmm-explicit-water.md. Run with ``-s`` to print the
measured values.
"""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import build_mlx_system_from_artifact
from mlx_atomistic.core import Cell
from mlx_atomistic.force_runtime import _PreparedForcePipeline
from mlx_atomistic.mlmm import AceFFSoluteForceTerm
from mlx_atomistic.prep.mlmm import strip_solute_internal_terms
from tests.helpers.metal import metal_device, require_strict_fp32
from tests.helpers.mlmm_alanine import (
    PLACEMENTS,
    REAL_CUTOFF,
    SOLUTE,
    artifact_from_disk,
    displaced_positions,
    evaluate_mlx,
    load_aceff2,
    load_full_system,
    neighbor_list,
    placed_positions,
    solute_atomic_numbers,
)
from tests.helpers.tensornet2_numpy_oracle import tensornet2_numpy_forward

pytestmark = pytest.mark.data

EV = 96.48533212331002
BONDED_ENERGY_LIMIT = 2.0e-3
NONBONDED_RELATIVE_LIMIT = 5.0e-5
FORCE_RMS_LIMIT = 3.0
FORCE_MAX_LIMIT = 12.0
ACEFF_ENERGY_LIMIT_EV = 1.0e-5
ACEFF_FORCE_LIMIT_EV_ANGSTROM = 5.0e-4
FD_STEPS = (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5)
GEOMETRIES = ("original", "displaced")
LIST_REBUILDS = 20


@pytest.fixture(scope="module")
def full():
    return load_full_system()


@pytest.fixture(scope="module")
def artifact(full, tmp_path_factory):
    stripped = strip_solute_internal_terms(full, SOLUTE)
    return artifact_from_disk(stripped, tmp_path_factory.mktemp("stripped"))


def _positions(full, geometry) -> np.ndarray:
    """Return FP32 coordinates held in FP64, so both references see the same values."""

    positions = (
        np.asarray(full.positions, dtype=np.float64)
        if geometry == "original"
        else displaced_positions(full)
    )
    return positions.astype(np.float32).astype(np.float64)


def _classical(artifact):
    """Build fresh classical runtime terms on the current device."""

    system, terms, constraints = build_mlx_system_from_artifact(artifact)
    # Production runs bind the PME plan, which also enables the tile routes.
    terms = tuple(
        term.bind_pme_plan(system.cell) if term.name == "nonbonded" else term for term in terms
    )
    return system, terms, constraints


def _hybrid(artifact):
    """Build the classical terms and the AceFF-2.0 term on the current device."""

    config, weights, _, _ = load_aceff2()
    return _classical(artifact), AceFFSoluteForceTerm.from_artifact(artifact, weights, config)


def _evaluate(built, term, positions, backend=None):
    """Return classical and AceFF results plus the forces of the MD force pipeline."""

    system = built[0]
    coordinates = mx.array(positions.astype(np.float32))
    energies, forces, _ = evaluate_mlx(built, positions, backend)
    aceff_energy, aceff_forces = term.energy_forces(coordinates, system.cell)
    return {
        "energies": energies,
        "classical_forces": forces,
        "aceff_energy": aceff_energy.item() / EV,
        "aceff_forces": np.asarray(aceff_forces, dtype=np.float64) / EV,
        "forces": _pipeline_forces(built, term, positions, backend),
    }


def _pipeline_forces(built, term, positions, backend=None) -> np.ndarray:
    """Return hybrid forces from the MD force pipeline on a new neighbor list."""

    system, terms, _ = built
    coordinates = mx.array(positions.astype(np.float32))
    pipeline = _PreparedForcePipeline.prepare((*terms, term), cell=system.cell)
    forces = pipeline.bind(neighbor_list(built, coordinates, backend)).forces(coordinates)
    return 10.0 * np.asarray(forces, dtype=np.float64)


def _compare(actual, expected) -> dict:
    """Return the gate 2 and AceFF error measures between two evaluations."""

    error = {
        name: actual["energies"][name] - value for name, value in expected["energies"].items()
    }
    nonbonded = expected["energies"]["lj"] + expected["energies"]["coulomb"]
    total = sum(expected["energies"].values()) + EV * expected["aceff_energy"]
    aceff_error = actual["aceff_energy"] - expected["aceff_energy"]
    return {
        "bonded": max(abs(error[name]) for name in ("bond", "angle", "torsion")),
        "lj_relative": abs(error["lj"] / expected["energies"]["lj"]),
        "coulomb_relative": abs(error["coulomb"] / expected["energies"]["coulomb"]),
        "nonbonded_relative": abs((error["lj"] + error["coulomb"]) / nonbonded),
        "total_energy": sum(error.values()) + EV * aceff_error,
        "total_relative": abs((sum(error.values()) + EV * aceff_error) / total),
        "aceff_energy_ev": abs(aceff_error),
        "aceff_force_ev_angstrom": _max(actual["aceff_forces"] - expected["aceff_forces"]),
        "classical_force_max": _max(actual["classical_forces"] - expected["classical_forces"]),
        "force_rms": _rms(actual["forces"] - expected["forces"]),
        "force_max": _max(actual["forces"] - expected["forces"]),
    }


def _assert_within_limits(measured):
    assert measured["bonded"] <= BONDED_ENERGY_LIMIT
    for name in ("lj_relative", "coulomb_relative", "nonbonded_relative", "total_relative"):
        assert measured[name] <= NONBONDED_RELATIVE_LIMIT, name
    assert measured["aceff_energy_ev"] <= ACEFF_ENERGY_LIMIT_EV
    assert measured["aceff_force_ev_angstrom"] <= ACEFF_FORCE_LIMIT_EV_ANGSTROM
    assert measured["force_rms"] <= FORCE_RMS_LIMIT
    assert measured["force_max"] <= FORCE_MAX_LIMIT
    assert measured["classical_force_max"] <= FORCE_MAX_LIMIT


@pytest.mark.reference
@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_gate_5_hybrid_forces_are_the_derivative_of_the_energy(full, artifact, geometry):
    pytest.importorskip("openmm")
    from tests import test_mlmm_openmm_reference as reference

    _, _, raw, state = load_aceff2()
    numbers = solute_atomic_numbers(full)
    positions = _positions(full, geometry)
    box = np.asarray(full.cell_lengths, dtype=np.float64)
    built, term = _hybrid(artifact)
    measured = _evaluate(built, term, positions)
    water = _selected_water(positions, box)
    coordinates = [(atom, axis) for atom in (*SOLUTE, *water) for axis in range(3)]
    solute_count = 3 * SOLUTE.size
    local = threading.local()

    def classical(job):
        """Return the OpenMM derivative and the number of pairs crossing the cutoff."""

        atom, axis, step = job
        if not hasattr(local, "context"):
            system = reference.openmm_system(stripped=True)
            local.context = reference._context(system, positions)
        energies, inside = [], []
        for sign in (1.0, -1.0):
            moved = positions.copy()
            moved[atom, axis] += sign * step
            local.context.setPositions(moved * 0.1)
            energies.append(reference._energy(local.context))
            delta = np.delete(moved, atom, axis=0) - moved[atom]
            delta -= box * np.round(delta / box)
            inside.append(np.linalg.norm(delta, axis=1) < REAL_CUTOFF)
        crossings = int(np.sum(inside[0] != inside[1]))
        return -10.0 * (energies[0] - energies[1]) / (2.0 * step), crossings

    def learned(job):
        atom, axis, step = job
        energies = []
        for sign in (1.0, -1.0):
            moved = positions[SOLUTE].copy()
            moved[atom, axis] += sign * step
            energies.append(
                tensornet2_numpy_forward(
                    raw, state, numbers, moved, coulomb_cutoff=None, remove_ref_energy=True
                ).item()
            )
        return -(energies[0] - energies[1]) / (2.0 * step)

    hybrid = np.array([measured["forces"][index] for index in coordinates])
    aceff = np.array([measured["aceff_forces"][index] for index in coordinates])
    scan = {}
    with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        for step in FD_STEPS:
            jobs = [(atom, axis, step) for atom, axis in coordinates]
            derivative, crossings = np.array(list(pool.map(classical, jobs))).T
            aceff_reference = np.zeros(len(jobs))
            aceff_reference[:solute_count] = list(pool.map(learned, jobs[:solute_count]))
            error = hybrid - (derivative + 10.0 * EV * aceff_reference)
            clean = crossings == 0
            scan[step] = {
                "coordinates_with_a_crossing_pair": int(np.sum(~clean)),
                "force_rms": _rms(error),
                "force_max": _max(error),
                "force_max_without_crossings": _max(error[clean]),
                "aceff_force_ev_angstrom": _max(aceff - aceff_reference),
            }
    water_forces = measured["aceff_forces"][SOLUTE.size :]
    _report(
        gate=5,
        geometry=geometry,
        coordinates=len(coordinates),
        water_atoms=water.size,
        aceff_water_force=_max(water_forces),
        scan={f"{step:g}": values for step, values in scan.items()},
    )
    assert np.all(water_forces == 0.0)
    # The 12 A cutoff has no switch, so the reference energy jumps when a pair
    # crosses it. A finite difference over a jump is not a force. The smallest
    # step must therefore move no pair across on any coordinate.
    final = scan[FD_STEPS[-1]]
    assert final["coordinates_with_a_crossing_pair"] == 0
    assert final["force_rms"] <= FORCE_RMS_LIMIT
    assert final["force_max"] <= FORCE_MAX_LIMIT
    # Two orders of magnitude in step size must agree, which shows a plateau.
    for step in FD_STEPS[1:]:
        assert scan[step]["force_max_without_crossings"] <= FORCE_MAX_LIMIT
        assert scan[step]["aceff_force_ev_angstrom"] <= ACEFF_FORCE_LIMIT_EV_ANGSTROM


def _selected_water(positions, box) -> np.ndarray:
    """Return the 30 water atoms nearest the solute and 12 random others."""

    delta = positions[SOLUTE.size :, None] - positions[None, SOLUTE]
    delta -= box * np.round(delta / box)
    nearest = np.argsort(np.linalg.norm(delta, axis=-1).min(axis=1))
    others = np.random.default_rng(20261223).choice(nearest[30:], 12, replace=False)
    return SOLUTE.size + np.concatenate((nearest[:30], others))


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_gate_6_box_boundaries_do_not_change_the_result(full, artifact, geometry):
    positions = _positions(full, geometry)
    box = np.asarray(full.cell_lengths, dtype=np.float64)
    built, term = _hybrid(artifact)
    expected = _evaluate(built, term, positions)
    results = {
        name: _compare(_evaluate(built, term, placed_positions(positions, box, axes)), expected)
        for name, axes in PLACEMENTS.items()
    }
    _report(gate=6, geometry=geometry, check="mesh shift and wrap", placements=results)
    for measured in results.values():
        _assert_within_limits(measured)


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_gate_6_random_images_do_not_change_aceff(full, artifact, geometry):
    """Add random lattice vectors to single solute atoms.

    A stored FP32 coordinate moves by up to 4e-6 A when a box edge is added to it,
    which changes the true energy. The first check uses coordinates and edges whose
    images are exact FP32 values, so the result must be identical. The second uses
    the real box and compares with the FP64 energy of the rounded input.
    """

    _, _, raw, state = load_aceff2()
    numbers = solute_atomic_numbers(full)
    _, term = _hybrid(artifact)
    positions = _positions(full, geometry)
    box = np.asarray(full.cell_lengths, dtype=np.float32).astype(np.float64)

    def evaluate(moved, edges):
        coordinates = mx.array(moved.astype(np.float32))
        energy, forces = term.energy_forces(coordinates, Cell.orthorhombic(edges))
        return energy.item() / EV, np.asarray(forces, dtype=np.float64) / EV

    def oracle(molecule):
        return tensornet2_numpy_forward(
            raw, state, numbers, molecule, coulomb_cutoff=None, remove_ref_energy=True
        ).item()

    grid = 2.0**-17
    exact_positions, exact_box = (np.round(value / grid) * grid for value in (positions, box))
    exact_energy, exact_forces = evaluate(exact_positions, exact_box)
    energy, forces = evaluate(positions, box)
    reference = oracle(positions[SOLUTE])
    results = {}
    for span in (1, 2):
        errors = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            images = rng.integers(-span, span + 1, size=(SOLUTE.size, 3))
            moved = exact_positions.copy()
            moved[SOLUTE] += images * exact_box
            np.testing.assert_array_equal(moved.astype(np.float32), moved)
            image_energy, image_forces = evaluate(moved, exact_box)

            moved = positions.copy()
            moved[SOLUTE] += images * box
            moved = moved.astype(np.float32).astype(np.float64)
            moved_energy, moved_forces = evaluate(moved, box)
            moved_reference = oracle(moved[SOLUTE] - images * box)
            errors.append(
                {
                    "exact_image_energy_ev": abs(image_energy - exact_energy),
                    "exact_image_force_ev_angstrom": _max(image_forces - exact_forces),
                    "rounded_image_energy_change_ev": abs(moved_energy - energy),
                    "rounded_image_energy_change_fp64_ev": abs(moved_reference - reference),
                    "rounded_image_energy_error_ev": abs(moved_energy - moved_reference),
                    "rounded_image_force_ev_angstrom": _max(moved_forces - forces),
                }
            )
            assert np.all(moved_forces[SOLUTE.size :] == 0.0)
        results[span] = {name: max(error[name] for error in errors) for name in errors[0]}
    _report(gate=6, geometry=geometry, check="random images", spans=results)
    for measured in results.values():
        assert measured["exact_image_energy_ev"] == 0.0
        assert measured["exact_image_force_ev_angstrom"] == 0.0
        assert measured["rounded_image_energy_error_ev"] <= ACEFF_ENERGY_LIMIT_EV
        assert measured["rounded_image_force_ev_angstrom"] <= ACEFF_FORCE_LIMIT_EV_ANGSTROM


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["mlx_cell_pairs", "mlx_cell_tiles", "mlx_interaction32"])
@pytest.mark.parametrize("geometry", [*GEOMETRIES, "corner"])
def test_gate_7_metal_matches_the_cpu(full, artifact, geometry, backend, monkeypatch):
    require_strict_fp32()
    box = np.asarray(full.cell_lengths, dtype=np.float64)
    positions = _positions(full, "displaced" if geometry == "corner" else geometry)
    if geometry == "corner":
        positions = placed_positions(positions, box, PLACEMENTS["corner"])
    expected = _evaluate(*_hybrid(artifact), positions)
    with metal_device(monkeypatch):
        measured = _compare_with_rebuilds(*_hybrid(artifact), positions, backend, expected)
    _report(gate=7, geometry=geometry, backend=backend, backends={backend: measured})
    _assert_within_limits(measured)


def _compare_with_rebuilds(built, term, positions, backend, expected) -> dict:
    """Compare one evaluation and the forces of many list rebuilds with the reference."""

    measured = _compare(_evaluate(built, term, positions, backend), expected)
    # MD rebuilds its list many times, so every rebuild must give the same forces.
    errors = [
        _pipeline_forces(built, term, positions, backend) - expected["forces"]
        for _ in range(LIST_REBUILDS)
    ]
    measured["force_max"] = max(measured["force_max"], *map(_max, errors))
    measured["force_rms"] = max(measured["force_rms"], *map(_rms, errors))
    measured["bad_rebuilds"] = sum(_max(error) > 1.0 for error in errors)
    return measured


def _max(values) -> float:
    return float(np.abs(values).max())


def _rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _report(**values):
    print("MLMM_GATE " + json.dumps(values, sort_keys=True))
