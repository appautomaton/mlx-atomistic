"""PET gates that need the pinned checkpoint. Run them with ``--run-data``.

The limits are in ``tests/helpers/pet_gate_limits.py`` and were frozen before the first run.
"""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.mlip_graph import build_candidate_graph
from mlx_atomistic.pet import PETForceTerm
from mlx_atomistic.pet_weights import (
    PET_CHECKPOINTS,
    export_pet_package,
    load_pet_checkpoint,
    load_pet_package,
)
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA
from tests.helpers import pet_gate_limits as limits
from tests.helpers.pet_numpy_oracle import WORKERS, PETOracle, read_structures

ROOT = Path(__file__).resolve().parents[1]
XS = "pet-mad-xs-v1.6.0"
XS_FILE = ROOT / "results/models/pet_mad_xs_v1_6_0/original/pet-mad-xs-v1.6.0.ckpt"

FIXTURE = ROOT / "tests/fixtures/pet_jax"
# Upstream FP32 values from peterspackman/pet-kokkos, commit
# c7604abc0ee8687ea2f12388731092bb909e53b6, folder tests/golden. They are not in this
# repository. The gate skips this part when the files are missing.
KOKKOS = ROOT / "results/upet-graph-v2/refs/pet-kokkos"
KOKKOS_FILES = {
    "crystal": "e0684423d0f7f60d29734be4993a3d6345a78bb459cc72562b8744dfb4053549",
    "disordered": "604b3a2ee7f2a3c97c2b9ff8b9f557c00c3a1d8f3d435732191ad088781dbf8c",
    "molecule": "f0c98dffd6861d08429a53faf109145e91c8c3b6c4a889582cd84bd38e8c16d4",
}

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def checkpoint():
    if not XS_FILE.is_file():
        pytest.skip("pet-mad-xs-v1.6.0.ckpt is not installed")
    return XS_FILE


def test_gate_p0_checkpoint(checkpoint, weights, tmp_path):
    check_checkpoint(
        checkpoint,
        XS,
        limits.P0_XS_GROUPS,
        limits.P0_XS_FP32_VALUES,
        tmp_path,
        preloaded_weights=weights,
    )


def check_checkpoint(checkpoint, model, groups, values, tmp_path, *, preloaded_weights=None):
    start = time.perf_counter()
    assert dict(PET_CHECKPOINTS[model].groups) == groups
    # Loading compares size, digest, versions, settings, names, shapes, types, and totals.
    weights = (
        load_pet_checkpoint(checkpoint, model)
        if preloaded_weights is None
        else preloaded_weights
    )
    assert len(weights.arrays) == groups["energy"][0] - 1
    assert sum(array.size for array in weights.arrays.values()) == values

    # Every parameter must equal one stored buffer of the file, byte for byte.
    with zipfile.ZipFile(checkpoint) as archive:
        buffers = [name for name in archive.namelist() if "/data/" in name]
        stored = {hashlib.sha256(archive.read(name)).hexdigest() for name in buffers}
    digests = {hashlib.sha256(array.tobytes()).hexdigest() for array in weights.arrays.values()}
    assert len(digests) == len(weights.arrays)
    assert digests <= stored

    export_pet_package(checkpoint, tmp_path / "first", model)
    export_pet_package(checkpoint, tmp_path / "second", model)
    for name in ("artifact-manifest.json", "config.json", "model.safetensors"):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()
    package = load_pet_package(tmp_path / "first")
    assert package.config == weights.config
    assert package.energy_scale == weights.energy_scale
    np.testing.assert_array_equal(package.composition_energies, weights.composition_energies)
    for name, array in weights.arrays.items():
        np.testing.assert_array_equal(package.arrays[name], array, err_msg=name)
    assert time.perf_counter() - start < limits.GATE_SECONDS


def test_gate_p2_oracle(weights):
    """Compare the NumPy oracle in upstream mode with the upstream FP64 values."""
    start = time.perf_counter()

    def check_time():
        if time.perf_counter() - start > limits.GATE_SECONDS:
            pytest.fail("no verdict: the gate reached its time limit")

    oracle = PETOracle(weights, "upstream")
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
    worst = {name: float(np.max(values)) for name, values in errors.items()}
    print(f"largest errors {worst}, {time.perf_counter() - start:.0f} s")
    assert worst["energy"] <= limits.P2_ENERGY_PER_ATOM
    assert worst["force"] <= limits.P2_FORCE
    assert worst["stress"] <= limits.P2_STRESS


@pytest.fixture(scope="module")
def weights(checkpoint):
    return load_pet_checkpoint(checkpoint, XS)


def start_clock():
    """Return a function that stops a gate without a verdict when its time is over."""
    start = time.perf_counter()

    def check():
        if time.perf_counter() - start > limits.GATE_SECONDS:
            pytest.fail("no verdict: the gate reached its time limit")
        return time.perf_counter() - start

    return check


@pytest.fixture
def clock():
    return start_clock()


def read_references():
    """Return the pet-jax structures with energies, forces, and stresses."""
    structures = read_structures(FIXTURE / "test_mini.xyz")
    with np.load(FIXTURE / "test_mini_pet-mad-xs-v1.6.npz", allow_pickle=False) as file:
        ends = np.cumsum([len(item.numbers) for item in structures])
        forces = np.split(file["forces"], ends[:-1])
        return list(zip(structures, file["energy"], forces, file["stress"], strict=True))


def evaluate(term, positions, cell):
    """Return atom energies in eV, forces in eV/Angstrom, and the strain derivative in eV."""
    _, forces, virial = term.energy_forces_virial(positions, cell)
    values = (term.per_atom_energies(positions, cell), np.array(forces), -np.array(virial))
    return tuple(value.astype(np.float64) / EV_TO_KJ_MOL_CODATA for value in values)


def widen(term, positions, cell, pbc, capacity, skin):
    """Give a term a graph and packed edges that are wider than this geometry needs."""
    cutoff = term.model.config.cutoff
    term._graphs.graph = build_candidate_graph(
        positions, cell, cutoff=cutoff, skin=skin, pbc=pbc, minimum_capacity=capacity
    )
    term._capacity = capacity


def largest(found, expected):
    return float(np.abs(np.asarray(found) - np.asarray(expected)).max())


def report(title, rows, clock):
    """Print and return the largest value of each named error."""
    names = list(dict.fromkeys(name for row in rows for name in row))
    # The built-in max can drop NaN. This one returns it, and NaN then fails every limit.
    worst = {name: float(np.max([row[name] for row in rows if name in row])) for name in names}
    print(f"\n{title}, {len(rows)} cases, {clock():.0f} s")
    for name, value in worst.items():
        print(f"  {name:42s} {value:.1e}")
    return worst


@pytest.mark.parametrize("solver", ["upstream", "polished"])
def test_gate_p3_fp64(weights, clock, solver):
    """Compare the MLX model in FP64 with the oracle and with the upstream values."""
    oracle = PETOracle(weights, solver)
    rows = []
    for item, energy, forces, stress in read_references():
        count = len(item.numbers)
        term = PETForceTerm(weights, item.numbers, pbc=item.pbc, solver=solver, dtype=mx.float64)
        found = evaluate(term, item.positions, item.cell)
        edges = oracle.edges(item.positions, item.cell, item.pbc)
        atoms = oracle.atom_energies(item.numbers, edges, edges.vector).real
        row = {
            "oracle single atom energy": largest(found[0], atoms),
            "oracle force": largest(found[1], oracle.forces(item.numbers, edges, clock)),
        }
        volume = abs(np.linalg.det(item.cell))
        if all(item.pbc):
            strain = oracle.strain_derivative(item.numbers, edges, clock)
            row["oracle stress, nine components"] = largest(found[2], strain) / volume
        if solver == "upstream":
            row["pet-jax energy per atom"] = abs(found[0].sum() - energy) / count
            row["pet-jax force"] = largest(found[1], forces)
            if all(item.pbc):
                symmetric = 0.5 * (found[2] + found[2].T) / volume
                row["pet-jax stress"] = largest(symmetric, stress)
        rows.append(row)
    assert len(rows) == limits.P2_STRUCTURES
    assert sum("oracle stress, nine components" in row for row in rows) == limits.P2_STRESS_TENSORS
    worst = report(f"P3 FP64, {solver} mode", rows, clock)
    for name, value in worst.items():
        limit = (
            limits.P3_ENERGY_PER_ATOM
            if "energy" in name
            else limits.P3_FORCE
            if "force" in name
            else limits.P3_STRESS
        )
        assert value <= limit, name


def check_fp32(weights, clock, solver, gate):
    """Compare the MLX model in FP32 with the pet-jax values at the P4 limits."""
    oracle = PETOracle(weights, solver)
    rows = []
    for item, energy, forces, stress in read_references():
        term = PETForceTerm(weights, item.numbers, pbc=item.pbc, solver=solver)
        found = evaluate(term, item.positions, item.cell)
        edges = oracle.edges(item.positions, item.cell, item.pbc)
        atoms = oracle.atom_energies(item.numbers, edges, edges.vector).real
        row = {
            "energy per atom": abs(found[0].sum() - energy) / len(item.numbers),
            "force": largest(found[1], forces),
            "single atom energy, no limit": largest(found[0], atoms),
        }
        if all(item.pbc):
            symmetric = 0.5 * (found[2] + found[2].T) / abs(np.linalg.det(item.cell))
            row["stress"] = largest(symmetric, stress)
        rows.append(row)
        clock()
    assert len(rows) == limits.P2_STRUCTURES
    worst = report(f"{gate} FP32 against pet-jax, {solver} mode", rows, clock)
    assert worst["energy per atom"] <= limits.P4_ENERGY_PER_ATOM
    assert worst["force"] <= limits.P4_FORCE
    assert worst["stress"] <= limits.P4_STRESS


def check_fp32_single_atoms(weights, clock, gate):
    """Compare the MLX model in FP32 with the pet-kokkos values at the P4 limits."""
    rows = []
    for case, digest in KOKKOS_FILES.items():
        path = KOKKOS / f"pet-mad-xs-v1.6_{case}.json"
        if not path.is_file():
            pytest.skip("the pet-kokkos reference files are not installed")
        payload = path.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == digest
        data = json.loads(payload)
        term = PETForceTerm(weights, data["atomic_numbers"], pbc=data["pbc"], solver="upstream")
        cell = np.array(data["cell"]) if data["periodic"] else None
        found = evaluate(term, np.array(data["positions"]), cell)
        row = {
            "single atom energy": largest(found[0], data["per_atom_energies"]),
            "force": largest(found[1], data["forces"]),
        }
        if data["periodic"]:
            # These stresses are not symmetrized, so they also fix the order of the indices.
            row["stress, nine components"] = largest(found[2] / data["volume"], data["stress"])
        rows.append(row)
    worst = report(f"{gate} FP32 against pet-kokkos", rows, clock)
    assert worst["single atom energy"] <= limits.P4_ENERGY_PER_ATOM
    assert worst["force"] <= limits.P4_FORCE
    assert worst["stress, nine components"] <= limits.P4_STRESS


@pytest.mark.parametrize("solver", ["upstream", "polished"])
def test_gate_p4_fp32(weights, clock, solver):
    check_fp32(weights, clock, solver, "P4")


def test_gate_p4_single_atom_energies(weights, clock):
    check_fp32_single_atoms(weights, clock, "P4")


WATER = np.array([[0.0, 0.0, 0.119], [0.0, 0.763, -0.477], [0.05, -0.763, -0.477]])
FAR = np.array([4.1, 3.9, 3.6]) / np.linalg.norm([4.1, 3.9, 3.6])
TRICLINIC = np.array([[3.9, 0.0, 0.0], [1.3, 3.7, 0.0], [-0.6, 0.9, 4.2]])
SALT = np.array([[0.1, 0.1, 0.1], [0.53, 0.48, 0.55]])
SALT_MOVE = np.array([[0.0, 0.0, 0.0], [0.31, -0.17, 0.23]])
# Positions of the far atom and of the second salt atom that put one edge at its radius.
FAR_AT_RADIUS = 7.391285057157
SALT_AT_RADIUS = 0.529934468780366


def derivative_cases(far, salt, isolated=6.7):
    """Return the systems of P5 and P6.

    The distances in Angstrom belong to one model size. At ``isolated``, the last atom keeps
    only edges with small weights. ``far`` and ``salt`` put one edge at its radius.
    """
    return {
        "dimer": ([6, 8], np.array([[0.0, 0.0, 0.0], [0.7, 0.6, 0.75]]), None),
        "molecule": ([8, 1, 1], WATER, None),
        "nearly isolated atom": ([8, 1, 1, 18], np.vstack([WATER, isolated * FAR]), None),
        "far edge at its radius": ([8, 1, 1, 18], np.vstack([WATER, far * FAR]), None),
        "crystal": ([11, 17], SALT @ TRICLINIC, TRICLINIC),
        "crystal edge at its radius": (
            [11, 17],
            (SALT + salt * SALT_MOVE) @ TRICLINIC,
            TRICLINIC,
        ),
    }


DERIVATIVE_CASES = derivative_cases(FAR_AT_RADIUS, SALT_AT_RADIUS)


def smallest_gap(oracle, positions, cell):
    """Return the smallest difference between an edge length and its radius."""
    pbc = (cell is not None,) * 3
    edges = oracle.edges(positions, np.eye(3) if cell is None else cell, pbc)
    distance = np.linalg.norm(edges.vector, axis=1)
    radius = oracle.atom_cutoffs(distance, edges.source, len(positions)).real
    return np.abs(distance - 0.5 * (radius[edges.source] + radius[edges.target])).min()


def central_differences(energy, shape, steps):
    """Return central differences for two steps, and their combination without leading error."""
    results = []
    for step in steps:
        values = np.zeros(shape)
        for index in np.ndindex(shape):
            change = np.zeros(shape)
            change[index] = step
            values[index] = (energy(change) - energy(-change)) / (2 * step)
        results.append(values)
    full, half = results
    return full, half, (4 * half - full) / 3


@pytest.mark.parametrize("solver", ["polished", "upstream"])
def test_gate_p5_derivatives(weights, clock, solver):
    check_derivatives(weights, clock, solver, DERIVATIVE_CASES)


def check_derivatives(weights, clock, solver, cases):
    """Compare forces and all strain derivatives with differences of the energy.

    The limit holds for the polished mode. The upstream mode has a known error in its forces,
    which this test measures and reports.
    """
    oracle = PETOracle(weights, "polished")
    rows = []
    for name, (numbers, positions, cell) in cases.items():
        if name.endswith("at its radius"):
            assert smallest_gap(oracle, positions, cell) < 0.1 * min(limits.P5_FORCE_STEPS)
        term = PETForceTerm(weights, numbers, solver=solver, dtype=mx.float64)
        _, forces, strain = evaluate(term, positions, cell)

        def moved(change, term=term, positions=positions, cell=cell):
            clock()
            return -term.per_atom_energies(positions + change, cell).sum() / EV_TO_KJ_MOL_CODATA

        def strained(change, term=term, positions=positions, cell=cell):
            matrix = np.eye(3) + change
            new_cell = None if cell is None else cell @ matrix
            return term.per_atom_energies(positions @ matrix, new_cell).sum() / EV_TO_KJ_MOL_CODATA

        row = {}
        for kind, value, energy, shape, steps in (
            ("force", forces, moved, positions.shape, limits.P5_FORCE_STEPS),
            ("strain", strain, strained, (3, 3), limits.P5_STRAIN_STEPS),
        ):
            full, half, combined = central_differences(energy, shape, steps)
            size = np.abs(combined).max()
            row[f"{kind}, first step"] = largest(value, full) / size
            row[f"{kind}, second step"] = largest(value, half) / size
            row[f"{kind}, combined"] = largest(value, combined) / size
        print(f"\n{name:28s}" + "  ".join(f"{key} {value:.1e}" for key, value in row.items()))
        rows.append(row)
    worst = report(f"P5 relative error, {solver} mode", rows, clock)
    if solver == "polished":
        assert worst["force, combined"] <= limits.P5_RELATIVE
        assert worst["strain, combined"] <= limits.P5_RELATIVE


def test_gate_p6_symmetry(weights, clock):
    check_symmetry(weights, clock, DERIVATIVE_CASES)


def directional_errors(oracle, numbers, edges, found, count, rng, check=lambda: None):
    """Compare derivatives with the oracle along random directions of plus and minus one.

    Returns:
        The largest error for moves of the atoms and for strains of the cell.
    """
    _, forces, strain = found
    moves = rng.choice([-1.0, 1.0], (count, len(numbers), 3))
    strains = rng.choice([-1.0, 1.0], (count, 3, 3))
    directions = [move[edges.target] - move[edges.source] for move in moves]
    directions += [edges.vector @ matrix for matrix in strains]

    def derivative(direction):
        check()
        return oracle.derivative(numbers, edges, direction)

    with ThreadPoolExecutor(WORKERS) as pool:
        exact = np.array(list(pool.map(derivative, directions)))
    along_moves = -np.sum(forces * moves, axis=(1, 2))
    along_strains = np.sum(strain * strains, axis=(1, 2))
    return largest(along_moves, exact[:count]), largest(along_strains, exact[count:])


def check_symmetry(weights, clock, cases, directions=None):
    """Check that a change of the description does not change the result.

    With ``directions``, the oracle checks forces along this many random directions and not
    each component.
    """
    rng = np.random.default_rng(20261222)
    oracle = PETOracle(weights, "polished")
    items = [item for item, *_ in read_references()]
    # Crystals with 4, 9, and 26 atoms, a molecule, and a slab with two periodic axes.
    systems = [
        (item.numbers, item.positions, item.cell, item.pbc)
        for item in (items[index] for index in (1, 2, 4, 5, 7))
    ]
    for numbers, positions, cell in cases.values():
        matrix = np.eye(3) if cell is None else cell
        systems.append((np.array(numbers), positions, matrix, (cell is not None,) * 3))
    assert {sum(pbc) for *_, pbc in systems} == {0, 2, 3}
    rows = []
    for numbers, positions, cell, pbc in systems:
        count = len(numbers)

        def run(z, x, h, wide=False, pbc=pbc, **options):
            clock()
            term = PETForceTerm(weights, z, pbc=pbc, dtype=mx.float64, **options)
            if wide:
                widen(term, x, h, pbc, capacity=96, skin=1.5)
            return evaluate(term, x, h)

        atoms, forces, _ = run(numbers, positions, cell)
        row = {"net force": float(np.abs(forces.sum(axis=0)).max())}

        def compare(label, found, energy, force, row=row):
            row[f"{label}, energy"] = largest(found[0], energy)
            row[f"{label}, force"] = largest(found[1], force)

        compare("translation", run(numbers, positions + rng.uniform(-9, 9, 3), cell), atoms, forces)
        order = rng.permutation(count)
        found = run(numbers[order], positions[order], cell)
        compare("permutation", found, atoms[order], forces[order])
        found = run(numbers, positions, cell, wide=True)
        compare("padding", found, atoms, forces)

        # Extra atoms close to the system are present, but they do not enter the model.
        extra = positions[:1] + rng.uniform(0.4, 0.9, (2, 3))
        places = rng.permutation(count + 2)
        mixed_numbers, mixed = np.zeros(count + 2, dtype=int), np.zeros((count + 2, 3))
        mixed_numbers[places], mixed[places] = [*numbers, 26, 26], np.vstack([positions, extra])
        active, inactive = places[:count], places[count:]
        found = run(mixed_numbers, mixed, cell, active_indices=active)
        compare("inactive atoms", (found[0][active], found[1][active]), atoms, forces)
        assert not found[0][inactive].any()
        assert not found[1][inactive].any()

        if any(pbc):
            wraps = rng.integers(-3, 4, (count, 3)) * np.array(pbc)
            compare("wrapping", run(numbers, positions + wraps @ cell, cell), atoms, forces)
            # Only periodic axes may be combined.
            change = np.array([[1, 1, 0], [0, 1, 0], [0, -1 if pbc[2] else 0, 1]])
            compare("equivalent cell", run(numbers, positions, change @ cell), atoms, forces)
            double = np.vstack([positions, positions + cell[1]])
            found = run(np.tile(numbers, 2), double, cell * np.array([[1.0], [2.0], [1.0]]))
            compare("supercell", found, np.tile(atoms, 2), np.tile(forces, (2, 1)))

        # The model is not exactly invariant here, so only the oracle gives the right value.
        rotation = np.linalg.qr(rng.standard_normal((3, 3)))[0]
        for label, matrix in (("rotation", rotation), ("inversion", -np.eye(3))):
            turned = positions @ matrix
            found = run(numbers, turned, cell @ matrix)
            edges = oracle.edges(turned, cell @ matrix, pbc)
            expected = oracle.atom_energies(numbers, edges, edges.vector).real
            if directions is None:
                compare(f"{label} against oracle", found, expected, oracle.forces(numbers, edges))
            else:
                row[f"{label} against oracle, energy"] = largest(found[0], expected)
                row[f"{label} against oracle, force"] = directional_errors(
                    oracle, numbers, edges, found, directions, rng, clock
                )[0]
            row[f"{label} changes the energy, no limit"] = abs(found[0].sum() - atoms.sum()) / count
        rows.append(row)
    worst = report("P6 FP64, polished mode", rows, clock)
    for name, value in worst.items():
        if "no limit" in name:
            continue
        if "oracle" in name:
            limit = limits.P3_ENERGY_PER_ATOM if "energy" in name else limits.P3_FORCE
        else:
            limit = limits.P6_ENERGY_PER_ATOM if "energy" in name else limits.P6_FORCE
        assert value <= limit, name
