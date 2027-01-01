"""The published MACE-MH-1 in its original file.

Run with ``--run-data``, and also with ``--run-gpu`` for the check on Metal.

The file is ``results/models/mace_mh_1/original/mace-mh-1.model``. No test downloads it. The
independent reference is the NumPy evaluation of the stored form in
`tests.helpers.mace_source_form`. The tests of upstream record no energies of this model, so no
number here comes from upstream.

These tests check arithmetic. They do not show that a head suits a material. For example,
``spice_wB97M`` has no reference energy for silicon, and `MACEForceTerm` refuses it. Its check there
only compares two evaluations and uses a model that does not name its file.
"""

import dataclasses
import json
import os
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic._mace_source import _read, read_mace
from mlx_atomistic._module_archive import KNOWN_RELEASES, RELEASE_ELEMENTS, read_module_archive
from mlx_atomistic.mace import MACEForceTerm, MACEModel
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA
from tests.helpers import mace_gate_limits as limits
from tests.helpers.mace_cases import count_kernels
from tests.helpers.mace_source_form import Settings, evaluate, random_record
from tests.helpers.metal import metal_device
from tests.test_mace_original_file import ISOLATED

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "results/models/mace_mh_1/original/mace-mh-1.model"
HEADS = ("matpes_r2scan", "mp_pbe_refit_add", "spice_wB97M", "oc20_usemppbe", "omol", "omat_pbe")
# With exact constants on both sides. Relative to the largest energy without references, and to the
# largest force or virial.
EXACT = 1e-11
# Energies of one water molecule in eV, from the first run of this code. They guard against changes.
WATER_ENERGIES = {
    "matpes_r2scan": -15.2883,
    "mp_pbe_refit_add": -14.1638,
    "spice_wB97M": -2081.1073,
    "oc20_usemppbe": -14.0888,
    "omol": -2079.8523,
    "omat_pbe": -14.2188,
}


def moved(numbers, positions, cell=None, seed=0):
    shift = np.random.default_rng(seed).normal(0, 0.05, np.shape(positions))
    return np.array(numbers), np.array(positions) + shift, cell


def cubic(first, second, constant, offset, repeat=1):
    """Return a crystal of two face-centered lattices."""
    corners = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    cells = np.stack(np.meshgrid(*[range(repeat)] * 3, indexing="ij"), -1).reshape(-1, 3)
    points = (cells[:, None] + corners).reshape(-1, 3)
    positions = constant * np.concatenate([points, points + offset])
    return moved(
        [first] * len(points) + [second] * len(points), positions, constant * repeat * np.eye(3)
    )


WATER = (
    np.array([8, 1, 1]),
    np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]]),
    None,
)
SILICON = moved([14, 14], [[0, 0, 0], [1.3675] * 3], 2.735 * (np.ones((3, 3)) - np.eye(3)))
# A peptide bond with a hydroxyl group, so that H, C, N and O are all present.
GLYCINE = moved(
    [7, 6, 6, 8, 8, 1, 1, 1, 1, 1],
    [
        [1.95, 0.02, 0.0], [0.72, -0.76, 0.0], [-0.52, 0.12, 0.0], [-0.52, 1.33, 0.0],
        [-1.65, -0.62, 0.0], [1.99, 0.63, 0.81], [1.99, 0.63, -0.81], [0.68, -1.41, 0.88],
        [0.68, -1.41, -0.88], [-2.40, 0.0, 0.0],
    ],
)  # fmt: skip
LARGER = {
    "glycine": GLYCINE,
    "magnesium oxide": cubic(12, 8, 4.25, 0.5, repeat=2),
    "silicon": cubic(14, 14, 5.47, 0.25, repeat=2),
}


@pytest.fixture(scope="module")
def record():
    if not FILE.is_file():
        pytest.skip(f"{FILE} is not installed")
    size, digest = KNOWN_RELEASES[FILE.name]
    return read_module_archive(FILE, expected_sha256=digest, expected_byte_size=size).root


@pytest.fixture(scope="module")
def exact_record(record):
    """Return the model with exact constants and coupling tables. All weights stay."""
    block = "RealAgnosticResidualNonLinearInteractionBlock"
    settings = Settings(
        first=block,
        later=block,
        apply_cutoff=False,
        atomic_numbers=tuple(record.tensors["atomic_numbers"].tolist()),
        hidden="512x0e+512x1o",
        edge="128x0e+128x1o",
        edge_first=True,
        l_max=3,
        correlation=3,
        radial=(64, 64, 64),
        bessel=10,
        cutoff=6.0,
        one_product=True,
        agnesi=True,
        repulsion=True,
        readout_width=16,
        heads=HEADS,
        old_gate=True,
    )
    exact = random_record(settings).all_tensors()
    _, _, uses = _read(record, "omol")
    replaced = {use.path for use in uses if use.use == "constant" or ".U_matrix_" in use.path}

    def rebuild(module, prefix=""):
        tensors = {
            name: exact[prefix + name]
            if prefix + name in replaced and array.dtype.kind == "f"
            else array
            for name, array in module.tensors.items()
        }
        children = {n: rebuild(child, f"{prefix}{n}.") for n, child in module.children.items()}
        return dataclasses.replace(module, tensors=tensors, children=children)

    return rebuild(record)


@contextmanager
def cache_limit(size):
    previous = mx.set_cache_limit(size)
    try:
        yield
    finally:
        mx.set_cache_limit(previous)
        mx.clear_cache()


def results(model, numbers, positions, cell):
    term = MACEForceTerm(model, numbers)
    atoms = term.per_atom_energies(positions, cell)
    values = (
        term.energy_forces(positions)
        if cell is None
        else term.energy_forces_virial(positions, cell)
    )
    return [np.array(value, dtype=float) / EV_TO_KJ_MOL_CODATA for value in (atoms, *values[1:])]


def check(model, record, head, structure, limit=None):
    """Compare with the reference, relative to ``limit`` or in absolute terms.

    The file holds its constants and coupling tables in the precision of FP32, and ours are exact.
    Without a limit, the comparison therefore uses those for FP32 in gate 4. A relative limit of
    1e-6 came first and failed: these molecules are near equilibrium, so their forces are small.
    """
    numbers, positions, cell = structure
    expected = evaluate(record, numbers, positions, cell, head)
    atoms, forces, *virial = results(model, *structure)
    count = len(numbers)
    sizes = {"energy": limits.G4_ENERGY_PER_ATOM, "force": limits.G4_FORCE}
    sizes["virial"] = count * limits.G4_ENERGY_PER_ATOM
    if limit is not None:
        network = (
            expected.atoms - model.reference_energies[np.searchsorted(model.elements, numbers)]
        )
        values = {"energy": network, "force": expected.forces, "virial": expected.virial}
        sizes = {name: limit * np.abs(value).max() for name, value in values.items()}
        # Subtracting references of thousands of eV costs some digits of FP64.
        sizes["energy"] += 4 * np.finfo(float).eps * np.abs(expected.atoms).max()
    limits.check("energy of an atom", np.abs(atoms - expected.atoms).max(), sizes["energy"])
    limits.check("force", np.abs(forces - expected.forces).max(), sizes["force"])
    for value in virial:
        limits.check("virial", np.abs(value - expected.virial).max(), sizes["virial"])


def test_the_file_is_known_and_every_tensor_has_a_use(record):
    assert record.attributes["heads"] == HEADS
    result = read_mace(record, head="omat_pbe")
    assert Counter(use.use for use in result.tensors) == {"used": 92, "constant": 65, "unused": 2}
    # They have the right shape, but also mark outputs without a connection. Upstream never reads
    # them.
    assert {use.path for use in result.tensors if use.use == "unused"} == {
        f"interactions.{layer}.linear_res.output_mask" for layer in range(2)
    }
    assert result.table_error < 1e-7 and max(use.deviation for use in result.tensors) < 1e-7
    assert any("confirm the signs" in note for note in result.notes)
    config = result.config
    assert (config.channels, config.edge_channels, config.message_degree) == (512, (128, 128), 1)
    assert config.nonlinear and config.shared_product and len(config.elements) == 89


def test_the_file_needs_a_head(record):
    for head in (None, "omat"):
        with pytest.raises(ValueError, match=", ".join(HEADS)):
            MACEModel.load(FILE, head=head)


@pytest.mark.parametrize("head", HEADS)
def test_every_head_agrees_with_the_reference(record, head):
    model = MACEModel.load(FILE, head=head, dtype=mx.float64)
    assert model.source["sha256"] == KNOWN_RELEASES[FILE.name][1] and model.source["head"] == head
    energy = results(model, *WATER)[0].sum()
    assert abs(energy - WATER_ENERGIES[head]) < 1e-4
    known = head != "spice_wB97M"
    for structure in (WATER, SILICON if known else GLYCINE):
        check(model, record, head, structure)
    if not known:
        with pytest.raises(ValueError, match=r"'spice_wB97M' has no reference energy .* \[14\]"):
            MACEForceTerm(model, SILICON[0])
        # The arithmetic is the same for every element, so a model without source still shows it.
        same = MACEModel(model.config, parameters=model.parameters, dtype=mx.float64)
        check(same, record, head, SILICON)


def test_the_table_has_the_elements_with_a_reference_energy_in_the_file(record):
    elements = record.tensors["atomic_numbers"]
    energies = record.children["atomic_energies_fn"].tensors["atomic_energies"]
    assert elements.shape == (89,) and energies.shape == (len(HEADS), 89)
    digest = KNOWN_RELEASES[FILE.name][1]
    assert set(RELEASE_ELEMENTS) == {(digest, "spice_wB97M"), (digest, "omol")}
    for head, values in zip(record.attributes["heads"], energies, strict=True):
        known = RELEASE_ELEMENTS.get((digest, head), frozenset(elements.tolist()))
        assert known == set(elements[values != 0].tolist()), head


@pytest.mark.parametrize("head", ["omol", "omat_pbe"])
def test_with_exact_constants_the_agreement_is_that_of_fp64(exact_record, head):
    """Show that the rounding in the file is the only difference between the two evaluations."""
    result = read_mace(exact_record, head=head)
    model = MACEModel(result.config, parameters=result.parameters, dtype=mx.float64)
    for structure in (WATER, SILICON):
        check(model, exact_record, head, structure, EXACT)


@pytest.mark.parametrize("structure", [WATER, SILICON], ids=["water", "silicon"])
def test_forces_are_differences_of_the_energy_and_turn_with_the_atoms(record, structure):
    numbers, positions, cell = structure
    model = MACEModel.load(FILE, head="omat_pbe", dtype=mx.float64)
    atoms, forces, *_ = results(model, numbers, positions, cell)
    direction, step = np.random.default_rng(1).normal(size=positions.shape), 1e-4
    ahead, behind = (
        results(model, numbers, positions + sign * step * direction, cell)[0].sum()
        for sign in (1, -1)
    )
    slope = -np.sum(forces * direction)
    assert (
        abs((ahead - behind) / (2 * step) - slope) < 1e-5 * np.abs(forces * direction).sum() + 1e-5
    )
    turn, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))  # Can include inversion.
    turned = results(model, numbers, positions @ turn, None if cell is None else cell @ turn)
    assert np.abs(turned[0] - atoms).max() < 1e-10 * np.abs(atoms).max()
    assert np.abs(turned[1] - forces @ turn).max() < 1e-10 * np.abs(forces).max()


def test_loading_only_reads(record, tmp_path):
    """Load in a new process that reports writes, network access, processes and run code."""
    numbers, positions, cell = SILICON
    job = json.dumps([str(FILE), numbers.tolist(), positions.tolist(), cell.tolist()])
    before = FILE.stat()
    run = subprocess.run(
        [sys.executable, "-B", "-c", ISOLATED.replace('"alpha"', '"omat_pbe"'), job],
        cwd=ROOT,
        env={**os.environ, "HOME": str(tmp_path), "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    _, events, added, works = json.loads(run.stdout.splitlines()[-1])
    assert events == [] and works
    assert not {name.partition(".")[0] for name in added} & {"torch", "e3nn", "mace"}
    assert FILE.stat().st_mtime_ns == before.st_mtime_ns and list(tmp_path.rglob("*")) == []
    read_module_archive(FILE, expected_sha256=KNOWN_RELEASES[FILE.name][1])


@pytest.mark.gpu
@pytest.mark.parametrize("head", ["omat_pbe", "omol"])
def test_metal_meets_the_limits_of_gate_4(record, head, monkeypatch):
    kernels = count_kernels(monkeypatch)
    exact = MACEModel.load(FILE, head=head, dtype=mx.float64)
    expected = {name: results(exact, *structure) for name, structure in LARGER.items()}
    with metal_device(monkeypatch), cache_limit(1024**3):
        model = MACEModel.load(FILE, head=head)
        mx.eval(model.parameters)
        estimates, estimate = [], model.workspace_bytes
        monkeypatch.setattr(
            model,
            "workspace_bytes",
            lambda *a, **k: estimates.append(estimate(*a, **k)) or estimates[-1],
        )
        for name, structure in LARGER.items():
            kernels.clear()
            estimates.clear()
            mx.clear_cache()
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            found = results(model, *structure)
            peak = mx.get_peak_memory() - before
            assert all(np.isfinite(value).all() for value in found)
            assert {"pair_contraction_density", "pair_contraction_harmonics"} <= set(kernels)
            assert peak <= estimates[0] and mx.get_cache_memory() <= 1024**3
            atoms, forces, *virial = expected[name]
            limits.check(f"{name}, force", np.abs(found[1] - forces).max(), limits.G4_FORCE)
            for value, other in zip(found[2:], virial, strict=True):
                assert np.abs(value - other).max() < 1e-4 * np.abs(other).max()
            error = abs(found[0].sum() - atoms.sum()) / len(atoms)
            limits.check(f"{name}, energy per atom", error, limits.G4_ENERGY_PER_ATOM)
