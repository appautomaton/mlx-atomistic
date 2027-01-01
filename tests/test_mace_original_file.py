"""An original MACE file through the public interface, from its bytes to forces, MD and training.

The files are generated in the layout of ``torch.save(model)`` with random weights. They prove the
path and the equations. They do not prove that a published file can be read.
"""

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic import _module_archive
from mlx_atomistic.mace import MACEForceTerm, MACEModel
from mlx_atomistic.mlip_frames import LabeledFrame
from mlx_atomistic.mlip_graph_train import PotentialTrainingConfig, train_potential
from mlx_atomistic.simulation import Simulation
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA
from tests.helpers.mace_cases import count_kernels
from tests.helpers.mace_source_form import Settings, evaluate, random_record, with_type
from tests.helpers.metal import metal_device
from tests.helpers.module_archive_writer import module_archive

mx = pytest.importorskip("mlx.core")

# Set before the first run. Relative to the largest value.
EXACT = {"energy": 1e-11, "derivative": 1e-10}
# A file in FP32 has rounded tables and constants, which our network replaces by exact ones.
ROUNDED = {"energy": 1e-6, "derivative": 1e-5}

HEADS = ("omega", "alpha")
NONLINEAR = "RealAgnosticResidualNonLinearInteractionBlock"
CASES = {
    "scalar": Settings(hidden="4x0e", l_max=3, correlation=3, heads=HEADS),
    "vector": Settings(l_max=3, correlation=3, heads=HEADS, agnesi=True, one_product=True),
    "tensor": Settings(hidden="3x0e+3x1o+3x2e", correlation=3, heads=HEADS, reduced=True),
    # The parts of MACE-MH-1 with small numbers of channels.
    "nonlinear": Settings(
        first=NONLINEAR,
        later=NONLINEAR,
        apply_cutoff=False,
        hidden="6x0e+6x1o",
        edge="3x0e+3x1o",
        edge_first=True,
        l_max=3,
        correlation=3,
        one_product=True,
        agnesi=True,
        repulsion=True,
        heads=HEADS,
    ),
    "nonlinear, other options": Settings(
        first=NONLINEAR,
        later=NONLINEAR,
        apply_cutoff=False,
        hidden="3x0e+3x1o+3x2e",
        correlation=2,
        layers=3,
        readout="NonLinearBiasReadoutBlock",
        old_gate=True,
        heads=HEADS,
    ),
}
# The readout with a bias has one meaning in mace-torch 0.3.14 and another one in later versions.
AMBIGUOUS = "nonlinear, other options"
MODELS = [(n, c) for n in CASES for c in (("separate", "mixed") if n == AMBIGUOUS else (None,))]
NUMBERS = np.array([8, 1, 6, 1, 8])
POSITIONS = np.array(
    [[0.1, 0.0, 0.2], [1.1, 0.3, -0.1], [-0.5, 1.2, 0.4], [0.7, -0.9, 1.3], [1.9, 1.5, 1.1]]
)
CELL = np.array([[4.4, 0.0, 0.0], [0.9, 4.1, 0.0], [-0.5, 0.7, 4.7]])


def archive(record, **options):
    return module_archive(record, code=[b"compiled"], **options)


@pytest.fixture
def original(tmp_path):
    """Write a model into a directory of its own and return the path."""

    def write(name="vector", dtype=np.float64, file="network.model", **options):
        path = tmp_path / file
        path.write_bytes(archive(with_type(random_record(CASES[name]), dtype), **options))
        return path

    return write


def largest(value, expected):
    return np.abs(np.asarray(value) - expected).max() / np.abs(expected).max()


def results(model, positions=POSITIONS, cell=CELL):
    term = MACEForceTerm(model, NUMBERS)
    _, forces, virial = term.energy_forces_virial(positions, cell)
    atoms = term.per_atom_energies(positions, cell)
    return [np.array(value) / EV_TO_KJ_MOL_CODATA for value in (atoms, forces, virial)]


def check(model, record, head, limits, choice=None):
    """Compare the complete energy of every atom, the network part alone, forces and virial."""
    expected = evaluate(record, NUMBERS, POSITIONS, CELL, head, old_mask=choice == "mixed")
    atoms, forces, virial = results(model)
    config = model.config
    species = np.searchsorted(config.elements, NUMBERS)
    # Reference energies are large and would hide an error of the network.
    constant = np.array(config.reference_energies)[species] + config.shift
    assert largest(atoms, expected.atoms) < limits["energy"]
    assert largest(atoms - constant, expected.atoms - constant) < limits["energy"]
    assert largest(forces, expected.forces) < limits["derivative"]
    assert largest(virial, expected.virial) < limits["derivative"]
    return atoms


# Results


@pytest.mark.parametrize(("name", "choice"), MODELS)
def test_every_head_of_a_file_gives_the_results_of_the_reference(original, name, choice):
    path, record = original(name), random_record(CASES[name])
    energies = []
    for head in HEADS:
        model = MACEModel.load(path, head=head, readout_heads=choice, dtype=mx.float64)
        energies.append(check(model, record, head, EXACT, choice))
    # The heads differ in the readout, the references, the scale and the shift.
    assert largest(energies[0], energies[1]) > 1e-3


@pytest.mark.parametrize("head", HEADS)
def test_an_ambiguous_file_needs_a_choice_that_changes_the_results(original, head):
    path = original(AMBIGUOUS)
    with pytest.raises(ValueError, match="readout_heads='mixed' for 0.3.14, or readout_heads='sep"):
        MACEModel.load(path, head=head)
    with pytest.raises(ValueError, match="must be 'separate' or 'mixed', not 'both'"):
        MACEModel.load(path, head=head, readout_heads="both")
    separate, mixed = (
        results(MACEModel.load(path, head=head, readout_heads=choice, dtype=mx.float64))
        for choice in ("separate", "mixed")
    )
    for value, other in zip(separate, mixed, strict=True):
        assert largest(value, other) > 1e-3


@pytest.mark.parametrize("options", [{"old": True}, {"byteorder": "big"}, {"dtype": np.float32}])
def test_other_forms_of_the_file(original, options):
    path = original(**options)
    record = with_type(random_record(CASES["vector"]), options.get("dtype", np.float64))
    limits = ROUNDED if "dtype" in options else EXACT
    check(MACEModel.load(path, head="alpha", dtype=mx.float64), record, "alpha", limits)


def test_the_usual_type_is_fp32(original):
    path = original()
    model = MACEModel.load(path, head="alpha")
    assert {value.dtype for value in model.parameters.values()} == {mx.float32}
    exact = results(MACEModel.load(path, head="alpha", dtype=mx.float64))
    for value, expected in zip(results(model), exact, strict=True):
        assert largest(value, expected) < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize(("name", "choice"), MODELS)
def test_the_kernels_on_metal_agree_with_the_reference(original, name, choice, monkeypatch):
    path, record = original(name), random_record(CASES[name])
    expected = evaluate(record, NUMBERS, POSITIONS, CELL, "alpha", old_mask=choice == "mixed")
    kernels, limit = count_kernels(monkeypatch), mx.set_cache_limit(256 * 1024**2)
    try:
        # A bare choice of the device is not enough, because the tests pin the CPU.
        with metal_device(monkeypatch):
            model = MACEModel.load(path, head="alpha", readout_heads=choice)
            atoms, forces, virial = results(model)
    finally:
        mx.set_cache_limit(limit)
        mx.clear_cache()
    assert {"pair_contraction_density", "pair_contraction_harmonics"} <= set(kernels)
    assert largest(atoms, expected.atoms) < 1e-5
    assert largest(forces, expected.forces) < 1e-5
    assert largest(virial, expected.virial) < 1e-5


# The file


ISOLATED = """
import json, os, sys
import numpy as np
import mlx_atomistic.mace as mace, mlx.core as mx
import mlx_atomistic._mace_source, mlx_atomistic._module_archive
# Python runs the module of a codec on first use. The memory budget reads /proc/meminfo as ascii
# on Linux, and zipfile reads the names of members as cp437.
import encodings.ascii, encodings.cp437
mx.set_default_device(mx.cpu)
path, numbers, positions, cell = json.loads(sys.argv[1])
before, events = set(sys.modules), []

def watch(event, arguments):
    if event == "open" and isinstance(arguments[2], int):
        if arguments[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            events.append(str(arguments[0]))
    elif event.startswith(("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn",
                           "exec", "compile", "pickle.find_class", "os.mkdir", "os.rename")):
        events.append(f"{event} {arguments}")

sys.addaudithook(watch)
model = mace.MACEModel.load(path, head="alpha", dtype=mx.float64)
found = list(events)
added = sorted(set(sys.modules) - before)
_, forces, _ = mace.MACEForceTerm(model, np.array(numbers)).energy_forces_virial(
    np.array(positions), np.array(cell))
open(os.devnull, "w").close()  # The watcher has to notice this.
print(json.dumps([np.array(forces).tolist(), found, added, os.devnull in events]))
"""


def test_loading_reads_and_does_nothing_else(tmp_path):
    """Load from a read-only directory in a new process that reports every other action."""
    place, home = tmp_path / "read-only", tmp_path / "home"
    place.mkdir()
    home.mkdir()
    path, record = place / "network.model", random_record(CASES["vector"])
    path.write_bytes(archive(record))
    path.chmod(0o444)
    place.chmod(0o555)
    before = hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns
    try:
        job = json.dumps([str(path), NUMBERS.tolist(), POSITIONS.tolist(), CELL.tolist()])
        run = subprocess.run(
            [sys.executable, "-B", "-c", ISOLATED, job],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "HOME": str(home), "XDG_CACHE_HOME": str(home), "TMPDIR": str(home)},
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        place.chmod(0o755)
    forces, events, added, works = json.loads(run.stdout.splitlines()[-1])
    expected = evaluate(record, NUMBERS, POSITIONS, CELL, "alpha")
    assert largest(np.array(forces) / EV_TO_KJ_MOL_CODATA, expected.forces) < EXACT["derivative"]
    assert events == [] and works
    assert not {name.partition(".")[0] for name in added} & {"torch", "e3nn", "mace"}
    assert before == (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
    assert [item.name for item in place.iterdir()] == ["network.model"]
    assert list(home.rglob("*")) == []


def test_a_damaged_file_with_a_published_name_is_refused(original, monkeypatch):
    path = original(file="mace-mh-1.model")
    with pytest.raises(ValueError, match="mace-mh-1.model.*byte size"):
        MACEModel.load(path, head="alpha")
    size = path.stat().st_size
    monkeypatch.setattr(_module_archive, "KNOWN_RELEASES", {path.name: (size, "0" * 64)})
    with pytest.raises(ValueError, match="mace-mh-1.model.*SHA-256"):
        MACEModel.load(path, head="alpha")
    # A matching digest proves the origin and relaxes nothing.
    data = path.read_bytes().replace(b"ScaleShiftBlock", b"ScaleShiftBlork")
    path.write_bytes(data)
    known = {path.name: (len(data), hashlib.sha256(data).hexdigest())}
    monkeypatch.setattr(_module_archive, "KNOWN_RELEASES", known)
    with pytest.raises(ValueError):
        MACEModel.load(path, head="alpha")


@pytest.mark.parametrize("head", [None, "beta"])
def test_a_file_with_several_heads_needs_one_of_its_names(original, head):
    with pytest.raises(ValueError, match="omega, alpha"):
        MACEModel.load(original(), head=head)


def test_an_unsupported_network_is_refused_before_any_calculation(tmp_path):
    path = tmp_path / "network.model"
    path.write_bytes(archive(random_record(Settings(apply_cutoff=False))))
    with pytest.raises(ValueError, match="cutoff"):
        MACEModel.load(path)


# Identity


def test_the_description_names_the_file_and_the_head(original, tmp_path):
    path = original()
    model = MACEModel.load(path, head="alpha")
    source = model.describe()["source"]
    assert source["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (source["byte_size"], source["head"]) == (path.stat().st_size, "alpha")
    assert source["convention"].startswith("mace-torch")

    model.save(tmp_path / "package")
    again = MACEModel.load(tmp_path / "package", head="alpha")
    assert again.describe() == model.describe()
    for name, value in model.parameters.items():
        assert np.array_equal(np.array(again.parameters[name]), np.array(value))
    with pytest.raises(ValueError, match="omega"):
        MACEModel.load(tmp_path / "package", head="omega")


def test_the_description_names_the_choice_only_if_the_file_needs_one(original, tmp_path):
    usual = {"sha256", "byte_size", "head", "convention"}
    plain = MACEModel.load(original(), head="alpha")
    assert plain.describe()["source"].keys() == usual
    # Both choices mean the same for this file, so they leave no trace.
    for choice in ("separate", "mixed"):
        same = MACEModel.load(original(), head="alpha", readout_heads=choice)
        assert json.dumps(same.describe()) == json.dumps(plain.describe())
    plain.save(tmp_path / "plain")
    for choice in ("separate", "mixed", "both"):
        with pytest.raises(ValueError, match=f"not made with readout_heads='{choice}'"):
            MACEModel.load(tmp_path / "plain", readout_heads=choice)

    for choice, other in (("separate", "mixed"), ("mixed", "separate")):
        model = MACEModel.load(original(AMBIGUOUS), head="alpha", readout_heads=choice)
        source = model.describe()["source"]
        assert source.keys() == usual | {"readout_heads"} and source["readout_heads"] == choice
        model.save(tmp_path / choice)
        for given in (None, choice):
            again = MACEModel.load(tmp_path / choice, readout_heads=given)
            assert again.describe() == model.describe()
            for name, value in model.parameters.items():
                assert np.array_equal(np.array(again.parameters[name]), np.array(value))
        with pytest.raises(ValueError, match=f"not made with readout_heads='{other}'"):
            MACEModel.load(tmp_path / choice, head="alpha", readout_heads=other)


def test_a_model_from_settings_names_no_file(original, tmp_path):
    model = MACEModel.load(original(), head="alpha")
    own = MACEModel(model.config)
    assert own.source is None and "source" not in own.describe()
    own.save(tmp_path / "package")
    with pytest.raises(ValueError, match="alpha"):
        MACEModel.load(tmp_path / "package", head="alpha")
    wrong = ({"byte_size": "1"}, {"readout_heads": "both"}, {"readout_heads": None}, {"more": "1"})
    for source in ({"head": "alpha"}, *({**model.source, **change} for change in wrong)):
        with pytest.raises(ValueError, match="source"):
            MACEModel(model.config, parameters=model.parameters, source=source)
    with pytest.raises(ValueError, match="source"):
        MACEModel(model.config, source=model.source)


@pytest.fixture
def frames():
    rng = np.random.default_rng(4)
    return [
        LabeledFrame(
            NUMBERS,
            POSITIONS + rng.normal(0, 0.05, POSITIONS.shape),
            energy=-9.0,
            forces=rng.normal(size=POSITIONS.shape),
            group="run",
            cell=CELL,
        )
        for _ in range(4)
    ]


def test_training_continues_only_with_the_same_file_and_head(original, frames, tmp_path):
    path, checkpoint = original(), tmp_path / "run.safetensors"
    config = PotentialTrainingConfig(epochs=2, batch_size=2, seed=1)
    first = MACEModel.load(path, head="alpha")
    start = {name: np.array(value) for name, value in first.parameters.items()}
    trained = train_potential(first, frames, config=config, checkpoint=checkpoint).model
    assert trained.source == MACEModel.load(path, head="alpha").source
    changed = [
        n for n, v in trained.parameters.items() if not np.array_equal(np.array(v), start[n])
    ]
    assert len(changed) == len(start)

    # The same weights under another name, so that only the description can tell them apart.
    other = MACEModel.load(path, head="alpha")
    other.source = {**other.source, "head": "omega"}
    with pytest.raises(ValueError, match="checkpoint"):
        train_potential(other, frames, config=config, checkpoint=checkpoint)
    same = MACEModel.load(path, head="alpha")
    assert train_potential(same, frames, config=config, checkpoint=checkpoint).finished


@pytest.mark.parametrize("choice", ["separate", "mixed"])
def test_training_continues_only_with_the_same_choice(original, frames, tmp_path, choice):
    path, checkpoint = original(AMBIGUOUS), tmp_path / "run.safetensors"
    other = {"separate": "mixed", "mixed": "separate"}[choice]
    config = PotentialTrainingConfig(epochs=2, batch_size=2, seed=1)

    def load(readout_heads):
        return MACEModel.load(path, head="alpha", readout_heads=readout_heads)

    start = {name: np.array(value) for name, value in load(choice).parameters.items()}
    trained = train_potential(load(choice), frames, config=config, checkpoint=checkpoint).model
    assert trained.source["readout_heads"] == choice
    # The mask of upstream leaves weights without a gradient. Here they are zero and stay zero.
    masked = ["readouts.2.1.weight", "readouts.2.1.bias", "readouts.2.2.weight"]
    for name, value in trained.parameters.items():
        value, zero = np.array(value), start[name] == 0
        assert zero.any() == (choice == "mixed" and name in masked), name
        assert not value[zero].any() and np.all(value[~zero] != start[name][~zero]), name

    # One model follows the other rule. The other one has the same weights and only says so.
    renamed = load(choice)
    renamed.source = {**renamed.source, "readout_heads": other}
    for model in (load(other), renamed):
        with pytest.raises(ValueError, match="checkpoint.*model.source"):
            train_potential(model, frames, config=config, checkpoint=checkpoint)
    assert train_potential(load(choice), frames, config=config, checkpoint=checkpoint).finished


# Elements of a published head


LACKS_CARBON = dataclasses.replace(
    CASES["scalar"], references=((-1.0, -2.0, -3.0), (-4.0, 0, -6.0))
)


@pytest.fixture
def release(tmp_path, monkeypatch):
    """Write a file whose head ``alpha`` lacks carbon, and list it like a published one."""
    path = tmp_path / "network.model"
    path.write_bytes(archive(random_record(LACKS_CARBON)))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    table = {(digest, "alpha"): frozenset({1, 8})}
    monkeypatch.setattr(_module_archive, "RELEASE_ELEMENTS", table)
    return path


def with_references(model, energies, source):
    settings = dataclasses.replace(model.config, reference_energies=energies)
    return MACEModel(settings, parameters=model.parameters, source=source)


def test_a_published_head_refuses_the_elements_that_it_lacks(release, tmp_path):
    model = MACEModel.load(release, head="alpha")
    model.save(tmp_path / "package")
    for given in (model, MACEModel.load(tmp_path / "package")):
        for numbers in ([6], NUMBERS):
            with pytest.raises(ValueError, match=r"'alpha' has no reference energy .* \[6\]"):
                MACEForceTerm(given, numbers)
        MACEForceTerm(given, [8, 1, 1])
    MACEForceTerm(MACEModel.load(release, head="omega"), NUMBERS)


def test_the_table_names_two_heads_of_mace_mh_1():
    """`test_mace_mh1.py` compares the elements with the file, which most runs do not have."""
    digest = _module_archive.KNOWN_RELEASES["mace-mh-1.model"][1]
    spice, omol = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}, set(range(1, 84)) - {10}
    table = dict(_module_archive.RELEASE_ELEMENTS)
    assert table == {(digest, "spice_wB97M"): spice, (digest, "omol"): omol}


def test_the_elements_of_a_published_head_follow_its_source_alone(release):
    model = MACEModel.load(release, head="alpha")
    MACEForceTerm(with_references(model, (0.0, 0.0, 0.0), model.source), [8, 1, 1])
    extended = (-4.0, -5.0, -6.0)
    with pytest.raises(ValueError, match="reference energy"):
        MACEForceTerm(with_references(model, extended, model.source), NUMBERS)
    MACEForceTerm(with_references(model, extended, None), NUMBERS)


def test_other_files_keep_all_their_elements(release):
    """A reference energy of zero is valid there."""
    listed = MACEModel.load(release, head="alpha")
    release.write_bytes(archive(random_record(LACKS_CARBON), old=True))
    model = MACEModel.load(release, head="alpha")
    assert model.config == listed.config and model.source["sha256"] != listed.source["sha256"]
    MACEForceTerm(model, NUMBERS)


def test_training_accepts_elements_that_a_published_head_lacks(release, frames):
    model = MACEModel.load(release, head="alpha")
    config = PotentialTrainingConfig(epochs=1, batch_size=2)
    # Training in place keeps the source, and so the elements.
    with pytest.raises(ValueError, match="reference energy"):
        MACEForceTerm(train_potential(model, frames, config=config).model, NUMBERS)
    extended = with_references(model, (-4.0, -5.0, -6.0), None)
    MACEForceTerm(train_potential(extended, frames, config=config).model, NUMBERS)


def run_md(term):
    """Return the state after two steps."""
    simulation = Simulation(
        POSITIONS,
        np.zeros_like(POSITIONS),
        masses=np.array([16.0, 1.0, 12.0, 1.0, 16.0]),
        force_terms=term,
        dt=1e-5,
    )
    simulation.run(2)
    return simulation.checkpoint()


@pytest.mark.parametrize(("choice", "other"), [("separate", "mixed"), ("mixed", "separate")])
def test_an_md_state_continues_only_with_the_same_choice(original, choice, other):
    path = original(AMBIGUOUS)

    def term(rule, **changes):
        model = MACEModel.load(path, head="alpha", readout_heads=rule)
        model.source = {**model.source, **changes}
        return MACEForceTerm(model, NUMBERS)

    stored = run_md(term(choice))
    assert Simulation.from_checkpoint(stored, force_terms=term(choice)).step == 2
    for wrong in (term(other), term(choice, readout_heads=other)):
        with pytest.raises(ValueError, match="do not match"):
            Simulation.from_checkpoint(stored, force_terms=wrong)


def test_an_md_state_continues_only_with_the_same_file_and_head(original):
    path = original()

    def term(head="alpha", **changes):
        model = MACEModel.load(path, head=head)
        if changes:
            model.source = {**model.source, **changes}
        return MACEForceTerm(model, NUMBERS)

    stored = run_md(term())
    assert Simulation.from_checkpoint(stored, force_terms=term()).step == 2
    for other in (term("omega"), term(sha256="0" * 64), term(head="alpha", convention="other")):
        with pytest.raises(ValueError, match="do not match"):
            Simulation.from_checkpoint(stored, force_terms=other)
