"""Checks of the importer for stored MACE models.

The reference is the NumPy evaluation of the stored form in `tests.helpers.mace_source_form`. All
weights are random, so these tests prove equations and conventions, not a published model.
"""

import copy
import dataclasses
import math

import numpy as np
import pytest

from mlx_atomistic import _mace_source, mace
from mlx_atomistic._mace_source import read_mace
from mlx_atomistic._module_archive import read_module_archive
from mlx_atomistic._module_record import ModuleRecord, Named
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA
from tests.helpers import mace_interface as interface
from tests.helpers import mace_source_form as source
from tests.helpers.mace_source_form import Settings, evaluate, random_record
from tests.helpers.module_archive_writer import module_archive

mx = pytest.importorskip("mlx.core")

# All limits were set before the first run. They are relative to the largest value.
LIMITS = {
    "anchor": 1e-9,
    "basis": 1e-12,
    "energy": 1e-11,
    "derivative": 1e-10,
    "rounded_table": 1e-6,
    "control": 1e-6,
    "constant": 1e-12,
    "recorded_energy": 1e-9,  # eV. Upstream allows 1e-6 between machines.
    "recorded_force": 1e-8,  # eV/Angstrom
    "recorded_stress": 1e-10,  # eV/Angstrom^3
}

NONLINEAR = "RealAgnosticResidualNonLinearInteractionBlock"
RESIDUAL = "RealAgnosticResidualInteractionBlock"
CASES = {
    "scalar": Settings(hidden="4x0e", l_max=3, correlation=3),
    "scalar, reduced tables": Settings(
        kind="MACE",
        hidden="4x0e",
        l_max=3,
        correlation=3,
        reduced=True,
        first=RESIDUAL,
        agnesi=True,
    ),
    "scalar, two heads": Settings(hidden="4x0e", heads=("first", "second"), one_product=True),
    "vector": Settings(l_max=3, correlation=3, agnesi=True),
    "vector, two heads": Settings(heads=("first", "second"), one_product=True, reduced=True),
    "vector, one density": Settings(correlation=1, layers=3),
    "tensor": Settings(hidden="3x0e+3x1o+3x2e", l_max=3, correlation=3, layers=3, first=RESIDUAL),
    "tensor, reduced tables": Settings(hidden="3x0e+3x1o+3x2e", correlation=3, reduced=True),
    # The options of MACE-MH-1 with few channels.
    "nonlinear": Settings(
        edge="3x0e+3x1o",
        edge_first=True,
        l_max=3,
        correlation=3,
        first=NONLINEAR,
        later=NONLINEAR,
        one_product=True,
        repulsion=True,
        agnesi=True,
        heads=("first", "second"),
        old_gate=True,
    ),
    "nonlinear, tensor": Settings(
        hidden="3x0e+3x1o+3x2e",
        edge="5x0e+5x1o+5x2e",
        first=NONLINEAR,
        later=NONLINEAR,
        layers=3,
        radial=(7,),
        reduced=True,
        heads=("first", "second"),
        readout="NonLinearBiasReadoutBlock",
    ),
    "nonlinear, scalar": Settings(
        kind="MACE",
        hidden="4x0e",
        l_max=1,
        correlation=3,
        first=NONLINEAR,
        later=NONLINEAR,
        repulsion=True,
    ),
    "nonlinear, one layer": Settings(layers=1, first=NONLINEAR, later=NONLINEAR, one_product=True),
    "edge channels": Settings(edge="2x0e+2x1o", edge_first=True, l_max=3),
    "edge channels, not in the first layer": Settings(
        edge="6x0e+6x1o", l_max=1, layers=3, first=RESIDUAL
    ),
    "repulsion": Settings(repulsion=True, heads=("first", "second"), agnesi=True),
    "repulsion, no scale": Settings(kind="MACE", repulsion=True, cutoff_power=6),
    "readout with a bias": Settings(
        heads=("first", "second", "third"), readout="NonLinearBiasReadoutBlock"
    ),
    "one layer": Settings(layers=1, heads=("first", "second"), correlation=3),
}

NUMBERS = np.array([8, 1, 6, 1, 8])
POSITIONS = np.array(
    [[0.1, 0.0, 0.2], [1.1, 0.3, -0.1], [-0.5, 1.2, 0.4], [0.7, -0.9, 1.3], [1.9, 1.5, 1.1]]
)
CELL = np.array([[4.4, 0.0, 0.0], [0.9, 4.1, 0.0], [-0.5, 0.7, 4.7]])


def choices(settings):
    """Return every value of ``readout_heads`` that gives another model with random weights."""
    both = len(settings.heads) > 1 and settings.readout == "NonLinearBiasReadoutBlock"
    return ("separate", "mixed") if both else (None,)


EVERY_HEAD = [(n, h, c) for n, s in CASES.items() for h in s.heads for c in choices(s)]


def relative(value, expected):
    return np.abs(value - expected).max() / np.abs(expected).max()


def convert(record, head=None, readout_heads=None):
    """Return the settings that differ from the documented defaults, and the parameters."""
    stored, _, _ = _mace_source._read(record, head, readout_heads)
    parameters, _, _ = _mace_source._convert(stored)
    return stored.settings, parameters


def documented_network(settings, parameters, numbers=NUMBERS, positions=POSITIONS, cell=CELL):
    """Evaluate the documented network with the same pairs as the reference."""
    positions, cell = np.array(positions, float), np.array(cell, float)
    sender, receiver, shifts = source._edges(positions, cell, settings["cutoff"])
    edges = receiver, sender, -shifts

    def energies(positions, cell):
        return interface.atom_energies(settings, parameters, numbers, positions, edges, cell)

    return energies(positions + 0j, cell).real, *source.derivatives(energies, positions, cell)


def network(result, numbers=NUMBERS, positions=POSITIONS, cell=CELL):
    """Evaluate the network of this package in FP64 on the CPU, in eV and Angstrom."""
    model = mace.MACEModel(result.config, parameters=result.parameters, dtype=mx.float64)
    term = mace.MACEForceTerm(model, numbers)
    positions, cell = np.array(positions, float), None if cell is None else np.array(cell, float)
    _, forces, virial = term.energy_forces_virial(positions, cell)
    values = term.per_atom_energies(positions, cell), np.array(forces), np.array(virial)
    return [value / EV_TO_KJ_MOL_CODATA for value in values]


def network_part(settings, atoms):
    """Remove reference energies and shift, which would hide an error of the network."""
    species = [settings["elements"].index(number) for number in NUMBERS]
    return atoms - np.array(settings["reference_energies"])[species] - settings["shift"]


# The interface


def test_the_documented_couplings_have_the_documented_values():
    limit = LIMITS["anchor"]
    couplings = {
        (1, 1, 2): {(1, 1, 2): 0.632455532, (0, 0, 2): -0.316227766},
        (2, 1, 1): {(2, 1, 1): 0.816496581, (4, 0, 0): -0.707106781},
    }
    for degrees, entries in couplings.items():
        tensor = interface.projection(*degrees)
        for place, value in entries.items():
            assert abs(tensor[place] - value) < limit
    unit = np.array([0.36, 0.48, 0.8])
    density = interface.harmonics(unit, 3)[None, :, None]
    products = interface.Products(3, 3, 2)
    rows, start, factors = products(density)[0, :, 0], 0, []
    for degree in products.degrees:
        values, direction = (
            rows[start : start + 2 * degree + 1],
            density[0, interface.block(degree), 0],
        )
        start += 2 * degree + 1
        factors.append(values @ direction / (direction @ direction))
        assert np.abs(values - factors[-1] * direction).max() < limit
    assert [np.sum(products.degrees == degree) for degree in range(3)] == [13, 16, 20]
    assert np.allclose(factors[:5], [1, 1, math.sqrt(3), math.sqrt(5), math.sqrt(7)], atol=limit)
    assert abs(factors[12] - 3.055050463) < limit
    assert abs(factors[28] - 2.366431913) < limit
    assert abs(factors[48] - 1.632993162) < limit


def test_the_documented_products_are_those_of_the_network():
    density = np.random.default_rng(0).normal(size=(4, 16, 3))
    for highest in range(3):
        ours = mace._Products(3, 3, highest)
        documented = interface.Products(3, 3, highest)
        assert np.array_equal(np.asarray(ours.degrees), documented.degrees)
        assert np.array_equal(np.asarray(ours.orders), documented.orders)
        values = np.array(ours(mx.array(density, dtype=mx.float64)))
        assert relative(values, documented(density)) < LIMITS["energy"]


def test_the_change_of_basis_joins_the_two_harmonics():
    change = _mace_source.basis_change(3)
    assert np.abs(change @ change.T - np.eye(16)).max() < LIMITS["basis"]
    for unit in source.random_turns(3, 2)[0]:
        # The stored model has the direction from the neighbor to the atom.
        theirs = np.concatenate([source.harmonics(-unit, degree) for degree in range(4)])
        assert np.abs(change @ interface.harmonics(unit, 3) - theirs).max() < LIMITS["basis"]


# The mapping


@pytest.mark.parametrize(("name", "head", "choice"), EVERY_HEAD)
def test_the_documented_network_reproduces_the_stored_model(name, head, choice):
    """Compare forces, virial and the complete energy of each atom."""
    record = random_record(CASES[name])
    head = head if len(CASES[name].heads) > 1 else None
    expected = evaluate(record, NUMBERS, POSITIONS, CELL, head, old_mask=choice == "mixed")
    settings, parameters = convert(record, head, choice)
    atoms, forces, virial = documented_network(settings, parameters)
    ours, theirs = (network_part(settings, values) for values in (atoms, expected.atoms))
    assert relative(ours, theirs) < LIMITS["energy"]
    assert relative(atoms, expected.atoms) < LIMITS["energy"]
    assert relative(forces, expected.forces) < LIMITS["derivative"]
    assert relative(virial, expected.virial) < LIMITS["derivative"]


@pytest.mark.parametrize(("name", "head", "choice"), EVERY_HEAD)
def test_the_network_reproduces_the_stored_model(name, head, choice):
    record = random_record(CASES[name])
    result = read_mace(record, head=head, readout_heads=choice)
    assert (result.head, result.readout_heads) == (head, choice)
    atoms, forces, virial = network(result)
    expected = evaluate(record, NUMBERS, POSITIONS, CELL, head, old_mask=choice == "mixed")
    settings = result.config.to_dict()
    ours, theirs = (network_part(settings, values) for values in (atoms, expected.atoms))
    assert relative(ours, theirs) < LIMITS["energy"]
    assert relative(forces, expected.forces) < LIMITS["derivative"]
    assert relative(virial, expected.virial) < LIMITS["derivative"]


@pytest.mark.parametrize("name", source.RECORDED)
@pytest.mark.parametrize("which", ["documented network", "network"])
def test_the_converted_model_has_the_energies_that_upstream_recorded(which, name):
    """Compare with numbers that upstream itself has produced. No reference is in between."""
    result, case = read_mace(source.tiny_record()), source.RECORDED[name]
    structure = case["numbers"], case["positions"], case.get("cell")
    if which == "network":
        atoms, forces, virial = network(result, *structure)
    else:
        settings, parameters = convert(source.tiny_record())
        cell = np.zeros((3, 3)) if structure[2] is None else structure[2]
        atoms, forces, virial = documented_network(settings, parameters, *structure[:2], cell)
    assert np.abs(atoms - case["energies"]).max() < LIMITS["recorded_energy"]
    assert np.abs(forces - case["forces"]).max() < LIMITS["recorded_force"]
    if "stress" in case:
        stress = -virial / np.linalg.det(case["cell"])
        assert np.abs(stress - case["stress"]).max() < LIMITS["recorded_stress"]


def test_the_constant_of_the_gate():
    points, weights = np.polynomial.hermite_e.hermegauss(80)
    second = np.sum(weights / (1 + np.exp(-points)) ** 2) / math.sqrt(2 * math.pi)
    for value in (mace._GATE_SCALE, interface.GATE_SCALE):
        assert abs(value - second**-0.5) < LIMITS["constant"]


def test_wrong_readings_of_the_new_parts_change_the_energy():
    """Each control undoes one step of the conversion."""
    settings, parameters = convert(random_record(CASES["nonlinear"]), "second")

    def energies(parameters, **changes):
        atoms, _, _ = documented_network({**settings, **changes}, parameters)
        return network_part(settings, atoms)

    expected = energies(parameters)
    functions, elements = settings["bessel_functions"], len(settings["elements"])
    exchange = np.r_[: functions + 2 * elements]
    exchange[functions:] = np.roll(exchange[functions:], elements)
    wrong = {
        "sender and receiver": {"layers.1.radial.0.weight": lambda w: w[:, exchange]},
        "order of the gates": {"layers.1.gate.weight": lambda w: w[::-1]},
        "order of the paths in a gate": {"layers.1.gate.weight": lambda w: w[:, ::-1]},
        "factor of the gate": {"layers.0.remix.weight": lambda w: w * [[[1]], *[[[1.001]]] * 3]},
        "part of the atom itself": {"layers.1.own.weight": lambda w: 0 * w},
        "parts of the divisor": {"layers.0.divisor.weight": lambda w: w[::-1]},
    }
    for changes in wrong.values():
        changed = parameters | {name: change(parameters[name]) for name, change in changes.items()}
        assert relative(energies(changed), expected) > LIMITS["control"]
    # The repulsion has the scale of the head in this class and none in the other one.
    assert settings["repulsion_scale"] == settings["scale"] != 1
    assert relative(energies(parameters, repulsion_scale=1.0), expected) > LIMITS["control"]


@pytest.mark.parametrize("name", ["vector", "nonlinear"])
def test_a_single_precision_file_has_the_rounding_of_replaced_numbers_only(name):
    """Separate the rounding of the file from an error of the mapping.

    Exact numbers replace the coupling tables and the constants of the file. With exact values in
    these places the file and our network agree, although all weights are still rounded.
    """
    record, head = random_record(CASES[name]), CASES[name].heads[-1]
    single = source.with_type(record, np.float32)
    _, _, uses = _mace_source._read(single, head)
    exact = copy.deepcopy(single)
    for use in uses:
        if use.use == "constant" or ".U_matrix_" in use.path:
            path, _, name = use.path.rpartition(".")
            source.find(exact, path).tensors[name] = source.find(record, path).tensors[name]
    errors = []
    for stored in (exact, single):
        settings, parameters = convert(stored, head)
        atoms, _, _ = documented_network(settings, parameters)
        expected = evaluate(stored, NUMBERS, POSITIONS, CELL, head).atoms
        errors.append(relative(*(network_part(settings, v) for v in (atoms, expected))))
    assert errors[0] < LIMITS["energy"]
    assert LIMITS["energy"] < errors[1] < LIMITS["rounded_table"]


# Heads


def test_the_mask_of_the_heads_decides_what_can_be_left_out():
    """Without the mask, the hidden channels of the other head matter and have to stay."""
    masked = random_record(CASES["vector, two heads"])
    open_model = copy.deepcopy(masked)
    source.find(open_model, "readouts.1").attributes["num_heads"] = 1
    width = CASES["vector, two heads"].readout_width
    results = {}
    for record, expected_width in ((masked, width), (open_model, 2 * width)):
        settings, parameters = convert(record, "second")
        assert settings["readout_width"] == expected_width
        expected = evaluate(record, NUMBERS, POSITIONS, CELL, "second").atoms
        atoms, _, _ = documented_network(settings, parameters)
        assert relative(atoms, expected) < LIMITS["energy"]
        results[expected_width] = atoms
    assert relative(results[width], results[2 * width]) > LIMITS["control"]


# The readout with a bias has six hidden channels for each of three heads, one head after the other.
# Each case starts from a model without weights between heads, gives one weight from channel 0 of
# the first head to channel 7 of the second head, and sets other weights on its path to zero.
PATHS = {
    "no weight": ({}, ()),
    "one weight": ({"linear_mid": (0, 7, 1.5)}, ("second",)),
    "one weight, channel without input": (
        {"linear_mid": (0, 7, 1.5), "linear_1": (slice(None), 0, 0.0)},
        (),
    ),
    "one weight, channel without output": (
        {"linear_mid": (0, 7, 1.5), "linear_2": (7, 1, 0.0)},
        (),
    ),
    "one weight, channel without output for another head": (
        {"linear_mid": (0, 7, 1.5), "linear_2": (7, 0, 0.0)},
        ("second",),
    ),
}


def without_weights_between_heads(record, settings):
    """Return a copy in which the second hidden layer of the last readout keeps heads apart."""
    record, width = copy.deepcopy(record), settings.readout_width
    middle = source.find(record, "readouts.1.linear_mid").tensors
    inside = np.kron(np.eye(len(settings.heads)), np.ones((width, width)))
    middle["weight"] = middle["weight"] * inside.ravel()
    return record


@pytest.mark.parametrize("name", PATHS)
def test_a_choice_is_needed_only_where_versions_of_upstream_differ(name):
    """The reference follows both versions and says for which heads a weight matters.

    For the first head the weight leaves its channels, and for the third one it joins two others.
    """
    settings = CASES["readout with a bias"]
    (changes, affected), total = PATHS[name], settings.readout_width * len(settings.heads)
    record = without_weights_between_heads(random_record(settings), settings)
    for layer, (inputs, outputs, value) in changes.items():
        tensors = source.find(record, f"readouts.1.{layer}").tensors
        columns = len(settings.heads) if layer == "linear_2" else total
        matrix = tensors["weight"].reshape(-1, columns).copy()
        matrix[inputs, outputs] = value
        tensors["weight"] = matrix.ravel()
    for head in settings.heads:
        older, later = (
            evaluate(record, NUMBERS, POSITIONS, CELL, head, old_mask=old).parts["network"]
            for old in (True, False)
        )
        if head in affected:
            assert relative(older, later) > LIMITS["control"]
            with pytest.raises(ValueError, match=f"two possible energies for head {head}"):
                read_mace(record, head=head)
        else:
            assert relative(older, later) < LIMITS["energy"]
            assert read_mace(record, head=head).readout_heads is None


def test_an_ambiguous_model_is_refused_before_a_calculation(monkeypatch):
    record = random_record(CASES["readout with a bias"])
    monkeypatch.setattr(_mace_source, "_convert", lambda stored: pytest.fail("calculated"))
    message = "(?s)readouts.1: .*0.3.14 uses.*0.3.15 and later mask.*'mixed' for.*'separate' for"
    with pytest.raises(ValueError, match=message):
        read_mace(record, head="second")
    for value in ("0.3.14", "Mixed", "", False):
        with pytest.raises(ValueError, match="must be 'separate' or 'mixed'"):
            read_mace(record, head="second", readout_heads=value)


@pytest.mark.parametrize("case", ["one head", "zero weights", "no bias", "linear", "no mask"])
def test_the_choice_changes_nothing_where_all_versions_agree(case):
    biased = CASES["readout with a bias"]
    if case == "one head":
        record = random_record(dataclasses.replace(biased, heads=("second",)))
    elif case == "zero weights":
        record = without_weights_between_heads(random_record(biased), biased)
    elif case == "no mask":
        # Without this setting no version masks anything.
        record = edit(random_record(biased), "readouts.1", num_heads=1)
    else:
        record = random_record(CASES["vector, two heads" if case == "no bias" else "one layer"])
    plain = read_mace(record, head="second")
    assert plain.readout_heads is None
    for choice in ("separate", "mixed"):
        result = read_mace(record, head="second", readout_heads=choice)
        assert result.config == plain.config and result.readout_heads is None
        assert result.tensors == plain.tensors and result.notes == plain.notes
        for name, value in plain.parameters.items():
            assert np.array_equal(result.parameters[name], value)
    with pytest.raises(ValueError, match="must be 'separate' or 'mixed'"):
        read_mace(record, head="second", readout_heads="both")


@pytest.mark.parametrize("head", [None, "third"])
def test_a_model_with_several_heads_needs_a_known_name(head):
    with pytest.raises(ValueError, match="first, second"):
        read_mace(random_record(CASES["scalar, two heads"]), head=head)


def test_a_model_with_one_head_refuses_another_name():
    record = random_record(CASES["scalar"])
    with pytest.raises(ValueError, match="Default"):
        read_mace(record, head="other")


# The use of every tensor


@pytest.mark.parametrize(
    "name",
    ["scalar, two heads", "scalar, reduced tables", "nonlinear", "nonlinear, tensor", "one layer"],
)
def test_every_tensor_is_listed_once_with_its_type(name):
    record = source.with_type(random_record(CASES[name]), np.float32)
    result = read_mace(record, head=CASES[name].heads[-1], readout_heads=choices(CASES[name])[-1])
    stored = record.all_tensors()
    assert sorted(use.path for use in result.tensors) == sorted(stored)
    for use in result.tensors:
        assert (use.dtype, use.shape) == (stored[use.path].dtype.name, stored[use.path].shape)
        assert use.use in ("used", "constant")
    notes = {use.path: use.note for use in result.tensors}
    if len(CASES[name].heads) > 1:
        last = "readouts.0.linear" if CASES[name].layers == 1 else "readouts.1.linear"
        readouts = [path for path in notes if path.startswith(last) and path.endswith("weight")]
        for path in ("atomic_energies_fn.atomic_energies", *readouts):
            assert "second" in notes[path]
    assert 0 < result.table_error < LIMITS["rounded_table"]
    assert 0 < max(use.deviation for use in result.tensors) < LIMITS["rounded_table"]
    assert "float32" in result.notes[0]
    shown = any("confirm the signs" in note for note in result.notes)
    assert shown is not CASES[name].reduced


@pytest.mark.parametrize("old_gate", [False, True])
@pytest.mark.parametrize(
    "name", ["nonlinear", "edge channels", "repulsion", "readout with a bias", "one layer"]
)
def test_the_bytes_of_a_file_give_the_same_model(name, old_gate, tmp_path):
    """The reader gives read-only records and leaves out code, unlike the generator."""
    settings = dataclasses.replace(CASES[name], old_gate=old_gate)
    record, head = random_record(settings), settings.heads[-1]
    path = tmp_path / "network.model"
    path.write_bytes(module_archive(record, code=[b"compiled"]))
    found, expected = (
        read_mace(root, head=head, readout_heads=choices(settings)[-1])
        for root in (read_module_archive(path).root, record)
    )
    assert vars(found.config) == vars(expected.config)
    assert found.tensors == expected.tensors and found.notes == expected.notes
    assert found.parameters.keys() == expected.parameters.keys()
    for key, value in expected.parameters.items():
        assert np.array_equal(found.parameters[key], value)


def test_leftovers_of_older_versions_are_listed_as_unused():
    """``mace/tools/checkpoint.py`` names these tensors of older ZBL modules."""
    record = random_record(CASES["repulsion"])
    block = source.find(record, "pair_repulsion_fn")
    cutoff = {"p": np.array(5, np.int32), "r_max": np.array(3.5)}
    block.tensors["r_max"] = np.array(3.5)
    block.children["cutoff"] = ModuleRecord("mace.modules.radial.PolynomialCutoff", {}, cutoff, {})
    result = read_mace(record, head="first")
    unused = {use.path: use.note for use in result.tensors if use.use == "unused"}
    names = {"r_max", "cutoff.p", "cutoff.r_max"}
    assert set(unused) == {f"pair_repulsion_fn.{name}" for name in names}
    assert all("covalent radii" in note for note in unused.values())


def test_a_mask_with_other_contents_is_listed_and_changes_nothing():
    """MACE-MH-1 has such masks. e3nn stores a mask with each map and never reads it."""
    record = random_record(CASES["nonlinear"])
    expected = read_mace(record, head="first")
    path = "interactions.0.linear_res"
    mask = source.find(record, path).tensors["output_mask"]
    assert set(mask) == {0.0, 1.0}
    found = read_mace(edit(record, path, output_mask=np.ones_like(mask)), head="first")
    unused = [use for use in found.tensors if use.use == "unused"]
    assert [use.path for use in unused] == [f"{path}.output_mask"]
    assert "no evaluation of upstream reads it" in unused[0].note
    for name, value in expected.parameters.items():
        assert np.array_equal(found.parameters[name], value)
    for wrong, message in ((mask + 0.5, "other than 0 and 1"), (mask[1:], "shape")):
        with pytest.raises(ValueError, match=message):
            read_mace(edit(record, path, output_mask=wrong), head="first")


def test_settings_that_an_older_file_lacks_follow_from_its_blocks():
    """The published MACE-MH-1 is such a file, see ``mace/tools/scripts_utils.py``."""
    old, missing = CASES["nonlinear"], ("use_edge_irreps_first", "keep_last_layer_irreps")
    for first, edges in ((True, (3, 3)), (False, (4, 3))):
        record = random_record(dataclasses.replace(old, edge_first=first))
        assert not set(missing) & set(record.attributes)
        result = read_mace(record, head="first")
        assert result.config.edge_channels == edges
        assert any(all(name in note for name in missing) for note in result.notes)
    new = read_mace(random_record(dataclasses.replace(old, old_gate=False)), head="first")
    assert not any("does not store" in note for note in new.notes)

    # The blocks also show edge channels that neither the model nor the block names.
    for path, name in (("", "edge_irreps"), ("interactions.0", "edge_irreps")):
        record = edit(random_record(CASES["edge channels"]), path, **{name: None})
        if path:
            assert read_mace(record).config.edge_channels == (2, 2)
        else:
            with pytest.raises(ValueError, match="does not fit the edge channels"):
                read_mace(record)


# Refusals


def edit(record, path, **changes):
    """Return a copy with other attributes or tensors in one module. None removes an entry."""
    record = copy.deepcopy(record)
    module = source.find(record, path)
    for name, value in changes.items():
        places = (module.tensors, module.attributes, module.children)
        place = next((p for p in places if name in p), None)
        if place is None:
            place = module.tensors if isinstance(value, np.ndarray) else module.attributes
        value = value(place[name]) if callable(value) else value
        if value is None:
            del place[name]
        else:
            place[name] = value
    return record


UNSUPPORTED = {
    "for nonlinear blocks only": Settings(apply_cutoff=False),
    "jumps at the cutoff": Settings(first=NONLINEAR, later=NONLINEAR, apply_cutoff=True),
    "Residual.* is not supported in this place": Settings(later=NONLINEAR, apply_cutoff=True),
    "InteractionBlock is not supported in this place": Settings(first=NONLINEAR),
    "the same number for each degree": Settings(edge="2x0e+3x1o"),
    "for each degree of the features 4x0e.4x1o": Settings(edge="2x0e"),
    "same number of 0e, 1o and 2e": Settings(hidden="4x0e+4x1e"),
}


@pytest.mark.parametrize("message", UNSUPPORTED)
def test_unsupported_models_are_refused_before_a_calculation(message, monkeypatch):
    settings = UNSUPPORTED[message]
    if "1e" in settings.hidden:
        record = edit(random_record(Settings()), "products.0.linear", irreps_out=settings.hidden)
    else:
        record = random_record(settings)
    monkeypatch.setattr(_mace_source, "_convert", lambda stored: pytest.fail("calculated"))
    with pytest.raises(ValueError, match=message):
        read_mace(record)


CHANGED = [
    ("", {"kind": "mace.modules.extensions.PolarMACE"}, "PolarMACE is not supported"),
    ("", {"use_so3": True}, "use_so3"),
    ("", {"new_setting": 3}, "new_setting"),
    ("", {"joint_embedding": ModuleRecord("x", {}, {}, {})}, "charge or spin"),
    ("", {"other": ModuleRecord("x", {}, {}, {})}, "other"),
    ("interactions.0", {"gamma": np.ones(2)}, "interactions.0.gamma"),
    ("interactions.0", {"avg_num_neighbors": np.array(3.0)}, "mean numbers of neighbors"),
    ("interactions.0", {"cueq_config": "enabled"}, "cueq_config"),
    ("interactions.0.linear", {"weight": None}, "weight is missing"),
    ("interactions.0.linear", {"weight": lambda w: w[1:]}, "shape"),
    ("interactions.0.linear", {"weight": lambda w: w * np.nan}, "not finite"),
    ("interactions.0.linear", {"irreps_in": "4x0e"}, "irreps_in"),
    ("interactions.0.linear", {"instructions": lambda i: i[::-1]}, "order or the factors"),
    ("interactions.0.conv_tp_weights.layer0.act", {"f": Named("torch.tanh")}, "torch.tanh"),
    ("interactions.0.conv_tp_weights.layer0.act", {"cst": 1.0}, "is no normalization"),
    ("radial_embedding.bessel_fn", {"bessel_weights": lambda w: w * 1.001}, "constant"),
    ("radial_embedding.bessel_fn", {"kind": "mace.modules.radial.GaussianBasis"}, "GaussianBasis"),
    ("spherical_harmonics", {"normalization": "integral"}, "normalization"),
    ("scale_shift", {"scale": np.ones(3)}, "one value for each head"),
    ("products.0", {"use_sc": None}, "use_sc is missing"),
]


BLOCK, GATE = "interactions.1", "interactions.1.equivariant_nonlin"
NEW_CHANGED = [
    ("", {"pair_repulsion": None}, "pair_repulsion"),
    ("", {"pair_repulsion_fn": None}, "pair_repulsion"),
    ("", {"apply_cutoff": True}, "apply_cutoff"),
    ("", {"use_edge_irreps_first": False}, "does not fit the edge channels"),
    ("", {"edge_irreps": "2x0e+2x1o"}, "does not fit the edge channels"),
    ("", {"edge_irreps": None}, "does not fit the edge channels"),
    ("", {"keep_last_layer_irreps": True}, "keep_last_layer_irreps"),
    ("", {"use_agnostic_product": False}, "use_agnostic_product"),
    ("radial_embedding", {"apply_cutoff": None}, "apply_cutoff"),
    ("pair_repulsion_fn", {"a_exp": np.array(0.23)}, "a_exp differs"),
    ("pair_repulsion_fn", {"c": lambda c: c[::-1]}, "c differs"),
    ("pair_repulsion_fn", {"p": np.array(6, np.int32)}, "another power"),
    ("pair_repulsion_fn", {"covalent_radii": lambda r: r[:5]}, "no value for some elements"),
    ("pair_repulsion_fn", {"trained": np.array(1.0)}, "pair_repulsion_fn.trained"),
    (BLOCK, {"alpha": None}, "alpha is missing"),
    (BLOCK, {"gamma": np.array(1.0)}, "interactions.1.gamma"),
    (BLOCK, {"edge_irreps": "4x0e+4x1o"}, "irreps_in1"),
    (BLOCK, {"irreps_nonlin": "4x0e"}, "irreps_nonlin"),
    (BLOCK, {"transpose_mul_ir": "swap"}, "transpose_mul_ir"),
    (BLOCK, {"linear_res": None}, "linear_res is missing"),
    (f"{BLOCK}.target_embedding", {"irreps_out": "5x0e"}, "irreps_out"),
    (f"{BLOCK}.conv_tp_weights", {"hs": (1, 2)}, "hs"),
    (f"{BLOCK}.conv_tp_weights.net.1", {"eps": 1e-3}, "eps"),
    (f"{BLOCK}.conv_tp_weights.net.1", {"elementwise_affine": False}, "elementwise_affine"),
    (f"{BLOCK}.conv_tp_weights.net.2", {"kind": "torch.nn.modules.activation.GELU"}, "GELU"),
    (f"{BLOCK}.conv_tp_weights.net", {"1": None}, "not numbered"),
    (f"{BLOCK}.density_fn.net.0", {"bias": None}, "bias is missing"),
    (f"{BLOCK}.density_fn.net.3", {"in_features": 32}, "do not fit 64 values"),
]
NEW_GATE = [
    (GATE, {"_act_gate": Named("torch.nn.functional.silu")}, "_act_gate"),
    (GATE, {"_gate_cst": 1.0}, "_gate_cst"),
    (GATE, {"_gated_info": lambda g: g[::-1]}, "_gated_info"),
    (GATE, {"_layout_is_ir_mul": True}, "_layout_is_ir_mul"),
]
OLD_GATE = [
    (f"{GATE}.act_gates.acts.1", {"cst": 1.7}, "one activation|normalization"),
    (f"{GATE}.sc", {"irreps_outs": lambda i: i[::-1]}, "irreps_outs"),
    (f"{GATE}.sc.cut", {"instructions": ((1,), (0,), (2, 3, 4))}, "instructions"),
    (f"{GATE}.mul", {"instructions": lambda i: i[::-1]}, "order or the factors"),
]


@pytest.mark.parametrize(
    ("name", "path", "changes", "message"),
    [
        *(("scalar", *row) for row in CHANGED),
        *(("nonlinear, new file", *row) for row in NEW_CHANGED + NEW_GATE),
        *(("nonlinear", *row) for row in OLD_GATE),
        (
            "readout with a bias",
            "readouts.1.linear_mid",
            {"bias": lambda b: b[1:]},
            "bias has the shape",
        ),
        ("readout with a bias", "readouts.1", {"num_heads": 2}, "num_heads = 2"),
    ],
)
def test_an_unknown_or_changed_part_is_refused(name, path, changes, message, monkeypatch):
    if name == "nonlinear, new file":
        settings = dataclasses.replace(CASES["nonlinear"], old_gate=False)
    else:
        settings = CASES[name]
    record, head = random_record(settings), settings.heads[0]
    if "kind" in changes:
        parent, _, child = path.rpartition(".")
        changed = dataclasses.replace(source.find(record, path), kind=changes["kind"])
        record = edit(record, parent, **{child: changed}) if path else changed
    else:
        record = edit(record, path, **changes)
    monkeypatch.setattr(_mace_source, "_convert", lambda stored: pytest.fail("calculated"))
    with pytest.raises(ValueError, match=message):
        read_mace(record, head=head)


def test_wrong_coupling_tables_are_refused():
    place = "products.0.symmetric_contractions.contractions.{}"
    ordered, reduced = (
        random_record(Settings(l_max=2, correlation=3, reduced=value)) for value in (False, True)
    )

    def flipped(table):
        """Give one coupling symbol the other sign."""
        table = table.copy()
        table[..., 1] *= -1
        return table

    def turned(table):
        """Exchange two components of one density, which no rotation allows."""
        return table[[1, 0, *range(2, len(table))]]

    def uneven(table):
        """Add a part that changes its sign when two densities are exchanged."""
        table = table.copy()
        table[0, 1, 2, 0] += 0.1
        table[1, 0, 2, 0] -= 0.1
        return table

    wrong = [
        (edit(ordered, place.format(0), U_matrix_2=flipped), "neither symmetric nor made"),
        (edit(ordered, place.format(1), U_matrix_2=flipped), "neither symmetric nor made"),
        (edit(ordered, place.format(0), U_matrix_3=turned), "does not keep rotations"),
        (edit(reduced, place.format(0), U_matrix_1=turned), "does not keep rotations"),
        (edit(reduced, place.format(0), U_matrix_3=uneven), "neither symmetric nor made"),
    ]
    for record, message in wrong:
        with pytest.raises(ValueError, match=message):
            convert(record)
