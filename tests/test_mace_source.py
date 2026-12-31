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
from mlx_atomistic._module_record import ModuleRecord, Named
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA
from tests.helpers import mace_interface as interface
from tests.helpers import mace_source_form as source
from tests.helpers.mace_source_form import Settings, evaluate, random_record

mx = pytest.importorskip("mlx.core")

# All limits were set before the first run. They are relative to the largest value.
LIMITS = {
    "anchor": 1e-9,
    "basis": 1e-12,
    "energy": 1e-11,
    "derivative": 1e-10,
    "rounded_table": 1e-6,
    "control": 1e-6,
}

FEATURES_IN_NETWORK = "message_degree" in {f.name for f in dataclasses.fields(mace.MACEConfig)}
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
}

NUMBERS = np.array([8, 1, 6, 1, 8])
POSITIONS = np.array(
    [[0.1, 0.0, 0.2], [1.1, 0.3, -0.1], [-0.5, 1.2, 0.4], [0.7, -0.9, 1.3], [1.9, 1.5, 1.1]]
)
CELL = np.array([[4.4, 0.0, 0.0], [0.9, 4.1, 0.0], [-0.5, 0.7, 4.7]])


@pytest.fixture(autouse=True)
def documented_products(monkeypatch):
    """Use the documented products on a branch without features of higher degree."""
    if not FEATURES_IN_NETWORK:
        monkeypatch.setattr(mace, "_Products", interface.Products, raising=False)


def relative(value, expected):
    return np.abs(value - expected).max() / np.abs(expected).max()


def convert(record, head=None):
    """Return settings and parameters also for features that the network does not support yet."""
    stored, _, _ = _mace_source._read(record, head)
    parameters, _, _ = _mace_source._convert(stored)
    return stored.settings, parameters


def documented_network(settings, parameters):
    """Evaluate the documented network with the same pairs as the reference."""
    sender, receiver, shifts = source._edges(POSITIONS, CELL, settings["cutoff"])
    edges = receiver, sender, -shifts

    def energies(positions, cell):
        return interface.atom_energies(settings, parameters, NUMBERS, positions, edges, cell)

    return energies(POSITIONS + 0j, CELL).real, *source.derivatives(energies, POSITIONS, CELL)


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


@pytest.mark.skipif(not FEATURES_IN_NETWORK, reason="the network has no message_degree yet")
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


@pytest.mark.parametrize(
    ("name", "head"),
    [(n, h if len(s.heads) > 1 else None) for n, s in CASES.items() for h in s.heads],
)
def test_the_documented_network_reproduces_the_stored_model(name, head):
    """Compare forces, virial and the complete energy of each atom."""
    record = random_record(CASES[name])
    expected = evaluate(record, NUMBERS, POSITIONS, CELL, head)
    settings, parameters = convert(record, head)
    atoms, forces, virial = documented_network(settings, parameters)
    ours, theirs = (network_part(settings, values) for values in (atoms, expected.atoms))
    assert relative(ours, theirs) < LIMITS["energy"]
    assert relative(atoms, expected.atoms) < LIMITS["energy"]
    assert relative(forces, expected.forces) < LIMITS["derivative"]
    assert relative(virial, expected.virial) < LIMITS["derivative"]


@pytest.mark.parametrize("name", CASES)
def test_the_network_reproduces_the_stored_model(name):
    if CASES[name].hidden != "4x0e" and not FEATURES_IN_NETWORK:
        pytest.skip("MACEConfig on this branch has no message_degree yet")
    record, head = random_record(CASES[name]), CASES[name].heads[-1]
    expected = evaluate(record, NUMBERS, POSITIONS, CELL, head)
    result = read_mace(record, head=head)
    assert result.head == head
    model = mace.MACEModel(result.config, parameters=result.parameters, dtype=mx.float64)
    term = mace.MACEForceTerm(model, NUMBERS)
    atoms = term.per_atom_energies(POSITIONS, CELL) / EV_TO_KJ_MOL_CODATA
    _, forces, virial = term.energy_forces_virial(POSITIONS, CELL)
    settings = result.config.to_dict()
    ours, theirs = (network_part(settings, values) for values in (atoms, expected.atoms))
    assert relative(ours, theirs) < LIMITS["energy"]
    assert relative(np.array(forces) / EV_TO_KJ_MOL_CODATA, expected.forces) < LIMITS["derivative"]
    assert relative(np.array(virial) / EV_TO_KJ_MOL_CODATA, expected.virial) < LIMITS["derivative"]


def test_a_single_precision_file_has_the_rounding_of_replaced_numbers_only():
    """Separate the rounding of the file from an error of the mapping.

    Exact numbers replace the coupling tables and the constants of the file. With exact values in
    these places the file and our network agree, although all weights are still rounded.
    """
    record = random_record(CASES["vector"])
    single = source.with_type(record, np.float32)
    _, _, uses = _mace_source._read(single, None)
    exact = copy.deepcopy(single)
    for use in uses:
        if use.use == "constant" or ".U_matrix_" in use.path:
            path, _, name = use.path.rpartition(".")
            source.find(exact, path).tensors[name] = source.find(record, path).tensors[name]
    errors = []
    for stored in (exact, single):
        settings, parameters = convert(stored)
        atoms, _, _ = documented_network(settings, parameters)
        expected = evaluate(stored, NUMBERS, POSITIONS, CELL).atoms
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


@pytest.mark.parametrize("head", [None, "third"])
def test_a_model_with_several_heads_needs_a_known_name(head):
    with pytest.raises(ValueError, match="first, second"):
        read_mace(random_record(CASES["scalar, two heads"]), head=head)


def test_a_model_with_one_head_refuses_another_name():
    record = random_record(CASES["scalar"])
    with pytest.raises(ValueError, match="Default"):
        read_mace(record, head="other")


# The use of every tensor


@pytest.mark.parametrize("name", ["scalar, two heads", "scalar, reduced tables"])
def test_every_tensor_is_listed_once_with_its_type(name):
    record = source.with_type(random_record(CASES[name]), np.float32)
    result = read_mace(record, head=CASES[name].heads[-1])
    stored = record.all_tensors()
    assert sorted(use.path for use in result.tensors) == sorted(stored)
    for use in result.tensors:
        assert (use.dtype, use.shape) == (stored[use.path].dtype.name, stored[use.path].shape)
        assert use.use in ("used", "constant")
    notes = {use.path: use.note for use in result.tensors}
    if len(CASES[name].heads) > 1:
        for path in ("atomic_energies_fn.atomic_energies", "readouts.1.linear_2.weight"):
            assert "second" in notes[path]
    assert 0 < result.table_error < LIMITS["rounded_table"]
    assert 0 < max(use.deviation for use in result.tensors) < LIMITS["rounded_table"]
    assert "float32" in result.notes[0]
    assert ("confirm the signs" in result.notes[-1]) is not CASES[name].reduced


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
        place.pop(name, None)
        if value is not None:
            place[name] = value
    return record


UNSUPPORTED = {
    "cutoff after the radial network": Settings(apply_cutoff=False),
    "not supported in this place": Settings(first=NONLINEAR, later=NONLINEAR, apply_cutoff=True),
    "edge channels": Settings(edge="2x0e+2x1o"),
    "ZBL repulsion": Settings(repulsion=True),
    "NonLinearBiasReadoutBlock": Settings(readout="NonLinearBiasReadoutBlock"),
    "LinearReadoutBlock": Settings(layers=1),
    "same number of 0e, 1o and 2e": Settings(hidden="4x0e+4x1e"),
}


@pytest.mark.parametrize("message", UNSUPPORTED)
def test_unsupported_models_are_refused_before_a_calculation(message, monkeypatch):
    settings = UNSUPPORTED[message]
    if "1e" in settings.hidden:
        record = random_record(Settings())
        irreps = {"irreps_out": settings.hidden}
        record = edit(record, "products.0.linear", **irreps)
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
    ("interactions.0.conv_tp_weights.layer0.act", {"cst": 1.0}, "normalization of SiLU"),
    ("radial_embedding.bessel_fn", {"bessel_weights": lambda w: w * 1.001}, "constant"),
    ("radial_embedding.bessel_fn", {"kind": "mace.modules.radial.GaussianBasis"}, "GaussianBasis"),
    ("spherical_harmonics", {"normalization": "integral"}, "normalization"),
    ("scale_shift", {"scale": np.ones(3)}, "one value for each head"),
    ("products.0", {"use_sc": None}, "use_sc is missing"),
]


@pytest.mark.parametrize(("path", "changes", "message"), CHANGED)
def test_an_unknown_or_changed_part_is_refused(path, changes, message, monkeypatch):
    record = random_record(CASES["scalar"])
    if "kind" in changes:
        parent, _, name = path.rpartition(".")
        changed = dataclasses.replace(source.find(record, path), kind=changes["kind"])
        record = edit(record, parent, **{name: changed}) if path else changed
    else:
        record = edit(record, path, **changes)
    monkeypatch.setattr(_mace_source, "_convert", lambda stored: pytest.fail("calculated"))
    with pytest.raises(ValueError, match=message):
        read_mace(record)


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
