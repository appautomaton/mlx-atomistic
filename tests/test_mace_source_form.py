"""Checks of the NumPy reference for MACE in the form of its authors.

All weights here are random, so these tests prove equations and conventions only. The recorded
energies of upstream belong to a small model that upstream builds from a seed and never trains.
"""

import copy
import itertools
import math

import numpy as np
import pytest

from mlx_atomistic._module_record import Named
from tests.helpers import mace_source_form as source
from tests.helpers.mace_source_form import Settings, evaluate, random_record

# All limits were set before the first run. Relative ones refer to the largest value.
LIMITS = {
    "recorded_energy": 1e-9,  # eV. Upstream allows 1e-6 between machines.
    "recorded_force": 1e-8,  # eV/Angstrom
    "recorded_stress": 1e-10,  # eV/Angstrom^3
    "energy_symmetry": 1e-11,
    "derivative_symmetry": 1e-10,
    "difference": 1e-7,
    "supercell": 1e-10,
    "symbol": 1e-12,
    "table": 1e-11,
    "control": 1e-6,  # A negative control has to change the energy by more than this.
}

NONLINEAR = "RealAgnosticResidualNonLinearInteractionBlock"
RESIDUAL = "RealAgnosticResidualInteractionBlock"
CASES = {
    "scalar": Settings(hidden="4x0e", correlation=3),
    "vector": Settings(l_max=3, correlation=3, repulsion=True, agnesi=True),
    "tensor": Settings(hidden="3x0e+3x1o+3x2e", l_max=3, reduced=True, first=RESIDUAL),
    "plain": Settings(kind="MACE", layers=3, correlation=1, first=RESIDUAL, repulsion=True),
    "edges": Settings(edge="2x0e+2x1o", edge_first=True, apply_cutoff=False, one_product=True),
    "wide edges": Settings(edge="5x0e+5x1o", edge_first=False),
    "nonlinear": Settings(
        hidden="4x0e+4x1o",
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
        readout="NonLinearBiasReadoutBlock",
        readout_width=4,
    ),
    "nonlinear early cutoff": Settings(
        hidden="3x0e+3x1o+3x2e",
        first=NONLINEAR,
        later=NONLINEAR,
        apply_cutoff=True,
        old_gate=True,
        reduced=True,
        heads=("first", "second", "third"),
    ),
}

NUMBERS = np.array([8, 1, 6, 1, 8])
POSITIONS = np.array(
    [[0.1, 0.0, 0.2], [1.1, 0.3, -0.1], [-0.5, 1.2, 0.4], [0.7, -0.9, 1.3], [1.9, 1.5, 1.1]]
)
CELL = np.array([[4.4, 0.0, 0.0], [0.9, 4.1, 0.0], [-0.5, 0.7, 4.7]])


@pytest.fixture(scope="module")
def records():
    return {name: random_record(settings) for name, settings in CASES.items()}


def last_head(name):
    return CASES[name].heads[-1]


def relative(value, expected):
    return np.abs(value - expected).max() / np.abs(expected).max()


# Energies, forces and stresses that upstream records for a model that it builds from the seed
# 20260810 and never trains: `mace/tests/golden/references/tiny_mace_e3nn_cpu_fp64.json` and
# `mace/tests/golden/fixtures/*.xyz` at commit 79e484ac, MIT License, ACEsuit. The weights are not
# stored there. They follow from the seed.
TINY = Settings(
    kind="MACE",
    hidden="16x0e+16x1o",
    l_max=2,
    correlation=3,
    radial=(64, 64, 64),
    bessel=8,
    cutoff=3.5,
    cutoff_power=5,
    repulsion=True,
    readout_width=8,
    neighbors=8.0,
    references=(-1.5, -5.25, -8.75),
)
RECORDED = {
    "short dimer": {
        "numbers": [6, 8],
        "positions": [[0, 0, 0], [0, 0, 0.62]],
        "energies": [0.19583362365333734, -3.3259539115582983],
        "forces": [[0, 0, -81.4623127079839], [0, 0, 81.4623127079839]],
    },
    "slab": {
        "numbers": [6, 8, 6, 1],
        "positions": [
            [0.30973393, 0.37079747, 0.19706319],
            [2.27804517, 0.54135334, 0.34158802],
            [0.52615052, 2.33688945, 1.54426787],
            [2.50675500, 2.21299481, 1.66164688],
        ],
        "cell": [[4, 0, 0], [0, 4, 0], [0, 0, 12]],
        "energies": [-5.245416445777622, -8.7601623608898, -5.252902072732683, -1.4898387027610482],
        "forces": [
            [0.00161650879330804, 0.00905663910393515, 0.02331626973011662],
            [-0.002573472015574188, -0.028746304299915957, -0.01345620167652025],
            [-0.005179499346067454, 5.981375545001345e-05, -0.02065806240880169],
            [0.006136462568333603, 0.019629851440530796, 0.010797994355205325],
        ],
        "stress": [
            [0.0001487945962325653, -1.305825735241757e-05, -8.52909701686082e-06],
            [-1.305825735241757e-05, 0.00022951823789919203, -0.00012851868169854908],
            [-8.52909701686082e-06, -0.00012851868169854908, 7.271264166285796e-05],
        ],
    },
    "triclinic crystal": {
        "numbers": [8, 6, 1, 8, 6, 1],
        "positions": [
            [0.38660089, 0.43419621, 0.35159478],
            [2.78956776, 0.91253001, 2.25688203],
            [1.34772579, 2.80883417, 2.34990180],
            [3.34863251, 2.60399222, 0.16497031],
            [1.93038522, 1.75522364, 1.32543608],
            [4.90039750, 4.21908802, 3.49690121],
        ],
        "cell": [[4.3, 0, 0], [1.05, 4.1, 0], [0.65, 0.85, 4.45]],
        "energies": [
            -8.75491701477195,
            -5.223745497604806,
            -1.486221368854727,
            -8.75824134292011,
            -5.211838637545303,
            -1.482279193297557,
        ],
        "forces": [
            [0.010587713783931101, -0.0036882355295639485, 0.009582631787307817],
            [0.014122166133935571, -0.03002900303357072, 0.016336396338137125],
            [-0.008317307110546259, 0.01675948011796054, -0.0048902626272549436],
            [0.0047646990214510986, 0.009895122894551914, -0.011664163819428542],
            [-0.02520301118068075, 0.04465180462363881, -0.06127872386668802],
            [0.004045739351909236, -0.037589169073016584, 0.05191412218792656],
        ],
        "stress": [
            [-0.0001900552285456206, 0.0010272642273425248, -0.0012356384224181136],
            [0.0010272642273425248, -0.00016022260473718924, 0.00027054180635431585],
            [-0.0012356384224181136, 0.00027054180635431585, -0.000443606390342778],
        ],
    },
}


@pytest.fixture(scope="module")
def tiny():
    return random_record(TINY, source.SeededNumbers(20260810))


@pytest.mark.parametrize("name", RECORDED)
def test_a_seeded_model_has_the_energies_that_upstream_recorded(tiny, name):
    case = RECORDED[name]
    cell = case.get("cell")
    result = evaluate(tiny, case["numbers"], case["positions"], cell)
    assert np.abs(result.atoms - case["energies"]).max() < LIMITS["recorded_energy"]
    assert np.abs(result.forces - case["forces"]).max() < LIMITS["recorded_force"]
    if cell:
        stress = -result.virial / np.linalg.det(cell)
        assert np.abs(stress - case["stress"]).max() < LIMITS["recorded_stress"]


def test_parameter_counts_are_those_of_upstream(tiny):
    # `num_parameters` in tiny_mace.build.json, and `n_elements` in
    # tiny_scaleshift_train_step_grad_fp64.json. tiny_scaleshift.build.json has no count.
    assert source.parameter_count(tiny) == 37704
    settings = {**TINY.__dict__, "kind": "ScaleShiftMACE", "references": None}
    assert source.parameter_count(random_record(Settings(**settings))) == 37704


def test_the_sampled_activation_constants():
    # `mace-mlx/mace_mlx/utils.py:17` has the value of SiLU in single precision.
    assert np.float32(source.sampled_scale(source.SILU.name)) == np.float32(1.6791768074035645)


@pytest.mark.parametrize("name", CASES)
def test_rotation_reflection_permutation_and_translation(records, name):
    record, head = records[name], last_head(name)
    expected = evaluate(record, NUMBERS, POSITIONS, CELL, head)
    order = np.array([3, 0, 4, 2, 1])
    turn = source.random_turns(1, 7)[0]
    for change in (turn, -turn):
        moved = (POSITIONS @ change.T + [0.3, -2.0, 5.0])[order]
        result = evaluate(record, NUMBERS[order], moved, CELL @ change.T, head)
        assert relative(result.atoms, expected.atoms[order]) < LIMITS["energy_symmetry"]
        forces = expected.forces[order] @ change.T
        assert relative(result.forces, forces) < LIMITS["derivative_symmetry"]
        virial = change @ expected.virial @ change.T
        assert relative(result.virial, virial) < LIMITS["derivative_symmetry"]


def difference(function, step=1e-3):
    """Return a central difference of fourth order."""
    near, far = function(step) - function(-step), function(2 * step) - function(-2 * step)
    return (8 * near - far) / (12 * step)


@pytest.mark.parametrize("name", CASES)
def test_forces_and_virial_against_central_differences(records, name):
    record, head = records[name], last_head(name)
    result = evaluate(record, NUMBERS, POSITIONS, CELL, head)
    for place in ((0, 0), (2, 1), (4, 2)):

        def moved(step, place=place):
            positions = POSITIONS.copy()
            positions[place] += step
            return source.energies(record, NUMBERS, positions, CELL, head).sum()

        error = abs(-difference(moved) - result.forces[place])
        assert error < LIMITS["difference"] * np.abs(result.forces).max()
    for a, b in ((0, 0), (0, 2)):

        def strained(step, a=a, b=b):
            strain = np.eye(3)
            strain[a, b] += step / 2
            strain[b, a] += step / 2
            return source.energies(record, NUMBERS, POSITIONS @ strain, CELL @ strain, head).sum()

        error = abs(-difference(strained) - result.virial[a, b])
        assert error < LIMITS["difference"] * np.abs(result.virial).max()


@pytest.mark.parametrize("name", ["vector", "nonlinear"])
def test_a_supercell_repeats_the_cell(records, name):
    record, head = records[name], last_head(name)
    small = evaluate(record, NUMBERS, POSITIONS, CELL, head)
    large_cell = CELL * [[2], [1], [1]]
    images = np.concatenate([POSITIONS, POSITIONS + CELL[0]])
    large = source.energies(record, np.tile(NUMBERS, 2), images, large_cell, head)
    assert relative(large, np.tile(small.atoms, 2)) < LIMITS["supercell"]


# Conventions of e3nn


def test_harmonics_are_those_in_the_source_text_of_e3nn():
    """Compare with the assignments in ``e3nn/o3/_spherical_harmonics.py`` for degrees 1 to 3."""
    x, y, z = units = np.random.default_rng(4).normal(size=(3, 20))
    x, y, z = units / np.linalg.norm(units, axis=0)
    rest = x**2 + z**2
    second = [
        math.sqrt(3) * x * z,
        math.sqrt(3) * x * y,
        y**2 - rest / 2,
        math.sqrt(3) * y * z,
        math.sqrt(3) / 2 * (z**2 - x**2),
    ]
    third = [
        math.sqrt(5 / 6) * (second[0] * z + second[4] * x),
        math.sqrt(5) * second[0] * y,
        math.sqrt(3 / 8) * (4 * y**2 - rest) * x,
        0.5 * y * (2 * y**2 - 3 * rest),
        math.sqrt(3 / 8) * z * (4 * y**2 - rest),
        math.sqrt(5) * second[4] * y,
        math.sqrt(5 / 6) * (second[4] * z - second[0] * x),
    ]
    vectors = np.stack([x, y, z], axis=1)
    for degree, values in enumerate(([np.ones(20)], [x, y, z], second, third)):
        expected = math.sqrt(2 * degree + 1) * np.stack(values, axis=1)
        assert np.abs(source.harmonics(vectors, degree) - expected).max() < LIMITS["symbol"]


TRIPLES = [
    (a, b, c) for a, b in itertools.product(range(4), repeat=2) for c in range(abs(a - b), a + b + 1)
]


def test_coupling_symbols():
    limit = LIMITS["symbol"]
    turn = source.random_turns(1, 11)[0]
    turned = [source.turn_harmonics(turn, degree) for degree in range(7)]
    for a, b, c in TRIPLES:
        symbol = source.wigner_3j(a, b, c)
        assert abs(np.sum(symbol**2) - 1) < limit
        moved = np.einsum("ia,jb,kc,abc->ijk", turned[a], turned[b], turned[c], symbol)
        assert np.abs(moved - symbol).max() < limit
        exchanged = (-1) ** (a + b + c) * source.wigner_3j(b, a, c).transpose(1, 0, 2)
        assert np.abs(exchanged - symbol).max() < limit
        cyclic = source.wigner_3j(b, c, a).transpose(2, 0, 1)
        assert np.abs(cyclic - symbol).max() < limit
        if (a + b + c) % 2 == 0:
            assert symbol[a, b, c] > 1e-3
    for a, b in itertools.product(range(4), repeat=2):
        total = sum(
            (2 * c + 1) * np.einsum("ijm,klm->ijkl", *[source.wigner_3j(a, b, c)] * 2)
            for c in range(abs(a - b), a + b + 1)
        )
        expected = np.einsum("ik,jl->ijkl", np.eye(2 * a + 1), np.eye(2 * b + 1))
        assert np.abs(total - expected).max() < limit


def test_coupling_symbols_in_the_shortcuts_of_e3nn():
    """Compare with the branches in ``e3nn/o3/_tensor_product/_codegen.py`` that use no symbol."""
    for degree in range(4):
        expected = np.eye(2 * degree + 1) / math.sqrt(2 * degree + 1)
        assert np.abs(source.wigner_3j(0, degree, degree)[0] - expected).max() < LIMITS["symbol"]
        assert np.abs(source.wigner_3j(degree, degree, 0)[..., 0] - expected).max() < 1e-12
    cross = np.array([np.cross(row, np.eye(3)) for row in np.eye(3)]) / math.sqrt(6)
    assert np.abs(source.wigner_3j(1, 1, 1) - cross).max() < LIMITS["symbol"]


@pytest.mark.parametrize("make", [source.ordered_table, source.reduced_table])
def test_coupling_tables_keep_rotations_and_inversion(make):
    l_max, turn = 3, -source.random_turns(1, 5)[0]
    blocks = [source.turn_harmonics(turn, degree) for degree in range(l_max + 1)]
    change = np.zeros((16, 16))
    for degree, matrix in enumerate(blocks):
        change[degree**2 : (degree + 1) ** 2, degree**2 : (degree + 1) ** 2] = matrix
    density = np.random.default_rng(8).normal(size=(3, 16))
    for degree, order in itertools.product(range(3), range(1, 4)):
        table = make(l_max, degree, order)
        table = table if degree else table[None]
        before = after = table
        for vector in density[:order]:
            before = np.tensordot(vector, before, axes=(0, 1))
            after = np.tensordot(change @ vector, after, axes=(0, 1))
        assert relative(after, blocks[degree] @ before) < LIMITS["table"]


def test_coupling_table_sizes_and_symmetry():
    sizes = {
        make: [make(3, 0, order).shape[-1] for order in (1, 2, 3)]
        for make in (source.ordered_table, source.reduced_table)
    }
    assert sizes[source.ordered_table] == [1, 4, 23]
    for degree in range(3):
        table = source.reduced_table(3, degree, 3)
        table = table if degree else table[None]
        assert np.abs(table - table.transpose(0, 2, 1, 3, 4)).max() < LIMITS["table"]
        assert np.abs(table - table.transpose(0, 1, 3, 2, 4)).max() < LIMITS["table"]
        flat = table.reshape(-1, table.shape[-1])
        assert np.abs(flat.T @ flat - np.eye(flat.shape[1])).max() < LIMITS["table"]
        assert table.shape[-1] < source.ordered_table(3, degree, 3).shape[-1]


# Heads


def test_heads_differ_in_everything_and_a_choice_is_needed(records):
    record = records["nonlinear"]
    results = [evaluate(record, NUMBERS, POSITIONS, CELL, head) for head in ("first", "second")]
    references = record.children["atomic_energies_fn"].tensors["atomic_energies"]
    scale_shift = record.children["scale_shift"].tensors
    species = [(1, 6, 8).index(number) for number in NUMBERS]
    for index, result in enumerate(results):
        inside = result.parts["network"] + result.parts["repulsion"]
        expected = scale_shift["scale"][index] * inside + scale_shift["shift"][index]
        expected = expected + references[index, species]
        assert relative(result.atoms, expected) < LIMITS["energy_symmetry"]
    first, second = results
    assert np.abs(first.parts["network"] - second.parts["network"]).min() > LIMITS["control"]
    assert np.array_equal(first.parts["repulsion"], second.parts["repulsion"])
    assert np.abs(first.parts["repulsion"]).max() > LIMITS["control"]
    for head in (None, "third"):
        with pytest.raises(ValueError, match="first, second"):
            evaluate(record, NUMBERS, POSITIONS, CELL, head)


# Negative controls


def energy(record, head=None):
    return source.energies(record, NUMBERS, POSITIONS, CELL, head).sum()


def changed(record, path, name, function):
    """Return a copy of the tree with one tensor or attribute replaced."""
    record = copy.deepcopy(record)
    module = source.find(record, path)
    target = module.tensors if name in module.tensors else module.attributes
    target[name] = function(target[name])
    return record


def assert_changes(value, expected):
    assert abs(value - expected) > LIMITS["control"] * abs(expected)


def test_the_direction_of_all_edges_is_free_but_must_be_the_same_everywhere(records, monkeypatch):
    """Turning every edge around is an inversion, and the energy cannot see that.

    One layer with another direction than the others does change the energy.
    """
    record, right = records["vector"], source._interact
    expected = energy(record)
    vectors = source.edge_vectors
    with monkeypatch.context() as patch:
        patch.setattr(source, "edge_vectors", lambda *a: -vectors(*a))
        assert abs(energy(record) - expected) < LIMITS["energy_symmetry"] * abs(expected)

    def interact(block, attributes, features, angular, *rest):
        if features.shape[1] > 4:
            signs = np.concatenate([np.full(2 * d + 1, (-1.0) ** d) for d in range(4)])
            angular = angular * signs
        return right(block, attributes, features, angular, *rest)

    monkeypatch.setattr(source, "_interact", interact)
    assert_changes(energy(record), expected)


@pytest.mark.parametrize("triple", [(1, 1, 2), (1, 2, 1), (1, 3, 2), (1, 1, 0)])
def test_a_wrong_sign_of_a_coupling_symbol_changes_the_energy(records, monkeypatch, triple):
    record = records["vector"]
    expected, right = energy(record), source.wigner_3j
    monkeypatch.setattr(
        source, "wigner_3j", lambda *degrees: right(*degrees) * (-1 if degrees == triple else 1)
    )
    assert_changes(energy(record), expected)


@pytest.mark.parametrize(
    "path",
    [
        "interactions.0.linear_up",
        "interactions.1.linear",
        "interactions.1.skip_tp",
        "products.0.linear",
        "products.0.symmetric_contractions.contractions.1.weights",
    ],
)
def test_another_order_of_the_weights_changes_the_energy(records, path):
    def swap(weight):
        # Four channels in and out. The flat order becomes output by input.
        if weight.ndim == 3:
            return weight[:, ::-1]
        return weight.reshape(4, -1).T.ravel()

    record = records["vector"]
    name = "0" if path.endswith("weights") else "weight"
    assert_changes(energy(changed(record, path, name, swap)), energy(record))


def test_the_exact_activation_constant_changes_the_energy(records):
    points = np.linspace(-12, 12, 20001)
    silu = points / (1 + np.exp(-points))
    second = np.sum(silu**2 * np.exp(-(points**2) / 2)) * (points[1] - points[0])
    exact = (second / math.sqrt(2 * math.pi)) ** -0.5
    record = records["vector"]
    path = "interactions.0.conv_tp_weights.layer0.act"
    assert_changes(energy(changed(record, path, "cst", lambda _: exact)), energy(record))


@pytest.mark.parametrize("name", ["nonlinear", "nonlinear early cutoff"])
def test_a_missing_mask_of_the_heads_changes_the_energy(records, name):
    record, head = records[name], last_head(name)
    missing = changed(record, "readouts.1", "num_heads", lambda _: 1)
    assert_changes(energy(missing, head), energy(record, head))


def test_other_wrong_readings_change_the_energy(records):
    record = records["nonlinear"]
    expected = energy(record, "second")
    gate = "interactions.0.equivariant_nonlin"
    wrong = [
        (gate, "_act_gate", lambda _: Named("torch.nn.functional.silu")),
        ("interactions.1.conv_tp_weights.net.1", "eps", lambda _: 0.1),
        ("interactions.1", "beta", lambda _: np.array(0.0)),
        ("radial_embedding", "apply_cutoff", lambda _: True),
        ("interactions.1.source_embedding", "weight", lambda weight: 0 * weight),
        ("interactions.1.linear_res", "weight", lambda weight: 0 * weight),
    ]
    for path, name, function in wrong:
        assert_changes(energy(changed(record, path, name, function), "second"), expected)


def test_ordered_and_reduced_tables_give_the_same_model():
    """Move the weights of ordered products to the reduced ones."""
    ordered = random_record(Settings(l_max=3, correlation=3))
    reduced = random_record(Settings(l_max=3, correlation=3, reduced=True))
    for path, module in ordered.walk():
        if not module.kind.endswith("Contraction") or "correlation" not in module.attributes:
            continue
        other = source.find(reduced, path)
        degree = int(path.rpartition(".")[2])
        for order in (1, 2, 3):
            table = other.tensors[f"U_matrix_{order}"]
            before = module.tensors[f"U_matrix_{order}"]
            axes = [axis + (degree > 0) for axis in range(order)]
            rest = [axis for axis in range(before.ndim) if axis not in axes]
            symmetric = sum(
                np.moveaxis(before, axes, new) for new in itertools.permutations(axes)
            ) / math.factorial(order)
            assert rest
            flat, target = (t.reshape(-1, t.shape[-1]) for t in (table, symmetric))
            move = np.linalg.lstsq(flat, target)[0]
            assert np.abs(flat @ move - target).max() < LIMITS["table"]
            if order == 3:
                module_weight = module.tensors["weights_max"]
                other.tensors["weights_max"] = np.einsum("rk,ekc->erc", move, module_weight)
            else:
                slot = str(2 - order)
                module_weight = module.children["weights"].tensors[slot]
                moved = np.einsum("rk,ekc->erc", move, module_weight)
                other.children["weights"].tensors[slot] = moved
    for path, module in ordered.walk():
        if not path.startswith("products") or path.endswith("linear"):
            source.find(reduced, path).tensors.update(
                {name: array for name, array in module.tensors.items() if "products" not in path}
            )
        else:
            source.find(reduced, path).tensors.update(module.tensors)
    assert abs(energy(reduced) - energy(ordered)) < LIMITS["energy_symmetry"] * abs(energy(ordered))
