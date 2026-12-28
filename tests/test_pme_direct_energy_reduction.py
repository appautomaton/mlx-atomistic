"""PME energies stay accurate when their multi-million subtotals nearly cancel.

A box of 5832 waters puts the direct-space subtotal near -2.7 million kJ/mol, where
one FP32 step is 0.25. The Metropolis barostat compares energies at the scale of kT, 2.5 kJ/mol.
"""

import math

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import md
from mlx_atomistic._energy_sum import _BLOCK_THRESHOLD, EnergySum
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.topology import Topology
from tests.helpers.metal import metal_device

COULOMB = 1389.35457644382
ALPHA = 0.5
CUTOFF = 6.0
SPACING = 3.1


def _exact(total: EnergySum) -> float:
    return total.units.item() / 2.0**20 + total.rest.item()


def _cancelling_values(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = np.concatenate((rng.normal(-100.0, 80.0, 47_000), rng.normal(4.0, 9.0, 9_000)))
    return values.astype(np.float32)


def test_exact_sum_ignores_order_and_beats_a_running_fp32_total():
    values = _cancelling_values()
    expected = math.fsum(values.astype(np.float64))
    assert expected < -4.0e6

    shuffled = np.random.default_rng(5).permutation(values)
    totals = [EnergySum.of(mx.array(item)) for item in (values, shuffled, values[::-1].copy())]
    assert len({total.units.item() for total in totals}) == 1
    assert all(abs(_exact(total) - expected) < 1.0e-3 for total in totals)
    assert totals[0].value().item() == np.float32(expected)

    # The old kernel added each group into one FP32 number.
    running = np.add.accumulate(values)[-1]
    assert abs(float(running) - expected) > 1.0


def test_large_terms_cancel_before_the_total_is_rounded():
    values = _cancelling_values()
    offset = np.full(20_000, 300.0123, dtype=np.float32)
    expected = math.fsum(np.concatenate((values, offset)).astype(np.float64))
    total = EnergySum.of(mx.array(values)) + EnergySum.of(mx.array(offset))
    step = np.spacing(np.float32(abs(expected)))
    assert abs(total.value().item() - expected) <= 0.5 * step + 1.0e-3
    assert EnergySum.of(total) is total


def test_a_tiny_result_survives_complete_cancellation():
    def total(x):
        # FP32 loses the 8 beside 2**27, so the ordinary total ends at -8.
        parts = (x[:1], x[1:3], x[3:4], x[4:])
        result = EnergySum.of(parts[0])
        for part in parts[1:]:
            result = result + EnergySum.of(part)
        return result

    x = mx.array([2.0**27, 8.0, 2.0**-24, -(2.0**27), -8.0])
    assert total(x).plain.item() == -8.0
    assert total(x).value().item() == 2.0**-24
    gradient = mx.grad(lambda value: total(value).value())(x)
    np.testing.assert_array_equal(np.asarray(gradient), np.ones(5, dtype=np.float32))


def test_block_sums_for_pair_lists_stay_accurate():
    rng = np.random.default_rng(11)
    values = rng.normal(-3.0, 60.0, _BLOCK_THRESHOLD + 7).astype(np.float32)
    total = EnergySum.of(mx.array(values))
    assert abs(_exact(total) - math.fsum(values.astype(np.float64))) < 0.05


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], 0.0),
        ([1.5e-9, 2.5e-9], 4.0e-9),
        ([1.0e14, 2.0e14], 3.0e14),
        ([np.inf, 1.0], np.inf),
        ([np.nan, 1.0], np.nan),
    ],
)
def test_exact_sum_keeps_small_huge_and_nonfinite_values(values, expected):
    total = EnergySum.of(mx.array(np.asarray(values, dtype=np.float32)))
    np.testing.assert_allclose(total.value().item(), expected, rtol=2.0e-7, equal_nan=True)
    np.testing.assert_allclose(
        (total + EnergySum.of(mx.array(0.0))).value().item(), expected, rtol=2.0e-7, equal_nan=True
    )


def test_gradient_of_an_exact_sum_matches_the_ordinary_sum():
    x = mx.array(np.linspace(0.5, 2.0, 7, dtype=np.float32))
    gradient = mx.grad(lambda value: EnergySum.of(value * value).value())
    np.testing.assert_array_equal(np.asarray(gradient(x)), np.asarray(2.0 * x))
    # Outside the integer range the ordinary sum supplies both the value and the gradient.
    huge = x * 1.0e10
    np.testing.assert_array_equal(np.asarray(gradient(huge)), np.asarray(2.0 * huge))


@pytest.mark.gpu
def test_metal_keeps_nonfinite_values_and_integer_precision(monkeypatch):
    values = _cancelling_values()
    broken = {}
    for bad in (np.nan, np.inf, -np.inf):
        broken[bad] = values.copy()
        broken[bad][777] = bad

    with metal_device(monkeypatch):

        def total(x):
            return EnergySum.of(x).value()

        for evaluate in (total, mx.compile(total)):
            for bad, items in broken.items():
                np.testing.assert_equal(evaluate(mx.array(items)).item(), bad)
            result = evaluate(mx.array(values)).item()
            assert result == np.float32(math.fsum(values.astype(np.float64)))


class _Water:
    """Rigid three-site waters on a lattice, with FP64 references for the large PME terms."""

    def __init__(self, side: int, *, nbfix: bool = False) -> None:
        rng = np.random.default_rng(17)
        count = side**3
        grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
        oxygen = (grid + 0.5) * SPACING
        first = rng.normal(size=(count, 3))
        first /= np.linalg.norm(first, axis=1, keepdims=True)
        other = np.cross(first, rng.normal(size=(count, 3)))
        other /= np.linalg.norm(other, axis=1, keepdims=True)
        angle = np.deg2rad(104.52)
        second = np.cos(angle) * first + np.sin(angle) * other
        sites = np.stack((oxygen, oxygen + 0.9572 * first, oxygen + 0.9572 * second), axis=1)
        self.length = side * SPACING
        self.positions = np.mod(sites.reshape(-1, 3), self.length).astype(np.float32)
        self.charges = np.tile([-0.834, 0.417, 0.417], count).astype(np.float32)
        base = 3 * np.arange(count)[:, None]
        self.excluded = np.concatenate((base + [0, 1], base + [0, 2], base + [1, 2]))
        self.molecules = np.repeat(np.arange(count), 3)
        overrides = {}
        if nbfix:
            overrides = {
                "atom_types": ["O", "H", "H"] * count,
                "nbfix_type_pairs": [("O", "O")],
                "nbfix_type_sigma": [3.0],
                "nbfix_type_epsilon": [0.5],
            }
        self.potential = NonbondedPotential(
            sigma=np.tile([3.15061, 1.0, 1.0], count).astype(np.float32),
            epsilon=np.tile([0.6364, 0.0, 0.0], count).astype(np.float32),
            charges=self.charges,
            cutoff=CUTOFF,
            coulomb_constant=COULOMB,
            electrostatics="pme",
            pme_config=PMEConfig(mesh_shape=(48, 48, 48), alpha=ALPHA, real_cutoff=CUTOFF),
            topology=Topology.from_sequences(
                n_atoms=3 * count,
                exclusions=np.sort(self.excluded, axis=1),
                eager_nonbonded_pair_limit=0,
            ),
            **overrides,
        )

    def _distance(self, positions, cell_length, pairs):
        delta = positions[pairs[:, 0]] - positions[pairs[:, 1]]
        delta -= cell_length * np.rint(delta / cell_length)
        return np.linalg.norm(delta, axis=1)

    def _products(self, pairs):
        charges = self.charges.astype(np.float64)
        return COULOMB * charges[pairs[:, 0]] * charges[pairs[:, 1]]

    def direct_reference(self, positions, cell_length) -> float:
        """Sum the FP64 real-space energy of all pairs, including the excluded ones."""

        spatial = pytest.importorskip("scipy.spatial")
        special = pytest.importorskip("scipy.special")
        points = np.mod(np.asarray(positions, dtype=np.float64), cell_length)
        pairs = spatial.cKDTree(points, boxsize=cell_length).query_pairs(
            CUTOFF, output_type="ndarray"
        )
        distance = self._distance(points, cell_length, pairs)
        return math.fsum(self._products(pairs) * special.erfc(ALPHA * distance) / distance)

    def constant_reference(self, positions, cell_length) -> float:
        """Sum the FP64 exclusion and self energies."""

        points = np.asarray(positions, dtype=np.float64)
        distance = self._distance(points, cell_length, self.excluded)
        exclusion = -math.fsum(self._products(self.excluded) / distance)
        charges = self.charges.astype(np.float64)
        return exclusion - COULOMB * ALPHA / math.sqrt(math.pi) * float(charges @ charges)

    def manager(self, term, cell, backend):
        options = {}
        if backend == "mlx_interaction32":
            options = {
                "interaction32_exclusion_pairs": term._aligned_lj_exclusion_pairs,
                "interaction32_one_four_pairs": term._aligned_lj_one_four_pairs,
            }
        return NeighborListManager(
            cell,
            cutoff=CUTOFF,
            skin=0.4,
            backend=backend,
            displacement_check_backend="mlx_scalar",
            **options,
        )


def test_exclusion_energy_of_a_water_box_matches_fp64():
    water = _Water(12)
    cell = Cell.cubic(water.length)
    total, _, components = water.potential._periodic_coulomb_correction_sums(
        mx.array(water.positions), cell
    )
    charges = water.charges.astype(np.float64)
    self_energy = -COULOMB * ALPHA / math.sqrt(math.pi) * float(charges @ charges)
    expected = water.constant_reference(water.positions, water.length) - self_energy
    assert expected > 1.0e6
    assert abs(_exact(total) - expected) < 0.2
    assert components["coulomb_exclusion_correction"].item() == total.value().item()


@pytest.mark.gpu
@pytest.mark.parametrize("nbfix", [False, True], ids=["canonical", "nbfix"])
def test_fast_direct_energy_repeats_exactly_and_matches_fp64(monkeypatch, nbfix):
    water = _Water(18, nbfix=nbfix)
    with metal_device(monkeypatch):
        cell = Cell.cubic(water.length)
        term = water.potential.bind_pme_plan(cell)
        positions = mx.array(water.positions)
        schedule = water.manager(term, cell, "mlx_interaction32").update(positions).interaction32
        assert schedule is not None
        runs = []
        for _ in range(6):
            energy, _, parts = term._runtime_interaction32_energy_forces_with_components(
                positions, cell, schedule
            )
            names = ("lj", "coulomb", "coulomb_real", "coulomb_reciprocal")
            runs.append((energy.item(), *(parts[name].item() for name in names)))
        assert len(set(runs)) == 1

        pairs = water.manager(term, cell, "mlx_cell_pairs").update(positions).diagnostic_pairs
        _, _, pairwise = term._runtime_energy_forces_with_components(positions, cell, pairs)
        pairwise = {name: pairwise[name].item() for name in ("lj", "coulomb", "coulomb_real")}

    _, lj, coulomb, real, reciprocal = runs[0]
    reference = water.direct_reference(water.positions, water.length)
    assert reference < -(2.0**21)
    # The FP32 rounding of each pair term leaves an offset of a few parts in ten million.
    # It hardly changes with the geometry, so it cancels in energy differences.
    assert abs(real - reference) < 1.0
    assert abs(real - pairwise["coulomb_real"]) < 1.0
    assert abs(lj - pairwise["lj"]) <= 0.05
    expected = reference + water.constant_reference(water.positions, water.length) + reciprocal
    assert abs(coulomb - expected) < 1.0


@pytest.mark.gpu
def test_barostat_energy_changes_on_the_fast_route_match_fp64(monkeypatch):
    water = _Water(18)
    with metal_device(monkeypatch):
        cell = Cell.cubic(water.length)
        term = water.potential.bind_pme_plan(cell)
        positions = mx.array(water.positions)
        manager = water.manager(term, cell, "mlx_interaction32")

        def evaluate(points, box, force_term, neighbor_list):
            energy, _ = md._evaluate_energy_forces_for_neighbor_list(
                points, (force_term,), cell=box, neighbor_list=neighbor_list
            )
            parts = force_term._runtime_interaction32_energy_forces_with_components(
                points, box, neighbor_list.interaction32
            )[2]
            other = parts["lj"].item() + parts["coulomb_reciprocal"].item()
            return energy.item(), np.asarray(points), float(box.lengths[0].item()), other

        old = evaluate(positions, cell, term, manager.update(positions))
        states = []
        for strain in (-3.0e-3, -4.0e-4, 5.0e-5, 2.0e-3):
            box = Cell.cubic(water.length * (1.0 + strain))
            moved = md.molecularly_strained_positions(
                positions,
                source_cell=cell,
                target_cell=box,
                masses=mx.array(np.tile([16.0, 1.0, 1.0], len(water.charges) // 3)),
                molecule_ids=water.molecules,
            )
            (bound,) = md._cell_bound_force_terms((term,), box, rebuild_plans=True)
            candidate = manager.build_cell_candidate(moved, box)
            states.append(evaluate(moved, box, bound, candidate.neighbor_list))

    def reference(state):
        _, points, length, other = state
        return other + water.direct_reference(points, length) + water.constant_reference(
            points, length
        )

    start = reference(old)
    errors = [(state[0] - old[0]) - (reference(state) - start) for state in states]
    assert max(map(abs, errors)) < 0.1, errors
