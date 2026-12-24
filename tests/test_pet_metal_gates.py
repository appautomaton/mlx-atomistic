"""PET gates P7 to P9 on Metal.

They need the pinned checkpoint, ``--run-data`` and ``--run-gpu``. Gate P9 also needs the MAD-1.6
test set. PET avoids TF32 itself, so the gates hold with and without ``MLX_ENABLE_TF32=0``. The
limits are in ``tests/helpers/pet_gate_limits.py`` and were frozen before the first run. Run with
``-s`` to print the measured values and with ``-rs`` to list skipped gates, because a skipped
gate is not a pass. P8 saves its energies in the temporary folder of pytest. The tests of the
statistics run by default.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager

import mlx.core as mx
import numpy as np
import pytest
from scipy.stats import linregress

from mlx_atomistic._metal_precision import _uses_block_matmul, matmul_fp32
from mlx_atomistic.core import Cell
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.pet import PETForceTerm, PETModel
from mlx_atomistic.pet_weights import load_pet_checkpoint
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K
from tests.helpers import pet_gate_limits as limits
from tests.helpers.metal import metal_device
from tests.helpers.pet_statistics import fit_drift, mean_with_interval, read_labeled
from tests.test_pet_gates import (
    ROOT,
    XS,
    XS_FILE,
    check_fp32,
    check_fp32_single_atoms,
    evaluate,
    largest,
    read_references,
    report,
    start_clock,
    widen,
)

MAD_FILE = ROOT / "results/models/mad_1_6_r2scan/mad-1.6-r2scan-test.xyz"
CACHE_BYTES = 8_000_000_000


@pytest.fixture(scope="module")
def weights():
    if not XS_FILE.is_file():
        pytest.skip("pet-mad-xs-v1.6.0.ckpt is not installed")
    return load_pet_checkpoint(XS_FILE, XS)


@pytest.fixture
def clock():
    return start_clock()


@contextmanager
def capped_metal(monkeypatch):
    """Make Metal the default device and limit the memory that MLX keeps for reuse."""
    with metal_device(monkeypatch):
        assert mx.default_device() == mx.gpu
        # MLX reads the variable once, so this shows the mode of the whole process.
        assert not (_uses_block_matmul() and os.environ.get("MLX_ENABLE_TF32") == "0")
        print(f"\nMLX rounds plain matrix products to TF32: {_uses_block_matmul()}")
        # MLX keeps the buffers of every array shape. Without a cap this can fill the memory.
        previous = mx.set_cache_limit(CACHE_BYTES)
        try:
            yield
        finally:
            mx.set_cache_limit(previous)
            mx.clear_cache()


@pytest.fixture
def metal(monkeypatch):
    with capped_metal(monkeypatch):
        yield


# --- Statistics -----------------------------------------------------------------------------


def test_drift_bound_covers_a_known_slope():
    rng = np.random.default_rng(1)
    moments = np.arange(1000) * 0.008
    covered = 0
    for _ in range(200):
        # Correlated noise, as in an energy series, hides the small slope.
        noise = np.convolve(rng.standard_normal(1019), np.ones(20) / 20, mode="valid")
        slope, bound, spread = fit_drift(moments, 3.0 + 0.05 * moments + noise, 20)
        covered += bound >= 0.05
        assert bound > abs(slope)
        assert 0.1 < spread < 0.35
    assert covered >= 190
    slope, bound, spread = fit_drift(moments, 7.0 - 2.0 * moments, 20)
    np.testing.assert_allclose([slope, bound, spread], [-2.0, 2.0, 0.0], atol=1e-10)
    with pytest.raises(ValueError, match="cannot fill"):
        fit_drift(moments[:39], moments[:39], 20)


def test_drift_matches_an_independent_calculation():
    rng = np.random.default_rng(4)
    moments = np.arange(240) * 0.1
    energy = np.cumsum(rng.standard_normal(240))
    # Equal blocks, so a regression on the block averages of the detrended energy gives the error.
    whole = linregress(moments, energy)
    residual = energy - whole.slope * moments - whole.intercept
    centers, means = (values.reshape(8, 30).mean(axis=1) for values in (moments, residual))
    error = linregress(centers, means).stderr
    # 2.446912 is the two-sided 95% Student factor for six degrees of freedom.
    expected = [whole.slope, abs(whole.slope) + 2.446912 * error, np.std(residual)]
    np.testing.assert_allclose(fit_drift(moments, energy, 8), expected, rtol=1e-6)


def test_bootstrap_resamples_numerators_and_sizes_together():
    count = np.array([1.0, 50.0] * 40)
    # The ratio is 2 for every structure, so the interval has no width.
    np.testing.assert_allclose(mean_with_interval(2.0 * count, count, 200, 0), 2.0)
    total = 2.0 * count + np.random.default_rng(5).standard_normal(80)
    first = mean_with_interval(total, count, 200, 0)
    assert first == mean_with_interval(total, count, 200, 0)
    assert first[1:] != mean_with_interval(total, count, 200, 1)[1:]


def test_report_keeps_nan():
    rows = [{"force": 1.0}, {"force": np.nan}, {"force": 2.0}]
    assert np.isnan(report("planted NaN", rows, start_clock())["force"])


def test_bootstrap_interval_covers_the_mean():
    rng = np.random.default_rng(2)
    covered = 0
    for seed in range(200):
        count = rng.integers(1, 9, 150)
        total = count * rng.exponential(2.0, 150)
        mean, low, high = mean_with_interval(total, count, 400, seed)
        assert low < mean < high
        assert mean == pytest.approx(total.sum() / count.sum())
        covered += low <= 2.0 <= high
    assert 175 <= covered <= 199


def test_reader_keeps_the_requested_order(tmp_path):
    columns = "Properties=species:S:1:pos:R:3:forces:R:3"
    path = tmp_path / "set.xyz"
    path.write_text(
        f'1\nLattice="2 0.5 0 0 3 0.25 0 0 4" {columns} frame_id=0 subset=a '
        'atomization_energy=-1.5 energy=-900.0 pbc="T T F"\nSi 0.1 0.2 0.3 1.0 2.0 3.0\n'
        f'2\n{columns} frame_id=1 subset=b atomization_energy=-2.5 energy=-9.0 pbc="F F F"\n'
        "O 0 0 0 0 0 1\nH 0 0 1 0 0 -1\n"
    )
    molecule, slab = read_labeled(path, [1, 0], 2)
    assert molecule.cell is None
    assert molecule.numbers.tolist() == [8, 1]
    assert molecule.atomization_energy == -2.5
    assert slab.pbc == (True, True, False)
    assert slab.subset == "a"
    np.testing.assert_array_equal(slab.cell, [[2.0, 0.5, 0.0], [0.0, 3.0, 0.25], [0.0, 0.0, 4.0]])
    np.testing.assert_array_equal(slab.positions, [[0.1, 0.2, 0.3]])
    np.testing.assert_array_equal(slab.forces, [[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="expected 3 structures"):
        read_labeled(path, [0], 3)


def test_array_width_selector_covers_all_pbc_and_extremes():
    items = [item for item, *_ in read_references()]
    selected = _select_array_width_items(items)
    assert len(selected) < len(items)
    assert {sum(item.pbc) for item in selected} == {0, 2, 3}
    periodic_sizes = sorted(len(item.numbers) for item in items if sum(item.pbc) == 3)
    selected_periodic_sizes = {len(item.numbers) for item in selected if sum(item.pbc) == 3}
    assert periodic_sizes[0] in selected_periodic_sizes
    assert periodic_sizes[-1] in selected_periodic_sizes


# --- P7 -------------------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("tokens", "width"), [(1, 16), (17, 48), (32, 32), (33, 16), (65, 32), (129, 48)]
)
def test_attention_products_stay_in_fp32(metal, tokens, width):
    """Check the products of attention and their gradients against FP64."""
    arrays = np.random.default_rng(tokens).standard_normal((4, 6, 8, tokens, width))
    query, key, value, factor = arrays.astype(np.float32)

    def total(query, key, value):
        scores = matmul_fp32(query, key.swapaxes(-1, -2))
        return mx.sum(mx.array(factor) * matmul_fp32(scores, value))

    inputs = [mx.array(array) for array in (query, key, value)]
    _, gradients = mx.value_and_grad(total, argnums=(0, 1, 2))(*inputs)
    query, key, value, factor = (array.astype(np.float64) for array in (query, key, value, factor))
    scores = query @ key.swapaxes(-1, -2)
    outer = factor @ value.swapaxes(-1, -2)
    expected = (outer @ key, outer.swapaxes(-1, -2) @ query, scores.swapaxes(-1, -2) @ factor)
    # TF32 keeps 10 bits, so its errors are near 1e-3.
    for found, exact in zip(gradients, expected, strict=True):
        assert largest(found, exact) < 5e-6 * np.abs(exact).max()


@pytest.mark.data
@pytest.mark.gpu
def test_gate_p7_with_default_matrix_products(clock, monkeypatch, request):
    """Check P7 without ``MLX_ENABLE_TF32``, avoiding a duplicate child run when unset."""
    if not XS_FILE.is_file():
        pytest.skip("pet-mad-xs-v1.6.0.ckpt is not installed")
    if "MLX_ENABLE_TF32" not in os.environ:
        assert not os.environ.get("MLX_ENABLE_TF32")
        weights = request.getfixturevalue("weights")
        references = read_references()
        crystal = next(entry for entry in references if all(entry[0].pbc))
        molecule = next(entry for entry in references if not any(entry[0].pbc))
        rows = []
        with capped_metal(monkeypatch):
            for item, energy, forces, stress in (crystal, molecule):
                term = PETForceTerm(weights, item.numbers, pbc=item.pbc, solver="polished")
                found = evaluate(term, item.positions, item.cell)
                row = {
                    "energy per atom": abs(found[0].sum() - energy) / len(item.numbers),
                    "force": largest(found[1], forces),
                }
                if all(item.pbc):
                    symmetric = 0.5 * (found[2] + found[2].T) / abs(np.linalg.det(item.cell))
                    row["stress"] = largest(symmetric, stress)
                rows.append(row)
        worst = report("P7 Metal default matrix products, polished mode", rows, clock)
        assert worst["energy per atom"] <= limits.P4_ENERGY_PER_ATOM
        assert worst["force"] <= limits.P4_FORCE
        assert worst["stress"] <= limits.P4_STRESS
        return
    mx.clear_cache()
    environment = {key: value for key, value in os.environ.items() if key != "MLX_ENABLE_TF32"}
    options = ["-s", "-rs", "-p", "no:cacheprovider", "--run-data", "--run-gpu"]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *options,
            "-k",
            "test_gate_p7_metal and polished",
            __file__,
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=limits.GATE_SECONDS,
        check=False,
    )
    print(result.stdout)
    assert result.returncode == 0, result.stderr
    assert "1 passed" in result.stdout


@pytest.mark.data
@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["upstream", "polished"])
def test_gate_p7_metal(weights, clock, metal, solver):
    check_fp32(weights, clock, solver, "P7 Metal")


@pytest.mark.data
@pytest.mark.gpu
def test_gate_p7_metal_single_atom_energies(weights, clock, metal):
    check_fp32_single_atoms(weights, clock, "P7 Metal")


@pytest.mark.data
@pytest.mark.gpu
def test_gate_p7_array_widths_and_repeated_calls(weights, clock, metal):
    check_array_widths(
        weights,
        clock,
        (limits.P4_ENERGY_PER_ATOM, limits.P4_FORCE, limits.P4_STRESS),
        (limits.P7_REPEAT_ENERGY_PER_ATOM, limits.P7_REPEAT_FORCE, limits.P7_REPEAT_STRESS),
    )


def _select_array_width_items(items):
    """Select smallest 0D, 2D, and 3D structures plus largest 3D crystal."""
    by_pbc = defaultdict(list)
    for index, item in enumerate(items):
        by_pbc[sum(item.pbc)].append((len(item.numbers), index))
    periodic = sorted(by_pbc[3])
    chosen = {
        periodic[0][1],
        periodic[-1][1],
        min(by_pbc[0])[1],
        min(by_pbc[2])[1],
    }
    selected = [items[index] for index in sorted(chosen)]
    assert {sum(item.pbc) for item in selected} == {0, 2, 3}
    return selected


def check_array_widths(weights, clock, width_limits, repeat_limits):
    """Check that array widths and repetition do not change the result on Metal.

    The limits are for single atom energies, forces, and stress.
    """
    rows, grown, identical = [], 0, 0
    items = _select_array_width_items([item for item, *_ in read_references()])
    for item in items:
        volume = abs(np.linalg.det(item.cell)) if all(item.pbc) else np.inf
        term = PETForceTerm(weights, item.numbers, pbc=item.pbc)
        first_capacity = term._capacity
        first = evaluate(term, item.positions, item.cell)
        grown += term._capacity > first_capacity
        wide = PETForceTerm(weights, item.numbers, pbc=item.pbc)
        width = limits.P7_WIDE_CAPACITY
        widen(wide, item.positions, item.cell, item.pbc, width, limits.P7_WIDE_SKIN)
        found = evaluate(wide, item.positions, item.cell)
        # The packed width is the smaller of these two, and the wide graph was used.
        assert min(wide._graphs.graph.neighbors.shape[1], wide._capacity) == width
        assert width > term._capacity
        assert wide._graphs.rebuild_count == 0
        row = {
            "array width, single atom energy": largest(found[0], first[0]),
            "array width, force": largest(found[1], first[1]),
            "array width, stress": largest(found[2], first[2]) / volume,
        }
        again = []
        for _ in range(limits.P7_REPEATS):
            # Another input in between shows that the term keeps no state that matters.
            term.energy_forces(item.positions[::-1], item.cell)
            again.append(evaluate(term, item.positions, item.cell))
            clock()
        for index, name in enumerate(("single atom energy", "force", "stress")):
            change = np.max([largest(found[index], first[index]) for found in again])
            row[f"repeated call, {name}"] = change / (volume if name == "stress" else 1.0)
        identical += not any(
            largest(found[index], first[index]) for found in again for index in (0, 1, 2)
        )
        rows.append(row)
    worst = report("P7 Metal, array widths and repeated calls", rows, clock)
    print(f"  capacity grew in {grown} cases, {identical} of {len(items)} cases repeat bit by bit")
    assert grown
    for index, name in enumerate(("single atom energy", "force", "stress")):
        assert worst[f"array width, {name}"] <= width_limits[index], name
        assert worst[f"repeated call, {name}"] <= repeat_limits[index], name


# --- P8 -------------------------------------------------------------------------------------

SILICON = 14
SILICON_MASS = 28.085  # dalton
DIAMOND = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ]
)
# The MD units are Angstrom, ps, dalton, and kJ/mol. One dalton (Angstrom/ps)^2 is 0.01 kJ/mol.
KINETIC_SCALE = 0.01


def silicon_cube(repeats):
    """Return positions and the cell of a cubic diamond-structure supercell of silicon."""
    corners = np.array(list(np.ndindex((repeats,) * 3)))
    positions = (corners[:, None] + DIAMOND).reshape(-1, 3) * limits.P8_LATTICE_CONSTANT
    return positions, np.eye(3) * repeats * limits.P8_LATTICE_CONSTANT


def thermal_velocities(count, mass, temperature, seed):
    """Return random velocities without net momentum at exactly this temperature."""
    velocities = np.random.default_rng(seed).standard_normal((count, 3))
    velocities -= velocities.mean(axis=0)
    kinetic = 0.5 * KINETIC_SCALE * mass * np.sum(velocities**2)
    target = 1.5 * (count - 1) * BOLTZMANN_CONSTANT_KJ_MOL_K * temperature
    return velocities * np.sqrt(target / kinetic)


class EnergyRecorder:
    """Record the energies of an NVE run in FP64 and the array widths of the PET term."""

    def __init__(self, term, cell, time_step, check_time):
        self.term, self.cell, self.time_step = term, cell, time_step
        self.check_time = check_time
        self.rows, self.widths = [], []

    def __call__(self, event):
        if event.event_type != "diagnostic":
            return
        self.check_time()
        velocities = np.array(event.state.velocities, dtype=np.float64)
        kinetic = 0.5 * KINETIC_SCALE * SILICON_MASS * np.sum(velocities**2)
        # The energy of the MD code is one FP32 number. These are summed in FP64.
        potential = self.term.per_atom_energies(event.state.positions, self.cell).sum()
        assert kinetic == pytest.approx(event.kinetic_energy.item(), rel=1e-5)
        self.rows.append((event.step * self.time_step, potential, kinetic, time.perf_counter()))
        self.widths.append((self.term._graphs.graph.neighbors.shape[1], self.term._capacity))


def run_silicon(term, cell, positions, velocities, time_step, steps, check_time):
    recorder = EnergyRecorder(term, cell, time_step, check_time)
    result = simulate_nve(
        mx.array(positions, dtype=mx.float32),
        mx.array(velocities, dtype=mx.float32),
        masses=np.full(len(positions), SILICON_MASS),
        cell=cell,
        force_terms=term,
        reporters=recorder,
        config=SimulationConfig(
            steps=steps,
            dt=time_step,
            kinetic_energy_scale=KINETIC_SCALE,
            force_to_acceleration_scale=1.0 / KINETIC_SCALE,
            boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
            sample_interval=steps,
            diagnostic_interval=round(limits.P8_SAMPLE_PERIOD / time_step),
            retain_sampled_frames=False,
        ),
    )
    return result.final_state, np.array(recorder.rows), recorder.widths


@pytest.mark.data
@pytest.mark.gpu
def test_gate_p8_energy_conservation(weights, clock, metal, tmp_path):
    check_energy_conservation(
        weights,
        clock,
        tmp_path,
        time_steps=limits.P8_TIME_STEPS,
        pilot_steps=limits.P8_PILOT_STEPS,
        run_seconds=limits.P8_RUN_SECONDS,
        picoseconds=limits.P8_PICOSECONDS,
        blocks=limits.P8_BLOCKS,
    )


def check_energy_conservation(
    weights, clock, folder, *, time_steps, pilot_steps, run_seconds, picoseconds, blocks
):
    """Check the drift of the total energy and the order of the integration error."""
    lattice, matrix = silicon_cube(2)
    count, cell = len(lattice), Cell(matrix)
    term = PETForceTerm(weights, np.full(count, SILICON))
    start = thermal_velocities(count, SILICON_MASS, limits.P8_VELOCITY_TEMPERATURE, limits.P8_SEED)
    long_step = time_steps[0]

    def pilot_time():
        if clock() > limits.P8_PILOT_SECONDS:
            pytest.fail("no verdict: the pilot reached its time limit")

    state, rows, _ = run_silicon(term, cell, lattice, start, long_step, pilot_steps, pilot_time)
    half = len(rows) // 2
    steps = (rows[-1, 0] - rows[half, 0]) / long_step
    seconds = (rows[-1, 3] - rows[half, 3]) / steps
    each_ps = sum(1.0 / step for step in time_steps) * seconds
    shortest, longest = picoseconds
    length = min(longest, int(run_seconds / each_ps))
    print(f"\nP8 pilot: {1e3 * seconds:.1f} ms per step, run length {length} ps, {clock():.0f} s")
    if length < shortest:
        pytest.fail("no verdict: the shortest run does not fit in the time limit")

    positions, velocities = np.array(state.positions), np.array(state.velocities)
    bounds, spreads = [], []
    for time_step in time_steps:
        rebuilds = term._graphs.rebuild_count
        _, rows, widths = run_silicon(
            term, cell, positions, velocities, time_step, round(length / time_step), clock
        )
        rebuilds = term._graphs.rebuild_count - rebuilds
        moments, potential, kinetic, _ = rows.T
        assert np.isfinite(rows).all()
        np.save(folder / f"p8-{1e3 * time_step:.0f}fs.npy", rows)
        slope, bound, spread = fit_drift(moments, potential + kinetic, blocks)
        bounds.append(bound / count)
        spreads.append(spread)
        temperature = kinetic.mean() / (1.5 * (count - 1) * BOLTZMANN_CONSTANT_KJ_MOL_K)
        changes = sum(old != new for old, new in zip(widths, widths[1:], strict=False))
        print(
            f"  {1e3 * time_step:.0f} fs: drift {slope / count:+.2e} and bound {bound / count:.2e} "
            f"kJ/mol/ps per atom, fluctuation {spread:.4f} kJ/mol, {temperature:.0f} K\n"
            f"        {len(rows)} samples, {rebuilds} graph rebuilds, {changes} changes of the "
            f"array widths {sorted(set(widths))}, {clock():.0f} s"
        )
    ratio = spreads[0] / spreads[1]
    print(f"  fluctuation ratio {ratio:.2f}")
    assert not term.supports_compile
    low, high = limits.P8_FLUCTUATION_RATIO
    assert np.max(bounds) < limits.P8_DRIFT_BOUND_PER_ATOM
    assert low <= ratio <= high


# --- P9 -------------------------------------------------------------------------------------


@pytest.mark.data
@pytest.mark.gpu
def test_gate_p9_accuracy(weights, clock, metal, monkeypatch):
    check_accuracy(weights, clock, monkeypatch, limits.P9_XS_SAMPLE, limits.P9_XS_PUBLISHED)


def check_accuracy(weights, clock, monkeypatch, size, published):
    """Report the errors against DFT for a fixed sample of the MAD-1.6 test set.

    Returns:
        The mean error of the force components with its 95% interval, in meV/Angstrom.
    """
    if not MAD_FILE.is_file():
        pytest.skip("mad-1.6-r2scan-test.xyz is not installed")
    assert MAD_FILE.stat().st_size == limits.P9_FILE_BYTES
    assert hashlib.sha256(MAD_FILE.read_bytes()).hexdigest() == limits.P9_FILE_SHA256
    order = np.random.default_rng(limits.P9_SEED).permutation(limits.P9_STRUCTURES)
    places = order[:size]
    sample = read_labeled(MAD_FILE, places, limits.P9_STRUCTURES)
    types = np.array(weights.config.atomic_types)
    # All terms share one model, because each new model copies all parameters.
    model = PETModel(weights, solver="upstream")
    monkeypatch.setattr("mlx_atomistic.pet.PETModel", lambda *_, **__: model)
    errors = []
    for item in sample:
        clock()
        count = len(item.numbers)
        term = PETForceTerm(weights, item.numbers, pbc=item.pbc, solver="upstream")
        energy, forces = term.energy_forces(item.positions, item.cell)
        composition = weights.composition_energies[np.searchsorted(types, item.numbers)].sum()
        total = energy.item() / EV_TO_KJ_MOL_CODATA + composition
        difference = np.array(forces, dtype=np.float64) / EV_TO_KJ_MOL_CODATA - item.forces
        errors.append(
            (abs(total - item.atomization_energy) / count, np.abs(difference).sum(), 3 * count)
        )
    errors = 1e3 * np.array(errors)
    components = errors[:, 2] / 1e3
    assert len(errors) == size
    assert np.isfinite(errors).all()

    def intervals(chosen):
        return (
            mean_with_interval(values, sizes, limits.P9_RESAMPLES, limits.P9_SEED)
            for values, sizes in (
                (errors[chosen, 0], np.ones(np.sum(chosen))),
                (errors[chosen, 1], components[chosen]),
            )
        )

    everything = np.ones(len(errors), dtype=bool)
    print(
        f"\nP9 on {len(errors)} structures with {int(components.sum() / 3)} atoms, {clock():.0f} s"
    )
    results = list(intervals(everything))
    for name, unit, (mean, low, high), paper in zip(
        ("energy", "force"), ("meV/atom", "meV/Angstrom"), results, published, strict=True
    ):
        print(f"  {name}: {mean:.2f} [{low:.2f}, {high:.2f}] {unit}, published {paper}")
    groups = defaultdict(list)
    for index, item in enumerate(sample):
        groups[item.subset].append(index)
    for subset, members in sorted(groups.items()):
        chosen = np.isin(np.arange(len(errors)), members)
        (energy, *_), (force, *_) = intervals(chosen)
        print(f"    {subset:18s} {len(members):5d} structures  {energy:7.2f}  {force:7.2f}")
    return results[1]
