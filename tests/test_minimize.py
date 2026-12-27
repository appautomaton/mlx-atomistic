import ast
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, _lbfgs_math
from mlx_atomistic import minimize as minimize_module
from mlx_atomistic.core import Cell
from mlx_atomistic.dft import _geometry_math
from mlx_atomistic.md import LennardJonesPotential
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.neighbors import NeighborListManager


class HarmonicWell:
    name = "harmonic_well"
    supports_virial = True

    def __init__(self, target):
        self.target = np.asarray(target, dtype=np.float32)

    def energy_forces(self, positions, cell=None, pairs=None):
        import mlx.core as mx

        target = mx.array(self.target, dtype=positions.dtype)
        displacement = positions - target
        return 0.5 * mx.sum(displacement * displacement), -displacement


class Rosenbrock2D:
    name = "rosenbrock_2d"
    supports_virial = False

    def energy_forces(self, positions, cell=None, pairs=None):
        x = positions[0, 0]
        y = positions[0, 1]
        z = positions[0, 2]
        energy = (1.0 - x) ** 2 + 100.0 * (y - x * x) ** 2 + 0.5 * z * z
        grad_x = -2.0 * (1.0 - x) - 400.0 * x * (y - x * x)
        grad_y = 200.0 * (y - x * x)
        forces = mx.stack([-grad_x, -grad_y, -z]).reshape((1, 3))
        return energy, forces


class MullerBrown2D:
    name = "muller_brown_2d"
    supports_virial = False

    _A = (-200.0, -100.0, -170.0, 15.0)
    _a = (-1.0, -1.0, -6.5, 0.7)
    _b = (0.0, 0.0, 11.0, 0.6)
    _c = (-10.0, -10.0, -6.5, 0.7)
    _x0 = (1.0, 0.0, -0.5, -1.0)
    _y0 = (0.0, 0.5, 1.5, 1.0)

    @classmethod
    def exact_energy_f64(cls, position: np.ndarray) -> float:
        x, y, z = (float(v) for v in np.asarray(position, dtype=np.float64).reshape(3))
        energy = 0.5 * z * z
        for amp, coeff_a, coeff_b, coeff_c, x_ref, y_ref in zip(
            cls._A,
            cls._a,
            cls._b,
            cls._c,
            cls._x0,
            cls._y0,
            strict=True,
        ):
            dx = x - x_ref
            dy = y - y_ref
            energy += amp * float(np.exp(coeff_a * dx * dx + coeff_b * dx * dy + coeff_c * dy * dy))
        return energy

    def energy_forces(self, positions, cell=None, pairs=None):
        x = positions[0, 0]
        y = positions[0, 1]
        z = positions[0, 2]
        energy = 0.5 * z * z
        grad_x = mx.array(0.0, dtype=positions.dtype)
        grad_y = mx.array(0.0, dtype=positions.dtype)
        for amp, coeff_a, coeff_b, coeff_c, x_ref, y_ref in zip(
            self._A,
            self._a,
            self._b,
            self._c,
            self._x0,
            self._y0,
            strict=True,
        ):
            dx = x - x_ref
            dy = y - y_ref
            term = amp * mx.exp(coeff_a * dx * dx + coeff_b * dx * dy + coeff_c * dy * dy)
            energy = energy + term
            grad_x = grad_x + term * (2.0 * coeff_a * dx + coeff_b * dy)
            grad_y = grad_y + term * (coeff_b * dx + 2.0 * coeff_c * dy)
        forces = mx.stack([-grad_x, -grad_y, -z]).reshape((1, 3))
        return energy, forces


@pytest.mark.parametrize(
    "method", ["steepest_descent", "conjugate_gradient", "l-bfgs", "l-bfgs-two-loop"]
)
def test_explicit_float64_resolves_initial_force_below_float32_spacing(method):
    offset = 2.0**-26
    start = mx.array([[1.0 + offset, 0.0, 0.0]], dtype=mx.float64)
    result = minimize_energy(
        start, HarmonicWell([[1.0, 0.0, 0.0]]), method=method, max_steps=0, force_tolerance=1e-10
    )

    assert result.steps == 0 and not result.converged
    assert result.convergence_reason == "max_steps"
    assert result.positions.dtype == mx.float64
    np.testing.assert_array_equal(result.positions, start)
    np.testing.assert_array_equal(result.max_force_history, [offset])


@pytest.mark.parametrize(
    "method,record",
    [
        ("steepest_descent", True),
        ("l-bfgs-two-loop", True),
        ("conjugate_gradient", True),
        ("conjugate_gradient", False),
        ("l-bfgs", False),
    ],
)
def test_float64_trials_reach_a_sub_float32_minimum(method, record):
    offset = 2.0**-26
    start = mx.array([[1.0, 0.0, 0.0]], dtype=mx.float64)
    target = mx.array([[1.0 + offset, 0.0, 0.0]], dtype=mx.float64)

    class Well:
        def energy_forces(self, positions, cell, pairs=None):
            assert mx.default_device() == mx.cpu
            assert positions.dtype == mx.float64
            displacement = positions - target
            return 0.5 * mx.sum(displacement**2), -displacement

    result = minimize_energy(
        start,
        Well(),
        method=method,
        max_steps=2,
        step_size=1.0,
        force_tolerance=1e-10,
        record_trajectory=record,
    )
    assert result.steps == 1 and result.converged
    assert result.convergence_reason == "force_tolerance"
    np.testing.assert_allclose(result.positions, target, atol=1e-12, rtol=0)
    assert float(result.max_force_history[-1].item()) <= 1e-10
    if record:
        for values in (result.positions_history, result.forces_history, result.search_directions):
            assert values.dtype == mx.float64
        np.testing.assert_array_equal(result.positions_history[:, 0, 0], [1.0, 1.0 + offset])
        np.testing.assert_array_equal(result.forces_history[:, 0, 0], [offset, 0.0])
        np.testing.assert_array_equal(result.search_directions[:, 0, 0], [offset])


def test_implicit_and_periodic_coordinates_keep_float32_minimization():
    start = [[1.0, 0.0, 0.0]]
    for positions, cell in (
        (start, None),
        (np.asarray(start, dtype=np.float64), None),
        (mx.array(start, dtype=mx.float32), None),
        (mx.array(start, dtype=mx.float64), Cell.cubic(8.0)),
    ):
        result = minimize_energy(positions, HarmonicWell(start), cell=cell, max_steps=0)
        assert result.positions.dtype == mx.float32


def test_minimization_admits_coordinate_width_and_stacked_history_once(monkeypatch):
    requests = []

    def capture(*, additional_bytes):
        requests.append(additional_bytes)

    monkeypatch.setattr(_admission, "admit", capture)
    steps = 2
    for dtype in (mx.float32, mx.float64):
        for record in (False, True):
            minimize_energy(
                mx.ones((1, 3), dtype=dtype),
                HarmonicWell([[0.0, 0.0, 0.0]]),
                method="l-bfgs-two-loop",
                max_steps=steps,
                record_trajectory=record,
            )
    plain32, recorded32, plain64, recorded64 = requests
    assert plain32 < plain64 < 2 * plain32
    # Both copies of each history widen. Host curvature pairs are always FP64.
    vectors = 2 * (steps + 1) + steps
    assert (recorded64 - plain64) - (recorded32 - plain32) == 2 * vectors * 3 * (8 - 4)


@pytest.mark.parametrize("method", ["l-bfgs", "conjugate_gradient"])
def test_selectable_minimizers_reduce_energy_and_force_norm(method):
    positions = np.array([[2.0, -1.0, 0.5], [-0.5, 1.5, -2.0]], dtype=np.float32)
    target = np.zeros_like(positions)

    result = minimize_energy(
        positions,
        HarmonicWell(target),
        method=method,
        max_steps=50,
        force_tolerance=1e-5,
    )

    assert result.method in {"l-bfgs", "conjugate-gradient"}
    assert result.steps <= 50
    assert np.asarray(result.energy_history)[-1] <= np.asarray(result.energy_history)[0]
    assert np.asarray(result.max_force_history)[-1] <= np.asarray(result.max_force_history)[0]
    assert np.asarray(result.energy) < 1e-8
    np.testing.assert_allclose(np.asarray(result.positions), target, atol=1e-4)


def test_l_bfgs_handles_neighbor_list_backed_force_terms():
    positions = np.array([[2.0, 2.0, 2.0], [3.0, 2.0, 2.0]], dtype=np.float32)
    cell = Cell.cubic(8.0)
    term = LennardJonesPotential(cutoff=3.0)
    neighbor_manager = NeighborListManager(cell, cutoff=3.0, skin=0.5)

    result = minimize_energy(
        positions,
        term,
        cell=cell,
        method="l-bfgs",
        max_steps=50,
        force_tolerance=1e-4,
        neighbor_manager=neighbor_manager,
    )

    assert np.asarray(result.energy) < 0.0
    assert result.steps <= 50
    assert np.isfinite(np.asarray(result.positions)).all()


def test_minimizer_rejects_unknown_method():
    with pytest.raises(ValueError, match="unknown minimization method"):
        minimize_energy([[0.0, 0.0, 0.0]], HarmonicWell([[0.0, 0.0, 0.0]]), method="magic")


@pytest.mark.parametrize("method", ["l-bfgs", "conjugate_gradient"])
def test_scipy_minimizer_does_not_duplicate_initial_x0_evaluation(method):
    class CountingHarmonicWell(HarmonicWell):
        def __init__(self, target):
            super().__init__(target)
            self.evaluated_points: list[np.ndarray] = []

        def energy_forces(self, positions, cell=None, pairs=None):
            self.evaluated_points.append(np.asarray(positions, dtype=np.float32).copy())
            return super().energy_forces(positions, cell=cell, pairs=pairs)

    positions = np.array([[2.0, -1.0, 0.5], [-0.5, 1.5, -2.0]], dtype=np.float32)
    target = np.zeros_like(positions)
    term = CountingHarmonicWell(target)

    result = minimize_energy(
        positions,
        term,
        method=method,
        max_steps=50,
        force_tolerance=1e-5,
    )

    assert len(term.evaluated_points) >= 2
    assert not np.array_equal(term.evaluated_points[0], term.evaluated_points[1])
    assert len(term.evaluated_points) == int(np.asarray(result.energy_history).shape[0])
    assert float(np.asarray(result.energy)) < 1e-8


@pytest.mark.parametrize(
    "method",
    ["steepest_descent", "conjugate_gradient", "l-bfgs", "l-bfgs-two-loop"],
)
def test_record_trajectory_defaults_to_none_when_disabled(method):
    positions = np.array([[1.5, -0.5, 0.25], [-0.25, 0.75, -1.0]], dtype=np.float32)
    target = np.zeros_like(positions)

    result = minimize_energy(
        positions,
        HarmonicWell(target),
        method=method,
        max_steps=20,
        step_size=0.2,
        force_tolerance=1e-4,
    )

    assert result.positions_history is None
    assert result.forces_history is None
    assert result.search_directions is None
    assert result.lbfgs_displacements is None
    assert result.lbfgs_gradient_diffs is None


@pytest.mark.parametrize(
    "method",
    ["steepest_descent", "conjugate_gradient", "l-bfgs", "l-bfgs-two-loop"],
)
def test_record_trajectory_tracks_positions_forces_directions_and_monotone_energy(method):
    positions = np.array([[2.0, -1.0, 0.5], [-0.5, 1.5, -2.0]], dtype=np.float32)
    target = np.zeros_like(positions)
    term = HarmonicWell(target)

    result = minimize_energy(
        positions,
        term,
        method=method,
        max_steps=80,
        step_size=0.2,
        force_tolerance=1e-5,
        record_trajectory=True,
    )

    assert result.steps >= 1
    assert result.converged
    assert result.positions_history is not None
    assert result.forces_history is not None
    assert result.search_directions is not None

    pos_hist = np.asarray(result.positions_history, dtype=np.float64)
    force_hist = np.asarray(result.forces_history, dtype=np.float64)
    dir_hist = np.asarray(result.search_directions, dtype=np.float64)
    energy_hist = np.asarray(result.energy_history, dtype=np.float64)

    n_recorded = result.steps + 1
    assert pos_hist.shape == (n_recorded, 2, 3)
    assert force_hist.shape == (n_recorded, 2, 3)
    assert dir_hist.shape == (result.steps, 2, 3)
    assert energy_hist.shape == (n_recorded,)

    np.testing.assert_allclose(pos_hist[0], positions, atol=1e-6)
    np.testing.assert_allclose(pos_hist[-1], np.asarray(result.positions), atol=1e-6)
    np.testing.assert_allclose(pos_hist[-1], target, atol=1e-4)
    assert np.all(np.diff(energy_hist) <= 0.0)

    # Every recorded search direction must point downhill relative to the force at that step.
    for step_idx in range(result.steps):
        assert float(np.sum(dir_hist[step_idx] * force_hist[step_idx])) > 0.0

    if method in {"l-bfgs", "l-bfgs-two-loop"}:
        assert result.lbfgs_displacements is not None
        assert result.lbfgs_gradient_diffs is not None
        assert len(result.lbfgs_displacements) == len(result.lbfgs_gradient_diffs)
        assert len(result.lbfgs_displacements) >= 1
        for s_k, y_k in zip(result.lbfgs_displacements, result.lbfgs_gradient_diffs, strict=True):
            assert s_k.dtype == np.float64
            assert y_k.dtype == np.float64
            assert float(np.dot(s_k, y_k)) > 0.0
    else:
        assert result.lbfgs_displacements is None
        assert result.lbfgs_gradient_diffs is None


@pytest.mark.parametrize(
    "method",
    ["steepest_descent", "conjugate_gradient", "l-bfgs", "l-bfgs-two-loop"],
)
def test_record_trajectory_zero_steps_returns_valid_shapes(method):
    positions = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    result = minimize_energy(
        positions,
        HarmonicWell(positions),
        method=method,
        max_steps=0,
        record_trajectory=True,
    )

    assert result.steps == 0
    assert result.converged
    assert result.positions_history is not None
    assert result.forces_history is not None
    assert result.search_directions is not None
    assert result.positions_history.shape == (1, 1, 3)
    assert result.forces_history.shape == (1, 1, 3)
    assert result.search_directions.shape == (0, 1, 3)
    np.testing.assert_allclose(np.asarray(result.positions_history[0]), positions, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(result.positions_history[-1]),
        np.asarray(result.positions),
        atol=1e-6,
    )
    if method in {"l-bfgs", "l-bfgs-two-loop"}:
        assert result.lbfgs_displacements == ()
        assert result.lbfgs_gradient_diffs == ()


def test_lbfgs_two_loop_matches_scipy_and_beats_steepest_descent_on_rosenbrock():
    start = np.array([[-1.2, 1.0, 0.0]], dtype=np.float32)
    term = Rosenbrock2D()

    two_loop = minimize_energy(
        start,
        term,
        method="l-bfgs-two-loop",
        max_steps=200,
        force_tolerance=1e-4,
        history_size=5,
        record_trajectory=True,
    )
    scipy_ref = minimize_energy(
        start,
        term,
        method="l-bfgs",
        max_steps=200,
        force_tolerance=1e-4,
    )
    steepest = minimize_energy(
        start,
        term,
        method="steepest_descent",
        max_steps=400,
        step_size=1e-3,
        force_tolerance=1e-4,
    )

    assert two_loop.method == "l-bfgs-two-loop"
    assert two_loop.converged
    assert abs(float(np.asarray(two_loop.energy)) - float(np.asarray(scipy_ref.energy))) <= 1e-5
    np.testing.assert_allclose(np.asarray(two_loop.positions)[0], [1.0, 1.0, 0.0], atol=1e-3)
    assert two_loop.steps < steepest.steps // 4
    assert np.all(np.diff(np.asarray(two_loop.energy_history, dtype=np.float64)) <= 0.0)

    assert two_loop.lbfgs_displacements is not None
    assert two_loop.lbfgs_gradient_diffs is not None
    assert len(two_loop.lbfgs_displacements) == len(two_loop.lbfgs_gradient_diffs)
    assert len(two_loop.lbfgs_displacements) >= 5
    for s_k, y_k in zip(two_loop.lbfgs_displacements, two_loop.lbfgs_gradient_diffs, strict=True):
        assert s_k.dtype == np.float64
        assert y_k.dtype == np.float64
        assert float(np.dot(s_k, y_k)) > 0.0


@pytest.mark.parametrize(
    "start",
    [
        np.array([[-0.2, 0.5, 0.0]], dtype=np.float32),
        np.array([[0.5, 0.2, 0.0]], dtype=np.float32),
        np.array([[-0.9, 1.0, 0.0]], dtype=np.float32),
    ],
)
def test_lbfgs_two_loop_matches_scipy_and_beats_steepest_descent_on_muller_brown(start):
    term = MullerBrown2D()

    two_loop = minimize_energy(
        start,
        term,
        method="l-bfgs-two-loop",
        max_steps=200,
        force_tolerance=1e-4,
        history_size=5,
        record_trajectory=True,
    )
    scipy_ref = minimize_energy(
        start,
        term,
        method="l-bfgs",
        max_steps=200,
        force_tolerance=1e-4,
    )
    steepest = minimize_energy(
        start,
        term,
        method="steepest_descent",
        max_steps=300,
        step_size=1e-4,
        force_tolerance=1e-4,
    )

    # Exact FP64 energy agrees well below 1e-5, and raw FP32 energy agrees within
    # max(1e-5, 1 float32 ULP) at |E| ~ 146.7 where 1 ULP is 1.526e-5.
    exact_two_loop = MullerBrown2D.exact_energy_f64(np.asarray(two_loop.positions)[0])
    exact_scipy = MullerBrown2D.exact_energy_f64(np.asarray(scipy_ref.positions)[0])
    assert abs(exact_two_loop - exact_scipy) <= 1e-5
    f32_ulp = abs(float(np.spacing(np.float32(np.asarray(scipy_ref.energy)))))
    assert abs(float(np.asarray(two_loop.energy)) - float(np.asarray(scipy_ref.energy))) <= max(
        1e-5,
        f32_ulp,
    )
    assert two_loop.steps < steepest.steps // 4
    assert np.all(np.diff(np.asarray(two_loop.energy_history, dtype=np.float64)) <= 0.0)
    assert two_loop.positions_history is not None
    np.testing.assert_allclose(np.asarray(two_loop.positions_history[0]), start, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(two_loop.positions_history[-1]),
        np.asarray(two_loop.positions),
        atol=1e-6,
    )

    assert two_loop.lbfgs_displacements is not None
    assert two_loop.lbfgs_gradient_diffs is not None
    assert len(two_loop.lbfgs_displacements) == len(two_loop.lbfgs_gradient_diffs)
    assert len(two_loop.lbfgs_displacements) >= 2
    for s_k, y_k in zip(two_loop.lbfgs_displacements, two_loop.lbfgs_gradient_diffs, strict=True):
        assert s_k.dtype == np.float64
        assert y_k.dtype == np.float64
        assert float(np.dot(s_k, y_k)) > 0.0


@pytest.mark.parametrize("method", ["l-bfgs", "l-bfgs-two-loop"])
@pytest.mark.parametrize(
    ("straddling", "translated"),
    [
        # Attractive dimer where atom 0 crosses the x=8.0 periodic face into x~0.17.
        (
            np.array([[7.98, 4.0, 4.0], [1.48, 4.0, 4.0]], dtype=np.float32),
            np.array([[3.98, 4.0, 4.0], [5.48, 4.0, 4.0]], dtype=np.float32),
        ),
        # Repulsive overlapping dimer straddling the x=0/8 periodic face.
        (
            np.array([[7.95, 4.0, 4.0], [0.80, 4.0, 4.0]], dtype=np.float32),
            np.array([[3.95, 4.0, 4.0], [4.80, 4.0, 4.0]], dtype=np.float32),
        ),
    ],
)
def test_periodic_boundary_crossing_dimer_converges_cleanly(method, straddling, translated):
    cell = Cell.cubic(8.0)
    term = LennardJonesPotential(cutoff=3.0)
    nm_straddling = NeighborListManager(cell, cutoff=3.0, skin=0.5)
    nm_translated = NeighborListManager(cell, cutoff=3.0, skin=0.5)

    res_straddling = minimize_energy(
        straddling,
        term,
        cell=cell,
        method=method,
        max_steps=100,
        force_tolerance=1e-4,
        neighbor_manager=nm_straddling,
        record_trajectory=True,
    )
    res_translated = minimize_energy(
        translated,
        term,
        cell=cell,
        method=method,
        max_steps=100,
        force_tolerance=1e-4,
        neighbor_manager=nm_translated,
        record_trajectory=True,
    )

    assert res_straddling.converged
    assert res_translated.converged
    assert res_straddling.convergence_reason == "force_tolerance"
    assert (
        abs(float(np.asarray(res_straddling.energy)) - float(np.asarray(res_translated.energy)))
        <= 1e-5
    )

    final_pos = np.asarray(res_straddling.positions, dtype=np.float64)
    assert np.all(final_pos >= 0.0) and np.all(final_pos < 8.0)
    min_img_dist = float(
        np.linalg.norm(
            np.asarray(
                cell.minimum_image(res_straddling.positions[1] - res_straddling.positions[0]),
                dtype=np.float64,
            )
        )
    )
    assert abs(min_img_dist - 2.0 ** (1.0 / 6.0)) <= 1e-4

    # Recorded displacements must stay continuous without periodic box-length jumps.
    assert res_straddling.positions_history is not None
    assert res_straddling.lbfgs_displacements is not None
    assert res_straddling.lbfgs_gradient_diffs is not None
    np.testing.assert_allclose(
        np.asarray(res_straddling.positions_history[0]),
        straddling,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(res_straddling.positions_history[-1]),
        np.asarray(res_straddling.positions),
        atol=1e-6,
    )
    assert np.all(np.diff(np.asarray(res_straddling.energy_history, dtype=np.float64)) <= 0.0)
    assert len(res_straddling.lbfgs_displacements) >= 1
    for s_k, y_k in zip(
        res_straddling.lbfgs_displacements,
        res_straddling.lbfgs_gradient_diffs,
        strict=True,
    ):
        assert float(np.max(np.abs(s_k))) < 2.0
        assert float(np.dot(s_k, y_k)) > 0.0


def test_minimizer_validates_history_size_and_record_trajectory():
    pos = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    term = HarmonicWell(np.zeros_like(pos))

    with pytest.raises(ValueError, match="history_size"):
        minimize_energy(pos, term, history_size=0)
    with pytest.raises(ValueError, match="history_size"):
        minimize_energy(pos, term, history_size=True)
    with pytest.raises(TypeError, match="record_trajectory"):
        minimize_energy(pos, term, record_trajectory="yes")  # type: ignore[arg-type]


def test_lbfgs_math_shared_helper_and_decoupling():
    assert _geometry_math._lbfgs_direction is _lbfgs_math._lbfgs_direction
    assert _geometry_math._search_direction is _lbfgs_math._search_direction
    assert _geometry_math._valid_lbfgs_pair is _lbfgs_math._valid_lbfgs_pair

    minimize_src = (
        Path(__file__).resolve().parents[1] / "src" / "mlx_atomistic" / "minimize.py"
    )
    tree = ast.parse(minimize_src.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("mlx_atomistic.dft")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("mlx_atomistic.dft")

    # Non-positive or non-finite curvature pairs must be rejected cleanly.
    s_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    assert _lbfgs_math._valid_lbfgs_pair(s_vec, np.array([2.0, 0.0, 0.0]))
    assert not _lbfgs_math._valid_lbfgs_pair(s_vec, np.array([-1.0, 0.0, 0.0]))
    assert not _lbfgs_math._valid_lbfgs_pair(s_vec, np.array([0.0, 0.0, 0.0]))
    assert not _lbfgs_math._valid_lbfgs_pair(s_vec, np.array([np.nan, 0.0, 0.0]))

    # Corrupted history with non-descent direction falls back to steepest descent.
    forces = np.array([[1.0, -2.0, 0.5]], dtype=np.float64)
    fallback = _lbfgs_math._search_direction(
        -forces,
        forces,
        optimizer="lbfgs",
        s_history=[np.array([1.0, 0.0, 0.0])],
        y_history=[np.array([-1.0, 0.0, 0.0])],
    )
    np.testing.assert_allclose(fallback, forces)


class _PeriodicHarmonicTether:
    name = "periodic_harmonic_tether"
    supports_virial = False

    def __init__(self, target, stiffness: float = 1.0):
        self.target = np.asarray(target, dtype=np.float32)
        self.stiffness = float(stiffness)

    def energy_forces(self, positions, cell=None, pairs=None):
        target = mx.array(self.target, dtype=positions.dtype)
        displacement = positions - target
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        energy = 0.5 * self.stiffness * mx.sum(displacement * displacement)
        return energy, -self.stiffness * displacement


class _AnisotropicHarmonic:
    name = "anisotropic_harmonic"
    supports_virial = False

    def __init__(self, target, weights):
        self.target = np.asarray(target, dtype=np.float32)
        self.weights = np.asarray(weights, dtype=np.float32)

    def energy_forces(self, positions, cell=None, pairs=None):
        target = mx.array(self.target, dtype=positions.dtype)
        weights = mx.array(self.weights, dtype=positions.dtype)
        displacement = positions - target
        energy = 0.5 * mx.sum(weights * displacement * displacement)
        return energy, -weights * displacement


class _NaNEnergyZeroForces:
    name = "nan_energy_zero_forces"
    supports_virial = False

    def energy_forces(self, positions, cell=None, pairs=None):
        return mx.array(float("nan"), dtype=positions.dtype), mx.zeros_like(positions)


@pytest.mark.parametrize("method", ["l-bfgs", "conjugate_gradient"])
def test_neighbor_manager_check_interval_enforced_during_minimization_and_restored(method):
    # Two atoms start 3.8 A apart (outside cutoff + skin = 3.5 A, so pair_count == 0)
    # with a tether pulling them toward 0.2 A separation. Without check_interval=1
    # during minimization, check_interval=10 would miss the LJ core and let them overlap.
    cell = Cell.cubic(10.0)
    start = np.array([[3.1, 5.0, 5.0], [6.9, 5.0, 5.0]], dtype=np.float32)
    tether_target = np.array([[4.9, 5.0, 5.0], [5.1, 5.0, 5.0]], dtype=np.float32)
    lj = LennardJonesPotential(cutoff=3.0)
    tether = _PeriodicHarmonicTether(tether_target, stiffness=2.0)
    terms = (lj, tether)

    neighbor_manager = NeighborListManager(
        cell,
        cutoff=3.0,
        skin=0.5,
        check_interval=10,
    )
    neighbor_manager.update(mx.array(start))
    assert neighbor_manager.neighbor_list is not None
    assert int(neighbor_manager.neighbor_list.pair_count) == 0

    result = minimize_energy(
        start,
        terms,
        cell=cell,
        method=method,
        max_steps=100,
        force_tolerance=5e-3,
        neighbor_manager=neighbor_manager,
    )
    reference = minimize_energy(
        start,
        terms,
        cell=cell,
        method=method,
        max_steps=100,
        force_tolerance=5e-3,
    )

    assert neighbor_manager.check_interval == 10
    assert neighbor_manager.updates_since_check == 0
    assert result.converged
    assert abs(float(np.asarray(result.energy)) - float(np.asarray(reference.energy))) <= 1e-4

    sep = float(
        np.linalg.norm(
            np.asarray(
                cell.minimum_image(result.positions[1] - result.positions[0]),
                dtype=np.float64,
            )
        )
    )
    assert sep > 0.95
    assert neighbor_manager.neighbor_list is not None
    assert int(neighbor_manager.neighbor_list.pair_count) >= 1


@pytest.mark.parametrize("method", ["l-bfgs-two-loop", "conjugate_gradient"])
def test_gentle_harmonic_at_large_coordinate_expands_past_float32_ulp(method):
    # At x = 200.0, 1 float32 ULP is 1.526e-5. With stiffness 1e-4 and dx = 0.05,
    # the initial force is 5e-6 (< 0.5 ULP), so alpha = 1.0 quantizes to x0 unless
    # the line search doubles alpha before declaring quantization failure.
    start = np.array([[200.0, 0.0, 0.0]], dtype=np.float32)
    target = np.array([[200.05, 0.0, 0.0]], dtype=np.float32)
    term = _AnisotropicHarmonic(target, weights=[[1e-4, 1e-4, 1e-4]])

    result = minimize_energy(
        start,
        term,
        method=method,
        max_steps=50,
        force_tolerance=1e-7,
        record_trajectory=True,
    )

    assert result.steps >= 1
    assert result.converged
    np.testing.assert_allclose(np.asarray(result.positions), target, atol=1e-3)
    assert np.all(np.diff(np.asarray(result.energy_history, dtype=np.float64)) <= 0.0)


def test_conjugate_gradient_converges_on_strongly_anisotropic_quadratic():
    start = np.array([[1.5, -1.2, 0.8]], dtype=np.float32)
    target = np.zeros_like(start)
    term = _AnisotropicHarmonic(target, weights=[[1e3, 1e-1, 10.0]])

    result = minimize_energy(
        start,
        term,
        method="conjugate_gradient",
        max_steps=100,
        force_tolerance=1e-4,
        record_trajectory=True,
    )

    assert result.converged
    assert float(np.asarray(result.energy)) < 1e-6
    np.testing.assert_allclose(np.asarray(result.positions), target, atol=1e-3)
    assert np.all(np.diff(np.asarray(result.energy_history, dtype=np.float64)) <= 0.0)


@pytest.mark.parametrize(
    "method",
    ["steepest_descent", "conjugate_gradient", "l-bfgs", "l-bfgs-two-loop"],
)
@pytest.mark.parametrize("record_trajectory", [False, True])
def test_non_finite_energy_or_positions_never_report_converged(method, record_trajectory):
    pos = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    nan_energy_res = minimize_energy(
        pos,
        _NaNEnergyZeroForces(),
        method=method,
        max_steps=10,
        force_tolerance=1e-3,
        record_trajectory=record_trajectory,
    )
    assert not nan_energy_res.converged
    assert nan_energy_res.convergence_reason == "non_finite"
    assert nan_energy_res.steps == 0

    nan_pos = np.array([[np.nan, 0.0, 0.0]], dtype=np.float32)
    nan_pos_res = minimize_energy(
        nan_pos,
        HarmonicWell(pos),
        method=method,
        max_steps=10,
        force_tolerance=1e-3,
        record_trajectory=record_trajectory,
    )
    assert not nan_pos_res.converged
    assert nan_pos_res.convergence_reason == "non_finite"
    assert nan_pos_res.steps == 0


class _RefusedGeometryError(ValueError):
    rejects_trial_geometry = True


class _WellWithForbiddenRegion:
    """A harmonic well that raises an error for every displacement above 0.12 Angstrom."""

    name = "forbidden_region"
    limit = 0.12
    center = np.array([[0.5, 0.0, 0.0]])

    def __init__(self, error=_RefusedGeometryError):
        self.error, self.calls, self.refused = error, 0, 0

    def energy_forces(self, positions, cell=None, pairs=None):
        self.calls += 1
        x = positions - mx.array(self.center, dtype=positions.dtype)
        if float(mx.max(mx.abs(x)).item()) > self.limit:
            self.refused += 1
            raise self.error("outside of the region")
        stiffness = mx.array([[40.0, 10.0, 20.0]], dtype=positions.dtype)
        return 0.5 * mx.sum(stiffness * x * x), -stiffness * x


_ALL_METHODS = ("steepest_descent", "conjugate-gradient", "l-bfgs", "l-bfgs-two-loop")
# The first step of every method crosses the well and ends outside of the region.
_NEAR_THE_EDGE = mx.array(
    _WellWithForbiddenRegion.center + [[0.10, 0.05, -0.05]], dtype=mx.float64
)


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("method", _ALL_METHODS)
def test_trial_steps_back_from_a_refused_geometry(method, record):
    """A refused trial shortens the step, and no such geometry is accepted."""
    term = _WellWithForbiddenRegion()
    result = minimize_energy(
        _NEAR_THE_EDGE,
        term,
        method=method,
        step_size=0.5,
        force_tolerance=1e-4,
        record_trajectory=record,
    )
    assert term.refused > 0
    assert result.converged
    np.testing.assert_allclose(np.asarray(result.positions), term.center, atol=1e-5)
    assert np.all(np.isfinite(np.asarray(result.energy_history)))
    if record:
        visited = np.asarray(result.positions_history) - term.center
        assert np.max(np.abs(visited)) <= term.limit


@pytest.mark.parametrize("method", _ALL_METHODS)
def test_only_a_refused_trial_is_forgiven(method):
    """The starting geometry and every other error still stop the run."""
    outside = _WellWithForbiddenRegion()
    with pytest.raises(_RefusedGeometryError, match="outside of the region"):
        minimize_energy(np.array([[9.0, 0.0, 0.0]]), outside, method=method)
    assert outside.calls == 1
    other = _WellWithForbiddenRegion(error=ValueError)
    with pytest.raises(ValueError, match="outside of the region"):
        minimize_energy(_NEAR_THE_EDGE, other, method=method, step_size=0.5)
    assert other.calls > 1


class _SlopeWithNearbyWall:
    """A constant force of 0.01 kJ/mol/Angstrom toward a wall 1e-10 Angstrom away.

    The offset is the total energy of a molecule. Its float64 spacing of 6e-11 kJ/mol hides the
    energy change of a step that ends just behind the wall.
    """

    name = "slope_with_wall"
    limit = 1e-10
    offset = -294581.0
    force = 0.01

    def __init__(self):
        self.refused = 0

    def energy_forces(self, positions, cell=None, pairs=None):
        x = positions[0, 0]
        if float(x.item()) > self.limit:
            self.refused += 1
            raise _RefusedGeometryError("behind the wall")
        forces = mx.array([[self.force, 0.0, 0.0]], dtype=positions.dtype)
        return self.offset - self.force * x, forces


@pytest.mark.parametrize("method", _ALL_METHODS)
def test_a_large_total_energy_does_not_hide_a_refused_trial(method):
    """The optimizer stays in front of the wall although it cannot see any energy change."""
    term = _SlopeWithNearbyWall()
    result = minimize_energy(mx.zeros((1, 3), dtype=mx.float64), term, method=method, step_size=1.0)
    assert term.refused > 0
    assert not result.converged
    assert float(np.asarray(result.positions)[0, 0]) <= term.limit
    assert float(np.asarray(result.energy)) == pytest.approx(term.offset, abs=1e-9)


@pytest.mark.parametrize("method", ["conjugate-gradient", "l-bfgs"])
def test_a_refused_final_point_falls_back_to_the_accepted_one(method, monkeypatch):
    """No result of SciPy can turn a refused geometry into the answer or into a crash."""

    def accept_a_refused_point(fun, x0, callback, **_):
        fun(x0 + [0.0, 0.0, 0.01])
        callback(x0 + [0.0, 0.0, 0.01])
        return SimpleNamespace(x=x0 + [1.0, 0.0, 0.0], success=True, nit=1, message="")

    monkeypatch.setattr(minimize_module, "scipy_minimize", accept_a_refused_point)
    result = minimize_energy(_NEAR_THE_EDGE, _WellWithForbiddenRegion(), method=method)
    accepted = np.asarray(_NEAR_THE_EDGE) + [0.0, 0.0, 0.01]
    np.testing.assert_allclose(np.asarray(result.positions), accepted, atol=1e-15)
    assert (result.converged, result.convergence_reason) == (False, "line_search_failed")
    energy, forces = _WellWithForbiddenRegion().energy_forces(result.positions)
    assert float(np.asarray(result.energy)) == float(np.asarray(energy))
    assert float(np.asarray(result.max_force_history)[-1]) == np.max(np.abs(np.asarray(forces)))


def test_minimizer_rejects_non_finite_bool_and_empty_inputs():
    pos = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    term = HarmonicWell(np.zeros_like(pos))

    with pytest.raises(ValueError, match="max_steps"):
        minimize_energy(pos, term, max_steps=True)
    with pytest.raises(ValueError, match="max_steps"):
        minimize_energy(pos, term, max_steps=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="step_size"):
        minimize_energy(pos, term, step_size=float("nan"))
    with pytest.raises(ValueError, match="step_size"):
        minimize_energy(pos, term, step_size=float("inf"))
    with pytest.raises(ValueError, match="step_size"):
        minimize_energy(pos, term, step_size=True)
    with pytest.raises(ValueError, match="min_step_size"):
        minimize_energy(pos, term, min_step_size=float("nan"))
    with pytest.raises(ValueError, match="force_tolerance"):
        minimize_energy(pos, term, force_tolerance=float("nan"))
    with pytest.raises(ValueError, match="force_tolerance"):
        minimize_energy(pos, term, force_tolerance=True)
    with pytest.raises(ValueError, match="backtracking"):
        minimize_energy(pos, term, backtracking=float("nan"))
    with pytest.raises(ValueError, match="backtracking"):
        minimize_energy(pos, term, backtracking=True)
    with pytest.raises(ValueError, match="at least one particle"):
        minimize_energy(np.zeros((0, 3), dtype=np.float32), term)


def test_periodic_conjugate_gradient_uses_native_unwrapped_engine():
    cell = Cell.cubic(8.0)
    term = LennardJonesPotential(cutoff=3.0)
    straddling = np.array([[7.98, 4.0, 4.0], [1.48, 4.0, 4.0]], dtype=np.float32)
    translated = np.array([[3.98, 4.0, 4.0], [5.48, 4.0, 4.0]], dtype=np.float32)

    res_straddling = minimize_energy(
        straddling,
        term,
        cell=cell,
        method="conjugate_gradient",
        max_steps=100,
        force_tolerance=1e-4,
    )
    res_translated = minimize_energy(
        translated,
        term,
        cell=cell,
        method="conjugate_gradient",
        max_steps=100,
        force_tolerance=1e-4,
    )

    assert res_straddling.converged
    assert res_translated.converged
    assert res_straddling.positions_history is None
    assert (
        abs(float(np.asarray(res_straddling.energy)) - float(np.asarray(res_translated.energy)))
        <= 1e-5
    )
    assert np.all(np.diff(np.asarray(res_straddling.energy_history, dtype=np.float64)) <= 0.0)


