"""Tests for DihedralCV and PeriodicTorsionBiasPotential umbrella restraints."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling import (
    CollectiveVariable,
    DihedralCV,
    PeriodicTorsionBiasPotential,
    evaluate_umbrella_bias_matrix,
    run_umbrella_window,
    wrap_periodic_angle,
)
from mlx_atomistic.forcefields import HarmonicBondPotential
from mlx_atomistic.md import LangevinThermostat, SimulationConfig
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.runner import configure_prepared_pme
from mlx_atomistic.prep.topology_import import import_amber_prmtop
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K, DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL
from tests.helpers.metal import metal_device

AMBER_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "amber"
EXPLICIT_PRMTOP = AMBER_FIXTURES / "alanine-dipeptide-explicit.prmtop"
EXPLICIT_INPCRD = AMBER_FIXTURES / "alanine-dipeptide-explicit.inpcrd"


def _chain(degrees: float, *, rotated: bool = False, seed: int = 11) -> np.ndarray:
    """Build five atoms whose first torsion equals ``degrees`` in IUPAC convention."""

    def place(a, b, c, length, bend, torsion):
        axis = (c - b) / np.linalg.norm(c - b)
        normal = np.cross(b - a, axis)
        normal /= np.linalg.norm(normal)
        side = np.cross(normal, axis)
        # In IUPAC convention, positive torsion rotates k->m clockwise around k->j
        # (equivalently right-handed around j->k).
        around = np.cos(torsion) * side + np.sin(torsion) * normal
        return c + length * (-np.cos(bend) * axis + np.sin(bend) * around)

    points = [np.array([0.0, 1.4, 0.0]), np.zeros(3), np.array([1.5, 0.0, 0.0])]
    points.append(place(*points, 1.35, np.radians(115.0), np.radians(degrees)))
    points.append(place(*points[1:], 1.45, np.radians(110.0), np.pi / 3.0))
    chain = np.asarray(points, dtype=np.float64)
    if rotated:
        matrix, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
        if np.linalg.det(matrix) < 0.0:
            matrix[:, 0] *= -1.0
        chain = chain @ matrix.T
    return (chain + 5.0).astype(np.float32)


def _iupac_angle_fp64(positions: np.ndarray) -> float:
    """Independent FP64 IUPAC/OpenMM dihedral angle."""

    b1 = positions[1] - positions[0]
    b2 = positions[2] - positions[1]
    b3 = positions[3] - positions[2]
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    b2_hat = b2 / np.linalg.norm(b2)
    angle = float(np.arctan2(np.dot(np.cross(n1, n2), b2_hat), np.dot(n1, n2)))
    if angle >= np.pi:
        angle -= 2.0 * np.pi
    return angle


def _fd_forces(energy_fn, positions: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    forces = np.zeros_like(positions, dtype=np.float64)
    for idx in np.ndindex(positions.shape):
        shift = np.zeros_like(positions, dtype=np.float64)
        shift[idx] = eps
        forces[idx] = -(energy_fn(positions + shift) - energy_fn(positions - shift)) / (2.0 * eps)
    return forces


def test_dihedral_cv_protocol_and_validation():
    cv1 = DihedralCV([0, 1, 2, 3], name="phi")
    assert isinstance(cv1, CollectiveVariable)
    assert cv1.dim == 1
    assert cv1.periodic is True
    assert cv1.period == pytest.approx(2.0 * np.pi)
    assert cv1.active_atoms == (0, 1, 2, 3)

    cv2 = DihedralCV([[4, 6, 8, 14], [6, 8, 14, 16]], name="phi_psi")
    assert cv2.dim == 2
    assert cv2.active_atoms == (4, 6, 8, 14, 16)

    for bad in ([0, 1, 2], [0, 1, 1, 3], [-1, 1, 2, 3], [0.0, 1.0, 2.0, 3.0], []):
        with pytest.raises(ValueError):
            DihedralCV(bad)

    with pytest.raises(ValueError):
        cv2.evaluate(mx.zeros((10, 3), dtype=mx.float32))


@pytest.mark.parametrize(
    ("positions", "expected_rad"),
    [
        ([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], 0.0),
        ([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]], np.pi / 2.0),
        ([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, -1.0]], -np.pi / 2.0),
        ([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, -1.0, 0.0]], -np.pi),
    ],
)
def test_dihedral_cv_iupac_sign_on_canonical_geometries(positions, expected_rad):
    cv = DihedralCV([0, 1, 2, 3])
    coords = mx.array(np.asarray(positions, dtype=np.float32))
    angle = float(np.asarray(cv.evaluate(coords))[0])
    assert -np.pi <= angle < np.pi
    assert angle == pytest.approx(expected_rad, abs=1e-6)


def test_dihedral_cv_periodic_minimum_image_wrapping():
    cv = DihedralCV([0, 1, 2, 3])
    box = 10.0
    cell = Cell.cubic(box)
    raw = np.array(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 0.2, 1.2]],
        dtype=np.float32,
    )
    shifted = raw + np.array([[box, -box, 0.0], [0.0, box, 0.0], [-box, 0.0, box], [0.0, 0.0, 0.0]])
    angle_raw = np.asarray(cv.evaluate(mx.array(raw), cell=cell))
    angle_shifted = np.asarray(cv.evaluate(mx.array(shifted.astype(np.float32)), cell=cell))
    np.testing.assert_allclose(angle_shifted, angle_raw, atol=1e-5)


def test_wrap_periodic_angle_supports_mlx_numpy_and_scalar():
    scalar = wrap_periodic_angle(np.pi)
    assert isinstance(scalar, float)
    assert scalar == pytest.approx(-np.pi, abs=1e-12)

    angles_np = np.array([-3.0 * np.pi, -np.pi, 0.0, np.pi, 2.5 * np.pi], dtype=np.float64)
    wrapped_np = wrap_periodic_angle(angles_np)
    assert isinstance(wrapped_np, np.ndarray)
    assert np.all((wrapped_np >= -np.pi) & (wrapped_np < np.pi))
    np.testing.assert_allclose(wrapped_np, [-np.pi, -np.pi, 0.0, -np.pi, 0.5 * np.pi], atol=1e-12)

    wrapped_mx = wrap_periodic_angle(mx.array(angles_np.astype(np.float32)))
    assert isinstance(wrapped_mx, mx.array)
    wrapped_mx_np = np.asarray(wrapped_mx, dtype=np.float64)
    assert np.all((wrapped_mx_np >= -np.pi) & (wrapped_mx_np < np.pi))
    # In FP32, -pi and +pi differ by ~1e-7 in sin(-pi), so compare on S^1.
    np.testing.assert_allclose(np.cos(wrapped_mx_np), np.cos(wrapped_np), atol=1e-5)
    np.testing.assert_allclose(np.sin(wrapped_mx_np), np.sin(wrapped_np), atol=1e-5)

    # Exact +-float32(pi) must clamp inside FP64 [-pi, pi) with unit derivative.
    from mlx_atomistic._dihedral_geometry import _clamp_half_open_pi_mx

    exact_pi = mx.array(np.array([np.pi, -np.pi], dtype=np.float32))
    clamped = np.asarray(_clamp_half_open_pi_mx(exact_pi), dtype=np.float64)
    assert np.all((clamped >= -np.pi) & (clamped < np.pi))
    np.testing.assert_allclose(clamped, [-np.pi, -np.pi], atol=1e-6)
    grad_pi = np.asarray(mx.grad(lambda x: mx.sum(_clamp_half_open_pi_mx(x)))(exact_pi))
    np.testing.assert_allclose(grad_pi, [1.0, 1.0], atol=1e-6)


@pytest.mark.parametrize("form", ["cosine", "harmonic"])
def test_near_collinear_and_collinear_torsions_produce_exact_zero_force(form):
    cv = DihedralCV([0, 1, 2, 3])
    bias = PeriodicTorsionBiasPotential(cv=cv, centers=[0.5], force_constants=[50.0], form=form)

    collinear = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.5, 0.0, 0.0]],
        dtype=np.float32,
    )
    e0, f0 = bias.energy_forces(mx.array(collinear))
    assert np.isfinite(float(e0))
    np.testing.assert_array_equal(np.asarray(f0), 0.0)

    # |cross| ~ 1.5e-7 so |cross|^2 ~ 2.25e-14 <= 1e-12. Without masking this spikes.
    near_collinear = np.array(
        [[0.0, 1e-7, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.5, 0.0, 1e-7]],
        dtype=np.float32,
    )
    e1, f1 = bias.energy_forces(mx.array(near_collinear))
    assert np.isfinite(float(e1))
    np.testing.assert_array_equal(np.asarray(f1), 0.0)


@pytest.mark.parametrize("form", ["cosine", "harmonic"])
@pytest.mark.parametrize("offset", [0.0, 1e-7, 1e-10, 1e-15, 1e-20])
def test_collinear_and_near_collinear_autograd_has_no_nan_or_spike(form, offset):
    cv = DihedralCV([0, 1, 2, 3])
    bias = PeriodicTorsionBiasPotential(cv=cv, centers=[0.5], force_constants=[50.0], form=form)
    coords = mx.array(
        np.array(
            [[0.0, offset, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.5, 0.0, offset]],
            dtype=np.float32,
        )
    )
    energy, forces = bias.energy_forces(coords)
    grad_forces = -mx.grad(lambda x: bias.potential_energy(x))(coords)
    assert np.isfinite(float(energy))
    assert np.all(np.isfinite(np.asarray(forces)))
    assert np.all(np.isfinite(np.asarray(grad_forces)))
    np.testing.assert_array_equal(np.asarray(forces), 0.0)
    np.testing.assert_array_equal(np.asarray(grad_forces), 0.0)


def test_bias_wraps_large_centers_and_validates_energy_forces_inputs():
    cv = DihedralCV([0, 1, 2, 3])
    large_center = 1e6
    wrapped_center = float(wrap_periodic_angle(large_center))
    bias_large = PeriodicTorsionBiasPotential(
        cv=cv, centers=[large_center], force_constants=[25.0], form="cosine"
    )
    bias_wrapped = PeriodicTorsionBiasPotential(
        cv=cv, centers=[wrapped_center], force_constants=[25.0], form="cosine"
    )
    positions = mx.array(_chain(45.0, rotated=True))
    e_large, f_large = bias_large.energy_forces(positions)
    e_wrap, f_wrap = bias_wrapped.energy_forces(positions)
    assert float(e_large) == pytest.approx(float(e_wrap), abs=1e-5)
    np.testing.assert_allclose(np.asarray(f_large), np.asarray(f_wrap), atol=1e-5)
    theta = np.asarray(cv.evaluate(positions), dtype=np.float64)
    assert float(bias_large.bias_energy_from_cv(theta)) == pytest.approx(
        float(bias_wrapped.bias_energy_from_cv(theta)), abs=1e-12
    )

    with pytest.raises(ValueError, match="shape"):
        bias_large.energy_forces(mx.zeros((4, 2), dtype=mx.float32))
    with pytest.raises(ValueError, match="atom index"):
        bias_large.energy_forces(mx.zeros((3, 3), dtype=mx.float32))


def test_evaluate_trajectory_strict_half_open_bounds_at_180_degrees():
    cv = DihedralCV([0, 1, 2, 3])
    planar_trans = np.array(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, -1.0, 0.0]],
        dtype=np.float32,
    )
    angles = cv.evaluate_trajectory(planar_trans[None, :, :])
    assert angles.shape == (1, 1)
    assert angles.dtype == np.float64
    assert np.all((angles >= -np.pi) & (angles < np.pi))
    assert float(angles[0, 0]) == pytest.approx(-np.pi, abs=1e-6)


@pytest.mark.parametrize("form", ["cosine", "harmonic"])
@pytest.mark.parametrize("degrees", [0.0, 179.5, -90.0, 60.0, 135.0])
def test_bias_energy_forces_match_fd_and_autograd_and_numpy(form, degrees):
    cv = DihedralCV([[0, 1, 2, 3], [1, 2, 3, 4]], name="pair")
    centers = [0.25, -0.8]
    force_constants = [25.0, 15.0]
    bias = PeriodicTorsionBiasPotential(
        cv=cv,
        centers=centers,
        force_constants=force_constants,
        form=form,
    )
    positions = _chain(degrees, rotated=True, seed=19)
    exact = positions.astype(np.float64)

    def ref_energy(p: np.ndarray) -> float:
        t0 = _iupac_angle_fp64(p[:4])
        t1 = _iupac_angle_fp64(p[1:5])
        thetas = np.array([t0, t1], dtype=np.float64)
        delta = np.array(wrap_periodic_angle(thetas - np.array(centers)), dtype=np.float64)
        ks = np.array(force_constants, dtype=np.float64)
        if form == "cosine":
            return float(np.sum(ks * (1.0 - np.cos(thetas - np.array(centers)))))
        return float(np.sum(0.5 * ks * delta * delta))

    energy, forces = bias.energy_forces(mx.array(positions))
    pot_energy = bias.potential_energy(mx.array(positions))
    grad_forces = -mx.grad(lambda x: bias.potential_energy(x))(mx.array(positions))

    assert float(energy) == pytest.approx(ref_energy(exact), abs=1e-4)
    assert float(pot_energy) == pytest.approx(float(energy), abs=1e-5)
    np.testing.assert_allclose(np.asarray(forces), _fd_forces(ref_energy, exact), atol=1e-3)
    np.testing.assert_allclose(np.asarray(grad_forces), np.asarray(forces), atol=1e-3)

    cv_vals = np.asarray(cv.evaluate(mx.array(positions)), dtype=np.float64)
    np_energy = float(bias.bias_energy_from_cv(cv_vals))
    assert np_energy == pytest.approx(float(pot_energy), abs=1e-5)


def test_evaluate_umbrella_bias_matrix_shape_and_values():
    cv = DihedralCV([0, 1, 2, 3])
    restraints = [
        PeriodicTorsionBiasPotential(cv=cv, centers=[-1.0], force_constants=[10.0], form="cosine"),
        PeriodicTorsionBiasPotential(cv=cv, centers=[0.5], force_constants=[20.0], form="harmonic"),
    ]
    samples = np.linspace(-np.pi, np.pi, 17, endpoint=False)
    kbt = 2.5
    u_kn = evaluate_umbrella_bias_matrix(samples, restraints, kbt)
    assert u_kn.shape == (2, 17)
    assert u_kn.dtype == np.float64
    np.testing.assert_allclose(
        u_kn[0],
        10.0 * (1.0 - np.cos(samples + 1.0)) / kbt,
        atol=1e-12,
    )
    delta = wrap_periodic_angle(samples - 0.5)
    np.testing.assert_allclose(
        u_kn[1],
        0.5 * 20.0 * delta * delta / kbt,
        atol=1e-12,
    )


def test_analytic_virial_zero_for_intramolecular_and_fallback_for_intermolecular():
    cv = DihedralCV([0, 1, 2, 3])
    bias = PeriodicTorsionBiasPotential(cv=cv, centers=[0.0], force_constants=[20.0])
    positions = mx.array(_chain(60.0, rotated=True))
    cell = Cell.cubic(20.0)

    virial_intra = bias.analytic_virial_tensor(
        positions,
        cell=cell,
        pairs=None,
        masses=None,
        molecule_ids=[0, 0, 0, 0, 0],
    )
    np.testing.assert_array_equal(np.asarray(virial_intra), np.zeros((3, 3), dtype=np.float32))

    virial_inter = bias.analytic_virial_tensor(
        positions,
        cell=cell,
        pairs=None,
        masses=mx.ones((5,), dtype=mx.float32),
        molecule_ids=[0, 0, 1, 1, 1],
    )
    assert virial_inter.shape == (3, 3)
    assert np.all(np.isfinite(np.asarray(virial_inter)))


def test_run_umbrella_window_with_compiled_force_evaluator():
    positions = mx.array(_chain(45.0, rotated=True))
    velocities = mx.zeros_like(positions)
    masses = mx.full((5,), 12.0, dtype=mx.float32)
    bonds = HarmonicBondPotential([[0, 1], [1, 2], [2, 3], [3, 4]], k=500.0, length=1.45)
    cv = DihedralCV([0, 1, 2, 3], name="torsion")
    restraint = PeriodicTorsionBiasPotential(cv=cv, centers=[0.8], force_constants=[15.0])
    config = SimulationConfig(
        dt=0.001,
        steps=10,
        sample_interval=2,
        diagnostic_interval=5,
        compile_force_evaluator=True,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )
    out = run_umbrella_window(
        positions,
        velocities,
        base_force_terms=(bonds,),
        restraint=restraint,
        masses=masses,
        config=config,
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=3),
    )
    assert out.cv_trajectory.shape == (6, 1)
    assert out.bias_energy.shape == (6,)
    assert np.all(np.isfinite(out.cv_trajectory))
    assert np.all(np.isfinite(out.bias_energy))
    assert np.all((out.cv_trajectory >= -np.pi) & (out.cv_trajectory < np.pi))


@pytest.mark.gpu
@pytest.mark.parametrize("form", ["cosine", "harmonic"])
def test_periodic_torsion_bias_metal_matches_cpu(monkeypatch, form):
    cv = DihedralCV([[0, 1, 2, 3], [1, 2, 3, 4]])
    bias = PeriodicTorsionBiasPotential(
        cv=cv,
        centers=[0.3, -1.1],
        force_constants=[30.0, 20.0],
        form=form,
    )
    positions = mx.array(_chain(65.0, rotated=True, seed=23))
    cell = Cell.cubic(25.0)
    with mx.stream(mx.cpu):
        e_cpu, f_cpu = bias.energy_forces(positions, cell=cell)
        mx.eval(e_cpu, f_cpu)
    with metal_device(monkeypatch):
        e_gpu, f_gpu = bias.energy_forces(positions, cell=cell)
        mx.eval(e_gpu, f_gpu)
        planar_trans = np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, -1.0, 0.0]],
            dtype=np.float32,
        )
        traj_angles = DihedralCV([0, 1, 2, 3]).evaluate_trajectory(planar_trans[None, :, :])
    assert np.all((traj_angles >= -np.pi) & (traj_angles < np.pi))
    assert float(e_gpu) == pytest.approx(float(e_cpu), abs=1e-4)
    np.testing.assert_allclose(np.asarray(f_gpu), np.asarray(f_cpu), atol=1e-3)


@pytest.mark.gpu
def test_explicit_water_alanine_dipeptide_metal_umbrella_nvt_smoke(monkeypatch, tmp_path):
    prepared = configure_prepared_pme(
        import_amber_prmtop(prmtop_path=EXPLICIT_PRMTOP, coords_path=EXPLICIT_INPCRD),
        cutoff=9.0,
        alpha=0.34,
        grid_shape=(32, 32, 32),
        interpolation_order=4,
    )
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, constraints = build_mlx_system_from_artifact(artifact)
    (nb_term,) = [term for term in terms if term.name == "nonbonded"]

    cv = DihedralCV([[4, 6, 8, 14], [6, 8, 14, 16]], name="phi_psi")
    restraint = PeriodicTorsionBiasPotential(
        cv=cv,
        centers=[-1.2, 2.2],
        force_constants=[40.0, 40.0],
        form="cosine",
    )
    config = SimulationConfig(
        dt=0.002,
        steps=20,
        sample_interval=5,
        diagnostic_interval=10,
        compile_force_evaluator=True,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )
    with metal_device(monkeypatch):
        manager = NeighborListManager(
            system.cell,
            cutoff=9.0,
            skin=1.0,
            backend="mlx_interaction32",
            interaction32_exclusion_pairs=nb_term._aligned_lj_exclusion_pairs,
            interaction32_one_four_pairs=nb_term._aligned_lj_one_four_pairs,
        )
        out = run_umbrella_window(
            mx.array(prepared.positions, dtype=mx.float32),
            mx.zeros_like(mx.array(prepared.positions, dtype=mx.float32)),
            base_force_terms=terms,
            restraint=restraint,
            masses=mx.array(prepared.masses, dtype=mx.float32),
            cell=system.cell,
            neighbor_manager=manager,
            config=config,
            thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=7),
            constraints=constraints,
        )
    assert out.cv_trajectory.shape == (5, 2)
    assert np.all(np.isfinite(out.cv_trajectory))
    assert np.all(np.isfinite(out.bias_energy))
    assert np.all(np.isfinite(np.asarray(out.result.potential_energy)))
    assert float(np.max(np.asarray(out.result.constraint_max_error))) < 1e-3


@pytest.mark.reference
@pytest.mark.parametrize("form", ["cosine", "harmonic"])
@pytest.mark.parametrize("degrees", [0.0, 0.05, 60.0, -90.0, 179.95, 180.0])
def test_periodic_torsion_bias_matches_openmm_custom_torsion_force(form, degrees):
    mm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")

    cv = DihedralCV([0, 1, 2, 3])
    theta0 = 0.4
    k_val = 35.0
    bias = PeriodicTorsionBiasPotential(
        cv=cv,
        centers=[theta0],
        force_constants=[k_val],
        form=form,
    )
    positions = _chain(degrees, rotated=True, seed=31)

    system = mm.System()
    for _ in range(5):
        system.addParticle(12.0)
    if form == "cosine":
        force = mm.CustomTorsionForce("k*(1 - cos(theta - theta0))")
    else:
        expr = (
            "0.5*k*d^2; d = theta - theta0 - 2*pi*floor((theta - theta0 + pi)/(2*pi)); "
            "pi = 3.141592653589793"
        )
        force = mm.CustomTorsionForce(expr)
    force.addPerTorsionParameter("k")
    force.addPerTorsionParameter("theta0")
    force.addTorsion(0, 1, 2, 3, [k_val, theta0])
    system.addForce(force)

    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions(positions.astype(np.float64) * unit.angstrom)
    state = context.getState(getEnergy=True, getForces=True)
    e_omm = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f_omm = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.angstrom)

    e_mlx, f_mlx = bias.energy_forces(mx.array(positions))
    assert float(e_mlx) == pytest.approx(e_omm, abs=1e-4)
    np.testing.assert_allclose(np.asarray(f_mlx), f_omm, atol=1e-3)
