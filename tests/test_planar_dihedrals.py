"""Torsion energies and forces at and near planar geometries.

A cosine-based angle loses its slope near 0 and 180 degrees. Planar amides and
aromatic rings sit exactly there, so every torsion route is compared with an
FP64 reference built from atan2.
"""

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.charmm_terms import CHARMMCMAPPotential
from mlx_atomistic.core import Cell
from mlx_atomistic.force_runtime import _PreparedForcePipeline
from mlx_atomistic.forcefields import (
    ImproperDihedralPotential,
    PeriodicDihedralPotential,
    RBDihedralPotential,
)
from tests.helpers.metal import metal_device

BOX = 30.0
ATOMS = [[0, 1, 2, 3]]
CMAP_ATOMS = [[0, 1, 2, 3, 1, 2, 3, 4]]
PLANAR = (0.0, 180.0)
NEAR_PLANAR = (0.001, -0.001, 179.999, -179.999, 0.05, -0.05, 179.95, -179.95)
GENERAL = (60.0, -120.0, 90.0)
ANGLES = PLANAR + NEAR_PLANAR + GENERAL
K = 40.0
# The FP32 value the runtime stores, held as an FP64 number.
PHASE = float(np.float32(0.7))
RB = (9.0, -4.0, 6.0, 2.0, -3.0, 1.5)
GRID = np.random.default_rng(5).uniform(-5.0, 5.0, size=(1, 8, 8)).astype(np.float32)
FAMILIES = ("periodic", "improper", "harmonic", "rb", "cmap")
FUSED_FAMILIES = ("periodic", "improper", "harmonic", "cmap")


def _chain(degrees: float, *, rotated: bool) -> np.ndarray:
    """Return five FP32 atoms whose first torsion is close to ``degrees``."""

    def place(a, b, c, length, bend, torsion):
        axis = (c - b) / np.linalg.norm(c - b)
        normal = np.cross(b - a, axis)
        normal /= np.linalg.norm(normal)
        side = np.cross(normal, axis)
        around = np.cos(torsion) * side - np.sin(torsion) * normal
        return c + length * (-np.cos(bend) * axis + np.sin(bend) * around)

    points = [np.array([0.0, 1.4, 0.0]), np.zeros(3), np.array([1.5, 0.0, 0.0])]
    points.append(place(*points, 1.35, np.radians(115.0), np.radians(degrees)))
    points.append(place(*points[1:], 1.45, np.radians(110.0), np.pi / 3))
    chain = np.array(points)
    if rotated:
        matrix, _ = np.linalg.qr(np.random.default_rng(11).normal(size=(3, 3)))
        chain = chain @ matrix.T
    return (chain + 9.0).astype(np.float32)


def _reference_angle(p: np.ndarray) -> float:
    ab, bc, cd = p[1] - p[0], p[1] - p[2], p[3] - p[2]
    first, second = np.cross(ab, bc), np.cross(bc, cd)
    return float(np.arctan2(np.linalg.norm(bc) * (ab @ second), first @ second))


def _wrap(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _case(family: str, degrees: float, positions: np.ndarray):
    """Return a runtime term and its independent FP64 energy near ``positions``."""

    if family in {"periodic", "improper"}:
        kind = PeriodicDihedralPotential if family == "periodic" else ImproperDihedralPotential
        term = kind(ATOMS, k=K, periodicity=2.0, phase=PHASE)
        return term, lambda p: K * (1.0 + np.cos(2.0 * _reference_angle(p) + PHASE))
    if family == "harmonic":
        # Center the well on the nearest planar angle, away from its cusp.
        center = float(np.float32(np.pi)) if abs(degrees) > 90.0 else 0.0
        term = ImproperDihedralPotential(ATOMS, k=K, periodicity=0.0, phase=center)
        return term, lambda p: K * _wrap(_reference_angle(p) + center) ** 2
    if family == "rb":
        term = RBDihedralPotential(ATOMS, *RB)
        return term, lambda p: np.polyval(RB[::-1], np.cos(_reference_angle(p) - np.pi))
    term = CHARMMCMAPPotential(CMAP_ATOMS, cmap_grids=GRID, cmap_indices=[0])
    return term, _reference_cmap(term, positions.astype(np.float64))


def _reference_cmap(term, center: np.ndarray):
    """Return the FP64 energy of the bicubic patch that contains ``center``.

    Finite differences stay on this one patch. Neighboring patches differ by
    FP32 coefficient rounding, which a small step would magnify.
    """

    coefficients = np.asarray(term._coefficients, dtype=np.float64)[0]
    size = coefficients.shape[0]

    def scaled(p):
        angles = [_reference_angle(p[start : start + 4]) for start in (0, 1)]
        return -np.array(angles) * size / (2.0 * np.pi)

    corner = np.floor(scaled(center))
    row, column = corner.astype(int) % size

    def energy(p):
        offset = scaled(p) - corner
        # A torsion can wrap from 180 to -180 degrees within one step.
        phi, psi = (offset + size / 2.0) % size - size / 2.0
        powers = np.arange(4)
        return float(phi**powers @ coefficients[row, column] @ psi**powers)

    return energy


def _reference_forces(energy, positions: np.ndarray, step: float = 1.0e-4) -> np.ndarray:
    forces = np.zeros((5, 3))
    for index in np.ndindex(forces.shape):
        shift = np.zeros((5, 3))
        shift[index] = step
        forces[index] = (energy(positions - shift) - energy(positions + shift)) / (2.0 * step)
    return forces


@pytest.mark.parametrize("rotated", [False, True], ids=["aligned", "rotated"])
@pytest.mark.parametrize("degrees", ANGLES)
@pytest.mark.parametrize("family", FAMILIES)
def test_energy_and_forces_match_fp64_reference(family, degrees, rotated):
    positions = _chain(degrees, rotated=rotated)
    exact = positions.astype(np.float64)
    assert abs(_wrap(_reference_angle(exact) - np.radians(degrees))) < 2.0e-6 or rotated
    term, energy = _case(family, degrees, positions)
    actual_energy, forces = term.energy_forces(mx.array(positions), Cell.cubic(BOX))
    assert float(actual_energy) == pytest.approx(energy(exact), abs=1.0e-4)
    assert float(term.potential_energy(mx.array(positions), Cell.cubic(BOX))) == pytest.approx(
        energy(exact), abs=1.0e-4
    )
    np.testing.assert_allclose(np.asarray(forces), _reference_forces(energy, exact), atol=1.0e-3)


@pytest.mark.parametrize("degrees", ANGLES)
@pytest.mark.parametrize("family", FAMILIES)
def test_automatic_gradient_matches_fp64_reference(family, degrees):
    positions = _chain(degrees, rotated=True)
    term, energy = _case(family, degrees, positions)
    gradient = mx.grad(lambda x: term.potential_energy(x, Cell.cubic(BOX)))(mx.array(positions))
    np.testing.assert_allclose(
        -np.asarray(gradient),
        _reference_forces(energy, positions.astype(np.float64)),
        atol=1.0e-3,
    )


def test_signed_angle_convention_is_unchanged_away_from_planarity():
    points = np.random.default_rng(7).normal(scale=1.5, size=(400, 4, 3)).astype(np.float32)
    exact = points.astype(np.float64)
    ab, bc, cd = (exact[:, i] - exact[:, j] for i, j in ((1, 0), (1, 2), (3, 2)))
    first, second = np.cross(ab, bc), np.cross(bc, cd)
    norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    cosine = np.sum(first * second, axis=1) / norms
    expected = np.where(np.sum(ab * second, axis=1) < 0.0, -1.0, 1.0) * np.arccos(cosine)
    usable = (np.abs(cosine) < 0.999) & (norms > 0.5)
    term = PeriodicDihedralPotential(
        np.arange(1600).reshape(400, 4), k=1.0, periodicity=1.0, phase=0.0
    )
    phi = np.asarray(term._openmm_dihedral_components(mx.array(points.reshape(-1, 3)), None)[0])
    assert usable.sum() > 300
    np.testing.assert_allclose(phi[usable], expected[usable], atol=2.0e-5)


@pytest.mark.parametrize("family", FAMILIES)
def test_collinear_atoms_keep_energy_and_gradient_finite(family):
    positions = np.array([[i * 1.5, 0.0, 0.0] for i in range(5)], dtype=np.float32) + 9.0
    term, _ = _case(family, 0.0, positions)
    energy, forces = term.energy_forces(mx.array(positions), Cell.cubic(BOX))
    gradient = mx.grad(lambda x: term.potential_energy(x, Cell.cubic(BOX)))(mx.array(positions))
    assert np.isfinite(float(energy))
    assert np.all(np.isfinite(np.asarray(forces)))
    assert np.all(np.isfinite(np.asarray(gradient)))


@pytest.fixture
def metal(monkeypatch):
    """Run on Metal and restore the default test device."""

    with metal_device(monkeypatch):
        yield


@pytest.mark.gpu
@pytest.mark.parametrize("degrees", ANGLES)
@pytest.mark.parametrize("family", FUSED_FAMILIES)
def test_fused_metal_forces_match_cpu_and_fp64_reference(metal, family, degrees):
    positions = _chain(degrees, rotated=True)
    cell = Cell.cubic(BOX)
    term, energy = _case(family, degrees, positions)
    # The fused route needs two families unless CMAP is present.
    partner = (
        PeriodicDihedralPotential(ATOMS, k=0.0, periodicity=1.0)
        if isinstance(term, ImproperDihedralPotential)
        else ImproperDihedralPotential(ATOMS, k=0.0, periodicity=1.0)
    )
    binding = _PreparedForcePipeline.prepare((term, partner), cell=cell).bind(None)
    assert binding.fused_bonded_binding is not None
    metal_forces = np.asarray(binding.forces(mx.array(positions)))
    with mx.stream(mx.cpu):
        cpu_forces = np.asarray(term.energy_forces(mx.array(positions), cell)[1])
    np.testing.assert_allclose(metal_forces, cpu_forces, atol=1.0e-3)
    np.testing.assert_allclose(
        metal_forces, _reference_forces(energy, positions.astype(np.float64)), atol=1.0e-3
    )


@pytest.mark.reference
@pytest.mark.parametrize("degrees", ANGLES)
@pytest.mark.parametrize("family", ["periodic", "rb"])
def test_sign_convention_and_forces_match_openmm(family, degrees):
    mm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")
    positions = _chain(degrees, rotated=True)
    system = mm.System()
    for _ in range(5):
        system.addParticle(12.0)
    if family == "periodic":
        force = mm.PeriodicTorsionForce()
        force.addTorsion(0, 1, 2, 3, 2, PHASE, K)
    else:
        force = mm.RBTorsionForce()
        force.addTorsion(0, 1, 2, 3, *RB)
    system.addForce(force)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(positions.astype(np.float64) * unit.angstrom)
    state = context.getState(getEnergy=True, getForces=True)
    term, _ = _case(family, degrees, positions)
    energy, forces = term.energy_forces(mx.array(positions), Cell.cubic(BOX))
    assert float(energy) == pytest.approx(
        state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), abs=1.0e-4
    )
    expected = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.angstrom)
    np.testing.assert_allclose(np.asarray(forces), expected, atol=1.0e-3)
