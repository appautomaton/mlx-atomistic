"""Unit tests for native NEB and Climbing-Image NEB path optimization."""

from __future__ import annotations

import ase
import mlx.core as mx
import numpy as np
import pytest
from ase.mep import NEB as ASENEB
from ase.optimize import FIRE as ASEFIRE

import mlx_atomistic.neb as neb_module
from mlx_atomistic.ase import EV_TO_KJ_PER_MOL, KJ_PER_MOL_TO_EV, MLXCalculator
from mlx_atomistic.core import Cell
from mlx_atomistic.md import LennardJonesPotential
from mlx_atomistic.neb import (
    NEBConfig,
    NEBPathReplayResult,
    NEBResult,
    _GlobalFireState,
    _idpp_energy_forces,
    _kabsch_align,
    _minimum_image_np,
    _upwind_tangent,
    interpolate_neb_path,
    replay_neb_path,
    run_neb,
)
from mlx_atomistic.neighbors import NeighborListManager


class MullerBrown2D:
    """Single-particle 2D Muller-Brown surface with harmonic z confinement."""

    _A = (-200.0, -100.0, -170.0, 15.0)
    _a = (-1.0, -1.0, -6.5, 0.7)
    _b = (0.0, 0.0, 11.0, 0.6)
    _c = (-10.0, -10.0, -6.5, 0.7)
    _x0 = (1.0, 0.0, -0.5, -1.0)
    _y0 = (0.0, 0.5, 1.5, 1.0)

    def energy_forces(self, positions, cell=None, pairs=None):
        x = positions[0, 0]
        y = positions[0, 1]
        z = positions[0, 2]
        energy = 0.5 * z * z
        grad_x = mx.array(0.0, dtype=positions.dtype)
        grad_y = mx.array(0.0, dtype=positions.dtype)
        for amp, coeff_a, coeff_b, coeff_c, x_ref, y_ref in zip(
            self._A, self._a, self._b, self._c, self._x0, self._y0, strict=True
        ):
            dx = x - x_ref
            dy = y - y_ref
            term = amp * mx.exp(coeff_a * dx * dx + coeff_b * dx * dy + coeff_c * dy * dy)
            energy = energy + term
            grad_x = grad_x + term * (2.0 * coeff_a * dx + coeff_b * dy)
            grad_y = grad_y + term * (coeff_b * dx + 2.0 * coeff_c * dy)
        forces = mx.stack([-grad_x, -grad_y, -z]).reshape((1, 3))
        return energy, forces


class LEPSHTransfer3D:
    """Smooth 3D bent H-transfer LEPS surface in kJ/mol for ASE parity."""

    def __init__(self, *, include_tether: bool = True, include_leps: bool = True) -> None:
        self.d_ab = 4.746
        self.d_bc = 4.300
        self.d_ac = 2.200
        self.alpha = 1.942
        self.r0 = 0.742
        self.a = 0.05
        self.b = 0.05
        self.c = 0.20
        self.k_ac = 10.0
        self.r_ac0 = 2.40
        self.k_bend = 1.5
        self.include_tether = include_tether
        self.include_leps = include_leps

    def _energy(self, pos: mx.array) -> mx.array:
        v_ba = pos[0] - pos[1]
        v_bc = pos[2] - pos[1]
        v_ac = pos[2] - pos[0]
        r_ab = mx.sqrt(mx.sum(v_ba * v_ba) + 1e-12)
        r_bc = mx.sqrt(mx.sum(v_bc * v_bc) + 1e-12)
        r_ac = mx.sqrt(mx.sum(v_ac * v_ac) + 1e-12)

        total_ev = mx.array(0.0, dtype=pos.dtype)
        if self.include_leps:

            def qj(dist: mx.array, dissoc: float) -> tuple[mx.array, mx.array]:
                exp1 = mx.exp(-self.alpha * (dist - self.r0))
                exp2 = exp1 * exp1
                coul = 0.5 * dissoc * (1.5 * exp2 - exp1)
                exch = 0.25 * dissoc * (exp2 - 6.0 * exp1)
                return coul, exch

            q_ab, j_ab = qj(r_ab, self.d_ab)
            q_bc, j_bc = qj(r_bc, self.d_bc)
            q_ac, j_ac = qj(r_ac, self.d_ac)
            ja = j_ab / (1.0 + self.a)
            jb = j_bc / (1.0 + self.b)
            jc = j_ac / (1.0 + self.c)
            radical = mx.sqrt(ja * ja + jb * jb + jc * jc - ja * jb - jb * jc - jc * ja + 1e-12)
            total_ev = (
                total_ev
                + q_ab / (1.0 + self.a)
                + q_bc / (1.0 + self.b)
                + q_ac / (1.0 + self.c)
                - radical
            )

        if self.include_tether:
            cos_theta = mx.sum(v_ba * v_bc) / (r_ab * r_bc)
            total_ev = (
                total_ev
                + 0.5 * self.k_ac * (r_ac - self.r_ac0) ** 2
                + 0.5 * self.k_bend * (cos_theta + 0.85) ** 2
            )

        return total_ev * EV_TO_KJ_PER_MOL

    def energy_forces(self, positions, cell=None, pairs=None):
        energy, grad = mx.value_and_grad(self._energy)(positions)
        return energy, -grad


class DoubleWell1D:
    """1D quartic double well V(x, y, z) = (x^2 - 1)^2 + 0.5 * (y^2 + z^2)."""

    def energy_forces(self, positions, cell=None, pairs=None):
        x = positions[0, 0]
        y = positions[0, 1]
        z = positions[0, 2]
        energy = (x * x - 1.0) ** 2 + 0.5 * (y * y + z * z)
        fx = -4.0 * x * (x * x - 1.0)
        forces = mx.stack([fx, -y, -z]).reshape((1, 3))
        return energy, forces


class PeriodicCosineBarrier:
    """Periodic barrier centered at x_barrier with transverse harmonic well."""

    def __init__(self, *, box_length: float, x_barrier: float, amplitude: float = 2.0) -> None:
        self.box_length = box_length
        self.x_barrier = x_barrier
        self.amplitude = amplitude

    def energy_forces(self, positions, cell=None, pairs=None):
        # Use a 4-period wave so minima sit at +/- 1.25 around x_barrier.
        k_wave = 8.0 * np.pi / self.box_length
        phase = k_wave * (positions[:, 0] - self.x_barrier)
        e_x = self.amplitude * mx.cos(phase)
        f_x = self.amplitude * k_wave * mx.sin(phase)

        dy = positions[:, 1] - 0.5 * self.box_length
        dz = positions[:, 2] - 0.5 * self.box_length
        energy = mx.sum(e_x) + 0.5 * mx.sum(dy * dy + dz * dz)
        forces = mx.stack([f_x, -dy, -dz], axis=1)
        return energy, forces


class PeriodicIonHop:
    """One ion hopping between two inequivalent sites along a curved periodic valley.

    With fractional coordinates ``s``, hop coordinate ``t = 4 pi (s[axis] - 0.9)`` and the
    other two axes ``u`` and ``w``, the energy is ``-cos(2 t) + 0.8 cos(t)
    + 10 (10 u - 5 - 0.5 sin(t))^2 + 10 (10 w - 5)^2``. It is stationary only on the valley
    floor where ``sin(t) (4 cos(t) - 0.8) = 0``. The energies there hold for every cell shape:

    - site A at ``t = 0``: ``E = -1 + 0.8 = -0.2``
    - site B at ``t = pi``: ``E = -1 - 0.8 = -1.8``
    - saddle at ``cos(t) = 0.2``: ``E = 1 - 2 * 0.04 + 0.16 = 1.08``
    """

    energy_a, energy_b, energy_saddle = -0.2, -1.8, 1.08

    def __init__(self, matrix: np.ndarray, axis: int) -> None:
        self.matrix, self.axis = matrix, axis
        self.inverse = mx.array(np.linalg.inv(matrix), dtype=mx.float32)
        # The hop crosses the cell face between site A at 0.9 and the saddle just above 1.0.
        self.site_a = self._cartesian(0.9, 0.5)
        self.site_b = self._cartesian(0.15, 0.5)
        self.saddle = self._cartesian(
            np.arccos(0.2) / (4.0 * np.pi) - 0.1, 0.5 + 0.05 * np.sqrt(0.96)
        )

    def _cartesian(self, hop: float, valley: float) -> np.ndarray:
        fractional = np.full(3, 0.5)
        fractional[self.axis], fractional[(self.axis + 1) % 3] = hop, valley
        return fractional @ self.matrix

    def _energy(self, positions):
        fractional = (positions @ self.inverse)[0]
        t = 4.0 * np.pi * (fractional[self.axis] - 0.9)
        valley = 10.0 * fractional[(self.axis + 1) % 3] - 5.0 - 0.5 * mx.sin(t)
        other = 10.0 * fractional[(self.axis + 2) % 3] - 5.0
        well = 10.0 * (valley * valley + other * other)
        return -mx.cos(2.0 * t) + 0.8 * mx.cos(t) + well

    def energy_forces(self, positions, cell=None, pairs=None):
        energy, grad = mx.value_and_grad(self._energy)(positions)
        return energy, -grad


class DownhillX:
    """A slope ``0.5 x^2`` with harmonic y and z. It has a minimum and no saddle."""

    def energy_forces(self, positions, cell=None, pairs=None):
        return 0.5 * mx.sum(positions * positions), -positions


class _NaNOnCallForceTerm:
    """ForceTerm that returns NaN energy once call count reaches fail_after."""

    def __init__(self, fail_after: int = 0) -> None:
        self.fail_after = fail_after
        self.calls = 0

    def energy_forces(self, positions, cell=None, pairs=None):
        self.calls += 1
        if self.calls > self.fail_after:
            return mx.array(float("nan"), dtype=positions.dtype), mx.zeros_like(positions)
        return 0.5 * mx.sum(positions * positions), -positions


class _OverflowProjectionOnStep1:
    """Return finite float64 forces whose NEB projection overflows on step 1."""

    def __init__(self) -> None:
        self.calls = 0

    def energy_forces(self, positions, cell=None, pairs=None):
        self.calls += 1
        if self.calls <= 3:
            # Step 0: 2 endpoints + 1 interior image with clean finite forces.
            return mx.array(float(np.sum(np.asarray(positions) ** 2)), dtype=positions.dtype), (
                -2.0 * positions
            )
        # Step 1: finite float64 components whose dot product overflows float64.
        huge = mx.array([[1.5e308, 1.5e308, 0.0]], dtype=mx.float64)
        return mx.array(0.0, dtype=mx.float64), huge


class _RaisingForceTerm:
    def energy_forces(self, positions, cell=None, pairs=None):
        raise RuntimeError("boom")


def test_muller_brown_ci_neb_locates_exact_primary_saddle():
    min_a = np.array([[-0.55822363, 1.44172584, 0.0]], dtype=np.float32)
    min_c = np.array([[0.62349940, 0.02803776, 0.0]], dtype=np.float32)
    term = MullerBrown2D()
    initial_images = interpolate_neb_path(min_a, min_c, 5)

    result = run_neb(
        initial_images,
        term,
        config=NEBConfig(
            climb=True,
            force_tolerance=1e-4,
            max_steps=400,
            record_history=True,
        ),
    )

    assert isinstance(result, NEBResult)
    assert result.converged
    assert result.convergence_reason == "force_tolerance"
    assert result.max_neb_force <= 1e-4
    assert 1 <= result.saddle_index <= 3
    assert abs(result.saddle_energy - (-40.664844)) <= 1e-3
    assert np.isclose(result.forward_barrier, result.saddle_energy - result.energies[0])
    assert np.isclose(result.reverse_barrier, result.saddle_energy - result.energies[-1])

    saddle_pos = np.asarray(result.images[result.saddle_index], dtype=np.float64)[0]
    np.testing.assert_allclose(saddle_pos[:2], [-0.822002, 0.624313], atol=1e-3)
    assert abs(saddle_pos[2]) <= 1e-3

    _, f_saddle = term.energy_forces(result.images[result.saddle_index])
    true_grad_norm = float(np.linalg.norm(np.asarray(f_saddle, dtype=np.float64)))
    assert true_grad_norm <= 1e-3

    # Endpoints remain fixed.
    np.testing.assert_allclose(np.asarray(result.images[0]), min_a, atol=1e-6)
    np.testing.assert_allclose(np.asarray(result.images[-1]), min_c, atol=1e-6)

    # Read-only NumPy outputs and exact history shapes.
    n_records = result.steps + 1
    assert not result.energies.flags.writeable
    assert result.energies.dtype == np.float64
    assert result.images_history is not None
    assert result.energies_history is not None
    assert result.true_forces_perp_history is not None
    assert result.spring_forces_par_history is not None
    assert result.tangents_history is not None
    for arr in (
        result.images_history,
        result.energies_history,
        result.true_forces_perp_history,
        result.spring_forces_par_history,
        result.tangents_history,
    ):
        assert not arr.flags.writeable
        assert arr.dtype == np.float64

    assert result.images_history.shape == (n_records, 5, 1, 3)
    assert result.energies_history.shape == (n_records, 5)
    assert result.true_forces_perp_history.shape == (n_records, 3, 1, 3)
    assert result.spring_forces_par_history.shape == (n_records, 3, 1, 3)
    assert result.tangents_history.shape == (n_records, 3, 1, 3)
    np.testing.assert_allclose(result.images_history[-1], np.asarray(result.images), atol=1e-6)
    np.testing.assert_allclose(result.energies_history[-1], result.energies, atol=1e-12)

    # Strict orthogonality F_perp . tau_hat == 0 across every step and interior image.
    dots = np.sum(result.true_forces_perp_history * result.tangents_history, axis=(-2, -1))
    assert float(np.max(np.abs(dots))) <= 1e-6

    # Active climbing image has zero spring force at final record.
    np.testing.assert_allclose(
        result.spring_forces_par_history[-1, result.saddle_index - 1],
        0.0,
        atol=1e-12,
    )

    # Default record_history=False omits all history arrays.
    no_hist = run_neb(
        initial_images,
        term,
        config=NEBConfig(climb=True, force_tolerance=1e-4, max_steps=400, record_history=False),
    )
    assert no_hist.images_history is None
    assert no_hist.energies_history is None
    assert no_hist.true_forces_perp_history is None
    assert no_hist.spring_forces_par_history is None
    assert no_hist.tangents_history is None


def test_upwind_tangent_monotonic_and_extremum_cases():
    tau_minus = np.array([[1.0, 0.0, 0.0]])
    tau_plus = np.array([[0.0, 1.0, 0.0]])

    # Monotonic uphill: tau_plus.
    t_up = _upwind_tangent(tau_minus, tau_plus, 0.0, 1.0, 2.0)
    np.testing.assert_allclose(t_up, tau_plus, atol=1e-12)

    # Monotonic downhill: tau_minus.
    t_down = _upwind_tangent(tau_minus, tau_plus, 2.0, 1.0, 0.0)
    np.testing.assert_allclose(t_down, tau_minus, atol=1e-12)

    # Local maximum with E_{i+1} > E_{i-1}: dv_max * tau_plus + dv_min * tau_minus.
    t_max_right = _upwind_tangent(tau_minus, tau_plus, 1.0, 5.0, 2.0)
    expected_right = 4.0 * tau_plus + 3.0 * tau_minus
    expected_right /= np.linalg.norm(expected_right)
    np.testing.assert_allclose(t_max_right, expected_right, atol=1e-12)

    # Local maximum with E_{i-1} > E_{i+1}: dv_min * tau_plus + dv_max * tau_minus.
    t_max_left = _upwind_tangent(tau_minus, tau_plus, 2.0, 5.0, 1.0)
    expected_left = 3.0 * tau_plus + 4.0 * tau_minus
    expected_left /= np.linalg.norm(expected_left)
    np.testing.assert_allclose(t_max_left, expected_left, atol=1e-12)

    # Flat plateau falls back cleanly to normalized (tau_plus + tau_minus).
    t_flat = _upwind_tangent(tau_minus, tau_plus, 1.0, 1.0, 1.0)
    np.testing.assert_allclose(t_flat, np.array([[1.0, 1.0, 0.0]]) / np.sqrt(2.0), atol=1e-12)


def test_leps_3d_ci_neb_matches_ase_improved_tangent():
    term = LEPSHTransfer3D()
    r_atoms = ase.Atoms("HHH", positions=[[0.0, 0.0, 0.0], [0.78, 0.25, 0.0], [2.40, 0.0, 0.0]])
    p_atoms = ase.Atoms("HHH", positions=[[0.0, 0.0, 0.0], [1.62, 0.25, 0.0], [2.40, 0.0, 0.0]])
    for atoms in (r_atoms, p_atoms):
        atoms.calc = MLXCalculator.from_force_terms(term)
        assert ASEFIRE(atoms, logfile=None).run(fmax=1e-4, steps=200)

    init_band = interpolate_neb_path(
        r_atoms.get_positions().astype(np.float32),
        p_atoms.get_positions().astype(np.float32),
        7,
        align=True,
    )
    config = NEBConfig(
        spring_constant=5.0 * EV_TO_KJ_PER_MOL,
        climb=True,
        climb_after_steps=5,
        force_tolerance=5e-4 * EV_TO_KJ_PER_MOL,
        max_steps=300,
        dt_init=0.02,
        dt_max=0.1,
    )
    native = run_neb(init_band, term, config=config)
    assert native.converged

    # Multi-term ForceTerm sequence gives identical saddle energy.
    split_terms = [
        LEPSHTransfer3D(include_leps=True, include_tether=False),
        LEPSHTransfer3D(include_leps=False, include_tether=True),
    ]
    native_split = run_neb(init_band, split_terms, config=config)
    assert native_split.converged
    assert abs(native_split.saddle_energy - native.saddle_energy) <= 1e-4

    # ASE parity via MLXCalculator.from_force_terms.
    ase_images = [
        ase.Atoms("HHH", positions=np.asarray(init_band[i], dtype=np.float64)) for i in range(7)
    ]
    for img in ase_images:
        img.calc = MLXCalculator.from_force_terms(term)
    ase_neb = ASENEB(ase_images, k=5.0, climb=True, method="improvedtangent")
    opt = ASEFIRE(ase_neb, dt=0.05, dtmax=0.2, maxstep=0.2, logfile=None)
    ase_converged = opt.run(fmax=5e-4, steps=300)
    assert ase_converged

    ase_saddle_idx = 1 + int(np.argmax(ase_neb.energies[1:-1]))
    ase_saddle_energy_ev = float(ase_neb.energies[ase_saddle_idx])
    native_saddle_energy_ev = native.saddle_energy * KJ_PER_MOL_TO_EV
    assert abs(native_saddle_energy_ev - ase_saddle_energy_ev) <= 5e-4

    native_sad = np.asarray(native.images[native.saddle_index], dtype=np.float64)
    ase_sad = ase_images[ase_saddle_idx].get_positions()
    aligned = _kabsch_align(native_sad, ase_sad)
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - ase_sad) ** 2, axis=1))))
    assert rmsd <= 0.01


def test_kabsch_interpolation_proper_rotation_and_no_reflection():
    chiral = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [0.2, 1.3, 0.1],
            [0.3, 0.4, 1.5],
        ],
        dtype=np.float32,
    )
    # Apply a proper 90-degree rotation around z and a rigid translation.
    rot_z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rotated_shifted = chiral @ rot_z + np.array([5.0, -3.0, 2.0], dtype=np.float32)

    aligned_band = np.asarray(
        interpolate_neb_path(chiral, rotated_shifted, 5, align=True), dtype=np.float64
    )
    for img in aligned_band:
        np.testing.assert_allclose(img, chiral, atol=1e-5)

    # Reflecting z flips chirality (det = -1). Kabsch must keep det = +1.
    reflected = chiral.copy()
    reflected[:, 2] *= -1.0

    def signed_volume(coords: np.ndarray) -> float:
        return float(np.linalg.det(coords[1:] - coords[0]))

    aligned_reflected = _kabsch_align(reflected.astype(np.float64), chiral.astype(np.float64))
    assert signed_volume(reflected) * signed_volume(aligned_reflected) > 0.0
    assert np.isclose(signed_volume(aligned_reflected), signed_volume(reflected), rtol=1e-6)


def test_periodic_boundary_crossing_interpolation_and_neb():
    box = 10.0
    cell = Cell.cubic(box)

    # Diatomic crossing the x = 10.0 periodic face with constant bond length 0.6.
    reactant = np.array([[9.2, 5.0, 5.0], [9.8, 5.0, 5.0]], dtype=np.float32)
    product = np.array([[0.2, 5.0, 5.0], [0.8, 5.0, 5.0]], dtype=np.float32)
    band = interpolate_neb_path(reactant, product, 7, cell=cell)
    band_np = np.asarray(band, dtype=np.float64)

    for img in band_np:
        direct_len = float(np.linalg.norm(img[1] - img[0]))
        mic_len = float(
            np.linalg.norm(np.asarray(cell.minimum_image(mx.array(img[1] - img[0])), np.float64))
        )
        assert abs(direct_len - 0.6) <= 1e-5
        assert abs(mic_len - 0.6) <= 1e-5

    # Step norms across adjacent images are uniform (1.0 / 6 * sqrt(2)).
    step_norms = [float(np.linalg.norm(band_np[k + 1] - band_np[k])) for k in range(6)]
    np.testing.assert_allclose(step_norms, step_norms[0], atol=1e-5)

    # Full periodic NEB with LJ + periodic cosine barrier across box face vs interior.
    lj = LennardJonesPotential(cutoff=3.0)
    r_eq = 2.0 ** (1.0 / 6.0)
    # Minima of 4-period cosine centered at x_barrier sit at x_barrier +/- 1.25.
    # Place dimer along y (separated by r_eq) and translate center across x_barrier.
    dy = 0.5 * r_eq

    def make_pair(x_pos: float) -> np.ndarray:
        return np.array(
            [[x_pos % box, 5.0 - dy, 5.0], [x_pos % box, 5.0 + dy, 5.0]], dtype=np.float32
        )

    face_band = interpolate_neb_path(make_pair(-1.25), make_pair(1.25), 7, cell=cell)
    mid_band = interpolate_neb_path(make_pair(3.75), make_pair(6.25), 7, cell=cell)

    manager = NeighborListManager(cell=cell, cutoff=3.0, skin=0.5, check_interval=7)
    cfg = NEBConfig(
        spring_constant=10.0,
        climb=True,
        climb_after_steps=3,
        force_tolerance=1e-3,
        max_steps=200,
    )
    face_res = run_neb(
        face_band,
        [lj, PeriodicCosineBarrier(box_length=box, x_barrier=0.0)],
        cell=cell,
        neighbor_manager=manager,
        config=cfg,
    )
    assert manager.check_interval == 7
    assert manager.updates_since_check == 6
    assert not manager.can_reuse_current_neighbors()
    # Resuming from image[0] (far from image[-2]) must trigger a rebuild check.
    assert manager.needs_rebuild(face_res.images[0])

    mid_res = run_neb(
        mid_band,
        [lj, PeriodicCosineBarrier(box_length=box, x_barrier=5.0)],
        cell=cell,
        config=cfg,
    )

    assert face_res.converged
    assert mid_res.converged
    assert abs(face_res.saddle_energy - mid_res.saddle_energy) <= 1e-3
    assert abs(face_res.forward_barrier - mid_res.forward_barrier) <= 1e-3

    # Returned coordinates are wrapped into [0, box).
    wrapped_np = np.asarray(face_res.images, dtype=np.float64)
    assert float(np.min(wrapped_np)) >= -1e-6
    assert float(np.max(wrapped_np)) <= box + 1e-6

    # Neighbor manager check_interval is restored and next check forced even on exception.
    with pytest.raises(RuntimeError, match="boom"):
        run_neb(face_band, _RaisingForceTerm(), cell=cell, neighbor_manager=manager)
    assert manager.check_interval == 7
    assert manager.updates_since_check == 6

    # Triclinic cell minimum-image interpolation stays smooth across sheared a and b faces.
    triclinic = Cell.triclinic([[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [0.0, 0.0, 10.0]])
    r_tri = np.array([[9.6, 4.5, 5.0], [10.2, 4.5, 5.0]], dtype=np.float32)
    p_tri = np.array([[0.4, 4.5, 5.0], [1.0, 4.5, 5.0]], dtype=np.float32)
    tri_band = np.asarray(interpolate_neb_path(r_tri, p_tri, 5, cell=triclinic), dtype=np.float64)
    for img in tri_band:
        assert abs(float(np.linalg.norm(img[1] - img[0])) - 0.6) <= 1e-5

    # Crossing the sheared b-face shifts Cartesian coordinates by b = (3.0, 9.0, 0.0).
    cell_mat = np.asarray(triclinic.matrix, dtype=np.float64)
    r_b = (np.array([[0.2, 0.95, 0.5], [0.26, 0.95, 0.5]]) @ cell_mat).astype(np.float32)
    p_b = (np.array([[0.2, 0.05, 0.5], [0.26, 0.05, 0.5]]) @ cell_mat).astype(np.float32)
    b_band = np.asarray(interpolate_neb_path(r_b, p_b, 5, cell=triclinic), dtype=np.float64)
    for img in b_band:
        assert abs(float(np.linalg.norm(img[1] - img[0])) - 0.6) <= 1e-5
    b_steps = [float(np.linalg.norm(b_band[k + 1] - b_band[k])) for k in range(4)]
    expected_step = 0.1 * float(np.linalg.norm(cell_mat[1])) * np.sqrt(2.0) / 4.0
    np.testing.assert_allclose(b_steps, expected_step, atol=1e-4)


@pytest.mark.parametrize(
    ("matrix", "axis"),
    [
        ([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]], 0),
        # Crossing the b face of this skewed cell also shifts x.
        ([[10.0, 0.0, 0.0], [4.0, 9.0, 0.0], [-2.0, 3.0, 8.0]], 1),
    ],
    ids=["cubic", "skewed"],
)
def test_periodic_asymmetric_hop_matches_exact_barriers(matrix, axis):
    matrix = np.array(matrix)
    hop, cell = PeriodicIonHop(matrix, axis), Cell(matrix)
    config = NEBConfig(climb_after_steps=5, force_tolerance=2e-4, max_steps=400)

    def solve(start, end, config=config):
        band = interpolate_neb_path(start[None], end[None], 7, cell=cell)
        return run_neb(band, hop, cell=cell, config=config)

    site_a, site_b = hop.site_a, hop.site_b
    lattice = np.array([1.0, -1.0, 2.0]) @ matrix
    for start, end, energy_start, energy_end in (
        (site_a, site_b, hop.energy_a, hop.energy_b),
        # Reversing the path swaps the barriers.
        (site_b, site_a, hop.energy_b, hop.energy_a),
        # Moving the whole path or one end by a lattice vector describes the same hop.
        (site_a + lattice, site_b + lattice, hop.energy_a, hop.energy_b),
        (site_a, site_b + lattice, hop.energy_a, hop.energy_b),
    ):
        result = solve(start, end)
        assert result.converged and result.convergence_reason == "force_tolerance"
        assert result.barrier_status == "resolved" and result.has_resolved_barrier
        np.testing.assert_allclose(result.energies[[0, -1]], (energy_start, energy_end), atol=2e-6)
        assert abs(result.saddle_energy - hop.energy_saddle) <= 2e-6
        assert abs(result.forward_barrier - (hop.energy_saddle - energy_start)) <= 2e-6
        assert abs(result.reverse_barrier - (hop.energy_saddle - energy_end)) <= 2e-6
        offset = np.asarray(result.images[result.saddle_index])[0] - hop.saddle
        np.testing.assert_allclose(_minimum_image_np(offset, cell), 0.0, atol=1e-4)

    # Stopping early leaves a wrong barrier, so the result must not present it as physical.
    short = NEBConfig(climb_after_steps=0, force_tolerance=2e-4, max_steps=3)
    stopped = solve(site_a, site_b, short)
    assert not stopped.converged and stopped.convergence_reason == "max_steps"
    assert stopped.steps == 3 and stopped.max_neb_force > 2e-4
    assert abs(stopped.saddle_energy - hop.energy_saddle) > 0.01
    assert stopped.barrier_status == "not_converged" and not stopped.has_resolved_barrier


def test_idpp_avoids_steric_clash_relative_to_linear():
    # Atom 3 swings around atom 0, passing 0.05 A from atom 0 under linear interpolation.
    reactant = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 1.5, 0.0],
            [0.0, 1.2, 0.05],
        ],
        dtype=np.float32,
    )
    product = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 1.5, 0.0],
            [0.0, -1.2, 0.05],
        ],
        dtype=np.float32,
    )

    lin = np.asarray(
        interpolate_neb_path(reactant, product, 9, method="linear", align=False),
        dtype=np.float64,
    )
    idpp = np.asarray(
        interpolate_neb_path(reactant, product, 9, method="idpp", align=False, idpp_max_steps=100),
        dtype=np.float64,
    )

    def min_pair_distance(band: np.ndarray) -> float:
        best = float("inf")
        for img in band[1:-1]:
            dist = np.linalg.norm(img[:, None, :] - img[None, :, :], axis=-1)
            np.fill_diagonal(dist, np.inf)
            best = min(best, float(np.min(dist)))
        return best

    lin_min = min_pair_distance(lin)
    idpp_min = min_pair_distance(idpp)
    assert lin_min < 0.1
    assert idpp_min > 1.0
    assert idpp_min > lin_min
    np.testing.assert_allclose(idpp[0], reactant, atol=1e-6)
    np.testing.assert_allclose(idpp[-1], product, atol=1e-6)

    # Exact 0.0 A collinear midpoint overlap also separates cleanly under IDPP.
    exact_r = reactant.copy()
    exact_p = product.copy()
    exact_r[3, 2] = 0.0
    exact_p[3, 2] = 0.0
    idpp_exact = np.asarray(
        interpolate_neb_path(exact_r, exact_p, 5, method="idpp", align=False, idpp_max_steps=100),
        dtype=np.float64,
    )
    assert np.isfinite(idpp_exact).all()
    assert min_pair_distance(idpp_exact) > 0.8

    # Collinear overlap along x where the moving atom has i < j (stationary atom at j > i).
    r_rev = np.array(
        [
            [-1.2, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [1.5, 1.5, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    p_rev = np.array(
        [
            [1.2, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [1.5, 1.5, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    idpp_rev = np.asarray(
        interpolate_neb_path(r_rev, p_rev, 5, method="idpp", align=False, idpp_max_steps=100),
        dtype=np.float64,
    )
    assert np.isfinite(idpp_rev).all()
    assert min_pair_distance(idpp_rev) > 0.8

    # Analytic IDPP forces match central finite differences across r < d, d < r < 2d, and r > 2d.
    fd_pos = np.array(
        [[0.0, 0.0, 0.0], [0.8, 0.1, -0.2], [2.1, -0.3, 0.4], [5.5, 0.6, -0.1]],
        dtype=np.float64,
    )
    fd_target = np.array(
        [
            [0.0, 1.2, 1.5, 2.0],
            [1.2, 0.0, 1.1, 1.8],
            [1.5, 1.1, 0.0, 1.3],
            [2.0, 1.8, 1.3, 0.0],
        ],
        dtype=np.float64,
    )
    _, f_analytic = _idpp_energy_forces(fd_pos, fd_target, None)
    f_numeric = np.zeros_like(f_analytic)
    eps = 1e-6
    for atom_idx in range(fd_pos.shape[0]):
        for coord_idx in range(3):
            p_plus = fd_pos.copy()
            p_minus = fd_pos.copy()
            p_plus[atom_idx, coord_idx] += eps
            p_minus[atom_idx, coord_idx] -= eps
            e_plus, _ = _idpp_energy_forces(p_plus, fd_target, None)
            e_minus, _ = _idpp_energy_forces(p_minus, fd_target, None)
            f_numeric[atom_idx, coord_idx] = -(e_plus - e_minus) / (2.0 * eps)
    np.testing.assert_allclose(f_analytic, f_numeric, atol=1e-8)

    # Periodic IDPP resolves the same clash when the scaffold sits across a box face.
    cell = Cell.cubic(10.0)
    shift = np.array([9.5, 5.0, 5.0], dtype=np.float32)
    r_pbc = np.asarray(cell.wrap(mx.array(reactant + shift)), dtype=np.float32)
    p_pbc = np.asarray(cell.wrap(mx.array(product + shift)), dtype=np.float32)
    idpp_pbc = np.asarray(
        interpolate_neb_path(r_pbc, p_pbc, 7, cell=cell, method="idpp", idpp_max_steps=100),
        dtype=np.float64,
    )
    min_pbc = float("inf")
    for img in idpp_pbc[1:-1]:
        diff = img[:, None, :] - img[None, :, :]
        mic = np.asarray(cell.minimum_image(mx.array(diff)), dtype=np.float64)
        dist = np.linalg.norm(mic, axis=-1)
        np.fill_diagonal(dist, np.inf)
        min_pbc = min(min_pbc, float(np.min(dist)))
    assert min_pbc > 1.0


def test_climb_does_not_prematurely_converge_before_climb_after_steps():
    # On V(x) = (x^2 - 1)^2, endpoints at x = -1.0 and x = 1.4 with interior
    # image at x = 0.2 have d_plus == d_minus == 1.2 and F_perp == 0, so the
    # regular non-climbing NEB force is identically 0 at step 0 even though
    # x = 0.2 is NOT the saddle (x = 0.0).
    band = np.array(
        [[[-1.0, 0.0, 0.0]], [[0.2, 0.0, 0.0]], [[1.4, 0.0, 0.0]]],
        dtype=np.float32,
    )
    term = DoubleWell1D()

    too_short = run_neb(
        band,
        term,
        config=NEBConfig(climb=True, climb_after_steps=5, force_tolerance=1e-3, max_steps=3),
    )
    assert not too_short.converged
    assert too_short.convergence_reason == "max_steps"
    assert too_short.steps == 3

    full = run_neb(
        band,
        term,
        config=NEBConfig(climb=True, climb_after_steps=5, force_tolerance=1e-4, max_steps=150),
    )
    assert full.converged
    assert full.convergence_reason == "force_tolerance"
    assert full.steps >= 5
    saddle_x = float(np.asarray(full.images[full.saddle_index])[0, 0])
    assert abs(saddle_x) <= 1e-3
    assert abs(full.saddle_energy - 1.0) <= 1e-4

    # When climb=False, regular NEB is allowed to converge immediately at step 0.
    non_climb = run_neb(
        band,
        term,
        config=NEBConfig(climb=False, climb_after_steps=5, force_tolerance=1e-3, max_steps=3),
    )
    assert non_climb.converged
    assert non_climb.convergence_reason == "force_tolerance"
    assert non_climb.steps == 0


@pytest.mark.parametrize("ends", [(2.0, 0.0), (0.0, 2.0), (-2.0, 1.5)])
def test_paths_without_a_barrier_converge_and_say_so(ends):
    # The climbing image used to run away past the higher endpoint and never converged.
    start, end = (np.array([[x, 0.0, 0.0]], dtype=np.float32) for x in ends)
    band = interpolate_neb_path(start, end, 7)
    result = run_neb(band, DownhillX(), config=NEBConfig(force_tolerance=1e-3))
    assert result.converged
    np.testing.assert_allclose(np.asarray(result.images), np.asarray(band), atol=1e-3)
    assert min(result.forward_barrier, result.reverse_barrier) < 0.0
    assert result.barrier_status == "below_endpoints" and not result.has_resolved_barrier


@pytest.mark.parametrize(
    ("reactant", "n_images"),
    [
        (0.0, 7),
        # A reactant that is not fully relaxed has a force pointing into the band.
        (-0.006, 7),
        # Here the first climb jumps over both the barrier and the reactant.
        (0.0, 5),
        (-0.006, 5),
    ],
)
def test_climbing_finds_a_barrier_hidden_before_the_first_image(reactant, n_images):
    # E = 6 x^2 - 40 x^3 / 3 has a minimum at 0 and its only maximum at x = 0.3, E = 0.18.
    # The first image starts beyond it and below the reactant.
    class HiddenBarrier:
        def energy_forces(self, positions, cell=None, pairs=None):
            x = positions[:, 0]
            rest = positions[:, 1:]
            energy = mx.sum(6.0 * x**2 - 40.0 * x**3 / 3.0) + 0.5 * mx.sum(rest * rest)
            return energy, mx.concatenate([(40.0 * x**2 - 12.0 * x)[:, None], -rest], axis=1)

    ends = np.array([[reactant, 0.0, 0.0]]), np.array([[3.0, 0.0, 0.0]])
    band = interpolate_neb_path(*ends, n_images)
    assert float(HiddenBarrier().energy_forces(band[1])[0]) < 0.0
    for path, index in ((band, 1), (band[::-1], n_images - 2)):
        result = run_neb(path, HiddenBarrier(), config=NEBConfig(force_tolerance=1e-3))
        assert result.has_resolved_barrier and result.saddle_index == index
        assert abs(result.saddle_energy - 0.18) <= 1e-5


def test_barrier_status_separates_flat_and_unrefined_bands():
    # Evenly spaced images without climbing converge on both sides of the saddle at E = 1.
    band = interpolate_neb_path(np.array([[-1.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]), 4)
    result = run_neb(band, DoubleWell1D(), config=NEBConfig(climb=False, force_tolerance=1e-3))
    assert result.converged and result.saddle_energy == pytest.approx((8.0 / 9.0) ** 2, abs=1e-5)
    assert result.barrier_status == "not_climbed" and not result.has_resolved_barrier

    class RoundingNoise:
        """A flat surface whose float32 energies differ in the last bit."""

        def energy_forces(self, positions, cell=None, pairs=None):
            bit = 0.0078125 * float(abs(float(positions[0, 0])) < 0.9)
            return mx.array(1e5 + bit, dtype=mx.float32), mx.zeros_like(positions)

    flat = run_neb(band, RoundingNoise(), config=NEBConfig(spring_constant=1e-6))
    assert flat.converged and flat.forward_barrier > 0.0
    assert flat.barrier_status == "below_endpoints"

    class Trough:
        """A valley floor along x with no barrier, ``E = 0.5 y^2``."""

        def energy_forces(self, positions, cell=None, pairs=None):
            y = positions[0, 1]
            zero = mx.zeros_like(y)
            return 0.5 * y * y, mx.stack([zero, -y, zero])[None]

    # The middle image sits slightly up the wall. Its energy is only unconverged force.
    band = np.array([[[-1.0, 0.0, 0.0]], [[0.0, 0.01, 0.0]], [[1.0, 0.0, 0.0]]], dtype=np.float32)
    trough = run_neb(band, Trough(), config=NEBConfig(climb_after_steps=0))
    assert trough.converged and 4e-5 < trough.forward_barrier < 6e-5
    assert trough.barrier_status == "below_endpoints"


def test_each_image_evaluation_reads_one_energy_and_one_force_array(monkeypatch):
    reads = []

    class CountingNumpy:
        def __getattr__(self, name):
            return getattr(np, name)

        def asarray(self, value, *args, **kwargs):
            if isinstance(value, mx.array):
                reads.append(value.shape)
            return np.asarray(value, *args, **kwargs)

    band = interpolate_neb_path(np.array([[-1.0, 0.2, 0.0]]), np.array([[1.0, 0.2, 0.0]]), 5)
    monkeypatch.setattr(neb_module, "np", CountingNumpy())
    counts = []
    for steps in (2, 6):
        reads.clear()
        config = NEBConfig(climb_after_steps=0, force_tolerance=1e-12, max_steps=steps)
        assert run_neb(band, DoubleWell1D(), config=config).steps == steps
        counts.append((reads.count(()), reads.count((1, 3))))
    # Four more steps of three interior images.
    assert (counts[1][0] - counts[0][0], counts[1][1] - counts[0][1]) == (12, 12)


def test_non_finite_force_term_never_reports_converged():
    band = np.array(
        [[[-1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]],
        dtype=np.float32,
    )

    res_init = run_neb(band, _NaNOnCallForceTerm(fail_after=0), config=NEBConfig(max_steps=10))
    assert not res_init.converged
    assert res_init.convergence_reason == "non_finite"
    assert res_init.steps == 0

    # Fail after initial 2 endpoints + 1 interior image (on step 1).
    res_step = run_neb(band, _NaNOnCallForceTerm(fail_after=3), config=NEBConfig(max_steps=10))
    assert not res_step.converged
    assert res_step.convergence_reason == "non_finite"

    # Overflow inside NEB force projection on step 1 leaves step-0 state atomically intact.
    band_f64 = mx.array(
        [[[-1.0, 0.0, 0.0]], [[0.3, 0.3, 0.0]], [[1.0, 1.0, 0.0]]],
        dtype=mx.float64,
    )
    res_atomic = run_neb(
        band_f64,
        _OverflowProjectionOnStep1(),
        config=NEBConfig(climb=False, force_tolerance=1e-6, max_steps=5, record_history=True),
    )
    assert not res_atomic.converged
    assert res_atomic.convergence_reason == "non_finite"
    assert res_atomic.steps == 0
    assert res_atomic.images_history is not None
    assert res_atomic.energies_history is not None
    assert res_atomic.images_history.shape[0] == 1
    np.testing.assert_allclose(np.asarray(res_atomic.images), res_atomic.images_history[-1])
    np.testing.assert_allclose(res_atomic.energies, res_atomic.energies_history[-1])
    assert np.isfinite(res_atomic.max_neb_force)

    # Overflow-safe FIRE handles huge finite forces without freezing or NaN.
    fire = _GlobalFireState((1, 1, 3), dt_init=0.1, dt_max=0.5)
    huge_force = np.array([[[1e200, 0.0, 0.0]]], dtype=np.float64)
    disp1 = fire.step(huge_force, max_move=0.2)
    disp2 = fire.step(huge_force, max_move=0.2)
    assert np.isfinite(disp1).all() and np.isfinite(disp2).all()
    np.testing.assert_allclose(disp1, [[[0.2, 0.0, 0.0]]], atol=1e-12)
    np.testing.assert_allclose(disp2, [[[0.2, 0.0, 0.0]]], atol=1e-12)


def test_neb_config_and_input_validation():
    # Bool rejection on numeric config arguments.
    for kwarg in (
        {"spring_constant": True},
        {"climb_after_steps": True},
        {"force_tolerance": True},
        {"max_steps": False},
        {"dt_init": True},
        {"dt_max": True},
        {"max_move": True},
    ):
        with pytest.raises(ValueError):
            NEBConfig(**kwarg)

    # Non-bool rejection on boolean config arguments.
    with pytest.raises(TypeError):
        NEBConfig(climb=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        NEBConfig(record_history=0)  # type: ignore[arg-type]

    # Non-finite, non-positive, negative, and ordering checks.
    for kwarg in (
        {"spring_constant": 0.0},
        {"spring_constant": -1.0},
        {"spring_constant": float("nan")},
        {"spring_constant": float("inf")},
        {"force_tolerance": 0.0},
        {"force_tolerance": float("nan")},
        {"max_steps": -1},
        {"max_steps": 2.5},
        {"climb_after_steps": -1},
        {"dt_init": 0.0},
        {"dt_max": float("inf")},
        {"dt_init": 0.6, "dt_max": 0.5},
        {"max_move": -0.1},
    ):
        with pytest.raises(ValueError):
            NEBConfig(**kwarg)

    valid_a = np.zeros((2, 3), dtype=np.float32)
    valid_b = np.ones((2, 3), dtype=np.float32)

    # interpolate_neb_path validation.
    with pytest.raises(ValueError, match="n_images"):
        interpolate_neb_path(valid_a, valid_b, 2)
    with pytest.raises(ValueError, match="n_images"):
        interpolate_neb_path(valid_a, valid_b, True)
    with pytest.raises(ValueError, match="unknown interpolation method"):
        interpolate_neb_path(valid_a, valid_b, 5, method="cubic")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="align"):
        interpolate_neb_path(valid_a, valid_b, 5, align=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="idpp_max_steps"):
        interpolate_neb_path(valid_a, valid_b, 5, idpp_max_steps=-1)
    with pytest.raises(ValueError, match="same shape"):
        interpolate_neb_path(valid_a, np.ones((3, 3), dtype=np.float32), 5)
    with pytest.raises(ValueError, match="finite"):
        bad = valid_a.copy()
        bad[0, 0] = np.nan
        interpolate_neb_path(bad, valid_b, 5)
    with pytest.raises(ValueError, match="finite"):
        bad_inf = valid_b.copy()
        bad_inf[0, 1] = np.inf
        interpolate_neb_path(valid_a, bad_inf, 5)
    with pytest.raises(ValueError, match="real numeric dtype"):
        interpolate_neb_path(np.ones((2, 3), dtype=bool), valid_b, 5)
    with pytest.raises(ValueError, match="real numeric dtype"):
        interpolate_neb_path(np.ones((2, 3), dtype=np.complex64), valid_b, 5)
    with pytest.raises(ValueError, match="real numeric dtype"):
        interpolate_neb_path(valid_a, mx.ones((2, 3), dtype=mx.complex64), 5)
    with pytest.raises(ValueError, match="real numeric dtype"):
        obj_arr = np.array([[1.0, None, 0.0], [0.0, 0.0, 0.0]], dtype=object)
        interpolate_neb_path(obj_arr, valid_b, 5)

    # run_neb validation.
    term = DoubleWell1D()
    with pytest.raises(ValueError, match="at least 3 images"):
        run_neb(np.zeros((2, 1, 3), dtype=np.float32), term)
    with pytest.raises(ValueError, match="shape"):
        run_neb(np.zeros((3, 3), dtype=np.float32), term)
    with pytest.raises(ValueError, match="at least one atom"):
        run_neb(np.zeros((3, 0, 3), dtype=np.float32), term)
    with pytest.raises(ValueError, match="finite"):
        nan_band = np.zeros((3, 1, 3), dtype=np.float32)
        nan_band[1, 0, 0] = np.nan
        run_neb(nan_band, term)
    with pytest.raises(ValueError, match="real numeric dtype"):
        run_neb(np.zeros((3, 1, 3), dtype=np.complex128), term)
    with pytest.raises(ValueError, match="force_terms"):
        run_neb(np.zeros((3, 1, 3), dtype=np.float32), [])
    with pytest.raises(TypeError, match="NEBConfig"):
        run_neb(np.zeros((3, 1, 3), dtype=np.float32), term, config={})  # type: ignore[arg-type]
    manager = NeighborListManager(cell=Cell.cubic(10.0), cutoff=3.0, skin=0.5)
    with pytest.raises(ValueError, match="cell must be provided"):
        run_neb(np.zeros((3, 1, 3), dtype=np.float32), term, cell=None, neighbor_manager=manager)


def test_periodic_float64_neb_preserves_sub_float32_precision_and_cell_limit(monkeypatch):
    delta = 1e-10
    two_pi = 2.0 * np.pi
    tri_h = np.array([[8.0, 0.0, 0.0], [2.0, 8.0, 0.0], [-2.0, 4.0, 8.0]], dtype=np.float64)
    ortho_h = np.diag([8.0, 8.0, 8.0])
    cells = (
        (Cell.orthorhombic([8.0, 8.0, 8.0]), ortho_h),
        (Cell(ortho_h.tolist()), ortho_h),
        (Cell.triclinic(tri_h.tolist()), tri_h),
    )

    class PeriodicLatticeWave:
        def __init__(self, h_inv_np: np.ndarray, *, autograd: bool = False) -> None:
            self.h_inv_np = h_inv_np
            self.use_autograd_forces = autograd
            self.seen_dtypes: list[mx.Dtype] = []

        def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
            del cell
            self.seen_dtypes.append(positions.dtype)
            h_inv = mx.array(self.h_inv_np, dtype=positions.dtype)
            return mx.sum(1.0 - mx.cos(two_pi * (positions @ h_inv)))

        def energy_forces(self, positions: mx.array, cell: Cell | None = None, pairs=None):
            del cell, pairs
            self.seen_dtypes.append(positions.dtype)
            h_inv = mx.array(self.h_inv_np, dtype=positions.dtype)
            s = positions @ h_inv
            return mx.sum(1.0 - mx.cos(two_pi * s)), -((two_pi * mx.sin(two_pi * s)) @ h_inv.T)

    for cell, h_mat in cells:
        h_inv = np.linalg.inv(h_mat)
        s_energy = np.array(
            [
                [[1.25, 1.0 - delta, -2.0 + delta]],
                [[1.25 + delta, 1.0 + delta, -2.0 + 2.0 * delta]],
                [[1.25 + 2.0 * delta, 1.0 + 3.0 * delta, -2.0 + 3.0 * delta]],
            ],
            dtype=np.float64,
        )
        band_energy = mx.array(s_energy @ h_mat, dtype=mx.float64)
        expected_s = np.array(
            [
                [0.25, 1.0 - delta, delta],
                [0.25 + delta, delta, 2.0 * delta],
                [0.25 + 2.0 * delta, 3.0 * delta, 3.0 * delta],
            ],
            dtype=np.float64,
        )
        expected_e = np.sum(1.0 - np.cos(two_pi * expected_s), axis=1)

        for autograd in (False, True):
            wave = PeriodicLatticeWave(h_inv, autograd=autograd)
            res = run_neb(
                band_energy,
                wave,
                cell=cell,
                config=NEBConfig(climb=False, max_steps=0, record_history=True),
            )
            assert res.images.dtype == mx.float64
            assert wave.seen_dtypes == [mx.float64, mx.float64, mx.float64]
            wrapped_s = np.asarray(res.images, dtype=np.float64)[:, 0, :] @ h_inv
            np.testing.assert_allclose(wrapped_s, expected_s, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(
                res.energies - res.energies[0],
                expected_e - expected_e[0],
                rtol=0.0,
                atol=1e-15,
            )

        s_force = np.array(
            [[[1.0 + delta, -0.1, 0.0]], [[1.0 + delta, 0.0, 0.0]], [[1.0 + delta, 0.1, 0.0]]],
            dtype=np.float64,
        )
        res_f = run_neb(
            mx.array(s_force @ h_mat, dtype=mx.float64),
            PeriodicLatticeWave(h_inv),
            cell=cell,
            config=NEBConfig(climb=False, force_tolerance=1e-11, max_steps=0),
        )
        assert not res_f.converged
        tau = h_mat[1] / np.linalg.norm(h_mat[1])
        true_f1 = -np.array([two_pi * np.sin(two_pi * delta), 0.0, 0.0]) @ h_inv.T
        expected_f_perp = float(np.linalg.norm(true_f1 - np.dot(true_f1, tau) * tau))
        assert res_f.max_neb_force == pytest.approx(expected_f_perp, rel=0.0, abs=1e-15)

    # Periodic float64 interpolation keeps sub-float32 half-box shifts, and float32 stays float32.
    ortho_cell = Cell.cubic(8.0)
    interp64 = interpolate_neb_path(
        mx.array([[0.0, 0.0, 0.0]], dtype=mx.float64),
        mx.array([[12.0 - delta, 0.0, 0.0]], dtype=mx.float64),
        3,
        cell=ortho_cell,
    )
    assert interp64.dtype == mx.float64
    np.testing.assert_allclose(
        np.asarray(interp64[1], dtype=np.float64),
        [[2.0 - 0.5 * delta, 0.0, 0.0]],
        rtol=0.0,
        atol=1e-15,
    )
    # Two-side triclinic Voronoi bisector discriminator on [[8, 0, 0], [2, 8, 0], [-2, 4, 8]].
    tri_cell = cells[2][0]
    zeros64 = mx.array([[0.0, 0.0, 0.0]], dtype=mx.float64)
    eps_voronoi = 1e-8
    mid_plus = interpolate_neb_path(
        zeros64, mx.array([[4.0 + eps_voronoi, 0.75, 0.0]], dtype=mx.float64), 3, cell=tri_cell
    )[1]
    mid_minus = interpolate_neb_path(
        zeros64, mx.array([[4.0 - eps_voronoi, 0.75, 0.0]], dtype=mx.float64), 3, cell=tri_cell
    )[1]
    np.testing.assert_allclose(
        np.asarray(mid_plus, dtype=np.float64),
        [[-2.0 + 0.5 * eps_voronoi, 0.375, 0.0]],
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        np.asarray(mid_minus, dtype=np.float64),
        [[2.0 - 0.5 * eps_voronoi, 0.375, 0.0]],
        rtol=0.0,
        atol=1e-15,
    )
    wave_f32 = PeriodicLatticeWave(np.linalg.inv(ortho_h))
    res_f32 = run_neb(
        np.asarray(s_force @ ortho_h, dtype=np.float32),
        wave_f32,
        cell=ortho_cell,
        config=NEBConfig(climb=False, max_steps=0),
    )
    assert res_f32.images.dtype == mx.float32
    assert all(dt == mx.float32 for dt in wave_f32.seen_dtypes)

    # Periodic float64 optimization reads only one energy and one force array per image evaluation.
    reads: list[tuple[int, ...]] = []

    class CountingNumpy:
        def __getattr__(self, name):
            return getattr(np, name)

        def asarray(self, value, *args, **kwargs):
            if isinstance(value, mx.array):
                reads.append(value.shape)
            return np.asarray(value, *args, **kwargs)

    monkeypatch.setattr(neb_module, "np", CountingNumpy())
    counts = []
    step_band = mx.array(s_force @ tri_h, dtype=mx.float64)
    for steps in (1, 4):
        reads.clear()
        cfg = NEBConfig(climb=False, force_tolerance=1e-15, max_steps=steps)
        assert (
            run_neb(
                step_band, PeriodicLatticeWave(np.linalg.inv(tri_h)), cell=cells[2][0], config=cfg
            ).steps
            == steps
        )
        counts.append((reads.count(()), reads.count((1, 3)), len(reads)))
    assert tuple(counts[1][i] - counts[0][i] for i in range(3)) == (3, 3, 6)
    monkeypatch.undo()

    # Residual Cell binary32 limit: interior offsets stay exact, and boundary wraps use float32(L).
    non_dyadic_cell = Cell.cubic(10.1)
    l_stored = float(np.asarray(non_dyadic_cell.matrix, dtype=np.float64)[0, 0])
    assert abs(l_stored - 10.1) > 1e-7
    nd_band = mx.array(
        [[[5.0 + delta, 0.0, 0.0]], [[11.0 + delta, 0.0, 0.0]], [[5.0 + 2.0 * delta, 0.0, 0.0]]],
        dtype=mx.float64,
    )
    nd_res = run_neb(
        nd_band,
        PeriodicLatticeWave(np.diag([1.0 / l_stored] * 3)),
        cell=non_dyadic_cell,
        config=NEBConfig(climb=False, max_steps=0),
    )
    nd_wrapped = np.asarray(nd_res.images, dtype=np.float64)[:, 0, 0]
    assert nd_wrapped[0] == pytest.approx(5.0 + delta, rel=0.0, abs=1e-15)
    assert nd_wrapped[1] == pytest.approx((11.0 + delta) - l_stored, rel=0.0, abs=1e-15)


def _make_fixed_cell_periodic_replay_control() -> tuple[
    Cell, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Build a synthetic 5-image periodic 4-atom vacancy-hop control path."""

    box = 5.75
    cell = Cell.cubic(box)
    cell_matrix = np.diag([box, box, box])
    image_cells = np.broadcast_to(cell_matrix, (5, 3, 3)).copy()

    # Atom 0 hops across the x = 5.75 periodic face with uneven spacing around image 1
    # so spring projection is non-zero while all interior tangents stay exact along +x.
    x_hop = np.array([5.09, 5.39, 5.75, 6.08, 6.41], dtype=np.float64)
    spectators = np.array(
        [
            [1.4375, 1.4375, 1.4375],
            [2.875, 4.3125, 1.4375],
            [4.3125, 2.875, 4.3125],
        ],
        dtype=np.float64,
    )
    images = np.empty((5, 4, 3), dtype=np.float64)
    for idx, x_val in enumerate(x_hop):
        images[idx, 0] = [x_val % box, 2.875, 2.875]
        images[idx, 1:] = spectators

    energies = np.array([-250.00, -249.62, -249.20, -249.54, -249.85], dtype=np.float64)
    forces = np.zeros((5, 4, 3), dtype=np.float64)
    # Non-zero, distinct raw endpoint forces so unrelaxed endpoints are never hidden.
    forces[0, 0] = [0.09, 0.12, 0.0]
    forces[4, 3] = [0.0, 0.06, 0.08]
    # Large raw parallel slope forces on interior images 1 and 3, small NEB residuals.
    forces[1, 0] = [-1.40, 0.010, 0.0]
    forces[1, 1] = [0.0, 0.020, 0.0]
    forces[2, 0] = [0.012, 0.005, 0.0]
    forces[2, 1] = [0.0, 0.004, 0.0]
    forces[3, 0] = [1.25, 0.0, 0.008]
    forces[3, 2] = [0.0, 0.0, 0.018]
    return cell, image_cells, images, energies, forces


def test_replay_neb_path_fixed_cell_periodic_control_and_statuses():
    cell, image_cells, images, energies, forces = _make_fixed_cell_periodic_replay_control()
    species = [["Fe", "Fe", "Fe", "Fe"] for _ in range(5)]
    charges = [0.0] * 5
    spins = [8.0] * 5

    res = replay_neb_path(
        images,
        energies,
        forces,
        cell=cell,
        image_cells=image_cells,
        species=species,
        charges=charges,
        spins=spins,
        spring_constant=0.5,
        climb=True,
        force_tolerance=0.05,
    )

    assert isinstance(res, NEBPathReplayResult)
    assert res.neb_result.steps == 0
    assert res.neb_result.images.dtype == mx.float64
    assert res.neb_result.converged
    assert res.neb_result.convergence_reason == "force_tolerance"
    assert res.barrier_status == "resolved"
    assert res.has_resolved_barrier

    # Read-only float64 NumPy outputs.
    for arr in (res.energies, res.raw_max_image_forces, res.interior_neb_forces):
        assert arr.dtype == np.float64
        assert not arr.flags.writeable
    np.testing.assert_allclose(res.energies, energies, rtol=0.0, atol=1e-14)

    # Barriers and saddle index.
    assert res.saddle_index == 2
    assert res.forward_barrier == pytest.approx(0.80, rel=0.0, abs=1e-13)
    assert res.reverse_barrier == pytest.approx(0.65, rel=0.0, abs=1e-13)

    # Raw per-image forces stay strictly distinct from projected NEB residuals.
    expected_raw = np.array(
        [
            0.15,
            float(np.hypot(1.40, 0.010)),
            float(np.hypot(0.012, 0.005)),
            float(np.hypot(1.25, 0.008)),
            0.10,
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(res.raw_max_image_forces, expected_raw, rtol=0.0, atol=1e-13)
    assert res.endpoint_max_forces == (
        pytest.approx(0.15, rel=0.0, abs=1e-13),
        pytest.approx(0.10, rel=0.0, abs=1e-13),
    )
    assert res.max_raw_interior_force == pytest.approx(expected_raw[1], rel=0.0, abs=1e-13)

    # Analytic interior NEB forces:
    # image 1: d_plus - d_minus = 0.36 - 0.30 = 0.06 -> f_spring = 0.5 * 0.06 = 0.03 along +x.
    # image 2 (climbing): f_climb on atom 0 = (-0.012, 0.005, 0.0) -> norm = 0.013.
    # image 3: d_plus - d_minus = 0 -> max perp force is 0.018 on atom 2.
    expected_neb_climb = np.array(
        [float(np.hypot(0.03, 0.010)), 0.013, 0.018],
        dtype=np.float64,
    )
    np.testing.assert_allclose(res.interior_neb_forces, expected_neb_climb, rtol=0.0, atol=1e-12)
    assert res.max_neb_force == pytest.approx(float(np.max(expected_neb_climb)), rel=0.0, abs=1e-12)
    assert res.endpoint_max_forces[0] > res.max_neb_force
    assert res.max_raw_interior_force > 40.0 * res.max_neb_force

    # Exact barrier, endpoint, and interior residual exchange under path reversal.
    rev = replay_neb_path(
        images[::-1],
        energies[::-1],
        forces[::-1],
        cell=cell,
        image_cells=image_cells[::-1],
        species=species[::-1],
        charges=charges[::-1],
        spins=spins[::-1],
        spring_constant=0.5,
        climb=True,
        force_tolerance=0.05,
    )
    assert rev.barrier_status == "resolved" and rev.has_resolved_barrier
    assert rev.saddle_index == 2
    assert rev.forward_barrier == pytest.approx(res.reverse_barrier, rel=0.0, abs=1e-13)
    assert rev.reverse_barrier == pytest.approx(res.forward_barrier, rel=0.0, abs=1e-13)
    assert rev.endpoint_max_forces == (res.endpoint_max_forces[1], res.endpoint_max_forces[0])
    np.testing.assert_allclose(
        rev.raw_max_image_forces, res.raw_max_image_forces[::-1], rtol=0.0, atol=1e-14
    )
    np.testing.assert_allclose(
        rev.interior_neb_forces, res.interior_neb_forces[::-1], rtol=0.0, atol=1e-12
    )
    assert rev.max_neb_force == pytest.approx(res.max_neb_force, rel=0.0, abs=1e-12)

    # Tight force tolerance classifies the same path as not_converged.
    tight = replay_neb_path(
        images,
        energies,
        forces,
        cell=cell,
        spring_constant=0.5,
        climb=True,
        force_tolerance=0.02,
    )
    assert not tight.neb_result.converged
    assert tight.barrier_status == "not_converged"
    assert not tight.has_resolved_barrier

    # Disabling climb changes the saddle projection and classifies as not_climbed.
    no_climb = replay_neb_path(
        images,
        energies,
        forces,
        cell=cell,
        spring_constant=0.5,
        climb=False,
        force_tolerance=0.05,
    )
    assert no_climb.neb_result.converged
    assert no_climb.barrier_status == "not_climbed"
    assert not no_climb.has_resolved_barrier
    # Image 2 non-climbing: d_plus - d_minus = 0.33 - 0.36 = -0.03 -> f_spring = -0.015.
    expected_saddle_non_climb = float(np.hypot(-0.015, 0.005))
    assert no_climb.interior_neb_forces[1] == pytest.approx(
        expected_saddle_non_climb, rel=0.0, abs=1e-12
    )
    assert no_climb.interior_neb_forces[1] != pytest.approx(
        res.interior_neb_forces[1], rel=0.0, abs=1e-4
    )

    # Monotone downhill path converges numerically and reports below_endpoints.
    downhill_energies = np.array([-249.20, -249.35, -249.50, -249.65, -249.80], dtype=np.float64)
    downhill_forces = np.zeros_like(forces)
    downhill_forces[1:4, 0, 0] = 0.50
    downhill = replay_neb_path(
        images,
        downhill_energies,
        downhill_forces,
        cell=cell,
        spring_constant=0.5,
        climb=True,
        force_tolerance=0.60,
    )
    assert downhill.neb_result.converged
    assert downhill.barrier_status == "below_endpoints"
    assert not downhill.has_resolved_barrier

    # Non-periodic replay and periodic self-hop with identical wrapped endpoints work cleanly.
    non_periodic = replay_neb_path(
        images,
        energies,
        forces,
        cell=None,
        species=["Fe", "Fe", "Fe", "Fe"],
        charges=0.0,
        spins="collinear",
        spring_constant=0.5,
        climb=True,
        force_tolerance=0.05,
    )
    assert non_periodic.neb_result.steps == 0
    assert non_periodic.forward_barrier == pytest.approx(0.80, rel=0.0, abs=1e-13)

    # Endpoints 0 and 4 wrap to the exact same position x = 0.0 (periodic self-hop),
    # while preserving sub-float32 energy differences.
    delta = 1e-10
    self_cell = Cell.cubic(8.0)
    self_images = np.array(
        [
            [[0.0, 4.0, 4.0]],
            [[2.0, 4.0, 4.0]],
            [[4.0, 4.0, 4.0]],
            [[6.0, 4.0, 4.0]],
            [[8.0, 4.0, 4.0]],
        ],
        dtype=np.float64,
    )
    self_energies = np.array([0.0, 0.5, 1.0 + delta, 0.5, 2.0 * delta], dtype=np.float64)
    self_forces = np.zeros_like(self_images)
    self_res = replay_neb_path(
        self_images,
        self_energies,
        self_forces,
        cell=self_cell,
        species=[0],
        force_tolerance=1e-12,
    )
    assert self_res.barrier_status == "resolved"
    assert self_res.forward_barrier == pytest.approx(1.0 + delta, rel=0.0, abs=1e-15)
    assert self_res.reverse_barrier == pytest.approx(1.0 - delta, rel=0.0, abs=1e-15)

    # Realistic non-dyadic float64 cell matrices (e.g. 5.66 A) pass default cell_tolerance=1e-6.
    nd_mats = np.broadcast_to(np.diag([5.66, 5.66, 5.66]), (5, 3, 3)).copy()
    nd_res = replay_neb_path(
        images,
        energies,
        forces,
        cell=Cell.cubic(5.66),
        image_cells=nd_mats,
        spring_constant=0.5,
        climb=True,
        force_tolerance=0.05,
    )
    assert nd_res.barrier_status == "resolved"

    # Orthorhombic (n_images, 3) length array passes for fixed cell and fails on drift.
    ortho_lengths = np.broadcast_to(np.array([5.75, 5.75, 5.75]), (5, 3)).copy()
    ortho_res = replay_neb_path(
        images,
        energies,
        forces,
        cell=cell,
        image_cells=ortho_lengths,
        spring_constant=0.5,
        climb=True,
        force_tolerance=0.05,
    )
    assert ortho_res.barrier_status == "resolved"
    bad_ortho = ortho_lengths.copy()
    bad_ortho[2, 1] += 0.01
    with pytest.raises(ValueError, match="changing-cell"):
        replay_neb_path(images, energies, forces, cell=cell, image_cells=bad_ortho)


def test_replay_neb_path_requests_memory_before_copying_the_band(monkeypatch):
    requests: list[int] = []

    def deny(*, additional_bytes: int) -> int:
        requests.append(additional_bytes)
        raise MemoryError("budget exhausted")

    orig_array = np.array

    def guarded_array(obj, *args, **kwargs):
        if np.size(obj) > 1024:
            pytest.fail(f"copied large array of size {np.size(obj)} before admission")
        return orig_array(obj, *args, **kwargs)

    monkeypatch.setattr(neb_module._admission, "admit", deny)
    monkeypatch.setattr(np, "array", guarded_array)
    # Large enough to exceed the guard above, and harmless if the request came too late.
    for n_images, n_atoms in ((5, 400), (5, 800), (9, 400)):
        band = np.broadcast_to(np.zeros((1, 3), dtype=np.float32), (n_images, n_atoms, 3))
        with pytest.raises(MemoryError, match="budget exhausted"):
            replay_neb_path(band, np.zeros(n_images, dtype=np.float64), band)
    # Float64 images, forces, the unwrapped path and its wrapped copy exist together.
    least = 4 * 24 * 5 * 400
    assert requests[0] >= least
    assert requests[1] - requests[0] >= least
    assert requests[2] - requests[0] >= 4 * 24 * 4 * 400


def test_replay_neb_path_preserves_source_energy_precision_for_barrier_resolution():
    images = np.zeros((3, 1, 3), dtype=np.float64)
    images[:, 0, 0] = [-1.0, 0.0, 1.0]
    forces = np.zeros_like(images)

    # Single float32 ULP at -1000 is 6.10e-5, below 4 * finfo(float32).eps * 1000 = 4.77e-4.
    x32 = np.float32(-1000.0)
    e32_ulp = np.array([x32, np.nextafter(x32, np.float32(0.0)), x32], dtype=np.float32)
    res_f32_np = replay_neb_path(images, e32_ulp, forces, climb=True)
    assert res_f32_np.forward_barrier > 0.0
    assert res_f32_np.barrier_status == "below_endpoints"
    assert not res_f32_np.has_resolved_barrier

    res_f32_mx = replay_neb_path(images, mx.array(e32_ulp, dtype=mx.float32), forces, climb=True)
    assert res_f32_mx.barrier_status == "below_endpoints"
    assert not res_f32_mx.has_resolved_barrier

    # Analogous float64 single-ULP bump is also below_endpoints.
    x64 = np.float64(-1000.0)
    e64_ulp = np.array([x64, np.nextafter(x64, np.float64(0.0)), x64], dtype=np.float64)
    res_f64_ulp = replay_neb_path(images, e64_ulp, forces, climb=True)
    assert res_f64_ulp.forward_barrier > 0.0
    assert res_f64_ulp.barrier_status == "below_endpoints"
    assert not res_f64_ulp.has_resolved_barrier

    # Real float32 barrier well above 4-ULP resolution still classifies as resolved.
    e32_real = np.array([-1000.0, -999.2, -999.85], dtype=np.float32)
    res_f32_real = replay_neb_path(images, e32_real, forces, climb=True)
    assert res_f32_real.barrier_status == "resolved"
    assert res_f32_real.has_resolved_barrier
    assert res_f32_real.forward_barrier == pytest.approx(0.8, abs=1e-4)
    assert res_f32_real.reverse_barrier == pytest.approx(0.65, abs=1e-4)


def test_replay_neb_path_rejects_changing_cells_and_invalid_inputs():
    cell, image_cells, images, energies, forces = _make_fixed_cell_periodic_replay_control()

    # Refusal of Li3PO4-like ~0.03 A cell drift (array and Cell sequence forms).
    li3po4_cell = Cell.orthorhombic([10.50, 6.12, 4.92])
    li3po4_mats = np.broadcast_to(np.diag([10.50, 6.12, 4.92]), (5, 3, 3)).copy()
    li3po4_mats[2, 0, 0] += 0.03
    with pytest.raises(ValueError, match="changing-cell"):
        replay_neb_path(
            images,
            energies,
            forces,
            cell=li3po4_cell,
            image_cells=li3po4_mats,
        )
    li3po4_cell_objs = [Cell(mat) for mat in li3po4_mats]
    with pytest.raises(ValueError, match="changing-cell"):
        replay_neb_path(
            images,
            energies,
            forces,
            cell=li3po4_cell,
            image_cells=li3po4_cell_objs,
        )

    # Refusal of MgSc2Se4-like ~0.0035 A cell drift.
    mg_cell = Cell.cubic(11.20)
    mg_mats = np.broadcast_to(np.diag([11.20, 11.20, 11.20]), (5, 3, 3)).copy()
    mg_mats[3, 0, 0] += 0.0035
    with pytest.raises(ValueError, match="changing-cell"):
        replay_neb_path(
            images,
            energies,
            forces,
            cell=mg_cell,
            image_cells=mg_mats,
        )

    # Opposite small drifts around image 0 whose total span exceeds cell_tolerance.
    sym_cell = Cell.cubic(10.0)
    sym_mats = np.broadcast_to(np.diag([10.0, 10.0, 10.0]), (5, 3, 3)).copy()
    sym_mats[1, 0, 0] += 7e-7
    sym_mats[2, 0, 0] -= 7e-7
    with pytest.raises(ValueError, match="changing-cell"):
        replay_neb_path(
            images,
            energies,
            forces,
            cell=sym_cell,
            image_cells=sym_mats,
            cell_tolerance=1e-6,
        )

    # Constant image_cells that do not match the fixed reference cell.
    with pytest.raises(ValueError, match="does not match fixed cell"):
        replay_neb_path(
            images,
            energies,
            forces,
            cell=Cell.cubic(10.0),
            image_cells=image_cells,
        )

    # image_cells without a fixed cell, wrong length, bad shape, or non-positive det.
    with pytest.raises(ValueError, match="cell must be provided"):
        replay_neb_path(images, energies, forces, cell=None, image_cells=image_cells)
    with pytest.raises(ValueError, match="image_cells"):
        replay_neb_path(images, energies, forces, cell=cell, image_cells=image_cells[:4])
    with pytest.raises(ValueError, match="determinant"):
        bad_det = image_cells.copy()
        bad_det[0, 0, 0] = -5.66
        replay_neb_path(images, energies, forces, cell=cell, image_cells=bad_det)
    with pytest.raises(ValueError, match="finite"):
        nan_cells = image_cells.copy()
        nan_cells[1, 0, 0] = np.nan
        replay_neb_path(images, energies, forces, cell=cell, image_cells=nan_cells)

    # Mismatched per-image species (composition change and atom-order swap).
    bad_comp = [["Li", "P", "O", "O"]] * 5
    bad_comp[2] = ["Li", "Li", "O", "O"]
    with pytest.raises(ValueError, match="inconsistent species"):
        replay_neb_path(images, energies, forces, cell=cell, species=bad_comp)

    swapped_order = np.array([["Li", "P", "O", "O"]] * 5)
    swapped_order[1] = ["P", "Li", "O", "O"]
    with pytest.raises(ValueError, match="inconsistent species"):
        replay_neb_path(images, energies, forces, cell=cell, species=swapped_order)

    with pytest.raises(ValueError, match="species"):
        replay_neb_path(images, energies, forces, cell=cell, species="FeFeFeFe")
    with pytest.raises(ValueError, match="species"):
        replay_neb_path(images, energies, forces, cell=cell, species=["Fe", "Fe"])
    with pytest.raises(ValueError, match="species"):
        replay_neb_path(images, energies, forces, cell=cell, species=[-1, 26, 26, 26])
    with pytest.raises(ValueError, match="species"):
        replay_neb_path(images, energies, forces, cell=cell, species=[True, True, True, True])

    # Mismatched per-image charges and invalid charge values.
    with pytest.raises(ValueError, match="inconsistent charge"):
        replay_neb_path(images, energies, forces, cell=cell, charges=[0.0, 0.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="charges"):
        replay_neb_path(images, energies, forces, cell=cell, charges=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="charges"):
        replay_neb_path(images, energies, forces, cell=cell, charges=[0.0, np.nan, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="charges"):
        replay_neb_path(images, energies, forces, cell=cell, charges=True)

    # Mismatched per-image spins (numeric and string) and invalid spin values.
    with pytest.raises(ValueError, match="inconsistent spin"):
        replay_neb_path(images, energies, forces, cell=cell, spins=[8.0, 8.0, 6.0, 8.0, 8.0])
    with pytest.raises(ValueError, match="inconsistent spin"):
        replay_neb_path(
            images,
            energies,
            forces,
            cell=cell,
            spins=["collinear", "collinear", "non-spin-polarized", "collinear", "collinear"],
        )
    with pytest.raises(ValueError, match="inconsistent spin"):
        replay_neb_path(
            images,
            energies,
            forces,
            cell=cell,
            spins=np.array(["ferro", "ferro", "antiferro", "ferro", "ferro"]),
        )
    with pytest.raises(ValueError, match="spins"):
        replay_neb_path(
            images,
            energies,
            forces,
            cell=cell,
            spins=[0.0, "collinear", 0.0, 0.0, 0.0],
        )
    with pytest.raises(ValueError, match="spins"):
        replay_neb_path(images, energies, forces, cell=cell, spins=[0.0, 0.0])
    with pytest.raises(ValueError, match="spins"):
        replay_neb_path(images, energies, forces, cell=cell, spins=True)

    # Non-finite images, energies, and forces.
    bad_images = images.copy()
    bad_images[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        replay_neb_path(bad_images, energies, forces, cell=cell)

    bad_energies = energies.copy()
    bad_energies[2] = np.inf
    with pytest.raises(ValueError, match="finite"):
        replay_neb_path(images, bad_energies, forces, cell=cell)

    bad_forces = forces.copy()
    bad_forces[4, 0, 1] = -np.inf
    with pytest.raises(ValueError, match="finite"):
        replay_neb_path(images, energies, bad_forces, cell=cell)

    # Mismatched shapes, bad dtypes, and invalid controls.
    with pytest.raises(ValueError, match="at least 3 images"):
        replay_neb_path(images[:2], energies[:2], forces[:2], cell=cell)
    with pytest.raises(ValueError, match="at least one atom"):
        replay_neb_path(
            np.zeros((3, 0, 3)),
            np.zeros(3),
            np.zeros((3, 0, 3)),
            cell=cell,
        )
    with pytest.raises(ValueError, match="energies must have shape"):
        replay_neb_path(images, energies[:4], forces, cell=cell)
    with pytest.raises(ValueError, match="energies must have shape"):
        replay_neb_path(images, energies[:, None], forces, cell=cell)
    with pytest.raises(ValueError, match="forces must have shape"):
        replay_neb_path(images, energies, forces[:, :3, :], cell=cell)
    with pytest.raises(ValueError, match="real numeric dtype"):
        replay_neb_path(images.astype(np.complex128), energies, forces, cell=cell)
    with pytest.raises(TypeError, match="Cell"):
        replay_neb_path(images, energies, forces, cell=image_cells[0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cell_tolerance"):
        replay_neb_path(images, energies, forces, cell=cell, cell_tolerance=-1e-6)
    with pytest.raises(ValueError, match="cell_tolerance"):
        replay_neb_path(images, energies, forces, cell=cell, cell_tolerance=True)
    with pytest.raises(TypeError, match="climb"):
        replay_neb_path(images, energies, forces, cell=cell, climb=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="force_tolerance"):
        replay_neb_path(images, energies, forces, cell=cell, force_tolerance=0.0)
