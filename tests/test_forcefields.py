from dataclasses import replace
from math import pi
from unittest.mock import MagicMock

import mlx.core as mx
import numpy as np
import pytest
from scipy.integrate import quad

import mlx_atomistic.forcefields as forcefields_module
from mlx_atomistic import PMEConfig as ExportedPMEConfig
from mlx_atomistic import PMEExecutionPlan as ExportedPMEExecutionPlan
from mlx_atomistic import RBDihedralPotential as ExportedRBDihedralPotential
from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling._alchemical_kernels import (
    _openmm_dispersion_coefficient_from_arrays,
)
from mlx_atomistic.force_runtime import _PreparedForcePipeline
from mlx_atomistic.forcefields import (
    CoulombPotential,
    HarmonicAnglePotential,
    HarmonicBondPotential,
    ImproperDihedralPotential,
    NonbondedPotential,
    PairRestrictedNonbondedPotential,
    PeriodicDihedralPotential,
    PositionalRestraintPotential,
    RBDihedralPotential,
)
from mlx_atomistic.md import LennardJonesPotential, SimulationConfig, simulate_nve
from mlx_atomistic.neighbors import build_neighbor_list
from mlx_atomistic.nonbonded import EwaldReferenceConfig, ewald_reference_coulomb_energy_forces
from mlx_atomistic.pme import PMEConfig, PMEExecutionPlan, pme_coulomb_energy_forces
from mlx_atomistic.topology import Topology


def finite_difference_force(term, positions, *, epsilon=1e-3):
    positions = np.array(positions, dtype=np.float32)
    forces = np.zeros_like(positions)
    for atom in range(positions.shape[0]):
        for axis in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[atom, axis] += epsilon
            minus[atom, axis] -= epsilon
            e_plus = float(np.array(term.energy_forces(plus)[0]))
            e_minus = float(np.array(term.energy_forces(minus)[0]))
            forces[atom, axis] = -(e_plus - e_minus) / (2.0 * epsilon)
    return forces


def assert_force_matches_finite_difference(term, positions, *, atol=2e-3):
    _, forces = term.energy_forces(positions)
    np.testing.assert_allclose(
        np.array(forces),
        finite_difference_force(term, positions),
        atol=atol,
    )


def reference_periodic_dihedral_angle(points):
    delta_ab = points[1] - points[0]
    delta_bc = points[1] - points[2]
    delta_cd = points[3] - points[2]
    cross_ab_bc = np.cross(delta_ab, delta_bc)
    cross_bc_cd = np.cross(delta_bc, delta_cd)
    cosine = np.dot(cross_ab_bc, cross_bc_cd) / (
        np.linalg.norm(cross_ab_bc) * np.linalg.norm(cross_bc_cd)
    )
    angle = np.arccos(np.clip(cosine, -0.999999, 0.999999))
    sign = -1.0 if np.dot(delta_ab, cross_bc_cd) < 0.0 else 1.0
    return angle * sign


def test_left_pair_csr_groups_normalized_right_atoms_by_left_atom():
    pairs = np.array([(4, 1), (0, 3), (3, 2), (1, 2)], dtype=np.int32)

    offsets, right = forcefields_module._left_pair_csr(pairs, 5)

    np.testing.assert_array_equal(offsets, [0, 1, 3, 4, 4, 4])
    np.testing.assert_array_equal(right, [3, 2, 4, 3])


def test_forcefield_analytic_support_matches_closed_envelope():
    terms = (
        LennardJonesPotential(),
        HarmonicBondPotential([(0, 1)], k=1.0, length=1.0),
        HarmonicAnglePotential([(0, 1, 2)], k=1.0, angle=1.0),
        PeriodicDihedralPotential(
            [(0, 1, 2, 3)],
            k=1.0,
            periodicity=1.0,
        ),
        CoulombPotential(charges=[1.0, -1.0]),
        NonbondedPotential(
            sigma=[1.0, 1.0],
            epsilon=[0.1, 0.1],
            charges=[1.0, -1.0],
        ),
    )

    assert all(term.supports_virial for term in terms)
    assert [term.analytic_virial_supported for term in terms] == [
        False,
        True,
        True,
        True,
        False,
        True,
    ]


def test_harmonic_bond_force_matches_finite_difference():
    positions = np.array([[0.0, 0.0, 0.0], [1.2, 0.1, 0.0]], dtype=np.float32)
    term = HarmonicBondPotential([(0, 1)], k=5.0, length=1.0)

    assert_force_matches_finite_difference(term, positions)


def test_harmonic_angle_force_matches_finite_difference():
    positions = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [1.2, 0.9, 0.0]], dtype=np.float32)
    term = HarmonicAnglePotential([(0, 1, 2)], k=2.0, angle=pi / 2.0)

    assert_force_matches_finite_difference(term, positions, atol=3e-3)


def test_periodic_dihedral_force_matches_finite_difference():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.2, 1.0, 0.0], [1.4, 1.1, 0.8]],
        dtype=np.float32,
    )
    term = PeriodicDihedralPotential([(0, 1, 2, 3)], k=0.4, periodicity=3.0, phase=0.1)

    assert_force_matches_finite_difference(term, positions, atol=5e-3)


def test_rb_dihedral_is_package_export():
    assert ExportedRBDihedralPotential is RBDihedralPotential


def test_pme_config_is_package_export():
    assert ExportedPMEConfig is PMEConfig


def test_pme_execution_plan_is_package_export():
    assert ExportedPMEExecutionPlan is PMEExecutionPlan


def test_rb_dihedral_reference_expression_uses_periodic_angle_minus_pi():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [1.3, 1.1, 0.1], [1.6, 1.3, 0.9]],
        dtype=np.float32,
    )
    coefficients = np.array([0.17, -0.23, 0.11, 0.07, -0.03, 0.02], dtype=np.float32)
    term = RBDihedralPotential(
        [(0, 1, 2, 3)],
        c0=coefficients[0],
        c1=coefficients[1],
        c2=coefficients[2],
        c3=coefficients[3],
        c4=coefficients[4],
        c5=coefficients[5],
    )

    energy, forces = term.energy_forces(positions)
    periodic_phi = reference_periodic_dihedral_angle(positions)
    rb_phi = periodic_phi - pi
    rb_cosine = np.cos(rb_phi)
    expected = sum(coefficient * rb_cosine**power for power, coefficient in enumerate(coefficients))

    assert np.isfinite(np.asarray(energy))
    assert np.all(np.isfinite(np.asarray(forces)))
    np.testing.assert_allclose(np.asarray(energy), expected, atol=1e-6)


def test_rb_dihedral_force_matches_finite_difference():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [1.3, 1.1, 0.1], [1.6, 1.3, 0.9]],
        dtype=np.float32,
    )
    term = RBDihedralPotential(
        [(0, 1, 2, 3)],
        c0=0.17,
        c1=-0.23,
        c2=0.11,
        c3=0.07,
        c4=-0.03,
        c5=0.02,
    )

    assert_force_matches_finite_difference(term, positions, atol=5e-3)


def test_improper_dihedral_uses_periodic_form():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.2, 1.0, 0.0], [1.4, 1.1, 0.8]],
        dtype=np.float32,
    )
    term = ImproperDihedralPotential([(0, 1, 2, 3)], k=0.4, periodicity=2.0, phase=0.1)

    assert term.name == "improper"
    assert_force_matches_finite_difference(term, positions, atol=5e-3)


def test_improper_dihedral_zero_periodicity_uses_charmm_harmonic_form():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.2, 1.0, 0.0], [1.4, 1.1, 0.8]],
        dtype=np.float32,
    )
    phase = -0.25
    force_constant = 0.4
    term = ImproperDihedralPotential(
        [(0, 1, 2, 3)],
        k=force_constant,
        periodicity=0.0,
        phase=phase,
    )

    phi = reference_periodic_dihedral_angle(positions)
    delta = np.arctan2(np.sin(phi + phase), np.cos(phi + phase))
    energy, _ = term.energy_forces(positions)

    assert float(np.asarray(energy)) == pytest.approx(force_constant * delta**2, abs=1e-6)
    assert float(np.asarray(term.potential_energy(positions))) == pytest.approx(
        float(np.asarray(energy)),
        abs=1e-6,
    )
    assert_force_matches_finite_difference(term, positions, atol=5e-3)


def test_improper_dihedral_negative_periodicity_matches_periodic_energy_forces_and_virial():
    from mlx_atomistic.md import finite_difference_configurational_virial_oracle

    positions = np.array(
        [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [2.2, 2.0, 1.0], [2.4, 2.1, 1.8]],
        dtype=np.float32,
    )
    cell = Cell.cubic(10.0)
    force_constant = 0.4
    periodicity = -2.0
    phase = 0.15
    term = ImproperDihedralPotential(
        [(0, 1, 2, 3)],
        k=force_constant,
        periodicity=periodicity,
        phase=phase,
    )

    phi = reference_periodic_dihedral_angle(positions)
    expected_periodic = force_constant * (1.0 + np.cos(periodicity * phi + phase))
    harmonic_delta = np.arctan2(np.sin(phi + phase), np.cos(phi + phase))
    harmonic_value = force_constant * harmonic_delta**2
    assert abs(expected_periodic - harmonic_value) > 0.05

    pot_energy = float(np.asarray(term.potential_energy(positions, cell)))
    ef_energy, ef_forces = term.energy_forces(positions, cell)
    assert pot_energy == pytest.approx(expected_periodic, abs=1e-6)
    assert float(np.asarray(ef_energy)) == pytest.approx(expected_periodic, abs=1e-6)
    assert_force_matches_finite_difference(term, positions, atol=5e-3)

    analytic_virial = np.asarray(
        term.analytic_virial_tensor(
            positions,
            cell=cell,
            pairs=None,
            masses=None,
            molecule_ids=None,
        )
    )
    oracle_virial = np.asarray(
        finite_difference_configurational_virial_oracle(
            positions,
            ef_forces,
            (term,),
            cell=cell,
            pairs=None,
            strain_epsilon=2.0e-3,
        )
    )
    assert np.max(np.abs(np.diag(analytic_virial))) > 1e-2
    np.testing.assert_allclose(
        np.diag(analytic_virial),
        np.diag(oracle_virial),
        rtol=5e-3,
        atol=5e-4,
    )


def test_improper_dihedral_mixed_zero_negative_and_positive_periodicities():
    from mlx_atomistic.md import finite_difference_configurational_virial_oracle

    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.0, 1.1, 1.0],
            [2.3, 2.0, 1.1],
            [2.6, 2.2, 1.9],
            [3.4, 2.5, 1.7],
            [3.8, 3.2, 2.4],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(10.0)
    quads = [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)]
    ks = [0.35, 0.45, 0.3]
    periodicities = [0.0, -2.0, 2.0]
    phases = [-0.2, 0.25, 0.1]

    mixed = ImproperDihedralPotential(quads, k=ks, periodicity=periodicities, phase=phases)
    singles = [
        ImproperDihedralPotential([quad], k=k_val, periodicity=n_val, phase=p_val)
        for quad, k_val, n_val, p_val in zip(quads, ks, periodicities, phases, strict=True)
    ]

    expected_energy = sum(
        float(np.asarray(term.potential_energy(positions, cell))) for term in singles
    )
    mixed_pot = float(np.asarray(mixed.potential_energy(positions, cell)))
    mixed_energy, mixed_forces = mixed.energy_forces(positions, cell)
    assert mixed_pot == pytest.approx(expected_energy, abs=1e-6)
    assert float(np.asarray(mixed_energy)) == pytest.approx(expected_energy, abs=1e-6)
    assert_force_matches_finite_difference(mixed, positions, atol=6e-3)

    analytic_virial = np.asarray(
        mixed.analytic_virial_tensor(
            positions,
            cell=cell,
            pairs=None,
            masses=None,
            molecule_ids=None,
        )
    )
    oracle_virial = np.asarray(
        finite_difference_configurational_virial_oracle(
            positions,
            mixed_forces,
            (mixed,),
            cell=cell,
            pairs=None,
            strain_epsilon=2.0e-3,
        )
    )
    assert np.max(np.abs(np.diag(analytic_virial))) > 1e-2
    np.testing.assert_allclose(
        np.diag(analytic_virial),
        np.diag(oracle_virial),
        rtol=5e-3,
        atol=5e-4,
    )


def test_coulomb_force_matches_finite_difference():
    positions = np.array([[0.0, 0.0, 0.0], [1.3, 0.2, 0.0], [0.5, 1.2, 0.0]], dtype=np.float32)
    term = CoulombPotential(charges=[1.0, -0.5, 0.25], cutoff=None)

    assert_force_matches_finite_difference(term, positions, atol=3e-3)


def test_lj_pair_list_matches_all_pairs():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.0, 1.4, 0.0]],
        dtype=np.float32,
    )
    term = LennardJonesPotential(cutoff=None, shift=False)
    pairs = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)

    dense_energy, dense_forces = term.energy_forces(positions)
    pair_energy, pair_forces = term.energy_forces(positions, pairs=pairs)

    np.testing.assert_allclose(np.array(pair_energy), np.array(dense_energy), atol=1e-6)
    np.testing.assert_allclose(np.array(pair_forces), np.array(dense_forces), atol=1e-6)


def test_lj_force_matches_finite_difference():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.1, 0.0], [0.2, 1.5, 0.0]],
        dtype=np.float32,
    )
    term = LennardJonesPotential(cutoff=None, shift=False)

    assert_force_matches_finite_difference(term, positions, atol=4e-3)


def test_lj_topology_exclusions_and_one_four_scaling():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.8, 0.0, 0.0], [4.2, 0.0, 0.0]],
        dtype=np.float32,
    )
    topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1)],
        dihedrals=[(0, 1, 2, 3)],
        exclude_bonds=True,
    )
    scaled = LennardJonesPotential(
        cutoff=None,
        shift=False,
        topology=topology,
        one_four_scale=0.5,
    )
    reference = LennardJonesPotential(cutoff=None, shift=False)

    energy, _ = scaled.energy_forces(positions)
    expected = 0.0
    for pair, scale in [((0, 2), 1.0), ((0, 3), 0.5), ((1, 2), 1.0), ((1, 3), 1.0), ((2, 3), 1.0)]:
        pair_energy, _ = reference.energy_forces(positions[list(pair)])
        expected += scale * float(np.array(pair_energy))

    np.testing.assert_allclose(np.array(energy), expected, atol=1e-6)


def test_coulomb_topology_exclusions_and_one_four_scaling():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1)],
        dihedrals=[(0, 1, 2, 3)],
        partial_charges=[1.0, -1.0, 1.0, -1.0],
    )
    term = CoulombPotential(topology=topology, one_four_scale=0.5)
    energy, _ = term.energy_forces(positions)

    expected = (1.0 / 2.0) + (-0.5 / 3.0) + (-1.0 / 1.0) + (1.0 / 2.0) + (-1.0 / 1.0)
    np.testing.assert_allclose(np.array(energy), expected, atol=1e-6)


def test_nonbonded_explicit_exception_overrides_regular_pair():
    positions = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float32)
    excluded = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[1.0, 1.0],
        charges=[1.0, -1.0],
        cutoff=None,
        lj_shift=False,
        exception_pairs=[(0, 1)],
        exception_charge_products=[0.0],
        exception_sigma=[0.0],
        exception_epsilon=[0.0],
    )
    overridden = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[1.0, 1.0],
        charges=[1.0, -1.0],
        cutoff=None,
        lj_shift=False,
        exception_pairs=[(0, 1)],
        exception_charge_products=[-0.5],
        exception_sigma=[1.0],
        exception_epsilon=[0.25],
    )

    zero_energy, zero_forces = excluded.energy_forces(positions)
    override_energy, override_forces = overridden.energy_forces(positions)

    np.testing.assert_allclose(np.array(zero_energy), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.array(zero_forces), np.zeros_like(positions), atol=1e-7)
    assert float(np.array(override_energy)) != 0.0
    assert np.linalg.norm(np.array(override_forces)) > 0.0


def test_pair_restricted_nonbonded_matches_explicit_pair_argument():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.6, 0.0]],
        dtype=np.float32,
    )
    base = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.2, 0.1, 0.3],
        charges=[1.0, -0.5, 0.25],
        cutoff=None,
        lj_shift=False,
    )
    pairs = np.asarray([[0, 2]], dtype=np.int32)
    restricted = PairRestrictedNonbondedPotential(base, pairs)

    expected_energy, expected_forces = base.energy_forces(positions, pairs=pairs)
    actual_energy, actual_forces = restricted.energy_forces(positions)

    np.testing.assert_allclose(np.array(actual_energy), np.array(expected_energy), atol=1e-7)
    np.testing.assert_allclose(np.array(actual_forces), np.array(expected_forces), atol=1e-7)


def _bare_coulomb_energy(positions, charges_or_products, pairs):
    total = 0.0
    for index, (i, j) in enumerate(pairs):
        distance = np.linalg.norm(positions[i] - positions[j])
        if np.asarray(charges_or_products).ndim == 1 and len(charges_or_products) == len(pairs):
            charge_product = charges_or_products[index]
        else:
            charge_product = charges_or_products[i] * charges_or_products[j]
        total += charge_product / distance
    return total


def _bare_coulomb_energy_forces(positions, charges_or_products, pairs):
    total = 0.0
    forces = np.zeros_like(positions, dtype=np.float32)
    for index, (i, j) in enumerate(pairs):
        displacement = positions[i] - positions[j]
        r2 = float(np.sum(displacement * displacement))
        distance = float(np.sqrt(r2))
        if np.asarray(charges_or_products).ndim == 1 and len(charges_or_products) == len(pairs):
            charge_product = float(charges_or_products[index])
        else:
            charge_product = float(charges_or_products[i] * charges_or_products[j])
        total += charge_product / distance
        pair_force = charge_product / (r2 * distance) * displacement
        forces[i] += pair_force
        forces[j] -= pair_force
    return total, forces


def _bare_lj_energy(positions, sigma, epsilon, pairs):
    total = 0.0
    for index, (i, j) in enumerate(pairs):
        distance = np.linalg.norm(positions[i] - positions[j])
        inv_r = sigma[index] / distance
        inv_r6 = inv_r**6
        total += 4.0 * epsilon[index] * (inv_r6 * inv_r6 - inv_r6)
    return total


def test_nonbonded_nbfix_type_pairs_substitute_lj_parameters():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.5, 0.0]],
        dtype=np.float32,
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.2, 1.0],
        epsilon=[0.2, 0.3, 0.2],
        charges=[0.0, 0.0, 0.0],
        atom_types=["H", "O", "H"],
        nbfix_type_pairs=[("H", "O")],
        nbfix_type_sigma=[1.1],
        nbfix_type_epsilon=[0.5],
        cutoff=None,
        lj_shift=False,
    )

    energy, forces = term.energy_forces(positions)
    expected = _bare_lj_energy(
        positions,
        sigma=[1.1, 1.0, 1.1],
        epsilon=[0.5, 0.2, 0.5],
        pairs=[(0, 1), (0, 2), (1, 2)],
    )

    np.testing.assert_allclose(np.array(energy), expected, atol=1e-6)
    assert np.all(np.isfinite(np.array(forces)))
    assert_force_matches_finite_difference(term, positions, atol=5e-3)
    assert term._nbfix_type_count == 2
    sigma_table = np.asarray(term._nbfix_type_sigma_table).reshape((2, 2))
    epsilon_table = np.asarray(term._nbfix_type_epsilon_table).reshape((2, 2))
    np.testing.assert_allclose(sigma_table, [[0.0, 1.1], [1.1, 0.0]])
    np.testing.assert_allclose(epsilon_table, [[0.0, 0.5], [0.5, 0.0]])


def _tail_term(sigma, epsilon, **kwargs):
    return NonbondedPotential(
        sigma,
        epsilon,
        np.zeros(len(sigma)),
        cutoff=6.0,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(16, 16, 16), alpha=0.4, real_cutoff=6.0),
        use_dispersion_correction=True,
        **kwargs,
    )


def _class_weighted_tail(counts, table, overrides, cutoff=6.0):
    """Average numerical tail integrals over type classes.

    Classes are counted as in OpenMM. A type meets itself n(n+1)/2 times and
    another type n*m times.
    """

    weighted, interactions = 0.0, 0
    names = sorted(counts)
    for index, left in enumerate(names):
        for right in names[index:]:
            sigma, epsilon = overrides.get(
                (left, right),
                (
                    0.5 * (table[left][0] + table[right][0]),
                    np.sqrt(table[left][1] * table[right][1]),
                ),
            )
            count = counts[left] * (counts[left] + 1) // 2
            if left != right:
                count = counts[left] * counts[right]
            integral, _ = quad(
                lambda r, s=sigma, e=epsilon: 4 * e * ((s / r) ** 12 - (s / r) ** 6) * r * r,
                cutoff,
                np.inf,
                epsabs=1e-14,
                epsrel=1e-11,
            )
            weighted += count * integral
            interactions += count
    atoms = sum(counts.values())
    assert interactions == atoms * (atoms + 1) // 2
    return 2 * pi * atoms**2 * weighted / interactions


def test_dispersion_tail_averages_type_nbfix_overrides():
    # Type C has the parameters of type A but no override.
    counts = {"A": 3, "B": 2, "C": 2}
    table = {"A": (3.0, 0.2), "B": (3.4, 0.5), "C": (3.0, 0.2)}
    overrides = {("A", "A"): (3.1, 0.8), ("A", "B"): (2.9, 0.0)}
    types = [name for name, count in counts.items() for _ in range(count)]
    sigma, epsilon = ([table[name][k] for name in types] for k in (0, 1))
    nbfix = {
        "atom_types": types,
        "nbfix_type_pairs": list(overrides),
        "nbfix_type_sigma": [value[0] for value in overrides.values()],
        "nbfix_type_epsilon": [value[1] for value in overrides.values()],
    }
    mixed, plain = _tail_term(sigma, epsilon, **nbfix), _tail_term(sigma, epsilon)
    references = [_class_weighted_tail(counts, table, values) for values in (overrides, {})]
    assert mixed._dispersion_coefficient == pytest.approx(references[0], rel=1e-6)
    assert plain._dispersion_coefficient == pytest.approx(references[1], rel=1e-6)
    # Declaring atom types without an override cannot change the existing sum.
    typed = _tail_term(sigma, epsilon, atom_types=types)
    assert typed._dispersion_coefficient == plain._dispersion_coefficient

    # The tail energy carries the full difference between the two mixtures.
    cell = Cell.cubic(20.0)
    tails = [float(value._dispersion_correction_energy(cell)) for value in (mixed, plain)]
    difference = (references[0] - references[1]) / 20.0**3
    assert tails[0] - tails[1] == pytest.approx(difference, rel=1e-4)


def test_dispersion_tail_without_overrides_is_unchanged():
    # The alchemical tables keep their own copy of the sum without overrides.
    rng = np.random.default_rng(4)
    sigma = rng.choice([2.5, 3.0, 3.4], size=40)
    epsilon = rng.choice([0.0, 0.2, 0.5], size=40)
    term = _tail_term(sigma, epsilon)
    expected = _openmm_dispersion_coefficient_from_arrays(term.sigma, term.epsilon, 6.0)
    assert term._dispersion_coefficient == expected != 0.0


def test_dispersion_tail_accepts_exclusions_and_one_four_exceptions():
    # A chain of five atoms has excluded pairs, a scaled 1-4 pair and an exception.
    topology = Topology.from_sequences(
        n_atoms=5, bonds=[(0, 1), (1, 2), (2, 3), (3, 4)], one_four_pairs=[(0, 3)]
    )
    standard = {
        "topology": topology,
        "lj_one_four_scale": 0.5,
        "coulomb_one_four_scale": 0.8333,
        "exception_pairs": [(1, 4)],
        "exception_charge_products": [0.0],
        "exception_sigma": [2.0],
        "exception_epsilon": [0.9],
    }
    base = ([3.0] * 5, [0.2] * 5)
    nbfix = {
        "atom_types": ["A"] * 5,
        "nbfix_type_pairs": [("A", "A")],
        "nbfix_type_sigma": [3.0],
        "nbfix_type_epsilon": [0.8],
    }
    # The average covers the medium beyond the cutoff, so bonded pairs do not enter.
    for extra in ({}, nbfix):
        with_exceptions = _tail_term(*base, **standard, **extra)
        assert with_exceptions._dispersion_coefficient == (
            _tail_term(*base, **extra)._dispersion_coefficient
        )


def test_dispersion_tail_of_one_overridden_type_matches_uniform_parameters():
    overridden = _tail_term(
        [3.0] * 4,
        [0.2] * 4,
        atom_types=["A"] * 4,
        nbfix_type_pairs=[("A", "A")],
        nbfix_type_sigma=[3.0],
        nbfix_type_epsilon=[0.8],
    )
    uniform = _tail_term([3.0] * 4, [0.8] * 4)
    assert overridden._dispersion_coefficient == pytest.approx(
        uniform._dispersion_coefficient, rel=1e-6
    )


def test_dispersion_tail_refuses_atom_pair_nbfix():
    pair = {"nbfix_pairs": [(0, 1)], "nbfix_sigma": [3.0], "nbfix_epsilon": [0.8]}
    with pytest.raises(ValueError, match="does not support atom-pair NBFIX"):
        _tail_term([3.0] * 3, [0.2] * 3, **pair)
    # Atom-pair overrides remain available without the tail correction.
    assert NonbondedPotential([3.0] * 3, [0.2] * 3, [0.0] * 3, **pair).has_nbfix


def test_nonbonded_nbfix_explicit_pairs_substitute_lj_parameters():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.5, 0.0]],
        dtype=np.float32,
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.2, 1.0],
        epsilon=[0.2, 0.3, 0.2],
        charges=[0.0, 0.0, 0.0],
        nbfix_pairs=[(0, 1)],
        nbfix_sigma=[1.1],
        nbfix_epsilon=[0.5],
        cutoff=None,
        lj_shift=False,
    )

    energy, forces = term.energy_forces(positions)
    expected = _bare_lj_energy(
        positions,
        sigma=[1.1, 1.0, 1.1],
        epsilon=[0.5, 0.2, np.sqrt(0.3 * 0.2)],
        pairs=[(0, 1), (0, 2), (1, 2)],
    )

    np.testing.assert_allclose(np.array(energy), expected, atol=1e-6)
    assert np.all(np.isfinite(np.array(forces)))
    assert_force_matches_finite_difference(term, positions, atol=5e-3)


def test_nonbonded_nbfix_type_pairs_reject_unknown_atom_types():
    try:
        NonbondedPotential(
            sigma=[1.0, 1.2],
            epsilon=[0.2, 0.3],
            charges=[0.0, 0.0],
            atom_types=["H", "O"],
            nbfix_type_pairs=[("H", "CLGR1")],
            nbfix_type_sigma=[1.1],
            nbfix_type_epsilon=[0.5],
            cutoff=None,
            lj_shift=False,
        )
    except ValueError as err:
        assert "absent from atom_types" in str(err)
        assert "CLGR1" in str(err)
    else:
        raise AssertionError("NBFIX accepted an unknown atom type")


def test_nonbonded_nbfix_respects_topology_exclusions():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.0, 1.6, 0.0]],
        dtype=np.float32,
    )
    topology = Topology.from_sequences(n_atoms=3, bonds=[(0, 1)], exclude_bonds=True)
    term = NonbondedPotential(
        sigma=[1.0, 1.2, 1.0],
        epsilon=[0.2, 0.3, 0.2],
        charges=[0.0, 0.0, 0.0],
        topology=topology,
        atom_types=["H", "O", "H"],
        nbfix_type_pairs=[("H", "O")],
        nbfix_type_sigma=[1.1],
        nbfix_type_epsilon=[0.5],
        cutoff=None,
        lj_shift=False,
    )

    energy, _ = term.energy_forces(positions)
    expected = _bare_lj_energy(
        positions,
        sigma=[1.0, 1.1],
        epsilon=[0.2, 0.5],
        pairs=[(0, 2), (1, 2)],
    )

    np.testing.assert_allclose(np.array(energy), expected, atol=1e-6)


def test_nonbonded_nbfix_does_not_override_explicit_exceptions():
    positions = np.array([[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]], dtype=np.float32)
    term = NonbondedPotential(
        sigma=[1.0, 1.2],
        epsilon=[0.2, 0.3],
        charges=[0.0, 0.0],
        atom_types=["H", "O"],
        nbfix_type_pairs=[("H", "O")],
        nbfix_type_sigma=[1.1],
        nbfix_type_epsilon=[0.5],
        exception_pairs=[(0, 1)],
        exception_charge_products=[0.0],
        exception_sigma=[0.0],
        exception_epsilon=[0.0],
        cutoff=None,
        lj_shift=False,
    )

    energy, forces = term.energy_forces(positions)

    np.testing.assert_allclose(np.array(energy), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.array(forces), np.zeros_like(positions), atol=1e-7)


def test_nonbonded_ewald_matches_reference_without_lj():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0]],
        dtype=np.float32,
    )
    charges = np.array([1.0, -0.5, -0.5], dtype=np.float32)
    cell = Cell.cubic(12.0)
    config = EwaldReferenceConfig(alpha=0.25, real_cutoff=5.0, reciprocal_cutoff=4)
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="ewald_reference",
        ewald_config=config,
    )

    energy, forces, components = term.energy_forces_with_components(positions, cell)
    (
        reference_energy,
        reference_forces,
        reference_components,
    ) = ewald_reference_coulomb_energy_forces(positions, charges, cell, config=config)

    np.testing.assert_allclose(np.array(energy), np.array(reference_energy), atol=1e-6)
    np.testing.assert_allclose(np.array(forces), np.array(reference_forces), atol=1e-6)
    for name in ["coulomb_real", "coulomb_reciprocal", "coulomb_self"]:
        np.testing.assert_allclose(
            np.array(components[name]),
            np.array(reference_components[name]),
            atol=1e-6,
        )


def test_nonbonded_ewald_topology_exclusions_and_exceptions_are_corrections():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.0, 1.0], [2.0, 3.0, 5.0], [7.0, 2.0, 3.0]],
        dtype=np.float32,
    )
    charges = np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32)
    cell = Cell.cubic(12.0)
    topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1)],
        nonbonded_exception_pairs=[(0, 2)],
    )
    config = EwaldReferenceConfig(alpha=0.25, real_cutoff=5.0, reciprocal_cutoff=4)
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="ewald_reference",
        ewald_config=config,
        topology=topology,
        exception_pairs=[(0, 2)],
        exception_charge_products=[0.0],
        exception_sigma=[0.0],
        exception_epsilon=[0.0],
    )
    energy, _, components = term.energy_forces_with_components(positions, cell)
    full_ewald, _, _ = ewald_reference_coulomb_energy_forces(
        positions,
        charges,
        cell,
        config=config,
    )
    expected_correction = -_bare_coulomb_energy(positions, charges, [(0, 1), (0, 2)])

    np.testing.assert_allclose(
        np.array(components["coulomb_exclusion_correction"]),
        expected_correction,
        atol=1e-6,
    )
    np.testing.assert_allclose(np.array(components["coulomb_exception"]), 0.0, atol=1e-7)
    np.testing.assert_allclose(
        np.array(energy),
        np.array(full_ewald) + expected_correction,
        atol=1e-6,
    )


def test_nonbonded_ewald_one_four_scaling_is_correction_not_double_count():
    positions = np.array(
        [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [3.0, 1.0, 1.0], [4.0, 1.0, 1.0]],
        dtype=np.float32,
    )
    charges = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
    cell = Cell.cubic(12.0)
    topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[],
        dihedrals=[(0, 1, 2, 3)],
        exclude_bonds=False,
    )
    config = EwaldReferenceConfig(alpha=0.25, real_cutoff=5.0, reciprocal_cutoff=4)
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="ewald_reference",
        ewald_config=config,
        topology=topology,
        coulomb_one_four_scale=0.5,
    )

    energy, _, components = term.energy_forces_with_components(positions, cell)
    full_ewald, _, _ = ewald_reference_coulomb_energy_forces(
        positions,
        charges,
        cell,
        config=config,
    )
    expected_correction = -0.5 * _bare_coulomb_energy(positions, charges, [(0, 3)])

    np.testing.assert_allclose(
        np.array(components["coulomb_one_four_correction"]),
        expected_correction,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(energy),
        np.array(full_ewald) + expected_correction,
        atol=1e-6,
    )


def test_nonbonded_pme_requires_mesh_config_cell_and_full_system():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0]],
        dtype=np.float32,
    )
    charges = np.array([1.0, -0.5, -0.5], dtype=np.float32)

    try:
        NonbondedPotential(
            sigma=[1.0, 1.0, 1.0],
            epsilon=[0.0, 0.0, 0.0],
            charges=charges,
            cutoff=5.0,
            electrostatics="pme",
        )
    except ValueError as err:
        assert "pme_config" in str(err)
    else:
        raise AssertionError("PME nonbonded accepted missing pme_config")

    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35, real_cutoff=5.0),
    )
    for kwargs, expected in [
        ({}, "periodic cell"),
    ]:
        try:
            term.energy_forces(positions, **kwargs)
        except ValueError as err:
            assert expected in str(err)
        else:
            raise AssertionError(f"PME nonbonded accepted invalid input: {kwargs}")

    with pytest.raises(ValueError, match="positive orthorhombic"):
        Cell.orthorhombic([12.0, 0.0, 12.0])


def test_nonbonded_pme_refuses_non_neutral_background_policy():
    try:
        NonbondedPotential(
            sigma=[1.0, 1.0, 1.0],
            epsilon=[0.0, 0.0, 0.0],
            charges=[1.0, -0.5, -0.4],
            cutoff=5.0,
            electrostatics="pme",
            pme_config=PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35, real_cutoff=5.0),
        )
    except ValueError as err:
        assert "uniform_neutralizing_plasma" in str(err)
    else:
        raise AssertionError("PME nonbonded accepted a non-neutral system")


def test_nonbonded_pme_accepts_explicit_uniform_background_policy():
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0],
        charges=[1.0, -0.5, -0.4],
        cutoff=5.0,
        electrostatics="pme",
        pme_config=PMEConfig(
            mesh_shape=(16, 16, 16),
            alpha=0.35,
            real_cutoff=5.0,
            background_policy="uniform_neutralizing_plasma",
        ),
    )

    energy, forces, components = term.energy_forces_with_components(
        np.asarray([[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0]], dtype=np.float32),
        Cell.cubic(12.0),
    )

    assert np.isfinite(np.asarray(energy))
    assert np.all(np.isfinite(np.asarray(forces)))
    assert float(np.asarray(components["coulomb_background"])) < 0.0


@pytest.mark.parametrize("route", ["checked", "pairs", "tiles", "interaction32", "virial"])
def test_every_pme_route_adds_the_neutralizing_background_energy(monkeypatch, route):
    """Check the background term of each PME route without a GPU.

    Only the checked route runs on CPU. The other four get their direct sum from a Metal
    kernel, so a stand-in returns zero for that sum and all other terms are real.
    """

    charges, coulomb_constant, alpha, length = [1.0, -0.5, 0.2], 2.5, 0.35, 12.0
    cell = Cell.cubic(length)
    positions = mx.array([[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0]])
    term = NonbondedPotential(
        sigma=[1.0] * 3,
        epsilon=[0.0] * 3,
        charges=charges,
        cutoff=5.0,
        coulomb_constant=coulomb_constant,
        electrostatics="pme",
        pme_config=PMEConfig(
            mesh_shape=(16, 16, 16),
            alpha=alpha,
            real_cutoff=5.0,
            background_policy="uniform_neutralizing_plasma",
        ),
    ).bind_pme_plan(cell)
    energy, _, components = term.energy_forces_with_components(positions, cell)
    if route != "checked":
        expected_energy = float(energy - components["coulomb_real"])
        zero, no_forces, no_virial = mx.array(0.0), mx.zeros((3, 3)), mx.zeros((3,))
        pairs = mx.array([[0, 1], [0, 2], [1, 2]], dtype=mx.int32)

        def direct(result):
            return lambda *_args, **_kwargs: result

        def patch(name, result):
            monkeypatch.setattr(forcefields_module, name, direct(result))

        def patch_term(name, result):
            monkeypatch.setattr(NonbondedPotential, name, direct(result))

        if route in {"pairs", "virial"}:
            patch_term("_supports_fused_pme_direct", True)
            kernel = "fused_parameterized_pme_direct_components"
            patch(kernel, (zero, no_forces, zero, zero))
            patch(f"{kernel}_virial", (zero, no_forces, zero, zero, no_virial))
            patch("fused_pme_cutoff_correction_virial", mx.zeros((3, 3)))
        binding = MagicMock(tile_decline_reason=None)
        if route == "pairs":
            result = term._runtime_energy_forces_with_components(positions, cell, pairs)
        elif route == "virial":
            result = term._runtime_energy_forces_with_components_virial(
                positions, cell, pairs, masses=None, molecule_ids=None
            )
        elif route == "tiles":
            patch_term("_prepare_tile_force_binding", binding)
            patch("_tile_parameterized_pme_direct_force_only", (zero, zero, no_forces))
            result = term._runtime_tile_energy_forces_with_components(
                positions, cell, MagicMock()
            )
        else:
            patch_term("_prepare_interaction32_force_binding", binding)
            patch_term("_direct_energy_forces_from_binding", (zero, zero, no_forces))
            result = term._runtime_interaction32_energy_forces_with_components(
                positions, cell, MagicMock()
            )
        energy, components = result[0], result[2]
        assert float(energy) == pytest.approx(expected_energy, abs=2.0e-6)
    # -k pi Q^2 / (2 V alpha^2)
    expected = -coulomb_constant * pi * sum(charges) ** 2 / (2.0 * length**3 * alpha**2)
    assert float(components["coulomb_background"]) == pytest.approx(expected, rel=1.0e-5)


def test_nonbonded_pme_refuses_non_finite_coulomb_constant_and_config_fields():
    valid_kwargs = {
        "sigma": [1.0, 1.0],
        "epsilon": [0.0, 0.0],
        "charges": [1.0, -1.0],
        "cutoff": 5.0,
        "electrostatics": "pme",
    }

    for value in [np.nan, np.inf, -np.inf]:
        try:
            NonbondedPotential(
                **valid_kwargs,
                coulomb_constant=value,
                pme_config=PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35, real_cutoff=5.0),
            )
        except ValueError as err:
            assert "coulomb_constant must be finite" in str(err)
        else:
            raise AssertionError(f"PME nonbonded accepted coulomb_constant={value}")

    negative_tolerance = PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35)
    object.__setattr__(negative_tolerance, "charge_tolerance", -1.0)

    try:
        NonbondedPotential(**valid_kwargs, pme_config=negative_tolerance)
    except ValueError as err:
        assert "pme_config.charge_tolerance" in str(err)
    else:
        raise AssertionError("PME nonbonded accepted invalid pme_config.charge_tolerance")

    with pytest.raises(ValueError, match="charges must be finite"):
        NonbondedPotential(
            **{**valid_kwargs, "charges": [1.0, np.nan]},
            pme_config=PMEConfig(
                mesh_shape=(16, 16, 16),
                alpha=0.35,
                real_cutoff=5.0,
            ),
        )


def test_nonbonded_pme_matches_standalone_pme_without_lj():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0]],
        dtype=np.float32,
    )
    charges = np.array([1.0, -0.5, -0.5], dtype=np.float32)
    cell = Cell.cubic(12.0)
    config = PMEConfig(mesh_shape=(24, 24, 24), alpha=0.35, real_cutoff=5.0)
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="pme",
        pme_config=config,
    )

    energy, forces, components = term.energy_forces_with_components(positions, cell)
    reference_energy, reference_forces, reference_components = pme_coulomb_energy_forces(
        positions,
        charges,
        cell,
        config=config,
    )

    np.testing.assert_allclose(np.array(energy), np.array(reference_energy), atol=1e-6)
    np.testing.assert_allclose(np.array(forces), np.array(reference_forces), atol=1e-6)
    for name in [
        "coulomb_real",
        "coulomb_reciprocal",
        "coulomb_self",
        "coulomb_background",
    ]:
        np.testing.assert_allclose(
            np.array(components[name]),
            np.array(reference_components[name]),
            atol=1e-6,
        )
    assert components["pme_diagnostics"].mesh_shape == (24, 24, 24)
    assert components["pme_diagnostics"].assignment_order == 2


def test_nonbonded_pme_binds_and_reuses_one_execution_plan():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0]],
        dtype=np.float32,
    )
    charges = np.array([1.0, -0.5, -0.5], dtype=np.float32)
    cell = Cell.cubic(12.0)
    config = PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35, real_cutoff=5.0)
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="pme",
        pme_config=config,
    )

    bound = term.bind_pme_plan(cell)
    assert bound is not term
    assert term.pme_plan is None
    assert isinstance(bound.pme_plan, PMEExecutionPlan)
    assert bound.pme_plan_diagnostics["reuse_count"] == 0

    first_energy, first_forces = bound.energy_forces(positions, cell)
    second_energy, second_forces = bound.energy_forces_for_scope(
        positions,
        cell,
        scope="total",
    )
    third_energy, third_forces, components = bound.energy_forces_with_components(
        positions,
        cell,
    )

    assert bound.pme_plan.build_count == 1
    assert bound.pme_plan.reuse_count == 3
    assert bound.pme_plan_diagnostics["fingerprint"] == bound.pme_plan.fingerprint
    assert components["pme_diagnostics"].plan_fingerprint == bound.pme_plan.fingerprint
    assert components["pme_diagnostics"].plan_reuse_count == 3
    np.testing.assert_allclose(np.asarray(second_energy), np.asarray(first_energy), atol=1e-6)
    np.testing.assert_allclose(np.asarray(third_energy), np.asarray(first_energy), atol=1e-6)
    np.testing.assert_allclose(np.asarray(second_forces), np.asarray(first_forces), atol=1e-6)
    np.testing.assert_allclose(np.asarray(third_forces), np.asarray(first_forces), atol=1e-6)


def test_nonbonded_runtime_force_only_declines_without_supported_metal_path():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0]],
        dtype=np.float32,
    )
    cell = Cell.cubic(12.0)
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.1, 0.2, 0.3],
        charges=[1.0, -0.5, -0.5],
        cutoff=5.0,
        electrostatics="pme",
        pme_config=PMEConfig(
            mesh_shape=(16, 16, 16),
            alpha=0.35,
            real_cutoff=5.0,
        ),
    )
    pairs = build_neighbor_list(
        positions,
        cell,
        cutoff=5.0,
        skin=0.2,
        backend="mlx_cell_pairs",
    ).interactions

    assert term._runtime_forces(positions, cell=cell, pairs=pairs) is NotImplemented


def test_nonbonded_pme_rejects_incompatible_bound_plan():
    cell = Cell.cubic(12.0)
    config = PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35, real_cutoff=5.0)
    incompatible = PMEExecutionPlan(
        cell,
        config=PMEConfig(mesh_shape=(20, 16, 16), alpha=0.35, real_cutoff=5.0),
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[0.0, 0.0],
        charges=[1.0, -1.0],
        cutoff=5.0,
        electrostatics="pme",
        pme_config=config,
    )

    with pytest.raises(ValueError, match="pme_execution_plan_mismatch"):
        term.bind_pme_plan(incompatible)


@pytest.mark.parametrize("assignment_order", [4, 5])
def test_nonbonded_pme_diagnostics_report_assignment_order(assignment_order):
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0], [6.0, 7.0, 8.0]],
        dtype=np.float32,
    )
    charges = np.array([0.7, -0.2, -0.3, -0.2], dtype=np.float32)
    cell = Cell.cubic(12.0)
    config = PMEConfig(
        mesh_shape=(24, 24, 24),
        alpha=0.35,
        real_cutoff=5.0,
        assignment_order=assignment_order,
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="pme",
        pme_config=config,
    )

    energy, forces, components = term.energy_forces_with_components(positions, cell)

    assert components["pme_diagnostics"].assignment_order == assignment_order
    assert np.isfinite(np.asarray(energy))
    assert np.all(np.isfinite(np.asarray(forces)))


def test_nonbonded_pme_uses_shared_direct_space_blocks_for_production_total():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0], [6.0, 7.0, 8.0]],
        dtype=np.float32,
    )
    charges = np.array([0.7, -0.2, -0.3, -0.2], dtype=np.float32)
    cell = Cell.cubic(12.0)
    config = PMEConfig(mesh_shape=(24, 24, 24), alpha=0.35, real_cutoff=5.0)
    neighbors = build_neighbor_list(
        positions,
        cell,
        cutoff=5.0,
        skin=0.0,
        backend="mlx_cell_blocks",
        block_size=2,
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="pme",
        pme_config=config,
    )

    dense_energy, dense_forces, _ = term.energy_forces_with_components(positions, cell)
    block_energy, block_forces, components = term.energy_forces_with_components(
        positions,
        cell,
        pairs=neighbors.interactions,
    )

    diagnostics = components["pme_diagnostics"]
    assert diagnostics.direct_space_policy == "block_candidate"
    assert diagnostics.direct_space_representation == "blocks"
    assert diagnostics.direct_space_candidate_count == neighbors.candidate_count
    np.testing.assert_allclose(np.asarray(block_energy), np.asarray(dense_energy), atol=1e-6)
    np.testing.assert_allclose(np.asarray(block_forces), np.asarray(dense_forces), atol=1e-6)


def test_nonbonded_pme_uses_shared_compact_pairs_for_production_total():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0], [6.0, 7.0, 8.0]],
        dtype=np.float32,
    )
    charges = np.array([0.7, -0.2, -0.3, -0.2], dtype=np.float32)
    cell = Cell.cubic(12.0)
    config = PMEConfig(mesh_shape=(24, 24, 24), alpha=0.35, real_cutoff=5.0)
    neighbors = build_neighbor_list(
        positions,
        cell,
        cutoff=5.0,
        skin=0.0,
        backend="mlx_cell_pairs",
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="pme",
        pme_config=config,
    )

    dense_energy, dense_forces, _ = term.energy_forces_with_components(
        positions,
        cell,
    )
    pair_energy, pair_forces, components = term.energy_forces_with_components(
        positions,
        cell,
        pairs=neighbors.interactions,
    )

    diagnostics = components["pme_diagnostics"]
    assert diagnostics.direct_space_policy == "compact_pair"
    assert diagnostics.direct_space_representation == "pairs"
    assert diagnostics.direct_space_candidate_count == neighbors.pair_count
    np.testing.assert_allclose(np.asarray(pair_energy), np.asarray(dense_energy), atol=1e-6)
    np.testing.assert_allclose(np.asarray(pair_forces), np.asarray(dense_forces), atol=1e-6)


@pytest.mark.parametrize("backend", ["mlx_cell_pairs", "mlx_cell_blocks"])
def test_nonbonded_pair_scale_cache_keeps_provider_identity(
    monkeypatch,
    backend,
):
    positions = np.array(
        [[0.1, 0.1, 0.1], [1.1, 0.1, 0.1], [0.1, 1.1, 0.1], [2.2, 2.2, 2.2]],
        dtype=np.float32,
    )
    cell = Cell.cubic(4.0)
    topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1)],
        eager_nonbonded_pair_limit=0,
    )

    def make_term():
        return NonbondedPotential(
            sigma=[1.0, 1.1, 1.2, 1.0],
            epsilon=[0.2, 0.25, 0.3, 0.2],
            charges=[0.25, -0.25, 0.1, -0.1],
            topology=topology,
            cutoff=2.0,
        )

    first = build_neighbor_list(
        positions,
        cell,
        cutoff=1.2,
        skin=0.0,
        backend=backend,
        block_size=2,
    ).interactions
    second = build_neighbor_list(
        positions,
        cell,
        cutoff=2.0,
        skin=0.0,
        backend=backend,
        block_size=3,
    ).interactions
    monkeypatch.setattr(forcefields_module, "id", lambda _value: 1, raising=False)
    cached = make_term()
    cached.energy_forces(positions, cell, first)
    cached_energy, cached_forces = cached.energy_forces(
        positions,
        cell,
        second,
    )
    expected_energy, expected_forces = make_term().energy_forces(
        positions,
        cell,
        second,
    )

    np.testing.assert_allclose(
        np.asarray(cached_energy),
        np.asarray(expected_energy),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(cached_forces),
        np.asarray(expected_forces),
        atol=1e-6,
    )


def test_nonbonded_tile_binding_owns_topology_masks_and_compact_fallback(
    monkeypatch,
):
    positions = np.asarray(
        [
            [0.2, 0.2, 0.2],
            [1.0, 0.2, 0.2],
            [1.8, 0.2, 0.2],
            [2.6, 0.2, 0.2],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(12.0)
    topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1)],
        dihedrals=[(0, 1, 2, 3)],
        exclude_bonds=True,
        eager_nonbonded_pair_limit=0,
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.1, 1.2, 1.3],
        epsilon=[0.2, 0.2, 0.2, 0.2],
        charges=[0.2, -0.2, 0.1, -0.1],
        topology=topology,
        lj_one_four_scale=0.5,
        exception_pairs=[(1, 2)],
        exception_charge_products=[0.0],
        exception_sigma=[0.0],
        exception_epsilon=[0.0],
        cutoff=4.0,
        electrostatics="pme",
        pme_config=PMEConfig(
            mesh_shape=(16, 16, 16),
            alpha=0.35,
            real_cutoff=4.0,
        ),
    ).bind_pme_plan(cell)
    neighbors = build_neighbor_list(
        positions,
        cell,
        cutoff=4.0,
        skin=0.2,
        backend="mlx_cell_tiles",
    )
    tiles = neighbors.tiles
    assert tiles is not None
    assert not neighbors.diagnostic_pairs_materialized

    binding = term._prepare_tile_force_binding(
        cell,
        neighbors.diagnostic_pairs,
        tiles,
    )

    assert binding is not NotImplemented
    assert binding.pairs is neighbors.diagnostic_pairs
    assert binding.tile_geometry is tiles
    assert binding.tile_decline_reason is not None
    enabled_words = np.asarray(binding.tile_lj_enabled_mask, dtype=np.uint32)
    one_four_words = np.asarray(binding.tile_lj_one_four_mask, dtype=np.uint32)
    enabled = []
    one_four = []
    for tile_index, words in enumerate(np.asarray(tiles.member_mask, dtype=np.uint32)):
        for lane in tiles._active_lanes(words):
            word, bit = divmod(lane, 32)
            enabled.append(bool((enabled_words[tile_index, word] >> bit) & 1))
            one_four.append(bool((one_four_words[tile_index, word] >> bit) & 1))
    lane_pairs = np.asarray(tiles.materialize_pairs(sort=False))
    lane_scales = np.where(
        enabled,
        np.where(one_four, term.lj_one_four_scale, 1.0),
        0.0,
    )
    expected_pairs = np.asarray(neighbors.diagnostic_pairs)
    expected_scales = np.asarray(
        term._compact_aligned_lj_scales(neighbors.diagnostic_pairs),
    )
    lane_by_pair = {tuple(pair): scale for pair, scale in zip(lane_pairs, lane_scales, strict=True)}
    np.testing.assert_allclose(
        np.asarray([lane_by_pair[tuple(pair)] for pair in expected_pairs]),
        expected_scales,
    )

    pipeline = _PreparedForcePipeline.prepare((term,), cell=cell)
    prepared = pipeline.bind(neighbors)
    assert prepared.term_bindings[0] is binding
    fallback_forces = prepared.forces(mx.array(positions, dtype=mx.float32))
    expected_forces = term.energy_forces(
        positions,
        cell,
        pairs=neighbors.diagnostic_pairs,
    )[1]
    np.testing.assert_allclose(
        np.asarray(fallback_forces),
        np.asarray(expected_forces),
        atol=1.0e-6,
    )
    assert pipeline.bind(neighbors) is prepared

    assert (
        term._prepare_tile_force_binding(
            cell,
            neighbors.diagnostic_pairs,
            tiles,
        )
        is binding
    )
    replacement = build_neighbor_list(
        positions,
        cell,
        cutoff=4.0,
        skin=0.2,
        backend="mlx_cell_tiles",
    )
    replacement_binding = term._prepare_tile_force_binding(
        cell,
        replacement.diagnostic_pairs,
        replacement.tiles,
    )
    assert replacement_binding is not binding
    assert term._force_binding_cache is replacement_binding

    monkeypatch.setattr(
        forcefields_module.mx,
        "default_device",
        lambda: "test-alternate-device",
    )
    object.__setattr__(term, "pme_plan", term.build_pme_plan(cell))
    device_binding = pipeline.bind(neighbors)
    assert device_binding is not prepared
    assert device_binding.term_bindings[0] is not binding

    object.__setattr__(term, "sigma", term.sigma.astype(mx.float16))
    dtype_binding = pipeline.bind(neighbors)
    assert dtype_binding is not device_binding
    assert dtype_binding.term_bindings[0] is not device_binding.term_bindings[0]

    generation_tiles = replace(tiles, generation=tiles.generation + 1)
    generation_binding = term._prepare_tile_force_binding(
        cell,
        neighbors.diagnostic_pairs,
        generation_tiles,
    )
    assert generation_binding is not dtype_binding.term_bindings[0]
    assert term._force_binding_cache is generation_binding
    object.__setattr__(neighbors, "tiles", generation_tiles)
    generation_pipeline_binding = pipeline.bind(neighbors)
    assert generation_pipeline_binding is not dtype_binding
    assert generation_pipeline_binding.term_bindings[0] is generation_binding
    object.__setattr__(neighbors, "tiles", tiles)

    replacement_cell = Cell.cubic(13.0)
    object.__setattr__(term, "pme_plan", term.build_pme_plan(replacement_cell))
    pipeline.cell = replacement_cell
    cell_binding = pipeline.bind(neighbors)
    assert cell_binding is not dtype_binding
    assert cell_binding.term_bindings[0] is not generation_binding


def test_nonbonded_pme_fails_closed_for_unsafe_shared_direct_space_policy():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0], [6.0, 7.0, 8.0]],
        dtype=np.float32,
    )
    charges = np.array([0.7, -0.2, -0.3, -0.2], dtype=np.float32)
    cell = Cell.cubic(12.0)
    config = PMEConfig(mesh_shape=(24, 24, 24), alpha=0.35, real_cutoff=7.0)
    neighbors = build_neighbor_list(
        positions,
        cell,
        cutoff=5.0,
        skin=0.0,
        backend="mlx_cell_blocks",
        block_size=2,
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="pme",
        pme_config=config,
    )

    with pytest.raises(
        ValueError,
        match="pme_direct_space_pair_policy_requires_cutoff_at_or_below_half_min_box",
    ):
        term.energy_forces(positions, cell, pairs=neighbors.interactions)


def test_nonbonded_pme_allows_nbfix_lj_without_changing_coulomb():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0]],
        dtype=np.float32,
    )
    charges = np.array([0.5, -0.5, 0.0], dtype=np.float32)
    cell = Cell.cubic(12.0)
    config = PMEConfig(mesh_shape=(24, 24, 24), alpha=0.35, real_cutoff=5.0)
    term = NonbondedPotential(
        sigma=[1.0, 1.2, 1.0],
        epsilon=[0.2, 0.3, 0.2],
        charges=charges,
        atom_types=["H", "O", "H"],
        nbfix_type_pairs=[("H", "O")],
        nbfix_type_sigma=[1.1],
        nbfix_type_epsilon=[0.5],
        cutoff=5.0,
        electrostatics="pme",
        pme_config=config,
        lj_shift=False,
    )

    energy, _, components = term.energy_forces_with_components(positions, cell)
    reference_coulomb, _, _ = pme_coulomb_energy_forces(positions, charges, cell, config=config)
    expected_lj = _bare_lj_energy(
        positions,
        sigma=[1.1, 1.0, 1.1],
        epsilon=[0.5, 0.2, 0.5],
        pairs=[(0, 1), (0, 2), (1, 2)],
    )

    np.testing.assert_allclose(
        np.array(components["coulomb"]),
        np.array(reference_coulomb),
        atol=1e-6,
    )
    np.testing.assert_allclose(np.array(components["lj"]), expected_lj, atol=1e-6)
    np.testing.assert_allclose(
        np.array(energy),
        np.array(reference_coulomb) + expected_lj,
        atol=1e-6,
    )


def test_nonbonded_pme_nonzero_exception_override_corrects_energy_and_forces():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0], [6.0, 7.0, 8.0]],
        dtype=np.float32,
    )
    charges = np.array([0.7, -0.2, -0.3, -0.2], dtype=np.float32)
    cell = Cell.cubic(12.0)
    topology = Topology.from_sequences(
        n_atoms=4,
        nonbonded_exception_pairs=[(0, 2)],
    )
    config = PMEConfig(mesh_shape=(24, 24, 24), alpha=0.35, real_cutoff=5.0)
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="pme",
        pme_config=config,
        topology=topology,
        exception_pairs=[(0, 2)],
        exception_charge_products=[0.125],
        exception_sigma=[0.0],
        exception_epsilon=[0.0],
    )

    energy, forces, components = term.energy_forces_with_components(positions, cell)
    full_pme, full_pme_forces, _ = pme_coulomb_energy_forces(
        positions,
        charges,
        cell,
        config=config,
    )
    original_energy, original_forces = _bare_coulomb_energy_forces(
        positions,
        charges,
        [(0, 2)],
    )
    override_energy, override_forces = _bare_coulomb_energy_forces(
        positions,
        [0.125],
        [(0, 2)],
    )

    np.testing.assert_allclose(
        np.array(components["coulomb_exclusion_correction"]),
        -original_energy,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(components["coulomb_exception"]),
        override_energy,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(components["coulomb"]),
        np.array(full_pme) - original_energy + override_energy,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(energy),
        np.array(full_pme) - original_energy + override_energy,
        atol=1e-6,
    )
    expected_forces = np.array(full_pme_forces) - original_forces + override_forces
    assert np.all(np.isfinite(np.array(forces)))
    np.testing.assert_allclose(np.array(forces), expected_forces, atol=1e-6)


def test_nonbonded_pme_exclusions_exceptions_and_one_four_are_corrections():
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.0, 1.0], [2.0, 3.0, 5.0], [7.0, 2.0, 3.0]],
        dtype=np.float32,
    )
    charges = np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32)
    cell = Cell.cubic(12.0)
    topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1)],
        dihedrals=[(0, 1, 2, 3)],
        nonbonded_exception_pairs=[(0, 2)],
        exclude_bonds=True,
    )
    config = PMEConfig(mesh_shape=(24, 24, 24), alpha=0.35, real_cutoff=5.0)
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0, 0.0],
        charges=charges,
        cutoff=5.0,
        electrostatics="pme",
        pme_config=config,
        topology=topology,
        coulomb_one_four_scale=0.5,
        exception_pairs=[(0, 2)],
        exception_charge_products=[0.0],
        exception_sigma=[0.0],
        exception_epsilon=[0.0],
    )
    correction_pairs = term._ewald_correction_pairs()
    one_four_pairs = term._ewald_one_four_pairs()

    energy, _, components = term.energy_forces_with_components(positions, cell)
    full_pme, _, _ = pme_coulomb_energy_forces(positions, charges, cell, config=config)
    excluded_and_exception = _bare_coulomb_energy(positions, charges, [(0, 1), (0, 2)])
    one_four_delta = -0.5 * _bare_coulomb_energy(positions, charges, [(0, 3)])

    np.testing.assert_allclose(
        np.array(components["coulomb_exclusion_correction"]),
        -excluded_and_exception,
        atol=1e-6,
    )
    np.testing.assert_allclose(np.array(components["coulomb_exception"]), 0.0, atol=1e-7)
    np.testing.assert_allclose(
        np.array(components["coulomb_one_four_correction"]),
        one_four_delta,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(energy),
        np.array(full_pme) - excluded_and_exception + one_four_delta,
        atol=1e-6,
    )
    assert term._ewald_correction_pairs() is correction_pairs
    assert term._ewald_one_four_pairs() is one_four_pairs


def test_nonbonded_switch_force_matches_finite_difference():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.1, 0.0], [0.2, 1.6, 0.0]],
        dtype=np.float32,
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[1.0, 1.0, 1.0],
        charges=[0.0, 0.0, 0.0],
        cutoff=2.0,
        switch_distance=1.5,
        lj_shift=False,
    )

    assert_force_matches_finite_difference(term, positions, atol=7e-3)


@pytest.mark.parametrize("distance", [1.6, 1.85])
def test_nonbonded_switch_matches_the_quintic_polynomial(distance):
    """The switch is 1 - 10 x^3 + 15 x^4 - 6 x^5, which leaves no jump in the force slope."""

    sigma, epsilon, switch_distance, cutoff = 1.1, 0.8, 1.5, 2.0
    term = NonbondedPotential(
        sigma=[sigma, sigma],
        epsilon=[epsilon, epsilon],
        charges=[0.0, 0.0],
        cutoff=cutoff,
        switch_distance=switch_distance,
        lj_shift=False,
    )

    def reference(r):
        ratio = (sigma / r) ** 6
        x = (r - switch_distance) / (cutoff - switch_distance)
        return 4.0 * epsilon * (ratio**2 - ratio) * (1.0 - 10.0 * x**3 + 15.0 * x**4 - 6.0 * x**5)

    energy, forces = term.energy_forces(
        np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]], dtype=np.float32)
    )
    slope = (reference(distance + 1.0e-5) - reference(distance - 1.0e-5)) / 2.0e-5
    assert float(np.array(energy)) == pytest.approx(reference(distance), abs=1.0e-6)
    np.testing.assert_allclose(np.array(forces)[:, 0], [slope, -slope], atol=1.0e-5)


@pytest.mark.parametrize(
    "matrix",
    [np.diag([10.0, 11.0, 12.0]), [[10.0, 0.0, 0.0], [3.0, 11.0, 0.0], [2.0, -2.0, 12.0]]],
    ids=["orthorhombic", "triclinic"],
)
def test_positional_restraint_uses_the_nearest_image_of_its_reference(matrix):
    cell = Cell(np.asarray(matrix, dtype=np.float32))
    reference = np.array([[0.1, 5.0, 6.0], [9.8, 0.2, 11.9]], dtype=np.float32)
    offset = np.array([[-0.3, 0.2, 0.1], [0.4, -0.5, 0.3]], dtype=np.float32)
    images = np.array([[1.0, 0.0, 0.0], [-1.0, 1.0, -1.0]], dtype=np.float32) @ matrix
    placements = [
        (reference + offset, reference),
        (reference + offset + images, reference),
        (reference + offset, reference + images),
        (reference + offset - images, reference + 2.0 * images),
    ]
    for positions, held in placements:
        term = PositionalRestraintPotential(held.astype(np.float32), [True, True], k=7.0)
        positions = mx.array(positions, dtype=mx.float32)
        energy, forces = term.energy_forces(positions, cell)
        assert float(energy) == pytest.approx(3.5 * np.sum(offset**2), rel=2e-4)
        np.testing.assert_allclose(forces, -7.0 * offset, atol=5e-5)
        np.testing.assert_array_equal(term.potential_energy(positions, cell), energy)

        # Without a cell the spring acts on absolute positions.
        direct = positions - mx.array(held, dtype=mx.float32)
        energy, forces = term.energy_forces(positions)
        np.testing.assert_array_equal(forces, -7.0 * direct)
        np.testing.assert_array_equal(energy, 0.5 * 7.0 * mx.sum(mx.sum(direct * direct, axis=-1)))


@pytest.mark.parametrize("evaluated", [True, False])
def test_positional_restraint_can_hold_the_starting_positions_of_a_compiled_run(evaluated):
    start = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [0.0, 2.0, 1.0]], dtype=np.float32)

    def final_state(shared, compiled):
        positions = mx.array(start)
        if not evaluated:
            positions = positions + 0.0
        reference = positions if shared else mx.array(start)
        term = PositionalRestraintPotential(reference, [True, False, True], k=5.0)
        result = simulate_nve(
            positions,
            mx.full((3, 3), 0.1),
            force_terms=[term],
            config=SimulationConfig(steps=4, dt=0.01, compile_force_evaluator=compiled),
        )
        return np.array(result.final_state.positions)

    expected = final_state(shared=False, compiled=True)
    assert not np.array_equal(expected, start)
    np.testing.assert_array_equal(final_state(shared=True, compiled=True), expected)
    np.testing.assert_allclose(final_state(shared=True, compiled=False), expected, atol=1e-6)


def test_positional_restraint_keeps_its_reference_when_the_caller_changes_the_array():
    positions = mx.zeros((2, 3))
    term = PositionalRestraintPotential(positions, [True, True], k=2.0)
    positions[0] = mx.array([1.0, 0.0, 0.0])
    energy, forces = term.energy_forces(positions)
    assert float(energy) == 1.0
    np.testing.assert_array_equal(forces, [[-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def test_positional_restraint_reference_stays_differentiable_and_traceable():
    positions = mx.array([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])
    reference = mx.array([[0.5, 2.0, 1.0], [3.0, 3.0, 3.0]])

    def energy(held):
        return PositionalRestraintPotential(held, [True, False], k=2.0).potential_energy(positions)

    expected = [[-1.0, 0.0, -4.0], [0.0, 0.0, 0.0]]
    np.testing.assert_array_equal(mx.grad(energy)(reference), expected)
    np.testing.assert_array_equal(mx.compile(mx.grad(energy))(reference), expected)
    np.testing.assert_array_equal(mx.vmap(energy)(reference[None]), [energy(reference)])


@pytest.mark.parametrize("backend", ["mlx_dense", "mlx_tiled"])
def test_restricted_pair_list_takes_precedence_over_dense_backend(backend):
    term = NonbondedPotential(
        [1., 1., 1.], [0.2, 0.2, 0.2], [1., -1., -1.],
        coulomb_constant=1.0, backend=backend, cutoff=None, lj_shift=False,
    )
    pos = mx.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    restricted = PairRestrictedNonbondedPotential(term, [(0, 1)])
    energy, forces = restricted.energy_forces(pos)
    assert float(energy) == pytest.approx(-1.0)
    np.testing.assert_array_equal(forces[2], np.zeros(3))
    assert float(restricted.component_energies(pos)["coulomb"]) == pytest.approx(-1.0)
