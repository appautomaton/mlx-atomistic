from __future__ import annotations

from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from mlx_atomistic.benchmarks._reference_inputs import resolve_reference_input
from mlx_atomistic.dft._atomic_radial_numerics import (
    _integrate_on_grid,
    _numerov_outward_uniform_coord,
    build_gth_radial_projectors,
    evaluate_radial_xc,
    integrate_shifted_log,
    make_shifted_log_grid,
    radial_hartree_potential,
    solve_radial_channel,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicCollinearSpinConfig,
    PeriodicDavidsonConfig,
    PeriodicFermiDiracSmearing,
)
from mlx_atomistic.dft.atomic_radial import (
    RadialAtomResult,
    radial_logarithmic_derivative,
    solve_all_electron_atom,
    solve_pseudopotential_atom,
)
from mlx_atomistic.dft.kpoints import KPoint, KPointMesh
from mlx_atomistic.dft.periodic_convergence import (
    CutoffLadderResult,
    PeriodicConvergenceCriterion,
    PeriodicConvergenceReport,
    _ladder_calculation_fingerprint,
    run_cutoff_convergence_ladder,
)
from mlx_atomistic.dft.periodic_scf import (
    PeriodicDFTSystem,
    PeriodicSCFConfig,
)
from mlx_atomistic.dft.pseudopotentials import (
    NonlocalProjectorData,
    PseudopotentialData,
    PseudopotentialFormat,
    PseudoWavefunctionData,
    RadialGrid,
    read_gth,
    read_upf,
)

# Published CP2K GTH-LDA-q4 and GTH-PBE-q4 entries for C and Si.
_GTH_DATABASE_TEXT = """# Embedded published GTH parameters for C and Si
C GTH-PADE-q4 GTH-LDA-q4 GTH-PADE GTH-LDA
    2    2
     0.34883045    2    -8.51377110     1.22843203
    2
     0.30455321    1     9.52284179
     0.23267730    0
#
Si GTH-PADE-q4 GTH-LDA-q4 GTH-PADE GTH-LDA
    2    2
     0.44000000    1    -7.33610297
    2
     0.42273813    2     5.90692831    -1.26189397
                                        3.25819622
     0.48427842    1     2.72701346
#
C GTH-PBE-q4 GTH-PBE
    2    2
     0.33847124    2    -8.80367398     1.33921085
    2
     0.30257575    1     9.62248665
     0.29150694    0
#
Si GTH-PBE-q4 GTH-PBE
    2    2
     0.44000000    1    -6.26928833
    2
     0.43563383    2     8.95174150    -2.70627082
                                        3.49378060
     0.49794218    1     2.43127673
"""


def _write_gth_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "GTH_POTENTIALS"
    db_path.write_text(_GTH_DATABASE_TEXT, encoding="utf-8")
    return db_path


def _count_interior_nodes(r: np.ndarray, u: np.ndarray, *, r_min: float = 1.0e-3) -> int:
    peak = float(np.max(np.abs(u)))
    mask = (r >= r_min) & (np.abs(u) >= 1.0e-4 * peak)
    signs = np.sign(u[mask])
    return int(np.sum(signs[1:] * signs[:-1] < 0.0))


def test_read_upf_parses_optional_pp_pswfc_wavefunctions(tmp_path):
    upf_text = """<UPF version="2.0.1">
<PP_HEADER element="Si" z_valence="4" pseudo_type="NC"
 relativistic="scalar" is_ultrasoft="F" is_paw="F" has_so="F"
 core_correction="F" functional="PBE"/>
<PP_MESH>
  <PP_R>0.01 0.10 0.50 1.00</PP_R>
  <PP_RAB>0.05 0.15 0.40 0.50</PP_RAB>
</PP_MESH>
<PP_LOCAL>-4.0 -3.0 -1.5 -0.8</PP_LOCAL>
<PP_NONLOCAL>
  <PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="0.9">
    0.0 0.4 0.2 0.0
  </PP_BETA.1>
  <PP_DIJ>2.0</PP_DIJ>
</PP_NONLOCAL>
<PP_PSWFC>
  <PP_CHI.1 index="1" label="3S" l="0" occupation="2.0" pseudo_energy="-0.79470" n="3" jchi="0.5">
    0.01 0.20 0.70 0.40
  </PP_CHI.1>
  <PP_CHI.2 index="2" label="3P" l="1" occupation="2.0" pseudo_energy="-0.29920" n="3">
    0.001 0.05 0.45 0.60
  </PP_CHI.2>
</PP_PSWFC>
</UPF>
"""
    upf_path = tmp_path / "Si_pswfc.UPF"
    upf_path.write_text(upf_text, encoding="utf-8")

    pseudo = read_upf(upf_path)

    assert len(pseudo.pseudo_wavefunctions) == 2
    first, second = pseudo.pseudo_wavefunctions
    assert isinstance(first, PseudoWavefunctionData)
    assert first.label == "3S"
    assert first.angular_momentum == 0
    assert first.occupation == pytest.approx(2.0)
    assert first.pseudo_energy == pytest.approx(-0.39735)
    assert first.index == 1
    assert first.values == pytest.approx((0.01, 0.20, 0.70, 0.40))
    assert first.radial_grid is not None
    np.testing.assert_allclose(first.radial_grid.values, (0.01, 0.20, 0.70, 0.40))
    assert first.metadata is not None and first.metadata["n"] == 3
    assert first.metadata["jchi"] == pytest.approx(0.5)
    assert second.label == "3P"
    assert second.angular_momentum == 1
    assert second.pseudo_energy == pytest.approx(-0.14960)

    bad_path = tmp_path / "Si_bad_chi.UPF"
    bad_path.write_text(
        upf_text.replace('PP_CHI.2 index="2"', 'PP_CHI.2 index="3"'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unique and contiguous"):
        read_upf(bad_path)

    for bad_attr, match in (
        ('jchi="nan"', "finite"),
        ('jchi="inf"', "finite"),
        ('n="0"', "integer >= 1"),
        ('n="-2"', "integer >= 1"),
        ('n="1.5"', "integer >= 1"),
    ):
        attr_name = bad_attr.split("=", 1)[0]
        target = 'jchi="0.5"' if attr_name == "jchi" else 'n="3"'
        invalid_path = tmp_path / f"Si_bad_{attr_name}.UPF"
        invalid_path.write_text(upf_text.replace(target, bad_attr, 1), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            read_upf(invalid_path)


def test_hydrogenic_bare_coulomb_and_analytic_hartree_energy():
    bare = solve_all_electron_atom(
        1,
        {(1, 0): 1.0, (2, 0): 0.0, (2, 1): 0.0},
        xc="none",
        include_hartree=False,
        n_grid=2000,
    )

    assert bare.converged is True
    assert bare.iterations == 1
    assert bare.eigenvalues[(1, 0)] == pytest.approx(-0.5, abs=2.0e-5)
    assert bare.eigenvalues[(2, 0)] == pytest.approx(-0.125, abs=2.0e-5)
    assert bare.eigenvalues[(2, 1)] == pytest.approx(-0.125, abs=2.0e-5)
    assert bare.total_energy == pytest.approx(-0.5, abs=2.0e-5)

    r, rp, step = make_shifted_log_grid(grid_scale=1.0e-3, r_max=35.0, n_grid=1200)
    u_1s = 2.0 * r * np.exp(-r)
    q_rad = 2.0 * (u_1s * u_1s)
    v_h = radial_hartree_potential(r, rp, step, q_rad)
    e_h = 0.5 * integrate_shifted_log(q_rad * v_h, rp, step)
    # For 1s^2 with Z=1, J(1s, 1s) = 5/8 and E_H = 0.5 * 4 * (5/8) = 5/4 = 1.25 Ha.
    assert e_h == pytest.approx(1.25, abs=1.0e-7)


def test_radial_eigenvalues_match_discrete_orbital_energies_on_a_fine_core_grid():
    """Near-nuclear grid spacing must not set the accuracy of the low eigenvalues."""

    r, rp, step = make_shifted_log_grid(grid_scale=0.001, r_max=40.0, n_grid=3000)
    potential = -10.0 / r
    energies, states = solve_radial_channel(
        r, rp, step, potential, angular_momentum=0, n_states=2
    )
    orbitals = np.sqrt(step * rp) * np.asarray(states)
    assert abs(np.dot(orbitals[0], orbitals[1])) < 1.0e-11
    for energy, phi in zip(energies, orbitals, strict=True):
        # Evaluate the discrete kinetic energy as squared first differences
        # with zero Dirichlet endpoints, independent of the tridiagonal solver.
        differences = np.diff(np.pad(phi / rp, 1))
        kinetic = 0.5 * np.dot(differences, differences) / step**2
        local = np.dot(phi**2, potential + 0.125 / rp**2)
        assert energy == pytest.approx((kinetic + local) / np.dot(phi, phi), abs=1.0e-8)

        # A small global error can hide a kink near the nucleus. Check the
        # equation row by row where the second derivative is most sensitive.
        diagonal = (step**-2 + 0.125) / rp**2 + potential
        off = -0.5 / (step**2 * rp[:-1] * rp[1:])
        residual = (diagonal - energy) * phi
        residual[:-1] += off * phi[1:]
        residual[1:] += off * phi[:-1]
        core = r < 0.1
        assert np.max(np.abs(residual[core] / (diagonal[core] * phi[core]))) < 2.0e-15


def test_all_electron_lda_reproduces_nist_carbon_and_silicon():
    c_occ = {(1, 0): 2.0, (2, 0): 2.0, (2, 1): 2.0}
    si_occ = {(1, 0): 2.0, (2, 0): 2.0, (2, 1): 6.0, (3, 0): 2.0, (3, 1): 2.0}
    carbon = solve_all_electron_atom(6, c_occ, xc="lda")
    silicon = solve_all_electron_atom(14, si_occ, xc="lda")

    assert isinstance(carbon, RadialAtomResult)
    assert carbon.converged and silicon.converged
    assert carbon.r_grid.dtype == np.float64 and not carbon.r_grid.flags.writeable
    assert not carbon.effective_potential.flags.writeable
    assert not carbon.radial_wavefunctions[(2, 0)].flags.writeable

    # NIST SRD 141 non-relativistic spherical LDA (VWN) reference values in Hartree.
    assert carbon.total_energy == pytest.approx(-37.425749, abs=2.0e-4)
    c_levels = {(1, 0): -9.947718, (2, 0): -0.500866, (2, 1): -0.199186}
    si_levels = {
        (1, 0): -65.184426, (2, 0): -5.075056, (2, 1): -3.514938,
        (3, 0): -0.398139, (3, 1): -0.153293,
    }
    for z, state, occ, reference, levels in (
        (6, carbon, c_occ, -37.425749, c_levels),
        (14, silicon, si_occ, -288.198397, si_levels),
    ):
        fine = solve_all_electron_atom(z, occ, xc="lda", n_grid=6000)
        assert fine.converged
        for orbital, expected in levels.items():
            assert state.eigenvalues[orbital] == pytest.approx(expected, abs=2.0e-4)
            assert fine.eigenvalues[orbital] == pytest.approx(expected, abs=2.0e-4)
        # The total energy accumulates second-order core discretization error.
        # Doubling the resolution should remove three quarters of that error.
        change = fine.total_energy - state.total_energy
        assert abs(change) < 2.0e-4
        assert fine.total_energy == pytest.approx(reference, abs=2.0e-4)
        assert fine.total_energy + change / 3 == pytest.approx(reference, abs=1.0e-5)


@pytest.mark.parametrize(
    ("element", "z", "ae_occ", "ps_occ", "valence_keys", "ae_nodes", "r_tail", "r_match"),
    [
        (
            "C",
            6,
            {(1, 0): 2.0, (2, 0): 2.0, (2, 1): 2.0},
            {(2, 0): 2.0, (2, 1): 2.0},
            ((2, 0), (2, 1)),
            {(2, 0): 1, (2, 1): 0},
            1.6,
            1.8,
        ),
        (
            "Si",
            14,
            {(1, 0): 2.0, (2, 0): 2.0, (2, 1): 6.0, (3, 0): 2.0, (3, 1): 2.0},
            {(3, 0): 2.0, (3, 1): 2.0},
            ((3, 0), (3, 1)),
            {(3, 0): 2, (3, 1): 1},
            2.3,
            2.5,
        ),
    ],
)
def test_gth_pseudopotential_matches_all_electron_eigenvalues_tails_and_log_derivatives(
    tmp_path,
    element,
    z,
    ae_occ,
    ps_occ,
    valence_keys,
    ae_nodes,
    r_tail,
    r_match,
):
    db_path = _write_gth_db(tmp_path)
    pseudo = read_gth(db_path, element=element, name="GTH-LDA-q4")

    ae = solve_all_electron_atom(z, ae_occ, xc="lda")
    ps = solve_pseudopotential_atom(pseudo, ps_occ, xc="lda")

    assert ae.converged and ps.converged
    assert ps.pseudo is pseudo

    for key in valence_keys:
        assert ps.eigenvalues[key] == pytest.approx(ae.eigenvalues[key], abs=2.0e-3)
        assert _count_interior_nodes(ps.r_grid, ps.radial_wavefunctions[key]) == 0
        assert _count_interior_nodes(ae.r_grid, ae.radial_wavefunctions[key]) == ae_nodes[key]

        r_check = np.linspace(r_tail, 10.0, 200)
        u_ae_tail = CubicSpline(ae.r_grid, ae.radial_wavefunctions[key])(r_check)
        u_ps_tail = CubicSpline(ps.r_grid, ps.radial_wavefunctions[key])(r_check)
        assert float(np.max(np.abs(u_ae_tail - u_ps_tail))) < 0.02

    energies = np.linspace(-0.8, 0.2, 11)
    for l_val in (0, 1):
        ld_ae = radial_logarithmic_derivative(
            ae.r_grid,
            ae.effective_potential,
            l=l_val,
            r_match=r_match,
            energies_hartree=energies,
        )
        ld_ps = radial_logarithmic_derivative(
            ps.r_grid,
            ps,
            l=l_val,
            r_match=r_match,
            energies_hartree=energies,
        )
        # Also verify raw PseudopotentialData + screening_potential matches RadialAtomResult.
        screening = ps.effective_potential - pseudo.local_potential(ps.r_grid)
        ld_ps_raw = radial_logarithmic_derivative(
            ps.r_grid,
            pseudo,
            l=l_val,
            r_match=r_match,
            energies_hartree=energies,
            screening_potential=screening,
        )
        np.testing.assert_allclose(ld_ps_raw, ld_ps, rtol=1.0e-12, atol=1.0e-12)

        phase_diff = np.abs(np.arctan(ld_ae) - np.arctan(ld_ps))
        phase_diff = np.minimum(phase_diff, pi - phase_diff)
        assert float(np.max(phase_diff)) < 0.025


def test_upf_and_gth_radial_solvers_agree_on_identical_nonlocal_operator(tmp_path):
    db_path = _write_gth_db(tmp_path)
    gth_si = read_gth(db_path, element="Si", name="GTH-LDA-q4")

    radii = np.linspace(0.0, 10.0, 2001, dtype=np.float64)
    spacing = float(radii[1] - radii[0])
    local_grid = RadialGrid(
        radii,
        gth_si.local_potential(radii),
        integration_weights=np.full(radii.shape, spacing),
    )
    gth_projs = build_gth_radial_projectors(gth_si, radii)
    upf_projectors: list[NonlocalProjectorData] = []
    blocks: list[np.ndarray] = []
    for l_val, (betas, coupling) in sorted(gth_projs.items()):
        for row in betas:
            upf_projectors.append(
                NonlocalProjectorData(
                    angular_momentum=l_val,
                    values=tuple(float(v) for v in row),
                    radial_grid=local_grid,
                    metadata={"radial_representation": "r_beta"},
                )
            )
        blocks.append(coupling)
    total_proj = sum(block.shape[0] for block in blocks)
    dij = np.zeros((total_proj, total_proj), dtype=np.float64)
    offset = 0
    for block in blocks:
        size = block.shape[0]
        dij[offset : offset + size, offset : offset + size] = block
        offset += size

    upf_si = PseudopotentialData(
        element="Si",
        format=PseudopotentialFormat.UPF,
        valence_charge=4.0,
        local_grid=local_grid,
        nonlocal_projectors=tuple(upf_projectors),
        nonlocal_coupling_matrix=tuple(tuple(float(v) for v in row) for row in dij),
    )

    res_gth = solve_pseudopotential_atom(gth_si, {(3, 0): 2.0, (3, 1): 2.0}, xc="lda")
    res_upf = solve_pseudopotential_atom(upf_si, {(3, 0): 2.0, (3, 1): 2.0}, xc="lda")

    assert res_gth.converged and res_upf.converged
    assert res_upf.total_energy == pytest.approx(res_gth.total_energy, abs=1.0e-5)
    assert res_upf.eigenvalues[(3, 0)] == pytest.approx(res_gth.eigenvalues[(3, 0)], abs=1.0e-5)
    assert res_upf.eigenvalues[(3, 1)] == pytest.approx(res_gth.eigenvalues[(3, 1)], abs=1.0e-5)


def test_pbe_radial_functional_derivative_and_atomic_scf(tmp_path):
    r, rp, step = make_shifted_log_grid(grid_scale=2.0e-3, r_max=30.0, n_grid=800)
    n0 = 0.5 * np.exp(-1.5 * r) + 0.05 * np.exp(-0.5 * r)
    dn = 1.0e-6 * np.exp(-0.8 * r) * (r * r)
    e0, v0 = evaluate_radial_xc("pbe", n0, r, rp, step)
    ep, _ = evaluate_radial_xc("pbe", n0 + dn, r, rp, step)
    em, _ = evaluate_radial_xc("pbe", n0 - dn, r, rp, step)
    de_fd = 0.5 * (
        integrate_shifted_log(4.0 * pi * r * r * (n0 + dn) * ep, rp, step)
        - integrate_shifted_log(4.0 * pi * r * r * (n0 - dn) * em, rp, step)
    )
    de_analytic = integrate_shifted_log(4.0 * pi * r * r * v0 * dn, rp, step)
    assert abs(de_fd - de_analytic) / abs(de_fd) < 1.0e-8

    db_path = _write_gth_db(tmp_path)
    gth_c_pbe = read_gth(db_path, element="C", name="GTH-PBE-q4")
    ae_c = solve_all_electron_atom(
        6,
        {(1, 0): 2.0, (2, 0): 2.0, (2, 1): 2.0},
        xc="pbe",
        n_grid=1200,
        tolerance=1.0e-8,
    )
    ps_c = solve_pseudopotential_atom(
        gth_c_pbe,
        {(2, 0): 2.0, (2, 1): 2.0},
        xc="pbe",
        tolerance=1.0e-8,
    )

    assert ae_c.converged and ps_c.converged
    assert np.isfinite(ae_c.total_energy) and ae_c.total_energy < -37.5
    assert ps_c.eigenvalues[(2, 0)] == pytest.approx(ae_c.eigenvalues[(2, 0)], abs=2.0e-3)
    assert ps_c.eigenvalues[(2, 1)] == pytest.approx(ae_c.eigenvalues[(2, 1)], abs=2.0e-3)


@pytest.mark.parametrize(
    ("atomic_number", "occupations", "expected_energy", "tail_vxc_limit"),
    [
        (
            10,
            {(1, 0): 2.0, (2, 0): 2.0, (2, 1): 6.0},
            -128.86642,
            1.0e-6,
        ),
        (
            9,
            {(1, 0): 2.0, (2, 0): 2.0, (2, 1): 5.0},
            -99.65071,
            1.0e-6,
        ),
        (
            5,
            {(1, 0): 2.0, (2, 0): 2.0, (2, 1): 1.0},
            -24.59559,
            1.0e-4,
        ),
    ],
)
def test_pbe_scf_converges_cleanly_on_ne_f_and_b_without_tail_spikes(
    atomic_number,
    occupations,
    expected_energy,
    tail_vxc_limit,
):
    res = solve_all_electron_atom(
        atomic_number,
        occupations,
        xc="pbe",
    )

    assert res.converged is True
    assert res.total_energy == pytest.approx(expected_energy, abs=1.0e-3)

    r, rp, step = make_shifted_log_grid(
        grid_scale=0.01 / float(atomic_number),
        r_max=40.0,
        n_grid=3000,
    )
    q_rad = sum(
        occ * (res.radial_wavefunctions[key] ** 2)
        for key, occ in occupations.items()
    )
    n_elec = q_rad / (4.0 * pi * r * r)
    eps_xc, v_xc = evaluate_radial_xc("pbe", n_elec, r, rp, step)

    assert np.isfinite(eps_xc).all()
    assert np.isfinite(v_xc).all()
    tail_mask = (r >= 25.0) & (r <= 38.0)
    assert float(np.max(np.abs(v_xc[tail_mask]))) < tail_vxc_limit
    assert float(np.max(np.abs(np.diff(v_xc[tail_mask])))) < tail_vxc_limit


def test_pbe_radial_functional_derivative_holds_across_gradient_taper():
    r, rp, step = make_shifted_log_grid(grid_scale=2.0e-3, r_max=30.0, n_grid=800)
    n0 = 5.0e-13 * np.exp(-0.3 * r)
    dn = 1.0e-17 * np.exp(-0.5 * r) * (r * r)
    _, v0 = evaluate_radial_xc("pbe", n0, r, rp, step)
    ep, _ = evaluate_radial_xc("pbe", n0 + dn, r, rp, step)
    em, _ = evaluate_radial_xc("pbe", n0 - dn, r, rp, step)
    de_fd = 0.5 * (
        integrate_shifted_log(4.0 * pi * r * r * (n0 + dn) * ep, rp, step)
        - integrate_shifted_log(4.0 * pi * r * r * (n0 - dn) * em, rp, step)
    )
    de_analytic = integrate_shifted_log(4.0 * pi * r * r * v0 * dn, rp, step)
    assert abs(de_fd - de_analytic) / abs(de_fd) < 1.0e-8


@pytest.mark.parametrize(
    ("metadata_override", "expected_fragment"),
    [
        ({"is_ultrasoft": True}, "is_ultrasoft"),
        ({"is_paw": True}, "is_paw"),
        ({"core_correction": True}, "core_correction"),
        ({"has_so": True}, "has_so"),
        ({"relativistic": "full"}, "relativistic"),
        ({"pseudo_type": "US"}, "pseudo_type"),
    ],
)
def test_radial_solver_and_log_derivative_reject_incompatible_upf(
    metadata_override,
    expected_fragment,
):
    radii = np.linspace(0.01, 6.0, 200, dtype=np.float64)
    local_grid = RadialGrid(
        radii,
        -4.0 / np.maximum(radii, 0.5),
        integration_weights=np.full(radii.shape, float(radii[1] - radii[0])),
    )
    base_metadata: dict[str, str | int | float | bool] = {
        "pseudo_type": "NC",
        "relativistic": "scalar",
        "is_ultrasoft": False,
        "is_paw": False,
        "has_so": False,
        "core_correction": False,
    }
    incompatible = PseudopotentialData(
        element="Si",
        format=PseudopotentialFormat.UPF,
        valence_charge=4.0,
        local_grid=local_grid,
        metadata={**base_metadata, **metadata_override},
    )

    with pytest.raises(ValueError, match=expected_fragment):
        solve_pseudopotential_atom(incompatible, {(3, 0): 2.0, (3, 1): 2.0}, xc="lda")

    r_grid, _rp, _step = make_shifted_log_grid(grid_scale=0.005, r_max=12.0, n_grid=120)
    with pytest.raises(ValueError, match=expected_fragment):
        radial_logarithmic_derivative(
            r_grid,
            incompatible,
            l=0,
            r_match=2.5,
            energies_hartree=(-0.2,),
        )


def test_radial_solver_validates_state_count_and_singular_nonlocal_scattering(tmp_path):
    r, rp, step = make_shifted_log_grid(grid_scale=0.01, r_max=10.0, n_grid=50)
    v_zero = np.zeros_like(r)
    with pytest.raises(ValueError, match="n_states"):
        solve_radial_channel(r, rp, step, v_zero, angular_momentum=0, n_states=51)
    with pytest.raises(ValueError, match="n_states"):
        solve_radial_channel(r, rp, step, v_zero, angular_momentum=0, n_states=0)

    with pytest.raises(ValueError, match="exceeds n_grid"):
        solve_all_electron_atom(1, {(55, 0): 1.0}, xc="none", n_grid=50)

    db_path = _write_gth_db(tmp_path)
    gth_c = read_gth(db_path, element="C", name="GTH-LDA-q4")
    too_many_s = {(n_q, 0): 0.0 for n_q in range(1, 52)}
    with pytest.raises(ValueError, match="exceeds n_grid"):
        solve_pseudopotential_atom(gth_c, too_many_s, xc="none", n_grid=50)

    # Construct a 1-projector UPF whose coupling hits det(I - D M) = 0 at E = -0.25 Ha.
    r_grid, rp_grid, grid_step = make_shifted_log_grid(
        grid_scale=0.01,
        r_max=12.0,
        n_grid=300,
    )
    local_vals = -2.0 * np.exp(-0.5 * r_grid)
    beta_vals = r_grid * np.exp(-(r_grid * r_grid))
    beta_vals = np.where(r_grid <= 5.0, beta_vals, 0.0)
    r_match = 3.0
    support = np.flatnonzero(np.abs(beta_vals) > 1.0e-14)
    idx_stop = min(
        max(int(np.searchsorted(r_grid, r_match)) + 8, int(support[-1]) + 4),
        int(r_grid.size),
    )
    particular = _numerov_outward_uniform_coord(
        r_grid[:idx_stop],
        rp_grid[:idx_stop],
        grid_step,
        local_vals[:idx_stop],
        angular_momentum=0,
        energy=-0.25,
        coord_kind="shifted_log",
        z_eff=0.0,
        source_u=-beta_vals[:idx_stop],
    )
    m00 = _integrate_on_grid(
        beta_vals[:idx_stop] * particular,
        r_grid[:idx_stop],
        rp_grid[:idx_stop],
        grid_step,
        "shifted_log",
    )
    assert abs(m00) > 1.0e-12
    local_grid = RadialGrid(r_grid, local_vals)
    singular_pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.UPF,
        valence_charge=1.0,
        local_grid=local_grid,
        nonlocal_projectors=(
            NonlocalProjectorData(
                angular_momentum=0,
                values=tuple(float(v) for v in beta_vals),
                radial_grid=local_grid,
                metadata={"radial_representation": "r_beta"},
            ),
        ),
        nonlocal_coupling_matrix=((1.0 / m00,),),
    )
    with pytest.raises(ValueError, match="singular nonlocal scattering system"):
        radial_logarithmic_derivative(
            r_grid,
            singular_pseudo,
            l=0,
            r_match=r_match,
            energies_hartree=(-0.25,),
        )


@pytest.mark.data
def test_reference_upf_files_pswfc_and_radial_solver():
    si_r = read_upf(resolve_reference_input("qe/7.5/Si_r.upf"))
    assert si_r.periodic_upf_compatible is False
    assert len(si_r.pseudo_wavefunctions) == 3
    assert si_r.pseudo_wavefunctions[0].label == "3S"
    assert si_r.pseudo_wavefunctions[0].angular_momentum == 0
    assert si_r.pseudo_wavefunctions[0].pseudo_energy == pytest.approx(-0.397349, abs=1.0e-5)
    with pytest.raises(ValueError, match="relativistic.*has_so.*core_correction"):
        solve_pseudopotential_atom(
            si_r,
            {(3, 0): 2.0, (3, 1): 2.0},
            xc="pbe",
        )
    r_grid, _rp, _step = make_shifted_log_grid(grid_scale=0.005, r_max=12.0, n_grid=120)
    with pytest.raises(ValueError, match="relativistic.*has_so.*core_correction"):
        radial_logarithmic_derivative(
            r_grid,
            si_r,
            l=0,
            r_match=2.5,
            energies_hartree=(-0.2,),
        )

    si_oncv = read_upf(resolve_reference_input("qe/7.5/Si_ONCV_PBE-1.1.upf"))
    assert si_oncv.pseudo_wavefunctions == ()
    res = solve_pseudopotential_atom(
        si_oncv,
        {(3, 0): 2.0, (3, 1): 2.0},
        xc="pbe",
        tolerance=1.0e-8,
    )
    assert res.converged
    assert res.eigenvalues[(3, 0)] == pytest.approx(-0.39736, abs=2.0e-4)
    assert res.eigenvalues[(3, 1)] == pytest.approx(-0.14998, abs=2.0e-4)
    assert res.total_energy == pytest.approx(-3.74333, abs=5.0e-4)


def test_cutoff_convergence_ladder_runs_scf_forces_and_compares_against_max(tmp_path):
    db_path = _write_gth_db(tmp_path)
    pseudo = read_gth(db_path, element="Si", name="GTH-PBE-q4")
    system = PeriodicDFTSystem(
        (7.0, 7.0, 7.0),
        (10, 10, 10),
        ((1.5, 3.5, 3.5), (5.2, 3.5, 3.5)),
        pseudo,
    )
    mesh = KPointMesh([KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")])
    scf_config = PeriodicSCFConfig(
        max_iterations=40,
        density_tolerance=5.0e-4,
        energy_tolerance=1.0e-4,
        orbital_tolerance=5.0e-4,
    )
    criteria = (
        PeriodicConvergenceCriterion("energy_hartree_per_atom", 1.5e-2),
        PeriodicConvergenceCriterion("force_max_abs_difference_hartree_per_bohr", 2.0e-2),
    )

    # Pass unsorted cutoffs to verify ascending normalization and max-cutoff reference.
    result = run_cutoff_convergence_ladder(
        system,
        cutoffs_hartree=(8.0, 4.0, 6.0),
        kpoint_mesh=mesh,
        criteria=criteria,
        config=scf_config,
    )

    assert isinstance(result, CutoffLadderResult)
    assert result.cutoffs_hartree == (4.0, 6.0, 8.0)
    assert result.reference_cutoff_hartree == 8.0
    assert len(result.energies_hartree) == 3
    assert result.energies_hartree[0] > result.energies_hartree[1] > result.energies_hartree[2]
    assert len(result.forces_hartree_per_bohr) == 3
    assert len(result.points) == 3
    assert len(result.comparisons) == 2
    assert all(isinstance(rep, PeriodicConvergenceReport) for rep in result.comparisons)
    assert all(rep.axis == "cutoff_hartree" for rep in result.comparisons)
    assert all(rep.check.parameter_value == 8.0 for rep in result.comparisons)
    assert [rep.baseline.parameter_value for rep in result.comparisons] == [4.0, 6.0]
    assert result.passed_by_cutoff[4.0] is False
    assert result.passed_by_cutoff[6.0] is True
    assert result.passed_by_cutoff[8.0] is True
    assert result.first_converged_cutoff_hartree == 6.0
    for force_arr in result.forces_hartree_per_bohr:
        assert force_arr.shape == (2, 3)
        assert force_arr.dtype == np.float64
        assert not force_arr.flags.writeable
        assert np.isfinite(force_arr).all()
        assert force_arr[0, 0] * force_arr[1, 0] < 0.0
        assert sqrt(float(np.sum(np.sum(force_arr, axis=0) ** 2))) < 2.0e-2

    payload = result.to_dict()
    assert payload["cutoffs_hartree"] == [4.0, 6.0, 8.0]
    assert payload["reference_cutoff_hartree"] == 8.0
    assert payload["first_converged_cutoff_hartree"] == 6.0
    assert len(payload["comparisons"]) == 2

    with pytest.raises(ValueError, match="non-empty"):
        run_cutoff_convergence_ladder(system, cutoffs_hartree=(), kpoint_mesh=mesh)
    with pytest.raises(ValueError, match="unique"):
        run_cutoff_convergence_ladder(system, cutoffs_hartree=(6.0, 6.0), kpoint_mesh=mesh)
    with pytest.raises(ValueError, match="positive"):
        run_cutoff_convergence_ladder(system, cutoffs_hartree=(-4.0, 6.0), kpoint_mesh=mesh)
    with pytest.raises(ValueError, match="positive"):
        run_cutoff_convergence_ladder(system, cutoffs_hartree=(True, 6.0), kpoint_mesh=mesh)
    with pytest.raises(TypeError, match="PeriodicDFTSystem"):
        run_cutoff_convergence_ladder("bad", cutoffs_hartree=(4.0, 6.0), kpoint_mesh=mesh)  # type: ignore[arg-type]


def test_cutoff_ladder_calculation_fingerprint_covers_full_scf_config():
    mesh = KPointMesh([KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")])
    base_kwargs = {
        "source_fingerprint": "a" * 64,
        "runtime_fingerprint": "b" * 64,
        "cutoff_hartree": 8.0,
        "kpoint_mesh": mesh,
        "n_bands": 4,
        "xc_functional": None,
        "ewald_tolerance": 1.0e-10,
    }
    base_fp = _ladder_calculation_fingerprint(config=PeriodicSCFConfig(), **base_kwargs)
    assert _ladder_calculation_fingerprint(config=None, **base_kwargs) == base_fp

    variants = (
        PeriodicSCFConfig(smearing=PeriodicFermiDiracSmearing(0.01)),
        PeriodicSCFConfig(
            spin=PeriodicCollinearSpinConfig(
                mode="fixed_magnetization",
                magnetization=1.0,
            )
        ),
        PeriodicSCFConfig(min_iterations=4),
        PeriodicSCFConfig(davidson=PeriodicDavidsonConfig(max_iterations=20)),
        PeriodicSCFConfig(davidson=PeriodicDavidsonConfig(tolerance=1.0e-4)),
        PeriodicSCFConfig(davidson=PeriodicDavidsonConfig(max_subspace_size=32)),
        PeriodicSCFConfig(davidson=PeriodicDavidsonConfig(preconditioner_floor=0.5)),
        PeriodicSCFConfig(adaptive_eigensolver_tolerance=True),
        PeriodicSCFConfig(initial_eigensolver_tolerance=5.0e-2),
        PeriodicSCFConfig(eigensolver_tolerance_scale=0.2),
        PeriodicSCFConfig(kpoint_batch_size=4),
        PeriodicSCFConfig(max_batch_padding_fraction=0.1),
        PeriodicSCFConfig(max_batch_transient_bytes=32 * 1024 * 1024),
        PeriodicSCFConfig(hpsi_shape_policy="stable"),
    )
    seen = {base_fp}
    for cfg in variants:
        fp = _ladder_calculation_fingerprint(config=cfg, **base_kwargs)
        assert fp not in seen
        seen.add(fp)
