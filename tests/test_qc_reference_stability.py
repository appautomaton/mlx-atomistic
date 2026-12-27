"""Excited states at or below their own SCF reference are refused unless requested."""

from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.qc import (
    CISForceTerm,
    ElectrostaticQMMMForceTerm,
    MolecularSystem,
    TDAForceTerm,
    UnstableReferenceError,
    build_molecular_grid,
    build_ri_integrals,
    compute_excited_soc,
    load_basis,
    run_rhf,
    run_ri_adc2,
    run_ri_cis,
    run_ri_cis_d,
    run_ri_cis_gradient,
    run_ri_rocis,
    run_ri_tda,
    run_ri_tda_gradient,
    run_ri_uadc2,
    run_ri_utda,
    run_rks,
    run_rohf,
    run_uhf,
    run_uks,
)
from mlx_atomistic.qc import excited as excited_module
from mlx_atomistic.qc._reference_stability import (
    is_reference_stable,
    require_roots_above_mp2,
    require_stable_reference,
)

_REFUSED = "at or below the {} reference: the lowest root is"


def _swap_frontier_orbitals(scf) -> np.ndarray:
    """Return the closed-shell density with the LUMO occupied in place of the HOMO."""

    orbitals = np.delete(scf.mo_coefficients, scf.n_occ - 1, axis=1)[:, : scf.n_occ]
    return 2.0 * orbitals @ orbitals.T


@pytest.fixture(scope="module")
def nitrogen():
    """Return N2 with its RHF ground state and a converged state 0.73 Hartree above it.

    The default start reaches the upper state today. Both states come from sorting, so a better
    start does not break the tests.
    """

    system = MolecularSystem.from_positions(["N", "N"], [[0, 0, 0], [0, 0, 2.07]], unit="bohr")
    basis = load_basis(system, "sto-3g")
    integrals = build_ri_integrals(system, basis)
    first = run_rhf(integrals)
    second = run_rhf(integrals, initial_density=_swap_frontier_orbitals(first))
    ground, saddle = sorted((first, second), key=lambda scf: scf.total_energy)
    assert ground.converged and saddle.converged
    assert saddle.total_energy - ground.total_energy == pytest.approx(0.73270, abs=1e-4)
    return system, basis, integrals, ground, saddle


@pytest.mark.parametrize(
    ("spin_state", "lowest"), [("singlet", -0.38883369), ("triplet", -0.45727641)]
)
def test_cis_refuses_a_converged_saddle_point(nitrogen, spin_state: str, lowest: float) -> None:
    """A converged RHF is refused by its negative root, and the ground state passes."""

    _, _, integrals, ground, saddle = nitrogen
    options = {"n_roots": 3, "spin_state": spin_state}
    with pytest.raises(UnstableReferenceError, match=_REFUSED.format("RHF")) as caught:
        run_ri_cis(saddle, integrals, **options)
    for hint in (f"{lowest:.6g}", "analyze_rhf_stability", "allow_unstable_reference=True"):
        assert hint in str(caught.value)

    shown = run_ri_cis(saddle, integrals, allow_unstable_reference=True, **options)
    assert shown.converged
    assert shown.reference_stable_in_subspace is False
    assert shown.excitation_energies[0] == pytest.approx(lowest, abs=1e-7)

    stable = run_ri_cis(ground, integrals, **options)
    assert stable.reference_stable_in_subspace is True
    assert stable.excitation_energies[0] > 0.2
    with pytest.raises(ValueError, match="allow_unstable_reference must be a bool"):
        run_ri_cis(ground, integrals, allow_unstable_reference=1, **options)


def test_corrections_and_couplings_have_no_way_around_the_refusal(nitrogen) -> None:
    """CIS(D) and spin-orbit coupling refuse the saddle point also for supplied states."""

    system, basis, integrals, ground, saddle = nitrogen
    shown, stable = (
        run_ri_cis(scf, integrals, n_roots=4, allow_unstable_reference=True)
        for scf in (saddle, ground)
    )
    for supplied in (None, shown):
        with pytest.raises(ValueError, match=_REFUSED.format("RHF")) as caught:
            run_ri_cis_d(saddle, integrals, n_roots=1, cis_result=supplied)
        assert "allow_unstable_reference" not in str(caught.value)
    assert run_ri_cis_d(ground, integrals, n_roots=1, cis_result=stable).converged

    shown, stable = (
        run_ri_cis(
            scf, integrals, n_roots=6, spin_state="triplet", allow_unstable_reference=True
        )
        for scf in (saddle, ground)
    )
    # A state above the reference does not help while others lie below it.
    above = int(np.argmax(shown.excitation_energies > 0.05))
    assert above > 0
    with pytest.raises(ValueError, match=_REFUSED.format("RHF")):
        compute_excited_soc(
            system,
            basis,
            saddle,
            None,
            shown.amplitudes[above],
            excitation_energies=shown.excitation_energies,
        )
    states = (system, basis, ground, None, stable.amplitudes[0])
    checked = compute_excited_soc(*states, excitation_energies=stable.excitation_energies)
    assert checked == compute_excited_soc(*states)
    for bad in ([], [np.nan], [[0.3]]):
        with pytest.raises(ValueError, match="excitation_energies must"):
            compute_excited_soc(*states, excitation_energies=bad)


def test_adc2_refuses_an_unstable_reference_without_an_override(nitrogen, monkeypatch) -> None:
    """RI-ADC(2) and RI-UADC(2) check the reference before their second-order roots."""

    _, _, integrals, ground, saddle = nitrogen
    for spin_state in ("singlet", "triplet"):
        with pytest.raises(UnstableReferenceError, match=_REFUSED.format("RHF")) as caught:
            run_ri_adc2(saddle, integrals, n_roots=2, spin_state=spin_state)
        assert "allow_unstable_reference" not in str(caught.value)
    assert np.all(run_ri_adc2(ground, integrals, n_roots=2).excitation_energies > 0.2)

    # Li with its valence electron in 2p. The default start reaches this state today.
    lithium = MolecularSystem.from_positions(["Li"], [[0, 0, 0]], spin=1)
    open_integrals = build_ri_integrals(lithium, "sto-3g", aux_basis="def2-svp-jkfit")
    first = run_uhf(open_integrals, spin=1)
    alpha, beta = first.mo_coefficients_alpha[:, [0, 2]], first.mo_coefficients_beta[:, :1]
    second = run_uhf(open_integrals, spin=1, initial_density=(alpha @ alpha.T, beta @ beta.T))
    stable, excited = sorted((first, second), key=lambda scf: scf.total_energy)
    assert excited.converged
    assert excited.total_energy > stable.total_energy + 0.05
    with pytest.raises(UnstableReferenceError, match=_REFUSED.format("UHF")):
        run_ri_uadc2(excited, open_integrals, n_roots=2)
    assert np.all(run_ri_uadc2(stable, open_integrals, n_roots=2).excitation_energies > 0.05)

    # A stable reference can still have a second-order root below the MP2 ground state.
    solve = excited_module._solve_folded_adc2_roots

    def lowered(*args, **kwargs):
        roots, *rest = solve(*args, **kwargs)
        return roots - roots[0] - 0.01, *rest

    monkeypatch.setattr(excited_module, "_solve_folded_adc2_roots", lowered)
    with pytest.raises(UnstableReferenceError, match="at or below the MP2 ground state"):
        run_ri_adc2(ground, integrals, n_roots=2)
    with pytest.raises(UnstableReferenceError, match="at or below the UMP2 ground state"):
        run_ri_uadc2(stable, open_integrals, n_roots=2)


def test_a_reference_without_roots_is_not_stable() -> None:
    """An empty list of roots proves nothing."""

    assert is_reference_stable(np.array([])) is False
    for check, labels in (
        (require_stable_reference, ("RI-CIS", "RHF")),
        (require_roots_above_mp2, ("RI-ADC(2)", "MP2")),
    ):
        with pytest.raises(ValueError, match="has no excitation energy") as caught:
            check(np.array([]), *labels)
        assert not isinstance(caught.value, UnstableReferenceError)


def test_tda_refuses_the_saddle_point(nitrogen) -> None:
    """RI-TDA with exact exchange refuses the same state with the same root."""

    system, basis, integrals, ground, _ = nitrogen
    grid = build_molecular_grid(system, level="coarse", n_radial=12, angular_degree=7)
    # Starting from the RHF ground state keeps the choice of state independent of the default.
    density = 2.0 * ground.mo_coefficients[:, :7] @ ground.mo_coefficients[:, :7].T
    stable = run_rks(integrals, basis, grid, functional="hf", initial_density=density)
    saddle = run_rks(
        integrals,
        basis,
        grid,
        functional="hf",
        initial_density=_swap_frontier_orbitals(stable),
    )
    assert saddle.total_energy > stable.total_energy + 0.7
    options = {"system": system, "basis": basis, "grid": grid, "n_roots": 2}
    with pytest.raises(ValueError, match=_REFUSED.format("RKS")):
        run_ri_tda(saddle, integrals, **options)
    shown = run_ri_tda(saddle, integrals, allow_unstable_reference=True, **options)
    assert shown.reference_stable_in_subspace is False
    assert shown.excitation_energies[0] == pytest.approx(-0.38883369, abs=1e-6)
    assert run_ri_tda(stable, integrals, **options).reference_stable_in_subspace is True


def test_open_shell_solvers_refuse_an_unstable_reference() -> None:
    """RI-UTDA and RI-ROCIS refuse a symmetric diradical and an excited open shell."""

    hydrogen = MolecularSystem.from_positions(
        ["H", "H"], [[0, 0, 0], [0, 0, 2.0]], unit="angstrom"
    )
    basis = load_basis(hydrogen, "sto-3g")
    integrals = build_ri_integrals(hydrogen, basis)
    grid = build_molecular_grid(hydrogen, level="coarse", n_radial=12, angular_degree=7)
    closed = run_uks(integrals, basis, grid, spin=0, functional="hf")
    assert closed.s_squared < 1e-10  # The spin-symmetric state, which a triplet undercuts.
    options = {"system": hydrogen, "basis": basis, "grid": grid, "n_roots": 1}
    with pytest.raises(ValueError, match=_REFUSED.format("UKS")):
        run_ri_utda(closed, integrals, **options)
    shown = run_ri_utda(closed, integrals, allow_unstable_reference=True, **options)
    assert shown.reference_stable_in_subspace is False
    assert shown.excitation_energies[0] < -0.01

    # One electron in a p shell. The two other orientations of the hole have the same energy.
    fluorine = MolecularSystem.from_positions(["F"], [[0, 0, 0]], spin=1)
    integrals = build_ri_integrals(fluorine, "sto-3g", aux_basis="def2-svp-jkfit")
    rohf = run_rohf(integrals, spin=1)
    with pytest.raises(ValueError, match="spatially degenerate"):
        run_ri_rocis(rohf, integrals, n_roots=1)
    shown = run_ri_rocis(rohf, integrals, n_roots=1, allow_unstable_reference=True)
    assert shown.reference_stable_in_subspace is False
    assert abs(shown.excitation_energies[0]) < 1e-10


@pytest.mark.parametrize("method", ["cis", "tda"])
def test_gradients_and_force_terms_refuse_a_state_below_the_reference(method: str) -> None:
    """T1 of stretched H2 lies below the RHF state, whatever start the SCF uses."""

    options = {"functional": "hf", "grid_level": "coarse"} if method == "tda" else {}
    term_type = TDAForceTerm if method == "tda" else CISForceTerm
    gradient = run_ri_tda_gradient if method == "tda" else run_ri_cis_gradient
    label = "RKS" if method == "tda" else "RHF"
    options |= {"spin_state": "triplet"}
    stretched = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    system = MolecularSystem.from_positions(["H", "H"], stretched, unit="angstrom")

    term = term_type(["H", "H"], "def2-svp", **options)
    assert term.allow_unstable_reference is False
    positions = mx.array(stretched, dtype=mx.float64)
    for call in (term.energy_forces, term.energy_forces_with_mm):
        with pytest.raises(ValueError, match=_REFUSED.format(label)):
            call(positions)
    assert term.last_result is None
    with pytest.raises(ValueError, match=_REFUSED.format(label)):
        gradient(system, "def2-svp", **options)

    shown = gradient(system, "def2-svp", allow_unstable_reference=True, **options)
    assert shown.excitation_energy == pytest.approx(-0.0575733, abs=1e-6)
    allowed = term_type(["H", "H"], "def2-svp", allow_unstable_reference=True, **options)
    _, forces = allowed.energy_forces(positions)
    np.testing.assert_allclose(np.asarray(forces), shown.forces * allowed._force_scale, atol=1e-6)

    embedded = ElectrostaticQMMMForceTerm(term, [0, 1], [2], [0.1], atom_count=3)
    with pytest.raises(UnstableReferenceError, match=_REFUSED.format(label)):
        embedded.energy_forces(np.vstack([stretched, [[0.0, 5.0, 0.0]]]))

    # The same term works at the bond length of the molecule.
    term.energy_forces(mx.array(stretched * 0.37, dtype=mx.float64))
    assert term.last_result.excitation_energy > 0.2


def test_supplied_roots_are_checked_by_the_gradients() -> None:
    """A supplied CIS or TDA result with a lower state is refused before it is used."""

    system = MolecularSystem.from_positions(
        ["H", "H"], [[0, 0, 0], [0, 0, 2.0]], unit="angstrom"
    )
    basis = load_basis(system, "def2-svp")
    integrals = build_ri_integrals(system, basis)
    rhf = run_rhf(integrals)
    cis = run_ri_cis(
        rhf, integrals, n_roots=3, spin_state="triplet", tol=1e-10, allow_unstable_reference=True
    )
    options = {"rhf_result": rhf, "integrals": integrals, "spin_state": "triplet"}
    # The second state is positive. The first one still makes the reference unsuitable.
    assert cis.excitation_energies[1] > 0.1
    for state_index in (1, 2):
        with pytest.raises(ValueError, match="RI-CIS gradient found a state at or below"):
            run_ri_cis_gradient(
                system, basis, cis_result=cis, state_index=state_index, **options
            )
        run_ri_cis_gradient(
            system,
            basis,
            cis_result=cis,
            state_index=state_index,
            allow_unstable_reference=True,
            **options,
        )
    assert replace(cis, excitation_energies=np.array([0.1, 0.2, 0.3])).reference_stable_in_subspace


def test_supplied_tda_roots_are_checked_by_the_gradient() -> None:
    """A supplied TDA result with a lower state is refused before it is used."""

    system = MolecularSystem.from_positions(
        ["H", "H"], [[0, 0, 0], [0, 0, 2.0]], unit="angstrom"
    )
    basis = load_basis(system, "def2-svp")
    integrals = build_ri_integrals(system, basis)
    grid = build_molecular_grid(system, level="coarse")
    rks = run_rks(integrals, basis, grid, functional="hf")
    options = {"grid": grid, "spin_state": "triplet"}
    tda = run_ri_tda(
        rks,
        integrals,
        system=system,
        basis=basis,
        n_roots=3,
        tol=1e-10,
        allow_unstable_reference=True,
        **options,
    )
    assert tda.excitation_energies[0] < 0.0 < tda.excitation_energies[1]
    options |= {"rks_result": rks, "integrals": integrals, "tda_result": tda, "functional": "hf"}
    for state_index in (1, 2):
        with pytest.raises(UnstableReferenceError, match="RI-TDA gradient found a state at"):
            run_ri_tda_gradient(system, basis, state_index=state_index, **options)
        run_ri_tda_gradient(
            system, basis, state_index=state_index, allow_unstable_reference=True, **options
        )


@pytest.mark.parametrize(
    ("method", "force_tolerance"),
    [("steepest_descent", 20.0), ("conjugate-gradient", 1.0), ("l-bfgs", 1.0)],
)
def test_excited_state_optimization_steps_back_from_a_refused_geometry(
    method: str, force_tolerance: float
) -> None:
    """Formaldehyde reaches its S1 minimum although a trial step stretches C=O too far."""

    start = np.array(
        [[0.0, 0.0, 0.0], [0.12, 0.0, 1.2167], [0.0, 0.92, -0.58], [0.0, -0.92, -0.58]]
    )
    refused = []

    class CountingTerm(CISForceTerm):
        def energy_forces(self, positions, cell=None, pairs=None):
            try:
                return super().energy_forces(positions, cell, pairs)
            except UnstableReferenceError:
                refused.append(np.asarray(positions))
                raise

    term = CountingTerm(["C", "O", "H", "H"], "sto-3g")
    assert term.energy_unit == "kJ/mol"
    relaxed = minimize_energy(
        start, term, method=method, force_tolerance=force_tolerance
    )
    assert refused
    assert relaxed.converged
    energy = float(np.asarray(relaxed.energy)) / 2625.4996394799
    assert energy == pytest.approx(-112.215145, abs=1e-3 if method == "steepest_descent" else 2e-6)

    # The same geometry is an error as the starting point.
    with pytest.raises(UnstableReferenceError):
        minimize_energy(refused[0], CISForceTerm(["C", "O", "H", "H"], "sto-3g"), method=method)
