"""Two-field RI-TDA comparisons with PBE0 and CAM-B3LYP through the shared entry points."""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass, replace

import numpy as np
import pytest

import mlx_atomistic.qc.embedding_comparison as comparison_module
import mlx_atomistic.qc.integrals as integrals_module
import mlx_atomistic.qc.mol_ks as mol_ks_module
import mlx_atomistic.qc.mol_tddft as mol_tddft_module
from mlx_atomistic import qc
from mlx_atomistic.qc._ks_identity import KSModel

HARTREE_TO_EV = 27.211386245988
AUX_BASIS = "def2-svp-jkfit"
CAM = "cam-b3lyp"

# Accepted differences, chosen before any result was known.
SHIFT_TOL_EV = 1e-9
FINITE_DIFFERENCE_TOL_EV_BOHR = 5e-7
# A mistake in the method has to move a result by at least this much to count as detected.
DETECTED_EV = 1e-3


@dataclass(frozen=True)
class Case:
    """A molecule without symmetry between two charge selections."""

    symbols: tuple[str, ...]
    positions: np.ndarray
    near: qc.EmbeddingShell
    far: qc.EmbeddingShell

    def frame(self, displacement=0.0, basis="sto-3g"):
        system = qc.MolecularSystem.from_positions(self.symbols, self.positions + displacement)
        grid = qc.build_molecular_grid(system, level="coarse", n_radial=15, angular_degree=7)
        return system, qc.load_basis(system, basis, spherical=True), grid


@pytest.fixture(scope="module")
def formaldehyde() -> Case:
    positions = np.array(
        [[0.00, 0.00, 0.00], [0.04, -0.03, 2.28], [0.12, 1.79, -1.08], [-0.18, -1.74, -1.14]]
    )
    pool = qc.PointChargeField(
        [[0.25, 3.10, 0.60], [-0.30, -3.15, 0.50], [0.10, -0.10, 5.95], [-0.15, 0.12, -3.85]],
        [0.20, -0.10, 0.95, -0.85],
    )
    near, far = (
        qc.select_embedding_shell(pool, positions[:2], (1, 1, 2, 2), cutoff_bohr=cutoff)
        for cutoff in (3.3, 4.2)
    )
    return Case(("C", "O", "H", "H"), positions, near, far)


OPTIONS = dict(n_roots=4, n_frozen=2, aux_basis=AUX_BASIS)
LABELS = dict(reference_label="near", target_label="far")


def _compare(case: Case, functional: str, *, basis="sto-3g", swap=False, **options):
    system, orbital, grid = case.frame(basis=basis)
    shells = (case.far, case.near) if swap else (case.near, case.far)
    return qc.compare_tda_embeddings(
        system, orbital, *shells, functional=functional, grid=grid, **LABELS, **OPTIONS | options
    )


def _fresh_solve(system, orbital, grid, shell, functional, *, is_tight=True, roots=4, frozen=2):
    """Solve one field from its own integrals, without the code under test."""
    integrals = qc.build_ri_integrals(
        system, orbital, aux_basis=AUX_BASIS, point_charges=shell.field, eri_backend="cpu"
    )
    spec = qc.resolve_functional(functional)
    tensor = None
    if spec.lr_exchange_beta:
        auxiliary = qc.load_basis(system, AUX_BASIS)
        tensor = qc.build_ri_b_lr_tensor(orbital, auxiliary, spec.range_sep_omega_bohr_inv)
    tight = dict(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10) if is_tight else {}
    config = qc.RKSConfig(functional=functional, grid_level=grid.level, backend="cpu", **tight)
    state = qc.run_rks(integrals, orbital, grid, b_tensor_lr=tensor, config=config)
    excited = qc.run_ri_tda(
        state,
        integrals,
        system=system,
        basis=orbital,
        aux_basis=AUX_BASIS,
        grid=grid,
        n_roots=roots,
        n_frozen=frozen,
        tol=1e-10 if is_tight else 1e-7,
    )
    assert state.converged and excited.converged
    return excited.excitation_energies_ev


def _fresh_shift(case: Case, functional: str, displacement=0.0, **options) -> float:
    frame = case.frame(displacement)
    near, far = (
        _fresh_solve(*frame, shell, functional, **options) for shell in (case.near, case.far)
    )
    return float(far[0] - near[0])


def _gradient(case: Case, functional: str, *, swap=False, **options):
    system, orbital, grid = case.frame()
    shells = (case.far, case.near) if swap else (case.near, case.far)
    return qc.compute_tda_embedding_shift_gradient(
        system,
        orbital,
        *shells,
        functional=functional,
        grid=grid,
        **LABELS,
        **OPTIONS | options,
    )


@pytest.mark.parametrize("functional", ["pbe0", CAM])
def test_shift_matches_fresh_solves_and_reverses_with_the_fields(formaldehyde, functional):
    result = _compare(formaldehyde, functional)
    assert result.reference_state_index == result.matched_target_state_index == 1
    assert result.physical_overlap > 0.97
    assert result.excitation_energy_shift_ev == pytest.approx(
        _fresh_shift(formaldehyde, functional, is_tight=False), abs=SHIFT_TOL_EV
    )
    reverse = _compare(formaldehyde, functional, swap=True)
    assert reverse.excitation_energy_shift_ev == pytest.approx(
        -result.excitation_energy_shift_ev, abs=SHIFT_TOL_EV
    )

    # Every way to name the auxiliary basis leads to the same fitting functions.
    auxiliary = qc.load_basis(formaldehyde.frame()[0], AUX_BASIS)
    for choice in (None, auxiliary):
        same = _compare(formaldehyde, functional, aux_basis=choice)
        assert same.excitation_energy_shift_ev == result.excitation_energy_shift_ev

    # Both fields carry one method, grid, density floor, spin and set of frozen orbitals.
    method = qc.resolve_functional(functional)
    models = [
        model
        for state, excited in (
            (result.reference_rks, result.reference_tda),
            (result.target_rks, result.target_tda),
        )
        for model in (state.ks_model, excited.scf_model, excited.response_model)
    ]
    assert all(model.functional == method for model in models)
    assert all(model.differences_from(models[0]) == [] for model in models)
    for excited in (result.reference_tda, result.target_tda):
        assert (excited.spin_state, excited.n_frozen, excited.functional) == (
            "singlet",
            2,
            functional,
        )


def test_cam_b3lyp_shift_gradient_is_the_derivative_of_the_shift(formaldehyde):
    case = formaldehyde
    result = _gradient(case, CAM)
    gradient = result.excitation_shift_gradient_ev_bohr
    assert result.comparison.excitation_energy_shift_ev == pytest.approx(
        _fresh_shift(case, CAM), abs=SHIFT_TOL_EV
    )

    direction = np.array(
        [[0.18, -0.12, -0.62], [-0.15, 0.14, 0.65], [-0.02, 0.19, -0.02], [-0.01, -0.21, -0.01]]
    )
    direction /= np.linalg.norm(direction)
    step = 1e-4
    plus, minus = (_fresh_shift(case, CAM, sign * step * direction) for sign in (1, -1))
    measured = (plus - minus) / (2 * step)
    analytical = float(np.sum(gradient * direction))
    assert analytical == pytest.approx(measured, abs=FINITE_DIFFERENCE_TOL_EV_BOHR)

    # Each field alone, where the gradient builds its own integrals and long-range tensor.
    system, orbital, grid = case.frame()
    alone = [
        qc.run_ri_tda_gradient(
            system,
            orbital,
            functional=CAM,
            n_frozen=2,
            aux_basis=AUX_BASIS,
            grid=grid,
            point_charges=shell.field,
            backend="cpu",
            grid_backend="cpu",
        ).tda_excitation_gradient
        for shell in (case.near, case.far)
    ]
    np.testing.assert_allclose(
        gradient, (alone[1] - alone[0]) * HARTREE_TO_EV, rtol=0.0, atol=SHIFT_TOL_EV
    )
    np.testing.assert_allclose(
        _gradient(case, CAM, swap=True).excitation_shift_gradient_ev_bohr,
        -gradient,
        rtol=0.0,
        atol=SHIFT_TOL_EV,
    )

    # The difference above would expose another method, another root or a reversed sign.
    wrong_method = _gradient(case, "pbe0")
    wrong_root = _gradient(case, CAM, state_index=2, min_overlap=0.5)
    assert wrong_root.comparison.reference_state_index == 2
    for wrong in (
        wrong_method.excitation_shift_gradient_ev_bohr,
        wrong_root.excitation_shift_gradient_ev_bohr,
        -gradient,
    ):
        assert abs(float(np.sum(wrong * direction)) - measured) > DETECTED_EV


def test_a_wrong_method_or_long_range_tensor_changes_the_shift(formaldehyde, monkeypatch):
    expected = _fresh_shift(formaldehyde, CAM, is_tight=False)
    pbe0 = _compare(formaldehyde, "pbe0").excitation_energy_shift_ev
    assert abs(pbe0 - expected) > DETECTED_EV

    build = qc.build_ri_b_lr_tensor
    for wrong in (
        lambda orbital, auxiliary, omega: np.zeros_like(build(orbital, auxiliary, omega)),
        lambda orbital, auxiliary, omega: build(orbital, auxiliary, 0.5 * omega),
    ):
        monkeypatch.setattr(comparison_module, "build_ri_b_lr_tensor", wrong)
        shift = _compare(formaldehyde, CAM, min_overlap=0.5).excitation_energy_shift_ev
        assert abs(shift - expected) > DETECTED_EV


@pytest.mark.parametrize(("functional", "long_range_builds"), [("pbe0", 0), (CAM, 1)])
def test_both_fields_share_one_build_of_each_tensor(
    formaldehyde, monkeypatch, functional, long_range_builds
):
    counts = {"vacuum": 0, "long_range": 0, "rechecked": 0}

    def count(module, name, key):
        original = getattr(module, name)

        def counted(*args, **kwargs):
            counts[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    count(integrals_module, "_compute_eri_3c_with_info", "vacuum")
    # Each long-range build, here or in the solver, computes this metric once. The solver
    # computes it again only to check a tensor of unknown origin.
    count(mol_ks_module, "compute_eri_2c_lr", "long_range")
    count(mol_tddft_module, "compute_eri_2c_lr", "rechecked")

    _compare(formaldehyde, functional)
    assert counts == {"vacuum": 1, "long_range": long_range_builds, "rechecked": 0}

    supplied = []
    gradient = comparison_module.run_ri_tda_gradient

    def record(*args, **kwargs):
        supplied.append(kwargs["b_tensor_lr"])
        return gradient(*args, **kwargs)

    monkeypatch.setattr(comparison_module, "run_ri_tda_gradient", record)
    counts.update(vacuum=0, long_range=0)
    _gradient(formaldehyde, functional)
    assert counts == {"vacuum": 1, "long_range": long_range_builds, "rechecked": 0}
    assert supplied[0] is supplied[1]
    assert (supplied[0] is None) == (functional == "pbe0")


@pytest.fixture(scope="module")
def fluoride_fields():
    """Hydrogen fluoride in fields that leave its lowest pair of states degenerate or nearly so."""
    system = qc.MolecularSystem.from_positions(("F", "H"), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.733]])
    orbital = qc.load_basis(system, "sto-3g")
    grid = qc.build_molecular_grid(system, level="coarse", n_radial=15, angular_degree=7)
    axial = [[0.0, 0.0, -3.5]]
    pool = qc.PointChargeField([*axial, [9.0, 0.0, 0.0], [-9.0, 0.0, 0.0]], [0.25, 0.3, 0.3])
    weak, split = (
        qc.select_embedding_shell(pool, [[0.0, 0.0, 0.0]], (1, 2, 2), cutoff_bohr=cutoff)
        for cutoff in (4.0, 10.0)
    )
    return system, orbital, grid, weak, split


def test_cam_b3lyp_keeps_the_guards_for_degenerate_and_close_states(fluoride_fields):
    system, orbital, grid, axial, split = fluoride_fields
    options = dict(functional=CAM, grid=grid, aux_basis=AUX_BASIS, n_roots=4, **LABELS)
    pair = qc.compare_tda_embedding_subspace(
        system, orbital, axial, split, reference_state_indices=(1, 2), **options
    )
    assert pair.matched_target_state_indices == (1, 2)
    assert pair.physical_singular_values[-1] > 0.99
    first, second = (
        _fresh_solve(system, orbital, grid, shell, CAM, is_tight=False, frozen=0)[:2]
        for shell in (axial, split)
    )
    assert pair.centroid_energy_shift_ev == pytest.approx(
        float(np.mean(second) - np.mean(first)), abs=SHIFT_TOL_EV
    )
    for solve in (qc.compare_tda_embeddings, qc.compute_tda_embedding_shift_gradient):
        with pytest.raises(qc.StateTrackingError, match="degenerate"):
            solve(system, orbital, axial, split, **options)
    with pytest.raises(qc.StateTrackingError, match="truncated root window"):
        qc.compare_tda_embedding_subspace(
            system,
            orbital,
            axial,
            split,
            reference_state_indices=(1, 2),
            **options | {"n_roots": 2},
        )


def test_a_close_state_gets_its_gradient_without_the_shared_long_range_tensor():
    system = qc.MolecularSystem.from_positions(("F", "H"), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.733]])
    orbital = qc.load_basis(system, "sto-3g")
    grid = qc.build_molecular_grid(system, level="coarse", n_radial=15, angular_degree=7)
    # Charges on the x axis split the lowest pair of states a little in both fields.
    pool = qc.PointChargeField(
        [[9.0, 0.0, 0.0], [-9.0, 0.0, 0.0], [0.0, 0.0, -14.0]], [0.3, 0.3, 0.25]
    )
    shells = [
        qc.select_embedding_shell(pool, [[0.0, 0.0, 0.0]], (1, 1, 2), cutoff_bohr=cutoff)
        for cutoff in (10.0, 15.0)
    ]
    # The long-range metric of these diffuse functions has full rank. The gradient then has no
    # integrals to verify a supplied tensor with.
    fitting = qc.load_basis(system, AUX_BASIS)
    kept = tuple(shell for shell in fitting.shells if shell.exponents.max() < 2.0)
    auxiliary = qc.BasisSet(
        name="diffuse part",
        role="jkfit",
        spherical=True,
        shells=kept,
        n_ao=sum(shell.n_functions for shell in kept),
        max_l=max(shell.angular_momentum for shell in kept),
    )
    shared = dict(functional=CAM, grid=grid, aux_basis=auxiliary, n_roots=4)
    result = qc.compute_tda_embedding_shift_gradient(system, orbital, *shells, **LABELS, **shared)
    pair = result.comparison
    for excited in (pair.reference_tda, pair.target_tda):
        gap = float(np.diff(excited.excitation_energies[:2])[0])
        assert 1e-6 < gap < 1e-3

    omega = qc.resolve_functional(CAM).range_sep_omega_bohr_inv
    tensor = qc.build_ri_b_lr_tensor(orbital, auxiliary, omega)
    assert tensor.shape[0] == auxiliary.n_ao
    alone = []
    for shell in shells:
        options = shared | dict(point_charges=shell.field, backend="cpu", grid_backend="cpu")
        alone.append(qc.run_ri_tda_gradient(system, orbital, **options).tda_excitation_gradient)
        with pytest.raises(ValueError, match="Omit b_tensor_lr"):
            qc.run_ri_tda_gradient(system, orbital, b_tensor_lr=tensor, **options)
    np.testing.assert_allclose(
        result.excitation_shift_gradient_ev_bohr,
        (alone[1] - alone[0]) * HARTREE_TO_EV,
        rtol=0.0,
        atol=SHIFT_TOL_EV,
    )


def test_unsupported_methods_are_refused_before_any_integral(formaldehyde, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("an unsupported method reached the integrals")

    monkeypatch.setattr(comparison_module, "build_molecular_grid", unexpected)
    monkeypatch.setattr(comparison_module, "build_ri_integrals", unexpected)
    cam, pbe0 = qc.resolve_functional(CAM), qc.resolve_functional("pbe0")
    unsupported = (
        "b3lyp",
        "pbe",
        "hf",
        replace(cam, range_sep_omega_bohr_inv=0.3),
        replace(cam, lr_exchange_beta=0.0),
        replace(pbe0, hf_exchange_alpha=0.3),
        replace(cam, name="pbe0"),
        None,
    )
    for solve, indices in (
        (qc.compare_tda_embeddings, {}),
        (qc.compute_tda_embedding_shift_gradient, {}),
        (qc.compare_tda_embedding_subspace, {"reference_state_indices": (1,)}),
    ):
        for functional in unsupported:
            with pytest.raises(ValueError, match="functional|two-field TDA comparison supports"):
                solve(
                    None,
                    "sto-3g",
                    formaldehyde.near,
                    formaldehyde.far,
                    functional=functional,
                    **LABELS,
                    **indices,
                )


PBE0_NAMES = {
    "compare_pbe0_tda_embeddings": "compare_tda_embeddings",
    "compare_pbe0_tda_embedding_subspace": "compare_tda_embedding_subspace",
    "compute_pbe0_tda_embedding_shift_gradient": "compute_tda_embedding_shift_gradient",
    "compare_pbe0_tda_embedding_bases": "compare_tda_embedding_bases",
}


@pytest.mark.parametrize(("old", "new"), PBE0_NAMES.items())
def test_pbe0_names_have_the_same_options_without_a_choice_of_method(old, new):
    old_options = dict(inspect.signature(getattr(qc, old)).parameters)
    new_options = dict(inspect.signature(getattr(qc, new)).parameters)
    functional = new_options.pop("functional", None)
    assert old_options == new_options and "functional" not in old_options
    if functional is not None:
        assert functional.kind is inspect.Parameter.KEYWORD_ONLY
        assert functional.default is inspect.Parameter.empty


def test_pbe0_names_give_the_shared_pbe0_values(formaldehyde):
    system, orbital, grid = formaldehyde.frame()
    shared = dict(grid=grid, **LABELS, **OPTIONS)
    arguments = system, orbital, formaldehyde.near, formaldehyde.far
    old = qc.compare_pbe0_tda_embeddings(*arguments, **shared)
    new = qc.compare_tda_embeddings(*arguments, functional="PBE0", **shared)
    assert old.excitation_energy_shift_ev == new.excitation_energy_shift_ev
    assert old.physical_overlap == new.physical_overlap
    assert old.reference_rks == new.reference_rks and old.target_rks == new.target_rks

    old = qc.compare_pbe0_tda_embedding_subspace(*arguments, reference_state_indices=(2,), **shared)
    new = qc.compare_tda_embedding_subspace(
        *arguments, functional="pbe0", reference_state_indices=(2,), **shared
    )
    assert old.centroid_energy_shift_ev == new.centroid_energy_shift_ev

    old = qc.compute_pbe0_tda_embedding_shift_gradient(*arguments, **shared)
    new = qc.compute_tda_embedding_shift_gradient(*arguments, functional="pbe0", **shared)
    np.testing.assert_array_equal(
        old.excitation_shift_gradient_ev_bohr, new.excitation_shift_gradient_ev_bohr
    )


def _with_model(result, functional):
    """Relabel all solves of a result, as an edited or foreign result would appear."""

    def relabel(model: KSModel) -> KSModel:
        return replace(model, functional=functional)

    changes = {}
    for side in ("reference", "target"):
        state, excited = getattr(result, f"{side}_rks"), getattr(result, f"{side}_tda")
        changes[f"{side}_rks"] = replace(
            state, functional=functional.name, ks_model=relabel(state.ks_model)
        )
        changes[f"{side}_tda"] = replace(
            excited,
            functional=functional.name,
            scf_model=relabel(excited.scf_model),
            response_model=relabel(excited.response_model),
        )
    return replace(result, **changes)


def test_a_basis_comparison_needs_one_supported_method_at_every_corner(formaldehyde):
    names = "sto-3g", "6-31g*"
    bases = [formaldehyde.frame(basis=name)[1] for name in names]
    results = {
        functional: [_compare(formaldehyde, functional, basis=name) for name in names]
        for functional in ("pbe0", CAM)
    }

    def compare(first, second, function=qc.compare_tda_embedding_bases):
        return function(first, bases[0], second, bases[1], min_overlap=0.5)

    for small, large in results.values():
        found = compare(small, large)
        assert found.shift_difference_ev == pytest.approx(
            large.excitation_energy_shift_ev - small.excitation_energy_shift_ev, abs=1e-12
        )
    strict = compare(*results["pbe0"], function=qc.compare_pbe0_tda_embedding_bases)
    assert strict == compare(*results["pbe0"])

    with pytest.raises(ValueError, match="must be a converged PBE0 TDA solve"):
        compare(*results[CAM], function=qc.compare_pbe0_tda_embedding_bases)
    for first, second in (("pbe0", CAM), (CAM, "pbe0")):
        with pytest.raises(ValueError, match=f"must be a converged {first.upper()} TDA solve"):
            compare(results[first][0], results[second][1])

    small, large = results[CAM]
    other = results["pbe0"][1].target_tda
    shift = other.excitation_energies_ev[0] - large.reference_excitation_energy_ev
    mixed_fields = replace(large, target_tda=other, excitation_energy_shift_ev=float(shift))
    with pytest.raises(ValueError, match=r"target_result\.target must be a converged CAM-B3LYP"):
        compare(small, mixed_fields)
    with pytest.raises(ValueError, match="does not match .*ks_model"):
        mislabeled = replace(small.reference_rks, functional="pbe0")
        tda = replace(small.reference_tda, functional="pbe0")
        compare(replace(small, reference_rks=mislabeled, reference_tda=tda), large)
    for functional, message in (
        (
            replace(qc.resolve_functional(CAM), range_sep_omega_bohr_inv=0.3),
            "canonical 'cam-b3lyp'",
        ),
        (qc.resolve_functional("b3lyp"), "two-field TDA comparison supports"),
    ):
        with pytest.raises(ValueError, match=message):
            compare(*(_with_model(result, functional) for result in (small, large)))


@pytest.mark.reference
@pytest.mark.parametrize(("functional", "libxc_name"), [("pbe0", "pbe0"), (CAM, "camb3lyp")])
def test_shift_agrees_with_an_independent_program(
    formaldehyde, monkeypatch, functional, libxc_name
):
    pytest.importorskip("pyscf")
    dft, gto, qmmm, scf, tdscf = (
        importlib.import_module(f"pyscf.{name}") for name in ("dft", "gto", "qmmm", "scf", "tdscf")
    )
    monkeypatch.setattr(scf.hf, "MUTE_CHKFILE", True)
    grid = formaldehyde.frame()[2]
    atoms = list(zip(formaldehyde.symbols, formaldehyde.positions.tolist(), strict=True))
    molecule = gto.M(atom=atoms, basis="sto-3g", unit="Bohr", verbose=0)

    def lowest_excitation_ev(shell):
        state = dft.RKS(molecule, xc=libxc_name).density_fit(auxbasis=AUX_BASIS)
        field = np.array(shell.field.coords_bohr), np.array(shell.field.charges)
        state = qmmm.mm_charge(state, *field, unit="Bohr")
        state.grids.coords, state.grids.weights = np.array(grid.coords_bohr), np.array(grid.weights)
        state.conv_tol, state.conv_tol_grad = 1e-12, 1e-9
        state.kernel()
        excited = tdscf.TDA(state, frozen=2)
        excited.nstates, excited.conv_tol = 4, 1e-10
        excited.kernel()
        assert state.converged and excited.converged[0]
        return excited.e[0] * HARTREE_TO_EV

    expected = lowest_excitation_ev(formaldehyde.far) - lowest_excitation_ev(formaldehyde.near)
    native = _gradient(formaldehyde, functional).comparison
    assert native.excitation_energy_shift_ev == pytest.approx(expected, abs=1e-7)
