"""Semilocal terms of the molecular functionals: declared inputs, values, and refusals."""

from __future__ import annotations

from dataclasses import astuple, fields, replace

import numpy as np
import pytest

import mlx_atomistic.qc.mol_xc as mol_xc
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, run_rks
from mlx_atomistic.qc.mol_tddft import run_ri_tda
from mlx_atomistic.qc.mol_xc import (
    FunctionalSpec,
    build_vxc_matrix,
    build_vxc_matrix_uks,
    eval_xc_rks,
    eval_xc_uks,
    resolve_functional,
)
from mlx_atomistic.qc.molecule import MolecularSystem

# Eight different weights under the name of a preset, so that an exchanged weight or a lookup by
# name changes the result.
_MIXED = FunctionalSpec(
    name="pbe0",
    is_gga=True,
    hf_exchange_alpha=0.2,
    lr_exchange_beta=0.0,
    range_sep_omega_bohr_inv=0.3,
    slater_x_weight=0.08,
    pbe_x_weight=0.17,
    b88_x_weight=0.31,
    sr_b88_x_weight=0.13,
    vwn5_c_weight=0.11,
    pw92_c_weight=0.23,
    pbe_c_weight=0.29,
    lyp_c_weight=0.37,
)
# rho_a, rho_b, sigma_aa, sigma_ab, sigma_bb of four points. The third has no beta electrons.
_POINTS = np.array(
    [
        [0.30, 0.12, 0.05, 0.01, 0.02],
        [0.02, 0.05, 0.004, -0.003, 0.009],
        [0.7, 0.0, 0.4, 0.0, 0.0],
        [1e-4, 3e-4, 1e-8, 2e-8, 9e-8],
    ]
).T


def test_every_weight_has_one_component() -> None:
    """Verify no weight of the public specification is ignored or counted twice."""

    weights = [field.name for field in fields(FunctionalSpec) if field.name.endswith("_weight")]
    assert [component.weight_field for component in mol_xc._XC_COMPONENTS] == weights


@pytest.mark.parametrize(
    ("names", "terms"),
    (
        (("lda", "SVWN5"), {"slater_x": 1.0, "vwn5_c": 1.0}),
        (("pbe",), {"pbe_x": 1.0, "pbe_c": 1.0}),
        (("blyp",), {"b88_x": 1.0, "lyp_c": 1.0}),
        (("pbe0", "PBE1PBE"), {"pbe_x": 0.75, "pbe_c": 1.0}),
        (("b3lyp",), {"slater_x": 0.08, "b88_x": 0.72, "vwn5_c": 0.19, "lyp_c": 0.81}),
        (
            ("cam-b3lyp", "camb3lyp"),
            {"b88_x": 0.35, "sr_b88_x": 0.46, "vwn5_c": 0.19, "lyp_c": 0.81},
        ),
        (("hf",), {}),
    ),
)
def test_presets_resolve_to_their_terms(names: tuple[str, ...], terms: dict[str, float]) -> None:
    """Verify the active terms and weights of the seven presets and some of their aliases."""

    for name in names:
        spec = resolve_functional(name)
        resolved = {c.weight_field.removesuffix("_weight"): w for w, c in mol_xc._xc_terms(spec)}
        assert resolved == terms
        assert spec.has_dft_xc is bool(terms)


@pytest.mark.parametrize(
    "component", mol_xc._XC_COMPONENTS, ids=lambda c: c.weight_field.removesuffix("_weight")
)
def test_declared_inputs_match_the_formula(component: mol_xc._XCComponent) -> None:
    """Verify inputs, spin coupling and first derivatives against the energy of each term."""

    point = _POINTS[:, :2]

    def energy(values: np.ndarray, omega: float = 0.3) -> np.ndarray:
        return component.evaluate(tuple(values[:2]), tuple(values[2:]), omega, 1e-15)[0]

    _, v_rho, v_sigma = component.evaluate(tuple(point[:2]), tuple(point[2:]), 0.3, 1e-15)
    for index, derivative in enumerate((*v_rho, *v_sigma)):
        step = np.zeros_like(point)
        step[index] = 1e-4 * np.abs(point[index])
        change = energy(point + step) - energy(point - step)
        if derivative is None:
            assert np.all(change == 0.0)
        else:
            numerical = change / (2.0 * step[index])
            np.testing.assert_allclose(derivative, numerical, rtol=1e-6, atol=1e-9)

    assert (v_sigma[0] is not None) == ("sigma" in component.inputs)
    assert (v_sigma[1] is not None) == (component.couples_spins and "sigma" in component.inputs)
    assert np.any(energy(point, 0.4) != energy(point)) == ("omega" in component.inputs)

    alpha, beta = point.copy(), point.copy()
    alpha[[1, 3, 4]] = 0.0
    beta[[0, 2, 3]] = 0.0
    coupling = energy(point) - energy(alpha) - energy(beta)
    assert np.all(np.abs(coupling) > 1e-6) == component.couples_spins
    if not component.couples_spins:
        np.testing.assert_allclose(coupling, 0.0, atol=1e-15)


def test_custom_functional_keeps_its_values() -> None:
    """Verify all eight terms together against values computed before they had components."""

    unpolarized = (_POINTS[0] + _POINTS[1], _POINTS[2] + 2.0 * _POINTS[3] + _POINTS[4])
    expected_uks = (
        [-0.18134031670868828, -0.018265922573523104, -0.4014926317493211, -2.1774819543792105e-05],
        [-0.5974363260808822, -0.2701030429905755, -0.762761196410038, -0.05608056786852784],
        [-0.4865783256024585, -0.3223856562934703, 56.09950447477353, -0.05623360893889377],
        [-0.007481686847563606, -0.0783075089177741, -0.0022186097934668355, -58.40287938420548],
        [0.008805927538882659, 0.07988576930421559, 0.005744950816750861, 11.586184904483957],
        [-0.02627352042744958, -0.05254807895933717, 0.003655450525406629, -21.217138155880136],
    )
    expected_rks = (
        [-0.17606465649242953, -0.016780653285632226, -0.3455671462547184, -2.1233522204818505e-05],
        [-0.5505952549226947, -0.3076882555910109, -0.647908303940404, -0.05620619376977169],
        [-0.004345156073511493, -0.034578464369695895, -0.002321364307756539, -13.706840658077677],
    )
    for result, expected in (
        (eval_xc_uks(_MIXED, *_POINTS), expected_uks),
        (eval_xc_rks(_MIXED, *unpolarized), expected_rks),
    ):
        np.testing.assert_allclose(np.array(astuple(result)), expected, rtol=1e-11, atol=0.0)


@pytest.mark.parametrize(
    ("functional", "total_energy", "singlets", "triplets"),
    (
        (
            _MIXED,
            -73.95699336594598,
            (0.42287741088098285, 0.5084935794814348),
            (0.34937872488384863, 0.44588106663122895),
        ),
        (
            "pbe0",
            -75.08930541324513,
            (0.4355311330801942, 0.5176414859641317),
            (0.36273138810243244, 0.45401183607121065),
        ),
    ),
    ids=("custom", "preset"),
)
def test_scf_and_response_keep_their_energies(
    functional: str | FunctionalSpec,
    total_energy: float,
    singlets: tuple[float, ...],
    triplets: tuple[float, ...],
) -> None:
    """Verify water with PBE0 and with other weights under the same name, against old values."""

    system = MolecularSystem.from_positions(
        ["O", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]], unit="bohr"
    )
    basis = load_basis(system, "sto-3g")
    integrals = build_ri_integrals(system, basis)
    grid = build_molecular_grid(system, level="coarse", n_radial=10, angular_degree=7)
    config = RKSConfig(
        functional=functional, energy_tol=1e-11, density_tol=1e-9, grad_tol=1e-9, backend="cpu"
    )
    rks = run_rks(integrals, basis, grid, functional=functional, config=config)
    assert rks.total_energy == pytest.approx(total_energy, rel=0.0, abs=1e-9)
    for spin_state, expected in (("singlet", singlets), ("triplet", triplets)):
        tda = run_ri_tda(
            rks, integrals, system=system, basis=basis, grid=grid, n_roots=2,
            spin_state=spin_state, tol=1e-9,
        )
        np.testing.assert_allclose(tda.excitation_energies, expected, rtol=0.0, atol=1e-8)


def _refuse(*_args: object, **_kwargs: object) -> None:
    pytest.fail("numerical work started")


def _replace_lyp(monkeypatch: pytest.MonkeyPatch, **changes: object) -> None:
    """Change the LYP component, whose formula then fails the test if it is called."""

    changes = {"formula": _refuse, **changes}
    components = tuple(
        replace(c, **changes) if c.weight_field == "lyp_c_weight" else c
        for c in mol_xc._XC_COMPONENTS
    )
    monkeypatch.setattr(mol_xc, "_XC_COMPONENTS", components)


def test_terms_without_weight_are_not_evaluated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a zero weight skips the formula, and Hartree-Fock needs no gradients."""

    _replace_lyp(monkeypatch)
    without = replace(_MIXED, lyp_c_weight=0.0)
    assert np.all(np.isfinite(np.array(astuple(eval_xc_uks(without, *_POINTS)))))
    hf = np.array(astuple(eval_xc_uks("hf", *_POINTS[:2])))
    np.testing.assert_array_equal(hf, np.zeros((6, 4)))


def test_gradient_term_without_gradients_uses_zero() -> None:
    """Verify PBE correlation in a functional with ``is_gga=False`` sees no gradient."""

    local = FunctionalSpec("local_pbe_c", False, 0.0, 0.0, 0.0, pbe_c_weight=1.0)
    zero = np.zeros(4)
    np.testing.assert_array_equal(
        np.array(astuple(eval_xc_uks(local, *_POINTS))),
        np.array(astuple(eval_xc_uks(replace(local, is_gga=True), *_POINTS[:2], *[zero] * 3))),
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"supports": frozenset()}, "lyp_c term of functional 'blyp' does not support"),
        ({"inputs": ("rho", "sigma", "tau")}, "'blyp' needs tau for its lyp_c term"),
    ),
    ids=("request", "input"),
)
def test_unsupported_functional_stops_before_numerical_work(
    changes: dict[str, object], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify refusal before any formula or AO value. No public functional is unsupported."""

    system = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], unit="bohr"
    )
    basis = load_basis(system, "sto-3g")
    grid = build_molecular_grid(system, level="coarse", n_radial=10, angular_degree=7)
    density = np.eye(2)
    _replace_lyp(monkeypatch, **changes)
    energy, _, _ = build_vxc_matrix(basis, grid, density, "pbe")
    assert energy < 0.0

    monkeypatch.setattr(mol_xc, "prepare_grid_ao_cache", _refuse)
    for call in (
        lambda: eval_xc_rks("blyp", _POINTS[0], _POINTS[2]),
        lambda: eval_xc_uks("blyp", *_POINTS),
        lambda: build_vxc_matrix(basis, grid, density, "blyp"),
        lambda: build_vxc_matrix_uks(basis, grid, density, density, "blyp"),
    ):
        with pytest.raises(ValueError, match=message):
            call()
