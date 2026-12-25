"""Response requests that the terms of the molecular functionals declare to support."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

import mlx_atomistic.qc.mol_tddft as mol_tddft
import mlx_atomistic.qc.mol_xc as mol_xc
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, UKSConfig, run_rks, run_uks
from mlx_atomistic.qc.mol_tddft import (
    build_fxc_contraction_rks,
    build_fxc_contraction_sf,
    build_fxc_contraction_uks,
    run_ri_sftda,
    run_ri_tda,
    run_ri_tddft,
    run_ri_utda,
)
from mlx_atomistic.qc.mol_xc import FunctionalSpec, build_vxc_matrix_uks
from mlx_atomistic.qc.molecule import MolecularSystem


def _h2(spin: int = 0) -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], spin=spin, unit="bohr"
    )


@pytest.mark.parametrize(
    "component", mol_xc._XC_COMPONENTS, ids=lambda c: c.weight_field.removesuffix("_weight")
)
def test_declared_requests_match_the_potential(
    component: mol_xc._XCComponent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify each response of each term against potentials, which do not use the kernels."""

    basis = load_basis(_h2(), "sto-3g")
    grid = build_molecular_grid(_h2(), level="coarse", n_radial=12, angular_degree=9)
    spec = FunctionalSpec("one", True, 0.0, 0.0, 0.3, **{component.weight_field: 1.0})
    total = np.array([[0.62, 0.55], [0.55, 0.62]])
    alpha, beta = np.array([[0.41, 0.30], [0.30, 0.33]]), np.array([[0.17, 0.11], [0.11, 0.19]])
    change_a, change_b = np.array([[0.3, 0.1], [0.1, 0.2]]), np.array([[0.1, 0.05], [0.05, 0.15]])

    def slopes(p_a: np.ndarray, p_b: np.ndarray, d_a: np.ndarray, d_b: np.ndarray) -> np.ndarray:
        step = 1e-3
        ends = [
            np.array(build_vxc_matrix_uks(basis, grid, p_a + h * d_a, p_b + h * d_b, spec)[1:3])
            for h in (step, -step)
        ]
        return (ends[0] - ends[1]) / (2.0 * step)

    served = {"potential"}
    closed_shell = {}
    half, change = 0.5 * total, 0.5 * change_a
    for spin_state, sign in (("singlet", 1.0), ("triplet", -1.0)):
        kernel = build_fxc_contraction_rks(
            basis, grid, total, change_a, spec, spin_state=spin_state
        )
        expected = slopes(half, half, change, sign * change)[0]
        np.testing.assert_allclose(kernel, expected, rtol=0.0, atol=2e-6)
        assert np.max(np.abs(kernel)) > 1e-3
        closed_shell[spin_state] = kernel
        served.add(spin_state)

    # Both spins change by unrelated amounts, so this needs more than the two directions above.
    kernels = build_fxc_contraction_uks(basis, grid, alpha, beta, change_a, change_b, spec)
    expected = slopes(alpha, beta, change_a, change_b)
    np.testing.assert_allclose(np.array(kernels), expected, rtol=0.0, atol=2e-6)
    served.add("collinear")

    # Where the spins balance, the flip kernel is f_aa - f_ab, twice the triplet kernel above.
    balanced = build_fxc_contraction_sf(basis, grid, half, half, change_a, spec)
    np.testing.assert_allclose(balanced, 2.0 * closed_shell["triplet"], rtol=0.0, atol=1e-12)
    # Turning the spin axis costs no energy, so the flip of the spin density itself gives the
    # difference of the two potentials. This is exact without the closed-shell limit, which the
    # kernel uses in the tail, where the spin density is tiny.
    monkeypatch.setattr(mol_tddft, "_SF_UNPOLARIZED_TOL", 1e-16)
    flip = build_fxc_contraction_sf(basis, grid, alpha, beta, alpha - beta, spec)
    _, v_a, v_b, _ = build_vxc_matrix_uks(basis, grid, alpha, beta, spec)
    np.testing.assert_allclose(flip, v_a - v_b, rtol=0.0, atol=1e-12)
    # That is one direction only. A kernel without its gradient coupling passes it, but is not
    # symmetric.
    flip_a = build_fxc_contraction_sf(basis, grid, alpha, beta, change_a, spec)
    flip_b = build_fxc_contraction_sf(basis, grid, alpha, beta, change_b, spec)
    assert np.sum(change_b * flip_a) == pytest.approx(np.sum(change_a * flip_b), rel=0, abs=1e-12)
    served.add("spin_flip")

    assert component.supports == served == mol_xc._XC_REQUESTS


def _refuse(*_args: object, **_kwargs: object) -> None:
    pytest.fail("expensive work started")


def _withdraw(monkeypatch: pytest.MonkeyPatch, *requests: str) -> None:
    """Remove requests from what the LYP term supports."""

    components = tuple(
        replace(c, supports=c.supports - set(requests)) if c.weight_field == "lyp_c_weight" else c
        for c in mol_xc._XC_COMPONENTS
    )
    monkeypatch.setattr(mol_xc, "_XC_COMPONENTS", components)


def _forbid_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail as soon as a solver builds a grid, AO values, integrals or their transforms."""

    for name in (
        "build_molecular_grid", "prepare_grid_ao_cache", "build_ri_b_lr_tensor",
        "_resolve_basis_and_grid", "_resolve_b_lr_tensor", "_transform_b_mo_block",
    ):
        monkeypatch.setattr(mol_tddft, name, _refuse)


@pytest.fixture(scope="module")
def solvers() -> dict[str, Callable[..., object]]:
    """Return the response solvers for H2 references with LYP under the name of PBE."""

    spec = FunctionalSpec("pbe", True, 0.0, 0.0, 0.0, b88_x_weight=1.0, lyp_c_weight=1.0)
    out: dict[str, Callable[..., object]] = {}
    for spin in (0, 2):
        system = _h2(spin)
        basis = load_basis(system, "6-31g*")
        integrals = build_ri_integrals(system, basis)
        grid = build_molecular_grid(system, level="coarse", n_radial=10, angular_degree=7)
        inputs = {"system": system, "basis": basis, "grid": grid, "n_roots": 1}
        if spin == 0:
            rks = run_rks(
                integrals, basis, grid, functional=spec, config=RKSConfig(backend="cpu")
            )
            for spin_state in ("singlet", "triplet"):
                shared = {**inputs, "spin_state": spin_state}
                out[f"tda-{spin_state}"] = lambda kw=shared, r=rks, i=integrals, **more: (
                    run_ri_tda(r, i, **kw, **more)
                )
                out[f"tddft-{spin_state}"] = lambda kw=shared, r=rks, i=integrals, **more: (
                    run_ri_tddft(r, i, **kw, **more)
                )
        else:
            uks = run_uks(
                integrals, basis, grid, spin=2, functional=spec, config=UKSConfig(backend="cpu")
            )
            out["utda"] = lambda kw=inputs, r=uks, i=integrals, **more: (
                run_ri_utda(r, i, **kw, **more)
            )
            out["sftda"] = lambda kw=inputs, r=uks, i=integrals, **more: (
                run_ri_sftda(r, i, **kw, **more)
            )
    return out


@pytest.mark.parametrize(
    ("request_name", "refused"),
    (
        ("singlet", {"tda-singlet", "tddft-singlet"}),
        # The spin-flip kernel is the triplet kernel where the spins balance.
        ("triplet", {"tda-triplet", "tddft-triplet", "sftda"}),
        ("collinear", {"utda"}),
        ("spin_flip", {"sftda"}),
        # Every kernel is built from potentials.
        (
            "potential",
            {"tda-singlet", "tddft-singlet", "tda-triplet", "tddft-triplet", "utda", "sftda"},
        ),
    ),
)
def test_unsupported_response_stops_before_setup(
    request_name: str,
    refused: set[str],
    solvers: dict[str, Callable[..., object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a missing request stops exactly the solvers that need it, whatever the name."""

    _withdraw(monkeypatch, request_name)
    for name in solvers.keys() - refused:
        assert solvers[name]().converged

    message = f"lyp_c term of functional 'pbe' does not support the XC request '{request_name}'"
    for name in refused:
        # The reference is refused for its LYP term, which the preset PBE does not have. An
        # explicit functional without that term is accepted.
        with pytest.warns(RuntimeWarning, match="another Kohn-Sham model"):
            assert solvers[name](functional="lda").converged
        with monkeypatch.context() as patch:
            _forbid_setup(patch)
            with pytest.raises(ValueError, match=message):
                solvers[name]()
            with pytest.raises(ValueError, match="lyp_c term of functional 'blyp'"):
                solvers[name](functional="blyp")


@pytest.mark.parametrize(
    "withdrawn", (("singlet", "triplet", "collinear", "spin_flip"), ("potential",))
)
def test_unsupported_kernel_stops_before_ao_values(
    withdrawn: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the public contractions, which build a kernel without a solver."""

    basis = load_basis(_h2(), "sto-3g")
    grid = build_molecular_grid(_h2(), level="coarse", n_radial=10, angular_degree=7)
    density = np.eye(2)
    _withdraw(monkeypatch, *withdrawn)
    monkeypatch.setattr(mol_tddft, "prepare_grid_ao_cache", _refuse)
    for call in (
        lambda: build_fxc_contraction_rks(basis, grid, density, density, "blyp"),
        lambda: build_fxc_contraction_rks(
            basis, grid, density, density, "blyp", spin_state="triplet"
        ),
        lambda: build_fxc_contraction_uks(
            basis, grid, density, density, density, density, "blyp"
        ),
        lambda: build_fxc_contraction_sf(basis, grid, density, density, density, "blyp"),
    ):
        with pytest.raises(ValueError, match="lyp_c term of functional 'blyp' does not support"):
            call()
