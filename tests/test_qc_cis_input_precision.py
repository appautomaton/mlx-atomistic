"""Tests that RI-CIS gradients next to a close root do not depend on FP32 inputs unnoticed.

Rotated NH3 in def2-SVP has S2 and S3 9e-5 Ha apart. Integrals rounded to FP32 then change the
S2 forces by 6e-5 Ha/bohr. S1 is isolated and keeps its single pass.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mlx_atomistic.qc import (
    CISResult,
    RHFConfig,
    build_ri_integrals,
    load_basis,
    run_rhf,
    run_ri_cis_gradient,
)
from mlx_atomistic.qc import excited_grad as grad_mod
from mlx_atomistic.qc.excited import run_ri_cis
from tests.test_qc_cis_grad_hardening import (
    _nh3_system,
    _patch_emulated_metal_fp32_pipeline,
    _rotate_root_pair,
    _rotated_distorted_nh3,
)

_RHF_CFG = RHFConfig(
    max_iterations=200, energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10, backend="cpu"
)


class _Case:
    """NH3 with float64 and FP32-rounded integrals and the results solved on both."""

    def __init__(self, system: Any, basis: str) -> None:
        self.system = system
        self.basis = load_basis(system, basis)
        self.ints = build_ri_integrals(system, self.basis)
        rounded = self.ints.b_tensor.astype(np.float32).astype(np.float64)
        self.ints32 = replace(self.ints, b_tensor=rounded, eri_precision="fp32")
        self.rhf = run_rhf(self.ints, config=_RHF_CFG)
        # Nothing in this result says that its integrals were FP32.
        self.rhf32 = run_rhf(self.ints32, config=_RHF_CFG)
        self.cis = self.solve(self.rhf, self.ints)
        self.cis32 = self.solve(self.rhf32, self.ints32)
        # A Metal solve: FP32 operator on float64 orbitals.
        self.cis_metal = replace(
            self.solve(self.rhf, self.ints32, tol=1e-6),
            backend_used="metal",
            eri_precision="fp64",
        )

    def solve(self, rhf: Any, ints: Any, tol: float = 1e-10) -> CISResult:
        return run_ri_cis(rhf, ints, n_roots=4, basis=self.basis, tol=tol, backend="cpu")

    def gradient(self, state_index: int = 2, **options: Any) -> Any:
        options = {"backend": "cpu", "rhf_config": _RHF_CFG, **options}
        return run_ri_cis_gradient(self.system, self.basis, state_index=state_index, **options)


@pytest.fixture(scope="module")
def nh3() -> _Case:
    return _Case(_rotated_distorted_nh3(trial=1)[0], "def2-svp")


@pytest.fixture(scope="module")
def exact(nh3: _Case) -> dict[int, np.ndarray]:
    return {k: nh3.gradient(k, rhf_result=nh3.rhf, integrals=nh3.ints).gradient for k in (1, 2)}


@pytest.fixture
def cis_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the number of roots of every CIS solve inside the gradient."""

    calls: list[int] = []
    solve = grad_mod.run_ri_cis

    def spy(*args: Any, **kwargs: Any) -> CISResult:
        calls.append(kwargs["n_roots"])
        return solve(*args, **kwargs)

    monkeypatch.setattr(grad_mod, "run_ri_cis", spy)
    return calls


def test_cpu_solve_on_automatic_fp32_integrals_is_refined(
    nh3: _Case, exact: dict[int, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    eri_calls, _, solves = _patch_emulated_metal_fp32_pipeline(monkeypatch)
    refined = nh3.gradient(2, eri_backend="metal")
    assert eri_calls == ["fp32", "fp64"]
    assert [backend for backend, _, _ in solves] == ["cpu", "cpu"]
    np.testing.assert_allclose(refined.gradient, exact[2], rtol=0.0, atol=1e-8)

    eri_calls.clear()
    solves.clear()
    isolated = nh3.gradient(1, eri_backend="metal")
    assert eri_calls == ["fp32"] and len(solves) == 1
    np.testing.assert_allclose(isolated.gradient, exact[1], rtol=0.0, atol=5e-5)


@pytest.mark.parametrize("with_results", [False, True])
def test_explicit_fp32_integrals_are_refused_next_to_a_close_root(
    nh3: _Case, exact: dict[int, np.ndarray], with_results: bool
) -> None:
    options = {"integrals": nh3.ints32}
    if with_results:
        options |= {"rhf_result": nh3.rhf32, "cis_result": nh3.cis32}
    with pytest.raises(ValueError, match="need float64 integrals.*eri_precision='fp64'"):
        nh3.gradient(2, **options)
    isolated = nh3.gradient(1, **options)
    np.testing.assert_allclose(isolated.gradient, exact[1], rtol=0.0, atol=5e-5)


def test_supplied_metal_roots_are_solved_again_only_next_to_a_close_root(
    nh3: _Case, exact: dict[int, np.ndarray], cis_calls: list[int]
) -> None:
    # The state keeps the sign of the supplied amplitudes.
    flipped = replace(nh3.cis_metal, amplitudes=-nh3.cis_metal.amplitudes)
    for supplied in (nh3.cis_metal, flipped):
        cis_calls.clear()
        out = nh3.gradient(2, rhf_result=nh3.rhf, integrals=nh3.ints, cis_result=supplied)
        assert cis_calls == [4]
        np.testing.assert_allclose(out.gradient, exact[2], rtol=0.0, atol=1e-8)
        assert np.sum(out.state_amplitudes * supplied.amplitudes[1]) > 0.99

    for state, supplied in ((1, nh3.cis_metal), (2, nh3.cis)):
        cis_calls.clear()
        nh3.gradient(state, rhf_result=nh3.rhf, integrals=nh3.ints, cis_result=supplied)
        assert cis_calls == []


def test_rhf_from_fp32_integrals_is_converged_again(
    nh3: _Case, exact: dict[int, np.ndarray]
) -> None:
    """Only the residual on float64 integrals shows where these orbitals came from."""

    assert nh3.rhf32.backend_used == nh3.rhf.backend_used
    inputs = {"rhf_result": nh3.rhf32, "integrals": nh3.ints}
    for options in (
        {},
        {"cis_result": nh3.cis32},
        {"cis_result": nh3.cis32, "reference_amplitudes": -nh3.cis32.amplitudes},
    ):
        out = nh3.gradient(2, **inputs, **options)
        assert out.state_index == 2
        np.testing.assert_allclose(out.gradient, exact[2], rtol=0.0, atol=1e-8)
        if options:
            sign = -1.0 if "reference_amplitudes" in options else 1.0
            overlap = np.sum(out.state_amplitudes * nh3.cis32.amplitudes[1])
            assert sign * overlap > 0.99


def test_mislabeled_fp32_integrals_are_refused_next_to_a_close_root(
    nh3: _Case, exact: dict[int, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Results solved on rounded integrals agree with them, so only a rebuild shows it."""

    rebuilds: list[str] = []
    build = grad_mod.compute_eri_3c_for_grad

    def spy(*args: Any, **kwargs: Any) -> np.ndarray:
        rebuilds.append(kwargs["precision"])
        return build(*args, **kwargs)

    monkeypatch.setattr(grad_mod, "compute_eri_3c_for_grad", spy)
    inputs = {"integrals": replace(nh3.ints32, eri_precision="fp64")}
    results = {
        "rhf_result": nh3.rhf32,
        "cis_result": replace(nh3.cis32, eri_precision="fp64"),
    }
    for options in (inputs, inputs | results):
        with pytest.raises(ValueError, match="supplied integrals change the Fock matrix"):
            nh3.gradient(2, **options)
        assert rebuilds == ["fp64"]
        rebuilds.clear()
        isolated = nh3.gradient(1, **options)
        assert rebuilds == []
        np.testing.assert_allclose(isolated.gradient, exact[1], rtol=0.0, atol=5e-5)
    accurate = nh3.gradient(2, integrals=nh3.ints)
    assert rebuilds == ["fp64"]
    np.testing.assert_allclose(accurate.gradient, exact[2], rtol=0.0, atol=1e-10)


def test_refinement_does_not_repair_wrong_supplied_roots(cis_calls: list[int]) -> None:
    case = _Case(_nh3_system(delta_x_bohr=1e-4), "sto-3g")
    inputs = {"rhf_result": case.rhf, "integrals": case.ints}
    metal = replace(case.cis, backend_used="metal")
    rotated = replace(metal, amplitudes=_rotate_root_pair(case.cis.amplitudes, 1, 2, 5e-3))
    with pytest.raises(ValueError, match="not an accurate eigenpair"):
        case.gradient(2, cis_result=rotated, **inputs)
    assert cis_calls == []

    # The FP32 energy limit is wider than this gap of 3e-5 Ha, so exchanged roots pass it.
    swapped = replace(metal, amplitudes=case.cis.amplitudes[[0, 2, 1, 3]])
    with pytest.raises(ValueError, match="is not root 2 of the float64 solution"):
        case.gradient(2, cis_result=swapped, **inputs)
