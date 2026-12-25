"""RI-CIS gradients build ``2 delta_s J(R) - K(R)`` with the shared CPU response executor."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mlx_atomistic.qc import excited_grad as grad_mod
from mlx_atomistic.qc._response_exec import RICPUResponseExecutor
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.excited import run_ri_cis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import RHFConfig, run_rhf
from tests.test_qc_cis_grad_hardening import _nh3_system


def _tensor(n_aux: int, n_ao: int, *, is_symmetric: bool = True) -> np.ndarray:
    b = np.random.default_rng(7).standard_normal((n_aux, n_ao, n_ao))
    return 0.5 * (b + b.transpose(0, 2, 1)) if is_symmetric else b


def _direct(b: np.ndarray, r: np.ndarray, delta_s: float) -> np.ndarray:
    """Contract four-center integrals, with no slabs and no shortcut for symmetric slices."""

    eri = np.einsum("Pmn,Pls->mnls", b, b)
    coulomb = np.einsum("mnls,ls->mn", eri, 0.5 * (r + r.T))
    exchange = np.einsum("mlsn,ls->mn", eri, r)
    return 2.0 * delta_s * 0.5 * (coulomb + coulomb.T) - exchange


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[RICPUResponseExecutor]:
    """Record every executor that the gradient module opens."""

    executors: list[RICPUResponseExecutor] = []

    def spy(*args: Any, **kwargs: Any) -> RICPUResponseExecutor:
        executors.append(RICPUResponseExecutor(*args, **kwargs))
        return executors[-1]

    monkeypatch.setattr(grad_mod, "RICPUResponseExecutor", spy)
    return executors


@pytest.mark.parametrize("delta_s", (1.0, 0.0), ids=("singlet", "triplet"))
@pytest.mark.parametrize("is_symmetric", (True, False))
def test_response_matches_a_direct_contraction_in_slabs(
    delta_s: float,
    is_symmetric: bool,
    opened: list[RICPUResponseExecutor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n_aux, n_ao = 5, 4
    b = _tensor(n_aux, n_ao, is_symmetric=is_symmetric)
    r = np.random.default_rng(8).standard_normal((n_ao, n_ao))
    expected = _direct(b, r, delta_s)
    # Exchange must see R itself. Its symmetric part would give another result.
    assert np.max(np.abs(expected - _direct(b, 0.5 * (r + r.T), delta_s))) > 1.0

    ao_bytes = 8 * n_ao * n_ao
    per_aux = (1 if is_symmetric else 2) * ao_bytes + 8
    # Two auxiliary slices fit into the tight budget, so five of them end in a tail slab.
    tight = max(4 * ao_bytes + 2 * per_aux, 7 * ao_bytes + 8)
    for cap, slabs in ((64 << 20, 1), (tight, 3)):
        opened.clear()
        monkeypatch.setattr(grad_mod, "_GRAD_HOST_BUFFER_CAP_BYTES", cap)
        out = grad_mod._build_cis_r_response_ao(b, r, delta_s=delta_s)
        np.testing.assert_allclose(out, expected, rtol=0.0, atol=1e-13)
        (executor,) = opened
        used = executor.telemetry
        assert executor.is_closed and executor.live_owned_bytes == 0
        assert used.scf_slab_visits == used.k_contractions == slabs
        assert used.j_contractions == (slabs if delta_s else 0)
        assert used.repack_bytes == 0 and used.peak_live_bytes <= cap


def test_basis_above_the_buffer_cap_is_not_refused(
    opened: list[RICPUResponseExecutor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The former loop used single slices there, while the executor alone raises an error."""

    r = np.random.default_rng(8).standard_normal((4, 4))
    monkeypatch.setattr(grad_mod, "_GRAD_HOST_BUFFER_CAP_BYTES", 1)
    # A strided FP32 tensor with nonsymmetric slices needs the most memory for one slice.
    strided = _tensor(5, 4, is_symmetric=False).astype(np.float32).transpose(0, 2, 1)
    for b in (_tensor(5, 4), strided):
        with pytest.raises(ValueError, match="workspace_budget_bytes"):
            RICPUResponseExecutor(b, workspace_budget_bytes=1)
        out = grad_mod._build_cis_r_response_ao(b, r, delta_s=1.0)
        np.testing.assert_allclose(out, _direct(b.astype(np.float64), r, 1.0), atol=1e-13)
    assert opened[-1].telemetry.scf_slab_size == 1


@pytest.fixture(scope="module")
def water() -> dict[str, Any]:
    system = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
        unit="bohr",
    )
    basis = load_basis(system, "sto-3g")
    integrals = build_ri_integrals(system, basis)
    config = RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10, backend="cpu")
    return {
        "system": system,
        "basis": basis,
        "integrals": integrals,
        "rhf_result": run_rhf(integrals, config=config),
    }


@pytest.mark.parametrize("spin", ("singlet", "triplet"))
def test_gradient_opens_one_executor_for_checks_and_response(
    spin: str, water: dict[str, Any], opened: list[RICPUResponseExecutor]
) -> None:
    options = {**water, "spin_state": spin, "state_index": 1, "backend": "cpu"}
    fresh = grad_mod.run_ri_cis_gradient(**options)
    (executor,) = opened
    assert executor.is_closed and executor.telemetry.action_count == 1

    cis = run_ri_cis(
        water["rhf_result"],
        water["integrals"],
        n_roots=3,
        basis=water["basis"],
        spin_state=spin,
        tol=1e-10,
        backend="cpu",
    )
    opened.clear()
    supplied = grad_mod.run_ri_cis_gradient(**options, cis_result=cis)
    np.testing.assert_allclose(supplied.gradient, fresh.gradient, rtol=0.0, atol=1e-9)
    (executor,) = opened
    used = executor.telemetry
    assert executor.is_closed and executor.live_owned_bytes == 0
    assert used.action_count > 1
    assert (used.j_contractions > 0) == (spin == "singlet")

    # A refused result closes the executor too.
    opened.clear()
    wrong = replace(cis, amplitudes=np.array(cis.amplitudes)[[1, 0, 2]])
    with pytest.raises(ValueError, match="not an accurate eigenpair"):
        grad_mod.run_ri_cis_gradient(**options, cis_result=wrong)
    (executor,) = opened
    assert executor.is_closed and executor.live_owned_bytes == 0


def test_scratch_is_free_while_close_root_integrals_are_rebuilt(
    opened: list[RICPUResponseExecutor], monkeypatch: pytest.MonkeyPatch
) -> None:
    system = _nh3_system(delta_x_bohr=1e-4)
    basis = load_basis(system, "sto-3g")
    integrals = build_ri_integrals(system, basis)
    config = RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10, backend="cpu")
    rhf = run_rhf(integrals, config=config)
    cis = run_ri_cis(rhf, integrals, n_roots=4, basis=basis, tol=1e-10, backend="cpu")
    live: list[tuple[int, int]] = []
    build = grad_mod.compute_eri_3c_for_grad

    def spy(*args: Any, **kwargs: Any) -> np.ndarray:
        live.append((opened[-1].telemetry.action_count, opened[-1].live_owned_bytes))
        return build(*args, **kwargs)

    monkeypatch.setattr(grad_mod, "compute_eri_3c_for_grad", spy)
    grad_mod.run_ri_cis_gradient(
        system,
        basis,
        rhf_result=rhf,
        cis_result=cis,
        integrals=integrals,
        state_index=2,
        backend="cpu",
    )
    # The first checks ran before the rebuild, and the later ones used the same executor.
    (executor,) = opened
    assert len(live) == 1 and live[0][0] > 0 and live[0][1] == 0
    assert executor.telemetry.action_count > live[0][0]
