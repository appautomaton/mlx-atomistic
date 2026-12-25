"""Spin-pair response of open-shell CPHF: ``J(Ma + Mb) - K(Ma)`` and ``J(Ma + Mb) - K(Mb)``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mlx_atomistic.qc import grad as grad_mod
from mlx_atomistic.qc._response_exec import RICPUResponseExecutor
from mlx_atomistic.qc.molecule import MolecularSystem

_N_AUX, _N_AO = 5, 4
_AO_BYTES = 8 * _N_AO * _N_AO
# Six fixed AO matrices and two auxiliary slices, so five auxiliaries end in a tail slab.
_TWO_SLICES = 6 * _AO_BYTES + 2 * (_AO_BYTES + 8)


def _inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    b = rng.standard_normal((_N_AUX, _N_AO, _N_AO))
    m_a, m_b = rng.standard_normal((2, _N_AO, _N_AO))
    return 0.5 * (b + b.transpose(0, 2, 1)), m_a, m_b


def _direct(b: np.ndarray, m_a: np.ndarray, m_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Contract four-center integrals for each spin on its own."""

    eri = np.einsum("Pmn,Pls->mnls", b, b)
    sym_a, sym_b = 0.5 * (m_a + m_a.T), 0.5 * (m_b + m_b.T)
    coulomb = np.einsum("mnls,ls->mn", eri, sym_a + sym_b)
    return tuple(coulomb - np.einsum("mlns,ls->mn", eri, sym) for sym in (sym_a, sym_b))


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[RICPUResponseExecutor]:
    executors: list[RICPUResponseExecutor] = []

    def spy(*args: Any, **kwargs: Any) -> RICPUResponseExecutor:
        executors.append(RICPUResponseExecutor(*args, **kwargs))
        return executors[-1]

    monkeypatch.setattr(grad_mod, "RICPUResponseExecutor", spy)
    return executors


def test_spin_pair_matches_a_direct_contraction_in_one_traversal() -> None:
    b, m_a, m_b = _inputs()
    zero = np.zeros_like(m_a)
    with RICPUResponseExecutor(b, workspace_budget_bytes=_TWO_SLICES, spin_pair=True) as op:
        # Both spins, then the same buffers again with one or both spins empty.
        for pair, n_exchange in (((m_a, m_b), 6), ((m_a, zero), 3), ((zero, m_b), 3)):
            before = op.telemetry
            for got, expected in zip(op.apply_spin_pair(*pair), _direct(b, *pair), strict=True):
                np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-13)
                np.testing.assert_array_equal(got, got.T)
            after = op.telemetry
            assert after.scf_slab_visits - before.scf_slab_visits == 3
            assert after.j_contractions - before.j_contractions == 3
            assert after.k_contractions - before.k_contractions == n_exchange
        # Two results, a stage, two inputs and their sum, one work slab and the RI vector.
        assert after.peak_live_bytes == _TWO_SLICES
        assert after.live_owned_bytes == _TWO_SLICES - 2 * _AO_BYTES
        assert not np.any(op.apply_spin_pair(zero, zero))
        assert op.telemetry.scf_slab_visits == after.scf_slab_visits
    assert op.is_closed and op.live_owned_bytes == 0


def test_spin_pair_budget_is_checked_when_the_executor_opens() -> None:
    b, m_a, m_b = _inputs()
    minimum = 7 * _AO_BYTES + 8
    with pytest.raises(ValueError, match="below minimum simultaneous working set"):
        RICPUResponseExecutor(b, workspace_budget_bytes=minimum - 1, spin_pair=True)
    with RICPUResponseExecutor(b, workspace_budget_bytes=minimum, spin_pair=True) as op:
        op.apply_spin_pair(m_a, m_b)
        assert op.telemetry.peak_live_bytes == minimum
    # The default budget split reserves memory for one matrix only.
    with RICPUResponseExecutor(b) as single, pytest.raises(ValueError, match="spin_pair=True"):
        single.apply_spin_pair(m_a, m_b)


def test_both_methods_fit_one_minimum_budget() -> None:
    b, m_a, m_b = _inputs()
    minimum = 7 * _AO_BYTES + 8
    with RICPUResponseExecutor(b, workspace_budget_bytes=minimum, spin_pair=True) as op:
        for _ in range(2):
            # The transposed view needs a contiguous copy, which the spin pair has no room for.
            op.apply(m_a.T, symmetric=False, c_j=1.0, c_k=-1.0)
            for got, expected in zip(
                op.apply_spin_pair(m_a, m_b), _direct(b, m_a, m_b), strict=True
            ):
                np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-13)
        assert op.telemetry.peak_live_bytes <= minimum


def test_non_finite_perturbations_reach_the_solver() -> None:
    b, m_a, m_b = _inputs()
    m_a[0, 0] = np.nan
    with RICPUResponseExecutor(b, spin_pair=True) as op:
        assert np.isnan(op.apply_spin_pair(m_a, m_b)[0]).any()


def test_open_shell_gradient_reuses_one_workspace(opened: list[RICPUResponseExecutor]) -> None:
    hydroxyl = MolecularSystem.from_positions(
        ["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.9]], unit="bohr", spin=1
    )
    result = grad_mod.run_riump2_gradient(hydroxyl, "sto-3g", backend="cpu")
    assert result.cphf_converged
    (executor,) = opened
    # The two responses outside the solver share the workspace with its iterations.
    assert executor.telemetry.action_count >= result.cphf_iterations + 2 > 3
    assert executor.is_closed and executor.live_owned_bytes == 0
    # An empty beta spin leaves only the alpha exchange.
    opened.clear()
    triplet = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]], unit="bohr", spin=2
    )
    assert grad_mod.run_riump2_gradient(triplet, "def2-svp", backend="cpu").cphf_converged
    (executor,) = opened
    assert executor.is_closed
    assert executor.telemetry.k_contractions == executor.telemetry.j_contractions > 0
