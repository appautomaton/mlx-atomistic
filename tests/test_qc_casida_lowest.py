"""The iterative Casida solver must return the lowest roots, not only converged ones."""

from __future__ import annotations

import numpy as np
import pytest

import mlx_atomistic.qc.mol_tddft as mol_tddft
from mlx_atomistic.qc.basis import default_aux_basis, load_basis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, run_rks
from mlx_atomistic.qc.mol_tddft import _solve_casida_rpa, run_ri_tddft
from mlx_atomistic.qc.molecule import MolecularSystem

N_DIM = 100


def _dense_roots(m_plus: np.ndarray, m_minus: np.ndarray) -> np.ndarray:
    """All positive roots of the full ``[[A, B], [-B, -A]]`` matrix in ascending order."""

    a, b = 0.5 * (m_plus + m_minus), 0.5 * (m_plus - m_minus)
    roots = np.linalg.eigvals(np.block([[a, b], [-b, -a]]))
    assert float(np.max(np.abs(roots.imag))) < 1e-9
    positive = np.sort(roots.real[roots.real > 0.0])
    assert positive.shape == (m_plus.shape[0],)
    return positive


def _paired_matrices(
    block_plus: float | None = None, block_minus: float = 1.4
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(A + B, A - B)``, optionally with two isolated, coupled coordinates.

    Both have diagonals near 1.9 Ha, so the start vectors leave them out. The rest of
    the operator never couples to them, as for a state of another symmetry.
    """

    rng = np.random.default_rng(0)
    diag = np.linspace(0.3, 2.0, N_DIM)
    out = []
    for scale in (0.01, 0.005):
        noise = rng.normal(size=(N_DIM, N_DIM))
        out.append(np.diag(diag) + scale * (noise + noise.T))
    if block_plus is not None:
        for mat, diag_val, off in zip(out, (1.9, 1.8), (block_plus, block_minus), strict=True):
            mat[-2:, :] = 0.0
            mat[:, -2:] = 0.0
            mat[-2:, -2:] = [[diag_val, -off], [-off, diag_val]]
    return out[0], out[1]


def _solve(
    m_plus: np.ndarray,
    m_minus: np.ndarray,
    *,
    n_roots: int = 3,
    fp32: bool = False,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
    """Run the iterative branch on explicit matrices."""

    assert m_plus.shape[0] > max(mol_tddft._DIRECT_CASIDA_MAX_DIM, 2 * n_roots)
    dtype = np.float32 if fp32 else np.float64
    plus, minus = m_plus.astype(dtype), m_minus.astype(dtype)
    return _solve_casida_rpa(
        lambda v: (plus @ v.astype(dtype)).astype(np.float64),
        lambda v: (minus @ v.astype(dtype)).astype(np.float64),
        np.diag(m_plus).copy(),
        np.diag(m_minus).copy(),
        n_roots,
        spin_label="singlet",
        tol=1e-9,
        max_iter=max_iter,
        fp32_operator=fp32,
    )


@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("hidden", [False, True])
def test_iterative_casida_returns_the_first_roots(hidden: bool, fp32: bool) -> None:
    """A low root that couples to no start vector must appear in its place."""

    m_plus, m_minus = _paired_matrices(1.7 if hidden else None)
    reference = _dense_roots(m_plus, m_minus)
    if hidden:
        # sqrt((1.9 - 1.7) * (1.8 - 1.4)) is the second lowest root.
        assert abs(reference[1] - np.sqrt(0.08)) < 1e-12

    omegas, x_vecs, y_vecs, converged, iterations = _solve(m_plus, m_minus, fp32=fp32)
    assert converged
    assert iterations > 1  # The direct branch always reports 1.
    np.testing.assert_allclose(omegas, reference[:3], rtol=0.0, atol=1e-6 if fp32 else 1e-10)

    u_vecs, v_vecs = x_vecs + y_vecs, x_vecs - y_vecs
    residual_tol = 2e-5 if fp32 else 1e-9
    assert np.max(np.linalg.norm(m_plus @ u_vecs - v_vecs * omegas, axis=0)) < residual_tol
    assert np.max(np.linalg.norm(m_minus @ v_vecs - u_vecs * omegas, axis=0)) < residual_tol
    np.testing.assert_allclose(u_vecs.T @ v_vecs, np.eye(3), rtol=0.0, atol=1e-10)


@pytest.mark.parametrize(("off_plus", "off_minus"), [(2.1, 1.4), (1.7, 2.0)])
def test_iterative_casida_rejects_a_hidden_instability(off_plus: float, off_minus: float) -> None:
    """A negative direction of A + B or A - B outside the start vectors must still raise."""

    m_plus, m_minus = _paired_matrices(off_plus, off_minus)
    with pytest.raises(ValueError, match="instability"):
        _solve(m_plus, m_minus)


def test_iterative_casida_is_unconverged_when_the_root_search_cannot_finish() -> None:
    """Small residuals alone do not count as converged."""

    m_plus, m_minus = _paired_matrices()
    omegas, _, _, converged, iterations = _solve(m_plus, m_minus, max_iter=20)
    assert iterations < 20  # The residuals converged. The search ran out of steps.
    np.testing.assert_allclose(omegas, _dense_roots(m_plus, m_minus)[:3], rtol=0.0, atol=1e-10)
    assert not converged


def test_iterative_casida_needs_no_root_search_on_the_whole_space() -> None:
    """Start vectors that span the space cannot skip a root, so no search steps are due."""

    m_plus, m_minus = _paired_matrices(1.7)
    omegas, _, _, converged, _ = _solve(m_plus, m_minus, n_roots=48, max_iter=1)
    np.testing.assert_allclose(omegas, _dense_roots(m_plus, m_minus)[:48], rtol=0.0, atol=1e-10)
    assert converged


def test_pbe0_nitrogen_returns_its_lowest_singlets(monkeypatch: pytest.MonkeyPatch) -> None:
    """N2 / def2-SVP once returned its third singlet when asked for the first one."""

    n2 = MolecularSystem.from_positions(
        ["N", "N"], [[0.0, 0.0, -0.549], [0.0, 0.0, 0.549]], unit="angstrom"
    )
    basis = load_basis(n2, "def2-svp")
    aux = load_basis(n2, default_aux_basis("def2-svp", role="jkfit"))
    integrals = build_ri_integrals(n2, basis, aux_basis=aux)
    grid = build_molecular_grid(n2, level="coarse", n_radial=20, angular_degree=11)
    rks = run_rks(integrals, basis, grid, functional="pbe0", config=RKSConfig(backend="cpu"))
    assert rks.converged

    operators = []
    solve = mol_tddft._solve_casida_rpa

    def record_operators(matvec_plus, matvec_minus, *args, **kwargs):
        operators[:] = [matvec_plus, matvec_minus]
        return solve(matvec_plus, matvec_minus, *args, **kwargs)

    monkeypatch.setattr(mol_tddft, "_solve_casida_rpa", record_operators)
    results = [
        run_ri_tddft(rks, integrals, system=n2, basis=basis, grid=grid, n_roots=n_roots)
        for n_roots in (1, 3)
    ]

    n_dim = results[0].n_occ_active * results[0].n_virt
    assert n_dim == 147
    unit = np.eye(n_dim)
    m_plus, m_minus = (np.column_stack([op(col) for col in unit]) for op in operators)
    reference = _dense_roots(m_plus, m_minus)
    # The lowest singlet is a degenerate pair, and the old answer was the next state.
    assert reference[1] - reference[0] < 1e-6
    assert reference[2] - reference[0] > 2e-3
    for result, expected in zip(results, (reference[:1], reference[:3]), strict=True):
        assert result.converged
        assert result.iterations > 1
        np.testing.assert_allclose(result.excitation_energies, expected, rtol=0.0, atol=1e-8)
