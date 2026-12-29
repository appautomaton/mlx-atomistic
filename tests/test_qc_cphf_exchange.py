"""Factorized CPU exchange during closed-shell orbital response."""

import weakref

import numpy as np
import pytest

from mlx_atomistic.qc import grad
from tests.helpers.metal import metal_device


@pytest.mark.parametrize("width", [1, 3, 10, 12])
@pytest.mark.parametrize("symmetric", [True, False])
def test_exchange_matches_independent_sum_and_releases_panels(monkeypatch, width, symmetric):
    rng = np.random.default_rng(200)
    n, occ, aux = 9, 3, 11
    b = rng.normal(size=(aux, n, n))
    if symmetric:
        b += b.transpose(0, 2, 1)
    u = rng.normal(size=(n, occ))
    c = rng.normal(size=(n, 2 * occ))[:, ::2]
    m = u @ c.T + c @ u.T
    expected = sum(row.T @ m @ row for row in b) * 0.5
    for value in (b, u, c):
        value.flags.writeable = False
    # A 9 x 9 dense row buys 1.5 pairs of 3 x 9 panels.
    dense_rows = (2 * width + 2) // 3
    monkeypatch.setattr(grad, "_RHF_HOST_BUFFER_CAP_BYTES", 8 * n**2 * dense_rows)

    class Projection(np.ndarray):
        def __matmul__(self, slab):
            if len(rows) % 2 == 0:
                assert all(ref() is None for ref in panels)
            assert self.shape == (occ, n) and len(slab) <= width
            out = np.asarray(self) @ slab
            rows.append(len(slab))
            panels.append(weakref.ref(out))
            return out

    rows, panels = [], []
    got = grad._cphf_exchange_half(b, u.view(Projection), c.view(Projection))
    assert rows == [min(width, aux - start) for start in range(0, aux, width) for _ in range(2)]
    assert all(ref() is None for ref in panels)
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=1e-13)


def test_projected_width_respects_the_rounded_dense_allowance(monkeypatch):
    # At 3072 AOs a 128 MiB cap buys one 72 MiB dense row. An independent
    # round-down would let two projected panels consume 120 MiB instead.
    assert grad._cphf_exchange_words(5, 3072) * 8 == 72 << 20
    # Scale the same shape ratio down and observe actual panel widths.
    n, occ, aux = 12, 2, 5
    monkeypatch.setattr(grad, "_RHF_HOST_BUFFER_CAP_BYTES", 5 * 2 * 8 * n * occ)
    observed = []

    class Projection(np.ndarray):
        def __matmul__(self, slab):
            observed.append(len(slab))
            return np.asarray(self) @ slab

    b = np.zeros((aux, n, n))
    c = np.ones((n, occ))
    grad._cphf_exchange_half(b, c.view(Projection), c)
    assert observed == [3, 2]


def _problem(occ, *, scale=0.02):
    rng = np.random.default_rng(113)
    n = 11
    b = rng.normal(scale=scale, size=(17, n, n))
    b += b.transpose(0, 2, 1)
    # Drop two columns so the number of orbitals need not equal the AO count.
    c, _ = np.linalg.qr(rng.normal(size=(n, n - 2)))
    eo = np.linspace(-1.2, -0.2, occ)
    ev = np.linspace(0.1, 0.9, c.shape[1] - occ)
    rhs = rng.normal(size=(len(ev), len(eo)))
    return b, c[:, :occ], c[:, occ:], eo, ev, rhs


@pytest.mark.parametrize("occ", [1, 4, 6])
def test_search_only_and_independent_hessian_with_dropped_aos(monkeypatch, occ):
    b, c, v, eo, ev, rhs = _problem(occ)
    # Independent four-index MO Hessian for this small system.
    ov = c.T @ b @ v
    h = (
        4 * np.einsum("Pia,Pjb->aibj", ov, ov)
        - np.einsum("Pab,Pji->aibj", v.T @ b @ v, c.T @ b @ c)
        - np.einsum("Pja,Pib->aibj", ov, ov)
    ).reshape(rhs.size, rhs.size)
    h += np.diag((ev[:, None] - eo).ravel())
    calls = []
    original = grad._ri_jk_response

    def record(*args, **kwargs):
        calls.append(kwargs.get("exchange_factors") is not None)
        return original(*args, **kwargs)

    monkeypatch.setattr(grad, "_ri_jk_response", record)
    z, ok, steps, residual = grad._solve_cphf_zvector(
        b, c, v, eo, ev, -rhs, tol=1e-11, max_iter=80, backend="cpu",
    )
    assert ok and steps > 0
    assert calls == [False] + [2 * occ <= b.shape[1]] * steps + [False]
    defect = np.linalg.norm(h @ z.ravel() - rhs.ravel(), ord=np.inf)
    assert defect <= 1e-11
    assert residual == pytest.approx(defect, abs=1e-14)
    np.testing.assert_allclose(z.ravel(), np.linalg.solve(h, rhs.ravel()), atol=5e-11, rtol=0)


def test_corrupted_trial_cannot_certify_itself(monkeypatch):
    b, c, v, eo, ev, rhs = _problem(3)
    original = grad._cphf_exchange_half
    monkeypatch.setattr(grad, "_cphf_exchange_half", lambda *a: original(*a) * 1.2)
    z, ok, _, residual = grad._solve_cphf_zvector(
        b, c, v, eo, ev, -rhs, tol=1e-11, max_iter=8,
    )
    half = v @ z @ c.T
    full = grad._ri_jk_response(b, half + half.T, backend="cpu")
    actual = np.max(np.abs((ev[:, None] - eo) * z + 2 * v.T @ full @ c - rhs))
    assert not ok and actual > 1e-11
    assert residual == pytest.approx(actual, abs=1e-14)


def test_suspect_curvature_is_rechecked_with_dense_exchange(monkeypatch):
    b, c, v, eo, ev, rhs = _problem(3)
    expected = grad._solve_cphf_zvector(b, c, v, eo, ev, -rhs, tol=1e-11, max_iter=40)
    original = grad._cphf_exchange_half
    calls = 0

    def faulty(*args):
        nonlocal calls
        calls += 1
        return np.full((len(c), len(c)), np.nan) if calls == 1 else original(*args)

    monkeypatch.setattr(grad, "_cphf_exchange_half", faulty)
    result = grad._solve_cphf_zvector(b, c, v, eo, ev, -rhs, tol=1e-11, max_iter=40)
    assert calls > 1 and result[1] and result[3] <= 1e-11
    np.testing.assert_allclose(result[0], expected[0], rtol=0, atol=1e-12)


@pytest.mark.gpu
def test_metal_candidate_and_cpu_match_for_identical_rhs(monkeypatch):
    b, c, v, eo, ev, rhs = _problem(4)
    problem = b, c, v, eo, ev, -rhs
    kwargs = dict(tol=1e-11, max_iter=80)
    cpu, ok, _, _ = grad._solve_cphf_zvector(*problem, **kwargs, backend="cpu")
    assert ok
    actions = []
    original = grad._ri_jk_response

    def track(*args, **options):
        actions.append("projected" if options.get("exchange_factors") else "full")
        return original(*args, **options)

    with metal_device(monkeypatch), grad.ClosedShellCPHFMetalOperator(b) as op:
        metal = op.response

        def candidate(matrix):
            actions.append("metal")
            return metal(matrix)

        monkeypatch.setattr(op, "response", candidate)
        monkeypatch.setattr(grad, "_ri_jk_response", track)
        z, ok, _, residual = grad._solve_cphf_zvector(
            *problem, **kwargs, backend="metal", metal_op=op,
        )
    assert ok and actions[0] == "metal" and actions[-1] == "full"
    assert actions.index("full") < actions.index("projected")
    half = v @ z @ c.T
    g = original(b, half + half.T, backend="cpu")
    actual = np.max(np.abs((ev[:, None] - eo) * z + 2 * (v.T @ g @ c) - rhs))
    assert actual <= kwargs["tol"] * max(1, np.max(np.abs(rhs)))
    assert residual == pytest.approx(actual, abs=1e-14)
    np.testing.assert_allclose(z, cpu, rtol=0, atol=2e-10)
