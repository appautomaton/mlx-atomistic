"""Float64 refinement of Metal closed-shell CPHF candidates."""

import numpy as np
import pytest

import mlx_atomistic.qc.grad as grad
from mlx_atomistic.qc import (
    MolecularSystem,
    PointChargeField,
    RHFConfig,
    build_ri_integrals,
    load_basis,
    run_rhf,
    run_ri_cis,
    run_ri_cis_gradient,
)
from tests.helpers.metal import metal_device

_TOL = 1e-11


def _problem(exchange: float = 0.0):
    """Return a coupled 8 virtual by 4 occupied problem, indefinite for large ``exchange``."""

    rng = np.random.default_rng(17)
    b = rng.normal(scale=0.06, size=(9, 12, 12))
    b += b.transpose(0, 2, 1)
    b[0] += exchange * np.eye(12)
    c, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    eps = np.concatenate([-1.0 + 0.1 * np.arange(4), -0.1 + 0.25 * np.arange(8)])
    return b, c[:, :4], c[:, 4:], eps[:4], eps[4:], rng.normal(scale=0.1, size=(8, 4))


class _Float32Operator:
    """Evaluate the response in float64 and round it like a float32 device result."""

    def __init__(self, b, respond, *, bias=0.0, value_after=None):
        self.b, self.respond, self.bias, self.calls = b, respond, bias, 0
        self.value_after = value_after

    def response(self, matrix):
        self.calls += 1
        if self.value_after is not None and self.calls > self.value_after[0]:
            return np.full_like(matrix, self.value_after[1])
        exact = self.respond(self.b, matrix, backend="cpu") + self.bias * matrix
        return exact.astype(np.float32).astype(np.float64)


class _Spy:
    """Count true float64 responses and each recursive solve, with optional faults."""

    def __init__(self, monkeypatch, fault=None):
        self.respond, self.solve = grad._ri_jk_response, grad._solve_cphf_zvector
        self.fault, self.cpu_calls, self.refining, self.nested = fault, 0, False, []
        monkeypatch.setattr(grad, "_ri_jk_response", self._response)
        monkeypatch.setattr(grad, "_solve_cphf_zvector", self._nested)

    def _response(self, b, matrix, **kwargs):
        out = self.respond(b, matrix, **kwargs)
        if kwargs.get("metal_op") is None:
            self.cpu_calls += 1
            if self.refining and self.fault is not None:
                return self.fault(self.cpu_calls, matrix, out)
        return out

    def _nested(self, *args, **kwargs):
        self.refining = kwargs.get("start") is not None
        self.nested.append("refine" if self.refining else "cold")
        try:
            return self.solve(*args, **kwargs)
        finally:
            self.refining = False

    def run(self, problem, max_iter=100, **kwargs):
        """Solve from the outside, so only recursive solves enter ``nested``."""

        self.cpu_calls, self.nested = 0, []
        return self.solve(*problem, tol=_TOL, max_iter=max_iter, **kwargs), self.cpu_calls


def test_good_candidate_is_refined_with_fewer_true_responses(monkeypatch) -> None:
    problem = _problem()
    spy = _Spy(monkeypatch)
    (z_cpu, ok_cpu, n_cpu, _), calls_cpu = spy.run(problem, backend="cpu")
    assert ok_cpu and calls_cpu == n_cpu + 2 and spy.nested == []

    op = _Float32Operator(problem[0], spy.respond)
    (z, ok, n, residual), calls = spy.run(problem, backend="metal", metal_op=op)
    assert ok and residual <= _TOL and op.calls > 3
    assert spy.nested == ["refine"]
    # One certification, one response per refinement step and the final true residual.
    assert calls == n + 2 < calls_cpu
    np.testing.assert_allclose(z, z_cpu, rtol=0, atol=2e-10)

    b, c_occ, c_vir, eps_occ, eps_vir, lagrangian = problem
    half = c_vir @ z @ c_occ.T
    response = spy.respond(b, half + half.T, backend="cpu")
    left = (eps_vir[:, None] - eps_occ) * z + 2.0 * c_vir.T @ response @ c_occ
    assert np.max(np.abs(left + lagrangian)) <= _TOL


@pytest.mark.parametrize(
    "operator",
    [{"bias": 0.05}, {"value_after": (0, np.nan)}, {"value_after": (0, np.inf)}],
    ids=["biased", "nan", "inf"],
)
def test_poor_candidate_goes_straight_to_the_cold_solve(monkeypatch, operator) -> None:
    problem = _problem()
    spy = _Spy(monkeypatch)
    cold, calls_cpu = spy.run(problem, backend="cpu")
    op = _Float32Operator(problem[0], spy.respond, **operator)
    with np.errstate(invalid="ignore"):
        result, calls = spy.run(problem, backend="metal", metal_op=op)
    assert spy.nested == ["cold"]
    assert calls <= calls_cpu + 1
    np.testing.assert_array_equal(result[0], cold[0])
    assert result[1:] == cold[1:] and result[1]


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(lambda n, m, out: -100.0 * m, id="curvature"),
        pytest.param(lambda n, m, out: np.full_like(m, np.nan), id="nonfinite"),
        pytest.param(lambda n, m, out: out * (1.0 + 1e-2 * (-1) ** n), id="stalled"),
    ],
)
def test_failed_refinement_falls_back_to_the_cold_solve(monkeypatch, fault) -> None:
    problem = _problem()
    spy = _Spy(monkeypatch, fault)
    cold, _ = spy.run(problem, backend="cpu")
    op = _Float32Operator(problem[0], spy.respond)
    result, _ = spy.run(problem, backend="metal", metal_op=op)
    assert spy.nested == ["refine", "cold"]
    np.testing.assert_array_equal(result[0], cold[0])
    assert result[1:] == cold[1:] and result[1]


def test_unrelated_errors_propagate_from_refinement(monkeypatch) -> None:
    def fault(n, matrix, out):
        raise ValueError("unrelated")

    problem = _problem()
    spy = _Spy(monkeypatch, fault)
    op = _Float32Operator(problem[0], spy.respond)
    with pytest.raises(ValueError, match="unrelated"):
        spy.run(problem, backend="metal", metal_op=op)
    assert spy.nested == ["refine"]


def test_nonfinite_metal_step_keeps_the_last_finite_candidate(monkeypatch) -> None:
    problem = _problem()
    spy = _Spy(monkeypatch)
    (z_cpu, *_), _ = spy.run(problem, backend="cpu")
    for good_calls, route in ((2, "cold"), (9, "refine")):
        op = _Float32Operator(problem[0], spy.respond, value_after=(good_calls, np.nan))
        (z, ok, _, residual), _ = spy.run(problem, backend="metal", metal_op=op)
        assert op.calls == good_calls + 1 and spy.nested == [route]
        assert ok and residual <= _TOL
        np.testing.assert_allclose(z, z_cpu, rtol=0, atol=2e-10)


def test_iteration_budget_still_limits_each_solve(monkeypatch) -> None:
    problem = _problem()
    spy = _Spy(monkeypatch)
    op = _Float32Operator(problem[0], spy.respond)
    (_, ok, n, residual), calls = spy.run(problem, max_iter=2, backend="metal", metal_op=op)
    assert not ok and residual > _TOL and n == 2 and op.calls == 3
    assert calls <= 1 + 2 * (2 + 2)


def test_refinement_never_hides_an_indefinite_hessian(monkeypatch) -> None:
    problem = _problem(exchange=1.0)
    spy = _Spy(monkeypatch)
    # Accept any finite candidate, so only the GMRES rule can prevent refinement.
    monkeypatch.setattr(grad, "_CPHF_REFINE_RESIDUAL", np.inf)
    with pytest.raises(ValueError, match="not positive definite"):
        spy.run(problem, backend="cpu")
    op = _Float32Operator(problem[0], spy.respond)
    with pytest.raises(ValueError, match="not positive definite"):
        spy.run(problem, backend="metal", metal_op=op)
    assert spy.nested == ["cold"]


@pytest.mark.gpu
def test_metal_ri_cis_gradient_refines_and_matches_cpu(monkeypatch) -> None:
    water = MolecularSystem.from_positions(
        ["O", "H", "H"], [[0.0, 0.0, 0.0], [0.96, 0.02, 0.0], [-0.25, 0.92, 0.03]], unit="angstrom"
    )
    field = PointChargeField.from_angstrom(
        [[3.1, 0.4, 0.2], [-2.2, -2.4, 0.9], [0.3, 3.4, -1.1]], [0.4, -0.6, 0.2]
    )
    basis = load_basis(water, "def2-svp")
    aux = "def2-svp-jkfit"
    ri = build_ri_integrals(water, basis, aux_basis=aux, point_charges=field)
    config = RHFConfig(max_iterations=150, energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    rhf = run_rhf(ri, config=config)
    cis = run_ri_cis(rhf, ri, basis=basis, n_roots=3, spin_state="singlet", tol=1e-10)
    results, counts = {}, {}
    with metal_device(monkeypatch):
        for name, limit in (("cpu", None), ("cold", 0.0), ("refined", 1e-3)):
            with monkeypatch.context() as patch:
                if limit is not None:
                    patch.setattr(grad, "_CPHF_REFINE_RESIDUAL", limit)
                spy = _Spy(patch)
                results[name] = run_ri_cis_gradient(
                    water, basis, state_index=1, spin_state="singlet", aux_basis=aux,
                    point_charges=field, rhf_result=rhf, cis_result=cis, integrals=ri,
                    backend="cpu" if name == "cpu" else "metal",
                )  # fmt: skip
                counts[name] = spy.cpu_calls, spy.nested
    assert counts["cold"][1] == ["cold"] and counts["refined"][1] == ["refine"]
    assert counts["refined"][0] < counts["cold"][0]
    refined, cold, cpu = results["refined"], results["cold"], results["cpu"]
    assert refined.cphf_converged and refined.cphf_residual <= _TOL
    for field_name in ("gradient", "mm_gradient"):
        got = getattr(refined, field_name)
        # Both routes share the float32 derivative kernels, which round a changed density.
        np.testing.assert_allclose(got, getattr(cold, field_name), rtol=0, atol=1e-6)
        np.testing.assert_allclose(got, getattr(cpu, field_name), rtol=0, atol=5e-5)
