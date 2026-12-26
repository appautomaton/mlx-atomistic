"""Check that QC allocator scopes never relax a stricter caller limit."""

from __future__ import annotations

import ast
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.qc import (
    MolecularSystem,
    _backend,
    _embedding_metal,
    _eri_metal,
    _grad_metal,
    _response_exec,
    build_molecular_grid,
    ensemble_spectroscopy,
    load_basis,
    mol_tda_grad,
    mol_tddft,
    mol_xc,
    periodic_embedding,
    polarizable_embedding,
)

QC_MEMORY = 8_000_000_000
QC_CACHE = 2_000_000_000
LOOSE = (50_000_000_000, 40_000_000_000)
STRICT = [(0, 0), (3_000_000, 1_000_000), (3_000_000, LOOSE[1]), (LOOSE[0], 1_000_000)]


class _Stop(Exception):
    pass


class _FakeLimits:
    """Hold MLX limits in memory and record every change."""

    def __init__(self, memory: int, cache: int) -> None:
        self.current = {"memory": memory, "cache": cache}
        self.changes: list[tuple[str, int]] = []
        self.fail_at: int | None = None

    def _set(self, name: str, limit: int) -> int:
        self.changes.append((name, limit))
        if len(self.changes) == self.fail_at:
            raise RuntimeError("allocator refused the limit")
        previous, self.current[name] = self.current[name], limit
        return previous

    @property
    def values(self) -> tuple[int, int]:
        return self.current["memory"], self.current["cache"]


@pytest.fixture
def fake_limits(monkeypatch) -> Callable[[tuple[int, int]], _FakeLimits]:
    def install(caller: tuple[int, int]) -> _FakeLimits:
        limits = _FakeLimits(*caller)
        monkeypatch.setattr(mx, "set_memory_limit", lambda value: limits._set("memory", value))
        monkeypatch.setattr(mx, "set_cache_limit", lambda value: limits._set("cache", value))
        monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
        monkeypatch.setattr(mx, "stream", lambda _target: nullcontext())
        monkeypatch.setattr(mx.metal, "is_available", lambda: True)
        monkeypatch.setattr(
            _backend, "_effective_qc_allocator_limits", lambda: (QC_MEMORY, QC_CACHE)
        )
        monkeypatch.setattr(_response_exec, "_exchange_uses_mpp", lambda _n_ao: False)
        return limits

    return install


def _stricter(caller: tuple[int, int], memory: int, cache: int) -> tuple[int, int]:
    return min(caller[0], memory), min(caller[1], cache)


@pytest.mark.parametrize("caller", [LOOSE, *STRICT])
def test_allocator_scope_uses_the_stricter_limit_and_restores_the_caller(fake_limits, caller):
    limits = fake_limits(caller)
    expected = _stricter(caller, QC_MEMORY, QC_CACHE)

    with _backend.bounded_qc_allocator():
        assert limits.values == expected
        with _backend.bounded_qc_allocator():
            assert limits.values == expected
        assert limits.values == expected
    assert limits.values == caller

    with pytest.raises(_Stop), _backend.bounded_qc_allocator():
        assert limits.values == expected
        raise _Stop
    assert limits.values == caller
    assert [name for name, _ in limits.changes[-2:]] == ["cache", "memory"]


@pytest.mark.parametrize("caller", [LOOSE, (3_000_000, 1_000_000)])
def test_allocator_scope_restores_the_caller_when_a_limit_change_fails(fake_limits, caller):
    limits = fake_limits(caller)
    with _backend.bounded_qc_allocator():
        acquired = len(limits.changes)

    # Every acquisition step can fail. The work must not start, and nothing may leak.
    for step in range(1, acquired + 1):
        limits = fake_limits(caller)
        limits.fail_at = step
        with pytest.raises(RuntimeError, match="refused"), _backend.bounded_qc_allocator():
            pytest.fail("work started without its limits")
        assert limits.values == caller


@pytest.mark.parametrize("missing", ["metal", "telemetry"])
def test_allocator_scope_changes_nothing_without_a_metal_allocator(
    fake_limits, monkeypatch, missing
):
    limits = fake_limits((3_000_000, 1_000_000))
    if missing == "metal":
        monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    else:

        def unavailable():
            raise RuntimeError("no allocator")

        monkeypatch.setattr(mx, "get_active_memory", unavailable)
    with _backend.bounded_qc_allocator(), _eri_metal._bounded_eri_metal_allocator(1):
        pass
    assert limits.changes == []


@pytest.mark.parametrize("caller", [LOOSE, *STRICT])
@pytest.mark.parametrize(
    ("guard", "bounds_memory", "cache"),
    [
        (lambda: _eri_metal._bounded_eri_metal_allocator(32 << 20), True, 128 << 20),
        (lambda: _embedding_metal._bounded_embedding_metal_allocator(1), True, 64 << 20),
        (lambda: _grad_metal._bounded_grad_metal_allocator(1 << 30), True, 256 << 20),
        (mol_tddft._metal_cache_guard, False, mol_tddft._METAL_CACHE_LIMIT_BYTES),
        (mol_tda_grad._metal_cache_guard, False, mol_tda_grad._METAL_CACHE_LIMIT_BYTES),
    ],
    ids=["eri", "embedding", "grad", "tddft", "tda_grad"],
)
def test_nested_guards_keep_the_strictest_limit(fake_limits, guard, bounds_memory, cache, caller):
    limits = fake_limits(caller)
    alone = _stricter(caller, QC_MEMORY if bounds_memory else caller[0], cache)
    with guard():
        assert limits.values == alone
    assert limits.values == caller

    outer = _stricter(caller, QC_MEMORY, QC_CACHE)
    with _backend.bounded_qc_allocator():
        with pytest.raises(_Stop), guard():
            assert limits.values == _stricter(outer, QC_MEMORY, cache)
            raise _Stop
        assert limits.values == outer
    assert limits.values == caller


@pytest.mark.parametrize("caller", [LOOSE, *STRICT])
def test_long_lived_executors_keep_the_strictest_limit_until_close(fake_limits, caller):
    limits = fake_limits(caller)
    b_tensor = np.zeros((2, 4, 4))
    response_cache = min(
        _response_exec._DEFAULT_METAL_CACHE_CAP_BYTES,
        _response_exec._DEFAULT_METAL_RESPONSE_WORKSPACE_BYTES,
    )
    outer = _stricter(caller, QC_MEMORY, QC_CACHE)

    # Two auxiliary functions exceed a one-byte cap, so the operator uploads nothing here.
    operator = _grad_metal.ClosedShellCPHFMetalOperator(b_tensor, resident_cap_bytes=1)
    assert limits.values == outer
    executor = _response_exec.RIMetalFP32ResponseExecutor(b_tensor)
    assert limits.current["memory"] == outer[0]
    assert limits.current["cache"] <= min(outer[1], response_cache)
    if caller[1] <= 1_000_000:
        assert limits.current["cache"] == caller[1]
    executor.close()
    assert limits.values == outer
    operator.close()
    assert limits.values == caller

    changes = len(limits.changes)
    executor.close()
    operator.close()
    assert len(limits.changes) == changes

    with pytest.raises(_Stop), _response_exec.RIMetalFP32ResponseExecutor(b_tensor):
        assert limits.current["cache"] <= min(caller[1], response_cache)
        raise _Stop
    assert limits.values == caller


def _vxc(spin: str) -> None:
    system = MolecularSystem.from_positions(["H", "H"], [[0, 0, 0], [0, 0, 1.4]], unit="bohr")
    basis = load_basis(system, "sto-3g")
    grid = build_molecular_grid(system, level="coarse", n_radial=4, angular_degree=3)
    density = np.full((2, 2), 0.3)
    if spin == "rks":
        mol_xc.build_vxc_matrix(basis, grid, density, "pbe", grid_backend="mlx_fp32")
    else:
        mol_xc.build_vxc_matrix_uks(basis, grid, density, density, "pbe", grid_backend="mlx_fp32")


def _ewald() -> None:
    periodic_embedding.compute_periodic_ewald_potential(
        12.0 * np.eye(3), [[1.0, 1.0, 1.0]], [1.0], [[6.0, 6.0, 6.0]], backend="mlx_fp32"
    )


def _dipole_solver() -> polarizable_embedding._PolarizableDipoleSolver:
    return polarizable_embedding._PolarizableDipoleSolver(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 9.0]]), np.full(2, 5.0), 0.39, backend="mlx_fp32"
    )


def _spectrum() -> None:
    frame = ensemble_spectroscopy.EnsembleFrameExcitation(
        frame_id="a",
        replica_id="r",
        energies_ev=np.array([2.5]),
        oscillator_strengths=np.array([0.5]),
        weight=1.0,
        tracked_bright_root=0,
    )
    ensemble_spectroscopy.evaluate_batched_ensemble_spectrum(
        [frame], np.linspace(400.0, 600.0, 8), backend="mlx_fp32"
    )


@pytest.mark.parametrize("caller", [LOOSE, *STRICT])
@pytest.mark.parametrize(
    ("run", "module", "kernel", "requested"),
    [
        (
            lambda: _vxc("rks"),
            mol_xc,
            "_chunk_density_and_grad_metal_fp32",
            mol_xc._GRID_METAL_CACHE_LIMIT_BYTES,
        ),
        (
            lambda: _vxc("uks"),
            mol_xc,
            "_chunk_density_and_grad_metal_fp32",
            mol_xc._GRID_METAL_CACHE_LIMIT_BYTES,
        ),
        (
            _ewald,
            periodic_embedding,
            "_ewald_real_mlx_fp32",
            periodic_embedding._EWALD_METAL_CACHE_LIMIT_BYTES,
        ),
        (
            _dipole_solver,
            polarizable_embedding,
            "_scan_dipole_stability_mlx_fp32",
            polarizable_embedding._POL_METAL_CACHE_LIMIT_BYTES,
        ),
        (
            _spectrum,
            ensemble_spectroscopy,
            "_gpu_gemm_fp32_nn",
            ensemble_spectroscopy._SPECTRUM_METAL_CACHE_LIMIT_BYTES,
        ),
    ],
    ids=["vxc_rks", "vxc_uks", "ewald", "dipole_setup", "spectrum"],
)
def test_inline_guards_keep_the_strictest_limit_during_gpu_work(
    fake_limits, monkeypatch, run, module, kernel, requested, caller
):
    limits = fake_limits(caller)
    seen = []

    def stop(*_args, **_kwargs):
        seen.append(limits.current["cache"])
        raise _Stop

    monkeypatch.setattr(module, kernel, stop)
    with pytest.raises(_Stop):
        run()
    # The spectrum may ask for less than its limit when the chunks are small.
    assert len(seen) == 1
    assert seen[0] <= min(caller[1], requested)
    if caller[1] <= 1_000_000:
        assert seen[0] == caller[1]
    else:
        assert seen[0] >= 1 << 20
    assert limits.values == caller


@pytest.mark.parametrize("caller", [LOOSE, *STRICT])
def test_dipole_solve_keeps_the_strictest_limit(fake_limits, monkeypatch, caller):
    limits = fake_limits(caller)
    monkeypatch.setattr(
        polarizable_embedding,
        "_scan_dipole_stability_mlx_fp32",
        lambda *_args, **_kwargs: (0.0, np.zeros(2)),
    )
    solver = _dipole_solver()
    assert limits.values == caller

    def stop(*_args, **_kwargs):
        assert limits.current["cache"] == min(
            caller[1], polarizable_embedding._POL_METAL_CACHE_LIMIT_BYTES
        )
        raise _Stop

    monkeypatch.setattr(polarizable_embedding, "_run_pcg_loop", stop)
    with pytest.raises(_Stop):
        solver.solve(np.ones((2, 3)), tol=1e-6, max_iter=5)
    assert limits.values == caller


def test_only_the_shared_scope_changes_mlx_limits():
    package = Path(_backend.__file__).parent
    direct = [
        f"{path.name}:{node.lineno}"
        for path in sorted(package.glob("*.py"))
        if path.name != "_backend.py"
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Attribute) and node.attr in {"set_cache_limit", "set_memory_limit"}
    ]
    assert direct == []
