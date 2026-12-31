"""Verify stage-local Metal AO reuse, allocation and fallback contracts."""

from __future__ import annotations

import weakref
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, qc
from mlx_atomistic.qc import _grid_metal, mol_grids, mol_ks, mol_xc
from tests.helpers.metal import metal_device

_ROWS = 2048
_GGA = 7 * 4 * 4


def _water(spin=0):
    mol = qc.MolecularSystem.from_positions(
        ["O", "H", "H"], [[0, 0, 0], [0, -1.430428, 1.107157], [0, 1.430428, 1.107157]],
        unit="bohr", charge=spin, spin=spin,
    )
    basis = qc.load_basis(mol, "sto-3g")
    grid = qc.build_molecular_grid(
        mol, n_radial=20, angular_degree=11, prune=False, weight_cutoff=0,
    )
    assert basis.n_ao == 7 and grid.n_grid == 4320
    return mol, basis, grid


@pytest.mark.parametrize("config", [qc.RKSConfig, qc.UKSConfig])
def test_device_cache_budget_is_optional_and_nonnegative(config):
    assert config().ao_device_cache_budget_bytes == 0
    configured = config(ao_device_cache_budget_bytes=np.int64(111))
    assert type(configured.ao_device_cache_budget_bytes) is int
    for invalid in (-1, "2", 1.1, True, np.bool_(False), None):
        with pytest.raises(ValueError, match="ao_device_cache_budget_bytes"):
            config(ao_device_cache_budget_bytes=invalid)


@pytest.mark.parametrize("functional", ["lda", "pbe"])
def test_metal_and_host_prefixes_cover_disjoint_whole_chunks(functional):
    _, basis, grid = _water()
    spec = qc.resolve_functional(functional)
    row = _GGA if spec.is_gga else _GGA // 4
    block = row * _ROWS
    for d, h, kept_d, kept_total in (
        (block - 1, 0, 0, 0),
        (block, 2 * block - 1, _ROWS, _ROWS),
        (block, 2 * block, _ROWS, 2 * _ROWS),
        (grid.n_grid * row - 1, 0, 2 * _ROWS, 2 * _ROWS),
        (grid.n_grid * row - 1, 224 * 2 * row, 2 * _ROWS, grid.n_grid),
        (grid.n_grid * row, 0, grid.n_grid, grid.n_grid),
    ):
        plan = mol_ks._scf_grid_plan(basis, grid, spec, h, device_budget=d)
        assert (plan.device_points, plan.retained_points) == (kept_d, kept_total)
        assert plan.device_bytes == kept_d * row <= d
        assert plan.peak_bytes == (kept_total - kept_d + _ROWS) * 2 * row


@pytest.mark.parametrize("spin", [0, 1])
def test_scf_admits_device_payload_before_first_panel_and_ignores_it_on_cpu(monkeypatch, spin):
    mol, basis, grid = _water(spin)
    ints = qc.build_ri_integrals(mol, basis, aux_basis="def2-svp-jkfit", eri_backend="cpu")
    config, solve = (qc.UKSConfig, qc.run_uks) if spin else (qc.RKSConfig, qc.run_rks)
    requests = []

    def deny(planned_bytes, *, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("grid preflight")

    def unexpected(*args, **kwargs):
        pytest.fail("AO or Metal work preceded the joint reservation")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(mol_grids, "eval_ao_on_grid", unexpected)
    monkeypatch.setattr(_grid_metal, "_upload_ao_panel", unexpected)
    block = _ROWS * _GGA
    for selected in ("mlx_fp32", "cpu"):
        # Inspect both routes on Linux without invoking any Metal calculation.
        monkeypatch.setattr(mol_ks, "resolve_grid_backend", lambda _, route=selected: route)
        requests.clear()
        for budget in (0, block - 1, block, grid.n_grid * _GGA):
            cfg = config(
                backend="cpu", grid_backend="mlx_fp32", ao_cache_budget_bytes=0,
                ao_device_cache_budget_bytes=budget,
            )
            with pytest.raises(MemoryError, match="grid preflight"):
                solve(ints, basis, grid, config=cfg)
        offsets = [0, 0, block, grid.n_grid * _GGA] if selected == "mlx_fp32" else [0] * 4
        assert requests == [requests[0] + n for n in offsets]


@pytest.mark.gpu
@pytest.mark.parametrize("spin", [0, 1], ids=["restricted", "doublet"])
def test_metal_resident_grid_reuses_real_uploads_across_scf_passes(monkeypatch, spin):
    mol, basis, grid = _water(spin)
    config, solve = (qc.UKSConfig, qc.run_uks) if spin else (qc.RKSConfig, qc.run_rks)
    ints = qc.build_ri_integrals(mol, basis, aux_basis="def2-svp-jkfit", eri_backend="cpu")
    cfg = config(
        backend="cpu", grid_backend="mlx_fp32", functional="pbe",
        ao_cache_budget_bytes=0, energy_tol=1e-6, density_tol=1e-5, grad_tol=1e-5,
    )
    uploaded, contractions, batches = [], [], []
    upload = _grid_metal._upload_ao_panel
    contract = mol_xc._chunk_contract_ao_metal_fp32
    evaluate = mol_grids.eval_ao_on_grid

    def count_upload(ao, *, is_gga):
        assert mx.default_device() == mx.gpu
        uploaded.append(ao.shape[-2])
        return upload(ao, is_gga=is_gga)

    def count_evals(*args, **kwargs):
        value = evaluate(*args, **kwargs)
        batches.append(value.shape[-2])
        return value

    def count_contract(chi, *args, **kwargs):
        assert mx.default_device() == mx.gpu and chi.dtype == mx.float32
        contractions.append(chi.shape[0])
        return contract(chi, *args, **kwargs)

    monkeypatch.setattr(_grid_metal, "_upload_ao_panel", count_upload)
    monkeypatch.setattr(mol_grids, "eval_ao_on_grid", count_evals)
    monkeypatch.setattr(mol_xc, "_chunk_contract_ao_metal_fp32", count_contract)
    # The integrals and J/K are on the CPU. Grid dispatch must set its own stream.
    with metal_device(monkeypatch), mx.stream(mx.cpu):
        reference = None
        for budget, retained in ((0, 0), (_ROWS * _GGA, 1), (grid.n_grid * _GGA, 3)):
            uploaded.clear()
            contractions.clear()
            batches.clear()
            answer = solve(
                ints, basis, grid, config=replace(cfg, ao_device_cache_budget_bytes=budget),
            )
            assert mx.default_device() == mx.cpu
            assert answer.converged and answer.grid_backend_used == "mlx_fp32"
            if reference is None:
                reference = answer
            assert answer == reference
            passes = len(contractions) // (3 * (spin + 1))
            assert passes >= 2
            rows = [_ROWS, _ROWS, 224]
            assert uploaded == batches == rows[:retained] + rows[retained:] * passes
            assert contractions == [n for n in rows for _ in range(spin + 1)] * passes


@pytest.mark.gpu
def test_device_prefix_can_supply_lda_and_regenerate_host_precision(monkeypatch):
    _, basis, grid = _water()
    plan = mol_ks._scf_grid_plan(
        basis, grid, qc.resolve_functional("pbe"), 2 * _ROWS * _GGA,
        device_budget=_ROWS * _GGA,
    )
    _admission.admit(additional_bytes=plan.device_bytes + plan.peak_bytes)
    with metal_device(monkeypatch):
        cache = plan.materialize()
        assert len(cache.cached_chunks) == 1
        assert cache.cached_chunks[0][0].shape == (_ROWS,)
        with pytest.raises(ValueError, match="relabel"):
            replace(cache, grid=replace(grid, weights=2 * grid.weights))
        full = qc.prepare_grid_ao_cache(basis, grid, deriv=1)
        for actual, expected in zip(cache.iter_batches(), full.iter_batches(), strict=True):
            assert actual[1].dtype == np.float64
            np.testing.assert_array_equal(actual[1], expected[1])
        density = np.eye(basis.n_ao)
        for functional in ("lda", "pbe", "hf"):
            args = (basis, grid, density, functional)
            actual = qc.build_vxc_matrix(*args, ao_cache=cache, grid_backend="mlx_fp32")
            expected = qc.build_vxc_matrix(*args, ao_cache=full, grid_backend="mlx_fp32")
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)


@pytest.mark.gpu
def test_metal_grid_upload_error_restores_limits_and_drops_staging(monkeypatch):
    _, basis, grid = _water()
    plan = mol_ks._scf_grid_plan(
        basis, grid, qc.resolve_functional("pbe"), 0, device_budget=2 * _ROWS * _GGA,
    )
    upload = _grid_metal._upload_ao_panel
    previous_ao = []

    def fail(ao, **kwargs):
        assert mx.default_device() == mx.gpu
        if not previous_ao:
            previous_ao.append(weakref.ref(ao))
            return upload(ao, **kwargs)
        assert previous_ao[0]() is None
        raise MemoryError("panel upload")

    monkeypatch.setattr(_grid_metal, "_upload_ao_panel", fail)
    _admission.admit(additional_bytes=plan.device_bytes + plan.peak_bytes)
    with metal_device(monkeypatch), mx.stream(mx.cpu):
        previous = mx.set_cache_limit(8 << 20)
        try:
            with pytest.raises(MemoryError, match="panel upload"):
                plan.materialize()
            assert mx.default_device() == mx.cpu
        finally:
            assert mx.set_cache_limit(previous) == 8 << 20
