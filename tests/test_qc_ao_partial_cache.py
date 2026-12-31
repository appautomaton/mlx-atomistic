"""Partial AO retention must leave quadrature, SCF and admission consistent."""

import weakref
from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic import _admission, qc
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc import mol_grids as grids
from mlx_atomistic.qc import mol_ks as ks


def _water(spin=0):
    return qc.MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 1.430428, 1.107157], [0.0, -1.430428, 1.107157]],
        unit="bohr", charge=spin, spin=spin,
    )


def _grid(mol):
    grid = qc.build_molecular_grid(
        mol, level="coarse", n_radial=20, angular_degree=11, prune=False, weight_cutoff=0,
    )
    assert grid.n_grid == 4320
    return grid


@pytest.mark.parametrize("config", [qc.RKSConfig, qc.UKSConfig])
def test_ao_budget_requires_a_nonnegative_integer(config):
    assert config().ao_cache_budget_bytes is None
    assert type(config(ao_cache_budget_bytes=np.int64(0)).ao_cache_budget_bytes) is int
    for invalid in (True, np.bool_(False), 2.5, -1, "0", 2j):
        with pytest.raises(ValueError, match="ao_cache_budget_bytes"):
            config(ao_cache_budget_bytes=invalid)


def test_default_does_not_partially_cache_an_oversized_grid(monkeypatch):
    mol = _water()
    basis = qc.load_basis(mol, "sto-3g")
    grid = _grid(mol)
    spec = ks.resolve_functional("pbe")
    budget = 2048 * basis.n_ao * 4 * 8
    # Exercise the default cutoff with a small fixture.
    monkeypatch.setattr(ks, "_AO_CACHE_BUDGET_BYTES", budget)
    assert ks._scf_grid_plan(basis, grid, spec, None).retained_points == 0
    assert ks._scf_grid_plan(basis, grid, spec, budget).retained_points == 2048


def test_xc_workspace_includes_two_host_panels_and_padded_device_shapes():
    # Shape arithmetic only. No accelerator is required.
    n = points = 65
    host = _memory._xc_workspace_bytes(n, points, channels=2, gga=True, metal=False)
    device = _memory._xc_workspace_bytes(n, points, channels=2, gga=True, metal=True)
    assert host >= 8 * (6 * n**2 + 2 * n * points)
    # Both GEMM output dimensions pad to 128, with two inputs and an output.
    assert device - host >= 4 * (2 * 128 * n + 128**2)


@pytest.mark.parametrize("spin", [0, 1], ids=["rks", "uks-doublet"])
def test_complete_solve_reuses_whole_batches_without_changing_results(monkeypatch, spin):
    mol = _water(spin)
    basis = qc.load_basis(mol, "sto-3g")
    grid = _grid(mol)
    config, solve, builder = (
        (qc.UKSConfig, qc.run_ri_uks, "build_vxc_matrix_uks") if spin
        else (qc.RKSConfig, qc.run_ri_rks, "build_vxc_matrix")
    )
    row = basis.n_ao * 4 * 8
    chunk = 2048 * row
    total = grid.n_grid * row
    original_eval = grids.eval_ao_on_grid
    original_xc = getattr(ks, builder)
    live = []
    peaks = []
    passes = []

    def evaluate(*args, **kwargs):
        block = original_eval(*args, **kwargs)
        live.append(weakref.ref(block))
        peaks.append(sum(a.nbytes for ref in live if (a := ref()) is not None))
        return block

    def observe(*args, **kwargs):
        chunks = kwargs["ao_cache"].cached_chunks or ()
        passes.append(sum(a.nbytes for _, a in chunks))
        return original_xc(*args, **kwargs)

    monkeypatch.setattr(grids, "eval_ao_on_grid", evaluate)
    monkeypatch.setattr(ks, builder, observe)
    reference = None
    for budget, kept in ((None, 3), (0, 0), (chunk - 1, 0), (chunk, 1), (total - 1, 2), (total, 3)):
        live.clear()
        peaks.clear()
        passes.clear()
        result = solve(
            mol, basis, grid=grid, aux_basis="def2-svp-jkfit", eri_backend="cpu",
            config=config(functional="cam-b3lyp", backend="cpu", ao_cache_budget_bytes=budget),
        )
        assert result.converged and result.eri_precision == "fp64"
        assert result.backend_used == result.grid_backend_used == "cpu"
        if reference is None:
            reference = result
        assert result.iterations == reference.iterations
        assert result == reference
        assert len(passes) > 1 and set(passes) == {min(kept * chunk, total)}
        assert len(live) == kept + (3 - kept) * len(passes)
        assert max(peaks) == min((kept + 1) * chunk, total)
        assert all(ref() is None for ref in live)


@pytest.mark.parametrize("spin", [0, 1], ids=["rks", "uks"])
def test_scf_reserves_resident_rolling_and_xc_work_together_before_any_ao(monkeypatch, spin):
    mol = _water(spin)
    basis = qc.load_basis(mol, "sto-3g")
    grid = _grid(mol)
    ri = qc.build_ri_integrals(mol, basis, aux_basis="def2-svp-jkfit", eri_backend="cpu")
    n = basis.n_ao
    chunk = 2048 * n * 4 * 8
    total = grid.n_grid * n * 4 * 8
    requests = []

    def deny(planned_bytes, *, additional_bytes):
        assert planned_bytes == ri.b_tensor.nbytes + additional_bytes
        requests.append(additional_bytes)
        raise MemoryError("joint grid preflight")

    def forbidden(*args, **kwargs):
        pytest.fail("orbital or grid work before admission")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(grids, "eval_ao_on_grid", forbidden)
    monkeypatch.setattr(ks.scipy.linalg, "eigh", forbidden)
    config, solve = (qc.UKSConfig, qc.run_uks) if spin else (qc.RKSConfig, qc.run_rks)
    for budget in (0, chunk, total - 1, total, None):
        with pytest.raises(MemoryError, match="joint grid preflight"):
            solve(ri, basis, grid, config=config(backend="cpu", ao_cache_budget_bytes=budget))
    common = requests[0] - chunk
    scf = 8 * n**2 * (3 + (spin + 1) * (4 + 2 * 8))
    # Weighted AO and the gradient product coexist even on the cached path.
    assert common >= scf + 2 * 2048 * n * 8
    assert requests == [common + size for size in (chunk, 2 * chunk, total, total, total)]


@pytest.mark.parametrize("deriv", [0, 1])
def test_prefix_keeps_partition_exact_and_detects_relabeling(deriv):
    mol = _water()
    basis = qc.load_basis(mol, "sto-3g")
    grid = qc.build_molecular_grid(mol, n_radial=6, angular_degree=7)
    row = basis.n_ao * 8 * (4 if deriv else 1)
    chunk = 41
    budget = 2 * chunk * row
    full = qc.prepare_grid_ao_cache(basis, grid, deriv=deriv, chunk_size=chunk)
    legacy = qc.prepare_grid_ao_cache(
        basis, grid, deriv=deriv, chunk_size=chunk, cache_budget_bytes=budget,
    )
    assert not legacy.is_cached
    plan = grids._plan_grid_ao_cache(
        basis, grid, deriv=deriv, chunk_size=chunk, cache_budget_bytes=budget, allow_partial=True,
    )
    assert plan.peak_bytes == 3 * chunk * row
    _admission.admit(additional_bytes=plan.peak_bytes)
    partial = plan.materialize()
    assert len(partial.cached_chunks) == 2
    for weights, block in partial.cached_chunks:
        assert not block.flags.writeable and not weights.flags.writeable
        assert np.shares_memory(weights, grid.weights)
    for pending, expected in zip(partial.iter_batches(), full.iter_batches(), strict=True):
        np.testing.assert_array_equal(pending[0], expected[0])
        np.testing.assert_array_equal(pending[1], expected[1])

    other = replace(basis.shells[0], exponents=basis.shells[0].exponents * 0.8)
    changed = replace(basis, shells=(other, *basis.shells[1:]))
    doubled = replace(grid, weights=2 * grid.weights)
    for cache in (full, partial):
        for edit in (
            {"grid": doubled}, {"basis": changed}, {"deriv": 1 - deriv}, {"chunk_size": 7},
        ):
            with pytest.raises(ValueError, match="relabel"):
                replace(cache, **edit)
        assert replace(cache).cached_chunks is cache.cached_chunks
    # A stale cache supplied as-is must be ignored, including a same-width basis change.
    density = np.eye(basis.n_ao)
    for target, target_grid in ((basis, doubled), (changed, grid)):
        args = (target, target_grid, density, "pbe" if deriv else "lda")
        fresh = qc.build_vxc_matrix(*args)
        actual = qc.build_vxc_matrix(*args, ao_cache=partial)
        for observed, expected in zip(actual, fresh, strict=True):
            np.testing.assert_array_equal(observed, expected)
    if not deriv:
        # The cached values cannot supply the derivatives required by GGA.
        args = (basis, grid, density, "pbe")
        actual = qc.build_vxc_matrix(*args, ao_cache=partial)
        for observed, expected in zip(actual, qc.build_vxc_matrix(*args), strict=True):
            np.testing.assert_array_equal(observed, expected)
    moved = replace(grid, atom_positions_bohr=grid.atom_positions_bohr + 0.01)
    with pytest.raises(ValueError, match="different geometry"):
        qc.build_vxc_matrix(basis, moved, density, "pbe", ao_cache=partial)


def test_custom_batches_are_complete_and_streaming_replace_remains_supported(monkeypatch):
    mol = _water()
    basis = qc.load_basis(mol, "sto-3g")
    grid = _grid(mol)
    block = grids.eval_ao_on_grid(basis, grid.coords_bohr[:2], deriv=0)
    block.setflags(write=False)
    supplied = ((grid.weights[:2], block),)
    cache = grids.GridAOCache(basis, grid, 0, 4, supplied)
    stream = qc.prepare_grid_ao_cache(basis, grid, deriv=0, cache_budget_bytes=0)
    changed = replace(grid, weights=2 * grid.weights)
    assert replace(stream, grid=changed).grid is changed
    monkeypatch.setattr(grids, "eval_ao_on_grid", lambda *a, **kw: pytest.fail("implicit suffix"))
    assert tuple(cache.iter_batches()) == supplied
