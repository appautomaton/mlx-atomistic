"""Check fixed ADC(2) singles products against native streaming and CPU float64."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.qc import _excited_metal as metal
from mlx_atomistic.qc import excited
from tests.helpers.metal import metal_device


def test_cache_fits_existing_grant_or_streams(monkeypatch):
    # The occupied slab and RI dimensions from the 34-atom production case.
    no, nv, aux, slab = 53, 277, 1766, 16
    dim = no * nv
    retained = 8 * dim**2
    ov = 4 * aux * dim
    per_row = metal._ADC2_SLAB_BYTES_PER_ELEMENT * dim * nv
    workspace = per_row * slab + ov

    def plan(available=workspace, actions=0, solver=0):
        return metal._m11_cache_slab(
            no, nv, aux, available=available, actions=actions, solver=solver
        )

    width = plan()
    assert 0 < width < slab
    assert retained + width * per_row + ov <= workspace
    minimum = retained + per_row + ov
    assert plan(minimum) == 1
    assert plan(minimum - 1) == 0
    assert plan(actions=workspace - retained) == width
    assert plan(actions=workspace - retained + 1) == 0
    actions = 800 << 20
    solver = excited._adc2_iteration_bytes(dim, 2)
    assert plan(actions=actions, solver=solver) > 0
    assert plan(actions=actions, solver=workspace - retained - actions + 1) == 0
    assert plan(actions=actions, solver=excited._adc2_iteration_bytes(dim, dim)) == 0
    monkeypatch.setattr(metal, "_ADC2_M11_CAP_BYTES", retained - 1)
    assert plan() == 0
    monkeypatch.setattr(metal, "_ADC2_M11_CAP_BYTES", retained)
    assert plan() == width


def _inputs():
    no, nv, aux = 7, 16, 13
    n = no + nv
    ground = SimpleNamespace(
        n_occ=no,
        n_mo=n,
        mo_coefficients=np.eye(n),
        orbital_energies=np.r_[-np.linspace(1.2, 0.2, no), np.linspace(0.1, 1.1, nv)],
    )
    raw = np.random.default_rng(47).normal(scale=0.03, size=(aux, n, n))
    ri = SimpleNamespace(b_tensor=raw + raw.transpose(0, 2, 1), b_tensor_mp2=None)
    return ground, ri


@pytest.mark.gpu
@pytest.mark.parametrize("spin", ["singlet", "triplet"])
def test_metal_reuses_matrices_across_vectors_and_releases_them(monkeypatch, spin):
    ground, ri = _inputs()
    vectors = np.random.default_rng(76).normal(size=(3, 7, 16))
    with excited._ClosedShellADC2Context(
        ground, ri, n_frozen=0, spin_state=spin, backend="cpu"
    ) as cpu:
        reference = np.stack([cpu.apply_m11_2(v) for v in vectors])
    with (
        metal_device(monkeypatch),
        excited._ClosedShellADC2Context(
            ground, ri, n_frozen=0, spin_state=spin, backend="metal"
        ) as context,
    ):
        op = context._adc2_metal
        assert op is not None and op._m11_tiles is None
        op.bi_slab = 3
        built = []
        original = op._m11_matrices

        def trace(start, end):
            built.append((start, end))
            return original(start, end)

        monkeypatch.setattr(op, "_m11_matrices", trace)
        with monkeypatch.context() as patch:
            patch.setattr(metal, "_ADC2_M11_CAP_BYTES", 0)
            op._prepare_m11(solver_bytes=0)
            assert op._m11_tiles is None
            streamed = np.stack([context.apply_m11_2(v) for v in vectors])
            assert len(built) == 2 * len(vectors) * 3
        built.clear()
        op._prepare_m11(solver_bytes=0)
        op._prepare_m11(solver_bytes=0)
        assert op._m11_tiles is not None
        assert sum(a.nbytes for pair in op._m11_tiles for a in pair) == 8 * op.n_dim**2
        cached = np.stack([context.apply_m11_2(v) for v in vectors])
        mx.synchronize()
        assert built == [(0, 3), (3, 6), (6, 7)]
        np.testing.assert_allclose(cached, reference, rtol=0, atol=2e-6)
        np.testing.assert_allclose(cached, streamed, rtol=0, atol=2e-7)
    assert op._m11_tiles is None


@pytest.mark.gpu
def test_cache_respects_device_headroom_and_does_not_publish_partial_tiles(monkeypatch):
    with (
        metal_device(monkeypatch),
        excited._ClosedShellADC2Context(
            *_inputs(), n_frozen=0, spin_state="singlet", backend="metal"
        ) as context,
    ):
        op = context._adc2_metal
        assert op is not None
        original = op._m11_matrices
        calls = []

        def interrupt(start, end):
            calls.append((start, end))
            if len(calls) == 2:
                raise RuntimeError("interrupted build")
            return original(start, end)

        monkeypatch.setattr(op, "_m11_matrices", interrupt)
        with monkeypatch.context() as patch:
            patch.setattr(mx, "get_memory_limit", lambda: 1)
            op._prepare_m11(solver_bytes=0)
        with monkeypatch.context() as patch:
            patch.setattr(op, "_grant", 1)
            op._prepare_m11(solver_bytes=0)
        with monkeypatch.context() as patch:

            def unavailable():
                raise RuntimeError("allocator unavailable")

            patch.setattr(mx, "get_cache_memory", unavailable)
            op._prepare_m11(solver_bytes=0)
        assert not calls and op._m11_tiles is None
        with pytest.raises(RuntimeError, match="interrupted build") as failure:
            op._prepare_m11(solver_bytes=0)
        frame = next(f.frame for f in failure.traceback if f.name == "_prepare_m11")
        assert frame.f_locals["tiles"] == []
        assert op._m11_tiles is None
        op._prepare_m11(solver_bytes=0)
        alias = op._m11_tiles
        assert alias
        op.precompute_mp2_and_self_energies()
        assert op._m11_tiles is None and not alias


@pytest.mark.gpu
def test_retained_action_traceback_drops_lazy_tile_references(monkeypatch):
    def fail(*args):
        del args
        raise RuntimeError("interrupted evaluation")

    with metal_device(monkeypatch):
        with (
            pytest.raises(RuntimeError, match="interrupted evaluation") as failure,
            excited._ClosedShellADC2Context(
                *_inputs(), n_frozen=0, spin_state="singlet", backend="metal"
            ) as context,
        ):
            op = context._adc2_metal
            op._prepare_m11(solver_bytes=0)
            alias = op._m11_tiles
            assert alias
            with monkeypatch.context() as patch:
                patch.setattr(mx, "eval", fail)
                op.apply_m11_2(np.ones((7, 16)))
        assert not alias and op._m11_tiles is None
        frame = next(f.frame for f in failure.traceback if f.name == "apply_m11_2")
        assert {"tiles", "y1", "y2", "correction"}.isdisjoint(frame.f_locals)
