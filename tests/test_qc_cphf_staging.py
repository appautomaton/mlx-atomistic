"""Host staging of streamed closed-shell CPHF factors on Metal."""

import weakref

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.qc import _grad_metal, grad
from tests.helpers.metal import metal_device

pytestmark = pytest.mark.gpu

_N_AUX, _N_AO, _ROWS = 70, 60, 32
_PAGE = 16384  # Apple silicon page size.


def _inputs():
    rng = np.random.default_rng(29)
    b = rng.normal(scale=0.05, size=(_N_AUX, _N_AO, _N_AO))
    b += b.transpose(0, 2, 1)
    m = rng.normal(size=(_N_AO, _N_AO))
    return b, m + m.T


def _shifted(stage, offset):
    """Copy a stage into memory that starts ``offset`` bytes past a page."""

    raw = np.empty(stage.nbytes + 2 * _PAGE, dtype=np.uint8)
    skip = -raw.ctypes.data % _PAGE + offset
    out = raw[skip : skip + stage.nbytes].view(np.float32).reshape(stage.shape)
    out[...] = stage
    return out


class _Stages:
    """Record each staged slab and the separate Coulomb and exchange results."""

    def __init__(self, patch, caller, old=False, offset=None, spoil=False):
        self.caller, self.old, self.offset, self.spoil = caller, old, offset, spoil
        self.borrowed, self.rows, self.refs, self.j, self.k = [], 0, [], [], []
        self.convert = mx.asarray
        patch.setattr(mx, "asarray", self._asarray)
        for name, sink in (("_coulomb_slab_df_gpu", self.j), ("_exchange_slab_k_gpu", self.k)):
            patch.setattr(_grad_metal, name, self._keep(getattr(_grad_metal, name), sink))

    def _asarray(self, stage, **kwargs):
        mx.synchronize()
        assert all(ref() is None for ref in self.refs), "an earlier slab is still alive"
        assert stage.dtype == np.float32 and stage.flags.c_contiguous and stage.flags.owndata
        assert not np.shares_memory(stage, self.caller)
        if self.offset is not None:
            stage = _shifted(stage, self.offset)
        self.refs.append(weakref.ref(stage))
        out = (mx.array if self.old else self.convert)(stage, **kwargs)
        self.borrowed.append(bool(np.shares_memory(stage, np.asarray(out, copy=False))))
        if self.spoil:  # A slab must not see caller writes once it is staged.
            self.caller[self.rows : self.rows + len(stage)] = np.nan
        self.rows += len(stage)
        return out

    def _keep(self, original, sink):
        def call(*args, **kwargs):
            out = original(*args, **kwargs)
            sink.append(np.array(out, copy=True))
            return out

        return call


def _respond(monkeypatch, b, m, **options):
    with monkeypatch.context() as patch:
        stages = _Stages(patch, b, **options)
        with _grad_metal.ClosedShellCPHFMetalOperator(
            b, resident_cap_bytes=1, stream_slab_bytes=4 * _ROWS * _N_AO**2
        ) as operator:
            assert not operator.is_resident
            out = operator.response(m)
        mx.synchronize()
    assert stages.rows == _N_AUX and len(stages.refs) == 3
    assert all(ref() is None for ref in stages.refs)
    return out, stages


@pytest.mark.parametrize("scratch", [None, 4 * 10 * _N_AO**2], ids=["whole", "sub-slabs"])
def test_borrowed_slabs_match_the_old_copy_and_the_fallback(monkeypatch, scratch) -> None:
    b, m = _inputs()
    if scratch is not None:
        monkeypatch.setattr(_grad_metal, "_CPHF_EXCH_SCRATCH_CAP_BYTES", scratch)
    with metal_device(monkeypatch):
        old, reference = _respond(monkeypatch, b, m, old=True)
        assert not any(reference.borrowed)
        # MLX refuses a pointer that is not aligned to its item size and copies instead.
        for offset, borrowed in ((None, True), (4, True), (2, False)):
            out, stages = _respond(monkeypatch, b, m, offset=offset)
            assert stages.borrowed == [borrowed] * 3
            np.testing.assert_array_equal(out, old)
            for got, want in zip(stages.j + stages.k, reference.j + reference.k, strict=True):
                np.testing.assert_array_equal(got, want)

    unit = m / np.max(np.abs(m))
    j = np.sum(np.sum(reference.j, axis=0, dtype=np.float64), axis=-1).reshape(_N_AO, _N_AO)
    k = np.sum(reference.k, axis=0, dtype=np.float64)
    j_cpu = np.einsum("prs,p->rs", b, np.einsum("prs,rs->p", b, unit))
    k_cpu = np.einsum("prs,st,ptu->ru", b, unit, b, optimize=True)
    np.testing.assert_allclose(j, j_cpu, rtol=0, atol=1e-6 * np.max(np.abs(j_cpu)))
    np.testing.assert_allclose(k, k_cpu, rtol=0, atol=2e-6 * np.max(np.abs(k_cpu)))
    cpu = grad._ri_jk_response(b, m, backend="cpu")
    np.testing.assert_allclose(old, cpu, rtol=0, atol=2e-6 * np.max(np.abs(cpu)))


@pytest.mark.parametrize("layout", ["float64", "fortran", "strided", "float32"])
def test_staging_never_aliases_the_caller(monkeypatch, layout) -> None:
    b, m = _inputs()
    if layout == "fortran":
        b = np.asfortranarray(b)
    elif layout == "strided":
        b = np.repeat(b, 2, axis=0)[::2]
    elif layout == "float32":
        b = b.astype(np.float32)
    before = b.copy()
    with metal_device(monkeypatch):
        want, _ = _respond(monkeypatch, b, m)
        np.testing.assert_array_equal(b, before)
        got, stages = _respond(monkeypatch, b, m, spoil=True)
    assert np.isnan(b).all() and stages.borrowed == [True] * 3
    np.testing.assert_array_equal(got, want)
