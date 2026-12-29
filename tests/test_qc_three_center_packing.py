"""Three-center density packing on CPU and in the Metal gradient driver."""

from __future__ import annotations

from itertools import pairwise
from weakref import ref

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.qc import MolecularSystem, load_basis
from mlx_atomistic.qc import _grad_metal as metal
from mlx_atomistic.qc import _gto_grad_kernels as kernels
from tests.helpers.metal import metal_device


def _bases(spherical):
    mol = MolecularSystem.from_positions(
        ["O", "H", "H"], [[0, 0, 0.1], [0, -0.74, 0.56], [0.03, 0.76, 0.6]], unit="angstrom"
    )
    return (
        load_basis(mol, "def2-svp", spherical=spherical),
        load_basis(mol, "def2-svp-jkfit", spherical=spherical),
    )


def _reference(gamma, subs, pairs, indices):
    """Use explicit shell slices, independently of the linear offsets in the driver."""
    rows = []
    for i, j in pairs:
        a = slice(subs[i].ao_start, subs[i].ao_stop)
        b = slice(subs[j].ao_start, subs[j].ao_stop)
        sym = 0.5 * (gamma[indices, a, b] + gamma[indices, b, a].swapaxes(1, 2))
        rows.append((1 if i == j else 2) * sym.reshape(len(indices), -1).T)
    # Match the original C-order output buffer so einsum sums along the same strides.
    return np.ascontiguousarray(np.stack(rows))


@pytest.mark.parametrize("spherical", [True, False])
@pytest.mark.parametrize(
    ("limit", "budget"), [(7, 1 << 20), (32768, 73 * 32 + 1), (32768, 1 << 20)]
)
def test_asymmetric_density_and_bounded_indices(spherical, limit, budget, monkeypatch):
    basis, _ = _bases(spherical)
    subs = kernels._expand_basis_grad(basis)
    rng = np.random.default_rng(232)
    gamma = rng.normal(size=(17, basis.n_ao, basis.n_ao))
    gamma.flags.writeable = False
    reads = []

    class Observed(np.ndarray):
        def __getitem__(self, key):
            if self.ndim == 1 and isinstance(key, np.ndarray):
                assert np.shares_memory(self, gamma)
                reads.append(key.size)
            return super().__getitem__(key)

    monkeypatch.setattr(kernels, "_GAMMA_GATHER_ENTRIES", limit)
    for pairs in kernels._group_shell_pairs_by_l_grad(subs).values():
        rows = kernels._ThreeCenterPairs(subs, pairs, basis.n_ao)
        # Reuse each AO map for different auxiliary orders and partial tiles.
        for q in (np.array([8, 3, 9, 0]), np.arange(16, -1, -1)):
            reads.clear()
            packed = rows.gather(gamma.view(Observed), q, budget)
            assert packed.flags.c_contiguous and not np.shares_memory(packed, gamma)
            assert max(reads) <= min(limit, budget // 32) and sum(reads) == 2 * packed.size
            np.testing.assert_array_equal(packed, _reference(gamma, subs, pairs, q))


@pytest.fixture
def packed_lifetime(monkeypatch):
    """Check the underlying storage because the CPU uses a reshaped view."""
    gather = kernels._ThreeCenterPairs.gather
    buffers = []

    def observed(*args):
        assert not buffers or buffers[-1]() is None
        result = gather(*args)
        buffers.append(ref(result.base if result.base is not None else result))
        return result

    monkeypatch.setattr(kernels._ThreeCenterPairs, "gather", observed)
    yield
    assert len(buffers) > 1 and buffers[-1]() is None


@pytest.mark.parametrize("lengths", [(1, 1, 1), (1, 5, 2, 1, 9, 3), (233,)])
def test_primitive_reduction_handles_mixed_contractions(lengths):
    values = np.random.default_rng(451).normal(size=(sum(lengths), 3, 5, 17))
    values.flags.writeable = False
    bounds = np.cumsum([0, *lengths])
    reduced = kernels._sum_pair_primitives(values, list(pairwise(bounds.tolist())))
    expected = np.add.reduceat(values, bounds[:-1], axis=0)
    np.testing.assert_allclose(reduced, expected, rtol=3e-14, atol=5e-14)
    assert np.shares_memory(reduced, values) == (max(lengths) == 1)


@pytest.mark.parametrize("spherical", [True, False])
def test_shifted_bra_rows_equal_direct_auxiliary_indices(spherical):
    for order, aux in ((0, 0), (1, 2), (3, 1), (4, 3), (7, 4)):
        table = kernels._tuv_add_table(order + 1, aux, ket_exact_deg=spherical)
        for axis in range(3):
            indices = kernels._tuv_add_table_shifted(
                order, 0, axis, bra_exact_deg=False, ket_exact_deg=True
            )[:, 0]
            direct = kernels._tuv_add_table_shifted(
                order, aux, axis, bra_exact_deg=False, ket_exact_deg=spherical
            )
            np.testing.assert_array_equal(table[indices], direct)


@pytest.mark.parametrize("spherical", [True, False])
@pytest.mark.usefixtures("packed_lifetime")
def test_cpu_gradient_matches_explicit_shell_slices(monkeypatch, spherical):
    basis, aux = _bases(spherical)
    rng = np.random.default_rng(567)
    # Exercise the public conversion to contiguous FP64 as well.
    gamma = rng.normal(size=(aux.n_ao, basis.n_ao, basis.n_ao)).swapaxes(1, 2)
    actual = kernels.contract_eri_3c_gradient(basis, aux, gamma, backend="cpu")

    class Explicit:
        def __init__(self, subs, pairs, n_ao):
            self.subs, self.pairs = subs, pairs

        def gather(self, gamma, auxiliary, chunk_bytes):
            return _reference(gamma, self.subs, self.pairs, auxiliary)

    monkeypatch.setattr(kernels, "_ThreeCenterPairs", Explicit)
    expected = kernels.contract_eri_3c_gradient(basis, aux, gamma, backend="cpu")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("spherical", [True, False])
@pytest.mark.usefixtures("packed_lifetime")
def test_metal_and_fallback_use_the_same_density(monkeypatch, spherical):
    basis, aux = _bases(spherical)
    gamma = np.random.default_rng(256).normal(size=(aux.n_ao, basis.n_ao, basis.n_ao))
    expected = kernels.contract_eri_3c_gradient(basis, aux, gamma, backend="cpu")
    factory = metal._eri3c_grad_sph_kernel if spherical else metal._eri3c_grad_cart_kernel
    fallback = metal._eval_eri3c_grad_bucket_cpu_f64
    launches = []
    fallbacks = []

    def observe(order):
        kernel = factory(order)

        def run(*args, **kwargs):
            assert kwargs["stream"] == mx.gpu and mx.default_device() == mx.gpu
            launches.append(order)
            return kernel(*args, **kwargs)

        return run

    def on_cpu(**kwargs):
        fallbacks.append(kwargs["l_ab"])
        return fallback(**kwargs)

    # Route low orders to the real kernels and higher ones to the FP64 fallback.
    monkeypatch.setattr(metal, "MAX_METAL_GRAD_L_TOT", 3)
    monkeypatch.setattr(metal, factory.__name__, observe)
    monkeypatch.setattr(metal, "_eval_eri3c_grad_bucket_cpu_f64", on_cpu)
    with metal_device(monkeypatch):
        actual = metal.contract_eri_3c_gradient_metal(basis, aux, gamma, chunk_bytes=128 << 10)
        zero = metal.contract_eri_3c_gradient_metal(
            basis, aux, np.zeros_like(gamma), chunk_bytes=128 << 10
        )
    assert launches and fallbacks
    np.testing.assert_array_equal(zero, np.zeros_like(zero))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
