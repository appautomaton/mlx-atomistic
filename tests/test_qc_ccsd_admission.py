"""Test CCSD and perturbative triples admission with small CPU arrays."""

import weakref
from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import RICCSDTriplesAdmissionError, _ccsd_triples, ccsd
from mlx_atomistic.qc.rhf import RHFResult


@pytest.fixture
def reference():
    orbital_energies = np.array([-2.0, -1.0, 0.5, 1.0, 2.0])
    identity = np.eye(orbital_energies.size)
    rhf = RHFResult(
        converged=True,
        iterations=1,
        total_energy=-6.0,
        electronic_energy=-6.0,
        nuclear_repulsion_energy=0.0,
        orbital_energies=orbital_energies,
        mo_coefficients=identity,
        density_matrix=np.diag([2.0, 2.0, 0.0, 0.0, 0.0]),
        overlap_matrix=identity,
        fock_matrix=np.diag(orbital_energies),
        n_occ=2,
        n_mo=5,
        backend_used="cpu",
        gemm_info=(),
        max_diis_error=0.0,
    )
    return rhf, np.zeros((4, 5, 5))


def _unexpected(*args, **kwargs):
    pytest.fail("allocation ran before admission")


def test_ccsd_reuses_the_occupied_dressing_and_releases_it_before_the_ladder(
    reference, monkeypatch
):
    rhf, shape = reference
    factors = np.random.default_rng(7).normal(scale=0.08, size=shape.shape)
    factors = (factors + factors.transpose(0, 2, 1)) * 0.5
    transform = ccsd._transform_b_to_mo_blocks
    ladder = ccsd._contract_vvvv_ladder
    products = []
    counts = []

    class TrackedOV(np.ndarray):
        def __matmul__(self, rhs):
            result = np.asarray(self) @ rhs
            if self.shape == (4 * 2, 3) and rhs.shape == (3, 2):
                products.append(weakref.ref(result))
            return result

    def track_factors(*args, **kwargs):
        oo, ov, vv = transform(*args, **kwargs)
        return oo, ov.view(TrackedOV), vv

    def check_lifetime(*args):
        counts.append(len(products))
        assert all(product() is None for product in products)
        products.clear()
        return ladder(*args)

    monkeypatch.setattr(ccsd, "_transform_b_to_mo_blocks", track_factors)
    monkeypatch.setattr(ccsd, "_contract_vvvv_ladder", check_lifetime)
    result = ccsd.run_riccsd(rhf, b_tensor=factors)
    assert result.converged
    assert counts == [1] * (1 + result.iterations)


def test_correlation_factor_checks_shape_and_budget_before_staging(reference, monkeypatch):
    rhf, factors = reference
    single = factors.astype(np.float32)
    strided = factors.transpose(0, 2, 1)
    contiguous = np.ascontiguousarray

    def forbid_staging(value, *args, **kwargs):
        if value is single or value is strided:
            pytest.fail("copied a supplied tensor before admission")
        return contiguous(value, *args, **kwargs)

    def deny(*, additional_bytes):
        assert additional_bytes == factors.nbytes
        raise MemoryError("staging denied")

    monkeypatch.setattr(np, "ascontiguousarray", forbid_staging)
    monkeypatch.setattr(_admission, "admit", deny)
    assert ccsd._validate_rhf_and_resolve_b(rhf, None, factors)[-2] is factors
    with pytest.raises(ValueError, match="b_tensor must have shape"):
        ccsd.run_riccsd(rhf, b_tensor=single[:, :, :-1])
    for supplied in (single, strided):
        with pytest.raises(MemoryError, match="staging denied"):
            ccsd.run_riccsd(rhf, b_tensor=supplied)


def test_ccsd_denial_precedes_doubles_denominator(reference, monkeypatch):
    rhf, factors = reference

    class UnallocatedDenominator:
        __getitem__ = _unexpected

    def deny(*, additional_bytes, refresh):
        n_aux, o, v, history = 4, 2, 3, 3
        mo_bytes = 8 * n_aux * (o**2 + o * v + v**2)
        previous_forecast = mo_bytes + 8 * (o * v) ** 2 * (6 + 2 * history)
        assert additional_bytes > previous_forecast
        raise MemoryError("test headroom exhausted")

    def validated_gap(*args):
        sentinel = UnallocatedDenominator()
        return sentinel, sentinel, None, None

    monkeypatch.setattr(ccsd, "_build_fock_preconditioner", validated_gap)
    monkeypatch.setattr(_admission, "admit", deny)
    config = ccsd.RICCSDConfig(max_iterations=3, diis_space=3)
    with pytest.raises(MemoryError, match="headroom exhausted"):
        ccsd.run_riccsd(rhf, b_tensor=factors, config=config)


def test_direct_triples_denial_precedes_mo_factor_transform(reference, monkeypatch):
    rhf, factors = reference
    result = ccsd.run_riccsd(rhf, b_tensor=factors)
    assert result.converged

    def deny(*, additional_bytes, refresh):
        # Standalone (T) holds newly transformed MO blocks as well as its workspace.
        mo_bytes = 8 * 4 * (2**2 + 2 * 3 + 3**2)
        assert additional_bytes > mo_bytes + 8 * 3**3
        raise MemoryError("test headroom exhausted")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(ccsd, "_transform_b_to_mo_blocks", _unexpected)
    with pytest.raises(MemoryError, match="headroom exhausted"):
        ccsd.compute_riccsd_triples(result, rhf, b_tensor=factors)


@pytest.mark.parametrize("rotate", [False, True])
def test_included_triples_peak_denied_before_ccsd(reference, monkeypatch, rotate):
    rhf, factors = reference
    if rotate:
        fock = rhf.fock_matrix.copy()
        fock[0, 1] = fock[1, 0] = 0.1
        rhf = replace(rhf, fock_matrix=fock)
    mo_bytes = 8 * 4 * (2**2 + 2 * 3 + 3**2)
    amplitudes_and_ovov = 8 * (6 + 2 * 6**2)
    scratch = 1 << 20

    def forecast(n_aux, occ, virt, *, has_ovov, rotate):
        assert (n_aux, occ, virt, has_ovov, rotate) == (4, 2, 3, True, expect_rotation)
        return scratch

    def deny(*, additional_bytes, refresh):
        assert additional_bytes == mo_bytes + amplitudes_and_ovov + scratch
        raise MemoryError("test headroom exhausted")

    expect_rotation = rotate
    monkeypatch.setattr(ccsd, "_triples_workspace_bytes", forecast)
    monkeypatch.setattr(ccsd, "_transform_b_to_mo_blocks", _unexpected)
    monkeypatch.setattr(_admission, "admit", deny)
    with pytest.raises(MemoryError, match="headroom exhausted"):
        ccsd.run_riccsd(rhf, b_tensor=factors, config=ccsd.RICCSDConfig(include_triples=True))


def test_smaller_triples_workspace_reuses_the_iteration_peak(reference, monkeypatch):
    rhf, factors = reference
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda **kw: requests.append(kw["additional_bytes"])
    )
    config = ccsd.RICCSDConfig(diis_space=12)
    reference_result = ccsd.run_riccsd(rhf, b_tensor=factors, config=config)
    result = ccsd.run_riccsd(rhf, b_tensor=factors, config=replace(config, include_triples=True))
    assert result.converged and result.triples_energy == 0
    assert result.correlation_energy == reference_result.correlation_energy
    assert requests == [requests[0], requests[0], 0]


def test_pressure_after_convergence_preserves_ccsd_for_separate_triples(reference, monkeypatch):
    rhf, shape = reference
    factors = np.random.default_rng(7).normal(scale=0.08, size=shape.shape)
    factors = (factors + factors.transpose(0, 2, 1)) * 0.5
    config = ccsd.RICCSDConfig(include_triples=True)
    complete = ccsd.run_riccsd(rhf, b_tensor=factors, config=config)
    assert complete.converged and abs(complete.triples_energy) > 1e-12
    requests = []

    def check(*, additional_bytes, refresh=False):
        requests.append((additional_bytes, refresh))
        if refresh:
            raise MemoryError("pressure")
        return 1 << 20

    with monkeypatch.context() as patch:
        patch.setattr(_admission, "admit", check)
        patch.setattr(ccsd, "compute_triples_from_mo", _unexpected)
        with pytest.raises(RICCSDTriplesAdmissionError, match="pressure") as caught:
            ccsd.run_riccsd(rhf, b_tensor=factors, config=config)
    assert len(requests) == 2 and requests[0][0] > 0 and requests[1] == (0, True)
    partial = caught.value.ccsd_result
    assert partial.converged and partial.triples_energy is None
    assert partial.total_energy == complete.rhf_energy + complete.correlation_energy
    np.testing.assert_array_equal(partial.t2, complete.t2)
    assert not partial.t2.flags.writeable
    correction = ccsd.compute_riccsd_triples(partial, rhf, b_tensor=factors)
    assert correction == pytest.approx(complete.triples_energy, abs=1e-14)


def test_pauli_forbidden_triples_skip_workspace(reference, monkeypatch):
    rhf, factors = reference
    monkeypatch.setattr(ccsd, "_triples_workspace_bytes", _unexpected)
    config = ccsd.RICCSDConfig(include_triples=True, n_frozen=1)
    assert ccsd.run_riccsd(rhf, b_tensor=factors, config=config).triples_energy == 0


def test_triples_lru_forecasts_three_cached_slices_and_incoming_slice(monkeypatch):
    shape = (4, 6, 7)
    opts = dict(has_ovov=True, rotate=False)
    full = _ccsd_triples._triples_workspace_bytes(*shape, **opts)
    monkeypatch.setattr(_ccsd_triples, "_TRIPLES_OVVV_CAP_BYTES", 1)
    limited = _ccsd_triples._triples_workspace_bytes(*shape, **opts)
    slice_bytes = 8 * shape[2] ** 3
    assert full - limited == (shape[1] - 4) * slice_bytes
    assert limited > 4 * slice_bytes


def test_rotated_chunked_ccsd_and_triples_request_growth_once(reference, monkeypatch):
    rhf, factor_shape = reference
    fock = rhf.fock_matrix.copy()
    fock[0, 1] = fock[1, 0] = 0.12
    fock[2, 3] = fock[3, 2] = 0.16
    rhf = replace(rhf, fock_matrix=fock)
    factors = np.random.default_rng(7).normal(scale=0.08, size=factor_shape.shape)
    factors = 0.5 * factors + 0.5 * factors.transpose(0, 2, 1)

    requests = []

    def grant(*, additional_bytes, refresh=False):
        requests.append(additional_bytes)
        return 1 << 20

    monkeypatch.setattr(_admission, "admit", grant)
    config = ccsd.RICCSDConfig(include_triples=True)
    full = ccsd.run_riccsd(rhf, b_tensor=factors, config=config)
    assert full.converged and full.iterations > 1
    assert len(requests) == 2 and requests[0] > 0 and requests[1] == 0

    requests.clear()
    monkeypatch.setattr(ccsd, "_CCSD_HALF_TRANSFORM_CAP_BYTES", 1)
    monkeypatch.setattr(ccsd, "_CCSD_VVVV_SCRATCH_CAP_BYTES", 1)
    monkeypatch.setattr(_ccsd_triples, "_TRIPLES_OVVV_CAP_BYTES", 1)
    tiled = ccsd.run_riccsd(rhf, b_tensor=factors, config=config)
    assert tiled.converged and len(requests) == 2 and requests[1] == 0
    assert tiled.correlation_energy == pytest.approx(full.correlation_energy, abs=1e-14)
    assert tiled.triples_energy == pytest.approx(full.triples_energy, abs=1e-14)

    requests.clear()
    direct = ccsd.compute_riccsd_triples(tiled, rhf, b_tensor=factors)
    assert len(requests) == 1
    assert direct == pytest.approx(tiled.triples_energy, abs=1e-14)
