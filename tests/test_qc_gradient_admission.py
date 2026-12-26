"""Check that gradients of supplied results admit their large arrays once per phase."""

from __future__ import annotations

import math
import sys
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import (
    MolecularSystem,
    _grad_metal,
    build_ri_integrals,
    excited_grad,
    grad,
    load_basis,
    mol_ks_grad,
    mol_tda_grad,
    run_rhf,
    run_ri_cis,
    run_uhf,
)
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    UKSConfig,
    build_ri_b_lr_tensor,
    run_rks,
    run_uks,
)
from mlx_atomistic.qc.mol_tddft import run_ri_tda

_MODULES = (grad, mol_ks_grad, excited_grad, mol_tda_grad)
_AUX, _AUX_MP2, _XC = "def2-svp-rifit", "def2-svp-jkfit", "cam-b3lyp"
_OMEGA = 0.33
_TIGHT = {"energy_tol": 1e-11, "density_tol": 1e-9, "grad_tol": 1e-9, "max_iterations": 200}


class _Phases:
    """Record each gradient admission and the arrays that its builds leave alive."""

    def __init__(self, deny_at: int = 0) -> None:
        self.deny_at = deny_at
        self.requests: list[int] = []
        self.lr_rebuilds: list[int] = []
        self.live: list[int] = []
        self.builds: list[tuple[str, int]] = []
        self._built: list[weakref.ref] = []

    def admit(self, planned_bytes=0, *, additional_bytes=0, refresh=False) -> int:
        caller = sys._getframe(1)
        if caller.f_code.co_name == "_prepare_lr_factor_and_b":
            self.lr_rebuilds.append(additional_bytes)
        elif caller.f_globals["__name__"] in {module.__name__ for module in _MODULES}:
            assert type(additional_bytes) is int
            assert planned_bytes == 0
            self.requests.append(additional_bytes)
            self.live.append(0)
            self._built.clear()
            if len(self.requests) == self.deny_at:
                raise MemoryError("insufficient headroom")
        return 1 << 40

    def watch(self, name, build):
        def watched(*args, **kwargs):
            self.builds.append((name, len(self.requests)))
            result = build(*args, **kwargs)
            arrays = result if isinstance(result, tuple) else (result,)
            self._built += map(weakref.ref, arrays)
            # A build may return the tensor it was given, so count each array once.
            alive = {id(array): array.nbytes for ref in self._built if (array := ref()) is not None}
            if self.live:
                self.live[-1] = max(self.live[-1], sum(alive.values()))
            return result

        return watched


@pytest.fixture
def small_blocks(monkeypatch):
    # One row per block leaves no slack in a request that could hide a missing tensor.
    for module in _MODULES:
        monkeypatch.setattr(module, "_GRAD_HOST_BUFFER_CAP_BYTES", 1)
    # The TDA response takes its whole workspace from this cap.
    monkeypatch.setattr(mol_tda_grad, "_GRAD_HOST_BUFFER_CAP_BYTES", 64 << 10)
    monkeypatch.setattr(grad, "_ERI3C_GRAD_SCRATCH_CAP_BYTES", 0)


def _system(symbols: str, spin: int) -> MolecularSystem:
    positions = [[0.0, 0.0, 0.22], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]][: len(symbols)]
    return MolecularSystem.from_positions(list(symbols), positions, spin=spin, unit="bohr")


@pytest.fixture(scope="module")
def solved():
    """Solve water and the hydroxyl radical once, on grids that only need to be consistent."""

    water, radical = _system("OHH", 0), _system("OH", 1)
    out = SimpleNamespace(water=water, radical=radical)
    for name, system in (("closed", water), ("open", radical)):
        basis, aux = load_basis(system, "def2-svp"), load_basis(system, _AUX)
        ints = build_ri_integrals(
            system, basis, aux_basis=aux, aux_basis_mp2=_AUX_MP2, eri_backend="cpu"
        )
        grid = build_molecular_grid(system, n_radial=12, angular_degree=11)
        ks = {
            "grid": grid,
            "functional": _XC,
            "b_tensor_lr": build_ri_b_lr_tensor(basis, aux, _OMEGA),
        }
        setattr(out, name, SimpleNamespace(basis=basis, aux=aux, ints=ints, ks=ks))
    closed, radical_data = out.closed, out.open
    out.rhf = run_rhf(closed.ints, config=grad._DEFAULT_GRAD_RHF_CONFIG)
    out.uhf = run_uhf(radical_data.ints, config=grad._DEFAULT_GRAD_UHF_CONFIG)
    out.cis = run_ri_cis(out.rhf, closed.ints, n_roots=3, basis=closed.basis, tol=1e-9)
    settings = {"functional": _XC, **_TIGHT}
    out.rks = run_rks(
        closed.ints,
        closed.basis,
        config=RKSConfig(grid_level=closed.ks["grid"].level, **settings),
        **closed.ks,
    )
    out.uks = run_uks(
        radical_data.ints,
        radical_data.basis,
        config=UKSConfig(grid_level=radical_data.ks["grid"].level, **settings),
        **radical_data.ks,
    )
    out.tda = run_ri_tda(
        out.rks,
        closed.ints,
        system=water,
        basis=closed.basis,
        aux_basis=closed.aux,
        grid=closed.ks["grid"],
        b_lr_tensor=closed.ks["b_tensor_lr"],
        n_roots=3,
        tol=1e-9,
    )
    return out


def _run(entry: str, data):
    closed = {"system": data.water, "basis": data.closed.basis, "aux_basis": data.closed.aux}
    closed |= {"integrals": data.closed.ints, "backend": "cpu"}
    opened = {"system": data.radical, "basis": data.open.basis, "aux_basis": data.open.aux}
    opened |= {"integrals": data.open.ints, "backend": "cpu"}
    if entry == "rhf":
        return grad.run_rhf_gradient(rhf_result=data.rhf, **closed)
    if entry == "uhf":
        return grad.run_uhf_gradient(uhf_result=data.uhf, **opened)
    if entry == "rimp2":
        return grad.run_rimp2_gradient(rhf_result=data.rhf, aux_basis_mp2=_AUX_MP2, **closed)
    if entry == "riump2":
        return grad.run_riump2_gradient(uhf_result=data.uhf, aux_basis_mp2=_AUX_MP2, **opened)
    if entry == "rks":
        return mol_ks_grad.run_rks_gradient(rks_result=data.rks, **closed, **data.closed.ks)
    if entry == "uks":
        return mol_ks_grad.run_uks_gradient(uks_result=data.uks, **opened, **data.open.ks)
    if entry == "cis":
        return excited_grad.run_ri_cis_gradient(rhf_result=data.rhf, cis_result=data.cis, **closed)
    return mol_tda_grad.run_ri_tda_gradient(
        rks_result=data.rks, tda_result=data.tda, grid_backend="cpu", **closed, **data.closed.ks
    )


# Each build is listed with the number of the phase that must have admitted it.
_BUILDS = {
    "rhf": [("_build_rhf_2e_densities", 1)],
    "uhf": [("_build_uhf_2e_densities", 1)],
    "rimp2": [
        ("_build_rhf_2e_densities", 1),
        ("_build_b_iap", 2),
        ("_build_mp2_separable_scf_densities", 3),
    ],
    "riump2": [
        ("_build_uhf_2e_densities", 1),
        ("_build_spin_b_iap", 2),
        ("_build_spin_b_iap", 2),
        ("_build_ump2_separable_scf_densities", 3),
    ],
    "rks": [("_build_rks_2e_densities", 1), ("_build_rks_lr_exchange_densities", 1)],
    "uks": [("_build_uks_2e_densities", 1), ("_build_uks_lr_exchange_densities", 1)],
    "cis": [
        ("_build_rhf_2e_densities", 1),
        ("_build_mp2_separable_scf_densities", 2),
        ("_build_cis_r_2e_densities", 2),
    ],
    "tda": [
        ("_build_rks_2e_densities", 1),
        ("_build_rks_lr_exchange_densities", 1),
        ("_build_tda_separable_2e_densities", 2),
        ("_build_tda_r_2e_densities", 2),
        ("_build_tda_separable_2e_densities", 2),
        ("_build_tda_r_2e_densities", 2),
    ],
}


@pytest.fixture
def phases(small_blocks, monkeypatch):
    """Watch every build, and skip the derivative contractions that follow them."""

    out = _Phases()
    monkeypatch.setattr(_admission, "admit", out.admit)
    watched = {name for builds in _BUILDS.values() for name, _ in builds}
    zeros = dict.fromkeys(
        (
            "_contract_eri_3c_gradient_with_schwarz",
            "contract_eri_3c_lr_gradient",
            "contract_eri_2c_gradient",
            "contract_eri_2c_lr_gradient",
        ),
        lambda *args, n_atoms, **kwargs: np.zeros((n_atoms, 3)),
    ) | dict.fromkeys(
        (
            "contract_xc_gradient_rks",
            "contract_xc_gradient_uks",
            "contract_tda_xc_gradient_rks",
        ),
        lambda system, *args, **kwargs: (np.zeros((system.n_atoms, 3)),) * 2,
    )
    for module in _MODULES:
        for name in watched & vars(module).keys():
            monkeypatch.setattr(module, name, out.watch(name, getattr(module, name)))
        for name in zeros.keys() & vars(module).keys():
            monkeypatch.setattr(module, name, zeros[name])
    return out


@pytest.mark.parametrize("entry", _BUILDS)
def test_supplied_results_admit_each_phase_once(entry, solved, phases):
    _run(entry, solved)
    assert phases.builds == _BUILDS[entry]
    assert len(phases.requests) == _BUILDS[entry][-1][1]
    for admitted, live in zip(phases.requests, phases.live, strict=True):
        assert 0 < live <= admitted
    # The supplied long-range factor omits metric modes, so its raw integrals are rebuilt.
    data = solved.open if entry == "uks" else solved.closed
    raw_bytes = 8 * data.aux.n_ao * data.basis.n_ao**2
    assert phases.lr_rebuilds == ([raw_bytes] if entry in ("rks", "uks", "tda") else [])


@pytest.mark.parametrize("entry", _BUILDS)
def test_denial_stops_before_the_builds_of_its_phase(entry, solved, phases):
    for phase in range(1, _BUILDS[entry][-1][1] + 1):
        phases.__init__(deny_at=phase)
        with pytest.raises(MemoryError, match="headroom"):
            _run(entry, solved)
        assert phases.builds == [build for build in _BUILDS[entry] if build[1] < phase]


def _size(*shape: int) -> int:
    return 8 * math.prod(shape)


def _metric(n_aux: int, n_drop: int) -> grad._MetricFactor:
    """Describe a factor by its dimensions, which is all that a request reads."""

    return grad._MetricFactor(
        mode="eigh" if n_drop else "cholesky",
        n_aux=n_aux,
        n_eff=n_aux - n_drop,
        chol=None,
        evals_keep=None,
        evecs_keep=None,
        evals_drop=np.zeros(n_drop) if n_drop else None,
        evecs_drop=None,
    )


@pytest.mark.parametrize("dropped", [False, True])
@pytest.mark.parametrize(
    ("n_aux", "n_ao", "n_occ"),
    [
        pytest.param(4000, 1000, 400, id="many blocks"),
        pytest.param(150, 60, 12, id="one block"),
    ],
)
def test_requests_cover_live_arrays_and_one_block(n_aux, n_ao, n_occ, dropped, monkeypatch):
    """Compare each request with arrays that its code holds at one time, by shape only."""

    n_drop = 10 if dropped else 0
    n_virt = n_ao - n_occ
    factor = _metric(n_aux, n_drop)
    assert factor.has_dropped is dropped
    b_shape = SimpleNamespace(shape=(factor.n_eff, n_ao, n_ao))
    gamma = _size(n_aux, n_ao, n_ao)
    occupied = _size(n_aux, n_occ, n_occ)
    half = _size(n_aux, n_ao, n_occ)
    pairs = _size(n_aux, n_occ, n_virt)
    kept_pairs = _size(factor.n_eff, n_occ, n_virt)
    # The derivative contraction follows each build and holds one block beside gamma_3c.
    derivative = grad._ERI3C_GRAD_SCRATCH_CAP_BYTES
    assert grad._scf_density_bytes(n_ao, factor) >= gamma + derivative
    assert grad._relaxed_density_bytes(n_ao, factor, n_occ) >= gamma + derivative
    monkeypatch.setattr(grad, "_ERI3C_GRAD_SCRATCH_CAP_BYTES", 0)

    # Every streamed loop takes at least this many rows of a dense AO block.
    rows = min(n_aux, grad._GRAD_HOST_BUFFER_CAP_BYTES // _size(n_ao, n_ao))
    block = _size(rows, n_ao, n_ao)

    # Factors, their metric solution, and either its contiguous copy or the raw and
    # projected factors of the dropped modes. An exchange block stays bound.
    scf = gamma + (4 * occupied + block if dropped else 3 * occupied + 2 * block)
    # Two dense products form gamma_3c. The dropped modes need four more half transforms.
    complete = max(2 * gamma + 3 * half, gamma + 3 * half + 2 * block)
    relaxed = max(complete, gamma + 7 * half + block) if dropped else complete
    # Pair factors, then the named blocks of both exchange terms. The last update adds a
    # third dense block, which is released before the dropped modes are projected.
    transition = 8 * pairs + 2 * block if dropped else 6 * pairs + 3 * block
    transition += _size(rows, n_ao, n_occ) + 3 * _size(rows, n_ao, n_virt)
    transition += _size(rows, n_occ, n_occ) + _size(rows, n_virt, n_virt)
    # The last MP2 exchange block stays bound through the separable build.
    pair_block = block + _size(rows, n_ao, n_occ)
    # Six named slices of one occupied orbital, and the last Lagrangian and response blocks.
    amplitudes = 3 * kept_pairs + 6 * _size(n_occ, n_virt, n_virt) + 2 * block
    if dropped:
        amplitudes += pairs + 2 * _size(n_drop, n_occ, n_virt)

    sizes = (n_ao, factor, n_occ, n_occ, n_virt)
    channel = (n_occ, n_virt)
    tda = mol_tda_grad._tda_density_bytes
    cases = {
        "semilocal": (grad._scf_density_bytes(n_ao, factor), gamma),
        "scf": (grad._scf_density_bytes(n_ao, factor, n_occ), scf),
        "relaxed": (grad._relaxed_density_bytes(n_ao, factor, n_occ), relaxed),
        "cis": (excited_grad._cis_density_bytes(*sizes), max(relaxed, gamma + transition)),
        "tda": (tda(*sizes, coulomb=True, exchange=True), max(3 * gamma, 2 * gamma + transition)),
        "tda semilocal": (tda(*sizes, coulomb=True, exchange=False), 3 * gamma),
        "tda long range": (tda(*sizes, coulomb=False, exchange=True), 2 * gamma + transition),
        "mp2 amplitudes": (grad._mp2_amplitude_bytes(b_shape, n_ao, factor, channel), amplitudes),
        "mp2 densities": (
            # A complete SCF metric keeps its slack from hiding the dropped MP2 modes.
            grad._mp2_density_bytes(n_ao, factor, _metric(n_aux, 0), (n_occ,), channel),
            gamma + (5 if dropped else 4) * kept_pairs + pair_block + complete,
        ),
    }
    for name, (admitted, live) in cases.items():
        # Charging every block, or all occupied orbitals at once, exceeds this allowance.
        assert live <= admitted <= live + 2 * gamma, name

    # Spins run in sequence, so the smaller channel adds no exchange factors.
    paired = grad._scf_density_bytes(n_ao, factor, n_occ, n_occ - 1)
    assert paired == grad._scf_density_bytes(n_ao, factor, n_occ)


def test_omitted_factors_are_admitted_before_they_are_rebuilt(phases, monkeypatch):
    system = _system("OH", 1)
    basis, aux = load_basis(system, "sto-3g"), load_basis(system, _AUX)
    monkeypatch.setattr(mol_ks_grad, "compute_eri_3c_lr", phases.watch("raw", _stop))
    with pytest.raises(_Stop):
        mol_ks_grad._prepare_lr_factor_and_b(
            basis, aux, _OMEGA, lindep=1e-12, screen_tol=1e-15, b_tensor_lr=None
        )
    raw = 8 * aux.n_ao * basis.n_ao**2
    blocks = 8 * 2 * min(aux.n_ao, 64) * basis.n_ao**2
    assert phases.lr_rebuilds == [2 * raw + blocks + 8 * aux.n_ao**2]

    factor = grad._factorize_metric_2c(np.eye(9), lindep=1e-12)
    grad._build_b_from_factor(np.eye(9), factor, np.ones((9, 4, 4)), lindep=1e-12)
    assert phases.requests == [8 * (2 * 9 * 16 + 2 * 9 * 16 + 3 * 81)]


class _Stop(Exception):
    pass


def _stop(*args, **kwargs):
    raise _Stop


def test_metal_uploads_are_admitted_once_without_using_the_gpu(monkeypatch):
    requests = []

    def record(planned_bytes=0, *, additional_bytes=0, refresh=False):
        requests.append(additional_bytes)
        return 1 << 40

    monkeypatch.setattr(_admission, "admit", record)
    monkeypatch.setattr(_grad_metal.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(_grad_metal, "bounded_qc_allocator", nullcontext)

    # A streamed operator holds two rows of the eight, plus exchange copies and AO matrices.
    b_tensor = np.zeros((8, 4, 4))
    options = {"resident_cap_bytes": 1, "stream_slab_bytes": 2 * 4 * 16}
    with _grad_metal.ClosedShellCPHFMetalOperator(b_tensor, **options) as operator:
        assert not operator.is_resident
        operator.response(np.zeros((4, 4)))
        operator.response(np.zeros((4, 4)))
    assert requests == [128 + 4 * 128 + 64 * 16]

    # Single precision skips compute_eri_3c, which admits the tensor on the other routes.
    system = _system("OH", 1)
    basis = load_basis(system, "sto-3g")
    raw = 8 * basis.n_ao**3

    def checked_metal(*args, **kwargs):
        assert requests == [raw]
        _admission.ensure_workspace(raw)  # The nested Metal builder reuses the same grant.

    monkeypatch.setattr(_grad_metal, "compute_eri_3c_metal", checked_metal)
    for precision in ("fp32", "fp64"):
        requests.clear()
        _grad_metal.compute_eri_3c_for_grad(basis, basis, precision=precision, backend="metal")
        assert requests == [raw]

    def deny(*, additional_bytes):
        raise MemoryError("insufficient headroom")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(_grad_metal, "bounded_qc_allocator", _stop)
    with pytest.raises(MemoryError, match="headroom"):
        _grad_metal.OpenShellCPHFMetalOperator(b_tensor)
