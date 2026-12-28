"""Focused CPU and Metal tests for fixed-density collinear spin band energies."""

from __future__ import annotations

import subprocess
import sys
import weakref
from dataclasses import replace
from math import erf, pi, sqrt

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.dft import (
    BandPath,
    GammaCenteredGrid,
    GTHProjectorChannel,
    KPoint,
    NonlocalProjectorData,
    PeriodicCollinearSpinConfig,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicFrozenDensity,
    PeriodicSCFConfig,
    PeriodicSpinBandChannelEnergies,
    PeriodicSpinBandEnergiesResult,
    PlaneWaveBasis,
    ProductionPBEExchangeCorrelation,
    ProductionSpinPBEExchangeCorrelation,
    PseudopotentialData,
    PseudopotentialFormat,
    RadialGrid,
    RuntimeObserver,
    run_periodic_band_structure,
    run_periodic_scf,
    run_periodic_spin_band_energies,
)
from mlx_atomistic.dft import _periodic_band as periodic_band_module
from mlx_atomistic.dft import periodic_gth as periodic_gth_module
from mlx_atomistic.dft import periodic_upf as periodic_upf_module
from mlx_atomistic.dft.grids import ReciprocalGrid
from mlx_atomistic.dft.potentials import hartree_potential
from tests.helpers.metal import metal_device

_Q_POINT = (0.125, -0.0625, 0.1875)
_MINUS_Q_POINT = (-0.125, 0.0625, -0.1875)

# Independent dense complex128 + Libxc 7.2.1 frozen-density labels from
# .agents/archive/dft-pbe-derivative.md#frozen-spin-spectra.
_ARCHIVE_UPF_GAMMA_UP = np.array([-0.25111579, 0.88004954, 0.94160196, 0.95928777])
_ARCHIVE_UPF_GAMMA_DOWN = np.array([-0.21721067, 0.93507217, 0.96027040, 0.98783656])
_ARCHIVE_UPF_Q_UP = np.array([-0.19480602, 0.59640955, 0.78979826, 0.84025799])
_ARCHIVE_UPF_Q_DOWN = np.array([-0.16092926, 0.63135374, 0.82367482, 0.87374817])

_ARCHIVE_GTH_GAMMA_UP = np.array([-0.40168414, -0.02476704, 0.30420450, 0.38957718])
_ARCHIVE_GTH_GAMMA_DOWN = np.array([-0.36137740, 0.09173074, 0.32000415, 0.40822743])
_ARCHIVE_GTH_Q_UP = np.array([-0.37321768, -0.06956839, 0.22754593, 0.31996690])
_ARCHIVE_GTH_Q_DOWN = np.array([-0.33319579, 0.03222844, 0.24425129, 0.34328318])


def _synthetic_upf_pseudo(*, with_core: bool) -> PseudopotentialData:
    r = np.linspace(0.0, 10.0, 501, dtype=np.float64)
    rab = np.full_like(r, 0.02)
    rab[0] = rab[-1] = 0.01
    local = np.array([-(2.0 / sqrt(pi)) if x == 0.0 else -(erf(x) / x) for x in r])
    beta = r * np.exp(-0.8 * r * r)
    core = (
        RadialGrid(r, 0.046 * np.exp(-0.38 * r * r), integration_weights=rab) if with_core else None
    )
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.UPF,
        valence_charge=1.0,
        local_grid=RadialGrid(r, local, integration_weights=rab),
        nonlocal_projectors=(
            NonlocalProjectorData(
                angular_momentum=0,
                values=tuple(float(v) for v in beta),
                radial_grid=RadialGrid(r, beta, integration_weights=rab),
                cutoff_radius=10.0,
                coupling=0.3,
            ),
        ),
        nonlocal_coupling_matrix=((0.3,),),
        core_charge_grid=core,
        metadata={
            "pseudo_type": "NC",
            "relativistic": "scalar",
            "is_ultrasoft": False,
            "is_paw": False,
            "has_so": False,
            "core_correction": with_core,
            "mesh_size": int(r.size),
        },
    )


def _upf_3ion_nlcc_system() -> PeriodicDFTSystem:
    cell = ((4.0, 0.0, 0.0), (1.0, 4.0, 0.0), (0.5, -0.5, 4.0))
    pos = (
        (5.0 / 8.0, 7.0 / 8.0, 1.0 / 8.0),
        (17.0 / 8.0, 14.0 / 8.0, 15.0 / 8.0),
        (3.0, 0.5, 23.0 / 8.0),
    )
    p_core, p_plain = _synthetic_upf_pseudo(with_core=True), _synthetic_upf_pseudo(with_core=False)
    return PeriodicDFTSystem(cell, (9, 9, 9), pos, pseudopotentials=(p_core, p_plain, p_plain))


def _gth_3ion_middle_system() -> PeriodicDFTSystem:
    cell = ((5.5, 0.0, 0.0), (0.25, 5.25, 0.0), (0.0, 0.5, 5.5))
    pos = ((1.0, 1.0, 0.875), (2.5, 1.25, 1.0), (3.125, 3.5, 3.25))
    local_h = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.2,
        gth_coefficients=(-4.17890044, 0.72446331),
        gth_channels=(),
        gth_local_only=True,
    )
    middle_h = replace(
        local_h, gth_local_only=False, gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),)
    )
    return PeriodicDFTSystem(cell, (11, 11, 11), pos, pseudopotentials=(local_h, middle_h, local_h))


def _local_gth_pseudo() -> PseudopotentialData:
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(),
        gth_local_only=True,
    )


def _spin_diis_config(magnetization: float = 1.0, *, max_iterations: int = 45) -> PeriodicSCFConfig:
    return PeriodicSCFConfig(
        max_iterations=max_iterations,
        min_iterations=2,
        density_tolerance=1.0e-5,
        energy_tolerance=1.0e-6,
        orbital_tolerance=1.0e-5,
        mixing_beta=0.6,
        mixer="spin_diis",
        spin=PeriodicCollinearSpinConfig(
            mode="fixed_magnetization",
            magnetization=magnetization,
            magnetization_mixing_beta=0.2,
        ),
        davidson=PeriodicDavidsonConfig(max_iterations=60, tolerance=1.0e-5, max_subspace_size=24),
    )


def _archive_path() -> BandPath:
    return BandPath(
        [
            KPoint((0.0, 0.0, 0.0), label="Γ_start", coordinate_system="reduced"),
            KPoint(_Q_POINT, label="Q", coordinate_system="reduced"),
            KPoint(_MINUS_Q_POINT, label="-Q", coordinate_system="reduced"),
            KPoint((0.0, 0.0, 0.0), label="Γ_end", coordinate_system="reduced"),
        ]
    )


def _dense_upf_q_oracle(
    system: PeriodicDFTSystem,
    scf_result,
    *,
    spin_averaged: bool = False,
    omit_core: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent dense complex128 channel eigensolve at Q from frozen densities."""

    grid = system.grid
    reciprocal = ReciprocalGrid.from_real_space(grid)
    gamma_basis = PlaneWaveBasis(grid, 5.0, reciprocal_grid=reciprocal)
    v_shared = periodic_upf_module.upf_local_potential_grid(
        system.pseudopotentials, gamma_basis, system.positions
    ) + hartree_potential(scf_result.density, grid)
    up_val = 0.5 * scf_result.density if spin_averaged else scf_result.spin_channels[0].density
    dn_val = 0.5 * scf_result.density if spin_averaged else scf_result.spin_channels[1].density
    if not omit_core:
        half_core = 0.5 * periodic_upf_module.upf_core_charge_density_grid(
            system.pseudopotentials, gamma_basis, system.positions
        )
        up_val, dn_val = (
            (up_val + half_core).astype(mx.float32),
            (dn_val + half_core).astype(mx.float32),
        )
    xc_res = ProductionSpinPBEExchangeCorrelation().evaluate(up_val, dn_val, grid)

    nx, ny, nz = grid.shape
    freqs = [np.fft.fftfreq(n, d=1.0 / n).round().astype(np.int64) for n in (nx, ny, nz)]
    mesh_g = np.stack(np.meshgrid(*freqs, indexing="ij"), axis=-1).reshape(-1, 3)
    recip_basis = 2.0 * pi * np.linalg.inv(np.asarray(grid.cell.matrix, dtype=np.float64)).T
    all_gk = (mesh_g.astype(np.float64) + np.asarray(_Q_POINT, dtype=np.float64)) @ recip_basis
    all_g2 = np.sum(all_gk * all_gk, axis=1)
    mask = 0.5 * all_g2 <= 5.0 + 1.0e-12
    int_g, g_plus_k, g2 = mesh_g[mask], all_gk[mask], all_g2[mask]
    radial = ((pi / 0.8) ** 1.5) * np.exp(-g2 / 3.2) / sqrt(4.0 * pi * float(grid.cell.volume))
    proj = radial[:, None] * np.exp(
        -1j * (g_plus_k @ np.asarray(system.positions, dtype=np.float64).T)
    )
    h_base = np.diag(0.5 * g2) + 0.3 * (proj @ proj.conj().T)
    dx = (int_g[:, None, 0] - int_g[None, :, 0]) % nx
    dy = (int_g[:, None, 1] - int_g[None, :, 1]) % ny
    dz = (int_g[:, None, 2] - int_g[None, :, 2]) % nz

    evals = []
    for v_xc in (xc_res.up_potential, xc_res.down_potential):
        v_rec = np.fft.fftn(np.asarray(v_shared + v_xc, dtype=np.float64)) / float(grid.size)
        h_mat = h_base + v_rec[dx, dy, dz]
        evals.append(np.linalg.eigvalsh(0.5 * (h_mat + h_mat.conj().T))[:4])
    return evals[0], evals[1]


@pytest.fixture(scope="module")
def upf_nlcc_3ion_scf():
    system = _upf_3ion_nlcc_system()
    scf = run_periodic_scf(
        system,
        cutoff_hartree=5.0,
        kpoint_mesh=GammaCenteredGrid((1, 1, 1)),
        n_bands=4,
        config=_spin_diis_config(magnetization=1.0),
    )
    assert scf.converged
    assert (scf._spin_mode, scf._hpsi_precision, scf._spin_xc_revision) == (
        "fixed_magnetization",
        "standard",
        "production-spin-pbe-v2",
    )
    return system, scf


@pytest.fixture(scope="module")
def gth_middle_3ion_scf():
    system = _gth_3ion_middle_system()
    scf = run_periodic_scf(
        system,
        cutoff_hartree=5.0,
        kpoint_mesh=GammaCenteredGrid((1, 1, 1)),
        n_bands=4,
        config=_spin_diis_config(magnetization=1.0),
    )
    assert scf.converged
    return system, scf


@pytest.fixture(scope="module")
def tiny_local_gth_scf():
    system = PeriodicDFTSystem((4.0, 4.0, 4.0), (6, 6, 6), ((2.0, 2.0, 2.0),), _local_gth_pseudo())
    scf = run_periodic_scf(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=GammaCenteredGrid((1, 1, 1)),
        n_bands=2,
        config=_spin_diis_config(magnetization=1.0, max_iterations=20),
    )
    assert scf.converged
    return system, scf


def test_spin_bands_upf_nlcc_archive_spectra_reuse_and_core_lifecycle(
    upf_nlcc_3ion_scf,
    monkeypatch,
):
    system, scf = upf_nlcc_3ion_scf
    band_cfg = PeriodicDavidsonConfig(max_iterations=60, tolerance=1.0e-6, max_subspace_size=24)
    snapshots = tuple(
        np.asarray(arr).copy()
        for arr in (
            scf.density,
            scf.spin_channels[0].density,
            scf.spin_channels[1].density,
            scf.magnetization_density,
        )
    )
    retained_core_before = scf._retained_nlcc_core
    assert retained_core_before is not None

    counts = {"xc": 0, "core": 0, "admit": 0}
    solved_lanes: list[tuple[str, ...]] = []
    orig_xc = ProductionSpinPBEExchangeCorrelation.evaluate
    orig_core = periodic_upf_module._upf_core_charge_density_grid_impl
    orig_admit = _admission.admit
    orig_solve = periodic_band_module._DavidsonEngine.solve

    def wrap_counter(key, fn):
        def _inner(*args, **kwargs):
            counts[key] += 1
            return fn(*args, **kwargs)

        return _inner

    def counted_solve(self, requests):
        solved_lanes.append(tuple(req.lane_id for req in requests))
        return orig_solve(self, requests)

    events: list[dict[str, object]] = []
    with monkeypatch.context() as scoped:
        scoped.setattr(
            ProductionSpinPBEExchangeCorrelation, "evaluate", wrap_counter("xc", orig_xc)
        )
        scoped.setattr(
            periodic_upf_module,
            "_upf_core_charge_density_grid_impl",
            wrap_counter("core", orig_core),
        )
        scoped.setattr(_admission, "admit", wrap_counter("admit", orig_admit))
        scoped.setattr(periodic_band_module._DavidsonEngine, "solve", counted_solve)
        bands = run_periodic_spin_band_energies(
            system,
            scf,
            _archive_path(),
            n_bands=4,
            guard_bands=1,
            config=band_cfg,
            observer=RuntimeObserver(callback=events.append),
        )

    assert isinstance(bands, PeriodicSpinBandEnergiesResult)
    assert isinstance(bands.up, PeriodicSpinBandChannelEnergies)
    assert isinstance(bands.down, PeriodicSpinBandChannelEnergies)
    assert (
        bands.n_bands,
        bands.guard_band_count,
        bands.up.occupied_band_count,
        bands.down.occupied_band_count,
    ) == (4, 1, 2, 1)
    assert bands.cutoff_hartree == pytest.approx(5.0)
    assert bands.source_system_fingerprint == system.fingerprint
    assert (bands.source_xc_functional, bands.source_spin_mode) == (
        "production-spin-pbe-v2",
        "fixed_magnetization",
    )
    assert bands.source_magnetization == pytest.approx(1.0, abs=1.0e-5)
    assert tuple(pt.label for pt in bands.kpoints) == ("Γ_start", "Q", "-Q", "Γ_end")
    assert not hasattr(bands, "points") and not hasattr(bands.up, "coefficients")
    payload = bands.to_dict()
    assert payload["self_consistency_iterations"] == 0
    assert "fermi_level" not in payload and "band_gap" not in payload

    assert counts == {"xc": 1, "core": 0, "admit": 1}
    assert sum(len(wave) for wave in solved_lanes) == 6 and len(solved_lanes) == 2
    completed = [
        ev for ev in events if ev["event"] == "band_kpoint" and ev["status"] == "completed"
    ]
    assert len(completed) == 8
    for channel in ("up", "down"):
        ch_done = [ev for ev in completed if ev["channel"] == channel]
        assert len(ch_done) == 4 and ch_done[3]["reused_from_point_index"] == 0

    up_ev = np.asarray(bands.up.eigenvalues, dtype=np.float64)
    dn_ev = np.asarray(bands.down.eigenvalues, dtype=np.float64)
    assert (
        float(mx.max(bands.up.residuals)) <= 1.0e-6
        and float(mx.max(bands.down.residuals)) <= 1.0e-6
    )

    np.testing.assert_allclose(up_ev[0], _ARCHIVE_UPF_GAMMA_UP, atol=1.0e-4)
    np.testing.assert_allclose(dn_ev[0], _ARCHIVE_UPF_GAMMA_DOWN, atol=1.0e-4)
    np.testing.assert_allclose(up_ev[1], _ARCHIVE_UPF_Q_UP, atol=1.0e-4)
    np.testing.assert_allclose(dn_ev[1], _ARCHIVE_UPF_Q_DOWN, atol=1.0e-4)
    np.testing.assert_array_equal(up_ev[0], up_ev[3])
    np.testing.assert_array_equal(dn_ev[0], dn_ev[3])
    np.testing.assert_allclose(up_ev[1], up_ev[2], atol=2.0e-5)
    np.testing.assert_allclose(dn_ev[1], dn_ev[2], atol=2.0e-5)

    # Check Γ against SCF within input-vs-output tolerance and Q against dense oracle.
    np.testing.assert_allclose(
        up_ev[0], np.asarray(scf.spin_channels[0].kpoints[0].eigen.eigenvalues), atol=2.0e-4
    )
    np.testing.assert_allclose(
        dn_ev[0], np.asarray(scf.spin_channels[1].kpoints[0].eigen.eigenvalues), atol=2.0e-4
    )
    dense_up, dense_dn = _dense_upf_q_oracle(system, scf)
    np.testing.assert_allclose(up_ev[1], dense_up, atol=5.0e-6)
    np.testing.assert_allclose(dn_ev[1], dense_dn, atol=5.0e-6)

    # Positive controls: spin-averaging or omitting core shifts Q levels strongly.
    avg_up, _ = _dense_upf_q_oracle(system, scf, spin_averaged=True)
    nocore_up, _ = _dense_upf_q_oracle(system, scf, omit_core=True)
    assert float(np.max(np.abs(up_ev[1] - avg_up))) > 1.5e-2
    assert float(np.max(np.abs(up_ev[1] - nocore_up))) > 3.5e-2

    for arr, before in zip(
        (
            scf.density,
            scf.spin_channels[0].density,
            scf.spin_channels[1].density,
            scf.magnetization_density,
        ),
        snapshots,
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(arr), before)
    assert scf._retained_nlcc_core is retained_core_before

    # Without retained core, core rebuilds once and matches retained-core energies.
    scf_no_cache = replace(scf)
    counts["core"] = 0
    with monkeypatch.context() as scoped:
        scoped.setattr(
            periodic_upf_module,
            "_upf_core_charge_density_grid_impl",
            wrap_counter("core", orig_core),
        )
        rebuilt = run_periodic_spin_band_energies(
            system,
            scf_no_cache,
            BandPath([KPoint(_Q_POINT, coordinate_system="reduced")]),
            n_bands=4,
            config=band_cfg,
        )
    assert counts["core"] == 1 and scf_no_cache._retained_nlcc_core is None
    np.testing.assert_allclose(np.asarray(rebuilt.up.eigenvalues[0]), up_ev[1], atol=2.0e-6)
    np.testing.assert_allclose(np.asarray(rebuilt.down.eigenvalues[0]), dn_ev[1], atol=2.0e-6)


def test_spin_bands_gth_middle_projector_archive_spectra(gth_middle_3ion_scf, monkeypatch):
    system, scf = gth_middle_3ion_scf
    cache_puts = 0
    orig_put = periodic_gth_module._ProjectorCache.put

    def counted_put(self, *args, **kwargs):
        nonlocal cache_puts
        cache_puts += 1
        return orig_put(self, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_gth_module._ProjectorCache, "put", counted_put)
        bands = run_periodic_spin_band_energies(
            system,
            scf,
            _archive_path(),
            n_bands=4,
            config=PeriodicDavidsonConfig(
                max_iterations=60, tolerance=1.0e-6, max_subspace_size=24
            ),
        )

    assert cache_puts == 3
    up_ev = np.asarray(bands.up.eigenvalues, dtype=np.float64)
    dn_ev = np.asarray(bands.down.eigenvalues, dtype=np.float64)
    assert (
        float(mx.max(bands.up.residuals)) <= 1.0e-6
        and float(mx.max(bands.down.residuals)) <= 1.0e-6
    )
    np.testing.assert_allclose(up_ev[0], _ARCHIVE_GTH_GAMMA_UP, atol=1.0e-4)
    np.testing.assert_allclose(dn_ev[0], _ARCHIVE_GTH_GAMMA_DOWN, atol=1.0e-4)
    np.testing.assert_allclose(up_ev[1], _ARCHIVE_GTH_Q_UP, atol=1.0e-4)
    np.testing.assert_allclose(dn_ev[1], _ARCHIVE_GTH_Q_DOWN, atol=1.0e-4)
    np.testing.assert_array_equal(up_ev[0], up_ev[3])
    np.testing.assert_array_equal(dn_ev[0], dn_ev[3])
    np.testing.assert_allclose(up_ev[1], up_ev[2], atol=2.0e-5)
    np.testing.assert_allclose(dn_ev[1], dn_ev[2], atol=2.0e-5)


def test_spin_bands_empty_minority_sign_reversal_zero_moment_and_all_local(
    tiny_local_gth_scf,
    monkeypatch,
):
    system, scf_pos = tiny_local_gth_scf
    scf_neg = run_periodic_scf(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=GammaCenteredGrid((1, 1, 1)),
        n_bands=2,
        config=_spin_diis_config(magnetization=-1.0, max_iterations=20),
    )
    path = BandPath(
        [
            KPoint((0.0, 0.0, 0.0), label="Γ", coordinate_system="reduced"),
            KPoint((0.2, 0.0, 0.0), label="X", coordinate_system="reduced"),
        ]
    )
    band_cfg = PeriodicDavidsonConfig(max_iterations=40, tolerance=1.0e-5, max_subspace_size=16)

    cache_puts = 0
    orig_put = periodic_gth_module._ProjectorCache.put

    def counted_put(self, *args, **kwargs):
        nonlocal cache_puts
        cache_puts += 1
        return orig_put(self, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_gth_module._ProjectorCache, "put", counted_put)
        bands_pos = run_periodic_spin_band_energies(
            system, scf_pos, path, n_bands=2, config=band_cfg
        )
        bands_neg = run_periodic_spin_band_energies(
            system, scf_neg, path, n_bands=2, config=band_cfg
        )

    assert cache_puts == 0
    assert (bands_pos.up.occupied_band_count, bands_pos.down.occupied_band_count) == (1, 0)
    assert (bands_neg.up.occupied_band_count, bands_neg.down.occupied_band_count) == (0, 1)
    np.testing.assert_allclose(
        np.asarray(bands_pos.up.eigenvalues), np.asarray(bands_neg.down.eigenvalues), atol=2.0e-5
    )
    np.testing.assert_allclose(
        np.asarray(bands_pos.down.eigenvalues), np.asarray(bands_neg.up.eigenvalues), atol=2.0e-5
    )
    assert (
        float(
            np.max(
                np.abs(
                    np.asarray(bands_pos.up.eigenvalues) - np.asarray(bands_pos.down.eigenvalues)
                )
            )
        )
        > 0.1
    )

    # Zero-moment control matches unpolarized scalar bands.
    h2_sys = PeriodicDFTSystem(
        (5.0, 5.0, 5.0), (6, 6, 6), ((1.5, 2.5, 2.5), (3.5, 2.5, 2.5)), _local_gth_pseudo()
    )
    mesh = GammaCenteredGrid((1, 1, 1))
    scf_zero = run_periodic_scf(
        h2_sys,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh,
        n_bands=2,
        config=_spin_diis_config(0.0, max_iterations=25),
    )
    scf_scalar = run_periodic_scf(
        h2_sys,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh,
        n_bands=1,
        config=PeriodicSCFConfig(
            max_iterations=25,
            min_iterations=2,
            density_tolerance=1.0e-5,
            energy_tolerance=1.0e-6,
            orbital_tolerance=1.0e-5,
            davidson=band_cfg,
        ),
    )
    spin_zero = run_periodic_spin_band_energies(h2_sys, scf_zero, path, n_bands=2, config=band_cfg)
    scalar = run_periodic_band_structure(h2_sys, scf_scalar, path, n_bands=2, config=band_cfg)
    np.testing.assert_allclose(
        np.asarray(spin_zero.up.eigenvalues), np.asarray(spin_zero.down.eigenvalues), atol=2.0e-5
    )
    np.testing.assert_allclose(
        np.asarray(spin_zero.up.eigenvalues), np.asarray(scalar.eigenvalues), atol=5.0e-5
    )


def test_spin_bands_multi_wave_orbital_release_and_channel_diagnostics(
    tiny_local_gth_scf,
    monkeypatch,
):
    system, scf = tiny_local_gth_scf
    path = BandPath.line((0.0, 0.0, 0.0), (0.3, 0.1, 0.0), count=10, coordinate_system="reduced")
    cfg = PeriodicDavidsonConfig(max_iterations=40, tolerance=1.0e-5, max_subspace_size=16)
    multi = run_periodic_spin_band_energies(system, scf, path, n_bands=2, guard_bands=1, config=cfg)
    assert multi.up.eigenvalues.shape == (10, 2) and multi.down.eigenvalues.shape == (10, 2)

    # Verify prior-channel compact orbitals die before the next channel solves.
    up_orbital_refs: list[weakref.ref[object]] = []
    down_saw_live: list[bool] = []
    orig_solve = periodic_band_module._DavidsonEngine.solve

    def traced_solve(self, requests):
        lane_ids = [req.lane_id for req in requests]
        if any(lane_id.endswith(":down") for lane_id in lane_ids):
            down_saw_live.append(any(ref() is not None for ref in up_orbital_refs))
        outcome = orig_solve(self, requests)
        if any(lane_id.endswith(":up") for lane_id in lane_ids):
            for lane_id in lane_ids:
                compact = outcome.result_for(lane_id)._compact_coefficients
                if compact is not None:
                    up_orbital_refs.append(weakref.ref(compact))
        return outcome

    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_band_module._DavidsonEngine, "solve", traced_solve)
        single = run_periodic_spin_band_energies(
            system, scf, BandPath([path.points[9]]), n_bands=2, guard_bands=1, config=cfg
        )
    assert (
        up_orbital_refs
        and down_saw_live == [False]
        and all(ref() is None for ref in up_orbital_refs)
    )
    np.testing.assert_allclose(
        np.asarray(multi.up.eigenvalues[9]), np.asarray(single.up.eigenvalues[0]), atol=5.0e-5
    )
    np.testing.assert_allclose(
        np.asarray(multi.down.eigenvalues[9]), np.asarray(single.down.eigenvalues[0]), atol=5.0e-5
    )

    with pytest.raises(RuntimeError, match=r"spin (up|down) at path point 0"):
        run_periodic_spin_band_energies(
            system,
            scf,
            BandPath([KPoint((0.2, 0.1, 0.0), coordinate_system="reduced")]),
            n_bands=2,
            config=PeriodicDavidsonConfig(max_iterations=1, tolerance=1.0e-12, max_subspace_size=6),
        )


def _tampered_source(system: PeriodicDFTSystem, scf, case: str):
    up_ch, dn_ch = scf.spin_channels
    up_pt = up_ch.kpoints[0]
    neg_bump = np.zeros(system.grid.shape, dtype=np.float32)
    neg_bump[0, 0, 0], neg_bump[0, 0, 1] = -1.0, 1.0
    neg_shift = mx.array(neg_bump, dtype=mx.float32)
    sum_bump = np.zeros(system.grid.shape, dtype=np.float32)
    sum_bump[0, 0, 0], sum_bump[0, 0, 1] = 5.0e-4, -5.0e-4
    imag_shift = mx.array(1j, dtype=mx.complex64)
    if case == "unconverged":
        return replace(scf, converged=False)
    if case == "paused_status":
        return replace(scf, status="paused")
    if case == "max_iter_status":
        return replace(scf, status="max_iterations", numerical_status="max_iterations")
    if case == "bad_numerical_status":
        return replace(scf, numerical_status="paused")
    if case == "pending_continuation":
        return replace(scf, continuation=object())
    if case == "pending_checkpoint_state":
        return replace(scf, _checkpoint_state=object())
    if case == "point_group":
        return replace(scf, point_group_symmetry_reduced=True)
    if case == "smearing":
        return replace(scf, smearing_width_hartree=0.01)
    if case == "top_level_kpoints":
        return replace(scf, kpoints=(up_pt,))
    if case == "unconstrained":
        return replace(scf, _spin_mode="unconstrained")
    if case == "missing_spin_mode":
        return replace(scf, _spin_mode=None)
    if case == "missing_xc":
        return replace(scf, _xc_functional_name=None)
    if case == "missing_xc_rev":
        return replace(scf, _spin_xc_revision=None)
    if case == "v1_xc_rev":
        return replace(scf, _spin_xc_revision="production-spin-pbe-v1")
    if case == "scalar_xc":
        return replace(scf, _xc_functional_name=ProductionPBEExchangeCorrelation.name)
    if case == "compensated_field":
        return replace(scf, _hpsi_precision="compensated")
    if case == "missing_precision":
        return replace(scf, _hpsi_precision=None)
    if case == "compensated_policy":
        return replace(scf, batch_policy={**scf.batch_policy, "hpsi_precision": "compensated"})
    if case == "missing_fp":
        return replace(scf, system_fingerprint=None)
    if case == "wrong_fp":
        return replace(scf, system_fingerprint="0" * 64)
    if case == "missing_mag_density":
        return replace(scf, magnetization_density=None)
    if case == "flipped_mag_density":
        return replace(scf, magnetization_density=-scf.magnetization_density)
    if case == "nan_mag_density":
        return replace(
            scf,
            magnetization_density=mx.array(np.full(system.grid.shape, np.nan, dtype=np.float32)),
        )
    if case == "complex_mag_density":
        return replace(scf, magnetization_density=scf.magnetization_density + imag_shift)
    if case == "missing_moment":
        return replace(scf, integrated_magnetization=None)
    if case == "wrong_moment":
        return replace(scf, integrated_magnetization=0.0)
    if case == "neg_total":
        return replace(scf, density=scf.density + neg_shift)
    if case == "neg_up":
        return replace(
            scf, spin_channels=(replace(up_ch, density=up_ch.density + neg_shift), dn_ch)
        )
    if case == "neg_down":
        return replace(
            scf, spin_channels=(up_ch, replace(dn_ch, density=dn_ch.density + neg_shift))
        )
    if case == "bad_up_count":
        return replace(scf, spin_channels=(replace(up_ch, density=up_ch.density * 1.1), dn_ch))
    if case == "sum_mismatch":
        return replace(scf, density=(up_ch.density + dn_ch.density) + mx.array(sum_bump))
    if case == "non_prefix_occ":
        return replace(
            scf,
            spin_channels=(
                replace(up_ch, kpoints=(replace(up_pt, occupations=(1.0, 0.0, 1.0, 0.0)),)),
                dn_ch,
            ),
        )
    if case == "cutoff_mismatch":
        other = PlaneWaveBasis(system.grid, 4.0)
        return replace(
            scf,
            spin_channels=(
                replace(up_ch, kpoints=(up_pt, replace(up_pt, basis=other))),
                replace(dn_ch, kpoints=(dn_ch.kpoints[0], replace(dn_ch.kpoints[0], basis=other))),
            ),
        )
    raise AssertionError(f"unknown case {case}")


@pytest.mark.parametrize(
    ("case", "pattern"),
    [
        ("unconverged", "converged SCF"),
        ("paused_status", "converged SCF"),
        ("max_iter_status", "converged SCF"),
        ("bad_numerical_status", "converged SCF"),
        ("pending_continuation", "converged SCF"),
        ("pending_checkpoint_state", "converged SCF"),
        ("point_group", "point-group-reduced"),
        ("smearing", "without smearing"),
        ("top_level_kpoints", "store k-points on spin_channels"),
        ("unconstrained", "fixed_magnetization"),
        ("missing_spin_mode", "fixed_magnetization"),
        ("missing_xc", "ProductionSpinPBEExchangeCorrelation"),
        ("missing_xc_rev", "ProductionSpinPBEExchangeCorrelation"),
        ("v1_xc_rev", "ProductionSpinPBEExchangeCorrelation"),
        ("scalar_xc", "ProductionSpinPBEExchangeCorrelation"),
        ("compensated_field", "standard Hpsi precision"),
        ("missing_precision", "standard Hpsi precision"),
        ("compensated_policy", "standard Hpsi precision"),
        ("missing_fp", "system_fingerprint"),
        ("wrong_fp", "system_fingerprint"),
        ("missing_mag_density", "missing magnetization_density"),
        ("flipped_mag_density", "does not match magnetization_density"),
        ("nan_mag_density", "non-finite"),
        ("complex_mag_density", "real-valued"),
        ("missing_moment", "integrated_magnetization"),
        ("wrong_moment", "integrated magnetization"),
        ("neg_total", "nonnegative"),
        ("neg_up", "nonnegative"),
        ("neg_down", "nonnegative"),
        ("bad_up_count", "does not match its electron count"),
        ("sum_mismatch", "do not sum to the total"),
        ("non_prefix_occ", "fixed integer channel occupations"),
        ("cutoff_mismatch", "inconsistent plane-wave cutoffs"),
    ],
)
def test_spin_bands_refuses_tampered_scf_sources(upf_nlcc_3ion_scf, case, pattern):
    system, scf = upf_nlcc_3ion_scf
    path = BandPath([KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")])
    with pytest.raises(ValueError, match=pattern):
        run_periodic_spin_band_energies(
            system, _tampered_source(system, scf, case), path, n_bands=4
        )


def test_spin_bands_refuses_wrong_types_controls_and_scalar_route(
    upf_nlcc_3ion_scf,
    tiny_local_gth_scf,
    monkeypatch,
):
    system, scf = upf_nlcc_3ion_scf
    small_sys, small_scf = tiny_local_gth_scf
    path = BandPath([KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")])

    with monkeypatch.context() as scoped:
        scoped.setattr(
            periodic_band_module,
            "_normalized_band_source_metadata",
            lambda *_a, **_kw: pytest.fail("scalar validator ran on spin path"),
        )
        frozen = PeriodicFrozenDensity(scf.density, 5.0, 3.0, system_fingerprint=system.fingerprint)
        with pytest.raises(TypeError, match="PeriodicSCFResult"):
            run_periodic_spin_band_energies(system, frozen, path, n_bands=4)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="BandPath"):
        run_periodic_spin_band_energies(system, scf, [path.points[0]], n_bands=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reduced-coordinate"):
        run_periodic_spin_band_energies(
            system,
            scf,
            BandPath([KPoint((0.0, 0.0, 0.0), coordinate_system="cartesian")]),
            n_bands=4,
        )
    with pytest.raises(TypeError, match="PeriodicDavidsonConfig"):
        run_periodic_spin_band_energies(system, scf, path, n_bands=4, config={})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="collinear spin"):
        run_periodic_spin_band_energies(system, replace(scf, spin_channels=()), path, n_bands=4)
    with pytest.raises(ValueError):
        run_periodic_band_structure(system, scf, path, n_bands=4)

    for kwargs in (
        {"n_bands": 1},
        {"n_bands": 0},
        {"n_bands": True},
        {"n_bands": 4, "guard_bands": -1},
        {"n_bands": 4, "guard_bands": True},
    ):
        with pytest.raises(ValueError):
            run_periodic_spin_band_energies(system, scf, path, **kwargs)
    with pytest.raises(ValueError, match="n_bands"):
        run_periodic_spin_band_energies(small_sys, small_scf, path, n_bands=0)

    # A paused source (even with forged converged=True) is refused, while resumed completion passes.
    paused = run_periodic_scf(
        small_sys,
        cutoff_hartree=2.0,
        kpoint_mesh=GammaCenteredGrid((1, 1, 1)),
        n_bands=2,
        config=_spin_diis_config(magnetization=1.0, max_iterations=20),
        pause_after_iteration=2,
    )
    assert paused.continuation is not None
    with pytest.raises(ValueError, match="converged SCF"):
        run_periodic_spin_band_energies(small_sys, paused, path, n_bands=2)
    with pytest.raises(ValueError, match="converged SCF"):
        run_periodic_spin_band_energies(small_sys, replace(paused, converged=True), path, n_bands=2)
    resumed = run_periodic_scf(
        small_sys,
        cutoff_hartree=2.0,
        kpoint_mesh=GammaCenteredGrid((1, 1, 1)),
        n_bands=2,
        config=_spin_diis_config(magnetization=1.0, max_iterations=20),
        continue_from=paused.continuation,
    )
    assert resumed.converged and resumed.resume_integrity_status == "validated"
    resumed_bands = run_periodic_spin_band_energies(
        small_sys,
        resumed,
        path,
        n_bands=2,
        config=PeriodicDavidsonConfig(max_iterations=40, tolerance=1.0e-5, max_subspace_size=16),
    )
    assert resumed_bands.up.eigenvalues.shape == (1, 2)


def test_spin_bands_memory_denial_and_import_isolation(upf_nlcc_3ion_scf, monkeypatch):
    system, scf = upf_nlcc_3ion_scf
    scf_no_cache = replace(scf)

    def _forbid(*_args, **_kwargs):
        pytest.fail("allocation or staging ran after denied admission")

    with monkeypatch.context() as scoped:
        scoped.setattr(
            _admission, "admit", lambda **_kw: (_ for _ in ()).throw(MemoryError("denied"))
        )
        scoped.setattr(periodic_band_module, "_deduplicate_band_path", _forbid)
        scoped.setattr(periodic_upf_module, "_upf_core_charge_density_grid_impl", _forbid)
        scoped.setattr(ReciprocalGrid, "from_real_space", _forbid)
        scoped.setattr(PlaneWaveBasis, "__init__", _forbid)
        scoped.setattr(ProductionSpinPBEExchangeCorrelation, "evaluate", _forbid)
        with pytest.raises(MemoryError, match="denied"):
            run_periodic_spin_band_energies(system, scf_no_cache, _archive_path(), n_bands=4)

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from mlx_atomistic.dft import run_periodic_spin_band_energies; "
                "assert 'mlx_atomistic.dft.periodic_forces' not in sys.modules"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


@pytest.mark.gpu
def test_spin_bands_metal_parity_dispatch_and_memory(monkeypatch):
    system = _upf_3ion_nlcc_system()
    path = _archive_path()
    scf_cfg = _spin_diis_config(magnetization=1.0)
    band_cfg = PeriodicDavidsonConfig(max_iterations=60, tolerance=1.0e-6, max_subspace_size=24)

    scf_cpu = run_periodic_scf(
        system,
        cutoff_hartree=5.0,
        kpoint_mesh=GammaCenteredGrid((1, 1, 1)),
        n_bands=4,
        config=scf_cfg,
    )
    bands_cpu = run_periodic_spin_band_energies(
        system, scf_cpu, path, n_bands=4, guard_bands=1, config=band_cfg
    )

    outer_cap = 32 * 1024 * 1024
    with metal_device(monkeypatch):
        previous_cache_limit = mx.set_cache_limit(outer_cap)
        try:
            scf_gpu = run_periodic_scf(
                system,
                cutoff_hartree=5.0,
                kpoint_mesh=GammaCenteredGrid((1, 1, 1)),
                n_bands=4,
                config=scf_cfg,
            )
            assert scf_cpu.converged and scf_gpu.converged

            stats = {"xc": 0, "admit": 0, "core": 0, "up": 0, "down": 0}
            orig_xc = ProductionSpinPBEExchangeCorrelation.evaluate
            orig_apply = periodic_band_module._DavidsonScheduler.apply
            orig_admit = _admission.admit
            orig_core = periodic_upf_module._upf_core_charge_density_grid_impl

            def traced_xc(self, up, down, grid):
                if "gpu" in str(mx.default_device()).lower():
                    stats["xc"] += 1
                return orig_xc(self, up, down, grid)

            def traced_apply(self, tickets):
                if "gpu" in str(mx.default_device()).lower():
                    for ticket in tickets:
                        if ticket.lane_id.endswith(":up"):
                            stats["up"] += 1
                        elif ticket.lane_id.endswith(":down"):
                            stats["down"] += 1
                return orig_apply(self, tickets)

            def counted_admit(*args, **kwargs):
                stats["admit"] += 1
                return orig_admit(*args, **kwargs)

            def counted_core(*args, **kwargs):
                stats["core"] += 1
                return orig_core(*args, **kwargs)

            with monkeypatch.context() as scoped:
                scoped.setattr(ProductionSpinPBEExchangeCorrelation, "evaluate", traced_xc)
                scoped.setattr(periodic_band_module._DavidsonScheduler, "apply", traced_apply)
                scoped.setattr(_admission, "admit", counted_admit)
                scoped.setattr(
                    periodic_upf_module, "_upf_core_charge_density_grid_impl", counted_core
                )
                bands_gpu = run_periodic_spin_band_energies(
                    system, scf_gpu, path, n_bands=4, guard_bands=1, config=band_cfg
                )

            assert stats["xc"] == 1 and stats["admit"] == 1 and stats["core"] == 0
            assert stats["up"] > 0 and stats["down"] > 0
            assert mx.set_cache_limit(outer_cap) == outer_cap

            up_gpu, dn_gpu = (
                np.asarray(bands_gpu.up.eigenvalues, dtype=np.float64),
                np.asarray(bands_gpu.down.eigenvalues, dtype=np.float64),
            )
            up_cpu, dn_cpu = (
                np.asarray(bands_cpu.up.eigenvalues, dtype=np.float64),
                np.asarray(bands_cpu.down.eigenvalues, dtype=np.float64),
            )
            np.testing.assert_allclose(up_gpu, up_cpu, atol=5.0e-5)
            np.testing.assert_allclose(dn_gpu, dn_cpu, atol=5.0e-5)
            np.testing.assert_allclose(up_gpu[0], _ARCHIVE_UPF_GAMMA_UP, atol=1.0e-4)
            np.testing.assert_allclose(dn_gpu[0], _ARCHIVE_UPF_GAMMA_DOWN, atol=1.0e-4)
            np.testing.assert_allclose(up_gpu[1], _ARCHIVE_UPF_Q_UP, atol=1.0e-4)
            np.testing.assert_allclose(dn_gpu[1], _ARCHIVE_UPF_Q_DOWN, atol=1.0e-4)
            np.testing.assert_array_equal(up_gpu[0], up_gpu[3])
            np.testing.assert_array_equal(dn_gpu[0], dn_gpu[3])
            np.testing.assert_allclose(up_gpu[1], up_gpu[2], atol=2.0e-5)
            np.testing.assert_allclose(dn_gpu[1], dn_gpu[2], atol=2.0e-5)

            with pytest.raises(RuntimeError, match=r"spin (up|down) at path point 0"):
                run_periodic_spin_band_energies(
                    system,
                    scf_gpu,
                    BandPath([KPoint(_Q_POINT, coordinate_system="reduced")]),
                    n_bands=4,
                    config=PeriodicDavidsonConfig(
                        max_iterations=1, tolerance=1.0e-12, max_subspace_size=8
                    ),
                )
            assert mx.set_cache_limit(outer_cap) == outer_cap
        finally:
            mx.set_cache_limit(previous_cache_limit)
