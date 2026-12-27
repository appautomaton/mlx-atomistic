"""Close-root regressions for fresh FP32 RI-TDA gradients.

The CPU tests emulate the FP32 route. A small rotation within the close pair stands for the
rounding of the Metal solver, and float32 rounding of the integrals for the Metal integrals.
"""

from __future__ import annotations

import pickle
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc.mol_tda_grad as tda_grad
from mlx_atomistic.qc._response_exec import RICPUResponseExecutor
from mlx_atomistic.qc.basis import default_aux_basis, load_basis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    UKSConfig,
    build_ri_b_lr_tensor,
    run_ri_rks,
    run_rks,
    run_uks,
)
from mlx_atomistic.qc.mol_tddft import run_ri_tda
from mlx_atomistic.qc.mol_xc import resolve_functional
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.state_tracking import StateTrackingError

_TIGHT = RKSConfig(
    functional="pbe0",
    grid_level="coarse",
    energy_tol=1e-11,
    density_tol=1e-9,
    grad_tol=1e-9,
    backend="cpu",
)
# Mixing angle that Metal showed for S2 of this molecule with def2-SVP, in radians.
_OBSERVED_MIXING = 5.9e-4


def _nh3(decimals: int = 4) -> np.ndarray:
    """Return NH3 in Angstrom. Rounding the coordinates splits the degenerate S2 and S3."""

    r_xy = 1.012 * np.sin(np.deg2rad(106.7) / 2) * 2 / np.sqrt(3)
    z_h = -np.sqrt(1.012**2 - r_xy**2)
    angles = 2 * np.pi * np.arange(3) / 3
    hydrogens = [[r_xy * np.cos(a), r_xy * np.sin(a), z_h] for a in angles]
    return np.round([[0.0, 0.0, 0.0], *hydrogens], decimals)


def _rotated_nh3() -> np.ndarray:
    """Return NH3 without mirror planes on the axes. Rounding cannot mix roots across those."""

    rotation, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    return _nh3() @ rotation


def _system(coords: np.ndarray) -> MolecularSystem:
    return MolecularSystem.from_positions(["N", "H", "H", "H"], coords, unit="angstrom")


@pytest.fixture(scope="module")
def nh3_case():
    """Return inputs, float64 roots, and float64 gradients of the first three singlets."""

    system = _system(_nh3())
    basis = load_basis(system, "sto-3g")
    integrals = build_ri_integrals(system, basis)
    grid = build_molecular_grid(system, level="coarse")
    rks = run_rks(integrals, basis, grid, functional="pbe0", config=_TIGHT)
    roots = run_ri_tda(
        rks, integrals, system=system, basis=basis, grid=grid, n_roots=4, functional="pbe0",
        tol=1e-10,
    )
    gaps = np.diff(roots.excitation_energies)
    assert gaps[0] > 1e-2
    assert 1e-5 < gaps[1] < 1e-4
    options = {"functional": "pbe0", "grid": grid, "integrals": integrals, "rks_result": rks}
    exact = {
        state: tda_grad.run_ri_tda_gradient(
            system, basis, state_index=state, backend="cpu", grid_backend="cpu", **options
        )
        for state in (1, 2, 3)
    }
    return system, basis, options, roots, exact


def _forbid_gpu(monkeypatch) -> None:
    """Fail as soon as an emulated route opens a GPU stream, which Linux CI does not have."""

    open_stream = mx.stream

    def cpu_stream(target):
        device = target.device if isinstance(target, mx.Stream) else target
        if device == mx.gpu:
            pytest.fail("the emulated Metal route opened a GPU stream")
        return open_stream(target)

    monkeypatch.setattr(mx, "stream", cpu_stream)


def _emulate_fp32_route(monkeypatch, mixing: float, jitter: float = 0.0) -> list[dict]:
    """Run the FP32 route on the CPU, with roots 2 and 3 rotated by ``mixing`` in its solves."""

    solves: list[dict] = []
    solve = tda_grad.run_ri_tda
    resolve_grid = tda_grad.resolve_tda_grid_backend

    def fake_resolve_grid(grid_backend, **sizes):
        # Only the "auto" request of the gradient selects FP32. The grid contractions resolve that
        # choice again and must reach the real rule, which uses the CPU without Metal.
        return "mlx_fp32" if grid_backend == "auto" else resolve_grid(grid_backend, **sizes)

    def fake_run_ri_tda(*args, **kwargs):
        solves.append(kwargs)
        is_fp32 = kwargs["backend"] == "mlx_fp32"
        res = solve(*args, **{**kwargs, "backend": "cpu", "grid_backend": "cpu"})
        if not is_fp32:
            return res
        amps, energies = np.array(res.amplitudes), np.array(res.excitation_energies)
        if len(energies) > 2:
            pair = amps[1:3].copy()
            amps[1] = np.cos(mixing) * pair[0] + np.sin(mixing) * pair[1]
            amps[2] = np.cos(mixing) * pair[1] - np.sin(mixing) * pair[0]
            energies[2] += jitter
        return replace(
            res,
            amplitudes=amps,
            excitation_energies=energies,
            backend_used="mlx_fp32",
            grid_backend_used="mlx_fp32",
        )

    _forbid_gpu(monkeypatch)
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(
        tda_grad, "resolve_tda_grad_backend", lambda *_args, **_kwargs: "mlx_fp32"
    )
    monkeypatch.setattr(tda_grad, "resolve_tda_grid_backend", fake_resolve_grid)
    monkeypatch.setattr(tda_grad, "_open_metal_ri_response_executor", RICPUResponseExecutor)
    monkeypatch.setattr(tda_grad, "run_ri_tda", fake_run_ri_tda)
    return solves


def _routes(solves: list[dict]) -> list[tuple[str, str, int]]:
    return [(kw["backend"], kw["grid_backend"], kw["n_roots"]) for kw in solves]


def test_close_root_is_solved_again_in_float64(nh3_case, monkeypatch):
    """Verify a close root is refined on the same model, and an isolated root is not."""

    system, basis, options, _, exact = nh3_case
    solves = _emulate_fp32_route(monkeypatch, _OBSERVED_MIXING)

    refined = tda_grad.run_ri_tda_gradient(system, basis, state_index=2, **options)
    assert _routes(solves) == [("mlx_fp32", "mlx_fp32", 4), ("cpu", "cpu", 4)]
    for key in ("functional", "grid", "density_floor", "tol"):
        assert solves[1][key] is solves[0][key] or solves[1][key] == solves[0][key]
    np.testing.assert_allclose(refined.gradient, exact[2].gradient, rtol=0.0, atol=2e-6)

    solves.clear()
    isolated = tda_grad.run_ri_tda_gradient(system, basis, state_index=1, **options)
    assert _routes(solves) == [("mlx_fp32", "mlx_fp32", 4)]
    np.testing.assert_allclose(isolated.gradient, exact[1].gradient, rtol=0.0, atol=2e-6)

    # Without the second solve the same rotation is a large force error.
    monkeypatch.setattr(tda_grad, "_FP32_CLOSEROOT_REFINEMENT_GAP_HA", 0.0)
    mixed = tda_grad.run_ri_tda_gradient(system, basis, state_index=2, **options)
    assert np.max(np.abs(mixed.gradient - exact[2].gradient)) > 1e-4


@pytest.mark.parametrize("mixing", (0.75, 1.2))
def test_tracked_close_root_is_matched_again(mixing, nh3_case, monkeypatch):
    """Verify tracking when FP32 mixing hides the state (0.75) or swaps the roots (1.2)."""

    system, basis, options, roots, exact = nh3_case
    solves = _emulate_fp32_route(monkeypatch, mixing)
    reference = -roots.amplitudes[1]
    res = tda_grad.run_ri_tda_gradient(
        system, basis, state_index=2, reference_amplitudes=reference, **options
    )
    assert [route[0] for route in _routes(solves)] == ["mlx_fp32", "cpu"]
    assert res.state_index == 2
    np.testing.assert_allclose(res.state_amplitudes, reference, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(res.gradient, exact[2].gradient, rtol=0.0, atol=2e-6)


def test_close_root_above_the_solved_window_is_found(nh3_case, monkeypatch):
    """Verify tracking onto the highest solved root looks for a close root above it."""

    system, basis, options, roots, exact = nh3_case
    solves = _emulate_fp32_route(monkeypatch, _OBSERVED_MIXING)
    res = tda_grad.run_ri_tda_gradient(
        system, basis, n_roots=2, reference_amplitudes=roots.amplitudes[1], **options
    )
    fp32 = ("mlx_fp32", "mlx_fp32")
    assert _routes(solves) == [(*fp32, 2), (*fp32, 3), ("cpu", "cpu", 3)]
    assert res.state_index == 2
    np.testing.assert_allclose(res.gradient, exact[2].gradient, rtol=0.0, atol=2e-6)


def test_degenerate_root_is_refused_despite_fp32_noise(monkeypatch):
    """Verify that rounding which splits a true degeneracy cannot make its force valid."""

    solves = _emulate_fp32_route(monkeypatch, _OBSERVED_MIXING, jitter=5e-6)
    with pytest.raises(ValueError, match="degenerate with state"):
        tda_grad.run_ri_tda_gradient(_system(_nh3(14)), "sto-3g", functional="hf", state_index=2)
    assert [route[0] for route in _routes(solves)] == ["mlx_fp32", "cpu"]


def _swap_e_pair(columns: np.ndarray, rks) -> np.ndarray:
    """Swap the columns of the two nearly degenerate empty orbitals that S2 and S3 fill."""

    first = int(np.argmin(np.diff(rks.orbital_energies[rks.n_occ :])))
    order = np.arange(columns.shape[1])
    order[[first, first + 1]] = [first + 1, first]
    return columns[:, order]


def _emulate_metal_integrals(monkeypatch) -> list[str]:
    """Round three-center integrals to float32 and swap the empty e orbitals of that SCF."""

    built: list[str] = []
    build_eri, contract, scf = (
        getattr(tda_grad, name)
        for name in (
            "compute_eri_3c_for_grad", "_contract_eri_3c_gradient_with_schwarz", "run_rks",
        )
    )

    def fake_eri(*args, **kwargs):
        built.append(kwargs["precision"])
        eri = build_eri(*args, **{**kwargs, "precision": "fp64", "backend": "cpu"})
        return eri.astype(np.float32).astype(np.float64) if built[-1] == "fp32" else eri

    def fake_run_rks(integrals, *args, **kwargs):
        res = scf(integrals, *args, **kwargs)
        if integrals.eri_precision == "fp64":
            return res
        orbitals = np.array(res.mo_coefficients)
        orbitals[:, res.n_occ :] = _swap_e_pair(orbitals[:, res.n_occ :], res)
        return replace(res, mo_coefficients=orbitals)

    _forbid_gpu(monkeypatch)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(tda_grad, "compute_eri_3c_for_grad", fake_eri)
    monkeypatch.setattr(tda_grad, "run_rks", fake_run_rks)
    monkeypatch.setattr(
        tda_grad,
        "_contract_eri_3c_gradient_with_schwarz",
        lambda *args, **kwargs: contract(*args, **{**kwargs, "backend": "cpu"}),
    )
    return built


def test_fp32_integrals_are_rebuilt_for_a_close_root(monkeypatch):
    """Verify the rebuild, the kept reference frame, and the refusal of explicit FP32 inputs."""

    system = _system(_rotated_nh3())
    options = {
        "functional": "pbe0", "grid_level": "coarse", "backend": "cpu", "grid_backend": "cpu",
    }
    exact = tda_grad.run_ri_tda_gradient(system, "sto-3g", state_index=2, **options)
    rks = run_ri_rks(system, "sto-3g", config=_TIGHT)
    built = _emulate_metal_integrals(monkeypatch)
    options["eri_backend"] = "metal"

    rebuilt = tda_grad.run_ri_tda_gradient(system, "sto-3g", state_index=2, **options)
    assert built == ["fp32", "fp64"]
    np.testing.assert_allclose(rebuilt.gradient, exact.gradient, rtol=0.0, atol=1e-8)

    # The reference is given in the first orbitals, where the two e orbitals are swapped. Read in
    # the rebuilt orbitals, it would describe the other close root.
    reference = _swap_e_pair(exact.state_amplitudes, rks)
    tracked = tda_grad.run_ri_tda_gradient(
        system, "sto-3g", state_index=2, reference_amplitudes=reference, **options
    )
    assert built == ["fp32", "fp64"] * 2
    assert tracked.state_index == 2
    # The sign of a state follows the signs of its orbitals, which an SCF does not fix.
    sign = np.sign(np.sum(tracked.state_amplitudes * exact.state_amplitudes))
    np.testing.assert_allclose(
        sign * tracked.state_amplitudes, exact.state_amplitudes, rtol=0.0, atol=1e-6
    )
    np.testing.assert_allclose(tracked.gradient, exact.gradient, rtol=0.0, atol=1e-8)

    # An unrelated reference fails instead of picking either root.
    unrelated = np.zeros_like(reference)
    unrelated[0, 0] = 1.0
    with pytest.raises(StateTrackingError):
        tda_grad.run_ri_tda_gradient(
            system, "sto-3g", state_index=2, reference_amplitudes=unrelated, **options
        )

    built.clear()
    tda_grad.run_ri_tda_gradient(system, "sto-3g", state_index=1, **options)
    assert built == ["fp32"]

    with pytest.raises(ValueError, match="need float64 integrals"):
        tda_grad.run_ri_tda_gradient(
            system, "sto-3g", state_index=2, eri_precision="fp32", **options
        )


def test_fp32_orbitals_are_refused_for_a_close_root(nh3_case):
    """Verify an FP32 SCF is refused for a close root and still accepted for an isolated one."""

    system, basis, options, _, exact = nh3_case
    options = {
        **options,
        "rks_result": replace(options["rks_result"], backend_used="mlx_fp32"),
        "backend": "cpu",
        "grid_backend": "cpu",
    }
    with pytest.raises(ValueError, match="need float64 integrals and Kohn-Sham orbitals"):
        tda_grad.run_ri_tda_gradient(system, basis, state_index=2, **options)
    isolated = tda_grad.run_ri_tda_gradient(system, basis, state_index=1, **options)
    np.testing.assert_allclose(isolated.gradient, exact[1].gradient, rtol=0.0, atol=1e-9)


def _rounded(integrals, label: str):
    """Return integrals with the rounding of float32 in a float64 array."""

    b_tensor = integrals.b_tensor.astype(np.float32).astype(np.float64)
    return replace(integrals, b_tensor=b_tensor, eri_precision=label)


@pytest.fixture(scope="module")
def rotated_case():
    """Return rotated NH3, its integrals, an SCF on rounded integrals, and exact gradients."""

    system = _system(_rotated_nh3())
    basis = load_basis(system, "sto-3g")
    integrals = build_ri_integrals(system, basis)
    grid = build_molecular_grid(system, level="coarse")
    options = {"functional": "pbe0", "grid": grid, "backend": "cpu", "grid_backend": "cpu"}
    exact = {
        state: tda_grad.run_ri_tda_gradient(
            system, basis, state_index=state, integrals=integrals, rks_config=_TIGHT, **options
        ).gradient
        for state in (1, 2)
    }
    rounded_scf = run_rks(
        _rounded(integrals, "fp32"), basis, grid, functional="pbe0", config=_TIGHT
    )
    return system, basis, integrals, options, rounded_scf, exact


@pytest.mark.parametrize(
    ("label", "message"),
    (
        ("fp32", "need float64 integrals"),
        # A result stored before the label existed, and one whose integrals lost theirs in a cast.
        (None, "Fock matrix error"),
        ("fp64", "Fock matrix error"),
    ),
)
def test_scf_on_fp32_integrals_is_refused_for_a_close_root(label, message, rotated_case):
    """Verify an SCF on FP32 integrals cannot be reused without them. S2 was off by 2.3e-4."""

    system, basis, integrals, options, rounded_scf, exact = rotated_case
    assert rounded_scf.eri_precision == "fp32"
    options = {**options, "rks_result": replace(rounded_scf, eri_precision=label)}
    with pytest.raises(ValueError, match=message):
        tda_grad.run_ri_tda_gradient(system, basis, state_index=2, **options)

    # Exact roots on inaccurate orbitals do not help.
    roots = run_ri_tda(
        options["rks_result"], integrals, system=system, basis=basis, grid=options["grid"],
        n_roots=4, tol=1e-10,
    )
    with pytest.raises(ValueError, match=message):
        tda_grad.run_ri_tda_gradient(system, basis, state_index=2, tda_result=roots, **options)

    isolated = tda_grad.run_ri_tda_gradient(system, basis, state_index=1, **options)
    np.testing.assert_allclose(isolated.gradient, exact[1], rtol=0.0, atol=2e-6)


def test_accurate_scf_without_a_label_is_accepted(rotated_case):
    """Verify an older float64 result at default SCF thresholds still works for a close root."""

    system, basis, integrals, options, _, exact = rotated_case
    config = RKSConfig(functional="pbe0", grid_level="coarse", backend="cpu")
    scf = run_rks(integrals, basis, options["grid"], functional="pbe0", config=config)
    legacy = replace(scf, eri_precision=None)
    for supplied in ({}, {"integrals": integrals}):
        res = tda_grad.run_ri_tda_gradient(
            system, basis, state_index=2, rks_result=legacy, **supplied, **options
        )
        np.testing.assert_allclose(res.gradient, exact[2], rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("is_scf_supplied", (False, True))
def test_mislabeled_integrals_are_refused_for_a_close_root(is_scf_supplied, rotated_case):
    """Verify rounded integrals labeled float64 fail with their own SCF and an accurate one."""

    system, basis, integrals, options, _, exact = rotated_case
    options = {**options, "integrals": _rounded(integrals, "fp64")}
    if is_scf_supplied:
        options["rks_result"] = run_rks(
            integrals, basis, options["grid"], functional="pbe0", config=_TIGHT
        )
    with pytest.raises(ValueError, match="Fock matrix error"):
        tda_grad.run_ri_tda_gradient(system, basis, state_index=2, **options)
    isolated = tda_grad.run_ri_tda_gradient(system, basis, state_index=1, **options)
    np.testing.assert_allclose(isolated.gradient, exact[1], rtol=0.0, atol=2e-6)


def test_supplied_close_roots_must_be_accurate_and_in_order(nh3_case):
    """Verify exchanged, mixed, and hidden close roots are refused. An exchange returned S3."""

    system, basis, options, roots, exact = nh3_case
    options = {**options, "backend": "cpu", "grid_backend": "cpu"}

    def supplied(order=(0, 1, 2, 3), energies=None, mixing=0.0, label="cpu"):
        order = list(order)
        amps = np.array(roots.amplitudes)
        pair = amps[1:3].copy()
        amps[1] = np.cos(mixing) * pair[0] + np.sin(mixing) * pair[1]
        amps[2] = np.cos(mixing) * pair[1] - np.sin(mixing) * pair[0]
        per_root = {
            name: getattr(roots, name)[order]
            for name in (
                "wavelengths_nm", "y_amplitudes", "transition_dipoles", "oscillator_strengths",
                "excited_total_energies",
            )
        }
        order_e = order if energies is None else list(energies)
        return replace(
            roots,
            amplitudes=amps[order],
            x_amplitudes=amps[order],
            excitation_energies=roots.excitation_energies[order_e],
            excitation_energies_ev=roots.excitation_energies_ev[order_e],
            backend_used=label,
            **per_root,
        )

    def gradient(result, state_index=2):
        return tda_grad.run_ri_tda_gradient(
            system, basis, state_index=state_index, tda_result=result, **options
        ).gradient

    swapped, kept = (0, 2, 1, 3), (0, 1, 2, 3)
    fp32 = {"label": "mlx_fp32"}
    for result, message in (
        # Amplitudes only, then with their energies. Wide FP32 limits passed both.
        (supplied(swapped, kept, **fp32), "accurate eigenpair.*backend='cpu'"),
        (supplied(swapped, **fp32), "energies must not decrease"),
        # The second kind also passed the float64 limits.
        (supplied(swapped), "energies must not decrease"),
        (supplied(mixing=_OBSERVED_MIXING / 4, **fp32), "accurate eigenpair.*backend='cpu'"),
        # S3 is left out, so S2 looks isolated.
        (supplied((0, 1, 3), mixing=_OBSERVED_MIXING, **fp32), "missing a root above root 2"),
    ):
        with pytest.raises(ValueError, match=message):
            gradient(result)

    # Accurate close roots, and an isolated root of an FP32 result, are still accepted.
    np.testing.assert_allclose(gradient(supplied(**fp32)), exact[2].gradient, rtol=0.0, atol=1e-9)
    mixed = supplied(mixing=_OBSERVED_MIXING, **fp32)
    np.testing.assert_allclose(gradient(mixed, 1), exact[1].gradient, rtol=0.0, atol=1e-9)


@pytest.mark.parametrize(
    ("state_index", "label", "limit"),
    ((2, "mlx_fp32", 1e-6), (2, "cpu", 1e-6), (1, "mlx_fp32", 5e-5), (1, "cpu", 1e-6)),
)
def test_missing_neighbor_limit_is_float64_for_a_close_root(
    state_index, label, limit, nh3_case, monkeypatch
):
    """Verify the FP32 limit for a hidden neighbor applies only to an isolated root."""

    system, basis, options, roots, exact = nh3_case
    check = tda_grad._require_supplied_neighbors
    limits = []

    def record(*args, energy_tol):
        limits.append(energy_tol)
        check(*args, energy_tol=energy_tol)

    monkeypatch.setattr(tda_grad, "_require_supplied_neighbors", record)
    res = tda_grad.run_ri_tda_gradient(
        system, basis, state_index=state_index, tda_result=replace(roots, backend_used=label),
        backend="cpu", grid_backend="cpu", **options,
    )
    assert limits == [limit]
    np.testing.assert_allclose(res.gradient, exact[state_index].gradient, rtol=0.0, atol=1e-9)


def test_supplied_long_range_tensor_is_verified_for_a_close_root(monkeypatch):
    """Verify a rounded long-range tensor is refused. It is in both Fock matrices, so they agree."""

    system = _system(_rotated_nh3())
    basis = load_basis(system, "sto-3g")
    aux = load_basis(system, default_aux_basis("sto-3g", role="jkfit"))
    tensor = build_ri_b_lr_tensor(
        basis, aux, resolve_functional("cam-b3lyp").range_sep_omega_bohr_inv
    )
    rounded = tensor.astype(np.float32).astype(np.float64)
    options = {
        "functional": "cam-b3lyp", "grid_level": "coarse", "backend": "cpu", "grid_backend": "cpu",
    }

    def gradient(b_tensor_lr=None, state_index=2):
        return tda_grad.run_ri_tda_gradient(
            system, basis, state_index=state_index, b_tensor_lr=b_tensor_lr, **options
        ).gradient

    np.testing.assert_allclose(gradient(tensor), gradient(), rtol=0.0, atol=1e-9)
    with pytest.raises(ValueError, match="b_tensor_lr is off by .* Omit b_tensor_lr"):
        gradient(rounded)
    np.testing.assert_allclose(gradient(rounded, 1), gradient(None, 1), rtol=0.0, atol=2e-6)

    # Without dropped metric eigenvectors there is nothing in memory to compare with.
    prepare = tda_grad._prepare_lr_factor_and_b
    monkeypatch.setattr(
        tda_grad,
        "_prepare_lr_factor_and_b",
        lambda *args, **kwargs: (*prepare(*args, **kwargs)[:2], None),
    )
    with pytest.raises(ValueError, match="cannot be verified. Omit b_tensor_lr"):
        gradient(tensor)


@pytest.mark.parametrize(("solve", "config"), ((run_rks, RKSConfig), (run_uks, UKSConfig)))
def test_ks_results_record_the_precision_of_their_integrals(solve, config):
    """Verify the label, its equality and pickling, and a result stored before it existed."""

    system = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], unit="bohr"
    )
    basis = load_basis(system, "sto-3g")
    integrals = build_ri_integrals(system, basis)
    grid = build_molecular_grid(system, level="coarse", n_radial=10, angular_degree=7)
    options = {"functional": "lda", "config": config(functional="lda", grid_level="coarse")}
    result = solve(integrals, basis, grid, **options)
    fp32 = solve(replace(integrals, eri_precision="fp32"), basis, grid, **options)
    assert (result.eri_precision, fp32.eri_precision) == ("fp64", "fp32")
    assert result != fp32
    assert result == replace(fp32, eri_precision="fp64")
    assert pickle.loads(pickle.dumps(fp32)) == fp32

    legacy = object.__new__(type(result))
    legacy.__dict__.update(
        {name: value for name, value in vars(result).items() if name != "eri_precision"}
    )
    assert legacy.eri_precision is None
    assert pickle.loads(pickle.dumps(legacy)) == replace(result, eri_precision=None)
    with pytest.raises(ValueError, match="eri_precision must be"):
        replace(result, eri_precision="fp16")


@pytest.mark.gpu
def test_metal_close_root_matches_cpu(monkeypatch, record_property):
    """Verify S2 of NH3 on Metal, where the FP32 roots gave a force error of 7.3e-5."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")
    system = _system(_nh3())
    options = {"functional": "pbe0", "grid_level": "coarse", "state_index": 2}
    exact = tda_grad.run_ri_tda_gradient(
        system, "def2-svp", backend="cpu", grid_backend="cpu", **options
    )
    solves: list[dict] = []
    solve = tda_grad.run_ri_tda

    def spy(*args, **kwargs):
        solves.append(kwargs)
        return solve(*args, **kwargs)

    monkeypatch.setattr(tda_grad, "run_ri_tda", spy)
    res = tda_grad.run_ri_tda_gradient(
        system, "def2-svp", backend="mlx_fp32", grid_backend="mlx_fp32", **options
    )
    assert res.backend_used == res.grid_backend_used == "mlx_fp32"
    assert _routes(solves) == [("mlx_fp32", "mlx_fp32", 4), ("cpu", "cpu", 4)]
    error = float(np.max(np.abs(res.forces - exact.forces)))
    record_property("max_force_error_hartree_per_bohr", error)
    assert error <= 1e-5
