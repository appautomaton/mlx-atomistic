"""CPU float64 checks for transferring molecular SCF starting guesses in memory."""

from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    RKSConfig,
    ROHFConfig,
    UHFConfig,
    UKSConfig,
    build_molecular_grid,
    build_ri_integrals,
    compute_cross_ao_overlap,
    compute_overlap,
    load_basis,
    run_rhf,
    run_rhf_gradient,
    run_rks,
    run_rohf,
    run_uhf,
    run_uks,
)
from mlx_atomistic.qc import scf_guess as sg
from mlx_atomistic.qc._validation import compute_geometry_basis_fingerprint
from mlx_atomistic.qc.state_tracking import _cross_overlap_bytes


def _lih(x, *, charge=0, spin=0):
    return MolecularSystem.from_positions(
        ["Li", "H"], [[0, 0, 0], [x, 0, 3.04]], unit="bohr", charge=charge, spin=spin
    )


def _args(source, target):
    return {
        "source_system": source,
        "target_system": target,
        "source_basis": load_basis(source, "sto-3g"),
        "target_basis": load_basis(target, "sto-3g"),
    }


def _solve(kind, mol, basis, ints, guess=None):
    if kind == "rhf":
        return run_rhf(ints, config=RHFConfig(backend="cpu"), initial_guess=guess)
    if kind == "uhf":
        return run_uhf(
            ints, config=UHFConfig(backend="cpu"), spin=mol.spin, initial_guess=guess
        )
    if kind == "rohf":
        return run_rohf(
            ints,
            config=ROHFConfig(backend="cpu"),
            spin=mol.spin,
            initial_guess=guess,
        )
    grid = build_molecular_grid(mol, level="coarse")
    if kind == "rks":
        return run_rks(
            ints,
            basis,
            grid,
            config=RKSConfig(backend="cpu", grid_level="coarse"),
            initial_guess=guess,
        )
    return run_uks(
        ints,
        basis,
        grid,
        config=UKSConfig(backend="cpu", grid_level="coarse"),
        spin=mol.spin,
        initial_guess=guess,
    )


def _check_projection(density, occupied, s, cross, occupation=1):
    # Direct full-rank normal equations give a gauge-independent reference.
    b = np.linalg.solve(s, cross @ occupied)
    reference = b @ np.linalg.solve(b.T @ s @ b, b.T)
    np.testing.assert_allclose(density, occupation * reference, rtol=0, atol=1e-12)
    assert np.trace(s @ density) == pytest.approx(occupation * occupied.shape[1], abs=1e-12)


@pytest.mark.parametrize("kind", ["rhf", "rks", "uhf", "uks", "rohf"])
def test_displaced_scf(kind):
    spin = int(kind not in ("rhf", "rks"))
    source = _lih(0, charge=spin, spin=spin)
    target = _lih(0.04, charge=spin, spin=spin)
    args = _args(source, target)
    a, b = args["source_basis"], args["target_basis"]
    src = _solve(kind, source, a, build_ri_integrals(source, a, eri_backend="cpu"))
    ints = build_ri_integrals(target, b, eri_backend="cpu")
    s = ints.overlap
    cross = compute_cross_ao_overlap(a, b).T
    guess = sg.project_scf_guess(src, target_integrals=ints, **args)
    assert guess.charge == guess.spin == spin
    assert guess.geometry_basis_fingerprint == compute_geometry_basis_fingerprint(target, b)
    assert 0.9 < guess.min_projected_weight < 1
    if kind == "rohf":
        assert guess.initial_density is None
        c = guess.initial_mo_coefficients
        assert not c.flags.writeable
        np.testing.assert_allclose(c.T @ s @ c, np.eye(b.n_ao), rtol=0, atol=1e-12)
        for count in (src.n_beta, src.n_alpha):
            density = c[:, :count] @ c[:, :count].T
            _check_projection(density, src.mo_coefficients[:, :count], s, cross)
    elif spin:
        assert guess.initial_mo_coefficients is None
        pa, pb = guess.initial_density
        assert not pa.flags.writeable and not pb.flags.writeable
        _check_projection(pa, src.mo_coefficients_alpha[:, : src.n_alpha], s, cross)
        _check_projection(pb, src.mo_coefficients_beta[:, : src.n_beta], s, cross)
    else:
        assert guess.initial_mo_coefficients is None
        assert not guess.initial_density.flags.writeable
        _check_projection(guess.initial_density, src.mo_coefficients[:, : src.n_occ], s, cross, 2)

    warm = _solve(kind, target, b, ints, guess)
    cold = _solve(kind, target, b, ints)
    assert warm.converged and cold.converged
    retained = guess.occupied_overlap(warm)
    assert 0.99 < retained <= 1.0
    assert guess.occupied_overlap(cold) == pytest.approx(retained, abs=2e-7)
    with pytest.raises(ValueError, match="target geometry"):
        guess.occupied_overlap(src)
    assert warm.backend_used == cold.backend_used == src.backend_used == "cpu"
    assert warm.total_energy == pytest.approx(cold.total_energy, rel=0, abs=1e-9)
    fields = ("density_matrix",)
    if kind == "rohf":
        fields = ("density_alpha", "density_beta")
    elif spin:
        fields = ("density_matrix_alpha", "density_matrix_beta")
    for name in fields:
        np.testing.assert_allclose(getattr(warm, name), getattr(cold, name), atol=2e-7, rtol=0)
    if kind == "rhf":
        warm_force, cold_force = (
            run_rhf_gradient(
                target, b, rhf_result=result, integrals=ints, backend="cpu", eri_backend="cpu"
            ).forces
            for result in (warm, cold)
        )
        np.testing.assert_allclose(warm_force, cold_force, atol=1e-8, rtol=0)


@pytest.fixture(scope="module")
def restricted():
    source = _lih(0)
    ints = build_ri_integrals(source, "sto-3g", eri_backend="cpu")
    return source, run_rhf(ints, config=RHFConfig(backend="cpu"))


def test_identity_rejections(restricted):
    source, result = restricted
    target = _lih(0.02)
    args = _args(source, target)
    with pytest.raises(ValueError, match="converged"):
        sg.project_scf_guess(replace(result, converged=False), **args)
    with pytest.raises(ValueError, match="fingerprint"):
        sg.project_scf_guess(result, **_args(target, source))
    with pytest.raises(ValueError, match="fingerprints"):
        sg.project_scf_guess(
            replace(result, geometry_fingerprint=None, geometry_basis_fingerprint=None), **args
        )
    with pytest.raises(ValueError, match="ordered elements"):
        sg.project_scf_guess(result, **_args(source, _lih(0.02, charge=1, spin=1)))
    reversed_target = MolecularSystem.from_positions(["H", "Li"], target.positions_bohr[::-1])
    with pytest.raises(ValueError, match="ordered elements"):
        sg.project_scf_guess(result, **_args(source, reversed_target))
    with pytest.raises(ValueError, match="occupations"):
        sg.project_scf_guess(result, **_args(_lih(0, spin=2), _lih(0.02, spin=2)))
    with pytest.raises(ValueError, match="center_bohr"):
        sg.project_scf_guess(result, **dict(args, target_basis=args["source_basis"]))
    with pytest.raises(ValueError, match="basis definitions"):
        sg.project_scf_guess(result, **dict(args, target_basis=load_basis(target, "def2-svp")))
    with pytest.raises(ValueError, match="occupied orbitals"):
        sg.project_scf_guess(replace(result, density_matrix=result.density_matrix + 0.01), **args)
    broken = result.mo_coefficients.copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        sg.project_scf_guess(replace(result, mo_coefficients=broken), **args)


def test_target_overlap_reuse_requires_bound_integrals(monkeypatch, restricted):
    source, result = restricted
    target = _lih(0.02)
    args = _args(source, target)
    ints = build_ri_integrals(target, args["target_basis"], eri_backend="cpu")
    baseline = sg.project_scf_guess(result, **args)
    calls = 0

    def cross_only(a, b):
        nonlocal calls
        assert a is args["target_basis"] and b is args["source_basis"]
        calls += 1
        return compute_cross_ao_overlap(a, b)

    monkeypatch.setattr(sg, "compute_cross_ao_overlap", cross_only)
    monkeypatch.setattr(sg, "compute_overlap", lambda *_: pytest.fail("target overlap rebuilt"))
    for bad in (
        build_ri_integrals(source, args["source_basis"], eri_backend="cpu"),
        replace(ints, geometry_basis_fingerprint=None),
        replace(ints, basis_fingerprint=result.basis_fingerprint),
        replace(ints, n_electrons=ints.n_electrons - 1),
    ):
        with pytest.raises(ValueError, match="target_integrals|basis fingerprint"):
            sg.project_scf_guess(result, target_integrals=bad, **args)
    assert calls == 0
    reused = sg.project_scf_guess(result, target_integrals=ints, **args)
    assert calls == 1
    np.testing.assert_allclose(reused.initial_density, baseline.initial_density, rtol=0, atol=1e-12)


def test_projecting_the_same_occupied_subspace_is_gauge_invariant(restricted):
    source, result = restricted
    c = result.mo_coefficients.copy()
    c[:, :2] = c[:, :2] @ np.array([[0.8, 0.6], [-0.6, 0.8]])
    rotated = replace(result, mo_coefficients=c)
    guess = sg.project_scf_guess(rotated, **_args(source, source), min_projected_weight=1)
    assert guess.min_projected_weight == pytest.approx(1)
    np.testing.assert_allclose(guess.initial_density, result.density_matrix, atol=1e-12, rtol=0)


def test_projected_weight_does_not_hide_a_change_of_occupied_state(restricted):
    source, result = restricted
    guess = sg.project_scf_guess(result, **_args(source, source))
    assert guess.min_projected_weight == pytest.approx(1.0)
    assert guess.occupied_overlap(result) == pytest.approx(1.0)
    damaged = guess.occupied_coefficients[0].copy()
    damaged[:, 0] *= 1.5
    with pytest.raises(ValueError, match="invalid occupied-space"):
        replace(guess, occupied_coefficients=(damaged,)).occupied_overlap(result)
    mo = result.mo_coefficients.copy()
    mo[:, [0, -1]] = mo[:, [-1, 0]]
    c = mo[:, : result.n_occ]
    switched = replace(result, mo_coefficients=mo, density_matrix=2 * c @ c.T)
    assert guess.occupied_overlap(switched) == pytest.approx(0, abs=1e-12)
    with pytest.raises(ValueError, match="converged"):
        guess.occupied_overlap(replace(result, converged=False))


def test_uks_projection_allows_recovery_without_replaying_the_guess(monkeypatch):
    from mlx_atomistic.qc import mol_ks

    source, target = (_lih(x, charge=1, spin=1) for x in (0, 0.02))
    args = _args(source, target)
    a, b = args["source_basis"], args["target_basis"]
    src = _solve("uks", source, a, build_ri_integrals(source, a, eri_backend="cpu"))
    guess = sg.project_scf_guess(src, **args)
    target_ri = build_ri_integrals(target, b, eri_backend="cpu")
    starts = []
    solve = mol_ks._run_uks_scf

    def suspect(*args, **kwargs):
        starts.append(kwargs["initial_guess"])
        assert not kwargs["is_start_chosen"]
        result, _ = solve(*args, **kwargs)
        return result, 1.0  # A persistent charge-transfer warning.

    monkeypatch.setattr(mol_ks, "_run_uks_scf", suspect)
    with pytest.warns(RuntimeWarning, match="reported as not converged"):
        result = _solve("uks", target, b, target_ri, guess)
    assert starts == [guess, None, None]
    assert result.charge_transfer_suspected and not result.converged


def test_known_rohf_instability_cannot_be_silently_carried_forward():
    source = _lih(0, charge=1, spin=1)
    args = _args(source, source)
    ri = build_ri_integrals(source, args["source_basis"], eri_backend="cpu")
    result = _solve("rohf", source, args["source_basis"], ri)
    unstable = replace(result, stability="unstable", lowest_curvature=-0.01)
    with pytest.raises(ValueError, match="unstable"):
        sg.project_scf_guess(unstable, **args)


def test_projection_loss_and_rank_rejected(restricted):
    source, result = restricted
    with pytest.raises(ValueError, match="projected weight"):
        sg.project_scf_guess(result, **_args(source, _lih(10)))
    with pytest.raises(ValueError, match="rank"):
        sg.project_scf_guess(result, **_args(source, source), lindep_ao=1e4)
    far = replace(source, positions_bohr=source.positions_bohr + 1000)
    with pytest.raises(ValueError, match="rank"):
        sg.project_scf_guess(result, **_args(source, far), min_projected_weight=0)


def test_projected_guess_keeps_exchange_low_rank_and_binds_the_target(monkeypatch, restricted):
    from mlx_atomistic.qc import rhf

    source, result = restricted
    target = _lih(0.08)
    args = _args(source, target)
    ri = build_ri_integrals(target, args["target_basis"], eri_backend="cpu")
    guess = sg.project_scf_guess(result, target_integrals=ri, **args)
    cpu = RHFConfig(backend="cpu")
    original = rhf._build_exchange_half
    widths = []

    def record(b_tensor, c_occ, **kwargs):
        widths.append(c_occ.shape[1])
        return original(b_tensor, c_occ, **kwargs)

    monkeypatch.setattr(rhf, "_build_exchange_half", record)
    monkeypatch.setattr(
        rhf, "_build_exchange_half_from_density", lambda *_: pytest.fail("dense exchange")
    )
    solved = run_rhf(ri, config=cpu, initial_guess=guess)
    assert solved.converged and widths == [result.n_occ] * solved.iterations
    assert guess.occupied_coefficients[0].shape == (ri.n_ao, result.n_occ)
    assert not guess.occupied_coefficients[0].flags.writeable
    widths.clear()
    with pytest.raises(ValueError, match="only initial"):
        run_rhf(ri, config=cpu, initial_guess=guess, initial_density=result.density_matrix)
    with pytest.raises(ValueError, match="geometry"):
        run_rhf(build_ri_integrals(source, "sto-3g"), config=cpu, initial_guess=guess)
    with pytest.raises(ValueError, match="cutoff"):
        run_rhf(ri, config=replace(cpu, lindep_ao=1e-6), initial_guess=guess)
    with pytest.raises(ValueError, match="layout"):
        run_uhf(ri, config=UHFConfig(backend="cpu"), initial_guess=guess, spin=0)
    assert not widths


@pytest.mark.gpu
def test_projected_rhf_uses_metal_exchange(restricted):
    import mlx.core as mx

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    source, result = restricted
    target = _lih(0.08)
    args = _args(source, target)
    ri = build_ri_integrals(target, args["target_basis"], eri_backend="cpu")
    guess = sg.project_scf_guess(result, target_integrals=ri, **args)
    cpu = run_rhf(ri, config=RHFConfig(backend="cpu"))
    config = RHFConfig(backend="mlx_fp32", energy_tol=1e-6, density_tol=1e-5, grad_tol=1e-5)
    gpu = run_rhf(ri, config=config, initial_guess=guess)
    assert cpu.converged and gpu.converged
    assert gpu.backend_used == "mlx_fp32" and gpu.eri_precision == "fp64"
    assert any(info.route == "gpu_fp32" for info in gpu.gemm_info)
    assert abs(gpu.total_energy - cpu.total_energy) < 1e-5
    np.testing.assert_allclose(gpu.density_matrix, cpu.density_matrix, atol=1e-4, rtol=0)


def test_zero_beta_channel():
    source = MolecularSystem.from_positions(["H"], [[0, 0, 0]], spin=1)
    target = replace(source, positions_bohr=source.positions_bohr + 0.02)
    ints = build_ri_integrals(source, "sto-3g", eri_backend="cpu")
    result = _solve("uhf", source, None, ints)
    args = _args(source, target)
    pa, pb = sg.project_scf_guess(result, **args).initial_density
    np.testing.assert_allclose(pa @ compute_overlap(args["target_basis"]), np.eye(1), atol=1e-13)
    assert not np.any(pb)


def test_admission_precedes_overlaps(monkeypatch, restricted):
    source, result = restricted
    args = _args(source, source)
    expected_cross = _cross_overlap_bytes(args["target_basis"], args["source_basis"])

    def refuse(*, additional_bytes):
        assert additional_bytes >= expected_cross + 3 * result.overlap_matrix.nbytes
        raise MemoryError("denied")

    monkeypatch.setattr(sg._admission, "admit", refuse)
    monkeypatch.setattr(sg, "compute_cross_ao_overlap", lambda *_: pytest.fail("overlap built"))
    monkeypatch.setattr(sg, "compute_overlap", lambda *_: pytest.fail("target overlap built"))
    with pytest.raises(MemoryError, match="denied"):
        sg.project_scf_guess(result, **args)


def test_upfront_budget_covers_cross_overlap_and_uses_symmetric_overlap(monkeypatch, restricted):
    source, result = restricted
    target = _lih(0.02)
    args = _args(source, target)
    events: list[tuple[str, int]] = []
    real_admit = sg._admission.admit
    real_eigh = sg.scipy.linalg.eigh

    def record_admit(*a, additional_bytes=0, **kw):
        events.append(("admit", additional_bytes))
        return real_admit(*a, additional_bytes=additional_bytes, **kw)

    def record_cross(a, b):
        assert a is args["target_basis"] and b is args["source_basis"]
        events.append(("cross", 0))
        return compute_cross_ao_overlap(a, b)

    def record_overlap(basis):
        assert basis is args["target_basis"]
        events.append(("overlap", 0))
        return compute_overlap(basis)

    def record_eigh(*a, **kw):
        events.append(("eigh", 0))
        return real_eigh(*a, **kw)

    monkeypatch.setattr(sg._admission, "admit", record_admit)
    monkeypatch.setattr(sg, "compute_cross_ao_overlap", record_cross)
    monkeypatch.setattr(sg, "compute_overlap", record_overlap)
    monkeypatch.setattr(sg.scipy.linalg, "eigh", record_eigh)
    guess = sg.project_scf_guess(result, **args)
    order = [name for name, _ in events]
    assert order == ["admit", "cross", "admit", "overlap", "eigh"]
    upfront, inner = events[0][1], events[2][1]
    assert inner == _cross_overlap_bytes(args["target_basis"], args["source_basis"])
    assert upfront > inner
    density = guess.initial_density
    assert np.array_equal(density, density.T)
    assert len(events) == 6 and events[-1][0] == "admit"


def test_target_overlap_psd_and_symmetry_guard(restricted):
    source, result = restricted
    target = _lih(0.02)
    args = _args(source, target)
    ints = build_ri_integrals(target, args["target_basis"], eri_backend="cpu")
    bad_overlap = ints.overlap.copy()
    bad_overlap[0, 0] = -1.0
    with pytest.raises(ValueError, match="positive semidefinite"):
        sg.project_scf_guess(result, target_integrals=replace(ints, overlap=bad_overlap), **args)

    asym_overlap = ints.overlap.copy()
    asym_overlap[0, 1] += 4e-11
    asym_overlap[1, 0] -= 4e-11
    guess = sg.project_scf_guess(
        result, target_integrals=replace(ints, overlap=asym_overlap), **args
    )
    baseline = sg.project_scf_guess(result, target_integrals=ints, **args)
    density = guess.initial_density
    assert np.array_equal(density, density.T)
    np.testing.assert_allclose(density, baseline.initial_density, rtol=0, atol=1e-12)


def test_lindep_zero_and_ill_conditioned_projection():
    # 1. A duplicated shell creates a numerical-zero overlap eigenvalue that lindep_ao=0 must drop.
    source = _lih(0)
    target = _lih(0.02)
    base_src = load_basis(source, "sto-3g")
    base_tgt = load_basis(target, "sto-3g")
    dup_src = replace(
        base_src,
        shells=(*base_src.shells, base_src.shells[-1]),
        n_ao=base_src.n_ao + base_src.shells[-1].n_functions,
    )
    dup_tgt = replace(
        base_tgt,
        shells=(*base_tgt.shells, base_tgt.shells[-1]),
        n_ao=base_tgt.n_ao + base_tgt.shells[-1].n_functions,
    )
    src_ints = build_ri_integrals(source, dup_src, eri_backend="cpu")
    src_res = run_rhf(src_ints, config=RHFConfig(backend="cpu"))
    guess_zero = sg.project_scf_guess(
        src_res,
        source_system=source,
        source_basis=dup_src,
        target_system=target,
        target_basis=dup_tgt,
        lindep_ao=0.0,
    )
    guess_ref = sg.project_scf_guess(
        src_res,
        source_system=source,
        source_basis=dup_src,
        target_system=target,
        target_basis=dup_tgt,
        lindep_ao=1e-10,
    )
    assert np.array_equal(guess_zero.initial_density, guess_zero.initial_density.T)
    np.testing.assert_allclose(
        guess_zero.initial_density, guess_ref.initial_density, rtol=0, atol=1e-12
    )
    # Projection and a new solve must keep exactly the same virtual dimension.
    rohf = run_rohf(src_ints, config=ROHFConfig(backend="cpu"))
    tgt_ints = build_ri_integrals(target, dup_tgt, eri_backend="cpu")
    projected = sg.project_scf_guess(
        rohf, source_system=source, source_basis=dup_src,
        target_system=target, target_basis=dup_tgt, target_integrals=tgt_ints, lindep_ao=0.0,
    )
    solved = run_rohf(
        tgt_ints, config=ROHFConfig(backend="cpu", lindep_ao=0.0), initial_guess=projected,
    )
    assert solved.converged and solved.n_mo == projected.initial_mo_coefficients.shape[1]

    # 2. Condition-number-scaled rank floor rejects roundoff-sized singular values at threshold=0.
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    evals = np.array([1e-10, 1e-6, 1e-3, 0.1, 0.5, 2.0, 10.0, 50.0], dtype=np.float64)
    overlap = q @ np.diag(evals) @ q.T
    overlap = 0.5 * (overlap + overlap.T)
    e_vals, e_vecs = sg.scipy.linalg.eigh(overlap, check_finite=False)
    x = e_vecs / np.sqrt(e_vals)
    cond_sqrt = float(np.sqrt(e_vals[-1] / e_vals[0]))
    occ = e_vecs[:, [-1]] / np.sqrt(e_vals[-1])
    noise_cross = 1e-11 * (e_vecs[:, [0]] * np.sqrt(e_vals[0])) @ (occ.T @ overlap)
    with pytest.raises(ValueError, match="lost rank"):
        sg._project_channel(
            occ, x, noise_cross, overlap, 0.0, shared_orbitals=False, overlap_cond_sqrt=cond_sqrt
        )

    # 3. Ill-conditioned ROHF full-virtual frame passes despite virtual AO cancellation error.
    c_rohf, weight = sg._project_channel(
        occ, x, overlap, overlap, 0.9, shared_orbitals=True, overlap_cond_sqrt=cond_sqrt
    )
    assert c_rohf.shape == (8, 8) and np.all(np.isfinite(c_rohf))
    assert weight == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(c_rohf[:, :1].T @ overlap @ c_rohf[:, :1], np.eye(1), atol=1e-12)
