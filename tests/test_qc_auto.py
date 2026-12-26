"""Exercise QC dispatch independently of expensive reference engines."""

from contextlib import nullcontext
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, Hardware
from mlx_atomistic.qc import (
    RHFConfig,
    RIIntegrals,
    RIMP2Config,
    RIUMP2Config,
    UHFConfig,
    _dispatch,
    mp2,
    run_rhf,
    run_rimp2,
    run_riump2,
    run_uhf,
    ump2,
)

_HOST = Hardware("darwin", True, True, 27, 10, 32 << 30)
_SMALL = dict(ozaki_min_ops=0, ozaki_min_dim=0)


@pytest.fixture
def tiny_ri():
    rng = np.random.default_rng(771)
    b = rng.standard_normal((24, 8, 8)) * 0.01
    return RIIntegrals(
        overlap=np.eye(8),
        kinetic=np.diag(np.linspace(-2.0, 2.0, 8)),
        nuclear=np.zeros((8, 8)),
        b_tensor=b + b.transpose(0, 2, 1),
        nuclear_repulsion_energy=1.0,
        n_electrons=6,
    )


@pytest.fixture
def small_crossover(monkeypatch):
    # Exercise real solver paths on a tiny example without timing hardware in CI.
    monkeypatch.setattr(_dispatch, "_MIN_EXCHANGE_ROWS", 1)
    monkeypatch.setattr(_dispatch, "_MIN_CORRELATION_ROWS", 1)


def _channel(occ, virt, gap=0.5):
    return np.ones((occ, virt, 256)), np.zeros(occ), np.full(virt, gap)


def test_small_solvers_skip_device_probe(tiny_ri, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Small problems must not probe the device")

    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE")
    monkeypatch.setattr(_dispatch.metal, "hardware", unexpected)
    rhf = run_rhf(tiny_ri)
    uhf = run_uhf(tiny_ri, spin=2)
    assert rhf.backend_used == uhf.backend_used == "cpu"
    assert run_rimp2(rhf, tiny_ri).backend_used == "cpu"
    assert run_riump2(uhf, tiny_ri).backend_used == "cpu"


def test_automatic_crossover_shapes(monkeypatch):
    monkeypatch.setattr(_dispatch, "_auto_host", lambda workspace: (_HOST, 24 << 30))
    assert _dispatch.plan_exchange(RHFConfig(), 326, 1653, (68,))[0] == "cpu"
    assert _dispatch.plan_exchange(RHFConfig(), 1536, 16, (192,))[0] == "ozaki"
    assert _dispatch.plan_exchange(UHFConfig(), 1536, 16, (193, 191))[0] == "ozaki"
    # A small problem stays on CPU even when a caller lifts the per-GEMM limits.
    resolve = _dispatch.plan_auto_correlation
    assert resolve(RIMP2Config(**_SMALL), 256, (_channel(8, 64),)) == (None, None)
    assert resolve(RIMP2Config(), 256, (_channel(32, 128),)) == (_HOST, 32)
    assert resolve(RIUMP2Config(), 256, (_channel(33, 120), _channel(31, 122))) == (_HOST, 33)
    # The wider pair must split. No common block leaves two large enough tails.
    assert resolve(RIUMP2Config(), 256, (_channel(33, 127), _channel(31, 129))) == (None, None)


def test_host_factor_budget_and_integer_width(tiny_ri, monkeypatch, small_crossover):
    for cls in (RHFConfig, UHFConfig, RIMP2Config, RIUMP2Config):
        for prefix in (np.int8(18), np.int32(16)):
            cfg = cls(ozaki_target_prefix=prefix)
            assert type(cfg.ozaki_target_prefix) is int
            assert cfg.ozaki_target_prefix == prefix
    count = _dispatch.resident_factor_bytes
    b = tiny_ri.b_tensor
    assert count(None, b) == count(tiny_ri, b.view()) == b.nbytes
    assert count(tiny_ri, b[:1]) == b.nbytes
    split = replace(tiny_ri, b_tensor_mp2=b.copy())
    assert count(split, split.b_tensor_mp2) == 2 * b.nbytes
    assert count(split, b.copy()) == 3 * b.nbytes
    monkeypatch.setattr(_dispatch, "_auto_host", lambda workspace: (_HOST, 16 << 30))
    assert _dispatch.plan_exchange(RHFConfig(), 2048, 512, (256,))[0] == "cpu"
    channel = _channel(8, 16)
    cfg = RIMP2Config(**_SMALL)
    assert _dispatch.plan_auto_correlation(cfg, 256, (channel,))[0] == _HOST
    assert _dispatch.plan_auto_correlation(cfg, 256, (channel,), resident_bytes=16 << 30) == (
        None,
        None,
    )


def test_auto_defaults_and_cpu_override(tiny_ri, monkeypatch, small_crossover):
    def unexpected(*args, **kwargs):
        pytest.fail("CPU override must precede device admission and pre-rounding")

    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", " CPU ")
    monkeypatch.setattr(_dispatch.metal, "hardware", unexpected)
    monkeypatch.setattr(mp2, "_preround_b_iap_inplace", unexpected)
    monkeypatch.setattr(ump2, "_preround_b_iap_inplace", unexpected)
    configs = [cls(**_SMALL) for cls in (RHFConfig, UHFConfig, RIMP2Config, RIUMP2Config)]
    rhf = run_rhf(tiny_ri, config=configs[0])
    uhf = run_uhf(tiny_ri, spin=2, config=configs[1])
    closed = run_rimp2(rhf, tiny_ri, config=configs[2])
    opened = run_riump2(uhf, tiny_ri, config=configs[3])
    assert all(cfg.backend == "auto" for cfg in configs)
    for result in (rhf, uhf, closed, opened):
        assert result.backend_used == "cpu"
        assert all(item.route == "blas" for item in result.gemm_info)
    assert rhf.converged and uhf.converged
    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE")
    for cfg in configs[:2]:
        assert _dispatch.plan_exchange(replace(cfg, backend="cpu"), 5000, 8000, (50,))[0] == "cpu"
    assert run_rimp2(rhf, tiny_ri, config=RIMP2Config(backend="cpu")).backend_used == "cpu"
    assert run_riump2(uhf, tiny_ri, config=RIUMP2Config(backend="cpu")).backend_used == "cpu"


def test_no_work_and_frozen_spin(tiny_ri):
    rhf = run_rhf(tiny_ri)
    closed = run_rimp2(rhf, tiny_ri, config=RIMP2Config(n_frozen=rhf.n_occ))
    assert closed.backend_used == "cpu" and not closed.gemm_info
    assert closed.correlation_energy == 0
    uhf = run_uhf(tiny_ri, spin=2)
    opened = run_riump2(uhf, tiny_ri, config=RIUMP2Config(n_frozen=uhf.n_beta))
    assert opened.backend_used == "cpu" and opened.alpha_alpha_energy < 0
    assert opened.opposite_spin_energy == opened.beta_beta_energy == 0


def test_cpu_stream_and_unavailable_hardware(monkeypatch):
    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE")
    with mx.stream(mx.cpu):
        assert _dispatch._auto_host(MAX_WORKSPACE) is None
    for rejected in (
        replace(_HOST, apple_family=9),
        replace(_HOST, recommended_bytes=None),
        replace(_HOST, macos_major=25),
        replace(_HOST, metal=False),
    ):
        monkeypatch.setattr(_dispatch.metal, "hardware", lambda host=rejected: host)
        assert _dispatch._auto_host(MAX_WORKSPACE) is None

    monkeypatch.setattr(_dispatch.metal, "hardware", lambda: _HOST)
    assert _dispatch._auto_host(0) is None
    assert _dispatch._auto_host(1) is None
    monkeypatch.setattr(_dispatch, "_effective_qc_allocator_limits", lambda: (1000, 100))
    monkeypatch.setattr(mx, "get_active_memory", lambda: 300)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 700)
    assert _dispatch._auto_host(MAX_WORKSPACE) is None
    monkeypatch.setattr(_dispatch, "_effective_qc_allocator_limits", lambda: (4000, 100))
    monkeypatch.setattr(mx, "get_memory_limit", lambda: 1500)
    assert _dispatch._auto_host(MAX_WORKSPACE) == (_HOST, 500)


def test_exchange_checks_both_spins_and_tolerances(monkeypatch, small_crossover):
    monkeypatch.setattr(_dispatch, "_auto_host", lambda workspace: (_HOST, 24 << 30))
    config = UHFConfig(ozaki_min_dim=32, ozaki_min_ops=0)
    resolve = _dispatch.plan_exchange
    assert resolve(config, 64, 16, (3, 2))[0] == "ozaki"
    assert resolve(config, 64, 16, (3, 1))[0] == "cpu"
    assert resolve(config, 64, 16, (3, 0))[0] == "ozaki"
    for tol in ("energy_tol", "density_tol", "grad_tol"):
        assert resolve(replace(config, **{tol: 1e-12}), 64, 16, (3, 2))[0] == "cpu"
    # The minimum admissible hardware tile can fit while a real block cannot.
    tiny = RHFConfig(ozaki_workspace_bytes=150_000, **_SMALL)
    assert resolve(tiny, 64, 4, (64,))[0] == "cpu"
    assert resolve(replace(tiny, ozaki_workspace_bytes=MAX_WORKSPACE), 64, 4, (64,))[0] == "ozaki"


def test_correlation_requires_all_channels_and_tails(monkeypatch, small_crossover):
    monkeypatch.setattr(_dispatch, "_auto_host", lambda workspace: (_HOST, 24 << 30))
    resolve = _dispatch.plan_auto_correlation
    config = RIUMP2Config(block_size=4, ozaki_min_dim=32, ozaki_min_ops=0)
    good = _channel(8, 16)
    assert resolve(config, 256, (good, _channel(6, 17))) == (_HOST, 4)
    # A final block of one occupied orbital falls below the requested minimum.
    assert resolve(config, 256, (good, _channel(5, 17))) == (None, 4)
    assert resolve(config, 256, (good, _channel(8, 16, 1e-13))) == (None, 4)
    assert resolve(config, 256, (good, (None, np.empty(0), np.empty(7)))) == (_HOST, 4)
    assert resolve(config, 65_537, (good,)) == (None, 4)
    assert resolve(replace(config, ozaki_workspace_bytes=150_000), 256, (good,)) == (None, 4)
    unsafe = _channel(8, 16)
    unsafe[0].fill(1e30)
    assert resolve(config, 256, (good, unsafe)) == (None, 4)
    monkeypatch.setattr(_dispatch, "_auto_host", lambda workspace: (_HOST, 1024))
    assert resolve(config, 256, (good,)) == (None, 4)


def test_rejected_plan_keeps_cpu_inputs(tiny_ri, monkeypatch, small_crossover):
    monkeypatch.setattr(_dispatch, "_auto_host", lambda workspace: (_HOST, 24 << 30))
    rhf = run_rhf(tiny_ri, config=RHFConfig(backend="cpu"))
    uhf = run_uhf(tiny_ri, spin=2, config=UHFConfig(backend="cpu"))
    for solve, reference, config in (
        (run_rimp2, rhf, RIMP2Config),
        (run_riump2, uhf, RIUMP2Config),
    ):
        cfg = config(ozaki_workspace_bytes=1, **_SMALL)
        expected = solve(reference, tiny_ri, config=replace(cfg, backend="cpu"))
        actual = solve(reference, tiny_ri, config=cfg)
        assert actual.backend_used == "cpu" and cfg.backend == "auto"
        assert actual.correlation_energy == expected.correlation_energy


def test_metal_error_is_not_retried_on_cpu(tiny_ri, monkeypatch, small_crossover):
    def failed_contraction(*args, **kwargs):
        raise ArithmeticError("Metal reduction failed")

    monkeypatch.setattr(_dispatch, "_auto_host", lambda workspace: (_HOST, 24 << 30))
    for module in (mp2, ump2):
        monkeypatch.setattr(module, "bounded_qc_allocator", nullcontext)
        monkeypatch.setattr(module, "run_rimp2_ozaki_metal", failed_contraction)
    rhf = run_rhf(tiny_ri, config=RHFConfig(backend="cpu"))
    uhf = run_uhf(tiny_ri, spin=2, config=UHFConfig(backend="cpu"))
    with pytest.raises(ArithmeticError, match="Metal reduction failed"):
        run_rimp2(rhf, tiny_ri, config=RIMP2Config(**_SMALL))
    with pytest.raises(ArithmeticError, match="Metal reduction failed"):
        run_riump2(uhf, tiny_ri, config=RIUMP2Config(**_SMALL))


def _two_transition_integrals(occ, virt, aux):
    n = occ + virt
    energies = np.interp(np.arange(n), [0, occ - 2, occ + 1, n - 1], [-2.0, -1.0, 1.0, 2.0])
    b = np.zeros((aux, n, n))
    b[0, 0, -1] = b[0, -1, 0] = 0.5
    b[0, occ - 2, occ + 1] = b[0, occ + 1, occ - 2] = 0.25
    return RIIntegrals(
        overlap=np.eye(n),
        kinetic=np.diag(energies),
        nuclear=np.zeros((n, n)),
        b_tensor=np.zeros((1, n, n)),
        b_tensor_mp2=b,
        nuclear_repulsion_energy=0.0,
        n_electrons=2 * occ,
    )


def _check_two_transitions(ri, expected_backend):
    # Both spins have the same two nonzero transitions across the first and
    # last tiles. Their gaps are 4 and 2. Only the cross terms survive exchange.
    closed = run_rimp2(run_rhf(ri), ri)
    opened = run_riump2(run_uhf(ri, spin=2), ri)
    for result in (closed, opened):
        assert result.backend_used == expected_backend
        if expected_backend == "ozaki":
            assert result.gemm_info and all(
                g.route == "gpu" and g.reason == "prepacked Metal 4" for g in result.gemm_info
            )
        assert abs(result.opposite_spin_energy + (1 / 128 + 1 / 1024 + 1 / 192)) < 1e-12
        assert abs(result.same_spin_energy + 1 / 192) < 1e-12
    assert abs(opened.alpha_alpha_energy + 1 / 384) < 1e-12
    assert abs(opened.beta_beta_energy + 1 / 384) < 1e-12


def test_two_transition_cpu_energies():
    _check_two_transitions(_two_transition_integrals(5, 7, 8), "cpu")


@pytest.mark.gpu
@pytest.mark.integration
def test_default_auto_analytic_energies(ozaki_gpu, monkeypatch):
    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE")
    _check_two_transitions(_two_transition_integrals(48, 128, 1024), "ozaki")


@pytest.mark.gpu
@pytest.mark.integration
def test_automatic_metal_routes_and_explicit_cpu(tiny_ri, ozaki_gpu, monkeypatch, small_crossover):
    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE")
    for scf, corr, hf_config, mp_config, kwargs in (
        (run_rhf, run_rimp2, RHFConfig, RIMP2Config, {}),
        (run_uhf, run_riump2, UHFConfig, RIUMP2Config, {"spin": 2}),
    ):
        cfg = hf_config(**_SMALL)
        ref = scf(tiny_ri, config=replace(cfg, backend="cpu"), **kwargs)
        result = scf(tiny_ri, config=cfg, **kwargs)
        assert ref.converged and result.converged
        assert result.backend_used == "ozaki" and ref.backend_used == "cpu"
        assert result.gemm_info and all(g.route == "gpu" for g in result.gemm_info)
        assert abs(ref.total_energy - result.total_energy) < 1e-10
        cfg = mp_config(**_SMALL)
        expected = corr(ref, tiny_ri, config=replace(cfg, backend="cpu"))
        actual = corr(result, tiny_ri, config=cfg)
        assert actual.backend_used == "ozaki" and expected.backend_used == "cpu"
        assert actual.gemm_info and all(g.route == "gpu" for g in actual.gemm_info)
        assert abs(expected.correlation_energy - actual.correlation_energy) < 1e-10
        assert cfg.backend == "auto"
