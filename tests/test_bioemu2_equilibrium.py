"""Tests for BioEmu-2 equilibrium mode, FP32 matmul, trajectories, and ensembles."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _bioemu2_model as bioemu2_model
from mlx_atomistic import _metal_precision as metal_precision
from mlx_atomistic._bioemu2_features import (
    CHIGNOLIN_NUM_ATOMS,
    BioEmu2Features,
    build_chignolin_features,
    encode_atom_name,
)
from mlx_atomistic._bioemu2_model import (
    BIOEMU2_MODE_METHOD_IDS,
    BIOEMU2_MODE_STEP_SCALES,
    DEFAULT_EDM_GAMMA_0,
    DEFAULT_EDM_GAMMA_MIN,
    DEFAULT_EDM_NOISE_SCALE,
    DEFAULT_EDM_RHO,
    compute_static_context,
    compute_trunk_embeddings,
    run_edm_sampler,
    sample_bioemu2_ensemble,
)
from mlx_atomistic._bioemu2_weights import (
    BioEmu2Config,
    expected_bioemu2_tensor_specs,
    load_bioemu2_checkpoint,
    load_bioemu2_config,
)


def _tiny_config() -> BioEmu2Config:
    """Return a compact BioEmu-2 configuration for fast CPU unit tests."""
    return BioEmu2Config(
        token_s=16,
        token_z=8,
        s_input_dim=87,
        msa_s=8,
        msa_blocks=1,
        pairmixer_blocks=1,
        atom_s=8,
        atom_z=4,
        a_s=16,
        a_z=8,
        atoms_per_window_queries=4,
        atoms_per_window_keys=8,
        atom_attention_heads=2,
        token_attention_heads=2,
        dim_fourier=8,
        diffusion_transformer_depth=1,
        conditioning_transition_layers=1,
        num_token_types=33,
        num_msa_tokens=33,
        num_pocket_classes=4,
        num_bins_distogram=8,
        sigma_min=0.0004,
        sigma_max=160.0,
        sigma_data=16.0,
        use_contact_conditioning=True,
        use_method_conditioning=True,
        embed_method_into_pairs=True,
        use_paired_feature=True,
        use_unconditional_branch=True,
        use_lns=False,
        use_dynamics_conditioning=True,
        downscale_condition_contrib=True,
        dt_embed_num_timescales=4,
        atom_encoder_depth=1,
        atom_encoder_heads=2,
        r_max=4,
        s_max=2,
        num_method_types=17,
        num_contact_classes=5,
        coupling_transition_expansion_factor=2,
    )


def _make_tiny_weights(config: BioEmu2Config, seed: int = 17) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    weights: dict[str, mx.array] = {}
    for key, (shape, _dtype) in expected_bioemu2_tensor_specs(config).items():
        if key.endswith(".taus"):
            arr = np.exp(np.linspace(-2.0, 1.0, shape[0], dtype=np.float64)).astype(np.float32)
        elif key.endswith(".quality_factors"):
            arr = np.linspace(0.5, 2.0, shape[0], dtype=np.float64).astype(np.float32)
        else:
            arr = rng.normal(0.0, 0.12, size=shape).astype(np.float32)
        weights[key] = mx.array(arr, dtype=mx.float32)
    return weights


def _make_tiny_features(
    *,
    num_atoms_padded: int = 8,
    method_id: int = 7,
    seed: int = 13,
) -> BioEmu2Features:
    rng = np.random.default_rng(seed)
    num_tokens = 4
    num_atoms = 6
    num_seqs = 1

    template_coords = np.zeros((1, num_atoms_padded, 3), dtype=np.float32)
    template_coords[0, :num_atoms] = rng.normal(0.0, 1.0, size=(num_atoms, 3)).astype(np.float32)
    charge = np.zeros((1, num_atoms_padded), dtype=np.float32)
    element = np.zeros((1, num_atoms_padded), dtype=np.int32)
    element[0, :num_atoms] = np.array([7, 6, 6, 8, 6, 7], dtype=np.int32)
    name_encoding = np.zeros((1, num_atoms_padded, 4), dtype=np.int32)
    for idx, atom_name in enumerate(("N", "CA", "C", "O", "CB", "CG")):
        name_encoding[0, idx] = np.asarray(encode_atom_name(atom_name, max_pad=4), dtype=np.int32)
    ref_space_uid = np.full((1, num_atoms_padded), -1, dtype=np.int32)
    token_idx_at_atom = np.full((1, num_atoms_padded), -1, dtype=np.int32)
    atom_map = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    ref_space_uid[0, :num_atoms] = atom_map
    token_idx_at_atom[0, :num_atoms] = atom_map

    atom_pad_mask = np.zeros((1, num_atoms_padded), dtype=bool)
    atom_pad_mask[0, :num_atoms] = True
    atom_mask = atom_pad_mask.copy()

    token_pad_mask = np.array([[True, True, True, False]], dtype=bool)
    token_center_atom_index = np.array([[0, 2, 5, 0]], dtype=np.int32)
    res_type = np.array([[9, 20, 5, 0]], dtype=np.int32)
    residue_index = np.array([[0, 1, 2, 3]], dtype=np.int32)
    asym_id = np.zeros((1, num_tokens), dtype=np.int32)
    entity_id = np.zeros((1, num_tokens), dtype=np.int32)
    sym_id = np.zeros((1, num_tokens), dtype=np.int32)
    pocket_feature = np.zeros((1, num_tokens), dtype=np.int32)
    method_feature = np.full((1, num_tokens), method_id, dtype=np.int32)

    token_bonds = np.zeros((1, num_tokens, num_tokens, 1), dtype=np.float32)
    contact_conditioning = np.zeros((1, num_tokens, num_tokens, 5), dtype=np.float32)
    contact_conditioning[..., 0] = 1.0
    contact_threshold = np.zeros((1, num_tokens, num_tokens), dtype=np.float32)

    msa = np.zeros((1, num_seqs, num_tokens, 33), dtype=np.float32)
    msa[0, 0, 0, 9] = 1.0
    msa[0, 0, 1, 20] = 1.0
    msa[0, 0, 2, 5] = 1.0
    msa_mask = np.array([[[True, True, True, False]]], dtype=bool)
    msa_paired = np.ones((1, num_seqs, num_tokens), dtype=np.float32)
    has_deletion = np.zeros((1, num_seqs, num_tokens), dtype=np.float32)
    deletion_value = np.zeros((1, num_seqs, num_tokens), dtype=np.float32)
    deletion_mean = np.zeros((1, num_tokens), dtype=np.float32)
    profile = msa[:, 0, :, :].copy()

    coords_cond = np.zeros((1, num_atoms_padded, 3), dtype=np.float32)
    return BioEmu2Features(
        sequence="GYD",
        residue_names=("GLY", "TYR", "ASP", "GLY"),
        atom_names=("N", "CA", "C", "O", "CB", "CG"),
        atom_elements=(7, 6, 6, 8, 6, 7),
        atom_residue_indices=(0, 0, 1, 1, 2, 2),
        num_tokens=num_tokens,
        num_atoms=num_atoms,
        num_atoms_padded=num_atoms_padded,
        template_coords=template_coords,
        charge=charge,
        element=element,
        name_encoding=name_encoding,
        ref_space_uid=ref_space_uid,
        atom_pad_mask=atom_pad_mask,
        atom_mask=atom_mask,
        token_idx_at_atom=token_idx_at_atom,
        token_pad_mask=token_pad_mask,
        token_center_atom_index=token_center_atom_index,
        res_type=res_type,
        residue_index=residue_index,
        asym_id=asym_id,
        entity_id=entity_id,
        sym_id=sym_id,
        pocket_feature=pocket_feature,
        method_feature=method_feature,
        token_bonds=token_bonds,
        contact_conditioning=contact_conditioning,
        contact_threshold=contact_threshold,
        msa=msa,
        msa_mask=msa_mask,
        msa_paired=msa_paired,
        has_deletion=has_deletion,
        deletion_value=deletion_value,
        deletion_mean=deletion_mean,
        profile=profile,
        coords_cond=coords_cond,
        is_dynamics_conditioned=np.zeros((1, 1), dtype=bool),
        dt=np.zeros((1, 1), dtype=np.float32),
    )


def _load_demo_module() -> Any:
    demo_path = Path(__file__).resolve().parents[1] / "scripts" / "demo_bioemu2_chignolin.py"
    spec = importlib.util.spec_from_file_location("demo_bioemu2_eq_under_test", demo_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verified_equilibrium_and_structure_mode_defaults() -> None:
    assert dict(BIOEMU2_MODE_METHOD_IDS) == {"structure": 7, "equilibrium": 4}
    assert dict(BIOEMU2_MODE_STEP_SCALES) == {"structure": 1.5, "equilibrium": 1.0}
    assert DEFAULT_EDM_NOISE_SCALE == 1.0
    assert DEFAULT_EDM_GAMMA_0 == 0.8
    assert DEFAULT_EDM_GAMMA_MIN == 1.0
    assert DEFAULT_EDM_RHO == 7

    cfg = _tiny_config()
    weights = _make_tiny_weights(cfg, seed=21)
    feats = _make_tiny_features(method_id=7)

    eq_res = sample_bioemu2_ensemble(
        feats,
        weights,
        cfg,
        total_samples=2,
        batch_size=2,
        mode="equilibrium",
        num_steps=3,
        num_recycles=0,
        seed=5,
    )
    assert eq_res.mode == "equilibrium"
    assert eq_res.method_feature == 4
    assert eq_res.step_scale == 1.0
    assert eq_res.noise_scale == 1.0
    assert eq_res.gamma_0 == 0.8
    assert eq_res.gamma_min == 1.0
    assert eq_res.rho == 7
    assert eq_res.coords.shape == (2, 8, 3)
    assert np.all(np.isfinite(eq_res.coords))

    struct_res = sample_bioemu2_ensemble(
        feats,
        weights,
        cfg,
        total_samples=2,
        batch_size=2,
        mode="structure",
        num_steps=3,
        num_recycles=0,
        seed=5,
    )
    assert struct_res.mode == "structure"
    assert struct_res.method_feature == 7
    assert struct_res.step_scale == 1.5
    assert float(np.max(np.abs(eq_res.coords - struct_res.coords))) > 1e-3

    override_res = sample_bioemu2_ensemble(
        feats,
        weights,
        cfg,
        total_samples=1,
        batch_size=1,
        mode="equilibrium",
        num_steps=2,
        num_recycles=0,
        step_scale=1.25,
        method_feature=5,
        seed=5,
    )
    assert override_res.step_scale == 1.25
    assert override_res.method_feature == 5


def test_run_edm_sampler_uses_exact_fp32_matmul_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_config()
    weights = _make_tiny_weights(cfg, seed=31)
    feats = _make_tiny_features(method_id=4)
    trunk = compute_trunk_embeddings(feats, weights, cfg, num_steps_recycle=0)
    static_ctx = compute_static_context(feats, trunk, weights, cfg)

    baseline = run_edm_sampler(
        feats,
        trunk,
        static_ctx,
        weights,
        cfg,
        num_samples=2,
        seed=9,
        num_steps=3,
        mode="equilibrium",
    )

    counts = {"linear": 0, "matmul": 0}
    orig_linear = bioemu2_model.linear_fp32
    orig_matmul = bioemu2_model.matmul_fp32

    def tracked_linear(x: mx.array, weight: mx.array) -> mx.array:
        counts["linear"] += 1
        return orig_linear(x, weight)

    def tracked_matmul(a: mx.array, b: mx.array) -> mx.array:
        counts["matmul"] += 1
        return orig_matmul(a, b)

    monkeypatch.setattr(bioemu2_model, "linear_fp32", tracked_linear)
    monkeypatch.setattr(bioemu2_model, "matmul_fp32", tracked_matmul)
    monkeypatch.setattr(metal_precision, "_uses_block_matmul", lambda: True)

    forced_block = run_edm_sampler(
        feats,
        trunk,
        static_ctx,
        weights,
        cfg,
        num_samples=2,
        seed=9,
        num_steps=3,
        mode="equilibrium",
    )
    assert counts["linear"] > 0
    assert counts["matmul"] > 0
    diff = float(np.max(np.abs(np.asarray(baseline.coords) - np.asarray(forced_block.coords))))
    assert diff <= 1e-5


def test_run_edm_sampler_record_steps_and_validation() -> None:
    cfg = _tiny_config()
    weights = _make_tiny_weights(cfg, seed=37)
    feats = _make_tiny_features(method_id=4)
    trunk = compute_trunk_embeddings(feats, weights, cfg, num_steps_recycle=0)
    static_ctx = compute_static_context(feats, trunk, weights, cfg)

    no_rec = run_edm_sampler(
        feats,
        trunk,
        static_ctx,
        weights,
        cfg,
        num_samples=2,
        seed=11,
        num_steps=5,
        mode="equilibrium",
    )
    assert no_rec.trajectory_coords is None
    assert no_rec.trajectory_denoised is None
    assert no_rec.trajectory_sigmas is None

    rec = run_edm_sampler(
        feats,
        trunk,
        static_ctx,
        weights,
        cfg,
        num_samples=2,
        seed=11,
        num_steps=5,
        mode="equilibrium",
        record_steps=(0, 2, 4),
    )
    assert rec.trajectory_coords is not None
    assert rec.trajectory_denoised is not None
    assert rec.trajectory_sigmas is not None
    assert rec.trajectory_coords.shape == (3, 2, 8, 3)
    assert rec.trajectory_denoised.shape == (3, 2, 8, 3)
    assert rec.trajectory_sigmas.shape == (3,)
    assert not rec.trajectory_coords.flags.writeable
    assert not rec.trajectory_denoised.flags.writeable
    assert not rec.trajectory_sigmas.flags.writeable
    assert np.all(np.isfinite(rec.trajectory_coords))
    assert np.all(np.isfinite(rec.trajectory_denoised))
    assert np.all(np.diff(rec.trajectory_sigmas) < 0.0)
    assert float(rec.trajectory_sigmas[-1]) == 0.0
    assert np.array_equal(rec.trajectory_coords[-1], np.asarray(rec.coords, dtype=np.float32))
    assert np.array_equal(np.asarray(rec.coords), np.asarray(no_rec.coords))

    bad_cases: list[Any] = [
        (),
        [],
        "02",
        b"0",
        (True,),
        (np.bool_(False),),
        (0.0, 2.0),
        (-1, 0),
        (0, 5),
        (1, 1),
        (2, 1),
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            run_edm_sampler(
                feats,
                trunk,
                static_ctx,
                weights,
                cfg,
                num_samples=1,
                num_steps=5,
                record_steps=bad,
            )


def test_sample_bioemu2_ensemble_single_trunk_cache_restore_and_chunk_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_config()
    weights = _make_tiny_weights(cfg, seed=43)
    feats = _make_tiny_features()

    counters = {"trunk": 0, "static": 0, "release": 0}
    orig_trunk = bioemu2_model.compute_trunk_embeddings
    orig_static = bioemu2_model.compute_static_context
    orig_release = bioemu2_model.release_mlx_memory

    def counted_trunk(*args: Any, **kwargs: Any) -> Any:
        assert active_limit == min(prior_limit, target_limit)
        counters["trunk"] += 1
        return orig_trunk(*args, **kwargs)

    def counted_static(*args: Any, **kwargs: Any) -> Any:
        counters["static"] += 1
        return orig_static(*args, **kwargs)

    def counted_release() -> int:
        counters["release"] += 1
        return orig_release()

    monkeypatch.setattr(bioemu2_model, "compute_trunk_embeddings", counted_trunk)
    monkeypatch.setattr(bioemu2_model, "compute_static_context", counted_static)
    monkeypatch.setattr(bioemu2_model, "release_mlx_memory", counted_release)

    active_limit = prior_limit = 64 * 1024 * 1024

    def tracked_set_cache_limit(limit: int) -> int:
        nonlocal active_limit
        old, active_limit = active_limit, limit
        return old

    monkeypatch.setattr(mx, "set_cache_limit", tracked_set_cache_limit)

    target_limit = 32 * 1024 * 1024
    res = sample_bioemu2_ensemble(
        feats,
        weights,
        cfg,
        total_samples=5,
        batch_size=2,
        mode="equilibrium",
        num_steps=3,
        num_recycles=0,
        seed=19,
        cache_limit_bytes=target_limit,
    )
    assert counters["trunk"] == 1
    assert counters["static"] == 1
    assert counters["release"] == 3
    assert res.chunk_sizes == (2, 2, 1)
    assert len(res.chunk_peak_mlx_memory_bytes) == 3
    assert len(res.chunk_post_release_cache_bytes) == 3
    assert len(res.step_active_memory_bytes) == 9
    assert active_limit == prior_limit

    # A caller with caching disabled keeps it disabled, even on failure.
    active_limit = prior_limit = 0

    def failing_sampler(*args: Any, **kwargs: Any) -> Any:
        assert active_limit == 0
        raise RuntimeError("injected sampler failure")

    monkeypatch.setattr(bioemu2_model, "run_edm_sampler", failing_sampler)
    with pytest.raises(RuntimeError, match="injected sampler failure"):
        sample_bioemu2_ensemble(
            feats,
            weights,
            cfg,
            total_samples=2,
            batch_size=1,
            mode="equilibrium",
            num_steps=2,
            num_recycles=0,
            cache_limit_bytes=target_limit,
        )
    assert active_limit == prior_limit


def test_sample_bioemu2_ensemble_chunked_vs_unchunked_identical_on_shared_noise() -> None:
    cfg_full = _tiny_config()
    cfg_unit = replace(cfg_full, sigma_max=4.0, sigma_data=2.0)
    weights = _make_tiny_weights(cfg_full, seed=53)
    feats = _make_tiny_features()

    num_steps = 4
    total_samples = 4
    rng = np.random.default_rng(77)
    shared_noise = {
        "init_noise": rng.standard_normal((total_samples, 8, 3), dtype=np.float32),
        "quat_gauss": rng.standard_normal((num_steps, total_samples, 4), dtype=np.float32),
        "trans_gauss": rng.standard_normal((num_steps, total_samples, 1, 3), dtype=np.float32),
        "eps_gauss": rng.standard_normal((num_steps, total_samples, 8, 3), dtype=np.float32),
    }

    unchunked = sample_bioemu2_ensemble(
        feats,
        weights,
        cfg_unit,
        total_samples=total_samples,
        batch_size=4,
        mode="equilibrium",
        num_steps=num_steps,
        num_recycles=0,
        record_steps=(0, 2, 3),
        injected_noise=shared_noise,
    )
    chunked = sample_bioemu2_ensemble(
        feats,
        weights,
        cfg_unit,
        total_samples=total_samples,
        batch_size=2,
        mode="equilibrium",
        num_steps=num_steps,
        num_recycles=0,
        record_steps=(0, 2, 3),
        injected_noise=shared_noise,
    )
    assert unchunked.chunk_sizes == (4,)
    assert chunked.chunk_sizes == (2, 2)
    assert float(np.max(np.abs(unchunked.coords - chunked.coords))) <= 1e-5
    assert unchunked.trajectory_coords is not None and chunked.trajectory_coords is not None
    assert unchunked.trajectory_denoised is not None and chunked.trajectory_denoised is not None
    assert unchunked.trajectory_sigmas is not None and chunked.trajectory_sigmas is not None
    assert unchunked.trajectory_coords.shape == (3, 4, 8, 3)
    assert chunked.trajectory_coords.shape == (3, 4, 8, 3)
    assert float(np.max(np.abs(unchunked.trajectory_coords - chunked.trajectory_coords))) <= 1e-5
    assert (
        float(np.max(np.abs(unchunked.trajectory_denoised - chunked.trajectory_denoised))) <= 1e-5
    )
    assert np.array_equal(unchunked.trajectory_sigmas, chunked.trajectory_sigmas)
    assert np.array_equal(chunked.trajectory_coords[-1], chunked.coords)

    # Verify full-scale sigma_max=160, sigma_data=16 parity within FP32 tolerance.
    full_4 = sample_bioemu2_ensemble(
        feats,
        weights,
        cfg_full,
        total_samples=total_samples,
        batch_size=4,
        mode="equilibrium",
        num_steps=num_steps,
        num_recycles=0,
        injected_noise=shared_noise,
    )
    full_2 = sample_bioemu2_ensemble(
        feats,
        weights,
        cfg_full,
        total_samples=total_samples,
        batch_size=2,
        mode="equilibrium",
        num_steps=num_steps,
        num_recycles=0,
        injected_noise=shared_noise,
    )
    np.testing.assert_allclose(full_4.coords, full_2.coords, rtol=1e-4, atol=1e-4)

    # Chunk-size invariance also holds for pure seeded sampling without injected noise.
    seeded_4 = sample_bioemu2_ensemble(
        feats,
        weights,
        cfg_unit,
        total_samples=4,
        batch_size=4,
        mode="equilibrium",
        num_steps=3,
        num_recycles=0,
        seed=101,
    )
    seeded_2 = sample_bioemu2_ensemble(
        feats,
        weights,
        cfg_unit,
        total_samples=4,
        batch_size=2,
        mode="equilibrium",
        num_steps=3,
        num_recycles=0,
        seed=101,
    )
    assert float(np.max(np.abs(seeded_4.coords - seeded_2.coords))) <= 1e-5


def test_sample_bioemu2_ensemble_validation_errors() -> None:
    cfg = _tiny_config()
    weights = _make_tiny_weights(cfg, seed=61)
    feats = _make_tiny_features()

    with pytest.raises(ValueError, match="total_samples"):
        sample_bioemu2_ensemble(feats, weights, cfg, total_samples=0, batch_size=1, num_steps=1)
    with pytest.raises(ValueError, match="total_samples"):
        sample_bioemu2_ensemble(feats, weights, cfg, total_samples=True, batch_size=1, num_steps=1)
    with pytest.raises(ValueError, match="batch_size"):
        sample_bioemu2_ensemble(feats, weights, cfg, total_samples=2, batch_size=0, num_steps=1)
    with pytest.raises(ValueError, match="batch_size"):
        sample_bioemu2_ensemble(feats, weights, cfg, total_samples=2, batch_size=False, num_steps=1)
    with pytest.raises(ValueError, match="Unsupported mode"):
        sample_bioemu2_ensemble(
            feats, weights, cfg, total_samples=2, batch_size=1, mode="invalid", num_steps=1  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="cache_limit_bytes"):
        sample_bioemu2_ensemble(
            feats, weights, cfg, total_samples=1, batch_size=1, num_steps=1, cache_limit_bytes=-1
        )
    with pytest.raises(ValueError, match="injected_noise"):
        sample_bioemu2_ensemble(
            feats,
            weights,
            cfg,
            total_samples=2,
            batch_size=1,
            num_steps=2,
            injected_noise={"init_noise": np.zeros((1, 8, 3), dtype=np.float32)},
        )


def test_demo_cli_parsing_and_multi_model_pdb_and_npz(tmp_path: Path) -> None:
    demo = _load_demo_module()
    assert demo.MODE_STEP_SCALES == {"structure": 1.5, "equilibrium": 1.0}
    assert demo.MODE_METHOD_IDS == {"structure": 7, "equilibrium": 4}

    parser = demo._build_parser()
    out_npz = tmp_path / "ensemble.npz"
    out_pdb = tmp_path / "ensemble.pdb"
    parsed = parser.parse_args(
        [
            "--mode",
            "equilibrium",
            "--num-samples",
            "4",
            "--batch-size",
            "2",
            "--output",
            str(out_pdb),
            "--out-npz",
            str(out_npz),
            "--num-steps",
            "10",
            "--device",
            "cpu",
        ]
    )
    assert parsed.mode == "equilibrium"
    assert parsed.num_samples == 4
    assert parsed.batch_size == 2
    assert parsed.output == out_pdb
    assert parsed.out_npz == out_npz

    with pytest.raises(SystemExit):
        parser.parse_args(["--mode", "unknown"])
    with pytest.raises(SystemExit):
        demo.main(["--num-samples", "0"])
    with pytest.raises(SystemExit):
        demo.main(["--batch-size", "0"])

    feats = build_chignolin_features(mode="equilibrium")
    assert np.all(feats.method_feature == 4)
    rng = np.random.default_rng(7)
    ensemble_coords = rng.normal(0.0, 2.0, size=(3, CHIGNOLIN_NUM_ATOMS, 3)).astype(np.float64)
    ensemble_coords -= ensemble_coords.mean(axis=1, keepdims=True)

    pdb_path = demo.write_multi_model_pdb(
        out_pdb,
        feats,
        ensemble_coords,
        chain_id="A",
        title="BIOEMU2 EQUILIBRIUM ENSEMBLE",
    )
    text = pdb_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    model_lines = [line for line in lines if line.startswith("MODEL")]
    endmdl_lines = [line for line in lines if line == "ENDMDL"]
    atom_lines = [line for line in lines if line.startswith("ATOM  ")]
    ter_lines = [line for line in lines if line.startswith("TER   ")]
    assert model_lines == ["MODEL        1", "MODEL        2", "MODEL        3"]
    assert len(endmdl_lines) == 3
    assert len(atom_lines) == 3 * CHIGNOLIN_NUM_ATOMS
    assert len(ter_lines) == 3
    assert lines[-1] == "END"

    written_npz = demo._write_ensemble_npz(
        out_npz,
        features=feats,
        coords_centered=ensemble_coords,
        mode="equilibrium",
        step_scale=1.0,
        seed=7,
        num_steps=10,
    )
    with np.load(written_npz) as archive:
        assert archive["coords"].shape == (3, CHIGNOLIN_NUM_ATOMS, 3)
        assert str(archive["mode"]) == "equilibrium"
        assert int(archive["method_feature"]) == 4
        assert float(archive["step_scale"]) == pytest.approx(1.0)
        assert str(archive["sequence"]) == feats.sequence


def test_mode_and_precomputed_trunk_method_feature_mismatch_rejected() -> None:
    cfg = _tiny_config()
    weights = _make_tiny_weights(cfg)
    feats_struct = _make_tiny_features(method_id=7)
    feats_eq = _make_tiny_features(method_id=4)
    trunk_struct = compute_trunk_embeddings(feats_struct, weights, cfg, num_steps_recycle=0)
    static_struct = compute_static_context(feats_struct, trunk_struct, weights, cfg)
    assert trunk_struct.method_feature is not None
    assert not trunk_struct.method_feature.flags.writeable
    assert np.all(trunk_struct.method_feature == 7)

    # Mismatched features.method_feature in run_edm_sampler.
    with pytest.raises(ValueError, match="features.method_feature"):
        run_edm_sampler(
            feats_struct,
            trunk_struct,
            static_struct,
            weights,
            cfg,
            num_samples=1,
            num_steps=2,
            mode="equilibrium",
        )

    # Matching features.method_feature but mismatched trunk.method_feature in run_edm_sampler.
    with pytest.raises(ValueError, match="trunk.method_feature"):
        run_edm_sampler(
            feats_eq,
            trunk_struct,
            static_struct,
            weights,
            cfg,
            num_samples=1,
            num_steps=2,
            mode="equilibrium",
        )

    # Precomputed structure trunk passed to sample_bioemu2_ensemble(mode="equilibrium").
    with pytest.raises(ValueError, match="Precomputed trunk requires features.method_feature"):
        sample_bioemu2_ensemble(
            feats_struct,
            weights,
            cfg,
            total_samples=2,
            batch_size=1,
            mode="equilibrium",
            num_steps=2,
            trunk=trunk_struct,
        )

    with pytest.raises(ValueError, match="Precomputed trunk.method_feature"):
        sample_bioemu2_ensemble(
            feats_eq,
            weights,
            cfg,
            total_samples=2,
            batch_size=1,
            mode="equilibrium",
            num_steps=2,
            trunk=trunk_struct,
        )

    # Trunk batch dimension mismatch is rejected.
    bad_trunk = replace(
        trunk_struct,
        s_trunk=mx.concatenate([trunk_struct.s_trunk, trunk_struct.s_trunk], axis=0),
    )
    with pytest.raises(ValueError, match="trunk batch dimension"):
        sample_bioemu2_ensemble(
            feats_struct,
            weights,
            cfg,
            total_samples=1,
            batch_size=1,
            mode="structure",
            num_steps=2,
            trunk=bad_trunk,
        )


@pytest.mark.data
def test_real_weight_equilibrium_ensemble_cpu_smoke(monkeypatch) -> None:
    model_dir = Path(__file__).resolve().parents[1] / "results" / "models" / "bioemu2-preview"
    ckpt_path = model_dir / "checkpoint.ckpt"
    cfg_path = model_dir / "config.yaml"
    if not ckpt_path.is_file() or not cfg_path.is_file():
        pytest.skip("BioEmu-2 preview checkpoint or config not present locally")

    cfg = load_bioemu2_config(cfg_path)
    loaded = load_bioemu2_checkpoint(ckpt_path, cfg)
    feats = build_chignolin_features(mode="equilibrium")
    projection_ids = {
        id(value) for name, value in loaded.weights.items()
        if name.startswith("structure_module.layers.") and name.endswith(".proj_z.weight")
    }
    assert len(projection_ids) == 2 * cfg.diffusion_transformer_depth
    linear = bioemu2_model.linear_fp32
    calls = 0

    def track(x, weight):
        nonlocal calls
        if id(weight) in projection_ids:
            assert mx.default_device() == mx.cpu
            calls += 1
        return linear(x, weight)

    monkeypatch.setattr(bioemu2_model, "linear_fp32", track)
    options = dict(
        total_samples=2,
        batch_size=1,
        mode="equilibrium",
        num_steps=2,
        num_recycles=0,
        seed=0,
        record_steps=(0, 1),
    )
    res = sample_bioemu2_ensemble(feats, loaded.weights, cfg, **options)
    assert calls == len(projection_ids)
    calls = 0
    control = sample_bioemu2_ensemble(
        feats, loaded.weights, cfg, **options, pair_bias_cache_bytes=0
    )
    assert calls == 4 * len(projection_ids)
    for key in ("coords", "trajectory_coords", "trajectory_denoised", "trajectory_sigmas"):
        np.testing.assert_array_equal(getattr(res, key), getattr(control, key))
    assert res.coords.shape == (2, feats.num_atoms_padded, 3)
    assert np.all(np.isfinite(res.coords[:, :CHIGNOLIN_NUM_ATOMS, :]))
    assert res.trajectory_sigmas is not None
    assert np.all(np.diff(res.trajectory_sigmas) < 0.0)
