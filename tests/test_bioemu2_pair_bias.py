"""Check the lifetime and numerical effect of the sampler's pair projections."""

import weakref
from collections import Counter
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic import _bioemu2_model as model
from mlx_atomistic.core import _stricter_limit
from tests.helpers.metal import metal_device, require_strict_fp32
from tests.test_bioemu2_equilibrium import _make_tiny_features, _make_tiny_weights, _tiny_config

# Two layers, four tokens, eight padded atoms and two heads in both streams.
_BIAS_BYTES = 4 * 2 * (4**2 * 2 + 8 * 8 * 2)


def _inputs():
    config = replace(_tiny_config(), diffusion_transformer_depth=2, sigma_max=4.0, sigma_data=2.0)
    features = _make_tiny_features(method_id=4)
    weights = _make_tiny_weights(config)
    trunk = model.compute_trunk_embeddings(features, weights, config, num_steps_recycle=0)
    context = model.compute_static_context(features, trunk, weights, config)
    return features, trunk, context, weights, config


def _noise(samples, steps, atoms=8):
    rng = np.random.default_rng(2026)
    return {
        "init_noise": rng.standard_normal((samples, atoms, 3), dtype=np.float32),
        "quat_gauss": rng.standard_normal((steps, samples, 4), dtype=np.float32),
        "trans_gauss": rng.standard_normal((steps, samples, 1, 3), dtype=np.float32),
        "eps_gauss": rng.standard_normal((steps, samples, atoms, 3), dtype=np.float32),
    }


def _trace(monkeypatch, weights, device):
    names = {
        id(value): name for name, value in weights.items()
        if name.startswith("structure_module.layers.") and
        name.endswith(("pair_bias_attn.proj_z.weight", "pair_bias_attn.proj_qkv.weight"))
    }
    assert len(names) == 8
    counts = Counter()
    linear = model.linear_fp32

    def record(x, weight):
        if name := names.get(id(weight)):
            assert mx.default_device() == device
            assert x.dtype == weight.dtype == mx.float32
            counts[name] += 1
        return linear(x, weight)

    monkeypatch.setattr(model, "linear_fp32", record)
    return counts


def _check_counts(counts, static, dynamic):
    assert len(counts) == 8
    for name, count in counts.items():
        assert count == (static if name.endswith("proj_z.weight") else dynamic)


def _check_same(actual, reference):
    for key in ("trajectory_coords", "trajectory_denoised", "trajectory_sigmas", "coords"):
        np.testing.assert_array_equal(getattr(actual, key), getattr(reference, key))


def test_sampler_caches_only_static_biases_and_releases_them(monkeypatch):
    args = _inputs()
    counts = _trace(monkeypatch, args[3], mx.cpu)
    caches = []
    prepare = model._prepare_denoise_static_features

    def track(*args, **kwargs):
        static = prepare(*args, **kwargs)
        if static.pair_bias_cache is not None:
            caches.append(weakref.ref(static.pair_bias_cache))
        return static

    monkeypatch.setattr(model, "_prepare_denoise_static_features", track)
    opts = dict(num_samples=2, num_steps=3, injected_noise=_noise(2, 3), record_steps=(0, 1, 2))
    baseline = model.run_edm_sampler(*args, **opts, pair_bias_cache_bytes=0)
    _check_counts(counts, 3, 3)
    for budget in (_BIAS_BYTES - 1, _BIAS_BYTES):
        counts.clear()
        actual = model.run_edm_sampler(*args, **opts, pair_bias_cache_bytes=budget)
        _check_counts(counts, 1 if budget == _BIAS_BYTES else 3, 3)
        _check_same(actual, baseline)
    assert len(caches) == 1 and caches[0]() is None
    # A single use needs no retention, even if the budget is sufficient.
    model.run_edm_sampler(*args, num_steps=1)
    assert len(caches) == 1


def _ensemble(args, **kwargs):
    features, trunk, context, weights, config = args
    return model.sample_bioemu2_ensemble(
        features, weights, config, trunk=trunk, static_context=context,
        total_samples=3, batch_size=2, num_steps=3, mode="equilibrium",
        injected_noise=_noise(3, 3), record_steps=(0, 1, 2), **kwargs,
    )


def test_short_final_chunk_reuses_base_batch_and_raw_context(monkeypatch):
    args = _inputs()
    counts = _trace(monkeypatch, args[3], mx.cpu)

    def unexpected(*args, **kwargs):
        pytest.fail("recomputed a supplied raw input")

    monkeypatch.setattr(model, "compute_trunk_embeddings", unexpected)
    monkeypatch.setattr(model, "compute_static_context", unexpected)
    plain = _ensemble(args, pair_bias_cache_bytes=0)
    _check_counts(counts, 6, 6)
    counts.clear()
    cached = _ensemble(args)
    assert cached.chunk_sizes == (2, 1)
    _check_counts(counts, 1, 6)
    _check_same(cached, plain)


def test_changed_inputs_cannot_reuse_an_earlier_projection():
    features, trunk, context, weights, config = _inputs()
    opts = dict(num_steps=3, injected_noise=_noise(1, 3), record_steps=(0, 1, 2))

    def sample(feats, ctx, **kwargs):
        return model.run_edm_sampler(feats, trunk, ctx, weights, config, **opts, **kwargs)

    first = sample(features, context)
    prefix = "structure_module.layers.0.token_block.attention.pair_bias_attn"
    cache = model._PairBiasCache(features, context, weights, config, _BIAS_BYTES)
    model._pair_bias(context.z_cond, weights, prefix, cache)
    key = f"{prefix}.proj_z.weight"
    weights[key] = weights[key] * -10
    with pytest.raises(ValueError, match="inputs changed"):
        model._pair_bias(context.z_cond, weights, prefix, cache)

    changed = replace(context, z_cond=-context.z_cond)
    mask = features.token_pad_mask.copy()
    mask[:, 1] = False
    masked = replace(features, token_pad_mask=mask)
    for feats, ctx in ((features, changed), (masked, context)):
        with pytest.raises(ValueError, match="another sampling context"):
            cache.check_inputs(feats, ctx, weights, config)
        actual = sample(feats, ctx)
        _check_same(actual, sample(feats, ctx, pair_bias_cache_bytes=0))
        assert not np.array_equal(actual.trajectory_denoised, first.trajectory_denoised)


@pytest.mark.parametrize("ensemble", [False, True])
def test_sampling_reserves_one_base_batch_before_projection(monkeypatch, ensemble):
    features, trunk, context, weights, config = _inputs()
    requests = []

    def deny(*, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("sampling denied")

    def forbidden(*args, **kwargs):
        pytest.fail("allocated before the sampling reservation")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(model, "compute_trunk_embeddings", forbidden)
    monkeypatch.setattr(model, "_prepare_denoise_static_features", forbidden)
    monkeypatch.setattr(model, "_pair_bias", forbidden)

    def sample(budget):
        kwargs = dict(num_steps=3, pair_bias_cache_bytes=budget)
        if ensemble:
            return model.sample_bioemu2_ensemble(
                features, weights, config, total_samples=5, batch_size=2, **kwargs,
            )
        return model.run_edm_sampler(
            features, trunk, context, weights, config, num_samples=2, **kwargs,
        )

    for invalid in (True, -1, 0.5):
        with pytest.raises(ValueError, match="pair_bias_cache_bytes"):
            sample(invalid)
    for budget in (0, _BIAS_BYTES - 1, _BIAS_BYTES, 1 << 30):
        with pytest.raises(MemoryError, match="sampling denied"):
            sample(budget)
    uncached = requests[0]
    assert requests == [uncached, uncached, uncached + _BIAS_BYTES, uncached + _BIAS_BYTES]


def test_injected_noise_is_converted_only_for_the_active_chunk(monkeypatch):
    # Two base items share three samples each. The last chunk takes rows 2 and 5.
    noise = {key: value.astype(np.float64) for key, value in _noise(6, 3).items()}
    converted = []
    convert = model._as_mlx

    def trace(value, dtype):
        converted.append(value.shape)
        return convert(value, dtype)

    monkeypatch.setattr(model, "_as_mlx", trace)
    chunk = model._slice_or_draw_chunk_noise(
        injected_noise=noise, child_seeds=[], batch_base=2, total_samples=3,
        start=2, end=3, num_steps=3, num_atoms=8,
    )
    assert converted == [(2, 8, 3), (3, 2, 4), (3, 2, 1, 3), (3, 2, 8, 3)]
    for key, value in chunk.items():
        raw = noise[key]
        expected = raw[[2, 5]] if key == "init_noise" else raw[:, [2, 5]]
        np.testing.assert_array_equal(value, expected.astype(np.float32))


@pytest.mark.gpu
def test_metal_ensemble_reuses_fp32_projections_with_identical_noise(monkeypatch):
    require_strict_fp32()
    cpu = _ensemble(_inputs(), pair_bias_cache_bytes=0)
    with metal_device(monkeypatch), _stricter_limit(mx.set_cache_limit, 64 << 20):
        args = _inputs()
        counts = _trace(monkeypatch, args[3], mx.gpu)
        plain = _ensemble(args, pair_bias_cache_bytes=0)
        _check_counts(counts, 6, 6)
        counts.clear()
        cached = _ensemble(args)
        _check_counts(counts, 1, 6)
        _check_same(cached, plain)
        np.testing.assert_allclose(cached.coords, cpu.coords, atol=1e-4, rtol=1e-4)
