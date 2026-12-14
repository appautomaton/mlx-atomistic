"""Regression tests for incremental Pulay DIIS mixing."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft.mixing import PulayDIISMixer


def test_pulay_diis_incremental_gram_matches_full_recomputation():
    rng = np.random.default_rng(42)
    mixer = PulayDIISMixer(beta=0.35, history_size=4)
    current = mx.array(np.full((6, 6, 6), 0.5, dtype=np.float32))

    for step in range(7):
        delta = (0.04 / (step + 1)) * rng.normal(size=(6, 6, 6)).astype(np.float32)
        target = mx.maximum(current + mx.array(delta), 1.0e-3)
        mixed = mixer.mix(current, target)
        mx.eval(mixed)
        expected_gram = PulayDIISMixer._full_residual_gram(mixer._residuals)
        np.testing.assert_allclose(mixer._gram, expected_gram, rtol=1.0e-6, atol=1.0e-7)
        current = mixed


def test_pulay_diis_drops_stale_tiny_pre_tightening_history_without_freezing():
    mixer = PulayDIISMixer(beta=0.4, history_size=6)
    shape = (6, 6, 6)
    base = np.full(shape, 0.5, dtype=np.float32)
    direction = np.linspace(-1.0, 1.0, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    direction /= float(np.linalg.norm(direction))

    # Step 1 mimics a loose warm-started cycle with an artificially tiny residual.
    stale_current = mx.array(base)
    stale_target = mx.array(base + 1.0e-4 * direction)
    after_step1 = mixer.mix(stale_current, stale_target)
    mx.eval(after_step1)
    assert mixer.metadata()["stored"] == 1

    # Step 2 tightens the eigensolver and exposes a real O(1e-2) density residual.
    real_target = after_step1 + mx.array(2.0e-2 * direction)
    after_step2 = mixer.mix(after_step1, real_target)
    mx.eval(after_step2)

    # The stale tiny entry must be dropped instead of pinning c_0 ~= 1.0.
    assert mixer.metadata()["stored"] == 1
    assert mixer.metadata()["last_coefficients"] == [1.0]
    expected_step2 = 0.6 * np.asarray(after_step1) + 0.4 * np.asarray(real_target)
    np.testing.assert_allclose(np.asarray(after_step2), expected_step2, atol=1.0e-6)

    # Step 3 immediately extrapolates cleanly across steps 2 and 3.
    step3_target = after_step2 + mx.array(1.0e-2 * direction)
    after_step3 = mixer.mix(after_step2, step3_target)
    mx.eval(after_step3)
    assert mixer.metadata()["stored"] == 2
    np.testing.assert_allclose(
        mixer.metadata()["last_coefficients"],
        [-1.0, 2.0],
        atol=1.0e-2,
    )
    assert np.all(np.isfinite(np.asarray(after_step3)))


def test_pulay_diis_checkpoint_restore_rebuilds_cached_gram():
    rng = np.random.default_rng(7)
    mixer = PulayDIISMixer(beta=0.4, history_size=4)
    current = mx.array(np.full((4, 4, 4), 0.3, dtype=np.float32))
    for _ in range(3):
        target = mx.maximum(
            current + mx.array((0.02 * rng.normal(size=(4, 4, 4))).astype(np.float32)),
            1.0e-3,
        )
        current = mixer.mix(current, target)
    checkpoint = mixer._checkpoint_state()

    restored = PulayDIISMixer(beta=0.4, history_size=4)
    restored._restore_checkpoint_state(checkpoint, expected_shape=(4, 4, 4))
    np.testing.assert_allclose(restored._gram, mixer._gram, rtol=1.0e-6, atol=1.0e-7)

    next_target = mx.maximum(
        current + mx.array((0.01 * rng.normal(size=(4, 4, 4))).astype(np.float32)),
        1.0e-3,
    )
    original_next = mixer.mix(current, next_target)
    restored_next = restored.mix(current, next_target)
    np.testing.assert_allclose(
        np.asarray(restored_next),
        np.asarray(original_next),
        atol=1.0e-7,
    )
