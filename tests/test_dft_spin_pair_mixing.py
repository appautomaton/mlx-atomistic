"""One Pulay history for both spin densities, against a separate solution and other routes."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.dft import (
    GammaCenteredGrid,
    GTHProjectorChannel,
    PeriodicCollinearSpinConfig,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicFermiDiracSmearing,
    PeriodicKohnShamOperator,
    PeriodicSCFConfig,
    PeriodicSCFContinuation,
    ProductionSpinPBEExchangeCorrelation,
    PseudopotentialData,
    PseudopotentialFormat,
    run_periodic_scf,
    run_periodic_scf_checkpointed,
)
from mlx_atomistic.dft import _periodic_checkpoint_runner as checkpoint_runner
from mlx_atomistic.dft import _periodic_resume as periodic_resume
from mlx_atomistic.dft._periodic_scf_engine import (
    _PeriodicSCFController,
    _run_periodic_scf_controlled,
)
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.mixing import LinearMixer, PulayDIISMixer

_CHARGE_BETA, _SPIN_BETA = 0.6, 0.2
_SHAPE, _DV = (3, 4, 5), 0.25


def _config(moment: float, mixer: str = "spin_diis", **changes) -> PeriodicSCFConfig:
    return PeriodicSCFConfig(
        mixer=mixer,
        mixing_beta=_CHARGE_BETA,
        spin=PeriodicCollinearSpinConfig(
            magnetization=moment, magnetization_mixing_beta=_SPIN_BETA
        ),
        davidson=PeriodicDavidsonConfig(max_iterations=60, tolerance=1e-5, max_subspace_size=24),
        **changes,
    )


def _problem(moment: float, *, atoms: int = 3, **options) -> dict[str, object]:
    pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    positions = ((2.0, 3.5, 3.5), (4.9, 3.5, 3.6), (3.4, 5.4, 3.4))[:atoms]
    return {
        "system": PeriodicDFTSystem((7.0, 7.0, 7.0), (9, 9, 9), positions, pseudo),
        "cutoff_hartree": 4.0,
        "kpoint_mesh": GammaCenteredGrid((1, 1, 1)),
        "n_bands": 2 if atoms == 3 else 1,
        "config": _config(moment, **options),
    }


def _channels(result) -> np.ndarray:
    return np.stack([np.asarray(channel.density) for channel in result.spin_channels])


def _controller(pair: np.ndarray) -> _PeriodicSCFController:
    """Return a controller that holds only what a density update reads."""

    counts = pair.sum(axis=(1, 2, 3), dtype=np.float64) * _DV
    up, down = (mx.array(channel.astype(np.float32)) for channel in pair)
    setup = SimpleNamespace(
        observer=None,
        config=SimpleNamespace(mixer="spin_diis", mixing_beta=_CHARGE_BETA),
        spin=PeriodicCollinearSpinConfig(
            magnetization=float(round(counts[0] - counts[1], 6)),
            magnetization_mixing_beta=_SPIN_BETA,
        ),
        mixer=PulayDIISMixer(beta=1.0),
        magnetization_mixer=LinearMixer(beta=_SPIN_BETA),
        system=SimpleNamespace(
            electron_count=float(round(counts.sum(), 6)), grid=SimpleNamespace(dv=_DV)
        ),
    )
    progress = SimpleNamespace(density=up + down, spin_densities=(up, down))
    return _PeriodicSCFController(
        setup, progress, checkpoint_callback=None, checkpoint_iteration=None, pause=None
    )


def _random_pairs(counts: tuple[float, float], n_steps: int) -> list[np.ndarray]:
    """Return nearby positive densities with the given number of electrons in each channel."""

    rng = np.random.default_rng(11)
    base = 1.0 + 0.3 * rng.random((2, *_SHAPE))
    pairs = [base + 0.05 * rng.random((2, *_SHAPE)) for _ in range(n_steps)]
    scale = np.array(counts)[:, None, None, None] / _DV
    return [scale * pair / pair.sum(axis=(1, 2, 3), keepdims=True) for pair in pairs]


def _advance(controller: _PeriodicSCFController, target: np.ndarray) -> np.ndarray:
    up, down = (mx.array(channel.astype(np.float32)) for channel in target)
    controller._mix_spin_densities(up + down, (up, down))
    return np.stack([np.asarray(channel) for channel in controller.progress.spin_densities])


def _solve_history(current: list[np.ndarray], provisional: list[np.ndarray]) -> np.ndarray:
    """Return the combination of the provisional pairs with the smallest total residual."""

    residuals = np.stack([(p - c).ravel() for p, c in zip(provisional, current, strict=True)])
    count = len(residuals)
    matrix = np.ones((count + 1, count + 1))
    matrix[count, count] = 0.0
    matrix[:count, :count] = residuals @ residuals.T
    weights = np.linalg.solve(matrix, [0.0] * count + [1.0])[:count]
    return np.tensordot(weights, np.stack(provisional), axes=1)


def test_both_channels_share_coefficients_from_separately_damped_steps():
    start, *targets = _random_pairs((9.0, 6.0), 5)
    controller = _controller(start)
    current, provisional = [], []
    pair = start
    for target in targets:
        # The definition in charge and magnetization, in float64.
        charge = _CHARGE_BETA * (target.sum(axis=0) - pair.sum(axis=0))
        spin = _SPIN_BETA * ((target[0] - target[1]) - (pair[0] - pair[1]))
        current.append(pair)
        provisional.append(pair + 0.5 * np.stack([charge + spin, charge - spin]))
        mixed = _solve_history(current, provisional)
        apart = np.concatenate(
            [
                _solve_history([c[[s]] for c in current], [p[[s]] for p in provisional])
                for s in (0, 1)
            ]
        )
        pair = _advance(controller, target)
        np.testing.assert_allclose(pair, mixed, atol=2e-5, rtol=0.0)
        np.testing.assert_allclose(pair.sum(axis=(1, 2, 3)) * _DV, [9.0, 6.0], rtol=1e-6)
    # Each channel alone would choose other coefficients.
    assert np.max(np.abs(apart - mixed)) > 2e-4
    assert controller.setup.mixer.metadata()["stored"] == len(targets)
    np.testing.assert_allclose(controller.progress.density, pair.sum(axis=0), atol=1e-6)


def test_exchanged_and_equal_channels_stay_exchanged_and_equal():
    start, *targets = _random_pairs((9.0, 6.0), 4)
    first, second = _controller(start), _controller(start[::-1])
    for target in targets:
        one, other = _advance(first, target), _advance(second, target[::-1])
        np.testing.assert_allclose(other[::-1], one, atol=1e-6, rtol=0.0)

    start, *targets = (np.stack([pair[0], pair[0]]) for pair in _random_pairs((7.0, 7.0), 4))
    controller = _controller(start)
    for target in targets:
        pair = _advance(controller, target)
        np.testing.assert_array_equal(pair[0], pair[1])


@pytest.mark.parametrize("empty", [0, 1])
def test_empty_channel_stays_empty_without_losing_the_history(empty):
    counts = (0.0, 8.0) if empty == 0 else (8.0, 0.0)
    start, *targets = _random_pairs(counts, 5)
    controller = _controller(start)
    for step, target in enumerate(targets, start=1):
        pair = _advance(controller, target)
        assert not np.any(pair[empty])
        assert controller.setup.mixer.metadata()["stored"] == step


def test_update_that_crosses_zero_keeps_nonnegative_densities():
    # The down channel follows a falling up channel by half the difference of both factors.
    start = np.ones((2, *_SHAPE))
    start[1, 0], start[0, 0] = 1e-4, 4.0
    target = start.copy()
    target[0, 0], target[0, 1] = 1.0, 4.0
    controller = _controller(start)
    pair = _advance(controller, target)
    assert pair.min() >= 0.0 and np.any(pair[1, 0] == 0.0)
    assert min(float(mx.min(values)) for values in controller.setup.mixer._densities) >= 0.0


@pytest.mark.parametrize("atoms", [1, 3])
def test_gapped_molecule_reaches_the_same_state_as_separate_mixing(atoms):
    problem = _problem(1.0, atoms=atoms)
    paired = run_periodic_scf(**problem)
    flipped = run_periodic_scf(**_problem(-1.0, atoms=atoms))
    separate = run_periodic_scf(**(problem | {"config": _config(1.0, "diis", max_iterations=160)}))
    for result in (paired, flipped, separate):
        last = result.history[-1]
        assert result.converged
        assert max(last["density_residual"], last["magnetization_residual"]) <= 1e-5
        assert abs(last["energy_delta_hartree"]) <= 1e-6
        assert last["max_orbital_residual"] <= 1e-5
        assert result.electron_count == pytest.approx(atoms, abs=2e-5)
    assert paired.total_energy == pytest.approx(separate.total_energy, abs=1e-6)
    np.testing.assert_allclose(_channels(paired), _channels(separate), atol=1e-4)
    np.testing.assert_allclose(_channels(flipped)[::-1], _channels(paired), atol=1e-4)
    assert all(row["integrated_magnetization"] == 1.0 for row in paired.history)
    if atoms == 1:
        assert not np.any(_channels(paired)[1])
    # Three bands per channel show the gap above the occupied orbitals.
    wide = run_periodic_scf(**(problem | {"n_bands": problem["n_bands"] + 1}))
    for channel, filled in zip(wide.spin_channels, ((atoms + 1) // 2, atoms // 2), strict=True):
        levels = channel.kpoints[0].eigen.eigenvalues
        assert filled == 0 or levels[filled] - levels[filled - 1] > 0.03


def test_paused_run_keeps_the_paired_history(monkeypatch):
    problem = _problem(1.0)
    whole = run_periodic_scf(**problem)
    observer = RuntimeObserver(detail_events=False)
    paused = run_periodic_scf(**problem, pause_after_iteration=5, observer=observer)
    handle = paused.continuation
    history = handle._state.mixer_state
    pair_shape = (2, *problem["system"].grid.shape)
    assert [values.shape for values in history.densities + history.residuals] == [pair_shape] * 6
    # The observer reports four fixed fields and both channels of every stored pair.
    kept = sum(values.nbytes for values in history.densities + history.residuals)
    memory = observer.snapshot()["memory"]
    assert memory["shared_full_grid_bytes"] == 4 * paused.density.nbytes + kept
    resumed = run_periodic_scf(**problem, continue_from=handle)
    assert resumed.iterations == whole.iterations
    assert resumed.total_energy == whole.total_energy
    np.testing.assert_array_equal(_channels(resumed), _channels(whole))

    # The limit counts both channels of every stored pair.
    owned = sum(
        8 * point.eigen.eigenvalues.size * point.basis.active_count
        for channel in paused.spin_channels
        for point in channel.kpoints
    )
    required = (3 + 12) * paused.density.nbytes + owned
    limited = run_periodic_scf(
        **problem, pause_after_iteration=5, continuation_max_array_bytes=required
    )
    assert limited.continuation is not None
    monkeypatch.setattr(
        periodic_resume, "_owned_device_copy", lambda *_, **__: pytest.fail("copied an array")
    )
    with pytest.raises(MemoryError, match=f"requires {required} array bytes"):
        run_periodic_scf(
            **problem, pause_after_iteration=5, continuation_max_array_bytes=required - 1
        )

    # Another method or damping is another calculation.
    spin = problem["config"].spin
    for change in (
        {"mixer": "diis"},
        {"mixing_beta": 0.5},
        {"spin": replace(spin, magnetization_mixing_beta=0.3)},
        {"spin": replace(spin, magnetization=-1.0)},
    ):
        with pytest.raises(ValueError, match="calculation identity"):
            run_periodic_scf(
                **(problem | {"config": replace(problem["config"], **change)}),
                continue_from=handle,
            )

    # A malformed history is refused before anything is copied, and so is an older one.
    single = [values[0] for values in history.densities]
    older = replace(history, densities=tuple(single), residuals=tuple(single))
    for mixer_state in (
        older,
        replace(history, densities=(*history.densities[:2], single[0])),
        replace(history, residuals=(*history.residuals[:2], history.residuals[2][:, :4])),
        replace(history, residuals=tuple(v.astype(mx.float16) for v in history.residuals)),
    ):
        tampered = PeriodicSCFContinuation._capture(
            replace(handle._state, mixer_state=mixer_state), handle.calculation_fingerprint
        )
        with pytest.raises(ValueError, match="incompatible shape or dtype"):
            run_periodic_scf(**problem, continue_from=tampered)


def test_a_history_of_another_mode_does_not_fit(monkeypatch):
    # Both runs use the same factor 1, so only the kind of history differs.
    config = replace(_config(1.0), mixing_beta=1.0, max_iterations=6)
    problem = _problem(1.0) | {"config": config}
    paired = run_periodic_scf(**problem, pause_after_iteration=1).continuation
    separate = run_periodic_scf(
        **(problem | {"config": replace(config, mixer="diis")}), pause_after_iteration=1
    ).continuation
    crossed = PeriodicSCFContinuation._capture(
        replace(paired._state, mixer_state=replace(paired._state.mixer_state, name="pulay-diis")),
        paired.calculation_fingerprint,
    )
    with pytest.raises(ValueError, match="settings do not match"):
        run_periodic_scf(**problem, continue_from=crossed)
    crossed = PeriodicSCFContinuation._capture(separate._state, paired.calculation_fingerprint)
    with pytest.raises(ValueError, match="incompatible shape or dtype"):
        run_periodic_scf(**problem, continue_from=crossed)


def test_unsupported_modes_are_refused():
    fixed = PeriodicCollinearSpinConfig(magnetization=1.0)
    smearing = PeriodicFermiDiracSmearing(width_hartree=0.1)
    free = PeriodicCollinearSpinConfig(mode="unconstrained", magnetization=None)
    for options in (
        {},
        {"spin": fixed, "smearing": smearing},
        {"spin": free, "smearing": smearing},
    ):
        with pytest.raises(ValueError, match="requires fixed_magnetization spin without smearing"):
            PeriodicSCFConfig(mixer="spin_diis", **options)
    with pytest.raises(ValueError, match="'linear', 'diis' or 'spin_diis'"):
        PeriodicSCFConfig(mixer="spin-diis", spin=fixed)
    assert PeriodicSCFConfig(spin=fixed).mixer == "diis"


def test_durable_checkpoints_are_refused_before_any_work(monkeypatch, tmp_path):
    problem = _problem(1.0)
    monkeypatch.setattr(
        checkpoint_runner, "_coerce_identity", lambda *_: pytest.fail("started to work")
    )
    monkeypatch.setattr(_admission, "admit", lambda **_: pytest.fail("requested memory"))
    path = tmp_path / "checkpoint"
    for options in (
        {"checkpoint_to": path, "checkpoint_iteration": 2},
        {"resume_from": path},
    ):
        with pytest.raises(ValueError, match="does not support durable checkpoints"):
            run_periodic_scf_checkpointed(**problem, execution_context={}, **options)
    with pytest.raises(ValueError, match="does not support durable checkpoints"):
        _run_periodic_scf_controlled(**problem, checkpoint_callback=lambda state: True)
    assert not path.exists()


def test_one_request_reserves_both_histories_and_their_work(monkeypatch):
    def requests(mixer: str, **options) -> list[int]:
        seen: list[int] = []
        with monkeypatch.context() as patch:
            patch.setattr(
                _admission, "admit", lambda *_, **sizes: seen.append(sizes["additional_bytes"])
            )
            run_periodic_scf(**_problem(1.0, mixer=mixer, max_iterations=4), **options)
        return seen

    grid_bytes = 4 * 9**3
    paired, separate = requests("spin_diis"), requests("diis")
    # The number of requests does not grow with the method or the iterations.
    assert len(paired) == len(separate)
    kept, work = 2 * 6, 4 * 6 + 24
    assert max(paired) - max(separate) == (kept + work) * grid_bytes
    # A pause after three steps also owns three more pairs of each kind.
    paused = (requests(mixer, pause_after_iteration=3) for mixer in ("spin_diis", "diis"))
    assert max(next(paused)) - max(next(paused)) == (kept + work + 2 * 3) * grid_bytes

    # One step with a full history stays inside its reservation. This grid fills whole pages.
    rng = np.random.default_rng(1)
    pairs = [mx.array(1.0 + rng.random((2, 32, 32, 32)).astype(np.float32)) for _ in range(9)]
    mx.eval(pairs)
    controller = _controller(np.ones((2, *_SHAPE)))
    for current, target in zip(pairs[:-1], pairs[1:], strict=True):
        inputs = tuple(current), tuple(target)
        mx.eval(inputs)
        mx.reset_peak_memory()
        before = mx.get_active_memory()
        mixed = controller._mix_spin_pair(*inputs)
        mx.eval(mixed[:2])
        peak = mx.get_peak_memory() - before
    assert controller.setup.mixer.metadata()["stored"] == 6
    assert peak <= work * 4 * 32**3


@pytest.mark.gpu
def test_paired_mixing_on_metal_matches_cpu(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")
    problem = _problem(1.0)
    cpu = run_periodic_scf(**problem)
    previous_device, previous_limit = mx.default_device(), None
    limit = 32 * 1024 * 1024
    used = {"xc": 0, "hpsi": 0, "mix": 0}

    def spy(name, function):
        def call(*args, **kwargs):
            assert mx.default_device().type == mx.DeviceType.gpu
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            used[name] += 1
            return function(*args, **kwargs)

        return call

    try:
        monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
        mx.set_default_device(mx.gpu)
        previous_limit = mx.set_cache_limit(limit)
        with monkeypatch.context() as patch:
            for owner, name, key in (
                (ProductionSpinPBEExchangeCorrelation, "evaluate", "xc"),
                (_PeriodicSCFController, "_mix_spin_pair", "mix"),
            ):
                patch.setattr(owner, name, spy(key, getattr(owner, name)))
            hpsi = PeriodicKohnShamOperator._apply_compact_batch
            patch.setattr(
                PeriodicKohnShamOperator, "_apply_compact_batch", staticmethod(spy("hpsi", hpsi))
            )
            mx.reset_peak_memory()
            whole = run_periodic_scf(**problem)
            assert used["xc"] >= whole.iterations and used["hpsi"] >= 2 * whole.iterations
            assert used["mix"] == whole.iterations - 1
            paused = run_periodic_scf(**problem, pause_after_iteration=5)
            resumed = run_periodic_scf(**problem, continue_from=paused.continuation)
            assert mx.get_cache_memory() <= limit
            assert mx.get_active_memory() + mx.get_cache_memory() <= mx.get_peak_memory() + limit
        assert mx.set_cache_limit(limit) == limit
    finally:
        if previous_limit is not None:
            mx.set_cache_limit(previous_limit)
        mx.set_default_device(previous_device)
    assert whole.converged and resumed.converged
    assert resumed.iterations == whole.iterations
    assert whole.total_energy == pytest.approx(cpu.total_energy, abs=2e-6)
    np.testing.assert_allclose(_channels(whole), _channels(cpu), atol=1e-4)
    np.testing.assert_allclose(_channels(resumed), _channels(whole), atol=5e-6)
