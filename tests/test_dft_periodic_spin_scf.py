from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.dft import (
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    PeriodicCollinearSpinConfig,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicFermiDiracSmearing,
    PeriodicSCFConfig,
    PseudopotentialData,
    PseudopotentialFormat,
    RuntimeObserver,
    reduce_kpoint_mesh_by_symmetry,
    run_periodic_scf,
)


def _hydrogen_gth() -> PseudopotentialData:
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )


def _gamma_mesh() -> KPointMesh:
    return KPointMesh(
        (KPoint((0.0, 0.0, 0.0), weight=1.0, coordinate_system="reduced"),)
    )


def _bounded_config(
    *,
    spin: PeriodicCollinearSpinConfig | None = None,
    smearing: PeriodicFermiDiracSmearing | None = None,
) -> PeriodicSCFConfig:
    return PeriodicSCFConfig(
        max_iterations=8,
        min_iterations=2,
        density_tolerance=0.3,
        energy_tolerance=0.2,
        orbital_tolerance=5.0e-3,
        mixing_beta=0.5,
        mixer="linear",
        spin=spin,
        smearing=smearing,
        davidson=PeriodicDavidsonConfig(
            max_iterations=20,
            tolerance=5.0e-3,
            max_subspace_size=12,
        ),
    )


def test_periodic_spin_config_fails_closed_on_ambiguous_modes():
    with pytest.raises(ValueError, match="does not accept"):
        PeriodicCollinearSpinConfig(mode="unconstrained", magnetization=0.0)
    with pytest.raises(ValueError, match="requires Fermi-Dirac"):
        PeriodicSCFConfig(
            spin=PeriodicCollinearSpinConfig(
                mode="unconstrained",
                magnetization=None,
            )
        )


def test_zero_magnetization_spin_scf_reproduces_unpolarized_limit():
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((2.0, 3.0, 3.0), (4.0, 3.0, 3.0)),
        _hydrogen_gth(),
    )
    unpolarized = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=_gamma_mesh(),
        n_bands=1,
        config=_bounded_config(),
    )
    observer = RuntimeObserver(detail_events=False)
    polarized = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=_gamma_mesh(),
        n_bands=1,
        config=_bounded_config(spin=PeriodicCollinearSpinConfig()),
        observer=observer,
    )

    assert unpolarized.converged
    assert polarized.converged
    assert polarized.kpoints == ()
    assert len(polarized.spin_channels) == 2
    assert polarized.integrated_magnetization == pytest.approx(0.0, abs=2.0e-5)
    assert polarized.total_energy == pytest.approx(unpolarized.total_energy, abs=3.0e-4)
    np.testing.assert_allclose(
        np.asarray(polarized.density),
        np.asarray(unpolarized.density),
        atol=3.0e-4,
    )
    assert polarized.to_dict()["spin_channels"][0]["label"] == "up"
    observation = observer.snapshot()
    assert observation["memory"]["persistent_coefficient_bytes"] > 0
    setup = next(
        event
        for event in observation["events"]
        if event["event"] == "setup" and event["status"] == "completed"
    )
    assert setup["spin_channel_count"] == 2


def test_fixed_spin_scf_preserves_charge_and_requested_magnetization():
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((3.0, 3.0, 3.0),),
        _hydrogen_gth(),
    )
    result = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=_gamma_mesh(),
        n_bands=1,
        config=_bounded_config(
            spin=PeriodicCollinearSpinConfig(
                mode="fixed_magnetization",
                magnetization=1.0,
            )
        ),
    )

    assert result.converged
    assert result.electron_count == pytest.approx(1.0, abs=2.0e-5)
    assert result.integrated_magnetization == pytest.approx(1.0, abs=2.0e-5)
    assert result.spin_channels[0].electron_count == pytest.approx(1.0, abs=2.0e-5)
    assert result.spin_channels[1].electron_count == pytest.approx(0.0, abs=2.0e-5)
    assert all(
        row["integrated_magnetization"] == pytest.approx(1.0, abs=1.0e-12)
        for row in result.history
    )


def test_unconstrained_spin_scf_uses_one_shared_fermi_level():
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((3.0, 3.0, 3.0),),
        _hydrogen_gth(),
    )
    config = _bounded_config(
        spin=PeriodicCollinearSpinConfig(
            mode="unconstrained",
            magnetization=None,
            initial_magnetization=0.5,
        ),
        smearing=PeriodicFermiDiracSmearing(width_hartree=0.2),
    )
    result = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=_gamma_mesh(),
        n_bands=2,
        config=config,
    )

    assert result.converged
    assert result.electron_count == pytest.approx(1.0, abs=2.0e-5)
    assert result.chemical_potential is not None
    assert result.spin_channels[0].chemical_potential == pytest.approx(
        result.chemical_potential,
        abs=1.0e-12,
    )
    assert result.spin_channels[1].chemical_potential == pytest.approx(
        result.chemical_potential,
        abs=1.0e-12,
    )
    filled = np.concatenate(
        [point.occupations for channel in result.spin_channels for point in channel.kpoints]
    )
    assert filled.shape == (4,)
    entropy = -np.sum(filled * np.log(filled) + (1.0 - filled) * np.log1p(-filled))
    assert result.total_energy - result.internal_energy == pytest.approx(
        -0.2 * entropy, abs=1.0e-9
    )


def test_spin_scf_builds_one_nonlocal_operator_per_owned_kpoint_and_shares_across_channels(
    monkeypatch,
):
    import mlx_atomistic.dft._periodic_scf_engine as scf_engine

    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((2.0, 3.0, 3.0), (4.0, 3.0, 3.0)),
        _hydrogen_gth(),
    )
    mesh = KPointMesh(
        (
            KPoint((-0.25, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
            KPoint((0.25, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
        )
    )
    calls = 0
    original_builder = scf_engine._periodic_nonlocal_operator

    def counting_builder(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_builder(*args, **kwargs)

    monkeypatch.setattr(scf_engine, "_periodic_nonlocal_operator", counting_builder)
    result = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=_bounded_config(spin=PeriodicCollinearSpinConfig()),
    )

    assert result.converged
    # Time-reversal symmetry leaves 1 owned representative k-point, so spin setup
    # must build its nonlocal operator once and share it across both channels.
    assert calls == 1


def test_spin_scf_result_fails_closed_on_unpolarized_adapters_and_supports_volume_and_dos():
    from mlx_atomistic.dft import periodic_density_of_states, periodic_density_volume
    from mlx_atomistic.dft.runtime_state import serialize_periodic_scf_state

    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((3.0, 3.0, 3.0),),
        _hydrogen_gth(),
    )
    result = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=_gamma_mesh(),
        n_bands=1,
        config=_bounded_config(
            spin=PeriodicCollinearSpinConfig(
                mode="fixed_magnetization",
                magnetization=1.0,
            )
        ),
    )

    with pytest.raises(ValueError, match="unpolarized"):
        _ = result.continuation_coefficients
    with pytest.raises(ValueError, match="collinear spin"):
        serialize_periodic_scf_state(result)

    volume = periodic_density_volume(system, result)
    assert volume.electron_count == pytest.approx(1.0, abs=1.0e-4)
    assert volume.integrated_magnetization == pytest.approx(1.0, abs=1.0e-4)

    dos = periodic_density_of_states(result, energy_points=501)
    assert dos.channels[0].expected_electron_count == pytest.approx(1.0, abs=1.0e-6)
    assert dos.channels[1].expected_electron_count == pytest.approx(0.0, abs=1.0e-12)
    assert dos.channels[1].fermi_level_hartree is None


def test_spin_scf_paired_mesh_initial_coefficients_time_reversal_admission(monkeypatch):
    import mlx.core as mx

    import mlx_atomistic.dft._periodic_scf_engine as scf_engine
    from mlx_atomistic.dft._periodic_models import _time_reversed_compact_values
    from mlx_atomistic.dft.kpoints import (
        _independent_pair,
        admit_time_reversal_bases,
        build_time_reversal_ownership,
    )
    from mlx_atomistic.dft.plane_wave import PlaneWaveBasis

    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((2.0, 3.0, 3.0), (4.0, 3.0, 3.0)),
        _hydrogen_gth(),
    )
    mesh = KPointMesh(
        (
            KPoint((-0.25, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
            KPoint((0.25, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
        )
    )
    spin_config = _bounded_config(spin=PeriodicCollinearSpinConfig())
    baseline = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=spin_config,
    )
    assert baseline.converged

    bases = tuple(
        PlaneWaveBasis.from_reduced_kpoint(
            system.grid, 2.5, point.vector, lane_label=f"seed:{index}"
        )
        for index, point in enumerate(mesh.points)
    )
    calls = 0
    original_builder = scf_engine._periodic_nonlocal_operator

    def counting_builder(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_builder(*args, **kwargs)

    monkeypatch.setattr(scf_engine, "_periodic_nonlocal_operator", counting_builder)

    # Non-time-reversal initial_coefficients demote the pair to independent in both channels.
    vec0 = np.zeros((1, bases[0].active_count), dtype=np.complex64)
    vec0[0, 0] = 1.0
    vec1 = np.zeros((1, bases[1].active_count), dtype=np.complex64)
    vec1[0, -1] = 1.0
    demoted = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=spin_config,
        initial_coefficients=[
            bases[0]._layout.unpack_fresh(mx.array(vec0)),
            bases[1]._layout.unpack_fresh(mx.array(vec1)),
        ],
    )
    assert demoted.converged
    assert demoted.time_reversal_ownership is not None
    assert demoted.time_reversal_ownership.owned_indices == (0, 1)
    assert calls == 2
    assert all(
        not point.eigen.is_time_reversal_view
        for channel in demoted.spin_channels
        for point in channel.kpoints
    )
    assert demoted.total_energy == pytest.approx(baseline.total_energy, abs=5.0e-3)
    assert demoted.integrated_magnetization == pytest.approx(0.0, abs=2.0e-5)

    # Time-reversal-symmetric initial_coefficients preserve reduction across both channels.
    topology = admit_time_reversal_bases(build_time_reversal_ownership(mesh), bases)
    perm = np.asarray(topology.entries[0].time_reversal_permutation)
    owner_compact = bases[0]._orthonormalize_compact(mx.array(vec0))
    partner_compact = _time_reversed_compact_values(owner_compact, perm)
    calls = 0
    preserved = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=spin_config,
        initial_coefficients=[
            bases[0]._layout.unpack_fresh(owner_compact),
            bases[1]._layout.unpack_fresh(partner_compact),
        ],
    )
    assert preserved.converged
    assert preserved.time_reversal_ownership is not None
    assert preserved.time_reversal_ownership.owned_indices == (0,)
    assert calls == 1

    # Genuinely divergent channel ownership still fails closed.
    original_admit = scf_engine._admit_initial_time_reversal
    invocation = 0

    def divergent_admit(ownership, channel_bases, coeffs, *, n_bands):
        nonlocal invocation
        invocation += 1
        admitted, states = original_admit(
            ownership, channel_bases, coeffs, n_bands=n_bands
        )
        if invocation == 1:
            updated = _independent_pair(
                admitted, 0, "initial_coefficients_time_reversal_mismatch"
            )
            return updated, dict.fromkeys(updated.owned_indices)
        return admitted, states

    monkeypatch.setattr(scf_engine, "_admit_initial_time_reversal", divergent_admit)
    with pytest.raises(
        ValueError,
        match="spin channels produced inconsistent time-reversal ownership",
    ):
        run_periodic_scf(
            system,
            cutoff_hartree=2.5,
            kpoint_mesh=mesh,
            n_bands=1,
            config=spin_config,
        )


def _solve_four_hydrogens(*, n_bands: int, symmetry: bool = False, **options):
    """Run three SCF cycles of a small cell and return the result with its observation."""

    # Time reversal leaves one owned k-point.
    mesh = KPointMesh(
        (
            KPoint((-0.25, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
            KPoint((0.25, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
        )
    )
    if symmetry:
        # The identity alone selects the symmetry route and needs no symmetric cell.
        mesh = reduce_kpoint_mesh_by_symmetry(mesh, (((1, 0, 0), (0, 1, 0), (0, 0, 1)),))
    observer = RuntimeObserver(detail_events=False)
    result = run_periodic_scf(
        PeriodicDFTSystem(
            (6.0, 6.0, 6.0),
            (12, 12, 12),
            ((1.6, 1.6, 3.0), (4.4, 1.6, 3.4), (1.6, 4.4, 3.8), (4.4, 4.4, 4.2)),
            _hydrogen_gth(),
        ),
        cutoff_hartree=4.0,
        kpoint_mesh=mesh,
        n_bands=n_bands,
        config=PeriodicSCFConfig(
            max_iterations=3,
            density_tolerance=1.0e-12,
            mixer="linear",
            davidson=PeriodicDavidsonConfig(
                max_iterations=30, tolerance=1.0e-4, max_subspace_size=12
            ),
            **options,
        ),
        observer=observer,
    )
    assert len(result.history) == 3
    return result, observer.snapshot()


def _use_separate_density_fft(monkeypatch) -> None:
    import mlx_atomistic.dft._periodic_scf_engine as scf_engine

    monkeypatch.setattr(
        scf_engine._PeriodicSCFController, "_fills_every_band", lambda self, channel_index: False
    )


@pytest.mark.parametrize(
    ("magnetization", "n_bands", "smearing", "filled_channels"),
    [
        (0.0, 2, None, 2),
        # Three up bands are full. One of three down bands is occupied.
        (2.0, 3, None, 1),
        (0.0, 2, PeriodicFermiDiracSmearing(width_hartree=0.01), 0),
    ],
    ids=["both-filled", "one-partly-filled", "smeared"],
)
def test_filled_spin_channels_reuse_the_validated_orbital_density(
    monkeypatch, magnetization, n_bands, smearing, filled_channels
):
    """Compare with a separate inverse FFT per channel, and count the FFTs that this saves."""

    options = {
        "n_bands": n_bands,
        "spin": PeriodicCollinearSpinConfig(magnetization=magnetization),
        "smearing": smearing,
    }
    reused, reused_observation = _solve_four_hydrogens(**options)
    _use_separate_density_fft(monkeypatch)
    separate, separate_observation = _solve_four_hydrogens(**options)

    reused_work = reused_observation["work_counters"]
    separate_work = separate_observation["work_counters"]
    saved = separate_work["fft_vector_equivalents"] - reused_work["fft_vector_equivalents"]
    assert saved == 3 * filled_channels * n_bands
    assert reused_work["hpsi_vector_equivalents"] == separate_work["hpsi_vector_equivalents"]
    assert reused.total_energy == pytest.approx(separate.total_energy, abs=2.0e-6)
    for channel, reference in zip(reused.spin_channels, separate.spin_channels, strict=True):
        assert channel.electron_count == pytest.approx(reference.electron_count, abs=1.0e-6)
        np.testing.assert_allclose(
            np.asarray(channel.density), np.asarray(reference.density), rtol=0.0, atol=1.0e-6
        )


@pytest.mark.parametrize(
    ("spin", "channels"),
    [(None, 1), (PeriodicCollinearSpinConfig(), 2)],
    ids=["unpolarized", "both-filled"],
)
def test_density_reuse_never_needs_a_larger_byte_limit(monkeypatch, spin, channels):
    """A limit that just fits the separate FFT must still run, without the optional reuse."""

    # One owned k-point needs one lane, which leaves no spare room for the capture.
    options = {"n_bands": 2, "spin": spin}
    with monkeypatch.context() as patch:
        _use_separate_density_fft(patch)
        separate, observation = _solve_four_hydrogens(**options)
    needed = observation["memory"]["peak_temporary_bytes"]
    separate_ffts = observation["work_counters"]["fft_vector_equivalents"]

    tight, observation = _solve_four_hydrogens(max_batch_transient_bytes=needed, **options)
    assert observation["work_counters"]["fft_vector_equivalents"] == separate_ffts
    assert tight.total_energy == separate.total_energy
    assert tight.electron_count == separate.electron_count
    assert tight.electron_count == pytest.approx(4.0, abs=1.0e-5)

    # One captured lane holds one float32 value per grid point.
    roomy = needed + 4 * 12**3
    reused, observation = _solve_four_hydrogens(max_batch_transient_bytes=roomy, **options)
    assert observation["work_counters"]["fft_vector_equivalents"] == (
        separate_ffts - 3 * channels * 2
    )
    assert observation["memory"]["peak_temporary_bytes"] <= roomy
    assert reused.total_energy == pytest.approx(separate.total_energy, abs=2.0e-6)


def test_density_reuse_stays_if_only_the_separate_fft_exceeds_the_byte_limit(monkeypatch):
    """The capture estimate is an upper bound and must not force a density step that fails."""

    from mlx_atomistic.dft._periodic_davidson_scheduler import _DavidsonScheduler

    # The symmetry grids make the separate density step the largest one.
    options = {"n_bands": 2, "symmetry": True}
    with monkeypatch.context() as patch:
        _use_separate_density_fft(patch)
        _, observation = _solve_four_hydrogens(**options)
    too_small = observation["memory"]["peak_temporary_bytes"] - 1
    separate_ffts = observation["work_counters"]["fft_vector_equivalents"]

    monkeypatch.setattr(_DavidsonScheduler, "can_capture_densities", lambda *args: False)
    result, observation = _solve_four_hydrogens(max_batch_transient_bytes=too_small, **options)
    assert observation["work_counters"]["fft_vector_equivalents"] == separate_ffts - 3 * 2
    assert result.electron_count == pytest.approx(4.0, abs=1.0e-5)


@pytest.mark.gpu
def test_separate_density_fft_uses_one_lane_on_metal(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")
    import mlx_atomistic.dft._periodic_scf_engine as scf_engine

    # One of three down bands is occupied, so that channel needs its own inverse FFT.
    options = {"n_bands": 3, "spin": PeriodicCollinearSpinConfig(magnetization=2.0)}
    cpu, _ = _solve_four_hydrogens(**options)
    previous_device, previous_limit = mx.default_device(), None
    limit = 32 * 1024 * 1024
    build_density, inverse_fft = scf_engine._density_from_kpoints, mx.fft.ifft
    shapes = None

    def spy_density(*args, **kwargs):
        nonlocal shapes
        shapes = []
        density = build_density(*args, **kwargs)
        transforms.append(shapes)
        shapes = None
        return density

    def spy_fft(values, *args, **kwargs):
        if shapes is not None:
            assert mx.default_device().type == mx.DeviceType.gpu
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            shapes.append(values.shape[:2])
        return inverse_fft(values, *args, **kwargs)

    transforms = []
    try:
        monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
        mx.set_default_device(mx.gpu)
        previous_limit = mx.set_cache_limit(limit)
        with monkeypatch.context() as patch:
            patch.setattr(scf_engine, "_density_from_kpoints", spy_density)
            patch.setattr(mx.fft, "ifft", spy_fft)
            metal, _ = _solve_four_hydrogens(**options)
        assert mx.set_cache_limit(limit) == limit
    finally:
        if previous_limit is not None:
            mx.set_cache_limit(previous_limit)
        mx.set_default_device(previous_device)
    # The full up channel reuses its orbitals. The down channel transforms three axes.
    assert transforms == 3 * [[], 3 * [(1, 3)]]
    assert metal.total_energy == pytest.approx(cpu.total_energy, abs=2.0e-6)
    for channel, reference in zip(metal.spin_channels, cpu.spin_channels, strict=True):
        np.testing.assert_allclose(
            np.asarray(channel.density), np.asarray(reference.density), rtol=0.0, atol=1.0e-5
        )
