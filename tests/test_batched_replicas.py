"""Check the batched replica integrator against exact statistics and runtime invariants."""

from __future__ import annotations

import io
import zipfile
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.prep.replicas as replicas_mod
from mlx_atomistic.artifacts import MLXCompatibilityError
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell
from mlx_atomistic.io import _decode_npz_json, _encode_npz_json, save_npz_trajectory
from mlx_atomistic.prep.io import synthetic_prepared_system
from mlx_atomistic.prep.replicas import (
    ALL_REPLICAS_KIND,
    ARCHIVE_ROLE_ALL_REPLICAS,
    ARCHIVE_ROLE_SELECTED,
    SELECTED_REPLICA_KIND,
    _batched_over_replicas,
    _load_trajectory_metadata_and_shape,
    _matching_replica_metadata,
    _prepared_system_fingerprint,
    _save_all_replicas_trajectory,
    _select_replica_result,
    _select_sampled_slice,
    _simulate_batched_nvt,
    run_ligand_receptor_replicas,
)
from mlx_atomistic.units import MDUnitSystem


class ZeroForce:
    """Leave every atom free."""

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        return mx.sum(positions[:, 0] * 0.0), mx.zeros_like(positions)


def test_replica_langevin_variance_is_kt_over_m_for_mixed_masses():
    """Free atoms reach the Maxwell-Boltzmann variance and replicas use separate noise."""

    replicas, count, temperature = 2, 2000, 300.0
    masses = np.resize([1.0, 4.0, 16.0], count).astype(np.float32)
    steps, friction, dt = 4, 1.0e5, 1.0e-5
    units = MDUnitSystem()
    rest = np.zeros((replicas, count, 3), dtype=np.float32)
    result = _simulate_batched_nvt(
        rest,
        rest,
        masses=masses,
        cell=None,
        force_terms=(ZeroForce(),),
        constraints=None,
        steps=steps,
        dt=dt,
        sample_interval=steps,
        diagnostic_interval=steps,
        temperature=temperature,
        friction=friction,
        seed=2027,
        unit_system=units,
        selected_replica=0,
    )
    velocities = np.asarray(result.final_state.velocities, dtype=np.float64)
    reached = 1.0 - np.exp(-2.0 * friction * dt * steps)
    thermal = units.boltzmann_constant * temperature / units.kinetic_energy_scale
    for mass in (1.0, 4.0, 16.0):
        # 4,000 components give a standard error of 2.2 percent.
        variance = np.mean(velocities[:, masses == mass] ** 2)
        assert variance == pytest.approx(reached * thermal / mass, rel=0.12)
    correlation = np.corrcoef(velocities[0].ravel(), velocities[1].ravel())[0, 1]
    # 6,000 independent components have a standard error of 0.013.
    assert abs(correlation) < 0.08


def test_replica_functions_that_cannot_be_vectorized_run_one_by_one():
    def through_numpy(left, right):
        total = np.asarray(left) + 2.0 * np.asarray(right)
        return mx.array(total), mx.array(total.sum())

    left = mx.arange(12, dtype=mx.float32).reshape(2, 2, 3)
    right = mx.ones((2, 2, 3))
    values, sums = _batched_over_replicas(through_numpy, left, right)(left, right)
    np.testing.assert_array_equal(values, np.arange(12).reshape(2, 2, 3) + 2.0)
    np.testing.assert_array_equal(sums, [27.0, 63.0])


def _prepared_fixture(*, water_count: int | None = None, created_at: str = "t0"):
    base = synthetic_prepared_system()
    units = {
        "coordinates": "angstrom",
        "mass": "dalton",
        "charge": "elementary_charge",
        "energy": "kilojoule_per_mole",
        "time": "picosecond",
        "temperature": "kelvin",
    }
    selections = dict(base.metadata.selections)
    if water_count is not None:
        selections["water_count"] = water_count
    return replace(
        base,
        metadata=replace(
            base.metadata,
            created_at=created_at,
            selections=selections,
            units=units,
        ),
    )


def _rewrite_npz_metadata(raw_bytes: bytes, new_metadata: dict[str, object]) -> bytes:
    """Return a compressed NPZ byte payload with updated metadata_json."""

    payload: dict[str, np.ndarray] = {}
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as existing:
        for key in existing.files:
            payload[key] = np.asarray(existing[key])
    payload["metadata_json"] = _encode_npz_json(new_metadata)
    out = io.BytesIO()
    np.savez_compressed(out, **payload)
    return out.getvalue()


def _install_in_memory_npz_store(monkeypatch: pytest.MonkeyPatch) -> dict[Path, bytes]:
    """Intercept trajectory saves and NPZ reads in memory using real NPZ serialization."""

    store: dict[Path, bytes] = {}
    orig_save_npz = replicas_mod.save_npz_trajectory
    orig_save_all = replicas_mod._save_all_replicas_trajectory
    orig_load_meta_shape = replicas_mod._load_trajectory_metadata_and_shape

    def _fake_save_npz(path, result, *, symbols=None, cell=None, metadata=None):
        buf = io.BytesIO()
        orig_save_npz(buf, result, symbols=symbols, cell=cell, metadata=metadata)
        store[Path(path)] = buf.getvalue()

    def _fake_save_all(path, result, *, symbols, cell, metadata):
        buf = io.BytesIO()
        orig_save_all(buf, result, symbols=symbols, cell=cell, metadata=metadata)
        store[Path(path)] = buf.getvalue()

    def _fake_load_meta_and_shape(source):
        if isinstance(source, Path):
            if source not in store:
                raise FileNotFoundError(source)
            return orig_load_meta_shape(io.BytesIO(store[source]))
        return orig_load_meta_shape(source)

    orig_exists = Path.exists

    def _fake_exists(self: Path) -> bool:
        if self in store:
            return True
        if str(self).startswith("/virtual/"):
            return False
        return orig_exists(self)

    monkeypatch.setattr(replicas_mod, "save_npz_trajectory", _fake_save_npz)
    monkeypatch.setattr(replicas_mod, "_save_all_replicas_trajectory", _fake_save_all)
    monkeypatch.setattr(
        replicas_mod,
        "_load_trajectory_metadata_and_shape",
        _fake_load_meta_and_shape,
    )
    monkeypatch.setattr(Path, "exists", _fake_exists)
    return store


def test_prepared_fingerprint_tracks_physics_inputs_compatibility_and_ignores_timestamp():
    first = _prepared_fixture(water_count=4, created_at="2026-01-01T00:00:00Z")
    same_physics = _prepared_fixture(water_count=4, created_at="2026-12-31T23:59:59Z")
    moved_positions = replace(first, positions=first.positions + np.float32(1e-3))
    changed_masses = replace(first, masses=first.masses * np.float32(1.1))
    changed_cell = replace(first, cell_lengths=np.asarray([10.0, 10.0, 10.0], dtype=np.float32))
    changed_charges = replace(first, charges=first.charges + np.float32(0.05))
    changed_water_mask = replace(first, water_mask=np.asarray([False, True], dtype=bool))
    changed_compat = replace(
        first,
        metadata=replace(
            first.metadata,
            compatibility_report={
                **first.metadata.compatibility_report,
                "supported_terms": ["bonds", "harmonic_angle"],
            },
        ),
    )

    base_fp = _prepared_system_fingerprint(first)
    assert _prepared_system_fingerprint(same_physics) == base_fp
    assert _prepared_system_fingerprint(moved_positions) != base_fp
    assert _prepared_system_fingerprint(changed_masses) != base_fp
    assert _prepared_system_fingerprint(changed_cell) != base_fp
    assert _prepared_system_fingerprint(changed_charges) != base_fp
    assert _prepared_system_fingerprint(changed_water_mask) != base_fp
    assert _prepared_system_fingerprint(changed_compat) != base_fp


def test_stale_trajectory_requires_all_checks_validates_role_shape_and_rejects_bad_values(
    monkeypatch: pytest.MonkeyPatch,
):
    store = _install_in_memory_npz_store(monkeypatch)
    monkeypatch.setattr(
        replicas_mod,
        "validate_complete_solvated_ligand_receptor_system",
        lambda _prepared: None,
    )

    prepared = _prepared_fixture(water_count=6)
    traj_path = Path("/virtual/replicas/trajectory.npz")
    all_path = Path("/virtual/replicas/replicas_trajectory.npz")

    sim_calls: list[dict[str, object]] = []
    orig_sim = replicas_mod._simulate_batched_nvt

    def _spy_sim(*args, **kwargs):
        sim_calls.append(dict(kwargs))
        return orig_sim(*args, **kwargs)

    monkeypatch.setattr(replicas_mod, "_simulate_batched_nvt", _spy_sim)

    common = dict(
        replicas=2,
        selected_replica=0,
        steps=2,
        dt=0.001,
        sample_interval=1,
        diagnostic_interval=1,
        temperature=300.0,
        friction=1.0,
        seed=7,
        minimize_steps=0,
        equilibration_steps=0,
        restraint_k=10.0,
        constraint_max_iterations=20,
    )

    def run(system=prepared, **changes):
        return run_ligand_receptor_replicas(
            system, out=traj_path, all_replicas_out=all_path, **(common | changes)
        )

    first = run()
    assert first.generated_trajectory is True
    assert len(sim_calls) == 1
    assert first.metadata["water_count"] == 6
    assert first.metadata["kind"] == SELECTED_REPLICA_KIND
    assert first.metadata["archive_role"] == ARCHIVE_ROLE_SELECTED
    assert first.metadata["prepared_fingerprint"] == _prepared_system_fingerprint(prepared)

    all_meta_saved, all_shape = _load_trajectory_metadata_and_shape(io.BytesIO(store[all_path]))
    assert all_meta_saved["kind"] == ALL_REPLICAS_KIND
    assert all_meta_saved["archive_role"] == ARCHIVE_ROLE_ALL_REPLICAS
    assert all_shape == (3, 2, 2, 3)
    sel_meta_saved, sel_shape = _load_trajectory_metadata_and_shape(io.BytesIO(store[traj_path]))
    assert sel_meta_saved["kind"] == SELECTED_REPLICA_KIND
    assert sel_meta_saved["archive_role"] == ARCHIVE_ROLE_SELECTED
    assert sel_shape == (3, 2, 3)

    # Identical inputs reuse cached outputs with zero simulation calls.
    second = run()
    assert second.generated_trajectory is False
    assert len(sim_calls) == 1

    full_stale_kwargs = dict(
        **common, atoms_per_replica=prepared.atom_count, water_count=6,
        prepared_fingerprint=_prepared_system_fingerprint(prepared),
        expected_frames=3,
        expected_diagnostic_points=3,
        all_replicas=False,
    )
    assert _matching_replica_metadata(traj_path, **full_stale_kwargs)
    assert _matching_replica_metadata(
        all_path,
        **{**full_stale_kwargs, "all_replicas": True},
    )

    saved_traj_bytes, saved_all_bytes = store[traj_path], store[all_path]
    for dest, wrong_archive in ((all_path, saved_traj_bytes), (traj_path, saved_all_bytes)):
        store[dest] = wrong_archive
        previous = len(sim_calls)
        assert run().generated_trajectory
        assert len(sim_calls) == previous + 1

    # Truncated or corrupted NPZ without valid sampled_positions is treated as stale.
    corrupt_path = Path("/virtual/replicas/corrupt.npz")
    store[corrupt_path] = saved_traj_bytes[: len(saved_traj_bytes) // 2]
    assert not _matching_replica_metadata(corrupt_path, **full_stale_kwargs)
    no_pos_buf = io.BytesIO()
    np.savez_compressed(no_pos_buf, metadata_json=_encode_npz_json(sel_meta_saved))
    store[corrupt_path] = no_pos_buf.getvalue()
    assert not _matching_replica_metadata(corrupt_path, **full_stale_kwargs)
    truncated_member_buf = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(saved_traj_bytes), "r") as src_zip,
        zipfile.ZipFile(
            truncated_member_buf,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as dst_zip,
    ):
        for member in src_zip.infolist():
            raw = src_zip.read(member.filename)
            if member.filename == "sampled_positions.npy":
                raw = raw[:-8]
            dst_zip.writestr(member.filename, raw)
    store[corrupt_path] = truncated_member_buf.getvalue()
    assert not _matching_replica_metadata(corrupt_path, **full_stale_kwargs)

    with np.load(io.BytesIO(saved_traj_bytes), allow_pickle=False) as saved:
        missing_velocities = io.BytesIO()
        np.savez_compressed(
            missing_velocities,
            **{k: saved[k] for k in saved.files if k != "sampled_velocities"},
        )
    store[corrupt_path] = missing_velocities.getvalue()
    assert _matching_replica_metadata(corrupt_path, **full_stale_kwargs) is None

    # NaN temperature/friction, float/bool seed, and missing fingerprint are rejected as stale.
    bad_meta_cases = [
        {k: v for k, v in sel_meta_saved.items() if k != "prepared_fingerprint"},
        {**sel_meta_saved, "temperature": float("nan")},
        {**sel_meta_saved, "friction": float("nan")},
        {**sel_meta_saved, "dt": np.nextafter(sel_meta_saved["dt"], 0.0)},
        {**sel_meta_saved, "seed": 7.9},
        {**sel_meta_saved, "seed": True},
    ]
    bad_path = Path("/virtual/replicas/bad_meta.npz")
    for bad_meta in bad_meta_cases:
        store[bad_path] = _rewrite_npz_metadata(saved_traj_bytes, bad_meta)
        assert not _matching_replica_metadata(bad_path, **full_stale_kwargs)
    assert not _matching_replica_metadata(
        traj_path,
        **{**full_stale_kwargs, "temperature": float("nan")},
    )
    assert not _matching_replica_metadata(
        traj_path,
        **{**full_stale_kwargs, "friction": float("nan")},
    )
    assert not _matching_replica_metadata(
        traj_path,
        **{**full_stale_kwargs, "seed": 7.9},  # type: ignore[arg-type]
    )

    for field, value in (("temperature", 320.0), ("friction", 2.0), ("seed", 99)):
        store[traj_path], store[all_path] = saved_traj_bytes, saved_all_bytes
        result = run(**{field: value})
        assert result.generated_trajectory
        assert result.metadata[field] == value

    shifted_prepared = replace(prepared, positions=prepared.positions + np.float32(0.05))
    compat_changed = replace(
        prepared,
        metadata=replace(
            prepared.metadata,
            compatibility_report={
                **prepared.metadata.compatibility_report,
                "supported_terms": ["bonds", "harmonic_angle"],
            },
        ),
    )
    for system in (shifted_prepared, compat_changed):
        store[traj_path], store[all_path] = saved_traj_bytes, saved_all_bytes
        assert run(system).generated_trajectory

    store[traj_path], store[all_path] = saved_traj_bytes, saved_all_bytes
    incompatible_prepared = replace(
        prepared,
        metadata=replace(
            prepared.metadata,
            compatibility_report={
                "supported_terms": ["bonds"],
                "unsupported_terms": ["unsupported_custom_term"],
            },
        ),
    )
    with pytest.raises(MLXCompatibilityError):
        run(incompatible_prepared)
    assert run(force=True).generated_trajectory
    store[all_path] = _rewrite_npz_metadata(store[all_path], {**all_meta_saved, "seed": 999})
    assert run().generated_trajectory
    refreshed_all_meta, _ = _load_trajectory_metadata_and_shape(io.BytesIO(store[all_path]))
    assert refreshed_all_meta["seed"] == 7


def test_run_ligand_receptor_replicas_rejects_aliased_paths_invalid_inputs_and_empty_outputs(
    monkeypatch: pytest.MonkeyPatch,
):
    prepared = _prepared_fixture(water_count=4)
    monkeypatch.setattr(
        replicas_mod,
        "validate_complete_solvated_ligand_receptor_system",
        lambda _prepared: None,
    )

    def _forbid_sim(*_args, **_kwargs):
        raise AssertionError("_simulate_batched_nvt must not run on invalid arguments")

    monkeypatch.setattr(replicas_mod, "_simulate_batched_nvt", _forbid_sim)

    with pytest.raises(ValueError, match="conflicts with out"):
        run_ligand_receptor_replicas(
            prepared,
            out="/virtual/replicas/./same.npz",
            all_replicas_out="/virtual/replicas/sub/../same.npz",
            replicas=2,
            steps=1,
            minimize_steps=0,
            equilibration_steps=0,
        )

    with pytest.raises(ValueError, match="retain_sampled_frames=True"):
        run_ligand_receptor_replicas(
            prepared,
            out="/virtual/replicas/out.npz",
            replicas=2,
            steps=1,
            minimize_steps=0,
            equilibration_steps=0,
            retain_sampled_frames=False,
        )

    with pytest.raises(ValueError, match="retain_sampled_frames=True"):
        run_ligand_receptor_replicas(
            prepared,
            all_replicas_out="/virtual/replicas/all.npz",
            replicas=2,
            steps=1,
            minimize_steps=0,
            equilibration_steps=0,
            retain_sampled_frames=False,
        )

    with pytest.raises(ValueError, match="temperature"):
        run_ligand_receptor_replicas(
            prepared,
            replicas=2,
            steps=1,
            temperature=float("nan"),
        )

    with pytest.raises(ValueError, match="friction"):
        run_ligand_receptor_replicas(
            prepared,
            replicas=2,
            steps=1,
            friction=float("nan"),
        )

    with pytest.raises(ValueError, match="seed"):
        run_ligand_receptor_replicas(
            prepared,
            replicas=2,
            steps=1,
            seed=7.5,  # type: ignore[arg-type]
        )


def test_select_sampled_slice_copies_standalone_buffer_without_sharing_batch_memory():
    batch = mx.arange(3 * 4 * 3, dtype=mx.float32).reshape(3, 4, 3)
    mx.eval(batch)
    batch_np = np.asarray(batch)
    for replica_index in (0, 1, 2):
        sliced = _select_sampled_slice(
            batch,
            selected_replica=replica_index,
            retain_all_replicas=False,
        )
        mx.eval(batch, sliced)
        sliced_np = np.asarray(sliced)
        assert sliced_np.shape == (1, 4, 3)
        np.testing.assert_array_equal(sliced_np[0], batch_np[replica_index])
        assert not np.shares_memory(batch_np, sliced_np)


def test_save_all_replicas_trajectory_preserves_triclinic_cell_and_role_metadata():
    result = _simulate_batched_nvt(
        np.zeros((2, 2, 3), dtype=np.float32),
        np.zeros((2, 2, 3), dtype=np.float32),
        masses=np.asarray([1.0, 2.0], dtype=np.float32),
        cell=None,
        force_terms=(ZeroForce(),),
        constraints=None,
        steps=1,
        dt=0.001,
        sample_interval=1,
        diagnostic_interval=1,
        temperature=300.0,
        friction=1.0,
        seed=5,
        unit_system=MDUnitSystem(),
        selected_replica=0,
    )
    base_meta = {"kind": SELECTED_REPLICA_KIND, "archive_role": ARCHIVE_ROLE_SELECTED, "seed": 5}

    triclinic_matrix = np.asarray(
        [
            [10.0, 0.25, 0.0],
            [0.0, 11.0, 0.15],
            [0.05, 0.0, 12.0],
        ],
        dtype=np.float32,
    )
    triclinic_buf = io.BytesIO()
    _save_all_replicas_trajectory(
        triclinic_buf,
        result,
        symbols=("C", "O"),
        cell=Cell(triclinic_matrix),
        metadata=base_meta,
    )
    triclinic_buf.seek(0)
    with np.load(triclinic_buf, allow_pickle=False) as data:
        assert np.asarray(data["cell"]).shape == (3, 3)
        np.testing.assert_allclose(np.asarray(data["cell"]), triclinic_matrix, atol=1e-7)
        decoded = _decode_npz_json(data["metadata_json"])
    assert decoded["kind"] == ALL_REPLICAS_KIND
    assert decoded["archive_role"] == ARCHIVE_ROLE_ALL_REPLICAS

    ortho_buf = io.BytesIO()
    _save_all_replicas_trajectory(
        ortho_buf,
        result,
        symbols=("C", "O"),
        cell=Cell(lengths=[10.0, 11.0, 12.0]),
        metadata=base_meta,
    )
    ortho_buf.seek(0)
    with np.load(ortho_buf, allow_pickle=False) as data:
        assert np.asarray(data["cell"]).shape == (3,)
        np.testing.assert_allclose(
            np.asarray(data["cell"]),
            np.asarray([10.0, 11.0, 12.0], dtype=np.float32),
            atol=1e-7,
        )


def test_batched_nvt_retention_controls_match_physics_and_track_max_constraint_error(
    monkeypatch: pytest.MonkeyPatch,
):
    replicas, steps = 3, 6
    masses = np.asarray([12.0, 16.0], dtype=np.float32)
    base_pos = np.asarray([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float32)
    positions = np.repeat(base_pos[None, :, :], replicas, axis=0)
    velocities = np.asarray(
        [
            [[0.2, 0.0, 0.0], [-0.2, 0.1, 0.0]],
            [[-0.1, 0.3, 0.0], [0.1, -0.2, 0.0]],
            [[0.0, -0.2, 0.1], [0.0, 0.2, -0.1]],
        ],
        dtype=np.float32,
    )
    constraints = DistanceConstraints(
        pairs=np.asarray([[0, 1]], dtype=np.int32),
        distances=np.asarray([1.2], dtype=np.float32),
        max_iterations=8,
    )
    units = MDUnitSystem()

    term_calls = 0
    orig_by_term = replicas_mod._selected_energy_by_term

    def _spy_by_term(*args, **kwargs):
        nonlocal term_calls
        term_calls += 1
        return orig_by_term(*args, **kwargs)

    monkeypatch.setattr(replicas_mod, "_selected_energy_by_term", _spy_by_term)

    full = _simulate_batched_nvt(
        positions,
        velocities,
        masses=masses,
        cell=None,
        force_terms=(ZeroForce(),),
        constraints=constraints,
        steps=steps,
        dt=0.002,
        sample_interval=2,
        diagnostic_interval=2,
        temperature=300.0,
        friction=1.0,
        seed=17,
        unit_system=units,
        selected_replica=1,
        retain_sampled_frames=True,
        retain_diagnostics=True,
        retain_all_replicas=True,
    )
    assert term_calls == 4  # steps 0, 2, 4, 6

    term_calls = 0
    bounded = _simulate_batched_nvt(
        positions,
        velocities,
        masses=masses,
        cell=None,
        force_terms=(ZeroForce(),),
        constraints=constraints,
        steps=steps,
        dt=0.002,
        sample_interval=2,
        diagnostic_interval=2,
        temperature=300.0,
        friction=1.0,
        seed=17,
        unit_system=units,
        selected_replica=1,
        retain_sampled_frames=False,
        retain_diagnostics=False,
        retain_all_replicas=True,
    )
    assert term_calls == 0
    assert bounded.sampled_positions.shape == (0, replicas, 2, 3)
    assert bounded.sampled_velocities.shape == (0, replicas, 2, 3)
    assert bounded.sampled_steps.shape == (0,)
    assert bounded.sampled_time.shape == (0,)
    assert bounded.diagnostic_steps.shape == (1,)
    assert int(np.asarray(bounded.diagnostic_steps[0])) == steps
    assert bounded.potential_energy.shape == (1, replicas)
    assert bounded.constraint_max_error.shape == (1, replicas)
    assert bounded.selected_potential_energy_by_term == {}

    np.testing.assert_allclose(
        np.asarray(bounded.final_state.positions),
        np.asarray(full.final_state.positions),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.asarray(bounded.final_state.velocities),
        np.asarray(full.final_state.velocities),
        atol=1e-7,
    )
    expected_max_err = np.max(np.asarray(full.constraint_max_error, dtype=np.float32), axis=0)
    np.testing.assert_allclose(
        np.asarray(bounded.constraint_max_error[0], dtype=np.float32),
        expected_max_err,
        atol=1e-7,
    )

    selected_only = _simulate_batched_nvt(
        positions,
        velocities,
        masses=masses,
        cell=None,
        force_terms=(ZeroForce(),),
        constraints=constraints,
        steps=steps,
        dt=0.002,
        sample_interval=2,
        diagnostic_interval=2,
        temperature=300.0,
        friction=1.0,
        seed=17,
        unit_system=units,
        selected_replica=1,
        retain_sampled_frames=True,
        retain_diagnostics=True,
        retain_all_replicas=False,
    )
    assert selected_only.sampled_positions.shape == (4, 1, 2, 3)
    assert selected_only.sampled_replica_index == 1
    np.testing.assert_allclose(
        np.asarray(_select_replica_result(selected_only, 1).sampled_positions),
        np.asarray(_select_replica_result(full, 1).sampled_positions),
        atol=1e-7,
    )
    with pytest.raises(ValueError, match="cannot select replica"):
        _select_replica_result(selected_only, 0)
    with pytest.raises(ValueError, match="selected-replica-only"):
        _save_all_replicas_trajectory(
            Path("/virtual/unused.npz"),
            selected_only,
            symbols=("C", "O"),
            cell=None,
            metadata={},
        )


@pytest.mark.parametrize("retain_sampled_frames", [False, True])
@pytest.mark.parametrize("retain_diagnostics", [False, True])
@pytest.mark.parametrize("retain_all_replicas", [False, True])
def test_batched_nvt_zero_steps_handles_all_retention_modes(
    monkeypatch: pytest.MonkeyPatch,
    retain_sampled_frames: bool,
    retain_diagnostics: bool,
    retain_all_replicas: bool,
):
    term_calls = 0
    orig_by_term = replicas_mod._selected_energy_by_term

    def _spy_by_term(*args, **kwargs):
        nonlocal term_calls
        term_calls += 1
        return orig_by_term(*args, **kwargs)

    monkeypatch.setattr(replicas_mod, "_selected_energy_by_term", _spy_by_term)

    replicas = 3
    positions = np.zeros((replicas, 2, 3), dtype=np.float32)
    velocities = np.zeros((replicas, 2, 3), dtype=np.float32)
    masses = np.asarray([1.0, 2.0], dtype=np.float32)
    result = _simulate_batched_nvt(
        positions,
        velocities,
        masses=masses,
        cell=None,
        force_terms=(ZeroForce(),),
        constraints=None,
        steps=0,
        dt=0.001,
        sample_interval=1,
        diagnostic_interval=1,
        temperature=300.0,
        friction=1.0,
        seed=5,
        unit_system=MDUnitSystem(),
        selected_replica=1,
        retain_sampled_frames=retain_sampled_frames,
        retain_diagnostics=retain_diagnostics,
        retain_all_replicas=retain_all_replicas,
    )
    expected_frames = 1 if retain_sampled_frames else 0
    expected_replicas = replicas if retain_all_replicas else 1
    assert result.sampled_positions.shape == (expected_frames, expected_replicas, 2, 3)
    assert result.sampled_steps.shape == (expected_frames,)
    assert result.diagnostic_steps.shape == (1,)
    assert int(np.asarray(result.diagnostic_steps[0])) == 0
    assert result.potential_energy.shape == (1, replicas)
    assert result.final_state.step == 0
    assert term_calls == (1 if retain_diagnostics else 0)
    selected = _select_replica_result(result, 1)
    assert selected.sampled_positions.shape == (expected_frames, 2, 3)


def test_run_ligand_receptor_replicas_retention_policies_for_equil_and_outputs(
    monkeypatch: pytest.MonkeyPatch,
):
    store = _install_in_memory_npz_store(monkeypatch)
    monkeypatch.setattr(
        replicas_mod,
        "validate_complete_solvated_ligand_receptor_system",
        lambda _prepared: None,
    )
    prepared = _prepared_fixture(water_count=4)
    recorded_calls: list[dict[str, object]] = []
    orig_sim = replicas_mod._simulate_batched_nvt

    def _spy_sim(*args, **kwargs):
        recorded_calls.append(
            {
                "steps": kwargs["steps"],
                "retain_sampled_frames": kwargs["retain_sampled_frames"],
                "retain_diagnostics": kwargs["retain_diagnostics"],
                "retain_all_replicas": kwargs["retain_all_replicas"],
            }
        )
        return orig_sim(*args, **kwargs)

    monkeypatch.setattr(replicas_mod, "_simulate_batched_nvt", _spy_sim)

    def run(**options):
        recorded_calls.clear()
        result = run_ligand_receptor_replicas(
            prepared, replicas=3, selected_replica=1, steps=4, sample_interval=2,
            diagnostic_interval=2, minimize_steps=0, equilibration_steps=2, **options
        )
        assert len(recorded_calls) == 2
        assert recorded_calls[0] == {
            "steps": 2, "retain_sampled_frames": False, "retain_diagnostics": False,
            "retain_all_replicas": False,
        }
        return result

    in_mem = run()
    assert in_mem.batched_result.sampled_positions.shape == (0, 3, 2, 3)
    assert in_mem.selected_result.sampled_positions.shape == (0, 2, 3)
    assert in_mem.metadata["frames"] == 0
    assert in_mem.metadata["diagnostic_points"] == 1
    assert in_mem.metadata["max_constraint_error_A"] is not None

    traj_path = Path("/virtual/replicas/only_selected.npz")
    only_sel = run(out=traj_path)
    assert only_sel.batched_result.sampled_positions.shape == (3, 1, 2, 3)
    _, shape = _load_trajectory_metadata_and_shape(io.BytesIO(store[traj_path]))
    assert shape == (3, 2, 3)

    all_path = Path("/virtual/replicas/all.npz")
    with_all = run(out=traj_path, all_replicas_out=all_path)
    assert with_all.batched_result.sampled_positions.shape == (3, 3, 2, 3)
    _, shape = _load_trajectory_metadata_and_shape(io.BytesIO(store[all_path]))
    assert shape == (3, 3, 2, 3)

    explicit = run(retain_sampled_frames=True, retain_diagnostics=True)
    assert explicit.batched_result.sampled_positions.shape == (3, 3, 2, 3)
    assert explicit.metadata["frames"] == 3
    assert explicit.metadata["diagnostic_points"] == 3

    buf = io.BytesIO()
    save_npz_trajectory(
        buf,
        explicit.selected_result,
        symbols=("C", "O"),
        cell=None,
        metadata=explicit.metadata,
    )
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as raw:
        assert np.asarray(raw["metadata_json"]).dtype == np.uint8
        decoded = _decode_npz_json(raw["metadata_json"])
    assert decoded["prepared_fingerprint"] == _prepared_system_fingerprint(prepared)
    assert decoded["water_count"] == 4
    assert decoded["frames"] == 3
    assert decoded["diagnostic_points"] == 3


@pytest.mark.parametrize("member", ["prepared_system.npz", "prepared_system.json"])
def test_replica_outputs_cannot_overwrite_source_or_generated_prepared_data(member):
    base = Path("prepared")
    for prepared, prepared_out in ((base, None), (_prepared_fixture(), base)):
        with pytest.raises(ValueError, match="protected input"):
            run_ligand_receptor_replicas(
                prepared, prepared_out=prepared_out, out=base / member, steps=0
            )


def test_one_batched_step_consumes_the_compiled_first_step_once(monkeypatch):
    calls = []
    make = replicas_mod._make_batched_baoab_stepper

    def prepare(**kwargs):
        step = make(**{**kwargs, "compile_stepper": False})

        def observe(*args):
            calls.append(kwargs["compile_stepper"])
            return step(*args)

        return observe

    monkeypatch.setattr(replicas_mod, "_make_batched_baoab_stepper", prepare)
    coords = np.zeros((2, 2, 3), dtype=np.float32)
    _simulate_batched_nvt(
        coords, coords, masses=np.ones(2, dtype=np.float32), cell=None, force_terms=(ZeroForce(),),
        constraints=None, steps=1, dt=0.001, sample_interval=1, diagnostic_interval=1,
        temperature=1.0, friction=0.1, seed=1, unit_system=MDUnitSystem(), selected_replica=0,
    )
    assert calls == [True]
