"""Deterministic CPU tests and opt-in Metal parity test for ensemble spectroscopy."""

from __future__ import annotations

import contextlib
import inspect
import math
import os
import re
import tracemalloc

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc.ensemble_spectroscopy as ensemble_mod
from mlx_atomistic import _admission
from mlx_atomistic.analysis import compute_dihedrals, compute_distances
from mlx_atomistic.qc.ensemble_spectroscopy import (
    ChromophoreModeSpec,
    EnsembleFrameExcitation,
    ReplicaTrajectorySlice,
    cluster_weighted_conformers,
    estimate_statistical_inefficiency,
    evaluate_batched_ensemble_spectrum,
    evaluate_ensemble_stokes_shift,
    measure_chromophore_modes,
    select_decorrelated_frames,
)
from mlx_atomistic.qc.photophysics import (
    EV_NM_PRODUCT,
    SIGMA_EV_CM2_PREFACTOR,
    broadened_spectrum,
)


def _generate_ar1(n_steps: int, phi: float, *, seed: int) -> np.ndarray:
    """Generate a stationary zero-mean AR(1) Gaussian trace deterministically."""

    rng = np.random.default_rng(seed)
    sigma_eps = math.sqrt(max(1e-12, 1.0 - phi * phi))
    noise = rng.normal(0.0, sigma_eps, size=n_steps)
    series = np.empty(n_steps, dtype=np.float64)
    series[0] = rng.normal(0.0, 1.0)
    for idx in range(1, n_steps):
        series[idx] = phi * series[idx - 1] + noise[idx]
    return series


def _rotation_matrix(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """Build a proper 3x3 SO(3) rotation matrix via Rodrigues' formula."""

    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    k_mat = np.array(
        [
            [0.0, -uz, uy],
            [uz, 0.0, -ux],
            [-uy, ux, 0.0],
        ],
        dtype=np.float64,
    )
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.eye(3, dtype=np.float64) + s * k_mat + (1.0 - c) * (k_mat @ k_mat)


def _make_phbi_bridge_frame(
    *,
    d_single_a: float,
    d_double_a: float,
    d_single_b: float,
    d_double_b: float,
    tau_i_deg: float,
    tau_p_deg: float,
    hbond_his_angstrom: float,
    hbond_wat_angstrom: float,
) -> np.ndarray:
    """Construct a synthetic 8-atom p-HBI-like conjugated bridge with pocket H-bond sites.

    Atom layout:
      0-1: single bond A (imidazolinone ring edge to bridge anchor)
      1-2: double bond A (bridge C=C bond)
      2-3: single bond B (bridge C-C bond to phenolate ring)
      3-4: double bond B (phenolate ring C=C edge)
      4-5: terminal phenolate C-O anchor
      6: pocket His147 donor heavy atom positioned at ``hbond_his_angstrom`` from atom 5
      7: pocket HOH434 water oxygen positioned at ``hbond_wat_angstrom`` from atom 5

    Torsion quadruplets:
      tau_I = (0, 1, 2, 3) set explicitly to ``tau_i_deg`` (IUPAC convention)
      tau_P = (1, 2, 3, 4) set explicitly to ``tau_p_deg`` (IUPAC convention)
    """

    def _place_dihedral_atom(
        p0: np.ndarray,
        p1: np.ndarray,
        p2: np.ndarray,
        bond_len: float,
        angle_deg: float,
        dihedral_deg: float,
    ) -> np.ndarray:
        """Place p3 at exact bond length, bond angle, and IUPAC dihedral (p0, p1, p2, p3)."""

        b1 = p1 - p0
        b2 = p2 - p1
        u_z = b2 / np.linalg.norm(b2)
        perp = -b1 - np.dot(-b1, u_z) * u_z
        u_x = perp / np.linalg.norm(perp)
        # Looking down p1 -> p2 (+u_z), clockwise from +u_x is +(u_z x u_x).
        u_y = np.cross(u_z, u_x)

        theta = math.radians(180.0 - angle_deg)
        phi = math.radians(dihedral_deg)
        direction = (
            math.cos(theta) * u_z
            + math.sin(theta) * (math.cos(phi) * u_x + math.sin(phi) * u_y)
        )
        return p2 + bond_len * direction

    p0 = np.array([0.0, d_single_a * math.sin(math.radians(120.0)), 0.0], dtype=np.float64)
    p1 = np.array([-d_single_a * math.cos(math.radians(120.0)), 0.0, 0.0], dtype=np.float64)
    p2 = p1 + np.array([d_double_a, 0.0, 0.0], dtype=np.float64)
    p3 = _place_dihedral_atom(p0, p1, p2, d_single_b, 120.0, tau_i_deg)
    p4 = _place_dihedral_atom(p1, p2, p3, d_double_b, 120.0, tau_p_deg)
    p5 = _place_dihedral_atom(p2, p3, p4, 1.32, 120.0, 180.0)
    p6 = p5 + np.array([hbond_his_angstrom, 0.0, 0.0], dtype=np.float64)
    p7 = p5 + np.array([0.0, hbond_wat_angstrom, 0.0], dtype=np.float64)
    return np.vstack([p0, p1, p2, p3, p4, p5, p6, p7])


def test_statistical_inefficiency_ar1_trend_and_edge_cases() -> None:
    """Verify Geyer/Chodera estimator on AR(1), white noise, constant, and short series."""

    assert estimate_statistical_inefficiency([1.0]) == 1.0
    assert estimate_statistical_inefficiency([1.0, 2.0]) == 1.0
    assert estimate_statistical_inefficiency([1.0, 2.0, 3.0]) == 1.0
    assert estimate_statistical_inefficiency(np.full(128, 3.14159)) == 1.0
    assert estimate_statistical_inefficiency([(-1.0) ** k for k in range(64)]) == 1.0

    g_uncorr = estimate_statistical_inefficiency(_generate_ar1(2000, 0.0, seed=101))
    g_mid = estimate_statistical_inefficiency(_generate_ar1(2000, 0.5, seed=202))
    ar1_corr = _generate_ar1(2000, 0.8, seed=303)
    g_corr = estimate_statistical_inefficiency(ar1_corr)

    assert 1.0 <= g_uncorr < 1.5
    assert g_uncorr < g_mid < g_corr
    assert g_corr > 4.0
    # Analytic AR(1) limit: (1 + 0.8) / (1 - 0.8) = 9.0.
    assert abs(g_corr - 9.0) < 3.0

    # Rescaling prevents float64 underflow/overflow at extreme observable scales.
    assert estimate_statistical_inefficiency(ar1_corr * 1e-200) == pytest.approx(
        g_corr, rel=1e-12
    )
    assert estimate_statistical_inefficiency(ar1_corr * 1e200) == pytest.approx(
        g_corr, rel=1e-12
    )


def _direct_monotone_inefficiency(series: np.ndarray) -> float:
    """Sum the initial positive monotone sequence of pair averages one lag at a time."""

    n = len(series)
    values = series - math.fsum(series) / n
    variance = math.fsum(values * values) / n
    lowest, total = 1.0, 0.0
    for lag in range(1, n):
        average = math.fsum(values[lag:] * values[:-lag]) / (n - lag) / variance
        if average <= 0.0:
            break
        lowest = min(lowest, average)
        total += (1.0 - lag / n) * lowest
    return min(float(n), max(1.0, 1.0 + 2.0 * total))


def test_statistical_inefficiency_ignores_offset_and_survives_extremes() -> None:
    """Compare with direct pair averages at exact offsets and at both ends of float64."""

    blocks = np.repeat(np.tile([-1.0, 1.0], 8), 40) * 2.0**-12
    walk = np.cumsum([3, 1, -2, 4, 1, 1, -5, 2, -1, -4, 2, 2, 1, -3, 5, 1, -2]) * 2.0**-10
    assert _direct_monotone_inefficiency(blocks) == pytest.approx(20.65625, rel=1e-12)
    for series in (blocks, walk, walk[:9]):
        expected = _direct_monotone_inefficiency(series)
        found = estimate_statistical_inefficiency(series)
        assert found == pytest.approx(expected, rel=1e-12)
        assert estimate_statistical_inefficiency(series + 2.0**30) == found
        # The last two span float64, so that neither their range nor their sum is finite.
        unit = 2.0 * (series - np.min(series)) / np.ptp(series) - 1.0
        with np.errstate(all="raise"):
            for changed in (-series, 2.0**-1000 * series, 1.7e308 * unit, -1.7e308 * unit):
                assert estimate_statistical_inefficiency(changed) == pytest.approx(
                    expected, rel=1e-12
                )


def test_frame_selection_requests_the_longest_transform_once(monkeypatch) -> None:
    """Admit one workspace for all replicas before any transform."""

    replicas = [
        ReplicaTrajectorySlice(f"r{count}", np.zeros((count, 1, 3)), np.sin(np.arange(count)))
        for count in (8, 33, 16)
    ]
    requests: list[int] = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    ensemble = select_decorrelated_frames(replicas)
    estimate_statistical_inefficiency(replicas[1].observable_trace)
    assert len(requests) == 2
    assert requests[0] == requests[1]
    assert [info.statistical_inefficiency for info in ensemble.replica_stats] == [
        estimate_statistical_inefficiency(replica.observable_trace) for replica in replicas
    ]

    def refuse(*, additional_bytes: int) -> None:
        raise MemoryError("refused")

    monkeypatch.setattr(_admission, "admit", refuse)
    monkeypatch.setattr(np.fft, "rfft", lambda *_, **__: pytest.fail("a transform was started"))
    for call in (
        lambda: select_decorrelated_frames(replicas),
        lambda: estimate_statistical_inefficiency(range(8)),
    ):
        with pytest.raises(MemoryError, match="refused"):
            call()


def test_multi_replica_decorrelation_burn_in_boundaries_and_weights() -> None:
    """Verify per-replica burn-in, no cross-replica striding, and weight preservation."""

    rng = np.random.default_rng(7)
    n_atoms = 4
    lengths = (400, 350, 300)
    phis = (0.8, 0.8, 0.0)
    replicas: list[ReplicaTrajectorySlice] = []

    for rep_idx, (n_frames, phi) in enumerate(zip(lengths, phis, strict=True)):
        obs = _generate_ar1(n_frames, phi, seed=1000 + rep_idx)
        # Add an un-equilibrated ramp inside the first 20% burn-in window.
        n_ramp = int(math.floor(0.2 * n_frames))
        obs[:n_ramp] += np.linspace(50.0, 5.0, n_ramp)
        pos = rng.normal(size=(n_frames, n_atoms, 3)) + float(rep_idx) * 10.0
        weights = np.linspace(0.5, 2.5, n_frames, dtype=np.float64) * (rep_idx + 1.0)
        replicas.append(
            ReplicaTrajectorySlice(
                replica_id=f"rep_{rep_idx}",
                positions_angstrom=pos,
                observable_trace=obs,
                weights=weights,
            )
        )

    ens = select_decorrelated_frames(replicas, burn_in_fraction=0.2, min_stride=2)

    assert ens.n_replicas == 3
    assert ens.n_atoms == n_atoms
    assert ens.positions_angstrom.flags.writeable is False
    assert ens.weights.flags.writeable is False
    assert ens.normalized_weights.flags.writeable is False
    assert math.fsum(ens.normalized_weights) == pytest.approx(1.0, rel=1e-14, abs=1e-15)

    # Correlated replicas have g > 4.0 and uncorrelated replica has g ~ 1.0.
    assert ens.replica_stats[0].statistical_inefficiency > 4.0
    assert ens.replica_stats[1].statistical_inefficiency > 4.0
    assert ens.replica_stats[2].statistical_inefficiency < 1.5
    assert ens.replica_stats[2].stride == 2

    # Check exact per-replica burn-in, striding, provenance, and preserved raw weights.
    offset = 0
    for rep, stat in zip(replicas, ens.replica_stats, strict=True):
        expected_burn = int(math.floor(0.2 * rep.n_frames))
        assert stat.burn_in_frames == expected_burn
        assert stat.n_equilibrated_frames == rep.n_frames - expected_burn
        expected_stride = max(2, int(math.ceil(stat.statistical_inefficiency)))
        assert stat.stride == expected_stride
        expected_indices = tuple(range(expected_burn, rep.n_frames, expected_stride))
        assert stat.selected_frame_indices == expected_indices
        assert stat.effective_sample_size == pytest.approx(
            stat.n_equilibrated_frames / stat.statistical_inefficiency,
            rel=1e-14,
        )

        sl = slice(offset, offset + stat.n_selected_frames)
        assert ens.replica_ids[sl] == (rep.replica_id,) * stat.n_selected_frames
        np.testing.assert_array_equal(
            ens.source_frame_indices[sl],
            np.asarray(expected_indices, dtype=np.int64),
        )
        np.testing.assert_array_equal(
            ens.positions_angstrom[sl],
            rep.positions_angstrom[list(expected_indices)],
        )
        assert rep.weights is not None
        np.testing.assert_array_equal(
            ens.weights[sl],
            rep.weights[list(expected_indices)],
        )
        offset += stat.n_selected_frames

    assert offset == ens.n_frames
    assert ens.total_effective_sample_size == pytest.approx(
        sum(s.effective_sample_size for s in ens.replica_stats),
        rel=1e-14,
    )

    # Default weights=None assigns exact unit raw weights per selected frame.
    unweighted = [
        ReplicaTrajectorySlice("u0", replicas[0].positions_angstrom, replicas[0].observable_trace),
        ReplicaTrajectorySlice("u1", replicas[1].positions_angstrom, replicas[1].observable_trace),
    ]
    ens_unweighted = select_decorrelated_frames(unweighted, burn_in_fraction=0.1, min_stride=1)
    np.testing.assert_array_equal(ens_unweighted.weights, np.ones(ens_unweighted.n_frames))
    assert math.fsum(ens_unweighted.normalized_weights) == pytest.approx(1.0, rel=1e-14)


def test_weighted_kabsch_medoid_clustering_conservation_and_rigid_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact Boltzmann weight conservation, determinism, and SO(3) invariance."""

    rng = np.random.default_rng(42)

    # Three well-separated 6-atom conformer prototypes (including planar geometry).
    proto_a = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [2.1, 1.2, 0.0],
            [3.5, 1.2, 0.0],
            [4.2, 0.0, 0.0],
            [5.5, 0.1, 0.0],
        ],
        dtype=np.float64,
    )
    proto_b = proto_a.copy()
    proto_b[3:, 2] += np.array([1.6, 2.2, 2.6])
    proto_c = proto_a.copy()
    proto_c[2:, 1] -= np.array([1.5, 2.4, 1.8, 2.6])
    proto_c[4:, 2] -= np.array([1.4, 2.0])

    frames: list[np.ndarray] = []
    weights: list[float] = []
    expected_group_weights = [0.0, 0.0, 0.0]

    for grp_idx, (proto, count, w_scale) in enumerate(
        ((proto_a, 10, 3.0), (proto_b, 8, 1.2), (proto_c, 6, 0.4))
    ):
        for k in range(count):
            jitter = rng.normal(0.0, 0.04, size=proto.shape) if k > 0 else np.zeros_like(proto)
            frame = proto + jitter
            w = w_scale * (1.0 + 0.15 * float(k))
            frames.append(frame)
            weights.append(w)
            expected_group_weights[grp_idx] += w

    pos_raw = np.stack(frames, axis=0)
    w_arr = np.asarray(weights, dtype=np.float64)

    res_1 = cluster_weighted_conformers(pos_raw, w_arr, n_clusters=3)
    res_2 = cluster_weighted_conformers(pos_raw, w_arr, n_clusters=3)
    assert res_1 == res_2
    assert res_1.converged is True

    # Exact Boltzmann weight conservation (< 1e-14 relative).
    total_w = math.fsum(w_arr)
    cluster_w_sum = math.fsum(res_1.cluster_weights)
    assert abs(cluster_w_sum - total_w) <= 1e-14 * total_w
    assert abs(math.fsum(res_1.normalized_cluster_weights) - 1.0) <= 1e-14

    # Clusters sorted by descending Boltzmann weight match the three synthetic basins.
    np.testing.assert_allclose(
        res_1.cluster_weights,
        sorted(expected_group_weights, reverse=True),
        rtol=1e-14,
        atol=1e-14,
    )
    assert np.all(res_1.within_cluster_rmsd_angstrom < 0.1)

    # Apply independent random proper 3D rotations and translations to every frame.
    pos_rigid = np.empty_like(pos_raw)
    for idx in range(pos_raw.shape[0]):
        axis = rng.normal(size=3)
        angle = float(rng.uniform(-math.pi, math.pi))
        rot = _rotation_matrix((float(axis[0]), float(axis[1]), float(axis[2])), angle)
        shift = rng.uniform(-50.0, 50.0, size=3)
        pos_rigid[idx] = pos_raw[idx] @ rot.T + shift[None, :]

    res_rigid = cluster_weighted_conformers(pos_rigid, w_arr, n_clusters=3)
    np.testing.assert_array_equal(res_rigid.medoid_frame_indices, res_1.medoid_frame_indices)
    np.testing.assert_array_equal(res_rigid.cluster_assignments, res_1.cluster_assignments)
    np.testing.assert_allclose(res_rigid.cluster_weights, res_1.cluster_weights, rtol=1e-14)
    np.testing.assert_allclose(
        res_rigid.within_cluster_rmsd_angstrom,
        res_1.within_cluster_rmsd_angstrom,
        rtol=1e-12,
        atol=1e-13,
    )

    # Force bounded-scratch streaming path (no N x N pairwise cache) and verify exact parity.
    monkeypatch.setattr(ensemble_mod, "_PAIRWISE_RMSD_SCRATCH_CAP_BYTES", 512)
    res_stream = cluster_weighted_conformers(pos_rigid, w_arr, n_clusters=3)
    np.testing.assert_array_equal(res_stream.medoid_frame_indices, res_1.medoid_frame_indices)
    np.testing.assert_array_equal(res_stream.cluster_assignments, res_1.cluster_assignments)
    np.testing.assert_allclose(res_stream.cluster_weights, res_1.cluster_weights, rtol=1e-14)

    # Boundary cluster counts: n_clusters == 1 and n_clusters == n_frames.
    res_one = cluster_weighted_conformers(pos_raw, w_arr, n_clusters=1)
    assert res_one.medoid_frame_indices.shape == (1,)
    assert res_one.cluster_weights[0] == pytest.approx(total_w, rel=1e-14)

    res_all = cluster_weighted_conformers(pos_raw, w_arr, n_clusters=pos_raw.shape[0])
    assert res_all.converged is True
    assert np.all(res_all.within_cluster_rmsd_angstrom == 0.0)
    assert math.fsum(res_all.cluster_weights) == pytest.approx(total_w, rel=1e-14)

    # Subset align_atom_indices ignores large displacements on excluded atoms.
    pos_tail_perturbed = pos_raw.copy()
    pos_tail_perturbed[:, 5, :] += rng.uniform(-25.0, 25.0, size=(pos_raw.shape[0], 3))
    res_core_ref = cluster_weighted_conformers(
        pos_raw, w_arr, n_clusters=3, align_atom_indices=(0, 1, 2, 3, 4)
    )
    res_core_pert = cluster_weighted_conformers(
        pos_tail_perturbed, w_arr, n_clusters=3, align_atom_indices=(0, 1, 2, 3, 4)
    )
    np.testing.assert_array_equal(
        res_core_pert.medoid_frame_indices, res_core_ref.medoid_frame_indices
    )
    np.testing.assert_array_equal(
        res_core_pert.cluster_assignments, res_core_ref.cluster_assignments
    )
    np.testing.assert_allclose(
        res_core_pert.cluster_weights, res_core_ref.cluster_weights, rtol=1e-14
    )

    # Kabsch alignment rejects improper reflections (det < 0): chiral enantiomers stay distinct.
    chiral_tet = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.6, 0.0, 0.0],
            [0.3, 2.1, 0.0],
            [0.4, 0.5, 2.7],
        ],
        dtype=np.float64,
    )
    chiral_mirror = chiral_tet * np.array([1.0, 1.0, -1.0], dtype=np.float64)
    rot_proper = _rotation_matrix((1.0, 2.0, -1.0), 1.1)
    chiral_rotated = chiral_tet @ rot_proper.T + np.array([3.0, -4.0, 5.0])

    res_proper = cluster_weighted_conformers(
        np.stack([chiral_tet, chiral_rotated], axis=0),
        [1.0, 1.0],
        n_clusters=1,
    )
    assert res_proper.within_cluster_rmsd_angstrom[0] < 1e-13

    res_mirror = cluster_weighted_conformers(
        np.stack([chiral_tet, chiral_mirror], axis=0),
        [1.0, 1.0],
        n_clusters=1,
    )
    assert res_mirror.within_cluster_rmsd_angstrom[0] > 0.3
    assert float(np.max(res_mirror.frame_to_medoid_rmsd_angstrom)) > 0.5


def test_cluster_streaming_assignment_stays_within_scratch_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify streaming assignment stays within cap when n_frames * k_clusters exceeds it."""

    rng = np.random.default_rng(77)
    n_frames = 240
    n_clusters = 96
    cap_bytes = 96 << 10
    assert 8 * n_frames * n_clusters > int(1.8 * cap_bytes)

    pos = rng.normal(0.0, 1.0, size=(n_frames, 3, 3))
    weights = rng.uniform(0.5, 1.5, size=n_frames)
    monkeypatch.setattr(ensemble_mod, "_PAIRWISE_RMSD_SCRATCH_CAP_BYTES", cap_bytes)

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        res = cluster_weighted_conformers(pos, weights, n_clusters=n_clusters, max_iter=1)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert res.medoid_frame_indices.shape == (n_clusters,)
    assert abs(math.fsum(res.cluster_weights) - math.fsum(weights)) <= 1e-14 * math.fsum(weights)
    assert peak_bytes <= cap_bytes


def test_chromophore_bla_circular_torsion_mean_and_hbonds() -> None:
    """Verify BLA shift, +-180 deg circular torsion mean, and pocket H-bond tracking."""

    spec = ChromophoreModeSpec(
        single_bond_pairs=((0, 1), (2, 3)),
        double_bond_pairs=((1, 2), (3, 4)),
        torsion_quadruplets=((0, 1, 2, 3), (1, 2, 3, 4)),
        hbond_donor_acceptor_pairs=((6, 5), (7, 5)),
    )

    # Localized S0-like frame: d_single = 1.44 A, d_double = 1.38 A -> BLA = +0.06 A.
    frame_localized = _make_phbi_bridge_frame(
        d_single_a=1.44,
        d_double_a=1.38,
        d_single_b=1.44,
        d_double_b=1.38,
        tau_i_deg=179.0,
        tau_p_deg=178.0,
        hbond_his_angstrom=2.75,
        hbond_wat_angstrom=2.90,
    )
    # Delocalized S1-like frame: d_single = 1.41 A, d_double = 1.40 A -> BLA = +0.01 A,
    # and torsions straddling the +-180 deg branch cut at -179.0 and -178.0 deg.
    frame_delocalized = _make_phbi_bridge_frame(
        d_single_a=1.41,
        d_double_a=1.40,
        d_single_b=1.41,
        d_double_b=1.40,
        tau_i_deg=-179.0,
        tau_p_deg=-178.0,
        hbond_his_angstrom=2.85,
        hbond_wat_angstrom=3.10,
    )

    # Single-frame API check.
    single_summary = measure_chromophore_modes(frame_localized, spec)
    assert single_summary.n_frames == 1
    assert single_summary.mean_bla_angstrom == pytest.approx(0.06, abs=1e-12)
    assert single_summary.std_bla_angstrom == pytest.approx(0.0, abs=1e-14)
    np.testing.assert_allclose(single_summary.torsions_deg[0], [179.0, 178.0], atol=1e-11)
    np.testing.assert_allclose(
        single_summary.mean_hbond_distances_angstrom, [2.75, 2.90], atol=1e-12
    )

    # Ensemble circular mean across +179/-179 and +178/-178 must yield +180 deg, NOT 0 deg.
    pair_coords = np.stack([frame_localized, frame_delocalized], axis=0)
    ens_summary = measure_chromophore_modes(pair_coords, spec)
    assert ens_summary.n_frames == 2
    np.testing.assert_allclose(
        ens_summary.torsions_deg,
        compute_dihedrals(pair_coords, spec.torsion_quadruplets, degrees=True),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ens_summary.hbond_distances_angstrom,
        compute_distances(pair_coords, spec.hbond_donor_acceptor_pairs),
        atol=1e-12,
    )
    np.testing.assert_allclose(ens_summary.bla_angstrom, [0.06, 0.01], atol=1e-12)
    assert ens_summary.mean_bla_angstrom == pytest.approx(0.035, abs=1e-12)
    assert ens_summary.std_bla_angstrom == pytest.approx(0.025, abs=1e-12)
    np.testing.assert_allclose(
        ens_summary.torsions_deg,
        [[179.0, 178.0], [-179.0, -178.0]],
        atol=1e-11,
    )
    np.testing.assert_allclose(
        np.abs(ens_summary.circular_mean_torsions_deg),
        [180.0, 180.0],
        atol=1e-11,
    )
    np.testing.assert_allclose(
        ens_summary.circular_mean_torsions_deg,
        [180.0, 180.0],
        atol=1e-11,
    )
    assert ens_summary.circular_resultant_length[0] == pytest.approx(
        math.cos(math.radians(1.0)), rel=1e-12
    )
    assert ens_summary.circular_resultant_length[1] == pytest.approx(
        math.cos(math.radians(2.0)), rel=1e-12
    )
    np.testing.assert_allclose(
        ens_summary.mean_hbond_distances_angstrom, [2.80, 3.00], atol=1e-12
    )

    # Weighted circular mean leans toward the higher-weight conformer without crossing zero.
    weighted_summary = measure_chromophore_modes(pair_coords, spec, weights=[3.0, 1.0])
    assert weighted_summary.mean_bla_angstrom == pytest.approx(
        0.75 * 0.06 + 0.25 * 0.01, abs=1e-12
    )
    assert weighted_summary.circular_mean_torsions_deg[0] == pytest.approx(179.5, abs=1e-3)
    assert weighted_summary.circular_mean_torsions_deg[1] == pytest.approx(179.0, abs=1e-3)

    # Optional empty torsions and H-bonds work cleanly.
    bla_only_spec = ChromophoreModeSpec(
        single_bond_pairs=((0, 1), (2, 3)),
        double_bond_pairs=((1, 2), (3, 4)),
    )
    bla_only = measure_chromophore_modes(pair_coords, bla_only_spec)
    assert bla_only.torsions_deg.shape == (2, 0)
    assert bla_only.circular_mean_torsions_deg.shape == (0,)
    assert bla_only.hbond_distances_angstrom.shape == (2, 0)

    # Antipodal and 3-fold symmetric zero-resultant torsion ensembles yield exact R == 0 and 0 deg.
    zero_spec = ChromophoreModeSpec(
        single_bond_pairs=((0, 1), (2, 3)),
        double_bond_pairs=((1, 2), (3, 4)),
        torsion_quadruplets=((0, 1, 2, 3),),
    )
    for symmetric_angles in ((0.0, 180.0), (45.0, -135.0), (10.0, 130.0, -110.0)):
        sym_frames = np.stack(
            [
                _make_phbi_bridge_frame(
                    d_single_a=1.42,
                    d_double_a=1.39,
                    d_single_b=1.42,
                    d_double_b=1.39,
                    tau_i_deg=ang,
                    tau_p_deg=180.0,
                    hbond_his_angstrom=2.8,
                    hbond_wat_angstrom=2.9,
                )
                for ang in symmetric_angles
            ],
            axis=0,
        )
        sym_summary = measure_chromophore_modes(sym_frames, zero_spec)
        assert sym_summary.circular_resultant_length[0] == 0.0
        assert sym_summary.circular_mean_torsions_deg[0] == 0.0


_TORSION_SPEC = ChromophoreModeSpec(((0, 1),), ((1, 2),), ((0, 1, 2, 3),))
_BENT = np.array([[0.2, 1.0, 0.0], [0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [1.7, -0.5, 0.9]])


@pytest.mark.parametrize("turned", [False, True], ids=["axis", "rotated"])
@pytest.mark.parametrize(
    ("atom", "place", "reason"),
    [
        (0, [-1.2, 0.0, 0.0], "collinear bond vectors"),
        (3, [2.6, 0.0, 0.0], "collinear bond vectors"),
        (0, [0.6, 0.0, 0.0], "collinear bond vectors"),
        (0, [0.0, 0.0, 0.0], "a zero-length bond"),
        (3, [1.4, 0.0, 0.0], "a zero-length bond"),
    ],
    ids=["first-line", "last-line", "folded-line", "first-bond", "last-bond"],
)
def test_undefined_chromophore_torsions_name_the_frame(turned, atom, place, reason) -> None:
    """A straight or collapsed torsion has no angle, whatever its orientation."""

    bad = _BENT.copy()
    bad[atom] = place
    frames = np.stack([_BENT, bad, _BENT])
    if turned:
        frames = frames @ _rotation_matrix((0.3, -1.1, 0.7), 0.9).T
    with pytest.raises(ValueError, match=rf"frame 1, index 0 \(atoms \(0, 1, 2, 3\)\).*{reason}"):
        measure_chromophore_modes(frames, _TORSION_SPEC)
    with pytest.raises(ValueError, match=reason):
        measure_chromophore_modes(frames[1], _TORSION_SPEC)


def _turned_torsion(rng, bend: float, origin: float) -> np.ndarray:
    """Return a randomly turned and shifted torsion whose first angle is off by ``bend``."""

    points = np.array([[-1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [1.7, -0.5, 0.9]])
    points[0] = [-1.2 * math.cos(bend), 1.2 * math.sin(bend), 0.0]
    turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return points @ turn.T + origin * rng.uniform(-1.0, 1.0, size=3)


@pytest.mark.parametrize("origin", [0.0, 20.0, 300.0])
def test_float32_straight_torsions_are_refused_at_their_own_precision(origin) -> None:
    """Rounding bends a stored straight line, by more when it lies far from the origin."""

    rng = np.random.default_rng(41)
    hidden = 0
    for _ in range(60):
        exact = _turned_torsion(rng, 0.0, origin)
        stored = exact.astype(np.float32)
        for frame in (stored, stored.astype(np.float64), mx.array(stored)):
            with pytest.raises(ValueError, match="collinear bond vectors"):
                measure_chromophore_modes(frame, _TORSION_SPEC)
        with contextlib.suppress(ValueError):
            compute_dihedrals(stored, _TORSION_SPEC.torsion_quadruplets)
            hidden += 1

        # Four times the largest possible rounding is resolved, in both precisions.
        norms = np.linalg.norm(exact, axis=1)
        blur = 2.0**-24 * ((norms[0] + norms[1]) / 1.2 + (norms[1] + norms[2]) / 1.4)
        near = _turned_torsion(rng, 0.0, 0.0)
        near[0] += 4.0 * 1.2 * max(blur, 1e-6) * _perpendicular(near[1] - near[0])
        near = (near + exact[1] - near[1]).astype(np.float32)
        got = measure_chromophore_modes(near, _TORSION_SPEC).torsions_deg[0]
        np.testing.assert_array_equal(
            got, compute_dihedrals(near, _TORSION_SPEC.torsion_quadruplets, degrees=True)
        )
    assert hidden > 40


def _perpendicular(vector: np.ndarray) -> np.ndarray:
    axis = np.eye(3)[int(np.argmin(np.abs(vector)))]
    normal = np.cross(vector, axis)
    return normal / np.linalg.norm(normal)


def test_float32_limit_leaves_float64_and_other_torsions_alone(monkeypatch) -> None:
    rng = np.random.default_rng(43)
    # The same small bend is resolved in float64 and lost in float32.
    fine = _turned_torsion(rng, 1e-9, 20.0)
    assert measure_chromophore_modes(fine, _TORSION_SPEC).n_frames == 1
    with pytest.raises(ValueError, match="float32 coordinates cannot be told"):
        measure_chromophore_modes(fine.astype(np.float32), _TORSION_SPEC)

    # Blocks of one torsion find the right frame and quadruplet among regular ones.
    regular = _turned_torsion(rng, 0.7, 5.0)
    frames = np.repeat(np.concatenate([regular, regular + 3.0])[None], 5, axis=0)
    spec = ChromophoreModeSpec(((0, 1),), ((1, 2),), ((0, 1, 2, 3), (4, 5, 6, 7)))
    frames = frames.astype(np.float32)
    monkeypatch.setattr(ensemble_mod, "_TORSION_CHECK_ROWS", 1)
    np.testing.assert_array_equal(
        measure_chromophore_modes(frames, spec).torsions_deg,
        compute_dihedrals(frames, spec.torsion_quadruplets, degrees=True),
    )
    frames[3, 4:] = _turned_torsion(rng, 0.0, 20.0)
    message = r"frame 3, index 1 \(atoms \(4, 5, 6, 7\)\) is undefined because its float32"
    with pytest.raises(ValueError, match=message):
        measure_chromophore_modes(frames, spec)


def test_real_zero_and_half_turn_torsions_are_kept() -> None:
    """Planar torsions are valid. A half turn is +180 degrees for both signs of zero."""

    angles = np.array([0.0, 180.0, -180.0, 90.0, -90.0, 179.5, -179.5])
    frames = np.repeat(_BENT[None], angles.size, axis=0)
    turn = np.radians(angles)
    frames[:, 0] = [0.2, 1.0, 0.0]
    frames[:, 3] = np.stack([np.full(angles.size, 1.7), np.cos(turn), np.sin(turn)], axis=1)
    # Exact planar coordinates, with a negative zero in the third frame.
    frames[:3, 3, 1:] = [[1.0, 0.0], [-1.0, 0.0], [-1.0, -0.0]]
    summary = measure_chromophore_modes(frames, _TORSION_SPEC)
    got = summary.torsions_deg[:, 0]
    assert got[0] == 0.0 and not np.signbit(got[0])
    assert got[1] == got[2] == 180.0
    np.testing.assert_allclose(np.abs(got[3:]), np.abs(angles[3:]), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(np.sign(got[3::2]), -np.sign(got[4::2]))
    single = measure_chromophore_modes(frames[0], _TORSION_SPEC)
    assert single.circular_mean_torsions_deg[0] == 0.0
    assert single.circular_resultant_length[0] == 1.0


def test_chromophore_torsions_use_bounded_admitted_memory(monkeypatch) -> None:
    """Long ensembles stream through the shared geometry blocks."""

    frames = np.repeat(_BENT[None], 40_000, axis=0)
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        summary = measure_chromophore_modes(frames, _TORSION_SPEC)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    # One float64 copy of the positions, ten numbers per frame and two scratch blocks.
    assert peak < frames.nbytes + 80 * len(frames) + (4 << 20)
    np.testing.assert_array_equal(summary.torsions_deg, summary.torsions_deg[0, 0])

    def refuse(**kwargs):
        raise MemoryError("refused")

    monkeypatch.setattr(_admission, "admit", refuse)
    with pytest.raises(MemoryError, match="refused"):
        measure_chromophore_modes(frames[:2], _TORSION_SPEC)


def test_batched_ensemble_spectrum_cpu_parity_chunking_and_sum_rule() -> None:
    """Verify batched CPU spectrum matches frame-by-frame broadened_spectrum to < 1e-12."""

    rng = np.random.default_rng(2026)
    frames: list[EnsembleFrameExcitation] = []
    for idx in range(24):
        n_roots = 3 if idx % 2 == 0 else 4
        energies = np.sort(rng.uniform(2.15, 3.35, size=n_roots))
        osc = rng.uniform(0.05, 0.95, size=n_roots)
        weight = float(rng.uniform(0.25, 3.5))
        frames.append(
            EnsembleFrameExcitation(
                frame_id=f"f_{idx:03d}",
                replica_id=f"rep_{idx % 3}",
                energies_ev=energies,
                oscillator_strengths=osc,
                weight=weight,
                tracked_bright_root=0,
            )
        )

    wavelengths_nm = np.linspace(340.0, 660.0, 320, dtype=np.float64)
    total_w = math.fsum(f.weight for f in frames)

    for lineshape in ("gaussian", "lorentzian"):
        for local_field in ("strickler_berg", "none", "lorentz"):
            batched = evaluate_batched_ensemble_spectrum(
                frames,
                wavelengths_nm,
                fwhm_ev=0.22,
                lineshape=lineshape,
                refractive_index=1.333,
                local_field=local_field,
                backend="cpu",
            )
            assert batched.backend_used == "cpu"
            assert batched.n_frames == len(frames)
            assert batched.total_weight == pytest.approx(total_w, rel=1e-14)

            ref_sigma = np.zeros_like(wavelengths_nm)
            ref_eps = np.zeros_like(wavelengths_nm)
            for frame in frames:
                single = broadened_spectrum(
                    frame.energies_ev,
                    frame.oscillator_strengths,
                    wavelengths_nm,
                    fwhm_ev=0.22,
                    lineshape=lineshape,
                    refractive_index=1.333,
                    local_field=local_field,
                )
                w_norm = frame.weight / total_w
                ref_sigma += w_norm * single.cross_section_cm2
                ref_eps += w_norm * single.molar_extinction

            np.testing.assert_allclose(batched.cross_section_cm2, ref_sigma, rtol=1e-12, atol=0.0)
            np.testing.assert_allclose(batched.molar_extinction, ref_eps, rtol=1e-12, atol=0.0)

            # Forced small tile cap must produce identical results across multiple chunks.
            chunked = evaluate_batched_ensemble_spectrum(
                frames,
                wavelengths_nm,
                fwhm_ev=0.22,
                lineshape=lineshape,
                refractive_index=1.333,
                local_field=local_field,
                backend="cpu",
                max_chunk_bytes=8192,
            )
            assert chunked.n_chunks > 1
            np.testing.assert_allclose(
                chunked.cross_section_cm2,
                batched.cross_section_cm2,
                rtol=1e-13,
                atol=0.0,
            )

    # Exact oscillator-strength sum rule in energy space (Gaussian on wide energy grid).
    e_dense = np.linspace(0.5, 6.0, 4000, dtype=np.float64)
    wl_dense = EV_NM_PRODUCT / e_dense
    wide = evaluate_batched_ensemble_spectrum(
        frames,
        wl_dense,
        fwhm_ev=0.25,
        lineshape="gaussian",
        refractive_index=1.333,
        local_field="strickler_berg",
        backend="cpu",
    )
    integrated = float(np.trapezoid(wide.cross_section_cm2, wide.energies_ev))
    expected_integral = SIGMA_EV_CM2_PREFACTOR * wide.weighted_oscillator_strength_sum
    assert integrated == pytest.approx(expected_integral, rel=1e-6)
    spec_view = wide.to_spectrum_result()
    np.testing.assert_array_equal(spec_view.cross_section_cm2, wide.cross_section_cm2)

    # Zero-oscillator-strength ensemble yields exact zero spectrum and nan peak.
    dark_frame = EnsembleFrameExcitation(
        frame_id="dark_0",
        replica_id="rep_0",
        energies_ev=np.array([2.4]),
        oscillator_strengths=np.array([0.0]),
    )
    dark_spec = evaluate_batched_ensemble_spectrum([dark_frame], wavelengths_nm)
    np.testing.assert_array_equal(dark_spec.cross_section_cm2, np.zeros_like(wavelengths_nm))
    assert math.isnan(dark_spec.peak_wavelength_nm)
    assert math.isnan(dark_spec.peak_energy_ev)


def test_batched_spectrum_cpu_tile_scratch_bounded_by_max_chunk_bytes() -> None:
    """Verify in-place CPU spectral tiling stays strictly within max_chunk_bytes."""

    rng = np.random.default_rng(515)
    n_grid = 512
    n_sticks = 10_000
    cap_bytes = 16 << 20
    # Unchunked float64 (512 x 10_000) matrix alone would require ~39 MiB.
    assert 8 * n_grid * n_sticks > 2 * cap_bytes

    e_grid = np.linspace(1.5, 4.0, n_grid, dtype=np.float64)
    e_sticks = rng.uniform(2.0, 3.2, size=n_sticks)
    f_sticks = rng.uniform(1e-4, 1e-3, size=n_sticks)

    for lineshape in ("gaussian", "lorentzian"):
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            sigma, n_chunks = ensemble_mod._evaluate_spectrum_cpu(
                e_grid,
                e_sticks,
                f_sticks,
                fwhm_ev=0.25,
                lineshape=lineshape,
                scale=SIGMA_EV_CM2_PREFACTOR,
                max_chunk_bytes=cap_bytes,
            )
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert n_chunks > 1
        assert np.all(np.isfinite(sigma))
        assert peak_bytes <= cap_bytes


def test_paired_stokes_shift_gate_and_replica_standard_errors() -> None:
    """Verify nominal 515 -> 528 nm Stokes shift, replica SE, and < 15 meV geometry gate."""

    e_abs_nominal = EV_NM_PRODUCT / 515.0
    e_em_nominal = EV_NM_PRODUCT / 528.0
    nominal_stokes_mev = (e_abs_nominal - e_em_nominal) * 1000.0
    assert nominal_stokes_mev == pytest.approx(59.2746, abs=1e-3)

    # Three independent replicas with known replica means: [-4, 0, +4] meV around nominal.
    rep_offsets_ev = (-0.004, 0.0, 0.004)
    ground_frames: list[EnsembleFrameExcitation] = []
    emit_primary: list[EnsembleFrameExcitation] = []
    emit_alt_pass: list[EnsembleFrameExcitation] = []
    emit_alt_fail: list[EnsembleFrameExcitation] = []
    emit_alt_edge: list[EnsembleFrameExcitation] = []

    for r_idx, rep_off in enumerate(rep_offsets_ev):
        for f_idx, frame_jitter in enumerate((-0.002, 0.0, 0.002)):
            fid = f"r{r_idx}_f{f_idx}"
            rid = f"replica_{r_idx}"
            e_g = e_abs_nominal + rep_off + frame_jitter
            e_e = e_em_nominal + 0.5 * rep_off + frame_jitter
            # Put bright root at index 1 to exercise tracked_bright_root selection.
            ground_frames.append(
                EnsembleFrameExcitation(
                    frame_id=fid,
                    replica_id=rid,
                    energies_ev=np.array([e_g - 0.15, e_g, e_g + 0.45]),
                    oscillator_strengths=np.array([0.01, 0.85, 0.12]),
                    weight=1.0,
                    tracked_bright_root=1,
                )
            )
            emit_primary.append(
                EnsembleFrameExcitation(
                    frame_id=fid,
                    replica_id=rid,
                    energies_ev=np.array([e_e, e_e + 0.50]),
                    oscillator_strengths=np.array([0.82, 0.09]),
                    weight=1.0,
                    tracked_bright_root=0,
                )
            )
            emit_alt_pass.append(
                EnsembleFrameExcitation(
                    frame_id=fid,
                    replica_id=rid,
                    energies_ev=np.array([e_e - 0.0094, e_e + 0.49]),
                    oscillator_strengths=np.array([0.80, 0.09]),
                    weight=1.0,
                    tracked_bright_root=0,
                )
            )
            emit_alt_fail.append(
                EnsembleFrameExcitation(
                    frame_id=fid,
                    replica_id=rid,
                    energies_ev=np.array([e_e - 0.0210, e_e + 0.48]),
                    oscillator_strengths=np.array([0.80, 0.09]),
                    weight=1.0,
                    tracked_bright_root=0,
                )
            )
            emit_alt_edge.append(
                EnsembleFrameExcitation(
                    frame_id=fid,
                    replica_id=rid,
                    energies_ev=np.array([e_e - 0.0150, e_e + 0.48]),
                    oscillator_strengths=np.array([0.80, 0.09]),
                    weight=1.0,
                    tracked_bright_root=0,
                )
            )

    res_pass = evaluate_ensemble_stokes_shift(
        ground_frames,
        emit_primary,
        alternative_emitting_ensemble=emit_alt_pass,
        fwhm_ev=0.25,
        lineshape="gaussian",
        refractive_index=1.333,
        geometry_budget_mev=15.0,
        backend="cpu",
    )

    assert res_pass.mean_absorption_nm == pytest.approx(515.0, rel=1e-12)
    assert res_pass.mean_emission_nm == pytest.approx(528.0, rel=1e-12)
    assert res_pass.stokes_shift_mev == pytest.approx(nominal_stokes_mev, abs=1e-10)
    assert res_pass.n_ground_replicas == 3
    assert res_pass.n_emitting_replicas == 3

    # Exact equal-weight 3-replica block SE: sqrt(sum(dx^2) / (3 * 2)).
    expected_abs_se = math.sqrt((0.004**2 + 0.0 + 0.004**2) / 6.0)
    expected_em_se = math.sqrt((0.002**2 + 0.0 + 0.002**2) / 6.0)
    assert res_pass.absorption_se_ev == pytest.approx(expected_abs_se, rel=1e-13)
    assert res_pass.emission_se_ev == pytest.approx(expected_em_se, rel=1e-13)
    assert res_pass.stokes_shift_se_mev == pytest.approx(
        1000.0 * math.hypot(expected_abs_se, expected_em_se),
        rel=1e-13,
    )

    assert res_pass.paired_stokes_shift_delta_mev == pytest.approx(9.4, abs=1e-10)
    assert res_pass.passes_geometry_budget is True
    assert res_pass.alternative_emission_spectrum is not None
    assert res_pass.absorption_spectrum.peak_wavelength_nm == pytest.approx(515.0, abs=3.0)
    assert res_pass.emission_spectrum.peak_wavelength_nm == pytest.approx(528.0, abs=3.0)

    res_fail = evaluate_ensemble_stokes_shift(
        ground_frames,
        emit_primary,
        alternative_emitting_ensemble=emit_alt_fail,
        geometry_budget_mev=15.0,
        backend="cpu",
    )
    assert res_fail.paired_stokes_shift_delta_mev == pytest.approx(21.0, abs=1e-10)
    assert res_fail.passes_geometry_budget is False

    # Strict inequality: exact 15.0 meV boundary does not pass < 15.0 meV.
    res_edge = evaluate_ensemble_stokes_shift(
        ground_frames,
        emit_primary,
        alternative_emitting_ensemble=emit_alt_edge,
        geometry_budget_mev=15.0,
        backend="cpu",
    )
    assert res_edge.paired_stokes_shift_delta_mev == pytest.approx(15.0, abs=1e-10)
    assert res_edge.passes_geometry_budget is False

    # Single-replica ensemble reports None for replica standard errors.
    single_rep_ground = [f for f in ground_frames if f.replica_id == "replica_0"]
    single_rep_emit = [f for f in emit_primary if f.replica_id == "replica_0"]
    res_single = evaluate_ensemble_stokes_shift(single_rep_ground, single_rep_emit)
    assert res_single.n_ground_replicas == 1
    assert res_single.n_emitting_replicas == 1
    assert res_single.absorption_se_ev is None
    assert res_single.emission_se_ev is None
    assert res_single.stokes_shift_se_mev is None
    assert res_single.paired_stokes_shift_delta_mev is None
    assert res_single.passes_geometry_budget is None

    # Unequal replica weights produce exact Cochran reliability-weighted block SE.
    unequal_ground = [
        EnsembleFrameExcitation("g0", "r0", np.array([2.40]), np.array([0.8]), weight=3.0),
        EnsembleFrameExcitation("g1", "r1", np.array([2.44]), np.array([0.8]), weight=1.0),
    ]
    unequal_emit = [
        EnsembleFrameExcitation("e0", "r0", np.array([2.34]), np.array([0.8]), weight=2.0),
        EnsembleFrameExcitation("e1", "r1", np.array([2.36]), np.array([0.8]), weight=2.0),
    ]
    res_unequal = evaluate_ensemble_stokes_shift(unequal_ground, unequal_emit)
    p0, p1 = 0.75, 0.25
    mu_g = p0 * 2.40 + p1 * 2.44
    sum_p2 = p0 * p0 + p1 * p1
    expected_se_g = math.sqrt(
        (sum_p2 / (1.0 - sum_p2)) * (p0 * (2.40 - mu_g) ** 2 + p1 * (2.44 - mu_g) ** 2)
    )
    assert res_unequal.mean_absorption_ev == pytest.approx(mu_g, rel=1e-14)
    assert res_unequal.absorption_se_ev == pytest.approx(expected_se_g, rel=1e-14)
    assert res_unequal.emission_se_ev == pytest.approx(0.01, rel=1e-14)

    # Sub-0.1 eV transitions keep default wavelength grid strictly ascending and bracketing.
    low_e_ground = [
        EnsembleFrameExcitation("ir_g0", "r0", np.array([0.06]), np.array([0.5])),
    ]
    low_e_emit = [
        EnsembleFrameExcitation("ir_e0", "r0", np.array([0.04]), np.array([0.5])),
    ]
    res_low_e = evaluate_ensemble_stokes_shift(
        low_e_ground, low_e_emit, wavelength_grid_nm=None, fwhm_ev=0.25
    )
    wl_low = res_low_e.absorption_spectrum.wavelengths_nm
    assert bool(np.all(np.diff(wl_low) > 0.0))
    assert wl_low[0] < EV_NM_PRODUCT / 0.06 < EV_NM_PRODUCT / 0.04 < wl_low[-1]


def test_validation_contracts_and_no_raw_metal_matmul(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fail-closed validation and absence of raw mx.matmul in the module."""

    source_text = inspect.getsource(ensemble_mod)
    assert re.search(r"\bmx\.matmul\b", source_text) is None

    with pytest.raises(ValueError, match="nonempty"):
        estimate_statistical_inefficiency([])
    with pytest.raises(ValueError, match="finite"):
        estimate_statistical_inefficiency([1.0, float("nan"), 2.0, 3.0])

    pos = np.zeros((4, 3, 3), dtype=np.float64)
    obs = np.arange(4, dtype=np.float64)
    sl_a = ReplicaTrajectorySlice("r0", pos, obs)
    sl_dup = ReplicaTrajectorySlice("r0", pos, obs)
    with pytest.raises(ValueError, match="duplicate replica_id"):
        select_decorrelated_frames([sl_a, sl_dup])
    with pytest.raises(ValueError, match="burn_in_fraction"):
        select_decorrelated_frames([sl_a], burn_in_fraction=1.0)
    with pytest.raises(ValueError, match="real-valued"):
        select_decorrelated_frames([sl_a], burn_in_fraction=np.complex128(0.1 + 2j))  # type: ignore[arg-type]
    neg_zero_ens = select_decorrelated_frames([sl_a], burn_in_fraction=-0.0)
    assert neg_zero_ens.burn_in_fraction == 0.0
    assert math.copysign(1.0, neg_zero_ens.burn_in_fraction) == 1.0
    with pytest.raises(ValueError, match="min_stride"):
        select_decorrelated_frames([sl_a], min_stride=0)
    with pytest.raises(ValueError, match="strictly positive"):
        ReplicaTrajectorySlice("r1", pos, obs, weights=np.array([1.0, 0.0, 1.0, 1.0]))

    with pytest.raises(ValueError, match="n_clusters"):
        cluster_weighted_conformers(pos, np.ones(4), n_clusters=5)
    with pytest.raises(ValueError, match="duplicate"):
        cluster_weighted_conformers(pos, np.ones(4), n_clusters=2, align_atom_indices=[0, 0])

    with pytest.raises(ValueError, match="distinct"):
        ChromophoreModeSpec(single_bond_pairs=((0, 0),), double_bond_pairs=((1, 2),))
    spec = ChromophoreModeSpec(single_bond_pairs=((0, 1),), double_bond_pairs=((1, 2),))
    with pytest.raises(ValueError, match="out of bounds"):
        measure_chromophore_modes(np.zeros((2, 3)), spec)

    frame = EnsembleFrameExcitation(
        frame_id="f0",
        replica_id="r0",
        energies_ev=np.array([2.4]),
        oscillator_strengths=np.array([0.8]),
    )
    with pytest.raises(ValueError, match="backend"):
        evaluate_batched_ensemble_spectrum([frame], [500.0, 520.0], backend="invalid")  # type: ignore[arg-type]

    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Metal"):
        evaluate_batched_ensemble_spectrum([frame], [500.0, 520.0], backend="mlx_fp32")


def test_mlx_fp32_dispatch_structure_chunking_and_cache_restoration_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mlx_fp32 route uses _gpu_gemm_fp32_nn and restores cache limit on exit and error."""

    rng = np.random.default_rng(314)
    frames = [
        EnsembleFrameExcitation(
            frame_id=f"s_{idx}",
            replica_id=f"rep_{idx % 2}",
            energies_ev=np.sort(rng.uniform(2.2, 2.8, size=3)),
            oscillator_strengths=rng.uniform(0.1, 0.8, size=3),
            weight=float(rng.uniform(0.5, 2.0)),
            tracked_bright_root=0,
        )
        for idx in range(12)
    ]
    wavelengths_nm = np.linspace(420.0, 580.0, 96, dtype=np.float64)

    cache_state = {"limit": 128 << 20}
    cache_history: list[int] = []
    stream_targets: list[object] = []
    gemm_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _fake_set_cache_limit(new_limit: int) -> int:
        prev = cache_state["limit"]
        cache_state["limit"] = new_limit
        cache_history.append(new_limit)
        return prev

    @contextlib.contextmanager
    def _fake_stream(target: object):
        stream_targets.append(target)
        yield

    @contextlib.contextmanager
    def _fake_allocator():
        yield

    def _cpu_float32_gemm(lhs: mx.array, rhs: mx.array) -> mx.array:
        assert lhs.dtype == mx.float32 and rhs.dtype == mx.float32
        assert lhs.ndim == 2 and rhs.ndim == 2
        gemm_shapes.append((tuple(int(d) for d in lhs.shape), tuple(int(d) for d in rhs.shape)))
        lhs_np = np.asarray(lhs, dtype=np.float32)
        rhs_np = np.asarray(rhs, dtype=np.float32)
        return mx.array(lhs_np @ rhs_np, dtype=mx.float32)

    with monkeypatch.context() as patch:
        patch.setattr(mx.metal, "is_available", lambda: True)
        patch.setattr(mx, "stream", _fake_stream)
        patch.setattr(mx, "set_cache_limit", _fake_set_cache_limit)
        patch.setattr(ensemble_mod, "bounded_qc_allocator", _fake_allocator)
        patch.setattr(ensemble_mod, "_gpu_gemm_fp32_nn", _cpu_float32_gemm)

        for lineshape in ("gaussian", "lorentzian"):
            cpu_ref = evaluate_batched_ensemble_spectrum(
                frames,
                wavelengths_nm,
                fwhm_ev=0.25,
                lineshape=lineshape,
                refractive_index=1.333,
                backend="cpu",
            )
            sim_gpu = evaluate_batched_ensemble_spectrum(
                frames,
                wavelengths_nm,
                fwhm_ev=0.25,
                lineshape=lineshape,
                refractive_index=1.333,
                backend="mlx_fp32",
                max_chunk_bytes=8192,
            )
            assert sim_gpu.backend_used == "mlx_fp32"
            assert sim_gpu.n_chunks > 1
            assert cache_state["limit"] == 128 << 20
            peak = float(np.max(cpu_ref.cross_section_cm2))
            np.testing.assert_allclose(
                sim_gpu.cross_section_cm2,
                cpu_ref.cross_section_cm2,
                rtol=1e-5,
                atol=1e-6 * peak,
            )

        # Verify cache limit restoration even when the GPU GEMM raises midway.
        def _failing_gemm(lhs: mx.array, rhs: mx.array) -> mx.array:
            raise RuntimeError("simulated device failure")

        patch.setattr(ensemble_mod, "_gpu_gemm_fp32_nn", _failing_gemm)
        with pytest.raises(RuntimeError, match="simulated device failure"):
            evaluate_batched_ensemble_spectrum(
                frames,
                wavelengths_nm,
                backend="mlx_fp32",
                max_chunk_bytes=8192,
            )
        assert cache_state["limit"] == 128 << 20

    assert all(target == mx.gpu for target in stream_targets)
    assert len(gemm_shapes) >= 4
    assert all(r_shape[1] == 1 and l_shape[1] == r_shape[0] for l_shape, r_shape in gemm_shapes)
    assert all(32 * l_shape[0] * l_shape[1] <= 8192 for l_shape, _ in gemm_shapes)
    assert cache_history[-1] == 128 << 20


@contextlib.contextmanager
def _fp32_route_on_cpu(monkeypatch):
    """Run the float32 route of the spectrum on the MLX CPU device."""

    def gemm(lhs: mx.array, rhs: mx.array) -> mx.array:
        assert lhs.dtype == mx.float32 and rhs.dtype == mx.float32
        return mx.array(np.asarray(lhs) @ np.asarray(rhs))

    with monkeypatch.context() as patch:
        patch.setattr(mx.metal, "is_available", lambda: True)
        patch.setattr(mx, "stream", lambda target: contextlib.nullcontext())
        patch.setattr(ensemble_mod, "bounded_qc_allocator", contextlib.nullcontext)
        patch.setattr(ensemble_mod, "bounded_qc_cache", contextlib.nullcontext)
        patch.setattr(ensemble_mod, "_gpu_gemm_fp32_nn", gemm)
        yield


def _line_spectrum(centers, offsets, fwhm, lineshape, backend, **options) -> np.ndarray:
    """Evaluate lines at ``centers`` on grid points at ``offsets`` widths from each one."""

    centers = np.asarray(centers, dtype=np.float64)
    grid = (centers[:, None] + fwhm * np.asarray(offsets, dtype=np.float64)).ravel()
    frame = EnsembleFrameExcitation("f", "r", centers, np.linspace(0.5, 1.0, centers.size))
    result = evaluate_batched_ensemble_spectrum(
        [frame], EV_NM_PRODUCT / grid, fwhm_ev=fwhm, lineshape=lineshape, backend=backend, **options
    )
    assert result.backend_used == backend
    return result.cross_section_cm2


def _check_line_accuracy(lineshape: str) -> None:
    """Compare both routes for lines from far below the float32 spacing to broad ones."""

    # At one width from the center a Gaussian falls to 1/16 and a Lorentzian to 1/5.
    peak, side = _line_spectrum([8.0], [0.0, 1.0], 4e-7, lineshape, "mlx_fp32")
    assert np.float32(8.0) == np.float32(8.0 + 4e-7)
    assert side / peak == pytest.approx(0.0625 if lineshape == "gaussian" else 0.2, rel=1e-5)

    offsets = np.linspace(-6.0, 6.0, 401)
    for centers, fwhm in (
        ([2.3456789012], 0.25),
        ([2.3456789012], 1e-3),
        ([2.3456789012], 4e-7),
        ([2.3456789012], 5e-9),
        # Lines closer than one float32 spacing, and lines that share no scale.
        ([2.4, 2.4 + 1e-7, 2.4 + 3e-7], 1e-7),
        ([0.0312345678, 2.3456789012, 8.0000004, 512.3456789012], 2e-6),
        ([0.5123456789, 2.3456789012, 8.0000004, 512.3456789012], 0.05),
    ):
        cpu = _line_spectrum(centers, offsets, fwhm, lineshape, "cpu")
        fp32 = _line_spectrum(centers, offsets, fwhm, lineshape, "mlx_fp32", max_chunk_bytes=65536)
        peak = float(np.max(cpu))
        limit = 1.43 * 2.0**-46 * max(centers) / fwhm + 5e-7
        assert np.max(np.abs(fp32 - cpu)) <= limit * peak
        assert limit <= 1.05e-5


@pytest.mark.parametrize("lineshape", ["gaussian", "lorentzian"])
def test_fp32_spectrum_resolves_lines_below_the_float32_spacing(monkeypatch, lineshape) -> None:
    with _fp32_route_on_cpu(monkeypatch):
        _check_line_accuracy(lineshape)


def test_dark_lines_need_no_width_resolution_or_device_workspace(monkeypatch) -> None:
    frame = EnsembleFrameExcitation("f", "r", np.array([8.0]), np.zeros(1))
    with _fp32_route_on_cpu(monkeypatch):
        monkeypatch.setattr(
            ensemble_mod, "_split_fp32", lambda *args: pytest.fail("staged a dark spectrum")
        )
        result = evaluate_batched_ensemble_spectrum(
            [frame], np.array([150.0, 151.0]), fwhm_ev=1e-12, backend="mlx_fp32"
        )
        np.testing.assert_array_equal(result.cross_section_cm2, np.zeros(2))


def test_fp32_spectrum_admits_linear_storage_before_staging(monkeypatch) -> None:
    requests = []

    def refuse(size):
        requests.append(size)
        raise MemoryError("spectrum budget")

    with _fp32_route_on_cpu(monkeypatch):
        monkeypatch.setattr(ensemble_mod._admission, "ensure_workspace", refuse)
        monkeypatch.setattr(
            ensemble_mod, "_split_fp32", lambda *args: pytest.fail("staged before admission")
        )
        with pytest.raises(MemoryError, match="spectrum budget"):
            _line_spectrum([8.0], [0.0, 1.0], 4e-7, "gaussian", "mlx_fp32")
    assert len(requests) == 1 and requests[0] >= 2 * 32 + 24 + 64


def test_fp32_spectrum_refuses_unresolvable_widths_without_switching(monkeypatch) -> None:
    narrowest = 1.43 * 2.0**-46 * 8.0 / 1e-5
    offsets = [-1.0, 0.0]
    with _fp32_route_on_cpu(monkeypatch):
        _line_spectrum([8.0], offsets, 1.001 * narrowest, "gaussian", "mlx_fp32")
        arrays = []
        monkeypatch.setattr(mx, "array", lambda *args, **kwargs: arrays.append(args))
        for lineshape in ("gaussian", "lorentzian"):
            with pytest.raises(ValueError, match=r"cannot resolve fwhm_ev=.*backend='cpu'"):
                _line_spectrum([8.0], offsets, 0.999 * narrowest, lineshape, "mlx_fp32")
        # A distant line or grid point at high energy also counts.
        with pytest.raises(ValueError, match="up to 800"):
            _line_spectrum([8.0, 800.0], offsets, 10.0 * narrowest, "gaussian", "mlx_fp32")
        assert arrays == []
    side, peak = _line_spectrum([8.0], offsets, 0.999 * narrowest, "gaussian", "cpu")
    assert side / peak == pytest.approx(0.0625, rel=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("lineshape", ["gaussian", "lorentzian"])
def test_metal_spectrum_resolves_lines_below_the_float32_spacing(monkeypatch, lineshape) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    streams = []
    stream = mx.stream
    monkeypatch.setattr(mx, "stream", lambda target: streams.append(target) or stream(target))
    limit = mx.set_cache_limit(64 << 20)
    try:
        _check_line_accuracy(lineshape)
        assert streams and all(target == mx.gpu for target in streams)
        assert mx.set_cache_limit(64 << 20) == 64 << 20
    finally:
        mx.clear_cache()
        mx.set_cache_limit(limit)


@pytest.mark.gpu
def test_batched_ensemble_spectrum_mlx_fp32_route_parity_and_cache_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify explicit mlx_fp32 runs on Metal under CPU default and matches CPU < 1e-5."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    assert os.environ.get("MLX_ATOMISTIC_DEVICE") == "cpu"
    assert mx.default_device() == mx.Device(mx.cpu, 0)

    rng = np.random.default_rng(909)
    frames = [
        EnsembleFrameExcitation(
            frame_id=f"gpu_f_{idx:03d}",
            replica_id=f"rep_{idx % 4}",
            energies_ev=np.sort(rng.uniform(2.20, 2.90, size=4)),
            oscillator_strengths=rng.uniform(0.05, 0.90, size=4),
            weight=float(rng.uniform(0.3, 2.7)),
            tracked_bright_root=0,
        )
        for idx in range(64)
    ]
    wavelengths_nm = np.linspace(400.0, 600.0, 256, dtype=np.float64)

    orig_gemm = ensemble_mod._gpu_gemm_fp32_nn
    gemm_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _spy_gemm(lhs: mx.array, rhs: mx.array) -> mx.array:
        assert lhs.dtype == mx.float32 and rhs.dtype == mx.float32
        gemm_calls.append((tuple(int(d) for d in lhs.shape), tuple(int(d) for d in rhs.shape)))
        return orig_gemm(lhs, rhs)

    sentinel_cache = 96 << 20
    orig_cache = mx.set_cache_limit(sentinel_cache)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(ensemble_mod, "_gpu_gemm_fp32_nn", _spy_gemm)
            for lineshape in ("gaussian", "lorentzian"):
                cpu_res = evaluate_batched_ensemble_spectrum(
                    frames,
                    wavelengths_nm,
                    fwhm_ev=0.25,
                    lineshape=lineshape,
                    refractive_index=1.333,
                    backend="cpu",
                )
                gpu_res = evaluate_batched_ensemble_spectrum(
                    frames,
                    wavelengths_nm,
                    fwhm_ev=0.25,
                    lineshape=lineshape,
                    refractive_index=1.333,
                    backend="mlx_fp32",
                )
                assert gpu_res.backend_used == "mlx_fp32"
                assert mx.set_cache_limit(sentinel_cache) == sentinel_cache

                peak = float(np.max(cpu_res.cross_section_cm2))
                assert peak > 0.0
                active = cpu_res.cross_section_cm2 >= 1e-4 * peak
                rel_err = np.max(
                    np.abs(gpu_res.cross_section_cm2[active] - cpu_res.cross_section_cm2[active])
                    / cpu_res.cross_section_cm2[active]
                )
                assert rel_err < 1e-5
                np.testing.assert_allclose(
                    gpu_res.cross_section_cm2,
                    cpu_res.cross_section_cm2,
                    rtol=1e-5,
                    atol=1e-6 * peak,
                )
                np.testing.assert_allclose(
                    gpu_res.molar_extinction,
                    cpu_res.molar_extinction,
                    rtol=1e-5,
                    atol=1e-6 * float(np.max(cpu_res.molar_extinction)),
                )

            # Multi-chunk Metal path preserves parity and cache limit restoration.
            cpu_chunk = evaluate_batched_ensemble_spectrum(
                frames,
                wavelengths_nm,
                fwhm_ev=0.25,
                lineshape="gaussian",
                refractive_index=1.333,
                backend="cpu",
            )
            gpu_chunk = evaluate_batched_ensemble_spectrum(
                frames,
                wavelengths_nm,
                fwhm_ev=0.25,
                lineshape="gaussian",
                refractive_index=1.333,
                backend="mlx_fp32",
                max_chunk_bytes=65536,
            )
            assert gpu_chunk.n_chunks > 1
            assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
            peak_c = float(np.max(cpu_chunk.cross_section_cm2))
            np.testing.assert_allclose(
                gpu_chunk.cross_section_cm2,
                cpu_chunk.cross_section_cm2,
                rtol=1e-5,
                atol=1e-6 * peak_c,
            )

        assert len(gemm_calls) >= 3
        assert mx.get_active_memory() + mx.get_cache_memory() <= sentinel_cache + (64 << 20)
        assert mx.default_device() == mx.Device(mx.cpu, 0)
    finally:
        mx.set_cache_limit(orig_cache)
