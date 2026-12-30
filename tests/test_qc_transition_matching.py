"""Mutual local-state matching across different active spaces."""

from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic import prep, qc
from mlx_atomistic.qc import transition_matching as matching


@pytest.fixture(scope="module")
def frames():
    """Promote a neutral water from the MM field into the formaldehyde QM region."""
    regions = prep.extract_nested_qm_regions(
        [
            [0, 0, 0],
            [0.02, -0.015, 1.2],
            [0.06, 0.94, -0.57],
            [-0.10, -0.92, -0.60],
            [7.0, 0, 0],
            [7.76, 0.56, 0],
            [6.24, 0.56, 0],
        ],
        ("C", "O", "H", "H", "O", "H", "H"),
        ("C", "O", "H1", "H2", "OW", "HW1", "HW2"),
        [("A", 1)] * 4 + [("A", 2)] * 3,
        ["FRG"] * 4 + ["HOH"] * 3,
        [0, 0, 0, 0, -0.83, 0.415, 0.415],
        [(0, 1), (0, 2), (0, 3), (4, 5), (4, 6)],
        (
            prep.NestedQMRegionSpec("core", tuple(range(4))),
            prep.NestedQMRegionSpec("hydrated", tuple(range(7))),
        ),
        max_full_model_charge_delta=1e-8,
    )
    result = []
    for region, frozen in zip(regions, (2, 3), strict=True):
        system = region.qm_system
        orbital = qc.load_basis(system, "sto-3g")
        auxiliary = qc.load_basis(system, "def2-svp-jkfit")
        grid = qc.build_molecular_grid(system, level="coarse", n_radial=15, angular_degree=7)
        ri = qc.build_ri_integrals(
            system,
            orbital,
            aux_basis=auxiliary,
            point_charges=region.point_charge_field,
            eri_backend="cpu",
        )
        config = qc.RKSConfig(functional="pbe0", backend="cpu", grid_backend="cpu")
        ground = qc.run_rks(ri, orbital, grid, config=config)
        roots = qc.run_ri_tda(
            ground,
            ri,
            system=system,
            basis=orbital,
            aux_basis=auxiliary,
            grid=grid,
            n_frozen=frozen,
            n_roots=(4 if frozen == 2 else 6),
            backend="cpu",
            grid_backend="cpu",
            tol=1e-8,
        )
        assert ground.converged and roots.converged
        result.append((orbital, ground, roots))
    return tuple(result)


def _transition(frame, i):
    _, g, t = frame
    c = g.mo_coefficients
    return c[:, t.n_frozen : g.n_occ] @ t.amplitudes[i] @ c[:, g.n_occ :].T


def test_nested_water_reorders_a_local_transition(frames, monkeypatch):
    left, right = frames
    a, b = left[2], right[2]
    assert (a.n_frozen, a.n_occ_active, a.n_virt) == (2, 6, 4)
    assert (b.n_frozen, b.n_occ_active, b.n_virt) == (3, 10, 6)
    # Independent AO contraction for all candidates, with no projection helper.
    cross = qc.compute_cross_ao_overlap(left[0], right[0])
    ref = _transition(left, 1)
    overlaps = [abs(np.vdot(ref, cross @ _transition(right, j) @ cross.T)) for j in range(6)]
    assert np.argmax(overlaps) == 3
    assert abs(b.excitation_energies_ev[1] - a.excitation_energies_ev[1]) > 3

    work = []

    def count_overlap(*bases):
        work.append("overlap")
        return qc.compute_cross_ao_overlap(*bases)

    def count_projection(x, **kw):
        work.append(x.shape)
        return qc.project_cis_amplitudes_across_geometries(x, **kw)

    monkeypatch.setattr(matching, "compute_cross_ao_overlap", count_overlap)
    monkeypatch.setattr(matching, "project_cis_amplitudes_across_geometries", count_projection)
    match = qc.match_local_tda_state(left, right, state_index=2)
    assert work == ["overlap", (6, 4), (10, 6)]
    assert isinstance(match, qc.LocalTDAMatch)
    assert (match.reference_state_index, match.target_state_index) == (2, 4)
    assert match.physical_overlap == pytest.approx(overlaps[3], abs=1e-12)
    assert match.excitation_energy_shift_ev == pytest.approx(
        b.excitation_energies_ev[3] - a.excitation_energies_ev[1], abs=1e-12
    )
    assert abs(match.excitation_energy_shift_ev) < 0.01
    assert min(match.forward_retention, match.reverse_retention, match.margin) > 0.99
    reverse = qc.match_local_tda_state(right, left, state_index=4)
    assert reverse.target_state_index == 2
    assert reverse.excitation_energy_shift_ev == -match.excitation_energy_shift_ev
    assert reverse.reverse_retention == pytest.approx(match.forward_retention, abs=1e-12)
    assert all(np.isscalar(v) for v in vars(match).values())


def _amplitudes(frame, amplitudes):
    basis, g, t = frame
    return basis, g, replace(t, amplitudes=amplitudes, x_amplitudes=amplitudes)


def test_sign_and_same_basis_reuse(frames, monkeypatch):
    left, right = frames
    expected = qc.match_local_tda_state(left, right, state_index=2)
    assert (
        qc.match_local_tda_state(left, _amplitudes(right, -right[2].amplitudes), state_index=2)
        == expected
    )

    def forbidden(*args, **kwargs):
        pytest.fail("No cross-AO integrals for identical bases")

    monkeypatch.setattr(matching, "compute_cross_ao_overlap", forbidden)
    assert qc.match_local_tda_state(left, left, state_index=1).excitation_energy_shift_ev == 0


@pytest.mark.parametrize(
    ("n", "reason"), [(3, "omitted root.*more target roots"), (4, "truncated")]
)
def test_reject_missing_or_unsupported_match(frames, n, reason):
    left, (basis, ground, roots) = frames
    # The local state is either missing or at the edge with no upper neighbor.
    short = replace(
        roots, **{k: v[:n] for k, v in vars(roots).items() if isinstance(v, np.ndarray)}
    )
    with pytest.raises(qc.StateTrackingError, match=reason):
        qc.match_local_tda_state(left, (basis, ground, short), state_index=2)


def test_reject_stale_orbitals_and_field_before_projection(frames, monkeypatch):
    left, (basis, ground, roots) = frames

    def forbidden(*args, **kwargs):
        pytest.fail("Stale inputs should be refused before integral work")

    monkeypatch.setattr(matching, "compute_cross_ao_overlap", forbidden)
    orbital = ground.mo_coefficients.copy()
    orbital[:, ground.n_occ] *= -1
    for stale in (
        replace(ground, mo_coefficients=orbital),
        replace(ground, electronic_embedding_fingerprint=left[1].electronic_embedding_fingerprint),
    ):
        with pytest.raises(ValueError, match="original basis"):
            qc.match_local_tda_state(left, (basis, stale, roots), state_index=1)
    for changed in (
        dict(reference_fingerprint=None),
        dict(converged=False),
        dict(method="rpa"),
        dict(scf_model=None),
        dict(response_model=None),
        dict(spin_state="triplet"),
        dict(n_frozen=0),
        dict(ground_energy=0.0),
    ):
        with pytest.raises(ValueError):
            qc.match_local_tda_state(
                left, (basis, ground, replace(roots, **changed)), state_index=1
            )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"state_index": 0},
        {"state_index": True},
        {"state_index": 5},
        {"min_overlap": 0.0},
        {"min_overlap": np.nan},
        {"min_retention": 1.1},
        {"min_retention": 0},
        {"ambiguity_margin": -1},
        {"degeneracy_tol_ev": -1},
    ],
)
def test_bad_controls(frames, kwargs):
    with pytest.raises(ValueError):
        qc.match_local_tda_state(*frames, **({"state_index": 1} | kwargs))


def _unseen(frame):
    rows = frame[2].amplitudes
    flat = rows.reshape(len(rows), -1)
    orthogonal, _ = np.linalg.qr(flat.T, mode="complete")
    return orthogonal[:, len(rows)].reshape(rows.shape[1:])


def test_omitted_competitor_can_win_even_without_a_solved_rival(frames):
    left = frames[0]
    source = left[2].amplitudes.copy()
    source[0] = 0.701 * source[0] + np.sqrt(1 - 0.701**2) * _unseen(left)
    with pytest.raises(qc.StateTrackingError, match="omitted"):
        qc.match_local_tda_state(_amplitudes(left, source), left, state_index=1)


def test_one_way_assignment_is_insufficient(frames):
    left = frames[0]
    rows = left[2].amplitudes.copy()
    rows[0] = 0.6 * rows[0] + 0.8 * rows[1]
    rows[1] = _unseen(left)
    with pytest.raises(qc.StateTrackingError, match="return"):
        qc.match_local_tda_state(left, _amplitudes(left, rows), state_index=1, min_overlap=0.5)


def test_ambiguous_or_unreliable_matches_are_not_reported(frames):
    left, right = frames
    with pytest.raises(qc.StateTrackingError, match="retention"):
        qc.match_local_tda_state(left, right, state_index=2, min_retention=1)
    with pytest.raises(qc.StateTrackingError, match="close to another"):
        qc.match_local_tda_state(left, right, state_index=2, degeneracy_tol_ev=2)
    rows = left[2].amplitudes.copy()
    rows[:2] = np.einsum(
        "ij,jab->iab",
        np.array([[0.72, 0.693974], [-0.693974, 0.72]]) / np.hypot(0.72, 0.693974),
        rows[:2],
    )
    with pytest.raises(qc.StateTrackingError, match="Ambiguous"):
        qc.match_local_tda_state(left, _amplitudes(left, rows), state_index=1)
    rows[1] = rows[0]
    with pytest.raises(ValueError, match="orthonormal"):
        qc.match_local_tda_state(left, _amplitudes(left, rows), state_index=1)


def test_bad_energies_and_split_model(frames):
    left, (b, g, t) = frames
    for changed in (
        dict(excitation_energies_ev=t.excitation_energies),
        dict(y_amplitudes=t.x_amplitudes),
        dict(excitation_energies=-t.excitation_energies),
        dict(response_model=left[2].response_model),
    ):
        with pytest.raises(ValueError):
            qc.match_local_tda_state(left, (b, g, replace(t, **changed)), state_index=1)


def test_refusal_precedes_overlap_or_projection(frames, monkeypatch):
    def deny(**kwargs):
        assert kwargs["additional_bytes"] > 0
        raise MemoryError("denied analysis")

    def forbidden(*args, **kwargs):
        pytest.fail("admission must precede array work")

    monkeypatch.setattr(matching._admission, "admit", deny)
    monkeypatch.setattr(matching, "compute_cross_ao_overlap", forbidden)
    monkeypatch.setattr(matching, "project_cis_amplitudes_across_geometries", forbidden)
    with pytest.raises(MemoryError, match="denied analysis"):
        qc.match_local_tda_state(*frames, state_index=1)
