"""Tests for blind pose screening, receptor-frame evaluation, and streaming contacts."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import NamedTuple

import mlx.core as mx
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import mlx_atomistic.pose_evaluation as pose_evaluation
from mlx_atomistic.coordination import nearest_group_contacts
from mlx_atomistic.core import Cell
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import LangevinThermostat, SimulationConfig, simulate_nvt
from mlx_atomistic.pose_evaluation import (
    FORBIDDEN_BLIND_METADATA_KEYS,
    BlindPoseCandidate,
    BlindPosePanel,
    BlindPoseScore,
    BlindScoringContext,
    BlindScreeningReport,
    ContactDifference,
    OnlineContactAccumulator,
    OnlineContactSummary,
    PoseDecisionView,
    evaluate_pose_decision_view,
    score_blind_pose_panel,
)


class _AssemblyResidueKey(NamedTuple):
    operator_index: int
    chain_id: str
    residue_name: str
    residue_number: int
    insertion_code: str


def _make_pocket_fixture():
    """Build a synthetic receptor pocket and chiral ligand with assembly-style keys."""

    # Eight receptor atoms spanning four distinct residue keys, including two symmetry copies
    # of residue (A, TYR, 143) that differ only in operator_index.
    res_a = _AssemblyResidueKey(0, "A", "TYR", 143, "")
    res_b = _AssemblyResidueKey(1, "A", "TYR", 143, "")
    res_c = _AssemblyResidueKey(0, "A", "ASP", 205, "")
    res_d = _AssemblyResidueKey(0, "B", "LEU", 88, "")

    receptor_coords = np.array(
        [
            [0.0, 0.0, 0.0],  # 0: res_a
            [1.4, 0.2, 0.0],  # 1: res_a
            [0.0, 7.2, 0.5],  # 2: res_b
            [1.3, 7.0, 0.8],  # 3: res_b
            [6.8, 3.2, -0.5],  # 4: res_c
            [7.5, 4.1, 0.2],  # 5: res_c
            [-3.5, 3.6, 5.2],  # 6: res_d
            [-2.4, 4.0, 5.9],  # 7: res_d
        ],
        dtype=np.float64,
    )
    residue_keys = (res_a, res_a, res_b, res_b, res_c, res_c, res_d, res_d)
    receptor_elements = ("C", "O", "C", "N", "C", "O", "C", "C")

    # Five-atom chiral ligand sitting cleanly inside the pocket (3.0 to 3.8 A from res_a,
    # res_b, res_c, and far from res_d). Atoms 1 and 2 are symmetry-equivalent in tests that
    # declare correspondences, while center (0, 1, 2, 3) is chiral.
    ligand_coords = np.array(
        [
            [2.6, 3.5, 1.4],  # 0: chiral center
            [1.9, 2.7, 0.7],  # 1: neighbor toward res_a
            [2.1, 4.3, 0.8],  # 2: neighbor toward res_b
            [3.8, 3.5, 0.9],  # 3: neighbor toward res_c
            [2.5, 3.5, 2.7],  # 4: apical substituent
        ],
        dtype=np.float64,
    )
    ligand_elements = ("C", "C", "C", "N", "O")
    handed_centers = ((0, 1, 2, 3),)
    return {
        "receptor_coords": receptor_coords,
        "residue_keys": residue_keys,
        "receptor_elements": receptor_elements,
        "ligand_coords": ligand_coords,
        "ligand_elements": ligand_elements,
        "handed_centers": handed_centers,
        "residues": (res_a, res_b, res_c, res_d),
    }


def _rigid_transform(coords: np.ndarray) -> np.ndarray:
    rotation = Rotation.from_rotvec([0.45, -0.8, 0.35]).as_matrix()
    shift = np.array([17.5, -9.25, 11.0], dtype=np.float64)
    return coords @ rotation.T + shift


def _invert_small_rmsd_center(ligand: np.ndarray) -> np.ndarray:
    """Invert a chiral center with small displacement (< 0.5 A RMSD)."""

    # Flatten the three neighbors onto a shallow inverted pyramid around atom 0
    # while keeping total RMSD small (~0.4 A) and |signed_volume| > 0.1.
    center = ligand[0]
    n1, n2, n3 = ligand[1] - center, ligand[2] - center, ligand[3] - center
    # Normal to the (n1, n2, n3) triangle plane.
    normal = np.cross(n2 - n1, n3 - n1)
    normal /= np.linalg.norm(normal)
    # Reflect center through the (n1, n2, n3) plane: signed volume flips sign
    # while only one atom moves slightly (~0.8 A -> ~0.36 A ligand RMSD).
    plane_offset = float(np.dot(center - ligand[1], normal))
    inverted = ligand.copy()
    inverted[0] = center - 2.0 * plane_offset * normal
    return inverted


def test_pure_cpu_import_and_execution_isolation():
    """Verify pose_evaluation runs end-to-end with MLX, MD, PME, and Metal blocked."""

    script = r"""
import sys

BLOCKED = {
    "mlx",
    "mlx.core",
    "mlx_atomistic.core",
    "mlx_atomistic.md",
    "mlx_atomistic.pme",
    "mlx_atomistic.metal_kernels",
}

class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in BLOCKED or fullname.startswith("mlx."):
            raise ImportError(f"blocked import: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())

import numpy as np
import mlx_atomistic.pose_evaluation as pe

rec = np.array(
    [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, 0.0, 4.0],
    ],
    dtype=np.float64,
)
keys = (
    (0, "A", "ALA", 1, ""),
    (0, "A", "ALA", 1, ""),
    (1, "A", "ALA", 1, ""),
    (0, "B", "GLY", 2, ""),
)
lig_ref = np.array(
    [
        [2.2, 2.2, 2.2],
        [3.2, 2.2, 2.2],
        [2.2, 3.2, 2.2],
        [2.2, 2.2, 3.2],
    ],
    dtype=np.float64,
)
c1 = pe.BlindPoseCandidate("clean", lig_ref, metadata={"engine": "synthetic"})
c2 = pe.BlindPoseCandidate("shifted", lig_ref + np.array([2.0, 0.0, 0.0]))
panel = pe.BlindPosePanel(
    receptor_coordinates=rec,
    receptor_residue_keys=keys,
    receptor_elements=("C", "O", "C", "N"),
    ligand_elements=("C", "C", "N", "O"),
    candidates=(c1, c2),
    handed_centers=((0, 1, 2, 3),),
)
report = pe.score_blind_pose_panel(panel, contact_cutoff=4.0, clash_cutoff=2.0)
assert len(report.ranked_scores) == 2

view = pe.evaluate_pose_decision_view(
    panel,
    reference_receptor_coordinates=rec,
    reference_ligand_coordinates=lig_ref,
    screening_report=report,
)
assert len(view.entries) == 2
assert view.best_rmsd_entry is not None
assert view.best_rmsd_entry.placement_rmsd < 1e-12

frame = np.vstack([rec, lig_ref])
acc = pe.OnlineContactAccumulator(
    ligand_indices=[4, 5, 6, 7],
    receptor_indices=[0, 1, 2, 3],
    receptor_residue_keys=keys,
    reference_anchors=rec,
    reference_ligand=lig_ref,
    molecule_bonds=[(4, 5), (4, 6), (4, 7)],
    window_size=2,
    cell=np.diag([20.0, 20.0, 20.0]),
)
summary = acc.consume([frame, frame])
assert summary.n_frames == 2
assert summary.mean_placement_rmsd is not None
assert summary.mean_placement_rmsd < 1e-12
assert summary.retained_ligand_frames is not None
assert summary.retained_ligand_frames.shape == (2, 4, 3)

for mod in BLOCKED:
    assert mod not in sys.modules, f"unexpectedly imported {mod}"
print("ISOLATION_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "ISOLATION_OK" in proc.stdout


@pytest.mark.parametrize(
    "bad_metadata",
    [
        {"reference_coordinates": [[0.0, 0.0, 0.0]]},
        {"reference_contacts": ["A:1"]},
        {"reference_pose": "native"},
        {"rmsd": 0.42},
        {"RMSD": 0.42},
        {"placement_rmsd": 0.42},
        {"ligandRmsd": 0.42},
        {"answer": 1},
        {"label": "hit"},
        {"pose_label": 1},
        {"ground_truth": True},
        {"groundTruth": True},
        {"ground-truth": True},
        {"native_pose": True},
        {"is_native": True},
        {"is_decoy": False},
        {"ref": [1.0, 2.0, 3.0]},
        {"refCoords": [1.0, 2.0, 3.0]},
        {"true_pose": "x"},
        {"oracle_score": -9.0},
        {"nested": {"ground_truth_rank": 1}},
        {"items": [{"native": True}]},
    ],
)
def test_blind_candidate_rejects_forbidden_metadata_keys(bad_metadata):
    coords = np.zeros((2, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="forbidden reference-leak metadata key"):
        BlindPoseCandidate("cand_a", coords, metadata=bad_metadata)


def test_blind_candidate_and_panel_immutability_and_validation():
    fix = _make_pocket_fixture()
    assert "rmsd" in FORBIDDEN_BLIND_METADATA_KEYS
    assert "reference" in FORBIDDEN_BLIND_METADATA_KEYS
    assert "ground_truth" in FORBIDDEN_BLIND_METADATA_KEYS

    raw_lig = fix["ligand_coords"].copy()
    raw_meta = {
        "engine": "synthetic",
        "refined": True,
        "target_name": "4dw1",
        "details": {"conformer_id": 3, "tags": ["blind", "stage1"]},
    }
    cand = BlindPoseCandidate("pose_1", raw_lig, metadata=raw_meta)
    # Mutating caller inputs must not affect the frozen candidate.
    raw_lig[0, 0] = 999.0
    raw_meta["engine"] = "mutated"
    raw_meta["details"]["conformer_id"] = 999
    assert cand.ligand_coordinates[0, 0] == pytest.approx(fix["ligand_coords"][0, 0])
    assert not cand.ligand_coordinates.flags.writeable
    assert cand.metadata["engine"] == "synthetic"
    assert cand.metadata["details"]["conformer_id"] == 3
    assert cand.metadata["details"]["tags"] == ("blind", "stage1")

    with pytest.raises(TypeError):
        cand.metadata["engine"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        cand.metadata["details"]["conformer_id"] = 0  # type: ignore[index]
    with pytest.raises(TypeError):
        BlindPoseCandidate("x", fix["ligand_coords"], reference_coordinates=raw_lig)  # type: ignore[call-arg]
    with pytest.raises(AttributeError):
        cand.extra_attr = 1  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        cand.candidate_id = "changed"  # type: ignore[misc]

    # Panel rejects extra fields, duplicate IDs, mismatched shapes, bad coords, and bad indices.
    with pytest.raises(TypeError):
        BlindPosePanel(
            receptor_coordinates=fix["receptor_coords"],
            receptor_residue_keys=fix["residue_keys"],
            receptor_elements=fix["receptor_elements"],
            ligand_elements=fix["ligand_elements"],
            candidates=(cand,),
            reference_ligand=fix["ligand_coords"],  # type: ignore[call-arg]
        )
    with pytest.raises(ValueError, match="duplicate candidate_id"):
        BlindPosePanel(
            receptor_coordinates=fix["receptor_coords"],
            receptor_residue_keys=fix["residue_keys"],
            receptor_elements=fix["receptor_elements"],
            ligand_elements=fix["ligand_elements"],
            candidates=(cand, BlindPoseCandidate("pose_1", fix["ligand_coords"])),
        )
    with pytest.raises(ValueError, match="ligand_coordinates has shape"):
        BlindPosePanel(
            receptor_coordinates=fix["receptor_coords"],
            receptor_residue_keys=fix["residue_keys"],
            receptor_elements=fix["receptor_elements"],
            ligand_elements=fix["ligand_elements"],
            candidates=(BlindPoseCandidate("bad", fix["ligand_coords"][:3]),),
        )
    with pytest.raises(ValueError, match="finite"):
        bad_coords = fix["ligand_coords"].copy()
        bad_coords[0, 1] = np.nan
        BlindPoseCandidate("nan_pose", bad_coords)
    with pytest.raises(ValueError, match="candidate_id"):
        BlindPoseCandidate("   ", fix["ligand_coords"])
    with pytest.raises(ValueError, match="permutation"):
        BlindPosePanel(
            receptor_coordinates=fix["receptor_coords"],
            receptor_residue_keys=fix["residue_keys"],
            receptor_elements=fix["receptor_elements"],
            ligand_elements=fix["ligand_elements"],
            candidates=(cand,),
            correspondences=((0, 1, 2, 3, 3),),
        )
    with pytest.raises(ValueError, match="4 distinct indices"):
        BlindPosePanel(
            receptor_coordinates=fix["receptor_coords"],
            receptor_residue_keys=fix["residue_keys"],
            receptor_elements=fix["receptor_elements"],
            ligand_elements=fix["ligand_elements"],
            candidates=(cand,),
            handed_centers=((0, 1, 2),),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="distinct indices"):
        BlindPosePanel(
            receptor_coordinates=fix["receptor_coords"],
            receptor_residue_keys=fix["residue_keys"],
            receptor_elements=fix["receptor_elements"],
            ligand_elements=fix["ligand_elements"],
            candidates=(cand,),
            handed_centers=((0, 1, 2, 2),),
        )
    with pytest.raises(TypeError, match="hashable"):
        BlindPosePanel(
            receptor_coordinates=fix["receptor_coords"],
            receptor_residue_keys=([1],) * len(fix["residue_keys"]),  # type: ignore[arg-type]
            receptor_elements=fix["receptor_elements"],
            ligand_elements=fix["ligand_elements"],
            candidates=(cand,),
        )


def test_blind_scoring_order_invariance_clash_gate_and_custom_scorer():
    fix = _make_pocket_fixture()
    rec = fix["receptor_coords"]
    lig_clean = fix["ligand_coords"]

    # Clashing pose jammed onto res_a atoms: has far more raw pairs <= 4.0 A than clean pose,
    # but has heavy-atom clashes < 2.0 A.
    lig_mild_clash = np.array(
        [
            [0.8, 1.5, 0.0],
            [1.6, 1.5, 0.0],  # ~1.3 A from rec[1]
            [2.0, 2.5, 0.4],
            [2.5, 3.0, 0.9],
            [1.0, 2.2, 0.8],
        ],
        dtype=np.float64,
    )
    lig_severe_clash = np.array(
        [
            [0.3, 0.2, 0.0],  # ~0.36 A from rec[0]
            [1.4, 0.3, 0.0],  # ~0.10 A from rec[1]
            [0.9, 1.1, 0.2],
            [1.8, 1.2, 0.3],
            [0.5, 0.9, 0.6],
        ],
        dtype=np.float64,
    )
    # Distant pose with zero contacts.
    lig_far = lig_clean + np.array([30.0, 0.0, 0.0])
    # Flat stereocenter pose (clean distances, zero signed volume).
    lig_flat = lig_clean.copy()
    lig_flat[1] = lig_flat[0] + np.array([1.0, 0.0, 0.0])
    lig_flat[2] = lig_flat[0] + np.array([-0.5, 0.866, 0.0])
    lig_flat[3] = lig_flat[0] + np.array([-0.5, -0.866, 0.0])
    # Tie pose identical to lig_clean with different ID to test deterministic tie-breaking.
    candidates = (
        BlindPoseCandidate("z_tie", lig_clean),
        BlindPoseCandidate("severe_clash", lig_severe_clash),
        BlindPoseCandidate("far", lig_far),
        BlindPoseCandidate("a_tie", lig_clean),
        BlindPoseCandidate("mild_clash", lig_mild_clash),
        BlindPoseCandidate("flat_stereo", lig_flat),
    )
    panel = BlindPosePanel(
        receptor_coordinates=rec,
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        candidates=candidates,
        handed_centers=fix["handed_centers"],
    )

    base_report = score_blind_pose_panel(panel, contact_cutoff=4.0, clash_cutoff=2.0)
    assert isinstance(base_report, BlindScreeningReport)

    by_id = base_report.scores_by_id
    # Clean pose must beat both clashing poses even if clashing poses have more raw pairs.
    assert by_id["severe_clash"].contact_pair_count >= by_id["a_tie"].contact_pair_count
    assert by_id["a_tie"].clash_count == 0
    assert by_id["mild_clash"].clash_count > 0
    assert by_id["severe_clash"].clash_count > 0
    assert by_id["a_tie"].score < by_id["far"].score
    assert by_id["far"].score < by_id["mild_clash"].score
    assert by_id["mild_clash"].score < by_id["severe_clash"].score
    # Flat stereocenter is flagged and penalized.
    assert by_id["flat_stereo"].unresolved_stereocenters == (0,)
    assert by_id["flat_stereo"].score > by_id["a_tie"].score
    # Deterministic tie-breaking by candidate_id: a_tie precedes z_tie.
    ranked_ids = [item.candidate_id for item in base_report.ranked_scores]
    assert ranked_ids[0] == "a_tie"
    assert ranked_ids[1] == "z_tie"
    # Additive score components match total score.
    for item in base_report.ranked_scores:
        assert sum(item.components.values()) == pytest.approx(item.score, abs=1e-14)

    # Order invariance across multiple permutations (reversed + random).
    rng = np.random.default_rng(123)
    orders = [
        list(reversed(range(panel.n_candidates))),
        *[rng.permutation(panel.n_candidates).tolist() for _ in range(7)],
    ]
    for order in orders:
        perm_panel = panel.permuted(order)
        perm_report = score_blind_pose_panel(perm_panel, contact_cutoff=4.0, clash_cutoff=2.0)
        assert perm_report == base_report

    # Custom pluggable scorer receives isolated BlindScoringContext and stays order-invariant.
    seen_contexts: list[BlindScoringContext] = []

    def custom_float_scorer(ctx: BlindScoringContext, cand: BlindPoseCandidate) -> float:
        seen_contexts.append(ctx)
        assert not hasattr(ctx, "candidates")
        assert not hasattr(ctx, "reference_ligand")
        centroid = np.mean(cand.ligand_coordinates, axis=0)
        rec_centroid = np.mean(ctx.receptor_coordinates, axis=0)
        return float(np.linalg.norm(centroid - rec_centroid))

    custom_base = score_blind_pose_panel(panel, scorer=custom_float_scorer)
    assert len(seen_contexts) == panel.n_candidates
    for order in orders[:3]:
        custom_perm = score_blind_pose_panel(panel.permuted(order), scorer=custom_float_scorer)
        assert custom_perm == custom_base

    # Custom scorer returning BlindPoseScore directly works and validates candidate_id.
    def custom_obj_scorer(ctx: BlindScoringContext, cand: BlindPoseCandidate) -> BlindPoseScore:
        return BlindPoseScore(
            candidate_id=cand.candidate_id,
            score=float(np.mean(cand.ligand_coordinates[:, 0])),
            min_receptor_distance=1.5,
            clash_count=0,
            contact_residue_count=1,
            contact_pair_count=1,
            unresolved_stereocenters=(),
            components={"mean_x": float(np.mean(cand.ligand_coordinates[:, 0]))},
        )

    obj_base = score_blind_pose_panel(panel, scorer=custom_obj_scorer)
    obj_rev = score_blind_pose_panel(panel.permuted(orders[0]), scorer=custom_obj_scorer)
    assert obj_rev == obj_base

    with pytest.raises(ValueError, match="expected"):
        score_blind_pose_panel(
            panel,
            scorer=lambda _ctx, _cand: BlindPoseScore(
                candidate_id="wrong_id",
                score=0.0,
                min_receptor_distance=3.0,
                clash_count=0,
                contact_residue_count=0,
                contact_pair_count=0,
                unresolved_stereocenters=(),
            ),
        )


def test_hydrogen_close_contact_is_not_counted_as_heavy_atom_clash():
    rec = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
    lig = np.array([[1.7, 0.0, 0.0], [2.7, 0.0, 0.0]])  # H at 1.7 A from O, C at 2.7 A
    panel = BlindPosePanel(
        receptor_coordinates=rec,
        receptor_residue_keys=("R1", "R2", "R3", "R4"),
        receptor_elements=("O", "C", "C", "C"),
        ligand_elements=("H", "C"),
        candidates=(BlindPoseCandidate("hbond_pose", lig),),
    )
    report = score_blind_pose_panel(panel, contact_cutoff=4.0, clash_cutoff=2.0)
    score = report.scores_by_id["hbond_pose"]
    assert score.min_receptor_distance == pytest.approx(1.7, abs=1e-14)
    assert score.clash_count == 0
    assert score.contact_residue_count >= 1
    assert score.score < 0.0


def test_evaluate_pose_decision_view_geometry_symmetry_stereochemistry_and_contacts():
    fix = _make_pocket_fixture()
    ref_rec = fix["receptor_coords"]
    ref_lig = fix["ligand_coords"]
    res_a, res_b, res_c, res_d = fix["residues"]

    # Put the panel receptor in a rigidly rotated and translated frame.
    moved_rec = _rigid_transform(ref_rec)
    # 1. Exact pose in the moved frame.
    cand_exact = BlindPoseCandidate("exact", _rigid_transform(ref_lig))
    # 2. Ligand shifted by exact length 3.0 A (vector [2, -1, 2]) relative to receptor.
    shift_3a = np.array([2.0, -1.0, 2.0], dtype=np.float64)
    cand_shifted = BlindPoseCandidate("shifted_3a", _rigid_transform(ref_lig + shift_3a))
    # 3. Symmetry-permuted ligand (swap atoms 1 and 2 in input so correspondence recovers exact).
    perm_lig = ref_lig[[0, 2, 1, 3, 4]]
    cand_sym = BlindPoseCandidate("sym_perm", _rigid_transform(perm_lig))
    # 4. Stereocenter inversion with tiny raw RMSD (~0.36 A < 2.0 A threshold).
    inv_lig = _invert_small_rmsd_center(ref_lig)
    raw_inv_rmsd = float(np.sqrt(np.mean(np.sum((inv_lig - ref_lig) ** 2, axis=1))))
    assert raw_inv_rmsd < 1.0
    cand_inverted = BlindPoseCandidate("inverted_stereo", _rigid_transform(inv_lig))
    # 5. Pose moved into res_d (gaining res_d, losing res_a/res_b/res_c) with a clash on res_d.
    clash_d_lig = ref_lig + (ref_rec[6] - ref_lig[0]) + np.array([1.2, 0.0, 0.0])
    cand_clash_d = BlindPoseCandidate("clash_d", _rigid_transform(clash_d_lig))
    # 6. Far-away pose with zero contacts within 4.0 A.
    far_lig = ref_lig + np.array([20.0, 0.0, 0.0])
    cand_far = BlindPoseCandidate("far", _rigid_transform(far_lig))

    panel = BlindPosePanel(
        receptor_coordinates=moved_rec,
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        candidates=(
            cand_exact,
            cand_shifted,
            cand_sym,
            cand_inverted,
            cand_clash_d,
            cand_far,
        ),
        correspondences=((0, 1, 2, 3, 4), (0, 2, 1, 3, 4)),
        handed_centers=fix["handed_centers"],
        receptor_anchor_indices=[0, 2, 4, 6, 7],
    )

    report = score_blind_pose_panel(panel, contact_cutoff=4.0, clash_cutoff=2.0)
    view = evaluate_pose_decision_view(
        panel,
        reference_receptor_coordinates=ref_rec,
        reference_ligand_coordinates=ref_lig,
        screening_report=report,
        contact_cutoff=4.0,
        clash_cutoff=2.0,
        rmsd_threshold=2.0,
    )
    assert isinstance(view, PoseDecisionView)
    assert len(view.entries) == 6
    assert view.top_ranked_entry is view.entries[0]
    assert [e.candidate_id for e in view.entries] == [
        s.candidate_id for s in report.ranked_scores
    ]
    assert [e.rank for e in view.entries] == [1, 2, 3, 4, 5, 6]

    entries = {e.candidate_id: e for e in view.entries}

    # Exact joint rigid transform: placement_rmsd ~ 0 and contacts identical.
    exact = entries["exact"]
    assert exact.anchor_rmsd < 1e-12
    assert exact.placement_rmsd is not None and exact.placement_rmsd < 1e-12
    assert exact.stereochemistry_valid is True
    assert exact.stereochemistry_error is None
    assert exact.meets_rmsd_threshold is True
    assert exact.clash_free is True
    np.testing.assert_allclose(exact.placed_ligand, ref_lig, atol=1e-12)
    assert not exact.placed_ligand.flags.writeable
    assert set(exact.contacts.retained) == {res_a, res_b, res_c}
    assert exact.contacts.lost == ()
    assert exact.contacts.gained == ()
    assert exact.contacts.clashing == ()
    assert exact.contacts.retention_fraction == pytest.approx(1.0)
    # Assembly NamedTuple keys keep attribute access and distinct copies.
    assert res_a in view.reference_contacts and res_b in view.reference_contacts
    assert res_a != res_b

    # Ligand shifted by 3.0 A: placement_rmsd == 3.0 A (proving receptor-only fit).
    shifted = entries["shifted_3a"]
    assert shifted.anchor_rmsd < 1e-12
    assert shifted.placement_rmsd == pytest.approx(3.0, abs=1e-12)
    assert shifted.meets_rmsd_threshold is False
    np.testing.assert_allclose(shifted.placed_ligand, ref_lig + shift_3a, atol=1e-12)

    # Symmetry-equivalent permutation passes with RMSD ~ 0.
    # Wait: swapping atoms 1 and 2 changes the sign of (0, 1, 2, 3) on perm_lig, so the
    # permutation (0, 2, 1, 3, 4) restores the exact handedness AND yields RMSD ~ 0!
    sym = entries["sym_perm"]
    assert sym.stereochemistry_valid is True
    assert sym.placement_rmsd is not None and sym.placement_rmsd < 1e-12
    assert sym.correspondence is not None
    np.testing.assert_array_equal(sym.correspondence, [0, 2, 1, 3, 4])
    np.testing.assert_allclose(sym.placed_ligand, ref_lig, atol=1e-12)

    # Stereocenter inversion: flagged invalid with placement_rmsd=None, still kept in entries!
    # Note: because (0, 2, 1, 3, 4) swaps two neighbors, on an inverted center it restores sign
    # at a higher RMSD (~1.6 A). Test with identity-only correspondences too to guarantee hard
    # failure recording!
    panel_no_sym = BlindPosePanel(
        receptor_coordinates=moved_rec,
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        candidates=(cand_exact, cand_inverted),
        correspondences=None,
        handed_centers=fix["handed_centers"],
        receptor_anchor_indices=[0, 2, 4, 6, 7],
    )
    view_no_sym = evaluate_pose_decision_view(
        panel_no_sym,
        reference_receptor_coordinates=ref_rec,
        reference_ligand_coordinates=ref_lig,
        contact_cutoff=4.0,
        clash_cutoff=2.0,
        rmsd_threshold=2.0,
    )
    assert view_no_sym.top_ranked_entry is None
    assert view_no_sym.best_rmsd_entry is not None
    assert view_no_sym.best_rmsd_entry.candidate_id == "exact"
    inv_entry = {e.candidate_id: e for e in view_no_sym.entries}["inverted_stereo"]
    assert inv_entry.stereochemistry_valid is False
    assert inv_entry.placement_rmsd is None
    assert inv_entry.correspondence is None
    assert inv_entry.meets_rmsd_threshold is False
    assert inv_entry.stereochemistry_error is not None
    assert "handed center" in inv_entry.stereochemistry_error
    assert inv_entry.anchor_rmsd < 1e-12
    np.testing.assert_allclose(inv_entry.placed_ligand, inv_lig, atol=1e-12)
    assert isinstance(inv_entry.contacts, ContactDifference)
    assert len(inv_entry.contacts.candidate_contacts) > 0

    # Gained + lost + clashing classification on clash_d.
    clash_d = entries["clash_d"]
    assert res_d in clash_d.contacts.gained
    assert res_d in clash_d.contacts.clashing
    assert clash_d.clash_free is False
    assert clash_d.contacts.clash_pair_count >= 1
    assert set(clash_d.contacts.lost) == {res_a, res_b, res_c}
    assert clash_d.contacts.retention_fraction == pytest.approx(0.0)

    # Far pose: zero contacts within cutoff, exact global min_distance preserved.
    far = entries["far"]
    assert far.contacts.retained == ()
    assert far.contacts.gained == ()
    assert set(far.contacts.lost) == {res_a, res_b, res_c}
    assert far.contacts.contact_pair_count == 0
    assert far.contacts.clash_pair_count == 0
    assert far.clash_free is True
    expected_far_min = float(
        np.min(np.linalg.norm(far_lig[:, None, :] - ref_rec[None, :, :], axis=-1))
    )
    assert far.contacts.min_distance == pytest.approx(expected_far_min, abs=1e-12)

    # Exact parity against mlx_atomistic.coordination.nearest_group_contacts.
    combined = np.vstack([ref_rec, ref_lig])
    n_rec = len(ref_rec)
    gc = nearest_group_contacts(
        combined,
        centers=list(range(n_rec, n_rec + len(ref_lig))),
        partners=list(range(n_rec)),
        partner_group_ids=fix["residue_keys"],
        cutoff=4.0,
        cell=None,
    )
    gc_residues: dict[object, tuple[float, int]] = {}
    for c_i in range(len(ref_lig)):
        lo, hi = int(gc.offsets[c_i]), int(gc.offsets[c_i + 1])
        for k in range(lo, hi):
            gid = gc.group_ids[k]
            dist = float(gc.nearest_distances[k])
            cnt = int(gc.group_atom_counts[k])
            prev = gc_residues.get(gid)
            if prev is None:
                gc_residues[gid] = (dist, cnt)
            else:
                gc_residues[gid] = (min(prev[0], dist), prev[1] + cnt)
    assert set(view.reference_contacts.keys()) == set(gc_residues.keys())
    for gid, summary in view.reference_contacts.items():
        exp_dist, exp_cnt = gc_residues[gid]
        assert summary.nearest_distance == pytest.approx(exp_dist, abs=1e-14)
        assert summary.atom_pair_count == exp_cnt


def test_evaluate_pose_decision_view_rejects_mismatched_report_and_respects_admission(
    monkeypatch,
):
    fix = _make_pocket_fixture()
    panel_a = BlindPosePanel(
        receptor_coordinates=fix["receptor_coords"],
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        candidates=(BlindPoseCandidate("p1", fix["ligand_coords"]),),
    )
    panel_b = BlindPosePanel(
        receptor_coordinates=fix["receptor_coords"],
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        candidates=(BlindPoseCandidate("p2", fix["ligand_coords"]),),
    )
    report_b = score_blind_pose_panel(panel_b)
    with pytest.raises(ValueError, match="candidate IDs must match"):
        evaluate_pose_decision_view(
            panel_a,
            reference_receptor_coordinates=fix["receptor_coords"],
            reference_ligand_coordinates=fix["ligand_coords"],
            screening_report=report_b,
        )

    def _deny(*_args, **_kwargs):
        raise MemoryError("budget exhausted")

    monkeypatch.setattr(pose_evaluation._admission, "admit", _deny)
    with pytest.raises(MemoryError, match="budget exhausted"):
        score_blind_pose_panel(panel_a)
    with pytest.raises(MemoryError, match="budget exhausted"):
        evaluate_pose_decision_view(
            panel_a,
            reference_receptor_coordinates=fix["receptor_coords"],
            reference_ligand_coordinates=fix["ligand_coords"],
        )


def test_online_contact_accumulator_streaming_window_and_stereochemistry():
    fix = _make_pocket_fixture()
    ref_rec = fix["receptor_coords"]
    ref_lig = fix["ligand_coords"]
    res_a, res_b, res_c, res_d = fix["residues"]
    n_rec = len(ref_rec)
    n_lig = len(ref_lig)

    # Add one unselected NaN spectator at the end to verify selective extraction.
    spectator = np.array([[np.nan, np.nan, np.nan]], dtype=np.float64)

    def _frame(lig: np.ndarray, rec: np.ndarray = ref_rec) -> np.ndarray:
        return np.vstack([rec, lig, spectator])

    shift_1 = np.array([1.0, 0.0, 0.0])
    clash_lig = ref_lig + (ref_rec[6] - ref_lig[0]) + np.array([1.1, 0.0, 0.0])
    inv_lig = _invert_small_rmsd_center(ref_lig)
    frames = [
        _frame(_rigid_transform(ref_lig), _rigid_transform(ref_rec)),  # exact, rmsd 0
        _frame(_rigid_transform(ref_lig + shift_1), _rigid_transform(ref_rec)),  # rmsd 1
        _frame(clash_lig),  # clashes with res_d
        _frame(inv_lig),  # stereochemistry failure
        _frame(ref_lig + np.array([0.0, 0.5, 0.0])),  # rmsd 0.5
    ]

    # Default window_size=0 retains zero frames.
    acc_zero = OnlineContactAccumulator(
        ligand_indices=list(range(n_rec, n_rec + n_lig)),
        receptor_indices=list(range(n_rec)),
        receptor_residue_keys=fix["residue_keys"],
        ligand_elements=fix["ligand_elements"],
        receptor_elements=fix["receptor_elements"],
        anchor_indices=[0, 2, 4, 6, 7],
        reference_anchors=ref_rec[[0, 2, 4, 6, 7]],
        reference_ligand=ref_lig,
        handed_centers=fix["handed_centers"],
        contact_cutoff=4.0,
        clash_cutoff=2.0,
    )
    summary_zero = acc_zero.consume(iter(frames))
    assert isinstance(summary_zero, OnlineContactSummary)
    assert summary_zero.n_frames == 5
    assert summary_zero.retained_steps == ()
    assert summary_zero.retained_ligand_frames is None
    assert summary_zero.stereochemistry_failure_count == 1
    assert summary_zero.residue_clash_counts[res_d] == 1
    assert summary_zero.residue_contact_counts[res_a] == 4
    assert summary_zero.residue_contact_fractions[res_a] == pytest.approx(4 / 5)
    assert summary_zero.residue_contact_counts[res_d] == 1
    assert summary_zero.mean_anchor_rmsd is not None and summary_zero.mean_anchor_rmsd < 1e-12
    assert summary_zero.mean_placement_rmsd is not None
    assert summary_zero.max_placement_rmsd is not None
    assert summary_zero.max_placement_rmsd > 1.0

    # Bounded window_size=2 retains only the last two steps and placed ligand frames.
    acc_win = OnlineContactAccumulator(
        ligand_indices=list(range(n_rec, n_rec + n_lig)),
        receptor_indices=list(range(n_rec)),
        receptor_residue_keys=fix["residue_keys"],
        ligand_elements=fix["ligand_elements"],
        receptor_elements=fix["receptor_elements"],
        anchor_indices=[0, 2, 4, 6, 7],
        reference_anchors=ref_rec[[0, 2, 4, 6, 7]],
        reference_ligand=ref_lig,
        handed_centers=fix["handed_centers"],
        window_size=2,
    )
    summary_win = acc_win.consume(frames, steps=[10, 20, 30, 40, 50])
    assert summary_win.n_frames == 5
    assert summary_win.retained_steps == (40, 50)
    assert summary_win.retained_ligand_frames is not None
    assert summary_win.retained_ligand_frames.shape == (2, n_lig, 3)
    assert not summary_win.retained_ligand_frames.flags.writeable
    np.testing.assert_allclose(summary_win.retained_ligand_frames[0], inv_lig, atol=1e-12)
    np.testing.assert_allclose(
        summary_win.retained_ligand_frames[1],
        ref_lig + np.array([0.0, 0.5, 0.0]),
        atol=1e-12,
    )


def test_online_contact_accumulator_periodic_unwrapping_cubic_and_triclinic():
    # Build a receptor chain (atoms 0..4, spanning > L/2 in x!) and a 4-atom cyclic ligand
    # (atoms 5..8) in a 16 A cubic box, then wrap atoms across periodic edges and shift the
    # entire ligand by an extra lattice vector (+16, -16, 0).
    box_l = 16.0
    cubic_matrix = np.diag([box_l, box_l, box_l])
    rec_whole = np.array(
        [
            [1.0, 2.0, 3.0],  # 0
            [3.5, 2.2, 3.1],  # 1
            [6.0, 2.5, 3.4],  # 2
            [8.5, 2.1, 4.8],  # 3
            [10.8, 3.8, 5.2],  # 4 (span 9.8 A > L/2 = 8.0 A!)
        ],
        dtype=np.float64,
    )
    lig_whole = np.array(
        [
            [3.5, 5.2, 3.2],  # 5
            [4.9, 5.2, 3.2],  # 6
            [4.9, 6.6, 3.2],  # 7
            [3.5, 6.6, 3.2],  # 8
        ],
        dtype=np.float64,
    )
    rec_bonds = [(0, 1), (1, 2), (2, 3), (3, 4)]
    lig_bonds = [(5, 6), (6, 7), (7, 8), (8, 5)]  # includes a ring cycle!

    # Shift complex near the box boundary so wrapping splits BOTH receptor and ligand.
    shifted_rec = rec_whole + np.array([13.0, 12.0, 0.0])
    shifted_lig = lig_whole + np.array([13.0, 12.0, 0.0]) + np.array([box_l, -box_l, 0.0])
    wrapped = np.vstack([shifted_rec, shifted_lig]) % box_l

    residue_keys = ("R0", "R1", "R2", "R3", "R4")
    acc = OnlineContactAccumulator(
        ligand_indices=[5, 6, 7, 8],
        receptor_indices=[0, 1, 2, 3, 4],
        receptor_residue_keys=residue_keys,
        anchor_indices=[0, 1, 2, 3, 4],
        reference_anchors=rec_whole,
        reference_ligand=lig_whole,
        molecule_bonds=rec_bonds + lig_bonds,
        contact_cutoff=4.0,
        clash_cutoff=2.0,
        window_size=1,
    )
    acc.observe_frame(wrapped, cell=cubic_matrix, step=7)
    summary = acc.summary()
    assert summary.n_frames == 1
    assert summary.mean_anchor_rmsd is not None and summary.mean_anchor_rmsd < 1e-12
    assert summary.mean_placement_rmsd is not None and summary.mean_placement_rmsd < 1e-12
    assert summary.retained_ligand_frames is not None
    np.testing.assert_allclose(summary.retained_ligand_frames[0], lig_whole, atol=1e-12)

    # Verify periodic contacts and unwrapping on a triclinic cell with molecule_bonds
    # (rec_whole spans 9.8 A > L_x / 2 = 9.0 A) AND with unwrap_groups on compact fragments.
    triclinic = np.array(
        [[18.0, 0.0, 0.0], [5.0, 16.0, 0.0], [-2.5, 3.0, 15.0]],
        dtype=np.float64,
    )
    img_shifts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, -1, 0], [-1, 1, 0], [1, 0, -1], [0, 1, 1], [-1, 0, 1],
         [1, -1, 0], [0, 0, -1]],
        dtype=np.float64,
    )
    tri_wrapped = np.vstack([rec_whole, lig_whole]) + img_shifts @ triclinic

    acc_tri_bonds = OnlineContactAccumulator(
        ligand_indices=[5, 6, 7, 8],
        receptor_indices=[0, 1, 2, 3, 4],
        receptor_residue_keys=residue_keys,
        anchor_indices=[0, 1, 2, 3, 4],
        reference_anchors=rec_whole,
        reference_ligand=lig_whole,
        molecule_bonds=rec_bonds + lig_bonds,
        contact_cutoff=4.0,
        clash_cutoff=2.0,
    )
    acc_tri_bonds.observe_frame(tri_wrapped, cell=Cell.triclinic(triclinic))
    tri_summary = acc_tri_bonds.summary()
    assert tri_summary.mean_anchor_rmsd is not None and tri_summary.mean_anchor_rmsd < 1e-12
    assert tri_summary.mean_placement_rmsd is not None and tri_summary.mean_placement_rmsd < 1e-12

    # Compact 4-atom receptor fragment (span 7.5 A < L_x / 2 = 9.0 A) unwraps cleanly with
    # unwrap_groups alone without a bond table.
    acc_tri_groups = OnlineContactAccumulator(
        ligand_indices=[5, 6, 7, 8],
        receptor_indices=[0, 1, 2, 3],
        receptor_residue_keys=residue_keys[:4],
        anchor_indices=[0, 1, 2, 3],
        reference_anchors=rec_whole[:4],
        reference_ligand=lig_whole,
        unwrap_groups=[[0, 1, 2, 3], [5, 6, 7, 8]],
        contact_cutoff=4.0,
        clash_cutoff=2.0,
    )
    acc_tri_groups.observe_frame(tri_wrapped, cell=Cell.triclinic(triclinic))
    tri_group_summary = acc_tri_groups.summary()
    assert (
        tri_group_summary.mean_anchor_rmsd is not None
        and tri_group_summary.mean_anchor_rmsd < 1e-12
    )
    assert (
        tri_group_summary.mean_placement_rmsd is not None
        and tri_group_summary.mean_placement_rmsd < 1e-12
    )

    gc_tri = nearest_group_contacts(
        tri_wrapped,
        centers=[5, 6, 7, 8],
        partners=[0, 1, 2, 3, 4],
        partner_group_ids=residue_keys,
        cutoff=4.0,
        cell=Cell.triclinic(triclinic),
    )
    expected_groups = set(gc_tri.group_ids)
    assert set(tri_summary.residue_contact_counts.keys()) == expected_groups

    # A bonded loop spanning the periodic box (self-bonded infinite chain) must be rejected.
    polymer_box = np.diag([6.0, 6.0, 6.0])
    polymer_coords = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [3.0, 3.0, 3.0]],
        dtype=np.float64,
    )
    acc_poly = OnlineContactAccumulator(
        ligand_indices=[3],
        receptor_indices=[0, 1, 2],
        receptor_residue_keys=("P0", "P1", "P2"),
        molecule_bonds=[(0, 1), (1, 2), (2, 0)],
    )
    with pytest.raises(ValueError, match="periodic image"):
        acc_poly.observe_frame(polymer_coords, cell=polymer_box)


def test_online_contact_accumulator_as_md_reporter_is_bitwise_non_perturbing(
    tmp_path,
    monkeypatch,
):
    """Attach OnlineContactAccumulator to simulate_nvt and verify zero perturbation."""

    monkeypatch.chdir(tmp_path)

    # Twelve-atom CPU Lennard-Jones system in a periodic cubic box.
    coords_np = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.4, 1.0, 1.0],
            [1.0, 2.4, 1.0],
            [2.4, 2.4, 1.0],
            [1.0, 1.0, 2.4],
            [2.4, 1.0, 2.4],
            [1.0, 2.4, 2.4],
            [2.4, 2.4, 2.4],
            [4.5, 4.5, 4.5],
            [5.8, 4.5, 4.5],
            [4.5, 5.8, 4.5],
            [5.8, 5.8, 4.5],
        ],
        dtype=np.float32,
    )
    vel_np = np.array(
        [
            [0.05, -0.02, 0.01],
            [-0.04, 0.03, -0.02],
            [0.02, 0.04, 0.01],
            [-0.03, -0.01, 0.04],
            [0.01, -0.03, -0.02],
            [-0.02, 0.02, 0.03],
            [0.03, 0.01, -0.04],
            [-0.01, -0.04, 0.02],
            [0.02, -0.01, 0.02],
            [-0.02, 0.01, -0.01],
            [0.01, 0.02, -0.02],
            [-0.02, -0.02, 0.01],
        ],
        dtype=np.float32,
    )
    cell = Cell.orthorhombic([10.0, 10.0, 10.0])
    lj = LennardJonesPotential(epsilon=0.5, sigma=1.1, cutoff=3.5)
    config = SimulationConfig(
        dt=0.002,
        steps=10,
        sample_interval=2,
        diagnostic_interval=2,
        retain_sampled_frames=False,
    )

    baseline = simulate_nvt(
        mx.array(coords_np),
        mx.array(vel_np),
        cell=cell,
        force_terms=lj,
        config=config,
        thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=42),
        reporters=None,
    )

    acc = OnlineContactAccumulator(
        ligand_indices=[8, 9, 10, 11],
        receptor_indices=[0, 1, 2, 3, 4, 5, 6, 7],
        receptor_residue_keys=(
            (0, "A", "RES", 1, ""),
            (0, "A", "RES", 1, ""),
            (0, "A", "RES", 2, ""),
            (0, "A", "RES", 2, ""),
            (1, "A", "RES", 1, ""),
            (1, "A", "RES", 1, ""),
            (1, "A", "RES", 2, ""),
            (1, "A", "RES", 2, ""),
        ),
        contact_cutoff=4.5,
        clash_cutoff=1.0,
        window_size=0,
    )
    with_reporter = simulate_nvt(
        mx.array(coords_np),
        mx.array(vel_np),
        cell=cell,
        force_terms=lj,
        config=config,
        thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=42),
        reporters=[acc],
    )

    # Bitwise identical simulation state and zero files written.
    assert with_reporter.final_state.step == baseline.final_state.step == 10
    np.testing.assert_array_equal(
        np.asarray(with_reporter.final_state.positions),
        np.asarray(baseline.final_state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(with_reporter.final_state.velocities),
        np.asarray(baseline.final_state.velocities),
    )
    np.testing.assert_array_equal(
        np.asarray(with_reporter.final_state.forces),
        np.asarray(baseline.final_state.forces),
    )
    assert list(tmp_path.iterdir()) == []

    summary = acc.summary()
    # Steps 0, 2, 4, 6, 8, 10 -> 6 sample events, diagnostic events ignored.
    assert summary.n_frames == 6
    assert summary.retained_steps == ()
    assert summary.retained_ligand_frames is None
    assert np.isfinite(summary.global_min_distance)
    assert summary.mean_contact_residue_count >= 0.0


def test_per_candidate_receptor_ensemble_empty_reference_and_all_stereo_failures():
    fix = _make_pocket_fixture()
    ref_rec = fix["receptor_coords"]
    ref_lig = fix["ligand_coords"]

    # Place ligand colliding with ref_rec[0] in the default receptor, while candidate "relaxed"
    # moves atom 0 and atom 1 slightly back so it becomes clash-free.
    tight_lig = ref_lig.copy()
    tight_lig[1] = ref_rec[0] + np.array([1.2, 0.0, 0.0])  # clashes with default rec[0]
    relaxed_rec = ref_rec.copy()
    relaxed_rec[0] = ref_rec[0] + np.array([-3.0, 0.0, 0.0])
    relaxed_rec[1] = ref_rec[1] + np.array([-3.0, 0.0, 0.0])

    panel = BlindPosePanel(
        receptor_coordinates=ref_rec,
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        candidates=(
            BlindPoseCandidate("rigid_clash", tight_lig),
            BlindPoseCandidate("relaxed_fit", tight_lig, receptor_coordinates=relaxed_rec),
        ),
        receptor_anchor_indices=[2, 3, 4, 5, 6, 7],
    )
    report = score_blind_pose_panel(panel, contact_cutoff=4.0, clash_cutoff=2.0)
    assert report.scores_by_id["rigid_clash"].clash_count > 0
    assert report.scores_by_id["relaxed_fit"].clash_count == 0
    assert report.ranked_scores[0].candidate_id == "relaxed_fit"

    view = evaluate_pose_decision_view(
        panel,
        reference_receptor_coordinates=ref_rec,
        reference_ligand_coordinates=ref_lig,
        screening_report=report,
    )
    entries = {e.candidate_id: e for e in view.entries}
    assert entries["rigid_clash"].clash_free is False
    assert entries["relaxed_fit"].clash_free is True
    assert entries["relaxed_fit"].anchor_rmsd < 1e-12

    # Reference with zero contacts within cutoff gives retention_fraction == 1.0 cleanly.
    far_ref_lig = ref_lig + np.array([40.0, 0.0, 0.0])
    view_empty_ref = evaluate_pose_decision_view(
        panel,
        reference_receptor_coordinates=ref_rec,
        reference_ligand_coordinates=far_ref_lig,
    )
    assert len(view_empty_ref.reference_contacts) == 0
    for entry in view_empty_ref.entries:
        assert entry.contacts.retention_fraction == pytest.approx(1.0)

    # When every candidate fails stereochemistry, best_rmsd_entry is None and all stay listed.
    inv_lig = _invert_small_rmsd_center(ref_lig)
    bad_panel = BlindPosePanel(
        receptor_coordinates=ref_rec,
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        candidates=(BlindPoseCandidate("only_inverted", inv_lig),),
        handed_centers=fix["handed_centers"],
    )
    bad_view = evaluate_pose_decision_view(
        bad_panel,
        reference_receptor_coordinates=ref_rec,
        reference_ligand_coordinates=ref_lig,
    )
    assert len(bad_view.entries) == 1
    assert bad_view.best_rmsd_entry is None
    assert bad_view.entries[0].stereochemistry_valid is False
    assert bad_view.entries[0].placement_rmsd is None


def test_online_contact_accumulator_edge_cases_and_validation():
    fix = _make_pocket_fixture()
    ref_rec = fix["receptor_coords"]
    ref_lig = fix["ligand_coords"]
    n_rec = len(ref_rec)
    n_lig = len(ref_lig)

    # Zero-frame summary and anchor-only mode (no reference_ligand).
    acc_anchor_only = OnlineContactAccumulator(
        ligand_indices=list(range(n_rec, n_rec + n_lig)),
        receptor_indices=list(range(n_rec)),
        receptor_residue_keys=fix["residue_keys"],
        reference_anchors=ref_rec,
        window_size=2,
        cell=np.diag([25.0, 25.0, 25.0]),
    )
    empty_sum = acc_anchor_only.summary()
    assert empty_sum.n_frames == 0
    assert empty_sum.global_min_distance == float("inf")
    assert empty_sum.mean_anchor_rmsd is None
    assert empty_sum.mean_placement_rmsd is None
    assert empty_sum.max_placement_rmsd is None
    assert empty_sum.retained_steps == ()
    assert empty_sum.retained_ligand_frames is not None
    assert empty_sum.retained_ligand_frames.shape == (0, n_lig, 3)

    # Observe Python list frame where whole ligand was shifted by one periodic box vector.
    shifted_frame = np.vstack([ref_rec, ref_lig + np.array([25.0, 0.0, -25.0])]).tolist()
    acc_anchor_only.observe_frame(shifted_frame, step=3)
    s1 = acc_anchor_only.summary()
    assert s1.n_frames == 1
    assert s1.mean_anchor_rmsd is not None and s1.mean_anchor_rmsd < 1e-12
    assert s1.mean_placement_rmsd is None
    assert s1.retained_steps == (3,)
    assert s1.retained_ligand_frames is not None
    np.testing.assert_allclose(s1.retained_ligand_frames[0], ref_lig, atol=1e-12)

    # Atom count change on a subsequent frame raises ValueError.
    with pytest.raises(ValueError, match="atom count changed"):
        acc_anchor_only.observe_frame(np.zeros((n_rec + n_lig + 1, 3), dtype=np.float64))

    # Selected NaN raises ValueError.
    nan_frame = np.vstack([ref_rec, ref_lig])
    nan_frame[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        acc_anchor_only.observe_frame(nan_frame)

    # steps length mismatch in consume raises ValueError.
    with pytest.raises(ValueError, match="steps"):
        acc_anchor_only.consume([shifted_frame], steps=[1, 2])

    # Constructor validation checks.
    with pytest.raises(ValueError, match="disjoint"):
        OnlineContactAccumulator(
            ligand_indices=[0, 1],
            receptor_indices=[1, 2],
            receptor_residue_keys=("A", "B"),
        )
    with pytest.raises(ValueError, match="reference_anchors"):
        OnlineContactAccumulator(
            ligand_indices=[2],
            receptor_indices=[0, 1],
            receptor_residue_keys=("A", "B"),
            reference_ligand=np.zeros((1, 3)),
        )
    with pytest.raises(ValueError, match="clash_cutoff"):
        OnlineContactAccumulator(
            ligand_indices=[2],
            receptor_indices=[0, 1],
            receptor_residue_keys=("A", "B"),
            contact_cutoff=2.0,
            clash_cutoff=3.0,
        )
    with pytest.raises(TypeError, match="integer"):
        OnlineContactAccumulator(
            ligand_indices=[2],
            receptor_indices=[0, 1],
            receptor_residue_keys=("A", "B"),
            window_size=True,  # type: ignore[arg-type]
        )


def test_4dw1_assembly_end_to_end_blind_screening_and_decision_view():
    """End-to-end 4DW1 biological-assembly acceptance workflow across assembly and pose_eval."""

    from pathlib import Path

    from mlx_atomistic.prep import expand_biological_assembly_from_file

    pdb_path = (
        Path(__file__).resolve().parents[1]
        / "notebooks"
        / "archive"
        / "atp-pocket-mlx-demo"
        / "data"
        / "4dw1_atp_bound_p2x4.pdb"
    )
    if not pdb_path.exists():
        pytest.skip("bundled 4DW1 PDB fixture is absent")

    assembly = expand_biological_assembly_from_file(pdb_path, biomolecule_id="1", heavy_only=True)
    rec_idx = assembly.select_indices(record_types=("ATOM",), heavy_only=True)
    lig_idx = assembly.select_indices(
        record_types=("HETATM",),
        heavy_only=True,
        operator_indices=(1,),
        chains=("A",),
        residue_names=("ATP",),
        residue_numbers=(508,),
    )
    assert rec_idx.size == 7344
    assert lig_idx.size == 31

    ref_rec = assembly.coordinates[rec_idx]
    ref_lig = assembly.coordinates[lig_idx]
    rec_keys = tuple(assembly.residue_keys[int(i)] for i in rec_idx)
    rec_elems = tuple(assembly.atoms[int(i)].element for i in rec_idx)
    lig_elems = tuple(assembly.atoms[int(i)].element for i in lig_idx)
    lig_names = tuple(assembly.atoms[int(i)].atom_name for i in lig_idx)
    ca_local = np.array(
        [pos for pos, idx in enumerate(rec_idx) if assembly.atoms[int(idx)].atom_name == "CA"],
        dtype=np.int64,
    )
    assert ca_local.size == 972

    # Build a joint rigid-body transform (rotation vector (0.33, -0.71, 0.26) rad + translation).
    rot_vec = np.array([0.33, -0.71, 0.26], dtype=np.float64)
    theta = float(np.linalg.norm(rot_vec))
    u = rot_vec / theta
    k_mat = np.array(
        [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]],
        dtype=np.float64,
    )
    rot_mat = np.eye(3) + np.sin(theta) * k_mat + (1.0 - np.cos(theta)) * (k_mat @ k_mat)
    shift = np.array([55.22, -3.54, 9.11], dtype=np.float64)

    transformed_rec = ref_rec @ rot_mat.T + shift
    transformed_lig = ref_lig @ rot_mat.T + shift
    shifted_lig = (ref_lig + np.array([3.0, 0.0, 0.0])) @ rot_mat.T + shift

    # Symmetry relabeling (swap O1G and O2G) and stereocenter inversion (reflect O2' across
    # C2'-C3'-C1' plane).
    name_to_idx = {name: i for i, name in enumerate(lig_names)}
    c2p, c3p, c1p, o2p = (
        name_to_idx["C2'"],
        name_to_idx["C3'"],
        name_to_idx["C1'"],
        name_to_idx["O2'"],
    )
    o1g, o2g = name_to_idx["O1G"], name_to_idx["O2G"]
    perm_swap = list(range(len(lig_names)))
    perm_swap[o1g], perm_swap[o2g] = o2g, o1g
    relabelled_lig = transformed_lig[perm_swap]

    plane_normal = np.cross(ref_lig[c3p] - ref_lig[c2p], ref_lig[c1p] - ref_lig[c2p])
    plane_normal /= np.linalg.norm(plane_normal)
    inv_ref_lig = ref_lig.copy()
    o2_vec = inv_ref_lig[o2p] - inv_ref_lig[c2p]
    inv_ref_lig[o2p] = inv_ref_lig[c2p] + o2_vec - 2.0 * np.dot(o2_vec, plane_normal) * plane_normal
    inverted_lig = inv_ref_lig @ rot_mat.T + shift

    panel = BlindPosePanel(
        receptor_coordinates=transformed_rec,
        receptor_residue_keys=rec_keys,
        receptor_elements=rec_elems,
        ligand_elements=lig_elems,
        candidates=(
            BlindPoseCandidate("native_rigid", transformed_lig),
            BlindPoseCandidate("shifted_3A", shifted_lig),
            BlindPoseCandidate("relabelled_O1G_O2G", relabelled_lig),
            BlindPoseCandidate("inverted_C2p", inverted_lig),
        ),
        correspondences=(tuple(range(len(lig_names))), tuple(perm_swap)),
        handed_centers=((c2p, c3p, c1p, o2p),),
        receptor_anchor_indices=ca_local,
    )

    report = score_blind_pose_panel(panel, contact_cutoff=4.0, clash_cutoff=2.0)
    permuted_report = score_blind_pose_panel(
        panel.permuted([3, 1, 0, 2]),
        contact_cutoff=4.0,
        clash_cutoff=2.0,
    )
    assert [s.candidate_id for s in permuted_report.ranked_scores] == [
        s.candidate_id for s in report.ranked_scores
    ]
    assert report.scores_by_id["shifted_3A"].clash_count > 0
    assert report.scores_by_id["native_rigid"].clash_count == 0
    assert report.scores_by_id["native_rigid"].score < report.scores_by_id["shifted_3A"].score

    view = evaluate_pose_decision_view(
        panel,
        reference_receptor_coordinates=ref_rec,
        reference_ligand_coordinates=ref_lig,
        screening_report=report,
        contact_cutoff=4.0,
        clash_cutoff=2.0,
    )
    assert len(view.reference_contacts) == 13
    by_id = {entry.candidate_id: entry for entry in view.entries}

    # Joint rigid transform recovers exact 0 RMSD and all 13 contacts (5 + 0 + 8).
    native = by_id["native_rigid"]
    assert native.stereochemistry_valid is True
    assert native.anchor_rmsd < 1e-12
    assert native.placement_rmsd is not None and native.placement_rmsd < 2e-13
    assert len(native.contacts.retained) == 13
    assert len(native.contacts.lost) == 0
    assert len(native.contacts.gained) == 0
    assert native.contacts.min_distance == pytest.approx(2.358, abs=0.01)

    # +3 A ligand-only translation gives exact 3.0 A placement RMSD, 9 retained, 4 lost, 2 gained.
    shifted = by_id["shifted_3A"]
    assert shifted.stereochemistry_valid is True
    assert shifted.placement_rmsd == pytest.approx(3.0, abs=1e-12)
    assert len(shifted.contacts.retained) == 9
    assert len(shifted.contacts.lost) == 4
    assert len(shifted.contacts.gained) == 2
    assert shifted.contacts.min_distance == pytest.approx(0.657, abs=0.01)
    assert shifted.clash_free is False

    # Symmetry-equivalent O1G/O2G relabeling recovers < 2e-13 RMSD.
    relabelled = by_id["relabelled_O1G_O2G"]
    assert relabelled.stereochemistry_valid is True
    assert relabelled.placement_rmsd is not None and relabelled.placement_rmsd < 2e-13

    # C2' stereocenter inversion is caught and retained in entries with placement_rmsd=None.
    inverted = by_id["inverted_C2p"]
    assert inverted.stereochemistry_valid is False
    assert inverted.placement_rmsd is None
    assert inverted.meets_rmsd_threshold is False
    assert inverted.stereochemistry_error is not None


def test_review_blocker_regressions_multichain_unwrap_containers_and_triclinic_admit(monkeypatch):
    """Regressions for multi-chain bond+group unwrap, nested containers, and triclinic admit."""

    from collections import deque

    from mlx_atomistic import _admission

    # 1. Multi-chain bonded dimer spanning > L/2 with molecule_bonds + unwrap_groups.
    box_l = 14.0
    cell_mat = np.diag([box_l, box_l, box_l])
    # Chain A has atoms 0..2, Chain B has atoms 3..6 (atom 6 sits at x = 9.0 > L/2 from atom 0),
    # and the ligand has atoms 7..9 sitting near the Chain A and Chain B interface.
    ref_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 1.5, 0.0],
            [3.5, 0.2, 1.5],
            [4.0, 2.0, 0.5],
            [5.8, 2.2, 1.8],
            [7.5, 1.0, 0.8],
            [9.0, 2.5, 1.2],
            [3.0, 2.5, 2.5],
            [4.2, 3.0, 2.5],
            [3.5, 2.0, 3.6],
        ],
        dtype=np.float64,
    )
    bonds = [(0, 1), (1, 2), (3, 4), (4, 5), (5, 6), (7, 8), (8, 9)]
    # Wrap Chain B by (-L, 0, 0), atom 6 by an extra (-L, 0, 0), and ligand by (0, +L, 0).
    wrapped = ref_coords.copy()
    wrapped[3:6] += np.array([-box_l, 0.0, 0.0])
    wrapped[6] += np.array([-2.0 * box_l, 0.0, 0.0])
    wrapped[7:10] += np.array([0.0, box_l, 0.0])

    acc = OnlineContactAccumulator(
        ligand_indices=[7, 8, 9],
        receptor_indices=[0, 1, 2, 3, 4, 5, 6],
        receptor_residue_keys=(
            (1, "A", "ALA", 1, ""),
            (1, "A", "ALA", 1, ""),
            (1, "A", "ALA", 1, ""),
            (2, "B", "GLY", 1, ""),
            (2, "B", "GLY", 1, ""),
            (2, "B", "GLY", 1, ""),
            (2, "B", "GLY", 2, ""),
        ),
        anchor_indices=[0, 1, 2, 3, 4, 5, 6],
        reference_anchors=ref_coords[:7],
        reference_ligand=ref_coords[7:10],
        molecule_bonds=bonds,
        unwrap_groups=[[0, 1, 2, 3, 4, 5, 6]],
        contact_cutoff=4.0,
        clash_cutoff=1.5,
        cell=cell_mat,
    )
    acc.observe_frame(wrapped)
    summary = acc.summary()
    assert summary.mean_anchor_rmsd is not None and summary.mean_anchor_rmsd < 1e-12
    assert summary.mean_placement_rmsd is not None and summary.mean_placement_rmsd < 1e-12

    # 2. Nested deque, set, and ndarray inside blind candidate metadata are audited and frozen.
    with pytest.raises(ValueError, match="forbidden reference-leak"):
        BlindPoseCandidate(
            "leak_deque",
            ref_coords[7:10],
            metadata={"ok": deque([{"native": True}])},
        )
    arr_val = np.array([1.0, 2.0], dtype=np.float64)
    cand = BlindPoseCandidate(
        "frozen_meta",
        ref_coords[7:10],
        metadata={"seq": deque([1, 2]), "tags": {"a", "b"}, "weights": arr_val},
    )
    arr_val[0] = 999.0
    assert cand.metadata["seq"] == (1, 2)
    assert cand.metadata["tags"] == frozenset({"a", "b"})
    assert cand.metadata["weights"][0] == 1.0
    assert cand.metadata["weights"].flags.writeable is False

    # Bool ndarray rows inside a Python list must still be rejected.
    with pytest.raises(TypeError, match="real numbers"):
        BlindPoseCandidate(
            "bool_row",
            [np.array([True, False, True]), np.array([1.0, 2.0, 3.0])],
        )

    # 3. Reporter with cell=None at init admits triclinic workspace once on first triclinic frame.
    admit_calls: list[int] = []
    real_admit = _admission.admit

    def spy_admit(planned_bytes: int = 0, *, additional_bytes: int = 0, **kwargs):
        admit_calls.append(int(additional_bytes))
        return real_admit(planned_bytes, additional_bytes=additional_bytes, **kwargs)

    monkeypatch.setattr(_admission, "admit", spy_admit)
    acc_lazy_tri = OnlineContactAccumulator(
        ligand_indices=[7, 8, 9],
        receptor_indices=[0, 1, 2, 3, 4, 5, 6],
        receptor_residue_keys=("A", "A", "A", "B", "B", "B", "C"),
        contact_cutoff=4.0,
        clash_cutoff=1.5,
        cell=None,
    )
    assert len(admit_calls) == 1
    triclinic = np.array(
        [[16.0, 0.0, 0.0], [4.0, 15.0, 0.0], [2.0, 3.0, 16.0]],
        dtype=np.float64,
    )
    acc_lazy_tri.observe_frame(ref_coords, cell=triclinic)
    assert len(admit_calls) == 2 and admit_calls[1] > 0
    # Second triclinic frame does not re-admit.
    acc_lazy_tri.observe_frame(ref_coords, cell=triclinic)
    assert len(admit_calls) == 2

    # 4. Failed frame 0 does not latch _expected_atoms.
    monkeypatch.setattr(_admission, "admit", real_admit)
    acc_atomic = OnlineContactAccumulator(
        ligand_indices=[3, 4],
        receptor_indices=[0, 1, 2],
        receptor_residue_keys=("A", "A", "A"),
        reference_anchors=ref_coords[:3],
    )
    collinear_bad = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="orientation"):
        acc_atomic.observe_frame(collinear_bad)
    assert acc_atomic._expected_atoms is None
    # Subsequent valid frame with different total atom count (7 vs 5) succeeds cleanly.
    valid_7 = np.vstack([ref_coords[:3], ref_coords[7:9], np.zeros((2, 3))])
    acc_atomic.observe_frame(valid_7)
    assert acc_atomic.n_frames == 1


def test_blind_candidate_metadata_immutability_and_anti_leak_hardening():
    """Blind metadata must freeze bytearray and reject object arrays and arbitrary objects."""

    coords = np.zeros((2, 3), dtype=np.float64)

    # bytearray is copied into immutable bytes so post-init mutation has no effect.
    raw_bytes = bytearray(b"pose-tag")
    cand = BlindPoseCandidate(
        "bytes_cand",
        coords,
        metadata={
            "blob": raw_bytes,
            "np_i": np.int64(7),
            "np_f": np.float64(2.5),
            "np_b": np.bool_(True),
            "np_s": np.str_("ok"),
            "empty": None,
        },
    )
    raw_bytes[:] = b"MUTATED!"
    assert type(cand.metadata["blob"]) is bytes
    assert cand.metadata["blob"] == b"pose-tag"
    assert cand.metadata["np_i"] == 7
    assert cand.metadata["np_f"] == pytest.approx(2.5)
    assert cand.metadata["np_b"] == np.bool_(True)
    assert cand.metadata["np_s"] == "ok"
    assert cand.metadata["empty"] is None

    # Object-dtype and void/structured NumPy arrays and scalars must be rejected.
    obj_arr = np.array([{"native": True}], dtype=object)
    struct_obj_arr = np.array(
        [(1, {"reference": coords})],
        dtype=[("id", "i4"), ("payload", "O")],
    )
    struct_void_arr = np.array([(1.0,)], dtype=[("native", "f8")])

    class _DuckMapping:
        def __getitem__(self, key: str):
            return key

        def keys(self):
            return ["native"]

    class _SneakyStr(str):
        pass

    class _CustomObj:
        def __init__(self, hidden):
            self.hidden = hidden

    rejected_values = [
        obj_arr,
        struct_obj_arr,
        struct_obj_arr[0],
        struct_void_arr,
        struct_void_arr[0],
        SimpleNamespace(native=True),
        _CustomObj(coords),
        _DuckMapping(),
        lambda: coords,
        memoryview(bytearray(b"abc")),
        _SneakyStr("clean"),
    ]
    for bad_val in rejected_values:
        with pytest.raises(TypeError):
            BlindPoseCandidate("bad_val", coords, metadata={"payload": bad_val})
        with pytest.raises(TypeError):
            BlindPoseCandidate("bad_nested", coords, metadata={"wrap": [bad_val]})


def test_blind_metadata_allows_benign_substring_keys_and_blocks_native_tokens():
    """Whole-token matching must accept alternative* keys while rejecting native tokens."""

    coords = np.zeros((2, 3), dtype=np.float64)
    benign = {
        "alternative": True,
        "alternative_conformer": 2,
        "alternativeConformer": "rotamer_b",
        "alternative2": 1.0,
        "combinative_score": -3.2,
        "refined": True,
    }
    cand = BlindPoseCandidate("benign_meta", coords, metadata=benign)
    assert cand.metadata["alternative"] is True
    assert cand.metadata["alternative_conformer"] == 2
    assert cand.metadata["alternativeConformer"] == "rotamer_b"

    for bad_key in (
        "native",
        "native_pose",
        "is_native",
        "nativePose",
        "isNative",
        "native2",
        "RMSDValue",
        "refcoords",
        "truepose",
    ):
        with pytest.raises(ValueError, match="forbidden reference-leak metadata key"):
            BlindPoseCandidate("bad_key", coords, metadata={bad_key: 1})


def test_array_bearing_dataclasses_support_safe_equality():
    """Array-bearing public dataclasses must compare cleanly with == and !=."""

    fix = _make_pocket_fixture()
    rec = fix["receptor_coords"]
    lig = fix["ligand_coords"]
    meta_a = {
        "weights": np.array([1.0, 2.0], dtype=np.float64),
        "nested": {"arr": np.array([3, 4], dtype=np.int64)},
        "pair": (np.array([5.0], dtype=np.float64), "ok"),
    }
    meta_b = {
        "weights": np.array([1.0, 2.0], dtype=np.float64),
        "nested": {"arr": np.array([3, 4], dtype=np.int64)},
        "pair": (np.array([5.0], dtype=np.float64), "ok"),
    }
    meta_diff = {
        "weights": np.array([1.0, 9.0], dtype=np.float64),
        "nested": {"arr": np.array([3, 4], dtype=np.int64)},
        "pair": (np.array([5.0], dtype=np.float64), "ok"),
    }

    cand1 = BlindPoseCandidate("c1", lig, receptor_coordinates=rec, metadata=meta_a)
    cand2 = BlindPoseCandidate("c1", lig.copy(), receptor_coordinates=rec.copy(), metadata=meta_b)
    cand_diff_meta = BlindPoseCandidate(
        "c1", lig.copy(), receptor_coordinates=rec.copy(), metadata=meta_diff
    )
    cand_diff_coords = BlindPoseCandidate("c1", lig + 0.5, receptor_coordinates=rec)
    assert cand1 == cand2
    assert cand1 != cand_diff_meta
    assert cand1 != cand_diff_coords
    assert (cand1 == "other") is False

    anchors = np.array([0, 2, 4, 6], dtype=np.int64)
    panel1 = BlindPosePanel(
        receptor_coordinates=rec,
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        candidates=(cand1,),
        handed_centers=fix["handed_centers"],
        receptor_anchor_indices=anchors,
    )
    panel2 = BlindPosePanel(
        receptor_coordinates=rec.copy(),
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        candidates=(cand2,),
        handed_centers=fix["handed_centers"],
        receptor_anchor_indices=anchors.copy(),
    )
    panel_diff = BlindPosePanel(
        receptor_coordinates=rec + 0.1,
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        candidates=(cand2,),
        handed_centers=fix["handed_centers"],
        receptor_anchor_indices=anchors.copy(),
    )
    assert panel1 == panel2
    assert panel1 != panel_diff
    assert (panel1 == "other") is False

    ctx1 = BlindScoringContext(
        receptor_coordinates=rec,
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        handed_centers=fix["handed_centers"],
        contact_cutoff=4.0,
        clash_cutoff=1.5,
    )
    ctx2 = BlindScoringContext(
        receptor_coordinates=rec.copy(),
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        handed_centers=fix["handed_centers"],
        contact_cutoff=4.0,
        clash_cutoff=1.5,
    )
    ctx_diff = BlindScoringContext(
        receptor_coordinates=rec + 1.0,
        receptor_residue_keys=fix["residue_keys"],
        receptor_elements=fix["receptor_elements"],
        ligand_elements=fix["ligand_elements"],
        handed_centers=fix["handed_centers"],
        contact_cutoff=4.0,
        clash_cutoff=1.5,
    )
    assert ctx1 == ctx2
    assert ctx1 != ctx_diff
    assert (ctx1 == "other") is False

    report1 = score_blind_pose_panel(panel1, contact_cutoff=4.0, clash_cutoff=1.5)
    view1 = evaluate_pose_decision_view(
        panel1,
        reference_receptor_coordinates=rec,
        reference_ligand_coordinates=lig,
        screening_report=report1,
        contact_cutoff=4.0,
        clash_cutoff=1.5,
    )
    view2 = evaluate_pose_decision_view(
        panel2,
        reference_receptor_coordinates=rec.copy(),
        reference_ligand_coordinates=lig.copy(),
        screening_report=report1,
        contact_cutoff=4.0,
        clash_cutoff=1.5,
    )
    view_shifted = evaluate_pose_decision_view(
        panel2,
        reference_receptor_coordinates=rec.copy(),
        reference_ligand_coordinates=lig + 0.5,
        screening_report=report1,
        contact_cutoff=4.0,
        clash_cutoff=1.5,
    )
    assert view1.entries[0] == view2.entries[0]
    assert view1.entries[0] != view_shifted.entries[0]
    assert (view1.entries[0] == "other") is False
    assert view1 == view2
    assert view1 != view_shifted
    assert (view1 == "other") is False

    combined = np.vstack([rec, lig])
    n_rec = rec.shape[0]
    n_lig = lig.shape[0]
    acc1 = OnlineContactAccumulator(
        ligand_indices=list(range(n_rec, n_rec + n_lig)),
        receptor_indices=list(range(n_rec)),
        receptor_residue_keys=fix["residue_keys"],
        window_size=2,
    )
    acc2 = OnlineContactAccumulator(
        ligand_indices=list(range(n_rec, n_rec + n_lig)),
        receptor_indices=list(range(n_rec)),
        receptor_residue_keys=fix["residue_keys"],
        window_size=2,
    )
    acc1.observe_frame(combined)
    acc2.observe_frame(combined.copy())
    sum1 = acc1.summary()
    sum2 = acc2.summary()
    assert sum1 == sum2
    acc2.observe_frame(combined + 0.5)
    assert sum1 != acc2.summary()
    assert (sum1 == "other") is False


def test_online_accumulator_admits_relative_pose_workspace_upfront(monkeypatch):
    """Upfront admission must include measure_relative_pose workspace when anchors are given."""

    from mlx_atomistic import _admission

    fix = _make_pocket_fixture()
    rec = fix["receptor_coords"]
    lig = fix["ligand_coords"]
    n_rec = rec.shape[0]
    n_lig = lig.shape[0]
    anchor_indices = [0, 2, 4, 6]
    n_anchors = len(anchor_indices)
    handed = fix["handed_centers"]
    n_centers = len(handed)

    admit_calls: list[int] = []
    real_admit = _admission.admit

    def spy_admit(planned_bytes: int = 0, *, additional_bytes: int = 0, **kwargs):
        admit_calls.append(int(additional_bytes))
        return real_admit(planned_bytes, additional_bytes=additional_bytes, **kwargs)

    monkeypatch.setattr(_admission, "admit", spy_admit)

    OnlineContactAccumulator(
        ligand_indices=list(range(n_rec, n_rec + n_lig)),
        receptor_indices=list(range(n_rec)),
        receptor_residue_keys=fix["residue_keys"],
        contact_cutoff=4.0,
        clash_cutoff=1.5,
    )
    OnlineContactAccumulator(
        ligand_indices=list(range(n_rec, n_rec + n_lig)),
        receptor_indices=list(range(n_rec)),
        receptor_residue_keys=fix["residue_keys"],
        anchor_indices=anchor_indices,
        reference_anchors=rec[anchor_indices],
        reference_ligand=lig,
        handed_centers=handed,
        contact_cutoff=4.0,
        clash_cutoff=1.5,
    )
    assert len(admit_calls) == 2
    expected_pose_bytes = 8 * (30 * n_anchors + 24 * n_lig + 64 * n_centers)
    assert admit_calls[1] - admit_calls[0] == expected_pose_bytes
