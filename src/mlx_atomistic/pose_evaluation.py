"""Blind pose screening, receptor-frame evaluation, and streaming contacts.

This module runs purely on the CPU in float64 without eagerly importing MLX,
MD, PME, or Metal kernels. It supports three workflows:

1. Blind candidate pose panels and order-invariant screening that structurally
   exclude reference coordinates, reference contacts, and answer labels.
2. Receptor-frame decision views built on proper-rotation Kabsch alignment of
   receptor anchors via `mlx_atomistic.relative_pose.measure_relative_pose`,
   with symmetry-aware RMSD, stereochemistry gating, and residue contact diffs.
3. Bounded-memory online contact accumulation usable on frame streams or as a
   non-perturbing MD `RuntimeReporter`.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._nearest_image import prepare_cell, shortest_images
from mlx_atomistic.relative_pose import (
    _MAX_COORDINATE,
    _MIN_SIGNED_VOLUME,
    _fit_anchors,
    _signed_volumes,
    measure_relative_pose,
)

if TYPE_CHECKING:
    from mlx_atomistic._md_state import ReporterEvent
    from mlx_atomistic.core import Cell

__all__ = [
    "FORBIDDEN_BLIND_METADATA_KEYS",
    "BlindPoseCandidate",
    "BlindPosePanel",
    "BlindPoseScore",
    "BlindScoringContext",
    "BlindScreeningReport",
    "ContactDifference",
    "OnlineContactAccumulator",
    "OnlineContactSummary",
    "PoseDecisionEntry",
    "PoseDecisionView",
    "ResidueContactSummary",
    "evaluate_pose_decision_view",
    "score_blind_pose_panel",
]

FORBIDDEN_BLIND_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "answer",
        "correct",
        "decoy",
        "ground_truth",
        "groundtruth",
        "label",
        "native",
        "oracle",
        "ref_contacts",
        "ref_coordinates",
        "ref_coords",
        "ref_ligand",
        "ref_pose",
        "ref_receptor",
        "ref_rmsd",
        "reference",
        "rmsd",
        "true_contacts",
        "true_coordinates",
        "true_coords",
        "true_pose",
        "true_rank",
        "truth",
    }
)

_FORBIDDEN_EXACT_TOKENS: frozenset[str] = frozenset({"ref"})
_HYDROGEN_SYMBOLS: frozenset[str] = frozenset({"H", "D", "T"})
_ACRONYM_BOUNDARY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z]+|[0-9]+")
_FORBIDDEN_TOKEN_SEQUENCES: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    sorted((entry, tuple(entry.split("_"))) for entry in FORBIDDEN_BLIND_METADATA_KEYS)
)

_BLOCK_PAIRS_ORTHO = 16_384
_BLOCK_PAIRS_TRICLINIC = 4_096
_LIGAND_BLOCK_MAX = 16
_TRICLINIC_BYTES_PER_PAIR = 1_664

_CONTACT_REWARD_PER_RESIDUE = -1.0
_CLASH_PAIR_PENALTY = 100.0
_CLASH_OVERLAP_WEIGHT = 200.0
_UNRESOLVED_STEREOCENTER_PENALTY = 50.0
_STEREO_FAILURE_SUBSTRING = "inverts or flattens a declared handed center"


@dataclass(frozen=True)
class _CellContext:
    """Prepared CPU float64 periodic imaging context."""

    matrix: np.ndarray
    inverse_matrix: np.ndarray
    ortho_lengths: np.ndarray | None
    basis: np.ndarray | None
    inverse_basis: np.ndarray | None
    min_height: float


@dataclass(frozen=True)
class _ContactEvaluation:
    """Internal result of one bounded ligand-receptor contact pass."""

    residue_summaries: dict[Hashable, ResidueContactSummary]
    clashing_residues: tuple[Hashable, ...]
    min_distance: float
    contact_pair_count: int
    clash_pair_count: int
    clash_overlap_sq_sum: float
    clean_contact_residue_count: int


@dataclass(frozen=True)
class _BondComponentPlan:
    """Precomputed spanning-tree and cycle checks for one bonded component."""

    tree_edges: tuple[tuple[int, int], ...]
    cycle_edges: tuple[tuple[int, int], ...]


def _array_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.array_equal(a, b))


def _optional_array_equal(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return _array_equal(a, b)


def _blind_value_equal(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and _array_equal(a, b)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if len(a) != len(b) or a.keys() != b.keys():
            return False
        return all(_blind_value_equal(a[key], b[key]) for key in a)
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(
            _blind_value_equal(left, right) for left, right in zip(a, b, strict=True)
        )
    return bool(a == b)


@dataclass(frozen=True)
class BlindPoseCandidate:
    """One blind candidate ligand pose without reference or answer fields.

    Attributes:
        candidate_id: Non-empty unique identifier for this candidate.
        ligand_coordinates: Read-only float64 ligand coordinates with shape
            ``(n_ligand_atoms, 3)``.
        receptor_coordinates: Optional read-only float64 receptor coordinates
            with shape ``(n_receptor_atoms, 3)`` for per-candidate receptor
            ensembles. When ``None``, the panel's shared receptor coordinates
            are used.
        metadata: Read-only mapping of non-leaking blind metadata. Keys
            matching `FORBIDDEN_BLIND_METADATA_KEYS` or the standalone token
            ``ref`` are rejected at construction time, including inside nested
            mappings.
    """

    candidate_id: str
    ligand_coordinates: np.ndarray
    receptor_coordinates: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        lig = _as_readonly_coords(self.ligand_coordinates, name="ligand_coordinates")
        rec = (
            None
            if self.receptor_coordinates is None
            else _as_readonly_coords(self.receptor_coordinates, name="receptor_coordinates")
        )
        frozen_meta = _validate_and_freeze_blind_metadata(self.metadata)
        object.__setattr__(self, "ligand_coordinates", lig)
        object.__setattr__(self, "receptor_coordinates", rec)
        object.__setattr__(self, "metadata", frozen_meta)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BlindPoseCandidate):
            return NotImplemented
        return (
            self.candidate_id == other.candidate_id
            and _array_equal(self.ligand_coordinates, other.ligand_coordinates)
            and _optional_array_equal(self.receptor_coordinates, other.receptor_coordinates)
            and _blind_value_equal(self.metadata, other.metadata)
        )


@dataclass(frozen=True)
class BlindPosePanel:
    """Blind pose-evaluation panel holding only candidate and receptor inputs.

    This container structurally excludes reference ligand coordinates,
    reference contacts, and ground-truth labels so blind screening cannot
    inspect withheld evaluation targets.

    Attributes:
        receptor_coordinates: Read-only float64 shared receptor coordinates
            with shape ``(n_receptor_atoms, 3)``.
        receptor_residue_keys: Tuple of hashable per-atom receptor residue
            identifiers of length ``n_receptor_atoms``. Supports assembly-aware
            5-tuples such as
            ``(operator_index, chain_id, residue_name, residue_number, insertion_code)``.
        receptor_elements: Tuple of non-empty element symbols of length
            ``n_receptor_atoms``.
        ligand_elements: Tuple of non-empty element symbols of length
            ``n_ligand_atoms``.
        candidates: Non-empty tuple of `BlindPoseCandidate` objects with unique
            ``candidate_id`` values and consistent atom counts.
        correspondences: Optional tuple of symmetry-equivalent atom index
            permutations of ``range(n_ligand_atoms)``.
        handed_centers: Tuple of declared stereocenter index quadruplets
            ``(center, n1, n2, n3)`` with four distinct valid ligand indices.
        receptor_anchor_indices: Optional read-only int64 array of distinct
            receptor atom indices used for receptor-frame alignment.
    """

    receptor_coordinates: np.ndarray
    receptor_residue_keys: tuple[Hashable, ...]
    receptor_elements: tuple[str, ...]
    ligand_elements: tuple[str, ...]
    candidates: tuple[BlindPoseCandidate, ...]
    correspondences: tuple[tuple[int, ...], ...] | None = None
    handed_centers: tuple[tuple[int, int, int, int], ...] = ()
    receptor_anchor_indices: np.ndarray | None = None

    def __post_init__(self) -> None:
        rec_coords = _as_readonly_coords(self.receptor_coordinates, name="receptor_coordinates")
        n_receptor = int(rec_coords.shape[0])
        residue_keys = _validate_residue_keys(
            self.receptor_residue_keys,
            expected_len=n_receptor,
            name="receptor_residue_keys",
        )
        rec_elements = _validate_elements(
            self.receptor_elements,
            expected_len=n_receptor,
            name="receptor_elements",
        )
        lig_elements = _validate_elements(
            self.ligand_elements,
            expected_len=None,
            name="ligand_elements",
        )
        n_ligand = len(lig_elements)

        if isinstance(self.candidates, (str, bytes, bytearray)) or not isinstance(
            self.candidates, Sequence
        ):
            raise TypeError("candidates must be a non-empty sequence of BlindPoseCandidate")
        if len(self.candidates) == 0:
            raise ValueError("candidates must contain at least one BlindPoseCandidate")

        seen_ids: set[str] = set()
        validated_candidates: list[BlindPoseCandidate] = []
        for idx, candidate in enumerate(self.candidates):
            if not isinstance(candidate, BlindPoseCandidate):
                raise TypeError(f"candidates[{idx}] must be a BlindPoseCandidate")
            if candidate.candidate_id in seen_ids:
                raise ValueError(f"duplicate candidate_id in panel: {candidate.candidate_id!r}")
            seen_ids.add(candidate.candidate_id)
            if candidate.ligand_coordinates.shape != (n_ligand, 3):
                raise ValueError(
                    f"candidates[{idx}] ligand_coordinates has shape "
                    f"{candidate.ligand_coordinates.shape}, expected ({n_ligand}, 3)"
                )
            if (
                candidate.receptor_coordinates is not None
                and candidate.receptor_coordinates.shape != (n_receptor, 3)
            ):
                raise ValueError(
                    f"candidates[{idx}] receptor_coordinates has shape "
                    f"{candidate.receptor_coordinates.shape}, expected ({n_receptor}, 3)"
                )
            validated_candidates.append(candidate)

        correspondences = (
            None
            if self.correspondences is None
            else _validate_correspondences(self.correspondences, n_ligand=n_ligand)
        )
        handed_centers = _validate_handed_centers(self.handed_centers, n_ligand=n_ligand)
        anchor_indices = (
            None
            if self.receptor_anchor_indices is None
            else _validate_distinct_indices(
                self.receptor_anchor_indices,
                n_atoms=n_receptor,
                name="receptor_anchor_indices",
            )
        )
        if anchor_indices is not None:
            anchor_indices.setflags(write=False)

        object.__setattr__(self, "receptor_coordinates", rec_coords)
        object.__setattr__(self, "receptor_residue_keys", residue_keys)
        object.__setattr__(self, "receptor_elements", rec_elements)
        object.__setattr__(self, "ligand_elements", lig_elements)
        object.__setattr__(self, "candidates", tuple(validated_candidates))
        object.__setattr__(self, "correspondences", correspondences)
        object.__setattr__(self, "handed_centers", handed_centers)
        object.__setattr__(self, "receptor_anchor_indices", anchor_indices)

    @property
    def n_receptor_atoms(self) -> int:
        """Number of receptor atoms in the panel."""

        return int(self.receptor_coordinates.shape[0])

    @property
    def n_ligand_atoms(self) -> int:
        """Number of ligand atoms in each candidate."""

        return len(self.ligand_elements)

    @property
    def n_candidates(self) -> int:
        """Number of blind candidates in the panel."""

        return len(self.candidates)

    def permuted(self, order: Sequence[int]) -> BlindPosePanel:
        """Return a new panel with candidates reordered by ``order``.

        Args:
            order: Permutation of ``range(self.n_candidates)`` giving the new
                candidate ordering.

        Returns:
            A new `BlindPosePanel` containing the same candidates in the
            requested order.

        Raises:
            TypeError: If ``order`` is not a sequence of integers.
            ValueError: If ``order`` is not a valid permutation of the
                candidate indices.
        """

        perm = _validate_permutation(order, length=len(self.candidates), name="order")
        reordered = tuple(self.candidates[idx] for idx in perm)
        return BlindPosePanel(
            receptor_coordinates=self.receptor_coordinates,
            receptor_residue_keys=self.receptor_residue_keys,
            receptor_elements=self.receptor_elements,
            ligand_elements=self.ligand_elements,
            candidates=reordered,
            correspondences=self.correspondences,
            handed_centers=self.handed_centers,
            receptor_anchor_indices=self.receptor_anchor_indices,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BlindPosePanel):
            return NotImplemented
        return (
            _array_equal(self.receptor_coordinates, other.receptor_coordinates)
            and self.receptor_residue_keys == other.receptor_residue_keys
            and self.receptor_elements == other.receptor_elements
            and self.ligand_elements == other.ligand_elements
            and self.candidates == other.candidates
            and self.correspondences == other.correspondences
            and self.handed_centers == other.handed_centers
            and _optional_array_equal(
                self.receptor_anchor_indices,
                other.receptor_anchor_indices,
            )
        )


@dataclass(frozen=True)
class BlindScoringContext:
    """Isolated single-candidate view passed to custom blind scorers.

    Exposes only the effective receptor geometry, atom metadata, stereocenter
    declarations, and distance cutoffs for one candidate. Sibling candidates
    and reference targets are absent by construction.

    Attributes:
        receptor_coordinates: Read-only float64 receptor coordinates for this
            candidate, shape ``(n_receptor_atoms, 3)``.
        receptor_residue_keys: Tuple of per-atom receptor residue keys.
        receptor_elements: Tuple of per-atom receptor element symbols.
        ligand_elements: Tuple of per-atom ligand element symbols.
        handed_centers: Tuple of declared ligand stereocenter quadruplets.
        contact_cutoff: Inclusive contact distance cutoff.
        clash_cutoff: Strict heavy-atom steric clash cutoff.
    """

    receptor_coordinates: np.ndarray
    receptor_residue_keys: tuple[Hashable, ...]
    receptor_elements: tuple[str, ...]
    ligand_elements: tuple[str, ...]
    handed_centers: tuple[tuple[int, int, int, int], ...]
    contact_cutoff: float
    clash_cutoff: float

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BlindScoringContext):
            return NotImplemented
        return (
            _array_equal(self.receptor_coordinates, other.receptor_coordinates)
            and self.receptor_residue_keys == other.receptor_residue_keys
            and self.receptor_elements == other.receptor_elements
            and self.ligand_elements == other.ligand_elements
            and self.handed_centers == other.handed_centers
            and self.contact_cutoff == other.contact_cutoff
            and self.clash_cutoff == other.clash_cutoff
        )


@dataclass(frozen=True)
class BlindPoseScore:
    """Deterministic blind screening score for one candidate pose.

    Attributes:
        candidate_id: Identifier of the scored candidate.
        score: Scalar blind score in float64 where lower values rank better.
        min_receptor_distance: Closest ligand-receptor interatomic distance.
        clash_count: Number of ligand-receptor heavy-atom pairs strictly below
            ``clash_cutoff``.
        contact_residue_count: Number of unique receptor residue groups with at
            least one atom pair within ``contact_cutoff``.
        contact_pair_count: Total ligand-receptor atom pairs within
            ``contact_cutoff``.
        unresolved_stereocenters: Indices into ``handed_centers`` whose
            absolute signed volume is below ``0.1``.
        components: Read-only mapping of additive score component values.
    """

    candidate_id: str
    score: float
    min_receptor_distance: float
    clash_count: int
    contact_residue_count: int
    contact_pair_count: int
    unresolved_stereocenters: tuple[int, ...]
    components: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        score_val = _validate_real_scalar(self.score, name="score", allow_inf=False)
        min_dist = _validate_real_scalar(
            self.min_receptor_distance,
            name="min_receptor_distance",
            allow_inf=True,
            min_value=0.0,
        )
        clash_cnt = _validate_nonnegative_int(self.clash_count, name="clash_count")
        res_cnt = _validate_nonnegative_int(
            self.contact_residue_count,
            name="contact_residue_count",
        )
        pair_cnt = _validate_nonnegative_int(self.contact_pair_count, name="contact_pair_count")
        if isinstance(self.unresolved_stereocenters, (str, bytes, bytearray)) or not isinstance(
            self.unresolved_stereocenters, Sequence
        ):
            raise TypeError("unresolved_stereocenters must be a sequence of integers")
        unresolved = tuple(
            _validate_nonnegative_int(item, name="unresolved_stereocenters")
            for item in self.unresolved_stereocenters
        )
        if not isinstance(self.components, Mapping):
            raise TypeError("components must be a mapping of string keys to real numbers")
        frozen_components: dict[str, float] = {}
        for key, value in self.components.items():
            if not isinstance(key, str):
                raise TypeError("components keys must be strings")
            frozen_components[key] = _validate_real_scalar(
                value,
                name=f"components[{key!r}]",
                allow_inf=False,
            )
        object.__setattr__(self, "score", score_val)
        object.__setattr__(self, "min_receptor_distance", min_dist)
        object.__setattr__(self, "clash_count", clash_cnt)
        object.__setattr__(self, "contact_residue_count", res_cnt)
        object.__setattr__(self, "contact_pair_count", pair_cnt)
        object.__setattr__(self, "unresolved_stereocenters", unresolved)
        object.__setattr__(self, "components", MappingProxyType(frozen_components))


@dataclass(frozen=True)
class BlindScreeningReport:
    """Order-invariant blind ranking report across a candidate panel.

    Attributes:
        ranked_scores: Tuple of `BlindPoseScore` entries sorted deterministically
            by ``(score, candidate_id)``.
        scores_by_id: Read-only mapping from ``candidate_id`` to its
            `BlindPoseScore`.
        contact_cutoff: Inclusive contact distance cutoff used for screening.
        clash_cutoff: Strict heavy-atom clash distance cutoff used for
            screening.
    """

    ranked_scores: tuple[BlindPoseScore, ...]
    scores_by_id: Mapping[str, BlindPoseScore]
    contact_cutoff: float
    clash_cutoff: float


@dataclass(frozen=True)
class ResidueContactSummary:
    """Summary of ligand contacts against one receptor residue group.

    Attributes:
        residue_key: Hashable receptor residue identifier.
        nearest_distance: Minimum interatomic distance between the ligand and
            atoms in this residue group.
        atom_pair_count: Total ligand-receptor atom pairs for this residue
            within the inclusive contact cutoff.
        nearest_ligand_index: Zero-based ligand atom index realizing
            ``nearest_distance``.
        nearest_receptor_index: Zero-based receptor atom index realizing
            ``nearest_distance``.
    """

    residue_key: Hashable
    nearest_distance: float
    atom_pair_count: int
    nearest_ligand_index: int
    nearest_receptor_index: int


@dataclass(frozen=True)
class ContactDifference:
    """Residue-level contact comparison between a candidate and a reference.

    Attributes:
        retained: Residue keys contacted in both the reference and the
            candidate within ``contact_cutoff``.
        lost: Residue keys contacted in the reference but absent in the
            candidate.
        gained: Residue keys contacted in the candidate but absent in the
            reference.
        clashing: Residue keys in the candidate with at least one heavy-atom
            distance strictly below ``clash_cutoff``.
        reference_contacts: Read-only mapping from contacted reference residue
            keys to `ResidueContactSummary`.
        candidate_contacts: Read-only mapping from contacted candidate residue
            keys to `ResidueContactSummary`.
        min_distance: Global closest ligand-receptor atom distance for the
            candidate.
        reference_min_distance: Global closest ligand-receptor atom distance
            for the reference pose.
        contact_pair_count: Total candidate ligand-receptor atom pairs within
            ``contact_cutoff``.
        clash_pair_count: Total candidate ligand-receptor heavy-atom pairs
            strictly below ``clash_cutoff``.
        retention_fraction: Fraction of reference contacted residues retained
            by the candidate, equal to ``1.0`` when the reference has no
            contacted residues.
    """

    retained: tuple[Hashable, ...]
    lost: tuple[Hashable, ...]
    gained: tuple[Hashable, ...]
    clashing: tuple[Hashable, ...]
    reference_contacts: Mapping[Hashable, ResidueContactSummary]
    candidate_contacts: Mapping[Hashable, ResidueContactSummary]
    min_distance: float
    reference_min_distance: float
    contact_pair_count: int
    clash_pair_count: int
    retention_fraction: float


@dataclass(frozen=True)
class PoseDecisionEntry:
    """Receptor-frame evaluation entry for one candidate pose.

    Attributes:
        candidate_id: Candidate identifier.
        rank: One-based blind rank when a `BlindScreeningReport` was provided,
            otherwise ``None``.
        blind_score: Blind screening score when a `BlindScreeningReport` was
            provided, otherwise ``None``.
        anchor_rmsd: Root-mean-square deviation of fitted receptor anchors.
        placement_rmsd: Symmetry-aware ligand RMSD in the reference receptor
            frame, or ``None`` if declared stereochemistry failed.
        stereochemistry_valid: Whether the candidate preserved all declared
            ligand stereocenters.
        stereochemistry_error: Diagnostic error string when stereochemistry
            failed, otherwise ``None``.
        correspondence: Winning read-only ligand index correspondence when
            stereochemistry is valid, otherwise ``None``.
        placed_ligand: Read-only float64 ligand coordinates transformed into
            the reference receptor frame via the receptor anchor fit, shape
            ``(n_ligand_atoms, 3)``.
        contacts: `ContactDifference` comparing candidate and reference
            receptor-ligand contacts.
        meets_rmsd_threshold: ``True`` when stereochemistry is valid and
            ``placement_rmsd < rmsd_threshold``.
        clash_free: ``True`` when ``contacts.clash_pair_count == 0``.
    """

    candidate_id: str
    rank: int | None
    blind_score: float | None
    anchor_rmsd: float
    placement_rmsd: float | None
    stereochemistry_valid: bool
    stereochemistry_error: str | None
    correspondence: np.ndarray | None
    placed_ligand: np.ndarray
    contacts: ContactDifference
    meets_rmsd_threshold: bool
    clash_free: bool

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PoseDecisionEntry):
            return NotImplemented
        return (
            self.candidate_id == other.candidate_id
            and self.rank == other.rank
            and self.blind_score == other.blind_score
            and self.anchor_rmsd == other.anchor_rmsd
            and self.placement_rmsd == other.placement_rmsd
            and self.stereochemistry_valid == other.stereochemistry_valid
            and self.stereochemistry_error == other.stereochemistry_error
            and _optional_array_equal(self.correspondence, other.correspondence)
            and _array_equal(self.placed_ligand, other.placed_ligand)
            and self.contacts == other.contacts
            and self.meets_rmsd_threshold == other.meets_rmsd_threshold
            and self.clash_free == other.clash_free
        )


@dataclass(frozen=True)
class PoseDecisionView:
    """Receptor-frame decision summary across a panel of candidate poses.

    Attributes:
        entries: Tuple of `PoseDecisionEntry` results ordered by blind rank
            when a screening report is supplied, or panel order otherwise.
        reference_contacts: Read-only mapping of reference residue contacts.
        contact_cutoff: Inclusive contact distance cutoff.
        clash_cutoff: Strict heavy-atom clash distance cutoff.
        rmsd_threshold: Placement RMSD pass threshold in the input length unit.
        top_ranked_entry: Rank-1 entry when a screening report was supplied,
            otherwise ``None``.
        best_rmsd_entry: Stereochemistry-valid entry with the lowest
            ``placement_rmsd``, or ``None`` if no entry is valid.
    """

    entries: tuple[PoseDecisionEntry, ...]
    reference_contacts: Mapping[Hashable, ResidueContactSummary]
    contact_cutoff: float
    clash_cutoff: float
    rmsd_threshold: float
    top_ranked_entry: PoseDecisionEntry | None
    best_rmsd_entry: PoseDecisionEntry | None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PoseDecisionView):
            return NotImplemented
        return (
            self.entries == other.entries
            and self.reference_contacts == other.reference_contacts
            and self.contact_cutoff == other.contact_cutoff
            and self.clash_cutoff == other.clash_cutoff
            and self.rmsd_threshold == other.rmsd_threshold
            and self.top_ranked_entry == other.top_ranked_entry
            and self.best_rmsd_entry == other.best_rmsd_entry
        )


@dataclass(frozen=True)
class OnlineContactSummary:
    """Bounded-memory summary of streamed ligand-receptor contact statistics.

    Attributes:
        n_frames: Number of frames observed so far.
        contact_cutoff: Inclusive contact distance cutoff.
        clash_cutoff: Strict clash distance cutoff.
        residue_contact_counts: Read-only mapping from contacted residue key to
            number of frames in which that residue had a contact.
        residue_contact_fractions: Read-only mapping from contacted residue key
            to ``count / n_frames``.
        residue_clash_counts: Read-only mapping from clashing residue key to
            number of frames in which that residue had a clash.
        residue_min_distances: Read-only mapping from contacted residue key to
            its minimum observed ligand-receptor distance across all frames.
        global_min_distance: Minimum ligand-receptor distance observed across
            all frames, or ``inf`` if no frames were observed.
        mean_contact_residue_count: Mean unique contacted residues per frame.
        mean_clash_pair_count: Mean clashing atom pairs per frame.
        mean_anchor_rmsd: Mean receptor anchor fit RMSD when reference anchors
            were supplied and at least one frame was observed, else ``None``.
        mean_placement_rmsd: Mean receptor-frame ligand placement RMSD over
            stereochemistry-valid frames when reference anchors and reference
            ligand were supplied, else ``None``.
        max_placement_rmsd: Maximum receptor-frame ligand placement RMSD over
            stereochemistry-valid frames, else ``None``.
        retained_steps: Tuple of frame step indices currently held in the
            bounded ring window. Always empty when ``window_size == 0``.
        retained_ligand_frames: Read-only float64 array of retained ligand
            frames with shape ``(len(retained_steps), n_ligand_atoms, 3)`` when
            ``window_size > 0``, or ``None`` when ``window_size == 0``.
        stereochemistry_failure_count: Number of observed frames that failed
            declared ligand stereocenter validation.
    """

    n_frames: int
    contact_cutoff: float
    clash_cutoff: float
    residue_contact_counts: Mapping[Hashable, int]
    residue_contact_fractions: Mapping[Hashable, float]
    residue_clash_counts: Mapping[Hashable, int]
    residue_min_distances: Mapping[Hashable, float]
    global_min_distance: float
    mean_contact_residue_count: float
    mean_clash_pair_count: float
    mean_anchor_rmsd: float | None
    mean_placement_rmsd: float | None
    max_placement_rmsd: float | None
    retained_steps: tuple[int, ...]
    retained_ligand_frames: np.ndarray | None
    stereochemistry_failure_count: int = 0

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OnlineContactSummary):
            return NotImplemented
        return (
            self.n_frames == other.n_frames
            and self.contact_cutoff == other.contact_cutoff
            and self.clash_cutoff == other.clash_cutoff
            and self.residue_contact_counts == other.residue_contact_counts
            and self.residue_contact_fractions == other.residue_contact_fractions
            and self.residue_clash_counts == other.residue_clash_counts
            and self.residue_min_distances == other.residue_min_distances
            and self.global_min_distance == other.global_min_distance
            and self.mean_contact_residue_count == other.mean_contact_residue_count
            and self.mean_clash_pair_count == other.mean_clash_pair_count
            and self.mean_anchor_rmsd == other.mean_anchor_rmsd
            and self.mean_placement_rmsd == other.mean_placement_rmsd
            and self.max_placement_rmsd == other.max_placement_rmsd
            and self.retained_steps == other.retained_steps
            and _optional_array_equal(
                self.retained_ligand_frames,
                other.retained_ligand_frames,
            )
            and self.stereochemistry_failure_count == other.stereochemistry_failure_count
        )


def _validate_real_scalar(
    value: Any,
    *,
    name: str,
    allow_inf: bool = False,
    min_value: float | None = None,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if np.isnan(result) or (not allow_inf and not isfinite(result)):
        raise ValueError(f"{name} must be finite")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be at least {min_value}")
    return result


def _validate_nonnegative_int(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _validate_cutoffs(contact_cutoff: Any, clash_cutoff: Any) -> tuple[float, float]:
    contact = _validate_real_scalar(
        contact_cutoff,
        name="contact_cutoff",
        allow_inf=False,
        min_value=0.0,
    )
    clash = _validate_real_scalar(
        clash_cutoff,
        name="clash_cutoff",
        allow_inf=False,
        min_value=0.0,
    )
    if clash > contact:
        raise ValueError("clash_cutoff must not exceed contact_cutoff")
    return contact, clash


def _as_readonly_coords(value: Any, *, name: str) -> np.ndarray:
    """Validate and copy coordinates into a read-only float64 ``(n, 3)`` array."""

    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 2D array or sequence of 3D coordinates")
    if hasattr(value, "shape"):
        raw = np.asarray(value)
    elif isinstance(value, Sequence):
        if len(value) == 0:
            raise ValueError(f"{name} must have shape (n, 3) with at least one row")
        for row in value:
            if isinstance(row, (str, bytes, bytearray)) or not isinstance(
                row, (Sequence, np.ndarray)
            ):
                raise ValueError(f"{name} must have shape (n, 3) with at least one row")
            if len(row) != 3:
                raise ValueError(f"{name} must have shape (n, 3) with at least one row")
            if isinstance(row, np.ndarray):
                if row.dtype == np.bool_:
                    raise TypeError(f"{name} must contain real numbers")
            elif any(isinstance(item, (bool, np.bool_)) for item in row):
                raise TypeError(f"{name} must contain real numbers")
        raw = np.asarray(value)
    else:
        raise TypeError(f"{name} must be a 2D array or sequence of 3D coordinates")

    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n, 3) with at least one row")
    if raw.dtype == np.bool_ or raw.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numbers")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    largest = max(float(np.max(arr)), -float(np.min(arr)))
    if not largest < _MAX_COORDINATE:
        raise ValueError(f"{name} must be finite and below {_MAX_COORDINATE:g} in magnitude")
    arr.setflags(write=False)
    return arr


def _has_token_subsequence(
    tokens: tuple[str, ...],
    target: tuple[str, ...],
) -> bool:
    width = len(target)
    if width == 0 or width > len(tokens):
        return False
    return any(tokens[idx : idx + width] == target for idx in range(len(tokens) - width + 1))


def _check_blind_metadata_key(key: Any, *, path: str) -> str:
    if not isinstance(key, str):
        raise TypeError(f"{path} metadata keys must be strings, got {type(key).__name__}")
    expanded = _ACRONYM_BOUNDARY_RE.sub(r"\1_\2", key)
    snake = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", expanded).strip().lower()
    tokens = tuple(_TOKEN_RE.findall(snake))
    for forbidden, forbidden_tokens in _FORBIDDEN_TOKEN_SEQUENCES:
        if _has_token_subsequence(tokens, forbidden_tokens):
            raise ValueError(
                f"forbidden reference-leak metadata key {key!r} at {path} "
                f"(matched {forbidden!r})"
            )
        if len(forbidden_tokens) > 1 and "".join(forbidden_tokens) in tokens:
            raise ValueError(
                f"forbidden reference-leak metadata key {key!r} at {path} "
                f"(matched {forbidden!r})"
            )
    for token in tokens:
        if token in _FORBIDDEN_EXACT_TOKENS:
            raise ValueError(
                f"forbidden reference-leak metadata key {key!r} at {path} "
                f"(matched token {token!r})"
            )
    return key


def _freeze_blind_value(value: Any, *, path: str) -> Any:
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, np.generic):
        if value.dtype.hasobject or isinstance(value, np.void) or value.dtype.kind == "V":
            raise TypeError(
                f"{path} cannot contain object or void NumPy scalars in blind metadata"
            )
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            checked = _check_blind_metadata_key(key, path=f"{path}.{key!r}")
            frozen[checked] = _freeze_blind_value(item, path=f"{path}.{checked}")
        return MappingProxyType(frozen)
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.kind == "V":
            raise TypeError(
                f"{path} cannot contain object or void NumPy arrays in blind metadata"
            )
        arr = np.array(value, copy=True)
        arr.setflags(write=False)
        return arr
    if isinstance(value, (str, bytes, memoryview)):
        raise TypeError(
            f"{path} contains unsupported blind metadata value of type {type(value).__name__}"
        )
    if isinstance(value, (Sequence, deque)):
        return tuple(_freeze_blind_value(item, path=f"{path}[{i}]") for i, item in enumerate(value))
    if isinstance(value, (set, frozenset)):
        return frozenset(
            _freeze_blind_value(item, path=f"{path}[{i}]") for i, item in enumerate(value)
        )
    raise TypeError(
        f"{path} contains unsupported blind metadata value of type {type(value).__name__}, "
        "expected an immutable scalar, non-object NumPy array, mapping, sequence, or set"
    )


def _validate_and_freeze_blind_metadata(metadata: Any) -> Mapping[str, Any]:
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    frozen: dict[str, Any] = {}
    for key, value in metadata.items():
        checked = _check_blind_metadata_key(key, path="metadata")
        frozen[checked] = _freeze_blind_value(value, path=f"metadata[{checked!r}]")
    return MappingProxyType(frozen)


def _normalize_residue_key(raw: Any, *, name: str) -> Hashable:
    if isinstance(raw, (bool, np.bool_)):
        raise TypeError(f"{name} must not contain booleans")
    if isinstance(raw, np.integer):
        return int(raw)
    if isinstance(raw, np.floating):
        val = float(raw)
        if not isfinite(val):
            raise ValueError(f"{name} must not contain non-finite floats")
        return val
    if isinstance(raw, float) and not isfinite(raw):
        raise ValueError(f"{name} must not contain non-finite floats")
    try:
        hash(raw)
    except TypeError:
        raise TypeError(f"{name} entries must be hashable") from None
    return raw


def _validate_residue_keys(
    keys: Any,
    *,
    expected_len: int,
    name: str,
) -> tuple[Hashable, ...]:
    if isinstance(keys, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 1D sequence of hashable residue keys")
    if isinstance(keys, np.ndarray):
        if keys.ndim != 1:
            raise ValueError(f"{name} must be 1D with length {expected_len}, got {keys.shape}")
        items: Sequence[Any] = keys.tolist()
    elif isinstance(keys, Sequence):
        items = keys
    else:
        raise TypeError(f"{name} must be a 1D sequence of hashable residue keys")
    if len(items) != expected_len:
        raise ValueError(f"{name} has length {len(items)}, expected {expected_len}")
    return tuple(_normalize_residue_key(item, name=name) for item in items)


def _validate_elements(
    elements: Any,
    *,
    expected_len: int | None,
    name: str,
) -> tuple[str, ...]:
    if isinstance(elements, (str, bytes, bytearray)) or not isinstance(elements, Sequence):
        raise TypeError(f"{name} must be a sequence of element symbol strings")
    if len(elements) == 0:
        raise ValueError(f"{name} must be non-empty")
    if expected_len is not None and len(elements) != expected_len:
        raise ValueError(f"{name} has length {len(elements)}, expected {expected_len}")
    normalized: list[str] = []
    for idx, symbol in enumerate(elements):
        if not isinstance(symbol, str) or not symbol.strip():
            raise TypeError(f"{name}[{idx}] must be a non-empty string")
        normalized.append(symbol.strip())
    return tuple(normalized)


def _heavy_mask(elements: Sequence[str] | None, *, n_atoms: int) -> np.ndarray:
    if elements is None:
        return np.ones(n_atoms, dtype=bool)
    return np.array(
        [symbol.strip().upper() not in _HYDROGEN_SYMBOLS for symbol in elements],
        dtype=bool,
    )


def _validate_distinct_indices(
    indices: Any,
    *,
    n_atoms: int | None,
    name: str,
) -> np.ndarray:
    if isinstance(indices, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence or array of integer indices")
    if isinstance(indices, np.ndarray):
        if indices.ndim != 1 or indices.size == 0:
            raise ValueError(f"{name} must be a non-empty 1D sequence of indices")
        if indices.dtype == np.bool_ or not np.issubdtype(indices.dtype, np.integer):
            raise TypeError(f"{name} must contain integers")
        arr = np.array(indices, dtype=np.int64, copy=True)
    elif isinstance(indices, Sequence):
        if len(indices) == 0:
            raise ValueError(f"{name} must be a non-empty 1D sequence of indices")
        if any(
            isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer))
            for item in indices
        ):
            raise TypeError(f"{name} must contain integers")
        arr = np.array(indices, dtype=np.int64, copy=True)
    else:
        raise TypeError(f"{name} must be a sequence or array of integer indices")

    if int(arr.min()) < 0:
        raise ValueError(f"{name} must contain nonnegative integers")
    if n_atoms is not None and int(arr.max()) >= n_atoms:
        raise ValueError(f"{name} must lie in [0, {n_atoms})")
    if np.unique(arr).size != arr.size:
        raise ValueError(f"{name} must contain distinct indices")
    return arr


def _validate_permutation(order: Any, *, length: int, name: str) -> tuple[int, ...]:
    if isinstance(order, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence of integers")
    if isinstance(order, np.ndarray):
        if order.ndim != 1 or order.size != length:
            raise ValueError(f"{name} must be a permutation of length {length}")
        if order.dtype == np.bool_ or not np.issubdtype(order.dtype, np.integer):
            raise TypeError(f"{name} must contain integers")
        values = [int(item) for item in order.tolist()]
    elif isinstance(order, Sequence):
        if len(order) != length:
            raise ValueError(f"{name} must be a permutation of length {length}")
        values = []
        for item in order:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise TypeError(f"{name} must contain integers")
            values.append(int(item))
    else:
        raise TypeError(f"{name} must be a sequence of integers")

    seen = [False] * length
    for idx in values:
        if idx < 0 or idx >= length or seen[idx]:
            raise ValueError(f"{name} must be a permutation of range({length})")
        seen[idx] = True
    return tuple(values)


def _validate_correspondences(
    correspondences: Any,
    *,
    n_ligand: int,
) -> tuple[tuple[int, ...], ...]:
    if isinstance(correspondences, (str, bytes, bytearray)) or not isinstance(
        correspondences, Sequence
    ):
        raise TypeError("correspondences must be a sequence of index permutations")
    if len(correspondences) == 0:
        raise ValueError("correspondences must contain at least one permutation")
    return tuple(
        _validate_permutation(item, length=n_ligand, name=f"correspondences[{idx}]")
        for idx, item in enumerate(correspondences)
    )


def _validate_handed_centers(
    handed_centers: Any,
    *,
    n_ligand: int,
) -> tuple[tuple[int, int, int, int], ...]:
    if isinstance(handed_centers, (str, bytes, bytearray)) or not isinstance(
        handed_centers, Sequence
    ):
        raise TypeError("handed_centers must be a sequence of 4-index tuples")
    validated: list[tuple[int, int, int, int]] = []
    for idx, center in enumerate(handed_centers):
        arr = _validate_distinct_indices(
            center,
            n_atoms=n_ligand,
            name=f"handed_centers[{idx}]",
        )
        if arr.size != 4:
            raise ValueError(f"handed_centers[{idx}] must contain 4 distinct indices")
        validated.append((int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3])))
    return tuple(validated)


def _prepare_cell_context(cell: Any | None) -> _CellContext | None:
    """Prepare a duck-typed periodic cell in pure CPU float64."""

    if cell is None:
        return None
    raw_matrix = cell.matrix if hasattr(cell, "matrix") else cell
    if isinstance(raw_matrix, (str, bytes, bytearray)):
        raise TypeError("cell must be a Cell, a 3x3 matrix, or None")
    arr = np.asarray(raw_matrix)
    if arr.shape != (3, 3):
        raise ValueError("cell matrix must have shape (3, 3)")
    if arr.dtype == np.bool_ or arr.dtype.kind not in "iuf":
        raise TypeError("cell matrix must contain real numbers")
    matrix = np.array(arr, dtype=np.float64, copy=True)
    if not np.isfinite(matrix).all():
        raise ValueError("cell matrix must be finite")
    volume = abs(float(np.linalg.det(matrix)))
    if not isfinite(volume) or volume <= 0.0:
        raise ValueError("cell volume must be finite and positive")
    inverse_matrix = np.linalg.inv(matrix)
    diag = np.diag(matrix)
    if np.all(matrix == np.diag(diag)) and np.all(diag > 0.0):
        lengths = diag.astype(np.float64, copy=True)
        min_height = float(np.min(lengths))
        for item in (matrix, inverse_matrix, lengths):
            item.setflags(write=False)
        return _CellContext(
            matrix=matrix,
            inverse_matrix=inverse_matrix,
            ortho_lengths=lengths,
            basis=None,
            inverse_basis=None,
            min_height=min_height,
        )
    basis, inverse_basis = prepare_cell(matrix)
    heights = 1.0 / np.linalg.norm(inverse_basis, axis=0)
    min_height = float(np.min(heights))
    for item in (matrix, inverse_matrix):
        item.setflags(write=False)
    return _CellContext(
        matrix=matrix,
        inverse_matrix=inverse_matrix,
        ortho_lengths=None,
        basis=basis,
        inverse_basis=inverse_basis,
        min_height=min_height,
    )


def _minimum_image_displacements(
    displacements: np.ndarray,
    cell_ctx: _CellContext | None,
) -> np.ndarray:
    """Return shortest periodic images of ``(..., 3)`` float64 displacements."""

    if cell_ctx is None:
        return displacements
    if cell_ctx.ortho_lengths is not None:
        frac = displacements / cell_ctx.ortho_lengths
        max_abs_frac = max(abs(float(np.min(frac))), abs(float(np.max(frac))))
        if not isfinite(max_abs_frac) or max_abs_frac >= 2**52:
            raise ValueError("coordinates are too far apart to image in float64")
        np.rint(frac, out=frac)
        frac *= cell_ctx.ortho_lengths
        return displacements - frac
    assert cell_ctx.basis is not None and cell_ctx.inverse_basis is not None
    return shortest_images(displacements, cell_ctx.basis, cell_ctx.inverse_basis)


def _encode_residue_keys(
    residue_keys: tuple[Hashable, ...],
) -> tuple[np.ndarray, list[Hashable]]:
    codes = np.empty(len(residue_keys), dtype=np.int64)
    unique_keys: list[Hashable] = []
    code_by_key: dict[Hashable, int] = {}
    for idx, key in enumerate(residue_keys):
        code = code_by_key.get(key)
        if code is None:
            code = len(unique_keys)
            code_by_key[key] = code
            unique_keys.append(key)
        codes[idx] = code
    return codes, unique_keys


def _iter_distance_blocks(
    ligand_coords: np.ndarray,
    receptor_coords: np.ndarray,
    *,
    cell_ctx: _CellContext | None,
) -> Iterator[tuple[int, int, int, int, np.ndarray]]:
    """Yield bounded float64 pairwise distance blocks ``(l0, l1, r0, r1, dist)``."""

    n_ligand = int(ligand_coords.shape[0])
    n_receptor = int(receptor_coords.shape[0])
    is_triclinic = cell_ctx is not None and cell_ctx.basis is not None
    pair_budget = _BLOCK_PAIRS_TRICLINIC if is_triclinic else _BLOCK_PAIRS_ORTHO
    l_step = min(n_ligand, _LIGAND_BLOCK_MAX)
    r_step = min(n_receptor, max(1, pair_budget // l_step))

    for l_start in range(0, n_ligand, l_step):
        l_stop = min(l_start + l_step, n_ligand)
        l_block = ligand_coords[l_start:l_stop]
        for r_start in range(0, n_receptor, r_step):
            r_stop = min(r_start + r_step, n_receptor)
            diff = receptor_coords[r_start:r_stop][None, :, :] - l_block[:, None, :]
            if cell_ctx is not None:
                diff = _minimum_image_displacements(diff, cell_ctx)
            with np.errstate(over="ignore", invalid="ignore"):
                np.multiply(diff, diff, out=diff)
                distances = np.sum(diff, axis=-1)
                del diff
                np.sqrt(distances, out=distances)
            if not np.isfinite(distances).all():
                raise ValueError("pair distances overflowed float64")
            yield l_start, l_stop, r_start, r_stop, distances


def _contact_workspace_bytes(
    n_ligand: int,
    n_receptor: int,
    *,
    is_triclinic: bool,
) -> int:
    pair_budget = _BLOCK_PAIRS_TRICLINIC if is_triclinic else _BLOCK_PAIRS_ORTHO
    block_pairs = min(n_ligand * n_receptor, pair_budget)
    block_scratch = 64 * block_pairs + (
        _TRICLINIC_BYTES_PER_PAIR * block_pairs if is_triclinic else 0
    )
    return 24 * (n_ligand + n_receptor) + 96 * n_receptor + block_scratch + 65_536


def _compute_ligand_receptor_contacts(
    ligand_coords: np.ndarray,
    receptor_coords: np.ndarray,
    *,
    residue_codes: np.ndarray,
    unique_residues: list[Hashable],
    ligand_heavy: np.ndarray,
    receptor_heavy: np.ndarray,
    contact_cutoff: float,
    clash_cutoff: float,
    cell_ctx: _CellContext | None = None,
) -> _ContactEvaluation:
    """Compute bounded-memory float64 contacts, clashes, and minimum distance."""

    global_min = float("inf")
    contact_pair_count = 0
    clash_pair_count = 0
    clash_overlap_sq_sum = 0.0

    # Per-residue trackers: code -> [nearest_dist, nearest_rec, nearest_lig, pair_count].
    contact_hits: dict[int, list[Any]] = {}
    # Per-clashing-residue trackers: code -> [nearest_heavy_dist, nearest_rec, nearest_lig].
    clash_hits: dict[int, list[Any]] = {}

    for l_start, l_stop, r_start, r_stop, distances in _iter_distance_blocks(
        ligand_coords,
        receptor_coords,
        cell_ctx=cell_ctx,
    ):
        block_min = float(np.min(distances))
        if block_min < global_min:
            global_min = block_min

        hit_l, hit_r = np.nonzero(distances <= contact_cutoff)
        n_hits = int(hit_l.size)
        if n_hits == 0:
            continue
        contact_pair_count += n_hits
        for idx in range(n_hits):
            ll = int(hit_l[idx])
            lr = int(hit_r[idx])
            dist = float(distances[ll, lr])
            lig_idx = l_start + ll
            rec_idx = r_start + lr
            code = int(residue_codes[rec_idx])
            prev = contact_hits.get(code)
            if prev is None:
                contact_hits[code] = [dist, rec_idx, lig_idx, 1]
            else:
                prev[3] += 1
                if dist < prev[0] or (
                    dist == prev[0] and (rec_idx, lig_idx) < (prev[1], prev[2])
                ):
                    prev[0] = dist
                    prev[1] = rec_idx
                    prev[2] = lig_idx

        if clash_cutoff > 0.0:
            l_heavy_block = ligand_heavy[l_start:l_stop]
            r_heavy_block = receptor_heavy[r_start:r_stop]
            if np.any(l_heavy_block) and np.any(r_heavy_block):
                clash_mask = (
                    (distances < clash_cutoff)
                    & l_heavy_block[:, None]
                    & r_heavy_block[None, :]
                )
                cl_l, cl_r = np.nonzero(clash_mask)
                n_clashes = int(cl_l.size)
                if n_clashes > 0:
                    clash_pair_count += n_clashes
                    clash_dists = distances[cl_l, cl_r]
                    overlaps = (clash_cutoff - clash_dists) / clash_cutoff
                    clash_overlap_sq_sum += float(np.sum(overlaps * overlaps))
                    for idx in range(n_clashes):
                        ll = int(cl_l[idx])
                        lr = int(cl_r[idx])
                        dist = float(distances[ll, lr])
                        lig_idx = l_start + ll
                        rec_idx = r_start + lr
                        code = int(residue_codes[rec_idx])
                        prev_c = clash_hits.get(code)
                        if prev_c is None:
                            clash_hits[code] = [dist, rec_idx, lig_idx]
                        elif dist < prev_c[0] or (
                            dist == prev_c[0] and (rec_idx, lig_idx) < (prev_c[1], prev_c[2])
                        ):
                            prev_c[0] = dist
                            prev_c[1] = rec_idx
                            prev_c[2] = lig_idx

    ordered_contacts = sorted(
        contact_hits.items(),
        key=lambda item: (item[1][0], item[1][1], item[1][2]),
    )
    residue_summaries: dict[Hashable, ResidueContactSummary] = {}
    for code, (dist, rec_idx, lig_idx, pair_count) in ordered_contacts:
        key = unique_residues[code]
        residue_summaries[key] = ResidueContactSummary(
            residue_key=key,
            nearest_distance=dist,
            atom_pair_count=pair_count,
            nearest_ligand_index=lig_idx,
            nearest_receptor_index=rec_idx,
        )

    ordered_clashes = sorted(
        clash_hits.items(),
        key=lambda item: (item[1][0], item[1][1], item[1][2]),
    )
    clashing_residues = tuple(unique_residues[code] for code, _ in ordered_clashes)
    clean_contact_count = sum(1 for code in contact_hits if code not in clash_hits)

    return _ContactEvaluation(
        residue_summaries=residue_summaries,
        clashing_residues=clashing_residues,
        min_distance=global_min,
        contact_pair_count=contact_pair_count,
        clash_pair_count=clash_pair_count,
        clash_overlap_sq_sum=clash_overlap_sq_sum,
        clean_contact_residue_count=clean_contact_count,
    )


def _unresolved_stereocenters(
    ligand_coords: np.ndarray,
    handed_centers: tuple[tuple[int, int, int, int], ...],
) -> tuple[int, ...]:
    if not handed_centers:
        return ()
    centers_arr = np.asarray(handed_centers, dtype=np.intp).reshape(-1, 4)
    volumes = _signed_volumes(ligand_coords, centers_arr)
    return tuple(int(idx) for idx in np.flatnonzero(np.abs(volumes) < _MIN_SIGNED_VOLUME))


def score_blind_pose_panel(
    panel: BlindPosePanel,
    *,
    scorer: Callable[[BlindScoringContext, BlindPoseCandidate], BlindPoseScore | float]
    | None = None,
    contact_cutoff: float = 4.0,
    clash_cutoff: float = 2.0,
) -> BlindScreeningReport:
    """Score and rank blind pose candidates independently of input ordering.

    Each candidate is evaluated in isolation using only its own coordinates,
    the panel receptor geometry, and the declared cutoffs. Withheld reference
    coordinates, reference contacts, and sibling candidates are never exposed.
    By default, screening applies a deterministic float64 geometric score that
    rewards clean unique contacted receptor residues within ``contact_cutoff``
    and strongly penalizes heavy-atom overlaps below ``clash_cutoff`` and
    unresolved stereocenters.

    Args:
        panel: Validated `BlindPosePanel` containing receptor geometry and
            blind candidates.
        scorer: Optional custom blind scoring callable receiving
            ``(BlindScoringContext, BlindPoseCandidate)`` and returning either
            a finite real score (lower is better) or a `BlindPoseScore`.
            Defaults to ``None`` to use the built-in geometric screen.
        contact_cutoff: Inclusive ligand-receptor contact cutoff in the input
            length unit. Defaults to ``4.0``.
        clash_cutoff: Strict heavy-atom steric clash cutoff in the input length
            unit. Defaults to ``2.0``.

    Returns:
        A `BlindScreeningReport` ordered deterministically by
        ``(score, candidate_id)``.

    Raises:
        TypeError: If ``panel``, ``scorer``, or cutoffs have invalid types, or
            if ``scorer`` returns an invalid value.
        ValueError: If cutoffs are invalid or a custom `BlindPoseScore` does
            not match the scored candidate ID.
        MemoryError: If shared compute admission refuses the workspace.
    """

    if not isinstance(panel, BlindPosePanel):
        raise TypeError("panel must be a BlindPosePanel")
    if scorer is not None and not callable(scorer):
        raise TypeError("scorer must be callable or None")
    contact_cut, clash_cut = _validate_cutoffs(contact_cutoff, clash_cutoff)

    workspace_bytes = _contact_workspace_bytes(
        panel.n_ligand_atoms,
        panel.n_receptor_atoms,
        is_triclinic=False,
    )
    _admission.admit(additional_bytes=workspace_bytes)

    residue_codes, unique_residues = _encode_residue_keys(panel.receptor_residue_keys)
    receptor_heavy = _heavy_mask(panel.receptor_elements, n_atoms=panel.n_receptor_atoms)
    ligand_heavy = _heavy_mask(panel.ligand_elements, n_atoms=panel.n_ligand_atoms)

    scores: list[BlindPoseScore] = []
    for candidate in panel.candidates:
        effective_receptor = (
            panel.receptor_coordinates
            if candidate.receptor_coordinates is None
            else candidate.receptor_coordinates
        )
        if scorer is not None:
            context = BlindScoringContext(
                receptor_coordinates=effective_receptor,
                receptor_residue_keys=panel.receptor_residue_keys,
                receptor_elements=panel.receptor_elements,
                ligand_elements=panel.ligand_elements,
                handed_centers=panel.handed_centers,
                contact_cutoff=contact_cut,
                clash_cutoff=clash_cut,
            )
            custom_result = scorer(context, candidate)
            if isinstance(custom_result, BlindPoseScore):
                if custom_result.candidate_id != candidate.candidate_id:
                    raise ValueError(
                        f"scorer returned candidate_id {custom_result.candidate_id!r}, "
                        f"expected {candidate.candidate_id!r}"
                    )
                scores.append(custom_result)
                continue
            custom_score = _validate_real_scalar(
                custom_result,
                name="scorer return value",
                allow_inf=False,
            )
            eval_res = _compute_ligand_receptor_contacts(
                candidate.ligand_coordinates,
                effective_receptor,
                residue_codes=residue_codes,
                unique_residues=unique_residues,
                ligand_heavy=ligand_heavy,
                receptor_heavy=receptor_heavy,
                contact_cutoff=contact_cut,
                clash_cutoff=clash_cut,
            )
            unresolved = _unresolved_stereocenters(
                candidate.ligand_coordinates,
                panel.handed_centers,
            )
            scores.append(
                BlindPoseScore(
                    candidate_id=candidate.candidate_id,
                    score=custom_score,
                    min_receptor_distance=eval_res.min_distance,
                    clash_count=eval_res.clash_pair_count,
                    contact_residue_count=len(eval_res.residue_summaries),
                    contact_pair_count=eval_res.contact_pair_count,
                    unresolved_stereocenters=unresolved,
                    components={"custom_score": custom_score},
                )
            )
            continue

        eval_res = _compute_ligand_receptor_contacts(
            candidate.ligand_coordinates,
            effective_receptor,
            residue_codes=residue_codes,
            unique_residues=unique_residues,
            ligand_heavy=ligand_heavy,
            receptor_heavy=receptor_heavy,
            contact_cutoff=contact_cut,
            clash_cutoff=clash_cut,
        )
        unresolved = _unresolved_stereocenters(
            candidate.ligand_coordinates,
            panel.handed_centers,
        )
        contact_reward = _CONTACT_REWARD_PER_RESIDUE * float(eval_res.clean_contact_residue_count)
        clash_pair_penalty = _CLASH_PAIR_PENALTY * float(eval_res.clash_pair_count)
        clash_overlap_penalty = _CLASH_OVERLAP_WEIGHT * eval_res.clash_overlap_sq_sum
        stereocenter_penalty = _UNRESOLVED_STEREOCENTER_PENALTY * float(len(unresolved))
        total_score = (
            contact_reward + clash_pair_penalty + clash_overlap_penalty + stereocenter_penalty
        )
        scores.append(
            BlindPoseScore(
                candidate_id=candidate.candidate_id,
                score=total_score,
                min_receptor_distance=eval_res.min_distance,
                clash_count=eval_res.clash_pair_count,
                contact_residue_count=len(eval_res.residue_summaries),
                contact_pair_count=eval_res.contact_pair_count,
                unresolved_stereocenters=unresolved,
                components={
                    "contact_reward": contact_reward,
                    "clash_pair_penalty": clash_pair_penalty,
                    "clash_overlap_penalty": clash_overlap_penalty,
                    "stereocenter_penalty": stereocenter_penalty,
                },
            )
        )

    ranked = tuple(sorted(scores, key=lambda item: (item.score, item.candidate_id)))
    by_id = MappingProxyType({item.candidate_id: item for item in ranked})
    return BlindScreeningReport(
        ranked_scores=ranked,
        scores_by_id=by_id,
        contact_cutoff=contact_cut,
        clash_cutoff=clash_cut,
    )


def _build_contact_difference(
    reference_eval: _ContactEvaluation,
    candidate_eval: _ContactEvaluation,
    *,
    reference_contacts_proxy: Mapping[Hashable, ResidueContactSummary],
) -> ContactDifference:
    ref_keys = reference_eval.residue_summaries
    cand_keys = candidate_eval.residue_summaries
    retained = tuple(key for key in ref_keys if key in cand_keys)
    lost = tuple(key for key in ref_keys if key not in cand_keys)
    gained = tuple(key for key in cand_keys if key not in ref_keys)
    retention_fraction = len(retained) / len(ref_keys) if ref_keys else 1.0
    return ContactDifference(
        retained=retained,
        lost=lost,
        gained=gained,
        clashing=candidate_eval.clashing_residues,
        reference_contacts=reference_contacts_proxy,
        candidate_contacts=MappingProxyType(dict(cand_keys)),
        min_distance=candidate_eval.min_distance,
        reference_min_distance=reference_eval.min_distance,
        contact_pair_count=candidate_eval.contact_pair_count,
        clash_pair_count=candidate_eval.clash_pair_count,
        retention_fraction=retention_fraction,
    )


def evaluate_pose_decision_view(
    panel: BlindPosePanel,
    *,
    reference_receptor_coordinates: Any,
    reference_ligand_coordinates: Any,
    screening_report: BlindScreeningReport | None = None,
    reference_anchor_indices: Sequence[int] | None = None,
    contact_cutoff: float = 4.0,
    clash_cutoff: float = 2.0,
    rmsd_threshold: float = 2.0,
) -> PoseDecisionView:
    """Evaluate a blind panel against a withheld reference in the receptor frame.

    Fits the receptor anchors onto ``reference_receptor_coordinates`` with a
    proper rotation using `mlx_atomistic.relative_pose.measure_relative_pose`,
    applies that receptor transform to each candidate ligand without ever
    fitting the ligand itself, checks declared ligand symmetries and
    stereocenters, and computes residue-level contact differences.

    Candidates that fail declared stereocenter checks remain in the returned
    entries with ``stereochemistry_valid=False``, ``placement_rmsd=None``,
    populated receptor-frame ``placed_ligand`` coordinates, and receptor-frame
    contact differences so failures stay in the evaluation denominator.

    Args:
        panel: Validated `BlindPosePanel` of blind candidate poses.
        reference_receptor_coordinates: Reference receptor coordinates with
            shape ``(panel.n_receptor_atoms, 3)``.
        reference_ligand_coordinates: Reference ligand coordinates with shape
            ``(panel.n_ligand_atoms, 3)`` in the reference receptor frame.
        screening_report: Optional `BlindScreeningReport` covering the same
            candidate IDs. When supplied, entries are ordered by blind rank and
            annotated with ``rank`` and ``blind_score``. Defaults to ``None``.
        reference_anchor_indices: Optional receptor atom indices used for the
            anchor fit. Defaults to ``panel.receptor_anchor_indices`` when set,
            or all receptor atoms otherwise.
        contact_cutoff: Inclusive contact distance cutoff in the input length
            unit. Defaults to ``4.0``.
        clash_cutoff: Strict heavy-atom clash distance cutoff in the input
            length unit. Defaults to ``2.0``.
        rmsd_threshold: Exclusive placement RMSD pass threshold in the input
            length unit. Defaults to ``2.0``.

    Returns:
        A `PoseDecisionView` summarizing receptor-frame RMSDs, stereochemistry
        status, and residue contact differences for every candidate.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If coordinate shapes, anchor indices, cutoffs, RMSD
            threshold, screening report candidate IDs, or reference anchor
            geometry are invalid.
        MemoryError: If shared compute admission refuses the workspace.
    """

    if not isinstance(panel, BlindPosePanel):
        raise TypeError("panel must be a BlindPosePanel")
    contact_cut, clash_cut = _validate_cutoffs(contact_cutoff, clash_cutoff)
    rmsd_thresh = _validate_real_scalar(
        rmsd_threshold,
        name="rmsd_threshold",
        allow_inf=False,
    )
    if rmsd_thresh <= 0.0:
        raise ValueError("rmsd_threshold must be positive")

    ref_receptor = _as_readonly_coords(
        reference_receptor_coordinates,
        name="reference_receptor_coordinates",
    )
    if ref_receptor.shape != (panel.n_receptor_atoms, 3):
        raise ValueError(
            f"reference_receptor_coordinates has shape {ref_receptor.shape}, "
            f"expected ({panel.n_receptor_atoms}, 3)"
        )
    ref_ligand = _as_readonly_coords(
        reference_ligand_coordinates,
        name="reference_ligand_coordinates",
    )
    if ref_ligand.shape != (panel.n_ligand_atoms, 3):
        raise ValueError(
            f"reference_ligand_coordinates has shape {ref_ligand.shape}, "
            f"expected ({panel.n_ligand_atoms}, 3)"
        )

    if reference_anchor_indices is not None:
        anchor_idx = _validate_distinct_indices(
            reference_anchor_indices,
            n_atoms=panel.n_receptor_atoms,
            name="reference_anchor_indices",
        )
    elif panel.receptor_anchor_indices is not None:
        anchor_idx = panel.receptor_anchor_indices
    else:
        anchor_idx = np.arange(panel.n_receptor_atoms, dtype=np.int64)

    candidates_by_id = {cand.candidate_id: cand for cand in panel.candidates}
    ordered_specs: list[tuple[BlindPoseCandidate, int | None, float | None]] = []
    if screening_report is not None:
        if not isinstance(screening_report, BlindScreeningReport):
            raise TypeError("screening_report must be a BlindScreeningReport or None")
        report_ids = {item.candidate_id for item in screening_report.ranked_scores}
        panel_ids = set(candidates_by_id)
        if len(screening_report.ranked_scores) != len(panel_ids) or report_ids != panel_ids:
            raise ValueError(
                "screening_report candidate IDs must match panel candidate IDs exactly"
            )
        for rank_idx, score_item in enumerate(screening_report.ranked_scores, start=1):
            ordered_specs.append(
                (candidates_by_id[score_item.candidate_id], rank_idx, score_item.score)
            )
    else:
        for cand in panel.candidates:
            ordered_specs.append((cand, None, None))

    workspace_bytes = (
        _contact_workspace_bytes(
            panel.n_ligand_atoms,
            panel.n_receptor_atoms,
            is_triclinic=False,
        )
        + 24 * panel.n_candidates * panel.n_ligand_atoms
        + 24 * (panel.n_receptor_atoms + panel.n_ligand_atoms)
    )
    _admission.admit(additional_bytes=workspace_bytes)

    residue_codes, unique_residues = _encode_residue_keys(panel.receptor_residue_keys)
    receptor_heavy = _heavy_mask(panel.receptor_elements, n_atoms=panel.n_receptor_atoms)
    ligand_heavy = _heavy_mask(panel.ligand_elements, n_atoms=panel.n_ligand_atoms)

    reference_eval = _compute_ligand_receptor_contacts(
        ref_ligand,
        ref_receptor,
        residue_codes=residue_codes,
        unique_residues=unique_residues,
        ligand_heavy=ligand_heavy,
        receptor_heavy=receptor_heavy,
        contact_cutoff=contact_cut,
        clash_cutoff=clash_cut,
    )
    reference_contacts_proxy = MappingProxyType(dict(reference_eval.residue_summaries))
    ref_anchors = ref_receptor[anchor_idx]
    handed_arg = panel.handed_centers if panel.handed_centers else None

    entries: list[PoseDecisionEntry] = []
    for candidate, rank, blind_score in ordered_specs:
        effective_receptor = (
            panel.receptor_coordinates
            if candidate.receptor_coordinates is None
            else candidate.receptor_coordinates
        )
        cand_anchors = effective_receptor[anchor_idx]
        try:
            pose = measure_relative_pose(
                anchors=cand_anchors,
                points=candidate.ligand_coordinates,
                reference_anchors=ref_anchors,
                reference_points=ref_ligand,
                correspondences=panel.correspondences,
                handed_centers=handed_arg,
            )
        except ValueError as exc:
            if _STEREO_FAILURE_SUBSTRING not in str(exc):
                raise
            rotation, center, ref_center, anchor_rmsd = _fit_anchors(cand_anchors, ref_anchors)
            placed_ligand = (candidate.ligand_coordinates - center) @ rotation.T + ref_center
            placed_ligand.setflags(write=False)
            placement_rmsd: float | None = None
            correspondence: np.ndarray | None = None
            stereo_valid = False
            stereo_error: str | None = str(exc)
        else:
            anchor_rmsd = pose.anchor_rmsd
            placement_rmsd = pose.placement_rmsd
            correspondence = pose.correspondence
            placed_ligand = pose.placed_points
            stereo_valid = True
            stereo_error = None

        candidate_eval = _compute_ligand_receptor_contacts(
            candidate.ligand_coordinates,
            effective_receptor,
            residue_codes=residue_codes,
            unique_residues=unique_residues,
            ligand_heavy=ligand_heavy,
            receptor_heavy=receptor_heavy,
            contact_cutoff=contact_cut,
            clash_cutoff=clash_cut,
        )
        contact_diff = _build_contact_difference(
            reference_eval,
            candidate_eval,
            reference_contacts_proxy=reference_contacts_proxy,
        )
        meets_rmsd = (
            stereo_valid
            and placement_rmsd is not None
            and placement_rmsd < rmsd_thresh
        )
        entries.append(
            PoseDecisionEntry(
                candidate_id=candidate.candidate_id,
                rank=rank,
                blind_score=blind_score,
                anchor_rmsd=anchor_rmsd,
                placement_rmsd=placement_rmsd,
                stereochemistry_valid=stereo_valid,
                stereochemistry_error=stereo_error,
                correspondence=correspondence,
                placed_ligand=placed_ligand,
                contacts=contact_diff,
                meets_rmsd_threshold=meets_rmsd,
                clash_free=contact_diff.clash_pair_count == 0,
            )
        )

    entries_tuple = tuple(entries)
    top_ranked = entries_tuple[0] if screening_report is not None and entries_tuple else None
    valid_entries = [
        entry
        for entry in entries_tuple
        if entry.stereochemistry_valid and entry.placement_rmsd is not None
    ]
    best_rmsd = (
        min(valid_entries, key=lambda entry: (float(entry.placement_rmsd), entry.candidate_id))
        if valid_entries
        else None
    )
    return PoseDecisionView(
        entries=entries_tuple,
        reference_contacts=reference_contacts_proxy,
        contact_cutoff=contact_cut,
        clash_cutoff=clash_cut,
        rmsd_threshold=rmsd_thresh,
        top_ranked_entry=top_ranked,
        best_rmsd_entry=best_rmsd,
    )


def _validate_bonds(molecule_bonds: Any) -> tuple[tuple[int, int], ...]:
    if isinstance(molecule_bonds, (str, bytes, bytearray)) or not isinstance(
        molecule_bonds, Sequence
    ):
        raise TypeError("molecule_bonds must be a sequence of (atom_i, atom_j) pairs")
    edges: list[tuple[int, int]] = []
    for idx, pair in enumerate(molecule_bonds):
        arr = _validate_distinct_indices(pair, n_atoms=None, name=f"molecule_bonds[{idx}]")
        if arr.size != 2:
            raise ValueError(f"molecule_bonds[{idx}] must contain exactly 2 distinct indices")
        edges.append((int(arr[0]), int(arr[1])))
    return tuple(edges)


def _validate_unwrap_groups(unwrap_groups: Any) -> tuple[tuple[int, ...], ...]:
    if isinstance(unwrap_groups, (str, bytes, bytearray)) or not isinstance(
        unwrap_groups, Sequence
    ):
        raise TypeError("unwrap_groups must be a sequence of atom-index sequences")
    groups: list[tuple[int, ...]] = []
    for idx, group in enumerate(unwrap_groups):
        arr = _validate_distinct_indices(group, n_atoms=None, name=f"unwrap_groups[{idx}]")
        groups.append(tuple(int(atom) for atom in arr.tolist()))
    return tuple(groups)


def _build_bond_plans(
    bonds: tuple[tuple[int, int], ...],
    active_atoms: set[int],
) -> tuple[set[int], tuple[_BondComponentPlan, ...], dict[int, int]]:
    """Build connected-component BFS plans touching any active atom."""

    if not bonds:
        return set(), (), {}
    adjacency: dict[int, list[int]] = {}
    for u, v in bonds:
        adjacency.setdefault(u, []).append(v)
        adjacency.setdefault(v, []).append(u)
    for neighbors in adjacency.values():
        neighbors.sort()

    visited: set[int] = set()
    kept_atoms: set[int] = set()
    raw_plans: list[tuple[list[tuple[int, int]], list[tuple[int, int]]]] = []
    comp_id_by_atom: dict[int, int] = {}

    for start in sorted(adjacency):
        if start in visited:
            continue
        queue: deque[int] = deque([start])
        visited.add(start)
        comp_nodes: list[int] = [start]
        parent_of: dict[int, int] = {start: -1}
        tree_edges: list[tuple[int, int]] = []
        tree_edge_set: set[tuple[int, int]] = set()
        while queue:
            node = queue.popleft()
            for nbr in adjacency[node]:
                if nbr not in visited:
                    visited.add(nbr)
                    parent_of[nbr] = node
                    comp_nodes.append(nbr)
                    tree_edges.append((node, nbr))
                    edge_key = (node, nbr) if node < nbr else (nbr, node)
                    tree_edge_set.add(edge_key)
                    queue.append(nbr)
        if not any(node in active_atoms for node in comp_nodes):
            continue
        comp_idx = len(raw_plans)
        for node in comp_nodes:
            kept_atoms.add(node)
            comp_id_by_atom[node] = comp_idx
        cycle_edges: list[tuple[int, int]] = []
        seen_cycles: set[tuple[int, int]] = set()
        for node in comp_nodes:
            for nbr in adjacency[node]:
                edge_key = (node, nbr) if node < nbr else (nbr, node)
                if edge_key not in tree_edge_set and edge_key not in seen_cycles:
                    seen_cycles.add(edge_key)
                    cycle_edges.append(edge_key)
        raw_plans.append((tree_edges, cycle_edges))

    plans = tuple(
        _BondComponentPlan(tree_edges=tuple(t_edges), cycle_edges=tuple(c_edges))
        for t_edges, c_edges in raw_plans
    )
    return kept_atoms, plans, comp_id_by_atom


def _extract_frame_subset(
    positions: Any,
    indices: np.ndarray,
    *,
    expected_atoms: int | None,
) -> tuple[np.ndarray, int]:
    """Copy only ``indices`` from a coordinate frame into CPU float64."""

    if isinstance(positions, (str, bytes, bytearray)):
        raise TypeError("positions must be a 2D array or sequence of 3D coordinates")
    if isinstance(positions, np.ndarray):
        if positions.ndim != 2 or positions.shape[0] == 0 or positions.shape[1] != 3:
            raise ValueError("positions must have shape (n_atoms, 3) with at least one atom")
        if positions.dtype == np.bool_ or positions.dtype.kind not in "iuf":
            raise TypeError("positions must contain real numbers")
        n_atoms = int(positions.shape[0])
        if expected_atoms is not None and n_atoms != expected_atoms:
            raise ValueError(
                f"frame atom count changed from {expected_atoms} to {n_atoms}"
            )
        if int(indices[-1]) >= n_atoms:
            raise ValueError(
                f"atom index {int(indices[-1])} is outside frame with {n_atoms} atoms"
            )
        subset = np.array(positions[indices], dtype=np.float64, copy=True)
    elif hasattr(positions, "shape"):
        shape = tuple(int(dim) for dim in positions.shape)
        if len(shape) != 2 or shape[0] == 0 or shape[1] != 3:
            raise ValueError("positions must have shape (n_atoms, 3) with at least one atom")
        n_atoms = shape[0]
        if expected_atoms is not None and n_atoms != expected_atoms:
            raise ValueError(
                f"frame atom count changed from {expected_atoms} to {n_atoms}"
            )
        if int(indices[-1]) >= n_atoms:
            raise ValueError(
                f"atom index {int(indices[-1])} is outside frame with {n_atoms} atoms"
            )
        arr = np.asarray(positions)
        if arr.dtype == np.bool_ or arr.dtype.kind not in "iuf":
            raise TypeError("positions must contain real numbers")
        subset = np.array(arr[indices], dtype=np.float64, copy=True)
        del arr
    elif isinstance(positions, Sequence):
        n_atoms = len(positions)
        if n_atoms == 0:
            raise ValueError("positions must have shape (n_atoms, 3) with at least one atom")
        if expected_atoms is not None and n_atoms != expected_atoms:
            raise ValueError(
                f"frame atom count changed from {expected_atoms} to {n_atoms}"
            )
        if int(indices[-1]) >= n_atoms:
            raise ValueError(
                f"atom index {int(indices[-1])} is outside frame with {n_atoms} atoms"
            )
        subset = np.empty((int(indices.size), 3), dtype=np.float64)
        for out_pos, atom_idx in enumerate(indices.tolist()):
            row = positions[atom_idx]
            if isinstance(row, (str, bytes, bytearray)) or not isinstance(
                row, (Sequence, np.ndarray)
            ):
                raise ValueError("positions must have shape (n_atoms, 3) with at least one atom")
            if len(row) != 3:
                raise ValueError("positions must have shape (n_atoms, 3) with at least one atom")
            for axis in range(3):
                item = row[axis]
                if isinstance(item, (bool, np.bool_)) or not isinstance(
                    item, (int, float, np.integer, np.floating)
                ):
                    raise TypeError("positions must contain real numbers")
                subset[out_pos, axis] = float(item)
    else:
        raise TypeError("positions must be a 2D array or sequence of 3D coordinates")

    if not np.isfinite(subset).all():
        raise ValueError("positions contains a non-finite selected coordinate")
    largest = max(float(np.max(subset)), -float(np.min(subset)))
    if not largest < _MAX_COORDINATE:
        raise ValueError(
            f"positions must be finite and below {_MAX_COORDINATE:g} in magnitude"
        )
    return subset, n_atoms


class OnlineContactAccumulator:
    """Bounded-memory online ligand-receptor contact and pose accumulator.

    Consumes frames either directly via `observe_frame` / `consume` or as an
    MD `RuntimeReporter` reacting to ``"sample"`` events. By default
    (``window_size=0``), no frame history is retained in memory. Setting
    ``window_size > 0`` enables a bounded ring buffer of the most recent
    ``window_size`` ligand frames.

    This accumulator never mutates incoming state arrays and never writes files
    to disk.

    Args:
        ligand_indices: Distinct nonnegative frame atom indices for the ligand.
        receptor_indices: Distinct nonnegative frame atom indices for the
            receptor, disjoint from ``ligand_indices``.
        receptor_residue_keys: Sequence of hashable residue keys aligned with
            ``receptor_indices``.
        contact_cutoff: Inclusive contact distance cutoff. Defaults to ``4.0``.
        clash_cutoff: Strict clash distance cutoff. Defaults to ``2.0``.
        ligand_elements: Optional element symbols aligned with
            ``ligand_indices``. When supplied, clash checks consider heavy
            atoms only. Defaults to ``None``.
        receptor_elements: Optional element symbols aligned with
            ``receptor_indices``. When supplied, clash checks consider heavy
            atoms only. Defaults to ``None``.
        anchor_indices: Optional frame atom indices used for receptor anchor
            alignment. Defaults to ``receptor_indices`` when
            ``reference_anchors`` is supplied.
        reference_anchors: Optional reference anchor coordinates with shape
            ``(n_anchors, 3)``. Defaults to ``None``.
        reference_ligand: Optional reference ligand coordinates with shape
            ``(n_ligand, 3)`` in the reference anchor frame. Requires
            ``reference_anchors``. Defaults to ``None``.
        correspondences: Optional symmetry-equivalent ligand permutations used
            when computing placement RMSD. Requires ``reference_ligand``.
            Defaults to ``None``.
        handed_centers: Optional ligand stereocenter quadruplets checked when
            computing placement RMSD. Requires ``reference_ligand``. Defaults
            to ``None``.
        molecule_bonds: Optional sequence of bonded ``(atom_i, atom_j)`` pairs
            used to unwrap molecules whole across periodic boundaries in CPU
            float64 before alignment and contact evaluation. Defaults to
            ``None``.
        unwrap_groups: Optional sequence of atom-index groups unwrapped whole
            relative to each group's first atom when periodic imaging is
            active. Defaults to ``None``.
        window_size: Maximum number of recent ligand frames to retain in a
            bounded ring buffer. Defaults to ``0`` (zero frame history).
        cell: Optional default periodic `Cell` or ``(3, 3)`` matrix used when a
            frame observation does not supply its own cell. Defaults to
            ``None``.
    """

    _needs_energy_by_term = False

    def __init__(
        self,
        *,
        ligand_indices: Sequence[int] | np.ndarray,
        receptor_indices: Sequence[int] | np.ndarray,
        receptor_residue_keys: Sequence[Hashable],
        contact_cutoff: float = 4.0,
        clash_cutoff: float = 2.0,
        ligand_elements: Sequence[str] | None = None,
        receptor_elements: Sequence[str] | None = None,
        anchor_indices: Sequence[int] | np.ndarray | None = None,
        reference_anchors: Any | None = None,
        reference_ligand: Any | None = None,
        correspondences: Sequence[Sequence[int]] | None = None,
        handed_centers: Sequence[Sequence[int]] | None = None,
        molecule_bonds: Sequence[tuple[int, int]] | None = None,
        unwrap_groups: Sequence[Sequence[int]] | None = None,
        window_size: int = 0,
        cell: Cell | np.ndarray | None = None,
    ) -> None:
        self._contact_cutoff, self._clash_cutoff = _validate_cutoffs(contact_cutoff, clash_cutoff)
        self._window_size = _validate_nonnegative_int(window_size, name="window_size")

        lig_idx = _validate_distinct_indices(ligand_indices, n_atoms=None, name="ligand_indices")
        rec_idx = _validate_distinct_indices(
            receptor_indices,
            n_atoms=None,
            name="receptor_indices",
        )
        if np.intersect1d(lig_idx, rec_idx).size > 0:
            raise ValueError("ligand_indices and receptor_indices must be disjoint")

        residue_keys = _validate_residue_keys(
            receptor_residue_keys,
            expected_len=int(rec_idx.size),
            name="receptor_residue_keys",
        )
        lig_els = (
            None
            if ligand_elements is None
            else _validate_elements(
                ligand_elements,
                expected_len=int(lig_idx.size),
                name="ligand_elements",
            )
        )
        rec_els = (
            None
            if receptor_elements is None
            else _validate_elements(
                receptor_elements,
                expected_len=int(rec_idx.size),
                name="receptor_elements",
            )
        )

        if reference_anchors is None:
            if anchor_indices is not None:
                raise ValueError("anchor_indices requires reference_anchors")
            if reference_ligand is not None:
                raise ValueError("reference_ligand requires reference_anchors")
            if correspondences is not None or handed_centers is not None:
                raise ValueError("correspondences and handed_centers require reference_ligand")
            ref_anchors: np.ndarray | None = None
            ref_ligand: np.ndarray | None = None
            anch_idx: np.ndarray | None = None
            valid_corresp: tuple[tuple[int, ...], ...] | None = None
            valid_handed: tuple[tuple[int, int, int, int], ...] = ()
        else:
            ref_anchors = _as_readonly_coords(reference_anchors, name="reference_anchors")
            if anchor_indices is None:
                anch_idx = rec_idx.copy()
            else:
                anch_idx = _validate_distinct_indices(
                    anchor_indices,
                    n_atoms=None,
                    name="anchor_indices",
                )
            if int(anch_idx.size) != int(ref_anchors.shape[0]):
                raise ValueError(
                    f"anchor_indices length ({int(anch_idx.size)}) must match "
                    f"reference_anchors rows ({int(ref_anchors.shape[0])})"
                )
            if reference_ligand is None:
                if correspondences is not None or handed_centers is not None:
                    raise ValueError(
                        "correspondences and handed_centers require reference_ligand"
                    )
                ref_ligand = None
                valid_corresp = None
                valid_handed = ()
            else:
                ref_ligand = _as_readonly_coords(reference_ligand, name="reference_ligand")
                if int(ref_ligand.shape[0]) != int(lig_idx.size):
                    raise ValueError(
                        f"reference_ligand rows ({int(ref_ligand.shape[0])}) must match "
                        f"ligand_indices length ({int(lig_idx.size)})"
                    )
                valid_corresp = (
                    None
                    if correspondences is None
                    else _validate_correspondences(correspondences, n_ligand=int(lig_idx.size))
                )
                valid_handed = (
                    ()
                    if handed_centers is None
                    else _validate_handed_centers(handed_centers, n_ligand=int(lig_idx.size))
                )
                if valid_handed:
                    centers_arr = np.asarray(valid_handed, dtype=np.intp).reshape(-1, 4)
                    ref_vols = _signed_volumes(ref_ligand, centers_arr)
                    if np.any(np.abs(ref_vols) < _MIN_SIGNED_VOLUME):
                        bad = int(np.argmin(np.abs(ref_vols)))
                        raise ValueError(
                            f"handed_centers[{bad}] is unresolved in reference_ligand"
                        )

        bonds = () if molecule_bonds is None else _validate_bonds(molecule_bonds)
        raw_groups = () if unwrap_groups is None else _validate_unwrap_groups(unwrap_groups)
        self._default_cell_ctx = _prepare_cell_context(cell)

        active_atoms: set[int] = set(lig_idx.tolist()) | set(rec_idx.tolist())
        if anch_idx is not None:
            active_atoms.update(anch_idx.tolist())
        bond_atoms, bond_plans_global, comp_id_by_atom = _build_bond_plans(bonds, active_atoms)

        kept_groups_global: list[tuple[int, ...]] = []
        group_atoms: set[int] = set()
        for group in raw_groups:
            if any(atom in active_atoms for atom in group):
                kept_groups_global.append(group)
                group_atoms.update(group)

        needed_atoms_sorted = np.array(
            sorted(active_atoms | bond_atoms | group_atoms),
            dtype=np.int64,
        )
        local_by_global = {
            int(global_idx): local_idx
            for local_idx, global_idx in enumerate(needed_atoms_sorted.tolist())
        }

        self._needed_atoms = needed_atoms_sorted
        self._ligand_local = np.array(
            [local_by_global[int(i)] for i in lig_idx.tolist()],
            dtype=np.int64,
        )
        self._receptor_local = np.array(
            [local_by_global[int(i)] for i in rec_idx.tolist()],
            dtype=np.int64,
        )
        self._anchor_local = (
            None
            if anch_idx is None
            else np.array(
                [local_by_global[int(i)] for i in anch_idx.tolist()],
                dtype=np.int64,
            )
        )
        self._shift_uses_receptor = (
            self._anchor_local is None
            or int(np.intersect1d(self._anchor_local, self._receptor_local).size) > 0
        )
        self._bond_plans = tuple(
            _BondComponentPlan(
                tree_edges=tuple(
                    (local_by_global[u], local_by_global[v]) for u, v in plan.tree_edges
                ),
                cycle_edges=tuple(
                    (local_by_global[u], local_by_global[v]) for u, v in plan.cycle_edges
                ),
            )
            for plan in bond_plans_global
        )
        comp_local_nodes: dict[int, list[int]] = {}
        for global_atom, comp_idx in comp_id_by_atom.items():
            comp_local_nodes.setdefault(comp_idx, []).append(local_by_global[global_atom])
        comp_local_arrays = {
            comp_idx: np.array(sorted(nodes), dtype=np.int64)
            for comp_idx, nodes in comp_local_nodes.items()
        }
        # Preserve internal bond shifts: unbonded members snap individually to root,
        # while bonded components shift uniformly as rigid units relative to root.
        local_groups: list[tuple[int, tuple[int, ...], tuple[tuple[int, np.ndarray], ...]]] = []
        for group in kept_groups_global:
            root = group[0]
            root_local = local_by_global[root]
            root_comp = comp_id_by_atom.get(root)
            unbonded_members: list[int] = []
            seen_comps: set[int] = set()
            if root_comp is not None:
                seen_comps.add(root_comp)
            bonded_comp_entries: list[tuple[int, np.ndarray]] = []
            for atom in group[1:]:
                atom_comp = comp_id_by_atom.get(atom)
                if atom_comp is None:
                    unbonded_members.append(local_by_global[atom])
                elif atom_comp not in seen_comps:
                    seen_comps.add(atom_comp)
                    bonded_comp_entries.append(
                        (local_by_global[atom], comp_local_arrays[atom_comp])
                    )
            if unbonded_members or bonded_comp_entries:
                local_groups.append(
                    (root_local, tuple(unbonded_members), tuple(bonded_comp_entries))
                )
        self._unwrap_groups = tuple(local_groups)

        self._residue_codes, self._unique_residues = _encode_residue_keys(residue_keys)
        self._ligand_heavy = _heavy_mask(lig_els, n_atoms=int(lig_idx.size))
        self._receptor_heavy = _heavy_mask(rec_els, n_atoms=int(rec_idx.size))
        self._reference_anchors = ref_anchors
        self._reference_ligand = ref_ligand
        self._correspondences = valid_corresp
        self._handed_centers = valid_handed

        is_triclinic = (
            self._default_cell_ctx is not None and self._default_cell_ctx.basis is not None
        )
        self._triclinic_admitted = is_triclinic
        self._triclinic_extra_bytes = max(
            0,
            _contact_workspace_bytes(
                int(lig_idx.size),
                int(rec_idx.size),
                is_triclinic=True,
            )
            - _contact_workspace_bytes(
                int(lig_idx.size),
                int(rec_idx.size),
                is_triclinic=False,
            ),
        )
        pose_workspace_bytes = (
            8
            * (
                30 * int(self._reference_anchors.shape[0])
                + 24 * int(lig_idx.size)
                + 64 * len(self._handed_centers)
            )
            if self._reference_anchors is not None
            else 0
        )
        workspace_bytes = (
            _contact_workspace_bytes(
                int(lig_idx.size),
                int(rec_idx.size),
                is_triclinic=is_triclinic,
            )
            + pose_workspace_bytes
            + 24 * int(self._needed_atoms.size)
            + 24 * self._window_size * int(lig_idx.size)
        )
        _admission.admit(additional_bytes=workspace_bytes)

        self._expected_atoms: int | None = None
        self._n_frames = 0
        self._residue_contact_counts: dict[Hashable, int] = {}
        self._residue_clash_counts: dict[Hashable, int] = {}
        self._residue_min_distances: dict[Hashable, float] = {}
        self._global_min_distance = float("inf")
        self._total_contact_residue_count = 0
        self._total_clash_pair_count = 0
        self._total_anchor_rmsd = 0.0
        self._total_placement_rmsd = 0.0
        self._valid_placement_count = 0
        self._max_placement_rmsd = 0.0
        self._stereochemistry_failure_count = 0
        self._retained_window: deque[tuple[int, np.ndarray]] | None = (
            deque(maxlen=self._window_size) if self._window_size > 0 else None
        )

    @property
    def n_frames(self) -> int:
        """Number of frames accumulated so far."""

        return self._n_frames

    @property
    def window_size(self) -> int:
        """Maximum number of retained ligand frames (``0`` means none)."""

        return self._window_size

    def _unwrap_local_positions(
        self,
        local_pos: np.ndarray,
        cell_ctx: _CellContext,
    ) -> np.ndarray:
        """Unwrap bonded components and unwrap groups using exact integer lattice shifts."""

        image_shifts = np.zeros((int(local_pos.shape[0]), 3), dtype=np.int64)
        for plan in self._bond_plans:
            for parent, child in plan.tree_edges:
                raw_diff = local_pos[child] - local_pos[parent]
                min_diff = _minimum_image_displacements(raw_diff[None, :], cell_ctx)[0]
                step = np.rint((min_diff - raw_diff) @ cell_ctx.inverse_matrix).astype(np.int64)
                image_shifts[child] = image_shifts[parent] + step
            for u, v in plan.cycle_edges:
                raw_diff = local_pos[v] - local_pos[u]
                min_diff = _minimum_image_displacements(raw_diff[None, :], cell_ctx)[0]
                step = np.rint((min_diff - raw_diff) @ cell_ctx.inverse_matrix).astype(np.int64)
                if np.any(image_shifts[u] + step != image_shifts[v]):
                    raise ValueError(
                        "a bonded molecule wraps across its own periodic image and "
                        "cannot be unwrapped to continuous coordinates"
                    )

        for root, unbonded_members, bonded_comps in self._unwrap_groups:
            if unbonded_members:
                member_arr = np.asarray(unbonded_members, dtype=np.int64)
                raw_diffs = local_pos[member_arr] - local_pos[root]
                min_diffs = _minimum_image_displacements(raw_diffs, cell_ctx)
                steps = np.rint((min_diffs - raw_diffs) @ cell_ctx.inverse_matrix).astype(np.int64)
                image_shifts[member_arr] = image_shifts[root] + steps
            for rep_local, comp_nodes in bonded_comps:
                root_pos = local_pos[root] + image_shifts[root] @ cell_ctx.matrix
                rep_pos = local_pos[rep_local] + image_shifts[rep_local] @ cell_ctx.matrix
                raw_diff = rep_pos - root_pos
                min_diff = _minimum_image_displacements(raw_diff[None, :], cell_ctx)[0]
                delta_shift = np.rint(
                    (min_diff - raw_diff) @ cell_ctx.inverse_matrix
                ).astype(np.int64)
                if np.any(delta_shift != 0):
                    image_shifts[comp_nodes] += delta_shift

        if np.any(image_shifts != 0):
            return local_pos + image_shifts @ cell_ctx.matrix
        return local_pos

    def _shift_ligand_to_receptor_image(
        self,
        ligand_pos: np.ndarray,
        reference_target: np.ndarray,
        cell_ctx: _CellContext,
    ) -> np.ndarray:
        """Shift a whole ligand by one exact lattice vector into the receptor image."""

        ligand_center = np.mean(ligand_pos, axis=0)
        deltas = ligand_center[None, :] - reference_target
        min_deltas = _minimum_image_displacements(deltas, cell_ctx)
        nearest_idx = int(np.argmin(np.sum(min_deltas * min_deltas, axis=-1)))
        shift_vec = np.rint(
            (min_deltas[nearest_idx] - deltas[nearest_idx]) @ cell_ctx.inverse_matrix
        ).astype(np.int64)
        if np.any(shift_vec != 0):
            return ligand_pos + shift_vec @ cell_ctx.matrix
        return ligand_pos

    def observe_frame(
        self,
        positions: Any,
        *,
        cell: Cell | np.ndarray | None = None,
        step: int | None = None,
    ) -> None:
        """Observe one coordinate frame without mutating the caller's array.

        Args:
            positions: Coordinate frame with shape ``(n_atoms, 3)``. Accepts
                NumPy arrays, Python sequences, or duck-typed array buffers.
            cell: Optional periodic `Cell` or ``(3, 3)`` matrix for this frame.
                Falls back to the accumulator's default cell when ``None``.
            step: Optional integer step label for bounded window retention.
                Defaults to the zero-based frame count.

        Raises:
            TypeError: If ``positions``, ``cell``, or ``step`` have invalid
                types.
            ValueError: If coordinate shapes, atom counts, finiteness, periodic
                winding, or alignment anchors are invalid.
        """

        resolved_step = (
            self._n_frames if step is None else _validate_nonnegative_int(step, name="step")
        )
        cell_ctx = self._default_cell_ctx if cell is None else _prepare_cell_context(cell)
        if cell_ctx is not None and cell_ctx.basis is not None and not self._triclinic_admitted:
            if self._triclinic_extra_bytes > 0:
                _admission.admit(additional_bytes=self._triclinic_extra_bytes)
            self._triclinic_admitted = True
        local_pos, n_atoms = _extract_frame_subset(
            positions,
            self._needed_atoms,
            expected_atoms=self._expected_atoms,
        )

        if cell_ctx is not None and (self._bond_plans or self._unwrap_groups):
            working_pos = self._unwrap_local_positions(local_pos, cell_ctx)
        else:
            working_pos = local_pos

        ligand_pos = working_pos[self._ligand_local]
        receptor_pos = working_pos[self._receptor_local]
        anchor_pos = (
            None if self._anchor_local is None else working_pos[self._anchor_local]
        )

        if cell_ctx is not None:
            image_target = (
                receptor_pos
                if self._shift_uses_receptor or anchor_pos is None
                else anchor_pos
            )
            ligand_pos = self._shift_ligand_to_receptor_image(
                ligand_pos,
                image_target,
                cell_ctx,
            )

        contact_eval = _compute_ligand_receptor_contacts(
            ligand_pos,
            receptor_pos,
            residue_codes=self._residue_codes,
            unique_residues=self._unique_residues,
            ligand_heavy=self._ligand_heavy,
            receptor_heavy=self._receptor_heavy,
            contact_cutoff=self._contact_cutoff,
            clash_cutoff=self._clash_cutoff,
            cell_ctx=cell_ctx,
        )

        frame_to_retain = ligand_pos
        if self._reference_anchors is not None:
            assert anchor_pos is not None
            if self._reference_ligand is not None:
                handed_arg = self._handed_centers if self._handed_centers else None
                try:
                    pose = measure_relative_pose(
                        anchors=anchor_pos,
                        points=ligand_pos,
                        reference_anchors=self._reference_anchors,
                        reference_points=self._reference_ligand,
                        correspondences=self._correspondences,
                        handed_centers=handed_arg,
                    )
                except ValueError as exc:
                    if _STEREO_FAILURE_SUBSTRING not in str(exc):
                        raise
                    rotation, center, ref_center, anchor_rmsd = _fit_anchors(
                        anchor_pos,
                        self._reference_anchors,
                    )
                    frame_to_retain = (ligand_pos - center) @ rotation.T + ref_center
                    self._total_anchor_rmsd += anchor_rmsd
                    self._stereochemistry_failure_count += 1
                else:
                    frame_to_retain = pose.placed_points
                    self._total_anchor_rmsd += pose.anchor_rmsd
                    self._total_placement_rmsd += pose.placement_rmsd
                    self._valid_placement_count += 1
                    if (
                        self._valid_placement_count == 1
                        or pose.placement_rmsd > self._max_placement_rmsd
                    ):
                        self._max_placement_rmsd = pose.placement_rmsd
            else:
                rotation, center, ref_center, anchor_rmsd = _fit_anchors(
                    anchor_pos,
                    self._reference_anchors,
                )
                frame_to_retain = (ligand_pos - center) @ rotation.T + ref_center
                self._total_anchor_rmsd += anchor_rmsd

        if self._expected_atoms is None:
            self._expected_atoms = n_atoms
        self._n_frames += 1
        if contact_eval.min_distance < self._global_min_distance:
            self._global_min_distance = contact_eval.min_distance
        self._total_contact_residue_count += len(contact_eval.residue_summaries)
        self._total_clash_pair_count += contact_eval.clash_pair_count

        for key, res_summary in contact_eval.residue_summaries.items():
            self._residue_contact_counts[key] = self._residue_contact_counts.get(key, 0) + 1
            prev_min = self._residue_min_distances.get(key)
            if prev_min is None or res_summary.nearest_distance < prev_min:
                self._residue_min_distances[key] = res_summary.nearest_distance
        for key in contact_eval.clashing_residues:
            self._residue_clash_counts[key] = self._residue_clash_counts.get(key, 0) + 1

        if self._retained_window is not None:
            retained_copy = np.array(frame_to_retain, dtype=np.float64, copy=True)
            retained_copy.setflags(write=False)
            self._retained_window.append((resolved_step, retained_copy))

    def consume(
        self,
        frames: Iterable[Any],
        *,
        cell: Cell | np.ndarray | None = None,
        steps: Iterable[int] | None = None,
    ) -> OnlineContactSummary:
        """Consume a stream of frames one at a time and return the summary.

        Args:
            frames: Iterable or generator of coordinate frames with shape
                ``(n_atoms, 3)``.
            cell: Optional periodic cell shared across the consumed frames.
                Defaults to ``None``.
            steps: Optional iterable of integer step labels aligned with
                ``frames``. Defaults to ``None``.

        Returns:
            An immutable `OnlineContactSummary` snapshot after consuming all
            frames.

        Raises:
            ValueError: If ``steps`` has a different length than ``frames``.
        """

        if steps is None:
            for frame in frames:
                self.observe_frame(frame, cell=cell)
            return self.summary()

        step_iter = iter(steps)
        sentinel = object()
        for frame in frames:
            step_val = next(step_iter, sentinel)
            if step_val is sentinel:
                raise ValueError("steps ended before frames")
            self.observe_frame(frame, cell=cell, step=step_val)
        if next(step_iter, sentinel) is not sentinel:
            raise ValueError("steps has more entries than frames")
        return self.summary()

    def __call__(self, event: ReporterEvent) -> None:
        """Observe one MD `ReporterEvent`, sampling only ``"sample"`` events.

        Args:
            event: Runtime reporter event emitted by an MD integrator.
        """

        if getattr(event, "event_type", None) != "sample":
            return
        state = event.state
        event_cell = getattr(event, "cell", None)
        self.observe_frame(
            state.positions,
            cell=event_cell,
            step=int(event.step),
        )

    def flush(self) -> None:
        """No-op flush hook matching the streaming MD reporter protocol."""

        return None

    def summary(self) -> OnlineContactSummary:
        """Return an immutable snapshot of accumulated contact statistics.

        Returns:
            An `OnlineContactSummary` with read-only mappings and optional
            bounded ring-buffer frames.
        """

        n = self._n_frames
        counts = dict(self._residue_contact_counts)
        fractions = {key: count / n for key, count in counts.items()} if n > 0 else {}
        clashes = dict(self._residue_clash_counts)
        min_dists = dict(self._residue_min_distances)
        mean_contacts = self._total_contact_residue_count / n if n > 0 else 0.0
        mean_clashes = self._total_clash_pair_count / n if n > 0 else 0.0
        mean_anchor = (
            self._total_anchor_rmsd / n
            if self._reference_anchors is not None and n > 0
            else None
        )
        mean_placement = (
            self._total_placement_rmsd / self._valid_placement_count
            if self._reference_ligand is not None and self._valid_placement_count > 0
            else None
        )
        max_placement = (
            self._max_placement_rmsd
            if self._reference_ligand is not None and self._valid_placement_count > 0
            else None
        )
        if self._retained_window is None:
            retained_steps: tuple[int, ...] = ()
            retained_frames: np.ndarray | None = None
        else:
            retained_steps = tuple(item[0] for item in self._retained_window)
            if self._retained_window:
                retained_frames = np.stack(
                    [item[1] for item in self._retained_window],
                    axis=0,
                )
            else:
                retained_frames = np.empty(
                    (0, int(self._ligand_local.size), 3),
                    dtype=np.float64,
                )
            retained_frames.setflags(write=False)

        return OnlineContactSummary(
            n_frames=n,
            contact_cutoff=self._contact_cutoff,
            clash_cutoff=self._clash_cutoff,
            residue_contact_counts=MappingProxyType(counts),
            residue_contact_fractions=MappingProxyType(fractions),
            residue_clash_counts=MappingProxyType(clashes),
            residue_min_distances=MappingProxyType(min_dists),
            global_min_distance=self._global_min_distance,
            mean_contact_residue_count=mean_contacts,
            mean_clash_pair_count=mean_clashes,
            mean_anchor_rmsd=mean_anchor,
            mean_placement_rmsd=mean_placement,
            max_placement_rmsd=max_placement,
            retained_steps=retained_steps,
            retained_ligand_frames=retained_frames,
            stereochemistry_failure_count=self._stereochemistry_failure_count,
        )
