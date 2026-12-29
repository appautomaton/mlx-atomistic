"""Multi-replica ensemble decorrelation, chromophore modes, and batched spectroscopy."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._autocorrelation import (
    autocorrelation,
    autocorrelation_bytes,
    conversion_bytes,
    series_length,
)
from mlx_atomistic.analysis import compute_dihedrals
from mlx_atomistic.qc._backend import bounded_qc_allocator, bounded_qc_cache
from mlx_atomistic.qc._ump2_metal import _gpu_gemm_fp32_nn
from mlx_atomistic.qc.photophysics import (
    _SIGMA_CM2_TO_EPSILON_M_INV_CM_INV,
    EV_NM_PRODUCT,
    SIGMA_EV_CM2_PREFACTOR,
    SpectrumResult,
    _as_real_f64_1d,
    _local_field_scales,
    _require_pos_float,
    _require_real_float,
)

__all__ = [
    "BatchedEnsembleSpectrumResult",
    "ChromophoreModeSpec",
    "ChromophoreModeSummary",
    "DecorrelatedEnsemble",
    "EnsembleFrameExcitation",
    "EnsembleStokesShiftResult",
    "ReplicaDecorrelationInfo",
    "ReplicaTrajectorySlice",
    "WeightedClusterResult",
    "cluster_weighted_conformers",
    "estimate_statistical_inefficiency",
    "evaluate_batched_ensemble_spectrum",
    "evaluate_ensemble_stokes_shift",
    "measure_chromophore_modes",
    "select_decorrelated_frames",
]

_PAIRWISE_RMSD_SCRATCH_CAP_BYTES: int = 32 << 20
_TORSION_CHECK_ROWS: int = 4096
_SPECTRUM_BATCH_CAP_BYTES: int = 64 << 20
_SPECTRUM_METAL_CACHE_LIMIT_BYTES: int = 64 << 20
# Largest error of the float32 route from its energy differences, relative to a line's peak.
_SPECTRUM_FP32_PEAK_ERROR: float = 1e-5
_DEFAULT_WAVELENGTH_GRID_POINTS: int = 512
_MEDOID_TIE_TOL: float = 1e-14
_CIRCULAR_ZERO_RESULTANT_TOL: float = 1e-14


def _require_nonblank_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        msg = f"{name} must be a nonblank string, got {value!r}"
        raise ValueError(msg)
    return value


def _require_int(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer >= {minimum}, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < minimum:
        msg = f"{name} must be >= {minimum}, got {out}"
        raise ValueError(msg)
    return out


def _as_readonly_f64_copy(value: object, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        msg = f"{name} must be a real numeric array, not str or bytes"
        raise ValueError(msg)
    if np.iscomplexobj(value):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    arr = np.array(raw, dtype=np.float64, copy=True, order="C")
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    arr.setflags(write=False)
    return arr


def _as_positive_weights(
    weights: Sequence[float] | np.ndarray,
    n_expected: int,
    name: str = "weights",
) -> np.ndarray:
    arr = _as_real_f64_1d(weights, name)
    if arr.shape[0] != n_expected:
        msg = f"{name} length ({arr.shape[0]}) must match frame count ({n_expected})"
        raise ValueError(msg)
    if bool(np.any(arr <= 0.0)):
        msg = f"{name} must contain strictly positive values"
        raise ValueError(msg)
    out = np.array(arr, dtype=np.float64, copy=True, order="C")
    out.setflags(write=False)
    return out


def _normalize_weights(weights: np.ndarray) -> tuple[np.ndarray, float]:
    total = float(math.fsum(weights))
    if not math.isfinite(total) or total <= 0.0:
        msg = "weights must have a finite strictly positive sum"
        raise ValueError(msg)
    norm = np.ascontiguousarray(weights / total, dtype=np.float64)
    norm.setflags(write=False)
    return norm, total


def _validate_index_tuples(
    tuples_in: Sequence[Sequence[int]],
    arity: int,
    name: str,
    *,
    allow_empty: bool = True,
) -> tuple[tuple[int, ...], ...]:
    if isinstance(tuples_in, (str, bytes)):
        msg = f"{name} must be a sequence of {arity}-tuples of atom indices"
        raise ValueError(msg)
    out: list[tuple[int, ...]] = []
    for entry in tuples_in:
        if isinstance(entry, (str, bytes)):
            msg = f"{name} entries must be {arity}-tuples of integers"
            raise ValueError(msg)
        items = tuple(entry)
        if len(items) != arity:
            msg = f"each entry in {name} must have length {arity}, got {len(items)}"
            raise ValueError(msg)
        validated = tuple(_require_int(idx, f"{name} index", minimum=0) for idx in items)
        if len(set(validated)) != arity:
            msg = f"atom indices within an entry of {name} must be distinct, got {validated}"
            raise ValueError(msg)
        out.append(validated)
    if not allow_empty and not out:
        msg = f"{name} must contain at least one entry"
        raise ValueError(msg)
    return tuple(out)


def _check_index_bounds(
    tuples_in: tuple[tuple[int, ...], ...],
    n_atoms: int,
    name: str,
) -> None:
    for entry in tuples_in:
        for idx in entry:
            if idx >= n_atoms:
                msg = f"{name} index {idx} is out of bounds for n_atoms={n_atoms}"
                raise ValueError(msg)


@dataclass(frozen=True)
class ReplicaTrajectorySlice:
    """Single-replica coordinate trajectory, scalar observable trace, and weights.

    Attributes:
        replica_id: Nonblank identifier for the independent replica.
        positions_angstrom: Read-only float64 array of atomic coordinates in
            Angstrom with shape ``(n_frames, n_atoms, 3)``.
        observable_trace: Read-only float64 array of shape ``(n_frames,)``
            holding the scalar observable used to estimate autocorrelation.
        weights: Optional read-only float64 array of strictly positive sampling
            weights with shape ``(n_frames,)``. When ``None``, uniform unit
            weights are implied.
    """

    replica_id: str
    positions_angstrom: np.ndarray
    observable_trace: np.ndarray
    weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        _require_nonblank_str(self.replica_id, "replica_id")
        pos = _as_readonly_f64_copy(self.positions_angstrom, "positions_angstrom")
        if pos.ndim != 3 or pos.shape[0] < 1 or pos.shape[1] < 1 or pos.shape[2] != 3:
            msg = (
                "positions_angstrom must have shape (n_frames, n_atoms, 3) with "
                f"n_frames >= 1 and n_atoms >= 1, got {pos.shape}"
            )
            raise ValueError(msg)

        obs = _as_readonly_f64_copy(self.observable_trace, "observable_trace")
        if obs.ndim != 1 or obs.shape[0] != pos.shape[0]:
            msg = (
                f"observable_trace must be 1D with length {pos.shape[0]}, "
                f"got shape {obs.shape}"
            )
            raise ValueError(msg)

        w_arr: np.ndarray | None
        if self.weights is None:
            w_arr = None
        else:
            w_arr = _as_positive_weights(self.weights, pos.shape[0], "weights")

        object.__setattr__(self, "positions_angstrom", pos)
        object.__setattr__(self, "observable_trace", obs)
        object.__setattr__(self, "weights", w_arr)

    @property
    def n_frames(self) -> int:
        """Number of trajectory frames in this replica slice."""

        return int(self.positions_angstrom.shape[0])

    @property
    def n_atoms(self) -> int:
        """Number of atoms per frame in this replica slice."""

        return int(self.positions_angstrom.shape[1])

    def __eq__(self, other: object) -> bool:
        """Compare two `ReplicaTrajectorySlice` records by exact value equality."""

        if not isinstance(other, ReplicaTrajectorySlice):
            return NotImplemented
        weights_equal = (
            (self.weights is None and other.weights is None)
            or (
                self.weights is not None
                and other.weights is not None
                and np.array_equal(self.weights, other.weights)
            )
        )
        return (
            self.replica_id == other.replica_id
            and np.array_equal(self.positions_angstrom, other.positions_angstrom)
            and np.array_equal(self.observable_trace, other.observable_trace)
            and weights_equal
        )


@dataclass(frozen=True)
class ReplicaDecorrelationInfo:
    """Per-replica burn-in, statistical inefficiency, and striding summary.

    Attributes:
        replica_id: Identifier of the source replica.
        n_raw_frames: Total frames present in the input replica slice.
        burn_in_frames: Number of initial frames discarded as equilibration.
        n_equilibrated_frames: Remaining post-burn-in frame count.
        statistical_inefficiency: Estimated statistical inefficiency ``g >= 1``.
        stride: Integer striding interval applied inside this replica.
        n_selected_frames: Number of decorrelated frames kept from this replica.
        effective_sample_size: Post-burn-in effective sample size ``n_eq / g``.
        selected_frame_indices: Zero-based frame indices kept from this replica.
    """

    replica_id: str
    n_raw_frames: int
    burn_in_frames: int
    n_equilibrated_frames: int
    statistical_inefficiency: float
    stride: int
    n_selected_frames: int
    effective_sample_size: float
    selected_frame_indices: tuple[int, ...]


@dataclass(frozen=True)
class DecorrelatedEnsemble:
    """Combined decorrelated ensemble assembled from independent replicas.

    Attributes:
        positions_angstrom: Read-only float64 coordinates of selected frames
            with shape ``(n_selected, n_atoms, 3)``.
        observable_values: Read-only float64 observable values at selected
            frames with shape ``(n_selected,)``.
        weights: Read-only float64 preserved raw sampling weights of selected
            frames with shape ``(n_selected,)``.
        normalized_weights: Read-only float64 normalized weights summing to
            ``1.0`` with shape ``(n_selected,)``.
        replica_ids: Per-frame source replica identifiers of length
            ``n_selected``.
        source_frame_indices: Read-only int64 zero-based indices into each
            frame's source replica with shape ``(n_selected,)``.
        replica_stats: Per-replica decorrelation summaries in input order.
        total_effective_sample_size: Sum of per-replica effective sample sizes.
        burn_in_fraction: Equilibration fraction discarded from each replica.
        min_stride: Minimum stride floor enforced per replica.
    """

    positions_angstrom: np.ndarray
    observable_values: np.ndarray
    weights: np.ndarray
    normalized_weights: np.ndarray
    replica_ids: tuple[str, ...]
    source_frame_indices: np.ndarray
    replica_stats: tuple[ReplicaDecorrelationInfo, ...]
    total_effective_sample_size: float
    burn_in_fraction: float
    min_stride: int

    @property
    def n_frames(self) -> int:
        """Total number of selected decorrelated frames across all replicas."""

        return int(self.positions_angstrom.shape[0])

    @property
    def n_atoms(self) -> int:
        """Number of atoms per frame."""

        return int(self.positions_angstrom.shape[1])

    @property
    def n_replicas(self) -> int:
        """Number of independent source replicas."""

        return len(self.replica_stats)

    def __eq__(self, other: object) -> bool:
        """Compare two `DecorrelatedEnsemble` records by exact value equality."""

        if not isinstance(other, DecorrelatedEnsemble):
            return NotImplemented
        return (
            self.replica_ids == other.replica_ids
            and self.replica_stats == other.replica_stats
            and self.total_effective_sample_size == other.total_effective_sample_size
            and self.burn_in_fraction == other.burn_in_fraction
            and self.min_stride == other.min_stride
            and np.array_equal(self.positions_angstrom, other.positions_angstrom)
            and np.array_equal(self.observable_values, other.observable_values)
            and np.array_equal(self.weights, other.weights)
            and np.array_equal(self.normalized_weights, other.normalized_weights)
            and np.array_equal(self.source_frame_indices, other.source_frame_indices)
        )


@dataclass(frozen=True)
class WeightedClusterResult:
    """Deterministic weight-preserving Kabsch-RMSD k-medoids clustering result.

    Attributes:
        medoid_frame_indices: Read-only int64 frame indices of cluster medoids
            with shape ``(n_clusters,)``, ordered by descending cluster weight.
        cluster_assignments: Read-only int64 cluster label in
            ``0 .. n_clusters - 1`` for every input frame with shape
            ``(n_frames,)``.
        cluster_weights: Read-only float64 exact sums of member frame weights
            with shape ``(n_clusters,)``.
        normalized_cluster_weights: Read-only float64 normalized cluster
            weights summing to ``1.0`` with shape ``(n_clusters,)``.
        within_cluster_rmsd_angstrom: Read-only float64 weighted RMSD in
            Angstrom of member frames relative to each cluster medoid with
            shape ``(n_clusters,)``.
        frame_to_medoid_rmsd_angstrom: Read-only float64 Kabsch RMSD in
            Angstrom from each frame to its assigned medoid with shape
            ``(n_frames,)``.
        n_iterations: Number of refinement iterations completed.
        converged: ``True`` if medoid identities stabilized before ``max_iter``.
    """

    medoid_frame_indices: np.ndarray
    cluster_assignments: np.ndarray
    cluster_weights: np.ndarray
    normalized_cluster_weights: np.ndarray
    within_cluster_rmsd_angstrom: np.ndarray
    frame_to_medoid_rmsd_angstrom: np.ndarray
    n_iterations: int
    converged: bool

    def __eq__(self, other: object) -> bool:
        """Compare two `WeightedClusterResult` records by exact value equality."""

        if not isinstance(other, WeightedClusterResult):
            return NotImplemented
        return (
            self.n_iterations == other.n_iterations
            and self.converged == other.converged
            and np.array_equal(self.medoid_frame_indices, other.medoid_frame_indices)
            and np.array_equal(self.cluster_assignments, other.cluster_assignments)
            and np.array_equal(self.cluster_weights, other.cluster_weights)
            and np.array_equal(
                self.normalized_cluster_weights, other.normalized_cluster_weights
            )
            and np.array_equal(
                self.within_cluster_rmsd_angstrom, other.within_cluster_rmsd_angstrom
            )
            and np.array_equal(
                self.frame_to_medoid_rmsd_angstrom, other.frame_to_medoid_rmsd_angstrom
            )
        )


@dataclass(frozen=True)
class ChromophoreModeSpec:
    """Atom-index specification for chromophore BLA, torsions, and pocket H-bonds.

    Attributes:
        single_bond_pairs: Nonempty tuple of ``(i, j)`` atom pairs defining
            nominally single conjugated bonds.
        double_bond_pairs: Nonempty tuple of ``(i, j)`` atom pairs defining
            nominally double conjugated bonds.
        torsion_quadruplets: Tuple of ``(i, j, k, l)`` atom quadruplets
            defining signed dihedral angles in degrees.
        hbond_donor_acceptor_pairs: Tuple of ``(donor, acceptor)`` heavy-atom
            index pairs defining pocket hydrogen-bond distances in Angstrom.
    """

    single_bond_pairs: tuple[tuple[int, int], ...]
    double_bond_pairs: tuple[tuple[int, int], ...]
    torsion_quadruplets: tuple[tuple[int, int, int, int], ...] = ()
    hbond_donor_acceptor_pairs: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        single = _validate_index_tuples(
            self.single_bond_pairs, 2, "single_bond_pairs", allow_empty=False
        )
        double = _validate_index_tuples(
            self.double_bond_pairs, 2, "double_bond_pairs", allow_empty=False
        )
        torsions = _validate_index_tuples(
            self.torsion_quadruplets, 4, "torsion_quadruplets", allow_empty=True
        )
        hbonds = _validate_index_tuples(
            self.hbond_donor_acceptor_pairs,
            2,
            "hbond_donor_acceptor_pairs",
            allow_empty=True,
        )
        object.__setattr__(self, "single_bond_pairs", single)
        object.__setattr__(self, "double_bond_pairs", double)
        object.__setattr__(self, "torsion_quadruplets", torsions)
        object.__setattr__(self, "hbond_donor_acceptor_pairs", hbonds)


@dataclass(frozen=True)
class ChromophoreModeSummary:
    """Per-frame and weighted ensemble diagnostics for chromophore internal modes.

    Attributes:
        n_frames: Number of evaluated coordinate frames.
        bla_angstrom: Read-only float64 bond-length alternation values
            ``mean(d_single) - mean(d_double)`` in Angstrom with shape
            ``(n_frames,)``.
        mean_bla_angstrom: Weighted ensemble mean of ``bla_angstrom``.
        std_bla_angstrom: Weighted ensemble standard deviation of
            ``bla_angstrom``.
        torsions_deg: Read-only float64 signed dihedral angles in
            ``(-180.0, 180.0]`` degrees with shape ``(n_frames, n_torsions)``.
        circular_mean_torsions_deg: Read-only float64 weighted circular mean
            angles in ``(-180.0, 180.0]`` degrees with shape ``(n_torsions,)``.
            Set to ``0.0`` when ``circular_resultant_length <= 1e-14``.
        circular_resultant_length: Read-only float64 weighted mean resultant
            length ``R`` in ``[0.0, 1.0]`` for each torsion with shape
            ``(n_torsions,)``. Values with ``R <= 1e-14`` are clamped to
            ``0.0`` to treat antipodal or symmetric zero-resultant ensembles
            deterministically.
        hbond_distances_angstrom: Read-only float64 heavy-atom ``D...A``
            distances in Angstrom with shape ``(n_frames, n_hbonds)``.
        mean_hbond_distances_angstrom: Read-only float64 weighted mean
            hydrogen-bond distances in Angstrom with shape ``(n_hbonds,)``.
        std_hbond_distances_angstrom: Read-only float64 weighted standard
            deviations of hydrogen-bond distances with shape ``(n_hbonds,)``.
        single_bond_lengths_angstrom: Read-only float64 single-bond distances
            in Angstrom with shape ``(n_frames, n_single)``.
        double_bond_lengths_angstrom: Read-only float64 double-bond distances
            in Angstrom with shape ``(n_frames, n_double)``.
    """

    n_frames: int
    bla_angstrom: np.ndarray
    mean_bla_angstrom: float
    std_bla_angstrom: float
    torsions_deg: np.ndarray
    circular_mean_torsions_deg: np.ndarray
    circular_resultant_length: np.ndarray
    hbond_distances_angstrom: np.ndarray
    mean_hbond_distances_angstrom: np.ndarray
    std_hbond_distances_angstrom: np.ndarray
    single_bond_lengths_angstrom: np.ndarray
    double_bond_lengths_angstrom: np.ndarray

    def __eq__(self, other: object) -> bool:
        """Compare two `ChromophoreModeSummary` records by exact value equality."""

        if not isinstance(other, ChromophoreModeSummary):
            return NotImplemented
        return (
            self.n_frames == other.n_frames
            and self.mean_bla_angstrom == other.mean_bla_angstrom
            and self.std_bla_angstrom == other.std_bla_angstrom
            and np.array_equal(self.bla_angstrom, other.bla_angstrom)
            and np.array_equal(self.torsions_deg, other.torsions_deg)
            and np.array_equal(
                self.circular_mean_torsions_deg, other.circular_mean_torsions_deg
            )
            and np.array_equal(
                self.circular_resultant_length, other.circular_resultant_length
            )
            and np.array_equal(
                self.hbond_distances_angstrom, other.hbond_distances_angstrom
            )
            and np.array_equal(
                self.mean_hbond_distances_angstrom, other.mean_hbond_distances_angstrom
            )
            and np.array_equal(
                self.std_hbond_distances_angstrom, other.std_hbond_distances_angstrom
            )
            and np.array_equal(
                self.single_bond_lengths_angstrom, other.single_bond_lengths_angstrom
            )
            and np.array_equal(
                self.double_bond_lengths_angstrom, other.double_bond_lengths_angstrom
            )
        )


@dataclass(frozen=True)
class EnsembleFrameExcitation:
    """Stick-spectrum excitation data and sampling weight for one ensemble frame.

    Attributes:
        frame_id: Nonblank identifier of this conformer frame.
        replica_id: Nonblank identifier of the independent source replica.
        energies_ev: Read-only float64 array of strictly positive vertical
            transition energies in eV with shape ``(n_roots,)``.
        oscillator_strengths: Read-only float64 array of nonnegative
            dimensionless oscillator strengths matching ``energies_ev``.
        weight: Strictly positive statistical weight of this frame. Defaults
            to ``1.0``.
        tracked_bright_root: Zero-based index of the tracked bright state used
            for vertical band-center and Stokes-shift statistics. Defaults to
            ``0``.
    """

    frame_id: str
    replica_id: str
    energies_ev: np.ndarray
    oscillator_strengths: np.ndarray
    weight: float = 1.0
    tracked_bright_root: int = 0

    def __post_init__(self) -> None:
        _require_nonblank_str(self.frame_id, "frame_id")
        _require_nonblank_str(self.replica_id, "replica_id")
        energies = _as_real_f64_1d(self.energies_ev, "energies_ev")
        osc = _as_real_f64_1d(self.oscillator_strengths, "oscillator_strengths")
        if energies.shape != osc.shape:
            msg = (
                f"energies_ev and oscillator_strengths must have matching lengths, "
                f"got {energies.shape[0]} and {osc.shape[0]}"
            )
            raise ValueError(msg)
        if bool(np.any(energies <= 0.0)):
            msg = "energies_ev must contain strictly positive values"
            raise ValueError(msg)
        if bool(np.any(osc < 0.0)):
            msg = "oscillator_strengths must contain nonnegative values"
            raise ValueError(msg)

        w_val = _require_pos_float(self.weight, "weight")
        root_idx = _require_int(self.tracked_bright_root, "tracked_bright_root", minimum=0)
        if root_idx >= energies.shape[0]:
            msg = (
                f"tracked_bright_root ({root_idx}) is out of range for "
                f"{energies.shape[0]} roots"
            )
            raise ValueError(msg)

        e_ro = np.array(energies, dtype=np.float64, copy=True, order="C")
        f_ro = np.array(osc, dtype=np.float64, copy=True, order="C")
        e_ro.setflags(write=False)
        f_ro.setflags(write=False)
        object.__setattr__(self, "energies_ev", e_ro)
        object.__setattr__(self, "oscillator_strengths", f_ro)
        object.__setattr__(self, "weight", w_val)
        object.__setattr__(self, "tracked_bright_root", root_idx)

    @property
    def bright_energy_ev(self) -> float:
        """Vertical excitation energy of ``tracked_bright_root`` in eV."""

        return float(self.energies_ev[self.tracked_bright_root])

    @property
    def bright_oscillator_strength(self) -> float:
        """Oscillator strength of ``tracked_bright_root``."""

        return float(self.oscillator_strengths[self.tracked_bright_root])

    def __eq__(self, other: object) -> bool:
        """Compare two `EnsembleFrameExcitation` records by exact value equality."""

        if not isinstance(other, EnsembleFrameExcitation):
            return NotImplemented
        return (
            self.frame_id == other.frame_id
            and self.replica_id == other.replica_id
            and self.weight == other.weight
            and self.tracked_bright_root == other.tracked_bright_root
            and np.array_equal(self.energies_ev, other.energies_ev)
            and np.array_equal(self.oscillator_strengths, other.oscillator_strengths)
        )


@dataclass(frozen=True)
class BatchedEnsembleSpectrumResult:
    """Weighted ensemble-averaged broadened spectrum evaluated in batches.

    Attributes:
        wavelengths_nm: Read-only float64 wavelength grid in nm.
        energies_ev: Read-only float64 photon energy grid in eV.
        cross_section_cm2: Read-only float64 weighted ensemble cross section
            in ``cm^2``.
        molar_extinction: Read-only float64 weighted ensemble decadic molar
            extinction in ``M^-1 cm^-1``.
        lineshape: Broadening profile used, ``"gaussian"`` or ``"lorentzian"``.
        fwhm_ev: Full width at half maximum in eV.
        refractive_index: Medium refractive index ``n > 0``.
        local_field: Dielectric local-field convention used.
        n_frames: Number of ensemble frames combined.
        n_transitions: Total number of packed stick transitions across frames.
        total_weight: Sum of raw input frame weights.
        weighted_oscillator_strength_sum: Ensemble-averaged sum of oscillator
            strengths across all roots.
        peak_wavelength_nm: Wavelength of maximum cross section in nm, or
            ``nan`` if the spectrum is identically zero.
        peak_energy_ev: Photon energy at ``peak_wavelength_nm`` in eV, or
            ``nan`` if the spectrum is identically zero.
        backend_used: Execution backend used, ``"cpu"`` or ``"mlx_fp32"``.
        n_chunks: Number of memory-bounded transition tiles evaluated.
    """

    wavelengths_nm: np.ndarray
    energies_ev: np.ndarray
    cross_section_cm2: np.ndarray
    molar_extinction: np.ndarray
    lineshape: Literal["gaussian", "lorentzian"]
    fwhm_ev: float
    refractive_index: float
    local_field: Literal["strickler_berg", "none", "lorentz"]
    n_frames: int
    n_transitions: int
    total_weight: float
    weighted_oscillator_strength_sum: float
    peak_wavelength_nm: float
    peak_energy_ev: float
    backend_used: Literal["cpu", "mlx_fp32"]
    n_chunks: int

    def to_spectrum_result(self) -> SpectrumResult:
        """Convert to a `SpectrumResult` with the same read-only spectral arrays.

        Returns:
            A `SpectrumResult` containing the ensemble-averaged wavelength,
            energy, cross-section, and molar-extinction arrays.
        """

        return SpectrumResult(
            wavelengths_nm=self.wavelengths_nm,
            energies_ev=self.energies_ev,
            cross_section_cm2=self.cross_section_cm2,
            molar_extinction=self.molar_extinction,
            lineshape=self.lineshape,
            fwhm_ev=self.fwhm_ev,
            refractive_index=self.refractive_index,
            local_field=self.local_field,
        )

    def __eq__(self, other: object) -> bool:
        """Compare two `BatchedEnsembleSpectrumResult` records by exact equality."""

        if not isinstance(other, BatchedEnsembleSpectrumResult):
            return NotImplemented
        return (
            self.lineshape == other.lineshape
            and self.fwhm_ev == other.fwhm_ev
            and self.refractive_index == other.refractive_index
            and self.local_field == other.local_field
            and self.n_frames == other.n_frames
            and self.n_transitions == other.n_transitions
            and self.total_weight == other.total_weight
            and self.weighted_oscillator_strength_sum
            == other.weighted_oscillator_strength_sum
            and self.backend_used == other.backend_used
            and self.n_chunks == other.n_chunks
            and (
                (math.isnan(self.peak_wavelength_nm) and math.isnan(other.peak_wavelength_nm))
                or self.peak_wavelength_nm == other.peak_wavelength_nm
            )
            and (
                (math.isnan(self.peak_energy_ev) and math.isnan(other.peak_energy_ev))
                or self.peak_energy_ev == other.peak_energy_ev
            )
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.energies_ev, other.energies_ev)
            and np.array_equal(self.cross_section_cm2, other.cross_section_cm2)
            and np.array_equal(self.molar_extinction, other.molar_extinction)
        )


@dataclass(frozen=True)
class EnsembleStokesShiftResult:
    """Ensemble absorption, emission, Stokes shift, and paired geometry-gate result.

    Attributes:
        mean_absorption_ev: Weighted mean vertical absorption energy in eV.
        mean_absorption_nm: Wavelength ``h * c / mean_absorption_ev`` in nm.
        absorption_se_ev: Replica-level weighted block standard error of
            ``mean_absorption_ev`` in eV, or ``None`` when fewer than two
            independent replicas are present.
        mean_emission_ev: Weighted mean vertical emission energy in eV.
        mean_emission_nm: Wavelength ``h * c / mean_emission_ev`` in nm.
        emission_se_ev: Replica-level weighted block standard error of
            ``mean_emission_ev`` in eV, or ``None`` when fewer than two
            independent replicas are present.
        stokes_shift_ev: Vertical Stokes shift
            ``mean_absorption_ev - mean_emission_ev`` in eV.
        stokes_shift_mev: Vertical Stokes shift in meV.
        stokes_shift_se_mev: Combined replica-level standard error of the
            Stokes shift in meV, or ``None`` when either ensemble has fewer
            than two independent replicas.
        n_ground_frames: Number of frames in ``ground_ensemble``.
        n_ground_replicas: Number of distinct replicas in ``ground_ensemble``.
        n_emitting_frames: Number of frames in ``emitting_ensemble``.
        n_emitting_replicas: Number of distinct replicas in
            ``emitting_ensemble``.
        absorption_spectrum: Batched broadened absorption spectrum.
        emission_spectrum: Batched broadened emission spectrum.
        geometry_budget_mev: Maximum allowed paired Stokes-shift difference in
            meV (strict inequality).
        alternative_mean_emission_ev: Optional weighted mean emission energy in
            eV for ``alternative_emitting_ensemble``.
        alternative_mean_emission_nm: Optional wavelength in nm for
            ``alternative_emitting_ensemble``.
        alternative_emission_se_ev: Optional replica-level standard error in eV
            for ``alternative_emitting_ensemble``.
        alternative_stokes_shift_mev: Optional Stokes shift in meV computed
            with ``alternative_emitting_ensemble`` against the same
            ``ground_ensemble``.
        alternative_emission_spectrum: Optional batched broadened emission
            spectrum for ``alternative_emitting_ensemble``.
        paired_stokes_shift_delta_mev: Optional absolute difference
            ``|alternative_stokes_shift_mev - stokes_shift_mev|`` in meV.
        passes_geometry_budget: Optional boolean indicating whether
            ``paired_stokes_shift_delta_mev < geometry_budget_mev``.
        backend_used: Execution backend used for spectral broadening.
    """

    mean_absorption_ev: float
    mean_absorption_nm: float
    absorption_se_ev: float | None
    mean_emission_ev: float
    mean_emission_nm: float
    emission_se_ev: float | None
    stokes_shift_ev: float
    stokes_shift_mev: float
    stokes_shift_se_mev: float | None
    n_ground_frames: int
    n_ground_replicas: int
    n_emitting_frames: int
    n_emitting_replicas: int
    absorption_spectrum: BatchedEnsembleSpectrumResult
    emission_spectrum: BatchedEnsembleSpectrumResult
    geometry_budget_mev: float
    alternative_mean_emission_ev: float | None = None
    alternative_mean_emission_nm: float | None = None
    alternative_emission_se_ev: float | None = None
    alternative_stokes_shift_mev: float | None = None
    alternative_emission_spectrum: BatchedEnsembleSpectrumResult | None = None
    paired_stokes_shift_delta_mev: float | None = None
    passes_geometry_budget: bool | None = None
    backend_used: Literal["cpu", "mlx_fp32"] = "cpu"


def estimate_statistical_inefficiency(series: Sequence[float] | np.ndarray) -> float:
    """Estimate statistical inefficiency ``g = 1 + 2 * tau_int`` in float64.

    Computes the normalized autocorrelation ``C(t)`` of ``series`` using an
    exact zero-padded FFT cross-correlation and sums the initial positive
    monotone sequence:

        g = max(1.0, 1.0 + 2.0 * sum_{t >= 1, C(t) > 0} (1 - t / N) * C_mon(t))

    stopping at the first lag ``t >= 1`` where ``C(t) <= 0``. Returns ``1.0``
    for constant or short (``N < 4``) series, which does not show that their
    values are independent. A common offset, the sign and the scale do not matter,
    as far as float64 represents the fluctuations.

    Args:
        series: Nonempty 1D sequence or array of finite real observations.

    Returns:
        Statistical inefficiency ``g`` in ``[1.0, float(len(series))]``.

    Raises:
        ValueError: If ``series`` is empty, non-1D, non-numeric, or contains
            non-finite values.
        MemoryError: If the conversion and the transforms exceed the shared
            memory budget.
    """

    _admission.admit(
        additional_bytes=conversion_bytes(series) + autocorrelation_bytes(series_length(series))
    )
    return _monotone_inefficiency(_as_real_f64_1d(series, "series"))


def _monotone_inefficiency(arr: np.ndarray) -> float:
    """Sum the initial positive monotone sequence of a finite float64 series."""

    rho = autocorrelation(arr)
    if rho is None:
        return 1.0
    n = rho.shape[0]
    ended = np.flatnonzero(rho[1:] <= 0.0)
    lags = np.arange(1, int(ended[0]) + 1 if ended.size else n)
    # The share of pairs at each lag turns the biased sums into averages.
    share = 1.0 - lags / n
    averages = np.minimum(rho[lags] / share, 1.0)
    np.minimum.accumulate(averages, out=averages)
    return float(min(float(n), max(1.0, 1.0 + 2.0 * float(share @ averages))))


def select_decorrelated_frames(
    replicas: Sequence[ReplicaTrajectorySlice],
    *,
    burn_in_fraction: float = 0.0,
    min_stride: int = 1,
) -> DecorrelatedEnsemble:
    """Discard burn-in and stride independent replicas without crossing boundaries.

    Each replica independently discards
    ``int(floor(burn_in_fraction * n_frames))`` initial equilibration frames,
    estimates its own statistical inefficiency ``g_r`` from the post-burn-in
    observable trace, and strides its remaining frames by
    ``stride_r = max(min_stride, int(ceil(g_r)))``. Replica boundaries are
    never crossed and original sampling weights are preserved.

    Args:
        replicas: Nonempty sequence of `ReplicaTrajectorySlice` records with
            unique ``replica_id`` labels and a shared atom count.
        burn_in_fraction: Fraction of initial frames discarded from each
            replica, satisfying ``0.0 <= burn_in_fraction < 1.0``. Defaults to
            ``0.0``.
        min_stride: Minimum integer stride ``>= 1`` applied inside every
            replica. Defaults to ``1``.

    Returns:
        A `DecorrelatedEnsemble` containing concatenated coordinates,
        observable values, preserved raw and normalized weights, per-frame
        provenance, and per-replica decorrelation summaries.

    Raises:
        ValueError: If ``replicas`` is empty, contains invalid or duplicate
            replica records, has mismatched atom counts, or has out-of-range
            ``burn_in_fraction`` or ``min_stride``.
        MemoryError: If the transforms of the longest trace exceed the shared
            memory budget.
    """

    if isinstance(replicas, (str, bytes)) or len(replicas) < 1:
        msg = "replicas must be a nonempty sequence of ReplicaTrajectorySlice"
        raise ValueError(msg)

    burn_frac = _require_real_float(burn_in_fraction, "burn_in_fraction")
    if burn_frac == 0.0:
        burn_frac = 0.0
    if burn_frac < 0.0 or burn_frac >= 1.0:
        msg = f"burn_in_fraction must lie in [0.0, 1.0), got {burn_frac!r}"
        raise ValueError(msg)

    stride_floor = _require_int(min_stride, "min_stride", minimum=1)

    seen_ids: set[str] = set()
    n_atoms_ref: int | None = None
    pos_chunks: list[np.ndarray] = []
    obs_chunks: list[np.ndarray] = []
    weight_chunks: list[np.ndarray] = []
    frame_replica_ids: list[str] = []
    source_idx_chunks: list[np.ndarray] = []
    stats_list: list[ReplicaDecorrelationInfo] = []

    for rep in replicas:
        if not isinstance(rep, ReplicaTrajectorySlice):
            msg = f"replicas must contain ReplicaTrajectorySlice items, got {type(rep).__name__}"
            raise ValueError(msg)
        if rep.replica_id in seen_ids:
            msg = f"duplicate replica_id {rep.replica_id!r} in replicas"
            raise ValueError(msg)
        seen_ids.add(rep.replica_id)
        if n_atoms_ref is None:
            n_atoms_ref = rep.n_atoms
        elif rep.n_atoms != n_atoms_ref:
            msg = (
                f"replica {rep.replica_id!r} has {rep.n_atoms} atoms, "
                f"expected {n_atoms_ref}"
            )
            raise ValueError(msg)

    burn_ins = [
        min(rep.n_frames - 1, int(math.floor(burn_frac * float(rep.n_frames)))) for rep in replicas
    ]
    # One series at a time and before any frame is copied, so the longest one sets the peak.
    longest = max(rep.n_frames - burn_in for rep, burn_in in zip(replicas, burn_ins, strict=True))
    _admission.admit(additional_bytes=autocorrelation_bytes(longest))
    inefficiencies = [
        _monotone_inefficiency(rep.observable_trace[burn_in:])
        for rep, burn_in in zip(replicas, burn_ins, strict=True)
    ]

    for rep, burn_in, g_r in zip(replicas, burn_ins, inefficiencies, strict=True):
        n_raw = rep.n_frames
        n_eq = n_raw - burn_in
        stride_r = max(stride_floor, int(math.ceil(g_r)))
        selected_indices = tuple(range(burn_in, n_raw, stride_r))
        idx_arr = np.asarray(selected_indices, dtype=np.int64)

        pos_chunks.append(rep.positions_angstrom[idx_arr])
        obs_chunks.append(rep.observable_trace[idx_arr])
        if rep.weights is None:
            weight_chunks.append(np.ones(len(selected_indices), dtype=np.float64))
        else:
            weight_chunks.append(rep.weights[idx_arr])
        frame_replica_ids.extend([rep.replica_id] * len(selected_indices))
        source_idx_chunks.append(idx_arr)
        stats_list.append(
            ReplicaDecorrelationInfo(
                replica_id=rep.replica_id,
                n_raw_frames=n_raw,
                burn_in_frames=burn_in,
                n_equilibrated_frames=n_eq,
                statistical_inefficiency=g_r,
                stride=stride_r,
                n_selected_frames=len(selected_indices),
                effective_sample_size=float(n_eq) / g_r,
                selected_frame_indices=selected_indices,
            )
        )

    positions_out = np.ascontiguousarray(np.concatenate(pos_chunks, axis=0), dtype=np.float64)
    obs_out = np.ascontiguousarray(np.concatenate(obs_chunks, axis=0), dtype=np.float64)
    weights_out = np.ascontiguousarray(np.concatenate(weight_chunks, axis=0), dtype=np.float64)
    source_idx_out = np.ascontiguousarray(
        np.concatenate(source_idx_chunks, axis=0), dtype=np.int64
    )
    norm_weights, _ = _normalize_weights(weights_out)

    positions_out.setflags(write=False)
    obs_out.setflags(write=False)
    weights_out.setflags(write=False)
    source_idx_out.setflags(write=False)

    total_ess = float(math.fsum(stat.effective_sample_size for stat in stats_list))
    return DecorrelatedEnsemble(
        positions_angstrom=positions_out,
        observable_values=obs_out,
        weights=weights_out,
        normalized_weights=norm_weights,
        replica_ids=tuple(frame_replica_ids),
        source_frame_indices=source_idx_out,
        replica_stats=tuple(stats_list),
        total_effective_sample_size=total_ess,
        burn_in_fraction=burn_frac,
        min_stride=stride_floor,
    )


def _kabsch_rmsd_to_reference(
    centered_frames: np.ndarray,
    ref_centered: np.ndarray,
    *,
    scratch_cap_bytes: int,
) -> np.ndarray:
    """Compute exact Kabsch-aligned RMSD from centered frames to one centered reference."""

    n_frames, n_atoms, _ = centered_frames.shape
    if n_frames == 0:
        return np.empty((0,), dtype=np.float64)

    bytes_per_frame = max(1, 96 * n_atoms + 1024)
    chunk_frames = max(1, scratch_cap_bytes // bytes_per_frame)
    out = np.empty((n_frames,), dtype=np.float64)

    for start in range(0, n_frames, chunk_frames):
        stop = min(n_frames, start + chunk_frames)
        blk = centered_frames[start:stop]
        cov = np.einsum("tai,aj->tij", blk, ref_centered)
        u_mat, _, vt_mat = np.linalg.svd(cov)
        v_mat = np.swapaxes(vt_mat, -1, -2)
        ut_mat = np.swapaxes(u_mat, -1, -2)
        dets = np.linalg.det(v_mat @ ut_mat)
        signs = np.where(dets < 0.0, -1.0, 1.0)
        v_signed = v_mat.copy()
        v_signed[:, :, 2] *= signs[:, None]
        rot = v_signed @ ut_mat

        degenerate = np.max(np.abs(cov), axis=(1, 2)) <= 1e-15
        if np.any(degenerate):
            rot[degenerate] = np.eye(3, dtype=np.float64)

        aligned = np.einsum("tai,tji->taj", blk, rot)
        diff = aligned - ref_centered[None, :, :]
        msd = np.mean(np.sum(diff * diff, axis=-1), axis=-1)
        out[start:stop] = np.sqrt(np.maximum(msd, 0.0))

    return out


def _resolve_align_indices(
    align_atom_indices: Sequence[int] | None,
    n_atoms: int,
) -> np.ndarray:
    if align_atom_indices is None:
        return np.arange(n_atoms, dtype=np.int64)
    if isinstance(align_atom_indices, (str, bytes)):
        msg = "align_atom_indices must be a sequence of integer atom indices"
        raise ValueError(msg)
    indices = [_require_int(idx, "align_atom_indices", minimum=0) for idx in align_atom_indices]
    if not indices:
        msg = "align_atom_indices must be nonempty when provided"
        raise ValueError(msg)
    if len(set(indices)) != len(indices):
        msg = "align_atom_indices must not contain duplicate atom indices"
        raise ValueError(msg)
    for idx in indices:
        if idx >= n_atoms:
            msg = f"align_atom_indices entry {idx} is out of bounds for n_atoms={n_atoms}"
            raise ValueError(msg)
    return np.asarray(indices, dtype=np.int64)


def cluster_weighted_conformers(
    positions_angstrom: np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    n_clusters: int,
    align_atom_indices: Sequence[int] | None = None,
    max_iter: int = 50,
) -> WeightedClusterResult:
    """Cluster conformer frames via deterministic weight-preserving Kabsch k-medoids.

    Initializes medoids deterministically by selecting the highest-weight frame
    first and iteratively choosing the remaining medoids that maximize
    ``weight * min_kabsch_rmsd^2`` (a deterministic weighted k-means++ rule
    with zero random state). Refinement minimizes within-cluster weighted
    Kabsch RMSD while keeping pairwise scratch strictly bounded within
    32 MiB and conserving total statistical weight to float64 rounding.

    Args:
        positions_angstrom: Coordinates with shape ``(n_frames, n_atoms, 3)``
            in Angstrom.
        weights: Strictly positive per-frame sampling weights of length
            ``n_frames``.
        n_clusters: Number of clusters, satisfying
            ``1 <= n_clusters <= n_frames``.
        align_atom_indices: Optional 1D sequence of distinct atom indices used
            for Kabsch superposition and RMSD evaluation. Defaults to all
            atoms.
        max_iter: Maximum number of medoid refinement iterations ``>= 1``.
            Defaults to ``50``.

    Returns:
        A `WeightedClusterResult` ordered by descending cluster weight with
        exact member-weight sums and within-cluster weighted RMSDs.

    Raises:
        ValueError: If coordinate shapes, weights, cluster count, atom
            indices, or ``max_iter`` are invalid.
    """

    pos = _as_readonly_f64_copy(positions_angstrom, "positions_angstrom")
    if pos.ndim != 3 or pos.shape[0] < 1 or pos.shape[1] < 1 or pos.shape[2] != 3:
        msg = (
            "positions_angstrom must have shape (n_frames, n_atoms, 3) with "
            f"n_frames >= 1 and n_atoms >= 1, got {pos.shape}"
        )
        raise ValueError(msg)

    n_frames, n_atoms, _ = pos.shape
    w_arr = _as_positive_weights(weights, n_frames, "weights")
    k_clusters = _require_int(n_clusters, "n_clusters", minimum=1)
    if k_clusters > n_frames:
        msg = f"n_clusters ({k_clusters}) cannot exceed n_frames ({n_frames})"
        raise ValueError(msg)
    iter_limit = _require_int(max_iter, "max_iter", minimum=1)
    align_idx = _resolve_align_indices(align_atom_indices, n_atoms)

    if k_clusters == n_frames:
        order = np.lexsort((np.arange(n_frames, dtype=np.int64), -w_arr))
        inv_order = np.empty(n_frames, dtype=np.int64)
        inv_order[order] = np.arange(n_frames, dtype=np.int64)
        medoids_ro = np.array(order, dtype=np.int64, copy=True)
        assign_ro = np.array(inv_order, dtype=np.int64, copy=True)
        cw_ro = np.array(w_arr[order], dtype=np.float64, copy=True)
        norm_cw, _ = _normalize_weights(cw_ro)
        zeros_k = np.zeros(n_frames, dtype=np.float64)
        zeros_f = np.zeros(n_frames, dtype=np.float64)
        for arr in (medoids_ro, assign_ro, cw_ro, zeros_k, zeros_f):
            arr.setflags(write=False)
        return WeightedClusterResult(
            medoid_frame_indices=medoids_ro,
            cluster_assignments=assign_ro,
            cluster_weights=cw_ro,
            normalized_cluster_weights=norm_cw,
            within_cluster_rmsd_angstrom=zeros_k,
            frame_to_medoid_rmsd_angstrom=zeros_f,
            n_iterations=0,
            converged=True,
        )

    centered = np.array(pos[:, align_idx, :], dtype=np.float64, copy=True, order="C")
    del pos
    centered -= np.mean(centered, axis=1, keepdims=True)
    scratch_half = max(4096, _PAIRWISE_RMSD_SCRATCH_CAP_BYTES // 2)

    pairwise_cache: np.ndarray | None = None
    if 8 * n_frames * n_frames <= scratch_half:
        pairwise_cache = np.zeros((n_frames, n_frames), dtype=np.float64)
        for i in range(n_frames - 1):
            dists = _kabsch_rmsd_to_reference(
                centered[i + 1 :],
                centered[i],
                scratch_cap_bytes=scratch_half,
            )
            pairwise_cache[i, i + 1 :] = dists
            pairwise_cache[i + 1 :, i] = dists

    def _dist_to_frame(ref_idx: int) -> np.ndarray:
        if pairwise_cache is not None:
            return pairwise_cache[ref_idx]
        dists = _kabsch_rmsd_to_reference(
            centered,
            centered[ref_idx],
            scratch_cap_bytes=scratch_half,
        )
        dists[ref_idx] = 0.0
        return dists

    # Deterministic weighted k-means++ initialization.
    medoids: list[int] = [int(np.argmax(w_arr))]
    chosen_mask = np.zeros(n_frames, dtype=bool)
    chosen_mask[medoids[0]] = True
    min_dist = _dist_to_frame(medoids[0]).copy()

    for _ in range(1, k_clusters):
        scores = np.where(chosen_mask, -1.0, w_arr * (min_dist * min_dist))
        best_score = float(np.max(scores))
        if best_score > 0.0:
            next_medoid = int(np.argmax(scores))
        else:
            fallback_scores = np.where(chosen_mask, -1.0, w_arr)
            next_medoid = int(np.argmax(fallback_scores))
        medoids.append(next_medoid)
        chosen_mask[next_medoid] = True
        if len(medoids) < k_clusters:
            np.minimum(min_dist, _dist_to_frame(next_medoid), out=min_dist)

    medoid_arr = np.asarray(medoids, dtype=np.int64)

    def _assign_frames(curr_medoids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        best_dist = np.full((n_frames,), np.inf, dtype=np.float64)
        best_assign = np.zeros((n_frames,), dtype=np.int64)
        for c_idx, m_idx in enumerate(curr_medoids):
            dists = _dist_to_frame(int(m_idx))
            better = dists < best_dist
            best_dist[better] = dists[better]
            best_assign[better] = c_idx
        for c_idx, m_idx in enumerate(curr_medoids):
            m_int = int(m_idx)
            best_assign[m_int] = c_idx
            best_dist[m_int] = 0.0
        return best_assign, best_dist

    assignments, assigned_dists = _assign_frames(medoid_arr)
    converged = False
    n_iter_done = 0

    for iteration in range(1, iter_limit + 1):
        n_iter_done = iteration
        new_medoids = medoid_arr.copy()
        for c_idx in range(k_clusters):
            members = np.flatnonzero(assignments == c_idx)
            if members.size <= 1:
                continue
            member_weights = w_arr[members]
            curr_m = int(medoid_arr[c_idx])
            if pairwise_cache is not None:
                costs = pairwise_cache[np.ix_(members, members)] @ member_weights
            else:
                member_centered = centered[members]
                costs = np.empty(members.size, dtype=np.float64)
                for pos_idx, cand in enumerate(members):
                    dists = _kabsch_rmsd_to_reference(
                        member_centered,
                        centered[int(cand)],
                        scratch_cap_bytes=scratch_half,
                    )
                    dists[pos_idx] = 0.0
                    costs[pos_idx] = float(np.dot(dists, member_weights))

            best_pos = int(np.argmin(costs))
            best_cost = float(costs[best_pos])
            curr_matches = np.flatnonzero(members == curr_m)
            if curr_matches.size > 0:
                curr_cost = float(costs[int(curr_matches[0])])
                if curr_cost <= best_cost + _MEDOID_TIE_TOL * max(1.0, best_cost):
                    new_medoids[c_idx] = curr_m
                    continue
            new_medoids[c_idx] = int(members[best_pos])

        if np.array_equal(new_medoids, medoid_arr):
            converged = True
            break
        medoid_arr = new_medoids
        assignments, assigned_dists = _assign_frames(medoid_arr)

    raw_cluster_weights = np.empty(k_clusters, dtype=np.float64)
    raw_within_rmsd = np.empty(k_clusters, dtype=np.float64)
    for c_idx in range(k_clusters):
        members = np.flatnonzero(assignments == c_idx)
        w_sum = float(math.fsum(w_arr[members]))
        raw_cluster_weights[c_idx] = w_sum
        d_mem = assigned_dists[members]
        weighted_msd = float(math.fsum(w_arr[members] * (d_mem * d_mem))) / w_sum
        raw_within_rmsd[c_idx] = math.sqrt(max(0.0, weighted_msd))

    # Canonical deterministic ordering: descending cluster weight, ascending medoid index.
    order = np.lexsort((medoid_arr, -raw_cluster_weights))
    remap = np.empty(k_clusters, dtype=np.int64)
    remap[order] = np.arange(k_clusters, dtype=np.int64)

    medoids_out = np.ascontiguousarray(medoid_arr[order], dtype=np.int64)
    assign_out = np.ascontiguousarray(remap[assignments], dtype=np.int64)
    cw_out = np.ascontiguousarray(raw_cluster_weights[order], dtype=np.float64)
    norm_cw, _ = _normalize_weights(cw_out)
    within_out = np.ascontiguousarray(raw_within_rmsd[order], dtype=np.float64)
    frame_rmsd_out = np.ascontiguousarray(assigned_dists, dtype=np.float64)

    for arr in (medoids_out, assign_out, cw_out, within_out, frame_rmsd_out):
        arr.setflags(write=False)

    return WeightedClusterResult(
        medoid_frame_indices=medoids_out,
        cluster_assignments=assign_out,
        cluster_weights=cw_out,
        normalized_cluster_weights=norm_cw,
        within_cluster_rmsd_angstrom=within_out,
        frame_to_medoid_rmsd_angstrom=frame_rmsd_out,
        n_iterations=n_iter_done,
        converged=converged,
    )


def _pair_distances(
    positions_3d: np.ndarray,
    pairs: tuple[tuple[int, int], ...],
) -> np.ndarray:
    n_frames = int(positions_3d.shape[0])
    if not pairs:
        return np.empty((n_frames, 0), dtype=np.float64)
    pair_arr = np.asarray(pairs, dtype=np.int64)
    disp = positions_3d[:, pair_arr[:, 1], :] - positions_3d[:, pair_arr[:, 0], :]
    return np.ascontiguousarray(np.linalg.norm(disp, axis=-1), dtype=np.float64)


def _require_torsions_resolved_in_fp32(positions: np.ndarray, quadruplets: np.ndarray) -> None:
    """Refuse torsions that float32 coordinates cannot tell from a straight line.

    Rounding moves a float32 atom by at most ``2**-24`` times its distance from the origin.
    For two neighbouring bonds, the shifts of their end atoms divided by the bond lengths
    bound the sine that a straight line can show. A sine within that bound does not define a
    torsion. Only triples whose nine coordinates are all exact float32 numbers are judged this
    way, which also finds float32 frames that were converted to float64. Other coordinates
    keep the float64 limit of `compute_dihedrals`.
    """

    n_frames, n_torsions = int(positions.shape[0]), int(quadruplets.shape[0])
    width = max(1, min(n_torsions, _TORSION_CHECK_ROWS))
    depth = max(1, _TORSION_CHECK_ROWS // width)
    # About 50 float64 numbers for each torsion in a block.
    _admission.ensure_workspace(512 * min(depth, n_frames) * width)
    for start in range(0, n_frames, depth):
        for first in range(0, n_torsions, width):
            points = positions[start : start + depth][:, quadruplets[first : first + width]]
            shifts = 2.0**-24 * np.linalg.norm(points, axis=-1)
            bonds = np.diff(points, axis=2)
            lengths = np.linalg.norm(bonds, axis=-1)
            blur = (shifts[..., :-1] + shifts[..., 1:]) / lengths
            normals = np.linalg.norm(np.cross(bonds[:, :, :-1], bonds[:, :, 1:]), axis=-1)
            sines = normals / (lengths[..., :-1] * lengths[..., 1:])
            doubtful = sines <= blur[..., :-1] + blur[..., 1:]
            if not np.any(doubtful):
                continue
            exact = np.all(points.astype(np.float32) == points, axis=-1)
            doubtful &= exact[..., :-2] & exact[..., 1:-1] & exact[..., 2:]
            found = np.argwhere(np.any(doubtful, axis=-1))
            if found.size:
                frame, item = int(found[0, 0]) + start, int(found[0, 1]) + first
                atoms = tuple(quadruplets[item].tolist())
                msg = (
                    f"dihedral angle at frame {frame}, index {item} (atoms {atoms}) is undefined "
                    "because its float32 coordinates cannot be told from collinear bond vectors"
                )
                raise ValueError(msg)


def measure_chromophore_modes(
    positions_angstrom: np.ndarray,
    spec: ChromophoreModeSpec,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
) -> ChromophoreModeSummary:
    """Measure chromophore BLA, circularly averaged torsions, and pocket H-bonds.

    Computes per-frame bond-length alternation
    ``BLA = mean(d_single) - mean(d_double)``, signed IUPAC dihedral angles in
    ``(-180.0, 180.0]`` degrees, and heavy-atom hydrogen-bond distances in
    Angstrom. Ensemble torsion averages use the weighted circular mean
    ``atan2(sum w sin(theta), sum w cos(theta))`` so conformations straddling
    ``+-180`` degrees average near ``180`` degrees rather than ``0`` degrees.

    Args:
        positions_angstrom: Single-frame ``(n_atoms, 3)`` or ensemble
            ``(n_frames, n_atoms, 3)`` atomic coordinates in Angstrom.
        spec: `ChromophoreModeSpec` defining single bonds, double bonds,
            torsion quadruplets, and hydrogen-bond donor-acceptor pairs.
        weights: Optional strictly positive per-frame weights of length
            ``n_frames``. Defaults to uniform weights.

    Returns:
        A `ChromophoreModeSummary` with read-only per-frame arrays and weighted
        ensemble moments.

    Raises:
        ValueError: If coordinate shapes, ``spec`` indices or ``weights`` are
            invalid, or if a torsion is undefined because a bond has no length
            or neighbouring bonds lie on one line. For float32 coordinates this
            includes bonds that are straight within their rounding. The message
            names the frame and the atoms.
        MemoryError: If the torsions do not fit the shared memory budget.
    """

    if not isinstance(spec, ChromophoreModeSpec):
        msg = f"spec must be a ChromophoreModeSpec, got {type(spec).__name__}"
        raise ValueError(msg)

    raw_pos = _as_readonly_f64_copy(positions_angstrom, "positions_angstrom")
    if raw_pos.ndim == 2:
        if raw_pos.shape[0] < 1 or raw_pos.shape[1] != 3:
            msg = f"single-frame positions must have shape (n_atoms, 3), got {raw_pos.shape}"
            raise ValueError(msg)
        pos_3d = raw_pos[None, :, :]
    elif raw_pos.ndim == 3:
        if raw_pos.shape[0] < 1 or raw_pos.shape[1] < 1 or raw_pos.shape[2] != 3:
            msg = (
                "ensemble positions must have shape (n_frames, n_atoms, 3) with "
                f"n_frames >= 1 and n_atoms >= 1, got {raw_pos.shape}"
            )
            raise ValueError(msg)
        pos_3d = raw_pos
    else:
        msg = (
            "positions_angstrom must have shape (n_atoms, 3) or "
            f"(n_frames, n_atoms, 3), got {raw_pos.shape}"
        )
        raise ValueError(msg)

    n_frames, n_atoms, _ = pos_3d.shape
    _check_index_bounds(spec.single_bond_pairs, n_atoms, "single_bond_pairs")
    _check_index_bounds(spec.double_bond_pairs, n_atoms, "double_bond_pairs")
    _check_index_bounds(spec.torsion_quadruplets, n_atoms, "torsion_quadruplets")
    _check_index_bounds(spec.hbond_donor_acceptor_pairs, n_atoms, "hbond_donor_acceptor_pairs")

    if weights is None:
        w_norm = np.full((n_frames,), 1.0 / float(n_frames), dtype=np.float64)
    else:
        w_arr = _as_positive_weights(weights, n_frames, "weights")
        w_norm, _ = _normalize_weights(w_arr)

    d_single = _pair_distances(pos_3d, spec.single_bond_pairs)
    d_double = _pair_distances(pos_3d, spec.double_bond_pairs)
    bla = np.ascontiguousarray(
        np.mean(d_single, axis=1) - np.mean(d_double, axis=1),
        dtype=np.float64,
    )
    mean_bla = float(math.fsum(w_norm * bla))
    var_bla = float(math.fsum(w_norm * ((bla - mean_bla) ** 2)))
    std_bla = math.sqrt(max(0.0, var_bla))

    quadruplets = np.asarray(spec.torsion_quadruplets, dtype=np.int64).reshape(-1, 4)
    if quadruplets.size:
        torsions_deg = compute_dihedrals(pos_3d, quadruplets, degrees=True)
        _require_torsions_resolved_in_fp32(pos_3d, quadruplets)
    else:
        torsions_deg = np.empty((n_frames, 0), dtype=np.float64)
    n_torsions = int(torsions_deg.shape[1])
    circ_mean_deg = np.empty((n_torsions,), dtype=np.float64)
    circ_r = np.empty((n_torsions,), dtype=np.float64)
    if n_torsions > 0:
        torsions_rad = np.radians(torsions_deg)
        sin_vals = np.sin(torsions_rad)
        cos_vals = np.cos(torsions_rad)
        for col in range(n_torsions):
            s_mean = float(math.fsum(w_norm * sin_vals[:, col]))
            c_mean = float(math.fsum(w_norm * cos_vals[:, col]))
            r_len = math.hypot(s_mean, c_mean)
            if r_len <= _CIRCULAR_ZERO_RESULTANT_TOL:
                circ_r[col] = 0.0
                circ_mean_deg[col] = 0.0
            else:
                circ_r[col] = min(1.0, r_len)
                if abs(s_mean) <= 1e-15 * abs(c_mean):
                    s_mean = 0.0
                ang = math.degrees(math.atan2(s_mean, c_mean))
                if ang <= -180.0:
                    ang = 180.0
                circ_mean_deg[col] = ang

    hbond_dists = _pair_distances(pos_3d, spec.hbond_donor_acceptor_pairs)
    n_hbonds = int(hbond_dists.shape[1])
    mean_hbonds = np.empty((n_hbonds,), dtype=np.float64)
    std_hbonds = np.empty((n_hbonds,), dtype=np.float64)
    for col in range(n_hbonds):
        col_vals = hbond_dists[:, col]
        mu = float(math.fsum(w_norm * col_vals))
        var = float(math.fsum(w_norm * ((col_vals - mu) ** 2)))
        mean_hbonds[col] = mu
        std_hbonds[col] = math.sqrt(max(0.0, var))

    for arr in (
        bla,
        torsions_deg,
        circ_mean_deg,
        circ_r,
        hbond_dists,
        mean_hbonds,
        std_hbonds,
        d_single,
        d_double,
    ):
        arr.setflags(write=False)

    return ChromophoreModeSummary(
        n_frames=n_frames,
        bla_angstrom=bla,
        mean_bla_angstrom=mean_bla,
        std_bla_angstrom=std_bla,
        torsions_deg=torsions_deg,
        circular_mean_torsions_deg=circ_mean_deg,
        circular_resultant_length=circ_r,
        hbond_distances_angstrom=hbond_dists,
        mean_hbond_distances_angstrom=mean_hbonds,
        std_hbond_distances_angstrom=std_hbonds,
        single_bond_lengths_angstrom=d_single,
        double_bond_lengths_angstrom=d_double,
    )


def _validate_excitation_sequence(
    frames: Sequence[EnsembleFrameExcitation],
    name: str,
) -> tuple[EnsembleFrameExcitation, ...]:
    if isinstance(frames, (str, bytes)) or len(frames) < 1:
        msg = f"{name} must be a nonempty sequence of EnsembleFrameExcitation"
        raise ValueError(msg)
    out: list[EnsembleFrameExcitation] = []
    for item in frames:
        if not isinstance(item, EnsembleFrameExcitation):
            msg = (
                f"{name} must contain EnsembleFrameExcitation records, "
                f"got {type(item).__name__}"
            )
            raise ValueError(msg)
        out.append(item)
    return tuple(out)


def _evaluate_spectrum_cpu(
    e_grid: np.ndarray,
    e_sticks: np.ndarray,
    f_sticks: np.ndarray,
    *,
    fwhm_ev: float,
    lineshape: Literal["gaussian", "lorentzian"],
    scale: float,
    max_chunk_bytes: int,
) -> tuple[np.ndarray, int]:
    """Evaluate packed ensemble spectral broadening on CPU in float64."""

    n_grid = int(e_grid.shape[0])
    n_sticks = int(e_sticks.shape[0])
    bytes_per_col = max(1, 16 * n_grid)
    k_chunk = max(1, max_chunk_bytes // bytes_per_col)
    m_chunk = n_grid if 16 * n_grid <= max_chunk_bytes else max(1, max_chunk_bytes // 16)

    acc = np.zeros((n_grid,), dtype=np.float64)
    n_chunks = 0

    if lineshape == "gaussian":
        sigma_g = fwhm_ev / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        norm = 1.0 / (sigma_g * math.sqrt(2.0 * math.pi))
        for m0 in range(0, n_grid, m_chunk):
            m1 = min(n_grid, m0 + m_chunk)
            e_m = e_grid[m0:m1, None]
            for s0 in range(0, n_sticks, k_chunk):
                s1 = min(n_sticks, s0 + k_chunk)
                tile = np.empty((m1 - m0, s1 - s0), dtype=np.float64)
                np.subtract(e_m, e_sticks[None, s0:s1], out=tile)
                tile /= sigma_g
                np.square(tile, out=tile)
                tile *= -0.5
                with np.errstate(over="ignore", under="ignore"):
                    np.exp(tile, out=tile)
                acc[m0:m1] += tile @ f_sticks[s0:s1]
                del tile
                n_chunks += 1
        return np.ascontiguousarray((scale * norm) * acc, dtype=np.float64), n_chunks

    gamma = 0.5 * fwhm_ev
    gamma_over_pi = gamma / math.pi
    gamma_sq = gamma * gamma
    for m0 in range(0, n_grid, m_chunk):
        m1 = min(n_grid, m0 + m_chunk)
        e_m = e_grid[m0:m1, None]
        for s0 in range(0, n_sticks, k_chunk):
            s1 = min(n_sticks, s0 + k_chunk)
            tile = np.empty((m1 - m0, s1 - s0), dtype=np.float64)
            np.subtract(e_m, e_sticks[None, s0:s1], out=tile)
            np.square(tile, out=tile)
            tile += gamma_sq
            np.reciprocal(tile, out=tile)
            acc[m0:m1] += tile @ f_sticks[s0:s1]
            del tile
            n_chunks += 1

    return np.ascontiguousarray((scale * gamma_over_pi) * acc, dtype=np.float64), n_chunks


def _split_fp32(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split float64 values into float32 parts whose sum keeps about 48 bits."""

    high = np.ascontiguousarray(values, dtype=np.float32)
    low = np.empty_like(high)
    np.subtract(values, high, out=low, dtype=np.float64)
    return high, low


def _require_resolved_fp32_width(e_max: float, fwhm_ev: float) -> None:
    """Refuse lines too narrow for energies held as two float32 parts.

    Splitting two energies and subtracting their small parts leaves an error of at most
    ``2**-46`` times the energy. The steepest slope of either line shape is below 1.43 peak
    heights per width, which turns that error into a height.
    """

    narrowest = 1.43 * 2.0**-46 * e_max / _SPECTRUM_FP32_PEAK_ERROR
    if fwhm_ev < narrowest:
        msg = (
            f"backend='mlx_fp32' cannot resolve fwhm_ev={fwhm_ev:.3g} at energies up to "
            f"{e_max:.6g} eV. Use a width of at least {narrowest:.3g} eV, or backend='cpu'"
        )
        raise ValueError(msg)


def _evaluate_spectrum_mlx_fp32(
    e_grid: np.ndarray,
    e_sticks: np.ndarray,
    f_sticks: np.ndarray,
    *,
    fwhm_ev: float,
    lineshape: Literal["gaussian", "lorentzian"],
    scale: float,
    max_chunk_bytes: int,
) -> tuple[np.ndarray, int]:
    """Evaluate packed ensemble spectral broadening on Metal FP32 via exact GEMM."""

    if not mx.metal.is_available():
        msg = "evaluate_batched_ensemble_spectrum backend='mlx_fp32' requires Apple Silicon Metal"
        raise RuntimeError(msg)
    n_grid = int(e_grid.shape[0])
    n_sticks = int(e_sticks.shape[0])
    f_scale = float(np.max(f_sticks))
    if f_scale == 0.0:
        return np.zeros((n_grid,), dtype=np.float64), 1
    _require_resolved_fp32_width(max(float(np.max(e_grid)), float(np.max(e_sticks))), fwhm_ev)

    bytes_per_col = max(1, 32 * n_grid)
    k_chunk = max(1, max_chunk_bytes // bytes_per_col)
    m_chunk = n_grid if 32 * n_grid <= max_chunk_bytes else max(1, max_chunk_bytes // 32)

    # Split energies and scaled strengths reside on both host and device.
    # Include the FP64 accumulator, result, tile, cache and ufunc buffers.
    tile = 32 * m_chunk * min(k_chunk, n_sticks)
    cache_cap = min(max_chunk_bytes, _SPECTRUM_METAL_CACHE_LIMIT_BYTES)
    _admission.ensure_workspace(
        32 * n_grid + 24 * n_sticks + tile + min(tile, cache_cap) + (256 << 10)
    )
    f_scaled = np.empty(n_sticks, dtype=np.float32)
    np.divide(f_sticks, f_scale, out=f_scaled, dtype=np.float64)
    f_scaled = f_scaled[:, None]
    e_grid_hi, e_grid_lo = _split_fp32(e_grid)
    e_sticks_hi, e_sticks_lo = _split_fp32(e_sticks)

    acc_f64 = np.zeros((n_grid,), dtype=np.float64)
    n_chunks = 0

    if lineshape == "gaussian":
        sigma_g = fwhm_ev / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        inv_width = 1.0 / sigma_g
        host_prefactor = scale * f_scale / (sigma_g * math.sqrt(2.0 * math.pi))
    else:
        gamma = 0.5 * fwhm_ev
        inv_width = 1.0 / gamma
        host_prefactor = scale * f_scale / (math.pi * gamma)

    with bounded_qc_allocator(), bounded_qc_cache(cache_cap), mx.stream(mx.gpu):
        grid_hi_gpu, grid_lo_gpu = mx.array(e_grid_hi), mx.array(e_grid_lo)
        sticks_hi_gpu, sticks_lo_gpu = mx.array(e_sticks_hi), mx.array(e_sticks_lo)
        f_sticks_gpu = mx.array(f_scaled, dtype=mx.float32)
        inv_w_gpu = mx.array(inv_width, dtype=mx.float32)
        neg_half_gpu = mx.array(-0.5, dtype=mx.float32)
        one_gpu = mx.array(1.0, dtype=mx.float32)
        clip_lim_gpu = mx.array(20.0, dtype=mx.float32)
        neg_clip_lim_gpu = mx.array(-20.0, dtype=mx.float32)

        for m0 in range(0, n_grid, m_chunk):
            m1 = min(n_grid, m0 + m_chunk)
            for s0 in range(0, n_sticks, k_chunk):
                s1 = min(n_sticks, s0 + k_chunk)
                # Subtract the leading parts first. Near a line this step is exact, and the
                # small parts then restore what float32 energies cannot represent.
                delta = grid_hi_gpu[m0:m1, None] - sticks_hi_gpu[None, s0:s1]
                delta = delta + (grid_lo_gpu[m0:m1, None] - sticks_lo_gpu[None, s0:s1])
                scaled = delta * inv_w_gpu
                if lineshape == "gaussian":
                    scaled = mx.minimum(
                        mx.maximum(scaled, neg_clip_lim_gpu), clip_lim_gpu
                    )
                    profile = mx.exp(neg_half_gpu * (scaled * scaled))
                else:
                    profile = one_gpu / (scaled * scaled + one_gpu)
                partial_gpu = _gpu_gemm_fp32_nn(profile, f_sticks_gpu[s0:s1])
                mx.eval(partial_gpu)
                acc_f64[m0:m1] += np.asarray(partial_gpu, dtype=np.float64)[:, 0]
                del partial_gpu, profile, delta, scaled
                n_chunks += 1

    return np.ascontiguousarray(host_prefactor * acc_f64, dtype=np.float64), n_chunks


def evaluate_batched_ensemble_spectrum(
    frames: Sequence[EnsembleFrameExcitation],
    wavelengths_nm: Sequence[float] | np.ndarray,
    *,
    fwhm_ev: float = 0.25,
    lineshape: Literal["gaussian", "lorentzian"] = "gaussian",
    refractive_index: float = 1.0,
    local_field: Literal["strickler_berg", "none", "lorentz"] = "strickler_berg",
    backend: Literal["cpu", "mlx_fp32"] = "cpu",
    max_chunk_bytes: int = _SPECTRUM_BATCH_CAP_BYTES,
) -> BatchedEnsembleSpectrumResult:
    """Evaluate a weighted ensemble-averaged broadened spectrum across frames.

    Packs weighted stick transitions ``(E_{b,k}, w_b * f_{b,k} / sum_b w_b)``
    across all frames onto a shared wavelength grid and contracts the broadened
    profile matrix in memory-bounded tiles capped at ``max_chunk_bytes``
    (default 64 MiB). On ``backend="cpu"``, runs in float64 BLAS and matches
    the weighted average of frame-by-frame ``broadened_spectrum`` evaluations
    to float64 rounding. On ``backend="mlx_fp32"``, executes explicitly on
    ``mx.stream(mx.gpu)`` using exact IEEE-754 float32 GEMM
    (``_gpu_gemm_fp32_nn``) with float64 host accumulation and strict
    ``mx.set_cache_limit`` restoration.

    Args:
        frames: Nonempty sequence of `EnsembleFrameExcitation` records.
        wavelengths_nm: 1D sequence of strictly positive wavelengths in nm.
        fwhm_ev: Full width at half maximum of the broadening profile in eV.
            Defaults to ``0.25``.
        lineshape: Broadening lineshape, ``"gaussian"`` or ``"lorentzian"``.
            Defaults to ``"gaussian"``.
        refractive_index: Medium refractive index ``n > 0``. Defaults to
            ``1.0``.
        local_field: Dielectric local-field convention, one of
            ``"strickler_berg"``, ``"none"``, or ``"lorentz"``. Defaults to
            ``"strickler_berg"``.
        backend: Execution backend, ``"cpu"`` or ``"mlx_fp32"``. Defaults to
            ``"cpu"``. The float32 route keeps each energy in two parts, so it
            also resolves lines narrower than the float32 spacing.
        max_chunk_bytes: Tile scratch cap in bytes (strictly positive).
            Defaults to 64 MiB.

    Returns:
        A `BatchedEnsembleSpectrumResult` with read-only spectral arrays and
        batch execution metadata.

    Raises:
        ValueError: If any input array, parameter, ``lineshape``,
            ``local_field``, or ``backend`` is invalid. Also if ``backend`` is
            ``"mlx_fp32"`` and ``fwhm_ev`` is below about ``2e-9`` times the
            largest energy, where the line height could be wrong by more than
            ``1e-5`` of its peak. The backend is never changed silently.
        RuntimeError: If ``backend="mlx_fp32"`` is requested when Metal GPU is
            unavailable.
    """

    frame_tuple = _validate_excitation_sequence(frames, "frames")
    wl = _as_real_f64_1d(wavelengths_nm, "wavelengths_nm")
    if bool(np.any(wl <= 0.0)):
        msg = "wavelengths_nm must contain strictly positive values"
        raise ValueError(msg)

    fwhm = _require_pos_float(fwhm_ev, "fwhm_ev")
    n_ref = _require_pos_float(refractive_index, "refractive_index")
    abs_scale, _ = _local_field_scales(n_ref, local_field)
    if not isinstance(lineshape, str) or lineshape not in ("gaussian", "lorentzian"):
        msg = f"lineshape must be 'gaussian' or 'lorentzian', got {lineshape!r}"
        raise ValueError(msg)
    if not isinstance(backend, str) or backend not in ("cpu", "mlx_fp32"):
        msg = f"backend must be 'cpu' or 'mlx_fp32', got {backend!r}"
        raise ValueError(msg)
    chunk_cap = _require_int(max_chunk_bytes, "max_chunk_bytes", minimum=1)

    raw_weights = np.asarray([frame.weight for frame in frame_tuple], dtype=np.float64)
    norm_weights, total_weight = _normalize_weights(raw_weights)

    e_parts = [frame.energies_ev for frame in frame_tuple]
    f_parts = [
        float(norm_weights[idx]) * frame.oscillator_strengths
        for idx, frame in enumerate(frame_tuple)
    ]
    e_sticks = np.ascontiguousarray(np.concatenate(e_parts, axis=0), dtype=np.float64)
    f_sticks = np.ascontiguousarray(np.concatenate(f_parts, axis=0), dtype=np.float64)
    weighted_f_sum = float(math.fsum(f_sticks))

    e_grid = np.ascontiguousarray(EV_NM_PRODUCT / wl, dtype=np.float64)
    scale = SIGMA_EV_CM2_PREFACTOR * abs_scale

    if backend == "mlx_fp32":
        sigma_cm2, n_chunks = _evaluate_spectrum_mlx_fp32(
            e_grid,
            e_sticks,
            f_sticks,
            fwhm_ev=fwhm,
            lineshape=lineshape,
            scale=scale,
            max_chunk_bytes=chunk_cap,
        )
    else:
        sigma_cm2, n_chunks = _evaluate_spectrum_cpu(
            e_grid,
            e_sticks,
            f_sticks,
            fwhm_ev=fwhm,
            lineshape=lineshape,
            scale=scale,
            max_chunk_bytes=chunk_cap,
        )

    molar_ext = np.ascontiguousarray(
        _SIGMA_CM2_TO_EPSILON_M_INV_CM_INV * sigma_cm2,
        dtype=np.float64,
    )
    if not np.all(np.isfinite(sigma_cm2)) or not np.all(np.isfinite(molar_ext)):
        msg = "evaluate_batched_ensemble_spectrum produced non-finite values"
        raise ValueError(msg)

    if weighted_f_sum > 0.0 and float(np.max(sigma_cm2)) > 0.0:
        peak_idx = int(np.argmax(sigma_cm2))
        peak_wl = float(wl[peak_idx])
        peak_ev = float(e_grid[peak_idx])
    else:
        peak_wl = math.nan
        peak_ev = math.nan

    wl_ro = np.array(wl, dtype=np.float64, copy=True, order="C")
    wl_ro.setflags(write=False)
    e_grid.setflags(write=False)
    sigma_cm2.setflags(write=False)
    molar_ext.setflags(write=False)

    return BatchedEnsembleSpectrumResult(
        wavelengths_nm=wl_ro,
        energies_ev=e_grid,
        cross_section_cm2=sigma_cm2,
        molar_extinction=molar_ext,
        lineshape=lineshape,
        fwhm_ev=fwhm,
        refractive_index=n_ref,
        local_field=local_field,
        n_frames=len(frame_tuple),
        n_transitions=int(e_sticks.shape[0]),
        total_weight=total_weight,
        weighted_oscillator_strength_sum=weighted_f_sum,
        peak_wavelength_nm=peak_wl,
        peak_energy_ev=peak_ev,
        backend_used=backend,
        n_chunks=n_chunks,
    )


def _replica_weighted_mean_and_se(
    frames: tuple[EnsembleFrameExcitation, ...],
) -> tuple[float, float | None, int]:
    """Compute weighted bright-state mean energy and replica block standard error."""

    by_replica: dict[str, list[tuple[float, float]]] = {}
    for frame in frames:
        by_replica.setdefault(frame.replica_id, []).append(
            (frame.weight, frame.bright_energy_ev)
        )

    rep_weights: list[float] = []
    rep_means: list[float] = []
    for entries in by_replica.values():
        w_rep = float(math.fsum(w for w, _ in entries))
        mu_rep = float(math.fsum(w * e for w, e in entries)) / w_rep
        rep_weights.append(w_rep)
        rep_means.append(mu_rep)

    n_replicas = len(rep_weights)
    w_arr = np.asarray(rep_weights, dtype=np.float64)
    mu_arr = np.asarray(rep_means, dtype=np.float64)
    p_arr, _ = _normalize_weights(w_arr)
    overall_mean = float(math.fsum(p_arr * mu_arr))

    if n_replicas < 2:
        return overall_mean, None, n_replicas

    sum_p2 = float(math.fsum(p_arr * p_arr))
    denom = 1.0 - sum_p2
    if denom <= 0.0:
        return overall_mean, None, n_replicas

    weighted_sq_dev = float(math.fsum(p_arr * ((mu_arr - overall_mean) ** 2)))
    se_val = math.sqrt(max(0.0, (sum_p2 / denom) * weighted_sq_dev))
    return overall_mean, se_val, n_replicas


def _default_wavelength_grid(
    ensembles: Sequence[tuple[EnsembleFrameExcitation, ...]],
    fwhm_ev: float,
) -> np.ndarray:
    all_e = np.concatenate(
        [frame.energies_ev for ens in ensembles for frame in ens],
        axis=0,
    )
    e_min = float(np.min(all_e))
    e_low = max(min(0.1, 0.5 * e_min), e_min - 4.0 * fwhm_ev)
    e_high = float(np.max(all_e)) + 4.0 * fwhm_ev
    wl_min = EV_NM_PRODUCT / e_high
    wl_max = EV_NM_PRODUCT / e_low
    return np.linspace(wl_min, wl_max, _DEFAULT_WAVELENGTH_GRID_POINTS, dtype=np.float64)


def evaluate_ensemble_stokes_shift(
    ground_ensemble: Sequence[EnsembleFrameExcitation],
    emitting_ensemble: Sequence[EnsembleFrameExcitation],
    *,
    alternative_emitting_ensemble: Sequence[EnsembleFrameExcitation] | None = None,
    wavelength_grid_nm: Sequence[float] | np.ndarray | None = None,
    fwhm_ev: float = 0.25,
    lineshape: Literal["gaussian", "lorentzian"] = "gaussian",
    refractive_index: float = 1.333,
    local_field: Literal["strickler_berg", "none", "lorentz"] = "strickler_berg",
    geometry_budget_mev: float = 15.0,
    backend: Literal["cpu", "mlx_fp32"] = "cpu",
) -> EnsembleStokesShiftResult:
    """Evaluate ensemble vertical absorption, emission, Stokes shift, and geometry gate.

    Computes weighted vertical absorption and emission means from the tracked
    bright roots of separate ground-state and emitting-state ensembles,
    estimates replica-level weighted block standard errors whenever at least
    two independent replicas are present, combines them in quadrature as
    ``stokes_shift_se_mev = 1000.0 * math.hypot(abs_se_ev, em_se_ev)`` under
    the assumption of independent ground and emitting replicas, and constructs
    broadened ensemble spectra via `evaluate_batched_ensemble_spectrum`.

    When ``alternative_emitting_ensemble`` is provided (representing a second
    excited-state geometry protocol evaluated with the same vertical energy
    method), evaluates the paired Stokes-shift sensitivity
    ``|stokes_alt_mev - stokes_primary_mev|`` against ``geometry_budget_mev``
    using strict inequality (``< 15.0 meV`` by default).

    Args:
        ground_ensemble: Nonempty sequence of ground-state (`S0`)
            `EnsembleFrameExcitation` records.
        emitting_ensemble: Nonempty sequence of emitting-state (`S1`)
            `EnsembleFrameExcitation` records.
        alternative_emitting_ensemble: Optional second emitting-state ensemble
            evaluated at an alternative geometry level for paired Stokes-shift
            budget grading.
        wavelength_grid_nm: Optional shared 1D wavelength grid in nm. When
            ``None``, a 512-point grid spanning all transition energies plus
            four FWHM margins is built automatically.
        fwhm_ev: Full width at half maximum in eV for spectral broadening.
            Defaults to ``0.25``.
        lineshape: Broadening lineshape, ``"gaussian"`` or ``"lorentzian"``.
            Defaults to ``"gaussian"``.
        refractive_index: Medium refractive index ``n > 0``. Defaults to
            ``1.333``.
        local_field: Dielectric local-field convention, one of
            ``"strickler_berg"``, ``"none"``, or ``"lorentz"``. Defaults to
            ``"strickler_berg"``.
        geometry_budget_mev: Strict upper bound in meV on the paired
            Stokes-shift difference between ``emitting_ensemble`` and
            ``alternative_emitting_ensemble``. Defaults to ``15.0``.
        backend: Execution backend for batched broadening, ``"cpu"`` or
            ``"mlx_fp32"``. Defaults to ``"cpu"``.

    Returns:
        An `EnsembleStokesShiftResult` with vertical band centers, replica
        standard errors, Stokes shift, broadened spectra, and optional paired
        geometry-gate verdict.

    Raises:
        ValueError: If ensembles, wavelength grid, broadening options, budget,
            or ``backend`` are invalid.
        RuntimeError: If ``backend="mlx_fp32"`` is requested when Metal GPU is
            unavailable.
    """

    ground_tuple = _validate_excitation_sequence(ground_ensemble, "ground_ensemble")
    emit_tuple = _validate_excitation_sequence(emitting_ensemble, "emitting_ensemble")
    alt_tuple = (
        None
        if alternative_emitting_ensemble is None
        else _validate_excitation_sequence(
            alternative_emitting_ensemble, "alternative_emitting_ensemble"
        )
    )

    fwhm = _require_pos_float(fwhm_ev, "fwhm_ev")
    budget_mev = _require_pos_float(geometry_budget_mev, "geometry_budget_mev")

    if wavelength_grid_nm is None:
        ensembles_for_grid = [ground_tuple, emit_tuple]
        if alt_tuple is not None:
            ensembles_for_grid.append(alt_tuple)
        wl_grid = _default_wavelength_grid(ensembles_for_grid, fwhm)
    else:
        wl_grid = _as_real_f64_1d(wavelength_grid_nm, "wavelength_grid_nm")
        if bool(np.any(wl_grid <= 0.0)):
            msg = "wavelength_grid_nm must contain strictly positive values"
            raise ValueError(msg)

    mean_abs_ev, abs_se_ev, n_ground_rep = _replica_weighted_mean_and_se(ground_tuple)
    mean_em_ev, em_se_ev, n_emit_rep = _replica_weighted_mean_and_se(emit_tuple)

    mean_abs_nm = EV_NM_PRODUCT / mean_abs_ev
    mean_em_nm = EV_NM_PRODUCT / mean_em_ev
    stokes_ev = mean_abs_ev - mean_em_ev
    stokes_mev = stokes_ev * 1000.0
    stokes_se_mev = (
        None
        if (abs_se_ev is None or em_se_ev is None)
        else 1000.0 * math.hypot(abs_se_ev, em_se_ev)
    )

    abs_spec = evaluate_batched_ensemble_spectrum(
        ground_tuple,
        wl_grid,
        fwhm_ev=fwhm,
        lineshape=lineshape,
        refractive_index=refractive_index,
        local_field=local_field,
        backend=backend,
    )
    em_spec = evaluate_batched_ensemble_spectrum(
        emit_tuple,
        wl_grid,
        fwhm_ev=fwhm,
        lineshape=lineshape,
        refractive_index=refractive_index,
        local_field=local_field,
        backend=backend,
    )

    alt_mean_em_ev: float | None = None
    alt_mean_em_nm: float | None = None
    alt_em_se_ev: float | None = None
    alt_stokes_mev: float | None = None
    alt_em_spec: BatchedEnsembleSpectrumResult | None = None
    paired_delta_mev: float | None = None
    passes_budget: bool | None = None

    if alt_tuple is not None:
        alt_mean_em_ev, alt_em_se_ev, _ = _replica_weighted_mean_and_se(alt_tuple)
        alt_mean_em_nm = EV_NM_PRODUCT / alt_mean_em_ev
        alt_stokes_mev = (mean_abs_ev - alt_mean_em_ev) * 1000.0
        paired_delta_mev = abs(alt_stokes_mev - stokes_mev)
        passes_budget = paired_delta_mev < budget_mev
        alt_em_spec = evaluate_batched_ensemble_spectrum(
            alt_tuple,
            wl_grid,
            fwhm_ev=fwhm,
            lineshape=lineshape,
            refractive_index=refractive_index,
            local_field=local_field,
            backend=backend,
        )

    return EnsembleStokesShiftResult(
        mean_absorption_ev=mean_abs_ev,
        mean_absorption_nm=mean_abs_nm,
        absorption_se_ev=abs_se_ev,
        mean_emission_ev=mean_em_ev,
        mean_emission_nm=mean_em_nm,
        emission_se_ev=em_se_ev,
        stokes_shift_ev=stokes_ev,
        stokes_shift_mev=stokes_mev,
        stokes_shift_se_mev=stokes_se_mev,
        n_ground_frames=len(ground_tuple),
        n_ground_replicas=n_ground_rep,
        n_emitting_frames=len(emit_tuple),
        n_emitting_replicas=n_emit_rep,
        absorption_spectrum=abs_spec,
        emission_spectrum=em_spec,
        geometry_budget_mev=budget_mev,
        alternative_mean_emission_ev=alt_mean_em_ev,
        alternative_mean_emission_nm=alt_mean_em_nm,
        alternative_emission_se_ev=alt_em_se_ev,
        alternative_stokes_shift_mev=alt_stokes_mev,
        alternative_emission_spectrum=alt_em_spec,
        paired_stokes_shift_delta_mev=paired_delta_mev,
        passes_geometry_budget=passes_budget,
        backend_used=abs_spec.backend_used,
    )
