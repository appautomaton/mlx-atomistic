"""Analytic fixed-cell forces for converged periodic plane-wave DFT."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.dft._compact import _CompactLaneState
from mlx_atomistic.dft._memory import _bounded_dft_allocator
from mlx_atomistic.dft._periodic_models import (
    PeriodicDFTSystem,
    PeriodicKPointResult,
    PeriodicSCFResult,
)
from mlx_atomistic.dft._periodic_pseudopotential_runtime import (
    _periodic_local_forces,
    _periodic_nonlocal_operator,
    _periodic_pseudopotential_format,
    _validate_periodic_upf_nlcc_execution,
)
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.periodic_electrostatics import periodic_ewald_forces
from mlx_atomistic.dft.periodic_gth import _ProjectorCache
from mlx_atomistic.dft.periodic_upf import (
    _build_frozen_nlcc_core_admitted,
    _nlcc_workspace_bytes,
    _periodic_upf_nlcc_forces_impl,
    _upf_core_species_groups,
    _validated_upf_nlcc_ions,
)
from mlx_atomistic.dft.spin_gga import ProductionSpinPBEExchangeCorrelation
from mlx_atomistic.dft.xc import _float64_grid_integral

_FORCE_KPOINT_MATERIALIZATION_BATCH_SIZE = 8


@dataclass(frozen=True)
class PeriodicForceResult:
    """Hellmann--Feynman force decomposition at a converged SCF state.

    Args:
        forces: Total ionic forces in Hartree/bohr.
        local: Local pseudopotential electron-ion contribution.
        nonlocal_force: Nonlocal pseudopotential projector contribution.
        ion_ewald: Periodic ion-ion Ewald contribution.
        timings: Wall-clock phase timings in milliseconds.
        provenance: Method and stationarity metadata.
        nlcc: Optional UPF nonlinear core correction contribution in
            Hartree/bohr, or ``None`` when no ion carries NLCC.
    """

    forces: mx.array
    local: mx.array
    nonlocal_force: mx.array
    ion_ewald: mx.array
    timings: dict[str, float]
    provenance: dict[str, str]
    nlcc: mx.array | None = None

    @property
    def max_force(self) -> float:
        """Return the largest ionic force norm in Hartree/bohr."""

        norms = mx.sqrt(mx.sum(self.forces * self.forces, axis=1))
        return float(mx.max(norms))

    @property
    def net_force(self) -> tuple[float, float, float]:
        """Return the translational force residual in Hartree/bohr."""

        values = np.asarray(mx.sum(self.forces, axis=0), dtype=np.float64)
        return tuple(float(value) for value in values)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe force decomposition."""

        pseudopotential_format = self.provenance.get(
            "pseudopotential_format",
            "gth",
        )
        force_by_term: dict[str, object] = {
            f"local_{pseudopotential_format}": np.asarray(self.local).tolist(),
            f"nonlocal_{pseudopotential_format}": np.asarray(
                self.nonlocal_force
            ).tolist(),
            "ion_ewald": np.asarray(self.ion_ewald).tolist(),
        }
        if self.nlcc is not None:
            force_by_term["nlcc_upf"] = np.asarray(self.nlcc).tolist()
        return {
            "forces_hartree_per_bohr": np.asarray(self.forces).tolist(),
            "force_by_term_hartree_per_bohr": force_by_term,
            "max_force_hartree_per_bohr": self.max_force,
            "net_force_hartree_per_bohr": list(self.net_force),
            "timings_ms": dict(self.timings),
            "provenance": dict(self.provenance),
        }


def _validate_real_density_metadata(
    raw: object,
    *,
    expected_shape: tuple[int, int, int],
    label: str,
) -> None:
    if isinstance(raw, mx.array):
        if tuple(raw.shape) != expected_shape:
            msg = f"{label} shape does not match the periodic force system"
            raise ValueError(msg)
        if mx.issubdtype(raw.dtype, mx.complexfloating) or raw.dtype == mx.bool_:
            msg = f"{label} must be real-valued"
            raise ValueError(msg)
        return
    if isinstance(raw, np.ndarray):
        if tuple(raw.shape) != expected_shape:
            msg = f"{label} shape does not match the periodic force system"
            raise ValueError(msg)
        if not (
            np.issubdtype(raw.dtype, np.floating)
            or np.issubdtype(raw.dtype, np.integer)
        ):
            msg = f"{label} must be real-valued"
            raise ValueError(msg)
        return
    msg = f"{label} must be a real-valued MLX or NumPy array"
    raise ValueError(msg)


def _validated_real_density_array(
    raw: mx.array | np.ndarray,
    *,
    expected_count: float,
    dv: float,
    label: str,
    count_message: str,
) -> tuple[mx.array, float]:
    arr = raw if isinstance(raw, mx.array) else mx.array(raw)
    if mx.issubdtype(arr.dtype, mx.complexfloating) or arr.dtype == mx.bool_:
        msg = f"{label} must be real-valued"
        raise ValueError(msg)
    density = arr.astype(mx.float32)
    density_finite = mx.all(mx.isfinite(density))
    mx.eval(density, density_finite)
    if not bool(density_finite):
        msg = f"{label} is non-finite"
        raise ValueError(msg)
    integrated = _float64_grid_integral(density, dv)
    if not np.isclose(integrated, expected_count, rtol=0.0, atol=1.0e-4):
        raise ValueError(count_message)
    return density, integrated


def _validated_spin_channel_metadata(
    system: PeriodicDFTSystem,
    result: PeriodicSCFResult,
    *,
    cell_matrix: np.ndarray,
) -> tuple[PeriodicKPointResult, ...]:
    channels = result.spin_channels
    if len(channels) != 2 or tuple(ch.label for ch in channels) != ("up", "down"):
        msg = "spin-polarized periodic forces require up and down spin channels"
        raise ValueError(msg)
    up, down = channels
    if not up.kpoints or len(up.kpoints) != len(down.kpoints):
        msg = "spin channels must have matching non-empty k-point inventories"
        raise ValueError(msg)
    for p_up, p_down in zip(up.kpoints, down.kpoints, strict=True):
        if (
            p_up.eigen.is_time_reversal_view != p_down.eigen.is_time_reversal_view
            or p_up.ownership_role != p_down.ownership_role
            or p_up.explicit_index != p_down.explicit_index
            or not np.allclose(p_up.reduced_kpoint, p_down.reduced_kpoint, rtol=0.0, atol=1.0e-12)
            or not np.isfinite(p_up.weight)
            or not np.isfinite(p_down.weight)
            or p_up.weight < 0.0
            or not np.isclose(p_up.weight, p_down.weight, rtol=0.0, atol=1.0e-12)
            or not np.isfinite(p_up.integration_weight)
            or not np.isfinite(p_down.integration_weight)
            or p_up.integration_weight < 0.0
            or not np.isclose(
                p_up.integration_weight,
                p_down.integration_weight,
                rtol=0.0,
                atol=1.0e-12,
            )
            or p_up.basis.basis_fingerprint != p_down.basis.basis_fingerprint
            or p_up.basis.order_fingerprint != p_down.basis.order_fingerprint
            or p_up.basis.grid.shape != system.grid.shape
            or p_down.basis.grid.shape != system.grid.shape
            or not np.array_equal(
                np.asarray(p_up.basis.grid.cell.matrix, dtype=np.float64),
                cell_matrix,
            )
            or not np.array_equal(
                np.asarray(p_down.basis.grid.cell.matrix, dtype=np.float64),
                cell_matrix,
            )
        ):
            msg = "spin channels must share matching k-point metadata and bases"
            raise ValueError(msg)
    for channel in channels:
        _validate_real_density_metadata(
            channel.density,
            expected_shape=system.grid.shape,
            label=f"spin {channel.label} density",
        )
        if not np.isfinite(channel.electron_count) or channel.electron_count < -1.0e-4:
            msg = "spin channel electron count must be finite and non-negative"
            raise ValueError(msg)
    if not np.isclose(
        up.electron_count + down.electron_count,
        system.electron_count,
        rtol=0.0,
        atol=1.0e-4,
    ):
        msg = "spin channel electron counts do not sum to the periodic force system electron count"
        raise ValueError(msg)
    if result.integrated_magnetization is not None and not np.isclose(
        up.electron_count - down.electron_count,
        result.integrated_magnetization,
        rtol=0.0,
        atol=1.0e-4,
    ):
        msg = "spin channel electron counts do not match the reported integrated magnetization"
        raise ValueError(msg)

    fixed_occupations = result.smearing_width_hartree is None
    expected_band_count: int | None = None
    owned: list[PeriodicKPointResult] = []
    for channel in channels:
        target_electrons = 0
        if fixed_occupations:
            target_electrons = int(round(channel.electron_count))
            if (
                not np.isclose(
                    channel.electron_count,
                    target_electrons,
                    rtol=0.0,
                    atol=1.0e-4,
                )
                or target_electrons < 0
            ):
                msg = (
                    "spin-polarized periodic forces require fixed integer "
                    "channel occupations"
                )
                raise ValueError(msg)
        owned_weight = 0.0
        owned_electrons = 0.0
        owned_count = 0
        for point in channel.kpoints:
            eig_shape = tuple(point.eigen.eigenvalues.shape)
            if len(eig_shape) != 1 or eig_shape[0] <= 0:
                msg = "periodic force eigenvalues must be non-empty 1D arrays"
                raise ValueError(msg)
            eig_count = int(eig_shape[0])
            if expected_band_count is None:
                expected_band_count = eig_count
            elif eig_count != expected_band_count:
                msg = "spin channels must share a consistent band count across k-points"
                raise ValueError(msg)
            if not point.eigen.is_time_reversal_view:
                compact = point.eigen._compact_coefficients
                if not isinstance(compact, _CompactLaneState):
                    msg = "periodic forces require compact occupied k-point states"
                    raise ValueError(msg)
                if compact.vector_count != eig_count:
                    msg = "periodic force compact state band count must match eigenvalues"
                    raise ValueError(msg)
                if point.integration_weight <= 0.0:
                    msg = "owned k-point integration weights must be positive"
                    raise ValueError(msg)
                owned_weight += float(point.integration_weight)
                owned_count += 1
                owned.append(point)
            if point.occupations is None:
                msg = "spin-polarized periodic forces require resolved channel occupations"
                raise ValueError(msg)
            occ_raw = np.asarray(point.occupations)
            if occ_raw.ndim != 1 or not (
                np.issubdtype(occ_raw.dtype, np.floating)
                or np.issubdtype(occ_raw.dtype, np.integer)
            ):
                msg = "spin channel occupations must be real numeric 1D vectors"
                raise ValueError(msg)
            if occ_raw.size != eig_count:
                msg = "periodic force occupations must match the retained band count"
                raise ValueError(msg)
            occ = occ_raw.astype(np.float64, copy=False)
            if not np.all(np.isfinite(occ)):
                msg = "spin channel occupations must be finite"
                raise ValueError(msg)
            if fixed_occupations:
                if target_electrons > eig_count:
                    msg = "spin channel electron count exceeds its band capacity"
                    raise ValueError(msg)
                if not (
                    np.all(occ[:target_electrons] == 1.0)
                    and np.all(occ[target_electrons:] == 0.0)
                ):
                    msg = (
                        "spin-polarized periodic forces require fixed integer "
                        "channel occupations"
                    )
                    raise ValueError(msg)
            elif not np.all((occ >= -1.0e-6) & (occ <= 1.0 + 1.0e-6)):
                msg = "spin channel occupations must lie in [0, 1]"
                raise ValueError(msg)
            if not point.eigen.is_time_reversal_view:
                owned_electrons += float(point.integration_weight) * float(np.sum(occ))
        if owned_count == 0:
            msg = "periodic forces require retained occupied k-point states"
            raise ValueError(msg)
        if not np.isclose(owned_weight, 1.0, rtol=0.0, atol=1.0e-4):
            msg = "spin channel k-point integration weights must sum to 1.0"
            raise ValueError(msg)
        if not np.isclose(
            owned_electrons,
            channel.electron_count,
            rtol=0.0,
            atol=1.0e-4,
        ):
            msg = "spin channel occupations do not match channel electron count"
            raise ValueError(msg)
    return tuple(owned)


def _validated_periodic_force_metadata(
    system: PeriodicDFTSystem,
    result: PeriodicSCFResult,
) -> tuple[PeriodicKPointResult, ...]:
    if not result.converged:
        msg = "periodic forces require a converged SCF result"
        raise ValueError(msg)
    if result.point_group_symmetry_reduced:
        msg = "periodic forces do not yet reconstruct point-group symmetry orbits"
        raise ValueError(msg)
    if result.system_fingerprint != system.fingerprint:
        msg = "SCF result does not match the periodic force system"
        raise ValueError(msg)
    _validate_real_density_metadata(
        result.density,
        expected_shape=system.grid.shape,
        label="SCF density",
    )
    if not np.isclose(
        result.electron_count,
        system.electron_count,
        rtol=0.0,
        atol=1e-4,
    ):
        msg = "SCF electron count does not match the periodic force system"
        raise ValueError(msg)
    cell_matrix = np.asarray(system.grid.cell.matrix, dtype=np.float64)
    if result.spin_channels:
        return _validated_spin_channel_metadata(
            system,
            result,
            cell_matrix=cell_matrix,
        )
    owned = result.owned_kpoints
    if not owned:
        msg = "periodic forces require retained occupied k-point states"
        raise ValueError(msg)
    for point in owned:
        if point.basis.grid.shape != system.grid.shape or not np.array_equal(
            np.asarray(point.basis.grid.cell.matrix, dtype=np.float64),
            cell_matrix,
        ):
            msg = "SCF k-point bases do not match the periodic force system"
            raise ValueError(msg)
        compact = point.eigen._compact_coefficients
        if not isinstance(compact, _CompactLaneState):
            msg = "periodic forces require compact occupied k-point states"
            raise ValueError(msg)
        if point.occupations is not None:
            occ_raw = np.asarray(point.occupations)
            if (
                occ_raw.ndim != 1
                or not (
                    np.issubdtype(occ_raw.dtype, np.floating)
                    or np.issubdtype(occ_raw.dtype, np.integer)
                )
                or occ_raw.size != compact.vector_count
                or not np.all(np.isfinite(occ_raw.astype(np.float64, copy=False)))
            ):
                msg = "periodic force occupations must match the retained band count"
                raise ValueError(msg)
    return owned


def _validated_periodic_spin_densities(
    system: PeriodicDFTSystem,
    result: PeriodicSCFResult,
    total_density: mx.array,
) -> tuple[mx.array, mx.array]:
    """Validate collinear spin channel density arrays after memory preflight."""

    densities: list[mx.array] = []
    counts: list[float] = []
    for channel in result.spin_channels:
        channel_density, integrated = _validated_real_density_array(
            channel.density,
            expected_count=channel.electron_count,
            dv=system.grid.dv,
            label=f"spin {channel.label} density",
            count_message="spin channel density integral does not match its electron count",
        )
        densities.append(channel_density)
        counts.append(integrated)
    if not np.isclose(counts[0] + counts[1], system.electron_count, rtol=0.0, atol=1.0e-4):
        msg = "spin channel electron counts do not sum to the periodic force system electron count"
        raise ValueError(msg)
    if result.integrated_magnetization is not None and not np.isclose(
        counts[0] - counts[1],
        result.integrated_magnetization,
        rtol=0.0,
        atol=1.0e-4,
    ):
        msg = "spin channel densities do not match the reported integrated magnetization"
        raise ValueError(msg)
    sum_error = mx.max(mx.abs((densities[0] + densities[1]) - total_density))
    mx.eval(sum_error)
    if float(sum_error) > 1.0e-4:
        msg = "spin channel densities do not sum to the total SCF valence density"
        raise ValueError(msg)
    return densities[0], densities[1]


def _periodic_nonlocal_forces(
    system: PeriodicDFTSystem,
    owned: Sequence[PeriodicKPointResult],
    *,
    projector_cache: _ProjectorCache,
    retained_operators: Mapping[tuple[str, str], object] | None = None,
    allow_nlcc: bool = False,
) -> mx.array:
    force = mx.zeros((system.ion_count, 3), dtype=mx.float32)
    for point_index, point in enumerate(owned, start=1):
        compact = point.eigen._compact_coefficients
        if not isinstance(compact, _CompactLaneState):
            msg = "periodic forces require compact occupied k-point states"
            raise ValueError(msg)
        basis_key = (
            point.basis.basis_fingerprint,
            point.basis.order_fingerprint,
        )
        candidate = (
            None
            if retained_operators is None
            else retained_operators.get(basis_key)
        )
        if candidate is not None and np.array_equal(
            candidate.positions,
            system.positions,
        ):
            operator = (
                candidate
                if candidate.basis is point.basis
                else candidate._rebind_identical_basis(point.basis)
            )
        elif allow_nlcc:
            operator = _periodic_nonlocal_operator(
                system.pseudopotentials,
                point.basis,
                system.positions,
                cache=projector_cache,
                allow_nlcc=True,
            )
        else:
            operator = _periodic_nonlocal_operator(
                system.pseudopotentials,
                point.basis,
                system.positions,
                cache=projector_cache,
            )
        occupations = point.occupations
        if occupations is None:
            occupations = (2.0,) * compact.vector_count
        if len(occupations) != compact.vector_count:
            msg = "periodic force occupations must match the retained band count"
            raise ValueError(msg)
        point_force = operator._forces_compact(
            compact,
            occupations=occupations,
            evaluate=False,
        )
        force = force + float(point.integration_weight) * point_force
        # Bound the lazy projector graph without serializing every k-point.
        if point_index % _FORCE_KPOINT_MATERIALIZATION_BATCH_SIZE == 0:
            mx.eval(force)
    if len(owned) % _FORCE_KPOINT_MATERIALIZATION_BATCH_SIZE:
        mx.eval(force)
    return force


def _validated_force_sum(
    local: mx.array,
    nonlocal_force: mx.array,
    ion_ewald: np.ndarray | mx.array,
    nlcc: np.ndarray | mx.array | None = None,
) -> mx.array:
    """Accumulate opposing force terms in float64 before float32 output."""

    local_f64 = np.asarray(local, dtype=np.float64)
    nonlocal_f64 = np.asarray(nonlocal_force, dtype=np.float64)
    ewald_f64 = np.asarray(ion_ewald, dtype=np.float64)
    ewald_f32 = ewald_f64.astype(np.float32)
    total_f64 = local_f64 + nonlocal_f64 + ewald_f64
    nlcc_valid = True
    if nlcc is not None:
        nlcc_f64 = np.asarray(nlcc, dtype=np.float64)
        nlcc_f32 = nlcc_f64.astype(np.float32)
        nlcc_valid = bool(
            np.all(np.isfinite(nlcc_f64)) and np.all(np.isfinite(nlcc_f32))
        )
        total_f64 = total_f64 + nlcc_f64
    forces_f32 = total_f64.astype(np.float32)
    if (
        not np.all(np.isfinite(local_f64))
        or not np.all(np.isfinite(nonlocal_f64))
        or not np.all(np.isfinite(ewald_f64))
        or not np.all(np.isfinite(ewald_f32))
        or not nlcc_valid
        or not np.all(np.isfinite(forces_f32))
    ):
        msg = "periodic force evaluation produced a non-finite value"
        raise ValueError(msg)
    forces = mx.array(forces_f32, dtype=mx.float32)
    mx.eval(forces)
    return forces


def periodic_scf_forces(
    system: PeriodicDFTSystem,
    result: PeriodicSCFResult,
    *,
    ewald_tolerance: float = 1e-10,
) -> PeriodicForceResult:
    """Evaluate fixed-cell periodic forces from a converged SCF result.

    The local and nonlocal electron-ion terms use analytic derivatives of the
    pseudopotential phase factors. The ion-ion term uses the analytic Ewald
    derivative. Scalar norm-conserving UPF systems with nonlinear core
    correction also include the analytic core-density exchange-correlation
    force on CPU or Metal for spin-unpolarized fixed-occupation production PBE
    states and for fixed-magnetization fixed-occupation collinear spin-PBE
    states. The exchange-correlation potential is evaluated on the selected MLX
    device and contracted with the core phase derivative in host float64.
    There is no ionic Pulay term because the fixed-cell plane-wave basis does
    not depend on ion positions. Finite-temperature results use their resolved
    occupations, yielding the stationary electronic free-energy force.

    Args:
        system: Exact periodic system used for the SCF calculation.
        result: Converged periodic SCF result retaining compact occupied states.
        ewald_tolerance: Real/reciprocal Ewald truncation target. Defaults to
            ``1e-10``.

    Returns:
        Total forces, component forces, timings, and provenance.

    Raises:
        TypeError: If ``system`` or ``result`` has an unsupported type.
        ValueError: If the SCF state is unconverged, mismatched, incomplete, or
            non-finite.
    """

    if not isinstance(system, PeriodicDFTSystem):
        msg = "system must be PeriodicDFTSystem"
        raise TypeError(msg)
    if not isinstance(result, PeriodicSCFResult):
        msg = "result must be PeriodicSCFResult"
        raise TypeError(msg)
    is_spin = bool(result.spin_channels)
    has_nlcc = _validate_periodic_upf_nlcc_execution(
        system.pseudopotentials,
        spin=is_spin,
        smearing=result.smearing_width_hartree,
        xc_functional_name=result._xc_functional_name,
        require_xc_functional_name=True,
        point_group_symmetry_reduced=result.point_group_symmetry_reduced,
        allow_gpu=True,
        allow_fixed_collinear_spin=True,
    )
    owned = _validated_periodic_force_metadata(system, result)
    spin_nlcc_densities: tuple[mx.array, mx.array] | None = None
    nlcc_centers: np.ndarray | None = None
    nlcc_groups: list[tuple[object, list[int], np.ndarray]] = []
    nlcc_core = None
    grid_size = int(system.grid.size)
    validation_bytes = (24 if is_spin else 16) * grid_size
    if has_nlcc:
        nlcc_centers, per_ion, core_grids = _validated_upf_nlcc_ions(
            system.pseudopotentials,
            system.positions,
        )
        nlcc_groups = _upf_core_species_groups(per_ion, core_grids, nlcc_centers)
        retained_core = result._retained_nlcc_core
        if retained_core is not None:
            if not retained_core.matches(
                system.pseudopotentials,
                cell_matrix=np.asarray(system.grid.cell.matrix, dtype=np.float64),
                grid_shape=system.grid.shape,
                positions=system.positions,
            ):
                msg = "retained NLCC core does not match the periodic force system"
                raise ValueError(msg)
            nlcc_core = retained_core
        forces_bytes = _nlcc_workspace_bytes(
            n_grid=grid_size,
            groups=nlcc_groups,
            mode="forces",
            spin_polarized=is_spin,
        )
        core_bytes = (
            _nlcc_workspace_bytes(
                n_grid=grid_size,
                groups=nlcc_groups,
                mode="density",
            )
            + 16 * grid_size
            if nlcc_core is None
            else 0
        )
        # MLX PBE XC evaluation plus host float64 v_xc staging (spin uses two channels).
        xc_bytes = (224 if is_spin else 120) * grid_size
        _admission.ensure_workspace(
            max(forces_bytes, xc_bytes, core_bytes, validation_bytes)
            + (12 * grid_size if nlcc_core is None else 0)
            + (8 * grid_size if is_spin else 0)
        )
    else:
        _admission.ensure_workspace(validation_bytes)
    density, _ = _validated_real_density_array(
        result.density,
        expected_count=system.electron_count,
        dv=system.grid.dv,
        label="SCF density",
        count_message="SCF density is non-finite or has the wrong electron count",
    )
    if is_spin:
        validated_spin = _validated_periodic_spin_densities(
            system,
            result,
            density,
        )
        if has_nlcc:
            spin_nlcc_densities = validated_spin
    timings = {
        "local": 0.0,
        "nonlocal": 0.0,
        "ion_ewald": 0.0,
        "total": 0.0,
    }
    total_start = perf_counter()
    pseudopotential_format = _periodic_pseudopotential_format(
        system.pseudopotentials,
        allow_nlcc=has_nlcc,
    ).value
    retained_cache = result._retained_projector_cache
    retained_operators = result._retained_nonlocal_operators
    use_retained = isinstance(retained_cache, _ProjectorCache) and not retained_cache._closed
    cache_context = (
        nullcontext(retained_cache) if use_retained else _ProjectorCache()
    )
    nlcc: mx.array | None = None
    nlcc_f64: np.ndarray | None = None
    with _bounded_dft_allocator():
        with cache_context as projector_cache:
            phase_start = perf_counter()
            if has_nlcc:
                local = _periodic_local_forces(
                    density,
                    system.pseudopotentials,
                    owned[0].basis,
                    system.positions,
                    allow_nlcc=True,
                )
            else:
                local = _periodic_local_forces(
                    density,
                    system.pseudopotentials,
                    owned[0].basis,
                    system.positions,
                )
            timings["local"] = (perf_counter() - phase_start) * 1000.0

            phase_start = perf_counter()
            nonlocal_force = _periodic_nonlocal_forces(
                system,
                owned,
                projector_cache=projector_cache,
                retained_operators=retained_operators if use_retained else None,
                allow_nlcc=has_nlcc,
            )
            timings["nonlocal"] = (perf_counter() - phase_start) * 1000.0

        phase_start = perf_counter()
        ion_ewald_f64 = np.asarray(
            periodic_ewald_forces(
                system.charges,
                system.positions,
                system.grid.cell,
                tolerance=ewald_tolerance,
                method="analytic",
            ),
            dtype=np.float64,
        )
        ion_ewald = mx.array(ion_ewald_f64.astype(np.float32), dtype=mx.float32)
        mx.eval(ion_ewald)
        timings["ion_ewald"] = (perf_counter() - phase_start) * 1000.0

        if has_nlcc:
            phase_start = perf_counter()
            if nlcc_core is None:
                nlcc_core = _build_frozen_nlcc_core_admitted(
                    system.pseudopotentials,
                    owned[0].basis,
                    system.positions,
                    groups=nlcc_groups,
                )
            if spin_nlcc_densities is not None:
                half_core = (0.5 * nlcc_core.core_density_f32).astype(mx.float32)
                xc_up = (spin_nlcc_densities[0] + half_core).astype(mx.float32)
                xc_down = (spin_nlcc_densities[1] + half_core).astype(mx.float32)
                spin_xc_result = ProductionSpinPBEExchangeCorrelation().evaluate(
                    xc_up,
                    xc_down,
                    system.grid,
                )
                xc_finite = mx.all(mx.isfinite(spin_xc_result.potentials))
                mx.eval(spin_xc_result.potentials, xc_finite)
                if not bool(xc_finite):
                    msg = "periodic NLCC force XC potential is non-finite"
                    raise ValueError(msg)
                vxc_f64 = np.array(spin_xc_result.up_potential, dtype=np.float64, copy=True)
                vxc_f64 += np.asarray(spin_xc_result.down_potential, dtype=np.float64)
                vxc_f64 *= 0.5
                del spin_xc_result, xc_up, xc_down, half_core
            else:
                total_density = (density + nlcc_core.core_density_f32).astype(mx.float32)
                xc_result = ProductionPBEExchangeCorrelation().evaluate(
                    total_density,
                    system.grid,
                )
                xc_finite = mx.all(mx.isfinite(xc_result.potential))
                mx.eval(xc_result.potential, xc_finite)
                if not bool(xc_finite):
                    msg = "periodic NLCC force XC potential is non-finite"
                    raise ValueError(msg)
                vxc_f64 = np.asarray(xc_result.potential, dtype=np.float64)
                del xc_result, total_density
            nlcc_f64 = _periodic_upf_nlcc_forces_impl(
                vxc_f64,
                nlcc_groups,
                ion_count=(
                    int(nlcc_centers.shape[0]) if nlcc_centers is not None else system.ion_count
                ),
                basis=owned[0].basis,
            )
            nlcc = mx.array(nlcc_f64.astype(np.float32), dtype=mx.float32)
            mx.eval(nlcc)
            timings["nlcc"] = (perf_counter() - phase_start) * 1000.0

    forces = _validated_force_sum(local, nonlocal_force, ion_ewald_f64, nlcc_f64)
    timings["total"] = (perf_counter() - total_start) * 1000.0
    nonlocal_provenance = (
        "zero_declared_local_only"
        if pseudopotential_format == "gth"
        and all(pseudo.gth_local_only for pseudo in system.pseudopotentials)
        else "analytic_projector_phase_derivative"
    )
    provenance = {
        "pseudopotential_format": pseudopotential_format,
        f"local_{pseudopotential_format}": (
            "analytic_reciprocal_density_phase_derivative"
        ),
        f"nonlocal_{pseudopotential_format}": nonlocal_provenance,
        "ion_ewald": "analytic_ewald_derivative",
        "pulay": "zero_for_fixed_cell_plane_wave_basis",
        "stationarity": "converged_scf_required",
    }
    if has_nlcc:
        active_device = "gpu" if mx.default_device().type == mx.DeviceType.gpu else "cpu"
        provenance["nlcc_upf"] = "analytic_xc_potential_core_phase_derivative"
        provenance["nlcc_xc_functional"] = (
            ProductionSpinPBEExchangeCorrelation.name
            if spin_nlcc_densities is not None
            else ProductionPBEExchangeCorrelation.name
        )
        provenance["nlcc_device"] = (
            "gpu-xc-cpu-core" if active_device == "gpu" else "cpu"
        )
        provenance["nlcc_xc_device"] = active_device
        provenance["nlcc_xc_precision"] = "float32"
        provenance["nlcc_core_device"] = "cpu"
        provenance["nlcc_core_precision"] = "float64"
    return PeriodicForceResult(
        forces=forces,
        local=local,
        nonlocal_force=nonlocal_force,
        ion_ewald=ion_ewald,
        timings=timings,
        provenance=provenance,
        nlcc=nlcc,
    )
