"""Frozen variational-state energies for periodic cell derivatives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from math import ceil

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft._compact import (
    _CompactBatchPolicy,
    _CompactLaneState,
    _remap_initial_coefficients,
)
from mlx_atomistic.dft._memory import (
    _bounded_dft_allocator,
    _compact_projector_bytes,
)
from mlx_atomistic.dft._periodic_davidson_planner import (
    _stable_compact_capacity_groups,
)
from mlx_atomistic.dft._periodic_davidson_subspace import _rayleigh_quotients_float64
from mlx_atomistic.dft._periodic_density import _density_from_kpoints
from mlx_atomistic.dft._periodic_hamiltonian import PeriodicKohnShamOperator
from mlx_atomistic.dft._periodic_models import (
    PeriodicDFTSystem,
    PeriodicEigenResult,
    PeriodicKPointResult,
    PeriodicSCFConfig,
    PeriodicSCFResult,
)
from mlx_atomistic.dft._periodic_pseudopotential_runtime import (
    _periodic_local_potential_grid,
    _periodic_nonlocal_operator,
    _validate_periodic_upf_nlcc_execution,
)
from mlx_atomistic.dft._periodic_spin_validation import (
    _is_real_float32_mx,
    _validated_periodic_spin_densities,
    _validated_real_density_array,
)
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.grids import ReciprocalGrid
from mlx_atomistic.dft.kpoints import KPointMesh
from mlx_atomistic.dft.periodic_electrostatics import periodic_ewald_energy
from mlx_atomistic.dft.periodic_gth import _ProjectorCache
from mlx_atomistic.dft.periodic_upf import _build_frozen_nlcc_core
from mlx_atomistic.dft.plane_wave import PlaneWaveBasis
from mlx_atomistic.dft.potentials import hartree_potential
from mlx_atomistic.dft.pseudopotentials import PseudopotentialFormat
from mlx_atomistic.dft.spin_gga import ProductionSpinPBEExchangeCorrelation
from mlx_atomistic.dft.xc import (
    ExchangeCorrelationFunctional,
    _float64_grid_dot,
    _float64_grid_integral,
    _float64_scaled_diff_norm,
)


@dataclass(frozen=True)
class _PeriodicFrozenEnergyResult:
    """One frozen variational-state energy on a replacement cell."""

    total_energy: float
    energy_by_term: dict[str, float]
    electron_count: float
    active_counts: tuple[int, ...]
    density: mx.array | None = field(default=None, repr=False, compare=False)
    spin_densities: tuple[mx.array, mx.array] | None = field(
        default=None, repr=False, compare=False
    )


def _transported_basis_for_point(
    system: PeriodicDFTSystem,
    source_point: PeriodicKPointResult,
    *,
    index: int,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    reciprocal: ReciprocalGrid,
) -> PlaneWaveBasis:
    if not 0 <= index < len(kpoint_mesh.points):
        raise ValueError("source k-points require valid explicit indices")
    point = kpoint_mesh.points[index]
    if not np.allclose(
        point.vector,
        source_point.reduced_kpoint,
        atol=1.0e-12,
        rtol=0.0,
    ):
        raise ValueError("source k-point order does not match the fixed mesh")
    return PlaneWaveBasis.from_reduced_kpoint(
        system.grid,
        cutoff_hartree,
        point.vector,
        reciprocal_grid=reciprocal,
        lane_label=f"kpoint:{index}",
        active_integer_g=np.asarray(source_point.basis.active_integer_g),
    )


def _transported_bases(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
) -> tuple[PlaneWaveBasis, ...]:
    if len(source.kpoints) != len(kpoint_mesh.points):
        raise ValueError("source k-point count does not match the fixed mesh")
    reciprocal = ReciprocalGrid.from_real_space(system.grid)
    return tuple(
        _transported_basis_for_point(
            system,
            source_point,
            index=index,
            cutoff_hartree=cutoff_hartree,
            kpoint_mesh=kpoint_mesh,
            reciprocal=reciprocal,
        )
        for index, source_point in enumerate(source.kpoints)
    )


def _transported_owned_bases(
    system: PeriodicDFTSystem,
    owned_points: Sequence[PeriodicKPointResult],
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
) -> dict[int, PlaneWaveBasis]:
    reciprocal = ReciprocalGrid.from_real_space(system.grid)
    bases: dict[int, PlaneWaveBasis] = {}
    for source_point in owned_points:
        index = source_point.explicit_index
        if index is None:
            raise ValueError("source owned k-points require valid explicit indices")
        bases[index] = _transported_basis_for_point(
            system,
            source_point,
            index=index,
            cutoff_hartree=cutoff_hartree,
            kpoint_mesh=kpoint_mesh,
            reciprocal=reciprocal,
        )
    return bases


def _transported_owned_results(
    owned_points: Sequence[PeriodicKPointResult],
    bases: Sequence[PlaneWaveBasis] | Mapping[int, PlaneWaveBasis],
) -> tuple[PeriodicKPointResult, ...]:
    results = []
    for point in owned_points:
        index = point.explicit_index
        state = point.eigen._compact_coefficients
        if index is None or not isinstance(state, _CompactLaneState):
            raise ValueError("source owned k-points require compact explicit states")
        basis = bases[index]
        transported = _remap_initial_coefficients(state, basis._layout)
        eigen = PeriodicEigenResult._from_compact(
            eigenvalues=point.eigen.eigenvalues,
            compact_coefficients=transported,
            basis=basis,
            residuals=point.eigen.residuals,
            orthonormality_error=point.eigen.orthonormality_error,
            iterations=0,
            converged=True,
            subspace_size=point.eigen.subspace_size,
            restart_count=0,
        )
        results.append(replace(point, basis=basis, eigen=eigen))
    return tuple(results)


def _projector_cache_context(
    source: PeriodicSCFResult,
    system: PeriodicDFTSystem,
    projector_cache: _ProjectorCache | None = None,
):
    # Borrow immutable entries through a private LRU. Strained cells must
    # never rebind, evict or invalidate projectors on the unstrained result.
    if projector_cache is not None:
        return nullcontext(projector_cache)
    retained = source._retained_projector_cache
    reuse = (
        retained is not None
        and not retained._closed
        and source.system_fingerprint == system.fingerprint
    )
    return retained._snapshot_live() if reuse else _ProjectorCache()


def _frozen_band_energy(
    results: tuple[PeriodicKPointResult, ...],
    effective_potential: mx.array,
    system: PeriodicDFTSystem,
    *,
    config: PeriodicSCFConfig,
    observer: RuntimeObserver | None,
    source: PeriodicSCFResult,
    allow_nlcc: bool = False,
    projector_cache: _ProjectorCache | None = None,
) -> float:
    policy = config._compact_batch_policy()
    total = 0.0
    with _projector_cache_context(source, system, projector_cache) as cache:
        operators = [
            PeriodicKohnShamOperator._from_shared_potential(
                point.basis,
                effective_potential,
                _periodic_nonlocal_operator(
                    system.pseudopotentials,
                    point.basis,
                    system.positions,
                    cache=cache,
                    allow_nlcc=allow_nlcc,
                ),
                observer,
            )
            for point in results
        ]
        states = [point.eigen._compact_coefficients for point in results]
        if any(not isinstance(state, _CompactLaneState) for state in states):
            raise ValueError("frozen energy requires compact coefficient states")
        if not states:
            return total
        vector_capacity = max(state.vector_count for state in states)
        groups = _stable_compact_capacity_groups(
            states,
            range(len(results)),
            lane_capacity=policy.batch_cap,
            vector_capacity=vector_capacity,
            max_padding_fraction=policy.max_padding_fraction,
        )
        for group_indices, _capacity in groups:
            for start in range(0, len(group_indices), policy.batch_cap):
                chunk = group_indices[start : start + policy.batch_cap]
                group_ops = [operators[index] for index in chunk]
                group_states = [states[index] for index in chunk]
                outcome = PeriodicKohnShamOperator._apply_compact_batch(
                    group_ops,
                    group_states,
                    observer=observer,
                    policy=policy,
                )
                for offset, index in enumerate(chunk):
                    point = results[index]
                    state = states[index]
                    action = outcome.action_for(offset)
                    rayleigh = _rayleigh_quotients_float64(state, action)
                    occupations = point.occupations
                    if occupations is None:
                        occupation_values = np.full(rayleigh.shape, 2.0, dtype=np.float64)
                    else:
                        occupation_values = np.asarray(occupations, dtype=np.float64)
                    total += point.integration_weight * float(
                        np.dot(occupation_values, rayleigh)
                    )
    return total


def _evaluate_periodic_frozen_energy(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    config: PeriodicSCFConfig,
    xc_functional: ExchangeCorrelationFunctional | None,
    observer: RuntimeObserver | None,
) -> _PeriodicFrozenEnergyResult:
    """Evaluate the source variational state on a replacement periodic cell."""

    xc = ProductionPBEExchangeCorrelation() if xc_functional is None else xc_functional
    has_nlcc = _validate_periodic_upf_nlcc_execution(
        system.pseudopotentials,
        spin=config.spin or bool(source.spin_channels),
        smearing=config.smearing or source.smearing_width_hartree,
        xc_functional=xc,
        xc_functional_name=source._xc_functional_name,
        require_xc_functional_name=True,
        hpsi_precision=config.hpsi_precision,
        point_group_symmetry_reduced=(
            kpoint_mesh.point_group_symmetry_reduced
            or source.point_group_symmetry_reduced
        ),
        allow_gpu=True,
    )
    with _bounded_dft_allocator():
        bases = _transported_bases(
            system,
            source,
            cutoff_hartree=cutoff_hartree,
            kpoint_mesh=kpoint_mesh,
        )
        owned = _transported_owned_results(source.owned_kpoints, bases)
        density = _density_from_kpoints(
            owned,
            occupation=2.0 if source.smearing_width_hartree is None else None,
            policy=config._compact_batch_policy(),
            observer=observer,
        )
        dv = system.grid.dv
        electron_count = _float64_grid_integral(density, dv)
        if not np.isfinite(electron_count) or electron_count <= 0.0:
            raise ValueError("frozen orbital density is non-finite or empty")
        density = density * (system.electron_count / electron_count)
        electron_count = _float64_grid_integral(density, dv)
        gamma_basis = PlaneWaveBasis(
            system.grid,
            cutoff_hartree,
            reciprocal_grid=bases[0].reciprocal_grid,
            lane_label="gamma-local-potential",
        )
        hartree = hartree_potential(density, system.grid)
        xc_density = density
        if has_nlcc:
            retained_core = source._retained_nlcc_core
            if retained_core is not None and retained_core.matches(
                system.pseudopotentials,
                cell_matrix=np.asarray(system.grid.cell.matrix, dtype=np.float64),
                grid_shape=system.grid.shape,
                positions=system.positions,
            ):
                core = retained_core
            else:
                core = _build_frozen_nlcc_core(
                    system.pseudopotentials,
                    gamma_basis,
                    system.positions,
                )
            xc_density = (density + core.core_density_f32).astype(mx.float32)
        xc_result = xc.evaluate(xc_density, system.grid)
        local = _periodic_local_potential_grid(
            system.pseudopotentials,
            gamma_basis,
            system.positions,
            allow_nlcc=has_nlcc,
        )
        effective = mx.array(local + hartree + xc_result.potential)
        band_energy = _frozen_band_energy(
            owned,
            effective,
            system,
            config=config,
            observer=observer,
            source=source,
            allow_nlcc=has_nlcc,
        )
        hartree_energy = 0.5 * _float64_grid_dot(density, hartree, dv)
        xc_energy = (
            float(xc_result.total_energy_float64(dv))
            if hasattr(xc_result, "total_energy_float64")
            else _float64_grid_integral(xc_result.energy_density, dv)
        )
        density_xc = _float64_grid_dot(density, xc_result.potential, dv)
    ewald = periodic_ewald_energy(system.charges, system.positions, system.grid.cell)
    internal = band_energy - hartree_energy + xc_energy - density_xc + ewald
    entropy_correction = -(
        0.0
        if source.smearing_width_hartree is None
        else source.smearing_width_hartree * source.electronic_entropy
    )
    total = internal + entropy_correction
    terms = {
        "band": band_energy,
        "hartree": hartree_energy,
        "xc": xc_energy,
        "density_xc_potential": density_xc,
        "ion_ewald": ewald,
        "total": total,
    }
    if source.smearing_width_hartree is not None:
        terms.update(
            {
                "internal_total": internal,
                "entropy_correction": entropy_correction,
            }
        )
    return _PeriodicFrozenEnergyResult(
        total_energy=total,
        energy_by_term=terms,
        electron_count=electron_count,
        active_counts=tuple(basis.active_count for basis in bases),
        density=density,
    )


def _spin_density_batch_policy(
    config: PeriodicSCFConfig,
    owned_count: int,
) -> _CompactBatchPolicy:
    # Bound frozen spin density lanes to the actual owner count so small meshes
    # (such as Gamma or Gamma +/- Q) do not pad to batch_cap and run extra FFTs.
    policy = config._compact_batch_policy()
    return replace(policy, batch_cap=min(policy.batch_cap, owned_count))


def _spin_frozen_energy_workspace_bytes(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult,
    owned_up: Sequence[PeriodicKPointResult],
    *,
    band_count: int,
    config: PeriodicSCFConfig,
) -> int:
    """Estimate live arrays for one strained collinear spin frozen evaluation."""

    grid_size = system.grid.size
    owned_active_counts = tuple(int(point.basis.active_count) for point in owned_up)
    owned_active_total = sum(owned_active_counts)
    max_active = max(owned_active_counts)
    padded_active = min(grid_size, ceil(4 * max_active / 3))
    policy = _spin_density_batch_policy(config, len(owned_active_counts))
    batch_lanes = policy.batch_cap

    # ReciprocalGrid: float32 vectors (3), g2 (1), bool zero_mask (1 B), int32 integer_g (3).
    reciprocal_bytes = (3 * 4 + 4 + 1 + 3 * 4) * grid_size
    # Non-float32-MLX source density copies and base sum/difference check buffers.
    raw_arrays = (
        source.density,
        source.spin_channels[0].density,
        source.spin_channels[1].density,
        source.magnetization_density,
    )
    source_check_bytes = (
        sum(0 if _is_real_float32_mx(raw) else 4 * grid_size for raw in raw_arrays)
        + 2 * 4 * grid_size
    )
    # Up, down, and total densities plus local, Hartree (+FFT scratch), shared, and two V_eff.
    density_and_potential_bytes = (9 * 4 + 2 * 8) * grid_size
    # Owned transported basis layouts (48 B + 8/3 B padding <= 56 B per active wave)
    # plus owned compact orbital payloads for both spin channels.
    transported_bytes = 56 * owned_active_total + 2 * 8 * owned_active_total * band_count
    # Shared projector cache across both spin channels for one strained cell.
    projector_bytes = _compact_projector_bytes(
        system.pseudopotentials,
        owned_active_counts,
        _ProjectorCache.DEFAULT_BUDGET_BYTES,
    )
    # Sequential peak: either spin-PBE value_and_grad (batched 2-ch FFT, 6-ch IFFT,
    # forward+VJP tape, and prime-length FFT scratch) or owner-bounded density/Hpsi batch.
    spin_xc_bytes = 128 * 4 * grid_size
    batch_bytes = min(
        policy.max_transient_bytes,
        batch_lanes
        * (6 * band_count * grid_size + 6 * band_count * padded_active + padded_active)
        * 8,
    )
    return (
        reciprocal_bytes
        + source_check_bytes
        + density_and_potential_bytes
        + transported_bytes
        + projector_bytes
        + max(spin_xc_bytes, batch_bytes)
    )


def _evaluate_periodic_spin_frozen_energy(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    config: PeriodicSCFConfig,
    spin_xc: ProductionSpinPBEExchangeCorrelation,
    observer: RuntimeObserver | None,
    occupied_band_counts: tuple[int, int],
    owned_by_channel: tuple[
        tuple[PeriodicKPointResult, ...],
        tuple[PeriodicKPointResult, ...],
    ],
    check_base_channel_densities: bool = False,
    retain_densities: bool = False,
) -> _PeriodicFrozenEnergyResult:
    """Evaluate a fixed-moment collinear GTH spin state on a replacement cell."""

    if mx.default_device().type != mx.DeviceType.cpu:
        raise ValueError(
            "collinear spin frozen finite-difference stress supports CPU execution only"
        )
    if any(
        pseudo.format != PseudopotentialFormat.GTH
        for pseudo in system.pseudopotentials
    ):
        raise ValueError(
            "collinear spin frozen finite-difference stress supports GTH pseudopotentials only"
        )
    if type(spin_xc) is not ProductionSpinPBEExchangeCorrelation:
        raise ValueError(
            "collinear spin frozen finite-difference stress requires "
            "ProductionSpinPBEExchangeCorrelation"
        )

    density_policy = _spin_density_batch_policy(config, len(owned_by_channel[0]))
    dv = system.grid.dv
    with _bounded_dft_allocator():
        # Build transported layouts for owned k-points only because fixed-G transport
        # keeps partner active counts unchanged without allocating unused view layouts.
        owned_bases = _transported_owned_bases(
            system,
            owned_by_channel[0],
            cutoff_hartree=cutoff_hartree,
            kpoint_mesh=kpoint_mesh,
        )
        owned_up = _transported_owned_results(owned_by_channel[0], owned_bases)
        owned_down = _transported_owned_results(owned_by_channel[1], owned_bases)

        channel_densities: list[mx.array] = []
        for channel_owned, occ_count in zip(
            (owned_up, owned_down),
            occupied_band_counts,
            strict=True,
        ):
            if occ_count == 0:
                channel_densities.append(mx.zeros(system.grid.shape, dtype=mx.float32))
                continue
            density_c = _density_from_kpoints(
                channel_owned,
                occupation=None,
                policy=density_policy,
                observer=observer,
            )
            count_c = _float64_grid_integral(density_c, dv)
            if not np.isfinite(count_c) or count_c <= 0.0:
                raise ValueError("frozen spin orbital density is non-finite or empty")
            channel_densities.append(density_c * (float(occ_count) / count_c))

        up_density, down_density = channel_densities
        total_density = up_density + down_density
        mx.eval(up_density, down_density, total_density)

        if check_base_channel_densities:
            count_tolerance = max(1.0e-4, 1.0e-5 * system.electron_count)
            source_total, _ = _validated_real_density_array(
                source.density,
                expected_count=source.electron_count,
                dv=dv,
                label="SCF density",
                count_message="SCF density integral does not match its electron count",
                min_density_tolerance=-1.0e-6,
                count_tolerance=count_tolerance,
            )
            source_up, source_down = _validated_periodic_spin_densities(
                system,
                source,
                source_total,
                min_density_tolerance=-1.0e-6,
                count_tolerance=count_tolerance,
                check_magnetization_density=True,
                system_context="periodic spin stress system",
            )
            density_limit = min(
                1.0e-2,
                max(10.0 * float(source.density_residual), 1.0e-3),
            )
            for label, orb_density, src_density in (
                ("up", up_density, source_up),
                ("down", down_density, source_down),
            ):
                diff_norm = _float64_scaled_diff_norm(orb_density, 1.0, src_density, dv)
                if not np.isfinite(diff_norm) or diff_norm > density_limit:
                    raise ValueError(
                        f"spin {label} compact orbitals do not match the stored "
                        f"channel density (L2 difference {diff_norm:.6g})"
                    )
            del source_total, source_up, source_down

        electron_count = _float64_grid_integral(total_density, dv)
        # GTH local potential uses only the shared full-grid unshifted ReciprocalGrid.
        local_basis = next(iter(owned_bases.values()))
        hartree = hartree_potential(total_density, system.grid)
        local = _periodic_local_potential_grid(
            system.pseudopotentials,
            local_basis,
            system.positions,
            allow_nlcc=False,
        )
        xc_result = spin_xc.evaluate(up_density, down_density, system.grid)
        shared_potential = local + hartree
        v_eff_up = mx.array(shared_potential + xc_result.up_potential)
        v_eff_down = mx.array(shared_potential + xc_result.down_potential)
        mx.eval(v_eff_up, v_eff_down)

        with _projector_cache_context(source, system) as shared_cache:
            band_energy = sum(
                _frozen_band_energy(
                    channel_owned,
                    v_eff,
                    system,
                    config=config,
                    observer=observer,
                    source=source,
                    allow_nlcc=False,
                    projector_cache=shared_cache,
                )
                for channel_owned, v_eff, occ_count in zip(
                    (owned_up, owned_down),
                    (v_eff_up, v_eff_down),
                    occupied_band_counts,
                    strict=True,
                )
                if occ_count > 0
            )
        hartree_energy = 0.5 * _float64_grid_dot(total_density, hartree, dv)
        xc_energy = float(xc_result.total_energy_float64(dv))
        density_xc = _float64_grid_dot(
            up_density,
            xc_result.up_potential,
            dv,
        ) + _float64_grid_dot(
            down_density,
            xc_result.down_potential,
            dv,
        )
        active_counts = tuple(
            int(point.basis.active_count) for point in source.spin_channels[0].kpoints
        )
        retained_total = total_density if retain_densities else None
        retained_spin = (up_density, down_density) if retain_densities else None
        del (
            owned_up,
            owned_down,
            owned_bases,
            local_basis,
            up_density,
            down_density,
            total_density,
            hartree,
            local,
            shared_potential,
            xc_result,
            v_eff_up,
            v_eff_down,
        )

    ewald = periodic_ewald_energy(system.charges, system.positions, system.grid.cell)
    total = band_energy - hartree_energy + xc_energy - density_xc + ewald
    terms = {
        "band": band_energy,
        "hartree": hartree_energy,
        "xc": xc_energy,
        "density_xc_potential": density_xc,
        "ion_ewald": ewald,
        "total": total,
    }
    return _PeriodicFrozenEnergyResult(
        total_energy=total,
        energy_by_term=terms,
        electron_count=electron_count,
        active_counts=active_counts,
        density=retained_total,
        spin_densities=retained_spin,
    )
