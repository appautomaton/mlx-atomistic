"""Frozen variational-state energies for periodic cell derivatives."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft._compact import _CompactLaneState, _remap_initial_coefficients
from mlx_atomistic.dft._memory import _bounded_dft_allocator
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
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.grids import ReciprocalGrid
from mlx_atomistic.dft.kpoints import KPointMesh
from mlx_atomistic.dft.periodic_electrostatics import periodic_ewald_energy
from mlx_atomistic.dft.periodic_gth import _ProjectorCache
from mlx_atomistic.dft.periodic_upf import _build_frozen_nlcc_core
from mlx_atomistic.dft.plane_wave import PlaneWaveBasis
from mlx_atomistic.dft.potentials import hartree_potential
from mlx_atomistic.dft.xc import (
    ExchangeCorrelationFunctional,
    _float64_grid_dot,
    _float64_grid_integral,
)


@dataclass(frozen=True)
class _PeriodicFrozenEnergyResult:
    """One frozen variational-state energy on a replacement cell."""

    total_energy: float
    energy_by_term: dict[str, float]
    electron_count: float
    active_counts: tuple[int, ...]
    density: mx.array = field(repr=False, compare=False)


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
    bases = []
    for index, (point, source_point) in enumerate(
        zip(kpoint_mesh.points, source.kpoints, strict=True)
    ):
        if not np.allclose(
            point.vector,
            source_point.reduced_kpoint,
            atol=1.0e-12,
            rtol=0.0,
        ):
            raise ValueError("source k-point order does not match the fixed mesh")
        bases.append(
            PlaneWaveBasis.from_reduced_kpoint(
                system.grid,
                cutoff_hartree,
                point.vector,
                reciprocal_grid=reciprocal,
                lane_label=f"kpoint:{index}",
                active_integer_g=np.asarray(source_point.basis.active_integer_g),
            )
        )
    return tuple(bases)


def _transported_owned_results(
    source: PeriodicSCFResult,
    bases: tuple[PlaneWaveBasis, ...],
) -> tuple[PeriodicKPointResult, ...]:
    results = []
    for point in source.owned_kpoints:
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


def _frozen_band_energy(
    results: tuple[PeriodicKPointResult, ...],
    effective_potential: mx.array,
    system: PeriodicDFTSystem,
    *,
    config: PeriodicSCFConfig,
    observer: RuntimeObserver | None,
    source: PeriodicSCFResult,
    allow_nlcc: bool = False,
) -> float:
    policy = config._compact_batch_policy()
    total = 0.0
    # Borrow immutable entries through a private LRU. Strained cells must
    # never rebind, evict or invalidate projectors on the unstrained result.
    retained = source._retained_projector_cache
    reuse = (
        retained is not None
        and not retained._closed
        and source.system_fingerprint == system.fingerprint
    )
    with (retained._snapshot_live() if reuse else _ProjectorCache()) as cache:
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
        for start in range(0, len(results), policy.batch_cap):
            stop = min(len(results), start + policy.batch_cap)
            group_states = states[start:stop]
            outcome = PeriodicKohnShamOperator._apply_compact_batch(
                operators[start:stop],
                group_states,
                observer=observer,
                policy=policy,
            )
            for offset, (point, state) in enumerate(
                zip(results[start:stop], group_states, strict=True)
            ):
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
        owned = _transported_owned_results(source, bases)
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
