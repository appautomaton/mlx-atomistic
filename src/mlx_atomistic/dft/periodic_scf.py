"""Public self-consistent and fixed-density periodic DFT entry points."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import mlx.core as mx

from mlx_atomistic.dft._periodic_band import (
    run_periodic_band_structure as _run_periodic_band_structure,
)
from mlx_atomistic.dft._periodic_band import (
    run_periodic_spin_band_energies as _run_periodic_spin_band_energies,
)
from mlx_atomistic.dft._periodic_davidson import (
    solve_periodic_eigenproblem as solve_periodic_eigenproblem,
)
from mlx_atomistic.dft._periodic_hamiltonian import (
    PeriodicKohnShamOperator as PeriodicKohnShamOperator,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicBandPointResult as PeriodicBandPointResult,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicBandStructureResult as PeriodicBandStructureResult,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicCollinearSpinConfig as PeriodicCollinearSpinConfig,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicDavidsonConfig as PeriodicDavidsonConfig,
)
from mlx_atomistic.dft._periodic_models import PeriodicDFTSystem as PeriodicDFTSystem
from mlx_atomistic.dft._periodic_models import (
    PeriodicEigenResult as PeriodicEigenResult,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicFermiDiracSmearing as PeriodicFermiDiracSmearing,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicFrozenDensity as PeriodicFrozenDensity,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicKPointResult as PeriodicKPointResult,
)
from mlx_atomistic.dft._periodic_models import PeriodicSCFConfig as PeriodicSCFConfig
from mlx_atomistic.dft._periodic_models import PeriodicSCFResult as PeriodicSCFResult
from mlx_atomistic.dft._periodic_models import (
    PeriodicSpinBandChannelEnergies as PeriodicSpinBandChannelEnergies,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicSpinBandEnergiesResult as PeriodicSpinBandEnergiesResult,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicSpinChannelResult as PeriodicSpinChannelResult,
)
from mlx_atomistic.dft._periodic_models import (
    _eigensolve_provenance as _periodic_eigensolve_provenance,
)
from mlx_atomistic.dft._periodic_scf_engine import (
    _PeriodicSCFPause,
    _run_periodic_scf_controlled,
)
from mlx_atomistic.dft._periodic_state import (
    PeriodicSCFAdmissionError as PeriodicSCFAdmissionError,
)
from mlx_atomistic.dft._periodic_state import (
    PeriodicSCFContinuation as PeriodicSCFContinuation,
)
from mlx_atomistic.dft._periodic_state import _PeriodicSCFContinuationState
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.kpoints import BandPath, KPointMesh
from mlx_atomistic.dft.periodic_observables import (
    PeriodicDOSChannel as PeriodicDOSChannel,
)
from mlx_atomistic.dft.periodic_observables import (
    PeriodicDOSResult as PeriodicDOSResult,
)
from mlx_atomistic.dft.periodic_observables import (
    periodic_density_of_states as periodic_density_of_states,
)
from mlx_atomistic.dft.xc import ExchangeCorrelationFunctional


def _eigensolve_provenance() -> dict[str, str]:
    """Preserve the periodic SCF provenance-helper import contract."""

    return _periodic_eigensolve_provenance()


def run_periodic_scf(
    system: PeriodicDFTSystem,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    n_bands: int | None = None,
    config: PeriodicSCFConfig | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    initial_density: mx.array | None = None,
    initial_coefficients: Sequence[mx.array] | None = None,
    observer: RuntimeObserver | None = None,
    pause_after_iteration: int | None = None,
    continue_from: PeriodicSCFContinuation | None = None,
    continuation_max_array_bytes: int | None = None,
    initial_spin_densities: Sequence[mx.array] | None = None,
) -> PeriodicSCFResult:
    """Run weighted self-consistent periodic plane-wave DFT.

    Args:
        system: Periodic GTH or scalar norm-conserving UPF system. Scalar
            norm-conserving UPF inputs with nonlinear core correction are
            supported on CPU or Metal for spin-unpolarized fixed-occupation
            `ProductionPBEExchangeCorrelation` and fixed-magnetization
            fixed-occupation collinear spin-PBE calculations, including
            same-process pause continuation via ``pause_after_iteration`` and
            ``continue_from``, while excluding point-group-reduced k-point
            meshes and durable checkpoints.
        cutoff_hartree: Kinetic cutoff in Hartree. When not transporting an
            explicit integer-G basis, ``system.grid`` must represent the full
            wavefunction sphere ``0.5 |G + k|^2 <= cutoff_hartree`` for every
            k-point without clipping.
        kpoint_mesh: Weighted reduced-coordinate k-point mesh.
        n_bands: Number of computed bands. Fixed occupations default to half
            the electron count. Smearing requires enough additional bands to
            retain at least one partially empty state.
        config: SCF controls. Defaults to `PeriodicSCFConfig`.
        xc_functional: Exchange-correlation functional. Defaults to production PBE.
        initial_density: Optional starting density on the FFT grid. A collinear
            spin calculation splits it with one ratio for the whole grid.
        initial_coefficients: Optional orbital stack per k-point.
        observer: Optional progress, synchronized timing, and work observer.
        pause_after_iteration: Accepted iteration at which to pause a production
            PBE calculation. The iteration must precede the configured limit and
            follow any continued iteration. If SCF converges by that iteration,
            the result is converged and carries no continuation handle.
        continue_from: Same-process handle returned by a paused run. Requires the
            same calculation inputs and excludes initial density and orbitals.
        continuation_max_array_bytes: Optional positive limit on array storage
            owned by a new handle. Requires ``pause_after_iteration``. Solver
            workspaces, retained results and the MLX cache have separate costs.
        initial_spin_densities: Optional starting ``(up, down)`` densities on the
            FFT grid for a collinear spin calculation, in place of
            ``initial_density``. They keep the shape of the spin polarization,
            for example from a nearby geometry. ``fixed_magnetization`` scales
            each channel to its electron count. ``unconstrained`` keeps the
            ratio between the channels and scales their sum.

    Returns:
        Periodic SCF result with complete weighted k-point diagnostics.

    Raises:
        TypeError: If a continuation handle has the wrong type.
        ValueError: If continuation inputs differ, or the pause controls or the
            starting densities are invalid.
        PeriodicSCFAdmissionError: If a host memory check refuses another
            iteration. Production PBE runs keep the last accepted iteration in
            its ``continuation``.
        MemoryError: If the calculation does not fit before it starts, or the
            requested snapshot would exceed its array storage limit.

    Examples:
        Use the same physical and solver inputs for both calls. Supply any
        starting guess only on the first call. The second call continues
        with the saved mixing history and orbitals. A calculation that
        converged early needs no further work. Use a durable checkpoint
        to survive process exit.

        >>> result = run_periodic_scf(**inputs, pause_after_iteration=2)
        >>> if result.continuation is not None:
        ...     result = run_periodic_scf(**inputs, continue_from=result.continuation)
    """

    if continuation_max_array_bytes is not None and (
        pause_after_iteration is None
        or type(continuation_max_array_bytes) is not int
        or continuation_max_array_bytes <= 0
    ):
        msg = "continuation_max_array_bytes must be a positive integer and requires a pause"
        raise ValueError(msg)

    resume_state = None
    pause = None
    captured = None
    fingerprint: str | None = None
    identity_error = ""

    def calculation_fingerprint() -> str:
        from mlx_atomistic.dft._periodic_artifact_contracts import (
            _calculation_fingerprint,
            _periodic_scf_calculation_contract,
        )

        calculation = _periodic_scf_calculation_contract(
            system,
            cutoff_hartree=cutoff_hartree,
            kpoint_mesh=kpoint_mesh,
            n_bands=n_bands,
            config=config,
            xc_functional=xc_functional,
            allow_in_process_nlcc=True,
        )
        return _calculation_fingerprint(calculation)

    def handoff(state: _PeriodicSCFContinuationState) -> PeriodicSCFContinuation:
        if fingerprint is None:
            msg = f"periodic SCF calculation has no resumable identity ({identity_error})"
            raise ValueError(msg)
        if calculation_fingerprint() != fingerprint:
            msg = "periodic SCF calculation identity changed during the run"
            raise ValueError(msg)
        return PeriodicSCFContinuation._capture(state, fingerprint)

    if pause_after_iteration is not None or continue_from is not None:
        config = PeriodicSCFConfig() if config is None else config
        if pause_after_iteration is not None and (
            type(pause_after_iteration) is not int
            or not 0 < pause_after_iteration < config.max_iterations
        ):
            msg = "pause_after_iteration must be a positive integer before the SCF iteration limit"
            raise ValueError(msg)
        if continue_from is not None:
            if type(continue_from) is not PeriodicSCFContinuation:
                msg = "continue_from must be a PeriodicSCFContinuation handle"
                raise TypeError(msg)
            if any(
                guess is not None
                for guess in (initial_density, initial_spin_densities, initial_coefficients)
            ):
                msg = "periodic SCF continuation cannot also use fresh initial guesses"
                raise ValueError(msg)
            continue_from._require_same_process()
            if (
                pause_after_iteration is not None
                and pause_after_iteration <= continue_from.completed_iteration
            ):
                msg = "pause_after_iteration must follow the continued iteration"
                raise ValueError(msg)

        fingerprint = calculation_fingerprint()
        if continue_from is not None:
            if continue_from.calculation_fingerprint != fingerprint:
                msg = "periodic SCF continuation calculation identity does not match the request"
                raise ValueError(msg)
            state = continue_from._state
            resume_state = replace(state, lineage=(*state.lineage, continue_from.provenance_id))

        def capture(state: _PeriodicSCFContinuationState) -> None:
            nonlocal captured
            captured = handoff(state)

        if pause_after_iteration is not None:
            pause = _PeriodicSCFPause(pause_after_iteration, continuation_max_array_bytes, capture)
    else:
        # Bind the inputs before a callback can change them. The solver accepts
        # some inputs that have no identity and reports its own errors.
        try:
            fingerprint = calculation_fingerprint()
        except Exception as error:
            identity_error = f"{type(error).__name__}: {error}"

    result = _run_periodic_scf_controlled(
        system,
        cutoff_hartree=cutoff_hartree,
        kpoint_mesh=kpoint_mesh,
        n_bands=n_bands,
        config=config,
        xc_functional=xc_functional,
        initial_density=initial_density,
        initial_coefficients=initial_coefficients,
        observer=observer,
        resume_state=resume_state,
        pause=pause,
        allow_in_process_resume=continue_from is not None,
        initial_spin_densities=initial_spin_densities,
        handoff=handoff,
    )
    return result if captured is None else replace(result, continuation=captured)


def _run_periodic_scf_fixed_topology(
    system: PeriodicDFTSystem,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    basis_integer_g: Sequence[object],
    n_bands: int | None = None,
    config: PeriodicSCFConfig | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    initial_density: mx.array | None = None,
    initial_coefficients: Sequence[mx.array] | None = None,
    observer: RuntimeObserver | None = None,
) -> PeriodicSCFResult:
    """Run an internal SCF with an exact transported integer-G topology."""

    return _run_periodic_scf_controlled(
        system,
        cutoff_hartree=cutoff_hartree,
        kpoint_mesh=kpoint_mesh,
        n_bands=n_bands,
        config=config,
        xc_functional=xc_functional,
        initial_density=initial_density,
        initial_coefficients=initial_coefficients,
        basis_integer_g=basis_integer_g,
        observer=observer,
    )


def run_periodic_band_structure(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult | PeriodicFrozenDensity,
    band_path: BandPath,
    *,
    n_bands: int | None = None,
    guard_bands: int = 0,
    config: PeriodicDavidsonConfig | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    observer: RuntimeObserver | None = None,
) -> PeriodicBandStructureResult:
    """Solve production periodic bands on top of a converged frozen density.

    The ionic, Hartree, and exchange-correlation potentials are built once
    from ``source`` and reused unchanged at every path point.

    Args:
        system: Periodic GTH or scalar norm-conserving UPF system matching the
            source SCF calculation. Scalar UPF inputs with nonlinear core
            correction require CPU or Metal execution,
            `ProductionPBEExchangeCorrelation`, and an exact
            `system_fingerprint` on `PeriodicFrozenDensity`.
        source: Converged periodic SCF result or validated portable density.
        band_path: Explicit reduced-coordinate k-point path.
        n_bands: Lowest bands to return. Defaults to occupied bands plus eight.
        guard_bands: Extra unpublished states around the requested boundary.
        config: Davidson controls. Defaults to ``PeriodicDavidsonConfig``.
        xc_functional: Exchange-correlation functional. Defaults to production PBE.
            When ``source`` is a `PeriodicSCFResult`, the requested functional must
            match the verified SCF functional provenance. Pass a
            `PeriodicFrozenDensity` for an explicit cross-functional comparison.
        observer: Optional progress and work observer.

    Returns:
        Fixed-density band energies, residuals, bases, and compact eigenstates.

    Raises:
        RuntimeError: If a path-point Davidson solve does not converge.
        TypeError: If ``source`` has an unsupported type.
        ValueError: If source, path, density, or band metadata are inconsistent.
    """

    return _run_periodic_band_structure(
        system,
        source,
        band_path,
        n_bands=n_bands,
        guard_bands=guard_bands,
        config=config,
        xc_functional=xc_functional,
        observer=observer,
    )


def run_periodic_spin_band_energies(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult,
    band_path: BandPath,
    *,
    n_bands: int | None = None,
    guard_bands: int = 0,
    config: PeriodicDavidsonConfig | None = None,
    observer: RuntimeObserver | None = None,
) -> PeriodicSpinBandEnergiesResult:
    """Solve fixed-density collinear spin band energies along a reduced path.

    The ionic local potential and valence Hartree potential are built once from
    ``source``, and ``ProductionSpinPBEExchangeCorrelation`` is evaluated once
    per path to form separate up and down effective potentials. Scalar
    norm-conserving UPF inputs with verified nonlinear core correction split
    the frozen core equally between the two exchange-correlation inputs only.
    Only band energies and direct residuals are retained.

    Args:
        system: Periodic GTH or scalar norm-conserving UPF system matching the
            source SCF calculation.
        source: Converged fixed-magnetization fixed-occupation collinear spin
            ``PeriodicSCFResult`` produced with ``ProductionSpinPBEExchangeCorrelation``
            and standard ``Hpsi`` precision.
        band_path: Explicit reduced-coordinate k-point path.
        n_bands: Lowest bands to return for each spin channel. Defaults to
            ``max(N_up, N_down) + 8`` and must be at least ``max(1, N_up, N_down)``.
        guard_bands: Extra unpublished states around the requested boundary.
        config: Davidson controls. Defaults to ``PeriodicDavidsonConfig``.
        observer: Optional progress and work observer.

    Returns:
        Compact spin-resolved band energies, direct residuals, ordered path
        points, channel filling counts, cutoff, guard count, and source identity.

    Raises:
        RuntimeError: If a channel path-point Davidson solve fails or does not converge.
        TypeError: If ``source``, ``band_path``, or ``config`` has an unsupported type.
        ValueError: If source, path, density, filling, or band controls are invalid.
    """

    return _run_periodic_spin_band_energies(
        system,
        source,
        band_path,
        n_bands=n_bands,
        guard_bands=guard_bands,
        config=config,
        observer=observer,
    )
