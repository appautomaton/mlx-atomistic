"""Native Born-Oppenheimer molecular dynamics bridge for periodic plane-wave DFT.

Exposes `PeriodicDFTForceTerm`, which implements the `ForceTerm` protocol so
`simulate_nve`, `simulate_nvt`, constraints, and classical bias terms compose
with periodic Kohn-Sham DFT without modifying the MD integrators.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Atoms, Cell, as_mx_array
from mlx_atomistic.dft import (
    ExchangeCorrelationFunctional,
    GammaCenteredGrid,
    KPoint,
    KPointMesh,
    PeriodicDFTSystem,
    PeriodicSCFConfig,
    PeriodicSCFResult,
    PseudopotentialData,
    periodic_scf_forces,
    run_periodic_scf,
)
from mlx_atomistic.dft._periodic_pseudopotential_runtime import (
    _validate_periodic_upf_nlcc_execution,
)
from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint
from mlx_atomistic.units import PRODUCTION_MD_UNITS, MDUnitSystem

# CODATA 2018 / exact SI 2019 constants matching mlx_atomistic.units and
# mlx_atomistic.dft.periodic_stress.
BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
HARTREE_TO_EV = 27.211386245988
EV_TO_KJ_PER_MOL = 96.48533212331001
HARTREE_TO_KJ_PER_MOL = HARTREE_TO_EV * EV_TO_KJ_PER_MOL
HARTREE_PER_BOHR_TO_KJ_PER_MOL_ANGSTROM = HARTREE_TO_KJ_PER_MOL / BOHR_TO_ANGSTROM

WarmStartMode = Literal["cold", "reuse", "linear", "quadratic"]


@dataclass(frozen=True)
class BOMDSCFRecord:
    """Per-evaluation SCF diagnostics recorded during Born-Oppenheimer MD.

    Attributes:
        step: Zero-based SCF evaluation index since creation or last reset.
        scf_iterations: Number of SCF iterations needed for convergence.
        converged: Whether the SCF cycle met its convergence tolerances.
        total_energy_hartree: Variational total or free energy in Hartree.
        density_residual: Final real-space density residual reported by SCF.
        warm_start_mode: Density guess strategy used (``"cold"``, ``"reuse"``,
            ``"linear"``, or ``"quadratic"``).
        used_coefficients: Whether prior orbital continuation coefficients were
            passed to the eigensolver.
        max_displacement_angstrom: Largest minimum-image atomic displacement
            from the prior geometry in Angstrom, or ``None`` on a cold start.
        reset_reason: Explanation when warm-start history was cleared before
            this evaluation, or ``None`` otherwise.
    """

    step: int
    scf_iterations: int
    converged: bool
    total_energy_hartree: float
    density_residual: float
    warm_start_mode: WarmStartMode
    used_coefficients: bool
    max_displacement_angstrom: float | None = None
    reset_reason: str | None = None


def _resolve_kpoint_mesh(kpoint_mesh: KPointMesh | Sequence[int] | None) -> KPointMesh:
    if kpoint_mesh is None:
        return KPointMesh((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))
    if isinstance(kpoint_mesh, KPointMesh):
        return kpoint_mesh
    return GammaCenteredGrid(kpoint_mesh)


def _resolve_per_ion_pseudopotentials(
    pseudopotentials: (
        PseudopotentialData
        | Sequence[PseudopotentialData]
        | Mapping[str, PseudopotentialData]
    ),
    *,
    n_atoms: int,
    symbols: Sequence[str] | None,
) -> tuple[PseudopotentialData, ...]:
    if isinstance(pseudopotentials, PseudopotentialData):
        return (pseudopotentials,) * n_atoms
    if isinstance(pseudopotentials, Mapping):
        if symbols is None:
            msg = (
                "symbols must be provided when pseudopotentials is a mapping "
                "and positions are passed as an array"
            )
            raise ValueError(msg)
        if len(symbols) != n_atoms:
            msg = "symbols length must match atom count"
            raise ValueError(msg)
        resolved: list[PseudopotentialData] = []
        for symbol in symbols:
            if symbol not in pseudopotentials:
                msg = f"missing pseudopotential for element {symbol!r}"
                raise KeyError(msg)
            value = pseudopotentials[symbol]
            if not isinstance(value, PseudopotentialData):
                msg = f"pseudopotential for {symbol!r} must be PseudopotentialData"
                raise TypeError(msg)
            resolved.append(value)
        return tuple(resolved)
    resolved_seq = tuple(pseudopotentials)
    if len(resolved_seq) != n_atoms:
        msg = "pseudopotentials sequence length must match atom count"
        raise ValueError(msg)
    if any(not isinstance(value, PseudopotentialData) for value in resolved_seq):
        msg = "pseudopotentials must contain PseudopotentialData instances"
        raise TypeError(msg)
    return resolved_seq


def _extrapolate_density(
    history: deque[tuple[mx.array, ...]],
    *,
    order: int,
    electron_count: float,
    dv: float,
) -> tuple[tuple[mx.array, ...] | None, WarmStartMode]:
    """Extrapolate the total density, or the up and down densities of a spin calculation.

    The total is scaled to ``electron_count``. A spin channel keeps its own extrapolated
    count, which stays constant at a fixed magnetization.
    """

    count = len(history)
    if count == 0:
        return None, "cold"
    if count == 1 or order == 0:
        return history[-1], "reuse"
    if count == 2 or order == 1:
        raw = [2.0 * b - a for a, b in zip(history[-2], history[-1], strict=True)]
        mode: WarmStartMode = "linear"
    else:
        raw = [
            3.0 * c - 3.0 * b + a
            for a, b, c in zip(history[-3], history[-2], history[-1], strict=True)
        ]
        mode = "quadratic"

    guess = []
    for channel in raw:
        target = electron_count if len(raw) == 1 else max(float(mx.sum(channel) * dv), 0.0)
        clamped = mx.maximum(channel, 0.0)
        integral = float(mx.sum(clamped) * dv)
        if not np.isfinite(integral) or (integral <= 0.0 and target > 0.0):
            return history[-1], "reuse"
        # A fully polarized system has one empty channel.
        guess.append(clamped * (target / integral) if integral > 0.0 else clamped)
    mx.eval(guess)
    return tuple(guess), mode


def _with_own_densities(result: PeriodicSCFResult) -> PeriodicSCFResult:
    """Return the result with new array handles, which in-place changes do not reach.

    The handles share the grids, and the copy keeps the projectors and the core density.
    """

    kept = copy(result)
    channels = tuple(replace(item, density=item.density[...]) for item in result.spin_channels)
    object.__setattr__(kept, "density", result.density[...])
    object.__setattr__(kept, "spin_channels", channels)
    return kept


def _output_arrays(energy: float, forces: np.ndarray | None) -> tuple[mx.array, mx.array | None]:
    """Return new arrays, because callers can change an MLX array in place."""

    return as_mx_array(energy), None if forces is None else as_mx_array(forces)


class PeriodicDFTForceTerm:
    """Periodic plane-wave DFT force term compatible with native MD integrators.

    Converts coordinates from `MDUnitSystem` (Angstrom by default) into atomic
    units (bohr), runs self-consistent periodic Kohn-Sham DFT plus analytic
    Hellmann-Feynman forces, and converts the resulting variational energy and
    forces back into physical MD units (kJ/mol and kJ/(mol*Angstrom) for
    `PRODUCTION_MD_UNITS`).

    Across consecutive MD steps, the term keeps a circular buffer of up to three
    converged real-space electron densities and extrapolates the next starting
    density (clamped non-negative and renormalized to the exact valence electron
    count). A collinear spin calculation keeps the up and down densities and
    extrapolates each one, so the shape of the spin polarization carries over to
    the next step. The first step splits the density with one ratio for the whole
    grid, so a run at zero net magnetization starts and stays without spin
    polarization. When atomic positions jump by more than
    ``max_extrapolation_displacement_angstrom`` (measured using periodic
    minimum-image displacements), or when the cell, atom count, or effective
    per-ion pseudopotential assignment changes, the result cache and
    extrapolation history reset automatically.

    `energy` and `potential_energy` run the SCF only. The first query for forces
    at the same geometry calculates them from that SCF result. If this fails,
    the energy stays valid. `energy_forces` and `forces` at a new geometry store
    a result only when both parts have succeeded.

    An evaluation that fails or is interrupted changes nothing. The last result,
    its warm start and ``scf_history`` stay as they were. A repeated small step
    therefore starts from the same density again and can fail in the same way.
    Call `reset_history` to start it without a warm start.

    The term reads positions on the host, so ``supports_compile`` is ``False``
    and the MD loop keeps it outside ``mx.compile`` even with
    ``compile_force_evaluator=True``.

    Because periodic DFT virials are not evaluated by finite-difference cell
    strain during MD steps, ``supports_virial`` is ``False``. Pass
    ``pressure_diagnostics=False`` in `SimulationConfig` when running
    `simulate_nve` or `simulate_nvt`.
    """

    uses_neighbor_list: bool = False
    supports_compile: bool = False
    supports_virial: bool = False
    analytic_virial_supported: bool = False

    def __init__(
        self,
        *,
        pseudopotentials: (
            PseudopotentialData
            | Sequence[PseudopotentialData]
            | Mapping[str, PseudopotentialData]
        ),
        grid_shape: tuple[int, int, int] | Sequence[int],
        cutoff_hartree: float,
        symbols: Sequence[str] | None = None,
        cell: Cell | Sequence[float] | Sequence[Sequence[float]] | None = None,
        kpoint_mesh: KPointMesh | Sequence[int] | None = None,
        n_bands: int | None = None,
        scf_config: PeriodicSCFConfig | None = None,
        xc_functional: ExchangeCorrelationFunctional | None = None,
        electron_count: float | None = None,
        unit_system: MDUnitSystem | None = None,
        extrapolation_order: int = 1,
        reuse_coefficients: bool = True,
        max_extrapolation_displacement_angstrom: float = 0.5,
        name: str = "periodic_dft",
    ) -> None:
        """Configure a periodic plane-wave DFT force term for Born-Oppenheimer MD.

        Args:
            pseudopotentials: Shared `PseudopotentialData`, ordered per-ion
                sequence, or element-symbol mapping.
            grid_shape: Real-space FFT grid dimensions ``(nx, ny, nz)``.
            cutoff_hartree: Plane-wave kinetic energy cutoff in Hartree.
            symbols: Optional chemical symbols in atom order, required when
                ``pseudopotentials`` is a mapping and raw coordinate arrays are
                passed to `energy_forces`.
            cell: Optional default periodic `Cell` in ``unit_system`` length
                units used when ``cell=None`` is passed to `energy_forces`.
            kpoint_mesh: Optional `KPointMesh` or 3-integer Gamma-centered mesh
                dimensions. Defaults to Gamma-only sampling.
            n_bands: Optional explicit band count passed to `run_periodic_scf`.
            scf_config: Optional `PeriodicSCFConfig` controlling convergence,
                mixing, smearing, and spin.
            xc_functional: Optional `ExchangeCorrelationFunctional`. Defaults to
                production PBE.
            electron_count: Optional total valence electron count overriding the
                neutral pseudopotential charge sum.
            unit_system: Physical `MDUnitSystem` for input coordinates and
                output energy and forces. Defaults to `PRODUCTION_MD_UNITS`.
            extrapolation_order: Real-space density extrapolation order: ``0``
                reuses the prior density, ``1`` uses linear extrapolation
                ``2 * rho_n - rho_{n-1}``, and ``2`` uses second-order
                extrapolation ``3 * rho_n - 3 * rho_{n-1} + rho_{n-2}``.
            reuse_coefficients: Whether to warm-start unpolarized eigensolves
                with the prior converged orbital continuation coefficients.
            max_extrapolation_displacement_angstrom: Maximum per-atom
                minimum-image displacement in Angstrom allowed before clearing
                warm-start history. Defaults to ``0.5``.
            name: Force-term label recorded in MD energy-by-term diagnostics.

        Raises:
            ValueError: If numeric controls or ``extrapolation_order`` are out
                of range.
        """

        if (
            isinstance(cutoff_hartree, (bool, np.bool_))
            or not np.isfinite(float(cutoff_hartree))
            or float(cutoff_hartree) <= 0.0
        ):
            msg = "cutoff_hartree must be finite and positive"
            raise ValueError(msg)
        if extrapolation_order not in {0, 1, 2}:
            msg = "extrapolation_order must be 0, 1, or 2"
            raise ValueError(msg)
        if (
            isinstance(max_extrapolation_displacement_angstrom, (bool, np.bool_))
            or not np.isfinite(float(max_extrapolation_displacement_angstrom))
            or float(max_extrapolation_displacement_angstrom) <= 0.0
        ):
            msg = "max_extrapolation_displacement_angstrom must be finite and positive"
            raise ValueError(msg)
        parsed_grid = tuple(int(dim) for dim in grid_shape)
        if len(parsed_grid) != 3 or any(dim <= 0 for dim in parsed_grid):
            msg = "grid_shape must contain three positive integers"
            raise ValueError(msg)

        resolved_units = PRODUCTION_MD_UNITS if unit_system is None else unit_system
        resolved_units.validate()

        self.name = str(name)
        if isinstance(pseudopotentials, PseudopotentialData):
            self._pseudopotentials: (
                PseudopotentialData
                | tuple[PseudopotentialData, ...]
                | Mapping[str, PseudopotentialData]
            ) = pseudopotentials
            self._shared_pseudo_fingerprint: str | None = _pseudopotential_fingerprint(
                pseudopotentials
            )
            self._symbol_fingerprints: Mapping[str, str] | None = None
            self._sequence_assignment_key: tuple[str, ...] | None = None
        elif isinstance(pseudopotentials, Mapping):
            copied_map: dict[str, PseudopotentialData] = {}
            fingerprints: dict[str, str] = {}
            for raw_symbol, value in pseudopotentials.items():
                if not isinstance(value, PseudopotentialData):
                    msg = f"pseudopotential for {raw_symbol!r} must be PseudopotentialData"
                    raise TypeError(msg)
                symbol_key = str(raw_symbol)
                copied_map[symbol_key] = value
                fingerprints[symbol_key] = _pseudopotential_fingerprint(value)
            self._pseudopotentials = MappingProxyType(copied_map)
            self._shared_pseudo_fingerprint = None
            self._symbol_fingerprints = MappingProxyType(fingerprints)
            self._sequence_assignment_key = None
        else:
            copied_seq = tuple(pseudopotentials)
            if any(not isinstance(value, PseudopotentialData) for value in copied_seq):
                msg = "pseudopotentials must contain PseudopotentialData instances"
                raise TypeError(msg)
            self._pseudopotentials = copied_seq
            self._shared_pseudo_fingerprint = None
            self._symbol_fingerprints = None
            self._sequence_assignment_key = tuple(
                _pseudopotential_fingerprint(value) for value in copied_seq
            )
        self._grid_shape = parsed_grid
        self._cutoff_hartree = float(cutoff_hartree)
        self._symbols = None if symbols is None else tuple(str(s) for s in symbols)
        self._default_cell = (
            None if cell is None else (cell if isinstance(cell, Cell) else Cell(cell))
        )
        self._kpoint_mesh = _resolve_kpoint_mesh(kpoint_mesh)
        self._n_bands = n_bands
        self._scf_config = PeriodicSCFConfig() if scf_config is None else scf_config
        self._xc_functional = xc_functional
        self._electron_count = electron_count
        self._unit_system = resolved_units
        self._extrapolation_order = int(extrapolation_order)
        self._reuse_coefficients = bool(reuse_coefficients)
        self._max_displacement_angstrom = float(max_extrapolation_displacement_angstrom)

        # One total density per step, or the up and down densities with collinear spin.
        self._density_history: deque[tuple[mx.array, ...]] = deque(maxlen=3)
        self._last_positions_ang: np.ndarray | None = None
        self._last_cell_ang: np.ndarray | None = None
        self._last_assignment_key: tuple[str, ...] | None = None
        self._last_scf: PeriodicSCFResult | None = None
        self._cached_key: tuple[bytes, bytes, tuple[str, ...]] | None = None
        # The energy and forces in MD units, on the host and separate from returned arrays.
        # After an energy call the forces are None, and the system and SCF for them are kept.
        self._cached_output: tuple[float, np.ndarray | None] | None = None
        self._force_inputs: tuple[PeriodicDFTSystem, PeriodicSCFResult] | None = None
        # Only the first `_record_count` records belong to the stored state.
        self._scf_history: list[BOMDSCFRecord] = []
        self._record_count = 0

    @property
    def scf_history(self) -> tuple[BOMDSCFRecord, ...]:
        """Ordered per-evaluation SCF diagnostics recorded by this force term."""

        return tuple(self._scf_history[: self._record_count])

    @property
    def scf_iterations(self) -> tuple[int, ...]:
        """SCF iteration counts recorded across evaluations."""

        return tuple(record.scf_iterations for record in self.scf_history)

    @property
    def last_scf_result(self) -> PeriodicSCFResult | None:
        """Most recent converged `PeriodicSCFResult`.

        ``None`` before the first successful call and after `reset_history`.
        Treat it as read only. The term uses the same result for forces that are
        still to come and for the warm start of the next step.
        """

        return self._last_scf

    def reset_history(self) -> None:
        """Clear density extrapolation history, orbital warm starts, and geometry cache."""

        # One call, so an interrupt leaves the old or the empty state.
        vars(self).update(
            _density_history=deque(maxlen=3),
            _last_positions_ang=None,
            _last_cell_ang=None,
            _last_assignment_key=None,
            _last_scf=None,
            _cached_key=None,
            _cached_output=None,
            _force_inputs=None,
        )

    def _resolve_assignment(
        self,
        *,
        n_atoms: int,
        symbols: Sequence[str] | None,
    ) -> tuple[tuple[PseudopotentialData, ...], tuple[str, ...]]:
        per_ion = _resolve_per_ion_pseudopotentials(
            self._pseudopotentials,
            n_atoms=n_atoms,
            symbols=symbols,
        )
        if self._shared_pseudo_fingerprint is not None:
            return per_ion, (self._shared_pseudo_fingerprint,) * n_atoms
        if self._symbol_fingerprints is not None:
            assert symbols is not None
            return per_ion, tuple(self._symbol_fingerprints[str(s)] for s in symbols)
        assert self._sequence_assignment_key is not None
        return per_ion, self._sequence_assignment_key

    def _unpack_inputs(
        self,
        positions: mx.array | Atoms,
        cell: Cell | None,
    ) -> tuple[mx.array, Cell, tuple[str, ...] | None]:
        if isinstance(positions, Atoms):
            symbols: tuple[str, ...] | None = tuple(str(s) for s in positions.symbols)
            coord_array = positions.positions
        else:
            symbols = self._symbols
            coord_array = as_mx_array(positions)
        if coord_array.ndim != 2 or coord_array.shape[1] != 3 or coord_array.shape[0] == 0:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        resolved_cell = self._default_cell if cell is None else cell
        if resolved_cell is None:
            msg = "PeriodicDFTForceTerm requires a periodic Cell"
            raise ValueError(msg)
        return coord_array, resolved_cell, symbols

    def _ionic_forces(self, system: PeriodicDFTSystem, scf_result: PeriodicSCFResult) -> np.ndarray:
        """Return the forces of a converged SCF result in MD units."""

        scale = (
            HARTREE_PER_BOHR_TO_KJ_PER_MOL_ANGSTROM
            * self._unit_system.coordinate_scale_to_angstrom
        )
        forces = periodic_scf_forces(system, scf_result).forces
        return (np.asarray(forces, dtype=np.float64) * scale).astype(np.float32)

    def _evaluate(
        self,
        positions: mx.array | Atoms,
        cell: Cell | None,
        *,
        need_forces: bool = True,
    ) -> tuple[mx.array, mx.array | None]:
        coord_md, cell_md, symbols = self._unpack_inputs(positions, cell)
        length_to_ang = self._unit_system.coordinate_scale_to_angstrom
        positions_ang = np.asarray(coord_md, dtype=np.float64) * length_to_ang
        cell_ang = np.asarray(cell_md.matrix, dtype=np.float64) * length_to_ang
        per_ion, assignment_key = self._resolve_assignment(
            n_atoms=int(positions_ang.shape[0]),
            symbols=symbols,
        )

        # A symmetry-reduced mesh fits one symmetric geometry only. The force code refuses it,
        # and an energy alone would be wrong without an error once an atom has moved.
        need_forces = need_forces or self._kpoint_mesh.point_group_symmetry_reduced

        cache_key = (positions_ang.tobytes(), cell_ang.tobytes(), assignment_key)
        stored_key, stored, inputs = self._cached_key, self._cached_output, self._force_inputs
        if stored_key == cache_key and stored is not None:
            energy, forces = stored
            if need_forces and forces is None:
                assert inputs is not None
                forces = self._ionic_forces(*inputs)
                # A call from a thread or a signal handler can have stored another geometry
                # meanwhile. Keep that one, and never store a key without its own output.
                if self._cached_key is stored_key:
                    vars(self).update(
                        _cached_key=stored_key, _cached_output=(energy, forces), _force_inputs=None
                    )
            return _output_arrays(energy, forces)

        system = PeriodicDFTSystem(
            cell_ang * ANGSTROM_TO_BOHR,
            self._grid_shape,
            positions_ang * ANGSTROM_TO_BOHR,
            electron_count=self._electron_count,
            pseudopotentials=per_ion,
        )
        _validate_periodic_upf_nlcc_execution(
            system.pseudopotentials,
            spin=self._scf_config.spin,
            smearing=self._scf_config.smearing,
            xc_functional=self._xc_functional,
            hpsi_precision=self._scf_config.hpsi_precision,
            point_group_symmetry_reduced=self._kpoint_mesh.point_group_symmetry_reduced,
            allow_gpu=True,
        )

        reset_reason: str | None = None
        max_disp_ang: float | None = None
        if self._last_positions_ang is not None and self._last_cell_ang is not None:
            if self._last_positions_ang.shape != positions_ang.shape:
                reset_reason = "atom_count_changed"
            elif self._last_assignment_key != assignment_key:
                reset_reason = "pseudopotential_assignment_changed"
            elif not np.allclose(self._last_cell_ang, cell_ang, atol=1e-6):
                reset_reason = "cell_changed"
            else:
                delta_ang = as_mx_array(
                    (positions_ang - self._last_positions_ang).astype(np.float32)
                )
                cell_ang_obj = Cell(cell_ang)
                mic_delta = np.asarray(cell_ang_obj.minimum_image(delta_ang), dtype=np.float64)
                max_disp_ang = float(np.max(np.linalg.norm(mic_delta, axis=1)))
                if max_disp_ang > self._max_displacement_angstrom:
                    reset_reason = "displacement_exceeded"

        # A reset only hides the old state from this evaluation. The state is replaced at the
        # end, so a failure keeps it. Until then the old and the new result are both in memory.
        history = self._density_history if reset_reason is None else deque()
        last_scf = self._last_scf if reset_reason is None else None

        guess, warm_start_mode = _extrapolate_density(
            history,
            order=self._extrapolation_order,
            electron_count=system.electron_count,
            dv=system.grid.dv,
        )
        initial_coefficients = None
        if (
            self._reuse_coefficients
            and last_scf is not None
            and not last_scf.spin_channels
        ):
            initial_coefficients = last_scf.continuation_coefficients

        scf_result = run_periodic_scf(
            system,
            cutoff_hartree=self._cutoff_hartree,
            kpoint_mesh=self._kpoint_mesh,
            n_bands=self._n_bands,
            config=self._scf_config,
            xc_functional=self._xc_functional,
            initial_density=guess[0] if guess is not None and len(guess) == 1 else None,
            initial_spin_densities=guess if guess is not None and len(guess) == 2 else None,
            initial_coefficients=initial_coefficients,
        )
        if not scf_result.converged:
            msg = (
                f"BOMD periodic SCF did not converge (status={scf_result.status!r}, "
                f"iterations={scf_result.iterations})"
            )
            raise RuntimeError(msg)

        forces = self._ionic_forces(system, scf_result) if need_forces else None
        energy = float(scf_result.total_energy) * HARTREE_TO_KJ_PER_MOL

        sources = scf_result.spin_channels or (scf_result,)
        density = tuple(mx.real(mx.array(source.density)).astype(mx.float32) for source in sources)
        record = BOMDSCFRecord(
            step=self._record_count,
            scf_iterations=int(scf_result.iterations),
            converged=bool(scf_result.converged),
            total_energy_hartree=float(scf_result.total_energy),
            density_residual=float(scf_result.density_residual),
            warm_start_mode=warm_start_mode,
            used_coefficients=initial_coefficients is not None,
            max_displacement_angstrom=max_disp_ang,
            reset_reason=reset_reason,
        )
        # The new record counts only together with the new state. One call replaces the whole
        # state, so an interrupt leaves the old or the new one and never a mixture.
        del self._scf_history[self._record_count :]
        self._scf_history.append(record)
        vars(self).update(
            _density_history=deque((*history, density), maxlen=3),
            _last_positions_ang=positions_ang,
            _last_cell_ang=cell_ang,
            _last_assignment_key=assignment_key,
            _last_scf=scf_result,
            _cached_key=cache_key,
            _cached_output=(energy, forces),
            _force_inputs=None if need_forces else (system, _with_own_densities(scf_result)),
            _record_count=self._record_count + 1,
        )
        return _output_arrays(energy, forces)

    def energy_forces(
        self,
        positions: mx.array | Atoms,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return periodic DFT potential energy and forces in MD units.

        Args:
            positions: Atomic Cartesian coordinates of shape ``(n_atoms, 3)`` in
                ``unit_system`` length units, or an `Atoms` bundle.
            cell: Periodic simulation `Cell` in ``unit_system`` length units.
                Falls back to the default cell passed at construction when
                omitted.
            pairs: Accepted for `ForceTerm` protocol uniformity and ignored
                because periodic DFT does not use a neighbor list.

        Returns:
            An ``(energy, forces)`` tuple in MD units (kJ/mol and
                kJ/(mol*length) for `PRODUCTION_MD_UNITS`).

        Raises:
            RuntimeError: If the periodic SCF solver fails to converge.
            ValueError: If no periodic cell is available, positions are
                malformed, or the k-point mesh is reduced by point-group
                symmetry.
        """

        del pairs
        return self._evaluate(positions, cell)

    def energy(
        self,
        positions: mx.array | Atoms,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return periodic DFT potential energy in MD units without calculating forces.

        Args:
            positions: Atomic Cartesian coordinates of shape ``(n_atoms, 3)`` or
                an `Atoms` bundle.
            cell: Optional periodic `Cell` overriding the constructor default.

        Returns:
            Scalar potential energy in ``unit_system`` energy units.

        Raises:
            RuntimeError: If the periodic SCF solver fails to converge.
            ValueError: If the inputs are malformed, no periodic cell is
                available, or the k-point mesh is reduced by point-group
                symmetry.
        """

        value, _ = self._evaluate(positions, cell, need_forces=False)
        return value

    def potential_energy(
        self,
        positions: mx.array | Atoms,
        cell: Cell | None = None,
    ) -> mx.array:
        """Alias of `energy` matching the force-evaluation energy hook.

        Args:
            positions: Atomic Cartesian coordinates of shape ``(n_atoms, 3)`` or
                an `Atoms` bundle.
            cell: Optional periodic `Cell` overriding the constructor default.

        Returns:
            Scalar potential energy in ``unit_system`` energy units.
        """

        return self.energy(positions, cell)

    def forces(
        self,
        positions: mx.array | Atoms,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return periodic DFT ionic forces in MD units.

        Args:
            positions: Atomic Cartesian coordinates of shape ``(n_atoms, 3)`` or
                an `Atoms` bundle.
            cell: Optional periodic `Cell` overriding the constructor default.

        Returns:
            Forces of shape ``(n_atoms, 3)`` in ``unit_system`` force units.
        """

        _, value = self._evaluate(positions, cell)
        return value


__all__ = [
    "ANGSTROM_TO_BOHR",
    "BOHR_TO_ANGSTROM",
    "BOMDSCFRecord",
    "EV_TO_KJ_PER_MOL",
    "HARTREE_PER_BOHR_TO_KJ_PER_MOL_ANGSTROM",
    "HARTREE_TO_EV",
    "HARTREE_TO_KJ_PER_MOL",
    "PeriodicDFTForceTerm",
    "WarmStartMode",
]
