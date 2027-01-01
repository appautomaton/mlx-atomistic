"""Optional Atomic Simulation Environment (ASE) and Phonopy bridges.

All ASE imports are optional and lazy so importing ``mlx_atomistic.ase`` works
even when the ``viz`` extra is not installed. Unit conversions follow the
CODATA 2018 and exact SI 2019 definitions shared with ``mlx_atomistic.units``
and ``mlx_atomistic.dft``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from math import sqrt
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Atoms, Cell, _matmul_3x3, as_mx_array
from mlx_atomistic.dft import (
    ExchangeCorrelationFunctional,
    GammaCenteredGrid,
    KPoint,
    KPointMesh,
    PeriodicDFTSystem,
    PeriodicSCFConfig,
    PeriodicSCFResult,
    PeriodicStressConfig,
    PseudopotentialData,
    PseudopotentialFormat,
    periodic_analytic_stress,
    periodic_finite_difference_stress,
    periodic_scf_forces,
    run_periodic_scf,
)
from mlx_atomistic.dft._periodic_pseudopotential_runtime import (
    _validate_periodic_upf_nlcc_execution,
)
from mlx_atomistic.force_evaluation import (
    ForceTerm,
    _as_force_terms,
    _energy_forces_from_terms,
    _validate_neighbor_coverage,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.units import (
    DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
    PRODUCTION_MD_UNITS,
    MDUnitSystem,
)

# CODATA 2018 / exact SI 2019 conversion constants matching mlx_atomistic.units
# and mlx_atomistic.dft.periodic_stress.
BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
HARTREE_TO_EV = 27.211386245988
EV_TO_KJ_PER_MOL = 96.48533212331001
KJ_PER_MOL_TO_EV = 1.0 / EV_TO_KJ_PER_MOL
HARTREE_TO_KJ_PER_MOL = HARTREE_TO_EV * EV_TO_KJ_PER_MOL
HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM = HARTREE_TO_EV / BOHR_TO_ANGSTROM
HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3 = HARTREE_TO_EV / (BOHR_TO_ANGSTROM**3)

# In ASE, internal velocity is Angstrom / t_ASE where 0.5 * m_Da * v_ASE^2 = E_eV.
# In mlx_atomistic production MD units, 0.5 * m_Da * v_(A/ps)^2 * 0.01 = E_(kJ/mol).
# Matching kinetic energies gives v_(A/ps) = v_ASE * sqrt(EV_TO_KJ_PER_MOL / 0.01).
ASE_VELOCITY_TO_ANGSTROM_PER_PS = sqrt(
    EV_TO_KJ_PER_MOL / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL
)

_MISSING_ASE_MSG = (
    "Install optional dependency 'ase' (for example via `mlx-atomistic[viz]`) "
    "to use mlx_atomistic.ase."
)

_VOIGT_STRAIN_BASES = (
    np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
    np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
    np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.5, 0.0]], dtype=np.float64),
    np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
    np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
)

try:
    from ase.calculators.calculator import (
        Calculator as _ASECalculatorBase,
    )
    from ase.calculators.calculator import (
        PropertyNotImplementedError as _ASEPropertyNotImplementedError,
    )
    from ase.calculators.calculator import (
        all_changes as _ASE_ALL_CHANGES,
    )

    _ASE_AVAILABLE = True
except ImportError:
    _ASE_AVAILABLE = False
    _ASE_ALL_CHANGES = [
        "positions",
        "numbers",
        "cell",
        "pbc",
        "initial_charges",
        "initial_magmoms",
    ]

    class _ASEPropertyNotImplementedError(NotImplementedError):
        """Fallback error used when ASE is not installed."""

    class _ASECalculatorBase:
        """Fallback base class used when ASE is not installed."""

        implemented_properties: list[str] = []

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            _require_ase()


def _require_ase():
    """Import and return the ``ase`` package or raise a clear ``ImportError``."""

    try:
        import ase
    except ImportError as exc:
        raise ImportError(_MISSING_ASE_MSG) from exc
    return ase


def _resolve_kpoints(kpoints: KPointMesh | Sequence[int] | None) -> KPointMesh:
    if kpoints is None:
        return KPointMesh((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))
    if isinstance(kpoints, KPointMesh):
        return kpoints
    return GammaCenteredGrid(kpoints)


def _resolve_pseudopotentials(
    symbols: Sequence[str],
    pseudopotentials: (
        Mapping[str, PseudopotentialData]
        | PseudopotentialData
        | Sequence[PseudopotentialData]
    ),
) -> tuple[PseudopotentialData, ...]:
    if isinstance(pseudopotentials, PseudopotentialData):
        return (pseudopotentials,) * len(symbols)
    if isinstance(pseudopotentials, Mapping):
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
    if len(resolved_seq) != len(symbols):
        msg = "pseudopotentials sequence length must match atom count"
        raise ValueError(msg)
    if any(not isinstance(value, PseudopotentialData) for value in resolved_seq):
        msg = "pseudopotentials must contain PseudopotentialData instances"
        raise TypeError(msg)
    return resolved_seq


def _symmetric_tensor_to_voigt(tensor: np.ndarray) -> np.ndarray:
    sym = 0.5 * (tensor + tensor.T)
    return np.array(
        [sym[0, 0], sym[1, 1], sym[2, 2], sym[1, 2], sym[0, 2], sym[0, 1]],
        dtype=np.float64,
    )


def cell_from_ase(ase_atoms: Any) -> Cell | None:
    """Extract an `mlx_atomistic.core.Cell` from an ASE `Atoms` object.

    Non-periodic structures (``pbc=(False, False, False)``) return ``None``.
    Partially periodic structures (1D or 2D PBC) raise ``ValueError`` because
    `Cell` represents 3D periodic boundary conditions only.

    Args:
        ase_atoms: An ``ase.Atoms`` structure whose cell is expressed in
            Angstrom with row-vector lattice conventions.

    Returns:
        A `Cell` in Angstrom for 3D periodic structures, or ``None`` when all
            PBC flags are false.

    Raises:
        ImportError: If optional dependency ``ase`` is not installed.
        ValueError: If periodicity is partial or the cell matrix is singular
            or left-handed.
    """

    _require_ase()
    pbc = tuple(bool(flag) for flag in ase_atoms.pbc)
    if not any(pbc):
        return None
    if not all(pbc):
        msg = "mlx_atomistic.core.Cell requires either full 3D periodicity or no periodicity"
        raise ValueError(msg)
    matrix = np.asarray(ase_atoms.cell.array, dtype=np.float64)
    return Cell(matrix)


def charges_from_ase(ase_atoms: Any) -> mx.array | None:
    """Extract per-atom initial charges from an ASE `Atoms` object when set.

    Args:
        ase_atoms: An ``ase.Atoms`` instance.

    Returns:
        An ``mx.array`` of shape ``(n_atoms,)`` in elementary charges if
            ``initial_charges`` is stored on ``ase_atoms``, otherwise ``None``.

    Raises:
        ImportError: If optional dependency ``ase`` is not installed.
    """

    _require_ase()
    if not ase_atoms.has("initial_charges"):
        return None
    return as_mx_array(np.asarray(ase_atoms.get_initial_charges(), dtype=np.float32))


def atoms_from_ase(ase_atoms: Any) -> Atoms:
    """Convert an ASE `Atoms` object to an `mlx_atomistic.core.Atoms` bundle.

    Positions are copied in Angstrom and masses in dalton (atomic mass units).
    When momenta are present on ``ase_atoms``, velocities are converted from
    ASE internal velocity units (Angstrom per ASE time unit) into production MD
    units (Angstrom/ps) by multiplying by ``ASE_VELOCITY_TO_ANGSTROM_PER_PS``.
    Use `cell_from_ase` and `charges_from_ase` to read the periodic cell and
    initial partial charges separately.

    Args:
        ase_atoms: An ``ase.Atoms`` structure.

    Returns:
        An `Atoms` instance with MLX-backed arrays in production MD units.

    Raises:
        ImportError: If optional dependency ``ase`` is not installed.
    """

    _require_ase()
    symbols = tuple(str(symbol) for symbol in ase_atoms.get_chemical_symbols())
    positions = as_mx_array(np.asarray(ase_atoms.get_positions(), dtype=np.float32))
    raw_masses = np.asarray(ase_atoms.get_masses(), dtype=np.float32)
    masses = as_mx_array(np.where(raw_masses > 0.0, raw_masses, 1.0))
    velocities = None
    if ase_atoms.has("momenta"):
        vel_ase = np.asarray(ase_atoms.get_velocities(), dtype=np.float64)
        velocities = as_mx_array(
            (vel_ase * ASE_VELOCITY_TO_ANGSTROM_PER_PS).astype(np.float32)
        )
    return Atoms(
        symbols=symbols,
        positions=positions,
        masses=masses,
        velocities=velocities,
    )


def atoms_to_ase(
    atoms: Atoms,
    *,
    cell: Cell | None = None,
    pbc: bool | Sequence[bool] | None = None,
    charges: Sequence[float] | np.ndarray | mx.array | None = None,
) -> Any:
    """Convert an `mlx_atomistic.core.Atoms` bundle to an ASE `Atoms` object.

    Positions are interpreted in Angstrom, masses in dalton, and velocities
    (when present) in Angstrom/ps. Velocities are divided by
    ``ASE_VELOCITY_TO_ANGSTROM_PER_PS`` so ASE stores equivalent kinetic
    energies in eV.

    Args:
        atoms: An `mlx_atomistic.core.Atoms` collection.
        cell: Optional periodic `Cell` in Angstrom. When provided and ``pbc``
            is omitted, full 3D periodicity ``(True, True, True)`` is enabled.
        pbc: Optional periodicity flags overriding the default derived from
            ``cell``.
        charges: Optional per-atom partial charges in elementary charges.

    Returns:
        An ``ase.Atoms`` instance.

    Raises:
        ImportError: If optional dependency ``ase`` is not installed.
        TypeError: If ``atoms`` is not an `Atoms` instance.
    """

    ase = _require_ase()
    if not isinstance(atoms, Atoms):
        msg = "atoms must be an mlx_atomistic.core.Atoms instance"
        raise TypeError(msg)
    positions_np = np.asarray(atoms.positions, dtype=np.float64)
    masses_np = np.asarray(atoms.masses, dtype=np.float64)
    ase_atoms = ase.Atoms(
        symbols=list(atoms.symbols),
        positions=positions_np,
        masses=masses_np,
    )
    if atoms.velocities is not None:
        vel_ang_per_ps = np.asarray(atoms.velocities, dtype=np.float64)
        ase_atoms.set_velocities(vel_ang_per_ps / ASE_VELOCITY_TO_ANGSTROM_PER_PS)
    if cell is not None:
        ase_atoms.set_cell(np.asarray(cell.matrix, dtype=np.float64))
        ase_atoms.set_pbc((True, True, True) if pbc is None else pbc)
    elif pbc is not None:
        ase_atoms.set_pbc(pbc)
    if charges is not None:
        ase_atoms.set_initial_charges(np.asarray(charges, dtype=np.float64))
    return ase_atoms


def periodic_dft_system_from_ase(
    ase_atoms: Any,
    *,
    pseudopotentials: (
        Mapping[str, PseudopotentialData]
        | PseudopotentialData
        | Sequence[PseudopotentialData]
    ),
    grid_shape: tuple[int, int, int] | Sequence[int],
    cutoff_hartree: float | None = None,
    electron_count: float | None = None,
) -> PeriodicDFTSystem:
    """Build a `PeriodicDFTSystem` in bohr from a 3D periodic ASE `Atoms`.

    Cell vectors and ionic Cartesian positions are converted from Angstrom to
    bohr using ``ANGSTROM_TO_BOHR``.

    Args:
        ase_atoms: A 3D periodic ``ase.Atoms`` crystal structure.
        pseudopotentials: Mapping from element symbol to `PseudopotentialData`,
            one shared `PseudopotentialData`, or an ordered per-ion sequence.
        grid_shape: Real-space FFT grid dimensions ``(nx, ny, nz)``.
        cutoff_hartree: Optional plane-wave cutoff in Hartree validated for
            positivity when supplied.
        electron_count: Optional total valence electron count overriding the
            neutral pseudopotential charge sum.

    Returns:
        A `PeriodicDFTSystem` in atomic units (bohr).

    Raises:
        ImportError: If optional dependency ``ase`` is not installed.
        KeyError: If a chemical symbol is missing from a pseudopotential map.
        ValueError: If ``ase_atoms`` is not 3D periodic or ``cutoff_hartree``
            is invalid.
    """

    _require_ase()
    pbc = tuple(bool(flag) for flag in ase_atoms.pbc)
    if not all(pbc):
        msg = "PeriodicDFTSystem requires 3D periodic boundary conditions"
        raise ValueError(msg)
    if cutoff_hartree is not None and (
        isinstance(cutoff_hartree, (bool, np.bool_))
        or not np.isfinite(float(cutoff_hartree))
        or float(cutoff_hartree) <= 0.0
    ):
        msg = "cutoff_hartree must be finite and positive"
        raise ValueError(msg)
    symbols = tuple(str(symbol) for symbol in ase_atoms.get_chemical_symbols())
    per_ion = _resolve_pseudopotentials(symbols, pseudopotentials)
    cell_bohr = np.asarray(ase_atoms.cell.array, dtype=np.float64) * ANGSTROM_TO_BOHR
    positions_bohr = np.asarray(ase_atoms.get_positions(), dtype=np.float64) * ANGSTROM_TO_BOHR
    return PeriodicDFTSystem(
        cell_bohr,
        grid_shape,
        positions_bohr,
        electron_count=electron_count,
        pseudopotentials=per_ion,
    )


def trajectory_record_to_ase(
    result: Any,
    template_atoms: Atoms | Any | None = None,
    *,
    cell: Cell | None = None,
    symbols: Sequence[str] | None = None,
) -> list[Any]:
    """Convert a trajectory record or MD result into a list of ASE `Atoms`.

    Accepts `TrajectoryRecord`, `NVEResult`, `NVTResult`, `NPTResult`, or
    `SimulationResult`. When per-frame ``cell_history`` is present (for example
    from NPT runs), each output frame receives its corresponding cell matrix.

    Args:
        result: Native trajectory record or MD result object holding sampled
            positions (and optional velocities, steps, times, and cells).
        template_atoms: Optional `mlx_atomistic.core.Atoms` or ``ase.Atoms``
            supplying chemical symbols, masses, and default cell when absent
            from ``result``.
        cell: Optional static `Cell` in Angstrom used when ``result`` has no
            stored cell or ``cell_history``.
        symbols: Optional chemical symbols overriding ``result.symbols`` or
            ``template_atoms``.

    Returns:
        A list of ``ase.Atoms`` frames in trajectory order, with ``step`` and
            ``time_ps`` recorded in each frame's ``info`` dictionary when
            available.

    Raises:
        ImportError: If optional dependency ``ase`` is not installed.
        ValueError: If chemical symbols cannot be determined or frame array
            shapes are inconsistent.
    """

    ase = _require_ase()
    raw_positions = getattr(result, "sampled_positions", None)
    if raw_positions is None:
        raw_positions = getattr(result, "positions", None)
    if raw_positions is None:
        msg = "result must provide sampled_positions or positions"
        raise ValueError(msg)
    positions_all = np.asarray(raw_positions, dtype=np.float64)
    if positions_all.ndim != 3 or positions_all.shape[2] != 3:
        msg = "trajectory positions must have shape (n_frames, n_atoms, 3)"
        raise ValueError(msg)
    n_frames, n_atoms, _ = positions_all.shape

    raw_velocities = getattr(result, "sampled_velocities", None)
    if raw_velocities is None:
        raw_velocities = getattr(result, "velocities", None)
    velocities_all = (
        None if raw_velocities is None else np.asarray(raw_velocities, dtype=np.float64)
    )

    resolved_symbols: tuple[str, ...] | None = None
    resolved_masses: np.ndarray | None = None
    template_cell: np.ndarray | None = None
    if symbols is not None:
        resolved_symbols = tuple(str(symbol) for symbol in symbols)
    elif getattr(result, "symbols", None):
        resolved_symbols = tuple(str(symbol) for symbol in result.symbols)
    elif isinstance(template_atoms, Atoms):
        resolved_symbols = template_atoms.symbols
    elif template_atoms is not None and hasattr(template_atoms, "get_chemical_symbols"):
        resolved_symbols = tuple(str(s) for s in template_atoms.get_chemical_symbols())

    if resolved_symbols is None or len(resolved_symbols) != n_atoms:
        msg = "trajectory_record_to_ase requires chemical symbols matching n_atoms"
        raise ValueError(msg)

    if isinstance(template_atoms, Atoms):
        resolved_masses = np.asarray(template_atoms.masses, dtype=np.float64)
    elif template_atoms is not None and hasattr(template_atoms, "get_masses"):
        resolved_masses = np.asarray(template_atoms.get_masses(), dtype=np.float64)
        if all(bool(flag) for flag in template_atoms.pbc):
            template_cell = np.asarray(template_atoms.cell.array, dtype=np.float64)

    cell_history_raw = getattr(result, "cell_history", None)
    cell_history: np.ndarray | None = None
    if cell_history_raw is not None:
        cell_history_np = np.asarray(cell_history_raw, dtype=np.float64)
        if cell_history_np.size > 0:
            if cell_history_np.shape != (n_frames, 3, 3):
                msg = "cell_history must have shape (n_frames, 3, 3)"
                raise ValueError(msg)
            cell_history = cell_history_np

    static_cell: np.ndarray | None = None
    if cell is not None:
        static_cell = np.asarray(cell.matrix, dtype=np.float64)
    else:
        raw_cell = getattr(result, "cell", None)
        if raw_cell is not None:
            raw_cell_np = np.asarray(raw_cell, dtype=np.float64)
            if raw_cell_np.shape == (3,):
                static_cell = np.diag(raw_cell_np)
            elif raw_cell_np.shape == (3, 3):
                static_cell = raw_cell_np
        elif template_cell is not None:
            static_cell = template_cell

    steps_raw = getattr(result, "sampled_steps", None)
    times_raw = getattr(result, "sampled_time", None)
    steps_np = None if steps_raw is None else np.asarray(steps_raw)
    times_np = None if times_raw is None else np.asarray(times_raw, dtype=np.float64)

    frames: list[Any] = []
    for index in range(n_frames):
        frame = ase.Atoms(
            symbols=list(resolved_symbols),
            positions=positions_all[index],
            masses=resolved_masses,
        )
        if velocities_all is not None:
            frame.set_velocities(velocities_all[index] / ASE_VELOCITY_TO_ANGSTROM_PER_PS)
        frame_cell = cell_history[index] if cell_history is not None else static_cell
        if frame_cell is not None:
            frame.set_cell(frame_cell)
            frame.set_pbc((True, True, True))
        if steps_np is not None and index < len(steps_np):
            frame.info["step"] = int(steps_np[index])
        if times_np is not None and index < len(times_np):
            frame.info["time_ps"] = float(times_np[index])
        frames.append(frame)
    return frames


class MLXCalculator(_ASECalculatorBase):
    """ASE calculator backed by `mlx_atomistic` force terms or periodic DFT.

    Construct instances through `MLXCalculator.from_force_terms` for classical
    molecular mechanics potentials or `MLXCalculator.from_periodic_dft` for
    periodic plane-wave Kohn-Sham DFT. Energies are reported in eV, forces in
    eV/Angstrom, and stresses as 6-component Voigt vectors
    ``(xx, yy, zz, yz, xz, xy)`` in eV/Angstrom^3 using ASE's tension-positive
    convention (``+(1 / V) * dE / d(strain)``).
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        *,
        _mode: Literal["force_terms", "periodic_dft"],
        _config: Mapping[str, Any],
    ) -> None:
        """Initialize the calculator from a validated factory configuration.

        Args:
            _mode: Internal backend selector (``"force_terms"`` or
                ``"periodic_dft"``).
            _config: Internal backend configuration dictionary built by one of
                the classmethod factories.

        Raises:
            ImportError: If optional dependency ``ase`` is not installed.
        """

        _require_ase()
        super().__init__()
        self._mode = _mode
        self._config = dict(_config)
        self._last_scf: PeriodicSCFResult | None = None
        self._last_system_fingerprint: str | None = None
        self._last_cell_matrix: np.ndarray | None = None
        self._warm_start_count = 0
        self._scf_evaluation_count = 0

    @classmethod
    def from_force_terms(
        cls,
        force_terms: ForceTerm | Sequence[ForceTerm],
        *,
        neighbor_manager: NeighborListManager | None = None,
        unit_system: MDUnitSystem | None = None,
        stress_method: Literal["auto", "autograd", "finite_difference"] = "auto",
        finite_difference_strain: float = 1e-4,
    ) -> MLXCalculator:
        """Build an ASE calculator from one or more `mlx_atomistic` force terms.

        Args:
            force_terms: A single `ForceTerm` or non-empty sequence of terms.
                They read positions in the length unit of ``unit_system`` and
                return energies in kJ/mol and forces in kJ/mol per length unit.
                Built-in models set to other units are refused, such as a
                `QCForceTerm` in bohr or hartree. `AceFFForceTerm` returns eV
                unless ``energy_scale`` converts to kJ/mol. The ML/MM terms of
                ``mlx_atomistic.mlmm`` are refused if their ``units`` name another
                length unit. Units of other adapters, subclasses and custom terms
                are not checked, except for a ``length_unit`` of ``"angstrom"``.
            neighbor_manager: Optional `NeighborListManager` reused when the
                ASE cell matches the manager's cell.
            unit_system: Physical `MDUnitSystem` describing the force terms.
                Defaults to `PRODUCTION_MD_UNITS` (Angstrom and kJ/mol).
            stress_method: Method used to evaluate periodic Voigt stress.
                ``"auto"`` takes the virial of each term that has
                ``energy_forces_virial``, such as `PETForceTerm`. All other terms
                use ``"autograd"`` with a central-difference fallback for
                non-differentiable custom kernels. ``"autograd"`` differentiates
                with MLX through strained positions and `Cell`, and
                ``"finite_difference"`` evaluates central cell strains.
            finite_difference_strain: Dimensionless central-difference strain
                step used when ``stress_method`` falls back to finite
                differences.

        Returns:
            A configured `MLXCalculator`. Its energy is the sum of the term
            energies. Some ML terms leave out constant reference energies
            there, see for example `PETForceTerm`.

        Raises:
            ImportError: If optional dependency ``ase`` is not installed.
            ValueError: If ``stress_method`` or ``finite_difference_strain`` is
                invalid, if a term needs another length unit than
                ``unit_system`` has, if a built-in model returns energies in
                another unit than kJ/mol, or if ``neighbor_manager`` does not
                cover the cutoff of every term.
        """

        # This import loads the MD runtime, which the other ASE functions do not need.
        from mlx_atomistic._session.model_contracts import require_model_units

        _require_ase()
        terms = _as_force_terms(force_terms)
        resolved_units = PRODUCTION_MD_UNITS if unit_system is None else unit_system
        resolved_units.validate()
        needs_angstrom = any(getattr(term, "length_unit", None) == "angstrom" for term in terms)
        if needs_angstrom and resolved_units.coordinate_scale_to_angstrom != 1.0:
            msg = f"a force term needs angstrom, not {resolved_units.coordinates} as in unit_system"
            raise ValueError(msg)
        require_model_units(terms, resolved_units)
        if stress_method not in {"auto", "autograd", "finite_difference"}:
            msg = "stress_method must be 'auto', 'autograd', or 'finite_difference'"
            raise ValueError(msg)
        if not np.isfinite(finite_difference_strain) or not 0.0 < finite_difference_strain < 0.1:
            msg = "finite_difference_strain must be finite and lie in (0, 0.1)"
            raise ValueError(msg)
        if neighbor_manager is not None:
            # A different ASE cell falls back to all pairs, so only the radius is fixed here.
            _validate_neighbor_coverage(
                terms, cell=neighbor_manager.cell, neighbor_manager=neighbor_manager
            )
        return cls(
            _mode="force_terms",
            _config={
                "force_terms": terms,
                "neighbor_manager": neighbor_manager,
                "unit_system": resolved_units,
                "stress_method": stress_method,
                "finite_difference_strain": float(finite_difference_strain),
            },
        )

    @classmethod
    def from_periodic_dft(
        cls,
        *,
        pseudopotentials: (
            Mapping[str, PseudopotentialData]
            | PseudopotentialData
            | Sequence[PseudopotentialData]
        ),
        grid_shape: tuple[int, int, int] | Sequence[int],
        cutoff_hartree: float,
        scf_config: PeriodicSCFConfig | None = None,
        kpoints: KPointMesh | Sequence[int] | None = None,
        xc: ExchangeCorrelationFunctional | None = None,
        n_bands: int | None = None,
        electron_count: float | None = None,
        stress_backend: Literal["analytic", "finite_difference"] = "analytic",
        stress_config: PeriodicStressConfig | None = None,
        warm_start: bool = True,
    ) -> MLXCalculator:
        """Build an ASE calculator backed by periodic plane-wave Kohn-Sham DFT.

        Consecutive geometry steps reuse the previous converged real-space
        density when the grid shape and electron count match, and also reuse
        orbital continuation coefficients when the periodic cell is unchanged
        and the run is spin-unpolarized.

        Args:
            pseudopotentials: Element-symbol mapping, shared
                `PseudopotentialData`, or ordered per-ion sequence.
            grid_shape: Real-space FFT grid dimensions ``(nx, ny, nz)``.
            cutoff_hartree: Plane-wave kinetic energy cutoff in Hartree.
            scf_config: Optional `PeriodicSCFConfig` controlling SCF
                convergence, mixing, smearing, and spin.
            kpoints: Optional `KPointMesh` or 3-integer Gamma-centered mesh
                dimensions. Defaults to Gamma-only sampling.
            xc: Optional `ExchangeCorrelationFunctional`. Defaults to
                production PBE.
            n_bands: Optional explicit band count passed to `run_periodic_scf`.
            electron_count: Optional total valence electron count overriding
                neutral pseudopotential charge sums.
            stress_backend: Stress evaluation route, ``"analytic"`` (default)
                or ``"finite_difference"``.
            stress_config: Optional `PeriodicStressConfig` for stress
                evaluation.
            warm_start: Whether to warm-start subsequent SCF calls from the
                previous converged density. Defaults to ``True``.

        Returns:
            A configured `MLXCalculator`.

        Raises:
            ImportError: If optional dependency ``ase`` is not installed.
            ValueError: If ``cutoff_hartree`` or ``stress_backend`` is invalid.
        """

        _require_ase()
        if (
            isinstance(cutoff_hartree, (bool, np.bool_))
            or not np.isfinite(float(cutoff_hartree))
            or float(cutoff_hartree) <= 0.0
        ):
            msg = "cutoff_hartree must be finite and positive"
            raise ValueError(msg)
        if stress_backend not in {"analytic", "finite_difference"}:
            msg = "stress_backend must be 'analytic' or 'finite_difference'"
            raise ValueError(msg)
        mesh = _resolve_kpoints(kpoints)
        resolved_scf = PeriodicSCFConfig() if scf_config is None else scf_config
        resolved_stress = (
            PeriodicStressConfig(mode="symmetric") if stress_config is None else stress_config
        )
        return cls(
            _mode="periodic_dft",
            _config={
                "pseudopotentials": pseudopotentials,
                "grid_shape": tuple(int(dim) for dim in grid_shape),
                "cutoff_hartree": float(cutoff_hartree),
                "scf_config": resolved_scf,
                "kpoint_mesh": mesh,
                "xc": xc,
                "n_bands": n_bands,
                "electron_count": electron_count,
                "stress_backend": stress_backend,
                "stress_config": resolved_stress,
                "warm_start": bool(warm_start),
            },
        )

    @property
    def last_scf_result(self) -> PeriodicSCFResult | None:
        """Most recent converged `PeriodicSCFResult` from periodic DFT mode."""

        return self._last_scf

    @property
    def warm_start_count(self) -> int:
        """Number of periodic DFT calls seeded from a prior converged density."""

        return self._warm_start_count

    @property
    def scf_evaluation_count(self) -> int:
        """Total number of `run_periodic_scf` calls executed by this calculator."""

        return self._scf_evaluation_count

    def reset_warm_start(self) -> None:
        """Clear cached SCF state used for warm-starting subsequent steps."""

        self._last_scf = None
        self._last_system_fingerprint = None
        self._last_cell_matrix = None

    def calculate(
        self,
        atoms: Any = None,
        properties: Sequence[str] | None = None,
        system_changes: Sequence[str] = _ASE_ALL_CHANGES,
    ) -> None:
        """Compute requested properties and populate ``self.results``.

        Args:
            atoms: ASE ``Atoms`` instance to evaluate. Defaults to ``self.atoms``.
            properties: Sequence of requested ASE property names from
                ``implemented_properties``.
            system_changes: Sequence of ASE change flags since the prior call.

        Raises:
            PropertyNotImplementedError: If an unsupported property or system
                configuration is requested.
            RuntimeError: If periodic SCF fails to converge.
        """

        requested = list(self.implemented_properties if properties is None else properties)
        super().calculate(atoms, requested, list(system_changes))
        if system_changes:
            self.results = {}
        if self._mode == "force_terms":
            self._calculate_force_terms(self.atoms, requested)
        else:
            self._calculate_periodic_dft(self.atoms, requested)

    def _neighbor_pairs(
        self,
        positions_md: mx.array,
        cell_md: Cell | None,
    ) -> object | None:
        manager: NeighborListManager | None = self._config["neighbor_manager"]
        if manager is None:
            return None
        manager_cell = getattr(manager, "cell", None)
        if manager_cell is None and cell_md is None:
            return manager.update(positions_md).force_candidates(prefer_tiles=False)
        if (
            manager_cell is not None
            and cell_md is not None
            # A nearby cell can move a boundary pair out of the list, so match exactly.
            and np.array_equal(np.asarray(manager_cell.matrix), np.asarray(cell_md.matrix))
        ):
            return manager.update(positions_md).force_candidates(prefer_tiles=False)
        return None

    def _force_terms_stress_autograd(
        self,
        positions_md: mx.array,
        cell_md: Cell,
        terms: tuple[ForceTerm, ...],
        pairs: object | None,
    ) -> np.ndarray:
        zero_strain = mx.zeros((3, 3), dtype=positions_md.dtype)

        def strained_energy(strain: mx.array) -> mx.array:
            deformation = mx.eye(3, dtype=positions_md.dtype) + strain
            strained_positions = _matmul_3x3(positions_md, deformation)
            strained_cell = Cell(_matmul_3x3(cell_md.matrix, deformation))
            energy_val, _ = _energy_forces_from_terms(
                strained_positions,
                terms,
                cell=strained_cell,
                pairs=pairs,
            )
            return energy_val

        grad_strain = mx.grad(strained_energy)(zero_strain)
        mx.eval(grad_strain)
        grad_np = np.asarray(grad_strain, dtype=np.float64)
        if not np.isfinite(grad_np).all():
            msg = "autograd stress produced non-finite values"
            raise ValueError(msg)
        volume_md = float(np.asarray(cell_md.volume, dtype=np.float64))
        return _symmetric_tensor_to_voigt(grad_np / volume_md)

    def _force_terms_stress_fd(
        self,
        positions_md: mx.array,
        cell_md: Cell,
        terms: tuple[ForceTerm, ...],
        eps: float,
    ) -> np.ndarray:
        base_pos = np.asarray(positions_md, dtype=np.float64)
        base_cell = np.asarray(cell_md.matrix, dtype=np.float64)
        volume_md = float(np.linalg.det(base_cell))
        voigt = np.zeros(6, dtype=np.float64)
        for index, basis in enumerate(_VOIGT_STRAIN_BASES):
            plus_def = np.eye(3, dtype=np.float64) + eps * basis
            minus_def = np.eye(3, dtype=np.float64) - eps * basis
            plus_e, _ = _energy_forces_from_terms(
                as_mx_array((base_pos @ plus_def).astype(np.float32)),
                terms,
                cell=Cell(base_cell @ plus_def),
                pairs=None,
            )
            minus_e, _ = _energy_forces_from_terms(
                as_mx_array((base_pos @ minus_def).astype(np.float32)),
                terms,
                cell=Cell(base_cell @ minus_def),
                pairs=None,
            )
            mx.eval(plus_e, minus_e)
            voigt[index] = (
                float(np.asarray(plus_e)) - float(np.asarray(minus_e))
            ) / (2.0 * eps * volume_md)
        return voigt

    def _calculate_force_terms(self, ase_atoms: Any, properties: list[str]) -> None:
        terms: tuple[ForceTerm, ...] = self._config["force_terms"]
        unit_system: MDUnitSystem = self._config["unit_system"]
        length_to_ang = unit_system.coordinate_scale_to_angstrom
        ang_to_md = 1.0 / length_to_ang
        energy_to_ev = KJ_PER_MOL_TO_EV
        force_to_ev_ang = KJ_PER_MOL_TO_EV / length_to_ang
        stress_to_ev_ang3 = KJ_PER_MOL_TO_EV / (length_to_ang**3)

        positions_ang = np.asarray(ase_atoms.get_positions(), dtype=np.float64)
        positions_md = as_mx_array((positions_ang * ang_to_md).astype(np.float32))
        cell_ang = cell_from_ase(ase_atoms)
        cell_md = (
            None
            if cell_ang is None
            # Convert before rounding to float32, as a cell built in these units does.
            else Cell(np.asarray(ase_atoms.cell.array, dtype=np.float64) * ang_to_md)
        )
        pairs = self._neighbor_pairs(positions_md, cell_md)
        for term in terms:
            numbers = getattr(term, "atomic_numbers", None)
            if numbers is not None and not np.array_equal(numbers, ase_atoms.numbers):
                msg = "the atomic numbers of a force term do not match the ASE atoms"
                raise ValueError(msg)

        method = self._config["stress_method"]
        # `analytic_virial_tensor` is not enough here, because most terms return only the
        # diagonal of that tensor and would lose the shear stress without an error.
        whole, other = [], []
        for term in terms:
            complete = callable(getattr(term, "energy_forces_virial", None))
            use_virial = complete and method == "auto" and "stress" in properties
            (whole if use_virial and cell_md is not None else other).append(term)
        results = [term.energy_forces_virial(positions_md, cell_md, pairs) for term in whole]
        if other:
            results.append(
                _energy_forces_from_terms(positions_md, tuple(other), cell=cell_md, pairs=pairs)
            )
        energy_md = sum((result[0] for result in results[1:]), start=results[0][0])
        forces_md = sum((result[1] for result in results[1:]), start=results[0][1])
        mx.eval(energy_md, forces_md)
        energy_ev = float(np.asarray(energy_md)) * energy_to_ev
        self.results["energy"] = energy_ev
        self.results["free_energy"] = energy_ev
        self.results["forces"] = np.asarray(forces_md, dtype=np.float64) * force_to_ev_ang

        if "stress" in properties:
            if cell_md is None:
                msg = "stress requires 3D periodic boundary conditions"
                raise _ASEPropertyNotImplementedError(msg)
            stress_md = np.zeros(6, dtype=np.float64)
            volume_md = abs(np.linalg.det(np.asarray(cell_md.matrix, dtype=np.float64)))
            for _, _, virial in results[: len(whole)]:
                # The virial is the negative strain derivative of the energy.
                strain_derivative = -np.asarray(virial, dtype=np.float64)
                stress_md += _symmetric_tensor_to_voigt(strain_derivative / volume_md)
            if other:
                stress_md += self._other_terms_stress(positions_md, cell_md, tuple(other), pairs)
            self.results["stress"] = stress_md * stress_to_ev_ang3

    def _other_terms_stress(
        self,
        positions_md: mx.array,
        cell_md: Cell,
        terms: tuple[ForceTerm, ...],
        pairs: object | None,
    ) -> np.ndarray:
        """Return the stress of the terms that do not supply a complete virial."""

        eps = self._config["finite_difference_strain"]
        if self._config["stress_method"] != "finite_difference":
            try:
                return self._force_terms_stress_autograd(positions_md, cell_md, terms, pairs)
            except (RuntimeError, ValueError, TypeError):
                if self._config["stress_method"] == "autograd":
                    raise
        return self._force_terms_stress_fd(positions_md, cell_md, terms, eps)

    def _calculate_periodic_dft(self, ase_atoms: Any, properties: list[str]) -> None:
        if not all(bool(flag) for flag in ase_atoms.pbc):
            msg = "Periodic DFT requires 3D periodic boundary conditions"
            raise _ASEPropertyNotImplementedError(msg)
        system = periodic_dft_system_from_ase(
            ase_atoms,
            pseudopotentials=self._config["pseudopotentials"],
            grid_shape=self._config["grid_shape"],
            cutoff_hartree=self._config["cutoff_hartree"],
            electron_count=self._config["electron_count"],
        )
        scf_config: PeriodicSCFConfig = self._config["scf_config"]
        kpoint_mesh: KPointMesh = self._config["kpoint_mesh"]
        cutoff_hartree: float = self._config["cutoff_hartree"]
        n_bands: int | None = self._config["n_bands"]
        xc: ExchangeCorrelationFunctional | None = self._config["xc"]

        if (
            self._last_scf is not None
            and self._last_system_fingerprint == system.fingerprint
        ):
            scf_result = self._last_scf
        else:
            initial_density = None
            initial_coefficients = None
            current_cell = np.asarray(system.grid.cell.matrix, dtype=np.float64)
            if (
                self._config["warm_start"]
                and self._last_scf is not None
                and self._last_scf.density.shape == system.grid.shape
                and np.isclose(
                    self._last_scf.electron_count,
                    system.electron_count,
                    rtol=0.0,
                    atol=1e-4,
                )
            ):
                initial_density = self._last_scf.density
                self._warm_start_count += 1
                if (
                    not self._last_scf.spin_channels
                    and self._last_cell_matrix is not None
                    and np.allclose(self._last_cell_matrix, current_cell, atol=1e-6)
                ):
                    initial_coefficients = self._last_scf.continuation_coefficients

            _validate_periodic_upf_nlcc_execution(
                system.pseudopotentials,
                spin=scf_config.spin,
                smearing=scf_config.smearing,
                xc_functional=xc,
                hpsi_precision=scf_config.hpsi_precision,
                point_group_symmetry_reduced=kpoint_mesh.point_group_symmetry_reduced,
                allow_gpu=True,
            )
            scf_result = run_periodic_scf(
                system,
                cutoff_hartree=cutoff_hartree,
                kpoint_mesh=kpoint_mesh,
                n_bands=n_bands,
                config=scf_config,
                xc_functional=xc,
                initial_density=initial_density,
                initial_coefficients=initial_coefficients,
            )
            self._scf_evaluation_count += 1
            if not scf_result.converged:
                msg = (
                    f"periodic SCF did not converge (status={scf_result.status!r}, "
                    f"iterations={scf_result.iterations})"
                )
                raise RuntimeError(msg)
            self._last_scf = scf_result
            self._last_system_fingerprint = system.fingerprint
            self._last_cell_matrix = current_cell

        free_energy_ha = float(scf_result.total_energy)
        internal_energy_ha = (
            free_energy_ha
            if scf_result.internal_energy is None
            else float(scf_result.internal_energy)
        )
        self.results["energy"] = internal_energy_ha * HARTREE_TO_EV
        self.results["free_energy"] = free_energy_ha * HARTREE_TO_EV

        if "forces" in properties and "forces" not in self.results:
            force_result = periodic_scf_forces(system, scf_result)
            self.results["forces"] = (
                np.asarray(force_result.forces, dtype=np.float64)
                * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
            )

        if "stress" in properties and "stress" not in self.results:
            if scf_result.spin_channels or scf_config.spin is not None:
                msg = "Periodic DFT stress does not support collinear spin calculations"
                raise _ASEPropertyNotImplementedError(msg)
            if any(
                pseudo.format != PseudopotentialFormat.GTH
                for pseudo in system.pseudopotentials
            ):
                msg = "Periodic DFT stress currently requires GTH pseudopotentials"
                raise _ASEPropertyNotImplementedError(msg)
            stress_backend = self._config["stress_backend"]
            stress_config: PeriodicStressConfig = self._config["stress_config"]
            if stress_backend == "analytic":
                stress_result = periodic_analytic_stress(
                    system,
                    cutoff_hartree=cutoff_hartree,
                    kpoint_mesh=kpoint_mesh,
                    n_bands=n_bands,
                    config=stress_config,
                    scf_config=scf_config,
                    xc_functional=xc,
                    base_result=scf_result,
                )
            else:
                stress_result = periodic_finite_difference_stress(
                    system,
                    cutoff_hartree=cutoff_hartree,
                    kpoint_mesh=kpoint_mesh,
                    n_bands=n_bands,
                    config=stress_config,
                    scf_config=scf_config,
                    xc_functional=xc,
                    base_result=scf_result,
                )
            # PeriodicStressResult.stress is compression-positive (-(1/V) dE/de).
            # ASE expects tension-positive (+(1/V) dE/de) in 6-component Voigt order.
            tension_ev_ang3 = (
                -np.asarray(stress_result.stress, dtype=np.float64)
                * HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3
            )
            self.results["stress"] = _symmetric_tensor_to_voigt(tension_ev_ang3)


def _supercell_to_ase(supercell: Any) -> Any:
    ase = _require_ase()
    if isinstance(supercell, ase.Atoms):
        return supercell.copy()

    cell_attr = getattr(supercell, "cell", None)
    if cell_attr is None and callable(getattr(supercell, "get_cell", None)):
        cell_attr = supercell.get_cell()
    if cell_attr is None:
        msg = "supercell object must provide .cell or .get_cell()"
        raise TypeError(msg)
    cell = np.asarray(cell_attr, dtype=np.float64)

    positions_attr = getattr(supercell, "positions", None)
    if positions_attr is None and callable(getattr(supercell, "get_positions", None)):
        positions_attr = supercell.get_positions()
    if positions_attr is not None:
        positions = np.asarray(positions_attr, dtype=np.float64)
    else:
        scaled_attr = getattr(supercell, "scaled_positions", None)
        if scaled_attr is None and callable(getattr(supercell, "get_scaled_positions", None)):
            scaled_attr = supercell.get_scaled_positions()
        if scaled_attr is None:
            msg = "supercell object must provide positions or scaled_positions"
            raise TypeError(msg)
        positions = np.asarray(scaled_attr, dtype=np.float64) @ cell

    symbols_attr = getattr(supercell, "symbols", None)
    if symbols_attr is None and callable(getattr(supercell, "get_chemical_symbols", None)):
        symbols_attr = supercell.get_chemical_symbols()
    numbers_attr = getattr(supercell, "numbers", None)
    if numbers_attr is None and callable(getattr(supercell, "get_atomic_numbers", None)):
        numbers_attr = supercell.get_atomic_numbers()
    masses_attr = getattr(supercell, "masses", None)
    if masses_attr is None and callable(getattr(supercell, "get_masses", None)):
        masses_attr = supercell.get_masses()

    kwargs: dict[str, Any] = {
        "positions": positions,
        "cell": cell,
        "pbc": (True, True, True),
    }
    if symbols_attr is not None:
        kwargs["symbols"] = list(symbols_attr)
    elif numbers_attr is not None:
        kwargs["numbers"] = np.asarray(numbers_attr, dtype=np.int64)
    else:
        msg = "supercell object must provide symbols or numbers"
        raise TypeError(msg)
    if masses_attr is not None:
        kwargs["masses"] = np.asarray(masses_attr, dtype=np.float64)
    return ase.Atoms(**kwargs)


def _resolve_calculator(
    calculator_factory_or_calc: Any | Callable[..., Any],
    ase_atoms: Any,
) -> Any:
    if not callable(calculator_factory_or_calc):
        return calculator_factory_or_calc
    sig = inspect.signature(calculator_factory_or_calc)
    positional = [
        param
        for param in sig.parameters.values()
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
    ]
    if not positional:
        return calculator_factory_or_calc()
    return calculator_factory_or_calc(ase_atoms)


def evaluate_phonopy_supercells(
    supercells: Sequence[Any],
    calculator_factory_or_calc: Any | Callable[..., Any],
) -> list[np.ndarray]:
    """Evaluate Cartesian forces on displaced supercells for Phonopy workflows.

    Accepts Phonopy ``PhonopyAtoms`` objects (duck-typed through ``cell``,
    ``positions`` or ``scaled_positions``, and ``symbols`` or ``numbers``) as
    well as ``ase.Atoms`` supercells. Returns one ``(n_atoms, 3)`` array in
    eV/Angstrom per supercell, ready for ``phonopy.forces = forces``.

    Args:
        supercells: Sequence of displaced supercell structures.
        calculator_factory_or_calc: Either an ASE calculator instance (such as
            `MLXCalculator`, reused across supercells for warm starts) or a
            callable returning a calculator per supercell.

    Returns:
        List of ``(n_atoms, 3)`` ``float64`` force arrays in eV/Angstrom.

    Raises:
        ImportError: If optional dependency ``ase`` is not installed.
        TypeError: If any supercell lacks required lattice, coordinate, or
            species attributes.
    """

    _require_ase()
    force_sets: list[np.ndarray] = []
    for supercell in supercells:
        atoms = _supercell_to_ase(supercell)
        calc = _resolve_calculator(calculator_factory_or_calc, atoms)
        atoms.calc = calc
        force_sets.append(np.asarray(atoms.get_forces(), dtype=np.float64))
    return force_sets


__all__ = [
    "ANGSTROM_TO_BOHR",
    "ASE_VELOCITY_TO_ANGSTROM_PER_PS",
    "BOHR_TO_ANGSTROM",
    "EV_TO_KJ_PER_MOL",
    "HARTREE_PER_BOHR3_TO_EV_PER_ANGSTROM3",
    "HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM",
    "HARTREE_TO_EV",
    "HARTREE_TO_KJ_PER_MOL",
    "KJ_PER_MOL_TO_EV",
    "MLXCalculator",
    "atoms_from_ase",
    "atoms_to_ase",
    "cell_from_ase",
    "charges_from_ase",
    "evaluate_phonopy_supercells",
    "periodic_dft_system_from_ase",
    "trajectory_record_to_ase",
]
