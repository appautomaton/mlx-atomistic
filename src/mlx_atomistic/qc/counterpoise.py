"""Boys-Bernardi counterpoise energies and gradients of two closed-shell fragments.

The fragments of a dimer borrow basis functions from each other, which lowers the dimer
energy in a finite basis. Counterpoise (Boys and Bernardi, Mol. Phys. 1970, 19, 553)
evaluates each fragment in the basis of the whole dimer, so most of this artificial binding
cancels from the difference. A two-body D3(BJ) dispersion correction can be requested. It
depends only on real atoms and has no counterpoise term.

The gradient is a separate call. Every site of the dimer has a derivative in all three
energies, because the borrowed functions and the grid move with their atoms. The total
gradient also includes the derivatives of the fragments in their own bases.
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.qc._gto_kernels import (
    compute_eri_2c_matrix,
    compute_kinetic_matrix,
    compute_nuclear_matrix,
    compute_overlap_matrix,
)
from mlx_atomistic.qc._ks_identity import KSModel
from mlx_atomistic.qc._validation import (
    compute_core_hamiltonian_fingerprint,
    compute_geometry_fingerprint,
)
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.dispersion import (
    D3BJParams,
    D3DispersionResult,
    compute_d3bj_dispersion,
    resolve_d3bj_params,
)
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _check_matrix_finite_and_symmetric,
    _symmetrize_matrix,
    build_ri_integrals,
    compute_eri_3c,
)
from mlx_atomistic.qc.mol_grids import (
    MolecularGrid,
    _validate_grid_geometry,
    build_molecular_grid,
)
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    RKSResult,
    _resolve_bases_for_driver,
    run_rks,
)
from mlx_atomistic.qc.mol_xc import (
    _DEFAULT_DENSITY_FLOOR,
    FunctionalSpec,
    resolve_functional,
)
from mlx_atomistic.qc.molecule import MolecularSystem

if TYPE_CHECKING:
    # Energies never load the gradient driver.
    from mlx_atomistic.qc.mol_ks_grad import _RIGradientModel

__all__ = [
    "CounterpoiseGradientResult",
    "CounterpoiseResult",
    "CounterpoiseTotalGradientResult",
    "compute_counterpoise_gradient",
    "compute_counterpoise_interaction",
    "compute_counterpoise_total_gradient",
]

# Functionals without range separation for which `resolve_d3bj_params` has damping parameters.
_D3BJ_FUNCTIONALS = ("pbe", "blyp", "pbe0", "b3lyp")
# Allowance for the C6 table and the D3 pair arrays, which have a fixed tile size.
_D3BJ_TILE_BYTES = 32 << 20
# Eigenvalues of the auxiliary metric below this are dropped, as in `build_ri_integrals`.
_METRIC_LINDEP = 1e-12


@dataclass(frozen=True)
class CounterpoiseResult:
    """Energies of a dimer and its fragments in one shared basis and grid.

    Energies are in Hartree. The result keeps no orbitals or densities, because those of a
    fragment belong to a basis with functions on atoms that the fragment does not have.

    Attributes:
        dimer_energy: Total energy of both fragments together.
        fragment_a_energy: Total energy of fragment A in the dimer basis.
        fragment_b_energy: Total energy of fragment B in the dimer basis.
        fragment_atom_counts: Number of atoms in fragments A and B.
        fragment_charges: Net charges of fragments A and B.
        geometry_fingerprint: SHA-256 digest of the elements and positions of the dimer,
            with the atoms of fragment A first.
        basis_name: Name of the shared orbital basis.
        basis_fingerprint: SHA-256 digest of the shared orbital basis.
        aux_basis_name: Name of the shared auxiliary basis.
        aux_basis_fingerprint: SHA-256 digest of the shared auxiliary basis.
        ks_model: Functional, density floor and grid identity shared by all three energies.
        dispersion_interaction_energy: D3(BJ) energy of the dimer minus those of the
            fragments, or ``None`` when no dispersion correction was requested.
        dispersion_params: Damping parameters of the dispersion correction, or ``None``.
        dispersion_c6_table_sha256: SHA-256 digest of the tabulated C6 coefficients of the
            dispersion correction, or ``None``.
    """

    dimer_energy: float
    fragment_a_energy: float
    fragment_b_energy: float
    fragment_atom_counts: tuple[int, int]
    fragment_charges: tuple[int, int]
    geometry_fingerprint: str
    basis_name: str
    basis_fingerprint: str
    aux_basis_name: str
    aux_basis_fingerprint: str
    ks_model: KSModel
    dispersion_interaction_energy: float | None = None
    dispersion_params: D3BJParams | None = None
    dispersion_c6_table_sha256: str | None = None

    @property
    def interaction_energy(self) -> float:
        """Return ``E(AB) - E(A) - E(B)`` in Hartree. A negative value means binding.

        This is the electronic part. It never contains the dispersion correction.
        """

        return self.dimer_energy - self.fragment_a_energy - self.fragment_b_energy

    @property
    def dispersion_corrected_interaction_energy(self) -> float | None:
        """Return the electronic plus dispersion interaction in Hartree.

        ``None`` means that no dispersion correction was requested.
        """

        if self.dispersion_interaction_energy is None:
            return None
        return self.interaction_energy + self.dispersion_interaction_energy


@dataclass(frozen=True)
class CounterpoiseGradientResult:
    """Gradient of a counterpoise interaction energy on every site of the dimer.

    All arrays are read-only float64 in Hartree/bohr with one row for each dimer atom. The
    atoms of fragment A come first. In the gradient of a fragment, the rows of the other
    fragment belong to sites with basis functions and grid points but no nuclei.

    Attributes:
        energies: Energies and model identity of the same three calculations.
        dimer_gradient: Gradient of the total energy of the dimer.
        fragment_a_gradient: Gradient of the energy of fragment A in the dimer basis.
        fragment_b_gradient: Gradient of the energy of fragment B in the dimer basis.
        dispersion_interaction_gradient: Gradient of the D3(BJ) interaction, or ``None`` when
            no dispersion correction was requested.
    """

    energies: CounterpoiseResult
    dimer_gradient: np.ndarray
    fragment_a_gradient: np.ndarray
    fragment_b_gradient: np.ndarray
    dispersion_interaction_gradient: np.ndarray | None = None

    def __post_init__(self) -> None:
        from mlx_atomistic.qc.grad import _freeze_grad_array

        has_dispersion = self.dispersion_interaction_gradient is not None
        if has_dispersion != (self.energies.dispersion_interaction_energy is not None):
            raise ValueError("the dispersion energy and its gradient have to come together")
        names = ["dimer_gradient", "fragment_a_gradient", "fragment_b_gradient"]
        if has_dispersion:
            names.append("dispersion_interaction_gradient")
        n_atoms = sum(self.energies.fragment_atom_counts)
        for name in names:
            object.__setattr__(self, name, _freeze_grad_array(getattr(self, name), n_atoms, name))

    def __eq__(self, other: object) -> bool:
        """Compare two results by exact value equality."""

        if not isinstance(other, CounterpoiseGradientResult):
            return NotImplemented
        own, given = self.dispersion_interaction_gradient, other.dispersion_interaction_gradient
        return (
            self.energies == other.energies
            and np.array_equal(self.dimer_gradient, other.dimer_gradient)
            and np.array_equal(self.fragment_a_gradient, other.fragment_a_gradient)
            and np.array_equal(self.fragment_b_gradient, other.fragment_b_gradient)
            and (own is given or (own is not None and np.array_equal(own, given)))
        )

    @property
    def interaction_gradient(self) -> np.ndarray:
        """Return the gradient of ``E(AB) - E(A) - E(B)`` without a dispersion correction."""

        return _read_only(self.dimer_gradient - self.fragment_a_gradient - self.fragment_b_gradient)

    @property
    def dispersion_corrected_interaction_gradient(self) -> np.ndarray | None:
        """Return the electronic plus dispersion gradient.

        ``None`` means that no dispersion correction was requested.
        """

        if self.dispersion_interaction_gradient is None:
            return None
        return _read_only(self.interaction_gradient + self.dispersion_interaction_gradient)

    @property
    def interaction_forces(self) -> np.ndarray:
        """Return the negative of `interaction_gradient`."""

        return _read_only(-self.interaction_gradient)

    @property
    def dispersion_corrected_interaction_forces(self) -> np.ndarray | None:
        """Return the negative of `dispersion_corrected_interaction_gradient`, or ``None``."""

        gradient = self.dispersion_corrected_interaction_gradient
        return None if gradient is None else _read_only(-gradient)


@dataclass(frozen=True)
class CounterpoiseTotalGradientResult:
    """Counterpoise total energy and derivatives at the current fragment geometries.

    Energies are in Hartree. Gradients and forces are read-only float64 arrays in
    Hartree/bohr, with the atoms of A first and then those of B.

    Attributes:
        interaction: Three electronic energies in the shared dimer basis, the basis
            names and the Kohn-Sham model. The grid fingerprint belongs to the dimer.
        own_basis_energies: Energies of A and B in their own bases and grids.
        electronic_gradient: Gradient of the five-energy sum including nuclear
            repulsion, before dispersion.
        dispersion: Two-body D3(BJ) result for the real dimer, or ``None``.
    """

    interaction: CounterpoiseResult
    own_basis_energies: tuple[float, float]
    electronic_gradient: np.ndarray
    dispersion: D3DispersionResult | None = None

    def __post_init__(self) -> None:
        from mlx_atomistic.qc.grad import _freeze_grad_array, _require_finite_real_scalar

        if self.interaction.dispersion_interaction_energy is not None:
            raise ValueError("the shared-basis interaction must exclude dispersion")
        if len(self.own_basis_energies) != 2:
            raise ValueError("own_basis_energies must contain one energy per fragment")
        energies = tuple(
            _require_finite_real_scalar(energy, "own_basis_energies")
            for energy in self.own_basis_energies
        )
        n_atoms = sum(self.interaction.fragment_atom_counts)
        gradient = _freeze_grad_array(self.electronic_gradient, n_atoms, "electronic_gradient")
        if self.dispersion is not None and (
            self.dispersion.gradient is None or self.dispersion.gradient.shape != gradient.shape
        ):
            raise ValueError("dispersion must include a gradient for every dimer atom")
        object.__setattr__(self, "own_basis_energies", energies)
        object.__setattr__(self, "electronic_gradient", gradient)

    def __eq__(self, other: object) -> bool:
        """Compare two results by exact value equality."""

        if not isinstance(other, CounterpoiseTotalGradientResult):
            return NotImplemented
        return (
            self.interaction == other.interaction
            and self.own_basis_energies == other.own_basis_energies
            and np.array_equal(self.electronic_gradient, other.electronic_gradient)
            and self.dispersion == other.dispersion
        )

    @property
    def electronic_energy(self) -> float:
        """Return the five-energy sum before dispersion."""

        return self.interaction.interaction_energy + sum(self.own_basis_energies)

    @property
    def total_energy(self) -> float:
        """Return the counterpoise total energy including any dimer dispersion."""

        if self.dispersion is None:
            return self.electronic_energy
        return self.electronic_energy + self.dispersion.energy

    @property
    def gradient(self) -> np.ndarray:
        """Return the gradient of ``total_energy`` with respect to all nuclear positions."""

        if self.dispersion is None:
            return self.electronic_gradient
        return _read_only(self.electronic_gradient + self.dispersion.gradient)

    @property
    def forces(self) -> np.ndarray:
        """Return the negative of ``gradient``."""

        return _read_only(-self.gradient)


def _read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class _Problem:
    """Checked inputs that the dimer and both fragments share."""

    fragments: tuple[MolecularSystem, MolecularSystem]
    dimer: MolecularSystem
    spec: FunctionalSpec
    config: RKSConfig
    orbital_basis: BasisSet
    aux_basis: BasisSet
    grid: MolecularGrid
    d3bj_params: D3BJParams | None
    dispersion_energy: float | None
    dispersion_gradient: np.ndarray | None
    c6_table_sha256: str | None
    dimer_dispersion: D3DispersionResult | None

    def components(self) -> Iterator[tuple[MolecularSystem, int, str]]:
        """Yield the nuclei, first dimer site and label of the three calculations in order."""

        fragment_a, fragment_b = self.fragments
        yield self.dimer, 0, "the dimer"
        yield fragment_a, 0, "fragment A"
        yield fragment_b, fragment_a.n_atoms, "fragment B"

    def solve(self, integrals: RIIntegrals, nuclei: MolecularSystem, label: str) -> RKSResult:
        """Return the converged state of ``nuclei`` in the shared basis and grid."""

        if nuclei is not self.dimer:
            integrals = _fragment_integrals(integrals, nuclei, self.orbital_basis)
        result = run_rks(
            integrals, self.orbital_basis, self.grid, functional=self.spec, config=self.config
        )
        if not result.converged:
            msg = (
                f"counterpoise SCF for {label} did not converge in {self.config.max_iterations} "
                "iterations, so no interaction energy is available"
            )
            raise ValueError(msg)
        return result

    def collect(
        self, energies: list[float], ks_model: KSModel, integrals: RIIntegrals
    ) -> CounterpoiseResult:
        """Return the three energies with the identity of the shared model."""

        fragment_a, fragment_b = self.fragments
        return CounterpoiseResult(
            *energies,
            fragment_atom_counts=(fragment_a.n_atoms, fragment_b.n_atoms),
            fragment_charges=(fragment_a.charge, fragment_b.charge),
            geometry_fingerprint=compute_geometry_fingerprint(self.dimer),
            basis_name=self.orbital_basis.name,
            basis_fingerprint=integrals.basis_fingerprint,
            aux_basis_name=self.aux_basis.name,
            aux_basis_fingerprint=integrals.aux_basis_fingerprint,
            ks_model=ks_model.without_grid(),
            dispersion_interaction_energy=self.dispersion_energy,
            dispersion_params=self.d3bj_params,
            dispersion_c6_table_sha256=self.c6_table_sha256,
        )


def compute_counterpoise_interaction(
    fragment_a: MolecularSystem,
    fragment_b: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    config: RKSConfig | None = None,
    dispersion: Literal["d3bj"] | None = None,
) -> CounterpoiseResult:
    """Compute the counterpoise-corrected interaction energy of two fixed fragments.

    Runs three float64 CPU density-fitted RKS calculations: the dimer, then each fragment.
    All three use the orbital basis, auxiliary basis and grid of the dimer, and share one
    set of three-center integrals. In a fragment calculation, the atoms of the other
    fragment contribute basis functions and grid points, but no nuclei or electrons.

    With ``dispersion="d3bj"``, the result also holds the two-body D3(BJ) interaction and the
    corrected total. The correction is evaluated for the real dimer and for each real
    fragment, because the fragments change the coordination numbers of each other. The SCF
    calculations do not depend on it, and their energies stay separate in the result.

    The energy leaves out the relaxation of the fragments. Counterpoise does not remove the
    remaining basis or grid error. Each energy belongs to a converged state that was not
    tested for stability.

    Args:
        fragment_a: First closed-shell fragment, with its own charge.
        fragment_b: Second closed-shell fragment, placed in the same coordinate frame.
        basis: Orbital basis name, or a `BasisSet` for the dimer with the atoms of
            ``fragment_a`` first.
        functional: Functional name or `FunctionalSpec` without range separation. Uses
            ``config.functional`` when omitted.
        aux_basis: Auxiliary basis name or dimer `BasisSet`. Defaults to the bundled
            ``jkfit`` pairing for ``basis``.
        grid: Integration grid for the dimer, with the atoms of ``fragment_a`` first. Built
            at ``config.grid_level`` when omitted.
        config: SCF settings. ``backend="auto"`` runs on the CPU here.
        dispersion: ``"d3bj"`` adds the two-body D3(BJ) correction with tabulated C6
            coefficients for H to Kr. The functional has to equal PBE, BLYP, PBE0 or B3LYP
            as defined by `resolve_functional`. Its name alone does not count. ``None``, the
            default, computes no dispersion.

    Returns:
        The three energies, their signed difference and the identity of the model, with the
        dispersion correction when requested.

    Raises:
        ValueError: If a fragment is open-shell, the functional is range-separated, an
            accelerator backend is requested, the basis or grid does not fit the dimer,
            the dispersion correction does not cover the functional or an element, or an
            SCF calculation does not converge.
        MemoryError: If the calculation does not fit the shared memory budget.
    """

    problem = _prepare(
        fragment_a,
        fragment_b,
        basis,
        functional=functional,
        aux_basis=aux_basis,
        grid=grid,
        cfg=RKSConfig() if config is None else config,
        dispersion=dispersion,
        gradient=None,
    )
    integrals = build_ri_integrals(
        problem.dimer,
        problem.orbital_basis,
        aux_basis=problem.aux_basis,
        eri_precision="fp64",
        eri_backend="cpu",
    )
    energies, models = [], []
    for nuclei, _, label in problem.components():
        result = problem.solve(integrals, nuclei, label)
        energies.append(result.total_energy)
        models.append(result.ks_model)
        del result
    return problem.collect(energies, models[0], integrals)


def compute_counterpoise_gradient(
    fragment_a: MolecularSystem,
    fragment_b: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    config: RKSConfig | None = None,
    dispersion: Literal["d3bj"] | None = None,
) -> CounterpoiseGradientResult:
    """Compute the counterpoise interaction energy and its gradient on all atoms.

    Runs the same three calculations as `compute_counterpoise_interaction` and
    differentiates each one analytically. In a fragment calculation, the atoms of the other
    fragment have no nuclei, but their basis functions, their grid points and the grid
    weights still move with them. Leaving out these rows gives a wrong interaction force.

    The result is the derivative of ``E(AB) - E(A) - E(B)`` at the given geometries. It gives
    the forces between fragments of fixed shape. For a flexible complex, use
    `compute_counterpoise_total_gradient` to include each fragment in its own basis.

    Args:
        fragment_a: First closed-shell fragment, with its own charge. A `MolecularSystem`
            has electrons, so a bare proton is no fragment.
        fragment_b: Second closed-shell fragment, placed in the same coordinate frame.
        basis: Orbital basis name, or a `BasisSet` for the dimer with the atoms of
            ``fragment_a`` first.
        functional: Functional name or `FunctionalSpec` without range separation. Uses
            ``config.functional`` when omitted.
        aux_basis: Auxiliary basis name or dimer `BasisSet`. Defaults to the bundled
            ``jkfit`` pairing for ``basis``.
        grid: Atom-centered integration grid for the dimer, with the atoms of ``fragment_a``
            first. It has to record its atoms, as grids of `build_molecular_grid` do. Its
            weights are taken as Becke weights of these atoms. Built at
            ``config.grid_level`` when omitted. Exact exchange alone uses no grid, so
            ``functional="hf"`` also accepts a grid without this record.
        config: SCF settings. An omitted config converges the energy to ``1e-12``, the
            density to ``1e-10`` and the orbital gradient to ``1e-10``. The thresholds of a
            given config are used as they are, and looser ones reduce the accuracy.
        dispersion: ``"d3bj"`` adds the gradient of the two-body D3(BJ) correction, as in
            `compute_counterpoise_interaction`. ``None``, the default, computes none.

    Returns:
        The gradients of the three energies on all dimer atoms and their energies. Their
        signed sum, the corrected sum and the forces are properties.

    Raises:
        ValueError: If a fragment is open-shell, the functional is range-separated, an
            accelerator backend is requested, the basis or grid does not fit the dimer, the
            grid does not record its atoms, the dispersion correction does not cover the
            functional or an element, or an SCF calculation does not converge.
        MemoryError: If the calculation does not fit the shared memory budget.
    """

    problem = _prepare(
        fragment_a,
        fragment_b,
        basis,
        functional=functional,
        aux_basis=aux_basis,
        grid=grid,
        cfg=_gradient_config(config),
        dispersion=dispersion,
        gradient="interaction",
    )
    return _shared_basis_gradient(problem)


def compute_counterpoise_total_gradient(
    fragment_a: MolecularSystem,
    fragment_b: MolecularSystem,
    basis: str,
    *,
    functional: str | FunctionalSpec | None = None,
    aux_basis: str | None = None,
    config: RKSConfig | None = None,
    dispersion: Literal["d3bj"] | None = None,
) -> CounterpoiseTotalGradientResult:
    """Compute the total energy and gradient of a flexible dimer with counterpoise.

    The electronic energy is ``E_AB[AB] - E_A[AB] - E_B[AB] + E_A[A] + E_B[B]``.
    Brackets identify the centers of the orbital basis, auxiliary basis and grid.
    All five calculations use the current nuclear positions. The shared-basis
    derivatives include moving ghost functions and grid weights. A binding energy
    would also require a choice of separated reference states.

    Args:
        fragment_a: First closed-shell fragment, with its own charge.
        fragment_b: Second closed-shell fragment in the same coordinate frame.
        basis: Bundled orbital basis name, used for the dimer and both fragments.
        functional: Functional name or parameters without range separation. Defaults
            to ``config.functional``, or PBE when the config is omitted.
        aux_basis: Bundled auxiliary basis name. Defaults to the paired JK fit.
        config: RKS settings including the grid level for all three atom sets. Runs
            on CPU in float64. Omit for energy, density and orbital gradient
            tolerances of 1e-12, 1e-10 and 1e-10 respectively.
        dispersion: ``"d3bj"`` adds the ordinary two-body D3(BJ) energy and gradient
            of the real dimer once. The default is no dispersion.

    Returns:
        Total energy in Hartree and its gradient and forces in Hartree/bohr,
        with atoms of A followed by atoms of B.

    Raises:
        ValueError: If the model or fragments are unsupported, a basis is not a
            bundled name, or any SCF calculation fails to converge.
        MemoryError: If a calculation exceeds the shared memory budget.
    """

    from mlx_atomistic.qc.mol_ks_grad import run_rks_gradient

    if not isinstance(basis, str) or (aux_basis is not None and not isinstance(aux_basis, str)):
        raise ValueError("counterpoise total gradients require bundled basis and aux_basis names")
    problem = _prepare(
        fragment_a,
        fragment_b,
        basis,
        functional=functional,
        aux_basis=aux_basis,
        grid=None,
        cfg=_gradient_config(config),
        dispersion=dispersion,
        gradient="total",
    )
    interaction = _shared_basis_gradient(problem)
    spec, cfg, d3 = problem.spec, problem.config, problem.dimer_dispersion
    del problem  # Release the dimer grid and bases before building either smaller problem.
    gradient = interaction.interaction_gradient.copy()
    energies = []
    start = 0
    for label, fragment in (("A", fragment_a), ("B", fragment_b)):
        try:
            own = run_rks_gradient(
                fragment,
                basis,
                functional=spec,
                aux_basis=aux_basis,
                rks_config=cfg,
                backend="cpu",
                eri_backend="cpu",
                eri_precision="fp64",
            )
        except ValueError as err:
            raise ValueError(f"fragment {label} in its own basis: {err}") from err
        gradient[start : start + fragment.n_atoms] += own.gradient
        start += fragment.n_atoms
        energies.append(own.total_energy)
        del own
    return CounterpoiseTotalGradientResult(
        interaction.energies, (energies[0], energies[1]), gradient, d3
    )


def _gradient_config(config: RKSConfig | None) -> RKSConfig:
    if config is not None:
        return config
    return RKSConfig(max_iterations=150, energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)


def _shared_basis_gradient(problem: _Problem) -> CounterpoiseGradientResult:
    """Differentiate all three energies in the dimer basis and release the RI factors."""

    integrals, ri = _build_shared_ri(problem)
    energies, gradients, models = [], [], []
    ranks: set[int] = set()
    for nuclei, first_site, label in problem.components():
        # Only the energy, the gradient and the labels of a state outlive its turn.
        result = problem.solve(integrals, nuclei, label)
        ranks.add(result.n_mo)
        if len(ranks) != 1:
            raise ValueError(f"{label} keeps another number of orbitals than the dimer")
        gradients.append(
            _component_gradient(problem.dimer, nuclei, first_site, ri, problem.grid, result)
        )
        energies.append(result.total_energy)
        models.append(result.ks_model)
        del result
    return CounterpoiseGradientResult(
        problem.collect(energies, models[0], integrals), *gradients, problem.dispersion_gradient
    )


def _prepare(
    fragment_a: MolecularSystem,
    fragment_b: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None,
    aux_basis: str | BasisSet | None,
    grid: MolecularGrid | None,
    cfg: RKSConfig,
    dispersion: Literal["d3bj"] | None,
    gradient: Literal["interaction", "total"] | None,
) -> _Problem:
    """Check all inputs, evaluate the dispersion part and build the dimer, bases and grid."""

    for name, fragment in (("fragment_a", fragment_a), ("fragment_b", fragment_b)):
        if not isinstance(fragment, MolecularSystem):
            msg = f"{name} must be a MolecularSystem, got {type(fragment).__name__}"
            raise ValueError(msg)
        if fragment.spin != 0:
            msg = f"{name} must be closed-shell with spin == 0, got spin={fragment.spin}"
            raise ValueError(msg)

    if not isinstance(cfg, RKSConfig):
        msg = f"config must be an RKSConfig instance, got {type(cfg).__name__}"
        raise ValueError(msg)
    if cfg.backend not in ("auto", "cpu") or cfg.grid_backend != "cpu":
        msg = (
            "counterpoise runs only on the CPU in float64, got "
            f"backend={cfg.backend!r} and grid_backend={cfg.grid_backend!r}"
        )
        raise ValueError(msg)
    spec = resolve_functional(cfg.functional if functional is None else functional)
    if spec.lr_exchange_beta != 0.0 or spec.range_sep_omega_bohr_inv != 0.0:
        msg = f"counterpoise does not support the range-separated functional {spec.name!r}"
        raise ValueError(msg)
    if dispersion is None:
        d3bj_params = None
    elif dispersion == "d3bj":
        d3bj_params = _published_d3bj_params(spec)
    else:
        msg = f"dispersion must be 'd3bj' or None, got {dispersion!r}"
        raise ValueError(msg)
    cfg = replace(cfg, backend="cpu")

    with_gradient = gradient is not None
    n_atoms = fragment_a.n_atoms + fragment_b.n_atoms
    workspace = _dimer_workspace_bytes(n_atoms)
    if d3bj_params is not None:
        elements = {*fragment_a.atomic_numbers, *fragment_b.atomic_numbers}
        workspace = _d3bj_workspace_bytes(n_atoms, len(elements), with_gradient)
    _admission.admit(additional_bytes=workspace)
    dimer = MolecularSystem(
        symbols=fragment_a.symbols + fragment_b.symbols,
        atomic_numbers=fragment_a.atomic_numbers + fragment_b.atomic_numbers,
        positions_bohr=np.vstack([fragment_a.positions_bohr, fragment_b.positions_bohr]),
        charge=fragment_a.charge + fragment_b.charge,
    )
    # Dispersion comes first, so an unsupported element stops the calculation early and the
    # pair arrays are gone before the integrals are allocated.
    dispersion_energy = dispersion_gradient = c6_table_sha256 = None
    dimer_dispersion = None
    if d3bj_params is not None:
        if gradient == "total":
            dimer_dispersion = compute_d3bj_dispersion(dimer, params=d3bj_params)
            # The shared-basis interaction stays electronic for the five-energy sum.
            d3bj_params = None
        else:
            dispersion_energy, dispersion_gradient, c6_table_sha256 = _d3bj_interaction(
                dimer, fragment_a, fragment_b, d3bj_params, with_gradient
            )

    orbital_basis, scf_aux_basis = _resolve_bases_for_driver(dimer, basis, aux_basis, None)
    if gradient == "total" and (orbital_basis.role != "orbital" or scf_aux_basis.role == "orbital"):
        raise ValueError("basis must be an orbital basis and aux_basis an auxiliary basis")
    if grid is None:
        grid = build_molecular_grid(dimer, level=cfg.grid_level)
    elif isinstance(grid, MolecularGrid):
        # Any quadrature gives an energy. Its derivative needs the atoms that carry the points.
        _validate_grid_geometry(
            grid, dimer, require_atom_positions=with_gradient and spec.has_dft_xc
        )
    else:
        msg = f"grid must be a MolecularGrid or None, got {type(grid).__name__}"
        raise ValueError(msg)
    return _Problem(
        fragments=(fragment_a, fragment_b),
        dimer=dimer,
        spec=spec,
        config=cfg,
        orbital_basis=orbital_basis,
        aux_basis=scf_aux_basis,
        grid=grid,
        d3bj_params=d3bj_params,
        dispersion_energy=dispersion_energy,
        dispersion_gradient=dispersion_gradient,
        c6_table_sha256=c6_table_sha256,
        dimer_dispersion=dimer_dispersion,
    )


def _published_d3bj_params(spec: FunctionalSpec) -> D3BJParams:
    """Return the damping parameters published for a functional with these weights."""

    for name in _D3BJ_FUNCTIONALS:
        if replace(spec, name=name) == resolve_functional(name):
            return resolve_d3bj_params(name)
    msg = (
        f"no D3(BJ) parameters match the weights of functional {spec.name!r}, "
        f"expected those of one of: {', '.join(_D3BJ_FUNCTIONALS)}"
    )
    raise ValueError(msg)


def _dimer_workspace_bytes(n_atoms: int) -> int:
    """Forecast the peak of building the dimer, from its number of atoms alone."""

    # The dimer lists all atom pairs for its nuclear repulsion, at 88 bytes per pair. Allow
    # 128.
    return 64 * n_atoms**2


def _d3bj_workspace_bytes(n_atoms: int, n_elements: int, with_gradient: bool = False) -> int:
    """Forecast the peak of building the dimer and then evaluating D3, from sizes alone."""

    # Next to its tiles, D3 keeps five coefficients per atom and element, and about 60 more
    # numbers per atom for coordination numbers and reference weights.
    dispersion = _D3BJ_TILE_BYTES + 8 * n_atoms * (5 * n_elements + 64)
    if with_gradient:
        # Derivatives of the same coefficients and weights, and the three gradients.
        dispersion += 8 * n_atoms * (5 * n_elements + 64)
    # The arrays of the dimer are gone when D3 starts.
    return max(_dimer_workspace_bytes(n_atoms), dispersion)


def _d3bj_interaction(
    dimer: MolecularSystem,
    fragment_a: MolecularSystem,
    fragment_b: MolecularSystem,
    params: D3BJParams,
    with_gradient: bool,
) -> tuple[float, np.ndarray | None, str | None]:
    """Return the D3(BJ) interaction in Hartree, its gradient and the digest of its C6 table."""

    whole, part_a, part_b = (
        compute_d3bj_dispersion(system, params=params, compute_gradient=with_gradient)
        for system in (dimer, fragment_a, fragment_b)
    )
    gradient = None
    if with_gradient:
        gradient = whole.gradient - np.vstack([part_a.gradient, part_b.gradient])
    return whole.energy - (part_a.energy + part_b.energy), gradient, whole.c6_table_sha256


def _fragment_integrals(
    dimer: RIIntegrals, fragment: MolecularSystem, basis: BasisSet
) -> RIIntegrals:
    """Give a fragment its own nuclei and electrons in the basis of the dimer.

    ``dimer`` has to be the unchanged vacuum result of `build_ri_integrals` for ``basis``.
    """

    nuclear = compute_nuclear_matrix(fragment.atomic_numbers, fragment.positions_bohr, basis)
    _check_matrix_finite_and_symmetric(nuclear, "nuclear")
    nuclear = _symmetrize_matrix(nuclear)
    nuclear.setflags(write=False)

    # The constructor would copy the three-center factor if it is a view, which happens when
    # redundant auxiliary functions are dropped. Copy only the container, as
    # `RIIntegrals.with_point_charges` does, and replace all that depends on the molecule.
    # The geometry fingerprints stay empty. They bind a molecule to a basis on its own atoms,
    # and this basis also covers the atoms of the other fragment.
    integrals = copy(dimer)
    for name, value in (
        ("nuclear", nuclear),
        ("nuclear_repulsion_energy", fragment.nuclear_repulsion_energy),
        ("n_electrons", fragment.n_electrons),
        ("geometry_fingerprint", None),
        ("geometry_basis_fingerprint", None),
        (
            "core_hamiltonian_fingerprint",
            compute_core_hamiltonian_fingerprint(dimer.overlap, dimer.kinetic, nuclear),
        ),
        ("_vacuum_core_fingerprint", None),
    ):
        object.__setattr__(integrals, name, value)
    return integrals


def _build_shared_ri(problem: _Problem) -> tuple[RIIntegrals, _RIGradientModel]:
    """Build the three-center integrals once, for the energies and for their derivatives.

    The raw integrals are released here unless the metric dropped modes. The derivative of
    that projection needs them.
    """

    from mlx_atomistic.qc.grad import (
        _build_b_from_factor,
        _factorize_metric_2c,
        _make_local_ri_integrals,
    )
    from mlx_atomistic.qc.mol_ks_grad import _RIGradientModel

    dimer, basis, aux_basis = problem.dimer, problem.orbital_basis, problem.aux_basis
    metric_2c = _symmetrize_matrix(compute_eri_2c_matrix(aux_basis))
    metric = _factorize_metric_2c(metric_2c, lindep=_METRIC_LINDEP)
    raw = compute_eri_3c(basis, aux_basis, precision="fp64", backend="cpu")
    metric, b_tensor = _build_b_from_factor(metric_2c, metric, raw, lindep=_METRIC_LINDEP)
    integrals = _make_local_ri_integrals(
        dimer,
        basis,
        aux_basis,
        overlap=compute_overlap_matrix(basis),
        kinetic=compute_kinetic_matrix(basis),
        nuclear=compute_nuclear_matrix(dimer.atomic_numbers, dimer.positions_bohr, basis),
        b_scf=b_tensor,
        nuclear_repulsion_energy=dimer.nuclear_repulsion_energy,
        point_charges=None,
        eri_precision="fp64",
        eri_schwarz_tol=0.0,
    )
    return integrals, _RIGradientModel(
        basis,
        aux_basis,
        integrals.overlap,
        integrals.b_tensor,
        metric,
        eri_3c_raw=raw if metric.has_dropped else None,
    )


def _component_gradient(
    dimer: MolecularSystem,
    nuclei: MolecularSystem,
    first_site: int,
    ri: _RIGradientModel,
    grid: MolecularGrid,
    result: RKSResult,
) -> np.ndarray:
    """Return the electronic plus repulsion gradient of one component on all dimer sites.

    ``nuclei`` is the dimer or one of its fragments, whose atoms start at ``first_site``.
    The other sites are ghosts. They carry basis functions and grid points that move, but
    no charge. ``result`` is the converged state of ``nuclei`` in the shared basis and grid.
    """

    from mlx_atomistic.qc._gto_grad_kernels import nuclear_repulsion_gradient
    from mlx_atomistic.qc.grad import _build_dropped_ao_subspace, _scf_density_bytes
    from mlx_atomistic.qc.mol_ks_grad import (
        _closed_shell_density,
        _contract_closed_shell_gradient,
        _validate_rks_orbitals,
    )

    c_mo, eps_mo, fock = _validate_rks_orbitals(
        result, nuclei.n_electrons, nuclei.nuclear_repulsion_energy, ri.overlap
    )
    dropped = _build_dropped_ao_subspace(ri.overlap, c_mo)
    state = _closed_shell_density(c_mo, eps_mo, result.n_occ, fock, dropped)
    rows = slice(first_site, first_site + nuclei.n_atoms)
    charges = np.zeros(dimer.n_atoms, dtype=np.float64)
    charges[rows] = nuclei.atomic_numbers

    model = result.ks_model
    spec = model.functional
    exchanged = (result.n_occ,) if spec.hf_exchange_alpha != 0.0 else ()
    _admission.admit(additional_bytes=_scf_density_bytes(ri.orb_basis.n_ao, ri.metric, *exchanged))
    parts = _contract_closed_shell_gradient(
        dimer,
        charges,
        ri,
        grid,
        spec,
        state,
        density_floor=_DEFAULT_DENSITY_FLOOR
        if model.density_floor is None
        else model.density_floor,
    )
    gradient = sum(parts)
    gradient[rows] += nuclear_repulsion_gradient(nuclei)
    return gradient
