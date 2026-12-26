"""Boys-Bernardi counterpoise interaction energy for two closed-shell fragments.

The fragments of a dimer borrow basis functions from each other, which lowers the dimer
energy in a finite basis. Counterpoise (Boys and Bernardi, Mol. Phys. 1970, 19, 553)
evaluates each fragment in the basis of the whole dimer, so most of this artificial binding
cancels from the difference.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace

import numpy as np

from mlx_atomistic.qc._gto_kernels import compute_nuclear_matrix
from mlx_atomistic.qc._ks_identity import KSModel
from mlx_atomistic.qc._validation import (
    compute_core_hamiltonian_fingerprint,
    compute_geometry_fingerprint,
)
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _check_matrix_finite_and_symmetric,
    _symmetrize_matrix,
    build_ri_integrals,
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
from mlx_atomistic.qc.mol_xc import FunctionalSpec, resolve_functional
from mlx_atomistic.qc.molecule import MolecularSystem

__all__ = ["CounterpoiseResult", "compute_counterpoise_interaction"]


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

    @property
    def interaction_energy(self) -> float:
        """Return ``E(AB) - E(A) - E(B)`` in Hartree. A negative value means binding."""

        return self.dimer_energy - self.fragment_a_energy - self.fragment_b_energy


def compute_counterpoise_interaction(
    fragment_a: MolecularSystem,
    fragment_b: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    config: RKSConfig | None = None,
) -> CounterpoiseResult:
    """Compute the counterpoise-corrected interaction energy of two fixed fragments.

    Runs three float64 CPU density-fitted RKS calculations: the dimer, then each fragment.
    All three use the orbital basis, auxiliary basis and grid of the dimer, and share one
    set of three-center integrals. In a fragment calculation, the atoms of the other
    fragment contribute basis functions and grid points, but no nuclei or electrons.

    The energy leaves out the relaxation of the fragments and any dispersion correction.
    Add a dispersion correction from the real dimer and the real fragments. Counterpoise
    does not remove the remaining basis or grid error. Each energy belongs to a converged
    state that was not tested for stability.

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

    Returns:
        The three energies, their signed difference and the identity of the model.

    Raises:
        ValueError: If a fragment is open-shell, the functional is range-separated, an
            accelerator backend is requested, the basis or grid does not fit the dimer,
            or an SCF calculation does not converge.
        MemoryError: If the calculation does not fit the shared memory budget.
    """

    for name, fragment in (("fragment_a", fragment_a), ("fragment_b", fragment_b)):
        if not isinstance(fragment, MolecularSystem):
            msg = f"{name} must be a MolecularSystem, got {type(fragment).__name__}"
            raise ValueError(msg)
        if fragment.spin != 0:
            msg = f"{name} must be closed-shell with spin == 0, got spin={fragment.spin}"
            raise ValueError(msg)

    cfg = RKSConfig() if config is None else config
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
    cfg = replace(cfg, backend="cpu")

    dimer = MolecularSystem(
        symbols=fragment_a.symbols + fragment_b.symbols,
        atomic_numbers=fragment_a.atomic_numbers + fragment_b.atomic_numbers,
        positions_bohr=np.vstack([fragment_a.positions_bohr, fragment_b.positions_bohr]),
        charge=fragment_a.charge + fragment_b.charge,
    )
    orbital_basis, scf_aux_basis = _resolve_bases_for_driver(dimer, basis, aux_basis, None)
    if grid is None:
        grid = build_molecular_grid(dimer, level=cfg.grid_level)
    elif isinstance(grid, MolecularGrid):
        _validate_grid_geometry(grid, dimer)
    else:
        msg = f"grid must be a MolecularGrid or None, got {type(grid).__name__}"
        raise ValueError(msg)

    def solve(integrals: RIIntegrals, label: str) -> RKSResult:
        result = run_rks(integrals, orbital_basis, grid, functional=spec, config=cfg)
        if not result.converged:
            msg = (
                f"counterpoise SCF for {label} did not converge in {cfg.max_iterations} "
                "iterations, so no interaction energy is available"
            )
            raise ValueError(msg)
        return result

    integrals = build_ri_integrals(
        dimer, orbital_basis, aux_basis=scf_aux_basis, eri_precision="fp64", eri_backend="cpu"
    )
    dimer_result = solve(integrals, "the dimer")
    energy_a, energy_b = (
        solve(_fragment_integrals(integrals, fragment, orbital_basis), label).total_energy
        for fragment, label in ((fragment_a, "fragment A"), (fragment_b, "fragment B"))
    )
    return CounterpoiseResult(
        dimer_energy=dimer_result.total_energy,
        fragment_a_energy=energy_a,
        fragment_b_energy=energy_b,
        fragment_atom_counts=(fragment_a.n_atoms, fragment_b.n_atoms),
        fragment_charges=(fragment_a.charge, fragment_b.charge),
        geometry_fingerprint=compute_geometry_fingerprint(dimer),
        basis_name=orbital_basis.name,
        basis_fingerprint=integrals.basis_fingerprint,
        aux_basis_name=scf_aux_basis.name,
        aux_basis_fingerprint=integrals.aux_basis_fingerprint,
        ks_model=dimer_result.ks_model.without_grid(),
    )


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
