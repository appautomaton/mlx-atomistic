"""Boys-Bernardi counterpoise interaction energy for two closed-shell fragments.

The fragments of a dimer borrow basis functions from each other, which lowers the dimer
energy in a finite basis. Counterpoise (Boys and Bernardi, Mol. Phys. 1970, 19, 553)
evaluates each fragment in the basis of the whole dimer, so most of this artificial binding
cancels from the difference. A two-body D3(BJ) dispersion correction can be requested. It
depends only on real atoms and has no counterpoise term.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.qc._gto_kernels import compute_nuclear_matrix
from mlx_atomistic.qc._ks_identity import KSModel
from mlx_atomistic.qc._validation import (
    compute_core_hamiltonian_fingerprint,
    compute_geometry_fingerprint,
)
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.dispersion import (
    D3BJParams,
    compute_d3bj_dispersion,
    resolve_d3bj_params,
)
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
from mlx_atomistic.qc.mol_xc import (
    _DEFAULT_DENSITY_FLOOR,
    FunctionalSpec,
    resolve_functional,
)
from mlx_atomistic.qc.molecule import MolecularSystem

if TYPE_CHECKING:
    # Energies never load the gradient driver.
    from mlx_atomistic.qc.mol_ks_grad import _RIGradientModel

__all__ = ["CounterpoiseResult", "compute_counterpoise_interaction"]

# Functionals without range separation for which `resolve_d3bj_params` has damping parameters.
_D3BJ_FUNCTIONALS = ("pbe", "blyp", "pbe0", "b3lyp")
# Allowance for the C6 table and the D3 pair arrays, which have a fixed tile size.
_D3BJ_TILE_BYTES = 32 << 20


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
    if dispersion is None:
        d3bj_params = None
    elif dispersion == "d3bj":
        d3bj_params = _published_d3bj_params(spec)
    else:
        msg = f"dispersion must be 'd3bj' or None, got {dispersion!r}"
        raise ValueError(msg)
    cfg = replace(cfg, backend="cpu")

    if d3bj_params is not None:
        elements = {*fragment_a.atomic_numbers, *fragment_b.atomic_numbers}
        _admission.admit(
            additional_bytes=_d3bj_workspace_bytes(
                fragment_a.n_atoms + fragment_b.n_atoms, len(elements)
            )
        )
    dimer = MolecularSystem(
        symbols=fragment_a.symbols + fragment_b.symbols,
        atomic_numbers=fragment_a.atomic_numbers + fragment_b.atomic_numbers,
        positions_bohr=np.vstack([fragment_a.positions_bohr, fragment_b.positions_bohr]),
        charge=fragment_a.charge + fragment_b.charge,
    )
    # Dispersion comes first, so an unsupported element stops the calculation early and the
    # pair arrays are gone before the integrals are allocated.
    dispersion_energy = c6_table_sha256 = None
    if d3bj_params is not None:
        dispersion_energy, c6_table_sha256 = _d3bj_interaction(
            dimer, fragment_a, fragment_b, d3bj_params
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
        dispersion_interaction_energy=dispersion_energy,
        dispersion_params=d3bj_params,
        dispersion_c6_table_sha256=c6_table_sha256,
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


def _d3bj_workspace_bytes(n_atoms: int, n_elements: int) -> int:
    """Forecast the peak of building the dimer and then evaluating D3, from sizes alone."""

    # The dimer lists all atom pairs for its nuclear repulsion, at 88 bytes per pair. Allow
    # 128. These arrays are gone when D3 starts.
    dimer = 64 * n_atoms**2
    # Next to its tiles, D3 keeps five coefficients per atom and element, and about 60 more
    # numbers per atom for coordination numbers and reference weights.
    dispersion = _D3BJ_TILE_BYTES + 8 * n_atoms * (5 * n_elements + 64)
    return max(dimer, dispersion)


def _d3bj_interaction(
    dimer: MolecularSystem,
    fragment_a: MolecularSystem,
    fragment_b: MolecularSystem,
    params: D3BJParams,
) -> tuple[float, str | None]:
    """Return the D3(BJ) interaction in Hartree and the digest of its C6 table."""

    whole, part_a, part_b = (
        compute_d3bj_dispersion(system, params=params, compute_gradient=False)
        for system in (dimer, fragment_a, fragment_b)
    )
    return whole.energy - (part_a.energy + part_b.energy), whole.c6_table_sha256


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
    _admission.admit(
        additional_bytes=_scf_density_bytes(ri.orb_basis.n_ao, ri.metric, *exchanged)
    )
    parts = _contract_closed_shell_gradient(
        dimer,
        charges,
        ri,
        grid,
        spec,
        state,
        density_floor=_DEFAULT_DENSITY_FLOOR if model.density_floor is None
        else model.density_floor,
    )
    gradient = sum(parts)
    gradient[rows] += nuclear_repulsion_gradient(nuclei)
    return gradient
