"""Real orbital stability of molecular Kohn-Sham states, from their own Hamiltonian."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._ks_identity import KSModel, recorded_ks_model
from mlx_atomistic.qc._supplied_results import validate_supplied_density, validate_supplied_fock
from mlx_atomistic.qc._validation import compute_basis_fingerprint, validate_scf_integrals_pair
from mlx_atomistic.qc.basis import BasisSet, load_basis
from mlx_atomistic.qc.integrals import RIIntegrals, _as_real_array, _scf_eri_precision
from mlx_atomistic.qc.mol_grids import (
    _AO_CACHE_BUDGET_BYTES,
    _GRID_SCRATCH_CAP_BYTES,
    GridAOCache,
    MolecularGrid,
    build_molecular_grid,
    prepare_grid_ao_cache,
)
from mlx_atomistic.qc.mol_ks import (
    RKSResult,
    UKSResult,
    _resolve_bases_for_driver,
    build_ri_b_lr_tensor,
)
from mlx_atomistic.qc.mol_ks_grad import _build_rks_fock, _build_uks_focks
from mlx_atomistic.qc.mol_tddft import (
    _KERNEL_CACHE_CAP_BYTES,
    _RI_CHUNK_CAP_BYTES,
    _ri_coulomb_action,
    _ri_diag_j_and_k1,
    _ri_exchange_k1_action,
    _ri_exchange_k2_action,
    _RKSGridKernel,
    _transform_b_mo_block,
    _UKSGridKernel,
)
from mlx_atomistic.qc.mol_xc import (
    FunctionalSpec,
    _require_xc_support,
    _XCRequest,
    resolve_functional,
)
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.stability import (
    OrbitalStabilityResult,
    StabilityChannel,
    _apply_expm_ov_rotation,
    _require_finite_real_scalar,
    _require_nonneg_float,
    _require_pos_float,
    _require_pos_int,
    _solve_stability_channel,
)

__all__ = ["analyze_rks_stability", "analyze_uks_stability", "rotate_ks_density"]

# Largest element of the rebuilt Fock matrix that may disagree with the orbitals, in Hartree.
# It stays well below the default stability thresholds, so it cannot decide a verdict.
_MAX_FOCK_RESIDUAL_HA = 1e-6
# The only range-separated functional whose curvature was checked against rotated energies.
_RANGE_SEPARATED = resolve_functional("cam-b3lyp")
_IDENTITY_FIELDS = (
    "geometry_fingerprint",
    "basis_fingerprint",
    "aux_basis_fingerprint",
    "core_hamiltonian_fingerprint",
)

# Largest error of the overlap between rotated orbitals before a density is returned.
_MAX_ORTHONORMALITY_ERROR = 1e-8

_Operator = tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]


@dataclass(frozen=True)
class _Reference:
    """The Kohn-Sham model that a supplied result solved, rebuilt from its identity."""

    basis: BasisSet
    spec: FunctionalSpec
    grid: MolecularGrid | None
    density_floor: float
    ao_cache: GridAOCache | None


@dataclass(frozen=True)
class _ExchangeBlocks:
    """RI factors of the full or the long-range exact exchange, with its share of the energy."""

    weight: float
    b_ov: np.ndarray
    b_oo: np.ndarray
    b_vv: np.ndarray

    def apply(self, x_mat: np.ndarray) -> np.ndarray:
        """Return ``sum_jb ((ij|ab) + (ib|aj)) X_jb`` times the weight."""

        direct = _ri_exchange_k1_action(self.b_oo, self.b_vv, x_mat, backend="cpu")
        return self.weight * (direct + _ri_exchange_k2_action(self.b_ov, x_mat, backend="cpu"))

    def diagonal(self) -> np.ndarray:
        """Return the diagonal of `apply`."""

        j_diag, k1_diag = _ri_diag_j_and_k1(self.b_oo, self.b_ov, self.b_vv)
        return self.weight * (j_diag + k1_diag)


@dataclass(frozen=True)
class _SpinBlocks:
    """Canonical orbitals of one spin with the RI factors that its rotations need."""

    c_occ: np.ndarray
    c_virt: np.ndarray
    eps_diff: np.ndarray
    b_ov: np.ndarray
    exchange: tuple[_ExchangeBlocks, ...]

    @property
    def shape(self) -> tuple[int, int]:
        """Return the numbers of occupied and virtual orbitals."""

        return self.eps_diff.shape

    def ao_perturbation(self, x_mat: np.ndarray) -> np.ndarray:
        """Return the symmetric AO density change ``C_o X C_v^T`` plus its transpose."""

        half = self.c_occ @ x_mat @ self.c_virt.T
        return half + half.T

    def diagonal(self, coulomb: float) -> np.ndarray:
        """Return the operator diagonal without its semilocal part, as a preconditioner."""

        diag = self.eps_diff.copy()
        for exchange in self.exchange:
            diag -= exchange.diagonal()
        if coulomb:
            diag += coulomb * np.einsum("pia,pia->ia", self.b_ov, self.b_ov)
        return diag.ravel()


def _require_supported_reference(
    result: RKSResult | UKSResult, name: str, request: _XCRequest
) -> KSModel:
    """Return the recorded model of a converged float64 result that this module can treat."""

    if not result.converged:
        raise ValueError(f"{name} must be converged before stability analysis")
    model = recorded_ks_model(result, name)
    if model is None:
        msg = (
            f"{name} does not record its Kohn-Sham model. A functional name alone does not fix "
            "the parameters, grid and density floor. Rerun the SCF"
        )
        raise ValueError(msg)
    spec = model.functional
    is_range_separated = spec.lr_exchange_beta != 0.0 or spec.sr_b88_x_weight != 0.0
    if is_range_separated and spec != _RANGE_SEPARATED:
        msg = (
            f"orbital stability of the range-separated functional {spec.name!r} is not "
            f"implemented with its parameters. Only the canonical {_RANGE_SEPARATED.name!r} is"
        )
        raise ValueError(msg)
    _require_xc_support(spec, request)
    used = {
        "backend_used": result.backend_used,
        "grid_backend_used": result.grid_backend_used,
        "eri_precision": result.eri_precision,
    }
    if used["eri_precision"] != "fp64" or "mlx_fp32" in (
        used["backend_used"],
        used["grid_backend_used"],
    ):
        settings = ", ".join(f"{key}={value!r}" for key, value in used.items())
        msg = (
            f"orbital stability needs a float64 SCF, but {name} has {settings}. Rerun it with "
            "backend='cpu', grid_backend='cpu' and float64 integrals"
        )
        raise ValueError(msg)
    return model


def _require_same_problem(
    result: RKSResult | UKSResult,
    integrals: RIIntegrals,
    system: MolecularSystem,
    basis: str | BasisSet,
    aux_basis: str | BasisSet | None,
    spec: FunctionalSpec,
    n_electrons: int,
    name: str,
) -> tuple[BasisSet, BasisSet | None]:
    """Require result, integrals, molecule and bases to agree.

    Returns the orbital basis and, for a functional with long-range exchange, the auxiliary
    basis of the SCF. If the caller omits that one, the default of the orbital basis is used,
    but only if the SCF recorded the same.
    """

    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)
    if not isinstance(system, MolecularSystem):
        raise ValueError(f"system must be a MolecularSystem, got {type(system).__name__}")
    if not isinstance(basis, (str, BasisSet)):
        raise ValueError(f"basis must be a name or a BasisSet, got {type(basis).__name__}")
    if _scf_eri_precision(integrals) != "fp64":
        raise ValueError("orbital stability needs integrals recorded as float64")
    for owner, label in ((result, name), (integrals, "integrals")):
        # The core Hamiltonian of integrals is hashed on demand, so only the SCF must record it.
        missing = [
            field
            for field in _IDENTITY_FIELDS
            if getattr(owner, field, None) is None
            and not (owner is integrals and field == "core_hamiltonian_fingerprint")
        ]
        if missing:
            msg = f"{label} does not record {', '.join(missing)}, so it cannot be verified"
            raise ValueError(msg)
    if integrals.n_electrons != n_electrons:
        msg = (
            f"integrals.n_electrons ({integrals.n_electrons}) does not match the {n_electrons} "
            f"electrons of {name}"
        )
        raise ValueError(msg)
    has_long_range = spec.lr_exchange_beta != 0.0
    scf_aux = None
    if has_long_range or aux_basis is not None:
        orb_basis, scf_aux = _resolve_bases_for_driver(system, basis, aux_basis, None)
    else:
        orb_basis = load_basis(system, basis) if isinstance(basis, str) else basis
    validate_scf_integrals_pair(
        result, integrals, system=system, basis=orb_basis, check_aux_basis=True, context=name
    )
    if scf_aux is not None and compute_basis_fingerprint(scf_aux) != result.aux_basis_fingerprint:
        msg = (
            f"the {'default' if aux_basis is None else 'given'} auxiliary basis "
            f"{scf_aux.name!r} is not the one that {name} was solved with. Pass the auxiliary "
            "basis of the SCF as aux_basis"
        )
        raise ValueError(msg)
    return orb_basis, scf_aux if has_long_range else None


def _resolve_scf_grid(
    model: KSModel, system: MolecularSystem, grid: MolecularGrid | None, name: str
) -> MolecularGrid | None:
    """Return the quadrature that the SCF used, checked by its fingerprint."""

    if model.grid_fingerprint is None:
        return None
    if grid is not None and not isinstance(grid, MolecularGrid):
        raise ValueError(f"grid must be a MolecularGrid or None, got {type(grid).__name__}")
    found = grid if grid is not None else model.grid
    if found is None:
        assert model.grid_level is not None
        found = build_molecular_grid(system, level=model.grid_level)
    assert model.density_floor is not None
    used = KSModel.from_inputs(model.functional, model.density_floor, found)
    if used.grid_fingerprint != model.grid_fingerprint:
        msg = (
            f"the {'given' if grid is not None else 'recovered'} grid is not the one that {name} "
            "was solved on, so its curvature belongs to another energy. Pass the SCF grid as grid"
        )
        raise ValueError(msg)
    return found


def _admit_stability(
    integrals: RIIntegrals,
    model: KSModel,
    channels: tuple[tuple[int, int], ...],
    n_roots: int,
    lr_aux: BasisSet | None,
) -> None:
    """Forecast the held factors, response arrays, search space and scratch of one analysis.

    The rank of the long-range factor is known only once it is built, so the size of its
    auxiliary basis bounds it. Its AO form coexists with the transformed blocks. The builder
    of that factor requests its own larger workspace before it starts.
    """

    n_ao = integrals.n_ao
    n_aux_lr = 0 if lr_aux is None else lr_aux.n_ao
    n_aux = max(integrals.n_aux, n_aux_lr)
    has_exchange = model.functional.hf_exchange_alpha != 0.0
    is_restricted = len(channels) == 1
    channels = tuple(channel for channel in channels if min(channel) > 0)
    row = 8 * n_ao * max((max(channel) for channel in channels), default=0)
    # The Fock check uses slabs of at most 128 MiB and its product. The integral transforms and
    # the exchange action of the Hessian use half of that.
    slab = 2 * min(8 * n_aux * n_ao**2, max(8 * n_ao**2, 2 * _RI_CHUNK_CAP_BYTES))
    slab = max(slab, 2 * min(n_aux * row, max(row, _RI_CHUNK_CAP_BYTES)))
    n_dim = sum(occ * virt for occ, virt in channels)
    width = min(n_dim, max(8 * n_roots, n_roots + 32, 48))
    # Response coefficients on the grid, the AO panels of one batch of points and the AO cache.
    kernel = 0
    if model.grid_points is not None:
        per_point = (7 if is_restricted else 24) if model.functional.is_gga else 3
        kernel = min(8 * per_point * model.grid_points, _KERNEL_CACHE_CAP_BYTES)
        components = 6 if model.functional.is_gga else 3
        kernel += min(8 * components * n_ao * model.grid_points, _GRID_SCRATCH_CAP_BYTES)
        values = 4 if model.functional.is_gga else 1
        kernel += min(8 * values * n_ao * model.grid_points, _AO_CACHE_BUDGET_BYTES)
    scratch = slab + kernel + 8 * (4 * width * n_dim + 16 * n_ao**2)
    _memory.admit_mo_blocks(
        channels,
        exchange_aux=(integrals.n_aux if has_exchange else 0) + n_aux_lr,
        transition_aux=integrals.n_aux + n_aux_lr,
        extra_bytes=scratch + 8 * n_aux_lr * n_ao**2,
    )


def _core_hamiltonian(integrals: RIIntegrals) -> np.ndarray:
    core = integrals.kinetic + integrals.nuclear
    return 0.5 * (core + core.T)


def _spin_blocks(
    b_tensor: np.ndarray,
    b_lr: np.ndarray | None,
    mo_coefficients: np.ndarray,
    energies: np.ndarray,
    n_occ: int,
    spec: FunctionalSpec,
) -> _SpinBlocks:
    c_occ = np.ascontiguousarray(mo_coefficients[:, :n_occ])
    c_virt = np.ascontiguousarray(mo_coefficients[:, n_occ:])

    def exchange(weight: float, factor: np.ndarray, factor_ov: np.ndarray) -> _ExchangeBlocks:
        return _ExchangeBlocks(
            weight=weight,
            b_ov=factor_ov,
            b_oo=_transform_b_mo_block(factor, c_occ, c_occ),
            b_vv=_transform_b_mo_block(factor, c_virt, c_virt),
        )

    b_ov = _transform_b_mo_block(b_tensor, c_occ, c_virt)
    terms = []
    if spec.hf_exchange_alpha != 0.0:
        terms.append(exchange(spec.hf_exchange_alpha, b_tensor, b_ov))
    if b_lr is not None:
        b_lr_ov = _transform_b_mo_block(b_lr, c_occ, c_virt)
        terms.append(exchange(spec.lr_exchange_beta, b_lr, b_lr_ov))
    return _SpinBlocks(
        c_occ=c_occ,
        c_virt=c_virt,
        eps_diff=energies[None, n_occ:] - energies[:n_occ, None],
        b_ov=b_ov,
        exchange=tuple(terms),
    )


def _build_rks_operator(
    blocks: _SpinBlocks,
    reference: _Reference,
    density: np.ndarray,
    *,
    is_singlet: bool,
) -> _Operator:
    """Return the Hessian action and preconditioner of one closed-shell channel.

    The energy curvature along ``C(t) = C @ expm(t K)`` is ``4 x^T M x``, with the same
    rotation for both spins in the singlet channel and opposite ones in the triplet channel.
    """

    coulomb = 4.0 if is_singlet else 0.0
    kernel = None
    if reference.grid is not None:
        kernel = _RKSGridKernel(
            reference.basis,
            reference.grid,
            density,
            reference.spec,
            is_singlet=is_singlet,
            ao_cache=reference.ao_cache,
            density_floor=reference.density_floor,
        )

    def matvec(vec: np.ndarray) -> np.ndarray:
        x_mat = vec.reshape(blocks.shape)
        out = blocks.eps_diff * x_mat
        if coulomb:
            out += coulomb * _ri_coulomb_action(blocks.b_ov, x_mat, backend="cpu")
        for exchange in blocks.exchange:
            out -= exchange.apply(x_mat)
        if kernel is not None:
            response = kernel.contract(blocks.ao_perturbation(x_mat))
            out += 2.0 * (blocks.c_occ.T @ response @ blocks.c_virt)
        return out.ravel()

    return matvec, blocks.diagonal(coulomb)


def _build_uks_operator(
    spins: tuple[_SpinBlocks | None, _SpinBlocks | None],
    reference: _Reference,
    densities: tuple[np.ndarray, np.ndarray],
) -> _Operator:
    """Return the Hessian action and preconditioner of the coupled spin rotations.

    A spin without rotations is ``None``. The energy curvature is ``2 x^T M x`` for the
    concatenated alpha and beta rotations.
    """

    active = [(spin, blocks) for spin, blocks in enumerate(spins) if blocks is not None]
    ends = np.cumsum([blocks.eps_diff.size for _, blocks in active])
    kernel = None
    if reference.grid is not None:
        kernel = _UKSGridKernel(
            reference.basis,
            reference.grid,
            *densities,
            reference.spec,
            ao_cache=reference.ao_cache,
            density_floor=reference.density_floor,
        )

    def matvec(vec: np.ndarray) -> np.ndarray:
        parts = np.split(vec, ends[:-1])
        rotations = [x.reshape(b.shape) for x, (_, b) in zip(parts, active, strict=True)]
        # Both spins respond to the same total Coulomb potential.
        potential = sum(
            np.tensordot(b.b_ov, x, axes=2) for x, (_, b) in zip(rotations, active, strict=True)
        )
        response = (None, None)
        if kernel is not None:
            changes = [np.zeros_like(densities[0]), np.zeros_like(densities[0])]
            for x_mat, (spin, blocks) in zip(rotations, active, strict=True):
                changes[spin] = blocks.ao_perturbation(x_mat)
            response = kernel.contract(*changes)
        images = []
        for x_mat, (spin, blocks) in zip(rotations, active, strict=True):
            out = blocks.eps_diff * x_mat
            out += 2.0 * np.tensordot(potential, blocks.b_ov, axes=1)
            for exchange in blocks.exchange:
                out -= exchange.apply(x_mat)
            if kernel is not None:
                out += blocks.c_occ.T @ response[spin] @ blocks.c_virt
            images.append(out.ravel())
        return np.concatenate(images)

    return matvec, np.concatenate([blocks.diagonal(2.0) for _, blocks in active])


def _build_long_range_factor(
    spec: FunctionalSpec, basis: BasisSet, lr_aux: BasisSet | None
) -> np.ndarray | None:
    """Return the AO factor of the long-range exchange, or ``None`` without such exchange."""

    if lr_aux is None:
        return None
    return build_ri_b_lr_tensor(basis, lr_aux, spec.range_sep_omega_bohr_inv)


def _prepare_reference(model: KSModel, basis: BasisSet, grid: MolecularGrid | None) -> _Reference:
    cache = None
    if grid is not None:
        cache = prepare_grid_ao_cache(basis, grid, deriv=1 if model.functional.is_gga else 0)
    return _Reference(
        basis=basis,
        spec=model.functional,
        grid=grid,
        density_floor=model.density_floor if model.density_floor is not None else 1e-15,
        ao_cache=cache,
    )


def analyze_rks_stability(
    rks_result: RKSResult,
    integrals: RIIntegrals,
    *,
    system: MolecularSystem,
    basis: str | BasisSet,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    n_roots: int = 3,
    tol: float = 1e-7,
    stability_tol: float = 1e-5,
    max_iter: int = 200,
) -> dict[StabilityChannel, OrbitalStabilityResult]:
    """Search a closed-shell Kohn-Sham state for real orbital rotations that lower its energy.

    The singlet channel rotates both spins together. The triplet channel rotates them in
    opposite directions and so finds broken-symmetry `run_uks` solutions of lower energy.
    Both use the second derivative of the energy that the SCF minimized, with its semilocal
    exchange-correlation response and its exact exchange. They are not excitation energies of
    TDA or TDDFT. LDA, GGA and global hybrids are supported. CAM-B3LYP is the only supported
    range-separated functional, with its canonical parameters. Its full-range and long-range
    exchange both respond, each with its own strength.

    The state is checked before the search. Geometry, basis sets, core Hamiltonian,
    functional parameters, grid and density floor must be the recorded ones. A Fock matrix
    rebuilt from the occupied orbitals must reproduce all orbital energies and leave no
    occupied-virtual coupling above 1e-6 Ha. This costs about one SCF iteration. For
    CAM-B3LYP the long-range factor is built once from the recorded bases, so no factor of
    the caller is trusted.

    For ``C(t) = C @ expm(t K)`` with ``K_ia = -K_ai = x_ia``, the energy curvature is
    ``d^2E/dt^2 = 4 x^T M x``. The returned eigenvalues are those of ``M``. The search is
    matrix-free and runs on the CPU in float64.

    The curvature is the derivative at zero rotation. With density gradients, points where
    the density almost vanishes follow it only for very small rotations. In LiH and LiH+
    with def2-TZVP this changed the lowest eigenvalues by up to 3e-3 Ha for rotations of
    0.003 to 0.03. A nodal plane through all occupied orbitals is worse for functionals with
    Becke exchange, such as BLYP and B3LYP. With both electrons of H2 in the antibonding
    orbital, a rotation of 0.03 changed an eigenvalue of -1.5 Ha by 0.4 Ha. Confirm an
    eigenvalue that is not large against such changes with energies of rotated orbitals.

    Args:
        rks_result: Converged result of `run_rks` or `run_ri_rks` in float64.
        integrals: `RIIntegrals` of that SCF, including any fixed point charges.
        system: Molecule in bohr.
        basis: Orbital basis of the SCF.
        aux_basis: Auxiliary basis of the SCF. Needed only for CAM-B3LYP, if it is not the
            default of ``basis``. It is checked whenever it is given.
        grid: Grid of the SCF. Needed only if the SCF was given a custom grid and the
            result no longer refers to it.
        n_roots: Number of lowest eigenvalues per channel. Defaults to ``3``.
        tol: Residual tolerance of the eigensolver in Hartree. Defaults to ``1e-7``.
        stability_tol: A curvature below ``-stability_tol`` shows an instability, even if the
            search did not converge. Defaults to ``1e-5``.
        max_iter: Maximum number of eigensolver iterations per channel. Defaults to ``200``.

    Returns:
        The results for ``"rks_internal_singlet"`` and ``"rks_to_uks_triplet"``. A verdict
        covers only the real rotations of its channel. It does not show that the state is
        the global minimum, and it changes no orbitals.

    Raises:
        ValueError: If the result is unconverged, is not a float64 result, does not record
            its model or identity, or does not match the other inputs. Also for other
            range-separated functionals, which are not implemented.
        MemoryError: If the forecast exceeds the shared compute budget.
    """

    if not isinstance(rks_result, RKSResult):
        msg = f"rks_result must be an RKSResult instance, got {type(rks_result).__name__}"
        raise ValueError(msg)
    options = {
        "n_roots": _require_pos_int(n_roots, "n_roots"),
        "tol": _require_pos_float(tol, "tol"),
        "stability_tol": _require_nonneg_float(stability_tol, "stability_tol"),
        "max_iter": _require_pos_int(max_iter, "max_iter"),
    }
    name = "rks_result"
    model = _require_supported_reference(rks_result, name, "singlet")
    _require_xc_support(model.functional, "triplet")
    n_occ = int(rks_result.n_occ)
    orb_basis, lr_aux = _require_same_problem(
        rks_result, integrals, system, basis, aux_basis, model.functional, 2 * n_occ, name
    )
    scf_grid = _resolve_scf_grid(model, system, grid, name)
    n_virt = int(rks_result.n_mo) - n_occ
    _admit_stability(integrals, model, ((n_occ, n_virt),), options["n_roots"], lr_aux)
    b_lr = _build_long_range_factor(model.functional, orb_basis, lr_aux)
    reference = _prepare_reference(model, orb_basis, scf_grid)

    c_occ = rks_result.mo_coefficients[:, :n_occ]
    density = 2.0 * (c_occ @ c_occ.T)
    validate_supplied_density(density, rks_result.density_matrix, name)
    validate_supplied_fock(
        rks_result.mo_coefficients,
        rks_result.orbital_energies,
        _build_rks_fock(
            density,
            _core_hamiltonian(integrals),
            orb_basis,
            scf_grid,
            reference.spec,
            integrals.b_tensor,
            b_lr,
            ao_cache=reference.ao_cache,
            density_floor=reference.density_floor,
        ),
        rks_result.fock_matrix,
        name,
        is_fp32=False,
        tol=_MAX_FOCK_RESIDUAL_HA,
    )
    blocks = _spin_blocks(
        integrals.b_tensor,
        b_lr,
        rks_result.mo_coefficients,
        rks_result.orbital_energies,
        n_occ,
        reference.spec,
    )
    # The search needs only the transformed blocks.
    del b_lr
    results: dict[StabilityChannel, OrbitalStabilityResult] = {}
    channels: tuple[tuple[StabilityChannel, bool], ...] = (
        ("rks_internal_singlet", True),
        ("rks_to_uks_triplet", False),
    )
    for channel, is_singlet in channels:
        results[channel] = _solve_stability_channel(
            *_build_rks_operator(blocks, reference, density, is_singlet=is_singlet),
            reference_kind="rks",
            stability_channel=channel,
            **options,
        )
    return results


def analyze_uks_stability(
    uks_result: UKSResult,
    integrals: RIIntegrals,
    *,
    system: MolecularSystem,
    basis: str | BasisSet,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    n_roots: int = 3,
    tol: float = 1e-7,
    stability_tol: float = 1e-4,
    max_iter: int = 200,
) -> OrbitalStabilityResult:
    """Search a collinear unrestricted Kohn-Sham state for real rotations that lower its energy.

    Alpha and beta occupied-virtual rotations are searched together. They are coupled by the
    Coulomb and the spin-polarized exchange-correlation response. Rotations that mix the two
    spins are not covered. The checks of the state, the numerical route and the meaning of the
    result are those of `analyze_rks_stability`.

    The energy curvature is ``d^2E/dt^2 = 2 x^T M x``, where ``x`` holds the alpha rotations
    followed by the beta rotations, each row by row with the occupied index first.

    Args:
        uks_result: Converged result of `run_uks` or `run_ri_uks` in float64.
        integrals: `RIIntegrals` of that SCF, including any fixed point charges.
        system: Molecule in bohr.
        basis: Orbital basis of the SCF.
        aux_basis: Auxiliary basis of the SCF. Needed only for CAM-B3LYP, if it is not the
            default of ``basis``. It is checked whenever it is given.
        grid: Grid of the SCF. Needed only if the SCF was given a custom grid and the
            result no longer refers to it.
        n_roots: Number of lowest eigenvalues. Defaults to ``3``.
        tol: Residual tolerance of the eigensolver in Hartree. Defaults to ``1e-7``.
        stability_tol: A curvature below ``-stability_tol`` shows an instability, even if the
            search did not converge. Open-shell atoms and linear molecules can have rotations
            of zero curvature. For B, O and OH these came out within 3e-5 Ha on the medium
            grid but at -7e-4 Ha on small ones, so do not use a coarse grid for them.
            Defaults to ``1e-4``.
        max_iter: Maximum number of eigensolver iterations. Defaults to ``200``.

    Returns:
        Result with ``stability_channel="uks_internal"``. A verdict covers only these real
        rotations. It does not show that the state is the global minimum, and it changes no
        orbitals.

    Raises:
        ValueError: If the result is unconverged, is not a float64 result, does not record
            its model or identity, or does not match the other inputs. Also for functionals
            that are not implemented.
        MemoryError: If the forecast exceeds the shared compute budget.
    """

    if not isinstance(uks_result, UKSResult):
        msg = f"uks_result must be a UKSResult instance, got {type(uks_result).__name__}"
        raise ValueError(msg)
    options = {
        "n_roots": _require_pos_int(n_roots, "n_roots"),
        "tol": _require_pos_float(tol, "tol"),
        "stability_tol": _require_nonneg_float(stability_tol, "stability_tol"),
        "max_iter": _require_pos_int(max_iter, "max_iter"),
    }
    name = "uks_result"
    model = _require_supported_reference(uks_result, name, "collinear")
    n_occ = (int(uks_result.n_alpha), int(uks_result.n_beta))
    orb_basis, lr_aux = _require_same_problem(
        uks_result, integrals, system, basis, aux_basis, model.functional, sum(n_occ), name
    )
    scf_grid = _resolve_scf_grid(model, system, grid, name)
    n_mo = int(uks_result.n_mo)
    channels = tuple((n, n_mo - n) for n in n_occ)
    _admit_stability(integrals, model, channels, options["n_roots"], lr_aux)
    b_lr = _build_long_range_factor(model.functional, orb_basis, lr_aux)
    reference = _prepare_reference(model, orb_basis, scf_grid)

    orbitals = (uks_result.mo_coefficients_alpha, uks_result.mo_coefficients_beta)
    energies = (uks_result.mo_energies_alpha, uks_result.mo_energies_beta)
    occupied = tuple(c[:, :n] for c, n in zip(orbitals, n_occ, strict=True))
    densities = tuple(c @ c.T for c in occupied)
    focks = _build_uks_focks(
        occupied,
        _core_hamiltonian(integrals),
        orb_basis,
        scf_grid,
        reference.spec,
        integrals.b_tensor,
        b_lr,
        ao_cache=reference.ao_cache,
        density_floor=reference.density_floor,
    )
    stored = (
        (uks_result.density_matrix_alpha, uks_result.fock_matrix_alpha),
        (uks_result.density_matrix_beta, uks_result.fock_matrix_beta),
    )
    for spin, label in enumerate(("alpha", "beta")):
        validate_supplied_density(densities[spin], stored[spin][0], f"{name}.{label}")
        validate_supplied_fock(
            orbitals[spin],
            energies[spin],
            focks[spin],
            stored[spin][1],
            f"{name}.{label}",
            is_fp32=False,
            tol=_MAX_FOCK_RESIDUAL_HA,
        )
    spins = tuple(
        _spin_blocks(integrals.b_tensor, b_lr, c, eps, n, reference.spec) if 0 < n < n_mo else None
        for c, eps, n in zip(orbitals, energies, n_occ, strict=True)
    )
    # The search needs only the transformed blocks.
    del b_lr
    if spins == (None, None):
        operator: _Operator = (np.copy, np.empty(0))
    else:
        operator = _build_uks_operator(spins, reference, densities)
    return _solve_stability_channel(
        *operator, reference_kind="uks", stability_channel="uks_internal", **options
    )


def rotate_ks_density(
    result: RKSResult | UKSResult,
    rotation_vector: np.ndarray,
    *,
    stability_channel: Literal["rks_internal_singlet", "rks_to_uks_triplet", "uks_internal"],
    step_size: float,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Turn the occupied orbitals of a Kohn-Sham state and return the density as a new start.

    Use it to leave a state that `analyze_rks_stability` or `analyze_uks_stability` found
    unstable. Pass the density as ``initial_density`` to a new SCF. This function builds no
    integrals and solves nothing, and it does not change ``result``.

    The orbitals become ``C @ expm(step_size * K)`` with ``K_ia = -K_ai = x_ia``, as in the
    stability analysis. The vector ``x`` has meaning only for the orbitals of the very result
    that was analyzed. A repeated SCF can return other signs or mix orbitals of equal energy.
    This function cannot detect a vector of the right length that belongs to another result or
    to the other restricted channel.

    The step is the length of the rotation in radians if the vector has unit length, as in
    ``unstable_rotation_vector``. No step suits every state. After a small one the SCF can
    return to the state that it started from. The energy can also differ between a step and
    its negative. Neither choice guarantees the lowest state, so repeat the stability
    analysis for the new result.

    Args:
        result: Converged result of a Kohn-Sham SCF.
        rotation_vector: Real occupied-virtual rotation, row by row with the occupied index
            first. For `UKSResult` the alpha block comes before the beta block.
        stability_channel: Channel that the vector belongs to. ``"rks_internal_singlet"``
            turns both spins together. ``"rks_to_uks_triplet"`` turns alpha by the step and
            beta by its negative. ``"uks_internal"`` turns each spin by its own block.
        step_size: Signed factor on the vector.

    Returns:
        Read-only float64 density for the SCF that fits the channel. The singlet channel gives
        the spin-summed density for `run_rks`. The others give the pair of alpha and beta
        densities for `run_uks`.

    Raises:
        ValueError: If the result is not converged, or its orbitals do not give its density.
            Also if the channel does not belong to the result, the vector has another length,
            a value is not finite, or the step is too large for an accurate rotation.
        MemoryError: If the work arrays do not fit the shared compute budget.
    """

    channels: tuple[str, ...]
    if isinstance(result, RKSResult):
        channels = ("rks_internal_singlet", "rks_to_uks_triplet")
        spins = [(result.mo_coefficients, int(result.n_occ), result.density_matrix)]
    elif isinstance(result, UKSResult):
        channels = ("uks_internal",)
        spins = [
            (result.mo_coefficients_alpha, int(result.n_alpha), result.density_matrix_alpha),
            (result.mo_coefficients_beta, int(result.n_beta), result.density_matrix_beta),
        ]
    else:
        msg = f"result must be an RKSResult or UKSResult, got {type(result).__name__}"
        raise ValueError(msg)
    # A restricted density counts two electrons in each orbital.
    electrons = 2.0 if len(spins) == 1 else 1.0
    if stability_channel not in channels:
        msg = (
            f"stability_channel of an {type(result).__name__} must be one of "
            f"{', '.join(channels)}, got {stability_channel!r}"
        )
        raise ValueError(msg)
    if not result.converged:
        raise ValueError("result must be converged, or its orbitals are not a stationary state")
    step = _require_finite_real_scalar(step_size, "step_size")
    n_ao, n_mo = spins[0][0].shape
    sizes = [n_occ * (n_mo - n_occ) for _, n_occ, _ in spins]
    n_dim = sum(sizes)
    # A broadcast or strided array can be far larger than its memory, so convert it only after
    # its shape is known to fit and the workspace is admitted.
    raw = _as_real_array(rotation_vector, "rotation_vector")
    if raw.shape != (n_dim,):
        msg = (
            f"rotation_vector must hold {n_dim} values for stability_channel "
            f"{stability_channel!r}, got shape {raw.shape}"
        )
        raise ValueError(msg)
    # The converted vector with its mask, the generator, its exponential with work space, the
    # turned orbitals and the densities.
    _admission.admit(additional_bytes=9 * n_dim + 8 * (12 * n_mo**2 + 8 * n_ao**2))
    vector = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise ValueError("rotation_vector must contain only finite values")
    blocks = np.split(vector, np.cumsum(sizes)[:-1])
    turns = [(*spin, block, step) for spin, block in zip(spins, blocks, strict=True)]
    if stability_channel == "rks_to_uks_triplet":
        turns.append((*turns[0][:-1], -step))
    densities = []
    for c_mo, n_occ, recorded, block, angle in turns:
        c_occ = c_mo[:, :n_occ]
        validate_supplied_density(electrons * (c_occ @ c_occ.T), recorded, "result")
        with np.errstate(over="ignore", invalid="ignore"):
            x_mat = block.reshape(n_occ, n_mo - n_occ)
            c_occ = _apply_expm_ov_rotation(c_mo, x_mat, n_occ, angle)[:, :n_occ]
            overlap = c_occ.T @ result.overlap_matrix @ c_occ
        error = float(np.max(np.abs(overlap - np.eye(n_occ)), initial=0.0))
        if not error <= _MAX_ORTHONORMALITY_ERROR:
            msg = (
                f"the rotated orbitals are not orthonormal (max error {error:.1e}). Pass the "
                "orbitals as returned by the SCF and a smaller step_size"
            )
            raise ValueError(msg)
        density = c_occ @ c_occ.T
        if stability_channel != "rks_internal_singlet":
            density *= 0.5
        density = density + density.T
        density.setflags(write=False)
        densities.append(density)
    return densities[0] if len(densities) == 1 else (densities[0], densities[1])
