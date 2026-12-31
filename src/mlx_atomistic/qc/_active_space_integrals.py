"""Real spatial Hamiltonians with explicit active and frozen orbital labels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from mlx_atomistic import _admission

from ._active_space_operators import _DeterminantSpace, _readonly, _sector_size
from ._active_space_selected import _admit_selected, _initial_keys, _mask_count, _SelectedSpace
from ._dispatch import resident_factor_bytes
from ._validation import validate_scf_integrals_pair
from .excited import _require_nonneg_int
from .integrals import RIIntegrals, _as_real_f64_contiguous, _scf_eri_precision
from .rhf import RHFResult

__all__ = ["ActiveSpaceHamiltonian", "build_ri_active_space"]


def _scalar(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _array(value: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.shape != shape or np.ma.isMaskedArray(value):
        raise ValueError(f"{name} must be a real array of shape {shape}")
    a = _as_real_f64_contiguous(value, name)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _label_count(values: Sequence[int], name: str) -> int:
    if not isinstance(values, (tuple, list, range, np.ndarray)) or (
        isinstance(values, np.ndarray) and values.ndim != 1
    ):
        raise ValueError(f"{name} must be a sequence of orbital indices")
    return len(values)


def _labels(values: Sequence[int], name: str, limit: int | None = None) -> tuple[int, ...]:
    if limit is not None and _label_count(values, name) > limit:
        raise ValueError(f"too many entries in {name}")
    out = tuple(_require_nonneg_int(i, name) for i in values)
    if len(set(out)) != len(out) or (limit is not None and any(i >= limit for i in out)):
        raise ValueError(f"{name} requires distinct in-range indices")
    return out


@dataclass(frozen=True, eq=False)
class ActiveSpaceHamiltonian:
    """Fixed-orbital CI problem in an orthonormal spatial basis.

    Supply real arrays in Hartree. Any frozen-core contribution must already
    be included in the one-body operator and constant. For a molecular RI
    reference use ``build_ri_active_space`` to perform that reduction.

    Attributes:
        one_body: Symmetric effective one-electron matrix of shape (n, n).
        two_body: Coulomb integrals (pq|rs), shape (n, n, n, n), in chemists'
            order with eightfold real orbital symmetry.
        n_alpha: Number of active alpha electrons.
        n_beta: Number of active beta electrons.
        constant_energy: State-independent contribution including any nuclear
            repulsion and frozen-core energy.
        active_orbitals: Original zero-based labels in active matrix order.
            Defaults to 0 through n-1.
        frozen_orbitals: Original labels of inactive doubly occupied orbitals.
            These labels are metadata and never change the supplied integrals.
    """

    one_body: np.ndarray
    two_body: np.ndarray
    n_alpha: int
    n_beta: int
    constant_energy: float = 0.0
    active_orbitals: tuple[int, ...] | None = None
    frozen_orbitals: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.one_body, np.ndarray) or self.one_body.ndim != 2:
            raise ValueError("one_body must be a square matrix")
        n = len(self.one_body)
        na = _require_nonneg_int(self.n_alpha, "n_alpha")
        nb = _require_nonneg_int(self.n_beta, "n_beta")
        _sector_size(n, na, nb)
        constant = _scalar(self.constant_energy, "constant_energy")
        active = tuple(range(n)) if self.active_orbitals is None else self.active_orbitals
        if _label_count(active, "active_orbitals") != n:
            raise ValueError("active_orbitals must label all columns")
        n_frozen = _label_count(self.frozen_orbitals, "frozen_orbitals")

        # Input validation and symmetrization need only the orbital tensors.
        _admission.admit(additional_bytes=8 * 12 * n**4 + 128 * n_frozen)
        active = _labels(active, "active_orbitals")
        frozen = _labels(self.frozen_orbitals, "frozen_orbitals")
        if set(active).intersection(frozen):
            raise ValueError("active_orbitals must exclude frozen_orbitals")
        h = _array(self.one_body, (n, n), "one_body")
        eri = _array(self.two_body, (n,) * 4, "two_body")
        if not np.allclose(h, h.T, rtol=0, atol=1e-10):
            raise ValueError("one_body must be symmetric")
        symmetries = ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1))
        for axes in symmetries:
            if not np.allclose(eri, eri.transpose(axes), rtol=0, atol=1e-10):
                raise ValueError("two_body must have real chemists' integral symmetry")
        for axes in symmetries:
            eri = 0.5 * eri + 0.5 * eri.transpose(axes)
        h = _readonly(0.5 * h + 0.5 * h.T)
        eri = _readonly(eri)
        object.__setattr__(self, "n_alpha", na)
        object.__setattr__(self, "n_beta", nb)
        object.__setattr__(self, "active_orbitals", active)
        object.__setattr__(self, "frozen_orbitals", frozen)
        object.__setattr__(self, "constant_energy", constant)
        object.__setattr__(self, "one_body", h)
        object.__setattr__(self, "two_body", eri)

    @cached_property
    def _space(self) -> _DeterminantSpace:
        """Construct full spin-string tables only for explicit full-space operations."""
        return _DeterminantSpace(self.one_body, self.two_body, self.n_alpha, self.n_beta)

    @property
    def dimension(self) -> int:
        """Return the determinant count in the complete fixed-spin sector."""
        return _sector_size(len(self.one_body), self.n_alpha, self.n_beta)

    @property
    def alpha_strings(self) -> np.ndarray:
        """Return ascending alpha occupation masks, with bit p denoting active orbital p."""
        return self._space.alpha

    @property
    def beta_strings(self) -> np.ndarray:
        """Return ascending beta occupation masks, with bit p denoting active orbital p."""
        return self._space.beta

    def apply(self, coefficients: np.ndarray) -> np.ndarray:
        """Apply the total Hamiltonian to a full determinant vector without forming it.

        Args:
            coefficients: Real flat vector of length ``dimension``, alpha-major
                with beta varying fastest. The creation order is all alpha
                orbitals in ascending order, then all beta orbitals.

        Returns:
            Float64 vector in the same order, including the constant energy.
        """
        self._space.admit()
        c = _array(coefficients, (self.dimension,), "coefficients")
        out = self._space.apply(c) + self.constant_energy * c
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite CI Hamiltonian action")
        return out

    def apply_selected(
        self, coefficients: np.ndarray, *, determinants: Sequence[Sequence[int]]
    ) -> np.ndarray:
        """Apply the projected Hamiltonian in the supplied determinant order.

        This one-shot product builds sparse links from the supplied masks. It
        includes the constant energy but does not return the discarded part of
        the action. The selected solver reuses links during each eigensolve.

        Args:
            coefficients: Real vector with one entry per supplied determinant.
            determinants: Distinct (alpha, beta) mask pairs as in the result.

        Returns:
            Projected float64 vector in the original input order.
        """
        count = _mask_count(determinants)
        if count > self.dimension:
            raise ValueError("too many determinants for the declared sector")
        _admit_selected(self, count)
        keys, order = _initial_keys(self, count, determinants)
        c = _array(coefficients, (count,), "coefficients")
        out = self.constant_energy * c
        out[order] += _SelectedSpace(self, keys).apply(c[order])
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite selected CI Hamiltonian action")
        return out


def _add_closed_shell(fock: np.ndarray, b: np.ndarray, occupied: np.ndarray) -> None:
    """Accumulate 2J-K for a block of auxiliary factors and doubly occupied columns."""
    if occupied.shape[1] == 0:
        return
    half = b @ occupied
    trace = np.einsum("Pmi,mi->P", half, occupied)
    fock += (2 * trace @ b.reshape(len(b), -1)).reshape(fock.shape)
    packed = half.transpose(1, 0, 2).reshape(len(fock), -1)
    fock -= packed @ packed.T


def build_ri_active_space(
    rhf: RHFResult,
    integrals: RIIntegrals,
    *,
    active_orbitals: Sequence[int] | None = None,
    frozen_orbitals: Sequence[int] = (),
) -> ActiveSpaceHamiltonian:
    """Project one closed-shell RI Hamiltonian into a declared active space.

    Use the SCF factors, even if the container has a separate MP2 fit.
    Validate the reference pair, occupied density and rebuilt Fock matrix.
    The check cannot identify changes confined to virtual-only integrals.
    Keep the original factors. No orbital optimization or core inference occurs.

    Args:
        rhf: Converged, nonpolarizable RHF result.
        integrals: Matching RI integrals with FP64 SCF factors.
        active_orbitals: Ordered zero-based MO columns, including every
            occupied orbital not frozen. Defaults to all unfrozen columns.
            Unlisted virtual orbitals are empty.
        frozen_orbitals: Distinct zero-based occupied columns held doubly
            occupied. The default freezes none.

    Returns:
        The active Hamiltonian with the nuclear and inactive energy included
        exactly once. Each active spin count is n_occ minus the frozen count.

    Raises:
        ValueError: For inconsistent inputs or too many active spatial orbitals.
        MemoryError: If the shared budget refuses the workspace.
    """
    if not isinstance(rhf, RHFResult) or not isinstance(integrals, RIIntegrals):
        raise ValueError("supply a converged RHFResult and matching RIIntegrals")
    if rhf.converged is not True or rhf.polarizable:
        raise ValueError("a converged nonpolarizable RHF reference is required")
    if _scf_eri_precision(integrals) != "fp64" or rhf.eri_precision not in (None, "fp64"):
        raise ValueError("active-space CI requires FP64 SCF factors")
    nao = integrals.n_ao
    nmo = _require_nonneg_int(rhf.n_mo, "rhf.n_mo")
    occ = _require_nonneg_int(rhf.n_occ, "rhf.n_occ")
    if not 0 < occ <= nmo <= nao or integrals.n_electrons != 2 * occ:
        raise ValueError("inconsistent RHF orbital or electron counts")
    frozen = _labels(frozen_orbitals, "frozen_orbitals", occ)
    inactive = set(frozen)
    active = (
        tuple(i for i in range(nmo) if i not in inactive)
        if active_orbitals is None
        else _labels(active_orbitals, "active_orbitals", nmo)
    )
    if inactive.intersection(active) or set(range(occ)).difference(active, inactive):
        raise ValueError("partition all occupied orbitals between active and frozen exactly once")
    n = len(active)
    count = occ - len(frozen)
    _sector_size(n, count, count)
    # At most one half-transform and one packed transpose at a time.
    width = max(1, min(integrals.n_aux, (8 << 20) // (8 * nao * max(occ, n))))
    scratch = 8 * (20 * nao**2 + 3 * width * nao * max(occ, n) + 4 * n**4)
    held = resident_factor_bytes(integrals, integrals.b_tensor)
    _admission.admit(held + scratch, additional_bytes=scratch)
    validate_scf_integrals_pair(rhf, integrals, check_aux_basis=True, context="rhf")
    c = _array(rhf.mo_coefficients, (nao, nmo), "rhf.mo_coefficients")
    if not np.allclose(c.T @ integrals.overlap @ c, np.eye(nmo), rtol=0, atol=1e-8):
        raise ValueError("RHF columns must be orthonormal in the supplied overlap")
    occupied = c[:, :occ]
    density = _array(rhf.density_matrix, (nao, nao), "rhf.density_matrix")
    if not np.allclose(2 * occupied @ occupied.T, density, rtol=0, atol=1e-7):
        raise ValueError("RHF occupied orbitals do not reproduce the density matrix")
    core = c[:, frozen]
    orbitals = c[:, active]
    h = integrals.kinetic + integrals.nuclear
    fock = h.copy()
    frozen_fock = h.copy()
    eri = np.zeros((n * n, n * n), dtype=np.float64)
    for start in range(0, integrals.n_aux, width):
        b = integrals.b_tensor[start : start + width]
        _add_closed_shell(fock, b, occupied)
        _add_closed_shell(frozen_fock, b, core)
        pairs = (orbitals.T @ (b @ orbitals)).reshape(len(b), n * n)
        eri += pairs.T @ pairs
    recorded = _array(rhf.fock_matrix, (nao, nao), "rhf.fock_matrix")
    if not np.allclose(recorded, fock, rtol=0, atol=1e-7):
        raise ValueError("RHF Fock matrix does not match the supplied SCF factors")
    nuclear = integrals.nuclear_repulsion_energy
    energy = nuclear + 0.5 * np.sum(density * (h + fock))
    if not abs(energy - _scalar(rhf.total_energy, "rhf.total_energy")) <= 1e-7:
        raise ValueError("RHF total energy does not match the supplied integrals")
    constant = nuclear + np.trace(core.T @ (h + frozen_fock) @ core)
    return ActiveSpaceHamiltonian(
        orbitals.T @ frozen_fock @ orbitals,
        eri.reshape((n,) * 4),
        count,
        count,
        constant_energy=float(constant),
        active_orbitals=active,
        frozen_orbitals=frozen,
    )
