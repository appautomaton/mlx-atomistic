"""Bundled Gaussian basis-set loader and immutable shell containers."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Literal

import numpy as np

from mlx_atomistic.qc._spherical import (
    _MAX_ANGULAR_MOMENTUM,
    n_cart,
    n_sph,
    normalize_contracted_coefficients,
)
from mlx_atomistic.qc.molecule import MolecularSystem

BasisRole = Literal["orbital", "jkfit", "rifit"]

_CANONICAL_BASES: tuple[str, ...] = (
    "6-31g*",
    "def2-svp",
    "def2-svp-jkfit",
    "def2-svp-ri",
    "def2-tzvp",
    "def2-tzvp-jkfit",
    "def2-tzvp-ri",
    "def2-tzvpd",
    "def2-tzvpd-ri",
    "sto-3g",
)

_BASIS_ALIASES: dict[str, str] = {
    "sto3g": "sto-3g",
    "631g*": "6-31g*",
    "631g(d)": "6-31g*",
    "631gstar": "6-31g*",
    "def2svp": "def2-svp",
    "def2tzvp": "def2-tzvp",
    "def2tzvpd": "def2-tzvpd",
    "def2svpjkfit": "def2-svp-jkfit",
    "def2universaljkfit": "def2-svp-jkfit",
    "def2tzvpjkfit": "def2-tzvp-jkfit",
    "def2svpri": "def2-svp-ri",
    "def2svprifit": "def2-svp-ri",
    "def2tzvpri": "def2-tzvp-ri",
    "def2tzvprifit": "def2-tzvp-ri",
    "def2tzvpdri": "def2-tzvpd-ri",
    "def2tzvpdrifit": "def2-tzvpd-ri",
}

_DEFAULT_AUX_MAP: dict[str, dict[str, str]] = {
    "sto-3g": {"jkfit": "def2-svp-jkfit", "rifit": "def2-svp-ri"},
    "6-31g*": {"jkfit": "def2-svp-jkfit", "rifit": "def2-svp-ri"},
    "def2-svp": {"jkfit": "def2-svp-jkfit", "rifit": "def2-svp-ri"},
    "def2-tzvp": {"jkfit": "def2-tzvp-jkfit", "rifit": "def2-tzvp-ri"},
    # Only the correlation step has a matching basis, so the caller names both.
    "def2-tzvpd": {},
}


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
        raise ValueError(msg)
    return out


def _as_real_f64_copy(value: object, name: str) -> np.ndarray:
    if np.iscomplexobj(value):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    return np.array(raw, dtype=np.float64, copy=True, order="C")


def _require_angular_momentum(value: object, name: str = "angular_momentum") -> int:
    ang = _require_nonneg_int(value, name)
    if ang > _MAX_ANGULAR_MOMENTUM:
        msg = f"{name} must lie in [0, {_MAX_ANGULAR_MOMENTUM}], got {ang}"
        raise ValueError(msg)
    return ang


def _canonicalize_basis_name(name: object) -> str:
    if not isinstance(name, str):
        msg = f"basis name must be a string, got {name!r}"
        raise ValueError(msg)
    key = re.sub(r"[\s_-]+", "", name.strip().lower())
    canonical = _BASIS_ALIASES.get(key)
    if canonical is None:
        supported = ", ".join(_CANONICAL_BASES)
        msg = f"unsupported basis set {name!r}, expected one of: {supported}"
        raise ValueError(msg)
    return canonical


def _read_basis_data(filename: str, schema: str) -> dict[str, object]:
    resource = files("mlx_atomistic.qc").joinpath("data", filename)
    with resource.open("rb") as raw_fh, gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz_fh:
        payload = json.loads(gz_fh.read().decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != schema:
        msg = "corrupted bundled basis set payload"
        raise RuntimeError(msg)
    return payload


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, object]:
    return _read_basis_data("basis_bundle.json.gz", "mlx_atomistic.qc.basis_bundle.v1")


@dataclass(frozen=True)
class BasisShell:
    """Immutable contracted Gaussian basis shell centered on one atom.

    Contraction coefficients stored in ``coefficients`` are radially normalized
    matching PySCF ``gto_norm`` and contracted radial self-overlap normalization.
    Use `BasisShell.from_raw` to construct a shell from unnormalized basis-set
    contraction coefficients.

    Attributes:
        atom_index: Zero-based index of the parent atom in the molecule.
        center_bohr: Read-only contiguous ``(3,)`` float64 nuclear center in Bohr.
        angular_momentum: Shell angular momentum quantum number ``l >= 0``.
        exponents: Read-only contiguous ``(n_prim,)`` float64 positive Gaussian
            exponents in inverse Bohr squared.
        coefficients: Read-only contiguous ``(n_prim, n_contr)`` float64
            normalized contraction coefficients.
        spherical: If ``True``, use ``2*l + 1`` real solid harmonics. If
            ``False``, use ``(l + 1) * (l + 2) // 2`` Cartesian monomials.
    """

    atom_index: int
    center_bohr: np.ndarray
    angular_momentum: int
    exponents: np.ndarray
    coefficients: np.ndarray
    spherical: bool = True

    def __post_init__(self) -> None:
        atom_idx = _require_nonneg_int(self.atom_index, "atom_index")
        ang = _require_angular_momentum(self.angular_momentum, "angular_momentum")
        if not isinstance(self.spherical, bool):
            msg = f"spherical must be a bool, got {self.spherical!r}"
            raise ValueError(msg)

        center = _as_real_f64_copy(self.center_bohr, "center_bohr")
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            msg = f"center_bohr must be a finite (3,) array, got shape {center.shape}"
            raise ValueError(msg)

        exps = _as_real_f64_copy(self.exponents, "exponents")
        if exps.ndim != 1 or exps.shape[0] < 1:
            msg = f"exponents must be a nonempty 1D array, got shape {exps.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(exps)) or bool(np.any(exps <= 0.0)):
            msg = "exponents must be finite and strictly positive"
            raise ValueError(msg)

        coeffs = _as_real_f64_copy(self.coefficients, "coefficients")
        if coeffs.ndim == 1:
            coeffs = coeffs[:, None]
        if coeffs.ndim != 2 or coeffs.shape[0] != exps.shape[0] or coeffs.shape[1] < 1:
            msg = (
                f"coefficients must have shape ({exps.shape[0]}, n_contr) with "
                f"n_contr >= 1, got {coeffs.shape}"
            )
            raise ValueError(msg)
        if not np.all(np.isfinite(coeffs)):
            msg = "coefficients must contain only finite values"
            raise ValueError(msg)
        if bool(np.any(np.all(coeffs == 0.0, axis=0))):
            msg = "each contraction column in coefficients must be nonzero"
            raise ValueError(msg)

        center.setflags(write=False)
        exps.setflags(write=False)
        coeffs.setflags(write=False)

        object.__setattr__(self, "atom_index", atom_idx)
        object.__setattr__(self, "center_bohr", center)
        object.__setattr__(self, "angular_momentum", ang)
        object.__setattr__(self, "exponents", exps)
        object.__setattr__(self, "coefficients", coeffs)

    def __eq__(self, other: object) -> bool:
        """Compare two `BasisShell` instances by exact value equality."""

        if not isinstance(other, BasisShell):
            return NotImplemented
        return (
            self.atom_index == other.atom_index
            and self.angular_momentum == other.angular_momentum
            and self.spherical == other.spherical
            and np.array_equal(self.center_bohr, other.center_bohr)
            and np.array_equal(self.exponents, other.exponents)
            and np.array_equal(self.coefficients, other.coefficients)
        )

    @classmethod
    def from_raw(
        cls,
        *,
        atom_index: int,
        center_bohr: np.ndarray,
        angular_momentum: int,
        exponents: np.ndarray,
        raw_coefficients: np.ndarray,
        spherical: bool = True,
    ) -> BasisShell:
        """Build a radially normalized `BasisShell` from unnormalized coefficients.

        Args:
            atom_index: Zero-based index of the parent atom.
            center_bohr: ``(3,)`` nuclear coordinates in Bohr.
            angular_momentum: Shell angular momentum ``l >= 0``.
            exponents: ``(n_prim,)`` positive primitive exponents.
            raw_coefficients: ``(n_prim,)`` or ``(n_prim, n_contr)`` unnormalized
                contraction weights from a basis-set definition.
            spherical: Whether to use real solid harmonics. Defaults to ``True``.

        Returns:
            A validated `BasisShell` with radially normalized coefficients.

        Raises:
            ValueError: If exponents, coefficients, or shell metadata are invalid.
        """

        ang = _require_angular_momentum(angular_momentum, "angular_momentum")
        exps = _as_real_f64_copy(exponents, "exponents")
        raw = _as_real_f64_copy(raw_coefficients, "raw_coefficients")
        if exps.ndim != 1 or exps.shape[0] < 1:
            msg = f"exponents must be a nonempty 1D array, got shape {exps.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(exps)) or bool(np.any(exps <= 0.0)):
            msg = "exponents must be finite and strictly positive"
            raise ValueError(msg)
        if raw.ndim == 1:
            raw = raw[:, None]
        if raw.ndim != 2 or raw.shape[0] != exps.shape[0] or raw.shape[1] < 1:
            msg = (
                f"raw_coefficients must have shape ({exps.shape[0]}, n_contr) with "
                f"n_contr >= 1, got {raw.shape}"
            )
            raise ValueError(msg)
        if not np.all(np.isfinite(raw)):
            msg = "raw_coefficients must contain only finite values"
            raise ValueError(msg)
        norm_coeffs = normalize_contracted_coefficients(ang, exps, raw)
        return cls(
            atom_index=atom_index,
            center_bohr=center_bohr,
            angular_momentum=ang,
            exponents=exps,
            coefficients=norm_coeffs,
            spherical=spherical,
        )

    @property
    def n_primitives(self) -> int:
        """Return the number of Gaussian primitives in this shell."""

        return int(self.exponents.shape[0])

    @property
    def n_contractions(self) -> int:
        """Return the number of contracted functions sharing these primitives."""

        return int(self.coefficients.shape[1])

    @property
    def n_functions_per_contraction(self) -> int:
        """Return the angular multiplicity per contraction."""

        if self.spherical:
            return n_sph(self.angular_momentum)
        return n_cart(self.angular_momentum)

    @property
    def n_functions(self) -> int:
        """Return the total number of basis functions contributed by this shell."""

        return self.n_contractions * self.n_functions_per_contraction


@dataclass(frozen=True)
class BasisSet:
    """Immutable Gaussian basis set instantiated on a molecular geometry.

    Attributes:
        name: Canonical or user-supplied basis set name.
        role: Basis role, one of ``"orbital"``, ``"jkfit"``, or ``"rifit"``.
        spherical: Whether all shells use real solid harmonics (``True``) or
            Cartesian monomials (``False``).
        shells: Tuple of validated `BasisShell` instances in AO ordering.
        n_ao: Total number of basis functions across all shells.
        max_l: Maximum angular momentum quantum number present in ``shells``.
    """

    name: str
    role: BasisRole
    spherical: bool
    shells: tuple[BasisShell, ...]
    n_ao: int
    max_l: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            msg = f"name must be a nonempty string, got {self.name!r}"
            raise ValueError(msg)
        if self.role not in ("orbital", "jkfit", "rifit"):
            msg = f"role must be 'orbital', 'jkfit', or 'rifit', got {self.role!r}"
            raise ValueError(msg)
        if not isinstance(self.spherical, bool):
            msg = f"spherical must be a bool, got {self.spherical!r}"
            raise ValueError(msg)
        if isinstance(self.shells, (str, bytes)):
            msg = "shells must be a sequence of BasisShell instances, not str or bytes"
            raise ValueError(msg)
        try:
            shells = tuple(self.shells)
        except TypeError as exc:
            msg = (
                "shells must be an iterable of BasisShell instances, "
                f"got {type(self.shells).__name__}"
            )
            raise ValueError(msg) from exc
        if not shells:
            msg = "BasisSet requires at least one BasisShell"
            raise ValueError(msg)
        for idx, sh in enumerate(shells):
            if not isinstance(sh, BasisShell):
                msg = f"shells[{idx}] must be a BasisShell, got {type(sh).__name__}"
                raise ValueError(msg)
            if sh.spherical != self.spherical:
                msg = (
                    f"shells[{idx}].spherical ({sh.spherical}) does not match "
                    f"BasisSet.spherical ({self.spherical})"
                )
                raise ValueError(msg)

        n_ao = _require_nonneg_int(self.n_ao, "n_ao")
        max_l = _require_nonneg_int(self.max_l, "max_l")
        expected_n_ao = sum(sh.n_functions for sh in shells)
        expected_max_l = max(sh.angular_momentum for sh in shells)
        if n_ao != expected_n_ao:
            msg = f"n_ao ({n_ao}) does not match shell function sum ({expected_n_ao})"
            raise ValueError(msg)
        if max_l != expected_max_l:
            msg = (
                f"max_l ({max_l}) does not match shell maximum angular momentum "
                f"({expected_max_l})"
            )
            raise ValueError(msg)

        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "shells", shells)
        object.__setattr__(self, "n_ao", n_ao)
        object.__setattr__(self, "max_l", max_l)

    @property
    def n_shells(self) -> int:
        """Return the number of shells in this basis set."""

        return len(self.shells)


def available_basis_sets() -> tuple[str, ...]:
    """Return the canonical names of all bundled Gaussian basis sets.

    Returns:
        Sorted tuple of supported canonical basis-set names.
    """

    return _CANONICAL_BASES


def default_aux_basis(
    orbital_basis: str,
    *,
    role: Literal["jkfit", "rifit"] = "jkfit",
) -> str:
    """Return the default bundled auxiliary basis for an orbital basis set.

    ``"def2-tzvpd"`` has no default. Pass an auxiliary basis explicitly to the
    calculation, for example ``"def2-tzvp-jkfit"`` for SCF. That basis was not
    designed for the diffuse functions. For the correlation step of MP2,
    ``"def2-tzvpd-ri"`` was.

    Args:
        orbital_basis: Orbital basis name or alias (for example ``"def2-svp"``,
            ``"def2-tzvp"``, ``"6-31g*"``, or ``"sto-3g"``).
        role: Auxiliary fitting role, either ``"jkfit"`` for SCF or ``"rifit"``
            for RI-MP2. Defaults to ``"jkfit"``.

    Returns:
        Canonical name of the matching bundled auxiliary basis set.

    Raises:
        ValueError: If ``role`` is unsupported, ``orbital_basis`` is not a
            bundled orbital basis set, or that basis has no default.
    """

    if role not in ("jkfit", "rifit"):
        msg = f"role must be 'jkfit' or 'rifit', got {role!r}"
        raise ValueError(msg)
    canonical = _canonicalize_basis_name(orbital_basis)
    mapping = _DEFAULT_AUX_MAP.get(canonical)
    if mapping is None:
        msg = f"{orbital_basis!r} ({canonical!r}) is not an orbital basis set"
        raise ValueError(msg)
    if role not in mapping:
        msg = f"{canonical!r} has no default {role} basis, pass an auxiliary basis explicitly"
        raise ValueError(msg)
    return mapping[role]


def load_basis(
    system: MolecularSystem,
    name: str,
    *,
    spherical: bool | None = None,
) -> BasisSet:
    """Instantiate a bundled Gaussian basis set for a `MolecularSystem`.

    Default angular conventions match standard quantum chemistry practice:
    ``spherical=True`` for Karlsruhe ``def2-*`` bases and ``sto-3g``, and
    ``spherical=False`` (6d Cartesian) for Pople ``6-31g*``. Pass
    ``spherical=True`` or ``spherical=False`` to override the default.

    ``def2-tzvpd`` is ``def2-tzvp`` with diffuse functions added for every
    element except Ca. ``def2-tzvpd-ri`` extends ``def2-tzvp-ri`` in the same
    way for MP2. See `default_aux_basis` for the choice of auxiliary basis.

    Args:
        system: Target `MolecularSystem` with elements in ``Z = 1..36``.
        name: Bundled basis set name or alias (case-insensitive).
        spherical: Optional override selecting real solid harmonics (``True``)
            or Cartesian monomials (``False``).

    Returns:
        An immutable `BasisSet` bound to ``system.positions_bohr``.

    Raises:
        ValueError: If ``system`` is not a `MolecularSystem`, ``name`` is
            unsupported, ``spherical`` is invalid, or an element lies outside
            ``Z = 1..36``.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if spherical is not None and not isinstance(spherical, bool):
        msg = f"spherical must be a bool or None, got {spherical!r}"
        raise ValueError(msg)

    canonical = _canonicalize_basis_name(name)
    bundle = _load_bundle()
    bases_dict = bundle["bases"]
    assert isinstance(bases_dict, dict)
    entry = bases_dict[canonical]
    assert isinstance(entry, dict)
    role = entry["role"]
    assert role in ("orbital", "jkfit", "rifit")
    use_spherical = bool(entry["default_spherical"]) if spherical is None else spherical

    source_entry = entry
    if "alias_of" in entry:
        source_entry = bases_dict[entry["alias_of"]]
        assert isinstance(source_entry, dict)
    elements_dict = source_entry["elements"]
    assert isinstance(elements_dict, dict)

    shells: list[BasisShell] = []
    for atom_idx, z in enumerate(system.atomic_numbers):
        z_key = str(z)
        if z_key not in elements_dict:
            msg = (
                f"basis set {canonical!r} does not cover atomic number Z={z} "
                f"(bundled coverage is Z=1..36)"
            )
            raise ValueError(msg)
        center = system.positions_bohr[atom_idx]
        for raw_shell in elements_dict[z_key]:
            ang = int(raw_shell[0])
            prim_rows = np.asarray(raw_shell[1], dtype=np.float64)
            exps = prim_rows[:, 0]
            raw_coeffs = prim_rows[:, 1:]
            shells.append(
                BasisShell.from_raw(
                    atom_index=atom_idx,
                    center_bohr=center,
                    angular_momentum=ang,
                    exponents=exps,
                    raw_coefficients=raw_coeffs,
                    spherical=use_spherical,
                )
            )

    n_ao = sum(sh.n_functions for sh in shells)
    max_l = max(sh.angular_momentum for sh in shells)
    return BasisSet(
        name=canonical,
        role=role,
        spherical=use_spherical,
        shells=tuple(shells),
        n_ao=n_ao,
        max_l=max_l,
    )
