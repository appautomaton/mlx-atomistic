"""Canonical identity fingerprints and compatibility checks for QC containers."""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

import numpy as np

from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.molecule import MolecularSystem

if TYPE_CHECKING:
    from mlx_atomistic.qc.integrals import RIIntegrals
    from mlx_atomistic.qc.rhf import RHFResult
    from mlx_atomistic.qc.scf_guess import SCFGuess
    from mlx_atomistic.qc.uhf import UHFResult

__all__ = [
    "VACUUM_EMBEDDING_FINGERPRINT",
    "compute_basis_fingerprint",
    "compute_core_hamiltonian_fingerprint",
    "compute_electronic_embedding_fingerprint",
    "compute_geometry_basis_fingerprint",
    "compute_geometry_fingerprint",
    "is_embedded_fingerprint",
    "validate_integrals_identity",
    "validate_rhf_identity",
    "validate_scf_identity",
    "validate_scf_integrals_pair",
    "validate_uhf_identity",
]

_GEOMETRY_DOMAIN = b"mlx_atomistic.qc.geometry.v1\0"
_BASIS_DOMAIN = b"mlx_atomistic.qc.basis.v1\0"
_GEOMETRY_BASIS_DOMAIN = b"mlx_atomistic.qc.geometry_basis.v1\0"
_EMBEDDING_DOMAIN = b"mlx_atomistic.qc.electronic_embedding.v1\0"
_CORE_HAMILTONIAN_DOMAIN = b"mlx_atomistic.qc.core_hamiltonian.v1\0"


def _update_int(hasher: hashlib._Hash, value: int) -> None:
    hasher.update(int(value).to_bytes(8, byteorder="little", signed=True))


def _update_bool(hasher: hashlib._Hash, value: bool) -> None:
    hasher.update(b"\x01" if value else b"\x00")


def _update_str(hasher: hashlib._Hash, value: str) -> None:
    encoded = value.encode("utf-8")
    _update_int(hasher, len(encoded))
    hasher.update(encoded)


def _canonical_f64_bytes(arr: np.ndarray, name: str) -> tuple[tuple[int, ...], bytes]:
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    f64 = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(f64)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    # Normalize negative zero to positive zero so equivalent zeros hash identically.
    if np.any(f64 == 0.0):
        f64 = np.where(f64 == 0.0, 0.0, f64)
    le = np.ascontiguousarray(f64, dtype="<f8")
    return le.shape, le.tobytes()


def _update_f64_array(hasher: hashlib._Hash, arr: np.ndarray, name: str) -> None:
    shape, payload = _canonical_f64_bytes(arr, name)
    _update_int(hasher, len(shape))
    for dim in shape:
        _update_int(hasher, dim)
    hasher.update(payload)


class _SCFConvergenceError(ValueError):
    """The SCF of a gradient did not converge. Public functions document it as a `ValueError`."""


def _scf_overlap_mask(values: np.ndarray, cutoff: float) -> np.ndarray:
    """Discard numerically null AO directions consistently in projection and SCF."""
    floor = values.size * np.finfo(np.float64).eps * values[-1]
    return values > max(cutoff, floor)


def _atomic_columns(guess: SCFGuess | None) -> tuple[int, ...]:
    """Return the exchange width of a sum of atomic densities, and nothing for other starts.

    That width usually exceeds the number of occupied orbitals, so the first Fock build needs
    its own admission and its own exchange blocks.
    """
    if not getattr(guess, "is_atomic", False):
        return ()
    return (sum(c.shape[1] for c in guess.occupied_coefficients),)


def _validate_scf_guess(
    guess: SCFGuess,
    integrals: RIIntegrals,
    *,
    spin: int,
    lindep_ao: float,
    channels: int,
    other_start: object,
) -> None:
    """Bind an orbital guess to the actual solver inputs before the first Fock build."""
    from mlx_atomistic.qc.scf_guess import SCFGuess, _check_orthonormal

    if not isinstance(guess, SCFGuess) or other_start is not None:
        raise ValueError("initial_guess must be an SCFGuess and the only initial state")
    if (
        not guess.geometry_basis_fingerprint
        or guess.geometry_basis_fingerprint != integrals.geometry_basis_fingerprint
        or guess.n_electrons != integrals.n_electrons
        or guess.spin != spin
        or guess.lindep_ao != lindep_ao
    ):
        raise ValueError("initial_guess geometry, basis, electron count, spin or cutoff mismatch")
    if guess.is_atomic:
        if channels == 0:
            raise ValueError(
                "run_rohf needs a full set of orbitals, which a sum of atomic densities lacks"
            )
        # Fractional occupations and the electron count of neutral atoms are correct here, so
        # neither orthonormality nor the number of columns can be tested.
        if len(guess.occupied_coefficients) != 1 or guess.initial_mo_coefficients is not None:
            raise ValueError("initial_guess orbital layout does not match the solver")
        (c,) = guess.occupied_coefficients
        if (
            c.ndim != 2
            or c.shape[0] != integrals.n_ao
            or not 1 <= c.shape[1] <= integrals.n_ao
            or c.dtype != np.float64
            or not np.all(np.isfinite(c))
        ):
            raise ValueError("initial_guess has an invalid density factor")
        return
    if (
        len(guess.occupied_coefficients) != channels
        or (guess.initial_mo_coefficients is not None) != (channels == 0)
    ):
        raise ValueError("initial_guess orbital layout does not match the solver")
    # ROHF validates the full common orbital frame in its own orthogonal basis.
    for idx, c in enumerate(guess.occupied_coefficients):
        count = (integrals.n_electrons + (spin if idx == 0 else -spin)) // 2
        if c.shape != (integrals.n_ao, count) or c.dtype != np.float64:
            raise ValueError("initial_guess has invalid occupied coefficients")
        _check_orthonormal(c, integrals.overlap)


def _require_optional_eri_precision(value: object) -> None:
    if value is not None and (not isinstance(value, str) or value not in ("fp64", "fp32")):
        msg = f"eri_precision must be 'fp64', 'fp32', or None, got {value!r}"
        raise ValueError(msg)


def _validate_optional_fingerprint(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        msg = f"{name} must be a nonempty string or None, got {value!r}"
        raise ValueError(msg)
    return value


def _validate_optional_schwarz_tol(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite nonnegative real number or None, got {value!r}"
        raise ValueError(msg)
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        msg = f"{name} must be finite and nonnegative, got {value!r}"
        raise ValueError(msg)
    return out


def _schwarz_tols_match(actual: float, expected: float) -> bool:
    if actual == 0.0 or expected == 0.0:
        return actual == 0.0 and expected == 0.0
    return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=0.0)


def _check_schwarz_tol_match(
    actual: float | None,
    expected: float | None,
    *,
    actual_label: str,
    expected_label: str,
) -> None:
    if actual is None or expected is None:
        return
    if not _schwarz_tols_match(actual, expected):
        msg = (
            f"{actual_label} ({actual:.3e}) does not match "
            f"{expected_label} ({expected:.3e})"
        )
        raise ValueError(msg)


def compute_geometry_fingerprint(system: MolecularSystem) -> str:
    """Compute a deterministic SHA-256 fingerprint for molecular geometry.

    Binds ``system.atomic_numbers`` and ``system.positions_bohr`` in canonical
    little-endian IEEE-754 float64 form.

    Args:
        system: Validated `MolecularSystem` in Bohr.

    Returns:
        Hexadecimal SHA-256 digest string.

    Raises:
        ValueError: If ``system`` is not a `MolecularSystem`.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    hasher = hashlib.sha256(_GEOMETRY_DOMAIN)
    z_arr = np.ascontiguousarray(system.atomic_numbers, dtype="<i8")
    _update_int(hasher, int(z_arr.shape[0]))
    hasher.update(z_arr.tobytes())
    _update_f64_array(hasher, system.positions_bohr, "positions_bohr")
    return hasher.hexdigest()


def compute_basis_fingerprint(basis: BasisSet) -> str:
    """Compute a deterministic SHA-256 fingerprint for a Gaussian basis set.

    Hashes the spherical flag and every shell center, atom index, angular
    momentum, primitive exponents, and normalized contraction coefficients.

    Args:
        basis: Validated `BasisSet` instance.

    Returns:
        Hexadecimal SHA-256 digest string.

    Raises:
        ValueError: If ``basis`` is not a `BasisSet`.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    hasher = hashlib.sha256(_BASIS_DOMAIN)
    _update_bool(hasher, basis.spherical)
    _update_int(hasher, len(basis.shells))
    for sh in basis.shells:
        _update_int(hasher, sh.atom_index)
        _update_int(hasher, sh.angular_momentum)
        _update_bool(hasher, sh.spherical)
        _update_f64_array(hasher, sh.center_bohr, "center_bohr")
        _update_f64_array(hasher, sh.exponents, "exponents")
        _update_f64_array(hasher, sh.coefficients, "coefficients")
    return hasher.hexdigest()


def compute_geometry_basis_fingerprint(
    system: MolecularSystem,
    basis: BasisSet,
) -> str:
    """Compute a deterministic SHA-256 fingerprint binding geometry and basis.

    Combines `(atomic_numbers, positions_bohr)` with the full orbital
    `BasisSet` specification.

    Args:
        system: Validated `MolecularSystem` in Bohr.
        basis: Validated orbital `BasisSet`.

    Returns:
        Hexadecimal SHA-256 digest string.

    Raises:
        ValueError: If ``system`` or ``basis`` has an invalid type.
    """

    geom_fp = compute_geometry_fingerprint(system)
    basis_fp = compute_basis_fingerprint(basis)
    hasher = hashlib.sha256(_GEOMETRY_BASIS_DOMAIN)
    _update_str(hasher, geom_fp)
    _update_str(hasher, basis_fp)
    return hasher.hexdigest()


def compute_electronic_embedding_fingerprint(
    point_charges: PointChargeField | None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for electronic embedding.

    Captures the classical point-charge positions and nonzero charges that
    define the electronic attraction matrix ``V_mm``. The digest is identical
    regardless of ``point_charges.include_nuc_mm`` (``True`` or ``False``),
    and strictly distinguishes vacuum fields (``None``, empty, or all-zero
    charges) from any nonzero embedding field.

    Args:
        point_charges: Optional classical `PointChargeField`.

    Returns:
        Hexadecimal SHA-256 digest string. Equals
        `VACUUM_EMBEDDING_FINGERPRINT` for vacuum or zero-charge fields.

    Raises:
        ValueError: If ``point_charges`` is neither `PointChargeField` nor
            ``None``.
    """

    if point_charges is not None and not isinstance(point_charges, PointChargeField):
        msg = (
            "point_charges must be a PointChargeField or None, "
            f"got {type(point_charges).__name__}"
        )
        raise ValueError(msg)
    hasher = hashlib.sha256(_EMBEDDING_DOMAIN)
    if point_charges is None or point_charges.n_charges == 0:
        _update_int(hasher, 0)
        return hasher.hexdigest()
    nz_mask = point_charges.charges != 0.0
    n_nz = int(np.count_nonzero(nz_mask))
    _update_int(hasher, n_nz)
    if n_nz == 0:
        return hasher.hexdigest()
    _update_f64_array(hasher, point_charges.coords_bohr[nz_mask], "coords_bohr")
    _update_f64_array(hasher, point_charges.charges[nz_mask], "charges")
    return hasher.hexdigest()


def compute_core_hamiltonian_fingerprint(
    overlap: np.ndarray,
    kinetic: np.ndarray,
    nuclear: np.ndarray,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for one-electron integrals.

    Binds the AO ``overlap``, ``kinetic``, and ``nuclear`` matrices (which
    include ``V_mm`` when embedded).

    Args:
        overlap: Real finite AO overlap matrix ``(n_ao, n_ao)``.
        kinetic: Real finite AO kinetic matrix ``(n_ao, n_ao)``.
        nuclear: Real finite AO nuclear plus embedding attraction matrix.

    Returns:
        Hexadecimal SHA-256 digest string.

    Raises:
        ValueError: If any input matrix is complex, non-numeric, or non-finite.
    """

    hasher = hashlib.sha256(_CORE_HAMILTONIAN_DOMAIN)
    _update_f64_array(hasher, overlap, "overlap")
    _update_f64_array(hasher, kinetic, "kinetic")
    _update_f64_array(hasher, nuclear, "nuclear")
    return hasher.hexdigest()


VACUUM_EMBEDDING_FINGERPRINT: str = compute_electronic_embedding_fingerprint(None)


def is_embedded_fingerprint(fingerprint: str | None) -> bool:
    """Return whether an embedding fingerprint represents nonzero point charges."""

    return fingerprint is not None and fingerprint != VACUUM_EMBEDDING_FINGERPRINT


def _integrals_embedding_fingerprint(integrals: RIIntegrals) -> str:
    fp = getattr(integrals, "electronic_embedding_fingerprint", None)
    if fp is not None:
        return str(fp)
    return compute_electronic_embedding_fingerprint(
        getattr(integrals, "point_charges", None)
    )


def _integrals_core_hamiltonian_fingerprint(integrals: RIIntegrals) -> str:
    fp = getattr(integrals, "core_hamiltonian_fingerprint", None)
    if fp is not None:
        return str(fp)
    return compute_core_hamiltonian_fingerprint(
        integrals.overlap,
        integrals.kinetic,
        integrals.nuclear,
    )


def _check_embedding_match(
    actual_emb: str | None,
    expected_emb: str,
    *,
    context: str,
    target_label: str,
) -> None:
    if expected_emb != VACUUM_EMBEDDING_FINGERPRINT:
        if actual_emb is None:
            msg = (
                f"{context} is missing electronic embedding metadata required "
                f"to match {target_label}"
            )
            raise ValueError(msg)
        if actual_emb == VACUUM_EMBEDDING_FINGERPRINT:
            msg = (
                f"{context} was built in vacuum (unembedded), but {target_label} "
                "requires electronic point-charge embedding"
            )
            raise ValueError(msg)
        if actual_emb != expected_emb:
            msg = (
                f"{context} electronic point-charge embedding fingerprint does not "
                f"match {target_label}"
            )
            raise ValueError(msg)
    elif actual_emb is not None and actual_emb != VACUUM_EMBEDDING_FINGERPRINT:
        msg = (
            f"{context} carries electronic point-charge embedding, but "
            f"{target_label} is unembedded (vacuum)"
        )
        raise ValueError(msg)


def validate_integrals_identity(
    integrals: RIIntegrals,
    *,
    system: MolecularSystem | None = None,
    basis: BasisSet | None = None,
    aux_basis: BasisSet | None = None,
    aux_basis_mp2: BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    check_embedding: bool = True,
    expected_schwarz_tol: float | None = None,
    expected_schwarz_tol_mp2: float | None = None,
    context: str = "integrals",
) -> None:
    """Validate that `RIIntegrals` metadata matches expected model inputs.

    Checks geometry, orbital basis, SCF/MP2 auxiliary bases, electronic
    point-charge embedding fingerprints, and applied Schwarz screening
    thresholds whenever present. Manual `RIIntegrals` instances without
    geometry or basis fingerprints remain backward-compatible for geometry and
    basis checks while still enforcing embedding consistency.

    Args:
        integrals: Prebuilt `RIIntegrals` container to validate.
        system: Optional expected `MolecularSystem`.
        basis: Optional expected orbital `BasisSet`.
        aux_basis: Optional expected SCF auxiliary `BasisSet`.
        aux_basis_mp2: Optional expected MP2 auxiliary `BasisSet`.
        point_charges: Expected classical `PointChargeField` (or ``None`` for
            vacuum) when ``check_embedding`` is ``True``.
        check_embedding: Whether to validate electronic point-charge embedding
            against ``point_charges``. Defaults to ``True``.
        expected_schwarz_tol: Optional expected applied SCF ERI Schwarz
            screening threshold (``0.0`` for unscreened).
        expected_schwarz_tol_mp2: Optional expected applied MP2 ERI Schwarz
            screening threshold (``0.0`` for unscreened).
        context: Label used in error messages. Defaults to ``"integrals"``.

    Raises:
        ValueError: If any identity, embedding, or screening metadata
            mismatches.
    """

    if system is not None:
        expected_geom = compute_geometry_fingerprint(system)
        actual_geom = getattr(integrals, "geometry_fingerprint", None)
        if actual_geom is not None and actual_geom != expected_geom:
            msg = f"{context} geometry fingerprint does not match system"
            raise ValueError(msg)

    if basis is not None:
        expected_basis = compute_basis_fingerprint(basis)
        actual_basis = getattr(integrals, "basis_fingerprint", None)
        if actual_basis is not None and actual_basis != expected_basis:
            msg = f"{context} orbital basis fingerprint does not match basis"
            raise ValueError(msg)
        if system is not None:
            expected_gb = compute_geometry_basis_fingerprint(system, basis)
            actual_gb = getattr(integrals, "geometry_basis_fingerprint", None)
            if actual_gb is not None and actual_gb != expected_gb:
                msg = f"{context} geometry/basis fingerprint does not match system and basis"
                raise ValueError(msg)

    if aux_basis is not None:
        expected_aux = compute_basis_fingerprint(aux_basis)
        actual_aux = getattr(integrals, "aux_basis_fingerprint", None)
        if actual_aux is not None and actual_aux != expected_aux:
            msg = f"{context} SCF auxiliary basis fingerprint does not match aux_basis"
            raise ValueError(msg)

    if aux_basis_mp2 is not None:
        expected_aux_mp2 = compute_basis_fingerprint(aux_basis_mp2)
        actual_aux_mp2 = getattr(integrals, "aux_basis_mp2_fingerprint", None)
        if actual_aux_mp2 is not None and actual_aux_mp2 != expected_aux_mp2:
            msg = f"{context} MP2 auxiliary basis fingerprint does not match aux_basis_mp2"
            raise ValueError(msg)

    if check_embedding:
        expected_emb = compute_electronic_embedding_fingerprint(point_charges)
        actual_emb = _integrals_embedding_fingerprint(integrals)
        _check_embedding_match(
            actual_emb,
            expected_emb,
            context=context,
            target_label="requested point_charges",
        )

    exp_s_tol = _validate_optional_schwarz_tol(
        expected_schwarz_tol, "expected_schwarz_tol"
    )
    act_s_tol = _validate_optional_schwarz_tol(
        getattr(integrals, "eri_schwarz_tol", None), f"{context}.eri_schwarz_tol"
    )
    _check_schwarz_tol_match(
        act_s_tol,
        exp_s_tol,
        actual_label=f"{context}.eri_schwarz_tol",
        expected_label="expected_schwarz_tol",
    )

    exp_s_mp2 = _validate_optional_schwarz_tol(
        expected_schwarz_tol_mp2, "expected_schwarz_tol_mp2"
    )
    act_s_mp2 = _validate_optional_schwarz_tol(
        getattr(integrals, "eri_schwarz_tol_mp2", None), f"{context}.eri_schwarz_tol_mp2"
    )
    _check_schwarz_tol_match(
        act_s_mp2,
        exp_s_mp2,
        actual_label=f"{context}.eri_schwarz_tol_mp2",
        expected_label="expected_schwarz_tol_mp2",
    )


def validate_scf_integrals_pair(
    scf_result: RHFResult | UHFResult,
    integrals: RIIntegrals,
    *,
    system: MolecularSystem | None = None,
    basis: BasisSet | None = None,
    aux_basis: BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    check_embedding: bool = False,
    check_aux_basis: bool = False,
    expected_schwarz_tol: float | None = None,
    overlap_tol: float = 1e-10,
    e_nuc_tol: float = 1e-10,
    context: str = "scf_result",
) -> None:
    """Validate that an SCF result and `RIIntegrals` describe the same problem.

    Verifies overlap agreement, nuclear repulsion agreement, electronic
    embedding identity, core Hamiltonian fingerprint, and geometry/basis
    fingerprints between ``scf_result`` and ``integrals``, plus optional checks
    against ``system``, ``basis``, ``aux_basis``, and ``point_charges``.

    Args:
        scf_result: Prebuilt `RHFResult` or `UHFResult`.
        integrals: Prebuilt `RIIntegrals`.
        system: Optional expected `MolecularSystem`.
        basis: Optional expected orbital `BasisSet`.
        aux_basis: Optional expected SCF auxiliary `BasisSet`.
        point_charges: Expected `PointChargeField` (or ``None`` for vacuum)
            when ``check_embedding`` is ``True``.
        check_embedding: Whether to also validate both containers against
            ``point_charges``. Defaults to ``False`` (pair consistency is
            always checked regardless of this flag).
        check_aux_basis: Whether to require SCF auxiliary basis fingerprints
            on ``scf_result`` and ``integrals`` to match when both are set.
            Defaults to ``False``.
        expected_schwarz_tol: Optional expected applied SCF ERI Schwarz
            screening threshold (``0.0`` for unscreened).
        overlap_tol: Maximum allowed absolute difference between overlap
            matrices. Defaults to ``1e-10``.
        e_nuc_tol: Maximum allowed absolute difference between nuclear
            repulsion energies. Defaults to ``1e-10``.
        context: Label for ``scf_result`` in error messages.

    Raises:
        ValueError: If ``scf_result`` and ``integrals`` mismatch in geometry,
            basis, embedding, core Hamiltonian, overlap, or nuclear repulsion.
    """

    ovlp_scf_raw = np.asarray(scf_result.overlap_matrix)
    if (
        np.iscomplexobj(ovlp_scf_raw)
        or ovlp_scf_raw.dtype == np.bool_
        or not np.issubdtype(ovlp_scf_raw.dtype, np.number)
    ):
        msg = f"{context}.overlap_matrix must be a real numeric array"
        raise ValueError(msg)
    ovlp_scf = np.asarray(ovlp_scf_raw, dtype=np.float64)
    ovlp_int = np.asarray(integrals.overlap, dtype=np.float64)
    if ovlp_scf.shape != ovlp_int.shape:
        msg = (
            f"{context}.overlap_matrix shape {ovlp_scf.shape} does not match "
            f"integrals.overlap shape {ovlp_int.shape}"
        )
        raise ValueError(msg)
    with np.errstate(over="ignore", invalid="ignore"):
        ovlp_diff = float(np.max(np.abs(ovlp_scf - ovlp_int)))
    if not np.isfinite(ovlp_diff) or ovlp_diff > overlap_tol:
        msg = (
            f"{context}.overlap_matrix does not match integrals.overlap "
            f"(max diff {ovlp_diff:.3e} > {overlap_tol:.1e})"
        )
        raise ValueError(msg)

    nuc_scf = float(scf_result.nuclear_repulsion_energy)
    nuc_int = float(integrals.nuclear_repulsion_energy)
    nuc_diff = abs(nuc_scf - nuc_int)
    if not np.isfinite(nuc_diff) or nuc_diff > e_nuc_tol:
        msg = (
            f"{context}.nuclear_repulsion_energy ({nuc_scf:.12f}) does not match "
            f"integrals.nuclear_repulsion_energy ({nuc_int:.12f})"
        )
        raise ValueError(msg)

    int_emb = _integrals_embedding_fingerprint(integrals)
    scf_emb = getattr(scf_result, "electronic_embedding_fingerprint", None)
    _check_embedding_match(
        scf_emb,
        int_emb,
        context=context,
        target_label="integrals",
    )

    int_hcore = _integrals_core_hamiltonian_fingerprint(integrals)
    scf_hcore = getattr(scf_result, "core_hamiltonian_fingerprint", None)
    if scf_hcore is not None and scf_hcore != int_hcore:
        msg = (
            f"{context} core Hamiltonian fingerprint does not match integrals "
            "(stale geometry, basis, or electronic embedding)"
        )
        raise ValueError(msg)

    pair_fields: list[tuple[str, str]] = [
        ("geometry_fingerprint", "geometry"),
        ("basis_fingerprint", "orbital basis"),
        ("geometry_basis_fingerprint", "geometry/basis"),
    ]
    if check_aux_basis:
        pair_fields.append(("aux_basis_fingerprint", "SCF auxiliary basis"))

    for attr, label in pair_fields:
        scf_val = getattr(scf_result, attr, None)
        int_val = getattr(integrals, attr, None)
        if scf_val is not None and int_val is not None and scf_val != int_val:
            msg = f"{context} {label} fingerprint does not match integrals"
            raise ValueError(msg)

    scf_s_tol = _validate_optional_schwarz_tol(
        getattr(scf_result, "eri_schwarz_tol", None), f"{context}.eri_schwarz_tol"
    )
    int_s_tol = _validate_optional_schwarz_tol(
        getattr(integrals, "eri_schwarz_tol", None), "integrals.eri_schwarz_tol"
    )
    _check_schwarz_tol_match(
        scf_s_tol,
        int_s_tol,
        actual_label=f"{context}.eri_schwarz_tol",
        expected_label="integrals.eri_schwarz_tol",
    )

    if (
        system is not None
        or basis is not None
        or aux_basis is not None
        or check_embedding
        or expected_schwarz_tol is not None
    ):
        validate_integrals_identity(
            integrals,
            system=system,
            basis=basis,
            aux_basis=aux_basis if check_aux_basis else None,
            point_charges=point_charges,
            check_embedding=check_embedding,
            expected_schwarz_tol=expected_schwarz_tol,
            context="integrals",
        )
        validate_scf_identity(
            scf_result,
            system=system,
            basis=basis,
            aux_basis=aux_basis if check_aux_basis else None,
            point_charges=point_charges,
            check_embedding=check_embedding,
            check_aux_basis=check_aux_basis,
            expected_schwarz_tol=expected_schwarz_tol,
            context=context,
        )


def validate_scf_identity(
    scf_result: RHFResult | UHFResult,
    *,
    system: MolecularSystem | None = None,
    basis: BasisSet | None = None,
    aux_basis: BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    check_embedding: bool = True,
    integrals: RIIntegrals | None = None,
    check_aux_basis: bool = True,
    expected_schwarz_tol: float | None = None,
    overlap_tol: float = 1e-10,
    e_nuc_tol: float = 1e-10,
    context: str = "scf_result",
) -> None:
    """Validate that an `RHFResult` or `UHFResult` matches expected model inputs.

    Guards against stale or mismatched geometry, orbital basis, SCF auxiliary
    basis, and electronic point-charge embedding (regardless of
    ``include_nuc_mm``), and rejects missing embedding metadata when an
    embedded calculation is requested.

    Args:
        scf_result: Prebuilt `RHFResult` or `UHFResult`.
        system: Optional expected `MolecularSystem`.
        basis: Optional expected orbital `BasisSet`.
        aux_basis: Optional expected SCF auxiliary `BasisSet`.
        point_charges: Expected classical `PointChargeField` (or ``None`` for
            vacuum) when ``check_embedding`` is ``True``.
        check_embedding: Whether to validate electronic embedding against
            ``point_charges``. Defaults to ``True``.
        integrals: Optional prebuilt `RIIntegrals` to cross-check against
            ``scf_result``.
        check_aux_basis: Whether to validate ``aux_basis_fingerprint`` against
            ``aux_basis`` and ``integrals``. Defaults to ``True``.
        expected_schwarz_tol: Optional expected applied SCF ERI Schwarz
            screening threshold (``0.0`` for unscreened).
        overlap_tol: Maximum allowed absolute difference between overlap
            matrices when ``integrals`` is supplied. Defaults to ``1e-10``.
        e_nuc_tol: Maximum allowed absolute difference between nuclear
            repulsion energies when ``integrals`` is supplied. Defaults to
            ``1e-10``.
        context: Label used in error messages.

    Raises:
        ValueError: If any identity, embedding, or integral pairing check fails.
    """

    if system is not None:
        expected_geom = compute_geometry_fingerprint(system)
        actual_geom = getattr(scf_result, "geometry_fingerprint", None)
        if actual_geom is not None and actual_geom != expected_geom:
            msg = f"{context} geometry fingerprint does not match system"
            raise ValueError(msg)

    if basis is not None:
        expected_basis = compute_basis_fingerprint(basis)
        actual_basis = getattr(scf_result, "basis_fingerprint", None)
        if actual_basis is not None and actual_basis != expected_basis:
            msg = f"{context} orbital basis fingerprint does not match basis"
            raise ValueError(msg)
        if system is not None:
            expected_gb = compute_geometry_basis_fingerprint(system, basis)
            actual_gb = getattr(scf_result, "geometry_basis_fingerprint", None)
            if actual_gb is not None and actual_gb != expected_gb:
                msg = f"{context} geometry/basis fingerprint does not match system and basis"
                raise ValueError(msg)

    if aux_basis is not None and check_aux_basis:
        expected_aux = compute_basis_fingerprint(aux_basis)
        actual_aux = getattr(scf_result, "aux_basis_fingerprint", None)
        if actual_aux is not None and actual_aux != expected_aux:
            msg = f"{context} SCF auxiliary basis fingerprint does not match aux_basis"
            raise ValueError(msg)

    if check_embedding:
        expected_emb = compute_electronic_embedding_fingerprint(point_charges)
        actual_emb = getattr(scf_result, "electronic_embedding_fingerprint", None)
        _check_embedding_match(
            actual_emb,
            expected_emb,
            context=context,
            target_label="requested point_charges",
        )

    exp_s_tol = _validate_optional_schwarz_tol(
        expected_schwarz_tol, "expected_schwarz_tol"
    )
    act_s_tol = _validate_optional_schwarz_tol(
        getattr(scf_result, "eri_schwarz_tol", None), f"{context}.eri_schwarz_tol"
    )
    _check_schwarz_tol_match(
        act_s_tol,
        exp_s_tol,
        actual_label=f"{context}.eri_schwarz_tol",
        expected_label="expected_schwarz_tol",
    )

    if integrals is not None:
        validate_scf_integrals_pair(
            scf_result,
            integrals,
            check_embedding=False,
            check_aux_basis=check_aux_basis,
            expected_schwarz_tol=exp_s_tol,
            overlap_tol=overlap_tol,
            e_nuc_tol=e_nuc_tol,
            context=context,
        )


def validate_rhf_identity(
    rhf_result: RHFResult,
    *,
    system: MolecularSystem | None = None,
    basis: BasisSet | None = None,
    aux_basis: BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    check_embedding: bool = True,
    integrals: RIIntegrals | None = None,
    check_aux_basis: bool = True,
    expected_schwarz_tol: float | None = None,
    overlap_tol: float = 1e-10,
    e_nuc_tol: float = 1e-10,
    context: str = "rhf_result",
) -> None:
    """Validate that a closed-shell `RHFResult` matches expected model inputs."""

    validate_scf_identity(
        rhf_result,
        system=system,
        basis=basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        check_embedding=check_embedding,
        integrals=integrals,
        check_aux_basis=check_aux_basis,
        expected_schwarz_tol=expected_schwarz_tol,
        overlap_tol=overlap_tol,
        e_nuc_tol=e_nuc_tol,
        context=context,
    )


def validate_uhf_identity(
    uhf_result: UHFResult,
    *,
    system: MolecularSystem | None = None,
    basis: BasisSet | None = None,
    aux_basis: BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    check_embedding: bool = True,
    integrals: RIIntegrals | None = None,
    check_aux_basis: bool = True,
    expected_schwarz_tol: float | None = None,
    overlap_tol: float = 1e-10,
    e_nuc_tol: float = 1e-10,
    context: str = "uhf_result",
) -> None:
    """Validate that an open-shell `UHFResult` matches expected model inputs."""

    validate_scf_identity(
        uhf_result,
        system=system,
        basis=basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        check_embedding=check_embedding,
        integrals=integrals,
        check_aux_basis=check_aux_basis,
        expected_schwarz_tol=expected_schwarz_tol,
        overlap_tol=overlap_tol,
        e_nuc_tol=e_nuc_tol,
        context=context,
    )
