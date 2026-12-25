"""QM/MM electrostatic point-charge embedding integrals and gradients."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np

from mlx_atomistic.qc._embedding_metal import (
    EmbeddingBackend,
    compute_point_charge_attraction_metal,
    contract_point_charge_gradients_metal,
    resolve_embedding_backend,
)
from mlx_atomistic.qc._gto_kernels import (
    _IGNORE_FP,
    _check_finite_array,
    _coulomb_r_tensor,
    _tuv_count,
    compute_nuclear_matrix,
)
from mlx_atomistic.qc._spherical import n_cart
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.molecule import (
    BOHR_TO_ANGSTROM,
    MolecularSystem,
    _validate_real_numeric_positions,
)

__all__ = [
    "EmbeddingBackend",
    "PointChargeField",
    "compute_point_charge_attraction",
    "contract_point_charge_gradients",
    "nuclear_mm_repulsion_energy",
    "nuclear_mm_repulsion_gradients",
]

_MM_PAIR_SCRATCH_CAP_BYTES = 32 << 20


def _as_real_f64_copy(value: object, name: str) -> np.ndarray:
    raw = _validate_real_numeric_positions(value, name)
    return np.array(raw, dtype=np.float64, copy=True, order="C")


def _rebuild_point_charge_field(
    cls: type[PointChargeField],
    values: dict[str, object],
) -> PointChargeField:
    """Rebuild a pickled or copied PointChargeField through its validating constructor."""

    return cls(**values)


@dataclass(frozen=True)
class PointChargeField:
    """Immutable classical point-charge field for QM/MM electrostatic embedding.

    All coordinate and charge arrays are defensively copied, C-contiguous, and
    marked read-only float64 arrays. Empty fields with ``n_charges == 0`` are
    allowed.

    Attributes:
        coords_bohr: Read-only float64 coordinates of shape ``(n_mm, 3)`` in
            Bohr.
        charges: Read-only float64 point charges of shape ``(n_mm,)`` in
            elementary charge units ``e``.
        include_nuc_mm: Whether the nuclear-MM Coulomb interaction
            ``sum_{A, M} Z_A q_M / |R_A - R_M|`` is included in QM energies and
            gradients. Set to ``False`` when an external MM engine owns
            nuclear-MM electrostatics.
    """

    coords_bohr: np.ndarray
    charges: np.ndarray
    include_nuc_mm: bool = True

    def __reduce__(self) -> tuple[object, ...]:
        """Rebuild through the validating constructor on pickle and deepcopy."""

        return (
            _rebuild_point_charge_field,
            (type(self), {f.name: getattr(self, f.name) for f in fields(self)}),
        )

    def __post_init__(self) -> None:
        if not isinstance(self.include_nuc_mm, bool):
            msg = f"include_nuc_mm must be a bool, got {self.include_nuc_mm!r}"
            raise ValueError(msg)

        coords = _as_real_f64_copy(self.coords_bohr, "coords_bohr")
        if coords.ndim != 2 or coords.shape[1] != 3:
            msg = f"coords_bohr must have shape (n_mm, 3), got {coords.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(coords)):
            msg = "coords_bohr must contain only finite values"
            raise ValueError(msg)

        charges = _as_real_f64_copy(self.charges, "charges")
        if charges.ndim != 1:
            msg = f"charges must be a 1D array of shape (n_mm,), got {charges.shape}"
            raise ValueError(msg)
        if charges.shape[0] != coords.shape[0]:
            msg = (
                f"charges length ({charges.shape[0]}) must match "
                f"coords_bohr row count ({coords.shape[0]})"
            )
            raise ValueError(msg)
        if not np.all(np.isfinite(charges)):
            msg = "charges must contain only finite values"
            raise ValueError(msg)

        coords.setflags(write=False)
        charges.setflags(write=False)
        object.__setattr__(self, "coords_bohr", coords)
        object.__setattr__(self, "charges", charges)

    def __eq__(self, other: object) -> bool:
        """Compare two `PointChargeField` instances by exact value equality."""

        if not isinstance(other, PointChargeField):
            return NotImplemented
        return (
            self.include_nuc_mm == other.include_nuc_mm
            and np.array_equal(self.coords_bohr, other.coords_bohr)
            and np.array_equal(self.charges, other.charges)
        )

    @property
    def n_charges(self) -> int:
        """Return the number of classical point charges."""

        return int(self.charges.shape[0])

    @classmethod
    def from_positions(
        cls,
        coords: Sequence[Sequence[float]] | np.ndarray,
        charges: Sequence[float] | np.ndarray,
        *,
        unit: str = "bohr",
        include_nuc_mm: bool = True,
    ) -> PointChargeField:
        """Construct a `PointChargeField` from coordinates and charges.

        Args:
            coords: Array-like coordinates of shape ``(n_mm, 3)`` (or an empty
                sequence when ``charges`` is also empty).
            charges: Array-like point charges of shape ``(n_mm,)`` in
                elementary charge units ``e``.
            unit: Coordinate length unit, either ``"bohr"`` or ``"angstrom"``.
                Defaults to ``"bohr"``.
            include_nuc_mm: Whether to include nuclear-MM Coulomb repulsion in
                QM energies and gradients. Defaults to ``True``.

        Returns:
            A validated, immutable `PointChargeField` in Bohr.

        Raises:
            ValueError: If ``unit``, ``coords``, ``charges``, or
                ``include_nuc_mm`` are invalid or have mismatched lengths.
        """

        if not isinstance(unit, str):
            msg = f"unit must be 'bohr' or 'angstrom', got {unit!r}"
            raise ValueError(msg)
        unit_key = unit.strip().lower()
        if unit_key not in {"bohr", "angstrom"}:
            msg = f"unit must be 'bohr' or 'angstrom', got {unit!r}"
            raise ValueError(msg)

        raw_coords = _validate_real_numeric_positions(coords, "coords")
        raw_charges = _validate_real_numeric_positions(charges, "charges")
        coords_arr = np.asarray(raw_coords, dtype=np.float64)
        charges_arr = np.asarray(raw_charges, dtype=np.float64)
        if coords_arr.ndim == 1 and coords_arr.size == 0 and charges_arr.size == 0:
            coords_arr = np.empty((0, 3), dtype=np.float64)
        if unit_key == "angstrom":
            with np.errstate(over="ignore"):
                coords_arr = coords_arr / BOHR_TO_ANGSTROM
        return cls(
            coords_bohr=coords_arr,
            charges=charges_arr,
            include_nuc_mm=include_nuc_mm,
        )

    @classmethod
    def from_angstrom(
        cls,
        coords_angstrom: Sequence[Sequence[float]] | np.ndarray,
        charges: Sequence[float] | np.ndarray,
        *,
        include_nuc_mm: bool = True,
    ) -> PointChargeField:
        """Construct a `PointChargeField` from Angstrom coordinates.

        Args:
            coords_angstrom: Array-like coordinates of shape ``(n_mm, 3)`` in
                Angstrom.
            charges: Array-like point charges of shape ``(n_mm,)`` in
                elementary charge units ``e``.
            include_nuc_mm: Whether to include nuclear-MM Coulomb repulsion in
                QM energies and gradients. Defaults to ``True``.

        Returns:
            A validated, immutable `PointChargeField` in Bohr.

        Raises:
            ValueError: If coordinates, charges, or flags are invalid.
        """

        return cls.from_positions(
            coords_angstrom,
            charges,
            unit="angstrom",
            include_nuc_mm=include_nuc_mm,
        )


def nuclear_mm_repulsion_energy(
    system: MolecularSystem,
    field: PointChargeField,
) -> float:
    """Compute the nuclear-MM Coulomb interaction energy in Hartree.

    Evaluates ``sum_{A, M} Z_A q_M / |R_A - R_M|`` when
    ``field.include_nuc_mm`` is ``True``, or returns ``0.0`` when
    ``field.include_nuc_mm`` is ``False`` or ``field.n_charges == 0``.

    Args:
        system: Validated QM `MolecularSystem` in Bohr.
        field: Validated classical `PointChargeField` in Bohr.

    Returns:
        Nuclear-MM Coulomb energy in Hartree.

    Raises:
        ValueError: If ``system`` or ``field`` has an invalid type, any QM
            nucleus coincides with an MM point charge when
            ``field.include_nuc_mm`` is ``True``, or distances or energy are
            non-finite.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if not isinstance(field, PointChargeField):
        msg = f"field must be a PointChargeField, got {type(field).__name__}"
        raise ValueError(msg)
    if not field.include_nuc_mm or field.n_charges == 0:
        return 0.0

    coords_qm = system.positions_bohr
    z_qm = np.asarray(system.atomic_numbers, dtype=np.float64)
    coords_mm = field.coords_bohr
    q_mm = field.charges
    n_qm = system.n_atoms
    n_mm = field.n_charges

    chunk = max(1, _MM_PAIR_SCRATCH_CAP_BYTES // max(1, 32 * n_qm))
    energy = 0.0
    with np.errstate(**_IGNORE_FP):
        for m0 in range(0, n_mm, chunk):
            m1 = min(n_mm, m0 + chunk)
            deltas = coords_qm[:, None, :] - coords_mm[None, m0:m1, :]
            dists = np.linalg.norm(deltas, axis=2)
            if np.any(dists == 0.0):
                msg = "Coincident QM nucleus and MM point charge are not allowed"
                raise ValueError(msg)
            if not np.all(np.isfinite(dists)):
                msg = "QM-MM distances must be finite"
                raise ValueError(msg)
            energy += float(np.sum((z_qm[:, None] * q_mm[None, m0:m1]) / dists))

    if not np.isfinite(energy):
        msg = "nuclear-MM repulsion energy must be finite"
        raise ValueError(msg)
    return energy


def nuclear_mm_repulsion_gradients(
    system: MolecularSystem,
    field: PointChargeField,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact QM and MM gradients of nuclear-MM Coulomb repulsion.

    Returns zero arrays of shapes ``(n_atoms, 3)`` and ``(n_mm, 3)`` when
    ``field.include_nuc_mm`` is ``False`` or ``field.n_charges == 0``.

    Args:
        system: Validated QM `MolecularSystem` in Bohr.
        field: Validated classical `PointChargeField` in Bohr.

    Returns:
        Tuple ``(grad_qm, grad_mm)`` of contiguous float64 arrays with shapes
        ``(n_atoms, 3)`` and ``(n_mm, 3)`` in Hartree/bohr.

    Raises:
        ValueError: If ``system`` or ``field`` has an invalid type, any QM
            nucleus coincides with an MM point charge when
            ``field.include_nuc_mm`` is ``True``, or gradients are non-finite.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if not isinstance(field, PointChargeField):
        msg = f"field must be a PointChargeField, got {type(field).__name__}"
        raise ValueError(msg)

    n_qm = system.n_atoms
    n_mm = field.n_charges
    grad_qm = np.zeros((n_qm, 3), dtype=np.float64)
    grad_mm = np.zeros((n_mm, 3), dtype=np.float64)
    if not field.include_nuc_mm or n_mm == 0:
        return grad_qm, grad_mm

    coords_qm = system.positions_bohr
    z_qm = np.asarray(system.atomic_numbers, dtype=np.float64)
    coords_mm = field.coords_bohr
    q_mm = field.charges

    chunk = max(1, _MM_PAIR_SCRATCH_CAP_BYTES // max(1, 64 * n_qm))
    with np.errstate(**_IGNORE_FP):
        for m0 in range(0, n_mm, chunk):
            m1 = min(n_mm, m0 + chunk)
            deltas = coords_qm[:, None, :] - coords_mm[None, m0:m1, :]
            dists = np.linalg.norm(deltas, axis=2)
            if np.any(dists == 0.0):
                msg = "Coincident QM nucleus and MM point charge are not allowed"
                raise ValueError(msg)
            if not np.all(np.isfinite(dists)):
                msg = "QM-MM distances must be finite"
                raise ValueError(msg)
            unit = deltas / dists[:, :, None]
            mag = (z_qm[:, None] * q_mm[None, m0:m1] / dists) / dists
            pair_grad = -mag[:, :, None] * unit
            _check_finite_array(pair_grad, "nuclear_mm_repulsion_gradients")
            grad_qm += np.sum(pair_grad, axis=1)
            grad_mm[m0:m1] = -np.sum(pair_grad, axis=0)

    _check_finite_array(grad_qm, "nuclear_mm_repulsion_gradients")
    _check_finite_array(grad_mm, "nuclear_mm_repulsion_gradients")
    return grad_qm, grad_mm


def compute_point_charge_attraction(
    field: PointChargeField,
    basis: BasisSet,
    *,
    backend: EmbeddingBackend = "auto",
) -> np.ndarray:
    """Compute the symmetric float64 AO point-charge attraction matrix ``V_mm``.

    Evaluates ``V_mm[mu, nu] = -sum_M q_M <mu | 1 / |r - R_M| | nu>`` using the
    exact McMurchie-Davidson nuclear attraction kernel on CPU or the scaled
    double-float Hermite Metal GPU kernel.

    Args:
        field: Validated classical `PointChargeField` in Bohr.
        basis: Validated orbital `BasisSet` instance.
        backend: Execution backend, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.

    Returns:
        Contiguous symmetric float64 matrix of shape ``(n_ao, n_ao)`` in
        Hartree.

    Raises:
        ValueError: If ``field``, ``basis``, or ``backend`` has an invalid
            type or value, or integral evaluation produces non-finite values.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    if not isinstance(field, PointChargeField):
        msg = f"field must be a PointChargeField, got {type(field).__name__}"
        raise ValueError(msg)
    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    resolved = resolve_embedding_backend(backend, n_ao=basis.n_ao, n_mm=field.n_charges)
    if field.n_charges == 0:
        return np.zeros((basis.n_ao, basis.n_ao), dtype=np.float64)
    if resolved == "metal":
        return compute_point_charge_attraction_metal(field, basis)
    return compute_nuclear_matrix(field.charges, field.coords_bohr, basis)  # type: ignore[arg-type]


def contract_point_charge_gradients(
    system: MolecularSystem,
    basis: BasisSet,
    field: PointChargeField,
    density: np.ndarray,
    *,
    backend: EmbeddingBackend = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Contract electronic point-charge attraction derivatives with a density.

    Computes both the QM nuclear Pulay contribution
    ``d/dR_A Tr(P * V_mm)`` (basis-function center derivatives on QM atoms) and
    the MM Hellmann-Feynman contribution ``d/dR_M Tr(P * V_mm)`` (operator
    derivatives on MM point charges) on the fly without materializing dense
    derivative tensors.

    Args:
        system: Target QM `MolecularSystem` in Bohr.
        basis: Validated orbital `BasisSet` bound to ``system``.
        field: Validated classical `PointChargeField` in Bohr.
        density: Symmetric AO density matrix ``P`` of shape ``(n_ao, n_ao)``.
        backend: Execution backend, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.

    Returns:
        Tuple ``(grad_qm, grad_mm)`` of contiguous float64 arrays with shapes
        ``(n_atoms, 3)`` and ``(n_mm, 3)`` in Hartree/bohr satisfying
        translational invariance ``sum(grad_qm) + sum(grad_mm) == 0`` to
        float64 precision on CPU and FP32 tolerance on Metal.

    Raises:
        ValueError: If any argument is invalid, mismatched, or produces
            non-finite gradient values.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    from mlx_atomistic.qc._gto_grad_kernels import (
        _NUC_GRAD_SCRATCH_CAP_BYTES,
        _build_pair_e3d_and_grad_small,
        _collect_ao_pair_batch_grad,
        _expand_basis_grad,
        _group_shell_pairs_by_l_grad,
        _tuv_add_table_shifted,
    )
    from mlx_atomistic.qc.integrals import (
        _as_real_f64_contiguous,
        _validate_basis_matches_system,
    )

    _validate_basis_matches_system(system, basis, "basis")
    if not isinstance(field, PointChargeField):
        msg = f"field must be a PointChargeField, got {type(field).__name__}"
        raise ValueError(msg)

    n_atoms = system.n_atoms
    n_mm = field.n_charges
    n_ao = basis.n_ao
    d_raw = _as_real_f64_contiguous(density, "density")
    if d_raw.shape != (n_ao, n_ao):
        msg = f"density must have shape {(n_ao, n_ao)}, got {d_raw.shape}"
        raise ValueError(msg)
    _check_finite_array(d_raw, "density")
    resolved = resolve_embedding_backend(backend, n_ao=n_ao, n_mm=n_mm)

    grad_qm = np.zeros((n_atoms, 3), dtype=np.float64)
    grad_mm = np.zeros((n_mm, 3), dtype=np.float64)
    if n_mm == 0:
        return grad_qm, grad_mm
    if resolved == "metal":
        return contract_point_charge_gradients_metal(system, basis, field, d_raw)

    d_mat = np.ascontiguousarray(0.5 * d_raw + 0.5 * d_raw.T, dtype=np.float64)
    q_mm = field.charges
    coords_mm = field.coords_bohr
    subs = _expand_basis_grad(basis)
    buckets = _group_shell_pairs_by_l_grad(subs)

    for (l_a, l_b), pairs in buckets.items():
        l_ab = l_a + l_b
        n_tuv1 = _tuv_count(l_ab + 1)
        n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
        n_ab = n_fa * n_fb
        shift_idx = [
            _tuv_add_table_shifted(l_ab, 0, axis, bra_exact_deg=False, ket_exact_deg=True)[:, 0]
            for axis in range(3)
        ]

        n_ca = n_cart(l_a)
        n_cb = n_cart(l_b)
        bytes_per_pp = max(
            1,
            24 * n_tuv1 * min(n_mm, 64) + 32 * n_ca * n_cb * n_tuv1,
        )
        max_pp = max(1, _NUC_GRAD_SCRATCH_CAP_BYTES // bytes_per_pp)
        sp_idx = 0
        while sp_idx < len(pairs):
            chunk_pairs: list[tuple[int, int]] = []
            pp_est = 0
            while sp_idx < len(pairs):
                ia_sh, ib_sh = pairs[sp_idx]
                n_pp = subs[ia_sh].exponents.size * subs[ib_sh].exponents.size
                if chunk_pairs and pp_est + n_pp > max_pp:
                    break
                chunk_pairs.append((ia_sh, ib_sh))
                pp_est += n_pp
                sp_idx += 1

            kept, starts, alpha_all, beta_all, p, p_pos, pa, pb, k_ab, c_ab = (
                _collect_ao_pair_batch_grad(subs, chunk_pairs, l_a, l_b, screen_tol=0.0)
            )
            if not kept:
                continue
            n_p = p.shape[0]
            n_sp = len(kept)
            e_3d, e_3d_ds, mask_bra = _build_pair_e3d_and_grad_small(
                l_a,
                l_b,
                alpha_all,
                beta_all,
                p,
                pa,
                pb,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )

            d_sp = np.empty((n_sp, n_ab), dtype=np.float64)
            counts = np.empty(n_sp, dtype=np.intp)
            for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                sa, sb = subs[ia_sh], subs[ib_sh]
                weight = 1.0 if ia_sh == ib_sh else 2.0
                d_sp[k_sp] = weight * d_mat[
                    sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop
                ].ravel()
                p_end = int(starts[k_sp + 1]) if k_sp + 1 < n_sp else n_p
                counts[k_sp] = p_end - int(starts[k_sp])
            d_prim = np.repeat(d_sp, counts, axis=0)

            with np.errstate(**_IGNORE_FP):
                pref = (2.0 * math.pi / p) * k_ab * c_ab
                ed_prim = np.einsum("pm,pmt->pt", d_prim, e_3d) * pref[:, None]
                eds_prim = np.einsum("pm,gpmt->gpt", d_prim, e_3d_ds) * pref[None, :, None]

            r_mm_sum = np.zeros((n_tuv1, n_p), dtype=np.float64)
            g_c_sum_per_prim = np.zeros((n_p, 3), dtype=np.float64)
            mm_chunk = max(1, _NUC_GRAD_SCRATCH_CAP_BYTES // max(1, 24 * n_tuv1 * n_p))
            for m0 in range(0, n_mm, mm_chunk):
                m1 = min(n_mm, m0 + mm_chunk)
                bm = m1 - m0
                disp = (p_pos[:, None, :] - coords_mm[None, m0:m1, :]).reshape(n_p * bm, 3)
                rho = np.repeat(p, bm)
                r_blk = _coulomb_r_tensor(l_ab + 1, rho, disp).reshape(n_tuv1, n_p, bm)
                with np.errstate(**_IGNORE_FP):
                    r_mm_sum -= np.tensordot(r_blk, q_mm[m0:m1], axes=([2], [0]))
                    for axis in range(3):
                        r_shift = r_blk[shift_idx[axis]]
                        contrib_pm = np.einsum("pt,tpm->pm", ed_prim, r_shift) * q_mm[None, m0:m1]
                        grad_mm[m0:m1, axis] += np.sum(contrib_pm, axis=0)
                        g_c_sum_per_prim[:, axis] += np.sum(contrib_pm, axis=1)

            with np.errstate(**_IGNORE_FP):
                g_small_prim = np.einsum("gpt,tp->pg", eds_prim, r_mm_sum)
                g_a_prim = np.where(
                    mask_bra[:, None],
                    g_small_prim,
                    -(g_small_prim + g_c_sum_per_prim),
                )
            g_a_sh = np.add.reduceat(g_a_prim, starts, axis=0)
            g_c_sh = np.add.reduceat(g_c_sum_per_prim, starts, axis=0)
            g_b_sh = -(g_a_sh + g_c_sh)
            for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                grad_qm[subs[ia_sh].atom_index] += g_a_sh[k_sp]
                grad_qm[subs[ib_sh].atom_index] += g_b_sh[k_sp]

    _check_finite_array(grad_qm, "point_charge_qm_gradient")
    _check_finite_array(grad_mm, "point_charge_mm_gradient")
    return grad_qm, grad_mm
