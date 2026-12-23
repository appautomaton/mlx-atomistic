"""Resolution-of-the-identity integral containers and factor builders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg

_SYMMETRY_TOL = 1e-10
_CHECK_CHUNK = 64


def _as_real_f64_contiguous(value: np.ndarray, name: str) -> np.ndarray:
    if np.iscomplexobj(value):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    arr = np.asarray(value)
    if arr.dtype == np.bool_:
        msg = f"{name} must be numeric, not boolean"
        raise ValueError(msg)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _check_matrix_finite_and_symmetric(
    matrix: np.ndarray,
    name: str,
    *,
    tol: float = _SYMMETRY_TOL,
) -> None:
    if not np.all(np.isfinite(matrix)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    asym = float(np.max(np.abs(matrix - matrix.T)))
    if asym > tol:
        msg = f"{name} must be symmetric within {tol:.1e}, got max asymmetry {asym:.3e}"
        raise ValueError(msg)


def _check_chunked_finite_and_symmetric(
    tensor: np.ndarray,
    name: str,
    *,
    tol: float = _SYMMETRY_TOL,
    chunk: int = _CHECK_CHUNK,
) -> None:
    n_aux = tensor.shape[0]
    for p0 in range(0, n_aux, chunk):
        blk = tensor[p0 : p0 + chunk]
        if not np.all(np.isfinite(blk)):
            msg = f"{name} must contain only finite values"
            raise ValueError(msg)
        asym = float(np.max(np.abs(blk - blk.transpose(0, 2, 1))))
        if asym > tol:
            msg = f"{name} slices must be symmetric within {tol:.1e}, got {asym:.3e}"
            raise ValueError(msg)


def _symmetrize_tensor_inplace(tensor: np.ndarray, *, chunk: int = _CHECK_CHUNK) -> None:
    n_aux = tensor.shape[0]
    for p0 in range(0, n_aux, chunk):
        blk = tensor[p0 : p0 + chunk]
        sym = 0.5 * (blk + blk.transpose(0, 2, 1))
        tensor[p0 : p0 + chunk] = sym


def build_ri_b_tensor(
    metric_2c: np.ndarray,
    eri_3c: np.ndarray,
    *,
    lindep: float = 1e-12,
) -> np.ndarray:
    """Build the three-center RI factor ``B = J^{-1/2} (P|mu nu)`` in float64.

    Uses lower Cholesky factorization and a triangular solve as the fast path.
    Falls back to symmetric eigendecomposition when ``metric_2c`` is indefinite,
    singular, or ill-conditioned relative to ``lindep``.

    Args:
        metric_2c: Symmetric two-center metric of shape ``(n_aux, n_aux)``.
        eri_3c: Three-center electron repulsion integrals of shape
            ``(n_aux, n_ao, n_ao)`` with symmetric ``(n_ao, n_ao)`` slices.
        lindep: Eigenvalue cutoff used by the eigendecomposition fallback and
            Cholesky conditioning guard. Defaults to ``1e-12``.

    Returns:
        Contiguous float64 array ``B`` with shape ``(n_aux_eff, n_ao, n_ao)``.

    Raises:
        ValueError: If inputs have invalid shapes, non-finite values, asymmetry
            above ``1e-10``, negative ``lindep``, or no eigenvalues above
            ``lindep``.
    """

    if isinstance(lindep, bool) or not isinstance(lindep, (int, float, np.number)):
        msg = f"lindep must be a real nonnegative number, got {lindep!r}"
        raise ValueError(msg)
    if isinstance(lindep, (complex, np.complexfloating)):
        msg = "lindep must be real-valued"
        raise ValueError(msg)
    lindep_val = float(lindep)
    if not np.isfinite(lindep_val) or lindep_val < 0.0:
        msg = f"lindep must be finite and nonnegative, got {lindep!r}"
        raise ValueError(msg)

    j2c = _as_real_f64_contiguous(metric_2c, "metric_2c")
    eri = _as_real_f64_contiguous(eri_3c, "eri_3c")
    if j2c.ndim != 2 or j2c.shape[0] != j2c.shape[1] or j2c.shape[0] < 1:
        msg = f"metric_2c must have square shape (n_aux, n_aux) with n_aux >= 1, got {j2c.shape}"
        raise ValueError(msg)
    n_aux = j2c.shape[0]
    if eri.ndim != 3 or eri.shape[0] != n_aux or eri.shape[1] != eri.shape[2] or eri.shape[1] < 1:
        msg = (
            f"eri_3c must have shape ({n_aux}, n_ao, n_ao) with n_ao >= 1, got {eri.shape}"
        )
        raise ValueError(msg)
    n_ao = eri.shape[1]

    _check_matrix_finite_and_symmetric(j2c, "metric_2c")
    _check_chunked_finite_and_symmetric(eri, "eri_3c")
    j2c_sym = 0.5 * (j2c + j2c.T)
    eri_2d = eri.reshape(n_aux, n_ao * n_ao)

    use_eigh = bool(np.any(np.diag(j2c_sym) <= 0.0))
    b_2d: np.ndarray | None = None
    if not use_eigh:
        try:
            chol = scipy.linalg.cholesky(j2c_sym, lower=True, check_finite=False)
        except scipy.linalg.LinAlgError:
            use_eigh = True
        else:
            diag_chol = np.diag(chol)
            if lindep_val > 0.0 and bool(np.any(diag_chol <= np.sqrt(lindep_val))):
                use_eigh = True
            else:
                b_2d = scipy.linalg.solve_triangular(
                    chol,
                    eri_2d,
                    lower=True,
                    check_finite=False,
                )

    if use_eigh or b_2d is None:
        evals, evecs = scipy.linalg.eigh(j2c_sym, check_finite=False)
        keep = evals > lindep_val
        if not np.any(keep):
            msg = f"all metric_2c eigenvalues fall at or below lindep={lindep_val:.3e}"
            raise ValueError(msg)
        inv_sqrt = 1.0 / np.sqrt(evals[keep])
        projector = inv_sqrt[:, None] * evecs[:, keep].T
        b_2d = projector @ eri_2d

    b_tensor = np.ascontiguousarray(b_2d.reshape(-1, n_ao, n_ao), dtype=np.float64)
    _symmetrize_tensor_inplace(b_tensor)
    return b_tensor


@dataclass(frozen=True)
class RIIntegrals:
    """One-electron and three-center RI integrals in float64 atomic units.

    Attributes:
        overlap: Symmetric AO overlap matrix of shape ``(n_ao, n_ao)``.
        kinetic: Symmetric AO kinetic energy matrix of shape ``(n_ao, n_ao)``.
        nuclear: Symmetric AO nuclear attraction matrix of shape ``(n_ao, n_ao)``.
        b_tensor: Three-center RI factor for SCF of shape ``(n_aux, n_ao, n_ao)``.
        nuclear_repulsion_energy: Nuclear-nuclear repulsion energy in Hartree.
        n_electrons: Total number of electrons.
        b_tensor_mp2: Optional RI factor dedicated to MP2 of shape
            ``(n_aux_mp2, n_ao, n_ao)``.
    """

    overlap: np.ndarray
    kinetic: np.ndarray
    nuclear: np.ndarray
    b_tensor: np.ndarray
    nuclear_repulsion_energy: float
    n_electrons: int
    b_tensor_mp2: np.ndarray | None = None

    def __post_init__(self) -> None:
        overlap = _as_real_f64_contiguous(self.overlap, "overlap")
        kinetic = _as_real_f64_contiguous(self.kinetic, "kinetic")
        nuclear = _as_real_f64_contiguous(self.nuclear, "nuclear")
        b_tensor = _as_real_f64_contiguous(self.b_tensor, "b_tensor")

        if overlap.ndim != 2 or overlap.shape[0] != overlap.shape[1] or overlap.shape[0] < 1:
            msg = f"overlap must have square shape (n_ao, n_ao) with n_ao >= 1, got {overlap.shape}"
            raise ValueError(msg)
        n_ao = overlap.shape[0]
        if kinetic.shape != (n_ao, n_ao):
            msg = f"kinetic must have shape {(n_ao, n_ao)}, got {kinetic.shape}"
            raise ValueError(msg)
        if nuclear.shape != (n_ao, n_ao):
            msg = f"nuclear must have shape {(n_ao, n_ao)}, got {nuclear.shape}"
            raise ValueError(msg)
        if (
            b_tensor.ndim != 3
            or b_tensor.shape[0] < 1
            or b_tensor.shape[1:] != (n_ao, n_ao)
        ):
            msg = (
                f"b_tensor must have shape (n_aux, {n_ao}, {n_ao}) with n_aux >= 1, "
                f"got {b_tensor.shape}"
            )
            raise ValueError(msg)

        _check_matrix_finite_and_symmetric(overlap, "overlap")
        _check_matrix_finite_and_symmetric(kinetic, "kinetic")
        _check_matrix_finite_and_symmetric(nuclear, "nuclear")
        _check_chunked_finite_and_symmetric(b_tensor, "b_tensor")

        b_mp2: np.ndarray | None = None
        if self.b_tensor_mp2 is not None:
            b_mp2 = _as_real_f64_contiguous(self.b_tensor_mp2, "b_tensor_mp2")
            if b_mp2.ndim != 3 or b_mp2.shape[0] < 1 or b_mp2.shape[1:] != (n_ao, n_ao):
                msg = (
                    f"b_tensor_mp2 must have shape (n_aux_mp2, {n_ao}, {n_ao}) with "
                    f"n_aux_mp2 >= 1, got {b_mp2.shape}"
                )
                raise ValueError(msg)
            _check_chunked_finite_and_symmetric(b_mp2, "b_tensor_mp2")

        if isinstance(self.nuclear_repulsion_energy, bool) or not isinstance(
            self.nuclear_repulsion_energy, (int, float, np.number)
        ):
            msg = (
                "nuclear_repulsion_energy must be a finite real number, "
                f"got {self.nuclear_repulsion_energy!r}"
            )
            raise ValueError(msg)
        if isinstance(self.nuclear_repulsion_energy, (complex, np.complexfloating)):
            msg = "nuclear_repulsion_energy must be real-valued"
            raise ValueError(msg)
        e_nuc = float(self.nuclear_repulsion_energy)
        if not np.isfinite(e_nuc):
            msg = f"nuclear_repulsion_energy must be finite, got {e_nuc!r}"
            raise ValueError(msg)

        if isinstance(self.n_electrons, bool) or not isinstance(
            self.n_electrons, (int, np.integer)
        ):
            msg = f"n_electrons must be an integer, got {self.n_electrons!r}"
            raise ValueError(msg)
        n_elec = int(self.n_electrons)
        if n_elec < 1:
            msg = f"n_electrons must be at least 1, got {n_elec}"
            raise ValueError(msg)

        object.__setattr__(self, "overlap", overlap)
        object.__setattr__(self, "kinetic", kinetic)
        object.__setattr__(self, "nuclear", nuclear)
        object.__setattr__(self, "b_tensor", b_tensor)
        object.__setattr__(self, "nuclear_repulsion_energy", e_nuc)
        object.__setattr__(self, "n_electrons", n_elec)
        object.__setattr__(self, "b_tensor_mp2", b_mp2)

    @property
    def n_ao(self) -> int:
        """Return the number of atomic orbital basis functions."""

        return int(self.overlap.shape[0])

    @property
    def n_aux(self) -> int:
        """Return the number of SCF auxiliary basis functions."""

        return int(self.b_tensor.shape[0])

    @property
    def n_aux_mp2(self) -> int:
        """Return the number of auxiliary basis functions used for MP2."""

        if self.b_tensor_mp2 is not None:
            return int(self.b_tensor_mp2.shape[0])
        return int(self.b_tensor.shape[0])

    @classmethod
    def from_metric(
        cls,
        overlap: np.ndarray,
        kinetic: np.ndarray,
        nuclear: np.ndarray,
        metric_2c: np.ndarray,
        eri_3c: np.ndarray,
        *,
        nuclear_repulsion_energy: float,
        n_electrons: int,
        lindep: float = 1e-12,
        metric_2c_mp2: np.ndarray | None = None,
        eri_3c_mp2: np.ndarray | None = None,
    ) -> RIIntegrals:
        """Construct `RIIntegrals` by factoring raw two- and three-center integrals.

        Args:
            overlap: AO overlap matrix ``(n_ao, n_ao)``.
            kinetic: AO kinetic energy matrix ``(n_ao, n_ao)``.
            nuclear: AO nuclear attraction matrix ``(n_ao, n_ao)``.
            metric_2c: Two-center metric matrix for SCF ``(n_aux, n_aux)``.
            eri_3c: Three-center integrals for SCF ``(n_aux, n_ao, n_ao)``.
            nuclear_repulsion_energy: Nuclear repulsion energy in Hartree.
            n_electrons: Total number of electrons.
            lindep: Eigenvalue cutoff passed to `build_ri_b_tensor`.
            metric_2c_mp2: Optional two-center metric matrix for MP2.
            eri_3c_mp2: Optional three-center integrals for MP2.

        Returns:
            A validated `RIIntegrals` instance.

        Raises:
            ValueError: If only one of ``metric_2c_mp2`` and ``eri_3c_mp2`` is
                supplied, or if any integral validation fails.
        """

        if (metric_2c_mp2 is None) != (eri_3c_mp2 is None):
            msg = "metric_2c_mp2 and eri_3c_mp2 must both be provided or both be None"
            raise ValueError(msg)
        b_tensor = build_ri_b_tensor(metric_2c, eri_3c, lindep=lindep)
        b_tensor_mp2: np.ndarray | None = None
        if metric_2c_mp2 is not None and eri_3c_mp2 is not None:
            b_tensor_mp2 = build_ri_b_tensor(metric_2c_mp2, eri_3c_mp2, lindep=lindep)
        return cls(
            overlap=overlap,
            kinetic=kinetic,
            nuclear=nuclear,
            b_tensor=b_tensor,
            nuclear_repulsion_energy=nuclear_repulsion_energy,
            n_electrons=n_electrons,
            b_tensor_mp2=b_tensor_mp2,
        )
