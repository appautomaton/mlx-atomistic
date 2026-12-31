"""Common base of force terms whose energy depends on edge vectors alone."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell
from mlx_atomistic.nonbonded import normalize_molecule_ids
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA

_EV_TO_KJ_HI_F32 = float(np.float32(EV_TO_KJ_MOL_CODATA))
_EV_TO_KJ_LO_F32 = float(np.float32(EV_TO_KJ_MOL_CODATA - _EV_TO_KJ_HI_F32))


def _df_two_sum(a: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _df_add(
    a_hi: mx.array, a_lo: mx.array, b_hi: mx.array, b_lo: mx.array
) -> tuple[mx.array, mx.array]:
    s_hi, s_lo = _df_two_sum(a_hi, b_hi)
    t_hi, t_lo = _df_two_sum(a_lo, b_lo)
    s_lo = s_lo + t_hi
    s_hi, s_lo = _df_two_sum(s_hi, s_lo)
    s_lo = s_lo + t_lo
    return _df_two_sum(s_hi, s_lo)


def _sum_scaled_compensated(energies: mx.array, dtype: mx.Dtype) -> mx.array:
    """Sum atomic energies with double-float accuracy on device and scale to kJ/mol."""

    if dtype == mx.float64:
        return mx.sum(energies) * mx.array(EV_TO_KJ_MOL_CODATA, dtype=mx.float64)
    hi = energies.astype(mx.float32).reshape(-1)
    n = hi.shape[0]
    if n == 0:
        return mx.array(0.0, dtype=dtype)
    lo = mx.zeros_like(hi)
    while n > 1:
        half = n // 2
        s_hi, s_lo = _df_add(hi[:half], lo[:half], hi[half : 2 * half], lo[half : 2 * half])
        if n % 2 == 1:
            hi = mx.concatenate([s_hi, hi[-1:]], axis=0)
            lo = mx.concatenate([s_lo, lo[-1:]], axis=0)
        else:
            hi, lo = s_hi, s_lo
        n = hi.shape[0]
    # Multiply (hi + lo) by (_EV_TO_KJ_HI_F32 + _EV_TO_KJ_LO_F32) in double-float.
    k_hi = mx.array(_EV_TO_KJ_HI_F32, dtype=mx.float32)
    k_lo = mx.array(_EV_TO_KJ_LO_F32, dtype=mx.float32)
    # Dekker split for exact float32 product hi * k_hi without FMA dependency.
    split = mx.array(4097.0, dtype=mx.float32)
    p = hi * k_hi
    ca = split * hi
    a1 = ca - (ca - hi)
    a2 = hi - a1
    cb = split * k_hi
    b1 = cb - (cb - k_hi)
    b2 = k_hi - b1
    err = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2
    p_lo = err + hi * k_lo + lo * k_hi
    res_hi, _ = _df_two_sum(p, p_lo)
    return res_hi[0].astype(dtype)


@mx.custom_function
def _from_host(value: mx.array, *sources: mx.array) -> mx.array:
    """Return ``value`` and record that it depends on ``sources``."""

    del sources
    return value


def _refuse_gradient(*_: object) -> None:
    # The graph is built on the host, so MLX would silently return a zero gradient here.
    raise RuntimeError(
        "this force term cannot be differentiated by MLX, use energy_forces_virial instead"
    )


_from_host.vjp(_refuse_gradient)
_from_host.jvp(_refuse_gradient)


class EdgeForceTerm:
    """Energy, forces and virial of a model that works in eV and Angstrom.

    A subclass provides ``model.dtype``, the number of atoms as ``_atom_count``, and
    `_derivatives`. It builds its own neighbor graph on the host, so the MD code never compiles
    it, and MLX cannot differentiate through it.
    """

    uses_neighbor_list = False
    supports_virial = True
    analytic_virial_supported = True
    supports_npt = False
    supports_compile = False
    length_unit = "angstrom"

    def _derivatives(
        self, positions: np.ndarray | mx.array, cell: Cell | np.ndarray | None
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return atom energies, forces ``(N, 3)`` and the strain derivative ``(3, 3)`` in eV."""

        raise NotImplementedError

    def energy_forces(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the interaction energy and the forces.

        Args:
            positions: Positions of the complete system, shape ``(N, 3)``.
            cell: Row-vector cell, or ``None`` for a molecule.
            pairs: Unused. The term builds its own graph.

        Returns:
            Scalar energy without the constant energies of the elements, summed with
            compensation before it is rounded to the type of the model, and forces of shape
            ``(N, 3)``.
        """

        energy, forces, _ = self.energy_forces_virial(positions, cell, pairs)
        return energy, forces

    def energy_forces_virial(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return the interaction energy, the forces, and the atomic virial.

        The virial is the negative energy derivative for a strain of the cell and all
        positions. A model that is not exactly invariant under rotation, such as PET, gives
        a small antisymmetric part. The stress is ``-(W + W^T) / 2`` divided by the volume.

        Args:
            positions: Positions of the complete system, shape ``(N, 3)``.
            cell: Row-vector cell, or ``None`` for a molecule.
            pairs: Unused. The term builds its own graph.

        Returns:
            Scalar energy and forces as in `energy_forces`, and the virial in kJ/mol with
            shape ``(3, 3)``. Row ``a`` and column ``b`` belong to ``x_b -> x_b + e x_a``.
        """

        del pairs
        energies, forces, strain = self._derivatives(positions, cell)
        scale = mx.array(EV_TO_KJ_MOL_CODATA, dtype=self.model.dtype)
        energy = _sum_scaled_compensated(energies, self.model.dtype)
        results = (energy, forces * scale, strain * (-scale))
        matrix = cell.matrix if isinstance(cell, Cell) else cell
        sources = [source for source in (positions, matrix) if isinstance(source, mx.array)]
        return tuple(_from_host(result, *sources) for result in results)

    def analytic_virial_tensor(
        self,
        positions: np.ndarray | mx.array,
        *,
        cell: Cell | np.ndarray | None,
        pairs: object | None = None,
        masses: mx.array | None = None,
        molecule_ids: object | None = None,
    ) -> mx.array:
        """Return the virial that the pressure code uses.

        With ``molecule_ids``, the strain moves the center of each molecule and keeps the
        molecule rigid. The center is the mean position of its atoms. Molecules must be whole
        in ``positions``.

        Args:
            positions: Positions of the complete system, shape ``(N, 3)``.
            cell: Row-vector cell, or ``None`` for a molecule.
            pairs: Unused. The term builds its own graph.
            masses: Unused, because the centers do not depend on masses.
            molecule_ids: Molecule of each atom. By default every atom moves on its own.

        Returns:
            Virial in kJ/mol, shape ``(3, 3)``.
        """

        del masses
        _, forces, virial = self.energy_forces_virial(positions, cell, pairs)
        return self._with_rigid_molecules(virial, positions, forces, molecule_ids)

    def _runtime_energy_forces_with_components_virial(
        self,
        positions: mx.array,
        cell: Cell | None,
        pairs: object | None,
        *,
        masses: mx.array | None,
        molecule_ids: object | None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array], mx.array]:
        """Return all values of one pressure diagnostic from a single model evaluation."""

        del masses
        energy, forces, virial = self.energy_forces_virial(positions, cell, pairs)
        virial = self._with_rigid_molecules(virial, positions, forces, molecule_ids)
        return energy, forces, {}, virial

    def _with_rigid_molecules(
        self,
        virial: mx.array,
        positions: np.ndarray | mx.array,
        forces: mx.array,
        molecule_ids: object | None,
    ) -> mx.array:
        """Remove the part of the virial that comes from strain inside the molecules."""

        if molecule_ids is None:
            return virial
        molecule = normalize_molecule_ids(molecule_ids, particle_count=self._atom_count)
        n_mol = int(molecule.max()) + 1
        if not isinstance(positions, mx.array) or positions.dtype == mx.float64:
            points = np.asarray(positions, dtype=np.float64)
            centers_np = np.zeros((n_mol, 3), dtype=np.float64)
            np.add.at(centers_np, molecule, points)
            centers_np /= np.bincount(molecule, minlength=n_mol)[:, None]
            inside = mx.array(points - centers_np[molecule], dtype=self.model.dtype)
            return virial - mx.sum(inside[:, :, None] * forces[:, None, :], axis=0)
        mol_mx = mx.array(molecule, dtype=mx.int32)
        inv_counts_mx = mx.array(
            1.0 / np.maximum(np.bincount(molecule, minlength=n_mol), 1),
            dtype=mx.float32,
        )
        pos_f32 = positions.astype(mx.float32)
        shifted = pos_f32 - mx.mean(pos_f32, axis=0, keepdims=True)
        centers = mx.zeros((n_mol, 3), dtype=mx.float32).at[mol_mx].add(shifted)
        centers = centers * inv_counts_mx[:, None]
        inside = (shifted - centers[mol_mx]).astype(self.model.dtype)
        return virial - mx.sum(inside[:, :, None] * forces[:, None, :], axis=0)
