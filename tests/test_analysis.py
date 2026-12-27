"""CPU unit tests for native trajectory analysis, PBC imaging, and Stark probes."""

from __future__ import annotations

import ast
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import erfc

from mlx_atomistic._dihedral_geometry import dihedral_angles_iupac
from mlx_atomistic.analysis import (
    KJ_MOL_ANGSTROM_E_TO_MV_CM,
    DCDTrajectoryData,
    ElectricFieldResult,
    HBondAnalysisResult,
    compute_angles,
    compute_dihedrals,
    compute_distances,
    compute_hbonds,
    compute_local_electric_field,
    compute_rg,
    compute_rmsd,
    compute_rmsf,
    kabsch_align,
    read_dcd_trajectory,
    stark_shift_from_field,
    unwrap_molecules,
    wrap_molecules_to_box,
)
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.io import StreamingDCDReporter
from mlx_atomistic.units import COULOMB_CONSTANT_KJ_MOL_ANGSTROM


def _write_charmm_cosine_dcd(
    path: Path,
    frames: np.ndarray,
    cell_matrices: np.ndarray,
    *,
    dt: float = 0.002,
    istart: int = 10,
    nsavc: int = 5,
    title: str = "Synthetic CHARMM cosine triclinic DCD",
) -> None:
    """Write a CHARMM binary DCD storing [A, cos(gamma), B, cos(beta), cos(alpha), C]."""

    n_frames, n_atoms, _ = frames.shape
    nstep = istart + max(n_frames - 1, 0) * nsavc
    with path.open("wb") as handle:
        header = struct.pack(
            "<i4s9if10ii",
            84,
            b"CORD",
            n_frames,
            istart,
            nsavc,
            nstep,
            0,
            0,
            0,
            0,
            0,
            float(dt),
            1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            24,
            84,
        )
        handle.write(header)
        title_line = title.encode("ascii")[:80].ljust(80, b" ")
        handle.write(struct.pack("<ii", 84, 1))
        handle.write(title_line)
        handle.write(struct.pack("<i", 84))
        handle.write(struct.pack("<iii", 4, n_atoms, 4))

        coord_bytes = n_atoms * 4
        marker = struct.pack("<i", coord_bytes)
        for frame_idx in range(n_frames):
            mat = cell_matrices[frame_idx]
            a_vec, b_vec, c_vec = mat[0], mat[1], mat[2]
            la = float(np.linalg.norm(a_vec))
            lb = float(np.linalg.norm(b_vec))
            lc = float(np.linalg.norm(c_vec))
            cos_alpha = float(np.dot(b_vec, c_vec) / (lb * lc))
            cos_beta = float(np.dot(a_vec, c_vec) / (la * lc))
            cos_gamma = float(np.dot(a_vec, b_vec) / (la * lb))
            handle.write(struct.pack("<i6di", 48, la, cos_gamma, lb, cos_beta, cos_alpha, lc, 48))
            coords = np.asarray(frames[frame_idx], dtype="<f4")
            for axis in range(3):
                handle.write(marker)
                handle.write(np.ascontiguousarray(coords[:, axis]).tobytes())
                handle.write(marker)


def _reference_ewald_potential_fp64(
    positions: np.ndarray,
    charges: np.ndarray,
    probe: np.ndarray,
    matrix: np.ndarray,
    *,
    alpha: float,
    cutoff: float,
    kmax: int,
    coulomb_constant: float,
) -> float:
    """Independent textbook FP64 Ewald potential phi(r_p) for finite-difference checks."""

    inv_matrix = np.linalg.inv(matrix)
    volume = float(np.linalg.det(matrix))
    heights = 1.0 / np.linalg.norm(inv_matrix, axis=0)
    n_max = [int(math.ceil(cutoff / float(h) + 0.5)) for h in heights]

    raw_disp = probe[None, :] - positions
    base_disp = raw_disp - np.round(raw_disp @ inv_matrix) @ matrix

    phi_direct = 0.0
    cutoff_sq = cutoff * cutoff
    for nx in range(-n_max[0], n_max[0] + 1):
        for ny in range(-n_max[1], n_max[1] + 1):
            for nz in range(-n_max[2], n_max[2] + 1):
                shift = np.array([nx, ny, nz], dtype=np.float64) @ matrix
                disp = base_disp + shift[None, :]
                r2 = np.sum(disp * disp, axis=-1)
                mask = r2 < cutoff_sq
                if np.any(mask):
                    dist = np.sqrt(r2[mask])
                    phi_direct += float(np.sum(charges[mask] * erfc(alpha * dist) / dist))

    recip_basis = 2.0 * np.pi * inv_matrix.T
    phi_recip = 0.0
    for m0 in range(-kmax, kmax + 1):
        for m1 in range(-kmax, kmax + 1):
            for m2 in range(-kmax, kmax + 1):
                if (m0, m1, m2) == (0, 0, 0):
                    continue
                k_vec = np.array([m0, m1, m2], dtype=np.float64) @ recip_basis
                k2 = float(np.dot(k_vec, k_vec))
                coeff = (4.0 * np.pi / volume) * math.exp(-k2 / (4.0 * alpha * alpha)) / k2
                dots = (probe[None, :] - positions) @ k_vec
                phi_recip += coeff * float(np.sum(charges * np.cos(dots)))

    return coulomb_constant * (phi_direct + phi_recip)


def test_runtime_boundary_no_forbidden_imports() -> None:
    analysis_path = Path(__file__).resolve().parents[1] / "src" / "mlx_atomistic" / "analysis.py"
    tree = ast.parse(analysis_path.read_text(encoding="utf-8"))
    forbidden_roots = {
        "openmm",
        "mdtraj",
        "mdanalysis",
        "MDAnalysis",
        "rdkit",
        "gemmi",
        "torch",
        "jax",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden_roots
                assert not alias.name.startswith("mlx_atomistic.prep")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".")[0]
            assert root not in forbidden_roots
            assert not node.module.startswith("mlx_atomistic.prep")


def test_analysis_survives_pme_import_fault_and_retries_after_recovery() -> None:
    root = Path(__file__).resolve().parents[1]
    code = """
import sys
import mlx.core as mx
import numpy as np

mx.set_default_device(mx.cpu)


class _BlockPME:
    def find_spec(self, name, path=None, target=None):
        if name == "mlx_atomistic.pme":
            raise RuntimeError("injected pme fault")
        return None


fault = _BlockPME()
sys.meta_path.insert(0, fault)

import mlx_atomistic

coords = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, -1.0],
    ],
    dtype=np.float64,
)
dihedral = mlx_atomistic.compute_dihedrals(coords, [[0, 1, 2, 3]], degrees=True)
np.testing.assert_allclose(dihedral, [90.0], atol=1e-12)

rg = mlx_atomistic.compute_rg(coords)
assert np.isfinite(float(rg)) and float(rg) > 0.0

box = np.array([12.0, 12.0, 12.0], dtype=np.float64)
positions = np.array([[2.0, 3.0, 4.0], [8.0, 7.0, 6.0]], dtype=np.float64)
charges = np.array([0.6, -0.6], dtype=np.float64)
probe = np.array([[5.0, 5.0, 5.0]], dtype=np.float64)

non_pme_min = mlx_atomistic.compute_local_electric_field(
    positions, charges, probe, cell=box, mode="minimum_image"
)
non_pme_ewald = mlx_atomistic.compute_local_electric_field(
    positions, charges, probe, cell=box, mode="ewald", alpha=0.35, kmax=5
)
assert np.all(np.isfinite(non_pme_min.field_mv_cm))
assert np.all(np.isfinite(non_pme_ewald.field_mv_cm))
assert "mlx_atomistic.pme" not in sys.modules
assert "mlx_atomistic.io" not in sys.modules

try:
    mlx_atomistic.compute_local_electric_field(
        positions,
        charges,
        probe,
        cell=box,
        mode="pme",
        alpha=0.35,
        pme_mesh_shape=(16, 16, 16),
    )
except RuntimeError as error:
    assert str(error) == "injected pme fault", repr(error)
else:
    raise AssertionError("PME call did not surface the injected import fault")

sys.meta_path.remove(fault)
recovered = mlx_atomistic.compute_local_electric_field(
    positions,
    charges,
    probe,
    cell=box,
    mode="pme",
    alpha=0.35,
    pme_mesh_shape=(20, 20, 20),
)
assert "mlx_atomistic.pme" in sys.modules
np.testing.assert_allclose(
    recovered.field_mv_cm, non_pme_ewald.field_mv_cm, rtol=1e-3, atol=1e-2
)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_pme_electric_field_loads_helpers_once_outside_frame_loop(monkeypatch) -> None:
    import mlx_atomistic.analysis as analysis_mod

    orig_loader = analysis_mod._load_pme_helpers
    load_calls = 0

    def counted_loader():
        nonlocal load_calls
        load_calls += 1
        return orig_loader()

    monkeypatch.setattr(analysis_mod, "_load_pme_helpers", counted_loader)

    box = np.array([12.0, 12.0, 12.0], dtype=np.float64)
    positions = np.broadcast_to(
        np.array([[2.0, 3.0, 4.0], [8.0, 7.0, 6.0], [4.0, 9.0, 3.0]], dtype=np.float64),
        (3, 3, 3),
    ).copy()
    charges = np.array([0.5, -0.3, -0.2], dtype=np.float64)
    probes = np.array([[5.0, 5.0, 5.0], [6.5, 4.5, 7.0]], dtype=np.float64)

    compute_local_electric_field(
        positions, charges, probes, cell=box, mode="minimum_image", exclude_indices=[[0], [1]]
    )
    compute_local_electric_field(
        positions,
        charges,
        probes,
        cell=box,
        mode="ewald",
        alpha=0.35,
        kmax=4,
        exclude_indices=[[0], [1]],
    )
    assert load_calls == 0

    pme_res = compute_local_electric_field(
        positions,
        charges,
        probes,
        cell=box,
        mode="pme",
        alpha=0.35,
        pme_mesh_shape=(16, 16, 16),
        exclude_indices=[[0], [1]],
    )
    assert load_calls == 1
    assert pme_res.field_mv_cm.shape == (3, 2, 3)
    assert np.all(np.isfinite(pme_res.field_mv_cm))


def test_read_dcd_trajectory_orthorhombic_triclinic_and_charmm_cosines(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    frames = rng.uniform(0.0, 8.0, size=(3, 5, 3)).astype(np.float32)

    # 1. Orthorhombic varying-cell NPT trajectory written via StreamingDCDReporter.
    ortho_cells = [
        Cell.orthorhombic([10.0, 11.0, 12.0]),
        Cell.orthorhombic([10.2, 11.1, 11.9]),
        Cell.orthorhombic([9.9, 11.3, 12.2]),
    ]
    ortho_path = tmp_path / "ortho.dcd"
    with StreamingDCDReporter(ortho_path, dt=0.002) as writer:
        for idx, (frame, cell) in enumerate(zip(frames, ortho_cells, strict=True)):
            writer.write_frame(frame, cell=cell, step=idx * 4)

    ortho_data = read_dcd_trajectory(ortho_path)
    assert isinstance(ortho_data, DCDTrajectoryData)
    assert ortho_data.n_frames == 3
    assert ortho_data.n_atoms == 5
    assert ortho_data.is_orthorhombic is True
    np.testing.assert_allclose(ortho_data.positions, frames, atol=1e-6)
    expected_ortho = np.stack([np.asarray(c.matrix, dtype=np.float64) for c in ortho_cells])
    np.testing.assert_allclose(ortho_data.cell_matrices, expected_ortho, atol=1e-6)
    frame_cell = ortho_data.cell_for_frame(1)
    assert frame_cell is not None and frame_cell.is_orthorhombic
    np.testing.assert_allclose(np.asarray(frame_cell.lengths), [10.2, 11.1, 11.9], atol=1e-5)

    # 2. Triclinic degree-angle trajectory via StreamingDCDReporter.
    tri_matrix = np.array(
        [
            [12.0, 0.0, 0.0],
            [2.4, 10.5, 0.0],
            [1.1, -1.8, 9.6],
        ],
        dtype=np.float64,
    )
    tri_cell = Cell.triclinic(tri_matrix)
    tri_path = tmp_path / "triclinic_deg.dcd"
    with StreamingDCDReporter(tri_path, dt=0.001, cell=tri_cell) as writer:
        for idx, frame in enumerate(frames):
            writer.write_frame(frame, step=idx)

    tri_data = read_dcd_trajectory(tri_path)
    assert tri_data.is_orthorhombic is False
    assert tri_data.cell_matrices is not None
    for frame_idx in range(3):
        np.testing.assert_allclose(tri_data.cell_matrices[frame_idx], tri_matrix, atol=1e-5)
    rebuilt = tri_data.cell_for_frame(0)
    assert rebuilt is not None and not rebuilt.is_orthorhombic
    np.testing.assert_allclose(np.asarray(rebuilt.matrix), tri_matrix, atol=1e-5)

    # 3. Synthetic CHARMM triclinic cosine convention [A, cos(gamma), B, cos(beta), cos(alpha), C].
    cos_matrices = np.stack([tri_matrix, tri_matrix * 1.05, tri_matrix * 0.97], axis=0)
    charmm_path = tmp_path / "triclinic_cos.dcd"
    _write_charmm_cosine_dcd(charmm_path, frames, cos_matrices)

    charmm_data = read_dcd_trajectory(charmm_path)
    assert charmm_data.is_orthorhombic is False
    assert charmm_data.istart == 10
    assert charmm_data.nsavc == 5
    np.testing.assert_allclose(charmm_data.positions, frames, atol=1e-6)
    np.testing.assert_allclose(charmm_data.cell_matrices, cos_matrices, atol=1e-10)

    # 4. Non-periodic DCD without crystal block.
    nopbc_path = tmp_path / "nopbc.dcd"
    with StreamingDCDReporter(nopbc_path, dt=0.001) as writer:
        writer.write_frame(frames[0], step=0)
    nopbc = read_dcd_trajectory(nopbc_path)
    assert nopbc.unit_cell_lengths is None
    assert nopbc.cell_matrices is None
    assert nopbc.is_orthorhombic is None
    assert nopbc.cell_for_frame(0) is None


@pytest.mark.parametrize(
    "cell_matrix",
    [
        np.diag([10.0, 12.0, 11.0]),
        np.array([[11.0, 0.0, 0.0], [3.5, 9.5, 0.0], [1.8, -2.2, 8.8]], dtype=np.float64),
    ],
)
def test_unwrap_and_wrap_molecules_preserve_bonds_across_pbc(cell_matrix: np.ndarray) -> None:
    inv_cell = np.linalg.inv(cell_matrix)
    # Two molecules: a 4-atom ring (0-1-2-3-0) and a 3-atom chain (4-5-6).
    bonds = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6]], dtype=np.int64)
    base_coords = np.array(
        [
            [0.2, 0.3, 0.4],
            [1.6, 0.3, 0.4],
            [1.6, 1.8, 0.4],
            [0.2, 1.8, 0.4],
            [-0.4, -0.5, -0.3],
            [0.7, -0.1, 0.5],
            [1.9, 0.4, 1.1],
        ],
        dtype=np.float64,
    )
    true_lengths = np.linalg.norm(base_coords[bonds[:, 1]] - base_coords[bonds[:, 0]], axis=-1)

    # Create 4 frames where molecules drift across periodic walls and atoms are wrapped raw.
    shifts_per_frame = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.2, -0.5, 5.4],
            [-3.8, 9.9, -2.1],
            [18.0, 14.5, 13.3],
        ],
        dtype=np.float64,
    )
    true_traj = base_coords[None, :, :] + shifts_per_frame[:, None, :]
    # Wrap individual atoms into [0, 1)^3 so molecules get split across box faces.
    broken_traj = np.empty_like(true_traj)
    for t in range(true_traj.shape[0]):
        frac = true_traj[t] @ inv_cell
        broken_traj[t] = true_traj[t] - np.floor(frac) @ cell_matrix

    # Verify raw broken coordinates actually have broken covalent bonds.
    raw_bond_lengths = np.linalg.norm(
        broken_traj[:, bonds[:, 1], :] - broken_traj[:, bonds[:, 0], :],
        axis=-1,
    )
    assert np.max(np.abs(raw_bond_lengths - true_lengths[None, :])) > 4.0

    # Single-frame unwrap.
    unwrapped_single = unwrap_molecules(broken_traj[0], bonds, cell=cell_matrix)
    assert unwrapped_single.shape == (7, 3)
    single_lengths = np.linalg.norm(
        unwrapped_single[bonds[:, 1]] - unwrapped_single[bonds[:, 0]],
        axis=-1,
    )
    np.testing.assert_allclose(single_lengths, true_lengths, atol=1e-12)

    # Multi-frame unwrap with per-frame cell matrices.
    per_frame_cells = np.broadcast_to(cell_matrix, (4, 3, 3)).copy()
    unwrapped_multi = unwrap_molecules(broken_traj, bonds, cell=per_frame_cells)
    assert unwrapped_multi.shape == (4, 7, 3)
    multi_lengths = np.linalg.norm(
        unwrapped_multi[:, bonds[:, 1], :] - unwrapped_multi[:, bonds[:, 0], :],
        axis=-1,
    )
    np.testing.assert_allclose(multi_lengths, np.broadcast_to(true_lengths, (4, 6)), atol=1e-12)

    # Wrap whole molecules into primary box [0, 1)^3 without breaking covalent bonds.
    wrapped = wrap_molecules_to_box(broken_traj, bonds=bonds, cell=Cell.triclinic(cell_matrix))
    wrapped_lengths = np.linalg.norm(
        wrapped[:, bonds[:, 1], :] - wrapped[:, bonds[:, 0], :],
        axis=-1,
    )
    np.testing.assert_allclose(wrapped_lengths, np.broadcast_to(true_lengths, (4, 6)), atol=1e-12)
    for mol_atoms in ([0, 1, 2, 3], [4, 5, 6]):
        centers = np.mean(wrapped[:, mol_atoms, :], axis=1)
        frac_centers = centers @ inv_cell
        assert np.all(frac_centers >= -1e-12)
        assert np.all(frac_centers < 1.0 + 1e-12)

    # Wrap centered around a custom Cartesian point.
    target_center = np.array([2.0, -1.0, 3.0], dtype=np.float64)
    wrapped_centered = wrap_molecules_to_box(
        broken_traj,
        bonds=bonds,
        cell=cell_matrix,
        center=target_center,
    )
    centered_lengths = np.linalg.norm(
        wrapped_centered[:, bonds[:, 1], :] - wrapped_centered[:, bonds[:, 0], :],
        axis=-1,
    )
    np.testing.assert_allclose(centered_lengths, np.broadcast_to(true_lengths, (4, 6)), atol=1e-12)
    for mol_atoms in ([0, 1, 2, 3], [4, 5, 6]):
        rel_frac = (np.mean(wrapped_centered[:, mol_atoms, :], axis=1) - target_center) @ inv_cell
        assert np.all(rel_frac >= -0.5 - 1e-12)
        assert np.all(rel_frac < 0.5 + 1e-12)


def test_unwrap_molecules_with_molecule_ids_and_validation() -> None:
    cell = np.array([10.0, 10.0, 10.0])
    # Two atoms in molecule 0 separated by 1.2 A across the x=0/10 boundary, no explicit bonds.
    positions = np.array([[0.4, 2.0, 2.0], [9.2, 2.0, 2.0], [5.0, 5.0, 5.0]])
    unwrapped = unwrap_molecules(positions, bonds=[], cell=cell, molecule_ids=[0, 0, 1])
    np.testing.assert_allclose(np.linalg.norm(unwrapped[1] - unwrapped[0]), 1.2, atol=1e-12)

    with pytest.raises(ValueError, match="different molecule_ids"):
        unwrap_molecules(positions, bonds=[[0, 2]], cell=cell, molecule_ids=[0, 0, 1])


def test_kabsch_align_rmsd_rmsf_and_rg() -> None:
    rng = np.random.default_rng(42)
    reference = rng.normal(size=(8, 3)) * 2.5

    # Known 3D rotation and translation recovery (single-frame).
    true_rot = Rotation.from_euler("zyx", [42.0, -27.0, 63.0], degrees=True).as_matrix()
    true_trans = np.array([4.5, -2.2, 7.1], dtype=np.float64)
    # Apply inverse rigid transform to build mobile such that aligned == mobile @ true_rot.T + t.
    mobile = (reference - true_trans[None, :]) @ true_rot

    aligned, rmsd, rot, trans = kabsch_align(mobile, reference)
    assert isinstance(rmsd, float)
    assert rmsd < 1e-12
    np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-12)
    np.testing.assert_allclose(rot, true_rot, atol=1e-12)
    np.testing.assert_allclose(trans, true_trans, atol=1e-12)
    np.testing.assert_allclose(aligned, reference, atol=1e-12)
    np.testing.assert_allclose(mobile @ rot.T + trans, aligned, atol=1e-12)

    # Reflection safeguard: mirrored structure must still produce det(R) == +1 and rmsd > 0.
    mirrored = reference.copy()
    mirrored[:, 0] *= -1.0
    _, mirror_rmsd, mirror_rot, _ = kabsch_align(mirrored, reference)
    np.testing.assert_allclose(np.linalg.det(mirror_rot), 1.0, atol=1e-12)
    assert mirror_rmsd > 0.5

    # Multi-frame alignment, weights, and atom_indices subset.
    rot_2 = Rotation.from_euler("xyz", [15.0, 80.0, -50.0], degrees=True).as_matrix()
    frame_1 = reference @ rot_2.T + np.array([1.0, 2.0, 3.0])
    frame_2 = reference.copy()
    frame_2[0] += np.array([0.0, 0.0, 1.0])
    traj = np.stack([mobile, frame_1, frame_2], axis=0)

    rmsds_aligned = compute_rmsd(traj, reference, align=True)
    assert isinstance(rmsds_aligned, np.ndarray)
    assert rmsds_aligned.shape == (3,)
    np.testing.assert_allclose(rmsds_aligned[:2], 0.0, atol=1e-12)
    assert rmsds_aligned[2] > 0.0

    # Subset excluding perturbed atom 0 yields zero aligned RMSD on frames 0, 1, 2.
    subset_rmsds = compute_rmsd(traj, reference, atom_indices=[1, 2, 3, 4, 5, 6, 7], align=True)
    np.testing.assert_allclose(subset_rmsds, 0.0, atol=1e-12)

    # Unaligned RMSD matches direct calculation.
    unaligned_rmsd = compute_rmsd(frame_2, reference, align=False)
    np.testing.assert_allclose(unaligned_rmsd, math.sqrt(1.0 / 8.0), atol=1e-12)

    # RMSF: rigid rotations have zero RMSF when aligned.
    rigid_traj = np.stack([reference, mobile, frame_1], axis=0)
    np.testing.assert_allclose(compute_rmsf(rigid_traj, align=True), 0.0, atol=1e-12)

    # RMSF: atom 0 oscillates +-0.5 along x around its mean -> exact RMSF = 0.5.
    osc_traj = np.repeat(reference[None, :, :], 4, axis=0)
    osc_traj[0, 0, 0] += 0.5
    osc_traj[1, 0, 0] -= 0.5
    osc_traj[2, 0, 0] += 0.5
    osc_traj[3, 0, 0] -= 0.5
    rmsf_vals = compute_rmsf(osc_traj, align=False)
    np.testing.assert_allclose(rmsf_vals[0], 0.5, atol=1e-12)
    np.testing.assert_allclose(rmsf_vals[1:], 0.0, atol=1e-12)

    # Radius of gyration: symmetric dimer at x = -2 and x = +2 has Rg = 2.0 (equal masses).
    dimer = np.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    rg_equal = compute_rg(dimer)
    assert isinstance(rg_equal, float)
    np.testing.assert_allclose(rg_equal, 2.0, atol=1e-12)
    # Unequal masses m1=1, m2=3: COM = +1, d1=3, d2=1 -> Rg = sqrt((1*9 + 3*1)/4) = sqrt(3).
    rg_weighted = compute_rg(dimer, masses=[1.0, 3.0])
    np.testing.assert_allclose(rg_weighted, math.sqrt(3.0), atol=1e-12)
    rg_multi = compute_rg(np.stack([dimer, 2.0 * dimer], axis=0))
    np.testing.assert_allclose(rg_multi, [2.0, 4.0], atol=1e-12)


def test_pbc_distances_angles_dihedrals_and_hbonds() -> None:
    tri_matrix = np.array([[10.0, 0.0, 0.0], [2.0, 9.0, 0.0], [1.0, 1.0, 8.0]], dtype=np.float64)
    # Place atoms 0 and 1 across a triclinic periodic image shift.
    p0 = np.array([1.0, 1.0, 1.0])
    p1 = p0 + np.array([1.5, 0.0, 0.0]) + tri_matrix[0] - tri_matrix[1]
    p2 = p0 + np.array([1.5, 1.5, 0.0]) + tri_matrix[2]
    coords = np.stack([p0, p1, p2], axis=0)

    dists = compute_distances(coords, [[0, 1], [1, 2], [0, 2]], cell=tri_matrix)
    np.testing.assert_allclose(dists, [1.5, 1.5, math.sqrt(4.5)], atol=1e-12)

    angle_deg = compute_angles(coords, [[0, 1, 2]], cell=tri_matrix, degrees=True)
    np.testing.assert_allclose(angle_deg, [90.0], atol=1e-12)

    # Dihedrals: verify exact IUPAC/OpenMM sign convention (cis=0, +90, -90, trans=+180).
    dih_coords = np.array(
        [
            [1.0, 0.0, 0.0],   # 0: A
            [0.0, 0.0, 0.0],   # 1: B
            [0.0, 0.0, 1.0],   # 2: C
            [1.0, 0.0, 1.0],   # 3: D cis (0 deg)
            [0.0, 1.0, 1.0],   # 4: D +90 deg
            [0.0, -1.0, 1.0],  # 5: D -90 deg
            [-1.0, 0.0, 1.0],  # 6: D trans (+180 deg)
        ],
        dtype=np.float64,
    )
    quads = [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5], [0, 1, 2, 6]]
    dih_deg = compute_dihedrals(dih_coords, quads, degrees=True)
    np.testing.assert_allclose(dih_deg, [0.0, 90.0, -90.0, 180.0], atol=1e-12)

    # Cross-check against mlx_atomistic._dihedral_geometry.dihedral_angles_iupac.
    rng = np.random.default_rng(123)
    rand_pos = rng.uniform(0.0, 8.0, size=(12, 3))
    rand_quads = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=np.int64)
    cell_obj = Cell.cubic(10.0)
    ours = compute_dihedrals(rand_pos, rand_quads, cell=cell_obj)
    ref_iupac = np.asarray(
        dihedral_angles_iupac(
            as_mx_array(rand_pos),
            as_mx_array(rand_quads, dtype=as_mx_array([0]).dtype).astype(
                __import__("mlx.core").core.int32
            ),
            cell=cell_obj,
        ),
        dtype=np.float64,
    )
    # Both agree modulo 2*pi (differing only on the exact +-pi branch cut).
    ang_diff = np.arctan2(np.sin(ours - ref_iupac), np.cos(ours - ref_iupac))
    np.testing.assert_allclose(ang_diff, 0.0, atol=1e-5)

    # Hydrogen bonds across periodic boundary, testing both distance modes and occupancy.
    # Atom 0 = D, Atom 1 = H (1.0 A along +x), Atom 2 = A1, Atom 3 = A2.
    box = np.array([10.0, 10.0, 10.0])
    frame0 = np.array(
        [
            [8.0, 5.0, 5.0],  # D
            [9.0, 5.0, 5.0],  # H
            [0.8, 5.0, 5.0],  # A1: D-A=2.8 A, H-A=1.8 A, angle=180 deg (active)
            [8.0, 7.5, 5.0],  # A2: D-A=2.5 A, H-A=2.69 A, angle=68.2 deg (bent, inactive)
        ],
        dtype=np.float64,
    )
    frame1 = np.array(
        [
            [8.0, 5.0, 5.0],
            [9.0, 5.0, 5.0],
            [2.0, 5.0, 5.0],  # A1: D-A=4.0 A, H-A=3.0 A (inactive at 3.5 / 2.5)
            [8.0, 7.5, 5.0],
        ],
        dtype=np.float64,
    )
    hb_traj = np.stack([frame0, frame1], axis=0)

    res_da = compute_hbonds(
        hb_traj,
        donor_hydrogen_pairs=[[0, 1]],
        acceptors=[2, 3],
        cell=box,
        distance_cutoff=3.5,
        angle_cutoff_deg=120.0,
        distance_mode="donor_acceptor",
    )
    assert isinstance(res_da, HBondAnalysisResult)
    assert res_da.triplets.tolist() == [[0, 1, 2], [0, 1, 3]]
    assert res_da.contacts.tolist() == [[True, False], [False, False]]
    np.testing.assert_allclose(res_da.occupancy, [0.5, 0.0], atol=1e-12)
    assert res_da.counts_per_frame.tolist() == [1, 0]

    res_ha = compute_hbonds(
        hb_traj,
        donor_hydrogen_pairs=[[0, 1]],
        acceptors=[2, 3],
        cell=box,
        distance_cutoff=2.2,
        angle_cutoff_deg=120.0,
        distance_mode="hydrogen_acceptor",
    )
    assert res_ha.contacts.tolist() == [[True, False], [False, False]]
    np.testing.assert_allclose(res_ha.occupancy, [0.5, 0.0], atol=1e-12)


def test_three_frame_cell_disambiguation_preserves_skew_and_singular_lengths() -> None:
    matrix = np.array([[10, 1, 1], [61, 16, 7], [61, 7, 16]], dtype=np.float64)
    points = np.array([[0.95, 0.25, 0.25], [0.05, 0.25, 0.25], [0.25, 0.25, 0.25]]) @ matrix
    frames = np.broadcast_to(points, (3, 3, 3))
    with pytest.raises(ValueError, match="ambiguous"):
        compute_distances(frames, [[0, 2]], cell=matrix)
    with pytest.raises(ValueError, match="ambiguous"):
        compute_hbonds(frames, [[0, 1]], [2], cell=matrix)
    with pytest.raises(ValueError, match="ambiguous"):
        unwrap_molecules(frames, [[0, 1]], cell=matrix)
    with pytest.raises(ValueError, match="ambiguous"):
        compute_local_electric_field(frames, [1, 0, -1], [[0, 0, 0]], cell=matrix)
    for cell in (Cell(matrix), np.broadcast_to(matrix, (3, 3, 3))):
        distances = compute_distances(frames, [[0, 2]], cell=cell)
        np.testing.assert_allclose(distances, 0.3 * np.sqrt(102))
        result = compute_hbonds(frames, [[0, 1]], [2], cell=cell)
        np.testing.assert_array_equal(result.counts_per_frame, [1, 1, 1])

    # These lengths are exactly linearly dependent, without any repeated rows.
    lengths = np.array([[10, 11, 12], [12, 14, 16], [14, 17, 20]], dtype=np.float64)
    pair = np.zeros((3, 2, 3))
    pair[:, 1, 0] = 9
    np.testing.assert_allclose(compute_distances(pair, [[0, 1]], cell=lengths)[:, 0], [1, 3, 5])


def _check_hbond_images() -> None:
    # With H one unit right of D, the first acceptor is either 3.25 to the
    # left (angle 0) or 4.75 to the right (angle 180). Neither is a donor contact.
    xyz = np.ones((5, 3))
    xyz[:, 0] = [7.5, 0.5, 4.25, 2.75, 2.75 + 1e-8]
    images = np.array([[0, 1, 0], [-2, 1, 1], [1, -2, 0], [0, 0, -1], [2, -1, 1]])
    for tilt in (0, 1, 41):
        box = np.array([[8, 0, 0], [tilt, 10, 0], [0, 0, 10]], dtype=np.float64)
        frames = np.stack([xyz, xyz + images @ box])
        for mode, cutoff, expected in (
            ("donor_acceptor", 3.5, [False, True, True]),
            ("donor_acceptor", 3.25, [False, True, False]),
            ("hydrogen_acceptor", 3.75, [True, True, True]),
        ):
            result = compute_hbonds(
                frames, [[0, 1]], [2, 3, 4], cell=box, distance_mode=mode, distance_cutoff=cutoff
            )
            np.testing.assert_array_equal(result.contacts, [expected, expected])
            np.testing.assert_array_equal(result.counts_per_frame, [sum(expected)] * 2)

    # The two sides of an image boundary coincide in float32. Their angles
    # differ by 180 degrees, even though both distances pass the cutoff.
    for width, tilt, cutoff in ((8.0, 0, 4.5), (6.5, 1, 3.5)):
        box = np.array([[width, 0, 0], [tilt, 10, 0], [0, 0, 10]])
        for mode, origin in (("donor_acceptor", 0), ("hydrogen_acceptor", 1)):
            points = np.zeros((4, 3))
            points[1, 0] = 1
            points[2:, 0] = origin + width / 2 + np.array([-1e-8, 1e-8])
            result = compute_hbonds(
                points, [[0, 1]], [2, 3], cell=box, distance_mode=mode, distance_cutoff=cutoff
            )
            assert result.contacts.tolist() == [[True, False]]

    # Only D-H is near the boundary. The chosen H-A distance is always one.
    frames = np.zeros((2, 3, 3))
    frames[:, 1, 0] = [4 - 1e-8, 4 + 1e-8]
    frames[:, 2, 0] = frames[:, 1, 0] + 1
    result = compute_hbonds(
        frames, [[0, 1]], [2], cell=[8, 10, 10], distance_mode="hydrogen_acceptor"
    )
    assert result.counts_per_frame.tolist() == [1, 0]


def test_hbond_distance_and_angle_use_the_same_acceptor_image() -> None:
    _check_hbond_images()


@pytest.mark.gpu
def test_hbond_images_on_metal(monkeypatch) -> None:
    import mlx.core as mx

    from tests.helpers.metal import metal_device

    real_eval = mx.eval
    samples = []

    def observe(*arrays):
        real_eval(*arrays)
        if len(arrays) == 2 and arrays[0].ndim == 1 and arrays[1].shape == ():
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            samples.append((bool(arrays[1].item()), mx.get_active_memory() + mx.get_cache_memory()))

    with metal_device(monkeypatch):
        previous = mx.set_cache_limit(8 << 20)
        try:
            monkeypatch.setattr(mx, "eval", observe)
            _check_hbond_images()
        finally:
            mx.set_cache_limit(previous)
        assert mx.set_cache_limit(previous) == previous
    assert len(samples) == 24
    assert sum(refine for refine, _ in samples) == 18
    assert max(size for _, size in samples) > 0
    print(f"Metal batches={len(samples)}, max active+cache={max(s for _, s in samples)} bytes")


def test_hbond_validates_selectors_before_casting_and_excludes_self() -> None:
    import mlx.core as mx

    pos = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=np.float32)
    for bad in (True, 0.5, "0", np.bool_(False)):
        for pairs, acceptors in (([[bad, 1]], [2]), ([[0, bad]], [2]), ([[0, 1]], [bad])):
            with pytest.raises(ValueError, match="integer"):
                compute_hbonds(pos, pairs, acceptors)
    for bad in (np.array([2.0]), np.array([True]), np.array([[2]]), [2**64], [-1]):
        with pytest.raises(ValueError, match="acceptor"):
            compute_hbonds(pos, [[0, 1]], bad)
    for pairs, acceptors in (([], [2]), ([[0, 1]], []), ([[0, 1]], [0, 1])):
        result = compute_hbonds(pos, pairs, acceptors)
        assert result.triplets.shape == (0, 3) and result.contacts.shape == (1, 0)
    for source in (pos.tolist(), mx.array(pos)):
        result = compute_hbonds(source, mx.array([[0, 1]]), mx.array([2]))
        assert result.contacts.tolist() == [[True]]
    empty = compute_hbonds(np.empty((0, 3, 3)), [[0, 1]], [2])
    assert empty.contacts.shape == (0, 1) and empty.occupancy.tolist() == [0.0]


def test_hbond_admits_once_before_staging_and_only_promotes_selected_atoms(monkeypatch) -> None:
    import mlx_atomistic.analysis as analysis
    from mlx_atomistic import _admission

    frames = np.zeros((3, 17, 3), dtype=np.float32)
    frames[:, [8, 5, 2, 3, 10], 0] = [0, 1, 6, 5, 3]
    pairs, acceptors = [[8, 5], [2, 3]], [2, 3, 8, 5, 10]

    def deny(**kwargs):
        raise MemoryError("denied")

    def forbidden(*args, **kwargs):
        pytest.fail("read coordinates or constructed candidates before admission")

    with monkeypatch.context() as patch:
        patch.setattr(_admission, "admit", deny)
        patch.setattr(analysis, "_materialize_geometry_positions", forbidden)
        patch.setattr(analysis, "_hbond_triplets", forbidden)
        with pytest.raises(MemoryError, match="denied"):
            compute_hbonds(frames, pairs, acceptors)

    requests, staged_shapes = [], []
    admit = _admission.admit

    def record(*, additional_bytes):
        requests.append(additional_bytes)
        return admit(additional_bytes=additional_bytes)

    def stage(array, **kwargs):
        staged_shapes.append(array.shape)
        return as_mx_array(array, **kwargs)

    monkeypatch.setattr(_admission, "admit", record)
    monkeypatch.setattr(analysis, "as_mx_array", stage)
    monkeypatch.setattr(analysis, "_HBOND_SCRATCH_CAP_BYTES", 512)
    monkeypatch.setattr(analysis, "_normalize_positions", forbidden)
    result = compute_hbonds(frames, pairs, acceptors)
    assert len(requests) == 1 and requests[0] >= result.contacts.nbytes + result.triplets.nbytes
    assert staged_shapes.count((5, 3)) == 3 and (17, 3) not in staged_shapes
    assert result.triplets.tolist() == [
        [8, 5, 2], [8, 5, 3], [8, 5, 10], [2, 3, 8], [2, 3, 5], [2, 3, 10],
    ]
    np.testing.assert_array_equal(result.counts_per_frame, [2, 2, 2])
    frames[-1, -1, 2] = np.nan
    with pytest.raises(ValueError, match="positions must be finite"):
        compute_hbonds(frames, pairs, acceptors)


def test_electric_field_unit_conversion_projection_and_stark_shift() -> None:
    # Exact SI 2019 identity: 1 eV / (A * e) == 96.48533212331002 kJ / (mol * A * e) == 100 MV/cm.
    np.testing.assert_allclose(
        96.48533212331002 * KJ_MOL_ANGSTROM_E_TO_MV_CM,
        100.0,
        rtol=1e-14,
    )

    # Single +1e point charge at origin, probe at (2, 0, 0) A.
    pos = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    charges = np.array([1.0], dtype=np.float64)
    probe = np.array([2.0, 0.0, 0.0], dtype=np.float64)
    res = compute_local_electric_field(
        pos,
        charges,
        probe,
        mode="minimum_image",
        projection_axes=[3.0, 0.0, 0.0],
    )
    assert isinstance(res, ElectricFieldResult)
    assert res.field_kj_mol_a_e.shape == (1, 3)
    expected_kj = COULOMB_CONSTANT_KJ_MOL_ANGSTROM / 4.0
    expected_mv = expected_kj * KJ_MOL_ANGSTROM_E_TO_MV_CM
    np.testing.assert_allclose(res.field_kj_mol_a_e[0], [expected_kj, 0.0, 0.0], rtol=1e-12)
    np.testing.assert_allclose(res.field_mv_cm[0], [expected_mv, 0.0, 0.0], rtol=1e-12)
    np.testing.assert_allclose(res.magnitude_mv_cm[0], expected_mv, rtol=1e-12)
    assert res.projected_mv_cm is not None
    np.testing.assert_allclose(res.projected_mv_cm[0], expected_mv, rtol=1e-12)

    # Reversing projection axis flips the sign of projected_mv_cm.
    res_rev = compute_local_electric_field(
        pos,
        charges,
        probe,
        mode="minimum_image",
        projection_axes=[-5.0, 0.0, 0.0],
    )
    assert res_rev.projected_mv_cm is not None
    np.testing.assert_allclose(res_rev.projected_mv_cm[0], -expected_mv, rtol=1e-12)

    # Linear Stark shift: positive aligned delta_F with positive tuning rate -> red shift.
    delta_f = 10.0
    rate = 0.7
    dnu_only = stark_shift_from_field(delta_f, rate)
    assert isinstance(dnu_only, float)
    np.testing.assert_allclose(dnu_only, -7.0, atol=1e-12)

    dnu, shifted_nm = stark_shift_from_field(delta_f, rate, reference_wavelength_nm=500.0)
    expected_nm = 1.0e7 / (1.0e7 / 500.0 - 7.0)
    np.testing.assert_allclose(dnu, -7.0, atol=1e-12)
    np.testing.assert_allclose(shifted_nm, expected_nm, rtol=1e-12)
    assert shifted_nm > 500.0

    # Array input support.
    arr_dnu, arr_nm = stark_shift_from_field(
        np.array([-10.0, 0.0, 10.0]),
        rate,
        reference_wavelength_nm=488.0,
    )
    np.testing.assert_allclose(arr_dnu, [7.0, 0.0, -7.0], atol=1e-12)
    np.testing.assert_allclose(arr_nm[1], 488.0, atol=1e-12)
    assert arr_nm[0] < 488.0 < arr_nm[2]


def test_electric_field_minimum_image_finite_difference() -> None:
    rng = np.random.default_rng(11)
    cell = Cell.orthorhombic([14.0, 15.0, 16.0])
    positions = rng.uniform(1.0, 13.0, size=(6, 3))
    charges = np.array([0.6, -0.6, 0.4, -0.4, 0.8, -0.8], dtype=np.float64)
    probe = np.array([7.3, 6.2, 8.1], dtype=np.float64)
    # Keep all atoms well separated from probe.
    while np.min(np.linalg.norm(positions - probe[None, :], axis=-1)) < 1.5:
        positions = rng.uniform(1.0, 13.0, size=(6, 3))

    analytic = compute_local_electric_field(
        positions,
        charges,
        probe,
        cell=cell,
        mode="minimum_image",
    ).field_kj_mol_a_e[0]

    lengths = np.array([14.0, 15.0, 16.0], dtype=np.float64)

    def phi(point: np.ndarray) -> float:
        disp = point[None, :] - positions
        disp = disp - np.round(disp / lengths[None, :]) * lengths[None, :]
        dist = np.linalg.norm(disp, axis=-1)
        return float(COULOMB_CONSTANT_KJ_MOL_ANGSTROM * np.sum(charges / dist))

    h = 1e-6
    fd_field = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        step = np.zeros(3, dtype=np.float64)
        step[axis] = h
        fd_field[axis] = -(phi(probe + step) - phi(probe - step)) / (2.0 * h)

    np.testing.assert_allclose(analytic, fd_field, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    "cell_matrix",
    [
        np.diag([12.0, 13.0, 14.0]),
        np.array([[12.0, 0.0, 0.0], [2.8, 11.2, 0.0], [1.4, -1.9, 10.6]], dtype=np.float64),
    ],
)
def test_electric_field_ewald_finite_difference_and_pme_parity(cell_matrix: np.ndarray) -> None:
    positions = np.array(
        [
            [2.1, 3.2, 4.0],
            [8.4, 2.7, 3.1],
            [4.5, 9.1, 6.2],
            [9.8, 7.4, 8.5],
            [1.6, 8.2, 2.3],
            [6.7, 4.1, 9.2],
        ],
        dtype=np.float64,
    )
    charges = np.array([0.75, -0.75, 0.55, -0.55, 0.35, -0.35], dtype=np.float64)
    probes = np.array(
        [
            [5.2, 5.4, 5.1],
            [3.4, 6.8, 7.6],
        ],
        dtype=np.float64,
    )
    alpha = 0.32
    cutoff = 18.0
    kmax = 6

    ewald_res = compute_local_electric_field(
        positions,
        charges,
        probes,
        cell=cell_matrix,
        mode="ewald",
        alpha=alpha,
        cutoff=cutoff,
        kmax=kmax,
    )

    # Exact central finite-difference verification E == -grad_p phi_ewald(r_p) < 1e-8.
    h = 1e-6
    for probe_idx, probe in enumerate(probes):
        fd_field = np.zeros(3, dtype=np.float64)
        for axis in range(3):
            step = np.zeros(3, dtype=np.float64)
            step[axis] = h
            phi_plus = _reference_ewald_potential_fp64(
                positions,
                charges,
                probe + step,
                cell_matrix,
                alpha=alpha,
                cutoff=cutoff,
                kmax=kmax,
                coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
            )
            phi_minus = _reference_ewald_potential_fp64(
                positions,
                charges,
                probe - step,
                cell_matrix,
                alpha=alpha,
                cutoff=cutoff,
                kmax=kmax,
                coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
            )
            fd_field[axis] = -(phi_plus - phi_minus) / (2.0 * h)
        np.testing.assert_allclose(
            ewald_res.field_kj_mol_a_e[probe_idx],
            fd_field,
            rtol=1e-8,
            atol=1e-8,
        )

    # PME mode tightly reproduces exact Ewald on both orthorhombic and triclinic cells.
    pme_res = compute_local_electric_field(
        positions,
        charges,
        probes,
        cell=cell_matrix,
        mode="pme",
        alpha=alpha,
        cutoff=cutoff,
        pme_mesh_shape=(32, 32, 32),
        pme_order=5,
    )
    np.testing.assert_allclose(
        pme_res.field_mv_cm,
        ewald_res.field_mv_cm,
        rtol=1e-5,
        atol=1e-4,
    )

    # Default automatic alpha/cutoff in ewald and pme also agree tightly.
    ewald_auto = compute_local_electric_field(
        positions,
        charges,
        probes,
        cell=cell_matrix,
        mode="ewald",
    )
    pme_auto = compute_local_electric_field(
        positions,
        charges,
        probes,
        cell=cell_matrix,
        mode="pme",
    )
    np.testing.assert_allclose(
        ewald_auto.field_mv_cm,
        ewald_res.field_mv_cm,
        rtol=1e-5,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        pme_auto.field_mv_cm,
        ewald_res.field_mv_cm,
        rtol=2e-4,
        atol=5e-4,
    )


@pytest.mark.parametrize("mode", ["minimum_image", "ewald", "pme"])
def test_electric_field_exclude_indices_shared_and_per_probe(mode: str) -> None:
    cell = Cell.orthorhombic([14.0, 14.0, 14.0])
    # Atoms 0 and 1 form the chromophore, and atoms 2 through 5 are environment charges.
    positions = np.array(
        [
            [6.5, 7.0, 7.0],  # chromophore atom 0
            [7.7, 7.0, 7.0],  # chromophore atom 1
            [2.1, 3.4, 4.2],
            [11.2, 4.1, 5.3],
            [4.8, 10.7, 8.9],
            [10.3, 9.8, 3.1],
        ],
        dtype=np.float64,
    )
    charges = np.array([0.8, -0.8, 0.5, -0.5, 0.6, -0.6], dtype=np.float64)
    # Place probes directly on chromophore atom 0 and midpoint of chromophore bond.
    probes = np.array([[6.5, 7.0, 7.0], [7.1, 7.0, 7.0]], dtype=np.float64)

    with_excl = compute_local_electric_field(
        positions,
        charges,
        probes,
        exclude_indices=[0, 1],
        cell=cell,
        mode=mode,
        alpha=0.32,
    )
    env_only = compute_local_electric_field(
        positions[2:],
        charges[2:],
        probes,
        cell=cell,
        mode=mode,
        alpha=0.32,
    )
    np.testing.assert_allclose(with_excl.field_mv_cm, env_only.field_mv_cm, rtol=1e-6, atol=1e-6)

    # Per-probe exclusions: probe 0 excludes [0, 1], probe 1 excludes [0, 1, 2, 3].
    per_probe = compute_local_electric_field(
        positions,
        charges,
        probes,
        exclude_indices=[[0, 1], [0, 1, 2, 3]],
        cell=cell,
        mode=mode,
        alpha=0.32,
    )
    ref_p1 = compute_local_electric_field(
        positions[4:],
        charges[4:],
        probes[1],
        cell=cell,
        mode=mode,
        alpha=0.32,
    )
    np.testing.assert_allclose(
        per_probe.field_mv_cm[0],
        env_only.field_mv_cm[0],
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        per_probe.field_mv_cm[1],
        ref_p1.field_mv_cm[0],
        rtol=1e-6,
        atol=1e-6,
    )


def test_electric_field_multiframe_moving_probes_and_varying_cells() -> None:
    pos_frame0 = np.array([[2.0, 2.0, 2.0], [8.0, 2.0, 2.0]], dtype=np.float64)
    pos_frame1 = pos_frame0 + np.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=np.float64)
    traj_pos = np.stack([pos_frame0, pos_frame1], axis=0)
    charges = np.array([1.0, -1.0], dtype=np.float64)
    probes = np.array([[[5.0, 2.0, 2.0]], [[5.0, 2.5, 2.0]]], dtype=np.float64)
    cells = np.array([[12.0, 12.0, 12.0], [12.5, 12.5, 12.5]], dtype=np.float64)
    axes = np.array([[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]], dtype=np.float64)

    res = compute_local_electric_field(
        traj_pos,
        charges,
        probes,
        cell=cells,
        mode="ewald",
        projection_axes=axes,
    )
    assert res.field_mv_cm.shape == (2, 1, 3)
    assert res.magnitude_mv_cm.shape == (2, 1)
    assert res.projected_mv_cm is not None
    assert res.projected_mv_cm.shape == (2, 1)
    # Field points from +1e (x=2) toward -1e (x=8), so +x projection is positive.
    assert np.all(res.projected_mv_cm > 0.0)


def test_long_chain_unwrap_3frame_cell_disambiguation_and_edge_cases() -> None:
    # Polymer chain longer than 1.5x box length wraps across periodic walls twice.
    box = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    n_beads = 16
    true_chain = np.zeros((n_beads, 3), dtype=np.float64)
    true_chain[:, 0] = np.arange(n_beads, dtype=np.float64) * 1.1
    true_chain[:, 1] = 2.0 + 0.3 * np.sin(np.arange(n_beads, dtype=np.float64))
    bonds = np.column_stack([np.arange(n_beads - 1), np.arange(1, n_beads)])
    wrapped_raw = true_chain - np.floor(true_chain / box[None, :]) * box[None, :]
    unwrapped = unwrap_molecules(wrapped_raw, bonds, cell=box)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(unwrapped, axis=0), axis=-1),
        np.linalg.norm(np.diff(true_chain, axis=0), axis=-1),
        atol=1e-12,
    )

    # Single-atom wrapping when bonds and molecule_ids are both None.
    atoms_out = np.array([[-1.2, 12.4, 25.6], [10.5, -0.3, 3.2]], dtype=np.float64)
    atoms_in = wrap_molecules_to_box(atoms_out, cell=box)
    assert np.all(atoms_in >= 0.0) and np.all(atoms_in < 10.0)

    # 3-frame NPT orthorhombic (3, 3) lengths vs 3-frame static (3, 3) triclinic matrix.
    npt_lengths = np.array([[10.0, 10.0, 10.0], [12.0, 12.0, 12.0], [14.0, 14.0, 14.0]])
    pair_frames = np.array(
        [
            [[0.5, 0.0, 0.0], [9.5, 0.0, 0.0]],
            [[0.5, 0.0, 0.0], [11.0, 0.0, 0.0]],
            [[0.5, 0.0, 0.0], [12.5, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    dists_npt = compute_distances(pair_frames, [[0, 1]], cell=npt_lengths)
    np.testing.assert_allclose(dists_npt[:, 0], [1.0, 1.5, 2.0], atol=1e-12)

    tri_static = np.array([[10.0, 0.0, 0.0], [2.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    dists_tri = compute_distances(pair_frames, [[0, 1]], cell=tri_static)
    np.testing.assert_allclose(dists_tri[0, 0], 1.0, atol=1e-12)

    # Weighted Kabsch alignment strictly outperforms unweighted on weighted RMSD.
    ref = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        dtype=np.float64,
    )
    mob = ref.copy()
    mob[3] += np.array([1.5, -0.8, 0.6])
    weights = np.array([10.0, 10.0, 10.0, 0.1], dtype=np.float64)
    _, w_rmsd, _, _ = kabsch_align(mob, ref, weights=weights)
    aligned_unw, _, _, _ = kabsch_align(mob, ref)
    unw_weighted_rmsd = compute_rmsd(aligned_unw, ref, align=False, weights=weights)
    assert w_rmsd < unw_weighted_rmsd

    # RMSF with explicit reference and atom_indices.
    traj_ref = np.stack([ref + np.array([0.0, 0.0, 0.5]), ref - np.array([0.0, 0.0, 0.5])])
    rmsf_ref = compute_rmsf(traj_ref, reference=ref, atom_indices=[0, 1, 2], align=False)
    np.testing.assert_allclose(rmsf_ref, [0.5, 0.5, 0.5], atol=1e-12)

    # Single-frame compute_hbonds and exclusion of self triplets (A == D or A == H).
    single_hb = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.8, 0.0, 0.0]], dtype=np.float64)
    hb_single = compute_hbonds(single_hb, [[0, 1]], [0, 1, 2])
    assert hb_single.triplets.tolist() == [[0, 1, 2]]
    assert hb_single.contacts.shape == (1, 1)
    assert bool(hb_single.contacts[0, 0]) is True

    # Minimum-image cutoff filtering and probe-on-charge singularity guard.
    charges = np.array([1.0, -1.0], dtype=np.float64)
    coords = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]], dtype=np.float64)
    probe = np.array([2.0, 0.0, 0.0], dtype=np.float64)
    cut_res = compute_local_electric_field(coords, charges, probe, cutoff=4.0)
    only_near = compute_local_electric_field(coords[:1], charges[:1], probe)
    np.testing.assert_allclose(cut_res.field_mv_cm, only_near.field_mv_cm, atol=1e-12)

    with pytest.raises(ValueError, match="coincides"):
        compute_local_electric_field(coords, charges, coords[0])


def test_unwrap_disconnected_bonded_subcomponents_in_same_molecule_id() -> None:
    """Verify disconnected bonded fragments sharing one molecule_id unwrap intact."""

    box = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    # Atoms (0, 1) and (2, 3) are two bonded dimers assigned the same molecule_id=0.
    # Dimer (2, 3) straddles the x=0/10 periodic boundary.
    true_pos = np.array(
        [
            [1.0, 5.0, 5.0],
            [2.0, 5.0, 5.0],
            [-0.4, 5.0, 5.0],
            [-1.6, 5.0, 5.0],
        ],
        dtype=np.float64,
    )
    wrapped = true_pos - np.floor(true_pos / box[None, :]) * box[None, :]
    bonds = np.array([[0, 1], [2, 3]], dtype=np.int64)
    molecule_ids = np.array([0, 0, 0, 0], dtype=np.int64)

    unwrapped = unwrap_molecules(wrapped, bonds, cell=box, molecule_ids=molecule_ids)
    # Every bond length must remain exact (1.0 A for (0,1) and 1.2 A for (2,3)),
    # and dimer (2,3) must stay anchored near atom 0 instead of splitting across the box.
    assert float(np.linalg.norm(unwrapped[1] - unwrapped[0])) == pytest.approx(1.0, abs=1e-12)
    assert float(np.linalg.norm(unwrapped[3] - unwrapped[2])) == pytest.approx(1.2, abs=1e-12)
    assert float(np.linalg.norm(unwrapped[2] - unwrapped[0])) == pytest.approx(1.4, abs=1e-12)


def test_analysis_validation_and_edge_case_regressions() -> None:
    """Cover DCD angle validation, ambiguous (3,3) cells, weight permutations, and hbond guards."""

    from mlx_atomistic.analysis import _cell_matrices_from_lengths_angles

    # P1-3: Non-finite or out-of-range DCD cell angles must raise ValueError.
    for bad_angles in (
        [[np.nan, 90.0, 90.0]],
        [[0.0, 90.0, 90.0]],
        [[180.0, 90.0, 90.0]],
        [[90.0, -10.0, 90.0]],
    ):
        with pytest.raises(ValueError, match="angles"):
            _cell_matrices_from_lengths_angles(
                np.array([[10.0, 10.0, 10.0]], dtype=np.float64),
                np.array(bad_angles, dtype=np.float64),
            )

    # P1-4: Ambiguous all-positive (3, 3) array on a 3-frame trajectory fails closed.
    pair_frames = np.zeros((3, 2, 3), dtype=np.float64)
    pair_frames[:, 1, 0] = 2.0
    ambiguous = np.array(
        [[10.0, 2.0, 1.0], [1.0, 10.0, 2.0], [2.0, 1.0, 10.0]],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="ambiguous"):
        compute_distances(pair_frames, [[0, 1]], cell=ambiguous)
    # Passing Cell.triclinic disambiguates cleanly.
    d_tri = compute_distances(pair_frames, [[0, 1]], cell=Cell.triclinic(ambiguous))
    np.testing.assert_allclose(d_tri[:, 0], [2.0, 2.0, 2.0], atol=1e-6)

    # P2-4: Single-frame (1, 3) cell produces a clear error message.
    with pytest.raises(ValueError, match="single-frame 2D cell input"):
        compute_distances(pair_frames[0], [[0, 1]], cell=np.array([[10.0, 10.0, 10.0]]))

    # P2-1: Full-length weights are permuted when atom_indices is a full-length permutation.
    ref = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        dtype=np.float64,
    )
    mob = ref.copy()
    mob[3] += np.array([1.0, 0.0, 0.0])
    weights = np.array([10.0, 10.0, 10.0, 0.1], dtype=np.float64)
    perm = np.array([3, 2, 1, 0], dtype=np.int64)
    _, rmsd_id, _, _ = kabsch_align(mob, ref, weights=weights)
    _, rmsd_perm, _, _ = kabsch_align(mob, ref, weights=weights, atom_indices=perm)
    assert rmsd_perm == pytest.approx(rmsd_id, rel=1e-12, abs=1e-12)

    # P2-2: Degenerate donor == hydrogen self-pairs fail closed in compute_hbonds.
    with pytest.raises(ValueError, match="self-pairs"):
        compute_hbonds(ref, [[0, 0]], [1, 2])


def test_stark_electric_field_anisotropic_skewed_auto_alpha_and_input_validation() -> None:
    """Verify auto PME/Ewald on elongated/skewed boxes, large offsets, and dtype validation."""

    # 1. Elongated orthorhombic box [10, 10, 40] auto PME vs explicit Ewald reference.
    rng = np.random.default_rng(17)
    box_long = np.array([10.0, 10.0, 40.0], dtype=np.float64)
    pos_long = rng.uniform(0.05, 0.95, size=(10, 3)) * box_long[None, :]
    q_long = np.array([0.6, -0.6, 0.4, -0.4, 0.5, -0.5, 0.3, -0.3, 0.2, -0.2], dtype=np.float64)
    probe_long = np.array([[5.0, 5.0, 20.0]], dtype=np.float64)

    ewald_ref = compute_local_electric_field(
        pos_long,
        q_long,
        probe_long,
        cell=box_long,
        mode="ewald",
        alpha=0.25,
        cutoff=14.0,
        kmax=16,
    )
    pme_auto = compute_local_electric_field(
        pos_long,
        q_long,
        probe_long,
        cell=box_long,
        mode="pme",
        pme_mesh_shape=(16, 16, 48),
    )
    np.testing.assert_allclose(pme_auto.field_mv_cm, ewald_ref.field_mv_cm, rtol=2e-2, atol=0.1)

    # 2. Highly skewed triclinic cell auto Ewald matches explicit high-kmax Ewald.
    H_skew = np.array([[18.0, 0.0, 0.0], [9.0, 10.0, 0.0], [4.0, 3.0, 10.0]], dtype=np.float64)
    pos_skew = rng.uniform(0.1, 0.9, size=(8, 3)) @ H_skew
    q_skew = np.array([0.5, -0.5, 0.3, -0.3, 0.4, -0.4, 0.2, -0.2], dtype=np.float64)
    probe_skew = (np.array([[0.5, 0.5, 0.5]]) @ H_skew).astype(np.float64)
    ewald_auto = compute_local_electric_field(
        pos_skew, q_skew, probe_skew, cell=H_skew, mode="ewald"
    )
    ewald_tight = compute_local_electric_field(
        pos_skew,
        q_skew,
        probe_skew,
        cell=H_skew,
        mode="ewald",
        alpha=0.35,
        cutoff=12.0,
        kmax=10,
    )
    np.testing.assert_allclose(
        ewald_auto.field_mv_cm, ewald_tight.field_mv_cm, rtol=1e-4, atol=1e-4
    )

    # 3. Large coordinate offset wrapped in FP64 before FP32 PME cast stays invariant.
    box_cubic = np.array([12.0, 12.0, 12.0], dtype=np.float64)
    pos_c = rng.uniform(0.5, 11.5, size=(6, 3))
    q_c = np.array([0.5, -0.5, 0.4, -0.4, 0.3, -0.3], dtype=np.float64)
    probe_c = np.array([[6.0, 6.0, 6.0]], dtype=np.float64)
    shift = np.array([120000.0, -240000.0, 360000.0], dtype=np.float64)
    base_pme = compute_local_electric_field(
        pos_c, q_c, probe_c, cell=box_cubic, mode="pme", alpha=0.32, pme_mesh_shape=(20, 20, 20)
    )
    shifted_pme = compute_local_electric_field(
        pos_c + shift,
        q_c,
        probe_c + shift,
        cell=box_cubic,
        mode="pme",
        alpha=0.32,
        pme_mesh_shape=(20, 20, 20),
    )
    np.testing.assert_allclose(
        shifted_pme.field_mv_cm, base_pme.field_mv_cm, rtol=1e-5, atol=1e-5
    )

    # 4. Boolean (Python and NumPy), float exclude_indices, bool kmax fail closed,
    #    while per-probe sets and empty sets work cleanly.
    probes_two = np.array([[6.0, 6.0, 6.0], [3.0, 3.0, 3.0]], dtype=np.float64)
    res_sets = compute_local_electric_field(
        pos_c, q_c, probes_two, cell=box_cubic, exclude_indices=[{0, 1}, set()]
    )
    res_lists = compute_local_electric_field(
        pos_c, q_c, probes_two, cell=box_cubic, exclude_indices=[[0, 1], []]
    )
    np.testing.assert_allclose(res_sets.field_mv_cm, res_lists.field_mv_cm, atol=1e-12)

    with pytest.raises(ValueError, match="integer"):
        compute_local_electric_field(
            pos_c, q_c, probe_c, cell=box_cubic, exclude_indices=[True, False]
        )
    with pytest.raises(ValueError, match="integer"):
        compute_local_electric_field(
            pos_c, q_c, probe_c, cell=box_cubic, exclude_indices=[np.bool_(True), 1]
        )
    with pytest.raises(ValueError, match="integer"):
        compute_local_electric_field(
            pos_c, q_c, probe_c, cell=box_cubic, exclude_indices=[0.5]
        )
    with pytest.raises(ValueError, match="positive integer"):
        compute_local_electric_field(
            pos_c, q_c, probe_c, cell=box_cubic, mode="ewald", kmax=True  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="positive integer"):
        compute_local_electric_field(
            pos_c,
            q_c,
            probe_c,
            cell=box_cubic,
            mode="ewald",
            kmax=np.bool_(True),  # type: ignore[arg-type]
        )


@pytest.mark.gpu
def test_pme_electric_field_metal_matches_cpu(monkeypatch) -> None:
    from tests.helpers.metal import metal_device

    rng = np.random.default_rng(77)
    box = np.array([14.0, 14.0, 14.0], dtype=np.float64)
    positions = rng.uniform(0.5, 13.5, size=(12, 3))
    charges = np.array([0.5, -0.5] * 6, dtype=np.float64)
    probes = np.array([[4.2, 6.1, 7.3], [9.8, 3.5, 10.2]], dtype=np.float64)

    cpu_res = compute_local_electric_field(
        positions,
        charges,
        probes,
        cell=box,
        mode="pme",
        alpha=0.32,
        pme_mesh_shape=(24, 24, 24),
        pme_order=5,
    )
    with metal_device(monkeypatch):
        gpu_res = compute_local_electric_field(
            positions,
            charges,
            probes,
            cell=box,
            mode="pme",
            alpha=0.32,
            pme_mesh_shape=(24, 24, 24),
            pme_order=5,
        )
    np.testing.assert_allclose(gpu_res.field_mv_cm, cpu_res.field_mv_cm, rtol=1e-4, atol=1e-4)


def test_geometry_selector_validation_and_empty_shapes() -> None:
    """Reject non-integer/bool selectors while preserving valid ints, arrays, and empty shapes."""

    coords = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    traj = np.stack([coords, coords + 0.25], axis=0)

    # Reject floats, booleans (including mixed bool/int lists before array inference), and strings.
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_distances(coords, [[0, 1.9]])
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_angles(coords, [[0, True, 2]])
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_angles(coords, [[0, np.bool_(True), 2]])
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_dihedrals(coords, [[0, 1, 2, 3.9]])
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_dihedrals(coords, [[0, 1, 2, "3"]])
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_distances(coords, np.array([[0.0, 1.9]]))
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_angles(coords, np.array([[False, True, False]]))
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_dihedrals(coords, np.array([[0, 1, 2, 3]], dtype=object))
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_distances(coords, as_mx_array([[0.0, 1.0]]))
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_distances(coords, "01")
    with pytest.raises(ValueError, match="integer atom indices"):
        compute_distances(coords, ["01"])
    with pytest.raises(ValueError, match="must lie in"):
        compute_distances(coords, np.array([[0, 2**63]], dtype=np.uint64))

    # Unsized iterators/generators are rejected without consuming any elements.
    consumed = 0

    def _sentinel_iter():
        nonlocal consumed
        for row in ([0, 1], [1, 2], [2, 3], [0, 3]):
            consumed += 1
            yield row

    with pytest.raises(ValueError, match="sequence or array"):
        compute_distances(coords, _sentinel_iter())
    assert consumed == 0

    # Numeric numpy arrays must not be scanned elementwise in Python.
    class _NoPythonIterArray(np.ndarray):
        def __iter__(self):
            raise AssertionError("numeric selector array was iterated in Python")

    no_iter_pairs = np.array([[0, 1], [1, 2]], dtype=np.int32).view(_NoPythonIterArray)
    np.testing.assert_allclose(compute_distances(coords, no_iter_pairs), [1.0, 1.0], atol=1e-12)

    # Valid Python/NumPy integer mixes, nested tuples, list of 1D int arrays, and MLX int arrays.
    np.testing.assert_allclose(
        compute_distances(coords, [(np.int32(0), np.uint8(1)), np.array([1, 2], dtype=np.int16)]),
        [1.0, 1.0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        compute_angles(
            coords,
            as_mx_array([[0, 1, 2]]).astype(__import__("mlx.core").core.int32),
            degrees=True,
        ),
        [90.0],
        atol=1e-12,
    )

    # Empty selections preserve exact single-frame and multi-frame output shapes.
    for fn, width in ((compute_distances, 2), (compute_angles, 3), (compute_dihedrals, 4)):
        for empty_sel in ([], (), np.empty((0, width), dtype=np.int64), np.array([])):
            single_out = fn(coords, empty_sel)
            multi_out = fn(traj, empty_sel)
            assert single_out.shape == (0,) and single_out.dtype == np.float64
            assert multi_out.shape == (2, 0) and multi_out.dtype == np.float64


def test_geometry_refuses_undefined_angles_and_preserves_valid_boundaries() -> None:
    """Refuse collapsed bonds and collinear torsions while preserving valid boundary angles."""

    coords = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [-1.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [8.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    cube8 = Cell.cubic(8.0)

    # Genuine zero distance is preserved.
    np.testing.assert_allclose(compute_distances(coords, [[1, 6]], cell=cube8), [0.0], atol=1e-15)

    # 0 and pi bond angles made of nonzero bonds are preserved.
    np.testing.assert_allclose(
        compute_angles(coords, [[5, 1, 2], [1, 2, 5]]),
        [np.pi, 0.0],
        atol=1e-12,
    )

    # Collapsed minimum-image bond in angle and dihedral is refused.
    with pytest.raises(ValueError, match=r"bond angle.*\(0, 1, 6\).*zero-length bond"):
        compute_angles(coords, [[0, 1, 6]], cell=cube8)
    with pytest.raises(ValueError, match=r"dihedral angle.*\(6, 1, 2, 3\).*zero-length bond"):
        compute_dihedrals(coords, [[6, 1, 2, 3]], cell=cube8)

    # Collinear torsion is refused rather than silently returning 0.
    with pytest.raises(ValueError, match=r"dihedral angle.*\(5, 1, 2, 4\).*collinear"):
        compute_dihedrals(coords, [[5, 1, 2, 4]])

    # Tilted triclinic periodic-image bond collapse is also refused.
    tilted = np.array([[8.0, 0.0, 0.0], [2.5, 7.5, 0.0], [-1.0, 1.5, 7.0]], dtype=np.float64)
    tilted_coords = coords.copy()
    tilted_coords[6] = tilted_coords[1] + tilted[0] - tilted[1] + tilted[2]
    with pytest.raises(ValueError, match="zero-length bond"):
        compute_angles(tilted_coords, [[0, 1, 6]], cell=tilted)

    # Multi-frame inputs report the failing frame and selection index.
    good = coords.copy()
    good[6] = [2.0, 0.0, 0.0]
    traj_angle = np.stack([good, good, coords], axis=0)
    with pytest.raises(ValueError, match=r"frame 2, index 1.*\(0, 1, 6\)"):
        compute_angles(traj_angle, [[0, 1, 2], [0, 1, 6]], cell=cube8)
    bad_dih_frame = good.copy()
    bad_dih_frame[0] = [0.0, 0.0, -1.0]
    traj_dih = np.stack([good, bad_dih_frame], axis=0)
    with pytest.raises(ValueError, match=r"frame 1, index 1.*\(0, 1, 2, 4\)"):
        compute_dihedrals(traj_dih, [[3, 2, 1, 6], [0, 1, 2, 4]])

    # Small well-defined departure from collinearity preserves exact signed torsion.
    perturbed = coords.copy()
    perturbed[5] = [0.0, 1.0e-8, -1.0]
    np.testing.assert_allclose(
        compute_dihedrals(perturbed, [[5, 1, 2, 4]]),
        [0.5 * np.pi],
        atol=1e-7,
    )

    # Cis, trans (+pi), and +-pi/2 stay in (-pi, pi] and are invariant across length scales.
    for scale in (1.0e-9, 1.0, 1.0e9):
        scaled = coords * scale
        cis_coords = scaled.copy()
        cis_coords[6] = np.array([1.0, 0.0, 1.0]) * scale
        neg_coords = scaled.copy()
        neg_coords[6] = np.array([0.0, -1.0, 1.0]) * scale
        np.testing.assert_allclose(
            compute_dihedrals(cis_coords, [[0, 1, 2, 6], [0, 1, 2, 3], [0, 1, 2, 4]]),
            [0.0, 0.5 * np.pi, np.pi],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            compute_dihedrals(neg_coords, [[0, 1, 2, 6]]),
            [-0.5 * np.pi],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            compute_angles(scaled, [[0, 1, 2]]),
            [0.5 * np.pi],
            atol=1e-12,
        )

    # Exact translation invariance under large common offset (2**47) and elongated slab cells.
    shifted_coords = coords + float(2**47)
    np.testing.assert_allclose(
        compute_angles(shifted_coords, [[0, 1, 2]]), [0.5 * np.pi], atol=1e-12
    )
    np.testing.assert_allclose(
        compute_dihedrals(shifted_coords, [[0, 1, 2, 3]]), [0.5 * np.pi], atol=1e-12
    )
    np.testing.assert_allclose(
        compute_angles(shifted_coords, [[0, 1, 2]], cell=cube8), [0.5 * np.pi], atol=1e-12
    )
    np.testing.assert_allclose(
        compute_dihedrals(shifted_coords, [[0, 1, 2, 3]], cell=cube8), [0.5 * np.pi], atol=1e-12
    )
    slab = np.array([1.0e8, 1.0e8, 8.0], dtype=np.float64)
    slab_coords = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0e-5], [0.0, 1.0e-5, 1.0e-5], [1.0e-5, 1.0e-5, 1.0e-5]],
        dtype=np.float64,
    )
    slab_coords[0, 2] += 8.0
    np.testing.assert_allclose(
        compute_angles(slab_coords, [[0, 1, 2]], cell=slab), [0.5 * np.pi], atol=1e-12
    )
    np.testing.assert_allclose(
        compute_dihedrals(slab_coords, [[0, 1, 2, 3]], cell=slab), [-0.5 * np.pi], atol=1e-12
    )


def test_geometry_float32_promotion_parity_and_input_routes() -> None:
    """Promote gathered float32 operands to float64 before displacement arithmetic."""

    import mlx.core as mx

    # Cancellation-sensitive float32 operand pair across a periodic box:
    # float32(1000.0) - float32(1e-4) loses ~22% of the wrapped x-displacement,
    # shifting the bond angle by ~0.099 rad if subtraction occurs before float64
    # promotion.
    box = np.array([1000.0, 1000.0, 1000.0], dtype=np.float64)
    coords_f32 = np.array(
        [
            [1000.0, 1.0e-4, 0.0],
            [1.0e-4, 0.0, 0.0],
            [1.0e-4, 1.0e-4, 0.0],
            [1.0e-4, 1.0e-4, 1.0e-4],
            [1.0e-4, 2.0e-4, 1.0e-4],
        ],
        dtype=np.float32,
    )
    coords_f64 = coords_f32.astype(np.float64)

    # Confirm subtracting in float32 before float64 promotion visibly corrupts the angle.
    raw_ji_f32 = (coords_f32[0] - coords_f32[1]).astype(np.float64)
    raw_jk_f32 = (coords_f32[2] - coords_f32[1]).astype(np.float64)
    vec_ji_bad = raw_ji_f32 - np.round(raw_ji_f32 / box) * box
    vec_jk_bad = raw_jk_f32 - np.round(raw_jk_f32 / box) * box
    u1_bad = vec_ji_bad / np.linalg.norm(vec_ji_bad)
    u2_bad = vec_jk_bad / np.linalg.norm(vec_jk_bad)
    naive_angle = float(
        np.arctan2(np.linalg.norm(np.cross(u1_bad, u2_bad)), np.dot(u1_bad, u2_bad))
    )
    ref_angle = float(compute_angles(coords_f64, [[0, 1, 2]], cell=box)[0])
    assert abs(naive_angle - ref_angle) > 0.05

    # NumPy float32, MLX float32, and Python nested sequences match float64-promoted inputs.
    triplets = [[0, 1, 2], [1, 2, 3]]
    quads = [[0, 1, 2, 3], [1, 2, 3, 4]]
    pairs = [[0, 1], [0, 2], [3, 4]]

    for candidate in (
        coords_f32,
        mx.array(coords_f32, dtype=mx.float32),
        coords_f32.tolist(),
    ):
        np.testing.assert_array_equal(
            compute_distances(candidate, pairs, cell=box),
            compute_distances(coords_f64, pairs, cell=box),
        )
        np.testing.assert_array_equal(
            compute_angles(candidate, triplets, cell=box),
            compute_angles(coords_f64, triplets, cell=box),
        )
        np.testing.assert_array_equal(
            compute_dihedrals(candidate, quads, cell=box),
            compute_dihedrals(coords_f64, quads, cell=box),
        )


def test_geometry_bounded_preflight_blocks_and_solvent_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify single shared preflight, early denial, block parity, and no float64 solvent copy."""

    import tracemalloc

    import mlx.core as mx

    import mlx_atomistic.analysis as analysis_mod
    from mlx_atomistic import _admission

    rng = np.random.default_rng(19)
    n_frames = 10
    n_atoms = 18
    traj_f32 = rng.uniform(0.5, 6.5, size=(n_frames, n_atoms, 3)).astype(np.float32)
    cell = np.array([[9.0, 0.0, 0.0], [1.4, 8.8, 0.0], [-0.7, 0.9, 9.2]], dtype=np.float64)
    pairs = np.array([[i, (i + 1) % n_atoms] for i in range(12)], dtype=np.int32)
    triplets = np.array(
        [[i, (i + 1) % n_atoms, (i + 2) % n_atoms] for i in range(12)], dtype=np.int32
    )
    quads = np.array(
        [[i, (i + 1) % n_atoms, (i + 2) % n_atoms, (i + 3) % n_atoms] for i in range(12)],
        dtype=np.int32,
    )

    ref_d = compute_distances(traj_f32.astype(np.float64), pairs, cell=cell)
    ref_a = compute_angles(traj_f32.astype(np.float64), triplets, cell=cell)
    ref_t = compute_dihedrals(traj_f32.astype(np.float64), quads, cell=cell)

    # 1. Early admission denial fires before coordinate materialization, finiteness, or cell work.
    materialize_calls = 0

    def _forbid_materialize(*_args, **_kwargs):
        nonlocal materialize_calls
        materialize_calls += 1
        pytest.fail("materialization ran after denied preflight")

    with monkeypatch.context() as scoped:
        scoped.setattr(analysis_mod, "_materialize_geometry_positions", _forbid_materialize)
        scoped.setattr(
            _admission, "admit", lambda **_kw: (_ for _ in ()).throw(MemoryError("denied"))
        )
        for fn, sel in (
            (compute_distances, pairs),
            (compute_angles, triplets),
            (compute_dihedrals, quads),
        ):
            with pytest.raises(MemoryError, match="denied"):
                fn(traj_f32, sel, cell=cell)
    assert materialize_calls == 0

    # 2. Block-boundary parity across frame blocks, selection blocks, and finiteness chunks,
    #    using one shared _admission.admit call per public operation.
    admit_calls: list[int] = []
    orig_admit = _admission.admit

    def _spy_admit(*, additional_bytes: int, **kwargs):
        admit_calls.append(int(additional_bytes))
        return orig_admit(additional_bytes=additional_bytes, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", _spy_admit)
        # Force multi-frame blocking (all selections per frame, multiple frame blocks).
        scoped.setattr(analysis_mod, "_GEOMETRY_SCRATCH_CAP_BYTES", 24_000)
        scoped.setattr(analysis_mod, "_GEOMETRY_FINITE_BLOCK_ELEMS", 60)
        np.testing.assert_array_equal(compute_distances(traj_f32, pairs, cell=cell), ref_d)
        np.testing.assert_array_equal(compute_angles(traj_f32, triplets, cell=cell), ref_a)
        np.testing.assert_array_equal(compute_dihedrals(traj_f32, quads, cell=cell), ref_t)
        assert len(admit_calls) == 3 and all(val > 0 for val in admit_calls)

        # Force multi-selection blocking (frame_block == 1, multiple selection blocks).
        admit_calls.clear()
        scoped.setattr(analysis_mod, "_GEOMETRY_SCRATCH_CAP_BYTES", 4_500)
        np.testing.assert_array_equal(compute_distances(traj_f32, pairs, cell=cell), ref_d)
        np.testing.assert_array_equal(compute_angles(traj_f32, triplets, cell=cell), ref_a)
        np.testing.assert_array_equal(compute_dihedrals(traj_f32, quads, cell=cell), ref_t)
        assert len(admit_calls) == 3

        # Unselected non-finite atom in the last finiteness chunk is still caught.
        bad_traj = traj_f32.copy()
        bad_traj[-1, -1, 2] = np.nan
        with pytest.raises(ValueError, match="positions must be finite"):
            compute_dihedrals(bad_traj, [[0, 1, 2, 3]], cell=cell)

        # Row-major first-failure location is preserved across selection and frame blocks.
        collapsed = traj_f32.copy()
        collapsed[3, 5] = collapsed[3, 4]
        collapsed[4, 1] = collapsed[4, 0]
        with pytest.raises(ValueError, match=r"frame 3, index 3.*\(3, 4, 5\)"):
            compute_angles(collapsed, triplets, cell=cell)

    # 3. Adding unselected solvent atoms does not allocate a full float64 trajectory copy.
    base_coords = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
            [2.0, 0.5, 0.0],
            [2.0, 1.5, 0.0],
            [2.0, 1.5, 1.0],
        ],
        dtype=np.float32,
    )
    small_traj = np.broadcast_to(base_coords, (32, 8, 3)).copy()
    solvated_traj = np.zeros((32, 4096, 3), dtype=np.float32)
    solvated_traj[:, :8, :] = small_traj
    two_quads = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64)
    # Warm up once before measuring traced allocations.
    ref_two = compute_dihedrals(small_traj, two_quads)

    def _measure_peak(arr) -> tuple[np.ndarray, int]:
        tracemalloc.start()
        try:
            res = compute_dihedrals(arr, two_quads)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return res, int(peak)

    out_small, peak_small = _measure_peak(small_traj)
    out_solv, peak_solv = _measure_peak(solvated_traj)
    np.testing.assert_array_equal(out_small, ref_two)
    np.testing.assert_array_equal(out_solv, ref_two)
    # A full float64 copy of (32, 4096, 3) alone would exceed 3.1 MB.
    assert peak_solv < 256 * 1024
    assert peak_solv - peak_small < 256 * 1024

    # MLX float32 input also stays bounded without promoting unselected atoms to float64.
    solvated_mx = mx.array(solvated_traj, dtype=mx.float32)
    mx.eval(solvated_mx)
    out_mx, peak_mx = _measure_peak(solvated_mx)
    np.testing.assert_array_equal(out_mx, ref_two)
    assert peak_mx < 256 * 1024

    # 4. Nested sequences of arrays/lists are admitted for full staged size plus piece temporaries,
    #    and inputs with unknowable shapes (arbitrary __array__ wrappers) fail before conversion.
    seq_src = np.tile(
        np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 2.0], [2.0, 0.0, 2.0]]),
        (32, 32, 1),
    )
    seq_ref = compute_dihedrals(seq_src, [[0, 1, 2, 3]])
    for nested in ([list(frame) for frame in seq_src], seq_src.tolist()):
        admitted: list[int] = []

        def _record_admit(*, additional_bytes: int, _sink: list[int] = admitted, **kw):
            _sink.append(int(additional_bytes))
            return orig_admit(additional_bytes=additional_bytes, **kw)

        with monkeypatch.context() as scoped:
            scoped.setattr(_admission, "admit", _record_admit)
            tracemalloc.start()
            try:
                out_nested = compute_dihedrals(nested, [[0, 1, 2, 3]])
                _, peak_nested = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        np.testing.assert_array_equal(out_nested, seq_ref)
        assert len(admitted) == 1
        assert admitted[0] >= peak_nested

    # Denied admission stops nested-sequence staging before allocating the float64 buffer.
    with monkeypatch.context() as scoped:
        scoped.setattr(analysis_mod, "_materialize_geometry_positions", _forbid_materialize)
        scoped.setattr(
            _admission, "admit", lambda **_kw: (_ for _ in ()).throw(MemoryError("denied"))
        )
        with pytest.raises(MemoryError, match="denied"):
            compute_dihedrals([list(frame) for frame in seq_src], [[0, 1, 2, 3]])
    assert materialize_calls == 0

    # Unknown __array__ wrappers and ragged frames are rejected before unbounded conversion.
    class _UnknowableArray:
        def __array__(self, dtype=None):
            pytest.fail("__array__ was converted despite unknowable shape")

    with pytest.raises(ValueError, match="NumPy array, MLX array, or 2D/3D sequence"):
        compute_dihedrals(_UnknowableArray(), [[0, 1, 2, 3]])

    ragged = [seq_src[0].tolist(), seq_src[1, :4].tolist()]
    with pytest.raises(ValueError, match="consistent shape"):
        compute_dihedrals(ragged, [[0, 1, 2, 3]])


def test_ewald_electric_field_large_cell_resolution_warning_and_quiet_controls():
    """Verify one-per-call warning for under-resolved explicit Ewald and quiet controls."""

    import warnings

    pos = np.array([[0.0, 0.0, 0.0], [2.0, 0.5, 0.2]], dtype=np.float64)
    charges = np.array([1.0, -1.0], dtype=np.float64)
    probe = np.array([[3.5, 1.0, 0.8]], dtype=np.float64)
    aniso = Cell.orthorhombic([10.0, 10.0, 60.0])
    skew = Cell.triclinic([[60.0, 0.0, 0.0], [25.0, 52.0, 0.0], [10.0, 15.0, 55.0]])

    # 1. Automatic defaults stay quiet and match converged explicit reference on
    #    tilted and anisotropic large cells.
    for cell in (aniso, skew):
        with warnings.catch_warnings(record=True) as caught_ref:
            warnings.simplefilter("always")
            ref = compute_local_electric_field(
                pos,
                charges,
                probe,
                cell=cell,
                mode="ewald",
                alpha=0.20,
                cutoff=28.0,
                kmax=20,
            )
        assert len(caught_ref) == 0

        with warnings.catch_warnings(record=True) as caught_auto:
            warnings.simplefilter("always")
            auto = compute_local_electric_field(pos, charges, probe, cell=cell, mode="ewald")
        assert len(caught_auto) == 0
        np.testing.assert_allclose(auto.field_mv_cm, ref.field_mv_cm, rtol=1e-10, atol=1e-10)

    # 2. Under-resolved explicit cutoff with default kmax=6 in a 60 A box emits exactly
    #    one conservative warning even across multiple frames, without altering results.
    box60 = Cell.cubic(60.0)
    pos_multi = np.broadcast_to(pos, (4, 2, 3)).copy()
    with warnings.catch_warnings(record=True) as caught_under:
        warnings.simplefilter("always")
        under_multi = compute_local_electric_field(
            pos_multi,
            charges,
            probe,
            cell=box60,
            mode="ewald",
            cutoff=10.0,
        )
    assert len(caught_under) == 1
    assert issubclass(caught_under[0].category, UserWarning)
    msg = str(caught_under[0].message)
    assert "conservative reciprocal-truncation warning" in msg
    assert "mode='pme'" in msg

    # Increasing kmax per the warning remedy eliminates both the warning and truncation error.
    with warnings.catch_warnings(record=True) as caught_conv:
        warnings.simplefilter("always")
        conv = compute_local_electric_field(
            pos,
            charges,
            probe,
            cell=box60,
            mode="ewald",
            cutoff=10.0,
            kmax=31,
        )
        auto60 = compute_local_electric_field(pos, charges, probe, cell=box60, mode="ewald")
    assert len(caught_conv) == 0
    np.testing.assert_allclose(conv.field_mv_cm, auto60.field_mv_cm, rtol=1e-9, atol=1e-9)
    # The under-resolved kmax=6 result differs measurably (>1%) from the converged field.
    rel_err = float(
        np.linalg.norm(under_multi.field_mv_cm[0, 0] - auto60.field_mv_cm[0])
        / np.linalg.norm(auto60.field_mv_cm[0])
    )
    assert rel_err > 1e-2
