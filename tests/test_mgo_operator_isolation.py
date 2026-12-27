"""CPU-only tests for the MgO operator isolation script and float32-pair math."""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from scipy.linalg import eigh

from mlx_atomistic.core import Cell
from mlx_atomistic.dft import PeriodicDFTSystem
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.grids import RealSpaceGrid
from mlx_atomistic.dft.periodic_gth import (
    PeriodicGTHNonlocalOperator,
    _gth_local_potential_grid_cached,
)
from mlx_atomistic.dft.plane_wave import PlaneWaveBasis
from mlx_atomistic.dft.pseudopotentials import (
    GTHProjectorChannel,
    PseudopotentialData,
    PseudopotentialFormat,
)
from mlx_atomistic.dft.spin_gga import ProductionSpinPBEExchangeCorrelation

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import diagnose_mgo_operator_isolation as iso  # noqa: E402


def _synthetic_gth_pseudo() -> PseudopotentialData:
    return PseudopotentialData(
        element="Mg",
        format=PseudopotentialFormat.GTH,
        valence_charge=4.0,
        gth_rloc=0.45,
        gth_coefficients=(-2.5, 0.35),
        gth_channels=(
            GTHProjectorChannel(
                angular_momentum=0,
                radius=0.42,
                coupling_matrix=((41.0, -2.0), (-2.0, 12.0)),
            ),
            GTHProjectorChannel(
                angular_momentum=1,
                radius=0.48,
                coupling_matrix=((9.5,),),
            ),
        ),
        metadata={"name": "Synthetic-GTH-q4"},
    )


def test_pbe_pw92_f64_matches_finite_difference_and_mlx_energy():
    iso._require_cpu_device()
    rng = np.random.default_rng(7)
    cell = Cell(np.array([[6.0, 0.0, 0.0], [0.0, 6.2, 0.0], [0.0, 0.0, 6.4]]))
    shape = (8, 8, 8)
    grid = RealSpaceGrid(shape, cell)
    rec_vecs = iso._reciprocal_vectors_f64(np.asarray(cell.matrix), shape)

    # Smooth positive periodic density with finite gradient.
    xs = np.linspace(0.0, 2.0 * np.pi, shape[0], endpoint=False)
    xx, yy, zz = np.meshgrid(xs, xs, xs, indexing="ij")
    rho = (
        0.5
        + 0.15 * np.sin(xx)
        + 0.10 * np.cos(yy + 0.3)
        + 0.08 * np.sin(zz - 0.5)
        + 0.03 * np.sin(xx + yy)
    )
    dv = float(grid.dv)
    _, v_xc, e_xc = iso._pbe_pw92_f64(rho, rec_vecs, dv)

    # Compare against MLX autodiff PBE-PW92 on CPU (float32).
    mlx_xc = ProductionPBEExchangeCorrelation().evaluate(
        mx.array(rho.astype(np.float32)),
        grid,
    )
    mx.eval(mlx_xc.total_energy, mlx_xc.potential)
    np.testing.assert_allclose(
        e_xc,
        float(mlx_xc.total_energy_float64()),
        rtol=1e-7,
        atol=1e-6,
    )
    np.testing.assert_allclose(v_xc, np.asarray(mlx_xc.potential), atol=5e-5, rtol=5e-5)

    # Check exact analytical functional derivative at random grid points via central FD.
    eps = 1e-5
    for _ in range(5):
        idx = tuple(int(v) for v in rng.integers(0, shape[0], size=3))
        rho_p = rho.copy()
        rho_m = rho.copy()
        rho_p[idx] += eps
        rho_m[idx] -= eps
        _, _, e_p = iso._pbe_pw92_f64(rho_p, rec_vecs, dv)
        _, _, e_m = iso._pbe_pw92_f64(rho_m, rec_vecs, dv)
        fd = (e_p - e_m) / (2.0 * eps * dv)
        assert abs(fd - v_xc[idx]) < 5e-8


@pytest.mark.parametrize(
    ("amplitude", "floor"),
    [(1.0, 1e-12), (1.0, 0.08), (0.0, 1e-12)],
    ids=["varying", "floor", "uniform"],
)
def test_pbe_potential_matches_the_analytic_derivative_on_a_skew_cell(amplitude, floor):
    iso._require_cpu_device()
    # Every cell entry is exact in float32. No two axes or grid counts are equal.
    matrix = np.array([[4.0, 0.0, 0.0], [1.25, 3.5, 0.0], [-0.75, 1.0, 3.75]])
    shape = (6, 5, 4)
    grid = RealSpaceGrid(shape, Cell(matrix))
    dv = 4.0 * 3.5 * 3.75 / (6 * 5 * 4)
    x, y, z = (2.0 * np.pi * i / n for i, n in zip(np.indices(shape), shape, strict=True))
    exponent = 0.9 * np.cos(x + 0.4) + 0.7 * np.sin(y - 0.2) + 0.5 * np.cos(x + z - 0.7)
    rho = 0.12 * np.exp(amplitude * (exponent + 0.3 * np.cos(2.0 * z)))
    rho = rho.astype(np.float32).astype(np.float64)
    below = rho < floor
    assert np.abs(rho - floor).min() > 1e-5

    vectors = iso._reciprocal_vectors_f64(matrix, shape)
    _, expected, energy = iso._pbe_pw92_f64(rho, vectors, dv, density_floor=floor)
    result = ProductionPBEExchangeCorrelation().evaluate(
        mx.array(rho.astype(np.float32)), grid, density_floor=floor
    )
    potential = np.asarray(result.potential, dtype=np.float64)

    # A float32 sum of 120 terms can be wrong by 120 * 2**-24 = 7e-6 on some platforms.
    assert float(result.total_energy) == pytest.approx(energy, rel=1e-5)
    np.testing.assert_allclose(potential, expected, rtol=0.0, atol=2e-6)
    # The energy does not depend on a density that stays below the floor.
    assert below.any() == (floor > 1e-6)
    np.testing.assert_array_equal(potential[below], 0.0)

    if amplitude:
        # Using cell columns as lattice vectors or dropping the gradient must be visible.
        wrong_potentials = [
            iso._pbe_pw92_f64(rho, wrong_vectors, dv, density_floor=floor)[1]
            for wrong_vectors in (iso._reciprocal_vectors_f64(matrix.T, shape), 0.0 * vectors)
        ]
        for wrong in wrong_potentials:
            assert np.abs(potential - wrong).max() > 1e-3

        # Equal-channel spin PBE shares the unpolarized derivative on non-floor densities.
        if not below.any():
            half_rho = mx.array((0.5 * rho).astype(np.float32))
            spin_result = ProductionSpinPBEExchangeCorrelation().evaluate(half_rho, half_rho, grid)
            assert float(spin_result.total_energy) == pytest.approx(energy, rel=1e-5)
            for channel_potential in (spin_result.up_potential, spin_result.down_potential):
                channel_f64 = np.asarray(channel_potential, dtype=np.float64)
                np.testing.assert_allclose(channel_f64, expected, rtol=0.0, atol=2e-6)
                for wrong in wrong_potentials:
                    assert np.abs(channel_f64 - wrong).max() > 1e-3


def test_double_float_matmul_uses_float32_and_beats_complex64_amplification():
    rng = np.random.default_rng(42)
    n_proj, n_g, n_bands = 5, 3072, 4
    # Construct near-canceling high-norm vectors to expose float32 summation drift.
    raw_beta = rng.normal(size=(n_proj, n_g)) + 1j * rng.normal(size=(n_proj, n_g))
    beta_c64 = (raw_beta / np.linalg.norm(raw_beta, axis=1, keepdims=True)).astype(np.complex64)
    # Build cq nearly orthogonal to beta_c64 with large opposing halves.
    raw_c = rng.normal(size=(n_g, n_bands)) + 1j * rng.normal(size=(n_g, n_bands))
    cq = (raw_c / np.linalg.norm(raw_c, axis=0, keepdims=True)).astype(np.complex64)
    # Force strong internal cancellation inside a single 1024-element chunk.
    coupling_f32 = np.diag([41.0, 10.0, 10.0, 10.0, 18.0]).astype(np.float32)

    beta_df = iso._df_complex_pair(beta_c64)
    cq_df = iso._df_complex_pair(cq)
    assert all(part.dtype == np.float32 for part in beta_df)
    assert all(part.dtype == np.float32 for part in cq_df)

    ov_df_tuple = iso._df_complex_matmul(beta_df, cq_df, conj_a=True, chunk_size=256)
    assert all(part.dtype == np.float32 for part in ov_df_tuple)
    ov_df = iso._df_complex_from_tuple(ov_df_tuple)

    ov_exact = beta_c64.astype(np.complex128).conj() @ cq.astype(np.complex128)
    np.testing.assert_allclose(ov_df, ov_exact, atol=1e-13, rtol=1e-13)

    vnl_df = iso._df_nonlocal_action(beta_c64, coupling_f32, cq)
    vnl_exact = beta_c64.astype(np.complex128).T @ (
        coupling_f32.astype(np.float64) @ ov_exact
    )
    assert vnl_df.dtype == np.complex64
    err_df = float(np.max(np.linalg.norm(vnl_df.astype(np.complex128) - vnl_exact, axis=0)))
    err_c64_kahan = float(
        np.max(
            np.linalg.norm(
                beta_c64.T
                @ (coupling_f32 @ iso._kahan_chunked_overlap_np_c64(beta_c64, cq, 1024))
                - vnl_exact,
                axis=0,
            )
        )
    )
    assert err_df < 2e-6
    assert err_df < err_c64_kahan


def test_f64_gth_helpers_and_kahan_overlap_match_cpu_mlx():
    iso._require_cpu_device()
    pseudo = _synthetic_gth_pseudo()
    cell = np.array([[0.0, 4.0, 4.0], [4.0, 0.0, 4.0], [4.0, 4.0, 0.0]])
    positions = np.array([[0.0, 0.0, 0.0]])
    system = PeriodicDFTSystem(
        cell,
        (16, 16, 16),
        positions,
        electron_count=4,
        pseudopotentials=(pseudo,),
    )
    basis = PlaneWaveBasis.from_reduced_kpoint(system.grid, 10.0, (0.0, 0.25, 0.5))
    rec_vecs = iso._reciprocal_vectors_f64(cell, system.grid.shape)
    v_f64 = iso._gth_local_potential_f64(
        system.pseudopotentials,
        positions,
        rec_vecs,
        float(system.grid.volume),
    )
    v_mlx = np.asarray(
        _gth_local_potential_grid_cached(system.pseudopotentials, basis, positions),
        dtype=np.float64,
    )
    np.testing.assert_allclose(v_f64, v_mlx, atol=5e-5, rtol=1e-5)

    nl_op = PeriodicGTHNonlocalOperator(system.pseudopotentials, basis, positions)
    try:
        beta_mx = nl_op._projectors_compact()
        mx.eval(beta_mx)
        b_rows = 2.0 * np.pi * np.linalg.inv(cell).T
        shifted_f64 = (
            basis._layout._active_integer_g_np.astype(np.float64)
            + np.array([0.0, 0.25, 0.5])[None, :]
        ) @ b_rows
        beta_f64 = iso._build_gth_projectors_f64(
            system.pseudopotentials,
            positions,
            shifted_f64,
            float(system.grid.volume),
        )
        np.testing.assert_allclose(np.asarray(beta_mx), beta_f64, atol=1e-5, rtol=1e-5)

        coupling_f64, meta = iso._build_gth_coupling_f64(system.pseudopotentials)
        np.testing.assert_allclose(np.asarray(nl_op._flattened_coupling), coupling_f64, atol=1e-6)
        assert meta[0]["spectral_norm"] > 40.0

        rng = np.random.default_rng(3)
        cq = (
            rng.normal(size=(basis.active_count, 3))
            + 1j * rng.normal(size=(basis.active_count, 3))
        ).astype(np.complex64)
        ov_np = iso._kahan_chunked_overlap_np_c64(np.asarray(beta_mx), cq, chunk_size=32)
        ov_mx = iso._kahan_chunked_overlap_mlx(beta_mx, mx.array(cq.T.copy()), chunk_size=32)
        np.testing.assert_allclose(ov_np, ov_mx, atol=2e-6, rtol=2e-6)
    finally:
        nl_op.close()


def test_davidson_c128_matches_dense_eigh():
    rng = np.random.default_rng(11)
    integer_g = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]])
    grid_shape = (5, 5, 5)
    coords = np.mod(integer_g, np.array(grid_shape))
    active_idx = np.ravel_multi_index(coords.T, grid_shape)
    kinetic = np.sum(integer_g**2, axis=1).astype(np.float64) * 0.5
    potential = rng.normal(scale=0.3, size=grid_shape)
    beta = rng.normal(scale=0.2, size=(2, len(integer_g))) + 1j * rng.normal(
        scale=0.2, size=(2, len(integer_g))
    )
    coupling = np.array([[4.0, -0.5], [-0.5, 2.0]])
    with pytest.raises(ValueError, match="Hermitian"):
        iso._dense_hamiltonian(
            integer_g,
            kinetic,
            potential,
            beta,
            np.array([[1.0, 0.2], [0.5, 1.0]]),
        )
    h = iso._dense_hamiltonian(integer_g, kinetic, potential, beta, coupling)
    ref_evals, _ = eigh(h, subset_by_index=(0, 1))

    initial = np.eye(len(integer_g), 2, dtype=np.complex128)
    evals, evecs, res_norms, h_calls = iso._davidson_c128(
        active_idx,
        grid_shape,
        kinetic,
        potential,
        beta,
        coupling,
        initial,
        n_bands=2,
        tolerance=1e-10,
    )
    assert h_calls > 0
    np.testing.assert_allclose(evals, ref_evals, atol=1e-10)
    assert float(np.max(res_norms)) < 1e-10
    np.testing.assert_allclose(evecs.conj().T @ evecs, np.eye(2), atol=1e-12)


def test_scf_point_input_validation(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    with pytest.raises(ValueError, match="grid"):
        iso.run_cpu_c128_scf_point(manifest, cutoff_hartree=60.0, grid=0, volume_index=3)
    with pytest.raises(ValueError, match="cutoff_hartree"):
        iso.run_cpu_c128_scf_point(manifest, cutoff_hartree=0.0, grid=48, volume_index=3)
    with pytest.raises(ValueError, match="volume_index"):
        iso.run_cpu_c128_scf_point(manifest, cutoff_hartree=60.0, grid=48, volume_index=99)
