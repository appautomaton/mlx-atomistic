"""Track how SCF integrals were evaluated independently of Fock and MP2 work."""

from dataclasses import fields, replace

import numpy as np
import pytest

from mlx_atomistic.qc import integrals
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, UKSConfig, run_rks, run_uks
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.polarizable_embedding import PolarizableSiteField, run_polarizable_ri_rhf
from mlx_atomistic.qc.rhf import RHFConfig, run_rhf, run_ri_rhf
from mlx_atomistic.qc.rohf import ROHFConfig, run_rohf
from mlx_atomistic.qc.scf_summary import summarize_scf
from mlx_atomistic.qc.stability import analyze_rhf_stability
from mlx_atomistic.qc.uhf import UHFConfig, run_ri_uhf, run_uhf

_H2 = MolecularSystem.from_positions(["H", "H"], [[0, 0, 0], [0, 0, 1.4]], unit="bohr")
_RHF = RHFConfig(backend="cpu")
_UHF = UHFConfig(backend="cpu")


def test_requested_fp32_falls_back_to_fp64_on_cpu() -> None:
    options = dict(eri_precision="fp32", eri_backend="cpu")
    sites = PolarizableSiteField([[0, 4, 0]], [0.1], [1.0])
    results = (
        run_ri_rhf(_H2, "sto-3g", config=_RHF, **options),
        run_ri_uhf(_H2, "sto-3g", config=_UHF, **options),
        run_polarizable_ri_rhf(
            _H2, "sto-3g", polarizable_field=sites, rhf_config=_RHF, **options
        ).rhf,
    )
    for result in results:
        assert result.converged and result.backend_used == "cpu"
        assert result.eri_precision == "fp64"
    assert summarize_scf(results[2]).method == "polarizable_rhf"
    with pytest.raises(ValueError, match="polarizable"):
        analyze_rhf_stability(results[2], integrals.build_ri_integrals(_H2, "sto-3g"))


def test_prebuilt_fp32_and_legacy_precision() -> None:
    ri = integrals.build_ri_integrals(_H2, "sto-3g", eri_backend="cpu")
    rounded = ri.b_tensor.astype(np.float32).astype(np.float64)
    ri32 = replace(ri, b_tensor=rounded, eri_precision="fp32")
    for result in (run_rhf(ri32, config=_RHF), run_uhf(ri32, spin=0, config=_UHF)):
        assert result.backend_used == "cpu" and result.eri_precision == "fp32"
        values = {
            f.name: getattr(result, f.name) for f in fields(result) if f.name != "eri_precision"
        }
        legacy = type(result)(**values)
        assert legacy.eri_precision is None and legacy != result
        assert replace(legacy, eri_precision="fp32") == result
        for invalid in ("float32", True, np.array(["fp32"])):
            with pytest.raises(ValueError, match="eri_precision"):
                replace(result, eri_precision=invalid)


def test_raw_three_center_precision_carries_through_a_separate_mp2_factor() -> None:
    ri = integrals.RIIntegrals.from_metric(
        np.eye(1), np.eye(1), -2.0 * np.eye(1), np.eye(1), np.ones((1, 1, 1)),
        nuclear_repulsion_energy=0.0,
        n_electrons=2,
        metric_2c_mp2=np.eye(2),
        eri_3c_mp2=np.ones((2, 1, 1)),
        eri_precision="fp32",
    )
    assert run_rhf(ri, config=_RHF).eri_precision == "fp32"


@pytest.mark.parametrize("fp32_scf", [True, False])
def test_split_auxiliary_precision_is_specific_to_the_scf(monkeypatch, fp32_scf) -> None:
    """Emulate only the precision telemetry of the two builds. All work runs on CPU."""
    basis = load_basis(_H2, "sto-3g")
    aux = load_basis(_H2, "def2-svp-jkfit")
    compute = integrals._compute_eri_3c_with_info

    def reported_precision(orbital, auxiliary, **kwargs):
        values, info = compute(orbital, auxiliary, **kwargs)
        return values, replace(info, used_fp32=(auxiliary is aux) == fp32_scf)

    monkeypatch.setattr(integrals, "_compute_eri_3c_with_info", reported_precision)
    ri = integrals.build_ri_integrals(
        _H2, basis, aux_basis=aux, aux_basis_mp2="def2-svp-ri", eri_backend="cpu"
    )
    assert ri.b_tensor_mp2 is not None and ri.eri_precision == "fp32"
    grid = build_molecular_grid(_H2, level="coarse")
    expected = "fp32" if fp32_scf else "fp64"
    results = (
        run_rhf(ri, config=_RHF),
        run_uhf(ri, spin=0, config=_UHF),
        run_rohf(ri, spin=0, config=ROHFConfig(backend="cpu")),
        run_rks(ri, basis, grid, config=RKSConfig(backend="cpu", grid_level="coarse")),
        run_uks(ri, basis, grid, spin=0, config=UKSConfig(backend="cpu", grid_level="coarse")),
    )
    for result in results:
        assert result.converged and result.eri_precision == expected
    unmarked = replace(ri, eri_precision_scf=None)
    assert run_rhf(unmarked, config=_RHF).eri_precision is None
    with pytest.raises(ValueError, match="eri_precision_scf conflicts"):
        replace(ri, eri_precision="fp64", eri_precision_scf="fp32")
