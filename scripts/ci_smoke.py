"""Run small, named regression checks and fail if any selected case is skipped."""

from __future__ import annotations

import argparse

import pytest

# One input for each distinct failure mode. These are also the local reproducer IDs.
METAL = (
    "tests/test_ozaki_metal.py::test_g2_signed_tile_and_reduced_planes",
    "tests/test_ozaki_metal.py::test_g4_real_dgemm",
    "tests/test_ozaki_metal.py::test_dynamic_k_uses_full_padded_depth[1025]",
    "tests/test_qc_auto.py::test_automatic_metal_routes_and_explicit_cpu",
    "tests/test_qc_mpp_fp32.py::test_mpp_fp32_real_tiles_under_cpu_default",
    "tests/test_dft_local_phase_bounds.py::test_metal_local_phase_groups",
    "tests/test_dft_runtime_metal.py::"
    "test_compact_batched_fft_executes_real_metal_op_and_restores_runtime",
    "tests/test_enhanced_sampling_metadynamics.py::test_metadynamics_metal_matches_cpu[2]",
    "tests/test_triclinic_cell_pairs.py::test_large_skew_auto_uses_device_indices_and_matches_cpu",
    "tests/test_mace_metal.py::test_fp32_products_of_strided_batches",
    "tests/test_mace_metal.py::test_gate_4_executed_route",
    "tests/test_qc_ks_lr_exchange.py::"
    "test_cam_metal_fp32_uses_exchange_only_for_the_lr_factor[water-rks]",
)
CPU = (
    "tests/test_dft_atomic_radial.py::"
    "test_pbe_scf_converges_cleanly_on_ne_f_and_b_without_tail_spikes",
    "tests/test_qc_rhf_mp2.py::test_analytical_minimal_basis_h2",
    "tests/test_md.py::test_short_nve_simulation_keeps_total_energy_bounded",
    "tests/test_mace.py::test_force_term_units_and_references",
)


class _Executed:
    """Track real test bodies, including every parameter of a selected function."""

    def __init__(self) -> None:
        self.passed: set[str] = set()
        self.skipped: set[str] = set()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.skipped:
            self.skipped.add(report.nodeid)
        elif report.when == "call" and report.passed:
            self.passed.add(report.nodeid)

    def missing(self, requested: list[str]) -> set[str]:
        ran = self.passed | {node.partition("[")[0] for node in self.passed}
        return set(requested) - ran | self.skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("metal", "cpu"))
    metal = parser.parse_args().device == "metal"
    cases = METAL if metal else CPU
    paths = list(cases)
    flags = ["--run-gpu", "-m", "gpu", "--log-cli-level=INFO"] if metal else ["-m", "not gpu"]
    results = _Executed()
    status = pytest.main(["-vv", "-ra", *flags, *paths], plugins=[results])
    if status:
        return int(status)
    missing = results.missing(paths)
    if missing:
        print(f"Required {parser.prog} cases did not run: {sorted(missing)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
