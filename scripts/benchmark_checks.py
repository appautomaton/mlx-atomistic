"""Run small correctness and work-count checks from the repository root."""

import argparse
import os
import shlex
import sys

CHECKS = {
    "cpu": {
        "runtime": (
            "tests/test_temporary_compute_stage.py::"
            "test_prior_untouched_output_survives_unrelated_growth_and_blocks_second_owner",
            "tests/test_temporary_compute_stage.py::"
            "test_overrun_cannot_consume_confirmation_twice_on_retry",
        ),
        "md": (
            "tests/test_md_suite.py::test_md_suite_comparison_blocks_different_host_conditions",
            "tests/test_md_direct_admission.py::test_allowed_refresh_preserves_nvt_evaluations_and_state",
            "tests/test_neighbors.py::"
            "test_tuned_mlx_scalar_neighbor_policy_covers_cutoff_pairs_during_motion",
            "tests/test_pme_direct_energy_reduction.py::"
            "test_large_terms_cancel_before_the_total_is_rounded",
        ),
        "dft": (
            "tests/test_dft_hpsi_profile.py::"
            "test_cpu_stage_profiler_preserves_hpsi_result_and_runtime_selection",
            "tests/test_dft_energy_reductions.py::test_scf_grid_energies_share_one_evaluation",
            "tests/test_dft_energy_reductions.py::"
            "test_range_guard_falls_back_only_for_the_unsafe_product",
            "tests/test_dft_batching.py::test_compact_hpsi_batches_ragged_lanes_with_one_fft_pair",
        ),
        "mlip": (
            "tests/test_mlip_graph.py::test_reused_list_never_misses_an_edge_during_motion",
            "tests/test_mlip_graph.py::test_forces_and_strain_match_finite_differences",
            "tests/test_wave_e_gpu_residency.py::test_mlip_graph_and_pet_avoid_host_follow_on_cache_hit",
            "tests/test_tensornet2.py::test_energy_and_forces_trace_without_host_reads",
        ),
        "qc": (
            "tests/test_qc_cphf_exchange.py::test_exchange_matches_independent_sum_and_releases_panels",
            "tests/test_qc_cphf_exchange.py::test_corrupted_trial_cannot_certify_itself",
            "tests/test_qc_three_center_packing.py::test_asymmetric_density_and_bounded_indices",
        ),
        "sampling": (
            "tests/test_replica_exchange.py::"
            "test_simulate_replica_exchange_multi_round_flags_force_reuse_and_hamiltonian_swaps",
            "tests/test_enhanced_sampling_mbar.py::test_mbar_builds_no_hessian_when_newton_is_off",
            "tests/test_enhanced_sampling_mbar.py::test_mbar_builds_one_hessian_per_newton_step",
            "tests/test_hidden_state_mixing.py::test_one_start_is_missing_evidence_even_if_it_mixed",
        ),
    },
    "metal": {
        "md": (
            "tests/test_interaction32_admission.py::test_real_two_level_replacement_fits_forecast",
            "tests/test_interaction_engine_gpu.py::"
            "test_interaction32_energy_forces_and_compact_nbfix_match_reference",
        ),
        "dft": (
            "tests/test_dft_runtime_metal.py::"
            "test_compact_batched_fft_executes_real_metal_op_and_restores_runtime",
            "tests/test_dft_runtime_metal.py::test_compact_gth_hpsi_cache_executes_on_real_metal",
            "tests/test_dft_gth_local_only.py::test_gth_local_only_and_mixed_metal_parity_and_dispatch",
        ),
        "mlip": (
            "tests/test_mlip_train.py::"
            "test_metal_gpu_parity_for_inference_forces_training_and_tiny_distances",
        ),
        "qc": (
            "tests/test_qc_cphf_exchange.py::test_metal_candidate_and_cpu_match_for_identical_rhs",
            "tests/test_qc_three_center_packing.py::test_metal_and_fallback_use_the_same_density",
        ),
        "sampling": (
            "tests/test_replica_exchange.py::test_periodic_constrained_tremd_metal_matches_cpu",
        ),
    },
    "sampling": {
        "sampling": (
            "tests/test_hidden_state_mixing.py::"
            "test_mixed_runs_pass_for_independent_and_correlated_draws",
            "tests/test_hidden_state_mixing.py::"
            "test_trapped_windows_conflict_although_mbar_converges_and_both_starts_agree",
        ),
    },
}


class _Coverage:
    """Pytest can exit successfully with skips, including just one parameter of a test."""

    def __init__(self, nodes):
        self.missing = set(nodes)
        self.skipped = set()

    def pytest_runtest_logreport(self, report):
        if report.skipped or hasattr(report, "wasxfail"):
            self.skipped.add(report.nodeid)
        elif report.when == "call" and report.passed:
            self.missing.discard(report.nodeid.partition("[")[0])

    def pytest_deselected(self, items):
        self.skipped.update(item.nodeid for item in items)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=CHECKS, help="default: cpu")
    parser.add_argument("--domain", choices=sorted({d for group in CHECKS.values() for d in group}))
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument("--list", action="store_true", help="list matching checks across modes")
    preview.add_argument("--argv", action="store_true", help="preview pytest arguments")
    options = parser.parse_args(argv)
    mode = options.mode or (None if options.list else "cpu")
    nodes = []
    for name, groups in CHECKS.items():
        if mode and name != mode:
            continue
        for domain, checks in groups.items():
            if options.domain and options.domain != domain:
                continue
            nodes.extend(checks)
            if options.list:
                for node in checks:
                    print(name, domain, node)
    if not nodes:
        parser.error(f"no {mode} checks for domain {options.domain}")
    if options.list:
        return 0

    args = ["-p", "no:cacheprovider", "-o", "pythonpath=.", "--tb=short", "-rs"]
    if mode == "metal":
        args.append("--run-gpu")
    args.extend(nodes)
    if options.argv:
        print(shlex.join(args))
        return 0

    # Keep one process under the launcher's grant, even with local pytest defaults.
    os.environ.pop("PYTEST_ADDOPTS", None)
    for name in (
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["MLX_ENABLE_TF32"] = "0"
    if mode == "metal":
        import mlx.core as mx

        if not mx.metal.is_available():
            parser.error("Metal unavailable, no checks ran")

    import pytest

    coverage = _Coverage(nodes)
    status = pytest.main(args, plugins=[coverage])
    if status:
        return int(status)
    if incomplete := coverage.missing | coverage.skipped:
        print("Unverified checks:", *sorted(incomplete), sep="\n", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
