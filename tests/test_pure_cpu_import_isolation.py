"""Fresh-subprocess import isolation tests for pure-CPU and pure-NumPy helpers."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from mlx_atomistic.analysis import _kabsch_rotation as analysis_kabsch_rotation
from mlx_atomistic.enhanced_sampling.bundles import write_enhanced_sampling_bundle
from mlx_atomistic.relative_pose import _kabsch_rotation as pose_kabsch_rotation


def _run_python(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-c", script],
        text=True,
        capture_output=True,
        check=False,
    )


def test_pure_numpy_helpers_run_without_mlx_md_or_pme(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    write_enhanced_sampling_bundle(
        bundle_dir,
        metadata={"system": "isolation"},
        analysis={"x": np.array([1.0, 2.0, 3.0], dtype=np.float64)},
    )

    script = f"""
import importlib
import sys

BLOCKED = frozenset(
    {{"mlx.core", "mlx_atomistic.metal_kernels", "mlx_atomistic.md", "mlx_atomistic.pme"}}
)

class BlockFinder:
    def find_spec(self, fullname, path, target=None):
        if fullname in BLOCKED or any(fullname.startswith(name + ".") for name in BLOCKED):
            raise RuntimeError(f"blocked-import:{{fullname}}")
        return None

finder = BlockFinder()
sys.meta_path.insert(0, finder)

import numpy as np
from mlx_atomistic._boltzmann_reweight import _compute_reweight_bundle, _contains_bool
from mlx_atomistic.enhanced_sampling.bundles import (
    verify_enhanced_sampling_bundle,
    write_enhanced_sampling_bundle,
)
from mlx_atomistic.relative_pose import measure_relative_pose

manifest = verify_enhanced_sampling_bundle({str(bundle_dir)!r})
assert manifest["schema"] == "mlx-atomistic.enhanced-sampling.v1"

assert _contains_bool([[1.0, False]]) is True
assert _contains_bool(np.array([1.0, 2.0], dtype=np.float64)) is False
bundle = _compute_reweight_bundle(
    np.array([-1.0, 0.0, 1.0, 0.5], dtype=np.float64),
    np.zeros(4, dtype=np.float64),
    np.array([0.5, 0.0, 0.5, 0.125], dtype=np.float64),
    kbt=1.0,
    bins=2,
    ranges=(-2.0, 2.0),
    n_bootstrap=4,
    seed=0,
)
assert bundle["counts"].sum() == 4

anchors = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
points = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
pose = measure_relative_pose(
    anchors=anchors,
    points=points,
    reference_anchors=anchors,
    reference_points=points,
)
assert pose.anchor_rmsd < 1e-14
assert pose.placement_rmsd < 1e-14

for name in ("mlx.core", "mlx_atomistic.metal_kernels", "mlx_atomistic.md", "mlx_atomistic.pme"):
    assert name not in sys.modules, f"{{name}} leaked into sys.modules"

# Dependent operations surface the original injected exception.
for target in (
    "mlx.core",
    "mlx_atomistic.metal_kernels",
    "mlx_atomistic.md",
    "mlx_atomistic.pme",
):
    try:
        importlib.import_module(target)
    except RuntimeError as exc:
        assert str(exc) == f"blocked-import:{{target}}"
    else:
        raise AssertionError(f"expected RuntimeError for {{target}}")

try:
    write_enhanced_sampling_bundle(
        {str(tmp_path / "blocked_out")!r},
        metadata={{"system": "blocked"}},
        analysis={{"x": np.array([1.0], dtype=np.float64)}},
    )
except RuntimeError as exc:
    assert "blocked-import:" in str(exc)
else:
    raise AssertionError("expected write_enhanced_sampling_bundle to surface blocked import")

# Removing the fault restores dependent operations cleanly.
sys.meta_path.remove(finder)
write_enhanced_sampling_bundle(
    {str(tmp_path / "restored_out")!r},
    metadata={{"system": "restored"}},
    analysis={{"x": np.array([1.0], dtype=np.float64)}},
)
importlib.import_module("mlx.core")
importlib.import_module("mlx_atomistic.md")
importlib.import_module("mlx_atomistic.pme")
"""
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_pure_mbar_and_basin_analysis_run_without_md_or_pme() -> None:
    script = """
import importlib
import sys

BLOCKED = frozenset(
    {"mlx.core", "mlx_atomistic.metal_kernels", "mlx_atomistic.md", "mlx_atomistic.pme"}
)

class BlockFinder:
    def find_spec(self, fullname, path, target=None):
        if fullname in BLOCKED or any(fullname.startswith(name + ".") for name in BLOCKED):
            raise RuntimeError(f"blocked-import:{fullname}")
        return None

finder = BlockFinder()
sys.meta_path.insert(0, finder)

import numpy as np
from mlx_atomistic.enhanced_sampling.analysis import (
    basin_free_energy_difference,
    bin_expectation_2d_from_mbar,
    count_basin_transitions,
    sample_bin_microstates,
    tiwary_parrinello_reweight,
)
from mlx_atomistic.enhanced_sampling.mbar import pmf_2d_from_mbar, solve_mbar

n_k = np.array([4, 4], dtype=np.int64)
cv = np.array(
    [
        [-1.0, -1.0],
        [-0.8, -0.9],
        [0.9, 1.0],
        [1.1, 0.8],
        [-1.1, -0.8],
        [-0.9, -1.1],
        [1.0, 0.9],
        [0.8, 1.1],
    ],
    dtype=np.float64,
)
u_kn = np.vstack([0.1 * cv[:, 0] ** 2, 0.1 * (cv[:, 0] - 0.5) ** 2])
obs = np.linspace(0.0, 7.0, 8)
mbar = solve_mbar(u_kn, n_k, tol=1e-12)
pmf = pmf_2d_from_mbar(cv, mbar, u_kn, n_k, bins=2, kbt=2.5)
df, se = basin_free_energy_difference(
    mbar,
    u_kn,
    n_k,
    mask_a=cv[:, 0] < 0.0,
    mask_b=cv[:, 0] > 0.0,
    kbt=2.5,
)
assert np.isfinite(df) and np.isfinite(se)

exp_res = bin_expectation_2d_from_mbar(obs, cv, mbar, u_kn, n_k, bins=2, pmf=pmf)
assert exp_res.counts.sum() == 8

rng = np.random.default_rng(0)
base_coords = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
positions = base_coords[None, :, :] + 0.01 * rng.normal(size=(8, 4, 3))
samples = sample_bin_microstates(
    cv,
    mbar.log_weights,
    positions,
    bin_bounds=[(-2.0, 0.0), (-2.0, 0.0)],
    max_frames=2,
    seed=0,
)
assert samples.frame_indices.shape == (2,)

trans = count_basin_transitions(cv, lambda x: x[:, 0] < 0.0, lambda x: x[:, 0] > 0.0)
assert trans.n_transitions == 3

for name in ("mlx.core", "mlx_atomistic.metal_kernels", "mlx_atomistic.md", "mlx_atomistic.pme"):
    assert name not in sys.modules, f"{name} leaked into sys.modules"

# Dependent metadynamics path surfaces the original injected exception.
try:
    tiwary_parrinello_reweight(object(), kbt=2.5, bias_factor=5.0)
except RuntimeError as exc:
    assert str(exc) in {f"blocked-import:{m}" for m in BLOCKED}
else:
    raise AssertionError("expected tiwary_parrinello_reweight to surface blocked import")

# Removing the fault restores dependent imports cleanly.
sys.meta_path.remove(finder)
mod = importlib.import_module("mlx_atomistic.enhanced_sampling.metadynamics")
assert hasattr(mod, "MetadynamicsResult")
"""
    proc = _run_python(script)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_local_kabsch_rotation_matches_analysis_helper() -> None:
    rng = np.random.default_rng(7)
    for _ in range(5):
        mobile = rng.normal(size=(8, 3))
        reference = rng.normal(size=(8, 3))
        np.testing.assert_allclose(
            pose_kabsch_rotation(mobile, reference),
            analysis_kabsch_rotation(mobile, reference),
            rtol=0.0,
            atol=1e-15,
        )
    zeros = np.zeros((4, 3), dtype=np.float64)
    np.testing.assert_array_equal(pose_kabsch_rotation(zeros, zeros), np.eye(3))
    mobile_ref = rng.normal(size=(8, 3))
    reflected = mobile_ref * np.array([1.0, 1.0, -1.0])
    rot_pose = pose_kabsch_rotation(mobile_ref, reflected)
    rot_analysis = analysis_kabsch_rotation(mobile_ref, reflected)
    assert np.isclose(np.linalg.det(rot_pose), 1.0, atol=1e-12)
    np.testing.assert_allclose(rot_pose, rot_analysis, rtol=0.0, atol=1e-15)
