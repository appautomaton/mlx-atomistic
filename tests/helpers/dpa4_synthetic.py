"""Small DPA-4.5 network with random weights and the settings that upstream needs for it.

All widths differ from each other where the equations allow it, and the first block has a lower
degree than the second. The official implementation evaluated this network once. The fixture
``tests/fixtures/dpa4/synthetic.json`` holds its results, so CPU tests can compare against it
without a download. Run this module to write the input of the reference script::

    uv run --no-project scripts/worktree.py run python -m tests.helpers.dpa4_synthetic FILE.npz
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from mlx_atomistic.dpa4 import DPA4Config, harmonic_tables
from mlx_atomistic.dpa4_weights import (
    _FIXED_DESCRIPTOR,
    _FIXED_FITTING,
    _FIXED_MODEL,
    DPA4_CHECKPOINTS,
    DPA4Checkpoint,
    DPA4Weights,
    _content_sha256,
    check_arrays,
    parameter_shapes,
)
from mlx_atomistic.qc.molecule import _ELEMENT_SYMBOLS
from tests.test_mlip_weights import _dtype_to_storage, _make_global_pickle_bytes, _tensor_call

NAME = "synthetic-dpa4"
CONFIG = DPA4Config(
    cutoff=4.5,
    channels=12,
    focus_channels=5,
    degrees=(1, 3),
    mixing_layers=(1, 3),
    radial_functions=7,
    radial_rank=3,
    density_floor=2.0,
    tasks=("molecules", "crystals"),
)
# Only the first task subtracts the output of the isolated atom.
ISOLATED = (True, False)
UNCOVERED_ELEMENT = 118


def quadrature(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return unit vectors and weights that integrate products of three harmonics exactly."""
    count = math.ceil((3 * degree + 1) / 2)
    height, weight = np.polynomial.legendre.leggauss(count)
    # With this offset no harmonic is zero by cancellation. Such a zero would leave a rounding
    # residue that depends on the platform and would change the digest of the weights.
    angles = 2 * np.pi * (np.arange(3 * degree + 1) + 0.1) / (3 * degree + 1)
    z = np.repeat(height, len(angles))
    phi = np.tile(angles, count)
    ring = np.sqrt(1 - z * z)
    points = np.stack([ring * np.cos(phi), ring * np.sin(phi), z], axis=1)
    return points, np.repeat(weight / (2 * len(angles)), len(angles))


def harmonics(points: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate all harmonics up to one degree in FP64."""
    exponents, values, _ = harmonic_tables(degree)
    return np.prod(points[:, None] ** exponents, axis=-1) @ values


def synthetic_weights(*, exact_grids: bool = False) -> DPA4Weights:
    """Return the same FP32 weights at every call.

    A checkpoint stores its grid tables in FP32, and their rounding limits the symmetry of the
    network. ``exact_grids`` keeps them in FP64 for tests of the symmetry itself.
    """
    rng = np.random.default_rng(20261231)
    arrays = {}
    for name, shape in parameter_shapes(CONFIG).items():
        if "projector" in name:
            continue
        # Uniform draws depend on the bit stream only. The scale keeps the activations near one.
        draw = 2 * rng.random(shape) - 1
        rows = shape[-2] if len(shape) > 1 else 1
        arrays[name] = (draw * math.sqrt(3 / max(rows, 1))).astype(np.float32)
        if name.endswith(("embedding", "adam_scale", "channel_basis")):
            arrays[name] = (1 + 0.5 * draw).astype(np.float32)
    for block, degree in enumerate(CONFIG.degrees):
        points, weight = quadrature(degree)
        table = harmonics(points, degree)
        width = 2 * np.repeat(np.arange(degree + 1), 2 * np.arange(degree + 1) + 1) + 1
        name = f"descriptor.blocks.{block}.ffns.0.act.projector"
        dtype = np.float64 if exact_grids else np.float32
        arrays[f"{name}.to_grid_mat"] = table.astype(dtype)
        back = (table * weight[:, None]).T * width[:, None]
        arrays[f"{name}.from_grid_mat"] = back.astype(dtype)
    arrays["descriptor.envelope_mass"] = np.array([1.75, 1.75], dtype=np.float32)
    arrays["descriptor.radial_basis.adam_freqs"] = np.linspace(
        0, CONFIG.cutoff, CONFIG.radial_functions, dtype=np.float32
    )[None]
    energies = -10.0 * (1 + rng.random((len(CONFIG.tasks), 118)))
    energies[:, UNCOVERED_ELEMENT - 1] = 0.0
    if not exact_grids:
        check_arrays(CONFIG, arrays, energies, ISOLATED)
    return DPA4Weights(NAME, CONFIG, arrays, energies, ISOLATED)


def content_digest(weights: DPA4Weights) -> str:
    """Return the digest that ties the frozen results to these weights."""
    return _content_sha256(weights.arrays, weights.element_energies, weights.isolated_atom_tasks)


def descriptor_settings() -> dict[str, Any]:
    """Return the descriptor settings of the synthetic network in the upstream layout."""
    return {
        **_FIXED_DESCRIPTOR,
        "rcut": CONFIG.cutoff,
        "channels": CONFIG.channels,
        "focus_dim": CONFIG.focus_channels,
        "l_schedule": list(CONFIG.degrees),
        "mixing_layers": list(CONFIG.mixing_layers),
        "n_radial": CONFIG.radial_functions,
        "radial_so2_rank": CONFIG.radial_rank,
        "density_floor": CONFIG.density_floor,
        "use_amp": True,
        "seed": 42,
        "trainable": True,
        "random_gamma": True,
        "lmax": 3,
        "n_blocks": 3,
        "sel": 256,
    }


def model_settings(task: int) -> dict[str, Any]:
    """Return the complete settings of one task in the upstream layout."""
    model = {
        **_FIXED_MODEL,
        "type_map": list(_ELEMENT_SYMBOLS[1:]),
        "descriptor": descriptor_settings(),
        "fitting_net": {**_FIXED_FITTING, "dim_case_embd": len(CONFIG.tasks), "seed": 42},
    }
    if ISOLATED[task]:
        energies = synthetic_weights().element_energies[task]
        table = dict(zip(model["type_map"], energies.tolist(), strict=True))
        model["preset_out_bias"] = {"energy": table}
    return model


def checkpoint_parts() -> dict[str, Any]:
    """Return settings and tensors of a checkpoint file, ready to be changed by a test.

    Tasks share one tensor when the entries are the same object, as in the upstream file.
    """
    weights = synthetic_weights()
    shared = {}
    for name, array in weights.arrays.items():
        copies = [name]
        if name.startswith("fitting_net.nets"):
            copies = [name.replace("nets.networks.0", f"nets.{c}.0") for c in _FITTING_LISTS]
        shared |= dict.fromkeys(copies, array)
    # The loader drops these tables by name.
    shared["descriptor.wigner_calc.l1_perm"] = np.arange(3)
    shared["descriptor.output_ffn.act.projector.to_grid_mat"] = np.ones((2, 16), np.float32)
    shared["descriptor.blocks.0.ffns.0.act.grid_op.router.weight"] = np.ones((64, 1), np.float32)
    tensors = {}
    for row, task in enumerate(CONFIG.tasks):
        own = {
            "fitting_net.case_embd": weights.arrays["fitting_net.case_embd"][row],
            "out_bias": weights.element_energies[row][None, :, None],
            "out_std": np.ones((1, 118, 1)),
        }
        for name, array in {**shared, **own}.items():
            tensors[f"model.{task}.atomic_model.{name}"] = array
        tensors[f"model.{task}._min_nbor_dist"] = np.zeros(1)
    settings = {task: model_settings(row) for row, task in enumerate(CONFIG.tasks)}
    return {"settings": settings, "tensors": tensors}


_FITTING_LISTS = ("networks", "_networks", "_module_networks")


def write_checkpoint(path: Path, parts: dict[str, Any]) -> DPA4Checkpoint:
    """Write the file and return a registry entry for the unchanged synthetic network."""
    keys: dict[int, str] = {}
    payloads: dict[str, bytes] = {}
    state: dict[str, Any] = {}
    for name, array in parts["tensors"].items():
        key = keys.setdefault(id(array), str(len(keys)))
        data = np.ascontiguousarray(array)
        payloads[f"archive/data/{key}"] = data.tobytes()
        strides = tuple(step // data.itemsize for step in data.strides)
        storage = _dtype_to_storage(data.dtype)
        state[name] = _tensor_call(storage, key, data.size, 0, data.shape, strides)
    params = {"shared_dict": {}, "model_dict": parts["settings"]}
    state["_extra_state"] = {"model_params": params, "train_infos": {}}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("archive/byteorder", b"little")
        archive.writestr("archive/data.pkl", _make_global_pickle_bytes({"model": state}))
        for name, payload in payloads.items():
            archive.writestr(name, payload)
    content = path.read_bytes()
    return replace(
        DPA4_CHECKPOINTS["dpa-4.5-plus"],
        repo="example/synthetic",
        filename=path.name,
        revision="0" * 40,
        byte_size=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        config=CONFIG,
        content_sha256=content_digest(synthetic_weights()),
    )


def main(path: str) -> None:
    """Write weights and settings for ``scripts/generate_dpa4_reference.py``."""
    weights = synthetic_weights()
    settings = {task: model_settings(row) for row, task in enumerate(CONFIG.tasks)}
    np.savez(
        path,
        settings=json.dumps(settings),
        digest=content_digest(weights),
        element_energies=weights.element_energies,
        **{f"arrays/{name}": value for name, value in weights.arrays.items()},
    )


if __name__ == "__main__":
    main(sys.argv[1])
