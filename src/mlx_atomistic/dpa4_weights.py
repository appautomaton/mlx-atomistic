"""Convert and load pinned DPA-4.5 checkpoints without PyTorch.

Every supported checkpoint has an entry in `DPA4_CHECKPOINTS`. The entry pins the upstream
file, the settings stored in it, and the converted parameters. A file or package that differs
from its entry is rejected, and there is no option to skip a check.

The upstream file repeats the shared network once for each training task. The converter checks
that all copies are one tensor and keeps it once, together with the energy table of each task.
Tensors that follow from the settings are dropped by name.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._artifact_identity import (
    AtomicGeneration,
    canonical_json_bytes,
    sha256_bytes,
)
from mlx_atomistic.dpa4 import (
    _CHARGE_ROWS,
    _ELEMENT_COUNT,
    _MULTIPLICITY_ROWS,
    DPA4Config,
)
from mlx_atomistic.mlip_weights import (
    MLIP_ARTIFACT_KIND,
    MLIP_PACKAGE_SCHEMA_VERSION,
    _open_torch_archive,
    _TensorSpec,
    load_mlip_safetensors_package,
)
from mlx_atomistic.pet_weights import _digests, _item, _require_equal
from mlx_atomistic.qc.molecule import _ELEMENT_SYMBOLS

DPA4_CONVERTER_SCHEMA_VERSION = "dpa4-safetensors-v1"

# Settings of the descriptor that select the equations of `mlx_atomistic.dpa4`. The sizes come
# from the other keys. Another value here needs a different forward pass.
_FIXED_DESCRIPTOR: dict[str, Any] = {
    "type": "dpa4",
    "use_env_seed": True,
    "mmax": 1,
    "kmax": 0,
    "radial_so2_mode": "degree_channel",
    "n_focus": 1,
    "n_atten_head": 1,
    "message_node_so3": False,
    "ffn_neurons": 0,
    "ffn_so3_grid": True,
    "grid_mlp": False,
    "grid_branch": [0, 0, 1],
    "ffn_blocks": 1,
    "so3_readout": "mlp",
    "precision": "float32",
    "edge_norm": [False, False, True],
    "sandwich_norm": [True, False, True, False],
    "env_exp": 5,
    "basis_type": "gaussian/fix",
    "readout_norm": True,
    "parity": True,
    "add_chg_spin_ebd": True,
    "default_chg_spin": [0.0, 1.0],
    "radial_mlp": [0],
    "edge_cartesian": False,
    "node_cartesian": "none",
    "m_schedule": None,
    "extra_node_l": 0,
    "so2_norm": False,
    "so2_attn_res": "none",
    "atten_f_mix": False,
    "atten_v_proj": False,
    "atten_o_proj": False,
    "mlp_bias": False,
    "layer_scale": False,
    "full_attn_res": "none",
    "block_attn_res": "none",
    "s2_activation": [False, True],
    "node_wise_s2": False,
    "node_wise_so3": False,
    "message_node_s2": False,
    "readout_kmax": None,
    "readout_layers": 1,
    "lebedev_quadrature": True,
    "activation_function": "silu",
    "glu_activation": True,
    "exclude_types": [],
    "eps": 1e-07,
    "moe": None,
}
# These settings do not affect the energy. Four act during training only. ``l_schedule``
# overrides ``lmax`` and ``n_blocks``, and ``sel`` limits only the dense neighbor list, which
# upstream does not use for this model.
_NO_EFFECT = {"use_amp", "seed", "trainable", "random_gamma", "lmax", "n_blocks", "sel"}
_FIXED_FITTING: dict[str, Any] = {
    "type": "dpa4_ener",
    "neuron": [0],
    "precision": "float32",
    "vacuum_ref": True,
    "numb_fparam": 0,
    "numb_aparam": 0,
    "activation_function": "silu",
    "atom_ener": [],
    "moe": None,
    "case_film_embd": False,
}
# Terms outside the network that this runtime does not evaluate.
_FIXED_MODEL: dict[str, Any] = {
    "type": "dpa4",
    "pair_exclude_types": [],
    "atom_exclude_types": [],
    "bridging_method": "None",
    "lora": None,
}

# Index tables and weights that the settings determine. The last part of the name decides.
_DERIVED = frozenset(
    {
        "balance_weight",
        "coeff_index_m",
        "degree_index_full",
        "degree_index_m",
        "expand_index",
        "frame_values",
        "full_gather_idx",
        "kernel_compact_index",
        "kernel_dense_index",
        "l1_perm",
        "l1_sign_outer",
        "m0_idx",
        "neg_indices",
        "non_scalar_row_index",
        "pos_indices",
        "radial_slot_index_for_row",
        "rotate_inv_rescale_full",
        "zonal_m0_col_index_for_row",
    }
)
# Tensors without effect on the energy of these settings. The router chooses between product
# branches, and there is only one branch. Upstream applies no scale to energies.
_UNUSED = frozenset(
    {
        "_min_nbor_dist",
        "atomic_model.out_std",
        "atomic_model.descriptor.emask.type_mask",
        "atomic_model.descriptor.graph_lower_disabled",
        "atomic_model.descriptor.mean",
        "atomic_model.descriptor.stddev",
        "atomic_model.descriptor.version_tensor",
        "atomic_model.fitting_net.bias_atom_e",
        "atomic_model.fitting_net.emask.type_mask",
    }
)
_ROUTER = "act.grid_op.router.weight"
_FITTING = "fitting_net.nets.networks.0"
_FITTING_COPIES = ("nets._networks.0", "nets._module_networks.0")


@dataclass(frozen=True)
class DPA4Checkpoint:
    """One pinned upstream checkpoint.

    Attributes:
        repo: Hugging Face repository.
        filename: File path in the repository.
        revision: Full commit hash of the repository.
        byte_size: Exact file size in bytes.
        sha256: SHA-256 hex digest of the file.
        reference_revision: Commit of deepmd-kit that defines the equations.
        license: License of the weights.
        config: Sizes of the network.
        content_sha256: Digest of the converted parameters and energy tables.
    """

    repo: str
    filename: str
    revision: str
    byte_size: int
    sha256: str
    reference_revision: str
    license: str
    config: DPA4Config
    content_sha256: str

    def source(self) -> dict[str, Any]:
        """Return the provenance record that a package stores."""

        return {
            "repo": self.repo,
            "filename": self.filename,
            "revision": self.revision,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "reference_revision": self.reference_revision,
            "license": self.license,
        }


DPA4_CHECKPOINTS: dict[str, DPA4Checkpoint] = {
    "dpa-4.5-plus": DPA4Checkpoint(
        repo="deepmodelingcommunity/DPA-4.5",
        filename="DPA-4.5-Plus.pt",
        revision="ddb4ec52bfa3a1d668fdad5f3a8ef0da23962b3f",
        byte_size=51_348_893,
        sha256="c4dfeb792c540f9415dca13b2d7ac4a73fbba3d9699162a56d7f8fcbfa7c9920",
        reference_revision="ff78ea25652927d55a888ba6c433073aba02a125",
        license="CC-BY-NC-4.0",
        config=DPA4Config(
            cutoff=6.0,
            channels=128,
            focus_channels=64,
            degrees=(3, 3, 4, 4, 4),
            mixing_layers=(3, 3, 4, 4, 4),
            radial_functions=16,
            radial_rank=2,
            density_floor=8.0,
            tasks=(
                "Domains_Cluster",
                "MPGen_OpenCSP",
                "ODAC23",
                "Alex2D",
                "Omat24",
                "OC20M",
                "OC22",
                "OMol25",
                "MatPES",
            ),
        ),
        content_sha256="588a106f7564c543aba3f2b285f1db40c8007f416f48aae26c4097e139585075",
    ),
}


@dataclass(frozen=True)
class DPA4Weights:
    """Verified parameters of one DPA-4.5 network.

    The energy of an atom is the network output plus the energy of its element. For a task with
    a table of isolated-atom energies, the output of the isolated atom is subtracted first.

    Attributes:
        checkpoint: Name of the entry in `DPA4_CHECKPOINTS`.
        config: Sizes of the network.
        arrays: FP32 parameters by upstream name.
        element_energies: FP64 energy in eV for each task and atomic number, shape ``(T, 118)``.
            Zero marks an element that the task does not cover.
        isolated_atom_tasks: Whether each task has a table of isolated-atom energies.
    """

    checkpoint: str
    config: DPA4Config
    arrays: dict[str, np.ndarray]
    element_energies: np.ndarray
    isolated_atom_tasks: tuple[bool, ...]


def parameter_shapes(config: DPA4Config) -> dict[str, tuple[int, ...]]:
    """Return the name and shape of every parameter that the sizes imply.

    The number of points of each spherical grid is not fixed by the sizes. It appears as -1.

    Args:
        config: Sizes of the network.

    Returns:
        Shapes by upstream parameter name.
    """

    wide, top = config.channels, config.max_degree
    embedded = min(wide, 128)
    kind = min(32, max(8, embedded // 4))
    axes = min(4 if embedded < 64 else 8, max(1, embedded - 1))
    projected = max(32, embedded - 2 * kind)
    environment = projected + 2 * kind
    middle = min(256, max(2 * embedded, environment))
    rows = _ELEMENT_COUNT + 1
    shapes: dict[str, tuple[int, ...]] = {
        "descriptor.film_scale_strength_log": (1,),
        "descriptor.film_shift_strength_log": (1,),
        "descriptor.envelope_mass": (len(config.degrees),),
        "descriptor.type_embedding.adam_type_embedding": (rows, wide),
        "descriptor.radial_basis.adam_freqs": (1, config.radial_functions),
        "descriptor.radial_embedding.net.0.w": (config.radial_functions, wide),
        "descriptor.radial_embedding.net.2.w": (wide, (top + 1) * wide),
    }
    name = "descriptor.charge_spin_embedding"
    shapes[f"{name}.charge_embedding.adam_type_embedding"] = (_CHARGE_ROWS, wide)
    shapes[f"{name}.spin_embedding.adam_type_embedding"] = (_MULTIPLICITY_ROWS, wide)
    shapes[f"{name}.mix_layer.w"] = (2 * wide, wide)
    shapes[f"{name}.mix_layer.b"] = (wide,)
    name = "descriptor.env_seed_embedding"
    shapes[f"{name}.rbf_proj_layer1.w"] = (config.radial_functions, projected)
    shapes[f"{name}.rbf_proj_layer2.w"] = (projected, projected)
    shapes[f"{name}.env_type_embed.adam_type_embedding"] = (rows, kind)
    shapes[f"{name}.g_layer1.w"] = (environment, middle)
    shapes[f"{name}.g_layer2.w"] = (middle, embedded)
    shapes[f"{name}.output_proj.w"] = (embedded * axes, 2 * wide)
    for block, (degree, layers) in enumerate(
        zip(config.degrees, config.mixing_layers, strict=True)
    ):
        name = f"descriptor.blocks.{block}"
        for norm in ("pre_so2_norm", "pre_ffn_norms.0"):
            _add_norm(shapes, f"{name}.{norm}", degree, wide)
        _add_convolution(shapes, f"{name}.so2_conv", degree, layers, config)
        _add_feed_forward(shapes, f"{name}.ffns.0", degree, config, readout=False)
    _add_norm(shapes, "descriptor.readout_norm", top, wide)
    _add_feed_forward(shapes, "descriptor.output_ffn", top, config, readout=True)
    tasks, hidden = len(config.tasks), config.readout_channels
    shapes["fitting_net.case_embd"] = (tasks, tasks)
    shapes[f"{_FITTING}.hidden_layers.0.w"] = (wide + tasks, 2 * hidden)
    shapes[f"{_FITTING}.hidden_layers.0.b"] = (2 * hidden,)
    shapes[f"{_FITTING}.output_layer.w"] = (hidden, 1)
    return shapes


def _add_norm(shapes: dict[str, tuple[int, ...]], name: str, degree: int, width: int) -> None:
    shapes[f"{name}.adam_scale"] = (degree + 1, 1, width)
    shapes[f"{name}.bias"] = (1, width)


def _add_convolution(
    shapes: dict[str, tuple[int, ...]], name: str, degree: int, layers: int, config: DPA4Config
) -> None:
    wide, narrow = config.channels, config.focus_channels
    zonal, planar = (degree + 1) * narrow, degree * narrow
    kernels = ((degree + 1) ** 2 + degree**2) * config.radial_rank
    shapes[f"{name}.pre_focus_mix.weight"] = (degree + 1, wide, narrow)
    shapes[f"{name}.post_focus_mix.weight"] = (degree + 1, narrow, wide)
    shapes[f"{name}.radial_hidden_proj.weight"] = (wide, narrow)
    shapes[f"{name}.radial_degree_mixer.weight"] = (zonal, kernels)
    shapes[f"{name}.radial_degree_mixer.channel_basis"] = (config.radial_rank, narrow)
    for layer in range(layers):
        shapes[f"{name}.so2_linears.{layer}.weight_m0"] = (zonal, zonal)
        shapes[f"{name}.so2_linears.{layer}.weight_m.0"] = (planar, planar)
        if layer < layers - 1:
            shapes[f"{name}.non_linearities.{layer}.gate_linear.weight"] = (narrow, planar)
    for norm in ("attn_qk_norm", "attn_output_gate_norm"):
        shapes[f"{name}.{norm}.adam_scale"] = (1, narrow)
    for side in ("q", "k"):
        shapes[f"{name}.attn_{side}_proj.weight"] = (narrow, narrow)
    for weight in ("adamw_attn_logit_w", "adamw_attn_gate_w"):
        shapes[f"{name}.{weight}"] = (narrow, 1, 1)
    shapes[f"{name}.adamw_attn_z_bias_raw"] = (1, 1)


def _add_feed_forward(
    shapes: dict[str, tuple[int, ...]], name: str, degree: int, config: DPA4Config, *, readout: bool
) -> None:
    wide, hidden = config.channels, config.hidden_channels
    size = (degree + 1) ** 2
    # The readout forms its products from both halves of the hidden features together.
    inner = 2 * hidden if readout else hidden
    shapes[f"{name}.so3_linear_1.weight"] = (degree + 1, wide, 2 * hidden)
    shapes[f"{name}.so3_linear_2.weight"] = (degree + 1, hidden, wide)
    shapes[f"{name}.act.scalar_gate.weight"] = (2 * hidden, hidden)
    shapes[f"{name}.act.grid_op.left_proj.weight"] = (inner, inner)
    shapes[f"{name}.act.grid_op.right_proj.weight"] = (inner, inner)
    shapes[f"{name}.act.grid_op.out_proj.weight"] = (inner, hidden)
    if not readout:
        shapes[f"{name}.act.projector.to_grid_mat"] = (-1, size)
        shapes[f"{name}.act.projector.from_grid_mat"] = (size, -1)


def load_dpa4_checkpoint(path: str | Path, checkpoint: str = "dpa-4.5-plus") -> DPA4Weights:
    """Read and verify a pinned upstream checkpoint file.

    Args:
        path: Path to the checkpoint file.
        checkpoint: Entry of `DPA4_CHECKPOINTS` that the file must match.

    Returns:
        The parameters of the network and the energy tables of all tasks.

    Raises:
        ValueError: If the entry is unknown or the file differs from it.
    """

    pinned = _pinned(checkpoint)
    tasks = pinned.config.tasks
    with _open_torch_archive(
        path, expected_sha256=pinned.sha256, expected_byte_size=pinned.byte_size
    ) as archive:
        state = _item(archive.root, "model", dict)
        settings = _item(_item(state, "_extra_state", dict), "model_params", dict)
        models = _item(settings, "model_dict", dict)
        _require_equal("tasks", list(models), list(tasks))
        config = _config_from_settings(models[tasks[0]], tasks)
        _require_equal("network sizes", _sizes(config), _sizes(pinned.config))
        isolated = tuple(_has_isolated_energies(models[task]) for task in tasks)
        for task in tasks:
            _check_model_settings(models[task], models[tasks[0]])

        shared, per_task = _inventory(state, config)
        output_bytes = 4 * sum(spec.storage.numel for spec in shared.values())
        largest = max(spec.storage.numel * spec.storage.token.itemsize for spec in shared.values())
        _admission.admit(additional_bytes=output_bytes + largest)
        arrays = {name: archive.read_tensor(spec)[0] for name, spec in sorted(shared.items())}
        arrays["fitting_net.case_embd"] = np.stack(
            [archive.read_tensor(per_task[task]["case_embd"])[0] for task in tasks]
        )
        energies = np.stack(
            [archive.read_tensor(per_task[task]["out_bias"])[0][0, :, 0] for task in tasks]
        )
    return _checked_weights(checkpoint, arrays, energies, isolated)


def export_dpa4_package(
    ckpt_path: str | Path, destination: str | Path, checkpoint: str = "dpa-4.5-plus"
) -> dict[str, Any]:
    """Convert a pinned checkpoint and publish an MLX package atomically.

    The package holds ``model.safetensors`` with the FP32 parameters, ``config.json`` with the
    sizes, the FP64 energy tables and a digest of each tensor, and ``artifact-manifest.json``.
    Two conversions of the same file give identical bytes.

    Args:
        ckpt_path: Path to the upstream checkpoint file.
        destination: Directory to create. It must not exist.
        checkpoint: Entry of `DPA4_CHECKPOINTS` that the file must match.

    Returns:
        The published manifest.

    Raises:
        FileExistsError: If ``destination`` exists.
        ValueError: If the file differs from its entry.
    """

    weights = load_dpa4_checkpoint(ckpt_path, checkpoint)
    metadata = {
        "schema_version": MLIP_PACKAGE_SCHEMA_VERSION,
        "model": "dpa4",
        "converter_schema_version": DPA4_CONVERTER_SCHEMA_VERSION,
    }
    with AtomicGeneration(
        destination=Path(destination),
        artifact_kind=MLIP_ARTIFACT_KIND,
        artifact_schema_version=MLIP_PACKAGE_SCHEMA_VERSION,
        identity=_package_identity(checkpoint),
    ) as generation:
        mx.save_safetensors(
            str(generation.path("model.safetensors")),
            {name: mx.array(array) for name, array in weights.arrays.items()},
            metadata=metadata,
        )
        generation.write_json("config.json", _package_config(weights))
        return generation.publish()


def load_dpa4_package(package_dir: str | Path) -> DPA4Weights:
    """Load a converted package and verify it against its registry entry.

    Args:
        package_dir: Directory written by `export_dpa4_package`.

    Returns:
        The parameters of the network and the energy tables of all tasks.

    Raises:
        ArtifactIntegrityError: If a file does not match the manifest.
        ValueError: If the package differs from its entry in `DPA4_CHECKPOINTS`.
    """

    package = load_mlip_safetensors_package(package_dir)
    checkpoint = _item(package.config, "checkpoint", str)
    _pinned(checkpoint)
    # The safetensors arrays may be lazy before making a NumPy copy.
    _admission.admit(additional_bytes=2 * sum(array.nbytes for array in package.weights.values()))
    weights = _checked_weights(
        checkpoint,
        {name: np.array(array) for name, array in sorted(package.weights.items())},
        np.array(_item(package.config, "element_energies", list), dtype=np.float64),
        tuple(_item(package.config, "isolated_atom_tasks", list)),
    )
    _require_equal("package config.json", package.config, _package_config(weights))
    _require_equal(
        "package identity", package.manifest.get("identity"), _package_identity(checkpoint)
    )
    return weights


def _pinned(checkpoint: str) -> DPA4Checkpoint:
    if checkpoint not in DPA4_CHECKPOINTS:
        raise ValueError(
            f"unknown checkpoint {checkpoint!r}, expected one of {sorted(DPA4_CHECKPOINTS)}"
        )
    return DPA4_CHECKPOINTS[checkpoint]


def _sizes(config: DPA4Config) -> dict[str, Any]:
    return {
        "cutoff": config.cutoff,
        "channels": config.channels,
        "focus_channels": config.focus_channels,
        "degrees": list(config.degrees),
        "mixing_layers": list(config.mixing_layers),
        "radial_functions": config.radial_functions,
        "radial_rank": config.radial_rank,
        "density_floor": config.density_floor,
        "tasks": list(config.tasks),
    }


def _config_from_settings(model: Mapping[str, Any], tasks: tuple[str, ...]) -> DPA4Config:
    """Read the sizes and reject every setting that changes the equations."""

    descriptor = _item(model, "descriptor", dict)
    for name, expected in _FIXED_DESCRIPTOR.items():
        _require_equal(f"descriptor setting {name}", descriptor.get(name), expected)
    sizes = {
        "rcut": "cutoff",
        "channels": "channels",
        "focus_dim": "focus_channels",
        "l_schedule": "degrees",
        "mixing_layers": "mixing_layers",
        "n_radial": "radial_functions",
        "radial_so2_rank": "radial_rank",
        "density_floor": "density_floor",
    }
    known = sizes.keys() | _FIXED_DESCRIPTOR.keys() | _NO_EFFECT
    _require_equal("descriptor setting names", sorted(descriptor), sorted(known))
    values = {
        field: tuple(descriptor[name]) if isinstance(descriptor[name], list) else descriptor[name]
        for name, field in sizes.items()
    }
    return DPA4Config(**values, tasks=tasks)


def _check_model_settings(model: Mapping[str, Any], first: Mapping[str, Any]) -> None:
    _require_equal("shared descriptor", model.get("descriptor"), first.get("descriptor"))
    _require_equal("shared fitting", model.get("fitting_net"), first.get("fitting_net"))
    for name, expected in _FIXED_MODEL.items():
        _require_equal(f"model setting {name}", model.get(name), expected)
    fitting = _item(model, "fitting_net", dict)
    for name, expected in _FIXED_FITTING.items():
        _require_equal(f"fitting setting {name}", fitting.get(name), expected)
    _require_equal("type_map", model.get("type_map"), list(_ELEMENT_SYMBOLS[1:]))


def _has_isolated_energies(model: Mapping[str, Any]) -> bool:
    """Report whether the task fixes its element energies to those of isolated atoms.

    Upstream subtracts the network output of the isolated atom for these tasks only. A table
    could also name a charge and multiplicity for each element. The pinned files do not.
    """

    table = model.get("preset_out_bias")
    if table is None:
        return False
    energies = _item(table, "energy", dict)
    if list(table) != ["energy"] or any(type(value) is not float for value in energies.values()):
        raise ValueError("isolated-atom energies must be plain numbers for each element")
    return True


def _inventory(
    state: Mapping[str, Any], config: DPA4Config
) -> tuple[dict[str, _TensorSpec], dict[str, dict[str, _TensorSpec]]]:
    """Sort all tensors into shared parameters and task tables, and reject unknown ones."""

    shapes = parameter_shapes(config)
    del shapes["fitting_net.case_embd"]
    shared: dict[str, _TensorSpec] = {}
    per_task: dict[str, dict[str, _TensorSpec]] = {task: {} for task in config.tasks}
    for full_name, spec in state.items():
        if full_name == "_extra_state":
            continue
        root, task, name = full_name.split(".", 2)
        if root != "model" or task not in per_task or not isinstance(spec, _TensorSpec):
            raise ValueError(f"unexpected checkpoint entry {full_name}")
        if name in _UNUSED or name.endswith(_ROUTER) or name.rsplit(".", 1)[-1] in _DERIVED:
            continue
        name = name.removeprefix("atomic_model.")
        if name in ("out_bias", "fitting_net.case_embd"):
            per_task[task][name.rsplit(".", 1)[-1]] = spec
            continue
        for copy in _FITTING_COPIES:
            name = name.replace(copy, "nets.networks.0")
        # The readout forms an inner product, so its grid has no effect.
        if name.startswith("descriptor.output_ffn.act.projector."):
            continue
        if shared.setdefault(name, spec) != spec:
            raise ValueError(f"the tasks do not share {name}")
    _require_equal("parameter names", sorted(shared), sorted(shapes))
    return shared, per_task


def _checked_weights(
    checkpoint: str,
    arrays: dict[str, np.ndarray],
    element_energies: np.ndarray,
    isolated_atom_tasks: tuple[bool, ...],
) -> DPA4Weights:
    pinned = _pinned(checkpoint)
    check_arrays(pinned.config, arrays, element_energies, isolated_atom_tasks)
    content = _content_sha256(arrays, element_energies, isolated_atom_tasks)
    _require_equal("parameter digest", content, pinned.content_sha256)
    return DPA4Weights(checkpoint, pinned.config, arrays, element_energies, isolated_atom_tasks)


def check_arrays(
    config: DPA4Config,
    arrays: Mapping[str, np.ndarray],
    element_energies: np.ndarray,
    isolated_atom_tasks: tuple[bool, ...],
) -> None:
    """Check names, shapes and types of the parameters against the sizes.

    Args:
        config: Sizes of the network.
        arrays: Parameters by upstream name.
        element_energies: Energy of each element for each task.
        isolated_atom_tasks: Whether each task has a table of isolated-atom energies.

    Raises:
        ValueError: If a parameter is missing, unknown, misshaped, or not finite.
    """

    shapes = parameter_shapes(config)
    _require_equal("parameter names", sorted(arrays), sorted(shapes))
    for name, shape in shapes.items():
        found = arrays[name].shape
        if len(found) != len(shape) or any(
            size not in (-1, actual) for size, actual in zip(shape, found, strict=True)
        ):
            raise ValueError(f"{name} has shape {found}, expected {shape}")
        if arrays[name].dtype != np.float32 or not np.isfinite(arrays[name]).all():
            raise ValueError(f"{name} must hold finite FP32 numbers")
    tasks = len(config.tasks)
    if element_energies.shape != (tasks, _ELEMENT_COUNT) or not np.isfinite(element_energies).all():
        raise ValueError("element energies must be finite with one row for each task")
    if len(isolated_atom_tasks) != tasks or any(type(v) is not bool for v in isolated_atom_tasks):
        raise ValueError("isolated_atom_tasks must have one flag for each task")


def _content_sha256(
    arrays: Mapping[str, np.ndarray],
    element_energies: np.ndarray,
    isolated_atom_tasks: tuple[bool, ...],
) -> str:
    """Return one digest of all values that determine the energy."""

    content = {
        "tensor_sha256": _digests(arrays),
        "element_energies": element_energies.tolist(),
        "isolated_atom_tasks": list(isolated_atom_tasks),
    }
    return sha256_bytes(canonical_json_bytes(content))


def _package_identity(checkpoint: str) -> dict[str, str]:
    return {
        "model": "dpa4",
        "checkpoint": checkpoint,
        "converter_schema_version": DPA4_CONVERTER_SCHEMA_VERSION,
        "source_sha256": DPA4_CHECKPOINTS[checkpoint].sha256,
    }


def _package_config(weights: DPA4Weights) -> dict[str, Any]:
    """Return the complete ``config.json`` of a package."""

    return {
        "model": "dpa4",
        "checkpoint": weights.checkpoint,
        "source": DPA4_CHECKPOINTS[weights.checkpoint].source(),
        "sizes": _sizes(weights.config),
        "units": {"length": "angstrom", "energy": "eV"},
        "element_energies": weights.element_energies.tolist(),
        "isolated_atom_tasks": list(weights.isolated_atom_tasks),
        "tensor_sha256": _digests(weights.arrays),
        "converter_schema_version": DPA4_CONVERTER_SCHEMA_VERSION,
    }


__all__ = [
    "DPA4_CHECKPOINTS",
    "DPA4Checkpoint",
    "DPA4Weights",
    "check_arrays",
    "export_dpa4_package",
    "load_dpa4_checkpoint",
    "load_dpa4_package",
    "parameter_shapes",
]
