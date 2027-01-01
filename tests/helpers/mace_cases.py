"""Small structures and models for the MACE tests."""

from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np

from mlx_atomistic.mace import MACEConfig, MACEForceTerm, MACEModel
from mlx_atomistic.mlip_graph import build_candidate_graph, pad_count, pair_table, stack_pairs
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA

# Settings that exist to represent published models, which the defaults do not use.
PUBLISHED_VARIANT = {"first_residual": False, "agnesi_radii": (0.31, 0.66, 1.11)}
# Messages of higher degree. The divisor of the densities is small, so features of higher degree
# reach a tenth of the scalar ones and an error in them shows in the energy.
VECTORS = {"message_degree": 1, "mean_neighbors": 1.0}
TENSORS = {"message_degree": 2, "mean_neighbors": 1.0}
# Settings of nonlinear models. The first one has every part that MACE-MH-1 has, with other counts.
# The radii are large enough that the repulsion acts between the atoms of the test structures. MLX
# 0.33 has no Metal kernel for a row vector times a matrix with two or three columns, which plain
# operations need for so few edge channels, so there are more.
NONLINEAR = {
    "nonlinear": True,
    "message_degree": 1,
    "edge_channels": (5, 6),
    "shared_product": True,
    "readout": "deep",
    "agnesi_radii": (0.31, 0.66, 1.11),
    "repulsion_radii": (1.1, 1.3, 1.6),
    "repulsion_scale": 0.6,
    "mean_neighbors": 9.0,
}
NONLINEAR_TENSORS = {
    "nonlinear": True,
    "message_degree": 2,
    "l_max": 2,
    "layers": 3,
    "readout": "linear",
    "mean_neighbors": 9.0,
}
NONLINEAR_SCALARS = {"nonlinear": True, "edge_channels": (5, 8), "mean_neighbors": 9.0}
# The new parts that also work with the interaction of the first versions.
GENERAL = {
    "message_degree": 1,
    "edge_channels": (2, 8),
    "shared_product": True,
    "readout": "deep",
    "repulsion_radii": (1.1, 1.3, 1.6),
    "mean_neighbors": 1.0,
}
TRICLINIC = np.array([[4.6, 0.0, 0.0], [1.1, 4.3, 0.0], [-0.7, 0.8, 5.1]])


def small_config(**changes):
    """Return a model that is cheap but has every part of the full one."""
    settings = {
        "elements": (1, 8, 14),
        "cutoff": 3.5,
        "channels": 4,
        "radial_widths": (8, 6),
        "readout_width": 5,
        "mean_neighbors": 9.0,
        "scale": 1.7,
        "shift": -0.3,
        "reference_energies": (-13.6, -2041.0, -7880.0),
    }
    return MACEConfig(**{**settings, **changes})


def crystal(seed=0):
    """Return a small triclinic cell in which atoms meet their own images."""
    rng = np.random.default_rng(seed)
    numbers = np.array([14, 8, 1, 14])
    fractions = np.array([[0.1, 0.1, 0.1], [0.6, 0.4, 0.2], [0.3, 0.8, 0.6], [0.85, 0.75, 0.8]])
    return numbers, (fractions + rng.normal(0, 0.01, (4, 3))) @ TRICLINIC, TRICLINIC


def supercell():
    """Return 32 atoms, so that neighbor counts and sums are of a practical size."""
    numbers, positions, cell = crystal()
    shifts = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)]) @ cell
    repeated = (positions[None] + shifts[:, None]).reshape(-1, 3)
    noise = np.random.default_rng(4).normal(0, 0.05, repeated.shape)
    return np.tile(numbers, 8), repeated + noise, 2 * cell


def molecule(seed=0, atoms=6):
    """Return a compact random cluster with distances of at least 0.9 Angstrom."""
    rng = np.random.default_rng(seed)
    points = [np.zeros(3)]
    while len(points) < atoms:
        candidate = rng.uniform(-1.8, 1.8, 3)
        if min(np.linalg.norm(candidate - point) for point in points) > 0.9:
            points.append(candidate)
    return rng.choice([1, 8, 14], atoms), np.array(points), None


def evaluate(model, numbers, positions, cell=None, **options):
    """Return interaction energies in eV of all atoms, forces in eV/Angstrom, and the virial."""
    term = MACEForceTerm(model, numbers, **options)
    if model.dtype == mx.float32:
        positions = mx.array(positions, dtype=mx.float32)
    energies, forces, strain = term._derivatives(positions, cell)
    return tuple(np.array(value, dtype=np.float64) for value in (energies, forces, -strain))


def pair_inputs(model, numbers, positions, cell=None):
    """Return species, pairs and pair vectors of one structure for direct calls of a model."""
    graph = build_candidate_graph(positions, cell, cutoff=model.cutoff, skin=0.0)
    table = pair_table(graph)
    count = pad_count(len(table.first) + 1)
    pairs = stack_pairs(
        [table],
        atoms=len(numbers),
        pairs=count,
        width=table.neighbors.shape[1] + 1,
        dtype=model.dtype,
    )
    vectors = np.tile([2.0 * model.cutoff, 0.0, 0.0], (count, 1))
    shifts = np.array(graph.shifts).reshape(-1, 3)[table.source]
    points = graph.reference_positions
    vectors[: len(table.first)] = (
        points[table.second] - points[table.first] + shifts @ graph.reference_cell
    )
    species = np.searchsorted(model.elements, numbers)
    return mx.array(species), pairs, mx.array(vectors, dtype=model.dtype)


def settled_model(config, seed=3, dtype=mx.float64):
    """Return a random model in which no parameter has the special value of a new model.

    New nonlinear models treat all elements alike and do not use the density of neighbors, so they
    would hide errors in these parts.
    """
    model = MACEModel(config, seed=seed, dtype=dtype)
    rng = np.random.default_rng(seed + 100)
    changed = {}
    for name, value in model.parameters.items():
        value = np.array(value)
        if ".norm." in name or name.endswith((".bias", "divisor.weight")):
            value = value + 0.3 * rng.normal(size=value.shape)
        elif name.endswith((".radial.0.weight", ".density.0.weight")) and config.nonlinear:
            value[:, config.bessel_functions :] = 0.3 * rng.normal(
                size=(len(value), 2 * len(config.elements))
            )
        changed[name] = value
    return MACEModel(config, parameters=changed, dtype=dtype)


def with_parameters(model, parameters):
    """Return a model of the same type with other parameters."""
    return MACEModel(model.config, parameters=parameters, dtype=model.dtype)


def on_cpu(function, *arguments):
    """Call a function with the CPU as the default device."""
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        return function(*arguments)
    finally:
        mx.set_default_device(previous)


def exact_and_single(config, case):
    """Return one random model in FP64 for the CPU and in FP32.

    The scale gives a root mean square force of 1 eV/Angstrom.
    """
    parameters = on_cpu(lambda: settled_model(config, seed=9)).parameters
    model = on_cpu(lambda: MACEModel(config, parameters=parameters, dtype=mx.float64))
    _, forces, _ = on_cpu(evaluate, model, *case)
    scaled = replace(config, scale=config.scale / float(np.sqrt(np.mean(forces**2))))
    exact = on_cpu(lambda: MACEModel(scaled, parameters=parameters, dtype=mx.float64))
    stored = {name: np.array(value) for name, value in parameters.items()}
    return exact, MACEModel(scaled, parameters=stored)


def metal_configs():
    """Return the models for the comparison of Metal with the CPU."""
    full = {
        "channels": 128,
        "radial_widths": (64, 64, 64),
        "readout_width": 16,
        "cutoff": 5.0,
        "mean_neighbors": 40.0,
    }
    return {
        "small": small_config(),
        "full": small_config(**full),
        "full, published variant": small_config(**full, **PUBLISHED_VARIANT),
        "one layer, odd width": small_config(layers=1, correlation=2, l_max=2, channels=7),
        "vectors": small_config(**VECTORS, layers=3),
        "tensors, odd width": small_config(**TENSORS, channels=5),
        "full, vectors": small_config(**full, message_degree=1),
        "full, tensors": small_config(**full, message_degree=2),
        "general, odd width": small_config(**{**GENERAL, "channels": 7, "edge_channels": (5, 8)}),
        "nonlinear, odd width": small_config(**NONLINEAR),
        "nonlinear tensors": small_config(**NONLINEAR_TENSORS),
        # The sizes of MACE-MH-1 with three elements.
        "full, nonlinear": small_config(
            **{
                **full,
                **NONLINEAR,
                "channels": 512,
                "edge_channels": (128, 128),
                "mean_neighbors": 100.0,
                "cutoff": 6.0,
                "bessel_functions": 10,
            }
        ),
    }


def count_kernels(monkeypatch):
    """Return a list that receives the name of every Metal kernel when it is called."""
    calls = []
    build = mx.fast.metal_kernel

    def counted(*, name, **options):
        kernel = build(name=name, **options)

        def call(**arguments):
            calls.append(name)
            return kernel(**arguments)

        return call

    monkeypatch.setattr(mx.fast, "metal_kernel", counted)
    return calls


def random_rotation(seed):
    matrix, upper = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    matrix = matrix * np.sign(np.diag(upper))
    return matrix * np.sign(np.linalg.det(matrix))


EV = EV_TO_KJ_MOL_CODATA
