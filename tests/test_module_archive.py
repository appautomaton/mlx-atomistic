"""CPU tests for the reader of complete stored modules.

All files are generated. Their form comes from source text, so these tests do not show that an
original MACE file can be read.
"""

from __future__ import annotations

import contextlib
import copyreg
import hashlib
import io
import itertools
import math
import os
import pickle
import random
import struct
import subprocess
import sys
import tracemalloc
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

from mlx_atomistic import _module_archive
from mlx_atomistic._module_archive import (
    KNOWN_RELEASES,
    ModuleArchiveError,
    read_module_archive,
)
from mlx_atomistic._module_record import ModuleRecord, Named, Skipped
from mlx_atomistic.mlip_weights import MLIP_CHECKPOINTS, load_aceff2_zip_checkpoint
from tests.helpers import mace_source_form as source_form
from tests.helpers.module_archive_writer import (
    GRAPH_MODULE,
    IRREPS,
    Call,
    New,
    Storage,
    module_archive,
    pickle_stream,
    skipped,
    stream_archive,
    zip_archive,
)

LIST = "torch.nn.modules.container.ModuleList"
SILU = Named("torch.nn.functional.silu")
SIGMOID = Named("torch.nn.functional.sigmoid")
TYPES = ["float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "bool"]


def module(kind, attributes=None, tensors=None, children=None):
    return ModuleRecord(kind, attributes or {}, tensors or {}, children or {})


def listed(*records):
    return module(LIST, children={str(i): record for i, record in enumerate(records)})


class Tree:
    """Modules of a stored MACE with the settings and tensors that their source creates."""

    def __init__(self, seed=0, code_bytes=600):
        self.random = np.random.default_rng(seed)
        self.code_bytes = code_bytes

    def array(self, *shape):
        return self.random.normal(size=shape).astype(np.float32)

    def compiled(self, *names):
        return {"__codegen__": {name: skipped("TorchScript", self.code_bytes) for name in names}}

    def linear(self, irreps_in, irreps_out, bias=False):
        ins = [term.split("x") for term in irreps_in.split("+")]
        outs = [term.split("x") for term in irreps_out.split("+")]
        pairs = [(i, o) for i, a in enumerate(ins) for o, b in enumerate(outs) if a[1] == b[1]]
        size = sum(int(ins[i][0]) * int(outs[o][0]) for i, o in pairs)
        width = sum(int(n) * (2 * int(ir[:-1]) + 1) for n, ir in outs)
        shapes = [(i, o, (int(ins[i][0]), int(outs[o][0])), 0.5) for i, o in pairs]
        scalars = int(outs[0][0]) if bias else 0
        return module(
            "e3nn.o3._linear.Linear",
            {
                "internal_weights": True,
                "shared_weights": True,
                "irreps_in": irreps_in,
                "irreps_out": irreps_out,
                "instructions": tuple(shapes + ([(-1, 0, (scalars,), 1.0)] if bias else [])),
                "_optimize_einsums": True,
                "weight_numel": size,
                "bias_numel": scalars,
                **self.compiled("_compiled_main"),
            },
            {
                "weight": self.array(size),
                "bias": self.array(scalars),
                "output_mask": np.ones(width, np.float32),
            },
        )

    def product(self, name, in1, in2, out, instructions, weights=0):
        return module(
            f"e3nn.o3._tensor_product.{name}",
            {
                "irreps_in1": in1,
                "irreps_in2": in2,
                "irreps_out": out,
                "instructions": instructions,
                "_in1_dim": 4,
                "_in2_dim": 16,
                "internal_weights": weights > 0,
                "shared_weights": weights > 0,
                "_specialized_code": True,
                "_optimize_einsums": True,
                "weight_numel": weights,
                "_profiling_str": f"{name}({in1} x {in2} -> {out})",
                **self.compiled("_compiled_main_left_right", "_compiled_main_right"),
            },
            {"weight": self.array(weights), "output_mask": np.ones(16, np.float32)},
        )

    def convolution(self, edge, out, count):
        rows = tuple((0, i % 4, i, "uvu", True, 0.5, (4, 1)) for i in range(count))
        name = "_tensor_product.TensorProduct"
        return self.product(name, edge, "1x0e+1x1o+1x2e+1x3o", out, rows)

    def activation(self, function, scale, irreps):
        act = module(
            "e3nn.math._normalize_activation.normalize2mom",
            {"_is_id": False, "f": function, "cst": scale},
        )
        settings = {"irreps_in": irreps, "irreps_out": irreps}
        return module("e3nn.nn._activation.Activation", settings, children={"acts": listed(act)})

    def gate(self, c):
        """The gate of e3nn, which mace-torch 0.3.14 uses."""
        outs = (f"{c}x0e", f"{3 * c}x0e", f"{c}x1o+{c}x2e+{c}x3o")
        cut = module(
            "e3nn.nn._extract.Extract",
            {
                "irreps_in": f"{c}x0e+{3 * c}x0e+{c}x1o+{c}x2e+{c}x3o",
                "irreps_outs": outs,
                "instructions": ((0,), (1,), (2, 3, 4)),
                **self.compiled("_compiled_forward"),
            },
        )
        settings = {"irreps_outs": outs, "irreps_in": f"{4 * c}x0e+{c}x1o+{c}x2e+{c}x3o"}
        rows = tuple((i, i, i, "uuu", False, 1.0, (c,)) for i in range(3))
        name = "_sub.ElementwiseTensorProduct"
        return module(
            "e3nn.nn._gate.Gate",
            {
                "irreps_scalars": outs[0],
                "irreps_gates": outs[1],
                "irreps_gated": outs[2],
                "_irreps_in": settings["irreps_in"],
                "_irreps_out": f"{outs[0]}+{outs[2]}",
            },
            children={
                "sc": module("e3nn.nn._gate._Sortcut", settings, children={"cut": cut}),
                "act_scalars": self.activation(SILU, 1.679177, outs[0]),
                "act_gates": self.activation(SIGMOID, 1.8467, outs[1]),
                "mul": self.product(name, outs[2], outs[1], outs[2], rows),
            },
        )

    def new_gate(self, c):
        """The gate that mace-torch 0.3.18 has instead."""
        return module(
            "mace.modules.gate.GatedEquivariantBlock",
            {
                "_layout_is_ir_mul": False,
                "_irreps_in": f"{2 * c}x0e+{c}x1o",
                "_irreps_out": f"{c}x0e+{c}x1o",
                "irreps_scalars": f"{c}x0e",
                "irreps_gates": f"{c}x0e",
                "irreps_gated": f"{c}x1o",
                "_s_start": 0,
                "_s_len": c,
                "_gated_info": ((2 * c, 3 * c, 3, c, 0),),
                "_act_scalar": SILU,
                "_scalar_cst": 1.679177,
                "_act_gate": SIGMOID,
                "_gate_cst": 1.8467,
                "_has_act_scalar": True,
                "_has_act_gate": True,
            },
        )

    def radial(self, *sizes):
        steps = []
        for i, (a, b) in enumerate(itertools.pairwise(sizes)):
            weights = {"weight": self.array(b, a), "bias": self.array(b)}
            settings = {"in_features": a, "out_features": b}
            steps.append(module("torch.nn.modules.linear.Linear", settings, weights))
            if i < len(sizes) - 2:
                norm = {"normalized_shape": (b,), "eps": 1e-5, "elementwise_affine": True}
                weights = {"weight": self.array(b), "bias": self.array(b)}
                steps.append(module("torch.nn.modules.normalization.LayerNorm", norm, weights))
                steps.append(module("torch.nn.modules.activation.SiLU", {"inplace": False}))
        net = module(
            "torch.nn.modules.container.Sequential",
            children={str(i): step for i, step in enumerate(steps)},
        )
        return module("mace.modules.radial.RadialMLP", {"hs": sizes}, children={"net": net})

    def fully_connected(self, *sizes):
        act = module(
            "e3nn.math._normalize_activation.normalize2mom",
            {"_is_id": False, "f": SILU, "cst": 1.679177},
        )
        layers = {}
        for i, (a, b) in enumerate(itertools.pairwise(sizes)):
            last = i == len(sizes) - 2
            settings = {"h_in": a, "h_out": b, "var_in": 1, "var_out": 1, "_profiling_str": "L"}
            layers[f"layer{i}"] = module(
                "e3nn.nn._fc._Layer",
                settings | ({"act": None} if last else {}),
                {"weight": self.array(a, b)},
                {} if last else {"act": act},
            )
        return module("e3nn.nn._fc.FullyConnectedNet", {"hs": sizes}, children=layers)

    def contraction(self, elements, c, m):
        """One output degree with ``m`` components, for three densities."""
        paths, shape = (1, 4, 23), (m,) if m > 1 else ()
        weights = [self.array(elements, k, c) for k in paths]
        graphs = module(LIST, {str(i): skipped(GRAPH_MODULE, 300) for i in range(2)})
        tensors = {
            f"U_matrix_{n}": self.array(*shape, *(16,) * n, k) for n, k in enumerate(paths, 1)
        }
        flags = ("weights_1_zeroed", "weights_0_zeroed", "weights_max_zeroed")
        tensors |= {"weights_max": weights[2], **{name: np.array(False) for name in flags}}
        parameters = module(
            "torch.nn.modules.container.ParameterList",
            {"_size": 2},
            {"0": weights[1], "1": weights[0]},
        )
        return module(
            "mace.modules.symmetric_contraction.Contraction",
            {
                "num_features": c,
                "coupling_irreps": "1x0e+1x1o+1x2e+1x3o",
                "correlation": 3,
                "graph_opt_main": skipped(GRAPH_MODULE, 400),
            },
            tensors,
            {
                "contractions_weighting": graphs,
                "contractions_features": graphs,
                "weights": parameters,
            },
        )

    def interaction(self, c, edge, first, hidden_out, gate):
        elements, target = "89x0e", f"{c}x0e+{c}x1o+{c}x2e+{c}x3o"
        node = f"{c}x0e" if first else f"{c}x0e+{c}x1o"
        edges = f"{edge}x0e" if first else f"{edge}x0e+{edge}x1o"
        middle = "+".join(
            [f"{edge}x{ir}" for ir in ("0e", "1o", "2e", "3o")] * (1 if first else 2)
            + ([] if first else [f"{edge}x1o", f"{edge}x2e"])
        )
        gated = f"{4 * c}x0e+{c}x1o+{c}x2e+{c}x3o"
        shape = {"irreps": target, "cueq_config": None, "dims": (1, 3, 5, 7), "muls": (c,) * 4}
        count = 4 if first else 10
        return module(
            "mace.modules.blocks.RealAgnosticResidualNonLinearInteractionBlock",
            {
                "node_attrs_irreps": elements,
                "node_feats_irreps": node,
                "edge_attrs_irreps": "1x0e+1x1o+1x2e+1x3o",
                "edge_feats_irreps": "10x0e",
                "target_irreps": target,
                "hidden_irreps": hidden_out,
                # A plain number up to at least mace-torch 0.3.14, and a buffer in 0.3.18.
                "avg_num_neighbors": 31.25,
                "radial_MLP": (64, 64, 64),
                "edge_irreps": edges,
                "cueq_config": None,
                "oeq_config": None,
                "irreps_out": target,
                "irreps_nonlin": gated,
                "transpose_mul_ir": None,
                "transpose_ir_mul": None,
            },
            {"alpha": np.float32(20).reshape(()), "beta": np.float32(0).reshape(())},
            {
                "source_embedding": self.linear(elements, f"{c}x0e"),
                "target_embedding": self.linear(elements, f"{c}x0e"),
                "linear_up": self.linear(node, edges),
                "conv_tp": self.convolution(edges, middle, count),
                "conv_tp_weights": self.radial(10 + 2 * c, 64, 64, 64, count * edge),
                "skip_tp": self.linear(node, hidden_out),
                "reshape": module("mace.modules.irreps_tools.reshape_irreps", shape),
                "equivariant_nonlin": gate(c),
                "linear_res": self.linear(edges, gated),
                "linear_1": self.linear(middle, gated),
                "linear_2": self.linear(target, target),
                "density_fn": self.radial(10 + 2 * c, 64, 1),
            },
        )

    def model(self, c=8, edge=4, gate=None):
        """Return a model with the settings of ``config-mace-mh-1.yaml`` and free channel counts."""
        gate = gate or self.gate
        heads = ("omat_pbe", "omol")
        both, scalars = f"{c}x0e+{c}x1o", f"{c}x0e"
        products = [
            module(
                "mace.modules.blocks.EquivariantProductBasisBlock",
                {"use_sc": True, "use_agnostic_product": True, "cueq_config": None},
                children={
                    "symmetric_contractions": module(
                        "mace.modules.symmetric_contraction.SymmetricContraction",
                        {
                            "irreps_in": f"{c}x0e+{c}x1o+{c}x2e+{c}x3o",
                            "irreps_out": out,
                            "internal_weights": True,
                            "shared_weights": None,
                        },
                        children={
                            "contractions": listed(*(self.contraction(1, c, m) for m in sizes))
                        },
                    ),
                    "linear": self.linear(out, out),
                },
            )
            for out, sizes in ((both, (1, 3)), (scalars, (1,)))
        ]
        readouts = [
            module(
                "mace.modules.blocks.LinearReadoutBlock",
                children={"linear": self.linear(both, "2x0e")},
            ),
            module(
                "mace.modules.blocks.NonLinearReadoutBlock",
                {"hidden_irreps": "32x0e", "num_heads": 2},
                children={
                    "linear_1": self.linear(scalars, "32x0e"),
                    "non_linearity": self.activation(SILU, 1.679177, "32x0e"),
                    "linear_2": self.linear("32x0e", "2x0e"),
                },
            ),
        ]
        radii = self.array(119)
        transform = {name: self.array() for name in "qpa"} | {"covalent_radii": radii}
        cutoff = {"p": np.array(5, np.int32), "r_max": np.float32(6).reshape(())}
        zbl = {"c": self.array(4), "p": np.array(5, np.int32), "covalent_radii": self.array(119)}
        zbl |= {"a_exp": self.array(), "a_prefactor": self.array()}
        bessel = {name: self.array() for name in ("r_max", "prefactor")}
        bessel |= {"bessel_weights": self.array(10)}
        return module(
            "mace.modules.models.ScaleShiftMACE",
            {
                "heads": heads,
                "lammps_mliap": False,
                "apply_cutoff": False,
                "edge_irreps": f"{edge}x0e+{edge}x1o",
                "use_reduced_cg": True,
                "use_agnostic_product": True,
                "use_so3": False,
                "use_last_readout_only": False,
                "pair_repulsion": True,
            },
            {
                "atomic_numbers": np.arange(1, 90),
                "r_max": np.float32(6).reshape(()),
                "num_interactions": np.array(2),
            },
            {
                "node_embedding": module(
                    "mace.modules.blocks.LinearNodeEmbeddingBlock",
                    children={"linear": self.linear("89x0e", scalars)},
                ),
                "radial_embedding": module(
                    "mace.modules.blocks.RadialEmbeddingBlock",
                    {"out_dim": 10, "apply_cutoff": False},
                    children={
                        "bessel_fn": module("mace.modules.radial.BesselBasis", {}, bessel),
                        "distance_transform": module(
                            "mace.modules.radial.AgnesiTransform", {}, transform
                        ),
                        "cutoff_fn": module("mace.modules.radial.PolynomialCutoff", {}, cutoff),
                    },
                ),
                "pair_repulsion_fn": module("mace.modules.radial.ZBLBasis", {}, zbl),
                "spherical_harmonics": module(
                    "e3nn.o3._spherical_harmonics.SphericalHarmonics",
                    {
                        "normalize": True,
                        "normalization": "component",
                        "irreps_in": "1x1o",
                        "irreps_out": "1x0e+1x1o+1x2e+1x3o",
                        "_ls_list": (0, 1, 2, 3),
                        "_lmax": 3,
                        "_is_range_lmax": True,
                        "_prof_str": "spherical_harmonics([0, 1, 2, 3])",
                    },
                ),
                "atomic_energies_fn": module(
                    "mace.modules.blocks.AtomicEnergiesBlock",
                    {},
                    {"atomic_energies": self.array(2, 89)},
                ),
                "interactions": listed(
                    self.interaction(c, edge, True, both, gate),
                    self.interaction(c, edge, False, scalars, gate),
                ),
                "products": listed(*products),
                "readouts": listed(*readouts),
                "scale_shift": module(
                    "mace.modules.blocks.ScaleShiftBlock",
                    {},
                    {"scale": self.array(2), "shift": self.array(2)},
                ),
            },
        )


def every_form():
    """Return a tree with every kind of value, every type of tensor and both gates."""
    tree = Tree()
    tensors = {
        name: np.array([[0, 1, 1], [1, 0, 1]]).astype(name) * np.array(1, name) for name in TYPES
    }
    extra = {
        "nothing": None,
        "numbers": (0, 255, 256, 65535, 65536, -1, -(2**31), 2**40, -(2**63)),
        "real": (0.5, -math.inf, 1e-300),
        "text": "\u00c5 \u4e2d",
        "nested": {"a": {"b": (True, (False, ("x",)))}, "empty": {}},
        "no_irreps": "",
        "one_irrep": "2o",
        "irreps_sizes": "0x0e+128x1o+3x12e",
        "__codegen__": {"none": skipped("TorchScript", 0), "some": skipped("TorchScript", 700)},
        "bias": None,
    }
    empty = {"scalar": np.array(1.5), "none": np.empty((0,), np.float32), "flat": np.empty((3, 0))}
    known = sorted(_module_archive._MODULES)
    return module(
        "mace.modules.models.MACE",
        extra,
        tensors | empty,
        {
            "model": tree.model(),
            "new_gate": tree.new_gate(8),
            "layers": tree.fully_connected(4, 8, 8, 2),
            "every_class": listed(*(module(kind) for kind in known)),
        },
    )


@pytest.fixture
def read(tmp_path):
    def run(data, **options):
        path = tmp_path / "file.model"
        path.write_bytes(data)
        return read_module_archive(path, **options)

    return run


@pytest.fixture
def refuse(read):
    def run(data, message, **options):
        with pytest.raises(ModuleArchiveError, match=message):
            read(data, **options)

    return run


def assert_same(found, expected):
    paths = [path for path, _ in expected.walk()]
    assert [path for path, _ in found.walk()] == paths
    for (path, a), (_, b) in zip(found.walk(), expected.walk(), strict=True):
        assert a.kind == b.kind, path
        assert dict(a.attributes) == dict(b.attributes), path
        assert [type(v) for v in a.attributes.values()] == [
            type(a_value) for a_value in (b.attributes[name] for name in a.attributes)
        ]
        assert a.tensors.keys() == b.tensors.keys(), path
        for name, array in a.tensors.items():
            assert array.dtype == b.tensors[name].dtype and array.shape == b.tensors[name].shape
            np.testing.assert_array_equal(array, b.tensors[name])


# Reading


@pytest.mark.parametrize(
    "options", [{}, {"old": True}, {"byteorder": "big"}], ids=["new", "old", "big"]
)
def test_a_tree_with_every_form_survives(read, options):
    root = every_form()
    data = module_archive(root, **options)
    result = read(data)
    assert_same(result.root, root)
    assert result.byte_size == len(data) and result.sha256 == hashlib.sha256(data).hexdigest()


def test_results_are_read_only(read):
    root = read(module_archive(every_form())).root
    arrays = root.all_tensors()
    assert len(arrays) > 150
    for array in arrays.values():
        assert array.dtype.isnative and not array.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            array.flags.writeable = True
    for mapping in (root.attributes, root.tensors, root.children):
        with pytest.raises(TypeError):
            mapping["new"] = None


def test_views_of_one_storage_share_its_memory(read):
    base = np.arange(24, dtype=np.float32)
    views = {
        "whole": base,
        "part": base[5:9],
        "turned": base.reshape(4, 6).T,
        "column": base.reshape(4, 6)[1:, 2],
        "repeated": np.broadcast_to(base[3:4], (5, 1000)),
    }
    data = module_archive(module(LIST, tensors=views))
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert [n for n in archive.namelist() if "/data/" in n] == ["model/data/0"]
    found = read(data).root.tensors
    for name, view in views.items():
        np.testing.assert_array_equal(found[name], view)
        assert np.shares_memory(found[name], found["whole"])


def test_no_setting_is_required_and_none_is_added(read):
    """Files from before a setting existed do not have it, such as the published MACE-MH-1."""
    names = ("_parameters", "_buffers", "_modules")
    for kind in sorted(_module_archive._MODULES):
        root = read(stream_archive(pickle_stream(New(kind, (), {name: {} for name in names})))).root
        assert root.kind == kind
        assert not root.attributes and not root.tensors and not root.children
    # `avg_num_neighbors` is a plain number in older files and a buffer in newer ones.
    kind = "mace.modules.blocks.RealAgnosticInteractionBlock"
    for form in (
        {"attributes": {"avg_num_neighbors": 7.5}},
        {"tensors": {"avg_num_neighbors": 7.5}},
    ):
        form = {
            k: {n: np.array(v) if k == "tensors" else v for n, v in e.items()}
            for k, e in form.items()
        }
        assert_same(read(module_archive(module(kind, **form))).root, module(kind, **form))


def test_the_records_of_the_source_form_survive(read):
    nonlinear = "RealAgnosticResidualNonLinearInteractionBlock"
    cases = [
        source_form.Settings(),
        source_form.Settings(kind="MACE", layers=1, correlation=3, l_max=3, heads=("a", "b")),
        source_form.Settings(
            hidden="4x0e", agnesi=True, repulsion=True, edge="2x0e+2x1o", edge_first=True
        ),
        *(
            source_form.Settings(
                first=nonlinear,
                later=nonlinear,
                old_gate=old_gate,
                one_product=True,
                readout="NonLinearBiasReadoutBlock",
            )
            for old_gate in (False, True)
        ),
    ]
    for settings in cases:
        for record in (
            source_form.random_record(settings),
            source_form.with_type(source_form.random_record(settings), "f4"),
        ):
            for options in ({}, {"old": True}, {"byteorder": "big"}):
                data = module_archive(record, code=[b"compiled"], **options)
                assert_same(read(data).root, record)


def test_a_repeated_module_is_one_record(read):
    act = module("torch.nn.modules.activation.SiLU", {"inplace": False})
    root = read(module_archive(listed(act, act, module(act.kind, {"inplace": True})))).root
    assert root.children["0"] is root.children["1"] is not root.children["2"]


def test_a_model_of_the_form_of_mh1_stays_far_below_the_limits(read, monkeypatch):
    # The counts do not depend on the number of channels. The weights of 512 channels add 28 MB.
    data = module_archive(Tree().model())
    seen = {}
    run, measure = _module_archive._Interpreter.run, _module_archive._measure

    def spy(self):
        steps = itertools.count(1)
        step = self._step
        self._step = lambda code: (seen.update(opcodes=next(steps)), step(code))
        result = run(self)
        seen.update(memo=len(self._memo), extent=measure(result, 0, {}))
        return result

    monkeypatch.setattr(_module_archive._Interpreter, "run", spy)
    root = read(data).root
    assert 10_000 < 10 * seen["opcodes"] < _module_archive._MAX_OPCODES
    assert 10 * seen["memo"] < _module_archive._MAX_MEMO
    assert 3 * seen["extent"][0] < _module_archive._MAX_DEPTH
    assert 10 * seen["extent"][1] < _module_archive._MAX_VALUES
    assert 10 * len(list(root.walk())) < _module_archive._MAX_MODULES
    assert 10 * len(root.all_tensors()) < _module_archive._MAX_TENSORS


class _Stand(tuple):
    """A tuple with a class, like those of e3nn."""


class _Instruction(NamedTuple):
    i_in: int
    i_out: int
    path_shape: tuple
    path_weight: float


class _Module:
    pass


class _Weights:
    """Stands for a tensor with the reduction that PyTorch has in ``_reduce_ex_internal``."""

    def __reduce_ex__(self, protocol):
        return _rebuild, (_Block(), 1, (2, 2), (2, 1), False, OrderedDict())


class _Block:
    pass


def _rebuild():
    raise AssertionError("pickling must not call this")


@pytest.mark.parametrize("base", [pickle._Pickler, pickle.Pickler], ids=["python", "c"])
def test_reads_what_the_pickler_of_python_writes(read, tmp_path, base):
    """The writer and the reader could share a misreading of pickle, so this stream has neither."""
    names = {
        "_Irrep": "e3nn.o3._irreps Irrep",
        "_Term": "e3nn.o3._irreps _MulIr",
        "_Irreps": "e3nn.o3._irreps Irreps",
        "_Instruction": "e3nn.o3._linear Instruction",
        "_Module": "e3nn.o3._linear Linear",
        "_rebuild": "torch._utils _rebuild_tensor_v2",
        "_Kind": "torch FloatStorage",
        "_silu": "torch.nn.functional silu",
    }
    here = globals()
    created = {name: type(name, (_Stand,), {}) for name in ("_Irrep", "_Term", "_Irreps", "_Kind")}
    created["_silu"] = lambda: None
    created["_silu"].__qualname__ = "_silu"
    for name, value in created.items():
        value.__module__ = __name__
        here[name] = value

    class Pickler(base):
        def persistent_id(self, value):
            if isinstance(value, _Block):
                return ("storage", created["_Kind"], "0", "cuda:0", 6)
            return None

    try:
        irrep, term, irreps = (created[name] for name in ("_Irrep", "_Term", "_Irreps"))
        linear = _Module()
        linear.__dict__ |= {
            "training": True,
            "_parameters": OrderedDict(),
            "_buffers": {"weight": _Weights()},
            "_modules": OrderedDict(),
            "_non_persistent_buffers_set": {"a", "b"},
            "_forward_hooks": OrderedDict(),
            "irreps_in": irreps((term((512, irrep((0, 1)))), term((3, irrep((1, -1)))))),
            "instructions": [_Instruction(0, 1, (2, 3), 0.5)],
            "__codegen__": {"_compiled_main": bytes(range(256)), "_compiled_right": b""},
            "f": created["_silu"],
            "values": [None, True, -5, 300, 70_000, 2**50, "é", 1.5, {"k": [1]}, (1, 2, 3, 4)],
        }
        target = io.BytesIO()
        Pickler(target, 2).dump(linear)
    finally:
        for name in created:
            del here[name]
    payload = target.getvalue()
    for name, full_name in names.items():
        old = f"c{__name__}\n{name}\n".encode()
        assert old in payload
        payload = payload.replace(old, f"c{full_name.replace(' ', chr(10))}\n".encode())
    root = read(stream_archive(payload, {"0": np.arange(6, dtype="<f4").tobytes()})).root
    code = hashlib.sha256(bytes(range(256))).hexdigest()
    assert dict(root.attributes) == {
        "irreps_in": "512x0e+3x1o",
        "instructions": ((0, 1, (2, 3), 0.5),),
        "__codegen__": {
            "_compiled_main": Skipped("TorchScript", 256, code),
            "_compiled_right": Skipped("TorchScript", 0, hashlib.sha256().hexdigest()),
        },
        "f": SILU,
        "values": (None, True, -5, 300, 70_000, 2**50, "é", 1.5, {"k": (1,)}, (1, 2, 3, 4)),
    }
    np.testing.assert_array_equal(root.tensors["weight"], [[1, 2], [3, 4]])


@pytest.mark.data
@pytest.mark.parametrize(
    ("release", "path"),
    [
        ("aceff-2.0", "aceff_2_0/original/aceff_v2.0.ckpt"),
        ("aceff-2-resp-1", "aceff_2_resp_1/original/aceff-2-resp-1.ckpt"),
    ],
)
def test_the_lower_layers_read_a_file_that_pytorch_has_written(monkeypatch, release, path):
    """The files hold dictionaries, so only the archive, the stream and the tensors are compared."""
    path = Path(__file__).parents[1] / "results" / "models" / path
    if not path.is_file():
        pytest.skip(f"{path.name} is not on this machine")
    with pytest.raises(ModuleArchiveError, match="holds a dictionary"):
        read_module_archive(path)
    known = MLIP_CHECKPOINTS[release]
    expected = load_aceff2_zip_checkpoint(
        path, expected_sha256=known.sha256, expected_byte_size=known.byte_size
    )["state_dict"]

    class Interpreter(_module_archive._Interpreter):
        def _step(self, code):
            if code == b"b" and type(self._stack[-2]) is _module_archive._Pairs:
                # The versions of the state dictionary. A module has no such entry.
                self._pop()
            else:
                super()._step(code)

    with path.open("rb") as handle:
        _module_archive._check_directory(handle, known.byte_size)
        with zipfile.ZipFile(handle) as archive:
            members, folder = _module_archive._zip_members(archive.infolist())
            interpreter = Interpreter(archive.read(f"{folder}/data.pkl"))
            root = dict(_module_archive._entries(interpreter.run(), "root"))
            blocks = _module_archive._read_storages(
                archive, members, folder, interpreter.storages, False
            )
    builder = _module_archive._Builder(blocks)
    entries = dict(_module_archive._entries(root["state_dict"], "state_dict"))
    assert entries.keys() == expected.keys()
    for name, value in entries.items():
        found = builder._tensor(value, name)
        assert found.dtype == expected[name].dtype
        np.testing.assert_array_equal(found, expected[name])


def test_the_archive_has_the_layout_of_pytorch():
    data = module_archive(module(LIST, tensors={"weight": np.arange(5.0), "bias": np.ones(3)}))
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            sizes = struct.unpack("<2H", data[info.header_offset + 26 : info.header_offset + 30])
            assert (info.header_offset + 30 + sum(sizes)) % 64 == 0
            assert info.compress_type == zipfile.ZIP_STORED and not info.extra


# Side effects of reading

_EVENTS: list[tuple] | None = None


def _audit(event, arguments):
    if _EVENTS is not None:
        _EVENTS.append((event, arguments))


sys.addaudithook(_audit)


@contextlib.contextmanager
def watched():
    """Collect what Python reports to audit hooks: imports, code, files, processes and sockets."""
    global _EVENTS
    _EVENTS = events = []
    try:
        yield events
    finally:
        _EVENTS = None


@pytest.fixture
def budget(monkeypatch):
    """Replace the shared compute budget, which uses shared memory and is no part of the reader."""
    asked = []
    monkeypatch.setattr(
        _module_archive._admission, "admit", lambda **options: asked.append(options)
    )
    return asked


RUNS = ("compile", "exec", "import", "pickle.", "subprocess.", "os.", "socket.", "ctypes.")


def assert_only_reads(events, path):
    opened = [arguments for event, arguments in events if event == "open"]
    assert [str(name) for name, *_ in opened] == [str(path)]
    assert all(mode == "r" for _, mode, _ in opened)
    bad = [event for event, _ in events if event.startswith(RUNS)]
    assert not bad, bad


def test_reading_leaves_no_trace(tmp_path, monkeypatch, budget):
    folder = tmp_path / "models"
    folder.mkdir()
    path = folder / "original.model"
    path.write_bytes(module_archive(Tree().model()))
    before = hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns
    path.chmod(0o444)
    folder.chmod(0o555)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    read_module_archive(path)
    loaded = set(sys.modules)
    try:
        with watched() as events:
            result = read_module_archive(path, expected_sha256=before[0])
    finally:
        folder.chmod(0o755)
    assert result.sha256 == before[0]
    assert_only_reads(events, path)
    assert set(sys.modules) == loaded
    assert not {name.partition(".")[0] for name in sys.modules} & {"torch", "e3nn", "mace"}
    assert before == (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
    assert [p.name for p in folder.iterdir()] == ["original.model"] and not list(work.iterdir())


def test_memory_is_reserved_before_any_tensor_is_read(tmp_path, monkeypatch, budget):
    path = tmp_path / "file.model"
    arrays = {"a": np.arange(100.0), "b": np.arange(10.0)}
    path.write_bytes(module_archive(module(LIST, tensors=arrays | {"c": arrays["a"][1:]})))
    read_module_archive(path)
    assert budget == [{"additional_bytes": 800 + 80 + 800}]

    def deny(**options):
        raise MemoryError("no room")

    read, names = _module_archive._read_bounded_zip_entry, []
    monkeypatch.setattr(_module_archive._admission, "admit", deny)
    monkeypatch.setattr(
        _module_archive,
        "_read_bounded_zip_entry",
        lambda archive, info, limit: (names.append(info.filename), read(archive, info, limit))[1],
    )
    with pytest.raises(MemoryError, match="no room"):
        read_module_archive(path)
    assert names == ["model/data.pkl", "model/byteorder"]


def test_the_reader_needs_no_training_package():
    code = (
        "import sys, mlx_atomistic._module_archive\n"
        "assert not {'torch', 'e3nn', 'mace', 'cuequivariance'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


CALLS: list[tuple] = []


def canary(*arguments):
    CALLS.append(arguments)
    return Bird()


class Bird:
    """Records every way in which a pickle stream can touch a class."""

    def __new__(cls, *arguments):
        CALLS.append(("new", *arguments))
        return super().__new__(cls)

    def __setstate__(self, state):
        CALLS.append(("state", state))

    def append(self, item):
        CALLS.append(("append", item))

    def __setitem__(self, key, value):
        CALLS.append(("item", key, value))


HERE = f"{__name__}\n"
CANARY, BIRD = f"c{HERE}canary\n".encode(), f"c{HERE}Bird\n".encode()
HOSTILE = {
    "REDUCE": CANARY + b"X\1\0\0\0x\x85R.",
    "BUILD": BIRD + b")\x81}b.",
    "BUILD after REDUCE": CANARY + b")R}b.",
    "INST": b"(" + f"i{HERE}canary\n".encode() + b".",
    "OBJ": b"(" + BIRD + b"o.",
    "NEWOBJ": BIRD + b")\x81.",
    "NEWOBJ_EX": BIRD + b")}\x92.",
    "APPEND": CANARY + b")RNa.",
    "SETITEM": CANARY + b")RNNs.",
    "EXT1": b"\x82\xf0)R.",
    "EXT2": b"\x83\xf0\0)R.",
    "EXT4": b"\x84\xf0\0\0\0)R.",
    "STACK_GLOBAL": b"X"
    + struct.pack("<I", len(__name__))
    + __name__.encode()
    + b"X\6\0\0\0canary\x93)R.",
}


@pytest.fixture
def extension():
    copyreg.add_extension(__name__, "canary", 0xF0)
    yield
    copyreg.remove_extension(__name__, "canary", 0xF0)


@pytest.mark.parametrize("trusted", [False, True], ids=["unknown name", "name in the list"])
@pytest.mark.parametrize("payload", HOSTILE.values(), ids=HOSTILE)
def test_no_opcode_calls_anything(tmp_path, monkeypatch, budget, extension, payload, trusted):
    payload = b"\x80\x02" + payload
    CALLS.clear()
    pickle.loads(payload)
    assert CALLS, "the stream has to reach the canary in a normal unpickler"
    CALLS.clear()
    if trusted:
        # Nothing runs even if both names pass the first check by mistake.
        names = {f"{__name__}.canary", f"{__name__}.Bird"}
        for group in ("_NAMES", "_CALLS", "_CLASSES"):
            monkeypatch.setattr(_module_archive, group, getattr(_module_archive, group) | names)
    path = tmp_path / "hostile.model"
    path.write_bytes(stream_archive(payload))
    loaded = set(sys.modules)
    with watched() as events, pytest.raises(ModuleArchiveError):
        read_module_archive(path)
    assert not CALLS
    assert_only_reads(events, path)
    assert set(sys.modules) == loaded


def test_a_module_that_the_file_names_is_not_imported(tmp_path, monkeypatch):
    marker = tmp_path / "ran"
    (tmp_path / "planted.py").write_text(f"open({str(marker)!r}, 'w').close()\ndef f(): pass\n")
    monkeypatch.syspath_prepend(tmp_path)
    path = tmp_path / "file.model"
    path.write_bytes(stream_archive(b"\x80\x02cplanted\nf\n)R."))
    with pytest.raises(ModuleArchiveError, match="names 'planted.f'"):
        read_module_archive(path)
    assert "planted" not in sys.modules and not marker.exists()


def test_stored_code_is_not_run(tmp_path, budget):
    marker = tmp_path / "ran"
    source = f"open({str(marker)!r}, 'w').close()\n"
    empty = {name: {} for name in ("_parameters", "_buffers", "_modules")}
    graph = Call("torch.fx.graph_module.reduce_graph_module", (empty | {"_code": source}, source))
    state = base_state(_modules={"g": graph}, __codegen__={"main": source.encode()})
    root = New(LIST, (), state)
    path = tmp_path / "file.model"
    path.write_bytes(stream_archive(pickle_stream(root)))
    with watched() as events:
        result = read_module_archive(path).root
    assert_only_reads(events, path)
    assert not marker.exists()
    digest = hashlib.sha256(2 * source.encode()).hexdigest()
    assert result.attributes["g"] == Skipped(GRAPH_MODULE, 2 * len(source), digest)
    assert result.attributes["__codegen__"]["main"].byte_size == len(source)


# Refusals


def base_state(**entries):
    empty = {name: {} for name in ("_parameters", "_buffers", "_modules")}
    return {"training": True} | empty | entries


def stored(**entries):
    """Return an archive with one module whose state has the given entries."""
    return stream_archive(pickle_stream(New(LIST, (), base_state(**entries))))


def tensor(storage=None, offset=0, shape=(2, 3), steps=(3, 1), hooks=None, gradient=False, more=()):
    storage = storage or Storage("FloatStorage", "0", 6)
    arguments = (storage, offset, shape, steps, gradient, hooks or {}, *more)
    return Call("torch._utils._rebuild_tensor_v2", arguments)


def with_tensor(value, data=bytes(24)):
    payload = pickle_stream(New(LIST, (), base_state(_buffers={"t": value})))
    return stream_archive(payload, {"0": data} if b"FloatStorage" in payload else {})


def irreps(*terms):
    return New(IRREPS + "Irreps", (tuple(terms),))


def term(count, degree, parity):
    return New(IRREPS + "_MulIr", ((count, New(IRREPS + "Irrep", ((degree, parity),))),))


def test_the_templates_of_the_refusals_are_valid(read):
    root = read(stored(a=irreps(term(3, 1, -1)))).root
    assert dict(root.attributes) == {"a": "3x1o"}
    found = read(with_tensor(tensor(), np.arange(6, dtype="<f4").tobytes())).root.tensors["t"]
    np.testing.assert_array_equal(found, [[0, 1, 2], [3, 4, 5]])


STREAMS = {
    "state of a call": (b"c__builtin__\nset\n]\x85R}b.", "sets the state of __builtin__.set"),
    "unknown global": (b"cos\nsystem\n.", "names 'os.system'"),
    "new builtins name": (b"cbuiltins\nset\n.", "names 'builtins.set'"),
    "dotted attribute": (b"ctorch.nn\nfunctional.silu\n.", "names"),
    "name without end": (b"cos.path", "truncated or too long"),
    "name too long": (b"c" + b"a" * 300 + b"\nb\n.", "truncated or too long"),
    "unknown opcode": (b"\xff.", r"opcode b'\\xff' at byte 2 is not allowed"),
    "second protocol": (b"\x80\x02N.", "not allowed"),
    "text id": (b"P0\n.", "not allowed"),
    "truncated value": (b"J\0\0", "truncated"),
    "truncated text": (b"X\5\0\0\0abc", "truncated"),
    "no end": (b"N", "truncated"),
    "trailing bytes": (b"N.N", "follow the end"),
    "empty stack": (b".", "not there"),
    "unused value": (b"NN.", "unused values"),
    "open group": (b"(N.", "unused values"),
    "group without start": (b"t.", "did not open"),
    "memo of nothing": (b"q\0.", "not there"),
    "unknown reference": (b"h\5.", "did not define"),
    "append to a tuple": (b")Na.", "wrong type"),
    "entry of a list": (b"]NNs.", "wrong type"),
    "key without value": (b"}(Nu.", "without a value"),
    "state of a list": (b"]}b.", "wrong type"),
    "call of a text": (b"X\1\0\0\0x)R.", "no name"),
    "call without a tuple": (b"ccollections\nOrderedDict\n]R.", "no name"),
    "call of a class": (b"ce3nn.o3._linear\nLinear\n)R.", "wrong way"),
    "object of a function": (b"ctorch.nn.functional\nsilu\n)\x81.", "wrong way"),
    "integer too long": (b"\x8a\x09" + bytes(9) + b".", "integer has 9 bytes"),
    "text too long": (b"X\1\0\0\1", "text has 16777217 bytes"),
    "text not in UTF-8": (b"X\1\0\0\0\xff.", "utf-8"),
    "contains itself": (b"]q\0h\0a.", "contains itself"),
    "dictionary": (b"}.", "holds a dictionary"),
    "no module": (b"N.", "root is no known module"),
    "id is no tuple": (b"NQ.", "does not describe"),
}


@pytest.mark.parametrize(("payload", "message"), STREAMS.values(), ids=STREAMS)
def test_refuses_a_stream(refuse, payload, message):
    refuse(stream_archive(b"\x80\x02" + payload), message)


def test_refuses_other_protocols(refuse):
    for protocol in (0, 1, 3, 4, 5):
        refuse(stream_archive(pickle.dumps([1], protocol)), "protocol 2")


F32 = Named("torch.FloatStorage")
IDS = {
    "tag": (("module", F32, "0", "cpu", 6), "does not describe"),
    "length": (("storage", F32, "0", "cpu"), "does not describe"),
    "type is a text": (("storage", "FloatStorage", "0", "cpu", 6), "no known type"),
    "type is a function": (("storage", SILU, "0", "cpu", 6), "no known type"),
    "path as key": (("storage", F32, "../0", "cpu", 6), "wrong key"),
    "number as key": (("storage", F32, 0, "cpu", 6), "wrong key"),
    "long key": (("storage", F32, "0" * 300, "cpu", 6), "wrong key"),
    "location": (("storage", F32, "0", None, 6), "wrong location"),
    "negative length": (("storage", F32, "0", "cpu", -6), "wrong length"),
    "length is true": (("storage", F32, "0", "cpu", True), "wrong length"),
    "bfloat16": (("storage", Named("torch.BFloat16Storage"), "0", "cpu", 6), "bfloat16"),
    "untyped": (("storage", Named("torch.UntypedStorage"), "0", "cpu", 6), "names"),
}


@pytest.mark.parametrize(("reference", "message"), IDS.values(), ids=IDS)
def test_refuses_a_persistent_id(refuse, reference, message):
    payload = pickle_stream(reference)[:-1] + b"Q."
    refuse(stream_archive(payload, {"0": bytes(24)}), message)


PARAMETER = "torch._utils._rebuild_parameter"
TENSORS = {
    "beyond the end": (tensor(offset=1), "beyond its storage"),
    "step too long": (tensor(steps=(4, 1)), "beyond its storage"),
    "negative offset": (tensor(offset=-1), "wrong offset"),
    "negative step": (tensor(offset=5, steps=(-3, 1)), "wrong offset"),
    "negative size": (tensor(shape=(-2, 3)), "wrong offset"),
    "size is true": (tensor(shape=(True, 3)), "wrong offset"),
    "size is a fraction": (tensor(shape=(2.0, 3)), "wrong offset"),
    "ranks differ": (tensor(steps=(1,)), "wrong number of dimensions"),
    "too many dimensions": (tensor(shape=(1,) * 17, steps=(1,) * 17), "wrong number of dimensions"),
    "empty beyond the end": (tensor(offset=7, shape=(0,), steps=(1,)), "beyond its storage"),
    "empty and huge": (tensor(shape=(0, 2**40), steps=(1, 1)), "exceeds the limit"),
    "expanded": (tensor(shape=(2**28,), steps=(0,)), "exceeds the limit"),
    "hooks": (tensor(hooks={"0": None}), "hooks or flags"),
    "flags": (tensor(more=({"conj": True},)), "hooks or flags"),
    "one argument more": (tensor(more=({}, {})), "hooks or flags"),
    "gradient is a number": (tensor(gradient=1), "no known tensor"),
    "no storage": (
        Call("torch._utils._rebuild_tensor_v2", (None, 0, (), (), False, {})),
        "no known tensor",
    ),
    "a number": (1.5, "no known tensor"),
    "a set": (Call("__builtin__.set", ([],)), "no known tensor"),
    "parameter with hooks": (
        Call(PARAMETER, (tensor(), True, {"0": None})),
        "no known parameter",
    ),
    "parameter in a parameter": (
        Call(PARAMETER, (Call(PARAMETER, ()), True, {})),
        "no known tensor",
    ),
    "two lengths": (
        tensor(more=(tensor(Storage("FloatStorage", "0", 5)),)),
        "two types or two lengths",
    ),
    "two types": (
        tensor(more=(tensor(Storage("IntStorage", "0", 6)),)),
        "two types or two lengths",
    ),
}


@pytest.mark.parametrize(("value", "message"), TENSORS.values(), ids=TENSORS)
def test_refuses_a_tensor(refuse, value, message):
    refuse(with_tensor(value), message)


def test_refuses_storages_that_do_not_fit(refuse):
    refuse(with_tensor(tensor(), bytes(23)), "has 23 bytes and should have 24")
    refuse(with_tensor(tensor(), bytes(25)), "has 25 bytes and should have 24")
    payload = pickle_stream(New(LIST, (), base_state(_buffers={"t": tensor()})))
    refuse(stream_archive(payload), "not those that the model names")
    refuse(stream_archive(payload, {"0": bytes(24), "1": b""}), "not those that the model names")
    truth = New(LIST, (), base_state(_buffers={"t": tensor(Storage("BoolStorage", "0", 6))}))
    refuse(stream_archive(pickle_stream(truth), {"0": b"\0\1\2\0\1\0"}), "truth values")
    # A tensor inside of bookkeeping that the reader drops must not vanish.
    graph_state = base_state(_code="", meta={"t": tensor()})
    graph = Call("torch.fx.graph_module.reduce_graph_module", (graph_state, ""))
    root = New(LIST, (), base_state(_modules={"g": graph}))
    refuse(stream_archive(pickle_stream(root), {"0": bytes(24)}), "belong to no parameter")


def graph(state, imports=""):
    return {"_modules": {"g": Call("torch.fx.graph_module.reduce_graph_module", (state, imports))}}


CHILD = New(LIST, (), base_state())
MODULES = {
    "setting is a set": ({"a": Call("__builtin__.set", ([],))}, "no known setting"),
    "setting is a class": ({"a": Named(LIST)}, "a is no known setting"),
    "setting is a call name": ({"a": Named("_codecs.encode")}, "a is no known setting"),
    "setting is a module": ({"a": CHILD}, "a holds .*ModuleList"),
    "setting is a child": ({"_modules": {"b": CHILD}, "a": CHILD}, "a is a module"),
    "setting is a tensor": ({"a": Call("torch._utils._rebuild_tensor_v2", ())}, "no known setting"),
    "child is a text": ({"_modules": {"b": "x"}}, "b is no known module"),
    "child is irreps": ({"_modules": {"b": irreps()}}, "b is no known module"),
    "no parameters": ({"_parameters": None}, "_parameters is no dictionary"),
    "buffers are a list": ({"_buffers": []}, "_buffers is no dictionary"),
    "dot in a name": ({"_modules": {"a.b": CHILD}}, "no valid name"),
    "empty name": ({"_modules": {"": CHILD}}, "no valid name"),
    "one name twice": ({"_modules": {"a": CHILD}, "a": 1}, "one name for two things"),
    "tensor and child": ({"_modules": {"a": None}, "_buffers": {"a": None}}, "one name for two"),
    "number as key": ({"a": {1: 2}}, "a has a key"),
    "key too long": ({"a": {"k" * 257: 2}}, "a has a key"),
    "hook": ({"_forward_hooks": {"0": SILU}}, "_forward_hooks is not empty"),
    "hook of a graph": ({"_forward_pre_hooks": 1}, "_forward_pre_hooks is not empty"),
    "backward hook": ({"_is_full_backward_hook": True}, "_is_full_backward_hook is set"),
    "training": ({"training": 1}, "training is no truth value"),
    "names of buffers": (
        {"_non_persistent_buffers_set": Call("__builtin__.set", ([1],))},
        "no set of names",
    ),
    "irreps of numbers": ({"a": irreps(1)}, "unknown form"),
    "irreps without tuple": ({"a": New(IRREPS + "Irreps", ("1x0e",))}, "unknown form"),
    "irreps with state": ({"a": New(IRREPS + "Irreps", ((),), {"x": 1})}, "unknown form"),
    "irreps count": ({"a": irreps(term(-1, 0, 1))}, "wrong number of irreducible"),
    "irreps degree": ({"a": irreps(term(1, -1, 1))}, "wrong degree"),
    "irreps parity": ({"a": irreps(term(1, 0, 0))}, "wrong degree"),
    "lone term": ({"a": term(1, 0, 1)}, "no known setting"),
    "instruction": ({"a": New("e3nn.o3._linear.Instruction", (1, 2))}, "wrong instruction"),
    "bytes as a setting": ({"a": b"x"}, "a holds _codecs.encode, which is no known setting"),
    "code is a text": ({"__codegen__": {"main": "x"}}, "main has bytes in an unknown form"),
    "code is no dictionary": ({"__codegen__": b"x"}, "__codegen__ is no dictionary"),
    "code in UTF-8": (
        {"__codegen__": {"m": Call("_codecs.encode", ("x", "utf-8"))}},
        "unknown form",
    ),
    "code above 255": (
        {"__codegen__": {"m": Call("_codecs.encode", ("\u4e2d", "latin1"))}},
        "latin-1",
    ),
    "code with size": ({"__codegen__": {"m": Call("__builtin__.bytes", (2**60,))}}, "unknown form"),
    "graph with one argument": (
        {"_modules": {"g": Call("torch.fx.graph_module.reduce_graph_module", ({},))}},
        "no known graph module",
    ),
    "graph with tensors": (graph(base_state(_code="", _buffers={"t": 1})), "not empty"),
    "graph with children": (graph(base_state(_code="", _modules={"t": 1})), "not empty"),
    "graph without code": (graph(base_state()), "without source text"),
    "graph without imports": (graph(base_state(_code=""), 1), "without source text"),
}


@pytest.mark.parametrize(("entries", "message"), MODULES.values(), ids=MODULES)
def test_refuses_a_module(refuse, entries, message):
    refuse(stored(**entries), message)


def test_refuses_an_object_that_is_not_stored_like_a_module(refuse):
    for root in (New(LIST), New(LIST, (1,), base_state())):
        refuse(stream_archive(pickle_stream(root)), "not stored like a module")
    twice = pickle_stream(CHILD)[:-1] + b"}b."
    refuse(stream_archive(twice), "no single dictionary")
    double = pickle_stream(New(LIST, (), base_state()))[:-2] + b"X\1\0\0\0a}sX\1\0\0\0a}sb."
    refuse(stream_archive(double), "a key")


# Limits. Each case exceeds the real limit, and most of the files are small.


def nested(depth, value="x"):
    for _ in range(depth):
        value = [value]
    return value


def doubled(count):
    """A list of a list of a list, each one twice. It has 2**count values and a few bytes."""
    value = ["x"]
    for _ in range(count):
        value = [value, value]
    return value


def test_refuses_what_exceeds_a_limit_of_the_stream(refuse, read):
    limits = _module_archive
    refuse(stream_archive(b"\x80\x02" + b"N" * limits._MAX_OPCODES + b"."), "more than .* opcodes")
    memo = b"".join(b"r" + struct.pack("<I", i) for i in range(limits._MAX_MEMO + 1))
    refuse(stream_archive(b"\x80\x02N" + memo + b"."), "remembers more than")
    refuse(stream_archive(b"\x80\x02" + bytes(limits._MAX_PICKLE_BYTES)), "exceeds size limit")
    # The setting itself is two values deep in the stream.
    read(stored(a=nested(limits._MAX_DEPTH - 2)))
    refuse(stored(a=nested(limits._MAX_DEPTH - 1)), "nested more than")
    refuse(stream_archive(b"\x80\x02" + b"]" * 5000 + b"a" * 4999 + b"."), "nested more than")
    # The part that is reused is within the limit at its first place and beyond it at the second.
    part = nested(60)
    refuse(stored(a=[part, nested(60, part)]), "nested more than")


def test_refuses_references_that_expand(refuse):
    data = stored(a=doubled(60))
    assert len(data) < 5000
    refuse(data, "expands to more than")
    text = "x" * 2**20
    code = {str(i): Call("_codecs.encode", (text, "latin1")) for i in range(33)}
    data = stored(__codegen__=code)
    assert len(data) < 2**21
    refuse(data, "bytes of compiled code")


def test_refuses_too_many_modules_tensors_and_bytes(refuse):
    def repeated(value, count, storages):
        names = {str(i): value for i in range(count)}
        root = New(LIST, (), base_state(_modules=names))
        return stream_archive(pickle_stream(root), storages)

    refuse(repeated(CHILD, _module_archive._MAX_MODULES, {}), "modules, above the limit")
    # 65 tensors in 64 places are one tensor and one module in memory.
    many = New(LIST, (), base_state(_buffers={str(i): tensor() for i in range(65)}))
    refuse(repeated(many, 64, {"0": bytes(24)}), "tensors, above the limit")
    wide = tensor(shape=(2**26,), steps=(0,))
    two = New(LIST, (), base_state(_buffers={"a": wide, "b": wide, "c": wide}))
    refuse(stream_archive(pickle_stream(two), {"0": bytes(24)}), "bytes of tensors, above")


def test_refuses_archives_that_exceed_a_limit(refuse, tmp_path):
    path = tmp_path / "large.model"
    with path.open("wb") as handle:
        # The file has a hole and takes no space on the disk.
        handle.truncate(_module_archive._MAX_FILE_BYTES + 1)
    with pytest.raises(ModuleArchiveError, match="exceed the limit"):
        read_module_archive(path)
    members = [("m/data.pkl", b"")] + [(f"m/data/{i}", b"") for i in range(1024)]
    refuse(zip_archive(members), "entry count 1025 exceeds limit")
    names = [("m/" + "n" * 60_000 + str(i), b"") for i in range(20)]
    refuse(zip_archive(names), "member list has .* bytes, above")


# The archive


def patched(data, position, value):
    return data[:position] + value + data[position + len(value) :]


def valid():
    return module_archive(module(LIST, {"a": 1}, {"weight": np.arange(6, dtype=np.float32)}))


def test_refuses_members_that_are_not_those_of_pytorch(refuse):
    payload = ("m/data.pkl", b"\x80\x02N.")
    refuse(zip_archive([payload], compression=zipfile.ZIP_DEFLATED), "'m/data.pkl' is compressed")
    bomb = ("m/data/0", bytes(10_000_000))
    refuse(zip_archive([payload, bomb], compression=zipfile.ZIP_DEFLATED), "compression ratio")
    with pytest.warns(UserWarning, match="Duplicate name"):
        twice = zip_archive([payload, payload])
    refuse(twice, "Duplicate ZIP entry")
    for name in ("../data.pkl", "/m/data.pkl", "m/../../x", "m//x", "m/./x", "m\\x"):
        refuse(zip_archive([payload, (name, b"")]), "ZIP entry")
    refuse(zip_archive([payload, ("other/data.pkl", b"")]), "one top-level prefix")
    refuse(zip_archive([("m/other", b"")]), "no data.pkl")
    refuse(zip_archive([]), "empty")
    for order in (b"middle", b"little\n", b""):
        refuse(zip_archive([payload, ("m/byteorder", order)]), "byte order|size limit")


def test_refuses_a_damaged_archive(refuse, read):
    data = valid()
    read(data)
    refuse(b"", "no ZIP archive")
    refuse(b"PK\5\6\0\0", "no ZIP archive")
    refuse(data + b"\0", "no ZIP archive")
    refuse(b"\0" * 64 + data, "not where its end record says")
    refuse(data[:-60], "no ZIP archive")
    refuse(data[:200] + data[300:], "not where its end record says")
    # The wide end record is the one that zipfile believes. Entry 7 is the count of members.
    refuse(patched(data, len(data) - 98 + 32, b"\xff"), "end records of the archive differ")
    refuse(data[-42:], "end of the archive is damaged")
    start = data.index(np.arange(6, dtype="<f4").tobytes())
    refuse(patched(data, start, b"\xff"), "Bad CRC-32")
    entry = data.index(b"PK\1\2")
    refuse(patched(data, entry + 8, b"\x09"), "Encrypted")
    refuse(patched(data, entry + 42, b"\xff\xff\xff\x0f"), "outside of the file")
    assert data[entry + 46 : entry + 60] == b"model/data.pkl"
    second = data.index(b"PK\1\2", entry + 4)
    offset = struct.unpack("<I", data[second + 42 : second + 46])[0]
    # The first member now claims to reach into the second one.
    longer = struct.pack("<II", offset, offset)
    refuse(patched(data, entry + 20, longer), "Overlapped entries")
    everything = struct.pack("<II", len(data), len(data))
    refuse(patched(data, entry + 20, everything), "members of the archive overlap")


def test_refuses_other_kinds_of_files(refuse, tmp_path):
    compiled = [(f"m/{name}", b"") for name in ("data.pkl", "code/__torch__.py", "constants.pkl")]
    refuse(zip_archive(compiled), "compiled TorchScript archive. Use the original model")
    refuse(pickle.dumps([1], 2), "no ZIP archive")
    # The versions are an attribute of the dictionary, as in the AceFF-2.0 file.
    versions = {"_metadata": Call("collections.OrderedDict", (), {"": {"version": 1}})}
    for state in (None, versions):
        weights = Call("collections.OrderedDict", (), {"linear.weight": tensor()}, state)
        data = stream_archive(pickle_stream({"model": weights}), {"0": bytes(24)})
        refuse(data, "holds a dictionary")
    settings = {"model": "tensornet2", "embedding_dimension": 4, "num_layers": 1}
    aceff = {"hyper_parameters": settings, "epoch": 3, "state_dict": weights}
    refuse(stream_archive(pickle_stream(aceff), {"0": bytes(24)}), "holds a dictionary")
    aceff["hyper_parameters"] = New("lightning_fabric.utilities.data.AttributeDict", (), settings)
    refuse(stream_archive(pickle_stream(aceff), {"0": bytes(24)}), "names 'lightning_fabric")
    with pytest.raises(ModuleArchiveError, match="no regular file"):
        read_module_archive(tmp_path)
    with pytest.raises(FileNotFoundError):
        read_module_archive(tmp_path / "missing.model")
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    with pytest.raises(ModuleArchiveError, match="no regular file"):
        read_module_archive(pipe)


# Origin


def test_the_expected_size_and_digest_come_first(read, refuse, monkeypatch):
    data = valid()
    digest = hashlib.sha256(data).hexdigest()
    assert read(data, expected_sha256=digest.upper(), expected_byte_size=len(data)).sha256 == digest
    hostile = stream_archive(b"\x80\x02cos\nsystem\n.")
    refuse(hostile, "names 'os.system'", expected_sha256=hashlib.sha256(hostile).hexdigest())

    def parse(*arguments):
        raise AssertionError("the content was parsed")

    monkeypatch.setattr(_module_archive, "_check_directory", parse)
    refuse(data, "byte size mismatch", expected_byte_size=len(data) + 1)
    refuse(data, "SHA-256 mismatch", expected_sha256="0" * 64)


def test_known_releases_have_a_size_and_a_digest():
    assert {"mace-mh-0.model", "mace-mh-1.model"} <= set(KNOWN_RELEASES)
    for size, digest in KNOWN_RELEASES.values():
        assert 0 < size < _module_archive._MAX_FILE_BYTES
        assert len(bytes.fromhex(digest)) == 32 and digest == digest.lower()


# Random damage


def small():
    tree = Tree(code_bytes=40)
    children = {"linear": tree.linear("2x0e+1x1o", "2x0e+1x1o"), "gate": tree.gate(2)}
    children |= {"product": tree.contraction(1, 1, 1)}
    return module("mace.modules.models.MACE", {"heads": ("a", "b")}, children=children)


def outcome(path, data):
    path.write_bytes(data)
    try:
        read_module_archive(path)
    except ModuleArchiveError:
        return "refused"
    return "read"


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("target", ["archive", "stream"])
def test_random_damage_is_read_or_refused(tmp_path, target, seed):
    """Every damaged file gives a record or the documented error. Any other error fails."""
    chance = random.Random(seed)
    root = small()
    data = module_archive(root)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        payload = archive.read("model/data.pkl")
        names = [name for name in archive.namelist() if name.startswith("model/data/")]
        blocks = {name.rpartition("/")[2]: archive.read(name) for name in names}
    path = tmp_path / "damaged.model"
    assert outcome(path, stream_archive(payload, blocks)) == "read"
    counts = {"read": 0, "refused": 0}
    tracemalloc.start()
    try:
        for _ in range(150):
            changed = bytearray(data if target == "archive" else payload)
            for _ in range(chance.choice((1, 1, 2, 8))):
                changed[chance.randrange(len(changed))] ^= 1 << chance.randrange(8)
            if target == "stream":
                # A correct checksum lets the damage reach the interpreter.
                changed = stream_archive(bytes(changed), blocks)
            counts[outcome(path, bytes(changed))] += 1
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert counts["refused"] > 20
    assert peak < 32 * 2**20
