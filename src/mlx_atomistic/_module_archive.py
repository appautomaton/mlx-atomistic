"""Reader of complete network modules that PyTorch has stored, as plain records.

``torch.save(model)`` writes a ZIP archive. It holds a pickle stream that describes the module and
one member of raw numbers for each storage. A normal unpickler imports and calls what the stream
names, so the file would choose what runs. This reader works in two steps instead:

1. `_Interpreter` follows the opcodes and records what they ask for. A class or function stays a
   name. A call or a new object becomes an `_Object` with that name, its arguments and its state.
2. `_Builder` turns the few forms that a stored MACE consists of into a `ModuleRecord`. It refuses
   everything else.

Neither step imports a module or calls anything that the file names. The file is only read. A name
that is not in the lists below is refused as soon as it appears.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import sys
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._module_record import ModuleFile, ModuleRecord, Named, Skipped
from mlx_atomistic.mlip_weights import (
    _STORAGE_KEY_RE,
    _STORAGE_TOKENS,
    _read_bounded_zip_entry,
    _validate_and_hash_open_file,
    _zip_members,
)

# Size and SHA-256 of published files by their name. A digest proves the origin of a file and
# relaxes no check of the reader. A file without an entry is no error. The digest of MACE-MH-1 is
# the one that the GitHub release ``mace_mh_1`` of ACEsuit/mace-foundations stated on 31 December
# 2026. The others are quoted from ``tests/golden/foundation_artifacts.py`` of mace-torch at commit
# 79e484ac, and GitHub states the same one for MACE-MH-0. All sizes are those that GitHub states.
KNOWN_RELEASES: Mapping[str, tuple[int, str]] = MappingProxyType(
    {
        "mace-mh-1.model": (
            59_208_139,
            "a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47",
        ),
        "mace-mh-0.model": (
            39_921_174,
            "d62ff8f293664e6556cfa49364b28ee72a70cf1e6150f3c111a578397fed609d",
        ),
        "mace-mpa-0-medium.model": (
            79_462_305,
            "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638",
        ),
        "2023-12-10-mace-128-L0_energy_epoch-249.model": (
            32_581_838,
            "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736",
        ),
        "MACE-OFF23_small.model": (
            7_347_350,
            "165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f",
        ),
    }
)
# Atomic numbers that `MACEForceTerm` accepts for a head of a published file, by SHA-256 and head.
# This is a policy for MACE-MH-1: the elements for which the head has a reference energy in the
# file, where the others have zero. It proves nothing about the training data, and zero can be a
# valid reference in other models. A head without an entry keeps all elements of its model. The
# other four heads of this file have all 89 reference energies. MACE-MH-0 and the other files above
# have not been examined.
RELEASE_ELEMENTS: Mapping[tuple[str, str], frozenset[int]] = MappingProxyType(
    {
        (KNOWN_RELEASES["mace-mh-1.model"][1], "spice_wB97M"): frozenset(
            {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}
        ),
        (KNOWN_RELEASES["mace-mh-1.model"][1], "omol"): frozenset(range(1, 84)) - {10},
    }
)

# A generated tree with the settings of MACE-MH-1 has 28 MB of tensors in single precision, 165
# members, 24,338 opcodes, 6,251 remembered values and a depth of 27. It expands to 13,268 values,
# 118 modules and 159 tensors. `_zip_members` adds limits of 1024 members and 256 MiB for each.
_MAX_FILE_BYTES = 512 * 1024**2
_MAX_DIRECTORY_BYTES = 1024**2
_MAX_PICKLE_BYTES = 32 * 1024**2
_MAX_OPCODES = 500_000
_MAX_MEMO = 250_000
_MAX_TEXT_BYTES = 16 * 1024**2
_MAX_NAME_BYTES = 256
_MAX_MESSAGE_LENGTH = 500
_MAX_INTEGER_BYTES = 8
_MAX_DEPTH = 100
# Values, modules, tensors and bytes count once for every place where they appear. A stream can
# refer to one object many times, and whoever walks through the result meets it as often.
_MAX_VALUES = 2_000_000
_MAX_MODULES = 4096
_MAX_TENSORS = 4096
_MAX_TENSOR_BYTES = 512 * 1024**2
_MAX_RANK = 16

_END_RECORD = struct.Struct("<4s4H2LH")
_WIDE_END_RECORD = struct.Struct("<4sQ2H2L4Q")
_WIDE_LOCATOR_BYTES = 20

# Module classes. Each one was read in the source text of mace-torch 0.3.0, 0.3.14 or 0.3.18, of
# e3nn 0.4.4, which all these versions require, or of PyTorch 2.5.1. The comments give the reason.
_MODULES = frozenset(
    {
        # The two models for energy and forces, and the blocks that their constructors create.
        "mace.modules.models.MACE",
        "mace.modules.models.ScaleShiftMACE",
        "mace.modules.blocks.AtomicEnergiesBlock",
        "mace.modules.blocks.EquivariantProductBasisBlock",
        "mace.modules.blocks.LinearNodeEmbeddingBlock",
        "mace.modules.blocks.LinearReadoutBlock",
        "mace.modules.blocks.NonLinearReadoutBlock",
        "mace.modules.blocks.RadialEmbeddingBlock",
        "mace.modules.blocks.RealAgnosticAttResidualInteractionBlock",
        "mace.modules.blocks.RealAgnosticInteractionBlock",
        "mace.modules.blocks.RealAgnosticResidualInteractionBlock",
        "mace.modules.blocks.ScaleShiftBlock",
        "mace.modules.irreps_tools.reshape_irreps",
        "mace.modules.radial.BesselBasis",
        "mace.modules.radial.GaussianBasis",
        "mace.modules.radial.PolynomialCutoff",
        "mace.modules.symmetric_contraction.Contraction",
        "mace.modules.symmetric_contraction.SymmetricContraction",
        # Not in 0.3.0, but in 0.3.14.
        "mace.modules.blocks.NonLinearBiasReadoutBlock",
        "mace.modules.blocks.RealAgnosticDensityInteractionBlock",
        "mace.modules.blocks.RealAgnosticDensityResidualInteractionBlock",
        "mace.modules.blocks.RealAgnosticResidualNonLinearInteractionBlock",
        "mace.modules.embeddings.GenericJointEmbedding",
        "mace.modules.radial.AgnesiTransform",
        "mace.modules.radial.ChebychevBasis",
        "mace.modules.radial.RadialMLP",
        "mace.modules.radial.SoftTransform",
        "mace.modules.radial.ZBLBasis",
        # Not in 0.3.14, but in 0.3.18. This gate replaces the one of e3nn.
        "mace.modules.blocks.GeneralNonLinearBiasReadoutBlock",
        "mace.modules.gate.GatedEquivariantBlock",
        # Created by the blocks above. The gate with its parts is the form up to at least 0.3.14.
        "e3nn.math._normalize_activation.normalize2mom",
        "e3nn.nn._activation.Activation",
        "e3nn.nn._extract.Extract",
        "e3nn.nn._fc.FullyConnectedNet",
        "e3nn.nn._fc._Layer",
        "e3nn.nn._gate.Gate",
        "e3nn.nn._gate._Sortcut",
        "e3nn.o3._linear.Linear",
        "e3nn.o3._spherical_harmonics.SphericalHarmonics",
        "e3nn.o3._tensor_product._sub.ElementwiseTensorProduct",
        "e3nn.o3._tensor_product._sub.FullyConnectedTensorProduct",
        "e3nn.o3._tensor_product._tensor_product.TensorProduct",
        "torch.nn.modules.activation.SiLU",
        "torch.nn.modules.container.ModuleDict",
        "torch.nn.modules.container.ModuleList",
        "torch.nn.modules.container.ParameterList",
        "torch.nn.modules.container.Sequential",
        "torch.nn.modules.linear.Linear",
        "torch.nn.modules.normalization.LayerNorm",
        "torch.nn.modules.sparse.Embedding",
    }
)

# Tuples with a name, and the number of their entries for the two kinds of instructions.
_IRREPS = "e3nn.o3._irreps.Irreps"
_IRREPS_TERM = "e3nn.o3._irreps._MulIr"
_IRREP = "e3nn.o3._irreps.Irrep"
_INSTRUCTIONS = {
    "e3nn.o3._linear.Instruction": 4,
    "e3nn.o3._tensor_product._instruction.Instruction": 7,
}
_CLASSES = _MODULES | {_IRREPS, _IRREPS_TERM, _IRREP} | set(_INSTRUCTIONS)

# Functions that the stream may ask to call. The call is recorded and then read as data.
_ORDERED_DICT = "collections.OrderedDict"
_SET = "__builtin__.set"
# Protocol 2 has no opcode for bytes, so the pickler of Python stores a call that encodes a text.
_BYTES = "_codecs.encode"
_EMPTY_BYTES = "__builtin__.bytes"
_TENSOR = "torch._utils._rebuild_tensor_v2"
_PARAMETER = "torch._utils._rebuild_parameter"
_GRAPH_MODULE = "torch.fx.graph_module.reduce_graph_module"
_CALLS = frozenset({_ORDERED_DICT, _SET, _BYTES, _EMPTY_BYTES, _TENSOR, _PARAMETER, _GRAPH_MODULE})

# ``CodeGenMixin.__getstate__`` of e3nn stores compiled code here, as bytes for each name.
_CODE = "__codegen__"

# Functions that a module keeps as a setting. Both are defined in ``torch/nn/functional.py``.
_FUNCTIONS = frozenset({"torch.nn.functional.sigmoid", "torch.nn.functional.silu"})
# A graph module names the class that traced it. It is part of what the reader skips.
_TRACER = "torch.fx._symbolic_trace.Tracer"

# NumPy has no type for the numbers of BFloat16Storage. UntypedStorage goes with other calls.
_STORAGES = {
    f"torch.{token.name}": np.dtype(token.dtype_code)
    for token in _STORAGE_TOKENS.values()
    if token.kind not in {"bfloat16", "untyped"}
}
_BFLOAT16 = "torch.BFloat16Storage"

_NO_MODEL = "it holds a dictionary, such as a checkpoint with a state_dict, and no complete model"

_NAMES = _CLASSES | _CALLS | _FUNCTIONS | {_TRACER, _BFLOAT16} | set(_STORAGES)

# State of ``torch.nn.Module`` that says nothing about the network, from ``Module.__init__`` of
# PyTorch 1.13.1 and 2.5.1. Older versions lack some entries. A hook changes what a module
# computes, so the entries for hooks have to be empty.
_HOOKS = (
    "_backward_hooks",
    "_backward_pre_hooks",
    "_forward_hooks",
    "_forward_hooks_always_called",
    "_forward_hooks_with_kwargs",
    "_forward_pre_hooks",
    "_forward_pre_hooks_with_kwargs",
    "_load_state_dict_post_hooks",
    "_load_state_dict_pre_hooks",
    "_state_dict_hooks",
    "_state_dict_pre_hooks",
)


class ModuleArchiveError(ValueError):
    """A file is damaged, is no stored module, or has a form that the reader does not know."""


@dataclass(frozen=True, eq=False, slots=True)
class _Storage:
    """One block of numbers in the archive."""

    dtype: np.dtype
    key: str
    length: int


@dataclass(eq=False, slots=True)
class _Pairs:
    """A dictionary of the stream as a flat list of keys and values.

    A real dictionary would hash keys that the file has chosen and hide keys that occur twice.
    """

    items: list[Any] = field(default_factory=list)


@dataclass(eq=False, slots=True)
class _Object:
    """A call or a new object that the stream asks for. It is only recorded."""

    name: str
    arguments: tuple[Any, ...]
    state: _Pairs | None = None


def read_module_archive(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_byte_size: int | None = None,
) -> ModuleFile:
    """Read a complete stored module without running anything that the file names.

    The size and digest are checked before the content is parsed. They prove the origin of the file
    and relax no other check. Tensors of the result are read-only and share memory where the file
    shares a storage. A graph module and the bytes of compiled code become `Skipped` records. The
    graph modules are in ``attributes`` under the name that they have as a child in the file. So
    are parameters, buffers and children that are declared and empty, with the value ``None``.
    No setting is required, because older files lack some, and none is added.

    Args:
        path: File that ``torch.save(model)`` has written. It is only read.
        expected_sha256: SHA-256 hex digest that the file must have. `KNOWN_RELEASES` has those of
            some published files.
        expected_byte_size: Exact size that the file must have.

    Returns:
        The tree of modules with the size and digest of the file.

    Raises:
        ModuleArchiveError: If the file differs from the expected one, is damaged, exceeds a limit,
            or holds anything that is no known part of a stored MACE.
        OSError: If the file cannot be opened or read.
        MemoryError: If the shared compute budget has no room for the tensors.
    """
    source = Path(path)
    try:
        # Opening a pipe would wait for a writer, so this check comes first.
        if source.exists() and not source.is_file():
            raise ValueError("it is no regular file")
        with source.open("rb") as handle:
            return _read(handle, source, expected_sha256, expected_byte_size)
    except (ValueError, EOFError, NotImplementedError, zipfile.BadZipFile) as error:
        # Names from the file can be part of the message.
        message = f"Cannot read {source.name}: {error}"[:_MAX_MESSAGE_LENGTH]
        raise ModuleArchiveError(message) from error


def _read(
    handle: BinaryIO, source: Path, expected_sha256: str | None, expected_byte_size: int | None
) -> ModuleFile:
    file_size = os.fstat(handle.fileno()).st_size
    if file_size > _MAX_FILE_BYTES:
        raise ValueError(f"its {file_size} bytes exceed the limit of {_MAX_FILE_BYTES}")
    file_size, digest = _validate_and_hash_open_file(
        handle,
        expected_sha256=expected_sha256,
        expected_byte_size=expected_byte_size,
        source_path=source,
    )
    _check_directory(handle, file_size)
    with zipfile.ZipFile(handle) as archive:
        members, folder = _zip_members(archive.infolist())
        # TorchScript has this file and uses the same suffix. PyTorch tells the two apart by it.
        if f"{folder}/constants.pkl" in members:
            raise ValueError(
                "it is a compiled TorchScript archive. Use the original model that was saved "
                "beside it, usually without _compiled in its name"
            )
        # PyTorch stores the members of a model without compression, so nothing can expand.
        for name, info in members.items():
            if info.compress_type != zipfile.ZIP_STORED or info.compress_size != info.file_size:
                raise ValueError(f"the member {name!r} is compressed")
            if info.header_offset + info.file_size > file_size:
                raise ValueError(f"the member {name!r} is outside of the file")
        if sum(info.file_size for info in members.values()) > file_size:
            raise ValueError("members of the archive overlap")
        if f"{folder}/data.pkl" not in members:
            raise ValueError("the archive has no data.pkl")
        payload = _read_bounded_zip_entry(archive, members[f"{folder}/data.pkl"], _MAX_PICKLE_BYTES)
        # Files from before PyTorch 2.1 have no such member, and PyTorch reads them as little.
        order = members.get(f"{folder}/byteorder")
        byteorder = b"little" if order is None else _read_bounded_zip_entry(archive, order, 6)
        if byteorder not in {b"little", b"big"}:
            raise ValueError(f"the byte order {byteorder!r} is unknown")

        interpreter = _Interpreter(payload)
        stored = interpreter.run()
        if isinstance(stored, _Pairs):
            raise ValueError(_NO_MODEL)
        _measure(stored, 0, {})
        blocks = _read_storages(
            archive, members, folder, interpreter.storages, byteorder.decode() != sys.byteorder
        )
    builder = _Builder(blocks)
    root = builder.module(stored, "")
    if unused := set(blocks) - builder.used:
        raise ValueError(f"{len(unused)} storages belong to no parameter or buffer")
    _check_size(root)
    return ModuleFile(root=root, byte_size=file_size, sha256=digest)


def _check_directory(handle: BinaryIO, file_size: int) -> None:
    """Bound the member list of a ZIP archive before `zipfile` loads it.

    The archive has to fill the file. PyTorch writes two end records. `zipfile` believes the wide
    one, so both must agree.
    """
    wide_size = _WIDE_END_RECORD.size + _WIDE_LOCATOR_BYTES
    length = min(file_size, wide_size + _END_RECORD.size)
    handle.seek(file_size - length)
    tail = handle.read(length)
    handle.seek(0)
    complete = length >= _END_RECORD.size and tail[-_END_RECORD.size :][:4] == b"PK\5\6"
    if not complete or tail[-2:] != b"\0\0":
        raise ValueError("it is no ZIP archive, or data follow the archive")
    *_, disk_count, count, size, offset, _ = _END_RECORD.unpack(tail[-_END_RECORD.size :])
    end = file_size - _END_RECORD.size
    locator = tail[-_END_RECORD.size - _WIDE_LOCATOR_BYTES :][:4]
    if locator == b"PK\6\7":
        end -= wide_size
        if length < wide_size + _END_RECORD.size:
            raise ValueError("the end of the archive is damaged")
        signature, *_, a, b, c, d = _WIDE_END_RECORD.unpack(tail[: _WIDE_END_RECORD.size])
        if signature != b"PK\6\6" or (a, b, c, d) != (disk_count, count, size, offset):
            raise ValueError("the two end records of the archive differ")
    if size > _MAX_DIRECTORY_BYTES:
        raise ValueError(f"the member list has {size} bytes, above {_MAX_DIRECTORY_BYTES}")
    if offset + size != end:
        raise ValueError("the member list of the archive is not where its end record says")


def _read_storages(
    archive: zipfile.ZipFile,
    members: Mapping[str, zipfile.ZipInfo],
    folder: str,
    storages: Mapping[str, _Storage],
    swap: bool,
) -> dict[str, bytes]:
    """Read every storage once, after all sizes agree with the archive."""
    present = {name for name in members if name.startswith(f"{folder}/data/")}
    if present != {f"{folder}/data/{key}" for key in storages}:
        raise ValueError("the storages in the archive are not those that the model names")
    sizes = {}
    for key, storage in storages.items():
        sizes[key] = storage.length * storage.dtype.itemsize
        found = members[f"{folder}/data/{key}"].file_size
        if found != sizes[key]:
            raise ValueError(f"storage {key} has {found} bytes and should have {sizes[key]}")
    # Two copies of the largest storage exist while its byte order changes.
    _admission.admit(additional_bytes=sum(sizes.values()) + max(sizes.values(), default=0))
    blocks = {}
    for key, storage in storages.items():
        data = _read_bounded_zip_entry(archive, members[f"{folder}/data/{key}"], sizes[key])
        if storage.dtype == np.bool_ and data.strip(b"\0\1"):
            raise ValueError(f"storage {key} has truth values other than 0 and 1")
        if swap and storage.dtype.itemsize > 1:
            data = np.frombuffer(data, storage.dtype).byteswap().tobytes()
        blocks[key] = data
    return blocks


class _Interpreter:
    """Follow a pickle stream of protocol 2 and record what it asks for.

    It knows the opcodes that the pickler of Python writes with this protocol, which is the one of
    ``torch.save``. It keeps the storages that the stream refers to in ``storages``.
    """

    def __init__(self, payload: bytes) -> None:
        self.storages: dict[str, _Storage] = {}
        self._payload = payload
        self._position = 0
        self._stack: list[Any] = []
        self._outer: list[list[Any]] = []
        self._memo: dict[int, Any] = {}

    def run(self) -> Any:
        """Return the record of the stored object."""
        if self._take(2) != b"\x80\x02":
            raise ValueError("the pickle stream does not have protocol 2")
        for _ in range(_MAX_OPCODES):
            code = self._take(1)
            if code == b".":
                break
            self._step(code)
        else:
            raise ValueError(f"the pickle stream has more than {_MAX_OPCODES} opcodes")
        if self._position != len(self._payload):
            raise ValueError("data follow the end of the pickle stream")
        result = self._pop()
        if self._stack or self._outer:
            raise ValueError("the pickle stream leaves unused values")
        return result

    def _step(self, code: bytes) -> None:
        push = self._stack.append
        match code:
            case b"q":
                self._remember(self._take(1)[0])
            case b"r":
                self._remember(self._number(4))
            case b"h":
                push(self._recall(self._take(1)[0]))
            case b"j":
                push(self._recall(self._number(4)))
            case b"X":
                push(self._text())
            case b"K":
                push(self._take(1)[0])
            case b"M":
                push(self._number(2))
            case b"J":
                push(int.from_bytes(self._take(4), "little", signed=True))
            case b"\x8a":
                size = self._take(1)[0]
                if size > _MAX_INTEGER_BYTES:
                    raise ValueError(f"an integer has {size} bytes, above {_MAX_INTEGER_BYTES}")
                push(int.from_bytes(self._take(size), "little", signed=True))
            case b"G":
                push(struct.unpack(">d", self._take(8))[0])
            case b"N":
                push(None)
            case b"\x88":
                push(True)
            case b"\x89":
                push(False)
            case b"(":
                self._outer.append(self._stack)
                self._stack = []
            case b")":
                push(())
            case b"t":
                items = self._pop_to_mark()
                self._stack.append(tuple(items))
            case b"\x85" | b"\x86" | b"\x87":
                items = [self._pop() for _ in range(code[0] - 0x84)]
                push(tuple(reversed(items)))
            case b"]":
                push([])
            case b"a":
                item = self._pop()
                self._top(list).append(item)
            case b"e":
                items = self._pop_to_mark()
                self._top(list).extend(items)
            case b"}":
                push(_Pairs())
            case b"s":
                value, key = self._pop(), self._pop()
                self._top(_Pairs).items.extend((key, value))
            case b"u":
                items = self._pop_to_mark()
                if len(items) % 2:
                    raise ValueError("a dictionary has a key without a value")
                self._top(_Pairs).items.extend(items)
            case b"c":
                push(self._name())
            case b"\x81":
                arguments, name = self._pop(), self._pop()
                push(self._object(name, arguments, _CLASSES))
            case b"R":
                arguments, name = self._pop(), self._pop()
                made = self._object(name, arguments, _CALLS)
                # Later opcodes fill an ordered dictionary like a plain one.
                push(_Pairs() if made.name == _ORDERED_DICT and not made.arguments else made)
            case b"b":
                state = self._pop()
                # The result of Module.state_dict() has versions as an attribute. No module has it.
                if self._stack and type(self._stack[-1]) is _Pairs:
                    raise ValueError(_NO_MODEL)
                target = self._top(_Object)
                if type(state) is not _Pairs or target.state is not None:
                    raise ValueError(f"the state of {target.name} is no single dictionary")
                if target.name not in _CLASSES:
                    raise ValueError(f"the stream sets the state of {target.name}")
                target.state = state
            case b"Q":
                push(self._storage(self._pop()))
            case _:
                raise ValueError(
                    f"the pickle opcode {code!r} at byte {self._position - 1} is not allowed"
                )

    def _take(self, count: int) -> bytes:
        end = self._position + count
        if end > len(self._payload):
            raise ValueError("the pickle stream is truncated")
        data = self._payload[self._position : end]
        self._position = end
        return data

    def _number(self, count: int) -> int:
        return int.from_bytes(self._take(count), "little")

    def _text(self) -> str:
        size = self._number(4)
        if size > _MAX_TEXT_BYTES:
            raise ValueError(f"a text has {size} bytes, above the limit of {_MAX_TEXT_BYTES}")
        return self._take(size).decode("utf-8")

    def _pop(self) -> Any:
        if not self._stack:
            raise ValueError("the pickle stream takes a value that is not there")
        return self._stack.pop()

    def _pop_to_mark(self) -> list[Any]:
        if not self._outer:
            raise ValueError("the pickle stream closes a group that it did not open")
        items, self._stack = self._stack, self._outer.pop()
        return items

    def _top(self, kind: type) -> Any:
        if not self._stack or type(self._stack[-1]) is not kind:
            raise ValueError("the pickle stream changes a value of the wrong type")
        return self._stack[-1]

    def _remember(self, index: int) -> None:
        if not self._stack:
            raise ValueError("the pickle stream remembers a value that is not there")
        self._memo[index] = self._stack[-1]
        if len(self._memo) > _MAX_MEMO:
            raise ValueError(f"the pickle stream remembers more than {_MAX_MEMO} values")

    def _recall(self, index: int) -> Any:
        if index not in self._memo:
            raise ValueError("the pickle stream refers to a value that it did not define")
        return self._memo[index]

    def _name(self) -> Named:
        parts = []
        for _ in range(2):
            end = self._payload.find(b"\n", self._position, self._position + _MAX_NAME_BYTES)
            if end < 0:
                raise ValueError("a name in the pickle stream is truncated or too long")
            parts.append(self._take(end - self._position).decode("utf-8"))
            self._position += 1
        name = ".".join(parts)
        if name not in _NAMES or "." in parts[1]:
            raise ValueError(f"it names {name!r}, which is no known part of a stored MACE")
        return Named(name)

    def _object(self, function: Any, arguments: Any, allowed: frozenset[str]) -> _Object:
        if type(function) is not Named or type(arguments) is not tuple:
            raise ValueError("the pickle stream calls something that is no name")
        if function.name not in allowed:
            raise ValueError(f"the pickle stream uses {function.name} in the wrong way")
        return _Object(function.name, arguments)

    def _storage(self, reference: Any) -> _Storage:
        if type(reference) is not tuple or len(reference) != 5 or reference[0] != "storage":
            raise ValueError("a persistent id does not describe a storage")
        _, kind, key, location, length = reference
        if type(kind) is Named and kind.name == _BFLOAT16:
            raise ValueError("it has bfloat16 numbers, which NumPy cannot represent")
        if type(kind) is not Named or kind.name not in _STORAGES:
            raise ValueError("a persistent id has no known type of storage")
        if type(key) is not str or len(key) > _MAX_NAME_BYTES or not _STORAGE_KEY_RE.fullmatch(key):
            raise ValueError("a persistent id has a wrong key")
        if type(location) is not str:
            raise ValueError("a persistent id has a wrong location")
        if type(length) is not int or length < 0:
            raise ValueError("a persistent id has a wrong length")
        new = _Storage(_STORAGES[kind.name], key, length)
        known = self.storages.setdefault(key, new)
        if (known.dtype, known.length) != (new.dtype, new.length):
            raise ValueError(f"storage {key} has two types or two lengths")
        return known


def _parts(value: Any) -> tuple[Any, ...] | list[Any]:
    match value:
        case tuple() | list():
            return value
        case _Pairs():
            return value.items
        case _Object():
            return (value.arguments, value.state)
        case _:
            return ()


def _measure(value: Any, depth: int, known: dict[int, tuple[int, int] | None]) -> tuple[int, int]:
    """Return the depth and the number of values below a record, counted once for each reference.

    The limits stop a small stream whose nested references would expand without bound. They also
    keep the recursion of `_Builder` finite, because no record contains itself.
    """
    parts = _parts(value)
    if not parts:
        return 0, 1
    if id(value) in known:
        measured = known[id(value)]
        if measured is None:
            raise ValueError("a value in the pickle stream contains itself")
    else:
        if depth >= _MAX_DEPTH:
            raise ValueError(f"values are nested more than {_MAX_DEPTH} deep")
        known[id(value)] = None
        height, count = 0, 1
        for part in parts:
            below = _measure(part, depth + 1, known)
            height, count = max(height, below[0]), count + below[1]
            if count > _MAX_VALUES:
                raise ValueError(f"it expands to more than {_MAX_VALUES} values")
        measured = known[id(value)] = (height + 1, count)
    if depth + measured[0] > _MAX_DEPTH:
        raise ValueError(f"values are nested more than {_MAX_DEPTH} deep")
    return measured


def _entries(pairs: Any, path: str) -> Iterator[tuple[str, Any]]:
    """Yield the entries of a dictionary whose keys must be different texts."""
    if type(pairs) is not _Pairs:
        raise ValueError(f"{path} is no dictionary")
    seen = set()
    for key, value in zip(pairs.items[::2], pairs.items[1::2], strict=True):
        if type(key) is not str or len(key) > _MAX_NAME_BYTES or key in seen:
            raise ValueError(f"{path} has a key that is no text, too long or not unique")
        seen.add(key)
        yield key, value


def _is_whole(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_empty(value: Any) -> bool:
    return type(value) is _Pairs and not value.items


class _Builder:
    """Turn the records of a stream into modules, settings and tensors.

    Every object is converted once. The keys of ``used`` are the storages that a tensor needed.
    """

    def __init__(self, blocks: Mapping[str, bytes]) -> None:
        self.used: set[str] = set()
        self._blocks = blocks
        self._made: dict[int, Any] = {}
        self._skipped_bytes = 0

    def module(self, stored: Any, path: str) -> ModuleRecord:
        """Return the record of one module and of all modules below it."""
        if type(stored) is not _Object or stored.name not in _MODULES:
            raise ValueError(f"{path or 'the root'} is no known module")
        if id(stored) in self._made:
            return self._made[id(stored)]
        if stored.arguments or stored.state is None:
            raise ValueError(f"{path or 'the root'} is not stored like a module")
        prefix = f"{path}." if path else ""
        state = dict(_entries(stored.state, path or "the root"))
        attributes: dict[str, Any] = {}
        tensors: dict[str, np.ndarray] = {}
        children: dict[str, ModuleRecord] = {}
        names: list[str] = []
        for group in ("_parameters", "_buffers", "_modules"):
            for name, item in _entries(state.pop(group, None), prefix + group):
                if not name or "." in name:
                    raise ValueError(f"{prefix}{name} is no valid name")
                names.append(name)
                if item is None:
                    attributes[name] = None
                elif group != "_modules":
                    tensors[name] = self._tensor(item, prefix + name)
                elif type(item) is _Object and item.name == _GRAPH_MODULE:
                    attributes[name] = self._graph_module(item, prefix + name)
                else:
                    children[name] = self.module(item, prefix + name)
        self._check_bookkeeping(state, prefix)
        names += state
        if len(set(names)) != len(names):
            raise ValueError(f"{path or 'the root'} uses one name for two things")
        for name, item in state.items():
            if name == _CODE:
                attributes[name] = {
                    key: self._skip("TorchScript", _stored_bytes(code, f"{prefix}{name}.{key}"))
                    for key, code in _entries(item, prefix + name)
                }
            else:
                attributes[name] = self._setting(item, prefix + name)
        record = ModuleRecord(
            kind=stored.name,
            attributes=MappingProxyType(attributes),
            tensors=MappingProxyType(tensors),
            children=MappingProxyType(children),
        )
        self._made[id(stored)] = record
        return record

    def _check_bookkeeping(self, state: dict[str, Any], prefix: str) -> None:
        """Remove the entries that PyTorch keeps for itself, after a check of their content."""
        if type(state.pop("training", False)) is not bool:
            raise ValueError(f"{prefix}training is no truth value")
        for name in _HOOKS:
            if name in state and not _is_empty(state.pop(name)):
                raise ValueError(f"{prefix}{name} is not empty")
        if state.pop("_is_full_backward_hook", None) is not None:
            raise ValueError(f"{prefix}_is_full_backward_hook is set")
        buffers = state.pop("_non_persistent_buffers_set", None)
        if buffers is not None:
            match buffers:
                case _Object(name="__builtin__.set", arguments=(list() as entries,)):
                    if all(type(entry) is str for entry in entries):
                        return
            raise ValueError(f"{prefix}_non_persistent_buffers_set is no set of names")

    def _setting(self, stored: Any, path: str) -> Any:
        if stored is None or type(stored) in {bool, int, float, str}:
            return stored
        if type(stored) in {tuple, list}:
            return tuple(self._setting(item, path) for item in stored)
        if type(stored) is _Pairs:
            return {
                key: self._setting(item, f"{path}.{key}") for key, item in _entries(stored, path)
            }
        if type(stored) is Named and stored.name in _FUNCTIONS:
            return stored
        if type(stored) is not _Object:
            raise ValueError(f"{path} is no known setting")
        if id(stored) not in self._made:
            self._made[id(stored)] = self._named_setting(stored, path)
        made = self._made[id(stored)]
        if isinstance(made, ModuleRecord):
            raise ValueError(f"{path} is a module and no setting")
        return made

    def _named_setting(self, stored: _Object, path: str) -> Any:
        if stored.name == _IRREPS:
            terms = _tuple_items(stored, _IRREPS, path)
            return "+".join(_irreps_term(term, path) for term in terms)
        if stored.name == _IRREP:
            return _irrep(stored, path)
        if stored.name in _INSTRUCTIONS:
            if len(stored.arguments) != _INSTRUCTIONS[stored.name] or not _has_no_state(stored):
                raise ValueError(f"{path} has a wrong instruction")
            return tuple(self._setting(item, path) for item in stored.arguments)
        raise ValueError(f"{path} holds {stored.name}, which is no known setting")

    def _graph_module(self, stored: _Object, path: str) -> Skipped:
        """Return the size and digest of the source text of a graph module."""
        if id(stored) in self._made:
            return self._made[id(stored)]
        if len(stored.arguments) != 2:
            raise ValueError(f"{path} is no known graph module")
        body, imports = stored.arguments
        state = dict(_entries(body, path))
        # Tensors or modules in here would get lost.
        if not all(_is_empty(state.get(name)) for name in ("_parameters", "_buffers", "_modules")):
            raise ValueError(f"{path} is a graph module that is not empty")
        if type(state.get("_code")) is not str or type(imports) is not str:
            raise ValueError(f"{path} is a graph module without source text")
        made = self._skip("torch.fx.GraphModule", (imports + state["_code"]).encode())
        self._made[id(stored)] = made
        return made

    def _skip(self, kind: str, data: bytes) -> Skipped:
        # Many objects can refer to one long text, and each of them would be hashed again.
        self._skipped_bytes += len(data)
        if self._skipped_bytes > _MAX_PICKLE_BYTES:
            raise ValueError(f"it has more than {_MAX_PICKLE_BYTES} bytes of compiled code")
        return Skipped(kind=kind, byte_size=len(data), sha256=hashlib.sha256(data).hexdigest())

    def _tensor(self, stored: Any, path: str) -> np.ndarray:
        if type(stored) is _Object and stored.name == _PARAMETER:
            match stored.arguments:
                case (_, bool(), hooks) if _is_empty(hooks):
                    stored = stored.arguments[0]
                case _:
                    raise ValueError(f"{path} is no known parameter")
        if type(stored) is not _Object or stored.name != _TENSOR:
            raise ValueError(f"{path} is no known tensor")
        match stored.arguments:
            # The last entry holds the flags for conjugated and negated numbers.
            case (_Storage() as storage, offset, tuple() as shape, tuple() as steps, bool(), *rest):
                if not 1 <= len(rest) <= 2 or not all(map(_is_empty, rest)):
                    raise ValueError(f"{path} has hooks or flags")
            case _:
                raise ValueError(f"{path} is no known tensor")
        if len(shape) != len(steps) or len(shape) > _MAX_RANK:
            raise ValueError(f"{path} has a wrong number of dimensions")
        if not all(map(_is_whole, (offset, *shape, *steps))):
            raise ValueError(f"{path} has a wrong offset, shape or stride")
        width = storage.dtype.itemsize
        if width * math.prod(max(size, 1) for size in shape) > _MAX_TENSOR_BYTES:
            raise ValueError(f"{path} exceeds the limit of {_MAX_TENSOR_BYTES} bytes")
        last = offset + sum((size - 1) * step for size, step in zip(shape, steps, strict=True))
        if offset > storage.length if 0 in shape else last >= storage.length:
            raise ValueError(f"{path} reaches beyond its storage")
        self.used.add(storage.key)
        if 0 in shape:
            return np.ndarray(shape, storage.dtype, buffer=b"")
        return np.ndarray(
            shape,
            storage.dtype,
            buffer=self._blocks[storage.key],
            offset=offset * width,
            # The step along a dimension of size 1 has no effect and can be any number.
            strides=[
                step * width if size > 1 else 0 for size, step in zip(shape, steps, strict=True)
            ],
        )


def _stored_bytes(stored: Any, path: str) -> bytes:
    match stored:
        case _Object(name="__builtin__.bytes", arguments=()):
            return b""
        case _Object(name="_codecs.encode", arguments=(str() as text, "latin1")):
            return text.encode("latin1")
    raise ValueError(f"{path} has bytes in an unknown form")


def _has_no_state(stored: _Object) -> bool:
    # Python before 3.11 sets an empty state on tuples of a class without slots.
    return stored.state is None or not stored.state.items


def _tuple_items(stored: Any, name: str, path: str) -> tuple[Any, ...]:
    """Return the items of an object whose class derives from ``tuple``."""
    if type(stored) is _Object and stored.name == name and _has_no_state(stored):
        match stored.arguments:
            case (tuple() as items,):
                return items
    raise ValueError(f"{path} has irreducible representations in an unknown form")


def _irreps_term(stored: Any, path: str) -> str:
    match _tuple_items(stored, _IRREPS_TERM, path):
        case (count, irrep) if _is_whole(count):
            return f"{count}x{_irrep(irrep, path)}"
    raise ValueError(f"{path} has a wrong number of irreducible representations")


def _irrep(stored: Any, path: str) -> str:
    match _tuple_items(stored, _IRREP, path):
        case (degree, 1 | -1 as parity) if _is_whole(degree) and type(parity) is int:
            return f"{degree}{'e' if parity == 1 else 'o'}"
    raise ValueError(f"{path} has a wrong degree or parity")


def _check_size(root: ModuleRecord) -> None:
    modules = tensors = size = 0
    for _, module in root.walk():
        modules += 1
        tensors += len(module.tensors)
        size += sum(array.nbytes for array in module.tensors.values())
    for found, limit, what in (
        (modules, _MAX_MODULES, "modules"),
        (tensors, _MAX_TENSORS, "tensors"),
        (size, _MAX_TENSOR_BYTES, "bytes of tensors"),
    ):
        if found > limit:
            raise ValueError(f"it has {found} {what}, above the limit of {limit}")
