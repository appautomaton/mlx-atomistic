"""Write a `ModuleRecord` in the layout of ``torch.save(model)``, without PyTorch.

`module_archive` is the one function for whole models:

    data = module_archive(root)             # as PyTorch 2.5.1 and Python 3.12 write it
    data = module_archive(root, old=True)   # as PyTorch 1.13.1 and Python 3.10 write it

It emits the pickle opcodes and the ZIP members itself. Class names are only texts here. The forms
were read in source text, and no original MACE file was at hand. The layout of the archive and of
the tensors was also compared with an AceFF-2.0 checkpoint that PyTorch has written.

A record does not say everything about a file, so the writer follows the upstream source:

- A text under a name with ``irreps`` becomes `Irreps`, and with ``irrep`` alone an `Irrep`.
- A sequence is a list, apart from the names in ``_TUPLES`` and sequences inside of others.
- A `Skipped` record needs content. `skipped` makes a record whose digest fits the filler text.
  Other content goes into the argument ``code``.
- Tensors that are views of one array share its storage, as in PyTorch.
"""

from __future__ import annotations

import hashlib
import struct
import sys
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mlx_atomistic._module_record import ModuleRecord, Named, Skipped

GRAPH_MODULE = "torch.fx.GraphModule"
IRREPS = "e3nn.o3._irreps."

_IMPORTS = "import torch\n"
_PARAMETERS = {"weight", "bias", "weights_max", "alpha", "beta"}
_TUPLES = {"irreps_outs", "normalized_shape"}
_STORAGES = {
    "float16": "HalfStorage",
    "float32": "FloatStorage",
    "float64": "DoubleStorage",
    "int8": "CharStorage",
    "int16": "ShortStorage",
    "int32": "IntStorage",
    "int64": "LongStorage",
    "uint8": "ByteStorage",
    "bool": "BoolStorage",
}


@dataclass(eq=False)
class Call:
    """A call that the pickler writes with REDUCE, then the entries and state that it adds."""

    name: str
    arguments: tuple
    entries: Mapping | None = None
    state: Mapping | None = None


@dataclass(eq=False)
class New:
    """An object that the pickler writes with NEWOBJ, and with BUILD if it has a state."""

    name: str
    arguments: tuple = ()
    state: Mapping | None = None


@dataclass(eq=False)
class Storage:
    """A storage that the pickler writes as a persistent id."""

    kind: str
    key: str
    length: int


def module_archive(
    root: ModuleRecord,
    *,
    old: bool = False,
    byteorder: str = "little",
    folder: str = "model",
    code: Iterable[bytes] = (),
) -> bytes:
    """Return the bytes of a file that holds the whole module.

    Args:
        root: Module to write. A module or array that occurs twice is stored once.
        old: Use the older form. It has ordered dictionaries, fewer hooks, an empty state after
            each tuple with a class, and no member for the byte order.
        byteorder: Byte order of the tensors, ``"little"`` or ``"big"``.
        folder: Name of the folder in the archive. PyTorch takes the stem of the file name.
        code: Content of the `Skipped` records that do not come from `skipped`. The digest in a
            record selects its content.
    """
    if old and byteorder != "little":
        raise ValueError("the older form does not record its byte order")
    forms = _Forms(old, {hashlib.sha256(content).hexdigest(): content for content in code})
    payload = pickle_stream(forms.module(root))
    swap = byteorder != sys.byteorder
    storages = {
        key: (array.byteswap() if swap else array).tobytes() for key, array in forms.arrays.items()
    }
    return stream_archive(payload, storages, byteorder=None if old else byteorder, folder=folder)


def skipped(kind: str, byte_size: int) -> Skipped:
    """Return a record of code with the digest of the filler text that the writer stores for it.

    Args:
        kind: ``"TorchScript"`` for compiled code or ``"torch.fx.GraphModule"`` for source text.
        byte_size: Number of bytes.
    """
    return Skipped(kind, byte_size, hashlib.sha256(_filler(kind, byte_size)).hexdigest())


def _filler(kind: str, size: int) -> bytes:
    if kind == GRAPH_MODULE:
        code = "\n\ndef forward(self, x, y):\n    return torch.einsum('bc,bc->b', x, y)\n"
        return (_IMPORTS + code).encode().ljust(size, b"#")[:size]
    # Compiled code is a ZIP archive itself and has every value of a byte.
    return (b"PK\3\4" + bytes(range(256)) * (size // 256 + 1))[:size]


def stream_archive(
    payload: bytes,
    storages: Mapping[str, bytes] | None = None,
    *,
    byteorder: str | None = "little",
    folder: str = "model",
) -> bytes:
    """Return an archive with a given pickle stream and storages.

    The members and their order are those of ``_save`` in ``torch/serialization.py`` and
    ``writeEndOfFile`` in ``caffe2/serialize/inline_container.cc``. The two members that start with
    a dot come from the AceFF-2.0 file. Without a byte order the archive has the older members.
    """
    members = [("data.pkl", payload)]
    if byteorder is not None:
        members += [(".format_version", b"1"), (".storage_alignment", b"64")]
        members += [("byteorder", byteorder.encode())]
    members += [(f"data/{key}", data) for key, data in sorted((storages or {}).items())]
    members += [("version", b"3\n")]
    if byteorder is not None:
        members += [(".data/serialization_id", b"0" * 40)]
    return zip_archive((f"{folder}/{name}", data) for name, data in members)


class _Sink:
    """A target that cannot seek, so that `zipfile` writes sizes after the data like PyTorch."""

    def __init__(self) -> None:
        self.data = bytearray()

    def write(self, data: bytes) -> int:
        self.data += data
        return len(data)

    def flush(self) -> None:
        pass


def zip_archive(members: Iterable[tuple[str, bytes]], *, compression: int = 0) -> bytes:
    """Return a ZIP archive with the layout of ``PyTorchStreamWriter``.

    ``writeRecord`` stores members without compression and pads the header so that the data start
    at a multiple of 64 bytes. ``mz_zip_writer_finalize_archive`` writes a wide end record too.
    """
    sink = _Sink()
    with zipfile.ZipFile(sink, "w") as archive:
        for name, data in members:
            info = zipfile.ZipInfo(name)
            info.compress_type = compression
            padding = -(len(sink.data) + 30 + len(name.encode()) + 4) % 64
            info.extra = b"FB" + struct.pack("<H", padding) + b"Z" * padding
            archive.writestr(info, data)
            # The padding is only in front of the data, not in the list of members.
            info.extra = b""
    data = bytes(sink.data)
    *_, count, size, offset, _ = struct.unpack("<4s4H2LH", data[-22:])
    wide = struct.pack("<4sQ2H2L4Q", b"PK\6\6", 44, 45, 45, 0, 0, count, count, size, offset)
    locator = struct.pack("<4sLQL", b"PK\6\7", 0, len(data) - 22, 1)
    return data[:-22] + wide + locator + data[-22:]


class _Forms:
    """Build the calls and objects that the classes of the source hand to the pickler."""

    def __init__(self, old: bool, code: Mapping[str, bytes]) -> None:
        self.arrays: dict[str, np.ndarray] = {}
        self._code = code
        self._old = old
        self._keys: dict[int, str] = {}
        self._modules: dict[int, New] = {}
        self._kept: list[Any] = []

    def _mapping(self, entries: Mapping) -> Any:
        # Module.__init__ in torch/nn/modules/module.py. It sets OrderedDict() in 1.13.1 and {} in
        # 2.5.1 for `_parameters`, `_buffers` and `_modules`.
        return Call("collections.OrderedDict", (), entries) if self._old else dict(entries)

    def module(self, record: ModuleRecord) -> New:
        """Module has no __reduce__, so Python writes the class, () and the __dict__."""
        if id(record) in self._modules:
            return self._modules[id(record)]
        parameters, buffers, modules, settings = {}, {}, {}, {}
        for name, array in record.tensors.items():
            is_list = record.kind == "torch.nn.modules.container.ParameterList"
            if array.size and (name in _PARAMETERS or is_list):
                parameters[name] = self._parameter(array)
            else:
                buffers[name] = self._tensor(array)
        for name, child in record.children.items():
            modules[name] = self.module(child)
        for name, value in record.attributes.items():
            if isinstance(value, Skipped) and value.kind == GRAPH_MODULE:
                modules[name] = self._graph_module(value)
            elif name == "bias" and value is None:
                # Linear.__init__ in torch/nn/modules/linear.py: self.register_parameter(name, None)
                parameters[name] = None
            else:
                settings[name] = self._setting(record.kind, name, value)
        state = self._module_state(parameters, buffers, modules) | settings
        result = self._modules[id(record)] = New(record.kind, (), state)
        self._kept.append(record)
        return result

    def _module_state(self, parameters: Mapping, buffers: Mapping, modules: Mapping) -> dict:
        """Entries of Module.__init__ in torch/nn/modules/module.py, in the order of the source."""

        def hooks(*names: str) -> dict:
            return {name: Call("collections.OrderedDict", ()) for name in names}

        state = {
            "training": False,
            "_parameters": self._mapping(parameters),
            "_buffers": self._mapping(buffers),
            # A set is written as set([...]). Protocol 2 uses the name of Python 2 for builtins.
            "_non_persistent_buffers_set": Call("__builtin__.set", ([],)),
        }
        if not self._old:
            state |= hooks("_backward_pre_hooks")
        state |= hooks("_backward_hooks") | {"_is_full_backward_hook": None}
        state |= hooks("_forward_hooks")
        if not self._old:
            state |= hooks("_forward_hooks_with_kwargs", "_forward_hooks_always_called")
        state |= hooks("_forward_pre_hooks")
        if not self._old:
            state |= hooks("_forward_pre_hooks_with_kwargs")
        state |= hooks("_state_dict_hooks")
        if not self._old:
            state |= hooks("_state_dict_pre_hooks")
        state |= hooks("_load_state_dict_pre_hooks", "_load_state_dict_post_hooks")
        return state | {"_modules": self._mapping(modules)}

    def _tensor(self, array: np.ndarray) -> Call:
        """Tensor._reduce_ex_internal in torch/_tensor.py, with persistent_id in _save."""
        owner = array
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        if owner.dtype != array.dtype or not owner.flags.c_contiguous:
            owner = array = np.ascontiguousarray(array)
        if id(owner) not in self._keys:
            self._keys[id(owner)] = str(len(self._keys))
            self._kept.append(owner)
            self.arrays[self._keys[id(owner)]] = owner
        width = array.itemsize
        start = array.__array_interface__["data"][0] - owner.__array_interface__["data"][0]
        storage = Storage(_STORAGES[array.dtype.name], self._keys[id(owner)], owner.size)
        steps = tuple(step // width for step in array.strides)
        # torch.Tensor() has no elements and still a step of 1.
        steps = steps if array.size else (1,) * array.ndim
        arguments = (storage, start // width if array.size else 0, array.shape, steps, False)
        hooks = Call("collections.OrderedDict", ())
        return Call("torch._utils._rebuild_tensor_v2", (*arguments, hooks))

    def _parameter(self, array: np.ndarray) -> Call:
        """Parameter.__reduce_ex__ in torch/nn/parameter.py."""
        hooks = Call("collections.OrderedDict", ())
        return Call("torch._utils._rebuild_parameter", (self._tensor(array), True, hooks))

    def _tuple(self, name: str, items: tuple) -> New:
        # Irrep, _MulIr and Irreps in e3nn/o3/_irreps.py derive from tuple and define no pickling.
        # Python then writes the items as one argument, and before 3.11 also an empty __dict__.
        return New(IRREPS + name, (items,), {} if self._old else None)

    def _irrep(self, text: str) -> New:
        return self._tuple("Irrep", (int(text[:-1]), 1 if text[-1] == "e" else -1))

    def _irreps(self, text: str) -> New:
        terms = [term.split("x") for term in text.split("+") if term]
        return self._tuple(
            "Irreps",
            tuple(self._tuple("_MulIr", (int(count), self._irrep(ir))) for count, ir in terms),
        )

    def _graph_module(self, value: Skipped) -> Call:
        """GraphModule.__reduce__ in torch/fx/graph_module.py: (state without _graph, imports)."""
        text = self._content(value).decode()
        body = self._module_state({}, {}, {}) | {
            "_tracer_cls": Named("torch.fx._symbolic_trace.Tracer"),
            "_tracer_extras": {},
            "meta": {},
            "_replace_hook": None,
            "_create_node_hooks": [],
            "_erase_node_hooks": [],
            "_code": text[len(_IMPORTS) :],
            "_lineno_map": {1: None, 2: 1},
        }
        return Call("torch.fx.graph_module.reduce_graph_module", (body, text[: len(_IMPORTS)]))

    def _content(self, value: Skipped) -> bytes:
        if value.sha256 in self._code:
            return self._code[value.sha256]
        data = _filler(value.kind, value.byte_size)
        if hashlib.sha256(data).hexdigest() != value.sha256:
            raise ValueError("give the content of a Skipped record, or make it with skipped()")
        return data

    def _setting(self, kind: str, name: str, value: Any) -> Any:
        if isinstance(value, Skipped):
            # CodeGenMixin.__getstate__ in e3nn/util/codegen/_mixin.py: out["__codegen__"] =
            # {name: buffer.getvalue()}
            return self._content(value)
        if isinstance(value, dict):
            return {key: self._setting(kind, key, item) for key, item in value.items()}
        if name == "instructions" and isinstance(value, tuple):
            # Named tuples of e3nn/o3/_linear.py and e3nn/o3/_tensor_product/_instruction.py. The
            # instructions of Extract in e3nn/nn/_extract.py are plain tuples.
            if kind == "e3nn.o3._linear.Linear":
                return [New("e3nn.o3._linear.Instruction", item) for item in value]
            if "_tensor_product" in kind:
                full_name = "e3nn.o3._tensor_product._instruction.Instruction"
                return [New(full_name, item) for item in value]
        if isinstance(value, tuple):
            items = [self._item(name, item) for item in value]
            return tuple(items) if name in _TUPLES else items
        return self._item(name, value)

    def _item(self, name: str, value: Any) -> Any:
        if isinstance(value, str) and "irreps" in name:
            return self._irreps(value)
        if isinstance(value, str) and "irrep" in name:
            return self._irrep(value)
        return value


def pickle_stream(value: Any) -> bytes:
    """Return the stream of protocol 2 that Python writes for a value.

    Protocol 2 is ``DEFAULT_PROTOCOL`` in ``torch/serialization.py``. The value can have `Call`,
    `New`, `Storage` and `Named` anywhere inside. Names are not checked, so tests can use any name.
    """
    stream = _Stream()
    stream.save(value)
    return bytes(stream.data + b".")


class _Stream:
    """The methods of ``pickle._Pickler`` in ``Lib/pickle.py`` that protocol 2 needs."""

    def __init__(self) -> None:
        self.data = bytearray(b"\x80\x02")
        self._memo: dict[Any, int] = {}
        self._count = 0
        self._kept: list[Any] = []

    def _put(self, key: Any = None) -> None:
        index = self._count
        self._count += 1
        self.data += b"q" + bytes([index]) if index < 256 else b"r" + struct.pack("<I", index)
        if key is not None:
            self._memo[key] = index

    def _get(self, key: Any) -> bool:
        if key not in self._memo:
            return False
        index = self._memo[key]
        self.data += b"h" + bytes([index]) if index < 256 else b"j" + struct.pack("<I", index)
        return True

    def _name(self, name: str) -> None:
        if not self._get(("name", name)):
            module, _, attribute = name.rpartition(".")
            self.data += f"c{module}\n{attribute}\n".encode()
            self._put(("name", name))

    def _text(self, text: str) -> None:
        if not self._get(("text", text)):
            data = text.encode("utf-8")
            self.data += b"X" + struct.pack("<I", len(data)) + data
            self._put(("text", text))

    def _integer(self, value: int) -> None:
        if 0 <= value < 256:
            self.data += b"K" + bytes([value])
        elif 0 <= value < 65536:
            self.data += b"M" + struct.pack("<H", value)
        elif -(2**31) <= value < 2**31:
            self.data += b"J" + struct.pack("<i", value)
        else:
            # encode_long: the shortest form in two's complement.
            size = (value if value >= 0 else ~value).bit_length() // 8 + 1
            self.data += b"\x8a" + bytes([size]) + value.to_bytes(size, "little", signed=True)

    def _batches(self, items: list[tuple], one: bytes, many: bytes) -> None:
        # One entry has its own opcode, and longer ones go in groups of a thousand.
        for start in range(0, len(items), 1000):
            group = items[start : start + 1000]
            self.data += b"(" if len(group) > 1 else b""
            for part in (part for item in group for part in item):
                self.save(part)
            self.data += many if len(group) > 1 else one

    def save(self, value: Any) -> None:
        """Write one value with everything inside it."""
        if value is None or value is True or value is False:
            self.data += {None: b"N", True: b"\x88", False: b"\x89"}[value]
            return
        if isinstance(value, int):
            self._integer(value)
            return
        if isinstance(value, float):
            self.data += b"G" + struct.pack(">d", value)
            return
        if isinstance(value, str):
            self._text(value)
            return
        if isinstance(value, Named):
            self._name(value.name)
            return
        if isinstance(value, bytes):
            # save_bytes: protocol 2 has no opcode for bytes and encodes a text instead.
            encode = Call("_codecs.encode", (value.decode("latin1"), "latin1"))
            self.save(encode if value else Call("__builtin__.bytes", ()))
            return
        if isinstance(value, Storage):
            name = Named(f"torch.{value.kind}")
            self.save(("storage", name, value.key, "cpu", value.length))
            self.data += b"Q"
            return
        if isinstance(value, tuple) and not value:
            self.data += b")"
            return
        if self._get(id(value)):
            return
        # The memo uses the identity, so the value has to stay alive.
        self._kept.append(value)
        if isinstance(value, tuple):
            self.data += b"(" if len(value) > 3 else b""
            for item in value:
                self.save(item)
            self.data += b"t" if len(value) > 3 else b"\x85\x86\x87"[len(value) - 1 : len(value)]
            self._put(id(value))
        elif isinstance(value, list):
            self.data += b"]"
            self._put(id(value))
            self._batches([(item,) for item in value], b"a", b"e")
        elif isinstance(value, dict):
            self.data += b"}"
            self._put(id(value))
            self._batches(list(value.items()), b"s", b"u")
        elif isinstance(value, Call):
            self._name(value.name)
            self.save(value.arguments)
            self.data += b"R"
            self._put(id(value))
            self._batches(list((value.entries or {}).items()), b"s", b"u")
            if value.state is not None:
                self.save(value.state)
                self.data += b"b"
        elif isinstance(value, New):
            self._name(value.name)
            self.save(value.arguments)
            self.data += b"\x81"
            self._put(id(value))
            if value.state is not None:
                self.save(value.state)
                self.data += b"b"
        else:
            raise TypeError(f"no form for {type(value).__name__}")
