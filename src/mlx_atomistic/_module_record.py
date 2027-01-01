"""Plain records of a tree of network modules that another program has stored.

A file reader creates these records, and a model turns them into its own settings and parameters.
The records hold data only. A class or function that a file names stays a name, so nothing in a
file can choose what runs. The reader knows no equation of a model, and the model code knows no
file format.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Named:
    """A class or function that a file refers to by name.

    Attributes:
        name: Full name with its module, such as ``"torch.nn.functional.silu"``.
    """

    name: str


@dataclass(frozen=True)
class Skipped:
    """Data that a reader recognized and left undecoded, such as compiled code.

    Attributes:
        kind: Short description of the data.
        byte_size: Size in the file.
        sha256: SHA-256 hex digest of the bytes.
    """

    kind: str
    byte_size: int
    sha256: str


@dataclass(frozen=True)
class ModuleRecord:
    """One stored module with everything below it.

    Attributes:
        kind: Full class name in the file. It selects no code.
        attributes: Settings of the module. A value is ``None``, a ``bool``, ``int``, ``float`` or
            ``str``, a `Named` or `Skipped` record, or a ``tuple`` or ``dict`` with string keys of
            such values. Irreducible representations are strings such as ``"128x0e+128x1o"``.
        tensors: Parameters and buffers of this module itself in the type of the file. The arrays
            are read-only.
        children: Modules inside this one in the order of the file.
    """

    kind: str
    attributes: Mapping[str, Any]
    tensors: Mapping[str, np.ndarray]
    children: Mapping[str, ModuleRecord]

    def walk(self, path: str = "") -> Iterator[tuple[str, ModuleRecord]]:
        """Visit this module and all modules below it.

        Args:
            path: Path of this module. Child names are appended with dots.

        Yields:
            The path and record of each module, parents first.
        """

        yield path, self
        for name, child in self.children.items():
            yield from child.walk(f"{path}.{name}" if path else name)

    def all_tensors(self) -> dict[str, np.ndarray]:
        """Return every tensor below this module by its full path."""

        return {
            f"{path}.{name}" if path else name: array
            for path, module in self.walk()
            for name, array in module.tensors.items()
        }


@dataclass(frozen=True)
class ModuleFile:
    """A stored module tree and the identity of its file.

    Attributes:
        root: Outermost module.
        byte_size: Size of the file.
        sha256: SHA-256 hex digest of the file.
    """

    root: ModuleRecord
    byte_size: int
    sha256: str
