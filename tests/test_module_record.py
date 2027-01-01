"""The records of a stored module tree."""

import numpy as np

from mlx_atomistic._module_record import ModuleRecord


def test_paths_of_modules_and_tensors():
    leaf = ModuleRecord("a.Leaf", {}, {"weight": np.ones(2)}, {})
    middle = ModuleRecord("a.List", {}, {}, {"0": leaf, "1": leaf})
    root = ModuleRecord("a.Root", {}, {"scale": np.ones(())}, {"items": middle})
    assert [path for path, _ in root.walk()] == ["", "items", "items.0", "items.1"]
    assert list(root.all_tensors()) == ["scale", "items.0.weight", "items.1.weight"]
