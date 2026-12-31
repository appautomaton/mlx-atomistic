"""Generate the frozen DPA-4.5 references with the official deepmd-kit implementation.

The script imports no ``mlx_atomistic`` code. It evaluates fixed structures with FP64 parameters
and FP64 arithmetic on the CPU, once for the pinned DPA-4.5-Plus checkpoint and once for the
small random network of ``tests/helpers/dpa4_synthetic.py``. PyTorch reads the checkpoint with
``weights_only=True``. ``tests/fixtures/dpa4/README.md`` names the environment and the revision.

Write the synthetic network first, then run this script in the reference environment::

    uv run --no-project scripts/worktree.py run python -m tests.helpers.dpa4_synthetic net.npz
    REFERENCE/bin/python scripts/generate_dpa4_reference.py --ckpt DPA-4.5-Plus.pt \
        --synthetic net.npz --revision COMMIT --output tests/fixtures/dpa4
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ase.build import bulk, molecule
from deepmd.infer import DeepPot
from deepmd.pt_expt.model.get_model import get_model

ENERGY_TASKS = {"molecule": "OMol25", "crystal": "Omat24", "surface": "OC22"}


def structures() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None, int, int, str]]:
    """Return numbers, positions, cell, charge, multiplicity and kind of each structure."""
    rng = np.random.default_rng(20261231)
    found = {}
    atoms = molecule("CH3CONH2")
    atoms.positions += rng.normal(0, 0.05, atoms.positions.shape)
    found["acetamide"] = (atoms.numbers, atoms.positions, None, 0, 1, "molecule")

    atoms = molecule("HCOOH")
    oxygens = [index for index, number in enumerate(atoms.numbers) if number == 8]
    hydrogens = [index for index, number in enumerate(atoms.numbers) if number == 1]
    del atoms[min(hydrogens, key=lambda i: min(atoms.get_distance(i, o) for o in oxygens))]
    atoms.positions += rng.normal(0, 0.03, atoms.positions.shape)
    found["formate"] = (atoms.numbers, atoms.positions, None, -1, 1, "molecule")

    atoms = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    strain = np.array([[0.010, 0.012, 0.0], [0.0, -0.008, 0.006], [0.004, 0.0, 0.015]])
    atoms.set_cell(atoms.cell.array @ (np.eye(3) + strain), scale_atoms=True)
    atoms.positions += rng.normal(0, 0.08, atoms.positions.shape)
    found["mgo"] = (atoms.numbers, atoms.positions, atoms.cell.array, 0, 1, "crystal")
    found["mgo_oc22"] = (atoms.numbers, atoms.positions, atoms.cell.array, 0, 1, "surface")

    atoms = bulk("Si", "diamond", a=5.44)
    atoms.positions += rng.normal(0, 0.06, atoms.positions.shape)
    found["si_primitive"] = (atoms.numbers, atoms.positions, atoms.cell.array, 0, 1, "crystal")

    atoms = molecule("O2")
    found["triplet_oxygen"] = (atoms.numbers, atoms.positions, None, 0, 3, "molecule")
    return found


def in_fp64(settings: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of the settings with every precision entry set to FP64."""
    result = {}
    for name, value in settings.items():
        if name == "precision":
            value = "float64"
        result[name] = in_fp64(value) if isinstance(value, dict) else copy.deepcopy(value)
    return result


def evaluate(potential: DeepPot, task: str, structure: tuple) -> dict[str, Any]:
    """Return the inputs and the official results of one structure in eV and Angstrom."""
    numbers, positions, cell, charge, multiplicity, _ = structure
    parameters = {parameter.dtype for parameter in potential.deep_eval._model.parameters()}
    if parameters != {torch.float64}:
        raise RuntimeError(f"the reference must run in FP64, found {parameters}")
    energy, forces, virial, atom_energy, _ = potential.eval(
        positions[None],
        None if cell is None else cell.reshape(1, 9),
        numbers - 1,
        atomic=True,
        charge_spin=np.array([[charge, multiplicity]], dtype=float),
    )
    return {
        "task": task,
        "numbers": numbers.tolist(),
        "positions": positions.tolist(),
        "cell": None if cell is None else cell.tolist(),
        "charge": charge,
        "spin_multiplicity": multiplicity,
        "energy": energy.item(),
        "atom_energies": atom_energy.ravel().tolist(),
        "forces": forces[0].tolist(),
        # Upstream puts the gradient index first. The fixture puts the displacement index first.
        "virial": virial.reshape(3, 3).T.tolist(),
    }


def plus_reference(checkpoint: Path, folder: Path) -> dict[str, Any]:
    """Evaluate the pinned checkpoint after a change of its precision to FP64."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    extra = state["_extra_state"]
    extra["model_params"] = in_fp64(extra["model_params"])
    path = folder / "plus_fp64.pt"
    torch.save({"model": state}, path)
    cases = {}
    for name, structure in structures().items():
        task = ENERGY_TASKS[structure[-1]]
        potential = DeepPot(str(path), head=task, auto_batch_size=False)
        cases[name] = evaluate(potential, task, structure)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return {"checkpoint_sha256": digest, "cases": cases}


def load_values(model: torch.nn.Module, row: int, network: np.lib.npyio.NpzFile) -> None:
    """Replace every parameter of a fresh official model with the synthetic values."""
    atomic = model.atomic_model
    pending = {name.removeprefix("arrays/") for name in network.files if name.startswith("arrays/")}
    for name, target in atomic.state_dict(keep_vars=True).items():
        if name not in pending:
            continue
        pending.discard(name)
        value = torch.from_numpy(network[f"arrays/{name}"].astype(np.float64))
        if name == "fitting_net.case_embd":
            value = value[row]
        if "projector" in name:
            # Another quadrature may have another number of points.
            owner, _, field = name.rpartition(".")
            setattr(atomic.get_submodule(owner), field, value)
        else:
            if target.shape != value.shape:
                raise RuntimeError(f"{name} has shape {value.shape}, expected {target.shape}")
            with torch.no_grad():
                target.copy_(value)
    if pending:
        raise RuntimeError(f"upstream has no parameters {sorted(pending)}")
    for name, module in atomic.descriptor.named_modules():
        if name.endswith(".ffns.0.act"):
            # The product reads its own copy of the grid tables.
            module._set_grid_projection()
    with torch.no_grad():
        atomic.out_bias.copy_(torch.from_numpy(network["element_energies"][row]).view(1, -1, 1))


def synthetic_reference(path: Path, folder: Path) -> dict[str, Any]:
    """Evaluate the small random network."""
    with np.load(path, allow_pickle=False) as network:
        settings = json.loads(str(network["settings"]))
        tasks = list(settings)
        cases = {}
        for name, structure in structures().items():
            if structure[-1] == "surface":
                continue
            row = 0 if structure[-1] == "molecule" else 1
            # A released file holds the derived tables of an FP32 model. Start from the same
            # tables, because a new FP64 model would compute them with more digits.
            model = get_model(copy.deepcopy(settings[tasks[row]]))
            state = {f"model.Default.{key}": value for key, value in model.state_dict().items()}
            params = in_fp64(settings[tasks[row]])
            state["_extra_state"] = {"model_params": params, "train_infos": {}}
            file = folder / "synthetic.pt"
            torch.save({"model": state}, file)
            potential = DeepPot(str(file), auto_batch_size=False)
            load_values(potential.deep_eval._model, row, network)
            cases[name] = evaluate(potential, tasks[row], structure)
        return {"content_sha256": str(network["digest"]), "cases": cases}


def main() -> None:
    """Write one JSON file for each network."""
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--synthetic", required=True, type=Path)
    parser.add_argument("--revision", required=True, help="Commit of the installed deepmd-kit.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        references = {
            "plus": plus_reference(args.ckpt, Path(scratch)),
            "synthetic": synthetic_reference(args.synthetic, Path(scratch)),
        }
    for name, reference in references.items():
        header = {"deepmd_revision": args.revision, "torch": torch.__version__, "dtype": "float64"}
        text = json.dumps({**header, **reference}, indent=1)
        (args.output / f"{name}.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
