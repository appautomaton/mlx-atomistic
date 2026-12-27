"""Exercise the installed core wheel on CPU without optional dependency groups."""

from __future__ import annotations

import importlib
import re
import traceback
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from pathlib import Path, PurePosixPath

import mlx.core as mx
import numpy as np

import mlx_atomistic as ma
from mlx_atomistic.qc import (
    MolecularSystem,
    compute_d3bj_dispersion,
    compute_overlap,
    load_basis,
)

# Modules that cannot be imported without an optional extra, each with the reason.
# Prefer a lazy import inside the function that needs the extra. This is empty because
# every module does that today.
MODULES_THAT_NEED_AN_EXTRA: dict[str, str] = {}


def _reject_optional_packages(package: Distribution) -> None:
    """Fail when a package from an extra is installed, because it hides a missing import."""
    present = []
    for requirement in package.requires or ():
        name, _, marker = requirement.partition(";")
        if "extra ==" not in marker:
            continue
        name = re.match(r"[\w.-]+", name).group()
        try:
            distribution(name)
        except PackageNotFoundError:
            continue
        present.append(name)
    if present:
        raise RuntimeError(
            "The environment is not isolated. It has optional packages that would hide an "
            f"undeclared import: {', '.join(sorted(set(present)))}"
        )


def _import_every_module(package: Distribution) -> int:
    """Import each module that the wheel installed and name every one that fails."""
    modules = set()
    sources = set()
    for file in package.files or ():
        path = PurePosixPath(file)
        if path.parts[0] == "mlx_atomistic" and path.suffix == ".py":
            sources.add(str(package.locate_file(file)))
            parts = path.with_suffix("").parts
            modules.add(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    if not modules:
        raise RuntimeError("The installed wheel lists no mlx_atomistic modules")
    unknown = sorted(MODULES_THAT_NEED_AN_EXTRA.keys() - modules)
    if unknown:
        raise RuntimeError(f"MODULES_THAT_NEED_AN_EXTRA names missing modules: {unknown}")

    failures = []
    for name in sorted(modules - MODULES_THAT_NEED_AN_EXTRA.keys()):
        try:
            importlib.import_module(name)
        except (Exception, SystemExit) as error:
            # One bad import also breaks every module that depends on it, so name its source.
            frames = traceback.extract_tb(error.__traceback__)
            source = next(
                (f"{f.filename}:{f.lineno}" for f in reversed(frames) if f.filename in sources),
                "unknown line",
            )
            failures.append(f"- {name}: {type(error).__name__}: {error} (raised at {source})")
    if failures:
        raise RuntimeError(
            "These modules do not import with the core dependencies only:\n" + "\n".join(failures)
        )
    return len(modules) - len(MODULES_THAT_NEED_AN_EXTRA)


def main() -> None:
    package = distribution("mlx-atomistic")
    installed = package.locate_file("mlx_atomistic/__init__.py")
    if not Path(ma.__file__).samefile(installed) or ma.__version__ != package.version:
        raise RuntimeError("Expected the installed mlx-atomistic wheel and matching metadata")

    mx.set_default_device(mx.cpu)
    _reject_optional_packages(package)
    module_count = _import_every_module(package)

    with mx.stream(mx.cpu):
        md = ma.simulate_nve(
            [[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]],
            np.zeros((2, 3), dtype=np.float32),
            force_terms=ma.HarmonicBondPotential([(0, 1)], k=4.0, length=1.0),
            config=ma.SimulationConfig(dt=0.001, steps=2),
        )
        np.testing.assert_equal(md.final_state.step, 2)
        np.testing.assert_allclose(np.asarray(md.total_energy), 0.125, atol=1e-6)

        system = ma.DFTSystem.one_center(grid_shape=(4, 4, 4))
        stress = ma.finite_difference_stress(
            system, config=ma.SCFConfig(max_iterations=1, solver="dense", seed=13)
        )
        np.testing.assert_equal(np.isfinite(stress.pressure), True)
        np.testing.assert_allclose(stress.pressure, np.asarray(stress.stress).mean(), atol=1e-8)

        # Imports alone never read the packaged D3 reference table or the Gaussian basis sets.
        pair = MolecularSystem.from_positions(["He", "Ar"], [[0, 0, 0], [5, 0, 0]], unit="bohr")
        d3 = compute_d3bj_dispersion(pair, compute_gradient=False)
        np.testing.assert_allclose(d3.energy, -0.0003068269157296833, rtol=0, atol=1e-15)
        basis = load_basis(pair, "def2-tzvpd")
        np.testing.assert_equal(basis.n_ao, 9 + 46)
        np.testing.assert_allclose(np.diag(compute_overlap(basis)), 1.0, rtol=0, atol=1e-13)

    print(
        f"mlx-atomistic {package.version} imported {module_count} modules and passed "
        "installed-wheel MD, DFT, D3 and basis-set checks"
    )


if __name__ == "__main__":
    main()
