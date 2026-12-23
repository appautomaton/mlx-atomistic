# Release Checklist

This checklist keeps PyPI releases focused on the scientific Python package.
The repository also holds docs, site source, notebooks, tests, and reference
tooling, while PyPI artifacts ship only `mlx_atomistic` and its package
metadata.

## Verification Gates

Routine CI and release wheel verification target Python 3.13.12 on Linux
`ubuntu-24.04` with the `mlx-cpu` extra (`mlx-cpu >= 0.33.0` requires
`manylinux_2_39` / `glibc >= 2.39`, and hosted macOS VMs lack a Metal GPU). Run
the full build, lint, docs-sync, test, and wheel checks from the repository
root:

```bash
RELEASE_DIST=/tmp/mlx-atomistic-release-dist
rm -rf "$RELEASE_DIST"
uv lock --check
uv sync --locked --no-default-groups --extra prep --group test
uv run --locked --no-default-groups --group test ruff check src tests scripts
uv run --no-project --python 3.13.12 python scripts/sync_site_docs.py
uv run --locked --isolated --only-group docs python scripts/gen_api_docs.py
uv run --locked --no-default-groups --extra prep --group test python -m pytest -m "not slow" -n 4 --dist loadfile -rs
uv run --locked --no-default-groups --extra prep --group test python -m pytest --cov=mlx_atomistic --cov-report=term-missing
uv build --out-dir "$RELEASE_DIST"
uv run --no-project --with twine twine check "$RELEASE_DIST"/*
uv run --no-project --python 3.13.12 python scripts/check_dist_contents.py "$RELEASE_DIST"/*
uv run --no-project --isolated --python 3.13.12 --with "$RELEASE_DIST"/mlx_atomistic-*-py3-none-any.whl python -I scripts/check_installed_wheel.py
```

Apple Silicon Metal remains a local development and optimization surface rather
than a hosted CI gate. When a release touches Metal kernels, reference parity,
or performance-sensitive DFT paths, run the opt-in local checks on an Apple
Silicon machine after provisioning the needed groups:

```bash
python3 scripts/run_ref.py -m pytest --run-reference -m reference
uv run --locked --no-default-groups --extra prep --group test python -m pytest --run-data -m data
uv run --locked --no-default-groups --group test python -m pytest --run-gpu -m gpu
uv run --locked --no-default-groups --extra prep --group test python -m pytest --run-perf -m perf
```

## Artifact Inspection

Confirm the pure-Python wheel contains `mlx_atomistic`, package metadata,
license, console entry points, and the `py.typed` marker:

```bash
unzip -l /tmp/mlx-atomistic-release-dist/mlx_atomistic-*.whl
```

Confirm the source distribution excludes monorepo surfaces such as `.github/`,
`site/`, `notebooks/`, `tests/`, `scripts/`, `docs/`, `AGENTS.md`, `CLAUDE.md`,
and `uv.lock`. Hatchling may still include `.gitignore` in the sdist as build
provenance:

```bash
tar -tzf /tmp/mlx-atomistic-release-dist/mlx_atomistic-*.tar.gz
```

`check_dist_contents.py` compares both archives with the files under
`src/mlx_atomistic`, and `check_installed_wheel.py` imports every module of the installed
wheel. Run them from the checkout of the release commit. The last command of the
[verification gates](#verification-gates) needs `--isolated`, because without it the
packages of the local `.venv` can hide a missing dependency.

## Publishing

PyPI Trusted Publishing is configured for:

- **Repository:** `appautomaton/mlx-atomistic`
- **Workflow:** `workflow.yml`
- **Environment:** `pypi`
- **Project:** `mlx-atomistic`

Publishing runs when a GitHub release whose tag matches `v<version>` in
`pyproject.toml` is published. The workflow builds the distributions, runs
`ruff`, the CPU test suite without `slow` tests, `gen_api_docs.py`, `twine check`,
`check_dist_contents.py`, and `check_installed_wheel.py` before publishing to PyPI. It
restores no cache from another workflow run.
