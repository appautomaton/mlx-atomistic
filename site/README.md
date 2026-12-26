# mlx-atomistic site

Astro + Starlight site for https://appautomaton.com/mlx-atomistic.

## Local dev

Use Node 24 for reproducible site builds.

```bash
cd site
npm ci
cd ..
uv run --no-project --python 3.13.12 python scripts/sync_site_docs.py
uv run --locked --isolated --only-group docs python scripts/gen_api_docs.py
cd site
npm run dev      # http://localhost:4321/mlx-atomistic/
npm run build    # outputs to dist/
npm run preview  # preview the build
```

## Structure

- `src/pages/index.astro`: custom landing page (floating nav, bento grid, and hero)
- `src/styles/custom.css`: 2026 palette overrides for Starlight
- `src/content/docs/`: generated from canonical `../docs/` plus package docstrings
- `astro.config.mjs`: site config, sidebar, and base path

## Docstrings and lint gates

`scripts/sync_site_docs.py` publishes user guides, validation reports and
benchmarks from `../docs/`. Keep internal plans and assignment notes in the
primary checkout's ignored `.agents/` directory. Use Git for change history.

`scripts/gen_api_docs.py` builds the grouped MD, DFT, QC and ML API reference
statically with Griffe without importing `mlx_atomistic` or MLX. The Astro
build also emits `llms.txt`, `llms-full.txt`, and `llms-small.txt`.

Follow Google docstring style for public APIs using `src/mlx_atomistic/core.py`
as a model, leaving one blank line after closing quotes. CI checks docstring
coverage and parameter drift across the public API (`prep/`, `benchmarks/`,
`tests/`, and `scripts/` are excluded in `[tool.ruff.lint.per-file-ignores]` to
match the generator's `SKIP` set):

- `ruff` rules **D101**, **D102**, and **D103** require docstrings on public
  classes, methods, and functions.
- `ruff` rule **D417** fails if an `Args:` block omits a function parameter.
- `scripts/gen_api_docs.py` exits non-zero if a docstring still documents a
  parameter removed from the signature.

Run `uv run ruff check src tests scripts`, `scripts/sync_site_docs.py`,
`scripts/sync_site_docs.py --check`, and `scripts/gen_api_docs.py` from the
repository root before pushing doc or API changes.

## Central publication

The public website is published by `appautomaton/appautomaton.github.io` from
`sites/mlx-atomistic/public/`. This repository retains the canonical technical
documentation, package docstrings, generators, and Astro inputs so that future
documentation updates remain reproducible. It no longer deploys GitHub Pages.

Update `../docs/` or package docstrings, run both generators, and build using
the commands above. Validate the generated output, then replace the complete
central `sites/mlx-atomistic/public/` tree with this build's `site/dist/` in a
reviewed central PR. Copy the full Pagefind index together with its entry and
metadata files. Never mix files from different builds. Existing central
baseline hashes describe the historical import, so document intentional later
content changes rather than silently replacing that baseline.

Links between narrative pages are emitted as published `/mlx-atomistic/.../`
URLs, including directory indexes and fragments. Links to repository-only
files continue to point at GitHub. After building, run this from the repository
root to catch internal destinations missing from the output:

```bash
uv run --no-project --python 3.13.12 python scripts/check_site_links.py
```

Run this check before proposing a central content refresh. Central CI validates
the assembled artifact before publishing. Runtime changes alone do not update
the published documentation snapshot.
