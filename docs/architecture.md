# Architecture

Pure-Python reactive [Marimo](https://marimo.io/) notebooks exported to a zero-install Pyodide WASM site and deployed to GitHub Pages via [`uv`](https://docs.astral.sh/uv/).

## System Overview

```mermaid
flowchart LR
    NB["notebooks/*.py (Marimo + PEP 723)"] --> CHECK["ruff · marimo check · unittest"]
    NB --> BUILD["scripts/build_site.py (html-wasm)"]
    BUILD --> SITE["_site/ (index.html + 4 WASM apps)"]
    SITE --> PAGES["GitHub Pages (deploy-pages.yml)"]
    ASSETS["scripts/generate_assets.py"] --> PNG["assets/*.png (README previews)"]
```

## Repository Layout

```text
machine-learning-notebook/
├── .github/workflows/deploy-pages.yml   # Lint, test, WASM export, and Pages deploy
├── assets/                              # High-DPI preview PNGs for README
├── docs/architecture.md                 # System architecture, CI/CD, and dev commands
├── notebooks/                           # Interactive Marimo ML labs (01–04)
├── scripts/
│   ├── build_site.py                    # Exports notebooks to _site/ + builds landing page
│   └── generate_assets.py               # Regenerates static preview PNGs in assets/
├── tests/test_smoke.py                  # Zero-dependency unittest smoke & integrity suite
├── .python-version                      # Pins Python 3.15
├── pyproject.toml                       # Dependencies, dev group, Ruff rules
└── uv.lock                              # Locked dependency graph
```

## Core Components

- **Interactive Notebooks ([`notebooks/`](../notebooks/)):**
  - Each file is standalone pure Python with inline PEP 723 `# /// script` metadata so `uvx marimo edit --sandbox ...` works without cloning into a project environment.
  - Shared imports, palettes, and helper functions live in `with app.setup:` / `@app.function`. All notebooks cache heavy fits via `@functools.lru_cache` for responsive slider updates.
  - Runtime uses `numpy`, `scipy`, `scikit-learn`, and `plotly` without `pandas`, keeping Pyodide WASM bundles lean. Every notebook ends with an interactive `Reference` `marimo-table`.
- **Static WASM Site Builder ([`scripts/build_site.py`](../scripts/build_site.py)):**
  - Validates `NOTEBOOK_CATALOG` slugs (`^[a-z0-9_]+$`) and verifies exact parity against `notebooks/*.py` so no notebook drifts out of the landing page.
  - Exports each notebook with `marimo export html-wasm --mode run --show-code --no-sandbox -f` into `_site/<slug>/`.
  - Renders `_site/index.html` using `html.escape`, a strict Content Security Policy (`default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none';`), and `.nojekyll`.
- **Preview Asset Generator ([`scripts/generate_assets.py`](../scripts/generate_assets.py)):**
  - Captures the 4 high-DPI (`2×`) live Marimo UI screenshots in [`assets/`](../assets/) from `marimo run` via headless Chromium CDP and `websockets`.
- **Smoke Tests ([`tests/test_smoke.py`](../tests/test_smoke.py)):**
  - Verifies each notebook runs with zero warnings and emits a `Reference` `marimo-table`.
  - Ensures each notebook's PEP 723 `dependencies` match its AST-parsed third-party imports.
  - Tests `build_site` catalog parity, HTML escaping, slug/symlink path-traversal guards, and non-default notebook edge cases.

## CI/CD Pipeline

[`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml) runs on pushes/PRs to `master` and manual dispatch:

1. Provisions Python `3.15` and locked packages with `uv sync --frozen`.
2. Runs `ruff check`, `ruff format --check`, `marimo check --strict`, and `unittest`.
3. Builds `_site/` via `uv run --frozen --no-dev python scripts/build_site.py`.
4. Uploads and deploys `_site/` to GitHub Pages on non-PR runs (requires **Settings → Pages → Build and deployment → Source: GitHub Actions**).

## Developer Commands

```bash
uv run ruff check . && uv run ruff format --check .        # Lint & formatting
uv run marimo check --strict notebooks/*.py                # Marimo DAG & syntax check
uv run python -m unittest discover -s tests -v             # Smoke & integrity tests
uv run python scripts/build_site.py                        # Build local WASM site (_site/)
uv run python -m http.server -d _site                      # Preview built site locally
uv run python scripts/generate_assets.py                   # Regenerate README UI screenshots
```
