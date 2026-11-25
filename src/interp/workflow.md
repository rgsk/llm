# Workflow

How files in this folder get written and checked. Typing rules (namespace, tuple, Protocol, ...)
live in [pyright_fork_usage_rules.md](pyright_fork_usage_rules.md).

## 1. `ruffgrid save` after every file edit, then `ruff check` on `.py` files

The editor formats on save with ruffgrid (Ruff, plus grids kept packed), so an edit made outside
the editor gets the same treatment by hand:

```bash
ruffgrid save src/interp/hooks.py src/interp/01_residual.ipynb
uv run ruff check src/interp/hooks.py  # .py only
```

It runs exactly what saving in VS Code runs, per `.vscode/settings.json`: organize imports, then
format, notebooks included. Plain `ruff format` would undo a grid.

Then `ruff check`, on `.py` files only. Notebooks hold probe cells and re-imports that lint would
flag (e.g. F811, a name imported again in a later cell), and those are fine there.
The editor has Ruff warnings off, so this is the only place they show. It
catches what formatting can't, e.g. a stray `# noqa` (RUF100). E402 isn't enabled in this repo,
so a suppression for it suppresses nothing:

```python
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video"))

import torch  # noqa: E402
# RUF100 Unused `noqa` directive (non-enabled: `E402`)
```

## 2. Before adding cells to a notebook, delete empty code cells

Shift+Enter on the last cell runs it and leaves a blank cell below. Cells appended after it would
sit behind a stray gap, so drop every code cell whose source is blank first:

```python
nb["cells"] = [c for c in nb["cells"] if not (c["cell_type"] == "code" and not "".join(c["source"]).strip())]
```
