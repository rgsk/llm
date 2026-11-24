"""Flag local names whose type is Any/Unknown (shown white in the editor), e.g. `logits = model(x)`.

basedpyright's reportAny also flags returns, arguments and assignments to declared names; those are
fine, so only `Type of "name" is Any` is kept, and only when `name` has no annotation in its scope.
A line with `# any:ok` in its comment is skipped: an Any that's fine (`std *= n ** -0.5  # any:ok`).
A notebook is checked as its code cells joined into one file, reported by cell: `nb.ipynb:cell 3:2:5`.
.py and .ipynb run through the basedpyright fork (it types namespace fields), all in one run.
Usage: uv run python scripts/any_check.py FILE.py|FILE.ipynb|FILE.pyn ...
"""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

RULES = (
    "reportAny=true, reportUnknownVariableType=true, reportUnknownParameterType=true"
)
FORK = (
    Path.home()
    / "Documents/codes/projects/basedpyright-frozendict/packages/pyright/index.js"
)
PYTHON = Path(__file__).resolve().parents[1] / ".venv/bin/python"
HIT = re.compile(
    r'(\S+):(\d+):(\d+) - error: Type of (?:parameter )?"(\w+)" is (Any|partially unknown|unknown)'
)
Func = ast.FunctionDef | ast.AsyncFunctionDef
SKIP = re.compile(r"#.*\bany:ok\b")
MAGIC = re.compile(r"^\s*[%!]")  # IPython magic or shell line


def source(path: Path) -> tuple[str, list[tuple[int, int]]]:
    """The checked source, and for a notebook each code cell's (number, first line), 1-based."""
    if path.suffix != ".ipynb":
        return path.read_text(), []
    parts: list[str] = []
    cells: list[tuple[int, int]] = []
    line = 1
    nb_cells: list[dict[str, Any]] = json.loads(path.read_text())["cells"]
    for number, c in enumerate(nb_cells, 1):
        if c["cell_type"] != "code":
            continue
        lines = ["" if MAGIC.match(t) else t for t in "".join(c["source"]).split("\n")]
        cells.append((number, line))
        parts.append("\n".join(lines))
        line += len(lines)
    return "\n".join(parts), cells


def source_tree(path: Path, text: str) -> ast.Module:
    """AST with the file's own line numbers."""
    if path.suffix != ".pyn":
        return ast.parse(text)
    from byname import source_ast

    return source_ast(text, str(path))


def declared(tree: ast.Module, line: int, name: str) -> bool:
    """`name` is annotated (parameter or `name: T`) in the innermost function around `line`."""
    scope: ast.Module | Func = tree
    for node in ast.walk(tree):
        if (
            isinstance(node, Func)
            and node.lineno <= line <= (node.end_lineno or 0)
            and (isinstance(scope, ast.Module) or node.lineno >= scope.lineno)
        ):
            scope = node
    if isinstance(scope, Func):
        a = scope.args
        if any(
            p.arg == name and p.annotation
            for p in [*a.posonlyargs, *a.args, *a.kwonlyargs]
        ):
            return True
    return any(
        isinstance(n, ast.AnnAssign)
        and isinstance(n.target, ast.Name)
        and n.target.id == name
        for n in ast.walk(scope)
    )


def imported(tree: ast.Module) -> set[tuple[int, str]]:
    """(line, name) for every import: a library's own Unknowns, nothing to annotate."""
    return {
        (line, (a.asname or a.name).split(".")[0])
        for n in ast.walk(tree)
        if isinstance(n, ast.Import | ast.ImportFrom)
        for line in range(n.lineno, (n.end_lineno or n.lineno) + 1)
        for a in n.names
    }


def where(path: Path, cells: list[tuple[int, int]], line: int, col: int) -> str:
    if not cells:
        return f"{path}:{line}:{col}"
    number, first = [c for c in cells if c[1] <= line][-1]
    return f"{path}:cell {number}:{line - first + 1}:{col}"


def checker_output(tmps: list[Path]) -> str:
    """One checker run per kind: the fork for .py, byname's for .pyn."""
    out = ""
    py = [str(t) for t in tmps if t.suffix == ".py"]
    pyn = [str(t) for t in tmps if t.suffix == ".pyn"]
    if py:
        cmd = ["node", str(FORK), "--pythonpath", str(PYTHON), *py]
        out += subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
    if pyn:
        cmd = ["byname", "tool", "basedpyright", *pyn]
        out += subprocess.run(cmd, capture_output=True, text=True, check=False).stdout
    return out


def findings(out: str) -> list[tuple[str, str, str, str, str]]:
    """(file, line, col, name, kind) for every `Type of "name" is ...` in the checker's output."""
    return HIT.findall(out)


def main() -> int:
    paths = [Path(p).resolve() for p in sys.argv[1:]]
    assert paths, "usage: any_check.py FILE.py|FILE.ipynb|FILE.pyn ..."
    # a copy of each in its own folder, so imports resolve the same, with the rules switched on
    files: dict[
        Path, tuple[Path, str, list[tuple[int, int]]]
    ] = {}  # tmp -> path, text, cells
    for path in paths:
        text, cells = source(path)
        suffix = ".pyn" if path.suffix == ".pyn" else ".py"
        tmp = path.with_name(f"_anycheck_{path.stem}{suffix}")
        _ = tmp.write_text(f"# pyright: {RULES}\n{text}")
        files[tmp] = (path, text, cells)
    try:
        out = checker_output(list(files))
    finally:
        for tmp in files:
            tmp.unlink()

    hits: set[tuple[Path, int, int, str, str, str]] = set()
    trees: dict[Path, ast.Module] = {}
    for file_s, line_s, col_s, name, kind in findings(out):
        tmp = Path(file_s).resolve()
        if tmp not in files:
            continue
        path, text, cells = files[tmp]
        lines = text.splitlines()
        line, col = (
            int(line_s) - 1,
            int(col_s),
        )  # -1: the rules comment shifted every line down
        if not lines[line - 1][col - 1 :].startswith(name):
            continue  # `logits.shape`, reported at `logits`: an attribute of an Any value, not a name
        if name == "_" or SKIP.search(lines[line - 1]):
            continue
        tree = trees.setdefault(path, source_tree(path, text))
        if (line, name) in imported(tree) or declared(tree, line, name):
            continue
        hits.add((path, line, col, where(path, cells, line, col), name, kind))
    for _, _, _, loc, name, kind in sorted(hits):
        print(f"{loc} - {name} is {kind}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
