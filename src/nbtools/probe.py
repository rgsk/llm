# Helpers for probe cells. Part of nbtools (copyable alone into any project with IPython, which
# brings `executing`):
#     from nbtools import probe, show
#
#     show(ins, ins.shape, ins.nonzero())
#     ins = tensor([[0., 1., 0., 0., 1., 0.]])
#     ins.shape = torch.Size([1, 6])
#     ins.nonzero() =
#     tensor([[0, 1],
#             [0, 4]])
#     show('hello', [1, 2], f'{n} rows')   # literals print as print() would
#     hello
#     [1, 2]
#     3 rows
#     show(f'`max err`: {e:.2e}')  # `...` in a literal string is coloured like a name
#     max err: 1.91e-05
#
# The `name =` part is coloured where it renders (a terminal, Jupyter); not into files/logs, or
# with NO_COLOR set. STYLE picks the look; SHOW_STYLE=B overrides it for one run.
#
# A probe's own names stay out of the notebook's globals in either of these:
#     class _:        # one line; but a comprehension or lambda inside can't see names made in it
#         show(...)
#     @probe          # a function: no such catch
#     def _():
#         show(...)

import ast
import os
import re
import sys
from dataclasses import dataclass

import executing

RESET = "\033[0m"
# style -> (expression's colour, the `=`'s colour); "" leaves that part in the default colour
STYLES = {
    "A": ("\033[36m", ""),  # cyan expr, plain =
    "B": (
        "\033[38;2;107;143;199m",
        "",
    ),  # #6B8FC7 expr (lighter bar-chart blue), plain =
    "C": ("\033[2m", "\033[1m"),  # dim expr, bold =
    "D": ("\033[34m", ""),  # blue expr, plain =
    "E": ("\033[32m", ""),  # green expr, plain =
    "F": ("\033[36m", "\033[36m"),  # cyan expr and =
}
STYLE = os.environ.get("SHOW_STYLE", "A")


@dataclass
class Label:
    name: str
    value: object


def label(name: str, value: object) -> Label:
    # show(label("rise", x)) prints `rise : x`: a name of your own, at any position among the args
    return Label(name, value)


def paint(text: str, code: str) -> str:
    return f"{code}{text}{RESET}" if code else text


def color_on() -> bool:
    # ANSI renders in a terminal and in Jupyter's output; elsewhere (a log file) it's junk
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty() or "ipykernel" in sys.modules


def show(*values):
    # one line per argument, as print(f'{x = }') (repr); a value that prints over several lines
    # starts on the line below its name. executing finds the call in the caller's source, so the
    # arguments are plain code the IDE completes. No source (python -c): names print as '?'
    # A literal argument ('hello', 1, [1, 2], an f-string) has no name worth showing: it prints
    # as print() would, str and all
    ex = executing.Source.executing(sys._getframe(1))
    if ex.node is None:
        args = [None] * len(values)
    else:
        args = ex.node.args
    for arg, value in zip(args, values, strict=True):
        sep = "="
        if isinstance(value, Label):
            name, value, sep = value.name, value.value, ":"
        elif arg is not None and is_literal(arg):
            print(ticks(value) if isinstance(value, str) else value)
            continue
        else:
            # each argument's text as written (ast.unparse would respace it: 7/4 -> 7 / 4)
            name = "?" if arg is None else ast.get_source_segment(ex.source.text, arg)
        text = repr(value)
        expr, eq = STYLES[STYLE] if color_on() else ("", "")
        label = f"{paint(name, expr)} {paint(sep, eq)}"
        print(label + ("\n" if "\n" in text else " ") + text)


def ticks(text: str) -> str:
    # `name` in a literal string paints like a name (backticks dropped); kept as is without colour
    expr = STYLES[STYLE][0]
    if not color_on() or not expr:
        return text
    return re.sub(r"`([^`\n]+)`", lambda m: paint(m[1], expr), text)


def is_literal(node: ast.expr) -> bool:
    # a constant, an f-string, or a list/tuple/set/dict built only of those (-1 included)
    if isinstance(node, (ast.Constant, ast.JoinedStr)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return is_literal(node.operand)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(is_literal(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is not None and is_literal(k) for k in node.keys) and all(
            is_literal(v) for v in node.values
        )
    return False


def probe(f):
    # @probe on a def: call it right away
    return f()
