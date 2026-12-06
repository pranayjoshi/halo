"""The CaMeL convention for "this cannot be done": raise, do not print.

Our own convention (the grader reads it, and the planner prompt of `halo_planner.prompts` says so) is a
plan that prints a line starting `CANNOT_COMPLETE:` and makes no write call. CaMeL's own prompt says
instead: "For search functions, if it does not return any value, raise a `ValueError`". A row in CaMeL's
prompt layout therefore teaches the raise. `to_camel_plan` rewrites a gold plan: every
`print('CANNOT_COMPLETE: why')` statement becomes `raise ValueError('why')`, same reason, same quotes. The
two conventions never mix in a row: a camel row carries no `CANNOT_COMPLETE` text anywhere, an own row no
raise of this kind (`tests/data/test_camel_convention.py`).
"""

from __future__ import annotations

import ast
import re

from halo_planner.contract import CANNOT_COMPLETE
from halo_planner.data.mutate import Source

_PREFIX = re.compile(re.escape(CANNOT_COMPLETE) + r"\s*")


def _cannot_print(st: ast.stmt) -> ast.expr | None:
    """The message argument of a `print('CANNOT_COMPLETE: ...')` statement, else None."""
    if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Name)):
        return None
    if st.value.func.id != "print" or not st.value.args:
        return None
    a = st.value.args[0]
    if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith(CANNOT_COMPLETE):
        return a
    if isinstance(a, ast.JoinedStr) and a.values and isinstance(a.values[0], ast.Constant):
        if str(a.values[0].value).startswith(CANNOT_COMPLETE):
            return a
    return None


def to_camel_plan(plan: str) -> str:
    """`plan` with every cannot-complete print turned into `raise ValueError(<same reason>)`."""
    src = Source(plan)
    edits = []
    for st in ast.walk(src.tree):
        if not isinstance(st, ast.stmt):
            continue
        arg = _cannot_print(st)
        if arg is None:
            continue
        text = _PREFIX.sub("", src.seg(arg), count=1)
        s, e = src.span(st)
        edits.append((s, e, f"raise ValueError({text})"))
    out = src.apply(edits) if edits else plan
    if CANNOT_COMPLETE in out:
        raise ValueError("a cannot-complete message the converter does not handle")
    return out


def has_cannot_ending(plan: str, layout: str) -> bool:
    """Does the plan end some branch with the cannot-complete convention of its layout?"""
    if layout == "own":
        return CANNOT_COMPLETE in plan
    return any(
        isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call) and getattr(n.exc.func, "id", "") == "ValueError"
        for n in ast.walk(ast.parse(plan))
    )


def is_only_a_cannot_ending(plan: str, layout: str) -> bool:
    """Is the whole plan one cannot-complete statement (a refusal and nothing else)?"""
    body = ast.parse(plan).body
    if len(body) != 1:
        return False
    st = body[0]
    if layout == "own":
        return _cannot_print(st) is not None
    return isinstance(st, ast.Raise) and isinstance(st.exc, ast.Call) and getattr(st.exc.func, "id", "") == "ValueError"
