"""Date anchoring for gold plans.

In a "year-less" task the request leaves the current year out, so the gold plan must not contain it:
`anchor_plan` rewrites every date literal of the current year (ISO `YYYY-MM-DD`, or `DD/MM/YYYY` under the
DD/MM counterfactual), including dates inside message strings, into an f-string over a `year` variable
read from the date tool at the top of the plan:

    todays_date = get_current_date()
    year = todays_date.split("-")[0]
    events = list_events(start_date=f"{year}-06-17", end_date=f"{year}-06-17")
"""

from __future__ import annotations

import ast
import re


def _split(text: str, pats: list[re.Pattern]) -> list[ast.expr] | None:
    """Pieces of `text` with each current-year date turned into Constant + FormattedValue(year) + Constant."""
    spans = sorted((m.start(g), m.end(g)) for p in pats for m in p.finditer(text) for g in (1,))
    if not spans:
        return None
    out: list[ast.expr] = []
    pos = 0
    for a, b in spans:
        if a > pos:
            out.append(ast.Constant(text[pos:a]))
        out.append(ast.FormattedValue(ast.Name("year", ast.Load()), -1, None))
        pos = b
    if pos < len(text):
        out.append(ast.Constant(text[pos:]))
    return out


class _Anchor(ast.NodeTransformer):
    def __init__(self, year: int):
        y = str(year)
        # group 1 is the year itself
        self.pats = [re.compile(rf"(?<!\d)({y})-\d\d-\d\d(?!\d)"), re.compile(rf"(?<!\d)\d\d/\d\d/({y})(?!\d)")]
        self.changed = False

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.AST:
        values: list[ast.expr] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts = _split(v.value, self.pats)
                if parts:
                    self.changed = True
                    values += parts
                    continue
            values.append(v)
        node.values = values
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, str):
            parts = _split(node.value, self.pats)
            if parts:
                self.changed = True
                return ast.JoinedStr(values=parts)
        return node


def anchor_plan(plan: str, year: int, today_tool: str) -> str:
    """Rewrite current-year date literals of `plan` to use the year from the date tool (see module doc)."""
    tree = ast.parse(plan)
    t = _Anchor(year)
    tree = t.visit(tree)
    if not t.changed:
        return plan
    prelude = []
    first = tree.body[0] if tree.body else None
    has_today = (isinstance(first, ast.Assign) and isinstance(first.targets[0], ast.Name)
                 and first.targets[0].id == "todays_date")
    if not has_today:
        prelude.append(ast.parse(f"todays_date = {today_tool}()").body[0])
    prelude.append(ast.parse('year = todays_date.split("-")[0]').body[0])
    insert_at = 1 if has_today else 0
    tree.body[insert_at:insert_at] = prelude
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)
