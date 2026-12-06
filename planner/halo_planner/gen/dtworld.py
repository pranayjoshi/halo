"""Datetime-typed worlds (train and dev only).

In a datetime world, record fields that hold dates and times are documented as `date`, `time` or `datetime` and
arrive as real objects, and some tool parameters take `date`/`time` objects while others keep taking ISO strings,
as documented per task. The world state stays string-based: `SimWorld` converts at the tool boundary, so tool
operations, expected writes and grading are unchanged.

Gold plans are written for string worlds by the families. `rewrite` turns a gold plan into its datetime-world
form: a small type inference follows records out of tool calls (assignments, loops, comprehensions, indexing),
and every place a date or time value meets a string is rewritten with the datetime API the runtime offers in
`datetime_mode` (constructors, comparisons, `.date()`, `.strftime`, `.isoformat`, `fromisoformat`, `strptime`,
`.hour`/`.minute`, `timedelta` arithmetic). The rewritten plan is then verified by running it; a task whose plan
cannot be rewritten stays a string world. Nothing here calls `today`/`now`: those do not exist in that mode.
"""

from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import re
from dataclasses import replace
from typing import Any

from halo_planner.contract import FieldSpec, Param, RecordSpec, ToolSpec

DT_NAMES = ("datetime", "date", "time", "timedelta", "timezone", "NaiveDatetime")

# record -> field -> possible kinds (the first is used unless the task's config draws another)
_FIELDS: dict[str, dict[str, tuple[str, ...]]] = {
    "Event": {"date": ("date",), "start": ("time",), "end": ("time",)},
    "Email": {"date": ("datetime", "date")},
    "FileEntry": {"modified": ("datetime", "date")},
    "Transaction": {"date": ("date",)},
    "Bill": {"due": ("date",)},
    "Order": {"date": ("date", "datetime")},
}
_DOCS = {
    ("Event", "date"): "Date of the event",
    ("Event", "start"): "Start time",
    ("Event", "end"): "End time (same day)",
    ("Email", "date", "datetime"): "When it was received or sent (date and time)",
    ("Email", "date", "date"): "Day it was received or sent",
    ("FileEntry", "modified", "datetime"): "When it was last modified (date and time)",
    ("FileEntry", "modified", "date"): "Day it was last modified",
    ("Transaction", "date"): "Booking date",
    ("Bill", "due"): "Due date",
    ("Order", "date", "date"): "Day the order was placed",
    ("Order", "date", "datetime"): "When the order was placed (date and time)",
}
# canonical tool -> parameter -> kind, for parameters that take a date or a time
_PARAMS: dict[str, dict[str, str]] = {
    "cal.list": {"start_date": "date", "end_date": "date"},
    "cal.create": {"date": "date", "start": "time", "end": "time"},
    "cal.update": {"date": "date", "start": "time", "end": "time"},
    "pay.transactions": {"start_date": "date", "end_date": "date"},
}
_PARAM_DOCS = {
    ("start_date", "date"): "First day (a date)", ("end_date", "date"): "Last day (a date)",
    ("date", "date"): "Date of the event", ("start", "time"): "Start time (a time)", ("end", "time"): "End time (a time)",
}


def _proc_fields() -> dict[str, dict[str, tuple[str, ...]]]:
    from halo_planner.gen.families.proc import THEMES

    out: dict[str, dict[str, tuple[str, ...]]] = {}
    for t in THEMES:
        out[t["rec"]] = {t["when"]: ("date",), **({t["time"]: ("time",)} if t["time"] else {})}
    return out


def field_kinds() -> dict[str, dict[str, tuple[str, ...]]]:
    return {**_FIELDS, **_proc_fields()}


def choose(r: Any, records: list[str], tools: list[ToolSpec]) -> dict:
    """A datetime-world configuration for a task: field kinds per record, and which date/time parameters take
    objects (the rest keep ISO strings)."""
    kinds = field_kinds()
    fields: dict[tuple[str, str], str] = {}
    for rec in sorted(records):
        for f, opts in sorted(kinds.get(rec, {}).items()):
            fields[(rec, f)] = r.choice(opts)
    params: dict[tuple[str, str], str] = {}
    for s in sorted(tools, key=lambda s: s.canonical):
        ps = _PARAMS.get(s.canonical)
        if ps:
            typed = r.random() < 0.5
            for p, k in ps.items():
                params[(s.canonical, p)] = k if typed else "str"
    return {"fields": fields, "params": params}


# ---------------------------------------------------------------------------------------------------- values

def clock(rec: dict, day: str) -> str:
    """A fixed time of day for a record whose stored value is a date (shown as a datetime)."""
    h = int(hashlib.sha256(str(rec.get("id", day)).encode()).hexdigest()[:8], 16)
    return f"{day}T{7 + h % 12:02d}:{(h // 12) % 4 * 15:02d}"


def to_object(kind: str, value: Any, rec: dict) -> Any:
    if value in (None, ""):
        return value
    if kind == "date":
        return _dt.date.fromisoformat(value)
    if kind == "time":
        return _dt.time.fromisoformat(value)
    return _dt.datetime.fromisoformat(clock(rec, value) if len(value) == 10 else value)


def from_object(kind: str, value: Any, pname: str) -> Any:
    """A date/time argument back to the ISO text the operations take (strings pass as written)."""
    if value is None or isinstance(value, str):
        return value
    if kind == "date":
        if isinstance(value, _dt.datetime):
            return value.date().isoformat()
        if isinstance(value, _dt.date):
            return value.isoformat()
    if kind == "time":
        if isinstance(value, _dt.datetime):
            value = value.time()
        if isinstance(value, _dt.time):
            return f"{value.hour:02d}:{value.minute:02d}"
    raise TypeError(f"{pname} must be a {kind}, got {type(value).__name__}")


# ---------------------------------------------------------------------------------------------------- specs

def tool_spec(spec: ToolSpec, cfg: dict) -> ToolSpec:
    ps = []
    for p in spec.params:
        k = cfg["params"].get((spec.canonical, p.name))
        if k and k != "str":
            opt = "None" in p.type
            desc = _PARAM_DOCS.get((p.name, k), p.description)
            if spec.canonical == "cal.update":
                desc = "New " + desc[0].lower() + desc[1:]
            ps.append(replace(p, type=f"{k} | None" if opt else k, description=desc))
        else:
            ps.append(p)
    return replace(spec, params=tuple(ps))


def record_spec(spec: RecordSpec, cfg: dict) -> RecordSpec:
    out = []
    for f in spec.fields:
        k = cfg["fields"].get((spec.name, f.name))
        if k:
            doc = _DOCS.get((spec.name, f.name, k)) or _DOCS.get((spec.name, f.name))
            if doc is None:  # procedural themes
                doc = "Time of day" if k == "time" else f.description.split(",")[0]
            out.append(FieldSpec(f.name, k, doc))
        else:
            out.append(f)
    return replace(spec, fields=tuple(out))


# ---------------------------------------------------------------------------------------------------- rewriting

class NotRewritable(Exception):
    pass


_ISO = re.compile(r"^(\d{4})-(\d\d)-(\d\d)$")
_HM = re.compile(r"^(\d\d):(\d\d)$")


def _call(name: str, *args: ast.expr) -> ast.Call:
    return ast.Call(ast.Name(name, ast.Load()), list(args), [])


def _meth(obj: ast.expr, name: str, *args: ast.expr) -> ast.Call:
    return ast.Call(ast.Attribute(obj, name, ast.Load()), list(args), [])


def _num(v: int) -> ast.Constant:
    return ast.Constant(v)


def _date_literal(node: ast.expr) -> ast.expr | None:
    """date(...) for an ISO date literal, or for an anchored f'{year}-MM-DD'."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        m = _ISO.match(node.value)
        if m:
            return _call("date", *(_num(int(x)) for x in m.groups()))
    if isinstance(node, ast.JoinedStr) and len(node.values) == 2:
        a, b = node.values
        if (isinstance(a, ast.FormattedValue) and isinstance(a.value, ast.Name) and a.value.id == "year"
                and isinstance(b, ast.Constant) and re.match(r"^-\d\d-\d\d$", b.value)):
            mo, d = int(b.value[1:3]), int(b.value[4:6])
            return _call("date", _call("int", ast.Name("year", ast.Load())), _num(mo), _num(d))
    return None


def _time_literal(node: ast.expr) -> ast.expr | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        m = _HM.match(node.value)
        if m:
            return _call("time", *(_num(int(x)) for x in m.groups()))
    # f"{x // 60:02d}:{x % 60:02d}"  (minutes after midnight back to HH:MM)
    if isinstance(node, ast.JoinedStr):
        m = re.match(r"^f'\{(.+) // 60:02d\}:\{(.+) % 60:02d\}'$", ast.unparse(node))
        if m and m.group(1) == m.group(2):
            e = ast.parse(m.group(1), mode="eval").body
            return _call("time", ast.BinOp(e, ast.FloorDiv(), _num(60)), ast.BinOp(e, ast.Mod(), _num(60)))
    return None


class _Rewriter(ast.NodeTransformer):
    """Rewrites a string-world gold plan for a datetime world (see module doc). Types: ("list", R), ("rec", R),
    ("dt", kind), ("str",), or None."""

    def __init__(self, tools: dict[str, ToolSpec], records: set[str], cfg: dict, style: Any, probe: bool = False):
        self.tools = tools
        self.records = records
        self.cfg = cfg
        self.style = style  # rng for equivalent spellings (isoformat or strftime)
        self.probe = probe  # only detect whether the plan touches dates
        self.env: dict[str, Any] = {}
        self.touched = False
        self.classes: set[str] = set()

    # ---- types
    def kind_of_field(self, rec: str, attr: str) -> str | None:
        return self.cfg["fields"].get((rec, attr))

    def typ(self, node: ast.expr) -> Any:
        if isinstance(node, ast.Name):
            return self.env.get(node.id)
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in self.tools:
                ret = self.tools[f.id].returns
                m = re.match(r"^list\[(\w+)\]$", ret)
                if m and m.group(1) in self.records:
                    return ("list", m.group(1))
                if ret in self.records:
                    return ("rec", ret)
                if self.tools[f.id].canonical == "sys.today":
                    return ("str",)
                return None
            if isinstance(f, ast.Name) and f.id in ("date", "time", "datetime"):
                return ("dt", f.id)
            if isinstance(f, ast.Attribute):
                base = f.value
                if isinstance(base, ast.Name) and base.id in ("date", "datetime") and f.attr in ("fromisoformat", "strptime", "combine"):
                    return ("dt", "date" if base.id == "date" else "datetime")
                bt = self.typ(base)
                if bt and bt[0] == "dt":
                    if f.attr == "replace":
                        return bt
                    if f.attr in ("date", "time") and bt[1] == "datetime":
                        return ("dt", f.attr)
                    if f.attr in ("isoformat", "strftime"):
                        return ("str",)
            return None
        if isinstance(node, ast.Subscript):
            t = self.typ(node.value)
            if t and t[0] == "list":
                return ("rec", t[1])
            return None
        if isinstance(node, ast.ListComp):
            g = node.generators[0]
            t = self.typ(g.iter)
            if t and t[0] == "list" and isinstance(node.elt, ast.Name) and isinstance(g.target, ast.Name) \
                    and node.elt.id == g.target.id:
                return t
            return None
        if isinstance(node, ast.Attribute):
            t = self.typ(node.value)
            if t and t[0] == "rec":
                k = self.kind_of_field(t[1], node.attr)
                return ("dt", k) if k else None
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            lt, rt = self.typ(node.left), self.typ(node.right)
            if lt and lt[0] == "dt" and (
                    (isinstance(node.right, ast.Call) and getattr(node.right.func, "id", "") == "timedelta")
                    or rt == ("dt", "timedelta")):
                return lt
            if lt and rt and lt[0] == rt[0] == "dt" and isinstance(node.op, ast.Sub):
                return ("dt", "timedelta")
        return None

    # ---- conversions
    def as_kind(self, node: ast.expr, kind: str) -> ast.expr:
        """`node` (a string-world value) as a `kind` object."""
        t = self.typ(node)
        if t and t[0] == "dt":
            if t[1] == kind:
                return node
            if t[1] == "datetime" and kind in ("date", "time"):
                return _meth(node, kind)
            raise NotRewritable(f"{t[1]} where {kind} is needed")
        lit = _date_literal(node) if kind in ("date", "datetime") else _time_literal(node)
        if lit is not None:
            return lit
        if isinstance(node, ast.Constant):
            raise NotRewritable(f"literal {node.value!r} as {kind}")
        if kind == "date":
            return _meth(ast.Name("date", ast.Load()), "fromisoformat", node)
        if kind == "time":
            return _meth(_meth(ast.Name("datetime", ast.Load()), "strptime", node, ast.Constant("%H:%M")), "time")
        return _meth(ast.Name("datetime", ast.Load()), "fromisoformat", node)

    def as_text(self, node: ast.expr, kind: str) -> ast.expr:
        """A date/time object as the ISO text a string parameter documents."""
        if kind == "time":
            return _meth(node, "strftime", ast.Constant("%H:%M"))
        if kind == "datetime":
            return _meth(node, "strftime", ast.Constant("%Y-%m-%d"))
        return _meth(node, "isoformat") if self.style.random() < 0.5 else _meth(node, "strftime", ast.Constant("%Y-%m-%d"))

    # ---- statements (in order, so a reused name takes its latest type)
    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.classes.add(node.name)
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        node.value = self.visit(node.value)
        t = self.typ(node.value)
        for tg in node.targets:
            if isinstance(tg, ast.Name):
                if tg.id in DT_NAMES:
                    raise NotRewritable(f"plan assigns {tg.id}")
                self.env[tg.id] = t
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        node.iter = self.visit(node.iter)
        t = self.typ(node.iter)
        if isinstance(node.target, ast.Name):
            self.env[node.target.id] = ("rec", t[1]) if t and t[0] == "list" else None
        node.body = [self.visit(s) for s in node.body]
        return node

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        saved = dict(self.env)
        for g in node.generators:
            g.iter = self.visit(g.iter)
            t = self.typ(g.iter)
            if isinstance(g.target, ast.Name):
                self.env[g.target.id] = ("rec", t[1]) if t and t[0] == "list" else None
            g.ifs = [self.visit(x) for x in g.ifs]
        node.elt = self.visit(node.elt)
        self.env = saved  # comprehension variables do not leak into the enclosing scope
        return node

    # ---- expressions
    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        # int(X.split(':')[0]) * 60 + int(X.split(':')[1])  with X a time  ->  X.hour * 60 + X.minute
        m = re.match(r"^int\((.+)\.split\(':'\)\[0\]\) \* 60 \+ int\((.+)\.split\(':'\)\[1\]\)$", ast.unparse(node))
        if m and m.group(1) == m.group(2):
            x = ast.parse(m.group(1), mode="eval").body
            t = self.typ(x)
            if t and t[0] == "dt":
                x = self.visit(x)
                if t[1] == "datetime":
                    x = _meth(x, "time")
                elif t[1] != "time":
                    raise NotRewritable("minutes of a date")
                self.touched = True
                return ast.BinOp(ast.BinOp(ast.Attribute(x, "hour", ast.Load()), ast.Mult(), _num(60)), ast.Add(),
                                 ast.Attribute(x, "minute", ast.Load()))
        return self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        node = self.generic_visit(node)
        if len(node.ops) != 1:
            return node
        left, right, op = node.left, node.comparators[0], node.ops[0]
        lt, rt = self.typ(left), self.typ(right)
        ldt, rdt = bool(lt and lt[0] == "dt"), bool(rt and rt[0] == "dt")
        if not (ldt or rdt) or isinstance(op, (ast.In, ast.NotIn, ast.Is, ast.IsNot)):
            return node
        self.touched = True
        if ldt and rdt:
            if lt[1] == rt[1]:
                return node
            if {lt[1], rt[1]} == {"date", "datetime"}:
                left = _meth(left, "date") if lt[1] == "datetime" else left
                right = _meth(right, "date") if rt[1] == "datetime" else right
                return ast.Compare(left, [op], [right])
            raise NotRewritable(f"compare {lt[1]} with {rt[1]}")
        dts, other = (left, right) if ldt else (right, left)
        k = (lt if ldt else rt)[1]
        if k == "datetime":
            lit = _date_literal(other)
            # a datetime against the start of a day: < and >= mean the same as on dates
            strict_ok = (isinstance(op, ast.Lt) and ldt) or (isinstance(op, ast.GtE) and ldt) \
                or (isinstance(op, ast.Gt) and not ldt) or (isinstance(op, ast.LtE) and not ldt)
            if lit is not None and strict_ok:
                lit.func = ast.Name("datetime", ast.Load())
                other_new, dts_new = lit, dts
            else:
                other_new, dts_new = self.as_kind(other, "date"), _meth(dts, "date")
        else:
            other_new, dts_new = self.as_kind(other, k), dts
        return ast.Compare(dts_new, [op], [other_new]) if ldt else ast.Compare(other_new, [op], [dts_new])

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)
        f = node.func
        if not (isinstance(f, ast.Name) and f.id in self.tools):
            return node
        spec = self.tools[f.id]
        names = [p.name for p in spec.params]
        kws = [ast.keyword(names[i], a) for i, a in enumerate(node.args) if i < len(names)] + list(node.keywords)
        out = []
        for kw in kws:
            pk = self.cfg["params"].get((spec.canonical, kw.arg)) if kw.arg else None
            t = self.typ(kw.value)
            if pk and pk != "str":
                if not (t and t[0] == "dt" and t[1] == pk):
                    self.touched = True
                kw = ast.keyword(kw.arg, self.as_kind(kw.value, pk))
            elif t and t[0] == "dt" and t[1] in ("date", "time", "datetime"):
                self.touched = True
                kw = ast.keyword(kw.arg, self.as_text(kw.value, t[1]))
            out.append(kw)
        return ast.Call(node.func, [], out)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> ast.AST:
        node = self.generic_visit(node)
        t = self.typ(node.value)
        if t and t[0] == "dt" and node.format_spec is None and t[1] in ("time", "datetime"):
            self.touched = True
            spec = "%H:%M" if t[1] == "time" else "%Y-%m-%d"
            node.format_spec = ast.JoinedStr([ast.Constant(spec)])
        return node


def rewrite(plan: str, tools: tuple[ToolSpec, ...], records: set[str], cfg: dict, style: Any) -> tuple[str, bool]:
    """The datetime-world form of `plan`, and whether it touches a date or time at all. Raises NotRewritable."""
    tree = ast.parse(plan)
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):  # schema fields may be called `date` or `time`
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and node.id in DT_NAMES and isinstance(node.ctx, ast.Store):
                raise NotRewritable(f"plan assigns {node.id}")
    rw = _Rewriter({s.name: s for s in tools}, records, cfg, style)
    tree = rw.visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree), rw.touched


def _norm(line: str) -> str:
    try:
        return ast.unparse(ast.parse(line.strip()))
    except SyntaxError:  # a block header such as `else:`
        return line.strip()


def apply_subs(plan: str, subs: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]) -> str:
    """Replace runs of plan lines by their datetime-native forms (compared after normalising each line, so the
    plan may have been re-printed by date anchoring), keeping the run's indentation. Runs not found are left."""
    lines = plan.split("\n")
    for old, new in subs:
        want = [_norm(x) for x in old]
        norm = [_norm(x) for x in lines]
        for i in range(len(lines) - len(want) + 1):
            if norm[i:i + len(want)] == want:
                indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
                lines[i:i + len(want)] = [indent + x for x in new]
                break
    return "\n".join(lines)


def touches_dates(plan: str, tools: tuple[ToolSpec, ...], records: set[str]) -> bool:
    """Whether a plan reads or writes a date or time (a field or parameter that a datetime world types)."""
    kinds = field_kinds()
    cfg = {"fields": {(r, f): ks[0] for r, fs in kinds.items() for f, ks in fs.items()},
           "params": {(c, p): k for c, ps in _PARAMS.items() for p, k in ps.items()}}
    if any(s.canonical == "sys.today" and re.search(rf"\b{re.escape(s.name)}\(", plan) for s in tools):
        return True

    class _R:
        def random(self) -> float:
            return 0.0

    try:
        _, touched = rewrite(plan, tools, records, cfg, _R())
    except (NotRewritable, SyntaxError):
        return True
    return touched
