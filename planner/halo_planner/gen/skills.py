"""Planning skills a gold plan exercises, found by static analysis of the plan.

Used to compare what the held-out splits need with what `train` teaches (`skill_table`). Provenance is
tracked per variable as the set of tool domains its value came from (a tool call's domain, inherited
through assignment, indexing, iteration and comprehensions).
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Iterable

from halo_planner.contract import Task

SKILLS = {
    "profile_me": "resolves the user ('me', 'my name', 'my email') through the profile tool",
    "field_to_other_domain": "passes a record field (read from a tool, not extracted) into another domain's write tool",
    "field_copy": "passes a record field (not an id) into a write tool of the same domain",
    "cross_domain_flow": "uses a value from one domain's records to filter or query another domain",
    "extractor": "reads free text with query_ai_assistant",
    "time_math": "time arithmetic (HH:MM to minutes and back)",
    "argmin_argmax": "chooses one record by the smallest or largest value",
    "branch_on_empty": "branches on an empty result (and reports CANNOT_COMPLETE)",
    "skip_done": "skips records already in the target state (status checks before a write)",
    "count_or_sum": "counts or sums records for an answer",
    "loop_write": "writes inside a loop over matching records",
    "contact_lookup": "looks a person up in the address book",
    "profile_param": "passes the user's own name/email from the profile tool into a write argument",
    "profile_filter": "filters records against the user's own name/email from the profile tool",
    "assign_by_lookup": "in a loop, writes a person's email/id that was looked up by name (hand-over / reassign)",
    "cross_time_argmin": "time arithmetic on one domain's record filters another domain's records, then a minimum",
    "no_date_tool": "works without a current-date tool: dates come from the request (train/dev worlds)",
    "datetime_values": "handles date/time/datetime objects (datetime-typed world): constructors, comparisons, "
                       "timedelta, strftime/isoformat, fromisoformat/strptime",
    "role_implied_me": "a person parameter documented only by role, a first-person request: the profile fills it",
    "role_named_other": "the same kind of parameter with someone else named: that person, not the profile",
    "conversion": "a 'turn/make/save/convert X into Y' request done as read-then-create",
    "copy_field": "copies a record's text or field into a write as asked (graded on the whole text)",
    "literal_address": "uses the address the request gives although a contacts tool is present",
    "documented_convention": "follows a unit, bound, default order or code format stated only in the documentation "
                             "(the plan for the everyday reading fails)",
}
_LOOKUPS = {"contacts.search", "proc.others"}
_NO_COPY = {"id"}


def _state_fields() -> frozenset[str]:
    from halo_planner.gen.families.proc import FLAG_FIELDS

    return FLAG_FIELDS


def _domain(canonical: str) -> str | None:
    d = canonical.split(".")[0]
    return None if d == "sys" else d


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


class _Analyzer(ast.NodeVisitor):
    def __init__(self, tools: dict[str, tuple[str, str]]):
        self.tools = tools  # name -> (canonical, effect)
        self.prov: dict[str, set[str]] = {}
        self.skills: set[str] = set()
        self.loop_depth = 0

    def _calls(self, node: ast.AST) -> list[tuple[str, str]]:
        out = []
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in self.tools:
                out.append(self.tools[n.func.id])
        return out

    def _prov_of(self, node: ast.AST) -> set[str]:
        doms: set[str] = set()
        for canon, _ in self._calls(node):
            d = _domain(canon)
            if d:
                doms.add(d)
            if canon == "sys.me":
                doms.add("profile")
            if canon in _LOOKUPS:
                doms.add("lookup")
        for name in _names(node):
            doms |= self.prov.get(name, set())
        return doms

    def _bind(self, target: ast.AST, doms: set[str]) -> None:
        for n in ast.walk(target):
            if isinstance(n, ast.Name):
                self.prov[n.id] = set(doms)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        doms = self._prov_of(node.value)
        if any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "query_ai_assistant" for n in ast.walk(node.value)):
            doms = {"llm"}  # an extractor result, not a record read from a tool
        for t in node.targets:
            self._bind(t, doms)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.generic_visit(node)
        self._bind(node.target, self._prov_of(node.value) | self._prov_of(node.target))

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._bind(node.target, self._prov_of(node.iter))
        self.loop_depth += 1
        for s in node.body:
            self.visit(s)
        self.loop_depth -= 1

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self._bind(node.target, self._prov_of(node.iter))
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        for g in node.generators:
            self.visit(g)
        self.visit(node.elt)
        self._mixed(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        self.generic_visit(node)
        sides = [node.left, *node.comparators]
        doms = [self._prov_of(s) for s in sides]
        if any("profile" in d for d in doms):
            self.skills.add("profile_filter")
        doms = [d - {"profile", "lookup", "llm"} for d in doms]
        nonempty = [d for d in doms if d]
        if len(nonempty) >= 2 and not set.intersection(*nonempty):
            self.skills.add("cross_domain_flow")
        for s in sides:
            if isinstance(s, ast.Attribute) and (s.attr == "status" or s.attr in _state_fields()):
                self.skills.add("skip_done")
        for n in ast.walk(node):
            if isinstance(n, ast.Attribute) and isinstance(node.ops[0], (ast.Lt, ast.Gt)) and isinstance(
                    sides[-1], ast.Attribute) and isinstance(sides[0], ast.Attribute) and sides[0].attr == sides[-1].attr:
                self.skills.add("argmin_argmax")

    def _mixed(self, node: ast.AST) -> None:
        pass

    def visit_If(self, node: ast.If) -> None:
        test = node.test
        is_empty = (isinstance(test, ast.Compare) and isinstance(test.left, ast.Call)
                    and isinstance(test.left.func, ast.Name) and test.left.func.id == "len"
                    and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value == 0)
        is_empty |= isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
        if is_empty or (isinstance(test, ast.BoolOp) and any(
                isinstance(v, ast.Compare) and isinstance(v.left, ast.Call) and getattr(v.left.func, "id", "") == "len"
                for v in test.values)):
            body = ast.unparse(ast.Module(body=node.body, type_ignores=[]))
            if "CANNOT_COMPLETE" in body:
                self.skills.add("branch_on_empty")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        f = node.func
        if isinstance(f, ast.Name):
            if f.id == "query_ai_assistant":
                self.skills.add("extractor")
            if f.id in ("min", "max"):
                self.skills.add("argmin_argmax")
            if f.id in ("sum", "len"):
                pass
            if f.id in self.tools:
                canon, effect = self.tools[f.id]
                if canon == "sys.me":
                    self.skills.add("profile_me")
                if canon == "contacts.search":
                    self.skills.add("contact_lookup")
                if effect == "write":
                    if self.loop_depth:
                        self.skills.add("loop_write")
                    wd = _domain(canon)
                    for kw in node.keywords:
                        src_all = self._prov_of(kw.value)
                        if "profile" in src_all:
                            self.skills.add("profile_param")
                        if "lookup" in src_all and self.loop_depth and kw.arg not in ("id",) and not kw.arg.endswith("_id"):
                            self.skills.add("assign_by_lookup")
                        for n in ast.walk(kw.value):
                            if isinstance(n, ast.Attribute) and isinstance(n.value, (ast.Name, ast.Subscript)):
                                base = n.value
                                while isinstance(base, ast.Subscript):
                                    base = base.value
                                if not isinstance(base, ast.Name) or n.attr in _NO_COPY:
                                    continue
                                src = self.prov.get(base.id, set())
                                if "llm" in src:
                                    continue
                                src = src - {"profile", "lookup"}
                                if src and wd not in src:
                                    self.skills.add("field_to_other_domain")
                                elif src and wd in src and n.attr not in ("email", "iban"):
                                    self.skills.add("field_copy")
                elif canon.split(".")[1] in ("search", "list", "flights", "hotels", "transactions") or effect == "read":
                    wd = _domain(canon)
                    for a in [*node.args, *[k.value for k in node.keywords]]:
                        src = self._prov_of(a)
                        if src and wd and wd not in src and src != {"contacts"}:
                            self.skills.add("cross_domain_flow")


def skills_of(task: Task) -> set[str]:
    tools = {s.name: (s.canonical, s.effect) for s in task.tool_specs}
    try:
        tree = ast.parse(task.gold_plan)
    except SyntaxError:  # pragma: no cover
        return set()
    a = _Analyzer(tools)
    a.visit(tree)
    plan = task.gold_plan
    if re.search(r"""split\(['"]:['"]\)""", plan) and "* 60" in plan:
        a.skills.add("time_math")
    if re.search(r"timedelta\(|\.hour \* 60|\.combine\(", plan):  # the same arithmetic in a datetime world
        a.skills.add("time_math")
    if "sum([" in plan or "len(" in plan and ("print(" in plan or "body=" in plan or "content=" in plan):
        if any(t in task.tags for t in ("aggregate",)) or "sum([" in plan:
            a.skills.add("count_or_sum")
    if {"time_math", "cross_domain_flow", "argmin_argmax"} <= a.skills:
        a.skills.add("cross_time_argmin")
    if task.kind == "insufficient":
        a.skills.discard("branch_on_empty")
    for tag, skill in (("role:me", "role_implied_me"), ("role:named", "role_named_other"), ("conversion", "conversion"),
                       ("copy:field", "copy_field"), ("literal_address", "literal_address")):
        if tag in task.tags and task.kind == "normal":
            a.skills.add(skill)
    if "dates:no_date_tool" in task.tags:
        a.skills.add("no_date_tool")
    if "datetime_world" in task.tags:
        a.skills.add("datetime_values")
    if any(x.startswith("convention:") for x in task.tags):  # verified at generation (naive plan fails)
        a.skills.add("documented_convention")
    return a.skills


def skill_table(tasks: Iterable[Task]) -> Counter[str]:
    c: Counter[str] = Counter()
    for t in tasks:
        c.update(skills_of(t))
    return c
