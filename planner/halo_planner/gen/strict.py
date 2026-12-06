"""Strict tool variants (train and dev only).

Many real APIs raise instead of returning an empty list. A strict search or lookup raises
`ValueError("No emails found.")` when nothing matches, and `ValueError` for an invalid argument (an
unknown folder or category, a date range that ends before it starts). Its description says so. A share of
train and dev tasks gets strict variants of the search tools its gold plan uses; the test splits keep
the documented lenient behaviour.

The gold plan never trips a strict tool: only tools whose every call in the gold run returned a non-empty
result are made strict. The data builder can build repair rows from plans that do trip them; it finds
the strict tools of a task with `strict_tools(task)` (tags `strict:<canonical>`).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from typing import Any

from halo_planner.contract import Task
from halo_planner.gen.world import BoundTool, ToolDef, WorldFactory

# canonical -> what is reported missing
STRICTABLE = {
    "mail.search": "emails", "cal.search": "events", "cal.list": "events", "files.search": "files",
    "files.list": "files", "contacts.search": "contacts", "shop.search": "products", "shop.orders": "orders",
    "pay.transactions": "transactions", "pay.bills": "bills", "pay.payees": "payees",
    "pay.scheduled": "scheduled payments", "proc.list": "records",
}


def _check_args(canonical: str, w: Any, kw: dict) -> None:
    if canonical == "files.list" and kw.get("folder"):
        folders = {f["folder"].casefold() for f in w.state["files"]}
        if str(kw["folder"]).casefold() not in folders:
            raise ValueError(f"Unknown folder {kw['folder']!r}.")
    if canonical == "shop.search" and kw.get("category"):
        from halo_planner.gen.world import words

        cats = {frozenset(words(p["category"])) for p in w.state["products"]}
        if frozenset(words(kw["category"])) not in cats:
            raise ValueError(f"Unknown category {kw['category']!r}.")
    if canonical in ("cal.list", "pay.transactions"):
        a, b = kw.get("start_date"), kw.get("end_date")
        if isinstance(a, str) and isinstance(b, str) and len(a) == len(b) == 10 and a[4] == "-" and b < a:
            raise ValueError("end_date is before start_date.")


def strict_variant(td: ToolDef) -> ToolDef:
    noun = STRICTABLE[td.canonical]
    base = td.op

    def op(w: Any, **kw: Any) -> Any:
        _check_args(td.canonical, w, kw)
        out = base(w, **kw)
        if isinstance(out, list) and not out:
            raise ValueError(f"No {noun} found.")
        return out

    doc = (f" Strict: raises ValueError ('No {noun} found.') when nothing matches, instead of returning an empty "
           "list, and ValueError for an invalid argument.")
    return replace(td, op=op, description=td.description + doc)


def strict_tools(task: Task) -> set[str]:
    """Names (as the model sees them) of the tools in `task` that raise on empty results."""
    strict = {t[7:] for t in task.tags if t.startswith("strict:")}
    return {s.name for s in task.tool_specs if s.canonical in strict}


def _empty_calls(task: Task) -> dict[str, bool]:
    """canonical -> whether any call of that tool in the gold run returned an empty list or raised."""
    from halo_planner.gen.executor import _record_classes, run_reference
    from halo_planner.gen.oracle import OracleExtractor

    world = task.new_world()
    canon = {s.name: s.canonical for s in task.tool_specs}
    seen: dict[str, bool] = defaultdict(bool)

    class Recording:
        def functions(self) -> dict:
            def wrap(name: str, fn: Any) -> Any:
                def call(*a: Any, **k: Any) -> Any:
                    try:
                        out = fn(*a, **k)
                    except Exception:
                        seen[canon[name]] = True
                        raise
                    seen[canon[name]] |= isinstance(out, list) and not out
                    seen.setdefault(canon[name], False)
                    return out

                return call

            return {n: wrap(n, f) for n, f in world.functions().items()}

        def snapshot(self) -> dict:
            return world.snapshot()

    run_reference(task.gold_plan, Recording(), task.tool_specs, OracleExtractor(world), _record_classes(task))
    return dict(seen)


def make_strict(task: Task) -> Task | None:
    """`task` with strict variants of every searchable tool the gold plan never sees empty, or None."""
    f: WorldFactory = task.new_world  # type: ignore[assignment]
    seen = _empty_calls(task)
    chosen = {bt.tool.canonical for bt in f.tools if bt.tool.canonical in STRICTABLE and not seen.get(bt.tool.canonical)}
    if not chosen:
        return None
    tools = tuple(BoundTool(bt.name, strict_variant(bt.tool)) if bt.tool.canonical in chosen else bt for bt in f.tools)
    nf = WorldFactory(json.loads(f._state_json), tools, f.quirks, f.texts, f.injected, f.city_of, f.spec)
    for attr in ("wording_seed", "recipe", "salt", "entities", "naive_plan", "dt"):
        if hasattr(f, attr):
            setattr(nf, attr, getattr(f, attr))
    specs = tuple(bt.tool.spec(bt.name, f.quirks) for bt in tools)
    if getattr(f, "dt", None):  # a datetime world keeps its documented parameter types
        from halo_planner.gen.dtworld import tool_spec

        specs = tuple(tool_spec(s, f.dt) for s in specs)
    tags = tuple(sorted({*task.tags, "strict_tools", *(f"strict:{c}" for c in chosen)}))
    return replace(task, tool_specs=specs, new_world=nf, tags=tags)
