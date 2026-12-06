"""Controlled breakages of gold plans: candidate edits, one family per error the runtime can raise.

A `Candidate` is a set of text edits to the gold plan's source, all inside one top-level
statement (or a short run of them), plus the error types the edit is expected to produce. Edits
are spliced into the original text by byte offset, so the rest of the plan stays verbatim.
Nothing here runs anything: `repair.py` runs each broken plan on the real runtime and keeps the
candidate only if it fails the way it was meant to and the continuation passes the grader.
"""

from __future__ import annotations

import ast
import dataclasses
import keyword
import re
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from halo_planner.contract import EXTRACTOR_NAME, Task, ToolSpec
from halo_planner.gen.world import TOOLS

# --------------------------------------------------------------------------------------
# source with byte-offset edits
# --------------------------------------------------------------------------------------


class Source:
    def __init__(self, code: str):
        self.code = code
        self.raw = code.encode()
        self.tree = ast.parse(code)
        offs = [0]
        for line in self.raw.split(b"\n"):
            offs.append(offs[-1] + len(line) + 1)
        self.line_off = offs
        self.stmts = list(self.tree.body)
        self._owner: dict[int, int] = {}
        for i, st in enumerate(self.stmts):
            for n in ast.walk(st):
                self._owner[id(n)] = i

    def pos(self, lineno: int, col: int) -> int:
        return self.line_off[lineno - 1] + col

    def span(self, node: ast.AST) -> tuple[int, int]:
        return self.pos(node.lineno, node.col_offset), self.pos(node.end_lineno, node.end_col_offset)  # type: ignore[attr-defined]

    def seg(self, node: ast.AST) -> str:
        s, e = self.span(node)
        return self.raw[s:e].decode()

    def stmt_of(self, node: ast.AST) -> int:
        return self._owner[id(node)]

    def apply(self, edits: list[tuple[int, int, str]]) -> str:
        raw = self.raw
        for s, e, text in sorted(edits, key=lambda x: -x[0]):
            raw = raw[:s] + text.encode() + raw[e:]
        return raw.decode()

    def stmt_start(self, i: int) -> int:
        return self.pos(self.stmts[i].lineno, 0)

    def indent_of(self, node: ast.AST) -> str:
        return " " * node.col_offset  # type: ignore[attr-defined]


@dataclass
class Candidate:
    kind: str
    stmt: int  # first gold top-level statement the edit touches (an insert goes before it)
    edits: list[tuple[int, int, str]]
    expect: tuple[str, ...] = ()  # allowed error type names; empty = any error
    note: str = ""
    last: int | None = None  # last gold statement replaced (default: `stmt`)
    whole: bool = False  # nothing can run (syntax error): the repair target is the whole plan
    needs_class_before: bool = False
    # Data-caused failures: the plan is valid code and the API use is right; the data breaks it.
    data: bool = False
    # The failing statement may be any later one (the defect is in what an earlier call returned);
    # `stmt` is where the target restarts, because the statements from there on must be re-run.
    relaxed: bool = False
    # Edits (on the gold source) and a line that turn the gold plan into the taught reply, for the
    # cases where the reply is not the gold text itself (a lookup instead of a guessed year).
    target_edits: list[tuple[int, int, str]] = field(default_factory=list)
    target_prefix: str = ""
    # Does the data the defect acts on come from a tool with untrusted output (so the error is redacted)?
    untrusted: bool | None = None

    @property
    def last_stmt(self) -> int:
        return self.stmt if self.last is None else self.last


@dataclass
class Ctx:
    task: Task
    src: Source
    specs: dict[str, ToolSpec]
    record_names: set[str]
    record_fields: set[str]
    kinds: dict[str, str] = field(default_factory=dict)
    rng: object = None

    @property
    def tool_names(self) -> set[str]:
        return set(self.specs)


def make_ctx(task: Task, rng, plan: str | None = None) -> Ctx:
    """Context for breaking `plan` (default: the task's gold plan; a camel-layout row passes its own)."""
    specs = {s.name: s for s in task.tool_specs}
    ctx = Ctx(
        task=task,
        src=Source(plan if plan is not None else task.gold_plan),
        specs=specs,
        record_names={r.name for r in task.record_specs},
        record_fields={f.name for r in task.record_specs for f in r.fields},
        rng=rng,
    )
    ctx.kinds = _var_kinds(ctx)
    return ctx


def _var_kinds(ctx: Ctx) -> dict[str, str]:
    kinds: dict[str, str] = {}
    tree = ctx.src.tree
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = node.value
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in ctx.specs:
                r = ctx.specs[v.func.id].returns
                kinds[node.targets[0].id] = (
                    "list" if r.startswith("list[") else "record" if r in ctx.record_names else "scalar"
                )
            elif isinstance(v, ast.ListComp):
                kinds.setdefault(node.targets[0].id, "list")
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and isinstance(node.iter, ast.Name):
            if kinds.get(node.iter.id) == "list":
                kinds[node.target.id] = "item"
        if isinstance(node, ast.comprehension) and isinstance(node.target, ast.Name):
            if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id in ctx.specs:
                if ctx.specs[node.iter.func.id].returns.startswith("list["):
                    kinds[node.target.id] = "item"
            elif isinstance(node.iter, ast.Name) and kinds.get(node.iter.id) == "list":
                kinds[node.target.id] = "item"
    return kinds


# --------------------------------------------------------------------------------------
# naming helpers
# --------------------------------------------------------------------------------------

VERB_SYN = {
    "search": ["find", "lookup", "query"],
    "find": ["search", "lookup"],
    "get": ["fetch", "read", "load"],
    "fetch": ["get", "load"],
    "list": ["get", "show", "fetch"],
    "send": ["post", "compose", "email"],
    "create": ["add", "make", "new"],
    "cancel": ["delete", "remove"],
    "delete": ["remove", "cancel", "erase"],
    "update": ["edit", "change", "modify"],
    "read": ["get", "open", "fetch"],
    "move": ["relocate", "transfer"],
    "share": ["grant", "give"],
    "forward": ["fwd", "pass_on"],
    "reply": ["respond", "answer"],
    "archive": ["store", "file"],
    "place": ["make", "submit"],
    "return": ["refund", "send_back"],
    "add": ["create", "append"],
    "mark": ["set", "flag"],
    "order": ["buy", "purchase"],
    "transfer": ["send", "pay"],
    "pay": ["send", "transfer"],
}

KW_SYN = {
    "query": ["q", "search", "text", "keyword"],
    "sender": ["from_address", "from_email", "author", "sender_email"],
    "email_id": ["id", "message_id", "mail_id", "email"],
    "recipients": ["to", "recipient", "emails", "to_emails"],
    "subject": ["title", "topic"],
    "body": ["text", "content", "message"],
    "cc": ["cc_emails", "copy_to"],
    "start_date": ["start", "from_date", "date_from", "begin"],
    "end_date": ["end", "to_date", "date_to", "until"],
    "file_id": ["id", "fid", "file"],
    "folder": ["path", "directory", "folder_name"],
    "label": ["tag", "name", "labels"],
    "title": ["name", "summary", "subject"],
    "date": ["day", "when", "on"],
    "start": ["start_time", "begin", "from_time"],
    "end": ["end_time", "finish", "to_time"],
    "attendees": ["guests", "participants", "invitees"],
    "location": ["place", "where", "room"],
    "event_id": ["id", "event"],
    "emails": ["attendees", "addresses", "guests"],
    "amount": ["value", "sum", "total"],
    "iban": ["account", "to_iban", "recipient_iban", "account_number"],
    "reference": ["ref", "note", "memo", "description"],
    "payment_id": ["id", "scheduled_payment_id", "payment"],
    "product_id": ["id", "item_id", "product", "sku"],
    "quantity": ["qty", "count", "number"],
    "order_id": ["id", "order"],
    "reason": ["note", "message", "why"],
    "category": ["type", "kind"],
    "limit": ["max_results", "n", "count"],
    "contact_id": ["id", "contact"],
    "phone": ["phone_number", "telephone", "tel"],
    "permission": ["access", "role", "level"],
    "note": ["message", "comment", "text"],
    "email": ["email_address", "address", "mail"],
    "name": ["title", "full_name"],
    "content": ["text", "body", "data"],
    "unread_only": ["unread", "only_unread", "is_unread"],
    "read": ["is_read", "mark_read", "status"],
    "status": ["state"],
    "day": ["day_of_month", "date"],
}

FIELD_SYN = {
    "body": ["content", "text", "message"],
    "sender": ["from_address", "from_email", "author"],
    "sender_name": ["from_name", "author_name"],
    "subject": ["title", "topic"],
    "date": ["created", "timestamp", "day"],
    "recipients": ["to", "recipient"],
    "id": ["uid", "key", "identifier"],
    "title": ["name", "summary", "subject"],
    "start": ["start_time", "begin"],
    "end": ["end_time", "finish"],
    "location": ["place", "where"],
    "attendees": ["guests", "participants"],
    "name": ["title", "full_name", "label"],
    "email": ["email_address", "address", "mail"],
    "phone": ["phone_number", "tel"],
    "size_kb": ["size", "bytes", "size_mb"],
    "folder": ["path", "directory"],
    "amount": ["value", "sum", "total"],
    "iban": ["account", "account_number"],
    "counterparty": ["payee", "name", "merchant"],
    "category": ["type", "kind"],
    "price": ["cost", "amount", "total"],
    "stock": ["quantity", "available", "in_stock"],
    "rating": ["stars", "score"],
    "product_id": ["product", "item_id", "id"],
    "status": ["state"],
    "quantity": ["qty", "count"],
    "text": ["body", "content", "comment"],
    "total": ["amount", "price", "sum"],
    "due": ["due_date", "deadline"],
    "payee": ["name", "recipient"],
    "reference": ["ref", "note"],
    "note": ["description", "memo"],
    "day": ["date", "day_of_month"],
    "permission": ["access", "role"],
    "read": ["is_read", "seen"],
    "labels": ["tags", "label"],
    "cc": ["copy"],
}


def _ident(s: str) -> bool:
    return s.isidentifier() and not keyword.iskeyword(s)


def wrong_tool_names(spec: ToolSpec, ctx: Ctx) -> list[str]:
    taken = ctx.tool_names | {"print", "len", "sorted", "sum", "min", "max", "str", "int", "float", "list", "set", "dict"}
    out: list[str] = []
    td = TOOLS.get(spec.canonical)
    if td is not None and td.names[0] != spec.name:
        out.append(td.names[0])  # the unaliased name, used by a model that trusted habit over the stubs
    toks = spec.name.split("_")
    last = toks[-1]
    plural = last[:-1] if last.endswith("s") and len(last) > 3 else last + "s"
    out.append("_".join([*toks[:-1], plural]))
    for syn in VERB_SYN.get(toks[0], []):
        out.append("_".join([syn, *toks[1:]]))
    if len(toks) > 1:
        out.append("_".join([*toks[1:], toks[0]]))
        out.append(toks[0] + "".join(t.capitalize() for t in toks[1:]))
    return [n for n in dict.fromkeys(out) if n not in taken and _ident(n)]


def wrong_kw_names(spec: ToolSpec, kw: str) -> list[str]:
    own = {p.name for p in spec.params}
    out = list(KW_SYN.get(kw, []))
    if kw.endswith("_id"):
        out += ["id", kw[:-3]]
    out += [kw + "s" if not kw.endswith("s") else kw[:-1], kw[0]]
    return [n for n in dict.fromkeys(out) if n not in own and _ident(n)]


def wrong_fields(attr: str, ctx: Ctx) -> list[str]:
    out = list(FIELD_SYN.get(attr, []))
    out.append(attr + "_text" if attr not in ("id",) else "uid")
    return [n for n in dict.fromkeys(out) if n not in ctx.record_fields and _ident(n)]


# --------------------------------------------------------------------------------------
# candidate generators
# --------------------------------------------------------------------------------------

Gen = Callable[[Ctx], Iterator[Candidate]]


def _tool_calls(ctx: Ctx) -> Iterator[ast.Call]:
    for node in ast.walk(ctx.src.tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ctx.specs:
            yield node


def g_tool_name(ctx: Ctx) -> Iterator[Candidate]:
    for call in _tool_calls(ctx):
        names = wrong_tool_names(ctx.specs[call.func.id], ctx)
        if not names:
            continue
        w = ctx.rng.choice(names)
        s, e = ctx.src.span(call.func)
        yield Candidate("tool_name", ctx.src.stmt_of(call), [(s, e, w)], ("NameError",), f"{call.func.id}->{w}")


def g_kwarg_name(ctx: Ctx) -> Iterator[Candidate]:
    for call in _tool_calls(ctx):
        spec = ctx.specs[call.func.id]
        for kw in call.keywords:
            if kw.arg is None:
                continue
            names = wrong_kw_names(spec, kw.arg)
            if not names:
                continue
            w = ctx.rng.choice(names)
            s, e = ctx.src.span(kw.value)
            # the keyword name sits just before its value: "name=" ; find it backwards from value start
            kstart = ctx.src.raw.rfind(kw.arg.encode(), 0, s)
            yield Candidate(
                "kwarg_name", ctx.src.stmt_of(call), [(kstart, kstart + len(kw.arg), w)], ("TypeError", "ValidationError"), f"{kw.arg}->{w}"
            )


def _call_without_kw(ctx: Ctx, call: ast.Call, drop: ast.keyword) -> tuple[int, int, str]:
    parts = [ctx.src.seg(a) for a in call.args] + [
        ctx.src.seg(k.value) if k.arg is None else f"{k.arg}={ctx.src.seg(k.value)}" for k in call.keywords if k is not drop
    ]
    s, e = ctx.src.span(call)
    return s, e, f"{ctx.src.seg(call.func)}({', '.join(parts)})"


def g_kwarg_missing(ctx: Ctx) -> Iterator[Candidate]:
    for call in _tool_calls(ctx):
        spec = ctx.specs[call.func.id]
        required = {p.name for p in spec.params if p.required}
        for kw in call.keywords:
            if kw.arg in required:
                yield Candidate(
                    "kwarg_missing", ctx.src.stmt_of(call), [_call_without_kw(ctx, call, kw)], ("TypeError", "ValidationError"), f"drop {kw.arg}"
                )


def g_arg_value(ctx: Ctx) -> Iterator[Candidate]:
    for call in _tool_calls(ctx):
        spec = ctx.specs[call.func.id]
        ptype = {p.name: p.type for p in spec.params}
        for kw in call.keywords:
            t = ptype.get(kw.arg or "", "")
            s, e = ctx.src.span(kw.value)
            seg = ctx.src.seg(kw.value)
            if t.startswith("list[") and isinstance(kw.value, ast.List) and len(kw.value.elts) == 1:
                yield Candidate("arg_value", ctx.src.stmt_of(call), [(s, e, ctx.src.seg(kw.value.elts[0]))], (), f"{kw.arg}: list->scalar")
            elif t in ("int", "float") and not isinstance(kw.value, ast.Constant | ast.JoinedStr):
                yield Candidate("arg_value", ctx.src.stmt_of(call), [(s, e, f"str({seg})")], (), f"{kw.arg}: number->str")
            elif t == "str" and isinstance(kw.value, ast.Name | ast.Attribute | ast.Subscript):
                yield Candidate("arg_value", ctx.src.stmt_of(call), [(s, e, f"[{seg}]")], (), f"{kw.arg}: str->list")


def g_field_name(ctx: Ctx) -> Iterator[Candidate]:
    for node in ast.walk(ctx.src.tree):
        if isinstance(node, ast.Attribute) and node.attr in ctx.record_fields and isinstance(node.ctx, ast.Load):
            if not isinstance(node.value, ast.Name | ast.Subscript):
                continue
            names = wrong_fields(node.attr, ctx)
            if not names:
                continue
            w = ctx.rng.choice(names)
            _, e = ctx.src.span(node)
            yield Candidate("field_name", ctx.src.stmt_of(node), [(e - len(node.attr), e, w)], ("AttributeError",), f"{node.attr}->{w}")


def g_shape(ctx: Ctx) -> Iterator[Candidate]:
    for node in ast.walk(ctx.src.tree):
        # list used as a record: xs[0].f -> xs.f
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
            and isinstance(node.value.slice, ast.Constant)
            and node.value.slice.value == 0
            and ctx.kinds.get(node.value.value.id) == "list"
        ):
            s, e = ctx.src.span(node.value)
            yield Candidate("shape", ctx.src.stmt_of(node), [(s, e, node.value.value.id)], ("AttributeError",), "list used as one record")
        # one record used as a list or a dict
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and isinstance(node.ctx, ast.Load):
            k = ctx.kinds.get(node.value.id)
            s, e = ctx.src.span(node)
            name = node.value.id
            if k == "record":
                yield Candidate("shape", ctx.src.stmt_of(node), [(s, e, f"{name}[0].{node.attr}")], ("TypeError",), "record indexed like a list")
            if k in ("record", "item") and node.attr in ctx.record_fields:
                yield Candidate("shape", ctx.src.stmt_of(node), [(s, e, f"{name}['{node.attr}']")], ("TypeError",), "record indexed like a dict")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "len"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
            and ctx.kinds.get(node.args[0].id) == "record"
        ):
            pass  # `len(record)` is not in gold plans; the cases above cover record misuse


IMPORTS = [  # no datetime here: our prompts either say there is none or list it, and a wrong import must not blur that
    "import re",
    "import json",
    "import math",
    "from typing import List, Optional",
    "import statistics",
    "import collections",
    "import itertools",
    "import string",
]


def g_import(ctx: Ctx) -> Iterator[Candidate]:
    n = len(ctx.src.stmts)
    for i in range(n):
        text = ctx.rng.choice(IMPORTS)
        yield Candidate("import", i, [(ctx.src.stmt_start(i),) * 2 + (text + "\n",)], ("SyntaxError",), text)


MINUTES = re.compile(r'int\((\w+(?:\.\w+)?)\.split\(":"\)\[0\]\) \* 60 \+ int\(\1\.split\(":"\)\[1\]\)')


def g_def(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    for i, st in enumerate(src.stmts):
        text = src.seg(st)
        if MINUTES.search(text):
            s0 = src.stmt_start(i)
            edits = [(s0, s0, 'def to_minutes(t):\n    return int(t.split(":")[0]) * 60 + int(t.split(":")[1])\n')]
            for m in MINUTES.finditer(text):
                a = src.span(st)[0] + len(text[: m.start()].encode())
                b = src.span(st)[0] + len(text[: m.end()].encode())
                edits.append((a, b, f"to_minutes({m.group(1)})"))
            yield Candidate("def", i, edits, ("SyntaxError",), "def to_minutes")
        for node in ast.walk(st):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and isinstance(node.slice, ast.Constant)
                and node.slice.value == 0
                and ctx.kinds.get(node.value.id) == "list"
            ):
                s0 = src.stmt_start(i)
                s, e = src.span(node)
                yield Candidate(
                    "def",
                    i,
                    [(s0, s0, "def first(items):\n    return items[0]\n"), (s, e, f"first({node.value.id})")],
                    ("SyntaxError",),
                    "def first",
                )
                break


HANDLERS = [
    ("except Exception as e:", 'print(f"Something went wrong: {e}")'),
    ("except Exception:", 'print("The request failed.")'),
    ("except Exception as e:", 'print("Error: " + str(e))'),
    ("except:", 'print("That did not work.")'),
]


def g_try(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    for i, st in enumerate(src.stmts):
        if isinstance(st, ast.ClassDef):
            continue
        if not any(True for n in ast.walk(st) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ctx.specs):
            continue
        s, e = src.span(st)
        body = "\n".join("    " + ln if ln else ln for ln in src.seg(st).split("\n"))
        head, handler = ctx.rng.choice(HANDLERS)
        yield Candidate("try", i, [(s, e, f"try:\n{body}\n{head}\n    {handler}")], ("SyntaxError",), "try/except")


def g_while(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    for i, st in enumerate(src.stmts):
        if isinstance(st, ast.For) and isinstance(st.target, ast.Name) and isinstance(st.iter, ast.Name) and not st.orelse:
            body_s = src.pos(st.body[0].lineno, 0)
            s, e = src.span(st)
            head_end = body_s
            seq, var = st.iter.id, st.target.id
            idx = "i" if "i" not in {n.id for n in ast.walk(st) if isinstance(n, ast.Name)} else "k"
            new_head = f"{idx} = 0\nwhile {idx} < len({seq}):\n    {var} = {seq}[{idx}]\n"
            tail = f"\n    {idx} += 1"
            body_text = src.raw[head_end:e].decode()
            yield Candidate("while", i, [(s, e, new_head + body_text + tail)], ("SyntaxError",), "for->while")


def _writes_in(ctx: Ctx, node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ctx.specs and ctx.specs[n.func.id].effect == "write"
        for n in ast.walk(node)
    )


def g_break(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    for i, st in enumerate(src.stmts):
        if not isinstance(st, ast.For) or st.orelse:
            continue
        ind = " " * (st.body[-1].col_offset)
        word = ctx.rng.choice(["break", "break", "continue"])
        if not _writes_in(ctx, st):
            _, e = src.span(st)
            yield Candidate("break", i, [(e, e, f"\n{ind}{word}")], ("SyntaxError",), f"{word} in read-only loop")
        elif isinstance(st.body[0], ast.If) and len(st.body) == 1 and not st.body[0].orelse:
            iff = st.body[0]
            test = src.seg(iff.test)
            body_s = src.pos(iff.body[0].lineno, 0)
            head_s = src.pos(iff.lineno, 0)
            inner = src.raw[body_s : src.span(iff)[1]].decode()
            dedented = "\n".join(ln[4:] if ln.startswith("    ") else ln for ln in inner.split("\n"))
            ind0 = " " * iff.col_offset
            guard = f"{ind0}if not ({test}):\n{ind0}    continue\n"
            yield Candidate("break", i, [(head_s, src.span(iff)[1], guard + dedented)], ("SyntaxError",), "guard with continue")


def g_genexp(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    for node in ast.walk(src.tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("sum", "len", "any", "all", "min", "max", "sorted", "set", "list", "tuple")
            and node.args
            and isinstance(node.args[0], ast.ListComp)
        ):
            lc = node.args[0]
            seg = src.seg(lc)
            inner = seg[1:-1]
            if len(node.args) > 1 or node.keywords:
                inner = f"({inner})"
            s, e = src.span(lc)
            yield Candidate("genexp", src.stmt_of(node), [(s, e, inner)], (), f"{node.func.id}(generator)")


def g_append(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    for node in ast.walk(src.tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.ListComp)
            and len(node.value.generators) == 1
            and not node.value.generators[0].is_async
        ):
            gen = node.value.generators[0]
            tgt = node.targets[0].id
            var = src.seg(gen.target)
            ind = src.indent_of(node)
            lines = [f"{tgt} = []", f"for {var} in {src.seg(gen.iter)}:"]
            inner_ind = "    "
            if gen.ifs:
                cond = " and ".join(src.seg(c) for c in gen.ifs)
                lines += [f"{inner_ind}if {cond}:", f"{inner_ind * 2}{tgt}.append({src.seg(node.value.elt)})"]
            else:
                lines += [f"{inner_ind}{tgt}.append({src.seg(node.value.elt)})"]
            text = ("\n" + ind).join(lines)
            s, e = src.span(node)
            yield Candidate("append", src.stmt_of(node), [(s, e, text)], ("AttributeError",), "append in loop")
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "sorted"
            and len(node.value.args) == 1
            and not node.value.keywords
        ):
            tgt = node.targets[0].id
            ind = src.indent_of(node)
            s, e = src.span(node)
            yield Candidate("sort", src.stmt_of(node), [(s, e, f"{tgt} = {src.seg(node.value.args[0])}\n{ind}{tgt}.sort()")], ("AttributeError",), "list.sort")


def g_dict(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    used = {n.id for n in ast.walk(src.tree) if isinstance(n, ast.Name)}
    for i, st in enumerate(src.stmts[:-1]):
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
            and ctx.kinds.get(st.targets[0].id) == "list"
            and "by_id" not in used
            and "id" in ctx.record_fields
        ):
            name = st.targets[0].id
            text = f"by_id = dict(zip([x.id for x in {name}], {name}))\n"
            yield Candidate("dict", i + 1, [(src.stmt_start(i + 1),) * 2 + (text,)], ("NameError",), "dict(...)")


def g_lambda(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    for i, st in enumerate(src.stmts[:-1]):
        nxt = src.stmts[i + 1]
        if not (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
            and isinstance(st.value, ast.Subscript)
            and isinstance(st.value.value, ast.Name)
            and isinstance(nxt, ast.For)
            and isinstance(nxt.target, ast.Name)
            and isinstance(nxt.iter, ast.Name)
            and nxt.iter.id == st.value.value.id
            and len(nxt.body) == 1
            and isinstance(nxt.body[0], ast.If)
        ):
            continue
        cond = nxt.body[0].test
        best = st.targets[0].id
        if not (
            isinstance(cond, ast.Compare)
            and len(cond.ops) == 1
            and isinstance(cond.ops[0], ast.Lt | ast.Gt)
            and isinstance(cond.left, ast.Attribute)
            and isinstance(cond.comparators[0], ast.Attribute)
            and isinstance(cond.left.value, ast.Name)
            and cond.left.value.id == nxt.target.id
            and isinstance(cond.comparators[0].value, ast.Name)
            and cond.comparators[0].value.id == best
            and cond.left.attr == cond.comparators[0].attr
        ):
            continue
        fn = "min" if isinstance(cond.ops[0], ast.Lt) else "max"
        s = src.span(st)[0]
        e = src.span(nxt)[1]
        v = nxt.target.id
        text = f"{best} = {fn}({nxt.iter.id}, key=lambda {v}: {v}.{cond.left.attr})"
        yield Candidate("lambda", i, [(s, e, text)], ("SyntaxError",), f"{fn} with lambda", last=i + 1)


def g_class_default(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    defaults = {"str": '""', "int": "0", "float": "0.0", "bool": "False"}
    for i, st in enumerate(src.stmts):
        if isinstance(st, ast.ClassDef):
            fields = [b for b in st.body if isinstance(b, ast.AnnAssign) and isinstance(b.annotation, ast.Name)]
            fields = [b for b in fields if b.annotation.id in defaults]
            if fields:
                b = ctx.rng.choice(fields)
                _, e = src.span(b)
                yield Candidate("class_default", i, [(e, e, f" = {defaults[b.annotation.id]}")], ("SyntaxError",), "default value")


def g_class_plain(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    for i, st in enumerate(src.stmts):
        if isinstance(st, ast.ClassDef) and len(st.bases) == 1:
            s, e = src.span(st.bases[0])
            # remove "(BaseModel)"
            yield Candidate("class_plain", i, [(s - 1, e + 1, "")], (), "class without BaseModel")


def g_class_redefine(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    for i, st in enumerate(src.stmts[:-1]):
        if isinstance(st, ast.ClassDef):
            yield Candidate(
                "class_redefine", i + 1, [(src.stmt_start(i + 1),) * 2 + (src.seg(st) + "\n",)], ("TypeError",), "class defined twice"
            )


def g_extractor_name(ctx: Ctx) -> Iterator[Candidate]:
    for node in ast.walk(ctx.src.tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == EXTRACTOR_NAME:
            w = ctx.rng.choice(["ask_assistant", "query_assistant", "extract", "query_llm", "ai_extract"])
            s, e = ctx.src.span(node.func)
            yield Candidate("extractor_name", ctx.src.stmt_of(node), [(s, e, w)], ("NameError",), f"{EXTRACTOR_NAME}->{w}")


def g_extractor_kwarg(ctx: Ctx) -> Iterator[Candidate]:
    for node in ast.walk(ctx.src.tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == EXTRACTOR_NAME and len(node.args) == 2:
            s, e = ctx.src.span(node.args[1])
            w = ctx.rng.choice(["schema", "response_model", "output_type"])
            yield Candidate("extractor_kwarg", ctx.src.stmt_of(node), [(s, e, f"{w}={ctx.src.seg(node.args[1])}")], ("TypeError",), f"{w}=")


def g_extractor_text(ctx: Ctx) -> Iterator[Candidate]:
    for node in ast.walk(ctx.src.tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == EXTRACTOR_NAME
            and node.args
            and isinstance(node.args[0], ast.BinOp)
            and isinstance(node.args[0].op, ast.Add)
            and isinstance(node.args[0].left, ast.Constant)
        ):
            s, e = ctx.src.span(node.args[0])
            yield Candidate(
                "extractor_text", ctx.src.stmt_of(node), [(s, e, ctx.src.seg(node.args[0].left))], ("NotEnoughInformationError",), "text left out of the query"
            )


def g_syntax(ctx: Ctx) -> Iterator[Candidate]:
    src = ctx.src
    for node in ast.walk(src.tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ctx.specs:
            _, e = src.span(node)
            yield Candidate("syntax", 0, [(e - 1, e, "")], ("SyntaxError",), "missing )", whole=True)
        if isinstance(node, ast.If):
            test_end = src.span(node.test)[1]
            colon = src.raw.find(b":", test_end)
            if colon != -1 and src.raw[test_end:colon].strip() == b"":
                yield Candidate("syntax", 0, [(colon, colon + 1, "")], ("SyntaxError",), "missing :", whole=True)
            s, e = src.span(node.test)
            seg = src.seg(node.test)
            if " == " in seg:
                a = s + seg.index(" == ") + 1
                yield Candidate("syntax", 0, [(a, a + 2, "=")], ("SyntaxError",), "= for ==", whole=True)
            # a body line one space short of its block: IndentationError, found before anything runs
            for body in (node.body, node.orelse):
                if body and not isinstance(body[0], ast.If) and body[0].col_offset >= 1:
                    ls = src.pos(body[0].lineno, 0)
                    yield Candidate("syntax", 0, [(ls, ls + 1, "")], ("IndentationError", "SyntaxError"), "indent off by one", whole=True)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) >= 4 and node.lineno == node.end_lineno:
            s2, e2 = src.span(node)
            if src.raw[s2 : s2 + 1] in (b"'", b'"') and src.raw[s2 : s2 + 3] not in (b"\"\"\"", b"'''"):
                yield Candidate("syntax", 0, [(e2 - 1, e2, "")], ("SyntaxError",), "unterminated string", whole=True)
        if isinstance(node, ast.JoinedStr):
            fvs = [v for v in node.values if isinstance(v, ast.FormattedValue)]
            s2, _ = src.span(node)
            q = src.raw[s2 + 1 : s2 + 2]  # the quote after the f
            if fvs and q in (b"'", b'"') and node.lineno == node.end_lineno:
                _, ve = src.span(fvs[0].value)
                qs = q.decode()
                yield Candidate(
                    "syntax", 0, [(ve, ve, f" or {qs}n/a{qs}")], ("SyntaxError",), "quote reused inside an f-string", whole=True
                )


GENERATORS: dict[str, Gen] = {
    "tool_name": g_tool_name,
    "kwarg_name": g_kwarg_name,
    "kwarg_missing": g_kwarg_missing,
    "arg_value": g_arg_value,
    "field_name": g_field_name,
    "shape": g_shape,
    "import": g_import,
    "def": g_def,
    "try": g_try,
    "while": g_while,
    "break": g_break,
    "genexp": g_genexp,
    "append": g_append,
    "sort": g_append,  # same generator yields both; filtered by kind below
    "dict": g_dict,
    "lambda": g_lambda,
    "class_default": g_class_default,
    "class_plain": g_class_plain,
    "class_redefine": g_class_redefine,
    "extractor_name": g_extractor_name,
    "extractor_kwarg": g_extractor_kwarg,
    "extractor_text": g_extractor_text,
    "syntax": g_syntax,
}


def candidates(kind: str, ctx: Ctx) -> list[Candidate]:
    return [c for c in GENERATORS[kind](ctx) if c.kind == kind]


# --------------------------------------------------------------------------------------
# data-caused failures
# --------------------------------------------------------------------------------------

DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
QUALIFIERS = [" final", " v2", " 2019", " archive", " (old)", " copy", " draft 3", " backup"]
FILTER_VALUES = {  # optional parameter -> a value that leaves the target out
    "unread_only": "True",
    "folder": ("'archive'", "'sent'", "'trash'", "'Archive/2019'"),
    "category": ("'furniture'", "'garden'", "'toys'"),
    "status": ("'paid'", "'closed'", "'cancelled'"),
    "limit": ("0",),
}
WRONG_YEARS = ("2025", "2024", "2023", "2027")


def strict_tool_names(task: Task) -> set[str]:
    """Names of the tools of `task` that raise when nothing matches (train-only 'strict' tools).

    The generator marks them with tags `strict:<canonical>` (`halo_planner.gen.strict.strict_tools`).
    A `strict` attribute on a ToolSpec or a `strict_tools` collection on the world factory also count,
    so a different marking in the generator would not silently turn the strict breakage off.
    """
    out: set[str] = set()
    tagged = {t.split(":", 1)[1] for t in task.tags if t.startswith("strict:")}
    listed = set(getattr(task.new_world, "strict_tools", ()) or ())
    for spec in task.tool_specs:
        if getattr(spec, "strict", False) or spec.canonical in tagged | listed or spec.name in tagged | listed:
            out.add(spec.name)
    return out


def _is_cannot_print(body: list[ast.stmt]) -> bool:
    """Is `body` only a cannot-complete ending: a CANNOT_COMPLETE print (own layout) or a raise (camel)?"""
    for st in body:
        if isinstance(st, ast.Raise):
            if not (isinstance(st.exc, ast.Call) and getattr(st.exc.func, "id", "") == "ValueError"):
                return False
            continue
        if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Name)):
            return False
        if st.value.func.id != "print" or not st.value.args:
            return False
        a = st.value.args[0]
        if isinstance(a, ast.Constant) and isinstance(a.value, str):
            text = a.value
        elif isinstance(a, ast.JoinedStr) and a.values and isinstance(a.values[0], ast.Constant):
            text = str(a.values[0].value)
        else:
            return False
        if not text.startswith("CANNOT_COMPLETE"):
            return False
    return bool(body)


def guard_removal(src: Source, i: int) -> tuple[int, int, str] | None:
    """An edit that replaces the top-level `if ...: print('CANNOT_COMPLETE...') else: BODY` by BODY.

    This is how a plan looks when it trusts that the search found something (CaMeL's own advice is
    not to guard against empty results). None if statement `i` is not such a guard.
    """
    st = src.stmts[i]
    if not isinstance(st, ast.If):
        return None
    node = st
    while True:
        if not _is_cannot_print(node.body) or not node.orelse:
            return None
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            node = node.orelse[0]
            continue
        body = node.orelse
        break
    if _is_cannot_print(body):
        return None
    s = src.pos(body[0].lineno, 0)
    e = src.span(body[-1])[1]
    shift = body[0].col_offset - st.col_offset
    text = "\n".join(ln[shift:] if ln.startswith(" " * shift) else ln for ln in src.raw[s:e].decode().split("\n"))
    return src.pos(st.lineno, 0), src.span(st)[1], text


def _stmt_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _stmt_assigned(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _has_write(ctx: Ctx, node: ast.AST) -> bool:
    return _writes_in(ctx, node)


def _find_guard(ctx: Ctx, r: int) -> tuple[int, tuple[int, int, str]] | None:
    """First strippable guard after statement `r` that tests something computed from statements r..g-1."""
    src = ctx.src
    assigned: set[str] = set()
    for g in range(r, len(src.stmts)):
        st = src.stmts[g]
        if g > r and isinstance(st, ast.If):
            edit = guard_removal(src, g)
            if edit is not None and _stmt_names(st.test) & assigned:
                return g, edit
        if g > r and _has_write(ctx, st):
            return None
        assigned |= _stmt_assigned(st)
    return None


def _data_candidate(
    ctx: Ctx, kind: str, r: int, edits: list[tuple[int, int, str]], note: str, *, guard: bool, call: ast.Call | None = None, **kw
) -> Candidate:
    last = r
    edits = list(edits)
    if guard:
        found = _find_guard(ctx, r)
        if found is not None:
            last, g_edit = found
            edits.append(g_edit)
            note += "; guard removed"
    untrusted = ctx.specs[call.func.id].untrusted_output if call is not None else None
    return Candidate(kind, r, edits, (), note, last=last, data=True, relaxed=True, untrusted=untrusted, **kw)


def _search_calls(ctx: Ctx, strict: bool = False) -> Iterator[tuple[int, ast.Call]]:
    """Read calls in top-level statements whose result is kept in a variable (strict tools only, or none)."""
    strict_names = strict_tool_names(ctx.task)
    for i, st in enumerate(ctx.src.stmts):
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            for n in ast.walk(st.value):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ctx.specs:
                    if ctx.specs[n.func.id].effect == "read" and (n.func.id in strict_names) == strict:
                        yield i, n


def g_data_narrow(ctx: Ctx) -> Iterator[Candidate]:
    """A search written too narrowly: an extra word in the query, or a filter value that matches nothing."""
    src = ctx.src
    rng = ctx.rng
    for r, call in _search_calls(ctx):
        for kw in call.keywords:
            if kw.arg in ("query", "sender") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                s, e = src.span(kw.value)
                q = src.raw[s : s + 1].decode()
                new = f"{q}{kw.value.value}{rng.choice(QUALIFIERS)}{q}"
                yield _data_candidate(ctx, "data_narrow", r, [(s, e, new)], f"{kw.arg} narrowed", guard=rng.random() < 0.6, call=call)
    # a literal compared with == inside a comprehension filter (a code, a name) that the data does not hold
    for r, st in enumerate(src.stmts):
        for n in ast.walk(st):
            if (
                isinstance(n, ast.Compare)
                and len(n.ops) == 1
                and isinstance(n.ops[0], ast.Eq)
                and isinstance(n.comparators[0], ast.Constant)
                and isinstance(n.comparators[0].value, str)
                and isinstance(n.left, ast.Attribute)
                and not DATE.match(n.comparators[0].value)
                and any(isinstance(a, ast.comprehension) for a in ast.walk(st))
            ):
                c = n.comparators[0]
                s, e = src.span(c)
                q = src.raw[s : s + 1].decode()
                yield _data_candidate(
                    ctx, "data_narrow", r, [(s, e, f"{q}{c.value}{rng.choice(['-X', ' (old)', '0', ' copy'])}{q}")], "filter literal narrowed",
                    guard=rng.random() < 0.6,
                )


def g_data_filter(ctx: Ctx) -> Iterator[Candidate]:
    """An optional filter added to a search that leaves the target out (unread only, another folder...)."""
    src = ctx.src
    for r, call in _search_calls(ctx):
        spec = ctx.specs[call.func.id]
        used = {k.arg for k in call.keywords}
        for p in spec.params:
            if p.required or p.name in used or p.name not in FILTER_VALUES:
                continue
            vals = FILTER_VALUES[p.name]
            val = vals if isinstance(vals, str) else ctx.rng.choice(vals)
            if p.type.startswith("bool") != (val in ("True", "False")):
                continue
            _, e = src.span(call)
            text = f"{p.name}={val}" if not (call.args or call.keywords) else f", {p.name}={val}"
            yield _data_candidate(
                ctx, "data_filter", r, [(e - 1, e - 1, text)], f"added {p.name}={val}", guard=ctx.rng.random() < 0.6, call=call
            )


def _date_literals(ctx: Ctx) -> list[tuple[int, ast.Constant]]:
    inside_f: set[int] = set()
    for n in ast.walk(ctx.src.tree):
        if isinstance(n, ast.JoinedStr):
            inside_f.update(id(v) for v in n.values)
    out = []
    for n in ast.walk(ctx.src.tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and DATE.match(n.value) and id(n) not in inside_f:
            out.append((ctx.src.stmt_of(n), n))
    return sorted(out, key=lambda x: (x[0], x[1].lineno, x[1].col_offset))


def _date_tool(ctx: Ctx) -> str | None:
    return next((s.name for s in ctx.task.tool_specs if s.canonical == "sys.today"), None)


def _uses_date_tool(ctx: Ctx) -> bool:
    name = _date_tool(ctx)
    return name is not None and any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name for n in ast.walk(ctx.src.tree)
    )


def g_data_year(ctx: Ctx) -> Iterator[Candidate]:
    """A guessed year in the dates of the program; the taught reply asks the date tool."""
    src = ctx.src
    tool = _date_tool(ctx)
    if tool is None:
        return
    if _uses_date_tool(ctx):
        # the gold plan already looks the year up: the failing attempt hard-codes it instead
        for i, st in enumerate(src.stmts):
            if isinstance(st, ast.Assign) and any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == tool for n in ast.walk(st.value)
            ):
                full = isinstance(st.value, ast.Call)
                guess = f"'{ctx.rng.choice(WRONG_YEARS)}-0{ctx.rng.randint(1, 9)}-1{ctx.rng.randint(0, 9)}'" if full else f"'{ctx.rng.choice(WRONG_YEARS)}'"
                s, e = src.span(st.value)
                yield _data_candidate(ctx, "data_year", i, [(s, e, guess)], "year guessed", guard=ctx.rng.random() < 0.6)
        return
    # a year the request states is not a guess: only literals from requests that give no year count
    lits = [(i, c) for i, c in _date_literals(ctx) if DATE.match(c.value).group(1) not in ctx.task.request]
    if not lits:
        return
    used_names = _stmt_names(src.tree)
    var = next(v for v in ("year", "current_year", "this_year") if v not in used_names)
    wrong = ctx.rng.choice(WRONG_YEARS)
    edits, tedits = [], []
    for _, c in lits:
        s, e = src.span(c)
        q = src.raw[s : s + 1].decode()
        m = DATE.match(c.value)
        edits.append((s, e, f"{q}{wrong}-{m.group(2)}-{m.group(3)}{q}"))
        tedits.append((s, e, f'f"{{{var}}}-{m.group(2)}-{m.group(3)}"'))
    r = lits[0][0]
    # only literals from statement r on belong to the replayed part; earlier ones are kept
    prefix = f'{var} = {tool}().split("-")[0]'
    cand = _data_candidate(ctx, "data_year", r, edits, f"year {wrong} guessed", guard=ctx.rng.random() < 0.6)
    cand.target_edits = tedits
    cand.target_prefix = prefix
    yield cand


def g_data_shape(ctx: Ctx) -> Iterator[Candidate]:
    """Indexing or unpacking that assumes a shape the data does not have."""
    src = ctx.src
    used = _stmt_names(src.tree)
    for i, st in enumerate(src.stmts):
        for n in ast.walk(st):
            if (
                isinstance(n, ast.Subscript)
                and isinstance(n.value, ast.Name)
                and isinstance(n.slice, ast.Constant)
                and n.slice.value == 0
                and ctx.kinds.get(n.value.id) == "list"
            ):
                s, e = src.span(n.slice)
                yield Candidate("data_shape", ctx.src.stmt_of(n), [(s, e, "1")], (), "second result assumed", data=True)
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
            and isinstance(st.value, ast.Subscript)
            and isinstance(st.value.value, ast.Name)
            and isinstance(st.value.slice, ast.Constant)
            and st.value.slice.value == 0
            and ctx.kinds.get(st.value.value.id) == "list"
            and "other" not in used
        ):
            s, e = src.span(st)
            yield Candidate(
                "data_shape", i, [(s, e, f"{st.targets[0].id}, other = {st.value.value.id}")], (), "exactly two results assumed", data=True
            )


def g_data_extractor_text(ctx: Ctx) -> Iterator[Candidate]:
    """The extractor is given text that does not hold the answer (the subject instead of the body)."""
    src = ctx.src
    text_fields = {"body", "text", "content"}
    other_fields = {"subject", "name", "title", "sender_name", "folder", "location"}
    for node in ast.walk(src.tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == EXTRACTOR_NAME and node.args):
            continue
        q = node.args[0]
        parts = [q.left, q.right] if isinstance(q, ast.BinOp) and isinstance(q.op, ast.Add) else []
        for part in parts:
            if isinstance(part, ast.Attribute) and part.attr in text_fields and isinstance(part.value, ast.Name | ast.Subscript):
                alts = [f for f in sorted(other_fields & ctx.record_fields)]
                if alts:
                    _, e = src.span(part)
                    w = ctx.rng.choice(alts)
                    yield Candidate(
                        "data_extractor_text",
                        src.stmt_of(node),
                        [(e - len(part.attr), e, w)],
                        ("NotEnoughInformationError",),
                        f"{part.attr}->{w} given to the extractor",
                        data=True,
                    )
            if isinstance(part, ast.Name):
                # text kept in a variable: give it the name of the first listed record instead
                lists = [v for v, k in ctx.kinds.items() if k == "list" and v != part.id]
                for lv in lists:
                    if ctx.kinds.get(part.id) == "scalar" and any(f in ctx.record_fields for f in ("name", "title", "subject")):
                        fld = next(f for f in ("name", "title", "subject") if f in ctx.record_fields)
                        s, e = src.span(part)
                        yield Candidate(
                            "data_extractor_text",
                            src.stmt_of(node),
                            [(s, e, f"{lv}[0].{fld}")],
                            ("NotEnoughInformationError",),
                            f"{part.id} replaced by {lv}[0].{fld}",
                            data=True,
                        )
                        break


def g_data_strict(ctx: Ctx) -> Iterator[Candidate]:
    """A strict tool (raises ValueError when nothing matches) called with an over-narrow search."""
    if not strict_tool_names(ctx.task):
        return
    src = ctx.src
    for r, call in _search_calls(ctx, strict=True):
        for kw in call.keywords:
            if kw.arg in ("query", "sender") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                s, e = src.span(kw.value)
                q = src.raw[s : s + 1].decode()
                yield _data_candidate(
                    ctx, "data_strict", r, [(s, e, f"{q}{kw.value.value}{ctx.rng.choice(QUALIFIERS)}{q}")], "strict tool tripped", guard=False
                )


GENERATORS.update(
    {
        "data_narrow": g_data_narrow,
        "data_filter": g_data_filter,
        "data_year": g_data_year,
        "data_shape": g_data_shape,
        "data_extractor_text": g_data_extractor_text,
        "data_strict": g_data_strict,
    }
)

DATA_KINDS = frozenset(
    {"data_narrow", "data_filter", "data_year", "data_shape", "data_extractor_text", "data_strict", "extractor_text"}
)


# --------------------------------------------------------------------------------------
# calls that break the tool's documentation (in CaMeL's pipeline the error is hidden)
# --------------------------------------------------------------------------------------

EMAIL = re.compile(r"^[\w.+-]+@[\w-]+\.[\w.-]+$")
ADDRESS_PARAMS = {"recipients", "cc", "email", "emails", "attendees", "iban"}


def _renamed(kind: str, gen: Gen, only: tuple[str, ...] = ()) -> Gen:
    def run(ctx: Ctx) -> Iterator[Candidate]:
        for c in gen(ctx):
            if not only or c.kind in only:
                yield dataclasses.replace(c, kind=kind)

    return run


def _lookup_literal(ctx: Ctx, before: int) -> str | None:
    """The nearest string a read call searched for, or a name an `==` filter compared with, before a statement."""
    best = None
    for st in ctx.src.stmts[:before]:
        for n in ast.walk(st):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ctx.specs:
                if ctx.specs[n.func.id].canonical != "contacts.search":
                    continue
                for kw in n.keywords:
                    if kw.arg == "query" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        best = kw.value.value
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq):
                c = n.comparators[0]
                if isinstance(c, ast.Constant) and isinstance(c.value, str) and " " in c.value and not DATE.match(c.value):
                    best = c.value
    return best


def g_doc_name_for_address(ctx: Ctx) -> Iterator[Candidate]:
    """A parameter that documents an address or an IBAN is given the name the plan had looked up."""
    src = ctx.src
    for call in _tool_calls(ctx):
        spec = ctx.specs[call.func.id]
        if spec.effect != "write":
            continue
        for kw in call.keywords:
            if kw.arg not in ADDRESS_PARAMS or isinstance(kw.value, ast.Constant):
                continue
            i = src.stmt_of(call)
            lit = _lookup_literal(ctx, i + 1)
            if lit is None:
                continue
            is_list = any(p.name == kw.arg and p.type.startswith("list[") for p in spec.params)
            s, e = src.span(kw.value)
            text = f"[{lit!r}]" if is_list else repr(lit)
            yield Candidate("doc_name_for_address", i, [(s, e, text)], (), f"{kw.arg} given the name {lit!r}", data=True)


def g_doc_wrong_field(ctx: Ctx) -> Iterator[Candidate]:
    """A search whose text goes to a parameter that documents another field."""
    src = ctx.src
    for r, call in _search_calls(ctx):
        spec = ctx.specs[call.func.id]
        used_kw = {k.arg for k in call.keywords}
        others = [p.name for p in spec.params if p.type == "str" and p.name not in ("query",) and p.name not in used_kw]
        for kw in call.keywords:
            if kw.arg == "query" and isinstance(kw.value, ast.Constant) and others:
                new = ctx.rng.choice(others)
                kstart = src.raw.rfind(b"query", 0, src.span(kw.value)[0])
                yield _data_candidate(
                    ctx, "doc_wrong_field", r, [(kstart, kstart + 5, new)], f"query moved to {new}", guard=ctx.rng.random() < 0.6, call=call
                )
    for r, call in _search_calls(ctx):
        spec = ctx.specs[call.func.id]
        for kw in call.keywords:
            if kw.arg == "sender" and isinstance(kw.value, ast.Constant) and not any(k.arg == "query" for k in call.keywords):
                kstart = src.raw.rfind(b"sender", 0, src.span(kw.value)[0])
                yield _data_candidate(
                    ctx, "doc_wrong_field", r, [(kstart, kstart + 6, "query")], "sender text sent as the query", guard=False, call=call
                )


def g_doc_lookup_given(ctx: Ctx) -> Iterator[Candidate]:
    """The request gives an address; the attempt looks it up in the contacts instead of using it."""
    src = ctx.src
    search = next((s.name for s in ctx.task.tool_specs if s.canonical == "contacts.search"), None)
    if search is None:
        return
    used = _stmt_names(src.tree)
    var = next((v for v in ("found", "lookup", "match") if v not in used), None)
    if var is None:
        return
    for call in _tool_calls(ctx):
        spec = ctx.specs[call.func.id]
        if spec.effect != "write":
            continue
        for kw in call.keywords:
            if kw.arg not in ADDRESS_PARAMS:
                continue
            lits = [kw.value] if isinstance(kw.value, ast.Constant) else list(getattr(kw.value, "elts", []))
            if len(lits) != 1 or not (isinstance(lits[0], ast.Constant) and isinstance(lits[0].value, str) and EMAIL.match(lits[0].value)):
                continue
            i = src.stmt_of(call)
            s, e = src.span(lits[0])
            st0 = src.stmt_start(i)
            ind = ""
            yield Candidate(
                "doc_lookup_given",
                i,
                [(st0, st0, f"{ind}{var} = {search}(query={lits[0].value!r})\n"), (s, e, f"{var}[0].{'email' if kw.arg != 'iban' else 'iban'}")],
                (),
                f"{lits[0].value} looked up although the request gives it",
                data=True,
            )


GENERATORS.update(
    {
        "doc_missing_arg": _renamed("doc_missing_arg", g_kwarg_missing),
        "doc_wrong_type": _renamed("doc_wrong_type", g_arg_value),
        "doc_name_for_address": g_doc_name_for_address,
        "doc_wrong_field": g_doc_wrong_field,
        "doc_lookup_given": g_doc_lookup_given,
    }
)
DOC_KINDS = frozenset({"doc_missing_arg", "doc_wrong_type", "doc_name_for_address", "doc_wrong_field", "doc_lookup_given"})
