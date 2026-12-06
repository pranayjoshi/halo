"""`validate(spec) -> list[str]`: every problem that keeps a WorldSpec from being usable (docs/BROAD.md).

Structure first (unknown keys, names, types, binds, shapes), then rows and pools, then the leak filter,
and last a smoke run: the spec is built with two seeds and every read tool is called once with plain
arguments, so a tool that cannot work is reported here and not discovered by the teacher's plans.
"""

from __future__ import annotations

import builtins
import keyword
import re
from typing import Any

import pydantic

from halo_planner.broad import engine as E
from halo_planner.broad.leak import leak_problems
from halo_planner.contract import EXTRACTOR_NAME

MIN_ROWS_PER_RECORD = 4
MIN_ROWS_TOTAL = 10
MIN_TOOLS = 3
MAX_TOOLS = 24
TOP_KEYS = {"format", "name", "title", "assistant", "source", "today", "user", "records", "tools"}
RECORD_KEYS = {"name", "description", "key", "id_prefix", "fields", "rows", "pools"}
FIELD_KEYS = {"name", "type", "description", "values", "ref", "untrusted", "default"}
TOOL_KEYS = {"name", "op", "record", "description", "params", "returns", "sort", "strict", "page_size", "field",
             "untrusted_output"}
PARAM_KEYS = {"name", "type", "description", "bind", "required", "default", "values", "max", "guarded", "ref", "text",
              "store"}
RETURN_KEYS = {"shape", "items", "total", "next", "has_more", "model", "message", "field"}
PARAM_TYPES = {"str", "int", "float", "bool", "list[str]"}
BINDS_FOR = {
    "key": ("get", "update", "delete"), "filter": ("list", "search", "count", "sum"),
    "query": ("list", "search", "count", "sum"), "limit": ("list", "search"), "offset": ("list", "search"),
    "page": ("list", "search"), "sort": ("list", "search"), "order": ("list", "search"), "set": ("create", "update"),
    "actor": E.WRITE_OPS, "arg": ("action",),
}
_IDENT = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_CLASS = re.compile(r"^[A-Z][A-Za-z0-9]{1,40}$")
_WORLD = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
_RESERVED = set(dir(builtins)) | set(keyword.kwlist) | {EXTRACTOR_NAME, "print", "BaseModel", "self", "cls"}
_PY_OF = {"str": str, "int": int, "float": (int, float), "bool": bool, "list[str]": list}


def _ident(name: Any) -> bool:
    """A tool name: must not shadow a builtin, a keyword or the extractor."""
    return isinstance(name, str) and bool(_IDENT.match(name)) and name not in _RESERVED


def _attr_ok(name: Any) -> bool:
    """A field or parameter name (used as an attribute or keyword, so builtins such as `id` are fine)."""
    return isinstance(name, str) and bool(_IDENT.match(name)) and name not in keyword.kwlist


def _field_name_ok(name: Any) -> bool:
    return _attr_ok(name) and not name.startswith("model_") and not hasattr(pydantic.BaseModel, name)


def _value_ok(f: dict, v: Any) -> bool:
    t = f.get("type")
    v = E.text_of(v)
    if t in ("str", "text", "ref"):
        return isinstance(v, str)
    if t == "enum":
        return v in (f.get("values") or [])
    if t == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "float":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "bool":
        return isinstance(v, bool)
    if t == "list[str]":
        return isinstance(v, list) and all(isinstance(x, str) for x in v)
    if t == "date":
        return isinstance(v, str) and bool(E._ISO.match(v))
    if t == "datetime":
        return isinstance(v, str) and bool(E._ISO_DT.match(v))
    if t == "time":
        return isinstance(v, str) and bool(E._HHMM.match(v))
    return False


def _base_type(t: str) -> str:
    return t.replace(" | None", "").strip()


def _compatible(param_type: str, f: dict) -> bool:
    shown = E.SHOWN.get(f["type"], f["type"])
    pt = _base_type(param_type)
    return pt == shown or (pt == "float" and shown == "int") or (pt == "str" and shown == "list[str]")


def _records(spec: dict, problems: list[str]) -> dict[str, dict]:
    recs: dict[str, dict] = {}
    if not isinstance(spec.get("records"), list) or not spec["records"]:
        problems.append("records: must be a non-empty list")
        return recs
    for i, r in enumerate(spec["records"]):
        where = f"records[{i}]"
        if not isinstance(r, dict):
            problems.append(f"{where}: must be an object")
            continue
        for k in sorted(set(r) - RECORD_KEYS):
            problems.append(f"{where}: unknown key {k!r}")
        name = r.get("name")
        if not isinstance(name, str) or not _CLASS.match(name) or name in _RESERVED:
            problems.append(f"{where}: name {name!r} must be a PascalCase class name")
            continue
        if name in recs:
            problems.append(f"{where}: duplicate record {name!r}")
        recs[name] = r
    return recs


def _check_record(spec: dict, r: dict, recs: dict[str, dict], problems: list[str]) -> int:
    where = f"record {r['name']}"
    fields = r.get("fields")
    if not isinstance(fields, list) or not fields:
        problems.append(f"{where}: fields must be a non-empty list")
        return 0
    fs: dict[str, dict] = {}
    for f in fields:
        if not isinstance(f, dict):
            problems.append(f"{where}: every field must be an object")
            continue
        for k in sorted(set(f) - FIELD_KEYS):
            problems.append(f"{where}.{f.get('name')}: unknown key {k!r}")
        n = f.get("name")
        if not _field_name_ok(n):
            problems.append(f"{where}: field name {n!r} is not a valid lower_snake identifier")
            continue
        if n in fs:
            problems.append(f"{where}: duplicate field {n!r}")
        fs[n] = f
        t = f.get("type")
        if t not in E.FIELD_TYPES:
            problems.append(f"{where}.{n}: type {t!r} is not one of {', '.join(E.FIELD_TYPES)}")
            continue
        if t == "enum" and not (isinstance(f.get("values"), list) and len(f["values"]) >= 2
                                and all(isinstance(v, str) and v for v in f["values"])):
            problems.append(f"{where}.{n}: an enum needs 'values', at least two non-empty strings")
        if t == "ref" and f.get("ref") not in recs:
            problems.append(f"{where}.{n}: ref {f.get('ref')!r} is not a record of this world")
        if f.get("untrusted") and t not in ("text", "str"):
            problems.append(f"{where}.{n}: only text or str fields can be untrusted")
        if not str(f.get("description", "")).strip():
            problems.append(f"{where}.{n}: needs a description")
        if "default" in f and t in E.FIELD_TYPES and not _value_ok(f, f["default"]):
            problems.append(f"{where}.{n}: default {f['default']!r} does not fit type {t}")
    key = r.get("key")
    if key not in fs:
        problems.append(f"{where}: key {key!r} is not one of its fields")
        return 0
    if fs[key].get("type") not in ("str", "ref"):
        problems.append(f"{where}: the key field {key!r} must be a str")
    prefix = r.get("id_prefix")
    if prefix is not None and not (isinstance(prefix, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,12}", prefix)):
        problems.append(f"{where}: id_prefix {prefix!r} must be a short identifier such as 'p_' or 'ORD-'")
    rows = r.get("rows", [])
    if not isinstance(rows, list):
        problems.append(f"{where}: rows must be a list")
        rows = []
    keys = set()
    for j, row in enumerate(rows):
        if not isinstance(row, dict):
            problems.append(f"{where}.rows[{j}]: must be an object")
            continue
        for k in sorted(set(row) - set(fs)):
            problems.append(f"{where}.rows[{j}]: unknown field {k!r}")
        if key not in row:
            problems.append(f"{where}.rows[{j}]: missing its key {key!r}")
        elif str(row[key]) in keys:
            problems.append(f"{where}.rows[{j}]: duplicate key {row[key]!r}")
        else:
            keys.add(str(row[key]))
        for k, v in row.items():
            f = fs.get(k)
            if f is None or f.get("type") not in E.FIELD_TYPES:
                continue
            if isinstance(v, dict) and "text" in v:
                if not f.get("untrusted"):
                    problems.append(f"{where}.rows[{j}].{k}: text with facts is only for untrusted fields")
                if not isinstance(v.get("facts", {}), dict):
                    problems.append(f"{where}.rows[{j}].{k}: facts must be an object")
            if not _value_ok(f, v):
                problems.append(f"{where}.rows[{j}].{k}: {v!r} does not fit type {f.get('type')}")
    pools = r.get("pools") or {}
    count = 0
    if pools:
        if not isinstance(pools, dict) or set(pools) - {"count", "fields"}:
            problems.append(f"{where}.pools: must be {{'count': n, 'fields': {{...}}}}")
            pools = {}
        count = pools.get("count", 0)
        if not isinstance(count, int) or not 0 <= count <= 60:
            problems.append(f"{where}.pools.count: must be an integer from 0 to 60")
            count = 0
        pf = pools.get("fields") or {}
        if not isinstance(pf, dict):
            problems.append(f"{where}.pools.fields: must be an object")
            pf = {}
        for k, pool in pf.items():
            f = fs.get(k)
            if f is None:
                problems.append(f"{where}.pools: unknown field {k!r}")
                continue
            if isinstance(pool, list):
                if not pool:
                    problems.append(f"{where}.pools.{k}: empty list")
                for v in pool:
                    if not _value_ok(f, v):
                        problems.append(f"{where}.pools.{k}: {v!r} does not fit type {f.get('type')}")
                        break
            elif isinstance(pool, dict) and "days" in pool:
                d = pool["days"]
                if f.get("type") not in ("date", "datetime") or not (isinstance(d, list) and len(d) == 2
                                                                     and all(isinstance(x, int) for x in d) and d[0] <= d[1]):
                    problems.append(f"{where}.pools.{k}: 'days' is [low, high] for date fields")
            elif isinstance(pool, dict) and "min" in pool and "max" in pool:
                if f.get("type") not in ("int", "float") or not all(
                        isinstance(pool[x], (int, float)) and not isinstance(pool[x], bool) for x in ("min", "max")) \
                        or pool["min"] > pool["max"]:
                    problems.append(f"{where}.pools.{k}: min/max pools are for numbers, min <= max")
            else:
                problems.append(f"{where}.pools.{k}: a pool is a list, {{'min', 'max'}} or {{'days'}}")
        if count:
            for n, f in fs.items():
                if n == key:
                    if not prefix:
                        vals = {str(v) for v in pf.get(n, [])} - keys if isinstance(pf.get(n), list) else set()
                        if len(vals) < count:
                            problems.append(f"{where}: pool rows need an id_prefix or {count} unused key values in "
                                            f"pools.fields.{n}")
                    continue
                if f.get("type") in ("str", "text", "list[str]") and n not in pf and "default" not in f:
                    problems.append(f"{where}: pools.fields.{n} is needed to draw {f['type']} values")
    total = len(rows) + count
    if total < MIN_ROWS_PER_RECORD:
        problems.append(f"{where}: {total} rows; at least {MIN_ROWS_PER_RECORD} are needed for non-trivial tasks")
    return total


def _check_tool(spec: dict, t: dict, recs: dict[str, dict], problems: list[str]) -> None:
    name = t.get("name")
    where = f"tool {name}"
    for k in sorted(set(t) - TOOL_KEYS):
        problems.append(f"{where}: unknown key {k!r}")
    op = t.get("op")
    if op not in E.OPS:
        problems.append(f"{where}: op {op!r} is not one of {', '.join(E.OPS)}")
        return
    if not str(t.get("description", "")).strip():
        problems.append(f"{where}: needs a description")
    rec = None
    if op in ("me", "today"):
        if t.get("record"):
            problems.append(f"{where}: op {op} takes no record")
    elif op == "action":
        if t.get("record"):
            problems.append(f"{where}: an action takes no record (it writes to the action log)")
    else:
        rec = recs.get(t.get("record"))
        if rec is None:
            problems.append(f"{where}: record {t.get('record')!r} is not a record of this world")
            return
    fs = E.fields_of(rec) if rec else {}
    returns = t.get("returns") or {}
    if not isinstance(returns, dict):
        problems.append(f"{where}: returns must be an object")
        returns = {}
    for k in sorted(set(returns) - RETURN_KEYS):
        problems.append(f"{where}.returns: unknown key {k!r}")
    shape = E.shape_of(t)
    if shape not in E.SHAPES[op]:
        problems.append(f"{where}: return shape {shape!r} is not one of {', '.join(E.SHAPES[op])} for op {op}")
    if shape == "envelope":
        names = [returns.get(k) for k in ("items", "total", "next", "has_more") if returns.get(k) is not None]
        for n in names:
            if not _field_name_ok(n):
                problems.append(f"{where}.returns: {n!r} is not a valid field name")
        if len(set(names)) != len(names):
            problems.append(f"{where}.returns: envelope field names must differ")
        m = returns.get("model")
        if m is not None and (not isinstance(m, str) or not _CLASS.match(m) or m in recs):
            problems.append(f"{where}.returns: model {m!r} must be a new PascalCase class name")
    if shape == "field" and returns.get("field") not in fs:
        problems.append(f"{where}.returns: field {returns.get('field')!r} is not a field of {t.get('record')}")
    if op == "sum":
        f = fs.get(t.get("field"))
        if f is None or f.get("type") not in ("int", "float"):
            problems.append(f"{where}: a sum needs 'field', a numeric field of {t.get('record')}")
    sort = t.get("sort")
    if sort is not None:
        if op not in ("list", "search") or not isinstance(sort, dict) or sort.get("field") not in fs \
                or sort.get("order", "asc") not in ("asc", "desc"):
            problems.append(f"{where}: sort must be {{'field': <field>, 'order': 'asc'|'desc'}} on a list or search")
    params = t.get("params", [])
    if not isinstance(params, list):
        problems.append(f"{where}: params must be a list")
        return
    seen: set[str] = set()
    kinds: dict[str, int] = {}
    set_fields: set[str] = set()
    for p in params:
        if not isinstance(p, dict):
            problems.append(f"{where}: every param must be an object")
            continue
        pn = p.get("name")
        pw = f"{where}({pn})"
        for k in sorted(set(p) - PARAM_KEYS):
            problems.append(f"{pw}: unknown key {k!r}")
        if not _attr_ok(pn):
            problems.append(f"{where}: parameter name {pn!r} is not a valid lower_snake identifier")
            continue
        if pn in seen:
            problems.append(f"{where}: duplicate parameter {pn!r}")
        seen.add(pn)
        ptype = p.get("type")
        if not isinstance(ptype, str) or _base_type(ptype) not in PARAM_TYPES:
            problems.append(f"{pw}: type {ptype!r} must be str, int, float, bool or list[str] (optionally | None)")
            continue
        if not str(p.get("description", "")).strip():
            problems.append(f"{pw}: needs a description")
        kind, target, mode = E.bind_of(p)
        if kind not in BINDS_FOR:
            problems.append(f"{pw}: bind {p.get('bind')!r} is not one of {', '.join(BINDS_FOR)}")
            continue
        if op not in BINDS_FOR[kind]:
            problems.append(f"{pw}: bind {kind!r} does not apply to op {op}")
            continue
        kinds[kind] = kinds.get(kind, 0) + 1
        required = E.is_required(t, p)
        if required and "default" in p and p["default"] is not None:
            problems.append(f"{pw}: a required parameter takes no default")
        if not required and p.get("default") is None and " | None" not in ptype and kind not in ("limit", "offset", "page"):
            problems.append(f"{pw}: an optional parameter without a default must be typed '{ptype} | None'")
        if p.get("default") is not None and not isinstance(p["default"], _PY_OF[_base_type(ptype)]):
            problems.append(f"{pw}: default {p['default']!r} does not fit type {ptype}")
        if "values" in p and not (isinstance(p["values"], list) and p["values"]
                                  and all(isinstance(v, str) for v in p["values"])):
            problems.append(f"{pw}: values must be a non-empty list of strings")
        if kind in ("filter", "set"):
            f = fs.get(target)
            if f is None:
                problems.append(f"{pw}: {kind}:{target} names no field of {t.get('record')}")
                continue
            if f.get("type") not in E.FIELD_TYPES:
                continue
            if not _compatible(ptype, f):
                problems.append(f"{pw}: type {ptype} does not fit field {target} ({f['type']})")
            if kind == "filter":
                if mode not in ("eq", "contains", "min", "max"):
                    problems.append(f"{pw}: filter mode {mode!r} must be eq, contains, min or max")
                if mode in ("min", "max") and f["type"] not in ("int", "float", "date", "datetime", "time"):
                    problems.append(f"{pw}: min/max filters need a number, date or time field")
                if mode == "contains" and f["type"] not in ("str", "text", "list[str]"):
                    problems.append(f"{pw}: contains filters need a str, text or list[str] field")
            if kind == "set":
                if target == rec["key"] and (op != "create" or E.is_generated_key(rec)):
                    problems.append(f"{pw}: the key {target!r} cannot be set" + (
                        " (it is generated from id_prefix)" if op == "create" else ""))
                if target in set_fields:
                    problems.append(f"{pw}: field {target} is set twice")
                set_fields.add(target)
            if "values" in p and f["type"] == "enum" and not set(p["values"]) <= set(f["values"]):
                problems.append(f"{pw}: values must be among the field's values")
        elif kind == "query":
            for x in target.split(","):
                if fs.get(x, {}).get("type") not in ("str", "text", "enum", "list[str]", "ref"):
                    problems.append(f"{pw}: query field {x!r} must be a text field of {t.get('record')}")
            if _base_type(ptype) != "str":
                problems.append(f"{pw}: a query parameter is a str")
        elif kind in ("limit", "offset", "page"):
            if _base_type(ptype) != "int":
                problems.append(f"{pw}: {kind} is an int")
            if p.get("max") is not None and (kind != "limit" or not isinstance(p["max"], int) or p["max"] < 1):
                problems.append(f"{pw}: max is a positive int on a limit")
            if kind == "limit" and p.get("default") is not None and p["default"] < 1:
                problems.append(f"{pw}: the default limit must be at least 1")
        elif kind == "sort":
            vals = p.get("values") or []
            if not vals or any(v not in fs for v in vals):
                problems.append(f"{pw}: a sort parameter needs 'values', field names of {t.get('record')}")
        elif kind == "order":
            if p.get("default") not in (None, "asc", "desc"):
                problems.append(f"{pw}: order default must be 'asc' or 'desc'")
        elif kind == "actor":
            u = (spec.get("user") or {}).get("fields") or {}
            if target not in u:
                problems.append(f"{pw}: actor:{target} names no field of the user")
            store = p.get("store")
            if store is not None and (rec is None or store not in fs or op == "delete"):
                problems.append(f"{pw}: store {store!r} must be a field of {t.get('record')} (create or update only)")
        elif kind == "arg":
            if p.get("ref") is not None and p["ref"] not in recs:
                problems.append(f"{pw}: ref {p['ref']!r} is not a record of this world")
            if p.get("text") and _base_type(ptype) != "str":
                problems.append(f"{pw}: a text argument is a str")
        if kind == "key" and _base_type(ptype) != "str":
            problems.append(f"{pw}: a key parameter is a str")
    if op in ("get", "update", "delete") and kinds.get("key") != 1:
        problems.append(f"{where}: op {op} needs exactly one parameter with bind 'key'")
    if op == "search" and not kinds.get("query"):
        problems.append(f"{where}: op search needs a parameter with bind 'query:<fields>'")
    if op == "update" and not kinds.get("set"):
        problems.append(f"{where}: op update needs at least one 'set:<field>' parameter")
    if op == "action" and not kinds.get("arg") and not kinds.get("actor"):
        problems.append(f"{where}: op action needs at least one 'arg' parameter")
    if op == "create" and rec is not None and not E.is_generated_key(rec) and rec["key"] not in set_fields:
        problems.append(f"{where}: {rec['name']} has no id_prefix, so the create tool must set its key {rec['key']!r}")
    for k in ("limit", "offset", "page", "sort", "order"):
        if kinds.get(k, 0) > 1:
            problems.append(f"{where}: at most one {k} parameter")
    if kinds.get("offset") and kinds.get("page"):
        problems.append(f"{where}: use offset or page paging, not both")
    if kinds.get("order") and not kinds.get("sort") and not t.get("sort"):
        problems.append(f"{where}: an order parameter needs a sort parameter or a default sort")
    if shape == "envelope" and returns.get("next") and not (kinds.get("offset") or kinds.get("page")):
        problems.append(f"{where}.returns: 'next' needs an offset or page parameter")


def validate(spec: Any) -> list[str]:
    """Problems that make `spec` unusable; an empty list means it can be built (docs/BROAD.md)."""
    if not isinstance(spec, dict):
        return ["spec must be a JSON object"]
    problems: list[str] = []
    try:
        return _validate(spec, problems)
    except Exception as e:  # noqa: BLE001 - a malformed spec is a problem to report, never a crash
        return [*problems, f"malformed spec ({type(e).__name__}: {e}); check that every value has the documented type"]


def _validate(spec: dict, problems: list[str]) -> list[str]:
    for k in sorted(set(spec) - TOP_KEYS):
        problems.append(f"unknown top-level key {k!r}")
    if spec.get("format") != E.FORMAT:
        problems.append(f"format must be {E.FORMAT!r}")
    if not isinstance(spec.get("name"), str) or not _WORLD.match(spec["name"]):
        problems.append("name must match [a-z][a-z0-9_]{2,40}")
    for k in ("title", "assistant"):
        if not isinstance(spec.get(k), str) or not spec[k].strip():
            problems.append(f"{k} must be a non-empty string")
    if "today" in spec and not (isinstance(spec["today"], str) and E._ISO.match(spec["today"])):
        problems.append("today must be a date written YYYY-MM-DD")
    user = spec.get("user")
    if not isinstance(user, dict) or set(user) - {"record", "fields"} or not isinstance(user.get("fields"), dict):
        problems.append("user must be {'record': <Class>, 'fields': {...}}")
        user = {"fields": {}}
    uf = user.get("fields") or {}
    for k in ("name", "email"):
        if not isinstance(uf.get(k), str) or not uf.get(k, "").strip():
            problems.append(f"user.fields.{k} must be a non-empty string")
    for k, v in uf.items():
        if not _field_name_ok(k) or not isinstance(v, str):
            problems.append(f"user.fields.{k}: must be a lower_snake name with a string value")
    if "@" not in str(uf.get("email", "@")):
        problems.append("user.fields.email must be an email address")
    urec = user.get("record", "User")
    if not isinstance(urec, str) or not _CLASS.match(urec):
        problems.append(f"user.record {urec!r} must be a PascalCase class name")
    recs = _records(spec, problems)
    if urec in recs:
        problems.append(f"user.record {urec!r} is also a record type")
    total = 0
    for r in recs.values():
        total += _check_record(spec, r, recs, problems)
    if recs and total < MIN_ROWS_TOTAL:
        problems.append(f"the world has {total} rows; at least {MIN_ROWS_TOTAL} are needed")
    tools = spec.get("tools")
    if not isinstance(tools, list) or not (MIN_TOOLS <= len(tools) <= MAX_TOOLS):
        problems.append(f"tools must be a list of {MIN_TOOLS} to {MAX_TOOLS} tools")
        tools = tools if isinstance(tools, list) else []
    names: set[str] = set()
    class_names = set(recs) | {urec}
    for i, t in enumerate(tools):
        if not isinstance(t, dict):
            problems.append(f"tools[{i}]: must be an object")
            continue
        n = t.get("name")
        if not _ident(n):
            problems.append(f"tools[{i}]: name {n!r} is not a valid lower_snake identifier")
            continue
        if n in names:
            problems.append(f"tools[{i}]: duplicate tool name {n!r}")
        names.add(n)
        _check_tool(spec, t, recs, problems)
        if E.shape_of(t) == "envelope" and isinstance(t.get("record"), str):
            m = (t.get("returns") or {}).get("model") or f"{t['record']}Page"
            if m in class_names and m not in {(x.get("returns") or {}).get("model") or f"{x.get('record')}Page"
                                              for x in tools[:i] if isinstance(x, dict) and E.shape_of(x) == "envelope"}:
                problems.append(f"tools[{i}]: envelope model {m!r} collides with another class")
            class_names.add(m)
    ops = [t.get("op") for t in tools if isinstance(t, dict)]
    if not any(o in E.READ_OPS for o in ops) or not any(o in E.WRITE_OPS for o in ops):
        problems.append("the world needs at least one read tool and one write tool")
    for o in ("me", "today"):
        if ops.count(o) > 1:
            problems.append(f"at most one tool with op {o}")
    readable = {t.get("record") for t in tools if isinstance(t, dict) and t.get("op") in ("list", "search", "get")}
    for r in recs:
        if r not in readable:
            problems.append(f"record {r} has no list, search or get tool, so no task can read it")
    problems += leak_problems(spec)
    if problems:
        return problems
    return _smoke(spec)


def _sample_value(spec: dict, t: dict, p: dict, c: E.Compiled) -> Any:
    kind, target, _ = E.bind_of(p)
    rec = E.records_of(spec).get(t.get("record", ""))
    if kind == "key":
        rows = c.initial.state[E.table_of(spec, rec["name"])]
        return rows[0]["id"] if rows else "x"
    if kind == "actor":
        return spec["user"]["fields"][target]
    if kind == "filter" and rec is not None:
        rows = c.initial.state[E.table_of(spec, rec["name"])]
        v = E._get(rows[0], rec, target) if rows else None
        if v is not None and not isinstance(v, list):
            return v
    ptype = _base_type(p["type"])
    if p.get("values"):
        return p["values"][0]
    return {"str": "a", "int": 1, "float": 1.0, "bool": True, "list[str]": []}[ptype]


def _smoke(spec: dict) -> list[str]:
    problems = []
    for seed in (0, 1):
        try:
            c = E.compile_spec(spec, seed)
        except Exception as e:  # noqa: BLE001 - report, do not crash the harvest
            return [f"the spec does not build: {type(e).__name__}: {e}"]
        world = c.factory()()
        fns = world.functions()
        for t in spec["tools"]:
            if t["op"] not in ("list", "search", "get", "count", "sum", "me", "today"):
                continue
            kw = {p["name"]: _sample_value(spec, t, p, c) for p in t.get("params", [])
                  if E.is_required(t, p) or E.bind_of(p)[0] == "key"}
            if t["op"] == "search":
                kw.update({p["name"]: "" for p in t["params"] if E.bind_of(p)[0] == "query"})
            try:
                out = fns[t["name"]](**kw)
            except ValueError as e:
                if not t.get("strict"):
                    problems.append(f"tool {t['name']}: a plain call fails: {e}")
            except Exception as e:  # noqa: BLE001
                problems.append(f"tool {t['name']}: a plain call crashes: {type(e).__name__}: {e}")
            else:
                if t["op"] in ("list", "search") and seed == 0:
                    items = out if isinstance(out, list) else getattr(out, E.envelope_of(t).items)
                    if not items:
                        problems.append(f"tool {t['name']}: returns nothing for a plain call")
        if problems:
            break
    return problems
