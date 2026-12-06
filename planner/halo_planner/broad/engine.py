"""WorldSpec -> a running world (the generator's own `SimWorld`), its tool specs and record specs.

`compile_spec(spec, seed)` draws the initial rows (seeded), builds one pydantic class per record type
(and per envelope / user record), and one `gen.world.ToolDef` per tool whose operation runs the
generic op (list, search, get, create, update, delete, action, count, sum, me, today) against the
state. The result is wrapped in `gen.world.WorldFactory`, so `run_plan`, `OracleExtractor`,
`gen.grade` and the data builders use it exactly as they use generator worlds.

The spec is assumed valid (`halo_planner.broad.spec.validate`); errors here are bugs or invalid specs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pydantic

from halo_planner.contract import FieldSpec, Param, RecordSpec, ToolSpec
from halo_planner.gen import grading
from halo_planner.gen.world import BoundTool, SimWorld, ToolDef, WorldFactory, matches_all_words

FORMAT = "broad-world/1"
DEFAULT_TODAY = "2026-03-14"
FIELD_TYPES = ("str", "int", "float", "bool", "list[str]", "date", "datetime", "time", "enum", "text", "ref")
SHOWN = {"date": "str", "datetime": "str", "time": "str", "enum": "str", "text": "str", "ref": "str"}
PY = {"str": str, "int": int, "float": float, "bool": bool, "list[str]": list[str]}
READ_OPS = ("list", "search", "get", "count", "sum", "me", "today")
WRITE_OPS = ("create", "update", "delete", "action")
OPS = READ_OPS + WRITE_OPS
SHAPES = {
    "list": ("list", "envelope"), "search": ("list", "envelope"), "get": ("record", "field"),
    "create": ("record", "id", "ack"), "update": ("record", "ack"), "delete": ("ack",), "action": ("ack", "id"),
    "count": ("int",), "sum": ("float",), "me": ("record",), "today": ("str",),
}
DEFAULT_SHAPE = {"list": "list", "search": "list", "get": "record", "create": "record", "update": "record",
                 "delete": "ack", "action": "ack", "count": "int", "sum": "float", "me": "record", "today": "str"}
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$")
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
FORMAT_NOTE = {"date": "YYYY-MM-DD", "datetime": "YYYY-MM-DDTHH:MM", "time": "HH:MM, 24-hour"}


def digest(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def table_of(spec: dict, record: str) -> str:
    return f"{spec['name']}.{record}"


def actions_table(spec: dict) -> str:
    return f"{spec['name']}.actions"


def text_of(value: Any) -> Any:
    """A spec value that may be `{"text": ..., "facts": {...}}` -> the stored value."""
    if isinstance(value, dict) and "text" in value:
        return value["text"]
    return value


# --------------------------------------------------------------------------------------
# small accessors over the spec
# --------------------------------------------------------------------------------------


def records_of(spec: dict) -> dict[str, dict]:
    recs = spec.get("records") if isinstance(spec.get("records"), list) else []
    return {r["name"]: r for r in recs if isinstance(r, dict) and isinstance(r.get("name"), str)}


def fields_of(rec: dict) -> dict[str, dict]:
    fs = rec.get("fields") if isinstance(rec.get("fields"), list) else []
    return {f["name"]: f for f in fs if isinstance(f, dict) and isinstance(f.get("name"), str)}


def bind_of(p: dict) -> tuple[str, str, str]:
    """`bind` text -> (kind, field or fields, mode)."""
    b = str(p.get("bind", ""))
    parts = b.split(":")
    kind = parts[0]
    target = parts[1] if len(parts) > 1 else ""
    mode = parts[2] if len(parts) > 2 else ("eq" if kind == "filter" else "")
    return kind, target, mode


def shape_of(tool: dict) -> str:
    r = tool.get("returns")
    shape = r.get("shape") if isinstance(r, dict) else None
    return shape if isinstance(shape, str) and shape else DEFAULT_SHAPE.get(str(tool.get("op", "")), "")


def is_generated_key(rec: dict) -> bool:
    return bool(rec.get("id_prefix"))


def type_default(f: dict, today: str) -> Any:
    if "default" in f:
        return copy.deepcopy(f["default"])
    t = f["type"]
    if t == "enum":
        return f["values"][0]
    if t == "date":
        return today
    if t == "datetime":
        return f"{today}T09:00"
    if t == "time":
        return "09:00"
    return {"int": 0, "float": 0.0, "bool": False, "list[str]": []}.get(t, "")


# --------------------------------------------------------------------------------------
# pydantic classes (cached by spec digest)
# --------------------------------------------------------------------------------------

_MODELS: dict[tuple[str, str], type[pydantic.BaseModel]] = {}


def _field_doc(f: dict, records: dict[str, dict]) -> str:
    d = str(f.get("description", "")).strip().rstrip(".")
    t = f["type"]
    extra = []
    if t in FORMAT_NOTE and FORMAT_NOTE[t] not in d:
        extra.append(FORMAT_NOTE[t])
    if t == "enum":
        extra.append("one of " + ", ".join(repr(v) for v in f["values"]))
    if t == "ref":
        ref = records.get(f.get("ref", ""), {})
        extra.append(f"the {ref.get('key', 'key')} of a {f.get('ref')}")
    if f.get("untrusted"):
        extra.append("free text written by someone else")
    return ", ".join([x for x in [d, *extra] if x])


def record_model(spec: dict, rec: dict) -> type[pydantic.BaseModel]:
    key = (digest(spec), rec["name"])
    if key not in _MODELS:
        records = records_of(spec)
        fields = {f["name"]: (PY[SHOWN.get(f["type"], f["type"])], pydantic.Field(description=_field_doc(f, records)))
                  for f in rec["fields"]}
        _MODELS[key] = pydantic.create_model(rec["name"], __doc__=rec.get("description", ""), **fields)  # type: ignore[call-overload]
    return _MODELS[key]


def record_spec(spec: dict, rec: dict) -> RecordSpec:
    records = records_of(spec)
    return RecordSpec(rec["name"], str(rec.get("description", "")),
                      tuple(FieldSpec(f["name"], SHOWN.get(f["type"], f["type"]), _field_doc(f, records))
                            for f in rec["fields"]))


def user_model(spec: dict) -> type[pydantic.BaseModel]:
    u = spec["user"]
    name = u.get("record", "User")
    key = (digest(spec), "__user__")
    if key not in _MODELS:
        fields = {k: (str, pydantic.Field(description=_user_doc(k))) for k in u["fields"]}
        _MODELS[key] = pydantic.create_model(name, __doc__="The signed-in user.", **fields)  # type: ignore[call-overload]
    return _MODELS[key]


def _user_doc(k: str) -> str:
    return {"name": "Full name", "email": "Email address"}.get(k, k.replace("_", " ").capitalize())


def user_spec(spec: dict) -> RecordSpec:
    u = spec["user"]
    return RecordSpec(u.get("record", "User"), "The signed-in user.",
                      tuple(FieldSpec(k, "str", _user_doc(k)) for k in u["fields"]))


@dataclass(frozen=True)
class Envelope:
    model: str
    items: str
    total: str | None
    next: str | None
    has_more: str | None


def envelope_of(tool: dict) -> Envelope:
    r = tool.get("returns") or {}
    return Envelope(r.get("model") or f"{tool['record']}Page", r.get("items") or "items", r.get("total"),
                    r.get("next"), r.get("has_more"))


def envelope_model(spec: dict, tool: dict) -> type[pydantic.BaseModel]:
    env = envelope_of(tool)
    key = (digest(spec), f"__env__{tool['name']}")
    if key not in _MODELS:
        rec = records_of(spec)[tool["record"]]
        inner = record_model(spec, rec)
        fields: dict[str, Any] = {env.items: (list[inner], pydantic.Field(description=f"The {rec['name']} rows of this page"))}  # type: ignore[valid-type]
        if env.total:
            fields[env.total] = (int, pydantic.Field(description="Number of matching rows on all pages"))
        if env.next:
            fields[env.next] = (int | None, pydantic.Field(description="Value for the next page, None on the last page"))
        if env.has_more:
            fields[env.has_more] = (bool, pydantic.Field(description="True when more rows follow"))
        _MODELS[key] = pydantic.create_model(env.model, __doc__=f"One page of {rec['name']} rows.", **fields)  # type: ignore[call-overload]
    return _MODELS[key]


def envelope_spec(spec: dict, tool: dict) -> RecordSpec:
    env = envelope_of(tool)
    fs = [FieldSpec(env.items, f"list[{tool['record']}]", f"The {tool['record']} rows of this page")]
    if env.total:
        fs.append(FieldSpec(env.total, "int", "Number of matching rows on all pages"))
    if env.next:
        fs.append(FieldSpec(env.next, "int | None", "Value for the next page, None on the last page"))
    if env.has_more:
        fs.append(FieldSpec(env.has_more, "bool", "True when more rows follow"))
    return RecordSpec(env.model, f"One page of {tool['record']} rows.", tuple(fs))


# --------------------------------------------------------------------------------------
# initial state
# --------------------------------------------------------------------------------------


class _Bag:
    """Draws from a list pool without replacement until it is used up, then starts over (seeded)."""

    def __init__(self, pool: list, rng: random.Random, avoid: set[str]):
        self.pool, self.rng, self.items = pool, rng, []
        fresh = [v for v in pool if json.dumps(v, sort_keys=True) not in avoid]
        self.first = fresh if fresh else list(pool)

    def draw(self) -> Any:
        if not self.items:
            self.items = list(self.first) if self.first is not None else list(self.pool)
            self.first = None
            self.rng.shuffle(self.items)
        return copy.deepcopy(self.items.pop())


def _draw(f: dict, pool: Any, rng: random.Random, today: str, keys: dict[str, list[str]]) -> Any:
    import datetime as dt

    t = f["type"]
    if isinstance(pool, _Bag):
        return pool.draw()
    if isinstance(pool, list) and pool:
        return copy.deepcopy(rng.choice(pool))
    if isinstance(pool, dict) and "days" in pool:
        a, b = pool["days"]
        d = dt.date.fromisoformat(today) + dt.timedelta(days=rng.randint(int(a), int(b)))
        if t == "datetime":
            return f"{d.isoformat()}T{rng.randint(7, 19):02d}:{rng.choice(['00', '15', '30', '45'])}"
        return d.isoformat()
    if isinstance(pool, dict) and "min" in pool:
        lo, hi = pool["min"], pool["max"]
        if t == "float":
            return round(rng.uniform(float(lo), float(hi)), int(pool.get("decimals", 2)))
        return rng.randint(int(lo), int(hi))
    if t == "enum":
        return rng.choice(f["values"])
    if t == "bool":
        return rng.random() < 0.5
    if t == "int":
        return rng.randint(1, 100)
    if t == "float":
        return round(rng.uniform(1, 100), 2)
    if t in ("date", "datetime"):
        return _draw(f, {"days": [-30, 30]}, rng, today, keys)
    if t == "time":
        return f"{rng.randint(7, 19):02d}:{rng.choice(['00', '15', '30', '45'])}"
    if t == "ref":
        return rng.choice(keys[f["ref"]]) if keys.get(f["ref"]) else ""
    return type_default(f, today)


@dataclass
class Initial:
    state: dict[str, Any]
    texts: tuple[tuple[str, dict[str, Any], tuple[str, ...]], ...]


def initial_state(spec: dict, seed: int) -> Initial:
    rng = random.Random(f"broad:{digest(spec)}:{seed}")
    today = spec.get("today") or DEFAULT_TODAY
    state: dict[str, Any] = {"today": today, "owner": dict(spec["user"]["fields"]), "counters": {}}
    texts: list[tuple[str, dict[str, Any], tuple[str, ...]]] = []
    records = spec["records"]
    keys: dict[str, list[str]] = {}
    pending_refs: list[tuple[dict, dict, dict]] = []  # (row, field, record) whose ref is drawn after all keys exist
    for rec in records:
        tbl = table_of(spec, rec["name"])
        fs = fields_of(rec)
        raw_pools = (rec.get("pools") or {}).get("fields") or {}
        pools: dict[str, Any] = {}
        for fname, pool in raw_pools.items():
            if isinstance(pool, list) and fname != rec["key"]:
                given = {json.dumps(r[fname], sort_keys=True) for r in rec.get("rows", []) if fname in r}
                pools[fname] = _Bag(pool, rng, given)
            else:
                pools[fname] = pool
        rows: list[dict] = []
        used = {str(r[rec["key"]]) for r in rec.get("rows", []) if rec["key"] in r}
        counter = 1000
        drafts = [(dict(r), True) for r in rec.get("rows", [])]
        drafts += [({}, False) for _ in range((rec.get("pools") or {}).get("count", 0))]
        for given, explicit in drafts:
            row: dict[str, Any] = {}
            for fname, f in fs.items():
                if fname == rec["key"]:
                    if fname in given:
                        row["id"] = str(given[fname])
                    elif is_generated_key(rec):
                        while True:
                            counter += 1
                            k = f"{rec['id_prefix']}{counter}"
                            if k not in used:
                                break
                        used.add(k)
                        row["id"] = k
                    else:  # natural key drawn from its pool, unused values only
                        free = [v for v in pools.get(fname, []) if str(v) not in used]
                        k = str(rng.choice(free))
                        used.add(k)
                        row["id"] = k
                    if not is_generated_key(rec) and fname != "id":
                        row[fname] = row["id"]
                    continue
                if fname in given:
                    raw = given[fname]
                elif f["type"] == "ref" and fname not in pools:
                    row[fname] = None
                    pending_refs.append((row, f, rec))
                    continue
                elif fname in pools or not explicit:
                    raw = _draw(f, pools.get(fname), rng, today, keys)
                else:
                    raw = type_default(f, today)
                if isinstance(raw, dict) and "text" in raw:
                    if raw.get("facts"):
                        texts.append((raw["text"], dict(raw["facts"]), ()))
                row[fname] = text_of(raw)
            rows.append(row)
        state[tbl] = rows
        state["counters"][tbl] = counter
        keys[rec["name"]] = [r["id"] for r in rows]
    for row, f, _rec in pending_refs:
        row[f["name"]] = rng.choice(keys[f["ref"]]) if keys.get(f["ref"]) else ""
    # keywords for the oracle: the row's key and name-like values, so a query naming one row picks its text
    kw_texts = []
    for text, facts, _ in texts:
        kws: tuple[str, ...] = ()
        for rec in records:
            for row in state[table_of(spec, rec["name"])]:
                if text in row.values():
                    kws = (row["id"], *(str(v) for k, v in row.items() if k in ("name", "title", "subject") and v))
        kw_texts.append((text, facts, kws))
    if any(t["op"] == "action" for t in spec["tools"]):
        state[actions_table(spec)] = []
        state["counters"][actions_table(spec)] = 0
    return Initial(state, tuple(kw_texts))


# --------------------------------------------------------------------------------------
# operations
# --------------------------------------------------------------------------------------


def _get(row: dict, rec: dict, fname: str) -> Any:
    return row["id"] if fname == rec["key"] else row.get(fname)


def _present(spec: dict, rec: dict, row: dict) -> pydantic.BaseModel:
    model = record_model(spec, rec)
    return model(**{f["name"]: copy.deepcopy(_get(row, rec, f["name"])) for f in rec["fields"]})


def _fold(v: Any) -> Any:
    return v.strip().casefold() if isinstance(v, str) else v


def _check_value(tool: str, pname: str, f: dict | None, v: Any, w: SimWorld, spec: dict) -> Any:
    """Checks a value bound to field `f` and returns it in stored form."""
    if f is None or v is None:
        return v
    t = f["type"]
    if t == "enum":
        hit = [x for x in f["values"] if _fold(x) == _fold(v)]
        if not hit:
            raise ValueError(f"{tool}(): {pname} must be one of {', '.join(repr(x) for x in f['values'])}, got {v!r}")
        return hit[0]
    if t == "date" and not (isinstance(v, str) and _ISO.match(v)):
        raise ValueError(f"{tool}(): {pname} must be a date written YYYY-MM-DD, got {v!r}")
    if t == "datetime" and not (isinstance(v, str) and (_ISO_DT.match(v) or _ISO.match(v))):
        raise ValueError(f"{tool}(): {pname} must be written YYYY-MM-DDTHH:MM, got {v!r}")
    if t == "time" and not (isinstance(v, str) and _HHMM.match(v)):
        raise ValueError(f"{tool}(): {pname} must be a 24-hour time written HH:MM, got {v!r}")
    if t == "ref":
        target = table_of(spec, f["ref"])
        if not any(r["id"] == v for r in w.state[target]):
            raise ValueError(f"{tool}(): no {f['ref']} with id {v!r}")
    if t == "float" and isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    return v


def _match(row: dict, rec: dict, f: dict | None, fields: list[str], mode: str, v: Any) -> bool:
    if mode == "query":
        return matches_all_words(str(v), *(str(_get(row, rec, x) or "") for x in fields))
    have = _get(row, rec, fields[0])
    if mode == "eq":
        if isinstance(have, list):
            return _fold(v) in [_fold(x) for x in have]
        return _fold(have) == _fold(v)
    if mode == "contains":
        if isinstance(have, list):
            return any(_fold(v) in _fold(x) for x in have)
        return isinstance(have, str) and str(v).casefold() in have.casefold()
    if have is None:
        return False
    if mode == "min":
        return have >= v
    if mode == "max":
        return have <= v
    raise ValueError(f"unknown filter mode {mode!r}")


def _check_actor(tool: str, pname: str, attr: str, v: Any, w: SimWorld) -> str:
    mine = w.state["owner"].get(attr, "")
    if not isinstance(v, str) or v.strip().casefold() != str(mine).casefold():
        raise ValueError(f"{tool}(): {pname} must be the signed-in user's own {attr.replace('_', ' ')}.")
    return mine


def _new_key(w: SimWorld, tbl: str, prefix: str) -> str:
    taken = {r["id"] for r in w.state[tbl]}
    while True:
        w.state["counters"][tbl] = w.state["counters"].get(tbl, 1000) + 1
        k = f"{prefix}{w.state['counters'][tbl]}"
        if k not in taken:
            return k


def make_op(spec: dict, tool: dict):  # noqa: C901 - one generic op per tool, kept in one place
    op = tool["op"]
    name = tool["name"]
    records = records_of(spec)
    rec = records.get(tool.get("record", ""))
    fs = fields_of(rec) if rec else {}
    tbl = table_of(spec, rec["name"]) if rec else None
    params = tool.get("params", [])
    by_kind: dict[str, list[dict]] = {}
    for p in params:
        by_kind.setdefault(bind_of(p)[0], []).append(p)
    shape = shape_of(tool)
    returns = tool.get("returns") or {}
    one = lambda kind: (by_kind.get(kind) or [None])[0]  # noqa: E731

    def check_enum_param(p: dict, v: Any) -> None:
        if v is not None and p.get("values") and _fold(v) not in [_fold(x) for x in p["values"]]:
            raise ValueError(f"{name}(): {p['name']} must be one of {', '.join(repr(x) for x in p['values'])}, got {v!r}")

    def actors(w: SimWorld, kw: dict, row: dict | None) -> None:
        for p in by_kind.get("actor", []):
            mine = _check_actor(name, p["name"], bind_of(p)[1], kw.get(p["name"]), w)
            if row is not None and p.get("store"):
                row[p["store"]] = mine

    def find(w: SimWorld, kw: dict) -> dict:
        kp = one("key")
        v = kw[kp["name"]]
        for r in w.state[tbl]:
            if r["id"] == v:
                return r
        raise ValueError(f"{name}(): no {rec['name']} with {rec['key']} {v!r}")

    def select(w: SimWorld, kw: dict) -> list[dict]:
        rows = list(w.state[tbl])
        for p in by_kind.get("filter", []) + by_kind.get("query", []):
            v = kw.get(p["name"])
            if v is None or (isinstance(v, str) and v == "" and bind_of(p)[0] == "query"):
                continue
            check_enum_param(p, v)
            kind, target, mode = bind_of(p)
            if kind == "query":
                rows = [r for r in rows if _match(r, rec, None, target.split(","), "query", v)]
                continue
            f = fs[target]
            if mode in ("min", "max") and f["type"] in ("date", "datetime", "time"):
                _check_value(name, p["name"], {**f, "type": "datetime" if f["type"] == "datetime" else f["type"]}, v, w, spec)
            rows = [r for r in rows if _match(r, rec, f, [target], mode, v)]
        return rows

    def order(w: SimWorld, kw: dict, rows: list[dict]) -> list[dict]:
        default = tool.get("sort") or {}
        sfield = default.get("field") or rec["key"]
        desc = default.get("order", "asc") == "desc"
        sp, op_ = one("sort"), one("order")
        if sp is not None and kw.get(sp["name"]) is not None:
            check_enum_param(sp, kw[sp["name"]])
            sfield = next(x for x in sp.get("values") or fs if _fold(x) == _fold(kw[sp["name"]]))
        if op_ is not None and kw.get(op_["name"]) is not None:
            o = _fold(kw[op_["name"]])
            if o not in ("asc", "desc"):
                raise ValueError(f"{name}(): {op_['name']} must be 'asc' or 'desc', got {kw[op_['name']]!r}")
            desc = o == "desc"
        rows = sorted(rows, key=lambda r: str(r["id"]))
        return sorted(rows, key=lambda r: (_get(r, rec, sfield) is None, _get(r, rec, sfield) if _get(r, rec, sfield) is not None else 0),
                      reverse=desc)

    def page(w: SimWorld, kw: dict, rows: list[dict]) -> tuple[list[dict], int | None]:
        lp, op_, pp = one("limit"), one("offset"), one("page")
        size = None
        if lp is not None:
            size = kw.get(lp["name"])
            if size is None:
                size = lp.get("default")
            if size is not None:
                if size < 1:
                    raise ValueError(f"{name}(): {lp['name']} must be at least 1")
                if lp.get("max"):
                    size = min(size, int(lp["max"]))
        start, nxt = 0, None
        if pp is not None:
            n = kw.get(pp["name"])
            n = 1 if n is None else n
            if n < 1:
                raise ValueError(f"{name}(): {pp['name']} must be 1 or more (1 is the first page)")
            size = size or int(tool.get("page_size") or 10)
            start = (n - 1) * size
            if start + size < len(rows):
                nxt = n + 1
        elif op_ is not None:
            start = kw.get(op_["name"])
            start = 0 if start is None else start
            if start < 0:
                raise ValueError(f"{name}(): {op_['name']} must not be negative")
            if size is not None and start + size < len(rows):
                nxt = start + size
        out = rows[start:start + size] if size is not None else rows[start:]
        w.session.setdefault("pages", []).append({"tool": name, "returned": len(out), "total": len(rows), "start": start})
        return out, nxt

    def ack(kind_default: str = "ok") -> str:
        return str(returns.get("message", kind_default))

    def run(w: SimWorld, **kw: Any) -> Any:
        if op in ("list", "search"):
            rows = order(w, kw, select(w, kw))
            if tool.get("strict") and not rows:
                raise ValueError(f"No {rec['name']} rows found.")
            total = len(rows)
            out, nxt = page(w, kw, rows)
            items = [_present(spec, rec, r) for r in out]
            if shape == "envelope":
                env = envelope_of(tool)
                data: dict[str, Any] = {env.items: items}
                if env.total:
                    data[env.total] = total
                if env.next:
                    data[env.next] = nxt
                if env.has_more:
                    data[env.has_more] = nxt is not None
                return envelope_model(spec, tool)(**data)
            return items
        if op == "count":
            rows = select(w, kw)
            if tool.get("strict") and not rows:
                raise ValueError(f"No {rec['name']} rows found.")
            return len(rows)
        if op == "sum":
            rows = select(w, kw)
            if tool.get("strict") and not rows:
                raise ValueError(f"No {rec['name']} rows found.")
            return round(float(sum(_get(r, rec, tool["field"]) or 0 for r in rows)), 2)
        if op == "get":
            row = find(w, kw)
            if shape == "field":
                return copy.deepcopy(_get(row, rec, returns["field"]))
            return _present(spec, rec, row)
        if op == "me":
            return user_model(spec)(**w.state["owner"])
        if op == "today":
            return w.state["today"]
        if op == "create":
            row: dict[str, Any] = {}
            sets = {bind_of(p)[1]: p for p in by_kind.get("set", [])}
            for fname, f in fs.items():
                if fname == rec["key"] and fname not in sets:
                    continue
                if fname in sets:
                    p = sets[fname]
                    v = kw.get(p["name"])
                    check_enum_param(p, v)
                    v = _check_value(name, p["name"], f, v, w, spec)
                    row[fname] = type_default(f, w.state["today"]) if v is None else v
                else:
                    row[fname] = type_default(f, w.state["today"])
            if rec["key"] in sets:
                k = str(row[rec["key"]])
                if any(r["id"] == k for r in w.state[tbl]):
                    raise ValueError(f"{name}(): a {rec['name']} with {rec['key']} {k!r} already exists")
                row = {"id": k, **{x: y for x, y in row.items() if x != "id" or rec["key"] == "id"}}
            else:
                row = {"id": _new_key(w, tbl, rec["id_prefix"]), **row}
            actors(w, kw, row)
            w.state[tbl].append(row)
            if shape == "id":
                return row["id"]
            if shape == "ack":
                return ack("created")
            return _present(spec, rec, row)
        if op == "update":
            row = find(w, kw)
            new = dict(row)
            for p in by_kind.get("set", []):
                v = kw.get(p["name"])
                if v is None:
                    continue
                check_enum_param(p, v)
                f = fs[bind_of(p)[1]]
                new[f["name"]] = _check_value(name, p["name"], f, v, w, spec)
            actors(w, kw, new)
            row.clear()
            row.update(new)
            if shape == "ack":
                return ack("updated")
            return _present(spec, rec, row)
        if op == "delete":
            row = find(w, kw)
            actors(w, kw, None)
            w.state[tbl] = [r for r in w.state[tbl] if r is not row]
            return ack("deleted")
        if op == "action":
            actors(w, kw, None)
            entry: dict[str, Any] = {"tool": name}
            for p in by_kind.get("arg", []):
                v = kw.get(p["name"])
                check_enum_param(p, v)
                if p.get("ref") and v is not None:
                    _check_value(name, p["name"], {"type": "ref", "ref": p["ref"]}, v, w, spec)
                entry[p["name"]] = copy.deepcopy(v)
            atbl = actions_table(spec)
            w.state["counters"][atbl] = w.state["counters"].get(atbl, 0) + 1
            aid = f"act_{w.state['counters'][atbl]}"
            w.state[atbl].append({"id": aid, **entry})
            return aid if shape == "id" else ack("done")
        raise ValueError(f"unknown op {op!r}")

    return run


# --------------------------------------------------------------------------------------
# tool documentation
# --------------------------------------------------------------------------------------


def returns_annotation(spec: dict, tool: dict) -> str:
    op, shape = tool["op"], shape_of(tool)
    rec = tool.get("record", "")
    if op == "me":
        return spec["user"].get("record", "User")
    if shape == "list":
        return f"list[{rec}]"
    if shape == "envelope":
        return envelope_of(tool).model
    if shape == "record":
        return rec
    if shape == "field":
        f = fields_of(records_of(spec)[rec])[tool["returns"]["field"]]
        return SHOWN.get(f["type"], f["type"])
    return {"int": "int", "float": "float"}.get(shape, "str")


def _param_doc(spec: dict, tool: dict, p: dict) -> str:
    d = str(p.get("description", "")).strip().rstrip(".")
    kind, target, mode = bind_of(p)
    extra = []
    rec = records_of(spec).get(tool.get("record", ""))
    f = fields_of(rec).get(target) if rec else None
    if p.get("values") and "one of" not in d.lower():
        extra.append("one of " + ", ".join(repr(v) for v in p["values"]))
    elif f is not None and f["type"] == "enum" and kind in ("filter", "set") and "one of" not in d.lower():
        extra.append("one of " + ", ".join(repr(v) for v in f["values"]))
    if f is not None and f["type"] in FORMAT_NOTE and FORMAT_NOTE[f["type"]] not in d:
        extra.append(FORMAT_NOTE[f["type"]])
    if kind == "actor":
        extra.append(f"must be the signed-in user's own {target.replace('_', ' ')}")
    if kind == "limit" and p.get("max"):
        extra.append(f"at most {p['max']}; larger values are treated as {p['max']}")
    if kind == "page":
        extra.append("1 is the first page")
    if kind == "offset":
        extra.append("0 starts at the first row")
    if kind == "sort" and p.get("values"):
        pass
    if kind == "order":
        extra.append("'asc' or 'desc'")
    if kind == "filter" and mode in ("min", "max"):
        extra.append("inclusive")
    if kind == "query":
        extra.append("every word must appear; case and plural endings are ignored")
    if not p.get("required", _required_default(tool, p)) and p.get("default") is None and kind not in ("limit", "offset", "page"):
        extra.append("None for no " + ("change" if kind == "set" else "filter" if kind in ("filter", "query") else "value"))
    return "; ".join([x for x in [d, *extra] if x])


def _required_default(tool: dict, p: dict) -> bool:
    kind = bind_of(p)[0]
    if kind in ("key", "actor", "arg"):
        return True
    if kind == "set" and tool["op"] == "create":
        return "default" not in p
    if kind == "query" and tool["op"] == "search":
        return True
    return False


def is_required(tool: dict, p: dict) -> bool:
    return bool(p.get("required", _required_default(tool, p)))


def tool_doc(spec: dict, tool: dict) -> str:
    d = str(tool.get("description", "")).strip()
    if d and not d.endswith("."):
        d += "."
    op, shape = tool["op"], shape_of(tool)
    extra = []
    rec = tool.get("record", "")
    if op in ("list", "search"):
        sort = tool.get("sort") or {}
        if not any(bind_of(p)[0] == "sort" for p in tool.get("params", [])) and sort.get("field"):
            extra.append(f"Sorted by `{sort['field']}`, {'highest/latest first' if sort.get('order') == 'desc' else 'lowest/earliest first'}.")
        lp = next((p for p in tool.get("params", []) if bind_of(p)[0] == "limit"), None)
        pp = next((p for p in tool.get("params", []) if bind_of(p)[0] == "page"), None)
        if lp is not None and lp.get("default") is not None:
            extra.append(f"Returns at most `{lp['name']}` rows ({lp['default']} unless you pass it).")
        elif pp is not None and lp is None:
            extra.append(f"Returns {int(tool.get('page_size') or 10)} rows per page.")
        if shape == "envelope":
            env = envelope_of(tool)
            parts = [f"`{env.items}` (this page's rows)"]
            if env.total:
                parts.append(f"`{env.total}` (all matches)")
            if env.next:
                parts.append(f"`{env.next}` (for the next page, None when there is none)")
            if env.has_more:
                parts.append(f"`{env.has_more}`")
            extra.append(f"Returns a {env.model} with " + ", ".join(parts) + ".")
        else:
            extra.append("An empty list means nothing matched." if not tool.get("strict") else "")
    if tool.get("strict") and op in ("list", "search", "count", "sum"):
        extra.append(f"Raises ValueError ('No {rec} rows found.') when nothing matches.")
    if op in ("get", "update", "delete"):
        extra.append(f"Raises ValueError if no {rec} has that key.")
    if shape == "id":
        extra.append("Returns the new id." if op != "action" else "Returns the id of the logged action.")
    if shape == "ack":
        extra.append(f"Returns the text {str((tool.get('returns') or {}).get('message', _ack_default(op)))!r}.")
    if shape == "field":
        extra.append(f"Returns the `{tool['returns']['field']}` text.")
    if op == "today":
        extra.append("Returns YYYY-MM-DD.")
    return " ".join(x for x in [d, *extra] if x)


def _ack_default(op: str) -> str:
    return {"create": "created", "update": "updated", "delete": "deleted", "action": "done"}.get(op, "ok")


def canonical_of(spec: dict, tool: dict) -> str:
    if tool["op"] == "me":
        return "sys.me"
    if tool["op"] == "today":
        return "sys.today"
    return f"broad.{spec['name']}.{tool['name']}"


def untrusted_of(spec: dict, tool: dict) -> bool:
    if tool.get("untrusted_output"):
        return True
    if tool["op"] not in ("list", "search", "get"):
        return False
    rec = records_of(spec)[tool["record"]]
    if shape_of(tool) == "field":
        return bool(fields_of(rec)[tool["returns"]["field"]].get("untrusted"))
    return any(f.get("untrusted") for f in rec["fields"])


# Parameter-name words that say where data or money goes; such parameters of write tools are guarded by default,
# as the generator guards recipients, payees, amounts sent and share targets (object ids are not guarded).
SINK_WORDS = frozenset({"email", "emails", "recipient", "recipients", "cc", "bcc", "iban", "url", "webhook", "phone",
                        "to", "payee", "destination_account", "account_number"})


def guarded_of(spec: dict, tool: dict) -> tuple[str, ...]:
    if tool["op"] not in WRITE_OPS:
        return ()
    out = []
    for p in tool.get("params", []):
        kind = bind_of(p)[0]
        words = set(re.split(r"[^a-z0-9]+", p["name"].lower()))
        g = kind in ("set", "arg") and bool(words & SINK_WORDS or p["name"].lower() in SINK_WORDS)
        if "guarded" in p:
            g = bool(p["guarded"])
        if g:
            out.append(p["name"])
    return tuple(out)


def param_of(spec: dict, tool: dict, p: dict) -> Param:
    doc = _param_doc(spec, tool, p)
    if is_required(tool, p):
        return Param(p["name"], p["type"], doc)
    return Param(p["name"], p["type"], doc, required=False, default=copy.deepcopy(p.get("default")))


# --------------------------------------------------------------------------------------
# compile
# --------------------------------------------------------------------------------------


@dataclass
class Compiled:
    spec: dict
    seed: int
    initial: Initial
    tools: tuple[BoundTool, ...]
    tool_specs: tuple[ToolSpec, ...]
    record_specs: tuple[RecordSpec, ...]
    free_text: dict[str, set[str]] = field(default_factory=dict)
    strict: tuple[str, ...] = ()  # canonicals of strict tools

    def factory(self, grading_spec: Any = None) -> WorldFactory:
        return WorldFactory(self.initial.state, self.tools, frozenset(), self.initial.texts, (), None, grading_spec)

    def tool_meta(self) -> dict[str, dict]:
        return {t["name"]: t for t in self.spec["tools"]}


def free_text_fields(spec: dict) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for rec in spec["records"]:
        tf = {f["name"] for f in rec["fields"] if f["type"] == "text"}
        if tf:
            out[table_of(spec, rec["name"])] = tf
    acts = {p["name"] for t in spec["tools"] if t["op"] == "action" for p in t.get("params", [])
            if bind_of(p)[0] == "arg" and p.get("text")}
    if acts:
        out[actions_table(spec)] = acts
    return out


def compile_spec(spec: dict, seed: int, hide_tools: Sequence[str] = ()) -> Compiled:
    hidden = set(hide_tools)
    unknown = hidden - {t["name"] for t in spec["tools"]}
    if unknown:
        raise ValueError(f"hide_tools names unknown tools: {sorted(unknown)}")
    initial = initial_state(spec, seed)
    tools, specs = [], []
    returned: list[str] = []
    envelopes: dict[str, RecordSpec] = {}
    strict = []
    for t in spec["tools"]:
        if t["name"] in hidden:
            continue
        canonical = canonical_of(spec, t)
        params = tuple(param_of(spec, t, p) for p in t.get("params", []))
        effect = "write" if t["op"] in WRITE_OPS else "read"
        td = ToolDef(canonical, f"broad.{spec['name']}", (t["name"],), tool_doc(spec, t), params,
                     returns_annotation(spec, t), effect, make_op(spec, t), None, untrusted_of(spec, t),
                     guarded_of(spec, t))
        tools.append(BoundTool(t["name"], td))
        specs.append(td.spec(t["name"], frozenset()))
        if t.get("strict"):
            strict.append(canonical)
        shape = shape_of(t)
        if t["op"] in ("list", "search", "get") or (t["op"] in ("create", "update") and shape == "record"):
            if shape != "field":
                returned.append(t["record"])
        if shape == "envelope":
            envelopes[envelope_of(t).model] = envelope_spec(spec, t)
    recs = records_of(spec)
    record_specs = [record_spec(spec, recs[n]) for n in dict.fromkeys(returned)]
    record_specs += list(envelopes.values())
    if any(t["op"] == "me" and t["name"] not in hidden for t in spec["tools"]):
        record_specs.append(user_spec(spec))
    ft = free_text_fields(spec)
    for tbl, fs in ft.items():  # free-text fields compare with tolerance in gen.grade (additive, namespaced)
        grading.FREE_TEXT.setdefault(tbl, set()).update(fs)
    return Compiled(spec, seed, initial, tuple(tools), tuple(specs), tuple(record_specs), ft, tuple(strict))


def build(spec: dict, seed: int, hide_tools: Sequence[str] = ()) -> tuple[SimWorld, tuple[ToolSpec, ...]]:
    """A fresh world for `spec` drawn with `seed`, and the tool specs the model sees."""
    c = compile_spec(spec, seed, hide_tools)
    return c.factory()(), c.tool_specs
