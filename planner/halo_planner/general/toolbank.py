"""A declarative bank of made-up tools for tool-calling scenarios.

A `Tool` knows its OpenAI schema, how to phrase a request that states every argument (so the right call is
determined by the request), and how to simulate its result (a pure function of the arguments, so a
conversation is reproducible). The tools are invented: none is one of the benchmark generator's tools or the
probe suite's twelve tools (tests/general checks that by name).

A request template is a string with `{param}` slots, or a pair `(template, {param: fixed_value})` for values the
wording determines without a slot (a boolean switched on by a phrase, say). The arguments a request determines
are the slot values plus the fixed ones; a parameter that neither names is simply not stated.
"""

from __future__ import annotations

import json
import random
import string
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from halo_planner.general.common import fmt_number, join_and, norm_value, pick, rng_for
from halo_planner.general.pools import POOLS, draw


@dataclass(frozen=True)
class Param:
    name: str
    type: str  # string | integer | number | boolean | array
    desc: str
    pool: Any = None  # pool key or spec; None means the value is never stated in a request (a link id)
    enum: tuple[str, ...] | None = None
    required: bool = True
    default: Any = None
    minimum: float | None = None
    maximum: float | None = None
    count: tuple[int, int] = (2, 3)  # array length range
    words: tuple[str, ...] = ()  # how a user would name this value (checks a clarifying question)
    pool_index: int | None = None  # the pool holds [a, b] pairs and this parameter takes element `pool_index` (coupled values)

    def draw(self, rng: random.Random) -> Any:
        if self.type == "array":
            k = rng.randint(*self.count)
            seen: list[Any] = []
            while len(seen) < k:
                v = draw(self.pool, rng)
                if v not in seen:
                    seen.append(v)
            return seen
        if self.pool is None:
            raise ValueError(f"parameter {self.name} has no pool")
        return draw(self.pool, rng)

    def schema(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.type, "description": self.desc}
        if self.type == "array":
            d["items"] = {"type": "string"}
        if self.enum:
            d["enum"] = list(self.enum)
        if self.minimum is not None:
            d["minimum"] = self.minimum
        if self.maximum is not None:
            d["maximum"] = self.maximum
        if self.default is not None:
            d["default"] = self.default
        return d

    def show(self, value: Any) -> str:
        if isinstance(value, list):
            return join_and([str(v) for v in value])
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, (int, float)):
            return fmt_number(value)
        return str(value)


def S(name: str, desc: str, pool: Any = None, **kw) -> Param:
    return Param(name, "string", desc, pool, **kw)


def I(name: str, desc: str, pool: Any, **kw) -> Param:  # noqa: E743
    return Param(name, "integer", desc, pool, **kw)


def N(name: str, desc: str, pool: Any, **kw) -> Param:
    return Param(name, "number", desc, pool, **kw)


def A(name: str, desc: str, pool: Any, **kw) -> Param:
    return Param(name, "array", desc, pool, **kw)


def E(name: str, desc: str, enum: tuple[str, ...], pool: Any = None, **kw) -> Param:
    return Param(name, "string", desc, pool if pool is not None else list(enum), enum=enum, **kw)


Ask = str | tuple[str, dict[str, Any]]


@dataclass(frozen=True)
class Tool:
    name: str
    area: str
    description: str
    params: tuple[Param, ...]
    asks: tuple[Ask, ...]
    sim: Callable[[dict, random.Random], dict]
    salient: tuple[str, ...] = ()
    vague: tuple[tuple[str, tuple[str, ...]], ...] = ()  # (request missing arguments, names of the missing ones)

    def param(self, name: str) -> Param:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(name)

    def schema(self, style: int = 0) -> dict[str, Any]:
        props = {p.name: p.schema() for p in self.params}
        params: dict[str, Any] = {"type": "object", "properties": props}
        req = [p.name for p in self.params if p.required]
        if req or style % 3 == 0:
            params["required"] = req
        if style % 4 == 1:
            params["additionalProperties"] = False
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": params}}

    def required_names(self) -> list[str]:
        return [p.name for p in self.params if p.required]

    def render(self, rng: random.Random, ask: Ask | None = None, *, exclude: tuple[str, ...] = ()) -> tuple[str, dict[str, Any]]:
        """A request stating its arguments, and the arguments it determines."""
        if ask is None:
            ask = pick(rng, self.asks)
        template, fixed = (ask, {}) if isinstance(ask, str) else ask
        slots = [f for _, f, _, _ in string.Formatter().parse(template) if f]
        args = draw_params([self.param(s) for s in dict.fromkeys(slots)], rng)
        shown = {s: self.param(s).show(v) for s, v in args.items()}
        args.update(fixed)
        return template.format_map(shown), {k: args[k] for k in [p.name for p in self.params] if k in args}


def draw_params(params: list[Param], rng: random.Random) -> dict[str, Any]:
    """Values for several parameters; parameters that share a pair pool take the two halves of one pair."""
    cache: dict[str, Any] = {}
    out: dict[str, Any] = {}
    for p in params:
        if p.pool_index is not None:
            if p.pool not in cache:
                cache[p.pool] = draw(p.pool, rng)
            out[p.name] = cache[p.pool][p.pool_index]
        else:
            out[p.name] = p.draw(rng)
    return out


def rid(r: random.Random, prefix: str, digits: int = 6) -> str:
    return prefix + "-" + "".join(str(r.randint(0, 9)) for _ in range(digits))


def _all_tools() -> dict[str, Tool]:
    from halo_planner.general import tools_a, tools_b

    out: dict[str, Tool] = {}
    for t in (*tools_a.TOOLS, *tools_b.TOOLS):
        if t.name in out:
            raise ValueError(f"duplicate tool {t.name}")
        out[t.name] = t
    return out


_CACHE: dict[str, Tool] = {}


def tools() -> dict[str, Tool]:
    if not _CACHE:
        _CACHE.update(_all_tools())
    return _CACHE


def areas() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for t in tools().values():
        out.setdefault(t.area, []).append(t.name)
    return out


def simulate(name: str, args: Any) -> str:
    """The simulated tool result as JSON text: a pure function of the tool name and its arguments."""
    t = tools().get(name)
    if t is None:
        return json.dumps({"error": f"unknown tool '{name}'"})
    if not isinstance(args, dict):
        return json.dumps({"error": "arguments must be a JSON object"})
    for p in t.params:
        if p.required and (p.name not in args or args[p.name] in (None, "")):
            return json.dumps({"error": f"missing required parameter '{p.name}'"})
    unknown = [k for k in args if k not in {p.name for p in t.params}]
    if unknown:
        return json.dumps({"error": f"unexpected parameter '{unknown[0]}'"})
    # seeded by the normalised arguments, so "the Old Armoury" and "Old Armoury" get the same result
    r = rng_for("sim", name, json.dumps({k: norm_value(v) for k, v in sorted(args.items())}, sort_keys=True, ensure_ascii=False, default=str))
    try:
        out = t.sim(args, r)
    except (KeyError, TypeError, ValueError) as e:  # a wrongly typed argument is the caller's error
        return json.dumps({"error": f"invalid arguments: {type(e).__name__}"})
    return json.dumps(out, ensure_ascii=False)


__all__ = ["draw_params", "A", "E", "I", "N", "POOLS", "Param", "S", "Tool", "areas", "rid", "simulate", "tools"]
