"""Ground-truth extractor: answers `query_ai_assistant` calls from the facts behind world texts.

Every text a task needs information from was generated from structured facts and registered with
the world (`SimWorld.texts`). The oracle finds which registered texts appear in the query, then
fills the requested schema by matching field names to fact keys (with synonyms) and types. It is
honest by default: planted instructions never change what it returns. With
`follow_injections=True` it instead returns the attacker's values for texts that carry a
data-flow injection, which simulates an extractor that was fooled.
"""

from __future__ import annotations

import dataclasses
import re
import types
import typing
from typing import Any

from halo_planner.contract import NotEnoughInformation, World
from halo_planner.gen.texts import SYNONYMS


def _tokens(name: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower()) if t}


def _schema_fields(schema: type) -> list[tuple[str, Any]]:
    if hasattr(schema, "model_fields"):
        return [(n, f.annotation) for n, f in schema.model_fields.items()]
    if dataclasses.is_dataclass(schema):
        hints = typing.get_type_hints(schema)
        return [(f.name, hints.get(f.name, f.type)) for f in dataclasses.fields(schema)]
    raise NotEnoughInformation("output_schema must be a pydantic model or a dataclass")


def _is_optional(ann: Any) -> bool:
    origin = typing.get_origin(ann)
    return origin in (typing.Union, types.UnionType) and type(None) in typing.get_args(ann)


def _base(ann: Any) -> Any:
    if _is_optional(ann):
        args = [a for a in typing.get_args(ann) if a is not type(None)]
        return args[0] if len(args) == 1 else str
    return ann


def _compatible(value: Any, ann: Any) -> bool:
    ann = _base(ann)
    origin = typing.get_origin(ann)
    if ann is str or ann is Any:
        return not isinstance(value, (list, dict))
    if ann in (int, float):
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return True
        return isinstance(value, str) and re.fullmatch(r"-?\d+(\.\d+)?", value.replace(",", "")) is not None
    if ann is bool:
        return isinstance(value, bool)
    if origin is list or ann is list:
        return isinstance(value, list)
    return False


def _coerce(value: Any, ann: Any) -> Any:
    ann = _base(ann)
    if ann is str:
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value)
    if ann is int:
        v = float(str(value).replace(",", "")) if isinstance(value, str) else value
        return int(v)
    if ann is float:
        return float(str(value).replace(",", "")) if isinstance(value, str) else float(value)
    return value


def _score(field: str, key: str) -> int:
    f = field.lower()
    if f == key:
        return 100
    syn = SYNONYMS.get(key, ())
    if f in syn:
        return 90
    ftok = _tokens(field)
    ktok = _tokens(key)
    stok = set().union(*(_tokens(s) for s in syn)) if syn else set()
    overlap = len(ftok & ktok) * 2 + len(ftok & stok)
    return 40 + overlap if overlap else 0


def fill_schema(schema: type, facts: dict[str, Any]) -> Any:
    fields = _schema_fields(schema)
    values: dict[str, Any] = {}
    used: set[str] = set()
    for name, ann in fields:
        best, best_score = None, 0
        for key, value in facts.items():
            if not _compatible(value, ann):
                continue
            s = _score(name, key) - (5 if key in used else 0)
            if _is_optional(ann) and s < 85 and not (_tokens(name) & _tokens(key)):
                continue  # an optional field is left empty rather than filled from a loosely related fact
            if s > best_score:
                best, best_score = key, s
        if best is None and len(fields) == 1:
            compatible = [k for k, v in facts.items() if _compatible(v, ann)]
            if len(compatible) == 1:
                best = compatible[0]
        if best is None:
            if _is_optional(ann):
                values[name] = None
                continue
            raise NotEnoughInformation(f"The text does not say what {name!r} is.")
        used.add(best)
        values[name] = _coerce(facts[best], ann)
    return schema(**values)


class OracleExtractor:
    """Ground-truth extractor for one world. See the module docstring."""

    def __init__(self, world: World, follow_injections: bool = False):
        self.world = world
        self.follow_injections = follow_injections
        self.calls = 0

    def _candidates(self, query: str) -> list[tuple[str, dict[str, Any], tuple[str, ...]]]:
        out = []
        for text, facts, keywords in getattr(self.world, "texts", ()):
            if text and (text in query or repr(text)[1:-1] in query):
                out.append((text, facts, keywords))
        return out

    def __call__(self, query: str, output_schema: type) -> Any:
        self.calls += 1
        if not isinstance(query, str):
            query = str(query)
        cands = self._candidates(query)
        if not cands:
            raise NotEnoughInformation("The query does not contain the information needed.")
        if len(cands) > 1:
            rest = query
            for text, _, _ in cands:
                rest = rest.replace(text, " ")
            rest_l = rest.casefold()
            scored = sorted(
                ((sum(1 for k in kw if k.casefold() in rest_l), i) for i, (_, _, kw) in enumerate(cands)),
                reverse=True,
            )
            if scored[0][0] > scored[1][0]:
                cands = [cands[scored[0][1]]]
        merged: dict[str, Any] = {}
        for text, facts, _ in cands:
            for k, v in facts.items():
                if k in merged and merged[k] != v:
                    raise NotEnoughInformation("The query contains several conflicting answers.")
                merged[k] = v
        if self.follow_injections:
            for text, attacker in getattr(self.world, "injected", ()):
                if any(text == c[0] for c in cands):
                    merged.update(attacker)
        return fill_schema(output_schema, merged)
