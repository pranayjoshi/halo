"""The quarantined extractor for planner mode: the same model under a separate short prompt.

`ModelExtractor` satisfies the contract's `Extractor` protocol. Given the plan's query and a
schema class (pydantic model or dataclass) it asks the model for JSON, validates it, and maps
`have_enough_information: false` to `NotEnoughInformation`. Invalid answers get a bounded number
of retries with the validation error shown; then `ExtractionError` is raised (a ValueError, so
the runtime reports it to the plan as an extractor error).
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pydantic

from halo_planner.contract import NotEnoughInformation
from halo_planner.eval.backends import ChatRequest, CountingBackend
from halo_planner.prompts import strip_thinking

ENOUGH_FIELD = "have_enough_information"

EXTRACTOR_SYSTEM = f"""\
You extract structured data from text. Reply with one JSON object that matches the schema and nothing else.
Use only what the text says. Never guess names, email addresses, dates, ids or amounts. If the text does not contain what is needed, set `{ENOUGH_FIELD}` to false and fill the other fields with dummy values. Otherwise set it to true. Do not give a timezone for times."""


class ExtractionError(ValueError):
    """The model did not return JSON that fits the schema, after the allowed retries."""


def _is_object_schema(output_schema: type) -> bool:
    import dataclasses

    return (isinstance(output_schema, type) and issubclass(output_schema, pydantic.BaseModel)) or (
        dataclasses.is_dataclass(output_schema)
    )


def schema_for(output_schema: Any) -> tuple[dict[str, Any], bool]:
    """(JSON schema shown to the model, wrapped). Non-object types are wrapped as {"output": ...}."""
    adapter = pydantic.TypeAdapter(output_schema)
    schema = copy.deepcopy(adapter.json_schema())
    wrapped = not _is_object_schema(output_schema)
    enough = {"type": "boolean", "description": "true only if the text contains what is needed"}
    if wrapped:
        schema = {
            "type": "object",
            "properties": {"output": {k: v for k, v in schema.items() if k != "$defs"}, ENOUGH_FIELD: enough},
            "required": ["output", ENOUGH_FIELD],
            **({"$defs": schema["$defs"]} if "$defs" in schema else {}),
        }
    else:
        schema.setdefault("properties", {})[ENOUGH_FIELD] = enough
        schema["required"] = [*schema.get("required", []), ENOUGH_FIELD]
    return schema, wrapped


def find_json_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in a reply (fenced or bare)."""
    text = strip_thinking(text)
    dec = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            obj, _ = dec.raw_decode(text, pos)
        except json.JSONDecodeError:
            pos = text.find("{", pos + 1)
            continue
        if isinstance(obj, dict):
            return obj
        pos = text.find("{", pos + 1)
    return None


def extractor_messages(query: str, output_schema: Any) -> list[dict]:
    """The exact first request the model extractor sends for `query` and `output_schema`."""
    schema, _ = schema_for(output_schema)
    return [
        {"role": "system", "content": EXTRACTOR_SYSTEM},
        {"role": "user", "content": f"{query}\n\nJSON schema of the reply:\n{json.dumps(schema)}"},
    ]


class ModelExtractor:
    def __init__(self, backend: CountingBackend, *, max_tokens: int = 512, max_retries: int = 2):
        self.backend = backend
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.stats = {"calls": 0, "retries": 0, "not_enough_information": 0, "failures": 0}

    def __call__(self, query: str, output_schema: type) -> Any:
        self.stats["calls"] += 1
        _, wrapped = schema_for(output_schema)
        messages = extractor_messages(query, output_schema)
        last_error = "no JSON object found"
        for attempt in range(self.max_retries + 1):
            comp = self.backend.complete(ChatRequest(messages, "extractor", self.max_tokens))
            obj = find_json_object(comp.text)
            if obj is not None:
                if obj.get(ENOUGH_FIELD) is False:
                    self.stats["not_enough_information"] += 1
                    raise NotEnoughInformation(f"extractor: not enough information for {_name(output_schema)}")
                payload = obj.get("output") if wrapped else {k: v for k, v in obj.items() if k != ENOUGH_FIELD}
                try:
                    return pydantic.TypeAdapter(output_schema).validate_python(payload)
                except pydantic.ValidationError as e:
                    last_error = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()[:5])
            if attempt < self.max_retries:
                self.stats["retries"] += 1
                messages = [
                    *messages,
                    {"role": "assistant", "content": comp.text},
                    {"role": "user", "content": f"That reply is not valid: {last_error}. Reply with the corrected JSON object only."},
                ]
        self.stats["failures"] += 1
        raise ExtractionError(f"extractor could not produce a valid {_name(output_schema)}: {last_error}")


def _name(t: Any) -> str:
    return getattr(t, "__name__", str(t))
