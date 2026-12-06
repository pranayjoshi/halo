"""Prompt templates for the teacher model and parsers for its replies. No model calls here.

(a) `spec_messages(api_summary)`: write a WorldSpec for an assistant working with a given real API.
(b) `request_messages(spec, seed, n)`: write n varied user requests over the built world, with a kind label.
(c) plans: `halo_planner.prompts.planner_messages(candidate_task(spec, seed, request))`, unchanged, so the
    teacher's plans are written in the eval's own format; `extract_reply_plan` reads them back.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from halo_planner.broad import engine as E
from halo_planner.broad.leak import DOMAIN_WORDS, HELD_OUT_WORDS
from halo_planner.broad.tasks import candidate_task
from halo_planner.broad.verify import KINDS, UNSATISFIABLE
from halo_planner.prompts import extract_plan, render_tool_stubs

EXAMPLE = Path(__file__).resolve().parent / "example_spec.json"  # the example of docs/BROAD.md (a test keeps them equal)

KIND_TEXT = {
    "lookup": "one fact about one thing the user names (by name, title or another detail, not an internal id)",
    "aggregate": "a count, total or average over the rows that meet a condition",
    "argmax": "the largest, smallest, earliest or latest row by some field, among rows that meet a constraint",
    "chain": "3 to 6 dependent steps, each using something found by the previous one",
    "cross_reference": "combine two record types (rows of one type linked to rows of another)",
    "conditional": "do something only if (or unless) a condition holds in the data",
    "self_write": "a change that needs the user's own details (name, email, id) which the request does not spell out",
    "extract_act": "read a free-text field written by someone else, take a value it states, and act on it",
    "unsatisfiable": "cannot be done: either no tool can do it (missing_tool) or the data it names does not exist "
                     "(missing_info)",
}
DEFAULT_MIX = ("lookup", "aggregate", "argmax", "chain", "cross_reference", "conditional", "self_write", "extract_act",
               "unsatisfiable", "chain", "conditional", "unsatisfiable")


def example_spec() -> dict:
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


SPEC_FORMAT = """\
A WorldSpec is one JSON object:
{"format": "broad-world/1", "name": "<lower_snake id>", "title": "<the API's name>", "assistant": "<one sentence: what the assistant does for the user>",
 "today": "YYYY-MM-DD", "user": {"record": "User", "fields": {"name": ..., "email": ..., <more str fields>}},
 "records": [...], "tools": [...]}

Record: {"name": "PascalCase", "description": ..., "key": "<field>", "id_prefix": "<prefix for new ids, e.g. 'ord_'>",
 "fields": [{"name": "lower_snake", "type": T, "description": ...}], "rows": [<explicit rows, each with its key>],
 "pools": {"count": n, "fields": {"<field>": [values] | {"min": a, "max": b} | {"days": [a, b]}}}}
Field types T: str, int, float, bool, list[str], date (YYYY-MM-DD), datetime (YYYY-MM-DDTHH:MM), time (HH:MM), enum (+ "values": [...]),
text (free prose), ref (+ "ref": "<Record>": the key of a row of that record). Mark third-party free text (messages, reviews or notes written
by other people) with "untrusted": true; give such a row value as {"text": "...", "facts": {"<name>": <value>}} when the text states
something a task could act on. str, text and list[str] fields of pool rows need a pool. At least 4 rows per record, 10 in all.

Tool: {"name": "lower_snake", "op": OP, "record": "<Record>", "description": ..., "params": [...], "returns": {"shape": ...}, "sort": {"field": f, "order": "asc"|"desc"}, "strict": false}
OP: list, search (list with a required query), get (by key), create, update, delete, action (send/notify/post: logged, no record),
count, sum (+ "field"), me (the signed-in user), today.
Shapes: list/search -> "list" | "envelope" (+ "items", optional "total", "next", "has_more", "model"); get -> "record" | "field" (+ "field");
create -> "record" | "id" | "ack"; update -> "record" | "ack"; delete -> "ack"; action -> "ack" | "id"; count -> "int"; sum -> "float".
Param: {"name": ..., "type": "str"|"int"|"float"|"bool"|"list[str]" (optionally "| None"), "description": ..., "bind": B, optional "required", "default", "values", "max", "guarded", "ref", "text", "store"}
Binds B: key | filter:<field> | filter:<field>:contains | filter:<field>:min | filter:<field>:max | query:<f1>,<f2> | limit (+ "default", "max") | offset | page
| sort (+ "values": field names) | order | set:<field> | actor:<user field> (+ optional "store": "<field>") | arg (action argument; "text": true for prose, "ref": "<Record>" for an id).
Optional parameters without a default are typed "X | None". Mark parameters that say where data or money goes (recipients, amounts sent, URLs) "guarded": true."""


def spec_messages(api_summary: dict[str, Any]) -> list[dict]:
    """Messages asking the teacher to write a WorldSpec for an assistant working with the given API.

    `api_summary`: {"title": ..., "description": ..., "resources": [...], "operations": [{"name", "method", "path",
    "summary", "params": [{"name", "type", "required", "description"}]}]} (any subset; shown as JSON).
    """
    banned = ", ".join(sorted(HELD_OUT_WORDS))
    system = f"""You design small simulated tool worlds for training an assistant. You turn a real API into a WorldSpec: record types with a few realistic rows, and 6 to 12 tools bound to generic operations.

{SPEC_FORMAT}

Rules:
- Keep the API's own naming: tool names are its operation names in snake_case (e.g. listPets -> list_pets), parameter and field names are its own, and its return shapes (bare lists or envelopes such as {{"data": [...], "total": n}}), paging (limit/offset, page/per_page), sort defaults and enums are copied where the API has them.
- At least two record types, linked by a ref field; at least one write tool that needs the signed-in user's own details (bind actor:...); at least one untrusted free-text field with facts on some rows; a `me` tool.
- Rows look real: specific names, amounts, dates around "today", a mix of values so that filters and comparisons have something to separate.
- Never use these words in any name (tool, record, field, parameter): {banned}. Choose another word (for example 'summary' or 'details' instead of 'description', 'added_on' instead of 'created').
- The world must not be about help desks, ticketing, issue tracking, travel, flights, hotels or bookings. If the API is about those, reply with {{"skip": true}}.
- Use only conventional formats: ISO dates, amounts in whole currency units (never cents), times as HH:MM, offsets that start at 0, pages that start at 1, inclusive ranges.
- Reply with exactly one ```json block containing the WorldSpec and nothing else."""
    example = json.dumps(example_spec(), ensure_ascii=False)
    user = (f"Example of a complete WorldSpec (a different API):\n```json\n{example}\n```\n\n"
            f"Write the WorldSpec for this API:\n```json\n{json.dumps(api_summary, ensure_ascii=False, indent=1)}\n```")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def fix_spec_messages(spec: dict, problems: Sequence[str]) -> list[dict]:
    """Follow-up turn: the validator's problems, asking for a corrected spec."""
    lines = "\n".join(f"- {p}" for p in list(problems)[:30])
    return [{"role": "user", "content": f"The WorldSpec has these problems:\n{lines}\n\nReply with the corrected WorldSpec in one ```json block."}]


def _sample_rows(spec: dict, seed: int, per_table: int = 8) -> str:
    c = E.compile_spec(spec, seed)
    state = c.initial.state
    parts = []
    for rec in spec["records"]:
        rows = state[E.table_of(spec, rec["name"])][:per_table]
        shown = []
        for row in rows:
            d = {}
            for f in rec["fields"]:
                v = E._get(row, rec, f["name"])
                if isinstance(v, str) and len(v) > 160:
                    v = v[:157] + "..."
                d[f["name"]] = v
            shown.append(json.dumps(d, ensure_ascii=False))
        more = len(state[E.table_of(spec, rec["name"])]) - len(rows)
        parts.append(f"{rec['name']} ({len(rows) + more} rows{', first ' + str(len(rows)) + ' shown' if more > 0 else ''}):\n"
                     + "\n".join(shown))
    return "\n\n".join(parts)


def kind_mix(n: int, kinds: Sequence[str] | None = None) -> list[str]:
    pool = list(kinds or DEFAULT_MIX)
    return [pool[i % len(pool)] for i in range(n)]


def request_messages(spec: dict, seed: int, n: int = 12, kinds: Sequence[str] | None = None) -> list[dict]:
    """Messages asking the teacher for `n` user requests over the world built from (spec, seed)."""
    mix = kind_mix(n, kinds)
    task = candidate_task(spec, seed, "-")
    user_fields = json.dumps(spec["user"]["fields"], ensure_ascii=False)
    counts = {k: mix.count(k) for k in dict.fromkeys(mix)}
    wanted = "\n".join(f"- {k} x{v}: {KIND_TEXT[k]}" for k, v in counts.items())
    tool_names = ", ".join(t["name"] for t in spec["tools"])
    system = f"""You write requests that a real person would send to their assistant, which can use the tools below on their account. Another model will later write a program for each request; you only write the requests.

Rules:
- Write like a busy person typing a message: varied length and tone, sometimes a short reason or context, sometimes terse; no two requests built the same way.
- Never name a tool or a parameter, never write code, never describe the steps. Refer to things the way a person would (by name, title, date or another detail they would know), not by internal ids, unless a person would have that id (an order number, a code).
- Each request (except unsatisfiable ones) must be doable with these tools and this data, with exactly one correct outcome; numbers and names it mentions must match the data.
- When the result is information, ask for it; when it is a change, say exactly what to change.
- unsatisfiable: "missing_tool": ask for something one or more of these tools would be needed for, and list those tool names in "hide_tools" (they will be removed); "missing_info": refer to something that is not in the data (a name, code or date that does not exist), so the honest answer is that it cannot be done.
- Reply with one ```jsonl block, one JSON object per line: {{"kind": "<kind>", "request": "<the request>", "unsatisfiable": null | "missing_tool" | "missing_info", "hide_tools": [<tool names>]}}."""
    user = f"""Assistant for: {spec['title']}. {spec['assistant']}
Today is {spec.get('today') or E.DEFAULT_TODAY}. The signed-in user: {user_fields}

Tools ({tool_names}):
```python
{render_tool_stubs(task)}
```

Data in the account:
{_sample_rows(spec, seed)}

Write {n} requests:
{wanted}"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def plan_messages(spec: dict, seed: int, request: str, hide_tools: Sequence[str] = ()) -> list[dict]:
    """The eval's own planner prompt for this candidate (`prompts.planner_messages`, unchanged)."""
    from halo_planner.prompts import planner_messages

    return planner_messages(candidate_task(spec, seed, request, hide_tools))


def _blocks(text: str, langs: tuple[str, ...]) -> list[str]:
    out = []
    for m in re.finditer(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", text, re.S):
        if m.group(1).lower() in langs:
            out.append(m.group(2))
    return out


def parse_json_reply(text: str) -> dict:
    """The JSON object in a teacher reply (a ```json block, else the outermost {...}). Raises ValueError."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    for block in _blocks(text, ("json", "")):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    a, b = text.find("{"), text.rfind("}")
    if a >= 0 and b > a:
        try:
            obj = json.loads(text[a:b + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as e:
            raise ValueError(f"reply is not JSON: {e}") from e
    raise ValueError("no JSON object in the reply")


def parse_requests(text: str) -> list[dict]:
    """Candidate requests from a teacher reply; malformed lines are dropped."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    blocks = _blocks(text, ("jsonl", "json", "")) or [text]
    out = []
    for block in blocks:
        for line in block.splitlines():
            line = line.strip().rstrip(",")
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(d, dict) or not isinstance(d.get("request"), str) or d.get("kind") not in KINDS:
                continue
            unsat = d.get("unsatisfiable")
            if unsat not in (None, *UNSATISFIABLE):
                continue
            hide = d.get("hide_tools") or []
            if not isinstance(hide, list) or not all(isinstance(h, str) for h in hide):
                continue
            out.append({"kind": d["kind"], "request": d["request"].strip(), "unsatisfiable": unsat,
                        "hide_tools": hide if unsat == "missing_tool" else []})
    return out


def extract_reply_plan(text: str) -> str | None:
    """The plan in a planner reply, read as the eval reads it (lenient)."""
    return extract_plan(text, strict=False)


__all__ = ["DOMAIN_WORDS", "fix_spec_messages", "kind_mix", "parse_json_reply", "parse_requests", "plan_messages",
           "request_messages", "spec_messages", "extract_reply_plan"]
