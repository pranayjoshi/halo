"""Muse Glimmer ("ATEM") support for the eval: model family, pinned template, reply decoding, early stop.

Pure helpers, no torch. Qwen is the default family and nothing here is reached for it.

What a Glimmer reply looks like (generation starts after the template's bare `<|start|>assistant`):

    ` to=self<|message|>reasoning...<|eom|><|start|>assistant to=user<|message|>the answer<|eot|>`
    ` to=self<|message|>reasoning...<|eom|><|start|>assistant to=search_emails<|message|><atem:function_calls>
     <atem:invoke name="search_emails">
     <atem:parameter name="query">Remy</atem:parameter>
     </atem:invoke>
     </atem:function_calls><|eot|>`

A reply is one or more segments. `to=self` is reasoning and is dropped; `to=user` is the text we score;
`to=<tool>` carries one or more calls. Strings are written raw, lists and objects as JSON, booleans as
true/false (the template's own instructions). The pinned template is `templates/muse-glimmer-reasoning-effort.jinja`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from halo_planner.eval.stopping import Stopper

QWEN = "qwen"
GLIMMER = "muse_glimmer"
FAMILIES = (QWEN, GLIMMER)

GLIMMER_SCHEDULE = "waves"  # how episodes share the backend by default (see cli --schedule)
GLIMMER_REASONING = "low"  # fixed for the untrained and the trained model alike
REASONING_LEVELS = ("low", "medium", "high", "xhigh")
# Token caps the Glimmer command uses by default: the model reasons before it answers, so the Qwen caps
# (768 / 512 / 256) cut it off in the reasoning and score the cap, not the model.
GLIMMER_CAPS = {"planner": 4096, "native": 4096, "extractor": 2048}
QWEN_CAPS = {"planner": 768, "native": 512, "extractor": 256}

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "muse-glimmer-reasoning-effort.jinja"
TEMPLATE_SHA256 = "d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56"


def template_text() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def template_sha256() -> str:
    return hashlib.sha256(TEMPLATE_PATH.read_bytes()).hexdigest()


def template_kwargs(reasoning: str | None) -> dict[str, Any]:
    """Extra variables for `apply_chat_template`: the level goes in through the template's own variable."""
    return {"reasoning_effort": reasoning or GLIMMER_REASONING}


# --------------------------------------------------------------------------------------
# Which family is this model?
# --------------------------------------------------------------------------------------


def detect_family(model: str | None, adapter: str | None = None, *, model_type: str | None = None) -> str:
    """`muse_glimmer` or `qwen` (anything else keeps the Qwen behaviour). Looks at, in order: the `model_type` the
    caller read from the model config, a local `config.json`, the adapter's `adapter_config.json` base model, and
    finally the names (a model id or path that contains "glimmer")."""
    if model_type:
        return GLIMMER if model_type.startswith("muse_glimmer") else QWEN
    for src in (model, adapter):
        mt = _local_model_type(src)
        if mt:
            return GLIMMER if mt.startswith("muse_glimmer") else QWEN
    names = [model or "", adapter or ""]
    base = _adapter_base(adapter)
    if base:
        names.append(base)
    return GLIMMER if any("glimmer" in n.lower() for n in names) else QWEN


def _local_model_type(path: str | None) -> str | None:
    if not path or not os.path.isfile(os.path.join(path, "config.json")):
        return None
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            return json.load(f).get("model_type")
    except (OSError, ValueError):
        return None


def _adapter_base(adapter: str | None) -> str | None:
    if not adapter or not os.path.isfile(os.path.join(adapter, "adapter_config.json")):
        return None
    try:
        with open(os.path.join(adapter, "adapter_config.json"), encoding="utf-8") as f:
            return json.load(f).get("base_model_name_or_path")
    except (OSError, ValueError):
        return None


def default_caps(family: str) -> dict[str, int]:
    return dict(GLIMMER_CAPS if family == GLIMMER else QWEN_CAPS)


# --------------------------------------------------------------------------------------
# Decoding a reply
# --------------------------------------------------------------------------------------

# Tokens that frame segments. Anything else in this list is removed from the text we keep.
SEGMENT_SPECIALS = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>", "<|begin_of_text|>")
_GENERATION_PROMPT = "<|start|>assistant"

_SEGMENT = re.compile(
    r"<\|start\|>assistant(?:[ \t]+to=([^\s<]*))?[ \t]*<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|<\|start\|>|\Z)",
    re.S,
)
_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]*)"\s*>(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter\s+name="([^"]*)"\s*>(.*?)</atem:parameter>', re.S)
_FUNCTION_CALLS = re.compile(r"</?atem:function_calls>")


@dataclass(frozen=True)
class Segment:
    recipient: str  # "self", "user" or a tool name ("user" when the header names none)
    body: str


def split_segments(raw: str) -> list[Segment]:
    """Segments of one generated reply (decoded with special tokens kept). Text with no segment header at all is
    returned as one `user` segment, so a server that already stripped the framing still works."""
    text = raw if raw.lstrip().startswith("<|start|>") else _GENERATION_PROMPT + raw
    segs = [Segment(m.group(1) or "user", m.group(2)) for m in _SEGMENT.finditer(text)]
    if not segs and "<|message|>" not in raw:
        head = raw.lstrip()
        if head.startswith("to=") or head.startswith("<|") or "<|" in raw:
            return []  # cut off inside a segment header: no text yet
        return [Segment("user", raw)]
    return segs


def _drop_specials(text: str, specials: Sequence[str] = SEGMENT_SPECIALS) -> str:
    for s in specials:
        text = text.replace(s, "")
    return text


def _schema_types(schema: Any) -> set[str]:
    """Every JSON type a parameter schema allows (through anyOf / oneOf / a type list)."""
    out: set[str] = set()
    if not isinstance(schema, dict):
        return out
    t = schema.get("type")
    if isinstance(t, str):
        out.add(t)
    elif isinstance(t, list):
        out.update(x for x in t if isinstance(x, str))
    for key in ("anyOf", "oneOf"):
        for sub in schema.get(key) or ():
            out |= _schema_types(sub)
    return out


def _json_matches(value: Any, types: set[str]) -> bool:
    if isinstance(value, bool):
        return "boolean" in types
    if isinstance(value, int):
        return "integer" in types or "number" in types
    if isinstance(value, float):
        return "number" in types
    if isinstance(value, list):
        return "array" in types
    if isinstance(value, dict):
        return "object" in types
    return value is None and "null" in types


def coerce_parameter(raw: str, schema: Any = None) -> Any:
    """One `<atem:parameter>` value to a Python value. Strings stay raw (spaces are not stripped); lists, objects,
    numbers and booleans are JSON. With the parameter's schema the type decides; without it, only a value that is
    clearly JSON (a list, an object, true/false/null) is converted."""
    types = _schema_types(schema)
    stripped = raw.strip()
    if types:
        if stripped == "null" and "null" in types:  # the literal null for a nullable parameter
            return None
        if types <= {"string", "null"}:
            return raw
        try:
            value = json.loads(stripped)
        except ValueError:
            return raw
        if _json_matches(value, types):
            return value
        return raw  # e.g. the text "123" for a parameter that may be a string or an integer
    if stripped[:1] in "[{" or stripped in ("true", "false", "null"):
        try:
            return json.loads(stripped)
        except ValueError:
            return raw
    return raw


def _tool_index(tools: Sequence[dict] | None) -> dict[str, dict[str, Any]]:
    """tool name -> its parameter schemas, from OpenAI `tools=` entries."""
    out: dict[str, dict[str, Any]] = {}
    for t in tools or ():
        fn = t.get("function", t)
        out[fn.get("name", "")] = (fn.get("parameters") or {}).get("properties") or {}
    return out


def parse_calls(body: str, tools: Sequence[dict] | None = None) -> list[tuple[str, dict[str, Any] | None, str]]:
    """(tool name, arguments, raw arguments as JSON text) for each complete `<atem:invoke>` in a segment body.
    An invoke the reply was cut inside is not a call."""
    index = _tool_index(tools)
    calls: list[tuple[str, dict[str, Any] | None, str]] = []
    for m in _INVOKE.finditer(_FUNCTION_CALLS.sub("", body)):
        name = m.group(1).strip()
        if name not in index and "." in name and name.rsplit(".", 1)[1] in index:
            name = name.rsplit(".", 1)[1]  # "namespace.tool": the eval's tools have no namespace
        props = index.get(name, {})
        args = {k: coerce_parameter(v, props.get(k)) for k, v in _PARAM.findall(m.group(2))}
        calls.append((name, args, json.dumps(args, ensure_ascii=False)))
    return calls


def parse_reply(
    raw: str, tools: Sequence[dict] | None = None, specials: Sequence[str] = SEGMENT_SPECIALS
) -> tuple[str, list[tuple[str, dict[str, Any] | None, str]]]:
    """(answer text, calls) of a generated reply: `to=self` dropped, `to=user` bodies joined, `to=<tool>` parsed.

    Call ids are not made here: the backend numbers them (see `halo_planner.eval.backends`)."""
    texts: list[str] = []
    calls: list[tuple[str, dict[str, Any] | None, str]] = []
    for seg in split_segments(raw):
        if seg.recipient == "self":
            continue
        if seg.recipient == "user":
            texts.append(_drop_specials(seg.body, specials))
        else:
            calls.extend(parse_calls(seg.body, tools))
    return "\n".join(t for t in texts if t), calls


# --------------------------------------------------------------------------------------
# Early stop inside the answer segment
# --------------------------------------------------------------------------------------

_USER_HEADER = re.compile(r"<\|start\|>\s*assistant(?:\s*to\s*=\s*user)?\s*<\|message\|>$")


class GlimmerStopper:
    """`Stopper` for Glimmer: ignores reasoning, then applies the ordinary completeness check (a closed python
    block for planner replies, a closed JSON object for extractor replies) to the text of the `to=user` segment.

    Same interface as `halo_planner.eval.stopping.Stopper`: `kind`, `done`, `feed(piece) -> bool`. The prompt
    already ends in `<|start|>assistant`, so the search for the answer header starts from that.
    """

    def __init__(self, kind: str | None):
        self.kind = kind
        self.done = False
        self._head = _GENERATION_PROMPT
        self._inner: Stopper | None = None

    def feed(self, piece: str) -> bool:
        if self.done or self.kind is None:
            return self.done
        if self._inner is not None:
            if piece in ("<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>"):  # the answer segment ended
                self._inner = None
                self._head = piece if piece == "<|start|>" else ""
                return False
            self.done = self._inner.feed(piece)
            return self.done
        self._head = (self._head + piece)[-64:]
        if _USER_HEADER.search(self._head):
            self._inner = Stopper(self.kind)
            self._head = ""
        return False
