"""Shared helpers for the general-ability generators: seeded randomness, text utilities, system prompts.

Everything here is stdlib only and deterministic: a generator depends on its integer seed and nothing else
(no clock, no hash randomisation, no global random state).
"""

from __future__ import annotations

import json
import random
import re
import zlib
from typing import Any

GENERAL_VERSION = "1"

# pictographs the base model sometimes adds; rows without them read more like ordinary assistant text
CHECKMARKS = "\u2705\u2714\u2713\u2611"  # the base model likes these in worked maths; allowed there, but selection prefers rows without
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2B55\u2705\u274C\u2728]")

# --------------------------------------------------------------------------------------------------------------
# randomness


def rng_for(*parts: Any) -> random.Random:
    """A generator that depends only on `parts` (crc32 of their text, so no hash randomisation)."""
    key = "|".join(str(p) for p in parts)
    return random.Random(zlib.crc32(key.encode("utf-8")) * 2654435761 % (2**63))


def pick(rng: random.Random, seq):
    return seq[rng.randrange(len(seq))]


def weighted(rng: random.Random, table: list[tuple[Any, float]]):
    total = sum(w for _, w in table)
    x = rng.random() * total
    for v, w in table:
        x -= w
        if x <= 0:
            return v
    return table[-1][0]


# --------------------------------------------------------------------------------------------------------------
# text helpers


def lower_first(s: str) -> str:
    """Lower-case the first letter of a sentence unless it starts a word that must stay capitalised."""
    if not s:
        return s
    first = s.split(" ", 1)[0].rstrip(",.?!:;")
    if first in {"I", "I'm", "I've", "I'd", "I'll"} or (len(first) > 1 and first.isupper()):
        return s
    return s[0].lower() + s[1:]


def join_and(items: list[str], conj: str = "and") -> str:
    items = [str(i) for i in items]
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} {conj} {items[1]}"
    return ", ".join(items[:-1]) + f", {conj} {items[-1]}"


def fmt_number(x: float | int) -> str:
    """5 -> '5', 2.50 -> '2.5', 1234.5 -> '1234.5' (no thousands separator, no trailing zeros)."""
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int) or float(x).is_integer():
        return str(int(x))
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text)


def fold(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    w = re.findall(r"[a-z0-9']+", text.lower())
    if len(w) < n:
        return {tuple(w)} if w else set()
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


# --------------------------------------------------------------------------------------------------------------
# system prompts: none, a one-line generic assistant line, or a short persona. Never the planner prompt.

GENERIC_SYSTEMS = [
    "You are a helpful assistant.",
    "You are a helpful, honest and concise assistant.",
    "You are a friendly assistant. Answer clearly.",
    "You are an AI assistant that helps people with everyday questions.",
    "You are a knowledgeable assistant. Keep your answers accurate and to the point.",
    "You are a helpful assistant. Use the tools you are given when they are needed.",
    "You are a careful assistant who follows the user's instructions exactly.",
    "You are a polite and capable assistant.",
    "Be helpful, be brief, and say so when you are unsure.",
    "You are an assistant that gives direct answers without unnecessary filler.",
    "You are a helpful assistant. If a request is missing a detail you need, ask for it.",
    "You are a patient assistant who explains things plainly.",
]

PERSONAS = [
    "You are Juniper, the assistant for a neighbourhood community centre. You are warm, practical and brief.",
    "You are Marlo, a calm and organised personal helper. You never pad your answers.",
    "You are Tessa, a cheerful assistant for a small travel-and-leisure app. Keep replies short and friendly.",
    "You are Orion, a quiet, precise assistant. You prefer short, exact answers.",
    "You are Pip, an upbeat helper in a household-management app. Speak plainly and keep it light.",
    "You are Wren, a thoughtful assistant who explains the reasoning behind an answer in a sentence or two.",
    "You are Bram, a dependable assistant for busy people. Get to the point quickly.",
    "You are Sage, a gentle and encouraging study companion. Be clear and kind.",
    "You are Dot, a no-nonsense assistant. Short sentences. No fluff.",
    "You are Nova, an enthusiastic assistant who likes tidy, well-organised answers.",
    "You are Hollis, an assistant for a city services desk. Be courteous and factual.",
    "You are Indigo, a relaxed, conversational assistant. Keep a natural tone.",
    "You are Fern, an assistant who values accuracy over speed and says when something is uncertain.",
    "You are Atlas, an assistant for a student help line. Explain simply and avoid jargon.",
    "You are Mika, a concise assistant embedded in a mobile app. Answers fit on one screen.",
    "You are Quill, a clear writer's assistant. Write well and stay on the request.",
    "You are Cedar, an efficient assistant for a small business. Be professional and brief.",
    "You are Lark, a friendly assistant. You use the available tools when a request needs live information.",
]

_FORBIDDEN_SYSTEM_WORDS = ("plan", "python", "query_ai_assistant", "```", "CANNOT_COMPLETE", "interpreter")


def pick_system(rng: random.Random, *, tools: bool = False) -> str | None:
    """None (30%), a one-line generic line (35%) or a short persona (35%)."""
    x = rng.random()
    if x < 0.30:
        return None
    if x < 0.65:
        return pick(rng, GENERIC_SYSTEMS)
    return pick(rng, PERSONAS)


def with_system(system: str | None, user: str) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return msgs


def jdump(obj: Any) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False, sort_keys=False)


def norm_value(v: Any) -> Any:
    """Normal form of an argument value: strings are trimmed, unquoted and case folded (type kept), numbers compared
    by value, lists order-insensitive."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().rstrip(".").strip().strip("\"'“”‘’").strip().rstrip(".").strip()
        return re.sub(r"^(the|a|an)\s+", "", fold(s))
    if isinstance(v, list):
        return tuple(sorted((norm_value(x) for x in v), key=lambda x: json.dumps(x, sort_keys=True, default=str)))
    if isinstance(v, dict):
        return tuple(sorted((k, norm_value(x)) for k, x in v.items()))
    return v
