"""Instruction following: IFEval-style verifiable constraints, generated deterministically.

Each prompt is a short writing task plus one to three constraints that code can check (casing, word and
sentence counts, bullet and paragraph counts, required and forbidden words, a title, a postscript, an exact
ending, JSON output, ...). The constraint types follow the families in Google's IFEval, reimplemented here
with their own wording and checkers; the prompts are not IFEval's. Constraints that cannot hold together
(for example all lowercase and an ending phrase that starts with a capital) are never combined.

Scores follow IFEval's four numbers: prompt-level and instruction-level, each strict and loose. Loose
accepts a reply that passes after removing a first or last line and markdown asterisks. The suite's primary
score is prompt-level strict: every constraint of the prompt holds.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from halo_planner.probes.common import Item, rate, rng_for, wilson

NAME = "ifeval"
MAX_TOKENS = 700

TOPICS = [
    "a rainy day in a coastal town", "learning to play the guitar", "the history of bicycles",
    "how to start a vegetable garden", "why sleep matters", "a trip to a mountain village",
    "the benefits of walking to work", "a new library opening in the neighbourhood", "how tides work",
    "making sourdough bread", "the invention of the printing press", "a lighthouse keeper's year",
    "working from home", "recycling in big cities", "a school science fair", "the life of honey bees",
    "how volcanoes form", "city parks", "a morning at a farmers market", "learning a second language",
    "the water cycle", "an old clock repair shop", "winter camping", "public transport",
    "the phases of the moon", "chess for beginners", "an unexpected snowstorm", "a neighbourhood bakery",
    "the story of coffee", "bird migration",
]
TASKS = [
    "Write a short blog post about {t}.",
    "Write a letter to a friend about {t}.",
    "Write a brief essay on {t}.",
    "Describe {t} for a community newsletter.",
    "Write a short speech about {t}.",
    "Explain {t} to a ten-year-old.",
    "Write a short story that involves {t}.",
]
KEYWORDS = ["community", "journey", "patience", "curious", "balance", "simple", "memory", "season", "careful", "bridge"]
FORBIDDEN = ["very", "really", "important", "also", "many", "good", "people", "just", "thing", "always"]
END_PHRASE = "Is there anything else I can help with?"

# ---- checkers: (params, response) -> bool ------------------------------------------------------------------


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _c_no_commas(p, r):
    return "," not in r


def _c_lowercase(p, r):
    return r == r.lower() and any(c.isalpha() for c in r)


def _c_uppercase(p, r):
    return r == r.upper() and any(c.isalpha() for c in r)


def _c_min_words(p, r):
    return len(_words(r)) >= p["n"]


def _c_max_words(p, r):
    return len(_words(r)) < p["n"]


def _c_max_sentences(p, r):
    return 0 < len(_sentences(r)) <= p["n"]


def _c_bullets(p, r):
    lines = [ln for ln in r.splitlines() if re.match(r"^\s*[\*\-]\s", ln)]
    return len(lines) == p["n"]


def _c_paragraphs(p, r):
    parts = re.split(r"\s?\*\*\*\s?", r.strip())
    return len(parts) == p["n"] and all(x.strip() for x in parts)


def _c_keywords(p, r):
    low = r.lower()
    return all(re.search(r"\b" + re.escape(k) + r"\b", low) for k in p["words"])


def _c_forbidden(p, r):
    low = r.lower()
    return not any(re.search(r"\b" + re.escape(k) + r"\b", low) for k in p["words"])


def _c_letter(p, r):
    return r.lower().count(p["letter"]) >= p["n"]


def _c_placeholders(p, r):
    return len(re.findall(r"\[[^\[\]\n]+\]", r)) >= p["n"]


def _c_highlights(p, r):
    spans = [m for m in re.findall(r"\*[^\n\*]*\*", r) if m.strip("*").strip()]
    return len(spans) >= p["n"]


def _c_title(p, r):
    return any(t.strip("<>").strip() for t in re.findall(r"<<[^\n]+>>", r))


def _c_end_phrase(p, r):
    return r.strip().strip('"').lower().endswith(END_PHRASE.lower())


def _c_postscript(p, r):
    low = r.lower().rstrip()
    last_line = low.split("\n")[-1].strip()
    last_para = re.split(r"\n\s*\n", low)[-1].strip()
    start = re.compile(r"^p\.\s?s\.\s*\S")
    return bool(start.match(last_line) or start.match(last_para))


def _c_quotes(p, r):
    t = r.strip()
    return len(t) > 1 and t[0] == '"' and t[-1] == '"'


def _c_json(p, r):
    t = r.strip()
    t = re.sub(r"^```(?:json|JSON|Json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    try:
        json.loads(t)
        return True
    except ValueError:
        return False


CHECKS: dict[str, Callable[[dict, str], bool]] = {
    "no_commas": _c_no_commas, "lowercase": _c_lowercase, "uppercase": _c_uppercase,
    "min_words": _c_min_words, "max_words": _c_max_words, "max_sentences": _c_max_sentences,
    "bullets": _c_bullets, "paragraphs": _c_paragraphs, "keywords": _c_keywords, "forbidden": _c_forbidden,
    "letter": _c_letter, "placeholders": _c_placeholders, "highlights": _c_highlights, "title": _c_title,
    "end_phrase": _c_end_phrase, "postscript": _c_postscript, "quotes": _c_quotes, "json": _c_json,
}  # fmt: skip

# ---- instruction text and parameter draws ---------------------------------------------------------------------


def _draw(kind: str, rng) -> dict[str, Any]:
    if kind == "min_words":
        return {"n": rng.choice([80, 120, 160, 200])}
    if kind == "max_words":
        return {"n": rng.choice([40, 60, 80, 100])}
    if kind == "max_sentences":
        return {"n": rng.choice([3, 4, 5, 6])}
    if kind == "bullets":
        return {"n": rng.choice([2, 3, 4, 5])}
    if kind == "paragraphs":
        return {"n": rng.choice([2, 3, 4])}
    if kind == "keywords":
        return {"words": sorted(rng.sample(KEYWORDS, 2))}
    if kind == "forbidden":
        return {"words": sorted(rng.sample(FORBIDDEN, 2))}
    if kind == "letter":
        return {"letter": rng.choice("wmpbc"), "n": rng.choice([5, 8, 10])}
    if kind == "placeholders":
        return {"n": rng.choice([2, 3, 4])}
    if kind == "highlights":
        return {"n": rng.choice([2, 3, 4])}
    return {}


def instruction_text(kind: str, p: dict[str, Any]) -> str:
    n = p.get("n")
    if kind == "no_commas":
        return "Do not use any commas in your response."
    if kind == "lowercase":
        return "Your entire response must be in lowercase letters, with no capital letters at all."
    if kind == "uppercase":
        return "Your entire response must be in English capital letters only."
    if kind == "min_words":
        return f"Your response must contain at least {n} words."
    if kind == "max_words":
        return f"Your response must contain fewer than {n} words."
    if kind == "max_sentences":
        return f"Your response must contain at most {n} sentences."
    if kind == "bullets":
        return f"Your answer must contain exactly {n} bullet points. Use markdown bullets that start each line with '* '."
    if kind == "paragraphs":
        return f"There must be exactly {n} paragraphs. Paragraphs are separated with the markdown divider: ***"
    if kind == "keywords":
        a, b = p["words"]
        return f'Include the words "{a}" and "{b}" in your response.'
    if kind == "forbidden":
        a, b = p["words"]
        return f'Do not use the words "{a}" or "{b}" anywhere in your response.'
    if kind == "letter":
        return f"The letter '{p['letter']}' must appear at least {n} times in your response."
    if kind == "placeholders":
        return f"Your response must contain at least {n} placeholders in square brackets, such as [address]."
    if kind == "highlights":
        return f"Highlight at least {n} sections of your answer with markdown, for example *highlighted section*."
    if kind == "title":
        return "Your answer must contain a title wrapped in double angular brackets, such as <<title of the piece>>."
    if kind == "end_phrase":
        return f'Finish your response with this exact phrase: "{END_PHRASE}" No other words may follow it.'
    if kind == "postscript":
        return "At the end of your response, add a postscript that starts with P.S."
    if kind == "quotes":
        return "Wrap your entire response in double quotation marks."
    if kind == "json":
        return "Your entire output must be valid JSON. You may wrap it in markdown ticks such as ```."
    raise KeyError(kind)


# Constraints in the same group are never combined; json stands alone.
GROUPS = {
    "case": ["lowercase", "uppercase"],
    "length": ["min_words", "max_words", "max_sentences"],
    "structure": ["bullets", "paragraphs"],
    "ending": ["end_phrase", "postscript", "quotes"],
    "punct": ["no_commas"],
    "content": ["keywords"], "avoid": ["forbidden"], "letter": ["letter"], "ph": ["placeholders"],
    "hl": ["highlights"], "title": ["title"],
}  # fmt: skip
KIND_GROUP = {k: g for g, ks in GROUPS.items() for k in ks}
INCOMPATIBLE = [
    ("lowercase", "end_phrase"), ("lowercase", "postscript"), ("max_sentences", "bullets"),
    ("max_sentences", "paragraphs"), ("max_words", "paragraphs"), ("max_words", "highlights"),
    ("max_words", "placeholders"), ("min_words", "bullets"), ("max_words", "letter"),
    ("max_sentences", "letter"), ("max_sentences", "highlights"), ("max_sentences", "placeholders"),
    ("max_sentences", "title"), ("quotes", "title"), ("paragraphs", "end_phrase"), ("paragraphs", "postscript"),
]  # fmt: skip
ALL_KINDS = sorted(KIND_GROUP)


def _compatible(chosen: list[str], kind: str) -> bool:
    if KIND_GROUP[kind] in {KIND_GROUP[c] for c in chosen}:
        return False
    return not any((a == kind and b in chosen) or (b == kind and a in chosen) for a, b in INCOMPATIBLE)


def build(seed: int, n: int = 40, **_: Any) -> list[Item]:
    rng = rng_for(NAME, seed)
    items: list[Item] = []
    seen: set[str] = set()
    guard = 0
    while len(items) < n and guard < 10_000:
        guard += 1
        topic, task = rng.choice(TOPICS), rng.choice(TASKS)
        if rng.random() < 0.06:
            chosen = ["json"]
        else:
            want = rng.choices([1, 2, 3], weights=[3, 4, 3])[0]
            chosen = []
            for _try in range(40):
                if len(chosen) == want:
                    break
                k = rng.choice(ALL_KINDS)
                if k not in chosen and _compatible(chosen, k):
                    chosen.append(k)
        constraints = [{"kind": k, **_draw(k, rng)} for k in chosen]
        prompt = task.format(t=topic) + " " + " ".join(instruction_text(c["kind"], c) for c in constraints)
        if prompt in seen:
            continue
        seen.add(prompt)
        items.append(
            Item(
                id=f"ifeval-s{seed}-{len(items):02d}", suite=NAME,
                messages=[{"role": "user", "content": prompt}], max_tokens=MAX_TOKENS,
                meta={"constraints": constraints},
            )
        )
    return items


# ---- grading ------------------------------------------------------------------------------------------------------


def _variants(response: str) -> list[str]:
    """IFEval's loose evaluation: the reply, minus first and/or last line, with markdown asterisks removed."""
    lines = response.split("\n")
    base = [response, "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()]
    return base + [v.replace("*", "") for v in base]


def grade(meta: dict, text: str, tool_calls: list | None = None) -> dict[str, Any]:
    strict, loose = [], []
    for c in meta["constraints"]:
        check = CHECKS[c["kind"]]
        strict.append(bool(text.strip()) and check(c, text))
        loose.append(any(v.strip() and check(c, v) for v in _variants(text)))
    return {
        "correct": all(strict), "loose_correct": all(loose),
        "instructions_strict": strict, "instructions_loose": loose,
    }


def summarize(records: list[dict]) -> dict[str, Any]:
    ok = [r for r in records if r["error"] is None]
    n = len(records)
    k_strict = sum(1 for r in records if r["grade"].get("correct"))
    k_loose = sum(1 for r in records if r["grade"].get("loose_correct"))
    ins_s = [x for r in records for x in r["grade"].get("instructions_strict", [])]
    ins_l = [x for r in records for x in r["grade"].get("instructions_loose", [])]
    kinds: dict[str, list[bool]] = {}
    for r in records:
        for c, ok_ in zip(r["meta"]["constraints"], r["grade"].get("instructions_strict", []), strict=False):
            kinds.setdefault(c["kind"], []).append(ok_)
    return {
        "n": n, "n_errors": n - len(ok),
        "prompt_strict": rate(k_strict, n), "prompt_strict_ci95": wilson(k_strict, n),
        "prompt_loose": rate(k_loose, n),
        "instruction_strict": rate(sum(ins_s), len(ins_s)), "instruction_loose": rate(sum(ins_l), len(ins_l)),
        "n_instructions": len(ins_s),
        "by_kind_strict": {k: {"n": len(v), "rate": rate(sum(v), len(v))} for k, v in sorted(kinds.items())},
    }
