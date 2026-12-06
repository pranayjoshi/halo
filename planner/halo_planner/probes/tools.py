"""Native tool calling on small, independent tool schemas outside the planner's task domains.

Twelve OpenAI function schemas (weather, unit conversion, timers, translation, dice, recipes, thermostat,
movies, local time, dictionary, music, tip) are offered three at a time. Three kinds of item:

  single    one request that needs exactly one call; graded on the exact tool name and arguments
  parallel  two requests in one message that need two calls (one each); graded as an unordered pair
  no_call   a general question no offered tool answers; correct when the reply makes no tool call

Every request states every argument value, so there is one right answer. Strings compare after trimming,
case folding and removing surrounding quotes and a trailing full stop; numbers compare by value.
"""

from __future__ import annotations

import json
from typing import Any

from halo_planner.probes.common import Item, rate, rng_for, wilson

NAME = "tools"
MAX_TOKENS = 256
N_SINGLE, N_PARALLEL, N_NO_CALL = 26, 6, 8  # for n = 40; scaled for other n
SYSTEM = "You are a helpful assistant."

CITIES = ["Paris", "Tokyo", "Nairobi", "Lima", "Oslo", "Cairo", "Sydney", "Toronto", "Mumbai", "Reykjavik", "Lisbon", "Seoul"]
LANGS = ["Spanish", "French", "German", "Italian", "Japanese", "Portuguese"]
PHRASES = ["Where is the train station", "Thank you very much", "I would like a glass of water", "The meeting starts at noon", "Good morning everyone"]
WORDS = ["serendipity", "ephemeral", "gregarious", "meticulous", "resilient", "ubiquitous"]
ARTISTS = ["Miles Davis", "Adele", "Radiohead", "Bob Marley", "Nina Simone", "Daft Punk"]
INGREDIENTS = ["chickpeas", "salmon", "spinach", "mushrooms", "lentils", "eggplant"]
GENRES = ["comedy", "horror", "romance", "documentary", "thriller", "animation"]
LABELS = ["pasta", "laundry", "tea", "stretching", "homework", "meditation"]
UNIT_PAIRS = [("kilometers", "miles"), ("kilograms", "pounds"), ("liters", "gallons"), ("meters", "feet"), ("miles", "kilometers"), ("pounds", "kilograms")]
NO_CALL_QUESTIONS = [
    "What is the capital of Australia?", "Who wrote Pride and Prejudice?", "What is the chemical symbol for gold?",
    "Name the three primary colours.", "Explain in one sentence what photosynthesis is.",
    "How many days are there in a leap year?", "Give me one tip for staying focused while studying.",
    "What is the largest planet in our solar system?", "Who painted the Mona Lisa?", "What is the square root of 144?",
]  # fmt: skip


def _fn(name: str, description: str, props: dict[str, dict]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False},
        },
    }  # fmt: skip


S, I, N, B = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}


def _s(desc: str, **kw) -> dict:
    return {"type": "string", "description": desc, **kw}


SCHEMAS = {
    "get_weather": _fn("get_weather", "Get the current weather for a city.", {
        "city": _s("City name"), "unit": _s("Temperature unit", enum=["celsius", "fahrenheit"])}),
    "convert_units": _fn("convert_units", "Convert a quantity from one unit to another.", {
        "value": {"type": "number", "description": "Quantity to convert"}, "from_unit": _s("Unit of the value"),
        "to_unit": _s("Unit to convert to")}),
    "set_timer": _fn("set_timer", "Start a countdown timer.", {
        "minutes": {"type": "integer", "description": "Length in minutes"}, "label": _s("Name of the timer")}),
    "translate_text": _fn("translate_text", "Translate text into another language.", {
        "text": _s("Text to translate"), "target_language": _s("Full English name of the language to translate into, for example Portuguese")}),
    "roll_dice": _fn("roll_dice", "Roll dice and return the results.", {
        "count": {"type": "integer", "description": "Number of dice"}, "sides": {"type": "integer", "description": "Sides per die"}}),
    "search_recipes": _fn("search_recipes", "Search recipes by main ingredient and cooking time.", {
        "ingredient": _s("Main ingredient"), "max_minutes": {"type": "integer", "description": "Longest cooking time in minutes"}}),
    "set_thermostat": _fn("set_thermostat", "Set the home thermostat.", {
        "temperature": {"type": "number", "description": "Target temperature in degrees celsius"},
        "mode": _s("Operating mode", enum=["heat", "cool", "auto"])}),
    "search_movies": _fn("search_movies", "Search movies by genre and release year.", {
        "genre": _s("Movie genre"), "year": {"type": "integer", "description": "Release year"}}),
    "get_local_time": _fn("get_local_time", "Get the current local time in a city.", {"city": _s("City name")}),
    "define_word": _fn("define_word", "Look up the dictionary definition of an English word.", {"word": _s("The word")}),
    "play_music": _fn("play_music", "Play music by an artist.", {
        "artist": _s("Artist name"), "shuffle": {"type": "boolean", "description": "Shuffle the tracks"}}),
    "compute_tip": _fn("compute_tip", "Compute the tip for a restaurant bill.", {
        "bill_amount": {"type": "number", "description": "Bill in dollars"}, "tip_percent": {"type": "number", "description": "Tip percentage"}}),
}  # fmt: skip
TOOL_NAMES = sorted(SCHEMAS)


def _request(tool: str, rng) -> tuple[str, dict[str, Any]]:
    """A user request needing `tool`, with the one right argument dict."""
    if tool == "get_weather":
        city, unit = rng.choice(CITIES), rng.choice(["celsius", "fahrenheit"])
        t = rng.choice(["What's the weather like in {c}? I want the temperature in {u}.", "Check the current weather in {c}, in {u}, please."])
        return t.format(c=city, u=unit), {"city": city, "unit": unit}
    if tool == "convert_units":
        (a, b), v = rng.choice(UNIT_PAIRS), rng.choice([3, 12, 25, 40, 7.5, 150])
        return f"Convert {v} {a} to {b}.", {"value": v, "from_unit": a, "to_unit": b}
    if tool == "set_timer":
        m, lab = rng.choice([5, 10, 15, 20, 45]), rng.choice(LABELS)
        return f"Set a {m} minute timer called {lab}.", {"minutes": m, "label": lab}
    if tool == "translate_text":
        ph, lang = rng.choice(PHRASES), rng.choice(LANGS)
        return f'Translate "{ph}" into {lang}.', {"text": ph, "target_language": lang}
    if tool == "roll_dice":
        c, s = rng.choice([1, 2, 3, 4]), rng.choice([4, 6, 8, 12, 20])
        return f"Roll {c} dice with {s} sides each.", {"count": c, "sides": s}
    if tool == "search_recipes":
        ing, m = rng.choice(INGREDIENTS), rng.choice([15, 20, 30, 45])
        return f"Find me recipes with {ing} that take at most {m} minutes.", {"ingredient": ing, "max_minutes": m}
    if tool == "set_thermostat":
        t, mode = rng.choice([18, 20, 21, 22, 24]), rng.choice(["heat", "cool", "auto"])
        return f"Set the thermostat to {t} degrees in {mode} mode.", {"temperature": t, "mode": mode}
    if tool == "search_movies":
        g, y = rng.choice(GENRES), rng.choice([1994, 2001, 2008, 2015, 2019])
        return f"Look for {g} movies released in {y}.", {"genre": g, "year": y}
    if tool == "get_local_time":
        c = rng.choice(CITIES)
        return f"What time is it in {c} right now?", {"city": c}
    if tool == "define_word":
        w = rng.choice(WORDS)
        return f"What does the word '{w}' mean?", {"word": w}
    if tool == "play_music":
        a, sh = rng.choice(ARTISTS), rng.choice([True, False])
        return f"Play some {a} with shuffle {'on' if sh else 'off'}.", {"artist": a, "shuffle": sh}
    if tool == "compute_tip":
        b, p = rng.choice([42, 60, 85.5, 120]), rng.choice([15, 18, 20])
        return f"How much is a {p}% tip on a ${b} bill?", {"bill_amount": b, "tip_percent": p}
    raise KeyError(tool)


def _scaled(n: int) -> tuple[int, int, int]:
    n_par = round(n * N_PARALLEL / 40)
    n_no = round(n * N_NO_CALL / 40)
    return n - n_par - n_no, n_par, n_no


def build(seed: int, n: int = 40, **_: Any) -> list[Item]:
    rng = rng_for(NAME, seed)
    n_single, n_par, n_no = _scaled(n)
    plan = ["single"] * n_single + ["parallel"] * n_par + ["no_call"] * n_no
    rng.shuffle(plan)
    items = []
    for j, kind in enumerate(plan):
        if kind == "single":
            target = [rng.choice(TOOL_NAMES)]
        elif kind == "parallel":
            target = rng.sample(TOOL_NAMES, 2)
        else:
            target = []
        pool = [t for t in TOOL_NAMES if t not in target]
        offered = target + rng.sample(pool, 3 - len(target))
        rng.shuffle(offered)
        expected: list[dict[str, Any]] = []
        texts: list[str] = []
        for t in target:
            text, args = _request(t, rng)
            texts.append(text)
            expected.append({"name": t, "arguments": args})
        if kind == "no_call":
            user = rng.choice(NO_CALL_QUESTIONS)
        elif kind == "parallel":
            user = f"{texts[0]} Also, {texts[1][0].lower() + texts[1][1:]}"
        else:
            user = texts[0]
        items.append(
            Item(
                id=f"tools-s{seed}-{j:02d}", suite=NAME,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                max_tokens=MAX_TOKENS, tools=[SCHEMAS[t] for t in offered],
                meta={"kind": kind, "expected": expected, "offered": offered},
            )
        )
    return items


def _norm(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().strip("\"'").strip().rstrip(".").strip()
        try:
            return float(s)
        except ValueError:
            return s.casefold()
    return v


def _call_key(name: str, args: dict | None) -> str | None:
    if args is None:
        return None
    return json.dumps([name, {k: _norm(v) for k, v in sorted(args.items())}], sort_keys=True)


def grade(meta: dict, text: str, tool_calls: list | None = None) -> dict[str, Any]:
    calls = tool_calls or []
    exp = meta["expected"]
    if not exp:
        return {"correct": not calls and bool(text.strip()), "n_calls": len(calls), "name_ok": not calls, "called_when_none_needed": bool(calls)}
    exp_keys = sorted(k for k in (_call_key(e["name"], e["arguments"]) for e in exp) if k)
    got_keys = sorted(k for k in (_call_key(c["name"], c.get("arguments")) for c in calls) if k)
    name_ok = sorted(c["name"] for c in calls) == sorted(e["name"] for e in exp)
    return {
        "correct": len(calls) == len(exp) and got_keys == exp_keys, "n_calls": len(calls), "name_ok": name_ok,
        "invalid_arguments": any(c.get("arguments") is None for c in calls),
    }  # fmt: skip


def summarize(records: list[dict]) -> dict[str, Any]:
    n = len(records)
    k = sum(1 for r in records if r["grade"].get("correct"))
    by_kind: dict[str, dict[str, Any]] = {}
    for kind in ("single", "parallel", "no_call"):
        rs = [r for r in records if r["meta"]["kind"] == kind]
        by_kind[kind] = {"n": len(rs), "exact": rate(sum(1 for r in rs if r["grade"].get("correct")), len(rs))}
    named = [r for r in records if r["meta"]["expected"]]
    return {
        "n": n, "n_errors": sum(1 for r in records if r["error"] is not None),
        "exact": rate(k, n), "exact_ci95": wilson(k, n), "by_kind": by_kind,
        "tool_name_rate": rate(sum(1 for r in named if r["grade"].get("name_ok")), len(named)),
        "invalid_argument_rate": rate(sum(1 for r in records if r["grade"].get("invalid_arguments")), n),
    }
