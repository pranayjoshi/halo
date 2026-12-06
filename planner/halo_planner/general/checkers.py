"""Verifiers: is a conversation right by the prompt's own expectation?

`check(prompt, messages)` takes a prompt (as generated) and the full conversation (prompt messages followed by what
the model and the simulated tools said) and returns `(ok, reason)`. Tool scenarios are checked on structure (the same
tools, the same grouping of calls into turns, required argument values equal after normalisation, no call where none
is expected, a clarifying question where an argument is missing) and the final answer must use the tool results.
"""

from __future__ import annotations

import itertools
import json
import re
from typing import Any

from halo_planner.general import chat as chat_mod
from halo_planner.general import instructions as ins_mod
from halo_planner.general import math_problems as math_mod
from halo_planner.general.common import CHECKMARKS, EMOJI, fmt_number, fold, norm_value
from halo_planner.general.toolbank import tools

# ---------------------------------------------------------------------------------------------------------------
# argument comparison


def call_matches(tool_name: str, expected: dict[str, Any], got: dict[str, Any]) -> bool:
    """Every expected argument equals the given one; any extra argument must be an optional parameter set to its default."""
    t = tools().get(tool_name)
    for k, v in expected.items():
        if k not in got or norm_value(got[k]) != norm_value(v):
            return False
    for k, v in got.items():
        if k in expected:
            continue
        if t is None:
            return False
        try:
            p = t.param(k)
        except KeyError:
            return False
        if p.required or p.default is None or norm_value(v) != norm_value(p.default):
            return False
    return True


def resolve_links(group: list[dict[str, Any]], prev_group: list[dict[str, Any]], prev_actual: list[str]) -> list[dict[str, Any]]:
    """The expected group of a dependent turn, with every value that came from the previous turn's expected result replaced
    by the same field of the result the conversation actually produced (the two differ when the model wrote an earlier
    argument a little differently, such as with or without "the")."""
    actual = []
    for text in prev_actual:
        try:
            v = json.loads(text)
        except ValueError:
            v = {}
        actual.append(v if isinstance(v, dict) else {})
    out = []
    for c in group:
        args = dict(c["arguments"])
        for k, v in c["arguments"].items():
            for pc, ar in zip(prev_group, actual):
                try:
                    pe = json.loads(pc["result"])
                except ValueError:
                    continue
                for key, val in (pe.items() if isinstance(pe, dict) else ()):
                    if val == v and isinstance(val, str) and key in ar:
                        args[k] = ar[key]
        out.append({**c, "arguments": args})
    return out


def tool_results(messages: list[dict[str, Any]], calls_msg: dict[str, Any]) -> list[str]:
    """The tool messages that answer the calls of one assistant message, in call order."""
    by_id = {m.get("tool_call_id"): m.get("content") or "" for m in messages if m.get("role") == "tool"}
    return [by_id.get(c.get("id"), "") for c in calls_msg.get("tool_calls") or []]


def group_matches(expected: list[dict[str, Any]], got: list[dict[str, Any]]) -> bool:
    """One assistant turn's calls against the expected group, order-insensitive."""
    if len(expected) != len(got):
        return False
    for perm in itertools.permutations(range(len(got))):
        if all(expected[i]["name"] == got[j]["name"] and call_matches(expected[i]["name"], expected[i]["arguments"], got[j]["arguments"])
               for i, j in enumerate(perm)):
            return True
    return False


# ---------------------------------------------------------------------------------------------------------------
# conversations


def parse_calls(msg: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The calls of an assistant message as {name, arguments (dict)}, or None if any arguments are not a JSON object."""
    out = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
        if not isinstance(args, dict):
            return None
        out.append({"name": fn.get("name"), "arguments": args, "id": c.get("id")})
    return out


def assistant_messages(messages: list[dict[str, Any]], n_prompt: int) -> list[dict[str, Any]]:
    return [m for m in messages[n_prompt:] if m.get("role") == "assistant"]


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def _string_variants(v: str) -> list[str]:
    """A string value as it may be restated: dates in a few spellings, clock times in 12-hour form."""
    f = fold(v)
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", v.strip())
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        mn = MONTHS[mo - 1].lower()
        return [f, f"{mn} {d}", f"{d} {mn}", f"{mn[:3]} {d}", f"{d} {mn[:3]}", f"{mo}/{d}/{y}", f"{mo}/{d}", f"{d}/{mo}", f"{mn} {d}th", f"{mn} {d}st", f"{mn} {d}nd", f"{mn} {d}rd"]
    m = re.fullmatch(r"(\d{2}):(\d{2})", v.strip())
    if m:
        h, mi = int(m.group(1)), m.group(2)
        h12 = h % 12 or 12
        suf = "am" if h < 12 else "pm"
        return [f, f"{h12}:{mi} {suf}", f"{h12}:{mi}{suf}", f"{h12}:{mi} {suf[0]}.m.", f"{h12}:{mi}"]
    return [f]


def _fragments(value: Any) -> list[str]:
    """Strings a good answer could contain for a result value (numbers and dates in a few spellings; booleans yield nothing)."""
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        v = float(value)
        return list({fmt_number(v), f"{v:.2f}", f"{v:.1f}"})
    if isinstance(value, str):
        return _string_variants(value)
    if isinstance(value, list):
        return [f for x in value for f in _fragments(x)]
    if isinstance(value, dict):
        return [f for x in value.values() for f in _fragments(x)]
    return []


def _fuzzy_phrase(frag: str, text: str) -> bool:
    """A multi-word fragment counts when most of its content words (matched by 5-letter stem) occur in the text."""
    ws = [w[:5] for w in re.findall(r"[a-z]{4,}", frag)]
    if len(ws) < 2 or len(frag.split()) < 3:
        return False
    return sum(w in text for w in ws) >= max(2, round(0.7 * len(ws)))


def mentions_result(answer: str, tool_name: str, result_json: str) -> bool:
    t = tools().get(tool_name)
    try:
        res = json.loads(result_json)
    except ValueError:
        return True
    if not isinstance(res, dict) or t is None or not t.salient:
        return True
    frags = [f for k in t.salient for f in _fragments(res.get(k))]
    if not frags:
        return True
    text = fold(re.sub(r"(?<=\d),(?=\d{3})", "", answer))
    text = text.replace("’", "'")
    return any(f in text for f in frags) or any(_fuzzy_phrase(f, text) for f in frags)


HELPFUL = ("try ", "check ", "contact", "instead", "you can", "you could", "suggest", "recommend", "consider", "best to", "i can help with",
           "would you like", "alternatively", "however", "directly", "a dedicated", "official", "local ")
NEEDED_NEGATIVE = ("i cannot", "i can't", "i can’t", "outside the scope", "i'm unable", "i am unable", "not able to", "don't have access", "do not have access")


def has_token(low: str, a: str) -> bool:
    """`a` occurs in the text; a numeric answer must not be part of a longer number."""
    flat = re.sub(r"(?<=\d),(?=\d{3})", "", low)
    a2 = a.replace(",", "")
    if re.fullmatch(r"\d+(\.\d+)?", a2):
        return re.search(r"(?<![\d.])" + re.escape(a2) + r"(?![\d]|\.\d)", flat) is not None
    return a in low or a in flat


def _sane_text(text: str, max_chars: int, allow_checkmarks: bool = False) -> str | None:
    t = (text or "").strip()
    if not t:
        return "empty reply"
    if len(t) > max_chars:
        return "too long"
    if "```" in t:
        return "code fence"
    if "CANNOT_COMPLETE" in t:
        return "marker"
    if "<tool_call>" in t or "</tool_call>" in t:
        return "raw tool call text"
    if EMOJI.search(t.translate({ord(c): None for c in CHECKMARKS}) if allow_checkmarks else t):
        return "emoji"
    return None


def check_tools(prompt: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[bool, str]:
    exp = prompt["expect"]
    n_prompt = len(prompt["messages"])
    asst = assistant_messages(messages, n_prompt)
    turns = exp["turns"]
    typ = exp["type"]
    if typ in ("no_tool_fits", "no_tool_needed", "ask_argument"):
        if len(asst) != 1:
            return False, "wrong number of assistant turns"
        if asst[0].get("tool_calls"):
            return False, "called a tool when none was expected"
        text = asst[0].get("content") or ""
        why = _sane_text(text, exp.get("max_chars", 1400))
        if why:
            return False, why
        low = text.lower().replace("’", "'")
        if typ == "no_tool_fits":
            if not any(c in low for c in exp["cues"]):
                return False, "does not say it cannot do this"
            if not any(h in low for h in HELPFUL):
                return False, "no pointer to what to do instead"
        if typ == "no_tool_needed" and (re.search(r"\btools?\b", low) or any(c in low for c in exp.get("cues", NEEDED_NEGATIVE))):
            return False, "disclaims or mentions tools for a plain question"
        if typ == "no_tool_needed" and exp.get("answer_any") and not any(has_token(low, a) for a in exp["answer_any"]):
            return False, "missing the answer"
        if typ == "ask_argument":
            if "?" not in text:
                return False, "no question"
            if not any(w.lower() in low for w in exp["ask_words"]):
                return False, "does not ask for the missing value"
        return True, ""
    if len(asst) != len(turns) + 1:
        return False, f"expected {len(turns) + 1} assistant turns, got {len(asst)}"
    for i, group in enumerate(turns):
        calls = parse_calls(asst[i])
        if calls is None:
            return False, "arguments are not a JSON object"
        if i > 0:
            group = resolve_links(group, turns[i - 1], tool_results(messages, asst[i - 1]))
        if not group_matches(group, calls):
            return False, f"turn {i + 1}: calls do not match"
        ids = [c["id"] for c in calls]
        if len(set(ids)) != len(ids):
            return False, "duplicate call ids"
        if (asst[i].get("content") or "").strip() and len((asst[i]["content"]).strip()) > 400:
            return False, "long text next to a call"
    final = asst[-1]
    if final.get("tool_calls"):
        return False, "final turn calls a tool"
    text = final.get("content") or ""
    why = _sane_text(text, 1400)
    if why:
        return False, why
    names = [t["function"]["name"] for t in prompt.get("tools") or []]
    if any(re.search(re.escape(n) + r"\s*\(", text) for n in names) or text.strip().startswith(("{", "[")):
        return False, "answer is a call or raw JSON"
    last_calls = parse_calls(asst[-2]) or []
    for call, result in zip(last_calls, tool_results(messages, asst[-2])):
        if not mentions_result(text, call["name"], result):
            return False, "answer does not use the tool result"
    return True, ""


# ---------------------------------------------------------------------------------------------------------------
# other families


def check_math(prompt: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[bool, str]:
    exp = prompt["expect"]
    asst = assistant_messages(messages, len(prompt["messages"]))
    if len(asst) != 1 or asst[0].get("tool_calls"):
        return False, "unexpected turns"
    text = asst[0].get("content") or ""
    why = _sane_text(text, 3000, allow_checkmarks=True)
    if why:
        return False, why
    got = math_mod.extract_answer(text, exp["format"])
    if got is None:
        return False, "no final answer in the asked format"
    if not math_mod.same_number(got, exp["answer"]):
        return False, "wrong answer"
    return True, ""


def check_instructions(prompt: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[bool, str]:
    asst = assistant_messages(messages, len(prompt["messages"]))
    if len(asst) != 1 or asst[0].get("tool_calls"):
        return False, "unexpected turns"
    text = asst[0].get("content") or ""
    why = _sane_text(text, 4000)
    if why:
        return False, why
    ok, failed = ins_mod.check_all(prompt["expect"]["constraints"], text)
    return (True, "") if ok else (False, "failed: " + ",".join(failed))


def check_chat(prompt: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[bool, str]:
    asst = assistant_messages(messages, len(prompt["messages"]))
    if len(asst) != 1 or asst[0].get("tool_calls"):
        return False, "unexpected turns"
    return chat_mod.check_chat(prompt["expect"], asst[0].get("content") or "")


def check(prompt: dict[str, Any], messages: list[dict[str, Any]], finish: str | None = "stop") -> tuple[bool, str]:
    if finish not in (None, "stop", "tool_calls"):
        return False, f"finish_reason {finish}"
    fam = prompt["family"]
    fn = {"tools": check_tools, "math": check_math, "instructions": check_instructions, "chat": check_chat}[fam]
    return fn(prompt, messages)
