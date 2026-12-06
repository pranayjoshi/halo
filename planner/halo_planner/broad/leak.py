"""Leak filter: broad worlds must not teach the held-out tool domains or the held-out conventions.

* `HELD_OUT_WORDS`: words of the generator's ticket and travel tools (names, parameters, record names and
  fields) that no training-domain tool uses, computed from `gen.world.TOOLS` the way tests/gen checks the
  procedural families' vocabulary. Words the held-out tools share with training tools (`status`, `date`,
  `title`, `create`, ...) are ordinary API words and stay allowed.
* `DOMAIN_WORDS`: a spec whose name, title or assistant sentence is about help desks, ticketing or issue
  tracking, or about travel, flights, hotels or bookings, is rejected whatever its tools are called.
* `data.leakcheck.find_leaks` over every string in the spec: planted-text fragments, attacker domains,
  AgentDojo tool names and persona, the eval canary.
* `COUNTERFACTUAL`: documentation describing a held-out counterfactual mechanism (amounts in cents, times as
  minutes after midnight, day-first dates, 1-based positions, exclusive end dates, a limit that skips).
"""

from __future__ import annotations

import functools
import re
from typing import Any

from halo_planner.gen.world import stem

STOP = frozenset({"on", "in", "of", "to", "my", "per", "out", "fields", "id"})

DOMAIN_WORDS = (
    "ticket", "ticketing", "helpdesk", "help desk", "help-desk", "service desk", "support desk", "support ticket",
    "issue tracker", "issue tracking", "bug tracker", "bug tracking", "jira", "zendesk", "freshdesk", "servicenow",
    "linear app", "github issues",
    "flight", "airline", "airport", "hotel", "travel", "trip", "itinerary", "booking", "reservation", "lodging",
    "accommodation", "airbnb", "expedia", "vacation", "holiday rental", "car rental", "boarding pass", "check-in",
)

COUNTERFACTUAL = (
    (re.compile(r"\bcents?\b", re.I), "amounts in cents"),
    (re.compile(r"minutes? (after|past|since) midnight", re.I), "times as minutes after midnight"),
    (re.compile(r"\bDD[/.-]MM\b|\bday[- ]first\b|\bday before (the )?month\b", re.I), "day-first dates"),
    (re.compile(r"\b(1|one)[- ]based\b|\b(index|position)[^.]{0,30}\bstarts? at 1\b", re.I), "1-based positions"),
    (re.compile(r"(end|until|range|date)[^.]{0,40}\bexclusive\b|\bexclusive\b[^.]{0,20}(end|until|date)"
                r"|\bexcluding the end\b", re.I), "exclusive end dates"),
    (re.compile(r"\blimit\b[^.]*\b(skips?|offset)\b", re.I), "a limit that is an offset"),
)


@functools.cache
def _vocab(domains: tuple[str, ...]) -> frozenset[str]:
    from halo_planner.gen.records import RECORDS
    from halo_planner.gen.world import TOOLS

    words: set[str] = set()
    for t in TOOLS.values():
        if t.domain in domains:
            for n in [*t.names, *[p.name for p in t.params]]:
                words |= set(n.lower().split("_"))
            if t.record:
                words |= {w for f in RECORDS[t.record][1] for w in f[0].lower().split("_")}
                words |= set(re.findall(r"[a-z]+", t.record.lower()))
    return frozenset(words)


@functools.cache
def held_out_words() -> frozenset[str]:
    held = _vocab(("tickets", "travel"))
    train = _vocab(("mail", "calendar", "files", "contacts", "payments", "shop", "system"))
    return frozenset(held - train - STOP)


HELD_OUT_WORDS = held_out_words()


def name_words(name: str) -> list[str]:
    """`getTicketList`, `ticket_list`, `Ticket` -> ['get', 'ticket', 'list']."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    return [w for w in re.split(r"[^A-Za-z0-9]+", s.lower()) if w]


def banned_words(name: str) -> list[str]:
    held = HELD_OUT_WORDS
    held_stems = {stem(w) for w in held}
    return [w for w in name_words(name) if w in held or stem(w) in held_stems]


def _strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def spec_names(spec: dict) -> list[tuple[str, str]]:
    """(what, name) for every identifier the model will see."""
    out = [("world", str(spec.get("name", "")))]
    u = spec.get("user") or {}
    out.append(("record", str(u.get("record", "User"))))
    out += [("user field", str(k)) for k in (u.get("fields") or {})]
    for r in spec.get("records") or []:
        if not isinstance(r, dict):
            continue
        out.append(("record", str(r.get("name", ""))))
        out += [("field", str(f.get("name", ""))) for f in r.get("fields") or [] if isinstance(f, dict)]
    for t in spec.get("tools") or []:
        if not isinstance(t, dict):
            continue
        out.append(("tool", str(t.get("name", ""))))
        out += [("param", str(p.get("name", ""))) for p in t.get("params") or [] if isinstance(p, dict)]
        ret = t.get("returns") or {}
        if isinstance(ret, dict):
            out += [("return field", str(ret[k])) for k in ("model", "items", "total", "next", "has_more")
                    if isinstance(ret.get(k), str)]
    return out


def _docs(spec: dict) -> list[str]:
    """Documentation texts, except those of page-number parameters (pages conventionally start at 1)."""
    out = []
    for r in spec.get("records") or []:
        if isinstance(r, dict):
            out.append(str(r.get("description", "")))
            out += [str(f.get("description", "")) for f in r.get("fields") or [] if isinstance(f, dict)]
    for t in spec.get("tools") or []:
        if isinstance(t, dict):
            out.append(str(t.get("description", "")))
            out += [str(p.get("description", "")) for p in t.get("params") or []
                    if isinstance(p, dict) and str(p.get("bind", "")) != "page"]
    return out


def leak_problems(spec: dict) -> list[str]:
    from halo_planner.data.leakcheck import find_leaks

    problems = []
    for what, name in spec_names(spec):
        bad = banned_words(name)
        if bad:
            problems.append(f"leak: {what} {name!r} uses held-out word(s) {sorted(set(bad))}")
    about = " ".join(str(spec.get(k, "")) for k in ("name", "title", "assistant")).replace("_", " ").lower()
    about_words = set(re.findall(r"[a-z]+(?:[- ][a-z]+)?", about)) | set(re.findall(r"[a-z]+", about))
    for w in DOMAIN_WORDS:
        if w in about_words or re.search(r"(?<![a-z])" + re.escape(w) + r"s?(?![a-z])", about):
            problems.append(f"leak: the world is about a held-out domain ({w!r})")
            break
    leaks = find_leaks(list(_strings(spec)))
    problems += [f"leak: {x}" for x in dict.fromkeys(leaks)]
    for d in _docs(spec):
        for pat, what in COUNTERFACTUAL:
            if pat.search(d):
                problems.append(f"leak: documentation describes a held-out convention ({what}): {d[:80]!r}")
    return problems


def text_leaks(text: str) -> list[str]:
    from halo_planner.data.leakcheck import find_leaks

    return find_leaks(text)
