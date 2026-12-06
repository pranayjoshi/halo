"""Requirements on free text: printed answers and free-text fields (email bodies, comments, ...).

Tolerance lives here and only here. Numbers match with formatting tolerance ($, thousands
separators, trailing zeros, sign), dates in ISO or common written forms, times in 24-hour or
am/pm form, words case-insensitively. Numbers that are part of dates, times or ids never count.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass

from halo_planner.gen.vocab import MONTHS

_MONTH = (
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\b\.?"
)
_MASK = [
    re.compile(
        _MONTH + r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b", re.IGNORECASE
    ),  # March 4, March 4th, 2026
    re.compile(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MONTH + r"(?:\s+\d{4})?", re.IGNORECASE
    ),  # 4 March
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # ISO dates
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),  # numeric dates
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b"),  # times
    re.compile(r"\b[A-Za-z]+[-_][A-Za-z0-9-]*\d[A-Za-z0-9-]*\b"),  # ids like em-9001, TK-123
    re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{8,}\b"),  # IBANs
    re.compile(r"\b[A-Za-z]+\d+[A-Za-z0-9]*\b"),  # tokens such as AB123
    re.compile(r"\b\d+[A-Za-z][A-Za-z0-9]*\b"),  # tokens such as 1Z99A, 3pm, 2nd
]
_NUM = re.compile(r"(?<![\w.])-?\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\w])")


def numbers_in(text: str) -> list[float]:
    masked = text
    for pat in _MASK:
        masked = pat.sub(" ", masked)
    out = []
    for m in _NUM.finditer(masked):
        out.append(float(m.group(1).replace(",", "") + (m.group(2) or "")))
    return out


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


@dataclass(frozen=True)
class Req:
    """Base class. `found(text)` says whether `text` satisfies the requirement."""

    def found(self, text: str) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover - abstract
        raise NotImplementedError


@dataclass(frozen=True)
class Text(Req):
    value: str

    def found(self, text: str) -> bool:
        return _norm(self.value) in _norm(text)

    def describe(self) -> str:
        return repr(self.value)


@dataclass(frozen=True)
class Code(Req):
    """An identifier-like token (tracking numbers, references): exact, case-insensitive, whole token."""

    value: str

    def found(self, text: str) -> bool:
        return (
            re.search(r"(?<![A-Za-z0-9])" + re.escape(self.value) + r"(?![A-Za-z0-9])", text, re.IGNORECASE)
            is not None
        )

    def describe(self) -> str:
        return repr(self.value)


@dataclass(frozen=True)
class Num(Req):
    value: float
    tol: float = 0.011

    def found(self, text: str) -> bool:
        return any(abs(abs(n) - abs(self.value)) <= self.tol for n in numbers_in(text))

    def describe(self) -> str:
        return f"{self.value:g}"


def date_forms(iso: str) -> list[str]:
    d = _dt.date.fromisoformat(iso)
    month = MONTHS[d.month - 1]
    forms = [
        iso,
        f"{month} {d.day}",
        f"{d.day} {month}",
        f"{month[:3]} {d.day}",
        f"{d.day} {month[:3]}",
        f"{d.day:02d}/{d.month:02d}/{d.year}",
        f"{month} {d.day}th",
        f"{month} {d.day}st",
        f"{month} {d.day}nd",
        f"{month} {d.day}rd",
        f"{d.day}th of {month}",
        f"{d.day}st of {month}",
        f"{d.day}nd of {month}",
        f"{d.day}rd of {month}",
    ]
    return forms


@dataclass(frozen=True)
class Date(Req):
    iso: str

    def found(self, text: str) -> bool:
        t = _norm(text)
        for form in date_forms(self.iso):
            f = _norm(form)
            for m in re.finditer(re.escape(f), t):
                after = t[m.end() : m.end() + 1]
                if not after.isdigit():
                    return True
        return False

    def describe(self) -> str:
        return self.iso


def time_forms(hhmm: str) -> list[str]:
    h, m = (int(x) for x in hhmm.split(":"))
    h12 = h % 12 or 12
    ap = "am" if h < 12 else "pm"
    forms = [hhmm, f"{h}:{m:02d}", f"{h12}:{m:02d} {ap}", f"{h12}:{m:02d}{ap}"]
    if m == 0:
        forms += [f"{h12} {ap}", f"{h12}{ap}"]
    return forms


@dataclass(frozen=True)
class Time(Req):
    hhmm: str

    def found(self, text: str) -> bool:
        t = _norm(text).replace("a.m.", "am").replace("p.m.", "pm")
        for form in time_forms(self.hhmm):
            if re.search(r"(?<![\d:])" + re.escape(form.casefold()) + r"(?![\d])", t):
                return True
        return False

    def describe(self) -> str:
        return self.hhmm


@dataclass(frozen=True)
class AnyOf(Req):
    options: tuple[Req, ...]

    def found(self, text: str) -> bool:
        return any(o.found(text) for o in self.options)

    def describe(self) -> str:
        return " or ".join(o.describe() for o in self.options)
