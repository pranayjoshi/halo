"""When is a model reply complete? Pure text logic shared by every backend.

A reply stops as soon as its answer is complete, so a rambling sequence does not hold a whole batch
until the token cap:

    planner    the first fenced python block has been opened and closed (the closing fence line
               has ended)
    extractor  the first top-level JSON object has closed
    native     only the end-of-turn token (no early stop)

Two entry points that agree by construction:

    Stopper(kind).feed(piece) -> bool   incremental, for in-process generation (cheap per token)
    truncate_complete(text, kind)       one-shot, applied to every reply by every backend, so the
                                        OpenAI-compatible and the transformers backends return the
                                        same text for the same model output
"""

from __future__ import annotations

import re

PLAN = "plan"
JSON = "json"
_KINDS = {"planner": PLAN, "extractor": JSON}

_PY_LANGS = {"python", "py", "python3", ""}
_FENCE_FINAL = re.compile(r"^[ \t]*```[ \t]*([A-Za-z0-9_+.-]*)[ \t]*(?:\n|\Z)", re.M)
_FENCE_STREAM = re.compile(r"^[ \t]*```[ \t]*([A-Za-z0-9_+.-]*)[ \t]*\n", re.M)


def stop_kind(role: str) -> str | None:
    return _KINDS.get(role)


def plan_end(text: str, *, final: bool = True) -> int | None:
    """Index just after the closing fence of the first python block, or None if it is not closed yet.

    `final=False` (streaming) requires the closing fence line to be finished by a newline, so a
    closing "```" is not confused with the start of "```python".
    """
    pat = _FENCE_FINAL if final else _FENCE_STREAM
    open_lang: str | None = None
    for m in pat.finditer(text):
        lang = m.group(1).lower()
        if open_lang is None:
            open_lang = lang
        elif lang == "":  # a bare fence line inside a block closes it
            if open_lang in _PY_LANGS:
                return m.start() + len(m.group(0).rstrip())
            open_lang = None
        # a tagged fence line inside a block is content
    return None


class JsonScanner:
    """Finds the end of the first top-level JSON object in a stream of text."""

    def __init__(self) -> None:
        self.depth = 0
        self.in_str = False
        self.esc = False
        self.pos = 0
        self.end: int | None = None

    def feed(self, piece: str) -> int | None:
        """Consume `piece`; returns the index just after the closing brace once it is seen."""
        for ch in piece:
            self.pos += 1
            if self.end is not None:
                continue
            if self.in_str:
                if self.esc:
                    self.esc = False
                elif ch == "\\":
                    self.esc = True
                elif ch == '"':
                    self.in_str = False
            elif ch == '"' and self.depth > 0:
                self.in_str = True
            elif ch == "{":
                self.depth += 1
            elif ch == "}" and self.depth > 0:
                self.depth -= 1
                if self.depth == 0:
                    self.end = self.pos
        return self.end


def json_end(text: str) -> int | None:
    return JsonScanner().feed(text)


def _after_thinking(text: str) -> tuple[int, bool]:
    """(start index of the visible part, still inside an unclosed <think> section)."""
    start = 0
    close = text.rfind("</think>")
    if close != -1:
        start = close + len("</think>")
    opened = text.rfind("<think>", start)
    return start, opened != -1


def truncate_complete(text: str, kind: str | None) -> str:
    """Cut a reply right after its answer is complete. Unfinished replies are returned unchanged."""
    if kind is None:
        return text
    start, in_think = _after_thinking(text)
    if in_think:
        return text
    body = text[start:]
    end = plan_end(body) if kind == PLAN else json_end(body)
    return text if end is None else text[: start + end]


def prompt_opens_think(prompt: str) -> bool:
    """True when the rendered prompt ends inside an open reasoning section (the reply is thinking)."""
    return prompt.rfind("<think>") > prompt.rfind("</think>")


class Stopper:
    """Incremental completion check for one sequence; `feed` is cheap on most steps."""

    def __init__(self, kind: str | None, *, in_think: bool = False):
        self.kind = kind
        self.in_think = in_think
        self.buf = ""
        self.start = 0
        self._json = JsonScanner()
        self._json_fed = 0
        self.done = False

    def feed(self, piece: str) -> bool:
        if self.done or self.kind is None:
            return self.done
        before = len(self.buf)
        self.buf += piece
        window = self.buf[max(0, before - 9) :]  # tags may be split across pieces
        if "</think>" in window:
            self.in_think = False
            self.start = self.buf.rfind("</think>") + len("</think>")
            self._json, self._json_fed = JsonScanner(), self.start
        elif "<think>" in window:
            self.in_think = True
        if self.in_think:
            return False
        if self.kind == PLAN:
            if "```" in self.buf[max(self.start, before - 4) :]:  # only fence lines can complete a block
                self.done = plan_end(self.buf[self.start :], final=False) is not None
        else:
            self._json.feed(self.buf[self._json_fed :])
            self._json_fed = len(self.buf)
            self.done = self._json.end is not None
        return self.done
