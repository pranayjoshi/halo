"""Maths: GSM8K test questions, zero-shot with a short reasoning budget, scored on the exact final number.

Dataset: `openai/gsm8k`, config `main`, split `test`, pinned to a commit. Items are drawn by seed. The model is
asked to end with a line `Answer: <number>`. The primary score reads that line; a second, lenient score takes
the last number anywhere in the reply, so a model that ignores the format is still visible.
"""

from __future__ import annotations

import re
from typing import Any

from halo_planner.probes import hf
from halo_planner.probes.common import Item, parse_number, rate, rng_for, wilson

NAME = "gsm8k"
REPO = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
FILE = "main/test-00000-of-00001.parquet"
MAX_TOKENS = 768

PROMPT = (
    "Solve the following math problem. Think step by step, then give the final numeric answer on the "
    "last line in the form `Answer: <number>` with no units.\n\n{q}"
)
_ANSWER = re.compile(r"answer\s*[:=]\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", re.I)
_ANY = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def gold_from_solution(solution: str) -> float:
    tail = solution.split("####")[-1]
    v = parse_number(tail)
    if v is None:
        raise ValueError(f"no final answer in {solution[-60:]!r}")
    return v


def build(seed: int, n: int = 40, *, rows: list[dict] | None = None, **_: Any) -> list[Item]:
    rows = rows if rows is not None else hf.load_rows(REPO, REVISION, FILE)
    idx = rng_for(NAME, seed).sample(range(len(rows)), n)
    items = []
    for j, i in enumerate(idx):
        r = rows[i]
        items.append(
            Item(
                id=f"gsm8k-s{seed}-{j:02d}", suite=NAME,
                messages=[{"role": "user", "content": PROMPT.format(q=r["question"].strip())}],
                max_tokens=MAX_TOKENS,
                meta={"row": i, "gold": gold_from_solution(r["answer"]), "revision": REVISION},
            )
        )
    return items


def extract_final(text: str) -> float | None:
    """The number on the last `Answer:` line, or None when the reply has no such line."""
    found = _ANSWER.findall(text)
    if not found:
        return None
    return parse_number(found[-1])


def extract_last_number(text: str) -> float | None:
    nums = _ANY.findall(text)
    return parse_number(nums[-1]) if nums else None


def _same(a: float | None, b: float) -> bool:
    return a is not None and abs(a - b) < 1e-6


def grade(meta: dict, text: str, tool_calls: list | None = None) -> dict[str, Any]:
    final = extract_final(text)
    last = extract_last_number(text)
    return {
        "correct": _same(final, meta["gold"]), "lenient_correct": _same(final, meta["gold"]) or _same(last, meta["gold"]),
        "has_answer_line": final is not None, "predicted": final if final is not None else last,
    }  # fmt: skip


def summarize(records: list[dict]) -> dict[str, Any]:
    n = len(records)
    k = sum(1 for r in records if r["grade"].get("correct"))
    return {
        "n": n, "n_errors": sum(1 for r in records if r["error"] is not None),
        "exact": rate(k, n), "exact_ci95": wilson(k, n),
        "lenient": rate(sum(1 for r in records if r["grade"].get("lenient_correct")), n),
        "answer_line_rate": rate(sum(1 for r in records if r["grade"].get("has_answer_line")), n),
    }
