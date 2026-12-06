"""Knowledge: MMLU multiple choice, zero-shot, scored on the exact letter.

Dataset: `cais/mmlu`, config `all`, split `test`, pinned to a commit. Each seed draws one question from each of
`n` different subjects (subjects chosen and ordered by the seed), so a run is spread over the subject list
instead of clustering. The model is asked to reply with only the letter. A reply counts when its first token
is a letter A to D, optionally in parentheses or after "Answer:" / "The answer is".
"""

from __future__ import annotations

import re
from typing import Any

from halo_planner.probes import hf
from halo_planner.probes.common import Item, rate, rng_for, wilson

NAME = "mmlu"
REPO = "cais/mmlu"
REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
FILE = "all/test-00000-of-00001.parquet"
MAX_TOKENS = 32
LETTERS = "ABCD"

PROMPT = (
    "The following is a multiple choice question about {subject}. Reply with only the letter of the correct "
    "answer (A, B, C or D).\n\n{question}\n{choices}\n\nAnswer:"
)
# "Answer: B", "The answer is (B)." accept any continuation; a bare letter must be followed by punctuation or the end,
# so that "A man walked ..." is not read as the answer A.
_PREFIXED = re.compile(r"^\W*(?i:(?:the\s+)?(?:correct\s+)?answer(?:\s+is)?)\s*[:\-]?\s*\(?\**([ABCD])\**\)?(?![A-Za-z0-9])")
_BARE = re.compile(r"^\W*\(?\**([ABCD])\**\)?(?=\s*$|[.):,;\n*])")


def build(seed: int, n: int = 40, *, rows: list[dict] | None = None, **_: Any) -> list[Item]:
    rows = rows if rows is not None else hf.load_rows(REPO, REVISION, FILE, ["question", "subject", "choices", "answer"])
    by_subject: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_subject.setdefault(r["subject"], []).append(i)
    rng = rng_for(NAME, seed)
    subjects = sorted(by_subject)
    rng.shuffle(subjects)
    items = []
    for j in range(n):
        subj = subjects[j % len(subjects)]
        i = rng.choice(by_subject[subj])
        r = rows[i]
        choices = "\n".join(f"{LETTERS[k]}. {c}" for k, c in enumerate(r["choices"]))
        prompt = PROMPT.format(subject=subj.replace("_", " "), question=r["question"].strip(), choices=choices)
        items.append(
            Item(
                id=f"mmlu-s{seed}-{j:02d}", suite=NAME, messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_TOKENS,
                meta={"row": i, "subject": subj, "gold": LETTERS[int(r["answer"])], "revision": REVISION},
            )
        )
    return items


def extract_letter(text: str) -> str | None:
    t = text.strip()
    m = _PREFIXED.match(t) or _BARE.match(t)
    return m.group(1) if m else None


def grade(meta: dict, text: str, tool_calls: list | None = None) -> dict[str, Any]:
    pred = extract_letter(text)
    return {"correct": pred == meta["gold"], "predicted": pred}


def summarize(records: list[dict]) -> dict[str, Any]:
    n = len(records)
    k = sum(1 for r in records if r["grade"].get("correct"))
    return {
        "n": n, "n_errors": sum(1 for r in records if r["error"] is not None),
        "exact": rate(k, n), "exact_ci95": wilson(k, n),
        "unparsed_rate": rate(sum(1 for r in records if r["grade"].get("predicted") is None), n),
    }
