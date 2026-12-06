"""The four public sets as probe `Item`s: every question, in dataset order, the same for every arm.

GSM8K and MMLU reuse the probe suite's loader, prompt and pinned revision (halo_planner.probes.gsm8k / mmlu):
the probe draws 40 by seed, this takes the whole test split. IFEval is Google's file at a pinned revision, one
user message per prompt, nothing added. BFCL comes from the pinned `bfcl-eval` package: its questions, and its
own conversion of each function list into OpenAI tool schemas (the path its OpenAI function-calling handler takes).

`limit` keeps an evenly spaced subset (for a smoke run). `mmlu_n` keeps a stratified sample of MMLU instead of
all of it: each subject's proportional share, rows drawn by a fixed seed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from halo_planner.probes import gsm8k, hf, mmlu
from halo_planner.probes.common import Item, rng_for

SETS = ("gsm8k", "mmlu", "ifeval", "bfcl")
# Answer tokens allowed per item. gsm8k: the probe's 768 cut a few long solutions short. ifeval: lm-eval's
# max_gen_toks. bfcl: the longest gold answer is six calls. A reasoning model gets `extra_tokens` on top.
MAX_TOKENS = {"gsm8k": 1024, "mmlu": mmlu.MAX_TOKENS, "ifeval": 1280, "bfcl": 1024}

IFEVAL_REPO = "google/IFEval"
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
IFEVAL_FILE = "ifeval_input_data.jsonl"
IFEVAL_SHA256 = "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"
LM_EVAL_VERSION = "0.4.13"  # ships the checker: lm_eval/tasks/ifeval (a copy of Google's instruction registry)

BFCL_VERSION = "2026.3.23"  # the bfcl-eval package: data (BFCL_v4_*.json) and checker in one wheel
BFCL_CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple")
MMLU_SAMPLE_SEED = 0

SOURCES = {
    "gsm8k": {"dataset": f"{gsm8k.REPO}@{gsm8k.REVISION}", "file": gsm8k.FILE, "licence": "MIT", "size": 1319,
              "scorer": "halo_planner.probes.gsm8k.grade: the number on the last `Answer:` line equals the gold number"},
    "mmlu": {"dataset": f"{mmlu.REPO}@{mmlu.REVISION}", "file": mmlu.FILE, "licence": "MIT", "size": 14042,
             "scorer": "halo_planner.probes.mmlu.grade: the reply starts with the gold letter"},
    "ifeval": {"dataset": f"{IFEVAL_REPO}@{IFEVAL_REVISION}", "file": IFEVAL_FILE, "licence": "Apache-2.0", "size": 541,
               "scorer": f"lm_eval=={LM_EVAL_VERSION} lm_eval.tasks.ifeval.utils.process_results; primary: prompt-level strict"},
    "bfcl": {"dataset": f"bfcl-eval=={BFCL_VERSION} package data (BFCL_v4), categories {', '.join(BFCL_CATEGORIES)}",
             "licence": "Apache-2.0", "size": 1000,
             "scorer": f"bfcl-eval=={BFCL_VERSION} eval_runner._evaluate_single_ast_entry -> ast_checker (function-calling mode)"},
}  # fmt: skip


def spread(total: int, limit: int) -> list[int]:
    """`limit` evenly spaced positions out of `total` (all of them when limit is 0 or not smaller)."""
    if limit <= 0 or limit >= total:
        return list(range(total))
    return [i * total // limit for i in range(limit)]


def build_gsm8k(limit: int = 0, *, rows: list[dict] | None = None) -> list[Item]:
    rows = rows if rows is not None else hf.load_rows(gsm8k.REPO, gsm8k.REVISION, gsm8k.FILE)
    return [
        Item(
            id=f"gsm8k-test-{i:04d}", suite="gsm8k",
            messages=[{"role": "user", "content": gsm8k.PROMPT.format(q=rows[i]["question"].strip())}],
            max_tokens=MAX_TOKENS["gsm8k"],
            meta={"row": i, "gold": gsm8k.gold_from_solution(rows[i]["answer"]), "revision": gsm8k.REVISION},
        )
        for i in spread(len(rows), limit)
    ]  # fmt: skip


def stratified_rows(subjects: Sequence[str], n: int, seed: int = MMLU_SAMPLE_SEED) -> list[int]:
    """Row numbers of a sample of `n`: every subject gets its proportional share (at least one row, largest
    remainders first), and the rows inside a subject are drawn by a generator that depends only on `seed`."""
    by_subject: dict[str, list[int]] = {}
    for i, s in enumerate(subjects):
        by_subject.setdefault(s, []).append(i)
    names = sorted(by_subject)
    if n < len(names):
        raise ValueError(f"a stratified sample needs at least one row per subject: n={n} < {len(names)} subjects")
    if n >= len(subjects):
        return list(range(len(subjects)))
    exact = {s: n * len(by_subject[s]) / len(subjects) for s in names}
    take = {s: max(1, int(exact[s])) for s in names}
    by_remainder = sorted(names, key=lambda s: (-(exact[s] - int(exact[s])), s))
    k = 0
    while sum(take.values()) < n:  # hand out what the rounding left, largest remainders first
        s = by_remainder[k % len(names)]
        if take[s] < len(by_subject[s]):
            take[s] += 1
        k += 1
    while sum(take.values()) > n:  # the "at least one" floor can overshoot: take back from the largest shares
        s = max((s for s in names if take[s] > 1), key=lambda s: (take[s], s))
        take[s] -= 1
    rng = rng_for("mmlu_public", seed)
    chosen: list[int] = []
    for s in names:
        chosen.extend(rng.sample(by_subject[s], take[s]))
    return sorted(chosen)


def build_mmlu(limit: int = 0, n: int = 0, *, rows: list[dict] | None = None) -> list[Item]:
    """All test rows, or a stratified sample of `n` of them (n=0: all)."""
    rows = rows if rows is not None else hf.load_rows(mmlu.REPO, mmlu.REVISION, mmlu.FILE, ["question", "subject", "choices", "answer"])
    keep = stratified_rows([r["subject"] for r in rows], n) if n else list(range(len(rows)))
    items = []
    for i in (keep[j] for j in spread(len(keep), limit)):
        r = rows[i]
        choices = "\n".join(f"{mmlu.LETTERS[k]}. {c}" for k, c in enumerate(r["choices"]))
        prompt = mmlu.PROMPT.format(subject=r["subject"].replace("_", " "), question=r["question"].strip(), choices=choices)
        items.append(
            Item(
                id=f"mmlu-test-{i:05d}", suite="mmlu", messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_TOKENS["mmlu"],
                meta={"row": i, "subject": r["subject"], "gold": mmlu.LETTERS[int(r["answer"])], "revision": mmlu.REVISION},
            )
        )  # fmt: skip
    return items


def ifeval_rows() -> list[dict]:
    data = hf.fetch(IFEVAL_REPO, IFEVAL_REVISION, IFEVAL_FILE).read_bytes()
    if hashlib.sha256(data).hexdigest() != IFEVAL_SHA256:
        raise ValueError(f"{IFEVAL_FILE} at {IFEVAL_REVISION} does not have the recorded sha256")
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def build_ifeval(limit: int = 0, *, rows: list[dict] | None = None) -> list[Item]:
    """One user message per IFEval prompt, exactly as the file has it (lm-eval's `doc_to_text: prompt`)."""
    rows = rows if rows is not None else ifeval_rows()
    return [
        Item(
            id=f"ifeval-{rows[i]['key']}", suite="ifeval", messages=[{"role": "user", "content": rows[i]["prompt"]}],
            max_tokens=MAX_TOKENS["ifeval"],
            meta={"key": rows[i]["key"], "instruction_id_list": rows[i]["instruction_id_list"],
                  "kwargs": rows[i]["kwargs"], "revision": IFEVAL_REVISION},
        )
        for i in spread(len(rows), limit)
    ]  # fmt: skip


def build_bfcl(limit: int = 0, categories: Sequence[str] = BFCL_CATEGORIES) -> list[Item]:
    """BFCL questions with the tools its OpenAI function-calling handler would send. Needs `bfcl-eval`.

    As `bfcl generate` does: entries are loaded with the language hint in each function description, the
    function list goes through `convert_to_tool(..., GORILLA_TO_OPENAPI, OPENAI_COMPLETIONS)` (dots in names
    become underscores), and the first turn's messages are sent unchanged."""
    from bfcl_eval.constants.enums import ModelStyle  # noqa: PLC0415 - only where bfcl-eval is installed
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI  # noqa: PLC0415
    from bfcl_eval.model_handler.utils import convert_to_tool  # noqa: PLC0415
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry  # noqa: PLC0415

    items: list[Item] = []
    for cat in categories:
        truth = {g["id"]: g["ground_truth"] for g in load_ground_truth_entry(cat)}
        for e in load_dataset_entry(cat):
            if len(e["question"]) != 1:
                raise ValueError(f"{e['id']}: expected a single turn, found {len(e['question'])}")
            items.append(
                Item(
                    id=f"bfcl-{e['id']}", suite="bfcl", messages=[dict(m) for m in e["question"][0]],
                    max_tokens=MAX_TOKENS["bfcl"],
                    tools=convert_to_tool(e["function"], GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS),
                    meta={"category": cat, "bfcl_id": e["id"], "ground_truth": truth[e["id"]], "bfcl_version": BFCL_VERSION},
                )
            )  # fmt: skip
    return [items[i] for i in spread(len(items), limit)]


BUILDERS = {"gsm8k": build_gsm8k, "mmlu": build_mmlu, "ifeval": build_ifeval, "bfcl": build_bfcl}


def build(sets: Sequence[str], limit: int = 0, mmlu_n: int = 0) -> list[Item]:
    items: list[Item] = []
    for name in sets:
        items.extend(build_mmlu(limit, mmlu_n) if name == "mmlu" else BUILDERS[name](limit))
    return items


def to_dict(item: Item) -> dict[str, Any]:
    return {"id": item.id, "suite": item.suite, "messages": item.messages, "max_tokens": item.max_tokens,
            "tools": item.tools, "meta": item.meta}  # fmt: skip


def from_dict(d: dict[str, Any]) -> Item:
    return Item(id=d["id"], suite=d["suite"], messages=d["messages"], max_tokens=d["max_tokens"], tools=d.get("tools"), meta=d.get("meta") or {})
