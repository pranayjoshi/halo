"""Collect what the demo page's "Tool calls, side by side" section shows, from the eval command's own BFCL rows.

    python3 toolcalls.py                                  # rewrites toolcalls.json from the evidence rows
    python3 toolcalls.py --carry BASE.jsonl TUNED.jsonl   # first copies the rows from a run's bfcl/bfcl.jsonl files

The rows are the 400 BFCL v4 requests that need several calls at once (categories `parallel` and
`parallel_multiple`), as Muse-Glimmer-30B answered them in the eval command's run at seed 1, untrained and with the
adapter: submission/evidence/judged/jr_glimmer_{base_base,tuned_tuned}/bfcl_multi_call.jsonl. Each row holds the
request, the names of the tools offered, what BFCL expects, the calls the model made and the verdict of BFCL's own
checker. The page shows ten of them, picked by the rule in RULE, and three counts over all 400. Nothing is computed
here except those counts, and the pass counts are checked against the run's summary.json. Standard library only.

BFCL (Berkeley Function Calling Leaderboard) is Apache-2.0: https://github.com/ShishirPatil/gorilla
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
EVIDENCE = HERE.parent.parent / "submission" / "evidence" / "judged"
ARMS = (("untrained", "jr_glimmer_base_base"), ("adapter", "jr_glimmer_tuned_tuned"))
CATEGORIES = ("parallel", "parallel_multiple")
FILE = "bfcl_multi_call.jsonl"
PER_CATEGORY = 5
RULE = f"the first {PER_CATEGORY} requests by number in each of BFCL's two categories that need several calls at once ({' and '.join(CATEGORIES)})"


def number(bfcl_id: str) -> int:
    return int(bfcl_id.rsplit("_", 1)[1])


def reason(checker_error: str) -> str:
    """The checker's message for a failed item: its first line, then the first detail it gives, if any.

    The eval command stores the message as the text of a JSON list, cut off after about 600 characters, so the two
    strings are read with a pattern rather than by parsing the whole list.
    """
    if not checker_error:
        return ""
    first = re.match(r'\["((?:[^"\\]|\\.)*)"', checker_error)
    detail = re.search(r'"sub_error": \["((?:[^"\\]|\\.)*)"', checker_error)
    assert first, checker_error[:80]
    return " ".join(json.loads(f'"{m.group(1)}"') for m in (first, detail) if m)


def carry(sources: list[str]) -> None:
    """Copy the multi-call rows of a run's bfcl.jsonl files into the evidence folder, keeping only what the page needs."""
    for (_, folder), source in zip(ARMS, sources, strict=True):
        rows = []
        for line in pathlib.Path(source).read_text().splitlines():
            r = json.loads(line)
            if r["meta"]["category"] not in CATEGORIES:
                continue
            assert len(r["messages"]) == 1 and r["messages"][0]["role"] == "user" and not r["error"]
            grade = r["grade"]
            assert grade["correct"] == r["correct"]
            rows.append({
                "id": r["meta"]["bfcl_id"], "category": r["meta"]["category"], "request": r["messages"][0]["content"],
                "tools_offered": r["tools_offered"], "expected": r["meta"]["ground_truth"],
                "tool_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in r["tool_calls"] or []],
                "reply_text": r["response"], "correct": grade["correct"], "checker_error": grade.get("checker_error", ""),
            })  # fmt: skip
        rows.sort(key=lambda r: (r["category"], number(r["id"])))
        (EVIDENCE / folder / FILE).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"carried {len(rows)} rows to {EVIDENCE / folder / FILE}")


def main() -> None:
    if sys.argv[1:2] == ["--carry"]:
        carry(sys.argv[2:4])
    rows, summary = {}, {}
    for who, folder in ARMS:
        rows[who] = {r["id"]: r for r in map(json.loads, (EVIDENCE / folder / FILE).read_text().splitlines())}
        summary[who] = json.loads((EVIDENCE / folder / "summary.json").read_text())
    ids = sorted(rows["untrained"], key=lambda i: (rows["untrained"][i]["category"], number(i)))
    assert set(ids) == set(rows["adapter"]) and len(ids) == 400
    counts = {}
    for who, _ in ARMS:
        mine = rows[who].values()
        by_category = summary[who]["metrics"]["bfcl"]["by_category"]
        passed = sum(r["correct"] for r in mine)
        assert passed == sum(by_category[c]["correct"] for c in CATEGORIES)  # the same run as the summary
        counts[who] = {
            "passed": passed,
            "too_few_calls": sum(len(r["tool_calls"]) < len(r["expected"]) for r in mine),
            "needed_number_of_calls": sum(len(r["tool_calls"]) == len(r["expected"]) for r in mine),
        }
    shown = [i for c in CATEGORIES for i in [j for j in ids if rows["untrained"][j]["category"] == c][:PER_CATEGORY]]
    items = []
    for i in shown:
        u, a = rows["untrained"][i], rows["adapter"][i]
        assert (u["request"], u["expected"], u["tools_offered"]) == (a["request"], a["expected"], a["tools_offered"])
        arm = lambda r: {"tool_calls": r["tool_calls"], "reply_text": r["reply_text"], "correct": r["correct"], "reason": reason(r["checker_error"])}  # noqa: E731
        items.append({"id": i, "category": u["category"], "request": u["request"], "tools_offered": u["tools_offered"],
                      "expected": u["expected"], "untrained": arm(u), "adapter": arm(a)})  # fmt: skip
    run = summary["untrained"]["run"]
    out = {
        "model": "Muse-Glimmer-30B", "n": len(ids), "rule": RULE, "counts": counts, "items": items,
        "shown_passed": {who: sum(it[who]["correct"] for it in items) for who, _ in ARMS},
        "setup": f"reasoning level {run['level']}, seed {run['seed']}, temperature {run['temperature']}, vLLM {run['vllm_version']}",
        "source": [f"submission/evidence/judged/{folder}/{FILE}" for _, folder in ARMS],
    }  # fmt: skip
    (HERE / "toolcalls.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(out["setup"])
    for who, _ in ARMS:
        print(f"  {who:9} {counts[who]} | of the {len(items)} shown: {out['shown_passed'][who]} passed")


if __name__ == "__main__":
    main()
