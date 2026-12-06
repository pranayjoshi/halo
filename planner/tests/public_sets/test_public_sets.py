"""Public-set measurement: item building, the request loop with a scripted backend, grading, paired statistics.

No network, no model and neither published checker: dataset rows are hand-written, and the IFEval and BFCL
graders (which need lm-eval and bfcl-eval) are only exercised up to the point where they hand over to them.
"""

from __future__ import annotations

import json

import pytest

from baseline.public_sets import run, score, sets, stats
from baseline.public_sets.__main__ import main as cli_main
from halo_planner.eval.backends import Completion, FakeBackend, ModelToolCall
from halo_planner.probes import report
from halo_planner.probes.common import Item

GSM_ROWS = [{"question": f"Tom has {i} apples and buys 3 more. How many?", "answer": f"work\n#### {i + 3}"} for i in range(30)]
SUBJECTS = {"anatomy": 100, "astronomy": 50, "virology": 30, "law": 15, "logic": 5}
MMLU_ROWS = [
    {"question": f"Question {s} {k}?", "subject": s, "choices": ["w", "x", "y", "z"], "answer": (k + len(s)) % 4}
    for s, n in SUBJECTS.items()
    for k in range(n)
]
IFEVAL_ROWS = [
    {"key": 1000 + k, "prompt": f"Write about topic {k} without commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    for k in range(7)
]


def test_spread_is_even_and_complete():
    assert sets.spread(10, 0) == list(range(10))
    assert sets.spread(10, 50) == list(range(10))
    assert sets.spread(1000, 4) == [0, 250, 500, 750]


def test_gsm8k_takes_every_row_once_with_the_probe_prompt():
    items = sets.build_gsm8k(rows=GSM_ROWS)
    assert [i.meta["row"] for i in items] == list(range(30)) and len({i.id for i in items}) == 30
    assert items[4].meta["gold"] == 7.0 and "Answer: <number>" in items[4].messages[0]["content"]
    assert [i.meta["row"] for i in sets.build_gsm8k(3, rows=GSM_ROWS)] == [0, 10, 20]


def test_mmlu_full_and_stratified_sample():
    full = sets.build_mmlu(rows=MMLU_ROWS)
    assert len(full) == 200 and len({i.id for i in full}) == 200
    assert full[0].meta["gold"] in "ABCD" and "A. w" in full[0].messages[0]["content"]
    sample = sets.build_mmlu(n=40, rows=MMLU_ROWS)
    per = {s: sum(1 for i in sample if i.meta["subject"] == s) for s in SUBJECTS}
    assert per == {"anatomy": 20, "astronomy": 10, "virology": 6, "law": 3, "logic": 1}
    assert [i.id for i in sample] == [i.id for i in sets.build_mmlu(n=40, rows=MMLU_ROWS)]  # same items every time
    assert {i.id for i in sample} <= {i.id for i in full}
    tiny = sets.stratified_rows([r["subject"] for r in MMLU_ROWS], 5)
    assert len(tiny) == 5 and {MMLU_ROWS[i]["subject"] for i in tiny} == set(SUBJECTS)  # one per subject
    with pytest.raises(ValueError):
        sets.stratified_rows([r["subject"] for r in MMLU_ROWS], 3)


def test_ifeval_prompt_is_sent_unchanged():
    items = sets.build_ifeval(rows=IFEVAL_ROWS)
    assert [i.id for i in items][:2] == ["ifeval-1000", "ifeval-1001"]
    assert items[0].messages == [{"role": "user", "content": IFEVAL_ROWS[0]["prompt"]}]
    assert items[0].max_tokens == 1280 and items[0].meta["instruction_id_list"] == ["punctuation:no_comma"]
    assert sets.from_dict(json.loads(json.dumps(sets.to_dict(items[0])))) == items[0]


def _tool_item() -> Item:
    tool = {"type": "function", "function": {"name": "math_factorial", "description": "d", "parameters": {"type": "object", "properties": {}}}}
    return Item(id="bfcl-simple_python_1", suite="bfcl", messages=[{"role": "user", "content": "5!"}], max_tokens=64, tools=[tool],
                meta={"category": "simple_python", "bfcl_id": "simple_python_1", "ground_truth": [{"math.factorial": {"number": [5], "exact": [True, ""]}}]})  # fmt: skip


def test_generate_keeps_replies_calls_and_errors():
    items = [*sets.build_gsm8k(2, rows=GSM_ROWS), _tool_item()]

    def respond(req):
        if req.tools:
            return Completion("", (ModelToolCall("c0", "math_factorial", {"number": 5}, '{"number": 5}'),), 9, 4)
        if "0 apples" in req.messages[0]["content"]:
            raise RuntimeError("boom")
        return Completion("Answer: 18", (), 20, 6, "length")

    seen = []
    backend = FakeBackend(lambda req: (seen.append(req.max_tokens), respond(req))[1])
    recs = run.generate(backend, items, extra_tokens=100)
    assert seen == [1124, 1124, 164]
    assert recs[0]["error"].startswith("RuntimeError") and recs[0]["response"] == "" and recs[0]["output_tokens"] == 0
    assert recs[1]["response"] == "Answer: 18" and recs[1]["finish_reason"] == "length" and recs[1]["error"] is None
    assert recs[2]["tool_calls"] == [{"name": "math_factorial", "arguments": {"number": 5}, "raw": '{"number": 5}'}]
    assert recs[2]["tools_offered"] == ["math_factorial"] and [r["id"] for r in recs] == [i.id for i in items]
    assert score.bfcl_model_result(recs[2]) == [{"math_factorial": '{"number": 5}'}]  # what BFCL's handler stores
    assert score.bfcl_model_result({"tool_calls": [], "response": "It is 120."}) == "It is 120."
    assert score.bfcl_model_result({"tool_calls": [{"name": "f", "arguments": {}, "raw": ""}], "response": ""}) == [{"f": "{}"}]


def test_gold_records_and_text_grading():
    items = [*sets.build_gsm8k(rows=GSM_ROWS), *sets.build_mmlu(rows=MMLU_ROWS)]
    recs = score.grade_records([score.gold_record(i) for i in items])
    assert all(r["correct"] for r in recs)
    wrong = score.gold_record(items[0])
    wrong["response"] = "Answer: -1"
    failed = score.gold_record(items[1])
    failed["error"] = "APITimeoutError: timed out"
    score.grade_records([wrong, failed])
    assert not wrong["correct"] and not failed["correct"]  # a right answer on a failed request never counts
    with pytest.raises(KeyError):
        score.grade_records([{**wrong, "suite": "nope"}])
    fn = {"math.factorial": {"parameters": {"properties": {"number": {"type": "integer"}}, "required": ["number"]}}}
    assert score.gold_record(_tool_item(), fn)["tool_calls"] == [{"name": "math_factorial", "arguments": {"number": 5}, "raw": '{"number": 5}'}]
    assert score._gold_value({"type": "dict"}, [{"a": [1, 2], "b": ["", 3]}], True) == (True, {"a": 1})
    assert score._gold_value({"type": "integer"}, ["", 4], True) == (True, 4)
    assert score._gold_value({"type": "integer"}, ["", 4], False) == (False, None)


def _arm(items, right: set[int], loose: set[int] = frozenset()) -> list[dict]:
    recs = []
    for k, i in enumerate(items):
        r = score.gold_record(i)
        r["grade"] = {"correct": k in right}
        if i.suite == "ifeval":
            r["grade"].update(prompt_loose=k in right or k in loose, inst_strict=[k in right], inst_loose=[k in right or k in loose])
        r["correct"] = k in right
        recs.append(r)
    return recs


def test_paired_counts_and_exact_mcnemar():
    items = sets.build_gsm8k(rows=GSM_ROWS)
    base = _arm(items, set(range(20)))  # 20 right
    tuned = _arm(items, set(range(8, 22)))  # loses 0..7, gains 20..21
    p = stats.paired(base, tuned)["gsm8k"]
    assert (p["n"], p["both"], p["base_only"], p["tuned_only"], p["neither"]) == (30, 12, 8, 2, 8)
    assert p["difference"] == pytest.approx(-0.2) and p["base"] == pytest.approx(20 / 30)
    assert p["mcnemar_exact_p"] == pytest.approx(2 * (1 + 10 + 45) / 1024)  # two-sided binomial, 2 of 10
    lo, hi = p["difference_ci95"]
    assert lo < -0.2 < hi < 0
    assert stats.paired(base, base)["gsm8k"]["mcnemar_exact_p"] == 1.0
    with pytest.raises(ValueError):
        stats.paired(base, tuned[:-1])


def test_run_summary_table_and_probe_compare(tmp_path, capsys):
    items = [*sets.build_gsm8k(rows=GSM_ROWS), *sets.build_ifeval(rows=IFEVAL_ROWS), _tool_item()]
    arms = {"base": _arm(items, set(range(25)) | {30, 31, 37}), "tuned": _arm(items, set(range(5, 30)) | {30}, loose={31}),
            "base_repeat": _arm(items, set(range(1, 25)) | {30, 31, 37})}  # fmt: skip
    for name, recs in arms.items():
        stats.write_jsonl(tmp_path / f"{name}.jsonl", recs)
        (tmp_path / f"{name}.json").write_text(json.dumps({"meta": {"seed": 0, "items_sha": "x", "tag": name}}))
    stats.write_jsonl(tmp_path / "items.jsonl", [sets.to_dict(i) for i in items])  # not an arm: must be skipped
    loaded = stats.load_run(tmp_path)
    assert list(loaded) == ["base", "tuned", "base_repeat"]
    s = stats.summarize_run(loaded)
    assert [(c["base"], c["other"]) for c in s["comparisons"]] == [("base", "tuned"), ("base", "base_repeat")]
    pairs = s["comparisons"][0]["pairs"]
    assert list(pairs) == ["gsm8k", "ifeval", "ifeval_loose", "bfcl", "bfcl:simple_python"]
    assert (pairs["ifeval"]["base_only"], pairs["ifeval_loose"]["base_only"], pairs["bfcl"]["base_only"]) == (1, 0, 1)
    assert s["arms"]["tuned"]["ifeval"]["inst_loose_accuracy"] == pytest.approx(2 / 7)
    assert s["arms"]["base"]["bfcl"]["category_mean"] == 1.0
    assert s["comparisons"][1]["pairs"]["gsm8k"]["base_only"] == 1  # the repeat differs on one item
    text = stats.render_run(s)
    assert "| GSM8K test (maths) | 30 | 83.3 | 83.3 | +0.0 |" in text and "McNemar exact p" in text
    assert cli_main(["summary", str(tmp_path)]) == 0 and "tuned against base" in capsys.readouterr().out
    # the probe suite's own paired command reads the same files and finds the same discordant counts
    probe = report.compare(report.load([tmp_path / "base.json"]), report.load([tmp_path / "tuned.json"]))
    assert (probe["suites"]["gsm8k"]["base_only"], probe["suites"]["gsm8k"]["other_only"]) == (5, 5)
    assert probe["suites"]["gsm8k"]["sign_test_p"] == pairs["gsm8k"]["mcnemar_exact_p"]


def test_an_unfinished_set_is_left_out_not_guessed():
    items = [*sets.build_gsm8k(rows=GSM_ROWS), *sets.build_ifeval(rows=IFEVAL_ROWS)]
    base, tuned = _arm(items, {0, 1}), _arm(items[:33], {0})  # the tuned arm stopped inside ifeval
    s = stats.summarize_run({"base_low": base, "tuned_low": tuned})
    c = s["comparisons"][0]
    assert c["sets_left_out"] == ["ifeval"] and list(c["pairs"]) == ["gsm8k"] and (c["base"], c["other"]) == ("base_low", "tuned_low")
    assert stats.split_arm("base_repeat_high") == ("base_repeat", "high")
