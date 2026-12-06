"""Grade stored records. GSM8K and MMLU use the probe suite's graders; IFEval and BFCL use the published checkers.

IFEval: `lm_eval.tasks.ifeval.utils.process_results`, lm-eval's copy of Google's instruction registry. It returns
the four official numbers; the item is "correct" when every instruction holds under the strict check.

BFCL: `bfcl_eval.eval_checker.eval_runner._evaluate_single_ast_entry`, the function `bfcl evaluate` calls per
entry, with BFCL's `OpenAICompletionsHandler` in function-calling mode doing the decoding (each call is
`{name: <arguments JSON string>}`, as that handler stores it) and `ast_checker` doing the comparison. The handler
is registered under a name of our own with `underscore_to_dot=True`, the setting BFCL uses for every model
that gets tool names with dots replaced by underscores. The request loop is ours (see `run`), so these are
BFCL's data and BFCL's checker but not a leaderboard submission.

The checkers are imported inside the functions: each needs its own package set (see the two requirements files).
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
from collections.abc import Sequence
from typing import Any

from halo_planner.probes import gsm8k, mmlu
from halo_planner.probes.common import Item

BFCL_REGISTRY_NAME = "halo-openai-compatible-FC"  # no "_": the checker turns "_" into "/" when it looks the name up
_PACKAGES = ("lm_eval", "nltk", "langdetect", "immutabledict", "bfcl-eval", "tree_sitter", "numpy", "pyarrow", "openai", "vllm")


def versions() -> dict[str, str]:
    """Installed versions of the packages that decide a score, where this runs."""
    out = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


# ---- IFEval ---------------------------------------------------------------------------------------------------------


def grade_ifeval(records: Sequence[dict]) -> None:
    import langdetect  # noqa: PLC0415
    from lm_eval.tasks.ifeval import utils  # noqa: PLC0415

    # The language check draws random numbers; a fixed seed makes a second scoring pass give the same grades.
    langdetect.DetectorFactory.seed = 0
    for r in records:
        m = r["meta"]
        doc = {"key": m["key"], "instruction_id_list": m["instruction_id_list"], "kwargs": m["kwargs"],
               "prompt": r["messages"][-1]["content"]}  # fmt: skip
        try:
            out = utils.process_results(doc, [r["response"]])
        except Exception as e:  # noqa: BLE001 - one reply the checker cannot read must not lose the other 540
            r["grade"] = {"correct": False, "prompt_loose": False, "inst_strict": [], "inst_loose": [],
                          "checker_exception": f"{type(e).__name__}: {e}"[:300]}  # fmt: skip
            continue
        r["grade"] = {
            "correct": bool(out["prompt_level_strict_acc"]), "prompt_loose": bool(out["prompt_level_loose_acc"]),
            "inst_strict": [bool(x) for x in out["inst_level_strict_acc"]],
            "inst_loose": [bool(x) for x in out["inst_level_loose_acc"]],
        }  # fmt: skip


# ---- BFCL -----------------------------------------------------------------------------------------------------------


class _Bfcl:
    """BFCL's handler, its per-entry evaluation function, and its entries (loaded as `bfcl evaluate` loads them)."""

    def __init__(self) -> None:
        os.environ.setdefault("OPENAI_API_KEY", "unused")  # the handler builds a client; nothing is ever sent
        from bfcl_eval.constants.enums import Language, ReturnFormat  # noqa: PLC0415
        from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig  # noqa: PLC0415
        from bfcl_eval.eval_checker.eval_runner import _evaluate_single_ast_entry  # noqa: PLC0415
        from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler  # noqa: PLC0415
        from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry  # noqa: PLC0415

        MODEL_CONFIG_MAPPING[BFCL_REGISTRY_NAME] = ModelConfig(
            model_name=BFCL_REGISTRY_NAME, display_name="OpenAI-compatible endpoint (FC)", url="", org="", license="",
            model_handler=OpenAICompletionsHandler, input_price=None, output_price=None,
            is_fc_model=True, underscore_to_dot=True,
        )  # fmt: skip
        self.handler = OpenAICompletionsHandler(BFCL_REGISTRY_NAME, 0, BFCL_REGISTRY_NAME, True)
        self.evaluate = _evaluate_single_ast_entry
        self.language, self.return_format = Language.PYTHON, ReturnFormat.PYTHON
        self._load_entries, self._load_truth = load_dataset_entry, load_ground_truth_entry
        self._entries: dict[str, dict[str, dict]] = {}
        self._truth: dict[str, dict[str, Any]] = {}

    def entry(self, category: str, bfcl_id: str) -> tuple[dict, Any]:
        if category not in self._entries:
            rows = self._load_entries(category, include_prereq=False, include_language_specific_hint=False)
            self._entries[category] = {e["id"]: e for e in rows}
            self._truth[category] = {g["id"]: g["ground_truth"] for g in self._load_truth(category)}
        return self._entries[category][bfcl_id], self._truth[category][bfcl_id]


def bfcl_model_result(rec: dict) -> Any:
    """What BFCL's OpenAI handler would have stored for this reply: a list of `{name: arguments string}`, or the
    text when the model made no call. An empty arguments string is stored as `{}` (a call without arguments)."""
    if rec["tool_calls"]:
        return [{c["name"]: c["raw"] if (c.get("raw") or "").strip() else "{}"} for c in rec["tool_calls"]]
    return rec["response"]


def grade_bfcl(records: Sequence[dict]) -> None:
    ctx = _Bfcl()
    for r in records:
        m = r["meta"]
        entry, truth = ctx.entry(m["category"], m["bfcl_id"])
        if "ground_truth" in m and m["ground_truth"] != truth:
            raise ValueError(f"{m['bfcl_id']}: the stored ground truth is not the installed package's (another bfcl-eval version?)")
        out = ctx.evaluate(ctx.handler, m["bfcl_id"], bfcl_model_result(r), truth, entry, BFCL_REGISTRY_NAME,
                           m["category"], language=ctx.language, return_format=ctx.return_format, has_tool_call_tag=False)  # fmt: skip
        r["grade"] = {"correct": bool(out["valid"]), "n_calls": len(r["tool_calls"])}
        if not out["valid"]:
            r["grade"]["error_type"] = out.get("error_type")
            r["grade"]["checker_error"] = json.dumps(out.get("error"), default=str)[:600]


# ---- all four -------------------------------------------------------------------------------------------------------


def grade_records(records: Sequence[dict]) -> list[dict]:
    """Set `grade` and `correct` on every record (in place) and return them. A failed request is never correct."""
    by_suite: dict[str, list[dict]] = {}
    for r in records:
        by_suite.setdefault(r["suite"], []).append(r)
    for suite, rs in by_suite.items():
        if suite == "gsm8k":
            for r in rs:
                r["grade"] = gsm8k.grade(r["meta"], r["response"])
        elif suite == "mmlu":
            for r in rs:
                r["grade"] = mmlu.grade(r["meta"], r["response"])
        elif suite == "ifeval":
            grade_ifeval(rs)
        elif suite == "bfcl":
            grade_bfcl(rs)
        else:
            raise KeyError(f"no grader for suite {suite!r}")
        for r in rs:
            r["correct"] = bool(r["grade"]["correct"]) and r["error"] is None
    return list(records)


# ---- self-test: gold answers through the graders, before any GPU time is spent --------------------------------------


def _gold_value(spec: dict, options: list, required: bool) -> tuple[bool, Any]:
    """(send it?, value) for one parameter of a BFCL gold call: the first accepted value, unpacking the per-key
    option lists BFCL uses for dict parameters. A parameter that may be left out ("" among the options) is left
    out unless the function requires it."""
    if "" in options and not required:
        return False, None
    v = next(o for o in options if o != "")
    if spec.get("type") == "dict" and isinstance(v, dict):
        return True, {k: o[0] for k, o in v.items() if "" not in o}
    if spec.get("type") in ("array", "tuple") and (spec.get("items") or {}).get("type") == "dict" and isinstance(v, list):
        return True, [{k: o[0] for k, o in d.items() if "" not in o} for d in v]
    return True, v


def gold_record(item: Item, functions: dict[str, dict] | None = None) -> dict:
    """A record holding the reply that should be graded correct (IFEval has none: a plain sentence is used)."""
    rec = {"suite": item.suite, "id": item.id, "meta": item.meta, "messages": item.messages, "response": "",
           "tool_calls": [], "error": None, "finish_reason": "stop", "input_tokens": 0, "output_tokens": 0}  # fmt: skip
    if item.suite == "gsm8k":
        gold = float(item.meta["gold"])
        rec["response"] = f"Answer: {int(gold) if gold.is_integer() else gold!r}"
    elif item.suite == "mmlu":
        rec["response"] = item.meta["gold"]
    elif item.suite == "ifeval":
        rec["response"] = "This is a short reply that follows no instruction in particular."
    elif item.suite == "bfcl":
        for call in item.meta["ground_truth"]:
            (name, params), = call.items()
            spec = (functions or {}).get(name, {}).get("parameters", {})
            args = {}
            for p, options in params.items():
                send, value = _gold_value(spec.get("properties", {}).get(p, {}), options, p in spec.get("required", []))
                if send:
                    args[p] = value
            rec["tool_calls"].append({"name": name.replace(".", "_"), "arguments": args, "raw": json.dumps(args)})
    return rec


def selftest(items: Sequence[Item]) -> dict[str, dict[str, Any]]:
    """Per set: how many gold replies the grader accepts (IFEval: that the checker runs on every prompt)."""
    functions: dict[str, dict[str, dict]] = {}
    if any(i.suite == "bfcl" for i in items):
        ctx = _Bfcl()
        for i in items:
            if i.suite == "bfcl":
                functions[i.id] = {f["name"]: f for f in ctx.entry(i.meta["category"], i.meta["bfcl_id"])[0]["function"]}
    records = grade_records([gold_record(i, functions.get(i.id)) for i in items])
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        s = out.setdefault(r["suite"], {"n": 0, "accepted": 0, "checker_exceptions": 0, "rejected_ids": []})
        s["n"] += 1
        s["accepted"] += int(r["correct"])
        s["checker_exceptions"] += int("checker_exception" in r["grade"])
        if not r["correct"] and r["suite"] != "ifeval" and len(s["rejected_ids"]) < 20:
            s["rejected_ids"].append(r["id"])
    for name, s in out.items():
        # IFEval has no gold reply: the test is that the official checker ran on every prompt.
        s["ok"] = s["checker_exceptions"] == 0 if name == "ifeval" else s["accepted"] == s["n"]
    return out
