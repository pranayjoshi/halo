"""Per-arm accuracy and the paired comparison of two arms on the same items.

The test is McNemar's exact test: among the items the two arms disagree on, a two-sided binomial test of
"base only right" against "tuned only right". That is the probe suite's paired sign test
(halo_planner.probes.report.sign_test_p), reused here. The interval on the difference is the paired Wald
interval, (b - c)/n +/- 1.96 * sqrt(b + c - (b - c)^2/n)/n.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from halo_planner.probes.common import rate, wilson
from halo_planner.probes.report import sign_test_p

ORDER = ("gsm8k", "mmlu", "ifeval", "bfcl")
LABEL = {"gsm8k": "GSM8K test (maths)", "mmlu": "MMLU test (knowledge)", "ifeval": "IFEval (instructions), prompt-level strict",
         "bfcl": "BFCL v4 non-live AST (tool use), all categories"}  # fmt: skip


def _ok(r: dict) -> bool:
    return bool(r["correct"])


def _loose(r: dict) -> bool:
    return bool(r["grade"].get("prompt_loose")) and r["error"] is None


def rows_for(records: Sequence[dict]) -> list[tuple[str, str, Callable[[dict], bool], Callable[[dict], bool]]]:
    """(key, label, which records, what counts as right) for every line of the table, in a fixed order."""
    suites = {r["suite"] for r in records}
    rows: list[tuple[str, str, Callable[[dict], bool], Callable[[dict], bool]]] = []
    for s in ORDER:
        if s not in suites:
            continue
        rows.append((s, LABEL[s], lambda r, s=s: r["suite"] == s, _ok))
        if s == "ifeval":
            rows.append(("ifeval_loose", "IFEval, prompt-level loose", lambda r: r["suite"] == "ifeval", _loose))
        if s == "bfcl":
            cats = sorted({r["meta"]["category"] for r in records if r["suite"] == "bfcl"})
            rows.extend((f"bfcl:{c}", f"BFCL {c}", lambda r, c=c: r["suite"] == "bfcl" and r["meta"]["category"] == c, _ok) for c in cats)
    return rows


def arm_summary(records: Sequence[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, label, pick, right in rows_for(records):
        rs = [r for r in records if pick(r)]
        k = sum(1 for r in rs if right(r))
        out[key] = {
            "label": label, "n": len(rs), "correct": k, "accuracy": rate(k, len(rs)), "ci95": wilson(k, len(rs)),
            "errors": sum(1 for r in rs if r["error"] is not None),
            "truncated": sum(1 for r in rs if r["finish_reason"] == "length"),
            "input_tokens": sum(r["input_tokens"] for r in rs), "output_tokens": sum(r["output_tokens"] for r in rs),
        }  # fmt: skip
    g = [r for r in records if r["suite"] == "gsm8k"]
    if g:
        out["gsm8k"]["lenient"] = rate(sum(1 for r in g if r["grade"].get("lenient_correct") and r["error"] is None), len(g))
        out["gsm8k"]["answer_line_rate"] = rate(sum(1 for r in g if r["grade"].get("has_answer_line")), len(g))
    m = [r for r in records if r["suite"] == "mmlu"]
    if m:
        out["mmlu"]["unparsed_rate"] = rate(sum(1 for r in m if r["grade"].get("predicted") is None), len(m))
        out["mmlu"]["subjects"] = len({r["meta"]["subject"] for r in m})
    f = [r for r in records if r["suite"] == "ifeval"]
    if f:
        for name in ("inst_strict", "inst_loose"):
            flat = [x for r in f for x in (r["grade"].get(name) or [False] * len(r["meta"]["instruction_id_list"]))]
            out["ifeval"][f"{name}_accuracy"] = rate(sum(flat), len(flat))
        out["ifeval"]["checker_exceptions"] = sum(1 for r in f if "checker_exception" in r["grade"])
    b = [r for r in records if r["suite"] == "bfcl"]
    if b:
        per = [v["accuracy"] for k, v in out.items() if k.startswith("bfcl:")]
        out["bfcl"]["category_mean"] = sum(per) / len(per)  # BFCL's own headline averages the categories unweighted
    return out


def paired(base: Sequence[dict], tuned: Sequence[dict]) -> dict[str, Any]:
    """Per table line: both arms on the items they share (they must share all of them)."""
    tb = {r["id"]: r for r in tuned}
    if len(tb) != len(tuned) or len({r["id"] for r in base}) != len(base):
        raise ValueError("duplicate item ids inside an arm")
    if set(tb) != {r["id"] for r in base}:
        raise ValueError("the two arms do not hold the same items")
    out: dict[str, Any] = {}
    for key, label, pick, right in rows_for(base):
        rs = [r for r in base if pick(r)]
        n = len(rs)
        x = [right(r) for r in rs]
        y = [right(tb[r["id"]]) for r in rs]
        both = sum(1 for a, c in zip(x, y, strict=True) if a and c)
        b = sum(1 for a, c in zip(x, y, strict=True) if a and not c)
        c_ = sum(1 for a, c in zip(x, y, strict=True) if c and not a)
        diff = (c_ - b) / n
        half = 1.96 * math.sqrt(max(0.0, b + c_ - (b - c_) ** 2 / n)) / n
        out[key] = {
            "label": label, "n": n, "base": sum(x) / n, "tuned": sum(y) / n, "difference": diff,
            "difference_ci95": (diff - half, diff + half), "both": both, "base_only": b, "tuned_only": c_,
            "neither": n - both - b - c_, "mcnemar_exact_p": sign_test_p(b, c_),
        }  # fmt: skip
    return out


def render(pairs: dict[str, Any], base_name: str = "base", tuned_name: str = "tuned") -> str:
    head = f"| set | n | {base_name} % | {tuned_name} % | difference (points) | 95% interval | {base_name} only right | {tuned_name} only right | McNemar exact p |"
    lines = [head, "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in pairs.values():
        lo, hi = p["difference_ci95"]
        lines.append(
            f"| {p['label']} | {p['n']} | {100 * p['base']:.1f} | {100 * p['tuned']:.1f} | {100 * p['difference']:+.1f} "
            f"| {100 * lo:+.1f} to {100 * hi:+.1f} | {p['base_only']} | {p['tuned_only']} | {p['mcnemar_exact_p']:.3g} |"
        )
    return "\n".join(lines)


def render_arm(name: str, s: dict[str, Any]) -> str:
    lines = [f"{name}:"]
    for key, v in s.items():
        extra = "".join(
            f" {k}={v[k]:.3f}" for k in ("lenient", "answer_line_rate", "unparsed_rate", "inst_strict_accuracy", "inst_loose_accuracy", "category_mean") if v.get(k) is not None
        )  # fmt: skip
        flags = (f" errors={v['errors']}" if v["errors"] else "") + (f" truncated={v['truncated']}" if v["truncated"] else "")
        flags += f" checker_exceptions={v['checker_exceptions']}" if v.get("checker_exceptions") else ""
        lines.append(f"  {key:22s} n={v['n']:5d} accuracy={v['accuracy']:.4f}{extra}{flags}  out_tokens={v['output_tokens']}")
    return "\n".join(lines)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, records: Sequence[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")


# ---- a run directory: <arm>.jsonl per arm, arms named base / tuned / base_repeat, optionally with _<level> -----------

KINDS = ("base_repeat", "base", "tuned")


def split_arm(name: str) -> tuple[str, str]:
    """('base' | 'tuned' | 'base_repeat', level or '') from an arm name such as 'tuned' or 'base_high'."""
    for kind in KINDS:
        if name == kind:
            return kind, ""
        if name.startswith(kind + "_"):
            return kind, name[len(kind) + 1 :]
    raise ValueError(f"not an arm name: {name!r}")


def _shared(a: Sequence[dict], b: Sequence[dict]) -> tuple[list[dict], list[dict], list[str]]:
    """Both arms cut down to the sets they both finished on identical items, and the names of the sets left out."""
    def ids(rs: Sequence[dict]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for r in rs:
            out.setdefault(r["suite"], set()).add(r["id"])
        return out

    ia, ib = ids(a), ids(b)
    keep = {s for s in ia if ia[s] == ib.get(s)}
    return [r for r in a if r["suite"] in keep], [r for r in b if r["suite"] in keep], sorted((set(ia) | set(ib)) - keep)


def summarize_run(arms: dict[str, list[dict]]) -> dict[str, Any]:
    """Per-arm numbers, and for every level: tuned against base, plus base against its repeat when there is one
    (the same model twice: what decoding noise alone moves)."""
    out: dict[str, Any] = {"arms": {name: arm_summary(rs) for name, rs in arms.items()}, "comparisons": []}
    for name in arms:
        kind, level = split_arm(name)
        if kind != "base":
            continue
        for other_kind, what in (("tuned", "tuned against base"), ("base_repeat", "base against a repeat of base (noise)")):
            other = other_kind + (f"_{level}" if level else "")
            if other not in arms:
                continue
            a, b, skipped = _shared(arms[name], arms[other])
            out["comparisons"].append({"base": name, "other": other, "what": what, "sets_left_out": skipped,
                                       "pairs": paired(a, b) if a else {}})  # fmt: skip
    return out


def render_run(summary: dict[str, Any]) -> str:
    parts = []
    for c in summary["comparisons"]:
        parts.append(f"### {c['what']}: `{c['other']}` vs `{c['base']}`\n")
        parts.append(render(c["pairs"], c["base"], c["other"]))
        if c["sets_left_out"]:
            parts.append(f"\nLeft out (not finished by both arms on the same items): {', '.join(c['sets_left_out'])}")
        parts.append("")
    parts.append("```")
    parts.extend(render_arm(name, s) for name, s in summary["arms"].items())
    parts.append("```")
    return "\n".join(parts)


def load_run(run_dir: Path) -> dict[str, list[dict]]:
    arms = {}
    for p in sorted(run_dir.glob("*.jsonl")):
        try:
            split_arm(p.stem)
        except ValueError:
            continue  # items.jsonl and anything else that is not an arm
        arms[p.stem] = read_jsonl(p)
    order = {k: i for i, k in enumerate(("base", "tuned", "base_repeat"))}
    return dict(sorted(arms.items(), key=lambda kv: (split_arm(kv[0])[1], order[split_arm(kv[0])[0]])))
