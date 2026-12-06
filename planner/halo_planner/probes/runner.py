"""Run the probe suites against one backend, grade by code, write a summary JSON and a per-item JSONL."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from halo_planner.probes import gsm8k, ifeval, mmlu, tools
from halo_planner.probes.common import PROBES_VERSION, Item

SUITES = {m.NAME: m for m in (ifeval, gsm8k, mmlu, tools)}
# The one number per suite that "the probe score" means (a key of that suite's summary).
PRIMARY = {"ifeval": "prompt_strict", "gsm8k": "exact", "mmlu": "exact", "tools": "exact"}
DEFAULT_N = 40


def read_git_head(root: Path) -> str | None:
    """HEAD commit read from .git without running git (git can be missing or broken)."""
    try:
        head = (root / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(" ", 1)[1]
        ref_file = root / ".git" / ref
        if ref_file.exists():
            return ref_file.read_text().strip()
        for line in (root / ".git" / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split(" ", 1)[0]
    except OSError:
        pass
    return None


def git_commit() -> str | None:
    return os.environ.get("HALO_GIT_COMMIT") or read_git_head(Path(__file__).resolve().parents[2])


def build_items(suites: Sequence[str], seed: int, n: int = DEFAULT_N) -> tuple[list[Item], dict[str, str]]:
    """Items of every requested suite; a suite whose data cannot be loaded is reported, not fatal."""
    items: list[Item] = []
    unavailable: dict[str, str] = {}
    for name in suites:
        try:
            items.extend(SUITES[name].build(seed, n))
        except Exception as e:  # DatasetUnavailable, a changed schema, ...: say so and keep the other suites
            unavailable[name] = f"{type(e).__name__}: {e}"
    return items, unavailable


def items_fingerprint(items: Sequence[Item]) -> str:
    blob = json.dumps([[i.id, i.messages, i.tools] for i in items], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def grade_record(rec: dict) -> dict[str, Any]:
    """Re-grade one JSONL record from what it stores (meta, reply text, tool calls)."""
    return SUITES[rec["suite"]].grade(rec["meta"], rec["response"], rec["tool_calls"])


def run_items(backend, items: Sequence[Item], extra_tokens: int = 0) -> list[dict]:
    """All requests go out as one batch (the OpenAI backend keeps them concurrent, transformers sorts by length).

    `extra_tokens` is added to every item's cap: room for a model that writes reasoning before its answer (Muse
    Glimmer), where the server counts the reasoning against the cap."""
    from halo_planner.eval.backends import ChatRequest  # noqa: PLC0415 - lazy: keeps this module light for tests

    reqs = [ChatRequest(list(i.messages), "native", i.max_tokens + extra_tokens, i.tools) for i in items]
    results = backend.complete_batch(reqs)
    records = []
    for item, res in zip(items, results, strict=True):
        error = f"{type(res).__name__}: {res}" if isinstance(res, BaseException) else None
        text = "" if error else res.text
        calls = (
            []
            if error
            else [{"name": c.name, "arguments": c.arguments, "raw": c.raw_arguments} for c in res.tool_calls]
        )
        rec = {
            "suite": item.suite, "id": item.id, "meta": item.meta,
            "messages": item.messages, "tools_offered": [t["function"]["name"] for t in item.tools or []],
            "response": text, "tool_calls": calls, "error": error,
            "finish_reason": None if error else res.finish_reason,
            "input_tokens": 0 if error else res.input_tokens, "output_tokens": 0 if error else res.output_tokens,
        }  # fmt: skip
        rec["grade"] = grade_record(rec)
        rec["correct"] = bool(rec["grade"]["correct"]) and error is None
        records.append(rec)
    return records


def summarize(records: Sequence[dict], unavailable: dict[str, str] | None = None) -> dict[str, Any]:
    """Every number in the summary is a function of the records, so it can be recomputed from the JSONL."""
    suites: dict[str, Any] = {}
    for name, mod in SUITES.items():
        rs = [r for r in records if r["suite"] == name]
        if not rs:
            continue
        s = mod.summarize(rs)
        s["primary"] = s[PRIMARY[name]]
        s["primary_metric"] = PRIMARY[name]
        s["input_tokens"] = sum(r["input_tokens"] for r in rs)
        s["output_tokens"] = sum(r["output_tokens"] for r in rs)
        s["truncated"] = sum(1 for r in rs if r["finish_reason"] == "length")
        suites[name] = s
    prim = [s["primary"] for s in suites.values() if s["primary"] is not None]
    return {
        "suites": suites,
        "macro_primary": sum(prim) / len(prim) if prim else None,
        "unavailable": dict(unavailable or {}),
        "n_items": len(records),
        "n_errors": sum(1 for r in records if r["error"] is not None),
        "input_tokens": sum(r["input_tokens"] for r in records),
        "output_tokens": sum(r["output_tokens"] for r in records),
    }


def run_probes(
    backend, *, seed: int, suites: Sequence[str] = tuple(SUITES), n: int = DEFAULT_N,
    meta: dict[str, Any] | None = None, extra_tokens: int = 0,
) -> tuple[dict[str, Any], list[dict]]:
    """Score `backend` on the probe suites. Returns (summary, per-item records); writes nothing."""
    started = time.monotonic()
    items, unavailable = build_items(suites, seed, n)
    t_build = time.monotonic() - started
    t0 = time.monotonic()
    records = run_items(backend, items, extra_tokens) if items else []
    t_gen = time.monotonic() - t0
    summary = summarize(records, unavailable)
    summary["meta"] = {
        "probes_version": PROBES_VERSION, "seed": seed, "n_per_suite": n, "suites": list(suites),
        "items_sha": items_fingerprint(items), "git_commit": git_commit(),
        "datasets": {
            "gsm8k": f"{gsm8k.REPO}@{gsm8k.REVISION}", "mmlu": f"{mmlu.REPO}@{mmlu.REVISION}",
            "ifeval": "generated (halo_planner.probes.ifeval)", "tools": "generated (halo_planner.probes.tools)",
        },
        "decoding": "temperature 0; max_tokens " + ", ".join(f"{k}={SUITES[k].MAX_TOKENS}" for k in suites)
        + (f"; plus {extra_tokens} for reasoning" if extra_tokens else ""),
        "timing_seconds": {"build_items": round(t_build, 2), "generate": round(t_gen, 2), "total": round(time.monotonic() - started, 2)},
        **(meta or {}),
    }  # fmt: skip
    return summary, records


def slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in s).strip("_")


def write_outputs(summary: dict, records: Sequence[dict], out_dir: Path, tag: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = summary["meta"]["seed"]
    jsonl = out_dir / f"{tag}_probes_seed{seed}.jsonl"
    path = out_dir / f"{tag}_probes_seed{seed}.json"
    with open(jsonl, "w") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return path, jsonl


def recompute(jsonl: Path) -> dict[str, Any]:
    """Re-grade a per-item JSONL from scratch and rebuild its summary, to check the stored numbers."""
    records = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    for r in records:
        r["grade"] = grade_record(r)
        r["correct"] = bool(r["grade"]["correct"]) and r["error"] is None
    return summarize(records)
