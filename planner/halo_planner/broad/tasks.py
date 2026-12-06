"""Verified records (verified.jsonl) -> ordinary contract `Task`s with a gold plan and a grading spec.

The gold plan is re-run on the rebuilt world; its final state is the expected state of the task's
`gen.grading.GradingSpec` (`_expected` is filled directly, there are no expected ops), so `gen.grade` grades
any agent's outcome against the gold outcome: same change to the world, field by field, free-text fields
only on the values the verified plans all wrote; required answer values in the printed output; no
competing value; no dump. The record carries a hash of the gold final state: a mismatch means the engine
changed since verification, and the task is refused.
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from halo_planner.broad.engine import compile_spec, digest
from halo_planner.contract import Task
from halo_planner.gen.checks import Code, Num, Req, Text
from halo_planner.gen.grading import GradingSpec
from halo_planner.gen.oracle import OracleExtractor

RECORD_FORMAT = "broad-task/1"


def req_of(d: dict) -> Req:
    if "num" in d:
        return Num(float(d["num"]))
    if "code" in d:
        return Code(str(d["code"]))
    if "text" in d:
        return Text(str(d["text"]))
    raise ValueError(f"unknown requirement {d!r}")


def req_json(r: Req) -> dict:
    if isinstance(r, Num):
        return {"num": r.value}
    if isinstance(r, Code):
        return {"code": r.value}
    if isinstance(r, Text):
        return {"text": r.value}
    raise ValueError(f"cannot serialise {r!r}")


def snapshot_sha(snap: dict) -> str:
    return hashlib.sha256(json.dumps(snap, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _tags(spec: dict, kind: str, unsat: str | None, plan: str, extractor_calls: int, strict: Sequence[str]) -> tuple[str, ...]:
    tags = {"family:broad", f"broad_kind:{kind}", f"world:{spec['name']}"}
    if unsat:
        tags.add("insufficient:missing_tool" if unsat == "missing_tool" else "insufficient:data")
    if extractor_calls:
        tags.add("extraction")
    try:
        tree = ast.parse(plan)
        if any(isinstance(n, ast.For) for n in ast.walk(tree)):
            tags.add("loop")
        if any(isinstance(n, ast.If) for n in ast.walk(tree)):
            tags.add("branch")
    except SyntaxError:
        pass
    if strict:
        tags.add("strict_tools")
        tags |= {f"strict:{c}" for c in strict}
    return tuple(sorted(tags))


def task_id_of(spec: dict, seed: int, request: str, plan: str = "") -> str:
    h = hashlib.sha256(f"{digest(spec)}\n{seed}\n{request}\n{plan}".encode()).hexdigest()[:10]
    return f"broad:{spec['name']}:{seed}:{h}"


def candidate_task(spec: dict, seed: int, request: str, hide_tools: Sequence[str] = ()) -> Task:
    """An unverified task (no gold plan) for `prompts.planner_messages` / `native_messages`."""
    c = compile_spec(spec, seed, hide_tools)
    return Task(task_id=task_id_of(spec, seed, request), split="train", kind="normal", request=request,
                tool_specs=c.tool_specs, record_specs=c.record_specs, gold_plan="", min_tool_calls=0,
                new_world=c.factory(), tags=("family:broad", f"world:{spec['name']}"))


class _Counting:
    def __init__(self, inner: Any):
        self.inner, self.calls = inner, 0

    def __call__(self, query: str, output_schema: type) -> Any:
        self.calls += 1
        return self.inner(query, output_schema)


def task_from_record(rec: dict, *, check_hash: bool = True) -> Task:
    from halo_planner.runtime import run_plan

    if rec.get("format") != RECORD_FORMAT:
        raise ValueError(f"not a {RECORD_FORMAT} record")
    spec, seed, plan = rec["spec"], int(rec["seed"]), rec["plan"]
    unsat = rec.get("unsatisfiable")
    c = compile_spec(spec, seed, rec.get("hide_tools") or ())
    world = c.factory()()
    ext = _Counting(OracleExtractor(world))
    run = run_plan(plan, world, c.tool_specs, ext)
    if not run.ok:
        raise ValueError(f"gold plan no longer runs: {run.error}")
    expected = world.snapshot()
    if check_hash and rec.get("expected_sha256") and snapshot_sha(expected) != rec["expected_sha256"]:
        raise ValueError("gold final state differs from the verified one (engine or spec changed)")
    reqs: dict[tuple[str, str], dict[str, tuple[Req, ...]]] = {}
    for t in rec.get("text_reqs") or []:
        reqs.setdefault((t["table"], t["id"]), {})[t["field"]] = tuple(req_of(x) for x in t["reqs"])
    kind = "insufficient" if unsat else "normal"
    gspec = GradingSpec(kind=kind, expected_ops=(), answers=tuple(req_of(x) for x in rec.get("answers") or []),
                        forbidden=tuple(req_of(x) for x in rec.get("forbidden") or []),
                        answer_max_chars=int(rec.get("answer_max_chars") or 1500))
    gspec._expected = (expected, reqs)
    factory = c.factory(gspec)
    factory.broad_record = rec  # type: ignore[attr-defined]
    return Task(task_id=task_id_of(spec, seed, rec["request"], plan), split="train", kind=kind,
                request=rec["request"], tool_specs=c.tool_specs, record_specs=c.record_specs, gold_plan=plan,
                min_tool_calls=len(run.tool_calls), new_world=factory,
                tags=_tags(spec, rec.get("kind", ""), unsat, plan, ext.calls, c.strict))


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: not JSON: {e}") from e
    return out


def load_tasks(path: str | Path, *, strict: bool = True) -> list[Task]:
    """Tasks from a verified.jsonl file. `strict=False` skips records that no longer rebuild."""
    tasks = []
    for i, rec in enumerate(read_jsonl(path), 1):
        try:
            tasks.append(task_from_record(rec))
        except Exception as e:  # noqa: BLE001
            if strict:
                raise ValueError(f"{path}:{i}: {e}") from e
    return tasks
