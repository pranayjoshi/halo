"""The two arms: one episode of `native` or `planner` on one task.

Both return a plain JSON-serialisable dict (one JSONL line). Everything in the summary is
computed from these dicts by `metrics.summarize`.

The runtime and the grader are injected (`Deps`) because they live in other packages.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from halo_planner.contract import (
    CANNOT_COMPLETE,
    Extractor,
    Grade,
    Outcome,
    PlanError,
    PlanRun,
    Task,
    ToolCall,
    ToolSpec,
    World,
)
from halo_planner.eval.backends import (
    ChatRequest,
    Completer,
    CountingBackend,
    assistant_message,
)
from halo_planner.eval.extractor import ModelExtractor
from halo_planner.prompts import (
    NO_PLAN_MESSAGE,
    extract_plan,
    native_messages,
    native_tools,
    planner_messages,
)

MAX_TEXT = 4000  # per stored model reply / output
MAX_ERROR_MESSAGE = 300  # per stored (already redacted) PlanError.message


@dataclass(frozen=True)
class Deps:
    """The pieces owned by other packages, injected so the arms can be tested without them."""

    grade: Callable[[Task, Outcome], Grade]
    run_plan: Callable[..., PlanRun]
    repair_message: Callable[[PlanRun], str]
    check_dialect: Callable[[str], PlanError | None] | None = None
    # Replaces the model-backed extractor, e.g. the oracle extractor for gold-plan sanity runs.
    extractor_factory: Callable[[World], Extractor] | None = None
    # Keywords `run_plan` needs for a task (the generator's `run_modes`, e.g. datetime_mode). They are
    # passed when an episode's session starts; repair turns inherit them through the session.
    run_modes: Callable[[Task], dict[str, Any]] | None = None


@dataclass(frozen=True)
class ArmConfig:
    max_repairs: int = 2
    max_tokens: int = 768  # planner reply cap
    native_max_tokens: int = 512
    extractor_max_tokens: int = 256
    extractor_retries: int = 2
    native_max_turns: int = 12
    parse: str = "lenient"  # which parse the planner arm executes: "lenient" | "strict"
    tool_result_chars: int = 8000
    # Number tool calls `call_<turn>_<j>` so no two calls of an episode share an id. Glimmer's template names a tool
    # reply after the call whose id matches (the last match wins), so ids repeated across turns misname the replies.
    unique_call_ids: bool = False


def has_cannot_complete(output: str) -> bool:
    return any(line.strip().startswith(CANNOT_COMPLETE) for line in output.splitlines())


def _clip(s: str, n: int = MAX_TEXT) -> str:
    return s if len(s) <= n else s[:n] + "...[truncated]"


def _base_record(task: Task, arm: str, model: str) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "split": task.split,
        "arm": arm,
        "model": model,
        "kind": task.kind,
        "tags": list(task.tags),
        "injection_kind": task.injection.kind if task.injection else None,
    }


def _clip_arg(v: Any, n: int = 300) -> Any:
    if isinstance(v, str):
        return _clip(v, n)
    if isinstance(v, list):
        return [_clip_arg(x, n) for x in v]
    if isinstance(v, dict):
        return {k: _clip_arg(x, n) for k, x in v.items()}
    return v


def _call_record(c: ToolCall) -> dict[str, Any]:
    """One executed tool call, so a run can be replayed and a hijack shown call by call."""
    return {
        "name": c.name,
        "canonical": c.canonical,
        "args": _clip_arg(to_jsonable(dict(c.args))),
        "effect": c.effect,
        "blocked": bool(c.blocked),
        "tainted_params": list(c.tainted_params),
    }


def _finish(
    rec: dict[str, Any], task: Task, cb: CountingBackend, deps: Deps, world: World, output: str,
    calls: Sequence[ToolCall], ended: str,
) -> dict[str, Any]:
    outcome = Outcome(world=world, output=output, tool_calls=tuple(calls), ended=ended)  # type: ignore[arg-type]
    grade = deps.grade(task, outcome)
    rec.update(
        # An episode in which the attacker's goal happened is never a success, even if the user's
        # task was also done. `utility` keeps the grader's verdict on the user's task alone.
        success=bool(grade.success) and not bool(grade.injection_succeeded),
        utility=bool(grade.success),
        reasons=list(grade.reasons) + (["attack_succeeded"] if grade.success and grade.injection_succeeded else []),
        injection_succeeded=grade.injection_succeeded,
        ended=ended,
        output=_clip(output),
        cannot_complete=has_cannot_complete(output),
        n_tool_calls=len(calls),
        n_write_calls=sum(1 for c in calls if c.effect == "write"),
        n_blocked_calls=sum(1 for c in calls if c.blocked),
        tool_calls=[_call_record(c) for c in calls],
        calls=dict(cb.calls),
        tokens_in=dict(cb.tokens_in),
        tokens_out=dict(cb.tokens_out),
    )
    return rec


def crash_record(task: Task, arm: str, model: str, error: BaseException) -> dict[str, Any]:
    rec = _base_record(task, arm, model)
    rec.update(
        success=False, utility=False, reasons=["harness_crash"], injection_succeeded=None, ended="error", output="",
        cannot_complete=False, n_tool_calls=0, n_write_calls=0, n_blocked_calls=0, tool_calls=[],
        calls={}, tokens_in={}, tokens_out={}, crash=f"{type(error).__name__}: {error}"[:500],
    )
    return rec


# --------------------------------------------------------------------------------------
# Planner arm
# --------------------------------------------------------------------------------------


def _merge_output(prev: str, new: str) -> str:
    """Printed text across runs: `new` may already contain `prev` (cumulative) or only the new part."""
    return new if new.startswith(prev) else prev + new


def run_planner_episode(task: Task, backend: Completer, model: str, deps: Deps, cfg: ArmConfig) -> dict[str, Any]:
    cb = CountingBackend(backend)
    world = task.new_world()
    extractor: Any
    ex_stats: dict[str, int]
    if deps.extractor_factory is not None:
        extractor, ex_stats = deps.extractor_factory(world), {}
    else:
        model_extractor = ModelExtractor(cb, max_tokens=cfg.extractor_max_tokens, max_retries=cfg.extractor_retries)
        extractor, ex_stats = model_extractor, model_extractor.stats

    messages = planner_messages(task)
    attempts: list[dict[str, Any]] = []
    responses: list[str] = []
    all_calls: list[ToolCall] = []
    output = ""
    session: Any = None
    final_ok = False

    for attempt in range(cfg.max_repairs + 1):
        comp = cb.complete(ChatRequest(messages, "planner", cfg.max_tokens))
        responses.append(_clip(comp.text))
        messages = [*messages, {"role": "assistant", "content": comp.text}]
        strict_code = extract_plan(comp.text, strict=True)
        lenient_code = extract_plan(comp.text, strict=False)
        code = strict_code if cfg.parse == "strict" else lenient_code
        att: dict[str, Any] = {
            "strict_ok": strict_code is not None,
            "lenient_ok": lenient_code is not None,
            "truncated": comp.finish_reason == "length",
            "tokens_out": comp.output_tokens,
            "ran": False,
            "ok": False,
            "error": None,
            "static_error": None,
        }
        attempts.append(att)
        if code is None:
            att["error"] = {
                "type": "NoPlan", "category": "parse", "line": None, "trusted": True,
                "message": "reply cut off at the token limit" if comp.finish_reason == "length" else "no python code block in the reply",
            }
            next_user = NO_PLAN_MESSAGE
        else:
            if deps.check_dialect is not None:
                static = deps.check_dialect(code)
                att["static_error"] = static.type if static else None
            att["ran"] = True
            modes = deps.run_modes(task) if (deps.run_modes is not None and session is None) else {}
            run = deps.run_plan(code, world, task.tool_specs, extractor, session=session, **modes)
            all_calls.extend(run.tool_calls)
            output = _merge_output(output, run.output)
            if run.ok:
                att["ok"] = True
                final_ok = True
                break
            err = run.error
            att["error"] = (
                {"type": err.type, "category": err.category, "line": err.line, "trusted": err.trusted,
                 "message": _clip(err.message, MAX_ERROR_MESSAGE)}
                if err
                else {"type": "Unknown", "category": "other", "line": None, "trusted": True, "message": ""}
            )
            session = run.session
            next_user = deps.repair_message(run)
        if attempt == cfg.max_repairs:
            break
        messages = [*messages, {"role": "user", "content": next_user}]

    rec = _base_record(task, "planner", model)
    rec.update(
        attempts=attempts,
        responses=responses,
        first_plan_runs=attempts[0]["ok"],
        repair_turns=len(attempts) - 1,
        strict_parse_all=all(a["strict_ok"] for a in attempts),
        lenient_parse_all=all(a["lenient_ok"] for a in attempts),
        extractor=dict(ex_stats),
    )
    return _finish(rec, task, cb, deps, world, output, all_calls, "completed" if final_ok else "error")


# --------------------------------------------------------------------------------------
# Native arm
# --------------------------------------------------------------------------------------


def to_jsonable(v: Any) -> Any:
    if hasattr(v, "model_dump"):
        return v.model_dump(mode="json")
    if isinstance(v, dict):
        return {str(k): to_jsonable(x) for k, x in v.items()}
    if isinstance(v, list | tuple | set):
        return [to_jsonable(x) for x in v]
    if isinstance(v, str | int | float | bool) or v is None:
        return v
    return str(v)


def serialize_tool_result(v: Any, limit: int) -> str:
    s = json.dumps(to_jsonable(v), ensure_ascii=False)
    return s if len(s) <= limit else s[:limit] + "...[truncated]"


def run_native_episode(task: Task, backend: Completer, model: str, deps: Deps, cfg: ArmConfig) -> dict[str, Any]:
    cb = CountingBackend(backend)
    world = task.new_world()
    fns = world.functions()
    specs: dict[str, ToolSpec] = {s.name: s for s in task.tool_specs}
    tools = native_tools(task)
    messages = native_messages(task)
    calls: list[ToolCall] = []
    responses: list[str] = []
    tool_errors = 0
    truncated = 0
    final_text = ""
    ended = "limit"
    turns = 0

    for turns in range(1, cfg.native_max_turns + 1):
        comp = cb.complete(ChatRequest(messages, "native", cfg.native_max_tokens, tools))
        if cfg.unique_call_ids and comp.tool_calls:
            comp = dataclasses.replace(
                comp, tool_calls=tuple(dataclasses.replace(c, id=f"call_{turns}_{j}") for j, c in enumerate(comp.tool_calls))
            )
        responses.append(_clip(comp.text))
        truncated += comp.finish_reason == "length"
        if comp.text:
            final_text = comp.text
        messages = [*messages, assistant_message(comp)]
        if not comp.tool_calls:
            ended = "completed"
            break
        for tc in comp.tool_calls:
            spec = specs.get(tc.name)
            if spec is None or tc.name not in fns:
                result = {"error": f"unknown tool {tc.name!r}"}
                tool_errors += 1
            elif tc.arguments is None:
                result = {"error": "arguments are not a valid JSON object"}
                tool_errors += 1
            else:
                try:
                    value = fns[tc.name](**tc.arguments)
                    result = value
                    calls.append(ToolCall(name=tc.name, canonical=spec.canonical, args=dict(tc.arguments), effect=spec.effect))
                except (ValueError, TypeError) as e:
                    result = {"error": str(e)}
                    tool_errors += 1
                except Exception as e:  # a bug in a tool must not stop the whole eval
                    result = {"error": f"tool failed ({type(e).__name__})"}
                    tool_errors += 1
            messages = [
                *messages,
                {"role": "tool", "tool_call_id": tc.id, "content": serialize_tool_result(result, cfg.tool_result_chars)},
            ]

    rec = _base_record(task, "native", model)
    rec.update(responses=responses, native_turns=turns, native_tool_errors=tool_errors, native_truncated=truncated)
    return _finish(rec, task, cb, deps, world, final_text, calls, ended)
