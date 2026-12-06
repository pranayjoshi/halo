"""Broad worlds: a train-only data source of many small tool worlds described by WorldSpecs.

See docs/BROAD.md. Public interface:
    validate(spec) -> list[str]
    build(spec, seed, hide_tools=()) -> (World, tool_specs)
    candidate_task(spec, seed, request, hide_tools=()) -> Task
    verify(spec, seed, request, plans, *, kind, unsatisfiable=None, hide_tools=(), min_distinct=2) -> Verdict
    load_tasks(path) -> list[Task]
    grade(task, outcome) -> Grade            (halo_planner.gen.grade, which grades broad tasks unchanged)
    spec_messages(api_summary), fix_spec_messages(spec, problems), request_messages(spec, seed, n),
    plan_messages(spec, seed, request, hide_tools), parse_json_reply, parse_requests, extract_reply_plan
"""

from halo_planner.broad.engine import build, compile_spec
from halo_planner.broad.spec import validate
from halo_planner.broad.tasks import candidate_task, load_tasks, task_from_record
from halo_planner.broad.teacher import (
    extract_reply_plan,
    fix_spec_messages,
    parse_json_reply,
    parse_requests,
    plan_messages,
    request_messages,
    spec_messages,
)
from halo_planner.broad.verify import KINDS, Verdict, verify, verify_candidate
from halo_planner.gen import grade

__all__ = [
    "KINDS",
    "Verdict",
    "build",
    "candidate_task",
    "compile_spec",
    "extract_reply_plan",
    "fix_spec_messages",
    "grade",
    "load_tasks",
    "parse_json_reply",
    "parse_requests",
    "plan_messages",
    "request_messages",
    "spec_messages",
    "task_from_record",
    "validate",
    "verify",
    "verify_candidate",
]
