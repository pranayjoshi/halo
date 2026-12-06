"""Which runtime modes a row's plans are built and verified in.

Rows in CaMeL's prompt layout are run the way CaMeL's pipeline runs on AgentDojo (docs/DIALECT.md,
"Upstream modes"): error messages hidden as upstream hides them, arguments checked as AgentDojo's
runtime checks them, the planner's tools that CaMeL trusts (the current date, the user's profile)
labelled trusted. Rows in our own layout keep the runtime's defaults. Whatever else a task needs
(`datetime_mode`) comes from the generator's `run_modes(task)` when it exists.

`redaction="upstream"` can show untrusted text, so these modes are for building training rows only.
"""

from __future__ import annotations

from typing import Any

from halo_planner.contract import Task

TRUSTED_CANONICALS = ("sys.today", "sys.me")  # the current-date and profile tools


def task_modes(task: Task) -> dict[str, Any]:
    """What the generator says the task needs (e.g. `datetime_mode`), or nothing if it says nothing yet."""
    import halo_planner.gen as gen

    fn = getattr(gen, "run_modes", None)
    return dict(fn(task)) if fn is not None else {}


def run_kwargs(task: Task, layout: str) -> dict[str, Any]:
    """The `run_plan` keywords for a row of `task` in `layout` ("own" or "camel")."""
    kw = task_modes(task)
    if layout == "camel":
        trusted = [s.name for s in task.tool_specs if s.canonical in TRUSTED_CANONICALS]
        kw.update(redaction="upstream", validate_args="upstream", upstream_trusted_outputs=trusted)
    return kw


def modes_record(kw: dict[str, Any]) -> dict[str, Any]:
    """The modes as meta-file data (what `session_modes` reports for a session started with `kw`)."""
    return {
        "redaction": kw.get("redaction") or "provenance",
        "validate_args": kw.get("validate_args") or "native",
        "datetime_mode": bool(kw.get("datetime_mode") or False),
        "upstream_trusted_outputs": sorted(kw.get("upstream_trusted_outputs") or []),
    }


def is_datetime_world(task: Task) -> bool:
    """Is `task` one of the generator's datetime-typed worlds (its gold plan uses `date(...)`, `timedelta`...)?

    Such a task is shown only in CaMeL's prompt layout, which can list the datetime classes; our own
    prompt says there is no datetime.
    """
    return bool(task_modes(task).get("datetime_mode")) or "datetime_world" in task.tags
