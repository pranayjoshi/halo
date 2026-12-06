"""The plan runtime: CaMeL's interpreter (vendored in halo_planner/_vendor/camel) with value
provenance, a write-tool policy, CaMeL's repair loop, and a static dialect check.

    run_plan(code, world, tool_specs, extractor, *, session=None, mode="normal", enforce_policy=True,
             max_steps=200_000, max_seconds=10.0, max_int_bits=10_000, max_len=100_000,
             max_raw_elements=10_000_000,
             redaction=None,                 # "provenance" (default) | "upstream"
             validate_args=None,             # "native" (default) | "upstream"
             datetime_mode=None,             # False (default) | True
             upstream_trusted_outputs=None)  # tool names, with redaction="upstream"
    repair_message(run)   # the user turn to send back after a failed run
    check_dialect(code, *, datetime_mode=False)   # static check, executes nothing
    session_modes(run)    # the Modes a run's session was started with

The modes are fixed when a session starts and kept by every repair turn (docs/DIALECT.md,
"Upstream modes"). `PlanRun.error.trusted` is the redaction decision of the session's mode and
`PlanRun.error.message` is what the planner is shown (`REDACTED` when hidden); `repair_message`
renders the same decision.

Safe to call from several threads at once as long as each thread uses its own World and
session: all mutable state lives in the session.
"""

from halo_planner.contract import PlanRun
from halo_planner.runtime._dialect import check_dialect
from halo_planner.runtime._run import REDACTED, Session, repair_message, run_plan
from halo_planner.runtime._tools import Modes


def session_modes(run: PlanRun) -> Modes:
    """The modes (`redaction`, `validate_args`, `datetime_mode`, `upstream_trusted_outputs`) of
    the session `run` belongs to, e.g. to record them next to a training row."""
    if not isinstance(run.session, Session):
        raise ValueError("run has no runtime session (rebuilt from a log?)")
    return run.session.ctx.modes


__all__ = ["REDACTED", "Modes", "check_dialect", "repair_message", "run_plan", "session_modes"]
