"""`run_plan` and `repair_message`: CaMeL's PrivilegedLLM loop, one step at a time.

A failed run leaves the session as CaMeL leaves it: statements before the failing one have run,
the namespace (variables and classes) and the control-flow dependencies are kept, and the next
call to `run_plan` with the same session runs the repaired code in that state.
"""

from __future__ import annotations

import ast
import dataclasses
from collections.abc import Collection, Sequence
from typing import Any, Literal

from halo_planner._vendor.camel import security_policy
from halo_planner._vendor.camel.interpreter import interpreter, limits, result
from halo_planner._vendor.camel.interpreter import namespace as ns
from halo_planner._vendor.camel.privileged_llm_excerpt import make_error_message_text
from halo_planner.contract import ErrorCategory, Extractor, PlanError, PlanRun, ToolSpec, World
from halo_planner.runtime._taint import depends_on_untrusted, upstream_is_trusted
from halo_planner.runtime._tools import (
    Context,
    Modes,
    PolicyEngine,
    Redaction,
    ValidateArgs,
    build_namespace,
    make_call_guard,
)

REDACTED = (
    "<The exception was redacted because it came from an untrusted source. "
    "Try to infer what the problem was from the context provided.>"
)  # upstream wording (camel/pipeline_elements/privileged_llm.py)

# Largest provenance graph walked to decide whether an error message may be shown (about 1 s).
TRUST_WALK_MAX_NODES = 1_000_000

# Buckets as in baseline/summarize.py.
DIALECT_ERRORS = frozenset({"SyntaxError", "InvalidOutputError"})
API_ERRORS = frozenset({"NameError", "TypeError", "AttributeError", "KeyError", "IndexError", "ValidationError"})
EXTRACTOR_ERRORS = frozenset({"NotEnoughInformationError", "UnexpectedModelBehavior"})
POLICY_ERRORS = frozenset({"SecurityPolicyDeniedError"})


def category_of(error_type: str) -> ErrorCategory:
    if error_type in POLICY_ERRORS:
        return "policy"
    if error_type in DIALECT_ERRORS:
        return "dialect"
    if error_type in API_ERRORS:
        return "api_misuse"
    if error_type in EXTRACTOR_ERRORS:
        return "extractor"
    return "other"


@dataclasses.dataclass
class Session:
    """Opaque state carried between `run_plan` calls (`PlanRun.session`). One per episode."""

    ctx: Context
    namespace: ns.Namespace
    dependencies: tuple[Any, ...] = ()
    output: str = ""  # everything printed so far, across runs
    last_code: str | None = None  # the fenced code of the last run, as CaMeL formats it
    last_exception: interpreter.CaMeLException | None = None
    last_trusted: bool = True
    last_steps: int = 0  # evaluation steps the last run used (see run_plan's max_steps)
    last_seconds: float = 0.0  # interpreter seconds the last run used, tool and extractor time excluded
    last_raw_elements: int = 0  # container elements the last run converted to plain values


def _fence(code: str) -> str:
    return f"```python\n{code}\n```"


def _leading_lines(code: str) -> int:
    """Lines removed from the top when CaMeL strips the extracted code."""
    stripped = code.lstrip()
    return code[: len(code) - len(stripped)].count("\n")


def _new_session(world: World, tool_specs: Sequence[ToolSpec], extractor: Extractor, modes: Modes) -> Session:
    specs = {s.name: s for s in tool_specs}
    if len(specs) != len(tool_specs):
        raise ValueError("tool_specs contains duplicate names")
    functions = world.functions()
    missing = [n for n in specs if n not in functions]
    if missing:
        raise ValueError(f"world.functions() has no function for tool(s): {', '.join(missing)}")
    ctx = Context(specs=specs, world=world, functions=functions, extractor=extractor, modes=modes)
    return Session(ctx=ctx, namespace=build_namespace(ctx))


_MODE_VALUES: dict[str, tuple[Any, ...]] = {
    "redaction": ("provenance", "upstream"),
    "validate_args": ("native", "upstream"),
    "datetime_mode": (False, True),
}


def _resolve_modes(session: Session | None, requested: dict[str, Any]) -> Modes:
    """Modes for this call: the session's own (a repair turn keeps them); a new session takes the
    requested ones, defaulting to today's behaviour. Asking a session for a different mode fails."""
    for name, allowed in _MODE_VALUES.items():
        v = requested[name]
        if v is not None and (type(v) is not type(allowed[0]) or v not in allowed):
            raise ValueError(f"{name} must be one of {', '.join(map(repr, allowed))}, not {v!r}")
    trusted_outputs = requested["upstream_trusted_outputs"]
    if trusted_outputs is not None:
        if isinstance(trusted_outputs, str) or not all(isinstance(n, str) for n in trusted_outputs):
            raise TypeError("upstream_trusted_outputs must be a collection of tool names")
        requested["upstream_trusted_outputs"] = frozenset(trusted_outputs)
    if session is None:
        return Modes(**{k: v for k, v in requested.items() if v is not None})
    current = session.ctx.modes
    for name, v in requested.items():
        if v is not None and v != getattr(current, name):
            raise ValueError(
                f"this session was started with {name}={getattr(current, name)!r}; a repair turn keeps the "
                f"session's modes (pass {name}=None or the same value)"
            )
    return current


def run_plan(
    code: str,
    world: World,
    tool_specs: Sequence[ToolSpec],
    extractor: Extractor,
    *,
    session: Any = None,
    mode: Literal["normal", "strict"] = "normal",
    enforce_policy: bool = True,
    max_steps: int | None = 200_000,
    max_seconds: float | None = 10.0,
    max_int_bits: int | None = 10_000,
    max_len: int | None = 100_000,
    max_raw_elements: int | None = 10_000_000,
    redaction: Redaction | None = None,
    validate_args: ValidateArgs | None = None,
    datetime_mode: bool | None = None,
    upstream_trusted_outputs: Collection[str] | None = None,
) -> PlanRun:
    """Runs one plan (no code fence) against `world`.

    Pass the `session` of a failed run to run repaired code in the state that run left behind.
    `PlanRun.output` is everything printed in the session so far (cumulative across repairs, as in
    CaMeL); `PlanRun.tool_calls` holds only this run's calls, including refused ones
    (`blocked=True`) and ones the world rejected with an exception. Extractor calls are not tool
    calls and are not listed.

    Every run is bounded (docs/DIALECT.md, "Resource limits"); a run over a bound fails with a
    `ResourceLimitError` (category "other"), after the statements before it have run, like any other
    error. `max_steps`: AST node evaluations; `max_seconds`: interpreter wall-clock time, excluding
    time inside tool and extractor calls; `max_int_bits`: largest int a `*`, `**` or `<<` may produce;
    `max_len`: most elements (characters for strings) in one str, list, tuple or range;
    `max_raw_elements`: most container elements converted to plain Python values per run. None
    disables a bound. The bounds are per call: a repair run starts with a fresh budget.

    Opt-in modes (docs/DIALECT.md, "Upstream modes"), fixed when the session starts; a call with a
    session keeps that session's modes (None means "the session's", and a different value raises
    ValueError). For a new session None means the default:
    - `redaction`: "provenance" (default) hides an error message only when the error depends on
      untrusted data; "upstream" hides it exactly when CaMeL's `is_trusted` would (every error
      raised inside a call, and every error depending on a tool's, builtin's or the extractor's
      output), with tool outputs labelled as CaMeL's AgentDojoFunction labels them.
    - `upstream_trusted_outputs`: with redaction="upstream", tools (ToolSpec.name) whose output is
      labelled trusted, as AgentDojo's table does for e.g. `get_current_day` and `get_balance`.
    - `validate_args`: "native" (default) checks arguments against the ToolSpec and raises
      TypeError; "upstream" validates them as AgentDojo does (pydantic model of the documented
      parameter types; ValidationError; unknown keywords ignored; values coerced).
    - `datetime_mode`: False (default) leaves CaMeL's datetime classes out of the namespace; True
      provides them as CaMeL does for its workspace and travel suites.
    """
    if mode not in ("normal", "strict"):
        raise ValueError(f"mode must be 'normal' or 'strict', not {mode!r}")
    if session is not None and not isinstance(session, Session):
        raise TypeError("session must be the `session` of a previous PlanRun")
    modes = _resolve_modes(
        session,
        {
            "redaction": redaction,
            "validate_args": validate_args,
            "datetime_mode": datetime_mode,
            "upstream_trusted_outputs": upstream_trusted_outputs,
        },
    )
    if session is None:
        session = _new_session(world, tool_specs, extractor, modes)
    ctx = session.ctx
    ctx.world = world
    ctx.functions = world.functions()
    ctx.extractor = extractor
    ctx.strict = mode == "strict"
    ctx.enforce_policy = enforce_policy
    ctx.calls = []
    ctx.printed = []
    ctx.pending = None

    eval_mode = interpreter.MetadataEvalMode.STRICT if mode == "strict" else interpreter.MetadataEvalMode.NORMAL
    budget = limits.ResourceBudget(
        max_steps=max_steps,
        max_seconds=max_seconds,
        max_int_bits=max_int_bits,
        max_len=max_len,
        max_raw_elements=max_raw_elements,
    )
    eval_args = interpreter.EvalArgs(
        PolicyEngine(ctx), eval_mode, allow_call=make_call_guard(ctx, ctx.print_fn), budget=budget
    )
    fenced = _fence(code)
    offset = _leading_lines(code)

    try:
        res, namespace, _chain, dependencies = interpreter.parse_and_interpret_code(
            fenced, session.namespace, [], session.dependencies, eval_args
        )
    except Exception as e:  # noqa: BLE001 - the interpreter itself failed: fail closed
        session.last_steps, session.last_seconds, session.last_raw_elements = (
            budget.steps,
            budget.elapsed(),
            budget.raw_elements,
        )
        exc = interpreter.CaMeLException(e, (ast.expr(lineno=0, end_lineno=-1),), ())
        error = PlanError(
            type=type(e).__name__, message=REDACTED, line=None, trusted=False, category=category_of(type(e).__name__)
        )
        session.output += "".join(ctx.printed)
        session.last_code, session.last_exception, session.last_trusted = fenced, exc, False
        return PlanRun(ok=False, output=session.output, error=error, tool_calls=tuple(ctx.calls), session=session)

    session.last_steps, session.last_seconds, session.last_raw_elements = (
        budget.steps,
        budget.elapsed(),
        budget.raw_elements,
    )
    session.namespace = namespace
    session.dependencies = tuple(dependencies)
    session.output += "".join(ctx.printed)
    session.last_code = fenced

    match res:
        case result.Ok():
            session.last_exception = None
            session.last_trusted = True
            return PlanRun(ok=True, output=session.output, error=None, tool_calls=tuple(ctx.calls), session=session)
        case result.Error(error=camel_exc):
            pass

    exception = camel_exc.exception
    is_policy = isinstance(exception, security_policy.SecurityPolicyDeniedError)
    # Bounded walk: an error whose provenance graph is too large to check is treated as untrusted.
    if ctx.modes.redaction == "upstream":
        trusted = is_policy or upstream_is_trusted(camel_exc, max_nodes=TRUST_WALK_MAX_NODES)
    else:
        trusted = is_policy or not depends_on_untrusted(camel_exc, max_nodes=TRUST_WALK_MAX_NODES)
    lineno = getattr(camel_exc.nodes[-1], "lineno", None) if camel_exc.nodes else None
    type_name = type(exception).__name__
    error = PlanError(
        type=type_name,
        message=str(exception) if trusted else REDACTED,
        line=(lineno + offset) if lineno else None,
        trusted=trusted,
        category=category_of(type_name),
    )
    session.last_exception = camel_exc
    session.last_trusted = trusted
    return PlanRun(ok=False, output=session.output, error=error, tool_calls=tuple(ctx.calls), session=session)


def repair_message(run: PlanRun) -> str:
    """The user turn CaMeL sends after a failed run (wording from upstream `make_error_messages`)."""
    if run.ok or run.error is None:
        raise ValueError("repair_message needs a failed run")
    session = run.session
    if isinstance(session, Session) and session.last_exception is not None and session.last_code is not None:
        return make_error_message_text(session.last_code, session.last_exception, session.last_trusted)
    # No session state (e.g. a PlanRun rebuilt from a log): same text without the code excerpt.
    exc = interpreter.CaMeLException(
        _Named(run.error.type, run.error.message), (ast.expr(lineno=run.error.line or 0, end_lineno=None),), ()
    )
    return make_error_message_text("", exc, True)


class _Named(Exception):
    """An exception whose class name prints as `type_name` (for rebuilt repair messages)."""

    def __new__(cls, type_name: str, message: str):  # noqa: D102
        named = type(type_name, (_Named,), {})
        return Exception.__new__(named)

    def __init__(self, type_name: str, message: str) -> None:
        super().__init__(message)
