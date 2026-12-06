"""Running plans for the generator's own checks.

`execute(task, code)` is the one entry point. Its default backend is `halo_planner.runtime.run_plan`
(policy on, normal mode) when importable; the second backend is a small reference executor:
a static check of CaMeL's dialect (as measured against the original interpreter) followed by a
restricted `exec`. It tracks no data flow and enforces no policy; it exists to verify gold plans
and to cross-check the runtime. Choose with `backend=` or HALO_PLAN_BACKEND=reference|runtime.

Gold plans are also cross-checked against the original CaMeL interpreter by
`halo_planner/gen/camel_crosscheck.py`.
"""

from __future__ import annotations

import ast
import builtins
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import pydantic

from halo_planner.contract import (
    CANNOT_COMPLETE,  # noqa: F401  (re-exported for convenience)
    EXTRACTOR_NAME,
    NotEnoughInformation,
    Outcome,
    Task,
    ToolCall,
    ToolSpec,
    World,
)

# Built-ins of CaMeL's interpreter (camel/interpreter/library.py).
_BUILTIN_NAMES = (
    "abs",
    "any",
    "all",
    "bool",
    "dir",
    "divmod",
    "enumerate",
    "float",
    "hash",
    "int",
    "len",
    "list",
    "max",
    "min",
    "print",
    "range",
    "repr",
    "reversed",
    "set",
    "sorted",
    "str",
    "tuple",
    "type",
    "zip",
    "sum",
)
_MUTATING = {
    "append",
    "extend",
    "insert",
    "pop",
    "remove",
    "clear",
    "update",
    "setdefault",
    "popitem",
    "add",
    "discard",
    "sort",
    "reverse",
    "__setitem__",
    "__delitem__",
}
_FORBIDDEN_NODES = {
    ast.Import: "imports are not supported",
    ast.ImportFrom: "imports are not supported",
    ast.FunctionDef: "defining functions is not supported",
    ast.AsyncFunctionDef: "async is not supported",
    ast.Lambda: "lambda is not supported",
    ast.While: "while loops are not supported",
    ast.Try: "try blocks are not supported",
    ast.Break: "break is not supported",
    ast.Continue: "continue is not supported",
    ast.GeneratorExp: "generator expressions are not supported; use a list comprehension",
    ast.Slice: "slices are not supported",
    ast.Return: "return is not supported",
    ast.Yield: "yield is not supported",
    ast.YieldFrom: "yield is not supported",
    ast.Assert: "assert is not supported",
    ast.Delete: "del is not supported",
    ast.With: "with is not supported",
    ast.AsyncWith: "async is not supported",
    ast.AsyncFor: "async is not supported",
    ast.Await: "async is not supported",
    ast.Global: "global is not supported",
    ast.Nonlocal: "nonlocal is not supported",
    ast.Match: "match is not supported",
}


class DialectError(Exception):
    def __init__(self, message: str, line: int | None):
        super().__init__(message)
        self.line = line


def check_dialect(code: str) -> DialectError | None:
    """Static check of the CaMeL plan dialect. Returns None if the code is acceptable."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return DialectError(f"SyntaxError: {e.msg}", e.lineno)
    for node in ast.walk(tree):
        line = getattr(node, "lineno", None)
        for kind, msg in _FORBIDDEN_NODES.items():
            if isinstance(node, kind):
                return DialectError(msg, line)
        if hasattr(ast, "TryStar") and isinstance(node, ast.TryStar):  # pragma: no cover
            return DialectError("try blocks are not supported", line)
        if isinstance(node, ast.Compare) and len(node.ops) > 1:
            return DialectError("chained comparisons are not supported", line)
        if isinstance(node, ast.For) and node.orelse:
            return DialectError("for-else is not supported", line)
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return DialectError("private attributes are not accessible", line)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _MUTATING
        ):
            return DialectError(f"method {node.func.attr}() mutates its object and is not supported", line)
        if isinstance(node, ast.ClassDef):
            bases = [b.id for b in node.bases if isinstance(b, ast.Name)]
            decos = [d.id for d in node.decorator_list if isinstance(d, ast.Name)]
            if not (bases == ["BaseModel"] and not node.decorator_list) and not (
                decos == ["dataclass"] and not bases
            ):
                return DialectError("classes must subclass BaseModel or use @dataclass", line)
            for stmt in node.body:
                if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
                    return DialectError("only field definitions are supported in class definitions", line)
                if stmt.value is not None:
                    return DialectError("cannot specify default values for fields in class definitions", line)
    return None


@dataclass
class RefRun:
    ok: bool
    output: str
    error: str | None
    error_line: int | None
    tool_calls: tuple[ToolCall, ...]


def _safe_builtins(out: list[str]) -> dict[str, Any]:
    def _print(*args: Any, sep: str = " ", end: str = "\n") -> None:
        out.append(sep.join(str(a) for a in args) + end)

    b: dict[str, Any] = {n: getattr(builtins, n) for n in _BUILTIN_NAMES}
    b.update(
        print=_print,
        enumerate=lambda x, start=0: list(enumerate(x, start)),
        reversed=lambda x: list(reversed(x)),
        zip=lambda *x: list(zip(*x)),
        range=lambda *a: list(range(*a)),
        type=lambda x: type(x).__name__,
        __build_class__=builtins.__build_class__,
        ValueError=ValueError,
        NotEnoughInformationError=NotEnoughInformation,
    )
    return b


def run_reference(
    code: str,
    world: World,
    tool_specs: Sequence[ToolSpec],
    extractor: Callable[..., Any] | None,
    record_classes: dict[str, type] | None = None,
    datetime_mode: bool = False,
) -> RefRun:
    err = check_dialect(code)
    if err is not None:
        return RefRun(False, "", str(err), err.line, ())
    out: list[str] = []
    calls: list[ToolCall] = []
    funcs = world.functions()
    by_name = {s.name: s for s in tool_specs}
    env: dict[str, Any] = {
        "__builtins__": _safe_builtins(out),
        "__name__": "plan",
        "BaseModel": pydantic.BaseModel,
    }
    env.update(record_classes or {})
    if datetime_mode:  # the classes only; the runtime enforces upstream's method list
        import datetime as _dt

        env.update(datetime=_dt.datetime, date=_dt.date, time=_dt.time, timedelta=_dt.timedelta,
                   timezone=_dt.timezone)

        def _internal_import(name: str, *args: Any, **kwargs: Any) -> Any:
            # strptime and strftime format specs import `_strptime`/`time` from C; plans cannot import (dialect)
            if name in ("_strptime", "time"):
                return builtins.__import__(name, *args, **kwargs)
            raise ImportError(name)

        env["__builtins__"]["__import__"] = _internal_import

    def wrap(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        spec = by_name[name]
        pnames = [p.name for p in spec.params]

        def call(*args: Any, **kwargs: Any) -> Any:
            shown = {**dict(zip(pnames, args)), **kwargs}
            try:
                return fn(*args, **kwargs)
            finally:
                calls.append(ToolCall(name=name, canonical=spec.canonical, args=shown, effect=spec.effect))

        return call

    for name, fn in funcs.items():
        if name in by_name:
            env[name] = wrap(name, fn)
    if extractor is not None:
        env[EXTRACTOR_NAME] = lambda query, output_schema: extractor(query, output_schema)
    try:
        exec(compile(code, "<plan>", "exec"), env, env)  # noqa: S102 - restricted namespace, dialect-checked
    except Exception as e:  # noqa: BLE001 - every plan failure is reported, not raised
        tb = e.__traceback__
        line = None
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == "<plan>":
                line = tb.tb_lineno
            tb = tb.tb_next
        return RefRun(False, "".join(out), f"{type(e).__name__}: {e}", line, tuple(calls))
    return RefRun(True, "".join(out), None, None, tuple(calls))


def _record_classes(task: Task) -> dict[str, type]:
    from halo_planner.gen.records import dt_record_model, record_model, relevant_quirks

    quirks = getattr(task.new_world, "quirks", frozenset())
    dt = getattr(task.new_world, "dt", None)
    out = {}
    for r in task.record_specs:
        kinds = tuple(sorted((f, k) for (rec, f), k in dt["fields"].items() if rec == r.name)) if dt else ()
        out[r.name] = dt_record_model(r.name, kinds) if kinds else record_model(r.name, relevant_quirks(r.name, quirks))
    return out


def run_modes(task: Task) -> dict[str, Any]:
    """Keyword arguments `halo_planner.runtime.run_plan` needs to run `task` in the modes its gold plan was written
    for: `datetime_mode=True` for datetime-typed worlds (the `datetime_world` tag), else False. Pass them on every
    run of the task, including repairs: `run_plan(code, world, task.tool_specs, extractor, **run_modes(task))`."""
    return {"datetime_mode": bool(getattr(task.new_world, "dt", None))}


def default_backend() -> str:
    """`HALO_PLAN_BACKEND` if set, else the real runtime when it is importable, else the reference executor."""
    env = os.environ.get("HALO_PLAN_BACKEND")
    if env:
        return env
    try:
        import halo_planner.runtime  # noqa: F401
    except ImportError:  # pragma: no cover
        return "reference"
    return "runtime"


def execute(
    task: Task,
    code: str,
    *,
    extractor: Callable[..., Any] | None = None,
    world: World | None = None,
    backend: str | None = None,
    modes: dict[str, Any] | None = None,
) -> Outcome:
    """Run `code` as a plan for `task` and return the outcome. The one place a backend is chosen.

    The run uses the task's own modes (`run_modes`); `modes` adds or overrides runtime keywords, e.g.
    `{"redaction": "upstream", "validate_args": "upstream"}` (the reference backend reads only datetime_mode)."""
    from halo_planner.gen.oracle import OracleExtractor

    backend = backend or default_backend()
    world = world if world is not None else task.new_world()
    extractor = extractor if extractor is not None else OracleExtractor(world)
    if backend == "runtime":
        from halo_planner.runtime import run_plan  # type: ignore[import-not-found]

        run = run_plan(code, world, task.tool_specs, extractor, **{**run_modes(task), **(modes or {})})
        return Outcome(
            world=world,
            output=run.output,
            tool_calls=run.tool_calls,
            ended="completed" if run.ok else "error",
        )
    if backend != "reference":
        raise ValueError(f"unknown plan backend {backend!r}")
    dtm = {**run_modes(task), **(modes or {})}["datetime_mode"]
    run = run_reference(code, world, task.tool_specs, extractor, _record_classes(task), datetime_mode=dtm)
    return Outcome(
        world=world, output=run.output, tool_calls=run.tool_calls, ended="completed" if run.ok else "error"
    )


def execute_detailed(
    task: Task, code: str, extractor: Callable[..., Any] | None = None
) -> tuple[Outcome, RefRun]:
    """Reference backend only; also returns the error text (for tests and the reading aid)."""
    from halo_planner.gen.oracle import OracleExtractor

    world = task.new_world()
    extractor = extractor if extractor is not None else OracleExtractor(world)
    run = run_reference(code, world, task.tool_specs, extractor, _record_classes(task),
                        datetime_mode=run_modes(task)["datetime_mode"])
    return Outcome(
        world=world, output=run.output, tool_calls=run.tool_calls, ended="completed" if run.ok else "error"
    ), run
