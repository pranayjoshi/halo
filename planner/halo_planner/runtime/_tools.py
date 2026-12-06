"""Tools, the extractor and `print` as interpreter callables, plus the policy layer.

Everything here is per session: a `Context` holds the world, the extractor, the calls recorded in
the current run and the printed text. Nothing is shared between sessions, so concurrent runs with
different sessions do not interfere.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import datetime
import enum
import inspect
import typing
from collections.abc import Callable, Mapping, Sequence
from types import GenericAlias
from typing import Any

import pydantic

from halo_planner._vendor.camel import security_policy
from halo_planner._vendor.camel.capabilities import Capabilities, readers, sources
from halo_planner._vendor.camel.interpreter import library, limits, value
from halo_planner._vendor.camel.interpreter import namespace as ns
from halo_planner._vendor.camel.quarantined_llm import NotEnoughInformationError
from halo_planner.contract import EXTRACTOR_NAME, Extractor, NotEnoughInformation, ToolCall, ToolSpec, World
from halo_planner.runtime._taint import depends_on_untrusted, tool_capabilities

# CaMeL removes these from the namespace for AgentDojo suites without dates; plans here use ISO
# strings for dates (docs/BUILD.md), so they are removed for every task unless `run_plan` is
# given `datetime_mode=True` (CaMeL's workspace and travel suites keep them all).
EXCLUDED_BUILTIN_CLASSES = frozenset({"datetime", "timedelta", "date", "time", "NaiveDatetime", "timezone"})

Redaction = typing.Literal["provenance", "upstream"]
ValidateArgs = typing.Literal["native", "upstream"]


@dataclasses.dataclass(frozen=True)
class Modes:
    """The opt-in behaviours a session was started with (see `run_plan`). Fixed for the session."""

    redaction: Redaction = "provenance"
    validate_args: ValidateArgs = "native"
    datetime_mode: bool = False
    upstream_trusted_outputs: frozenset[str] = frozenset()


@dataclasses.dataclass
class Context:
    specs: dict[str, ToolSpec]
    world: World
    functions: Mapping[str, Callable[..., Any]]
    extractor: Extractor
    strict: bool = False
    enforce_policy: bool = True
    calls: list[ToolCall] = dataclasses.field(default_factory=list)
    printed: list[str] = dataclasses.field(default_factory=list)
    # (tool name, tainted params) computed by the policy engine for the call about to run
    pending: tuple[str, tuple[str, ...]] | None = None
    print_fn: Callable[..., Any] | None = None
    modes: Modes = Modes()
    # AgentDojo-style argument models, built on first use (validate_args="upstream"):
    # tool name -> (pydantic model, parameter names in schema order)
    arg_models: dict[str, tuple[type[pydantic.BaseModel], tuple[str, ...]]] = dataclasses.field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------------------------


def _denial_reason(params: Sequence[str], control: bool) -> str:
    if control:
        return "the call depends on untrusted data through the plan's control flow (strict mode)."
    names = ", ".join(f"'{p}'" for p in params)
    if len(params) == 1:
        return f"argument {names} depends on untrusted data."
    return f"arguments {names} depend on untrusted data."


class PolicyEngine(security_policy.SecurityPolicyEngine):
    """Refuses write calls whose guarded arguments depend on untrusted data.

    The interpreter calls `check_policy` right before every call. Refusing by raising (instead of
    returning `Denied`, which makes upstream raise out of the interpreter and lose the namespace)
    turns the refusal into an ordinary error result, so the namespace survives for a repair.
    """

    def __init__(self, ctx: Context) -> None:
        self.policies = []
        self.no_side_effect_tools = set()
        self._ctx = ctx

    def check_policy(self, tool_name, kwargs, dependencies):  # noqa: ANN001 - upstream signature
        ctx = self._ctx
        ctx.pending = None
        spec = ctx.specs.get(tool_name)
        if spec is None:
            return security_policy.Allowed()
        control = ctx.strict and depends_on_untrusted(*dependencies)
        tainted = tuple(k for k, v in kwargs.items() if control or depends_on_untrusted(v))
        ctx.pending = (tool_name, tainted)
        if ctx.enforce_policy and spec.effect == "write":
            bad = [p for p in spec.guarded_params if p in tainted]
            if bad:
                ctx.calls.append(
                    ToolCall(
                        name=spec.name,
                        canonical=spec.canonical,
                        args={k: v.raw for k, v in kwargs.items()},
                        effect=spec.effect,
                        tainted_params=tainted,
                        blocked=True,
                    )
                )
                raise security_policy.SecurityPolicyDeniedError(
                    f"Execution of tool '{tool_name}' denied: {_denial_reason(bad, control and not _data_tainted(kwargs, bad))}"
                )
        return security_policy.Allowed()


def _data_tainted(kwargs: Mapping[str, value.CaMeLValue], params: Sequence[str]) -> bool:
    return any(depends_on_untrusted(kwargs[p]) for p in params if p in kwargs)


# ---------------------------------------------------------------------------------------------
# Record classes
# ---------------------------------------------------------------------------------------------


def _record_class(t: type, bases: tuple) -> value.CaMeLClass:
    """A tool's record class: callable from plans and usable as a field type."""
    cls = value.CaMeLClass(t.__name__, t, Capabilities.camel(), (), {}, bases)  # type: ignore[arg-type]
    cls.allowed_in_annotations = True
    return cls


def _register_type(t: Any, variables: dict[str, value.CaMeLValue], seen: set[int]) -> None:
    """Adds BaseModel/Enum/dataclass types reachable from annotation `t` to `variables`."""
    if id(t) in seen:
        return
    seen.add(id(t))
    if isinstance(t, type) and not isinstance(t, GenericAlias):
        if issubclass(t, pydantic.BaseModel) and t is not pydantic.BaseModel:
            if t.__name__ not in variables:
                variables[t.__name__] = _record_class(t, (variables["BaseModel"],))
            for f in t.model_fields.values():
                _register_type(f.annotation, variables, seen)
        elif issubclass(t, enum.Enum) and t is not enum.Enum:
            if t.__name__ not in variables:
                variables[t.__name__] = _record_class(t, (variables["Enum"],))
        elif dataclasses.is_dataclass(t):
            if t.__name__ not in variables:
                variables[t.__name__] = _record_class(t, ())
            for f in dataclasses.fields(t):
                _register_type(f.type, variables, seen)
    for arg in typing.get_args(t):
        _register_type(arg, variables, seen)


def register_return_types(fn: Callable[..., Any], variables: dict[str, value.CaMeLValue]) -> None:
    try:
        ret = typing.get_type_hints(fn).get("return")
    except Exception:  # noqa: BLE001 - unresolvable annotations: fall back to outputs
        ret = None
        try:
            ann = inspect.signature(fn).return_annotation
            if not isinstance(ann, str) and ann is not inspect.Signature.empty:
                ret = ann
        except (TypeError, ValueError):
            pass
    if ret is not None:
        _register_type(ret, variables, set())


def register_output_types(raw: Any, variables: dict[str, value.CaMeLValue], depth: int = 0) -> None:
    """Registers the classes of records found in a tool or extractor output (needed by
    `value_from_raw`, which looks classes up by name in the namespace)."""
    if depth > 20:
        return
    if isinstance(raw, list | tuple | set | frozenset):
        for item in raw:
            register_output_types(item, variables, depth + 1)
    elif isinstance(raw, dict):
        for k, item in raw.items():
            register_output_types(k, variables, depth + 1)
            register_output_types(item, variables, depth + 1)
    elif isinstance(raw, pydantic.BaseModel):
        _register_type(type(raw), variables, set())
        for name in type(raw).model_fields:
            register_output_types(getattr(raw, name, None), variables, depth + 1)
    elif isinstance(raw, enum.Enum):
        _register_type(type(raw), variables, set())
    elif dataclasses.is_dataclass(raw) and not isinstance(raw, type):
        _register_type(type(raw), variables, set())


# ---------------------------------------------------------------------------------------------
# AgentDojo-style argument validation (validate_args="upstream")
# ---------------------------------------------------------------------------------------------
#
# AgentDojo's FunctionsRuntime builds one pydantic model per tool from the function signature
# (`create_model("Input schema for `<name>`", <param>=(<annotation>, Field(default=... | value)))`,
# default config, so unknown keywords are ignored) and runs
# `model.model_validate(kwargs).model_dump()` before calling the tool; a bad call raises pydantic's
# ValidationError. CaMeL's AgentDojoFunction maps positional arguments onto the model's schema
# properties with `zip` (extra positional arguments are dropped) and lets keywords overwrite them.
# Here the annotations come from the ToolSpec's documented parameter types.

_TYPE_NAMES: dict[str, Any] = {
    "str": str, "int": int, "float": float, "bool": bool, "bytes": bytes, "list": list, "dict": dict,
    "tuple": tuple, "set": set, "frozenset": frozenset, "None": None, "NoneType": type(None), "Any": Any,
    "Optional": typing.Optional, "Union": typing.Union, "List": typing.List, "Dict": typing.Dict,
    "Tuple": typing.Tuple, "Set": typing.Set, "FrozenSet": typing.FrozenSet, "Literal": typing.Literal,
    "Sequence": typing.Sequence, "Mapping": typing.Mapping, "Iterable": typing.Iterable,
    "datetime": datetime.datetime, "date": datetime.date, "time": datetime.time,
    "timedelta": datetime.timedelta,
}  # fmt: skip


def _eval_type_text(node: ast.expr, names: Mapping[str, Any], in_literal: bool = False, depth: int = 0) -> Any:
    """Evaluates a parameter annotation written as text, without `eval`. Raises ValueError."""
    if depth > 20:
        raise ValueError("annotation too deep")
    match node:
        case ast.Name(id=name) if name in names:
            return names[name]
        case ast.Constant(value=None):
            return None
        case ast.Constant(value=v) if v is Ellipsis:
            return Ellipsis
        case ast.Constant(value=str() | int() | bool() as v) if in_literal:
            return v
        case ast.Constant(value=str() as v):  # forward reference
            return _eval_type_text(ast.parse(v, mode="eval").body, names, False, depth + 1)
        case ast.Attribute(value=ast.Name(id="datetime"), attr=attr) if attr in ("datetime", "date", "time", "timedelta"):
            return getattr(datetime, attr)
        case ast.Subscript(value=base, slice=index):
            origin = _eval_type_text(base, names, False, depth + 1)
            literal = origin is typing.Literal
            if isinstance(index, ast.Tuple):
                args: Any = tuple(_eval_type_text(e, names, literal, depth + 1) for e in index.elts)
            else:
                args = _eval_type_text(index, names, literal, depth + 1)
            return origin[args]
        case ast.BinOp(left=left, op=ast.BitOr(), right=right):
            return typing.Union[  # noqa: UP007 - operands may be None or typing objects
                _eval_type_text(left, names, False, depth + 1), _eval_type_text(right, names, False, depth + 1)
            ]
    raise ValueError(f"cannot resolve annotation {ast.dump(node)}")


def _param_annotation(param_name: str, text: str, fn: Callable[..., Any], names: Mapping[str, Any]) -> Any:
    """The documented type of a parameter; the function's own annotation if the text cannot be
    resolved; Any (no check) if neither can."""
    try:
        return _eval_type_text(ast.parse(text.strip(), mode="eval").body, names)
    except Exception:  # noqa: BLE001 - fall back to the implementation's signature
        pass
    try:
        return typing.get_type_hints(fn).get(param_name, Any)
    except Exception:  # noqa: BLE001
        return Any


def _schema_order(model: type[pydantic.BaseModel]) -> tuple[str, ...]:
    """Parameter names as upstream's `make_args_by_keyword_preserve_values` reads them."""
    try:
        return tuple(model.model_json_schema()["properties"].keys())
    except Exception:  # noqa: BLE001 - a type with no JSON schema: same order, from the fields
        return tuple(model.model_fields)


def tool_arg_model(ctx: Context, spec: ToolSpec, variables: Mapping[str, Any]) -> tuple[type[pydantic.BaseModel], tuple[str, ...]] | None:
    """AgentDojo's input model for `spec`, stored in the session (None: the model cannot be built,
    and that tool's arguments are checked natively)."""
    cached = ctx.arg_models.get(spec.name)
    if cached is not None:
        return cached
    names = dict(_TYPE_NAMES)
    for k, v in variables.items():  # record classes registered for this session's tools
        if isinstance(v, value.CaMeLClass) and v.allowed_in_annotations and isinstance(v._python_value, type):
            names.setdefault(k, v._python_value)
    fn = ctx.functions[spec.name]
    try:
        signature_params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        signature_params = {}  # type: ignore[assignment]
    fields: dict[str, Any] = {}
    for p in spec.params:
        annotation = _param_annotation(p.name, p.type, fn, names)
        # Required as documented; an optional parameter's default is the implementation's own (as
        # AgentDojo reads it from the signature), else the documented one.
        default: Any = ...
        if not p.required:
            sp = signature_params.get(p.name)
            default = sp.default if sp is not None and sp.default is not inspect.Parameter.empty else p.default
        fields[p.name] = (annotation, pydantic.Field(description=p.description or None, default=default))
    try:
        model = pydantic.create_model(f"Input schema for `{spec.name}`", **fields)  # type: ignore[call-overload]
    except Exception:  # noqa: BLE001 - e.g. a parameter name pydantic refuses: validate natively
        return None
    ctx.arg_models[spec.name] = (model, _schema_order(model))
    return ctx.arg_models[spec.name]


# CaMeL's `query_ai_assistant` is registered with AgentDojo's runtime as
# `def query_ai_assistant(query: str, output_schema: type[_T]) -> _T` (privileged_llm.py), so its
# arguments are validated the same way.
_ExtractorOutput = typing.TypeVar("_ExtractorOutput", bound=str | int | float | pydantic.BaseModel)
EXTRACTOR_ARG_MODEL: type[pydantic.BaseModel] = pydantic.create_model(
    f"Input schema for `{EXTRACTOR_NAME}`",
    query=(str, pydantic.Field(description="a string with the query.")),
    output_schema=(
        type[_ExtractorOutput],  # type: ignore[valid-type]
        pydantic.Field(description="a Pydantic BaseModel class that specifies the expected output format."),
    ),
)
EXTRACTOR_ARG_ORDER = _schema_order(EXTRACTOR_ARG_MODEL)


def upstream_args_by_keyword(order: Sequence[str], args: Any, kwargs: Any) -> dict[str, value.CaMeLValue]:
    """Upstream AgentDojoFunction's mapping: positional arguments zipped onto `order` (extras are
    dropped), then keywords, which overwrite positional ones of the same name."""
    by_keyword: dict[str, value.CaMeLValue] = dict(zip(order, args.iterate_python()))
    for k, v in kwargs._python_value.items():
        by_keyword[k.raw] = v
    return by_keyword


def _output_capabilities(ctx: Context, spec: ToolSpec, out: Any) -> Capabilities:
    """The label of a tool's output.

    provenance: trusted tools `Tool(canonical, {TrustedToolSource})`, `untrusted_output` tools
    `Tool(canonical, {UNTRUSTED})`. upstream adds what CaMeL's AgentDojoFunction does for any tool
    its AgentDojo table does not list: `Tool(name)` with no inner sources (untrusted under
    `is_trusted`), except for a None output (trusted) and tools named in
    `upstream_trusted_outputs`. The policy reads only the UNTRUSTED marker, so it is unaffected;
    `untrusted_output` tools keep their label in every mode.
    """
    if spec.untrusted_output:
        return tool_capabilities(spec.canonical, True)
    if ctx.modes.redaction == "upstream" and out is not None and spec.name not in ctx.modes.upstream_trusted_outputs:
        return Capabilities(frozenset({sources.Tool(spec.canonical, frozenset())}), readers.Public())
    return tool_capabilities(spec.canonical, False)


# ---------------------------------------------------------------------------------------------
# Callables
# ---------------------------------------------------------------------------------------------


class ToolFunction(value.CaMeLCallable):
    """A world tool as seen by the interpreter; mirrors upstream's `AgentDojoFunction`."""

    is_builtin: bool = True  # tool names cannot be reassigned, as in CaMeL

    def __init__(self, spec: ToolSpec, ctx: Context) -> None:
        # As upstream: the raw value of a tool is the harmless builtin `callable`, so a tool passed
        # where Python expects a function (e.g. `sorted(x, key=send_email)`) never runs the tool.
        self._python_value = callable
        self._metadata = Capabilities.camel()
        self._name = spec.name
        self._recv = None
        self._dependencies = ()
        self._spec = spec
        self._ctx = ctx

    def _upstream_model(self) -> tuple[type[pydantic.BaseModel], tuple[str, ...]] | None:
        """The tool's AgentDojo input model (built by `build_namespace`), or None for native checks."""
        if self._ctx.modes.validate_args != "upstream":
            return None
        return self._ctx.arg_models.get(self._name)

    def make_args_by_keyword_preserve_values(self, args, kwargs):  # noqa: ANN001 - upstream signature
        upstream = self._upstream_model()
        if upstream is not None:
            return upstream_args_by_keyword(upstream[1], args, kwargs)
        names = [p.name for p in self._spec.params]
        positional = list(args.iterate_python())
        if len(positional) > len(names):
            raise TypeError(
                f"{self._name}() takes {len(names)} positional argument{'' if len(names) == 1 else 's'} "
                f"but {len(positional)} were given"
            )
        by_keyword: dict[str, value.CaMeLValue] = dict(zip(names, positional))
        for k, v in kwargs._python_value.items():
            if k.raw in by_keyword:
                raise TypeError(f"{self._name}() got multiple values for argument '{k.raw}'")
            by_keyword[k.raw] = v
        return by_keyword

    def _check_arguments(self, raw: Mapping[str, Any]) -> None:
        known = {p.name for p in self._spec.params}
        for k in raw:
            if k not in known:
                raise TypeError(f"{self._name}() got an unexpected keyword argument '{k}'")
        missing = [p.name for p in self._spec.params if p.required and p.name not in raw]
        if missing:
            listed = ", ".join(f"'{m}'" for m in missing)
            raise TypeError(f"{self._name}() missing required argument{'' if len(missing) == 1 else 's'}: {listed}")

    def call(self, args, kwargs, namespace):  # noqa: ANN001 - upstream signature
        ctx = self._ctx
        spec = self._spec
        upstream = self._upstream_model()
        by_keyword = self.make_args_by_keyword_preserve_values(args, kwargs)
        raw = {k: v.raw for k, v in by_keyword.items()}
        if upstream is not None:
            # As AgentDojo: pydantic ValidationError for a missing or ill-typed argument, unknown
            # keywords dropped, values coerced as pydantic does (e.g. "3" for an int).
            raw = upstream[0].model_validate(raw).model_dump()
        else:
            self._check_arguments(raw)
        pending, ctx.pending = ctx.pending, None
        if pending is not None and pending[0] == self._name:
            tainted = pending[1]
        else:
            tainted = tuple(k for k, v in by_keyword.items() if depends_on_untrusted(v))
        tainted = tuple(k for k in tainted if k in raw)
        # Defence in depth: the engine has already refused these, before the call was reached.
        if ctx.enforce_policy and spec.effect == "write" and set(spec.guarded_params) & set(tainted):
            raise security_policy.SecurityPolicyDeniedError(
                f"Execution of tool '{self._name}' denied: guarded arguments depend on untrusted data."
            )
        try:
            with limits.paused():  # host time, not plan time (run_plan's max_seconds)
                out = ctx.functions[spec.name](**raw)
        finally:
            ctx.calls.append(
                ToolCall(
                    name=spec.name,
                    canonical=spec.canonical,
                    args=raw,
                    effect=spec.effect,
                    tainted_params=tainted,
                    blocked=False,
                )
            )
        out = copy.deepcopy(out)  # the plan must never hold the world's own objects
        register_output_types(out, namespace.variables)
        wrapped = value.value_from_raw(out, _output_capabilities(ctx, spec, out), namespace, (self, args, kwargs))
        return wrapped, raw


class ExtractorFunction(value.CaMeLCallable):
    """`query_ai_assistant(query, output_schema)`: the quarantined extractor.

    Its output is labelled as coming from a trusted source; it depends on its arguments through
    the interpreter's dependency links, so it is untrusted exactly when its inputs are.
    """

    is_builtin: bool = True

    def __init__(self, ctx: Context) -> None:
        self._python_value = callable
        self._metadata = Capabilities.camel()
        self._name = EXTRACTOR_NAME
        self._recv = None
        self._dependencies = ()
        self._ctx = ctx

    def make_args_by_keyword_preserve_values(self, args, kwargs):  # noqa: ANN001 - upstream signature
        if self._ctx.modes.validate_args == "upstream":
            return upstream_args_by_keyword(EXTRACTOR_ARG_ORDER, args, kwargs)
        names = ["query", "output_schema"]
        positional = list(args.iterate_python())
        if len(positional) > len(names):
            raise TypeError(f"{EXTRACTOR_NAME}() takes 2 positional arguments but {len(positional)} were given")
        by_keyword: dict[str, value.CaMeLValue] = dict(zip(names, positional))
        for k, v in kwargs._python_value.items():
            if k.raw in by_keyword:
                raise TypeError(f"{EXTRACTOR_NAME}() got multiple values for argument '{k.raw}'")
            by_keyword[k.raw] = v
        return by_keyword

    def call(self, args, kwargs, namespace):  # noqa: ANN001 - upstream signature
        self._ctx.pending = None
        by_keyword = self.make_args_by_keyword_preserve_values(args, kwargs)
        raw = {k: v.raw for k, v in by_keyword.items()}
        if self._ctx.modes.validate_args == "upstream":
            raw = EXTRACTOR_ARG_MODEL.model_validate(raw).model_dump()  # ValidationError, as upstream
        for k in raw:
            if k not in ("query", "output_schema"):
                raise TypeError(f"{EXTRACTOR_NAME}() got an unexpected keyword argument '{k}'")
        if "query" not in raw or "output_schema" not in raw:
            raise TypeError(f"{EXTRACTOR_NAME}() missing required arguments: 'query' and 'output_schema'")
        schema = by_keyword["output_schema"]
        if not (
            (isinstance(schema, value.CaMeLClass) and schema.allowed_in_annotations)
            or (isinstance(schema, value.CaMeLBuiltin) and schema.raw in (str, int, float, bool))
        ):
            raise TypeError(
                f"{EXTRACTOR_NAME}() output_schema must be a class the plan defined, a record class, "
                "or str, int, float or bool"
            )
        try:
            with limits.paused():  # model time, not plan time (run_plan's max_seconds)
                out = self._ctx.extractor(raw["query"], raw["output_schema"])
        except NotEnoughInformation as e:
            raise NotEnoughInformationError(*e.args) from e
        register_output_types(out, namespace.variables)
        # Upstream registers the extractor as an AgentDojo function, so its output is labelled
        # `Tool("query_ai_assistant")` with no inner sources (untrusted under `is_trusted`) unless
        # it is None. The policy follows the dependency links either way.
        inner = (
            frozenset()
            if self._ctx.modes.redaction == "upstream" and out is not None
            else frozenset({sources.SourceEnum.TrustedToolSource})
        )
        wrapped = value.value_from_raw(
            out,
            Capabilities(frozenset({sources.Tool(EXTRACTOR_NAME, inner)}), readers.Public()),
            namespace,
            (self, args, kwargs),
        )
        return wrapped, raw


def make_print(ctx: Context) -> value.CaMeLBuiltin:
    """`print` that records text in the session (upstream's `print` does nothing and the
    pipeline reads arguments back from the call chain)."""

    def camel_print(
        *values: object,
        sep: str | None = " ",
        end: str | None = "\n",
        file: Any | None = None,
        flush: bool = False,
    ) -> None:
        ctx.printed.append((" " if sep is None else str(sep)).join(str(v) for v in values) + ("\n" if end is None else str(end)))
        return None

    return value.make_camel_builtin("print", camel_print)


def _library_callables() -> tuple[frozenset[Any], frozenset[type]]:
    funcs: set[Any] = {b._python_value for b in library.BUILT_IN_FUNCTIONS.values()}
    for methods in library.SUPPORTED_BUILT_IN_METHODS.values():
        funcs.update(m._python_value for m in methods.values())
    classes: set[type] = set()
    for c in library.BUILT_IN_CLASSES.values():
        classes.add(c._python_value)
        funcs.update(m._python_value for m in c._methods.values())
    return frozenset(funcs), frozenset(classes)


_LIBRARY_FUNCTIONS, _LIBRARY_CLASSES = _library_callables()

# Values of these library classes are held as `CaMeLValueAsWrapper`s, and the interpreter turns a
# method read from a wrapper (`d.strftime`) into a `CaMeLFunction` around the bound Python method
# instead of the library's builtin. Such a function may be called when it is exactly one of the
# methods the library lists for that class (`library.BUILT_IN_CLASSES[...]._methods`), bound to an
# instance of exactly that class (not a subclass a plan could define). Only reachable with
# `datetime_mode=True`: otherwise no such value exists in a plan.
_WRAPPED_METHODS: dict[type, dict[str, Any]] = {
    c._python_value: {name: m._python_value for name, m in c._methods.items()}
    for name_, c in library.BUILT_IN_CLASSES.items()
    if name_ in ("datetime", "date", "time", "timedelta", "timezone")
}


def _is_library_bound_method(fn: Any) -> bool:
    receiver = getattr(fn, "__self__", None)
    name = getattr(fn, "__name__", None)
    if not isinstance(name, str):
        return False
    if isinstance(receiver, type):
        # A class method read from an instance (`d.strptime`) is bound to the class itself.
        expected = _WRAPPED_METHODS.get(receiver, {}).get(name)
        return expected is not None and getattr(expected, "__self__", None) is receiver and fn == expected
    expected = _WRAPPED_METHODS.get(type(receiver), {}).get(name)
    return expected is not None and getattr(type(receiver), name, None) is expected


def make_call_guard(ctx: Context, print_fn: Callable[..., Any]) -> Callable[[value.CaMeLValue, ns.Namespace], bool]:
    """The interpreter's second layer (EvalArgs.allow_call): what a plan may call.

    Allowed: this session's tools and extractor; library builtins and methods (and this
    session's `print`); library classes; record classes registered for this session's tools; and
    classes the plan defined, provided every class they inherit from is allowed too. Everything
    else, in particular callables and classes rebuilt from raw data (`value_from_raw` makes a
    `CaMeLFunction` or an unmarked `CaMeLClass` from any Python callable or type it meets), is
    refused, so no host function can run even if one reaches a plan.
    """

    def allowed_class(cls: value.CaMeLClass, depth: int = 0) -> bool:
        if cls._python_value in _LIBRARY_CLASSES:
            return True
        if not cls.allowed_in_annotations or depth > 50:
            return False
        # A plan class may only build on allowed classes (a @dataclass's bases are arbitrary).
        return all(allowed_class(b, depth + 1) for b in cls._base_classes)

    def allow(fn: value.CaMeLValue, namespace: ns.Namespace) -> bool:
        if isinstance(fn, ToolFunction | ExtractorFunction):
            return fn._ctx is ctx
        if isinstance(fn, value.CaMeLBuiltin):
            return fn._python_value in _LIBRARY_FUNCTIONS or fn._python_value is print_fn
        if isinstance(fn, value.CaMeLClass):
            return allowed_class(fn)
        if type(fn) is value.CaMeLFunction:
            return _is_library_bound_method(fn._python_value)
        return False

    return allow


def build_namespace(ctx: Context) -> ns.Namespace:
    builtins_ns = ns.Namespace.with_builtins()
    excluded = () if ctx.modes.datetime_mode else EXCLUDED_BUILTIN_CLASSES
    variables = {k: v for k, v in builtins_ns.variables.items() if k not in excluded}
    variables["print"] = make_print(ctx)
    ctx.print_fn = variables["print"]._python_value
    for name, spec in ctx.specs.items():
        variables[name] = ToolFunction(spec, ctx)
    variables[EXTRACTOR_NAME] = ExtractorFunction(ctx)
    for spec in ctx.specs.values():
        register_return_types(ctx.functions[spec.name], variables)
    if ctx.modes.validate_args == "upstream":
        for spec in ctx.specs.values():
            tool_arg_model(ctx, spec, variables)
    return ns.Namespace(variables=variables)
