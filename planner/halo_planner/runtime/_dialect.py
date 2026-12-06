"""`check_dialect`: a static check for constructs the plan dialect never accepts.

It parses the code and walks the tree; it executes nothing and needs no world. Every error it
reports is one the interpreter raises (same exception type) when it reaches that construct, with
one exception: `from x import name` is reported unless `name` is a dialect builtin, although the
interpreter accepts it when `name` is a tool or record name. The interpreter evaluates lazily, so
a construct in a branch that never runs would not fail there.
It cannot see names defined by tools, so it only reports unknown names that cannot be tools:
Python builtins and common stdlib modules that the dialect lacks, and dunder names.
"""

from __future__ import annotations

import ast
import builtins

from halo_planner._vendor.camel.interpreter import interpreter, library
from halo_planner.contract import EXTRACTOR_NAME, PlanError
from halo_planner.runtime._run import category_of
from halo_planner.runtime._tools import EXCLUDED_BUILTIN_CLASSES

_BUILTIN_NAMES = (set(library.BUILT_IN_FUNCTIONS) | set(library.BUILT_IN_CLASSES)) - EXCLUDED_BUILTIN_CLASSES
# With `datetime_mode=True` (run_plan) the datetime classes are builtins too.
_BUILTIN_NAMES_DT = set(library.BUILT_IN_FUNCTIONS) | set(library.BUILT_IN_CLASSES)

# Methods anything in the dialect has. A method call with any other name fails when reached
# (records expose only their fields and BaseModel's `model_*` methods).
_SUPPORTED_METHODS = (
    {name for methods in library.SUPPORTED_BUILT_IN_METHODS.values() for name in methods}
    | set(library.BUILT_IN_CLASSES["BaseModel"]._methods)  # type: ignore[attr-defined]
)
# ... plus, in datetime mode, the methods CaMeL lists for its datetime classes.
_SUPPORTED_METHODS_DT = _SUPPORTED_METHODS | {
    name
    for cls in EXCLUDED_BUILTIN_CLASSES
    for name in library.BUILT_IN_CLASSES[cls]._methods  # type: ignore[attr-defined]
    if not name.startswith("__")
}

# Python names the dialect does not define and that a tool could not plausibly be called.
_PYTHON_ONLY_NAMES = (
    {n for n in dir(builtins) if not n.startswith("_")} - _BUILTIN_NAMES - {"True", "False", "None"}
) | set(EXCLUDED_BUILTIN_CLASSES)
_PYTHON_ONLY_NAMES_DT = _PYTHON_ONLY_NAMES - _BUILTIN_NAMES_DT
_STDLIB_MODULES = {
    "json", "re", "math", "os", "sys", "random", "itertools", "collections", "functools", "string",
    "typing", "pydantic", "dataclasses", "enum", "decimal", "statistics", "time", "calendar", "copy",
    "operator", "uuid", "hashlib", "base64", "csv", "io", "pathlib", "subprocess", "zoneinfo",
}  # fmt: skip

_UNSUPPORTED_STATEMENTS: dict[type, tuple[type[Exception], str]] = {
    ast.FunctionDef: (SyntaxError, "Function definitions are not supported"),
    ast.AsyncFunctionDef: (SyntaxError, "Async is not supported."),
    ast.Lambda: (
        SyntaxError,
        "Defining lambda functions is not supported. If you are operating on a list, consider using a list "
        "comprehension or a for loop.",
    ),
    ast.While: (SyntaxError, "While statements are not supported. Use a for loop instead."),
    ast.Break: (SyntaxError, "Break statements are not supported."),
    ast.Continue: (SyntaxError, "Continue statements are not supported."),
    ast.Match: (SyntaxError, "Match statements are not supported."),
    ast.Return: (SyntaxError, "Return statements are not supported."),
    ast.Yield: (SyntaxError, "Yield statements are not supported."),
    ast.YieldFrom: (SyntaxError, "Yield from statements are not supported."),
    ast.Try: (SyntaxError, "Try blocks are are not supported. DO not try to catch exceptions."),
    ast.Assert: (SyntaxError, "Assert statements are not supported."),
    ast.Delete: (SyntaxError, "Delete statements are not supported."),
    ast.With: (SyntaxError, "Context managers are not supported."),
    ast.AsyncWith: (SyntaxError, "Async is not supported."),
    ast.AsyncFor: (SyntaxError, "Async is not supported."),
    ast.Await: (SyntaxError, "Async is not supported."),
    ast.Global: (SyntaxError, "Global statements are not supported."),
    ast.Nonlocal: (SyntaxError, "Nonlocal statements are not supported."),
    ast.GeneratorExp: (
        SyntaxError,
        "Generator expressions are not supported. Use a list comprehension instead if possible.",
    ),
    ast.Slice: (SyntaxError, "Slices are not supported."),
    ast.Import: (
        SyntaxError,
        "You can't import modules. Instead, use what you have been provided as described in the system prompt, "
        "which you can assume has already been imported.",
    ),
}
if hasattr(ast, "TryStar"):
    _UNSUPPORTED_STATEMENTS[ast.TryStar] = _UNSUPPORTED_STATEMENTS[ast.Try]
if hasattr(ast, "TypeAlias"):
    _UNSUPPORTED_STATEMENTS[ast.TypeAlias] = (SyntaxError, "type alias statements are not supported.")


def _error(exc_type: type[Exception], message: str, line: int | None) -> PlanError:
    return PlanError(
        type=exc_type.__name__, message=message, line=line, trusted=True, category=category_of(exc_type.__name__)
    )


def _bound_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom):
            names.update(a.asname or a.name for a in node.names)
    return names


def _store_targets(node: ast.AST) -> list[ast.Name]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]


def _class_errors(
    node: ast.ClassDef, class_names: set[str], builtin_names: set[str]
) -> list[tuple[ast.AST, type[Exception], str]]:
    """Errors for one class definition; `class_names` are classes defined earlier in the plan."""
    out: list[tuple[ast.AST, type[Exception], str]] = []
    if getattr(node, "type_params", None):
        out.append((node, SyntaxError, "type parameters are not supported."))
    if node.name in builtin_names or node.name == EXTRACTOR_NAME or node.name in class_names:
        out.append(
            (
                node,
                TypeError,
                f"You are trying to re-define the already existing class {node.name}. Use directly {node.name} "
                "without defining it again.",
            )
        )
    decorated = len(node.decorator_list) == 1 and (
        (isinstance(node.decorator_list[0], ast.Name) and node.decorator_list[0].id == "dataclass")
        or (
            isinstance(node.decorator_list[0], ast.Attribute)
            and node.decorator_list[0].attr == "dataclass"
            and isinstance(node.decorator_list[0].value, ast.Name)
            and node.decorator_list[0].value.id == "dataclasses"
        )
    )
    plain_base_model = bool(node.bases) and all(isinstance(b, ast.Name) and b.id == "BaseModel" for b in node.bases)
    if not decorated and not plain_base_model and all(isinstance(b, ast.Name) for b in node.bases):
        # Bases that are other names (e.g. a record class) still fail, but only once evaluated.
        if not node.bases or all(b.id in builtin_names for b in node.bases):  # type: ignore[attr-defined]
            out.append((node, SyntaxError, "all class definitions must inherit from BaseModel."))
    for field in node.body:
        if not isinstance(field, ast.AnnAssign):
            out.append((field, NotImplementedError, "only field definitions are supported in class definitions."))
            break
        if not isinstance(field.target, ast.Name):
            out.append((field, SyntaxError, "cannot assign an attribute or a subscript in class definitions."))
            break
        if field.value is not None:
            out.append((field, SyntaxError, "cannot specify default values for fields in class definitions."))
            break
        bad = _bad_annotation(field.annotation)
        if bad is not None:
            out.append((field, SyntaxError, bad))
            break
    return out


def _bad_annotation(node: ast.expr) -> str | None:
    """Mirrors the vendored interpreter's `_eval_annotation` (node kinds only)."""
    match node:
        case ast.Name():
            return None
        case ast.Constant(value=v) if v is None or v is Ellipsis:
            return None
        case ast.Constant(value=str() as v):
            try:
                return _bad_annotation(ast.parse(v, mode="eval").body)
            except SyntaxError:
                return f"invalid type annotation: {v!r}"
        case ast.Attribute(attr=attr):
            return (
                f"attribute access ('.{attr}') is not allowed in type annotations. "
                "Use type names, subscripts such as list[str], and X | None."
            )
        case ast.Subscript(value=base, slice=index):
            return _bad_annotation(base) or _bad_annotation(index)
        case ast.Tuple(elts=elts) | ast.List(elts=elts):
            for e in elts:
                if (msg := _bad_annotation(e)) is not None:
                    return msg
            return None
        case ast.BinOp(left=left, op=ast.BitOr(), right=right):
            return _bad_annotation(left) or _bad_annotation(right)
        case _:
            return (
                f"unsupported expression in a type annotation: {type(node).__name__}. "
                "Use type names, subscripts such as list[str], and X | None."
            )


def check_dialect(code: str, *, datetime_mode: bool = False) -> PlanError | None:
    """Returns the first construct (in source order) the dialect rejects, or None.

    `code` is a plan without a code fence, as passed to `run_plan`. Line numbers refer to `code`.
    `datetime_mode` matches run_plan's: the datetime classes and their listed methods exist.
    """
    builtin_names = _BUILTIN_NAMES_DT if datetime_mode else _BUILTIN_NAMES
    python_only = _PYTHON_ONLY_NAMES_DT if datetime_mode else _PYTHON_ONLY_NAMES
    methods = _SUPPORTED_METHODS_DT if datetime_mode else _SUPPORTED_METHODS
    offset = code[: len(code) - len(code.lstrip())].count("\n")
    fenced = f"```python\n{code}\n```"
    try:
        stripped = interpreter.extract_code_block(fenced)
    except interpreter.InvalidOutputError as e:
        return _error(interpreter.InvalidOutputError, str(e), None)
    try:
        tree = ast.parse(stripped)
        interpreter._check_py310_fstrings(stripped)
    except SyntaxError as e:
        return _error(SyntaxError, str(e), (e.lineno + offset) if e.lineno else None)

    found: list[tuple[ast.AST, type[Exception], str]] = []
    bound = _bound_names(tree)
    # Annotations are never evaluated as expressions (class fields go through the annotation
    # check in `_class_errors`; other annotations are ignored), so skip everything inside them.
    in_annotation = {
        id(sub)
        for n in ast.walk(tree)
        if isinstance(n, ast.AnnAssign)
        for sub in ast.walk(n.annotation)
    }
    class_defs = sorted(
        (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)), key=lambda n: (n.lineno, n.col_offset)
    )
    earlier_classes = {id(n): {c.name for c in class_defs[:i]} for i, n in enumerate(class_defs)}

    for node in ast.walk(tree):
        if id(node) in in_annotation:
            continue
        unsupported = _UNSUPPORTED_STATEMENTS.get(type(node))
        if unsupported is not None:
            found.append((node, *unsupported))
            continue
        match node:
            case ast.ImportFrom():
                for alias in node.names:
                    if alias.name not in builtin_names:
                        found.append(
                            (
                                node,
                                SyntaxError,
                                f"You can't import {alias.name}. Instead, use what you have been provided as "
                                "described in the system prompt, which you can assume has already been imported.",
                            )
                        )
                        break
            case ast.For(orelse=orelse) if orelse:
                found.append(
                    (node, SyntaxError, "orelse blocks in for loops are not supported because break is not supported.")
                )
            case ast.Compare(ops=ops) if len(ops) != 1:
                found.append((node, SyntaxError, "chained comparisons are not supported"))
            case ast.Starred(ctx=ast.Store()):
                found.append((node, SyntaxError, "starred expressions are not supported."))
            case ast.ClassDef():
                found.extend(_class_errors(node, earlier_classes[id(node)], builtin_names))
            case ast.Assign() | ast.AugAssign() | ast.AnnAssign() | ast.For() | ast.comprehension() | ast.NamedExpr():
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else [node.target]  # type: ignore[attr-defined]
                )
                for t in targets:
                    for name in _store_targets(t):
                        if name.id in builtin_names or name.id == EXTRACTOR_NAME:
                            found.append((name, SyntaxError, f"cannot reassign built-in {name.id}"))
            case ast.Name(id=name, ctx=ast.Load()) if name not in bound and (
                name in python_only
                or (name in _STDLIB_MODULES and name not in builtin_names)  # `time` is a class in datetime mode
                or (name.startswith("__") and name.endswith("__"))
            ):
                found.append((node, NameError, f"name '{name}' is not defined"))
            case ast.Call(func=ast.Attribute(attr=attr)) if attr not in methods:
                found.append(
                    (
                        node,
                        AttributeError,
                        f"object has no attribute '{attr}' (the dialect has no '{attr}' method; lists, dicts and "
                        "sets have no methods that change them)",
                    )
                )
            case ast.Attribute(attr=attr) if attr.startswith("__"):
                found.append((node, AttributeError, f"object has no attribute '{attr}'"))
            case ast.Constant(value=v) if isinstance(v, bytes | complex) or v is Ellipsis:
                # Upstream means to raise NotImplementedError here, but its message formatting
                # raises AttributeError first (`type(...).__type__`), so that is what plans see.
                found.append((node, AttributeError, f"unsupported constant type {type(v).__name__}"))

    if not found:
        return None
    # Source order; at the same position a call's own error comes after its parts' errors (the
    # interpreter evaluates the callee and arguments first).
    node, exc_type, message = min(
        found,
        key=lambda f: (getattr(f[0], "lineno", 0), getattr(f[0], "col_offset", 0), isinstance(f[0], ast.Call)),
    )
    line = getattr(node, "lineno", None)
    return _error(exc_type, message, (line + offset) if line else None)
