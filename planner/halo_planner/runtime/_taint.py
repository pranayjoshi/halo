"""Where values came from: capability labels for tool outputs and the untrusted-data test.

A tool whose `ToolSpec.untrusted_output` is true labels its output with a `Tool` source whose
inner sources contain `UNTRUSTED`. A value depends on untrusted data when that label is reachable
from it through the interpreter's dependency links (`get_dependencies`), the elements and fields
it contains, or the `_container_dependencies` links the vendored interpreter adds for values
built from raw Python data (see halo_planner/_vendor/camel/NOTICE).

Under CaMeL's own `is_trusted`, the output of every builtin (`len`, `str.lower`, ...) counts as
untrusted, because builtins label their outputs with a `Tool` source that has no inner sources.
The test here is narrower and exact: only data from tools marked `untrusted_output` taints.
"""

from __future__ import annotations

from typing import Any

from halo_planner._vendor.camel.capabilities import Capabilities, readers, sources
from halo_planner._vendor.camel.capabilities.utils import _source_is_trusted
from halo_planner._vendor.camel.interpreter import limits, value
from halo_planner._vendor.camel.interpreter.interpreter import CaMeLException
from halo_planner._vendor.camel.interpreter.value import CONTAINER_DEPENDENCIES_ATTR

UNTRUSTED = "halo:untrusted"


def tool_capabilities(tool: str, untrusted: bool) -> Capabilities:
    """Label for the output of `tool` (canonical name). Readers are public: no privacy model."""
    inner: frozenset[str | sources.SourceEnum] = (
        frozenset({UNTRUSTED}) if untrusted else frozenset({sources.SourceEnum.TrustedToolSource})
    )
    return Capabilities(frozenset({sources.Tool(tool, inner)}), readers.Public())


def _is_untrusted_label(metadata: Capabilities | None) -> bool:
    if metadata is None:
        return False
    return any(isinstance(s, sources.Tool) and UNTRUSTED in s.inner_sources for s in metadata.sources_set)


# Values with no parts: only their own label and links matter. Checked by exact type first, because
# the `CaMeLCallable` test below is a slow runtime-checkable Protocol check.
_LEAVES = frozenset(
    {value._CaMeLChar, value.CaMeLInt, value.CaMeLFloat, value.CaMeLNone, value.CaMeLTrue, value.CaMeLFalse}
)


def _children(v: Any) -> list[Any]:
    out: list[Any] = list(getattr(v, CONTAINER_DEPENDENCIES_ATTR, ()))
    if isinstance(v, CaMeLException):
        out.extend(v.dependencies)
        return out
    out.extend(getattr(v, "_dependencies", ()))
    if type(v) in _LEAVES:
        return out
    if isinstance(v, value.CaMeLStr):
        out.extend(v._python_value)  # characters carry their own labels and links
    elif isinstance(v, value.CaMeLIterable):
        out.extend(v._python_value)
    elif isinstance(v, value.CaMeLMapping):
        for k, item in v._python_value.items():
            out.append(k)
            out.append(item)
    elif isinstance(v, value.CaMeLValueAsWrapper):
        pass  # its fields are derived from the wrapped object, whose labels are on the wrapper
    elif isinstance(v, value.CaMeLClassInstance):
        for name in v.attr_names():
            if name in v._class._methods:
                continue
            try:
                field = v.attr(name)
            except Exception:  # noqa: BLE001 - a field we cannot read cannot be shown either
                continue
            if field is not None:
                out.append(field)
    elif isinstance(v, value.CaMeLCallable):
        recv = v.receiver()
        if recv is not None:
            out.append(recv)
    return out


def upstream_is_trusted(value_or_exc: Any, max_nodes: int | None = None) -> bool:
    """CaMeL's own `capabilities.is_trusted`, as `format_camel_exception` applies it to an error.

    Same answer as upstream's recursive `get_all_sources`: every source in the labels of the
    objects reachable through `get_dependencies()` must be trusted (CaMeL's trusted enums, or a
    `Tool` source whose inner sources are non-empty and all trusted). Builtins and calls label
    their outputs and errors `Tool(name)` with no inner sources, so they count as untrusted here.
    It does not follow `_container_dependencies` (upstream has no such links). Iterative, so a deep
    graph cannot overflow the stack (upstream would raise RecursionError); fails closed (answers
    False) past `max_nodes` objects or if walking the graph raises.
    """
    stack = [value_or_exc]
    seen: dict[int, Any] = {}  # keeps visited objects alive so their ids are not reused
    try:
        while stack:
            v = stack.pop()
            if v is None or id(v) in seen:
                continue
            seen[id(v)] = v
            if max_nodes is not None and len(seen) > max_nodes:
                return False
            metadata = getattr(v, "metadata", None)
            if metadata is not None and not all(_source_is_trusted(s) for s in metadata.sources_set):
                return False
            stack.extend(v.get_dependencies()[0])
    except Exception:  # noqa: BLE001 - a graph we cannot walk is not shown
        return False
    return True


def depends_on_untrusted(*values: Any, max_nodes: int | None = None) -> bool:
    """True if any of `values` (CaMeL values or exceptions) depends on untrusted tool output.

    Fails closed on size: with `max_nodes`, a walk that would visit more objects answers True; during
    a bounded run (`run_plan`'s `max_seconds`) a walk past the deadline raises ResourceLimitError.
    """
    stack = list(values)
    seen: dict[int, Any] = {}  # keeps visited objects alive so their ids are not reused
    while stack:
        v = stack.pop()
        if v is None or id(v) in seen:
            continue
        seen[id(v)] = v
        if len(seen) & 0xFFF == 0:
            limits.check_time()
            if max_nodes is not None and len(seen) > max_nodes:
                return True
        if _is_untrusted_label(getattr(v, "metadata", None)):
            return True
        stack.extend(_children(v))
    return False
