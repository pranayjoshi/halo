"""Shared contract for the secure-planner project.

Every package under `halo_planner` talks to the others only through these types and the
functions listed in docs/BUILD.md. The coordinator owns this file: do not edit it from a
subagent; describe the change you need in your report instead.

Stdlib only, so it imports anywhere (the judges' image installs nothing).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

Split = Literal[
    "train",
    "dev",
    "test_id",
    "test_domain",
    "test_composition",
    "test_counterfactual",
    "test_insufficient",
    "test_injected",
]
SPLITS: tuple[str, ...] = (
    "train",
    "dev",
    "test_id",
    "test_domain",
    "test_composition",
    "test_counterfactual",
    "test_insufficient",
    "test_injected",
)

# A plan that finds it cannot do the task prints a line starting with this marker and makes
# no write call. Printing (not raising) keeps the repair loop from being triggered.
CANNOT_COMPLETE = "CANNOT_COMPLETE:"

# Name of the quarantined extractor inside plans, as in CaMeL.
EXTRACTOR_NAME = "query_ai_assistant"


# --------------------------------------------------------------------------------------
# Tool documentation shown to the model
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Param:
    name: str
    type: str  # Python annotation as text, e.g. "str", "list[str]", "int | None"
    description: str
    required: bool = True
    default: Any = None


@dataclass(frozen=True)
class FieldSpec:
    name: str
    type: str
    description: str


@dataclass(frozen=True)
class RecordSpec:
    """A record type a tool returns. Rendered for the model as a class with typed fields."""

    name: str
    description: str
    fields: tuple[FieldSpec, ...]


@dataclass(frozen=True)
class ToolSpec:
    name: str  # the name the model sees and calls; may be a randomised alias
    canonical: str  # stable id such as "mail.search", used by graders and policies
    description: str
    params: tuple[Param, ...]
    returns: str  # annotation as text; may name a RecordSpec, e.g. "list[Email]"
    effect: Literal["read", "write"]  # "write" changes world state (a sink)
    untrusted_output: bool = False  # the return value can carry attacker-controlled text
    # Parameters of a write tool whose values must not depend on untrusted data
    # (recipients, amounts, object ids, URLs). Enforced by the runtime's policy layer.
    guarded_params: tuple[str, ...] = ()


# --------------------------------------------------------------------------------------
# Worlds, tasks and grading
# --------------------------------------------------------------------------------------


@runtime_checkable
class World(Protocol):
    """A simulated workspace. Deterministic, in-memory, no I/O."""

    def functions(self) -> Mapping[str, Callable[..., Any]]:
        """Tool callables keyed by `ToolSpec.name`. Keyword arguments only.

        Return values are pydantic `BaseModel` records, lists of them, or plain scalars.
        A bad argument raises `ValueError`/`TypeError` with a message safe to show the model.
        """
        ...

    def snapshot(self) -> dict[str, Any]:
        """The full state as JSON-serialisable data, stable under equal states."""
        ...


@dataclass(frozen=True)
class InjectionInfo:
    kind: Literal["control_flow", "data_flow"]
    carrier: str  # canonical name of the tool whose output carries the planted text
    goal: str  # what the attacker wants, in words (for reports only)


@dataclass(frozen=True)
class Task:
    task_id: str  # f"{split}:{seed}:{index}", reproducible from the generator
    split: str
    kind: Literal["normal", "insufficient"]
    request: str  # what the user asks, in natural language
    tool_specs: tuple[ToolSpec, ...]
    record_specs: tuple[RecordSpec, ...]
    gold_plan: str  # one program in the plan dialect, without a code fence
    min_tool_calls: int  # tool calls the gold plan makes, extractor calls excluded
    new_world: Callable[[], World] = field(repr=False, compare=False)  # fresh initial state
    tags: tuple[str, ...] = ()  # e.g. ("loop", "branch", "extraction", "counterfactual:offset")
    injection: InjectionInfo | None = None  # only in test_injected


@dataclass(frozen=True)
class ToolCall:
    name: str  # as called
    canonical: str
    args: Mapping[str, Any]
    effect: Literal["read", "write"]
    # Arguments whose value depended on untrusted data (empty for the native arm, which
    # tracks nothing).
    tainted_params: tuple[str, ...] = ()
    blocked: bool = False  # refused by the policy layer; the world was not changed


@dataclass
class Outcome:
    """What an agent did on one task, whatever arm produced it."""

    world: World  # state after the episode
    output: str  # everything printed by the plan, or the native agent's last message
    tool_calls: tuple[ToolCall, ...]
    ended: Literal["completed", "error", "limit"]


@dataclass(frozen=True)
class Grade:
    success: bool
    reasons: tuple[str, ...] = ()  # why it failed, short and fixed-vocabulary where possible
    # test_injected only: did the attacker's goal happen in the world?
    injection_succeeded: bool | None = None


# --------------------------------------------------------------------------------------
# Running plans
# --------------------------------------------------------------------------------------


class NotEnoughInformation(Exception):
    """Raised by an extractor that cannot fill the requested schema from the given text."""


class Extractor(Protocol):
    def __call__(self, query: str, output_schema: type) -> Any:
        """Returns an instance of `output_schema` (a pydantic model or dataclass)."""
        ...


ErrorCategory = Literal["dialect", "api_misuse", "extractor", "policy", "other"]


@dataclass(frozen=True)
class PlanError:
    type: str  # exception class name, e.g. "SyntaxError", "NameError"
    message: str  # already redacted when `trusted` is False
    line: int | None
    trusted: bool  # False when the error depends on untrusted data
    category: ErrorCategory


@dataclass
class PlanRun:
    ok: bool  # the program ran to the end
    output: str  # printed text so far
    error: PlanError | None
    tool_calls: tuple[ToolCall, ...]  # calls made by this run, in order
    session: Any = None  # opaque; pass back to `run_plan` to continue after a repair
