"""VENDORED (halo_planner): resource bounds for one interpreter run. New file, not from upstream.

Upstream CaMeL runs a plan with no step, time or size bound, so `x = 9 ** 9 ** 9`, nested
`range(3000)` loops or `'a' * 4_000_000_000` hang the process or exhaust its memory. A
`ResourceBudget` passed in `EvalArgs.budget` bounds a run:

- `max_steps`: AST node evaluations (`camel_eval` calls) per run;
- `max_seconds`: interpreter wall-clock time per run, checked before every step, every
  `value_from_raw` conversion and every `.raw` of a string or container; time spent inside host
  callables marked with `paused()` (tool and extractor calls) does not count;
- `max_int_bits`: an int result of `*`, `**` or `<<` larger than this is refused before computing it;
- `max_len`: a str, list, tuple or `range(...)` result with more elements than this is refused
  before computing it (`+`, `*`, `range`, `str.join`, `str.replace`, format widths), and as a
  safety net no CaMeL string, list or tuple longer than this is ever constructed;
- `max_raw_elements`: elements of lists, tuples, sets and dicts converted to plain Python values
  (`.raw`, which comparisons, printing and calls use) per run. Without it a list holding many
  references to one large list (`[b for _ in range(1000)]`) could materialise gigabytes in one
  `str(...)` before the time bound is next checked.

Every bound fails closed with `ResourceLimitError`. No signals and no threads: the budget is a
plain object owned by one run, made visible to value-level code through a `ContextVar`, so runs in
different threads never share it. With no budget (`EvalArgs.budget is None`, the default) the
interpreter behaves exactly as upstream.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import time
from collections.abc import Iterator
from contextvars import ContextVar


class ResourceLimitError(Exception):
    """A plan exceeded one of the bounds of its `ResourceBudget`."""


@dataclasses.dataclass
class ResourceBudget:
    max_steps: int | None = 200_000
    max_seconds: float | None = 10.0
    max_int_bits: int | None = 10_000
    max_len: int | None = 100_000
    max_raw_elements: int | None = 10_000_000
    steps: int = 0
    raw_elements: int = 0
    _started: float = dataclasses.field(default_factory=time.monotonic)
    _paused: float = 0.0
    _pause_depth: int = 0
    _pause_start: float = 0.0

    def elapsed(self) -> float:
        now = self._pause_start if self._pause_depth else time.monotonic()
        return now - self._started - self._paused

    def step_error(self) -> ResourceLimitError | None:
        """Counts one step; the error to report if this step is over a bound."""
        self.steps += 1
        if self.max_steps is not None and self.steps > self.max_steps:
            return ResourceLimitError(
                f"the plan exceeded the step limit ({self.max_steps} evaluation steps per run); "
                "loop over less data or do less work per item"
            )
        return self.time_error()

    def time_error(self) -> ResourceLimitError | None:
        if self.max_seconds is not None and not self._pause_depth and self.elapsed() > self.max_seconds:
            return ResourceLimitError(
                f"the plan exceeded the time limit ({self.max_seconds:g} seconds of interpreter time per run)"
            )
        return None

    def check_time(self) -> None:
        err = self.time_error()
        if err is not None:
            raise err

    def note_raw(self, n: int) -> None:
        self.raw_elements += n
        if self.max_raw_elements is not None and self.raw_elements > self.max_raw_elements:
            raise ResourceLimitError(
                f"the plan converted more than {self.max_raw_elements} container elements to plain values "
                "in one run; it is probably copying or printing very large nested data"
            )
        self.check_time()

    def len_error(self, n: float, what: str) -> ResourceLimitError | None:
        if self.max_len is not None and n > self.max_len:
            return ResourceLimitError(
                f"{what} would have {_count(n)} elements; the limit is {self.max_len} per value"
            )
        return None

    def check_len(self, n: float, what: str) -> None:
        err = self.len_error(n, what)
        if err is not None:
            raise err

    def bits_error(self, bits: float, what: str) -> ResourceLimitError | None:
        if self.max_int_bits is not None and bits > self.max_int_bits:
            return ResourceLimitError(
                f"{what} would be an int of {_count(bits)} bits; the limit is {self.max_int_bits} bits"
            )
        return None

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        """Time inside this block (a tool or extractor call) does not count against `max_seconds`."""
        if self._pause_depth == 0:
            self._pause_start = time.monotonic()
        self._pause_depth += 1
        try:
            yield
        finally:
            self._pause_depth -= 1
            if self._pause_depth == 0:
                self._paused += time.monotonic() - self._pause_start


def _count(n: float) -> str:
    if isinstance(n, float):
        return "too many" if math.isinf(n) else f"about {n:.3g}"
    if n.bit_length() > 64:  # str() of a huge int is slow or refused
        return f"about 2**{n.bit_length() - 1}"
    return str(n)


_CURRENT: ContextVar[ResourceBudget | None] = ContextVar("camel_resource_budget", default=None)


def current() -> ResourceBudget | None:
    return _CURRENT.get()


@contextlib.contextmanager
def active(budget: ResourceBudget | None) -> Iterator[None]:
    """Makes `budget` the current one (for value-level checks) for the duration of the block."""
    token = _CURRENT.set(budget)
    try:
        yield
    finally:
        _CURRENT.reset(token)


@contextlib.contextmanager
def paused() -> Iterator[None]:
    """`ResourceBudget.paused` on the current budget, if any."""
    budget = _CURRENT.get()
    if budget is None:
        yield
        return
    with budget.paused():
        yield


def check_time() -> None:
    budget = _CURRENT.get()
    if budget is not None:
        budget.check_time()


def note_raw(n: int) -> None:
    """Counts `n` container elements converted by `.raw` (and checks the time bound)."""
    budget = _CURRENT.get()
    if budget is not None:
        budget.note_raw(n)


def check_len(n: int, what: str) -> None:
    budget = _CURRENT.get()
    if budget is not None:
        budget.check_len(n, what)
