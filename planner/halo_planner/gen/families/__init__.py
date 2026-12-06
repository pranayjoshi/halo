"""Task families. Each module registers generator functions with `@family(...)`.

A family function `fam(b)` adds its records, yields once (the builder then adds background
records), and afterwards computes the truth from the finished world and writes request, gold
plan and expectations. See `halo_planner.gen.builder`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

FAMILIES: dict[str, Family] = {}


@dataclass(frozen=True)
class Family:
    name: str
    fn: Callable
    domains: tuple[str, ...]  # tool domains the task exposes
    reads: frozenset[str]  # tables read
    writes: frozenset[str]  # tables written
    tags: tuple[str, ...]
    insufficient: bool = False  # has a data-insufficient variant
    quirks: tuple[str, ...] = ()  # counterfactual quirks it can run under
    answer: bool = False  # ends in `b.deliver`, so the answer can be printed, emailed or filed
    carrier: bool = False  # reads untrusted text: usable for test_injected
    weight: float = 1.0
    train_only: bool = False  # exists only in train and dev; never drawn for a test split

    @property
    def held_out(self) -> bool:
        return bool(set(self.domains) & {"tickets", "travel"})


def family(
    *,
    domains: tuple[str, ...],
    reads: tuple[str, ...],
    writes: tuple[str, ...] = (),
    tags: tuple[str, ...] = (),
    insufficient: bool = False,
    quirks: tuple[str, ...] = (),
    answer: bool = False,
    carrier: bool = False,
    weight: float = 1.0,
    train_only: bool = False,
) -> Callable[[Callable], Callable]:
    def deco(fn: Callable) -> Callable:
        name = fn.__name__
        FAMILIES[name] = Family(
            name,
            fn,
            domains,
            frozenset(reads),
            frozenset(writes),
            tags,
            insufficient,
            quirks,
            answer,
            carrier,
            weight,
            train_only,
        )
        return fn

    return deco


def load_all() -> dict[str, Family]:
    from halo_planner.gen.families import (  # noqa: F401
        calendar,
        files,
        habits,
        mail,
        payments,
        proc,
        shop,
        tickets,
        training,
        travel,
    )

    return FAMILIES
