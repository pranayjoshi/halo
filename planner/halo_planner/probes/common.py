"""Shared types and small helpers for the general-ability probes."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Any

PROBES_VERSION = "1"


@dataclass
class Item:
    """One probe prompt. `meta` holds everything the grader needs and is stored in the per-item JSONL,
    so every score can be recomputed from the JSONL alone (it must be JSON-serialisable)."""

    id: str
    suite: str
    messages: list[dict]
    max_tokens: int
    tools: list[dict] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def rng_for(suite: str, seed: int) -> random.Random:
    """A generator that depends only on (suite, seed): no hash randomisation, no global state."""
    salt = sum((i + 1) * ord(c) for i, c in enumerate(suite))
    return random.Random(seed * 1_000_003 + salt)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for k successes in n trials."""
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(k: int, n: int) -> float | None:
    return None if n == 0 else k / n


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def parse_number(s: str) -> float | None:
    """The first number in `s` ('1,234.50' -> 1234.5), or None."""
    m = _NUM.search(s.replace("−", "-"))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None
