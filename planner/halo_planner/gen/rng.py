"""Stable seeding. Python's `hash()` is salted per process, so everything goes through sha256."""

from __future__ import annotations

import hashlib
import random


def derive(*parts: object) -> int:
    digest = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def rng(*parts: object) -> random.Random:
    return random.Random(derive(*parts))
