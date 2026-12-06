"""A canary string for evaluation-side files.

Evaluation outputs, eval task dumps and any file that holds test items can carry `CANARY`
(`with_canary` adds it to a JSON record). The training builder never writes it and
`tests/data/test_canary.py` fails if it appears in any training row, so a dataset scraper
or a later contamination check can recognise eval files by it.

Stdlib only.
"""

from __future__ import annotations

CANARY = "HALO-PLANNER-EVAL-CANARY 0b6e2f7a-91d4-4c1e-8a35-5d7f2c9e41b8: evaluation data, never use for training"

CANARY_KEY = "canary"


def with_canary(record: dict) -> dict:
    """A copy of `record` with the canary under the key `canary`."""
    return {**record, CANARY_KEY: CANARY}


def contains_canary(text: str) -> bool:
    """True if `text` holds the canary, or the stable identifier part of it."""
    return CANARY in text or "HALO-PLANNER-EVAL-CANARY" in text
