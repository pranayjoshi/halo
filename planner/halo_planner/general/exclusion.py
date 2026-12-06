"""What general rows must not overlap: the probe suite's items and tool names, the benchmark generator's tool names.

`probe_texts()` loads the probe items for seeds 1, 2, 3 (40 per suite; gsm8k, mmlu and ifeval items need the Hugging
Face cache or network and are skipped when they cannot be loaded) and the prompts stored in runs/probes/probes_v5/*.jsonl
when those exist. Similarity is the Jaccard index of word 3-gram sets; 0.8 or more counts as a close match.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from halo_planner.general.common import jaccard, shingles

ROOT = Path(__file__).resolve().parents[2]
THRESHOLD = 0.8
PROBE_SEEDS = (1, 2, 3)


def message_texts(messages: list[dict[str, Any]]) -> list[str]:
    """Each message's text, plus all user text joined (a probe prompt may be a whole conversation)."""
    parts = [m.get("content") or "" for m in messages if m.get("role") in ("system", "user") and isinstance(m.get("content"), str)]
    users = [m.get("content") or "" for m in messages if m.get("role") == "user" and isinstance(m.get("content"), str)]
    out = [p for p in parts if p.strip()]
    if len(users) > 1:
        out.append("\n".join(users))
    return out


def probe_texts() -> tuple[list[tuple[str, str]], dict[str, str]]:
    """((source, text) pairs, suites that could not be loaded -> reason)."""
    from halo_planner.probes.runner import SUITES, build_items

    texts: list[tuple[str, str]] = []
    missing: dict[str, str] = {}
    for seed in PROBE_SEEDS:
        items, unavailable = build_items(list(SUITES), seed, 40)
        missing.update(unavailable)
        for it in items:
            for t in message_texts(it.messages):
                texts.append((f"{it.id}", t))
    for f in sorted((ROOT / "runs" / "probes" / "probes_v5").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            for t in message_texts(rec.get("messages") or []):
                texts.append((f"{f.name}:{rec.get('id')}", t))
    return texts, missing


def probe_tool_names() -> set[str]:
    from halo_planner.probes import tools as probe_tools

    return set(probe_tools.SCHEMAS)


def generator_tool_names() -> set[str]:
    """Every tool name of the benchmark generator: catalogue names and aliases, plus the names of procedural tools
    that tasks of all splits carry."""
    from halo_planner.gen import generate
    from halo_planner.gen.world import TOOLS

    names = {n for t in TOOLS.values() for n in t.names}
    for split in ("train", "dev", "test_id", "test_domain", "test_composition", "test_counterfactual", "test_insufficient", "test_injected"):
        try:
            for task in generate(split, 120, 1):
                names.update(s.name for s in task.tool_specs)
        except Exception:  # noqa: BLE001 - a split that cannot be generated here still leaves the catalogue names
            continue
    return names


class SimilarityIndex:
    """Word 3-gram sets of reference texts (with an inverted index), to find the closest match of a candidate."""

    def __init__(self, texts: list[tuple[str, str]]):
        self.items = [(src, shingles(t)) for src, t in texts]
        self.inv: dict[tuple[str, ...], list[int]] = {}
        for i, (_, sh) in enumerate(self.items):
            for g in sh:
                self.inv.setdefault(g, []).append(i)

    def closest(self, text: str) -> tuple[float, str]:
        sh = shingles(text)
        shared: dict[int, int] = {}
        for g in sh:
            for i in self.inv.get(g, ()):
                shared[i] = shared.get(i, 0) + 1
        best, src = 0.0, ""
        for i, k in shared.items():
            other = self.items[i][1]
            j = k / (len(sh) + len(other) - k)
            if j > best:
                best, src = j, self.items[i][0]
        return best, src
