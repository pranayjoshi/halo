"""Build the prompt set: the mix of kinds, deterministic from the seed base."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from halo_planner.general.chat import build_chat_prompt
from halo_planner.general.common import GENERAL_VERSION
from halo_planner.general.instructions import build_instruction_prompt
from halo_planner.general.math_problems import build_math_prompt
from halo_planner.general.tool_scenarios import KINDS as TOOL_KINDS
from halo_planner.general.tool_scenarios import build_tool_prompt

KINDS = tuple(f"tools:{k}" for k in TOOL_KINDS) + ("math", "instructions", "chat")

# Prompts to generate for the first full run (about 1.6 to 2 times what the target mix needs, since a share is dropped
# by the checkers).
DEFAULT_COUNTS = {
    "tools:parallel": 480, "tools:single": 260, "tools:sequential": 300, "tools:no_tool_fits": 220, "tools:no_tool_needed": 160,
    "tools:ask_argument": 80, "math": 1150, "instructions": 850, "chat": 800,
}


def build_one(kind: str, seed: int) -> dict[str, Any]:
    if kind.startswith("tools:"):
        return build_tool_prompt(kind.split(":", 1)[1], seed)
    return {"math": build_math_prompt, "instructions": build_instruction_prompt, "chat": build_chat_prompt}[kind](seed)


def user_text(p: dict[str, Any]) -> str:
    return "\n".join(m["content"] for m in p["messages"] if m["role"] == "user")


def build_prompts(counts: dict[str, int], seed0: int = 0) -> list[dict[str, Any]]:
    """`counts[kind]` prompts per kind with distinct user text, from seeds seed0, seed0 + 1, ... (a seed whose prompt
    repeats earlier text is skipped, so a kind can come up short only when its templates are exhausted)."""
    out: list[dict[str, Any]] = []
    for kind, n in counts.items():
        seen: set[str] = set()
        got, seed, tries = 0, seed0, 0
        while got < n and tries < n * 12 + 50:
            tries += 1
            p = build_one(kind, seed)
            seed += 1
            key = user_text(p)
            if key in seen:
                continue
            seen.add(key)
            out.append(p)
            got += 1
    return out


def write_prompts(path: Path, prompts: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


__all__ = ["DEFAULT_COUNTS", "GENERAL_VERSION", "KINDS", "build_one", "build_prompts", "read_jsonl", "user_text", "write_prompts"]
