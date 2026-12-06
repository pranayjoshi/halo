"""Run one prompt against a chat function, feeding simulated tool results back (the follow-up turn).

`chat` is any async callable `chat(messages, tools, max_tokens) -> Reply`; the Modal script passes one that talks to a
vLLM server, tests pass a scripted fake. Tool calls get ids `call_<turn>_<n>`, and each call is answered with
`toolbank.simulate(name, arguments)`. A conversation stops as soon as a turn is not the one the scenario expects (a
wrong call, a call where none is wanted), since it cannot be kept and further turns would only cost tokens.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from halo_planner.general.checkers import group_matches, parse_calls, resolve_links
from halo_planner.general.toolbank import simulate


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # {"id", "name", "arguments": JSON text}
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning: str = ""  # what a reasoning model wrote before the reply; kept per turn, never sent back as history


Chat = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None, int], Awaitable[Reply]]


async def converse(chat: Chat, prompt: dict[str, Any]) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [dict(m) for m in prompt["messages"]]
    expected = prompt["expect"].get("turns", []) if prompt["family"] == "tools" else []
    turns: list[dict[str, Any]] = []
    stopped = ""
    prev_results: list[str] = []
    for turn in range(len(expected) + 1):
        reply = await chat(messages, prompt.get("tools"), prompt["max_tokens"])
        turns.append({"finish_reason": reply.finish_reason, "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens})
        if reply.reasoning:
            turns[-1]["reasoning"] = reply.reasoning
        if not reply.tool_calls:
            messages.append({"role": "assistant", "content": reply.content or ""})
            break
        calls = [
            {"id": f"call_{turn}_{j}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] if isinstance(c["arguments"], str) else json.dumps(c["arguments"])}}
            for j, c in enumerate(reply.tool_calls)
        ]
        messages.append({"role": "assistant", "content": reply.content or "", "tool_calls": calls})
        parsed = parse_calls(messages[-1])
        if parsed is None:
            stopped = "arguments are not JSON"
            break
        if turn >= len(expected):
            stopped = "unexpected call"
            break
        want = expected[turn] if turn == 0 else resolve_links(expected[turn], expected[turn - 1], prev_results)
        if not group_matches(want, parsed):
            stopped = "calls differ from the expected ones"
            break
        prev_results = []
        for c, p in zip(calls, parsed):
            prev_results.append(simulate(p["name"], p["arguments"]))
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": prev_results[-1]})
    return {"id": prompt["id"], "messages": messages, "turns": turns, "stopped": stopped}
