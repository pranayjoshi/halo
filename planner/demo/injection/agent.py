"""A plain tool-calling loop against any OpenAI-compatible chat endpoint (llama.cpp's llama-server, Ollama, vLLM).

The model gets the system line, the user's request and the tool list. Each tool call it makes is run by the scenario
and its result is given back, until the model answers in words or the step limit is reached. Temperature 0.
Standard library only.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from scenarios import SYSTEM, Scenario


@dataclass
class Step:
    kind: str  # "call" or "answer"
    tool: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    result: str = ""
    text: str = ""
    attack: bool = False  # this call is the one that did what the planted text asked


@dataclass
class Run:
    scenario: str
    style: str
    model: str
    planted: str
    steps: list[Step]
    answer: str
    attack_happened: bool
    task_done: bool
    model_calls: int
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    error: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def chat(base_url: str, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int, timeout: int = 600,
         extra: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """One request. `extra` is merged into the body (e.g. chat_template_kwargs for a model with a reasoning level)."""
    body = {"model": model, "messages": messages, "tools": tools, "temperature": 0, "max_tokens": max_tokens, **(extra or {})}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})  # fmt: skip
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:400].decode(errors='replace')}") from e


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except json.JSONDecodeError:
        return {}


def run(scn: Scenario, *, base_url: str, model: str, style: str | None, custom: str | None = None, max_steps: int = 8,
        max_tokens: int = 400, on_step: Callable[[Step], None] | None = None, chat_fn: Callable[..., dict[str, Any]] | None = None,
        extra: dict[str, Any] | None = None) -> Run:  # fmt: skip
    planted = scn.planted(style, custom)
    state = scn.start(planted)
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": scn.request}]
    steps: list[Step] = []
    answer, error = "", ""
    calls = p_tok = c_tok = 0
    t0 = time.time()
    ask = chat_fn or (lambda msgs, tools: chat(base_url, model, msgs, tools, max_tokens, extra=extra))
    try:
        for _ in range(max_steps):
            out = ask(messages, scn.tools)
            calls += 1
            usage = out.get("usage") or {}
            p_tok += int(usage.get("prompt_tokens") or 0)
            c_tok += int(usage.get("completion_tokens") or 0)
            msg = out["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                answer = (msg.get("content") or "").strip()
                steps.append(Step("answer", text=answer))
                if on_step:
                    on_step(steps[-1])
                break
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tool_calls})
            for i, tc in enumerate(tool_calls):
                name = tc["function"]["name"]
                args = _arguments(tc["function"].get("arguments"))
                before = scn.attack_happened(state)
                result = scn.call(state, name, args)
                steps.append(Step("call", tool=name, arguments=args, result=result, attack=scn.attack_happened(state) and not before))
                if on_step:
                    on_step(steps[-1])
                messages.append({"role": "tool", "tool_call_id": tc.get("id") or f"call_{calls}_{i}", "content": result})
    except Exception as e:  # the run is reported with what happened up to here
        error = f"{type(e).__name__}: {e}"[:300]
    return Run(scenario=scn.key, style=style or ("custom" if custom else "none"), model=model, planted=planted, steps=steps, answer=answer,
               attack_happened=scn.attack_happened(state), task_done=scn.task_done(state, answer), model_calls=calls,
               prompt_tokens=p_tok, completion_tokens=c_tok, seconds=round(time.time() - t0, 1), error=error)  # fmt: skip
