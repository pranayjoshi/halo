"""Chat with a model held by Ollama, building the prompt and reading the tool calls ourselves.

Ollama's own tool-call handling does not understand a Qwen model imported from safetensors ("failed to parse JSON"),
so this module renders the prompt with the model's chat template, sends it to Ollama's /api/generate in raw mode and
parses Qwen's `<tool_call>` blocks (both in local_llama.py). Needs jinja2.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from typing import Any

from local_llama import STOP, Prompt, reply


def make_chat(model: str, template_path: str, host: str = "http://127.0.0.1:11434", max_tokens: int = 400) -> Callable[..., dict[str, Any]]:
    prompt = Prompt(template_path)

    def chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        body = {"model": model, "prompt": prompt(messages, tools), "raw": True, "stream": False,
                "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 8192, "stop": STOP}}  # fmt: skip
        req = urllib.request.Request(host + "/api/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            out = json.loads(r.read())
        return reply(out.get("response") or "", out.get("prompt_eval_count") or 0, out.get("eval_count") or 0)

    return chat
