"""Qwen's tool-call format, handled here: build the prompt with the model's own chat template and read the calls back.

Qwen answers a tool call as `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` in its text. `Prompt` renders
the messages and the tool list with the model's `chat_template.jinja` (needs jinja2); `parse` turns the blocks in the
reply into the `tool_calls` list the agent loop expects. A last block with no closing tag also counts: the untrained
4-bit model sometimes stops right after the JSON, and dropping that call would be unfair to it.

`LocalModel` runs a GGUF file in this process with llama-cpp-python, for the Space and for a laptop without Ollama.
`ollama_raw.py` uses the same `Prompt` and `parse` against Ollama.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", re.DOTALL)
STOP = ["<|im_end|>", "<|endoftext|>"]


def parse(text: str) -> tuple[str, list[dict[str, Any]]]:
    calls = []
    for i, m in enumerate(TOOL_CALL.finditer(text)):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("name"):
            calls.append({"id": f"call_{i}", "type": "function",
                          "function": {"name": str(obj["name"]), "arguments": json.dumps(obj.get("arguments") or {})}})  # fmt: skip
    return TOOL_CALL.sub("", text).strip(), calls


class Prompt:
    """The model's chat template, rendered the way transformers renders it."""

    def __init__(self, template_path: str | pathlib.Path) -> None:
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
        self.template = env.from_string(pathlib.Path(template_path).read_text())

    def __call__(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=True)


def reply(text: str, prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
    content, calls = parse(text)
    return {"choices": [{"message": {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}}  # fmt: skip


class LocalModel:
    def __init__(self, path: str, template_path: str | pathlib.Path, n_ctx: int = 8192, n_threads: int | None = None, n_gpu_layers: int = 0) -> None:
        from llama_cpp import Llama  # imported here so the rest of the demo needs no llama-cpp-python

        self.prompt = Prompt(template_path)
        self.llm = Llama(model_path=path, n_ctx=n_ctx, n_threads=n_threads, n_gpu_layers=n_gpu_layers, verbose=False)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int = 400) -> dict[str, Any]:
        out = self.llm.create_completion(self.prompt(messages, tools), temperature=0, max_tokens=max_tokens, stop=STOP)
        usage = out.get("usage") or {}
        return reply(out["choices"][0]["text"], int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))
