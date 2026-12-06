"""Send items to a chat endpoint and keep what came back, ungraded.

The request path is the probe suite's: `halo_planner.eval.backends.OpenAIBackend` (temperature 0, the given seed,
native `tools`), with more requests in flight because a full pass is about 17,000 requests per arm.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from halo_planner.probes.common import Item


def generate(backend, items: Sequence[Item], extra_tokens: int = 0) -> list[dict[str, Any]]:
    """One record per item, in order. A failed request is kept as a record with `error` set.

    `extra_tokens` is added to every item's cap: room for a model that writes reasoning before its answer
    (Muse Glimmer), where the server counts the reasoning against the cap."""
    from halo_planner.eval.backends import ChatRequest  # noqa: PLC0415 - lazy: needs the openai package only when run

    reqs = [ChatRequest(list(i.messages), "native", i.max_tokens + extra_tokens, i.tools) for i in items]
    results = backend.complete_batch(reqs) if reqs else []
    records = []
    for item, res in zip(items, results, strict=True):
        error = f"{type(res).__name__}: {res}" if isinstance(res, BaseException) else None
        calls = [] if error else [{"name": c.name, "arguments": c.arguments, "raw": c.raw_arguments} for c in res.tool_calls]
        records.append({
            "suite": item.suite, "id": item.id, "meta": item.meta, "messages": item.messages,
            "tools_offered": [t["function"]["name"] for t in item.tools or []],
            "max_tokens": item.max_tokens + extra_tokens,
            "response": "" if error else res.text, "tool_calls": calls, "error": error,
            "finish_reason": None if error else res.finish_reason,
            "input_tokens": 0 if error else res.input_tokens, "output_tokens": 0 if error else res.output_tokens,
        })  # fmt: skip
    return records


def make_backend(model: str, base_url: str, *, seed: int = 0, parallel: int = 256, family: str = "qwen",
                 reasoning: str | None = None, timeout: float = 900.0):  # fmt: skip
    from halo_planner.eval.backends import OpenAIBackend  # noqa: PLC0415

    return OpenAIBackend(model, base_url, "local", seed=seed, parallel=parallel, family=family, reasoning=reasoning, timeout=timeout)
