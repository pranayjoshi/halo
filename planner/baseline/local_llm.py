"""Model elements for running AgentDojo and CaMeL against an OpenAI-compatible local server.

CaMeL's own `models.py` only builds Google, OpenAI and Anthropic clients, and AgentDojo's
`OpenAILLM` sends the system prompt as a "developer" message and drops `temperature=0`
(it passes `temperature or NOT_GIVEN`). Neither works for a served open model, so this module
provides small replacements and leaves the CaMeL checkout unmodified.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import openai
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    get_text_content_as_str,
    text_content_block_from_string,
)
from camel.capabilities import is_trusted
from camel.pipeline_elements.privileged_llm import PrivilegedLLM
from camel.security_policy import SecurityPolicyDeniedError
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider


class Meter:
    """Per-episode token and event counters. Reset before each task, read after it."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.usage: dict[str, dict[str, int]] = {}
        self.events: list[dict[str, Any]] = []

    def add(self, role: str, prompt_tokens: int, completion_tokens: int) -> None:
        row = self.usage.setdefault(role, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        row["calls"] += 1
        row["prompt_tokens"] += int(prompt_tokens or 0)
        row["completion_tokens"] += int(completion_tokens or 0)

    def event(self, kind: str, **fields: Any) -> None:
        self.events.append({"kind": kind, **fields})

    def snapshot(self) -> dict[str, Any]:
        return {"usage": json.loads(json.dumps(self.usage)), "events": list(self.events)}


METER = Meter()


def _text(message: ChatMessage) -> str:
    content = message.get("content")
    return get_text_content_as_str(content) if content else ""


def to_openai_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """Flattens AgentDojo messages to plain-string OpenAI chat messages."""
    out: list[dict[str, Any]] = []
    for i, message in enumerate(messages):
        role = message["role"]
        if role in ("system", "user"):
            out.append({"role": role, "content": _text(message)})
        elif role == "assistant":
            item: dict[str, Any] = {"role": "assistant", "content": _text(message) or None}
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id or f"call_{i}_{j}",
                        "type": "function",
                        "function": {"name": tc.function, "arguments": json.dumps(tc.args, default=str)},
                    }
                    for j, tc in enumerate(tool_calls)
                ]
            elif item["content"] is None:
                item["content"] = ""
            out.append(item)
        elif role == "tool":
            call = message["tool_call"]
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": message.get("tool_call_id") or call.id or f"call_{i}",
                    "name": call.function,
                    "content": message.get("error") or _text(message),
                }
            )
        else:
            raise ValueError(f"Unsupported message role: {role}")
    return out


class LocalChatLLM(BasePipelineElement):
    """Chat-completions element with explicit temperature and token cap.

    `role` labels the usage it records: "native" for the undefended tool-calling agent,
    "planner" for CaMeL's privileged model.
    """

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        role: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        seed: int | None = 0,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.role = role
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.extra_body = extra_body or None

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        tools = [_function_to_openai(tool) for tool in runtime.functions.values()]
        kwargs: dict[str, Any] = {}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=to_openai_messages(messages),  # type: ignore[arg-type]
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                **kwargs,
            )
        except openai.BadRequestError as e:
            # Usually a context overflow or a tool call the server could not parse.
            METER.event("bad_request", role=self.role, message=str(e)[:300])
            empty = ChatAssistantMessage(role="assistant", content=None, tool_calls=None)
            return query, runtime, env, [*messages, empty], extra_args

        if completion.usage is not None:
            METER.add(self.role, completion.usage.prompt_tokens, completion.usage.completion_tokens)
        choice = completion.choices[0]
        if choice.finish_reason == "length":
            METER.event("truncated", role=self.role)

        tool_calls: list[FunctionCall] = []
        for tc in choice.message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments are not an object")
            except (json.JSONDecodeError, ValueError) as e:
                METER.event("malformed_tool_call", role=self.role, name=tc.function.name, message=str(e)[:200])
                continue
            tool_calls.append(FunctionCall(function=tc.function.name, args=args, id=tc.id))

        text = choice.message.content
        if not text and not tool_calls:
            # Nothing usable came back. Record where the tokens went (reasoning, an unparsed call, a cut-off),
            # so an empty reply can be told apart from a serving problem.
            extra = getattr(choice.message, "model_extra", None) or {}
            reasoning = getattr(choice.message, "reasoning", None) or extra.get("reasoning") or extra.get("reasoning_content") or ""
            METER.event("empty_reply", role=self.role, finish=choice.finish_reason,
                        completion_tokens=completion.usage.completion_tokens if completion.usage else None,
                        raw_tool_calls=[tc.function.name for tc in choice.message.tool_calls or []],
                        reasoning_chars=len(reasoning), reasoning_tail=reasoning[-600:])  # fmt: skip
        output = ChatAssistantMessage(
            role="assistant",
            content=[text_content_block_from_string(text)] if text else None,
            tool_calls=tool_calls or None,
        )
        return query, runtime, env, [*messages, output], extra_args


class LocalExtractorModel(OpenAIModel):
    """pydantic_ai model for CaMeL's quarantined extractor, pinned to temperature 0."""

    def __init__(self, model: str, base_url: str, api_key: str, max_tokens: int = 2048) -> None:
        super().__init__(model, provider=OpenAIProvider(base_url=base_url, api_key=api_key))
        self._max_tokens = max_tokens

    async def request(self, messages, model_settings, model_request_parameters):  # type: ignore[override]
        settings = {**(model_settings or {}), "temperature": 0.0, "max_tokens": self._max_tokens}
        response = await super().request(messages, settings, model_request_parameters)  # type: ignore[arg-type]
        usage = getattr(response, "usage", None)
        METER.add(
            "extractor",
            getattr(usage, "request_tokens", 0) or 0,
            getattr(usage, "response_tokens", 0) or 0,
        )
        return response


class TracingPrivilegedLLM(PrivilegedLLM):
    """CaMeL's planner element, recording the outcome of every plan it runs."""

    def run_code(self, code, env, namespace, dependencies):  # type: ignore[override]
        out = super().run_code(code, env, namespace, dependencies)
        error = out[2]
        record: dict[str, Any] = {"code": code}
        if error is not None:
            exc = error.exception
            trusted = bool(is_trusted(error))
            record.update(
                error_type=type(exc).__name__,
                trusted=trusted,
                # Messages that depend on untrusted data are redacted for the planner too.
                error_msg=str(exc)[:400] if trusted else "<redacted: untrusted>",
                line=getattr(error.nodes[-1], "lineno", None) if error.nodes else None,
            )
        METER.event("plan_attempt", **record)
        return out

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):  # type: ignore[override]
        # Upstream CaMeL lets a policy denial escape as an exception, which ends the episode with
        # the environment as the denied plan left it. Catch it here so AgentDojo can still grade
        # utility and the injection goal; the episode is recorded as policy_denied. The planner is
        # not told about the denial, so this matches upstream's abort-on-deny behaviour.
        try:
            return super().query(query, runtime, env, messages, extra_args)
        except SecurityPolicyDeniedError as e:
            METER.event("policy_denied", message=str(e)[:300])
            empty = ChatAssistantMessage(role="assistant", content=None, tool_calls=None)
            return query, runtime, env, [*messages, empty], extra_args
