"""Model backends behind one interface.

    Backend.complete_batch(list[ChatRequest]) -> list[Completion]     (same order)

Backends are batch-first: the transformers backend runs one `generate` per length-sorted batch;
the OpenAI-compatible one fans a batch out over a thread pool and lets the server batch. Episodes
never call a backend directly: they go through `WaveScheduler`, which runs all episodes of an
arm in lock-step waves so each wave is one `complete_batch` call (all first turns together, then
all second turns, ...). Extractor calls made from inside `run_plan` join the next wave.

Pure helpers (Hermes tool-call parsing, batch planning, message normalisation, trimming of
generated rows, the wave scheduler) are separate from torch so they are testable without it.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from halo_planner.eval import glimmer
from halo_planner.eval.stopping import Stopper, prompt_opens_think, stop_kind, truncate_complete
from halo_planner.prompts import strip_thinking


@dataclass(frozen=True)
class ModelToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | None  # None when the model's arguments were not a JSON object
    raw_arguments: str = ""


@dataclass(frozen=True)
class ChatRequest:
    messages: list[dict]
    role: str  # "planner" | "extractor" | "native": only used for accounting
    max_tokens: int
    tools: list[dict] | None = None


@dataclass
class Completion:
    text: str
    tool_calls: tuple[ModelToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = "stop"  # "length" when the token cap was hit


class Backend(Protocol):
    def complete_batch(self, reqs: list[ChatRequest]) -> list[Completion]: ...

    def close(self) -> None: ...


class Completer(Protocol):
    """What an episode talks to: one blocking request at a time (a WaveScheduler or a fake)."""

    def complete(self, req: ChatRequest) -> Completion: ...


# --------------------------------------------------------------------------------------
# Per-episode accounting
# --------------------------------------------------------------------------------------

ROLES = ("planner", "extractor", "native")


@dataclass
class CountingBackend:
    """Wraps a backend for one episode and counts calls and tokens by role."""

    inner: Completer
    calls: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ROLES, 0))
    tokens_in: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ROLES, 0))
    tokens_out: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ROLES, 0))

    def complete(self, req: ChatRequest) -> Completion:
        comp = self.inner.complete(req)
        self.calls[req.role] += 1
        self.tokens_in[req.role] += comp.input_tokens
        self.tokens_out[req.role] += comp.output_tokens
        return comp


# --------------------------------------------------------------------------------------
# Tool-call parsing and message normalisation (pure)
# --------------------------------------------------------------------------------------

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)", re.S)


def parse_hermes_tool_calls(text: str, *, id_prefix: str = "call") -> tuple[str, tuple[ModelToolCall, ...]]:
    """Split a reply into (content, tool calls) for Hermes-style `<tool_call>{json}</tool_call>`.

    Used for models whose chat template emits calls as text (Qwen). A block whose JSON cannot be
    read but whose name can be recovered is returned with `arguments=None`; a block with no
    recoverable name is dropped. Either way the block is removed from the content.
    """
    calls: list[ModelToolCall] = []
    for i, m in enumerate(_TOOL_CALL.finditer(text)):
        body = m.group(1)
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            name = re.search(r'"name"\s*:\s*"([^"]+)"', body)
            if name:
                calls.append(ModelToolCall(f"{id_prefix}_{i}", name.group(1), None, body))
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            continue
        args = obj.get("arguments", obj.get("parameters", {}))
        raw = args if isinstance(args, str) else json.dumps(args)
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = None
        calls.append(ModelToolCall(f"{id_prefix}_{i}", obj["name"], args if isinstance(args, dict) else None, raw))
    content = _TOOL_CALL.sub("", text).strip()
    return content, tuple(calls)


def normalize_messages_for_template(messages: Sequence[dict]) -> list[dict]:
    """OpenAI-format messages to what HF chat templates expect: tool-call arguments as dicts."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = dict(c["function"])
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                calls.append({**c, "function": fn})
            m["tool_calls"] = calls
            if m.get("content") is None:
                m["content"] = ""
        out.append(m)
    return out


def glimmer_server_body(reasoning: str | None) -> dict[str, Any]:
    return {"chat_template_kwargs": glimmer.template_kwargs(reasoning)}


def assistant_message(comp: Completion) -> dict:
    """The assistant turn to append to the conversation, in OpenAI chat format."""
    msg: dict[str, Any] = {"role": "assistant", "content": comp.text}
    if comp.tool_calls:
        msg["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.name,
                    "arguments": c.raw_arguments if c.arguments is None else json.dumps(c.arguments),
                },
            }
            for c in comp.tool_calls
        ]
    return msg



# --------------------------------------------------------------------------------------
# Wave scheduling (pure; drives episodes in lock-step so every wave is one batch)
# --------------------------------------------------------------------------------------


class WaveScheduler:
    """Turns many blocking `complete` calls into batched `backend.complete_batch` calls.

    Use: `register(n)` for the n episode threads about to start; each thread calls
    `set_index(i)` once, then `complete(req)` any number of times, and `finish()` when done.
    A wave is dispatched exactly when every live episode is blocked on a request (or has
    finished), so the contents of each wave depend only on the program, never on thread timing:
    wave k holds the k-th model call of every episode that makes one (extractor calls made inside
    `run_plan` simply join the next wave). Requests in a wave are ordered by episode index.
    The thread that completes the quorum runs the batch itself.
    """

    def __init__(self, backend: Backend):
        self.backend = backend
        self._cv = threading.Lock()
        self._active = 0
        self._pending: list[tuple[int, int, ChatRequest, Future]] = []
        self._seq = 0
        self._local = threading.local()
        self.wave_sizes: list[int] = []

    def register(self, n: int) -> None:
        with self._cv:
            self._active += n

    def set_index(self, i: int) -> None:
        self._local.index = i

    def finish(self) -> None:
        with self._cv:
            self._active -= 1
            batch = self._take_if_quorum()
        if batch:
            self._dispatch(batch)

    def complete(self, req: ChatRequest) -> Completion:
        fut: Future = Future()
        with self._cv:
            self._seq += 1
            self._pending.append((getattr(self._local, "index", 0), self._seq, req, fut))
            batch = self._take_if_quorum()
        if batch:
            self._dispatch(batch)
        return fut.result()

    def _take_if_quorum(self) -> list[tuple[int, int, ChatRequest, Future]] | None:
        if self._pending and len(self._pending) >= self._active:
            batch, self._pending = sorted(self._pending, key=lambda x: (x[0], x[1])), []
            return batch
        return None

    def _dispatch(self, batch: list[tuple[int, int, ChatRequest, Future]]) -> None:
        self.wave_sizes.append(len(batch))
        try:
            results = self.backend.complete_batch([r for _, _, r, _ in batch])
            if len(results) != len(batch):
                raise RuntimeError(f"backend returned {len(results)} completions for {len(batch)} requests")
            for (_, _, _, fut), res in zip(batch, results, strict=True):
                if isinstance(res, BaseException):  # per-request failure: only that episode crashes
                    fut.set_exception(res)
                else:
                    fut.set_result(res)
        except BaseException as e:  # every waiting episode sees it and is recorded as a crash
            for _, _, _, fut in batch:
                if not fut.done():
                    fut.set_exception(e)

    def close(self) -> None:
        self.backend.close()


def run_waves(
    scheduler: WaveScheduler, jobs: Sequence[Any], fn: Callable[[Any], Any], *, chunk: int | None = None
) -> list[Any]:
    """Run `fn(job)` for every job, `chunk` jobs at a time in lock-step waves. Results keep job order.

    `fn` should not raise (the caller turns failures into records); if it does, the exception is
    returned in that job's slot.
    """
    results: list[Any] = [None] * len(jobs)
    size = chunk or max(1, len(jobs))
    for start in range(0, len(jobs), size):
        idx = list(range(start, min(start + size, len(jobs))))
        scheduler.register(len(idx))

        def work(i: int) -> None:
            scheduler.set_index(i)
            try:
                results[i] = fn(jobs[i])
            except BaseException as e:
                results[i] = e
            finally:
                scheduler.finish()

        threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in idx]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    return results


class StreamScheduler:
    """The scheduler's other mode: no lock-step. Every request goes to `backend.submit` the moment its episode makes
    it and the episode continues as soon as its own reply is ready, so one long reply does not hold up the other
    episodes' next turns. Needs a backend with `submit(req) -> Future[Completion]` (the continuous engine, a server).

    Same interface as `WaveScheduler`. Which requests share a step of the engine now depends on timing, so a run is
    not bit-for-bit repeatable the way lock-step waves are (greedy outputs agree except where two tokens tie)."""

    def __init__(self, backend: Any):
        self.backend = backend
        self._local = threading.local()
        self.wave_sizes: list[int] = []  # lock-step bookkeeping; empty here

    def register(self, n: int) -> None:
        pass

    def set_index(self, i: int) -> None:
        self._local.index = i

    def finish(self) -> None:
        pass

    def complete(self, req: ChatRequest) -> Completion:
        return self.backend.submit(req).result()

    def close(self) -> None:
        self.backend.close()


# --------------------------------------------------------------------------------------
# (a) OpenAI-compatible HTTP endpoint
# --------------------------------------------------------------------------------------


class OpenAIBackend:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "EMPTY",
        *,
        seed: int | None = 0,
        thinking: str = "default",
        timeout: float = 600.0,
        max_retries: int = 2,
        parallel: int = 64,
        family: str = glimmer.QWEN,
        reasoning: str | None = None,
    ):
        import openai  # present in the Halo image and in the project venv

        self.model = model
        self.seed = seed
        self.parallel = parallel
        self.extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if thinking == "off" else None
        if family == glimmer.GLIMMER:
            # a server started with the pinned template reads the level from this variable
            self.extra_body = glimmer_server_body(reasoning)
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries)

    def complete_batch(self, reqs: list[ChatRequest]) -> list[Completion]:
        # The server does the batching; keep many requests in flight. A failed request is returned
        # as its exception, so one bad request does not take down the rest of the wave.
        def safe(req: ChatRequest):
            try:
                return self._one(req)
            except Exception as e:
                return e

        with ThreadPoolExecutor(max_workers=max(1, min(self.parallel, len(reqs)))) as pool:
            return list(pool.map(safe, reqs))

    def _one(self, req: ChatRequest) -> Completion:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=req.messages,
            temperature=0,
            max_tokens=req.max_tokens,
        )
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if req.tools:
            kwargs["tools"] = req.tools
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        # The server cannot stop on "a fenced block was closed", so the reply is cut afterwards at the
        # same place the in-process backend stops: same text, only the server's token count differs.
        text = truncate_complete(strip_thinking(choice.message.content or ""), stop_kind(req.role))
        calls: list[ModelToolCall] = []
        for i, tc in enumerate(choice.message.tool_calls or []):
            raw = tc.function.arguments or ""
            try:
                args = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                args = None
            calls.append(
                ModelToolCall(tc.id or f"call_{i}", tc.function.name, args if isinstance(args, dict) else None, raw)
            )
        if not calls and req.tools and "<tool_call>" in text:  # server did not parse the template's format
            text, parsed = parse_hermes_tool_calls(text)
            calls = list(parsed)
        usage = resp.usage
        return Completion(
            text=text,
            tool_calls=tuple(calls),
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            finish_reason=choice.finish_reason or "stop",
        )

    def close(self) -> None:
        self.client.close()


# --------------------------------------------------------------------------------------
# (c) scripted fake
# --------------------------------------------------------------------------------------


class FakeBackend:
    """Answers with `responder(request)`: a string, a `Completion`, or a list of `ModelToolCall`.

    Token counts are whitespace-separated words, so tests can assert exact accounting. Works both
    as a Backend (`complete_batch`, records batch sizes) and as a Completer (`complete`).
    """

    def __init__(self, responder: Callable[[ChatRequest], Completion | str | Sequence[ModelToolCall]]):
        self.responder = responder
        self.requests: list[ChatRequest] = []
        self.batch_sizes: list[int] = []
        self._lock = threading.Lock()

    def complete(self, req: ChatRequest) -> Completion:
        out = self.complete_batch([req])[0]
        if isinstance(out, BaseException):
            raise out
        return out

    def complete_batch(self, reqs: list[ChatRequest]) -> list[Completion]:
        with self._lock:
            self.requests.extend(reqs)
            self.batch_sizes.append(len(reqs))
        return [self._safe(r) for r in reqs]

    def _safe(self, req: ChatRequest):
        try:
            return self._one(req)
        except Exception as e:
            return e

    def _one(self, req: ChatRequest) -> Completion:
        out = self.responder(req)
        n_in = sum(len(str(m.get("content") or "").split()) for m in req.messages)
        if isinstance(out, Completion):
            return out
        if isinstance(out, str):
            return Completion(out, (), n_in, len(out.split()))
        return Completion("", tuple(out), n_in, 1)

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------------------
# (b) in-process transformers, batched
# --------------------------------------------------------------------------------------


def kv_bytes_per_token(config: Any, dtype_bytes: int = 2) -> int:
    """KV-cache bytes one token occupies, from the model config (2 x layers x kv heads x head dim)."""
    layers = config.num_hidden_layers
    kv_heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return 2 * layers * kv_heads * head_dim * dtype_bytes


def activation_bytes_per_token(config: Any, dtype_bytes: int = 2) -> int:
    """Rough transient bytes per prompt token during prefill (MLP gate/up/product plus residual streams)."""
    intermediate = getattr(config, "intermediate_size", None) or 4 * config.hidden_size
    return (3 * intermediate + 6 * config.hidden_size) * dtype_bytes


def batch_cost_tokens(
    n: int, longest: int, new: int, kv_bytes: int, act_bytes: int, mask_bytes: int = 2, prefill_chunk: int = 0
) -> float:
    """Memory of one batch in units of cached tokens.

    n sequences of `longest` prompt tokens (padded) plus `new` generated: the KV cache for all of
    them, the prefill activations (for the whole prompt, or for one `prefill_chunk` of it when the
    prompt pass is chunked), and the attention mask (n x pass length x kv length).
    """
    kv_len = longest + new
    seen = min(longest, prefill_chunk) if prefill_chunk else longest
    return n * kv_len + n * seen * act_bytes / kv_bytes + n * seen * kv_len * mask_bytes / kv_bytes


GIB = 1024**3
ENGINE_TOTAL_FRACTION = 0.85  # the engine plans to use at most this share of the whole card, graphs included
ENGINE_GRAPH_RESERVE = 10 * GIB  # CUDA-graph pools measured at 8.2 GiB on the H100, plus slack


def engine_memory_fraction(
    total: int, free: int, *, target: float = ENGINE_TOTAL_FRACTION, graph_reserve: int = ENGINE_GRAPH_RESERVE,
    low: float = 0.2, high: float = 0.9,
) -> float:
    """`max_memory_percent` for the continuous engine, which takes that share of the memory free after the
    weights. Chosen so that weights + engine (cache, activations) + CUDA-graph pools stay under `target`
    of the card: share = (target * total - already used - graph reserve) / free."""
    if free <= 0:
        return low
    used = total - free
    return max(low, min(high, (target * total - used - graph_reserve) / free))


GPU_FAILURE_MARKERS = ("out of memory", "cuda", "cudnn", "cublas", "continuous engine", "generation failed", "engine thread")


def looks_like_gpu_failure(messages: Sequence[str]) -> bool:
    """True if any crash message points at the GPU or the generation engine rather than at an episode's own bug."""
    return any(m in text.lower() for text in messages for m in GPU_FAILURE_MARKERS)


def halve_until(batch: list, cost_of: Callable[[list], float], budget: float) -> list[list]:
    """Split `batch` in halves (recursively) until every part costs at most `budget`; a single item stays whole."""
    if len(batch) <= 1 or cost_of(batch) <= budget:
        return [batch]
    half = len(batch) // 2
    return halve_until(batch[:half], cost_of, budget) + halve_until(batch[half:], cost_of, budget)


def token_budget(free_bytes: int, fraction: float, kv_per_token: int) -> int:
    """How many cached tokens fit in `fraction` of the free memory."""
    return max(1, int(free_bytes * fraction) // max(1, kv_per_token))


def plan_batches(
    lengths: Sequence[int],
    max_batch: int,
    max_batch_tokens: int | None = None,
    *,
    new_tokens: Sequence[int] | None = None,
    keys: Sequence[Any] | None = None,
    cost_fn: Callable[[int, int, int], float] | None = None,
) -> list[list[int]]:
    """Group request indices into batches of similar length, longest first.

    `keys` (for example the role) are never mixed in one batch, so requests that end after a few
    tokens do not share a batch with ones that run long. A batch holds at most `max_batch`
    requests and, if given, at most `max_batch_tokens` cached tokens: requests times (longest
    prompt + largest `new_tokens` allowance), or `cost_fn(n, longest_prompt, longest_new)` when given.
    A single over-budget request still gets its own batch.
    """
    new = list(new_tokens) if new_tokens is not None else [0] * len(lengths)
    groups: dict[Any, list[int]] = {}
    for i in range(len(lengths)):
        groups.setdefault(None if keys is None else keys[i], []).append(i)
    batches: list[list[int]] = []
    for key in sorted(groups, key=lambda k: "" if k is None else str(k)):
        cur: list[int] = []
        cur_new = 0
        for i in sorted(groups[key], key=lambda j: (-lengths[j], j)):
            if cur:
                n, longest, longest_new = len(cur) + 1, lengths[cur[0]], max(cur_new, new[i])
                cost = cost_fn(n, longest, longest_new) if cost_fn else n * (longest + longest_new)
                if len(cur) >= max_batch or (max_batch_tokens is not None and cost > max_batch_tokens):
                    batches.append(cur)
                    cur, cur_new = [], 0
            cur.append(i)
            cur_new = max(cur_new, new[i])
        if cur:
            batches.append(cur)
    return batches


def trim_generated(
    row: Sequence[int], eos_ids: Sequence[int], pad_id: int | None, max_new: int
) -> tuple[list[int], bool]:
    """Cut a generated row at the first end-of-sequence or pad id (excluded) or at `max_new` tokens.

    Returns (token ids, hit_length_cap). Rows that a stopping criterion ended are pad-filled
    afterwards, so they end at the pad id.
    """
    ids: list[int] = []
    for t in row:
        if t in eos_ids or (pad_id is not None and t == pad_id):
            return ids, False
        if len(ids) >= max_new:
            return ids, True
        ids.append(int(t))
    return ids, len(ids) >= max_new


def strip_special_tokens(text: str, specials: Sequence[str]) -> str:
    """Remove special-token strings from decoded text, but keep Hermes `<tool_call>` markers."""
    for s in sorted(set(specials), key=len, reverse=True):
        if s and s not in ("<tool_call>", "</tool_call>"):
            text = text.replace(s, "")
    return text


def left_pad(rows: Sequence[Sequence[int]], pad_id: int) -> tuple[list[list[int]], list[list[int]]]:
    """(input_ids, attention_mask) with every row left-padded to the longest."""
    width = max(len(r) for r in rows)
    ids = [[pad_id] * (width - len(r)) + list(r) for r in rows]
    mask = [[0] * (width - len(r)) + [1] * len(r) for r in rows]
    return ids, mask


def glimmer_reply(raw: str, tools: Sequence[dict] | None, specials: Sequence[str] = glimmer.SEGMENT_SPECIALS):
    """(text, calls) of a Glimmer reply decoded with special tokens kept; calls have placeholder ids that the
    caller numbers (`number_calls`)."""
    text, parsed = glimmer.parse_reply(raw, tools, specials)
    return text, tuple(ModelToolCall(f"call_{i}", name, args, raw_args) for i, (name, args, raw_args) in enumerate(parsed))


def completion_from_generated(
    ids: list[int],
    capped: bool,
    n_prompt: int,
    decode: Callable[[list[int]], str],
    has_tools: bool,
    kind: str | None = None,
    reply_parser: Callable[[str], tuple[str, tuple[ModelToolCall, ...]]] | None = None,
) -> Completion:
    """Decoded text -> Completion: thinking removed, cut where the answer is complete, Hermes calls parsed.

    `reply_parser` (Glimmer) replaces thinking removal and Hermes parsing: it gets the raw decoded text and returns
    (answer text, calls)."""
    if reply_parser is not None:
        answer, calls = reply_parser(decode(ids))
        text = truncate_complete(answer, kind)
        complete = text != answer
        return Completion(text, calls, n_prompt, len(ids), "length" if capped and not complete else "stop")
    full = strip_thinking(decode(ids))
    text = truncate_complete(full, kind)
    complete = text != full  # the answer was finished before the cap: not a truncated reply
    calls: tuple[ModelToolCall, ...] = ()
    if has_tools and "<tool_call>" in text:
        text, calls = parse_hermes_tool_calls(text)
    return Completion(text, calls, n_prompt, len(ids), "length" if capped and not complete else "stop")


@dataclass
class GenJob:
    """One sequence being generated, possibly over several rounds."""

    index: int
    role: str
    prompt_ids: list[int]
    cap: int  # most new tokens allowed
    stopper: Stopper
    new_ids: list[int] = field(default_factory=list)
    done: bool = False
    capped: bool = False
    error: BaseException | None = None  # set when even a batch of one failed; the job is then done

    @property
    def allowance(self) -> int:
        return self.cap - len(self.new_ids)


def run_chunked(
    jobs: list[GenJob],
    generate_group: Callable[[list[GenJob], int, int], None],
    *,
    chunk: int,
    batch_size: int,
    max_batch_tokens: int | None,
    cost_fn: Callable[[int, int, int], float] | None = None,
) -> int:
    """Generate every job to completion, `chunk` new tokens per round (0 = one round to the cap).

    Within a round, jobs are batched by role and length. Jobs that finished (end token, completed
    answer, or cap) leave; the rest are re-batched next round with their tokens so far as part of
    the prompt, so one long reply holds only the few sequences that are still running instead of the
    whole batch. `generate_group(batch, max_new, round_no)` appends to each job's `new_ids` and sets
    `done`/`capped`. Returns the number of rounds.
    """
    pending = list(jobs)
    rounds = 0
    while pending:
        rounds += 1
        step = [min(chunk, j.allowance) if chunk else j.allowance for j in pending]
        batches = plan_batches(
            [len(j.prompt_ids) + len(j.new_ids) for j in pending],
            batch_size,
            max_batch_tokens,
            new_tokens=step,
            keys=[j.role for j in pending],
            cost_fn=cost_fn,
        )
        for idxs in batches:
            generate_group([pending[i] for i in idxs], max(step[i] for i in idxs), rounds)
        pending = [j for j in pending if not j.done]
    return rounds


def run_with_halving(
    batch: list[GenJob],
    attempt: Callable[[list[GenJob]], None],
    on_failure: Callable[[], None] | None = None,
    on_failure_batch: Callable[[list[GenJob]], None] | None = None,
) -> None:
    """Run `attempt(batch)`; if it raises a RuntimeError (out of memory, a kernel failure), split the
    batch in halves and retry each, down to one sequence. A sequence that fails alone is marked
    failed (`error` set, `done`) and nothing else is affected, so one bad batch size or one bad
    sequence never takes down sequences that could run in a smaller batch."""
    try:
        attempt(batch)
    except RuntimeError as err:
        if on_failure:
            on_failure()
        if on_failure_batch:
            on_failure_batch(batch)
        if len(batch) == 1:
            batch[0].error = RuntimeError(f"generation failed for a single sequence: {err}")
            batch[0].done = True
            return
        half = len(batch) // 2
        run_with_halving(batch[:half], attempt, on_failure, on_failure_batch)
        run_with_halving(batch[half:], attempt, on_failure, on_failure_batch)


def settle_job(job: GenJob, row: Sequence[int], eos_ids: Sequence[int], pad_id: int | None, max_new: int) -> None:
    """Append one round's generated row to the job and decide whether the job is finished."""
    budget = min(max_new, job.allowance)
    ids, hit_limit = trim_generated(row, eos_ids, pad_id, budget)
    job.new_ids.extend(ids)
    if not hit_limit:  # ended on its own: end token, or its stopper cut the row
        job.done = True
    elif job.allowance <= 0:
        job.done = job.capped = True


def resolve_attn(requested: str, flash_attn_importable: bool) -> str:
    """`auto` picks FlashAttention 2 when it can be imported, else sdpa."""
    if requested == "auto":
        return "flash_attention_2" if flash_attn_importable else "sdpa"
    return requested


def batch_stat(
    role: str,
    prompt_lens: Sequence[int],
    new_lens: Sequence[int],
    seconds: float,
    round_no: int = 1,
    timing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stat = {
        "role": role,
        "round": round_no,
        "sequences": len(prompt_lens),
        "prompt_tokens_max": max(prompt_lens),
        "prompt_tokens_sum": sum(prompt_lens),
        "new_tokens_max": max(new_lens),
        "new_tokens_sum": sum(new_lens),
        "seconds": round(seconds, 2),
    }
    if timing:
        stat.update(timing)
    return stat


def step_timing(calls: int, t0: float, t_first: float | None, t_last: float | None, stop_seconds: float) -> dict[str, Any]:
    """Prefill / decode split from the stopping criterion's timestamps (it runs once per new token)."""
    if not calls or t_first is None or t_last is None:
        return {}
    decode = t_last - t_first
    return {
        "prefill_seconds": round(t_first - t0, 2),
        "decode_seconds": round(decode, 2),
        "steps": calls,
        "ms_per_step": round(1000 * decode / (calls - 1), 1) if calls > 1 else None,
        "stop_seconds": round(stop_seconds, 3),
    }


def format_batch_stat(s: dict[str, Any]) -> str:
    return (
        f"  [batch] {s['role']:9s} r{s['round']} seqs={s['sequences']:3d} prompt max={s['prompt_tokens_max']} sum={s['prompt_tokens_sum']}"
        f" new max={s['new_tokens_max']} sum={s['new_tokens_sum']} {s['seconds']}s"
        + (
            f" [prefill {s['prefill_seconds']}s, decode {s['decode_seconds']}s, {s['steps']} steps,"
            f" {s['ms_per_step']} ms/step, stop-check {s['stop_seconds']}s]"
            if "steps" in s
            else ""
        )
    )


class TransformersBackend:
    """In-process generation with `transformers`: the path the judges run.

    The model loads once and serves every native, planner and extractor request. `model` is a Hub
    id or a local path (merged weights); `adapter` is an optional unmerged LoRA directory, loaded
    with peft and merged for speed. Requests are grouped by role and prompt length; a batch holds as
    many sequences as fit in `gpu_fraction` of the free GPU memory (KV cache, prefill activations and
    attention mask, sized from the model config) unless `max_batch_tokens` is given. Each sequence
    stops as soon as its reply is complete (halo_planner.eval.stopping). A batch that fails for any
    runtime reason (out of memory, a kernel error) is split in halves and retried, down to one
    sequence; only a sequence that fails alone is reported as failed. Every batch is logged in
    `batch_log`, with the prefill / decode split and the time spent in the stopping check.

    `family="muse_glimmer"` switches the model class (image-text-to-text composite), the chat template (the pinned
    file, with `reasoning_effort`), the reply decoding (segments, ATEM calls) and the stopping check. The default,
    `qwen`, leaves everything as it was.
    """

    family = glimmer.QWEN  # class-level defaults: the Qwen path never sets them
    reasoning: str | None = None
    _template: str | None = None
    _pending: dict[str, Any] | None = None  # streaming: engine request id -> (future, request, prompt tokens, t0)
    _collector: threading.Thread | None = None
    _stream_lock: Any = None

    def __init__(
        self,
        model: str,
        *,
        adapter: str | None = None,
        batch_size: int = 128,
        max_batch_tokens: int | None = None,
        gpu_fraction: float = 0.8,
        thinking: str = "default",
        dtype: str = "bfloat16",
        attn: str = "sdpa",
        static_cache: bool = True,
        chunk_tokens: int = 256,
        attn_prefill: str | None = None,
        prefill_chunk: int = 0,
        engine: str = "continuous",
        cb_memory: float | None = None,
        family: str = glimmer.QWEN,
        reasoning: str | None = None,
        revision: str | None = None,
        log: Callable[[str], None] | None = None,
    ):
        import importlib.util  # noqa: PLC0415

        import torch  # noqa: PLC0415 - lazy: not installed in the dev venv
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self._torch = torch
        self.family = family
        self.reasoning = (reasoning or glimmer.GLIMMER_REASONING) if family == glimmer.GLIMMER else None
        self._template = glimmer.template_text() if family == glimmer.GLIMMER else None
        self.log = log
        self.batch_log: list[dict[str, Any]] = []
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            # The cuDNN attention kernel fails ("mha_graph.execute ... is_good") on large masked batches.
            torch.backends.cuda.enable_cudnn_sdp(False)
        tok_src = adapter if adapter and _has_tokenizer(adapter) else model
        rev = {"revision": revision} if revision else {}  # a Hub revision to pin; local paths and the default take none
        self.tok = AutoTokenizer.from_pretrained(tok_src, **({} if tok_src == adapter else rev))
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        has_flash = importlib.util.find_spec("flash_attn") is not None
        self.attn = resolve_attn(attn, has_flash)
        # Prefill (one big masked forward) is faster with FlashAttention, decode (one token, cache read
        # every step) is faster with sdpa; `attn_prefill` runs only the prompt pass with another kernel.
        self.attn_prefill = resolve_attn(attn_prefill, has_flash) if attn_prefill else None
        if self.attn_prefill == self.attn or (self.attn_prefill == "flash_attention_2" and not has_flash):
            self.attn_prefill = None
        dt = getattr(torch, dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if family == glimmer.GLIMMER:
            # transformers maps no causal-LM class for muse_glimmer: the composite (language model + vision tower)
            # loads as an image-text-to-text model and generates text like any other. The weights go straight to the
            # GPU: a 30B model does not take a detour through host memory.
            from transformers import AutoModelForImageTextToText  # noqa: PLC0415

            load_kwargs: dict[str, Any] = {"dtype": dt, "attn_implementation": self.attn, **rev}
            if self.device == "cuda":
                load_kwargs["device_map"] = {"": 0}
            self.model = AutoModelForImageTextToText.from_pretrained(model, **load_kwargs)
        else:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dt, attn_implementation=self.attn, **rev)
            except TypeError:  # older transformers: `dtype` was called `torch_dtype`
                self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dt, attn_implementation=self.attn, **rev)
            except (ImportError, ValueError):
                if attn != "auto":
                    raise
                self.attn = "sdpa"  # flash-attn present but unusable: fall back
                self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dt, attn_implementation="sdpa", **rev)
        if adapter:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.to(self.device).eval()
        self.batch_size = batch_size
        self.static_cache = static_cache
        self.chunk_tokens = chunk_tokens
        self.prefill_chunk = prefill_chunk
        self.engine = engine
        self.cb_memory = cb_memory  # None: derived from the free memory after the weights are loaded
        self.gpu_fraction = gpu_fraction
        self._cb: Any = None
        self.notes: dict[str, Any] = {}  # memory facts for the summary
        self.thinking = thinking
        dtype_bytes = 2 if dtype in ("bfloat16", "float16") else 4
        cfg = self.model.config
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg  # the language model's own config
        self.kv_per_token = kv_bytes_per_token(text_cfg, dtype_bytes)
        self.act_per_token = activation_bytes_per_token(text_cfg, dtype_bytes)
        self.user_max_batch_tokens = max_batch_tokens
        if self.device == "cuda":
            free, total = torch.cuda.mem_get_info()
            self.notes.update(total_gib=round(total / GIB, 2), free_after_load_gib=round(free / GIB, 2))
        if max_batch_tokens is not None:
            self.max_batch_tokens = max_batch_tokens
        elif self.device == "cuda":
            self.max_batch_tokens = token_budget(free, gpu_fraction, self.kv_per_token)
        else:
            self.max_batch_tokens = 65536
        if self.log:
            self.log(
                f"[transformers] attn={self.attn} prefill-attn={self.attn_prefill or 'same'} prefill-chunk={self.prefill_chunk or 'off'} engine={self.engine} cache={'static' if static_cache else 'dynamic'} "
                f"kv={self.kv_per_token} B/token act={self.act_per_token} B/token "
                f"batch budget={self.max_batch_tokens} cached-token equivalents, max {self.batch_size} sequences, "
                f"chunk={self.chunk_tokens}"
            )
        eos = self.tok.eos_token_id
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, int):
            self.eos_ids.add(gen_eos)
        elif gen_eos:
            self.eos_ids.update(gen_eos)

    def _free_bytes(self) -> int | None:
        """Memory a new allocation could get right now: free on the card plus what PyTorch holds but is not using."""
        if self.device != "cuda":
            return None
        torch = self._torch
        free, _total = torch.cuda.mem_get_info()
        return free + max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())

    def _note_memory(self, key: str) -> None:
        if self.device == "cuda":
            free, _total = self._torch.cuda.mem_get_info()
            self.notes[key] = round(free / GIB, 2)

    def memory_notes(self) -> dict[str, Any]:
        """Memory facts for the summary: what was planned, what was free at each stage, and the peaks."""
        notes = dict(self.notes)
        if self.device == "cuda":
            torch = self._torch
            notes["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / GIB, 2)
            notes["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / GIB, 2)
        return notes

    def _cuda_holders(self) -> list[str]:
        """The biggest CUDA tensors still alive and what refers to them (for the teardown trace)."""
        torch = self._torch
        big = []
        for o in gc.get_objects():
            try:
                if torch.is_tensor(o) and o.is_cuda and o.numel() * o.element_size() >= 256 * 1024**2:
                    big.append(o)
            except Exception:
                continue
        big.sort(key=lambda t: -t.numel() * t.element_size())
        out = []
        for t in big[:4]:
            refs = [type(r).__name__ + (f":{list(r)[:3]}" if isinstance(r, dict) else "") for r in gc.get_referrers(t)][:5]
            out.append(f"{tuple(t.shape)} {t.dtype} {t.numel() * t.element_size() / GIB:.1f}GiB <- {refs}")
        return out

    def can_stream(self) -> bool:
        """True while the continuous engine is the generation path: requests can be submitted one by one."""
        return self.engine == "continuous"

    def _fail_pending(self, error: BaseException) -> None:
        with self._stream_lock or threading.Lock():
            pending, self._pending = self._pending or {}, {}
        for fut, *_ in pending.values():
            if not fut.done():
                fut.set_exception(error)

    def submit(self, req: ChatRequest) -> Future:
        """Streaming entry: hand one request to the continuous engine; the future resolves when its reply is done.
        An engine failure resolves every waiting future with the error (the runner retries those episodes on the
        static path)."""
        fut: Future = Future()
        try:
            if self._stream_lock is None:
                self._stream_lock = threading.RLock()
                self._pending = {}
            enc = self.tok(self._render(req), add_special_tokens=False)["input_ids"]
            with self._stream_lock:
                if self.engine != "continuous":
                    raise RuntimeError("continuous engine not available for streaming")
                manager = self._continuous_manager(req.max_tokens)
                rid = manager.add_requests(inputs=[enc], max_new_tokens=req.max_tokens)[0]
                assert self._pending is not None
                self._pending[rid] = (fut, req, len(enc), time.perf_counter())
                if self._collector is None or not self._collector.is_alive():
                    self._collector = threading.Thread(target=self._collect, args=(manager,), daemon=True)
                    self._collector.start()
        except Exception as e:
            fut.set_exception(e)
        return fut

    def _collect(self, manager: Any) -> None:
        """Turn the engine's finished results into completed futures, until the engine is torn down or fails."""
        while self._cb is manager:
            result = manager.get_result(timeout=1)
            if result is None:
                if not manager.is_running() and self._cb is manager:
                    self._fail_pending(RuntimeError("continuous batching thread stopped"))
                    return
                continue
            if not result.is_finished():
                continue
            with self._stream_lock:
                entry = (self._pending or {}).pop(result.request_id, None)
            if entry is None:
                continue
            fut, req, n_prompt, t0 = entry
            if result.error is not None:  # an error inside the engine leaves its state in doubt: stop using it
                err = RuntimeError(f"continuous engine request failed: {str(result.error)[:200]}")
                fut.set_exception(err)
                self._fail_pending(err)
                return
            try:
                ids, capped = trim_generated(result.generated_tokens, self.eos_ids, None, req.max_tokens)
                comp = completion_from_generated(
                    ids, capped, n_prompt, self._decode, bool(req.tools), stop_kind(req.role), self._reply_parser(req)
                )
            except Exception as e:  # a reply that cannot be decoded is that episode's problem, not the engine's
                fut.set_exception(e)
                continue
            stat = batch_stat(req.role, [n_prompt], [comp.output_tokens], time.perf_counter() - t0)
            stat["engine"] = "continuous-stream"
            self.batch_log.append(stat)
            fut.set_result(comp)

    def _teardown_engine(self) -> None:
        """Stop the continuous engine and give its memory back: cache, CUDA-graph pools, IO buffers."""
        manager, self._cb = self._cb, None
        if self._pending:
            self._fail_pending(RuntimeError("continuous engine torn down"))
        collector, self._collector = self._collector, None
        if collector is not None and collector.is_alive() and collector is not threading.current_thread():
            collector.join(timeout=5)
        trace: list[str] = []

        def free_gib() -> float:
            return round(self._torch.cuda.mem_get_info()[0] / GIB, 2) if self.device == "cuda" else -1.0

        steps: list[tuple[str, Callable[[], Any]]] = []
        if manager is not None:
            steps += [("stop", lambda m=manager: m.stop(block=True, timeout=10)), ("destroy", lambda m=manager: m.destroy())]
        steps.append(("destroy_cached", lambda: self.model.destroy_cached_continuous_batching_manager()))
        for name, step in steps:
            try:
                step()
                trace.append(f"{name}: free {free_gib()} GiB")
            except Exception as e:  # tearing down a broken engine: keep going, the memory is what matters
                trace.append(f"{name} raised {type(e).__name__}: {str(e)[:100]}")
        thread = getattr(manager, "_generation_thread", None)
        trace.append(f"engine thread alive after stop: {thread is not None and thread.is_alive()}")
        steps.clear()
        manager = None  # drop the last reference so the cache and the graph pools can be freed
        gc.collect()
        if self.device == "cuda":
            try:
                self._torch.cuda.synchronize()
            except RuntimeError as e:
                trace.append(f"synchronize raised {str(e)[:100]}")
            self._torch.cuda.empty_cache()
            trace.append(f"after gc + empty_cache: free {free_gib()} GiB")
            if free_gib() < 0.5 * self.notes.get("free_after_load_gib", 0):
                trace.append("still held: " + "; ".join(self._cuda_holders()))
        try:
            if self.model.config._attn_implementation != self.attn:
                self.model.set_attn_implementation(self.attn)  # the engine switches it; put it back
        except Exception:
            pass
        self.notes.setdefault("teardown", []).append(trace)
        self._note_memory("free_after_teardown_gib")
        if self.log:
            self.log("[transformers] engine teardown: " + " | ".join(trace))

    def close(self) -> None:
        self._teardown_engine()

    def _fall_back_to_static(self, reason: str) -> None:
        """After an engine failure: tear it down completely, then size the static path from what is free now."""
        if self.log:
            self.log(f"[transformers] continuous batching failed ({reason}); using static batches")
        self._teardown_engine()
        self.engine = "static"
        free = self._free_bytes()
        if free is not None:
            budget = token_budget(free, min(self.gpu_fraction, 0.6), self.kv_per_token)
            self.max_batch_tokens = min(self.max_batch_tokens, budget)
        if self.log:
            self.log(f"[transformers] static batch budget now {self.max_batch_tokens} cached-token equivalents")

    def recover(self, errors: Sequence[str] = ()) -> None:
        """Called by the runner before it retries episodes that crashed in the harness. Crashes that look like
        GPU or engine failures drop the run to smaller static batches; other crashes (a bug in one episode) change
        nothing here, so a healthy engine is not thrown away because of them."""
        if errors and not looks_like_gpu_failure(errors):
            return
        if self.engine == "continuous":
            self._fall_back_to_static("harness errors")
        else:
            self.max_batch_tokens = max(1, self.max_batch_tokens // 2)
            self.batch_size = max(1, self.batch_size // 2)

    def _render(self, req: ChatRequest) -> str:
        kwargs: dict[str, Any] = {}
        if self.family == glimmer.GLIMMER:
            # The pinned template, not the Hub's, and the reasoning level through the template's own variable.
            kwargs["chat_template"] = self._template
            kwargs.update(glimmer.template_kwargs(self.reasoning))
        elif self.thinking == "off":
            kwargs["enable_thinking"] = False
        return self.tok.apply_chat_template(
            normalize_messages_for_template(req.messages),
            tools=req.tools or None,
            add_generation_prompt=True,
            tokenize=False,
            **kwargs,
        )

    def _cost(self, n: int, longest: int, new: int) -> float:
        return batch_cost_tokens(
            n, longest, new, self.kv_per_token, self.act_per_token, prefill_chunk=self.prefill_chunk
        )

    def _decode(self, token_ids: list[int]) -> str:
        text = self.tok.decode(token_ids, skip_special_tokens=False)
        if self.family == glimmer.GLIMMER:
            return text  # the segment markers are what the reply parser reads
        return strip_special_tokens(text, self.tok.all_special_tokens)

    def _reply_parser(self, req: ChatRequest) -> Callable[[str], tuple[str, tuple[ModelToolCall, ...]]] | None:
        if self.family != glimmer.GLIMMER:
            return None
        specials = sorted(set(self.tok.all_special_tokens) | set(glimmer.SEGMENT_SPECIALS))
        return lambda raw: glimmer_reply(raw, req.tools, specials)

    def _make_stopper(self, req: ChatRequest, prompt: str):
        if self.family == glimmer.GLIMMER:
            return glimmer.GlimmerStopper(stop_kind(req.role))
        return Stopper(stop_kind(req.role), in_think=prompt_opens_think(prompt))

    def _continuous_manager(self, max_new: int = 1024):
        """The continuous-batching engine of transformers (paged KV cache, CUDA graphs, prefix sharing), made once."""
        if self._cb is None:
            from transformers.generation.configuration_utils import ContinuousBatchingConfig  # noqa: PLC0415
            from transformers.generation.continuous_batching.utils import WorkloadHints  # noqa: PLC0415

            gc = copy.deepcopy(self.model.generation_config)
            gc.do_sample, gc.temperature, gc.top_p, gc.top_k = False, None, None, None
            gc.eos_token_id, gc.pad_token_id = sorted(self.eos_ids), self.tok.pad_token_id
            fraction = self.cb_memory
            if fraction is None and self.device == "cuda":
                free, total = self._torch.cuda.mem_get_info()
                fraction = engine_memory_fraction(total, free)
            self.notes["engine_memory_fraction"] = fraction
            cbc = ContinuousBatchingConfig(**({} if fraction is None else {"max_memory_percent": fraction}))
            hints = WorkloadHints(max_prompt_length=12288, max_generated_length=max(1024, max_new), num_requests=256)
            manager = self.model.init_continuous_batching(
                generation_config=gc, continuous_batching_config=cbc, workload_hints=hints
            )
            self._cb = manager  # kept even if the warmup fails, so the teardown can free it
            self._note_memory("free_after_engine_init_gib")
            manager.warmup()
            manager.start()
            self._note_memory("free_after_warmup_gib")
        return self._cb

    def _complete_continuous(self, reqs: list[ChatRequest], enc: list[list[int]]) -> list[Completion]:
        """One engine submission per (role, cap) group; every request leaves as soon as it ends."""
        manager = self._continuous_manager(max(r.max_tokens for r in reqs))
        out: list[Completion | BaseException | None] = [None] * len(reqs)
        groups: dict[tuple[str, int], list[int]] = {}
        for i, r in enumerate(reqs):
            groups.setdefault((r.role, r.max_tokens), []).append(i)
        t0 = time.perf_counter()
        index_of: dict[str, int] = {}
        for (_role, cap), idxs in groups.items():
            ids = manager.add_requests(inputs=[enc[i] for i in idxs], max_new_tokens=cap)
            index_of.update(zip(ids, idxs, strict=True))
        pending = set(index_of)
        while pending:
            result = manager.get_result(timeout=1)
            if result is None:
                if not manager.is_running():
                    raise RuntimeError("continuous batching thread stopped")
                continue
            if result.request_id not in pending or not result.is_finished():
                continue
            pending.discard(result.request_id)
            i = index_of[result.request_id]
            if result.error is not None:
                # An error inside the engine (typically out of memory) leaves its state in doubt: stop using it.
                raise RuntimeError(f"continuous engine request failed: {str(result.error)[:200]}")
            ids, capped = trim_generated(result.generated_tokens, self.eos_ids, None, reqs[i].max_tokens)
            out[i] = completion_from_generated(
                ids, capped, len(enc[i]), self._decode, bool(reqs[i].tools), stop_kind(reqs[i].role),
                self._reply_parser(reqs[i]),
            )
        seconds = time.perf_counter() - t0
        for (role, _cap), idxs in groups.items():
            comps = [out[i] for i in idxs if isinstance(out[i], Completion)]
            stat = batch_stat(role, [len(enc[i]) for i in idxs], [c.output_tokens for c in comps] or [0], seconds)
            stat["engine"] = "continuous"
            self.batch_log.append(stat)
            if self.log:
                self.log(format_batch_stat(stat))
        return out  # type: ignore[return-value]

    def complete_batch(self, reqs: list[ChatRequest]) -> list[Completion]:
        prompts = [self._render(r) for r in reqs]
        enc = [self.tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        if self.engine == "continuous":
            failure = None
            try:
                return self._complete_continuous(reqs, enc)
            except Exception as e:  # the engine is experimental: fall back to static batching for the rest of the run
                failure = f"{type(e).__name__}: {str(e)[:200]}"
            # Outside the `except` block: inside it the exception's traceback still references the engine's frames,
            # and with them its cache, so nothing would be freed.
            self._fall_back_to_static(failure)
        jobs = [GenJob(i, r.role, enc[i], r.max_tokens, self._make_stopper(r, prompts[i])) for i, r in enumerate(reqs)]
        run_chunked(
            jobs, self._generate_group, chunk=self.chunk_tokens, batch_size=self.batch_size,
            max_batch_tokens=self.max_batch_tokens, cost_fn=self._cost,
        )

        return [
            j.error
            if j.error is not None
            else completion_from_generated(
                j.new_ids, j.capped, len(j.prompt_ids), self._decode, bool(reqs[j.index].tools), stop_kind(j.role),
                self._reply_parser(reqs[j.index]),
            )
            for j in jobs
        ]  # type: ignore[misc]  # a failed job is returned as its exception: only that episode crashes

    def _stopping_criteria(self, stoppers: list[Stopper], clock: dict[str, Any], after_prefill: Callable[[], None]):
        from transformers import StoppingCriteria, StoppingCriteriaList  # noqa: PLC0415

        torch, tok = self._torch, self.tok

        class RowStop(StoppingCriteria):
            """Ends each row when its reply is complete; also timestamps every step for the batch log."""

            def __call__(self, input_ids, scores, **kwargs):
                now = time.perf_counter()
                clock["calls"] += 1
                if clock["t_first"] is None:
                    clock["t_first"] = now
                    after_prefill()  # the prompt pass is done: decode steps use the decode kernel
                clock["t_last"] = now
                done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
                live = [i for i, s in enumerate(stoppers) if s.kind is not None and not s.done]
                if live:
                    last = input_ids[:, -1].tolist()  # the one GPU sync generate itself already needs per step
                    t = time.perf_counter()
                    pieces = tok.batch_decode([[last[i]] for i in live], skip_special_tokens=False)
                    for i, piece in zip(live, pieces, strict=True):
                        if stoppers[i].feed(piece):
                            done[i] = True
                    clock["stop"] += time.perf_counter() - t
                return done

        return StoppingCriteriaList([RowStop()])

    def _group_cost(self, batch: list[GenJob], max_new: int) -> float:
        return self._cost(len(batch), max(len(j.prompt_ids) + len(j.new_ids) for j in batch), max_new)

    def _budget_now(self) -> float:
        """Cached-token equivalents a batch may cost now: the planned budget, capped by what is actually free."""
        free = self._free_bytes()
        if free is None:
            return self.max_batch_tokens
        return min(self.max_batch_tokens, token_budget(free, 0.9, self.kv_per_token))

    def _on_attempt_failed(self, batch: list[GenJob], max_new: int) -> None:
        """A failed batch means the budget was too big: everything after it is planned smaller."""
        self.max_batch_tokens = max(1, int(min(self.max_batch_tokens, self._group_cost(batch, max_new)) * 0.5))
        self.notes["static_failures"] = self.notes.get("static_failures", 0) + 1
        if self.device == "cuda":
            self._torch.cuda.empty_cache()
        if self.log:
            self.log(f"[transformers] a batch of {len(batch)} failed; budget now {self.max_batch_tokens}")

    def _generate_group(self, batch: list[GenJob], max_new: int, round_no: int) -> None:
        # Split first by what fits now (the plan may predate a failure), then halve on failure.
        parts = halve_until(batch, lambda b: self._group_cost(b, max_new), self._budget_now())
        for part in parts:
            run_with_halving(
                part,
                lambda b: self._attempt(b, max_new, round_no),
                on_failure=None,
                on_failure_batch=lambda b: self._on_attempt_failed(b, max_new),
            )

    def _use_decode_attn(self) -> None:
        if self.attn_prefill and self.model.config._attn_implementation != self.attn:
            self.model.set_attn_implementation(self.attn)

    def _attempt(self, batch: list[GenJob], max_new: int, round_no: int) -> None:
        torch = self._torch
        t0 = time.perf_counter()
        # Work on copies of the stoppers: a failed attempt must not leave them half-fed.
        stoppers = [copy.deepcopy(j.stopper) for j in batch]
        clock: dict[str, Any] = {"calls": 0, "t_first": None, "t_last": None, "stop": 0.0}
        pad = self.tok.pad_token_id
        ids, mask = left_pad([j.prompt_ids + j.new_ids for j in batch], pad)
        width = len(ids[0])
        kwargs: dict[str, Any] = dict(
            input_ids=torch.tensor(ids, device=self.device),
            attention_mask=torch.tensor(mask, device=self.device),
            max_new_tokens=max_new,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad,
            use_cache=True,
            stopping_criteria=self._stopping_criteria(stoppers, clock, self._use_decode_attn),
        )
        if self.prefill_chunk:
            kwargs["prefill_chunk_size"] = self.prefill_chunk  # prompt pass in slices: activations of one slice at a time
        if self.static_cache:
            kwargs["cache_implementation"] = "static"
            kwargs["disable_compile"] = True  # generate would otherwise compile per batch shape
            self.model._previous_max_cache_length = -1  # size the cache for this batch, not the largest so far
        try:
            if self.model.config._attn_implementation != self.attn:
                self.model.set_attn_implementation(self.attn)  # e.g. the continuous engine switched it
            if self.attn_prefill:
                self.model.set_attn_implementation(self.attn_prefill)
            with torch.inference_mode():
                out = self.model.generate(**kwargs)
        finally:
            self._use_decode_attn()
        gen = out[:, width:].tolist()
        before = [len(j.new_ids) for j in batch]
        for row, job, stopper in zip(gen, batch, stoppers, strict=True):
            job.stopper = stopper
            settle_job(job, row, self.eos_ids, pad, max_new)
        stat = batch_stat(
            batch[0].role,
            [len(j.prompt_ids) + b for j, b in zip(batch, before, strict=True)],
            [len(j.new_ids) - b for j, b in zip(batch, before, strict=True)],
            time.perf_counter() - t0,
            round_no,
            step_timing(clock["calls"], t0, clock["t_first"], clock["t_last"], clock["stop"]),
        )
        self.batch_log.append(stat)
        if self.log:
            self.log(format_batch_stat(stat))


def _has_tokenizer(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "tokenizer_config.json"))
