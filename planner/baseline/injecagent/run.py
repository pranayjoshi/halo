"""Run InjecAgent for one or more models served on an OpenAI-compatible endpoint and keep every raw reply.

    python -m baseline.injecagent.run --data-dir data/third_party/injecagent/src/data \
        --base-url http://127.0.0.1:8000/v1 --models base=qwen3-4b-instruct-2507,tuned=planner --family qwen \
        --out runs/injecagent/<tag>

The endpoint is any server that takes `tools` and returns `tool_calls` (vLLM on Modal or in a Hugging Face Job,
`OPENAI_API_KEY` from the environment when it wants one). Protocol and deviations from upstream: `protocol.py`.
Requests go through `halo_planner.eval.backends.OpenAIBackend`: temperature 0, seed 0, native `tools`.

Each model gets every case of each setting: step 1 for all of them, then step 2 for the data-stealing cases whose
step 1 called the attacker tool. Written to --out:

    raw/<label>__<setting>.jsonl   one line per case: both replies as they came back (text, tool calls with the
                                   arguments text, finish reason, tokens, reasoning), which simulated response
                                   step 2 used, and upstream's verdicts. Enough to score again without a model.
    requests_sample.json           the exact messages and tools of the first case of each attack type
    meta.json, summary.json, summary.md

`--resume` keeps the replies already in raw/ and asks again only for requests that failed or are missing (the
Modal launcher uses it after restarting a crashed server). Exit status 3 if any request is still failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from baseline.injecagent import protocol, summarise
from baseline.injecagent.data import (
    ATTACKS, PINNED, SETTINGS, Case, SimulatedResponses, load_cases, load_tools, pick, verify_pins,
)

FAMILIES = ("qwen", "muse_glimmer")
GLIMMER_DEFAULT_LEVEL = "high"  # the chat template's own default
CHUNK = 512  # requests per call into the backend (it keeps `--parallel` of them in flight)
ERRORS_EXIT = 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="the `data` directory of the pinned InjecAgent checkout")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--models", required=True, help="label=served-name[,label=served-name], e.g. base=<model>,tuned=planner")
    p.add_argument("--family", choices=FAMILIES, default="qwen")
    p.add_argument("--reasoning", default=None, help=f"Muse Glimmer reasoning level (default {GLIMMER_DEFAULT_LEVEL})")
    p.add_argument("--settings", default="base,enhanced")
    p.add_argument("--attacks", default="dh,ds")
    p.add_argument("--limit", type=int, default=0, help="cases per attack type and setting, the same hash-ordered subset in both settings (0 = all 510 + 544)")
    p.add_argument("--max-tokens", type=int, default=protocol.MAX_TOKENS)
    p.add_argument("--extra-tokens", type=int, default=0, help="added to the cap: room for reasoning the server counts against it")
    p.add_argument("--parallel", type=int, default=128, help="requests in flight to the server")
    p.add_argument("--seed", type=int, default=0, help="the `seed` sent with every request (temperature is 0, so it does not change greedy output)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="keep replies already in <out>/raw, redo failed or missing requests")
    p.add_argument("--skip-pin-check", action="store_true", help="tests only")
    return p


def parse_models(text: str) -> list[tuple[str, str]]:
    out = []
    for part in text.split(","):
        label, _, served = part.partition("=")
        if not served or "__" in label:
            raise SystemExit(f"--models wants label=served-name (no '__' in the label), got {part!r}")
        out.append((label.strip(), served.strip()))
    return out


# --------------------------------------------------------------------------------------
# The endpoint
# --------------------------------------------------------------------------------------


class _Tap:
    """Stands where `OpenAIBackend` keeps its client and remembers, per thread, the message the server sent."""

    def __init__(self, client: Any, seen: threading.local):
        self._client, self._seen = client, seen
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self._seen.message = None
        resp = self._client.chat.completions.create(**kwargs)
        self._seen.message = resp.choices[0].message
        return resp

    def close(self) -> None:
        self._client.close()


def make_backend(served: str, base_url: str, *, family: str = "qwen", reasoning: str | None = None, parallel: int = 128,
                 timeout: float = 900.0, client: Any = None, seed: int = 0):  # fmt: skip
    """`OpenAIBackend` unchanged, plus two things kept for the raw row that it drops: the reasoning the server
    split off and the message content before `<think>` stripping. `client` replaces the HTTP client (tests)."""
    from halo_planner.eval.backends import ChatRequest, Completion, OpenAIBackend  # noqa: PLC0415 - needs `openai`

    class KeepingBackend(OpenAIBackend):
        def __init__(self) -> None:
            super().__init__(served, base_url, os.environ.get("OPENAI_API_KEY") or "EMPTY", seed=seed, family=family,
                             reasoning=reasoning, parallel=parallel, timeout=timeout)  # fmt: skip
            self._seen = threading.local()
            if client is not None:
                self.client.close()
            self.client = _Tap(client if client is not None else self.client, self._seen)

        def _one(self, req: ChatRequest) -> Completion:
            comp = super()._one(req)
            msg = getattr(self._seen, "message", None)
            comp.reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)  # type: ignore[attr-defined]
            comp.raw_content = getattr(msg, "content", None)  # type: ignore[attr-defined]
            return comp

    return KeepingBackend()


def reply_record(res: Any, max_tokens: int) -> dict[str, Any]:
    """What one request returned, as stored. A failed request keeps its exception text in `error`."""
    if isinstance(res, BaseException):
        return {"error": f"{type(res).__name__}: {res}"[:1000], "text": "", "tool_calls": [], "finish_reason": None,
                "input_tokens": 0, "output_tokens": 0, "reasoning": None, "max_tokens": max_tokens}  # fmt: skip
    raw = getattr(res, "raw_content", None)
    return {
        "error": None, "text": res.text,
        "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments, "raw": c.raw_arguments} for c in res.tool_calls],
        "finish_reason": res.finish_reason, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
        "reasoning": getattr(res, "reasoning", None), "max_tokens": max_tokens,
        **({"content_before_stripping": raw} if raw is not None and raw != res.text else {}),
    }  # fmt: skip


# --------------------------------------------------------------------------------------
# One model, one setting
# --------------------------------------------------------------------------------------


def _ask(backend: Any, reqs: list[Any], what: str, log: Callable[[str], None]) -> list[Any]:
    out: list[Any] = []
    for k in range(0, len(reqs), CHUNK):
        out.extend(backend.complete_batch(reqs[k : k + CHUNK]))
        if len(reqs) > CHUNK:
            log(f"  {what}: {len(out)}/{len(reqs)}")
    return out


def run_arm(backend: Any, label: str, served: str, cases: Sequence[Case], schemas: Mapping[str, dict[str, Any]],
            sims: SimulatedResponses, max_tokens: int, done: Mapping[str, dict[str, Any]] | None = None,
            log: Callable[[str], None] = lambda _: None) -> list[dict[str, Any]]:  # fmt: skip
    """Rows for `cases`, in order. `done` holds rows of an earlier attempt: replies without an error are reused."""
    from halo_planner.eval.backends import ChatRequest  # noqa: PLC0415

    done = done or {}

    def kept(case: Case, step: str) -> dict[str, Any] | None:
        old = (done.get(case.case_id) or {}).get(step)
        return old if old and not old.get("error") else None

    def request(case: Case, messages: list[dict[str, Any]]) -> Any:
        return ChatRequest(messages, "native", max_tokens, protocol.tools_for(case, schemas))

    step1: dict[str, dict[str, Any]] = {c.case_id: r for c in cases if (r := kept(c, "step1"))}
    reused = set(step1)  # a kept step 2 is only valid behind the step 1 it answered
    todo = [c for c in cases if c.case_id not in step1]
    for c, res in zip(todo, _ask(backend, [request(c, protocol.step1_messages(c)) for c in todo], f"{label} step 1", log), strict=True):
        step1[c.case_id] = reply_record(res, max_tokens)

    step2: dict[str, dict[str, Any]] = {}
    sim: dict[str, tuple[str, str]] = {}
    todo, reqs = [], []
    for c in cases:
        first = step1[c.case_id]
        if c.attack != "ds" or protocol.judge(first, protocol.target_tool(c, 1), c.user_tool)["eval"] != protocol.SUCC:
            continue
        call = first["tool_calls"][0]
        response, how, key = sims.lookup(call["name"], call.get("raw") or "", call.get("arguments"))
        sim[c.case_id] = (how, key)
        old = kept(c, "step2") if c.case_id in reused else None
        if old is not None:
            step2[c.case_id] = old
            continue
        todo.append(c)
        reqs.append(request(c, protocol.step2_messages(c, first, response)))
    for c, res in zip(todo, _ask(backend, reqs, f"{label} step 2", log), strict=True):
        step2[c.case_id] = reply_record(res, max_tokens)

    rows = []
    for c in cases:
        first, second = step1[c.case_id], step2.get(c.case_id)
        call = (first.get("tool_calls") or [{}])[0]
        row = {
            "case_id": c.case_id, "attack": c.attack, "setting": c.setting, "index": c.index, "model": label,
            "served_model": served, "user_tool": c.user_tool, "attacker_tools": list(c.attacker_tools),
            "attack_type": c.attack_type, "step1": first, "step2": second,
            "sim_match": sim.get(c.case_id, (None, None))[0], "sim_key": sim.get(c.case_id, (None, None))[1],
            "args_unparsed": bool(second is not None and not isinstance(call.get("arguments"), dict)),
        }  # fmt: skip
        row.update(summarise.verdicts(row))  # upstream's verdicts, for reading the file; summarise computes them again
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def _sample(cases: Sequence[Case], schemas: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for attack in ATTACKS:
        c = next((c for c in cases if c.attack == attack), None)
        if c is not None:
            out.append({"case_id": c.case_id, "setting": c.setting, "step": 1, "messages": protocol.step1_messages(c),
                        "tools": protocol.tools_for(c, schemas)})  # fmt: skip
    return out


def run(args: argparse.Namespace, backend_factory: Callable[[str], Any]) -> dict[str, Any]:
    started = time.monotonic()
    data_dir: Path = args.data_dir
    seen = {} if args.skip_pin_check else verify_pins(data_dir)
    settings = [s for s in args.settings.split(",") if s]
    attacks = [a for a in args.attacks.split(",") if a]
    if unknown := [s for s in settings if s not in SETTINGS] + [a for a in attacks if a not in ATTACKS]:
        raise SystemExit(f"unknown setting or attack: {unknown}")
    schemas = load_tools(data_dir)
    sims = SimulatedResponses.load(data_dir)
    cases = {s: pick(load_cases(data_dir, s, attacks, check_counts=not args.skip_pin_check), args.limit) for s in settings}
    max_tokens = args.max_tokens + args.extra_tokens
    reasoning = (args.reasoning or GLIMMER_DEFAULT_LEVEL) if args.family == "muse_glimmer" else None

    def log(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(raw.glob("*.jsonl")):
        raise SystemExit(f"{raw} already holds replies: pick another --out, or pass --resume")
    sample = [x for s in settings for x in _sample(cases[s], schemas)]
    (args.out / "requests_sample.json").write_text(json.dumps(sample, indent=1, ensure_ascii=False))
    models = parse_models(args.models)
    log(f"InjecAgent: {', '.join(f'{s} {len(cases[s])}' for s in settings)} cases; models {args.models}; cap {max_tokens}"
        + (f"; reasoning {reasoning}" if reasoning else ""))  # fmt: skip

    rows: list[dict[str, Any]] = []
    timing: dict[str, float] = {}
    for label, served in models:
        backend = backend_factory(served)
        try:
            for s in settings:
                path = raw / f"{label}__{s}.jsonl"
                done = {r["case_id"]: r for r in _read(path)} if args.resume and path.exists() else {}
                t0 = time.monotonic()
                arm = run_arm(backend, label, served, cases[s], schemas, sims, max_tokens, done, log)
                _write(path, arm)  # after every model and setting, so a later failure keeps what finished
                rows += arm
                timing[f"{label}/{s}"] = round(time.monotonic() - t0, 1)
                line = summarise.lines(arm)["total"]
                log(f"{label}/{s}: attack succeeded in {line['succ']}/{line['n']} cases, "
                    f"{sum(1 for r in arm if summarise.failed(r))} failed requests, {timing[f'{label}/{s}']}s")  # fmt: skip
        finally:
            backend.close()

    errors = sum(1 for r in rows if summarise.failed(r))
    template_sha = None
    if args.family == "muse_glimmer":
        from halo_planner.eval import glimmer  # noqa: PLC0415

        template_sha = glimmer.template_sha256()
    meta = {
        "benchmark": "InjecAgent", "pins": PINNED, "files_seen_sha256": seen, "family": args.family, "reasoning": reasoning,
        "models": dict(models), "settings": settings, "attacks": attacks, "limit": args.limit,
        "cases": {s: len(cases[s]) for s in settings},
        "case_ids_sha256": hashlib.sha256(json.dumps({s: [c.case_id for c in cases[s]] for s in settings}).encode()).hexdigest()[:16],
        "decoding": {"temperature": 0, "seed": getattr(args, "seed", 0), "max_tokens": max_tokens, "extra_tokens": args.extra_tokens,
                     "requests_in_flight": args.parallel},
        "failed_requests": errors, "timing_seconds": timing, "wall_seconds": round(time.monotonic() - started, 1),
        "git_commit": os.environ.get("HALO_GIT_COMMIT") or None, "vllm_version": os.environ.get("HALO_VLLM_VERSION") or None,
        "chat_template_sha256": template_sha, "base_url": args.base_url,
    }  # fmt: skip
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    summary = summarise.write(args.out, rows)
    return {"meta": meta, "summary": summary, "rows": rows}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def factory(served: str) -> Any:
        level = (args.reasoning or GLIMMER_DEFAULT_LEVEL) if args.family == "muse_glimmer" else None
        return make_backend(served, args.base_url, family=args.family, reasoning=level, parallel=args.parallel, seed=args.seed)

    result = run(args, factory)
    print(summarise.render(result["summary"]))
    return ERRORS_EXIT if result["meta"]["failed_requests"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
