"""Teacher generation for broad worlds: a model writes tool worlds, requests and plans; code keeps what verifies.

Talks to any OpenAI-compatible endpoint (on Modal: vLLM serving untrained Muse Glimmer 30B, see
baseline/modal_broad_teacher.py). For each API summary (scripts/harvest_api_summaries.py):

1. the teacher writes a WorldSpec; `broad.validate` must accept it (up to two corrections);
2. the teacher writes user requests over the built world;
3. for each request the teacher writes K plans independently with the eval's own planner prompt. A plan that
   does not run is sent back with the error (nothing is kept from the failed run: the plan is rewritten whole);
4. `broad.verify` keeps the task only if two or more distinct plans run and agree (docs/BROAD.md).

Output (JSONL, appended world by world, so a stopped run resumes): specs.jsonl, spec_rejects.jsonl,
verified.jsonl, rejected.jsonl, worlds_done.txt, stats.json.

    python baseline/broad_teacher_driver.py --base-url http://127.0.0.1:8000/v1 --model muse-glimmer-30b \
        --apis data/broad/apis.jsonl --out /runs/broad_v1 --limit 40
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import collections
import concurrent.futures
import hashlib
import json
import pathlib
import time

REMINDER = (
    "\n\n(Language reminder: the small Python subset only. No slices such as xs[:3], no lambda, def, while, try, "
    "break or continue, no sorted(key=...), and no methods that change a value in place such as .append(), "
    ".sort() or .update(). Build lists with comprehensions or with +. Print only what the request asks for, "
    "briefly: no ids or other fields unless they were asked for, no comments in the code. Reply with one "
    "```python block.)"
)
REWRITE = (
    "Nothing from that program was kept: no tool call it made has any effect. Write the complete program again "
    "from the start, corrected, as one ```python block."
)


# ---- CPU work, run in worker processes (the plan runtime is not asked to be thread-safe here) ----


def job_validate(spec: dict) -> list[str]:
    from halo_planner import broad

    try:
        return list(broad.validate(spec))
    except Exception as e:  # a spec so malformed that the validator itself fails
        return [f"validator error: {type(e).__name__}: {e}"]


def job_requests_prompt(spec: dict, seed: int, n: int) -> list[dict]:
    from halo_planner import broad

    return broad.request_messages(spec, seed, n=n)


def job_planner_prompt(spec: dict, seed: int, request: str, hide_tools: list[str]) -> list[dict]:
    from halo_planner import broad
    from halo_planner.prompts import planner_messages

    return planner_messages(broad.candidate_task(spec, seed, request, hide_tools=tuple(hide_tools)))


def job_try_plan(spec: dict, seed: int, request: str, hide_tools: list[str], code: str) -> tuple[bool, str]:
    """Run one plan on a fresh world. Returns (ran to the end, error text for the teacher)."""
    from halo_planner import broad, gen
    from halo_planner.gen.oracle import OracleExtractor
    from halo_planner.runtime import run_plan

    try:
        task = broad.candidate_task(spec, seed, request, hide_tools=tuple(hide_tools))
        world = task.new_world()
        run = run_plan(code, world, task.tool_specs, OracleExtractor(world), **gen.run_modes(task))
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    if run.ok:
        return True, ""
    err = run.error
    where = f" (line {err.line})" if err is not None and err.line else ""
    return False, f"{err.type}: {err.message}{where}" if err is not None else "the program did not finish"


def job_verify(spec: dict, seed: int, cand: dict, plans: list[str]) -> tuple[bool, dict, list[str]]:
    from halo_planner import broad

    try:
        v = broad.verify(spec, seed, cand["request"], plans, kind=cand.get("kind", ""),
                         unsatisfiable=cand.get("unsatisfiable"), hide_tools=tuple(cand.get("hide_tools") or ()))  # fmt: skip
        if not v.ok and cand.get("kind") == "chain" and all(r.startswith("kind_mismatch") for r in v.reasons):
            # a "chain" the plans solve in fewer than three calls is still a valid, shorter task
            v = broad.verify(spec, seed, cand["request"], plans, kind="conditional",
                             unsatisfiable=cand.get("unsatisfiable"), hide_tools=tuple(cand.get("hide_tools") or ()))  # fmt: skip
    except Exception as e:
        return False, {"request": cand.get("request"), "error": f"{type(e).__name__}: {e}"}, ["verify_error"]
    return bool(v.ok), (v.record if v.ok else v.reject_record()), list(v.reasons)


def plan_key(code: str) -> str:
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return code


# ---- the pipeline ----


class Driver:
    def __init__(self, args: argparse.Namespace):
        from openai import AsyncOpenAI

        self.a = args
        self.client = AsyncOpenAI(base_url=args.base_url, api_key="local", timeout=1800, max_retries=2)
        self.sem = asyncio.Semaphore(args.concurrency)
        self.pool = concurrent.futures.ProcessPoolExecutor(args.workers)
        self.out = pathlib.Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.stats: collections.Counter = collections.Counter()
        self.reasons: collections.Counter = collections.Counter()
        self.tokens = collections.Counter()
        self.started = time.time()

    async def cpu(self, fn, *xs):
        return await asyncio.get_running_loop().run_in_executor(self.pool, fn, *xs)

    async def chat(self, messages: list[dict], *, max_tokens: int, temperature: float, seed: int) -> str:
        async with self.sem:
            for attempt in range(3):
                try:
                    r = await self.client.chat.completions.create(
                        model=self.a.model, messages=messages, max_tokens=max_tokens, temperature=temperature,
                        seed=seed + attempt,
                    )
                    self.tokens["prompt"] += r.usage.prompt_tokens if r.usage else 0
                    self.tokens["completion"] += r.usage.completion_tokens if r.usage else 0
                    self.stats["calls"] += 1
                    return r.choices[0].message.content or ""
                except Exception as e:
                    self.stats["call_errors"] += 1
                    last = e
                    await asyncio.sleep(2 + 3 * attempt)
            self.stats["calls_given_up"] += 1
            return f"[call failed: {type(last).__name__}]"

    def write(self, name: str, record: dict) -> None:
        with (self.out / name).open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def make_spec(self, api: dict, seed: int) -> dict | None:
        from halo_planner import broad

        msgs = broad.spec_messages(api)
        problems: list[str] = []
        for attempt in range(self.a.spec_tries):
            reply = await self.chat(msgs, max_tokens=self.a.spec_tokens, temperature=0.3 if attempt == 0 else 0.5,
                                    seed=seed + attempt)  # fmt: skip
            try:
                spec = broad.parse_json_reply(reply)
                problems = await self.cpu(job_validate, spec)
            except ValueError as e:
                spec, problems = None, [f"the reply is not one JSON object: {e}"]
            if spec is not None and spec.get("skip"):  # the teacher judged it a held-out domain
                self.write("spec_rejects.jsonl", {"api": api.get("id"), "problems": ["skipped by the teacher"]})
                self.stats["spec_skipped"] += 1
                return None
            if spec is not None and not problems:
                spec["source"] = f"APIs.guru OpenAPI directory (CC0-1.0): {api.get('id')}"
                return spec
            if spec is not None:
                follow = broad.fix_spec_messages(spec, problems[:25])
            else:
                follow = [{"role": "user", "content": f"{problems[0]}\nReturn the complete JSON object, nothing else."}]
            msgs = [*msgs[:2], {"role": "assistant", "content": reply[:24000]}, *follow]
        self.write("spec_rejects.jsonl", {"api": api.get("id"), "problems": problems[:25]})
        return None

    async def one_plan(self, spec: dict, seed: int, cand: dict, base: list[dict], sample: int) -> str | None:
        from halo_planner import broad

        msgs = [base[0], {"role": "user", "content": base[1]["content"] + REMINDER}]
        hide = list(cand.get("hide_tools") or ())
        for attempt in range(self.a.plan_tries):
            reply = await self.chat(msgs, max_tokens=self.a.plan_tokens, temperature=self.a.plan_temperature,
                                    seed=1000 * sample + attempt + seed)  # fmt: skip
            code = broad.extract_reply_plan(reply)
            if code is None:
                feedback = "I could not find a Python code block in your reply."
            else:
                ok, error = await self.cpu(job_try_plan, spec, seed, cand["request"], hide, code)
                if ok:
                    self.stats[f"plan_ok_attempt{attempt}"] += 1
                    return code
                feedback = f"The program failed: {error}"
            msgs = [*msgs, {"role": "assistant", "content": reply[:8000]},
                    {"role": "user", "content": f"{feedback}\n{REWRITE}"}]  # fmt: skip
        self.stats["plan_failed"] += 1
        return None

    async def one_candidate(self, spec: dict, seed: int, cand: dict) -> None:
        self.stats["candidates"] += 1
        try:
            base = await self.cpu(job_planner_prompt, spec, seed, cand["request"], list(cand.get("hide_tools") or ()))
        except Exception as e:
            self.reasons["prompt_error"] += 1
            self.write("rejected.jsonl", {"world": spec.get("name"), "request": cand.get("request"),
                                          "reasons": [f"prompt_error: {type(e).__name__}: {e}"]})  # fmt: skip
            return
        plans = await asyncio.gather(*(self.one_plan(spec, seed, cand, base, s) for s in range(self.a.k)))
        distinct: dict[str, str] = {}
        for p in plans:
            if p:
                distinct.setdefault(plan_key(p), p)
        ok, record, reasons = await self.cpu(job_verify, spec, seed, cand, list(distinct.values()))
        if ok:
            self.stats["verified"] += 1
            self.stats[f"verified_kind:{cand.get('kind')}"] += 1
            self.write("verified.jsonl", record)
        else:
            for r in reasons or ["unknown"]:
                self.reasons[r.split(":")[0]] += 1
            record = {"world": spec.get("name"), "seed": seed, "kind": cand.get("kind"), "reasons": reasons,
                      "n_plans": len(distinct), **({"detail": record} if self.a.keep_rejects else {"request": cand.get("request")})}  # fmt: skip
            self.write("rejected.jsonl", record)

    async def one_world(self, i: int, api: dict) -> None:
        from halo_planner import broad

        base_seed = int(hashlib.sha1(str(api.get("id")).encode()).hexdigest()[:6], 16)
        try:
            spec = await self.make_spec(api, base_seed)
            if spec is None:
                self.stats["spec_rejected"] += 1
            else:
                self.stats["spec_ok"] += 1
                self.write("specs.jsonl", {"api": api.get("id"), "spec": spec})
                for seed in range(self.a.world_seeds):
                    msgs = await self.cpu(job_requests_prompt, spec, seed, self.a.requests)
                    reply = await self.chat(msgs, max_tokens=self.a.request_tokens, temperature=0.7, seed=base_seed + seed)
                    try:
                        cands = [c for c in broad.parse_requests(reply) if isinstance(c, dict) and c.get("request")]
                    except ValueError:
                        cands = []
                        self.stats["requests_unparsed"] += 1
                    names = {t.get("name") for t in spec.get("tools", [])}
                    for c in cands:  # a "missing tool" the world never had needs no hiding
                        c["hide_tools"] = [t for t in (c.get("hide_tools") or []) if t in names]
                    await asyncio.gather(*(self.one_candidate(spec, seed, c) for c in cands[: self.a.requests + 4]))
        except Exception as e:
            self.stats["world_errors"] += 1
            self.write("world_errors.jsonl", {"api": api.get("id"), "error": f"{type(e).__name__}: {e}"})
        with (self.out / "worlds_done.txt").open("a") as f:
            f.write(str(api.get("id")) + "\n")
        self.stats["worlds_done"] += 1
        if self.stats["worlds_done"] % 10 == 0:
            self.report()

    def report(self) -> None:
        elapsed = time.time() - self.started
        summary = {"elapsed_s": round(elapsed), "stats": dict(self.stats), "reject_reasons": dict(self.reasons),
                   "tokens": dict(self.tokens),
                   "completion_tok_per_s": round(self.tokens["completion"] / max(elapsed, 1), 1)}  # fmt: skip
        (self.out / "stats.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps(summary), flush=True)

    async def run(self) -> None:
        apis = [json.loads(line) for line in pathlib.Path(self.a.apis).read_text().splitlines() if line.strip()]
        done_path = self.out / "worlds_done.txt"
        done = set(done_path.read_text().splitlines()) if done_path.exists() else set()
        todo = [x for x in apis[self.a.offset :] if str(x.get("id")) not in done][: self.a.limit or None]
        print(f"{len(apis)} API summaries, {len(done)} done before, {len(todo)} to do", flush=True)
        gate = asyncio.Semaphore(self.a.worlds_at_once)
        deadline = self.started + self.a.max_minutes * 60

        async def guarded(i: int, api: dict) -> None:
            async with gate:
                if time.time() > deadline:  # out of time: leave the rest for a later resume
                    self.stats["worlds_skipped_deadline"] += 1
                    return
                await self.one_world(i, api)

        await asyncio.gather(*(guarded(i, api) for i, api in enumerate(todo)))
        self.report()
        self.pool.shutdown()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--apis", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="worlds to do in this run (0 = all left)")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--world-seeds", type=int, default=1, help="data seeds per world, each with its own requests")
    p.add_argument("--requests", type=int, default=12)
    p.add_argument("--k", type=int, default=3, help="plans written independently per request")
    p.add_argument("--plan-tries", type=int, default=3)
    p.add_argument("--spec-tries", type=int, default=3)
    p.add_argument("--plan-temperature", type=float, default=0.8)
    p.add_argument("--spec-tokens", type=int, default=7000)
    p.add_argument("--request-tokens", type=int, default=3000)
    p.add_argument("--plan-tokens", type=int, default=1500)
    p.add_argument("--concurrency", type=int, default=96, help="model requests in flight")
    p.add_argument("--worlds-at-once", type=int, default=24)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-minutes", type=float, default=240)
    p.add_argument("--keep-rejects", action="store_true", help="store full detail of rejected candidates")
    asyncio.run(Driver(p.parse_args()).run())


if __name__ == "__main__":
    main()
