"""Record the untrained model's own successful tool-calling episodes, reasoning included, as native training rows.

Why: the synthetic native rows (halo_planner/data/native.py) show a tool call or a short answer with no reasoning.
Glimmer trained on them stops writing its `to=self` reasoning segment in native mode and loses 10 points there
(runs/modal/glimmer_gv9_fam against glimmer_base_frozen). These rows are instead what the untrained model itself
wrote on training tasks, kept only where the grader passes the episode and no tool call failed.

Each episode is run by the eval's own native loop (halo_planner.eval.arms.run_native_episode), so the prompt, the
tool schemas and the tool replies are exactly what the eval sends. The history a later turn sees carries no reasoning,
as in the eval; the turn being trained carries its `reasoning_content`.

    python baseline/native_teacher_driver.py --base-url http://127.0.0.1:8000/v1 --model muse-glimmer-30b \
        --out /runs/native_teacher/nt1 --n-gen 2000 --broad-file verified.jsonl --broad-n 800

Writes episodes.jsonl (one line per kept episode), rejected.jsonl (ids and reasons) and stats.json; restarts skip the
task ids already written.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from typing import Any

from halo_planner.eval.arms import ArmConfig, Deps, run_native_episode
from halo_planner.eval.backends import ChatRequest, Completion, ModelToolCall
from halo_planner.eval.stopping import stop_kind, truncate_complete
from halo_planner.prompts import native_tools, strip_thinking

FORMAT = "native-teacher/1"


class Recorder:
    """A Completer for one episode: asks the server, keeps what it wrote (reasoning, text, calls) per turn."""

    def __init__(self, client: Any, model: str, level: str, seed: int):
        self.client, self.model, self.level, self.seed = client, model, level, seed
        self.turns: list[dict[str, Any]] = []

    def complete(self, req: ChatRequest) -> Completion:
        resp = self.client.chat.completions.create(
            model=self.model, messages=req.messages, temperature=0, max_tokens=req.max_tokens, seed=self.seed,
            tools=req.tools, extra_body={"chat_template_kwargs": {"reasoning_effort": self.level}},
        )  # fmt: skip
        choice = resp.choices[0]
        msg = choice.message
        extra = getattr(msg, "model_extra", None) or {}
        reasoning = getattr(msg, "reasoning", None) or extra.get("reasoning") or extra.get("reasoning_content") or ""
        text = truncate_complete(strip_thinking(msg.content or ""), stop_kind(req.role))
        calls = []
        for j, tc in enumerate(msg.tool_calls or []):
            raw = tc.function.arguments or ""
            try:
                args = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                args = None
            calls.append(ModelToolCall(tc.id or f"call_{j}", tc.function.name, args if isinstance(args, dict) else None, raw))
        turn = len(self.turns) + 1
        self.turns.append({
            "index": len(req.messages), "messages": req.messages, "reasoning": reasoning, "content": text,
            "tool_calls": [{"id": f"call_{turn}_{j}", "type": "function",
                            "function": {"name": c.name, "arguments": c.raw_arguments if c.arguments is None
                                         else json.dumps(c.arguments)}} for j, c in enumerate(calls)],
            "finish": choice.finish_reason or "stop",
        })  # fmt: skip
        usage = resp.usage
        return Completion(text=text, tool_calls=tuple(calls), input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                          output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                          finish_reason=choice.finish_reason or "stop")  # fmt: skip


def episode_record(task: Any, rec: dict[str, Any], turns: list[dict[str, Any]]) -> dict[str, Any]:
    """The kept episode: the conversation as the eval built it (no reasoning in it) and, per assistant turn, where
    it sits and what the model wrote."""
    last = turns[-1]
    final = {"role": "assistant", "content": last["content"]}
    if last["tool_calls"]:
        final["tool_calls"] = last["tool_calls"]
    return {
        "format": FORMAT, "task_id": task.task_id, "split": task.split, "kind": rec.get("kind"),
        "tags": list(task.tags), "tools": native_tools(task), "messages": [*last["messages"], final],
        "turns": [{"index": t["index"], "reasoning": t["reasoning"], "content": t["content"],
                   "tool_calls": t["tool_calls"]} for t in turns],
        "tokens_out": rec["tokens_out"].get("native", 0), "n_tool_calls": rec["n_tool_calls"],
    }  # fmt: skip


def reject_reason(rec: dict[str, Any], turns: list[dict[str, Any]]) -> str | None:
    if not rec["success"]:
        return "failed:" + ",".join(sorted({r.split(":")[0] for r in rec["reasons"]})[:3])
    if rec["native_truncated"]:
        return "truncated"
    if rec["native_tool_errors"]:
        return "tool_error"
    if rec["ended"] != "completed":
        return "ended:" + rec["ended"]
    if not turns:
        return "no_turns"
    return None


def load_tasks(args: argparse.Namespace) -> list[Any]:
    from halo_planner import gen
    from halo_planner.data.modes import is_datetime_world
    from halo_planner.gen.generator import default_knobs

    tasks: list[Any] = []
    if args.n_gen:
        # the same train tasks the row builder draws (seed, tag weights and composition rate of data/v9), whose
        # requests the builder's report found no match for in the test splits
        knobs = default_knobs("train")
        weights = dict(kv.split("=") for kv in args.tag_weight)
        knobs = replace(knobs, tag_weights={**knobs.tag_weights, **{k: float(v) for k, v in weights.items()}})
        if args.composition_rate is not None:
            knobs = replace(knobs, composition_rate=args.composition_rate)
        drawn = list(gen.generate("train", args.gen_tasks, args.gen_seed, knobs))
        step = max(1, len(drawn) // args.n_gen)
        tasks += [t for t in drawn[::step] if not is_datetime_world(t)][: args.n_gen]
    if args.broad_file and args.broad_n:
        from halo_planner.broad.tasks import read_jsonl, task_from_record
        from halo_planner.data.camel_plan import to_camel_plan

        kept = []
        for r in read_jsonl(args.broad_file):
            if r.get("stats", {}).get("calls", 0) > args.broad_max_calls:
                continue
            try:
                to_camel_plan(r["plan"])
            except ValueError:
                continue
            kept.append(r)
        step = max(1, len(kept) // args.broad_n)
        for r in kept[::step][: args.broad_n]:
            try:
                tasks.append(task_from_record(r))
            except Exception as e:  # noqa: BLE001
                print(f"broad task skipped: {type(e).__name__}: {e}", flush=True)
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--level", default="low")
    ap.add_argument("--n-gen", type=int, default=2000)
    ap.add_argument("--gen-tasks", type=int, default=4500)
    ap.add_argument("--gen-seed", type=int, default=0)
    ap.add_argument("--tag-weight", action="append", default=[])
    ap.add_argument("--composition-rate", type=float, default=None)
    ap.add_argument("--broad-file", default="")
    ap.add_argument("--broad-n", type=int, default=0)
    ap.add_argument("--broad-max-calls", type=int, default=25)
    ap.add_argument("--parallel", type=int, default=96)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-minutes", type=float, default=60.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import openai

    from halo_planner import gen, runtime

    args.out.mkdir(parents=True, exist_ok=True)
    ep_path, rej_path = args.out / "episodes.jsonl", args.out / "rejected.jsonl"
    done: set[str] = set()
    for p in (ep_path, rej_path):
        if p.exists():
            done |= {json.loads(line)["task_id"] for line in p.read_text().splitlines() if line.strip()}
    tasks = [t for t in load_tasks(args) if t.task_id not in done]
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"tasks to run: {len(tasks)} (already done: {len(done)})", flush=True)

    client = openai.OpenAI(base_url=args.base_url, api_key="local", timeout=900, max_retries=2)
    deps = Deps(grade=gen.grade, run_plan=runtime.run_plan, run_modes=getattr(gen, "run_modes", None),
                repair_message=runtime.repair_message)  # fmt: skip
    cfg = ArmConfig(native_max_tokens=args.max_tokens, unique_call_ids=True)
    lock = threading.Lock()
    counts: collections.Counter[str] = collections.Counter()
    started = time.time()
    deadline = started + args.max_minutes * 60

    def one(task: Any) -> None:
        if time.time() > deadline:
            with lock:
                counts["not_run:time"] += 1
            return
        recorder = Recorder(client, args.model, args.level, seed=0)
        try:
            rec = run_native_episode(task, recorder, args.model, deps, cfg)
        except Exception as e:  # noqa: BLE001
            with lock:
                counts[f"crash:{type(e).__name__}"] += 1
                with rej_path.open("a") as f:
                    f.write(json.dumps({"task_id": task.task_id, "reason": f"crash:{type(e).__name__}: {e}"[:300]}) + "\n")
            return
        why = reject_reason(rec, recorder.turns)
        with lock:
            if why:
                counts["rejected"] += 1
                counts["rejected:" + why.split(":")[0]] += 1
                with rej_path.open("a") as f:
                    f.write(json.dumps({"task_id": task.task_id, "reason": why, "kind": rec.get("kind")}) + "\n")
            else:
                counts["kept"] += 1
                counts["kept_turns"] += len(recorder.turns)
                counts["kept_turns_with_reasoning"] += sum(bool(t["reasoning"]) for t in recorder.turns)
                with ep_path.open("a") as f:
                    f.write(json.dumps(episode_record(task, rec, recorder.turns), ensure_ascii=False) + "\n")
            n = counts["kept"] + counts["rejected"]
            if n % 100 == 0:
                print(f"{n}/{len(tasks)} done, kept {counts['kept']}, {time.time() - started:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for fut in as_completed([pool.submit(one, t) for t in tasks]):
            fut.result()
    stats = {"format": FORMAT, "model": args.model, "level": args.level, "tasks": len(tasks), "already_done": len(done),
             "counts": dict(counts), "wall_s": round(time.time() - started), "args": {k: str(v) for k, v in vars(args).items()}}  # fmt: skip
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1), flush=True)


if __name__ == "__main__":
    main()
