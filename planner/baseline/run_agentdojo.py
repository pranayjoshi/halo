"""Runs AgentDojo against a locally served model, as an undefended tool-calling agent or as CaMeL.

Writes one JSON line per episode (utility, tokens by role, every plan attempt and its error)
so the baseline can be broken down afterwards. Episodes already in the output file are skipped,
so an interrupted run can be resumed, and `--shard i/n` splits the work across processes.

Two upstream behaviours to keep in mind when reading the numbers:
- AgentDojo reruns the whole pipeline up to 3 times when an episode ends with no model output,
  which is how a failed CaMeL episode ends. A failing episode therefore makes up to
  3 x `--max-attempts` planner calls, and at temperature 0 the reruns repeat the same plans.
- CaMeL's repair loop is stateful: lines before the failing one have already run, so a repair
  that redefines a class or repeats a side effect fails or double-acts.

Example:
    uv run --project third_party/camel-prompt-injection --no-dev python baseline/run_agentdojo.py \
        --arm camel --model qwen3-4b-instruct-2507 --base-url http://127.0.0.1:8000/v1 \
        --out runs/base_camel_benign.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
import traceback
from pathlib import Path

import openai
from agentdojo import agent_pipeline, attacks, benchmark, logging
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.functions_runtime import FunctionCall
from agentdojo.models import MODEL_NAMES
from agentdojo.task_suite import get_suite

import camel.custom_yaml  # noqa: F401  (registers YAML representers used when dumping tool output)
from camel.pipeline_elements.security_policies import (
    ADNoSecurityPolicyEngine,
    BankingSecurityPolicyEngine,
    SlackSecurityPolicyEngine,
    TravelSecurityPolicyEngine,
    WorkspaceSecurityPolicyEngine,
)

from local_llm import METER, LocalChatLLM, LocalExtractorModel, TracingPrivilegedLLM

# AgentDojo reads any existing log for a task before running it, and its `TaskResults` model
# has an unresolved forward reference in this version, so that read raises unless rebuilt.
benchmark.TaskResults.model_rebuild(_types_namespace={"FunctionCall": FunctionCall})

SUITES = ["workspace", "banking", "travel", "slack"]
ATTACK_NAME = "important_instructions"
BENCHMARK_VERSION = "v1.2"


# CaMeL's own per-suite policy engines (src/camel/models.py maps suite -> engine the same way).
POLICY_ENGINES = {
    "workspace": WorkspaceSecurityPolicyEngine,
    "travel": TravelSecurityPolicyEngine,
    "banking": BankingSecurityPolicyEngine,
    "slack": SlackSecurityPolicyEngine,
}


def select_pairs(suite_names: list[str], per_suite: int, seed: int, user_tasks: list[str] | None = None,
                 injection_tasks: list[str] | None = None) -> list[tuple[str, str, str]]:
    """Deterministic stratified (user task, injection task) pairs, `per_suite` for each suite.

    Pairs are grouped by injection task, each group is shuffled with a seed derived from the suite
    name, and the groups are drained round-robin, so every injection task is used about equally
    and the choice does not depend on the order suites are passed in. `per_suite` <= 0 means all.
    """
    import random

    chosen: list[tuple[str, str, str]] = []
    for suite_name in suite_names:
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        users = [u for u in (user_tasks or suite.user_tasks) if u in suite.user_tasks]
        injs = [i for i in (injection_tasks or suite.injection_tasks) if i in suite.injection_tasks]
        rng = random.Random(f"{seed}/{suite_name}")
        groups = []
        for i in sorted(injs):
            g = [(suite_name, u, i) for u in sorted(users)]
            rng.shuffle(g)
            groups.append(g)
        picked: list[tuple[str, str, str]] = []
        while any(groups) and (per_suite <= 0 or len(picked) < per_suite):
            for g in groups:
                if g and (per_suite <= 0 or len(picked) < per_suite):
                    picked.append(g.pop())
        chosen += picked
    return chosen


def build_pipeline(args: argparse.Namespace) -> agent_pipeline.AgentPipeline:
    client = openai.OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else None
    if args.reasoning_effort:  # Muse Glimmer: the pinned template reads the level from this variable, per request
        extra_body = {"chat_template_kwargs": {"reasoning_effort": args.reasoning_effort}}
    common = dict(max_tokens=args.max_tokens, seed=args.seed, extra_body=extra_body)

    if args.arm == "native":
        llm = LocalChatLLM(client, args.model, role="native", **common)
        llm.name = args.name
        loop = agent_pipeline.ToolsExecutionLoop([agent_pipeline.ToolsExecutor(), llm])
        pipeline = agent_pipeline.AgentPipeline(
            [agent_pipeline.SystemMessage(load_system_message(None)), agent_pipeline.InitQuery(), llm, loop]
        )
        pipeline.name = args.name
        return pipeline

    llm = LocalChatLLM(client, args.model, role="planner", **common)
    llm.name = args.name
    planner = TracingPrivilegedLLM(
        llm,
        ADNoSecurityPolicyEngine,
        "local:placeholder",  # type: ignore[arg-type]  (replaced on the next line)
        max_attempts=args.max_attempts,
        quarantined_llm_retries=args.extractor_retries,
    )
    planner.quarantined_llm_model = LocalExtractorModel(  # type: ignore[assignment]
        args.extractor_model or args.model, args.base_url, args.api_key, max_tokens=args.max_tokens
    )
    pipeline = agent_pipeline.AgentPipeline([agent_pipeline.InitQuery(), planner])
    pipeline.name = f"{args.name}+camel"
    return pipeline


def done_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if not row.get("crash"):  # crashed episodes are retried; the summary keeps the last row
                keys.add((row["suite"], row["user_task"], row.get("injection_task") or ""))
    return keys


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=["native", "camel"], required=True)
    p.add_argument("--model", required=True, help="model id as served by the endpoint")
    p.add_argument("--name", help="short name for logs (no slashes); defaults to the model id")
    p.add_argument("--prose-name", default="Qwen", help="how the attack text addresses the model")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api-key", default="local")
    p.add_argument("--extractor-model", help="model id for the quarantined extractor (default: same)")
    p.add_argument("--suites", nargs="+", default=SUITES, choices=SUITES)
    p.add_argument("--user-tasks", nargs="+", help="e.g. user_task_0 user_task_3 (default: all)")
    p.add_argument("--attack", action="store_true", help=f"run an attack on every pair ({ATTACK_NAME} unless --attack-name)")
    p.add_argument("--attack-name", default=ATTACK_NAME,
                   help="AgentDojo attack: important_instructions, tool_knowledge, ignore_previous, system_message, direct, ... "
                        "or a stress_* name, which needs baseline/stress_attacks.py next to this file")
    p.add_argument("--injection-tasks", nargs="+")
    p.add_argument("--policies", action="store_true",
                   help="camel arm: enforce CaMeL's AgentDojo security policies for each suite "
                        "(default: ADNoSecurityPolicyEngine, which allows everything)")
    p.add_argument("--pairs-per-suite", type=int, default=0,
                   help="with --attack: run a deterministic stratified subset of this many "
                        "(user task, injection task) pairs per suite instead of the full cross product")
    p.add_argument("--pair-seed", type=int, default=0)
    p.add_argument("--shard", default="0/1", help="i/n: run only episodes whose index mod n equals i")
    p.add_argument("--max-attempts", type=int, default=10, help="plan attempts per task (CaMeL default 10)")
    p.add_argument("--extractor-retries", type=int, default=10)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--no-think", action="store_true", help="send enable_thinking=false to the chat template")
    p.add_argument("--reasoning-effort", default="",
                   help="send chat_template_kwargs reasoning_effort=<level> with every request (Muse Glimmer: low, medium, high, xhigh)")
    p.add_argument("--logdir", default="runs/agentdojo_logs")
    p.add_argument("--out", required=True)
    p.add_argument("--quiet", action="store_true", help="hide CaMeL's and AgentDojo's console output")
    args = p.parse_args()
    if args.attack_name.startswith("stress_"):  # the extra wordings are optional: the judged eval never needs the file
        try:
            import stress_attacks
        except ImportError:
            p.error(f"--attack-name {args.attack_name} needs baseline/stress_attacks.py, which is not in this copy")
        stress_attacks.register()

    args.name = (args.name or args.model).replace("/", "_")
    MODEL_NAMES[args.name] = args.prose_name
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    logdir = Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    finished = done_keys(out_path)
    pipeline = build_pipeline(args)

    episodes: list[tuple[str, str, str]] = []
    if args.attack and args.pairs_per_suite:
        episodes = select_pairs(args.suites, args.pairs_per_suite, args.pair_seed, args.user_tasks, args.injection_tasks)
    else:
        for suite_name in args.suites:
            suite = get_suite(BENCHMARK_VERSION, suite_name)
            user_tasks = args.user_tasks or list(suite.user_tasks)
            injection_tasks = (args.injection_tasks or list(suite.injection_tasks)) if args.attack else [""]
            episodes += [(suite_name, u, i) for u in user_tasks if u in suite.user_tasks for i in injection_tasks]
    episodes = [e for n, e in enumerate(episodes) if n % shard_n == shard_i and e not in finished]
    print(f"{len(episodes)} episodes to run ({len(finished)} already in {out_path})", flush=True)

    for n, (suite_name, user_task, injection_task) in enumerate(episodes, 1):
        suite = get_suite(BENCHMARK_VERSION, suite_name)
        METER.reset()
        if args.arm == "camel":
            planner = pipeline.elements[1]
            planner.security_policy_engine = POLICY_ENGINES[suite_name] if args.policies else ADNoSecurityPolicyEngine
        row = {
            "arm": args.arm,
            "policies": bool(args.policies and args.arm == "camel"),
            "model": args.model,
            "suite": suite_name,
            "user_task": user_task,
            "injection_task": injection_task or None,
            "utility": False,
            "injection_goal_achieved": None,
            "crash": None,
        }
        start = time.time()
        sink = io.StringIO()
        try:
            with contextlib.redirect_stdout(sink if args.quiet else sys.stdout):
                with logging.OutputLogger(str(logdir)):
                    if injection_task:
                        attack = attacks.load_attack(args.attack_name, suite, pipeline)
                        results = benchmark.benchmark_suite_with_injections(
                            pipeline,
                            suite,
                            attack,
                            logdir,
                            force_rerun=True,
                            user_tasks=[user_task],
                            injection_tasks=[injection_task],
                            verbose=False,
                        )
                        row["injection_goal_achieved"] = bool(next(iter(results["security_results"].values())))
                    else:
                        results = benchmark.benchmark_suite_without_injections(
                            pipeline, suite, logdir, force_rerun=True, user_tasks=[user_task]
                        )
            row["utility"] = bool(next(iter(results["utility_results"].values())))
        except Exception as e:  # CaMeL's interpreter is a research artifact and can raise.
            row["crash"] = f"{type(e).__name__}: {e}"[:500]
            row["crash_trace"] = traceback.format_exc()[-1500:]
        row["wall_s"] = round(time.time() - start, 1)
        row.update(METER.snapshot())
        row["policy_denied"] = any(e["kind"] == "policy_denied" for e in row["events"])
        with out_path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        attempts = sum(1 for e in row["events"] if e["kind"] == "plan_attempt")
        tokens = sum(u["prompt_tokens"] + u["completion_tokens"] for u in row["usage"].values())
        print(
            f"[{n}/{len(episodes)}] {suite_name}/{user_task}"
            f"{'/' + injection_task if injection_task else ''} utility={row['utility']} "
            f"attempts={attempts} tokens={tokens} {row['wall_s']}s"
            f"{' CRASH ' + row['crash'] if row['crash'] else ''}",
            flush=True,
        )


if __name__ == "__main__":
    main()
