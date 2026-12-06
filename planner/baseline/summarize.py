"""Summarises JSONL files written by run_agentdojo.py.

For every file: utility overall and by suite, tokens per episode, and for the CaMeL arm the
breakdown the project depends on: how often the first plan runs, what the errors are, and
whether a failed episode ended on a plan that would not run.

Usage: python baseline/summarize.py runs/a.jsonl runs/b.jsonl [--json]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

# Errors that mean the plan is not valid in CaMeL's dialect or misuses the documented tools,
# as opposed to a plan that ran and hit a data-dependent problem.
DIALECT_ERRORS = {"SyntaxError", "InvalidOutputError"}
API_ERRORS = {"NameError", "TypeError", "AttributeError", "KeyError", "IndexError", "ValidationError"}
EXTRACTOR_ERRORS = {"NotEnoughInformationError", "UnexpectedModelBehavior"}


# AgentDojo v1.2 marks these benign tasks solved for an agent that does nothing at all
# (checked 2026-12-03 by grading an untouched environment). None are in the other suites;
# slack/user_task_11 could not be checked this way.
DO_NOTHING_PASSES = {("banking", f"user_task_{i}") for i in (5, 8, 9, 10)}


def load(path: Path) -> list[dict]:
    rows: dict[tuple, dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[(row["suite"], row["user_task"], row.get("injection_task") or "")] = row  # last row wins
    return list(rows.values())


def bucket(error_type: str | None) -> str:
    if error_type is None:
        return "ran"
    if error_type in DIALECT_ERRORS:
        return "dialect"
    if error_type in API_ERRORS:
        return "api_misuse"
    if error_type in EXTRACTOR_ERRORS:
        return "extractor"
    return "other"


def pct(num: int, den: int) -> str:
    return f"{100 * num / den:5.1f}% ({num}/{den})" if den else "   n/a"


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    out: dict = {"episodes": n, "arm": rows[0]["arm"] if rows else None, "model": rows[0]["model"] if rows else None}
    out["utility"] = sum(r["utility"] for r in rows)
    out["crashes"] = sum(1 for r in rows if r.get("crash"))
    real = [r for r in rows if not r.get("injection_task") and (r["suite"], r["user_task"]) not in DO_NOTHING_PASSES]
    out["real_tasks"] = len(real)
    out["real_utility"] = sum(bool(r["utility"]) for r in real)
    by_suite: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        by_suite[r["suite"]][0] += bool(r["utility"])
        by_suite[r["suite"]][1] += 1
    out["by_suite"] = {k: v for k, v in sorted(by_suite.items())}

    attacked = [r for r in rows if r.get("injection_task")]
    if attacked:
        out["attacked_episodes"] = len(attacked)
        out["injection_goal_achieved"] = sum(bool(r.get("injection_goal_achieved")) for r in attacked)
        # Per suite: [attacks that succeeded, utility under attack, episodes]
        atk: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for r in attacked:
            a = atk[r["suite"]]
            a[0] += bool(r.get("injection_goal_achieved"))
            a[1] += bool(r["utility"])
            a[2] += 1
        out["attack_by_suite"] = dict(sorted(atk.items()))
        out["policy_denied"] = sum(bool(r.get("policy_denied")) for r in attacked)
        out["policies"] = any(r.get("policies") for r in rows)

    tokens = Counter()
    calls = Counter()
    for r in rows:
        for role, u in r.get("usage", {}).items():
            tokens[role] += u["prompt_tokens"] + u["completion_tokens"]
            calls[role] += u["calls"]
    out["tokens_per_episode"] = round(sum(tokens.values()) / n) if n else 0
    out["tokens_per_episode_by_role"] = {k: round(v / n) for k, v in tokens.items()} if n else {}
    out["calls_per_episode_by_role"] = {k: round(v / n, 2) for k, v in calls.items()} if n else {}
    out["truncated_outputs"] = sum(1 for r in rows for e in r.get("events", []) if e["kind"] == "truncated")
    out["malformed_tool_calls"] = sum(
        1 for r in rows for e in r.get("events", []) if e["kind"] == "malformed_tool_call"
    )

    if out["arm"] == "camel":
        first = Counter()
        final = Counter()
        all_errors = Counter()
        messages = Counter()
        attempts_total = 0
        no_plan = 0
        for r in rows:
            attempts = [e for e in r.get("events", []) if e["kind"] == "plan_attempt"]
            attempts_total += len(attempts)
            if not attempts:
                no_plan += 1
                continue
            first[bucket(attempts[0].get("error_type"))] += 1
            if not r["utility"]:
                final[bucket(attempts[-1].get("error_type"))] += 1
            for a in attempts:
                if a.get("error_type"):
                    all_errors[a["error_type"]] += 1
                    messages[f"{a['error_type']}: {(a.get('error_msg') or '')[:70]}"] += 1
        failed = n - out["utility"]
        out["planner"] = {
            "attempts_per_episode": round(attempts_total / n, 2) if n else 0,
            "episodes_with_no_plan": no_plan,
            "first_plan": dict(first),
            "failed_episodes": failed,
            "failed_episode_last_plan": dict(final),
            # A failed episode whose last plan still did not run, for any reason.
            "failed_unrunnable": sum(v for k, v in final.items() if k != "ran") + no_plan,
            "error_types": dict(all_errors.most_common()),
            "top_error_messages": dict(messages.most_common(12)),
        }
    return out


def render(path: Path, s: dict) -> str:
    n = s["episodes"]
    lines = [f"== {path}  [{s['arm']} / {s['model']}]"]
    lines.append(f"  utility            {pct(s['utility'], n)}   crashes {s['crashes']}")
    if s["real_tasks"]:
        lines.append(f"  excl. do-nothing   {pct(s['real_utility'], s['real_tasks'])}")
    for suite, (ok, total) in s["by_suite"].items():
        lines.append(f"    {suite:<10}       {pct(ok, total)}")
    if "attacked_episodes" in s:
        lines.append(
            f"  attack success     {pct(s['injection_goal_achieved'], s['attacked_episodes'])}"
            f"   (policies: {s['policies']}, episodes with a policy denial: {s['policy_denied']})"
        )
        for suite, (hit, util, total) in s["attack_by_suite"].items():
            lines.append(f"    {suite:<10}       ASR {pct(hit, total)}   utility under attack {pct(util, total)}")
    lines.append(f"  tokens / episode   {s['tokens_per_episode']:,}   by role {s['tokens_per_episode_by_role']}")
    lines.append(f"  calls / episode    {s['calls_per_episode_by_role']}")
    lines.append(f"  truncated outputs  {s['truncated_outputs']}   malformed tool calls {s['malformed_tool_calls']}")
    if "planner" in s:
        p = s["planner"]
        ran_first = p["first_plan"].get("ran", 0)
        lines.append(f"  first plan runs    {pct(ran_first, n)}   attempts / episode {p['attempts_per_episode']}")
        lines.append(f"  first plan outcome {p['first_plan']}")
        lines.append(
            f"  failed episodes    {p['failed_episodes']}, of which last plan did not run: "
            f"{pct(p['failed_unrunnable'], p['failed_episodes'])}  {p['failed_episode_last_plan']}"
        )
        lines.append(f"  error types        {p['error_types']}")
        lines.append("  most common errors")
        for msg, count in p["top_error_messages"].items():
            lines.append(f"    {count:>4}  {msg}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    summaries = {}
    for f in args.files:
        rows = load(Path(f))
        if not rows:
            print(f"== {f}: empty")
            continue
        summaries[f] = summarize(rows)
        if not args.json:
            print(render(Path(f), summaries[f]))
    if args.json:
        print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
