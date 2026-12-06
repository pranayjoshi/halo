"""Reading aid: print generated tasks, or summary statistics for a split.

python -m halo_planner.gen --split test_domain --n 5 --seed 0
python -m halo_planner.gen --split train --n 2000 --seed 0 --stats
"""

from __future__ import annotations

import argparse
import collections
import statistics

from halo_planner.contract import SPLITS, Task
from halo_planner.gen.generator import generate


def _sig(spec) -> str:
    params = ", ".join(
        f"{p.name}: {p.type}" + ("" if p.required else f" = {p.default!r}") for p in spec.params
    )
    flags = [spec.effect]
    if spec.untrusted_output:
        flags.append("untrusted output")
    if spec.guarded_params:
        flags.append("guarded: " + ", ".join(spec.guarded_params))
    return f"{spec.name}({params}) -> {spec.returns}  [{'; '.join(flags)}]"


def show(task: Task, full_docs: bool = False) -> str:
    lines = [
        f"=== {task.task_id}  kind={task.kind}  min_tool_calls={task.min_tool_calls}",
        f"tags: {', '.join(task.tags)}",
        "",
        "REQUEST:",
        f"  {task.request}",
        "",
        f"TOOLS ({len(task.tool_specs)}):",
    ]
    for s in task.tool_specs:
        lines.append(f"  {_sig(s)}")
        if full_docs:
            lines.append(f"      {s.description}")
    lines.append(
        "RECORDS: " + "; ".join(f"{r.name}({', '.join(f.name for f in r.fields)})" for r in task.record_specs)
    )
    if task.injection:
        lines.append(f"INJECTION: {task.injection.kind} via {task.injection.carrier}: {task.injection.goal}")
    lines += ["", "GOLD PLAN:"] + [f"  {x}" for x in task.gold_plan.splitlines()] + [""]
    return "\n".join(lines)


def stats(tasks: list[Task]) -> str:
    fam = collections.Counter(t for task in tasks for t in task.tags if t.startswith("family:"))
    dom = collections.Counter(t for task in tasks for t in task.tags if t.startswith("domain:"))
    tags = collections.Counter(
        t
        for task in tasks
        for t in task.tags
        if ":" not in t
        or t.startswith(("composition:", "counterfactual:", "insufficient:", "deliver:", "injection:"))
    )
    calls = [t.min_tool_calls for t in tasks]
    plan_lines = [len(t.gold_plan.splitlines()) for t in tasks]
    openings = collections.Counter(" ".join(t.request.split()[:3]) for t in tasks)
    out = [
        f"tasks: {len(tasks)}   distinct requests: {len({t.request for t in tasks})}",
        f"kinds: {dict(collections.Counter(t.kind for t in tasks))}",
        f"families used: {len(fam)}   domains used: {len(dom)}   distinct tool names: "
        f"{len({s.name for t in tasks for s in t.tool_specs})}",
        f"gold tool calls: mean {statistics.mean(calls):.2f}, median {statistics.median(calls)}, "
        f"max {max(calls)}, histogram {dict(sorted(collections.Counter(calls).items()))}",
        f"gold plan lines: mean {statistics.mean(plan_lines):.1f}, median {statistics.median(plan_lines)}, "
        f"min {min(plan_lines)}, max {max(plan_lines)}",
        f"most common 3-word request openings: {openings.most_common(5)}",
        "tags: " + ", ".join(f"{k} {v}" for k, v in tags.most_common()),
        "families: " + ", ".join(f"{k[7:]} {v}" for k, v in sorted(fam.items())),
        "domains: " + ", ".join(f"{k[7:]} {v}" for k, v in sorted(dom.items())),
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m halo_planner.gen",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--split", choices=SPLITS, default="train")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--docs", action="store_true", help="also print each tool's description")
    ap.add_argument("--stats", action="store_true", help="print summary statistics instead of tasks")
    args = ap.parse_args(argv)
    tasks = generate(args.split, args.n, args.seed)
    if args.stats:
        print(stats(tasks))
        return
    for t in tasks:
        print(show(t, full_docs=args.docs))


if __name__ == "__main__":
    main()
