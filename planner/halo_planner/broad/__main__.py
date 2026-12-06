"""Command line over JSONL files (docs/BROAD.md).

    python -m halo_planner.broad validate specs.jsonl|spec.json
    python -m halo_planner.broad verify candidates.jsonl --out verified.jsonl --rejects rejected.jsonl
    python -m halo_planner.broad report verified.jsonl [--rejects rejected.jsonl]
    python -m halo_planner.broad export verified.jsonl --out tasks.jsonl
    python -m halo_planner.broad prompts spec.json [--seed 0] [--n 12]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def _read(path: str) -> list[dict]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]
    from halo_planner.broad.tasks import read_jsonl

    return read_jsonl(p)


def _write(path: str | None, rows: list[dict]) -> None:
    if not path:
        return
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_validate(a: argparse.Namespace) -> int:
    from halo_planner.broad.spec import validate

    bad = 0
    specs = _read(a.path)
    for i, s in enumerate(specs, 1):
        problems = validate(s)
        name = s.get("name", f"#{i}") if isinstance(s, dict) else f"#{i}"
        if problems:
            bad += 1
            print(f"INVALID {name}: {len(problems)} problem(s)")
            for p in problems[: a.max_problems]:
                print(f"  - {p}")
        else:
            print(f"ok      {name}: {len(s['records'])} records, {len(s['tools'])} tools")
    print(f"{len(specs) - bad}/{len(specs)} valid")
    return 1 if bad else 0


def cmd_verify(a: argparse.Namespace) -> int:
    from halo_planner.broad.verify import verify_candidate

    kept, rejected = [], []
    for cand in _read(a.path):
        try:
            v = verify_candidate(cand, min_distinct=a.min_distinct)
        except Exception as e:  # noqa: BLE001 - one bad candidate must not stop a harvest
            rejected.append({"format": "broad-reject/1", "request": cand.get("request"), "reasons": ["crash"],
                             "details": [{"error": f"{type(e).__name__}: {e}"}]})
            continue
        (kept if v.ok else rejected).append(v.record if v.ok else v.reject_record())
    _write(a.out, kept)
    _write(a.rejects, rejected)
    print(json.dumps(summarise(kept, rejected), indent=1))
    return 0


def summarise(kept: list[dict], rejected: list[dict]) -> dict[str, Any]:
    reasons = Counter(r for x in rejected for r in x.get("reasons", []))
    worlds: dict[str, int] = {}
    for x in kept:
        worlds[x["spec"]["name"]] = len(x["spec"]["tools"])
    lines = [x["stats"]["plan_lines"] for x in kept if "stats" in x]
    calls = [x["stats"]["calls"] for x in kept if "stats" in x]
    total = len(kept) + len(rejected)
    return {
        "candidates": total,
        "kept": len(kept),
        "kept_share": round(len(kept) / total, 3) if total else 0.0,
        "rejected_by_reason": dict(reasons.most_common()),
        "kinds": dict(Counter(x["kind"] for x in kept).most_common()),
        "unsatisfiable": dict(Counter(x.get("unsatisfiable") or "none" for x in kept)),
        "worlds": len(worlds),
        "tools_per_world": round(statistics.mean(worlds.values()), 1) if worlds else 0,
        "plan_lines": {"mean": round(statistics.mean(lines), 1), "max": max(lines)} if lines else {},
        "tool_calls": {"mean": round(statistics.mean(calls), 1), "max": max(calls)} if calls else {},
        "with_extractor": sum(1 for x in kept if x.get("stats", {}).get("extractor_calls")),
        "with_writes": sum(1 for x in kept if x.get("stats", {}).get("writes")),
    }


def cmd_report(a: argparse.Namespace) -> int:
    kept = _read(a.path)
    rejected = _read(a.rejects) if a.rejects else []
    print(json.dumps(summarise(kept, rejected), indent=1))
    return 0


def cmd_export(a: argparse.Namespace) -> int:
    from halo_planner.broad.tasks import task_from_record
    from halo_planner.contract import Outcome
    from halo_planner.gen import OracleExtractor, grade
    from halo_planner.runtime import run_plan

    out, failed = [], 0
    for rec in _read(a.path):
        try:
            t = task_from_record(rec)
            w = t.new_world()
            run = run_plan(t.gold_plan, w, t.tool_specs, OracleExtractor(w))
            ok = run.ok and grade(t, Outcome(w, run.output, run.tool_calls, "completed")).success
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"failed: {rec.get('request', '')[:60]!r}: {e}", file=sys.stderr)
            continue
        failed += not ok
        out.append({"task_id": t.task_id, "kind": t.kind, "tags": list(t.tags), "request": t.request,
                    "gold_plan": t.gold_plan, "tools": [s.name for s in t.tool_specs],
                    "min_tool_calls": t.min_tool_calls, "gold_passes": ok})
    _write(a.out, out)
    print(f"exported {len(out)} tasks; {failed} failed to rebuild or grade")
    return 1 if failed else 0


def cmd_prompts(a: argparse.Namespace) -> int:
    from halo_planner.broad.teacher import request_messages

    spec = _read(a.path)[0]
    for m in request_messages(spec, a.seed, a.n):
        print(f"===== {m['role']}\n{m['content']}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m halo_planner.broad", description="Broad worlds (docs/BROAD.md)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate", help="validate WorldSpecs (.json or .jsonl)")
    p.add_argument("path")
    p.add_argument("--max-problems", type=int, default=12)
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("verify", help="verify candidates; write kept and rejected records")
    p.add_argument("path")
    p.add_argument("--out")
    p.add_argument("--rejects")
    p.add_argument("--min-distinct", type=int, default=2)
    p.set_defaults(fn=cmd_verify)
    p = sub.add_parser("report", help="summarise verified (and rejected) records")
    p.add_argument("path")
    p.add_argument("--rejects")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("export", help="rebuild verified tasks, re-run and grade their gold plans, dump them")
    p.add_argument("path")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("prompts", help="print the request-writing prompt for a spec")
    p.add_argument("path")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=12)
    p.set_defaults(fn=cmd_prompts)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
