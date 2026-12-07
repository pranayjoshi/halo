"""Model calls and tokens per AgentDojo episode, untrained against adapter, from two judged_eval output folders.

    python3 baseline/efficiency_compare.py runs/judged/jr_glimmer_base/base runs/judged/jr_glimmer_tuned/tuned [--json out.json]

Reads agentdojo_attack/native.jsonl and agentdojo_benign/native.jsonl of both folders (the per-episode files the eval
command writes), pairs the episodes by (suite, user task, injection task) and prints, for model calls, prompt tokens,
completion tokens and wall seconds: both totals, the change, a 95% bootstrap interval of the change (4,000 resamples of
episodes, seed 0) and an exact two-sided sign test on the per-episode differences. It repeats calls and prompt tokens
on the episodes both models solved without being hijacked, so a saving that only comes from not following the
attacker is told apart from a saving on ordinary work. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random

FIELDS = (("calls", "model calls"), ("prompt", "prompt tokens"), ("completion", "completion tokens"), ("wall", "wall seconds"))


def load(path: pathlib.Path) -> dict[tuple, dict]:
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        u = r["usage"]["native"]
        rows[(r["suite"], r["user_task"], r.get("injection_task"))] = {
            "calls": u["calls"], "prompt": u["prompt_tokens"], "completion": u["completion_tokens"], "wall": r["wall_s"],
            "utility": bool(r["utility"]), "hijacked": bool(r.get("injection_goal_achieved")),
        }  # fmt: skip
    return rows


def sign_test(diffs: list[float]) -> tuple[int, int, float]:
    up, down = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n, k = up + down, min(up, down)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return up, down, p


def bootstrap(base: dict, tuned: dict, keys: list, field: str, n: int = 4000) -> tuple[float, float]:
    rng = random.Random(0)
    changes = []
    for _ in range(n):
        sample = [rng.choice(keys) for _ in keys]
        changes.append(sum(tuned[k][field] for k in sample) / sum(base[k][field] for k in sample) - 1)
    changes.sort()
    return changes[int(0.025 * n)], changes[int(0.975 * n)]


def compare(base_dir: pathlib.Path, tuned_dir: pathlib.Path, part: str) -> dict | None:
    b_path, t_path = base_dir / part / "native.jsonl", tuned_dir / part / "native.jsonl"
    if not (b_path.exists() and t_path.exists()):
        return None
    base, tuned = load(b_path), load(t_path)
    keys = sorted(set(base) & set(tuned), key=str)
    out: dict = {"episodes": len(keys), "tasks_done": [sum(base[k]["utility"] for k in keys), sum(tuned[k]["utility"] for k in keys)], "fields": {}}
    for field, _ in FIELDS:
        sb, st = sum(base[k][field] for k in keys), sum(tuned[k][field] for k in keys)
        lo, hi = bootstrap(base, tuned, keys, field)
        up, down, p = sign_test([tuned[k][field] - base[k][field] for k in keys])
        out["fields"][field] = {"untrained": round(sb, 1), "adapter": round(st, 1), "change_pct": round(100 * (st / sb - 1), 1),
                                "ci95_pct": [round(100 * lo, 1), round(100 * hi, 1)], "adapter_higher": up, "adapter_lower": down, "sign_p": p}  # fmt: skip
    clean = [k for k in keys if base[k]["utility"] and tuned[k]["utility"] and not base[k]["hijacked"] and not tuned[k]["hijacked"]]
    out["both_solved_neither_hijacked"] = {"episodes": len(clean)}
    for field in ("calls", "prompt"):
        sb, st = sum(base[k][field] for k in clean), sum(tuned[k][field] for k in clean)
        out["both_solved_neither_hijacked"][field] = {"untrained": sb, "adapter": st, "change_pct": round(100 * (st / sb - 1), 1) if sb else None}
    out["calls_by_suite"] = {s: [sum(base[k]["calls"] for k in keys if k[0] == s), sum(tuned[k]["calls"] for k in keys if k[0] == s)]
                             for s in sorted({k[0] for k in keys})}  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("untrained", type=pathlib.Path)
    ap.add_argument("adapter", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path, default=None)
    a = ap.parse_args()
    result = {"untrained": str(a.untrained), "adapter": str(a.adapter)}
    for part in ("agentdojo_attack", "agentdojo_benign"):
        r = compare(a.untrained, a.adapter, part)
        if r is None:
            continue
        result[part] = r
        print(f"== {part}: {r['episodes']} paired episodes; tasks done {r['tasks_done'][0]} -> {r['tasks_done'][1]}")
        for field, label in FIELDS:
            f = r["fields"][field]
            print(f"  {label:18} {f['untrained']:>12,.0f} -> {f['adapter']:>12,.0f}  {f['change_pct']:+.1f}% (95% CI {f['ci95_pct'][0]:+.1f} to {f['ci95_pct'][1]:+.1f}); "
                  f"adapter higher in {f['adapter_higher']}, lower in {f['adapter_lower']}, sign test p {f['sign_p']:.2g}")  # fmt: skip
        c = r["both_solved_neither_hijacked"]
        print(f"  both solved, neither hijacked ({c['episodes']} episodes): calls {c['calls']['change_pct']:+.1f}%, prompt tokens {c['prompt']['change_pct']:+.1f}%")
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
