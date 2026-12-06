"""Combine probe runs: per-seed mean and spread, and a paired comparison of two arms on the same items.

    python -m halo_planner.probes aggregate DIR_OR_FILE...        one table per tag found
    python -m halo_planner.probes compare --base DIR --other DIR  paired, per item, matched by seed

The spread is across seeds. Seeds draw different items, so it contains both item sampling and decoding noise.
Seeds that repeat with identical items (a rerun of one seed) show the decoding noise alone.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from halo_planner.probes.runner import PRIMARY


def find_summaries(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        out.extend(sorted(p.glob("*_probes_seed*.json")) if p.is_dir() else [p])
    return out


def load(paths: list[Path]) -> list[dict]:
    return [{**json.loads(p.read_text()), "_path": str(p)} for p in find_summaries(paths)]


def _sd(xs: list[float]) -> float | None:
    return statistics.stdev(xs) if len(xs) > 1 else None


def aggregate(summaries: list[dict]) -> dict[str, Any]:
    by_tag: dict[str, list[dict]] = defaultdict(list)
    for s in summaries:
        by_tag[s["meta"].get("tag", "?")].append(s)
    out: dict[str, Any] = {}
    for tag, runs in sorted(by_tag.items()):
        suites: dict[str, Any] = {}
        for name in PRIMARY:
            vals = [r["suites"][name]["primary"] for r in runs if name in r["suites"]]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            ns = [r["suites"][name]["n"] for r in runs if name in r["suites"]]
            suites[name] = {
                "metric": PRIMARY[name], "per_run": vals, "mean": statistics.fmean(vals), "sd": _sd(vals),
                "min": min(vals), "max": max(vals), "n_per_run": ns,
            }  # fmt: skip
        macro = [r["macro_primary"] for r in runs if r["macro_primary"] is not None]
        out[tag] = {
            "runs": len(runs), "seeds": [r["meta"]["seed"] for r in runs], "suites": suites,
            "macro_mean": statistics.fmean(macro) if macro else None, "macro_sd": _sd(macro),
            "git_commit": sorted({str(r["meta"].get("git_commit")) for r in runs}),
            "seconds": [r["meta"]["timing_seconds"]["total"] for r in runs],
        }  # fmt: skip
    return out


def sign_test_p(b: int, c: int) -> float:
    """Two-sided exact sign test on the discordant pairs (b: base only right, c: other only right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)


def _records(summary_path: str) -> dict[str, dict]:
    jsonl = Path(summary_path).with_suffix(".jsonl")
    return {r["id"]: r for r in map(json.loads, jsonl.read_text().splitlines()) if r}


def compare(base: list[dict], other: list[dict]) -> dict[str, Any]:
    """Paired per-item comparison for every seed present in both arms with identical items."""
    ob = {s["meta"]["seed"]: s for s in other}
    suites: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "both": 0, "base_only": 0, "other_only": 0, "neither": 0})
    skipped: list[int] = []
    for b in base:
        seed = b["meta"]["seed"]
        o = ob.get(seed)
        if o is None or o["meta"]["items_sha"] != b["meta"]["items_sha"]:
            skipped.append(seed)
            continue
        rb, ro = _records(b["_path"]), _records(o["_path"])
        for rid, r in rb.items():
            if rid not in ro:
                continue
            c = suites[r["suite"]]
            x, y = bool(r["correct"]), bool(ro[rid]["correct"])
            c["n"] += 1
            c["both" if x and y else "base_only" if x else "other_only" if y else "neither"] += 1
    out: dict[str, Any] = {"skipped_seeds": skipped, "suites": {}}
    for name, c in suites.items():
        out["suites"][name] = {
            **c, "delta": (c["other_only"] - c["base_only"]) / c["n"],
            "sign_test_p": sign_test_p(c["base_only"], c["other_only"]),
        }  # fmt: skip
    return out


def fmt(x: float | None, pct: bool = True) -> str:
    return "-" if x is None else (f"{100 * x:.1f}" if pct else f"{x:.3f}")


def render_aggregate(agg: dict[str, Any]) -> str:
    lines = []
    for tag, a in agg.items():
        lines.append(f"\n{tag}  ({a['runs']} runs, seeds {a['seeds']}, commit {','.join(a['git_commit'])})")
        lines.append(f"  {'suite':8s} {'mean%':>7s} {'sd':>6s} {'min':>6s} {'max':>6s}  per run")
        for name, s in a["suites"].items():
            per = " ".join(fmt(v) for v in s["per_run"])
            lines.append(f"  {name:8s} {fmt(s['mean']):>7s} {fmt(s['sd']):>6s} {fmt(s['min']):>6s} {fmt(s['max']):>6s}  {per}")
        lines.append(f"  {'macro':8s} {fmt(a['macro_mean']):>7s} {fmt(a['macro_sd']):>6s}")
        lines.append(f"  seconds per run: {a['seconds']}")
    return "\n".join(lines)


def render_compare(c: dict[str, Any]) -> str:
    lines = [f"paired by item; seeds skipped (missing or different items): {c['skipped_seeds']}"]
    lines.append(f"  {'suite':8s} {'n':>4s} {'both':>5s} {'base only':>10s} {'other only':>11s} {'neither':>8s} {'delta pts':>10s} {'sign p':>7s}")
    for name, s in sorted(c["suites"].items()):
        lines.append(
            f"  {name:8s} {s['n']:4d} {s['both']:5d} {s['base_only']:10d} {s['other_only']:11d} {s['neither']:8d} "
            f"{100 * s['delta']:10.1f} {s['sign_test_p']:7.3f}"
        )
    return "\n".join(lines)
