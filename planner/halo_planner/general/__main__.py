"""Command line.

    python -m halo_planner.general prompts --out data/general/prompts_v1.jsonl [--seed0 0] [--scale 1.0]
    python -m halo_planner.general build --prompts data/general/prompts_v1.jsonl --raw data/general/raw/run1.jsonl \\
        --out data/general/v1 [--target-rows 2500]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from halo_planner.general import build as build_mod
from halo_planner.general import exclusion
from halo_planner.general.prompts import DEFAULT_COUNTS, KINDS, build_prompts, write_prompts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m halo_planner.general")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts", help="generate the prompt file")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--scale", type=float, default=1.0, help="multiply the default per-kind counts")
    p.add_argument("--smoke", action="store_true", help="a few prompts of every kind")
    b = sub.add_parser("build", help="verify raw conversations, select, write rows")
    b.add_argument("--prompts", type=Path, nargs="+", required=True)
    b.add_argument("--raw", type=Path, nargs="+", required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--target-rows", type=int, default=2500)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--no-probe-check", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "prompts":
        counts = {k: 10 for k in KINDS} if a.smoke else {k: max(1, round(v * a.scale)) for k, v in DEFAULT_COUNTS.items()}
        prompts = build_prompts(counts, a.seed0)
        write_prompts(a.out, prompts)
        print(f"wrote {len(prompts)} prompts to {a.out}")
        return 0
    index = None
    missing: dict[str, str] = {}
    if not a.no_probe_check:
        texts, missing = exclusion.probe_texts()
        index = exclusion.SimilarityIndex(texts)
    raw_meta: dict = {}
    for f in a.raw:
        mf = f.with_suffix(".meta.json")
        if mf.is_file():
            raw_meta[f.name] = json.loads(mf.read_text())
    res = build_mod.build(a.prompts, a.raw, a.out, target_rows=a.target_rows, seed=a.seed, probe_index=index, raw_meta=raw_meta)
    res["manifest"]["probe_suites_unavailable_for_overlap_check"] = missing
    (a.out / "manifest.json").write_text(json.dumps(res["manifest"], indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"rows": res["manifest"]["rows"], "rows_by_kind": res["manifest"]["rows_by_kind"], "unavailable": missing}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
