"""`python -m baseline.public_sets`: the pieces of the public-set measurement, one at a time.

    summary RUN_DIR                         the paired table again, from <arm>.jsonl in a run directory
    build --sets gsm8k mmlu --out FILE      items as JSON lines (ifeval needs network once; bfcl needs bfcl-eval)
    selftest --items FILE                   gold answers through the graders
    score --raw FILE... --out FILE          grade stored records (ifeval needs lm_eval[ifeval]; bfcl needs bfcl-eval)

The launcher baseline/modal_public_sets.py runs build, the model server and score in containers.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from baseline.public_sets import sets, stats


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m baseline.public_sets", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("run_dir", type=Path)
    s.add_argument("--json", action="store_true")
    b = sub.add_parser("build")
    b.add_argument("--sets", nargs="+", choices=sets.SETS, default=list(sets.SETS))
    b.add_argument("--limit", type=int, default=0, help="keep this many evenly spaced items per set (0: all)")
    b.add_argument("--mmlu-n", type=int, default=0, help="a stratified MMLU sample of this size (0: all 14,042)")
    b.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("selftest")
    t.add_argument("--items", type=Path, required=True)
    g = sub.add_parser("score")
    g.add_argument("--raw", nargs="+", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    if a.cmd == "summary":
        summary = stats.summarize_run(stats.load_run(a.run_dir))
        print(json.dumps(summary, indent=2) if a.json else stats.render_run(summary))
        return 0
    if a.cmd == "build":
        items = sets.build(a.sets, a.limit, a.mmlu_n)
        stats.write_jsonl(a.out, [sets.to_dict(i) for i in items])
        print(f"{len(items)} items -> {a.out}", file=sys.stderr)
        return 0
    from baseline.public_sets import score  # noqa: PLC0415 - the graders are only needed from here on

    if a.cmd == "selftest":
        res = score.selftest([sets.from_dict(d) for d in stats.read_jsonl(a.items)])
        print(json.dumps(res, indent=2))
        return 0 if all(v["ok"] for v in res.values()) else 1
    records = score.grade_records([r for f in a.raw for r in stats.read_jsonl(f)])
    stats.write_jsonl(a.out, records)
    print(stats.render_arm(a.out.stem, stats.arm_summary(records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
