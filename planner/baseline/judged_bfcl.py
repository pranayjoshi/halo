"""BFCL v4 non-live AST against a chat endpoint, for the judged command (baseline/judged_eval.py runs this file).

Runs inside the BFCL virtual environment (the pinned `bfcl-eval` and its dependencies, `requirements-bfcl.txt`), with the
repository's top folder on PYTHONPATH. Builds the 1,000 items (simple_python, multiple, parallel, parallel_multiple) from
the installed package, asks the endpoint once per item with the item's tools (temperature 0, the given seed), grades every
reply with BFCL's own checker, and writes:

    <out>/raw.jsonl     every reply as it came back, ungraded (enough to grade again)
    <out>/bfcl.jsonl    the same records with `grade` and `correct`; one line per item
    <out>/meta.json     versions, self-test of the grader on the gold answers, decoding settings, timing

The request path is the one of baseline/hf_public_sets.py (`baseline.public_sets.run.generate`): the same items, tools,
token caps and backend, so the numbers match that launcher's when the server and the settings match.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--family", choices=["qwen", "muse_glimmer"], required=True)
    p.add_argument("--reasoning", default=None, help="Muse Glimmer level; sent with every request")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--extra-tokens", type=int, default=0, help="added to every item's cap: room for reasoning")
    p.add_argument("--parallel", type=int, default=128)
    p.add_argument("--limit", type=int, default=0, help="evenly spaced items instead of all 1,000 (smoke runs)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    from baseline.public_sets import run as run_mod, score, sets  # noqa: PLC0415 - needs the BFCL environment
    from halo_planner.eval.backends import OpenAIBackend  # noqa: PLC0415

    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    items = sets.build_bfcl(a.limit)
    selftest = score.selftest(items)  # gold answers through the grader, before any request is sent
    if not all(v["ok"] for v in selftest.values()):
        print(f"the BFCL grader rejected gold answers: {json.dumps(selftest)[:1500]}", file=sys.stderr)
        return 5
    key = os.environ.get("OPENAI_API_KEY") or "EMPTY"

    def ask(todo: list, parallel: int) -> list[dict]:
        backend = OpenAIBackend(a.model, a.base_url, key, seed=a.seed, parallel=parallel, family=a.family,
                                reasoning=a.reasoning if a.family == "muse_glimmer" else None, timeout=900.0)  # fmt: skip
        try:
            return run_mod.generate(backend, todo, a.extra_tokens)
        finally:
            backend.close()

    records = ask(items, a.parallel)
    failed = [i for i, r in enumerate(records) if r["error"]]
    if failed:  # one more try, gentler, for the requests that failed (a server hiccup must not read as a wrong answer)
        again = ask([items[i] for i in failed], max(8, a.parallel // 4))
        for i, r in zip(failed, again, strict=True):
            records[i] = r
    write_jsonl(a.out / "raw.jsonl", records)
    generated = time.time() - t0
    graded = score.grade_records([dict(r) for r in records])
    write_jsonl(a.out / "bfcl.jsonl", graded)
    n = len(graded)
    correct = sum(1 for r in graded if r["correct"])
    meta = {
        "benchmark": "BFCL v4 non-live AST", "n": n, "correct": correct, "request_errors": sum(1 for r in graded if r["error"]),
        "family": a.family, "model": a.model, "reasoning": a.reasoning, "limit": a.limit, "selftest": selftest,
        "decoding": {"temperature": 0, "seed": a.seed, "extra_tokens": a.extra_tokens, "requests_in_flight": a.parallel},
        "versions": score.versions(), "generate_seconds": round(generated, 1), "wall_seconds": round(time.time() - t0, 1),
    }  # fmt: skip
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    print(f"BFCL v4 non-live AST: {correct}/{n} correct ({100 * correct / n:.1f}%), {meta['request_errors']} failed requests, "
          f"{meta['wall_seconds']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
