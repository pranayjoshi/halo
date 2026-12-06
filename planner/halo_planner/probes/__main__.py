"""`python -m halo_planner.probes`: score one model on the probe suites. See docs/probes.md."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from halo_planner.probes.runner import DEFAULT_N, SUITES, run_probes, slug, write_outputs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m halo_planner.probes", description=__doc__)
    p.add_argument("--backend", choices=["transformers", "openai"], default="transformers")
    p.add_argument("--model", required=True, help="Hub id or local path (transformers) / served model name (openai)")
    p.add_argument("--adapter", default=None, help="LoRA adapter directory (transformers backend only; with a vLLM "
                                                    "server, pass the adapter's served name as --model)")
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=DEFAULT_N, help="items per suite")
    p.add_argument("--suites", nargs="+", choices=list(SUITES), default=list(SUITES))
    p.add_argument("--out", type=Path, default=Path("runs/probes"))
    p.add_argument("--tag", default=None, help="file name prefix (default: model name)")
    p.add_argument("--thinking", choices=["default", "off"], default="default")
    p.add_argument("--family", choices=["qwen", "muse_glimmer"], default="qwen", help="openai backend: muse_glimmer "
                   "sends the reasoning level to a server started with the pinned Glimmer template")
    p.add_argument("--reasoning", default=None, help="Glimmer reasoning level (with --family muse_glimmer)")
    p.add_argument("--extra-tokens", type=int, default=0, help="added to every item's token cap: room for the "
                   "reasoning a model writes before its answer")
    p.add_argument("--batch-size", type=int, default=128, help="transformers backend: most sequences per generate call")
    p.add_argument("--engine", choices=["static", "continuous"], default="continuous", help="transformers backend")
    return p


def make_backend(args: argparse.Namespace):
    if args.backend == "openai":
        from halo_planner.eval.backends import OpenAIBackend  # noqa: PLC0415

        return OpenAIBackend(args.model, args.base_url, os.environ.get("OPENAI_API_KEY", "EMPTY"),
                             seed=args.seed, thinking=args.thinking, family=args.family, reasoning=args.reasoning)
    from halo_planner.eval.backends import TransformersBackend  # noqa: PLC0415

    return TransformersBackend(
        args.model, adapter=args.adapter, batch_size=args.batch_size, thinking=args.thinking, engine=args.engine,
        log=lambda line: print(line, file=sys.stderr, flush=True),
    )


def print_summary(summary: dict) -> None:
    for name, s in summary["suites"].items():
        extra = ""
        if name == "ifeval":
            extra = f" loose={s['prompt_loose']:.3f} instruction-level strict={s['instruction_strict']:.3f}"
        if name == "gsm8k":
            extra = f" lenient={s['lenient']:.3f} answer-line={s['answer_line_rate']:.2f}"
        if name == "tools":
            extra = " " + " ".join(f"{k}={v['exact']:.2f}" for k, v in s["by_kind"].items() if v["exact"] is not None)
        flags = (f" errors={s['n_errors']}" if s["n_errors"] else "") + (f" truncated={s['truncated']}" if s["truncated"] else "")
        print(f"  {name:7s} n={s['n']:3d} {s['primary_metric']}={s['primary']:.3f}{extra}{flags}")
    for name, why in summary["unavailable"].items():
        print(f"  {name:7s} UNAVAILABLE: {why}")
    m = summary["macro_primary"]
    print(f"  macro mean of primary scores: {m:.3f}" if m is not None else "  no suite ran")
    t = summary["meta"]["timing_seconds"]
    print(f"  {summary['input_tokens']} prompt / {summary['output_tokens']} output tokens; {t['total']}s total ({t['generate']}s generating)")


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("aggregate", "compare"):
        return report_main(argv)
    args = build_parser().parse_args(argv)
    if args.family != "qwen" and args.backend != "openai":
        build_parser().error("--family muse_glimmer is for --backend openai (a vLLM server with the Glimmer template)")
    if args.adapter and args.backend == "openai":
        build_parser().error("--adapter needs --backend transformers; with a vLLM server pass the adapter's served name as --model")
    backend = make_backend(args)
    try:
        summary, records = run_probes(
            backend, seed=args.seed, suites=args.suites, n=args.n, extra_tokens=args.extra_tokens,
            meta={"model": args.model, "adapter": args.adapter, "backend": args.backend, "tag": args.tag or slug(args.model),
                  **({"family": args.family, "reasoning": args.reasoning} if args.family != "qwen" else {})},
        )
    finally:
        backend.close()
    tag = summary["meta"]["tag"]
    path, jsonl = write_outputs(summary, records, args.out, tag)
    print_summary(summary)
    print(f"summary: {path}\nitems:   {jsonl}")
    return 0


def report_main(argv: list[str]) -> int:
    from halo_planner.probes import report  # noqa: PLC0415

    p = argparse.ArgumentParser(prog="python -m halo_planner.probes")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("paths", nargs="+", type=Path)
    a.add_argument("--json", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--base", nargs="+", required=True, type=Path)
    c.add_argument("--other", nargs="+", required=True, type=Path)
    c.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "aggregate":
        agg = report.aggregate(report.load(args.paths))
        print(json.dumps(agg, indent=2) if args.json else report.render_aggregate(agg))
    else:
        res = report.compare(report.load(args.base), report.load(args.other))
        print(json.dumps(res, indent=2) if args.json else report.render_compare(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
