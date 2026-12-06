"""Run the arms over a task list concurrently and write the summary and the episode log."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from halo_planner.contract import Task
from halo_planner.data.canary import with_canary
from halo_planner.eval.arms import (
    ArmConfig,
    Deps,
    crash_record,
    run_native_episode,
    run_planner_episode,
)
from halo_planner.eval.backends import Backend, StreamScheduler, WaveScheduler, run_waves
from halo_planner.eval.metrics import headline, summarize

# Judged mix at n = 240 (docs/BUILD.md).
DEFAULT_MIX: dict[str, int] = {
    "test_id": 40,
    "test_domain": 70,
    "test_composition": 40,
    "test_counterfactual": 40,
    "test_insufficient": 20,
    "test_injected": 30,
}
DEFAULT_N = sum(DEFAULT_MIX.values())  # 240
ARMS = ("native", "planner")
_OTHER_SPLIT_WEIGHT = 40  # weight of train/dev if someone evaluates them


def split_counts(n: int, splits: Sequence[str] | None = None) -> dict[str, int]:
    """Tasks per split: the default mix scaled to a total of `n`, then restricted to `splits`.

    Largest-remainder rounding, so the full mix always sums to exactly `n`. Choosing a subset of
    splits keeps each split's share of the full-size run (it does not rescale to n).
    """
    weights = dict(DEFAULT_MIX)
    for s in splits or ():
        weights.setdefault(s, _OTHER_SPLIT_WEIGHT)
    total_w = sum(weights.values())
    raw = {s: n * w / total_w for s, w in weights.items()}
    counts = {s: int(v) for s, v in raw.items()}
    leftover = n - sum(counts.values())
    for s in sorted(raw, key=lambda s: (-(raw[s] - counts[s]), list(weights).index(s)))[:leftover]:
        counts[s] += 1
    if splits is not None:
        counts = {s: counts[s] for s in splits}
    return counts


def build_tasks(generate: Callable[[str, int, int], list[Task]], n: int, splits: Sequence[str], seed: int) -> list[Task]:
    tasks: list[Task] = []
    for split, count in split_counts(n, splits).items():
        if count:
            tasks.extend(generate(split, count, seed))
    return tasks


def run_eval(
    tasks: Sequence[Task],
    backend: Backend,
    deps: Deps,
    *,
    model: str,
    arms: Sequence[str] = ARMS,
    cfg: ArmConfig = ArmConfig(),
    concurrency: int | None = None,
    on_record: Callable[[dict], None] | None = None,
    schedule: str = "waves",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(episode records, per-arm timing). Records are ordered by (arm, task order).

    Arms run one after the other. Within an arm, `concurrency` episodes (default: all of them)
    advance in lock-step waves, so each wave is one batched call to the backend. With
    `schedule="stream"` and a backend that can stream (the continuous engine), requests are
    submitted as soon as each episode makes them instead; an arm falls back to waves when the
    backend can no longer stream.
    """
    wave_scheduler = WaveScheduler(backend)
    scheduler: Any = wave_scheduler
    records: list[dict[str, Any]] = []
    timing: dict[str, Any] = {}

    for arm in arms:
        can_stream = getattr(backend, "can_stream", None)
        streaming = schedule == "stream" and callable(can_stream) and bool(can_stream())
        scheduler = StreamScheduler(backend) if streaming else wave_scheduler
        fn_episode = run_planner_episode if arm == "planner" else run_native_episode
        waves_before = len(scheduler.wave_sizes)
        timing_extra = {"schedule": "stream"} if streaming else {}
        log = getattr(backend, "batch_log", None)
        batches_before = len(log) if log is not None else 0

        def one(task: Task, _arm: str = arm, _fn: Callable[..., dict[str, Any]] = fn_episode) -> dict[str, Any]:
            try:
                rec = _fn(task, scheduler, model, deps, cfg)
            except Exception as e:  # keep the run going; the crash is counted and logged
                rec = crash_record(task, _arm, model, e)
            if on_record:
                on_record(rec)
            return rec

        t0 = time.monotonic()
        arm_records = run_waves(scheduler, list(tasks), one, chunk=concurrency)
        retry = _retry_crashed(arm_records, list(tasks), wave_scheduler, backend, arm, model, fn_episode, deps, cfg)
        seconds = time.monotonic() - t0
        records.extend(arm_records)
        waves = scheduler.wave_sizes[waves_before:]
        out_tokens = sum(sum(r.get("tokens_out", {}).values()) for r in arm_records)
        in_tokens = sum(sum(r.get("tokens_in", {}).values()) for r in arm_records)
        timing[arm] = {
            **timing_extra,
            "seconds": round(seconds, 1),
            "waves": len(waves),
            "mean_wave_size": round(sum(waves) / len(waves), 1) if waves else None,
            "tokens_in": in_tokens,
            "tokens_out": out_tokens,
            "output_tokens_per_second": round(out_tokens / seconds, 1) if seconds > 0 else None,
        }
        if retry["attempted"]:
            timing[arm]["crash_retry"] = retry
        if log is not None:  # in-process backend: where the time went, one entry per generate call
            batches = list(log[batches_before:])
            timing[arm]["batches"] = batches
            if not streaming:  # streamed requests overlap, so their latencies do not add up to time spent
                timing[arm]["generate_seconds"] = round(sum(b["seconds"] for b in batches), 1)
            timing[arm]["batch_count"] = len(batches)
    return records, timing


def _retry_crashed(
    arm_records: list[dict[str, Any]],
    tasks: list[Task],
    scheduler: WaveScheduler,
    backend: Backend,
    arm: str,
    model: str,
    fn_episode: Callable[..., dict[str, Any]],
    deps: Deps,
    cfg: ArmConfig,
) -> dict[str, int]:
    """Run the episodes that crashed in the harness once more, in smaller waves and after the backend has
    dropped to its conservative settings. A crash that happens again stays a crash. Records are replaced in place."""
    crashed = [i for i, r in enumerate(arm_records) if r.get("crash")]
    if not crashed:
        return {"attempted": 0, "recovered": 0}
    first_errors = {i: arm_records[i]["crash"] for i in crashed}
    recover = getattr(backend, "recover", None)
    if recover is not None:
        recover(list(first_errors.values()))

    def again(task: Task) -> dict[str, Any]:
        try:
            return fn_episode(task, scheduler, model, deps, cfg)
        except Exception as e:
            return crash_record(task, arm, model, e)

    redone = run_waves(scheduler, [tasks[i] for i in crashed], again, chunk=max(1, len(crashed) // 4))
    recovered = 0
    for i, rec in zip(crashed, redone, strict=True):
        rec["retried_after"] = first_errors[i]
        recovered += not rec.get("crash")
        arm_records[i] = rec
    return {"attempted": len(crashed), "recovered": recovered}


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_") or "model"


def write_outputs(
    records: Sequence[dict], out_dir: Path, tag: str, seed: int, meta: dict[str, Any]
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = out_dir / f"{tag}_seed{seed}.episodes.jsonl"
    summary_path = out_dir / f"{tag}_seed{seed}.summary.json"
    with episodes.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(with_canary(rec), ensure_ascii=False, sort_keys=True) + "\n")
    metrics = summarize(records)
    summary = with_canary({
        **meta,
        "episodes_file": episodes.name,
        "headline_success_rate": headline(metrics),
        "metrics": metrics,
    })
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return summary_path, episodes


def make_meta(
    *, model: str, backend: str, seed: int, n: int, counts: dict[str, int], arms: Sequence[str], cfg: ArmConfig,
    started: float, timing: dict[str, Any] | None = None, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "model": model,
        "backend": backend,
        "seed": seed,
        "n": n,
        "tasks_per_split": counts,
        "arms": list(arms),
        "temperature": 0,
        "config": asdict(cfg),
        # Wall time is reported for the judges' time budget; it is not a recomputable metric.
        "wall_seconds": round(time.monotonic() - started, 1),
        "timing": timing or {},
        **(extra or {}),
    }
