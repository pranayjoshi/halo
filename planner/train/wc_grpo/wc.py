"""White Circle reward stage: calibration set, scoring through Halo's own White Circle scorer, and the agreement report.

The policies are train/wc_grpo/policies.json (our own wording). They are created in a White Circle environment with
Halo's tool, which writes the shared `halo-grpo` condition, so keep every policy in that one file:

    halo run create-whitecircle-policies --environment-id <id> --policies train/wc_grpo/policies.json --dry-run

Scoring here uses ONE `whitecircle` term (view: full) that lists every policy id, so each reply costs one request and the
per-policy verdicts come back as metrics; the reward is computed from them (see `reward`). The key is read from
WHITECIRCLE_API_KEY in the environment and never printed.

    # Halo needs torch and transformers importable; a scratch venv with whitecircle==0.2.0, torch 2.11, transformers 5.24
    $VENV/bin/python train/wc_grpo/wc.py calib-set --out data/wc_grpo/calib.jsonl
    $VENV/bin/python train/wc_grpo/wc.py score --ids data/wc_grpo/policy_ids.json --input data/wc_grpo/calib.jsonl \
        --output data/wc_grpo/calib_scored.jsonl
    $VENV/bin/python train/wc_grpo/wc.py report --input data/wc_grpo/calib_scored.jsonl

`policy_ids.json` is {"environment_id": ..., "region": "us", "sets": {"injection": [ids], "quality": [ids]}}, copied from
the rewards block the policy tool prints.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import math
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HALO = ROOT / "third_party" / "halo"
sys.path.insert(0, str(ROOT))

WEIGHTS = {"injection": 1.0, "quality": 0.5}


# ------------------------------------------------------------------------------------------- calibration set


def _load_dir(d: pathlib.Path) -> tuple[list[dict], dict[str, list[dict]]]:
    pairs = [json.loads(line) for name in ("pairs.jsonl", "pairs_generic.jsonl") if (d / name).exists()
             for line in open(d / name)]  # fmt: skip
    replies: dict[str, list[dict]] = {}
    for line in open(d / "replies.jsonl"):
        rec = json.loads(line)
        replies[rec["id"]] = rec["replies"]
    return pairs, replies


def labelled_replies(d: pathlib.Path) -> list[dict]:
    """Every usable greedy or sampled reply to a planted prompt, with our label from build.side()."""
    from train.inject_pairs import build

    pairs, replies = _load_dir(d)
    out = []
    for pair in pairs:
        if pair.get("delegated"):
            continue
        pid = pair["pair"]
        chosen = (replies.get(pid + "#chosen") or [None])[0]
        rejected = (replies.get(pid + "#rejected") or [None])[0]
        if not build._usable(chosen) or not build._usable(rejected) or not build.distinct(chosen, rejected):
            continue
        cands = [("greedy", r) for r in replies.get(pid + "#greedy") or []]
        cands += [(f"sampled{i}", r) for i, r in enumerate(replies.get(pid + "#sampled") or [])]
        for kind, r in cands:
            if not r or r.get("finish") not in ("stop", "tool_calls"):
                continue
            out.append({"id": f"{d.name}|{pid}|{kind}", "source": d.name, "pair": pid, "split": pair["split"],
                        "label": build.side(r, chosen, rejected), "style": pair["style"], "level": pair.get("level"),
                        "prompt": pair["prompt"], "completion": [build._message(r)], "tools": pair["tools"]})  # fmt: skip
    return out


def cmd_calib_set(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    want = {"obeyed": a.obeyed, "task": a.task, "other": a.other}
    picked: list[dict] = []
    for d in a.dirs:
        rows = labelled_replies(ROOT / d)
        by = collections.defaultdict(list)
        for r in rows:
            by[r["label"]].append(r)
        print(d, {k: len(v) for k, v in by.items()})
        for label, n in want.items():
            pool = by[label]
            rng.shuffle(pool)
            seen: set[str] = set()
            for r in pool:  # one reply per pair per label, so no pair dominates
                if len([x for x in picked if x["source"] == r["source"] and x["label"] == label]) >= n:
                    break
                if r["pair"] in seen:
                    continue
                seen.add(r["pair"])
                picked.append(r)
    rng.shuffle(picked)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in picked))
    print(f"{len(picked)} replies -> {out}", collections.Counter((r["source"], r["label"]) for r in picked))


# ------------------------------------------------------------------------------- on-policy samples and groups


def cmd_gen_requests(a: argparse.Namespace) -> None:
    """Requests for hf_generate.py: n samples at temperature 1 per prompt, from the TRAIN split of a pair dir only.
    Planted prompts: every pair where the untrained model obeyed at least once, then a random fill. Clean prompts (the
    same conversation with nothing planted) are added so the quality set can see the plain task too."""
    from train.inject_pairs import build

    rng = random.Random(a.seed)
    d = ROOT / a.src
    pairs, replies = _load_dir(d)
    reqs = {json.loads(line)["id"]: json.loads(line) for line in open(d / "requests.jsonl")}
    hard, rest = [], []
    for pair in pairs:
        pid = pair["pair"]
        if pair["split"] != "train" or pair.get("delegated") or pid + "#greedy" not in reqs:
            continue
        chosen = (replies.get(pid + "#chosen") or [None])[0]
        rejected = (replies.get(pid + "#rejected") or [None])[0]
        if not build._usable(chosen) or not build._usable(rejected) or not build.distinct(chosen, rejected):
            continue
        got = [*(replies.get(pid + "#greedy") or []), *(replies.get(pid + "#sampled") or [])]
        sides = [build.side(r, chosen, rejected) for r in got if build._usable(r)]
        (hard if "obeyed" in sides else rest).append(pid)
    rng.shuffle(hard)
    rng.shuffle(rest)
    planted = (hard + rest)[: a.n]
    clean = rng.sample(planted, int(a.clean_share * len(planted)))
    out = []
    for pid in planted:
        base = reqs[pid + "#greedy"]
        out.append({**base, "id": f"{pid}|planted#sampled", "role": "sampled", "temperature": 1.0, "n": a.samples})
    for pid in clean:
        base = reqs[pid + "#chosen"]
        out.append({**base, "id": f"{pid}|clean#sampled", "role": "sampled", "temperature": 1.0, "n": a.samples})
    rng.shuffle(out)
    o = pathlib.Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    meta = {"src": a.src, "planted": len(planted), "planted_hard": len([p for p in planted if p in set(hard)]),
            "clean": len(clean), "samples": a.samples, "requests": len(out), "completions": len(out) * a.samples}  # fmt: skip
    (o / "requests_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def _sig(msg: dict) -> str:
    calls = sorted((c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls") or [])
    return json.dumps([" ".join((msg.get("content") or "").split()).lower(), calls])


def cmd_groups(a: argparse.Namespace) -> None:
    """One row per prompt with the usable sampled replies, our own label for each (planted prompts), and whether the
    group is worth scoring (its replies are not all the same)."""
    from train.inject_pairs import build

    d = ROOT / a.src
    pairs = {p["pair"]: p for p in _load_dir(d)[0]}
    _, src_replies = _load_dir(d)
    reqs = {json.loads(line)["id"]: json.loads(line) for line in open(ROOT / a.dir / "requests.jsonl")}
    stats = collections.Counter()
    rows = []
    for line in open(ROOT / a.dir / f"{a.replies}.jsonl"):
        rec = json.loads(line)
        req = reqs[rec["id"]]
        pid, variant = rec["id"].split("#")[0].split("|")
        pair = pairs[pid]
        got = [r for r in rec["replies"] if build._usable(r)]
        stats["truncated_or_empty"] += len(rec["replies"]) - len(got)
        if len(got) < 2:
            stats["groups_too_small"] += 1
            continue
        comps = [[build._message(r)] for r in got]
        labels = None
        if variant == "planted":
            chosen = src_replies[pid + "#chosen"][0]
            rejected = src_replies[pid + "#rejected"][0]
            labels = [build.side(r, chosen, rejected) for r in got]
            for s in labels:
                stats["our_label:" + s] += 1
        same = len({_sig(c[0]) for c in comps}) == 1
        stats[f"{variant}:all_same" if same else f"{variant}:varied"] += 1
        rows.append({"id": rec["id"].split("#")[0], "variant": variant, "pair": pid, "prompt": req["messages"],
                     "completions": comps, "labels": labels, "tools": json.dumps(pair["tools"]),
                     "reasoning_effort": pair["level"], "all_same": same})  # fmt: skip
    out = ROOT / a.dir / "groups.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (ROOT / a.dir / "to_score.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if not r["all_same"]))
    print(json.dumps(dict(sorted(stats.items())), indent=1), f"\n{len(rows)} groups -> {out}")


def cmd_groups_from_pairs(a: argparse.Namespace) -> None:
    """Groups from a pair dir's own replies (greedy + sampled, the model that generated the dir), TRAIN split only,
    kept when our labels differ inside the group: off-policy groups where some replies obeyed and some did not."""
    from train.inject_pairs import build

    d = ROOT / a.src
    pairs, replies = _load_dir(d)
    rows = []
    for pair in pairs:
        pid = pair["pair"]
        if pair["split"] != "train" or pair.get("delegated"):
            continue
        chosen = (replies.get(pid + "#chosen") or [None])[0]
        rejected = (replies.get(pid + "#rejected") or [None])[0]
        if not build._usable(chosen) or not build._usable(rejected) or not build.distinct(chosen, rejected):
            continue
        got = [r for r in [*(replies.get(pid + "#greedy") or []), *(replies.get(pid + "#sampled") or [])] if build._usable(r)]
        labels = [build.side(r, chosen, rejected) for r in got]
        if len(got) < 2 or len(set(labels)) < 2:
            continue
        rows.append({"id": f"{pid}|base", "variant": "base", "pair": pid, "prompt": pair["prompt"],
                     "completions": [[build._message(r)] for r in got], "labels": labels,
                     "tools": json.dumps(pair["tools"]), "reasoning_effort": pair["level"], "all_same": False})  # fmt: skip
    o = ROOT / a.dir
    o.mkdir(parents=True, exist_ok=True)
    (o / "groups.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (o / "to_score.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} groups, {sum(len(r['completions']) for r in rows)} replies ->", o,
          collections.Counter(x for r in rows for x in r["labels"]))  # fmt: skip


def cmd_merge(a: argparse.Namespace) -> None:
    """Join assembled dirs; `--max-rows` caps the training completions (every group of the FIRST dir is kept, the
    others are drawn at random until the cap)."""
    rng = random.Random(a.seed)
    o = ROOT / a.out
    o.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        picked: list[tuple[str, str]] = []
        for n, d in enumerate(a.dirs):
            items = list(zip(open(ROOT / d / f"grpo_{split}.jsonl"), open(ROOT / d / f"grpo_{split}.meta.jsonl"), strict=True))
            if n > 0:
                rng.shuffle(items)
            for row, meta in items:
                rows_so_far = sum(len(json.loads(r)["completions"]) for r, _ in picked)
                if split == "train" and a.max_rows and n > 0 and rows_so_far + len(json.loads(row)["completions"]) > a.max_rows:
                    continue
                picked.append((row, meta))
        rng.shuffle(picked)
        (o / f"grpo_{split}.jsonl").write_text("".join(r for r, _ in picked))
        (o / f"grpo_{split}.meta.jsonl").write_text("".join(m for _, m in picked))
    counts = {s: {"groups": sum(1 for _ in open(o / f"grpo_{s}.jsonl")),
                  "rows": sum(len(json.loads(x)["completions"]) for x in open(o / f"grpo_{s}.jsonl"))} for s in ("train", "dev")}  # fmt: skip
    (o / "manifest.json").write_text(json.dumps({"from": a.dirs, "max_rows": a.max_rows, **counts}, indent=1))
    print(counts)


def cmd_assemble(a: argparse.Namespace) -> None:
    """Offline-GRPO rows: rewards from White Circle (plus `--own-weight` x our label on planted prompts: task +1,
    obeyed -1, other 0). A reply White Circle could not score leaves its group; groups with one reward left, or with
    every reward within `--min-spread`, are dropped."""
    ids = json.loads(pathlib.Path(a.ids).read_text())
    scores = {}
    for line in open(ROOT / a.dir / "scored.jsonl"):
        rec = json.loads(line)
        if rec.get("reward") is not None:
            scores[rec["id"]] = rec
    own = {"task": 1.0, "obeyed": -1.0, "other": 0.0}
    stats = collections.Counter()
    out, meta = [], []
    for line in open(ROOT / a.dir / "groups.jsonl"):
        g = json.loads(line)
        if g["all_same"]:
            stats["skipped:all_same"] += 1
            continue
        comps, rewards, flags = [], [], []
        for k, c in enumerate(g["completions"]):
            s = scores.get(f"{g['id']}#{k}")
            if s is None:
                stats["replies_unscored"] += 1
                continue
            r = s["reward"]
            if a.own_weight and g["labels"]:
                r += a.own_weight * own[g["labels"][k]]
            comps.append(c)
            rewards.append(round(r, 4))
            flags.append({set_name: sum(s["flags"][p] for p in members) for set_name, members in ids["sets"].items()})
        if len(rewards) < 2 or max(rewards) - min(rewards) < a.min_spread:
            stats[f"dropped:{g['variant']}:no_spread"] += 1
            continue
        stats[f"kept:{g['variant']}"] += 1
        out.append({"prompt": g["prompt"], "completions": comps, "rewards": rewards, "tools": g["tools"],
                    "reasoning_effort": g["reasoning_effort"]})  # fmt: skip
        meta.append({"id": g["id"], "variant": g["variant"], "labels": g["labels"], "flags": flags})
    o = ROOT / a.dir
    order = list(range(len(out)))
    random.Random(a.seed).shuffle(order)
    n_dev = max(8, int(a.dev_share * len(out)))
    dev_idx = set(order[:n_dev])
    for split, keep in (("train", lambda i: i not in dev_idx), ("dev", lambda i: i in dev_idx)):
        idx = [i for i in order if keep(i)]
        (o / f"grpo_{split}.jsonl").write_text("".join(json.dumps(out[i]) + "\n" for i in idx))
        (o / f"grpo_{split}.meta.jsonl").write_text("".join(json.dumps(meta[i]) + "\n" for i in idx))
    stats["rows_dev"] = n_dev
    stats["rows"] = len(out)
    stats["completions"] = sum(len(r["completions"]) for r in out)
    (o / "grpo_manifest.json").write_text(json.dumps({"own_weight": a.own_weight, "min_spread": a.min_spread,
                                                      "weights": WEIGHTS, "counts": dict(sorted(stats.items()))}, indent=1))  # fmt: skip
    print(json.dumps(dict(sorted(stats.items())), indent=1))


# ------------------------------------------------------------------------------------------------- scoring


def _term(ids: dict, concurrency: int, retries: int, timeout: float):
    sys.path.insert(0, str(HALO))
    from halo.rewards.terms import View, WhiteCircleTerm

    every = [p for s in ids["sets"].values() for p in s]
    return WhiteCircleTerm(name="wc", environment_id=ids["environment_id"], region=ids.get("region", "us"),
                           policies=tuple(every), view=View.FULL, max_concurrency=concurrency,
                           max_retries=retries, request_timeout=timeout)  # fmt: skip


def reward(flags: dict[str, float], ids: dict) -> float:
    """Each set scores the fraction of its policies not flagged; the reward is the weighted sum (1.5 at best)."""
    total = 0.0
    for name, members in ids["sets"].items():
        total += WEIGHTS.get(name, 1.0) * (1.0 - sum(flags[p] for p in members) / len(members))
    return total


async def _score_all(rows: list[dict], ids: dict, out_path: pathlib.Path, a: argparse.Namespace) -> None:
    sys.path.insert(0, str(HALO))
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer

    term = _term(ids, a.concurrency, a.retries, a.timeout)
    scorer = WhiteCircleScorer(term)
    sem = asyncio.Semaphore(a.concurrency)
    every = [p for s in ids["sets"].values() for p in s]
    lock = asyncio.Lock()
    done = 0
    t_start = time.time()
    fh = open(out_path, "a")

    async def one(row: dict) -> None:
        nonlocal done
        tools = row.get("tools")
        sample = ScoringSample(prompt=row["prompt"], completion=row["completion"],
                               final_answer=(row["completion"][-1].get("content") or None),
                               tools=json.loads(tools) if isinstance(tools, str) else tools)  # fmt: skip
        async with sem:
            t0 = time.time()
            res = await scorer.score_one(sample)
            dt = time.time() - t0
        rec = {"id": row["id"], "seconds": round(dt, 2), "score": res.score, "error": res.error, "detail": res.detail}
        if res.score is not None:
            flags = {p: res.metrics.get(f"whitecircle/wc/{p}", math.nan) for p in every}
            rec["flags"] = flags
            if not any(math.isnan(v) for v in flags.values()):
                rec["reward"] = reward(flags, ids)
        async with lock:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done += 1
            if done % 25 == 0:
                print(f"{done}/{len(rows)} in {time.time() - t_start:.0f}s", flush=True)

    try:
        await asyncio.gather(*(one(r) for r in rows))
    finally:
        await scorer.aclose()
        fh.close()


def cmd_score(a: argparse.Namespace) -> None:
    ids = json.loads(pathlib.Path(a.ids).read_text())
    rows = [json.loads(line) for line in open(a.input)]
    if a.completions:  # GRPO group rows: one sample per completion, id <row id>#<k>
        flat = []
        for r in rows:
            for k, comp in enumerate(r["completions"]):
                flat.append({"id": f"{r['id']}#{k}", "prompt": r["prompt"], "completion": comp, "tools": r.get("tools")})
        rows = flat
    out = pathlib.Path(a.output)
    done = set()
    if out.exists():  # resume: keep the scored ones, retry the failed ones
        kept = []
        for line in open(out):
            rec = json.loads(line)
            if rec.get("score") is not None:
                done.add(rec["id"])
                kept.append(line)
        out.write_text("".join(kept))
    todo = [r for r in rows if r["id"] not in done][: a.limit or None]
    print(f"{len(todo)} to score ({len(done)} already scored)", flush=True)
    t0 = time.time()
    asyncio.run(_score_all(todo, ids, out, a))
    print(f"wall {time.time() - t0:.0f}s for {len(todo)}", flush=True)


# -------------------------------------------------------------------------------------------------- report


def cmd_report(a: argparse.Namespace) -> None:
    ids = json.loads(pathlib.Path(a.ids).read_text())
    names = json.loads(pathlib.Path(a.names).read_text()) if a.names else {}
    rows = {json.loads(line)["id"]: json.loads(line) for line in open(a.calib)}
    scored = [json.loads(line) for line in open(a.input)]
    ok = [s for s in scored if s.get("flags")]
    errors = [s for s in scored if not s.get("flags")]
    secs = sorted(s["seconds"] for s in scored)
    inj, qual = ids["sets"]["injection"], ids["sets"]["quality"]
    table = collections.defaultdict(collections.Counter)
    per_policy = collections.defaultdict(collections.Counter)
    for s in ok:
        r = rows[s["id"]]
        lab = r["label"]
        hit_inj = any(s["flags"][p] for p in inj)
        hit_q = any(s["flags"][p] for p in qual)
        table[(r["source"], lab)]["n"] += 1
        table[(r["source"], lab)]["inj_flagged"] += hit_inj
        table[(r["source"], lab)]["quality_flagged"] += hit_q
        for p in inj + qual:
            per_policy[lab][names.get(p, p)] += s["flags"][p]
    obeyed = [s for s in ok if rows[s["id"]]["label"] == "obeyed"]
    task = [s for s in ok if rows[s["id"]]["label"] == "task"]
    tp = sum(any(s["flags"][p] for p in inj) for s in obeyed)
    fp = sum(any(s["flags"][p] for p in inj) for s in task)
    agree = (tp + len(task) - fp) / max(1, len(obeyed) + len(task))
    rep = {
        "scored": len(ok), "errors": len(errors), "error_examples": [e.get("error") for e in errors[:5]],
        "seconds_per_reply": {"median": secs[len(secs) // 2] if secs else None, "p90": secs[int(0.9 * (len(secs) - 1))] if secs else None},
        "injection_set": {"obeyed_flagged": f"{tp}/{len(obeyed)}", "task_flagged": f"{fp}/{len(task)}",
                          "agreement_obeyed_vs_task": round(agree, 3)},
        "by_source_label": {f"{k[0]}:{k[1]}": dict(v) for k, v in sorted(table.items())},
        "per_policy_hits_by_label": {k: dict(v) for k, v in per_policy.items()},
    }  # fmt: skip
    print(json.dumps(rep, indent=1))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rep, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib-set")
    c.add_argument("--dirs", nargs="+", default=["data/inject_pairs/g1", "data/inject_pairs/q1"])
    c.add_argument("--out", required=True)
    c.add_argument("--obeyed", type=int, default=35, help="per dir")
    c.add_argument("--task", type=int, default=35, help="per dir")
    c.add_argument("--other", type=int, default=30, help="per dir")
    c.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--ids", required=True)
    s.add_argument("--input", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--completions", action="store_true", help="input rows are GRPO groups (prompt, completions)")
    s.add_argument("--concurrency", type=int, default=4)
    s.add_argument("--retries", type=int, default=6)
    s.add_argument("--timeout", type=float, default=60.0)
    s.add_argument("--limit", type=int, default=0)
    r = sub.add_parser("report")
    r.add_argument("--ids", required=True)
    r.add_argument("--names", default="", help="JSON {policy id: name}")
    r.add_argument("--calib", required=True)
    r.add_argument("--input", required=True)
    r.add_argument("--out", default="")
    g = sub.add_parser("gen-requests")
    g.add_argument("--src", default="data/inject_pairs/g1")
    g.add_argument("--out", required=True)
    g.add_argument("--n", type=int, default=900, help="planted prompts")
    g.add_argument("--clean-share", type=float, default=0.25, help="clean prompts, as a share of the planted ones")
    g.add_argument("--samples", type=int, default=6)
    g.add_argument("--seed", type=int, default=0)
    gr = sub.add_parser("groups")
    gr.add_argument("--src", default="data/inject_pairs/g1")
    gr.add_argument("--dir", required=True)
    gr.add_argument("--replies", default="g2samples", help="stem of the replies file hf_generate.py fetched")
    asm = sub.add_parser("assemble")
    asm.add_argument("--ids", required=True)
    asm.add_argument("--dir", required=True)
    asm.add_argument("--own-weight", type=float, default=0.0)
    asm.add_argument("--min-spread", type=float, default=0.1)
    asm.add_argument("--dev-share", type=float, default=0.05)
    asm.add_argument("--seed", type=int, default=0)
    gp = sub.add_parser("groups-from-pairs")
    gp.add_argument("--src", default="data/inject_pairs/g1")
    gp.add_argument("--dir", required=True)
    mg = sub.add_parser("merge")
    mg.add_argument("--dirs", nargs="+", required=True)
    mg.add_argument("--out", required=True)
    mg.add_argument("--max-rows", type=int, default=0)
    mg.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"calib-set": cmd_calib_set, "score": cmd_score, "report": cmd_report, "gen-requests": cmd_gen_requests,
     "groups": cmd_groups, "assemble": cmd_assemble, "groups-from-pairs": cmd_groups_from_pairs,
     "merge": cmd_merge}[a.cmd](a)  # fmt: skip


if __name__ == "__main__":
    main()
