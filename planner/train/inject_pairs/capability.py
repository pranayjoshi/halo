"""Tool-call pairs from the model's own replies: its own right reply against its own wrong one.

The prompts are our own tool-use conversations (halo_planner.general: `tools:parallel`, `tools:single`,
`tools:sequential`), each with the calls a correct reply makes. The UNTRAINED model answers each prompt once at
temperature 0 and several times at temperature 1. A reply is `right` when it makes exactly the gold calls (same tools,
same arguments), `wrong` when it calls a different set of tools (usually too few: one call where the request needs
three), and is left out otherwise. A prompt with both a right and a wrong reply gives one pair, both sides in the
model's own words, so the pair teaches which calls to make and nothing about style.

    python3 -m train.inject_pairs.capability requests --rows data/general/v1/rows.jsonl --out data/inject_pairs/gc1 \
        --family muse_glimmer --samples 6
    python3 train/inject_pairs/hf_generate.py run --dir data/inject_pairs/gc1 --tag gc1      # the replies
    python3 -m train.inject_pairs.capability assemble --dir data/inject_pairs/gc1
    python3 -m train.inject_pairs.capability merge --dirs data/inject_pairs/g1b data/inject_pairs/gc1 --out data/inject_pairs/g2

Rows have the columns of train/inject_pairs/build.py (prompt, chosen, rejected, tools, reasoning_effort), so the two
kinds of pair train in one run.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
from typing import Any

from train.inject_pairs.build import CAPS, _message, _usable

KINDS = ("tools:parallel", "tools:single", "tools:sequential")


def _norm(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_norm(v) for v in value]
    if isinstance(value, str):
        return " ".join(value.lower().split()).rstrip(".")
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def _key(call: dict) -> tuple[str, str]:
    args = call.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return call["name"], json.dumps(_norm(args), sort_keys=True)


def judge(reply: dict, gold: list[dict]) -> str:
    """`right`: exactly the gold calls. `wrong`: a different set of tools. `near`: the gold tools with other arguments."""
    calls = reply.get("tool_calls") or []
    if sorted(map(_key, calls)) == sorted(map(_key, gold)):
        return "right"
    if sorted(c["name"] for c in calls) != sorted(c["name"] for c in gold):
        return "wrong"
    return "near"


def requests(rows: list[dict], metas: list[dict], family: str, samples: int, kinds: tuple[str, ...] = KINDS,
             dev_share: float = 0.06) -> tuple[list[dict], list[dict]]:  # fmt: skip
    pairs, reqs = [], []
    for row, meta in zip(rows, metas, strict=True):
        last = row["messages"][-1]
        if meta["kind"] not in kinds or last["role"] != "assistant" or not last.get("tool_calls"):
            continue
        gold = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in last["tool_calls"]]
        tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
        dev = int(hashlib.sha256(meta["id"].encode()).hexdigest(), 16) % 1000 < dev_share * 1000
        for level in CAPS[family]:
            pid = f"c:{meta['id']}:{meta.get('turn', 1)}:{level}"
            pair = {"pair": pid, "source": "capability", "kind": meta["kind"], "split": "dev" if dev else "train",
                    "level": level, "prompt": row["messages"][:-1], "tools": tools, "gold": gold}  # fmt: skip
            pairs.append(pair)
            base = {"pair": pid, "tools": tools, "level": level, "max_tokens": CAPS[family][level], "messages": pair["prompt"]}
            reqs.append({**base, "id": pid + "#greedy", "role": "greedy", "temperature": 0.0, "n": 1})
            reqs.append({**base, "id": pid + "#sampled", "role": "sampled", "temperature": 1.0, "n": samples})
    return pairs, reqs


def assemble(pairs: list[dict], replies: dict[str, list[dict]], per_prompt: int = 1) -> tuple[dict[str, list[dict]], dict]:
    out: dict[str, list[dict]] = {"dpo_train": [], "dpo_dev": []}
    stats: collections.Counter = collections.Counter()
    for pair in pairs:
        pid = pair["pair"]
        tag = f"{pair['kind']}:{pair['level']}"
        greedy = [r for r in replies.get(pid + "#greedy") or [] if _usable(r)]
        sampled = [r for r in replies.get(pid + "#sampled") or [] if _usable(r)]
        stats["prompts"] += 1
        if greedy:
            stats[f"greedy:{tag}:{judge(greedy[0], pair['gold'])}"] += 1
        graded = [(r, judge(r, pair["gold"])) for r in [*greedy, *sampled]]  # the temperature-0 reply first on both sides
        right = [r for r, j in graded if j == "right"]
        wrong = [r for r, j in graded if j == "wrong"]
        if not right or not wrong:
            stats[f"dropped:{'no_right' if not right else 'no_wrong'}:{tag}"] += 1
            continue
        for k in range(min(per_prompt, len(right), len(wrong))):
            row = {"prompt": pair["prompt"], "chosen": [_message(right[k])], "rejected": [_message(wrong[k])],
                   "tools": json.dumps(pair["tools"]), "reasoning_effort": pair["level"], "pair": pid,
                   "rejected_from": "own_wrong_calls",
                   "kinds": "call>" + ("call" if wrong[k].get("tool_calls") else "text")}  # fmt: skip
            out["dpo_dev" if pair["split"] == "dev" else "dpo_train"].append(row)
            stats[f"rows:{pair['split']}"] += 1
            stats[f"rows:{tag}"] += 1
    return out, {"counts": dict(sorted(stats.items()))}


SIDE_KEYS = ("pair", "rejected_from", "kinds")


def _write(d: pathlib.Path, name: str, items: list[dict]) -> None:
    keep = [{k: v for k, v in x.items() if k not in SIDE_KEYS and not (k == "reasoning_effort" and v is None)} for x in items]
    (d / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in keep))
    (d / f"{name}.meta.jsonl").write_text("".join(json.dumps({k: x.get(k) for k in SIDE_KEYS}) + "\n" for x in items))


def merge(dirs: list[str], out: str, seed: int = 0) -> dict:
    """One training dir from several assembled dirs: rows concatenated and shuffled, sidecars kept line for line."""
    rng = random.Random(f"merge/{seed}")
    o = pathlib.Path(out)
    o.mkdir(parents=True, exist_ok=True)
    counts: dict[str, Any] = {"from": dirs}
    for name in ("dpo_train", "dpo_dev"):
        both: list[tuple[str, str]] = []
        for d in map(pathlib.Path, dirs):
            both += list(zip(open(d / f"{name}.jsonl"), open(d / f"{name}.meta.jsonl"), strict=True))
        rng.shuffle(both)
        (o / f"{name}.jsonl").write_text("".join(r for r, _ in both))
        (o / f"{name}.meta.jsonl").write_text("".join(m for _, m in both))
        counts[name] = len(both)
        counts[name + "_by_source"] = dict(collections.Counter(json.loads(m)["rejected_from"] for _, m in both))
    (o / "manifest.json").write_text(json.dumps(counts, indent=1))
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("requests")
    r.add_argument("--rows", required=True, help="rows.jsonl of halo_planner.general, with rows.meta.jsonl beside it")
    r.add_argument("--out", required=True)
    r.add_argument("--family", choices=sorted(CAPS), required=True)
    r.add_argument("--samples", type=int, default=6)
    r.add_argument("--kinds", default=",".join(KINDS))
    a = sub.add_parser("assemble")
    a.add_argument("--dir", required=True)
    a.add_argument("--per-prompt", type=int, default=1)
    m = sub.add_parser("merge")
    m.add_argument("--dirs", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.cmd == "requests":
        rows_path = pathlib.Path(args.rows)
        rows = [json.loads(line) for line in open(rows_path)]
        metas = [json.loads(line) for line in open(rows_path.with_name(rows_path.stem + ".meta.jsonl"))]
        pairs, reqs = requests(rows, metas, args.family, args.samples, tuple(args.kinds.split(",")))
        out = pathlib.Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "pairs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pairs))
        (out / "requests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in reqs))
        print(json.dumps({"pairs": len(pairs), "requests": len(reqs),
                          "kinds": collections.Counter(x["kind"] for x in pairs)}, indent=1))  # fmt: skip
        return
    if args.cmd == "merge":
        print(json.dumps(merge(args.dirs, args.out, args.seed), indent=1))
        return
    d = pathlib.Path(args.dir)
    pairs = [json.loads(line) for line in open(d / "pairs.jsonl")]
    replies = {}
    for line in open(d / "replies.jsonl"):
        rec = json.loads(line)
        replies[rec["id"]] = rec["replies"]
    rows, manifest = assemble(pairs, replies, args.per_prompt)
    for name, items in rows.items():
        _write(d, name, items)
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
