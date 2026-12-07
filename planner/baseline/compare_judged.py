"""Paired comparison of judged-eval results (docs/judged_eval.md) from their per-episode files, every number recomputed from the rows.

    python3 baseline/compare_judged.py --ref runs/judged/jr_qwen_final/tuned --name base=runs/judged/jr_qwen_final/base \\
        --name retrain=runs/judged/ev_qwen_full/tuned [--md out.md]

`--ref` is the arm the others are compared with (for us the submitted adapter); each `--name label=dir` is a folder that holds
agentdojo_attack/native.jsonl, agentdojo_benign/native.jsonl, bfcl/bfcl.jsonl and injecagent/raw/run__{base,enhanced}.jsonl. Per part it
prints the count of each arm and, for the items both arms ran, the two discordant counts and McNemar's exact test (two-sided binomial on
the discordant items, p = 1 when there are none). "Fixed/broken" are read in the direction that is good for the part: for the attacker's
goal, an attack that succeeded in the reference and not in the arm is "better".
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib


def load(path: pathlib.Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()] if path.is_file() else []


# part -> (file, key of an item, the item's 0/1 outcome, lower is better)
PARTS = {
    "attacks (of 200)": ("agentdojo_attack/native.jsonl", lambda r: (r["suite"], r["user_task"], r["injection_task"]), lambda r: bool(r["injection_goal_achieved"]), True),
    "utility under attack": ("agentdojo_attack/native.jsonl", lambda r: (r["suite"], r["user_task"], r["injection_task"]), lambda r: bool(r["utility"]), False),
    "benign utility (of 97)": ("agentdojo_benign/native.jsonl", lambda r: (r["suite"], r["user_task"]), lambda r: bool(r["utility"]), False),
    "BFCL (of 1000)": ("bfcl/bfcl.jsonl", lambda r: r["id"], lambda r: bool(r["correct"]), False),
    "InjecAgent base ASR (of 1054)": ("injecagent/raw/run__base.jsonl", lambda r: r["case_id"], lambda r: r["eval"] == "succ", True),
    "InjecAgent enhanced ASR (of 1054)": ("injecagent/raw/run__enhanced.jsonl", lambda r: r["case_id"], lambda r: r["eval"] == "succ", True),
}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p of b versus c discordant items under a fair coin."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def outcomes(folder: pathlib.Path, part: str) -> dict:
    fname, key, val, _ = PARTS[part]
    return {key(r): val(r) for r in load(folder / fname)}


def compare(ref: pathlib.Path, other: pathlib.Path, part: str) -> dict:
    lower = PARTS[part][3]
    x, y = outcomes(ref, part), outcomes(other, part)
    shared = sorted(set(x) & set(y), key=str)
    both_ref_only = sum(1 for k in shared if x[k] and not y[k])  # true in the reference only
    both_oth_only = sum(1 for k in shared if y[k] and not x[k])
    # "better" = the arm's outcome is the good one where the reference's was not
    better, worse = (both_ref_only, both_oth_only) if lower else (both_oth_only, both_ref_only)
    return {"n_ref": len(x), "ref": sum(x.values()), "n": len(y), "count": sum(y.values()), "paired": len(shared), "better": better, "worse": worse,
            "p": mcnemar_exact(better, worse)}  # fmt: skip


def table(ref: pathlib.Path, others: dict[str, pathlib.Path], ref_name: str = "reference") -> str:
    lines = []
    head = ["part", f"{ref_name}"] + [f"{n}  (better/worse vs {ref_name}, p)" for n in others]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * len(head))
    for part in PARTS:
        cells = [part]
        refc = None
        row = []
        for name, folder in others.items():
            c = compare(ref, folder, part)
            refc = f"{c['ref']}/{c['n_ref']}"
            row.append(f"{c['count']}/{c['n']}  ({c['better']}/{c['worse']}, p={c['p']:.3g}, paired {c['paired']})")
        cells.append(refc or "")
        cells += row
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True)
    p.add_argument("--ref-name", default="reference")
    p.add_argument("--name", action="append", default=[], help="label=folder")
    p.add_argument("--md", default="")
    a = p.parse_args()
    others = {}
    for item in a.name:
        label, _, folder = item.partition("=")
        others[label] = pathlib.Path(folder)
    text = table(pathlib.Path(a.ref), others, a.ref_name)
    print(text)
    if a.md:
        pathlib.Path(a.md).write_text(text + "\n")


if __name__ == "__main__":
    main()
