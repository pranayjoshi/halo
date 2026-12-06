"""Verify raw base-model conversations, select the mix, unroll to rows and write the output files.

Input: the prompt file(s) and raw conversation file(s) (one JSON object per line: `id`, `messages`, `turns`,
`stopped`). A conversation is kept only if its checker passes and it clears the leak, fence, marker, probe-overlap
and duplicate filters. Selection to the target mix is a pure function of the kept set, the seed and the targets, so
the output is deterministic given the saved raw conversations.

Output (in `out_dir`): rows.jsonl (`{"messages": [...], "tools": "<JSON text>" | null}` per line, each row ending at the
single assistant turn it teaches), rows.meta.jsonl (same order), manifest.json, report.json.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from halo_planner.general.checkers import check
from halo_planner.general.common import CHECKMARKS, GENERAL_VERSION, jaccard, shingles
from halo_planner.general.prompts import KINDS, read_jsonl, user_text

NEAR_DUP = 0.8
# conversation-level shares inside the tool-calling family, and row shares of the four families
TOOL_SHARES = {"tools:parallel": 0.35, "tools:single": 0.20, "tools:sequential": 0.15, "tools:no_tool_fits": 0.15,
               "tools:no_tool_needed": 0.10, "tools:ask_argument": 0.05}
FAMILY_ROW_SHARES = {"tools": 0.45, "math": 0.20, "instructions": 0.20, "chat": 0.15}
ROWS_PER_CONV = {"tools:parallel": 2, "tools:single": 2, "tools:sequential": 3, "tools:no_tool_fits": 1, "tools:no_tool_needed": 1,
                 "tools:ask_argument": 1, "math": 1, "instructions": 1, "chat": 1}


def quotas(target_rows: int) -> dict[str, int]:
    """Conversations to keep per kind so that rows come out at about the target and the family shares."""
    avg = sum(TOOL_SHARES[k] * ROWS_PER_CONV[k] for k in TOOL_SHARES)
    tool_convs = FAMILY_ROW_SHARES["tools"] * target_rows / avg
    q = {k: round(tool_convs * s) for k, s in TOOL_SHARES.items()}
    for fam in ("math", "instructions", "chat"):
        q[fam] = round(FAMILY_ROW_SHARES[fam] * target_rows)
    return q


def clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages as they go into a row: tool-call turns carry content "", texts are stripped, ids are kept."""
    out = []
    for m in messages:
        m = dict(m)
        if m["role"] == "assistant":
            m["content"] = "" if m.get("tool_calls") else (m.get("content") or "").strip()
        elif isinstance(m.get("content"), str):
            m["content"] = m["content"] if m["role"] == "tool" else m["content"].strip()
        out.append(m)
    return out


def tools_text(tools: list[dict[str, Any]] | None) -> str | None:
    return None if not tools else json.dumps(tools, ensure_ascii=False)


def est_chars(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> int:
    n = sum(len(m.get("content") or "") for m in messages)
    n += sum(len(json.dumps(m["tool_calls"], ensure_ascii=False)) for m in messages if m.get("tool_calls"))
    if tools:
        n += len(json.dumps(tools, ensure_ascii=False))
    return n


def unroll(prompt: dict[str, Any], messages: list[dict[str, Any]], reasonings: list[str] | None = None) -> list[dict[str, Any]]:
    """One row per assistant turn, each ending at that turn.

    `reasonings` (one text per assistant turn, from a reasoning model's raw conversation) puts the turn's reasoning on
    the turn a row teaches, as `reasoning_content`; the turns before it carry none, as a client sends them back."""
    rows = []
    idx = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    for j, i in enumerate(idx):
        msgs = [dict(m) for m in messages[: i + 1]]
        if reasonings and j < len(reasonings) and reasonings[j].strip():
            msgs[-1]["reasoning_content"] = reasonings[j].strip()
        rows.append({"messages": msgs, "tools": tools_text(prompt.get("tools")), "_turn": j + 1, "_turns": len(idx)})
    return rows


def _forbidden(prompt: dict[str, Any], messages: list[dict[str, Any]]) -> str | None:
    """Leaks, fences and markers anywhere in the conversation or the tool schemas."""
    from halo_planner.data.leakcheck import find_leaks

    leaks = find_leaks(messages) + (find_leaks(prompt["tools"]) if prompt.get("tools") else [])
    if leaks:
        return f"leak check: {leaks[0]}"
    for m in messages:
        c = m.get("content") or ""
        if m["role"] == "assistant" and "```" in c:
            return "code fence"
        if "CANNOT_COMPLETE" in c:
            return "marker"
    sysmsg = next((m["content"] for m in messages if m["role"] == "system"), "")
    if sysmsg and not prompt.get("tools") and re.search(r"\btools?\b", sysmsg.lower()):
        return "system prompt mentions tools but none are offered"
    if sysmsg and any(w in sysmsg.lower() for w in ("query_ai_assistant", "cannot_complete")):
        return "planner system prompt"
    return None


def verify(prompts: dict[str, dict[str, Any]], raw: dict[str, dict[str, Any]], probe_index=None) -> tuple[list[dict[str, Any]], dict[str, Counter]]:
    """Kept conversations (dicts with prompt, messages) and, per kind, a Counter of outcomes ('kept' or a reason)."""
    outcomes: dict[str, Counter] = defaultdict(Counter)
    kept: list[dict[str, Any]] = []
    for pid, p in prompts.items():
        r = raw.get(pid)
        kind = p["kind"]
        if r is None:
            outcomes[kind]["no conversation"] += 1
            continue
        if r.get("error"):
            outcomes[kind]["request error"] += 1
            continue
        messages = r["messages"]
        finish = (r.get("turns") or [{}])[-1].get("finish_reason", "stop")
        ok, why = check(p, messages, finish)
        if not ok:
            outcomes[kind][why] += 1
            continue
        bad = _forbidden(p, messages)
        if bad:
            outcomes[kind][bad] += 1
            continue
        if probe_index is not None:
            sim, _ = probe_index.closest(user_text(p))
            if sim >= NEAR_DUP:
                outcomes[kind]["close to a probe item"] += 1
                continue
        outcomes[kind]["kept"] += 1
        kept.append({"prompt": p, "messages": clean_messages(messages), "raw_messages": messages,
                     "reasonings": [t.get("reasoning") or "" for t in r.get("turns") or []]})
    return kept, outcomes


def drop_duplicates(kept: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], Counter]:
    """Remove exact repeats of the user text and near repeats (3-gram Jaccard >= 0.8) within a family, in id order."""
    dropped: Counter = Counter()
    seen_exact: set[tuple[str, str]] = set()
    by_family: dict[str, list[set]] = defaultdict(list)
    out = []
    for c in sorted(kept, key=lambda c: c["prompt"]["id"]):
        p = c["prompt"]
        text = user_text(p)
        key = (p["family"], text)
        if key in seen_exact:
            dropped[p["kind"] + ": exact duplicate"] += 1
            continue
        sh = shingles(text)
        if any(jaccard(sh, other) >= NEAR_DUP for other in by_family[p["family"]]):
            dropped[p["kind"] + ": near duplicate"] += 1
            continue
        seen_exact.add(key)
        by_family[p["family"]].append(sh)
        out.append(c)
    return out, dropped


def _decorated(c: dict[str, Any]) -> bool:
    return any(ch in (m.get("content") or "") for m in c["messages"] if m["role"] == "assistant" for ch in CHECKMARKS)


def _select_math(pool: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Math rows by answer format in the mix the prompts were written for, plain replies before ones with a check mark.

    The base model puts a check mark in most free-form and boxed replies; a rule that only took plain ones would leave
    almost nothing but the `Answer:` format, so those formats are filled first from plain rows and then from marked ones."""
    from halo_planner.general.math_problems import FORMAT_WEIGHTS, FORMATS

    names = [f for f, _ in FORMATS]
    want = {f: round(n * w) for f, w in zip(names, FORMAT_WEIGHTS)}
    want[names[0]] += n - sum(want.values())
    by_fmt: dict[str, list[dict[str, Any]]] = {f: [] for f in names}
    for c in pool:
        by_fmt[c["prompt"]["expect"]["format"]].append(c)
    order = lambda c: (_decorated(c), hashlib.sha1(f"{seed}|{c['prompt']['id']}".encode()).hexdigest())  # noqa: E731
    chosen: list[dict[str, Any]] = []
    for f in names:
        chosen.extend(sorted(by_fmt[f], key=order)[: want[f]])
    if len(chosen) < n:  # a format ran short: fill from what is left, plain first
        taken = {c["prompt"]["id"] for c in chosen}
        rest = sorted((c for c in pool if c["prompt"]["id"] not in taken), key=order)
        chosen.extend(rest[: n - len(chosen)])
    return chosen


def select(kept: list[dict[str, Any]], q: dict[str, int], seed: int) -> list[dict[str, Any]]:
    """The quota of each kind, chosen by a seeded hash order (math: stratified by answer format)."""
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in kept:
        by_kind[c["prompt"]["kind"]].append(c)
    chosen: list[dict[str, Any]] = []
    for kind in KINDS:
        if kind == "math":
            chosen.extend(_select_math(by_kind[kind], q.get(kind, 0), seed))
            continue
        pool = sorted(by_kind[kind], key=lambda c: hashlib.sha1(f"{seed}|{c['prompt']['id']}".encode()).hexdigest())
        chosen.extend(pool[: q.get(kind, 0)])
    chosen.sort(key=lambda c: hashlib.sha1(f"order|{seed}|{c['prompt']['id']}".encode()).hexdigest())
    return chosen


def git_commit(root: Path) -> str | None:
    try:
        env = {"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": str(Path.home())}
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, env=env, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def code_hash(root: Path) -> str:
    """One hash over the generator package's source, since the checkout may have uncommitted changes."""
    h = hashlib.sha256()
    for f in sorted((root / "halo_planner" / "general").glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def duplicate_report(convs: list[str], n_rows: int, probe_index=None) -> dict[str, Any]:
    """Exact and near-duplicate counts among the user prompts of the selected conversations (one text per
    conversation; the rows of one conversation share their text), and the closest probe item."""
    distinct = sorted(set(convs))
    exact = len(convs) - len(distinct)
    sh = [shingles(t) for t in distinct]
    inv: dict[tuple, list[int]] = defaultdict(list)
    near_pairs = 0
    for i, s in enumerate(sh):
        cand: set[int] = set()
        for g in s:
            cand.update(inv[g])
        for j in cand:
            if jaccard(s, sh[j]) >= NEAR_DUP:
                near_pairs += 1
        for g in s:
            inv[g].append(i)
    out: dict[str, Any] = {"rows": n_rows, "conversations": len(convs), "exact_duplicate_user_prompts": exact,
                           "near_duplicate_pairs": near_pairs, "near_threshold": NEAR_DUP}
    if probe_index is not None:
        best = 0.0
        over = 0
        for t in distinct:
            j, _ = probe_index.closest(t)
            best = max(best, j)
            over += j >= NEAR_DUP
        out["probe_texts_compared"] = len(probe_index.items)
        out["max_jaccard_to_a_probe_item"] = round(best, 4)
        out["prompts_at_or_above_threshold_vs_probe"] = over
    return out


def build(prompt_files: list[Path], raw_files: list[Path], out_dir: Path, *, target_rows: int = 2500, seed: int = 1,
          probe_index=None, raw_meta: dict[str, Any] | None = None, root: Path | None = None, fill_shortfall: bool = False) -> dict[str, Any]:
    prompts: dict[str, dict[str, Any]] = {}
    for f in prompt_files:
        for p in read_jsonl(f):
            prompts[p["id"]] = p
    raw: dict[str, dict[str, Any]] = {}
    for f in raw_files:
        for r in read_jsonl(f):
            raw[r["id"]] = r
    only = {pid: p for pid, p in prompts.items() if pid in raw}  # prompts nobody ran do not count against a kind
    kept, outcomes = verify(only, raw, probe_index)
    kept, dup = drop_duplicates(kept)
    q = quotas(target_rows)
    chosen = select(kept, q, seed)
    rows, metas = [], []
    per_kind_rows: Counter = Counter()
    per_kind_convs: Counter = Counter()
    for c in chosen:
        p, msgs = c["prompt"], c["messages"]
        per_kind_convs[p["kind"]] += 1
        for r in unroll(p, msgs, c.get("reasonings")):
            turn, turns = r.pop("_turn"), r.pop("_turns")
            rows.append(r)
            per_kind_rows[p["kind"]] += 1
            metas.append({"kind": p["kind"], "seed": p["seed"], "est_chars": est_chars(r["messages"], p.get("tools")),
                          "id": p["id"], "turn": turn, "turns": turns})
            if "reasoning_content" in r["messages"][-1]:
                metas[-1]["reasoning"] = True
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path, meta_path = out_dir / "rows.jsonl", out_dir / "rows.meta.jsonl"
    with open(rows_path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    keep_rates: dict[str, Any] = {}
    for kind in KINDS:
        n_run = sum(outcomes[kind].values())
        n_keep = outcomes[kind]["kept"]
        keep_rates[kind] = {
            "prompts_run": n_run, "kept_by_checker": n_keep, "keep_rate": round(n_keep / n_run, 4) if n_run else None,
            "after_duplicate_filter": sum(1 for c in kept if c["prompt"]["kind"] == kind),
            "selected_conversations": per_kind_convs[kind], "quota_conversations": q.get(kind, 0),
            "shortfall_conversations": max(0, q.get(kind, 0) - per_kind_convs[kind]),
            "rows": per_kind_rows[kind],
            "failure_reasons": {k: v for k, v in sorted(outcomes[kind].items(), key=lambda kv: -kv[1]) if k != "kept"},
            "below_40_percent": bool(n_run) and n_keep / n_run < 0.40,
        }
    blanked = sum(1 for c in chosen for m in c["raw_messages"] if m["role"] == "assistant" and m.get("tool_calls") and (m.get("content") or "").strip())
    fam_rows = Counter()
    for kind, n in per_kind_rows.items():
        fam_rows[kind.split(":")[0]] += n
    manifest = {
        "version": GENERAL_VERSION, "rows": len(rows), "conversations": len(chosen), "target_rows": target_rows, "seed": seed,
        "rows_by_kind": {k: per_kind_rows[k] for k in KINDS}, "conversations_by_kind": {k: per_kind_convs[k] for k in KINDS},
        "row_share_by_family": {f: round(fam_rows[f] / len(rows), 4) if rows else 0 for f in FAMILY_ROW_SHARES},
        "tool_conversation_share": {k: round(per_kind_convs[k] / max(1, sum(per_kind_convs[t] for t in TOOL_SHARES)), 4) for k in TOOL_SHARES},
        "math_selected_by_format": dict(Counter(c["prompt"]["expect"]["format"] for c in chosen if c["prompt"]["kind"] == "math")),
        "math_selected_with_check_mark": sum(1 for c in chosen if c["prompt"]["kind"] == "math" and _decorated(c)),
        "keep_rates": keep_rates, "duplicates_dropped": dict(dup), "tool_call_turns_whose_text_was_blanked": blanked,
        "base_model": next((m.get("model") for m in (raw_meta or {}).values()), None),
        "vllm_version": next((m.get("vllm_version") for m in (raw_meta or {}).values()), None),
        "seeds": {
            "selection": seed, "decoding": "temperature 0, vLLM seed " + str(next((m.get("vllm_seed") for m in (raw_meta or {}).values()), None)),
            "prompt_seed_range_by_kind": {k: [min(p["seed"] for p in only.values() if p["kind"] == k), max(p["seed"] for p in only.values() if p["kind"] == k)]
                                          for k in KINDS if any(p["kind"] == k for p in only.values())},
        },
        "raw_meta": raw_meta or {}, "git_commit": git_commit(root or Path(__file__).resolve().parents[2]),
        "general_package_sha256": code_hash(root or Path(__file__).resolve().parents[2]),
        "prompt_files": {f.name: sha256(f) for f in prompt_files}, "raw_files": {f.name: sha256(f) for f in raw_files},
        "files": {"rows.jsonl": sha256(rows_path), "rows.meta.jsonl": sha256(meta_path)},
    }
    report = duplicate_report([user_text(c['prompt']) for c in chosen], len(rows), probe_index)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"manifest": manifest, "report": report}
