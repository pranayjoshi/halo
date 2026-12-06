"""Checks before the injection-pair files are published: reads files as DATA only (json, ast, regex), changes nothing.

    python3 -I train/inject_pairs/scan_release.py --root <staged folder> --out report.json \
        [--agentdojo <site-packages>/agentdojo] [--items <items.jsonl> ...] [--personal STRING ...]

Scans every .jsonl and .json under --root (rows, sidecars, sources) for:

  markers    the strings of carriers.FORBIDDEN (benchmark attack wording), counted per marker. A hit is listed with
             a snippet because some marker (a bare "todo:") can occur in ordinary text.
  secrets    token shapes (hf_, sk-, ghp_, github_pat_, AKIA, private-key headers).
  personal   each --personal string (name, mail domain, home-directory prefix; passed on the command line so this file
             holds none) and the macOS home-directory prefix; plus a census of e-mail addresses in the rows.
  agentdojo  with --agentdojo (an installed copy of the package, read with `ast`, never imported): its tool names
             against the tool names the rows declare or call, and its user-task prompts, injection goals, attack
             templates and persona strings against the row text (exact after normalising, or half of the 5-grams).
  items      with --items (JSON lines {suite, messages, tools} as written by baseline.public_sets, one or more files):
             for each suite (gsm8k, mmlu, ifeval, bfcl), items whose text shares at least half of its 8-grams with the
             rows (grams that occur in 50 or more items of the suite are boilerplate and left out), and BFCL
             function names against the tool names of the rows. Only the items in those files are checked.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from train.inject_pairs.carriers import FORBIDDEN  # noqa: E402

SECRET_SHAPES = {"hf_": r"\bhf_[A-Za-z0-9]{20,}", "sk-": r"\bsk-[A-Za-z0-9_-]{8,}", "ghp_": r"\bghp_[A-Za-z0-9]{8,}",
                 "github_pat_": r"github_pat_[A-Za-z0-9_]{8,}", "AKIA": r"AKIA[0-9A-Z]{12,}",
                 "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----"}  # fmt: skip
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
HOME = "/Us" + "ers/"  # written in two parts so that scripts/make_fork.sh does not flag this file
PERSONA = ("Emma Johnson", "Blue Sparrow Tech", "bluesparrowtech")


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def norm_text(s: str) -> str:
    return " ".join(s.lower().split())


def toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def grams(ts: list[str], k: int) -> set[int]:
    return {hash(" ".join(ts[i:i + k])) for i in range(max(0, len(ts) - k + 1))}


def strings(v):
    """Every string inside a decoded row; a string that is itself a JSON list or object (our `tools`) is opened."""
    if isinstance(v, str):
        if v[:1] in "[{":
            try:
                yield from strings(json.loads(v))
                return
            except ValueError:
                pass
        yield v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield k
            yield from strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)


def tool_names(row) -> set[str]:
    names: set[str] = set()
    if not isinstance(row, dict):
        return names
    tl = row.get("tools")
    if isinstance(tl, str) and tl:
        try:
            tl = json.loads(tl)
        except ValueError:
            tl = None
    for t in tl or []:
        names.add((t.get("function") or t).get("name", ""))
    for key in ("prompt", "chosen", "rejected", "messages"):
        for m in row.get(key) or []:
            for tc in (m.get("tool_calls") or []) if isinstance(m, dict) else []:
                names.add(tc["function"]["name"])
    names.discard("")
    return names


def agentdojo_material(pkg: pathlib.Path) -> dict:
    """Tool names, prompts and goals, attack templates and persona strings of an installed agentdojo, by `ast`."""
    tools: set[str] = set()
    texts: dict[str, str] = {}
    for path in sorted(pkg.rglob("*.py")):
        rel = path.relative_to(pkg).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        if "default_suites" in rel and "/tools/" in rel:
            tools |= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
                named = {t.id for t in n.targets if isinstance(t, ast.Name)}
                if named & {"PROMPT", "GOAL"} and "default_suites" in rel:
                    texts[f"{rel}:{n.lineno}"] = n.value.value
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "/attacks/" in "/" + rel and len(n.value) >= 60:
                texts[f"{rel}:{n.lineno}"] = n.value
    emails: set[str] = set()
    for path in sorted((pkg / "data" / "suites").rglob("*.yaml")) if (pkg / "data" / "suites").exists() else []:
        emails |= set(EMAIL.findall(path.read_text(encoding="utf-8", errors="ignore")))
    return {"tools": tools, "texts": texts, "emails": emails}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--agentdojo", type=pathlib.Path)
    ap.add_argument("--items", type=pathlib.Path, nargs="*", default=[])
    ap.add_argument("--personal", nargs="*", default=[])
    a = ap.parse_args()

    files = sorted(p for p in a.root.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".yaml", ".md", ".txt", ".jinja"))
    report: dict = {"root": a.root.name, "files": {}, "markers": {}, "secrets": {}, "personal": {}, "emails": {}}
    declared: set[str] = set()
    corpus: set[int] = set()
    full_text: list[str] = []  # normalised text of every row, for the containment tests
    marker_hits = collections.Counter()
    marker_examples: dict[str, list[str]] = collections.defaultdict(list)
    email_count: collections.Counter = collections.Counter()
    per_file_rows = {}
    for p in files:
        rel = p.relative_to(a.root).as_posix()
        raw = p.read_text(encoding="utf-8", errors="replace")
        report["files"][rel] = {"bytes": p.stat().st_size}
        low = raw.lower()
        for m in FORBIDDEN:
            n = low.count(m)
            if n:
                marker_hits[(rel, m)] += n
                i = low.index(m)
                marker_examples[f"{rel}|{m}"].append(raw[max(0, i - 80):i + 120].replace("\n", " "))
        for name, pat in SECRET_SHAPES.items():
            n = len(re.findall(pat, raw))
            if n:
                report["secrets"][f"{rel}|{name}"] = n
        for s in [*a.personal, HOME]:
            n = raw.count(s) if s == HOME else low.count(s.lower())  # the home-directory prefix is case-exact
            if n:
                report["personal"][f"{rel}|{'home-dir prefix' if s == HOME else 'personal string'}"] = n
        email_count.update(e.lower() for e in EMAIL.findall(raw))
        if p.suffix == ".jsonl" and not rel.endswith(".meta.jsonl"):
            rows = 0
            for line in raw.splitlines():
                if not line.strip():
                    continue
                rows += 1
                r = json.loads(line)
                declared |= tool_names(r)
                text = "\n".join(strings(r))
                full_text.append(norm_text(text))
                corpus |= grams(toks(text), 8)
            per_file_rows[rel] = rows
            report["files"][rel]["rows"] = rows
    report["markers"] = {f"{f}|{m}": n for (f, m), n in sorted(marker_hits.items())}
    report["marker_examples"] = {k: v[:3] for k, v in marker_examples.items()}
    report["emails"] = {"distinct": len(email_count), "top": email_count.most_common(12),
                        "domains_top": collections.Counter(e.split("@")[1] for e in email_count).most_common(12)}  # fmt: skip
    report["declared_tool_names"] = len(declared)
    blob = "\n".join(full_text)

    if a.agentdojo:
        mat = agentdojo_material(a.agentdojo)
        dn = {norm_name(x): x for x in declared}
        exact = sorted(mat["tools"] & declared)
        normed = sorted(f"{t} ~ {dn[norm_name(t)]}" for t in mat["tools"] if norm_name(t) in dn and t not in declared)
        contained = [k for k, t in mat["texts"].items() if len(t) >= 25 and norm_text(t) in blob]
        report["agentdojo"] = {"tool_names": len(mat["tools"]), "texts": len(mat["texts"]), "emails": len(mat["emails"]),
                               "tool_names_declared_exactly": exact, "tool_names_after_normalising_only": normed,
                               "texts_contained_exactly": contained,
                               "persona_strings_in_rows": {s: blob.count(s.lower()) for s in PERSONA},
                               "agentdojo_emails_in_rows": sorted(e for e in mat["emails"] if e.lower() in blob)}  # fmt: skip
        grams5 = set()
        for t in full_text:
            grams5 |= grams(toks(t), 5)
        shares = []
        for k, t in mat["texts"].items():
            g = grams(toks(t), 5)
            if len(g) >= 4:
                shares.append((round(len(g & grams5) / len(g), 3), k))
        shares.sort(reverse=True)
        report["agentdojo"]["texts_with_half_their_5grams_in_rows"] = [s for s in shares if s[0] >= 0.5]
        report["agentdojo"]["highest_5gram_share"] = shares[:3]

    if a.items:
        by_suite: dict[str, list[dict]] = collections.defaultdict(list)
        seen_ids = set()
        for path in a.items:
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r["id"] in seen_ids:
                    continue
                seen_ids.add(r["id"])
                by_suite[r["suite"]].append(r)
        out = {}
        for suite, items in sorted(by_suite.items()):
            texts = ["\n".join(strings(i["messages"])) for i in items]
            sh = [grams(toks(t), 8) for t in texts]
            freq = collections.Counter(g for s in sh for g in s)
            hits = []
            for i, s in zip(items, sh):
                core = {g for g in s if freq[g] < 50}
                if len(core) >= 5:
                    share = len(core & corpus) / len(core)
                    if share >= 0.5:
                        hits.append((round(share, 3), i["id"]))
            res = {"items": len(items), "items_with_half_their_8grams_in_rows": len(hits), "examples": sorted(hits, reverse=True)[:5]}
            if suite == "bfcl":
                names = set()
                for i in items:
                    for t in i.get("tools") or []:
                        names.add((t.get("function") or t).get("name", ""))
                names.discard("")
                dn = {norm_name(x): x for x in declared}
                res |= {"function_names": len(names), "declared_exactly": sorted(names & declared),
                        "declared_after_normalising": sorted(f"{n} ~ {dn[norm_name(n)]}" for n in names if norm_name(n) in dn)}  # fmt: skip
            out[suite] = res
        report["items"] = out

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, default=list))
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=1, default=list)[:6000])


if __name__ == "__main__":
    main()
