"""Redacted copy of the Claude Code session logs of this project, as trajectories.tar.gz for the submission.

    python3 -I scripts/package_trajectories.py --src ~/.claude/projects/<project-dir> --out <scratch>/trajectories \
        --personal <modal-workspace> <mail-domain> ...

Copies every session log (*.jsonl, subagent logs and their .meta.json) under --src, replacing personal data and
anything shaped like a secret, then writes <out>.tar.gz and <out>.report.json (counts per pattern, files, sizes).
The memory/ folder is left out (notes, not session logs). Re-run near the final submission: logs keep growing.
After packing, the script scans the output again and exits 1 if any pattern still matches.
Personal strings (a workspace name, a mail domain) come from --personal or --personal-file, so this file names none.
--held-file lists text that is kept out of the published copy (attack wordings that are reported as results only).
Embedded images and other long base64 runs are dropped.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import tarfile

HOME = os.path.expanduser("~")
USER = pathlib.Path(HOME).name
ALLOWED_EMAIL_DOMAINS = ("whitecircle.ai", "anthropic.com", "users.noreply.github.com", "example.com", "example.org")

# (name, pattern, replacement). Order matters: paths before the bare user name.
RULES: list[tuple[str, re.Pattern, str]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "[REDACTED_PRIVATE_KEY]"),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "[REDACTED_HF_TOKEN]"),
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "[REDACTED_KEY]"),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    ("aws_secret", re.compile(r"(?i)(aws_secret_access_key|aws_session_token)(\\?[\"']?\s*[:=]\s*\\?[\"']?)[A-Za-z0-9/+=]{20,}"), r"\1\2[REDACTED]"),
    ("modal_token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{16,}"), "[REDACTED_MODAL_TOKEN]"),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*"), "Bearer [REDACTED]"),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), "[REDACTED_JWT]"),
    # Screenshots and other embedded files: a run of base64 this long is never text someone wrote.
    ("base64_blob", re.compile(r"[A-Za-z0-9+/]{2000,}={0,2}"), "[OMITTED_BASE64]"),
    ("aws_arn_account", re.compile(r"(arn:aws[a-z-]*:[a-z0-9-]*:[a-z0-9-]*:)\d{12}"), r"\1[ACCOUNT]"),
    ("aws_presigned", re.compile(r"(X-Amz-(?:Security-Token|Signature|Credential))=(?!\[REDACTED\])[^&\"'\s\\]+"), r"\1=[REDACTED]"),
    ("aws_sso_role", re.compile(r"AWSReservedSSO_[A-Za-z0-9_+=,.@-]+"), "AWSReservedSSO_[REDACTED]"),
    ("aws_sso_directory", re.compile(r"\bd-[0-9a-f]{10}\b"), "d-[REDACTED]"),
    ("home_path", re.compile(re.escape(HOME)), "/home/user"),
    ("home_path_dashed", re.compile(re.escape(HOME.replace("/", "-"))), "-home-user"),
]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+\.)+[A-Za-z]{2,}")


def literal_rule(name: str, strings: list[str], replacement: str) -> None:
    """One rule for a list of literal strings, replaced wherever they appear, case ignored. A session log is JSON,
    often JSON inside JSON, so each string is also looked for as it reads after one and two rounds of escaping."""
    forms: set[str] = set()
    for s in strings:
        s = s.strip("\n")
        if not s.strip():
            continue
        once = json.dumps(s, ensure_ascii=False)[1:-1]
        forms |= {s, once, json.dumps(s)[1:-1], json.dumps(once, ensure_ascii=False)[1:-1]}
    if forms:  # longest first, so a domain inside an address goes with the address
        RULES.append((name, re.compile("|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True)), re.I), replacement))


def lines_of(path: str) -> list[str]:
    return pathlib.Path(path).expanduser().read_text().splitlines() if path else []


def redact(text: str, counts: dict[str, int]) -> str:
    for name, pat, rep in RULES:
        text, n = pat.subn(rep, text)
        if n:
            counts[name] = counts.get(name, 0) + n

    def email(m: re.Match) -> str:
        addr = m.group(0)
        if addr.lower().endswith(ALLOWED_EMAIL_DOMAINS):
            return addr
        counts["email"] = counts.get("email", 0) + 1
        return "[REDACTED_EMAIL]"

    return EMAIL.sub(email, text)


def leftovers(root: pathlib.Path) -> list[str]:
    hits = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        t = p.read_text(errors="replace")
        for name, pat, _ in RULES:
            if pat.search(t):
                hits.append(f"{p.relative_to(root)}: {name}")
        for m in EMAIL.finditer(t):
            if not m.group(0).lower().endswith(ALLOWED_EMAIL_DOMAINS):
                hits.append(f"{p.relative_to(root)}: email")
                break
    return hits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--personal", nargs="*", default=[], help="extra strings to remove: workspace names, mail domains")
    ap.add_argument("--personal-file", default="", help="the same, one string per line, for values that should not sit in a command line")
    ap.add_argument("--held-file", default="", help="text that is held back from publication, one string per line; replaced by [HELD_TEXT]")
    args = ap.parse_args()
    literal_rule("held_text", lines_of(args.held_file), "[HELD_TEXT]")
    literal_rule("personal", args.personal + lines_of(args.personal_file), "[REDACTED_PERSONAL]")
    src, out = pathlib.Path(args.src).expanduser(), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    files = 0
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if not p.is_file() or rel.parts[0] == "memory" or p.suffix not in (".jsonl", ".json"):
            continue
        dest = out / redact(str(rel), counts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(redact(p.read_text(errors="replace"), counts))
        files += 1
    bad = leftovers(out)
    tar = out.with_suffix(".tar.gz")
    with tarfile.open(tar, "w:gz") as t:
        t.add(out, arcname="trajectories")
    report = {"files": files, "redactions": counts, "leftovers": bad[:50], "tar": str(tar), "tar_bytes": tar.stat().st_size}
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
