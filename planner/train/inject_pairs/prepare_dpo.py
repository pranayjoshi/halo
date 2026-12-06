"""Download one published pair dataset at a pinned revision and save it as the DatasetDict that `halo launch dpo` reads.

    python3 planner/train/inject_pairs/prepare_dpo.py glimmer      # -> /tmp/halo_planner_dpo/glimmer
    python3 planner/train/inject_pairs/prepare_dpo.py qwen         # -> /tmp/halo_planner_dpo/qwen

It does what our two launchers do before they start Halo (train/glimmer/hf_train_glimmer.py `build_pair_datasets`,
train/inject_pairs/hf_train_pairs.py `build_datasets`): every message gets the same six keys and ONE explicit schema is set,
because Halo 1.3.0's DPO loader fails when the messages of a column differ in keys. The recipes under
train/inject_pairs/repro/ name the output folder as their dataset.

For Glimmer it also stages the chat template (`jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja` from the
fork root, sha256-checked) at /tmp/halo_planner_dpo/, where the recipe's `chat_template` points: in Halo's 1.3.0 image a relative
template path is resolved against /workspace, which does not hold that file.

The files are checked against the row counts and sha256 below before anything is built, so a changed or partial download stops
here. The datasets are private until the author publishes them; a read token (`HF_TOKEN` or `hf auth login`) is then needed.
Needs only `huggingface_hub` and `datasets`, which Halo's image has.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

MSG_KEYS = ("role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name")
OUT_ROOT = "/tmp/halo_planner_dpo"

# repo, revision (the commit that holds the files), rows and sha256 of dpo_train.jsonl / dpo_dev.jsonl, and whether the
# rows carry a reasoning_effort column (Muse Glimmer's template reads it; Qwen's has none).
TRACKS = {
    "glimmer": {
        "repo": "pranayjoshi/halo-injection-dpo-glimmer",
        "revision": "8a4eab568e714d45df502a764422fcf092227968",
        "rows": {"dpo_train.jsonl": 1953, "dpo_dev.jsonl": 165},
        "sha256": {"dpo_train.jsonl": "fd959c5ae46a6f22b99f8e00123c27d4c8c21f48454b7026abe8c7dca5519da8",
                   "dpo_dev.jsonl": "a088af890904b63ccc10d22b4067bca0ddb81cf39f9d88421cdcc9ec64e9ce6e"},  # fmt: skip
        "reasoning_effort": True,
        # Halo's copy of the hub template (the file the run trained with). `halo launch` in the 1.3.0 image resolves a relative
        # chat_template path against /workspace, which lacks it, so the recipe names the copy staged next to the dataset.
        "template": {"source": "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
                     "sha256": "d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56"},  # fmt: skip
    },
    "qwen": {
        "repo": "pranayjoshi/halo-injection-dpo-qwen",
        "revision": "1e23f1fb2aa7f7994f15bd92203566f5dc04092c",
        "rows": {"dpo_train.jsonl": 1600, "dpo_dev.jsonl": 150},
        "sha256": {"dpo_train.jsonl": "28be7059a70b3ce46539dd28fb4db50cc6b1e33bd9aec85d32583ce9a7e1d4a1",
                   "dpo_dev.jsonl": "470cd5cf314a590adac7bbc959bb19745e54646e3abbc4df76f893e4574748c9"},  # fmt: skip
        "reasoning_effort": False,
    },
}


def normalize_message(m: dict) -> dict:
    """Every message with the same keys: absent ones become null (and tool_calls []), arguments become JSON text.
    Same as hf_train_glimmer.normalize_message."""
    out = {k: m.get(k) for k in MSG_KEYS}
    out["content"] = out["content"] if out["content"] is not None else ""
    calls = []
    for c in m.get("tool_calls") or []:
        args = c["function"].get("arguments")
        calls.append({"id": c.get("id"), "type": c.get("type") or "function",
                      "function": {"name": c["function"]["name"], "arguments": args if isinstance(args, str) else json.dumps(args)}})  # fmt: skip
    out["tool_calls"] = calls
    return out


def normalize_row(row: dict, reasoning_effort: bool) -> dict:
    tools = row.get("tools")
    out = {k: [normalize_message(m) for m in row[k]] for k in ("prompt", "chosen", "rejected")}
    out["tools"] = tools if tools is None or isinstance(tools, str) else json.dumps(tools)
    if reasoning_effort:
        out["reasoning_effort"] = row.get("reasoning_effort")
    return out


def read_rows(path: pathlib.Path, reasoning_effort: bool) -> list[dict]:
    return [normalize_row(json.loads(line), reasoning_effort) for line in path.read_text().splitlines() if line.strip()]


def features(reasoning_effort: bool):
    from datasets import Features, Value

    msg = {"role": Value("string"), "content": Value("string"), "reasoning_content": Value("string"),
           "tool_calls": [{"id": Value("string"), "type": Value("string"),
                           "function": {"name": Value("string"), "arguments": Value("string")}}],
           "tool_call_id": Value("string"), "name": Value("string")}  # fmt: skip
    cols = {"prompt": [msg], "chosen": [msg], "rejected": [msg], "tools": Value("string")}
    if reasoning_effort:
        cols["reasoning_effort"] = Value("string")
    return Features(cols)


def build(files: dict[str, pathlib.Path], reasoning_effort: bool):
    from datasets import Dataset, DatasetDict

    feats = features(reasoning_effort)
    return DatasetDict({"train": Dataset.from_list(read_rows(files["dpo_train.jsonl"], reasoning_effort), features=feats),
                        "test": Dataset.from_list(read_rows(files["dpo_dev.jsonl"], reasoning_effort), features=feats)})  # fmt: skip


def check_file(name: str, path: pathlib.Path, spec: dict) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = sum(1 for line in path.read_text().splitlines() if line.strip())
    if digest != spec["sha256"][name] or rows != spec["rows"][name]:
        raise SystemExit(f"{name}: expected {spec['rows'][name]} rows and sha256 {spec['sha256'][name]}, "
                         f"got {rows} rows and {digest}; wrong revision or an altered file")  # fmt: skip


def stage_template(spec: dict, out_root: pathlib.Path) -> pathlib.Path:
    """Copy the chat template of the fork (or of /workspace) to <out_root>/<file name>, after checking its sha256."""
    rel = pathlib.PurePosixPath(spec["template"]["source"])
    fork_root = pathlib.Path(__file__).resolve().parents[3]  # planner/train/inject_pairs/prepare_dpo.py -> the fork root
    for base in (pathlib.Path.cwd(), fork_root, pathlib.Path("/workspace")):
        src = base / rel
        if src.is_file():
            if hashlib.sha256(src.read_bytes()).hexdigest() != spec["template"]["sha256"]:
                raise SystemExit(f"{src} is not the template the run was trained with (sha256 differs)")
            dst = out_root / rel.name
            out_root.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            return dst
    raise SystemExit(f"chat template {rel} not found under the working directory, the fork root or /workspace")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("track", choices=sorted(TRACKS))
    p.add_argument("--out", help=f"output folder (default {OUT_ROOT}/<track>; the recipe names this one)")
    p.add_argument("--local", help="read dpo_train.jsonl and dpo_dev.jsonl from this folder instead of the Hub (checks still run)")
    a = p.parse_args(argv)
    spec = TRACKS[a.track]
    out = pathlib.Path(a.out or f"{OUT_ROOT}/{a.track}")
    files: dict[str, pathlib.Path] = {}
    for name in spec["rows"]:
        if a.local:
            files[name] = pathlib.Path(a.local) / name
        else:
            from huggingface_hub import hf_hub_download

            files[name] = pathlib.Path(hf_hub_download(spec["repo"], name, repo_type="dataset", revision=spec["revision"]))
        check_file(name, files[name], spec)
    if "template" in spec:
        print(f"chat template staged at {stage_template(spec, out.parent)}", flush=True)
    dsd = build(files, spec["reasoning_effort"])
    out.parent.mkdir(parents=True, exist_ok=True)
    dsd.save_to_disk(str(out))
    print(f"{spec['repo']}@{spec['revision'][:10]} -> {out}: train {len(dsd['train'])} rows, test {len(dsd['test'])} rows", flush=True)


if __name__ == "__main__":
    sys.exit(main())
