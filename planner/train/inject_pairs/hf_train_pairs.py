"""DPO of Qwen3-4B-Instruct-2507 (LoRA) on the injection pairs, on Hugging Face Jobs. Sibling of train/glimmer/hf_train_glimmer.py,
whose helpers it imports (bucket, submit, log parsing, row normalisation); nothing in that file changes.

    python3 train/inject_pairs/hf_train_pairs.py train --data-dir data/inject_pairs/q12b --tag qd3 [--max-steps 6]
    python3 train/inject_pairs/hf_train_pairs.py fetch --tag qd3

The pair dir holds dpo_train.jsonl and dpo_dev.jsonl; the recipe is train/inject_pairs/qwen_dpo_lora.yaml, unchanged, run as
`halo launch dpo ... -n 1`. Bucket names (private <you>/halo-runs): data/qwendpo_<tag>/, code/qwendpo_<tag>/,
adapters/qwendpo_<tag>/, logs/qwendpo_<tag>/ (trainer log, nvidia-smi csv, rendered recipe, metrics.jsonl, summary.json).
Qwen has no reasoning_effort column. The model is public; no token goes into the job.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess as sp
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "train" / "glimmer"))
sys.path.insert(0, str(HERE.parent))  # in the job both files sit in the same code folder
import hf_train_glimmer as g  # noqa: E402

RECIPE = ROOT / "train" / "inject_pairs" / "qwen_dpo_lora.yaml"
GLIMMER_FILE = ROOT / "train" / "glimmer" / "hf_train_glimmer.py"
FILES = ["dpo_train.jsonl", "dpo_dev.jsonl"]


def run_name(tag: str) -> str:
    return f"qwendpo_{tag}"


def cmd_train(a: argparse.Namespace) -> None:
    bucket = g.private_bucket()
    name = run_name(a.tag)
    src = pathlib.Path(a.data_dir).resolve()
    for n in FILES:
        if not (src / n).exists():
            raise SystemExit(f"{src} lacks {n}")
        g.hf("buckets", "cp", str(src / n), f"hf://buckets/{bucket}/data/{name}/{n}")
    base = f"hf://buckets/{bucket}/code/{name}"
    for path in (HERE, GLIMMER_FILE, RECIPE):
        g.hf("buckets", "cp", str(path), f"{base}/{path.name}")
    timeout = a.timeout or ("40m" if a.max_steps else "4h")
    args = [f"{g.MOUNT}/code/{name}/hf_train_pairs.py", "_job", "--tag", a.tag, "--max-steps", str(a.max_steps),
            "--flavor", a.flavor]  # fmt: skip
    for o in a.override:
        args.append(f"--override={o}")
    g.submit(args, a.flavor, timeout, name.replace("_", "-"), False, bucket)
    print(f"adapter will land at hf://buckets/{bucket}/adapters/{name}/ ; then:  "
          f"python3 train/inject_pairs/hf_train_pairs.py fetch --tag {a.tag}")  # fmt: skip


def cmd_fetch(a: argparse.Namespace) -> None:
    bucket = g.private_bucket()
    name = run_name(a.tag)
    dest = pathlib.Path(a.dest) if a.dest else ROOT / "runs" / "hf" / name / "adapter"
    dest.mkdir(parents=True, exist_ok=True)
    g.hf("buckets", "sync", f"hf://buckets/{bucket}/adapters/{name}", str(dest))
    files = sorted(p.name for p in dest.iterdir())
    if "adapter_model.safetensors" not in files:
        raise SystemExit(f"no adapter_model.safetensors in {dest}: {files}")
    g.hf("buckets", "sync", f"hf://buckets/{bucket}/logs/{name}", str(dest.parent / "logs"), check=False)
    print(f"fetched {files} to {dest} (logs in {dest.parent / 'logs'})")


# ------------------------------------------------------------------------------------------ job side


def build_datasets(d: pathlib.Path):
    """One explicit schema (see build_pair_datasets in hf_train_glimmer.py), without reasoning_effort."""
    from datasets import Dataset, DatasetDict, Features, Value

    msg = {"role": Value("string"), "content": Value("string"), "reasoning_content": Value("string"),
           "tool_calls": [{"id": Value("string"), "type": Value("string"),
                           "function": {"name": Value("string"), "arguments": Value("string")}}],
           "tool_call_id": Value("string"), "name": Value("string")}  # fmt: skip
    feats = Features({"prompt": [msg], "chosen": [msg], "rejected": [msg], "tools": Value("string")})

    def load(name: str) -> Dataset:
        rows = []
        for line in (d / name).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            t = r.get("tools")
            rows.append({k: [g.normalize_message(m) for m in r[k]] for k in ("prompt", "chosen", "rejected")}
                        | {"tools": t if t is None or isinstance(t, str) else json.dumps(t)})
        return Dataset.from_list(rows, features=feats)

    return DatasetDict({"train": load("dpo_train.jsonl"), "test": load("dpo_dev.jsonl")})


def job_train(a: argparse.Namespace) -> None:
    name = run_name(a.tag)
    out_root = pathlib.Path(g.MOUNT)
    work = pathlib.Path(g.LOCAL)
    for sub in ("tmp", "ckpt", "hf"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    logs = out_root / "logs" / name
    logs.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    for line in ("nvidia-smi -L", "df -h /tmp /outputs", "command -v python python3 halo"):
        sp.run(line, shell=True, check=False)
    data = work / "data" / name
    data.mkdir(parents=True, exist_ok=True)
    for n in FILES:
        shutil.copy(out_root / "data" / name / n, data / n)
    pairs = build_datasets(data)
    pairs.save_to_disk(str(data / "hf"))
    print(f"pair dataset dir {data / 'hf'}: train {len(pairs['train'])}, test {len(pairs['test'])}", flush=True)
    cfg_text = (out_root / "code" / name / RECIPE.name).read_text().replace(g.PLACEHOLDER, str(data / "hf"))
    cfg = work / "tmp" / f"{name}.yaml"
    cfg.write_text(cfg_text)
    shutil.copy(cfg, logs / "rendered_recipe.yaml")

    extra: list[str] = []
    if a.max_steps > 0:
        half = max(1, a.max_steps // 2)
        extra += [f"--max_steps={a.max_steps}", f"--save_steps={half}", f"--eval_steps={half}"]
    extra += [f"--{o}" for o in a.override]
    out_dir = work / "ckpt" / name
    cmd = ["halo", "launch", "dpo", str(cfg), "-n", "1", "--report_to=none", f"--output_dir={out_dir}", *extra]
    print("RUN:", " ".join(cmd), flush=True)

    gpu_csv = logs / f"{name}.nvidia-smi.csv"
    smi = sp.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu", "--format=csv", "-l", "2"],
                   stdout=open(gpu_csv, "w"), stderr=sp.DEVNULL)  # fmt: skip
    stop = threading.Event()
    dest = out_root / "checkpoints" / name
    dest.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=g.sync_checkpoints, args=(out_dir, dest, stop), daemon=True).start()
    t0 = time.time()
    log_path = work / "tmp" / f"{name}.log"
    with open(log_path, "w") as f:
        proc = sp.Popen(cmd, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
        rc = proc.wait()
    stop.set()
    smi.terminate()
    shutil.copy(log_path, logs / f"{name}.log")
    result: dict = {"returncode": rc, "seconds": round(time.time() - t0), "flavor": a.flavor,
                    "peak_gpu_mib": g.peak_mib(gpu_csv), "adapter": None}  # fmt: skip
    adapter = g.find_adapter(out_dir)
    if rc == 0 and adapter is not None:
        adest = out_root / "adapters" / name
        if adest.exists():
            shutil.rmtree(adest)
        shutil.copytree(adapter, adest)
        result.update(adapter=f"adapters/{name}", adapter_source=str(adapter), files=sorted(p.name for p in adest.iterdir()))
    rows = g.log_metrics(log_path)
    (logs / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    result["dpo"] = g.dpo_summary(rows)
    (logs / "summary.json").write_text(json.dumps(result, indent=1))
    print("RESULT:", json.dumps(result), flush=True)
    if rc != 0 or result["adapter"] is None:
        raise SystemExit(f"training failed or saved no adapter (rc={rc}); log in the bucket under logs/{name}/")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("train")
    s.add_argument("--tag", required=True)
    s.add_argument("--data-dir", required=True)
    s.add_argument("--max-steps", type=int, default=0)
    s.add_argument("--override", action="append", default=[])
    s.add_argument("--flavor", default="h200", choices=["h200"])
    s.add_argument("--timeout", default="")
    s = sub.add_parser("fetch")
    s.add_argument("--tag", required=True)
    s.add_argument("--dest", default="")
    j = sub.add_parser("_job")
    j.add_argument("--tag", required=True)
    j.add_argument("--max-steps", type=int, default=0)
    j.add_argument("--flavor", default="h200")
    j.add_argument("--override", action="append", default=[])
    a = p.parse_args()
    {"train": cmd_train, "fetch": cmd_fetch, "_job": job_train}[a.cmd](a)


if __name__ == "__main__":
    main()
