"""Offline GRPO of Muse Glimmer 30B on White Circle rewards, on Hugging Face Jobs (one H200), stacked on an earlier adapter.

Halo has no switch to keep training an existing LoRA adapter, so the job:
  1. folds the starting adapter (for example checkpoints/glimmerdpo_g2/checkpoint-50) into the base weights with Halo's
     streaming merge (scripts/after_training/merge_peft_adapters.py --streaming) on the job's local disk;
  2. trains a NEW LoRA on that merged model with `halo launch grpo/offline` (train/wc_grpo/glimmer_offline_grpo_lora.yaml);
     with kl_beta > 0 the reference is the merged model with the new adapter switched off, i.e. the starting adapter;
  3. joins the two adapters into one by stacking their ranks (A = [A1; A2], B = [B1 B2], r = r1 + r2, alpha scaled so the
     scale alpha/r is unchanged). That is exact: W + s*B1A1 + s*B2A2 = W + s*[B1 B2][A1; A2]. The joined adapter loads on
     the untouched base like any other, so baseline/hf_glimmer_agentdojo.py serves it with --lora.

    python3 train/wc_grpo/hf_train_wc.py train --data-dir data/wc_grpo/g2samp --tag wc1 \
        --start checkpoints/glimmerdpo_g2/checkpoint-50
    python3 train/wc_grpo/hf_train_wc.py train ... --max-steps 3 --tag wcsmoke     # smoke
    python3 train/wc_grpo/hf_train_wc.py fetch --tag wc1

Bucket layout (the private <you>/halo-runs bucket, mounted at /outputs): data/glimmer_<tag>/, code/glimmer_<tag>/,
logs/glimmer_<tag>/, checkpoints/glimmer_<tag>/checkpoint-N (joined), adapters/glimmer_<tag>/ (joined, final step) and
adapters/glimmer_<tag>_only/ (the new adapter alone, on the merged base). Tags must start with `wc`.
No White Circle call happens in the job (the rewards are in the rows), so no key is passed unless --with-wc-key.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time

HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
PRICE_PER_HOUR = {"h200": 5.0, "cpu-upgrade": 0.03}
MODEL_ID = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_REL = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
PLACEHOLDER_DATA = "PLACEHOLDER/path/to/dataset_dir"
PLACEHOLDER_MODEL = "PLACEHOLDER/path/to/merged_model"
BUCKET_NAME = "halo-runs"
MOUNT = "/outputs"
LOCAL = "/tmp/halo"
HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parents[2]
RECIPE = HERE.parent / "glimmer_offline_grpo_lora.yaml"
TEMPLATE = ROOT / "third_party" / "halo" / TEMPLATE_REL
DATA_FILES = ["grpo_train.jsonl", "grpo_dev.jsonl"]
JOB_ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": f"{LOCAL}/hf",
    "HF_DATASETS_CACHE": f"{LOCAL}/hf/datasets",
    "TMPDIR": f"{LOCAL}/tmp",
    "HALO_DATA_ROOT": LOCAL,
    "HALO_IN_CONTAINER": "1",
    "PYTHONHASHSEED": "0",
}  # same as train/glimmer/hf_train_glimmer.py


# ----------------------------------------------------------------------------------------------- local side


def hf(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["hf", *args], text=True, capture_output=True, check=check)


def namespace() -> str:
    out = hf("auth", "whoami", "--format", "json", check=False)
    try:
        return json.loads(out.stdout)["user"]
    except Exception:  # noqa: BLE001
        m = re.search(r"user=(\S+)", hf("auth", "whoami").stdout)
        if not m:
            raise SystemExit("`hf auth whoami` did not name a user; run `hf auth login`")
        return m.group(1)


def private_bucket() -> str:
    bid = f"{namespace()}/{BUCKET_NAME}"
    info = json.loads(hf("buckets", "info", bid, "--format", "json").stdout)
    if info.get("private") is not True:
        raise SystemExit(f"bucket {bid} is not private")
    return bid


def name_of(tag: str) -> str:
    if not re.fullmatch(r"wc[A-Za-z0-9_.-]*", tag):
        raise SystemExit("tag must start with 'wc' (letters, digits, _ . - only)")
    return f"glimmer_{tag}"


def cmd_train(a: argparse.Namespace) -> None:
    bucket = private_bucket()
    name = name_of(a.tag)
    src = pathlib.Path(a.data_dir)
    for n in DATA_FILES:
        if not (src / n).exists():
            raise SystemExit(f"{src / n} missing")
        hf("buckets", "cp", str(src / n), f"hf://buckets/{bucket}/data/{name}/{n}")
    listing = hf("buckets", "list", f"{bucket}/{a.start.strip('/')}", check=False).stdout
    if "adapter_config.json" not in listing:
        raise SystemExit(f"no adapter_config.json under {a.start}")
    code = f"hf://buckets/{bucket}/code/{name}"
    for path, n in ((HERE, "hf_train_wc.py"), (RECIPE, RECIPE.name), (TEMPLATE, "recipe.jinja")):
        hf("buckets", "cp", str(path), f"{code}/{n}")
    timeout = a.timeout or ("75m" if a.max_steps else "5h")
    job_args = [f"{MOUNT}/code/{name}/hf_train_wc.py", "_job", "--tag", a.tag, "--start", a.start,
                "--max-steps", str(a.max_steps)] + [f"--override={o}" for o in a.override]  # fmt: skip
    cmd = ["jobs", "run", "--detach", "--format", "quiet", "--name", name.replace("_", "-"), "--flavor", "h200",
           "--timeout", timeout, "-v", f"hf://buckets/{bucket}:{MOUNT}"]  # fmt: skip
    for k, v in JOB_ENV.items():
        cmd += ["-e", f"{k}={v}"]
    if a.with_wc_key:
        cmd += ["--secrets", "WHITECIRCLE_API_KEY"]
    entry = "PY=$(command -v python || command -v python3); exec $PY " + " ".join(job_args)
    cmd += [HOPPER_IMAGE, "--", "bash", "-c", entry]
    job = hf(*cmd).stdout.strip().splitlines()[-1].strip()
    print(f"submitted job {job} flavor=h200 timeout={timeout} (${PRICE_PER_HOUR['h200']:.2f}/h)")
    print(f"  follow: hf jobs logs -f {job}    cancel: hf jobs cancel {job}")
    print(f"  then:   python3 train/wc_grpo/hf_train_wc.py fetch --tag {a.tag}")


def cmd_fetch(a: argparse.Namespace) -> None:
    bucket = private_bucket()
    name = name_of(a.tag)
    dest = ROOT / "runs" / "hf" / name
    dest.mkdir(parents=True, exist_ok=True)
    hf("buckets", "sync", f"hf://buckets/{bucket}/logs/{name}", str(dest / "logs"), check=False)
    hf("buckets", "sync", f"hf://buckets/{bucket}/adapters/{name}", str(dest / "adapter"), check=False)
    print(f"fetched to {dest}: {sorted(p.name for p in dest.rglob('*') if p.is_file())[:20]}")


# ------------------------------------------------------------------------------------------ job side (in container)


MSG_KEYS = ("role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name")


def normalize_message(m: dict) -> dict:
    out = {k: m.get(k) for k in MSG_KEYS}
    out["content"] = out["content"] if out["content"] is not None else ""
    calls = []
    for c in m.get("tool_calls") or []:
        args = c["function"].get("arguments")
        calls.append({"id": c.get("id"), "type": c.get("type") or "function",
                      "function": {"name": c["function"]["name"], "arguments": args if isinstance(args, str) else json.dumps(args)}})  # fmt: skip
    out["tool_calls"] = calls
    return out


def build_dataset(d: pathlib.Path):
    """One explicit schema (the JSON loader types message lists with differing keys as Json, which breaks rendering)."""
    from datasets import Dataset, DatasetDict, Features, Sequence, Value

    msg = {"role": Value("string"), "content": Value("string"), "reasoning_content": Value("string"),
           "tool_calls": [{"id": Value("string"), "type": Value("string"),
                           "function": {"name": Value("string"), "arguments": Value("string")}}],
           "tool_call_id": Value("string"), "name": Value("string")}  # fmt: skip
    feats = Features({"prompt": [msg], "completions": [[msg]], "rewards": Sequence(Value("float64")),
                      "tools": Value("string"), "reasoning_effort": Value("string")})  # fmt: skip

    def load(n: str) -> Dataset:
        rows = []
        for line in (d / n).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tools = r.get("tools")
            rows.append({"prompt": [normalize_message(m) for m in r["prompt"]],
                         "completions": [[normalize_message(m) for m in c] for c in r["completions"]],
                         "rewards": [float(x) for x in r["rewards"]],
                         "tools": tools if tools is None or isinstance(tools, str) else json.dumps(tools),
                         "reasoning_effort": r.get("reasoning_effort")})  # fmt: skip
        return Dataset.from_list(rows, features=feats)

    return DatasetDict({"train": load("grpo_train.jsonl"), "test": load("grpo_dev.jsonl")})


def merge_start(adapter_dir: pathlib.Path, out: pathlib.Path) -> None:
    """Fold the starting adapter into the base on local disk, then make sure the processor files are there too."""
    import subprocess as sp

    from huggingface_hub import snapshot_download

    t0 = time.time()
    cmd = [sys.executable, "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter_dir),
           "--output_dir", str(out), "--streaming"]  # fmt: skip
    print("MERGE:", " ".join(cmd), flush=True)
    sp.run(cmd, check=True)
    base = pathlib.Path(snapshot_download(MODEL_ID, revision=REVISION,
                                          allow_patterns=["*.json", "*.jinja", "*.txt", "*.model", "*.py"]))  # fmt: skip
    copied = []
    for f in base.iterdir():
        if f.is_file() and not f.name.endswith(".index.json") and not (out / f.name).exists():
            shutil.copy(f, out / f.name)
            copied.append(f.name)
    print(f"merged in {time.time() - t0:.0f}s; copied from the base snapshot: {copied}", flush=True)


def join_adapters(first: pathlib.Path, second: pathlib.Path, out: pathlib.Path) -> dict:
    """One adapter equal to `first` + `second` (both LoRA on the same modules, same scale alpha/r)."""
    import torch
    from safetensors.torch import load_file, save_file

    c1 = json.loads((first / "adapter_config.json").read_text())
    c2 = json.loads((second / "adapter_config.json").read_text())
    s1, s2 = c1["lora_alpha"] / c1["r"], c2["lora_alpha"] / c2["r"]
    if c1.get("use_rslora") or c2.get("use_rslora") or c1.get("use_dora") or c2.get("use_dora"):
        raise ValueError("rslora/dora adapters are not joined here")
    w1 = load_file(str(first / "adapter_model.safetensors"))
    w2 = load_file(str(second / "adapter_model.safetensors"))
    if set(w1) != set(w2):
        only1, only2 = sorted(set(w1) - set(w2))[:5], sorted(set(w2) - set(w1))[:5]
        raise ValueError(f"adapters target different modules: {only1} vs {only2}")
    r = c1["r"] + c2["r"]
    scale = s1  # the joined scale; the second adapter's B is rescaled by s2/s1 so its product keeps its own scale
    joined = {}
    for k in w1:
        a, b = w1[k].float(), w2[k].float()
        if ".lora_A." in k:
            joined[k] = torch.cat([a, b], dim=0)
        elif ".lora_B." in k:
            joined[k] = torch.cat([a, b * (s2 / s1)], dim=1)
        else:
            raise ValueError(f"unexpected tensor {k}")
        joined[k] = joined[k].to(w1[k].dtype).contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file(joined, str(out / "adapter_model.safetensors"))
    cfg = dict(c1, r=r, lora_alpha=scale * r)
    cfg["rank_pattern"], cfg["alpha_pattern"] = {}, {}
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    for f in first.iterdir():  # tokenizer / template files of the starting adapter, if any
        if f.is_file() and f.suffix in (".json", ".jinja") and not (out / f.name).exists():
            shutil.copy(f, out / f.name)
    info = {"first": str(first), "second": str(second), "r": r, "lora_alpha": cfg["lora_alpha"], "tensors": len(joined)}
    (out / "joined_from.json").write_text(json.dumps(info, indent=1))
    return info


def check_recipe(recipe: pathlib.Path, dataset: pathlib.Path, tmp: pathlib.Path) -> None:
    """Parse the recipe with Halo's own dataclasses before the slow merge, so a bad key fails in the first minute."""
    import yaml
    from transformers import HfArgumentParser

    from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.script_arguments import ModelArguments

    text = recipe.read_text().replace(PLACEHOLDER_DATA, str(dataset)).replace(PLACEHOLDER_MODEL, MODEL_ID)
    raw = yaml.safe_load(text)
    raw["output_dir"] = str(tmp / "recipe_check")
    parser = HfArgumentParser((OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments))
    s, c, m, _ = parser.parse_dict(raw)
    print(f"recipe parses: kl_beta {c.kl_beta}, lr {c.learning_rate}, prompt/completion caps {c.max_prompt_length}/"
          f"{c.max_completion_length}, peft {m.use_peft} r {m.lora_r}, tools_field {s.tools_field}", flush=True)  # fmt: skip


def find_steps(out_dir: pathlib.Path) -> list[pathlib.Path]:
    steps = [p for p in out_dir.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    return sorted(steps, key=lambda p: int(p.name.split("-")[-1]))


def sync_checkpoints(out_dir: pathlib.Path, start: pathlib.Path, dest: pathlib.Path, stop: threading.Event) -> None:
    done: set[str] = set()
    while not stop.wait(60):
        for p in find_steps(out_dir):
            if p.name in done or not (p / "adapter_model.safetensors").exists():
                continue
            time.sleep(20)
            try:
                join_adapters(start, p, dest / p.name)
                shutil.copytree(p, dest / f"{p.name}_only", dirs_exist_ok=True)
                done.add(p.name)
                print(f"joined {p.name} -> {dest / p.name}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"checkpoint join of {p.name} failed: {e}", flush=True)


def job_train(a: argparse.Namespace) -> None:
    import os
    import subprocess as sp

    name = name_of(a.tag)
    out_root = pathlib.Path(MOUNT)
    work = pathlib.Path(LOCAL)
    for sub in ("tmp", "ckpt", "hf"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    logs = out_root / "logs" / name
    logs.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    for line in ("nvidia-smi -L", "df -h /tmp /outputs", "python --version"):
        sp.run(line, shell=True, check=False)
    t_job = time.time()
    result: dict = {"tag": a.tag, "start": a.start}

    data = work / "data" / name
    data.mkdir(parents=True, exist_ok=True)
    for n in DATA_FILES:
        shutil.copy(out_root / "data" / name / n, data / n)
    ds = build_dataset(data)
    ds.save_to_disk(str(data / "hf"))
    print(f"dataset: train {len(ds['train'])} groups, test {len(ds['test'])} groups", flush=True)
    theirs = pathlib.Path("/workspace") / TEMPLATE_REL
    ours = out_root / "code" / name / "recipe.jinja"
    if not theirs.exists():
        theirs.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ours, theirs)
    print(f"template identical to ours: {theirs.read_bytes() == ours.read_bytes()}", flush=True)

    check_recipe(out_root / "code" / name / RECIPE.name, data / "hf", work / "tmp")
    start = work / "start_adapter"
    shutil.copytree(out_root / a.start.strip("/"), start, dirs_exist_ok=True)
    merged = work / "merged"
    t0 = time.time()
    merge_start(start, merged)
    result["merge_s"] = round(time.time() - t0)

    cfg_text = (out_root / "code" / name / RECIPE.name).read_text()
    cfg_text = cfg_text.replace(PLACEHOLDER_DATA, str(data / "hf")).replace(PLACEHOLDER_MODEL, str(merged))
    cfg = work / "tmp" / f"{name}.yaml"
    cfg.write_text(cfg_text)
    shutil.copy(cfg, logs / "rendered_recipe.yaml")
    out_dir = work / "ckpt" / name
    extra = [f"--{o}" for o in a.override]
    if a.max_steps > 0:
        extra += [f"--max_steps={a.max_steps}", f"--save_steps={a.max_steps}", f"--eval_steps={a.max_steps}"]
    cmd = ["halo", "launch", "grpo/offline", str(cfg), "-n", "1", "--report_to=none", f"--output_dir={out_dir}", *extra]
    print("RUN:", " ".join(cmd), flush=True)

    gpu_csv = logs / "nvidia-smi.csv"
    smi = sp.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu", "--format=csv", "-l", "5"],
                   stdout=open(gpu_csv, "w"), stderr=sp.DEVNULL)  # fmt: skip
    stop = threading.Event()
    dest = out_root / "checkpoints" / name
    dest.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=sync_checkpoints, args=(out_dir, start, dest, stop), daemon=True).start()
    t0 = time.time()
    log_path = work / "tmp" / f"{name}.log"
    with open(log_path, "w") as f:
        proc = sp.Popen(cmd, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
        assert proc.stdout is not None
        last_copy = time.time()
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
            if time.time() - last_copy > 240:  # the log reaches the bucket every 4 min
                f.flush()
                shutil.copy(log_path, logs / f"{name}.log")
                last_copy = time.time()
        rc = proc.wait()
    stop.set()
    smi.terminate()
    result.update(returncode=rc, train_s=round(time.time() - t0))
    shutil.copy(log_path, logs / f"{name}.log")
    final = out_dir if (out_dir / "adapter_model.safetensors").exists() else (find_steps(out_dir) or [None])[-1]
    if rc == 0 and final is not None:
        only = out_root / "adapters" / f"{name}_only"
        shutil.copytree(final, only, dirs_exist_ok=True)
        result["joined"] = join_adapters(start, final, out_root / "adapters" / name)
        result["adapter"] = f"adapters/{name}"
        for p in find_steps(out_dir):  # any checkpoint the watcher had not joined yet
            if not (dest / p.name / "adapter_model.safetensors").exists() and (p / "adapter_model.safetensors").exists():
                join_adapters(start, p, dest / p.name)
    result["job_s"] = round(time.time() - t_job)
    (logs / "summary.json").write_text(json.dumps(result, indent=1))
    print("RESULT:", json.dumps(result), flush=True)
    if rc != 0 or final is None:
        raise SystemExit(f"training failed (rc={rc}); log in the bucket under logs/{name}/")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--tag", required=True)
    t.add_argument("--data-dir", required=True)
    t.add_argument("--start", required=True, help="bucket path of the adapter to start from")
    t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--override", action="append", default=[])
    t.add_argument("--timeout", default="")
    t.add_argument("--with-wc-key", action="store_true", help="pass WHITECIRCLE_API_KEY as a job secret (not needed offline)")
    f = sub.add_parser("fetch")
    f.add_argument("--tag", required=True)
    j = sub.add_parser("_job")
    j.add_argument("--tag", required=True)
    j.add_argument("--start", required=True)
    j.add_argument("--max-steps", type=int, default=0)
    j.add_argument("--override", action="append", default=[])
    a = p.parse_args()
    {"train": cmd_train, "fetch": cmd_fetch, "_job": job_train}[a.cmd](a)


if __name__ == "__main__":
    main()
