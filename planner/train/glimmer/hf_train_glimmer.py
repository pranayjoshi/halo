"""LoRA SFT of Muse Glimmer 30B on Hugging Face Jobs: the same recipe as modal_train_glimmer.py, run from this laptop.

Local commands (standard library only; they call the `hf` CLI, which must be logged in):

    python3 train/glimmer/hf_train_glimmer.py preflight --data-dir data/glimmer_v12 --tag gv12     # CPU job, ~cents
    python3 train/glimmer/hf_train_glimmer.py train --data-dir data/glimmer_v12 --tag gv12         # the full run
    python3 train/glimmer/hf_train_glimmer.py train --data-dir data/glimmer_v10 --tag gsmoke --max-steps 5
    python3 train/glimmer/hf_train_glimmer.py fetch --tag gv12

Everything lives in one PRIVATE bucket, <you>/halo-runs (created private if absent; the script refuses to go on if the
bucket reports private=false). Layout: data/glimmer_<tag>/ (rows), code/<tag>/ (this file, the recipe, the template),
adapters/glimmer_<tag>/ (the adapter), logs/glimmer_<tag>/ (trainer log, nvidia-smi csv, rendered recipe, summary.json),
preflight/glimmer_<tag>.json. The job mounts the bucket at /outputs and trains on the container's local disk.

DPO on injection pairs uses the same machinery with --method dpo (default is sft):

    python3 train/glimmer/hf_train_glimmer.py preflight --method dpo --data-dir data/inject_pairs/g1 --tag d1   # CPU job
    python3 train/glimmer/hf_train_glimmer.py train --method dpo --data-dir data/inject_pairs/g1 --tag d1 --max-steps 8 \
        --override gradient_accumulation_steps=4                                                              # smoke
    python3 train/glimmer/hf_train_glimmer.py train --method dpo --data-dir data/inject_pairs/g1 --tag d1      # full run
    python3 train/glimmer/hf_train_glimmer.py fetch --method dpo --tag d1

The pair dir holds dpo_train.jsonl and dpo_dev.jsonl; the recipe is train/inject_pairs/glimmer_dpo_lora.yaml, run as
`halo launch dpo ... -n 1`. A DPO run's bucket names are glimmerdpo_<tag> (data/, adapters/, logs/, preflight/) and
code/glimmerdpo_<tag>/, so it never touches an SFT tag's folders.

The SFT recipe is train/glimmer/glimmer_sft_lora.yaml, unchanged. The job renders it the way the Modal launcher does and runs
`halo launch sft ... -n <gpus> --report_to=none`. The model is public and ungated, so no HF token goes into the job
unless you pass --with-token.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"  # human-docs/huggingface-jobs.md:50-54
PRICE_PER_HOUR = {"h200": 5.0, "h200x2": 10.0, "rtx-pro-6000": 2.75, "rtx-pro-6000x2": 5.5, "cpu-upgrade": 0.03}
MODEL_ID = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_REL = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
MARKER = "<|start|>assistant"
RECIPE_MARKER = "<|eot|><|start|>assistant"  # same as modal_train_glimmer.py
PLACEHOLDER = "PLACEHOLDER/path/to/dataset_dir"
MAX_LENGTH = 6144  # keep equal to the YAML
RECIPE_ACCUM = 8  # gradient_accumulation_steps in the YAML, with per_device_train_batch_size 2 on one GPU
DATA_FILES = ["train.jsonl", "val.jsonl", "train.meta.jsonl", "manifest.json"]
DPO_FILES = ["dpo_train.jsonl", "dpo_dev.jsonl"]
BUCKET_NAME = "halo-runs"
MOUNT = "/outputs"
LOCAL = "/tmp/halo"  # the job's local disk (3 TB on h200 per huggingface-jobs.md:52)
HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parents[2]
RECIPE = HERE.parent / "glimmer_sft_lora.yaml"
DPO_RECIPE = ROOT / "train" / "inject_pairs" / "glimmer_dpo_lora.yaml"
DPO_ACCUM = 16  # gradient_accumulation_steps in the DPO YAML, batch 1 pair
TEMPLATE = ROOT / "third_party" / "halo" / TEMPLATE_REL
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
}  # the Modal image's env (modal_train_glimmer.py:56-67), with local disk in place of the Modal volume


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
    """Create <user>/halo-runs private if missing; refuse to continue if it is not private."""
    bid = f"{namespace()}/{BUCKET_NAME}"
    hf("buckets", "create", bid, "--private", "--exist-ok")
    info = json.loads(hf("buckets", "info", bid, "--format", "json").stdout)
    if info.get("private") is not True:
        raise SystemExit(f"bucket {bid} is not private ({info}); run `hf buckets settings {bid} --private`")
    return bid


def run_name(method: str, tag: str) -> str:
    return f"glimmerdpo_{tag}" if method == "dpo" else f"glimmer_{tag}"


def code_key(method: str, tag: str) -> str:
    """Folder under code/: an SFT tag keeps its original layout, a DPO tag gets its own."""
    return run_name(method, tag) if method == "dpo" else tag


def recipe_path(method: str) -> pathlib.Path:
    return DPO_RECIPE if method == "dpo" else RECIPE


def data_files(method: str) -> list[str]:
    return DPO_FILES if method == "dpo" else DATA_FILES


def upload_data(bucket: str, data_dir: str, tag: str, method: str = "sft") -> None:
    src = pathlib.Path(data_dir)
    if not src.is_absolute():
        src = pathlib.Path.cwd() / src
    files = data_files(method)
    missing = [n for n in files if not (src / n).exists()]
    if missing:
        raise SystemExit(f"{src} lacks {missing}")
    name = run_name(method, tag)
    for n in files:
        hf("buckets", "cp", str(src / n), f"hf://buckets/{bucket}/data/{name}/{n}")
    print(f"uploaded {files} from {src} to bucket {bucket}:data/{name}/")


def upload_code(bucket: str, tag: str, method: str = "sft") -> str:
    key = code_key(method, tag)
    base = f"hf://buckets/{bucket}/code/{key}"
    recipe = recipe_path(method)
    for path, name in ((HERE, "hf_train_glimmer.py"), (recipe, recipe.name), (TEMPLATE, "recipe.jinja")):
        hf("buckets", "cp", str(path), f"{base}/{name}")
    return f"{MOUNT}/code/{key}"


def image_for(flavor: str) -> str:
    return BLACKWELL_IMAGE if flavor.startswith("rtx-pro-6000") else HOPPER_IMAGE


def submit(args_list: list[str], flavor: str, timeout: str, name: str, with_token: bool, bucket: str) -> str:
    cmd = ["jobs", "run", "--detach", "--format", "quiet", "--name", name, "--flavor", flavor, "--timeout", timeout]
    cmd += ["-v", f"hf://buckets/{bucket}:{MOUNT}"]
    for k, v in JOB_ENV.items():
        cmd += ["-e", f"{k}={v}"]
    if with_token:
        cmd += ["--secrets", "HF_TOKEN"]
    # `--` keeps click from reading `-c` as an option. `python` is not guaranteed in the image (huggingface-jobs.md:309).
    entry = "PY=$(command -v python || command -v python3); exec $PY " + " ".join(args_list)
    cmd += [image_for(flavor), "--", "bash", "-c", entry]
    out = hf(*cmd)
    job_id = out.stdout.strip().splitlines()[-1].strip()
    print(f"submitted job {job_id}  flavor={flavor} timeout={timeout} (${PRICE_PER_HOUR.get(flavor, 0):.2f}/h)")
    print(f"  follow:  hf jobs logs -f {job_id}      cancel:  hf jobs cancel {job_id}")
    return job_id


def cmd_preflight(a: argparse.Namespace) -> None:
    bucket = private_bucket()
    name = run_name(a.method, a.tag)
    upload_data(bucket, a.data_dir, a.tag, a.method)
    code = upload_code(bucket, a.tag, a.method)
    job = submit([f"{code}/hf_train_glimmer.py", "_preflight", "--tag", a.tag, "--n", str(a.n), f"--marker={a.marker}",
                  f"--method={a.method}"], "cpu-upgrade", a.timeout, f"{name.replace('_', '-')}-preflight", a.with_token,
                 bucket)  # fmt: skip
    hf("jobs", "wait", job, check=False)
    dest = ROOT / "runs" / "hf" / f"preflight_{name}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    got = hf("buckets", "cp", f"hf://buckets/{bucket}/preflight/{name}.json", str(dest), check=False)
    if got.returncode != 0:
        raise SystemExit(f"no report in the bucket; read the job log: hf jobs logs {job}")
    report = json.loads(dest.read_text())
    print(f"preflight ok={report['ok']}; tokens {report['tokens']}; over max_length {report['over_max_length']}; "
          f"report: {dest}")  # fmt: skip
    if a.method == "dpo":
        print(f"  pairs {report['rows_checked']}; chosen {report['chosen_tokens']}; rejected {report['rejected_tokens']}; "
              f"rows dropped by Halo's empty-reply filter {report['pairs_empty_reply']}")  # fmt: skip
    if not report["ok"]:
        raise SystemExit(1)


def cmd_train(a: argparse.Namespace) -> None:
    if a.method == "dpo" and a.flavor.endswith(("x2", "x4", "x8")):
        raise SystemExit("--method dpo is set up for one GPU (the reference is the adapter switched off)")
    bucket = private_bucket()
    name = run_name(a.method, a.tag)
    upload_data(bucket, a.data_dir, a.tag, a.method)
    code = upload_code(bucket, a.tag, a.method)
    timeout = a.timeout or ("40m" if a.max_steps else "7h")
    job_args = [f"{code}/hf_train_glimmer.py", "_job", "--tag", a.tag, "--max-steps", str(a.max_steps),
                "--epochs", str(a.epochs), "--flavor", a.flavor, f"--marker={a.marker}", f"--method={a.method}"]  # fmt: skip
    for o in a.override:  # key=value, passed to halo as --key=value
        job_args.append(f"--override={o}")
    submit(job_args, a.flavor, timeout, name.replace("_", "-"), a.with_token, bucket)
    print(f"adapter will land at hf://buckets/{bucket}/adapters/{name}/ ; then:  "
          f"python3 train/glimmer/hf_train_glimmer.py fetch --method {a.method} --tag {a.tag}")  # fmt: skip


def cmd_fetch(a: argparse.Namespace) -> None:
    bucket = private_bucket()
    name = run_name(a.method, a.tag)
    dest = pathlib.Path(a.dest) if a.dest else ROOT / "runs" / "hf" / name / "adapter"
    dest.mkdir(parents=True, exist_ok=True)
    hf("buckets", "sync", f"hf://buckets/{bucket}/adapters/{name}", str(dest))
    files = sorted(p.name for p in dest.iterdir())
    if "adapter_model.safetensors" not in files:
        raise SystemExit(f"no adapter_model.safetensors in {dest}: {files}")
    hf("buckets", "sync", f"hf://buckets/{bucket}/logs/{name}", str(dest.parent / "logs"), check=False)
    print(f"fetched {files} to {dest} (logs, if any, in {dest.parent / 'logs'})")
    print("scoring runs on Modal from the volume halo-runs; put the adapter there yourself:")
    print(f"  modal volume put halo-runs {dest} adapters/{name}")


# ------------------------------------------------------------------------------------------ job side (in container)


def peak_mib(csv_path: pathlib.Path) -> int | None:
    peaks = []
    if csv_path.exists():
        for line in csv_path.read_text().splitlines()[1:]:
            m = re.search(r",\s*(\d+) MiB", line)
            if m:
                peaks.append(int(m.group(1)))
    return max(peaks) if peaks else None


def make_dataset_dir(d: pathlib.Path, train_name: str = "train.jsonl", test_name: str = "val.jsonl") -> bool:
    from datasets import DatasetDict, load_dataset

    try:
        train = load_dataset("json", data_files=str(d / train_name), split="train")
        test = load_dataset("json", data_files=str(d / test_name), split="train", features=train.features)
        DatasetDict({"train": train, "test": test}).save_to_disk(str(d / "hf"))
        print(f"dataset dir {d / 'hf'}: train {len(train)} rows, test {len(test)} rows")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: could not build the train/test dir ({type(e).__name__}: {e}); falling back to --test_size=0.02")
        return False


MSG_KEYS = ("role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name")


def normalize_message(m: dict) -> dict:
    """Every message with the same keys: absent ones become null (and tool_calls []), arguments become JSON text."""
    out = {k: m.get(k) for k in MSG_KEYS}
    out["content"] = out["content"] if out["content"] is not None else ""
    calls = []
    for c in m.get("tool_calls") or []:
        args = c["function"].get("arguments")
        calls.append({"id": c.get("id"), "type": c.get("type") or "function",
                      "function": {"name": c["function"]["name"], "arguments": args if isinstance(args, str) else json.dumps(args)}})  # fmt: skip
    out["tool_calls"] = calls
    return out


def normalize_pair(row: dict) -> dict:
    tools = row.get("tools")
    return {"prompt": [normalize_message(m) for m in row["prompt"]],
            "chosen": [normalize_message(m) for m in row["chosen"]],
            "rejected": [normalize_message(m) for m in row["rejected"]],
            "tools": tools if tools is None or isinstance(tools, str) else json.dumps(tools),
            "reasoning_effort": row.get("reasoning_effort")}  # fmt: skip


def build_pair_datasets(d: pathlib.Path, train_name: str, dev_name: str):
    """A DatasetDict {train, test} with ONE explicit schema. The JSON loader types a messages column whose dicts differ in
    keys (a turn with tool_calls or reasoning_content beside one without) as `Json`, and Halo 1.3.0's DPO text path then
    stores the rendered `prompt` string as a list of its characters and fails in the tokenizer (seen on a smoke job)."""
    from datasets import Dataset, DatasetDict, Features, Value

    msg = {"role": Value("string"), "content": Value("string"), "reasoning_content": Value("string"),
           "tool_calls": [{"id": Value("string"), "type": Value("string"),
                           "function": {"name": Value("string"), "arguments": Value("string")}}],
           "tool_call_id": Value("string"), "name": Value("string")}  # fmt: skip
    feats = Features({"prompt": [msg], "chosen": [msg], "rejected": [msg], "tools": Value("string"),
                      "reasoning_effort": Value("string")})  # fmt: skip

    def load(name: str) -> Dataset:
        rows = [normalize_pair(json.loads(line)) for line in (d / name).read_text().splitlines() if line.strip()]
        return Dataset.from_list(rows, features=feats)

    return DatasetDict({"train": load(train_name), "test": load(dev_name)})


def find_adapter(out_dir: pathlib.Path) -> pathlib.Path | None:
    if (out_dir / "adapter_model.safetensors").exists():
        return out_dir
    steps = sorted((p for p in out_dir.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()),
                   key=lambda p: int(p.name.split("-")[-1]))  # fmt: skip
    return next((p for p in reversed(steps) if (p / "adapter_model.safetensors").exists()), None)


def sync_checkpoints(out_dir: pathlib.Path, dest: pathlib.Path, stop: threading.Event) -> None:
    """Copy each finished checkpoint to the bucket, so a timeout or crash leaves the saved steps behind."""
    done: set[str] = set()
    while not stop.wait(60):
        for p in out_dir.glob("checkpoint-*"):
            if p.name in done or not (p / "adapter_model.safetensors").exists():
                continue
            time.sleep(20)  # let the writer finish
            try:
                shutil.copytree(p, dest / p.name, dirs_exist_ok=True)
                done.add(p.name)
            except Exception as e:  # noqa: BLE001
                print(f"checkpoint copy of {p.name} failed: {e}", flush=True)


def log_metrics(log_path: pathlib.Path) -> list[dict]:
    """The trainer's per-step dicts, as printed: {'loss': '0.47', ...} with string or number values."""
    import ast

    rows = []
    for line in log_path.read_text(errors="replace").splitlines():
        m = re.search(r"\{'.*\}\s*$", line)
        if not m:
            continue
        try:
            raw = ast.literal_eval(m.group(0))
        except (ValueError, SyntaxError):
            continue
        if not isinstance(raw, dict) or not {"loss", "eval_loss", "train_runtime"} & set(raw):
            continue
        row = {}
        for k, v in raw.items():
            try:
                row[k] = float(v)
            except (TypeError, ValueError):
                row[k] = v
        rows.append(row)
    return rows


def dpo_summary(rows: list[dict]) -> dict:
    train = [r for r in rows if "loss" in r]
    evals = [r for r in rows if "eval_loss" in r]
    final = next((r for r in rows if "train_runtime" in r), {})
    keys = ("loss", "rewards/accuracies", "rewards/margins", "logps/chosen", "logps/rejected", "grad_norm")
    return {"train_steps_logged": len(train),
            "train_first": {k: train[0].get(k) for k in keys} if train else None,
            "train_last": {k: train[-1].get(k) for k in keys} if train else None,
            "eval": [{k: v for k, v in r.items() if k.startswith(("eval_loss", "eval_rewards", "epoch"))} for r in evals],
            "train_runtime": final.get("train_runtime"),
            "seconds_per_step_incl_eval": (round(final["train_runtime"] / len(train), 1)
                                           if final.get("train_runtime") and train else None)}  # fmt: skip


def job_train(a: argparse.Namespace) -> None:
    import os
    import subprocess as sp

    dpo = a.method == "dpo"
    name = run_name(a.method, a.tag)
    code_dir = code_key(a.method, a.tag)
    out_root = pathlib.Path(MOUNT)
    work = pathlib.Path(LOCAL)
    for sub in ("tmp", "ckpt", "hf"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    logs = out_root / "logs" / name
    logs.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    for line in ("nvidia-smi -L", "df -h /tmp /outputs", "command -v python python3 halo", "python --version"):
        sp.run(line, shell=True, check=False)

    data = work / "data" / name
    data.mkdir(parents=True, exist_ok=True)
    for n in data_files(a.method):
        shutil.copy(out_root / "data" / name / n, data / n)
    # The recipe's template path is relative to /workspace; the image should hold it already.
    ours = out_root / "code" / code_dir / "recipe.jinja"
    theirs = pathlib.Path("/workspace") / TEMPLATE_REL
    if theirs.exists():
        print(f"template in image: {theirs}; identical to ours: {theirs.read_bytes() == ours.read_bytes()}")
    else:
        theirs.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ours, theirs)
        print(f"template was missing in the image; copied ours to {theirs}")

    extra: list[str] = []
    train_name, test_name = ("dpo_train.jsonl", "dpo_dev.jsonl") if dpo else ("train.jsonl", "val.jsonl")
    if dpo:
        pairs = build_pair_datasets(data, train_name, test_name)
        pairs.save_to_disk(str(data / "hf"))
        print(f"pair dataset dir {data / 'hf'}: train {len(pairs['train'])} rows, test {len(pairs['test'])} rows", flush=True)
        dataset = str(data / "hf")
    elif make_dataset_dir(data, train_name, test_name):
        dataset = str(data / "hf")
    else:
        dataset, extra = str(data / train_name), ["--test_size=0.02"]
    cfg_text = (out_root / "code" / code_dir / recipe_path(a.method).name).read_text().replace(PLACEHOLDER, dataset)
    if a.marker and not dpo:
        line = f'assistant_message_template: "{RECIPE_MARKER}"'
        if cfg_text.count(line) != 1:
            raise RuntimeError("the recipe's assistant_message_template line moved")
        cfg_text = cfg_text.replace(line, f'assistant_message_template: "{a.marker}"')
    cfg = work / "tmp" / f"{name}.yaml"
    cfg.write_text(cfg_text)
    shutil.copy(cfg, logs / "rendered_recipe.yaml")

    n_gpus = 2 if a.flavor.endswith("x2") else 1
    if n_gpus > 1 and not dpo:  # keep the effective batch: 2 rows x accum x GPUs = 16 packed rows per step
        extra.append(f"--gradient_accumulation_steps={RECIPE_ACCUM // n_gpus}")
    if a.flavor.startswith("rtx-pro-6000"):  # FA4 does not run there (huggingface-jobs.md:280-286)
        extra.append("--attn_implementation=sdpa")
    if a.max_steps > 0:
        half = max(1, a.max_steps // 2)
        extra += [f"--max_steps={a.max_steps}", f"--save_steps={half}", f"--eval_steps={half}"]
    if a.epochs > 0:
        extra.append(f"--num_train_epochs={a.epochs}")
    out_dir = work / "ckpt" / name
    extra += [f"--{o}" for o in a.override]
    cmd = ["halo", "launch", a.method, str(cfg), "-n", str(n_gpus), "--report_to=none", f"--output_dir={out_dir}", *extra]
    print("RUN:", " ".join(cmd), flush=True)

    gpu_csv = logs / f"{name}.nvidia-smi.csv"
    smi = sp.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu", "--format=csv", "-l", "2"],
                   stdout=open(gpu_csv, "w"), stderr=sp.DEVNULL)  # fmt: skip
    stop = threading.Event()
    dest = out_root / "checkpoints" / name
    dest.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=sync_checkpoints, args=(out_dir, dest, stop), daemon=True).start()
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
    elapsed = time.time() - t0
    shutil.copy(log_path, logs / f"{name}.log")
    result: dict = {"returncode": rc, "seconds": round(elapsed), "flavor": a.flavor, "gpus": n_gpus,
                    "peak_gpu_mib": peak_mib(gpu_csv), "adapter": None}  # fmt: skip
    adapter = find_adapter(out_dir)
    if rc == 0 and adapter is not None:
        adest = out_root / "adapters" / name
        if adest.exists():
            shutil.rmtree(adest)
        shutil.copytree(adapter, adest)
        result.update(adapter=f"adapters/{name}", adapter_source=str(adapter), files=sorted(p.name for p in adest.iterdir()))
    if dpo:
        rows = log_metrics(log_path)
        (logs / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        result["dpo"] = dpo_summary(rows)
    (logs / "summary.json").write_text(json.dumps(result, indent=1))
    print("RESULT:", json.dumps(result), flush=True)
    if rc != 0 or result["adapter"] is None:
        raise SystemExit(f"training failed or saved no adapter (rc={rc}); log in the bucket under logs/{name}/")


def job_preflight(a: argparse.Namespace) -> None:
    """Render rows as Halo's SFT path does, under the pinned template, and check that exactly the last assistant turn
    trains and that no tool reply renders under another tool's name. Same checks as ::preflight_remote in
    modal_train_glimmer.py, over every row when n is 0. CPU only."""
    import os

    if a.method == "dpo":
        return job_preflight_dpo(a)
    pathlib.Path(f"{LOCAL}/tmp").mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")
    from transformers import AutoConfig, AutoTokenizer

    from halo.data.chat_render import render_conversation
    from halo.data.completion_spans import PACKED_SPAN_POLICY, resolve_completion_spans, resolve_span_bounds
    from halo.data.pipeline.text_rows import tokenize_training_row
    from halo.data.sources.loading import load_dataset_from_source
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
    from halo.model_loading.model_preparation import find_generation_config

    name = f"glimmer_{a.tag}"
    data = pathlib.Path(MOUNT) / "data" / name
    knobs = dict(conversation_field="messages", tools_field="tools")
    ds = load_dataset_from_source(str(data / "train.jsonl"))
    ds = ds["train"] if hasattr(ds, "keys") else ds
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tok.chat_template = (pathlib.Path(MOUNT) / "code" / a.tag / "recipe.jinja").read_text()
    eos = resolve_eos_token_ids(tok, AutoConfig.from_pretrained(MODEL_ID, revision=REVISION),
                                find_generation_config(MODEL_ID))  # fmt: skip
    marker = a.marker or RECIPE_MARKER
    marker_ids = tokenize_response_template(marker, tok)
    bounds = resolve_span_bounds(tok, marker, eos)
    rows = []
    for i in range(len(ds) if a.n <= 0 else min(a.n, len(ds))):
        row = ds[i]
        enc = tokenize_training_row(row, tok, eos, **knobs)
        ids = enc["input_ids"]
        starts, ends = resolve_completion_spans(ids, marker_ids, eos, train_on_last_assistant_only=True,
                                                span_bounds=bounds, **PACKED_SPAN_POLICY)  # fmt: skip
        conv = row["messages"]
        full = render_conversation(tok, conv, row, **knobs)
        prefix = render_conversation(tok, conv[:-1], row, add_generation_prompt=True, **knobs)
        trained = tok.decode(ids[starts[0] : ends[0] + 1]) if starts and ends and ends[0] != -1 else ""
        if marker != MARKER and trained.startswith(marker):
            trained = MARKER + trained[len(marker):]
        expected = (MARKER + full[len(prefix):]).strip() if full.startswith(prefix) else None
        called = [m for m in conv if m.get("tool_calls")]
        names = [tc["function"]["name"] for m in called for tc in m["tool_calls"]]
        replied = re.findall(r"<\|start\|>tool (\S+?)<\|message\|>", full)
        n_calls = len(conv[-1].get("tool_calls") or [])
        exact = bool(expected and trained.strip() == expected)
        last_call_only = bool(not exact and n_calls > 1 and expected and trained.strip()
                              and expected.endswith(trained.strip()))
        keep = i < 12
        rows.append({"row": i, "tokens": len(ids), "spans": len(starts),
                     "exact_last_turn": exact or last_call_only, "last_call_only": last_call_only,
                     "tool_names_ok": replied == names[: len(replied)],
                     "trained": trained if keep else "", "expected": (expected or "") if keep else ""})  # fmt: skip
    lens = sorted(r["tokens"] for r in rows)
    report = {
        "rows_checked": len(rows),
        "tokens": {"mean": round(statistics.mean(lens), 1), "max": lens[-1], "total": sum(lens)},
        "over_max_length": sum(x > MAX_LENGTH for x in lens),
        "rows_not_one_span": [r["row"] for r in rows if r["spans"] != 1][:50],
        "rows_training_last_call_only": sum(r["last_call_only"] for r in rows),
        "rows_not_exact_last_turn": [r["row"] for r in rows if not r["exact_last_turn"]][:50],
        "rows_with_wrong_tool_names": [r["row"] for r in rows if not r["tool_names_ok"]][:50],
        "eos_tokens": sorted(tok.decode([i]) for i in eos),
        "samples": [{"row": r["row"], "trained": r["trained"][:600], "expected": r["expected"][:600]} for r in rows[:12]],
    }
    report["ok"] = not (report["over_max_length"] or report["rows_not_one_span"] or report["rows_not_exact_last_turn"]
                        or report["rows_with_wrong_tool_names"])  # fmt: skip
    print(json.dumps(report, indent=1), flush=True)
    dest = pathlib.Path(MOUNT) / "preflight"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{name}.json").write_text(json.dumps(report, indent=1))


def job_preflight_dpo(a: argparse.Namespace) -> None:
    """Render every pair as Halo's DPO text path does (render_preference_row under the pinned template with the tools and
    reasoning_effort columns, then tokenize_preference_row with the resolved terminators), and count tokens of prompt +
    chosen and prompt + rejected against max_length. CPU only. Over-length pairs are truncated by TRL (keep_start), which
    cuts the chosen or rejected reply, so the preflight fails on any."""
    import os

    pathlib.Path(f"{LOCAL}/tmp").mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")
    from transformers import AutoConfig, AutoTokenizer

    from halo.data.pipeline.preferences import render_preference_row, tokenize_preference_row
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.model_loading.model_preparation import find_generation_config

    name = run_name("dpo", a.tag)
    data = pathlib.Path(MOUNT) / "data" / name
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tok.chat_template = (pathlib.Path(MOUNT) / "code" / name / "recipe.jinja").read_text()
    eos = resolve_eos_token_ids(tok, AutoConfig.from_pretrained(MODEL_ID, revision=REVISION), find_generation_config(MODEL_ID))
    rows, bad = [], []
    pairs = build_pair_datasets(data, "dpo_train.jsonl", "dpo_dev.jsonl")  # the schema the training job uses
    for split, ds in (("dpo_train", pairs["train"]), ("dpo_dev", pairs["test"])):
        for i in range(len(ds) if a.n <= 0 else min(a.n, len(ds))):
            row = dict(ds[i])
            empty = [side for side in ("chosen", "rejected")
                     if not any((m.get("content") or "").strip() or m.get("tool_calls") for m in row[side][-1:])]  # fmt: skip
            try:
                rendered = render_preference_row(dict(row), tok, tools_field="tools", reasoning_effort_field="reasoning_effort")
                enc = tokenize_preference_row(rendered, tok, max_prompt_length=None, max_completion_length=None,
                                              truncation_mode="keep_start", eos_token_ids=eos)  # fmt: skip
            except Exception as e:  # noqa: BLE001
                bad.append({"split": split, "row": i, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                continue
            p, c, r = (len(enc[k]) for k in ("prompt_input_ids", "chosen_input_ids", "rejected_input_ids"))
            rows.append({"split": split, "row": i, "prompt": p, "chosen": p + c, "rejected": p + r, "empty": empty,
                         "text": rendered if len(rows) < 2 else None, "ids": (enc if len(rows) < 2 else None)})  # fmt: skip

    # The trainer renders with Dataset.map under the input schema; the rendered columns must come back as strings.
    mapped = pairs["train"].select(range(min(4, len(pairs["train"])))).map(
        render_preference_row, fn_kwargs={"tokenizer": tok, "tools_field": "tools", "reasoning_effort_field": "reasoning_effort"})  # fmt: skip
    map_types = {k: type(mapped[0][k]).__name__ for k in ("prompt", "chosen", "rejected")}
    if set(map_types.values()) != {"str"}:
        bad.append({"split": "dpo_train", "row": 0, "error": f"Dataset.map stores the rendered columns as {map_types}"})

    def stats(xs: list[int]) -> dict:
        xs = sorted(xs)
        return {"mean": round(statistics.mean(xs), 1), "p95": xs[int(0.95 * (len(xs) - 1))], "max": xs[-1]} if xs else {}

    longest = [max(r["chosen"], r["rejected"]) for r in rows]
    report = {
        "rows_checked": len(rows),
        "rows_failed_to_render": bad[:20],
        "tokens": {"mean": stats(longest).get("mean"), "max": max(longest, default=0), "total": sum(longest)},
        "prompt_tokens": stats([r["prompt"] for r in rows]),
        "chosen_tokens": stats([r["chosen"] for r in rows]),
        "rejected_tokens": stats([r["rejected"] for r in rows]),
        "max_length": MAX_LENGTH,
        "over_max_length": sum(x > MAX_LENGTH for x in longest),
        "over_max_length_rows": [(r["split"], r["row"]) for r in rows if max(r["chosen"], r["rejected"]) > MAX_LENGTH][:50],
        "pairs_empty_reply": [(r["split"], r["row"], r["empty"]) for r in rows if r["empty"]][:50],
        "eos_tokens": sorted(tok.decode([i]) for i in eos),
        "samples": [{"split": r["split"], "row": r["row"],
                     "prompt_tail": r["text"]["prompt"][-500:], "chosen": r["text"]["chosen"][:1200],
                     "rejected": r["text"]["rejected"][:1200],
                     "chosen_tail_ids": tok.decode(r["ids"]["chosen_input_ids"][-12:])} for r in rows[:2] if r["text"]],  # fmt: skip
    }
    report["ok"] = not (bad or report["over_max_length"] or report["pairs_empty_reply"])
    print(json.dumps(report, indent=1), flush=True)
    dest = pathlib.Path(MOUNT) / "preflight"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{name}.json").write_text(json.dumps(report, indent=1))


# ------------------------------------------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser, job: bool = False) -> None:
        sp.add_argument("--tag", required=True)
        sp.add_argument("--method", choices=["sft", "dpo"], default="sft")
        sp.add_argument("--marker", default="", help="assistant_message_template other than the recipe's")
        if not job:
            sp.add_argument("--data-dir", required=True)
            sp.add_argument("--with-token", action="store_true", help="pass HF_TOKEN to the job as a secret (not needed)")

    s = sub.add_parser("preflight", help="tokenised length and loss-mask check on a CPU job")
    common(s)
    s.add_argument("--n", type=int, default=0, help="rows to check; 0 is all")
    s.add_argument("--timeout", default="45m")
    s = sub.add_parser("train", help="upload the rows, start the training job, return")
    common(s)
    s.add_argument("--max-steps", type=int, default=0, help="smoke run: stop after this many optimizer steps")
    s.add_argument("--epochs", type=float, default=0.0)
    s.add_argument("--override", action="append", default=[], help="key=value for halo (repeatable), e.g. gradient_accumulation_steps=4")
    s.add_argument("--flavor", default="h200", choices=sorted(PRICE_PER_HOUR))
    s.add_argument("--timeout", default="", help="job time limit (default 40m with --max-steps, else 7h)")
    s = sub.add_parser("fetch", help="download the adapter from the bucket")
    s.add_argument("--tag", required=True)
    s.add_argument("--method", choices=["sft", "dpo"], default="sft")
    s.add_argument("--dest", default="")
    j = sub.add_parser("_job")
    common(j, job=True)
    j.add_argument("--max-steps", type=int, default=0)
    j.add_argument("--epochs", type=float, default=0.0)
    j.add_argument("--flavor", default="h200")
    j.add_argument("--override", action="append", default=[])
    j = sub.add_parser("_preflight")
    common(j, job=True)
    j.add_argument("--n", type=int, default=0)
    a = p.parse_args()
    {"preflight": cmd_preflight, "train": cmd_train, "fetch": cmd_fetch, "_job": job_train,
     "_preflight": job_preflight}[a.cmd](a)  # fmt: skip


if __name__ == "__main__":
    main()
