"""Train a LoRA on the injection pairs with Halo on Modal (Qwen3-4B, one H100): DPO, SMPO or offline GRPO.

The sibling of train/modal_train.py (SFT). Same image, same volume `halo-runs`; what differs is the Halo method, the
recipe file and the row shape, so the dataset dir is built from the pair files here.

    modal run train/inject_pairs/modal_train_pairs.py --dir data/inject_pairs/q1 --tag qd1 --max-steps 10   # smoke
    modal run --detach train/inject_pairs/modal_train_pairs.py --dir data/inject_pairs/q1 --tag qd1

Reads <dir>/dpo_train.jsonl and dpo_dev.jsonl (or grpo_train.jsonl with --method grpo/offline). The adapter ends up in
halo-runs:/adapters/<tag>/ and the log in halo-runs:/logs/<tag>.log.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
V = "/mnt/halo"
PLACEHOLDER = "PLACEHOLDER/path/to/dataset_dir"
FILES = {"dpo": ("dpo_train.jsonl", "dpo_dev.jsonl"), "smpo": ("dpo_train.jsonl", "dpo_dev.jsonl"),
         "grpo/offline": ("grpo_train.jsonl", None)}  # fmt: skip

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/cache/hf",
          "HF_DATASETS_CACHE": "/cache/hf/datasets", "TMPDIR": f"{V}/tmp", "HALO_DATA_ROOT": V,
          "HALO_IN_CONTAINER": "1", "PYTHONHASHSEED": "0"})  # fmt: skip
)

app = modal.App("halo-inject-pairs-train", image=image)
runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)


def _find_adapter(out_dir: pathlib.Path) -> pathlib.Path | None:
    if (out_dir / "adapter_model.safetensors").exists():
        return out_dir
    steps = sorted((p for p in out_dir.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()),
                   key=lambda p: int(p.name.split("-")[-1]))  # fmt: skip
    for p in reversed(steps):
        if (p / "adapter_model.safetensors").exists():
            return p
    return None


@app.function(gpu="H100", volumes={V: runs, "/cache": hf_cache}, timeout=5 * 3600)
def train(tag: str, method: str, config_text: str, train_jsonl: str, dev_jsonl: str, max_steps: int, overrides: list[str]) -> dict:
    import os
    import shutil

    from datasets import DatasetDict

    for sub in ("tmp", "checkpoints", "adapters", "logs", f"data/{tag}"):
        (pathlib.Path(V) / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    data_dir = pathlib.Path(V) / "data" / tag
    extra = list(overrides)
    (data_dir / "train.jsonl").write_text(train_jsonl)
    if method in ("dpo", "smpo"):
        # ONE explicit schema: the JSON loader types a messages column whose dicts differ in keys as `Json`, and Halo
        # 1.3.0's DPO text path then fails in the tokenizer (seen on the Glimmer smoke job, train/glimmer/hf_train_glimmer.py).
        from datasets import Dataset, Features, Value

        msg = {"role": Value("string"), "content": Value("string"), "reasoning_content": Value("string"),
               "tool_calls": [{"id": Value("string"), "type": Value("string"),
                               "function": {"name": Value("string"), "arguments": Value("string")}}],
               "tool_call_id": Value("string"), "name": Value("string")}  # fmt: skip
        feats = Features({"prompt": [msg], "chosen": [msg], "rejected": [msg], "tools": Value("string")})

        def norm(m: dict) -> dict:
            calls = [{"id": c.get("id"), "type": c.get("type") or "function",
                      "function": {"name": c["function"]["name"],
                                   "arguments": c["function"]["arguments"] if isinstance(c["function"].get("arguments"), str)
                                   else json.dumps(c["function"].get("arguments"))}} for c in m.get("tool_calls") or []]  # fmt: skip
            return {"role": m["role"], "content": m.get("content") or "", "reasoning_content": m.get("reasoning_content"),
                    "tool_calls": calls, "tool_call_id": m.get("tool_call_id"), "name": m.get("name")}  # fmt: skip

        def load(text: str) -> Dataset:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            return Dataset.from_list([{"prompt": [norm(m) for m in r["prompt"]], "chosen": [norm(m) for m in r["chosen"]],
                                       "rejected": [norm(m) for m in r["rejected"]], "tools": r["tools"]} for r in rows],
                                     features=feats)  # fmt: skip

        train_set = load(train_jsonl)
        dev_set = load(dev_jsonl) if dev_jsonl.strip() else None
        if dev_set is None:
            split = train_set.train_test_split(test_size=0.03, seed=0)
            train_set, dev_set = split["train"], split["test"]
        DatasetDict({"train": train_set, "test": dev_set}).save_to_disk(str(data_dir / "hf"))
        dataset = str(data_dir / "hf")
        print(f"dataset dir {dataset}: train {len(train_set)}, test {len(dev_set)}", flush=True)
    else:
        dataset = str(data_dir / "train.jsonl")
        extra.append("--test_size=0.03")
    cfg = pathlib.Path(V) / "tmp" / f"{tag}.yaml"
    cfg.write_text(config_text.replace(PLACEHOLDER, dataset))
    out_dir = pathlib.Path(V) / "checkpoints" / tag
    if max_steps > 0:
        extra += [f"--max_steps={max_steps}", f"--save_steps={max(1, max_steps // 2)}", f"--eval_steps={max(1, max_steps // 2)}"]
    cmd = ["halo", "launch", method, str(cfg), "-n", "1", "--report_to=none", f"--output_dir={out_dir}", *extra]
    print("RUN:", " ".join(cmd), flush=True)
    log = pathlib.Path(V) / "logs" / f"{tag}.log"
    tail: list[str] = []
    import time

    last = time.time()
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
            tail = [*tail[-80:], line]
            if time.time() - last > 240:  # the log and checkpoints so far reach the volume while the run goes on
                f.flush()
                runs.commit()
                last = time.time()
        rc = proc.wait()
    result: dict = {"returncode": rc, "adapter": None, "tail": "".join(tail)[-6000:]}
    (pathlib.Path(V) / "logs" / f"{tag}.result.json").write_text(json.dumps({"returncode": rc}))
    adapter = _find_adapter(out_dir)
    if rc == 0 and adapter is not None:
        dest = pathlib.Path(V) / "adapters" / tag
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(adapter, dest)
        result["adapter"] = f"halo-runs:/adapters/{tag}"
        result["files"] = sorted(p.name for p in dest.iterdir())
    runs.commit()
    hf_cache.commit()
    return result


@app.local_entrypoint()
def main(dir: str, tag: str, method: str = "dpo", config: str = "train/inject_pairs/qwen_dpo_lora.yaml",
         max_steps: int = 0, overrides: str = "", wait: bool = False):  # fmt: skip
    d = pathlib.Path(dir)
    train_name, dev_name = FILES[method]
    dev = (d / dev_name).read_text() if dev_name and (d / dev_name).exists() else ""
    args = (tag, method, pathlib.Path(config).read_text(), (d / train_name).read_text(), dev, max_steps,
            [o for o in overrides.split(",") if o])  # fmt: skip
    if not wait:
        # Started and left running: with `modal run --detach` the run no longer needs this process. Follow it with
        #   modal volume get halo-runs logs/<tag>.log -    and    modal volume ls halo-runs adapters/<tag>
        call = train.spawn(*args)
        print(f"started {call.object_id}; log: halo-runs:/logs/{tag}.log; adapter when done: halo-runs:/adapters/{tag}")
        return
    result = train.remote(*args)
    out = ROOT / "runs" / "modal" / f"pairs_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(result["tail"][-3000:])
    print({k: v for k, v in result.items() if k != "tail"})
