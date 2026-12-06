"""Record untrained Muse Glimmer 30B's own successful native tool-calling episodes on Modal (vLLM, one H200).

The driver is baseline/native_teacher_driver.py; it keeps only episodes the grader passes. Results are appended to
the volume `halo-baseline-runs` under native_teacher/<tag>/, so a stopped run resumes: launch the same command again.

    modal run --detach baseline/modal_native_teacher.py --tag nt_pilot --limit 60
    modal run --detach baseline/modal_native_teacher.py --tag nt1 --max-minutes 60
    modal volume get --force halo-baseline-runs native_teacher/nt1 data/native_teacher/
"""

from __future__ import annotations

import json
import pathlib
import shlex
import subprocess
import time

import modal

MODEL_ID = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
SERVED_NAME = "muse-glimmer-30b"
VLLM_VERSION = "0.34.0"

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "third_party/halo/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
BROAD = ROOT / "data/broad/broad_v1/verified.jsonl"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf", "PYTHONHASHSEED": "0"})
    .add_local_file(TEMPLATE, remote_path="/root/glimmer.jinja")
    .add_local_file(BROAD, remote_path="/root/broad_verified.jsonl")
    .add_local_file(ROOT / "baseline/native_teacher_driver.py", remote_path="/root/repo/native_teacher_driver.py")
    .add_local_dir(ROOT / "halo_planner", remote_path="/root/repo/halo_planner", ignore=["__pycache__", "*.pyc"])
)

app = modal.App("halo-native-teacher", image=image)
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("halo-baseline-runs", create_if_missing=True)


def _template(level: str) -> str:
    text = pathlib.Path("/root/glimmer.jinja").read_text()
    old = "and reasoning_strength else 'high'"
    if text.count(old) != 1:
        raise RuntimeError("the template's default reasoning strength line moved")
    return text.replace(old, f"and reasoning_strength else '{level}'")


def _wait(server: subprocess.Popen, log_path: str, timeout_s: int = 1800) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("vLLM exited during startup:\n" + open(log_path).read()[-6000:])
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(5)
    raise TimeoutError("vLLM did not become healthy:\n" + open(log_path).read()[-6000:])


@app.function(gpu="H200", cpu=8, memory=32768, volumes={"/cache": hf_cache, "/runs": runs}, timeout=3 * 3600)
def teach(tag: str, limit: int, max_minutes: float, level: str, extra: str) -> dict:
    out = pathlib.Path("/runs/native_teacher") / tag
    out.mkdir(parents=True, exist_ok=True)
    template_path = out / "template.jinja"
    template_path.write_text(_template(level))
    log_path = str(out / "vllm.log")
    t0 = time.time()
    with open(log_path, "w") as log:
        server = subprocess.Popen(
            ["vllm", "serve", MODEL_ID, "--revision", REVISION, "--served-model-name", SERVED_NAME, "--port", "8000",
             "--chat-template", str(template_path),
             "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
             "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}),
             "--max-model-len", "32768", "--gpu-memory-utilization", "0.92", "--seed", "0"],
            stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
    proc = None
    try:
        _wait(server, log_path)
        ready = time.time() - t0
        cmd = ["python", "native_teacher_driver.py", "--base-url", "http://127.0.0.1:8000/v1", "--model", SERVED_NAME,
               "--out", str(out), "--level", level, "--broad-file", "/root/broad_verified.jsonl",
               "--max-minutes", str(max_minutes), "--limit", str(limit), *shlex.split(extra)]  # fmt: skip
        with open(out / "driver.log", "a") as dlog:
            proc = subprocess.Popen(cmd, cwd="/root/repo", stdout=dlog, stderr=subprocess.STDOUT,
                                    env={"PYTHONHASHSEED": "0", "PATH": "/usr/local/bin:/usr/bin:/bin",
                                         "PYTHONPATH": "/root/repo", "HOME": "/root"})  # fmt: skip
            while proc.poll() is None:
                time.sleep(60)
                runs.commit()  # partial results survive a stop
    finally:
        server.terminate()
    runs.commit()
    stats = json.loads((out / "stats.json").read_text()) if (out / "stats.json").exists() else {}
    tail = (out / "driver.log").read_text()[-3000:]
    return {"vllm_ready_s": round(ready), "wall_s": round(time.time() - t0), "exit": proc.returncode if proc else None,
            "stats": stats, "log_tail": tail}  # fmt: skip


@app.local_entrypoint()
def main(tag: str = "nt_pilot", limit: int = 0, max_minutes: float = 60.0, level: str = "low",
         extra: str = "--n-gen 2000 --broad-n 800 --tag-weight parsing=2.5 --composition-rate 0.22"):  # fmt: skip
    print(json.dumps(teach.remote(tag, limit, max_minutes, level, extra), indent=1)[-6000:])
