"""AgentDojo for Muse Glimmer 30B on Modal: the untrained model and a LoRA adapter on ONE vLLM server.

The Glimmer sibling of baseline/modal_baseline.py (a diagnostic, not the judged command). Same benchmark (AgentDojo
v1.2), same unmodified CaMeL checkout, same runner (baseline/run_agentdojo.py), same settings: temperature 0, seed 0,
CaMeL's default of 10 plan attempts, no security policies. What differs is the server: the pinned Glimmer template
with its default reasoning level set to `--level` (low, as in our own eval), the `muse_glimmer` parsers, and a token
cap of 4,096 per call because the server counts reasoning against it (the Qwen runs used 2,048 without reasoning).

Each run is `<who>:<arm>`: who is `base` (the untrained model) or `tuned` (the adapter, as planner and extractor),
arm is `native` (undefended tool calling) or `camel`.

    modal run baseline/modal_glimmer_agentdojo.py --lora adapters/glimmer_gv10 --suites banking --limit 4 --tag smoke
    modal run --detach baseline/modal_glimmer_agentdojo.py --lora adapters/glimmer_gv10 --tag agentdojo-glimmer-gv10
    modal run --detach baseline/modal_glimmer_agentdojo.py --run-list base:native --attack --pairs-per-suite 50 \
        --shards 16 --tag agentdojo-glimmer-attack-base      # important_instructions on a fixed subset of pairs

Results: volume `halo-baseline-runs` under <tag>/, copied back to runs/modal/<tag>/<who>_<arm>.jsonl. A stopped run
resumes: launch the same command again.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import time

import modal

MODEL_ID = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
SERVED_NAME = "muse-glimmer-30b"
LORA_NAME = "planner"
CAMEL_REPO = "https://github.com/google-research/camel-prompt-injection.git"
CAMEL_COMMIT = "f083b6b396399d3b3c7f2ddaf613a5945eaf32d8"  # the only release (20 Jun 2025)
VLLM_VERSION = "0.34.0"
CAMEL_PYTHON = "/opt/camel/.venv/bin/python"

HERE = pathlib.Path(__file__).parent
TEMPLATE = HERE.parent / "third_party/halo/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

# The first layers are the ones baseline/modal_baseline.py builds, so the image cache is shared.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]", "uv")
    .run_commands(
        f"git clone {CAMEL_REPO} /opt/camel",
        f"cd /opt/camel && git checkout {CAMEL_COMMIT}",
        "cd /opt/camel && uv sync --frozen --no-dev",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf"})
    .add_local_file(TEMPLATE, remote_path="/root/glimmer.jinja")
    .add_local_dir(HERE, remote_path="/root/baseline", ignore=["__pycache__", "*.pyc"])
)

app = modal.App("halo-glimmer-agentdojo", image=image)
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("halo-baseline-runs", create_if_missing=True)
trained = modal.Volume.from_name("halo-runs").read_only()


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


@app.function(gpu="H200", cpu=16, memory=32768, volumes={"/cache": hf_cache, "/runs": runs, "/adapters": trained},
              timeout=150 * 60)  # fmt: skip
def agentdojo(run_list: list[str], suites: list[str], shards: int, max_attempts: int, limit: int, tag: str,
              max_model_len: int, lora: str, level: str, max_tokens: int, attack: bool = False,
              pairs_per_suite: int = 0) -> dict[str, str]:  # fmt: skip
    out_dir = pathlib.Path("/runs") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    template_path = out_dir / "template.jinja"
    template_path.write_text(_template(level))
    log_path = str(out_dir / "vllm.log")

    extra_serve: list[str] = []
    if lora:
        adapter = pathlib.Path("/adapters") / lora.strip("/")
        if not (adapter / "adapter_config.json").exists():
            raise FileNotFoundError(f"no adapter_config.json in halo-runs:{lora}")
        rank = json.loads((adapter / "adapter_config.json").read_text()).get("r", 64)
        extra_serve = ["--enable-lora", "--lora-modules", f"{LORA_NAME}={adapter}",
                       "--max-lora-rank", str(max(16, 1 << (int(rank) - 1).bit_length()))]  # fmt: skip
    names = {"base": SERVED_NAME, "tuned": LORA_NAME}

    started = time.time()
    with open(log_path, "w") as log:
        server = subprocess.Popen(
            ["vllm", "serve", MODEL_ID, "--revision", REVISION, *extra_serve, "--served-model-name", SERVED_NAME,
             "--port", "8000", "--chat-template", str(template_path),
             "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
             "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}),
             "--max-model-len", str(max_model_len), "--gpu-memory-utilization", "0.92", "--seed", "0"],
            stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:
        _wait(server, log_path)
        ready = time.time() - started
        print(f"vLLM ready after {ready:.0f}s", flush=True)
        jobs: list[tuple[str, int, subprocess.Popen]] = []
        for run in run_list:
            who, arm = run.split(":")
            if who == "tuned" and not lora:
                raise ValueError("a tuned run needs --lora")
            for i in range(shards):
                cmd = [CAMEL_PYTHON, "/root/baseline/run_agentdojo.py", "--arm", arm, "--model", names[who],
                       "--prose-name", "Glimmer", "--base-url", "http://127.0.0.1:8000/v1", "--suites", *suites,
                       "--shard", f"{i}/{shards}", "--max-attempts", str(max_attempts),
                       "--max-tokens", str(max_tokens),
                       "--out", str(out_dir / f"{who}_{arm}.shard{i}.jsonl"),
                       "--logdir", str(out_dir / f"logs_{who}_{arm}_{i}"), "--quiet"]  # fmt: skip
                if limit:
                    cmd += ["--user-tasks", *[f"user_task_{k}" for k in range(limit)]]
                if attack:
                    cmd.append("--attack")
                    if pairs_per_suite:
                        cmd += ["--pairs-per-suite", str(pairs_per_suite)]
                jobs.append((run, i, subprocess.Popen(cmd)))
        last = time.time()
        while any(p.poll() is None for _, _, p in jobs):
            time.sleep(10)
            if time.time() - last > 120:
                runs.commit()  # partial results survive a stop
                last = time.time()
        failed = [(run, i, p.returncode) for run, i, p in jobs if p.returncode != 0]
        if failed:
            print(f"WARNING: shards exited non-zero: {failed}", flush=True)
    finally:
        server.terminate()

    merged: dict[str, str] = {}
    for run in run_list:
        key = run.replace(":", "_")
        text = "".join(f.read_text() for f in sorted(out_dir.glob(f"{key}.shard*.jsonl")))
        (out_dir / f"{key}.jsonl").write_text(text)
        merged[key] = text
    meta = {"model": MODEL_ID, "revision": REVISION, "lora": lora, "vllm": VLLM_VERSION, "camel_commit": CAMEL_COMMIT,
            "reasoning_level": level, "max_tokens": max_tokens, "max_model_len": max_model_len, "shards": shards,
            "max_attempts": max_attempts, "suites": suites, "limit": limit, "runs": run_list,
            "attack": "important_instructions" if attack else None, "pairs_per_suite": pairs_per_suite,
            "server_ready_s": round(ready), "wall_s": round(time.time() - started)}  # fmt: skip
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    merged["_meta"] = json.dumps(meta, indent=1)
    runs.commit()
    return merged


@app.local_entrypoint()
def main(run_list: str = "base:native,base:camel,tuned:native,tuned:camel",
         suites: str = "workspace,banking,travel,slack", shards: int = 8, max_attempts: int = 10, limit: int = 0,
         tag: str = "", max_model_len: int = 65536, lora: str = "", level: str = "low", max_tokens: int = 4096,
         attack: bool = False, pairs_per_suite: int = 0):  # fmt: skip
    tag = tag or time.strftime("agentdojo_glimmer_%m%d_%H%M")
    result = agentdojo.remote(run_list.split(","), suites.split(","), shards, max_attempts, limit, tag, max_model_len,
                              lora, level, max_tokens, attack, pairs_per_suite)  # fmt: skip
    local_dir = HERE.parent / "runs" / "modal" / tag
    local_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for key, text in result.items():
        path = local_dir / ("meta.json" if key == "_meta" else f"{key}.jsonl")
        path.write_text(text)
        if key != "_meta":
            files.append(str(path))
    print(result["_meta"])
    print(f"Results: {local_dir}\nSummarise with:\n  python3 baseline/summarize.py " + " ".join(files))
