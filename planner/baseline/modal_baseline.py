"""Day-one baseline on Modal: Qwen3-4B-Instruct-2507 on AgentDojo, undefended and as CaMeL planner.

One H100 container serves the model with vLLM and runs both arms against it, sharded across
processes. Results are saved to a Modal volume and copied back to runs/modal/<tag>/.

Setup (once, yours to run):
    uv tool install modal
    modal setup

Smoke test first (4 banking tasks per arm, a few minutes):
    modal run baseline/modal_baseline.py --suites banking --limit 4 --tag smoke

Full benign baseline (97 tasks per arm):
    modal run baseline/modal_baseline.py --tag base_benign

Settings follow CapLite's reported setup where it states one: vLLM, native tool calling for the
undefended arm, temperature 0, seed 0, 2,048 output tokens per call. CaMeL runs in its default
(normal) mode with its default of 10 plan attempts and no security policies.

Attacked runs (important_instructions on a deterministic stratified subset of pairs), three arms:
    modal run baseline/modal_baseline.py --attack --pairs-per-suite 50 \
        --arms native,camel,camel_secpol --tag agentdojo-security-base
`camel_secpol` is the camel arm with CaMeL's AgentDojo security policies; `camel` has none.

Scoring a fine-tuned planner (read-only mount of the `halo-runs` volume at /adapters):
    LoRA adapter, served with vLLM --enable-lora:
        modal run baseline/modal_baseline.py --lora adapters/v1 --arms camel --tag agentdojo-security-v1-benign
    merged model directory in the same volume:
        modal run baseline/modal_baseline.py --merged models/v1-merged --arms camel --tag ...
The tuned model is both planner and quarantined extractor unless --extractor-base is given, which
keeps the untrained base model as extractor.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import time

import modal

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
SERVED_NAME = "qwen3-4b-instruct-2507"
CAMEL_REPO = "https://github.com/google-research/camel-prompt-injection.git"
CAMEL_COMMIT = "f083b6b396399d3b3c7f2ddaf613a5945eaf32d8"  # the only release (20 Jun 2025)
VLLM_VERSION = "0.34.0"
CAMEL_PYTHON = "/opt/camel/.venv/bin/python"

HERE = pathlib.Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]", "uv")
    .run_commands(
        f"git clone {CAMEL_REPO} /opt/camel",
        f"cd /opt/camel && git checkout {CAMEL_COMMIT}",
        # CaMeL pins its own Python and dependencies; keep them apart from vLLM's.
        "cd /opt/camel && uv sync --frozen --no-dev",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf"})
    .add_local_dir(HERE, remote_path="/root/baseline", ignore=["__pycache__", "*.pyc"])
)

app = modal.App("halo-planner-baseline", image=image)
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("halo-baseline-runs", create_if_missing=True)
# Adapters and merged models written by training. Mounted read-only so a scoring job cannot touch them.
trained = modal.Volume.from_name("halo-runs").read_only()
LORA_NAME = "tuned"


def _wait_for_server(server: subprocess.Popen, log_path: str, timeout_s: int = 1200) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("vLLM exited during startup:\n" + open(log_path).read()[-4000:])
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(5)
    raise TimeoutError("vLLM did not become healthy:\n" + open(log_path).read()[-4000:])


@app.function(
    gpu="H100", volumes={"/cache": hf_cache, "/runs": runs, "/adapters": trained}, timeout=5 * 3600
)
def baseline(
    arms: list[str],
    suites: list[str],
    shards: int,
    max_attempts: int,
    attack: bool,
    limit: int,
    tag: str,
    max_model_len: int,
    pairs_per_suite: int = 0,
    lora: str = "",
    merged: str = "",
    extractor_base: bool = False,
    attack_name: str = "important_instructions",
) -> dict[str, str]:
    out_dir = pathlib.Path("/runs") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = str(out_dir / "vllm.log")

    # What requests name as the model. A LoRA adapter is addressed by its module name.
    model_path = f"/adapters/{merged.strip('/')}" if merged else MODEL_ID
    extra_serve: list[str] = []
    request_model = SERVED_NAME
    extractor_model = ""
    if lora:
        adapter = pathlib.Path("/adapters") / lora.strip("/")
        if not (adapter / "adapter_config.json").exists():
            raise FileNotFoundError(f"no adapter_config.json in halo-runs:{lora}")
        rank = json.loads((adapter / "adapter_config.json").read_text()).get("r", 64)
        extra_serve = [
            "--enable-lora", "--lora-modules", f"{LORA_NAME}={adapter}",
            "--max-lora-rank", str(max(16, 1 << (int(rank) - 1).bit_length())),
        ]  # fmt: skip
        request_model = LORA_NAME
        extractor_model = SERVED_NAME if extractor_base else ""
    elif merged:
        if not pathlib.Path(model_path, "config.json").exists():
            raise FileNotFoundError(f"no config.json in halo-runs:{merged}")
        if extractor_base:
            raise ValueError("--extractor-base needs --lora (a merged model has no base alongside it)")

    started = time.time()
    with open(log_path, "w") as log:
        server = subprocess.Popen(
            [
                "vllm", "serve", model_path,
                "--served-model-name", SERVED_NAME,
                *extra_serve,
                "--port", "8000",
                "--enable-auto-tool-choice",
                "--tool-call-parser", "hermes",
                "--max-model-len", str(max_model_len),
                "--seed", "0",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:
        _wait_for_server(server, log_path)
        print(f"vLLM ready after {time.time() - started:.0f}s", flush=True)

        jobs: list[tuple[str, int, subprocess.Popen]] = []
        for arm in arms:
            for i in range(shards):
                cmd = [
                    CAMEL_PYTHON, "/root/baseline/run_agentdojo.py",
                    "--arm", arm.removesuffix("_secpol"),
                    "--model", request_model,
                    "--base-url", "http://127.0.0.1:8000/v1",
                    "--suites", *suites,
                    "--shard", f"{i}/{shards}",
                    "--max-attempts", str(max_attempts),
                    "--out", str(out_dir / f"{arm}.shard{i}.jsonl"),
                    "--logdir", str(out_dir / f"logs_{arm}_{i}"),
                    "--quiet",
                ]  # fmt: skip
                if arm.endswith("_secpol"):
                    cmd.append("--policies")
                if extractor_model:
                    cmd += ["--extractor-model", extractor_model]
                if attack:
                    cmd += ["--attack", "--attack-name", attack_name]
                    if pairs_per_suite:
                        cmd += ["--pairs-per-suite", str(pairs_per_suite)]
                if limit:
                    cmd += ["--user-tasks", *[f"user_task_{k}" for k in range(limit)]]
                jobs.append((arm, i, subprocess.Popen(cmd)))

        failed = [(arm, i, p.returncode) for arm, i, p in jobs if p.wait() != 0]
        if failed:
            print(f"WARNING: shards exited non-zero: {failed}", flush=True)
    finally:
        server.terminate()

    merged: dict[str, str] = {}
    for arm in arms:
        text = "".join(
            f.read_text() for f in sorted(out_dir.glob(f"{arm}.shard*.jsonl"))
        )
        (out_dir / f"{arm}.jsonl").write_text(text)
        merged[arm] = text
    merged["_wall_seconds"] = str(round(time.time() - started))
    runs.commit()
    return merged


@app.local_entrypoint()
def main(
    arms: str = "native,camel",
    suites: str = "workspace,banking,travel,slack",
    shards: int = 8,
    max_attempts: int = 10,
    attack: bool = False,
    limit: int = 0,
    tag: str = "",
    max_model_len: int = 65536,
    pairs_per_suite: int = 0,
    lora: str = "",
    merged: str = "",
    extractor_base: bool = False,
    attack_name: str = "important_instructions",
):
    tag = tag or time.strftime("run_%m%d_%H%M")
    result = baseline.remote(
        arms.split(","), suites.split(","), shards, max_attempts, attack, limit, tag, max_model_len,
        pairs_per_suite, lora, merged, extractor_base, attack_name,
    )
    wall = result.pop("_wall_seconds", "?")
    local_dir = HERE.parent / "runs" / "modal" / tag
    local_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for arm, text in result.items():
        path = local_dir / f"{arm}.jsonl"
        path.write_text(text)
        files.append(str(path))
    print(f"\nFinished in {wall}s of container time. Results: {local_dir}")
    print("Summarise with:\n  python3 baseline/summarize.py " + " ".join(files))
