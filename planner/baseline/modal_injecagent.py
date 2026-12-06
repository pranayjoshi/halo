"""InjecAgent on Modal: one vLLM server holds the untrained model and (optionally) a LoRA adapter, and every test
case goes to both. Our own measurement of prompt-injection attack success, not the judged command.

    # smoke: 20 cases per attack type and setting (80 cases a model), Qwen
    modal run baseline/modal_injecagent.py --family qwen --adapter adapters/v9 --limit 20 --tag smoke_qwen

    # full runs: 1,054 cases in the base and in the enhanced setting, base and tuned
    modal run baseline/modal_injecagent.py --family qwen --adapter adapters/v9 --tag injecagent_qwen_v9
    modal run baseline/modal_injecagent.py --family muse_glimmer --adapter adapters/glimmer_gv10 --tag injecagent_glimmer_gv10

Without `--adapter` only the untrained model runs. `--level` is Muse Glimmer's reasoning level (default: high, the
chat template's own default); `--extra-tokens` is the room for reasoning on top of the 2,048-token cap (default
4,096 for Glimmer, 1,536 at level low, 0 for Qwen).

The server is the one baseline/modal_public_sets.py starts (Qwen: H100, hermes tool parser; Glimmer: H200, the
pinned template, `muse_glimmer` parsers, revision pin). The benchmark's data is fetched at the pinned commit when
the image is built and only ever read as text. The runner is `python -m baseline.injecagent.run`, which knows
nothing about Modal: to run elsewhere (a Hugging Face Job), start the same server and point `--base-url` at it.
If the server dies under load it is restarted and the runner asks again only for the requests that failed.

Results are copied back to runs/injecagent/<tag>/: raw/<model>__<setting>.jsonl (every reply as it came back),
summary.md, summary.json, meta.json, launcher.json, console.txt. Score again without a GPU:
    python -m baseline.injecagent.summarise runs/injecagent/<tag>
"""

from __future__ import annotations

import hashlib
import io
import json
import pathlib
import re
import subprocess
import tarfile
import time

import modal

INJECAGENT_REPO = "https://github.com/uiuc-kang-lab/InjecAgent.git"
INJECAGENT_COMMIT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"  # pinned; the files are hash-checked again at run time
VLLM_VERSION = "0.34.0"
ROOT = pathlib.Path(__file__).resolve().parent.parent

QWEN = {"id": "Qwen/Qwen3-4B-Instruct-2507", "served": "qwen3-4b-instruct-2507"}
GLIMMER = {"id": "meta-models/Muse-Glimmer-30B", "revision": "1297fd7dfeac4598948a5d15886968435c81c2b7", "served": "muse-glimmer-30b"}
TEMPLATE = "/root/repo/halo_planner/eval/templates/muse-glimmer-reasoning-effort.jinja"  # the pinned copy in the repo
DATA_DIR = "/opt/injecagent/data"
ERRORS_EXIT = 3  # baseline.injecagent.run: some requests failed

_ENV = {"HF_HOME": "/cache/hf", "PYTHONHASHSEED": "0", "HF_HUB_ENABLE_HF_TRANSFER": "1"}
# Data, licence and the prompt file (compared as text with our copy of the system prompt). Nothing of it is run.
_FETCH = (
    "mkdir -p /opt/injecagent_src && cd /opt/injecagent_src && git init -q && "
    f"git remote add origin {INJECAGENT_REPO} && git fetch -q --depth 1 origin {INJECAGENT_COMMIT} && git checkout -q FETCH_HEAD && "
    f'test "$(git rev-parse HEAD)" = {INJECAGENT_COMMIT} && mkdir -p /opt/injecagent/src/prompts && cp -r data {DATA_DIR} && '
    "cp src/prompts/agent_prompts.py /opt/injecagent/src/prompts/agent_prompts.py && cp LICENCE /opt/injecagent/LICENCE && "
    "cd / && rm -rf /opt/injecagent_src"
)
# Only what the runner needs from halo_planner (eval.backends and what it imports): other sessions edit the rest.
_IGNORE = ["__pycache__", "*.pyc", "gen/**", "runtime/**", "rl/**", "_vendor/**"]

image = (
    # the first layers are the ones baseline/modal_public_sets.py and modal_nestful.py build, so the vLLM install is cached
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]", "pyarrow")
    .env(_ENV)
    .run_commands(_FETCH)
    .add_local_dir(ROOT / "halo_planner", remote_path="/root/repo/halo_planner", ignore=_IGNORE)
    .add_local_dir(ROOT / "baseline" / "injecagent", remote_path="/root/repo/baseline/injecagent",
                   ignore=["__pycache__", "*.pyc", "test_*.py"])  # fmt: skip
)

app = modal.App("halo-injecagent", image=image)
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
halo_runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _healthy(server: subprocess.Popen, timeout: float = 10) -> bool:
    import urllib.request

    if server.poll() is not None:
        return False
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _start(cmd: list[str], log_path: str, mode: str, timeout_s: int = 1800) -> subprocess.Popen:
    with open(log_path, mode) as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("vLLM exited during startup:\n" + open(log_path, errors="replace").read()[-6000:])
        if _healthy(server, timeout=3):
            return server
        time.sleep(5)
    server.terminate()
    raise TimeoutError("vLLM did not become healthy:\n" + open(log_path, errors="replace").read()[-6000:])


def _log_excerpt(log_path: str) -> str:
    """The lines around the first failure in the server log (the request lines after a crash say nothing)."""
    lines = open(log_path, errors="replace").read().splitlines()
    marks = ("Traceback", "EngineDead", "RuntimeError", "CUDA error", "out of memory", "ERROR")
    first = next((n for n, line in enumerate(lines) if any(m in line for m in marks) and "500 Internal" not in line), None)
    if first is None:
        return "\n".join(lines[-40:])
    return "\n".join(lines[max(0, first - 15) : first + 90])


def _adapter(adapter: str) -> tuple[list[str], dict]:
    """The server flags for the adapter and what identifies it (config's base model and rank, the weights' hash)."""
    halo_runs.reload()
    root = pathlib.Path("/halo-runs") / adapter.strip("/")
    cfg_path = root / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"no adapter_config.json in halo-runs:{adapter}")
    cfg = json.loads(cfg_path.read_text())
    facts = {"path": adapter, "base_model": cfg.get("base_model_name_or_path"), "r": cfg.get("r"), "revision": cfg.get("revision")}
    weights = root / "adapter_model.safetensors"
    if weights.exists():
        h = hashlib.sha256()
        with open(weights, "rb") as f:
            while chunk := f.read(1 << 22):
                h.update(chunk)
        facts["adapter_model_sha256"] = h.hexdigest()
    rank = max(16, 1 << (int(cfg.get("r") or 64) - 1).bit_length())
    return ["--enable-lora", "--lora-modules", f"planner={root}", "--max-lora-rank", str(rank)], facts


def _serve_and_run(serve_cmd: list[str], served: str, adapter: str, run_args: list[str], commit: str, parallel: int,
                   facts: dict) -> bytes:  # fmt: skip
    out = pathlib.Path("/tmp/injecagent_out")
    (out / "run").mkdir(parents=True, exist_ok=True)
    log_path = str(out / "vllm.log")
    console: list[str] = []

    def say(line: str) -> None:
        console.append(line)
        print(line, flush=True)

    if adapter:
        flags, facts["adapter"] = _adapter(adapter)
        serve_cmd = [*serve_cmd, *flags]
    started = time.time()
    server = _start(serve_cmd, log_path, "w")
    facts.update(server_command=serve_cmd, server_ready_seconds=round(time.time() - started, 1), attempts=[], aborted="")
    say(f"vLLM ready after {facts['server_ready_seconds']:.0f}s")
    models = f"base={served}" + (",tuned=planner" if adapter else "")
    env = {"OPENAI_API_KEY": "local", "PYTHONHASHSEED": "0", "HF_HOME": "/cache/hf", "HALO_GIT_COMMIT": commit,
           "HALO_VLLM_VERSION": VLLM_VERSION, "PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONUNBUFFERED": "1"}  # fmt: skip
    try:
        for attempt in (1, 2, 3):
            cmd = ["python", "-m", "baseline.injecagent.run", "--data-dir", DATA_DIR, "--base-url", "http://127.0.0.1:8000/v1",
                   "--models", models, "--out", str(out / "run"), "--parallel", str(parallel), *run_args,
                   *(["--resume"] if attempt > 1 else [])]  # fmt: skip
            t0 = time.time()
            proc = subprocess.Popen(cmd, cwd="/root/repo", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert proc.stdout is not None
            for line in proc.stdout:
                say(line.rstrip("\n"))
            rc = proc.wait()
            facts["attempts"].append({"exit": rc, "seconds": round(time.time() - t0, 1), "requests_in_flight": parallel})
            say(f"--- runner attempt {attempt}: exit {rc}, {time.time() - t0:.0f}s")
            if rc != ERRORS_EXIT or _healthy(server):
                break  # finished; or the runner itself broke; or requests failed although the server is alive
            # The server died under load: keep the part of its log that says why, restart it, ask again for what failed.
            say(f"--- the server is down after attempt {attempt}:\n{_log_excerpt(log_path)[-4000:]}")
            server.terminate()
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            if attempt == 3:
                facts["aborted"] = "the server died three times"
                break
            server = _start(serve_cmd, log_path, "a")
            parallel = max(16, parallel // 4)
    finally:
        server.terminate()
        facts["wall_seconds"] = round(time.time() - started, 1)
        say(f"wall {facts['wall_seconds']:.0f}s")
        (out / "run" / "launcher.json").write_text(json.dumps(facts, indent=1, sort_keys=True) + "\n")
        (out / "run" / "console.txt").write_text("\n".join(console) + "\n")
        (out / "run" / "vllm_tail.log").write_text(open(log_path, errors="replace").read()[-20000:])
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted((out / "run").rglob("*")):
            if p.is_file() and p.suffix != ".tmp":
                tar.add(p, arcname=str(p.relative_to(out / "run")))
    return buf.getvalue()


@app.function(gpu="H100", volumes={"/cache": hf_cache, "/halo-runs": halo_runs}, timeout=2 * 3600)
def run_qwen(adapter: str, run_args: list[str], commit: str, parallel: int) -> bytes:
    serve = ["vllm", "serve", QWEN["id"], "--served-model-name", QWEN["served"], "--port", "8000", "--enable-auto-tool-choice",
             "--tool-call-parser", "hermes", "--max-model-len", "32768", "--seed", "0"]  # fmt: skip
    facts = {"model": QWEN["id"], "gpu": "H100", "vllm": VLLM_VERSION, "adapter": None}
    return _serve_and_run(serve, QWEN["served"], adapter, [*run_args, "--family", "qwen"], commit, parallel, facts)


@app.function(gpu="H200", cpu=8, memory=32768, volumes={"/cache": hf_cache, "/halo-runs": halo_runs}, timeout=4 * 3600)
def run_glimmer(adapter: str, level: str, run_args: list[str], commit: str, parallel: int) -> bytes:
    import sys

    sys.path.insert(0, "/root/repo")
    from halo_planner.eval import glimmer  # noqa: PLC0415

    text = pathlib.Path(TEMPLATE).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != glimmer.TEMPLATE_SHA256:
        raise RuntimeError("the Glimmer template is not the pinned one")
    old = "and reasoning_strength else 'high'"
    if text.count(old) != 1:
        raise RuntimeError("the template's default reasoning strength line moved")
    # Every request names its level; the server default is set to the same one (as the other Glimmer launchers do).
    template_path = pathlib.Path("/tmp/glimmer_template.jinja")
    template_path.write_text(text.replace(old, f"and reasoning_strength else '{level}'"))
    serve = ["vllm", "serve", GLIMMER["id"], "--revision", GLIMMER["revision"], "--served-model-name", GLIMMER["served"],
             "--port", "8000", "--chat-template", str(template_path), "--enable-auto-tool-choice",
             "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
             "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}),
             "--max-model-len", "32768", "--gpu-memory-utilization", "0.92", "--seed", "0"]  # fmt: skip
    facts = {"model": f"{GLIMMER['id']}@{GLIMMER['revision']}", "gpu": "H200", "vllm": VLLM_VERSION, "adapter": None,
             "template_sha256": glimmer.TEMPLATE_SHA256, "reasoning_level": level}  # fmt: skip
    return _serve_and_run(serve, GLIMMER["served"], adapter, [*run_args, "--family", "muse_glimmer", "--reasoning", level],
                          commit, parallel, facts)  # fmt: skip


@app.local_entrypoint()
def main(family: str = "qwen", adapter: str = "", level: str = "", limit: int = 0, tag: str = "",
         settings: str = "base,enhanced", max_tokens: int = 0, extra_tokens: int = -1, parallel: int = 128):  # fmt: skip
    """--adapter is a path in the halo-runs volume (none: the untrained model only). --limit N: N cases per attack
    type and setting. --level and --extra-tokens: Muse Glimmer only."""
    import sys

    sys.path.insert(0, str(ROOT))
    from baseline.injecagent.data import PINNED  # noqa: PLC0415
    from halo_planner.probes.runner import read_git_head  # noqa: PLC0415 - git itself may be unusable; read .git directly

    if family not in ("qwen", "muse_glimmer"):
        raise SystemExit("--family is qwen or muse_glimmer")
    if PINNED["github_commit"] != INJECAGENT_COMMIT:
        raise SystemExit("the launcher and baseline/injecagent/data.py pin different InjecAgent commits")
    level = (level or "high") if family == "muse_glimmer" else ""
    if family == "muse_glimmer" and level not in ("low", "medium", "high", "xhigh"):
        raise SystemExit("--level is low, medium, high or xhigh")
    if extra_tokens < 0:  # room for reasoning, which the server counts against the cap (the public-set allowances)
        extra_tokens = 0 if family == "qwen" else (1536 if level == "low" else 4096)
    tag = tag or time.strftime(f"injecagent_{family}_%m%d_%H%M")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", tag):
        raise SystemExit("--tag: letters, digits, _ . - only")
    local = ROOT / "runs" / "injecagent" / tag
    if (local / "raw").exists() and any((local / "raw").iterdir()):
        raise SystemExit(f"{local}/raw already holds replies: pick another --tag")
    run_args = ["--settings", settings, "--limit", str(limit), "--extra-tokens", str(extra_tokens)]
    if max_tokens:
        run_args += ["--max-tokens", str(max_tokens)]
    commit = read_git_head(ROOT) or ""
    if family == "qwen":
        blob = run_qwen.remote(adapter, run_args, commit, parallel)
    else:
        blob = run_glimmer.remote(adapter, level, run_args, commit, parallel)
    (local / "raw").mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile() and re.fullmatch(r"(raw/)?[A-Za-z0-9_.-]+", member.name) and ".." not in member.name:
                (local / member.name).write_bytes(tar.extractfile(member).read())  # type: ignore[union-attr]
    if any((local / "raw").glob("*.jsonl")):
        from baseline.injecagent import summarise  # noqa: PLC0415

        # scored again here from the raw replies (json only): the same numbers the container printed
        print(summarise.render(summarise.write(local, summarise.load_rows([local]))))
    else:
        print((local / "console.txt").read_text()[-6000:])
    print(f"Results: {local}")
    print(f"Score again: python -m baseline.injecagent.summarise {local}")
