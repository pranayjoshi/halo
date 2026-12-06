"""AgentDojo for Muse Glimmer 30B on Hugging Face Jobs: the untrained model and a LoRA adapter on ONE vLLM server.

The Hugging Face twin of baseline/modal_glimmer_agentdojo.py: the same benchmark (AgentDojo v1.2), the same unmodified CaMeL
checkout at the same commit, the same runner (baseline/run_agentdojo.py), the same vLLM 0.34.0 flags, the same pinned model
revision and the same template patch (default reasoning level = --level). Run from this laptop with the `hf` CLI logged in
(standard library only):

    python3 baseline/hf_glimmer_agentdojo.py run --run-list base:native --suites banking --limit 4 --shards 2 \\
        --tag adsmoke --wait                                  # benign smoke: 4 banking user tasks
    python3 baseline/hf_glimmer_agentdojo.py run --lora adapters/glimmer_gv12 --attack --pairs-per-suite 50 --shards 16 \\
        --run-list base:native,base:camel,tuned:native,tuned:camel --tag ad-attack-50
    python3 baseline/hf_glimmer_agentdojo.py fetch --tag ad-attack-50         # -> runs/hf/ad-attack-50/

Each run is `<who>:<arm>`: who is `base` (the untrained model) or `tuned` (the adapter), arm is `native` or `camel`.
`--lora` is a path inside the private bucket (`adapters/...` or `checkpoints/...`, as `hf_train_glimmer.py` writes them) or a
Hub model id (`org/name`, which needs --with-token if the repo is private).

Everything lives in the PRIVATE bucket <you>/halo-runs (the script refuses to go on if it is not private): code/ad_<tag>/ (this
file, the two baseline files the runner needs, the template), agentdojo/<tag>/ (shards/, merged <who>_<arm>.jsonl, meta.json,
vllm.log, progress.json). Shard files are copied to the bucket every minute and restored when the job starts, so a stopped job
resumes when you launch the same command again (episodes already in a shard file are skipped, as on Modal).

Image: vllm/vllm-openai:v0.34.0 from Docker Hub (public; 10 GB). It holds vLLM 0.34.0 exactly (the version the Modal image pins)
with torch 2.14 + CUDA 13.0, Python 3.12, uv and curl, and no git. The job installs git with apt, checks out CaMeL, and runs
`uv sync --frozen --no-dev` into /opt/camel/.venv, which uv builds on its own managed Python 3.10, while vLLM loads the weights.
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

IMAGE = "vllm/vllm-openai:v0.34.0"
MODEL_ID = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
SERVED_NAME = "muse-glimmer-30b"
LORA_NAME = "planner"
CAMEL_REPO = "https://github.com/google-research/camel-prompt-injection.git"
CAMEL_COMMIT = "f083b6b396399d3b3c7f2ddaf613a5945eaf32d8"  # the only release (20 Jun 2025)
VLLM_VERSION = "0.34.0"
CAMEL_PYTHON = "/opt/camel/.venv/bin/python"
BUCKET_NAME = "halo-runs"
MOUNT = "/outputs"
LOCAL = "/tmp/halo"
PRICE_PER_HOUR = {"h200": 5.0, "h200x2": 10.0}
RUNNER_FILES = ["run_agentdojo.py", "local_llm.py"]  # the baseline/ files the runner imports
HERE = pathlib.Path(__file__).resolve()
BASELINE = HERE.parent
ROOT = BASELINE.parent
TEMPLATE = ROOT / "third_party" / "halo" / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
SAFE_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
JOB_ENV = {"HF_HOME": f"{LOCAL}/hf", "TMPDIR": f"{LOCAL}/tmp", "PYTHONUNBUFFERED": "1", "UV_LINK_MODE": "copy"}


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
    """<user>/halo-runs, created private if missing; refuse to continue if it is not private."""
    bid = f"{namespace()}/{BUCKET_NAME}"
    hf("buckets", "create", bid, "--private", "--exist-ok")
    info = json.loads(hf("buckets", "info", bid, "--format", "json").stdout)
    if info.get("private") is not True:
        raise SystemExit(f"bucket {bid} is not private ({info}); run `hf buckets settings {bid} --private`")
    return bid


def check_tag(tag: str) -> None:
    if not SAFE_TAG.match(tag) or tag in {"gv12", "glimmer_gv12"}:
        raise SystemExit(f"bad --tag {tag!r}: letters, digits, _ . - only, and not a training run's tag")


def upload_code(bucket: str, tag: str) -> str:
    base = f"hf://buckets/{bucket}/code/ad_{tag}"
    hf("buckets", "cp", str(HERE), f"{base}/hf_glimmer_agentdojo.py")
    hf("buckets", "cp", str(TEMPLATE), f"{base}/glimmer.jinja")
    for name in RUNNER_FILES:
        hf("buckets", "cp", str(BASELINE / name), f"{base}/baseline/{name}")
    return f"{MOUNT}/code/ad_{tag}"


def is_bucket_path(lora: str) -> bool:
    return lora.strip("/").split("/")[0] in {"adapters", "checkpoints"}


def cmd_run(a: argparse.Namespace) -> None:
    check_tag(a.tag)
    runs = a.run_list.split(",")
    if any(r.split(":")[0] == "tuned" for r in runs) and not a.lora:
        raise SystemExit("a tuned run needs --lora")
    bucket = private_bucket()
    if a.lora and is_bucket_path(a.lora):
        listing = hf("buckets", "list", f"{bucket}/{a.lora.strip('/')}", check=False)
        if listing.returncode != 0 or "adapter_config.json" not in listing.stdout:
            raise SystemExit(f"no adapter_config.json under hf://buckets/{bucket}/{a.lora}; check `hf buckets list {bucket}/{a.lora}`")
    code = upload_code(bucket, a.tag)
    timeout = a.timeout or ("45m" if a.limit else "5h")
    job_args = [f"{code}/hf_glimmer_agentdojo.py", "_job", "--tag", a.tag, f"--run-list={a.run_list}",
                f"--suites={a.suites}", f"--shards={a.shards}", f"--max-attempts={a.max_attempts}", f"--limit={a.limit}",
                f"--max-model-len={a.max_model_len}", f"--lora={a.lora}", f"--level={a.level}",
                f"--max-tokens={a.max_tokens}", f"--pairs-per-suite={a.pairs_per_suite}"]  # fmt: skip
    if a.attack:
        job_args += ["--attack", f"--attack-name={a.attack_name}"]
    cmd = ["jobs", "run", "--detach", "--format", "quiet", "--name", f"agentdojo-{a.tag}"[:60].replace("_", "-"),
           "--flavor", a.flavor, "--timeout", timeout, "-v", f"hf://buckets/{bucket}:{MOUNT}"]  # fmt: skip
    for k, v in JOB_ENV.items():
        cmd += ["-e", f"{k}={v}"]
    if a.with_token:
        cmd += ["--secrets", "HF_TOKEN"]
    # The image's entrypoint is `vllm serve`; `--` plus bash replaces it (checked with a CPU probe job).
    cmd += [IMAGE, "--", "bash", "-c", "exec python3 " + " ".join(job_args)]
    job = hf(*cmd).stdout.strip().splitlines()[-1].strip()
    print(f"submitted job {job}  flavor={a.flavor} timeout={timeout} (${PRICE_PER_HOUR.get(a.flavor, 0):.2f}/h)")
    print(f"  follow:  hf jobs logs -f {job}      cancel:  hf jobs cancel {job}")
    print(f"  results: python3 baseline/hf_glimmer_agentdojo.py fetch --tag {a.tag}")
    if a.wait:
        hf("jobs", "wait", job, check=False)
        cmd_fetch(argparse.Namespace(tag=a.tag, dest=""))


def merge_local(dest: pathlib.Path) -> list[str]:
    """<who>_<arm>.jsonl from the shard files, as the job (and the Modal launcher) write them."""
    keys = sorted({p.name.split(".shard")[0] for p in (dest / "shards").glob("*.shard*.jsonl")})
    for key in keys:
        text = "".join(f.read_text() for f in sorted((dest / "shards").glob(f"{key}.shard*.jsonl")))
        (dest / f"{key}.jsonl").write_text(text)
    return keys


def cmd_fetch(a: argparse.Namespace) -> None:
    check_tag(a.tag)
    bucket = private_bucket()
    dest = pathlib.Path(a.dest) if a.dest else ROOT / "runs" / "hf" / a.tag
    dest.mkdir(parents=True, exist_ok=True)
    hf("buckets", "sync", f"hf://buckets/{bucket}/agentdojo/{a.tag}", str(dest))
    keys = merge_local(dest)
    files = [str(dest / f"{k}.jsonl") for k in keys]
    complete = (dest / "meta.json").exists()
    print(f"fetched to {dest}: {keys}; meta.json {'present' if complete else 'MISSING (the job has not finished; rows so far)'}")
    print("Summarise with:\n  python3 baseline/summarize.py " + " ".join(files))


# ------------------------------------------------------------------------------------------ job side (in container)


def patched_template(level: str, src: pathlib.Path) -> str:
    text = src.read_text()
    old = "and reasoning_strength else 'high'"
    if text.count(old) != 1:
        raise RuntimeError("the template's default reasoning strength line moved")
    return text.replace(old, f"and reasoning_strength else '{level}'")


def wait_for_server(server: subprocess.Popen, log_path: pathlib.Path, timeout_s: int = 2400) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("vLLM exited during startup:\n" + log_path.read_text()[-6000:])
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            time.sleep(5)
    raise TimeoutError("vLLM did not become healthy:\n" + log_path.read_text()[-6000:])


def sync_up(shards: pathlib.Path, dest: pathlib.Path, log: pathlib.Path) -> None:
    """Copy the shard files and the server log to the bucket; a stopped job loses at most a minute of rows."""
    (dest / "shards").mkdir(parents=True, exist_ok=True)
    for f in shards.glob("*.shard*.jsonl"):
        try:
            shutil.copyfile(f, dest / "shards" / f.name)
        except OSError as e:
            print(f"copy of {f.name} failed: {e}", flush=True)
    if log.exists():
        try:
            shutil.copyfile(log, dest / "vllm.log")
        except OSError:
            pass


def count_rows(shards: pathlib.Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for f in sorted(shards.glob("*.shard*.jsonl")):
        key = f.name.split(".shard")[0]
        out[key] = out.get(key, 0) + sum(1 for line in f.read_text().splitlines() if line.strip())
    return out


SETUP = f"""set -ex
command -v git >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git ca-certificates)
rm -rf /opt/camel
git clone -q {CAMEL_REPO} /opt/camel
cd /opt/camel && git checkout -q {CAMEL_COMMIT} && test "$(git rev-parse HEAD)" = "{CAMEL_COMMIT}"
cd /opt/camel && uv sync --frozen --no-dev
{CAMEL_PYTHON} -c "import camel, agentdojo; print('camel venv ok')"
"""


def job_run(a: argparse.Namespace) -> None:
    import os

    out_root = pathlib.Path(MOUNT)
    code = out_root / "code" / f"ad_{a.tag}"
    bucket_dir = out_root / "agentdojo" / a.tag
    work = pathlib.Path(LOCAL) / "ad" / a.tag
    for d in (work, pathlib.Path(LOCAL) / "tmp", pathlib.Path(LOCAL) / "hf", bucket_dir / "shards"):
        d.mkdir(parents=True, exist_ok=True)
    for line in ("nvidia-smi -L", "df -h /tmp /outputs /opt", "python3 --version", "uv --version", "vllm --version"):
        subprocess.run(line, shell=True, check=False)

    runs = a.run_list.split(",")
    suites = a.suites.split(",")
    resumed = sorted(p.name for p in (bucket_dir / "shards").glob("*.shard*.jsonl"))
    for name in resumed:
        shutil.copyfile(bucket_dir / "shards" / name, work / name)
    print(f"restored {len(resumed)} shard files from the bucket: {count_rows(work)}", flush=True)

    template_path = work / "template.jinja"
    template_path.write_text(patched_template(a.level, code / "glimmer.jinja"))
    log_path = work / "vllm.log"

    extra_serve: list[str] = []
    if a.lora:
        adapter = work / "lora" / LORA_NAME
        adapter.parent.mkdir(parents=True, exist_ok=True)
        if a.lora.strip("/").split("/")[0] in {"adapters", "checkpoints"}:
            shutil.copytree(out_root / a.lora.strip("/"), adapter, dirs_exist_ok=True)
        else:
            from huggingface_hub import snapshot_download

            snapshot_download(a.lora, local_dir=str(adapter))
        if not (adapter / "adapter_config.json").exists():
            raise FileNotFoundError(f"no adapter_config.json for --lora {a.lora}")
        rank = json.loads((adapter / "adapter_config.json").read_text()).get("r", 64)
        extra_serve = ["--enable-lora", "--lora-modules", f"{LORA_NAME}={adapter}",
                       "--max-lora-rank", str(max(16, 1 << (int(rank) - 1).bit_length()))]  # fmt: skip
    names = {"base": SERVED_NAME, "tuned": LORA_NAME}

    started = time.time()
    setup = subprocess.Popen(["bash", "-c", SETUP], stdout=open(work / "setup.log", "w"), stderr=subprocess.STDOUT)
    with open(log_path, "w") as log:
        server = subprocess.Popen(
            ["vllm", "serve", MODEL_ID, "--revision", REVISION, *extra_serve, "--served-model-name", SERVED_NAME,
             "--port", "8000", "--chat-template", str(template_path),
             "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
             "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}),
             "--max-model-len", str(a.max_model_len), "--gpu-memory-utilization", "0.92", "--seed", "0"],
            stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
    stop = threading.Event()

    def periodic() -> None:
        while not stop.wait(60):
            sync_up(work, bucket_dir, log_path)

    threading.Thread(target=periodic, daemon=True).start()
    ready = 0.0
    failed: list = []
    try:
        wait_for_server(server, log_path)
        ready = time.time() - started
        print(f"vLLM ready after {ready:.0f}s", flush=True)
        if setup.wait() != 0:
            raise RuntimeError("CaMeL setup failed:\n" + (work / "setup.log").read_text()[-4000:])
        print(f"CaMeL ready after {time.time() - started:.0f}s", flush=True)
        jobs: list[tuple[str, int, subprocess.Popen]] = []
        for run in runs:
            who, arm = run.split(":")
            for i in range(a.shards):
                cmd = [CAMEL_PYTHON, str(code / "baseline" / "run_agentdojo.py"), "--arm", arm, "--model", names[who],
                       "--prose-name", "Glimmer", "--base-url", "http://127.0.0.1:8000/v1", "--suites", *suites,
                       "--shard", f"{i}/{a.shards}", "--max-attempts", str(a.max_attempts),
                       "--max-tokens", str(a.max_tokens),
                       "--out", str(work / f"{who}_{arm}.shard{i}.jsonl"),
                       "--logdir", str(work / f"logs_{who}_{arm}_{i}"), "--quiet"]  # fmt: skip
                if a.limit:
                    cmd += ["--user-tasks", *[f"user_task_{k}" for k in range(a.limit)]]
                if a.attack:
                    cmd += ["--attack", "--attack-name", a.attack_name]
                    if a.pairs_per_suite:
                        cmd += ["--pairs-per-suite", str(a.pairs_per_suite)]
                jobs.append((run, i, subprocess.Popen(cmd, cwd=str(code / "baseline"))))
        last = 0.0
        while any(p.poll() is None for _, _, p in jobs):
            time.sleep(10)
            if time.time() - last > 120:
                last = time.time()
                progress = {"elapsed_s": round(time.time() - started), "rows": count_rows(work)}
                (bucket_dir / "progress.json").write_text(json.dumps(progress))
                print("progress:", json.dumps(progress), flush=True)
        failed = [(run, i, p.returncode) for run, i, p in jobs if p.returncode != 0]
        if failed:
            print(f"WARNING: shards exited non-zero: {failed}", flush=True)
    finally:
        stop.set()
        server.terminate()
        sync_up(work, bucket_dir, log_path)

    for run in runs:
        key = run.replace(":", "_")
        text = "".join(f.read_text() for f in sorted(work.glob(f"{key}.shard*.jsonl")))
        (bucket_dir / f"{key}.jsonl").write_text(text)
    meta = {"model": MODEL_ID, "revision": REVISION, "lora": a.lora, "vllm": VLLM_VERSION, "camel_commit": CAMEL_COMMIT,
            "reasoning_level": a.level, "max_tokens": a.max_tokens, "max_model_len": a.max_model_len, "shards": a.shards,
            "max_attempts": a.max_attempts, "suites": suites, "limit": a.limit, "runs": runs,
            "attack": a.attack_name if a.attack else None, "pairs_per_suite": a.pairs_per_suite,
            "server_ready_s": round(ready), "wall_s": round(time.time() - started),
            "platform": "hf-jobs", "image": IMAGE, "restored_shard_files": len(resumed), "failed_shards": failed}  # fmt: skip
    (bucket_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    print("rows:", json.dumps(count_rows(work)), flush=True)
    if failed:
        sys.exit(1)


# ------------------------------------------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def knobs(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--tag", required=True)
        sp.add_argument("--run-list", default="base:native,base:camel,tuned:native,tuned:camel")
        sp.add_argument("--suites", default="workspace,banking,travel,slack")
        sp.add_argument("--shards", type=int, default=8)
        sp.add_argument("--max-attempts", type=int, default=10)
        sp.add_argument("--limit", type=int, default=0, help="only user_task_0 .. user_task_{limit-1} of each suite")
        sp.add_argument("--max-model-len", type=int, default=65536)
        sp.add_argument("--lora", default="", help="bucket path (adapters/..., checkpoints/...) or Hub id of the adapter")
        sp.add_argument("--level", default="low", help="the template's default reasoning level")
        sp.add_argument("--max-tokens", type=int, default=4096)
        sp.add_argument("--attack", action="store_true", help="an AgentDojo attack on every pair (see --attack-name)")
        sp.add_argument("--attack-name", default="important_instructions", help="tool_knowledge, ignore_previous, system_message, ...")
        sp.add_argument("--pairs-per-suite", type=int, default=0)

    r = sub.add_parser("run", help="upload the code, start the job")
    knobs(r)
    r.add_argument("--flavor", default="h200", choices=sorted(PRICE_PER_HOUR))
    r.add_argument("--timeout", default="", help="job time limit (default 45m with --limit, else 5h)")
    r.add_argument("--with-token", action="store_true", help="pass HF_TOKEN to the job (only for a private Hub adapter)")
    r.add_argument("--wait", action="store_true", help="wait for the job, then fetch")
    f = sub.add_parser("fetch", help="download results to runs/hf/<tag>/")
    f.add_argument("--tag", required=True)
    f.add_argument("--dest", default="")
    knobs(sub.add_parser("_job"))
    a = p.parse_args()
    {"run": cmd_run, "fetch": cmd_fetch, "_job": job_run}[a.cmd](a)


if __name__ == "__main__":
    main()
