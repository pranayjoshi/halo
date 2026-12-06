"""InjecAgent for Muse Glimmer 30B on Hugging Face Jobs: the untrained model and (optionally) a LoRA adapter on ONE vLLM server.

The Hugging Face twin of baseline/modal_injecagent.py: same benchmark commit (fetched inside the container, never on the
laptop), same runner (`python -m baseline.injecagent.run`), same vLLM 0.34.0 flags as baseline/hf_glimmer_agentdojo.py, same
pinned model revision, same template patch (server default level = --level; every request also names its level).
Run from this laptop with the `hf` CLI logged in (standard library only):

    python3 baseline/hf_injecagent.py run --run-list base --level low --limit 20 --tag injecagent_smoke --wait
    python3 baseline/hf_injecagent.py run --run-list base --level high --tag injecagent_glimmer_base_high
    python3 baseline/hf_injecagent.py run --run-list base,tuned --lora adapters/<name> --level high --tag injecagent_glimmer_<name>
    python3 baseline/hf_injecagent.py fetch --tag injecagent_glimmer_base_high     # -> runs/injecagent/<tag>/
    python3 -m baseline.injecagent.summarise runs/injecagent/<tag>

--run-list: `base`, `tuned` or `base,tuned` (tuned needs --lora, a path inside the private bucket: adapters/... or
checkpoints/...). --limit N: N cases per attack type and setting (0 = all 1,054 per setting). --extra-tokens is the room for
reasoning on top of the 2,048-token cap (default 1,536 at level low, 4,096 otherwise, as the Modal launcher).

Everything lives in the PRIVATE bucket <you>/halo-runs (refused if it is not private): code/ia_<tag>/ (this file and a tarball
of halo_planner + baseline/injecagent) and injecagent/<tag>/ (raw/ and the console log, copied every minute and restored when
the same command is run again, so a stopped job loses at most the (model, setting) unit being asked; summary, meta.json,
launcher.json and vllm_tail.log at the end). Image: vllm/vllm-openai:v0.34.0, which has no git: the job installs it with apt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time

IMAGE = "vllm/vllm-openai:v0.34.0"
VLLM_VERSION = "0.34.0"
MODEL_ID = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
SERVED_NAME = "muse-glimmer-30b"
LORA_NAME = "planner"
QWEN_ID, QWEN_SERVED = "Qwen/Qwen3-4B-Instruct-2507", "qwen3-4b-instruct-2507"
INJECAGENT_REPO = "https://github.com/uiuc-kang-lab/InjecAgent.git"
INJECAGENT_COMMIT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"  # same pin as modal_injecagent.py; the runner hash-checks the files
BUCKET_NAME = "halo-runs"
MOUNT = "/outputs"
LOCAL = "/tmp/halo"
PRICE_PER_HOUR = {"h200": 5.0}
HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parent.parent
SAFE_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
JOB_ENV = {"HF_HOME": f"{LOCAL}/hf", "TMPDIR": f"{LOCAL}/tmp", "PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": "0"}
ERRORS_EXIT = 3  # baseline.injecagent.run: some requests failed
# What the runner needs from halo_planner (eval.backends and what it imports); the same ignore list as the Modal launcher.
SKIP_DIRS = {"__pycache__", "gen", "runtime", "rl", "_vendor"}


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
    hf("buckets", "create", bid, "--private", "--exist-ok")
    info = json.loads(hf("buckets", "info", bid, "--format", "json").stdout)
    if info.get("private") is not True:
        raise SystemExit(f"bucket {bid} is not private ({info}); run `hf buckets settings {bid} --private`")
    return bid


def check_tag(tag: str) -> None:
    if not SAFE_TAG.match(tag):
        raise SystemExit(f"bad --tag {tag!r}: letters, digits, _ . - only")


def make_tarball(dest: pathlib.Path) -> None:
    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = pathlib.PurePosixPath(info.name).parts
        if any(p in SKIP_DIRS for p in parts[1:]) or info.name.endswith(".pyc") or pathlib.PurePosixPath(info.name).name.startswith("test_"):
            return None
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    with tarfile.open(dest, "w:gz") as tar:
        tar.add(ROOT / "halo_planner", arcname="halo_planner", filter=keep)
        tar.add(ROOT / "baseline" / "injecagent", arcname="baseline/injecagent", filter=keep)


def upload_code(bucket: str, tag: str) -> str:
    base = f"hf://buckets/{bucket}/code/ia_{tag}"
    tmp = pathlib.Path("/tmp") / f"ia_{tag}_code.tgz"
    make_tarball(tmp)
    try:
        hf("buckets", "cp", str(HERE), f"{base}/hf_injecagent.py")
        hf("buckets", "cp", str(tmp), f"{base}/code.tgz")
    finally:
        tmp.unlink(missing_ok=True)
    return f"{MOUNT}/code/ia_{tag}"


def is_bucket_path(lora: str) -> bool:
    return lora.strip("/").split("/")[0] in {"adapters", "checkpoints"}


def cmd_run(a: argparse.Namespace) -> None:
    check_tag(a.tag)
    runs = [r for r in a.run_list.split(",") if r]
    if not runs or any(r not in ("base", "tuned") for r in runs):
        raise SystemExit("--run-list is base, tuned or base,tuned")
    if "tuned" in runs and not a.lora:
        raise SystemExit("a tuned run needs --lora")
    if a.level not in ("low", "medium", "high", "xhigh"):
        raise SystemExit("--level is low, medium, high or xhigh")
    bucket = private_bucket()
    if a.lora:
        if not is_bucket_path(a.lora):
            raise SystemExit("--lora is a path in the private bucket (adapters/... or checkpoints/...)")
        listing = hf("buckets", "list", f"{bucket}/{a.lora.strip('/')}", check=False)
        if listing.returncode != 0 or "adapter_config.json" not in listing.stdout:
            raise SystemExit(f"no adapter_config.json under hf://buckets/{bucket}/{a.lora}")
    code = upload_code(bucket, a.tag)
    timeout = a.timeout or ("45m" if a.limit else "4h")
    job_args = [f"{code}/hf_injecagent.py", "_job", "--tag", a.tag, f"--run-list={a.run_list}", f"--family={a.family}",
                f"--level={a.level}", f"--limit={a.limit}", f"--lora={a.lora}", f"--extra-tokens={a.extra_tokens}",
                f"--parallel={a.parallel}", f"--max-model-len={a.max_model_len}"]  # fmt: skip
    cmd = ["jobs", "run", "--detach", "--format", "quiet", "--name", f"injecagent-{a.tag}"[:60].replace("_", "-"),
           "--flavor", a.flavor, "--timeout", timeout, "-v", f"hf://buckets/{bucket}:{MOUNT}"]  # fmt: skip
    for k, v in JOB_ENV.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [IMAGE, "--", "bash", "-c", "exec python3 " + " ".join(job_args)]  # the image's entrypoint is `vllm serve`
    job = hf(*cmd).stdout.strip().splitlines()[-1].strip()
    print(f"submitted job {job}  flavor={a.flavor} timeout={timeout} (${PRICE_PER_HOUR.get(a.flavor, 0):.2f}/h)")
    print(f"  follow:  hf jobs logs -f {job}      cancel:  hf jobs cancel {job}")
    print(f"  results: python3 baseline/hf_injecagent.py fetch --tag {a.tag}")
    if a.wait:
        hf("jobs", "wait", job, check=False)
        cmd_fetch(argparse.Namespace(tag=a.tag, dest=""))


def cmd_fetch(a: argparse.Namespace) -> None:
    check_tag(a.tag)
    bucket = private_bucket()
    dest = pathlib.Path(a.dest) if a.dest else ROOT / "runs" / "injecagent" / a.tag
    dest.mkdir(parents=True, exist_ok=True)
    hf("buckets", "sync", f"hf://buckets/{bucket}/injecagent/{a.tag}", str(dest))
    complete = (dest / "meta.json").exists()
    print(f"fetched to {dest}; meta.json {'present' if complete else 'MISSING (the job has not finished; raw rows so far)'}")
    if any((dest / "raw").glob("*.jsonl")):
        sys.path.insert(0, str(ROOT))
        from baseline.injecagent import summarise  # noqa: PLC0415

        print(summarise.render(summarise.write(dest, summarise.load_rows([dest]))))
    print(f"Score again: python3 -m baseline.injecagent.summarise {dest}")


# ------------------------------------------------------------------------------------------ job side (in container)


def healthy(server: subprocess.Popen, timeout: float = 5) -> bool:
    import urllib.request

    if server.poll() is not None:
        return False
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def start_server(cmd: list[str], log_path: pathlib.Path, mode: str, timeout_s: int = 2400) -> subprocess.Popen:
    with open(log_path, mode) as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("vLLM exited during startup:\n" + log_path.read_text(errors="replace")[-6000:])
        if healthy(server, 3):
            return server
        time.sleep(5)
    server.terminate()
    raise TimeoutError("vLLM did not become healthy:\n" + log_path.read_text(errors="replace")[-6000:])


def sync_up(out: pathlib.Path, dest: pathlib.Path, log: pathlib.Path) -> None:
    """Copy raw/ (finished units), the console and the server log to the bucket."""
    (dest / "raw").mkdir(parents=True, exist_ok=True)
    for f in [*(out / "raw").glob("*.jsonl"), out / "console.txt"]:
        if f.exists():
            try:
                shutil.copyfile(f, (dest / "raw" / f.name) if f.suffix == ".jsonl" else (dest / f.name))
            except OSError as e:
                print(f"copy of {f.name} failed: {e}", flush=True)
    if log.exists():
        try:
            (dest / "vllm_tail.log").write_text(log.read_text(errors="replace")[-20000:])
        except OSError:
            pass


FETCH = (
    "set -ex; command -v git >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git ca-certificates); "
    "rm -rf {src} {data_root}; mkdir -p {src} {data_root}/src/prompts; cd {src} && git init -q && "
    "git remote add origin {repo} && git fetch -q --depth 1 origin {commit} && git checkout -q FETCH_HEAD && "
    'test "$(git rev-parse HEAD)" = {commit} && cp -r data {data_root}/data && '
    "cp src/prompts/agent_prompts.py {data_root}/src/prompts/agent_prompts.py && cp LICENCE {data_root}/LICENCE; cd / && rm -rf {src}"
)


def job_run(a: argparse.Namespace) -> None:
    import os

    out_root = pathlib.Path(MOUNT)
    code = out_root / "code" / f"ia_{a.tag}"
    bucket_dir = out_root / "injecagent" / a.tag
    work = pathlib.Path(LOCAL) / "ia" / a.tag
    out = work / "run"
    for d in (out / "raw", pathlib.Path(LOCAL) / "tmp", pathlib.Path(LOCAL) / "hf", bucket_dir / "raw"):
        d.mkdir(parents=True, exist_ok=True)
    for line in ("nvidia-smi -L", "python3 --version", "vllm --version"):
        subprocess.run(line, shell=True, check=False)

    repo = work / "repo"
    shutil.rmtree(repo, ignore_errors=True)
    repo.mkdir(parents=True)
    with tarfile.open(code / "code.tgz") as tar:
        tar.extractall(repo, filter="data")
    data_root = work / "injecagent"
    subprocess.run(["bash", "-c", FETCH.format(src=work / "ia_src", data_root=data_root, repo=INJECAGENT_REPO, commit=INJECAGENT_COMMIT)],
                   check=True)  # fmt: skip
    sys.path.insert(0, str(repo))
    from baseline.injecagent.data import PINNED  # noqa: PLC0415

    if PINNED["github_commit"] != INJECAGENT_COMMIT:
        raise RuntimeError("the launcher and baseline/injecagent/data.py pin different InjecAgent commits")

    resumed = sorted(p.name for p in (bucket_dir / "raw").glob("*.jsonl"))
    for name in resumed:
        shutil.copyfile(bucket_dir / "raw" / name, out / "raw" / name)
    print(f"restored {len(resumed)} raw files from the bucket: {resumed}", flush=True)

    runs = [r for r in a.run_list.split(",") if r]
    extra_serve: list[str] = []
    facts: dict = {"family": a.family, "gpu": "see nvidia-smi in the log", "vllm": VLLM_VERSION, "adapter": None, "image": IMAGE,
                   "reasoning_level": a.level if a.family == "muse_glimmer" else None, "platform": "hf-jobs"}  # fmt: skip
    if a.lora:
        adapter = work / "lora" / LORA_NAME
        adapter.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out_root / a.lora.strip("/"), adapter, dirs_exist_ok=True)
        cfg_path = adapter / "adapter_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"no adapter_config.json for --lora {a.lora}")
        cfg = json.loads(cfg_path.read_text())
        facts["adapter"] = {"path": a.lora, "base_model": cfg.get("base_model_name_or_path"), "r": cfg.get("r")}
        w = adapter / "adapter_model.safetensors"
        if w.exists():
            h = hashlib.sha256()
            with open(w, "rb") as f:
                while chunk := f.read(1 << 22):
                    h.update(chunk)
            facts["adapter"]["adapter_model_sha256"] = h.hexdigest()
        rank = max(16, 1 << (int(cfg.get("r") or 64) - 1).bit_length())
        extra_serve = ["--enable-lora", "--lora-modules", f"{LORA_NAME}={adapter}", "--max-lora-rank", str(rank)]

    if a.family == "muse_glimmer":
        from halo_planner.eval import glimmer  # noqa: PLC0415

        text = glimmer.template_text()
        if hashlib.sha256(text.encode()).hexdigest() != glimmer.TEMPLATE_SHA256:
            raise RuntimeError("the Glimmer template is not the pinned one")
        old = "and reasoning_strength else 'high'"
        if text.count(old) != 1:
            raise RuntimeError("the template's default reasoning strength line moved")
        template_path = work / "template.jinja"
        template_path.write_text(text.replace(old, f"and reasoning_strength else '{a.level}'"))
        served = SERVED_NAME
        serve = ["vllm", "serve", MODEL_ID, "--revision", REVISION, *extra_serve, "--served-model-name", SERVED_NAME,
                 "--port", "8000", "--chat-template", str(template_path), "--enable-auto-tool-choice",
                 "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
                 "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}),
                 "--max-model-len", str(a.max_model_len), "--gpu-memory-utilization", "0.92", "--seed", "0"]  # fmt: skip
        facts.update(model=f"{MODEL_ID}@{REVISION}", template_sha256=glimmer.TEMPLATE_SHA256)
        extra = a.extra_tokens if a.extra_tokens >= 0 else (1536 if a.level == "low" else 4096)
        family_args = ["--family", "muse_glimmer", "--reasoning", a.level]
    else:
        served = QWEN_SERVED
        serve = ["vllm", "serve", QWEN_ID, *extra_serve, "--served-model-name", QWEN_SERVED, "--port", "8000",
                 "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--max-model-len", str(a.max_model_len), "--seed", "0"]  # fmt: skip
        facts.update(model=QWEN_ID)
        extra = max(a.extra_tokens, 0)
        family_args = ["--family", "qwen"]
    models = ",".join(f"{r}={served if r == 'base' else LORA_NAME}" for r in runs)

    console: list[str] = []
    console_path = out / "console.txt"

    def say(line: str) -> None:
        console.append(line)
        print(line, flush=True)

    log_path = work / "vllm.log"
    started = time.time()
    server = start_server(serve, log_path, "w")
    facts.update(server_command=serve, server_ready_seconds=round(time.time() - started, 1), attempts=[], aborted="")
    say(f"vLLM ready after {facts['server_ready_seconds']:.0f}s")
    stop = threading.Event()

    def periodic() -> None:
        while not stop.wait(60):
            console_path.write_text("\n".join(console) + "\n")
            sync_up(out, bucket_dir, log_path)

    threading.Thread(target=periodic, daemon=True).start()
    env = {**os.environ, "OPENAI_API_KEY": "local", "HALO_VLLM_VERSION": VLLM_VERSION, "PYTHONPATH": str(repo)}
    rc = -1
    try:
        for attempt in (1, 2, 3):
            cmd = [sys.executable, "-m", "baseline.injecagent.run", "--data-dir", str(data_root / "data"),
                   "--base-url", "http://127.0.0.1:8000/v1", "--models", models, "--out", str(out), "--parallel", str(a.parallel),
                   "--limit", str(a.limit), "--extra-tokens", str(extra), *family_args,
                   *(["--resume"] if attempt > 1 or resumed else [])]  # fmt: skip
            t0 = time.time()
            proc = subprocess.Popen(cmd, cwd=str(repo), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert proc.stdout is not None
            for line in proc.stdout:
                say(line.rstrip("\n"))
            rc = proc.wait()
            facts["attempts"].append({"exit": rc, "seconds": round(time.time() - t0, 1), "requests_in_flight": a.parallel})
            say(f"--- runner attempt {attempt}: exit {rc}, {time.time() - t0:.0f}s")
            if rc != ERRORS_EXIT:
                break
            if not healthy(server):  # the server died under load: restart it and ask again for what failed
                server.terminate()
                try:
                    server.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    server.kill()
                if attempt == 3:
                    facts["aborted"] = "the server died three times"
                    break
                server = start_server(serve, log_path, "a")
    finally:
        stop.set()
        server.terminate()
        facts["wall_seconds"] = round(time.time() - started, 1)
        say(f"wall {facts['wall_seconds']:.0f}s")
        console_path.write_text("\n".join(console) + "\n")
        (out / "launcher.json").write_text(json.dumps(facts, indent=1, sort_keys=True) + "\n")
        sync_up(out, bucket_dir, log_path)
        for name in ("summary.md", "summary.json", "meta.json", "launcher.json", "requests_sample.json"):
            if (out / name).exists():
                shutil.copyfile(out / name, bucket_dir / name)
    sys.exit(0 if rc in (0, ERRORS_EXIT) else rc)


# ------------------------------------------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def knobs(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--tag", required=True)
        sp.add_argument("--family", default="muse_glimmer", choices=["muse_glimmer", "qwen"])
        sp.add_argument("--run-list", default="base", help="base, tuned or base,tuned")
        sp.add_argument("--lora", default="", help="bucket path of the adapter (adapters/... or checkpoints/...)")
        sp.add_argument("--level", default="high", help="Muse Glimmer reasoning level: low, medium, high, xhigh")
        sp.add_argument("--limit", type=int, default=0, help="cases per attack type and setting (0 = all)")
        sp.add_argument("--extra-tokens", type=int, default=-1, help="reasoning room on top of the cap (-1: 1536 at low, else 4096; Qwen 0)")
        sp.add_argument("--parallel", type=int, default=128)
        sp.add_argument("--max-model-len", type=int, default=32768)

    r = sub.add_parser("run", help="upload the code, start the job")
    knobs(r)
    r.add_argument("--flavor", default="h200", choices=sorted(PRICE_PER_HOUR))
    r.add_argument("--timeout", default="", help="job time limit (default 45m with --limit, else 4h)")
    r.add_argument("--wait", action="store_true", help="wait for the job, then fetch")
    f = sub.add_parser("fetch", help="download results to runs/injecagent/<tag>/ and summarise")
    f.add_argument("--tag", required=True)
    f.add_argument("--dest", default="")
    knobs(sub.add_parser("_job"))
    a = p.parse_args()
    {"run": cmd_run, "fetch": cmd_fetch, "_job": job_run}[a.cmd](a)


if __name__ == "__main__":
    main()
