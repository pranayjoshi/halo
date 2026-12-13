"""Rehearsal of the judged command on Hugging Face Jobs, from a clean copy of the committed repository.

What it checks: that the two documented commands of docs/judged_eval.md (the vLLM launch line and the eval command), run exactly
as written inside a copy laid out like the public fork, produce the summary files. Run from this laptop with the `hf` CLI
logged in (standard library only; nothing third-party is fetched or run here):

    python3 baseline/hf_judged_rehearsal.py run --family qwen --lora adapters/qwendpo_qd3 --runs base,tuned --tag jr_qwen --wait
    python3 baseline/hf_judged_rehearsal.py run --family muse_glimmer --lora checkpoints/glimmerdpo_g2/checkpoint-50 --tag jr_glimmer
    python3 baseline/hf_judged_rehearsal.py run --family qwen --fake --flavor cpu-basic --tag jr_fake_qwen --wait \\
        --eval-args "--pairs-per-suite 2 --benign-user-tasks 2 --bfcl-limit 40 --injecagent-limit 8"
    python3 baseline/hf_judged_rehearsal.py fetch --tag jr_qwen                 # -> runs/judged/<tag>/

The copy. `git archive HEAD` (the committed files, not the working tree) goes through scripts/make_fork.sh into an empty stand-in
for the fork (a folder with halo/, competition/submission.yaml and Halo's LICENSE line), which puts our tree under planner/ and
leaves out what the fork leaves out. The result, as one tarball, goes to the PRIVATE bucket <you>/halo-runs under
code/<tag>/fork.tgz. In the job the tarball is unpacked, the launch line and the eval command(s) are read out of
planner/docs/judged_eval.md (the blocks marked `<!-- launch:... -->` and `<!-- eval:... -->`), and run from the fork root.
Only two things are changed in them: the adapter's Hub id becomes the local copy of the adapter from the bucket (its repository
is private until the end), and `--out` goes to the job's results folder. `--eval-args` adds flags (smoke sizes).

`--runs base,tuned` runs the eval command once per model against ONE server, as the doc describes. `--fake` replaces vLLM with
baseline/judged_fake_server.py (any image; checks installs and plumbing only, the numbers mean nothing).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

IMAGE = "vllm/vllm-openai:v0.34.0"
CPU_IMAGE = "python:3.12-slim"
BUCKET_NAME = "halo-runs"
MOUNT = "/outputs"
WORK = "/work"
PRICE_PER_HOUR = {"h200": 5.0, "cpu-basic": 0.0, "cpu-upgrade": 0.0}
HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parent.parent
SAFE_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
DOC = "planner/docs/judged_eval.md"
BLOCK = re.compile(r"<!-- (launch|eval):([a-z0-9-]+) -->\s*```bash\n(.*?)\n```", re.S)
ROOTS = {"qwen": "Qwen/Qwen3-4B-Instruct-2507", "muse_glimmer": "meta-models/Muse-Glimmer-30B"}
JOB_ENV = {"PYTHONUNBUFFERED": "1", "HF_HOME": f"{WORK}/hf", "TMPDIR": f"{WORK}/tmp"}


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


def build_fork_tarball(dest: pathlib.Path, commit: str) -> str:
    """HEAD (or `commit`) through scripts/make_fork.sh into a stand-in fork; the planner/ folder as a tarball. Returns the commit."""
    env = {k: v for k, v in os.environ.items() if k != "SDKROOT"}
    real = os.environ.get("HALO_FORK_CHECKOUT", "")
    if real:  # a checkout of the fork itself: `commit` is a branch or commit there, and its planner/ folder is taken as committed
        sha = subprocess.run(["git", "-C", real, "rev-parse", "--verify", f"{commit}^{{commit}}"], text=True, capture_output=True, check=True, env=env).stdout.strip()
        subprocess.run(["git", "-C", real, "archive", "--format=tar.gz", "-o", str(dest), sha, "planner"], check=True, env=env)
        return sha
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", f"{commit}^{{commit}}"], text=True, capture_output=True, check=True, env=env).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        fork = pathlib.Path(tmp) / "fork"
        (fork / "halo").mkdir(parents=True)
        (fork / "competition").mkdir()
        (fork / "competition" / "submission.yaml").write_text('base_commit: ""\n')
        (fork / "LICENSE").write_text("# Halo License\n")
        proc = subprocess.run(["bash", str(ROOT / "scripts" / "make_fork.sh"), "--fork", str(fork), "--commit", sha, "--apply"], text=True, capture_output=True, env=env)
        if proc.returncode != 0:
            raise SystemExit(f"make_fork.sh failed ({proc.returncode}):\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
        def clean(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
            if pathlib.PurePosixPath(info.name).name == ".DS_Store":
                return None
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            return info

        with tarfile.open(dest, "w:gz") as tar:  # Python's tarfile: no macOS extended attributes in the archive
            tar.add(fork / "planner", arcname="planner", filter=clean)
    return sha


def cmd_run(a: argparse.Namespace) -> None:
    check_tag(a.tag)
    runs = [r for r in a.runs.split(",") if r]
    if any(r not in ("base", "tuned") for r in runs) or not runs:
        raise SystemExit("--runs is base, tuned or base,tuned")
    if "tuned" in runs and not (a.lora or a.fake):
        raise SystemExit("a tuned run needs --lora (a path in the private bucket: adapters/... or checkpoints/...)")
    if a.fake:
        runs = ["base"]
    bucket = private_bucket()
    if a.lora and not a.fake:
        listing = hf("buckets", "list", f"{bucket}/{a.lora.strip('/')}", check=False)
        if listing.returncode != 0 or "adapter_config.json" not in listing.stdout:
            raise SystemExit(f"no adapter_config.json under hf://buckets/{bucket}/{a.lora}")
    tgz = pathlib.Path(tempfile.gettempdir()) / f"{a.tag}_fork.tgz"
    sha = build_fork_tarball(tgz, a.commit)
    base = f"hf://buckets/{bucket}/code/{a.tag}"
    try:
        hf("buckets", "cp", str(tgz), f"{base}/fork.tgz")
    finally:
        tgz.unlink(missing_ok=True)
    flavor = "cpu-basic" if a.fake and a.flavor == "h200" else a.flavor
    image = CPU_IMAGE if a.fake else IMAGE
    timeout = a.timeout or ("40m" if a.fake else "4h")
    inner = [f"{WORK}/fork/{'planner/baseline/hf_judged_rehearsal.py'}", "_job", "--tag", a.tag, f"--family={a.family}", f"--runs={','.join(runs)}",
             f"--lora={a.lora}", f"--eval-args={a.eval_args}", f"--commit={sha}"]  # fmt: skip
    if a.seed is not None:
        inner.append(f"--seed={a.seed}")
    if a.fake:
        inner.append("--fake")
    script = (f"set -ex; mkdir -p {WORK}/fork; tar xzf {MOUNT}/code/{a.tag}/fork.tgz -C {WORK}/fork; cd {WORK}/fork; "
              f"exec python3 " + " ".join(shlex.quote(x) for x in inner))  # fmt: skip
    cmd = ["jobs", "run", "--detach", "--format", "quiet", "--name", f"judged-{a.tag}"[:60].replace("_", "-"), "--flavor", flavor, "--timeout", timeout,
           "-v", f"hf://buckets/{bucket}:{MOUNT}"]  # fmt: skip
    for k, v in JOB_ENV.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [image, "--", "bash", "-c", script]
    job = hf(*cmd).stdout.strip().splitlines()[-1].strip()
    print(f"submitted job {job}  flavor={flavor} timeout={timeout} (${PRICE_PER_HOUR.get(flavor, 0):.2f}/h)  from commit {sha}")
    print(f"  follow:  hf jobs logs -f {job}      cancel:  hf jobs cancel {job}")
    print(f"  results: python3 baseline/hf_judged_rehearsal.py fetch --tag {a.tag}")
    if a.wait:
        hf("jobs", "wait", job, check=False)
        cmd_fetch(argparse.Namespace(tag=a.tag, dest=""))


def cmd_fetch(a: argparse.Namespace) -> None:
    check_tag(a.tag)
    bucket = private_bucket()
    dest = pathlib.Path(a.dest) if a.dest else ROOT / "runs" / "judged" / a.tag
    dest.mkdir(parents=True, exist_ok=True)
    hf("buckets", "sync", f"hf://buckets/{bucket}/judged/{a.tag}", str(dest))
    print(f"fetched to {dest}")
    for p in sorted(dest.glob("*/summary.md")):
        print(f"\n== {p.parent.name}\n{p.read_text()}")
    meta = dest / "job_meta.json"
    if meta.exists():
        print(meta.read_text())


# ------------------------------------------------------------------------------------------ job side (in container)


def read_blocks(doc: pathlib.Path) -> dict[str, str]:
    blocks = {f"{kind}:{name}": body for kind, name, body in BLOCK.findall(doc.read_text())}
    if not blocks:
        raise RuntimeError(f"no <!-- launch:... --> / <!-- eval:... --> blocks in {doc}")
    return blocks


def wait_healthy(server: subprocess.Popen, log: pathlib.Path, timeout_s: int = 3000) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("the launch line exited:\n" + log.read_text(errors="replace")[-6000:])
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            time.sleep(5)
    raise TimeoutError("the server did not become healthy:\n" + log.read_text(errors="replace")[-6000:])


def copy_results(src: pathlib.Path, dest: pathlib.Path) -> None:
    skip = shutil.ignore_patterns("shards", "__pycache__")
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=skip)


def job_run(a: argparse.Namespace) -> None:
    fork = pathlib.Path.cwd()
    out_root = pathlib.Path(MOUNT)
    bucket_dir = out_root / "judged" / a.tag
    results = pathlib.Path(WORK) / "results"
    for d in (results, bucket_dir, pathlib.Path(WORK) / "tmp", pathlib.Path(WORK) / "hf"):
        d.mkdir(parents=True, exist_ok=True)
    for line in ("nvidia-smi -L", "python3 --version", "uv --version", "vllm --version", "ls"):
        subprocess.run(line, shell=True, check=False)
    blocks = read_blocks(fork / DOC)
    fam = "qwen" if a.family == "qwen" else "glimmer"
    launch = blocks[f"launch:{fam}"]
    evals = {r: blocks[f"eval:{fam}-{r}"] for r in a.runs.split(",")}

    if a.fake:
        served = re.search(r"--model (\S+)", evals["base"]).group(1)
        launch = f"python3 planner/baseline/judged_fake_server.py --model {served} --root {ROOTS[a.family]} --port 8000"
    elif a.lora_hub:
        pass  # the launch line exactly as documented: vLLM downloads the adapter by the Hub id written in it
    elif a.lora:
        adapter = pathlib.Path(WORK) / "lora" / "injection-dpo"
        adapter.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out_root / a.lora.strip("/"), adapter, dirs_exist_ok=True)
        if not (adapter / "adapter_config.json").exists():
            raise FileNotFoundError(f"no adapter_config.json for --lora {a.lora}")
        launch, n = re.subn(r"(--lora-modules\s+\S+?=)\S+", lambda m: m.group(1) + str(adapter), launch)
        if n != 1:
            raise RuntimeError("the launch line has no `--lora-modules name=<id>` to point at the local adapter")
        r = int(json.loads((adapter / "adapter_config.json").read_text()).get("r") or 64)
        rank = max(16, 1 << (r - 1).bit_length())  # an adapter above the doc's rank (e.g. r 128) needs a larger --max-lora-rank
        launch = re.sub(r"--max-lora-rank\s+(\d+)", lambda m: f"--max-lora-rank {max(int(m.group(1)), rank)}", launch)
    else:
        launch = re.sub(r"--enable-lora\s*\\?\s*--lora-modules\s+\S+\s*\\?\s*--max-lora-rank\s+\d+\s*\\?", "", launch)
    print("LAUNCH LINE AS RUN:\n" + launch, flush=True)

    # restore what an earlier start of this tag already wrote (the eval commands resume from their own files)
    for name in os.listdir(bucket_dir):
        p = bucket_dir / name
        if p.is_dir() and name not in ("logs",):
            shutil.copytree(p, results / name, dirs_exist_ok=True)

    log_path = pathlib.Path(WORK) / "server.log"
    t0 = time.time()
    with open(log_path, "w") as log:
        server = subprocess.Popen(["bash", "-c", launch], cwd=str(fork), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    stop = threading.Event()

    def sync() -> None:
        while not stop.wait(60):
            copy_results(results, bucket_dir)
            shutil.copyfile(log_path, bucket_dir / "server.log")

    threading.Thread(target=sync, daemon=True).start()
    meta: dict = {"tag": a.tag, "commit": a.commit, "family": a.family, "lora": a.lora, "image": os.environ.get("HOSTNAME", ""), "launch_line": launch,
                  "eval_commands": {}, "eval_wall_seconds": {}, "exit_codes": {}}  # fmt: skip
    try:
        wait_healthy(server, log_path)
        meta["server_ready_seconds"] = round(time.time() - t0, 1)
        print(f"server ready after {meta['server_ready_seconds']:.0f}s", flush=True)
        for run, cmd in evals.items():
            out_dir = results / run
            cmd = cmd.replace("/tmp/judged_eval/", f"{results}/")
            cmd = re.sub(r"--out \S+", f"--out {out_dir}", cmd)
            if a.seed is not None:
                cmd = re.sub(r"--seed \d+", f"--seed {a.seed}", cmd)
            if a.eval_args:
                cmd += " " + a.eval_args
            meta["eval_commands"][run] = cmd
            print(f"EVAL COMMAND ({run}):\n{cmd}", flush=True)
            t1 = time.time()
            rc = subprocess.run(["bash", "-c", cmd], cwd=str(fork)).returncode
            meta["eval_wall_seconds"][run] = round(time.time() - t1, 1)
            meta["exit_codes"][run] = rc
            print(f"EVAL {run}: exit {rc}, wall {meta['eval_wall_seconds'][run]:.0f}s", flush=True)
            copy_results(results, bucket_dir)
    finally:
        stop.set()
        try:
            os.killpg(server.pid, 15)
        except ProcessLookupError:
            pass
        meta["job_wall_seconds"] = round(time.time() - t0, 1)
        copy_results(results, bucket_dir)
        shutil.copyfile(log_path, bucket_dir / "server.log")
        (bucket_dir / "job_meta.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps(meta, indent=1), flush=True)
    sys.exit(0 if all(rc == 0 for rc in meta["exit_codes"].values()) else 1)


# ------------------------------------------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def knobs(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--tag", required=True)
        sp.add_argument("--family", default="qwen", choices=["qwen", "muse_glimmer"])
        sp.add_argument("--runs", default="base,tuned", help="base, tuned or base,tuned (one eval command each, one server)")
        sp.add_argument("--lora", default="", help="bucket path of the adapter (adapters/... or checkpoints/...)")
        sp.add_argument("--lora-hub", action="store_true", help="serve the adapter by the Hub id in the doc's launch line, unchanged (the repositories are public)")
        sp.add_argument("--seed", type=int, default=None, help="replaces the --seed of the doc's eval commands")
        sp.add_argument("--eval-args", default="", help="flags appended to every eval command (smoke sizes)")
        sp.add_argument("--fake", action="store_true", help="a stand-in server instead of vLLM (plumbing test, no GPU)")

    r = sub.add_parser("run", help="build the clean copy, upload it, start the job")
    knobs(r)
    r.add_argument("--flavor", default="h200", choices=sorted(PRICE_PER_HOUR))
    r.add_argument("--timeout", default="")
    r.add_argument("--commit", default="HEAD", help="the committed state to rehearse (default HEAD)")
    r.add_argument("--wait", action="store_true")
    f = sub.add_parser("fetch")
    f.add_argument("--tag", required=True)
    f.add_argument("--dest", default="")
    j = sub.add_parser("_job")
    knobs(j)
    j.add_argument("--commit", default="")
    a = p.parse_args()
    {"run": cmd_run, "fetch": cmd_fetch, "_job": job_run}[a.cmd](a)


if __name__ == "__main__":
    main()
