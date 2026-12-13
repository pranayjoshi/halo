"""Run the judged eval (docs/judged_eval.md) on one EC2 GPU instance and bring the per-episode results home.

Standard library only; the `aws` CLI (profile from HALO_AWS_PROFILE, region us-east-2) does the AWS calls, the `hf` CLI copies our own adapters.

    python3 baseline/aws_judged.py run --tag aws_qwen_full949 --family qwen --lora adapters/qwendpo_qd3 --runs base,tuned \\
        --eval-args "--parts attack,benign --pairs-per-suite 560"
    python3 baseline/aws_judged.py run --tag aws_glimmer_full949_base --family muse_glimmer --runs base --eval-args "..."
    python3 baseline/aws_judged.py run --tag ev_qwen_retrain --family qwen --runs tuned --lora-local runs/judged/tr_qwen_full/adapter   # an adapter on this laptop
                                                                                                                                       # (or s3://<our bucket>/<prefix>) instead of the HF bucket
    python3 baseline/aws_judged.py watch --tag aws_qwen_full949          # keeps the output upload links fresh until the instance is gone
    python3 baseline/aws_judged.py status --tag aws_qwen_full949
    python3 baseline/aws_judged.py fetch --tag aws_qwen_full949          # -> runs/judged/<tag>/, then judged_eval.py --recompute on each

What `run` does: packs the committed repository into the clean fork copy (the same tarball as baseline/hf_judged_rehearsal.py), copies
our adapter from the private Hugging Face bucket to a scratch folder, uploads both to ONE private S3 bucket, signs download links,
and starts one instance from the AWS Deep Learning Base GPU AMI. The instance has no role and no key. Its user-data fetches the two
inputs, runs `docker run vllm/vllm-openai:v0.34.0 ... hf_judged_rehearsal.py _job` (the same job the Hugging Face rehearsal ran: the
launch line and the eval commands are read out of the doc), uploads the result tarball and powers off (the instance terminates).

Why the upload links are refreshed. The links that let the instance PUT its results are signed with the laptop's login session, whose
credentials last 15 minutes, and a link stops working when the credentials that signed it expire. A link made at launch would be dead
by the time a multi-hour run finishes. So the instance reads its upload links from its own instance tags (instance-metadata tags are
on), and `watch` re-signs them every two minutes and rewrites the tags. The tags carry only upload links to the bucket's `out/<tag>/`
keys, in base64 pieces. Nothing else is stored on the instance: no keys, no tokens, no role. If nobody refreshes, the instance retries
for 90 minutes after the job ends and then powers off anyway (the job's files stay on its disk, which is deleted with it).

Guards on every instance: tags Project=halo-hack, MaxHours=8, IdleMin=30; terminate on shutdown; `shutdown -h +480` at boot.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import hmac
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
import time
import urllib.parse

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))

# The AWS profile and the bucket come from the environment, so this file names no account:
#   HALO_AWS_PROFILE  a named profile of the aws CLI (required; the default profile is refused)
#   HALO_AWS_BUCKET   the bucket for inputs and results (optional; halo-hack-evals-<account id> when unset)
PROFILE = os.environ.get("HALO_AWS_PROFILE", "")
REGION = "us-east-2"
_BUCKET = os.environ.get("HALO_AWS_BUCKET", "")


def bucket() -> str:
    global _BUCKET
    if not _BUCKET:
        _BUCKET = "halo-hack-evals-" + aws("sts", "get-caller-identity", "--query", "Account", "--output", "text").stdout.strip()
    return _BUCKET


HF_BUCKET = "pranayjoshi/halo-runs"
AMI_PARAM = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"
IMAGE = "vllm/vllm-openai:v0.34.0"
# US dollars per hour, on demand, us-east-2. g6e = NVIDIA L40S 48 GB, g6 = NVIDIA L4 24 GB (Qwen fits on either; Glimmer on neither).
PRICE = {"p5.4xlarge": 6.88, "g6e.xlarge": 1.861, "g6e.2xlarge": 2.242, "g6e.4xlarge": 3.004, "g6.xlarge": 0.805, "g6.2xlarge": 0.978,
         "g6e.12xlarge": 10.493}  # 4 x L40S = 192 GB: Glimmer with --tp 4
SPEND_CAP = 250.0
EXPECTED_HOURS = {"qwen": 1.0, "muse_glimmer": 4.0}  # an estimate for the full-size attack and benign parts
SAFE_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
SAFE_ARGS = re.compile(r"^[A-Za-z0-9_ ,./=:-]*$")
TAG_VALUE_MAX = 256
CHUNK = 236  # base64 characters per tag value, after "<generation>."
SUBNET_AZ = ("us-east-2a", "us-east-2b", "us-east-2c")


# ------------------------------------------------------------------------------------------------ aws plumbing


def aws(*args: str, check: bool = True, input_text: str | None = None) -> subprocess.CompletedProcess:
    if not PROFILE or PROFILE == "default":
        raise SystemExit("set HALO_AWS_PROFILE to a named aws CLI profile (the default profile is never used)")
    cmd = ["aws", "--profile", PROFILE, "--region", REGION, *args]
    proc = subprocess.run(cmd, text=True, capture_output=True, input=input_text)
    if check and proc.returncode != 0:
        raise SystemExit(f"aws {' '.join(args[:3])} failed ({proc.returncode}):\n{proc.stderr[-2000:]}")
    return proc


def aws_json(*args: str) -> object:
    return json.loads(aws(*args, "--output", "json").stdout or "null")


def credentials() -> dict:
    """The current session credentials, in memory only (never printed or written)."""
    proc = subprocess.run(["aws", "configure", "export-credentials", "--profile", PROFILE, "--format", "process"], text=True, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"cannot read the {PROFILE} session ({proc.stderr[-300:]}); run `aws login --profile {PROFILE}`")
    return json.loads(proc.stdout)


def fresh_credentials(min_minutes: float = 6.0) -> dict:
    """Credentials with at least `min_minutes` left, so a link signed now still works a few minutes later."""
    for _ in range(40):
        c = credentials()
        exp = dt.datetime.fromisoformat(c["Expiration"])
        left = (exp - dt.datetime.now(dt.timezone.utc)).total_seconds() / 60
        if left >= min_minutes:
            return c
        time.sleep(20)
    raise SystemExit(f"the {PROFILE} session does not refresh; run `aws login --profile {PROFILE}`")


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def presign(method: str, key: str, creds: dict, expires: int = 3600, now: dt.datetime | None = None) -> str:
    """A SigV4 query-signed link for one object of the bucket (the session token is part of it)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    amz, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    host = f"{bucket()}.s3.{REGION}.amazonaws.com"
    scope = f"{day}/{REGION}/s3/aws4_request"
    params = {"X-Amz-Algorithm": "AWS4-HMAC-SHA256", "X-Amz-Credential": f"{creds['AccessKeyId']}/{scope}", "X-Amz-Date": amz,
              "X-Amz-Expires": str(expires), "X-Amz-SignedHeaders": "host", "X-Amz-Security-Token": creds["SessionToken"]}  # fmt: skip
    query = "&".join(f"{urllib.parse.quote(k, safe='~')}={urllib.parse.quote(v, safe='~')}" for k, v in sorted(params.items()))
    uri = "/" + urllib.parse.quote(key, safe="/~")
    canonical = f"{method}\n{uri}\n{query}\nhost:{host}\n\nhost\nUNSIGNED-PAYLOAD"
    to_sign = f"AWS4-HMAC-SHA256\n{amz}\n{scope}\n{hashlib.sha256(canonical.encode()).hexdigest()}"
    k = _hmac(_hmac(_hmac(_hmac(("AWS4" + creds["SecretAccessKey"]).encode(), day), REGION), "s3"), "aws4_request")
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    return f"https://{host}{uri}?{query}&X-Amz-Signature={sig}"


def chunk_tags(prefix: str, url: str, generation: int) -> list[tuple[str, str]]:
    """The url as instance tags: <prefix>n = piece count, <prefix>0.. = '<generation>.<base64 piece>'. Tag values allow only
    letters, digits and _ . : / = + - @, so the link goes in as base64 (urlsafe alphabet, '=' padding)."""
    data = base64.urlsafe_b64encode(url.encode()).decode()
    pieces = [data[i : i + CHUNK] for i in range(0, len(data), CHUNK)]
    tags = [(f"{prefix}{i}", f"{generation}.{p}") for i, p in enumerate(pieces)]
    tags.append((f"{prefix}n", f"{generation}.{len(pieces)}"))
    assert all(len(v) <= TAG_VALUE_MAX for _, v in tags)
    return tags


def join_tags(prefix: str, read) -> str | None:
    """Inverse of chunk_tags (read(key) -> value or None); None when the pieces are from different generations."""
    gen, n = read(f"{prefix}n").split(".")
    parts = []
    for i in range(int(n)):
        g, piece = read(f"{prefix}{i}").split(".", 1)
        if g != gen:
            return None
        parts.append(piece)
    return base64.urlsafe_b64decode("".join(parts)).decode()


# ------------------------------------------------------------------------------------------------ the instance script

# Runs on the instance, as root, from user-data. Placeholders are @@NAME@@.
USER_DATA = r"""#!/bin/bash
shutdown -h +@@GUARD_MIN@@ "halo-hack hard guard"
exec > >(tee -a /var/log/halo-run.log) 2>&1
set -u
export HOME=/root
TAG=@@TAG@@
mkdir -p /data/outputs/code/$TAG /data/work
say() { echo "[halo $(date -u +%H:%M:%S)] $*"; echo "[halo] $*" > /dev/console 2>/dev/null || true; }

# helper: read an upload link out of the instance tags, and PUT a file to it (the link is re-read on every attempt)
cat > /data/helper.py <<'PYEOF'
import base64, json, os, sys, time, urllib.request, urllib.error

def imds(path):
    tok = urllib.request.urlopen(urllib.request.Request("http://169.254.169.254/latest/api/token", method="PUT",
        headers={"X-aws-ec2-metadata-token-ttl-seconds": "120"}), timeout=5).read().decode()
    return urllib.request.urlopen(urllib.request.Request("http://169.254.169.254/latest/meta-data/" + path,
        headers={"X-aws-ec2-metadata-token": tok}), timeout=5).read().decode()

def link(prefix):
    read = lambda k: imds("tags/instance/" + k)
    gen, n = read(prefix + "n").split(".")
    parts = []
    for i in range(int(n)):
        g, piece = read(prefix + str(i)).split(".", 1)
        if g != gen:
            raise RuntimeError("tags from two generations")
        parts.append(piece)
    return base64.urlsafe_b64decode("".join(parts)).decode()

def put(prefix, path):
    url = link(prefix)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        req = urllib.request.Request(url, data=f, method="PUT", headers={"Content-Length": str(size)})
        urllib.request.urlopen(req, timeout=900).read()

if __name__ == "__main__":
    cmd = sys.argv[1]
    try:
        if cmd == "put":
            put(sys.argv[2], sys.argv[3])
        elif cmd == "link":
            print(link(sys.argv[2]))
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read()[:200], file=sys.stderr); sys.exit(1)
    except Exception as e:
        print("put failed:", repr(e)[:300], file=sys.stderr); sys.exit(1)
PYEOF

say "boot; fetching inputs"
for i in 1 2 3 4 5; do curl -fsSL --retry 5 --retry-delay 3 -o /data/outputs/code/$TAG/fork.tgz "@@FORK_URL@@" && break; sleep 5; done
@@ADAPTER_FETCH@@
ls -la /data/outputs/code/$TAG /data/outputs 2>&1 | head -20
[ -s /data/outputs/code/$TAG/fork.tgz ] || { say "fork.tgz did not download"; shutdown -h now; }

cat > /data/outputs/job.sh <<'JOBEOF'
@@JOB_SH@@
JOBEOF

pack() { mkdir -p /data/outputs/judged/$TAG; cp /data/docker.log /data/outputs/judged/$TAG/instance_docker.log 2>/dev/null; cp /var/log/halo-run.log /data/outputs/judged/$TAG/instance_boot.log 2>/dev/null
  tar czf /data/results.tgz -C /data/outputs/judged $TAG; }
status_loop() { n=0; while true; do
    { echo "time $(date -u +%FT%TZ)"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>&1 | head -2
      docker ps --format '{{.Names}} {{.Status}}' 2>&1 | head -3
      find /data/outputs/judged/$TAG -name '*.jsonl' -path '*agentdojo*' -not -path '*/shards/*' 2>/dev/null | head -4 | while read f; do echo "$f $(wc -l < $f)"; done
      echo "--- tail of the job log"; tail -n 20 /data/docker.log 2>/dev/null | cut -c1-300; } > /data/status.txt 2>&1
    python3 /data/helper.py put log /data/status.txt || true
    n=$((n+1)); if [ $((n % 5)) -eq 0 ]; then pack; python3 /data/helper.py put res /data/results.tgz || true; fi
    sleep 120; done; }
status_loop &
SL=$!

say "docker pull @@IMAGE@@"
for i in 1 2 3 4 5; do docker pull @@IMAGE@@ && break; sleep 10; done
say "docker run"
START=$(date +%s)
timeout @@DOCKER_S@@ docker run --rm --name job --gpus all --ipc=host @@DOCKER_FLAGS@@ -e PYTHONUNBUFFERED=1 -e HF_HOME=/work/hf -e TMPDIR=/work/tmp \
  -v /data/outputs:/outputs -v /data/work:/work --entrypoint bash @@IMAGE@@ /outputs/job.sh > /data/docker.log 2>&1
RC=$?
say "docker exited $RC after $(( $(date +%s) - START ))s"
kill $SL 2>/dev/null
echo "{\"docker_exit\": $RC, \"docker_seconds\": $(( $(date +%s) - START )), \"instance_type\": \"@@ITYPE@@\", \"image\": \"@@IMAGE@@\"}" > /data/host_meta.json
mkdir -p /data/outputs/judged/$TAG; cp /data/host_meta.json /data/outputs/judged/$TAG/host_meta.json
pack
ls -la /data/results.tgz
DEADLINE=$(( $(date +%s) + 5400 ))
until python3 /data/helper.py put res /data/results.tgz; do
  [ $(date +%s) -gt $DEADLINE ] && { say "upload gave up"; break; }
  sleep 20
done
{ echo "DONE docker_exit=$RC"; tail -n 5 /data/docker.log | cut -c1-300; } > /data/status.txt
python3 /data/helper.py put log /data/status.txt || true
say "uploaded; powering off"
shutdown -h now
"""


def render_job_sh(tag: str, family: str, runs: str, lora: str, eval_args: str, commit: str, seed: int | None, lora_hub: bool = False) -> str:
    inner = ["planner/baseline/hf_judged_rehearsal.py", "_job", "--tag", tag, f"--family={family}", f"--runs={runs}", f"--lora={lora}",
             f"--eval-args={eval_args}", f"--commit={commit}"]  # fmt: skip
    if seed is not None:
        inner.append(f"--seed={seed}")
    if lora_hub:
        inner.append("--lora-hub")
    return (f"set -ex; mkdir -p /work/fork; tar xzf /outputs/code/{tag}/fork.tgz -C /work/fork; cd /work/fork; "
            "exec python3 " + " ".join(shlex.quote(x) for x in inner))  # fmt: skip


def render_user_data(*, tag: str, fork_url: str, adapter_url: str | None, lora: str, job_sh: str, instance_type: str, max_hours: float = 8.0,
                     image: str = IMAGE, docker_flags: str = "") -> str:
    """`adapter_url` is any tarball that is unpacked into /data/outputs (an adapter for the eval, the prepared data for a training run)."""
    adapter = (f'for i in 1 2 3 4 5; do curl -fsSL --retry 5 --retry-delay 3 -o /data/adapter.tgz "{adapter_url}" && break; sleep 5; done; '
               "tar xzf /data/adapter.tgz -C /data/outputs && rm /data/adapter.tgz") if adapter_url else "true"
    text = USER_DATA
    for k, v in {"TAG": tag, "FORK_URL": fork_url, "ADAPTER_FETCH": adapter, "JOB_SH": job_sh, "IMAGE": image, "ITYPE": instance_type,
                 "DOCKER_FLAGS": docker_flags, "GUARD_MIN": str(int(max_hours * 60)), "DOCKER_S": str(int(max_hours * 3600 - 1800))}.items():
        text = text.replace(f"@@{k}@@", v)
    assert "@@" not in text
    return text


# ------------------------------------------------------------------------------------------------ run / watch / status / fetch


def check_tag(tag: str) -> None:
    if not SAFE_TAG.match(tag):
        raise SystemExit(f"bad --tag {tag!r}: letters, digits, _ . - only")


def launch_file(tag: str) -> pathlib.Path:
    return ROOT / "runs" / "judged" / tag / "aws_launch.json"


def load_launch(tag: str) -> dict:
    p = launch_file(tag)
    if not p.exists():
        raise SystemExit(f"no {p}; was `run` done for tag {tag}?")
    return json.loads(p.read_text())


def ebs_per_hour(gb: int) -> float:
    return gb * 0.08 / 730 + (6000 - 3000) * 0.005 / 730 + (500 - 125) * 0.04 / 730


def hourly(itype: str, gb: int, spot: bool = False) -> float:
    return (spot_price(itype) if spot else PRICE[itype]) + ebs_per_hour(gb)


def spot_price(itype: str) -> float:
    """The highest current spot price of the type over the region's zones (what a spot launch costs per hour, roughly)."""
    rows = aws_json("ec2", "describe-spot-price-history", "--instance-types", itype, "--product-descriptions", "Linux/UNIX",
                    "--start-time", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"))["SpotPriceHistory"]  # type: ignore[index]
    prices = [float(r["SpotPrice"]) for r in rows]
    return min(max(prices), PRICE[itype]) if prices else PRICE[itype]


def spent_so_far() -> float:
    total = 0.0
    for p in (ROOT / "runs" / "judged").glob("*/aws_launch.json"):
        d = json.loads(p.read_text())
        total += d.get("actual_cost") if d.get("actual_cost") is not None else d.get("expected_cost", 0.0)
    return total


def patch_fork(tgz: pathlib.Path, max_model_len: int | None, gpu_util: float | None, tp: int | None = None) -> None:
    """Change numbers in the doc's launch line inside the tarball (used only when the doc's line does not fit the GPU)."""
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(tgz) as t:
            t.extractall(tmp, filter="data")
        doc = pathlib.Path(tmp) / "planner" / "docs" / "judged_eval.md"
        text = doc.read_text()
        if max_model_len:
            text, n = re.subn(r"--max-model-len \d+", f"--max-model-len {max_model_len}", text)
            assert n, "no --max-model-len in the doc"
        if gpu_util:
            text = re.sub(r"--gpu-memory-utilization [0-9.]+", f"--gpu-memory-utilization {gpu_util}", text)
        if tp:  # split the model over tp GPUs: not the judged single-GPU line, recorded in aws_launch.json
            text, n = re.subn(r"(?m)^(vllm serve [^\n]*)$", rf"\1 --tensor-parallel-size {tp}", text)
            assert n, "no vllm serve line in the doc"
        doc.write_text(text)
        with tarfile.open(tgz, "w:gz") as t:
            t.add(pathlib.Path(tmp) / "planner", arcname="planner")


def cmd_run(a: argparse.Namespace) -> None:
    from hf_judged_rehearsal import build_fork_tarball

    check_tag(a.tag)
    runs = [r for r in a.runs.split(",") if r]
    if not runs or any(r not in ("base", "tuned") for r in runs):
        raise SystemExit("--runs is base, tuned or base,tuned")
    if a.lora_local:
        if a.lora:
            raise SystemExit("--lora and --lora-local are two sources of the same adapter: give one")
        a.lora = f"adapters/local_{a.tag}"  # where the job finds it under /outputs
    if a.lora_hub and a.lora:
        raise SystemExit("--lora-hub serves the adapter named in the doc's launch line: give no --lora or --lora-local with it")
    if "tuned" in runs and not a.lora and not a.lora_hub:
        raise SystemExit("a tuned run needs --lora (a path in hf://buckets/pranayjoshi/halo-runs), --lora-local (a folder, or an s3:// prefix of our bucket) or --lora-hub")
    if not SAFE_ARGS.match(a.eval_args):
        raise SystemExit("--eval-args has characters outside letters, digits and _ , . / = : -")
    if launch_file(a.tag).exists() and not a.force:
        raise SystemExit(f"{launch_file(a.tag)} exists: this tag was launched already (use another --tag, or --force)")
    itype = a.instance_type
    hr = hourly(itype, a.volume_gb, a.spot)
    exp_h = a.expected_hours or EXPECTED_HOURS[a.family]
    expected, worst = hr * exp_h, hr * a.max_hours
    prior = spent_so_far()
    print(f"COST  {itype} ${hr - ebs_per_hour(a.volume_gb):.2f}/h{' (spot now)' if a.spot else ''} + {a.volume_gb} GB gp3 = ${hr:.2f}/h; expected {exp_h:g} h = ${expected:.2f}; worst case ({a.max_hours:g} h guard) ${worst:.2f}")
    print(f"      recorded spend of earlier launches ${prior:.2f}; this one would bring the expected total to ${prior + expected:.2f} (cap ${SPEND_CAP:.0f})")
    if prior + expected > SPEND_CAP:
        raise SystemExit("over the spend cap; not launching")

    scratch = pathlib.Path(tempfile.mkdtemp(prefix="aws_judged_"))
    try:
        fork = scratch / "fork.tgz"
        sha = build_fork_tarball(fork, a.commit)
        if a.max_model_len or a.gpu_util or a.tp:
            patch_fork(fork, a.max_model_len, a.gpu_util, a.tp)
        adapter_tgz = None
        if a.lora:
            lora = a.lora.strip("/")
            local = scratch / "hf"
            if a.lora_local.startswith("s3://"):  # a prefix of our own bucket, e.g. what a training run uploaded
                src = scratch / "s3"
                aws("s3", "sync", a.lora_local, str(src), "--only-show-errors")
            elif a.lora_local:
                src = pathlib.Path(a.lora_local)
            else:
                src = local / lora
                proc = subprocess.run(["hf", "buckets", "sync", f"hf://buckets/{HF_BUCKET}/{lora}", str(src)], text=True, capture_output=True)
                if proc.returncode != 0:
                    raise SystemExit(f"could not copy hf://buckets/{HF_BUCKET}/{lora}:\n{proc.stdout[-800:]}{proc.stderr[-800:]}")
            if not (src / "adapter_config.json").exists() or not (src / "adapter_model.safetensors").exists():
                raise SystemExit(f"{src} holds no adapter (adapter_config.json and adapter_model.safetensors)")
            adapter_tgz = scratch / "adapter.tgz"
            skip = {"scheduler.pt", "trainer_state.json", "README.md"}
            with tarfile.open(adapter_tgz, "w:gz") as t:
                for f in sorted(src.iterdir()):
                    if f.is_file() and f.name not in skip:
                        t.add(f, arcname=f"{lora}/{f.name}")
        aws("s3", "cp", str(fork), f"s3://{bucket()}/in/{a.tag}/fork.tgz", "--only-show-errors")
        if adapter_tgz:
            aws("s3", "cp", str(adapter_tgz), f"s3://{bucket()}/in/{a.tag}/adapter.tgz", "--only-show-errors")
        launch(a, sha, hr, expected, worst, runs)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)  # the local adapter copy goes here
        print(f"scratch folder {scratch} removed: {not scratch.exists()}")


def launch(a: argparse.Namespace, sha: str, hr: float, expected: float, worst: float, runs: list[str], *, job_sh: str | None = None,
           image: str = IMAGE, docker_flags: str = "", has_input: bool | None = None, record: dict | None = None) -> None:
    """Start the instance. The defaults are the eval job; baseline/aws_train.py passes its own job script, image, docker flags,
    whether an input tarball (in/<tag>/adapter.tgz, unpacked into /data/outputs) was uploaded, and extra keys for aws_launch.json."""
    ami = aws("ssm", "get-parameter", "--name", AMI_PARAM, "--query", "Parameter.Value", "--output", "text").stdout.strip()
    if job_sh is None:
        job_sh = render_job_sh(a.tag, a.family, ",".join(runs), a.lora.strip("/") if a.lora else "", a.eval_args, sha, a.seed,
                               lora_hub=getattr(a, "lora_hub", False))
    if has_input is None:
        has_input = bool(a.lora)
    subnets = {s["AvailabilityZone"]: s["SubnetId"] for s in aws_json("ec2", "describe-subnets", "--filters", "Name=default-for-az,Values=true")["Subnets"]}  # type: ignore[index]
    tags = [{"Key": "Project", "Value": "halo-hack"}, {"Key": "MaxHours", "Value": f"{a.max_hours:g}"}, {"Key": "IdleMin", "Value": "30"},
            {"Key": "Name", "Value": f"halo-hack-{a.tag}"[:200]}, {"Key": "Tag", "Value": a.tag}]  # fmt: skip
    bdm = [{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": a.volume_gb, "VolumeType": "gp3", "Iops": 6000, "Throughput": 500, "DeleteOnTermination": True}}]
    deadline = time.time() + 60 * a.retry_minutes
    inst, last_err = None, ""
    while inst is None:
        for az in SUBNET_AZ:
            if az not in subnets:
                continue
            creds = fresh_credentials(min_minutes=9)  # the download links must still work when the instance has booted
            fork_url = presign("GET", f"in/{a.tag}/fork.tgz", creds)
            adapter_url = presign("GET", f"in/{a.tag}/adapter.tgz", creds) if has_input else None
            user_data = render_user_data(tag=a.tag, fork_url=fork_url, adapter_url=adapter_url, lora=a.lora, job_sh=job_sh, instance_type=a.instance_type,
                                         max_hours=a.max_hours, image=image, docker_flags=docker_flags)
            ud_path = pathlib.Path(tempfile.mkstemp(suffix=".sh")[1])
            ud_path.write_text(user_data)
            try:
                proc = aws("ec2", "run-instances", "--image-id", ami, "--instance-type", a.instance_type, "--subnet-id", subnets[az], "--count", "1",
                           "--block-device-mappings", json.dumps(bdm), "--instance-initiated-shutdown-behavior", "terminate",
                           "--metadata-options", "HttpTokens=required,HttpEndpoint=enabled,InstanceMetadataTags=enabled,HttpPutResponseHopLimit=2",
                           "--tag-specifications", json.dumps([{"ResourceType": "instance", "Tags": tags}, {"ResourceType": "volume", "Tags": tags[:3]}]),
                           "--user-data", f"file://{ud_path}", "--output", "json",
                           *(["--instance-market-options", json.dumps({"MarketType": "spot", "SpotOptions": {"SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"}})] if a.spot else []),
                           check=False)  # fmt: skip
            finally:
                ud_path.unlink(missing_ok=True)
            if proc.returncode == 0:
                inst = json.loads(proc.stdout)["Instances"][0]
                break
            last_err = proc.stderr[-600:]
            print(f"  {time.strftime('%H:%M:%S')} {az}: {'InsufficientInstanceCapacity' if 'InsufficientInstanceCapacity' in last_err else last_err.strip()[-300:]}", flush=True)
            if not any(k in last_err for k in ("InsufficientInstanceCapacity", "InsufficientCapacity", "capacity-not-available")):
                raise SystemExit(f"run-instances failed, not retrying:\n{last_err}")
        if inst is None:
            if time.time() > deadline:
                raise SystemExit(f"no {a.instance_type} capacity in any default subnet of {REGION} for {a.retry_minutes:g} minutes; not switching type.")
            time.sleep(45)
    rec = {"tag": a.tag, "instance_id": inst["InstanceId"], "instance_type": a.instance_type, "az": inst["Placement"]["AvailabilityZone"], "ami": ami,
           "launched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "commit": sha, "family": a.family, "runs": runs,
           "spot": a.spot, "lora": a.lora, "lora_hub": getattr(a, "lora_hub", False), "eval_args": a.eval_args, "max_model_len": a.max_model_len, "tensor_parallel": a.tp, "max_hours": a.max_hours, "gpu_memory_utilization": a.gpu_util,
           "volume_gb": a.volume_gb, "hourly_usd": round(hr, 3), "expected_cost": round(expected, 2), "worst_case_cost": round(worst, 2),
           "actual_cost": None, "image": image, **(record or {})}  # fmt: skip
    launch_file(a.tag).parent.mkdir(parents=True, exist_ok=True)
    launch_file(a.tag).write_text(json.dumps(rec, indent=1))
    refresh_tags(a.tag, inst["InstanceId"], 0)
    print(f"LAUNCHED {inst['InstanceId']} ({a.instance_type}, {rec['az']}) tag={a.tag} commit={sha[:7]}  expected ${expected:.2f}, worst case ${worst:.2f}")
    print(f"  keep the upload links fresh:  python3 baseline/aws_judged.py watch --tag {a.tag}")
    print(f"  then:  python3 baseline/aws_judged.py status --tag {a.tag}   /   fetch --tag {a.tag}")


def refresh_tags(tag: str, instance_id: str, generation: int) -> None:
    creds = fresh_credentials(min_minutes=6)
    tags = chunk_tags("res", presign("PUT", f"out/{tag}/results.tgz", creds, expires=3600), generation)
    tags += chunk_tags("log", presign("PUT", f"out/{tag}/status.txt", creds, expires=3600), generation)
    aws("ec2", "create-tags", "--resources", instance_id, "--tags", json.dumps([{"Key": k, "Value": v} for k, v in tags]))


def instance_state(instance_id: str) -> dict:
    res = aws_json("ec2", "describe-instances", "--instance-ids", instance_id)["Reservations"]  # type: ignore[index]
    if not res:  # a terminated instance drops out of the listing after about an hour
        return {"state": "gone", "reason": "", "launch": None, "type": ""}
    r = res[0]["Instances"][0]
    return {"state": r["State"]["Name"], "reason": r.get("StateTransitionReason", ""), "launch": r["LaunchTime"], "type": r["InstanceType"]}


def cost_now(rec: dict, st: dict) -> tuple[float, float]:
    start = dt.datetime.fromisoformat((st["launch"] or rec["launched_at"]).replace("Z", "+00:00"))
    end = dt.datetime.now(dt.timezone.utc)
    if st["state"] == "gone" and rec.get("actual_cost") is not None:  # the end time is no longer known: keep the cost recorded at shutdown
        return rec["actual_cost"] / rec["hourly_usd"], rec["actual_cost"]
    m = re.search(r"\((\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) GMT\)", st["reason"])
    if st["state"] in ("shutting-down", "terminated", "stopped") and m:
        end = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)
    hours = max((end - start).total_seconds(), 0) / 3600
    return hours, hours * rec["hourly_usd"]


def cmd_watch(a: argparse.Namespace) -> None:
    recs = [load_launch(t) for t in a.tag]
    gen = int(time.time())
    last: dict[str, str] = {}
    while True:
        alive = 0
        for rec in recs:
            try:
                st = instance_state(rec["instance_id"])
            except SystemExit as e:  # an expired sign-in must not end the watch: it carries on once `aws login` has been run again
                print(f"{time.strftime('%H:%M:%S')} {rec['tag']}: cannot reach AWS ({str(e)[-120:].strip()}); run `aws login --profile {PROFILE}`", flush=True)
                alive += 1
                continue
            if st["state"] in ("pending", "running"):
                alive += 1
                gen += 1
                try:
                    refresh_tags(rec["tag"], rec["instance_id"], gen)
                except SystemExit as e:
                    print(f"{rec['tag']}: refresh failed: {str(e)[:200]}", flush=True)
            elif last.get(rec["tag"]) != st["state"] and st["state"] != "gone":
                rec.update(load_launch(rec["tag"]))  # the file may have been corrected since this watch started
                hours, cost = cost_now(rec, st)
                rec["actual_cost"] = round(cost, 2)
                launch_file(rec["tag"]).write_text(json.dumps(rec, indent=1))
                print(f"{rec['tag']}: {rec['instance_id']} is {st['state']} after {hours:.2f} h = ${cost:.2f}", flush=True)
            if last.get(rec["tag"]) != st["state"]:
                print(f"{time.strftime('%H:%M:%S')} {rec['tag']} {rec['instance_id']} -> {st['state']}", flush=True)
            last[rec["tag"]] = st["state"]
        if not alive:
            break
        time.sleep(a.every)
    print("every watched instance is gone", flush=True)


def get_text(key: str) -> str:
    p = aws("s3", "cp", f"s3://{bucket()}/{key}", "-", check=False)
    return p.stdout if p.returncode == 0 else ""


def cmd_status(a: argparse.Namespace) -> None:
    for tag in a.tag:
        rec = load_launch(tag)
        st = instance_state(rec["instance_id"])
        hours, cost = cost_now(rec, st)
        print(f"== {tag}: {rec['instance_id']} {st['state']}  up {hours:.2f} h, ${cost:.2f} so far (expected ${rec['expected_cost']}, worst ${rec['worst_case_cost']})")
        text = get_text(f"out/{tag}/status.txt")
        print(text[-1800:] if text else "  (no status upload yet)")
        ls = aws("s3", "ls", f"s3://{bucket()}/out/{tag}/", check=False).stdout.strip()
        print(ls)
        if a.console:
            out = aws("ec2", "get-console-output", "--instance-id", rec["instance_id"], "--latest", "--output", "text").stdout
            print("\n".join(out.splitlines()[-25:]))


def cmd_fetch(a: argparse.Namespace) -> None:
    check_tag(a.tag)
    dest = pathlib.Path(a.dest) if a.dest else ROOT / "runs" / "judged" / a.tag
    dest.mkdir(parents=True, exist_ok=True)
    tgz = dest / "results.tgz"
    aws("s3", "cp", f"s3://{bucket()}/out/{a.tag}/results.tgz", str(tgz), "--only-show-errors")
    with tarfile.open(tgz) as t:
        members = [m for m in t.getmembers() if m.name.split("/", 1)[0] == a.tag]
        for m in members:
            m.name = m.name.split("/", 1)[1] if "/" in m.name else ""
        t.extractall(dest, members=[m for m in members if m.name], filter="data")
    tgz.unlink()
    print(f"fetched to {dest}")
    meta = dest / "job_meta.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        print(f"job: exit codes {m.get('exit_codes')}, eval wall seconds {m.get('eval_wall_seconds')}, server ready {m.get('server_ready_seconds')} s")
    status = 0
    for d in sorted(p for p in dest.iterdir() if p.is_dir() and (p / "summary.json").exists()):
        print(f"\n== recompute {d.name}")
        rc = subprocess.run([sys.executable, str(HERE.parent / "judged_eval.py"), "--recompute", str(d)]).returncode
        status |= rc
        if (d / "summary.md").exists():
            print((d / "summary.md").read_text()[:2500])
    sys.exit(status)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="pack, upload, launch one instance")
    r.add_argument("--tag", required=True)
    r.add_argument("--family", default="qwen", choices=["qwen", "muse_glimmer"])
    r.add_argument("--runs", default="base,tuned", help="base, tuned or base,tuned (one eval command each, one server)")
    r.add_argument("--lora", default="", help="adapter path in hf://buckets/pranayjoshi/halo-runs (adapters/... or checkpoints/...)")
    r.add_argument("--eval-args", default="", help="flags appended to each eval command")
    r.add_argument("--lora-local", default="", help="the adapter as a local folder, or an s3:// prefix of our bucket, instead of --lora (e.g. runs/judged/<train tag>/adapter)")
    r.add_argument("--lora-hub", action="store_true", help="serve the adapter by the Hub id in the doc's launch line, unchanged (what a judge runs)")
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--commit", default="HEAD")
    r.add_argument("--instance-type", default="p5.4xlarge", choices=sorted(PRICE))
    r.add_argument("--volume-gb", type=int, default=300)
    r.add_argument("--expected-hours", type=float, default=0.0)
    r.add_argument("--max-model-len", type=int, default=None, help="replace the doc's --max-model-len in the launch line (recorded in aws_launch.json)")
    r.add_argument("--gpu-util", type=float, default=None, help="replace the doc's --gpu-memory-utilization (recorded)")
    r.add_argument("--retry-minutes", type=float, default=0.0, help="when there is no capacity, try the three zones again every 45 s for this long")
    r.add_argument("--tp", type=int, default=None, help="append --tensor-parallel-size to the launch line (multi-GPU machines; recorded)")
    r.add_argument("--max-hours", type=float, default=8.0, help="hard shutdown guard on the instance")
    r.add_argument("--force", action="store_true")
    r.add_argument("--spot", action="store_true", help="one-time spot instance (separate, larger spot vCPU limit); the cost check still counts the on-demand price, the spot ceiling")
    w = sub.add_parser("watch", help="re-sign the upload links into the instance tags every --every seconds until the instances are gone")
    w.add_argument("--tag", action="append", required=True)
    w.add_argument("--every", type=int, default=120)
    s = sub.add_parser("status")
    s.add_argument("--tag", action="append", required=True)
    s.add_argument("--console", action="store_true", help="also the last lines of the instance's console")
    f = sub.add_parser("fetch")
    f.add_argument("--tag", required=True)
    f.add_argument("--dest", default="")
    a = p.parse_args()
    {"run": cmd_run, "watch": cmd_watch, "status": cmd_status, "fetch": cmd_fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
