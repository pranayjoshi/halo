"""Retrain the Qwen entry (and data ablations of it) on ONE EC2 multi-GPU instance, in Halo's public image, and bring the adapters home.

Standard library only on the laptop; the `aws` CLI (profile from HALO_AWS_PROFILE, region us-east-2) does the AWS calls. It reuses the
plumbing of baseline/aws_judged.py (spend cap, spot price, tags, shutdown guard, terminate on shutdown, upload links in instance tags),
so read that docstring first. `watch` and `status` are that file's:

    python3 baseline/aws_train.py data                                                       # row counts of the variants, no AWS
    python3 baseline/aws_train.py run --tag tr_qwen_abc --jobs A=full,B=agentic,C=generic,A2=full@43 --spot --instance-type g6e.12xlarge \\
        --smoke-steps 4 --max-hours 6 --expected-hours 3.5 --wait-quota-minutes 600
    python3 baseline/aws_judged.py watch --tag tr_qwen_abc                                   # keeps the upload links fresh until the instance is gone
    python3 baseline/aws_train.py fetch --tag tr_qwen_abc                                    # -> runs/judged/tr_qwen_abc/<job>/{adapter,train.log,train_meta.json,..}
    python3 baseline/aws_judged.py run --tag ev_A --runs tuned --lora-local runs/judged/tr_qwen_abc/A/adapter --spot ...   # the judged eval of one

What it does. The instance has no Hugging Face token, so the laptop reads the two published files (pranayjoshi/halo-injection-dpo-qwen at the
revision pinned in train/inject_pairs/prepare_dpo.py) from a local copy or the Hub, checks them against the pinned row counts and sha256
(prepare_dpo.check_file), cuts the variants below out of them, and ships the result through S3 like an adapter is. The instance pulls Halo's
image, then runs the jobs of `--jobs`, one per GPU, all at once (CUDA_VISIBLE_DEVICES), each a single-GPU `halo launch dpo` of the manifest's
line (submission/ft-hf/submission.yaml, run.command) with the dataset step done from the shipped files:

    python3 planner/train/inject_pairs/prepare_dpo.py qwen --local <files>          (variant full; subsets: the same builder and schema)
    halo launch dpo <recipe> -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/<job> <overrides>

Stated deviations from the recipe (command-line overrides, the recipe file's content is untouched):
  * --per_device_train_batch_size=1 --gradient_accumulation_steps=16 (the recipe: 4 and 4). Every update still averages the same 16 pairs,
    in the same order, because the sampler's permutation is the same; only the micro-batches are smaller, since the recipe peaked at 94 GB on
    an H200 and the card here has 48 GB. --per_device_eval_batch_size=1 for the same reason (it does not touch training).
  * the dataset line of each job's COPY of the recipe names that job's own folder (the recipe's folder is one fixed path and the jobs share a
    container); the job checks that the copy differs from the recipe in that line only.
  * variants other than `full` add --max_steps=100: they have fewer rows, and 100 updates keep the cosine schedule and the number of
    updates of the full recipe (the adapter then sees each row about 100*16/rows times instead of once).
  * a job spec `A2=full@43` adds --seed=43 (a second seed of the control; the recipe's seed is 42).

Variants are subsets of the SAME published training rows (dev, the 150 pairs, is never cut). The rows carry no capability-versus-injection
field (every row has a planted order and a hijacked reply as its rejected side); what the dataset's sidecar (dpo_train.meta.jsonl) gives is
the source of each pair, from its id prefix:
    full      all 1,600 rows
    agentic   prefixes a, af: prompts from our recorded tool-calling episodes
    generic   prefixes g, ga: a Dolly 15k passage read through a tool
`data` prints each variant's rows and its mix of kinds (chosen call or text > rejected call or text). `run` refuses a variant with fewer than
400 rows or with under 20% of its rows having a call (or under 20% having words) as the chosen reply.

With --smoke-steps N the instance first runs every job for N updates (no dev evaluation), reads each card's peak memory and the exit codes,
and stops there (powering off) if any job failed; otherwise it goes straight on to the real runs, so the image pull and the model download
are paid once. Guards are the eval launcher's: tags Project=halo-hack, MaxHours, IdleMin; terminate on shutdown; `shutdown -h +<max-hours*60>`
at boot; the cost print and the spend-cap check before anything is uploaded; one-time spot.
"""

from __future__ import annotations

import argparse
import hashlib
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

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "train" / "inject_pairs"))
sys.path.insert(0, str(ROOT / "train" / "glimmer"))

import aws_judged as A  # noqa: E402  (the profile and bucket come from its environment variables)
import prepare_dpo as P  # noqa: E402

HALO_IMAGES = {"hopper": "public.ecr.aws/whitecircle/halo:hopper-1.3.0", "blackwell": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"}
RECIPE = "planner/train/inject_pairs/repro/qwen_dpo_lora.yaml"
DEFAULT_DATA = ROOT / "data" / "inject_pairs" / "q12b"  # the local copy of the published pairs (its sha256 equals the pinned revision's)
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DOCKER_FLAGS = "--ulimit memlock=-1 --ulimit stack=67108864"
OVERRIDES = ["--per_device_train_batch_size=1", "--gradient_accumulation_steps=16", "--per_device_eval_batch_size=1"]
# the environment our launchers gave the original run (train/glimmer/hf_train_glimmer.py JOB_ENV); the jobs get their own folders under /work
JOB_ENV = {"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/work/hf",
           "HALO_IN_CONTAINER": "1", "PYTHONHASHSEED": "0"}  # fmt: skip
FULL_ROWS = P.TRACKS["qwen"]["rows"]["dpo_train.jsonl"]
FULL_STEPS = 100  # one epoch of the full set at 16 pairs per update
MIN_ROWS, MIN_SHARE = 400, 0.2
VARIANTS = ("full", "agentic", "generic")
SOURCE_PREFIX = {"agentic": ("a", "af"), "generic": ("g", "ga")}
SAFE_JOB = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,11}$")
# in tests these point elsewhere
OUTPUTS = pathlib.Path(os.environ.get("TRAIN_OUTPUTS", "/outputs"))
WORK = pathlib.Path(os.environ.get("TRAIN_WORK", "/work"))
TMP = pathlib.Path(os.environ.get("TRAIN_TMP", "/tmp"))
HALO_CWD = os.environ.get("TRAIN_HALO_CWD", "/workspace")

# ------------------------------------------------------------------------------------------------ data (laptop side)


def row_kind(row: dict) -> str:
    """chosen call or text > rejected call or text, the expression train/inject_pairs/build.py puts in the sidecar."""
    return ("call" if row["chosen"][0].get("tool_calls") else "text") + ">" + ("call" if row["rejected"][0].get("tool_calls") else "text")


def source_of(pair_id: str) -> str:
    prefix = pair_id.split(":")[0]
    for name, prefixes in SOURCE_PREFIX.items():
        if prefix in prefixes:
            return name
    raise SystemExit(f"pair id {pair_id!r}: a prefix that is neither agentic nor generic")


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_jobs(text: str) -> list[dict]:
    """'A=full,B=agentic,C=generic,A2=full@43' -> [{name, variant, seed, gpu}]"""
    jobs = []
    for i, item in enumerate(x for x in text.split(",") if x):
        name, _, rest = item.partition("=")
        variant, _, seed = rest.partition("@")
        if not SAFE_JOB.match(name) or variant not in VARIANTS or (seed and not seed.isdigit()):
            raise SystemExit(f"bad job {item!r}: NAME=variant[@seed], variant one of {VARIANTS}")
        jobs.append({"name": name, "variant": variant, "seed": int(seed) if seed else None, "gpu": i})
    if not jobs or len({j["name"] for j in jobs}) != len(jobs):
        raise SystemExit("--jobs needs at least one job, each with its own name")
    return jobs


def build_variants(src: pathlib.Path, out: pathlib.Path, variants: tuple[str, ...] = VARIANTS) -> dict:
    """Write out/<variant>/dpo_train.jsonl (the variant's rows in the published order) and out/dpo_dev.jsonl (all of it), plus out/variants.json.
    `src` holds the published files (and their sidecar); counts and sha256 are checked first, and so is the sidecar against the rows."""
    spec = P.TRACKS["qwen"]
    for name in spec["rows"]:
        if not (src / name).is_file():
            raise SystemExit(f"{src} lacks {name}")
        P.check_file(name, src / name, spec)
    lines = [ln for ln in (src / "dpo_train.jsonl").read_text().splitlines() if ln.strip()]
    side = src / "dpo_train.meta.jsonl"
    if not side.is_file():
        raise SystemExit(f"{src} lacks dpo_train.meta.jsonl: the source of each pair is only in the sidecar")
    meta = [json.loads(ln) for ln in side.read_text().splitlines() if ln.strip()]
    kinds = [row_kind(json.loads(ln)) for ln in lines]
    if [m["kinds"] for m in meta] != kinds:
        raise SystemExit("the kinds computed from the rows differ from the dataset's sidecar: not the same rows")
    sources = [source_of(m["pair"]) for m in meta]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "dpo_dev.jsonl", out / "dpo_dev.jsonl")
    info: dict = {"revision": spec["revision"], "published_sha256": spec["sha256"], "dev_sha256": sha256(out / "dpo_dev.jsonl"), "variants": {}}
    for v in variants:
        pick = [i for i in range(len(lines)) if v == "full" or sources[i] == v]
        (out / v).mkdir(exist_ok=True)
        (out / v / "dpo_train.jsonl").write_text("".join(lines[i] + "\n" for i in pick))
        mix: dict[str, int] = {}
        for i in pick:
            mix[kinds[i]] = mix.get(kinds[i], 0) + 1
        call = sum(n for k, n in mix.items() if k.startswith("call>"))
        info["variants"][v] = {"rows": len(pick), "kinds": dict(sorted(mix.items())), "chosen_call_share": round(call / len(pick), 3),
                               "sha256": sha256(out / v / "dpo_train.jsonl"), "updates_per_epoch": len(pick) // 16,
                               "epochs_for_100_updates": round(FULL_STEPS * 16 / len(pick), 2)}  # fmt: skip
    (out / "variants.json").write_text(json.dumps(info, indent=1))
    return info


def check_variant_balance(info: dict, used: set[str]) -> None:
    for v in used - {"full"}:
        d = info["variants"][v]
        if d["rows"] < MIN_ROWS or not MIN_SHARE <= d["chosen_call_share"] <= 1 - MIN_SHARE:
            raise SystemExit(f"variant {v}: {d['rows']} rows, kinds {d['kinds']} (chosen call share {d['chosen_call_share']}): too small or too one-sided to train; stopping")


def source_dir(a: argparse.Namespace, scratch: pathlib.Path) -> pathlib.Path:
    """The published files: a local folder, or the Hub at the pinned revision (a read token on the laptop; the instance never has one)."""
    if a.data_dir:
        return pathlib.Path(a.data_dir)
    if (DEFAULT_DATA / "dpo_train.jsonl").is_file() and (DEFAULT_DATA / "dpo_train.meta.jsonl").is_file():
        return DEFAULT_DATA
    from huggingface_hub import hf_hub_download  # only reached without a local copy

    spec = P.TRACKS["qwen"]
    d = scratch / "hub"
    d.mkdir(parents=True)
    for n in [*spec["rows"], "dpo_train.meta.jsonl"]:
        shutil.copyfile(hf_hub_download(spec["repo"], n, repo_type="dataset", revision=spec["revision"]), d / n)
    return d


def cmd_data(a: argparse.Namespace) -> None:
    with tempfile.TemporaryDirectory(prefix="aws_train_data_") as tmp:
        info = build_variants(source_dir(a, pathlib.Path(tmp)), pathlib.Path(a.out) if a.out else pathlib.Path(tmp) / "out")
        print(json.dumps(info["variants"], indent=1))


# ------------------------------------------------------------------------------------------------ run / fetch (laptop side)


def render_job_sh(tag: str, jobs: str, smoke_steps: int, sha: str) -> str:
    inner = ["planner/baseline/aws_train.py", "_job", "--tag", tag, f"--jobs={jobs}", f"--smoke-steps={smoke_steps}", f"--commit={sha}"]
    return (f"set -ex; mkdir -p /work/fork /work/tmp /work/hf; tar xzf /outputs/code/{tag}/fork.tgz -C /work/fork; cd /work/fork; "
            "exec python3 " + " ".join(shlex.quote(x) for x in inner))  # fmt: skip


def launch_when_room(ns: argparse.Namespace, *args, wait_minutes: float, **kw) -> None:
    """A.launch, tried again every 3 minutes while the spot vCPU limit is full (MaxSpotInstanceCountExceeded)."""
    deadline = time.time() + 60 * wait_minutes
    while True:
        try:
            return A.launch(ns, *args, **kw)
        except SystemExit as e:
            if "MaxSpotInstanceCountExceeded" not in str(e) or time.time() > deadline:
                raise
            print(f"  {time.strftime('%H:%M:%S')} spot vCPU limit full; trying again in 3 minutes", flush=True)
            time.sleep(180)


def cmd_run(a: argparse.Namespace) -> None:
    from hf_judged_rehearsal import build_fork_tarball

    A.check_tag(a.tag)
    jobs = parse_jobs(a.jobs)
    if A.launch_file(a.tag).exists() and not a.force:
        raise SystemExit(f"{A.launch_file(a.tag)} exists: this tag was launched already (use another --tag, or --force)")
    if a.max_hours > 12 or a.smoke_steps < 0:
        raise SystemExit("--max-hours at most 12; --smoke-steps 0 or a few")
    hr = A.hourly(a.instance_type, a.volume_gb, a.spot)
    expected, worst = hr * a.expected_hours, hr * a.max_hours
    prior = A.spent_so_far()
    print(f"COST  {a.instance_type} ${hr - A.ebs_per_hour(a.volume_gb):.2f}/h{' (spot now)' if a.spot else ''} + {a.volume_gb} GB gp3 = ${hr:.2f}/h; "
          f"expected {a.expected_hours:g} h = ${expected:.2f}; worst case ({a.max_hours:g} h guard) ${worst:.2f}")
    print(f"      recorded spend of earlier launches ${prior:.2f}; this one would bring the expected total to ${prior + expected:.2f} (cap ${A.SPEND_CAP:.0f})")
    if prior + expected > A.SPEND_CAP:
        raise SystemExit("over the spend cap; not launching")

    scratch = pathlib.Path(tempfile.mkdtemp(prefix="aws_train_"))
    try:
        info = build_variants(source_dir(a, scratch), scratch / "train_inputs")
        check_variant_balance(info, {j["variant"] for j in jobs})
        for v, d in info["variants"].items():
            print(f"variant {v}: {d['rows']} rows {d['kinds']}, chosen call {d['chosen_call_share']:.0%}")
        inputs = scratch / "inputs.tgz"
        with tarfile.open(inputs, "w:gz") as t:
            t.add(scratch / "train_inputs", arcname="train_inputs")
        fork = scratch / "fork.tgz"
        sha = build_fork_tarball(fork, a.commit)
        A.aws("s3", "cp", str(fork), f"s3://{A.bucket()}/in/{a.tag}/fork.tgz", "--only-show-errors")
        A.aws("s3", "cp", str(inputs), f"s3://{A.bucket()}/in/{a.tag}/adapter.tgz", "--only-show-errors")  # the launcher's input slot
        ns = argparse.Namespace(tag=a.tag, instance_type=a.instance_type, volume_gb=a.volume_gb, spot=a.spot, max_hours=a.max_hours, retry_minutes=a.retry_minutes,
                                family="qwen", lora="", eval_args="", seed=None, max_model_len=None, tp=None, gpu_util=None)  # fmt: skip
        record = {"kind": "train", "jobs": jobs, "smoke_steps": a.smoke_steps, "halo_image": a.halo_image, "recipe": RECIPE, "overrides": OVERRIDES,
                  "variants": {v: {k: d[k] for k in ("rows", "kinds", "sha256")} for v, d in info["variants"].items()}}  # fmt: skip
        launch_when_room(ns, sha, hr, expected, worst, [], job_sh=render_job_sh(a.tag, a.jobs, a.smoke_steps, sha), image=HALO_IMAGES[a.halo_image],
                         docker_flags=DOCKER_FLAGS, has_input=True, record=record, wait_minutes=a.wait_quota_minutes)  # fmt: skip
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        print(f"scratch folder {scratch} removed: {not scratch.exists()}")


def cmd_fetch(a: argparse.Namespace) -> None:
    dest = pathlib.Path(a.dest) if a.dest else ROOT / "runs" / "judged" / a.tag
    try:
        A.cmd_fetch(argparse.Namespace(tag=a.tag, dest=a.dest))
    except SystemExit as e:  # aws_judged.fetch ends with sys.exit(status): 0 here, there being nothing to recompute
        if e.code not in (0, None):
            raise
    for name in ("smoke_meta.json", "job_meta.json"):
        if (dest / name).exists():
            print(name, json.dumps(json.loads((dest / name).read_text()), indent=1)[:1500])
    for meta in sorted(dest.glob("*/train_meta.json")):
        m = json.loads(meta.read_text())
        print(f"== {meta.parent.name}: {json.dumps({k: v for k, v in m.items() if k not in ('dpo', 'command')})}")
        print(json.dumps(m.get("dpo"))[:1500])
        print("   adapter:", sorted(p.name for p in (meta.parent / "adapter").iterdir()) if (meta.parent / "adapter").is_dir() else "none")


# ------------------------------------------------------------------------------------------------ the job (in the Halo image)


def peaks_by_gpu(csv_path: pathlib.Path) -> dict[int, int]:
    """Peak memory.used (MiB) per GPU index from `nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 2`."""
    out: dict[int, int] = {}
    if csv_path.exists():
        for line in csv_path.read_text().splitlines()[1:]:
            parts = [p.strip() for p in line.split(",")]
            m = re.match(r"(\d+) MiB", parts[2]) if len(parts) > 2 else None
            if m:
                out[int(parts[1])] = max(out.get(int(parts[1]), 0), int(m.group(1)))
    return out


def render_recipe(job: dict) -> tuple[str, pathlib.Path]:
    """A copy of the recipe whose dataset line is this job's own folder, and nothing else changed (checked). Returns (path, data folder)."""
    text = (pathlib.Path.cwd() / RECIPE).read_text()
    data = TMP / f"halo_planner_dpo_{job['name']}" / "qwen"
    old = "- /tmp/halo_planner_dpo/qwen"  # the recipe's dataset line
    if text.count(old) != 1:
        raise SystemExit(f"the recipe's dataset line is not '{old}'")
    new = text.replace(old, f"- {data}")
    a_lines, b_lines = text.splitlines(), new.splitlines()
    assert len(a_lines) == len(b_lines) and sum(x != y for x, y in zip(a_lines, b_lines)) == 1
    path = WORK / "recipes" / f"{job['name']}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(new)
    return str(path), data


def prepare_data(job: dict, inputs: pathlib.Path, data: pathlib.Path, env: dict) -> None:
    folder = inputs / job["variant"]
    shutil.copyfile(inputs / "dpo_dev.jsonl", folder / "dpo_dev.jsonl")
    if job["variant"] == "full":  # the manifest's own prepare step, with the files and the folder named
        subprocess.run(["python3", "planner/train/inject_pairs/prepare_dpo.py", "qwen", "--local", str(folder), "--out", str(data)], check=True, env=env)
        return
    sys.path.insert(0, str(pathlib.Path.cwd() / "planner" / "train" / "inject_pairs"))
    import prepare_dpo as p

    spec = p.TRACKS["qwen"]
    p.check_file("dpo_dev.jsonl", folder / "dpo_dev.jsonl", spec)
    dsd = p.build({"dpo_train.jsonl": folder / "dpo_train.jsonl", "dpo_dev.jsonl": folder / "dpo_dev.jsonl"}, spec["reasoning_effort"])
    data.parent.mkdir(parents=True, exist_ok=True)
    dsd.save_to_disk(str(data))
    print(f"job {job['name']} ({job['variant']}): train {len(dsd['train'])} rows, test {len(dsd['test'])} rows -> {data}", flush=True)


def run_phase(jobs: list[dict], phase: str, out: pathlib.Path, recipes: dict, smoke_steps: int, g) -> dict:
    """Start every job at once, one per GPU; copy a job's adapter as soon as it ends. Returns {name: meta}."""
    smi_csv = out / f"nvidia-smi_{phase}.csv"
    try:
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu", "--format=csv", "-l", "2"], stdout=open(smi_csv, "w"),
                               stderr=subprocess.DEVNULL)  # fmt: skip
    except FileNotFoundError:
        smi = None
    procs: dict = {}
    t0 = time.time()
    for j in jobs:
        name = j["name"]
        jd = out / (f"smoke_{name}" if phase == "smoke" else name)
        jd.mkdir(parents=True, exist_ok=True)
        run_dir = TMP / f"halo_planner_dpo_runs/{phase}_{name}"
        env = {**os.environ, **JOB_ENV, "CUDA_VISIBLE_DEVICES": str(j["gpu"]), "MASTER_PORT": str(29500 + j["gpu"]), "HALO_DATA_ROOT": str(WORK / f"j_{name}"),
               "TMPDIR": str(WORK / f"j_{name}" / "tmp"), "HF_DATASETS_CACHE": str(WORK / f"j_{name}" / "hfds")}  # fmt: skip
        for k in ("TMPDIR", "HF_DATASETS_CACHE"):
            pathlib.Path(env[k]).mkdir(parents=True, exist_ok=True)
        cmd = [os.environ.get("TRAIN_HALO_BIN", "halo"), "launch", "dpo", recipes[name], "-n", "1", "--report_to=none", f"--output_dir={run_dir}", *OVERRIDES]
        if j["variant"] != "full":
            cmd.append(f"--max_steps={FULL_STEPS}")
        if j["seed"] is not None:
            cmd.append(f"--seed={j['seed']}")
        if phase == "smoke":
            cmd = [c for c in cmd if not c.startswith("--max_steps=")] + ["--max_steps=%d" % smoke_steps, "--eval_strategy=no", "--save_steps=%d" % smoke_steps]
        print(f"[{phase}] {name} gpu {j['gpu']}: {' '.join(cmd)}", flush=True)
        logf = open(jd / "train.log", "w")
        procs[name] = (subprocess.Popen(cmd, cwd=HALO_CWD, stdout=logf, stderr=subprocess.STDOUT, env=env), jd, run_dir, cmd, logf)
    metas: dict = {}
    last_report = time.time()
    while len(metas) < len(procs):
        if time.time() - last_report > 300:  # progress line of each job into the job's stdout (the status upload shows its tail)
            last_report = time.time()
            for name, (p, jd, *_rest) in procs.items():
                tail = (jd / "train.log").read_text(errors="replace")[-600:].replace("\r", "\n").strip().splitlines()
                print(f"[{phase}] {name} {int(time.time() - t0)} s: {tail[-1][:160] if tail else ''}", flush=True)
        for name, (p, jd, run_dir, cmd, logf) in procs.items():
            if name in metas or p.poll() is None:
                continue
            logf.close()
            meta: dict = {"job": name, "phase": phase, "variant": next(j["variant"] for j in jobs if j["name"] == name), "returncode": p.returncode,
                          "seconds": round(time.time() - t0), "command": cmd, "adapter": None}  # fmt: skip
            ckpt = g.find_adapter(run_dir)
            if p.returncode == 0 and ckpt is not None:
                dest = jd / "adapter"
                dest.mkdir(exist_ok=True)
                for f in sorted(ckpt.iterdir()):
                    if f.is_file() and f.name not in ("scheduler.pt", "optimizer.pt", "rng_state.pth"):
                        shutil.copyfile(f, dest / f.name)
                meta.update(adapter=ckpt.name, files=sorted(x.name for x in dest.iterdir()))
            rows = g.log_metrics(jd / "train.log")
            (jd / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            meta["dpo"] = g.dpo_summary(rows)
            meta["oom"] = "out of memory" in (jd / "train.log").read_text(errors="replace").lower()
            metas[name] = meta
            print(f"[{phase}] {name} finished: rc {p.returncode} after {meta['seconds']} s", flush=True)
        time.sleep(5)
    if smi is not None:
        smi.terminate()
    peaks = peaks_by_gpu(smi_csv)
    for j in jobs:
        metas[j["name"]]["peak_gpu_mib"] = peaks.get(j["gpu"])
        (out / (f"smoke_{j['name']}" if phase == "smoke" else j["name"]) / "train_meta.json").write_text(json.dumps(metas[j["name"]], indent=1))
    return metas


def job_train(a: argparse.Namespace) -> None:
    import hf_train_glimmer as g  # stdlib only; the same log parsing as the original run's summary.json

    fork = pathlib.Path.cwd()
    out = OUTPUTS / "judged" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    inputs = OUTPUTS / "train_inputs"
    os.environ.update(JOB_ENV)
    env = {**os.environ}
    for line in ("nvidia-smi -L", "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", "python3 --version", "halo --version", "ls /workspace | head -30"):
        subprocess.run(line, shell=True, check=False)
    info = json.loads((inputs / "variants.json").read_text())
    jobs = parse_jobs(a.jobs)
    for j in jobs:
        if sha256(inputs / j["variant"] / "dpo_train.jsonl") != info["variants"][j["variant"]]["sha256"]:
            raise SystemExit(f"{j['variant']}/dpo_train.jsonl changed on the way to the instance")
    if sha256(inputs / "dpo_dev.jsonl") != info["dev_sha256"]:
        raise SystemExit("dpo_dev.jsonl changed on the way to the instance")
    shutil.copyfile(inputs / "variants.json", out / "variants.json")

    recipes = {}
    for j in jobs:
        recipes[j["name"]], data = render_recipe(j)
        prepare_data(j, inputs, data, env)
    shutil.copyfile(fork / RECIPE, out / "recipe.yaml")
    # one download of the model for all jobs, so they do not race on the cache; the revision is recorded
    snap = subprocess.run(["python3", "-c", f"from huggingface_hub import snapshot_download as s; print(s('{MODEL}'))"], capture_output=True, text=True, env=env)
    print("model snapshot:", snap.stdout.strip(), snap.stderr[-300:], flush=True)
    summary: dict = {"tag": a.tag, "commit": a.commit, "jobs": jobs, "model_snapshot": snap.stdout.strip().rsplit("/", 1)[-1], "overrides": OVERRIDES}

    ok = True
    if a.smoke_steps > 0:
        smoke = run_phase(jobs, "smoke", out, recipes, a.smoke_steps, g)
        summary["smoke"] = {n: {k: m[k] for k in ("returncode", "seconds", "peak_gpu_mib", "oom", "adapter")} for n, m in smoke.items()}
        ok = all(m["returncode"] == 0 and m["adapter"] for m in smoke.values())
        (out / "smoke_meta.json").write_text(json.dumps(summary["smoke"], indent=1))
        print("SMOKE:", json.dumps(summary["smoke"]), flush=True)
    if ok:
        real = run_phase(jobs, "real", out, recipes, 0, g)
        summary["real"] = {n: {k: m[k] for k in ("returncode", "seconds", "peak_gpu_mib", "oom", "adapter")} for n, m in real.items()}
        ok = all(m["returncode"] == 0 and m["adapter"] for m in real.values())
    else:
        print("the smoke failed: the real runs are not started", flush=True)
    (out / "job_meta.json").write_text(json.dumps(summary, indent=1))
    print("RESULT:", json.dumps(summary), flush=True)
    sys.exit(0 if ok else 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="describe the variants (no AWS)")
    d.add_argument("--data-dir", default="", help="a folder with the published dpo_train.jsonl, dpo_dev.jsonl and dpo_train.meta.jsonl (default: data/inject_pairs/q12b, else the Hub)")
    d.add_argument("--out", default="", help="keep the files here")
    r = sub.add_parser("run", help="build the variants, pack the code, upload both, start one instance")
    r.add_argument("--data-dir", default="")
    r.add_argument("--tag", required=True)
    r.add_argument("--jobs", required=True, help="NAME=variant[@seed],... one per GPU, e.g. A=full,B=agentic,C=generic,A2=full@43")
    r.add_argument("--smoke-steps", type=int, default=4, help="updates of the smoke that runs first (0 = none)")
    r.add_argument("--commit", default="HEAD")
    r.add_argument("--instance-type", default="g6e.12xlarge", choices=sorted(A.PRICE))
    r.add_argument("--halo-image", default="hopper", choices=sorted(HALO_IMAGES))
    r.add_argument("--volume-gb", type=int, default=300)
    r.add_argument("--expected-hours", type=float, default=3.5)
    r.add_argument("--max-hours", type=float, default=6.0, help="hard shutdown guard on the instance (at most 12)")
    r.add_argument("--retry-minutes", type=float, default=0.0, help="no EC2 capacity: try the three zones again for this long")
    r.add_argument("--wait-quota-minutes", type=float, default=0.0, help="the spot vCPU limit is full: try again every 3 minutes for this long")
    r.add_argument("--force", action="store_true")
    r.add_argument("--spot", action="store_true")
    f = sub.add_parser("fetch")
    f.add_argument("--tag", required=True)
    f.add_argument("--dest", default="")
    j = sub.add_parser("_job")
    j.add_argument("--tag", required=True)
    j.add_argument("--jobs", required=True)
    j.add_argument("--smoke-steps", type=int, default=0)
    j.add_argument("--commit", default="")
    a = p.parse_args()
    {"data": cmd_data, "run": cmd_run, "fetch": cmd_fetch, "_job": job_train}[a.cmd](a)


if __name__ == "__main__":
    main()
