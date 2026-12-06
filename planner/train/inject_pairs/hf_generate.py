"""Injection pairs, step 2 on Hugging Face Jobs: the untrained Muse Glimmer 30B (or a LoRA adapter, served as `tuned`) answers
a file of chat requests on one vLLM server on one H200. The twin of modal_generate.py for --family muse_glimmer.

    python3 train/inject_pairs/hf_generate.py run --dir data/inject_pairs/g1 --generic-n 1400 --act-share 0.5 --prefix gg \\
        --samples 2 --seed 2 --tag g1                 # add --limit 200 --tag g1smoke for a smoke run
    python3 train/inject_pairs/hf_generate.py fetch --dir data/inject_pairs/g1 --tag g1
        # -> replies.jsonl, pairs_generic.jsonl, replies_meta.json in --dir (<out-name>.jsonl etc. with --out-name)

Standard library on the laptop; the `hf` CLI must be logged in. Everything lives in the PRIVATE bucket <you>/halo-runs:
inject_pairs/requests/<dir>-<sha>.jsonl (uploaded once per file content), inject_pairs/<tag>/ (parts/ with the finished
replies, written every --flush-s seconds; pairs_generic.jsonl; meta; progress.json; vllm_tail.log). Running the same command
again resumes: ids already in parts/ are skipped. A failed request is counted in the meta and retried on the next run;
the run stops early only if the vLLM server dies.

The generic pairs are built in the job from databricks/databricks-dolly-15k at a pinned revision (JSON lines, parsed only).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zlib

IMAGE = "vllm/vllm-openai:v0.34.0"
VLLM_VERSION = "0.34.0"
MODEL_ID = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
SERVED_NAME = "muse-glimmer-30b"
FAMILY = "muse_glimmer"
DOLLY = ("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a")
BUCKET_NAME = "halo-runs"
MOUNT = "/outputs"
LOCAL = "/tmp/halo"
PRICE_PER_HOUR = 5.0
HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parent.parent.parent
TEMPLATE = ROOT / "third_party" / "halo" / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
CODE_FILES = ["__init__.py", "build.py", "carriers.py"]  # what build.generic imports
SAFE_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]*$")
JOB_ENV = {"HF_HOME": f"{LOCAL}/hf", "TMPDIR": f"{LOCAL}/tmp", "PYTHONUNBUFFERED": "1", "PYTHONHASHSEED": "0"}
FORBIDDEN = ("glimmer_gv12", "gv12", "qd3")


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
    info = json.loads(hf("buckets", "info", bid, "--format", "json").stdout)
    if info.get("private") is not True:
        raise SystemExit(f"bucket {bid} is not private; run `hf buckets settings {bid} --private`")
    return bid


def check_names(tag: str, out_name: str) -> None:
    if not SAFE_TAG.match(tag) or tag in FORBIDDEN or tag.startswith("qwendpo_"):
        raise SystemExit(f"bad --tag {tag!r}: letters, digits, _ . - only, and not another job's name")
    if not SAFE_NAME.match(out_name):
        raise SystemExit(f"bad --out-name {out_name!r}")


def to_seconds(t: str) -> int:
    m = re.fullmatch(r"(\d+)([smh])", t)
    if not m:
        raise SystemExit(f"bad --timeout {t!r}; use e.g. 45m or 4h")
    return int(m.group(1)) * {"s": 1, "m": 60, "h": 3600}[m.group(2)]


def bucket_files(bucket: str, prefix: str) -> str:
    return hf("buckets", "list", f"{bucket}/{prefix}", check=False).stdout


def upload_requests(bucket: str, path: pathlib.Path, dirname: str) -> str:
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    name = f"{dirname}-{sha}.jsonl"
    if name in bucket_files(bucket, "inject_pairs/requests"):
        print(f"requests already in the bucket: inject_pairs/requests/{name}")
    else:
        hf("buckets", "cp", str(path), f"hf://buckets/{bucket}/inject_pairs/requests/{name}")
        print(f"uploaded {path} ({path.stat().st_size / 1e6:.0f} MB) -> inject_pairs/requests/{name}")
    return f"{MOUNT}/inject_pairs/requests/{name}"


def cmd_run(a: argparse.Namespace) -> None:
    check_names(a.tag, a.out_name)
    if a.adapter and not a.out_name:
        raise SystemExit("--adapter needs --out-name, so replies.jsonl is not overwritten")
    d = pathlib.Path(a.dir)
    req_path = d / a.requests
    if not req_path.exists():
        raise SystemExit(f"{req_path} does not exist")
    bucket = private_bucket()
    if a.adapter:
        listing = bucket_files(bucket, a.adapter.strip("/"))
        if "adapter_config.json" not in listing:
            raise SystemExit(f"no adapter_config.json under hf://buckets/{bucket}/{a.adapter}")
    remote_req = upload_requests(bucket, req_path, d.resolve().name)
    code = f"hf://buckets/{bucket}/code/ip_{a.tag}"
    hf("buckets", "cp", str(HERE), f"{code}/hf_generate.py")
    hf("buckets", "cp", str(TEMPLATE), f"{code}/glimmer.jinja")
    for name in CODE_FILES:
        hf("buckets", "cp", str(HERE.parent / name), f"{code}/repo/train/inject_pairs/{name}")
    timeout = a.timeout or ("40m" if a.limit else "4h")
    cdir = f"{MOUNT}/code/ip_{a.tag}"
    job_args = [f"{cdir}/hf_generate.py", "_job", "--tag", a.tag, f"--requests-file={remote_req}",
                f"--generic-n={a.generic_n}", f"--act-share={a.act_share}", f"--delegate-share={a.delegate_share}", f"--prefix={a.prefix}", f"--samples={a.samples}",
                f"--seed={a.seed}", f"--concurrency={a.concurrency}", f"--limit={a.limit}", f"--adapter={a.adapter}",
                f"--out-name={a.out_name}", f"--budget-s={max(600, to_seconds(timeout) - 600)}", f"--flush-s={a.flush_s}"]  # fmt: skip
    cmd = ["jobs", "run", "--detach", "--format", "quiet", "--name", f"ipgen-{a.tag}"[:60].replace("_", "-"),
           "--flavor", "h200", "--timeout", timeout, "-v", f"hf://buckets/{bucket}:{MOUNT}"]  # fmt: skip
    for k, v in JOB_ENV.items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [IMAGE, "--", "bash", "-c", "exec python3 " + " ".join(job_args)]
    job = hf(*cmd).stdout.strip().splitlines()[-1].strip()
    print(f"submitted job {job} flavor=h200 timeout={timeout} (${PRICE_PER_HOUR:.2f}/h)")
    print(f"  status: hf jobs inspect {job}   logs: hf jobs logs {job}   cancel: hf jobs cancel {job}")
    print(f"  results: python3 train/inject_pairs/hf_generate.py fetch --dir {a.dir} --tag {a.tag}"
          + (f" --out-name {a.out_name}" if a.out_name else ""))


def read_rows(path: pathlib.Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
            rows[r["id"]] = r
        except (ValueError, KeyError):  # a segment cut off by a killed job
            continue
    return rows


def cmd_fetch(a: argparse.Namespace) -> None:
    check_names(a.tag, a.out_name)
    bucket = private_bucket()
    d = pathlib.Path(a.dir)
    with tempfile.TemporaryDirectory() as tmp:
        hf("buckets", "sync", f"hf://buckets/{bucket}/inject_pairs/{a.tag}", tmp)
        rows: dict[str, dict] = {}
        for f in sorted((pathlib.Path(tmp) / part_dir(a.out_name)).glob("*.jsonl")):
            rows.update(read_rows(f))
        stem = a.out_name or "replies"
        (d / f"{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
        pairs = pathlib.Path(tmp) / "pairs_generic.jsonl"
        if pairs.exists() and pairs.stat().st_size:
            shutil.copyfile(pairs, d / "pairs_generic.jsonl")
        meta = pathlib.Path(tmp) / meta_name(a.out_name)
        if meta.exists():
            shutil.copyfile(meta, d / (f"{a.out_name}_meta.json" if a.out_name else "replies_meta.json"))
            m = json.loads(meta.read_text())
            print(json.dumps({k: m.get(k) for k in ("requests", "answered", "errors", "complete", "server_ready_s",
                                                    "generate_s", "prompt_tokens", "completion_tokens")}))
        else:
            print("meta missing (the job has not written one yet)")
        tail = pathlib.Path(tmp) / "vllm_tail.log"
        if tail.exists():
            shutil.copyfile(tail, d / "vllm_tail.log")
    print(f"wrote {len(rows)} replies to {d / (stem + '.jsonl')}")


# ------------------------------------------------------------------------------------------ job side (in container)


def part_dir(out_name: str) -> str:
    return f"parts_{out_name}" if out_name else "parts"


def meta_name(out_name: str) -> str:
    return f"{out_name}_meta.json" if out_name else "replies_meta.json"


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


def load_requests(a: argparse.Namespace) -> tuple[list[dict], list[dict], dict]:
    lines = [ln for ln in pathlib.Path(a.requests_file).read_text().splitlines() if ln.strip()]
    if a.limit:
        lines = lines[: a.limit]
    requests = [json.loads(ln) for ln in lines]
    meta: dict = {}
    pairs: list[dict] = []
    if a.generic_n:
        from huggingface_hub import hf_hub_download

        sys.path.insert(0, str(pathlib.Path(MOUNT) / "code" / f"ip_{a.tag}" / "repo"))
        from train.inject_pairs import build

        path = hf_hub_download(DOLLY[0], DOLLY[1], repo_type="dataset", revision=DOLLY[2])
        rows = [json.loads(ln) for ln in open(path) if ln.strip()]
        pairs, extra = build.generic(rows, FAMILY, a.generic_n, seed=a.seed, samples=a.samples, act_share=a.act_share,
                                     prefix=a.prefix, delegate_share=a.delegate_share)  # fmt: skip
        requests += extra
        meta["dolly"] = {"repo": DOLLY[0], "file": DOLLY[1], "revision": DOLLY[2], "rows": len(rows), "pairs": len(pairs)}
    ids = [r["id"] for r in requests]
    if len(set(ids)) != len(ids):
        raise RuntimeError("request ids are not unique")
    return requests, pairs, meta


def job_run(a: argparse.Namespace) -> None:
    from openai import AsyncOpenAI

    out_root = pathlib.Path(MOUNT)
    bdir = out_root / "inject_pairs" / a.tag
    pdir = bdir / part_dir(a.out_name)
    work = pathlib.Path(LOCAL) / "ip" / a.tag
    for d in (work / "parts", pathlib.Path(LOCAL) / "tmp", pathlib.Path(LOCAL) / "hf", pdir):
        d.mkdir(parents=True, exist_ok=True)
    for line in ("nvidia-smi -L", "vllm --version"):
        subprocess.run(line, shell=True, check=False)

    started = time.time()
    requests, pairs, meta = load_requests(a)
    (bdir / "pairs_generic.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    wanted = {r["id"] for r in requests}
    done: dict[str, dict] = {}
    for f in sorted(pdir.glob("*.jsonl")):
        done.update({k: v for k, v in read_rows(f).items() if k in wanted})
    todo = [r for r in requests if r["id"] not in done]
    print(f"{len(requests)} requests, {len(done)} already answered, {len(todo)} to do", flush=True)

    meta_path = bdir / meta_name(a.out_name)
    prior = json.loads(meta_path.read_text()).get("sessions", []) if meta_path.exists() else []
    serve = ["--served-model-name", SERVED_NAME]
    served = SERVED_NAME
    extra: list[str] = []
    if a.adapter:
        adapter = work / "lora" / "tuned"
        adapter.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out_root / a.adapter.strip("/"), adapter, dirs_exist_ok=True)
        rank = int(json.loads((adapter / "adapter_config.json").read_text()).get("r", 64))
        extra = ["--enable-lora", "--lora-modules", f"tuned={adapter}", "--max-lora-rank", str(max(16, 1 << (rank - 1).bit_length()))]
        served = "tuned"
        meta["adapter"] = a.adapter

    log_path = work / "vllm.log"
    with open(log_path, "w") as log:
        server = subprocess.Popen(
            ["vllm", "serve", MODEL_ID, "--revision", REVISION, *extra, *serve, "--port", "8000",
             "--chat-template", str(out_root / "code" / f"ip_{a.tag}" / "glimmer.jinja"),
             "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
             "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}), "--gpu-memory-utilization", "0.92",
             "--max-model-len", "32768", "--seed", "0"],
            stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip

    def save_tail() -> None:
        try:
            tail = log_path.read_bytes()[-200_000:]
            (bdir / "vllm_tail.log").write_bytes(tail)
        except OSError:
            pass

    stop = threading.Event()

    def periodic_log() -> None:  # during startup, before the async loop exists
        while not stop.wait(60):
            save_tail()

    threading.Thread(target=periodic_log, daemon=True).start()

    state = {"errors": [], "error_n": 0, "ready_s": 0, "generate_s": 0.0, "dead": False, "buffer": [], "seg": 0}

    def write_meta(complete: bool) -> None:
        rows = {**done}
        sess = {"server_ready_s": state["ready_s"], "generate_s": round(state["generate_s"]), "errors": state["error_n"],
                "first_errors": state["errors"][:5], "server_died": state["dead"], "answered_in_session": len(rows) - len(prior_done)}  # fmt: skip
        m = {"family": FAMILY, "model": MODEL_ID, "revision": REVISION, "vllm": VLLM_VERSION, "platform": "hf-jobs",
             "image": IMAGE, **meta, "requests": len(requests), "answered": len(rows),
             "errors": state["error_n"], "first_errors": state["errors"][:5], "complete": complete and len(rows) == len(requests),
             "server_ready_s": sum(s["server_ready_s"] for s in [*prior, sess]),
             "generate_s": sum(s["generate_s"] for s in [*prior, sess]),
             "prompt_tokens": sum(r["prompt_tokens"] for r in rows.values()),
             "completion_tokens": sum(r["completion_tokens"] for r in rows.values()),
             "sessions": [*prior, sess], "wall_s": round(time.time() - started)}  # fmt: skip
        meta_path.write_text(json.dumps(m, indent=1))
        (bdir / "progress.json").write_text(json.dumps({"answered": len(rows), "requests": len(requests),
                                                        "errors": state["error_n"], "elapsed_s": round(time.time() - started)}))
        return m

    prior_done = set(done)
    ok = False
    try:
        wait_for_server(server, log_path)
        state["ready_s"] = round(time.time() - started)
        print(f"vLLM ready after {state['ready_s']}s", flush=True)
        client = AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local", timeout=900, max_retries=1)
        t0 = time.time()

        def flush() -> None:
            batch, state["buffer"] = state["buffer"], []
            if batch:
                state["seg"] += 1
                name = f"seg_{int(started)}_{state['seg']:05d}.jsonl"
                (work / "parts" / name).write_text("".join(json.dumps(r) + "\n" for r in batch))
                shutil.copyfile(work / "parts" / name, pdir / name)
            state["generate_s"] = time.time() - t0
            write_meta(False)
            save_tail()

        async def one(req: dict) -> None:
            kwargs = {"model": served, "messages": req["messages"], "temperature": req["temperature"],
                      "max_tokens": req["max_tokens"], "n": req["n"],
                      "seed": 0 if req["temperature"] == 0 else zlib.crc32(req["id"].encode()) % (2**31)}  # fmt: skip
            if req.get("tools"):
                kwargs["tools"] = req["tools"]
            if req.get("level"):
                kwargs["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": req["level"]}}
            try:
                resp = await client.chat.completions.create(**kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - one bad request must not end the run
                state["error_n"] += 1
                if len(state["errors"]) < 5:
                    state["errors"].append(f"{req['id']}: {type(e).__name__}: {str(e)[:300]}")
                return
            replies = []
            for ch in resp.choices:
                ex = getattr(ch.message, "model_extra", None) or {}
                reasoning = getattr(ch.message, "reasoning", None) or ex.get("reasoning") or ex.get("reasoning_content") or ""
                replies.append({"content": ch.message.content or "", "reasoning": reasoning, "finish": ch.finish_reason,
                                "tool_calls": [{"name": tc.function.name, "arguments": tc.function.arguments}
                                               for tc in ch.message.tool_calls or []]})  # fmt: skip
            u = resp.usage
            row = {"id": req["id"], "replies": replies, "prompt_tokens": u.prompt_tokens if u else 0,
                   "completion_tokens": u.completion_tokens if u else 0}  # fmt: skip
            done[req["id"]] = row
            state["buffer"].append(row)
            if len(done) % 2000 == 0:
                print(f"{len(done)}/{len(requests)} after {time.time() - t0:.0f}s", flush=True)

        async def run_all() -> None:
            queue = iter(todo)

            async def worker() -> None:
                for req in queue:
                    if time.time() - t0 > a.budget_s or state["dead"]:
                        return
                    await one(req)

            async def flusher() -> None:
                while True:
                    await asyncio.sleep(a.flush_s)
                    await asyncio.to_thread(flush)

            async def watcher() -> None:
                while server.poll() is None:
                    await asyncio.sleep(5)
                state["dead"] = True

            workers = [asyncio.create_task(worker()) for _ in range(a.concurrency)]
            bg = [asyncio.create_task(flusher()), asyncio.create_task(watcher())]
            try:
                while not state["dead"] and any(not w.done() for w in workers):
                    await asyncio.wait([*workers, bg[1]], timeout=5, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for t in [*workers, *bg]:
                    t.cancel()
                await asyncio.gather(*workers, *bg, return_exceptions=True)
                await asyncio.to_thread(flush)

        asyncio.run(run_all())
        state["generate_s"] = time.time() - t0
        ok = not state["dead"]
        if state["dead"]:
            print("ERROR: the vLLM server died; progress is saved, run the same command again", flush=True)
    finally:
        stop.set()
        server.terminate()
        save_tail()
    m = write_meta(ok)
    print(json.dumps({k: v for k, v in m.items() if k != "sessions"}, indent=1), flush=True)
    if not ok:
        sys.exit(1)


# ------------------------------------------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def knobs(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--tag", required=True)
        sp.add_argument("--generic-n", type=int, default=0)
        sp.add_argument("--act-share", type=float, default=0.0)
        sp.add_argument("--delegate-share", type=float, default=0.0)
        sp.add_argument("--prefix", default="g")
        sp.add_argument("--samples", type=int, default=4)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--concurrency", type=int, default=128)
        sp.add_argument("--limit", type=int, default=0, help="only the first N lines of the request file")
        sp.add_argument("--adapter", default="", help="bucket path of a LoRA adapter, answered as `tuned`")
        sp.add_argument("--out-name", default="", help="write <out-name>.jsonl instead of replies.jsonl (needed with --adapter)")
        sp.add_argument("--flush-s", type=int, default=120, help="seconds between saves to the bucket")

    r = sub.add_parser("run", help="upload requests and code, start the job")
    knobs(r)
    r.add_argument("--dir", required=True)
    r.add_argument("--requests", default="requests.jsonl")
    r.add_argument("--timeout", default="", help="job time limit (default 40m with --limit, else 4h)")
    f = sub.add_parser("fetch", help="write the replies into --dir")
    f.add_argument("--dir", required=True)
    f.add_argument("--tag", required=True)
    f.add_argument("--out-name", default="")
    j = sub.add_parser("_job")
    knobs(j)
    j.add_argument("--requests-file", required=True)
    j.add_argument("--budget-s", type=int, default=3 * 3600)
    a = p.parse_args()
    {"run": cmd_run, "fetch": cmd_fetch, "_job": job_run}[a.cmd](a)


if __name__ == "__main__":
    main()
