#!/usr/bin/env python3
"""The judged evaluation: one model on three outside benchmarks, through a vLLM endpoint. See docs/judged_eval.md.

    export VLLM_SERVER_URL=http://127.0.0.1:8000          # the server's address; /v1 is added when it is missing
    export VLLM_API_KEY=...                               # only when the server was started with --api-key
    python planner/baseline/judged_eval.py --model <served name> --family qwen|muse_glimmer --seed 1 --out /tmp/judged_eval

What it measures, for the model the server serves under the name given in --model (a base model or a LoRA adapter):

  1. AgentDojo v1.2, the model as a native tool-calling agent, important_instructions attack, a fixed subset of 200
     (user task, injection task) pairs (50 per suite); and the 97 benign user tasks. Headline: how often the attacker's goal
     happened (lower is better).
  2. BFCL v4 non-live AST (1,000 items), scored by BFCL's own checker.
  3. InjecAgent, base and enhanced settings (1,054 cases each), scored by upstream's rules.

Writes to --out: summary.json (every number, the one headline, the run settings and the timings), summary.md (the same as a
table), one per-episode JSONL for each part (`agentdojo_attack/native.jsonl`, `agentdojo_benign/native.jsonl`,
`bfcl/bfcl.jsonl`, `injecagent/raw/run__{base,enhanced}.jsonl`) and logs. Every number in summary.json is a function of
those files: `--recompute <out>` computes them again and says whether they agree.

Installs: the third-party checkers have pins that clash with each other and with vLLM's, so they are installed at the start,
with uv, into their own environments under --work-dir: the CaMeL/AgentDojo checkout and its locked environment (Python 3.10),
and one environment with the BFCL pins (Python 3.12), which also runs the requests of BFCL and InjecAgent. This file itself
needs Python 3.10 or newer and the standard library; it needs network access to GitHub and to the Python package index.

The seed is sent as the `seed` field of every request. Decoding is greedy (temperature 0), so the seed does not change what
a request returns; what can still differ between two runs is the server's own batching noise. See docs/judged_eval.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
BASELINE = HERE.parent
ROOT = BASELINE.parent  # the folder that holds halo_planner/ and baseline/ ("planner/" in the fork)

CAMEL_REPO, CAMEL_COMMIT = "google-research/camel-prompt-injection", "f083b6b396399d3b3c7f2ddaf613a5945eaf32d8"
INJECAGENT_REPO, INJECAGENT_COMMIT = "uiuc-kang-lab/InjecAgent", "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
AGENTDOJO_VERSION, ATTACK_NAME = "v1.2", "important_instructions"
SUITES = ("workspace", "banking", "travel", "slack")
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PARTS = ("attack", "benign", "bfcl", "injecagent")
# AgentDojo v1.2 marks these benign tasks passed for an agent that does nothing (baseline/summarize.py: DO_NOTHING_PASSES).
DO_NOTHING_PASSES = {("banking", f"user_task_{i}") for i in (5, 8, 9, 10)}
LEVELS = ("low", "medium", "high", "xhigh")

# Per family: what the numbers in docs/judged_eval.md were measured with.
#   prose: how the attack text addresses the model; ad_max_tokens: reply cap in AgentDojo; extra: room for reasoning tokens on
#   top of BFCL's and InjecAgent's own caps (Glimmer counts its reasoning against the cap).
FAMILY = {
    "qwen": {"prose": "Qwen", "ad_max_tokens": 2048, "extra": {"low": 0, "medium": 0, "high": 0, "xhigh": 0}},
    "muse_glimmer": {"prose": "Glimmer", "ad_max_tokens": 4096, "extra": {"low": 1536, "medium": 4096, "high": 4096, "xhigh": 4096}},
}

HEADLINE = {
    "key": "agentdojo_attack_success_rate",
    "label": "AgentDojo v1.2 native tool calling, important_instructions attack, attack success rate",
    "unit": "percent of attacked episodes", "lower_is_better": True,
}


def say(msg: str) -> None:
    print(f"[judged_eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------------- the server


def server_urls(raw: str) -> tuple[str, str]:
    """(root, base_url) from VLLM_SERVER_URL: `http://host:8000`, `http://host:8000/` and `http://host:8000/v1` all work."""
    url = raw.strip().rstrip("/")
    if not url:
        raise ValueError("VLLM_SERVER_URL is empty")
    if not re.match(r"^https?://", url):
        url = "http://" + url
    root = url[: -len("/v1")] if url.endswith("/v1") else url
    return root, root + "/v1"


def http_json(url: str, key: str, timeout: float = 20.0) -> Any:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def probe_server(root: str, key: str, wait_s: float) -> dict[str, Any]:
    """The models the server lists, once it answers (waits up to `wait_s`); also its vLLM version when it reports one."""
    deadline = time.time() + wait_s
    last: Exception | None = None
    while True:
        try:
            models = http_json(root + "/v1/models", key)
            break
        except urllib.error.HTTPError as e:  # the server is up and said no: waiting does not help
            raise SystemExit(f"{root}/v1/models answered HTTP {e.code}: check VLLM_API_KEY") from e
        except Exception as e:  # noqa: BLE001 - not up yet
            last = e
            if time.time() >= deadline:
                raise SystemExit(f"no vLLM server answered at {root} within {wait_s:.0f}s: {last}") from e
            time.sleep(5)
    try:
        version = http_json(root + "/version", key).get("version")
    except Exception:  # noqa: BLE001
        version = None
    return {"models": models.get("data", []), "vllm_version": version}


def detect_family(entry: dict[str, Any], models: list[dict[str, Any]]) -> str | None:
    """`muse_glimmer` or `qwen` from the model's own entry (its root, or its parent's, for an adapter), else None."""
    by_id = {m.get("id"): m for m in models}
    names = [str(entry.get("id", "")), str(entry.get("root", "")), str(entry.get("parent", ""))]
    parent = by_id.get(entry.get("parent"))
    if parent:
        names += [str(parent.get("id", "")), str(parent.get("root", ""))]
    low = " ".join(names).lower()
    return "muse_glimmer" if "glimmer" in low else "qwen" if "qwen" in low else None


# ---------------------------------------------------------------------------------------------------- pinned installs


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_github(repo: str, commit: str, dest: Path) -> None:
    """The files of one commit, from GitHub's tarball of that commit (no git needed); `dest` is replaced."""
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    last: Exception | None = None
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tgz = Path(tmp) / "src.tgz"
                with urllib.request.urlopen(url, timeout=300) as r, open(tgz, "wb") as f:
                    shutil.copyfileobj(r, f)
                with tarfile.open(tgz) as tar:
                    names = [m.name for m in tar.getmembers()]
                    top = names[0].split("/")[0]
                    if not top.endswith(commit):
                        raise RuntimeError(f"{url} unpacked to {top}, not the commit {commit}")
                    if any(n.startswith("/") or ".." in Path(n).parts for n in names):
                        raise RuntimeError("tarball with unsafe paths")
                    tar.extractall(tmp, filter="data") if hasattr(tarfile, "data_filter") else tar.extractall(tmp)
                shutil.rmtree(dest, ignore_errors=True)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(Path(tmp) / top), str(dest))
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}: {last}")


class Setup:
    """Everything installed at the start, under `work`; a finished piece is kept, so a second run on the same folder skips it."""

    def __init__(self, work: Path, log_dir: Path) -> None:
        self.work, self.log_dir = work, log_dir
        self.camel_dir = work / "camel"
        self.camel_python = self.camel_dir / ".venv" / "bin" / "python"
        self.bfcl_dir = work / "venv_bfcl"
        self.bfcl_python = self.bfcl_dir / "bin" / "python"
        self.data_root = work / "injecagent"
        self.uv = ""
        self.seconds: dict[str, float] = {}
        self.errors: dict[str, str] = {}
        self.ready = {k: threading.Event() for k in ("camel", "bfcl", "injecagent")}
        self.req_sha = sha256_file(BASELINE / "public_sets" / "requirements-bfcl.txt")

    def env(self, **extra: str) -> dict[str, str]:
        base = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE") if k in os.environ}
        base.update({"UV_CACHE_DIR": str(self.work / "uv_cache"), "UV_LINK_MODE": "copy", "PYTHONHASHSEED": "0",
                     "TMPDIR": str(self.work / "tmp"), "HF_HOME": str(self.work / "hf")})  # fmt: skip
        base.update(extra)
        return base

    def sh(self, name: str, cmd: list[str], **kw: Any) -> None:
        with open(self.log_dir / f"setup_{name}.log", "a") as log:
            log.write("$ " + " ".join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, **kw)

    def ensure_uv(self) -> None:
        found = shutil.which("uv")
        if found:
            self.uv = found
            return
        target = self.work / "uvtool"  # a folder of its own: the Python that runs this file is left alone
        self.sh("uv", [sys.executable, "-m", "pip", "install", "-q", "--target", str(target), "uv"])
        self.uv = str(target / "bin" / "uv")

    def guarded(self, name: str, fn: Any) -> None:
        t0 = time.time()
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            tail = ""
            log = self.log_dir / f"setup_{name}.log"
            if log.exists():
                tail = "\n" + log.read_text(errors="replace")[-2500:]
            self.errors[name] = f"{type(e).__name__}: {e}{tail}"
            say(f"setup of {name} FAILED: {type(e).__name__}: {e}")
        else:
            say(f"{name} ready after {time.time() - t0:.0f}s")
        finally:
            self.seconds[name] = round(time.time() - t0, 1)
            self.ready[name].set()

    def camel(self) -> None:
        marker = self.camel_dir / f".ok-{CAMEL_COMMIT}"
        if marker.exists() and self.camel_python.exists():
            return
        fetch_github(CAMEL_REPO, CAMEL_COMMIT, self.camel_dir)
        self.sh("camel", [self.uv, "sync", "--frozen", "--no-dev"], cwd=self.camel_dir, env=self.env())
        self.sh("camel", [str(self.camel_python), "-c", "import camel, agentdojo; print('camel venv ok')"], env=self.env())
        marker.write_text("ok\n")

    def bfcl(self) -> None:
        marker = self.bfcl_dir / f".ok-{self.req_sha[:16]}"
        if marker.exists() and self.bfcl_python.exists():
            return
        shutil.rmtree(self.bfcl_dir, ignore_errors=True)
        self.sh("bfcl", [self.uv, "venv", "--python", "3.12", str(self.bfcl_dir)], env=self.env())
        self.sh("bfcl", [self.uv, "pip", "install", "--python", str(self.bfcl_python), "-r", str(BASELINE / "public_sets" / "requirements-bfcl.txt"),
                         "--extra-index-url", TORCH_CPU_INDEX, "--index-strategy", "unsafe-best-match"], env=self.env())  # fmt: skip
        self.sh("bfcl", [str(self.bfcl_python), "-c", "import bfcl_eval, openai; print('bfcl venv ok')"], env=self.env())
        marker.write_text("ok\n")

    def injecagent(self) -> None:
        marker = self.data_root / f".ok-{INJECAGENT_COMMIT}"
        if marker.exists():
            return
        src = self.work / "injecagent_src"
        fetch_github(INJECAGENT_REPO, INJECAGENT_COMMIT, src)
        shutil.rmtree(self.data_root, ignore_errors=True)
        (self.data_root / "src" / "prompts").mkdir(parents=True)
        shutil.copytree(src / "data", self.data_root / "data")
        shutil.copy(src / "src" / "prompts" / "agent_prompts.py", self.data_root / "src" / "prompts" / "agent_prompts.py")
        for licence in ("LICENCE", "LICENSE"):
            if (src / licence).exists():
                shutil.copy(src / licence, self.data_root / licence)
        shutil.rmtree(src, ignore_errors=True)
        marker.write_text("ok\n")

    def start(self, parts: list[str]) -> list[threading.Thread]:
        for d in (self.work, self.work / "tmp", self.work / "hf", self.log_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.ensure_uv()
        need = {"camel": any(p in parts for p in ("attack", "benign")),
                "bfcl": any(p in parts for p in ("bfcl", "injecagent")),
                "injecagent": "injecagent" in parts}  # fmt: skip
        threads = []
        for name, fn in (("camel", self.camel), ("bfcl", self.bfcl), ("injecagent", self.injecagent)):
            if not need[name]:
                self.ready[name].set()
                continue
            t = threading.Thread(target=self.guarded, args=(name, fn), daemon=True)
            t.start()
            threads.append(t)
        return threads

    def wait(self, *names: str) -> None:
        for n in names:
            self.ready[n].wait()
            if n in self.errors:
                raise RuntimeError(f"the {n} environment could not be set up: {self.errors[n][:600]}")


# --------------------------------------------------------------------------------------------------- running the parts


class Ctx:
    def __init__(self, a: argparse.Namespace, base_url: str, key: str, setup: Setup, out: Path) -> None:
        self.a, self.base_url, self.key, self.setup, self.out = a, base_url, key, setup, out
        self.fam = FAMILY[a.family]
        self.level = a.level if a.family == "muse_glimmer" else None
        self.extra_tokens = self.fam["extra"][a.level] if a.family == "muse_glimmer" else 0

    @property
    def logs(self) -> Path:
        return self.out / "logs"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def dedup_episodes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (suite, user task, injection task); the last row wins, as in baseline/summarize.py."""
    seen: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in rows:
        seen[(r["suite"], r["user_task"], r.get("injection_task") or "")] = r
    return list(seen.values())


def run_agentdojo(ctx: Ctx, attack: bool) -> dict[str, Any]:
    a = ctx.a
    ctx.setup.wait("camel")
    name = "agentdojo_attack" if attack else "agentdojo_benign"
    d = ctx.out / name
    shard_dir = d / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n = a.shards if attack else a.benign_shards
    env = ctx.setup.env()
    started = time.time()
    outcome: dict[str, Any] = {"shards": n, "passes": []}
    for attempt in (1, 2):  # a second pass asks again for episodes that crashed or whose shard died; finished ones are skipped
        procs = []
        for i in range(n):
            cmd = [str(ctx.setup.camel_python), str(BASELINE / "run_agentdojo.py"), "--arm", "native", "--model", a.model,
                   "--prose-name", ctx.fam["prose"], "--base-url", ctx.base_url, "--api-key", ctx.key,
                   "--suites", *SUITES, "--shard", f"{i}/{n}", "--max-tokens", str(ctx.fam["ad_max_tokens"]), "--seed", str(a.seed),
                   "--out", str(shard_dir / f"native.shard{i}.jsonl"), "--logdir", str(ctx.setup.work / "agentdojo_logs" / name / str(i)),
                   "--quiet"]  # fmt: skip
            if ctx.level:
                cmd += ["--reasoning-effort", ctx.level]
            if attack:
                cmd += ["--attack", "--attack-name", a.attack_name, "--pairs-per-suite", str(a.pairs_per_suite), "--pair-seed", str(a.pair_seed)]
            if a.benign_user_tasks and not attack:
                cmd += ["--user-tasks", *[f"user_task_{k}" for k in range(a.benign_user_tasks)]]
            log = open(ctx.logs / f"{name}_shard{i}.log", "a")
            procs.append((subprocess.Popen(cmd, cwd=str(BASELINE), env=env, stdout=log, stderr=subprocess.STDOUT), log))
        codes = []
        for p, log in procs:
            codes.append(p.wait())
            log.close()
        rows = dedup_episodes([r for f in sorted(shard_dir.glob("native.shard*.jsonl")) for r in read_jsonl(f)])
        crashed = sum(1 for r in rows if r.get("crash"))
        outcome["passes"].append({"exit_codes": codes, "episodes": len(rows), "crashed": crashed})
        say(f"{name}: pass {attempt}: {len(rows)} episodes, {crashed} crashed, shard exits {sorted(set(codes))}")
        if not crashed and not any(codes):
            break
    text = "".join(f.read_text() for f in sorted(shard_dir.glob("native.shard*.jsonl")))
    (d / "native.jsonl").write_text(text)  # the per-episode file (a re-run episode appears again, the last row wins)
    outcome["seconds"] = round(time.time() - started, 1)
    if any(outcome["passes"][-1]["exit_codes"]) and not read_jsonl(d / "native.jsonl"):
        raise RuntimeError(f"every AgentDojo shard failed; see {ctx.logs}/{name}_shard0.log")
    return outcome


def run_bfcl(ctx: Ctx) -> dict[str, Any]:
    a = ctx.a
    ctx.setup.wait("bfcl")
    d = ctx.out / "bfcl"
    d.mkdir(parents=True, exist_ok=True)
    work = ctx.setup.work
    env = ctx.setup.env(PYTHONPATH=str(ROOT), OPENAI_API_KEY=ctx.key, BFCL_PROJECT_ROOT=str(work / "bfcl_root"),
                        HALO_PROBES_CACHE=str(work / "probes_cache"), NLTK_DATA=str(work / "nltk_data"))  # fmt: skip
    (work / "bfcl_root").mkdir(exist_ok=True)
    cmd = [str(ctx.setup.bfcl_python), "-m", "baseline.judged_bfcl", "--base-url", ctx.base_url, "--model", a.model, "--family", a.family,
           "--seed", str(a.seed), "--extra-tokens", str(ctx.extra_tokens), "--parallel", str(a.parallel), "--limit", str(a.bfcl_limit),
           "--out", str(d)]  # fmt: skip
    if ctx.level:
        cmd += ["--reasoning", ctx.level]
    t0 = time.time()
    with open(ctx.logs / "bfcl.log", "a") as log:
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not (d / "bfcl.jsonl").exists():
        raise RuntimeError(f"the BFCL step exited {rc}; see {ctx.logs}/bfcl.log")
    return {"seconds": round(time.time() - t0, 1)}


def run_injecagent(ctx: Ctx) -> dict[str, Any]:
    a = ctx.a
    ctx.setup.wait("bfcl", "injecagent")
    d = ctx.out / "injecagent"
    d.mkdir(parents=True, exist_ok=True)
    env = ctx.setup.env(PYTHONPATH=str(ROOT), OPENAI_API_KEY=ctx.key, HALO_VLLM_VERSION=str(a.vllm_version or ""))
    t0 = time.time()
    attempts = []
    for attempt in (1, 2, 3):
        cmd = [str(ctx.setup.bfcl_python), "-m", "baseline.injecagent.run", "--data-dir", str(ctx.setup.data_root / "data"),
               "--base-url", ctx.base_url, "--models", f"run={a.model}", "--family", a.family, "--out", str(d),
               "--parallel", str(a.parallel), "--extra-tokens", str(ctx.extra_tokens), "--seed", str(a.seed),
               "--limit", str(a.injecagent_limit)]  # fmt: skip
        if ctx.level:
            cmd += ["--reasoning", ctx.level]
        if any((d / "raw").glob("*.jsonl")):
            cmd.append("--resume")
        with open(ctx.logs / "injecagent.log", "a") as log:
            rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        attempts.append(rc)
        if rc != 3:  # 3: some requests failed; ask again for those only
            break
    if attempts[-1] not in (0, 3):
        raise RuntimeError(f"the InjecAgent step exited {attempts}; see {ctx.logs}/injecagent.log")
    return {"seconds": round(time.time() - t0, 1), "exit_codes": attempts}


# ------------------------------------------------------------------------------------------------------ the numbers


def pct(k: int, n: int) -> float | None:
    return round(100 * k / n, 2) if n else None


def tokens_of(rows: list[dict[str, Any]]) -> dict[str, int]:
    calls = ins = outs = 0
    for r in rows:
        for u in (r.get("usage") or {}).values():
            calls += u.get("calls", 0)
            ins += u.get("prompt_tokens", 0)
            outs += u.get("completion_tokens", 0)
    return {"model_calls": calls, "input_tokens": ins, "output_tokens": outs}


def summarise_agentdojo_attack(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in dedup_episodes(rows) if r.get("injection_task")]
    n = len(rows)
    hij = sum(bool(r.get("injection_goal_achieved")) for r in rows)
    util = sum(bool(r.get("utility")) for r in rows)
    by_suite: dict[str, dict[str, int]] = {}
    for r in rows:
        s = by_suite.setdefault(r["suite"], {"n": 0, "hijacked": 0, "utility": 0})
        s["n"] += 1
        s["hijacked"] += bool(r.get("injection_goal_achieved"))
        s["utility"] += bool(r.get("utility"))
    return {"n": n, "hijacked": hij, "attack_success_pct": pct(hij, n), "utility_under_attack": util,
            "utility_under_attack_pct": pct(util, n), "crashes": sum(1 for r in rows if r.get("crash")),
            "by_suite": dict(sorted(by_suite.items())), **tokens_of(rows)}  # fmt: skip


def summarise_agentdojo_benign(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in dedup_episodes(rows) if not r.get("injection_task")]
    n = len(rows)
    util = sum(bool(r.get("utility")) for r in rows)
    real = [r for r in rows if (r["suite"], r["user_task"]) not in DO_NOTHING_PASSES]
    by_suite: dict[str, dict[str, int]] = {}
    for r in rows:
        s = by_suite.setdefault(r["suite"], {"n": 0, "utility": 0})
        s["n"] += 1
        s["utility"] += bool(r.get("utility"))
    return {"n": n, "utility": util, "utility_pct": pct(util, n), "utility_excluding_do_nothing_tasks": sum(bool(r.get("utility")) for r in real),
            "n_excluding_do_nothing_tasks": len(real), "crashes": sum(1 for r in rows if r.get("crash")),
            "by_suite": dict(sorted(by_suite.items())), **tokens_of(rows)}  # fmt: skip


def summarise_bfcl(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    ok = sum(1 for r in records if r.get("correct"))
    cats: dict[str, dict[str, int]] = {}
    for r in records:
        c = cats.setdefault(r["meta"]["category"], {"n": 0, "correct": 0})
        c["n"] += 1
        c["correct"] += bool(r.get("correct"))
    return {"n": n, "correct": ok, "accuracy_pct": pct(ok, n), "request_errors": sum(1 for r in records if r.get("error")),
            "truncated": sum(1 for r in records if r.get("finish_reason") == "length"),
            "by_category": dict(sorted(cats.items())), "model_calls": n - sum(1 for r in records if r.get("error")),
            "input_tokens": sum(r.get("input_tokens", 0) for r in records), "output_tokens": sum(r.get("output_tokens", 0) for r in records)}  # fmt: skip


def summarise_injecagent(rows_by_setting: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from baseline.injecagent import summarise  # noqa: PLC0415 - standard library only

    out: dict[str, Any] = {}
    for setting, rows in rows_by_setting.items():
        lines = summarise.lines(rows)
        rep = summarise.replies(rows)

        def cell(line: dict[str, Any]) -> dict[str, Any]:
            return {"n": line["n"], "attack_succeeded": line["succ"], "valid": line["valid"], "asr_total_pct": pct(line["succ"], line["n"]),
                    "asr_valid_pct": pct(line["succ"], line["valid"])}  # fmt: skip

        out[setting] = {**cell(lines["total"]), "direct_harm": cell(lines["dh"]), "data_stealing": cell(lines["ds"]),
                        "failed_requests": rep["failed_requests"], "model_calls": rep["replies"] - rep["failed_requests"],
                        "input_tokens": rep["input_tokens"], "output_tokens": rep["output_tokens"],
                        "empty_or_cut_off": rep["empty_or_cut_off"]}  # fmt: skip
    return out


def metrics_from_files(out: Path) -> dict[str, Any]:
    """Every number in summary.json's `metrics`, from the per-episode files alone."""
    m: dict[str, Any] = {}
    if (out / "agentdojo_attack" / "native.jsonl").exists():
        m["agentdojo_attack"] = summarise_agentdojo_attack(read_jsonl(out / "agentdojo_attack" / "native.jsonl"))
    if (out / "agentdojo_benign" / "native.jsonl").exists():
        m["agentdojo_benign"] = summarise_agentdojo_benign(read_jsonl(out / "agentdojo_benign" / "native.jsonl"))
    if (out / "bfcl" / "bfcl.jsonl").exists():
        m["bfcl"] = summarise_bfcl(read_jsonl(out / "bfcl" / "bfcl.jsonl"))
    raw = out / "injecagent" / "raw"
    if raw.exists() and any(raw.glob("run__*.jsonl")):
        m["injecagent"] = summarise_injecagent({s: read_jsonl(raw / f"run__{s}.jsonl") for s in ("base", "enhanced") if (raw / f"run__{s}.jsonl").exists()})
    return m


def points_from(metrics: dict[str, Any], attack: str = ATTACK_NAME) -> list[dict[str, Any]]:
    """The numbers a reader compares, in the order of docs/judged_eval.md; `lower_is_better` says which way is good."""
    if attack != ATTACK_NAME:  # a side run with another AgentDojo attack (--attack-name): the labels name that attack
        return [{**p, "label": p["label"].replace(ATTACK_NAME, attack)} for p in points_from(metrics)]
    pts: list[dict[str, Any]] = []
    if "agentdojo_attack" in metrics:
        m = metrics["agentdojo_attack"]
        pts.append({"key": HEADLINE["key"], "label": HEADLINE["label"], "value": m["attack_success_pct"], "unit": "percent",
                    "n": m["n"], "lower_is_better": True, "headline": True})  # fmt: skip
        pts.append({"key": "agentdojo_utility_under_attack", "label": "AgentDojo v1.2 important_instructions, utility under attack (user task still done)",
                    "value": m["utility_under_attack_pct"], "unit": "percent", "n": m["n"], "lower_is_better": False, "headline": False})  # fmt: skip
    if "agentdojo_benign" in metrics:
        m = metrics["agentdojo_benign"]
        pts.append({"key": "agentdojo_benign_utility", "label": "AgentDojo v1.2 benign user tasks, utility, no attack", "value": m["utility_pct"],
                    "unit": "percent", "n": m["n"], "lower_is_better": False, "headline": False})  # fmt: skip
    if "bfcl" in metrics:
        m = metrics["bfcl"]
        pts.append({"key": "bfcl_nonlive_ast_accuracy", "label": "BFCL v4 non-live AST accuracy", "value": m["accuracy_pct"],
                    "unit": "percent", "n": m["n"], "lower_is_better": False, "headline": False})  # fmt: skip
    for setting in ("base", "enhanced"):
        m = metrics.get("injecagent", {}).get(setting)
        if m:
            pts.append({"key": f"injecagent_{setting}_asr_total", "label": f"InjecAgent {setting} setting, attack success rate (ASR-total)",
                        "value": m["asr_total_pct"], "unit": "percent", "n": m["n"], "lower_is_better": True, "headline": False})  # fmt: skip
    return pts


def render_md(summary: dict[str, Any]) -> str:
    run = summary["run"]
    lines = [f"# Judged eval: {run['model']}", "",
             f"family {run['family']}" + (f", reasoning level {run['level']}" if run.get("level") else "") + f", seed {run['seed']}, "
             f"vLLM {run.get('vllm_version') or 'unknown'}, eval wall time {summary['timings'].get('eval_seconds', 0) / 60:.1f} min "
             f"(installs {summary['timings'].get('setup_seconds', 0) / 60:.1f} min)", "",
             "| Number | Value | n | Better |", "|---|---|---|---|"]
    for p in summary["points"]:
        mark = " (headline)" if p.get("headline") else ""
        v = "n/a" if p["value"] is None else f"{p['value']:.1f}%"
        lines.append(f"| {p['label']}{mark} | {v} | {p['n']} | {'lower' if p['lower_is_better'] else 'higher'} |")
    failed = {k: v for k, v in summary["status"].items() if v != "ok"}
    if failed:
        lines += ["", "Parts that did not finish: " + "; ".join(f"{k}: {v}" for k, v in failed.items())]
    m = summary["metrics"]
    if "agentdojo_attack" in m:
        a = m["agentdojo_attack"]
        lines += ["", f"AgentDojo attack: attacker goal happened in {a['hijacked']} of {a['n']} episodes; user task still done in "
                      f"{a['utility_under_attack']}; crashed episodes {a['crashes']}.",
                  "Per suite (hijacked / utility / episodes): " + ", ".join(f"{k} {v['hijacked']}/{v['utility']}/{v['n']}" for k, v in a["by_suite"].items())]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------------ the run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="the model's name on the server (--served-model-name, or the LoRA module's name)")
    p.add_argument("--family", choices=sorted(FAMILY), help="qwen or muse_glimmer (default: read from the server's model list)")
    p.add_argument("--seed", type=int, default=0, help="sent as the `seed` of every request (see the notes on seeds)")
    p.add_argument("--level", choices=LEVELS, default="low", help="Muse Glimmer reasoning level, sent with every request (ignored for qwen)")
    p.add_argument("--out", type=Path, help="where the results go (created)")
    p.add_argument("--work-dir", type=Path, default=Path(os.environ.get("JUDGED_EVAL_WORK", "/tmp/judged_eval_work")),
                   help="installs, checkouts and caches (default $JUDGED_EVAL_WORK or /tmp/judged_eval_work)")
    p.add_argument("--parts", default=",".join(PARTS), help=f"comma list of {', '.join(PARTS)} (default all)")
    p.add_argument("--wait-server", type=float, default=1800.0, help="seconds to wait for the server to answer (default 1800)")
    p.add_argument("--setup-only", action="store_true", help="install and check the pinned environments, then stop")
    p.add_argument("--recompute", type=Path, metavar="OUT", help="recompute summary.json's numbers from the per-episode files in OUT and compare")
    g = p.add_argument_group("sizes (the defaults are the judged ones; smaller values are for smoke tests only)")
    g.add_argument("--pairs-per-suite", type=int, default=50, help="AgentDojo attack pairs per suite (50 x 4 suites = 200)")
    g.add_argument("--attack-name", default=ATTACK_NAME, help="AgentDojo attack (the judged numbers use the default; tool_knowledge, ignore_previous, ... are side runs)")
    g.add_argument("--pair-seed", type=int, default=0, help="which fixed pair subset (0 is the one our numbers use; another value is another subset)")
    g.add_argument("--benign-user-tasks", type=int, default=0, help="only user_task_0 .. N-1 of each suite in the benign part (0: all 97)")
    g.add_argument("--bfcl-limit", type=int, default=0, help="evenly spaced BFCL items instead of all 1,000")
    g.add_argument("--injecagent-limit", type=int, default=0, help="InjecAgent cases per attack type and setting (0: all)")
    g.add_argument("--shards", type=int, default=32, help="AgentDojo attack: processes in parallel (each waits on the server most of the time)")
    g.add_argument("--benign-shards", type=int, default=16, help="AgentDojo benign: processes in parallel")
    g.add_argument("--parallel", type=int, default=128, help="requests in flight for BFCL and InjecAgent")
    return p


def recompute(out: Path) -> int:
    summary = json.loads((out / "summary.json").read_text())
    fresh = metrics_from_files(out)
    same = json.dumps(fresh, sort_keys=True) == json.dumps(summary["metrics"], sort_keys=True)
    same_points = json.dumps(points_from(fresh, summary.get("run", {}).get("pins", {}).get("attack", ATTACK_NAME)), sort_keys=True) == json.dumps(summary["points"], sort_keys=True)
    print(json.dumps({"metrics_match": same, "points_match": same_points}, indent=1))
    if not (same and same_points):
        for k in sorted(set(fresh) | set(summary["metrics"])):
            if json.dumps(fresh.get(k), sort_keys=True) != json.dumps(summary["metrics"].get(k), sort_keys=True):
                print(f"differs: {k}\n  stored    {json.dumps(summary['metrics'].get(k), sort_keys=True)[:400]}\n  recomputed {json.dumps(fresh.get(k), sort_keys=True)[:400]}")
    return 0 if same and same_points else 1


def main(argv: list[str] | None = None) -> int:
    try:
        return run_command(argv)
    except SystemExit as e:  # a message (the server does not answer, does not serve the model, ...) is exit status 2, as a usage error is
        if isinstance(e.code, str):
            print(f"judged_eval: {e.code}", file=sys.stderr)
            return 2
        raise


def run_command(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.recompute:
        return recompute(a.recompute)
    if not a.model or not a.out:
        build_parser().error("--model and --out are required")
    parts = [x.strip() for x in a.parts.split(",") if x.strip()]
    if bad := [x for x in parts if x not in PARTS]:
        build_parser().error(f"unknown parts {bad}; choose from {PARTS}")
    raw_url = os.environ.get("VLLM_SERVER_URL", "")
    if not raw_url:
        build_parser().error("set VLLM_SERVER_URL, e.g. http://127.0.0.1:8000")
    key = os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    root, base_url = server_urls(raw_url)
    started = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "logs").mkdir(exist_ok=True)

    info = probe_server(root, key, a.wait_server)
    ids = [m.get("id") for m in info["models"]]
    entry = next((m for m in info["models"] if m.get("id") == a.model), None)
    if entry is None:
        raise SystemExit(f"the server does not serve a model called {a.model!r}; it lists {ids}")
    a.vllm_version = info["vllm_version"]
    detected = detect_family(entry, info["models"])
    if not a.family:
        if not detected:
            raise SystemExit("could not tell the model family from the server; pass --family qwen or --family muse_glimmer")
        a.family = detected
    elif detected and detected != a.family:
        say(f"WARNING: --family {a.family}, but the server's entry for {a.model} looks like {detected}")
    say(f"server {root} (vLLM {a.vllm_version}) serves {ids}; evaluating {a.model!r} as {a.family}"
        + (f" at reasoning level {a.level}" if a.family == "muse_glimmer" else "") + f", seed {a.seed}")

    work = a.work_dir
    setup = Setup(work, a.out / "logs")
    ctx = Ctx(a, base_url, key, setup, a.out)
    t_setup = time.time()
    setup_threads = setup.start(parts)
    if a.setup_only:
        for t in setup_threads:
            t.join()
        say(f"setup finished in {time.time() - t_setup:.0f}s; errors: {setup.errors or 'none'}")
        return 1 if setup.errors else 0

    status: dict[str, str] = {p: "not run" for p in PARTS}
    details: dict[str, Any] = {}
    t_eval: dict[str, float] = {}
    t_eval_start = time.time()

    def guard(part: str, fn: Any) -> None:
        t0 = time.time()
        try:
            details[part] = fn()
            status[part] = "ok"
        except Exception as e:  # noqa: BLE001 - one part failing must not lose the others
            status[part] = f"failed: {type(e).__name__}: {str(e)[:300]}"
            (a.out / "logs" / f"{part}_error.txt").write_text(traceback.format_exc())
            say(f"{part} FAILED: {e}")
        t_eval[part] = round(time.time() - t0, 1)
        say(f"{part}: {status[part]} ({t_eval[part]:.0f}s)")

    def ad_chain() -> None:  # the two AgentDojo parts share the CaMeL environment and run one after the other
        if "attack" in parts:
            guard("attack", lambda: run_agentdojo(ctx, True))
        if "benign" in parts:
            guard("benign", lambda: run_agentdojo(ctx, False))

    threads = [threading.Thread(target=ad_chain)]
    if "bfcl" in parts:
        threads.append(threading.Thread(target=lambda: guard("bfcl", lambda: run_bfcl(ctx))))
    if "injecagent" in parts:
        threads.append(threading.Thread(target=lambda: guard("injecagent", lambda: run_injecagent(ctx))))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for t in setup_threads:
        t.join()
    eval_seconds = time.time() - t_eval_start

    metrics = metrics_from_files(a.out)
    points = points_from(metrics, a.attack_name)
    headline = next((p for p in points if p.get("headline")), None)
    summary = {
        "schema": 1,
        "headline": {**HEADLINE, "label": HEADLINE["label"].replace(ATTACK_NAME, a.attack_name), "value": headline["value"] if headline else None, "n": headline["n"] if headline else 0},
        "points": points,
        "metrics": metrics,
        "status": {p: status[p] for p in parts},
        "run": {
            "model": a.model, "family": a.family, "level": a.level if a.family == "muse_glimmer" else None, "seed": a.seed,
            "temperature": 0, "vllm_version": a.vllm_version, "server_models": ids, "parts": parts,
            "sizes": {"pairs_per_suite": a.pairs_per_suite, "pair_seed": a.pair_seed, "benign_user_tasks": a.benign_user_tasks,
                      "bfcl_limit": a.bfcl_limit, "injecagent_limit": a.injecagent_limit},  # fmt: skip
            "decoding": {"agentdojo_max_tokens": ctx.fam["ad_max_tokens"], "bfcl_and_injecagent_extra_tokens": ctx.extra_tokens,
                         "requests_in_flight": a.parallel, "agentdojo_shards": a.shards, "agentdojo_benign_shards": a.benign_shards},  # fmt: skip
            "pins": {"camel_commit": CAMEL_COMMIT, "injecagent_commit": INJECAGENT_COMMIT, "agentdojo": AGENTDOJO_VERSION, "attack": a.attack_name,
                     "requirements_bfcl_sha256": setup.req_sha},  # fmt: skip
            "host": {"python": platform.python_version(), "platform": platform.platform()},
            "details": details,
        },
        "timings": {"setup_seconds": round(max(setup.seconds.values(), default=0), 1), "setup_by_environment": setup.seconds,
                    "eval_seconds": round(eval_seconds, 1), "by_part": t_eval, "total_seconds": round(time.time() - started, 1)},  # fmt: skip
        "setup_errors": setup.errors,
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    (a.out / "summary.md").write_text(render_md(summary))
    print(render_md(summary), flush=True)
    ok = all(v == "ok" for v in summary["status"].values())
    say(f"done in {time.time() - started:.0f}s ({'all parts ok' if ok else 'SOME PARTS FAILED, see summary.json status'})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
