"""Untrained against fine-tuned on four full-size public sets, on Modal (our own measurement, not the judged command).

    maths                  GSM8K test, 1,319         halo_planner.probes prompt and grader
    general knowledge      MMLU test, 14,042         halo_planner.probes prompt and grader
    instruction following  IFEval, 541               lm-eval's copy of Google's checker
    tool use               BFCL v4 non-live AST, 1,000 (simple_python, multiple, parallel, parallel_multiple),
                           BFCL's own tool conversion and AST checker, native tool calls

One vLLM server serves the untrained model and the LoRA adapter (the setup of baseline/modal_probes.py for Qwen
and of baseline/modal_glimmer_probes.py for Muse Glimmer). Every item goes to both; temperature 0, seed 0.

    modal run baseline/modal_public_sets.py --family qwen --tag public_qwen_v9
    modal run baseline/modal_public_sets.py --family muse_glimmer --reasoning low --tag public_glimmer_gv10_low
    modal run baseline/modal_public_sets.py --family muse_glimmer --reasoning high --tag public_glimmer_gv10_high
    modal run baseline/modal_public_sets.py --family qwen --limit 20 --tag smoke_qwen       # 20 items per set
    modal run baseline/modal_public_sets.py --family qwen --tag public_qwen_v9 --rescore    # grade again, no GPU

`--mmlu-n N` runs a stratified MMLU sample of N instead of all 14,042 (same items for both arms). `--reasoning`
takes a comma list (one server, arms named base_<level> / tuned_<level>). `--repeat-base` runs the untrained model
a second time: what decoding noise alone moves. The checkers run in two CPU containers with pinned packages
(baseline/public_sets/requirements-*.txt); gold answers go through them before the GPU starts.

Results: runs/public_sets/<tag>/ with <arm>.jsonl (one line per item), <arm>.json, summary.md, summary.json,
items.jsonl and raw/ (replies as they came back, written while the run is going).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parent.parent
VLLM_VERSION = "0.34.0"
QWEN = {"id": "Qwen/Qwen3-4B-Instruct-2507", "served": "qwen3-4b-instruct-2507", "adapter": "adapters/v9"}
GLIMMER = {"id": "meta-models/Muse-Glimmer-30B", "revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
           "served": "muse-glimmer-30b", "adapter": "adapters/glimmer_gv10"}  # fmt: skip
TEMPLATE = "/root/repo/halo_planner/eval/templates/muse-glimmer-reasoning-effort.jinja"  # the pinned copy in the repo
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
TEXT_SETS = ("gsm8k", "mmlu", "ifeval")
CHUNK = 1000  # records per message from the GPU container

# Only what this needs from halo_planner (probes, eval.backends, prompts, contract): other sessions edit the rest.
_IGNORE = ["__pycache__", "*.pyc", "gen/**", "runtime/**", "rl/**", "_vendor/**"]
_ENV = {"HF_HOME": "/cache/hf", "PYTHONHASHSEED": "0"}


def _pins(name: str) -> list[str]:
    """The pinned packages of one requirements file. Empty inside a container, where this module is imported
    again without the repo around it (the image is already built by then)."""
    path = ROOT / "baseline" / "public_sets" / name
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def _with_code(image: modal.Image) -> modal.Image:
    return image.add_local_dir(ROOT / "halo_planner", remote_path="/root/repo/halo_planner", ignore=_IGNORE).add_local_dir(
        ROOT / "baseline" / "public_sets", remote_path="/root/repo/baseline/public_sets", ignore=["__pycache__", "*.pyc"]
    )


vllm_image = _with_code(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]", "pyarrow")
    .env({**_ENV, "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
ifeval_image = _with_code(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*_pins("requirements-ifeval.txt"))
    .run_commands(
        "python -c \"import nltk; nltk.download('punkt_tab', download_dir='/usr/local/share/nltk_data', raise_on_error=True)\""
    )
    .env({**_ENV, "HALO_PROBES_CACHE": "/cache/halo_probes"})
)
bfcl_image = _with_code(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*_pins("requirements-bfcl.txt"), extra_index_url=TORCH_CPU_INDEX)
    .env({"PYTHONHASHSEED": "0", "BFCL_PROJECT_ROOT": "/tmp/bfcl"})  # bfcl-eval creates result folders on import
)

app = modal.App("halo-public-sets")
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
halo_runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


# ---- CPU containers: build the items, grade the replies -------------------------------------------------------------


def _checker(stage: str, payload: dict) -> dict:
    sys.path.insert(0, "/root/repo")
    from baseline.public_sets import score, sets  # noqa: PLC0415

    if stage == "build":
        items = sets.build(payload["sets"], payload["limit"], payload["mmlu_n"])
        return {"items": [sets.to_dict(i) for i in items], "selftest": score.selftest(items), "versions": score.versions()}
    return {"records": score.grade_records(payload["records"]), "versions": score.versions()}


@app.function(image=ifeval_image, volumes={"/cache": hf_cache}, cpu=2, memory=4096, timeout=1800)
def text_sets(stage: str, payload: dict) -> dict:
    return _checker(stage, payload)


@app.function(image=bfcl_image, cpu=2, memory=8192, timeout=1800)
def tool_set(stage: str, payload: dict) -> dict:
    return _checker(stage, payload)


# ---- GPU container: one server, every arm ---------------------------------------------------------------------------


def _wait_for_server(server: subprocess.Popen, log_path: str, timeout_s: int = 1800) -> None:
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


def _adapter_facts(adapter: str) -> dict:
    """What identifies the adapter that was served: its config's base model and rank, and the weights' hash."""
    root = pathlib.Path("/halo-runs") / adapter.strip("/")
    facts: dict = {"path": adapter}
    cfg = root / "adapter_config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text())
        facts.update({"base_model": c.get("base_model_name_or_path"), "r": c.get("r"), "revision": c.get("revision")})
    weights = root / "adapter_model.safetensors"
    if weights.exists():
        h = hashlib.sha256()
        with open(weights, "rb") as f:
            while chunk := f.read(1 << 22):
                h.update(chunk)
        facts["adapter_model_sha256"] = h.hexdigest()
    return facts


def _snapshots(model_id: str) -> list[str]:
    root = pathlib.Path("/cache/hf/hub") / ("models--" + model_id.replace("/", "--")) / "snapshots"
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


def _serve(cmd: list[str], arms: list[tuple[str, str, str | None]], items: list[dict], family: str, extra_tokens: int,
           parallel: int, facts: dict):  # fmt: skip
    """Start the server, then for every arm and set yield ("records", {...}) in chunks; ("done", facts) last."""
    sys.path.insert(0, "/root/repo")
    from baseline.public_sets import run, score, sets  # noqa: PLC0415

    its = [sets.from_dict(d) for d in items]
    suites = list(dict.fromkeys(i.suite for i in its))
    log_path = "/tmp/vllm.log"
    started = time.time()
    timing: dict[str, float] = {}
    excerpts: list[str] = []

    def start(mode: str) -> subprocess.Popen:
        with open(log_path, mode) as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        _wait_for_server(proc, log_path)
        return proc

    def healthy(proc: subprocess.Popen) -> bool:
        import urllib.request  # noqa: PLC0415

        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=10) as r:
                return r.status == 200
        except Exception:
            return False

    server = start("w")
    aborted = ""
    try:
        timing["server_ready"] = round(time.time() - started, 1)
        yield "console", f"vLLM ready after {timing['server_ready']:.0f}s"
        for arm, served, level in arms:
            for suite in suites:
                todo = [i for i in its if i.suite == suite]
                t0 = time.time()
                for attempt in (1, 2):
                    # the second attempt, after a server restart, keeps fewer requests in flight
                    backend = run.make_backend(served, "http://127.0.0.1:8000/v1", seed=0,
                                               parallel=parallel if attempt == 1 else max(16, parallel // 4),
                                               family=family, reasoning=level)  # fmt: skip
                    try:
                        records = run.generate(backend, todo, extra_tokens)
                    finally:
                        backend.close()
                    errors = sum(1 for r in records if r["error"])
                    if not errors or healthy(server):
                        break
                    # The server died under this set: keep the part of its log that says why, restart it, run the set again.
                    excerpts.append(f"--- {arm}/{suite}, attempt {attempt}: {errors} errors\n{_log_excerpt(log_path)}")
                    yield "console", excerpts[-1][-4000:]
                    server.terminate()
                    try:
                        server.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()
                    if attempt == 2:
                        aborted = f"the server died twice on {arm}/{suite}"
                        break
                    server = start("a")
                seconds = round(time.time() - t0, 1)
                timing[f"{arm}/{suite}"] = seconds
                out = sum(r["output_tokens"] for r in records)
                yield "console", f"{arm} {suite}: {len(records)} items, {out} output tokens, {errors} errors, {seconds:.0f}s"
                for k in range(0, len(records), CHUNK):
                    yield "records", {"arm": arm, "suite": suite, "records": records[k : k + CHUNK]}
                if aborted:
                    break
            if aborted:
                yield "console", f"STOPPED: {aborted}; the remaining arms were not run"
                break
    finally:
        server.terminate()
    timing["wall"] = round(time.time() - started, 1)
    yield "done", {**facts, "server_command": cmd, "timing_seconds": timing, "versions": score.versions(),
                   "aborted": aborted, "server_failures": excerpts,
                   "vllm_log_tail": open(log_path, errors="replace").read()[-3000:]}  # fmt: skip


def _log_excerpt(log_path: str) -> str:
    """The lines around the first failure in the server log (the request lines after a crash say nothing)."""
    lines = open(log_path, errors="replace").read().splitlines()
    marks = ("Traceback", "EngineDead", "RuntimeError", "CUDA error", "out of memory", "ERROR")
    first = next((n for n, line in enumerate(lines) if any(m in line for m in marks) and "500 Internal" not in line), None)
    if first is None:
        return "\n".join(lines[-40:])
    return "\n".join(lines[max(0, first - 15) : first + 90])


def _arm_list(served: str, adapter: str, levels: list[str | None], repeat_base: bool) -> list[tuple[str, str, str | None]]:
    arms = []
    for level in levels:
        suffix = f"_{level}" if level else ""
        arms.append(("base" + suffix, served, level))
        if adapter:
            arms.append(("tuned" + suffix, "planner", level))
        if repeat_base:
            arms.append(("base_repeat" + suffix, served, level))
    return arms


def _lora(adapter: str) -> list[str]:
    if not adapter:
        return []
    halo_runs.reload()
    return ["--enable-lora", "--lora-modules", f"planner=/halo-runs/{adapter.strip('/')}", "--max-lora-rank", "64"]


@app.function(image=vllm_image, gpu="H100", volumes={"/cache": hf_cache, "/halo-runs": halo_runs}, timeout=3 * 3600)
def serve_qwen(items: list[dict], adapter: str, repeat_base: bool, parallel: int):
    lora = _lora(adapter)
    cmd = ["vllm", "serve", QWEN["id"], "--served-model-name", QWEN["served"], "--port", "8000",
           "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--max-model-len", "32768", "--seed", "0", *lora]  # fmt: skip
    facts = {"model": QWEN["id"], "adapter": _adapter_facts(adapter) if adapter else None, "gpu": "H100"}
    for msg in _serve(cmd, _arm_list(QWEN["served"], adapter, [None], repeat_base), items, "qwen", 0, parallel, facts):
        if msg[0] == "done":
            msg[1]["model_snapshots_in_cache"] = _snapshots(QWEN["id"])
        yield msg


@app.function(image=vllm_image, gpu="H200", cpu=8, memory=32768, volumes={"/cache": hf_cache, "/halo-runs": halo_runs},
              timeout=4 * 3600)  # fmt: skip
def serve_glimmer(items: list[dict], adapter: str, levels: list[str], extra_tokens: int, repeat_base: bool, parallel: int):
    sys.path.insert(0, "/root/repo")
    from halo_planner.eval import glimmer  # noqa: PLC0415

    text = pathlib.Path(TEMPLATE).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != glimmer.TEMPLATE_SHA256:
        raise RuntimeError("the Glimmer template is not the pinned one")
    old = "and reasoning_strength else 'high'"
    if text.count(old) != 1:
        raise RuntimeError("the template's default reasoning strength line moved")
    # Every request names its level; the server default is set to the first one as well (as modal_glimmer_probes does).
    template_path = pathlib.Path("/tmp/template.jinja")
    template_path.write_text(text.replace(old, f"and reasoning_strength else '{levels[0]}'"))
    lora = _lora(adapter)
    cmd = ["vllm", "serve", GLIMMER["id"], "--revision", GLIMMER["revision"], *lora, "--served-model-name", GLIMMER["served"],
           "--port", "8000", "--chat-template", str(template_path),
           "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
           "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}),
           "--max-model-len", "32768", "--gpu-memory-utilization", "0.92", "--seed", "0"]  # fmt: skip
    facts = {"model": f"{GLIMMER['id']}@{GLIMMER['revision']}", "adapter": _adapter_facts(adapter) if adapter else None,
             "gpu": "H200", "template_sha256": glimmer.TEMPLATE_SHA256, "reasoning_levels": levels}  # fmt: skip
    yield from _serve(cmd, _arm_list(GLIMMER["served"], adapter, list(levels), repeat_base), items, "muse_glimmer",
                      extra_tokens, parallel, facts)  # fmt: skip


# ---- the laptop: orchestrate, store, summarise ----------------------------------------------------------------------


def _items_sha(items: list[dict]) -> str:
    blob = json.dumps([[d["id"], d["messages"], d["tools"]] for d in items], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _score_and_summarise(out: pathlib.Path, meta: dict, log) -> None:
    """Grade every arm found in raw/, write <arm>.jsonl / <arm>.json, then the paired table."""
    from baseline.public_sets import stats  # noqa: PLC0415

    raw: dict[str, list[dict]] = {}
    for f in sorted((out / "raw").glob("*.jsonl")):
        raw.setdefault(f.stem.split("__")[0], []).extend(stats.read_jsonl(f))
    versions = dict(meta.get("versions") or {})
    for arm, records in raw.items():
        graded: list[dict] = []
        text = [r for r in records if r["suite"] in TEXT_SETS]
        tools = [r for r in records if r["suite"] == "bfcl"]
        if text:
            res = text_sets.remote("score", {"records": text})
            graded.extend(res["records"])
            versions["text_checker_container"] = res["versions"]
        if tools:
            res = tool_set.remote("score", {"records": tools})
            graded.extend(res["records"])
            versions["bfcl_checker_container"] = res["versions"]
        stats.write_jsonl(out / f"{arm}.jsonl", graded)
        log(f"graded {arm}: {len(graded)} items")
    meta["versions"] = versions
    arms = stats.load_run(out)
    summary = stats.summarize_run(arms)
    for arm in arms:
        # `meta.seed` and `meta.items_sha` are what `python -m halo_planner.probes compare` matches two files on.
        (out / f"{arm}.json").write_text(json.dumps({"meta": {**meta, "arm": arm}, "sets": summary["arms"][arm]}, indent=2, sort_keys=True) + "\n")
    (out / "summary.json").write_text(json.dumps({"meta": meta, **summary}, indent=2, sort_keys=True) + "\n")
    table = stats.render_run(summary)
    (out / "summary.md").write_text(f"# Public sets: {meta['tag']}\n\n{meta['model']}, adapter {meta['adapter_path'] or 'none'}; "
                                    f"temperature 0, seed 0.\n\n{table}\n")  # fmt: skip
    log(table)


@app.local_entrypoint()
def main(family: str = "qwen", tag: str = "", adapter: str = "", no_adapter: bool = False,
         sets: str = "gsm8k,mmlu,ifeval,bfcl", limit: int = 0, mmlu_n: int = 0, reasoning: str = "low",
         extra_tokens: int = -1, parallel: int = 256, repeat_base: bool = False, rescore: bool = False):  # fmt: skip
    sys.path.insert(0, str(ROOT))
    from baseline.public_sets import sets as sets_mod  # noqa: PLC0415
    from baseline.public_sets import stats  # noqa: PLC0415
    from halo_planner.probes.runner import read_git_head  # noqa: PLC0415 - git itself may be unusable; read .git directly

    if family not in ("qwen", "muse_glimmer"):
        raise SystemExit("--family is qwen or muse_glimmer")
    model = QWEN if family == "qwen" else GLIMMER
    adapter = "" if no_adapter else (adapter or model["adapter"])
    levels = [x.strip() for x in reasoning.split(",") if x.strip()] if family == "muse_glimmer" else []
    if extra_tokens < 0:  # room for reasoning, which the server counts against the cap: the probes' allowances
        extra_tokens = 0 if family == "qwen" else (1536 if levels == ["low"] else 4096)
    names = [s.strip() for s in sets.split(",") if s.strip()]
    if unknown := [s for s in names if s not in sets_mod.SETS]:
        raise SystemExit(f"unknown sets: {unknown}")
    tag = tag or time.strftime(f"public_{family}_%m%d_%H%M")
    out = ROOT / "runs" / "public_sets" / tag
    console: list[str] = []

    def log(line: str) -> None:
        console.append(line)
        print(line, flush=True)

    if rescore:
        meta = json.loads((out / "summary.json").read_text())["meta"] if (out / "summary.json").exists() else {"tag": tag, "model": model["id"], "adapter_path": adapter}
        _score_and_summarise(out, meta, log)
        return
    if (out / "raw").exists() and any((out / "raw").iterdir()):
        raise SystemExit(f"{out}/raw already holds replies: pick another --tag, or pass --rescore to grade them again")

    # 1. Items and a self-test of the graders, in the checker containers. Nothing below runs if a grader is broken.
    items: list[dict] = []
    versions: dict = {}
    selftest: dict = {}
    for fn, wanted, key in ((text_sets, [s for s in names if s in TEXT_SETS], "text_checker_container"),
                            (tool_set, [s for s in names if s == "bfcl"], "bfcl_checker_container")):  # fmt: skip
        if not wanted:
            continue
        built = fn.remote("build", {"sets": wanted, "limit": limit, "mmlu_n": mmlu_n})
        items.extend(built["items"])
        versions[key] = built["versions"]
        selftest.update(built["selftest"])
    items.sort(key=lambda d: names.index(d["suite"]))
    counts = {s: sum(1 for d in items if d["suite"] == s) for s in names}
    log(f"items: {counts}; self-test: " + ", ".join(f"{k} {v['accepted']}/{v['n']} gold accepted" for k, v in selftest.items()))
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)
    stats.write_jsonl(out / "items.jsonl", items)
    if not all(v["ok"] for v in selftest.values()):
        raise SystemExit(f"a grader failed its self-test, no GPU started: {json.dumps(selftest)[:2000]}")

    # 2. Replies. Each chunk is appended to raw/ as it arrives, so a broken run keeps what it produced.
    meta = {
        "tag": tag, "family": family, "model": model["id"] + (f"@{model['revision']}" if "revision" in model else ""),
        "adapter_path": adapter, "vllm": VLLM_VERSION, "seed": 0, "items_sha": _items_sha(items), "n_items": counts,
        "limit": limit, "git_commit": read_git_head(ROOT),
        "mmlu_sample": {"n": mmlu_n, "method": "proportional per subject, at least one, rows drawn with seed "
                        f"{sets_mod.MMLU_SAMPLE_SEED} (baseline.public_sets.sets.stratified_rows)"} if mmlu_n else None,
        "decoding": {"temperature": 0, "seed": 0, "max_tokens": dict(sets_mod.MAX_TOKENS), "extra_tokens": extra_tokens,
                     "requests_in_flight": parallel, "reasoning": levels or None},
        "sources": {s: sets_mod.SOURCES[s] for s in names}, "selftest": selftest, "versions": versions,
        "requirements_sha256": {n: hashlib.sha256((ROOT / "baseline" / "public_sets" / n).read_bytes()).hexdigest()
                                for n in ("requirements-ifeval.txt", "requirements-bfcl.txt")},
    }  # fmt: skip
    stream = (serve_qwen.remote_gen(items, adapter, repeat_base, parallel) if family == "qwen"
              else serve_glimmer.remote_gen(items, adapter, levels, extra_tokens, repeat_base, parallel))  # fmt: skip
    try:
        for kind, payload in stream:
            if kind == "console":
                log(payload)
            elif kind == "records":
                with open(out / "raw" / f"{payload['arm']}__{payload['suite']}.jsonl", "a", encoding="utf-8") as f:
                    for r in payload["records"]:
                        f.write(json.dumps(r, sort_keys=True) + "\n")
            else:
                (out / "vllm_log_tail.txt").write_text(payload.pop("vllm_log_tail"))
                meta["server"] = payload
                log(f"server wall {payload['timing_seconds']['wall']:.0f}s")
    finally:
        (out / "_console.txt").write_text("\n".join(console) + "\n")

    # 3. Grades and the paired table.
    _score_and_summarise(out, meta, log)
    (out / "_console.txt").write_text("\n".join(console) + "\n")
    print(f"Results: {out}")
