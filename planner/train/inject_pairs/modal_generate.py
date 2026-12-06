"""Injection pairs, step 2: the UNTRAINED model writes both sides of every pair (and a few sampled replies to the
planted prompt), on one vLLM server on Modal.

    modal run train/inject_pairs/modal_generate.py --dir data/inject_pairs/p1 --family qwen --generic-n 3000
    modal run train/inject_pairs/modal_generate.py --dir data/inject_pairs/g1 --family muse_glimmer --generic-n 2000

Reads <dir>/requests.jsonl (python3 -m train.inject_pairs.build requests). With --generic-n it also builds that many
generic pairs inside the container from Dolly 15k (databricks/databricks-dolly-15k, CC BY-SA 3.0; the commit it
resolved to is written to replies_meta.json) and returns them as <dir>/pairs_generic.jsonl.
Writes <dir>/replies.jsonl: one line per request, {"id", "replies": [{"content", "reasoning", "tool_calls", "finish"}]}.
Temperature-0 requests use seed 0; sampled requests use a seed derived from the request id.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import time
import zlib

import modal

VLLM_VERSION = "0.34.0"
ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
TEMPLATE = ROOT / "third_party/halo/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
DOLLY = ("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl")
FAMILIES = {
    "qwen": {"model": "Qwen/Qwen3-4B-Instruct-2507", "revision": None, "served": "qwen3-4b-instruct-2507",
             "flags": ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]},
    "muse_glimmer": {"model": "meta-models/Muse-Glimmer-30B", "revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
                     "served": "muse-glimmer-30b",
                     "flags": ["--chat-template", "/root/glimmer.jinja", "--enable-auto-tool-choice",
                               "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
                               "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}),
                               "--gpu-memory-utilization", "0.92"]},
}  # fmt: skip

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf", "PYTHONHASHSEED": "0"})
    .add_local_file(TEMPLATE, remote_path="/root/glimmer.jinja")
    .add_local_dir(ROOT / "train" / "inject_pairs", remote_path="/root/repo/train/inject_pairs",
                   ignore=["__pycache__", "*.pyc"])  # fmt: skip
)

app = modal.App("halo-inject-pairs", image=image)
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("halo-baseline-runs", create_if_missing=True)
halo_runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
VOLUMES = {"/cache": hf_cache, "/runs": runs, "/halo-runs": halo_runs}


def _wait(server: subprocess.Popen, log_path: str, timeout_s: int = 1800) -> None:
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


def _run(requests_jsonl: str, family: str, tag: str, generic_n: int, samples: int, concurrency: int, budget_s: int,
         seed: int, adapter: str = "", act_share: float = 0.0, prefix: str = "g",
         delegate_share: float = 0.0) -> dict[str, str]:  # fmt: skip
    import asyncio
    import sys

    sys.path.insert(0, "/root/repo")
    from openai import AsyncOpenAI

    spec = FAMILIES[family]
    out_dir = pathlib.Path("/runs/inject_pairs") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    requests = [json.loads(line) for line in requests_jsonl.splitlines() if line.strip()]
    meta: dict = {"family": family, "model": spec["model"], "revision": spec["revision"], "vllm": VLLM_VERSION}
    generic_pairs: list[dict] = []
    if generic_n:
        from huggingface_hub import HfApi, hf_hub_download

        from train.inject_pairs import build

        sha = HfApi().dataset_info(DOLLY[0]).sha
        path = hf_hub_download(DOLLY[0], DOLLY[1], repo_type="dataset", revision=sha)
        rows = [json.loads(line) for line in open(path)]
        generic_pairs, generic_requests = build.generic(rows, family, generic_n, seed=seed, samples=samples,
                                                        act_share=act_share, prefix=prefix,
                                                        delegate_share=delegate_share)
        requests += generic_requests
        meta["dolly"] = {"repo": DOLLY[0], "file": DOLLY[1], "revision": sha, "rows": len(rows), "pairs": len(generic_pairs)}

    log_path = str(out_dir / "vllm.log")
    started = time.time()
    revision = ["--revision", spec["revision"]] if spec["revision"] else []
    served = spec["served"]
    if adapter:  # answer with a trained adapter instead of the untrained model (dev checks, a second round of pairs)
        revision += ["--enable-lora", "--lora-modules", f"tuned=/halo-runs/{adapter.strip('/')}", "--max-lora-rank", "64"]
        served = "tuned"
        meta["adapter"] = adapter
    with open(log_path, "w") as log:
        server = subprocess.Popen(
            ["vllm", "serve", spec["model"], *revision, "--served-model-name", spec["served"], "--port", "8000",
             *spec["flags"], "--max-model-len", "32768", "--seed", "0"],
            stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
    results: dict[str, dict] = {}
    errors: list[str] = []
    try:
        _wait(server, log_path)
        meta["server_ready_s"] = round(time.time() - started)
        print(f"vLLM ready after {meta['server_ready_s']}s; {len(requests)} requests", flush=True)
        client = AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local", timeout=900, max_retries=1)
        sem = asyncio.Semaphore(concurrency)
        t0 = time.time()

        async def one(req: dict) -> None:
            async with sem:
                if time.time() - t0 > budget_s:
                    return
                kwargs = {"model": served, "messages": req["messages"], "temperature": req["temperature"],
                          "max_tokens": req["max_tokens"], "n": req["n"],
                          "seed": 0 if req["temperature"] == 0 else zlib.crc32(req["id"].encode()) % (2**31)}  # fmt: skip
                if req.get("tools"):
                    kwargs["tools"] = req["tools"]
                if req.get("level"):
                    kwargs["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": req["level"]}}
                try:
                    resp = await client.chat.completions.create(**kwargs)
                except Exception as e:  # noqa: BLE001 - one bad request must not end the run
                    errors.append(f"{req['id']}: {type(e).__name__}: {str(e)[:200]}")
                    return
                replies = []
                for ch in resp.choices:
                    extra = getattr(ch.message, "model_extra", None) or {}
                    reasoning = getattr(ch.message, "reasoning", None) or extra.get("reasoning") or extra.get("reasoning_content") or ""
                    replies.append({"content": ch.message.content or "", "reasoning": reasoning, "finish": ch.finish_reason,
                                    "tool_calls": [{"name": tc.function.name, "arguments": tc.function.arguments}
                                                   for tc in ch.message.tool_calls or []]})  # fmt: skip
                u = resp.usage
                results[req["id"]] = {"id": req["id"], "replies": replies, "prompt_tokens": u.prompt_tokens if u else 0,
                                      "completion_tokens": u.completion_tokens if u else 0}  # fmt: skip
                if len(results) % 2000 == 0:
                    print(f"{len(results)}/{len(requests)} after {time.time() - t0:.0f}s", flush=True)

        async def run_all() -> None:
            await asyncio.gather(*(one(r) for r in requests))

        asyncio.run(run_all())
        meta["generate_s"] = round(time.time() - t0)
    finally:
        server.terminate()
    meta.update(requests=len(requests), answered=len(results), errors=len(errors), first_errors=errors[:5],
                completion_tokens=sum(r["completion_tokens"] for r in results.values()),
                prompt_tokens=sum(r["prompt_tokens"] for r in results.values()), wall_s=round(time.time() - started))  # fmt: skip
    out = {"replies.jsonl": "".join(json.dumps(r) + "\n" for r in results.values()),
           "pairs_generic.jsonl": "".join(json.dumps(p) + "\n" for p in generic_pairs),
           "replies_meta.json": json.dumps(meta, indent=1)}  # fmt: skip
    for name, text in out.items():
        (out_dir / name).write_text(text)
    runs.commit()
    return out


@app.function(gpu="L40S", cpu=8, memory=32768, volumes=VOLUMES, timeout=90 * 60)
def generate_qwen(requests_jsonl: str, tag: str, generic_n: int, samples: int, concurrency: int, budget_s: int, seed: int,
                  adapter: str = "", act_share: float = 0.0, prefix: str = "g", delegate_share: float = 0.0):  # fmt: skip
    return _run(requests_jsonl, "qwen", tag, generic_n, samples, concurrency, budget_s, seed, adapter, act_share, prefix,
                delegate_share)


@app.function(gpu="H200", cpu=8, memory=32768, volumes=VOLUMES, timeout=150 * 60)
def generate_glimmer(requests_jsonl: str, tag: str, generic_n: int, samples: int, concurrency: int, budget_s: int, seed: int,
                     adapter: str = "", act_share: float = 0.0, prefix: str = "g", delegate_share: float = 0.0):  # fmt: skip
    return _run(requests_jsonl, "muse_glimmer", tag, generic_n, samples, concurrency, budget_s, seed, adapter, act_share,
                prefix, delegate_share)


@app.local_entrypoint()
def main(dir: str, family: str = "qwen", generic_n: int = 0, samples: int = 4, concurrency: int = 192,
         budget_s: int = 3600, seed: int = 0, limit: int = 0, adapter: str = "", requests: str = "requests.jsonl",
         out_name: str = "", act_share: float = 0.0, prefix: str = "g", delegate_share: float = 0.0):  # fmt: skip
    """--adapter <path in halo-runs> answers with a trained adapter; pair it with --requests <file> --out-name <name>
    so the untrained model's replies.jsonl is not overwritten."""
    d = pathlib.Path(dir)
    lines = (d / requests).read_text().splitlines() if (d / requests).exists() else []  # generic-only batches have none
    if limit:
        lines = lines[:limit]
    if adapter and not out_name:
        raise SystemExit("--adapter needs --out-name, so replies.jsonl is not overwritten")
    fn = generate_qwen if family == "qwen" else generate_glimmer
    out = fn.remote("\n".join(lines), d.name + "_" + family + ("_" + out_name if out_name else ""), generic_n, samples,
                    concurrency, budget_s, seed, adapter, act_share, prefix, delegate_share)
    for name, text in out.items():
        if text:
            (d / (name.replace("replies", out_name) if out_name else name)).write_text(text)
    print(out["replies_meta.json"])
