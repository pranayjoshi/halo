"""Self-distilled general rows: run the BASE model on the general prompts, at temperature 0, and return the raw conversations.

Serves Qwen/Qwen3-4B-Instruct-2507 with vLLM exactly as baseline/modal_own_eval.py does (same image, flags, volumes),
then runs every prompt of a prompt file (made by `python -m halo_planner.general prompts`) through
`halo_planner.general.driver.converse` with a concurrency cap. Tool-calling prompts get a follow-up turn: each tool call
the model makes is answered with the simulated result (`halo_planner.general.toolbank.simulate`), so a conversation
ends at the model's final answer. Nothing is checked or selected here; that is done locally by
`python -m halo_planner.general build`.

    modal run baseline/modal_distill.py --prompts data/general/prompts_smoke.jsonl --tag distill_smoke
    modal run baseline/modal_distill.py --prompts data/general/prompts_v1.jsonl --tag distill_v1 --concurrency 128

Output: data/general/raw/<tag>.jsonl (one conversation per line) and data/general/raw/<tag>.meta.json (model, vLLM
version, timing, token counts). The run stops starting work after `--budget-s` seconds (default 660) and reports what was
not run, so a job stays well under 15 minutes of H100.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import time

import modal

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
SERVED_NAME = "qwen3-4b-instruct-2507"
VLLM_VERSION = "0.34.0"

ROOT = pathlib.Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf", "PYTHONHASHSEED": "0"})
    .add_local_dir(
        ROOT / "halo_planner",
        remote_path="/root/repo/halo_planner",
        ignore=["__pycache__", "*.pyc"],
    )
)

app = modal.App("halo-planner-distill", image=image)
hf_cache = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("halo-baseline-runs", create_if_missing=True)
halo_runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _wait_for_server(server: subprocess.Popen, log_path: str, timeout_s: int = 1200) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("vLLM exited during startup:\n" + open(log_path).read()[-4000:])
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(5)
    raise TimeoutError("vLLM did not become healthy:\n" + open(log_path).read()[-4000:])


@app.function(gpu="H100", volumes={"/cache": hf_cache, "/runs": runs, "/halo-runs": halo_runs}, timeout=25 * 60)
def distill(prompts_jsonl: str, tag: str, concurrency: int, budget_s: int) -> dict:
    import asyncio
    import importlib.metadata
    import sys

    sys.path.insert(0, "/root/repo")
    from openai import AsyncOpenAI

    from halo_planner.general.driver import Reply, converse

    out_dir = pathlib.Path("/runs") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = str(out_dir / "vllm.log")
    started = time.time()
    with open(log_path, "w") as log:
        server = subprocess.Popen(
            ["vllm", "serve", MODEL_ID, "--served-model-name", SERVED_NAME, "--port", "8000",
             "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
             "--max-model-len", "32768", "--seed", "0"],
            stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
    prompts = [json.loads(line) for line in prompts_jsonl.splitlines() if line.strip()]
    try:
        _wait_for_server(server, log_path)
        ready = time.time() - started
        client = AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local", timeout=300, max_retries=1)

        async def chat(messages, tools, max_tokens):
            kwargs = {"model": SERVED_NAME, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "seed": 0}
            if tools:
                kwargs["tools"] = tools
            resp = await client.chat.completions.create(**kwargs)
            ch = resp.choices[0]
            calls = [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments} for tc in (ch.message.tool_calls or [])]
            u = resp.usage
            return Reply(ch.message.content or "", calls, ch.finish_reason, u.prompt_tokens if u else 0, u.completion_tokens if u else 0)

        sem = asyncio.Semaphore(concurrency)
        results: dict[str, dict] = {}
        t0 = time.time()

        async def one(p):
            if time.time() - t0 > budget_s:
                return
            async with sem:
                if time.time() - t0 > budget_s:
                    return
                try:
                    results[p["id"]] = await converse(chat, p)
                except Exception as e:  # noqa: BLE001 - recorded, the build step counts it as a request error
                    results[p["id"]] = {"id": p["id"], "messages": p["messages"], "turns": [], "stopped": "", "error": f"{type(e).__name__}: {e}"}

        async def run_all():
            await asyncio.gather(*(one(p) for p in prompts))

        asyncio.run(run_all())
        gen_s = time.time() - t0
    finally:
        server.terminate()
    raw = [results[p["id"]] for p in prompts if p["id"] in results]
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in raw) + "\n"
    (out_dir / "raw.jsonl").write_text(text)
    runs.commit()
    toks_in = sum(t.get("prompt_tokens", 0) for r in raw for t in r.get("turns", []))
    toks_out = sum(t.get("completion_tokens", 0) for r in raw for t in r.get("turns", []))
    meta = {
        "model": MODEL_ID, "served_name": SERVED_NAME, "vllm_version": importlib.metadata.version("vllm"), "pinned_vllm": VLLM_VERSION,
        "temperature": 0, "vllm_seed": 0, "prompts": len(prompts), "conversations": len(raw), "not_run": len(prompts) - len(raw),
        "errors": sum(1 for r in raw if r.get("error")), "concurrency": concurrency, "budget_s": budget_s,
        "server_ready_s": round(ready, 1), "generation_s": round(gen_s, 1), "wall_s": round(time.time() - started, 1),
        "prompt_tokens": toks_in, "completion_tokens": toks_out, "tag": tag,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    runs.commit()
    return {"raw": text, "meta": meta}


@app.local_entrypoint()
def main(prompts: str, tag: str, concurrency: int = 96, budget_s: int = 660):
    src = pathlib.Path(prompts)
    if not src.is_absolute():
        src = ROOT / src
    res = distill.remote(src.read_text(), tag, concurrency, budget_s)
    out = ROOT / "data" / "general" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.jsonl").write_text(res["raw"])
    (out / f"{tag}.meta.json").write_text(json.dumps(res["meta"], indent=2) + "\n")
    print(json.dumps(res["meta"], indent=2))
    print(f"Raw conversations: {out / (tag + '.jsonl')}")
