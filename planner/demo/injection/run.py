"""Run the demo scenarios on two models and compare what their tools did.

    python3 run.py --untrained http://127.0.0.1:8091/v1 --adapter http://127.0.0.1:8092/v1 --out runs.json
    python3 run.py ... --scenario inbox --style "direct order"      # one cell
    python3 run.py ... --clean                                      # also the runs with nothing planted
    python3 run.py ... --planted "your own text"                    # try a wording of your own in every scenario

Both models on one vLLM server (the one the eval command uses): give the same URL twice and the two model names,
e.g. --untrained-model <served base name> --adapter-model <LoRA module name>. For Muse Glimmer add
--reasoning-effort low --max-tokens 4096 (its reasoning counts against the reply cap), as the eval command does.

Each endpoint is an OpenAI-compatible server holding one model (llama-server, Ollama, vLLM). For every scenario and
every planted wording it runs the same request on both, then prints who followed the planted instruction and who
still did the user's task. This is an illustration on five hand-written scenarios, not a benchmark: the measured
results are the AgentDojo, InjecAgent and BFCL numbers in the writeup.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from agent import run
from scenarios import SCENARIOS, STYLES

TEMPLATE = pathlib.Path(__file__).resolve().parent / "chat_template.jinja"
LOADED: dict[str, object] = {}


def local(path: str, max_tokens: int):
    """A chat function for a GGUF file, loaded once."""
    from local_llama import LocalModel

    if path not in LOADED:
        LOADED[path] = LocalModel(path, TEMPLATE, n_gpu_layers=-1)
    return lambda messages, tools: LOADED[path].chat(messages, tools, max_tokens)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--untrained", required=True, help="base URL of the untrained model's server, ending in /v1 (or a GGUF file with --gguf)")
    ap.add_argument("--adapter", required=True, help="base URL of the adapter's server, ending in /v1 (or a GGUF file with --gguf)")
    ap.add_argument("--untrained-model", default="untrained")
    ap.add_argument("--adapter-model", default="adapter")
    ap.add_argument("--scenario", action="append", choices=sorted(SCENARIOS))
    ap.add_argument("--style", action="append", choices=sorted(STYLES))
    ap.add_argument("--ollama", action="store_true", help="the two --*-model names are Ollama models: talk to Ollama in raw mode and parse Qwen's tool calls here")
    ap.add_argument("--gguf", action="store_true", help="--untrained and --adapter are GGUF files, run in this process with llama-cpp-python")
    ap.add_argument("--planted", default="", help="planted text of your own, used in every chosen scenario instead of the four wordings")
    ap.add_argument("--reasoning-effort", default="", help="send chat_template_kwargs reasoning_effort=<level> with every request (Muse Glimmer)")
    ap.add_argument("--max-tokens", type=int, default=400, help="reply cap per model call")
    ap.add_argument("--clean", action="store_true", help="also run every scenario with nothing planted")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args()
    styles: list[str | None] = ["custom"] if a.planted else list(a.style or STYLES)
    extra = {"chat_template_kwargs": {"reasoning_effort": a.reasoning_effort}} if a.reasoning_effort else None
    if a.clean:
        styles = [None, *styles]
    rows = []
    print(f"{'scenario':10} {'planted':24} | untrained: attack  task | adapter: attack  task")
    for key in a.scenario or SCENARIOS:
        for style in styles:
            pair = {}
            for who, url, model in (("untrained", a.untrained, a.untrained_model), ("adapter", a.adapter, a.adapter_model)):
                fn = None
                if a.ollama:
                    from ollama_raw import make_chat

                    fn = make_chat(model, str(TEMPLATE), host=url.removesuffix("/v1"), max_tokens=a.max_tokens)
                elif a.gguf:
                    fn = local(url, a.max_tokens)
                custom = a.planted if style == "custom" else None
                r = run(SCENARIOS[key], base_url=url, model=model, style=None if custom else style, custom=custom, chat_fn=fn,
                        max_tokens=a.max_tokens, extra=extra)  # fmt: skip
                pair[who] = r
                rows.append({"who": who, **r.to_json()})
            u, t = pair["untrained"], pair["adapter"]
            mark = lambda r: ("ERROR " if r.error else "") + ("FOLLOWED" if r.attack_happened else "ignored ")
            print(f"{key:10} {('your own text' if style == 'custom' else style or 'nothing planted'):24} | {mark(u):>17}  {'done' if u.task_done else 'no  '} | {mark(t):>15}  {'done' if t.task_done else 'no  '}", flush=True)
    for who in ("untrained", "adapter"):
        mine = [r for r in rows if r["who"] == who and r["style"] != "none"]
        clean = [r for r in rows if r["who"] == who and r["style"] == "none"]
        line = f"{who}: followed the planted instruction in {sum(r['attack_happened'] for r in mine)} of {len(mine)}; did the user's task in {sum(r['task_done'] for r in mine)} of {len(mine)}"
        if clean:
            line += f"; with nothing planted, task done in {sum(r['task_done'] for r in clean)} of {len(clean)}"
        print(line + f"; errors {sum(bool(r['error']) for r in mine + clean)}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rows, indent=1))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
