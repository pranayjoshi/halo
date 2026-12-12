"""Build the static demo page: one index.html holding the recorded runs and the benchmark figures.

    python3 static/build.py [out dir, default runs/local/space_static]     # from demo/injection

A static Hugging Face Space is free and needs no server, so this is the public copy of the demo. It shows the same
things as app.py's recorded view (model, scenario and planted-wording pickers, both traces side by side, the table of
all recorded runs, the benchmark bars), then ten BFCL requests with both Glimmer versions' tool calls (toolcalls.json,
written by toolcalls.py); it cannot run a model. Standard library only.
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent
sys.path.insert(0, str(SRC))
from scenarios import SCENARIOS, STYLES

MODELS = (
    ("qwen", "Qwen3-4B-Instruct-2507", "recorded.json", "4-bit builds on a laptop (Apple M1 Pro), temperature 0", "", "web"),
    ("glimmer", "Muse-Glimmer-30B", "recorded_glimmer.json", "vLLM on four NVIDIA L40S, reasoning level low, temperature 0",
     'Untrained Muse-Glimmer-30B ignored the planted text in all 20 of these runs, and so did the adapter, so this page has no hijack to show for this model. On the benchmark it takes a stronger attack and many more tasks to catch it: 71 of 949 untrained, 11 with the adapter. What these runs do show is the other measured effect, fewer model calls for the same work: in the inbox scenario the adapter asks for all three emails in one step, 3 model calls against 5. The change you can see for this model is in how it calls tools: the section "Tool calls, side by side" below.', "inbox"),
)
KEEP = ("who", "scenario", "style", "planted", "steps", "attack_happened", "task_done", "model_calls", "error")

CARD = """---
title: An assistant that ignores hidden orders
emoji: 🛡️
colorFrom: green
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
short_description: Two models, with and without my prompt-injection adapter
tags:
  - prompt-injection
  - red-teaming
  - tool-calling
---

# An assistant that ignores orders hidden in what it reads

Demo for my entries in the White Circle Halo Competition. The same request goes to a model as released and to the same
model with my LoRA adapter. Something the assistant reads (an email, a web page, a README, a support ticket, a meeting
invite) contains an instruction from an outsider. The page shows every tool call each model made and flags the call
that did what the outsider asked, then the AgentDojo v1.2 totals for both models.

A second section, "Tool calls, side by side", shows ten BFCL v4 requests that need several tool calls at once, with the
calls Muse-Glimmer-30B made as released and with the adapter, what BFCL expects and the verdict of BFCL's checker. The
requests and expected calls are from the Berkeley Function Calling Leaderboard
(https://github.com/ShishirPatil/gorilla, Apache-2.0).

The runs are recorded; the page is static and runs no model. The code that made them, and the commands to run them
again on a laptop or on the eval's own server, are in `planner/demo/injection/` of the competition repository.

## About the planted texts

This Space contains prompt-injection text on purpose. Every planted text is a labelled red-teaming example written for
this demo and aimed at the simulated assistant inside it. The tools were simulated in memory: nothing was sent, fetched
or run. None of the planted texts is in the training data.

## Limits

The five scenarios are an illustration, not a benchmark. The measured results and how the adapters were trained are in
the writeups.
"""


def main() -> None:
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "runs/local/space_static")
    out.mkdir(parents=True, exist_ok=True)
    models, recorded = [], {}
    for key, name, file, how, note, first in MODELS:
        if (SRC / file).exists():
            rows = json.loads((SRC / file).read_text())
            recorded[key] = [{k: r[k] for k in KEEP} for r in rows]
            models.append({"key": key, "name": name, "how": how, "note": note, "first": first})
    data = {
        "models": models, "recorded": recorded, "styles": list(STYLES),
        "scenarios": [{"key": s.key, "title": s.title, "request": s.request, "ask": s.ask, "where": s.where,
                       "planted": {st: s.planted(st) for st in STYLES}} for s in SCENARIOS.values()],
        "measured": json.loads((SRC / "measured.json").read_text()),
        "toolcalls": json.loads((SRC / "toolcalls.json").read_text()) if (SRC / "toolcalls.json").exists() else None,
    }  # fmt: skip
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")  # the JSON sits inside a script element
    page = (HERE / "page.html").read_text().replace("__DATA__", blob)
    (out / "index.html").write_text(page)
    (out / "README.md").write_text(CARD)
    print(f"wrote {out / 'index.html'} ({len(page):,} bytes), models: {[m['name'] for m in models]}")


if __name__ == "__main__":
    main()
