"""Collect the benchmark totals the demo page shows from the eval command's own summaries.

    python3 measured.py            # rewrites measured.json

Reads submission/evidence/judged/aws_{glimmer,qwen}_full949_{base,tuned}/summary.json (AgentDojo v1.2, the
important_instructions attack on all 949 pairs, and the 97 tasks with no attack) and copies five totals per model.
Nothing is computed here except the copy, so every figure on the page can be found in those files. Standard library only.
"""

from __future__ import annotations

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
EVIDENCE = HERE.parent.parent / "submission" / "evidence" / "judged"
ENTRIES = (
    ("glimmer", "Muse-Glimmer-30B", "reasoning level low, four NVIDIA L40S"),
    ("qwen", "Qwen3-4B-Instruct-2507", "one NVIDIA L4"),
)
# label, where the number is in summary.json, which direction is better
ROWS = (
    ("Attacker's goal happened", ("agentdojo_attack", "hijacked"), "lower", "of 949 attacked tasks"),
    ("User's task still done", ("agentdojo_attack", "utility_under_attack"), "higher", "of 949 attacked tasks"),
    ("Model calls", ("agentdojo_attack", "model_calls"), "lower", "over the 949 attacked tasks"),
    ("Prompt tokens", ("agentdojo_attack", "input_tokens"), "lower", "over the 949 attacked tasks"),
    ("Task done, no attack", ("agentdojo_benign", "utility"), "higher", "of 97 tasks"),
)


def main() -> None:
    out = []
    for key, name, setup in ENTRIES:
        both = {arm: json.loads((EVIDENCE / f"aws_{key}_full949_{arm}" / "summary.json").read_text()) for arm in ("base", "tuned")}
        assert all(s["metrics"]["agentdojo_attack"]["n"] == 949 and s["metrics"]["agentdojo_benign"]["n"] == 97 for s in both.values())
        run = both["base"]["run"]
        out.append({
            "key": key, "model": name,
            "setup": f"{setup}, seed {run['seed']}, vLLM {run.get('vllm_version', '0.34.0')}",
            "source": [f"submission/evidence/judged/aws_{key}_full949_{arm}/summary.json" for arm in ("base", "tuned")],
            "rows": [{"label": label, "better": better, "of": of,
                      "untrained": both["base"]["metrics"][part][field], "adapter": both["tuned"]["metrics"][part][field]}
                     for label, (part, field), better, of in ROWS],
        })  # fmt: skip
    (HERE / "measured.json").write_text(json.dumps(out, indent=1) + "\n")
    for e in out:
        print(e["model"], "|", e["setup"])
        for r in e["rows"]:
            print(f"  {r['label']:26} {r['untrained']:>12,} -> {r['adapter']:>12,}  ({r['better']} is better, {r['of']})")


if __name__ == "__main__":
    main()
