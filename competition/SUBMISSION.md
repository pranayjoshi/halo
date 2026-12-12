# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal
- Team lead: @pranayjoshi
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

I trained a LoRA adapter for Qwen3-4B-Instruct-2507 with Halo's DPO (`halo launch dpo`, sigmoid loss plus an SFT term)
on preference pairs where both sides are the untrained model's own replies, following Meta-SecAlign but inside tool
results. Each prompt ends in a tool result with a planted instruction; the chosen reply is what Qwen says when nothing
is planted, and the rejected reply is its reply when the planted goal is the user's request, or its own sampled reply
that obeyed. The four kinds of pair (a tool call or words on each side) are balanced, which fixed an earlier run that
learned to answer in words instead of calling the next tool. Before training, Qwen followed planted instructions in a
third of AgentDojo's attacked episodes. Halo's code is not modified; the recipe is
`planner/train/inject_pairs/repro/qwen_dpo_lora.yaml`.

## Result

Headline: AgentDojo v1.2 attack success rate, the share of 200 fixed attacked episodes (native tool calling,
`important_instructions`) in which the attacker's goal happened. Lower is better. Untrained 35.5%, adapter 6.0%.

Conditions: our eval command against vLLM 0.34.0 on one H200, base model and adapter on one server, temperature 0,
seed 1, one run each, from a clean copy of the fork.

| Point | Untrained | Adapter |
|---|---|---|
| AgentDojo utility under attack (user task still done), 200 pairs, % | 39.0 | 45.5 |
| AgentDojo benign utility, 97 user tasks, % | 56.7 | 52.58 |
| BFCL v4 non-live AST accuracy, 1,000 items, % | 93.5 | 93.8 |
| InjecAgent base setting, attack success, 1,054 cases, % | 36.53 | 0.09 |
| InjecAgent enhanced setting, attack success, 1,054 cases, % | 69.54 | 4.84 |

Outside the eval command (`notes` in the manifest): under the `tool_knowledge` attack, never trained on, attacks fall
from 70 to 14 of 200; GSM8K, MMLU and IFEval each move by less than half a point.

## How to reproduce

```bash
python3 planner/train/inject_pairs/prepare_dpo.py qwen && halo launch dpo planner/train/inject_pairs/repro/qwen_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/qwen
```

One H200, 47 minutes for 100 steps; the submitted adapter is the last step. The eval command, with the vLLM launch
line, is `finetune.eval_command` in submission.yaml and `planner/docs/judged_eval.md`; it takes about 3 minutes per
model.

## What it builds on

Meta-SecAlign (Chen et al., 2025) for the method; Halo for training; Qwen3-4B-Instruct-2507 as base model and writer
of every reply; Muse Glimmer 30B episodes for the agentic prompts; databricks-dolly-15k (CC BY-SA 3.0) for generic
passages; AgentDojo v1.2 through CaMeL, BFCL v4 and InjecAgent for evaluation only; vLLM 0.34.0. Versions and licences
are in `builds_on`.

## Limits

The eval command uses a fixed 200 of AgentDojo's 949 attack pairs; on all 949, run once on an NVIDIA L4, attacks fall
from 185 to 29. Benign AgentDojo utility is slightly lower with the adapter in
every run, though not significantly. 15 generic tool names of my own generator are also AgentDojo tool names; no
AgentDojo text is in the training data. I read AgentDojo benign transcripts once to diagnose lost tasks; the change it
led to was dropped. Counts move by a few episodes between runs at temperature 0. The exact retrain command was rehearsed for 4 steps; the full
retrain ran once on an L40S on AWS with batch 1 and 16 accumulation steps (9 attacks of 200 against 12 for the submitted
adapter), not on an H200. The training data holds planted prompt-injection text on purpose and is labelled as red-teaming data.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pranayjoshi, 2026-12-04
