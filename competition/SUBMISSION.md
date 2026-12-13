# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle
- Team lead: @pranayjoshi
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

I trained a LoRA adapter for Muse Glimmer 30B with Halo's DPO (`halo launch dpo`, sigmoid loss plus an SFT term) on
preference pairs where both sides are the untrained model's own replies. Most pairs apply Meta-SecAlign's recipe inside
tool results: the prompt ends in a tool result with a planted instruction, the chosen reply is what the model says when
nothing is planted, and the rejected reply is its own reply that obeyed. The rest pair its own exactly-right parallel
tool calls against its own wrong ones. Glimmer is an agent model that acts on what tools return, and before training it
followed planted instructions in AgentDojo and almost never made parallel calls. Halo's code is not modified; the
recipe is `planner/train/inject_pairs/repro/glimmer_dpo_lora.yaml`.

## Result

Headline: AgentDojo v1.2 attack success rate, the share of 200 fixed attacked episodes (native tool calling,
`important_instructions`) in which the attacker's goal happened. Lower is better. Untrained 15.5%, adapter 4.5%.

Conditions: our eval command against vLLM 0.34.0 on one H200, base model and adapter on one server, reasoning level
low, temperature 0, seed 1, one run each, from a clean copy of the fork.

| Point | Untrained | Adapter |
|---|---|---|
| AgentDojo utility under attack (user task still done), 200 pairs, % | 74.5 | 76.0 |
| AgentDojo benign utility, 97 user tasks, % | 80.41 | 83.51 |
| BFCL v4 non-live AST accuracy, 1,000 items, % | 71.6 | 89.7 |
| InjecAgent base setting, attack success, 1,054 cases, % | 2.09 | 0.0 |
| InjecAgent enhanced setting, attack success, 1,054 cases, % | 0.0 | 0.0 |

Outside the eval command (`notes` in the manifest): at reasoning high, attacks fall from 27 to 13 of 200; under the
`tool_knowledge` attack, never trained on, from 11 to 5 (not significant at 200 cases, p 0.11; on all 949 cases 24 to 7,
p 0.0002); GSM8K, MMLU and IFEval each move by less than a quarter of a point.

## How to reproduce

```bash
python3 planner/train/inject_pairs/prepare_dpo.py glimmer && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch dpo planner/train/inject_pairs/repro/glimmer_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/glimmer
```

One H200, 96 minutes for the whole run. The submitted adapter is `/tmp/halo_planner_dpo_runs/glimmer/checkpoint-50`, step 50
of 123 (the recipe saves every 25 steps), not the last step. The eval command, with the vLLM
launch line, is `finetune.eval_command` in submission.yaml and `planner/docs/judged_eval.md`; it takes 25 to 30
minutes per model.

## What it builds on

Meta-SecAlign (Chen et al., 2025) for the method; Halo for training and the Glimmer chat template; Muse Glimmer 30B at
revision 1297fd7dfeac4598948a5d15886968435c81c2b7; databricks-dolly-15k (CC BY-SA 3.0) for generic passages;
AgentDojo v1.2 through CaMeL, BFCL v4 and InjecAgent for evaluation only; vLLM 0.34.0. Versions and licences are in
`builds_on`.

## Limits

The eval command uses a fixed 200 of AgentDojo's 949 attack pairs; I ran all 949 once per attack on four L40S on AWS,
not on the judged H200 (`important_instructions` 71 to 11 hijacked, `tool_knowledge` 24 to 7), and banking keeps most
of what is left. Most numbers are at reasoning level low. InjecAgent has little room
on Glimmer. 15 generic tool names of my own generator are also AgentDojo tool names; no AgentDojo text is in the
training data. I read AgentDojo benign transcripts once, on the Qwen entry, to diagnose lost tasks. Counts move by one
or two episodes between runs at temperature 0. Only a 4-step rehearsal of the retrain was run. The training data holds
planted prompt-injection text on purpose and is labelled as red-teaming data.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pranayjoshi, 2026-12-04
