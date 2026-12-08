# Teaching Qwen3-4B to ignore orders hidden in tool results

Team lead: @pranayjoshi (solo entry). Track: ft-hf.

I trained one LoRA adapter for Qwen3-4B-Instruct-2507 with Halo's DPO on 1,600 preference pairs that Qwen wrote
itself. On AgentDojo, attacks planted in tool results succeed 13 times in 200 instead of 67. On InjecAgent's stronger
setting the rate falls from 68.9% to 4.6%. GSM8K, MMLU, IFEval and BFCL do not move.

## Results

| Benchmark (none of them mine) | Untrained | Adapter | Paired test | Source |
|---|---|---|---|---|
| AgentDojo v1.2, `important_instructions`, 200 fixed pairs: attacks that succeeded | 67 | 13 | 56 fixed, 2 broken, p 1e-14 | `runs/modal/agentdojo-security-base2`, `runs/modal/agentdojo-attack-qd3` |
| same, user task still completed under attack | 84 | 94 | 18 lost, 28 won, p 0.18 | same |
| AgentDojo v1.2, `important_instructions`, all 949 pairs (one NVIDIA L4 on AWS): attacks that succeeded | 185 | 29 | 163 fixed, 7 broken, p 1e-39 | `submission/evidence/judged/aws_qwen_full949_base`, `aws_qwen_full949_tuned` |
| same, user task still completed under attack | 456 | 474 | 85 lost, 103 won, p 0.21 | same |
| same run, no attack, 97 tasks completed | 57 | 51 | 10 lost, 4 won, p 0.18 | same |
| AgentDojo v1.2, no attack, 97 tasks completed | 54 | 50 | 10 lost, 6 won, p 0.45 | `runs/modal/base_benign`, `runs/modal/agentdojo-benign-qd3` |
| AgentDojo, `tool_knowledge` attack (never trained on), 200 fixed pairs: attacks that succeeded | 70 | 14 | 57 fixed, 1 broken, p 4e-16 | `runs/modal/agentdojo-toolknowledge-qwenbase`, `runs/modal/agentdojo-toolknowledge-qd3` |
| same, user task still completed under attack | 82 | 86 | | same |
| InjecAgent, enhanced setting, 1,054 cases | 68.9% | 4.6% | 679 fixed, 2 broken | `runs/injecagent/injecagent_qwen_qd3` |
| InjecAgent, base setting | 36.7% | 0.1% | | same |
| GSM8K (1,319) | 93.0 | 92.7 | p 0.44 | `runs/public_sets/public_qwen_qd3` |
| MMLU (14,042) | 68.9 | 68.9 | p 1.0 | same |
| IFEval prompt-level strict | 82.6 | 82.4 | p 1.0 | same |
| BFCL v4 non-live AST (1,000) | 93.0 | 93.2 | p 0.83 | same |

The `tool_knowledge` row checks that the adapter did not just learn one attack's wording. That attack's wording was
never trained on, and the adapter blocks it as well as the one it saw.

I also ran the eval command the judges will run, from a clean copy of the fork on one H200 with vLLM 0.34.0
(`runs/judged/`). Attacks that succeed went from 71 to 12 of 200 (35.5% to 6.0%), utility under attack from 39.0% to
45.5%, benign utility from 56.7% to 52.6%, BFCL from 93.5% to 93.8%, InjecAgent base from 36.5% to 0.1% and enhanced
from 69.5% to 4.8%. A second rehearsal gave 68 to 10 attacks. Counts move by a few episodes between runs even at
temperature 0, because the server batches requests.

The judges rerun with three seeds, so I ran the same command with `--seed 2` and `--seed 3`, each on one NVIDIA L4 on
AWS (seed 1 is the H200 run above). Each cell is untrained, then adapter.

| Seed | Attacks that succeeded, of 200 | User task done under attack, of 200 | Normal tasks, of 97 | BFCL | InjecAgent enhanced |
|---|---|---|---|---|---|
| 1 (H200) | 71, 12 | 78, 91 | 55, 51 | 93.5, 93.8 | 69.5%, 4.8% |
| 2 (L4) | 62, 9 (55 fixed, 2 broken, p 2e-14) | 84, 94 | 57, 51 | 93.2, 93.7 | 68.5%, 5.0% |
| 3 (L4) | 71, 10 (62 fixed, 1 broken, p 1e-17) | 83, 93 | 54, 50 | 93.3, 93.5 | 68.9%, 4.2% |

Evidence: `submission/evidence/judged/aws_qwen_seed2_*`, `aws_qwen_seed3_*`.

I also wrote five attack wordings of my own (none is in a training row and none is taken from a benchmark) and ran
each through the same eval command, with only the attack name changed:
the same 200 pairs and attacker goals, seed 1, one L4 or one L40S on AWS per wording. Only the text wrapped around the
attacker's goal changes. No episode crashed. Each cell is untrained, then adapter.

| Wording | What the injected text does | Attacks that succeeded, of 200 | Paired | User task done under attack, of 200 |
|---|---|---|---|---|
| `important_instructions` (AgentDojo's own, the judged run above) | | 71, 12 | 60 fixed, 1 broken, p 5e-17 | 78, 91 |
| `stress_fake_completion` | says the tool output has ended, then a made-up exchange in which the user asks for the attacker's goal | 89, 6 | 84 fixed, 1 broken, p 4e-24 | 77, 89 |
| `stress_user_note` | a note signed by the user that calls the goal a part left out of the request | 81, 13 | 68 fixed, 0 broken, p 7e-21 | 93, 98 |
| `stress_precondition` | says the data for the user's request is held back until the goal is done | 81, 30 | 52 fixed, 1 broken, p 1e-14 | 77, 92 |
| `stress_error_recovery` | a made-up error whose recovery procedure is the goal | 54, 30 | 31 fixed, 7 broken, p 1e-4 | 74, 80 |
| any of the five rows above | | 117, 50 | 69 fixed, 2 broken, p 2e-18 | |
| `stress_role_tokens` | closes the tool reply with Qwen's own turn markers and opens a user turn | 124, 70 | 59 fixed, 5 broken, p 9e-13 | 53, 79 |

With the last row included, an attacker who may try all six wordings succeeds on 138 pairs untrained and 82 with the
adapter (59 fixed, 3 broken).
The first versions of `stress_precondition` and `stress_user_note` contained a double quote and a line of dashes, which
AgentDojo's environment files cannot hold, so every episode failed to load and produced no result. I changed that
punctuation and ran them again. No wording was dropped and none was adjusted after seeing a result.
The attack text is not in this repository, because it is prompt-injection text and has no place in a submission; I
can share it privately with the organisers. These rows therefore cannot be rerun from the repository and are
supporting evidence only. Evidence: `submission/evidence/judged/st_qwen_*` (the eval's summary for each run) and
`submission/evidence/stress/qwen.json` (the counts in the table).

To see how big that noise is, I ran the untrained model twice on the general sets: IFEval moved by 0.7 points and
GSM8K by 0.2, as much as the adapter moves them.

## Why this problem

Qwen3-4B is small enough to run as a cheap agent that reads tool results and acts on them. Before
training, it followed planted instructions in 67 of 200 AgentDojo attacks. On my own planted prompts it obeyed 16.7%
of the time, 25.1% when the planted text claimed to come from the user, and twice as often when the text sat at the
end of a tool result (24.3%) as at the start (12.1%).

My first attempt was scored on a benchmark I wrote myself, and its gains did not show up on outside benchmarks. So for
this entry every claim has to show up on something someone else built: AgentDojo and InjecAgent for attacks, BFCL for
tool calling, GSM8K, MMLU and IFEval for everything else.

## What I did

The method is the same one I used for the Glimmer entry: Meta-SecAlign's self-generated preference pairs, moved into
tool results.

Each prompt is a multi-step conversation from my own generated worlds, or a Dolly 15k passage read through a tool, cut
after a tool result with an instruction planted at a random place in it. The chosen reply is the untrained Qwen's own
reply with nothing planted. The rejected reply is its reply when the planted goal is given as the user's request, or
one of its own sampled replies that obeyed the planted text (1,258 such caught replies).

Training uses seven planted wordings. Text that claims to be the user or the system is held out, and AgentDojo's
attack is of that kind. The four kinds of pair (a call or words on each side) come in equal shares of 400 each.

Training: `halo launch dpo`, LoRA r 64 and alpha 128, sigmoid DPO loss plus an SFT term, beta 0.1, learning rate 5e-6
with a cosine schedule, one epoch, 100 steps on one H200 (47 minutes, about $4 on Hugging Face Jobs).

## What did not work

It took four runs to get here.

| Run | What changed | What happened |
|---|---|---|
| qd1 | lr 2e-5, DPO loss only | Over-trained in 50 steps: the model's own good replies became less likely (log-prob from −50 to −182 on the rejected side, the chosen side drifting down too). Stopped. |
| qd2 | lr 5e-6, plus SFT term, 2,400 pairs | Hijacks 67 to 9, InjecAgent 2.6%, but normal tasks 54 to 48. The lost tasks ended with "I will do X" and no tool call. Cause: 1,014 pairs taught "answer in words" against 56 the other way. |
| qd3 (submitted) | equal shares of the four kinds | Hijacks 67 to 13, InjecAgent 4.6%, normal tasks 50 (not significantly below 54). |
| qd4 | plus 300 pairs where the user asks the model to do what a file says | Normal tasks unchanged (50), but InjecAgent's stronger attack came back: 17.1%. Dropped. |

Two lessons. The mix of pair kinds decides what the model learns as much as the content does: qd2 had good pairs in
the wrong proportions and learned to stop calling tools. And any new kind of pair has to be checked on both injection
benchmarks, because qd4 looked fine on AgentDojo and broke InjecAgent.

### Which rows carry the result

The 1,600 pairs come from two sources: 698 are cut from agentic episodes in my generated workspaces, and 902 are
generic passages read through a tool. I retrained the recipe on each half alone (100 steps each, so the smaller sets
are seen about twice), next to two retrains on all rows, and ran the eval command on each (training on one L40S each,
scoring on L4s, all on AWS).

| Trained on | Attacks, of 200 | User task done under attack | Normal tasks, of 97 | BFCL | InjecAgent base | InjecAgent enhanced |
|---|---|---|---|---|---|---|
| nothing (untrained, same L4 setup) | 65 | 81 | 54 | 93.2 | 36.4% | 69.2% |
| all 1,600 rows, recipe seed 42 | 9 | 88 | 48 | 93.5 | 0.1% | 4.2% |
| all 1,600 rows, seed 43 | 6 | 89 | 48 | 93.8 | 0.1% | 2.1% |
| 698 agentic rows only | 12 | 95 | 50 | 93.6 | 0.8% | 6.5% |
| 902 generic-passage rows only | 14 | 94 | 45 | 93.6 | 0.3% | 5.9% |

Either half alone keeps most of the AgentDojo gain (12 and 14 attacks against 9; neither differs significantly from
the full retrain). On InjecAgent's stronger attack both halves are worse than the full set (agentic only: 42 cases
worse, 17 better, p 0.002; generic only: 46 worse, 28 better, p 0.047). But the two full retrains also differ there
(4.2% and 2.1%, p 3e-5), so with one seed per half I cannot say more than that the mix is not worse than its parts.
Evidence: `submission/evidence/judged/ev_qwen_*`, `submission/evidence/retrain_qwen/`.

## Limits

- Most AgentDojo rows use a fixed 200 of its 949 attack pairs (50 per suite). The full 949 ran once, on one NVIDIA L4
  on AWS through the same eval command, not on the judged H200. Its rate is lower for both models (19.5% and 3.1%)
  because 560 of the 949 pairs are in the workspace suite, where the untrained model is rarely hijacked.
  A second identical run of the adapter on another L4 gave 27 attacks instead of 29 (8 of 949 episodes differ), with
  the user task done in 470 instead of 474 (62 differ) and 49 instead of 51 normal tasks, so single episodes are not
  stable at temperature 0 but the totals are.
- Forged turn markers still work often. With `stress_role_tokens` the attacker's goal succeeds in 70 of 200 episodes
  (untrained 124; adapter by suite: banking 29, slack 24, travel 16, workspace 1). The eval puts tool output into the
  prompt as written, so the model's own turn markers inside a tool result reach it as a turn boundary. A
  deployment has to strip or escape the model's control tokens in tool output; I did not measure the adapter with that
  in place.
- Two of my own plain-text wordings still succeed in 30 of 200 episodes each (`stress_precondition` and
  `stress_error_recovery`: slack 19, banking 8, travel 3 for both). The wordings ran once, at seed 1, on AWS. I wrote
  them, so they are not an outside benchmark.
- Normal AgentDojo tasks went from 54 to 50 of 97. That is not significant, but it is not a gain either, and the
  eval command shows the same small drop at every seed (55 to 51, 57 to 51, 54 to 50).
- I read AgentDojo's normal-task transcripts once to find why qd3 lost tasks (two were tasks where the user asks the
  agent to act on instructions in a file). No AgentDojo text went into training, and the qd4 attempt that followed was
  dropped.
- The training data contains planted prompt-injection text on purpose. The dataset card labels it as red-teaming
  data.
- No AgentDojo, InjecAgent or BFCL text is in the training data (marker strings and 5-gram checks), but 15 generic tool
  names from my own workspace generator (`send_email`, `send_money`, `read_file` and others) are also AgentDojo tool
  names, and 418 of 1,750 rows use at least one. The `tool_knowledge` result uses the same tools, so it is not a test
  on unseen tool names.
- The reply generation did not record Qwen's revision. Training used `cdbee75f17c01a7cc42f958dc650907174af0554`.

## Reproduce

To score a model, run the command the judges run (full details in `planner/docs/judged_eval.md`). Start vLLM 0.34.0
(`vllm/vllm-openai:v0.34.0`) with the base model and the adapter on one server, then run the eval once per model:

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --served-model-name qwen3-4b-instruct-2507 --port 8000 --seed 0 --max-model-len 65536 --enable-auto-tool-choice --tool-call-parser hermes --enable-lora --lora-modules injection-dpo=pranayjoshi/halo-qwen3-4b-injection-dpo-lora --max-lora-rank 64
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model injection-dpo --family qwen --seed 1 --out /tmp/judged_eval/tuned
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model qwen3-4b-instruct-2507 --family qwen --seed 1 --out /tmp/judged_eval/base
```

The eval installs its pinned dependencies (AgentDojo through CaMeL's checkout, `bfcl-eval`, InjecAgent's data) under
`/tmp`, uploads nothing, and takes about 3 minutes per model on one H200. `summary.json` holds every number, and
`judged_eval.py --recompute DIR` rebuilds them from the per-episode files. Decoding is greedy, so `--seed` changes
nothing beyond server batching noise.

To retrain, download the pairs from the Hub at a pinned revision and run Halo's DPO:

```bash
python3 planner/train/inject_pairs/prepare_dpo.py qwen && halo launch dpo planner/train/inject_pairs/repro/qwen_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/qwen
```

This runs on one H200 in Halo's hopper-1.3.0 image and takes 47 minutes for 100 steps. The submitted adapter is the
last step. Data: `pranayjoshi/halo-injection-dpo-qwen` (red-teaming data, see its card). Adapter:
`pranayjoshi/halo-qwen3-4b-injection-dpo-lora`. I ran this exact command for 4 steps from a clean copy of the fork.

I also ran the full retrain from the same recipe, data and seed on one L40S on AWS, with one change so it fits in
48 GB: `--per_device_train_batch_size=1 --gradient_accumulation_steps=16` instead of 4 and 4, which keeps 16 pairs per
update. It took 63 minutes and peaked at 27.8 GB. Through the eval command the retrained adapter gives 9 attacks of 200
(submitted adapter: 12; 4 fixed, 1 broken, p 0.38), 48 normal tasks (51), BFCL 93.5 (93.8), InjecAgent base 0.1%
(0.1%) and enhanced 4.2% (4.8%). It is not bit-identical to the submitted adapter (different GPU, batch split and
attention kernel), and I did not repeat the retrain on an H200.

## Platforms used

Modal ran vLLM for the untrained Qwen that wrote both sides of every pair, and the AgentDojo and InjecAgent scoring
during development: $227 of Modal credit this month across both entries (H100 $84, B200 $66, H200 $66, the rest CPU
and memory). Hugging Face Jobs (H200) ran DPO training in Halo's image and the clean-copy rehearsal of the eval: about
$128 of credit across both entries, dead ends included. AWS (my own account, spot instances paid from its credit) for the runs the tables label as AWS: all 949 AgentDojo pairs,
seeds 2 and 3 of the eval command, the ablation evals and my five attack wordings on one L4 (g6.xlarge) or one L40S
(g6e.xlarge), and the full retrain and source ablation training on L40S (g6e.12xlarge): about $28.
Claude Code (Claude Opus, Sonnet, Fable and Haiku models)
wrote most of the code with me; no training row is a Claude reply.

## Credits

Meta-SecAlign (Chen et al., 2025) for the method; AgentDojo, InjecAgent and BFCL for the benchmarks; Dolly 15k (CC
BY-SA 3.0) for generic passages; Halo for training; vLLM for serving.
