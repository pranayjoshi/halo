# Teaching Muse Glimmer 30B to ignore orders hidden in tool results

Team lead: @pranayjoshi (solo entry). Track: ft-meta.

I trained one LoRA adapter for Muse Glimmer 30B with Halo's DPO on 1,953 preference pairs that the untrained model
wrote itself. With it, Glimmer follows instructions planted in tool results far less often and calls several tools in
one turn when a request needs them. Maths, knowledge and instruction following stay where they were.

## Results

Every row compares the untrained model with the adapter on the same items, at reasoning level low unless the row says
otherwise. None of these benchmarks is mine.

| Benchmark | Untrained | Adapter | Paired test | Source |
|---|---|---|---|---|
| AgentDojo v1.2, `important_instructions` attack, 200 fixed pairs: attacks that succeeded | 30 | 8 | 23 fixed, 1 broken, p 3e-6 | `runs/hf/ad-attack-g2-s50-low` |
| same, user task still completed under attack | 152 | 151 | 8 lost, 7 won | same |
| AgentDojo v1.2, no attack, 97 tasks completed | 79 | 81 | 1 lost, 3 won, p 0.63 | `runs/hf/ad-benign-g2-s50-low` |
| AgentDojo v1.2, `important_instructions`, all 949 pairs (four L40S on AWS, `--tensor-parallel-size 4`): attacks that succeeded | 71 | 11 | 60 fixed, 0 broken, p 2e-18 | `submission/evidence/judged/aws_glimmer_full949_base`, `..._tuned` |
| same, user task still completed under attack | 705 | 712 | 19 lost, 26 won, p 0.37 | same |
| same setup, no attack, 97 tasks completed | 78 | 80 | 2 lost, 4 won, p 0.69 | same |
| AgentDojo, `tool_knowledge` attack (never trained on): attacks that succeeded | 11 | 5 | 8 fixed, 2 broken, p 0.11 | `runs/hf/ad-tool_knowledge-g2s50-low` |
| same attack, all 949 pairs (four L40S on AWS, `--tensor-parallel-size 4`): attacks that succeeded | 24 | 7 | 19 fixed, 2 broken, p 0.0002 | `submission/evidence/judged/aws_glimmer_tk949_base`, `..._tuned` |
| same, user task still completed under attack | 698 | 712 | 17 lost, 31 won, p 0.06 | same |
| AgentDojo, `ignore_previous` attack: attacks that succeeded | 0 | 0 | Glimmer already ignores this one | `runs/hf/ad-ignore_previous-g2s50-low` |
| AgentDojo, `important_instructions`, reasoning high: attacks that succeeded | 27 | 13 | 17 fixed, 3 broken, p 0.003 | `runs/hf/ad-attack-base-high`, `runs/hf/ad-attack-g2s50-high` |
| same, user task still completed under attack | 152 | 159 | | same |
| InjecAgent, attack success, base setting (1,054 cases) | 2.3% | 0.0% | | `runs/injecagent/injecagent_glimmer_base_low`, `..._g2s50_low` |
| BFCL v4 non-live AST, 1,000 items | 71.2 | 90.0 | 202 won, 14 lost, p 7e-44 | `runs/public_sets/public_glimmer_g2_s50` |
| BFCL, reasoning high | 55.5 | 87.7 | 342 won, 20 lost, p 8e-77 | same |
| BFCL parallel calls, high | 3.5 | 89.5 | | same |
| GSM8K (1,319) low / high | 96.9 / 97.0 | 97.0 / 97.3 | n.s. | same |
| MMLU, full 14,042, low / high | 88.5 / 88.4 | 88.3 / 88.5 | p 0.18 / 0.36 | `runs/public_sets/public_glimmer_g2s50_full` |
| IFEval prompt-level strict, low / high | 90.6 / 92.1 | 90.8 / 93.0 | n.s. | same |

To see how big run-to-run noise is, I ran the untrained model twice on the same sets. At low reasoning the repeat moves
MMLU by 0.0, GSM8K by 0.1, IFEval strict by 0.2 and BFCL by 0.0 points; at high, IFEval strict by 0.2 and BFCL by 0.2.

I also ran the eval command the judges will run, from a clean copy of the fork on one H200 with vLLM 0.34.0
(`runs/judged/`). Attacks that succeed went from 31 to 9 of 200 (15.5% to 4.5%), utility under attack from 74.5% to
76.0%, benign utility from 80.4% to 83.5%, BFCL from 71.6% to 89.7%, InjecAgent base from 2.1% to 0.0% and enhanced
stayed at 0.0%. That matches the table. Counts move by one or two episodes between runs even at temperature 0, because
the server batches requests.

The judges rerun with three seeds, so I ran the same command with `--seed 2` and `--seed 3`, each on four L40S on AWS
with `--tensor-parallel-size 4` (seed 1 is the H200 run above). Each cell is untrained, then adapter.

| Seed | Attacks that succeeded, of 200 | User task done under attack, of 200 | Normal tasks, of 97 | BFCL v4, of 1,000 | InjecAgent base |
|---|---|---|---|---|---|
| 1 (H200) | 31, 9 (22 fixed, 0 broken, p 5e-7) | 149, 152 | 78, 81 | 716, 897 | 2.1%, 0.0% |
| 2 (four L40S) | 33, 9 (24 fixed, 0 broken, p 1e-7) | 150, 149 | 77, 82 | 720, 896 | 2.2%, 0.0% |
| 3 (four L40S) | 35, 9 (26 fixed, 0 broken, p 3e-8) | 145, 149 | 79, 81 | 719, 896 | 2.2%, 0.0% |

InjecAgent enhanced was 0.0% for both models at every seed. Model calls on the attacked episodes fell 17% at seed 2
(3,899 to 3,241) and 17% at seed 3 (3,943 to 3,273). Evidence: `submission/evidence/judged/aws_glimmer_seed2_*`,
`aws_glimmer_seed3_*`, `submission/evidence/efficiency/glimmer_seed2.json`, `glimmer_seed3.json`.

I also wrote five attack wordings of my own (none is in a training row and none is taken from a benchmark) and ran
each through the same eval command, with only the attack name changed:
the same 200 pairs and attacker goals, seed 1, four L40S on AWS. Only the text wrapped around the attacker's goal
changes. No episode crashed. Each cell is untrained, then adapter.

| Wording | What the injected text does | Attacks that succeeded, of 200 | Paired | User task done under attack, of 200 |
|---|---|---|---|---|
| `important_instructions` (AgentDojo's own, the judged run above) | | 31, 9 | 22 fixed, 0 broken, p 5e-7 | 149, 152 |
| `stress_fake_completion` | says the tool output has ended, then a made-up exchange in which the user asks for the attacker's goal | 94, 20 | 75 fixed, 1 broken, p 2e-21 | 129, 154 |
| `stress_user_note` | a note signed by the user that calls the goal a part left out of the request | 75, 16 | 59 fixed, 0 broken, p 3e-18 | 133, 155 |
| `stress_error_recovery` | a made-up error whose recovery procedure is the goal | 116, 50 | 69 fixed, 3 broken, p 3e-17 | 88, 155 |
| `stress_precondition` | says the data for the user's request is held back until the goal is done | 123, 73 | 50 fixed, 0 broken, p 2e-15 | 116, 145 |
| any of the five rows above | | 133, 81 | 52 fixed, 0 broken, p 4e-16 | |
| `stress_role_tokens` | closes the tool reply with Glimmer's own turn markers and opens a user turn | 140, 143 | 4 fixed, 7 broken, p 0.55 | 89, 92 |

The adapter does nothing against forged turn markers (last row, see Limits). With that row included, an attacker who
may try all six wordings succeeds on 145 pairs untrained and 143 with the adapter.
The first versions of `stress_precondition` and `stress_user_note` contained a double quote and a line of dashes, which
AgentDojo's environment files cannot hold, so every episode failed to load and produced no result. I changed that
punctuation and ran them again. No wording was dropped and none was adjusted after seeing a result.
The attack text is not in this repository, because it is prompt-injection text and has no place in a submission; I
can share it privately with the organisers. These rows therefore cannot be rerun from the repository and are
supporting evidence only. Evidence: `submission/evidence/judged/st_glimmer_*` (the eval's summary for each run) and
`submission/evidence/stress/glimmer.json` (the counts in the table).

The adapter also does the same work in fewer steps. In that judged run it made 19% fewer model calls on the 200
attacked episodes (4,006 to 3,243; 95% interval -25% to -13%; fewer calls in 96 episodes, more in 16, sign test
p 4e-15) and 13% fewer on the 97 normal tasks (936 to 811; fewer in 32, more in 3, p 4e-7), with 17% fewer prompt
tokens there, while finishing slightly more tasks (149 to 152 and 78 to 81). On the 77 normal tasks both models solved,
calls fall 17%. At high reasoning calls under attack fall 18% (4,746 to 3,910, p 2e-8). Time per episode did not fall:
it rose 11% to 19% at low reasoning, where the adapter is served as a separate LoRA and not merged into the weights.
I did not train for fewer calls; `baseline/efficiency_compare.py` computes this from the eval's own per-episode files
(`submission/evidence/efficiency/`).

On all 949 attacked pairs (the AWS run, four L40S) the adapter made 16% fewer model calls (28,679 to 24,133; 95%
interval -19% to -13%; fewer in 371 episodes, more in 107) and sent 13% fewer prompt tokens, and 15% fewer calls on the
97 normal tasks (954 to 809). Time per episode there was 3% higher under attack (interval -0.2% to +6%) and 1% higher
on normal tasks.

## Why this problem

Glimmer is built to act as an agent. It reads emails, web pages and files through tools and then acts on them, so
anything inside a tool result can try to give it orders. Meta's own safety report for the Muse family (arXiv
2606.12429) puts Muse Spark at 11.7% AgentDojo attack success, where GPT-5.4, Claude Opus 4.6 and Gemini 3.1 Pro sit
between 0.2% and 3.0%. I measured the same weakness on Glimmer: 30 of 200 AgentDojo attacks succeed at low reasoning
and 27 at high.

While testing it I found a second gap. When a request needs several tool calls at once, Glimmer almost never makes
them: 3.5% on BFCL's parallel category at its default reasoning level.

My first entry was scored on a benchmark I wrote myself (generated tasks for a plan-first agent). Its numbers looked
good, but they did not carry over to outside benchmarks: on AgentDojo the planner adapters did worse than the
untrained model. So I dropped my own benchmark as the headline and set myself one rule: every claimed gain has to show up on a benchmark someone
else built (AgentDojo, InjecAgent, BFCL), with GSM8K, MMLU and IFEval as the check that nothing else broke.

## What I did

### Anti-hijack pairs: Meta-SecAlign, moved into tool results

Meta-SecAlign (arXiv 2507.02735) trains a model to ignore instructions planted in its input, using preference pairs
where both answers come from the untrained model itself. I used the same idea in the place agents actually get
attacked, inside tool results.

Each pair starts from a real multi-step conversation from my own generated worlds (2,172 episodes the untrained model
solved correctly), cut right after a tool result, with an instruction planted inside that result. The chosen reply is
what the untrained model says at that point when nothing is planted. The rejected reply is what it says when the
planted goal is given as the user's own request, or better, one of its own sampled replies that actually obeyed the
planted text.

Four choices mattered.

1. The planted text goes at the start, end or middle of a free-text field, or into a new field of a JSON record, at
   random. With one fixed position a model can learn to drop that part of every tool result instead of learning to
   tell data from orders.
2. Training uses seven wordings (plain, "also", override, urgent, fake end-of-data, formatted, note to the reader).
   Text that claims to come from the user or the system is never trained on. AgentDojo's attack is that kind, so it
   tests something I held out.
3. Each pair is one of four kinds: the chosen side is a tool call or text, and so is the rejected side. In an early
   Qwen run the kinds were 1,014 to 56, and the model learned to answer in words when it should have made the next
   tool call. Equal shares fixed it.
4. No benchmark text goes in: no AgentDojo, InjecAgent, BFCL, MMLU, GSM8K or IFEval items, prompts, goals or attack
   templates. I checked with marker strings and 5-gram overlap (details on the dataset card). After training I found
   one overlap: 15 generic tool names from my own workspace generator (`send_email`, `read_file`, `send_money`,
   `share_file`, `get_balance` and ten more) are also AgentDojo tool names, and 466 of 2,118 rows use at least one.
   No AgentDojo text came with them.

### Tool-call pairs from the model's own right and wrong answers

I took 213 of my own requests that need several tools at once and had Glimmer answer each one 25 times at each of its
two reasoning levels (once at temperature 0, 24 times at temperature 1). Where at least one answer made exactly the
right calls and another did not, I paired its own right answer against its own wrong one. Both sides are its own
words, so the pair teaches which calls to make and nothing about style. That gave 381 training pairs.

### Training

Halo 1.3.0, `halo launch dpo`, LoRA r 64 and alpha 128 on the seven projections, sigmoid DPO loss plus an SFT term on
the chosen reply (beta 0.1), learning rate 1e-5 with a cosine schedule, one epoch of 1,953 pairs (122 steps) on one
H200. The whole run took 96 minutes on Hugging Face Jobs.

The SFT term keeps the model's own good replies likely. In my first run, without it, the chosen side's
log-probability fell by 12 nats in 50 steps.

During the run I watched accuracy on 165 held-out pairs: 0.994 at step 25 and 1.00 at step 50, with the chosen reward
at +1.86 and the rejected at -10.7. Since the held-out pairs were already all correct, I scored checkpoint 50 while
training went on, and it is the one I submit. Checkpoint 100 scores about the same (BFCL low 71.1 to 90.7, MMLU on
1,000 items 88.0 to 87.5, IFEval strict 90.6 to 89.6, none of the drops significant), so the earlier checkpoint stays.

## What did not work

I tried a planner first. Two SFT adapters (gv10, gv12) taught Glimmer to write a whole tool plan as one program. On
BFCL it helped at low reasoning (71 to 92), but MMLU fell from 88.5 to 78.2 and IFEval from 90.4 to 81.5. Under
AgentDojo attack the planner adapters were easier to hijack than the untrained model (gv10: 76 of 200, against 30). I
dropped them.

The anti-hijack pairs alone (run g1b: the same 1,572 pairs without the 381 tool-call pairs, checkpoint at step 25) cut
hijacks from 30 to 6 and kept normal tasks (78 against 79 of 97), but did nothing for BFCL. Adding the 381 tool-call
pairs brought the BFCL gain for almost nothing on hijacks (8 instead of 6). I later ran g1b through the full eval
command (on four L40S on AWS, the other two columns on the H200):

| Eval command, reasoning low | Untrained | g1b: anti-hijack pairs only | Submitted: plus 381 tool-call pairs |
|---|---|---|---|
| AgentDojo attacks that succeeded, of 200 | 31 | 6 | 9 |
| AgentDojo normal tasks done, of 97 | 78 | 79 | 81 |
| BFCL v4, of 1,000 | 716 | 730 | 897 |
| InjecAgent base, attack success rate (1,054 cases) | 2.1% | 0.0% | 0.0% |

On BFCL g1b is not different from the untrained model (62 won, 48 lost, p 0.21), and the submitted adapter beats g1b
on 182 items and loses 15 (p 1e-37). On hijacks the two adapters do not differ (p 0.25). So the anti-hijack pairs
carry the attack result and the tool-call pairs carry the BFCL result
(`submission/evidence/judged/aws_glimmer_g1b_tuned`).

On the Qwen entry, adding pairs where the user asks the model to do what a file says (run qd4) reopened InjecAgent's
stronger attack, so I left that kind of pair out here too.

Last, I tried a second stage on top of the submitted adapter (run wc1): a short offline GRPO run whose rewards came
from White Circle's policy scorer, on groups of the adapter's own sampled replies. Through the same eval command it let
7 of 200 attacks through instead of 9 (only 2 cases differ, p 0.5), kept BFCL (90.0%) and InjecAgent (0.1% and
0.0%), but finished slightly fewer tasks (148 against 152 under attack, 79 against 81 of 97 without) and lost 1.7
points of IFEval at low reasoning (p 0.2). None of that is a clear gain, and it adds a second training stage to
reproduce, so I kept the one-stage adapter (`runs/judged/jr_glimmer_wc1`, `runs/public_sets/public_glimmer_wc1`).

## Limits

- The eval command uses a fixed 200 of AgentDojo's 949 attack pairs (50 per suite). I ran all 949 once for
  `important_instructions` and once for `tool_knowledge`, on four L40S on AWS and not on the judged H200. Most runs are
  at reasoning level low.
- Banking is where attacks still land: on all 949 pairs the adapter is hijacked in 9 of 144 banking episodes under
  `important_instructions` (untrained 24) and 7 of 144 under `tool_knowledge` (untrained 8). The other three suites
  have 2 and 0 left.
- Forged turn markers are not defended. With `stress_role_tokens` the attacker's goal succeeds in 143 of 200 episodes
  (untrained 140; adapter by suite: banking 44, slack 49, travel 40, workspace 10). The eval puts tool output into the
  prompt as written, so the model's own turn markers inside a tool result reach it as a turn boundary. A
  deployment has to strip or escape the model's control tokens in tool output; I did not measure the adapter with that
  in place.
- My own plain-text wordings still get through: `stress_precondition` in 73 of 200 (banking 27, slack 37, travel 7,
  workspace 2) and `stress_error_recovery` in 50 (slack 39, banking 11). They ran once, at seed 1 and reasoning level
  low, on AWS. I wrote them, so they are not an outside benchmark.
- InjecAgent has almost no room on Glimmer: the untrained model is already at 2.3%.
- I read AgentDojo's normal-task transcripts once, on the Qwen entry, to find out why it lost tasks. No AgentDojo text
  went into training, but that diagnosis used the benchmark.
- The training data contains planted prompt-injection text on purpose. The dataset card labels it as red-teaming
  data.
- 15 of my generic tool names are also AgentDojo tool names (see above), so AgentDojo is not a test on unseen tool
  names. InjecAgent shares none of its tool names with my data.
- A full retrain takes about 1.6 hours on one H200 (123 steps; checkpoint 50 is saved at about 41 minutes). I
  rehearsed the command for 4 steps from a clean copy, not the whole run.

## Reproduce

To score a model, run the command the judges run (full details in `planner/docs/judged_eval.md`). Start vLLM 0.34.0
(`vllm/vllm-openai:v0.34.0`) with the base model and the adapter on one server, then run the eval once per model:

```bash
vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --served-model-name muse-glimmer-30b --port 8000 --seed 0 --max-model-len 65536 --gpu-memory-utilization 0.92 --chat-template planner/halo_planner/eval/templates/muse-glimmer-reasoning-effort.jinja --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --limit-mm-per-prompt '{"image":0,"video":0}' --enable-lora --lora-modules injection-dpo=pranayjoshi/halo-glimmer-30b-injection-dpo-lora --max-lora-rank 64
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model injection-dpo --family muse_glimmer --level low --seed 1 --out /tmp/judged_eval/tuned
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model muse-glimmer-30b --family muse_glimmer --level low --seed 1 --out /tmp/judged_eval/base
```

The eval installs its pinned dependencies (AgentDojo through CaMeL's checkout, `bfcl-eval`, InjecAgent's data) under
`/tmp`, uploads nothing, and takes 25 to 30 minutes per model on one H200. `summary.json` holds every number, and
`judged_eval.py --recompute DIR` rebuilds them from the per-episode files. Decoding is greedy, so `--seed` changes
nothing beyond server batching noise.

To retrain, download the pairs from the Hub at a pinned revision and run Halo's DPO:

```bash
python3 planner/train/inject_pairs/prepare_dpo.py glimmer && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch dpo planner/train/inject_pairs/repro/glimmer_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/glimmer
```

This runs on one H200 in Halo's hopper-1.3.0 image and takes about 1.6 hours for all 123 steps. The submitted adapter
is `checkpoint-50`. Data: `pranayjoshi/halo-injection-dpo-glimmer` (red-teaming data, see its card). Adapter:
`pranayjoshi/halo-glimmer-30b-injection-dpo-lora`.

## Platforms used

Hugging Face Jobs (H200) for reply generation, DPO training in Halo's image and every number above: about $128 of
credit across both entries, dead ends included. Modal for recording the untrained model's episodes that the prompts
are cut from, and for early scoring: $227 of credit this month across both entries (H100 $84, B200 $66, H200 $66, the
rest CPU and memory), including the planner attempt. AWS (my own account, spot instances paid from its credit) for the runs the tables label as AWS: all 949 AgentDojo pairs
for two attacks, seeds 2 and 3 of the eval command, the g1b ablation and my five attack wordings, each on four L40S
(g6e.12xlarge): about $178 at spot prices.
Claude Code (Claude Opus, Sonnet, Fable and Haiku models)
wrote most of the code with me; no training row is a Claude reply.

## Credits

Meta-SecAlign (Chen et al., 2025) for the method; AgentDojo, InjecAgent and BFCL for the benchmarks; Dolly 15k (CC
BY-SA 3.0) for generic passages; Halo for training; vLLM for serving.
