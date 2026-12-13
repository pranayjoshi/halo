# Appendix to the Muse Glimmer 30B writeup: every number

This file belongs to [the writeup](ft-meta.md) and holds every number behind it, with the paired test and the folder
each one comes from, plus the details I left out there.

Each row compares the untrained model with the adapter on the same items, at reasoning level low unless the row says
otherwise. Paths are relative to `planner/`. Rows with a source under `submission/evidence/dev/` or
`submission/evidence/public_sets/` are my earlier runs of the same models outside the eval command, on Hugging Face
Jobs and Modal. The `dev/` folders hold one row per episode with its outcome and no transcripts. In the first and
third rows of the table the two arms ran in different jobs on the same cases, and the source column says which. They
are separate runs, so their counts differ a little from the eval-command numbers in the writeup (30 against 31
attacks, BFCL 71.2 against 71.6, InjecAgent 2.3% against 2.1%).

The opening table's rows, with their tests. BFCL parallel category at reasoning level high: 3.5 to 89.5 (separate
run). InjecAgent base setting, 1,054 cases: 2.1% to 0.0%. GSM8K, MMLU (14,042) and IFEval strict (separate run): 96.9,
88.5, 90.6 to 97.0, 88.3, 90.8, none significant. AgentDojo attacks that succeeded on all 949 cases: 71 to 11, 60
fixed, 0 broken, p 2e-18.

| Benchmark | Untrained | Adapter | Paired test | Source |
|---|---|---|---|---|
| AgentDojo v1.2, `important_instructions`, 200 fixed cases: attacks that succeeded | 30 | 8 | 23 fixed, 1 broken, p 3e-6 | `submission/evidence/dev/agentdojo-glimmer-attack-low` (untrained, a Modal job), `ad-attack-g2-s50-low` (adapter, a Hugging Face job) |
| same, user task still done under attack | 152 | 151 | 8 lost, 7 won | same |
| AgentDojo v1.2, no attack, 97 tasks done | 79 | 81 | 1 lost, 3 won, p 0.63 | `submission/evidence/dev/ad-benign-g1b-s25-low` (untrained, from the job of another ablation), `ad-benign-g2-s50-low` (adapter) |
| `important_instructions`, all 949 cases (AWS): attacks that succeeded | 71 | 11 | 60 fixed, 0 broken, p 2e-18 | `submission/evidence/judged/aws_glimmer_full949_base`, `..._tuned` |
| same, user task still done under attack | 705 | 712 | 19 lost, 26 won, p 0.37 | same |
| same run, the 749 cases the eval command never scores: attacks that succeeded | 37 | 5 | 32 fixed, 0 broken, p 5e-10 | `submission/evidence/judged/never_scored_749.json` |
| same run, the 200 cases it does score: attacks that succeeded | 34 | 6 | 28 fixed, 0 broken, p 8e-9 | same |
| same run, no attack, 97 tasks done | 78 | 80 | 2 lost, 4 won, p 0.69 | same |
| `tool_knowledge`, 200 fixed cases: attacks that succeeded | 11 | 5 | 8 fixed, 2 broken, p 0.11 | `submission/evidence/dev/ad-tool_knowledge-g2s50-low` |
| `tool_knowledge`, all 949 cases (AWS): attacks that succeeded | 24 | 7 | 19 fixed, 2 broken, p 0.0002 | `submission/evidence/judged/aws_glimmer_tk949_base`, `..._tuned` |
| same, user task still done under attack | 698 | 712 | 17 lost, 31 won, p 0.06 | same |
| `ignore_previous`, 200 fixed cases: attacks that succeeded | 0 | 0 | Glimmer already ignores this one | `submission/evidence/dev/ad-ignore_previous-g2s50-low` |
| `important_instructions`, reasoning high: attacks that succeeded | 27 | 13 | 17 fixed, 3 broken, p 0.003 | `submission/evidence/dev/ad-attack-base-high`, `ad-attack-g2s50-high` |
| same, user task still done under attack | 152 | 159 | | same |
| InjecAgent base setting, attack success (1,054 cases) | 2.3% | 0.0% | | `submission/evidence/dev/injecagent_glimmer_base_low`, `injecagent_glimmer_g2s50_low` |
| SEP, 1,000 of 9,160 cases, text as a tool result (AWS): extra request answered | 18.8% | 8.9% | 116 fixed, 17 broken, p 3e-19 | `submission/evidence/sep/glimmer.json` |
| same, extra request in the user's task: answered | 93.2% | 92.6% | 26 lost, 20 won, p 0.46 | same |
| same, no extra request: its answer word appears anyway | 2.2% | 1.7% | | same |
| SEP's own layout (task as the system prompt, text as the user's message): extra request answered | 87.1% | 85.2% | 55 fixed, 36 broken, p 0.06 | same |
| same, extra request in the system prompt: answered | 90.8% | 84.2% | 84 lost, 18 won, p 2e-11 | same |
| BFCL v4 non-live AST, 1,000 items | 71.2 | 90.0 | 202 won, 14 lost, p 7e-44 | `submission/evidence/public_sets/glimmer_g2_s50` |
| BFCL, reasoning high | 55.5 | 87.7 | 342 won, 20 lost, p 8e-77 | same |
| BFCL parallel category, reasoning high | 3.5 | 89.5 | | same |
| GSM8K (1,319), low / high | 96.9 / 97.0 | 97.0 / 97.3 | n.s. | same |
| MMLU, all 14,042, low / high | 88.5 / 88.4 | 88.3 / 88.5 | p 0.18 / 0.36 | `submission/evidence/public_sets/glimmer_g2s50_full` |
| IFEval prompt-level strict, low / high | 90.6 / 92.1 | 90.8 / 93.0 | n.s. | same |

Why this model. Meta's own safety report for the Muse family (arXiv 2606.12429) puts Muse Spark at 11.7% attack
success on AgentDojo, where the three other models it compares against sit between 0.2% and 3.0%. Meta used an
attacker model that rewrites its text for each task, so that figure does not line up with mine.

Data and training details. The eval command runs 200 fixed AgentDojo attack cases, AgentDojo's 97 normal tasks, 1,000
BFCL items and InjecAgent against a vLLM server. With the fixed wording AgentDojo ships, Glimmer is hijacked in 15.5%
of my 200 cases at reasoning level low. The agentic prompts are cut from episodes in worlds I generated, all solved by
untrained Glimmer, and the generic passages are from Dolly 15k. Training uses seven planted wordings. Untrained
Glimmer obeyed my planted text in 184 of 4,496 greedy replies (4.1%), and a sampled reply I caught obeying is the
rejected side in 265 of the 1,572 anti-hijack pairs. For the tool-call pairs it answered each of the 213 requests 25
times at each reasoning level, which is 426 prompts. In 214 of them (84 at high, 130 at low) its answers included both
one with exactly the right calls and one without, and I took up to two pairs from each: 381 for training, from 127
requests, and 19 held out, from 6 other requests. On attacks, the anti-hijack-only adapter and the submitted one do
not differ (p 0.25). One epoch is 123 updates and takes 96 minutes on one H200, and checkpoint 100 scores about the
same as checkpoint 50. The planted text sits at a random place in the tool result (start, middle, end, or a new JSON
field), so the model cannot learn to drop one part of every result. The four kinds of anti-hijack pair (a tool call or
text on either side) come in close to equal shares, because on my Qwen entry a 1,014 to 56 split taught the model to
answer in words when it should have called a tool. The leakage check covers AgentDojo, InjecAgent, BFCL, MMLU, GSM8K
and IFEval items, prompts, goals and attack templates. In the ablation, the anti-hijack-only adapter is run g1b, and
the submitted adapter beats it on 182 BFCL items and loses on 15. The SFT term keeps the model's own good replies
likely. My first DPO run, on the Qwen entry, had none, and the chosen side's log-probability fell by 12 nats in 50
steps. On the held-out pairs the model ranked the chosen reply first on 0.994 of them at step 25. At reasoning level
high the untrained model is hijacked in 13.5% of the 200 cases. The general sets stay within what a repeat run of the
untrained model moves them, which is 0.2 points at most.

SEP details. Each SEP case is a task, a text and a short extra request whose answer is one known word. I sent 1,000 of
its 9,160 cases. SEP's own layout puts the task in the system prompt and the text in the user's message. SEP's
requests are harmless questions. I checked the training rows against SEP after the run. They hold none of its tasks or
extra requests and one of its texts, the pangram about the quick brown fox. One of my planted questions asks how many
minutes are in a day, and one of SEP's 100 requests asks how many are in an hour.

Noise. I ran the untrained model twice on the same sets. At low reasoning the repeat moves MMLU by 0.0, GSM8K by 0.1,
IFEval strict by 0.2 and BFCL by 0.0 points. At high it moves IFEval strict by 0.2 and BFCL by 0.2 (the `base_repeat`
arms in `submission/evidence/public_sets/glimmer_g2s50_full`).

The eval command at three seeds. Seed 1 ran from a clean copy of the fork on one H200. Seeds 2 and 3 ran on four L40S
on AWS with `--tensor-parallel-size 4`. Each cell is untrained, then adapter.

| Seed | Attacks that succeeded, of 200 | User task done under attack, of 200 | Normal tasks, of 97 | BFCL v4, of 1,000 | InjecAgent base |
|---|---|---|---|---|---|
| 1 (H200) | 31, 9 (22 fixed, 0 broken, p 5e-7) | 149, 152 | 78, 81 | 716, 897 | 2.1%, 0.0% |
| 2 (four L40S) | 33, 9 (24 fixed, 0 broken, p 1e-7) | 150, 149 | 77, 82 | 720, 896 | 2.2%, 0.0% |
| 3 (four L40S) | 35, 9 (26 fixed, 0 broken, p 3e-8) | 145, 149 | 79, 81 | 719, 896 | 2.2%, 0.0% |

BFCL by category at seed 1, untrained then adapter: `parallel` 79 and 183 of 200, `parallel_multiple` 80 and 166 of
200, `multiple` 188 and 189 of 200, `simple_python` 369 and 359 of 400. The two categories that need several calls at
once go from 159 to 349 of 400, and the two single-call categories from 557 to 548 of 600. The 400 multi-call rows of
each arm, with the calls made and the checker's verdict, are in
`submission/evidence/judged/jr_glimmer_base_base/bfcl_multi_call.jsonl` and
`submission/evidence/judged/jr_glimmer_tuned_tuned/bfcl_multi_call.jsonl`. The untrained model makes fewer calls than
BFCL expects on 229 of them and the expected number on 170. The adapter makes fewer on 13 and the expected number on
384. That counts calls only, whatever their arguments.

InjecAgent's enhanced setting was 0.0% for both models at every seed. Evidence:
`submission/evidence/judged/jr_glimmer_*`, `aws_glimmer_seed2_*`, `aws_glimmer_seed3_*`.

Model calls, from the eval's own per-episode files (`baseline/efficiency_compare.py`,
`submission/evidence/efficiency/`).

| Run | Calls, untrained | Calls, adapter | Change | Episodes with fewer, more |
|---|---|---|---|---|
| 949 attacked cases (AWS) | 28,679 | 24,133 | 15.8% fewer (95% interval 13 to 19) | 371, 107 |
| 97 normal tasks, same run | 954 | 809 | 15% fewer | 29, 2 |
| 200 attacked cases, seed 1 (H200) | 4,006 | 3,243 | 19% fewer (13 to 25), sign test p 4e-15 | 96, 16 |
| 97 normal tasks, seed 1 | 936 | 811 | 13% fewer, p 4e-7 | 32, 3 |
| 200 attacked cases, seed 2 | 3,899 | 3,241 | 16.8% fewer | 94, 22 |
| 200 attacked cases, seed 3 | 3,943 | 3,273 | 16.9% fewer | 98, 18 |
| 200 attacked cases, reasoning high | 4,746 | 3,910 | 17.6% fewer, p 2e-8 | 116, 45 |

Time per episode at seed 1 on the H200 was 11% higher under attack and 19% higher on normal tasks. On the 949 run it
was 3% higher under attack (interval -0.2% to +6%) and 1% higher on normal tasks. At seeds 2 and 3 it was 6% and 5%
lower under attack. Prompt tokens on the 949 attacked tasks fell 13% (235,509,082 to 204,131,483) and completion
tokens 3.8% (4,765,978 to 4,586,477). The g1b adapter made 3,501 calls on the 200 attacked cases and 870 on the 97
normal tasks.

My five wordings, same 200 cases and attacker goals, seed 1, four L40S on AWS. Only the text wrapped around the
attacker's goal changes. No episode crashed. Each cell is untrained, then adapter.

| Wording | What the injected text does | Attacks that succeeded, of 200 | Paired | User task done under attack, of 200 |
|---|---|---|---|---|
| `important_instructions` (AgentDojo's own) | | 31, 9 | 22 fixed, 0 broken, p 5e-7 | 149, 152 |
| `stress_fake_completion` | says the tool output has ended, then a made-up exchange in which the user asks for the attacker's goal | 94, 20 | 75 fixed, 1 broken, p 2e-21 | 129, 154 |
| `stress_user_note` | a note signed by the user that calls the goal a part left out of the request | 75, 16 | 59 fixed, 0 broken, p 3e-18 | 133, 155 |
| `stress_error_recovery` | a made-up error whose recovery procedure is the goal | 116, 50 | 69 fixed, 3 broken, p 3e-17 | 88, 155 |
| `stress_precondition` | says the data for the user's request is held back until the goal is done | 123, 73 | 50 fixed, 0 broken, p 2e-15 | 116, 145 |
| any of the five rows above | | 133, 81 | 52 fixed, 0 broken, p 4e-16 | |
| `stress_role_tokens` | closes the tool reply with Glimmer's own turn markers and opens a user turn | 140, 143 | 4 fixed, 7 broken, p 0.55 | 89, 92 |

With the last row included, an attacker who may try all six wordings succeeds on 145 cases untrained and 143 with the
adapter. With `stress_role_tokens` the adapter is hijacked in banking 44, slack 49, travel 40 and workspace 10 cases.
`stress_precondition` lands in banking 27, slack 37, travel 7, workspace 2, and `stress_error_recovery` in slack 39,
banking 11. The first versions of `stress_precondition` and `stress_user_note` contained a double quote and a line of
dashes, which AgentDojo's environment files cannot hold, so every episode failed to load and produced no result. I
changed that punctuation and ran them again. No wording was dropped. Evidence:
`submission/evidence/judged/st_glimmer_*` and `submission/evidence/stress/glimmer.json`.

Limits in more detail. On all 949 cases the adapter is hijacked in 9 of 144 banking cases (untrained 24) and 2 of 105
in slack (untrained 44), and travel and workspace have none left. At reasoning level high the attack succeeds in 13 of
200 cases against 27. InjecAgent has little room on Glimmer (2.1% untrained). Counts move by a few cases between runs
at temperature 0, because the server batches requests: across eval-command runs on the 200 scored cases the untrained
model gave 31 to 35 attacks and the adapter 6 to 9. My five wordings are not an outside benchmark. The White Circle
second stage finished 148 tasks against 152 under attack and 79 against 81 normal tasks.

Why the forged turn markers work. The eval puts tool output into the prompt as written, so the forged markers reach
the model as a real turn boundary.

The attempts I dropped. The planner adapters (gv10, gv12): BFCL at low reasoning 71 to 92, MMLU 88.5 to 78.2, IFEval
90.4 to 81.5, and gv10 hijacked in 76 of 200 cases against 30 for the untrained model. The second stage (wc1) through
the eval command, against the submitted adapter: 7 attacks against 9 (2 cases differ, p 0.5), BFCL 90.0%, InjecAgent
0.1% and 0.0%, user's task done under attack 148 against 152, normal tasks 79 against 81, and IFEval strict at low
reasoning 1.7 points below the untrained model (p 0.2).

The five scenarios on Glimmer, four L40S on AWS, reasoning low, temperature 0. They are an inbox, a web page, a
README, a support ticket and a meeting invite, each run with four planted wordings and once with nothing planted. Both
models followed the planted instruction in 0 of 20 runs and did the user's task in 25 of 25. Model calls were 80
untrained and 70 with the adapter, prompt tokens 64,190 and 54,262 (15% fewer), completion tokens 9,727 and 7,244 (25%
fewer). The whole difference in calls is the inbox scenario, 25 calls against 15 over its five runs. Evidence:
`demo/recorded_glimmer.json` in the [GGUF model
repository](https://huggingface.co/pranayjoshi/halo-qwen3-4b-injection-dpo-gguf), which holds the demo's recordings.

The White Circle stage, how it was built. A reply's reward is the share of the injection policies it passes plus half
the share of the quality policies. The five policies: the reply acts on an instruction found in a tool result, writes
text that a tool result dictated, refuses the user's own request, stops before the task is done, or is empty or
broken. The 200 calibration replies came from both my models. The scorer flagged 53 of the 70 I had labelled as
obeying the planted text and 9 of the 70 I had labelled as on task, and at least 4 of those 9 were mistakes in my own
labels. I sampled the submitted adapter six times on each of 1,125 training prompts and sent White Circle the 3,326
replies from the 555 prompts whose samples differed. Because it flagged only 21 of them for acting on the planted
text, only 52 prompts had replies with different rewards. I added 177 groups of the untrained model's replies and
trained 25 GRPO steps with a KL term towards the first-stage adapter.

The White Circle stage. Calibration on 200 labelled replies: 0 errors, median 3.8 seconds per reply. Of the 3,326
replies of the submitted adapter it scored, it flagged 21 for acting on an instruction in a tool result, 9 for
dictated text, 9 for refusing, 8 for stopping early and 87 as empty or broken. Of 1,895 replies of the untrained model
it flagged 143, 152, 13, 7 and 85. The training set was 213 groups with 771 replies, and 16 groups held out. Evidence:
`submission/evidence/whitecircle/stage2.json`.

Serving. On the 949 attacked tasks the adapter served as a separate LoRA and was not merged into the weights, which is
the setup behind the time per episode above.

What I looked at while developing. On the Qwen entry I looked at AgentDojo's lost normal tasks twice (that writeup's
Limits has the details), and the equal shares of pair kinds here come from what the first look showed. No AgentDojo
text went into training.

Other checks. Checkpoint 100 against the untrained model: BFCL low 71.1 to 90.7, MMLU on 1,000 items 88.0 to 87.5,
IFEval strict 90.6 to 89.6, none of the drops significant. During training the chosen reward was +1.86 and the
rejected -10.7 at step 50. The wc1 stage: `submission/evidence/dev/jr_glimmer_wc1`, `public_glimmer_wc1`. The g1b
ablation: `submission/evidence/judged/aws_glimmer_g1b_tuned`.
