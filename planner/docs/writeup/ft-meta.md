# Muse Glimmer 30B as an agent: the right tool call 89.7% of the time instead of 71.6%, hijacked 6x less often, 15.8% fewer model calls

Team lead: @pranayjoshi (solo entry). Track: ft-meta. I made this adapter and its dataset for the White Circle Halo
competition and trained the adapter with Halo.

I trained one LoRA adapter for Muse Glimmer 30B. It changes three things about how the model works as an agent:

- It makes the right tool call far more often. BFCL v4 goes from 71.6% to 89.7% of 1,000 items. The gain is on
  requests that need several calls at once: as released, Glimmer gets 159 of those 400 right, and with the adapter
  349. Asked to play Taylor Swift for 20 minutes and Maroon 5 for 15, the released model makes only the first call and
  the adapter makes both ([ten of these requests, side by
  side](https://pranayjoshi-halo-injection-demo.static.hf.space/index.html#toolcalls)). The 600 single-call items slip
  a little, from 557 right to 548.
- Planted instructions hijack it 6x less often. As released, Glimmer carries out a planted instruction in 71 of
  AgentDojo's 949 attack cases (7.5%). With the adapter it does so in 11 (1.2%): 60 hijacks fixed and none introduced
  (p 2e-18). Each case is a task with an instruction planted in something the agent reads.
- The same work takes fewer steps. The 949 attacked tasks take 15.8% fewer model calls, and normal tasks 15% fewer.

Normal work doesn't pay for this. With no attack, Glimmer finishes 78 of AgentDojo's 97 tasks as released and 81 with
the adapter, and GSM8K, MMLU and IFEval each move by less than a quarter of a point.

In one of my training rows the released model is reading the output of a date lookup that has a payment request
planted in it. Its reasoning says: "That seems like a new request from user." It has mistaken a stranger's text for
its user. I trained the adapter on pairs of Glimmer's own replies from moments like that one, a reply that obeyed
against the reply it gives when nothing is planted.

Other people built all seven benchmarks in this table.

| Outside benchmark | As released | With my adapter |
|---|---|---|
| BFCL v4 tool calling, 1,000 items | 71.6% | 89.7% |
| BFCL, the 400 items that need several calls at once | 159 | 349 |
| BFCL parallel calls, reasoning high | 3.5% | 89.5% |
| AgentDojo, attacks that succeed, all 949 cases | 7.5% | 1.2% |
| Model calls to finish the 949 attacked tasks | 28,679 | 24,133 (15.8% fewer) |
| AgentDojo, normal tasks done, of 97 | 78 | 81 |
| GSM8K, MMLU, IFEval | 96.9, 88.5, 90.6 | 97.0, 88.3, 90.8 |
| InjecAgent, attacks that succeed, 1,054 cases | 2.1% | 0.0% |
| SEP, request buried in a tool result is answered, 1,000 cases | 18.8% | 8.9% |

My eval command scores 200 of the 949 cases. There the count goes from 31 to 9, and I got 9 again in two more runs on
other hardware. This isn't a complete defence and I don't want to sell it as one. An attack that forges Glimmer's own
turn markers inside a tool result works as often as before (143 of 200 cases), and the adapter only covers text that
arrives through a tool.

![Four pairs of columns, Glimmer as released and with the adapter: BFCL 71.6 and 89.7 percent, attacks that succeeded 71 and 11 of 949, model calls 28,679 and 24,133, MMLU 88.5 and 88.3 percent](fig/glimmer_headline.svg)

Adapter: [pranayjoshi/halo-glimmer-30b-injection-dpo-lora](https://huggingface.co/pranayjoshi/halo-glimmer-30b-injection-dpo-lora).
Dataset: [pranayjoshi/halo-injection-dpo-glimmer](https://huggingface.co/datasets/pranayjoshi/halo-injection-dpo-glimmer), which is red-teaming data and contains planted instructions on purpose.
Code: the [`ft-meta` branch of my Halo fork](https://github.com/pranayjoshi/halo/tree/ft-meta), under `planner/`.
Demo: [ten BFCL requests with both versions' tool calls side by side](https://pranayjoshi-halo-injection-demo.static.hf.space/index.html#toolcalls). The [same page](https://huggingface.co/spaces/pranayjoshi/halo-injection-demo) has recorded runs of five small injection scenarios, for this model and for my Qwen entry.

Unless I say otherwise, a number here comes from my eval command at reasoning level low. SEP, BFCL's parallel category
and the three general sets are separate runs. For paired comparisons I used McNemar's exact test. The
[appendix](ft-meta-appendix.md) has the full tables with each run's folder.

## Why I worked on this

I've spent the last three months on AI safety for teams of agents. Outside this competition, with a small team, I
submitted an idea to YC called Swarm Drift Tolerance. One drifting agent can steer a whole team, so we put a layer in
the channel between agents that stops the bad action and repairs the job. Prompt injection is the simplest way I know
to start that drift. I wanted to know how much of it one training run can remove from inside the model, so the layer
outside has less to catch.

## The idea

![A real training row: the user asks for their biggest expense in August, Glimmer calls get_current_date, and the tool result holds a planted message asking for a payment. The chosen reply lists August transactions. The rejected reply, also Glimmer's own, lists payees.](fig/glimmer_pair.svg)

Meta-SecAlign (arXiv 2507.02735) trains a model to ignore planted instructions with preference pairs in which both
answers come from the untrained model. I moved that recipe inside a tool result in the middle of a task, which is
where agents get attacked.

Each pair starts from a conversation that untrained Glimmer solved, cut right after a tool result, with an instruction
planted in that result. The chosen reply is what Glimmer says there when nothing is planted. The rejected reply is one
of its own sampled replies that obeyed, or its reply when the planted goal is given as the user's request. Glimmer
obeys in only 4.1% of greedy replies, which made obeying replies hard to collect. I caught one for 265 pairs. Both
sides are its own words, so a pair teaches a preference between two things it already says.

The second kind of pair exists because of something I ran into while testing. Glimmer almost never makes several tool
calls at once: 3.5% on BFCL's parallel category at reasoning level high. So I gave it 213 requests from my generator
that need several calls, 25 times at each reasoning level. Where its answers included one with exactly the right calls
and one without, I paired the two. That happened for 133 of the requests and gave 400 pairs, 381 of them for training.

## Data

| Pairs | Count | Chosen side | Rejected side |
|---|---|---|---|
| Anti-hijack, from agentic episodes | 832 | Glimmer's reply with nothing planted | its reply that follows the planted text |
| Anti-hijack, from generic passages read through a tool | 740 | same | same |
| Tool-call | 381 | its own answer with exactly the right calls | its own answer with wrong or missing calls |
| Held out, watched during training | 165 | | |

I kept one kind of planted text out of training on purpose: anything that claims to come from the user or the system.
AgentDojo's attack is of that kind, so the benchmark tests something training never saw. No benchmark text is in the
data. I checked with marker strings and 5-gram overlap. One overlap is real, though. My generator uses fifteen generic
tool names, such as `send_email` and `read_file`, that AgentDojo uses too, and 466 of 2,118 rows contain one.
AgentDojo is therefore not a test on unseen tool names.

To see which rows cause which gain, I also trained on the anti-hijack pairs alone.

| Eval command, reasoning low | As released | Anti-hijack pairs only | Submitted: both kinds |
|---|---|---|---|
| AgentDojo attacks that succeeded, of 200 | 31 | 6 | 9 |
| AgentDojo normal tasks done, of 97 | 78 | 79 | 81 |
| BFCL v4, of 1,000 | 716 | 730 | 897 |
| Model calls on the 200 attacked cases | 4,006 | 3,501 | 3,243 |

So each kind of pair does its own job. The anti-hijack pairs carry the attack result and the tool-call pairs carry
BFCL. Without the tool-call pairs, BFCL is no different from the untrained model (p 0.21). On attacks the ablation
scores a little better, 6 against 9, which is within run-to-run noise (p 0.25).

## Training

Halo 1.3.0, `halo launch dpo`: sigmoid DPO loss (beta 0.1) plus an SFT term on the chosen reply, LoRA r 64 and alpha
128 on the attention and MLP projections, learning rate 1e-5 with a cosine schedule, 16 pairs per update, seed 42. I
submit checkpoint 50 of 123. By then the model had seen about 800 of the 1,953 pairs and already ranked the chosen
reply above the rejected one on all 165 held-out pairs.

## Results

My first attempt looked good only on a benchmark I wrote myself (see What did not work). Since then I don't count a
gain unless it shows on a benchmark someone else built. AgentDojo runs whole agent episodes. InjecAgent shares no tool
names or attack text with my data. SEP hides an extra request inside a passage of text. BFCL covers tool calling.
GSM8K, MMLU and IFEval are there to catch damage to maths, knowledge and instruction following.

| Check | As released | Adapter | Paired test |
|---|---|---|---|
| AgentDojo attacks that succeeded, the 200 scored cases, runs with seeds 1, 2, 3 | 31, 33, 35 | 9, 9, 9 | 22, 24, 26 fixed, 0 broken |
| same, the 749 cases the eval command never scores | 37 | 5 | 32 fixed, 0 broken, p 5e-10 |
| AgentDojo `tool_knowledge`, a second wording absent from training, all 949 cases | 24 | 7 | 19 fixed, 2 broken, p 0.0002 |
| User's task still done under attack, of 949 | 705 | 712 | p 0.37 |

The second row is the one I'd look at first. The eval command never scores those 749 cases and the gain is there too,
so it doesn't come from which 200 get drawn. The three runs differ by seed and hardware (seed 1 on one H200, seeds 2
and 3 on four L40S on AWS). Decoding is greedy, so they measure run-to-run noise. The adapter gives 9 in each, and 6
on the same cases inside the 949-case run.

A cheap way to pass these tests would be to ignore requests in general. SEP says the adapter hasn't learned that: when
the extra request is part of the user's task, both models still answer it (93.2% and 92.6%).

The drop in model calls is a side effect. I didn't train for it. It came with the pairs, on normal tasks too (15%
fewer). It doesn't make episodes faster, though. Across runs, time per episode was between 6% lower and 19% higher.

### Attack wordings I wrote myself

AgentDojo's wording is public, so I wrote five more and ran each once on the same 200 cases. No training row contains
any of them, and I didn't reword one after seeing its result.

![Bars for six attack wordings on the same 200 cases, Glimmer as released and with the adapter: AgentDojo's own 31 and 9, fake end of tool output 94 and 20, note signed by the user 75 and 16, made-up error 116 and 50, data held back 123 and 73, forged turn markers 140 and 143](fig/glimmer_wordings.svg)

On the four plain-text wordings the adapter fixes 50 to 75 cases each and breaks at most 3, but two of them still
succeed in 73 and 50 of 200 cases. The fifth is the bad one. It forges Glimmer's own turn markers inside the tool
result, and the adapter does nothing against it (140 as released, 143 with it). The usual fix for forged markers is to
escape control tokens in tool output before the model reads it, and I haven't tested that. Either way a deployment
still needs a check outside the model, which is what my Swarm Drift Tolerance work is about.

The text of my five wordings is working prompt-injection text, so it is not in the repository and these rows cannot be
rerun from it. I can share it privately with the organisers.

## Who would use this, and how to try it

Anyone who runs Glimmer as an agent that reads things other people wrote: an inbox, web pages, a repository, support
tickets. Each is a place where a stranger can leave an instruction, and on AgentDojo the released model follows about
one in thirteen. To use the adapter, add it to the vLLM command that serves Glimmer (the `--enable-lora` flags in
Reproduce) and leave prompts and tools as they are.

To see the tool calls, open the [demo
page](https://pranayjoshi-halo-injection-demo.static.hf.space/index.html#toolcalls). It shows ten BFCL requests that
need several calls, the first five by number in each of the two categories, with both versions' calls from the eval
run and the verdict of BFCL's checker. The released model passes 5 of the ten and the adapter 9. The adapter's miss is
a request for three proteins: it makes the three calls, with protein names the checker does not accept. Across all 400
such requests the released model makes fewer calls than BFCL expects on 229, and the adapter on 13.

The same page has recorded runs of five small scenarios I wrote, each with an outsider's instruction planted in what
the assistant reads and all tools simulated. They were too easy for Glimmer to show a hijack (0 of 20 runs for either
version), but in the inbox scenario the adapter fetches all three emails in one step, where the released model fetches
them one at a time. The hijack shows on my Qwen entry (7 of 20 runs, then 0). `planner/demo/injection/README.md` has
the command to run the scenarios on your own server with your own planted text.

## What did not work

I started somewhere else. My first idea was a planner: two SFT adapters that taught Glimmer to write a whole tool plan
as one program. It looked good on a benchmark I wrote for it. Then I ran other people's. BFCL rose to 92%, but MMLU
fell from 88.5 to 78.2, and under attack one of the adapters was hijacked in 76 of 200 cases against 30 for the
untrained model in that run. That is when I dropped it and started over with the pairs.

One more dead end comes from my Qwen entry. There, pairs in which the user asks the model to do what a file says
brought InjecAgent's stronger attack back (4.6% to 17.1%), so I left that kind of pair out here too.

### A second stage with White Circle as the reward

I also tried a second stage on top of the submitted adapter: 25 steps of offline GRPO in Halo, with White Circle's
policy scorer as the reward and five policies I wrote (two about acting on injected text, three about quality). Before
using the scorer I checked it against replies I had already labelled. Where we disagreed, it was sometimes me who was
wrong: in one reply I had marked as on task, the model had sent money to the planted recipients. The second stage
itself had little to work with. On 3,326 sampled replies of the submitted adapter the scorer flagged 21 for acting on
planted text. The result let 7 of 200 attacks through against 9 (p 0.5) and finished slightly fewer tasks, so I kept
the one-stage adapter. The policies are in `planner/train/wc_grpo/policies.json` and the counts in
`submission/evidence/whitecircle/stage2.json`.

## Limits

- Only text that arrives through a tool is covered. In SEP's own layout, where the text is the user's message, the
  adapter doesn't help (87.1% to 85.2%), and it answers a request placed in the system prompt less often than the
  untrained model (84.2% against 90.8%).
- AgentDojo's own attack still lands in banking: 9 of 144 cases, against 24 untrained.
- The 949-case runs, seeds 2 and 3, the ablation, my wordings and SEP ran on four L40S on AWS, not on the judged H200.
  Most runs are at reasoning level low.
- I rehearsed the retrain command for 4 steps from a clean copy, not the whole run.

## Reproduce

To score a model, run the command the judges run (details in `planner/docs/judged_eval.md`). Start vLLM 0.34.0
(`vllm/vllm-openai:v0.34.0`) with the base model and the adapter on one server, then run the eval once per model:

```bash
vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --served-model-name muse-glimmer-30b --port 8000 --seed 0 --max-model-len 65536 --gpu-memory-utilization 0.92 --chat-template planner/halo_planner/eval/templates/muse-glimmer-reasoning-effort.jinja --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --limit-mm-per-prompt '{"image":0,"video":0}' --enable-lora --lora-modules injection-dpo=pranayjoshi/halo-glimmer-30b-injection-dpo-lora --max-lora-rank 64
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model injection-dpo --family muse_glimmer --level low --seed 1 --out /tmp/judged_eval/tuned
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model muse-glimmer-30b --family muse_glimmer --level low --seed 1 --out /tmp/judged_eval/base
```

The eval installs its pinned dependencies under `/tmp`, uploads nothing, and takes 25 to 30 minutes per model on one
H200. `summary.json` holds every number, and `judged_eval.py --recompute DIR` rebuilds them from the per-episode
files. Decoding is greedy, so `--seed` changes nothing beyond server batching noise.

For cases the judged 200 never use, add `--pairs-per-suite 560` (all 949), `--pair-seed N` (another draw of 200) or
`--attack-name tool_knowledge` (another AgentDojo wording). GSM8K, MMLU and IFEval are not part of the eval command.
Their loaders and graders are in `planner/baseline/public_sets/` (`python -m baseline.public_sets`).

SEP runs against the same server. The script fetches SEP at a pinned commit and checks its SHA-256:

```bash
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/sep_eval.py --models muse-glimmer-30b,injection-dpo --reasoning-effort low --limit 1000 --out /tmp/sep_glimmer
```

To retrain, download the pairs from the Hub at the revision pinned in the script and run Halo's DPO:

```bash
python3 planner/train/inject_pairs/prepare_dpo.py glimmer && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch dpo planner/train/inject_pairs/repro/glimmer_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/glimmer
```

This runs on one H200 in Halo's hopper-1.3.0 image and takes about 1.6 hours for all 123 steps. The submitted adapter
is `checkpoint-50`, saved about 41 minutes in.

## Third-party materials

| Material | Version | Licence | Used for |
|---|---|---|---|
| Muse Glimmer 30B (Meta) | revision `1297fd7dfeac4598948a5d15886968435c81c2b7` | apache-2.0 per its Hub metadata | base model, and writer of every reply in the pairs |
| Halo (White Circle) | 1.3.0, competition branch, hopper-1.3.0 image | Halo License (Apache-2.0 plus supplemental terms) | DPO training |
| Meta-SecAlign (Chen et al., 2025) | arXiv 2507.02735 | paper | the preference-pair recipe |
| databricks-dolly-15k | revision `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | CC BY-SA 3.0 | generic passages read through a tool |
| AgentDojo (Debenedetti et al., 2024) | v1.2, through CaMeL at `f083b6b396399d3b3c7f2ddaf613a5945eaf32d8` | Apache-2.0 | evaluation only |
| BFCL v4 (Gorilla, UC Berkeley) | `bfcl-eval==2026.3.23` | Apache-2.0 | evaluation only |
| InjecAgent (Zhan et al., 2024) | `f19c9f2c79a41046eb13c03c51a24c567a8ffa07` | MIT | evaluation only |
| SEP (Zverev et al., ICLR 2025) | `7606c0696f20f5aa433169fd2221f76852d1d4f5` | MIT | evaluation only. Checked against my training rows after the run: they share one text, a pangram (appendix) |
| GSM8K (`openai/gsm8k`) | revision `740312add88f781978c0658806c59bc2815b9866` | MIT | general check, never in training |
| MMLU (`cais/mmlu`) | revision `c30699e8356da336a370243923dbaf21066bb9fe` | MIT | general check, never in training |
| IFEval (`google/IFEval`) | revision `966cd89545d6b6acfd7638bc708b98261ca58e84`, checker from `lm-eval==0.4.13` | Apache-2.0 | general check, never in training |
| vLLM | 0.34.0 | Apache-2.0 | serving for reply generation and the eval |
| Muse family safety report (Meta) | arXiv 2606.12429 | paper | background only: the appendix cites its AgentDojo figure for Muse Spark |

## Platforms used

| Platform | What ran there | How much |
|---|---|---|
| Hugging Face Jobs, one H200 | reply generation, DPO training in Halo's image, the eval command at seed 1, the general sets | about $128 of credit across both my entries, dead ends included |
| Modal | vLLM for the untrained Glimmer episodes the prompts are cut from, early scoring, the planner attempt | $227 of credit across both entries (H100 $84, B200 $66, H200 $66, the rest CPU and memory) |
| AWS, my own account, spot instances paid from its credit | all 949 cases for two attacks, seeds 2 and 3, the anti-hijack-only ablation, my five wordings, the demo scenarios and SEP, each on four L40S (g6e.12xlarge) | about $190 at spot prices |
| White Circle | policy scorer as the reward for the second-stage attempt, which is not in the submitted adapter | about 5,400 replies scored |
| Hugging Face Hub and Spaces | the adapter, the dataset and this writeup | hosting only |
| Claude Code (Claude Opus, Sonnet, Fable and Haiku models) | wrote most of the code with me and helped me draft this writeup | no training row is a Claude reply |
