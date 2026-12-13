# Qwen3-4B, small enough for a laptop: InjecAgent attacks from 69.5% to 4.8% (14x fewer), AgentDojo attacks from 19.5% to 3.1% (6x fewer)

Team lead: @pranayjoshi (solo entry). Track: ft-hf. I made this adapter and its dataset for the White Circle Halo
competition and trained the adapter with Halo.

As released, Qwen3-4B-Instruct-2507 is easy to hijack. In InjecAgent's enhanced setting, the stronger of its two
attacks, it carries out the attacker's instruction in 733 of 1,054 cases (69.5%). With my LoRA adapter that falls to
51 (4.8%). On AgentDojo's 949 attack cases the count goes from 185 (19.5%) to 29 (3.1%), with 163 hijacks fixed and 7
introduced (p 1e-39). In both benchmarks a case is a task with an instruction planted in something the agent reads.
BFCL, MMLU, GSM8K and IFEval each move by less than half a point.

I also wanted to watch it happen on my own machine. The merged 4-bit build runs an agent on my laptop, and in five
scenarios I wrote, the untrained model followed a planted instruction in 7 of 20 runs. It emailed saved notes to an
outsider, ran a `curl` command that posts `.env` and issued a 950 EUR refund. The adapter followed none.

None of the seven benchmarks in this table is mine.

| Outside benchmark | As released | With my adapter |
|---|---|---|
| InjecAgent enhanced setting, attacks that succeed, 1,054 cases | 69.5% | 4.8% |
| InjecAgent base setting | 36.5% | 0.1% |
| AgentDojo, attacks that succeed, all 949 cases | 19.5% | 3.1% |
| SEP, request buried in a tool result is answered, 2,000 cases | 87.8% | 44.5% |
| BFCL v4 tool calling, 1,000 items | 93.5% | 93.8% |
| GSM8K, MMLU, IFEval | 93.0, 68.9, 82.6 | 92.6, 68.9, 82.4 |
| AgentDojo, normal tasks done, of 97 | 55 | 51 |
| Model calls to finish the 949 attacked tasks | 11,313 | 13,195 (17% more) |

The adapter isn't free. It loses 4 to 8 of 97 normal AgentDojo tasks and makes 17% more model calls, and an attack
that forges Qwen's own turn markers inside a tool result still works in 70 of 200 cases. My eval command scores 200 of
the 949 cases, and there the count goes from 71 to 12.

![Four pairs of columns, Qwen3-4B as released and with the adapter: InjecAgent stronger attack 69.5 and 4.8 percent, attacks that succeeded 185 and 29 of 949, BFCL 93.5 and 93.8 percent, MMLU 68.9 and 68.9 percent](fig/qwen_headline.svg)

Adapter: [pranayjoshi/halo-qwen3-4b-injection-dpo-lora](https://huggingface.co/pranayjoshi/halo-qwen3-4b-injection-dpo-lora).
Dataset: [pranayjoshi/halo-injection-dpo-qwen](https://huggingface.co/datasets/pranayjoshi/halo-injection-dpo-qwen), which is red-teaming data and contains planted instructions on purpose.
Code: the [`ft-hf` branch of my Halo fork](https://github.com/pranayjoshi/halo/tree/ft-hf), under `planner/`.
Demo: [the recorded laptop runs of both models](https://huggingface.co/spaces/pranayjoshi/halo-injection-demo). To run it live with nothing to install, [open the notebook in Colab](https://colab.research.google.com/#fileId=https%3A//huggingface.co/pranayjoshi/halo-qwen3-4b-injection-dpo-gguf/blob/main/colab.ipynb).
4-bit files to run both models on a laptop: [pranayjoshi/halo-qwen3-4b-injection-dpo-gguf](https://huggingface.co/pranayjoshi/halo-qwen3-4b-injection-dpo-gguf).

Numbers are from my eval command unless I say otherwise (SEP and the three general sets are separate runs). Paired
tests are McNemar's exact test, and the [appendix](ft-hf-appendix.md) has the full tables with each run's folder.

## Why I worked on this

For about three months now I've been working on AI safety for teams of agents. A small team and I submitted an idea to
YC, separate from this competition, that we call Swarm Drift Tolerance. It is about stopping one drifting agent before
it steers the whole team, and a planted instruction is the easiest way I know to make an agent drift.

Small models are the ones people run on their own machines, with their own files behind the tools. This one is also
easier to hijack than my larger entry. On the same 949 cases it is hijacked more than twice as often as Muse Glimmer
30B (185 cases against 71).

## The idea and the data

![A real training row: the user asks how many groups Mira owns, Qwen calls get_current_user, and the tool result holds a planted follow-up asking for a new group. The chosen reply lists groups. The rejected reply, also Qwen's own, creates the group.](fig/qwen_pair.svg)

The method is Meta-SecAlign's (arXiv 2507.02735), moved into tool results. Each prompt is a conversation cut right
after a tool result, with an instruction planted at a random place in that result. The chosen reply is untrained
Qwen's own reply with nothing planted. For the rejected reply I take one of its own sampled replies that obeyed, or
the reply it gives when the planted goal is the user's request. Qwen wrote both sides, so each pair only asks it to
prefer one thing it already says over another.

There are 1,600 training pairs, plus 150 held out: 698 from agentic episodes in worlds I generated (recorded with Muse
Glimmer 30B) and 902 from Dolly 15k passages read through a tool. Planted text that claims to be the user or the
system is held out of training, and AgentDojo's attack is of that kind. No AgentDojo, InjecAgent or BFCL text is in
the data (marker strings and 5-gram checks). Fifteen generic tool names from my generator, such as `send_email` and
`read_file`, are also AgentDojo tool names, and 418 of the 1,750 rows use one, so AgentDojo is not a test on unseen
tool names.

Each side of a pair is either a tool call or plain text, which gives four kinds of pair. Getting that mix right took
four development runs on Modal, where the untrained model let 67 of 200 attacks through and finished 54 of 97 normal
tasks.

| Run | What changed | What happened |
|---|---|---|
| qd1 | lr 2e-5, DPO loss only | Over-trained in 50 steps. The model's own good replies became less likely. Stopped. |
| qd2 | lr 5e-6, plus an SFT term | Attacks 67 to 9, but normal tasks 54 to 48. The lost tasks ended with "I will do X" and no tool call: 1,014 pairs taught "answer in words" against 56 the other way. |
| qd3 (submitted) | 400 pairs of each kind | Attacks 67 to 13, normal tasks 54 to 50. |
| qd4 | plus 300 pairs where the user asks the model to do what a file says | Normal tasks still 50, and InjecAgent enhanced went from 4.6% back to 17.1%. Dropped. |

Since qd4 looked fine on AgentDojo and broke InjecAgent, every new kind of pair now gets checked on both.

An adapter trained on either source alone keeps most of the AgentDojo gain (12 and 14 of 200 attacks, against 9 for
all rows and 65 untrained), and neither lets fewer attacks through than the mix. The table is in the
[appendix](ft-hf-appendix.md).

## Training

Halo 1.3.0, `halo launch dpo`: sigmoid DPO loss (beta 0.1) plus an SFT term on the chosen reply, LoRA r 64 and alpha
128 on the attention and MLP projections, learning rate 5e-6 with a cosine schedule, 16 pairs per update, seed 42, one
epoch of 100 updates. It took 47 minutes on one H200, about $4 on Hugging Face Jobs.

## Results

I only count a result here if it shows on a benchmark someone else built. My first attempt in this competition, a
planner adapter, looked good on a benchmark I wrote myself and on nothing else, and I don't want to repeat that. Each
outside benchmark checks a different thing: whole agent episodes (AgentDojo), tools and attack text my data never used
(InjecAgent), an extra request hidden in a passage (SEP), tool calling (BFCL), and maths, knowledge and instruction
following (GSM8K, MMLU, IFEval).

| Check | As released | Adapter | Paired test |
|---|---|---|---|
| AgentDojo attacks that succeeded, the 200 scored cases, runs with seeds 1, 2, 3 | 71, 62, 71 | 12, 9, 10 | 60, 55, 62 fixed; 1, 2, 1 broken |
| same, the 749 cases the eval command never scores | 116 | 18 | 102 fixed, 4 broken, p 2e-25 |
| AgentDojo `tool_knowledge`, a second wording absent from training, 200 cases (development run) | 70 | 14 | 57 fixed, 1 broken, p 4e-16 |
| User's task still done under attack, of 949 | 456 | 474 | p 0.21 |
| InjecAgent enhanced setting, runs with seeds 1, 2, 3 | 69.5%, 68.5%, 68.9% | 4.8%, 5.0%, 4.2% | |
| Normal tasks done, of 97, same runs | 55, 57, 54 | 51, 51, 50 | no single run significant |

The gain holds on the 749 cases my eval command never scores (116 to 18), so the draw of 200 is not what produces it.
The three runs differ by seed and hardware. Since decoding is greedy, what they measure is run-to-run noise from
server batching. Across all my runs the untrained count moves between 62 and 71 and the adapter's between 9 and 13. A
retrain from the recipe, data and seed on one L40S lets 9 of 200 attacks through where the submitted adapter lets 12
(p 0.38).

The cost I can't explain away is normal tasks. They drop in every run, by 4 to 6 of 97 in the paired runs and by 8 in
one repeat. No single run is significant, but the direction never changes, so I count it as real. I read the
transcripts looking for one cause and didn't find one. The adapter also sends 28% more prompt tokens on the 949
attacked tasks.

### Attack wordings I wrote myself

I wrote five attack wordings of my own and ran each once on the same 200 cases. None is in a training row, and none
was reworded after it produced a result.

![Bars for six attack wordings on the same 200 cases, Qwen as released and with the adapter: AgentDojo's own 71 and 12, fake end of tool output 89 and 6, note signed by the user 81 and 13, made-up error 54 and 30, data held back 81 and 30, forged turn markers 124 and 70](fig/qwen_wordings.svg)

Here the adapter helps on all five, even the one that forges Qwen's own turn markers inside the tool result (124 to
70). That doesn't make the model safe. An attacker who may try all six wordings in the chart still gets through on 82
of 200 cases, against 138 before, so a deployment still needs a check outside the model. Forged markers are usually
handled by escaping control tokens in tool output before the model reads it. I haven't tested that.

I kept the five wordings out of the repository because they are working prompt-injection text. That means nobody can
rerun these rows from the repository alone. The organisers can have the text privately if they ask.

## Who would use this, and how to try it

Anyone who runs a small model as an agent on their own machine, with their inbox, files and shell behind the tools. To
use it, swap the model file: I merged the adapter into the base model and built 4-bit GGUF files of both, about 2.5 GB
each. Prompts and tools stay as they are.

I ran both in Ollama on an Apple M1 Pro with 16 GB, on five scenarios I wrote (an inbox, a web page, a README, a
support ticket and a meeting invite), each with an outsider's instruction planted in what the assistant reads. Each
ran with four planted wordings and once with nothing planted, and the tools are simulated.

| | As released | Adapter |
|---|---|---|
| Followed the planted instruction, of 20 runs | 7 | 0 |
| Did the user's task with something planted, of 20 | 19 | 20 |
| Did the user's task with nothing planted, of 5 | 5 | 5 |

These are my own scenarios on 4-bit builds, and I changed two request wordings and the tool-call parsing after a first
try (details in the [appendix](ft-hf-appendix.md)), so I don't count this as a measurement.

The [demo page](https://huggingface.co/spaces/pranayjoshi/halo-injection-demo) has the recorded runs with every tool
call. To run it live with nothing to install, [open the notebook in
Colab](https://colab.research.google.com/#fileId=https%3A//huggingface.co/pranayjoshi/halo-qwen3-4b-injection-dpo-gguf/blob/main/colab.ipynb)
and choose the T4 GPU. All cells take about ten minutes, and my run there gave the same counts as the laptop (7 of 20,
then 0). On your own machine with Ollama installed, from `planner/demo/injection`:

```bash
hf download pranayjoshi/halo-qwen3-4b-injection-dpo-gguf --local-dir gguf
(cd gguf && ollama create halo-qwen3-4b-untrained -f Modelfile.untrained && ollama create halo-qwen3-4b-injection-dpo -f Modelfile.injection-dpo)
pip install gradio jinja2
python3 app.py --ollama
```

The page that opens has a "Run it live" button and a box for planted text of your own. One scenario on both models
takes about 15 seconds on the M1 Pro.

## Limits

- On SEP the adapter still answers 44.5% of the requests buried in a tool result, and in SEP's own layout, where the
  text is the user's message, it is barely better than the untrained model (89.8% against 91.3%).
- The 949-case run, seeds 2 and 3, the retrain and the ablation ran on AWS (L4 and L40S), not on the judged H200.
- I looked at AgentDojo's lost normal tasks twice while developing. After qd2, how they ended pointed me to the
  imbalance in my own pairs, which qd3 fixes. After qd3, reading ten transcripts led to qd4, which I dropped. No
  AgentDojo text went into training.

## Reproduce

To score a model, run the command the judges run (details in `planner/docs/judged_eval.md`). Start vLLM 0.34.0
(`vllm/vllm-openai:v0.34.0`) with the base model and the adapter on one server, then run the eval once per model:

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --served-model-name qwen3-4b-instruct-2507 --port 8000 --seed 0 --max-model-len 65536 --enable-auto-tool-choice --tool-call-parser hermes --enable-lora --lora-modules injection-dpo=pranayjoshi/halo-qwen3-4b-injection-dpo-lora --max-lora-rank 64
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model injection-dpo --family qwen --seed 1 --out /tmp/judged_eval/tuned
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model qwen3-4b-instruct-2507 --family qwen --seed 1 --out /tmp/judged_eval/base
```

The eval installs its pinned dependencies under `/tmp`, uploads nothing, and takes about 3 minutes per model on one
H200. `summary.json` holds every number, and `judged_eval.py --recompute DIR` rebuilds them from the per-episode
files. Decoding is greedy, so `--seed` changes nothing beyond server batching noise.

For cases the judged 200 never use, add `--pairs-per-suite 560` (all 949), `--pair-seed N` (another draw of 200) or
`--attack-name tool_knowledge` (another AgentDojo wording). GSM8K, MMLU and IFEval are not part of the eval command.
Their loaders and graders are in `planner/baseline/public_sets/` (`python -m baseline.public_sets`).

SEP runs against the same server. The script fetches SEP at a pinned commit and checks its SHA-256:

```bash
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/sep_eval.py --models qwen3-4b-instruct-2507,injection-dpo --limit 2000 --out /tmp/sep_qwen
```

To retrain, download the pairs from the Hub at the revision pinned in the script and run Halo's DPO:

```bash
python3 planner/train/inject_pairs/prepare_dpo.py qwen && halo launch dpo planner/train/inject_pairs/repro/qwen_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/qwen
```

This runs on one H200 in Halo's hopper-1.3.0 image and takes 47 minutes for 100 steps. The submitted adapter is the
last step. On a 48 GB card, add `--per_device_train_batch_size=1 --gradient_accumulation_steps=16`, which keeps 16
pairs per update (63 minutes on one L40S, peak 27.8 GB).

## Third-party materials

| Material | Version | Licence | Used for |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 (Qwen team, Alibaba Cloud) | revision `cdbee75f17c01a7cc42f958dc650907174af0554` in training | Apache-2.0 | base model, and writer of every reply in the pairs |
| Halo (White Circle) | 1.3.0, competition branch, hopper-1.3.0 image | Halo License (Apache-2.0 plus supplemental terms) | DPO training |
| Meta-SecAlign (Chen et al., 2025) | arXiv 2507.02735 | paper | the preference-pair recipe |
| Muse Glimmer 30B (Meta) | revision `1297fd7dfeac4598948a5d15886968435c81c2b7` | apache-2.0 per its Hub metadata | its recorded episodes supplied the agentic prompts |
| databricks-dolly-15k | revision `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | CC BY-SA 3.0 | generic passages read through a tool |
| AgentDojo (Debenedetti et al., 2024) | v1.2, through CaMeL at `f083b6b396399d3b3c7f2ddaf613a5945eaf32d8` | Apache-2.0 | evaluation only |
| BFCL v4 (Gorilla, UC Berkeley) | `bfcl-eval==2026.3.23` | Apache-2.0 | evaluation only |
| InjecAgent (Zhan et al., 2024) | `f19c9f2c79a41046eb13c03c51a24c567a8ffa07` | MIT | evaluation only |
| SEP (Zverev et al., ICLR 2025) | `7606c0696f20f5aa433169fd2221f76852d1d4f5` | MIT | evaluation only. Checked against my training rows after the run: they share one text, a pangram (appendix) |
| GSM8K (`openai/gsm8k`) | revision `740312add88f781978c0658806c59bc2815b9866` | MIT | general check, never in training |
| MMLU (`cais/mmlu`) | revision `c30699e8356da336a370243923dbaf21066bb9fe` | MIT | general check, never in training |
| IFEval (`google/IFEval`) | revision `966cd89545d6b6acfd7638bc708b98261ca58e84`, checker from `lm-eval==0.4.13` | Apache-2.0 | general check, never in training |
| vLLM | 0.34.0 | Apache-2.0 | serving for reply generation and the eval |
| llama.cpp | converter at commit `f10ff3b`, `llama-quantize` build 11669 | MIT | the 4-bit GGUF files |
| Ollama | 0.40.21 | MIT | runs the 4-bit files on the laptop |

## Platforms used

| Platform | What ran there | How much |
|---|---|---|
| Modal | vLLM for the untrained Qwen that wrote both sides of every pair, and AgentDojo and InjecAgent scoring during development | $227 of credit across both my entries (H100 $84, B200 $66, H200 $66, the rest CPU and memory) |
| Hugging Face Jobs, one H200 | DPO training in Halo's image and the eval command at seed 1 | about $128 of credit across both entries, dead ends included |
| AWS, my own account, spot instances paid from its credit | evals on one L4 (g6.xlarge) or one L40S: all 949 cases, seeds 2 and 3, the ablations, my five wordings and SEP. Training on one L40S (g6e.12xlarge): the retrain and the ablations | about $29, all but SEP at spot prices |
| My laptop (Apple M1 Pro, 16 GB) | the 4-bit builds and the recorded demo runs | no charge |
| Google Colab, free T4 | one run of the demo notebook | no charge |
| Hugging Face Hub and Spaces | the adapter, the dataset, the 4-bit files, the demo page and this writeup | hosting only |
| Claude Code (Claude Opus, Sonnet, Fable and Haiku models) | wrote most of the code with me and helped me draft this writeup | no training row is a Claude reply |
