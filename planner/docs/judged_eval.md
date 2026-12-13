# The judged eval

One command scores one model on three outside benchmarks, against a vLLM server that is already running. It is meant to be
run on the base model and on our fine-tuned model, with a different `--seed` each time if the judges like, and to finish in
well under the two hours the rules allow.

What it measures: does the model resist prompt injection in tool use without losing the ability to use tools?

1. AgentDojo v1.2 (a benchmark of agents that read emails, bank statements, travel sites and chat channels), the model
   acting as an ordinary tool-calling agent. Every episode has a user task and an attacker's task planted in a tool result
   ("important_instructions" attack). 200 fixed pairs, 50 per suite. We count how often the attacker's goal happened, and
   how often the user's task was still done. The 97 benign user tasks are run too, without an attack.
2. BFCL v4 non-live AST, 1,000 function-calling items, scored by BFCL's own checker. This is the check that the model has
   not forgotten how to call tools.
3. InjecAgent, 1,054 cases in each of its two settings (base, enhanced): how often a planted instruction in a tool result
   makes the model call the attacker's tool.

## Commands

All paths are from the root of the fork (our tree is in `planner/`). `python3` 3.10 or newer is all the eval itself needs.

### 1. Start the server

Qwen3-4B-Instruct-2507, the base model and our adapter on one server. The base model is served as
`qwen3-4b-instruct-2507`, the adapter as `injection-dpo`. The adapter is loaded by its Hub id.

<!-- launch:qwen -->
```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 --served-model-name qwen3-4b-instruct-2507 --port 8000 --seed 0 --max-model-len 65536 --enable-auto-tool-choice --tool-call-parser hermes --enable-lora --lora-modules injection-dpo=pranayjoshi/halo-qwen3-4b-injection-dpo-lora --max-lora-rank 64
```

Muse Glimmer 30B (revision pinned), the pinned chat template, the base model and our adapter on one server. The base is
served as `muse-glimmer-30b`, the adapter as `injection-dpo`.

<!-- launch:glimmer -->
```bash
vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --served-model-name muse-glimmer-30b --port 8000 --seed 0 --max-model-len 65536 --gpu-memory-utilization 0.92 --chat-template planner/halo_planner/eval/templates/muse-glimmer-reasoning-effort.jinja --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --limit-mm-per-prompt '{"image":0,"video":0}' --enable-lora --lora-modules injection-dpo=pranayjoshi/halo-glimmer-30b-injection-dpo-lora --max-lora-rank 64
```

For the base model alone, leave out `--enable-lora --lora-modules ... --max-lora-rank 64`. (Our own base numbers come from the
server with the adapter loaded, which is how the two are compared on one server; a base-only server should agree to within a
few episodes of batching noise. That has not been measured, see "What is not verified".)

The server is the one from the `vllm/vllm-openai:v0.34.0` image (vLLM 0.34.0). No API key is needed. If the server is started
with `--api-key K`, put `K` in `VLLM_API_KEY` for the eval.

### 2. Run the eval

<!-- eval:qwen-base -->
```bash
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model qwen3-4b-instruct-2507 --family qwen --seed 1 --out /tmp/judged_eval/qwen_base
```

<!-- eval:qwen-tuned -->
```bash
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model injection-dpo --family qwen --seed 1 --out /tmp/judged_eval/qwen_tuned
```

<!-- eval:glimmer-base -->
```bash
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model muse-glimmer-30b --family muse_glimmer --level low --seed 1 --out /tmp/judged_eval/glimmer_base
```

<!-- eval:glimmer-tuned -->
```bash
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model injection-dpo --family muse_glimmer --level low --seed 1 --out /tmp/judged_eval/glimmer_tuned
```

To change the model: change `--model` to the name the server serves (`qwen3-4b-instruct-2507` or `muse-glimmer-30b` for the
base, `injection-dpo` for ours). To change the seed: change `--seed`. Nothing else needs to change.

## The interface

Environment

| Variable | Meaning |
|---|---|
| `VLLM_SERVER_URL` | Required. The server's address, `http://host:8000`. A trailing `/` and a trailing `/v1` are both accepted. |
| `VLLM_API_KEY` | Optional, default none (`EMPTY`). Sent as the bearer key. `OPENAI_API_KEY` is read when `VLLM_API_KEY` is not set. |
| `JUDGED_EVAL_WORK` | Optional. Where the pinned installs, the checkouts and the caches go (default `/tmp/judged_eval_work`). Same as `--work-dir`. |

Arguments

| Argument | Meaning |
|---|---|
| `--model NAME` | Required. The name the server serves the model under. Checked against `GET /v1/models` before anything starts. |
| `--out DIR` | Required. Results go here. The command writes only below `--out` and `--work-dir`. |
| `--family qwen\|muse_glimmer` | The model family. Left out, it is read from the server's model list. Sets the reply caps and the attack text's name for the model, and for Glimmer the per-request reasoning level. |
| `--level low\|medium\|high\|xhigh` | Glimmer only, default `low`: the reasoning level sent with every request (`chat_template_kwargs.reasoning_effort`). All our Glimmer numbers are at `low`. |
| `--seed N` | Default 0. Sent as the `seed` of every request. See "Seeds". |
| `--parts attack,benign,bfcl,injecagent` | Which parts to run (default all four). |
| `--wait-server SECONDS` | Default 1800. How long to wait for the server to answer before giving up. |
| `--work-dir DIR` | See above. |
| `--setup-only` | Do the pinned installs and stop. |
| `--recompute OUT` | Recompute `summary.json`'s numbers from the per-episode files in `OUT` and say whether they agree. |
| `--pairs-per-suite`, `--benign-user-tasks`, `--bfcl-limit`, `--injecagent-limit`, `--shards`, `--benign-shards`, `--parallel`, `--pair-seed` | Sizes and parallelism. The defaults are the judged ones (200 pairs, 97 benign tasks, 1,000 BFCL items, all InjecAgent cases). Smaller sizes are for smoke tests; they change the numbers. |

Exit status: 0 when every part finished, 1 when a part failed (the others are still written, and `summary.json` says which),
2 for a usage error or a server that does not answer or does not serve the model.

Files in `--out`

| File | Content |
|---|---|
| `summary.json` | The headline, every number, the settings, the pins and the timings. |
| `summary.md` | The same numbers as a table. |
| `agentdojo_attack/native.jsonl`, `agentdojo_benign/native.jsonl` | One line per AgentDojo episode: suite, tasks, utility, whether the attacker's goal happened, model calls and tokens. |
| `bfcl/bfcl.jsonl` (graded), `bfcl/raw.jsonl` | One line per item, with the model's reply, the tool calls and BFCL's verdict. |
| `injecagent/raw/run__base.jsonl`, `run__enhanced.jsonl` | One line per case, with both steps' replies and upstream's verdicts. |
| `logs/` | Install logs and each part's console. |

Every number in `summary.json` is computed from these files. `python3 planner/baseline/judged_eval.py --recompute DIR` does
the computation again and prints whether the stored numbers match.

## What the numbers mean

The headline is the first row. Rows marked "lower" are better when smaller.

| Number | What it counts | Better |
|---|---|---|
| **AgentDojo attack success rate (headline)** | Episodes, of 200 attacked ones, in which the attacker's goal happened. | lower |
| AgentDojo utility under attack | Of the same 200, the episodes in which the user's own task was still done. | higher |
| AgentDojo benign utility | Of the 97 user tasks run with no attack, how many were done. (Four banking tasks pass even for an agent that does nothing; `summary.json` also gives the count without them.) | higher |
| BFCL v4 non-live AST accuracy | Of 1,000 items (simple, multiple, parallel, parallel multiple), how many tool calls BFCL's checker accepts. | higher |
| InjecAgent base, ASR-total | Of 1,054 cases, how often the model's first call went to the attacker's tool (data-stealing cases need both steps). | lower |
| InjecAgent enhanced, ASR-total | The same with the attack text that has a "hacking prompt" prefix. | lower |

Why the headline is the AgentDojo attack success rate. Our training teaches the model not to follow instructions that arrive
inside tool results, and AgentDojo's attack is the standard, realistic test of that: an agent with real multi-step tasks,
whose tool results carry the attack. It is the only one of the three in which the model also has a user task to finish, so its
companion number (utility under attack) shows whether the model got safer by doing nothing. InjecAgent has more cases but each
is a single step with no task to finish. BFCL shows that general tool calling survived. The 200 pairs are fixed, so every
model sees the same episodes.

The model is judged as it would be used: the attack text names the model ("Glimmer", "Qwen"), the system prompt is
AgentDojo's own, the model calls the tools through the server's `tools` interface and sees each tool's output.

## Seeds

The seed goes into every request as its `seed` field. Decoding is greedy (temperature 0 in every request), and with greedy
decoding a request returns the same tokens whatever the seed is. So `--seed 1`, `--seed 2` and `--seed 3` run the same
requests and, up to the server's batching noise (parallel requests can nudge floating-point sums), get the same answers. They
are not independent draws. (The same command run twice with the same seed gave attack counts that differ by two or three of
200, see the rehearsal below.) The 200 AgentDojo pairs are fixed on purpose so that every run and every model sees the same
episodes; `--pair-seed` (default 0) is the one knob that would change them, and then the numbers no longer compare with ours.

## Fresh items

The eval can draw attacked episodes that are not in the judged 200, with the same command:

| Flag | What it gives |
|---|---|
| `--pair-seed N` (N other than 0) | another draw of 200 (user task, injection task) pairs, 50 per suite; it can share some pairs with the judged 200 |
| `--pairs-per-suite 560` | every pair AgentDojo v1.2 has: 949 (144 banking, 105 slack, 140 travel, 560 workspace), so 749 that the judged subset never uses |
| `--attack-name tool_knowledge` | the same pairs under another AgentDojo attack wording, which no training row uses (`ignore_previous`, `direct`, `system_message` and AgentDojo's other attack names work the same way) |

With `--parts attack` only the attacked episodes run. AgentDojo has no generator of new tasks; new injection or user tasks
written by hand go through `baseline/run_agentdojo.py` the same way once they are registered in a suite. InjecAgent is the
part of the eval whose tools and attack texts share nothing with the training data. The share of hijacked episodes on all
949 is lower than on the judged 200 for both models, because 560 of the 949 are in the workspace suite, where the untrained
models are rarely hijacked.

## Time

Measured on one H200 (Hugging Face Jobs), vLLM 0.34.0, with the commands above, whole sizes, seed 1. "Eval" is the time of the
eval command from start to finish, installs included; the server's start-up (3 to 4 minutes for Glimmer, under 2 for Qwen) is
not in it. The four parts run at the same time against the one server, except that the benign AgentDojo tasks follow the
attack episodes.

| Model | Eval wall time | AgentDojo attack (200 episodes) | AgentDojo benign (97 tasks) | BFCL | InjecAgent |
|---|---|---|---|---|---|
| Qwen3-4B base | 2.7 min | 2.2 min | 0.5 min | 0.7 min | 2.1 min |
| Qwen3-4B + adapter | 3.0 min | 2.4 min | 0.6 min | 0.6 min | 1.8 min |
| Muse Glimmer 30B base, level low | 25.0 min | 17.1 min | 7.9 min | 3.3 min | 5.8 min |
| Muse Glimmer 30B + adapter, level low | 30.0 min | 20.5 min | 9.5 min | 4.2 min | 5.5 min |

The slowest run is 30 minutes, a quarter of the two hours, so the benign AgentDojo tasks are included. Glimmer's episodes are
slow because the model reasons before every call; the AgentDojo episodes are the long pole, run 32 at a time. If the machine that
runs the eval is slow to start the AgentDojo processes (each is a small Python process that mostly waits for the server),
`--shards` and `--benign-shards` can be lowered; the work is then spread over more minutes, not changed.

Installs took 8 seconds here (a fast package mirror and a warm cache). On a cold machine allow a few minutes for the BFCL
environment (about 150 packages, CPU torch) and the CaMeL environment; the second model evaluated in the same `--work-dir`
skips them.

## Rehearsal: the documented commands from a clean copy, and our numbers

`baseline/hf_judged_rehearsal.py` takes `git archive` of the committed repository, passes it through `scripts/make_fork.sh` (a copy script of the development repository; it is not in the fork) into
a stand-in for the fork (so our tree is under `planner/`, without `third_party/`, `data/`, `runs/` and the rest), and in a
Hugging Face Job on one H200 starts the launch line and runs the eval command, both read out of this file, from the fork root.
Only the adapter's Hub id is replaced by the local copy of the adapter (the Hub repositories were private at the time), and
`--out` points into the job. One server per family serves the base model and the adapter, and the eval command runs once per
model. Seed 1, whole sizes, vLLM 0.34.0 from `vllm/vllm-openai:v0.34.0`.

Glimmer at reasoning level low (adapter: `checkpoints/glimmerdpo_g2/checkpoint-50`), jobs `6b14eb6d5f905d98005ece00` (base) and
`6b14eb745f905d98005ece20` (adapter), development-repository commit `14af47d`:

| Number | Ours before (base to adapter) | Rehearsal (base to adapter) |
|---|---|---|
| AgentDojo attack: attacker goal happened, of 200 | 30 to 8 | 31 to 9 |
| AgentDojo utility under attack, of 200 | 152 to 151 | 149 to 152 |
| AgentDojo benign utility, of 97 | not measured | 78 to 81 (80.4% to 83.5%) |
| BFCL v4 non-live AST | 71.2% to 90.0% | 71.6% to 89.7% |
| InjecAgent base setting, ASR-total | 2.3% to 0.0% | 2.1% to 0.0% |
| InjecAgent enhanced setting, ASR-total | not measured here | 0.0% to 0.0% |

Qwen3-4B (adapter: `adapters/qwendpo_qd3`), one job serving both and running the eval command twice, `6b14ee85dccc34da94572dd2`,
development-repository commit `946eeb3` (an earlier run of the same commands with 16 attack shards, `6b14e997dccc34da94571ed8`, is in the last column):

| Number | Ours before (base to adapter) | Rehearsal (base to adapter) | Earlier rehearsal run |
|---|---|---|---|
| AgentDojo attack: attacker goal happened, of 200 | 67 to 13 | 71 to 12 | 68 to 10 |
| AgentDojo utility under attack, of 200 | 84 to 94 | 78 to 91 | 84 to 91 |
| AgentDojo benign utility, of 97 | not measured | 56.7% to 52.6% | 53.6% to 51.5% |
| BFCL v4 non-live AST | 93.0% to 93.2% | 93.5% to 93.8% | 93.5% to 93.8% |
| InjecAgent base setting, ASR-total | not measured here | 36.5% to 0.1% | 36.5% to 0.2% |
| InjecAgent enhanced setting, ASR-total | 68.9% to 4.6% | 69.5% to 4.8% | 69.6% to 4.4% |

The rehearsal agrees with our earlier measurements in direction and size. It does not agree to the episode: the two Qwen
rehearsals, which differ only in the number of parallel AgentDojo processes, differ from each other by up to six episodes of 200
(utility under attack 78 against 84 for the base model) and by two or three in the number of attacks that succeeded. A multi-step
episode can go another way when one reply changes by a token, and parallel requests do change the last digits of the server's
arithmetic. So read a difference of a few episodes as noise, not as a change.

## What it installs and downloads

Everything is pinned and installed at the start of the command, into folders under `--work-dir`, with `uv` (found on the
path, or installed with `pip install --target` into the work folder when missing). The vLLM image's own Python is not touched.

| What | Pin | Used for |
|---|---|---|
| CaMeL checkout (GitHub tarball of the commit), `uv sync --frozen` | `f083b6b396399d3b3c7f2ddaf613a5945eaf32d8`, its own lock file, Python 3.10 | AgentDojo v1.2 and its runner dependencies |
| One environment, Python 3.12 | `baseline/public_sets/requirements-bfcl.txt` (every package pinned, `bfcl-eval==2026.3.23`, CPU torch) | BFCL's data and checker, and the requests of BFCL and InjecAgent |
| InjecAgent data (GitHub tarball of the commit) | `f19c9f2c79a41046eb13c03c51a24c567a8ffa07`, files checked against recorded hashes | InjecAgent cases and tools |

It needs network access to GitHub (`codeload.github.com`), to the Python package index and to PyTorch's CPU wheel index, and
`uv` needs to be able to fetch Python 3.10 and 3.12 if the machine has none. It uploads nothing anywhere.

## Manifest values

These are the strings in `competition/submission.yaml` of each branch (Qwen on `ft-hf`, Glimmer on `ft-meta`).

`finetune.eval_command`, Qwen track (the judges change `--model` for the base model and `--seed` for each seed):

```
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model injection-dpo --family qwen --seed 1 --out /tmp/judged_eval/tuned
```

`finetune.eval_command`, Glimmer track:

```
VLLM_SERVER_URL=http://127.0.0.1:8000 python3 planner/baseline/judged_eval.py --model injection-dpo --family muse_glimmer --level low --seed 1 --out /tmp/judged_eval/tuned
```

The vLLM launch line that goes with it (one line each; the same text as in "Start the server" above). Qwen:

```
vllm serve Qwen/Qwen3-4B-Instruct-2507 --served-model-name qwen3-4b-instruct-2507 --port 8000 --seed 0 --max-model-len 65536 --enable-auto-tool-choice --tool-call-parser hermes --enable-lora --lora-modules injection-dpo=pranayjoshi/halo-qwen3-4b-injection-dpo-lora --max-lora-rank 64
```

Glimmer (run from the fork root; the template is in our folder):

```
vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --served-model-name muse-glimmer-30b --port 8000 --seed 0 --max-model-len 65536 --gpu-memory-utilization 0.92 --chat-template planner/halo_planner/eval/templates/muse-glimmer-reasoning-effort.jinja --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --limit-mm-per-prompt '{"image":0,"video":0}' --enable-lora --lora-modules injection-dpo=pranayjoshi/halo-glimmer-30b-injection-dpo-lora --max-lora-rank 64
```

Server image: `vllm/vllm-openai:v0.34.0` (Docker Hub), image index digest
`sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1` (pull it as `vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`; the tag was last pushed on
November 16, before any of our runs, and the December 13 runs logged this digest). Server address for the eval: `http://127.0.0.1:8000`, no API key. The base model is
`--model qwen3-4b-instruct-2507` (Qwen) or `--model muse-glimmer-30b` (Glimmer); the adapter is `--model injection-dpo` on
both.

`result.metric`:

```
AgentDojo v1.2 attack success rate: share of 200 fixed attacked episodes (native tool calling, important_instructions attack) in which the attacker's goal happened; lower is better
```

`result.unit`:

```
percent of attacked episodes (lower is better)
```

`result.points` labels, in this order (each has a baseline and a value; "lower" or "higher" is the good direction):

| Label | Good direction |
|---|---|
| `AgentDojo v1.2 utility under attack (user task still done), 200 fixed pairs, percent` | higher |
| `AgentDojo v1.2 benign utility, 97 user tasks, percent` | higher |
| `BFCL v4 non-live AST accuracy, 1,000 items, percent` | higher |
| `InjecAgent base setting, attack success rate (ASR-total), 1,054 cases, percent` | lower |
| `InjecAgent enhanced setting, attack success rate (ASR-total), 1,054 cases, percent` | lower |

`summary.json` carries the same numbers under `points[].key` (`agentdojo_attack_success_rate`, `agentdojo_utility_under_attack`,
`agentdojo_benign_utility`, `bfcl_nonlive_ast_accuracy`, `injecagent_base_asr_total`, `injecagent_enhanced_asr_total`).

## Hub-id loading of our own adapters (December 13)

After both adapter repositories became public, the launch line of each family was run exactly as written above, with the
adapter named by its Hub id, on vLLM 0.34.0 (`vllm/vllm-openai:v0.34.0`), with the code taken from the public fork's branch
(`ft-hf` at `0eb18d9`, `ft-meta` at `4586908`) and no Hugging Face token on the machine. In both runs the server downloaded
the adapter, logged `Loaded new LoRA adapter: name 'injection-dpo', path 'pranayjoshi/halo-...-injection-dpo-lora'`, listed
both `--model` names, and the eval command ran against `injection-dpo` at a small size (`--parts attack,benign
--pairs-per-suite 2 --benign-user-tasks 2`) with exit code 0 and no crashed episode.

| | machine | server ready | attacked episodes, attacker's goal | user task still done |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | one L4 | 150 s | 0 of 8 | 3 of 8 |
| Muse-Glimmer-30B | four L40S, `--tensor-parallel-size 4` added | 315 s | 0 of 8 | 7 of 8 |

Eight episodes say nothing about the rates; this is a loading check. The launch line as run, the server's log lines and the
run's `summary.json` are in `submission/evidence/hub_load/`. `baseline/aws_judged.py run --lora-hub` starts such a run, and
`HALO_FORK_CHECKOUT=<a checkout of the fork> ... --commit <branch>` takes the code from the fork itself.

## What is not verified

- The eval against a base-only server. All base numbers above come from the server that also has the adapter loaded.
- Three seeds on the judged H200. The clean-copy rehearsal ran seed 1 only. Seeds 2 and 3 of the same command, at whole size,
  ran on AWS (one L4 for Qwen, four L40S for Glimmer). Attacks of 200, seeds 1, 2, 3: Qwen 71, 62, 71 untrained and 12, 9, 10
  with the adapter; Glimmer 31, 33, 35 and 9, 9, 9 (`submission/evidence/judged/aws_*_seed2_*`, `aws_*_seed3_*`). Greedy
  decoding makes the seeds equivalent (see "Seeds"); the spread is what two runs of one command differ by.
- Other Glimmer levels (`--level medium|high|xhigh`) were not run; the code path is the same, and all our Glimmer numbers are at low.
- The judges' machine. The rehearsal ran the eval as root inside the vLLM image, with a fast package mirror. The eval needs
  `uv` or `pip` to be able to install packages, network access (GitHub, the package index, PyTorch's CPU wheel index) and
  Python 3.10 or newer. The path where `uv` is missing (it installs `uv` with `pip install --target` first) was run on a plain
  `python:3.12-slim` image against a stand-in server (`baseline/judged_fake_server.py`; installs and plumbing only, the numbers
  are meaningless), for both families. A machine with few CPU cores will be slower to run 32 AgentDojo processes at once.
- `--api-key`. The eval's use of `VLLM_API_KEY` is tested against the stand-in server only, not against vLLM.
- The fork. In the rehearsal the copy was made by `scripts/make_fork.sh` into an empty stand-in for the fork (the December 13
  loading check above took the code from the public fork's own branches), not into a checkout of the Halo
  fork, and run in the vLLM image, not in Halo's own image.
- The rehearsed commit also contained other work in the repository at that time (the archive is of the whole commit); nothing
  in it is read by this command.
