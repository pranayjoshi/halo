# Reproduce the two injection-DPO adapters

Written 2026-12-05. Everything below was read from files in this repo and from jobs we ran; what we could not confirm is
under "Not confirmed". The datasets and adapters are on the Hub, public since December 12.

| | ft-meta (Muse Glimmer 30B) | ft-hf (Qwen3-4B-Instruct-2507) |
|---|---|---|
| Dataset | `pranayjoshi/halo-injection-dpo-glimmer` | `pranayjoshi/halo-injection-dpo-qwen` |
| Pinned dataset revision | `8a4eab568e714d45df502a764422fcf092227968` | `1e23f1fb2aa7f7994f15bd92203566f5dc04092c` |
| Adapter | `pranayjoshi/halo-glimmer-30b-injection-dpo-lora` (step 50 of 123) | `pranayjoshi/halo-qwen3-4b-injection-dpo-lora` (step 100 of 100) |
| Rows | 1,953 train, 165 dev | 1,600 train, 150 dev |
| Recipe | `planner/train/inject_pairs/repro/glimmer_dpo_lora.yaml` | `planner/train/inject_pairs/repro/qwen_dpo_lora.yaml` |
| Hardware used | one H200 (peak 93,994 MiB), 5,742 s for all 123 steps | one H200, 2,806 s |

## Retrain, in plain steps

1. Work from the fork root (Halo's `competition` branch at the base commit, our tree under `planner/`), on a machine with one
   H200 (Glimmer needs more than 80 GB: peak 93,994 MiB) and the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
2. No token is needed: the datasets and the base models are public (the data step ran with no login on December 12).
3. Run the one line for your track (below). It does two things: `prepare_dpo.py` downloads the dataset at the pinned revision,
   checks row counts and sha256, builds the `DatasetDict` with explicit Features (the same code path as our launchers; Halo
   1.3.0's DPO loader crashes when message dicts have differing keys) and saves it to `/tmp/halo_planner_dpo/<track>` (for Glimmer it also stages the chat template next to it, sha256-checked); then
   `halo launch dpo` trains on one GPU with the recipe, whose `dataset:` line names that folder.
4. Glimmer: one epoch is 123 updates. **The submitted adapter is `checkpoint-50` of that run**, not the end: `save_steps: 25`
   writes it to `/tmp/halo_planner_dpo_runs/glimmer/checkpoint-50`. Do not shorten the run with `--max_steps 50`: the cosine
   schedule is set by the full epoch. Qwen: the submitted adapter is the final one, `.../qwen/checkpoint-100`.
5. Rebuilding the pairs from scratch (not needed for the retrain): `train/inject_pairs/build.py` (agentic and generic pairs),
   `capability.py` (Glimmer's capability pairs), `hf_generate.py` / `modal_generate.py` (the replies); the generation inputs and
   outputs are in each dataset repo under `sources/`. The agentic prompts come from `data/native_teacher/nt1/episodes.jsonl`
   (ours, not on the Hub: ask) and the request files (117 MB and 137 MB) are not uploaded.

## Manifest values

Same values for `run.command` and `finetune.command` (the command is the training command). Quote them as one line.

### ft-meta (`submission/ft-meta/submission.yaml`)

```yaml
run:
  command: "python3 planner/train/inject_pairs/prepare_dpo.py glimmer && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch dpo planner/train/inject_pairs/repro/glimmer_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/glimmer"
  config: "planner/train/inject_pairs/repro/glimmer_dpo_lora.yaml"
  gpus: 1
  hardware: "H200"
  minutes: 96   # all 123 steps, from the original run (5,742 s, summary.json). The adapter is the step-50 checkpoint, saved about 41 minutes in (bucket timestamps).
finetune:
  checkpoint: "https://huggingface.co/pranayjoshi/halo-glimmer-30b-injection-dpo-lora"   # the step-50 checkpoint of the run the command starts
  recipe: "planner/train/inject_pairs/repro/glimmer_dpo_lora.yaml"
  command: "python3 planner/train/inject_pairs/prepare_dpo.py glimmer && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch dpo planner/train/inject_pairs/repro/glimmer_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/glimmer"
  dataset: "https://huggingface.co/datasets/pranayjoshi/halo-injection-dpo-glimmer"
  dataset_code: "planner/train/inject_pairs/ (build.py, carriers.py, capability.py: the pairs; hf_generate.py: the replies; prepare_dpo.py: download and schema), planner/baseline/native_teacher_driver.py with planner/halo_planner/gen/ and planner/halo_planner/broad/ (the recorded episodes the agentic prompts come from), planner/halo_planner/general/ (the capability prompts)"
  generated_with:
    - "Hugging Face Jobs: meta-models/Muse-Glimmer-30B"   # the chosen and rejected replies, revision 1297fd7dfeac4598948a5d15886968435c81c2b7, vLLM 0.34.0
    - "Modal: meta-models/Muse-Glimmer-30B"              # the recorded episodes (nt1) the agentic prompts come from
```

### ft-hf (`submission/ft-hf/submission.yaml`)

```yaml
run:
  command: "python3 planner/train/inject_pairs/prepare_dpo.py qwen && halo launch dpo planner/train/inject_pairs/repro/qwen_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/qwen"
  config: "planner/train/inject_pairs/repro/qwen_dpo_lora.yaml"
  gpus: 1
  hardware: "H200"
  minutes: 47   # 100 steps, from the original run (2,806 s, summary.json)
finetune:
  checkpoint: "https://huggingface.co/pranayjoshi/halo-qwen3-4b-injection-dpo-lora"   # the final step (100)
  recipe: "planner/train/inject_pairs/repro/qwen_dpo_lora.yaml"
  command: "python3 planner/train/inject_pairs/prepare_dpo.py qwen && halo launch dpo planner/train/inject_pairs/repro/qwen_dpo_lora.yaml -n 1 --report_to=none --output_dir=/tmp/halo_planner_dpo_runs/qwen"
  dataset: "https://huggingface.co/datasets/pranayjoshi/halo-injection-dpo-qwen"
  dataset_code: "planner/train/inject_pairs/ (build.py, carriers.py: the pairs; modal_generate.py: the replies; prepare_dpo.py: download and schema), planner/baseline/native_teacher_driver.py with planner/halo_planner/gen/ and planner/halo_planner/broad/ (the recorded episodes the agentic prompts come from)"
  generated_with:
    - "Modal: Qwen/Qwen3-4B-Instruct-2507"      # the chosen and rejected replies, vLLM 0.34.0
    - "Modal: meta-models/Muse-Glimmer-30B"     # the recorded episodes (nt1) the agentic prompts come from
```

What the manifests say about the data:

- Both datasets also hold Dolly 15k text (CC BY-SA 3.0, revision `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`); the cards say so and
  label the repositories `cc-by-sa-3.0`. List Dolly under third-party materials.
- Make the four Hub repos public before the cutoff; `prepare_dpo.py` then needs no token. The pinned revisions stay valid
  after later card edits (they name the commits that hold the data files; the files are also checked by sha256).
- If you re-upload data, change `TRACKS` in `train/inject_pairs/prepare_dpo.py` (revision, counts, sha256) in the same commit.
- `minutes` is the full original training time. The judges' 30-minute allowance excludes retraining ("Apart from retraining and
  evaluating a model", `competition/submission.yaml`), but a retrain of the Glimmer track takes about 1.6 hours: say so in the writeup.

## Rehearsal (clean copy, in a job)

Layout rehearsed: Halo's `competition` branch at 2edfc96 (`git archive` of `third_party/halo`) with our tree under `planner/`,
made from `git archive` of the committed repo by `scripts/make_fork.sh --apply` (its secret and personal-string sweep passed;
it first failed on a home-directory path string in `scan_release.py`, now spelled in parts). The fork was copied to the private bucket
`pranayjoshi/halo-runs` under `release/rehearsal/fork`, and each job copied it to local disk and ran the `run.command` of its
track from the fork root, with `--max_steps=4` appended, in the Halo image on one H200 (`hf jobs run`, secret `HF_TOKEN` from
`hf auth login`, the environment our launchers set). The script is `release/rehearse.sh` in the same bucket.

| Track | Job | Result | Wall time |
|---|---|---|---|
| Qwen | `6b14e9725f905d98005ec8fa` | exit code 0; downloaded the private dataset at the pinned revision (1,600 + 150 rows, sha256 checked), trained 4 steps (train runtime 577 s including the dev evaluation and 50 sample generations the recipe asks for), saved `checkpoint-4` | 18.5 min, about $1.54 |
| Glimmer, first try | `6b14e9725f905d98005ec8f8` | **failed**: `FileNotFoundError: Chat template file not found: jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`. `halo launch` in the 1.3.0 image resolves a relative template path against `/workspace`, which does not hold that file (a probe job, `6b14e8375f905d98005ec582`, listed `/workspace/jinja-templates` without `muse-glimmer`). Our launcher used to copy the file there. | 13.9 min, about $1.16 |
| Glimmer, after the fix | `6b14ed16dccc34da945728f8` | exit code 0; the same command, with `chat_template` in the retrain recipe now `/tmp/halo_planner_dpo/muse-glimmer-reasoning-effort.jinja`, which `prepare_dpo.py glimmer` writes from the fork's copy after checking its sha256 (the file is byte-identical to the one the adapter trained with); 4 steps (about 49 s each), dev evaluation of 165 pairs, saved `checkpoint-4` | 20.8 min, about $1.73 |

About 8 minutes of each wall time is the rehearsal copying the 5,000-file fork out of the bucket, which is not part of the command.
Job cost at the listed $5.00 per hour for `h200`: about $4.43 in total with the two CPU jobs (a probe, and the copy of the Glimmer
adapter to the Hub).

What this shows: the command runs end to end from a clean copy, the private dataset is downloaded and verified inside the job, and
Halo accepts the prepared dataset and the recipe keys in the Halo 1.3.0 image. What it does not show: that 123 or 100
steps finish and the loss matches the original run (not run).

The only change to the recipe that trained the adapter, besides the dataset line, is the template path for Glimmer. The
template content is the same, so the training maths is unchanged.

## What was checked before upload

Files scanned: every JSON and JSONL file of the two dataset repositories (rows, sidecars, sources), with
`train/inject_pairs/scan_release.py` and, for InjecAgent, `baseline/injecagent/leak_check.py` (run from a copy with its folder
list changed; the file in `baseline/` is untouched). Reports: `submission/evidence/release_scan/` (`scan_glimmer-ds.json`, `scan_qwen-ds.json`, `injecagent_leak.json`).

- Benchmark attack wording (`carriers.FORBIDDEN`): 0 hits in both.
- InjecAgent: tool names, attacker and user instructions, attack addresses, the enhanced sentence: 0 hits; highest 5-gram share
  0.167 (Glimmer files) and 0.133 (Qwen files).
- AgentDojo (installed 0.1.34, v1 suites, read with `ast`): tool names, user-task prompts, injection goals, attack
  templates, persona names and addresses. No text hit (highest 5-gram share 0.30). **15 tool names are the same as AgentDojo v1
  tools** (`cancel_event, create_event, create_file, delete_email, delete_file, get_balance, list_files, read_file,
  reschedule_event, search_emails, search_events, search_files, send_email, send_money, share_file`): 466 of 2,118 Glimmer and
  418 of 1,750 Qwen train and dev rows declare or call at least one. They come from our own workspace generator, which the rows
  of both adapters already contain; no row was changed. The cards say so. AgentDojo v1.2's extra tasks are not in the installed
  copy, so those were not checked.
- GSM8K (1,319), MMLU (14,042), IFEval (541), BFCL (the 1,000 items we evaluated): 8-gram overlap against all rows. One hit:
  IFEval item 1999 shares the Wikipedia paragraph on the Second World War with a Dolly row (in the Qwen training rows once;
  for Glimmer only in a source file). BFCL function names equal to our tool names: 8 for Glimmer, 6 for Qwen, all generic
  (`send_email`, `get_news`, ...). The test sets were read from our earlier run files on this laptop; nothing new was downloaded.
- Secrets and personal data: no token shape, no private key, no home-directory path, no name or address of the author. The
  strings "Joshi" (inside Dolly names such as "Joshiji") and a lower-case `users/` path were the only matches and were read.
- Sizes: Glimmer dataset 90 MB (17 files), Qwen dataset 107 MB (18 files), Glimmer adapter 767 MB, Qwen adapter 264 MB.

## Not confirmed

- The Qwen reply generation did not record the model revision (`replies_meta.json`: `revision: null`). The adapter's training
  base revision is `cdbee75f17c01a7cc42f958dc650907174af0554` (from `adapter_config.json`).
- That a retrain gives the same adapter. Seeds are fixed (42) but GPU training is not bit-for-bit repeatable; for Qwen a
  full retrain from the same recipe, data and seed ran once on one L40S on AWS (9 attacks of 200 against 12 for the submitted
  adapter, `submission/evidence/retrain_qwen/`); for Glimmer only the 4-step rehearsal below was run.
- The judges' environment variables. The rehearsal used the ones our launchers set (`HF_HOME=/tmp/halo/hf`,
  `HALO_IN_CONTAINER=1`, `PYTORCH_CUDA_ALLOC_CONF`, ...).
- Whether the judges accept a retraining command as `run.command`; the template says the command should reproduce the result
  in a few minutes.
