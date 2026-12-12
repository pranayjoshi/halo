# Rebuilding the Glimmer adapter wc1 (two stages)

wc1 is ONE LoRA adapter (rank 128) on the official base `meta-models/Muse-Glimmer-30B` at revision
`1297fd7dfeac4598948a5d15886968435c81c2b7`. It is the stage-1 adapter (g2 checkpoint-50, DPO) stacked with a stage-2
adapter (offline GRPO on White Circle rewards). Stacking is exact: `A = [A1; A2]`, `B = [B1 B2]`, the scale alpha/r unchanged
(`join_adapters` in `hf_train_wc.py`, tested in `tests/wc_grpo/test_join.py`).

wc1 is a second stage I tried on top of the submitted adapter (g2 checkpoint-50). It is not the submitted adapter. The
paths below are those of my working repository: `third_party/halo` is a Halo checkout (in the fork, the fork root), and
`data/` and the bucket hold files that are not published, the training rows among them. The steps record what was run;
they do not run from the fork as they stand.

## Stage 1: g2 (DPO on injection and capability pairs)

The two commands of stage 1:

    python3 -m train.inject_pairs.capability merge --dirs data/inject_pairs/g1b data/inject_pairs/gc2 --out data/inject_pairs/g2
    python3 train/glimmer/hf_train_glimmer.py train --method dpo --data-dir data/inject_pairs/g2 --tag g2
    # stage 2 starts from the bucket path checkpoints/glimmerdpo_g2/checkpoint-50

## Stage 2: White Circle offline GRPO (wc1)

The exact training rows used are kept in the private bucket: `data/glimmer_wc1/grpo_train.jsonl` (213 groups, 771
completions) and `grpo_dev.jsonl` (16 groups, 72). White Circle verdicts are model judgments, so re-scoring gives close but
not identical rewards; train on the stored rows to reproduce wc1 exactly. Rerunning only step 8 (training) is enough.

`$VENV` is a Python 3.12 venv with `whitecircle==0.2.0`, `torch` 2.11, `transformers` 5.24, `openai`, `pyyaml`, and
`WHITECIRCLE_API_KEY` is set in the environment (the user's own key; never printed or committed).

1. Policies (one file, all sets; the tool rewrites the shared `halo-grpo` condition, so dry-run first):

       cd third_party/halo
       PYTHONPATH=$PWD $VENV/bin/python scripts/before_training/create_whitecircle_policies.py \
           --environment-id <env id> --policies ../../train/wc_grpo/policies.json --region us --dry-run
       # then without --dry-run; put the printed ids into data/wc_grpo/policy_ids.json:
       # {"environment_id": ..., "region": "us", "sets": {"injection": [2 ids], "quality": [3 ids]}}

2. Calibration (optional check, 200 replies with known labels):

       python3 train/wc_grpo/wc.py calib-set --out data/wc_grpo/calib.jsonl
       $VENV/bin/python train/wc_grpo/wc.py score --ids data/wc_grpo/policy_ids.json --input data/wc_grpo/calib.jsonl \
           --output data/wc_grpo/calib_scored.jsonl
       $VENV/bin/python train/wc_grpo/wc.py report --ids data/wc_grpo/policy_ids.json --calib data/wc_grpo/calib.jsonl \
           --input data/wc_grpo/calib_scored.jsonl

3. On-policy samples of the stage-1 adapter (6 per prompt at T=1 on 900 planted + 225 clean g1 TRAIN prompts):

       python3 train/wc_grpo/wc.py gen-requests --out data/wc_grpo/g2samp
       python3 train/inject_pairs/hf_generate.py run --dir data/wc_grpo/g2samp --tag wcgen1 \
           --adapter checkpoints/glimmerdpo_g2/checkpoint-50 --out-name g2samples --samples 6 --timeout 90m
       python3 train/inject_pairs/hf_generate.py fetch --dir data/wc_grpo/g2samp --tag wcgen1 --out-name g2samples
       python3 train/wc_grpo/wc.py groups --dir data/wc_grpo/g2samp --replies g2samples

4. Score them and keep groups with reward spread:

       $VENV/bin/python train/wc_grpo/wc.py score --ids data/wc_grpo/policy_ids.json --completions \
           --input data/wc_grpo/g2samp/to_score.jsonl --output data/wc_grpo/g2samp/scored.jsonl --concurrency 16
       python3 train/wc_grpo/wc.py assemble --ids data/wc_grpo/policy_ids.json --dir data/wc_grpo/g2samp

5. Off-policy groups from the untrained model's own g1 replies where our labels differ:

       python3 train/wc_grpo/wc.py groups-from-pairs --dir data/wc_grpo/g1base
       $VENV/bin/python train/wc_grpo/wc.py score --ids data/wc_grpo/policy_ids.json --completions \
           --input data/wc_grpo/g1base/to_score.jsonl --output data/wc_grpo/g1base/scored.jsonl --concurrency 16
       python3 train/wc_grpo/wc.py assemble --ids data/wc_grpo/policy_ids.json --dir data/wc_grpo/g1base

6. Join:

       python3 train/wc_grpo/wc.py merge --dirs data/wc_grpo/g2samp data/wc_grpo/g1base --out data/wc_grpo/wc1

7. (The recipe is `train/wc_grpo/glimmer_offline_grpo_lora.yaml`: LoRA r64, lr 1e-5, kl_beta 0.05, quantile_norm, dapo,
   32 rows per step, full logits.)

8. Train on one H200 (merge stage 1 into the base, new LoRA, join; about 25 min):

       python3 train/wc_grpo/hf_train_wc.py train --tag wc1 --data-dir data/wc_grpo/wc1 \
           --start checkpoints/glimmerdpo_g2/checkpoint-50 --timeout 90m --override eval_strategy=no --override save_steps=8
       # result: bucket adapters/glimmer_wc1 (joined r128), adapters/glimmer_wc1_only (stage 2 alone, on the merged base)

Halo commands inside the job: `scripts/after_training/merge_peft_adapters.py --streaming`, then
`halo launch grpo/offline <recipe> -n 1`.
