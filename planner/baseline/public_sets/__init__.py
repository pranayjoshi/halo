"""Untrained against fine-tuned on four full-size public sets, paired by item (our own measurement).

    maths                  GSM8K test, all 1,319 questions         openai/gsm8k (MIT)
    general knowledge      MMLU test, all 14,042 questions         cais/mmlu (MIT)
    instruction following  IFEval, all 541 prompts                 google/IFEval (Apache-2.0), lm-eval's checker
    tool use               BFCL v4 non-live AST, 1,000 questions   bfcl-eval (Apache-2.0), its own AST checker

`sets` builds the items, `run` sends them to a chat endpoint, `score` grades them, `stats` pairs two arms.
The launcher is baseline/modal_public_sets.py.

    python -m baseline.public_sets summary runs/public_sets/<tag>      the table again, from the stored lines
"""
