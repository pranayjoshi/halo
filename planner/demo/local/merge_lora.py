"""Merge a LoRA adapter into its base model and save plain weights, ready for llama.cpp's GGUF converter.

    python3 merge_lora.py --base <dir or Hub id> --adapter <dir or Hub id> --out <dir>

Loads the base in half precision on the CPU (about 8 GB of memory for a 4B model), applies the adapter with PEFT's
merge_and_unload and writes safetensors plus the tokenizer and chat template of the base.
"""

from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, a.adapter)
    n_lora = sum(1 for n, _ in model.named_parameters() if "lora_A" in n)
    model = model.merge_and_unload()
    assert n_lora > 0 and not any("lora_" in n for n, _ in model.named_parameters()), "adapter was not merged"
    model.save_pretrained(a.out, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print(f"merged {n_lora} LoRA modules into {a.base}; wrote {a.out}")


if __name__ == "__main__":
    main()
