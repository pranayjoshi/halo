#!/bin/bash
# Local builds of the Qwen entry: the untrained model and the adapter merged into it, each as one 4-bit GGUF file
# that llama.cpp or Ollama runs on a laptop.
#
#   bash ../local/build_gguf.sh [work dir, default runs/local]
#
# Needs: uv, git, the hf CLI and llama.cpp's llama-quantize on PATH.
# Downloads about 8 GB (the base model) and uses about 35 GB of disk while it runs; the two results are about 2.5 GB each.
set -euo pipefail
WORK=${1:-runs/local}
BASE_ID=Qwen/Qwen3-4B-Instruct-2507
BASE_REV=cdbee75f17c01a7cc42f958dc650907174af0554
ADAPTER_ID=${ADAPTER_ID:-pranayjoshi/halo-qwen3-4b-injection-dpo-lora}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK" && cd "$WORK" && WORK=$(pwd)
say() { echo "[$(date '+%H:%M:%S')] $*"; }

say "python environment"
[ -d venv ] || uv venv -q --python 3.12 venv
uv pip install -q --python venv/bin/python torch transformers peft safetensors sentencepiece protobuf numpy
say "llama.cpp converter"
[ -d llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp llama.cpp
uv pip install -q --python venv/bin/python -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt 2>/dev/null || uv pip install -q --python venv/bin/python gguf
say "download base and adapter"
hf download "$BASE_ID" --revision "$BASE_REV" --local-dir base -q
hf download "$ADAPTER_ID" --local-dir adapter -q
say "merge"
[ -f merged/config.json ] || venv/bin/python "$HERE/merge_lora.py" --base base --adapter adapter --out merged
for name in base merged; do
  out=qwen3-4b-instruct-2507-$([ $name = base ] && echo untrained || echo injection-dpo)
  say "convert $name"
  [ -f $out.f16.gguf ] || venv/bin/python llama.cpp/convert_hf_to_gguf.py $name --outtype f16 --outfile $out.f16.gguf
  say "quantize $name"
  [ -f $out.Q4_K_M.gguf ] || llama-quantize $out.f16.gguf $out.Q4_K_M.gguf Q4_K_M
done
ls -la "$WORK"/*.Q4_K_M.gguf
say "done"
