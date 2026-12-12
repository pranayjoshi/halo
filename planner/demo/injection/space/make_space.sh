#!/bin/bash
# Put together the folder that is uploaded as the Hugging Face Space.
#
#   bash space/make_space.sh [out dir, default runs/local/space] [dir with the two .Q4_K_M.gguf files]
#
# Without the GGUF files the Space shows the recorded runs and the benchmark figures only. With them it also runs
# Qwen3-4B live on the Space's CPU, and requirements-live.txt (llama-cpp-python) becomes its requirements.txt.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(dirname "$HERE")
OUT=${1:-runs/local/space}
GGUF_DIR=${2:-}
rm -rf "$OUT" && mkdir -p "$OUT"
cp "$SRC"/{app.py,agent.py,scenarios.py,local_llama.py,chat_template.jinja,recorded.json,measured.json} "$OUT"/
[ -f "$SRC/recorded_glimmer.json" ] && cp "$SRC/recorded_glimmer.json" "$OUT"/
cp "$HERE/README.md" "$OUT"/
cp "$HERE/requirements.txt" "$OUT"/
if [ -n "$GGUF_DIR" ]; then
  mkdir -p "$OUT/models"
  for f in qwen3-4b-instruct-2507-untrained.Q4_K_M.gguf qwen3-4b-instruct-2507-injection-dpo.Q4_K_M.gguf; do
    [ -f "$GGUF_DIR/$f" ] || { echo "missing $GGUF_DIR/$f" >&2; exit 1; }
    cp "$GGUF_DIR/$f" "$OUT/models/"
  done
  cp "$HERE/requirements-live.txt" "$OUT/requirements.txt"
fi
ls -la "$OUT" && du -sh "$OUT"
