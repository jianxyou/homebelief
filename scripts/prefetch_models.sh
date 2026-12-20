#!/usr/bin/env bash
# Download the language models into $HF_HOME. Needs internet. About 160 GB in total.
# The jobs themselves never touch the network, so run this before submitting.
#   bash scripts/prefetch_models.sh
# Models already in the cache are not downloaded again.
# To fetch other models as well:  EXTRA_MODELS="org/name org/name2" bash scripts/prefetch_models.sh
set -uo pipefail
cd "$(dirname "$0")/.."
source configs/tonight.env

# This script is the one place that needs the network.
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
mkdir -p "$HF_HOME"

# Most important first: if the download is slow, the main runs can start with the first three.
MODELS="$SMOKE_MODEL $ZS_MODELS $LORA_MODEL $LORA_MODEL_BIG $ZS_MODELS_EXTRA ${LORA_MODEL_MID:-} ${LORA_MODELS_SMALL:-} ${EXTRA_MODELS:-}"

"$PYTHON" - $MODELS <<'EOF'
import os
import sys

from huggingface_hub import snapshot_download

patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.jinja"]
wanted, failed = [], []
for name in sys.argv[1:]:
    if name not in wanted:
        wanted.append(name)
for name in wanted:
    print("fetching", name, flush=True)
    try:
        path = snapshot_download(name, allow_patterns=patterns, max_workers=16)
        size = sum(
            os.path.getsize(os.path.join(d, f))
            for d, _, files in os.walk(path)
            for f in files
            if os.path.exists(os.path.join(d, f))
        ) / 1e9
        print("  ok   %s  %.1f GB  %s" % (name, size, path), flush=True)
    except Exception as exc:  # keep going: one missing model must not block the others
        failed.append(name)
        print("  FAILED %s: %r" % (name, exc), flush=True)
print()
print("model cache:", os.environ.get("HF_HOME"))
if failed:
    print("MODELS MISSING:", " ".join(failed))
    print("Runs that use a missing model fail on their own; the others still run.")
    sys.exit(1)
print("MODELS OK")
EOF
