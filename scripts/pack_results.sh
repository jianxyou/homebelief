#!/usr/bin/env bash
# Pack what should be sent back into outbox/. Run by run_all.sh at the end;
# run it by hand if the job was cut off before it finished:
#   bash scripts/pack_results.sh
#   bash scripts/pack_results.sh --quick    # only the small archive, under a fixed name
#                                           # (run_all.sh does this every 20 minutes)
set -u
cd "$(dirname "$0")/.."
source configs/tonight.env

QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1
STAMP="$(date +%m%d_%H%M)"
OUT="${HB_OUTBOX:-$HB_ROOT/outbox}"
mkdir -p "$OUT" "$HB_RESULTS"

# Which code produced these results: the commit and any local change. Both go into the small archive.
if git -C "$HB_ROOT" rev-parse HEAD > /dev/null 2>&1; then
  {
    echo "commit: $(git -C "$HB_ROOT" rev-parse HEAD)"
    echo "packed: $(date '+%F %T') on $(hostname)"
    echo "files changed since that commit (git status --short):"
    git -C "$HB_ROOT" status --short
  } > "$HB_RESULTS/CODE_VERSION.txt" 2>/dev/null
  git -C "$HB_ROOT" diff > "$HB_RESULTS/local_changes.diff" 2>/dev/null
fi

# 1. Small: tables, metrics, logs. No model weights, no per-query files.
if [ "$QUICK" = "1" ]; then SMALL="$OUT/homebelief_results_latest.tar.gz"; else SMALL="$OUT/homebelief_results_$STAMP.tar.gz"; fi
tar -czf "$SMALL.tmp" \
  --exclude='*.safetensors' --exclude='*.pt' --exclude='*.bin' --exclude='*.npz' --exclude='*.jsonl' --exclude='checkpoint-*' \
  -C "$(dirname "$HB_RESULTS")" "$(basename "$HB_RESULTS")" \
  -C "$(dirname "$HB_LOGS")" "$(basename "$HB_LOGS")" 2>/dev/null
mv -f "$SMALL.tmp" "$SMALL"
echo "packed (small, send this first): $SMALL  $(du -h "$SMALL" 2>/dev/null | cut -f1)"
[ "$QUICK" = "1" ] && exit 0

# 2. Per-query predictions of every run (lets us redo any analysis without a GPU).
if find "$HB_RESULTS" \( -name '*.npz' -o -name '*.jsonl' \) 2>/dev/null | grep -q .; then
  PREDS="$OUT/homebelief_preds_$STAMP.tar.gz"
  ( cd "$(dirname "$HB_RESULTS")" && find "$(basename "$HB_RESULTS")" \( -name '*.npz' -o -name '*.jsonl' \) -print0 | tar -czf "$PREDS" --null -T - ) 2>/dev/null
  echo "packed (per-query predictions): $PREDS  $(du -h "$PREDS" 2>/dev/null | cut -f1)"
fi

# 3. LoRA adapters, if any (final adapters only, no intermediate checkpoints).
if find "$HB_RESULTS" -name 'adapter_model.safetensors' -not -path '*checkpoint-*' 2>/dev/null | grep -q .; then
  ADAPT="$OUT/homebelief_adapters_$STAMP.tar"
  ( cd "$(dirname "$HB_RESULTS")" && find "$(basename "$HB_RESULTS")" \( -name 'adapter_model.safetensors' -o -name 'adapter_config.json' \) -not -path '*checkpoint-*' -print0 | tar -cf "$ADAPT" --null -T - ) 2>/dev/null
  echo "packed (adapters): $ADAPT  $(du -h "$ADAPT" 2>/dev/null | cut -f1)"
fi

# 4. Imagined homes (the JSON lines; the sampled days can be rebuilt from them).
if ls "$HB_DATA"/imagined/*.jsonl > /dev/null 2>&1; then
  HOMES="$OUT/homebelief_imagined_$STAMP.tar.gz"
  ( cd "$HB_DATA" && find imagined -maxdepth 1 -type f \( -name '*.jsonl' -o -name '*.json' -o -name '*.txt' -o -name '*.md' \) -print0 | tar -czf "$HOMES" --null -T - ) 2>/dev/null
  echo "packed (imagined homes): $HOMES  $(du -h "$HOMES" 2>/dev/null | cut -f1)"
fi

echo "Everything to send back is in: $OUT"
