#!/usr/bin/env bash
# Job 0: prepare the data. CPU only, a few minutes. Safe to run again: what exists is skipped.
#   bash scripts/job0_prepare.sh [--smoke]
#
# For every household (A B C) it writes into $HB_DATA/processed/homer_plus/<H>/ :
#   meta.json train.npz test.npz stats.json      preprocessed days            (hb.data.homer_plus)
#   queries_test_{balanced,any,missing}.jsonl    the fixed test sets, 10,000 queries each
#                                                (balanced = the main one: half away, half at the usual place)
#   queries_train.jsonl                          60,000 training queries for the language models
#   tensors_{train,val,test_balanced,test_any,test_missing}.npz       the same queries as arrays for job 1
#
# The raw data is read from $HB_RAW (default $HB_DATA/raw/HOMER_PLUS, see scripts/get_data.sh).
# --smoke: 3 train days and 2 test days per household and a few hundred queries. It never
# replaces existing files; a normal run replaces files left by a smoke run.
# Exit code: 0 if at least one household is complete (the other jobs can run), 1 otherwise.
set -u
cd "$(dirname "$0")/.."
source configs/tonight.env

SMOKE=""
for a in "$@"; do
  case "$a" in
    --smoke) SMOKE="--smoke" ;;
    *) echo "[job0] unknown argument: $a (use --smoke or nothing)"; exit 2 ;;
  esac
done

RAW="${HB_RAW:-$HB_DATA/raw/HOMER_PLUS}"
PROC="$HB_DATA/processed/homer_plus"
HOUSEHOLDS="${HB_HOUSEHOLDS:-A B C}"
WORKERS="${HB_WORKERS:-0}"          # 0 = every CPU this job may use (at most 32)
if [ -n "$SMOKE" ]; then
  N_TEST="${HB_N_TEST:-300}"; N_LLM="${HB_N_LLM_TRAIN:-600}"; N_TRAIN="${HB_N_TRAIN:-3000}"; N_VAL="${HB_N_VAL:-600}"
else
  N_TEST="${HB_N_TEST:-10000}"; N_LLM="${HB_N_LLM_TRAIN:-60000}"; N_TRAIN="${HB_N_TRAIN:-400000}"; N_VAL="${HB_N_VAL:-20000}"
fi

echo "[job0] start $(date '+%F %T') | python: $PYTHON | raw: $RAW | output: $PROC | households: $HOUSEHOLDS ${SMOKE:+| SMOKE}"
if [ ! -d "$RAW/HouseholdA/routines_train" ]; then
  echo "[job0] ERROR: raw data not found at $RAW. Run scripts/get_data.sh, or set HB_RAW to the HOMER_PLUS checkout."
  exit 1
fi
mkdir -p "$PROC" || exit 1

# Only one job0 at a time on the same output directory (job1 starts job0 itself if data is missing).
LOCK="$PROC/.job0.lock"
waited=0
while ! mkdir "$LOCK" 2>/dev/null; do
  owner=""
  [ -f "$LOCK/owner" ] && read -r owner < "$LOCK/owner"
  opid="${owner##* }"
  ohost="${owner%% *}"
  if [ -n "$owner" ] && [ "$ohost" = "$(hostname)" ] && ! kill -0 "$opid" 2>/dev/null; then
    echo "[job0] removing the lock of a job0 that is gone ($owner)"
    rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
    continue
  fi
  if [ "$waited" -ge 3600 ]; then
    echo "[job0] the lock $LOCK is older than an hour ($owner); taking it over"
    rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
    continue
  fi
  [ "$waited" = "0" ] && echo "[job0] another job0 is preparing the data ($owner); waiting for it"
  sleep 5
  waited=$((waited + 5))
done
echo "$(hostname) $$" > "$LOCK/owner"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT

FAIL=0
TIMES=""
step() {  # step <label> <command ...>
  local label="$1"; shift
  local t0=$SECONDS
  echo "[job0] >>> $label"
  if "$@"; then
    echo "[job0] <<< $label: ok ($((SECONDS - t0)) s)"
    TIMES="$TIMES
  $((SECONDS - t0)) s  $label"
  else
    echo "[job0] <<< $label: FAILED ($((SECONDS - t0)) s)"
    TIMES="$TIMES
  $((SECONDS - t0)) s  $label  FAILED"
    FAIL=1
  fi
}

# shellcheck disable=SC2086
step "preprocess households $HOUSEHOLDS" \
  "$PYTHON" -m hb.data.homer_plus --raw "$RAW" --out "$PROC" --households $HOUSEHOLDS --workers "$WORKERS" $SMOKE

for H in $HOUSEHOLDS; do
  if [ ! -f "$PROC/$H/meta.json" ]; then
    echo "[job0] household $H was not preprocessed; skipping its queries"
    FAIL=1
    continue
  fi
  step "$H: test set 'balanced' ($N_TEST queries)" \
    "$PYTHON" -m hb.data.queries --data "$PROC" --household "$H" --split test --qtype balanced --n "$N_TEST" --seed 0 \
      --out "$PROC/$H/queries_test_balanced.jsonl" --workers "$WORKERS" $SMOKE
  step "$H: test set 'any' ($N_TEST queries)" \
    "$PYTHON" -m hb.data.queries --data "$PROC" --household "$H" --split test --qtype any --n "$N_TEST" --seed 0 \
      --out "$PROC/$H/queries_test_any.jsonl" --workers "$WORKERS" $SMOKE
  step "$H: test set 'missing' ($N_TEST queries)" \
    "$PYTHON" -m hb.data.queries --data "$PROC" --household "$H" --split test --qtype missing --n "$N_TEST" --seed 0 \
      --out "$PROC/$H/queries_test_missing.jsonl" --workers "$WORKERS" $SMOKE
  step "$H: training set for the language models ($N_LLM queries)" \
    "$PYTHON" -m hb.data.queries --data "$PROC" --household "$H" --split train --qtype mixed --n "$N_LLM" --seed 0 \
      --out "$PROC/$H/queries_train.jsonl" --workers "$WORKERS" $SMOKE
  step "$H: tensors ($N_TRAIN train, $N_VAL validation queries)" \
    "$PYTHON" -m hb.data.tensors --data "$PROC" --household "$H" --n-train "$N_TRAIN" --n-val "$N_VAL" --seed 0 \
      --workers "$WORKERS" $SMOKE
done

READY=""
NOT_READY=""
for H in $HOUSEHOLDS; do
  ok=1
  for f in meta.json train.npz test.npz stats.json queries_test_balanced.jsonl queries_test_any.jsonl queries_test_missing.jsonl queries_train.jsonl \
           tensors_train.npz tensors_val.npz tensors_test_balanced.npz tensors_test_any.npz tensors_test_missing.npz; do
    [ -s "$PROC/$H/$f" ] || { ok=0; echo "[job0] missing: $PROC/$H/$f"; }
  done
  if [ "$ok" = "1" ]; then READY="$READY $H"; else NOT_READY="$NOT_READY $H"; fi
done

echo "[job0] time per step:$TIMES"
echo "[job0] total: $SECONDS s | size: $(du -sh "$PROC" 2>/dev/null | cut -f1)"
if [ -n "$READY" ] && [ -z "$NOT_READY" ] && [ "$FAIL" = "0" ]; then
  echo "[job0] JOB0 OK: households$READY are ready in $PROC"
  exit 0
elif [ -n "$READY" ]; then
  echo "[job0] JOB0 PARTIAL: ready:$READY | NOT ready:${NOT_READY:- none} | failed steps: see above. The other jobs can run on what is ready."
  exit 0
else
  echo "[job0] JOB0 FAILED: no household is ready"
  exit 1
fi
