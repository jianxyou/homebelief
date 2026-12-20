#!/usr/bin/env bash
# Job 2: language models (zero-shot and LoRA) as one queue over $JOB2_GPUS, most important first.
#   bash scripts/job2_llm.sh            # the night's queue; every command stops at the deadline
#   bash scripts/job2_llm.sh --smoke    # two tiny commands with $SMOKE_MODEL through the same queue
# It can be started several times with different JOB2_GPUS: with HB_CLAIMS set, the queues share
# the command list and every command runs once.
set -u
cd "$(dirname "$0")/.."
source configs/tonight.env

SMOKE=0
if [ "${1:-}" = "--smoke" ]; then SMOKE=1; fi

GPUS="$(echo ${JOB2_GPUS:-1 2 3 4 5 6 7} | tr ',' ' ')"
GPU_TAG="$(echo "$GPUS" | tr ' ' '_')"
DATA="$HB_DATA/processed/homer_plus"
PY="$PYTHON"

slug() { echo "$1" | sed 's|.*/||; s|[^A-Za-z0-9._-]|_|g'; }
others() { case "$1" in A) echo "B C" ;; B) echo "A C" ;; *) echo "A B" ;; esac; }

CLAIM_ARGS=""
if [ -n "${HB_CLAIMS:-}" ]; then CLAIM_ARGS="--claim-dir $HB_CLAIMS/job2"; fi

if [ "$SMOKE" = "1" ]; then
  OUT="${HB_RESULTS:?}/job2_smoke"
  LOGDIR="${HB_LOGS:?}/job2_smoke"
  rm -rf "$OUT" "$LOGDIR"
  mkdir -p "$OUT" "$LOGDIR"
  CMDS="$LOGDIR/cmds_gpus_$GPU_TAG.txt"
  {
    echo "name=smoke_zs $PY -m hb.llm.zeroshot --smoke --model $SMOKE_MODEL --cond SELF HOME+ACT --mode cold habits --data $DATA --out $OUT/zeroshot --max-hours {HOURS_LEFT}"
    echo "name=smoke_lora $PY -m hb.llm.lora --smoke --model $SMOKE_MODEL --cond HOME --mode habits --tag smoke_lora --data $DATA --out $OUT/lora --max-hours {HOURS_LEFT}"
  } > "$CMDS"
  "$PY" scripts/gpu_queue.py --gpus "$GPUS" --cmds "$CMDS" --logdir "$LOGDIR" --deadline-hours "${HB_NIGHT_HOURS:-0.5}" --min-start-minutes 0
  "$PY" -m hb.llm.score --table "$OUT"
  ok=1
  grep -q "^smoke_zs.*exit=0" "$LOGDIR/STATUS.tsv" || ok=0
  grep -q "^smoke_lora.*exit=0" "$LOGDIR/STATUS.tsv" || ok=0
  [ -s "$OUT/zeroshot/TABLE.md" ] || ok=0
  [ -s "$OUT/lora/smoke_lora/final.json" ] || ok=0
  [ -s "$OUT/lora/smoke_lora/adapter/adapter_model.safetensors" ] || ok=0
  if [ "$ok" = "1" ]; then
    echo "job2 smoke: OK (table: $OUT/TABLE.md)"
    exit 0
  fi
  echo "job2 smoke: FAILED"
  cat "$LOGDIR/STATUS.tsv"
  tail -n 40 "$LOGDIR"/smoke_*.log
  exit 1
fi

OUT="$HB_RESULTS/job2"
LOGDIR="$HB_LOGS/job2"
mkdir -p "$OUT" "$LOGDIR"
CMDS="$LOGDIR/cmds_gpus_$GPU_TAG.txt"
N_TEST="${JOB2_N_TEST:-5000}"
M8="${LORA_MODEL:-Qwen/Qwen3-8B}"
M32="${LORA_MODEL_BIG:-Qwen/Qwen3-32B}"
set -- ${ZS_MODELS:-Qwen/Qwen3-8B Qwen/Qwen3-32B}
ZS_FIRST="$1"
shift
ZS_REST="$*"
ZS="$PY -m hb.llm.zeroshot --device cuda --data $DATA --out $OUT/zeroshot --max-hours {HOURS_LEFT}"
LORA="$PY -m hb.llm.lora --device cuda --data $DATA --out $OUT/lora --n-test $N_TEST --max-hours {HOURS_LEFT}"

loso() {  # model, short name, held-out household, condition, mode, seed, extra arguments
  local tag="$2_loso_$3_$(slug "$4")_$5"
  if [ "$6" != "0" ]; then tag="${tag}_s$6"; fi
  echo "name=$tag $LORA --model $1 --cond $4 --mode $5 --seed $6 --train-households $(others "$3") --test-households $3 --n-train 60000 --tag $tag $7"
}

{
  # a. zero-shot, the first model: cold then habits; SELF, HOME, HOME+ACT
  echo "name=zs_$(slug "$ZS_FIRST") $ZS --model $ZS_FIRST --n-test $N_TEST --cond SELF HOME HOME+ACT --mode cold habits"
  # b. LoRA 8B leave-one-household-out, cold: train on two households (30,000 lines each), test on the third
  for C in SELF HOME; do for H in A B C; do loso "$M8" lora8 "$H" "$C" cold 0 ""; done; done
  # c. LoRA 8B within-household: one adapter over A+B+C (30,000 lines each), no habit line
  for C in SELF HOME HOME+ACT; do
    echo "name=lora8_within_$(slug "$C") $LORA --model $M8 --cond $C --mode cold --train-households A B C --test-households A B C --n-train 90000 --tag lora8_within_$(slug "$C")"
  done
  # d. zero-shot, the other main models: cold then habits; SELF, HOME
  for M in $ZS_REST; do
    echo "name=zs_$(slug "$M") $ZS --model $M --n-test $N_TEST --cond SELF HOME --mode cold habits"
  done
  # e. zero-shot, extra models: cold; SELF, HOME; first 3,000 queries of each test set
  for M in ${ZS_MODELS_EXTRA:-}; do
    echo "name=zsx_$(slug "$M") $ZS --model $M --n-test 3000 --cond SELF HOME --mode cold"
  done
  # f. LoRA 32B leave-one-household-out, cold, held-out A, at most 60,000 lines
  for C in SELF HOME; do loso "$M32" lora32 A "$C" cold 0 "--train-tokens 4000"; done
  # g. LoRA 8B leave-one-household-out with the habit line; then seeds 1 and 2 of (b)
  for C in SELF HOME; do for H in A B C; do loso "$M8" lora8 "$H" "$C" habits 0 ""; done; done
  for S in 1 2; do for C in SELF HOME; do for H in A B C; do loso "$M8" lora8 "$H" "$C" cold "$S" ""; done; done; done
  # h. for the hours that are left: 32B on the other two folds; the oracle-activity upper bound in a new home;
  #    twice the training data; a 14B model
  for H in B C; do for C in SELF HOME; do loso "$M32" lora32 "$H" "$C" cold 0 "--train-tokens 4000"; done; done
  for H in A B C; do loso "$M8" lora8 "$H" HOME+ACT cold 0 ""; done
  for C in SELF HOME; do for H in A B C; do loso "$M8" lora8big "$H" "$C" cold 0 "--n-train 120000"; done; done
  for C in SELF HOME; do loso "${LORA_MODEL_MID:-Qwen/Qwen3-14B}" lora14 A "$C" cold 0 ""; done
  # i. only reached if the night is longer than the list above; most useful first
  #    i1. one training home instead of two, same number of training lines: does a second home help?
  for X in A B C; do for C in SELF HOME; do
    tag="lora8_one_${X}_$(slug "$C")_cold"
    echo "name=$tag $LORA --model $M8 --cond $C --mode cold --train-households $X --test-households $(others "$X") --n-train 60000 --tag $tag"
  done; done
  #    i2. smaller models fine-tuned the same way (size curve after fine-tuning); then 14B on the other two folds
  for M in ${LORA_MODELS_SMALL:-}; do
    short="lora$(slug "$M" | sed 's/^Qwen3-//; s/B$//; s/\.//g')"      # lora4, lora17, lora06
    for C in SELF HOME; do for H in A B C; do loso "$M" "$short" "$H" "$C" cold 0 ""; done; done
  done
  for H in B C; do for C in SELF HOME; do loso "${LORA_MODEL_MID:-Qwen/Qwen3-14B}" lora14 "$H" "$C" cold 0 ""; done; done
  #    i3. less training data (20,000 and 6,000 lines): how much data from other homes is needed?
  for N in 20000 6000; do for C in SELF HOME; do for H in A B C; do
    loso "$M8" "lora8n$((N / 1000))k" "$H" "$C" cold 0 "--n-train $N"
  done; done; done
  #    i4. three passes over the training data instead of one
  for C in SELF HOME; do for H in A B C; do loso "$M8" lora8ep3 "$H" "$C" cold 0 "--epochs 3"; done; done
  #    i5. the extra zero-shot models with the habit line
  for M in ${ZS_MODELS_EXTRA:-}; do
    echo "name=zsxh_$(slug "$M") $ZS --model $M --n-test 3000 --cond SELF HOME --mode habits"
  done
  #    i6. seeds 3 and 4 of (b)
  for S in 3 4; do for C in SELF HOME; do for H in A B C; do loso "$M8" lora8 "$H" "$C" cold "$S" ""; done; done; done
} > "$CMDS"

# stop 12 minutes before the end of the night: time for the table and for packing the results
HOURS="$("$PY" -c "print(max(0.05, float('${HB_NIGHT_HOURS:-10}') - 0.2))")"
echo "job2: $(grep -c . "$CMDS") commands in $CMDS | GPUs $GPUS | $HOURS hours | logs in $LOGDIR"
"$PY" scripts/gpu_queue.py --gpus "$GPUS" --cmds "$CMDS" --logdir "$LOGDIR" --deadline-hours "$HOURS" $CLAIM_ARGS
"$PY" -m hb.llm.score --table "$OUT"
exit 0
