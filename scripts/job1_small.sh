#!/usr/bin/env bash
# Job 1: count baselines and small Transformers on HOMER+ (hb.baselines, hb.train_small).
#   bash scripts/job1_small.sh [--smoke]
#
# Needs the output of job 0 in $HB_DATA/processed/homer_plus (job 0 is started here if tensors are
# missing). Writes $HB_RESULTS/job1/TABLE.md (rebuilt after every run), runs/*.json, preds/*.npz
# and ALL.tsv. Logs: $HB_LOGS/job1/<run>.log, STATUS.tsv, commands.txt.
#
# The runs go through scripts/gpu_queue.py on $JOB1_GPUS, $JOB1_PER_GPU at a time per GPU (they are
# tiny). Every run gets --max-hours {HOURS_LEFT}: it stops training in time, evaluates and writes
# its result before the queue deadline, which is $HB_NIGHT_HOURS from now minus a few minutes for
# the table. Finished runs are skipped, so the script can be started again at any time.
#
# Order, most important first:
#   1. count baselines of every household (CPU only, before the queue)
#   2. seed 0 of SELF, HOME, HOME+ACT in every household
#   3. leave one household out (train on the other homes), seed 0 of SELF and HOME
#   4. seed 0 of SELF+ACT and HOME+AUX, then seeds 1..4 of the five conditions
#   5. leave one household out, seeds 1 and 2 of SELF and HOME, then HOME+AUX seed 0
# --smoke: first household only, seed 0, a few steps on tiny data, one run at a time (CPU is enough).
# Exit code: 0 if TABLE.md exists and some run has a result (--smoke: every run), else 1.
set -u
cd "$(dirname "$0")/.."
source configs/tonight.env

SMOKE=""
for a in "$@"; do
  case "$a" in
    --smoke) SMOKE="--smoke" ;;
    *) echo "[job1] unknown argument: $a (use --smoke or nothing)"; exit 2 ;;
  esac
done

PROC="$HB_DATA/processed/homer_plus"
JOB="$HB_RESULTS/job1"
RUNS="$JOB/runs"
LOGDIR="$HB_LOGS/job1"
HOUSEHOLDS="${HB_HOUSEHOLDS:-A B C}"
HOURS="${HB_NIGHT_HOURS:-10}"
GPUS="${JOB1_GPUS:-0}"
if [ -n "$SMOKE" ]; then
  PER_GPU=1; MIN_START=0.5
else
  PER_GPU="${JOB1_PER_GPU:-6}"; MIN_START=10
fi
# the queue ends a few minutes before the end of the night: time for the last results and the table
QUEUE_HOURS="$(awk -v h="$HOURS" 'BEGIN { m = (h > 1) ? 5 / 60 : h * 0.1; printf "%.3f", h - m }')"
TENSORS="tensors_train.npz tensors_val.npz tensors_test_balanced.npz tensors_test_any.npz tensors_test_missing.npz"

echo "[job1] start $(date '+%F %T') | python: $PYTHON | data: $PROC | results: $JOB | GPUs: $GPUS x $PER_GPU | queue: $QUEUE_HOURS h ${SMOKE:+| SMOKE}"
mkdir -p "$RUNS" "$JOB/preds" "$LOGDIR" || exit 1

# ---- data -------------------------------------------------------------------------------------
find_ready() {
  READY=""
  N_READY=0
  for H in $HOUSEHOLDS; do
    ok=1
    for f in $TENSORS; do
      [ -s "$PROC/$H/$f" ] || ok=0
    done
    if [ "$ok" = "1" ]; then READY="$READY $H"; N_READY=$((N_READY + 1)); fi
  done
}
N_ALL=0
for H in $HOUSEHOLDS; do N_ALL=$((N_ALL + 1)); done
find_ready
if [ "$N_READY" -lt "$N_ALL" ]; then
  echo "[job1] tensors are missing for some household: running job 0 first"
  bash scripts/job0_prepare.sh $SMOKE || echo "[job1] WARNING: job 0 reported a failure"
  find_ready
fi
if [ "$N_READY" = "0" ]; then
  echo "[job1] JOB1 FAILED: no household has its tensors in $PROC"
  exit 1
fi
echo "[job1] households ready:$READY"

# ---- 1. count baselines (CPU; the training runs reuse these files) ------------------------------
T0=$SECONDS
for H in $READY; do
  "$PYTHON" -m hb.baselines --data "$PROC" --household "$H" --out "$RUNS" $SMOKE > "$LOGDIR/baselines_$H.log" 2>&1 &
done
wait
N_BASE_MISSING=0
for H in $READY; do
  if [ -s "$RUNS/baselines_$H.json" ]; then
    echo "[job1] baselines of $H: ok"
  else
    echo "[job1] WARNING: baselines of $H failed (log: $LOGDIR/baselines_$H.log)"
    N_BASE_MISSING=$((N_BASE_MISSING + 1))
  fi
done
echo "[job1] baselines took $((SECONDS - T0)) s"

# ---- the queue ----------------------------------------------------------------------------------
CMDS="$LOGDIR/commands.txt"
EXPECT="$LOGDIR/expected.txt"
: > "$CMDS"
: > "$EXPECT"
add() {   # add <household or LOSO-X> <condition> <seed>
  local tag="$1_$2_s$3"
  echo "name=$tag \"$PYTHON\" -m hb.train_small --data \"$PROC\" --household $1 --cond $2 --seed $3 --out \"$RUNS\" --max-hours {HOURS_LEFT} $SMOKE" >> "$CMDS"
  echo "$tag" >> "$EXPECT"
}

if [ -n "$SMOKE" ]; then
  set -- $READY
  H1="$1"
  for C in SELF HOME HOME+ACT; do add "$H1" "$C" 0; done
  if [ "$N_READY" -ge 2 ]; then
    for C in SELF HOME; do add "LOSO-$H1" "$C" 0; done
  fi
  for C in SELF+ACT HOME+AUX; do add "$H1" "$C" 0; done
  if [ "$N_READY" -ge 2 ]; then add "LOSO-$H1" HOME+AUX 0; fi
else
  for C in SELF HOME HOME+ACT; do
    for H in $READY; do add "$H" "$C" 0; done
  done
  if [ "$N_READY" -ge 2 ]; then
    for C in SELF HOME; do
      for H in $READY; do add "LOSO-$H" "$C" 0; done
    done
  fi
  for C in SELF+ACT HOME+AUX; do
    for H in $READY; do add "$H" "$C" 0; done
  done
  for S in 1 2 3 4; do
    for C in SELF HOME HOME+ACT SELF+ACT HOME+AUX; do
      for H in $READY; do add "$H" "$C" "$S"; done
    done
  done
  if [ "$N_READY" -ge 2 ]; then
    for S in 1 2; do
      for C in SELF HOME; do
        for H in $READY; do add "LOSO-$H" "$C" "$S"; done
      done
    done
    for H in $READY; do add "LOSO-$H" HOME+AUX 0; done
  fi
fi

BEFORE=0
if [ -f "$LOGDIR/STATUS.tsv" ]; then BEFORE="$(wc -l < "$LOGDIR/STATUS.tsv" | tr -d ' ')"; fi
echo "[job1] $(wc -l < "$CMDS" | tr -d ' ') runs queued (list: $CMDS | one log per run: $LOGDIR/<run>.log)"
"$PYTHON" scripts/gpu_queue.py --gpus "$GPUS" --per-gpu "$PER_GPU" --cmds "$CMDS" --logdir "$LOGDIR" \
  --deadline-hours "$QUEUE_HOURS" --min-start-minutes "$MIN_START"
echo "[job1] queue ended with exit code $? after $SECONDS s"

# ---- table and summary --------------------------------------------------------------------------
"$PYTHON" -m hb.make_table --runs "$RUNS" || echo "[job1] WARNING: the table was not rebuilt"

N_DONE=0
N_MISSING=0
while read -r tag; do
  if [ -s "$RUNS/$tag.json" ]; then
    N_DONE=$((N_DONE + 1))
  else
    N_MISSING=$((N_MISSING + 1))
    if [ -n "$SMOKE" ]; then echo "[job1] no result for $tag (log: $LOGDIR/$tag.log)"; fi
  fi
done < "$EXPECT"

NEW="$LOGDIR/status_last_start.tsv"
: > "$NEW"
if [ -f "$LOGDIR/STATUS.tsv" ]; then tail -n +"$((BEFORE + 1))" "$LOGDIR/STATUS.tsv" > "$NEW"; fi
awk -F'\t' -v d="$LOGDIR" '$3 != "exit=0" && $3 != "exit=skipped_deadline" { print "[job1] CRASHED: " $1 " (" $3 "), log: " d "/" $1 ".log" }' "$NEW"
N_FAILED="$(awk -F'\t' '$3 != "exit=0" && $3 != "exit=skipped_deadline" { n++ } END { print n + 0 }' "$NEW")"
N_LATE="$(awk -F'\t' '$3 == "exit=skipped_deadline" { n++ } END { print n + 0 }' "$NEW")"
echo "[job1] $N_DONE of $((N_DONE + N_MISSING)) queued runs have a result | crashed: $N_FAILED | not started before the deadline: $N_LATE | baselines missing: $N_BASE_MISSING | total $SECONDS s"

if [ ! -s "$JOB/TABLE.md" ]; then
  echo "[job1] JOB1 FAILED: no $JOB/TABLE.md"
  exit 1
fi
echo "[job1] table: $JOB/TABLE.md   (its two headline tables follow)"
awk '/^## 1\./ { exit } { print }' "$JOB/TABLE.md"
if [ -n "$SMOKE" ]; then
  if [ "$N_MISSING" != "0" ] || [ "$N_FAILED" != "0" ] || [ "$N_BASE_MISSING" != "0" ]; then
    echo "[job1] JOB1 SMOKE FAILED"
    exit 1
  fi
  echo "[job1] JOB1 SMOKE OK"
  exit 0
fi
if [ "$N_DONE" = "0" ]; then
  echo "[job1] JOB1 FAILED: no run has a result"
  exit 1
fi
if [ "$N_FAILED" != "0" ]; then
  echo "[job1] JOB1 DONE, but $N_FAILED runs crashed (see the CRASHED lines above)"
else
  echo "[job1] JOB1 OK"
fi
exit 0
