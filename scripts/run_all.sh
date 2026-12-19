#!/usr/bin/env bash
# Run everything for tonight on ONE node with 8 GPUs.
#   bash scripts/run_all.sh
# Safe to run again: finished work is skipped. Each job writes its results as it goes,
# so whatever is done when the node is taken back is kept.
#
#   job 0  prepare the data (CPU)                                    then jobs 1 and 2 start
#   job 1  small models                    GPU $JOB1_GPUS            afterwards the GPU joins job 2
#   job 2  language models, one queue      GPUs $JOB2_GPUS
#   job 3  imagined homes                  GPU $JOB3_GPUS all night, GPU $JOB4_GPUS for the first part
#   job 4  train on imagined homes, test on HOMER+   GPU $JOB4_GPUS  afterwards the GPU joins job 2
set -u
cd "$(dirname "$0")/.."
source configs/tonight.env
mkdir -p "$HB_LOGS" "$HB_RESULTS"

STATUS="$HB_RESULTS/STATUS.txt"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }

NIGHT="$HB_NIGHT_HOURS"
export HB_RUN_ID="$(date +%m%d_%H%M%S)"
export HB_CLAIMS="$HB_LOGS/claims_$HB_RUN_ID"        # lets several queues share the job 2 list
export HB_DEADLINE_EPOCH="$("$PYTHON" -c "import sys, time; print(int(time.time() + float(sys.argv[1]) * 3600))" "$NIGHT")"
hours_left() { "$PYTHON" -c "import sys, time; print('%.3f' % max((float(sys.argv[1]) - time.time()) / 3600.0, 0.0))" "$HB_DEADLINE_EPOCH"; }
SHARE_HOURS="$("$PYTHON" -c "import sys; print('%.3f' % (float(sys.argv[1]) * float(sys.argv[2])))" "$NIGHT" "$JOB3_SHARE")"
rm -f "$HB_RESULTS/.job0_done" "$HB_RESULTS/.job0_failed"

say "run_all start | host $(hostname) | hours available: $NIGHT | run id $HB_RUN_ID"
nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>&1 | tee -a "$STATUS" || true
"$PYTHON" -c "import torch; print('torch', torch.__version__, '| GPUs visible:', torch.cuda.device_count())" 2>&1 | tee -a "$STATUS"

# Every 20 minutes, refresh outbox/homebelief_results_latest.tar.gz (tables and logs so far).
( while true; do sleep 1200; bash scripts/pack_results.sh --quick > /dev/null 2>&1; done ) &
PID_PACK=$!

# ---- job 3: imagined homes. Needs no prepared data, so it starts at once.
say "job3 (imagined homes) start | GPU $JOB3_GPUS all night, GPU $JOB4_GPUS for the first $SHARE_HOURS h | logs: $HB_LOGS/job3.log, job3b.log"
bash scripts/job3_imagine.sh --gpus "$JOB3_GPUS" --tag wa --max-hours "$NIGHT" > "$HB_LOGS/job3.log" 2>&1 &
PID3=$!
(
  bash scripts/job3_imagine.sh --gpus "$JOB4_GPUS" --tag wb --max-hours "$SHARE_HOURS" > "$HB_LOGS/job3b.log" 2>&1
  say "job3 second worker finished with exit code $?"
  while [ ! -f "$HB_RESULTS/.job0_done" ] && [ ! -f "$HB_RESULTS/.job0_failed" ]; do sleep 20; done
  if [ -f "$HB_RESULTS/.job0_done" ]; then
    say "job4 (train on imagined homes, test on HOMER+) start | GPU $JOB4_GPUS | log: $HB_LOGS/job4.log"
    HB_NIGHT_HOURS="$(hours_left)" bash scripts/job4_transfer.sh > "$HB_LOGS/job4.log" 2>&1
    say "job4 finished with exit code $?"
    say "GPU $JOB4_GPUS joins the job2 queue | log: $HB_LOGS/job2_late_b.log"
    HB_NIGHT_HOURS="$(hours_left)" JOB2_GPUS="$JOB4_GPUS" bash scripts/job2_llm.sh > "$HB_LOGS/job2_late_b.log" 2>&1
  fi
) &
PID4=$!

# ---- job 0, then jobs 1 and 2
say "job0 (prepare data, CPU only) start | log: $HB_LOGS/job0.log"
if bash scripts/job0_prepare.sh > "$HB_LOGS/job0.log" 2>&1; then
  touch "$HB_RESULTS/.job0_done"
  say "job0 done"

  say "job1 (small models) start | GPU $JOB1_GPUS | log: $HB_LOGS/job1.log | table: $HB_RESULTS/job1/TABLE.md"
  (
    HB_NIGHT_HOURS="$(hours_left)" bash scripts/job1_small.sh > "$HB_LOGS/job1.log" 2>&1
    say "job1 finished with exit code $?"
    say "GPU $JOB1_GPUS joins the job2 queue | log: $HB_LOGS/job2_late_a.log"
    HB_NIGHT_HOURS="$(hours_left)" JOB2_GPUS="$JOB1_GPUS" bash scripts/job2_llm.sh > "$HB_LOGS/job2_late_a.log" 2>&1
  ) &
  PID1=$!

  say "job2 (language models) start | GPUs $JOB2_GPUS | log: $HB_LOGS/job2.log"
  HB_NIGHT_HOURS="$(hours_left)" bash scripts/job2_llm.sh > "$HB_LOGS/job2.log" 2>&1 &
  PID2=$!

  wait "$PID2"; say "job2 (main queue) finished with exit code $?"
  wait "$PID1"
else
  touch "$HB_RESULTS/.job0_failed"
  say "job0 FAILED (see $HB_LOGS/job0.log). Jobs 1, 2 and 4 need its output, so they were not started. Job 3 keeps running."
  tail -n 30 "$HB_LOGS/job0.log" | tee -a "$STATUS"
fi

wait "$PID3"; say "job3 finished with exit code $?"
wait "$PID4"

kill "$PID_PACK" 2>/dev/null
bash scripts/pack_results.sh 2>&1 | tee -a "$STATUS"
say "run_all end"
