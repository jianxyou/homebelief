#!/usr/bin/env bash
# Run everything for tonight on ONE node with 8 GPUs.
#   bash scripts/run_all.sh
# Safe to run again: finished work is skipped. Each job writes its results as it goes,
# so whatever is done when the node is taken back is kept.
#
#   job 0  prepare the data (CPU)             then jobs 1 and 2 start
#   job 1  small models                       GPU $JOB1_GPUS      afterwards the GPU joins job 2
#   job 2  language models, one queue         GPUs $JOB2_GPUS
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

say "run_all start | host $(hostname) | hours available: $NIGHT | run id $HB_RUN_ID"
nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>&1 | tee -a "$STATUS" || true
"$PYTHON" -c "import torch; print('torch', torch.__version__, '| GPUs visible:', torch.cuda.device_count())" 2>&1 | tee -a "$STATUS"

# Every 20 minutes, refresh outbox/homebelief_results_latest.tar.gz (tables and logs so far).
( while true; do sleep 1200; bash scripts/pack_results.sh --quick > /dev/null 2>&1; done ) &
PID_PACK=$!

say "job0 (prepare data, CPU only) start | log: $HB_LOGS/job0.log"
if bash scripts/job0_prepare.sh > "$HB_LOGS/job0.log" 2>&1; then
  say "job0 done"

  PID1=""
  if [ -f scripts/job1_small.sh ]; then
    say "job1 (small models) start | GPU $JOB1_GPUS | log: $HB_LOGS/job1.log | table: $HB_RESULTS/job1/TABLE.md"
    (
      HB_NIGHT_HOURS="$(hours_left)" bash scripts/job1_small.sh > "$HB_LOGS/job1.log" 2>&1
      say "job1 finished with exit code $?"
      say "GPU $JOB1_GPUS joins the job2 queue | log: $HB_LOGS/job2_late.log"
      HB_NIGHT_HOURS="$(hours_left)" JOB2_GPUS="$JOB1_GPUS" JOB2_ZS_GPUS="$JOB1_GPUS" JOB2_LORA_GPUS="$JOB1_GPUS" \
        bash scripts/job2_llm.sh > "$HB_LOGS/job2_late.log" 2>&1
    ) &
    PID1=$!
  else
    say "job1 is not in this version of the repo: GPU $JOB1_GPUS goes to job 2"
    export JOB2_GPUS="$JOB1_GPUS $JOB2_GPUS"
  fi

  say "job2 (language models) start | GPUs $JOB2_GPUS | log: $HB_LOGS/job2.log"
  HB_NIGHT_HOURS="$(hours_left)" bash scripts/job2_llm.sh > "$HB_LOGS/job2.log" 2>&1 &
  PID2=$!

  wait "$PID2"; say "job2 (main queue) finished with exit code $?"
  [ -n "$PID1" ] && wait "$PID1"
else
  say "job0 FAILED (see $HB_LOGS/job0.log). Jobs 1 and 2 need its output, so they were not started."
  tail -n 30 "$HB_LOGS/job0.log" | tee -a "$STATUS"
fi

kill "$PID_PACK" 2>/dev/null
bash scripts/pack_results.sh 2>&1 | tee -a "$STATUS"
say "run_all end"
