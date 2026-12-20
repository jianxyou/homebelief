#!/usr/bin/env bash
# Stop everything this repo started on this machine, for the current user.
#   bash scripts/stop_all.sh
# Use it before starting run_all.sh a second time when the run is NOT a SLURM job
# (for a SLURM job, scancel does the same). Results written so far stay on disk, and a new
# run_all.sh continues with what is not finished.
set -u
ME="$(id -u)"
LAUNCHERS='scripts/(run_all|smoke|job0_prepare|job1_small|job2_llm|pack_results)\.sh|scripts/gpu_queue\.py'
RUNS='-m hb\.(llm|train_small|baselines|make_table|data)'

# 1. The launchers and the queues first: a queue that is still alive would start the next run.
pids="$(pgrep -u "$ME" -f "$LAUNCHERS" || true)"
if [ -n "$pids" ]; then
  echo "stopping launchers and queues: $(echo $pids)"
  kill -TERM $pids 2>/dev/null
  sleep 2
  pids="$(pgrep -u "$ME" -f "$LAUNCHERS" || true)"
  [ -n "$pids" ] && kill -KILL $pids 2>/dev/null
fi

# 2. The runs: TERM lets them write what they have, then KILL whatever is left after a minute.
pids="$(pgrep -u "$ME" -f -- "$RUNS" || true)"
if [ -n "$pids" ]; then
  echo "stopping runs: $(echo $pids)"
  kill -TERM $pids 2>/dev/null
  for _ in $(seq 1 30); do
    sleep 2
    pgrep -u "$ME" -f -- "$RUNS" > /dev/null || break
  done
  pids="$(pgrep -u "$ME" -f -- "$RUNS" || true)"
  [ -n "$pids" ] && kill -KILL $pids 2>/dev/null
  sleep 1
fi

left="$(pgrep -u "$ME" -fl -- "$LAUNCHERS|$RUNS" || true)"
if [ -z "$left" ]; then
  echo "nothing of homebelief is running"
else
  echo "STILL RUNNING:"
  echo "$left"
  exit 1
fi
