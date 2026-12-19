#!/usr/bin/env bash
# A check of 5 to 10 minutes on tiny inputs: does every job start, run and write its outputs?
# Run it before submitting the real job (on a GPU node if you can; it also works on CPU).
#   bash scripts/smoke.sh
# It writes only into smoke_out/ and does not touch the real data or results.
set -u
cd "$(dirname "$0")/.."
source configs/tonight.env

# Read the real raw data and the real model cache, but write everything else to smoke_out/.
export HB_DATA="$HB_ROOT/smoke_out/data"
export HB_RESULTS="$HB_ROOT/smoke_out/results"
export HB_LOGS="$HB_ROOT/smoke_out/logs"
export HB_OUTBOX="$HB_ROOT/smoke_out/outbox"
export HB_NIGHT_HOURS="0.5"
export JOB1_GPUS="0" JOB1_PER_GPU="1" JOB2_ZS_GPUS="0" JOB2_LORA_GPUS="0" JOB2_GPUS="0"
unset HB_CLAIMS
mkdir -p "$HB_DATA" "$HB_RESULTS" "$HB_LOGS"

if [ ! -d "$HB_RAW/HouseholdA/routines_train" ]; then
  echo "Raw data not found at $HB_RAW. Run:  bash scripts/get_data.sh"
  echo "(If HOMER_PLUS is somewhere else:  HB_RAW=/path/to/HOMER_PLUS bash scripts/smoke.sh)"
  exit 1
fi

fail=0
step() {
  name="$1"; shift
  t0=$SECONDS
  if "$@" > "$HB_LOGS/$name.log" 2>&1; then
    echo "PASS  $name  ($((SECONDS - t0)) s)"
  else
    echo "FAIL  $name  ($((SECONDS - t0)) s)  log: $HB_LOGS/$name.log"
    echo "----- last lines of the log -----"
    tail -n 30 "$HB_LOGS/$name.log"
    echo "---------------------------------"
    fail=1
  fi
}

echo "python: $PYTHON"
echo "raw data: $HB_RAW"
echo "model cache: $HF_HOME"
"$PYTHON" -c "import torch, transformers, peft; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| GPUs visible:', torch.cuda.device_count())"
step job0_prepare   bash scripts/job0_prepare.sh --smoke
if [ -f scripts/job1_small.sh ]; then
  step job1_small     bash scripts/job1_small.sh --smoke
else
  echo "SKIP  job1_small  (not in this version of the repo; its GPU goes to job 2)"
fi
step job2_llm       bash scripts/job2_llm.sh --smoke
step pack_results   bash scripts/pack_results.sh

echo
if [ "$fail" = "0" ]; then
  echo "SMOKE TEST PASSED. You can submit the real job."
else
  echo "SMOKE TEST FAILED. Please send the lines above (and the log files named there) back."
fi
exit "$fail"
