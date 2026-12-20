#!/bin/bash
# Submit from the repo root:  sbatch slurm/run_all.sbatch
# Lines marked EDIT depend on your cluster.
#SBATCH --job-name=homebelief
#SBATCH --nodes=1
#SBATCH --gres=gpu:8             # EDIT if your cluster names GPUs differently
#SBATCH --cpus-per-task=64       # EDIT: as many cores as the node gives (data preparation uses them)
#SBATCH --mem=400G               # EDIT
#SBATCH --time=10:30:00          # EDIT: your window
##SBATCH --account=CHANGE_ME     # EDIT: remove one '#' and fill in if needed
##SBATCH --partition=CHANGE_ME   # EDIT: remove one '#' and fill in if needed

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# EDIT: load modules or activate your environment here if your cluster needs it, for example
# module load cuda
# The Python environment made by scripts/setup_env.sh (.venv in the repo) is picked up automatically.

# Your settings from PLAN.md step 0 (where the data and the model cache are, how many hours).
[ -f my_env.sh ] && source my_env.sh

# Hours the jobs may use. Keep it about 30 minutes below --time so everything stops cleanly.
export HB_NIGHT_HOURS="${HB_NIGHT_HOURS:-10}"

bash scripts/run_all.sh
