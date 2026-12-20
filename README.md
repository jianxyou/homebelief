# homebelief: one-night run

Thank you for running this. Everything is scripted: you set up once, run a short check, submit one job, and send back a small archive in the morning.

**If you are the one running it (a person, or a coding agent on that machine): follow [PLAN.md](PLAN.md).** It has every step, what you should see at each one, and what to do when something fails. This README is the short overview.

**What it does.** A robot remembers where household objects are while people move them. We test whether a model that looks at the whole home ("what else changed today?") predicts where an unseen object went better than a model that only tracks that one object. One job keeps all 8 GPUs of one node busy for the night:

| Job | What | GPUs at the start |
|---|---|---|
| 0 | Prepare the data (CPU, about a minute) | none |
| 1 | Small Transformers on the HOMER+ household dataset (96 runs) | 0 |
| 2 | Open language models (Qwen3 from 0.6B to 32B, and phi-4) on the same task: zero-shot and LoRA fine-tuning. One queue of 114 runs, most important first | 1 to 7 |

When job 1 ends, its GPU takes the next run from the job 2 queue, so none sits idle.

**What it needs.** One node with 8 GPUs, as many CPU cores as the node gives, about 250 GB of disk (160 GB of it for models), and internet on the machine where you do steps 1 and 2. The job itself never uses the network.

## Steps

```bash
git clone <this repo> homebelief && cd homebelief

# 1. Python environment (5 to 10 minutes)
bash scripts/setup_env.sh
#    If your cluster already has a PyTorch that works on these GPUs:
#    SKIP_TORCH=1 VENV_SYSTEM=1 bash scripts/setup_env.sh

# 2. Data (7.4 GB) and models (about 160 GB). Both need internet.
#    If you already downloaded them, tell the scripts where they are first:
#      export HF_HOME=/path/to/hf_cache        # the model cache
#      export HB_RAW=/path/to/HOMER_PLUS       # the dataset checkout
bash scripts/get_data.sh
bash scripts/prefetch_models.sh               # skips what is already in the cache

# 3. Short check, 5 to 10 minutes. Best on a GPU node, but it also runs on CPU.
bash scripts/smoke.sh
#    It ends with "SMOKE TEST PASSED" or "SMOKE TEST FAILED".
#    If it fails, please send back what it printed. Do not submit yet.

# 4. Submit. Edit the lines marked EDIT in slurm/run_all.sbatch first (account, partition, time).
sbatch slurm/run_all.sbatch
#    Without SLURM, on the node itself:
#    nohup bash scripts/run_all.sh > run_all.out 2>&1 &
```

Settings live in `configs/tonight.env`, and every one of them can also be set from outside (`export NAME=value` before running a script, or in the sbatch file). You normally need at most four:

| Setting | Meaning |
|---|---|
| `HB_NIGHT_HOURS` | Hours the node is available. Keep it about 30 minutes below the job's time limit so everything stops cleanly. Also set in the sbatch file. |
| `HF_HOME` | Model cache. |
| `HB_DATA` | Where data goes (about 10 GB). |
| `HB_RAW` | The HOMER_PLUS checkout, if it is not under `HB_DATA`. |

Put the ones you need as `export` lines into a file `my_env.sh` in the repo root. Every script reads it by itself.

## While it runs

```bash
cat results/STATUS.txt             # which job started, finished or failed
cat results/job1/TABLE.md          # the main table; first rows appear early and it keeps filling
cat logs/job2/STATUS.tsv           # language-model runs finished so far (exit code and seconds)
tail -f logs/job2.log              # any job's log
```

Every 20 minutes the tables and logs so far are packed into `outbox/homebelief_results_latest.tar.gz` (small). If you can send that file once or twice during the night, we can catch problems early.

## In the morning

Everything to send back is in `outbox/`:

| File | Size | What |
|---|---|---|
| `homebelief_results_*.tar.gz` | small | Tables, metrics, logs. **Send this first.** |
| `homebelief_preds_*.tar.gz` | under 1 GB | Per-query predictions of every run. |
| `homebelief_adapters_*.tar` | up to about 25 GB | The fine-tuned LoRA adapters. Send only if asked, but keep it. |

If the job was cut off before it finished, nothing is lost. Run `bash scripts/pack_results.sh` to build the archives from what was done.

## If something goes wrong

- **The jobs are independent.** If one fails, the others keep running. Each has its own log in `logs/`.
- **It is safe to run again.** Finished work is skipped, so resubmitting continues where it stopped. Stop the old run first (`scancel`, or `bash scripts/stop_all.sh` without SLURM): two copies at once would run the same commands on the same GPUs.
- **GPU ids.** The jobs assume the eight GPUs are numbered 0 to 7 inside the job. If your cluster numbers them differently, change the `JOB*_GPUS` lines in `configs/tonight.env`.
- **A model fails to download.** Only the runs that use that model fail. To use other models, change `ZS_MODELS`, `ZS_MODELS_EXTRA`, `LORA_MODEL`, `LORA_MODEL_BIG`, `LORA_MODEL_MID` or `LORA_MODELS_SMALL` in `configs/tonight.env` and run `scripts/prefetch_models.sh` again.
- **Less time than planned.** Lower `HB_NIGHT_HOURS`. The most important runs go first.
- **Fewer than 8 GPUs.** Give the jobs the ids you have, for example with 4 GPUs: `JOB1_GPUS=0 JOB2_GPUS="1 2 3"`.

## Layout

```
PLAN.md                the runbook: every step, what to expect, what to do when something fails
configs/tonight.env    settings
scripts/               setup, data and model download, smoke test, the jobs, packing, stop
slurm/run_all.sbatch   job script template
hb/                    our code (data, small models, language-model code)
docs/SPEC.md           what exactly is computed
third_party/           unmodified EvolvingNav code, kept for reference (see its NOTICE.md)
```
