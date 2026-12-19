# homebelief: one-night run

Thank you for running this. Everything is scripted: you set up once, run a short check, submit one job, and send back a small archive in the morning.

**What it does.** A robot remembers where household objects are while people move them. We test whether a model that looks at the whole home ("what else changed today?") predicts where an unseen object went better than a model that only tracks that one object. One job keeps all 8 GPUs of one node busy for the night:

| Job | What | GPUs at the start |
|---|---|---|
| 0 | Prepare the data (CPU, about 10 minutes) | none |
| 1 | Small Transformers on the HOMER+ household dataset | 0 |
| 2 | Open language models (Qwen3, 0.6B to 32B) on the same task: zero-shot and LoRA fine-tuning. One queue, most important runs first | 1 2 3 4 5 |
| 3 | A language model writes thousands of imagined homes | 6 all night, 7 for the first 40% |
| 4 | Fine-tune on the imagined homes, test on HOMER+ | 7 |

A GPU whose own job ends early takes the next run from the job 2 queue, so none sits idle.

**What it needs.** One node with 8 GPUs, as many CPU cores as the node gives, about 220 GB of disk (170 GB of it for models), and internet on the machine where you do steps 1 and 2. The job itself never uses the network.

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
| `HB_DATA` | Where data goes (about 40 GB). |
| `HB_RAW` | The HOMER_PLUS checkout, if it is not under `HB_DATA`. |

If you exported `HF_HOME`, `HB_DATA` or `HB_RAW` in step 2, export the same values before the smoke test and in the sbatch file.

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
| `homebelief_adapters_*.tar` | a few GB | The fine-tuned LoRA adapters. |
| `homebelief_imagined_*.tar.gz` | under 1 GB | The imagined homes. |

If the job was cut off before it finished, nothing is lost. Run `bash scripts/pack_results.sh` to build the archives from what was done.

## If something goes wrong

- **The jobs are independent.** If one fails, the others keep running. Each has its own log in `logs/`.
- **It is safe to run again.** Finished work is skipped, so resubmitting continues where it stopped.
- **GPU ids.** The jobs assume the eight GPUs are numbered 0 to 7 inside the job. If your cluster numbers them differently, change the `JOB*_GPUS` lines in `configs/tonight.env`.
- **A model fails to download.** Only the runs that use that model fail. To use other models, change `ZS_MODELS`, `LORA_MODEL`, `LORA_MODEL_BIG` or `IMAGINE_MODEL` in `configs/tonight.env` and run `scripts/prefetch_models.sh` again.
- **Less time than planned.** Lower `HB_NIGHT_HOURS`. The most important runs go first.
- **Fewer than 8 GPUs.** Give every job the ids you have, for example with 4 GPUs: `JOB1_GPUS=0 JOB2_GPUS="1 2" JOB3_GPUS=3 JOB4_GPUS=3 JOB3_SHARE=0.4`. (Job 4 then starts on GPU 3 while job 3 still uses it: it fits in memory but both get slower.)

## Layout

```
configs/tonight.env    settings
scripts/               setup, data and model download, smoke test, the jobs, packing
slurm/run_all.sbatch   job script template
hb/                    our code (data, small models, language-model code, imagined homes)
docs/SPEC.md           what exactly is computed
third_party/           unmodified EvolvingNav code, kept for reference (see its NOTICE.md)
```
