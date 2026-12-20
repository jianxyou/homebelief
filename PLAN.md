# PLAN: run tonight's experiments on the 8-GPU node

This file is for whoever runs the job on the cluster: a person, or a coding agent working in that person's account. It is complete on its own. Follow it top to bottom.

## The situation

- We have **one node with 8 B200 GPUs for one night only**. An hour in which the GPUs do nothing cannot be made up later. The goal is to get the job running correctly as early as possible, keep it running until the allocation ends, and bring the results back.
- The code was checked on a laptop **CPU** only: tiny data and a tiny model in two Python environments, the data preparation at its real size, and the launcher from start to end with an empty queue. **It has never run on a GPU and never with a model larger than 0.6B.** The first GPU run may show a problem. Step 3 is there to find it in minutes.
- The authors may not be reachable during the night. Where this plan does not cover something, decide yourself, within the limits below.

## Done means

1. `bash scripts/smoke.sh` passed on a GPU node.
2. `scripts/run_all.sh` ran until the allocation ended (or its list ran out).
3. The repo owner has `outbox/homebelief_results_*.tar.gz` and the short report at the end of this file.

## What you may change

| | |
|---|---|
| **Freely** | Everything about the environment: how Python and PyTorch are installed, modules, paths, the SLURM header, which GPU ids are used, the number of hours. |
| **With a record** | The smallest code fix that lets a run start or finish (a crash, a keyword this library version does not know, a default that runs out of memory). The results archive records the commit and your diff by itself, so there is nothing to do except say in the report what you changed and why. |
| **Not at all** | What is computed: prompts, candidate lists, metrics, data sizes, seeds, the train/test split, the order of the list. Do not drop or shrink runs to make the night fit. Every run stops by itself at the deadline and the list is ordered by importance, so what does not fit is simply not started. |

The reason for the last row: the numbers will be compared with predictions written down before the run, and with each other. A silent change makes them unusable. If the only way to get a run working changes what it computes, leave that run failed and say so in the report.

Three more limits:

- Once the job has started, do not delete `results/`, `logs/`, `data/processed/` or the model cache. Finished work is skipped on a restart, so there is never a reason to start clean.
- Never have two copies of `run_all.sh` running. Two copies would run the same commands on the same GPUs. Stop the first one before starting again (step 6).
- Do not push to this repo and do not upload results anywhere. Hand the archive to the person who owns the allocation.

## Step 0. Look at the machine (5 minutes)

```bash
hostname; nvidia-smi; python3 --version; df -h .; which sbatch squeue
curl -sI https://huggingface.co | head -n 1      # is there internet here?
```

You need to know four things:

1. **Where is there about 250 GB of free space that the GPU node can also see?** Clone the repo there (scratch or project space, not a small home quota). Then every default works: data, models, results and the Python environment all live under the repo. Sizes: models 160 GB, dataset 7.4 GB, Python environment about 8 GB, results up to about 50 GB.
2. **Which machine has internet?** Steps 1 and 2 need it. The job itself never touches the network.
3. **How do you get a GPU for a few minutes** (for step 3), and how is the 8-GPU node used: through SLURM, or a shell on the node?
4. **How many hours is the node yours?**

Then write `my_env.sh` in the repo root (git ignores this file):

```bash
export HB_NIGHT_HOURS=9.5        # hours you have the node, minus 0.5
# Only if they are NOT under the repo:
# export HF_HOME=/path/to/hf_cache        # model cache (an existing Hugging Face cache is fine)
# export HB_DATA=/path/to/homebelief_data # dataset and prepared data, about 10 GB
# export HB_RESULTS=/path/to/results      # results, up to about 50 GB
```

Every script in this repo reads `my_env.sh` by itself, so there is nothing to source. To change a setting later, edit this file. What it sets wins over the same setting given on the command line.

## Step 1. Code and Python environment (10 minutes, needs internet)

```bash
git clone git@github.com:jianxyou/homebelief.git && cd homebelief     # or: git pull
bash scripts/setup_env.sh
```

It ends with the library versions and `Environment ready`. `CUDA available: False` is normal on a login node.

- `python3` older than 3.10: load a newer one first (`module load python/3.11` or similar), or `PYTHON_BIN=/path/to/python3.11 bash scripts/setup_env.sh`.
- `python3 -m venv` does not work here: create `.venv` in the repo any other way (conda `-p .venv`, `uv venv --seed .venv`, virtualenv) with Python 3.10 or newer and pip inside, then run the script again. It uses an existing `.venv` as it is.
- `No space left` or a quota error during the install: pip's cache is in your home directory. `export PIP_CACHE_DIR=$PWD/.pip_cache` and run it again.
- A pinned version in `requirements.txt` cannot be installed here: take the closest version you can get. Step 3 tells you whether it works. What we tested: Python 3.12, torch 2.7.1 and 2.16.0, transformers 4.57.1, peft 0.22.0, accelerate 1.16.0, numpy 1.26 and 2.5.

**PyTorch is the part most likely to need a second try.** B200 GPUs need a PyTorch built for CUDA 12.8 or newer. The script installs from `https://download.pytorch.org/whl/cu128`. Whether that build works with this node's driver shows in step 3. To change it:

```bash
rm -rf .venv
TORCH_INDEX=https://download.pytorch.org/whl/cu130 bash scripts/setup_env.sh    # another build
# or, to use a PyTorch module that the cluster provides for these GPUs (load the module first):
SKIP_TORCH=1 VENV_SYSTEM=1 bash scripts/setup_env.sh
```

## Step 2. Start the downloads now (needs internet)

They take the longest, so start them before anything else and let them run in the background.

```bash
bash scripts/get_data.sh                                             # 7.4 GB; ends with DATA OK
mkdir -p logs
nohup bash scripts/prefetch_models.sh > logs/prefetch.log 2>&1 &     # about 160 GB; ends with MODELS OK
grep -E "fetching|ok |FAILED|MODELS" logs/prefetch.log               # progress, whenever you like
```

- No Hugging Face login is needed. All models are public and have no licence gate.
- The models arrive in the order they are needed: `Qwen3-0.6B` (step 3), `Qwen3-8B`, `Qwen3-32B`, then the rest.
- **Do not wait for all of them.** Step 3 needs only `Qwen3-0.6B`. The first ten runs of the night need only `Qwen3-8B`. A run whose model is not there yet fails within a minute and is tried once more at the end of the list.
- huggingface.co is slow or blocked: `export HF_ENDPOINT=<a mirror your cluster recommends>` and start the script again. It skips what is complete.
- If the script is interrupted, start it again. It continues.

## Step 3. Smoke test on a GPU (10 minutes)

Get a shell with one GPU (for example `salloc --gres=gpu:1 --time=0:30:00`, or a shell on the node). Then:

```bash
bash scripts/smoke.sh
```

What a pass looks like (the seconds are from a laptop CPU; a GPU should be faster):

```
torch ... | transformers 4.57.1 | peft 0.22.0 | GPUs visible: 1
PASS  job0_prepare  (2 s)
PASS  job1_small  (90 s)
PASS  job2_llm  (141 s)
PASS  pack_results  (0 s)

SMOKE TEST PASSED. You can submit the real job.
```

It writes only into `smoke_out/`. **`GPUs visible` must be 1 or more**, otherwise the test passed on the CPU and told you nothing about the GPU.

If `Qwen3-8B` has arrived, run it once more with the real model. This is the first time an 8B model, 16-bit precision and LoRA fine-tuning meet this GPU, and it takes about 5 minutes:

```bash
SMOKE_MODEL=Qwen/Qwen3-8B bash scripts/smoke.sh
```

This second form was never run by us. If it fails for a reason that belongs to the test itself and not to the GPU, skip it. Step 5 checks the same thing on the real job.

| What you see | What it means | What to do |
|---|---|---|
| `GPUs visible: 0` on a GPU node | This PyTorch build cannot use this GPU or driver | Change the build (step 1), run the smoke test again |
| A warning that the GPU (`sm_100` or similar) is not supported, or `no kernel image is available` | PyTorch build too old for B200 | Same |
| `Raw data not found` | Dataset not downloaded, or `my_env.sh` points somewhere else | Check the paths in `my_env.sh`; `bash scripts/get_data.sh` |
| A model cannot be found, or a message about offline mode | The model is not complete yet, or `HF_HOME` changed after the download | Look at `logs/prefetch.log` and at `HF_HOME` in `my_env.sh` |
| `FAIL job1_small`, the others pass | A problem in the small-model code | Try for 15 minutes. If it stays broken, start the night anyway: when job 1 ends or fails, its GPU takes runs from the language-model list |
| `FAIL job2_llm` | Most of the night depends on this one | Worth up to 45 minutes. The log it names shows the Python error. If it stays broken, start the night anyway with `export JOB1_GPUS="0 1 2 3 4 5 6 7"` in `my_env.sh`, so job 1 at least uses the node, and report |

If you cannot get a GPU shell quickly, run the smoke test where you are (on a CPU it takes about 5 minutes and checks everything except the GPU), then go on. Step 5 becomes your GPU check.

## Step 4. Start the night

Start as soon as these three are true. Do not wait for the other models.

- the smoke test passed,
- `get_data.sh` printed `DATA OK`,
- `logs/prefetch.log` has the line `ok   Qwen/Qwen3-8B`.

**With SLURM.** Edit the lines marked `EDIT` in `slurm/run_all.sbatch`: account, partition, how GPUs are requested, cores, memory, time. Ask for the whole node. `--time` is the hours you have. `HB_NIGHT_HOURS` in `my_env.sh` is half an hour less. If the cluster refuses the cores or memory, lower them: 16 cores and 128 GB should be enough (our estimate).

```bash
sbatch slurm/run_all.sbatch
```

**Without SLURM** (a shell on the node), inside `tmux` or `screen`, or with `nohup`:

```bash
nohup bash scripts/run_all.sh > run_all.out 2>&1 &
```

The jobs address the GPUs as 0 to 7. If the node shows fewer, name the ones that exist in `my_env.sh`, for example with four: `export JOB1_GPUS=0 JOB2_GPUS="1 2 3"`.

## Step 5. The first 15 minutes

This is the real GPU check. Look before you walk away.

```bash
cat results/STATUS.txt
```

Within two minutes it should show `run_all start`, the eight GPUs, `GPUs visible: 8`, `job0 ... start`, `job0 done` (about a minute), `job1 (small models) start`, `job2 (language models) start`.

```bash
tail -n 8 logs/job2.log                           # [gpu_queue] start <name> gpu=<id>: ...
nvidia-smi                                        # after about 5 minutes: memory in use on all 8 GPUs
cat logs/job2/STATUS.tsv                          # finished runs: name, gpu, exit code, seconds
tail -n 5 logs/job2/zs_Qwen3-8B.log               # the first zero-shot run
tail -n 5 logs/job2/lora8_loso_A_SELF_cold.log    # the first fine-tuning run
tail -n 5 logs/job1.log; ls logs/job1 | head
```

Healthy: the zero-shot log prints result lines with `Top-1` and `AUC away`. The fine-tuning log prints lines `step N/M loss ... | ... s/step | about ... min of training left`, with a loss that is a number and goes down. The logs in `logs/job1/` print `step ... | train loss ... | val nll ...`.

| What you see | What to do |
|---|---|
| `job0 FAILED` in `STATUS.txt` | Nothing else was started. Read `logs/job0.log`, fix, start again |
| `STATUS.tsv` fills with `exit=1` lines within minutes | Every run is failing at once and the list is being used up. Stop the job (step 6), read one log in `logs/job2/`, fix, start again |
| A few runs failed, the others are working | Leave it running. Each failed run is tried once more at the end. Note the names and the reason for the report |
| `out of memory` lines in a log, and the run goes on | Nothing. The code makes its batches smaller by itself |
| The loss is `nan` in every fine-tuning run | Leave the job running: the zero-shot runs and job 1 do not depend on it. Report it as soon as you can |
| One GPU stays idle for more than 10 minutes while the list is not empty | Look at the log of the run on that GPU (`logs/job2.log` says which) |

## Step 6. During the night

If you can come back (a person, or an agent that can schedule itself), look after 1 hour and then every 2 hours. If you cannot, give steps 6 and 7 to the person in your last message, and do not sit in a waiting loop.

```bash
cat results/STATUS.txt
tail -n 3 logs/job2.log
cut -f3 logs/job2/STATUS.tsv | sort | uniq -c      # how many runs ended with which exit code
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
cat results/job1/TABLE.md results/job2/TABLE.md | head -n 60
```

- After the first hour, send `outbox/homebelief_results_latest.tar.gz` to the repo owner (small, rebuilt every 20 minutes). A wrong number caught at 11 pm can still be fixed that night.
- **The job died or the node was taken back.** Change `HB_NIGHT_HOURS` in `my_env.sh` to the hours that are left, then start it again the same way. Finished runs take seconds to skip.
- **Stopping on purpose.** A SLURM job: `scancel <job id>`. Without SLURM: `bash scripts/stop_all.sh`, which ends with `nothing of homebelief is running`. Do one of these before any restart.
- **`run_all end` appears hours early.** The list ran out. Nothing is wrong. Tell the repo owner the GPUs are free; they may have more to run.

## Step 7. At the end

`run_all.sh` packs everything into `outbox/` by itself. If the job was cut off, run `bash scripts/pack_results.sh`.

| File | Size | |
|---|---|---|
| `homebelief_results_<time>.tar.gz` | a few MB | Tables, metrics, logs, the commit and your diff. **Send this first**, with the report below |
| `homebelief_preds_<time>.tar.gz` | under 1 GB | The answer to every single query. Send it second |
| `homebelief_adapters_<time>.tar` | up to about 25 GB | The fine-tuned adapters. Send only if asked, but keep it |

Leave `results/` on disk until the repo owner says it has arrived.

## The report

```
node:            <GPU model and count, from nvidia-smi>
torch / CUDA:    <from the first lines of results/STATUS.txt>
started / ended: <times>      HB_NIGHT_HOURS: <value>
smoke test:      passed | failed at <step>, fixed by <what>
code changes:    none | <one line each: what and why>
job 1:           <the last line of logs/job1.log that starts with "[job1]" and counts the runs>
job 2:           <n> exit=0, <n> failed, <n> skipped at the deadline   (from logs/job2/STATUS.tsv)
failed runs:     <name>: <the reason, one line from its log>
anything odd:    <free text>
```

## What runs

`scripts/run_all.sh` does this:

| Job | What | Where |
|---|---|---|
| 0 | Prepares the data: three households, test and training questions. About a minute | CPU |
| 1 | Count baselines, then 96 runs of a small Transformer, six at a time | GPU 0 |
| 2 | 114 runs with open language models (Qwen3 from 0.6B to 32B, phi-4): asking them as they are (zero-shot), and fine-tuning them with LoRA. One list, most important first | GPUs 1 to 7; GPU 0 joins when job 1 ends |

The language-model list, in order (`scripts/job2_llm.sh` builds it; `logs/job2/cmds_gpus_*.txt` is the result):

| Group | Runs | What |
|---|---|---|
| a | 1 | Qwen3-8B as it is, on every test set |
| b | 6 | Qwen3-8B fine-tuned on two homes, tested on the third. The headline |
| c | 3 | Qwen3-8B fine-tuned and tested on the same homes |
| d, e | 6 | Qwen3-32B and five more models as they are |
| f | 2 | Qwen3-32B fine-tuned |
| g | 18 | Variants of (b): with a line about the home's habits; two more seeds |
| h | 15 | More 32B, an upper bound, twice the training data, a 14B model |
| i | 63 | Fills the rest of the night: one training home instead of two, smaller models, less data, more passes, more seeds |

How long things take is a guess: no run was ever timed on this hardware. We expect tens of minutes for a fine-tuning run with the 8B model and one to two hours with the 32B model. If a run takes three times that, nothing is wrong and the list simply gets less far. Every run writes its results as it goes, so a run cut off at the deadline still counts for what it finished.

`docs/SPEC.md` says exactly what is computed. `README.md` is the short overview.
