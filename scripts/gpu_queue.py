#!/usr/bin/env python3
"""Run a list of shell commands across GPUs, a fixed number at a time per GPU.

Usage:
  python scripts/gpu_queue.py --gpus "3 4 5" --cmds cmds.txt --logdir logs/job2 \
      [--per-gpu 1] [--deadline-hours 9 | --deadline-epoch 1797750000] [--min-start-minutes 10]
      [--claim-dir DIR]

- cmds.txt: one shell command per line, most important first. Blank lines and lines starting
  with # are skipped. A line may start with "name=<tag> " to name its log file.
- Each command runs with CUDA_VISIBLE_DEVICES set to one GPU id.
- The text {HOURS_LEFT} in a command is replaced, when the command starts, by the hours left
  until the deadline (so "--max-hours {HOURS_LEFT}" makes every command stop at the same time).
- A failed command never stops the queue. It is tried once more after the other commands
  (--retries 1), which helps when a model was still downloading the first time.
  Exit codes go to <logdir>/STATUS.tsv; the last line for a name is the one that counts.
- With --claim-dir DIR, several queues can share one command list: before starting a command
  the queue creates DIR/<name>.claim; if another queue already created it, the command is
  skipped here. (Use a fresh DIR for every submission.)
- With --skip-finished, a command already recorded with exit=0 in STATUS.tsv is not run again.
  (Off by default: the jobs skip their own finished work, and a job that stopped at its time
  budget also exits with 0.)
- No command is started with less than --min-start-minutes left before the deadline
  (running ones are left to finish; each job enforces its own --max-hours).
"""
import argparse
import os
import shlex
import subprocess
import sys
import time


def parse(path):
    jobs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name = "cmd%03d" % len(jobs)
            if line.startswith("name="):
                head, _, rest = line.partition(" ")
                name, line = head[len("name="):], rest.strip()
            jobs.append((name, line))
    return jobs


def finished_before(status_path):
    done = set()
    try:
        with open(status_path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3 and parts[2] == "exit=0":
                    done.add(parts[0])
    except OSError:
        pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", required=True, help='space or comma separated ids, e.g. "3 4 5"')
    ap.add_argument("--cmds", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--deadline-hours", type=float, default=1e6, help="hours from now")
    ap.add_argument("--deadline-epoch", type=float, default=0.0,
                    help="absolute deadline (seconds since 1970); wins over --deadline-hours")
    ap.add_argument("--min-start-minutes", type=float, default=10.0)
    ap.add_argument("--retries", type=int, default=1,
                    help="how many times a failed command is tried again, after the other commands")
    ap.add_argument("--claim-dir", default="",
                    help="directory of claim files shared by several queues over the same command list")
    ap.add_argument("--skip-finished", action="store_true",
                    help="do not run commands that STATUS.tsv records as finished with exit 0")
    args = ap.parse_args()

    gpus = [g for g in args.gpus.replace(",", " ").split() if g]
    if not gpus:
        sys.exit("no GPUs given")
    os.makedirs(args.logdir, exist_ok=True)
    start_all = time.time()
    deadline = args.deadline_epoch if args.deadline_epoch > 0 else start_all + args.deadline_hours * 3600
    status_path = os.path.join(args.logdir, "STATUS.tsv")

    todo = parse(args.cmds)
    if args.skip_finished:
        done = finished_before(status_path)
        kept = [(n, c) for n, c in todo if n not in done]
        if len(kept) != len(todo):
            print("[gpu_queue] %d commands already finished earlier, not run again" % (len(todo) - len(kept)),
                  flush=True)
        todo = kept
    free = [g for g in gpus for _ in range(max(1, args.per_gpu))]
    running = []  # (proc, name, gpu, start, logfile, command as written in the file)
    skipped = 0
    owned = set()   # names this queue has claimed
    tries = {}
    print("[gpu_queue] %d commands | GPUs %s x %d | %.2f hours to the deadline"
          % (len(todo), " ".join(gpus), max(1, args.per_gpu), (deadline - start_all) / 3600.0), flush=True)

    if args.claim_dir:
        os.makedirs(args.claim_dir, exist_ok=True)

    def claim(name):
        """True if this queue may run the command (always true without --claim-dir)."""
        if not args.claim_dir:
            return True
        path = os.path.join(args.claim_dir, name + ".claim")
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as f:
            f.write("%s pid=%d gpus=%s %s\n" % (os.uname().nodename, os.getpid(), " ".join(gpus), time.ctime()))
        return True

    def record(name, gpu, code, secs):
        with open(status_path, "a", encoding="utf-8") as f:
            f.write("%s\tgpu=%s\texit=%s\tseconds=%d\n" % (name, gpu, code, secs))
        print("[gpu_queue] done %s gpu=%s exit=%s %.0fs" % (name, gpu, code, secs), flush=True)

    while todo or running:
        left = deadline - time.time()
        can_start = left > args.min_start_minutes * 60
        while todo and free and can_start:
            name, cmd0 = todo.pop(0)
            if name not in owned:
                if not claim(name):
                    print("[gpu_queue] %s is taken by another queue, skipped here" % name, flush=True)
                    continue
                owned.add(name)
            gpu = free.pop(0)
            cmd = cmd0.replace("{HOURS_LEFT}", "%.3f" % max((deadline - time.time()) / 3600.0, 0.01))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            log = open(os.path.join(args.logdir, name + ".log"), "a", encoding="utf-8")
            log.write("\n===== %s | gpu %s | %s =====\n%s\n" % (time.ctime(), gpu, name, cmd))
            log.flush()
            proc = subprocess.Popen(["bash", "-c", cmd], env=env, stdout=log, stderr=subprocess.STDOUT)
            running.append((proc, name, gpu, time.time(), log, cmd0))
            print("[gpu_queue] start %s gpu=%s: %s" % (name, gpu, shlex.quote(cmd)[:300]), flush=True)
        if not can_start and todo:
            skipped = len(todo)
            for name, _ in todo:
                record(name, "-", "skipped_deadline", 0)
            todo = []
        still = []
        for proc, name, gpu, t0, log, cmd0 in running:
            code = proc.poll()
            if code is None:
                still.append((proc, name, gpu, t0, log, cmd0))
            else:
                log.close()
                free.append(gpu)
                record(name, gpu, code, time.time() - t0)
                if code != 0 and tries.get(name, 0) < args.retries:
                    tries[name] = tries.get(name, 0) + 1
                    todo.append((name, cmd0))
                    print("[gpu_queue] %s failed; it will be tried once more after the other commands" % name,
                          flush=True)
        running = still
        if todo or running:
            time.sleep(2)
    print("[gpu_queue] all done; %d skipped at the deadline; status in %s" % (skipped, status_path), flush=True)


if __name__ == "__main__":
    main()
