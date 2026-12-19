from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import yaml

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "configs/batch.json").read_text())
TARGET = {
    "evo": 0.8118,
    "dory": 0.4822,
    "goat": 0.3043,
    "r2r": 0.508,
    "ovon": 0.592,
    "pointnav": 0.812,
    "sage": 0.374,
}


def summarize(bench, scores):
    result = {"episodes": len(scores), "expected": len(CASES[bench])}
    if scores:
        result.update(
            sr=mean(s.get("sr", float(s["success"])) for s in scores),
            spl=mean(s["spl"] for s in scores),
            successes=sum(s["success"] for s in scores),
        )
        if bench == "goat":
            result["subgoals"] = sum(len(s["tasks"]) for s in scores)
            result["subgoals_found"] = sum(t["success"] for s in scores for t in s["tasks"])
        if bench == "evo":
            result["first_inspection_sr"] = mean(
                float(s["first_inspection_success"]) for s in scores
            )
        if bench in ("goat", "ovon"):
            result["unreachable"] = sum(t["reference"] is None for s in scores for t in s["tasks"])
    return result


def settings(config):
    cfg = yaml.safe_load(config.read_text())
    model = cfg["model"]
    for k in ("base_url", "model_name", "api_key"):
        model[k] = os.getenv("ENAV_" + k.upper(), model.get(k, ""))
    model.setdefault("timeout", 120)
    return cfg


def worker_env(paths):
    env = dict(
        os.environ,
        ENAV_DATA=str(Path(paths["data"]).resolve()),
        ENAV_SCENES=str(Path(paths["scenes"]).resolve()),
        MAGNUM_LOG="quiet",
        HABITAT_SIM_LOG="quiet",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(map(str, [ROOT, ROOT / "src"])),
    )
    return env


def episode(root, b, i, case, cfg):
    paths = cfg["paths"]
    scene, ep = case
    out = root / b / f"{i:02d}"
    out.parent.mkdir(exist_ok=True)
    file = out / "scores.json"
    if not file.exists():
        exe = paths["gs_python" if b in ("pointnav", "sage") else "habitat_python"]
        cmd = [exe, "-m", "benchmarks.worker", b, scene, ep, out]
        if out.exists():
            folder = root / "interrupted" / b
            folder.mkdir(exist_ok=True, parents=True)
            archive = folder / f"{i:02d}-{len(list(folder.glob(f'{i:02d}-*')))}"
            out.rename(archive)
            cmd += ["--resume", archive]
        env = worker_env(paths)
        env["ENAV_MODEL"] = json.dumps(cfg["model"])
        with out.with_suffix(".log").open("a") as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    score = json.loads(file.read_text())
    if (
        [score["scene"], score["episode"]] != case
        or score["benchmark"] != b
        or score["mode"] != "live"
        or not (out / "policy.json").is_file()
        or type(score["success"]) is not bool
        or not 0 <= score.get("sr", 0) <= 1
        or not 0 <= score["spl"] <= 1
    ):
        raise ValueError(f"inconsistent result {out}")
    if paths.get("ffmpeg") and not (out / "replay.mp4").exists():
        frames = (out / "search" if b == "dory" else out) / "frames"
        subprocess.run(
            [
                paths["ffmpeg"],
                "-loglevel",
                "error",
                "-framerate",
                "6",
                "-i",
                frames / "%04d.png",
                "-vf",
                "tpad=stop_mode=clone:stop_duration=1",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-y",
                out / "encoding.mp4",
            ],
            check=True,
        )
        (out / "encoding.mp4").replace(out / "replay.mp4")
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    p.add_argument("--benchmark", choices=["all", *CASES], default="all")
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--output", type=Path, default=Path("runs/evaluation"))
    p.add_argument("--cases", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    if min(args.episodes, args.jobs) < 1:
        p.error("positive episodes and jobs required")
    cfg = settings(args.config)
    selected = json.loads(args.cases.read_text()) if args.cases else CASES
    cases = {b: rows[: args.episodes] for b, rows in selected.items()}
    benches = list(cases) if args.benchmark == "all" else [args.benchmark]
    if set(benches) - cases.keys() or set(cases) - CASES.keys():
        p.error("invalid benchmark selection")
    for b, rows in cases.items():
        if (
            not rows
            or any(len(row) != 2 or not all(isinstance(x, str) and x for x in row) for row in rows)
            or len(set(map(tuple, rows))) != len(rows)
        ):
            p.error(f"invalid cases for {b}")
    if args.check and (cases != CASES or args.benchmark != "all"):
        p.error("--check needs the full reference batch")
    if args.prepare:
        paths = cfg["paths"]
        for key in ("habitat_python", "gs_python"):
            subset = {
                b: cases[b] for b in benches if (b in ("pointnav", "sage")) == (key == "gs_python")
            }
            if subset:
                subprocess.run(
                    [paths[key], "-m", "benchmarks.prepare"],
                    input=json.dumps(subset),
                    text=True,
                    env=worker_env(paths),
                    cwd=ROOT,
                    check=True,
                )
        return
    model = cfg["model"]
    if benches != ["pointnav"] and not (model["base_url"] and model["model_name"]):
        p.error("set model.base_url and model.model_name")
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args, cfg, root, cases, benches)


def run(args, cfg, root, cases, benches):
    model = cfg["model"]
    manifest = root / "manifest.json"
    spec = {"cases": cases, "model": model["model_name"]}
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise SystemExit("different evaluation in output")
    if not manifest.exists():
        manifest.write_text(json.dumps(spec, indent=2) + "\n")
    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {
            (b, i): pool.submit(episode, root, b, i, case, cfg)
            for b in benches
            for i, case in enumerate(cases[b])
        }
        for key, job in jobs.items():
            if job.exception():
                failed.append(key)
                print(key, job.exception(), file=sys.stderr, flush=True)
    result = {}
    for b, entries in cases.items():
        scores = []
        for i, _ in enumerate(entries):
            f = root / b / f"{i:02d}" / "scores.json"
            if f.exists():
                scores.append(json.loads(f.read_text()))
        if scores:
            row = summarize(b, scores)
            row["expected"] = len(entries)
            result[b] = row
    tmp = root / f"summary-{os.getpid()}.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(root / "summary.json")
    print(json.dumps(result))
    if failed:
        raise SystemExit(1)
    if args.check and any(
        result[b]["episodes"] != len(CASES[b]) or result[b]["sr"] < t for b, t in TARGET.items()
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
