from __future__ import annotations

import gzip
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import habitat_sim as hs
import numpy as np
from evolvingnav.coverage import heading_quaternion
from evolvingnav.habitat_utils import set_agent
from evoworld.bake import path_between, simulator
from evoworld.io import dump
from PIL import Image

DATA = Path(os.environ["ENAV_DATA"])
ASSETS = Path(os.environ["ENAV_SCENES"])


def catalog(scene):
    from evoworld.bake import overlay

    hssd = ASSETS / "hssd"
    native, dataset = overlay(hssd, scene, None)
    nav = hssd / "navmeshes" / f"{scene}.navmesh"
    if not nav.exists():
        nav = DATA / "navmeshes" / nav.name
    return {
        "habitat_scene": str(native),
        "dataset_config": str(dataset),
        "navmesh": str(nav),
        "scene_id": scene,
    }


def scene_paths(bench, scene):
    if bench in ("goat", "ovon"):
        folder = next((ASSETS / "hm3d").glob("*-" + scene), None)
        if folder is None:
            raise FileNotFoundError(ASSETS / "hm3d" / ("*-" + scene))
        base = folder / scene
        mesh, nav = base.with_suffix(".glb"), base.with_suffix(".navmesh")
    elif bench == "r2r":
        base = ASSETS / "mp3d" / scene / scene
        mesh, nav = base.with_suffix(".glb"), base.with_suffix(".navmesh")
    elif bench in ("pointnav", "sage"):
        base = (
            ASSETS
            / ("habitat_gs/val" if bench == "pointnav" else "interior_gs/train")
            / scene
            / scene
        )
        mesh, nav = base.with_suffix(".gs.ply"), base.with_suffix(".navmesh")
    else:
        raise ValueError(bench)
    return mesh, nav


def load_sim(bench, scene):
    if bench == "dory":
        c = catalog(scene)
        sim = simulator(c["habitat_scene"], c["dataset_config"])
        nav = c["navmesh"]
    else:
        mesh, nav = scene_paths(bench, scene)
        import magnum as mn

        config = hs.SimulatorConfiguration()
        config.scene_id = str(mesh)
        agent = hs.agent.AgentConfiguration()
        specs = []
        for name, kind in [("rgb", hs.SensorType.COLOR), ("depth", hs.SensorType.DEPTH)]:
            spec = hs.CameraSensorSpec()
            spec.uuid, spec.sensor_type = name, kind
            spec.resolution, spec.position, spec.hfov = [240, 320], mn.Vector3(0, 1.35, 0), 79
            specs.append(spec)
        agent.sensor_specifications = specs
        sim = hs.Simulator(hs.Configuration(config, [agent]))
    if not sim.pathfinder.load_nav_mesh(str(nav)):
        raise RuntimeError(nav)
    return sim


@lru_cache(maxsize=1)
def read_dataset(path):
    if path.suffix == ".gz":
        with gzip.open(path) as f:
            return json.load(f)
    return json.loads(path.read_text())


def load_task(bench, scene, episode):
    root = DATA / bench
    if bench == "sage":
        entries = read_dataset(root / "sage.json")["scenes"]
        data = next(x for x in entries if scene.endswith("_" + str(x["scene_id"])))
        return next(x for x in data["samples"] if str(x["trajectory_id"]) == episode), data
    path = (
        root
        / {
            "dory": "episodes.json.gz",
            "goat": f"content/{scene}.json.gz",
            "ovon": f"{scene}.json.gz",
            "pointnav": "pointnav.json.gz",
            "r2r": "val_unseen.json.gz",
        }[bench]
    )
    data = read_dataset(path)
    row = next(
        r for r in data["episodes"] if str(r["episode_id"]) == episode and scene in r["scene_id"]
    )
    return row, data


def frame(sim, pos, rot, upright=False):
    set_agent(sim.get_agent(0), pos, rot, upright=upright)
    obs = sim.get_sensor_observations()
    return Image.fromarray(obs["rgb"][:, :, :3]), obs["depth"]


def route(sim, start, goal, rotation, out, log, tick=None, upright=False):
    path = path_between(sim, start, goal)
    if not path:
        raise ValueError("unreachable waypoint")
    points = np.array(path["points"])
    for segment in range(1, len(points)):
        a, b = points[segment - 1], points[segment]
        length = np.linalg.norm(b - a)
        if length < 1e-6:
            continue
        steps = math.ceil(length / 0.25)
        heading = heading_quaternion(b - a) if np.linalg.norm((b - a)[[0, 2]]) > 1e-6 else rotation
        for j in range(1, steps + 1):
            p = a + (b - a) * (j / steps)
            if tick:
                tick(length / steps)
            save_frame(sim, p, heading, out, log)
    save_frame(sim, goal, rotation, out, log, upright)
    return path["distance"]


def save_frame(sim, p, q, out, log, upright=False):
    index = len(log)
    if out is not None:
        folder = out / "frames"
        folder.mkdir(parents=True, exist_ok=True)
        rgb, depth = frame(sim, p, q, upright)
        rgb.save(folder / f"{index:04d}.png", compress_level=1)
        np.savez(folder / f"{index:04d}.npz", depth=depth)
    log.append({"position": list(map(float, p)), "rotation": list(map(float, q)), "frame": index})


def report(args, results):
    data = dict(
        benchmark=args.bench,
        episode=args.episode,
        scene=args.scene,
        protocol={"evo": "memory_navmesh", "dory": "memory_navmesh", "prediction": "P"}.get(
            args.bench, "online"
        ),
        **results,
    )

    data["mode"] = "live"
    dump(args.output / "scores.json", data)
    print(json.dumps(data))
