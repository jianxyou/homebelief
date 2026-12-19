from __future__ import annotations

import math

import numpy as np
from evolvingnav.coverage import heading_quaternion
from evoworld.bake import path_between
from evoworld.io import dump

from .habitat import DATA, frame, report, route
from .scoring import goals_for, nearest


def dory(args, sim, row, data):
    views = np.load(DATA / "dory/viewpoints.npy", mmap_mode="r")
    pos = np.asarray(sim.pathfinder.snap_point(np.array(row["start_position"], np.float32)))
    history = []
    for i, obj in enumerate(row["candidate_objects"]):
        place = next(
            o
            for o in row["candidate_goal_receps"]
            if o["object_name"] == row["goal_receptacles"][i][0]
        )
        for item, idx in [(obj, 0), (place, row["place_valid_receps"][str(i)])]:
            choices = item["view_points"]
            for k in ([idx] if idx is not None and idx >= 0 else []) + list(range(len(choices))):
                view = views[choices[k]]
                p = np.asarray(sim.pathfinder.snap_point(view[:3]))
                if np.isfinite(p).all() and path_between(sim, pos, p):
                    route(sim, pos, p, view[3:7], None, history)
                    pos = p
                    break
    start = np.asarray(sim.pathfinder.snap_point(np.array(row["nav_goal_pos"], np.float32)))
    route(sim, pos, start, heading_quaternion([0, 0, -1]), None, history)
    query = row["instructions"]["task_2"]
    if query["task_type"] != "find_rec":
        raise ValueError("expected receptacle task")
    indices = np.linspace(0, len(history) - 1, min(96, len(history)), dtype=int).tolist()
    folder = args.output / "frames"
    folder.mkdir(exist_ok=True)
    for i in indices:
        record = history[i]
        rgb, _ = frame(sim, record["position"], record["rotation"])
        rgb.save(folder / f"{i:04d}.png", compress_level=1)
    reply = args.session.ask({"goal": query["lang"], "frames": indices})
    if reply["frame"] not in indices:
        raise ValueError("frame outside history")
    chosen = history[reply["frame"]]
    log = []
    dist = route(sim, start, chosen["position"], chosen["rotation"], args.output / "search", log)
    dump(
        args.output / "policy.json",
        {"goal": query["lang"], "chosen": reply["frame"], "history": history, "trajectory": log},
    )
    goals = goals_for(args, row, data, query)
    residual = nearest(sim, chosen["position"], goals)
    ref = nearest(sim, start, goals)
    ok = math.isfinite(ref) and residual < 1.0 and len(log) <= 500
    report(
        args,
        {
            "success": ok,
            "distance": dist,
            "distance_to_view": residual if math.isfinite(residual) else None,
            "reference": ref if math.isfinite(ref) else None,
            "spl": (ref / max(dist, ref) if dist or ref else 1.0) if ok else 0.0,
        },
    )
