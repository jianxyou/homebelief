from __future__ import annotations

import math
from pathlib import Path

import habitat_sim as hs
import numpy as np

from .habitat import DATA, report


def goals_for(args, row, data, task):
    if args.bench == "goat":
        category, kind, instance = task[:3]
        objects = data["goals"][args.scene + ".basis.glb_" + category]
        if kind != "object":
            objects = [o for o in objects if o["object_id"] == instance]
        return [v["agent_state"]["position"] for o in objects for v in o["view_points"]]
    views = np.load(DATA / "dory/viewpoints.npy", mmap_mode="r")
    category = task["goal_expr"]["inputs"][0]["expr_type"]
    return [
        views[i, :3]
        for key in (
            "candidate_start_receps",
            "candidate_goal_receps",
            "candidate_start_receps_noninteracted",
            "candidate_goal_receps_noninteracted",
        )
        for obj in row[key]
        if obj["object_category"] == category
        for i in obj["view_points"]
    ]


def nearest(sim, p, views):
    path = hs.MultiGoalShortestPath()
    path.requested_start = np.array(p, np.float32)
    path.requested_ends = np.array(views, np.float32)
    if not len(views):
        raise ValueError("missing evaluation viewpoints")
    if not sim.pathfinder.find_path(path):
        return math.inf
    return float(path.geodesic_distance)


def evaluate_online(args, sim, row, data, actions):
    results = []
    for i, action in enumerate(actions):
        if args.bench == "goat":
            views = goals_for(args, row, data, row["tasks"][i])
        elif args.bench == "ovon":
            key = Path(row["scene_id"]).name + "_" + row["object_category"]
            views = [
                v["agent_state"]["position"]
                for obj in data["goals_by_category"][key]
                for v in obj["view_points"]
            ]
        elif args.bench == "sage":
            views = [sage_point(sim, row["points"][-1])]
        else:
            views = [row["goals"][0]["position"]]
        distance = nearest(sim, action["end"], views)
        ref = nearest(sim, action["start"], views)
        threshold = {"r2r": 3.0, "sage": 3.0, "pointnav": 0.2}.get(args.bench, 1.0)
        success = action["stop"] and math.isfinite(ref) and distance < threshold
        travel = action["distance"]
        results.append(
            {
                "success": success,
                "distance": travel,
                "distance_to_view": distance if math.isfinite(distance) else None,
                "reference": ref if math.isfinite(ref) else None,
                "spl": (ref / max(travel, ref) if ref or travel else 1.0) if success else 0.0,
            }
        )
    report(
        args,
        {
            "tasks": results,
            "success": all(t["success"] for t in results),
            "sr": np.mean([t["success"] for t in results]).item(),
            "spl": np.mean([t["spl"] for t in results]).item(),
        },
    )


def sage_point(sim, point):
    x, y, _ = point["position"]
    return np.asarray(sim.pathfinder.snap_point(np.array([-x, 0.2, y], np.float32))).tolist()
