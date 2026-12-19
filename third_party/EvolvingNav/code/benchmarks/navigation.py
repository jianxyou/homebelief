from __future__ import annotations

import math

import habitat_sim as hs
import numpy as np
from evolvingnav.pointgoal import PointGoal
from evoworld.io import dump
from PIL import Image

from .scoring import evaluate_online, sage_point


def take_step(sim, pos, yaw, pitch, command):
    if command == "F":
        delta = np.array([-math.sin(yaw), 0, -math.cos(yaw)]) * 0.25
        pos = np.asarray(sim.pathfinder.try_step(pos, pos + delta), dtype=float)
    elif command in ("L", "R"):
        yaw += math.radians(30 if command == "L" else -30)
    elif command in ("U", "D"):
        pitch = np.clip(
            pitch + math.radians(30 if command == "U" else -30), -math.pi / 3, math.pi / 3
        )
    else:
        raise ValueError(command)
    return pos, yaw, pitch


def sense(sim, pos, yaw, pitch, out, log):
    import quaternion

    q = quaternion.from_rotation_vector([0, yaw, 0])
    p = quaternion.from_rotation_vector([pitch, 0, 0])
    state = hs.AgentState()
    state.position = np.array(pos, dtype=np.float32)
    state.rotation = q
    agent = sim.get_agent(0)
    agent.set_state(state)
    state = agent.get_state()
    for sensor in state.sensor_states.values():
        sensor.rotation = q * p
    agent.set_state(state, reset_sensors=False, infer_sensor_states=False)
    obs = sim.get_sensor_observations()
    folder = out / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    i = len(log)
    Image.fromarray(obs["rgb"][:, :, :3]).save(folder / f"{i:04d}.png")
    np.savez_compressed(folder / f"{i:04d}.npz", depth=obs["depth"])
    log.append({"frame": i, "position": pos.tolist(), "yaw": yaw, "pitch": float(pitch)})


def image_goal(sim, img, path):

    agent = sim.get_agent(0)
    previous = agent.get_state()
    state = agent.get_state()
    for sensor in state.sensor_states.values():
        sensor.position = np.array(img["position"], dtype=np.float32)
        sensor.rotation = np.quaternion(img["rotation"][3], *img["rotation"][:3])
    agent.set_state(state, reset_sensors=False, infer_sensor_states=False)
    try:
        Image.fromarray(sim.get_sensor_observations()["rgb"][:, :, :3]).save(path)
    finally:
        agent.set_state(previous, reset_sensors=False, infer_sensor_states=False)


def public_goal(args, sim, data, task, i):
    if args.bench == "goat":
        cat, kind, instance = task[:3]
        if kind == "object":
            return cat
        obj = next(
            g for g in data["goals"][args.scene + ".basis.glb_" + cat] if g["object_id"] == instance
        )
        if kind == "description":
            return obj["lang_desc"]
        name = f"goal-{i}.png"
        image_goal(sim, obj["image_goals"][task[3]], args.output / name)
        return name
    return task


def online(args, sim, row, data):
    from evolvingnav.coverage import camera_forward

    out = args.output
    if args.bench == "sage":
        pos = np.array(sage_point(sim, row["points"][0]))
        w, _, _, z = row["points"][0]["rotation"]
        yaw = math.pi / 2 + 2 * math.atan2(z, w)
        tasks = [row["instructions"][-1]["generated_instruction"]]
    else:
        pos = np.asarray(
            sim.pathfinder.snap_point(np.array(row["start_position"], np.float32)), dtype=float
        )
        forward = camera_forward(row["start_rotation"])
        yaw = math.atan2(-forward[0], -forward[2])
        if args.bench == "goat":
            tasks = row["tasks"]
        elif args.bench == "ovon":
            tasks = [row["object_category"]]
        elif args.bench == "r2r":
            tasks = [row["instruction"]["instruction_text"]]
        else:
            tasks = ["PointNav"]
    log, actions = [], []
    driver = PointGoal()
    pitch = 0.0
    sense(sim, pos, yaw, pitch, out, log)
    for i, task in enumerate(tasks):
        goal = public_goal(args, sim, data, task, i)
        start = pos.copy()
        distance = 0.0
        steps = ""
        while len(steps) < 500:
            context = {"goal": goal, "step": len(steps), "frame": f"frames/{len(log) - 1:04d}.png"}
            if args.bench == "pointnav":
                dx, _, dz = np.array(row["goals"][0]["position"]) - pos
                context["pointgoal"] = [
                    math.hypot(dx, dz),
                    math.remainder(math.atan2(-dx, -dz) - yaw, 2 * math.pi),
                ]
                seq = driver.step(context["pointgoal"])
            elif not steps:
                seq = "R" * 12
                args.session.history.append({"goal": goal, "actions": seq})
            else:
                seq = args.session.ask(context)["actions"]
            if not isinstance(seq, str) or not seq or set(seq) - set("FLRUDS") or "S" in seq[:-1]:
                raise ValueError("bad action sequence")
            for cmd in seq[: 500 - len(steps)]:
                steps += cmd
                if cmd == "S":
                    break
                prev = pos.copy()
                pos, yaw, pitch = take_step(sim, pos, yaw, pitch, cmd)
                distance += float(np.linalg.norm(pos - prev))
                sense(sim, pos, yaw, pitch, out, log)
            if steps.endswith("S"):
                break
        actions.append(
            {
                "start": start.tolist(),
                "end": pos.tolist(),
                "goal": goal,
                "steps": steps,
                "distance": distance,
                "stop": steps.endswith("S"),
            }
        )
    dump(out / "policy.json", {"actions": actions, "trajectory": log})
    evaluate_online(args, sim, row, data, actions)
