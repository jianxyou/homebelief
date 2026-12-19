from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from evolvingnav.evaluate import oracle_distance, score_agent
from evolvingnav.filter import BeliefFilter
from evolvingnav.memory import VersionedMemory
from evolvingnav.transition import IdentityTransition, MatrixTransition
from evoworld.agent_bridge import native_backend, xyzw
from evoworld.io import dump
from PIL import Image

from .habitat import ASSETS, catalog, report, route, save_frame
from .scenario import scenario


def predict(session, category, slots, history, dynamic):
    memory = VersionedMemory()
    for j, (time, state) in enumerate(history):
        memory.observe(category, state, time, 1.0, str(j), np.array(slots[state]["view"]))
    now = 12 * 3600
    versions = memory.query({"entity_id": category}, cutoff=now)
    context = {
        "category": category,
        "time": now,
        "memory": [{"state": v["state_id"], "times": v["evidence_times"]} for v in versions],
        "candidates": [
            {"room": v["room"], "relation": "on", "receptacle_category": v["support"]}
            for v in slots
        ],
    }
    prior = session.prior(context, len(slots))
    transition = IdentityTransition()
    if dynamic:
        transition = MatrixTransition(
            np.asarray(session.ask({"task": "transition", "prior": prior})["matrix"])
        )
    return prior, BeliefFilter(prior, transition)


def evo(args):
    task, category, record, start, history, initial, events = scenario(args.scene, args.episode)
    slots = record["slots"]
    size = len(slots)
    states = {
        i: {"viewpoint": v["view"], "view_rotation_xyzw": xyzw(v["rotation"])}
        for i, v in enumerate(slots)
    }
    prior, belief = predict(args.session, category, slots, history, task == "N4")
    template = record["template"]
    target = {
        "category": category,
        "template_hash": template,
        "template_path": str(
            ASSETS / "hssd" / "objects" / template[0] / (template + ".object_config.json")
        ),
        "placements": [{"state_id": i, "position": v["position"]} for i, v in enumerate(slots)],
        "views": [{"view_id": i, "position": v["view"]} for i, v in enumerate(slots)],
    }
    schedule = [
        {
            "time_s": t,
            "current_state_id": i,
            "target_position_xyz": slots[i]["position"],
            "valid_goal_viewpoints": [{"position_xyz": slots[i]["view"]}],
        }
        for t, i in events
    ]
    out = args.output
    budget = 1 if task == "N1" else 10
    backend = native_backend(
        catalog(args.scene),
        target,
        {"current_state": initial},
        {i: i for i in states},
        lambda *args: False,
    )
    backend.upright = True
    pos = start
    result = SimpleNamespace(
        actions=[], covered_inspections=[], visits=[], found=False, path_m=0.0, elapsed_s=0.0
    )
    log, evidence, trace, applied = [], [], [], []

    def tick(dt):
        result.elapsed_s += dt
        while len(applied) < len(schedule) and schedule[len(applied)]["time_s"] <= result.elapsed_s:
            event = schedule[len(applied)]
            backend.move_target(event)
            applied.append(event["time_s"])

    try:
        save_frame(backend.real, pos, [0, 0, 0, 1], out, log)
        visited = set()
        for i in range(budget):
            if len(visited) == size and task == "N4":
                visited.clear()
            costs = {
                s: backend.distance(pos, v["viewpoint"])
                for s, v in states.items()
                if s not in visited
            }
            costs = {
                s: d for s, d in costs.items() if math.isfinite(d) and d + result.path_m <= 100.0
            }
            if not costs:
                break
            forecast = {s: belief.arrival(d + 1)[s] for s, d in costs.items()}
            choice = args.session.choose(
                list(costs),
                {
                    "belief": belief.posterior,
                    "arrival": forecast,
                    "costs": costs,
                    "elapsed": result.elapsed_s,
                },
            )
            v = states[choice]
            visited.add(choice)
            result.actions.append(f"NAVIGATE_TO({choice})")
            result.visits.append(
                {"state_id": choice, "time_s": result.elapsed_s, "round": i // size}
            )
            rot = v["view_rotation_xyzw"]
            before = len(log)
            dist = route(backend.real, pos, v["viewpoint"], rot, out, log, tick, backend.upright)
            pos = v["viewpoint"]
            result.path_m += dist
            tick(1.0)
            if len(log) - 1 > 500 or result.elapsed_s > 3600.0:
                break
            belief.advance(dist + 1.0)
            result.actions.append(f"INSPECT({choice})")
            result.covered_inspections.append({"state_id": choice, "time_s": result.elapsed_s})
            rgb = backend.real.get_sensor_observations()["rgb"][..., :3]
            name = f"inspect-{i}.png"
            Image.fromarray(rgb).save(out / name)
            reply = args.session.ask(
                {
                    "frame": name,
                    "category": target["category"],
                    "state": choice,
                    "legal_actions": ["STOP", "CONTINUE"],
                }
            )
            hit = reply["action"] == "STOP"
            if reply["action"] not in ("STOP", "CONTINUE"):
                raise ValueError("invalid inspection action")
            obs = backend.observe(pos, rot)
            if hit:
                x, y = reply["pixel"]
                if not (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]):
                    raise ValueError("invalid pixel")
                obs["identified_target"] = bool(backend.last_semantic[y, x] == backend.semantic_id)
                result.actions.append("STOP")
                result.found = True
            else:
                belief.negative({choice: 0.98}, f"inspect-{i}")
            evidence.append(obs)
            trace.append(
                {
                    "state": choice,
                    "arrival": forecast,
                    "posterior": belief.posterior.copy(),
                    "frame": len(log) - 1,
                    "steps": len(log) - before,
                    "decision": reply,
                }
            )
            if hit:
                break
        phases = [(0.0, [states[initial]["viewpoint"]])] + [
            (e["time_s"], [states[e["current_state_id"]]["viewpoint"]]) for e in schedule
        ]
        ref = oracle_distance(
            start=start,
            phases=phases,
            distance=backend.distance,
            max_time_s=3600.0,
            max_path_m=100.0,
        )
        score = score_agent(
            result, evidence, reference_distance=ref, initial_state=initial, schedule=schedule
        )
        score.update(
            task=task,
            id=args.episode,
            prediction_top1=max(prior, key=prior.get) == initial,
            applied_events=applied,
            verified=evidence[-1]["identified_target"] if evidence else False,
        )
        dump(
            out / "policy.json",
            {"prior": prior, "trajectory": log, "actions": result.actions, "inspections": trace},
        )
        report(args, score)
    finally:
        backend.close()
