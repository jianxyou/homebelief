import json
import random
from pathlib import Path

from evoworld.io import uid

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def scenario(scene, episode):
    cases = json.loads((CONFIG / "batch.json").read_text())["evo"]
    if [scene, episode] in cases:
        task = "N" + str(1 + cases.index([scene, episode]) // 3)
    else:
        task = episode.split("-")[0]
        if task not in ("N1", "N2", "N3", "N4", "N5"):
            raise ValueError("use N1- through N5- as the episode prefix")
    db = json.loads((CONFIG / "supports.json").read_text())[scene]
    rng = random.Random(int(uid(scene, episode), 16))
    category = rng.choice(sorted(db))
    record = db[category]
    slots = record["slots"]
    rng.shuffle(slots)
    start = rng.choice(record["starts"])
    states = list(range(len(slots)))
    sequence = []
    routine = rng.sample(states, rng.randint(2, 3))
    for t in range(13):
        if task in ("N1", "N3"):
            state = routine[t % len(routine)]
            if rng.random() < 0.15:
                state = rng.choice(states)
        elif sequence and rng.random() < 0.55:
            state = sequence[-1]
        else:
            state = rng.choice(states)
        sequence.append(state)
    history = [(i * 3600, j) for i, j in enumerate(sequence[:-1]) if rng.random() > 0.2]
    events = []
    if task == "N4":
        current = sequence[-1]
        for t in (rng.randint(3, 9), rng.randint(14, 24)):
            current = rng.choice([i for i in states if i != current])
            events.append((t, current))
    return task, category, record, start, history, sequence[-1], events
