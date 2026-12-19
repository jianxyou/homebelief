import argparse
import json
import os
from pathlib import Path

from evolvingnav.decision import Session

from .habitat import load_sim, load_task


def main():
    parser = argparse.ArgumentParser()
    for field in ("bench", "scene", "episode"):
        parser.add_argument(field)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    args.session = Session(args.output, json.loads(os.environ.pop("ENAV_MODEL")), args.resume)
    if args.bench == "evo":
        from .evoworld import evo

        return evo(args)
    row, data = load_task(args.bench, args.scene, args.episode)
    sim = load_sim(args.bench, args.scene)
    try:
        if args.bench == "dory":
            from .findingdory import dory

            dory(args, sim, row, data)
        else:
            from .navigation import online

            online(args, sim, row, data)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
