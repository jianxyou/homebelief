import json
import sys
from pathlib import Path

import habitat_sim as hs
import numpy as np
from evoworld.bake import simulator

from .habitat import ASSETS, DATA, catalog, load_task, scene_paths
from .scenario import CONFIG, scenario


def require(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)


def prepare_hssd(scene):
    config = catalog(scene)
    nav = Path(config["navmesh"])
    require(config["dataset_config"])
    if nav.exists():
        return
    if scene in json.loads((CONFIG / "supports.json").read_text()):
        hssd = ASSETS / "hssd"
        config["habitat_scene"] = hssd / "scenes" / f"{scene}.scene_instance.json"
        config["dataset_config"] = hssd / "hssd-hab.scene_dataset_config.json"
    require(config["habitat_scene"])
    sim = simulator(config["habitat_scene"], config["dataset_config"])
    try:
        settings = hs.NavMeshSettings()
        settings.set_defaults()
        settings.agent_radius, settings.agent_height = 0.2, 1.5
        if hasattr(settings, "include_static_objects"):
            settings.include_static_objects = True
            built = sim.recompute_navmesh(sim.pathfinder, settings)
        else:
            built = sim.recompute_navmesh(sim.pathfinder, settings, include_static_objects=True)
        nav.parent.mkdir(parents=True, exist_ok=True)
        if not built or not sim.pathfinder.save_nav_mesh(str(nav)):
            raise RuntimeError(f"cannot build {nav}")
    finally:
        sim.close()


def main():
    cases = json.load(sys.stdin)
    for bench, rows in cases.items():
        if bench == "dory":
            np.load(DATA / "dory/viewpoints.npy", mmap_mode="r")
        for scene in sorted({s for s, _ in rows}):
            if bench in ("evo", "dory"):
                prepare_hssd(scene)
            else:
                for path in scene_paths(bench, scene):
                    require(path)
        for scene, episode in rows:
            if bench == "evo":
                template = scenario(scene, episode)[2]["template"]
                require(
                    ASSETS / "hssd" / "objects" / template[0] / (template + ".object_config.json")
                )
            else:
                load_task(bench, scene, episode)
        print(bench, len(rows))


if __name__ == "__main__":
    main()
