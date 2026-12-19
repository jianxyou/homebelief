from benchmarks.scenario import scenario
from evolvingnav.pointgoal import PointGoal
from scripts.evaluate import CASES, summarize


def test_fixed_batch():
    assert len(CASES) == 7
    for name, entries in CASES.items():
        assert len(entries) == (14 if name == "dory" else 15)
        assert len(set(map(tuple, entries))) == len(entries)


def test_goat_averages_episodes():
    a = {"success": True, "tasks": [{"success": True, "reference": 1.0}], "sr": 1.0, "spl": 1.0}
    b = {
        "success": False,
        "tasks": [{"success": False, "reference": None}] * 3,
        "sr": 0.0,
        "spl": 0.0,
    }
    result = summarize("goat", [a, b])
    assert result["subgoals"] == 4 and result["subgoals_found"] == 1
    assert result["unreachable"] == 3
    assert result["sr"] == result["spl"] == 0.5


def test_evo_first_inspection_and_search():
    scores = [
        {"success": True, "spl": 0.8, "first_inspection_success": False},
        {"success": True, "spl": 1.0, "first_inspection_success": True},
    ]
    result = summarize("evo", scores)
    assert result["sr"] == 1 and result["first_inspection_sr"] == 0.5


def test_pointgoal_replans_after_collision():
    drive = PointGoal()
    assert drive.step([3.0, 0.0]) == "F"
    assert drive.step([3.0, 0.0]) != "F"
    assert drive.step([0.1, 0.0]) == "S"


def test_scenario_generation():
    for scene, episode in CASES["evo"]:
        data = scenario(scene, episode)
        assert data == scenario(scene, episode)
        task, category, record, start, history, initial, events = data
        assert start in record["starts"]
        assert category and initial in range(len(record["slots"]))
        assert all(0 <= t < 43200 for t, i in history)
        assert bool(events) == (task == "N4")
        assert len(record["slots"]) >= 3
