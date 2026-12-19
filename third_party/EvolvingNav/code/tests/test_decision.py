import json
from types import SimpleNamespace

import numpy as np
import pytest
from evolvingnav.agent import Agent, AgentResult
from evolvingnav.decision import Session, completion, validate_public, validate_reply
from evolvingnav.filter import BeliefFilter
from evolvingnav.transition import IdentityTransition


def session(tmp_path, reply):
    class LocalSession(Session):
        def ask(self, context):
            from unittest.mock import patch

            with patch("evolvingnav.decision.completion", return_value=reply):
                return super().ask(context)

    return LocalSession(tmp_path, {})


def prediction():
    return {
        "category": "book",
        "time": 10,
        "memory": [{"state": 0, "times": [1, 3]}],
        "candidates": [{"room": "study"}, {"relation": "unobserved"}],
    }


@pytest.mark.parametrize(
    "field", ["current_state", "goal_position", "world", "schedule", "score", "episode_id"]
)
def test_private_fields_never_written(tmp_path, field):
    context = prediction()
    context[field] = 1
    with pytest.raises(ValueError):
        session(tmp_path, {}).ask(context)
    assert not (tmp_path / "request-0.json").exists()


def test_reject_nested_truth_and_future_observations():
    context = prediction()
    context["candidates"][0]["object_id"] = "hidden"
    with pytest.raises(ValueError):
        validate_public(context)
    context = prediction()
    context["memory"][0]["times"].append(11)
    with pytest.raises(ValueError):
        validate_public(context)
    with pytest.raises(ValueError):
        validate_public({"goal": "book", "frames": [{"target_position": [1, 2, 3]}]})


@pytest.mark.parametrize("probabilities", [[1.0], [-1, 2], [0.3, 0.4], [float("nan"), 0.2]])
def test_invalid_prior(tmp_path, probabilities):
    with pytest.raises(ValueError):
        session(tmp_path, {"probabilities": probabilities}).prior(prediction(), 2)


def test_controller_choice_is_respected(tmp_path):
    agent = Agent(
        {0: 0.9, 1: 0.1},
        {0: 1, 1: 4},
        SimpleNamespace(distance=float),
        IdentityTransition(),
        controller=session(tmp_path, {"action": "NAVIGATE_TO(1)"}),
        target_id="hidden",
    )
    assert agent._choose(AgentResult()) == 1
    request = json.loads((tmp_path / "request-0.json").read_text())
    assert set(request) == {"belief", "utilities", "elapsed_s", "path_m", "legal_actions"}
    assert request["utilities"]["NAVIGATE_TO(1)"] < request["utilities"]["NAVIGATE_TO(0)"]


def test_invalid_action(tmp_path):
    with pytest.raises(ValueError, match="invalid action"):
        session(tmp_path, {"action": 2}).choose(
            [0], {"belief": {0: 1.0}, "arrival": {0: 1.0}, "costs": {0: 4.0}, "elapsed": 0}
        )


def test_reject_malformed_transition():
    transition = SimpleNamespace(matrix=lambda states, dt: np.zeros((2, 1)))
    with pytest.raises(ValueError, match="state count"):
        BeliefFilter({0: 0.7, 1: 0.3}, transition).arrival(1.0)


@pytest.mark.parametrize("actions", ["RFSF", "F15", "F" * 501, "", None])
def test_invalid_motion(actions):
    with pytest.raises(ValueError):
        validate_reply({"goal": "lamp"}, {"actions": actions})


def test_interrupted_session(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    reply = {"probabilities": [0.5, 0.5]}
    session(old, reply).ask(prediction())
    resumed = Session(tmp_path, {}, resume=old)
    assert resumed.ask(prediction()) == reply
    with pytest.raises(ValueError, match="request differs"):
        Session(tmp_path, {}, resume=old).ask({**prediction(), "category": "mug"})


def test_multimodal_request(monkeypatch):
    from io import BytesIO
    from urllib.error import URLError

    from PIL import Image

    requests = []

    def post(req, timeout):
        requests.append(req)
        if len(requests) == 1:
            raise URLError("retry")
        return BytesIO(
            json.dumps(
                {"choices": [{"message": {"content": json.dumps({"actions": "FS"})}}]}
            ).encode()
        )

    monkeypatch.setattr("evolvingnav.decision.urlopen", post)
    monkeypatch.setattr("evolvingnav.decision.time.sleep", lambda t: None)
    config = {
        "base_url": "https://example.org/v1",
        "model_name": "vision",
        "api_key": "test",
        "timeout": 10,
    }
    ctx = {"goal": "bed", "step": 1, "frame": "frames/0001.png"}
    assert completion(config, ctx, [Image.new("RGB", (4, 4))], {}) == {"actions": "FS"}
    assert len(requests) == 2
    req = requests[-1]
    assert req.full_url == "https://example.org/v1/chat/completions"
    assert req.get_header("Authorization") == "Bearer test"
    content = json.loads(req.data)["messages"][1]["content"]
    assert json.loads(content[0]["text"]) == ctx
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
