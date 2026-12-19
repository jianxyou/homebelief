from __future__ import annotations

import base64
import json
import math
import re
import time
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from evoworld.io import dump
from PIL import Image

REQUEST_FIELDS = (
    {"category", "time", "history", "candidates"},
    {"category", "time", "memory", "candidates"},
    {"task", "prior"},
    {"belief", "arrival", "costs", "elapsed", "legal_actions"},
    {"belief", "utilities", "elapsed_s", "path_m", "legal_actions"},
    {"category", "state", "frame", "legal_actions"},
    {"goal", "frames"},
    {"goal", "step", "frame"},
    {"goal", "step", "frame", "pointgoal"},
)


def validate_public(context):
    if set(context) not in REQUEST_FIELDS:
        raise ValueError("unexpected decision fields")
    if "frame" in context:
        pattern = r"inspect-[0-9]+\.png" if "state" in context else r"frames/[0-9]+\.png"
        if not re.fullmatch(pattern, context["frame"]):
            raise ValueError("invalid frame path")
    if "frames" in context and (
        not context["frames"] or any(type(i) is not int or i < 0 for i in context["frames"])
    ):
        raise ValueError("invalid frame indices")
    for key, value in context.items():
        if key == "candidates":
            for item in value:
                if set(item) - {"room", "relation", "receptacle_category"} or not all(
                    isinstance(v, str) for v in item.values()
                ):
                    raise ValueError("unexpected candidate fields")
        elif key in ("memory", "history"):
            time_key = "times" if key == "memory" else "time"
            for item in value:
                if set(item) != {"state", time_key} or not isinstance(item["state"], int):
                    raise ValueError("unexpected observation fields")
                times = item["times"] if key == "memory" else [item["time"]]
                if not all(isinstance(t, (int, float)) and t <= context["time"] for t in times):
                    raise ValueError("invalid observation time")
        elif key in ("prior", "belief", "arrival", "costs", "utilities"):
            for state, number in value.items():
                if not (
                    state in context["legal_actions"]
                    if key == "utilities"
                    else str(state).isdigit()
                ):
                    raise ValueError("unexpected action or state")
                if not isinstance(number, (int, float)) or not math.isfinite(number):
                    raise ValueError("invalid decision value")
        elif key in ("frames", "pointgoal", "legal_actions"):
            if not isinstance(value, list) or any(
                isinstance(v, (dict, list, tuple)) for v in value
            ):
                raise ValueError("invalid observation list")
        elif not isinstance(value, (str, int, float)):
            raise ValueError("invalid decision field")


def encode(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def visual_input(directory, context, history):
    if "frames" in context:
        indices = context["frames"]
        grid = Image.new("RGB", (12 * 112, 84 * math.ceil(len(indices) / 12)))
        for j, i in enumerate(indices):
            with Image.open(directory / f"frames/{i:04d}.png") as frame:
                grid.paste(frame.resize((112, 84)), (112 * (j % 12), 84 * (j // 12)))
        return [grid], {}
    if "frame" not in context:
        return [], {}
    if "state" in context:
        with Image.open(directory / context["frame"]) as im:
            return [im.copy()], {}
    current = int(Path(context["frame"]).stem)
    previous = history[-1]["actions"] if history else ""
    sweep = previous.endswith("R" * 12)
    frames = (
        list(range(current - 12, current, 2))
        if sweep
        else sorted({max(0, current - min(6, len(previous))), current})
    )
    images, ranges = [], []
    if re.fullmatch(r"goal-[0-9]+\.png", context["goal"]):
        with Image.open(directory / context["goal"]) as im:
            images.append(im.copy())
    for i in frames:
        name = directory / f"frames/{i:04d}"
        with Image.open(name.with_suffix(".png")) as im:
            images.append(im.copy())
        with np.load(name.with_suffix(".npz")) as arrays:
            depth = arrays["depth"]
            ranges.append(
                [
                    round(
                        float(np.median(np.nan_to_num(depth[110:146, x - 6 : x + 6], posinf=0))), 2
                    )
                    for x in (55, 160, 265)
                ]
            )
    return images, {"panorama": sweep, "depth_m": ranges, "history": history[-10:]}


def prompt(ctx):
    if "candidates" in ctx:
        return 'Infer present probabilities from past sightings, recurrence, recency and support type. Return {"probabilities":[...]} in candidate order, nonnegative, sum 1.'
    if "prior" in ctx:
        return 'Forecast one-step transitions from the prior. Return {"matrix":[[...]]}, row stochastic with high persistence.'
    if "state" in ctx:
        return 'Inspect the 320x240 image for the category. If visible point INSIDE the object with integer pixel coordinates from top left {"action":"STOP","pixel":[x,y]}. Otherwise {"action":"CONTINUE"}.'
    if "frames" in ctx:
        return 'Past views in a grid of 12 columns, row-major. Identify the requested object and select a close unobstructed view. Return {"frame":integer} from frames, not the grid offset.'
    if "legal_actions" in ctx:
        return 'Choose one legal action using arrival probability, travel cost and evidence. Return {"action":value}.'
    return (
        'Navigate from RGB-D. Return {"actions":"..."} using F forward 0.25m, L/R left/right 30 degrees, U/D tilt 30 degrees, S stop (last only). '
        "For an image goal the first image is the reference. Panorama gives six consecutive views clockwise 60 degrees apart starting forward. Otherwise the final view is current. "
        "Depth in metres per view is left, center, right. Zero is unknown. Use turns then short forward segments. "
        "Follow language landmarks in order, explore new rooms if necessary, turn away on collision. Scan with 12 R turns. Stop near the destination. "
        "History lists only past goals and actions. A previous S ended that subgoal."
    )


def validate_reply(c, r):
    if not isinstance(r, dict):
        raise TypeError("expected a JSON object")
    if "candidates" in c or "prior" in c:
        n = len(c.get("candidates", c.get("prior")))
        rows = [r["probabilities"]] if "candidates" in c else r["matrix"]
        if "prior" in c and len(rows) != n:
            raise ValueError("wrong matrix size")
        for row in rows:
            if (
                len(row) != n
                or any(type(x) not in (int, float) or x < 0 or not math.isfinite(x) for x in row)
                or not math.isclose(sum(row), 1, abs_tol=1e-6)
            ):
                raise ValueError("invalid probability distribution")
    elif "frames" in c:
        if type(r["frame"]) is not int or r["frame"] not in c["frames"]:
            raise ValueError("invalid frame")
    elif "legal_actions" in c:
        if r["action"] not in c["legal_actions"] or isinstance(r["action"], bool):
            raise ValueError("invalid action")
        if "state" in c and r["action"] == "STOP":
            x, y = r["pixel"]
            if type(x) != int or type(y) != int or not (0 <= x < 320 and 0 <= y < 240):
                raise ValueError("invalid pixel")
    else:
        a = r["actions"]
        if (
            not isinstance(a, str)
            or not a
            or len(a) > 500
            or set(a) - set("FLRUDS")
            or "S" in a[:-1]
        ):
            raise ValueError("invalid motion")


def completion(config, ctx, images, extra):
    msg = [{"type": "text", "text": json.dumps({**ctx, **extra}, allow_nan=False)}]
    msg.extend({"type": "image_url", "image_url": {"url": encode(im)}} for im in images)
    body = {
        "model": config["model_name"],
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": "You are an embodied agent. Output only JSON. " + prompt(ctx),
            },
            {"role": "user", "content": msg},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if config.get("api_key"):
        headers["Authorization"] = "Bearer " + config["api_key"]
    url = config["base_url"].rstrip("/") + "/chat/completions"
    for attempt in range(3):
        req = Request(url, json.dumps(body).encode(), headers)
        try:
            with urlopen(req, timeout=config["timeout"]) as response:
                answer = json.load(response)["choices"][0]["message"]["content"]
            reply = json.loads(answer.strip().removeprefix("```json").removesuffix("```"))
            validate_reply(ctx, reply)
            return reply
        except HTTPError as exc:
            if exc.code not in (408, 429) and exc.code < 500:
                raise
            if attempt == 2:
                raise
        except (
            URLError,
            TimeoutError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ):
            if attempt == 2:
                raise
        time.sleep(2**attempt)


class Session:
    def __init__(self, directory, config, resume=None):
        self.directory = directory
        self.config = config
        self.history = []
        self.index = 0
        self.resume = resume
        self.log = directory / "answers.jsonl"
        self.prefix = []
        if resume and (resume / "answers.jsonl").is_file():
            self.prefix = (resume / "answers.jsonl").read_text().splitlines()

    def ask(self, context):
        validate_public(context)
        req = self.directory / f"request-{self.index}.json"
        dump(req, context)
        if self.index < len(self.prefix):
            if json.loads((self.resume / req.name).read_text()) != json.loads(req.read_text()):
                raise ValueError("request differs from interrupted episode")
            reply = json.loads(self.prefix[self.index])
        else:
            images, extra = visual_input(self.directory, context, self.history)
            reply = completion(self.config, context, images, extra)
        validate_reply(context, reply)
        with self.log.open("a") as f:
            f.write(json.dumps(reply, allow_nan=False) + "\n")
        self.index += 1
        if "actions" in reply:
            self.history.append({"goal": context["goal"], "actions": reply["actions"]})
        return reply

    def prior(self, context, size):
        values = self.ask(context)["probabilities"]
        if len(values) != size:
            raise ValueError("invalid candidate count")
        return dict(enumerate(values))

    def choose(self, legal_actions, public_context):
        if "utilities" in public_context:
            public_context = {
                k: public_context[k] for k in ("belief", "utilities", "elapsed_s", "path_m")
            }
        return self.ask(dict(public_context, legal_actions=legal_actions))["action"]
