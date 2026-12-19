"""Render a query (docs/SPEC.md section 2) as a chat prompt for one condition (section 2.2).

    SELF       every visit: its time, the places looked at, whether and where the TARGET was seen
    HOME       SELF plus every other object's sightings in every visit
    ...+ACT    plus the oracle activity segments and the current activity

The candidates are listed with letters A, B, C, ... in the order of query["candidates"]; the model
answers with one letter. The only difference between SELF and HOME is the "Also saw" lines.

Example (HOME+ACT with the zero-shot habit line):

    I am a robot in a home. People move things while I am not looking.
    Home A. Now 08:32.
    What I saw today:
    - 06:40 looked at: cupboard, sink, table. mug: seen at cupboard.
      Also saw: plate, food_cereal at table; milk at fridge.
    - 08:32 (now) looked at: table, sink. mug: not seen.
      Also saw: food_cereal, bowl at table.
    Activities today: wake_up 06:00-06:10; breakfast 08:05-now. Current activity: breakfast.
    Usual places of the mug around this time: cupboard 71%, sink 20%, table 9%.
    Where is the mug now?
    A. cupboard  B. sink  C. table
    Answer with one letter.
"""

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXY"  # 25 letters = the cap on candidates (SPEC 2.1)
MAX_CANDIDATES = len(LETTERS)
CONDS = ("SELF", "HOME", "SELF+ACT", "HOME+ACT")
INTRO = "I am a robot in a home. People move things while I am not looking."


def parse_cond(cond):
    """'HOME+ACT' -> ('HOME', True). Raises ValueError for an unknown condition."""
    if cond not in CONDS:
        raise ValueError("unknown condition %r (expected one of %s)" % (cond, ", ".join(CONDS)))
    base, _, extra = cond.partition("+")
    return base, extra == "ACT"


def hhmm(t):
    """Minutes from midnight -> 'HH:MM' (seconds dropped)."""
    m = int(float(t) + 1e-6)
    return "%02d:%02d" % (m // 60, m % 60)


def is_none_activity(name):
    """True for the 'nothing is going on' label, however it is spelled."""
    return name is None or str(name).strip().lower() in ("", "none", "null", "idle")


def candidates(query):
    """Candidate location indices, in letter order (at most 25)."""
    return list(query.get("candidates") or [])[:MAX_CANDIDATES]


def truth_index(query):
    """Index of the true location in the candidate list, or -1 if it is not a candidate."""
    cands = candidates(query)
    truth = query.get("truth")
    return cands.index(truth) if truth in cands else -1


def _name(names, idx, kind):
    try:
        i = int(idx)
    except (TypeError, ValueError):
        return "%s_%s" % (kind, idx)
    if names is not None and 0 <= i < len(names):
        return str(names[i])
    return "%s_%d" % (kind, i)


def target_name(query, meta):
    names = meta.get("objects")
    tgt = query.get("target")
    if names is not None and isinstance(tgt, int) and 0 <= tgt < len(names):
        return str(names[tgt])
    return str(query.get("target_name", "object_%s" % tgt))


def _visit_lines(query, meta, home):
    objs, locs = meta.get("objects"), meta.get("locations")
    target = query.get("target")
    tname = target_name(query, meta)
    lines = []
    for visit in query.get("visits") or []:
        looked = [_name(locs, l, "place") for l in visit.get("locs") or []]
        seen = [(pair[0], pair[1]) for pair in visit.get("seen") or []]
        where = [_name(locs, l, "place") for o, l in seen if o == target]
        line = "- %s%s looked at: %s. " % (
            hhmm(visit.get("t", query.get("t_q", 0.0))),
            " (now)" if visit.get("fresh") else "",
            ", ".join(looked) if looked else "nothing",
        )
        line += "%s: %s." % (tname, "seen at " + " and ".join(where) if where else "not seen")
        if home:
            # group the other objects by place, places in the order they were looked at
            order = {l: k for k, l in enumerate(visit.get("locs") or [])}
            groups = {}
            for o, l in seen:
                if o != target:
                    groups.setdefault(l, []).append(_name(objs, o, "object"))
            parts = [
                "%s at %s" % (", ".join(groups[l]), _name(locs, l, "place"))
                for l in sorted(groups, key=lambda l: order.get(l, len(order)))
            ]
            line += "\n  Also saw: %s." % ("; ".join(parts) if parts else "nothing else")
        lines.append(line)
    return lines or ["- nothing yet."]


def _activity_line(query):
    t_q = float(query.get("t_q", 0.0))
    segs = []  # [t0, t1, name], idle time dropped, touching segments of one activity merged
    for a in query.get("acts") or []:
        name = a.get("name")
        if is_none_activity(name):
            continue
        t0, t1 = float(a.get("t0", 0.0)), float(a.get("t1", t_q))
        if t0 > t_q + 1e-6:
            continue  # never show the future
        if segs and segs[-1][2] == name and abs(segs[-1][1] - t0) < 1e-6:
            segs[-1][1] = t1
        else:
            segs.append([t0, t1, str(name)])
    now = query.get("act_now")
    now_name = "none" if is_none_activity(now) else str(now)
    parts = []
    for k, (t0, t1, name) in enumerate(segs):
        ongoing = k == len(segs) - 1 and name == now_name and t1 >= t_q - 1e-6
        parts.append("%s %s-%s" % (name, hhmm(t0), "now" if ongoing else hhmm(min(t1, t_q))))
    return "Activities today: %s. Current activity: %s." % ("; ".join(parts) if parts else "none so far", now_name)


def _habit_line(tname, habits):
    parts = []
    for place, frac in habits:
        pct = int(round(100.0 * float(frac)))
        parts.append("%s %s" % (place, "%d%%" % pct if pct >= 1 else "<1%"))
    return "Usual places of the %s around this time: %s." % (tname, ", ".join(parts))


class Habits:
    """Where each object usually is at each time of day, from a household's training days
    (train.npz and meta.json, SPEC 6b). habits(query) -> [(place name, fraction), ...]: the 5 most
    frequent places of the query's target within one hour of the query time, most frequent first.
    For a training query its own day is left out."""

    def __init__(self, household_dir, top=5, window=120.0):
        import json
        import os

        import numpy as np

        self.np, self.top, self.window = np, int(top), float(window)
        with open(os.path.join(str(household_dir), "meta.json"), encoding="utf-8") as f:
            self.locations = json.load(f)["locations"]
        data = np.load(os.path.join(str(household_dir), "train.npz"))
        days = sorted(k[: -len("_times")] for k in data.files if k.endswith("_times"))
        if not days:
            raise RuntimeError("no training days in %s/train.npz" % household_dir)
        grid = np.arange(360, 1440)  # one sample per minute, 06:00 to 24:00
        per_day = []
        for day in days:
            times, loc = np.asarray(data[day + "_times"], dtype=np.float64), np.asarray(data[day + "_loc"])
            per_day.append(loc[np.clip(np.searchsorted(times, grid, side="right") - 1, 0, len(times) - 1)])
        self.loc = np.stack(per_day)  # [days, 1080, objects]: where each object is at each minute
        self.day_row = {int(day[3:]): k for k, day in enumerate(days) if day[3:].isdigit()}

    def __call__(self, query):
        np = self.np
        t_q, obj = float(query.get("t_q", 0.0)), int(query["target"])
        a = int(min(1079, max(0, round(t_q - self.window / 2.0) - 360)))
        b = int(min(1080, max(a + 1, round(t_q + self.window / 2.0) - 360)))
        block = self.loc[:, a:b, obj]
        row = self.day_row.get(query.get("day")) if query.get("split") == "train" else None
        if row is not None and len(block) > 1:
            block = np.delete(block, row, axis=0)
        vals = block.reshape(-1).astype(np.int64)
        vals = vals[vals >= 0]
        if vals.size == 0:
            return []
        counts = np.bincount(vals, minlength=len(self.locations))
        best = np.argsort(-counts, kind="stable")[: self.top]
        return [(str(self.locations[i]) if i < len(self.locations) else "place_%d" % i, float(counts[i]) / vals.size)
                for i in best if counts[i] > 0]


def with_habits(meta, household_dir):
    """A copy of `meta` with which render() adds the habit line (prompt mode `habits`)."""
    return dict(meta, _habits=Habits(household_dir))


def render_text(query, cond, meta, habits=None):
    """The prompt as one string. `habits` (zero-shot only) is a list of (place name, fraction),
    most frequent first: where the target usually is around this time of day."""
    base, act = parse_cond(cond)
    tname = target_name(query, meta)
    locs = meta.get("locations")
    lines = [
        INTRO,
        "Home %s. Now %s." % (query.get("household", "?"), hhmm(query.get("t_q", 0.0))),
        "What I saw today:",
    ]
    lines += _visit_lines(query, meta, home=(base == "HOME"))
    if act:
        lines.append(_activity_line(query))
    if habits is None and callable(meta.get("_habits")):
        habits = meta["_habits"](query)  # prompt mode `habits`, see with_habits()
    if habits:
        lines.append(_habit_line(tname, habits))
    lines.append("Where is the %s now?" % tname)
    lines.append("The options are ordered from the most usual place for this object to the least usual.")
    options = ["%s. %s" % (LETTERS[k], _name(locs, c, "place")) for k, c in enumerate(candidates(query))]
    if options:
        lines.append("  ".join(options))
    lines.append("Answer with one letter.")
    return "\n".join(lines)


def render(query, cond, meta, habits=None):
    """Chat messages for one query under one condition (a single user turn)."""
    return [{"role": "user", "content": render_text(query, cond, meta, habits)}]
