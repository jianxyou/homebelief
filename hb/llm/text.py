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
    if habits:
        lines.append(_habit_line(tname, habits))
    lines.append("Where is the %s now?" % tname)
    options = ["%s. %s" % (LETTERS[k], _name(locs, c, "place")) for k, c in enumerate(candidates(query))]
    if options:
        lines.append("  ".join(options))
    lines.append("Answer with one letter.")
    return "\n".join(lines)


def render(query, cond, meta, habits=None):
    """Chat messages for one query under one condition (a single user turn)."""
    return [{"role": "user", "content": render_text(query, cond, meta, habits)}]
