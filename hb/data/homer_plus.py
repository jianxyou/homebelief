"""Preprocess HOMER+ day files into compact arrays (SPEC 1.1 and 6b).

    python -m hb.data.homer_plus --raw <HOMER_PLUS dir> --out <HB_DATA>/processed/homer_plus \
        [--households A B C] [--workers N] [--smoke] [--force]

For every household this writes ``<out>/<H>/{train,test}.npz``, ``meta.json`` and ``stats.json``.

Location of an object at a snapshot
-----------------------------------
The node the object is ``ON`` or ``INSIDE``, ignoring rooms.  When an object has two or more such
parents we follow the dataset's own ``process_data.py`` (``_sparsify``): it keeps only *direct*
parents, i.e. it drops a parent that is an ancestor of another parent (``wine ON table`` and
``table ON mat`` make ``wine ON mat`` redundant, so the wine is on the table; a toothbrush that is
ON the toothbrush holder and ON the bathroom counter, with the holder ON the counter, is on the
holder).  ``process_data.py`` leaves the case "still two parents after that" unresolved; there we
prefer ``INSIDE`` a non-room container over ``ON`` and then the lowest node id.  How often each rule
fired is saved in ``stats.json`` (``parents``).  An object without a non-room parent is located in
the room it is ``INSIDE`` (or ``ON``: e.g. ``groceries ON outside``).

A location can therefore be a room (guitar in the home office) or another placeable object
(spoon on the bowl).  Snapshots are kept exactly as in the raw file (duplicated time stamps
included); the state at time ``t`` is the last snapshot with ``times <= t``.

Smoke mode
----------
``--smoke`` keeps the first 3 train days and 2 test days (household A unless ``--households`` is
given) and never replaces existing output.  A normal run replaces smoke output, and then also
deletes the query and tensor files that were derived from it.
"""
import argparse
import collections
import concurrent.futures
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

PARSER_VERSION = 2
SOURCE_COMMIT = "7b368b3bf77f74071793580d2cab6c831592ccf2"
T_START = 360.0   # queries live in [T_START, T_END), minutes from midnight
T_END = 1440.0
EDGE_KEYS = ("ON", "INSIDE")
OBJECT_CATEGORY = "placable_objects"
ROOM_CATEGORY = "Rooms"
# node classes the dataset's own preprocessing drops (common_data.json: ignored_node_classes)
IGNORED_CLASSES = frozenset(["wall", "light", "ceiling", "floor", "curtain", "maindoor"])
NONE_LABEL = "None"
NOWHERE = "nowhere"            # pseudo location, only created if an object is missing for a whole day
SMOKE_DAYS = {"train": 3, "test": 2}
DERIVED_PATTERNS = ("queries_*.jsonl", "queries_*.jsonl.meta.json", "tensors_*.npz")


# --------------------------------------------------------------------------------------------
# small shared helpers (also used by hb.data.queries and hb.baselines)
# --------------------------------------------------------------------------------------------

def default_workers(cap=32):
    """Number of CPUs this process may use (respects cgroup / SLURM affinity on Linux)."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    return max(1, min(cap, n))


def atomic_write_bytes(path, data):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def atomic_write_json(path, obj, indent=1):
    atomic_write_bytes(path, (json.dumps(obj, indent=indent) + "\n").encode("utf-8"))


def atomic_savez(path, arrays, compressed=True):
    """np.savez to a temporary name, then rename (a reader never sees a partial file)."""
    tmp = "%s.tmp.%d.npz" % (path, os.getpid())
    with open(tmp, "wb") as f:
        if compressed:
            np.savez_compressed(f, **arrays)
        else:
            np.savez(f, **arrays)
    os.replace(tmp, path)


def state_index(times, t):
    """Index of the snapshot that holds at time t: the last one with times <= t."""
    k = int(np.searchsorted(times, t, side="right")) - 1
    return k if k > 0 else 0


def interval_weights(times, t0=T_START, t1=T_END):
    """Minutes for which each snapshot is the current state inside [t0, t1).

    Snapshot i holds on [times[i], times[i+1]); the first one also covers anything before it and
    the last one everything after it (same convention as ``state_index``).
    """
    times = np.asarray(times, dtype=np.float64)
    lo = np.clip(times, t0, t1)
    lo[0] = t0
    hi = np.empty_like(lo)
    hi[:-1] = np.clip(times[1:], t0, t1)
    hi[-1] = t1
    return np.maximum(hi - lo, 0.0)


def occupancy(days, n_obj, n_loc, t0=T_START, t1=T_END):
    """(minutes[O, L], snapshots[O, L]) summed over ``days`` (each a dict with times and loc)."""
    minutes = np.zeros(n_obj * n_loc, dtype=np.float64)
    count = np.zeros(n_obj * n_loc, dtype=np.int64)
    base = (np.arange(n_obj, dtype=np.int64) * n_loc)[None, :]
    for day in days:
        loc = day["loc"].astype(np.int64)
        flat = (base + loc).ravel()
        w = interval_weights(day["times"], t0, t1)
        minutes += np.bincount(flat, weights=np.repeat(w, n_obj), minlength=n_obj * n_loc)
        count += np.bincount(flat, minlength=n_obj * n_loc)
    return minutes.reshape(n_obj, n_loc), count.reshape(n_obj, n_loc)


def location_order(minutes_row, count_row):
    """Locations where an object was found at least once, most frequent first.

    Sorted by time spent there inside the query window, then by number of snapshots, then by
    index.  The first entry is the object's usual location; the candidate lists use this order.
    """
    found = np.flatnonzero(count_row > 0)
    if found.size == 0:
        return found
    order = np.lexsort((found, -count_row[found], -minutes_row[found]))
    return found[order]


def unique_names(classes):
    """Display names: a repeated class name gets #2, #3, ... in list order."""
    seen = collections.Counter()
    out = []
    for c in classes:
        seen[c] += 1
        out.append(c if seen[c] == 1 else "%s#%d" % (c, seen[c]))
    return out


def instance_numbers(classes):
    """0 for the first node of a class, 1 for the second, ... (matches the #2, #3 suffixes)."""
    seen = collections.Counter()
    out = []
    for c in classes:
        out.append(seen[c])
        seen[c] += 1
    return out


def load_meta(household_dir):
    with open(os.path.join(household_dir, "meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_days(household_dir, split, n_days=None):
    """List of day dicts {times float64 [T], loc int16 [T, O], act_coarse [T], act_fine [T]}."""
    path = os.path.join(household_dir, "%s.npz" % split)
    days = []
    with np.load(path) as z:
        if n_days is None:
            n_days = len([k for k in z.files if k.endswith("_times")])
        for d in range(n_days):
            days.append({
                "times": z["day%03d_times" % d].astype(np.float64),
                "loc": z["day%03d_loc" % d],
                "act_coarse": z["day%03d_act_coarse" % d],
                "act_fine": z["day%03d_act_fine" % d],
            })
    return days


def activity_segments(times, act, none_index=0):
    """Maximal runs of the same label over the T-1 intervals: list of (t0, t1, label, i0, i1).

    Interval i is [times[i], times[i+1]) and carries act[i]; i1 is exclusive.  ``None`` runs are
    included (the caller filters).
    """
    out = []
    n = len(times) - 1
    i = 0
    while i < n:
        j = i + 1
        while j < n and act[j] == act[i]:
            j += 1
        out.append((float(times[i]), float(times[j]), int(act[i]), i, j))
        i = j
    return out


# --------------------------------------------------------------------------------------------
# one day
# --------------------------------------------------------------------------------------------

def _labels(raw, n, anomalies, what):
    if raw is None:
        anomalies["missing_%s" % what] += 1
        raw = []
    out = [NONE_LABEL if a is None else str(a) for a in raw]
    if len(out) != n:
        anomalies["%s_length_mismatch" % what] += 1
        out = (out + [NONE_LABEL] * n)[:n]
    return out


def _ancestors(node, par, memo):
    """All nodes reachable from ``node`` through ON/INSIDE edges."""
    got = memo.get(node)
    if got is not None:
        return got
    seen = set()
    stack = [b for _, b in par.get(node, ())]
    while stack:
        b = stack.pop()
        if b in seen:
            continue
        seen.add(b)
        stack.extend(c for _, c in par.get(b, ()))
    memo[node] = seen
    return seen


def resolve_location(oid, par, is_room, memo):
    """Location node of object ``oid`` in one graph: (node id or -1, name of the rule used)."""
    ps = par.get(oid)
    if not ps:
        return -1, "no_parent"
    rels = {}
    for r, b in ps:
        rels.setdefault(b, set()).add(r)
    nonroom = [b for b in rels if not is_room.get(b, False)]
    if len(nonroom) == 1:
        return nonroom[0], "one"
    if not nonroom:
        rooms = sorted(rels)
        inside = [b for b in rooms if "INSIDE" in rels[b]]
        return (inside[0] if inside else rooms[0]), ("room" if len(rooms) == 1 else "room_several")
    # two or more non-room parents: keep direct parents only (dataset rule)
    keep = [b for b in nonroom if not any(b in _ancestors(b2, par, memo) for b2 in nonroom if b2 != b)]
    if len(keep) == 1:
        return keep[0], "multi_direct_parent"
    pool = sorted(keep if keep else nonroom)
    inside = [b for b in pool if "INSIDE" in rels[b]]
    if inside and len(inside) < len(pool):
        return inside[0], "multi_prefer_inside"
    return (inside[0] if inside else pool[0]), "multi_lowest_id"


def parse_day(task):
    """Parse one raw day file.  Returns small arrays keyed by node ids (no graphs)."""
    split, day, path = task
    t0 = time.time()
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    graphs = d["graphs"]
    times = np.asarray(d["times"], dtype=np.float64)
    n_t = len(graphs)
    if n_t == 0 or len(times) != n_t:
        raise ValueError("%s: %d graphs but %d times" % (path, n_t, len(times)))
    anomalies = collections.Counter()
    if np.any(np.diff(times) < 0):
        anomalies["times_not_sorted"] += 1
        times = np.maximum.accumulate(times)
    coarse = _labels(d.get("activities_coarse"), n_t - 1, anomalies, "activities_coarse")
    fine = _labels(d.get("activities"), n_t - 1, anomalies, "activities")

    node_info = {}
    for g in graphs:
        for n in g["nodes"]:
            nid = n["id"]
            info = (str(n.get("class_name")), str(n.get("category")))
            old = node_info.get(nid)
            if old is None:
                node_info[nid] = info
            elif old != info:
                anomalies["node_changed_class_or_category"] += 1
    ignored = set(i for i, (c, _) in node_info.items() if c in IGNORED_CLASSES)
    is_room = dict((i, cat == ROOM_CATEGORY) for i, (_, cat) in node_info.items())
    obj_ids = sorted(i for i, (c, cat) in node_info.items() if cat == OBJECT_CATEGORY and i not in ignored)
    col = dict((oid, j) for j, oid in enumerate(obj_ids))
    parent = np.full((n_t, len(obj_ids)), -1, dtype=np.int32)
    rules = collections.Counter()
    relations = collections.Counter()
    multi = collections.Counter()
    node_counts = collections.Counter()
    room_of = {}
    for i, g in enumerate(graphs):
        present = set(n["id"] for n in g["nodes"])
        node_counts[len(present)] += 1
        par = {}
        for e in g["edges"]:
            r = e["relation_type"]
            relations[r] += 1
            if r not in EDGE_KEYS:
                continue
            a, b = e["from_id"], e["to_id"]
            if a == b or a in ignored or b in ignored or b not in node_info:
                continue
            par.setdefault(a, []).append((r, b))
        if i == 0:      # room of every fixed node (furniture, appliances, ...), an extra for prompts
            for a, ps in par.items():
                if a in col:
                    continue
                rooms = sorted(b for r, b in ps if is_room.get(b, False) and r == "INSIDE")
                if rooms:
                    room_of[a] = rooms[0]
        memo = {}
        for oid in obj_ids:
            if oid not in present:
                rules["absent"] += 1
                continue
            loc, rule = resolve_location(oid, par, is_room, memo)
            rules[rule] += 1
            parent[i, col[oid]] = loc
            if rule.startswith("multi"):
                key = "%s <- %s => %s" % (
                    node_info[oid][0],
                    " + ".join(sorted(set("%s %s" % (r, node_info[b][0]) for r, b in par[oid] if not is_room.get(b, False)))),
                    node_info[loc][0])
                multi["%s | %s" % (rule, key)] += 1
    return {
        "split": split, "day": day, "path": path, "times": times,
        "obj_ids": np.asarray(obj_ids, dtype=np.int64), "parent": parent,
        "coarse": coarse, "fine": fine,
        "node_info": dict((int(k), v) for k, v in node_info.items()),
        "room_of": dict((int(k), int(v)) for k, v in room_of.items()),
        "rules": dict(rules), "relations": dict(relations), "multi": dict(multi),
        "anomalies": dict(anomalies), "node_counts": dict(node_counts),
        "seconds": time.time() - t0, "bytes": os.path.getsize(path),
    }


# --------------------------------------------------------------------------------------------
# one household
# --------------------------------------------------------------------------------------------

def list_day_files(raw, household, split, limit=None):
    d = os.path.join(raw, "Household%s" % household, "routines_%s" % split)
    if not os.path.isdir(d):
        raise FileNotFoundError("missing directory %s" % d)
    files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
    if not files:
        raise FileNotFoundError("no day files in %s" % d)
    if limit:
        files = files[:limit]
    return [os.path.join(d, f) for f in files]


def is_done(hdir, smoke):
    """True if a usable processed household is already there (a smoke run accepts anything)."""
    try:
        meta = load_meta(hdir)
    except (OSError, ValueError):
        return False
    for f in ("train.npz", "test.npz", "stats.json"):
        if not os.path.isfile(os.path.join(hdir, f)):
            return False
    if meta.get("parser_version") != PARSER_VERSION:
        return False
    if meta.get("smoke") and not smoke:
        return False
    return True


def remove_derived(hdir):
    """Delete query and tensor files built from an older version of this household."""
    removed = []
    for pat in DERIVED_PATTERNS:
        for p in glob.glob(os.path.join(hdir, pat)):
            try:
                os.remove(p)
                removed.append(os.path.basename(p))
            except OSError:
                pass
    return removed


def _mean_sd(xs):
    xs = np.asarray(xs, dtype=np.float64)
    if xs.size == 0:
        return {"mean": None, "sd": None, "min": None, "max": None}
    return {"mean": float(xs.mean()), "sd": float(xs.std(ddof=1)) if xs.size > 1 else 0.0,
            "min": float(xs.min()), "max": float(xs.max())}


def _fill_missing(parent):
    """Forward then backward fill of -1 entries along time.  Returns the number filled."""
    n = 0
    for j in range(parent.shape[1]):
        colv = parent[:, j]
        miss = colv < 0
        if not miss.any() or miss.all():
            continue
        n += int(miss.sum())
        idx = np.where(~miss, np.arange(len(colv)), -1)
        idx = np.maximum.accumulate(idx)
        first = int(np.flatnonzero(~miss)[0])
        idx[idx < 0] = first
        parent[:, j] = colv[idx]
    return n


def compute_stats(days, meta, per_day_moves):
    """Statistics of one household (see SPEC 1.1).  ``days``: {"train": [...], "test": [...]}."""
    n_obj, n_loc = len(meta["objects"]), len(meta["locations"])
    dyn = np.asarray(meta["dynamic_objects"], dtype=np.int64)
    usual = np.asarray(meta["usual_location"], dtype=np.int64)
    coarse_names = meta["activities_coarse"]
    stats = {}
    for split in ("train", "test"):
        stats["moves_per_day_%s" % split] = _mean_sd(per_day_moves[split])
        stats["snapshots_per_day_%s" % split] = _mean_sd([len(d["times"]) for d in days[split]])
    stats["moves_per_day_train_list"] = [int(x) for x in per_day_moves["train"]]

    # fraction of the query window each dynamic object spends away from its usual location
    for split in ("train", "test"):
        minutes, _ = occupancy(days[split], n_obj, n_loc)
        total = minutes.sum(axis=1)
        away = 1.0 - minutes[np.arange(n_obj), usual] / np.maximum(total, 1e-9)
        per = dict((meta["objects"][o], round(float(away[o]), 4)) for o in dyn)
        stats["away_from_usual_%s" % split] = {
            "mean_over_dynamic_objects": float(away[dyn].mean()) if dyn.size else None,
            "median_over_dynamic_objects": float(np.median(away[dyn])) if dyn.size else None,
            "per_object": per,
        }
        # expected number of dynamic objects away from usual at a uniformly random time
        if dyn.size:
            stats["mean_objects_away_at_a_time_%s" % split] = float(away[dyn].sum())

    # for each coarse activity: how many distinct objects one instance moves (train days)
    per_act = collections.defaultdict(list)
    union = collections.defaultdict(set)
    for day in days["train"]:
        loc = day["loc"]
        moved = loc[1:] != loc[:-1]                       # [T-1, O]: change during interval i
        for (_, _, a, i0, i1) in activity_segments(day["times"], day["act_coarse"]):
            objs = np.flatnonzero(moved[i0:i1].any(axis=0))
            per_act[a].append(len(objs))
            union[a].update(int(o) for o in objs)
    acts = {}
    for a in sorted(per_act):
        c = np.asarray(per_act[a], dtype=np.float64)
        acts[coarse_names[a]] = {
            "instances": int(c.size),
            "mean_distinct_objects_per_instance": round(float(c.mean()), 3),
            "median_distinct_objects_per_instance": float(np.median(c)),
            "max_distinct_objects_per_instance": int(c.max()),
            "frac_instances_moving_2_or_more": round(float((c >= 2).mean()), 3),
            "distinct_objects_overall": len(union[a]),
            "objects": [meta["objects"][o] for o in sorted(union[a])],
        }
    stats["objects_moved_per_activity"] = acts
    real = [v for k, v in acts.items() if k != NONE_LABEL]
    if real:
        inst = np.asarray([v["instances"] for v in real], dtype=np.float64)
        mean = np.asarray([v["mean_distinct_objects_per_instance"] for v in real], dtype=np.float64)
        stats["objects_moved_per_activity_summary"] = {
            "activities": len(real),
            "mean_over_activities_of_mean_distinct_objects": round(float(mean.mean()), 3),
            "mean_over_instances_of_distinct_objects": round(float((mean * inst).sum() / inst.sum()), 3),
            "activities_moving_2_or_more_on_average": int((mean >= 2).sum()),
            "activities_moving_nothing": int((mean == 0).sum()),
        }

    # candidate-list coverage on test days, exact for the query distribution as long as no object
    # has more than 25 training locations (then the cap could cut the truth off)
    _, count_train = occupancy(days["train"], n_obj, n_loc)
    known = count_train > 0
    stats["train_locations_per_dynamic_object"] = _mean_sd(known[dyn].sum(axis=1)) if dyn.size else None
    num_any = den_any = num_mis = den_mis = 0.0
    for day in days["test"]:
        w = interval_weights(day["times"])
        loc = day["loc"].astype(np.int64)[:, dyn]                     # [T, D]
        cov = known[dyn[None, :], loc]                                # truth is a training location
        away = loc != usual[dyn][None, :]
        num_any += float((w * cov.mean(axis=1)).sum())
        den_any += float(w.sum())
        n_away = away.sum(axis=1)
        ok = n_away > 0
        frac = np.where(ok, (cov & away).sum(axis=1) / np.maximum(n_away, 1), 0.0)
        num_mis += float((w * frac).sum())
        den_mis += float((w * ok).sum())
    stats["candidate_coverage_test"] = {
        "any": num_any / den_any if den_any else None,
        "missing": num_mis / den_mis if den_mis else None,
        "frac_of_time_with_some_object_away": den_mis / den_any if den_any else None,
        "note": "time-weighted over test days; truth is among the object's training locations",
    }
    return stats


def build_household(raw, out, household, workers=None, smoke=False, force=False, log=print):
    hdir = os.path.join(out, household)
    if not force and is_done(hdir, smoke):
        log("[homer_plus] %s: already processed in %s, skipping" % (household, hdir))
        return load_meta(hdir)
    t_start = time.time()
    os.makedirs(hdir, exist_ok=True)
    tasks = []
    for split in ("train", "test"):
        files = list_day_files(raw, household, split, SMOKE_DAYS[split] if smoke else None)
        tasks.extend((split, d, p) for d, p in enumerate(files))
    workers = default_workers() if not workers or workers < 1 else int(workers)
    workers = min(workers, len(tasks))
    log("[homer_plus] %s: parsing %d day files with %d workers" % (household, len(tasks), workers))
    if workers <= 1:
        results = [parse_day(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(parse_day, tasks, chunksize=1))
    t_parse = time.time() - t_start

    # ---- vocabularies (node ids are stable within a household) -----------------------------
    node_info = {}
    anomalies = collections.Counter()
    rules = collections.Counter()
    relations = collections.Counter()
    multi = collections.Counter()
    node_counts = collections.Counter()
    for r in results:
        for nid, info in r["node_info"].items():
            info = tuple(info)
            if nid in node_info and node_info[nid] != info:
                anomalies["node_differs_between_days"] += 1
            node_info.setdefault(nid, info)
        for src, dst in ((r["anomalies"], anomalies), (r["rules"], rules), (r["relations"], relations),
                         (r["multi"], multi), (r["node_counts"], node_counts)):
            for k, v in src.items():
                dst[k] += v
    obj_ids = sorted(set(int(x) for r in results for x in r["obj_ids"]))
    n_obj = len(obj_ids)
    if n_obj == 0:
        raise ValueError("household %s: no node of category %s" % (household, OBJECT_CATEGORY))
    obj_col = dict((oid, j) for j, oid in enumerate(obj_ids))

    filled = 0
    need_nowhere = False
    parents = []
    for r in results:
        full = np.full((len(r["times"]), n_obj), -1, dtype=np.int64)
        cols = [obj_col[int(x)] for x in r["obj_ids"]]
        full[:, cols] = r["parent"]
        filled += _fill_missing(full)
        if (full < 0).any():
            need_nowhere = True
        parents.append(full)
    if filled:
        anomalies["location_filled_from_neighbour_snapshot"] += filled
    loc_ids = sorted(set(int(x) for p in parents for x in np.unique(p) if x >= 0))
    loc_classes = [node_info[i][0] for i in loc_ids]
    loc_cats = [node_info[i][1] for i in loc_ids]
    loc_node_ids = list(loc_ids)
    if need_nowhere:
        anomalies["object_missing_for_a_whole_day"] += 1
        loc_classes.append(NOWHERE)
        loc_cats.append("None")
        loc_node_ids.append(-1)
    n_loc = len(loc_node_ids)
    if n_loc > 32000 or n_obj > 32000:
        raise ValueError("too many objects or locations for int16")
    loc_arr = np.asarray(loc_ids, dtype=np.int64)

    coarse_names = [NONE_LABEL] + sorted(set(a for r in results for a in r["coarse"]) - set([NONE_LABEL]))
    fine_names = [NONE_LABEL] + sorted(set(a for r in results for a in r["fine"]) - set([NONE_LABEL]))
    coarse_idx = dict((a, i) for i, a in enumerate(coarse_names))
    fine_idx = dict((a, i) for i, a in enumerate(fine_names))

    # ---- day arrays -------------------------------------------------------------------------
    days = {"train": [], "test": []}
    day_files = {"train": [], "test": []}
    per_day_moves = {"train": [], "test": []}
    arrays = {"train": {}, "test": {}}
    sha = hashlib.sha1()
    for r, par in zip(results, parents):
        split, d = r["split"], r["day"]
        loc = np.where(par >= 0, np.searchsorted(loc_arr, np.maximum(par, 0)), n_loc - 1).astype(np.int16)
        n_t = len(r["times"])
        ac = np.zeros(n_t, dtype=np.int16)
        af = np.zeros(n_t, dtype=np.int16)
        if n_t > 1:
            ac[:-1] = [coarse_idx[a] for a in r["coarse"]]
            af[:-1] = [fine_idx[a] for a in r["fine"]]
            ac[-1], af[-1] = ac[-2], af[-2]          # label repeated for the last snapshot
        times32 = r["times"].astype(np.float32)
        day = {"times": times32.astype(np.float64), "loc": loc, "act_coarse": ac, "act_fine": af}
        days[split].append(day)
        day_files[split].append(os.path.basename(r["path"]))
        per_day_moves[split].append(int((loc[1:] != loc[:-1]).sum()))
        key = "day%03d_" % d
        arrays[split][key + "times"] = times32
        arrays[split][key + "loc"] = loc
        arrays[split][key + "act_coarse"] = ac
        arrays[split][key + "act_fine"] = af
        for a in (times32, loc, ac, af):
            sha.update(np.ascontiguousarray(a).tobytes())

    # ---- dynamic objects, usual locations ---------------------------------------------------
    moved_train = np.zeros(n_obj, dtype=bool)
    for day in days["train"]:
        moved_train |= (day["loc"][1:] != day["loc"][:-1]).any(axis=0)
    dynamic = [int(o) for o in np.flatnonzero(moved_train)]
    minutes, count = occupancy(days["train"], n_obj, n_loc)
    usual = []
    for o in range(n_obj):
        order = location_order(minutes[o], count[o])
        usual.append(int(order[0]) if order.size else 0)

    obj_classes = [node_info[i][0] for i in obj_ids]
    loc_is_obj = [obj_col.get(i, -1) for i in loc_node_ids]
    room_of = {}
    for r in results:
        for k, v in r["room_of"].items():
            room_of.setdefault(k, v)
    loc_rooms = [node_info[room_of[i]][0] if i in room_of and room_of[i] in node_info else None for i in loc_node_ids]
    sha.update(json.dumps([obj_classes, loc_classes, coarse_names, fine_names, dynamic, usual]).encode("utf-8"))
    meta = {
        "household": household,
        "objects": unique_names(obj_classes),
        "locations": unique_names(loc_classes),
        "object_classes": obj_classes,
        "location_classes": loc_classes,
        "location_categories": loc_cats,
        "activities_coarse": coarse_names,
        "activities_fine": fine_names,
        "dynamic_objects": dynamic,
        "usual_location": usual,
        "n_days": {"train": len(days["train"]), "test": len(days["test"])},
        # extras (not in the spec, safe to ignore)
        "object_node_ids": [int(i) for i in obj_ids],
        "location_node_ids": [int(i) for i in loc_node_ids],
        "location_object_index": [int(i) for i in loc_is_obj],
        "location_rooms": loc_rooms,
        "day_files": day_files,
        "smoke": bool(smoke),
        "parser_version": PARSER_VERSION,
        "source_commit": SOURCE_COMMIT,
        "fingerprint": sha.hexdigest(),
        "t_start": T_START, "t_end": T_END,
    }

    # ---- statistics -------------------------------------------------------------------------
    stats = {
        "household": household, "smoke": bool(smoke),
        "n_objects": n_obj, "n_dynamic_objects": len(dynamic), "n_locations": n_loc,
        "n_locations_by_category": dict(collections.Counter(loc_cats)),
        "n_days": meta["n_days"],
        "n_activities_coarse": len(coarse_names) - 1, "n_activities_fine": len(fine_names) - 1,
    }
    stats.update(compute_stats(days, meta, per_day_moves))
    cases = sum(rules.values())
    one = rules.get("one", 0)
    none = rules.get("room", 0) + rules.get("room_several", 0)
    several = sum(v for k, v in rules.items() if k.startswith("multi"))
    all_loc = np.concatenate([d["loc"].ravel() for s in ("train", "test") for d in days[s]])
    is_obj_loc = np.asarray([i >= 0 for i in loc_is_obj])
    stats["parents"] = {
        "object_snapshot_cases": int(cases),
        "frac_one_non_room_parent": one / cases if cases else None,
        "frac_no_non_room_parent_room_used": none / cases if cases else None,
        "frac_two_or_more_non_room_parents": several / cases if cases else None,
        "rule_counts": dict(rules),
        "multi_parent_patterns": dict(multi.most_common(30)),
        "frac_located_on_another_placeable_object": float(is_obj_loc[all_loc].mean()),
        "rule": "direct parent (process_data.py _sparsify); then INSIDE over ON; then lowest node id",
    }
    stats["relations"] = dict(relations)
    stats["nodes_per_graph"] = dict((str(k), v) for k, v in node_counts.items())
    stats["anomalies"] = dict(anomalies)
    stats["seconds"] = {"parse": round(t_parse, 2), "per_day_file_mean": round(float(np.mean([r["seconds"] for r in results])), 3)}
    stats["raw_megabytes"] = round(sum(r["bytes"] for r in results) / 1e6, 1)

    # ---- write (meta.json last: it marks the household as done) -------------------------------
    old_fp = None
    try:
        old_fp = load_meta(hdir).get("fingerprint")
    except (OSError, ValueError):
        pass
    if old_fp is not None and old_fp != meta["fingerprint"]:
        removed = remove_derived(hdir)
        if removed:
            log("[homer_plus] %s: data changed, removed %d stale derived files" % (household, len(removed)))
        try:
            os.remove(os.path.join(hdir, "meta.json"))
        except OSError:
            pass
    for split in ("train", "test"):
        atomic_savez(os.path.join(hdir, "%s.npz" % split), arrays[split])
    stats["seconds"]["total"] = round(time.time() - t_start, 2)
    atomic_write_json(os.path.join(hdir, "stats.json"), stats)
    atomic_write_json(os.path.join(hdir, "meta.json"), meta)
    print_stats(stats, log)
    return meta


def print_stats(stats, log=print):
    h = stats["household"]
    log("[homer_plus] ===== household %s%s =====" % (h, " (SMOKE)" if stats.get("smoke") else ""))
    log("  days %s | objects %d | dynamic objects %d | locations %d %s" % (
        stats["n_days"], stats["n_objects"], stats["n_dynamic_objects"], stats["n_locations"],
        stats["n_locations_by_category"]))
    m = stats["moves_per_day_train"]
    log("  moves per train day: mean %.1f sd %.1f (min %.0f, max %.0f); snapshots per day %.0f" % (
        m["mean"], m["sd"], m["min"], m["max"], stats["snapshots_per_day_train"]["mean"]))
    a = stats["away_from_usual_train"]
    if a["mean_over_dynamic_objects"] is not None:
        log("  time away from the usual location (dynamic objects, train): mean %.3f median %.3f; "
            "objects away at a random time: %.2f" % (a["mean_over_dynamic_objects"], a["median_over_dynamic_objects"],
                                                     stats.get("mean_objects_away_at_a_time_train", float("nan"))))
    p = stats["parents"]
    log("  non-room parents: one %.4f | none (room used) %.4f | two or more %.4f | on another object %.4f" % (
        p["frac_one_non_room_parent"], p["frac_no_non_room_parent_room_used"],
        p["frac_two_or_more_non_room_parents"], p["frac_located_on_another_placeable_object"]))
    log("  rules used: %s" % p["rule_counts"])
    for k, v in sorted(p["multi_parent_patterns"].items(), key=lambda kv: -kv[1])[:6]:
        log("    %6d  %s" % (v, k))
    c = stats["candidate_coverage_test"]
    if c["any"] is not None:
        log("  candidate coverage on test days: any %.4f | missing %s | some object away %.3f of the time" % (
            c["any"], "%.4f" % c["missing"] if c["missing"] is not None else "n/a",
            c["frac_of_time_with_some_object_away"]))
    log("  distinct objects moved by one instance of a coarse activity (train):")
    acts = stats["objects_moved_per_activity"]
    for name in sorted(acts, key=lambda k: -acts[k]["mean_distinct_objects_per_instance"]):
        v = acts[name]
        log("    %-24s instances %4d | mean %5.2f | median %4.1f | max %2d | >=2 in %.2f | overall %2d" % (
            name, v["instances"], v["mean_distinct_objects_per_instance"], v["median_distinct_objects_per_instance"],
            v["max_distinct_objects_per_instance"], v["frac_instances_moving_2_or_more"], v["distinct_objects_overall"]))
    if stats["anomalies"]:
        log("  ANOMALIES: %s" % stats["anomalies"])
    log("  seconds: %s | raw %.0f MB" % (stats["seconds"], stats["raw_megabytes"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Preprocess HOMER+ (SPEC 1.1)")
    ap.add_argument("--raw", required=True, help="HOMER_PLUS checkout (contains HouseholdA ...)")
    ap.add_argument("--out", required=True, help="<HB_DATA>/processed/homer_plus")
    ap.add_argument("--households", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=0, help="0 = all CPUs this process may use (max 32)")
    ap.add_argument("--smoke", action="store_true", help="household A, first 3 train days and 2 test days")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    households = args.households or (["A"] if args.smoke else ["A", "B", "C"])
    if not os.path.isdir(args.raw):
        print("[homer_plus] raw directory not found: %s (run scripts/get_data.sh or set HB_RAW)" % args.raw)
        return 2
    os.makedirs(args.out, exist_ok=True)
    failed = []
    t0 = time.time()
    for h in households:
        try:
            build_household(args.raw, args.out, h, args.workers, args.smoke, args.force)
        except Exception as e:  # one broken household must not stop the others
            import traceback
            traceback.print_exc()
            print("[homer_plus] household %s FAILED: %r" % (h, e))
            failed.append(h)
        sys.stdout.flush()
    print("[homer_plus] done in %.1fs; failed: %s" % (time.time() - t0, failed or "none"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
