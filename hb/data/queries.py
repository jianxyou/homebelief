"""Robot model and queries (SPEC 2, 2.1, 2.2).

    python -m hb.data.queries --data <processed dir> --household A --split test --qtype any \
        --n 10000 --seed 0 --out <file> [--part all|fit|val] [--workers N] [--smoke] [--force]

``iter_queries(household, split, qtype, n, seed, data=...)`` yields the query dicts of the spec.
Query ``i`` of a set depends only on ``(seed, household, split, qtype, i)`` and on the days it may
use, so a set is the same however it is chunked over processes, and the first ``n`` queries of a
longer set are the shorter set.

Conventions that the spec leaves open (all documented here, none changes a field name):

* The state at time ``t`` is the last snapshot with ``times <= t``.  ``t_q`` and visit times are
  rounded to 0.01 minute before the state is read, so the stored time is the time that was used.
* "Training frequency" is time spent at a location inside [360, 1440) over *all* training days;
  ties go to the number of snapshots, then the lower index.  ``usual`` is the first location in
  that order.  ``candidates`` are the object's training locations in that order, minus the
  locations of the fresh glimpse, cut at 25.
* ``seen`` lists every object (static ones too) whose location is one of ``locs``.  An object that
  sits on another object (spoon on the bowl) is seen only if that object is itself in ``locs``.
* ``acts`` holds the coarse activity segments that started at or before ``t_q``, the running one
  cut at ``t_q``; idle time (``None``) is not listed.  ``act_now`` is ``"None"`` when idle.
* ``last_seen`` is the latest earlier visit that saw the target (the fresh glimpse never does).
  ``moved_since_last_seen`` is true only when there is such a sighting and the truth differs.
* ``qtype="balanced"``: queries come in pairs (2k, 2k+1) on the SAME object, which is uniform among
  the dynamic objects that are away from their usual place at some moment of the days in use and
  at it at some other moment.  Query 2k: (day, time) uniform over the moments when the object is
  AWAY; query 2k+1: uniform over the moments when it is AT its usual place.  The fresh glimpse
  holds neither the true nor the usual location, so the usual location is always a candidate.
* ``qtype="mixed"`` (training): i % 4 = 0, 1 is a ``balanced`` pair, 2 is ``any``, 3 is ``missing``,
  that is 50% balanced, 25% any, 25% missing.
* ``missing``: day and time are redrawn until some dynamic object is away from its usual place;
  the target is uniform among those objects.
* The number in ``qid`` is the query index; ``missing`` sets add 500000 and ``balanced`` sets
  1000000, so that a qid is unique across the test sets of a household.
* ``split="train"`` with ``part="fit"`` leaves out the validation days (the last 5 train days),
  ``part="val"`` uses only those.  ``queries_train.jsonl`` uses ``fit``, like the small models.
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time
import zlib

import numpy as np

from hb.data import homer_plus as hp

QUERY_VERSION = 2
VISIT_P = 0.3
P_GLIMPSE = (0.1, 0.25, 0.5)
MAX_VISITS = 3
MAX_CAND = 25
N_BINS = 36
BIN_MINUTES = 30.0
VAL_DAYS = 5
SPLIT_CODE = {"train": 0, "test": 1}
QTYPE_CODE = {"any": 0, "missing": 1, "mixed": 2, "balanced": 3}
TEST_SETS = ("balanced", "any", "missing")          # the fixed test sets, the main one first
MISSING_QID_OFFSET = 500000
BALANCED_QID_OFFSET = 1000000
QID_OFFSET = {"missing": MISSING_QID_OFFSET, "balanced": BALANCED_QID_OFFSET}
REJECTION_TRIES = 200
CACHE_SIZE = 64


class QueryError(RuntimeError):
    """No query of the requested kind exists for this home (callers may catch it and skip).

    Raised when the home has no dynamic object, or when a ``missing`` query is asked for but no
    dynamic object is ever away from its usual location on the given days.
    """


def part_days(n_days, part="all"):
    """Day indices of a part of the training split: 'fit' (no validation days), 'val', 'all'."""
    k = VAL_DAYS if n_days >= 2 * VAL_DAYS else (1 if n_days >= 2 else 0)
    if part == "all":
        return list(range(n_days))
    if part == "fit":
        return list(range(n_days - k))
    if part == "val":
        return list(range(n_days - k, n_days)) if k else list(range(n_days))
    raise ValueError("part must be all, fit or val, not %r" % (part,))


def limited_days(n_days, train_days):
    """(fit days, validation days) when only the first ``train_days`` training days may be used.

    The validation days are the last 2 of them (1 if there are only 2 days).
    """
    n = max(1, min(int(train_days), int(n_days)))
    k = 2 if n >= 3 else (1 if n == 2 else 0)
    return list(range(n - k)), (list(range(n - k, n)) if k else [0])


def binned_minutes(days, n_obj, n_loc, n_bins=N_BINS, bin_minutes=BIN_MINUTES, t0=hp.T_START):
    """minutes[O, bin, L]: time each object spent at each location in each time-of-day bin."""
    out = np.zeros(n_obj * n_bins * n_loc, dtype=np.float64)
    obj_base = np.arange(n_obj, dtype=np.int64)[None, :] * n_bins
    for day in days:
        times = day["times"]
        loc = day["loc"].astype(np.int64)
        w = np.stack([hp.interval_weights(times, t0 + b * bin_minutes, t0 + (b + 1) * bin_minutes)
                      for b in range(n_bins)], axis=1)                       # [T, bins]
        nz_t, nz_b = np.nonzero(w)
        idx = (obj_base + nz_b[:, None]) * n_loc + loc[nz_t]                 # [K, O]
        out += np.bincount(idx.ravel(), weights=np.repeat(w[nz_t, nz_b], n_obj), minlength=out.size)
    return out.reshape(n_obj, n_bins, n_loc)


class Household(object):
    """One processed home: day arrays, names and the training-frequency tables.

    ``Household(data_dir, name)`` reads ``<data_dir>/<name>/{meta.json, train.npz, test.npz}``.  It
    works for any home in the processed format (SPEC 1.1 / 6b), HOMER+ or imagined: only the meta
    keys of the spec are required.
    """

    def __init__(self, data_dir, name):
        self.name = name
        self.data_dir = data_dir
        self.dir = os.path.join(data_dir, name)
        self.meta = m = hp.load_meta(self.dir)
        self.objects = list(m["objects"])
        self.locations = list(m["locations"])
        self.acts = list(m["activities_coarse"])
        self.n_obj = len(self.objects)
        self.n_loc = len(self.locations)
        self.none_act = self.acts.index(hp.NONE_LABEL) if hp.NONE_LABEL in self.acts else -1
        self.dynamic = np.asarray(m["dynamic_objects"], dtype=np.int64).reshape(-1)
        self.usual = np.asarray(m["usual_location"], dtype=np.int64).reshape(-1)
        self.fingerprint = m.get("fingerprint", "")
        self.smoke = bool(m.get("smoke", False))
        self.code = zlib.crc32(str(name).encode("utf-8")) & 0x7FFFFFFF
        n_days = m.get("n_days") or {}
        self.days = {}
        for split in ("train", "test"):
            days = hp.load_days(self.dir, split, n_days.get(split))
            for day in days:
                day["segments"] = [(t0, t1, a) for (t0, t1, a, _, _) in
                                   hp.activity_segments(day["times"], day["act_coarse"]) if a != self.none_act]
                day["last_time"] = float(day["times"][-1])
            self.days[split] = days
        # training frequency (all training days), the basis of `usual` and of the candidate order
        self.minutes, self.count = hp.occupancy(self.days["train"], self.n_obj, self.n_loc)
        self.cand_order = [hp.location_order(self.minutes[o], self.count[o]).tolist() for o in range(self.n_obj)]
        self._state_cache = {}

    def day_list(self, split, part="all"):
        n = len(self.days[split])
        return part_days(n, part) if split == "train" else list(range(n))

    def away_minutes(self, split, d):
        """Per snapshot of day ``d``: minutes inside the query window during which that snapshot
        is the state AND some dynamic object is away from its usual location."""
        day = self.days[split][d]
        w = day.get("away_w")
        if w is None:
            if self.dynamic.size:
                away = (day["loc"][:, self.dynamic] != self.usual[self.dynamic][None, :]).any(axis=1)
            else:
                away = np.zeros(len(day["times"]), dtype=bool)
            w = day["away_w"] = hp.interval_weights(day["times"]) * away
        return w

    def state_minutes(self, split, days):
        """(away, home), both [len(days), O]: minutes inside the query window that each object
        spends away from / at its usual location on each of ``days`` (cached)."""
        key = (split, tuple(int(d) for d in days))
        got = self._state_cache.get(key)
        if got is None:
            away = np.zeros((len(key[1]), self.n_obj), dtype=np.float64)
            home = np.zeros_like(away)
            for j, d in enumerate(key[1]):
                day = self.days[split][d]
                w = hp.interval_weights(day["times"])
                is_away = (day["loc"] != self.usual[None, :]).astype(np.float64)        # [T, O]
                away[j] = w @ is_away
                home[j] = w @ (1.0 - is_away)
            if len(self._state_cache) >= 8:
                self._state_cache.clear()
            got = self._state_cache[key] = (away, home)
        return got


_CACHE = {}


def default_data_dir():
    root = os.environ.get("HB_DATA")
    if not root:
        raise ValueError("pass data=<processed dir> or set HB_DATA")
    return os.path.join(root, "processed", "homer_plus")


def get_household(data, name):
    """Cached Household (a few dozen per process; older ones are dropped)."""
    data = default_data_dir() if data is None else data
    key = (os.path.abspath(data), name)
    hh = _CACHE.get(key)
    if hh is None:
        if len(_CACHE) >= CACHE_SIZE:
            _CACHE.clear()
        hh = _CACHE[key] = Household(data, name)
    return hh


def _visit(t, fresh, mask, row):
    objs = np.flatnonzero(mask[row])
    return {"t": t, "fresh": fresh, "locs": np.flatnonzero(mask).tolist(),
            "seen": [[o, l] for o, l in zip(objs.tolist(), row[objs].tolist())]}


def _draw_away_time(hh, split, days, rng):
    """(day, t_q) with some dynamic object away from its usual place, or QueryError if there is none."""
    weights = [hh.away_minutes(split, d) for d in days]
    totals = np.asarray([w.sum() for w in weights], dtype=np.float64)
    if totals.sum() <= 0:
        raise QueryError("home %s: no dynamic object is ever away from its usual location on the %s days %s, "
                         "so there is no 'missing' query" % (hh.name, split, list(days)[:10]))
    dyn = hh.dynamic
    for _ in range(50):
        j = int(rng.choice(len(days), p=totals / totals.sum()))
        d = int(days[j])
        day = hh.days[split][d]
        w = weights[j]
        i = int(rng.choice(len(w), p=w / w.sum()))
        times = day["times"]
        lo = max(float(times[i]) if i > 0 else hp.T_START, hp.T_START)
        hi = min(float(times[i + 1]) if i + 1 < len(times) else hp.T_END, hp.T_END)
        t_q = round(float(rng.uniform(lo, hi)), 2)
        if t_q >= hp.T_END:
            t_q = hp.T_END - 0.01
        row = day["loc"][hp.state_index(times, t_q)]          # rounding may have left the interval
        if (row[dyn] != hh.usual[dyn]).any():
            return d, t_q
    raise QueryError("home %s: could not place a 'missing' query (objects are away only for instants)" % hh.name)


def _draw_balanced(hh, split, days, pair_rng, rng, want_away):
    """(day, t_q, target) of a ``balanced`` query: the object of the pair, at a moment when it is
    away from its usual location (``want_away``) or at it.  QueryError if no object is ever both."""
    away, home = hh.state_minutes(split, days)
    dyn = hh.dynamic
    ok = dyn[(away[:, dyn].sum(axis=0) > 0) & (home[:, dyn].sum(axis=0) > 0)]
    if ok.size == 0:
        raise QueryError("home %s: no dynamic object is both away from and at its usual location on the %s days %s, "
                         "so there is no 'balanced' query" % (hh.name, split, list(days)[:10]))
    target = int(ok[int(pair_rng.integers(ok.size))])
    usual = int(hh.usual[target])
    totals = (away if want_away else home)[:, target]
    for _ in range(50):
        j = int(rng.choice(len(days), p=totals / totals.sum()))
        d = int(days[j])
        day = hh.days[split][d]
        times = day["times"]
        w = hp.interval_weights(times) * ((day["loc"][:, target] != usual) == want_away)
        if w.sum() <= 0:
            continue
        i = int(rng.choice(len(w), p=w / w.sum()))
        lo = max(float(times[i]) if i > 0 else hp.T_START, hp.T_START)
        hi = min(float(times[i + 1]) if i + 1 < len(times) else hp.T_END, hp.T_END)
        t_q = round(float(rng.uniform(lo, hi)), 2)
        if t_q >= hp.T_END:
            t_q = hp.T_END - 0.01
        if (int(day["loc"][hp.state_index(times, t_q), target]) != usual) == want_away:   # rounding may leave the interval
            return d, t_q, target
    raise QueryError("home %s: could not place a 'balanced' query for %s" % (hh.name, hh.objects[target]))


def make_query(hh, split, qtype, i, seed, days=None):
    """Query number ``i`` of the set (seed, household, split, qtype); see the module docstring.

    Raises ``QueryError`` if the home cannot produce such a query.
    """
    if days is None:
        days = hh.day_list(split)
    q_type = qtype if qtype != "mixed" else ("balanced", "balanced", "any", "missing")[i % 4]
    rng = np.random.default_rng([int(seed), hh.code, SPLIT_CODE[split], QTYPE_CODE[qtype], int(i)])
    dyn = hh.dynamic
    if dyn.size == 0:
        raise QueryError("home %s has no dynamic object" % hh.name)
    if len(days) == 0:
        raise QueryError("home %s: no %s day to draw a query from" % (hh.name, split))
    usual_dyn = hh.usual[dyn]
    target = -1
    if q_type == "balanced":
        # the two queries of a pair share their object: it comes from a generator that depends on i // 2 only
        pair_rng = np.random.default_rng([int(seed), hh.code, SPLIT_CODE[split], QTYPE_CODE[qtype], int(i) // 2, 7919])
        d, t_q, target = _draw_balanced(hh, split, days, pair_rng, rng, i % 2 == 0)
        day = hh.days[split][d]
        k = hp.state_index(day["times"], t_q)
        row = day["loc"][k]
    for _ in range(0 if q_type == "balanced" else REJECTION_TRIES):
        d = int(days[int(rng.integers(len(days)))])
        day = hh.days[split][d]
        t_q = round(float(rng.uniform(hp.T_START, hp.T_END)), 2)
        if t_q >= hp.T_END:
            t_q = hp.T_END - 0.01
        k = hp.state_index(day["times"], t_q)
        row = day["loc"][k]
        if q_type == "missing":
            away = dyn[row[dyn] != usual_dyn]
            if away.size == 0:
                continue
            target = int(away[int(rng.integers(away.size))])
        else:
            target = int(dyn[int(rng.integers(dyn.size))])
        break
    if target < 0:
        # objects are rarely away in this home: draw the time directly from the moments when one is
        d, t_q = _draw_away_time(hh, split, days, rng)
        day = hh.days[split][d]
        k = hp.state_index(day["times"], t_q)
        row = day["loc"][k]
        away = dyn[row[dyn] != usual_dyn]
        target = int(away[int(rng.integers(away.size))])
    truth = int(row[target])
    usual = int(hh.usual[target])
    p = P_GLIMPSE[int(rng.integers(len(P_GLIMPSE)))]

    # earlier visits
    n_vis = int(rng.integers(0, MAX_VISITS + 1))
    if t_q - hp.T_START < 0.02:
        n_vis = 0
    vts = []
    for _ in range(n_vis):
        t = round(float(rng.uniform(hp.T_START, t_q)), 2)
        if t >= t_q:
            t = round(t_q - 0.01, 2)
        vts.append(t)
    vts.sort()
    visits = []
    last_seen = None
    for t in vts:
        mask = rng.random(hh.n_loc) < VISIT_P
        r = day["loc"][hp.state_index(day["times"], t)]
        visits.append(_visit(t, False, mask, r))
        if mask[r[target]]:
            last_seen = {"t": t, "loc": int(r[target])}

    # fresh glimpse: never the target's true location; `missing` forces the usual location in
    mask = rng.random(hh.n_loc) < p
    mask[truth] = False
    if q_type == "missing":
        mask[usual] = True
    elif q_type == "balanced":
        mask[usual] = False     # the robot has not looked at the usual place: it cannot know whether it is empty
    visits.append(_visit(t_q, True, mask, row))

    cands = [l for l in hh.cand_order[target] if not mask[l]][:MAX_CAND]

    acts = []
    for (t0, t1, a) in day["segments"]:
        if t0 > t_q:
            break
        end = t1 if t1 < day["last_time"] else float("inf")   # the last label holds after the last snapshot
        acts.append({"t0": round(t0, 2), "t1": round(min(end, t_q), 2), "name": hh.acts[a]})

    number = i + QID_OFFSET.get(qtype, 0)
    return {
        "qid": "%s-%s-%03d-%06d" % (hh.name, split, d, number),
        "household": hh.name, "split": split, "day": d, "t_q": t_q,
        "qtype": q_type, "p_glimpse": p,
        "target": target, "target_name": hh.objects[target],
        "truth": truth, "truth_name": hh.locations[truth],
        "usual": usual, "usual_name": hh.locations[usual],
        "candidates": cands,
        "truth_in_candidates": truth in cands,
        "visits": visits,
        "acts": acts,
        "act_now": hh.acts[int(day["act_coarse"][k])],
        "last_seen": last_seen,
        "flags": {"moved_from_usual": truth != usual,
                  "moved_since_last_seen": bool(last_seen is not None and last_seen["loc"] != truth)},
    }


def iter_queries(household, split, qtype, n, seed, data=None, days=None, part="all", start=0):
    """Yield queries ``start .. start+n-1`` of a set, deterministically.

    household: "A" (then ``data`` is the processed directory, default $HB_DATA/processed/homer_plus)
    or a ``Household``.  qtype: "balanced", "any", "missing" or "mixed".  days: explicit day indices; otherwise
    ``part`` ("all", "fit", "val") selects them for the training split.
    """
    if split not in SPLIT_CODE or qtype not in QTYPE_CODE:
        raise ValueError("bad split %r or qtype %r" % (split, qtype))
    hh = household if isinstance(household, Household) else get_household(data, household)
    if days is None:
        days = hh.day_list(split, part)
    days = [int(d) for d in days]
    for i in range(int(start), int(start) + int(n)):
        yield make_query(hh, split, qtype, i, seed, days)


def load_queries(path):
    """Read a JSONL query file."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _dump_chunk(task):
    data, name, split, qtype, seed, days, start, n = task
    hh = get_household(data, name)
    lines = []
    tally = {"balanced": [0, 0], "any": [0, 0], "missing": [0, 0]}
    for q in iter_queries(hh, split, qtype, n, seed, days=days, start=start):
        lines.append(json.dumps(q, separators=(",", ":")))
        t = tally[q["qtype"]]
        t[0] += 1
        t[1] += int(q["truth_in_candidates"])
    return "\n".join(lines) + "\n", tally


def query_signature(hh, split, qtype, n, seed, days):
    return {"household": hh.name, "split": split, "qtype": qtype, "n": int(n), "seed": int(seed),
            "days": [int(d) for d in days], "fingerprint": hh.fingerprint, "query_version": QUERY_VERSION}


def read_sidecar(path):
    try:
        with open(path + ".meta.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def dump_queries(out, household, split, qtype, n, seed, data=None, days=None, part="all", workers=1, chunk=2000,
                 log=print):
    """Write a query set as JSONL (atomically) plus ``<out>.meta.json`` describing it."""
    hh = household if isinstance(household, Household) else get_household(data, household)
    if days is None:
        days = hh.day_list(split, part)
    days = [int(d) for d in days]
    t0 = time.time()
    tasks = [(hh.data_dir, hh.name, split, qtype, int(seed), days, s, min(chunk, n - s)) for s in range(0, n, chunk)]
    workers = max(1, min(int(workers) if workers and workers > 0 else hp.default_workers(), len(tasks)))
    tally = {"balanced": [0, 0], "any": [0, 0], "missing": [0, 0]}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = "%s.tmp.%d" % (out, os.getpid())
    try:
        os.remove(out + ".meta.json")       # the sidecar is written last and marks the file as complete
    except OSError:
        pass
    with open(tmp, "w", encoding="utf-8") as f:
        if workers <= 1:
            results = map(_dump_chunk, tasks)
            for text, t in results:
                f.write(text)
                for k in tally:
                    tally[k][0] += t[k][0]
                    tally[k][1] += t[k][1]
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                for text, t in ex.map(_dump_chunk, tasks):
                    f.write(text)
                    for k in tally:
                        tally[k][0] += t[k][0]
                        tally[k][1] += t[k][1]
    os.replace(tmp, out)
    info = query_signature(hh, split, qtype, n, seed, days)
    info.update({
        "file": os.path.basename(out),
        "data_smoke": hh.smoke,
        "n_by_qtype": dict((k, v[0]) for k, v in tally.items()),
        "coverage": dict((k, (v[1] / v[0] if v[0] else None)) for k, v in tally.items()),
        "bytes": os.path.getsize(out),
        "seconds": round(time.time() - t0, 2),
    })
    hp.atomic_write_json(out + ".meta.json", info)
    log("[queries] wrote %s: %d queries (%s) in %.1fs, %.1f MB, coverage %s" % (
        out, n, info["n_by_qtype"], info["seconds"], info["bytes"] / 1e6,
        dict((k, None if v is None else round(v, 4)) for k, v in info["coverage"].items())))
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="Dump a query set as JSONL (SPEC 2)")
    ap.add_argument("--data", required=True, help="processed directory (contains A/, B/, C/)")
    ap.add_argument("--household", required=True)
    ap.add_argument("--split", required=True, choices=sorted(SPLIT_CODE))
    ap.add_argument("--qtype", required=True, choices=sorted(QTYPE_CODE))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default=None, choices=["all", "fit", "val"],
                    help="training days to use (default: fit = without the validation days)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="keep an existing output whatever its size")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    hh = get_household(args.data, args.household)
    part = args.part or ("fit" if args.split == "train" else "all")
    days = hh.day_list(args.split, part)
    want = query_signature(hh, args.split, args.qtype, args.n, args.seed, days)
    have = read_sidecar(args.out)
    if not args.force and have is not None and os.path.isfile(args.out):
        same = all(have.get(k) == v for k, v in want.items())
        if same or (args.smoke and have.get("fingerprint") == hh.fingerprint
                    and have.get("query_version") == QUERY_VERSION):
            print("[queries] %s exists (%d queries), skipping" % (args.out, have.get("n", -1)))
            return 0
        print("[queries] %s exists but was built differently, rebuilding" % args.out)
    if hh.smoke and not args.smoke:
        print("[queries] WARNING: %s holds SMOKE data; run job0_prepare.sh without --smoke first" % hh.dir)
    dump_queries(args.out, hh, args.split, args.qtype, args.n, args.seed, days=days, workers=args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
