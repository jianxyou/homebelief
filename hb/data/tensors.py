"""Pre-tensorised query sets for the small models (SPEC 6b).

    python -m hb.data.tensors --data <processed dir> --household A \
        [--n-train 400000] [--n-val 20000] [--seed 0] [--workers N] [--smoke] [--force]

Writes ``tensors_{train,val,test_balanced,test_any,test_missing}.npz`` into the household directory.

* train: ``n_train`` mixed (50% balanced, 25% any, 25% missing) queries from the training days without the validation days;
* val:   ``n_val`` mixed queries from the validation days (the last 5 train days);
* test_any / test_missing: exactly the queries of ``queries_test_{any,missing}.jsonl``, in file
  order, with their qids.

One set serves every condition: a condition only decides which token blocks the model reads
(``hb.models.transformer.make_batch``).  Arrays (N queries, padded with -1 for ids, 0 otherwise):

    target, truth, usual, day, tq, p_code (index into queries.P_GLIMPSE), qtype (0 any, 1 missing, 2 balanced),
    act_now, n_cand, label (index of the truth in cand, -1 if not covered), cand [N, 25],
    moved_from_usual, moved_since_last_seen, last_seen_loc (-1 if never seen today), last_seen_t,
    n_vis, vis_t [N, 4], vis_fresh [N, 4]          the visits, earlier ones first, fresh glimpse last
    lt_loc, lt_vis, lt_seen [N, S_loc]             one entry per looked-at location: location, visit
                                                   slot, 1 if the TARGET was seen there
    st_obj, st_loc, st_vis [N, S_obj]              one entry per sighting of ANOTHER object
    at_act, at_t0, at_t1 [N, S_act]                oracle activity segments up to tq
    qid [N]                                        test sets only
    config                                         JSON string: how the file was built
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time

import numpy as np

from hb.data import homer_plus as hp
from hb.data import queries as Q

TENSOR_VERSION = 2
QTYPE_INDEX = {"any": 0, "missing": 1, "balanced": 2}
SLOTS = Q.MAX_VISITS + 1
PAD_MINUS_ONE = ("lt_loc", "st_obj", "st_loc", "at_act", "cand")
VARIABLE = {"lt": ("lt_loc", "lt_vis", "lt_seen"), "st": ("st_obj", "st_loc", "st_vis"), "at": ("at_act", "at_t0", "at_t1")}
DTYPES = {
    "target": np.int16, "truth": np.int16, "usual": np.int16, "day": np.int16, "tq": np.float32,
    "p_code": np.int8, "qtype": np.int8, "act_now": np.int16, "n_cand": np.int16, "label": np.int16,
    "cand": np.int16, "moved_from_usual": np.int8, "moved_since_last_seen": np.int8,
    "last_seen_loc": np.int16, "last_seen_t": np.float32, "n_vis": np.int8,
    "vis_t": np.float32, "vis_fresh": np.int8,
    "lt_loc": np.int16, "lt_vis": np.int8, "lt_seen": np.int8,
    "st_obj": np.int16, "st_loc": np.int16, "st_vis": np.int8,
    "at_act": np.int16, "at_t0": np.float32, "at_t1": np.float32,
}


def _pad(rows, width, dtype, fill):
    out = np.full((len(rows), width), fill, dtype=dtype)
    for i, r in enumerate(rows):
        if r:
            out[i, :len(r)] = r
    return out


def tensorise(queries, acts, with_qid=False):
    """Arrays for a list of query dicts.  ``acts``: the household's coarse activity names."""
    n = len(queries)
    act_index = dict((name, i) for i, name in enumerate(acts))
    p_index = dict((p, i) for i, p in enumerate(Q.P_GLIMPSE))
    out = {}
    for k in ("target", "truth", "usual", "day", "tq", "p_code", "qtype", "act_now", "n_cand", "label",
              "moved_from_usual", "moved_since_last_seen", "last_seen_loc", "last_seen_t", "n_vis"):
        out[k] = np.zeros(n, dtype=DTYPES[k])
    out["cand"] = np.full((n, Q.MAX_CAND), -1, dtype=np.int16)
    out["vis_t"] = np.zeros((n, SLOTS), dtype=np.float32)
    out["vis_fresh"] = np.zeros((n, SLOTS), dtype=np.int8)
    rows = dict((k, []) for ks in VARIABLE.values() for k in ks)
    for i, q in enumerate(queries):
        target = q["target"]
        cands = q["candidates"]
        if len(cands) > Q.MAX_CAND or len(q["visits"]) > SLOTS:
            raise ValueError("query %s has too many candidates or visits" % q.get("qid"))
        out["target"][i] = target
        out["truth"][i] = q["truth"]
        out["usual"][i] = q["usual"]
        out["day"][i] = q["day"]
        out["tq"][i] = q["t_q"]
        out["p_code"][i] = p_index[q["p_glimpse"]]
        out["qtype"][i] = QTYPE_INDEX.get(q["qtype"], 0)
        out["act_now"][i] = act_index[q["act_now"]]
        out["n_cand"][i] = len(cands)
        out["cand"][i, :len(cands)] = cands
        out["label"][i] = cands.index(q["truth"]) if q["truth"] in cands else -1
        out["moved_from_usual"][i] = q["flags"]["moved_from_usual"]
        out["moved_since_last_seen"][i] = q["flags"]["moved_since_last_seen"]
        ls = q["last_seen"]
        out["last_seen_loc"][i] = ls["loc"] if ls else -1
        out["last_seen_t"][i] = ls["t"] if ls else -1.0
        out["n_vis"][i] = len(q["visits"])
        ll, lv, lsn, so, sl, sv = [], [], [], [], [], []
        for vi, v in enumerate(q["visits"]):
            out["vis_t"][i, vi] = v["t"]
            out["vis_fresh"][i, vi] = 1 if v["fresh"] else 0
            target_at = -1
            for o, l in v["seen"]:
                if o == target:
                    target_at = l
                else:
                    so.append(o)
                    sl.append(l)
                    sv.append(vi)
            for l in v["locs"]:
                ll.append(l)
                lv.append(vi)
                lsn.append(1 if l == target_at else 0)
        rows["lt_loc"].append(ll)
        rows["lt_vis"].append(lv)
        rows["lt_seen"].append(lsn)
        rows["st_obj"].append(so)
        rows["st_loc"].append(sl)
        rows["st_vis"].append(sv)
        rows["at_act"].append([act_index[a["name"]] for a in q["acts"]])
        rows["at_t0"].append([a["t0"] for a in q["acts"]])
        rows["at_t1"].append([a["t1"] for a in q["acts"]])
    for group in VARIABLE.values():
        width = max([len(r) for r in rows[group[0]]] + [1])
        for k in group:
            out[k] = _pad(rows[k], width, DTYPES[k], -1 if k in PAD_MINUS_ONE else 0)
    if with_qid:
        out["qid"] = np.asarray([q["qid"] for q in queries])
    return out


def concat(parts):
    """Concatenate tensorised chunks, padding the variable-width blocks to a common width."""
    out = {}
    for k in parts[0]:
        arrs = [p[k] for p in parts]
        if arrs[0].ndim == 2 and k not in ("cand", "vis_t", "vis_fresh"):
            width = max(a.shape[1] for a in arrs)
            fill = -1 if k in PAD_MINUS_ONE else 0
            arrs = [a if a.shape[1] == width else
                    np.concatenate([a, np.full((a.shape[0], width - a.shape[1]), fill, dtype=a.dtype)], axis=1)
                    for a in arrs]
        out[k] = np.concatenate(arrs, axis=0)
    return out


def take(arrays, idx):
    """Rows ``idx`` of every per-query array (``config`` is left alone)."""
    return dict((k, (v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 else v)) for k, v in arrays.items())


def token_counts(arrays):
    """Per query: number of location, sighting and activity tokens."""
    return ((arrays["lt_loc"] >= 0).sum(axis=1), (arrays["st_obj"] >= 0).sum(axis=1), (arrays["at_act"] >= 0).sum(axis=1))


def _chunk(task):
    data, name, split, qtype, seed, days, start, n = task
    hh = Q.get_household(data, name)
    qs = list(Q.iter_queries(hh, split, qtype, n, seed, days=days, start=start))
    return tensorise(qs, hh.acts)


def build_generated(hh, split, qtype, n, seed, days, workers=1, chunk=5000):
    tasks = [(hh.data_dir, hh.name, split, qtype, int(seed), [int(d) for d in days], s, min(chunk, n - s))
             for s in range(0, n, chunk)]
    workers = max(1, min(int(workers) if workers and workers > 0 else hp.default_workers(), len(tasks)))
    if workers <= 1:
        parts = [_chunk(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_chunk, tasks))
    return concat(parts)


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_from_jsonl(path, hh, chunk=5000):
    parts, buf = [], []
    for q in Q.load_queries(path):
        if q["household"] != hh.name:
            raise ValueError("%s holds queries of household %s, not %s" % (path, q["household"], hh.name))
        buf.append(q)
        if len(buf) >= chunk:
            parts.append(tensorise(buf, hh.acts, with_qid=True))
            buf = []
    if buf:
        parts.append(tensorise(buf, hh.acts, with_qid=True))
    if not parts:
        raise ValueError("no query in %s" % path)
    return concat(parts)


def load_tensors(path):
    """(dict of arrays, config dict) of a tensors_*.npz file."""
    with np.load(path) as z:
        arrays = dict((k, z[k]) for k in z.files if k != "config")
        config = json.loads(str(z["config"])) if "config" in z.files else {}
    return arrays, config


def read_config(path):
    try:
        with np.load(path) as z:
            return json.loads(str(z["config"]))
    except Exception:
        return None


def _save(path, arrays, config, log):
    t0 = time.time()
    n_lt, n_st, n_at = token_counts(arrays)
    total = 1 + n_lt + n_st + n_at
    config = dict(config)
    config.update({
        "n": int(len(arrays["target"])),
        "max_tokens": {"loc": int(n_lt.max()), "sighting": int(n_st.max()), "activity": int(n_at.max()),
                       "total": int(total.max()), "total_self": int((1 + n_lt).max())},
        "mean_tokens": {"loc": float(n_lt.mean()), "sighting": float(n_st.mean()), "activity": float(n_at.mean()),
                        "total": float(total.mean())},
        "coverage": float((arrays["label"] >= 0).mean()),
        "mean_candidates": float(arrays["n_cand"].mean()),
        "frac_single_candidate": float((arrays["n_cand"] == 1).mean()),
    })
    arrays = dict(arrays)
    arrays["config"] = np.asarray(json.dumps(config))
    hp.atomic_savez(path, arrays)
    size = os.path.getsize(path)
    raw = sum(v.nbytes for v in arrays.values())
    log("[tensors] wrote %s: %d queries | tokens max %s mean %.1f | %.2f MB on disk (%.1f MB per 100k queries; "
        "%.1f MB in memory per 100k) | coverage %.4f | candidates mean %.2f, single %.3f | save %.1fs" % (
            path, config["n"], config["max_tokens"], config["mean_tokens"]["total"], size / 1e6,
            size / 1e6 * 1e5 / config["n"], raw / 1e6 * 1e5 / config["n"], config["coverage"],
            config["mean_candidates"], config["frac_single_candidate"], time.time() - t0))
    return config


def _usable(path, want, smoke, fingerprint):
    have = read_config(path)
    if have is None:
        return False
    if all(have.get(k) == v for k, v in want.items()):
        return True
    return bool(smoke and have.get("fingerprint") == fingerprint
                and all(have.get(k) == want.get(k) for k in ("tensor_version", "query_version")))


def build_all(data, household, n_train=400000, n_val=20000, seed=0, workers=0, smoke=False, force=False, log=print):
    hh = Q.get_household(data, household)
    base = {"household": hh.name, "fingerprint": hh.fingerprint, "tensor_version": TENSOR_VERSION,
            "query_version": Q.QUERY_VERSION}
    extra = {"data_smoke": hh.smoke, "n_obj": hh.n_obj, "n_loc": hh.n_loc, "n_act": len(hh.acts)}
    if hh.smoke and not smoke:
        log("[tensors] WARNING: %s holds SMOKE data; run job0_prepare.sh without --smoke first" % hh.dir)
    ok = True
    plans = [
        ("train", "train", "mixed", n_train, seed, hh.day_list("train", "fit")),
        ("val", "train", "mixed", n_val, seed + 1, hh.day_list("train", "val")),
    ]
    for kind, split, qtype, n, s, days in plans:
        path = os.path.join(hh.dir, "tensors_%s.npz" % kind)
        want = dict(base, kind=kind, split=split, qtype=qtype, n_requested=int(n), seed=int(s), days=[int(d) for d in days])
        if not force and _usable(path, want, smoke, hh.fingerprint):
            log("[tensors] %s exists, skipping" % path)
            continue
        t0 = time.time()
        arrays = build_generated(hh, split, qtype, n, s, days, workers)
        cfg = dict(want, **extra)
        cfg["build_seconds"] = round(time.time() - t0, 2)
        _save(path, arrays, cfg, log)
    for qtype in Q.TEST_SETS:
        src = os.path.join(hh.dir, "queries_test_%s.jsonl" % qtype)
        path = os.path.join(hh.dir, "tensors_test_%s.npz" % qtype)
        if not os.path.isfile(src):
            log("[tensors] ERROR: %s is missing (dump the test sets first)" % src)
            ok = False
            continue
        want = dict(base, kind="test_" + qtype, split="test", qtype=qtype, jsonl_sha1=file_sha1(src))
        if not force and _usable(path, want, smoke, hh.fingerprint):
            log("[tensors] %s exists, skipping" % path)
            continue
        t0 = time.time()
        arrays = build_from_jsonl(src, hh)
        cfg = dict(want, **extra)
        cfg["source"] = os.path.basename(src)
        cfg["build_seconds"] = round(time.time() - t0, 2)
        _save(path, arrays, cfg, log)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build pre-tensorised query sets (SPEC 6b)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--household", required=True)
    ap.add_argument("--n-train", type=int, default=400000)
    ap.add_argument("--n-val", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="keep existing files whatever their size")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    ok = build_all(args.data, args.household, args.n_train, args.n_val, args.seed, args.workers, args.smoke, args.force)
    print("[tensors] household %s done in %.1fs" % (args.household, time.time() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
