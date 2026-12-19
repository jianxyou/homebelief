"""Count baselines, scored on the candidate list like every other method (SPEC 3).

    python -m hb.baselines --data <processed dir> --household A --out <runs dir> \
        [--train-days N] [--preds <dir>] [--smoke]

* ``ObjFreq``:  p(location) proportional to the time the target spent there in the training days.
* ``TimeFreq``: the same inside the 30-minute time-of-day bin of the query, backing off to
  ``ObjFreq``: p proportional to minutes_in_bin + kappa * p_ObjFreq.
* ``LastSeen``: the target's latest sighting today, else its usual location.  When that location is
  not a candidate (it is in the fresh glimpse) the ranking falls back to ``ObjFreq``.  For NLL the
  sighting gets weight lambda and ``ObjFreq`` the rest.

* ``TimeFreq-other`` (not with --train-days): ``TimeFreq`` with tables built from the OTHER homes of
  the data directory, objects and locations matched by class name.  Its kappa is fitted on this
  home's validation queries: one number tuned on the tested home, which favours the baseline.

``kappa`` and ``lambda`` are the only free numbers; they are fitted on validation queries with
count tables that leave the validation days out, then the tables are rebuilt from all the training
days in use.  Every candidate gets one pseudo-minute so that no probability is zero.

``--train-days N`` (data-efficiency curve): the count tables use only the first N training days;
kappa and lambda are fitted on the last 2 of those days.  The candidate lists of the fixed test
sets are not rebuilt: they still come from all training days.

Output: ``<out>/baselines_<H>[_dN].json`` (metrics on every subset, with intervals) and
``<preds>/baselines_<H>[_dN].npz`` (per-query probabilities over the candidates, float16, plus the
rank of the truth and the qids).  ``<preds>`` defaults to the ``preds`` directory next to ``<out>``.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from hb import metrics as M
from hb.data import homer_plus as hp
from hb.data import queries as Q
from hb.data import tensors as T

NAMES = ("LastSeen", "ObjFreq", "TimeFreq")
# per-query facts copied into every predictions file, so that it can be analysed on its own
PRED_EXTRA = ("target", "truth", "n_cand", "p_code", "moved_since_last_seen", "moved_from_usual", "last_seen_loc", "act_now")
DELTA = 1.0
KAPPAS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
LAMBDAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995)
DEFAULT_KAPPA, DEFAULT_LAMBDA = 30.0, 0.9


class Tables(object):
    """Training-frequency tables of one household."""

    def __init__(self, days, n_obj, n_loc):
        self.binned = Q.binned_minutes(days, n_obj, n_loc)      # [O, bins, L]
        self.minutes = self.binned.sum(axis=1)                  # [O, L]


OTHER = "TimeFreq-other"


class OtherHomeTables(object):
    """Count tables for a home built ONLY from other homes (the ``TimeFreq-other`` baseline): an
    object's table is the sum of the tables of the objects of the same class in the other homes,
    with the locations matched by class name."""

    def __init__(self, hh, others):
        self.binned = np.zeros((hh.n_obj, Q.N_BINS, hh.n_loc), dtype=np.float64)
        obj_cls, loc_cls = np.asarray(hh.meta["object_classes"]), np.asarray(hh.meta["location_classes"])
        for o in others:
            same_obj = (obj_cls[:, None] == np.asarray(o.meta["object_classes"])[None, :]).astype(np.float64)
            same_loc = (loc_cls[:, None] == np.asarray(o.meta["location_classes"])[None, :]).astype(np.float64)
            self.binned += np.einsum("ho,obl,kl->hbk", same_obj,
                                     Q.binned_minutes(o.days["train"], o.n_obj, o.n_loc), same_loc)
        self.minutes = self.binned.sum(axis=1)


def _other_homes(data, household):
    """The other processed homes next to ``household`` (none if the directory holds many homes)."""
    names = [h for h in sorted(os.listdir(data))
             if h != household and os.path.isfile(os.path.join(data, h, "meta.json"))]
    return names if len(names) <= 8 else []


def _at_candidates(rows, cand):
    """rows [N, L] -> values at the candidate locations [N, C], 0 at padding."""
    return np.take_along_axis(rows, np.maximum(cand, 0).astype(np.int64), axis=1) * (cand >= 0)


def _normalise(v, mask):
    v = np.where(mask, v, 0.0)
    s = v.sum(axis=1, keepdims=True)
    return np.where(s > 0, v / np.maximum(s, 1e-300), 0.0)


def obj_freq(tables, arrays):
    cand = arrays["cand"]
    mask = cand >= 0
    v = _at_candidates(tables.minutes[arrays["target"].astype(np.int64)], cand) + DELTA
    return _normalise(v, mask)


def time_freq(tables, arrays, kappa):
    cand = arrays["cand"]
    mask = cand >= 0
    b = np.clip(np.floor((arrays["tq"].astype(np.float64) - hp.T_START) / Q.BIN_MINUTES), 0, Q.N_BINS - 1).astype(np.int64)
    rows = tables.binned[arrays["target"].astype(np.int64), b]              # [N, L]
    v = _at_candidates(rows, cand) + kappa * obj_freq(tables, arrays)
    return _normalise(v, mask)


def last_seen(tables, arrays, lam):
    """(probabilities, ranking scores).  The sighted location is ranked first whatever lambda is."""
    cand = arrays["cand"]
    base = obj_freq(tables, arrays)
    hit = (cand == arrays["last_seen_loc"][:, None]) & (arrays["last_seen_loc"][:, None] >= 0)   # [N, C]
    has = hit.any(axis=1, keepdims=True)
    probs = np.where(has, (1.0 - lam) * base + lam * hit, base)
    return probs, probs + 10.0 * hit


def _mean_nll(probs, label):
    nll = M.nll_of_truth(probs, label)
    nll = nll[np.isfinite(nll)]
    return float(nll.mean()) if nll.size else float("inf")


def fit_parameters(tables_fit, val):
    """kappa for TimeFreq and lambda for LastSeen, by validation NLL."""
    label = val["label"]
    if int((label >= 0).sum()) < 50:
        return DEFAULT_KAPPA, DEFAULT_LAMBDA
    kappa = min(KAPPAS, key=lambda k: _mean_nll(time_freq(tables_fit, val, k), label))
    cand_hit = ((val["cand"] == val["last_seen_loc"][:, None]) & (val["last_seen_loc"][:, None] >= 0)).any(axis=1)
    sub = np.flatnonzero(cand_hit & (label >= 0))
    if sub.size >= 20:
        sv = T.take(val, sub)
        lam = min(LAMBDAS, key=lambda l: _mean_nll(last_seen(tables_fit, sv, l)[0], sv["label"]))
    else:
        lam = DEFAULT_LAMBDA
    return float(kappa), float(lam)


def predict(name, tables, arrays, kappa, lam):
    """(probabilities [N, C], ranking scores [N, C]) of one baseline."""
    if name == "ObjFreq":
        p = obj_freq(tables, arrays)
        return p, p
    if name == "TimeFreq":
        p = time_freq(tables, arrays, kappa)
        return p, p
    if name == "LastSeen":
        return last_seen(tables, arrays, lam)
    raise ValueError(name)


def tag(household, train_days=None):
    return "baselines_%s%s" % (household, "_d%d" % train_days if train_days else "")


def default_preds_dir(out_dir):
    return os.path.join(os.path.dirname(os.path.abspath(out_dir)), "preds")


def _test_ids(hh):
    return dict((q, (T.read_config(os.path.join(hh.dir, "tensors_test_%s.npz" % q)) or {}).get("jsonl_sha1"))
                for q in Q.TEST_SETS)


def run_baselines(data, household, out_dir, n_boot=1000, smoke=False, max_test=None, train_days=None,
                  preds_dir=None, log=print):
    """Compute the three baselines for one household and write the JSON and the predictions."""
    t0 = time.time()
    hh = Q.get_household(data, household)
    n_train = len(hh.days["train"])
    if train_days:
        fit_idx, val_idx = Q.limited_days(n_train, train_days)
        use_idx = list(range(min(int(train_days), n_train)))
        train, _ = T.load_tensors(os.path.join(hh.dir, "tensors_train.npz"))
        val = T.take(train, np.flatnonzero(np.isin(train["day"], val_idx)))
        val_note = "queries of tensors_train.npz on days %s" % val_idx
    else:
        fit_idx = Q.part_days(n_train, "fit")
        use_idx = list(range(n_train))
        val, _ = T.load_tensors(os.path.join(hh.dir, "tensors_val.npz"))
        val_note = "tensors_val.npz"
    tables_fit = Tables([hh.days["train"][d] for d in fit_idx], hh.n_obj, hh.n_loc)
    tables_all = Tables([hh.days["train"][d] for d in use_idx], hh.n_obj, hh.n_loc)
    kappa, lam = fit_parameters(tables_fit, val)
    other, kappa_other, other_names = None, None, []
    if not train_days:
        try:    # TimeFreq-other: what the clock is worth in a home that was never observed
            other_names = _other_homes(data, household)
            if other_names:
                other = OtherHomeTables(hh, [Q.get_household(data, h) for h in other_names])
                kappa_other = fit_parameters(other, val)[0]
        except Exception as e:
            log("[baselines] TimeFreq-other skipped: %r" % (e,))
            other = None
    methods = list(NAMES) + ([OTHER] if other is not None else [])
    result = {
        "kind": "baselines", "name": tag(household, train_days), "household": household,
        "train_days": int(train_days) if train_days else None, "n_table_days": len(use_idx),
        "smoke": bool(smoke), "data_smoke": hh.smoke, "fingerprint": hh.fingerprint, "test_sha1": _test_ids(hh),
        "params": {"kappa_minutes": kappa, "lambda_last_seen": lam, "delta_minutes": DELTA,
                   "fitted_on": "%s (%d queries), tables from days %d..%d" % (
                       val_note, len(val["target"]), fit_idx[0] if fit_idx else 0, fit_idx[-1] if fit_idx else 0)},
        "metrics": dict((name, {}) for name in methods), "n": {}, "test_config": {},
        "other_homes": other_names if other is not None else [], "kappa_other_minutes": kappa_other,
    }
    preds = {}
    for qtype in Q.TEST_SETS:
        arrays, cfg = T.load_tensors(os.path.join(hh.dir, "tensors_test_%s.npz" % qtype))
        if max_test and len(arrays["target"]) > max_test:
            arrays = T.take(arrays, np.arange(max_test))
        mask = arrays["cand"] >= 0
        result["n"][qtype] = int(len(arrays["target"]))
        result["test_config"][qtype] = dict((k, cfg.get(k)) for k in ("n", "jsonl_sha1", "coverage", "mean_candidates",
                                                                    "frac_single_candidate", "data_smoke"))
        for name in methods:
            if name == OTHER:
                probs = scores = time_freq(other, arrays, kappa_other)
            else:
                probs, scores = predict(name, tables_all, arrays, kappa, lam)
            rank = M.rank_of_truth(scores, mask, arrays["label"])
            nll = M.nll_of_truth(probs, arrays["label"])
            result["metrics"][name][qtype] = M.all_subsets(rank, nll, arrays, hh.none_act, n_boot, seed=0)
            away = M.add_auc_away(result["metrics"][name][qtype], probs, arrays, hh.none_act)
            preds["%s_%s_p_usual" % (name, qtype)] = (1.0 - away).astype(np.float16)
            preds["%s_%s_probs" % (name, qtype)] = probs.astype(np.float16)
            preds["%s_%s_rank" % (name, qtype)] = rank.astype(np.int8)
        preds["%s_label" % qtype] = arrays["label"].astype(np.int8)
        for key in PRED_EXTRA:
            preds["%s_%s" % (qtype, key)] = arrays[key]
        if "qid" in arrays:
            preds["%s_qid" % qtype] = arrays["qid"]
    result["seconds"] = round(time.time() - t0, 2)
    preds_dir = preds_dir or default_preds_dir(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)
    hp.atomic_savez(os.path.join(preds_dir, result["name"] + ".npz"), preds)
    hp.atomic_write_json(os.path.join(out_dir, result["name"] + ".json"), result)
    log("[baselines] %s: kappa %.1f lambda %.3f, %d table days, written to %s in %.1fs" % (
        result["name"], kappa, lam, len(use_idx), out_dir, result["seconds"]))
    return result


def ensure_baselines(data, household, out_dir, n_boot=1000, smoke=False, max_test=None, train_days=None,
                     preds_dir=None, log=print):
    """Compute the baselines of a household unless a matching result is already there."""
    path = os.path.join(out_dir, tag(household, train_days) + ".json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            old = json.load(f)
        hh = Q.get_household(data, household)
        if (old.get("fingerprint") == hh.fingerprint and old.get("test_sha1") == _test_ids(hh)
                and (smoke or not old.get("smoke"))):
            return old
    except (OSError, ValueError):
        pass
    return run_baselines(data, household, out_dir, n_boot, smoke, max_test, train_days, preds_dir, log)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Count baselines (SPEC 3)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--household", required=True)
    ap.add_argument("--out", required=True, help="runs directory")
    ap.add_argument("--preds", default=None, help="directory for per-query predictions (default: <out>/../preds)")
    ap.add_argument("--train-days", type=int, default=0, help="count tables from the first N training days only")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-hours", type=float, default=0.0, help="accepted for symmetry with the other jobs; unused")
    args = ap.parse_args(argv)
    fn = run_baselines if args.force else ensure_baselines
    res = fn(args.data, args.household, args.out, 100 if args.smoke else args.n_boot, args.smoke,
             300 if args.smoke else None, args.train_days or None, args.preds)
    for name in NAMES:
        for qtype in Q.TEST_SETS:
            m = res["metrics"][name][qtype]["all"]
            print("  %-9s %-8s n=%d coverage %.4f" % (name, qtype, m["n"], m["coverage"] if m["coverage"] is not None else float("nan")))
    try:
        from hb import make_table
        make_table.build(args.out)
    except Exception as e:  # the table is a convenience, never a reason to fail
        print("[baselines] table not rebuilt: %r" % (e,))
    return 0


if __name__ == "__main__":
    sys.exit(main())
