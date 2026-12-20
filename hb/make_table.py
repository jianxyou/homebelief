"""Build <job1>/TABLE.md (and ALL.tsv) from whatever run files exist.

    python -m hb.make_table --runs <HB_RESULTS>/job1/runs [--out <file>]

``train_small`` calls ``build`` at the end of every run, so the table fills up during the night.
It only reads the JSON files in the runs directory (and, for the paired HOME - SELF row, the
per-query prediction files next to it), and never fails a run: missing cells are shown as "-".
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

from hb import metrics as M
from hb.data import homer_plus as hp

BASELINES = ("ObjFreq", "TimeFreq", "LastSeen")
COUNT_METHODS = BASELINES + ("TimeFreq-other",)
# (column title, test set, subset, metric) of the two headline tables
MAIN_COLUMNS = (
    ("balanced: Top-1 (%)", "balanced", "all", "top1"),
    ("balanced: AUC away", "balanced", "all", "auc_away"),
    ("balanced, glimpse 0.25: AUC away", "balanced", "p=0.25", "auc_away"),
    ("any: Top-1 (%)", "any", "all", "top1"),
    ("missing: Top-1 (%)", "missing", "all", "top1"),
)
CONDS = ("SELF", "HOME", "SELF+ACT", "HOME+ACT", "HOME+AUX")
LOSO_CONDS = ("SELF", "HOME", "HOME+AUX")
LABELS = {
    "LastSeen": "LastSeen (counts)", "ObjFreq": "ObjFreq (counts)", "TimeFreq": "TimeFreq (counts)",
    "SELF": "SELF", "HOME": "HOME", "SELF+ACT": "SELF+ACT (oracle)", "HOME+ACT": "HOME+ACT (oracle)",
    "HOME+AUX": "HOME+AUX", "TimeFreq-other": "TimeFreq-other (counts from the other homes)",
}
# (column title, test set, subset)
COLUMNS = (
    ("balanced", "balanced", "all"),
    ("balanced, object away", "balanced", "moved_from_usual"),
    ("balanced, object at usual place", "balanced", "at_usual"),
    ("any", "any", "all"),
    ("missing", "missing", "all"),
    ("any, moved since last seen", "any", "moved_since_last_seen"),
    ("missing, glimpse 0.1", "missing", "p=0.1"),
    ("missing, glimpse 0.25", "missing", "p=0.25"),
    ("missing, glimpse 0.5", "missing", "p=0.5"),
)
HARD_COLUMNS = (
    ("balanced", "balanced", "cand>=2"),
    ("any", "any", "cand>=2"),
    ("missing", "missing", "cand>=2"),
    ("any, moved since last seen", "any", "cand>=2&moved_since_last_seen"),
    ("missing, glimpse 0.1", "missing", "cand>=2&p=0.1"),
    ("missing, glimpse 0.25", "missing", "cand>=2&p=0.25"),
    ("missing, glimpse 0.5", "missing", "cand>=2&p=0.5"),
)
HEADLINE = (("glimpse 0.25", "missing", "p=0.25"), ("all", "missing", "all"))
HEADLINE_ROWS = ("TimeFreq", "SELF", "HOME", "HOME+ACT")
DASH = "-"


def _load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def collect(runs_dir):
    """All result files: runs[(household, cond, train_days)] = {seed: json}, baselines[(household, train_days)]."""
    runs, baselines = {}, {}
    for path in sorted(glob.glob(os.path.join(runs_dir, "*.json"))):
        r = _load(path)
        if not isinstance(r, dict) or "metrics" not in r:
            continue
        if r.get("kind") == "baselines":
            baselines[(r.get("household"), r.get("train_days"))] = r
        elif r.get("kind") == "run":
            runs.setdefault((r.get("household"), r.get("cond"), r.get("train_days")), {})[r.get("seed")] = r
    smoke = [r.get("smoke") for cell in runs.values() for r in cell.values()] + [b.get("smoke") for b in baselines.values()]
    if any(smoke) and not all(smoke):       # real results never mix with leftovers of a smoke test
        runs = dict((k, dict((s, r) for s, r in cell.items() if not r.get("smoke"))) for k, cell in runs.items())
        runs = dict((k, v) for k, v in runs.items() if v)
        baselines = dict((k, b) for k, b in baselines.items() if not b.get("smoke"))
    return runs, baselines


def metric(entry, test_set, subset, name):
    """entry: the 'metrics' dict of a run, or of one baseline."""
    try:
        v = entry[test_set][subset][name]
        return None if v is None else v["mean"]
    except (KeyError, TypeError):
        return None


def subset_n(entry, test_set, subset):
    try:
        return entry[test_set][subset]["n"]
    except (KeyError, TypeError):
        return None


def seed_values(cell, test_set, subset, name):
    """{seed: value} over the runs of one cell."""
    out = {}
    for seed, r in (cell or {}).items():
        v = metric(r.get("metrics"), test_set, subset, name)
        if v is not None:
            out[seed] = v
    return out


def fmt(values, scale=100.0, digits=1, star=False):
    """'mean ± sd (n)' over seeds; a single value is shown alone."""
    if not values:
        return DASH
    v = np.asarray(list(values.values()) if isinstance(values, dict) else list(values), dtype=np.float64) * scale
    s = "%.*f" % (digits, v.mean())
    if v.size > 1:
        s += " ± %.*f" % (digits, v.std(ddof=1))
    s += " (%d)" % v.size
    return s + ("*" if star else "")


def fmt_one(v, scale=100.0, digits=1):
    return DASH if v is None else "%.*f" % (digits, v * scale)


def average_seeds(per_household):
    """{seed: mean over households} for the seeds that every household has."""
    hs = [v for v in per_household if v]
    if not hs or len(hs) != len(per_household):
        return {}
    common = set(hs[0])
    for v in hs[1:]:
        common &= set(v)
    return dict((s, float(np.mean([v[s] for v in hs]))) for s in sorted(common))


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def method_rows(runs, baselines, households, methods, columns, name, scale, digits, prefix="", train_days=None):
    """One row per method; per-household when len(households) == 1, else the average over them."""
    rows = []
    for m in methods:
        row = [LABELS.get(m, m)]
        for col in columns:
            test_set, subset = col[1], col[2]
            nm = col[3] if len(col) > 3 else name                   # a column may name its own metric
            sc, dg = (1.0, 3) if nm == "auc_away" else (scale, digits)
            if m in COUNT_METHODS:
                vals = [metric((baselines.get((h, train_days)) or {}).get("metrics", {}).get(m), test_set, subset, nm)
                        for h in households]
                row.append(DASH if any(v is None for v in vals) else fmt_one(float(np.mean(vals)), sc, dg))
            else:
                cells = [runs.get((prefix + h, m, train_days)) for h in households]
                per = [seed_values(c, test_set, subset, nm) for c in cells]
                star = any(not r.get("complete", True) for c in cells for r in (c or {}).values())
                row.append(fmt(per[0] if len(per) == 1 else average_seeds(per), sc, dg, star))
        rows.append(row)
    return rows


def paired_home_minus_self(runs, preds_dir, household, test_set, pick):
    """HOME - SELF Top-1 difference on one household, paired over queries (seed-averaged correctness)."""
    a, b = runs.get((household, "HOME", None)) or {}, runs.get((household, "SELF", None)) or {}
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    acc = {"HOME": [], "SELF": []}
    mask = None
    for cond in acc:
        for s in seeds:
            path = os.path.join(preds_dir, "%s_%s_s%d.npz" % (household, cond, s))
            with np.load(path) as z:
                acc[cond].append((z["%s_rank" % test_set] == 1).astype(np.float64))
                if mask is None:
                    mask = pick(z)
    if not all(len(x) == len(acc["HOME"][0]) for c in acc for x in acc[c]):
        return None
    home = np.mean(acc["HOME"], axis=0)[mask]
    self_ = np.mean(acc["SELF"], axis=0)[mask]
    d = M.paired_difference(home, self_, n_boot=1000, seed=0)
    d["seeds"] = len(seeds)
    return d


def fmt_diff(d):
    if not d or d.get("mean") is None:
        return DASH
    return "%+.1f [%+.1f, %+.1f]" % (100 * d["mean"], 100 * d["lo"], 100 * d["hi"])


def build(runs_dir, out_path=None, log=None):
    """Write TABLE.md next to the runs directory.  Returns the path."""
    runs_dir = os.path.abspath(runs_dir)
    job_dir = os.path.dirname(runs_dir)
    out_path = out_path or os.path.join(job_dir, "TABLE.md")
    preds_dir = os.path.join(job_dir, "preds")
    runs, baselines = collect(runs_dir)
    all_runs = [r for cell in runs.values() for r in cell.values()]
    smoke = bool(all_runs or baselines) and all(r.get("smoke") for r in all_runs + list(baselines.values()))
    households = sorted(set(h for (h, _) in baselines) | set(h for (h, _, _) in runs if not h.startswith("LOSO-")))
    loso_households = sorted(set(h[5:] for (h, _, _) in runs if h.startswith("LOSO-")))
    main_runs = [r for (h, c, d), cell in runs.items() if d is None and not h.startswith("LOSO-") for r in cell.values()]
    n_cut = sum(1 for r in all_runs if not r.get("complete", True))

    L = []
    L.append("# Job 1: small models on HOMER+")
    L.append("")
    if smoke:
        L.append("**SMOKE TEST OUTPUT. Tiny data, a few training steps: the numbers below mean nothing.**")
        L.append("")
    L.append("Updated %s. Finished runs: %d main grid, %d leave-one-household-out, %d data-efficiency; "
             "%d baseline files.%s" % (
                 time.strftime("%Y-%m-%d %H:%M:%S"), len(main_runs),
                 sum(len(c) for (h, _, d), c in runs.items() if h.startswith("LOSO-")),
                 sum(len(c) for (h, _, d), c in runs.items() if d is not None and not h.startswith("LOSO-")),
                 len(baselines),
                 " %d runs were cut by the time budget (marked *)." % n_cut if n_cut else ""))
    L.append("")
    L.append("The task: a robot is asked where an object is. It has seen parts of the home earlier today and has just "
             "glanced at a random share of the places (the *glimpse*), never the place where the object is. "
             "It must pick the right place from a short candidate list. Top-1 is the percentage of queries answered "
             "correctly.")
    L.append("")
    L.append("- `balanced` queries (the main test): every object is asked about as often when it is away from its "
             "usual place as when it is there, and the robot has NOT looked at the usual place.")
    L.append("- `missing` queries: the object is NOT in its usual place and the robot has just seen that. "
             "`any` queries: any movable object, most of them sitting in their usual place.")
    L.append("- **ObjFreq**: counts only: where this object is most of the time. **LastSeen**: where the robot last "
             "saw it today, else its usual place.")
    L.append("- **TimeFreq**: counts only: where this object usually is at this time of day. **SELF**: a Transformer "
             "that reads only the target object's own sightings (one belief per object). **HOME**: the same model, "
             "which also reads where the other objects were seen (one belief per home). **+ACT**: also told the "
             "person's activities (an oracle, an upper bound). **HOME+AUX**: HOME, trained to also guess the activity.")
    L.append("- Cells are `mean ± sd (number of seeds)`; count baselines have no seed.")
    L.append("")

    # ---- 1. headline ----------------------------------------------------------------------------
    methods = list(BASELINES) + list(CONDS)
    main_header = ["Method"] + [c[0] for c in MAIN_COLUMNS]

    def paired_line(household):
        try:
            d = paired_home_minus_self(runs, preds_dir, household, "balanced",
                                       lambda z: np.ones(len(z["balanced_rank"]), dtype=bool))
        except Exception:
            d = None
        if not d or d.get("mean") is None:
            return []
        return ["HOME − SELF, Top-1 on `balanced`, same queries (%d seeds averaged): %s points (95%% bootstrap "
                "interval over queries; an interval that excludes 0 is not noise)." % (d["seeds"], fmt_diff(d)), ""]

    def main_tables(hs_all, method_list, prefix="", what="household"):
        scopes = ([("Mean over %ss %s" % (what, ", ".join(hs_all)), hs_all)] if len(hs_all) > 1 else []) + \
                 [("%s %s" % (what.capitalize(), h), [h]) for h in hs_all]
        out = []
        for title, hs in scopes:
            out += ["### %s" % title, ""]
            out += table(main_header, method_rows(runs, baselines, hs, method_list, MAIN_COLUMNS, "top1", 100.0, 1, prefix=prefix))
            out.append("")
            if len(hs) == 1:
                out += paired_line(prefix + hs[0])
        return out

    L.append("## Headline A: has the object left its usual place, and where is it? (homes seen in training)")
    L.append("")
    L.append("`balanced` is the main test: for every movable object, half of its queries are asked at a moment when it "
             "is away from its usual place and half when it is there, and the robot has not looked at the usual place. "
             "Always answering \"the usual place\" scores 50% Top-1. `AUC away` (0.5 = chance, 1 = perfect) says how "
             "well a method tells the two cases apart: it is the AUC of 1 − P(usual place) for \"the object is away\"; "
             "ObjFreq knows neither the clock nor the sightings: it is above 0.5 only because the glimpse rules out some of the other places. `any` and `missing` are the two older test sets, where the first "
             "candidate is right most of the time.")
    L.append("")
    L += main_tables(households, methods) if households else ["No finished run yet.", ""]

    L.append("## Headline B: the same in a home the model has never seen (leave one household out)")
    L.append("")
    L.append("The models are trained on the other homes and tested on the one named; objects and places are matched "
             "across homes by class name. `TimeFreq-other`: time-of-day counts from the other homes (its one free "
             "number was tuned on the tested home, which favours it). `TimeFreq`: counts from the tested home's own "
             "training days, shown as what knowing the home is worth.")
    L.append("")
    L += (main_tables(loso_households, ["TimeFreq-other", "TimeFreq"] + list(LOSO_CONDS), "LOSO-", "held-out household")
          if loso_households else ["No finished run yet.", ""])

    L.append("## 1. Misplaced objects (`missing` queries): does looking at the whole home help?")
    L.append("")
    L.append("Top-1 (%) on `missing` queries: at glimpse 0.25 (the robot glanced at a quarter of the places) and over "
             "all glimpse sizes.")
    L.append("")
    if households:
        header = ["Method"] + ["%s: %s" % (h, t) for h in households for (t, _, _) in HEADLINE]
        if len(households) > 1:
            header += ["Mean: %s" % t for (t, _, _) in HEADLINE]
        rows = []
        for m in HEADLINE_ROWS:
            row = [LABELS.get(m, m)]
            for h in households:
                row += [r[1] for r in [method_rows(runs, baselines, [h], [m], [c], "top1", 100.0, 1)[0] for c in HEADLINE]]
            if len(households) > 1:
                row += [r[1] for r in [method_rows(runs, baselines, households, [m], [c], "top1", 100.0, 1)[0] for c in HEADLINE]]
            rows.append(row)
        # paired HOME - SELF, 95% interval over queries
        try:
            row = ["HOME − SELF (paired)"]
            means = dict((t, []) for (t, _, _) in HEADLINE)
            for h in households:
                for (t, test_set, subset) in HEADLINE:
                    pick = (lambda z: z["missing_p_code"] == 1) if subset == "p=0.25" else (lambda z: np.ones(len(z["missing_rank"]), dtype=bool))
                    d = paired_home_minus_self(runs, preds_dir, h, test_set, pick)
                    row.append(fmt_diff(d))
                    if d and d.get("mean") is not None:
                        means[t].append(d["mean"])
            if len(households) > 1:
                for (t, _, _) in HEADLINE:
                    row.append("%+.1f" % (100 * np.mean(means[t])) if len(means[t]) == len(households) else DASH)
            rows.append(row)
        except Exception:
            pass
        L += table(header, rows)
        L.append("")
        L.append("`HOME − SELF (paired)`: difference in points on the same queries, seeds averaged, with a 95% bootstrap "
                 "interval over queries. An interval that excludes 0 means the difference is not noise.")
    else:
        L.append("No finished run yet.")
    L.append("")

    # how hard are the queries
    info = []
    for h in households:
        b = baselines.get((h, None))
        if not b:
            continue
        tc = b.get("test_config", {})
        parts = []
        for q in ("balanced", "any", "missing"):
            c = tc.get(q) or {}
            if c.get("mean_candidates") is not None:
                parts.append("`%s`: %d queries, %.2f candidates on average, %.0f%% with a single candidate, coverage %.1f%%" % (
                    q, b.get("n", {}).get(q, 0), c["mean_candidates"], 100 * c["frac_single_candidate"], 100 * (c.get("coverage") or 0)))
        if parts:
            info.append("- household %s: %s" % (h, "; ".join(parts)))
    if info:
        L.append("How hard the queries are. A query with a single candidate is answered correctly by every method, so "
                 "table 3 repeats the comparison on the queries that have at least two candidates.")
        L.append("")
        L += info
        L.append("")

    # ---- 2. full tables -------------------------------------------------------------------------
    L.append("## 2. All methods, Top-1 (%)")
    L.append("")
    L.append("Columns: `balanced`, `any` and `missing` are the three test sets (`balanced, object away / at usual place` are the two halves of the first); `any, moved since last seen` = the robot saw the "
             "object earlier today and it has moved since; `missing, glimpse p` = the robot glanced at a share p of "
             "the places.")
    L.append("")
    methods = list(BASELINES) + list(CONDS)
    header = ["Method"] + [c[0] for c in COLUMNS]
    if len(households) > 1:
        L.append("### Mean over households %s" % ", ".join(households))
        L.append("")
        L += table(header, method_rows(runs, baselines, households, methods, COLUMNS, "top1", 100.0, 1))
        L.append("")
    for h in households:
        L.append("### Household %s" % h)
        L.append("")
        L += table(header, method_rows(runs, baselines, [h], methods, COLUMNS, "top1", 100.0, 1))
        L.append("")

    L.append("## 3. Only queries with at least two candidates, Top-1 (%)")
    L.append("")
    header = ["Method"] + [c[0] for c in HARD_COLUMNS]
    if len(households) > 1:
        L.append("### Mean over households %s" % ", ".join(households))
        L.append("")
        L += table(header, method_rows(runs, baselines, households, methods, HARD_COLUMNS, "top1", 100.0, 1))
        L.append("")
    for h in households:
        ns = []
        b = baselines.get((h, None))
        if b:
            for (t, test_set, subset) in HARD_COLUMNS:
                n = subset_n(b["metrics"].get("TimeFreq"), test_set, subset)
                ns.append("%s: %s" % (t, n))
        L.append("### Household %s%s" % (h, " (queries per column: %s)" % "; ".join(ns) if ns else ""))
        L.append("")
        L += table(header, method_rows(runs, baselines, [h], methods, HARD_COLUMNS, "top1", 100.0, 1))
        L.append("")

    L.append("## 4. MRR (%) and NLL")
    L.append("")
    L.append("MRR: mean reciprocal rank of the true place (100 = always ranked first). NLL: negative log-likelihood of "
             "the true place, lower is better, averaged over the queries whose true place is in the candidate list.")
    L.append("")
    header = ["Method"] + ["MRR " + c[0] for c in COLUMNS[:2]] + ["NLL " + c[0] for c in COLUMNS]
    scopes = ([("Mean over households %s" % ", ".join(households), households)] if len(households) > 1 else []) + \
             [("Household %s" % h, [h]) for h in households]
    for title, hs in scopes:
        L.append("### %s" % title)
        L.append("")
        mrr = method_rows(runs, baselines, hs, methods, COLUMNS[:2], "mrr", 100.0, 1)
        nll = method_rows(runs, baselines, hs, methods, COLUMNS, "nll", 1.0, 3)
        L += table(header, [a + b[1:] for a, b in zip(mrr, nll)])
        L.append("")

    # ---- 5. leave one household out -------------------------------------------------------------
    L.append("## 5. Leave one household out, Top-1 (%)")
    L.append("")
    L.append("The model is trained on the two other households and tested on the one named. It has never seen the "
             "tested home; the count baselines (shown for reference) DO use the tested home's own training days.")
    L.append("")
    if loso_households:
        header = ["Method"] + [c[0] for c in COLUMNS]
        lmethods = list(BASELINES) + list(LOSO_CONDS)
        if len(loso_households) > 1:
            L.append("### Mean over held-out households %s" % ", ".join(loso_households))
            L.append("")
            L += table(header, method_rows(runs, baselines, loso_households, lmethods, COLUMNS, "top1", 100.0, 1, prefix="LOSO-"))
            L.append("")
        for h in loso_households:
            L.append("### Held out: %s" % h)
            L.append("")
            L += table(header, method_rows(runs, baselines, [h], lmethods, COLUMNS, "top1", 100.0, 1, prefix="LOSO-"))
            L.append("")
    else:
        L.append("No finished run yet.")
        L.append("")

    # ---- 6. data efficiency ---------------------------------------------------------------------
    L.append("## 6. How many training days are needed? Top-1 (%) on `missing`")
    L.append("")
    L.append("Only the first N training days are used, by the models and by the count tables of TimeFreq. "
             "`all` is the main grid. The candidate lists of the test queries are the same in every row.")
    L.append("")
    day_sets = sorted(set(d for (h, c, d) in runs if d is not None) | set(d for (h, d) in baselines if d is not None))
    if day_sets:
        cols = (("missing", "missing", "all"), ("missing, glimpse 0.25", "missing", "p=0.25"))
        scopes = ([("Mean over households %s" % ", ".join(households), households)] if len(households) > 1 else []) + \
                 [("Household %s" % h, [h]) for h in households]
        for title, hs in scopes:
            L.append("### %s" % title)
            L.append("")
            header = ["Training days"] + ["%s: %s" % (LABELS[m].split(" ")[0], c[0]) for c in cols for m in ("TimeFreq", "SELF", "HOME")]
            rows = []
            for d in day_sets + [None]:
                row = ["all" if d is None else str(d)]
                for c in cols:
                    for m in ("TimeFreq", "SELF", "HOME"):
                        row.append(method_rows(runs, baselines, hs, [m], [c], "top1", 100.0, 1, train_days=d)[0][1])
                rows.append(row)
            L += table(header, rows)
            L.append("")
    else:
        L.append("No finished run yet.")
        L.append("")

    # ---- 7. activity inference ------------------------------------------------------------------
    L.append("## 7. HOME+AUX: can the model tell what the person is doing?")
    L.append("")
    rows = []
    for (h, c, d), cell in sorted(runs.items(), key=lambda kv: str(kv[0])):
        if c != "HOME+AUX" or d is not None:
            continue
        for test_set in ("any", "missing"):
            vals = {"acc": {}, "active": {}, "f1": {}}
            for s, r in cell.items():
                a = (r.get("aux") or {}).get(test_set)
                if not a:
                    continue
                vals["acc"][s] = a["act_now_accuracy"]
                if a.get("act_now_accuracy_when_an_activity_is_running") is not None:
                    vals["active"][s] = a["act_now_accuracy_when_an_activity_is_running"]
                vals["f1"][s] = a["acts_done_micro_f1"]
            rows.append([h, test_set, fmt(vals["acc"]), fmt(vals["active"]), fmt(vals["f1"])])
    if rows:
        L += table(["Household", "Test set", "Current activity, accuracy (%)", "Same, when an activity is running (%)",
                    "Activities done so far, micro-F1 (%)"], rows)
    else:
        L.append("No finished run yet.")
    L.append("")
    L.append("Every number above, with 95% bootstrap intervals over queries, is in `runs/*.json`; "
             "`ALL.tsv` has the same numbers as one long table; per-query probabilities are in `preds/*.npz`.")
    L.append("")
    hp.atomic_write_bytes(out_path, ("\n".join(L)).encode("utf-8"))

    # long-format table
    try:
        lines = ["household\ttrain_days\tmethod\tseed\ttest_set\tsubset\tn\tcoverage\ttop1\ttop1_lo\ttop1_hi\tmrr\tnll\tauc_away\tcomplete"]

        def emit(h, d, m, seed, mt, complete):
            for test_set, subs in sorted((mt or {}).items()):
                for subset, v in sorted(subs.items()):
                    if not v or not v.get("n"):
                        continue
                    t1 = v.get("top1") or {}
                    lines.append("\t".join(str(x) for x in (
                        h, "all" if d is None else d, m, seed, test_set, subset, v["n"], v.get("coverage"),
                        t1.get("mean"), t1.get("lo"), t1.get("hi"), (v.get("mrr") or {}).get("mean"),
                        (v.get("nll") or {}).get("mean"), (v.get("auc_away") or {}).get("mean"), complete)))

        for (h, d), b in sorted(baselines.items(), key=lambda kv: str(kv[0])):
            for m in COUNT_METHODS:
                emit(h, d, m, "", b["metrics"].get(m), True)
        for (h, c, d), cell in sorted(runs.items(), key=lambda kv: str(kv[0])):
            for s, r in sorted(cell.items()):
                emit(h, d, c, s, r.get("metrics"), r.get("complete", True))
        hp.atomic_write_bytes(os.path.join(job_dir, "ALL.tsv"), ("\n".join(lines) + "\n").encode("utf-8"))
    except Exception as e:
        if log:
            log("ALL.tsv not written: %r" % (e,))
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build TABLE.md from the run files")
    ap.add_argument("--runs", required=True, help="<HB_RESULTS>/job1/runs")
    ap.add_argument("--out", default=None, help="default: TABLE.md next to the runs directory")
    args = ap.parse_args(argv)
    path = build(args.runs, args.out, log=print)
    print("[make_table] wrote %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
