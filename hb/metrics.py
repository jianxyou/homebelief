"""Top-1, MRR and NLL on the candidate list, with bootstrap confidence intervals (SPEC 3, 6b).

Rules shared by every method:

* a query whose truth is not in ``candidates`` counts as wrong: Top-1 = 0, reciprocal rank = 0;
* NLL is averaged over covered queries only; coverage is reported next to it;
* ties are broken by candidate order (the candidates are sorted by training frequency), so a
  method that scores every candidate equally behaves like ``ObjFreq``;
* 95% intervals: percentile bootstrap over queries.
"""
import numpy as np

EPS = 1e-12


def rank_of_truth(scores, cand_mask, label):
    """1-based rank of the truth among the valid candidates; 0 where the truth is not covered.

    scores [N, C] (higher is better), cand_mask [N, C] bool, label [N] (index in the candidate
    list, -1 if the truth is not in it).
    """
    scores = np.where(cand_mask, np.asarray(scores, dtype=np.float64), -np.inf)
    n, c = scores.shape
    lab = np.maximum(label, 0).astype(np.int64)
    truth = scores[np.arange(n), lab][:, None]
    better = (scores > truth).sum(axis=1)
    ties_before = ((scores == truth) & (np.arange(c)[None, :] < lab[:, None])).sum(axis=1)
    rank = 1 + better + ties_before
    rank[np.asarray(label) < 0] = 0
    return rank.astype(np.int64)


def nll_of_truth(probs, label):
    """-log p(truth) (probabilities already normalised over the candidates); nan if not covered."""
    n = probs.shape[0]
    lab = np.maximum(label, 0).astype(np.int64)
    p = np.asarray(probs, dtype=np.float64)[np.arange(n), lab]
    out = -np.log(np.maximum(p, EPS))
    out[np.asarray(label) < 0] = np.nan
    return out


def _ci(samples):
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return None, None
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def summarise(rank, nll, mask=None, n_boot=1000, seed=0):
    """Metrics of one subset.  rank [N] (0 = not covered), nll [N] (nan where not covered)."""
    rank = np.asarray(rank)
    nll = np.asarray(nll, dtype=np.float64)
    if mask is not None:
        rank, nll = rank[mask], nll[mask]
    n = int(rank.shape[0])
    if n == 0:
        return {"n": 0, "n_covered": 0, "coverage": None, "top1": None, "mrr": None, "nll": None}
    cov = rank > 0
    top1 = (rank == 1).astype(np.float64)
    rr = np.where(cov, 1.0 / np.maximum(rank, 1), 0.0)
    nll0 = np.where(cov, np.nan_to_num(nll, nan=0.0, posinf=1e6), 0.0)
    n_cov = int(cov.sum())
    out = {
        "n": n, "n_covered": n_cov, "coverage": float(cov.mean()),
        "top1": {"mean": float(top1.mean())},
        "mrr": {"mean": float(rr.mean())},
        "nll": {"mean": float(nll0.sum() / n_cov) if n_cov else None},
    }
    if n_boot and n_boot > 0:
        rng = np.random.default_rng(seed)
        vals = np.stack([top1, rr, nll0, cov.astype(np.float64)], axis=1)        # [n, 4]
        sums = []
        p = np.full(n, 1.0 / n)
        done = 0
        while done < n_boot:
            b = min(100, n_boot - done)
            w = rng.multinomial(n, p, size=b).astype(np.float64)                  # [b, n]
            sums.append(w @ vals)
            done += b
        sums = np.concatenate(sums, axis=0)
        out["top1"]["lo"], out["top1"]["hi"] = _ci(sums[:, 0] / n)
        out["mrr"]["lo"], out["mrr"]["hi"] = _ci(sums[:, 1] / n)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["nll"]["lo"], out["nll"]["hi"] = _ci(sums[:, 2] / sums[:, 3])
    return out


def standard_subsets(arrays, none_act=0):
    """Boolean masks over the queries of a tensorised test set (names used in the result files)."""
    n_cand = arrays["n_cand"]
    seen = arrays["last_seen_loc"] >= 0
    moved_seen = arrays["moved_since_last_seen"] == 1
    out = {
        "all": np.ones(len(n_cand), dtype=bool),
        "moved_since_last_seen": moved_seen,
        "p=0.1": arrays["p_code"] == 0,
        "p=0.25": arrays["p_code"] == 1,
        "p=0.5": arrays["p_code"] == 2,
        "act_now!=None": arrays["act_now"] != none_act,
        "act_now==None": arrays["act_now"] == none_act,
        "moved_from_usual": arrays["moved_from_usual"] == 1,
        "at_usual": arrays["moved_from_usual"] == 0,
        "seen_today": seen,
        "seen_today_not_moved": seen & ~moved_seen,
        "not_seen_today": ~seen,
        # a query with a single candidate is answered correctly by every method
        "cand>=2": n_cand >= 2,
        "cand>=3": n_cand >= 3,
        "cand>=2&moved_since_last_seen": (n_cand >= 2) & moved_seen,
        "cand>=2&p=0.1": (n_cand >= 2) & (arrays["p_code"] == 0),
        "cand>=2&p=0.25": (n_cand >= 2) & (arrays["p_code"] == 1),
        "cand>=2&p=0.5": (n_cand >= 2) & (arrays["p_code"] == 2),
    }
    return out


def all_subsets(rank, nll, arrays, none_act=0, n_boot=1000, seed=0):
    """{subset name: metrics} for one test set."""
    return dict((name, summarise(rank, nll, mask, n_boot, seed))
                for name, mask in standard_subsets(arrays, none_act).items())


def paired_difference(a, b, n_boot=2000, seed=0):
    """Mean of a - b over queries with a paired percentile-bootstrap 95% interval."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = d.shape[0]
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    p = np.full(n, 1.0 / n)
    means = []
    done = 0
    while done < n_boot:
        k = min(100, n_boot - done)
        means.append(rng.multinomial(n, p, size=k).astype(np.float64) @ d / n)
        done += k
    lo, hi = np.percentile(np.concatenate(means), [2.5, 97.5])
    return {"n": int(n), "mean": float(d.mean()), "lo": float(lo), "hi": float(hi)}
