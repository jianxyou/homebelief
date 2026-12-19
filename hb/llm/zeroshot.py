"""Zero-shot scoring of a language model on the home-belief test sets (docs/SPEC.md section 4).

    python -m hb.llm.zeroshot --model Qwen/Qwen3-8B --cond SELF HOME HOME+ACT --mode cold habits \
        --households A B C --n-test 5000 --data <processed dir> --out <HB_RESULTS>/job2/zeroshot --max-hours 3 [--smoke]

Prompt modes: `cold` has no habit line (a home whose schedule the model does not know); `habits`
adds the line with the target's usual places around the query time (from the training days).

For every (mode, condition, household, query type) it writes under <out>/<model>/<mode>/<condition>/:

    <household>_<qtype>.jsonl   one line per query: the probabilities over the candidates (appended as it goes)
    <household>_<qtype>.json    the metrics (rewritten after every pass)

The query types are the queries_test_<qtype>.jsonl files that exist (balanced first, then any, then
missing). The first 2,000 queries of every test set are scored first and the metrics written, then
the rest. A second start skips what is finished. When the time budget runs out it stops cleanly
(exit code 0) with the partial metrics on disk.
"""
import argparse
import sys
import traceback
from pathlib import Path

from . import score as S
from . import text as T

QUICK = 2000  # queries per test set scored in the first pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="Hugging Face name (default in --smoke mode: $SMOKE_MODEL)")
    ap.add_argument("--cond", nargs="+", default=["SELF", "HOME", "HOME+ACT"], help="one or more of: " + " ".join(T.CONDS))
    ap.add_argument("--mode", nargs="+", default=["cold", "habits"], choices=["cold", "habits"],
                    help="cold: no habit line; habits: with the habit line. Run in the order given")
    ap.add_argument("--households", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--qtypes", nargs="+", default=None, help="default: every queries_test_<qtype>.jsonl that exists")
    ap.add_argument("--n-test", type=int, default=5000, help="first N queries of each test set")
    ap.add_argument("--data", default=None, help="processed data directory (default $HB_DATA/processed/homer_plus)")
    ap.add_argument("--out", default=None, help="default $HB_RESULTS/job2/zeroshot")
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--deadline-epoch", type=float, default=0.0, help="absolute stop time (seconds since 1970), optional")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--max-tokens", type=int, default=0, help="padded tokens per batch (0: 48000 on GPU, 4000 on CPU)")
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--smoke", action="store_true", help="tiny run that only checks the code")
    args = ap.parse_args(argv)

    budget = S.Budget(args.max_hours, args.deadline_epoch)
    budget.stop_on_sigterm()
    model = args.model or (S.smoke_model() if args.smoke else None)
    if not model:
        ap.error("--model is required")
    for cond in args.cond:
        T.parse_cond(cond)
    out = Path(args.out or (S.default_results_dir(args.smoke) + "/zeroshot"))
    data, households = S.resolve_data(args.data, args.households, args.smoke, out / "_scratch")
    n_test = min(args.n_test, 8) if args.smoke else args.n_test
    S.log("zero-shot %s | modes %s | conditions %s | households %s | first %d queries per test set | %.2f h budget | data %s | out %s"
          % (model, " ".join(args.mode), " ".join(args.cond), " ".join(households), n_test, budget.total() / 3600.0, data, out))

    units, ctx = [], {}  # ctx[(household, mode)]: the household's meta, with the habit statistics in mode `habits`
    for h in households:
        hdir = Path(data) / h
        if not (hdir / "meta.json").exists():
            S.log("WARNING: household %s is not prepared in %s (no meta.json), skipped" % (h, data))
            continue
        meta = S.load_meta(hdir)
        for mode in args.mode:
            try:
                ctx[(h, mode)] = T.with_habits(meta, hdir) if mode == "habits" else meta
            except Exception as err:
                S.log("WARNING: no habit statistics for household %s (%r): mode habits skipped for it" % (h, err))
        qtypes = args.qtypes or S.test_qtypes(data, h)
        if not qtypes:
            S.log("WARNING: no queries_test_*.jsonl for household %s in %s" % (h, data))
        for qt in qtypes:
            path = S.query_file(data, h, "test_" + qt)
            if not path.exists():
                S.log("skip %s/%s: %s does not exist" % (h, qt, path))
                continue
            lines = S.count_lines(path)
            for mode in args.mode:
                for cond in args.cond:
                    if (h, mode) in ctx:
                        stem = out / S.slug(model) / mode / S.slug(cond) / ("%s_%s" % (h, qt))
                        units.append({"mode": mode, "cond": cond, "household": h, "qtype": qt, "path": path, "stem": str(stem), "lines": lines})
    if not units:
        S.log("ERROR: nothing to score: no test sets found under %s" % data)
        return 1
    rank = {q: k for k, q in enumerate(S.QTYPE_ORDER)}
    units.sort(key=lambda u: (args.mode.index(u["mode"]), rank.get(u["qtype"], len(rank)), u["qtype"], args.cond.index(u["cond"]), u["household"]))

    def finished(u, n_want):
        try:
            d = S.read_json(u["stem"] + ".json")
            return bool(d.get("complete")) and int(d.get("n", 0)) >= n_want
        except Exception:
            return False

    scorer, errors, stopped = None, 0, False
    for cap in sorted({min(QUICK, n_test), n_test}):
        for u in units:
            n_want = min(cap, u["lines"])
            if finished(u, n_want):
                continue
            if budget.expired():
                stopped = True
                break
            tag = "%s %s %s %s/%s first %d" % (S.slug(model), u["mode"], u["cond"], u["household"], u["qtype"], n_want)
            try:
                if scorer is None:
                    scorer = S.Scorer(model, args.device, args.max_tokens, args.max_batch)
                queries = S.read_jsonl(u["path"], n=cap)
                recs, complete = S.evaluate(scorer, queries, u["cond"], ctx[(u["household"], u["mode"])], u["stem"] + ".jsonl", budget, tag=tag)
                res = S.unit_result(recs, len(queries), complete, kind="zeroshot", model=model, setting="zeroshot/" + u["mode"],
                                    mode=u["mode"], cond=u["cond"], household=u["household"], qtype=u["qtype"])
                S.write_json(u["stem"] + ".json", res)
                m = res["subsets"].get("all", {})
                S.log("%s: n %d, Top-1 %s, AUC away %s, MRR %s, NLL %s%s" % (tag, m.get("n", 0), m.get("top1"), m.get("auc_away"), m.get("mrr"),
                                                                           m.get("nll"), "" if complete else "  (stopped early)"))
            except Exception:
                if scorer is None:
                    raise  # the model itself did not load: nothing else can work
                errors += 1
                S.log("ERROR in %s:\n%s" % (tag, traceback.format_exc()))
        try:
            S.rebuild_table(out)
        except Exception:
            S.log("WARNING: could not rebuild the table:\n%s" % traceback.format_exc())
        if stopped:
            break
    if scorer is not None and scorer.failed:
        S.log("WARNING: %d prompts could not be scored and count as uniform guesses" % scorer.failed)
    S.log("zero-shot %s: %s after %.1f min; %d unit error(s); table %s"
          % (model, "stopped at the time budget" if stopped or budget.expired() else "finished", budget.used() / 60.0, errors, out / "TABLE.md"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
