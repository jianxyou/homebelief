"""LoRA fine-tuning of a language model on home-belief queries (docs/SPEC.md section 4).

    python -m hb.llm.lora --model Qwen/Qwen3-8B --cond HOME --train-households A B C --test-households A B C \
        --n-train 90000 --data <processed dir> --out <HB_RESULTS>/job2/lora --tag lora8_within_HOME --max-hours 3 [--smoke]

The loss is the cross-entropy of the single answer-letter token (exactly one supervised position
per example). Outputs under <out>/<tag>/:

    curve.json                        metrics on a fixed subset of the test sets, every --eval-every steps
    adapter/                          adapter_model.safetensors + adapter_config.json
    train.json                        what was trained (examples, steps, time)
    units/<household>_<qtype>.jsonl   per-query probabilities of the final evaluation
    units/<household>_<qtype>.json    its metrics
    final.json                        summary; once it says complete, a second start skips the run

Training stops early enough to leave time for the final scoring, and the final scoring does a small
pass first, so a trained adapter always comes with scores.
"""
import argparse
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from . import score as S
from . import text as T

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")  # attention and MLP projections
QUICK = 2000  # queries per test set in the quick pass of the final scoring
FIRST = 250  # queries per test set in the very first pass (always done, even if the budget is used up)


def iter_jsonl(path, n=None):
    """The first n parsed lines of a JSONL file, one at a time (broken lines skipped)."""
    k = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            yield row
            k += 1
            if n is not None and k >= n:
                return


def lora_targets(model):
    """Names of the linear layers that get LoRA weights: the attention and MLP projections."""
    leaf = {name.split(".")[-1] for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    found = [t for t in TARGETS if t in leaf]
    if found:
        return found
    other = sorted(leaf - {"lm_head"})  # another architecture: every linear layer except the output layer
    if not other:
        raise RuntimeError("no linear layers found to put LoRA on")
    return other


def collate(seqs, answer_ids, pad_id, device="cpu"):
    """Left-padded `prompt + answer letter` and labels in the Hugging Face convention: -100 everywhere
    except the answer letter. Returns (input_ids, attention_mask, labels)."""
    full = [np.concatenate([np.asarray(s, dtype=np.int64), np.asarray([a], dtype=np.int64)]) for s, a in zip(seqs, answer_ids)]
    ids, mask = S.pad_left(full, pad_id, device)
    labels = torch.full_like(ids, -100)
    labels[:, -1] = ids[:, -1]
    assert bool(((labels != -100).sum(dim=1) == 1).all()), "exactly one supervised position per example"
    return ids, mask, labels


def letter_loss(scorer, ids, mask, labels):
    """Mean cross-entropy (over the whole vocabulary) of the answer letter: the model reads the
    sequence without its last token and predicts that token."""
    logits = scorer.next_token_logits(ids[:, :-1], mask[:, :-1])
    return torch.nn.functional.cross_entropy(logits, labels[:, -1])


def load_examples(files, n_total, cond, get_meta, keep_single=False):
    """Training examples (prompt text, index of the answer letter) from the first lines of each file."""
    per_file = max(1, int(n_total) // max(1, len(files))) if n_total and n_total > 0 else None
    examples, stats = [], {"lines": 0, "dropped_truth_not_a_candidate": 0, "dropped_single_candidate": 0}
    for path in files:
        if not Path(path).exists():
            S.log("WARNING: training file %s does not exist, skipped" % path)
            continue
        n0 = len(examples)
        for q in iter_jsonl(path, per_file):
            stats["lines"] += 1
            ti, nc = T.truth_index(q), len(T.candidates(q))
            if ti < 0:
                stats["dropped_truth_not_a_candidate"] += 1
            elif nc < 2 and not keep_single:
                stats["dropped_single_candidate"] += 1
            else:
                examples.append((T.render_text(q, cond, get_meta(q.get("household"))), ti))
        S.log("  %s: %d training examples" % (path, len(examples) - n0))
    stats["examples"] = len(examples)
    return examples, stats


def eval_subset(scorer, subset, cond, get_meta):
    """Metrics on the fixed evaluation subset {(household, qtype): queries}: per unit and per query type."""
    out, pooled, n_q, t0 = {}, {}, 0, time.time()
    for (h, qt), queries in subset.items():
        n_cands = [len(T.candidates(q)) for q in queries]
        need = [k for k, c in enumerate(n_cands) if c >= 2]
        seqs = scorer.encode([T.render(queries[k], cond, get_meta(h)) for k in need])
        probs = dict(zip(need, scorer.score(seqs, [n_cands[k] for k in need])))
        recs = [S.make_record(q, probs[k] if k in probs else [1.0] * n_cands[k]) for k, q in enumerate(queries)]
        out["%s_%s" % (h, qt)] = S.subset_metrics(recs)["all"]
        pooled.setdefault(qt, []).extend(recs)
        n_q += len(queries)
    for qt, recs in pooled.items():
        out["all_%s" % qt] = S.subset_metrics(recs)
    return out, n_q, time.time() - t0


def save_adapter(model, path):
    Path(path).mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained(str(path), save_embedding_layers=False)
    except TypeError:
        model.save_pretrained(str(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="Hugging Face name (default in --smoke mode: $SMOKE_MODEL)")
    ap.add_argument("--cond", default="HOME", help="one of: " + " ".join(T.CONDS))
    ap.add_argument("--mode", default="cold", choices=["cold", "habits"],
                    help="cold: no habit line; habits: with the habit line, in training and in testing")
    ap.add_argument("--train-households", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--test-households", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--train-files", nargs="+", default=None, help="query files to train on instead of the households' queries_train.jsonl")
    ap.add_argument("--n-train", type=int, default=90000, help="cap on training lines, split evenly over the training files (first lines of each); 0 = all")
    ap.add_argument("--keep-single", action="store_true", help="also train on queries with a single candidate (dropped by default)")
    ap.add_argument("--qtypes", nargs="+", default=None, help="test query types (default: every queries_test_<qtype>.jsonl that exists)")
    ap.add_argument("--n-test", type=int, default=5000, help="first N queries of each test set in the final evaluation")
    ap.add_argument("--n-eval", type=int, default=1000, help="size of the fixed subset scored during training")
    ap.add_argument("--eval-every", type=int, default=200, help="optimizer steps between evaluations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None, help="name of the run (its directory under --out)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = from --epochs")
    ap.add_argument("--batch-size", type=int, default=32, help="examples per optimizer step")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of the steps")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--train-tokens", type=int, default=0, help="padded tokens per forward/backward pass (0: 8000 on GPU, 2000 on CPU)")
    ap.add_argument("--max-tokens", type=int, default=0, help="padded tokens per scoring batch (0: 48000 on GPU, 4000 on CPU)")
    ap.add_argument("--data", default=None, help="processed data directory (default $HB_DATA/processed/homer_plus)")
    ap.add_argument("--out", default=None, help="default $HB_RESULTS/job2/lora")
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--deadline-epoch", type=float, default=0.0, help="absolute stop time (seconds since 1970), optional")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--smoke", action="store_true", help="tiny run that only checks the code")
    args = ap.parse_args(argv)

    budget = S.Budget(args.max_hours, args.deadline_epoch)
    budget.stop_on_sigterm()
    model_name = args.model or (S.smoke_model() if args.smoke else None)
    if not model_name:
        ap.error("--model is required")
    T.parse_cond(args.cond)
    if args.smoke:
        args.max_steps = min(args.max_steps or 5, 5)
        args.batch_size = min(args.batch_size, 4)
        args.n_train = min(args.n_train or 60, 60)
        args.n_test, args.n_eval, args.eval_every = min(args.n_test, 8), min(args.n_eval, 12), 3
    out = Path(args.out or (S.default_results_dir(args.smoke) + "/lora"))
    tag = args.tag or "%s_%s_%s_s%d" % (S.slug(model_name), "".join(args.train_households), S.slug(args.cond), args.seed)
    run_dir = out / tag
    wanted = list(dict.fromkeys(list(args.train_households) + list(args.test_households)))
    data, have = S.resolve_data(args.data, wanted, args.smoke, out / "_scratch")
    train_h = [h for h in args.train_households if h in have]
    test_h = [h for h in args.test_households if h in have]
    S.log("LoRA run %s | %s | condition %s | train on %s | test on %s | %.2f h budget | data %s | out %s"
          % (tag, model_name, args.cond, " ".join(train_h), " ".join(test_h), budget.total() / 3600.0, data, run_dir))

    final_path = run_dir / "final.json"
    if final_path.exists():
        try:
            d = S.read_json(final_path)
            if d.get("complete") and int(d.get("n_test", 0)) >= args.n_test:
                S.log("run %s is already complete (%s): nothing to do" % (tag, final_path))
                return 0
        except Exception:
            pass

    metas = {}

    def get_meta(h):
        if h not in metas:
            metas[h] = S.load_meta(Path(data) / str(h))
            if args.mode == "habits":  # the habit line comes from this household's own training days
                metas[h] = T.with_habits(metas[h], Path(data) / str(h))
        return metas[h]

    units = []  # (household, qtype, path, number of lines)
    for h in test_h:
        if not (Path(data) / h / "meta.json").exists():
            S.log("WARNING: household %s is not prepared in %s, not tested" % (h, data))
            continue
        for qt in args.qtypes or S.test_qtypes(data, h):
            path = S.query_file(data, h, "test_" + qt)
            if path.exists():
                units.append((h, qt, path, S.count_lines(path)))
            else:
                S.log("skip %s/%s: %s does not exist" % (h, qt, path))
    rank = {q: k for k, q in enumerate(S.QTYPE_ORDER)}
    units.sort(key=lambda u: (rank.get(u[1], len(rank)), u[1], u[0]))
    if not units:
        S.log("ERROR: no test sets found under %s for households %s" % (data, test_h))
        return 1

    scorer = S.Scorer(model_name, args.device, args.max_tokens, 256)
    adapter_dir = run_dir / "adapter"
    info = {"tag": tag, "model": model_name, "cond": args.cond, "mode": args.mode, "train_households": train_h, "test_households": test_h,
            "seed": args.seed, "n_test": args.n_test}

    if (adapter_dir / "adapter_model.safetensors").exists() and (run_dir / "train.json").exists():
        # trained in an earlier start: only the scoring is left
        from peft import PeftModel

        S.log("found a trained adapter in %s: loading it, only the scoring is left" % adapter_dir)
        scorer.set_model(PeftModel.from_pretrained(scorer.hf_model, str(adapter_dir)))
        train_info = S.read_json(run_dir / "train.json")
    else:
        files = list(args.train_files) if args.train_files else [str(S.query_file(data, h, "train")) for h in train_h]
        S.log("reading the training queries (at most %s lines over %d file(s))" % (args.n_train or "all", len(files)))
        examples, stats = load_examples(files, args.n_train, args.cond, get_meta, args.keep_single)
        S.log("training examples: %s" % json.dumps(stats))
        if not examples:
            S.log("ERROR: no training examples")
            return 1
        shutil.rmtree(run_dir / "units", ignore_errors=True)  # predictions of an older adapter, if any

        # the fixed evaluation subset: the same number of queries from every test set, evenly spaced
        subset, per_unit = {}, max(1, args.n_eval // len(units))
        for h, qt, path, lines in units:
            top = min(lines, args.n_test)
            pick = {int(round(x)) for x in np.linspace(0, max(0, top - 1), min(top, per_unit))}
            subset[(h, qt)] = S.read_jsonl(path, pick=pick)

        from peft import LoraConfig, get_peft_model

        torch.manual_seed(args.seed)
        targets = lora_targets(scorer.hf_model)
        model = get_peft_model(scorer.hf_model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                                           target_modules=targets, bias="none", task_type="CAUSAL_LM"))
        params = [p for p in model.parameters() if p.requires_grad]
        S.log("LoRA r %d, alpha %d, dropout %.2f on %s: %.1fM trainable parameters"
              % (args.rank, args.alpha, args.dropout, ", ".join(targets), sum(p.numel() for p in params) / 1e6))
        scorer.set_model(model)
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

        bs = max(1, min(args.batch_size, len(examples)))
        steps_total = args.max_steps if args.max_steps > 0 else int(math.ceil(len(examples) * args.epochs / bs))
        warm = max(1, int(round(args.warmup * steps_total)))
        train_tokens = args.train_tokens or (8000 if scorer.cuda else 2000)
        curve, curve_path = [], run_dir / "curve.json"

        def evaluate_now(step, loss, lr):
            """Score the fixed subset; never lets an error stop the training."""
            try:
                m, n_q, dt = eval_subset(scorer, subset, args.cond, get_meta)
                curve.append({"step": step, "seconds": round(budget.used(), 1), "train_loss": loss, "lr": lr, "eval_seconds": round(dt, 1), "metrics": m})
                S.write_json(curve_path, curve)
                S.log("eval at step %d (%d queries, %.1f s): %s" % (step, n_q, dt, "; ".join(
                    "%s Top-1 %.3f" % (k, v["all"]["top1"]) for k, v in m.items() if k.startswith("all_") and v["all"].get("n"))))
                return dt / max(1, n_q)
            except Exception:
                S.log("WARNING: evaluation at step %d failed:\n%s" % (step, traceback.format_exc()))
                return None

        # time kept for the final scoring: measured on the first evaluation
        per_query = evaluate_now(0, None, 0.0)
        n_final = sum(min(lines, args.n_test) for _, _, _, lines in units)
        reserve = 0.25 * budget.total() if per_query is None else min(0.5 * budget.total(), 1.3 * per_query * n_final + 60.0)
        train_end = budget.end - reserve
        S.log("training: %d examples, %d steps of %d, warm-up %d steps; %.1f min kept for scoring %d test queries"
              % (len(examples), steps_total, bs, warm, reserve / 60.0, n_final))

        rng = np.random.default_rng(args.seed)
        order, pos = rng.permutation(len(examples)), 0
        t_train, step, losses, skipped, stop = time.time(), 0, [], 0, "all steps done"
        model.train()
        while step < steps_total:
            if time.time() >= min(train_end, budget.end):
                stop = "time budget"
                break
            if pos + bs > len(order):
                order, pos = rng.permutation(len(examples)), 0
            batch = [examples[i] for i in order[pos : pos + bs]]
            pos += bs
            # warm-up, then cosine decay; the decay also follows the clock, so it ends when the time does
            prog = max(step / steps_total, (time.time() - t_train) / max(1.0, train_end - t_train))
            wf = warm / steps_total
            lr = args.lr * min(1.0, (step + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, (prog - wf) / max(1e-9, 1.0 - wf)))))
            for g in opt.param_groups:
                g["lr"] = lr
            loss_val = None
            for _attempt in range(8):
                try:
                    opt.zero_grad(set_to_none=True)
                    seqs = scorer.encode([[{"role": "user", "content": text}] for text, _ in batch])
                    answers = [scorer.letter_ids[a] for _, a in batch]
                    total = 0.0
                    for grp in S.plan_batches([len(s) + 1 for s in seqs], train_tokens, len(seqs)):
                        ids, mask, labels = collate([seqs[i] for i in grp], [answers[i] for i in grp], scorer.pad_id, scorer.device)
                        loss = letter_loss(scorer, ids, mask, labels)
                        (loss * (len(grp) / len(seqs))).backward()
                        total += float(loss.detach()) * len(grp)
                    loss_val = total / len(seqs)
                    break
                except Exception as err:
                    if not S.is_oom(err):
                        raise
                    opt.zero_grad(set_to_none=True)
                    S.free_memory()
                    train_tokens = max(256, train_tokens // 2)
                    S.log("out of memory in training: a forward/backward pass now holds at most %d tokens" % train_tokens)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0) if loss_val is not None else None
            if loss_val is None or not math.isfinite(loss_val) or not math.isfinite(float(norm)):
                opt.zero_grad(set_to_none=True)
                skipped += 1
                S.log("WARNING: step %d skipped (loss %s)" % (step, loss_val))
                if skipped > 50:
                    stop = "too many skipped steps"
                    break
            else:
                opt.step()
                losses.append(loss_val)
            step += 1
            if step % 20 == 0 or step == steps_total:
                dt = time.time() - t_train
                S.log("step %d/%d loss %.4f lr %.2e | %.2f s/step | about %.1f min of training left"
                      % (step, steps_total, float(np.mean(losses[-20:])) if losses else float("nan"), lr, dt / step,
                         min((steps_total - step) * dt / step, max(0.0, train_end - time.time())) / 60.0))
            if step % max(1, args.eval_every) == 0 and step < steps_total:
                evaluate_now(step, float(np.mean(losses[-20:])) if losses else None, lr)
        opt.zero_grad(set_to_none=True)
        model.eval()
        train_info = {"examples": stats, "steps": step, "steps_planned": steps_total, "batch_size": bs, "stopped": stop,
                      "train_seconds": round(time.time() - t_train, 1), "skipped_steps": skipped,
                      "final_train_loss": float(np.mean(losses[-20:])) if losses else None, "lr": args.lr,
                      "rank": args.rank, "alpha": args.alpha, "dropout": args.dropout, "targets": list(targets)}
        S.log("training ended after %d steps (%s), %.1f min" % (step, stop, train_info["train_seconds"] / 60.0))
        save_adapter(model, adapter_dir)
        S.write_json(run_dir / "train.json", dict(info, **train_info))
        S.log("adapter saved in %s" % adapter_dir)
        del opt
        S.free_memory()
        evaluate_now(step, train_info["final_train_loss"], 0.0)

    # final scoring: a small pass, then the first 2,000 of every test set, then the rest
    caps = sorted({min(FIRST, args.n_test), min(QUICK, args.n_test), args.n_test})
    results, stopped = {}, False
    for ci, cap in enumerate(caps):
        b = budget if ci > 0 or budget.left() > 180 else S.Budget(180.0 / 3600.0)  # the first pass always runs
        for h, qt, path, lines in units:
            stem, n_want = str(run_dir / "units" / ("%s_%s" % (h, qt))), min(cap, lines)
            try:
                d = S.read_json(stem + ".json")
                if d.get("complete") and int(d.get("n", 0)) >= n_want:
                    results[(h, qt)] = d
                    continue
            except Exception:
                pass
            if b.expired():
                stopped = True
                break
            queries = S.read_jsonl(path, n=cap)
            recs, complete = S.evaluate(scorer, queries, args.cond, get_meta(h), stem + ".jsonl", b,
                                        tag="%s %s/%s first %d" % (tag, h, qt, n_want))
            res = S.unit_result(recs, len(queries), complete, kind="lora", setting=tag, household=h, qtype=qt, **info)
            S.write_json(stem + ".json", res)
            results[(h, qt)] = res
            m = res["subsets"].get("all", {})
            S.log("%s %s/%s: n %d, Top-1 %s, MRR %s, NLL %s%s" % (tag, h, qt, m.get("n", 0), m.get("top1"), m.get("mrr"), m.get("nll"),
                                                                 "" if complete else "  (stopped early)"))
        done = (not stopped) and cap == caps[-1] and all(
            (h, qt) in results and results[(h, qt)].get("complete") and results[(h, qt)].get("n", 0) >= min(cap, lines)
            for h, qt, _, lines in units)
        S.write_json(final_path, dict(info, hb_final=1, complete=bool(done), train=train_info,
                                      units={"%s_%s" % k: {"n": v.get("n"), "complete": v.get("complete"), "all": v["subsets"].get("all")}
                                             for k, v in results.items()},
                                      written=time.strftime("%Y-%m-%d %H:%M:%S")))
        try:
            S.rebuild_table(out)
        except Exception:
            S.log("WARNING: could not rebuild the table:\n%s" % traceback.format_exc())
        if stopped:
            break
    if scorer.failed:
        S.log("WARNING: %d prompts could not be scored and count as uniform guesses" % scorer.failed)
    S.log("LoRA run %s: %s after %.1f min; results in %s" % (tag, "scoring stopped at the time budget" if stopped else "finished",
                                                           budget.used() / 60.0, run_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
