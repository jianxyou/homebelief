"""Train and evaluate one small model (SPEC 3).

    python -m hb.train_small --data <processed dir> --household A|LOSO-A \
        --cond SELF|HOME|SELF+ACT|HOME+ACT|HOME+AUX --seed 0 --out <HB_RESULTS>/job1/runs \
        --max-hours 1 [--train-days N] [--smoke]

* ``--household A``: train on A's training days, test on A's test days (index vocabulary).
* ``--household LOSO-A``: train on every other household found in ``--data``, test on A; objects,
  locations and activities are embedded through their class names (see hb.models.transformer).
* ``--train-days N``: use only the first N training days (the last 2 of them for validation); the
  baselines of that setting use count tables of the same N days.
* ``--max-hours``: wall-clock budget of the whole run.  When it is used up the training stops, the
  best model so far is evaluated and the result is written with ``"complete": false``.

Outputs (each written to a temporary name, then renamed):

    <out>/<run>.json            config, training curve, metrics on every subset with 95% intervals,
                                activity-inference accuracy for HOME+AUX, wall time
    <out>/../preds/<run>.npz    per-query probabilities over the candidate list (float16), rank of
                                the truth, label and qid, for both test sets
    <out>/baselines_<H>.json    the count baselines of the test household (computed once)
    <out>/../TABLE.md           rebuilt at the end of every run

A run whose JSON exists with ``"complete": true`` is skipped.  Run name:
``<household>_<cond>_s<seed>[_d<N>]``.
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from hb import baselines as B
from hb import metrics as M
from hb.data import homer_plus as hp
from hb.data import queries as Q
from hb.data import tensors as T
from hb.models import transformer as TF

SMOKE_CAPS = {"train": 4000, "val": 500, "test": 300}


def log(msg):
    print("[train_small %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def list_households(data):
    return sorted(d for d in os.listdir(data) if os.path.isfile(os.path.join(data, d, "meta.json")))


def run_name(household, cond, seed, train_days=None):
    return "%s_%s_s%d%s" % (household, cond, seed, "_d%d" % train_days if train_days else "")


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_train_val(data, household, train_days, smoke, hh_row):
    """(fit arrays, val arrays, info) of one training household, with the household row attached."""
    hdir = os.path.join(data, household)
    train, cfg = T.load_tensors(os.path.join(hdir, "tensors_train.npz"))
    info = {"household": household, "data_smoke": bool(cfg.get("data_smoke")), "fingerprint": cfg.get("fingerprint"),
            "n_train_file": int(len(train["target"]))}
    if cfg.get("data_smoke") and not smoke:
        raise SystemExit("ERROR: %s was built from SMOKE data. Run scripts/job0_prepare.sh (without --smoke) first." % hdir)
    if train_days:
        n_days = hp.load_meta(hdir)["n_days"]["train"]
        fit_idx, val_idx = Q.limited_days(n_days, train_days)
        have = set(int(d) for d in cfg.get("days", []))
        if have and not set(fit_idx + val_idx) <= have:
            raise SystemExit("ERROR: --train-days %d needs days %s but tensors_train.npz only holds days up to %d" % (
                train_days, val_idx, max(have)))
        fit = T.take(train, np.flatnonzero(np.isin(train["day"], fit_idx)))
        val = T.take(train, np.flatnonzero(np.isin(train["day"], val_idx)))
        info.update({"fit_days": fit_idx, "val_days": val_idx})
    else:
        fit = train
        val, vcfg = T.load_tensors(os.path.join(hdir, "tensors_val.npz"))
        info.update({"fit_days": cfg.get("days"), "val_days": vcfg.get("days")})
    if smoke:
        fit = T.take(fit, np.arange(min(SMOKE_CAPS["train"], len(fit["target"]))))
        val = T.take(val, np.arange(min(SMOKE_CAPS["val"], len(val["target"]))))
    for part in (fit, val):
        part["hh"] = np.full(len(part["target"]), hh_row, dtype=np.int8)
    info.update({"n_fit": int(len(fit["target"])), "n_val": int(len(val["target"]))})
    return fit, val, info


def load_test(data, household, qtype, smoke, hh_row):
    arrays, cfg = T.load_tensors(os.path.join(data, household, "tensors_test_%s.npz" % qtype))
    if cfg.get("data_smoke") and not smoke:
        raise SystemExit("ERROR: the test tensors of %s were built from SMOKE data. Run scripts/job0_prepare.sh first." % household)
    if smoke:
        arrays = T.take(arrays, np.arange(min(SMOKE_CAPS["test"], len(arrays["target"]))))
    arrays["hh"] = np.full(len(arrays["target"]), hh_row, dtype=np.int8)
    return arrays, cfg


def autocast(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict(model, data, cond, device, amp, batch_size, aux=False):
    """Probabilities over the candidates [N, 25] and, for HOME+AUX, activity-inference counts."""
    model.eval()
    n = int(data["target"].shape[0])
    probs = np.zeros((n, data["cand"].shape[1]), dtype=np.float32)
    none_id = model.none_act_id
    c = {"n": 0, "now_ok": 0, "n_active": 0, "now_ok_active": 0, "tp": 0, "fp": 0, "fn": 0}
    for s in range(0, n, batch_size):
        idx = torch.arange(s, min(n, s + batch_size), device=device)
        batch = TF.make_batch(data, idx, cond)
        with autocast(device, amp):
            scores, h = model(batch)
            aux_out = model.aux_logits(h) if aux else None
        p = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        probs[s:s + p.shape[0]] = p.cpu().numpy()
        if aux:
            now_t, done_t = model.aux_targets(batch)
            now_p = aux_out[0][:, 1:].argmax(dim=-1) + 1
            ok = now_p == now_t
            active = now_t != none_id
            done_p = aux_out[1][:, 1:] > 0
            done_t = done_t[:, 1:] > 0.5
            c["n"] += int(ok.numel())
            c["now_ok"] += int(ok.sum())
            c["n_active"] += int(active.sum())
            c["now_ok_active"] += int((ok & active).sum())
            c["tp"] += int((done_p & done_t).sum())
            c["fp"] += int((done_p & ~done_t).sum())
            c["fn"] += int((~done_p & done_t).sum())
    out = None
    if aux and c["n"]:
        prec = c["tp"] / max(c["tp"] + c["fp"], 1)
        rec = c["tp"] / max(c["tp"] + c["fn"], 1)
        out = {
            "act_now_accuracy": c["now_ok"] / c["n"],
            "act_now_accuracy_when_an_activity_is_running": (c["now_ok_active"] / c["n_active"]) if c["n_active"] else None,
            "frac_queries_with_an_activity_running": c["n_active"] / c["n"],
            "acts_done_micro_f1": (2 * prec * rec / (prec + rec)) if prec + rec > 0 else 0.0,
            "acts_done_precision": prec, "acts_done_recall": rec, "n": c["n"],
        }
    return probs, out


def val_scores(probs, arrays):
    label = arrays["label"]
    mask = arrays["cand"] >= 0
    rank = M.rank_of_truth(probs, mask, label)
    nll = M.nll_of_truth(probs, label)
    cov = rank > 0
    return (float(np.nanmean(nll[cov])) if cov.any() else float("inf")), float((rank == 1).mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train one small model (SPEC 3)")
    ap.add_argument("--data", required=True, help="processed directory (contains A/, B/, C/)")
    ap.add_argument("--household", required=True, help="A, B, C or LOSO-A, LOSO-B, LOSO-C")
    ap.add_argument("--cond", required=True, choices=TF.CONDITIONS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="runs directory, e.g. <HB_RESULTS>/job1/runs")
    ap.add_argument("--preds", default=None, help="per-query predictions (default: <out>/../preds)")
    ap.add_argument("--max-hours", type=float, default=1.0)
    ap.add_argument("--train-days", type=int, default=0, help="use only the first N training days")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=10, help="evaluations without a better validation NLL")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="auto", help="auto (cuda if available, else cpu), cuda or cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no-table", action="store_true")
    args = ap.parse_args(argv)
    t_start = time.time()
    budget = max(args.max_hours, 0.0) * 3600.0
    if args.smoke:      # tiny: a few seconds per run on a CPU
        args.steps, args.batch, args.eval_every, args.warmup, args.n_boot = min(args.steps, 30), 32, 15, 5, 50
        args.threads = max(args.threads, 4)
    train_days = args.train_days or None

    loso = args.household.startswith("LOSO-")
    test_h = args.household[5:] if loso else args.household
    name = run_name(args.household, args.cond, args.seed, train_days)
    out_json = os.path.join(args.out, name + ".json")
    preds_dir = args.preds or B.default_preds_dir(args.out)
    old = read_json(out_json)
    if old is not None and not args.force and old.get("complete") and (args.smoke or not old.get("smoke")):
        log("%s is finished (%s), skipping" % (name, out_json))
        return 0
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)

    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    log("run %s | device %s%s | amp %s | budget %.2f h" % (
        name, device, " (%s)" % torch.cuda.get_device_name(0) if device.type == "cuda" else "", amp, args.max_hours))

    # ---- data ---------------------------------------------------------------------------------
    present = list_households(args.data)
    if test_h not in present:
        raise SystemExit("ERROR: household %s not found in %s (found: %s)" % (test_h, args.data, present))
    if loso:
        train_hs = [h for h in present if h != test_h]
        if not train_hs:
            raise SystemExit("ERROR: leave-one-household-out needs at least two households in %s" % args.data)
        metas = dict((h, hp.load_meta(os.path.join(args.data, h))) for h in present)
        vocab = TF.Vocab(metas, "class")
    else:
        train_hs = [test_h]
        vocab = TF.Vocab({test_h: hp.load_meta(os.path.join(args.data, test_h))}, "index")
    fits, vals, infos = [], [], []
    for h in train_hs:
        fit, val, info = load_train_val(args.data, h, train_days, args.smoke, vocab.row[h])
        fits.append(fit)
        vals.append(val)
        infos.append(info)
    fit_np = T.concat(fits) if len(fits) > 1 else fits[0]
    val_np = T.concat(vals) if len(vals) > 1 else vals[0]
    tests_np, test_cfgs = {}, {}
    for qtype in Q.TEST_SETS:
        tests_np[qtype], test_cfgs[qtype] = load_test(args.data, test_h, qtype, args.smoke, vocab.row[test_h])
    n_fit = int(len(fit_np["target"]))
    if n_fit == 0 or len(val_np["target"]) == 0:
        raise SystemExit("ERROR: no training or validation query (train households %s, train days %s)" % (train_hs, train_days))
    train = TF.to_device(fit_np, device)
    val = TF.to_device(val_np, device)
    tests = dict((q, TF.to_device(a, device)) for q, a in tests_np.items())
    log("data: %d train / %d val queries from %s | test %s: %s | vocab %s" % (
        n_fit, len(val_np["target"]), train_hs, test_h,
        ", ".join("%d %s" % (len(a["target"]), q) for q, a in tests_np.items()), vocab.sizes()))

    # ---- baselines of the test household (once) -------------------------------------------------
    try:
        B.ensure_baselines(args.data, test_h, args.out, args.n_boot, args.smoke,
                           SMOKE_CAPS["test"] if args.smoke else None, None if loso else train_days, preds_dir, log)
    except Exception as e:      # never lose a training run because of the baselines
        log("WARNING: baselines failed: %r" % (e,))

    # ---- model ----------------------------------------------------------------------------------
    flags = TF.cond_flags(args.cond)
    model = TF.HomeBeliefModel(vocab, args.width, args.layers, args.heads, args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / float(max(1, args.warmup))
        frac = (step - args.warmup) / float(max(1, args.steps - args.warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, frac)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = make_scaler(amp)
    eval_bs = 2048 if device.type == "cuda" else 256
    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.seed)

    # ---- training -------------------------------------------------------------------------------
    reserve = min(240.0, 0.15 * budget)
    history = []
    best = {"nll": float("inf"), "step": 0, "state": None, "top1": None}
    bad = 0
    stopped = "max_steps"
    step = 0
    run_loss, run_n = 0.0, 0
    perm = torch.randperm(n_fit, generator=gen).to(device)
    pos = 0
    t_train = time.time()
    step_seconds = 0.0
    model.train()
    while step < args.steps:
        if time.time() - t_start > budget - reserve:
            stopped = "max_hours"
            break
        if pos + args.batch > n_fit:
            perm = torch.randperm(n_fit, generator=gen).to(device)
            pos = 0
        idx = perm[pos:pos + args.batch]
        pos += args.batch
        t_step = time.time()
        batch = TF.make_batch(train, idx, args.cond)
        with autocast(device, amp):
            scores, h = model(batch)
            loss = TF.location_loss(scores, batch["label"])
            if flags["aux"]:
                now_logits, done_logits = model.aux_logits(h)
                now_t, done_t = model.aux_targets(batch)
                loss = loss + args.aux_weight * (F.cross_entropy(now_logits[:, 1:], now_t - 1)
                                                 + F.binary_cross_entropy_with_logits(done_logits[:, 1:], done_t[:, 1:]))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        run_loss += float(loss.detach())
        run_n += 1
        step_seconds += time.time() - t_step
        if step % args.eval_every == 0 or step == args.steps:
            probs, _ = predict(model, val, args.cond, device, amp, eval_bs)
            nll, top1 = val_scores(probs, val_np)
            model.train()
            history.append({"step": step, "train_loss": round(run_loss / max(run_n, 1), 5), "val_nll": round(nll, 5),
                            "val_top1": round(top1, 5), "seconds": round(time.time() - t_train, 1)})
            log("step %6d | train loss %.4f | val nll %.4f top1 %.4f | %.1f ms/step | %.0fs" % (
                step, run_loss / max(run_n, 1), nll, top1, 1000.0 * step_seconds / step, time.time() - t_train))
            run_loss, run_n = 0.0, 0
            if nll < best["nll"] - 1e-5:
                best.update({"nll": nll, "step": step, "top1": top1, "state": copy.deepcopy(model.state_dict())})
                bad = 0
            else:
                bad += 1
                if bad >= args.patience:
                    stopped = "early_stop"
                    break
    train_seconds = time.time() - t_train
    if best["state"] is None:
        # the budget ended before the first validation: evaluate what we have, but flag it
        probs, _ = predict(model, val, args.cond, device, amp, eval_bs)
        nll, top1 = val_scores(probs, val_np)
        best.update({"nll": nll, "step": step, "top1": top1})
    else:
        model.load_state_dict(best["state"])
    complete = stopped in ("early_stop", "max_steps")
    log("training stopped (%s) at step %d; best step %d, val nll %.4f" % (stopped, step, best["step"], best["nll"]))

    # ---- test -----------------------------------------------------------------------------------
    hh_none = Q.get_household(args.data, test_h).none_act
    metrics, aux_metrics, preds = {}, {}, {}
    for qtype in Q.TEST_SETS:
        arrays = tests_np[qtype]
        probs, aux_out = predict(model, tests[qtype], args.cond, device, amp, eval_bs, aux=flags["aux"])
        label = arrays["label"]
        rank = M.rank_of_truth(probs, arrays["cand"] >= 0, label)
        nll = M.nll_of_truth(probs, label)
        metrics[qtype] = M.all_subsets(rank, nll, arrays, hh_none, args.n_boot, seed=0)
        away = M.add_auc_away(metrics[qtype], probs, arrays, hh_none)
        preds["%s_p_usual" % qtype] = (1.0 - away).astype(np.float16)
        if aux_out is not None:
            aux_metrics[qtype] = aux_out
        preds["%s_probs" % qtype] = probs.astype(np.float16)
        preds["%s_rank" % qtype] = rank.astype(np.int8)
        preds["%s_label" % qtype] = label.astype(np.int8)
        for key in B.PRED_EXTRA:
            preds["%s_%s" % (qtype, key)] = arrays[key]
        if "qid" in arrays:
            preds["%s_qid" % qtype] = arrays["qid"]

    result = {
        "kind": "run", "name": name, "household": args.household, "test_household": test_h, "loso": loso,
        "train_households": train_hs, "cond": args.cond, "seed": args.seed, "train_days": train_days,
        "smoke": bool(args.smoke), "complete": bool(complete),
        "config": {
            "args": dict((k, v) for k, v in vars(args).items()), "n_params": int(n_params), "vocab": vocab.sizes(),
            "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "amp": bool(amp), "torch": torch.__version__, "numpy": np.__version__,
            "train_data": infos,
            "test_sets": dict((q, {"n": int(len(tests_np[q]["target"])), "jsonl_sha1": test_cfgs[q].get("jsonl_sha1"),
                                   "coverage": float((tests_np[q]["label"] >= 0).mean()),
                                   "mean_candidates": float(tests_np[q]["n_cand"].mean()),
                                   "frac_single_candidate": float((tests_np[q]["n_cand"] == 1).mean())})
                              for q in tests_np),
        },
        "train": {
            "steps": step, "stopped": stopped, "best_step": best["step"], "best_val_nll": best["nll"],
            "best_val_top1": best["top1"], "seconds": round(train_seconds, 1),
            "seconds_per_step": round(step_seconds / step, 5) if step else None, "history": history,
        },
        "metrics": metrics,
        "aux": aux_metrics or None,
        "preds_file": os.path.join(os.path.basename(preds_dir), name + ".npz"),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    # keep a longer earlier attempt if this one was cut short even earlier
    if (not complete and old is not None and not args.force and (args.smoke or not old.get("smoke"))
            and (old.get("train") or {}).get("steps", 0) >= step):
        log("an earlier partial result trained longer (%d steps); keeping it" % old["train"]["steps"])
    else:
        hp.atomic_savez(os.path.join(preds_dir, name + ".npz"), preds)
        result["wall_seconds"] = round(time.time() - t_start, 1)
        hp.atomic_write_json(out_json, result)
        log("wrote %s (%.0fs)" % (out_json, result["wall_seconds"]))
    if not args.no_table:
        try:
            from hb import make_table
            make_table.build(args.out)
        except Exception as e:  # a table problem must never fail a finished run
            log("WARNING: TABLE.md not rebuilt: %r" % (e,))
    return 0


if __name__ == "__main__":
    sys.exit(main())
