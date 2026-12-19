"""Scoring an LLM on home-belief queries (docs/SPEC.md section 4).

One forward pass per prompt. The logits of the candidate letters at the position right after the
chat template's generation prompt (thinking disabled when the template supports it) give a
distribution over the candidates, so Top-1, MRR and NLL are computed as for the small models.

Also here, because zeroshot.py and lora.py share them: the time budget, the metrics with the
SPEC 6b convention, JSON helpers, the per-unit evaluation loop and the results table.

    python -m hb.llm.score --check Qwen/Qwen3-8B Qwen/Qwen3-32B   # tokenizer-only start-up checks
    python -m hb.llm.score --table results/job2                     # rebuild results/job2/TABLE.md
"""
import argparse
import contextlib
import gc
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import text as T

QTYPES = ("missing", "any")  # evaluation order: the query type the claim rests on comes first
FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
DEFAULT_SMOKE_MODEL = "Qwen/Qwen3-0.6B"

# Short prompts used only for the start-up checks.
PROBES = (
    "Where is the mug now?\nA. cupboard  B. sink  C. table\nAnswer with one letter.",
    "I am a robot in a home.\nHome A. Now 08:32.\nWhat I saw today:\n"
    "- 06:40 looked at: cupboard, sink, table. mug: seen at cupboard.\n"
    "- 08:32 (now) looked at: table, sink. mug: not seen.\n"
    "Where is the mug now?\nA. cupboard  B. dishwasher\nAnswer with one letter.",
    "Home B. Now 19:05.\nWhere is the book now?\nA. sofa  B. desk  C. bed  D. shelf\nAnswer with one letter.",
)


def log(*parts):
    print(time.strftime("[%m-%d %H:%M:%S]"), *parts, flush=True)


# --------------------------------------------------------------------------------------
# time budget


class Budget:
    """Wall-clock budget: `max_hours` from now, cut short by an absolute deadline if one is given."""

    def __init__(self, max_hours, deadline_epoch=0.0):
        self.t0 = time.time()
        self.end = self.t0 + max(0.0, float(max_hours)) * 3600.0
        if deadline_epoch and float(deadline_epoch) > 0:
            self.end = min(self.end, float(deadline_epoch))
        self.stop_reason = ""

    def total(self):
        return max(0.0, self.end - self.t0)

    def used(self):
        return time.time() - self.t0

    def left(self):
        return self.end - time.time()

    def expired(self):
        return time.time() >= self.end

    def stop_now(self, reason):
        self.end = min(self.end, time.time())
        self.stop_reason = self.stop_reason or reason

    def stop_on_sigterm(self):
        """SIGTERM (the scheduler taking the node back) counts as 'budget used up': every loop stops
        at its next check and the partial results are written."""

        def handler(signum, frame):
            self.stop_now("SIGTERM")

        try:
            signal.signal(signal.SIGTERM, handler)
        except (ValueError, OSError):  # not in the main thread
            pass


# --------------------------------------------------------------------------------------
# files


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    """Atomic: a reader never sees a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def read_jsonl(path, n=None, pick=None):
    """Parsed lines of a JSONL file: the first n (all if None), or those whose 0-based line number
    is in `pick`. Blank and broken lines (a file cut off in mid-write) are skipped."""
    out, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if pick is not None and i not in pick:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                bad += 1
                continue
            if pick is None and n is not None and len(out) >= n:
                break
    if bad:
        log("WARNING: skipped %d unreadable line(s) in %s" % (bad, path))
    return out


def count_lines(path):
    n = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            n += block.count(b"\n")
    return n


def open_append(path):
    """Open for appending; if the file ends in a half-written line, start a new line first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    need_newline = False
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            need_newline = f.read(1) != b"\n"
    f = open(path, "a", encoding="utf-8")
    if need_newline:
        f.write("\n")
    return f


def slug(name):
    """'Qwen/Qwen3-8B' -> 'Qwen3-8B'; 'HOME+ACT' -> 'HOME_ACT' (safe in file names)."""
    return str(name).rstrip("/").split("/")[-1].replace("+", "_").replace(" ", "_")


def load_meta(household_dir):
    path = Path(household_dir) / "meta.json"
    meta = read_json(path)
    for key in ("objects", "locations"):
        if not isinstance(meta.get(key), list) or not meta[key]:
            raise RuntimeError("%s has no list %r (SPEC 6b)" % (path, key))
    return meta


def query_file(data, household, name):
    """name: 'test_any', 'test_missing' or 'train'."""
    return Path(data) / household / ("queries_%s.jsonl" % name)


QTYPE_ORDER = ("balanced", "any", "missing")


def test_qtypes(data, household):
    """Query types that have a test file for this household (queries_test_<qtype>.jsonl), in the
    order they are evaluated: balanced first if present, then any, then missing, then the rest."""
    found = [p.name[len("queries_test_") : -len(".jsonl")] for p in (Path(data) / household).glob("queries_test_*.jsonl")]
    rank = {q: k for k, q in enumerate(QTYPE_ORDER)}
    return sorted(found, key=lambda q: (rank.get(q, len(rank)), q))


def default_data_dir():
    return str(Path(os.environ.get("HB_DATA", "data")) / "processed" / "homer_plus")


def default_results_dir(smoke):
    return str(Path(os.environ.get("HB_RESULTS", "results")) / ("job2_smoke" if smoke else "job2"))


def smoke_model():
    return os.environ.get("SMOKE_MODEL") or DEFAULT_SMOKE_MODEL


def make_fixture_data(dst, households=("A", "B", "C")):
    """Write tests/fixtures as a tiny processed-data directory (SPEC 6b layout), the same home under
    each household name. Used by --smoke when no prepared data exists, and by the tests."""
    meta = read_json(FIXTURE_DIR / "meta_tiny.json")
    queries = read_jsonl(FIXTURE_DIR / "queries_tiny.jsonl")
    n_obj, n_loc = len(meta["objects"]), len(meta["locations"])
    usual = np.asarray(meta["usual_location"], dtype=np.int16)
    for h_idx, h in enumerate(households):
        d = Path(dst) / h
        d.mkdir(parents=True, exist_ok=True)
        write_json(d / "meta.json", meta)
        mine = [dict(q, household=h, qid=h + q["qid"][1:]) for q in queries]
        files = {
            "queries_test_any.jsonl": [q for q in mine if q["qtype"] == "any"],
            "queries_test_missing.jsonl": [q for q in mine if q["qtype"] == "missing"],
            "queries_train.jsonl": [dict(q, split="train", qid=q["qid"].replace("-test-", "-train-")) for q in mine],
        }
        for name, rows in files.items():
            write_text(d / name, "".join(json.dumps(q) + "\n" for q in rows))
        # training days: every object at its usual place, dynamic ones wander a little
        rng = np.random.default_rng(100 + h_idx)
        arrays = {}
        for day in range(int(meta.get("n_days", {}).get("train", 3))):
            times = np.concatenate([[360.0], np.sort(rng.uniform(360.0, 1440.0, size=14))]).astype(np.float32)
            loc = np.tile(usual, (len(times), 1))
            for o in meta["dynamic_objects"]:
                start = int(rng.integers(1, len(times) - 2))
                loc[start : start + int(rng.integers(1, 6)), o] = int(rng.integers(0, n_loc))
            assert loc.shape == (len(times), n_obj)
            arrays["day%03d_times" % day] = times
            arrays["day%03d_loc" % day] = loc.astype(np.int16)
            arrays["day%03d_act_coarse" % day] = np.zeros(len(times), dtype=np.int16)
            arrays["day%03d_act_fine" % day] = np.zeros(len(times), dtype=np.int16)
        np.savez(d / "train.npz", **arrays)
    return str(dst)


def resolve_data(data, households, smoke, scratch):
    """Data directory and the households that exist in it. In smoke mode a missing household is
    dropped, and if nothing is prepared the test fixture is used (written under `scratch`)."""
    data = data or default_data_dir()
    have = [h for h in households if (Path(data) / h / "meta.json").exists()]
    if len(have) == len(households) or not smoke:
        return data, list(households)
    if have:
        log("SMOKE: households %s not prepared in %s; using %s" % (sorted(set(households) - set(have)), data, have))
        return data, have
    fixture = make_fixture_data(Path(scratch) / "fixture_data", households)
    log("SMOKE: no prepared data in %s; using the test fixture at %s" % (data, fixture))
    return fixture, list(households)


# --------------------------------------------------------------------------------------
# metrics (SPEC 6b: truth not among the candidates -> Top-1 0, reciprocal rank 0, no NLL term)


def metrics(recs, boot=2000):
    """recs: dicts with 'probs' (over the candidates) and 'truth_idx' (-1: truth is not a candidate)."""
    n = len(recs)
    if n == 0:
        return {"n": 0}
    hit, rr, nll = np.zeros(n), np.zeros(n), []
    for k, r in enumerate(recs):
        p, ti = r.get("probs") or [], r.get("truth_idx", -1)
        if ti is None or ti < 0 or ti >= len(p):
            continue
        pt = float(p[ti])
        # rank of the truth; among equal probabilities the earlier candidate ranks higher (as argmax does)
        rank = 1 + sum(1 for j, x in enumerate(p) if x > pt or (x == pt and j < ti))
        hit[k] = 1.0 if rank == 1 else 0.0
        rr[k] = 1.0 / rank
        nll.append(-math.log(max(pt, 1e-12)))
    covered = len(nll)
    top1 = float(hit.mean())
    draws = np.random.default_rng(0).binomial(n, top1, boot) / n  # bootstrap over queries of a 0/1 mean
    return {
        "n": n,
        "n_covered": covered,
        "coverage": covered / n,
        "top1": top1,
        "mrr": float(rr.mean()),
        "nll": float(np.mean(nll)) if covered else None,
        "top1_covered": float(hit.sum() / covered) if covered else None,
        "top1_ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "auc_away": auc_away(recs),
    }


def auc_away(recs):
    """AUC of the score 1 - P(usual place) for the label 'the object is not at its usual place'
    (None when one of the two classes is empty). Over the queries whose truth and usual place are candidates."""
    rows = [r for r in recs if (r.get("usual_idx", -1) or 0) >= 0 and r.get("usual_idx") is not None
            and r.get("truth_idx", -1) >= 0 and len(r.get("probs") or []) > r["usual_idx"]]
    score = np.array([1.0 - float(r["probs"][r["usual_idx"]]) for r in rows])
    away = np.array([r["truth_idx"] != r["usual_idx"] for r in rows], dtype=bool)
    n1, n0 = int(away.sum()), int((~away).sum())
    if n1 == 0 or n0 == 0:
        return None
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]  # average rank among ties
    return float((ranks[away].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def subset_metrics(recs):
    subsets = {"all": recs, "moved_since_last_seen": [r for r in recs if r.get("moved_since_last_seen")]}
    for p in sorted({r["p_glimpse"] for r in recs if r.get("p_glimpse") is not None}):
        subsets["p_glimpse=%g" % p] = [r for r in recs if r.get("p_glimpse") == p]
    subsets["act_now_not_none"] = [r for r in recs if r.get("act_now_none") is False]
    return {name: metrics(rows) for name, rows in subsets.items()}


def make_record(query, probs, n_tok=0):
    """What is kept per query: enough to recompute every metric and subset later."""
    flags = query.get("flags") or {}
    return {
        "qid": query["qid"],
        "truth_idx": T.truth_index(query),
        "usual_idx": T.candidates(query).index(query["usual"]) if query.get("usual") in T.candidates(query) else -1,
        "probs": [float("%.5g" % float(x)) for x in probs],
        "p_glimpse": query.get("p_glimpse"),
        "moved_since_last_seen": bool(flags.get("moved_since_last_seen", False)),
        "moved_from_usual": bool(flags.get("moved_from_usual", False)),
        "act_now_none": T.is_none_activity(query.get("act_now")),
        "n_tok": int(n_tok),
    }


def unit_result(recs, n_requested, complete, **info):
    """The JSON written per (model, condition, household, query type)."""
    toks = [r["n_tok"] for r in recs if r.get("n_tok")]
    out = {"hb_unit": 1}
    out.update(info)
    out.update(
        {
            "n_requested": int(n_requested),
            "n": len(recs),
            "complete": bool(complete),
            "prompt_tokens_mean": float(np.mean(toks)) if toks else None,
            "prompt_tokens_max": int(max(toks)) if toks else None,
            "subsets": subset_metrics(recs),
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    return out


# --------------------------------------------------------------------------------------
# tokenizer, model, batches


def _cache_hint(name, err):
    return (
        "Could not load %r: %r\n  HF_HOME=%s HF_HUB_OFFLINE=%s\n"
        "  If the model is not in the cache, run scripts/prefetch_models.sh on a machine with internet."
        % (name, err, os.environ.get("HF_HOME"), os.environ.get("HF_HUB_OFFLINE"))
    )


def load_tokenizer(name):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception as err:
        raise RuntimeError(_cache_hint(name, err)) from err


def pick_device(device="auto"):
    """'cuda:0' (the single GPU the queue made visible) or 'cpu'. Never MPS."""
    if device == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda:0"
    if device == "cuda":
        raise RuntimeError(
            "--device cuda, but torch sees no GPU (CUDA_VISIBLE_DEVICES=%r)" % os.environ.get("CUDA_VISIBLE_DEVICES")
        )
    return "cpu"


def limit_cpu_threads(cap=8):
    try:
        n = len(os.sched_getaffinity(0))
    except Exception:
        n = os.cpu_count() or 1
    try:
        torch.set_num_threads(max(1, min(cap, n)))
    except Exception:
        pass


def is_oom(err):
    oom_type = getattr(torch, "OutOfMemoryError", None) or getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(err, oom_type):
        return True
    return isinstance(err, RuntimeError) and "out of memory" in str(err).lower()


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def load_model(name, device):
    """bf16 on the GPU (placed there by device_map), float32 on CPU."""
    from transformers import AutoModelForCausalLM

    cuda = device.startswith("cuda")
    dtype = torch.bfloat16 if cuda else torch.float32
    # `dtype` is the current keyword, `torch_dtype` the old one; device_map needs accelerate
    attempts = [(key, dm) for dm in ((True, False) if cuda else (False,)) for key in ("dtype", "torch_dtype")]
    model, last = None, None
    for key, use_device_map in attempts:
        kwargs = {key: dtype}
        if use_device_map:
            kwargs["device_map"] = {"": 0}
        try:
            model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
            break
        except (TypeError, ImportError, ValueError) as err:
            last = err
            log("  from_pretrained(%s) did not work (%r); trying another way" % (", ".join(sorted(kwargs)), err))
            free_memory()
        except OSError as err:
            raise RuntimeError(_cache_hint(name, err)) from err
    if model is None:
        raise RuntimeError("could not load %r: %r" % (name, last)) from last
    first = next(model.parameters())
    if cuda and first.device.type != "cuda":
        model = model.to(device)
    if first.dtype != dtype:
        model = model.to(dtype)
    model.eval()
    return model


def letter_token_ids(tok, prompt):
    """Token id of each letter A..Y as the first token after the generation prompt.
    Raises with a clear message unless every letter is exactly one token."""
    base = list(tok(prompt, add_special_tokens=False)["input_ids"])
    ids, problems = [], []
    for ch in T.LETTERS:
        alone = list(tok(ch, add_special_tokens=False)["input_ids"])
        full = list(tok(prompt + ch, add_special_tokens=False)["input_ids"])
        if len(alone) != 1:
            problems.append("%r on its own is %d tokens" % (ch, len(alone)))
        if len(full) != len(base) + 1 or full[: len(base)] != base:
            problems.append("%r after the generation prompt is not exactly one extra token" % ch)
        else:
            ids.append(int(full[-1]))
    if not problems and len(set(ids)) != len(T.LETTERS):
        problems.append("two letters share one token id")
    if problems:
        raise RuntimeError(
            "Letter check failed: scoring needs every letter A to Y to be a single token for this tokenizer, "
            "but " + "; ".join(problems[:8])
        )
    return ids


def plan_batches(lengths, max_tokens, max_batch, equal_only=False):
    """Indices grouped into batches, longest prompts first. A batch holds at most `max_batch`
    prompts and at most `max_tokens` padded tokens (rows x longest row); a prompt longer than
    `max_tokens` goes alone. With equal_only, a batch only holds prompts of one length (no padding)."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, i = [], 0
    while i < len(order):
        longest = max(1, lengths[order[i]])
        size = max(1, min(int(max_batch), int(max_tokens) // longest))
        j = min(len(order), i + size)
        if equal_only:
            j = i + 1
            while j < min(len(order), i + size) and lengths[order[j]] == longest:
                j += 1
        out.append(order[i:j])
        i = j
    return out


def pad_left(seqs, pad_id, device="cpu"):
    """Left-padded input_ids and attention_mask: the last column is every prompt's last token."""
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for r, s in enumerate(seqs):
        k = len(s)
        if k == 0:
            raise ValueError("empty prompt")
        ids[r, width - k :] = torch.as_tensor(np.asarray(s), dtype=torch.long)
        mask[r, width - k :] = 1
    return ids.to(device), mask.to(device)


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    p = np.exp(x)
    return p / p.sum()


# --------------------------------------------------------------------------------------
# the scorer


class Scorer:
    """Tokenizer + model + the forward pass that reads the letter logits.

    max_tokens bounds a batch by its padded size (rows x longest row); it is halved when the GPU
    runs out of memory and scoring goes on.
    """

    def __init__(self, model_name, device="auto", max_tokens=0, max_batch=256, with_model=True):
        self.name = model_name
        self.tok = load_tokenizer(model_name)
        self._init_template()
        self.letter_ids = letter_token_ids(self.tok, self.prompt_text([{"role": "user", "content": PROBES[0]}]))
        pad = self.tok.pad_token_id
        if pad is None:
            pad = self.tok.eos_token_id
        self.pad_id = int(pad) if pad is not None else 0
        tail = self.prompt_text([{"role": "user", "content": "x"}]).split("x")[-1]
        log(
            "tokenizer %s: letters A-Y are single tokens (A=%d); thinking switch %s; prompt ends with %r"
            % (model_name, self.letter_ids[0], "works" if self.thinking_switch else "has no effect", tail)
        )
        self.model = self.hf_model = None
        self.failed = 0
        if not with_model:
            return
        self.device = pick_device(device)
        self.cuda = self.device.startswith("cuda")
        if not self.cuda:
            limit_cpu_threads()
        t0 = time.time()
        self.model = self.hf_model = load_model(model_name, self.device)
        self.max_tokens = int(max_tokens) if max_tokens else (48000 if self.cuda else 4000)
        self.max_batch = int(max_batch)
        self.equal_only = False
        self._letter_index = torch.tensor(self.letter_ids, dtype=torch.long, device=self.device)
        self._kw, self._use_head, self._from_head = {}, False, False
        self._install_head_hook()
        n_par = sum(p.numel() for p in self.model.parameters())
        log(
            "model %s: %.2fB parameters, %s on %s%s, loaded in %.0f s"
            % (
                model_name,
                n_par / 1e9,
                str(next(self.model.parameters()).dtype).replace("torch.", ""),
                self.device,
                " (%s, %.0f GB)" % (torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30)
                if self.cuda
                else "",
                time.time() - t0,
            )
        )
        self.self_check()

    # ---- prompts

    def _init_template(self):
        tok, msgs = self.tok, [{"role": "user", "content": PROBES[0]}]
        try:
            with_switch = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            self._tmpl_kw = {"enable_thinking": False}
        except Exception:
            self._tmpl_kw = {}  # this template rejects the argument
            try:
                with_switch = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception as err:
                raise RuntimeError("the tokenizer of %r has no usable chat template: %r" % (self.name, err)) from err
        if not isinstance(with_switch, str):
            raise RuntimeError("apply_chat_template(tokenize=False) did not return a string for %r" % self.name)
        self.thinking_switch = False
        if self._tmpl_kw:
            try:
                plain = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                self.thinking_switch = plain != with_switch
            except Exception:
                pass

    def prompt_text(self, messages):
        """Chat messages -> prompt string that ends where the answer letter is expected."""
        s = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **self._tmpl_kw)
        if s.rstrip().endswith("<think>"):  # a template that always opens a thinking block: close it
            s = s.rstrip() + "\n\n</think>\n\n"
        return s

    def encode(self, messages_list):
        """Token ids (int32 arrays) of the prompts, generation prompt included."""
        texts = [self.prompt_text(m) for m in messages_list]
        out = []
        for a in range(0, len(texts), 256):
            # the chat template already wrote the special tokens
            for ids in self.tok(texts[a : a + 256], add_special_tokens=False)["input_ids"]:
                out.append(np.asarray(ids, dtype=np.int32))
        return out

    # ---- forward

    def set_model(self, model):
        """Use a wrapped model (LoRA) for the forward pass; the checks are run again on it."""
        self.model = model
        self.self_check()

    def autocast(self):
        if self.cuda:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def eval_mode(self):
        was_training = self.model.training
        self.model.eval()
        try:
            yield
        finally:
            self.model.train(was_training)

    def _install_head_hook(self):
        """Remember the input of the output layer, so that the 25 letter logits can be computed in
        float32 (bf16 logits come in steps of up to 0.25, which blurs close candidates)."""
        self._head, self._grab = None, None
        try:
            head = self.hf_model.get_output_embeddings()
            if head is None or getattr(head, "weight", None) is None or head.weight.dim() != 2:
                return

            def hook(module, args, kwargs=None):
                self._grab = args[0] if args else (kwargs or {}).get("input")

            try:
                head.register_forward_pre_hook(hook, with_kwargs=True)
            except TypeError:
                head.register_forward_pre_hook(hook)
            self._head = head
        except Exception as err:
            log("  note: no hook on the output layer (%r); using the model's own logits" % (err,))

    def _forward(self, input_ids, attention_mask):
        self._grab = None
        with self.autocast():
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, **self._kw)
        grab, self._grab = self._grab, None
        return out.logits, grab

    def next_token_logits(self, input_ids, attention_mask):
        """[B, V] float32 next-token logits at the last position. Keeps the graph (training loss)."""
        logits, _ = self._forward(input_ids, attention_mask)
        return logits[:, -1, :].float()

    def letter_logits(self, input_ids, attention_mask):
        """[B, 25] float32 logits of the letters A..Y at the last position."""
        logits, grab = self._forward(input_ids, attention_mask)
        self._from_head = False
        if self._use_head and grab is not None and grab.dim() == 3:
            head = self._head
            out = grab[:, -1, :].float() @ head.weight[self._letter_index].float().t()
            if getattr(head, "bias", None) is not None:
                out = out + head.bias[self._letter_index].float()
            self._from_head = True
            return out
        return logits[:, -1, :].index_select(-1, self._letter_index).float()

    def self_check(self):
        """On a few probe prompts: pick the cheapest forward that reproduces the plain one, and
        verify that left padding does not change the result. Never fatal unless the plain forward fails."""
        tol = 1.0 if self.cuda else 0.02
        seqs = self.encode([[{"role": "user", "content": p}] for p in PROBES])
        ids, mask = pad_left(seqs, self.pad_id, self.device)
        with torch.no_grad(), self.eval_mode():
            self._kw, self._use_head = {}, False
            ref = self.letter_logits(ids, mask)
            if not bool(torch.isfinite(ref).all()):
                raise RuntimeError("the model returns non-finite logits on a plain batch")
            # 1. do not compute the logits of the other positions when the model allows it
            for kw in ({"logits_to_keep": 1, "use_cache": False}, {"use_cache": False}):
                self._kw = kw
                try:
                    got = self.letter_logits(ids, mask)
                    if got.shape == ref.shape and float((got - ref).abs().max()) <= tol:
                        break
                except Exception:
                    pass
                self._kw = {}
            # 2. letter logits in float32 from the input of the output layer
            if self._head is not None:
                self._use_head = True
                try:
                    got = self.letter_logits(ids, mask)
                    ok = self._from_head and got.shape == ref.shape and float((got - ref).abs().max()) <= tol
                except Exception:
                    ok = False
                self._use_head = bool(ok)
            # 3. batched with left padding against one prompt at a time
            batched, worst = self.letter_logits(ids, mask), 0.0
            for r, s in enumerate(seqs):
                one_ids, one_mask = pad_left([s], self.pad_id, self.device)
                worst = max(worst, float((self.letter_logits(one_ids, one_mask)[0] - batched[r]).abs().max()))
            finite = bool(torch.isfinite(batched).all()) and math.isfinite(worst)
        self.equal_only = (not finite) or worst > 3 * tol
        log(
            "forward check: extra arguments %s; letter logits from %s; batched vs single max diff %.4f%s"
            % (
                self._kw or "none",
                "the output layer's input (float32)" if self._use_head else "the model's logits",
                worst,
                "  WARNING: padding changes the result, batching only prompts of equal length"
                if self.equal_only
                else ("  (note: larger than expected)" if worst > tol else ""),
            )
        )

    # ---- scoring

    def _letters(self, seqs):
        ids, mask = pad_left(seqs, self.pad_id, self.device)
        with torch.no_grad():
            return self.letter_logits(ids, mask).cpu().numpy().astype(np.float64)

    def iter_scores(self, seqs, n_cands, budget=None):
        """Yield (index, probabilities over the first n_cands[index] letters) as batches finish
        (not in input order). Halves the batch on out-of-memory and continues. Returns early,
        without error, when the budget expires."""
        lengths = [len(s) for s in seqs]

        def plan(indices):
            groups = plan_batches([lengths[i] for i in indices], self.max_tokens, self.max_batch, self.equal_only)
            return [[indices[j] for j in g] for g in groups]

        pending = plan(list(range(len(seqs))))
        while pending:
            if budget is not None and budget.expired():
                return
            batch = pending.pop(0)
            logits = None
            try:
                logits = self._letters([seqs[i] for i in batch])
            except Exception as err:
                if not is_oom(err):
                    raise
            if logits is None:  # out of memory: free, halve, go on
                free_memory()
                longest = max(lengths[i] for i in batch)
                if len(batch) == 1:
                    self.failed += 1
                    log("WARNING: a single prompt of %d tokens does not fit in memory; scored as uniform" % longest)
                    yield batch[0], np.full(n_cands[batch[0]], 1.0 / max(1, n_cands[batch[0]]))
                    continue
                self.max_tokens = max(longest, (len(batch) * longest) // 2)
                log("out of memory on %d x %d tokens: batches now hold at most %d tokens" % (len(batch), longest, self.max_tokens))
                pending = plan(batch + [i for g in pending for i in g])
                continue
            for row, i in enumerate(batch):
                x = logits[row, : n_cands[i]]
                if not np.all(np.isfinite(x)):
                    self.failed += 1
                    x = np.zeros(n_cands[i])
                yield i, softmax(x)

    def score(self, seqs, n_cands):
        """Probabilities for every prompt, in input order."""
        out = [None] * len(seqs)
        with self.eval_mode():
            for i, p in self.iter_scores(seqs, n_cands):
                out[i] = p
        return out


# --------------------------------------------------------------------------------------
# evaluation of one unit = (household, query type) under one condition


def load_preds(path):
    """qid -> record for every readable line of a predictions file."""
    path = Path(path)
    if not path.exists():
        return {}
    return {r["qid"]: r for r in read_jsonl(path) if isinstance(r, dict) and "qid" in r and "probs" in r}


def evaluate(scorer, queries, cond, meta, pred_path, budget, habits=None, chunk=1024, tag=""):
    """Score `queries` under `cond`, appending one JSON line per query to `pred_path` as batches
    finish. Queries already in the file are not scored again. `habits(query)` returns the habit
    list for the prompt (zero-shot) or None. Returns (records in query order, complete?)."""
    done = load_preds(pred_path)
    todo = [q for q in queries if q["qid"] not in done]
    if todo:
        t0, last_flush, last_log, n_tok, n_new = time.time(), time.time(), time.time(), 0, 0
        with open_append(pred_path) as f, scorer.eval_mode():
            for a in range(0, len(todo), chunk):
                if budget.expired():
                    break
                part = todo[a : a + chunk]
                n_cands = [len(T.candidates(q)) for q in part]
                need = [k for k, c in enumerate(n_cands) if c >= 2]  # 0 or 1 candidate: nothing to ask the model
                rows = [(part[k], [1.0] * c, 0) for k, c in enumerate(n_cands) if c < 2]
                try:
                    msgs = [T.render(part[k], cond, meta, habits(part[k]) if habits else None) for k in need]
                except Exception as err:
                    raise RuntimeError("could not render a query of %s (schema mismatch?): %r" % (tag or pred_path, err)) from err
                seqs = scorer.encode(msgs)
                for q, probs, ntok in rows:
                    rec = make_record(q, probs, ntok)
                    done[q["qid"]] = rec
                    f.write(json.dumps(rec) + "\n")
                for j, probs in scorer.iter_scores(seqs, [n_cands[k] for k in need], budget):
                    q = part[need[j]]
                    rec = make_record(q, probs, len(seqs[j]))
                    done[q["qid"]] = rec
                    f.write(json.dumps(rec) + "\n")
                    n_tok += len(seqs[j])
                    n_new += 1
                    now = time.time()
                    if now - last_flush > 5:
                        f.flush()
                        last_flush = now
                    if now - last_log > 60:
                        last_log = now
                        rate = n_tok / max(1e-6, now - t0)
                        left = sum(1 for x in queries if x["qid"] not in done)
                        log("  %s: %d/%d queries, %.1fk tokens/s, about %.1f min left" % (
                            tag, len(queries) - left, len(queries), rate / 1e3,
                            left * (n_tok / max(1, n_new)) / max(1.0, rate) / 60.0))
                f.flush()
        dt = time.time() - t0
        if n_new:
            log("  %s: scored %d queries, %d tokens in %.1f s (%.1fk tokens/s, %.0f tokens/query)" % (
                tag, n_new, n_tok, dt, n_tok / max(1e-6, dt) / 1e3, n_tok / n_new))
    recs = [done[q["qid"]] for q in queries if q["qid"] in done]
    return recs, len(recs) == len(queries)


# --------------------------------------------------------------------------------------
# results table

_COND_ORDER = {c: k for k, c in enumerate(("SELF", "HOME", "SELF+ACT", "HOME+ACT"))}


def _pool(ms):
    """Pool metric dicts of several households (weighted by their number of queries)."""
    ms = [m for m in ms if m and m.get("n")]
    n = sum(m["n"] for m in ms)
    if not n:
        return {"n": 0}
    cov = sum(m.get("n_covered", 0) for m in ms)
    return {
        "n": n,
        "n_covered": cov,
        "coverage": cov / n,
        "top1": sum(m["top1"] * m["n"] for m in ms) / n,
        "mrr": sum(m["mrr"] * m["n"] for m in ms) / n,
        "auc_away": (lambda a: sum(a) / len(a) if a else None)([m["auc_away"] for m in ms if m.get("auc_away") is not None]),
        "nll": (sum(m["nll"] * m["n_covered"] for m in ms if m.get("nll") is not None) / cov) if cov else None,
    }


def _fmt(m, key, scale=1.0, digits=3):
    v = (m or {}).get(key)
    if v is None or not (m or {}).get("n"):
        return "-"
    return ("%." + str(digits) + "f") % (v * scale)


def rebuild_table(root):
    """Collect every unit JSON under `root` into root/TABLE.md. Safe to call from several processes."""
    root = Path(root)
    units = []
    for path in sorted(root.rglob("*.json")):
        try:
            d = read_json(path)
        except Exception:
            continue
        if isinstance(d, dict) and d.get("hb_unit") == 1 and isinstance(d.get("subsets"), dict):
            units.append(d)
    if not units:
        return None
    groups = {}
    for d in units:
        key = (d.get("kind", ""), d.get("model", ""), d.get("setting", ""), d.get("cond", ""), d.get("qtype", ""))
        groups.setdefault(key, []).append(d)
    ps = sorted({name for d in units for name in d["subsets"] if name.startswith("p_glimpse=")}, key=lambda s: float(s.split("=")[1]))
    head = ["model", "setting", "cond", "qtype", "home", "n", "Top-1", "AUC away", "MRR", "NLL", "cover", "Top-1 moved"]
    head += ["Top-1 " + p.replace("p_glimpse", "p") for p in ps] + ["status"]
    lines = [
        "# Job 2: LLM results",
        "",
        "Top-1 and coverage in %. A query whose true place is not among the candidates counts as wrong (SPEC 6b).",
        "`moved` = moved since last seen. `part` = stopped before all requested queries were scored. `all` pools the homes.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]

    def row(key, home, subsets, status):
        kind, model, setting, cond, qtype = key
        m = subsets.get("all") or {}
        cells = [slug(model), setting, cond, qtype, home, str(m.get("n", 0)), _fmt(m, "top1", 100, 1), _fmt(m, "auc_away"), _fmt(m, "mrr"),
                 _fmt(m, "nll"), _fmt(m, "coverage", 100, 1), _fmt(subsets.get("moved_since_last_seen"), "top1", 100, 1)]
        cells += [_fmt(subsets.get(p), "top1", 100, 1) for p in ps] + [status]
        return "| " + " | ".join(cells) + " |"

    order = lambda k: (QTYPE_ORDER.index(k[4]) if k[4] in QTYPE_ORDER else len(QTYPE_ORDER), k[0], k[1], k[2], _COND_ORDER.get(k[3], 9))  # noqa: E731
    for key in sorted(groups, key=order):
        members = sorted(groups[key], key=lambda d: str(d.get("household", "")))
        for d in members:
            lines.append(row(key, str(d.get("household", "?")), d["subsets"], "done" if d.get("complete") else "part"))
        if len(members) > 1:
            names = {name for d in members for name in d["subsets"]}
            pooled = {name: _pool([d["subsets"].get(name) for d in members]) for name in names}
            lines.append(row(key, "all", pooled, "done" if all(d.get("complete") for d in members) else "part"))
    write_text(root / "TABLE.md", "\n".join(lines) + "\n")
    return str(root / "TABLE.md")


# --------------------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", nargs="+", metavar="MODEL", help="tokenizer-only start-up checks (no weights loaded)")
    ap.add_argument("--table", metavar="DIR", help="rebuild DIR/TABLE.md from the unit JSONs under DIR")
    args = ap.parse_args(argv)
    code = 0
    for name in args.check or []:
        try:
            Scorer(name, with_model=False)
        except Exception as err:
            code = 1
            log("CHECK FAILED for %s: %s" % (name, err))
    if args.table:
        log("table:", rebuild_table(args.table) or "no unit results under %s yet" % args.table)
    return code


if __name__ == "__main__":
    sys.exit(main())
