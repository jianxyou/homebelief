"""One small Transformer for every condition (SPEC 3).

Tokens (a set: there is no positional encoding, time is a feature of each token):

* 1 query token: target object + clock time + household (+ the oracle ``act_now`` under ``+ACT``);
* 1 token per looked-at location of every visit: location + visit time + fresh flag +
  "target seen here / not seen here";
* under ``HOME*``: 1 token per sighting of another object: object + location + visit time + fresh;
* under ``*+ACT``: 1 token per oracle activity segment: activity + start + end.

Output: scores over the candidate locations, a dot product between the query token's final state
and the (shared) location embeddings of the candidates.  ``HOME+AUX`` adds two training-only heads
on the query token: the current activity and the set of activities done so far today.

A condition only selects which blocks of the pre-tensorised arrays become tokens (``make_batch``);
the candidates, their order and the label never depend on it.

Vocabulary
----------
``index`` mode (one household): objects, locations and activities are embedded by their index.
``class`` mode (leave-one-household-out): they are embedded through their class name, with one
table over the union of the class names of all households, plus a small "which instance of that
class" embedding (kitchen_counter, kitchen_counter#2, ...) so that two locations of the same class
stay distinguishable inside a query.  The household embedding is then a shared "unknown".
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hb.data import homer_plus as hp

CONDITIONS = ("SELF", "HOME", "SELF+ACT", "HOME+ACT", "HOME+AUX")
TYPE_PAD, TYPE_QUERY, TYPE_LOC, TYPE_SIGHT, TYPE_ACT = 0, 1, 2, 3, 4
TIME_HARMONICS = (1, 2, 4, 8, 16, 32, 64)
N_TIME_FEATS = 2 * len(TIME_HARMONICS) + 5
DAY_MINUTES = 1440.0
WINDOW = hp.T_END - hp.T_START


def cond_flags(cond):
    """What a condition may read: other objects' sightings, oracle activities, auxiliary heads."""
    if cond not in CONDITIONS:
        raise ValueError("unknown condition %r (choose from %s)" % (cond, ", ".join(CONDITIONS)))
    return {"other": cond.startswith("HOME"), "acts": cond.endswith("+ACT"), "aux": cond.endswith("+AUX")}


class Vocab(object):
    """Maps (household, index) to embedding ids.  Id 0 is padding everywhere."""

    def __init__(self, metas, mode):
        """metas: ordered {household name: meta.json dict}; mode: 'index' or 'class'."""
        if mode not in ("index", "class"):
            raise ValueError(mode)
        if mode == "index" and len(metas) != 1:
            raise ValueError("index mode needs exactly one household")
        self.mode = mode
        self.households = list(metas)
        self.row = dict((h, i) for i, h in enumerate(self.households))
        if mode == "index":
            m = metas[self.households[0]]
            self.obj_names = list(m["objects"])
            self.loc_names = list(m["locations"])
            self.act_names = list(m["activities_coarse"])
        else:
            self.obj_names = sorted(set(c for m in metas.values() for c in m["object_classes"]))
            self.loc_names = sorted(set(c for m in metas.values() for c in m["location_classes"]))
            acts = set(a for m in metas.values() for a in m["activities_coarse"])
            self.act_names = [hp.NONE_LABEL] + sorted(acts - set([hp.NONE_LABEL]))
        obj_id = dict((n, i) for i, n in enumerate(self.obj_names))
        loc_id = dict((n, i) for i, n in enumerate(self.loc_names))
        act_id = dict((n, i) for i, n in enumerate(self.act_names))
        n_hh = len(self.households)
        max_o = max(len(m["objects"]) for m in metas.values())
        max_l = max(len(m["locations"]) for m in metas.values())
        max_a = max(len(m["activities_coarse"]) for m in metas.values())
        self.obj_map = np.zeros((n_hh, max_o + 1), dtype=np.int64)
        self.obj_inst = np.zeros((n_hh, max_o + 1), dtype=np.int64)
        self.loc_map = np.zeros((n_hh, max_l + 1), dtype=np.int64)
        self.loc_inst = np.zeros((n_hh, max_l + 1), dtype=np.int64)
        self.act_map = np.zeros((n_hh, max_a + 1), dtype=np.int64)
        n_inst = 1
        for h, m in metas.items():
            r = self.row[h]
            if mode == "index":
                self.obj_map[r, 1:len(m["objects"]) + 1] = np.arange(len(m["objects"])) + 1
                self.loc_map[r, 1:len(m["locations"]) + 1] = np.arange(len(m["locations"])) + 1
                self.act_map[r, 1:len(m["activities_coarse"]) + 1] = np.arange(len(m["activities_coarse"])) + 1
            else:
                oi = hp.instance_numbers(m["object_classes"])
                li = hp.instance_numbers(m["location_classes"])
                for i, c in enumerate(m["object_classes"]):
                    self.obj_map[r, i + 1] = obj_id[c] + 1
                    self.obj_inst[r, i + 1] = oi[i] + 1
                for i, c in enumerate(m["location_classes"]):
                    self.loc_map[r, i + 1] = loc_id[c] + 1
                    self.loc_inst[r, i + 1] = li[i] + 1
                for i, a in enumerate(m["activities_coarse"]):
                    self.act_map[r, i + 1] = act_id[a] + 1
                n_inst = max([n_inst] + [x + 1 for x in oi + li])
        self.n_inst = n_inst
        # household embedding: 1 = "this household" (index mode), 0 = "unknown" (class mode)
        self.hh_code = np.full(n_hh, 1 if mode == "index" else 0, dtype=np.int64)

    def sizes(self):
        return {"mode": self.mode, "households": self.households, "objects": len(self.obj_names),
                "locations": len(self.loc_names), "activities": len(self.act_names), "instances": self.n_inst}


def to_device(arrays, device, hh_row=0):
    """Numpy arrays of a tensorised set -> torch tensors on ``device`` (qid and config dropped)."""
    out = {}
    for k, v in arrays.items():
        if not isinstance(v, np.ndarray) or v.dtype.kind not in "iuf" or v.ndim == 0:
            continue
        out[k] = torch.from_numpy(np.ascontiguousarray(v)).to(device)
    if "hh" not in out:
        out["hh"] = torch.full((out["target"].shape[0],), int(hh_row), dtype=torch.int8, device=device)
    return out


def _width(valid):
    """Number of leading columns that hold at least one real entry (blocks are left-aligned)."""
    return int(valid.sum(dim=1).max().item()) if valid.numel() else 0


def make_batch(data, idx, cond):
    """Token arrays of the queries ``idx`` under condition ``cond``.

    Returned token fields are [B, S]; id 0 means "not applicable / padding".  Object, location and
    activity ids are the household's own indices + 1 (the model maps them to embedding ids).
    Order of the tokens: query, locations, activities, sightings of other objects.
    """
    flags = cond_flags(cond)
    tq = data["tq"][idx]
    vis_t = data["vis_t"][idx]
    vis_fresh = data["vis_fresh"][idx].long()
    b = tq.shape[0]
    dev = tq.device
    zero = torch.zeros((b, 1), dtype=torch.long, device=dev)
    one = torch.ones((b, 1), dtype=torch.long, device=dev)

    # query token
    f = {
        "type": [one * TYPE_QUERY],
        "obj": [data["target"][idx].long()[:, None] + 1],
        "loc": [zero],
        "act": [(data["act_now"][idx].long()[:, None] + 1) if flags["acts"] else zero],
        "t": [tq[:, None]], "t1": [tq[:, None]],
        "fresh": [zero], "seen": [zero], "mask": [one.bool()],
    }

    # one token per looked-at location (all conditions)
    lt_loc = data["lt_loc"][idx]
    n = _width(lt_loc >= 0)
    lt_loc = lt_loc[:, :n].long()
    valid = lt_loc >= 0
    slot = data["lt_vis"][idx][:, :n].long()
    t = vis_t.gather(1, slot)
    f["type"].append(valid.long() * TYPE_LOC)
    f["obj"].append(torch.zeros_like(lt_loc))
    f["loc"].append(lt_loc + 1)
    f["act"].append(torch.zeros_like(lt_loc))
    f["t"].append(t)
    f["t1"].append(t)
    f["fresh"].append((vis_fresh.gather(1, slot) + 1) * valid)
    f["seen"].append((data["lt_seen"][idx][:, :n].long() + 1) * valid)
    f["mask"].append(valid)

    # oracle activity segments (+ACT only)
    at_act = data["at_act"][idx]
    k = _width(at_act >= 0)
    at_act = at_act[:, :k].long()
    if flags["acts"]:
        valid = at_act >= 0
        f["type"].append(valid.long() * TYPE_ACT)
        f["obj"].append(torch.zeros_like(at_act))
        f["loc"].append(torch.zeros_like(at_act))
        f["act"].append(at_act + 1)
        f["t"].append(data["at_t0"][idx][:, :k])
        f["t1"].append(data["at_t1"][idx][:, :k])
        f["fresh"].append(torch.zeros_like(at_act))
        f["seen"].append(torch.zeros_like(at_act))
        f["mask"].append(valid)

    # sightings of other objects (HOME* only)
    if flags["other"]:
        st_obj = data["st_obj"][idx]
        m = _width(st_obj >= 0)
        st_obj = st_obj[:, :m].long()
        valid = st_obj >= 0
        slot = data["st_vis"][idx][:, :m].long()
        t = vis_t.gather(1, slot)
        f["type"].append(valid.long() * TYPE_SIGHT)
        f["obj"].append(st_obj + 1)
        f["loc"].append(data["st_loc"][idx][:, :m].long() + 1)
        f["act"].append(torch.zeros_like(st_obj))
        f["t"].append(t)
        f["t1"].append(t)
        f["fresh"].append((vis_fresh.gather(1, slot) + 1) * valid)
        f["seen"].append(torch.zeros_like(st_obj))
        f["mask"].append(valid)

    cand = data["cand"][idx].long()
    out = dict(("tok_" + key, torch.cat(parts, dim=1)) for key, parts in f.items() if key != "mask")
    out["mask"] = torch.cat(f["mask"], dim=1)
    out["tq"] = tq
    out["hh"] = data["hh"][idx].long()
    out["cand"] = cand + 1
    out["cand_mask"] = cand >= 0
    out["label"] = data["label"][idx].long()
    # targets of the auxiliary heads (never an input unless the condition is +ACT)
    out["aux_act_now"] = data["act_now"][idx].long() + 1
    out["aux_acts"] = at_act + 1
    return out


def time_features(t, t1, tq):
    """[B, S, N_TIME_FEATS]: time of day (Fourier), age relative to the query, duration."""
    t = t.float()
    t1 = t1.float()
    tq = tq.float()[:, None]
    phase = t * (2.0 * math.pi / DAY_MINUTES)
    feats = []
    for h in TIME_HARMONICS:
        feats.append(torch.sin(h * phase))
        feats.append(torch.cos(h * phase))
    age = (tq - t).clamp(min=0.0)
    dur = (t1 - t).clamp(min=0.0)
    feats.extend([(t - hp.T_START) / WINDOW, age / WINDOW, torch.log1p(age) / 7.0, dur / WINDOW, torch.log1p(dur) / 7.0])
    return torch.stack(feats, dim=-1)


class Block(nn.Module):
    """Pre-norm Transformer encoder block."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, x, attn_mask):
        b, s, d = x.shape
        qkv = self.qkv(self.ln1(x)).view(b, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask,
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, s, d)))
        return x + self.drop(self.ff(self.ln2(x)))


class HomeBeliefModel(nn.Module):
    def __init__(self, vocab, width=256, layers=4, heads=4, dropout=0.1):
        super().__init__()
        self.width = width
        for name in ("obj_map", "obj_inst", "loc_map", "loc_inst", "act_map", "hh_code"):
            self.register_buffer(name, torch.from_numpy(getattr(vocab, name)).long())
        self.n_act = len(vocab.act_names)
        # embedding id of the "no activity" label (-1 if the vocabulary has none)
        self.none_act_id = vocab.act_names.index(hp.NONE_LABEL) + 1 if hp.NONE_LABEL in vocab.act_names else -1
        self.type_emb = nn.Embedding(5, width, padding_idx=0)
        self.obj_emb = nn.Embedding(len(vocab.obj_names) + 1, width, padding_idx=0)
        self.loc_emb = nn.Embedding(len(vocab.loc_names) + 1, width, padding_idx=0)
        self.act_emb = nn.Embedding(self.n_act + 1, width, padding_idx=0)
        self.obj_inst_emb = nn.Embedding(vocab.n_inst + 1, width, padding_idx=0)
        self.loc_inst_emb = nn.Embedding(vocab.n_inst + 1, width, padding_idx=0)
        self.fresh_emb = nn.Embedding(3, width, padding_idx=0)
        self.seen_emb = nn.Embedding(3, width, padding_idx=0)
        self.hh_emb = nn.Embedding(2, width)
        self.time_mlp = nn.Sequential(nn.Linear(N_TIME_FEATS, width), nn.GELU(), nn.Linear(width, width))
        self.in_ln = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(width, heads, dropout) for _ in range(layers)])
        self.out_ln = nn.LayerNorm(width)
        self.out_q = nn.Linear(width, width)
        self.out_c = nn.Linear(width, width)
        self.aux_now = nn.Linear(width, self.n_act + 1)
        self.aux_done = nn.Linear(width, self.n_act + 1)
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()

    def embed_locations(self, hrow, loc):
        return self.loc_emb(self.loc_map[hrow, loc]) + self.loc_inst_emb(self.loc_inst[hrow, loc])

    def forward(self, batch):
        """Returns (scores [B, C] float32 with -inf at padding, state of the query token [B, d])."""
        hh = batch["hh"]
        hrow = hh[:, None]
        tok_obj = batch["tok_obj"]
        x = (self.type_emb(batch["tok_type"])
             + self.obj_emb(self.obj_map[hrow, tok_obj]) + self.obj_inst_emb(self.obj_inst[hrow, tok_obj])
             + self.embed_locations(hrow, batch["tok_loc"])
             + self.act_emb(self.act_map[hrow, batch["tok_act"]])
             + self.fresh_emb(batch["tok_fresh"]) + self.seen_emb(batch["tok_seen"]))
        tf = time_features(batch["tok_t"], batch["tok_t1"], batch["tq"])
        x = x + self.time_mlp(tf.to(x.dtype))
        hh_vec = self.hh_emb(self.hh_code[hh])
        x = torch.cat([x[:, :1] + hh_vec[:, None, :], x[:, 1:]], dim=1)
        x = self.drop(self.in_ln(x))
        attn_mask = batch["mask"][:, None, None, :]
        for blk in self.blocks:
            x = blk(x, attn_mask)
        h = self.out_ln(x[:, 0])
        q = self.out_q(h)
        c = self.out_c(self.embed_locations(hrow, batch["cand"]))
        scores = torch.einsum("bd,bcd->bc", q, c) / math.sqrt(self.width)
        scores = scores.float().masked_fill(~batch["cand_mask"], float("-inf"))
        return scores, h

    def aux_logits(self, h):
        """(current activity logits, activities-done-so-far logits), both [B, n_act + 1]; column 0 is padding."""
        return self.aux_now(h).float(), self.aux_done(h).float()

    def aux_targets(self, batch):
        """(activity id of act_now [B], multi-hot of the activities done so far [B, n_act + 1])."""
        hh = batch["hh"]
        now = self.act_map[hh, batch["aux_act_now"]]
        ids = self.act_map[hh[:, None], batch["aux_acts"]]
        done = torch.zeros((hh.shape[0], self.n_act + 1), dtype=torch.float32, device=hh.device)
        done.scatter_(1, ids, 1.0)
        done[:, 0] = 0.0
        return now, done


def location_loss(scores, label):
    """Cross-entropy on the truth over the candidates, covered queries only."""
    cov = label >= 0
    if not bool(cov.any()):
        return scores.new_zeros(())
    return F.cross_entropy(scores[cov], label[cov])
