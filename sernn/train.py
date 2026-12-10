"""v2 training (PyTorch): stage 1 (pool core + encoder) and stage 2 (frozen encoder + core).

    python train.py --exp config/v2_00_stage1.json         stage 1 (encoder pretraining)
    python train.py --exp config/v2_01_baseline.json       stage 2 runs (encoder frozen, taken from stage 1)
    python train.py --exp <file> --dry-run | --only name1,name2 | --seeds 38,40 | --max-runs 1
    python train.py --set train.epochs=1 --set data.subsample=0.02 --name smoke

Experiment file: {"experiment": ..., "set": {dotted.key: value}, "variants": [{"name": ..., ...}], "seeds": [...]}.
Results: <results_dir>/ledger.jsonl (one line per run), runs/<run_id>.json, weights/<run_id>.pt,
activity/<run_id>.npz (per question type task variance / mean activity on the test split),
encoders/<run_id>.pt (stage 1). Finished runs (status ok) are skipped, so a cut Colab session resumes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import Model  # noqa: E402

QT = ["descriptive", "explanatory", "predictive", "counterfactual"]
SUB = ["count", "exist", "query_color", "query_shape", "query_material"]


# ---------------------------------------------------------------------- config
def set_path(d, dotted, v):
    ks = dotted.split(".")
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = v


def config_hash(cfg):
    c = {k: v for k, v in cfg.items() if k not in ("experiment", "paths", "name", "run_id", "note")}
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:8]


def expand(args):
    base = json.loads((HERE / "config" / "base.json").read_text(encoding="utf-8"))
    if args.exp:
        exp = json.loads(Path(args.exp).read_text(encoding="utf-8"))
    else:
        exp = {"experiment": args.name or "adhoc", "variants": [{"name": args.name or "adhoc"}], "seeds": [base["seed"]]}
    common = dict(exp.get("set", {}))
    for s in args.set:
        k, v = s.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        common[k] = v
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else exp.get("seeds", [base["seed"]])
    runs = []
    for seed in seeds:
        for var in exp["variants"]:
            if args.only and var["name"] not in args.only.split(","):
                continue
            cfg = copy.deepcopy(base)
            cfg["experiment"] = exp["experiment"]
            for k, v in {**common, **{k: v for k, v in var.items() if k != "name"}}.items():
                set_path(cfg, k, v)
            cfg["seed"], cfg["name"] = seed, var["name"]
            cfg["run_id"] = f"{exp['experiment']}__{var['name']}__s{seed}__{config_hash(cfg)}"
            runs.append(cfg)
    return runs


def resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (HERE / q).resolve()


def ledger(results_dir: Path) -> list[dict]:
    f = results_dir / "ledger.jsonl"
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()] if f.exists() else []


# ---------------------------------------------------------------------- data
class Data:
    def __init__(self, cfg, device):
        cache = resolve(cfg["paths"]["cache"])
        self.meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
        v = torch.from_numpy(np.load(cache / "video.npy").astype(np.float32))      # [N, 38, 6, 26]
        mean = torch.tensor(self.meta["xyv_mean"]); std = torch.tensor(self.meta["xyv_std"])
        pres = v[..., 4:5]
        v[..., :4] = (v[..., :4] - mean) / std * pres                              # absent slots stay 0
        self.video = v.to(device=device, dtype=torch.float16)
        s = dict(np.load(cache / "samples.npz"))
        self.s = s
        self.device = device
        d = cfg["data"]
        rng = np.random.default_rng(12345)
        self.idx = {}
        for name in ("train", "val", "test"):
            lo, hi = d[f"{name}_scenes"]
            scenes = np.arange(lo, hi)
            if d.get("subsample", 1.0) < 1.0:
                scenes = np.sort(rng.choice(scenes, max(1, int(len(scenes) * d["subsample"])), replace=False))
            self.idx[name] = np.flatnonzero(np.isin(s["scene"], scenes))
        self.t = {k: torch.from_numpy(s[k].astype(np.int64)).to(device) for k in ("scene", "y", "qtype", "agroup", "removed", "subtype")}
        self.t["q"] = torch.from_numpy(s["q"].astype(np.int64)).to(device)
        self.feat = None
        fdir = cfg["paths"].get("features")                     # precompute.py output for the frozen encoder
        if fdir and int(cfg["train"].get("stage", 2)) == 2:
            fdir = resolve(fdir)
            self.feat = (np.load(fdir / "video128.npy", mmap_mode="r"), np.load(fdir / "qv600.npy", mmap_mode="r"))
            self.feat_encoder = json.loads((fdir / "info.json").read_text(encoding="utf-8"))["encoder"]

    def batch(self, ix):
        ix = torch.as_tensor(ix, device=self.device)
        sc = self.t["scene"][ix]
        s0 = self.video[sc].float()                                                 # [B, 38, 6, 26]
        rem = self.t["removed"][ix]
        cf = self.t["qtype"][ix] == 3
        s1 = s0 * cf[:, None, None, None].float()                                   # stream 1: counterfactual only
        hit = rem >= 0
        if hit.any():
            keep = torch.ones(len(ix), 6, device=self.device)
            keep[hit.nonzero()[:, 0], rem[hit]] = 0                                 # remove the named object
            s1 = s1 * keep[:, None, :, None]
        slots = torch.cat([s0, s1], 2)                                              # [B, 38, 12, 26]
        pre = None
        if self.feat is not None:
            ii = np.sort(ix.cpu().numpy()); order = np.argsort(np.argsort(ix.cpu().numpy()))
            v = torch.from_numpy(np.asarray(self.feat[0][ii], np.float32))[order].to(self.device)
            if v.shape[1] < 38:                                 # stored observed steps only; empty steps are 0
                v = torch.cat([v, v.new_zeros(v.shape[0], 38 - v.shape[1], v.shape[2])], 1)
            qv = torch.from_numpy(np.asarray(self.feat[1][ii], np.float32))[order].to(self.device)
            pre = (v, qv)
        return slots, self.t["q"][ix], self.t["qtype"][ix], self.t["agroup"][ix], self.t["y"][ix], pre


def sample_weights(qtype: np.ndarray, how: str) -> np.ndarray:
    if how in (None, "samples"):                    # teammate: plain mean over option samples
        return np.ones(len(qtype), np.float32)
    if how == "equal_types":                        # 1124 decision: each type 25%
        frac = {t: (qtype == t).mean() for t in np.unique(qtype)}
        w = np.array([1 / (len(frac) * frac[t]) for t in qtype], np.float32)
        return w / w.mean()
    raise ValueError(how)


# ---------------------------------------------------------------------- metrics
def scores(pred: np.ndarray, s: dict, idx: np.ndarray) -> dict:
    ok = pred == s["y"][idx]
    qt, qk = s["qtype"][idx], s["qkey"][idx]
    out = {"acc_all": float(ok.mean())}
    for i, name in enumerate(QT):
        sel = qt == i
        if not sel.any():
            continue
        out[f"{name}_per_option"] = float(ok[sel].mean())
        if i > 0:
            _, inv = np.unique(qk[sel], return_inverse=True)
            wrong = np.bincount(inv, weights=(~ok[sel]).astype(float))
            out[f"{name}_per_question"] = float((wrong == 0).mean())
            out[f"{name}_n_questions"] = int(len(wrong))
    for j, name in enumerate(SUB):
        sel = s["subtype"][idx] == j
        if sel.any():
            out[f"desc_{name}"] = float(ok[sel].mean())
    q = [out.get("descriptive_per_option")] + [out.get(f"{n}_per_question") for n in QT[1:]]
    out["mean4"] = float(np.mean([v for v in q if v is not None]))        # main metric (teammate spec §4)
    o = [out.get(f"{n}_per_option") for n in QT]
    out["balanced_option"] = float(np.mean([v for v in o if v is not None]))  # v1 metric, for comparison
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


@torch.no_grad()
def predict(model, data, idx, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        slots, q, qt, ag, _, pre = data.batch(idx[i:i + bs])
        logits, _ = model(slots, q, qt, ag, pre)
        out.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def activity(model, data, idx, bs=1024):
    """Task variance per type (variance across samples, mean over steps), mean |h| and mean h per type."""
    model.eval()
    n = model.core.units if hasattr(model.core, "units") else 100
    s1 = s2 = None
    cnt = np.zeros(4)
    mabs = np.zeros((4, n))
    for i in range(0, len(idx), bs):
        slots, q, qt, ag, _, pre = data.batch(idx[i:i + bs])
        _, info = model(slots, q, qt, ag, pre)
        if "seq" not in info:
            return None
        h = info["seq"].double().cpu().numpy()
        qtn = qt.cpu().numpy()
        if s1 is None:
            T = h.shape[1]
            s1, s2 = np.zeros((4, T, n)), np.zeros((4, T, n))
        for t in range(4):
            sel = qtn == t
            if sel.any():
                hs = h[sel]
                s1[t] += hs.sum(0); s2[t] += (hs ** 2).sum(0); cnt[t] += sel.sum()
                mabs[t] += np.abs(hs).mean(1).sum(0)
    c = np.maximum(cnt, 1)[:, None, None]
    tv = np.clip(s2 / c - (s1 / c) ** 2, 0, None).mean(1)
    return {"tv": tv.astype(np.float32), "mean_abs": (mabs / np.maximum(cnt, 1)[:, None]).astype(np.float32),
            "mean_act": (s1.mean(1) / np.maximum(cnt, 1)[:, None]).astype(np.float32), "n": cnt}


def aux_targets(slots):
    """Per observed step scalar targets for cluster auxiliary heads (teammate k4 C, simplified to regression):
    C0 number of objects, C1 number of distinct colours, C2 max speed, C3 closest pair distance."""
    s = slots[:, :26, :6]                                      # stream 0, observed steps
    pres = s[..., 4]
    n_obj = pres.sum(-1)
    n_col = (s[..., 13:21] * pres[..., None]).amax(2).sum(-1)
    speed = (s[..., 2:4].pow(2).sum(-1).sqrt() * pres).amax(-1)
    xy = s[..., :2]
    d = (xy[:, :, :, None] - xy[:, :, None]).pow(2).sum(-1).sqrt()
    both = pres[:, :, :, None] * pres[:, :, None]
    eye = torch.eye(6, device=slots.device)
    d = d + (1 - both + eye) * 1e3
    close = d.amin(-1).amin(-1)
    close = torch.where(close > 999, torch.zeros_like(close), close)
    return torch.stack([n_obj, n_col, speed, close], -1)       # [B, 26, 4]


# ---------------------------------------------------------------------- dynamic coordinates
def vector_swap(core, acc_grad, cfg_dyn) -> int:
    """teammate vector_swap: a node in cluster A pulled (-grad) towards cluster B's centre (cos >= cos_min) is
    exchanged with a node in B pulled towards A. At most max_pairs pairs per epoch, best pairs first."""
    pull = -acc_grad
    lab = core.region_of()
    x = core.coord.detach()
    cmin = cfg_dyn.get("cos_min", 0.5)
    cands = []
    for a in range(core.k):
        for b in range(a + 1, core.k):
            ia, ib = np.flatnonzero(lab == a), np.flatnonzero(lab == b)
            if not len(ia) or not len(ib):
                continue
            ca = Fn.cosine_similarity(pull[ia], core.centers[b][None] - x[ia], dim=1).cpu().numpy()
            cb = Fn.cosine_similarity(pull[ib], core.centers[a][None] - x[ib], dim=1).cpu().numpy()
            for i, c1 in zip(ia, ca):
                if c1 < cmin:
                    continue
                for j, c2 in zip(ib, cb):
                    if c2 >= cmin:
                        cands.append((c1 + c2, int(i), int(j)))
    used, n = set(), 0
    for _, i, j in sorted(cands, reverse=True):
        if n >= cfg_dyn.get("max_pairs", 10):
            break
        if i in used or j in used:
            continue
        core.swap(i, j); used |= {i, j}; n += 1
    return n


def node_roles(model, data, cfg_dyn) -> np.ndarray:
    """First-order contribution |d log p(correct) / d gain_i| per question category (5 descriptive subtypes +
    explanatory, predictive, counterfactual) on validation samples. Gradient of the per-category sum in chunks
    of 64 samples (an approximation of the per-sample average)."""
    core = model.core
    vai = act_idx(data)                                     # 12/05: train or val, see ACT_SPLIT
    idx = np.random.default_rng(0).choice(vai, min(cfg_dyn.get("role_samples", 4096), len(vai)), replace=False)
    roles = np.zeros((8, core.units)); cnt = np.zeros(8)
    model.eval()
    g = torch.ones(core.units, device=core.W.device, requires_grad=True)
    old = core.gain
    core.gain = g
    for i in range(0, len(idx), 64):
        part = idx[i:i + 64]
        slots, q, qt, ag, y, pre = data.batch(part)
        sub = data.t["subtype"][torch.as_tensor(part, device=core.W.device)]
        cat = torch.where(qt == 0, sub, qt + 4)
        logits, _ = model(slots, q, qt, ag, pre)
        logp = Fn.log_softmax(logits, -1).gather(1, y[:, None]).squeeze(1)
        for c in cat.unique().tolist():
            sel = cat == c
            gr, = torch.autograd.grad(logp[sel].sum(), g, retain_graph=True)
            roles[c] += gr.abs().cpu().numpy(); cnt[c] += int(sel.sum())
    core.gain = old
    return roles / np.maximum(cnt, 1)[:, None]


def role_swap(model, data, epoch, cfg_dyn, epochs) -> int:
    """teammate E2: swap nodes whose role is closer to the other cluster's mean role. Gain must exceed
    role_gain_min; cap per epoch = ceil(max_pairs (1 - epoch / epochs))."""
    core = model.core
    cap = math.ceil(cfg_dyn.get("max_pairs", 10) * (1 - epoch / epochs))
    if cap <= 0:
        return 0
    r = node_roles(model, data, cfg_dyn).T
    r = r / np.maximum(r.sum(1, keepdims=True), 1e-12)
    lab = core.region_of()
    mean = np.stack([r[lab == k].mean(0) if (lab == k).any() else np.zeros(8) for k in range(core.k)])
    dk = np.abs(r[:, None, :] - mean[None]).sum(-1)                 # [n, 4] role distance to each cluster mean
    cands = []
    for i in range(core.units):
        for j in range(i + 1, core.units):
            a, b = lab[i], lab[j]
            if a != b:
                gain = (dk[i, a] + dk[j, b]) - (dk[i, b] + dk[j, a])
                if gain > cfg_dyn.get("role_gain_min", 0.02):
                    cands.append((gain, i, j))
    used, n = set(), 0
    for _, i, j in sorted(cands, reverse=True):
        if n >= cap:
            break
        if i in used or j in used:
            continue
        core.swap(i, j); used |= {i, j}; n += 1
    return n


def importance_relayout(model, data, cfg_dyn) -> int:
    """11/28 user idea: nodes that matter for the same task categories should sit together.
    1) importance profile per node = |d log p(correct)/d gain| for the 8 categories (node_roles), each row
       normalised to sum 1; 2) balanced k-means of the profiles into k groups with the region sizes of the
       current layout (capacity-constrained greedy assignment); 3) the group with the most similar members goes
       to region 0 ... (groups are matched to regions by size order); 4) node i gets a position inside its
       group's region (coordinates permuted, not moved). Coordinates stay fixed afterwards.
    Returns the number of nodes whose region changed."""
    core = model.core
    prof = node_roles(model, data, cfg_dyn).T                       # [n, 8]
    prof = prof / np.maximum(prof.sum(1, keepdims=True), 1e-12)
    lab_pos = np.asarray(core.labels)                               # region of each POSITION (start layout)
    k = int(lab_pos.max()) + 1
    caps = [int((lab_pos == r).sum()) for r in range(k)]
    rng = np.random.default_rng(0)
    if cfg_dyn.get("random_groups"):                                # control: same capacities, groups at random
        assign = rng.permutation(np.repeat(np.arange(k), caps))
        cen = None
    elif cfg_dyn.get("assign_mode") == "argmax" and k == prof.shape[1]:
        # k clusters = k categories: each node goes to the category it serves most (most specific nodes first)
        assign = -np.ones(len(prof), int); left = list(caps)
        for i in np.argsort(-prof.max(1), kind="stable"):
            for g in np.argsort(-prof[i], kind="stable"):
                if left[g] > 0:
                    assign[i] = g; left[g] -= 1; break
        cen = None
    else:
        cen = prof[rng.choice(len(prof), k, replace=False)]
    for _ in range(0 if cen is None else 30):                       # balanced k-means
        d = ((prof[:, None] - cen[None]) ** 2).sum(-1)
        assign = -np.ones(len(prof), int); left = list(caps)
        for flat in np.argsort(d, axis=None, kind="stable"):
            i, g = divmod(int(flat), k)
            if assign[i] < 0 and left[g] > 0:
                assign[i] = g; left[g] -= 1
        new = np.stack([prof[assign == g].mean(0) if (assign == g).any() else cen[g] for g in range(k)])
        if np.allclose(new, cen):
            break
        cen = new
    pos = core.coords.copy()                                        # current positions (start layout = regions)
    old_region = core.region_of()
    slots = {r: list(np.flatnonzero(lab_pos == r)) for r in range(k)}
    newc = np.zeros_like(pos)
    for i in range(len(pos)):
        newc[i] = pos[slots[assign[i]].pop(0)]                      # group g -> region g (same capacity)
    with torch.no_grad():
        core.coord.copy_(torch.tensor(newc, dtype=core.coord.dtype, device=core.coord.device))
    new_region = core.region_of()
    core.labels = new_region                                        # membership now follows position
    core.lab_t.copy_(torch.tensor(new_region, dtype=torch.long, device=core.lab_t.device))
    core.refresh_distance()                                         # uses the new labels (inter-cluster scale)
    if cfg_dyn.get("post_topology"):                                # e.g. "gateway": cut edges between modules
        from model import topology
        core.M.copy_(torch.tensor(topology(cfg_dyn["post_topology"], core.coords, new_region), device=core.M.device))
    return int((new_region != old_region).sum())


def migrate(model, data, cfg_dyn, roles=None) -> int:
    """11/30 user idea: single-node migration (not swaps), cluster sizes may change.
    1) node_roles -> share[t, i] = attribution of node i for task t / total of task t (8 tasks), primary task =
       argmax_t; nodes below average for every task (max share < stay_below / n) stay where they are.
    2) task t -> layout cluster r by the assignment that keeps the most nodes in place (Hungarian on overlaps).
    3) every node whose target cluster differs moves ALONE (no partner) to the free spot nearest the mean position
       of the nodes already in its target cluster (grid offsets, >= min_gap from all other nodes, inside the box).
    4) membership (labels, centres) follows the tasks; with cfg refine=True the coordinates are then learned by
       the wiring-cost gradient (+ repulsion), i.e. they keep moving a little ("position" learning).
    Returns the number of moved nodes. Details are kept in core.migration for the ledger."""
    from scipy.optimize import linear_sum_assignment
    core = model.core
    assert core.k == 8, "migrate needs 8 clusters (one per task)"
    if roles is None:
        roles = node_roles(model, data, cfg_dyn)                     # [8, n]
    share = roles / np.maximum(roles.sum(1, keepdims=True), 1e-12)
    n = core.units
    prim = share.argmax(0)
    lab = np.asarray(core.region_of())
    over = np.zeros((8, core.k), int)
    np.add.at(over, (prim, lab), 1)
    rows, cols = linear_sum_assignment(-over)
    t2r = np.empty(8, int); t2r[rows] = cols
    target = t2r[prim]
    weak = share.max(0) < cfg_dyn.get("stay_below", 1.0) / n
    target[weak] = lab[weak]
    movers = np.flatnonzero(target != lab)
    movers = movers[np.argsort(-share.max(0)[movers], kind="stable")]  # strongest nodes choose first
    pos = core.coords.copy()
    lo, hi = core.box_lo.cpu().numpy(), core.box_hi.cpu().numpy()
    dim = pos.shape[1]
    off = np.stack(np.meshgrid(*[np.arange(-4, 5)] * dim, indexing="ij"), -1).reshape(-1, dim).astype(float)
    gap = cfg_dyn.get("min_gap", 0.9)
    for i in movers:
        r = target[i]
        keep = np.flatnonzero((target == r) & (lab == r))
        cen = pos[keep].mean(0) if len(keep) else core.centers[r].cpu().numpy()
        cand = cen + off
        cand = cand[((cand >= lo - 1e-6) & (cand <= hi + 1e-6)).all(1)]
        others = np.delete(pos, i, 0)
        free = np.sqrt(((cand[:, None] - others[None]) ** 2).sum(-1)).min(1) >= gap
        cand = cand[free] if free.any() else cand
        pos[i] = cand[np.argmin(((cand - cen) ** 2).sum(1))]
    with torch.no_grad():
        core.coord.copy_(torch.tensor(pos, dtype=core.coord.dtype, device=core.coord.device))
        core.centers.copy_(torch.tensor(np.stack([pos[target == r].mean(0) for r in range(core.k)]),
                                        dtype=core.centers.dtype, device=core.centers.device))
        core.lab_t.copy_(torch.tensor(target, dtype=torch.long, device=core.lab_t.device))
        if cfg_dyn.get("refine", True):
            core.live.fill_(1.0)
    core.labels = target
    core.refresh_distance()
    core.migration = {"moved": int(len(movers)), "stayed_weak": int(weak.sum()),
                      "sizes": np.bincount(target, minlength=core.k).tolist(), "task_to_cluster": t2r.tolist(),
                      "primary_counts": np.bincount(prim, minlength=8).tolist()}
    return int(len(movers))


@torch.no_grad()
def revive(model, data, cfg_rv) -> dict:
    """12/01 user idea: after training, give switched-off nodes the weights (and a nearby position) of well-used nodes.
    mode "copy": Net2Wider-style split. Dead node i copies source s's incoming weights (K[:, s], W[:, s], b[s]);
    the outgoing weights of s (W[s, :], readout[:, s]) are shared half/half between s and i, so the network
    computes the same function before fine-tuning; small multiplicative noise breaks the symmetry.
    Sources = most active nodes, used round-robin. Position: free grid spot nearest to s, same cluster as s.
    mode "random": dead nodes get fresh random incoming/outgoing weights (control), position unchanged."""
    core = model.core
    model.eval()
    vai = act_idx(data)                                     # 12/05: train or val, see ACT_SPLIT
    idx = np.random.default_rng(0).choice(vai, min(cfg_rv.get("samples", 2048), len(vai)), replace=False)
    act = np.zeros(core.units)
    for i in range(0, len(idx), 256):
        slots, q, qt, ag, _, pre = data.batch(idx[i:i + 256])
        _, info = model(slots, q, qt, ag, pre)
        act += info["seq"].abs().mean(1).sum(0).cpu().numpy()
    act /= len(idx)
    dead = np.flatnonzero(act < cfg_rv.get("thr", 0.01))
    alive = np.argsort(-act)
    alive = alive[act[alive] >= cfg_rv.get("thr", 0.01)]
    g = torch.Generator().manual_seed(int(cfg_rv.get("seed", 0)))
    K, W, b, R = core.K, core.W, core.b, model.readout.weight
    pos = core.coords.copy()
    lab = np.asarray(core.region_of()) if cfg_rv.get("mode", "copy") == "copy" else None
    pairs = []
    for n_, i in enumerate(dead):
        if cfg_rv.get("mode", "copy") == "random":
            K[:, i] = (torch.rand(K.shape[0], generator=g) * 2 - 1).to(K) * K.std()
            W[:, i] = torch.randn(W.shape[0], generator=g).to(W) * W.std(); W[i, :] = torch.randn(W.shape[1], generator=g).to(W) * W.std()
            b[i] = 0.0
            continue
        s_ = int(alive[n_ % len(alive)])
        K[:, i] = K[:, s_]; W[:, i] = W[:, s_]; b[i] = b[s_]
        W[s_, :] *= 0.5; W[i, :] = W[s_, :]
        R[:, s_] *= 0.5; R[:, i] = R[:, s_]
        z = float(cfg_rv.get("noise", 0.01))
        if z > 0:
            K[:, i] *= 1 + z * torch.randn(K.shape[0], generator=g).to(K)
            W[:, i] *= 1 + z * torch.randn(W.shape[0], generator=g).to(W)
        dim = pos.shape[1]
        off = np.stack(np.meshgrid(*[np.arange(-2, 3)] * dim, indexing="ij"), -1).reshape(-1, dim).astype(float) * 0.5
        cand = pos[s_] + off[(off ** 2).sum(1) > 0]
        others = np.delete(pos, i, 0)
        free = np.sqrt(((cand[:, None] - others[None]) ** 2).sum(-1)).min(1) >= cfg_rv.get("min_gap", 0.4)
        cand = cand[free] if free.any() else cand
        pos[i] = cand[np.argmin(((cand - pos[s_]) ** 2).sum(1))]
        lab[i] = lab[s_]
        pairs.append([int(i), s_])
    if lab is not None:
        core.coord.copy_(torch.tensor(pos, dtype=core.coord.dtype, device=core.coord.device))
        core.labels = lab
        core.lab_t.copy_(torch.tensor(lab, dtype=torch.long, device=core.lab_t.device))
        core.refresh_distance()
    return {"n_dead": int(len(dead)), "pairs": pairs, "mode": cfg_rv.get("mode", "copy")}


ACT_SPLIT = "val"   # 12/05: split read DURING training for node activity (overlap, roles, revive, coact).
                    # "val" = runs up to 12/04; "train" = from 11차 on (validation then only selects the epoch).


def act_idx(data):
    return data.idx[ACT_SPLIT]


@torch.no_grad()
def category_activity(model, data, n_samples=4096) -> np.ndarray:
    """mean |activity| of every node per task category (8) on ACT_SPLIT samples (validation up to 12/04) -> [8, n]."""
    core = model.core
    model.eval()
    vai = act_idx(data)                                     # 12/05: train or val, see ACT_SPLIT
    idx = np.random.default_rng(0).choice(vai, min(n_samples, len(vai)), replace=False)
    out, cnt = np.zeros((8, core.units)), np.zeros(8)
    for i in range(0, len(idx), 256):
        part = idx[i:i + 256]
        slots, q, qt, ag, _, pre = data.batch(part)
        sub = data.t["subtype"][torch.as_tensor(part, device=core.W.device)]
        cat = torch.where(qt == 0, sub, qt + 4).cpu().numpy()
        _, info = model(slots, q, qt, ag, pre)
        h = info["seq"].abs().mean(1).cpu().numpy()
        for c in range(8):
            sel = cat == c
            if sel.any():
                out[c] += h[sel].sum(0); cnt[c] += sel.sum()
    return out / np.maximum(cnt, 1)[:, None]


@torch.no_grad()
def task_revive(model, data, cfg_rv) -> dict:
    """12/01 user design (after one full training):
    1) group: every active node goes to the cluster of the task it is most active for (8 tasks, sizes vary;
       per-task activity share, single-node moves as in migrate, positions fixed afterwards);
    2) revive: switched-off nodes (mean |activity| < thr) are handed out to the 8 tasks in turn; each one is
       placed right next to that task's most active node (cycling through the task's top nodes) and copies all of
       its features: incoming weights K, W, bias, and half of its outgoing weights (Net2Wider split, so the
       output is unchanged before fine-tuning; small noise breaks the symmetry). It joins that task's cluster;
    3) the caller then fine-tunes with gamma = 0 (no spatial penalty)."""
    core = model.core
    act8 = category_activity(model, data, cfg_rv.get("samples", 4096))
    tot = act8.mean(0)
    thr = cfg_rv.get("thr", 0.01)
    dead = np.flatnonzero(tot < thr)
    roles = act8.copy(); roles[:, dead] = 0.0                       # dead nodes do not take part in the grouping
    info = {"n_dead": int(len(dead))}
    if cfg_rv.get("group", True):
        migrate(model, data, {"stay_below": cfg_rv.get("stay_below", 0.0), "refine": False}, roles=roles)
        info["group"] = core.migration
    if not cfg_rv.get("revive", True):
        return info
    share = roles / np.maximum(roles.sum(1, keepdims=True), 1e-12)
    prim = share.argmax(0)
    alive = np.setdiff1d(np.arange(core.units), dead)
    tops = {t: [int(i) for i in alive[np.argsort(-act8[t, alive])] if prim[i] == t] for t in range(8)}
    g = torch.Generator().manual_seed(int(cfg_rv.get("seed", 0)))
    K, W, b, R = core.K, core.W, core.b, model.readout.weight
    pos = core.coords.copy(); lab = np.asarray(core.labels).copy()
    dim = pos.shape[1]
    off = np.stack(np.meshgrid(*[np.arange(-2, 3)] * dim, indexing="ij"), -1).reshape(-1, dim).astype(float) * 0.5
    off = off[(off ** 2).sum(1) > 0]
    used = {t: 0 for t in range(8)}
    pairs = []
    order = [t for t in range(8) if tops[t]]
    for n_, i in enumerate(dead):
        t = order[n_ % len(order)]
        s_ = tops[t][used[t] % len(tops[t])]; used[t] += 1
        K[:, i] = K[:, s_]; W[:, i] = W[:, s_]; b[i] = b[s_]
        W[s_, :] *= 0.5; W[i, :] = W[s_, :]
        R[:, s_] *= 0.5; R[:, i] = R[:, s_]
        z = float(cfg_rv.get("noise", 0.01))
        if z > 0:
            K[:, i] *= 1 + z * torch.randn(K.shape[0], generator=g).to(K)
            W[:, i] *= 1 + z * torch.randn(W.shape[0], generator=g).to(W)
        cand = pos[s_] + off
        others = np.delete(pos, i, 0)
        free = np.sqrt(((cand[:, None] - others[None]) ** 2).sum(-1)).min(1) >= cfg_rv.get("min_gap", 0.4)
        cand = cand[free] if free.any() else cand
        pos[i] = cand[np.argmin(((cand - pos[s_]) ** 2).sum(1))]
        lab[i] = lab[s_]
        pairs.append([int(i), s_, int(t)])
    core.coord.copy_(torch.tensor(pos, dtype=core.coord.dtype, device=core.coord.device))
    core.labels = lab
    core.lab_t.copy_(torch.tensor(lab, dtype=torch.long, device=core.lab_t.device))
    core.centers.copy_(torch.tensor(np.stack([pos[lab == r].mean(0) for r in range(core.k)]),
                                    dtype=core.centers.dtype, device=core.centers.device))
    core.refresh_distance()
    info.update(pairs=pairs, sizes=np.bincount(lab, minlength=core.k).tolist(),
                per_task=[used[t] for t in range(8)])
    return info


def cluster_overlap(model, data, cfg_dyn) -> np.ndarray:
    """12/02 B1: task overlap of every cluster pair (0..1). Cluster profile = mean per-task activity (8 tasks) of its
    nodes, normalised to sum 1, then centred across clusters; overlap = (cosine + 1) / 2. Validation samples."""
    core = model.core
    act8 = category_activity(model, data, cfg_dyn.get("ovl_samples", 2048))
    lab = core.lab_t.cpu().numpy()
    k = core.k
    P = np.zeros((k, 8))
    for c in range(k):
        if (lab == c).any():
            v = act8[:, lab == c].mean(1)
            P[c] = v / max(v.sum(), 1e-12)
    alive = np.array([(lab == c).any() for c in range(k)])
    Pc = P - P[alive].mean(0)
    nrm = np.linalg.norm(Pc, axis=1, keepdims=True).clip(1e-12)
    o = ((Pc / nrm) @ (Pc / nrm).T + 1) / 2
    o[~alive] = 0
    o[:, ~alive] = 0
    return o


def merge_allowed(core, cfg_dyn, ids) -> torch.Tensor:
    """12/02 D1/D2: which cluster pairs may still merge. D1: none once only min_clusters are left. D2: only pairs
    whose task overlap >= merge_min_overlap and whose merged size <= max_size. Default: every pair."""
    k = len(ids)
    ok = torch.ones(k, k, dtype=torch.bool, device=core.lab_t.device)
    if k <= cfg_dyn.get("min_clusters", 1):
        return ok & False
    if "merge_min_overlap" in cfg_dyn:
        ok &= core.ovl[ids][:, ids] >= cfg_dyn["merge_min_overlap"]
    if "max_size" in cfg_dyn:
        sz = torch.stack([(core.lab_t == c).sum() for c in ids])
        ok &= (sz[:, None] + sz[None]) <= cfg_dyn["max_size"]
    return ok


def cluster_terms(core, cfg_dyn, ep=10 ** 9):
    """pair losses on cluster centres: attraction w_att * overlap * d^2 and floor w_floor * relu(floor - d)^2,
    floor = floor_max * (1 - overlap) (unrelated clusters keep apart, related ones may meet and merge).
    12/02 D1/D2: before merge_start only the floors act; pairs that may not merge get no attraction and a floor
    of at least block_gap (so they stay apart instead of overlapping without merging)."""
    lab = core.lab_t
    ids = torch.unique(lab)
    cen = torch.stack([core.coord[lab == c].mean(0) for c in ids])
    d = torch.cdist(cen, cen)
    o = core.ovl[ids][:, ids]
    iu = torch.triu_indices(len(ids), len(ids), 1, device=d.device)
    dd, oo = d[iu[0], iu[1]], o[iu[0], iu[1]]
    floor = cfg_dyn.get("floor_max", 6.0) * (1 - oo)
    att = oo
    if ep < cfg_dyn.get("merge_start", 1):
        att = torch.zeros_like(oo)
    else:
        allow = merge_allowed(core, cfg_dyn, ids)[iu[0], iu[1]]
        if not bool(allow.all()):
            att = torch.where(allow, oo, torch.zeros_like(oo))
            floor = torch.where(allow, floor, floor.clamp_min(cfg_dyn.get("block_gap", 3.0)))
    return (cfg_dyn.get("w_att", 0.01) * (att * dd.pow(2)).sum()
            + cfg_dyn.get("w_floor", 1.0) * Fn.relu(floor - dd).pow(2).sum())


def cluster_rigid_grad(core):
    """every node of a cluster gets the mean coordinate gradient of its cluster -> clusters move as a whole."""
    g = core.coord.grad
    if g is None:
        return
    lab = core.lab_t
    out = torch.zeros_like(g)
    for c in torch.unique(lab):
        m = lab == c
        out[m] = g[m].mean(0)
    core.coord.grad = out


@torch.no_grad()
def cluster_merge_step(core, cfg_dyn, ep) -> int:
    """merge clusters whose centres are closer than merge_dist (the lower id keeps the label). Returns merges."""
    lab = core.lab_t
    n = 0
    if ep < cfg_dyn.get("merge_start", 1):
        return 0
    if cfg_dyn.get("snap_merge"):                 # 12/07 ablation "merge only": no gradual movement (coord_lr 0). Every
        if ep % cfg_dyn.get("ovl_every", 10):     # ovl_every epochs, allowed pairs (overlap / size rule) merge greedily by
            return 0                              # overlap, each cluster at most once per step; the merged-in cluster is
        used = set()                              # translated rigidly onto the centre of the cluster it joins.
        while True:
            ids_t = torch.unique(lab); ids = ids_t.tolist()
            if len(ids) < 2:
                break
            o = torch.where(merge_allowed(core, cfg_dyn, ids_t), core.ovl[ids_t][:, ids_t], torch.full((len(ids), len(ids)), -1.0, device=lab.device))
            o.fill_diagonal_(-1.0)
            for c in used:
                o[ids.index(c), :] = -1.0; o[:, ids.index(c)] = -1.0
            v, ix = o.flatten().max(0)
            if float(v) < 0:
                break
            a, b = sorted((ids[int(ix) // len(ids)], ids[int(ix) % len(ids)]))
            ma, mb = lab == a, lab == b
            core.coord.data[mb] += core.coord.data[ma].mean(0) - core.coord.data[mb].mean(0)
            lab[mb] = a; used.add(a); n += 1
        core.labels = lab.cpu().numpy()
        return n
    while True:
        ids_t = torch.unique(lab)
        ids = ids_t.tolist()
        if len(ids) < 2:
            break
        cen = torch.stack([core.coord[lab == c].mean(0) for c in ids])
        d = torch.cdist(cen, cen) + torch.eye(len(ids), device=cen.device) * 1e9
        d = torch.where(merge_allowed(core, cfg_dyn, ids_t), d, torch.full_like(d, 1e9))   # D1/D2
        v, ix = d.flatten().min(0)
        if float(v) >= cfg_dyn.get("merge_dist", 1.5):
            break
        a, b = sorted((ids[int(ix) // len(ids)], ids[int(ix) % len(ids)]))
        lab[lab == b] = a
        n += 1
    core.labels = lab.cpu().numpy()
    return n


REVIVE_METHODS = ["mean", "p25", "p75", "noise25", "noise50", "mix", "half", "orth", "random"]


@torch.no_grad()
def revive_during(model, data, cfg_rv, ep, opt, log: list) -> int:
    """12/02 B2: during training, switched-off nodes (mean |activity| < thr) get new incoming weights and move next
    to the most active node of a task (tasks in turn). Each revived node gets a different init method (in turn):
    mean / p25 / p75 = element-wise mean / 25th / 75th percentile of the incoming weights [K col; W col; b] of the
    alive nodes in the source's cluster; noise25 / noise50 = source x (1 + 0.25 / 0.5 N(0,1)); mix = random convex
    mix of 2-3 top nodes of the task; half = source with a random half of the entries re-drawn; orth = random
    direction orthogonal to the cluster members, scaled to their mean norm; random = fresh random (control).
    Outgoing weights (W row, readout column) start small (0.1 x their std) so the output barely changes.
    Adam moments of the touched entries are reset. Each revival is logged (node, epoch, method, task, source)."""
    core = model.core
    act8 = category_activity(model, data, cfg_rv.get("samples", 2048))
    tot = act8.mean(0)
    dead = np.flatnonzero(tot < cfg_rv.get("thr", 0.01))
    if len(dead) == 0:
        return 0
    alive = np.setdiff1d(np.arange(core.units), dead)
    share = act8 / np.maximum(act8.sum(1, keepdims=True), 1e-12)
    prim = share.argmax(0)
    tops = {t: [int(i) for i in alive[np.argsort(-act8[t, alive])] if prim[i] == t] for t in range(8)}
    tasks = [t for t in range(8) if tops[t]]
    methods = cfg_rv.get("methods", REVIVE_METHODS)
    g = torch.Generator().manual_seed(1000 + int(ep))
    K, W, b, R = core.K, core.W, core.b, model.readout.weight
    lab = core.lab_t
    pos = core.coord.detach().clone()
    base = len(log)

    def vec(j):
        return torch.cat([K[:, j], W[:, j], b[j:j + 1]])

    def rnd(n, sd):
        return torch.randn(n, generator=g).to(K) * sd

    for n_, i in enumerate(dead):
        i = int(i)
        k_ = base + n_
        t = tasks[k_ % len(tasks)]
        meth = methods[k_ % len(methods)]
        s_ = tops[t][(k_ // len(tasks)) % len(tops[t])]
        mem = [int(j) for j in alive if int(lab[j]) == int(lab[s_])]
        Vm = torch.stack([vec(j) for j in mem])                       # [m, d]
        vs = vec(s_)
        if meth == "mean":
            v = Vm.mean(0)
        elif meth in ("p25", "p75"):
            v = torch.quantile(Vm, 0.25 if meth == "p25" else 0.75, dim=0)
        elif meth in ("noise25", "noise50"):
            v = vs * (1 + (0.25 if meth == "noise25" else 0.5) * torch.randn(vs.shape, generator=g).to(vs))
        elif meth == "mix":
            src = tops[t][:3]
            w = torch.distributions.Dirichlet(torch.ones(len(src))).sample()
            v = sum(float(wi) * vec(j) for wi, j in zip(w, src))
        elif meth == "half":
            v = vs.clone()
            m = torch.rand(vs.shape, generator=g) < 0.5
            v[m] = rnd(int(m.sum()), float(vs.std()))
        elif meth == "orth":
            q, _ = torch.linalg.qr(Vm.T)                              # basis of the members' span
            r = rnd(vs.numel(), 1.0)
            r = r - q @ (q.T @ r)
            v = r / r.norm().clamp_min(1e-9) * Vm.norm(dim=1).mean()
        else:                                                         # random
            v = rnd(vs.numel(), float(Vm.std()))
        nK = K.shape[0]
        K[:, i] = v[:nK]
        W[:, i] = v[nK:nK + W.shape[0]]
        b[i] = v[-1]
        W[i, :] = rnd(W.shape[1], 0.1 * float(W.std()))
        R[:, i] = rnd(R.shape[0], 0.1 * float(R.std()))
        for p_, sl in ((K, (slice(None), i)), (W, (slice(None), i)), (W, (i, slice(None))), (b, (i,)), (R, (slice(None), i))):
            st = opt.state.get(p_, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in st:
                    st[key][sl] = 0
        dim = pos.shape[1]
        off = torch.stack(torch.meshgrid(*[torch.arange(-2, 3)] * dim, indexing="ij"), -1).reshape(-1, dim).float() * 0.5
        off = off[(off ** 2).sum(1) > 0].to(pos)
        cand = pos[s_] + off
        others = torch.cat([pos[:i], pos[i + 1:]])
        free = torch.cdist(cand, others).min(1).values >= 0.4
        cand = cand[free] if bool(free.any()) else cand
        pos[i] = cand[((cand - pos[s_]) ** 2).sum(1).argmin()]
        lab[i] = lab[s_]
        log.append({"node": i, "epoch": int(ep), "method": meth, "task": int(t), "source": int(s_)})
        if cfg_rv.get("grace"):                                       # D4: penalty-free for `grace` epochs
            gu = getattr(core, "grace_until", {}); gu[i] = int(ep) + int(cfg_rv["grace"]); core.grace_until = gu
    core.coord.copy_(pos)
    core.labels = lab.cpu().numpy()
    core.refresh_distance()
    return int(len(dead))


@torch.no_grad()
def coact_corr(model, data, cfg_dyn) -> np.ndarray:
    """12/02 T4: correlation between nodes of their time-averaged activity over validation samples (dead nodes -> 0)."""
    core = model.core
    model.eval()
    vai = act_idx(data)                                     # 12/05: train or val, see ACT_SPLIT
    idx = np.random.default_rng(0).choice(vai, min(cfg_dyn.get("coact_samples", 1024), len(vai)), replace=False)
    H = []
    for i in range(0, len(idx), 256):
        slots, q, qt, ag, _, pre = data.batch(idx[i:i + 256])
        _, info = model(slots, q, qt, ag, pre)
        H.append(info["seq"].mean(1).cpu().numpy())
    H = np.concatenate(H)
    sd = H.std(0)
    Z = (H - H.mean(0)) / np.where(sd > 1e-8, sd, 1.0)
    C = (Z.T @ Z) / len(Z)
    C[sd <= 1e-8] = 0; C[:, sd <= 1e-8] = 0
    np.fill_diagonal(C, 0)
    model.train()
    return C


def coact_terms(core, cfg_dyn):
    """attraction w_att * corr * d^2 for positively correlated pairs, floor repulsion w_rep * |corr| * relu(R - d)^2 for
    negatively correlated pairs (mean over pairs). The spatial penalty does not move coordinates in this mode."""
    d = torch.cdist(core.coord, core.coord)
    C = core.coact
    pos, neg = C.clamp(min=0), (-C).clamp(min=0)
    n = d.shape[0]
    return (cfg_dyn.get("w_att", 0.01) * (pos * d.pow(2)).sum()
            + cfg_dyn.get("w_rep", 0.1) * (neg * Fn.relu(cfg_dyn.get("rep_dist", 3.0) - d).pow(2)).sum()) / n


def load_opt_state(opt, saved: dict) -> None:
    """Load an optimizer checkpoint. Checkpoints written by code with another parameter registration order
    (12/02: seRNN K and W were registered W-first for a few hours) are matched to the parameters by shape."""
    params = [p for g in opt.param_groups for p in g["params"]]
    states = saved.get("state", {})
    ok = all(i not in states or "exp_avg" not in states[i] or tuple(states[i]["exp_avg"].shape) == tuple(p.shape)
             for i, p in enumerate(params))
    if ok:
        opt.load_state_dict(saved)
        return
    pool = [states[i] for i in sorted(states)]
    used, new_state = set(), {}
    for i, p in enumerate(params):
        for j, st in enumerate(pool):
            if j not in used and "exp_avg" in st and tuple(st["exp_avg"].shape) == tuple(p.shape):
                new_state[i] = st; used.add(j); break
    fixed = {"state": new_state, "param_groups": saved["param_groups"]}
    opt.load_state_dict(fixed)
    print("  optimizer state re-matched by parameter shape (checkpoint from another parameter order)", flush=True)


def cost_swap(core, cfg_dyn, rng, model=None, data=None) -> int:
    """v1 dynamic team (BIMT-style): for max_pairs nodes, take the partner that lowers the wiring cost
    sum |W| D the most; accept only if the cost goes down.
    select = "random" (default) | "low_use" (12/02 user: switched-off nodes first, then the least used ones;
    much used nodes are never candidates; usage = mean |activity| on validation samples, measured every epoch)."""
    aw = core.w_eff().detach().abs()
    n_sw = 0
    k = cfg_dyn.get("max_pairs", 10)
    if cfg_dyn.get("select", "random") == "low_use":
        use = category_activity(model, data, cfg_dyn.get("use_samples", 1024)).mean(0)
        cand = np.argsort(use, kind="stable")[:k]
    else:
        cand = rng.choice(core.units, k, replace=False)
    for i in cand:
        i = int(i)
        base = float((aw * core.D).sum())
        best, bj = base, None
        for j in range(core.units):
            if j == i:
                continue
            core.swap(i, j)
            c = float((aw * core.D).sum())
            core.swap(i, j)
            if c < best - 1e-9:
                best, bj = c, j
        if bj is not None:
            core.swap(i, bj); n_sw += 1
    return n_sw


# ---------------------------------------------------------------------- one run
def run_one(cfg, data: Data, results_dir: Path, device):
    t0 = time.time()
    seed = int(cfg["seed"])
    torch.manual_seed(seed); np.random.seed(seed)
    tr = cfg["train"]
    global ACT_SPLIT
    ACT_SPLIT = tr.get("act_split", "val")                    # 12/05: default keeps earlier runs reproducible
    assert ACT_SPLIT in ("train", "val"), ACT_SPLIT
    model = Model(cfg, data.meta, seed).to(device)
    enc_src = None
    if int(tr.get("stage", 2)) == 2 and data.feat is not None:
        enc_src = "features:" + data.feat_encoder                # encoder already applied (precompute.py)
    elif int(tr.get("stage", 2)) == 2:
        enc_src = tr.get("encoder", "auto")
        if enc_src == "auto":
            mode = cfg["model"].get("slot_mode", "pool")       # the encoder must have been trained with the same input mode
            hits = [r for r in ledger(results_dir) if r.get("status") == "ok" and r["config"]["train"].get("stage") == 1
                    and r["config"]["model"].get("slot_mode", "pool") == mode]
            if not hits:
                raise FileNotFoundError("no stage-1 encoder in this results folder: run config/v2_00_stage1.json first")
            enc_src = hits[-1]["run_id"]
        enc_path = Path(enc_src) if str(enc_src).endswith(".pt") else results_dir / "encoders" / f"{enc_src}.pt"
        model.enc.load_state_dict(torch.load(enc_path, map_location=device))   # a .pt path = encoder shared from another account
        for p in model.enc.parameters():
            p.requires_grad_(False)
    ft = cfg.get("finetune", {})
    ft_info = {}
    if ft.get("from_run"):                                    # P5: continue a saved run, only some nodes trainable
        sd_ = torch.load(results_dir / "weights" / f"{ft['from_run']}.pt", map_location=device)
        for k_, v_ in model.state_dict().items():              # older weights lack new buffers (e.g. core.live)
            sd_.setdefault(k_, v_.clone())
        model.load_state_dict(sd_)
        if ft.get("migrate_first"):                           # 12/01 user idea: move nodes AFTER training, then fine-tune
            ft_info["before_move_test"] = scores(predict(model, data, data.idx["test"]), data.s, data.idx["test"])
            migrate(model, data, ft["migrate_first"])
            ft_info["migration"] = model.core.migration
            ft_info["after_move_test"] = scores(predict(model, data, data.idx["test"]), data.s, data.idx["test"])
            print(f"  post-training move: {model.core.migration}  mean4 {ft_info['before_move_test']['mean4']:.4f}"
                  f" -> {ft_info['after_move_test']['mean4']:.4f}", flush=True)
        if ft.get("task_revive"):                             # 12/01 user design: group by task, revive next to top nodes
            ft_info["before_revive_test"] = scores(predict(model, data, data.idx["test"]), data.s, data.idx["test"])
            ft_info["task_revive"] = task_revive(model, data, ft["task_revive"])
            ft_info["after_revive_test"] = scores(predict(model, data, data.idx["test"]), data.s, data.idx["test"])
            tr_ = ft_info["task_revive"]
            print(f"  task revive: dead {tr_['n_dead']}, per task {tr_.get('per_task')}, sizes {tr_.get('sizes')}  mean4 "
                  f"{ft_info['before_revive_test']['mean4']:.4f} -> {ft_info['after_revive_test']['mean4']:.4f}", flush=True)
        if ft.get("revive"):                                  # 12/01 user idea: reuse switched-off nodes
            ft_info["before_revive_test"] = scores(predict(model, data, data.idx["test"]), data.s, data.idx["test"])
            ft_info["revive"] = revive(model, data, ft["revive"])
            ft_info["after_revive_test"] = scores(predict(model, data, data.idx["test"]), data.s, data.idx["test"])
            print(f"  revive: {ft_info['revive']['n_dead']} dead nodes ({ft_info['revive']['mode']})  mean4 "
                  f"{ft_info['before_revive_test']['mean4']:.4f} -> {ft_info['after_revive_test']['mean4']:.4f}", flush=True)
        dmg = ft.get("damage")
        if dmg:                                               # (a) damage-and-repair: noise on one module's weights
            g = torch.Generator().manual_seed(int(dmg.get("seed", 0)))
            dn = torch.tensor(dmg["nodes"]); z = float(dmg["noise"])
            with torch.no_grad():
                K, W = model.core.K, model.core.W
                K[:, dn] += (z * K.std() * torch.randn(K.shape[0], len(dn), generator=g)).to(K.device)
                W[dn, :] += (z * W.std() * torch.randn(len(dn), W.shape[1], generator=g)).to(W.device)
                W[:, dn] += (z * W.std() * torch.randn(W.shape[0], len(dn), generator=g)).to(W.device)
            ft_info["damaged_test"] = scores(predict(model, data, data.idx["test"]), data.s, data.idx["test"])
            ft_info["damage"] = {"nodes": dmg["nodes"], "noise": z}
        if ft.get("which", "all") != "all":
            nodes = torch.tensor(ft["nodes"], device=device)
            sel = torch.zeros(model.core.units, device=device); sel[nodes] = 1
            gm = {}
            for n_, p_ in model.named_parameters():
                z = torch.zeros_like(p_)
                if n_ == "core.K":
                    z[:, nodes] = 1
                elif n_ == "core.W":
                    z[nodes, :] = 1; z[:, nodes] = 1
                elif n_ == "core.b":
                    z[nodes] = 1
                elif n_ == "readout.weight":
                    z[:, nodes] = 1
                gm[n_] = z
            model.grad_masks = gm
            model.frozen_vals = {n_: p_.detach().clone() for n_, p_ in model.named_parameters()}
    params = [p for n_, p in model.named_parameters() if p.requires_grad and n_ != "core.coord"]
    opt = torch.optim.Adam(params, lr=tr["lr"], weight_decay=tr.get("weight_decay", 0.0))
    dyn_cfg = cfg["layout"].get("dynamic", {}) if not ft.get("from_run") else {}
    dyn = getattr(model.core, "dyn", "fixed") if not ft.get("from_run") else "fixed"
    copt = torch.optim.Adam([model.core.coord], lr=dyn_cfg.get("coord_lr", 0.01)) if dyn in ("position", "migrate", "cluster_merge", "coact") else None
    start0 = model.core.coord.detach().clone() if dyn != "fixed" else None
    acc_grad, swaps, rng_sw = None, [], np.random.default_rng(seed)
    cm_hist, revive_log = [], []                               # 12/02 B1 cluster count per epoch, B2 revivals
    gamma = float(cfg["reg"]["gamma"]) if cfg["model"].get("core", "sernn") == "sernn" else 0.0
    tri, vai, tei = data.idx["train"], data.idx["val"], data.idx["test"]
    w_np = sample_weights(data.s["qtype"][tri], tr.get("loss_weighting", "samples"))
    if ft.get("target_category") is not None:                 # fine-tuning aimed at one task category (×target_weight)
        cat = np.where(data.s["qtype"][tri] == 0, data.s["agroup"][tri], data.s["qtype"][tri] + 4)
        w_np = np.where(cat == int(ft["target_category"]), w_np * float(ft.get("target_weight", 3.0)), w_np)
        w_np = w_np / w_np.mean()
    w_all = torch.tensor(w_np, device=device)
    best, best_ep, best_state, hist, low = -1.0, 0, None, [], 0
    # 11/30: per-epoch checkpoint so a shutdown resumes from the last finished epoch
    ckpt = results_dir / "ckpt" / f"{cfg['run_id']}.pt"
    first_ep = 1
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        for k_, v_ in model.state_dict().items():              # checkpoints from older code lack new buffers (e.g. core.live)
            ck["model"].setdefault(k_, v_.clone())
            if ck.get("best_state") is not None:
                ck["best_state"].setdefault(k_, v_.clone())
        model.load_state_dict(ck["model"]); load_opt_state(opt, ck["opt"])
        if copt is not None and ck.get("copt"):
            copt.load_state_dict(ck["copt"])
        best, best_ep, best_state, hist, low = ck["best"], ck["best_ep"], ck["best_state"], ck["hist"], ck["low"]
        swaps = ck.get("swaps", swaps)
        if ck.get("migration"): model.core.migration = ck["migration"]
        cm_hist, revive_log = ck.get("cm_hist", []), ck.get("revive_log", [])
        if ck.get("grace_until"): model.core.grace_until = ck["grace_until"]   # D4: keep grace epochs across a resume
        np.random.set_state(ck["np_rng"]); torch.set_rng_state(ck["torch_rng"].cpu())   # loaded with map_location=cuda on Colab: must be a CPU ByteTensor
        if hasattr(model.core, "lab_t"):
            model.core.labels = model.core.lab_t.cpu().numpy()
        first_ep = ck["epoch"] + 1
        t0 -= ck.get("elapsed", 0.0)
        print(f"  resumed from checkpoint after epoch {ck['epoch']}", flush=True)
    stop_now = False
    for ep in range(first_ep, tr["epochs"] + 1):
        if stop_now:
            break
        t_ep = time.time()
        model.train()
        perm = np.random.permutation(len(tri))
        tot = pen_tot = 0.0
        nb = 0
        for i in range(0, len(perm), tr["batch"]):
            bi = perm[i:i + tr["batch"]]
            slots, q, qt, ag, y, pre = data.batch(tri[bi])
            logits, info = model(slots, q, qt, ag, pre)
            loss = (Fn.cross_entropy(logits, y, reduction="none") * w_all[bi]).mean()
            pen = model.core.penalty(gamma) if gamma else loss.new_zeros(())
            extra = loss.new_zeros(())
            if "gate" in info:
                g = info["gate"]
                p = g / g.sum(1, keepdim=True).clamp(min=1e-6)
                ent = -(p * (p + 1e-8).log()).sum(1).mean()
                bal = ((p.mean(0) - 1.0 / g.shape[1]) ** 2).sum()
                extra = extra + tr.get("gate_entropy", 0.05) * ent + tr.get("gate_balance", 1.0) * bal
                extra = extra + tr.get("gate_l1", 0.0) * g.mean()  # few active clusters per question (combination code)
            if model.aux is not None:
                tgt = aux_targets(slots)
                seq = info["seq"][:, :26]
                lab = model.core.lab_t
                for j, head in enumerate(model.aux):
                    pred_j = head(seq[..., lab == j]).squeeze(-1)
                    extra = extra + tr.get("aux_weight", 0.1) * Fn.mse_loss(pred_j, tgt[..., j]) / 4
            if dyn in ("position", "migrate", "coact"):          # migrate: zero until the moves (core.moving())
                extra = extra + model.core.repulsion(dyn_cfg.get("repulsion", 0.01), dyn_cfg.get("min_dist", 0.5))
                if dyn == "migrate" and dyn_cfg.get("cluster_gap") and model.core.moving():
                    # 11/30 user idea: nodes of different clusters keep at least cluster_gap apart (clusters may drift)
                    c_ = model.core.coord
                    d_ = torch.cdist(c_, c_)
                    diff_ = model.core.lab_t[:, None] != model.core.lab_t[None]
                    extra = extra + dyn_cfg.get("gap_weight", 1.0) * Fn.relu(dyn_cfg["cluster_gap"] - d_[diff_]).pow(2).sum() / 2
            if dyn == "coact":                                 # 12/02 T4: co-activation attraction
                extra = extra + coact_terms(model.core, dyn_cfg)
            if dyn == "cluster_merge":                         # 12/02 B1: cluster attraction (task overlap) and floors
                extra = extra + cluster_terms(model.core, dyn_cfg, ep)
            total = loss + pen + extra
            opt.zero_grad(set_to_none=True)
            if dyn in ("position", "vector_swap", "migrate", "cluster_merge", "coact"):
                model.core.coord.grad = None
            total.backward()
            if dyn == "cluster_merge":
                cluster_rigid_grad(model.core)
            if dyn == "vector_swap" and model.core.coord.grad is not None:
                acc_grad = model.core.coord.grad.detach().clone() if acc_grad is None else acc_grad + model.core.coord.grad
            if getattr(model, "grad_masks", None):
                for n_, p_ in model.named_parameters():
                    if p_.grad is not None and n_ in model.grad_masks:
                        p_.grad *= model.grad_masks[n_]
            for p_ in params:                                   # per-tensor clipping (Keras clipnorm)
                if p_.grad is not None:
                    torch.nn.utils.clip_grad_norm_([p_], tr.get("clip", 1.0))
            opt.step()
            if copt is not None and ep > dyn_cfg.get("start_epoch", 1) and model.core.moving():   # from epoch 2
                copt.step(); model.core.clip_box()
                if dyn == "migrate" and dyn_cfg.get("refine_radius"):   # 11/30: refinement stays local (without it
                    with torch.no_grad():                               # 76 nodes drifted into one cluster)
                        cen_ = model.core.centers[model.core.lab_t]
                        v_ = model.core.coord - cen_
                        nr_ = v_.norm(dim=1, keepdim=True).clamp_min(1e-9)
                        model.core.coord.copy_(cen_ + v_ * torch.clamp(dyn_cfg["refine_radius"] / nr_, max=1.0))
            if getattr(model, "grad_masks", None):              # weight decay would move frozen entries: restore them
                with torch.no_grad():
                    for n_, p_ in model.named_parameters():
                        if n_ in model.grad_masks:
                            m_ = model.grad_masks[n_]
                            p_.mul_(m_).add_(model.frozen_vals[n_] * (1 - m_))
            tot += float(loss); pen_tot += float(pen); nb += 1
        if not np.isfinite(tot):
            hist.append({"epoch": ep, "loss": None})
            break
        n_sw = 0
        if ep >= dyn_cfg.get("start_epoch", 1):
            if dyn == "vector_swap" and acc_grad is not None:
                n_sw = vector_swap(model.core, acc_grad, dyn_cfg)
            elif dyn == "role_swap":
                n_sw = role_swap(model, data, ep, dyn_cfg, tr["epochs"])
            elif dyn == "cost_swap":
                n_sw = cost_swap(model.core, dyn_cfg, rng_sw, model, data)
            elif dyn == "importance_relayout" and ep in dyn_cfg.get("relayout_epochs", [10]):
                n_sw = importance_relayout(model, data, dyn_cfg)
                print(f"  importance relayout at epoch {ep}: {n_sw} nodes changed region", flush=True)
            elif dyn == "migrate" and ep in dyn_cfg.get("migrate_epochs", [5]):
                n_sw = migrate(model, data, dyn_cfg)
                print(f"  migrate at epoch {ep}: {model.core.migration}", flush=True)
        if dyn == "migrate" and model.core.moving():
            model.core.refresh_distance()                       # keep D (saved, used by analyses) in step
        if dyn == "coact" and (ep == 1 or ep % dyn_cfg.get("coact_every", 1) == 0):
            with torch.no_grad():
                model.core.coact.copy_(torch.tensor(coact_corr(model, data, dyn_cfg), dtype=model.core.coact.dtype))
        if dyn in ("coact", "position"):
            model.core.refresh_distance()
        if dyn == "cluster_merge":
            n_m = cluster_merge_step(model.core, dyn_cfg, ep)
            if ep == 1 or ep % dyn_cfg.get("ovl_every", 10) == 0:
                with torch.no_grad():
                    model.core.ovl.copy_(torch.tensor(cluster_overlap(model, data, dyn_cfg), dtype=model.core.ovl.dtype))
            model.core.refresh_distance()
            cm_hist.append({"epoch": ep, "clusters": int(len(torch.unique(model.core.lab_t))), "merged": n_m})
            print(f"  clusters: {cm_hist[-1]['clusters']} (merged {n_m})", flush=True)
        rv = dyn_cfg.get("revive")
        if rv and ep % rv.get("every", 10) == 0 and ep <= rv.get("until", 90):
            n_rv = revive_during(model, data, rv, ep, opt, revive_log)
            print(f"  revive at epoch {ep}: {n_rv} nodes", flush=True)
        if hasattr(model.core, "grace"):                       # D4: nodes still in grace skip the spatial penalty
            gu = getattr(model.core, "grace_until", {})
            with torch.no_grad():
                model.core.grace.fill_(1.0)
                for i_, u_ in gu.items():
                    if u_ > ep:
                        model.core.grace[i_] = 0.0
        acc_grad = None
        swaps.append(n_sw)
        sc = scores(predict(model, data, vai), data.s, vai)
        hist.append({"epoch": ep, "sec": round(time.time() - t_ep, 2), "loss": round(tot / nb, 5), "penalty": round(pen_tot / nb, 5),
                     "val_mean4": sc["mean4"], "val_acc_all": sc["acc_all"]})
        print(f"  epoch {ep}: loss={tot / nb:.4f} pen={pen_tot / nb:.4f} val_mean4={sc['mean4']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if sc["mean4"] > best:
            best, best_ep, low = sc["mean4"], ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            low += 1
        if tr.get("patience") and low >= tr["patience"]:
            stop_now = True
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
                    "copt": copt.state_dict() if copt is not None else None, "best": best, "best_ep": best_ep,
                    "best_state": best_state, "hist": hist, "low": low, "swaps": swaps, "migration": getattr(model.core, "migration", None), "cm_hist": cm_hist, "revive_log": revive_log,
                    "grace_until": getattr(model.core, "grace_until", None), "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                    "elapsed": time.time() - t0}, tmp)
        tmp.replace(ckpt)                                       # atomic: a cut mid-write keeps the previous checkpoint
        if stop_now:
            break
    model.load_state_dict(best_state)
    val = scores(predict(model, data, vai), data.s, vai)
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    sync(); t_inf = time.time()
    pred_te = predict(model, data, tei)                     # 12/03: inference time on the whole test split
    sync(); t_inf = time.time() - t_inf
    test = scores(pred_te, data.s, tei)
    # 12/03 compute record: parameters, training and inference time, memory (for model-to-model comparison)
    n_par = lambda mod: int(sum(p_.numel() for p_ in mod.parameters())) if mod is not None else 0
    secs = [h_["sec"] for h_ in hist if h_.get("sec") is not None]
    compute = {"params_trainable": int(sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)),
               "params_core": n_par(model.core), "params_objx": n_par(model.objx), "params_readout": n_par(model.readout),
               "params_encoder_frozen": n_par(model.enc),
               "train_seconds_total": round(time.time() - t0, 1),
               "sec_per_epoch_median": round(float(np.median(secs)), 2) if secs else None,
               "epochs_timed": len(secs),
               "infer_seconds_test": round(t_inf, 2), "infer_ms_per_sample": round(1000 * t_inf / max(len(tei), 1), 4),
               "infer_batch": 1024, "test_samples": int(len(tei)),
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None}
    print("  compute:", compute, flush=True)
    files = {}
    for sub in ("weights", "encoders", "activity"):
        (results_dir / sub).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), results_dir / "weights" / f"{cfg['run_id']}.pt")
    files["weights"] = f"weights/{cfg['run_id']}.pt"
    if int(tr.get("stage", 2)) == 1:
        torch.save(model.enc.state_dict(), results_dir / "encoders" / f"{cfg['run_id']}.pt")
        files["encoder"] = f"encoders/{cfg['run_id']}.pt"
    struct = {}
    if cfg["model"].get("core", "sernn") == "sernn":
        core = model.core
        w = core.w_eff().detach().cpu().numpy()
        aw = np.abs(w)
        dist = core.D.cpu().numpy()
        off = ~np.eye(len(aw), dtype=bool)
        struct = {"edges_active": int((aw > 0.01).sum()), "wiring_cost": round(float((aw * dist).sum()), 3)}
        from module_analysis import modules
        thr = np.quantile(aw[off], 0.9)
        a = ((aw >= thr) & off).astype(float); a = np.maximum(a, a.T)
        lab = modules(a); k = a.sum(1); m2 = k.sum()
        struct["Q"] = round(float(((a - np.outer(k, k) / m2) * (lab[:, None] == lab[None])).sum() / m2), 4) if m2 else 0.0
        if cfg["eval"].get("activity", True):
            act = activity(model, data, tei)
            if act is not None:
                np.savez(results_dir / "activity" / f"{cfg['run_id']}.npz", coords=core.coords, regions=core.region_of(),
                         regions_start=core.labels,
                         w_eff=w, **act)
                files["activity"] = f"activity/{cfg['run_id']}.npz"
    elif cfg["model"].get("core") == "lstm" and cfg["eval"].get("activity", True):
        act = activity(model, data, tei)
        if act is not None:
            from model import make_coords
            c, lab = make_coords("grid", 3, 100)
            np.savez(results_dir / "activity" / f"{cfg['run_id']}.npz", coords=c, regions=lab, **act)
            files["activity"] = f"activity/{cfg['run_id']}.npz"
    dyn_info = {"method": dyn}
    if dyn != "fixed":
        disp = (model.core.coord.detach() - start0).norm(dim=1)
        dyn_info.update(swaps_total=int(sum(swaps)), swaps_per_epoch=swaps, mean_displacement=round(float(disp.mean()), 4),
                        nodes_changed_cluster=int((model.core.region_of() != np.asarray(model.core.labels)).sum()))
        if getattr(model.core, "migration", None):
            dyn_info["migration"] = model.core.migration
        if cm_hist:
            dyn_info["cluster_history"] = cm_hist
        if revive_log:
            dyn_info["revive_log"] = revive_log
    if ft.get("from_run"):
        ft_info.update(from_run=ft["from_run"], which=ft.get("which"), kind=ft.get("kind"), n_nodes=len(ft.get("nodes", [])))
    rec = {"run_id": cfg["run_id"], "experiment": cfg["experiment"], "status": "ok", "dynamics": dyn_info, "finetune": ft_info,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": cfg, "encoder_from": enc_src,
           "metrics": {"best_epoch": best_ep, "epochs_run": len(hist), "val": val, "test": test},
           "structure": struct, "compute": compute, "history": hist, "files": files, "seconds": round(time.time() - t0, 1),
           "n_samples": {k: int(len(v)) for k, v in data.idx.items()},
           "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "device": str(device)}}
    (results_dir / "runs").mkdir(parents=True, exist_ok=True)
    (results_dir / "runs" / f"{cfg['run_id']}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    if ckpt.exists():
        ckpt.unlink()                                          # run finished: checkpoint no longer needed
    with open(results_dir / "ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{cfg['run_id']}] done in {rec['seconds']}s best_epoch={best_ep} val_mean4={val['mean4']} "
          f"test_mean4={test['mean4']}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp"); ap.add_argument("--set", action="append", default=[]); ap.add_argument("--name")
    ap.add_argument("--only"); ap.add_argument("--seeds"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-runs", type=int, default=0)
    args = ap.parse_args()
    runs = expand(args)
    results_dir = resolve(runs[0]["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    done = {r["run_id"] for r in ledger(results_dir) if r.get("status") == "ok"}
    todo = [c for c in runs if c["run_id"] not in done]
    if args.max_runs:
        todo = todo[:args.max_runs]
    for c in runs:
        print(("skip " if c["run_id"] in done else "run  ") + c["run_id"], flush=True)
    if args.dry_run or not todo:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    data = Data(todo[0], device)
    for cfg in todo:
        print(f"[{cfg['run_id']}] start", flush=True)
        run_one(cfg, data, results_dir, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
