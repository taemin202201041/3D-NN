"""12/05: where does one training step spend its time, and do speed-ups keep the numbers identical?

    python speed_check.py --ledger <ledger.jsonl> --name D2_P3_merge_cap45 --encoder <enc.pt> [--steps 12]

Replicates the train.py step (loss, spatial penalty, cluster terms, backward, rigid cluster gradient,
per-tensor clipping, Adam step, coordinate step) for one saved config, with these switches:
  clip=foreach   per-tensor clipping in one grouped call (same formula as clip_grad_norm_ per tensor)
  cluster=vec    cluster centres / rigid gradient with index_add, ids cached (labels only change at epoch end)
  core=jit       the 26-step recurrence as a TorchScript function (same operations)
  sync=epoch     loss / penalty read once at the end instead of float() every batch (matters on GPU only)
Every variant starts from the same weights and RNG state and sees the same batches; the script reports
time per step and the largest parameter difference to the baseline after the run.
Training data only (no validation or test samples are used).
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

import train as T
from model import Model


@torch.jit.script
def rec_relu(U: torch.Tensor, W: torch.Tensor, lk: float, mg: torch.Tensor):
    h = U.new_zeros(U.shape[0], U.shape[2])
    seq = []
    for t in range(U.shape[1]):
        new = torch.relu(U[:, t] + h @ W)
        h = (1 - lk) * h + lk * new
        h = h * mg
        seq.append(h)
    return h, torch.stack(seq, 1)


def jit_forward(core):
    def fwd(x, extra=None):
        U = x @ (core.K * core.Min) + core.b
        h, seq = rec_relu(U, core.w_eff(), float(core.leak), core.node_mask * core.gain)
        return h * core.out_mask, {"seq": seq}
    return fwd


class ClusterCache:
    def __init__(self, core, cfg_dyn):
        lab = core.lab_t
        self.ids, self.inv, cnt = torch.unique(lab, return_inverse=True, return_counts=True)
        self.cnt = cnt.to(core.coord.dtype)[:, None]
        k = len(self.ids)
        self.iu = torch.triu_indices(k, k, 1, device=lab.device)
        self.allow = T.merge_allowed(core, cfg_dyn, self.ids)[self.iu[0], self.iu[1]]

    def centres(self, x):
        return x.new_zeros(len(self.ids), x.shape[1]).index_add_(0, self.inv, x) / self.cnt


def cluster_terms_vec(core, cfg_dyn, ep, cc: ClusterCache):
    cen = cc.centres(core.coord)
    d = torch.cdist(cen, cen)
    o = core.ovl[cc.ids][:, cc.ids]
    dd, oo = d[cc.iu[0], cc.iu[1]], o[cc.iu[0], cc.iu[1]]
    floor = cfg_dyn.get("floor_max", 6.0) * (1 - oo)
    att = oo
    if ep < cfg_dyn.get("merge_start", 1):
        att = torch.zeros_like(oo)
    elif len(cc.ids) <= cfg_dyn.get("min_clusters", 1) or not bool(cc.allow.all()):
        allow = cc.allow if len(cc.ids) > cfg_dyn.get("min_clusters", 1) else torch.zeros_like(cc.allow)
        att = torch.where(allow, oo, torch.zeros_like(oo))
        floor = torch.where(allow, floor, floor.clamp_min(cfg_dyn.get("block_gap", 3.0)))
    return (cfg_dyn.get("w_att", 0.01) * (att * dd.pow(2)).sum()
            + cfg_dyn.get("w_floor", 1.0) * Fn.relu(floor - dd).pow(2).sum())


def rigid_vec(core, cc: ClusterCache):
    g = core.coord.grad
    if g is not None:
        core.coord.grad = cc.centres(g)[cc.inv]


def clip_foreach(params, max_norm):
    gs = [p.grad for p in params if p.grad is not None]
    norms = torch._foreach_norm(gs)
    scale = [torch.clamp(max_norm / (n + 1e-6), max=1.0) for n in norms]
    torch._foreach_mul_(gs, scale)


def build(cfg, data, enc_path):
    torch.manual_seed(int(cfg["seed"]))
    model = Model(cfg, data.meta, int(cfg["seed"]))
    model.enc.load_state_dict(torch.load(enc_path, map_location="cpu"))
    for p in model.enc.parameters():
        p.requires_grad_(False)
    return model


def run(model, cfg, data, batches, opts, ep=40, timing=None):
    tr = cfg["train"]
    gamma = float(cfg["reg"]["gamma"]) if cfg["model"].get("core", "sernn") == "sernn" else 0.0
    dyn_cfg = cfg["layout"].get("dynamic", {})
    dyn = getattr(model.core, "dyn", "fixed")
    params = [p for n_, p in model.named_parameters() if p.requires_grad and n_ != "core.coord"]
    opt = torch.optim.Adam(params, lr=tr["lr"], weight_decay=tr.get("weight_decay", 0.0))
    copt = torch.optim.Adam([model.core.coord], lr=dyn_cfg.get("coord_lr", 0.01)) if dyn == "cluster_merge" else None
    if opts.get("core") == "jit":
        model.core.forward = jit_forward(model.core)
    cc = ClusterCache(model.core, dyn_cfg) if dyn == "cluster_merge" and opts.get("cluster") == "vec" else None
    torch.manual_seed(0)
    model.train()
    tot, pen_tot, times = [], [], []
    for bi in batches:
        t0 = time.perf_counter()
        slots, q, qt, ag, y, pre = data.batch(bi)
        logits, info = model(slots, q, qt, ag, pre)
        loss = Fn.cross_entropy(logits, y)
        pen = model.core.penalty(gamma) if gamma else loss.new_zeros(())
        extra = loss.new_zeros(())
        if dyn == "cluster_merge":
            extra = extra + (cluster_terms_vec(model.core, dyn_cfg, ep, cc) if cc else T.cluster_terms(model.core, dyn_cfg, ep))
        total = loss + pen + extra
        opt.zero_grad(set_to_none=True)
        if dyn == "cluster_merge":
            model.core.coord.grad = None
        total.backward()
        if dyn == "cluster_merge":
            rigid_vec(model.core, cc) if cc else T.cluster_rigid_grad(model.core)
        if opts.get("clip") == "foreach":
            clip_foreach(params, tr.get("clip", 1.0))
        else:
            for p_ in params:
                if p_.grad is not None:
                    torch.nn.utils.clip_grad_norm_([p_], tr.get("clip", 1.0))
        opt.step()
        if copt is not None:
            copt.step(); model.core.clip_box()
        if opts.get("sync") == "epoch":
            tot.append(loss.detach()); pen_tot.append(pen.detach())
        else:
            tot.append(float(loss)); pen_tot.append(float(pen))
        times.append(time.perf_counter() - t0)
    return times


def breakdown(model, cfg, data, batches):
    """baseline step split into parts (CPU wall time, so no synchronisation needed)."""
    gamma = float(cfg["reg"]["gamma"]) if cfg["model"].get("core", "sernn") == "sernn" else 0.0
    parts = {k: [] for k in ("data", "encoder", "core+readout", "penalty", "backward")}
    model.train()
    for bi in batches:
        t = time.perf_counter(); slots, q, qt, ag, y, pre = data.batch(bi); parts["data"].append(time.perf_counter() - t)
        t = time.perf_counter()
        with torch.no_grad():
            model.enc(slots, q)
        parts["encoder"].append(time.perf_counter() - t)
        t = time.perf_counter(); logits, _ = model(slots, q, qt, ag, pre); loss = Fn.cross_entropy(logits, y)
        parts["core+readout"].append(time.perf_counter() - t - parts["encoder"][-1])
        t = time.perf_counter(); pen = model.core.penalty(gamma) if gamma else loss.new_zeros(()); parts["penalty"].append(time.perf_counter() - t)
        t = time.perf_counter(); (loss + pen).backward(); parts["backward"].append(time.perf_counter() - t)
        model.zero_grad(set_to_none=True)
    return {k: round(float(np.median(v)) * 1000, 1) for k, v in parts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--encoder", required=True); ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--threads", type=int, default=6); ap.add_argument("--out", default="logs/speed_check.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    r = [json.loads(l) for l in open(a.ledger, encoding="utf-8")]
    r = [x for x in r if x.get("status") == "ok" and a.name in x["run_id"]][0]
    cfg = json.loads(json.dumps(r["config"]))
    cfg["paths"]["features"] = None
    cfg["paths"]["cache"] = "../local/clevrer/cache_v2"
    data = T.Data(cfg, torch.device("cpu"))
    rng = np.random.default_rng(0)
    tri = data.idx["train"]
    bs = cfg["train"]["batch"]
    batches = [rng.choice(tri, bs, replace=False) for _ in range(a.steps + 2)]
    base_model = build(cfg, data, a.encoder)
    init = copy.deepcopy(base_model.state_dict())
    print(f"== {r['run_id']}  batch {bs}  threads {a.threads}", flush=True)
    print("part ms (median):", breakdown(base_model, cfg, data, batches[:4]), flush=True)
    is_sernn = cfg["model"].get("core", "sernn") == "sernn"
    variants = {"base": {}, "sync=epoch": {"sync": "epoch"}, "clip=foreach": {"clip": "foreach"}}
    if is_sernn:
        variants["core=jit"] = {"core": "jit"}
        if getattr(base_model.core, "dyn", "fixed") == "cluster_merge":
            variants["cluster=vec"] = {"cluster": "vec"}
        variants["all"] = {"sync": "epoch", "clip": "foreach", "core": "jit", "cluster": "vec"}
    else:
        variants["all"] = {"sync": "epoch", "clip": "foreach"}
    res, finals = {}, {}
    for rnd in range(2):                                     # two interleaved rounds against background load
        for name, o in variants.items():
            m = build(cfg, data, a.encoder); m.load_state_dict(init)
            t = run(m, cfg, data, batches, o)[2:]               # first 2 steps = warm-up
            res.setdefault(name, []).extend(t)
            if rnd == 0:
                finals[name] = {k: v.detach().clone() for k, v in m.state_dict().items()}
            print(f"  round {rnd} {name:13s} {np.median(t) * 1000:8.1f} ms/step", flush=True)
    base_ms = float(np.median(res["base"]))
    out = {"run_id": r["run_id"], "device": "cpu", "threads": a.threads, "batch": bs, "steps": a.steps, "variants": {}}
    for name in variants:
        diff = max(float((finals[name][k].float() - finals["base"][k].float()).abs().max()) for k in finals["base"]
                   if finals["base"][k].dtype.is_floating_point)
        ms = float(np.median(res[name]))
        out["variants"][name] = {"ms_per_step": round(ms * 1000, 1), "vs_base": round(ms / base_ms, 3), "max_param_diff": diff}
        print(f"{name:13s} {ms * 1000:8.1f} ms  x{ms / base_ms:.3f}  max |param diff| {diff:.2e}", flush=True)
    p = Path(a.out)
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    p.write_text(json.dumps(old + [out], ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
