"""Node / edge / cluster contribution per task category (8 = 5 descriptive subtypes + 3 MC types).

    python contrib.py --results <dir> [--only <substr>] [--scenes 12500,13500]

For each finished seRNN run (k = 4 or 8 clusters, by starting membership):
  1 cluster ablation     silence cluster a (node_mask = 0) -> accuracy drop per category       [k]
  2 pair ablation        silence a and b together; interaction = drop(ab) - drop(a) - drop(b)    [k(k-1)/2]
                         (> 0: the two clusters back each other up for that category; < 0: overlap)
  3 edge-block cut       remove every recurrent edge a -> b (W block = 0) -> drop per category    [k*k]
  4 edge flow            per category: sum_{i in a, j in b} |W_ij| E_c|h_i| (signal sent a -> b)    [8, k, k]
  5 node attribution     |d log p(correct) / d gain_i| averaged per category (first-order)        [8, 100]
  6 gates                mean cluster gate per category (runs with cluster_gates)                [8, k]
Accuracy per category: descriptive subtypes = question accuracy, MC types = per-question accuracy.
Evaluated on a test scene subset (default 12500-13499, 1000 videos) to keep CPU time reasonable.
Writes <results>/contrib/<run_id>.json, one summary line in <results>/contrib.jsonl and a heat map png.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

from model import Model
from train import Data, ledger, resolve

CATS = ["count", "exist", "color", "shape", "material", "explanatory", "predictive", "counterfactual"]


def cat_of(s, idx):
    qt, ag = s["qtype"][idx], s["agroup"][idx]
    return np.where(qt == 0, ag, qt + 4)


def cat_scores(pred, s, idx) -> np.ndarray:
    ok = pred == s["y"][idx]
    cat, qk = cat_of(s, idx), s["qkey"][idx]
    out = np.full(8, np.nan)
    for c in range(8):
        sel = cat == c
        if not sel.any():
            continue
        if c < 5:
            out[c] = ok[sel].mean()
        else:
            _, inv = np.unique(qk[sel], return_inverse=True)
            out[c] = (np.bincount(inv, weights=(~ok[sel]).astype(float)) == 0).mean()
    return out


@torch.no_grad()
def run_pass(model, data, idx, bs=1024, collect=False):
    model.eval()
    preds, sums, cnt, gsum = [], np.zeros((8, model.core.units)), np.zeros(8), None
    cats = cat_of(data.s, idx)
    for i in range(0, len(idx), bs):
        slots, q, qt, ag, _, pre = data.batch(idx[i:i + bs])
        logits, info = model(slots, q, qt, ag, pre)
        preds.append(logits.argmax(-1).cpu().numpy())
        if collect:
            h = info["seq"].abs().mean(1).cpu().numpy()
            c = cats[i:i + bs]
            for k in range(8):
                sel = c == k
                if sel.any():
                    sums[k] += h[sel].sum(0); cnt[k] += sel.sum()
            if "gate" in info:
                g = info["gate"].cpu().numpy()
                if gsum is None:
                    gsum = np.zeros((8, g.shape[1]))
                for k in range(8):
                    gsum[k] += g[c == k].sum(0)
    pred = np.concatenate(preds)
    extra = {}
    if collect:
        extra["act"] = sums / np.maximum(cnt, 1)[:, None]
        if gsum is not None:
            extra["gates"] = gsum / np.maximum(cnt, 1)[:, None]
    return cat_scores(pred, data.s, idx), extra


def attribution(model, data, idx, bs=64):
    core = model.core
    roles, cnt = np.zeros((8, core.units)), np.zeros(8)
    g = torch.ones(core.units, requires_grad=True)
    old = core.gain; core.gain = g
    model.eval()
    cats = cat_of(data.s, idx)
    for i in range(0, len(idx), bs):
        slots, q, qt, ag, y, pre = data.batch(idx[i:i + bs])
        logits, _ = model(slots, q, qt, ag, pre)
        logp = Fn.log_softmax(logits, -1).gather(1, y[:, None]).squeeze(1)
        c = torch.as_tensor(cats[i:i + bs])
        for k in c.unique().tolist():
            gr, = torch.autograd.grad(logp[c == k].sum(), g, retain_graph=True)
            roles[k] += gr.abs().numpy(); cnt[k] += int((c == k).sum())
    core.gain = old
    return roles / np.maximum(cnt, 1)[:, None]


def heatmap(path, mats: dict, k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    fig, axes = plt.subplots(1, len(mats), figsize=(5 * len(mats), 4))
    for ax, (title, m) in zip(np.atleast_1d(axes), mats.items()):
        im = ax.imshow(m, aspect="auto", cmap="viridis")
        ax.set_yticks(range(8)); ax.set_yticklabels(CATS, fontsize=8)
        ax.set_xticks(range(m.shape[1])); ax.set_xticklabels([f"C{j}" for j in range(m.shape[1])], fontsize=8)
        ax.set_title(title, fontsize=9); fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--only", default="")
    ap.add_argument("--scenes", default="12500,13500"); ap.add_argument("--features", default="")
    ap.add_argument("--cache", default="")
    ap.add_argument("--quick", action="store_true", help="cluster ablation + attribution only")
    a = ap.parse_args()
    res = resolve(a.results)
    out_dir = res / "contrib"; out_dir.mkdir(exist_ok=True)
    summ = res / "contrib.jsonl"
    done = {json.loads(l)["run_id"] for l in summ.read_text(encoding="utf-8").splitlines() if l.strip()} if summ.exists() else set()
    runs = [r for r in ledger(res) if r.get("status") == "ok" and r["config"]["model"].get("core", "sernn") == "sernn"
            and r["config"]["train"].get("stage", 2) == 2 and a.only in r["run_id"] and r["run_id"] not in done
            and (res / r["files"]["weights"]).exists()]
    if not runs:
        return
    torch.set_num_threads(6)
    lo, hi = map(int, a.scenes.split(","))
    data = None
    for r in runs:
        cfg = json.loads(json.dumps(r["config"]))
        if a.cache:
            cfg["paths"]["cache"] = a.cache
        cfg["paths"]["features"] = a.features or cfg["paths"].get("features")
        if data is None:
            data = Data(cfg, torch.device("cpu"))
            idx = data.idx["test"][np.isin(data.s["scene"][data.idx["test"]], np.arange(lo, hi))]
        model = Model(cfg, data.meta, int(cfg["seed"]))
        model.load_state_dict(torch.load(res / r["files"]["weights"], map_location="cpu"), strict=False)
        core = model.core
        lab = np.asarray(core.region_of())
        k = int(lab.max()) + 1
        members = [np.flatnonzero(lab == j) for j in range(k)]

        def ablate(nodes):
            m = torch.ones(core.units); m[list(nodes)] = 0
            core.node_mask.copy_(m)
            sc, _ = run_pass(model, data, idx)
            core.node_mask.fill_(1.0)
            return sc

        base, extra = run_pass(model, data, idx, collect=True)
        drop1 = np.stack([base - ablate(members[j]) for j in range(k)], 1)                 # [8, k]
        inter = {}
        for x, y in ([] if a.quick else itertools.combinations(range(k), 2)):
            d = base - ablate(np.concatenate([members[x], members[y]]))
            inter[f"{x}-{y}"] = (d - drop1[:, x] - drop1[:, y]).round(4).tolist()
        cut = np.zeros((8, k, k))
        M0 = core.M.clone()
        for x in ([] if a.quick else range(k)):
            for y in range(k):
                core.M.copy_(M0); core.M[np.ix_(members[x], members[y])] = 0
                cut[:, x, y] = base - run_pass(model, data, idx)[0]
        core.M.copy_(M0)
        aw = core.w_eff().detach().abs().numpy()
        flow = np.zeros((8, k, k))
        for c in range(8):
            send = aw * extra["act"][c][:, None]
            for x in range(k):
                for y in range(k):
                    flow[c, x, y] = send[np.ix_(members[x], members[y])].sum()
        attr = attribution(model, data, idx[:4096])
        attr_cl = np.stack([attr[:, members[j]].mean(1) for j in range(k)], 1)          # [8, k]
        rec = {"run_id": r["run_id"], "name": cfg["name"], "seed": cfg["seed"], "k": k, "categories": CATS,
               "n_samples": int(len(idx)), "base": base.round(4).tolist(), "cluster_drop": drop1.round(4).tolist(),
               "pair_interaction": inter, "edge_cut_drop": cut.round(4).tolist(), "edge_flow": flow.round(4).tolist(),
               "attribution_cluster": attr_cl.round(6).tolist(), "attribution_node": attr.round(6).tolist(),
               "gates": extra.get("gates", np.zeros(0)).round(4).tolist(), "cluster_sizes": [len(m) for m in members]}
        (out_dir / f"{r['run_id']}.json").write_text(json.dumps(rec), encoding="utf-8")
        # summary: how category-specific is each cluster? (max over categories of drop share)
        pos = np.clip(drop1, 0, None)
        spec = float(np.nanmean(pos.max(0) / np.maximum(pos.sum(0), 1e-9))) if pos.sum() > 0 else float("nan")
        row = {"run_id": r["run_id"], "name": cfg["name"], "seed": cfg["seed"], "k": k,
               "cluster_drop_max": round(float(np.nanmax(drop1)), 4),
               "cluster_specificity": round(spec, 4),
               "strongest_cut": [int(v) for v in np.unravel_index(np.nanargmax(cut), cut.shape)],
               "strongest_cut_drop": round(float(np.nanmax(cut)), 4)}
        with summ.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        mats = {"군집 끄기: 정확도 하락": drop1, "1차 기여도(군집 평균)": attr_cl}
        if extra.get("gates") is not None:
            mats["문(gate) 평균"] = extra["gates"]
        heatmap(out_dir / f"{r['run_id']}.png", mats, k)
        print(r["run_id"], row, flush=True)


if __name__ == "__main__":
    main()
