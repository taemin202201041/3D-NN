"""Node usage maps of a finished seRNN run (no training).

For every test sample the hidden state of each neuron is averaged over time (ReLU activity); samples are grouped by question
category (descriptive count / exist / color / shape / material, explanatory, predictive, counterfactual).
Clusters = Newman communities of |W| (clustering.communities).

Writes results/figs/nodes_<run_id>.png :
  A  final 3D positions, colour = overall usage (heat map), grey dots = start positions, lines = strongest connections
  B  one small 3D map per question category, colour = usage in that category relative to the neuron's average (red = used more)
  C  cluster x category table (mean relative usage) + cluster sizes
and results/figs/nodes_<run_id>.json with the numbers.
usage: python viz_nodes.py <run_id_prefix> [--split test|val] [--max_samples 20000]
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import run as RUN
from clustering import communities
from dataset import batches, load
from layout import Geometry
from model import SeRNN

HERE = Path(__file__).resolve().parent
CATS = ["서술:개수", "서술:존재", "서술:색", "서술:모양", "서술:재질", "설명", "예측", "반사실"]
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def category(qtype, subtype):
    return subtype if qtype == 0 else 4 + qtype            # 0-4 descriptive subtypes, 5 explanatory, 6 predictive, 7 counterfactual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_samples", type=int, default=20000)
    a = ap.parse_args()
    f = sorted(glob.glob(str(HERE / "results/runs" / (a.run + "*.json"))))[0]
    r = json.load(open(f, encoding="utf-8"))
    cfg = r["config"]
    dev = RUN.dev
    data = load(cfg, HERE)
    vt = torch.from_numpy(data["video"]).to(dev)
    sp = data["splits"][a.split]
    rng = np.random.default_rng(0)
    if len(sp["y"]) > a.max_samples:
        keep = np.sort(rng.choice(len(sp["y"]), a.max_samples, replace=False))
        sp = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(data["splits"][a.split]["y"]) else v) for k, v in sp.items()}
    if data["meta"].get("attr_word_ids") is not None:
        cfg["model"]["attr_word_ids"] = data["meta"]["attr_word_ids"]
    geom = Geometry(cfg, dev)
    model = SeRNN(cfg, geom, data["video"].shape[2], sp["q"].shape[1], int(cfg["seed"]), emb=data["meta"].get("emb")).to(dev)
    ck = torch.load(HERE / r["files"]["weights"], map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    geom.set_coords(ck["coords"])
    model.eval()
    model.core.keep_seq = True
    acts = []
    with torch.no_grad():
        for x, y in batches(vt, sp, 512, False, device=dev):
            model(*x)
            acts.append(model.core.seq.mean(1).cpu().numpy())                    # [B, n] time-averaged activity
    act = np.concatenate(acts)
    cat = np.array([category(t, s) for t, s in zip(sp["qtype"], sp["subtype"])])
    n = act.shape[1]
    overall = act.mean(0)
    per = np.stack([act[cat == c].mean(0) if (cat == c).any() else np.zeros(n) for c in range(len(CATS))])
    rel = per / (overall[None] + 1e-6)                                            # >1: used more in that category than on average
    w = np.abs(model.core.effective_recurrent().detach().cpu().numpy())
    lab, Q = communities(w + w.T - 2 * np.diag(np.diag(w)))
    if cfg["layout"]["kind"] == "tetra_clusters":          # the 4 vertex spaces are the clusters (where each neuron sits at the end)
        lab = geom.region_of(geom.coords_numpy().astype(np.float64))
    k = int(lab.max()) + 1
    cl = np.stack([rel[:, lab == c].mean(1) for c in range(k)])                  # [clusters, categories]
    c0, c1 = geom.coords0, geom.coords_numpy()                                   # start, end

    fig = plt.figure(figsize=(20, 17))
    fig.suptitle(f"{r['run_id']}   ({a.split}, {len(act)} samples, clusters {k}, modularity Q {Q:.3f})", fontsize=12)
    ax = fig.add_subplot(4, 4, (1, 6), projection="3d")
    ax.scatter(*c0.T, s=6, c="lightgray", alpha=0.6, label="start")
    sc = ax.scatter(*c1.T, s=60, c=overall, cmap="hot", edgecolors="k", linewidths=0.3, label="end")
    thr = np.sort(w[np.triu_indices(n, 1)])[-150]
    for i, j in zip(*np.nonzero(np.triu(w + w.T, 1) >= thr)):
        ax.plot(*zip(c1[i], c1[j]), color="steelblue", alpha=0.25, lw=0.6)
    for c in range(k):
        cen = c1[lab == c].mean(0)
        ax.text(*cen, f"C{c}", fontsize=9, color="navy")
    fig.colorbar(sc, ax=ax, shrink=0.5, label="평균 활성(전체)")
    ax.set_title("A. 최종 위치, 색 = 사용량, 회색 = 시작 위치, 선 = 강한 연결 150개")
    for ci in range(len(CATS)):
        axc = fig.add_subplot(4, 4, [3, 4, 7, 8, 9, 10, 11, 12][ci], projection="3d")
        v = np.log2(np.clip(rel[ci], 1e-3, None))
        lim = max(0.5, np.abs(v).max())
        axc.scatter(*c1.T, s=25, c=v, cmap="coolwarm", vmin=-lim, vmax=lim, edgecolors="k", linewidths=0.2)
        axc.set_title(f"{CATS[ci]}  (n={(cat == ci).sum()})", fontsize=9)
        axc.set_xticks([]); axc.set_yticks([]); axc.set_zticks([])
    axh = fig.add_subplot(4, 4, (13, 16))
    im = axh.imshow(np.log2(np.clip(cl, 1e-3, None)), cmap="coolwarm", vmin=-0.6, vmax=0.6, aspect="auto")
    axh.set_xticks(range(len(CATS))); axh.set_xticklabels(CATS, rotation=30, fontsize=8)
    axh.set_yticks(range(k)); axh.set_yticklabels([f"C{c} ({(lab == c).sum()})" for c in range(k)], fontsize=8)
    for i in range(k):
        for j in range(len(CATS)):
            axh.text(j, i, f"{cl[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=axh, label="log2(유형별 사용 / 평균 사용)")
    axh.set_title("C. 군집 x 문제 유형: 평균 대비 사용 비율(1보다 크면 그 유형에서 더 많이 씀)")
    out = HERE / "results/figs"
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"nodes_{r['run_id']}.png"
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    ww = np.triu(w + w.T, 1)
    top = np.argsort(ww.ravel())[::-1][:150]
    edges = [[int(t // n), int(t % n), round(float(ww.ravel()[t]), 4)] for t in top]
    T4 = ["descriptive", "explanatory", "predictive", "counterfactual"]
    mt = r["metrics"].get("test", {})
    acc = {"per_option": [mt.get(f"{t}_per_option") for t in T4], "per_question": [mt.get(f"{t}_per_question") for t in T4[1:]]}
    st = r.get("structure", {})
    lay = r.get("model", {}).get("layout", {})
    info = {"experiment": r["experiment"], "variant": r["run_id"].split("__")[1], "seed": cfg["seed"], "source": cfg["data"].get("nsdr_source", "propnet"),
            "splits": r["data"]["splits"], "method": cfg["layout"]["dynamic"]["method"], "kind": cfg["layout"]["kind"], "gamma": cfg["reg"]["gamma"],
            "form": cfg["reg"]["form"], "units": cfg["model"]["units"], "self_sim": cfg["model"].get("self_sim", 0),
            "wiring_cost": st.get("wiring_cost"), "Q": st.get("Q"), "rho_w_d": st.get("rho_w_d"), "mean_displacement": lay.get("mean_displacement"), "n_swaps": lay.get("n_swaps"),
            "cluster_swaps": lay.get("cluster_swaps"), "clusters_are": "vertex spaces" if cfg["layout"]["kind"] == "tetra_clusters" else "communities of |W|"}
    json.dump({"run_id": r["run_id"], "split": a.split, "categories": CATS, "overall_usage": overall.tolist(), "relative_usage": rel.tolist(),
               "edges": edges, "accuracy": acc, "info": info,
               "clusters": lab.tolist(), "modularity": Q, "cluster_by_category": cl.tolist(),
               "coords_start": c0.tolist(), "coords_end": c1.tolist()}, open(out / f"nodes_{r['run_id']}.json", "w", encoding="utf-8"))
    print(png)


if __name__ == "__main__":
    main()
