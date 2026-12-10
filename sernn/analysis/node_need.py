"""How many nodes does each of the 8 tasks need? (11/30 user request, step 1 of the single-node migration idea)

    python node_need.py --results results_local --only k8_fixed [--scenes 12500,13500] [--features ...]

Tasks = 8 categories: count, exist, color, shape, material (descriptive subtypes), explanatory, predictive,
counterfactual. For each trained run:
  share[t, i]  = attribution of node i for task t / total attribution of task t   (|d log p / d gain|, contrib.py)
                 per-task normalisation, so tasks with large gradients do not dominate.
  primary(i)   = argmax_t share[t, i]; "shared" if the 2nd task is >= 0.7 x the 1st.
  N80(t)       = smallest number of nodes holding 80% of task t's attribution.
  cluster fit  = how many of the nodes whose primary task is t sit in the same layout cluster (the migration idea:
                 a task with 14 related nodes and 13 places leaves one node elsewhere).
Lesion check (the user's verification): for each task t
  - turn off its primary-task group G_t -> drop on all 8 tasks; compare with 5 random groups of the same size;
  - turn off the top-n nodes by share[t] (n = 5, 10, 15, 20) -> drop on t versus the mean drop on the other tasks.
Writes <results>/node_need/<run_id>.json and prints a summary.
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json

import numpy as np
import torch

from contrib import CATS, attribution, run_pass
from model import Model
from train import Data, ledger, resolve

KO = ["개수", "존재", "색", "모양", "재질", "설명", "예측", "반사실"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_local"); ap.add_argument("--only", required=True)
    ap.add_argument("--scenes", default="12500,13500"); ap.add_argument("--features", default="")
    ap.add_argument("--random", type=int, default=5)
    a = ap.parse_args()
    res = resolve(a.results)
    out = res / "node_need"; out.mkdir(exist_ok=True)
    runs = [r for r in ledger(res) if r.get("status") == "ok" and any(o and o in r["run_id"] for o in a.only.split(","))
            and r["config"]["model"].get("core", "sernn") == "sernn" and (res / r["files"]["weights"]).exists()]
    torch.set_num_threads(3)
    lo, hi = map(int, a.scenes.split(","))
    data = None
    for r in runs:
        cfg = json.loads(json.dumps(r["config"]))
        cfg["paths"]["features"] = a.features or cfg["paths"].get("features")
        if data is None:
            data = Data(cfg, torch.device("cpu"))
            idx = data.idx["test"][np.isin(data.s["scene"][data.idx["test"]], np.arange(lo, hi))]
        model = Model(cfg, data.meta, int(cfg["seed"]))
        model.load_state_dict(torch.load(res / r["files"]["weights"], map_location="cpu"), strict=False)
        core = model.core
        con = res / "contrib" / f"{r['run_id']}.json"
        if con.exists():
            attr = np.array(json.loads(con.read_text(encoding="utf-8"))["attribution_node"])
        else:
            attr = attribution(model, data, idx[:4096])
        share = attr / np.maximum(attr.sum(1, keepdims=True), 1e-12)          # [8, n], rows sum to 1
        prim = share.argmax(0)
        srt = np.sort(share, 0)
        shared = srt[-2] >= 0.7 * srt[-1]
        n80 = [int(np.searchsorted(np.cumsum(np.sort(share[t])[::-1]), 0.8) + 1) for t in range(8)]
        lab = np.asarray(core.region_of())
        k = int(lab.max()) + 1

        def ablate(nodes):
            m = torch.ones(core.units); m[list(nodes)] = 0
            core.node_mask.copy_(m)
            sc, _ = run_pass(model, data, idx)
            core.node_mask.fill_(1.0)
            return sc

        base, _ = run_pass(model, data, idx)
        rng = np.random.default_rng(0)
        groups = {}
        for t in range(8):
            g = np.flatnonzero(prim == t)
            if len(g) == 0:
                continue
            d = base - ablate(g)
            rnd = np.mean([base - ablate(rng.choice(core.units, len(g), replace=False)) for _ in range(a.random)], 0)
            fit = np.bincount(lab[g], minlength=k)
            groups[CATS[t]] = {"size": int(len(g)), "n_shared": int(shared[g].sum()), "drop": d.round(4).tolist(),
                               "drop_random": rnd.round(4).tolist(), "own_rank": int((d > d[t]).sum()) + 1,
                               "cluster_counts": fit.tolist(), "best_cluster": int(fit.argmax()),
                               "outside_best_cluster": int(len(g) - fit.max())}
        topn = {}
        for t in range(8):
            order = np.argsort(-share[t])
            topn[CATS[t]] = {}
            for n in (5, 10, 15, 20):
                d = base - ablate(order[:n])
                topn[CATS[t]][n] = {"own": round(float(d[t]), 4), "others_mean": round(float(np.delete(d, t).mean()), 4)}
        rec = {"run_id": r["run_id"], "name": cfg["name"], "n_samples": int(len(idx)), "base": base.round(4).tolist(),
               "primary": prim.tolist(), "shared": shared.astype(int).tolist(), "n80": n80, "groups": groups,
               "topn": topn, "share": share.round(5).tolist()}
        (out / f"{r['run_id']}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        print(f"\n== {cfg['name']}  (시험 {len(idx)}개, base {np.round(base, 3).tolist()})")
        print("과제   주과제 노드수 공유 N80 | 자기과제 하락(순위) 무작위 | 최다군집 밖 | top10 자기/나머지")
        for t in range(8):
            gi = groups.get(CATS[t])
            if gi is None:
                print(f"{KO[t]}  0"); continue
            tn = topn[CATS[t]][10]
            print(f"{KO[t]}  {gi['size']:3d} {gi['n_shared']:3d} {n80[t]:3d} | {gi['drop'][t]:.3f}({gi['own_rank']}) "
                  f"{gi['drop_random'][t]:.3f} | {gi['outside_best_cluster']:2d} | {tn['own']:.3f}/{tn['others_mean']:.3f}")


if __name__ == "__main__":
    main()
