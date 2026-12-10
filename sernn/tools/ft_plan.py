"""Build the module-guided fine-tuning experiment (hypothesis: the module map tells where to fine-tune).

    python ft_plan.py [--results results_local] [--target 7] [--bases tetra_imp_relayout,k8_imp_relayout]
-> config/v2_08_module_finetune.json

For each base run (finished, with contrib/<run_id>.json and activity/<run_id>.npz):
  module  = clusters most specific to the target category (drop[target] - mean drop[others] from cluster
            ablation), added until >= 20 nodes
  anti    = clusters least related to the target, same number of nodes (taken greedily)
  random  = the same number of nodes drawn at random from outside the module
  all     = every weight trainable (ordinary fine-tuning)
Only the weights into / out of the chosen nodes are trained (train.py grad masks). The target category's loss
weight is multiplied by target_weight (3); 5 epochs, lr 5e-4. Compare: gain on the target vs loss on the other
categories (forgetting), against the base run.
Categories: 0 count 1 exist 2 color 3 shape 4 material 5 explanatory 6 predictive 7 counterfactual.
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json
from pathlib import Path

import numpy as np

HERE = _ROOT  # sernn/


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_local")
    ap.add_argument("--target", type=int, default=7)
    ap.add_argument("--bases", default="tetra_imp_relayout,k8_imp_relayout")
    ap.add_argument("--min_nodes", type=int, default=20)
    a = ap.parse_args()
    res = HERE / a.results
    ledger = [json.loads(l) for l in (res / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    variants = []
    for name in a.bases.split(","):
        r = [x for x in ledger if x["config"]["name"] == name and x.get("status") == "ok"][-1]
        con = json.loads((res / "contrib" / f"{r['run_id']}.json").read_text(encoding="utf-8"))
        act = np.load(res / r["files"]["activity"])
        lab = act["regions"]
        k = int(lab.max()) + 1
        drop = np.array(con["cluster_drop"])                       # [8, k]
        t = a.target
        others = [c for c in range(8) if c != t]
        score = drop[t] - drop[others].mean(0)
        order = np.argsort(-score)
        module, used = [], []
        for c in order:
            if len(module) >= a.min_nodes:
                break
            module += np.flatnonzero(lab == c).tolist(); used.append(int(c))
        anti = []
        for c in order[::-1]:
            if len(anti) >= len(module) or c in used:
                break
            anti += np.flatnonzero(lab == c).tolist()
        anti = anti[:len(module)]
        rng = np.random.default_rng(0)
        outside = np.setdiff1d(np.arange(100), module)
        rand = sorted(rng.choice(outside, len(module), replace=False).tolist())
        base = r["config"]
        common = {"layout": base["layout"], "model": base["model"], "reg": base["reg"]}
        for kind, nodes in (("module", module), ("anti", anti), ("random", rand), ("all", list(range(100)))):
            v = {"name": f"ft_{name}_t{t}_{kind}", **common,
                 "finetune": {"from_run": r["run_id"], "which": "all" if kind == "all" else "module",
                              "nodes": sorted(int(x) for x in nodes), "target_category": t, "target_weight": 3.0,
                              "kind": kind, "module_clusters": used if kind == "module" else None}}
            variants.append(v)
        print(name, "module clusters", used, "nodes", len(module), "| target score per cluster", np.round(score, 3).tolist())
    cfg = {"experiment": "v2_08_module_finetune",
           "description": "가설 검증: 모듈 지도로 고른 노드만 추가 학습하면(목표 범주 가중 ×3) 무작위·반대 노드보다 목표 과제가 더 오르고 다른 과제 손실이 적은가. 5 epoch, lr 5e-4",
           "set": {"paths.results_dir": "results_local", "paths.features": "../local/clevrer/features_v2",
                   "train.epochs": 5, "train.lr": 0.0005, "train.patience": 0, "eval.activity": False},
           "variants": variants, "seeds": [38]}
    out = HERE / "config" / "v2_08_module_finetune.json"
    out.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out, len(variants), "runs")


if __name__ == "__main__":
    main()
