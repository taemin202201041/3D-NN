"""H7 (12/01): do task clusters built from per-task ACTIVITY pass the switch-off check?

    python cluster_check.py --only trev_g0 [--results results_local] [--n 20000]

For every matching run that grouped nodes by task (finetune.task_revive.group or dynamics.migration):
  cluster membership = core.lab_t (task clusters, sizes vary), task t -> cluster task_to_cluster[t].
  Validation samples only (design decisions must not use the test split).
  For each cluster: switch it off -> drop on 8 tasks; also 5 random node sets of the same size.
  own rank   : rank of task t's drop among the 8 tasks when t's own cluster is off (1 = biggest)
  top cluster: is t's own cluster the one whose removal hurts t the most?
  excess     : own drop minus the mean drop of same-size random sets
Writes <results>/cluster_check/<run_id>.json and prints a table.
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json

import numpy as np
import torch

from contrib import CATS, run_pass
from model import Model
from train import Data, ledger, resolve

KO = ["개수", "존재", "색", "모양", "재질", "설명", "예측", "반사실"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_local"); ap.add_argument("--only", required=True)
    ap.add_argument("--n", type=int, default=20000); ap.add_argument("--random", type=int, default=5)
    a = ap.parse_args()
    res = resolve(a.results)
    out = res / "cluster_check"; out.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    data = None
    for r in ledger(res):
        if r.get("status") != "ok" or not any(o and o in r["run_id"] for o in a.only.split(",")):
            continue
        ft = r.get("finetune") or {}
        grp = (ft.get("task_revive") or {}).get("group") or (r.get("dynamics") or {}).get("migration") or ft.get("migration")
        if not grp:
            print("skip (no task grouping):", r["run_id"]); continue
        t2c = grp["task_to_cluster"]
        cfg = json.loads(json.dumps(r["config"]))
        if data is None:
            data = Data(cfg, torch.device("cpu"))
            idx = np.random.default_rng(0).choice(data.idx["val"], min(a.n, len(data.idx["val"])), replace=False)
        model = Model(cfg, data.meta, int(cfg["seed"]))
        sd = torch.load(res / r["files"]["weights"], map_location="cpu")
        for k, v in model.state_dict().items():
            sd.setdefault(k, v)
        model.load_state_dict(sd)
        core = model.core
        lab = core.lab_t.cpu().numpy()
        k = int(lab.max()) + 1

        def ablate(nodes):
            m = torch.ones(core.units); m[list(nodes)] = 0
            core.node_mask.copy_(m)
            sc, _ = run_pass(model, data, idx)
            core.node_mask.fill_(1.0)
            return sc

        base, _ = run_pass(model, data, idx)
        drop = np.stack([base - ablate(np.flatnonzero(lab == c)) for c in range(k)], 1)          # [8, k]
        rng = np.random.default_rng(0)
        rand = {}
        for c in range(k):
            sz = int((lab == c).sum())
            rand[c] = np.mean([base - ablate(rng.choice(core.units, sz, replace=False)) for _ in range(a.random)], 0)
        rows = []
        for t in range(8):
            c = t2c[t]
            own = drop[:, c]
            rows.append({"task": CATS[t], "cluster": int(c), "size": int((lab == c).sum()),
                         "own_drop": round(float(own[t]), 4), "own_rank": int((own > own[t]).sum()) + 1,
                         "top_cluster": bool(int(drop[t].argmax()) == c),
                         "random_drop": round(float(rand[c][t]), 4), "excess": round(float(own[t] - rand[c][t]), 4)})
        pos = np.clip(drop, 0, None)
        spec = float(np.nanmean(pos.max(0) / np.maximum(pos.sum(0), 1e-9)))
        rec = {"run_id": r["run_id"], "name": cfg["name"], "split": "val", "n": int(len(idx)), "base": base.round(4).tolist(),
               "cluster_drop": drop.round(4).tolist(), "sizes": np.bincount(lab, minlength=k).tolist(),
               "specificity": round(spec, 4), "rows": rows,
               "own_rank1": sum(x["own_rank"] == 1 for x in rows), "top_cluster": sum(x["top_cluster"] for x in rows)}
        (out / f"{r['run_id']}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        print(f"\n== {cfg['name']} (검증 {len(idx)}개) 특이성 {spec:.3f}  자기 과제 1순위 {rec['own_rank1']}/8  "
              f"자기 군집이 최상위 {rec['top_cluster']}/8")
        for x, ko in zip(rows, KO):
            print(f"  {ko}: 군집 C{x['cluster']}({x['size']}개) 하락 {x['own_drop']:.3f} 순위 {x['own_rank']} "
                  f"최상위 {'O' if x['top_cluster'] else 'X'}  같은 크기 무작위 {x['random_drop']:.3f}")


if __name__ == "__main__":
    main()
