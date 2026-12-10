"""12/02: are the FINAL clusters of a run (core.lab_t after merging/moving) split by task?

    python cluster_final_check.py --ledger <ledger.jsonl> --weights <dir> --encoder <enc.pt> --only T2_dist,k8_cluster_merge

Validation samples only. For each final cluster: switch it off -> drop on 8 tasks, compared with
5 random node sets of the same size (excess = cluster drop - random drop).
Also each cluster's share of per-task activity (mean |h| per task summed over its nodes / over all nodes).
specificity = mean over clusters of (largest positive drop / sum of positive drops); 1/8 = no task preference.
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from contrib import run_pass
from model import Model
from train import Data

KO = ["개수", "존재", "색", "모양", "재질", "설명", "예측", "반사실"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--encoder", required=True); ap.add_argument("--only", required=True)
    ap.add_argument("--n", type=int, default=20000); ap.add_argument("--random", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(6)
    data, out = None, []
    for line in open(a.ledger, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") != "ok" or not any(o in r["run_id"] for o in a.only.split(",")):
            continue
        wp = Path(a.weights) / f"{r['run_id']}.pt"
        if not wp.exists():
            print("missing weights:", wp); continue
        cfg = json.loads(json.dumps(r["config"]))
        cfg["paths"]["features"] = None
        cfg["paths"]["cache"] = "../local/clevrer/cache_v2"
        if data is None:
            data = Data(cfg, torch.device("cpu"))
            idx = np.random.default_rng(0).choice(data.idx["val"], min(a.n, len(data.idx["val"])), replace=False)
        model = Model(cfg, data.meta, int(cfg["seed"]))
        sd = torch.load(wp, map_location="cpu", weights_only=False)
        for k, v in model.state_dict().items():
            sd.setdefault(k, v)
        model.load_state_dict(sd)
        model.enc.load_state_dict(torch.load(a.encoder, map_location="cpu"))
        core = model.core
        lab = core.lab_t.cpu().numpy().astype(int)
        cl = sorted(set(lab.tolist()))

        def ablate(nodes):
            m = torch.ones(core.units); m[list(nodes)] = 0
            core.node_mask.copy_(m)
            sc, _ = run_pass(model, data, idx)
            core.node_mask.fill_(1.0)
            return sc

        base, ex = run_pass(model, data, idx, collect=True)
        act = ex["act"]                                                     # [8, units]
        dead = int((act.max(0) < 0.01).sum())
        rng = np.random.default_rng(0)
        rec = {"run_id": r["run_id"], "name": cfg["name"], "n_val": int(len(idx)), "base": base.round(4).tolist(),
               "dead_nodes": dead, "clusters": []}
        print(f"\n== {cfg['name']}  검증 {len(idx)}개  기본 {np.round(base, 3).tolist()}  꺼진 노드 {dead}")
        pos_ratio = []
        for c in cl:
            nodes = np.flatnonzero(lab == c)
            d = base - ablate(nodes)
            rd = np.mean([base - ablate(rng.choice(core.units, len(nodes), replace=False)) for _ in range(a.random)], 0)
            share = act[:, nodes].sum(1) / np.maximum(act.sum(1), 1e-9)
            p = np.clip(d, 0, None)
            pos_ratio.append(float(p.max() / max(p.sum(), 1e-9)))
            rec["clusters"].append({"cluster": int(c), "size": int(len(nodes)), "drop": d.round(4).tolist(),
                                    "random_drop": rd.round(4).tolist(), "excess": (d - rd).round(4).tolist(),
                                    "act_share": share.round(3).tolist(),
                                    "dead_in_cluster": int((act[:, nodes].max(0) < 0.01).sum())})
            print(f"  C{c} ({len(nodes)}개, 꺼진 {rec['clusters'][-1]['dead_in_cluster']})")
            print("    끄면 하락   " + " ".join(f"{k}{v:+.3f}" for k, v in zip(KO, d)))
            print("    무작위 하락 " + " ".join(f"{k}{v:+.3f}" for k, v in zip(KO, rd)))
            print("    활동 비중   " + " ".join(f"{k}{v:.2f}" for k, v in zip(KO, share)))
        rec["specificity"] = round(float(np.mean(pos_ratio)), 4)
        print(f"  특이성 {rec['specificity']:.3f} (무선호 0.125)")
        out.append(rec)
    Path("logs").mkdir(exist_ok=True)
    Path("logs/cluster_final_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
