"""12/05 deck: cluster structure of finished local runs, all on the TEST split (same as the accuracy we report).

    python cluster_eval.py --only F3_E5_sernn_grid_d3,V0_D2,U2_,U3_,U4_ [--out logs/cluster_eval.json]

Clusters = core.lab_t at the end of training (grid: 4 k-means regions; cube8: 8 corners; merge runs: the merged clusters).
Per cluster: switch it off -> drop on 8 tasks; 5 random node sets of the same size as control.
  sel4  = max / sum of the positive drops over 4 task groups (count-exist / attribute / explanatory / predictive-counterfactual); chance 0.25
  spec8 = same over the 8 tasks; chance 0.125 (teammate's cluster_final_check.py metric)
  role  = group with the largest drop
Wiring: within = share of |W_eff| (off-diagonal) inside clusters; chance = share of off-diagonal pairs inside clusters.
Dead nodes: max mean |h| over tasks < 0.01. Skips run_ids already in --out."""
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
from train import Data, ledger, resolve

G = np.array([0, 0, 1, 1, 1, 2, 3, 3])
GROUPS = ["개수·존재", "속성", "설명", "예측·반사실"]


def ratio(d):
    p = np.clip(d, 0, None)
    return float(p.max() / p.sum()) if p.sum() > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", required=True); ap.add_argument("--out", default="logs/cluster_eval.json")
    ap.add_argument("--encoder", default="enc_shared/v2_00_stage1__pool__s38__0b1b5f00.pt")
    ap.add_argument("--random", type=int, default=5); ap.add_argument("--results", default="results"); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    res_dir = resolve(a.results); outp = Path(a.out)
    out = json.loads(outp.read_text(encoding="utf-8")) if outp.exists() else {}
    data = None
    for r in ledger(res_dir):
        if r.get("status") != "ok" or r["run_id"] in out or not any(o in r["run_id"] for o in a.only.split(",")):
            continue
        cfg = json.loads(json.dumps(r["config"]))
        if data is None:
            data = Data(cfg, dev); idx = data.idx["test"]
        model = Model(cfg, data.meta, int(cfg["seed"])).to(dev)
        sd = torch.load(res_dir / "weights" / f"{r['run_id']}.pt", map_location=dev, weights_only=False)
        for k, v in model.state_dict().items():
            sd.setdefault(k, v)
        model.load_state_dict(sd)
        model.enc.load_state_dict(torch.load(a.encoder, map_location=dev))
        core = model.core; n = core.units
        lab = core.lab_t.cpu().numpy().astype(int)
        with torch.no_grad():
            def ablate(nodes):
                m = torch.ones(n, device=dev); m[list(nodes)] = 0
                core.node_mask.copy_(m); sc, _ = run_pass(model, data, idx); core.node_mask.fill_(1.0)
                return sc
            base, ex = run_pass(model, data, idx, collect=True)
            W = core.w_eff().abs().cpu().numpy()
        act = ex["act"]; dead = act.max(0) < 0.01
        off = ~np.eye(n, dtype=bool); same = lab[:, None] == lab[None]
        rng = np.random.default_rng(0)
        rec = {"name": cfg["name"], "seed": int(cfg["seed"]), "base8": base.round(4).tolist(),
               "mean4": r["metrics"]["test"]["mean4"], "dead": int(dead.sum()),
               "within": float(W[off & same].sum() / W[off].sum()), "within_chance": float((off & same).sum() / off.sum()),
               "self_share": float(np.trace(W) / W.sum()), "Q": r.get("structure", {}).get("Q"), "clusters": []}
        for c in sorted(set(lab.tolist())):
            nodes = np.flatnonzero(lab == c)
            d = base - ablate(nodes)
            rd = np.mean([base - ablate(rng.choice(n, len(nodes), replace=False)) for _ in range(a.random)], 0)
            g = np.array([d[G == j].mean() for j in range(4)]); rg = np.array([rd[G == j].mean() for j in range(4)])
            rec["clusters"].append({"c": int(c), "size": int(len(nodes)), "dead": int(dead[nodes].sum()),
                                    "drop8": d.round(4).tolist(), "grp": g.round(4).tolist(), "rand_grp": rg.round(4).tolist(),
                                    "sel4": ratio(g), "spec8": ratio(d), "role": GROUPS[int(np.argmax(g))]})
        rec["sel4"] = float(np.mean([c["sel4"] for c in rec["clusters"]]))
        rec["spec8"] = float(np.mean([c["spec8"] for c in rec["clusters"]]))
        rec["sel4_w"] = float(np.average([c["sel4"] for c in rec["clusters"]], weights=[c["size"] for c in rec["clusters"]]))
        out[r["run_id"]] = rec
        print(f"{cfg['name']} s{cfg['seed']} mean4 {rec['mean4']:.4f} 군집 {len(rec['clusters'])} sel4 {rec['sel4']:.3f} spec8 {rec['spec8']:.3f} "
              f"within {rec['within']:.2f} (chance {rec['within_chance']:.2f}) dead {rec['dead']} roles "
              + " ".join(f"{c['size']}:{c['role']}({c['sel4']:.2f})" for c in rec["clusters"]), flush=True)
        outp.parent.mkdir(exist_ok=True); outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
