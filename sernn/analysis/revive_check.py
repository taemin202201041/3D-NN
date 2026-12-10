"""12/02: did nodes revived during training (B2, revive_during) stay alive, and did they become different from their source?

    python revive_check.py --ledger <ledger.jsonl> --weights <dir> --encoder <enc.pt> --only cluster_merge_revive

Validation samples. Last revival of each node counts. alive = max over 8 tasks of mean |h| >= 0.01.
corr = correlation of the node's per-sample mean |h| with its source node's (1 = still a copy).
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from model import Model
from train import Data


@torch.no_grad()
def node_traces(model, data, idx, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        slots, q, qt, ag, _, pre = data.batch(idx[i:i + bs])
        _, info = model(slots, q, qt, ag, pre)
        out.append(info["seq"].abs().mean(1).cpu().numpy())
    return np.concatenate(out)                      # [samples, units]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--encoder", required=True); ap.add_argument("--only", required=True)
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    torch.set_num_threads(6)
    for line in open(a.ledger, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") != "ok" or a.only not in r["run_id"]:
            continue
        cfg = json.loads(json.dumps(r["config"]))
        cfg["paths"]["features"] = None
        cfg["paths"]["cache"] = "../local/clevrer/cache_v2"
        data = Data(cfg, torch.device("cpu"))
        idx = np.random.default_rng(0).choice(data.idx["val"], a.n, replace=False)
        model = Model(cfg, data.meta, int(cfg["seed"]))
        sd = torch.load(Path(a.weights) / f"{r['run_id']}.pt", map_location="cpu", weights_only=False)
        for k, v in model.state_dict().items():
            sd.setdefault(k, v)
        model.load_state_dict(sd)
        model.enc.load_state_dict(torch.load(a.encoder, map_location="cpu"))
        tr = node_traces(model, data, idx)
        alive = tr.mean(0) >= 0.01
        last = {}
        for x in r["dynamics"]["revive_log"]:
            last[x["node"]] = x
        by = defaultdict(lambda: [0, 0, []])
        for n, x in last.items():
            b = by[x["method"]]
            b[0] += 1; b[1] += int(alive[n])
            if alive[n] and alive[x["source"]]:
                b[2].append(float(np.corrcoef(tr[:, n], tr[:, x["source"]])[0, 1]))
        print(f"== {r['run_id']}  revived nodes {len(last)} (events {len(r['dynamics']['revive_log'])}), "
              f"alive at end: all {int(alive.sum())}/100, revived {sum(int(alive[n]) for n in last)}/{len(last)}")
        rows = {}
        for m, (cnt, al, cs) in sorted(by.items()):
            mc = float(np.mean(cs)) if cs else float("nan")
            rows[m] = {"revived": cnt, "alive": al, "corr_with_source": round(mc, 3)}
            print(f"  {m:8s} revived {cnt:3d} alive {al:3d}  corr with source {mc:.3f}")
        ep = defaultdict(lambda: [0, 0])
        for n, x in last.items():
            ep[x["epoch"]][0] += 1; ep[x["epoch"]][1] += int(alive[n])
        print("  by last-revival epoch (revived, alive):", dict(sorted((k, tuple(v)) for k, v in ep.items())))
        Path("logs").mkdir(exist_ok=True)
        Path("logs/revive_check.json").write_text(json.dumps({"run_id": r["run_id"], "alive_total": int(alive.sum()),
                                                              "methods": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
