"""P4 lesion test for v2 runs (PyTorch). For each question type t: silence the K nodes with the highest
share of type t (mean |activity| share, engaged nodes only) and score the test split; compare with R random
sets of K engaged nodes. specificity_t = drop of type t - mean drop of the other types (main metric parts:
descriptive accuracy, multiple-choice per-question accuracy).

    python lesion.py [--results results] [--only <substring>] [--k 10] [--r 3]
Writes <results>/lesion.jsonl (one line per run, skips runs already there).
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import Model
from train import Data, ledger, predict, resolve, scores

QT = ["descriptive", "explanatory", "predictive", "counterfactual"]
KEYS = ["descriptive_per_option", "explanatory_per_question", "predictive_per_question", "counterfactual_per_question"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--only", default="")
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--r", type=int, default=3)
    a = ap.parse_args()
    res = resolve(a.results)
    out = res / "lesion.jsonl"
    done = {json.loads(l)["run_id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()} if out.exists() else set()
    runs = [r for r in ledger(res) if r.get("status") == "ok" and r["config"]["model"].get("core", "sernn") == "sernn"
            and r["config"]["train"].get("stage", 2) == 2 and r.get("files", {}).get("activity") and a.only in r["run_id"]
            and r["run_id"] not in done]
    if not runs:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Data(runs[0]["config"], device)
    tei = data.idx["test"]
    for r in runs:
        cfg = r["config"]
        model = Model(cfg, data.meta, int(cfg["seed"])).to(device)
        sd = torch.load(res / r["files"]["weights"], map_location=device, weights_only=False)
        for k_, v_ in model.state_dict().items():            # weights from older code lack newer buffers (e.g. core.live)
            sd.setdefault(k_, v_)
        model.load_state_dict(sd)
        act = np.load(res / r["files"]["activity"])
        ma = act["mean_abs"].astype(float); tot = ma.sum(0)
        engaged = np.flatnonzero(tot > max(np.quantile(tot, 0.25), 1e-9))
        share = ma / np.maximum(tot, 1e-12)

        def score(nodes):
            m = torch.ones(model.core.units, device=device); m[list(nodes)] = 0
            model.core.node_mask.copy_(m)
            sc = scores(predict(model, data, tei), data.s, tei)
            return [sc[k] for k in KEYS]

        base = score([])
        rng = np.random.default_rng(int(cfg["seed"]))
        sets = {f"type_{QT[t]}": engaged[np.argsort(-share[t, engaged], kind="stable")[:a.k]] for t in range(4)}
        sets.update({f"random_{i}": rng.choice(engaged, min(a.k, len(engaged)), replace=False) for i in range(a.r)})
        drop = {n: [round(b - x, 4) for x, b in zip(score(s), base)] for n, s in sets.items()}
        spec = {QT[t]: round(drop[f"type_{QT[t]}"][t] - float(np.mean([drop[f"type_{QT[t]}"][j] for j in range(4) if j != t])), 4) for t in range(4)}
        spec_r = {QT[t]: round(float(np.mean([drop[f"random_{i}"][t] - np.mean([drop[f"random_{i}"][j] for j in range(4) if j != t]) for i in range(a.r)])), 4) for t in range(4)}
        row = {"run_id": r["run_id"], "name": cfg["name"], "seed": cfg["seed"], "intact": base, "drop": drop,
               "sets": {k: [int(x) for x in v] for k, v in sets.items()}, "specificity": spec, "specificity_random": spec_r,
               "specificity_mean": round(float(np.mean(list(spec.values()))), 4),
               "specificity_random_mean": round(float(np.mean(list(spec_r.values()))), 4)}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(r["run_id"], "specificity", row["specificity_mean"], "random", row["specificity_random_mean"], flush=True)


if __name__ == "__main__":
    main()
