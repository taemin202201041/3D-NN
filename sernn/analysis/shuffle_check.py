"""12/02 leakage check for a trained run: test score with the right video, with the video of another question
(shuffled within the batch), and with no video (all slots zero). Questions and options stay the same.
If a model uses the video honestly, its score must drop clearly when the video is wrong.

    python shuffle_check.py --results <results dir> --only E5_pairs,k8_fixed [--n 20000]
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
from train import Data, ledger, scores

KEYS = ["mean4", "descriptive_per_option", "explanatory_per_question", "predictive_per_question", "counterfactual_per_question"]


@torch.no_grad()
def predict(model, data, idx, mode, bs=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    model.eval()
    for i in range(0, len(idx), bs):
        slots, q, qt, ag, _, _ = data.batch(idx[i:i + bs])
        if mode == "shuffle":
            slots = slots[torch.randperm(len(slots), generator=g)]
        elif mode == "zero":
            slots = torch.zeros_like(slots)
        logits, _ = model(slots, q, qt, ag, None)
        out.append(logits.argmax(-1).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--only", required=True)
    ap.add_argument("--encoder", required=True); ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    res = Path(a.results)
    torch.set_num_threads(6)
    data = None
    rows = []
    for r in ledger(res):
        if r.get("status") != "ok" or r["config"]["name"] not in a.only.split(","):
            continue
        cfg = json.loads(json.dumps(r["config"]))
        cfg["paths"]["features"] = None
        cfg["paths"]["cache"] = "../local/clevrer/cache_v2"
        if data is None:
            data = Data(cfg, torch.device("cpu"))
            te = data.idx["test"]                              # whole questions: every sample of test videos 12500-13499
            idx = te[np.isin(data.s["scene"][te], np.arange(12500, 13500))]
        m = Model(cfg, data.meta, int(cfg["seed"]))
        sd = torch.load(res / "weights" / f"{r['run_id']}.pt", map_location="cpu", weights_only=False)
        for k, v in m.state_dict().items():
            sd.setdefault(k, v)
        m.load_state_dict(sd)
        m.enc.load_state_dict(torch.load(a.encoder, map_location="cpu"))
        for mode in ("normal", "shuffle", "zero"):
            sc = scores(predict(m, data, idx, mode), data.s, idx)
            row = {"run": cfg["name"], "mode": mode, **{k: round(float(sc[k]), 4) for k in KEYS}}
            rows.append(row)
            print(row, flush=True)
    out = Path("logs") / "shuffle_check.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
