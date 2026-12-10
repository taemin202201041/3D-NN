"""12/08: test-split inference time of finished local runs on an otherwise idle GPU.

    python infer_time.py --only F1_E5_lstm__s40,V0_D2_P3_merge_cap45_act_train__s40 [--reps 5]

Per run: 1 warm-up pass, then --reps timed passes over the whole test split (cuda synchronised);
reports median seconds, ms per sample, parameter count (encoder excluded) and peak GPU memory."""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json
import time

import numpy as np
import torch


from model import Model
from train import Data, ledger, predict, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", required=True); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--encoder", default="enc_shared/v2_00_stage1__pool__s38__0b1b5f00.pt")
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="logs/infer_time.json")
    a = ap.parse_args()
    dev = torch.device("cuda")
    res_dir = resolve(a.results); out = {}
    data = None
    for r in ledger(res_dir):
        if r.get("status") != "ok" or not any(o in r["run_id"] for o in a.only.split(",")):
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
        model.eval()
        n_par = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("enc."))
        ts = []
        with torch.no_grad():
            predict(model, data, idx)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            for _ in range(a.reps):
                t0 = time.perf_counter(); predict(model, data, idx); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        sec = float(np.median(ts)); n = len(idx)
        out[r["run_id"]] = {"name": cfg["name"], "seed": int(cfg["seed"]), "sec": sec, "ms_per_sample": 1000 * sec / n,
                            "params_ex_enc": n_par, "peak_mb": torch.cuda.max_memory_allocated() / 2**20, "n": n}
        print(f"{cfg['name']} s{cfg['seed']}: {sec:.2f}s  {1000*sec/n:.4f} ms/sample  params {n_par:,}  peak {out[r['run_id']]['peak_mb']:.0f}MB", flush=True)
        del model; torch.cuda.empty_cache()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
