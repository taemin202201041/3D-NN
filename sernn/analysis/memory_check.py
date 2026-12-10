"""12/08 long-term memory check (evaluation only, no training).

For each trained run, the observed frames of every test sample are partly replaced by the same frames of a
different test video (fixed partner, seed 0). Questions, options and the 12 empty "thinking" steps stay.
  front k : frames 0 .. k-1 replaced   -> how much the answer still depends on OLD frames
  back  k : frames 26-k .. 25 replaced -> how much it depends on RECENT frames
A model that keeps old information loses more accuracy when the front is replaced.

    python memory_check.py --only F1_E5_lstm__s40,V0_D2_P3_merge_cap45_act_train__s40 [--step 2]
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import Model
from train import Data, ledger, scores

KEYS = ["mean4", "descriptive_per_option", "explanatory_per_question", "predictive_per_question", "counterfactual_per_question"]
T_OBS = 26


def streams(data, t, scene):
    s0 = data.video[scene].float()
    rem = data.t["removed"][t]
    cf = data.t["qtype"][t] == 3
    s1 = s0 * cf[:, None, None, None].float()
    hit = rem >= 0
    if hit.any():
        keep = torch.ones(len(t), 6, device=data.device)
        keep[hit.nonzero()[:, 0], rem[hit]] = 0
        s1 = s1 * keep[:, None, :, None]
    return torch.cat([s0, s1], 2)


@torch.no_grad()
def predict_core(model, data, idx, mate_scene, frames, bs=1024):
    """--level core: the frozen input part runs on each video separately; only the hidden layer's INPUT steps in
    `frames` are taken from the partner run. Isolates the hidden layer's memory from the input part."""
    out = []
    fr = torch.as_tensor(frames, dtype=torch.long, device=data.device)
    cap = {}
    hook = model.core.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0]))
    try:
        for i in range(0, len(idx), bs):
            ix = idx[i:i + bs]
            _, q, qt, ag, _, _ = data.batch(ix)
            t = torch.as_tensor(ix, device=data.device)
            own = streams(data, t, data.t["scene"][t])
            logits, _ = model(own, q, qt, ag, None)
            if len(frames):
                x = cap["x"].clone()
                model(streams(data, t, torch.as_tensor(mate_scene[i:i + bs], device=data.device)), q, qt, ag, None)
                x[:, fr] = cap["x"][:, fr]
                qv = model.enc(own, q)[1]
                h, _ = model.core(x, {"qv": qv})
                logits = model.readout(h) + (model.allowed[ag] - 1) * 1e9
            out.append(logits.argmax(-1).cpu().numpy())
    finally:
        hook.remove()
    return np.concatenate(out)


@torch.no_grad()
def predict(model, data, idx, mate_scene, frames, bs=1024):
    """data.batch, with the observed frames in `frames` taken from the partner video BEFORE the counterfactual
    stream is built, so stream 1 stays consistent with the question's removed object."""
    out = []
    fr = torch.as_tensor(frames, dtype=torch.long, device=data.device)
    for i in range(0, len(idx), bs):
        ix = idx[i:i + bs]
        _, q, qt, ag, _, _ = data.batch(ix)
        t = torch.as_tensor(ix, device=data.device)
        s0 = data.video[data.t["scene"][t]].float()
        if len(frames):
            s0[:, fr] = data.video[torch.as_tensor(mate_scene[i:i + bs], device=data.device)].float()[:, fr]
        rem = data.t["removed"][t]
        cf = data.t["qtype"][t] == 3
        s1 = s0 * cf[:, None, None, None].float()
        hit = rem >= 0
        if hit.any():
            keep = torch.ones(len(ix), 6, device=data.device)
            keep[hit.nonzero()[:, 0], rem[hit]] = 0
            s1 = s1 * keep[:, None, :, None]
        slots = torch.cat([s0, s1], 2)
        logits, _ = model(slots, q, qt, ag, None)
        out.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", required=True)
    ap.add_argument("--encoder", default="enc_shared/v2_00_stage1__pool__s38__0b1b5f00.pt")
    ap.add_argument("--results", default="results"); ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--out", default="logs/memory_check.json")
    ap.add_argument("--level", default="frames", choices=["frames", "core"])
    a = ap.parse_args()
    dev = torch.device("cuda")
    res = Path(a.results)
    out_path = Path(a.out)
    rows = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    done = {(r["run"], r["mode"], r["k"]) for r in rows}
    data = None
    ks = list(range(a.step, T_OBS + 1, a.step))
    for r in ledger(res):
        if r.get("status") != "ok" or not any(o in r["run_id"] for o in a.only.split(",")):
            continue
        cfg = json.loads(json.dumps(r["config"]))
        if data is None:
            data = Data(cfg, dev)
            idx = data.idx["test"]
            scene = data.s["scene"][idx]
            us = np.unique(scene)
            order = np.random.default_rng(0).permutation(len(us))
            mate = dict(zip(us[order], us[np.roll(order, 1)]))     # derangement: never the same video
            partner = np.array([mate[sc] for sc in scene])          # partner video (scene id) per sample
        name = f"{cfg['name']}__s{cfg['seed']}"
        model = Model(cfg, data.meta, int(cfg["seed"])).to(dev)
        sd = torch.load(res / "weights" / f"{r['run_id']}.pt", map_location=dev, weights_only=False)
        for k, v in model.state_dict().items():
            sd.setdefault(k, v)
        model.load_state_dict(sd)
        model.enc.load_state_dict(torch.load(a.encoder, map_location=dev))
        model.eval()
        t0 = time.time()
        plan = [("none", 0, [])] + [(m, k, list(range(k)) if m == "front" else list(range(T_OBS - k, T_OBS))) for k in ks for m in ("front", "back")]
        for mode, k, frames in plan:
            if (name, mode, k) in done:
                continue
            sc = scores((predict_core if a.level == "core" else predict)(model, data, idx, partner, frames), data.s, idx)
            row = {"run": name, "mode": mode, "k": k, **{key: round(float(sc[key]), 4) for key in KEYS}}
            rows.append(row)
            out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{name} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
