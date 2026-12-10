"""12/08: (1) inference time of 3rd-power static (P3; forward identical to P2, dist_power only in the training penalty,
so built from the P2 s40 run with dist_power 3) next to LSTM s40, same session; (2) LSTM dead units / self-connection share."""
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import json, time
import numpy as np, torch
from model import Model
from train import Data, ledger, predict, resolve

dev = torch.device("cuda"); res = resolve("results"); enc = "enc_shared/v2_00_stage1__pool__s38__0b1b5f00.pt"
runs = {r["run_id"]: r for r in ledger(res) if r.get("status") == "ok"}
pick = lambda s: [r for k, r in runs.items() if s in k][0]
data = None; out = {}
def load(r, override=None):
    global data
    cfg = json.loads(json.dumps(r["config"]))
    if override: cfg["model"].update(override)
    if data is None: data = Data(cfg, dev)
    m = Model(cfg, data.meta, int(cfg["seed"])).to(dev)
    sd = torch.load(res / "weights" / f"{r['run_id']}.pt", map_location=dev, weights_only=False)
    for k, v in m.state_dict().items(): sd.setdefault(k, v)
    m.load_state_dict(sd, strict=False); m.enc.load_state_dict(torch.load(enc, map_location=dev)); m.eval()
    return m, cfg
def timeit(m, reps=7):
    idx = data.idx["test"]; ts = []
    with torch.no_grad():
        predict(m, data, idx); torch.cuda.synchronize()
        for _ in range(reps):
            t0 = time.perf_counter(); predict(m, data, idx); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    s = float(np.median(ts)); return {"sec": s, "ms": 1000 * s / len(idx), "params": sum(p.numel() for n, p in m.named_parameters() if not n.startswith("enc."))}
lstm_runs = [k for k in runs if "F1_E5_lstm" in k]
p2 = pick("P2_E5_dist_squared__s40")
for rnd in range(2):   # alternate twice to cancel drift
    m, _ = load(p2, {"dist_power": 3.0}); out.setdefault("P3_static", []).append(timeit(m)); del m
    m, _ = load(pick("F1_E5_lstm__s40")); out.setdefault("LSTM", []).append(timeit(m)); del m
    torch.cuda.empty_cache()
# LSTM structure per seed
out["lstm_struct"] = {}
for k in lstm_runs:
    m, cfg = load(runs[k]); acc = {"s": None, "n": 0}
    def hook(mod, inp, o):
        seq = o[1]["seq"].abs().float(); s = seq.sum((0, 1)); acc["s"] = s if acc["s"] is None else acc["s"] + s; acc["n"] += seq.shape[0] * seq.shape[1]
    h = m.core.register_forward_hook(hook)
    with torch.no_grad(): predict(m, data, data.idx["test"])
    h.remove()
    mean_abs = (acc["s"] / acc["n"]).cpu().numpy()
    W = m.core.lstm.weight_hh_l0.detach().abs().cpu().numpy(); n = W.shape[1]
    diag = sum(np.trace(W[g * n:(g + 1) * n]) for g in range(4))
    out["lstm_struct"][cfg["seed"]] = {"dead": int((mean_abs < 0.01).sum()), "units": n, "self_share": float(diag / W.sum()), "self_chance": 1 / n}
    del m
print(json.dumps(out, indent=1)); json.dump(out, open("logs/lstm_p3_check.json", "w"), indent=1)
