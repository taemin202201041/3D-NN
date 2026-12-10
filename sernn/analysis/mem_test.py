"""12/10 memory test: replace the video part of the first k input steps with another test sample's (question kept),
score the test split. A model that still uses the early frames at the end loses more -> bigger drop = longer memory.
    python mem_test.py -> logs/mem_test.json"""
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import json
from pathlib import Path
import numpy as np, torch
from model import Model
from train import Data, ledger, resolve, scores, predict

PATS = [("LSTM", "F1_E5_lstm", None), ("일반 RNN", "F2_E5_rnn_g0", None), ("seRNN 격자", "F3_E5_sernn_grid_d3", None),
        ("최종 (합치기)", "U6_merge_only", 38), ("이동 + 합치기", "V0_D2_P3_merge_cap45_act_train", None)]
KS = [0, 4, 10, 20]
res = resolve("results"); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
runs = [r for r in ledger(res) if r.get("status") == "ok" and r.get("files", {}).get("weights")]
out = {}; data = None; STATE = {"k": 0}
for name, pat, seed in PATS:
    for r in runs:
        if pat not in r["run_id"] or (seed and int(r["config"]["seed"]) != seed) or not (res / r["files"]["weights"]).exists(): continue
        cfg = r["config"]
        if data is None: data = Data(cfg, dev); tei = data.idx["test"]
        model = Model(cfg, data.meta, int(cfg["seed"])).to(dev)
        sd = torch.load(res / r["files"]["weights"], map_location=dev, weights_only=False)
        for k_, v_ in model.state_dict().items(): sd.setdefault(k_, v_)
        model.load_state_dict(sd); model.eval()
        g = torch.Generator(device="cpu").manual_seed(0)
        def hook(m, inp):
            x = inp[0]; k = STATE["k"]
            if k == 0: return None
            perm = torch.randperm(x.shape[0], generator=g).to(x.device)
            x2 = x.clone(); keep = slice(128, 728)                   # question vector stays the sample's own
            y = x[perm, :k].clone(); y[..., keep] = x[:, :k, keep]
            x2[:, :k] = y
            return (x2,) + tuple(inp[1:])
        h = model.core.register_forward_pre_hook(hook)
        rec = {}
        with torch.no_grad():
            for k in KS:
                STATE["k"] = k; rec[k] = scores(predict(model, data, tei), data.s, tei)["mean4"] * 100
        h.remove()
        out[r["run_id"]] = {"name": name, "seed": cfg["seed"], "acc": rec}
        print(f"{name:12s} s{cfg['seed']} " + " ".join(f"k{k}:{v:.1f}" for k, v in rec.items()), flush=True)
json.dump(out, open("logs/mem_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for name in dict.fromkeys(v["name"] for v in out.values()):
    rs = [v["acc"] for v in out.values() if v["name"] == name]
    base = np.mean([a[0] for a in rs])
    print(f"{name:12s} n{len(rs)} base {base:.1f} " + " ".join(f"k{k}: {np.mean([a[k] for a in rs]) - base:+.1f}" for k in KS[1:]))
