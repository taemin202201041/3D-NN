"""12/08: data for the interactive 3D viewer (deck slide 9). Seed-40 runs: grid, 8-corner static (2nd power), move only,
merge only, final. Per node: start / end coordinates, start / end cluster, dead flag, mean |h| on 8 tasks.
Per cluster: 8-task lesion drop (from logs/cluster_eval*.json). Edges: strongest |W_eff| off-diagonal."""
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import glob, json
import numpy as np, torch
from contrib import run_pass
from model import Model, make_coords
from train import Data, ledger, resolve

RUNS = [("격자 (원 논문)", "F3_E5_sernn_grid_d3__s40"), ("8곳 고정 · 2제곱", "P2_E5_dist_squared__s40"),
        ("이동만", "U5_move_only__s40"), ("합치기만", "U6_merge_only__s40"), ("최종 (이동 + 합치기)", "V0_D2_P3_merge_cap45_act_train__s40")]
dev = torch.device("cuda"); res = resolve("results"); enc = "enc_shared/v2_00_stage1__pool__s38__0b1b5f00.pt"
E = {}
for f in glob.glob("logs/cluster_eval*.json"):
    E.update(json.load(open(f, encoding="utf-8")))
runs = {r["run_id"]: r for r in ledger(res) if r.get("status") == "ok"}
data = None; out = []
for label, key in RUNS:
    rid = [k for k in runs if key in k][0]; r = runs[rid]
    cfg = json.loads(json.dumps(r["config"]))
    if data is None: data = Data(cfg, dev)
    m = Model(cfg, data.meta, int(cfg["seed"])).to(dev)
    sd = torch.load(res / "weights" / f"{rid}.pt", map_location=dev, weights_only=False)
    for k, v in m.state_dict().items(): sd.setdefault(k, v)
    m.load_state_dict(sd); m.enc.load_state_dict(torch.load(enc, map_location=dev)); m.eval()
    core = m.core
    with torch.no_grad():
        base, ex = run_pass(m, data, data.idx["test"], collect=True)
        W = core.w_eff().abs().cpu().numpy()
    act = ex["act"]                                   # [8 tasks, n]
    lay = cfg["layout"]; c0, l0 = make_coords(lay["kind"], lay["dim"], core.units, lay.get("seed", 0))
    c1 = core.coord.detach().cpu().numpy() if hasattr(core, "coord") else c0
    l1 = core.lab_t.cpu().numpy()
    n = len(W); off = ~np.eye(n, dtype=bool); vals = W[off]; thr = np.sort(vals)[-220]
    ii, jj = np.nonzero((W >= thr) & off)
    ce = E[rid]
    clusters = [{"c": c["c"], "size": c["size"], "drop8": c["drop8"]} for c in ce["clusters"]]
    out.append({"label": label, "acc": round(100 * r["metrics"]["test"]["mean4"], 1), "within": ce["within"], "within_chance": ce["within_chance"],
                "self_share": ce["self_share"], "dead": ce["dead"],
                "start": np.round(c0, 3).tolist(), "end": np.round(c1, 3).tolist(), "lab0": l0.astype(int).tolist(), "lab1": l1.astype(int).tolist(),
                "act": np.round(act.T, 4).tolist(), "deadmask": (act.max(0) < 0.01).astype(int).tolist(),
                "edges": [[int(i), int(j), round(float(W[i, j] / vals.max()), 3)] for i, j in zip(ii, jj)], "clusters": clusters})
    print(label, rid, "edges", len(ii), "dead", int((act.max(0) < 0.01).sum()), flush=True)
json.dump(out, open("logs/viewer_data.json", "w", encoding="utf-8"), ensure_ascii=False)
