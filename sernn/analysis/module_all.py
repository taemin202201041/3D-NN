"""12/09 deck: clustering for models WITHOUT their own clusters (LSTM, plain RNN): find modules from the recurrent
weights (Louvain on symmetrised |W|, self links removed, seed 0) and report the same 'within' share + chance as
cluster_eval.py, plus modularity Q of the found modules. Seeded runs with local weights only.
    python module_all.py"""
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import glob, json
from pathlib import Path
import numpy as np, torch, networkx as nx
HERE = _ROOT  # sernn/
def W_of(rid):
    sd = torch.load(HERE/"results"/"weights"/f"{rid}.pt", map_location="cpu", weights_only=False); sd = sd.get("model", sd)
    if "core.lstm.weight_hh_l0" in sd:
        w = sd["core.lstm.weight_hh_l0"].abs().reshape(4, 100, 100).sum(0).numpy()
    else:
        w = np.abs(np.load(HERE/"results"/"activity"/f"{rid}.npz")["w_eff"])
    return w
def stats(W, lab):
    off = ~np.eye(len(W), dtype=bool); same = lab[:, None] == lab[None]
    S = (W + W.T) * off; m2 = S.sum(); k = S.sum(1)
    Q = float(((S - np.outer(k, k)/m2) * same).sum()/m2)
    return float(W[off & same].sum()/W[off].sum()), float((off & same).sum()/off.sum()), Q
out = {}
for pat in ["F1_E5_lstm", "F2_E5_rnn_g0", "F3_E5_sernn_grid_d3", "V0_D2_P3_merge_cap45_act_train", "E5_pairs"]:
    for f in sorted(glob.glob(str(HERE/"results"/"weights"/f"*{pat}__s*.pt"))):
        rid = Path(f).stem
        if not (HERE/"results"/"activity"/f"{rid}.npz").exists() and "lstm" not in rid: continue
        W = W_of(rid); S = (W + W.T); np.fill_diagonal(S, 0)
        G = nx.from_numpy_array(S)
        com = nx.community.louvain_communities(G, weight="weight", seed=0)
        lab = np.zeros(100, int)
        for c, ns in enumerate(com): lab[list(ns)] = c
        w, ch, Q = stats(W, lab)
        out[rid] = {"k": len(com), "sizes": sorted(map(len, com), reverse=True), "within": w, "chance": ch, "Q": Q}
        print(f"{rid[:55]:55s} k={len(com)} within={w:.2f} chance={ch:.2f} Q={Q:.2f} sizes={out[rid]['sizes']}")
json.dump(out, open(HERE/"logs"/"module_all.json", "w"), indent=1)
